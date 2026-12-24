//! The scheduler's decode tick: every decoding request takes one round. A request adds its
//! pending token and its drafter's drafts; the rounds run together (batch_dev.zig) or, for
//! a request alone, as Session would (Dev.step, verify_dev rounds with a second branch,
//! the host's snapshot and replay). Each request's drafts are verified as Session verifies
//! them (sampler.verify, greedy: plain decoding's tokens), cut back, handed over.
const std = @import("std");
const engine = @import("../engine/model.zig");
const spec = engine.spec;
const batch = @import("../engine/batch.zig");
const batch_dev = @import("../engine/batch_dev.zig");
const Snapshot = @import("../engine/snapshot.zig").Snapshot;
const gdn_round = @import("../engine/gdn_round.zig");
const sampler = @import("../tok/sampler.zig");
const lane = @import("lane.zig");
const Ticket = lane.Ticket;
const Scheduler = @import("scheduler.zig").Scheduler;
const Gpu = engine.Gpu;
const spec_sel = @import("../engine/spec_sel.zig");
const Copy = @import("../engine/spec_copy.zig").Copy;

/// A request's decode buffers and drafting state.
pub const Round = struct {
    opts: ?spec.Options,
    cap: usize, // most drafts a round
    toks: []u32, // [pending | drafts]
    alt: []u32, // the second drafter's branch
    own: []u32, // the first drafter's, for its score
    nodes: []u32, // a two-branch round's nodes
    logits: []f32, // a round alone: [2 (cap + 1)][vocab]
    rows: []f32, // its final streams, for a stream-fed drafter
    snap: ?Snapshot = null, // the host's cut back
    snap_live: bool = false, // snap holds this round's start (saveHost ran this tick)
    gdn_rd: ?gdn_round.Round = null, // the host round through GDN (no copies)
    rate: f32 = 1, // the gate (Session.Gate)
    paused: u32 = 0,
    t0: u64 = 0, // a round alone: its start, its drafts' time
    draft_ns: u64 = 0,
    adapted: bool = false, // this round's depth from the slot's Depth (alone, opts.adapt)
    sel: ?*spec_sel.Sel = null, // drafts chosen by expert cost (adapted rounds)
    prev: u32 = 0, // the token before toks[0]
    guess: f64 = -1,
    drafted: usize = 0, // the first drafter's drafts verified (its score's count)
    alt_v: usize = 0, // the second's
    distinct: ?usize = null, // CPU experts the round read
    conf: [32]f32 = undefined, // the first drafter's confidences (Drafter.confidence)
    n_conf: usize = 0,
    copy: ?Copy = null, // drafts copied from text already seen (a round alone)
    copied: usize = 0, // this round's
    // this tick
    len: usize = 1,
    k: usize = 0,
    proposed: usize = 0,
    alt_n: usize = 0,
    o: usize = 0, // rows in a batched round
    batched: bool = false,
    dev: bool = false, // this round ran on the device trunk (finish keeps on it)
    lg: []f32 = &.{}, // a grammar masks its rows in place
    rw: []const f32 = &.{},

    pub fn init(gpa: std.mem.Allocator, m: *const engine.Model, opts: ?spec.Options, stream_fed: bool) !*Round {
        const copies = if (opts) |o| (if (o.adapt) Copy.depth() else 0) else 0;
        const cap = if (opts) |o| @max(o.max_draft, copies) else 0;
        const W = m.cfg.hidden_size * m.cfg.hc_count;
        const V = m.cfg.vocab_size;
        const r = try gpa.create(Round);
        errdefer gpa.destroy(r);
        const u = try gpa.alloc(u32, words(cap));
        errdefer gpa.free(u);
        const f = try gpa.alloc(f32, 2 * (cap + 1) * (V + if (stream_fed) W else 0));
        errdefer gpa.free(f);
        const copy: ?Copy = if (copies > 0) try Copy.init(gpa) else null;
        r.* = .{ .opts = opts, .cap = cap, .toks = u[0 .. cap + 2], .alt = u[cap + 2 ..][0..cap], .own = u[2 * cap + 2 ..][0..cap], .nodes = u[3 * cap + 2 ..], .logits = f[0 .. 2 * (cap + 1) * V], .rows = f[2 * (cap + 1) * V ..], .copy = copy };
        return r;
    }

    pub fn deinit(r: *Round, gpa: std.mem.Allocator) void {
        if (r.copy) |*c| c.deinit();
        if (r.snap) |*sn| sn.deinit();
        if (r.gdn_rd) |*g| g.deinit();
        gpa.free(r.toks.ptr[0..words(r.cap)]);
        gpa.free(r.logits.ptr[0 .. r.logits.len + r.rows.len]);
        gpa.destroy(r);
    }

    /// toks, alt, own, nodes.
    fn words(cap: usize) usize {
        return (cap + 2) + 2 * cap + 2 * (cap + 1);
    }

    fn score(r: *Round, accepted: usize, proposed: usize) void {
        const o = r.opts.?;
        const x = @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(proposed));
        r.rate = 0.7 * r.rate + 0.3 * x;
        if (r.rate >= o.min_accept) return;
        r.paused = o.pause;
        r.rate = o.min_accept;
    }
};

pub fn tick(s: *Scheduler) void {
    var all: [64]*Ticket = undefined;
    var n: usize = 0;
    for (s.active.items) |t| if (t.fed == t.prompt.len and t.ended and !t.mem_paused) {
        all[n] = t;
        n += 1;
    };
    if (n == 0) return;
    const ts = all[0..n];
    for (ts) |t| propose(s, t, n == 1) catch { // no drafts this round
        t.rd.?.len = 1;
        t.rd.?.k = 0;
        t.rd.?.alt_n = 0;
        t.rd.?.proposed = 0;
    };
    // Streams with a slot record decode on the device (batched when slotted, alone
    // otherwise: makeResident pushes their host state); a stream with no record
    // (it could not attach at admission) runs this tick on the host path. The
    // device path must never see an unattached state (NotAttached).
    if (s.bd) |*b| {
        var dev_ts: [64]*Ticket = undefined;
        var host_ts: [64]*Ticket = undefined;
        var nd: usize = 0;
        var nh: usize = 0;
        for (ts) |t| {
            if (b.find(&s.sessionOf(t.slot).st) != null) {
                dev_ts[nd] = t;
                nd += 1;
            } else {
                host_ts[nh] = t;
                nh += 1;
            }
        }
        if (nd > 0) onDevice(s, b, dev_ts[0..nd]);
        if (nh > 0) hostOr(s, host_ts[0..nh]);
    } else hostOr(s, ts);
    s.steps += 1;
}

/// Whether device rounds snapshot each stream first, for recoverRound (ZINC_ROUND_SNAP=1).
/// A snapshot lands the stream's whole recurrent state from VRAM and copies it every round
/// (Qwen4-35B-A3B: 30 GDN layers, ~60 MiB, ~120 MiB moved a token). On Strix Halo that
/// cost a quarter to a third of decode (serve, MTP 3, 2026-12-12: greedy code 86 -> 108
/// tok/s, sampled prose 57 -> 75, 32K sampled prose 52 -> 71), so it is off by default:
/// a GPU failure then fails that round's requests, the device path still retires and the
/// host serves the next ones.
fn roundSnaps() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("ZINC_ROUND_SNAP")) |e| std.mem.eql(u8, std.mem.span(e), "1") else false;
    return S.v.?;
}

/// A GPU step/round failed mid-pass: with roundSnaps, rewind each stream to its round-start
/// snapshot and redo the round on the host, so the client never sees the failure (the
/// snapshot must exist before the round: saveHost; drafts are dropped, pending token only).
/// Without one (roundSnaps off, the default) the stream's state is lost: the request fails
/// with `fault`.
fn recoverRound(s: *Scheduler, ts: []const *Ticket, fault: anyerror) void {
    for (ts) |t| {
        const r = t.rd.?;
        const ss = s.sessionOf(t.slot);
        const st = &ss.st;
        st.gdn_round = null; // the chain was for the device round; the host replay is plain
        if (r.snap != null and r.snap_live) {
            r.snap.?.restore(st) catch ss.forget();
        } else {
            // no snapshot of this round: the state is inconsistent, forget it and fail
            ss.forget();
            s.fail(t, fault);
            continue;
        }
        undraft(s, r);
        r.len = 1;
        r.k = 0;
        r.alt_n = 0;
        hostRound(s, t) catch |e| {
            s.fail(t, e);
            continue;
        };
        finish(s, t) catch |e| s.fail(t, e);
    }
}

/// Whether e is a GPU execution failure worth a host retry (OOM is planned away;
/// a transfer/sync/launch/graph failure means the device path is broken).
fn gpuFault(e: anyerror) bool {
    return e == error.GpuSyncFailed or e == error.GpuTransferFailed or
        e == error.GpuLaunchFailed or e == error.GpuGraphFailed or
        e == error.GpuEventFailed or e == error.GpuDead or e == error.GpuOom;
}

/// Drop t's drafts this round (no room to verify them): not scored as rejected.
fn undraft(s: *Scheduler, r: *Round) void {
    if (r.len > 1) s.undrafted += 1;
    r.len = 1;
    r.k = 0;
    r.alt_n = 0;
    r.proposed = 0;
}

/// Whether st's state is in a VRAM slot (the device path may run it this tick).
fn devSlotted(s: *Scheduler, st: *engine.State) bool {
    if (s.bd) |*b| return b.slotted(st);
    return false;
}

/// t's drafts for this round into its buffers (the second branch too when it is alone).
fn propose(s: *Scheduler, t: *Ticket, alone: bool) !void {
    const r = t.rd.?;
    r.snap_live = false;
    r.len = 1;
    r.k = 0;
    r.proposed = 0;
    r.alt_n = 0;
    r.adapted = false;
    r.sel = null;
    r.distinct = null;
    r.n_conf = 0;
    r.drafted = 0;
    r.draft_ns = 0;
    r.copied = 0;
    r.toks[0] = t.next;
    const o = r.opts orelse return;
    const room = t.budget - t.produced; // the pending token is handed over already
    const ss = s.sessionOf(t.slot);
    // a rejected token's PLE ring slot must not overwrite a kept one's (as Session)
    const most = if (s.bd != null) @import("../engine/verify_dev.zig").Verify.maxTokens(&ss.st) - 1 else r.cap;
    const wide = r.toks[1..][0..@min(r.cap, room -| 1, most)];
    if (wide.len == 0) return;
    const out = wide[0..@min(wide.len, o.max_draft)];
    const paused = r.paused > 0;
    r.paused -|= 1;
    const V = s.model.cfg.vocab_size;
    try ss.history.append(s.gpa, t.next);
    defer _ = ss.history.pop();
    // the grammar's forced run: drafts that hold (not the drafter's, so not scored)
    const forced = if (t.constraint) |c| c.forced() else &.{};
    if (forced.len > 0) {
        const n = @min(forced.len, out.len);
        @memcpy(out[0..n], forced[0..n]);
        r.k = n;
        r.len = n + 1;
        return;
    }
    if (alone and o.adapt) if (r.copy) |*c| {
        ss.spec_depth.atContext(ss.st.pos);
        if (o.prior) |pr| ss.spec_depth.seed(pr);
        const n = c.propose(ss.history.items, wide[0..@min(wide.len, Copy.depth())], &ss.spec_depth, ss.spec_depth.bestRate(out.len));
        if (n > 0) { // seen tokens: valid IDs, and no drafter's to score
            r.adapted = true;
            r.copied = n;
            r.k = n;
            r.len = n + 1;
            return;
        }
    };
    const saved = s.drafts.enter(t.slot);
    defer s.drafts.leave(t.slot, saved);
    if (!paused) {
        // alone: the slot session's Depth; in a batch, max_draft and the gate as before
        r.adapted = o.adapt and alone;
        if (r.adapted) ss.spec_depth.atContext(ss.st.pos);
        if (o.prior) |pr| ss.spec_depth.seed(pr);
        const want = if (r.adapted) ss.spec_depth.pick(out.len) else out.len;
        if (want > 0) if (o.drafter.catchUp) |f| f(o.drafter.ctx);
        const t0 = Gpu.now();
        if (want > 0) r.proposed = o.drafter.propose(o.drafter.ctx, ss.history.items, out[0..want]);
        r.draft_ns = Gpu.now() - t0;
        if (r.proposed > want) return error.InvalidDraftCount;
        if (r.proposed > 0) if (o.drafter.confidence) |f| {
            r.n_conf = f(o.drafter.ctx, r.conf[0..@min(r.conf.len, r.proposed)]);
        };
    }
    var k: usize = 0;
    while (k < r.proposed and out[k] < V) k += 1; // up to an invalid ID
    @memcpy(r.own[0..k], out[0..k]);
    // a second branch: alone, on the device trunk (Session's two-branch rounds); a grammar
    // advances while walking, so one path only. Only a slotted stream's branch the
    // device round can run (an unattached stream runs on the host this tick).
    if (alone and s.bd != null and devSlotted(s, &ss.st) and t.constraint == null and spec.treeAt(t.params.temperature)) if (o.alt) |a| {
        const got = @min(a.propose(a.ctx, ss.history.items, r.alt[0..out.len]), out.len);
        while (r.alt_n < got and r.alt[r.alt_n] < V) r.alt_n += 1;
        const alt = r.alt[0..r.alt_n];
        if (alt.len <= k and std.mem.eql(u32, alt, out[0..alt.len])) r.alt_n = 0;
        if (r.alt_n > k and std.mem.eql(u32, alt[0..k], out[0..k])) {
            @memcpy(out[0..r.alt_n], alt);
            k = r.alt_n;
            r.alt_n = 0;
        }
    };
    r.drafted = r.proposed;
    r.alt_v = r.alt_n;
    // alone and adapting: drafts priced by the experts they add (spec_pick)
    if (r.adapted and t.constraint == null) if (ss.specSel()) |sl| {
        r.sel = sl;
        const h = ss.history.items;
        r.prev = if (h.len >= 2) h[h.len - 2] else t.next;
        const own = r.own[0..@min(r.proposed, k)];
        const a = sl.apply(&ss.spec_depth, &ss.st, r.prev, t.next, out, k, r.alt[0..r.alt_n], own, r.conf[0..r.n_conf]);
        const alt_all = r.alt_n;
        k = a.k;
        r.alt_n = a.kb;
        r.guess = a.guess;
        if (a.own < own.len) r.drafted = a.own;
        r.alt_v = spec_sel.altVerified(r.alt[0..alt_all], a.kb, out[0..k]);
    };
    r.k = k;
    r.len = k + 1;
}

/// Before an adapted round alone: its rows' routing logged (spec_sel).
fn selBegin(r: *Round, st: *engine.State) void {
    const sl = r.sel orelse return;
    sl.begin(st, r.prev, r.toks[0], r.toks[1..r.len], r.alt[0..r.alt_n], r.guess);
}

fn selEnd(s: *Scheduler, t: *Ticket) void {
    const r = t.rd.?;
    const sl = r.sel orelse return;
    const ss = s.sessionOf(t.slot);
    r.distinct = sl.end(&ss.spec_depth, &ss.st);
}

/// The device trunk: streams with a VRAM slot together, then each other one alone, each
/// solo round verified and kept before the next uses Dev's buffers. A ticket is not
/// touched after its own finish (its connection may free it).
fn onDevice(s: *Scheduler, b: *batch_dev.BatchDev, ts: []*Ticket) void {
    const m = s.model;
    const V = m.cfg.vocab_size;
    const W = m.cfg.hidden_size * m.cfg.hc_count;
    var items: [64]batch_dev.Item = undefined;
    var group: [64]*Ticket = undefined;
    var rest: [64]*Ticket = undefined;
    var k: usize = 0;
    var nr: usize = 0;
    for (ts) |t| {
        const st = &s.sessionOf(t.slot).st;
        // no VRAM slot (after a step alone, resident): alone
        if (ts.len == 1 or !b.slotted(st)) {
            rest[nr] = t;
            nr += 1;
            continue;
        }
        const r = t.rd.?;
        if (r.len > 1 and !b.canDraft(m, st, r.len)) undraft(s, r);
        r.alt_n = 0;
        // ZINC_KV_VRAM_ONLY: a stream whose mirror is gone ends here, not the whole round
        if (@import("../engine/attn_dev.zig").vram_only and !b.vramReady(m, st, r.len)) {
            s.fail(t, error.AttentionNotInVram);
            continue;
        }
        items[k] = .{ .st = st, .tokens = r.toks[0..r.len] };
        group[k] = t;
        k += 1;
    }
    if (k == 1) { // one in a slot: alone too
        rest[nr] = group[0];
        nr += 1;
        k = 0;
    }
    if (k >= 2) batched: {
        for (group[0..k]) |t| t.rd.?.dev = true;
        const fed = streamFed(group[0..k]);
        var o: usize = 0;
        for (group[0..k]) |t| {
            t.rd.?.o = o;
            t.rd.?.batched = true;
            o += t.rd.?.len;
            // a round-start snapshot: the host retry rewinds here if the GPU fails mid-pass
            if (roundSnaps()) saveHost(s, t.rd.?, &s.sessionOf(t.slot).st) catch undraft(s, t.rd.?);
        }
        // plan before allocating: the round's new buffers count against free VRAM.
        // (Only a planning gate: when short, shrink the cache/mirrors first and
        // still run the round on the device; the host path for a slotted stream
        // would interleave two recurrent states.) What the streams hold is not asked
        // for again: every stream's whole footprint + 256 MiB emptied the cache (D5).
        const need = b.growBytes(m, o);
        if (need > 0 and need +| b.margin > b.d.gpu.freeVram()) {
            b.reclaim(need);
            for (group[0..k]) |t| if (b.find(&s.sessionOf(t.slot).st)) |slot| if (slot.ad) |a| a.dropMirror();
        }
        b.round(m, items[0..k], s.logits[0 .. o * V], if (fed) s.rows[0 .. o * W] else null) catch |e| {
            if (gpuFault(e)) {
                b.d.gpu.fail(e);
                b.retireAll();
                s.bd = null;
                s.retireDevices();
                recoverRound(s, group[0..k], e);
            } else {
                for (group[0..k]) |t| s.fail(t, e);
            }
            break :batched;
        };
        for (group[0..k]) |t| {
            const r = t.rd.?;
            r.lg = s.logits[r.o * V ..][0 .. r.len * V];
            r.rw = if (fed) s.rows[r.o * W ..][0 .. r.len * W] else &.{};
        }
        for (group[0..k]) |t| finish(s, t) catch |e| s.fail(t, e);
        s.max_batch = @max(s.max_batch, k);
    }
    for (rest[0..nr]) |t| {
        t.rd.?.batched = false;
        t.rd.?.dev = true;
        t.rd.?.t0 = Gpu.now();
        if (roundSnaps()) saveHost(s, t.rd.?, &s.sessionOf(t.slot).st) catch undraft(s, t.rd.?);
        solo(s, b, t) catch |e| {
            if (gpuFault(e)) {
                b.d.gpu.fail(e);
                b.retireAll();
                s.bd = null;
                s.retireDevices();
                recoverRound(s, &.{t}, e);
            } else {
                s.fail(t, e);
            }
            continue;
        };
        finish(s, t) catch |e| s.fail(t, e);
    }
}

/// The host: one request alone as Session runs it; several in one batch.round (drafts
/// included, cut back by snapshot and replay).
/// onHost, unless ZINC_KV_VRAM_ONLY forbids the CPU attention core (a stream that got no
/// VRAM slot, or a device retired after a GPU fault): those streams end with
/// error.AttentionNotInVram instead of decoding many times slower on the CPU.
fn hostOr(s: *Scheduler, ts: []*Ticket) void {
    const attn_dev = @import("../engine/attn_dev.zig");
    if (attn_dev.vram_only and @import("../engine/devstep.zig").gpu_attn) {
        for (ts) |t| s.fail(t, error.AttentionNotInVram);
        return;
    }
    onHost(s, ts);
}

fn onHost(s: *Scheduler, ts: []*Ticket) void {
    const m = s.model;
    const V = m.cfg.vocab_size;
    const W = m.cfg.hidden_size * m.cfg.hc_count;
    for (ts) |t| t.rd.?.batched = false;
    if (ts.len == 1) {
        ts[0].rd.?.t0 = Gpu.now();
        hostRound(s, ts[0]) catch |e| return s.fail(ts[0], e);
        return finish(s, ts[0]) catch |e| s.fail(ts[0], e);
    }
    var items: [64]batch.Item = undefined;
    var o: usize = 0;
    for (ts, items[0..ts.len]) |t, *it| {
        const r = t.rd.?;
        const st = &s.sessionOf(t.slot).st;
        if (r.len > 1) saveHost(s, r, st) catch undraft(s, r);
        it.* = .{ .st = st, .tokens = r.toks[0..r.len] };
        r.o = o;
        r.batched = true;
        o += r.len;
    }
    const fed = streamFed(ts);
    defer for (items[0..ts.len]) |it| {
        it.st.gdn_round = null;
    };
    batch.round(m, &s.sc, items[0..ts.len], s.logits[0 .. o * V], if (fed) s.rows[0 .. o * W] else null) catch |e| {
        for (ts) |t| s.fail(t, e);
        return;
    };
    for (items[0..ts.len]) |it| it.st.gdn_round = null; // a replay in finish runs plainly
    for (ts) |t| {
        const r = t.rd.?;
        r.lg = s.logits[r.o * V ..][0 .. r.len * V];
        r.rw = if (fed) s.rows[r.o * W ..][0 .. r.len * W] else &.{};
    }
    for (ts) |t| finish(s, t) catch |e| s.fail(t, e);
    s.max_batch = @max(s.max_batch, ts.len);
}

fn saveHost(s: *Scheduler, r: *Round, st: *engine.State) !void {
    // a device round's GDN lives in its slot: land it first, or the snapshot
    // holds the stale host copy and a host replay after a GPU failure diverges
    if (s.bd) |*b| b.landGdn(st) catch {};
    if (r.snap == null) r.snap = try Snapshot.initGdn(s.gpa, st, gdn_round.old());
    try r.snap.?.save(st);
    r.snap_live = true;
    if (!r.snap.?.gdn and r.len > 1) try gdn_round.beginChain(&r.gdn_rd, s.gpa, s.model, st, r.len);
}

fn streamFed(ts: []const *Ticket) bool {
    for (ts) |t| if (t.rd.?.opts) |o| if (o.drafter.accept != null) return true;
    return false;
}

/// t's round alone on the device trunk.
fn solo(s: *Scheduler, b: *batch_dev.BatchDev, t: *Ticket) !void {
    const m = s.model;
    const V = m.cfg.vocab_size;
    const W = m.cfg.hidden_size * m.cfg.hc_count;
    const r = t.rd.?;
    const st = &s.sessionOf(t.slot).st;
    const fed = streamFed(&.{t});
    selBegin(r, st);
    defer selEnd(s, t);
    if (r.len > 1 and r.alt_n > 0) { // two branches
        const la = r.len;
        const lb = r.alt_n + 1;
        @memcpy(r.nodes[0..la], r.toks[0..la]);
        r.nodes[la] = r.toks[0];
        @memcpy(r.nodes[la + 1 ..][0..r.alt_n], r.alt[0..r.alt_n]);
        if (b.soloReady(m, st, la + lb, @max(la, lb))) {
            if (b.soloRound(m, st, r.nodes[0 .. la + lb], &.{ la, lb }, r.logits[0 .. (la + lb) * V], if (fed) r.rows[0 .. (la + lb) * W] else null)) |_| {
                r.lg = r.logits[0 .. (la + lb) * V];
                r.rw = if (fed) r.rows[0 .. (la + lb) * W] else &.{};
                return;
            } else |e| if (e != error.TreeUnsupported) return e;
        }
        r.alt_n = 0;
    }
    r.alt_n = 0;
    if (r.len > 1 and !b.soloReady(m, st, r.len, r.len)) undraft(s, r); // no VRAM for a round
    if (r.len > 1) {
        try b.soloRound(m, st, r.toks[0..r.len], &.{r.len}, r.logits[0 .. r.len * V], if (fed) r.rows[0 .. r.len * W] else null);
        r.lg = r.logits[0 .. r.len * V];
        r.rw = if (fed) r.rows[0 .. r.len * W] else &.{};
        return;
    }
    @memcpy(r.logits[0..V], try b.single(m, st, r.toks[0], fed));
    r.lg = r.logits[0..V];
    r.rw = st.streams;
}

/// t's round on the host: drafts verified in one batch, cut back by snapshot and replay.
fn hostRound(s: *Scheduler, t: *Ticket) !void {
    const m = s.model;
    const V = m.cfg.vocab_size;
    const W = m.cfg.hidden_size * m.cfg.hc_count;
    const r = t.rd.?;
    const st = &s.sessionOf(t.slot).st;
    selBegin(r, st);
    defer selEnd(s, t);
    if (r.len > 1) try saveHost(s, r, st);
    defer st.gdn_round = null;
    // a slotted stream's GDN lives in VRAM: land it (and keep it landed) so the
    // host trunk runs on current state; the slot is reattached by the next attach
    if (s.bd) |*b| b.landGdn(st) catch {};
    const fed = streamFed(&.{t});
    try m.decodeBatchStreams(st, r.toks[0..r.len], r.logits[0 .. r.len * V], if (fed) r.rows[0 .. r.len * W] else null);
    r.lg = r.logits[0 .. r.len * V];
    r.rw = if (fed) r.rows[0 .. r.len * W] else st.streams;
}

const Walk = struct { pos: usize, accepted: usize, next: u32 };

/// Verify path's drafts against its rows of logits (Session.walk).
fn walk(s: *Scheduler, t: *Ticket, path: []const u32, lg: []f32) !Walk {
    const V = s.model.cfg.vocab_size;
    var w: Walk = .{ .pos = 0, .accepted = 0, .next = 0 };
    w.next = while (true) : (w.pos += 1) {
        const draft = if (w.pos + 1 < path.len) path[w.pos + 1] else null;
        const chosen = try s.verify(t, lg[w.pos * V ..][0..V], draft);
        if (chosen != draft) break chosen;
        w.accepted += 1;
        if (chosen == s.model.cfg.eos_token_id or chosen == t.stop_id) break chosen;
    };
    return w;
}

/// Walk a two-branch tree (Session.walkTree): one sample a position, each branch whose
/// draft it is followed on; b: the second branch kept (the first on a tie).
fn walkTree(s: *Scheduler, t: *Ticket, nodes: []const u32, la: usize, lg: []f32) !struct { w: Walk, b: bool } {
    const V = s.model.cfg.vocab_size;
    const lb = nodes.len - la;
    var w: Walk = .{ .pos = 0, .accepted = 0, .next = 0 };
    var on = [2]bool{ true, true };
    w.next = while (true) : (w.pos += 1) {
        const p = w.pos;
        const da: ?u32 = if (on[0] and p + 1 < la) nodes[p + 1] else null;
        const db: ?u32 = if (on[1] and p + 1 < lb) nodes[la + p + 1] else null;
        const r = if (on[0]) p else la + p;
        const chosen = try s.verify(t, lg[r * V ..][0..V], da orelse db);
        const next = [2]bool{ da != null and da.? == chosen, db != null and db.? == chosen };
        if (!next[0] and !next[1]) break chosen;
        on = next;
        w.accepted += 1;
        if (chosen == s.model.cfg.eos_token_id or chosen == t.stop_id) break chosen;
    };
    return .{ .w = w, .b = !on[0] };
}

/// After the round: verify, cut back, feed the drafter, hand the tokens over.
fn finish(s: *Scheduler, t: *Ticket) !void {
    const m = s.model;
    const W = m.cfg.hidden_size * m.cfg.hc_count;
    const r = t.rd.?;
    const ss = s.sessionOf(t.slot);
    const st = &ss.st;
    defer st.gdn_round = null; // a chain begun for this round must not leak into prefill
    var path: []u32 = r.toks[0..r.len];
    var w: Walk = undefined;
    var rows = r.rw;
    var bo: usize = 0; // the kept branch's first node
    if (r.alt_n > 0) { // both branches walked together (a device round: alt is gated on it)
        const tw = try walkTree(s, t, r.nodes[0 .. r.len + r.alt_n + 1], r.len, r.lg);
        w = tw.w;
        if (tw.b) bo = r.len;
        path = r.nodes[bo..][0 .. w.pos + 1];
    } else w = try walk(s, t, path, r.lg);
    // a stop string in the accepted drafts: the stream ends there, nothing past it kept
    var cut: ?usize = null;
    for (path[1 .. w.pos + 1], 1..) |tok, j| if (try t.watch.hit(s.gpa, tok)) {
        cut = j;
        break;
    };
    const stop_tok = if (cut) |j| path[j] else 0;
    const consumed = cut orelse w.pos + 1;
    if (r.alt_n > 0) {
        if (s.bd) |*b| try b.soloKeep(m, st, @intFromBool(bo > 0), path[0..consumed], consumed);
        @memcpy(r.toks[0..consumed], path[0..consumed]);
        s.trees += 1;
        if (rows.len > 0 and rows.ptr != st.streams.ptr) rows = rows[bo * W ..];
        path = r.toks[0..consumed];
        const alt_ok = leading(r.alt[0..r.alt_n], r.toks[1..consumed]);
        if (r.opts.?.alt.?.observe) |ob| ob(r.opts.?.alt.?.ctx, alt_ok, r.alt_n);
        if (r.adapted) ss.spec_depth.observeAlt(alt_ok, r.alt_n);
    } else if (r.len > 1) {
        if (r.dev) { // the round ran on the device: keep on it (bd may have retired: then host-keep)
            if (s.bd) |*b| {
                if (r.batched) try b.keep(m, st, path, consumed) else try b.soloKeep(m, st, 0, path, consumed);
            } else if (consumed < r.len) {
                try r.snap.?.restore(st);
                try m.decodeBatch(st, path[0..consumed], null);
            }
        } else if (consumed < r.len) {
            try r.snap.?.restore(st);
            try m.decodeBatch(st, path[0..consumed], null);
        } else if (!r.snap.?.gdn) gdn_round.commitChain(&r.gdn_rd.?, m, st, consumed);
    }
    try ss.history.appendSlice(s.gpa, path[0..consumed]);
    if (r.opts) |o| {
        const saved = s.drafts.enter(t.slot);
        defer s.drafts.leave(t.slot, saved);
        const take = if (r.copied > 0) o.drafter.acceptLate orelse o.drafter.accept else o.drafter.accept;
        if (take) |accept| accept(o.drafter.ctx, path[0..consumed], rows[0 .. consumed * W]);
        recycle(s, r, o);
        // (the head's feed counts in the round's time)
        if (r.adapted and !r.batched) ss.spec_depth.timed(r.len + if (r.alt_n > 0) r.alt_n + 1 else 0, Gpu.now() - r.t0, r.draft_ns, r.proposed, r.distinct);
        if (r.copied > 0) {
            r.copy.?.observe(consumed - 1, r.copied);
            s.copies += 1;
            s.drafted += r.copied;
            s.accepted += consumed - 1;
        }
        if (r.drafted > 0) {
            const own = leading(r.own[0..@min(r.drafted, r.k)], path[1..consumed]);
            if (o.drafter.observe) |ob| ob(o.drafter.ctx, own, r.drafted);
            if (r.adapted) {
                ss.spec_depth.observe(own, r.drafted);
                ss.spec_depth.observeConf(r.conf[0..@min(r.n_conf, r.drafted)], own);
            } else r.score(own, r.drafted);
            s.drafted += r.proposed;
            s.accepted += own;
        }
    }
    // Accepted drafts reach the guard here, as the serial path feeds every token;
    // the stop watch was already fed them by the pre-scan above, so not emitWatched.
    for (path[1..consumed]) |tok| if (!s.guardFeed(t, tok) or !s.emit(t, tok)) return;
    if (cut != null) { // handed over (the client cuts its text), not fed
        if (s.emit(t, stop_tok)) s.finish(t);
        return;
    }
    if (s.emitWatched(t, w.next)) t.next = w.next;
}

/// Recycling drafters (Drafter.rows): each verified node and the top token after it.
fn recycle(s: *Scheduler, r: *Round, o: spec.Options) void {
    const nodes = if (r.alt_n > 0) r.nodes[0 .. r.len + r.alt_n + 1] else r.toks[0..r.len];
    const alt = if (o.alt) |x| x.rows else null;
    var top: [64]u32 = undefined;
    if (nodes.len > top.len or (o.drafter.rows == null and alt == null)) return;
    const V = s.model.cfg.vocab_size;
    for (top[0..nodes.len], 0..) |*x, i| x.* = sampler.argmax(r.lg[i * V ..][0..V]);
    if (o.drafter.rows) |f| f(o.drafter.ctx, nodes, top[0..nodes.len]);
    if (alt) |f| f(o.alt.?.ctx, nodes, top[0..nodes.len]);
}

fn leading(drafts: []const u32, emitted: []const u32) usize {
    var n: usize = 0;
    while (n < drafts.len and n < emitted.len and drafts[n] == emitted[n]) n += 1;
    return n;
}
