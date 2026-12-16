//! One pass of several conversations through the GPU-resident trunk (batch_dev.zig): each
//! stream adds its rows (its pending token, then any drafts). Projections, the shared
//! expert and the head run on all rows; GDN on each stream's own VRAM state; attention on
//! each stream's mirror (or the CPU core); routed experts once per layer for all rows, from
//! resident layers and the VRAM cache as Dev.step takes them, the rest on the CPU. A
//! stream with drafts keeps its round's saves for batch_dev.keep (as round_dev for one).
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const devstep = @import("devstep.zig");
const Dev = devstep.Dev;
const GdnDev = devstep.GdnDev;
const prefill = @import("prefill.zig");
const prefill_dev = @import("prefill_dev.zig");
const attn = @import("attn.zig");
const ple = @import("ple.zig");
const moe = @import("moe.zig");
const route_trace = @import("route_trace.zig");
const xcache = @import("xcache.zig");
const round_x = @import("round_x.zig");
const bpx = @import("bpx.zig");
const defer_rows = @import("defer_rows.zig");
const batch_pp = @import("batch_pp.zig");
const gdn_round = @import("gdn_round.zig");
const gdn_tree = @import("gdn_tree.zig");
const bd_zig = @import("batch_dev.zig");
const BatchDev = bd_zig.BatchDev;
const Item = bd_zig.Item;
const Slot = bd_zig.Slot;
const Ptr = hal.DevPtr;
const off = Dev.off;
const grid = Dev.grid;
const row = prefill.row;

/// Graph banks (Gpu.stepBeginAt): bank + rows, past round_dev's.
pub const bank = 200;
const max_graph_rows = 16;

pub fn run(b: *BatchDev, m: *const Model, items: []const Item, logits: []f32, streams: ?[]f32) !void {
    if (items.len > bd_zig.max_streams) return error.TooManyStreams;
    const c = &m.cfg;
    const d = b.d;
    const gpu = d.gpu;
    try b.quiesce();
    var n: usize = 0;
    var slots: [bd_zig.max_streams]*Slot = undefined;
    for (items, 0..) |it, i| {
        for (it.tokens) |t| if (t >= c.vocab_size) return error.TokenOutOfRange;
        const s = b.find(it.st) orelse return error.NotAttached;
        if (s.where != .slot) return error.NotInSlot;
        if (it.tokens.len > 1 and s.scap < it.tokens.len) return error.NoSaves;
        s.o = n;
        s.len = it.tokens.len;
        s.p0 = it.st.pos;
        slots[i] = s;
        n += it.tokens.len;
    }
    const ss = slots[0..items.len];
    try b.ensure(m, n);
    if (d.xc) |x| try x.reserveRows(n);
    if (d.dfr) |f| try f.beginRows(d, m, items[0].st, n);
    errdefer if (d.dfr) |f| f.abort();
    // the mirrors before any launch (building syncs); a stream with drafts takes its
    // mirror whole or the CPU core (a part on the CPU would land rows before keep)
    for (items, ss) |it, s| {
        s.ga = null;
        const a = b.mirror(m, s) orelse continue;
        if (!a.stale and a.pos != it.st.pos) try a.sync(it.st);
        if (a.readyFor(it.st, s.len) and (s.len == 1 or a.full())) s.ga = a;
    }
    // ZINC_KV_VRAM_ONLY: never the CPU core (decode.onDevice drops such streams first)
    for (ss) |s| try @import("attn_dev.zig").require(s.ga, devstep.gpu_attn);
    errdefer for (ss) |s| if (s.ga) |a| {
        a.stale = true;
    };
    // a GPU PLE step may hold a stream's rings in VRAM: save/plePart below read the host
    for (items) |it| try d.plePull(it.st);
    for (items, ss) |it, s| if (s.len > 1) try save(b, m, it.st, s);
    for (ss) |s| {
        if (s.ga == null) b.cpu_rows += s.len else b.mirror_rows += s.len;
    }
    if (d.xc) |x| x.beginToken();
    const pp = batch_pp.split(b, m, items); // before any launch (it may allocate)
    gpu.stepBeginAt(if (pp != null) batch_pp.bank + n else bank + n);
    const graphs = gpu.graphs_on;
    if (n > max_graph_rows) gpu.graphs_on = false;
    defer gpu.graphs_on = graphs;
    errdefer gpu.segAbort();
    d.gdn_on_dev = true;
    defer d.gdn_on_dev = false;
    const saved = d.gdn;
    const swap = try b.gpa.dupe(?GdnDev, saved);
    defer b.gpa.free(swap);
    d.gdn = swap;
    defer d.gdn = saved;

    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const V = c.vocab_size;
    const bf = &d.pf;
    const ch = &b.sc.?.ch;
    for (items, ss) |it, s| for (it.tokens, 0..) |tok, j| {
        it.st.embed(m.embed, tok, s.p0 + j, it.st.x[0..H]);
        for (0..c.hc_count) |k| @memcpy(row(ch.streams, s.o + j, H4)[k * H ..][0..H], it.st.x[0..H]);
    };
    try gpu.put(bf.streams, ch.streams[0 .. n * H4]);
    for (items, ss) |it, s| if (s.ga) |a| try a.beginRound(it.st, &.{s.len});
    const all: Part = .{ .items = items, .ss = ss, .r0 = 0, .n = n };
    var pending: ?prefill_dev.PendingInj = null;
    if (pp) |h| try batch_pp.layers(b, m, .{
        .{ .items = items[0..h], .ss = ss[0..h], .r0 = 0, .n = ss[h].o },
        .{ .items = items[h..], .ss = ss[h..], .r0 = ss[h].o, .n = n - ss[h].o },
    }, swap, saved) else for (m.layers, 0..) |*layer, li| {
        try trunk(b, m, all, li, swap, saved, pending);
        pending = null;
        if (devstep.serial_shared) try shared(d, bf, c, &layer.moe, n, true);
        try experts(b, m, all, li, null);
        if (d.dfr) |f| {
            try defer_rows.land(f, d, li, layer.moe.bp, ch.xs[0 .. n * H], bf.inj, n);
            try finish(b, m, all, li);
        } else {
            pending = .{ .y = bf.y, .shy = bf.shy, .scale = bf.scale };
        }
    }
    try prefill_dev.preAdd(d, bf, c, &m.mixer, d.mixer_norm, n, false, pending);
    if (d.qd) |q| try q.apply(gpu, bf.x, n);
    try gpu.mmDev(m.lm_head, n, bf.x, b.logits);
    for (ss) |s| if (s.ga) |a| try a.sendRound(s.len);
    try gpu.get(ch.streams[0 .. n * H4], bf.streams);
    try hal.Backend.download(std.mem.sliceAsBytes(logits[0 .. n * V]), b.logits, gpu.stream);
    if (streams) |out| @memcpy(out[0 .. n * H4], ch.streams[0 .. n * H4]);
    for (items, ss) |it, s| {
        const st = it.st;
        @memcpy(st.streams, row(ch.streams, s.o + s.len - 1, H4));
        if (s.len > 1) { // keep lands the kept rows (the CPU core put them all in already)
            st.pos = if (s.ga == null) s.p0 + s.len else s.p0;
            continue;
        }
        if (s.ga) |a| try a.landNode(st, 0, s.p0);
        st.pos = s.p0 + 1;
    }
    if (d.xc) |x| try x.flushFills();
    b.steps += 1;
    b.rows += n;
}

/// A run of the round's rows, [r0, r0 + n): its streams' (all, or a ping-pong half).
pub const Part = struct { items: []const Item, ss: []const *Slot, r0: usize, n: usize };

/// bf from row r0 on (every buffer; o is [n][vd] in GDN layers, [n][q_dim] in attention:
/// not through a view).
pub fn view(bf: *const prefill_dev.Bufs, c: anytype, r0: usize) prefill_dev.Bufs {
    var v = bf.*;
    const sz = prefill_dev.Bufs.sizes(c);
    const fs = @typeInfo(prefill_dev.Bufs).@"struct".field_names;
    comptime std.debug.assert(fs.len == sz.len + 1 and std.mem.eql(u8, fs[0], "cap"));
    inline for (fs[1..], 0..) |f, i| @field(v, f) += r0 * sz[i] * 4;
    return v;
}

/// Part p's layer li up to its router logits: hyper-connections, the mixer (GDN on each
/// stream's VRAM state, attention on its mirror or the CPU core), the router.
pub fn trunk(b: *BatchDev, m: *const Model, p: Part, li: usize, swap: []?GdnDev, saved: []const ?GdnDev, pending_in: ?prefill_dev.PendingInj) !void {
    const c = &m.cfg;
    const d = b.d;
    const gpu = d.gpu;
    const bf = &d.pf;
    const ch = &b.sc.?.ch;
    const layer = &m.layers[li];
    const n = p.n;
    var v = view(bf, c, p.r0);
    const vd = c.num_v_heads * c.v_head_dim;
    const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
    const nv = c.num_v_heads;
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const pw = bd_zig.projWidth(c);
    var pending = pending_in;
    if (layer.ple) |*pl| {
        if (pending) |pj| {
            try prefill_dev.finishPending(d, &v, c, n, pj);
            pending = null;
        }
        try plePart(b, c, p, pl, li); // (a wait: no overlap in this layer)
    }
    try prefill_dev.preAdd(d, &v, c, &layer.attn_hc, d.attn_norm[li], n, true, pending);
    switch (layer.kind) {
        .linear_attention => {
            const g = &layer.gdn.?;
            const gp = b.gproj[li].?;
            try gpu.mmDev(g.qkv, n, v.x, off(gp.raw, p.r0 * cd));
            try gpu.mmDev(g.z, n, v.x, off(gp.z, p.r0 * vd));
            try gpu.mmDev(g.a, n, v.x, off(gp.a, p.r0 * nv));
            try gpu.mmDev(g.b, n, v.x, off(gp.b, p.r0 * nv));
            for (p.items, p.ss) |it, s| { // each stream on its own state
                const raw = off(gp.raw, s.o * cd);
                const z = off(gp.z, s.o * vd);
                const ga = off(gp.a, s.o * nv);
                const gb = off(gp.b, s.o * nv);
                if (s.len > 1) {
                    const x = &s.gsave[li].?;
                    x.raw = raw;
                    x.z = z;
                    x.a = ga;
                    x.b = gb;
                }
                swap[li] = s.gdn[li];
                if (s.len > 1 and s.gtree) {
                    try gdn_tree.run(d, c, li, s.len, 0, raw, z, ga, gb, off(bf.o, s.o * vd), off(bf.qkv, s.o * cd), s.gsave[li].?.s);
                } else try d.gdnRun(c, li, &it.st.layers[li].gdn.?, s.len, raw, z, ga, gb, off(bf.o, s.o * vd), off(bf.qkv, s.o * cd));
            }
            swap[li] = saved[li];
            try gpu.mmDev(g.out, n, off(bf.o, p.r0 * vd), v.y);
        },
        .indexed_attention => {
            const a = &layer.attn.?;
            try gpu.mmDevMany(&.{ a.q, a.k, a.v, a.idx }, n, v.x, off(b.proj, p.r0 * pw));
            var cpu = false;
            for (p.ss) |s| {
                if (s.ga != null and s.ga.?.has(li)) {
                    try s.ga.?.layerRange(li, 0, s.len, b.proj + s.o * pw * 4, bf.o + s.o * q_dim * 4);
                } else cpu = true;
            }
            if (cpu) {
                try gpu.get(b.hproj[p.r0 * pw ..][0 .. n * pw], off(b.proj, p.r0 * pw));
                const hp = b.hproj;
                for (p.items, p.ss) |it, s| {
                    if (s.ga != null and s.ga.?.has(li)) continue;
                    const st = it.st;
                    const as = &st.layers[li].attn.?;
                    for (0..s.len) |j| {
                        const r = hp[(s.o + j) * pw ..][0..pw];
                        st.pos = s.p0 + j;
                        st.ropeAt(st.pos3(st.pos), st.cos, st.sin);
                        try attn.core(c, st, a, as, li, r[0 .. 2 * q_dim], r[2 * q_dim ..][0..kv_dim], r[2 * q_dim + kv_dim ..][0..kv_dim], r[2 * q_dim + 2 * kv_dim ..], row(ch.o, s.o + j, q_dim));
                        if (s.len > 1) @memcpy(s.asave[li].?.tails[j * as.tail.len ..][0..as.tail.len], as.tail);
                    }
                    st.pos = s.p0;
                    try gpu.put(off(bf.o, s.o * q_dim), ch.o[s.o * q_dim ..][0 .. s.len * q_dim]);
                }
            }
            try gpu.mmDev(a.o, n, off(bf.o, p.r0 * q_dim), v.y);
        },
    }
    try prefill_dev.preAdd(d, &v, c, &layer.mlp_hc, d.mlp_norm[li], n, true, .{ .y = v.y });
    try gpu.mmDev(layer.moe.router, n, v.x, v.logits);
}

/// Part p's layer li after its routed experts: + the gated shared expert, the inject.
pub fn finish(b: *BatchDev, m: *const Model, p: Part, li: usize) !void {
    const c = &m.cfg;
    const d = b.d;
    var v = view(&d.pf, c, p.r0);
    if (d.dfr) |f| try defer_rows.inject(f, d, c, li, v.streams, p.n);
    try prefill_dev.finishPending(d, &v, c, p.n, .{ .y = v.y, .shy = v.shy, .scale = v.scale });
}

/// What part p's experts at layer li need on the host: nothing (resident, routed on the
/// GPU), the router logits (resident), or the logits and x.
pub const Need = enum { none, logits, both };

pub fn needs(b: *BatchDev, m: *const Model, p: Part, li: usize) Need {
    const l = layerOf(b, m, p.items, li);
    if (!l.res) return .both;
    return if (l.groute) .none else .logits;
}

const Layer = struct { xc: ?*xcache.XCache, res: bool, groute: bool };

fn layerOf(b: *BatchDev, m: *const Model, items: []const Item, li: usize) Layer {
    const c = &m.cfg;
    const mo = &m.layers[li].moe;
    // 8-bit layers are not cached (bpx.cacheable): the CPU's
    var plain = mo.bp == null or !bpx.cacheable(mo.bp.?) or !b.d.gpu.act8 or c.hidden_size % 64 != 0;
    var thin = false; // tracing, counting or thinning: the CPU routes
    for (items) |it| {
        plain = plain or it.st.bf16_experts;
        thin = thin or route_trace.on() or it.st.trace != null or it.st.route_hist != null or it.st.min_expert_w != 0;
    }
    const xc = if (plain) null else b.d.xc;
    const res = if (xc) |x| x.resident(li) else false;
    return .{ .xc = xc, .res = res, .groute = res and !devstep.cpu_route and !thin and c.top_k <= 32 };
}

/// Host inputs already landed (ping-pong): [n][E] router logits, [n][H] x.
pub const Host = struct { logits: []f32, x: []f32 };

/// Before a stream's round with drafts: its PLE state copied, and its GDN state in VRAM
/// with ZINC_GDN_SNAP (else the round's pass leaves it alone: gdn_tree).
fn save(b: *BatchDev, m: *const Model, st: *const State, s: *Slot) !void {
    s.gtree = !gdn_round.old();
    if (!s.gtree or gdn_tree.scratchFloats(&m.cfg) > 0) try b.stateSaves(s);
    for (st.layers, s.gsave, s.psave, s.gdn) |*ls, g, *p, gd| {
        if (g) |x| if (!s.gtree) {
            try b.d.gpu.copy(x.s, gd.?.s, b.slen);
            try b.d.gpu.copy(x.hist, gd.?.hist, b.hlen);
        };
        if (p.*) |*x| {
            @memcpy(x.hist, ls.ple.?.hist);
            @memcpy(x.ring, ls.ple.?.ring);
            x.next = ls.ple.?.next;
        }
    }
}

/// The PLE layer on part q's rows, down to the host and back: each stream's n-gram history
/// and ring its own, the projections shared; a stream with drafts records each node's ring
/// slot for keep.
fn plePart(b: *BatchDev, c: anytype, q: Part, p: anytype, li: usize) !void {
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const E = c.ple_embed_dim;
    const ch = &b.sc.?.ch;
    const gpu = b.d.gpu;
    const n = q.n;
    const rs = view(&b.d.pf, c, q.r0).streams;
    try gpu.get(ch.streams[q.r0 * H4 ..][0 .. n * H4], rs);
    for (q.items, q.ss) |it, s| ple.gatherChunk(c, it.st, p, &it.st.layers[li].ple.?, it.tokens, ch.emb[s.o * E ..][0 .. s.len * E]);
    q.items[0].st.matmats(&.{ p.key, p.value }, n, ch.emb[q.r0 * E ..][0 .. n * E], &.{ ch.pkey[q.r0 * H4 ..][0 .. n * H4], ch.pval[q.r0 * H ..][0 .. n * H] });
    for (q.items, q.ss) |it, s| {
        const ps = &it.st.layers[li].ple.?;
        for (0..s.len) |j| ple.core(c, p, ps, row(ch.streams, s.o + j, H4), row(ch.pkey, s.o + j, H4), row(ch.pval, s.o + j, H), it.st.ple_b);
        if (s.len == 1) continue;
        const x = s.psave[li].?;
        const frames = ps.ring.len / H4;
        for (0..s.len) |j| @memcpy(x.nodes[j * H4 ..][0..H4], ps.ring[(x.next + j) % frames * H4 ..][0..H4]);
    }
    try gpu.put(rs, ch.streams[q.r0 * H4 ..][0 .. n * H4]);
}

/// Part p's routed experts into its rows of bf.y: resident layers on the GPU (routed there
/// when allowed), cached experts on the GPU, the rest on the CPU (deferring as Dev.step).
/// host: its inputs already landed and its shared expert queued (ping-pong).
pub fn experts(b: *BatchDev, m: *const Model, p: Part, li: usize, host: ?Host) !void {
    const c = &m.cfg;
    const d = b.d;
    const gpu = d.gpu;
    const n = p.n;
    const bf = view(&d.pf, c, p.r0);
    const ch = &b.sc.?.ch;
    const H = c.hidden_size;
    const E = c.num_experts;
    const k = c.top_k;
    const mo = &m.layers[li].moe;
    const st0 = p.items[0].st;
    const l = layerOf(b, m, p.items, li);
    const xc = l.xc;
    if (xc) |x| x.setLayer(mo.bp.?); // this layer's formats (as Dev.step)
    if (d.xc) |x| x.note(li, n * k); // (uncached layers too: misses)
    const res = l.res;
    if (d.dfr) |f| f.on = false; // until split says otherwise
    var mb = ch.mb; // this part's rows
    mb.logits = mb.logits[p.r0 * E ..];
    mb.sel = mb.sel[p.r0 * k ..];
    mb.wts = mb.wts[p.r0 * k ..];
    var xs = ch.xs[p.r0 * H ..][0 .. n * H];
    const ys = ch.ys[p.r0 * H ..][0 .. n * H];
    if (l.groute) { // nothing comes back
        // batched rows: the shared expert beside the routed experts' launches (overlap,
        // when the multi-row call below will run); otherwise up front, as before
        var sd: ?xcache.Side = null;
        var ss: SharedSide(@TypeOf(c), @TypeOf(mo)) = .{ .d = d, .bf = &bf, .c = c, .mo = mo, .n = n, .scale = true };
        const lap = host == null and !devstep.serial_shared and xcache.rowsBatched() and n >= 2 and xc.?.canBatchRows(mo.bp.?.rot != null) and k <= xcache.max_hits;
        if (lap) {
            if (b.rx == null and gpu.mode == .direct) _ = b.scratch(H) catch {};
        }
        const will_batch = lap and b.rx != null and n <= b.rx.?.b_cap;
        if (host == null and !devstep.serial_shared and !will_batch) try shared(d, &bf, c, mo, n, true);
        if (xcache.rowsBatched()) {
            try xc.?.routeRows(bf.logits, E, k, c.norm_topk_prob, n);
            var batched = false;
            if (n >= 2 and xc.?.canBatchRows(mo.bp.?.rot != null)) {
                if (b.rx == null and gpu.mode == .direct) _ = b.scratch(H) catch {};
                if (b.rx) |*rx| if (n <= rx.b_cap) {
                    const gu_seed: ?u32 = if (mo.bp.?.rot) |rt| rt.gu_seed else null;
                    const dn_seed: ?u32 = if (mo.bp.?.rot) |rt| rt.dn_seed else null;
                    try xc.?.quantRows(bf.x, rx.xq, rx.xs, n, gu_seed);
                    if (will_batch) {
                        sd = .{ .ctx = &ss, .f = SharedSide(@TypeOf(c), @TypeOf(mo)).step, .n = 3 };
                        xcache.side = &sd.?;
                    }
                    xc.?.runRoutedRowsBatch(li, n, k, rx.xq, rx.xs, rx.b_gu, rx.b_aq, rx.b_as, rx.b_grp, rx.yk, bf.y, dn_seed) catch |e| {
                        xcache.side = null; // never leave the side armed past this call
                        return e;
                    };
                    batched = true;
                    if (sd) |*s| {
                        xcache.side = null;
                        try s.finish();
                    }
                };
            }
            if (!batched) for (0..n) |r| {
                const q = try rowX(b, xc.?, mo, H, p.r0 + r);
                try xc.?.runRoutedRow(li, r, k, q[0], q[1], off(bf.y, r * H));
            };
        } else for (0..n) |r| {
            const q = try rowX(b, xc.?, mo, H, p.r0 + r);
            try xc.?.route(off(bf.logits, r * E), E, k, c.norm_topk_prob);
            try xc.?.runRouted(li, q[0], q[1], off(bf.y, r * H));
        }
        return;
    }
    if (host) |h| {
        mb.logits = h.logits;
        xs = h.x;
    } else {
        try gpu.get(mb.logits[0 .. n * E], bf.logits); // the wait, then x (idle stream)
        if (!res) try hal.Backend.download(std.mem.sliceAsBytes(xs), bf.x, gpu.stream);
        try sharedBeside(d, &bf, c, mo, n, true);
    }
    if (res) {
        moe.routeBatch(c, li, &mb, n);
        for (0..n) |r| {
            var es: [xcache.max_hits]u32 = undefined;
            for (mb.sel[r * k ..][0..k], 0..) |e, i| es[i] = @intCast(e);
            const q = try rowX(b, xc.?, mo, H, p.r0 + r);
            try xc.?.runLayer(li, es[0..k], mb.wts[r * k ..][0..k], q[0], q[1], off(bf.y, r * H));
        }
        return;
    }
    const cached = if (xc) |x| x.quota > 0 else false;
    if (!cached) {
        try defer_rows.routed(d.dfr, c, st0, m, li, res, &mb, n, xs, ys);
        return gpu.put(bf.y, ys);
    }
    // hits leave the CPU's share (weight 0 there) for the cache; misses may fill it
    moe.routeBatch(c, li, &mb, n);
    if (st0.routes) |g| g.put(li, n, mb.sel, k); // (a stream alone logs: spec_sel)
    if (d.dfr) |f| try defer_rows.split(f, m, st0, li, res, &mb, n); // deferred: weight 0
    // each row summed as the CPU sums it (round_x.mixed): the cache changes no bit
    const R = struct {
        b: *BatchDev,
        x: *xcache.XCache,
        mo: @TypeOf(mo),
        H: usize,
        r0: usize,
        pub fn row(r: @This(), i: usize) ![2]Ptr {
            return rowX(r.b, r.x, r.mo, r.H, r.r0 + i);
        }
        pub fn xIn(r: @This()) Ptr {
            return off(r.b.d.pf.x, r.r0 * r.H);
        }
    };
    _ = try round_x.mixed(d, xc.?, try b.scratch(H), c, st0, mo, li, &mb, n, xs, false, true, R{ .b = b, .x = xc.?, .mo = mo, .H = H, .r0 = p.r0 }, bf.y);
}

/// The gated shared expert's parts for n rows (add_sig adds them); scale: its gate's input
/// too (not when it ran with the router, as they went up together).
pub fn shared(d: *Dev, bf: *const prefill_dev.Bufs, c: anytype, mo: anytype, n: usize, scale: bool) !void {
    for (0..3) |i| try sharedStep(d, bf, c, mo, n, scale, i);
}

/// shared in three steps: 0 gate | up (| scale), 1 silu (and down's int8 x), 2 down.
pub fn sharedStep(d: *Dev, bf: *const prefill_dev.Bufs, c: anytype, mo: anytype, n: usize, scale: bool, i: usize) !void {
    const gpu = d.gpu;
    if (i == 0) {
        if (scale) {
            try gpu.mmDevEach(&.{ mo.sh_gate, mo.sh_up, mo.sh_scale }, n, bf.x, &.{ bf.sg, bf.su, bf.scale });
        } else try gpu.mmDevEach(&.{ mo.sh_gate, mo.sh_up }, n, bf.x, &.{ bf.sg, bf.su });
        return;
    }
    if (i == 2) return gpu.mmDev(mo.sh_down, n, bf.sg, bf.shy);
    var sg = bf.sg;
    var su = bf.su;
    var S: u32 = @intCast(c.shared_inter * n);
    if (try gpu.rowsQ(bf.sg, c.shared_inter, n)) |q| { // (and down's int8 x)
        var xq = q.xq;
        var xs = q.xs;
        var ps = [_]?*anyopaque{ &sg, &su, &xq, &xs, &S };
        try gpu.launch(d.k.silu_q, .{ (S / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &ps);
    } else {
        var ps = [_]?*anyopaque{ &sg, &su, &S };
        try gpu.launch(d.k.silu_mul, grid(S), .{ 256, 1, 1 }, 0, &ps);
    }
}

/// The shared expert as an xcache.Side beside the multi-row routed experts: step 0
/// (gate | up) beside its first launch, silu beside the second, down beside the third
/// (they read only bf.x and their own buffers).
pub fn SharedSide(comptime C: type, comptime Mo: type) type {
    return struct {
        d: *Dev,
        bf: *const prefill_dev.Bufs,
        c: C,
        mo: Mo,
        n: usize,
        scale: bool,
        const Self = @This();
        pub fn step(ctx: *anyopaque, i: usize) anyerror!void {
            const s: *Self = @ptrCast(@alignCast(ctx));
            try sharedStep(s.d, s.bf, s.c, s.mo, s.n, s.scale, i);
        }
    };
}

/// Once the CPU has the router logits and x: the shared expert sent now, so it runs
/// while the CPU runs the routed experts, as in Dev.step (ZINC_SERIAL_SHARED: before).
pub fn sharedBeside(d: *Dev, bf: *const prefill_dev.Bufs, c: anytype, mo: anytype, n: usize, scale: bool) !void {
    if (devstep.serial_shared) return;
    try shared(d, bf, c, mo, n, scale);
    try d.gpu.segEnd();
}

/// Row r's x as the expert kernels take it: int8 per 64 (rotated for rotated experts).
fn rowX(b: *BatchDev, x: *xcache.XCache, mo: anytype, H: usize, r: usize) ![2]Ptr {
    const gpu = b.d.gpu;
    try gpu.copy(b.xrow, off(b.d.pf.x, r * H), H);
    if (mo.bp.?.rot) |rt| {
        try x.rot.?.x(b.xrow, rt.gu_seed);
        x.rot_seed = rt.dn_seed;
        return .{ x.rot.?.xq, x.rot.?.xs };
    }
    return x.quantIn(b.xrow);
}
