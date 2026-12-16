//! Several conversations on the GPU-resident trunk. Each decoding stream has a slot: its
//! GDN state in VRAM, its own attention mirror (attn_dev.zig; the mirrors share the plan's
//! budget), and, once it drafts, VRAM copies to cut a speculative round back. Dev's one set
//! of GDN buffers holds the `resident` stream, which steps alone as before (Dev.step and
//! its graphs; verify_dev rounds). Together, streams go through batch_round.zig: each adds
//! its pending token and drafts, and a stream with drafts is cut back by `keep`.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const devstep = @import("devstep.zig");
const Dev = devstep.Dev;
const GdnDev = devstep.GdnDev;
const attn_dev = @import("attn_dev.zig");
const AttnDev = attn_dev.AttnDev;
const verify_dev = @import("verify_dev.zig");
const gdn_round = @import("gdn_round.zig");
const gdn_tree = @import("gdn_tree.zig");
const batch = @import("batch.zig");
const round_x = @import("round_x.zig");
const Ptr = hal.DevPtr;

/// Where a stream's GDN state is: host, its slot, or Dev's buffers (resident).
pub const Where = enum { host, slot, resident };

/// A stream's input to a round: its pending token, then its drafts.
pub const Item = struct { st: *State, tokens: []const u32 };
/// Streams a round's stack arrays hold; serve clamps --sessions to it, the guards refuse more.
pub const max_streams = 64;

pub const Slot = struct {
    st: ?*State = null,
    where: Where = .host,
    gdn: []?GdnDev = &.{}, // s and hist its own, the rest Dev's
    ad: ?*AttnDev = null, // its attention mirror
    // a round's cut-back copies (made on its first draft): GDN state, open groups, PLE
    gsave: []?verify_dev.GdnSave = &.{},
    asave: []?verify_dev.AttnSave = &.{},
    psave: []?verify_dev.PleSave = &.{},
    scap: usize = 0, // tokens they hold
    arena: ?std.heap.ArenaAllocator = null,
    // the current round's
    p0: usize = 0,
    o: usize = 0, // first row
    len: usize = 0,
    ga: ?*AttnDev = null, // its mirror, when the round runs attention there
    gtree: bool = false, // the round's GDN ran without copies (gdn_tree)
};

/// A GDN layer's projections for a round's rows (keep reruns from them).
pub const Proj = struct { raw: Ptr, z: Ptr, a: Ptr, b: Ptr };

pub const BatchDev = struct {
    gpa: std.mem.Allocator,
    d: *Dev,
    slots: std.ArrayList(*Slot) = .empty,
    resident: ?*State = null,
    // round buffers for up to cap rows
    sc: ?batch.Scratch = null,
    cap: usize = 0,
    proj: Ptr = 0, // [cap][q | k | v | idx]
    logits: Ptr = 0, // [cap][vocab]
    hproj: []f32 = &.{},
    gproj: []?Proj = &.{},
    xrow: Ptr = 0, // a row's x on its way to the expert cache
    rx: ?round_x.Scratch = null, // cached experts' rows (made on first use: scratch)
    owned: std.ArrayList(Ptr) = .empty, // what the round buffers hold
    steps: u64 = 0, // rounds run
    rows: u64 = 0, // their rows
    on_host: u64 = 0, // streams that got no VRAM slot
    mirror_rows: u64 = 0, // rows whose attention ran on their mirror, or the CPU core
    cpu_rows: u64 = 0,
    pingpong: bool = true, // rounds as two halves in turn (batch_pp.zig); ZINC_PINGPONG=0 off
    pp_rounds: u64 = 0,
    pp: @import("batch_pp.zig").Bufs = .{},
    /// VRAM left free when making a slot (the desktop, scratch).
    margin: u64 = 256 << 20,
    /// Most streams with GDN slots (tests: some streams without one).
    max_slots: usize = std.math.maxInt(usize),
    slen: usize, // floats of a layer's GDN state and conv history
    hlen: usize,

    pub fn init(gpa: std.mem.Allocator, d: *Dev, m: *const Model) BatchDev {
        const c = &m.cfg;
        const cd = 2 * c.num_k_heads * c.k_head_dim + c.num_v_heads * c.v_head_dim;
        if (d.ad) |a| a.dropMirror(); // the streams' own mirrors take its place
        return .{ .gpa = gpa, .d = d, .slen = c.num_v_heads * c.k_head_dim * c.v_head_dim, .hlen = (c.conv_kernel - 1) * cd, .pingpong = if (libc.getenv("ZINC_PINGPONG")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true };
    }

    pub fn deinit(b: *BatchDev) void {
        for (b.slots.items) |s| {
            b.freeSlot(s);
            b.gpa.destroy(s);
        }
        b.slots.deinit(b.gpa);
        b.freeBufs();
        b.owned.deinit(b.gpa);
        b.pp.deinit(b.d.gpu);
        b.* = undefined;
    }

    /// st's VRAM GDN state back on the host (its slot stays): so a host snapshot
    /// taken now is the state the round started from, and a host replay after a
    /// GPU failure starts from the right recurrent state.
    pub fn landGdn(b: *BatchDev, st: *State) !void {
        const s = b.find(st) orelse return;
        try b.d.plePull(st);
        switch (s.where) {
            .host => {},
            .slot => for (st.layers, s.gdn) |*ls, g| if (g) |x| {
                try b.d.gpu.get(ls.gdn.?.s, x.s);
                try b.d.gpu.get(ls.gdn.?.hist, x.hist);
            },
            .resident => try b.d.pull(st),
        }
    }

    fn freeSlot(b: *BatchDev, s: *Slot) void {
        for (s.gdn) |g| if (g) |x| {
            b.d.gpu.freeDev(x.s);
            b.d.gpu.freeDev(x.hist);
        };
        b.gpa.free(s.gdn);
        s.gdn = &.{};
        b.freeSaves(s);
        if (s.ad) |a| a.deinit();
        s.ad = null;
    }

    fn freeSaves(b: *BatchDev, s: *Slot) void {
        for (s.gsave) |g| if (g) |x| if (x.s != 0) b.d.gpu.freeDev(x.s);
        b.gpa.free(s.gsave);
        s.gsave = &.{};
        if (s.arena) |*a| a.deinit();
        s.arena = null;
        s.asave = &.{};
        s.psave = &.{};
        s.scap = 0;
    }

    fn freeBufs(b: *BatchDev) void {
        if (b.sc) |*s| s.deinit();
        b.sc = null;
        for (b.owned.items) |p| b.d.gpu.freeDev(p);
        b.owned.clearRetainingCapacity();
        b.gpa.free(b.hproj);
        b.gpa.free(b.gproj);
        b.hproj = &.{};
        b.gproj = &.{};
        b.proj = 0;
        b.logits = 0;
        b.xrow = 0;
        if (b.rx) |r| b.gpa.free(r.host);
        b.rx = null;
        b.cap = 0;
    }

    /// The cached experts' rows for cap rows (round_x.mixed), made once a round needs them.
    pub fn scratch(b: *BatchDev, H: usize) !*round_x.Scratch {
        if (b.rx == null) {
            const A = struct {
                b: *BatchDev,
                pub fn alloc(s: @This(), _: *Dev, n: usize) !Ptr {
                    return s.b.alloc(n);
                }
            };
            b.rx = try round_x.Scratch.make(A{ .b = b }, b.d, b.gpa, H, b.cap);
        }
        return &b.rx.?;
    }

    pub fn find(b: *BatchDev, st: *const State) ?*Slot {
        for (b.slots.items) |s| if (s.st == st) return s;
        return null;
    }

    /// Where st's GDN state is (host if not attached).
    pub fn where(b: *BatchDev, st: *const State) Where {
        return if (b.find(st)) |s| s.where else .host;
    }

    /// Whether st has a VRAM slot holding its state (it may sit in Dev's buffers now):
    /// it can join device rounds. A slot whose uploads failed sits at .host: no.
    pub fn slotted(b: *BatchDev, st: *const State) bool {
        const s = b.find(st) orelse return false;
        return s.gdn.len > 0 and s.where != .host;
    }

    /// The GPU failed: free every slot's device state without touching the dead
    /// context, clear the round buffers, and mark all streams host-resident.
    /// States rewind from their snapshots (their VRAM GDN copies are gone with it).
    pub fn retireAll(b: *BatchDev) void {
        b.d.retire();
        for (b.slots.items) |s| {
            for (s.gdn) |g| if (g) |x| {
                b.d.gpu.freeDev(x.s);
                b.d.gpu.freeDev(x.hist);
            };
            b.gpa.free(s.gdn);
            s.gdn = &.{};
            b.freeSaves(s);
            if (s.ad) |a| {
                a.dropMirror();
                a.deinit();
                s.ad = null;
            }
            s.where = .host;
            s.ga = null;
            s.len = 0;
        }
        b.resident = null;
        b.freeBufs();
        b.pp.deinit(b.d.gpu);
        b.pp = .{};
        std.debug.print("zn: GPU retired: decode continues on the host\n", .{});
    }

    /// VRAM a round of n rows has yet to take: round buffers past the current ones and
    /// prefill's chunk buffers (shared with rounds) past theirs. What is already held
    /// (stream slots, saves, buffers) is not asked for again (D5: the cache paid twice).
    pub fn growBytes(b: *const BatchDev, m: *const Model, n: usize) u64 {
        const c = &m.cfg;
        var need = b.d.pf.growBytes(c, n);
        if (n <= b.cap) return need;
        const vd = c.num_v_heads * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        need += 4 * (n * (projWidth(c) + c.vocab_size) + c.hidden_size);
        for (m.layers) |l| if (l.gdn != null) {
            need += 4 * n * (cd + vd + 2 * c.num_v_heads);
        };
        return need;
    }

    /// VRAM attach(st) will take: a GDN state slot, unless st has one or the free slot
    /// it would get still holds its own.
    pub fn attachBytes(b: *const BatchDev, st: *const State) u64 {
        for (b.slots.items) |s| if (s.st == st) return 0;
        for (b.slots.items) |s| if (s.st == null) return if (s.gdn.len > 0) 0 else b.gdnBytes();
        return b.gdnBytes();
    }

    fn gdnBytes(b: *const BatchDev) u64 {
        var need: u64 = 0;
        for (b.d.gdn) |g| need += if (g != null) (b.slen + b.hlen) * 4 else 0;
        return need;
    }

    /// Before taking `need` more bytes: the expert cache gives back what free VRAM less
    /// `margin` cannot cover (the oom_hook, at plan time so nothing fails halfway).
    pub fn reclaim(b: *const BatchDev, need: u64) void {
        const free = b.d.gpu.freeVram();
        if (need == 0 or need +| b.margin <= free) return; // (tests set margin to maxInt: no slot)
        if (hal.oom_hook) |h| _ = h(@intCast((need +| b.margin) - free));
    }

    /// st starts decoding: its host GDN state goes to a VRAM slot, or stays on the host
    /// (it then steps alone) when there is no room for one.
    pub fn attach(b: *BatchDev, st: *State) !void {
        if (b.find(st) != null) return;
        const s = for (b.slots.items) |s| {
            if (s.st == null) break s;
        } else blk: {
            const s = try b.gpa.create(Slot);
            s.* = .{};
            b.slots.append(b.gpa, s) catch |e| {
                b.gpa.destroy(s);
                return e;
            };
            break :blk s;
        };
        s.st = st;
        s.where = .host;
        // the state may have been rewound since its mirror last saw it (as Dev.push)
        if (s.ad) |a| {
            a.stale = true;
            a.off = false;
        }
        var made: usize = 0;
        for (b.slots.items) |o| made += @intFromBool(o.gdn.len > 0);
        if (s.gdn.len == 0) (if (made < b.max_slots) b.makeGdn(s) else error.OutOfMemory) catch {
            b.on_host += 1; // no room: it steps alone from the host
            return;
        };
        for (st.layers, s.gdn) |*ls, g| if (g) |x| {
            try b.d.gpu.put(x.s, ls.gdn.?.s);
            try b.d.gpu.put(x.hist, ls.gdn.?.hist);
        };
        s.where = .slot;
    }

    fn room(b: *const BatchDev, need: u64) bool {
        return b.d.gpu.freeVram() >= need +| b.margin;
    }

    fn makeGdn(b: *BatchDev, s: *Slot) !void {
        const gpu = b.d.gpu;
        if (!b.room(b.gdnBytes())) return error.OutOfMemory;
        const gdn = try b.gpa.alloc(?GdnDev, b.d.gdn.len);
        @memset(gdn, null);
        s.gdn = gdn;
        errdefer {
            for (s.gdn) |g| if (g) |x| {
                gpu.freeDev(x.s);
                gpu.freeDev(x.hist);
            };
            b.gpa.free(s.gdn);
            s.gdn = &.{};
        }
        for (b.d.gdn, gdn) |g, *x| if (g) |shared| {
            var mine = shared;
            mine.s = try gpu.allocFor(.streams, b.slen);
            mine.hist = gpu.allocFor(.streams, b.hlen) catch |e| {
                gpu.freeDev(mine.s);
                return e;
            };
            x.* = mine;
        };
    }

    /// st stops decoding: its GDN state back on the host, its slot free (buffers kept,
    /// the mirror's rows freed: the next request rebuilds it anyway).
    pub fn detach(b: *BatchDev, st: *State) !void {
        const s = b.find(st) orelse return;
        defer s.st = null;
        try b.d.plePull(st); // (its host rings may be stale after GPU PLE steps)
        if (s.ad) |a| a.dropMirror();
        switch (s.where) {
            .host => {},
            .slot => for (st.layers, s.gdn) |*ls, g| if (g) |x| {
                try b.d.gpu.get(ls.gdn.?.s, x.s);
                try b.d.gpu.get(ls.gdn.?.hist, x.hist);
            },
            .resident => {
                try b.d.pull(st);
                b.resident = null;
            },
        }
        s.where = .host;
    }

    /// Dev's GDN buffers free for another user (prefill, a batch): the resident stream
    /// moves to its slot (or the host).
    pub fn quiesce(b: *BatchDev) !void {
        const st = b.resident orelse return;
        const s = b.find(st).?;
        try b.d.plePull(st); // (the rounds below read the host rings)
        if (s.gdn.len == 0) {
            try b.d.pull(st);
            s.where = .host;
        } else {
            for (s.gdn, b.d.gdn) |mine, shared| if (mine) |x| {
                try b.d.gpu.copy(x.s, shared.?.s, b.slen);
                try b.d.gpu.copy(x.hist, shared.?.hist, b.hlen);
            };
            s.where = .slot;
        }
        b.resident = null;
    }

    fn makeResident(b: *BatchDev, st: *State) !*Slot {
        const s = b.find(st) orelse return error.NotAttached;
        if (b.resident == st) return s;
        try b.quiesce();
        switch (s.where) {
            .host => try b.d.push(st),
            .slot => for (s.gdn, b.d.gdn) |mine, shared| if (mine) |x| {
                try b.d.gpu.copy(shared.?.s, x.s, b.slen);
                try b.d.gpu.copy(shared.?.hist, x.hist, b.hlen);
            },
            .resident => unreachable,
        }
        s.where = .resident;
        b.resident = st;
        return s;
    }

    /// s's mirror (made on first use), its budget the plan's less the other mirrors'.
    pub fn mirror(b: *BatchDev, m: *const Model, s: *Slot) ?*AttnDev {
        if (!devstep.gpu_attn or b.d.ad_failed) return null;
        if (s.ad == null) s.ad = AttnDev.forModel(b.gpa, b.d.gpu, &m.cfg, m.layers) catch |e| blk: {
            std.debug.print("gpu attention: {s}, on the CPU instead\n", .{@errorName(e)});
            b.d.ad_failed = true;
            break :blk null;
        };
        const a = s.ad orelse return null;
        var want: usize = 0;
        for (a.layers) |l| want += @intFromBool(l != null);
        const total = attn_dev.rowsBudget(attn_dev.max_cap, want * a.m.tokBytes());
        var others: usize = if (b.d.ad) |x| x.bytes() else 0;
        for (b.slots.items) |o| if (o != s) if (o.ad) |x| {
            others += x.bytes();
        };
        a.limit = total -| others;
        a.keys_ok = false; // batch rounds attend keys-only layers on the CPU: no picks
        return a;
    }

    /// Whether st's next `len` rows can attend on its mirror in a batch round (as
    /// batch_round.run decides; builds it when stale). ZINC_KV_VRAM_ONLY's gate: the
    /// stream that cannot ends alone instead of failing the whole round.
    pub fn vramReady(b: *BatchDev, m: *const Model, st: *const State, len: usize) bool {
        const s = b.find(st) orelse return !devstep.gpu_attn; // unattached: solo falls to host; VRAM-only must refuse there too
        const a = b.mirror(m, s) orelse return !devstep.gpu_attn;
        if (!a.stale and a.pos != st.pos) a.sync(st) catch return false;
        return a.readyFor(st, len) and (len == 1 or a.full());
    }

    /// One step of st alone: Dev.step (graphs, its mirror) on Dev's buffers.
    pub fn single(b: *BatchDev, m: *const Model, st: *State, token: u32, want_streams: bool) ![]const f32 {
        const s = try b.makeResident(st);
        _ = b.mirror(m, s);
        const saved = b.d.ad;
        b.d.ad = s.ad;
        defer {
            s.ad = b.d.ad;
            b.d.ad = saved;
        }
        if (b.d.ad) |a| if (a.st == st and a.pos != st.pos) try a.sync(st); // rows from batches
        b.d.want_streams = want_streams;
        defer b.d.want_streams = false;
        return (try b.d.step(m, st, token, true, null)).?;
    }

    /// Whether st alone can verify n nodes (paths of at most `longest`) in a round.
    pub fn soloReady(b: *BatchDev, m: *const Model, st: *State, n: usize, longest: usize) bool {
        return verify_dev.readyTree(m, st, b.d, n, longest);
    }

    /// st's speculative round alone (verify_dev, as Session's): segs its paths.
    pub fn soloRound(b: *BatchDev, m: *const Model, st: *State, tokens: []const u32, segs: []const usize, logits: []f32, streams: ?[]f32) !void {
        const s = try b.makeResident(st);
        _ = b.mirror(m, s);
        const saved = b.d.ad;
        b.d.ad = s.ad;
        defer {
            s.ad = b.d.ad;
            b.d.ad = saved;
        }
        try verify_dev.run(m, st, b.d, tokens, segs, logits, streams);
    }

    /// After soloRound: keep n nodes of path si.
    pub fn soloKeep(b: *BatchDev, m: *const Model, st: *State, si: usize, tokens: []const u32, n: usize) !void {
        const s = b.find(st).?;
        const saved = b.d.ad;
        b.d.ad = s.ad;
        defer b.d.ad = saved;
        try verify_dev.keep(m, st, b.d, si, tokens, n);
    }

    /// Whether st can join rounds with n tokens (drafts): in a slot, copies made to cut
    /// back (false when VRAM is short: it then joins with its pending token only).
    pub fn canDraft(b: *BatchDev, m: *const Model, st: *State, n: usize) bool {
        const s = b.find(st) orelse return false;
        if (s.where == .host or n > verify_dev.Verify.maxTokens(st)) return false;
        if (s.scap >= n) return true;
        b.makeSaves(m, s, n) catch return false;
        return true;
    }

    fn makeSaves(b: *BatchDev, m: *const Model, s: *Slot, n: usize) !void {
        const st = s.st.?;
        if (s.gsave.len == 0) {
            s.gsave = try b.gpa.alloc(?verify_dev.GdnSave, st.layers.len);
            for (st.layers, s.gsave) |ls, *g| g.* = if (ls.gdn != null) .{ .raw = 0, .z = 0, .a = 0, .b = 0 } else null;
        }
        // state copies (ZINC_GDN_SNAP) or the pass's scratch: made now if a round needs them
        if (gdn_round.old() or gdn_tree.scratchFloats(&m.cfg) > 0) try b.stateSaves(s);
        s.scap = 0; // nothing held until the new copies are made
        if (s.arena) |*a| a.deinit();
        s.arena = .init(b.gpa);
        const a = s.arena.?.allocator();
        s.asave = try a.alloc(?verify_dev.AttnSave, st.layers.len);
        s.psave = try a.alloc(?verify_dev.PleSave, st.layers.len);
        for (st.layers, s.asave, s.psave) |*ls, *at, *p| {
            at.* = if (ls.attn) |as| .{ .tails = try a.alloc(f32, n * as.tail.len) } else null;
            p.* = if (ls.ple) |ps| .{ .hist = try a.alloc(u32, ps.hist.len), .ring = try a.alloc(f32, ps.ring.len), .nodes = try a.alloc(f32, n * st.streams.len) } else null;
        }
        s.scap = n;
    }

    /// s's state-sized buffers (GDN state and history a layer), made once if VRAM allows.
    pub fn stateSaves(b: *BatchDev, s: *Slot) !void {
        var need: u64 = 0;
        for (s.gsave) |g| need += if (g != null and g.?.s == 0) (b.slen + b.hlen) * 4 else 0;
        if (need == 0) return;
        if (!b.room(need)) return error.OutOfMemory;
        try b.d.gpu.segEnd(); // allocations sync the stream
        for (s.gsave) |*g| if (g.*) |*x| if (x.s == 0) {
            const p = try b.d.gpu.allocFor(.streams, b.slen + b.hlen);
            x.s = p;
            x.hist = Dev.off(p, b.slen);
        };
    }

    /// Round buffers for n rows. Before growing them, the expert cache gives back what
    /// the new buffers need (shrink before, never after: reclaim).
    pub fn ensure(b: *BatchDev, m: *const Model, n: usize) !void {
        const c = &m.cfg;
        const need = b.growBytes(m, n);
        b.reclaim(need);
        b.d.pf.ensure(b.d, c, n) catch |e| {
            hal.noteGrowFail("batch_dev.ensure", @intCast(need));
            return e;
        };
        if (n <= b.cap) return;
        // alloc-before-free needs the owned list's pointers to stay untouched while
        // the new set is made, so the alloc helper took a list to append into.
        var owned: std.ArrayList(Ptr) = .empty;
        errdefer {
            for (owned.items) |p| b.d.gpu.freeDev(p);
            owned.deinit(b.gpa);
        }
        const GpuT = @TypeOf(b.d.gpu);
        const allocInto = struct {
            fn f(gpa: std.mem.Allocator, gpu: GpuT, list: *std.ArrayList(Ptr), n2: usize) !Ptr {
                try list.ensureUnusedCapacity(gpa, 1);
                const p = try gpu.allocFor(.streams, n2);
                list.appendAssumeCapacity(p);
                return p;
            }
        }.f;
        const pw = projWidth(c);
        const vd = c.num_v_heads * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        const nv = c.num_v_heads;
        const sc = try batch.Scratch.init(b.gpa, m, n);
        var proj: Ptr = 0;
        var logits: Ptr = 0;
        var xrow: Ptr = 0;
        var gproj: []?Proj = &[_]?Proj{};
        var hp: []f32 = &.{};
        proj = allocInto(b.gpa, b.d.gpu, &owned, n * pw) catch |e| {
            hal.noteGrowFail("batch_dev.ensure", n * pw * 4);
            return e;
        };
        logits = allocInto(b.gpa, b.d.gpu, &owned, n * c.vocab_size) catch |e| {
            hal.noteGrowFail("batch_dev.ensure", n * c.vocab_size * 4);
            return e;
        };
        xrow = allocInto(b.gpa, b.d.gpu, &owned, c.hidden_size) catch |e| {
            hal.noteGrowFail("batch_dev.ensure", c.hidden_size * 4);
            return e;
        };
        hp = try b.gpa.alloc(f32, n * pw);
        errdefer b.gpa.free(hp);
        gproj = try b.gpa.alloc(?Proj, m.layers.len);
        errdefer b.gpa.free(gproj);
        for (m.layers, gproj) |l, *g| {
            g.* = null;
            if (l.gdn == null) continue;
            const p = allocInto(b.gpa, b.d.gpu, &owned, n * (cd + vd + 2 * nv)) catch |e| {
                hal.noteGrowFail("batch_dev.ensure", n * (cd + vd + 2 * nv) * 4);
                return e;
            };
            g.* = .{ .raw = p, .z = Dev.off(p, n * cd), .a = Dev.off(p, n * (cd + vd)), .b = Dev.off(p, n * (cd + vd + nv)) };
        }
        b.freeBufs();
        b.sc = sc;
        b.proj = proj;
        b.logits = logits;
        b.xrow = xrow;
        b.hproj = hp;
        b.gproj = gproj;
        b.owned.deinit(b.gpa);
        b.owned = owned;
        b.cap = n;
    }

    fn alloc(b: *BatchDev, n: usize) !Ptr {
        try b.owned.ensureUnusedCapacity(b.gpa, 1);
        const p = try b.d.gpu.allocFor(.streams, n);
        b.owned.appendAssumeCapacity(p);
        return p;
    }

    /// The streams' tokens through one pass (batch_round.zig): logits [rows][vocab],
    /// streams (if set) [rows][hc H]. A stream with drafts then needs keep.
    pub fn round(b: *BatchDev, m: *const Model, items: []const Item, logits: []f32, streams: ?[]f32) !void {
        try @import("batch_round.zig").run(b, m, items, logits, streams);
    }

    /// One step for streams of one token each: logits [n][vocab].
    pub fn step(b: *BatchDev, m: *const Model, sts: []const *State, tokens: []const u32, logits: []f32) !void {
        if (sts.len > max_streams) return error.TooManyStreams;
        var items: [max_streams]Item = undefined;
        for (sts, tokens, items[0..sts.len]) |st, *t, *it| it.* = .{ .st = st, .tokens = t[0..1] };
        try b.round(m, items[0..sts.len], logits, null);
    }

    /// After a round: keep st's first n tokens (n >= 1), as if only they had been fed.
    pub fn keep(b: *BatchDev, m: *const Model, st: *State, tokens: []const u32, n: usize) !void {
        const s = b.find(st).?;
        std.debug.assert(s.len > 1 and n >= 1 and n <= s.len);
        const d = b.d;
        var v: verify_dev.Verify = .{ .arena = undefined, .cap = s.scap, .gdn = s.gsave, .attn = s.asave, .ple = s.psave, .p0 = s.p0, .n = s.len, .n_segs = 1, .seg_off = .{ 0, 0 }, .seg_len = .{ s.len, 0 }, .landed = s.ga == null, .tree = if (s.gtree) 0 else null };
        const vf = d.vf;
        const ad = d.ad;
        const gdn = d.gdn;
        const swap = try b.gpa.dupe(?GdnDev, s.gdn);
        defer b.gpa.free(swap);
        d.vf = &v;
        d.ad = s.ga;
        d.gdn = swap;
        const graphs = d.gpu.graphs_on;
        d.gpu.graphs_on = false; // each stream's own buffers: no graph would replay
        defer {
            d.vf = vf;
            d.ad = ad;
            d.gdn = gdn;
            d.gpu.graphs_on = graphs;
        }
        try verify_dev.keep(m, st, d, 0, tokens[0..s.len], n);
        s.len = 1;
    }
};

test "65 streams are refused by step and run before anything is touched; 65 sessions too" {
    const bd: *BatchDev = undefined;
    const m: *const Model = undefined;
    var items: [max_streams + 1]Item = undefined;
    var sts: [max_streams + 1]*State = undefined;
    var toks: [max_streams + 1]u32 = undefined;
    try std.testing.expectError(error.TooManyStreams, bd.step(m, &sts, &toks, &.{}));
    try std.testing.expectError(error.TooManyStreams, @import("batch_round.zig").run(bd, m, &items, &.{}, null));
    try std.testing.expectError(error.TooManySessions, @import("../server/slots.zig").Slots.init(std.testing.allocator, undefined, .{}, max_streams + 1, 0));
}

pub fn projWidth(c: anytype) usize {
    return 2 * c.num_heads * c.head_dim + 2 * c.num_kv_heads * c.head_dim + (c.idx_heads + 1) * c.idx_head_dim;
}
