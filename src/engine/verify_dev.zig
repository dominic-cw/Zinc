//! Speculative verify on the GPU-resident trunk: a round's k+1 tokens go through the
//! batched device step (round_dev.zig), giving every position's logits and final streams.
//! A cut back needs no replay: the round's GDN pass never wrote the state (gdn_tree.zig),
//! keep runs the kept tokens into it from their saved projections (ZINC_GDN_SNAP=1: the
//! state comes back from a VRAM copy first); the host KV is truncated, the open index group
//! taken as it was after the last kept token and the PLE ring put back. The attention
//! mirror then catches up (AttnDev.sync).
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const Dev = @import("devstep.zig").Dev;
const prefill = @import("prefill.zig");
const round_dev = @import("round_dev.zig");
const round_x = @import("round_x.zig");
const ple = @import("ple.zig");
const gdn_round = @import("gdn_round.zig");
const gdn_tree = @import("gdn_tree.zig");
const Ptr = hal.DevPtr;
const off = Dev.off;

/// A GDN layer's round projections, and its state and conv history at the round's start
/// (ZINC_GDN_SNAP) or the pass's scratch state (gdn_tree.scratchFloats); 0 until needed.
pub const GdnSave = struct { s: Ptr = 0, hist: Ptr = 0, raw: Ptr, z: Ptr, a: Ptr, b: Ptr };
pub const AttnSave = struct { tails: []f32 }; // [cap][D] the open group's sum after each token
pub const PleSave = struct { hist: []u32, ring: []f32, next: usize = 0, nodes: []f32 }; // nodes [cap][hc H]: the ring slot each wrote

pub const Verify = struct {
    arena: std.heap.ArenaAllocator,
    cap: usize,
    gdn: []?GdnSave,
    attn: []?AttnSave,
    ple: []?PleSave,
    logits: Ptr = 0, // [cap][V]
    ids: Ptr = 0, // [cap] each row's argmax (Dev.greedy_rounds)
    am_part: Ptr = 0, // [cap][argmax_split][2] its first stage
    host_ids: []u32 = &.{},
    proj: Ptr = 0, // [cap][2 q | k | v | idx] attention projections
    ch: prefill.Chunk = undefined, // host rows: x, experts, PLE, the CPU attention core
    hproj: []f32 = &.{}, // [cap][pw] the projections, for the CPU core
    owned: std.ArrayList(Ptr) = .empty,
    pinned: [3]hal.HostRing = .{ .{}, .{}, .{} }, // ch.streams, ch.xs, ch.mb.logits: pinned (handoff when a slot is free)
    prof: round_dev.Prof = .{},
    rx: round_x.Scratch = undefined, // the routed experts' device rows
    p0: usize = 0,
    n: usize = 0,
    // the round's paths: a chain, or a tree's branches (round_dev.run)
    n_segs: usize = 1,
    seg_off: [2]usize = .{ 0, 0 },
    seg_len: [2]usize = .{ 0, 0 },
    landed: bool = false, // the CPU attention core put the rows in the host state already
    tree: ?u64 = null, // the round ran without copies (gdn_tree): its tree word
    slen: usize = 0, // floats of a GDN layer's state and conv history
    hlen: usize = 0,
    ple_dev: bool = false, // this round's PLE rows are in the device rings (pleLand)
    scratch: bool = false, // the pass needs scratch state (gdn_tree.scratchFloats)

    fn init(d: *Dev, m: *const Model, st: *const State, cap: usize) !*Verify {
        const c = &m.cfg;
        const vd = c.num_v_heads * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        const nv = c.num_v_heads;
        const v = try d.gpa.create(Verify);
        v.* = .{ .arena = .init(d.gpa), .cap = cap, .gdn = &.{}, .attn = &.{}, .ple = &.{}, .slen = nv * c.k_head_dim * c.v_head_dim, .hlen = (c.conv_kernel - 1) * cd, .scratch = gdn_tree.scratchFloats(c) > 0 };
        errdefer v.deinit(d);
        const a = v.arena.allocator();
        const L = st.layers.len;
        v.gdn = try a.alloc(?GdnSave, L);
        v.attn = try a.alloc(?AttnSave, L);
        v.ple = try a.alloc(?PleSave, L);
        try d.gpu.segEnd(); // allocations sync the stream
        for (st.layers, v.gdn, v.attn, v.ple) |*ls, *g, *at, *p| {
            g.* = null;
            at.* = null;
            p.* = null;
            if (ls.gdn != null) {
                const raw = try v.alloc(d, cap * (cd + vd + 2 * nv));
                const z = off(raw, cap * cd);
                const ga = off(z, cap * vd);
                g.* = .{ .raw = raw, .z = z, .a = ga, .b = off(ga, cap * nv) };
            }
            if (ls.attn) |as| at.* = .{ .tails = try a.alloc(f32, cap * as.tail.len) };
            if (ls.ple) |ps| p.* = .{ .hist = try a.alloc(u32, ps.hist.len), .ring = try a.alloc(f32, ps.ring.len), .nodes = try a.alloc(f32, cap * st.streams.len) };
        }
        v.logits = try v.alloc(d, cap * c.vocab_size);
        v.ids = try v.alloc(d, cap);
        v.am_part = try v.alloc(d, cap * round_dev.argmax_split * 2);
        v.host_ids = try a.alloc(u32, cap);
        const pw = 2 * c.num_heads * c.head_dim + 2 * c.num_kv_heads * c.head_dim + (c.idx_heads + 1) * c.idx_head_dim;
        v.proj = try v.alloc(d, cap * pw);
        v.hproj = try a.alloc(f32, cap * pw);
        v.ch = try prefill.Chunk.init(a, m, cap);
        // the buffers the round downloads into (streams, router x + logits) page-locked:
        // a get then waits on a flag (or skips the pre-sync) instead of two stream syncs
        // through pageable staging, every layer of every round. Values are the same bits.
        const H4 = c.hidden_size * c.hc_count;
        const pin = struct {
            fn f(aa: std.mem.Allocator, ring: *hal.HostRing, n: usize) ![]f32 {
                if (hal.Backend.allocHostRing(n * 4)) |r| {
                    ring.* = r;
                    const p: [*]f32 = @ptrCast(@alignCast(r.host_ptr.?));
                    return p[0..n];
                } else |_| return aa.alloc(f32, n); // the arena's, freed with it
            }
        }.f;
        v.ch.streams = try pin(a, &v.pinned[0], cap * H4);
        v.ch.xs = try pin(a, &v.pinned[1], cap * c.hidden_size);
        v.ch.mb.logits = try pin(a, &v.pinned[2], cap * c.num_experts);
        // xs and logits map (their gets fit handoff.max_n at any round size); streams
        // stays unmapped: n*H4 passes max_n for n >= 2 at real widths, so a slot there
        // would never engage, and slots are scarce (copy path still skips the pre-sync)
        d.gpu.hand.map(v.pinned[1]);
        d.gpu.hand.map(v.pinned[2]);
        v.rx = try round_x.Scratch.make(v, d, a, c.hidden_size, cap);
        return v;
    }

    pub fn alloc(v: *Verify, d: *Dev, n: usize) !Ptr {
        try v.owned.ensureUnusedCapacity(d.gpa, 1);
        const p = try d.gpu.allocFor(.scratch, n);
        v.owned.appendAssumeCapacity(p);
        return p;
    }

    pub fn deinit(v: *Verify, d: *Dev) void {
        for (&v.pinned) |*r| {
            d.gpu.hand.unmap(r.*);
            if (r.host_ptr != null) hal.Backend.freeHostRing(r);
        }
        for (v.owned.items) |p| d.gpu.freeDev(p);
        v.owned.deinit(d.gpa);
        v.arena.deinit();
        d.gpa.destroy(v);
    }

    /// The most tokens a round can verify: a rejected token's PLE ring slot must not
    /// have overwritten a kept one's.
    pub fn maxTokens(st: *const State) usize {
        var n: usize = std.math.maxInt(usize);
        for (st.layers) |*ls| if (ls.ple) |ps| {
            n = @min(n, ps.ring.len / st.streams.len);
        };
        return @max(n, 1);
    }

    /// Each GDN layer's state-sized buffer (and the history's, for copies), made once.
    pub fn stateBufs(v: *Verify, d: *Dev, hist: bool) !void {
        var none = true;
        for (v.gdn) |g| if (g) |x| {
            none = none and x.s != 0 and (!hist or x.hist != 0);
        };
        if (none) return;
        try d.gpu.segEnd(); // allocations sync the stream
        for (v.gdn) |*g| if (g.*) |*x| {
            if (x.s == 0) x.s = try v.alloc(d, v.slen);
            if (hist and x.hist == 0) x.hist = try v.alloc(d, v.hlen);
        };
    }

    /// Before the round: the host's PLE state copied, the GDN state copied in VRAM unless
    /// the round runs without copies (tree: its word; the general kernel's scratch made).
    pub fn save(v: *Verify, d: *Dev, st: *const State, tree: ?u64) !void {
        // a GPU PLE step may hold this state's rings in VRAM: the copies below read the host
        try d.plePull(@constCast(st));
        v.p0 = st.pos;
        v.ple_dev = false;
        v.tree = tree;
        if (tree == null) try v.stateBufs(d, true) else if (v.scratch) try v.stateBufs(d, false);
        for (st.layers, v.gdn, v.ple, d.gdn) |*ls, g, *p, gd| {
            if (g) |x| if (tree == null) {
                try d.gpu.copy(x.s, gd.?.s, ls.gdn.?.s.len);
                try d.gpu.copy(x.hist, gd.?.hist, ls.gdn.?.hist.len);
                if (st.decode_profile) |profile| profile.device_save_bytes += (ls.gdn.?.s.len + ls.gdn.?.hist.len) * @sizeOf(f32);
            };
            if (p.*) |*x| {
                @memcpy(x.hist, ls.ple.?.hist);
                @memcpy(x.ring, ls.ple.?.ring);
                x.next = ls.ple.?.next;
                if (st.decode_profile) |profile| profile.device_save_bytes += std.mem.sliceAsBytes(x.hist).len + std.mem.sliceAsBytes(x.ring).len;
            }
        }
    }

    /// Branch si's PLE part from the round's starting PLE state (the rows of ch past the
    /// branch's offset); the ring slot each node writes is kept for keep.
    pub fn plePath(v: *Verify, c: anytype, st: *State, p: anytype, li: usize, si: usize, tokens: []const u32) !void {
        const x = v.ple[li].?;
        const ps = &st.layers[li].ple.?;
        if (si > 0) {
            @memcpy(ps.hist, x.hist);
            @memcpy(ps.ring, x.ring);
            ps.next = x.next;
        }
        const o = v.seg_off[si];
        const len = v.seg_len[si];
        const H4 = st.streams.len;
        const E = c.ple_embed_dim;
        var sub = v.ch;
        sub.streams = v.ch.streams[o * H4 ..];
        sub.emb = v.ch.emb[o * E ..];
        sub.pkey = v.ch.pkey[o * H4 ..];
        sub.pval = v.ch.pval[o * c.hidden_size ..];
        prefill.plePart(c, st, p, ps, &sub, tokens[o..][0..len]);
        const frames = ps.ring.len / H4;
        for (0..len) |j| {
            const slot = (x.next + j) % frames;
            @memcpy(x.nodes[(o + j) * H4 ..][0..H4], ps.ring[slot * H4 ..][0..H4]);
        }
    }

    /// plePath for a one-path round on the device (prefill_dev.plePart); false when it cannot
    /// run there. The host's ring stays the round's start until pleLand has the new rows, so
    /// a round that fails part way leaves the host state as it was.
    pub fn plePathDev(v: *Verify, c: anytype, st: *State, d: *Dev, b: anytype, p: anytype, li: usize, tokens: []const u32) !bool {
        const ps = &st.layers[li].ple.?;
        const prefill_dev = @import("prefill_dev.zig");
        if (!prefill_dev.pleOnDev(c, d, p, ps, li)) return false;
        try prefill_dev.plePart(c, st, d, b, p, ps, li, &v.ch, tokens);
        d.pleInvalidate(st);
        ps.next = v.ple[li].?.next;
        v.ple_dev = true;
        return true;
    }

    /// The rings a device PLE step wrote this round, once the round's launches are done:
    /// each node's row into nodes, where plePath leaves it for keep.
    pub fn pleLand(v: *Verify, d: *Dev, st: *State, n: usize) !void {
        if (!v.ple_dev) return;
        v.ple_dev = false;
        const H4 = st.streams.len;
        for (st.layers, v.ple, d.pledev) |*ls, p, pd| if (p) |x| {
            const ps = &ls.ple.?;
            try d.gpu.get(ps.ring, pd.?.ring);
            const frames = ps.ring.len / H4;
            for (0..n) |j| @memcpy(x.nodes[j * H4 ..][0..H4], ps.ring[(x.next + j) % frames * H4 ..][0..H4]);
            ps.next = (x.next + n) % frames;
        };
    }

    /// Layer li's GDN state back to the round's start (the next branch, or a cut back).
    pub fn restartGdn(v: *Verify, d: *Dev, ls: anytype, li: usize) !void {
        const x = v.gdn[li].?;
        const gd = d.gdn[li].?;
        try d.gpu.copy(gd.s, x.s, ls.gdn.?.s.len);
        try d.gpu.copy(gd.hist, x.hist, ls.gdn.?.hist.len);
    }

    /// Branch si through layer li's GDN recurrence; head outputs into o, scratch qkv (both
    /// [cap][...], at the branch's rows).
    pub fn gdnPath(v: *Verify, d: *Dev, c: anytype, ls: anytype, li: usize, si: usize, o: Ptr, qkv: Ptr) !void {
        try v.gdnRows(d, c, ls, li, si, v.seg_len[si], o, qkv);
    }

    /// Every row through layer li's GDN from its state, which stays (a round's tree pass).
    pub fn gdnTree(v: *Verify, d: *Dev, c: anytype, li: usize, o: Ptr, qkv: Ptr) !void {
        const x = v.gdn[li].?;
        try gdn_tree.run(d, c, li, v.n, v.tree.?, x.raw, x.z, x.a, x.b, o, qkv, x.s);
    }

    fn gdnKeep(v: *Verify, d: *Dev, c: anytype, ls: anytype, li: usize, si: usize, n: usize, o: Ptr, qkv: Ptr) !void {
        const x = v.gdn[li].?;
        const nv = c.num_v_heads;
        const vd = nv * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        const r = v.seg_off[si];
        try d.gdnKeep(c, li, &ls.gdn.?, n, off(x.raw, r * cd), off(x.z, r * vd), off(x.a, r * nv), off(x.b, r * nv), off(o, r * vd), off(qkv, r * cd));
    }

    fn gdnRows(v: *Verify, d: *Dev, c: anytype, ls: anytype, li: usize, si: usize, n: usize, o: Ptr, qkv: Ptr) !void {
        const x = v.gdn[li].?;
        const nv = c.num_v_heads;
        const vd = nv * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        const r = v.seg_off[si];
        try d.gdnRun(c, li, &ls.gdn.?, n, off(x.raw, r * cd), off(x.z, r * vd), off(x.a, r * nv), off(x.b, r * nv), off(o, r * vd), off(qkv, r * cd));
    }

    /// Layer li's open-group sum after the round's token t, kept for a cut back.
    pub fn keepTail(v: *Verify, li: usize, t: usize, tail: []const f32) void {
        @memcpy(v.attn[li].?.tails[t * tail.len ..][0..tail.len], tail);
    }
};

/// The made (or grown) buffers for rounds of n tokens.
fn ensure(d: *Dev, m: *const Model, st: *const State, n: usize) !*Verify {
    var prof: round_dev.Prof = .{};
    if (d.vf) |v| if (v.cap < n) {
        prof = v.prof;
        // log-only (no alloc-before-free): the new set is built whole, so its
        // buffers' pointers are captured in graphs that alloc-before-free into
        // a live set would break; a failed grow is dropped and retried next round.
        d.vf = Verify.init(d, m, st, n) catch |e| {
            hal.noteGrowFail("verify_dev.ensure", n * m.cfg.vocab_size * 4);
            return e;
        };
        d.vf.?.prof = prof;
        v.deinit(d);
        const nv2 = d.vf.?;
        if (gdn_round.old() or nv2.scratch) try nv2.stateBufs(d, gdn_round.old());
        return nv2;
    };
    if (d.vf == null) {
        d.vf = Verify.init(d, m, st, n) catch |e| {
            hal.noteGrowFail("verify_dev.ensure", n * m.cfg.vocab_size * 4);
            return e;
        };
        d.vf.?.prof = prof;
    }
    const v = d.vf.?;
    // the state copies (ZINC_GDN_SNAP) or the pass's scratch, before ready says yes
    if (gdn_round.old() or v.scratch) try v.stateBufs(d, gdn_round.old());
    return v;
}

/// Whether rounds of n tokens can run (their buffers made); false on running out of VRAM.
pub fn ready(m: *const Model, st: *const State, d: *Dev, n: usize) bool {
    return readyTree(m, st, d, n, n);
}

/// ready for n nodes whose longest path has `longest`.
pub fn readyTree(m: *const Model, st: *const State, d: *Dev, n: usize, longest: usize) bool {
    if (longest > Verify.maxTokens(st)) return false;
    _ = ensure(d, m, st, n) catch return false;
    return true;
}

/// Feed `tokens` (the pending sample, then the drafts) at st.pos with the GDN state in
/// VRAM: logits gets each position's full row ([n][V]), streams (if set) its final streams.
pub fn run(m: *const Model, st: *State, d: *Dev, tokens: []const u32, segs: []const usize, logits: []f32, streams: ?[]f32) !void {
    for (segs) |l| if (l > Verify.maxTokens(st)) return error.TooManyDrafts;
    for (tokens) |t| if (t >= m.cfg.vocab_size) return error.TokenOutOfRange;
    const v = try ensure(d, m, st, tokens.len);
    v.n = tokens.len;
    try v.save(d, st, if (gdn_round.old()) null else gdn_tree.word(segs) catch null);
    // Time the whole round at the caller. Its host helpers overlap device work.
    const profile = st.decode_profile;
    st.decode_profile = null;
    defer st.decode_profile = profile;
    try round_dev.run(d, m, st, tokens, segs, v, logits, streams);
    if (profile) |p| for (st.layers) |*ls| {
        if (ls.attn) |*a| p.device_save_bytes += tokens.len * std.mem.sliceAsBytes(a.tail).len;
    };
}

/// After a greedy run (Dev.greedy_rounds): each position's argmax, as sampler.argmax.
pub fn ids(d: *const Dev) []const u32 {
    const v = d.vf.?;
    return v.host_ids[0..v.n];
}

/// After a greedy run: position i's full row (the rows stay in VRAM).
pub fn rowTo(d: *Dev, i: usize, out: []f32) !void {
    try d.gpu.get(out, d.vf.?.logits + i * out.len * 4);
}

/// After run: keep the first n nodes of path si (n >= 1), as if only they had been fed;
/// tokens are that path's. Always called: the host state takes the kept rows here.
pub fn keep(m: *const Model, st: *State, d: *Dev, si: usize, tokens: []const u32, n: usize) !void {
    const v = d.vf.?;
    std.debug.assert(si < v.n_segs and n >= 1 and n <= v.seg_len[si]);
    const c = &m.cfg;
    const P = v.p0 + n;
    const gsz = c.idx_group;
    const b = &d.pf;
    const o = v.seg_off[si];
    // the kept rows into the GDN state, untouched by a tree pass; after copies (ZINC_GDN_SNAP)
    // it is the last path's end: back to the start and rerun unless that is what is kept
    const rerun = v.tree != null or si + 1 != v.n_segs or n != v.seg_len[si];
    d.gdn_regs = v.tree != null;
    defer d.gdn_regs = false;
    const bank = round_dev.cutBank(si, n); // its own graphs, for each cut
    d.gpu.stepBeginAt(bank orelse 0);
    const graphs = d.gpu.graphs_on;
    if (bank == null) d.gpu.graphs_on = false;
    defer d.gpu.graphs_on = graphs;
    errdefer d.gpu.segAbort();
    d.gdn_on_dev = true;
    defer d.gdn_on_dev = false;
    for (st.layers, v.gdn, v.attn, v.ple, 0..) |*ls, g, at, p, li| {
        if (g != null and rerun) {
            if (v.tree == null) {
                try v.restartGdn(d, ls, li);
                if (st.decode_profile) |profile| profile.device_restore_bytes += (ls.gdn.?.s.len + ls.gdn.?.hist.len) * @sizeOf(f32);
            }
            try v.gdnKeep(d, c, ls, li, si, n, b.o, b.qkv);
        }
        if (at) |x| if (v.landed) {
            const as = &ls.attn.?;
            as.truncate(P);
            as.groups.truncate(P / gsz);
            @memcpy(as.tail, x.tails[(n - 1) * as.tail.len ..][0..as.tail.len]);
            as.tail_n = P % gsz;
            as.tail_pos3 = st.pos3(P - as.tail_n);
        };
        if (p) |x| {
            const ps = &ls.ple.?;
            @memcpy(ps.hist, x.hist);
            for (tokens[0..n]) |t| ple.push(ps.hist, t);
            @memcpy(ps.ring, x.ring);
            const H4 = st.streams.len;
            const frames = ps.ring.len / H4;
            for (0..n) |j| @memcpy(ps.ring[(x.next + j) % frames * H4 ..][0..H4], x.nodes[(o + j) * H4 ..][0..H4]);
            ps.next = (x.next + n) % frames;
        }
    }
    try d.gpu.segEnd();
    // the kept rows into the host state; the mirror follows (rows the last path did not
    // write for this one go up again, the open group always)
    if (!v.landed) if (d.ad) |a| {
        for (0..n) |j| try a.landNode(st, o + j, v.p0 + j);
        a.pos = if (si + 1 == v.n_segs) P else v.p0;
    };
    st.pos = P;
    // a fully kept last segment already has the exact rows and open tail in the mirror;
    // still run syncMeta so keys-only layers clamp kg when an earlier branch ran longer
    if (!v.landed) if (d.ad) |a| {
        if (si + 1 == v.n_segs and n == v.seg_len[si]) try a.syncMeta(st) else try a.sync(st);
    };
    v.n = n;
}
