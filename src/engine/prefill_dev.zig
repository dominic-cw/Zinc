//! Prefill with the trunk resident on the GPU, the batched counterpart of devstep.zig: a
//! chunk's streams stay in VRAM through every layer; hyper-connections, GDN (batched
//! projections, then the recurrence token by token) and the shared expert run there. Each
//! layer crosses PCIe for its routed experts (x and router logits down, the sum up). The PLE
//! layer and attention's norms, cache rows and group keys run on the CPU around their own
//! copies; the indexer's selection and attention on the GPU when its K/V fit (pf_attn.zig).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const Hyper = @import("hyper.zig").Hyper;
const devstep = @import("devstep.zig");
const Dev = devstep.Dev;
const prefill = @import("prefill.zig");
const hyper = @import("hyper.zig");
const attn = @import("attn.zig");
const moe = @import("moe.zig");
const xpf = @import("xpf.zig");
const xc = @import("xpf_cost.zig");
const PfAttn = @import("pf_attn.zig").PfAttn;
const PfSel = @import("pf_sel.zig").PfSel;
const ttft = @import("ttft.zig");
const pp = @import("pf_prof.zig");
const xcache = @import("xcache.zig");
const bpx = @import("bpx.zig");
const Ptr = hal.DevPtr;
const off = Dev.off;
const grid = Dev.grid;

/// Device buffers for chunks of up to `cap` tokens.
pub const Bufs = struct {
    cap: usize = 0,
    streams: Ptr = 0,
    normed: Ptr = 0,
    rank: Ptr = 0,
    gate: Ptr = 0,
    x: Ptr = 0,
    y: Ptr = 0,
    inj: Ptr = 0,
    raw: Ptr = 0,
    z: Ptr = 0,
    ga: Ptr = 0,
    gb: Ptr = 0,
    o: Ptr = 0,
    pq: Ptr = 0,
    pk: Ptr = 0,
    pv: Ptr = 0,
    pi: Ptr = 0,
    logits: Ptr = 0,
    sg: Ptr = 0,
    su: Ptr = 0,
    scale: Ptr = 0,
    shy: Ptr = 0,
    qkv: Ptr = 0,
    rsel: Ptr = 0, // [n][top_k] experts and weights (k_route_n)
    rw: Ptr = 0,

    fn all(b: *Bufs) [24]*Ptr {
        return .{ &b.streams, &b.normed, &b.rank, &b.gate, &b.x, &b.y, &b.inj, &b.raw, &b.z, &b.ga, &b.gb, &b.o, &b.pq, &b.pk, &b.pv, &b.pi, &b.logits, &b.sg, &b.su, &b.scale, &b.shy, &b.qkv, &b.rsel, &b.rw };
    }

    /// [buffer, host]: buffers kept in another's VRAM, their uses never overlapping (normed,
    /// rank and gate live inside pre; raw from GDN projections to the core, qkv inside it,
    /// z in GDN only, pq/pk/pv/pi in prefill attention only; logits/sg/su/shy stay separate
    /// because batch_pp overlaps one half's MoE with the other half's trunk).
    const aliases = [_][2]usize{
        .{ 1, 7 }, // normed -> raw
        .{ 3, 21 }, // gate -> qkv
        .{ 12, 7 }, // pq -> raw
        .{ 13, 21 }, // pk -> qkv
        .{ 15, 8 }, // pi -> z
        .{ 2, 14 }, // rank -> pv
    };

    fn aliased(i: usize) bool {
        for (aliases) |a| if (a[0] == i) return true;
        return false;
    }

    pub fn free(b: *Bufs, d: *Dev) void {
        for (b.all(), 0..) |p, i| {
            if (p.* != 0 and !aliased(i)) d.gpu.freeDev(p.*);
            p.* = 0;
        }
        b.cap = 0;
    }

    pub fn ensure(b: *Bufs, d: *Dev, c: anytype, n: usize) !void {
        if (n <= b.cap) return;
        // alloc-before-free: a refused grow keeps the old set (contents are scratch).
        var np: [24]Ptr = @splat(0);
        for (b.all(), allocSizes(c), 0..) |_, sz, i| {
            if (aliased(i)) continue;
            np[i] = d.gpu.allocFor(.prefill, n * sz) catch |e| {
                hal.noteGrowFail("prefill_dev.ensure", n * sz * 4);
                for (np) |q| if (q != 0) d.gpu.freeDev(q);
                return e;
            };
        }
        b.free(d);
        const ps = b.all();
        for (ps, np) |p, q| p.* = q;
        for (aliases) |a| ps[a[0]].* = ps[a[1]].*;
        b.cap = n;
    }

    /// VRAM ensure(n) has yet to take: a whole new set past `cap` (made before the old goes).
    pub fn growBytes(b: *const Bufs, c: anytype, n: usize) u64 {
        if (n <= b.cap) return 0;
        var need: u64 = 0;
        for (allocSizes(c)) |sz| need += 4 * sz * n;
        return need;
    }

    /// Floats a token each buffer takes (0: aliased; hosts sized for their guests).
    pub fn allocSizes(c: anytype) [24]usize {
        var s = sizes(c);
        for (aliases) |a| {
            s[a[1]] = @max(s[a[1]], s[a[0]]);
            s[a[0]] = 0;
        }
        return s;
    }

    /// Floats a token in each buffer.
    pub fn sizes(c: anytype) [24]usize {
        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        const vd = c.num_v_heads * c.v_head_dim;
        const q_dim = c.num_heads * c.head_dim;
        const kv_dim = c.num_kv_heads * c.head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        return .{ H4, H4, c.hc_lowrank, H4, H, H, c.hc_count, cd, vd, c.num_v_heads, c.num_v_heads, @max(vd, q_dim), 2 * q_dim, kv_dim, kv_dim, (c.idx_heads + 1) * c.idx_head_dim, c.num_experts, c.shared_inter, c.shared_inter, 1, H, cd, c.top_k, c.top_k };
    }
};

/// hyper.pre for n tokens: x gets the mixed inputs, inj the inject weights if wanted.
pub fn pre(d: *Dev, b: *Bufs, c: anytype, h: *const Hyper, norm: Ptr, n: usize, with_inject: bool) !void {
    return preAdd(d, b, c, h, norm, n, with_inject, null);
}

pub const PendingInj = struct { y: Ptr, shy: Ptr = 0, scale: Ptr = 0 };

/// Tokens a slice of a chunk's hyper-connections (0: the chunk whole); ZINC_HC_SLICE, 256 on Vulkan. The
/// experts want a big chunk, these steps a small one: the norms, the gate and the int8 copy
/// are used up inside a slice, so every slice writes the same few MB again and they stay in
/// the GPU's cache. The tokens do not meet here.
pub var hc_slice: usize = 0;

pub fn hcSliceFromEnv() usize {
    const v = libc.getenv("ZINC_HC_SLICE") orelse return if (hal.vulkan()) 256 else 0;
    return (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0) / 64 * 64;
}

pub fn preAdd(d: *Dev, b: *Bufs, c: anytype, h: *const Hyper, norm: Ptr, n: usize, with_inject: bool, pending: ?PendingInj) !void {
    const S = hc_slice;
    if (S == 0 or n < S + S / 2) return preAddAll(d, b, c, h, norm, n, with_inject, pending);
    const row = @as(usize, c.hidden_size) * 4;
    const hc: usize = c.hc_count;
    var at: usize = 0;
    while (at < n) {
        const left = n - at;
        const k = if (left < S + S / 2) left else S; // (no short last slice)
        var s = b.*; // normed, rank and gate: the same rows every slice
        s.streams = b.streams + at * hc * row;
        s.inj = b.inj + at * hc * 4;
        s.x = b.x + at * row;
        s.y = b.y + at * row; // (inject reads it there; a pending one is b.y's too)
        const pj: ?PendingInj = if (pending) |q| .{
            .y = q.y + at * row,
            .shy = if (q.shy != 0) q.shy + at * row else 0,
            .scale = if (q.scale != 0) q.scale + at * 4 else 0,
        } else null;
        try preAddAll(d, &s, c, h, norm, k, with_inject, pj);
        at += k;
    }
}

fn preAddAll(d: *Dev, b: *Bufs, c: anytype, h: *const Hyper, norm: Ptr, n: usize, with_inject: bool, pending: ?PendingInj) !void {
    const gpu = d.gpu;
    var H: u32 = @intCast(c.hidden_size);
    var hc: u32 = @intCast(c.hc_count);
    const nn: u32 = @intCast(n);
    var streams = b.streams;
    var nrm = norm;
    var normed = b.normed;
    var eps: f32 = c.rms_norm_eps;
    // each multiply's int8 x made by the kernel before it (Gpu.rowsQ), as the step does
    const nq = if (H % 64 == 0) try gpu.rowsQ(b.normed, H * hc, n) else null; // (each group in 64s)
    if (nq) |q| {
        var xq = q.xq;
        var xs = q.xs;
        if (pending) |pj| {
            if (!hal.metal) {
                if (H == 2048 and hc == 4 and injRms4Enabled()) {
                    const aligned32 = streams % 32 == 0 and pj.y % 32 == 0 and (pj.shy == 0 or pj.shy % 32 == 0) and nrm % 32 == 0 and normed % 32 == 0 and xq % 8 == 0;
                    if (aligned32 and gpu.mod120 != null and !d.k_inj_rms_q4_120_off) {
                        if (d.k_inj_rms_q4_120 == null) {
                            d.k_inj_rms_q4_120 = (gpu.func120("k_inject_rms_q4_120") catch null) orelse blk: {
                                d.k_inj_rms_q4_120_off = true;
                                break :blk null;
                            };
                        }
                        if (d.k_inj_rms_q4_120) |kf120| {
                            var py = pj.y;
                            var pshy = pj.shy;
                            var psc = pj.scale;
                            var pinj = b.inj;
                            var p1 = [_]?*anyopaque{ &streams, &py, &pshy, &psc, &pinj, &nrm, &normed, &xq, &xs, &eps };
                            try gpu.launch(kf120, .{ nn, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
                            return preAfterNorm(d, b, c, h, n, with_inject);
                        }
                    }
                    if (!d.k_inj_rms_q4_off) {
                        if (d.k_inj_rms_q4 == null) {
                            d.k_inj_rms_q4 = gpu.func("k_inject_rms_q4") catch null;
                            if (d.k_inj_rms_q4 == null) d.k_inj_rms_q4_off = true;
                        }
                        if (d.k_inj_rms_q4) |kf4| {
                            var py = pj.y;
                            var pshy = pj.shy;
                            var psc = pj.scale;
                            var pinj = b.inj;
                            var p1 = [_]?*anyopaque{ &streams, &py, &pshy, &psc, &pinj, &nrm, &normed, &xq, &xs, &eps };
                            try gpu.launch(kf4, .{ nn, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
                            return preAfterNorm(d, b, c, h, n, with_inject);
                        }
                    }
                }
                if (d.k_inj_rms_q == null) d.k_inj_rms_q = gpu.func("k_inject_rms_q") catch null;
                if (d.k_inj_rms_q) |kf| {
                    var py = pj.y;
                    var pshy = pj.shy;
                    var psc = pj.scale;
                    var pinj = b.inj;
                    var fast: u32 = @intFromBool(devstep.rms2048);
                    var p1 = [_]?*anyopaque{ &streams, &py, &pshy, &psc, &pinj, &nrm, &normed, &xq, &xs, &H, &eps, &hc, &fast };
                    try gpu.launch(kf, .{ hc * nn, 1, 1 }, .{ 1024, 1, 1 }, 0, &p1);
                    return preAfterNorm(d, b, c, h, n, with_inject);
                }
            }
            try finishPending(d, b, c, n, pj);
        }
        var fast: u32 = @intFromBool(devstep.rms2048);
        var p1 = [_]?*anyopaque{ &streams, &nrm, &normed, &xq, &xs, &H, &eps, &hc, &fast };
        try gpu.launch(d.k.rms_q, .{ hc * nn, 1, 1 }, .{ 1024, 1, 1 }, 0, &p1);
    } else {
        if (pending) |pj| try finishPending(d, b, c, n, pj);
        var p1 = [_]?*anyopaque{ &streams, &nrm, &normed, &H, &eps, &hc };
        try gpu.launch(d.k.rms, .{ hc * nn, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
    }
    return preAfterNorm(d, b, c, h, n, with_inject);
}

pub fn finishPending(d: *Dev, b: *Bufs, c: anytype, n: usize, pj: PendingInj) !void {
    const H = c.hidden_size;
    if (pj.shy != 0) {
        if (!hal.metal) {
            if (d.k_moe_inj_n == null) d.k_moe_inj_n = d.gpu.func("k_moe_inject_n") catch null;
            if (d.k_moe_inj_n) |kf| {
                var st = b.streams;
                var py = pj.y;
                var pshy = pj.shy;
                var psc = pj.scale;
                var pinj = b.inj;
                var Hu: u32 = @intCast(H);
                var hcu: u32 = @intCast(c.hc_count);
                var nn: u32 = @intCast(n);
                var pa = [_]?*anyopaque{ &st, &py, &pshy, &psc, &pinj, &Hu, &hcu, &nn };
                try d.gpu.launch(kf, grid(H * n), .{ 256, 1, 1 }, 0, &pa);
                return;
            }
        }
        var y = pj.y;
        var shy = pj.shy;
        var sc = pj.scale;
        var Hu: u32 = @intCast(H);
        var nn: u32 = @intCast(n);
        var pa = [_]?*anyopaque{ &y, &shy, &sc, &Hu, &nn };
        try d.gpu.launch(d.k.add_sig, grid(H * n), .{ 256, 1, 1 }, 0, &pa);
    }
    try inject(d, b, c, n);
}

fn preAfterNorm(d: *Dev, b: *Bufs, c: anytype, h: *const Hyper, n: usize, with_inject: bool) !void {
    const gpu = d.gpu;
    var H: u32 = @intCast(c.hidden_size);
    var hc: u32 = @intCast(c.hc_count);
    var nn: u32 = @intCast(n);
    var normed = b.normed;
    if (with_inject) try gpu.mmDevEach(&.{ h.down, h.inject.? }, n, b.normed, &.{ b.rank, b.inj }) else try gpu.mmDev(h.down, n, b.normed, b.rank);
    var rank = b.rank;
    var nr: u32 = @intCast(c.hc_lowrank * n);
    var inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc));
    const want_q = with_inject and H % 64 == 0;
    if (!try gpu.hcUpMixPrefill(h.up, n, b.rank, b.normed, b.x, want_q, c.hc_count, inv_hc)) {
        if (try gpu.rowsQ(b.rank, c.hc_lowrank, n)) |q| {
            var xq = q.xq;
            var xs = q.xs;
            var p2 = [_]?*anyopaque{ &rank, &xq, &xs, &nr, &inv_hc };
            try gpu.launch(d.k.rank_q, .{ (nr / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
        } else {
            var p2 = [_]?*anyopaque{ &rank, &nr, &inv_hc };
            try gpu.launch(d.k.rank, grid(nr), .{ 256, 1, 1 }, 0, &p2);
        }
        try gpu.mmDev(h.up, n, b.rank, b.gate);
        var gate = b.gate;
        var x = b.x;
        // (not the mixer's: q.apply changes its x before the lm_head)
        const mq = if (want_q) try gpu.rowsQ(b.x, H, n) else null;
        if (mq) |q| {
            if (d.k_mix_qn == null) d.k_mix_qn = try gpu.func("k_mix_qn");
            var xq = q.xq;
            var xs = q.xs;
            var p3 = [_]?*anyopaque{ &normed, &gate, &x, &xq, &xs, &H, &hc, &nn };
            try gpu.launch(d.k_mix_qn.?, .{ (H * nn / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p3);
        } else {
            var p3 = [_]?*anyopaque{ &normed, &gate, &x, &H, &hc, &nn };
            try gpu.launch(d.k.mix, grid(H * nn), .{ 256, 1, 1 }, 0, &p3);
        }
    }
    if (with_inject) {
        var inj = b.inj;
        var p4 = [_]?*anyopaque{ &inj, &hc, &nn };
        try gpu.launch(d.k.inj_act, grid(hc * nn), .{ 256, 1, 1 }, 0, &p4);
    }
}

pub fn inject(d: *Dev, b: *Bufs, c: anytype, n: usize) !void {
    var streams = b.streams;
    var y = b.y;
    var inj = b.inj;
    var H: u32 = @intCast(c.hidden_size);
    var hc: u32 = @intCast(c.hc_count);
    var nn: u32 = @intCast(n);
    var p = [_]?*anyopaque{ &streams, &y, &inj, &H, &hc, &nn };
    try d.gpu.launch(d.k.inject, grid(H * hc * nn), .{ 256, 1, 1 }, 0, &p);
}

/// A caller's own first-layer input for a one-layer decoder (mtp_feed.zig): `streams` in VRAM
/// ([tokens][hc H] f32) in place of the tokens' embeddings; `iq` gets the layer's index rows
/// ([tokens][(idx_heads + 1) idx_head_dim]) as the trunk multiplied them, before any prep.
pub const Input = struct { streams: Ptr, iq: []f32 };

/// Feed `tokens` into st through the GPU-resident trunk (same result as prefill.run). The
/// chunk's streams come down anyway (for the last row): a sink reads them, no extra copy.
/// While a sink reads a chunk: the prompt's tokens after it (a run nested in the sink, the
/// MTP head's, keeps for them what this one does: State.pf_ahead).
pub var sink_ahead: usize = 0;

/// The host arrays of a chunk, kept while more of the prompt follows: their pages are
/// faulted in once a prompt, not once a slice.
pub const KeptChunk = struct {
    arena: std.heap.ArenaAllocator,
    ch: prefill.Chunk,
    cap: usize,
    m: *const Model,
};

fn keptChunk(d: *Dev, m: *const Model, n: usize) !*prefill.Chunk {
    if (d.pf_chunk) |k| if (k.m == m and k.cap >= n) return &k.ch;
    dropChunk(d);
    const k = try d.gpa.create(KeptChunk);
    errdefer d.gpa.destroy(k);
    k.* = .{ .arena = .init(d.gpa), .ch = undefined, .cap = n, .m = m };
    errdefer k.arena.deinit();
    k.ch = try prefill.Chunk.init(k.arena.allocator(), m, n);
    d.pf_chunk = k;
    return &k.ch;
}

pub fn dropChunk(d: *Dev) void {
    const k = d.pf_chunk orelse return;
    k.arena.deinit();
    d.gpa.destroy(k);
    d.pf_chunk = null;
}

pub fn run(m: *const Model, st: *State, d: *Dev, tokens: []const u32, per_in: usize, sink: ?prefill.Sink) !void {
    return runFrom(m, st, d, tokens, per_in, sink, null);
}

/// run, from `input`'s streams if set. May run inside another model's run (its sink).
pub fn runFrom(m: *const Model, st: *State, d: *Dev, tokens: []const u32, per_in: usize, sink: ?prefill.Sink, input: ?Input) !void {
    std.debug.assert(input == null or m.layers.len == 1);
    const rt = @import("route_trace.zig");
    const was = rt.prefill;
    rt.prefill = true;
    defer rt.prefill = was;
    const slice_was = hc_slice;
    hc_slice = if (st.taps != null) 0 else hcSliceFromEnv(); // (taps read the chunk's norms and gate)
    defer hc_slice = slice_was;
    const c = &m.cfg;
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const E = c.num_experts;
    const gpu = d.gpu;
    const t_setup = ttft.now();
    split_off = if (libc.getenv("ZINC_PF_SPLIT")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
    route_off = if (libc.getenv("ZINC_PF_ROUTE")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
    embed_gpu_off = if (libc.getenv("ZINC_PF_EMBED_GPU")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
    const prof0 = Prof.take(st, gpu);
    defer Prof.take(st, gpu).since(prof0);
    try gpu.segEnd();
    const graphs = gpu.graphs_on;
    gpu.graphs_on = false; // chunk sizes vary
    defer gpu.graphs_on = graphs;
    const bf_tc = gpu.bf_tc; // (set already inside another run)
    gpu.bf_tc = true; // a bf16 trunk's GEMMs on the tensor cores
    defer gpu.bf_tc = bf_tc;
    // decode's attention mirror is rebuilt from the host after every prefill (push marks it
    // stale): a long prompt takes its VRAM meanwhile (~300 MB at 11K tokens)
    if (tokens.len >= 1024) if (d.ad) |a| a.dropMirror();
    // unmap empty or barely-populated decode cache slabs during prefill so chunkPlan gets 4K chunks without lending lm_head
    var xc_slabs: usize = 0;
    if (tokens.len >= 512 and @import("xadapt.zig").active == null) if (d.xc) |xc_| {
        const empty = xc_.s.fills == 0;
        const sparse = tokens.len >= 2048 and xc_.s.fills <= 32;
        const tight = tokens.len >= 2048 and @import("placement.zig").avail(gpu) < (2400 << 20);
        if (!xc_.region.fixed and xc_.region.mapped > 0 and xc_.s.n_pending == 0 and (empty or sparse or tight)) {
            const prev = xc_.region.mapped;
            hal.Backend.syncStream(gpu.stream) catch {};
            if (xc_.fstream != null) hal.Backend.syncStream(xc_.fstream) catch {};
            if (xc_.region.resize(0)) |_| {
                if (!empty) {
                    for (0..xc_.s.total()) |sl| xc_.s.evict(sl);
                }
                xc_slabs = prev;
            } else |_| {}
        }
    };
    const b = &d.pf;
    defer if (xc_slabs > 0) {
        const xc_ = d.xc.?;
        xc_.region.resize(xc_slabs) catch {
            gpu.dropSlots();
            b.free(d);
            gpu.dropBq();
            d.dropScratch();
            xc_.region.resize(xc_slabs) catch {};
        };
        if (xc_.region.mapped < xc_slabs) {
            const cap_slots = xc_.region.bytes() / xc_.stride;
            var nres_c: usize = 0;
            for (xc_.res) |p| nres_c += @intFromBool(p != 0);
            const non_res = xc_.layers -| nres_c;
            const q = if (non_res > 0) cap_slots / non_res else 0;
            xc_.setQuota(nres_c, q) catch {};
        }
    };
    const plan = chunkPlan(m, st, d, tokens.len, @max(1, per_in), gpu.lendable(m.lm_head));
    var per = plan.per;
    // the lm_head's VRAM to the expert ring for the prompt (its bytes wait on the host; back
    // before the logits, at the same address): a longer chunk fits beside the trunk
    const t_lend = ttft.now();
    var lent: ?@import("gpu.zig").Gpu.Lent = if (plan.lend) gpu.lend(m.lm_head) catch null else null;
    const lend_ns = ttft.now() - t_lend;
    if (lent) |l| xpf.lent = .{ .dev = l.dev, .bytes = l.host.len };
    defer if (lent) |l| { // (an error: the streamer released first, below)
        xpf.lent = null;
        gpu.restore(l) catch restoreFailed(gpu, m);
    };
    // the chunk's VRAM before any chunk runs (so none fails halfway, its state half-advanced),
    // halved while short (another process, the desktop); none at all: the caller's host path.
    // Plan first: mirrors and the expert cache give back what the chunk has yet to take
    // before it allocates (the oom_hook shrinks once here, not on a mid-chunk refusal); what
    // is held (buffers, a mirror, a kept slice's K/V) is not asked for again (D5).
    {
        const need = fitBytes(d, b, c, @min(tokens.len, per));
        const free = @import("placement.zig").avail(gpu);
        if (need > free) {
            if (hal.oom_hook) |h| _ = h(@intCast(need - free));
            if (d.ad) |a| a.dropMirror();
        }
    }
    while (true) {
        if (fit(d, b, c, @min(tokens.len, per))) |_| break else |e| {
            if (e != error.GpuOom) return e;
            if (per <= 64) return error.NoVramForPrefill; // (nothing ran: the host path may)
            std.debug.print("zn: prefill: no VRAM for {d}-token chunks ({d} MB free); trying {d}\n", .{ per, gpu.freeVram() >> 20, per / 2 });
            per /= 2;
        }
    }
    var arena = std.heap.ArenaAllocator.init(st.allocator);
    defer arena.deinit();
    const ch = try keptChunk(d, m, @min(tokens.len, per));
    defer if (st.pf_ahead == 0) dropChunk(d);
    errdefer dropChunk(d);
    ch.mb.prefill = true; // xtier: a real prefill chunk, off the decode decay clock
    // raised chunks' buffers go back to decode afterwards (int8 slots may point into them),
    // the GEMMs' F16 copy and the GDN scratch too (~50 KB a token: ~200 MB at 4096)
    // (kept while more of the prompt follows: the next slice would allocate them again)
    defer if (per > per_in and b.cap > per_in and st.pf_ahead == 0) {
        gpu.dropSlots();
        b.free(d);
        gpu.dropBq();
        d.dropScratch();
    };
    var xrx: @import("pf_xcache.zig").Scratch = .{}; // short chunks' cached experts (B4)
    defer xrx.deinit(d, arena.allocator());
    const row = prefill.row;
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const idn = (c.idx_heads + 1) * c.idx_head_dim;

    const own = st.streams;
    defer st.streams = own;
    // the GDN state goes up once and comes back once (was 4 MB a layer a chunk); on an error
    // too, so a disconnect between chunks keeps a consistent state to resume from.
    // pull any decode-resident PLE rings before d.push invalidates d.ple_state; during prefill
    // PLE rings stay resident in VRAM across chunks and are pulled once on exit/error.
    try d.plePull(st);
    try d.push(st);
    pp.begin(gpu.stream);
    defer pp.report(tokens.len);
    d.gdn_on_dev = true;
    defer d.gdn_on_dev = false;
    errdefer d.pull(st) catch {};
    errdefer d.plePull(st) catch {};
    // attention first: it takes more off the CPU than the streamed experts
    const ahead = st.pf_ahead;
    const total = st.pos + tokens.len + ahead;
    // at long context decode's mirror (rebuilt after the prompt anyway) gives up its VRAM
    if (total > long_from) if (d.ad) |x| x.dropMirror();
    // (leaving the expert ring its least: fewer K/V slots, not CPU experts)
    const n_res = resCount(m, d);
    const leave = if (xpf.Opts.fromEnv()) |o| (if (plan.stream and @min(tokens.len, per) >= o.min_tokens and !d.xpf_off) streamDriverBytesRes(c, @min(tokens.len, per), if (lent) |l| l.host.len else 0, n_res < m.layers.len, false) else 0) else 0;
    // decode's expert cache (serve) gives back what attention's K/V (with the reserve it sizes
    // its slots by), the selection's keys and the ring have yet to take: not a kept copy (D5)
    if (hal.oom_hook) |h| if (tokens.len >= 1024) {
        var n_attn: usize = 0;
        for (c.layer_kinds) |k| n_attn += @intFromBool(k == .indexed_attention);
        const n = @min(tokens.len, per);
        const sel = if (st.kv_f32 or st.trace != null) null else PfSel.takeBytes(d.pfs, st, gpu, c, n_attn, total, n);
        const kv = if (PfAttn.force_gather or st.kv_f32 or (st.kv_codec != .bf16 and st.kv_codec != .nvfp4)) null else PfAttn.takeBytes(d.pfa, st, gpu, c, n_attn, total, n);
        // (the reserve whenever either makes a new copy, even one smaller than the old)
        const want = (kv orelse 0) + (sel orelse 0) + leave + (if (kv != null or sel != null) @as(u64, 300 << 20) else 0);
        const free = @import("placement.zig").avail(gpu);
        if (want > free) _ = h(want - free);
    };
    // the selection first: index keys are 1/16 of K/V's bytes and take the most CPU time
    const pfs = if (st.kv_f32 or st.trace != null or tokens.len + ahead < PfAttn.min_tokens) null else PfSel.take(&d.pfs, st.allocator, gpu, c, st, total, @min(tokens.len, per)) catch null;
    defer if (ahead == 0 or pfs == null) dropSel(st);
    errdefer dropSel(st);
    const pfa = if (PfAttn.force_gather or st.kv_f32 or (st.kv_codec != .bf16 and st.kv_codec != .nvfp4) or tokens.len + ahead < PfAttn.min_tokens) null else PfAttn.take(&d.pfa, st.allocator, gpu, c, st, st.layers, st.pos, total, @min(tokens.len, per), leave) catch null;
    // kept for the prompt's next slice, else its VRAM back to decode
    defer if (ahead == 0 or pfa == null) dropKept(st);
    errdefer dropKept(st);
    // the context's K/V does not fit (or is NVFP4): each layer gathers what its groups need
    // (gathered K/V reads BF16 or NVFP4 rows: an int8 or f32 KV takes the CPU's attend)
    const gather_ok = !st.kv_f32 and (st.kv_codec == .bf16 or st.kv_codec == .nvfp4);
    const pfg = if (pfa == null and pfs != null and gather_ok) PfAttn.initGather(st.allocator, gpu, c, total, @min(tokens.len, per)) catch null else null;
    defer if (pfg) |x| x.deinit();
    const kb = c.idx_budget / @max(1, c.idx_group);
    const stage = if (pfa) |x| x.staged() else null; // pinned: attention in two parts (attnParts)
    const psel = stage orelse try arena.allocator().alloc(u32, @min(tokens.len, per) * kb);
    const tab = try arena.allocator().alloc(f32, @min(tokens.len, per) * c.rotary_dim); // qprep's rope
    const xp = if (plan.stream) streamer(m, st, d, @min(tokens.len, per)) else null;
    defer if (xp) |x| x.release(); // its VRAM back to decode
    var warm: @import("ple_warm.zig").Warm = undefined;
    const warming = warm.begin(m, st, tokens, per);
    defer if (warming) warm.stop();
    var xw: @import("pf_warm.zig").Warm = .{}; // CPU-path experts read ahead at route
    defer xw.stop();
    var done: usize = 0;
    ttft.add(.setup, t_setup);
    ttft.note(0, 0, (tokens.len + per - 1) / per, if (xp != null and tokens.len >= xp.?.min_tokens) "GPU trunk, streamed experts" else "GPU trunk, CPU experts");
    if (ttft.on()) std.debug.print("prefill: {d} tokens in chunks of {d} (asked {d}), VRAM free {d} MB, attention {s}, experts {s}, streamer {d} slots{s}, lm_head lent {d} MB ({d} ms down)\n", .{ tokens.len, per, per_in, gpu.freeVram() >> 20, if (pfa != null) "GPU" else if (pfg != null) "GPU (gather)" else "CPU", if (plan.stream) "streamed" else "on the CPU (planned)", if (xp) |x| x.R else 0, if (xp) |x| (if (x.carve) " in the lm_head's VRAM" else "") else "", if (lent) |l| l.host.len >> 20 else 0, lend_ns / 1_000_000 });
    while (done < tokens.len) {
        if (warming) warm.advance(done);
        const t_chunk = ttft.now();
        defer ttft.add(.chunks, t_chunk);
        const chunk = tokens[done..@min(tokens.len, done + per)];
        const n = chunk.len;
        const p0 = st.pos;
        if (input) |in| try gpu.copy(b.streams, in.streams + done * H4 * 4, n * H4) else try embedToGpu(d, st, m.embed, chunk, p0, ch.streams, b.x, b.streams, H, c.hc_count);
        if (st.taps) |tp| try tp.ensureDev(gpu, n, c.hc_count);
        pp.mark(.embed);
        const gpu_prep = pfa != null and pfs != null and attn.batched(n) and !st.kv_f32 and st.kv_codec != .int8 and pfa.?.canGpuPrep() and pfs.?.canGpuPrep(c.rotary_dim);
        if (gpu_prep) {
            const r2 = c.rotary_dim / 2;
            for (0..n) |t| st.ropeAt(st.pos3(p0 + t), tab[t * 2 * r2 ..][0..r2], tab[t * 2 * r2 + r2 ..][0..r2]);
            try pfa.?.setTab(tab, n);
        }
        // (a short tail whose copy would cost more than the CPU's experts: on the CPU; resident layers still run on GPU)
        const want_stream = if (xp) |x| x.spans.len > 0 and n >= x.min_tokens and streamPays(x, c, n) else false;
        const want_res = if (xp) |x| x.n_res > 0 and n >= x.min_tokens else false;
        const on_gpu = if (xp) |x| (want_stream or want_res) and try x.beginMode(n, want_stream) else false;
        if (ttft.on()) std.debug.print("  chunk at {d}: {d} tokens, experts on the GPU {d} of {d} ({d} layers resident)\n", .{ done, n, if (on_gpu and want_stream and xp.?.ring != 0) xp.?.eg else 0, E, if (on_gpu) xp.?.n_res else 0 });
        var pending_inj: ?PendingInj = null;
        // an attention layer's new rows, on their way to the host: stored once its experts run
        var owed: ?Owed = null;
        for (m.layers, st.layers, 0..) |*layer, *ls, li| {
            if (layer.ple) |*p| {
                if (pending_inj) |pj| {
                    try finishPending(d, b, c, n, pj);
                    pending_inj = null;
                    pp.mark(.hyper);
                }
                try plePart(c, st, d, b, p, &ls.ple.?, li, ch, chunk);
                pp.mark(.ple);
            }
            try preAdd(d, b, c, &layer.attn_hc, d.attn_norm[li], n, true, pending_inj);
            pending_inj = null;
            if (st.taps) |tp| try tp.capture(gpu, d.k.mix, li, n, c.hc_count, b.normed, b.gate, b.streams);
            pp.mark(.hyper);
            switch (layer.kind) {
                .linear_attention => {
                    const g = &layer.gdn.?;
                    try gpu.mmDevEach(&.{ g.qkv, g.z, g.a, g.b }, n, b.x, &.{ b.raw, b.z, b.ga, b.gb });
                    pp.mark(.gdn_mm);
                    const t0 = @import("gpu.zig").Gpu.now();
                    try d.gdnRun(c, li, &ls.gdn.?, n, b.raw, b.z, b.ga, b.gb, b.o, b.qkv);
                    st.prof.gdn += @import("gpu.zig").Gpu.now() - t0;
                    pp.mark(.gdn);
                    try gpu.mmDev(g.out, n, b.o, b.y);
                    pp.mark(.gdn_mm);
                },
                .indexed_attention => {
                    const a = &layer.attn.?;
                    try gpu.mmDevEach(&.{ a.q, a.k, a.v, a.idx }, n, b.x, &.{ b.pq, b.pk, b.pv, b.pi });
                    if (input) |in| try gpu.get(in.iq[done * idn ..][0 .. n * idn], b.pi);
                    pp.mark(.attn_mm);
                    const on_dev = pfa != null and pfa.?.has(li) and attn.batched(n);
                    const gsel = pfs != null and attn.batched(n);
                    const t0 = @import("gpu.zig").Gpu.now();
                    if (on_dev and gsel and gpu_prep and try pfa.?.kvPrep(li, &ls.attn.?, p0, n, b.pk, b.pv, a.k_norm1p)) {
                        try pfa.?.qprep(b.pq, a.q_norm1p, &.{}, n);
                        const ginfo = try pfs.?.prepAndSelectDev(li, &ls.attn.?, p0, n, b.pi, pfa.?.tab, pfa.?.nrmIdxQ(), pfa.?.nrmIdxK(), a.idx_q1p, a.idx_k1p, pfa.?.rot, pfa.?.eps, st, ch.iq[0 .. n * idn]);
                        try pfa.?.attendDev(li, p0, n, pfs.?.rows(0), b.o, 0);
                        st.prof.attn += @import("gpu.zig").Gpu.now() - t0;
                        pp.mark(.attn);
                        try gpu.mmDev(a.o, n, b.o, b.y);
                        pp.mark(.attn_mm);
                        const kv_rb = if (st.kv_codec == .nvfp4) ls.attn.?.k4.row_bytes else ls.attn.?.k.row_bytes;
                        const later = on_gpu and xp.?.hasRes(li) and rowsAhead(c.top_k);
                        if (if (later) try pfa.?.kvSend(n, kv_rb, pfs.?.sendBytes(n, ginfo)) else null) |to| {
                            try pfs.?.groupsSend(li, n, b.pi, ginfo, to.dev);
                            owed = .{ .info = ginfo, .from = to.host };
                        } else {
                            try pfa.?.kvFetchHost(li, &ls.attn.?, st.allocator, st.pool, p0, n);
                            try pfs.?.fetchGroupsHost(li, &ls.attn.?, st.allocator, p0, n, b.pi, st, ginfo, ch.iq[0 .. n * idn]);
                        }
                        st.pos = p0 + n - 1;
                        st.ropeAt(st.pos3(st.pos), st.cos, st.sin);
                    } else {
                        if (!on_dev) try gpu.get(ch.qg[0 .. n * 2 * q_dim], b.pq); // (else they stay: qprep)
                        try gpu.get(ch.kk[0 .. n * kv_dim], b.pk);
                        try gpu.get(ch.vv[0 .. n * kv_dim], b.pv);
                        try gpu.get(ch.iq[0 .. n * idn], b.pi);
                        if (on_dev) {
                            try attn.chunkPrep(c, st, a, &ls.attn.?, p0, n, ch.qg, ch.kk[0 .. n * kv_dim], ch.vv[0 .. n * kv_dim], ch.iq[0 .. n * idn], ch.o[0..0], tab);
                            ttft.addInner(.attn_prep, @import("gpu.zig").Gpu.now() - t0);
                            pp.mark(.attn_cpu);
                            try pfa.?.qprep(b.pq, a.q_norm1p, tab, n);
                            if (gsel) { // groups and attention all on the GPU
                                try pfa.?.kvUp(li, &ls.attn.?, p0, n);
                                try pfs.?.select(li, &ls.attn.?.groups, p0, n, ch.iq[0 .. n * idn], 0, n);
                                try pfa.?.attendDev(li, p0, n, pfs.?.rows(0), b.o, 0);
                            } else try attnParts(c, st, pfa.?, &ls.attn.?, li, p0, n, ch.iq[0 .. n * idn], psel, b.o, stage != null);
                        } else if (gsel) { // the GPU's groups; gathered K/V on the GPU, else the CPU
                            var gb: GatherBy = .{ .s = pfs.?, .x = pfg, .out = b.o, .nv4 = st.kv_codec == .nvfp4, .pool = st.pool };
                            if (!try attn.chunkBy(c, st, a, &ls.attn.?, li, p0, n, ch.qg[0 .. n * 2 * q_dim], ch.kk[0 .. n * kv_dim], ch.vv[0 .. n * kv_dim], ch.iq[0 .. n * idn], ch.o[0 .. n * q_dim], &gb))
                                try gpu.put(b.o, ch.o[0 .. n * q_dim]);
                        } else {
                            try attn.chunk(c, st, a, &ls.attn.?, li, p0, n, ch.qg[0 .. n * 2 * q_dim], ch.kk[0 .. n * kv_dim], ch.vv[0 .. n * kv_dim], ch.iq[0 .. n * idn], ch.o[0 .. n * q_dim]);
                            try gpu.put(b.o, ch.o[0 .. n * q_dim]);
                        }
                        st.prof.attn += @import("gpu.zig").Gpu.now() - t0;
                        pp.mark(.attn);
                        try gpu.mmDev(a.o, n, b.o, b.y);
                        pp.mark(.attn_mm);
                    }
                },
            }
            try preAdd(d, b, c, &layer.mlp_hc, d.mlp_norm[li], n, true, .{ .y = b.y });
            pp.mark(.hyper);
            const mo = &layer.moe;
            // resident layers: the picks first, and the shared expert while the host sorts them
            var ahead_rt = false;
            if (on_gpu and xp.?.hasRes(li) and rowsAhead(c.top_k)) {
                try gpu.mmDevEach(&.{mo.router}, n, b.x, &.{b.logits});
                try routeN(c, gpu, b, n);
                ahead_rt = try xp.?.routeAhead(n, b.rsel, b.rw);
                gpu.sameRows();
                try gpu.mmDevEach(&.{ mo.sh_gate, mo.sh_up, mo.sh_scale }, n, b.x, &.{ b.sg, b.su, b.scale });
            } else try gpu.mmDevEach(&.{ mo.router, mo.sh_gate, mo.sh_up, mo.sh_scale }, n, b.x, &.{ b.logits, b.sg, b.su, b.scale });
            var sg = b.sg;
            var su = b.su;
            var S: u32 = @intCast(c.shared_inter * n);
            var ps = [_]?*anyopaque{ &sg, &su, &S };
            try gpu.launch(d.k.silu_mul, grid(S), .{ 256, 1, 1 }, 0, &ps);
            try gpu.mmDev(mo.sh_down, n, b.sg, b.shy);
            pp.mark(.moe_mm);
            if (on_gpu and xp.?.hasRes(li)) {
                try routedOnGpuRes(c, st, xp.?, ch, b, li, n, ahead_rt);
                if (owed) |o| { // (the picks came down behind these rows)
                    try gpu.segEnd();
                    if (ahead_rt) try hal.Backend.recordEvent(xp.?.ev_go, gpu.stream) else try hal.Backend.syncStream(gpu.stream);
                    try pfa.?.kvLand(li, &ls.attn.?, st.allocator, st.pool, p0, n, true);
                    try pfs.?.groupsLand(li, &ls.attn.?, st.allocator, p0, n, st, o.info, o.from);
                    owed = null;
                }
            } else if (on_gpu and want_stream and xp.?.ring != 0 and xp.?.has(li)) {
                try routedOnGpu(c, st, mo, xp.?, ch, b, li, n);
            } else if (n <= 255 and @import("pf_xcache.zig").usable(d, c, st, mo, li) and xrx.ok(d, arena.allocator(), H, @min(255, tokens.len, per))) {
                // short chunk: the VRAM cache's hits beside the CPU's misses (B4), same bits
                try gpu.get(ch.xs[0 .. n * H], b.x);
                try gpu.get(ch.mb.logits[0 .. n * E], b.logits);
                if (!st.bf16_experts) if (mo.bp) |bp| if (st.pool) |pl| @import("pf_xcache.zig").warm(&xw, pl.io, d.xc.?, li, bp, ch.mb.logits[0 .. n * E], n, c.top_k); // not what VRAM serves
                const tm = @import("gpu.zig").Gpu.now();
                _ = try @import("pf_xcache.zig").run(d, c, st, mo, li, n, ch, b, &xrx.rx.?);
                st.prof.moe += @import("gpu.zig").Gpu.now() - tm;
                pp.mark(.xcpu);
            } else {
                try gpu.get(ch.xs[0 .. n * H], b.x);
                try gpu.get(ch.mb.logits[0 .. n * E], b.logits);
                if (!st.bf16_experts) if (mo.bp) |bp| if (st.pool) |pl| xw.layer(pl.io, li, bp, ch.mb.logits[0 .. n * E], n, c.top_k);
                const tm = @import("gpu.zig").Gpu.now();
                moe.batchRouted(c, st, mo, li, &ch.mb, n, ch.xs[0 .. n * H], ch.ys[0 .. n * H]);
                st.prof.moe += @import("gpu.zig").Gpu.now() - tm;
                try gpu.put(b.y, ch.ys[0 .. n * H]);
                pp.mark(.xcpu);
            }
            if (li + 1 < m.layers.len and m.layers[li + 1].ple == null) {
                pending_inj = .{ .y = b.y, .shy = b.shy, .scale = b.scale };
            } else {
                try finishPending(d, b, c, n, .{ .y = b.y, .shy = b.shy, .scale = b.scale });
                pp.mark(.hyper);
            }
        }
        if (pending_inj) |pj| {
            try finishPending(d, b, c, n, pj);
            pp.mark(.hyper);
        }
        if (st.taps) |tp| try tp.fetch(gpu, n);
        if (sink) |s| {
            try gpu.get(ch.streams[0 .. n * H4], b.streams);
            pp.mark(.out);
            pp.fold();
            sink_ahead = ahead + (tokens.len - done - n);
            defer sink_ahead = 0;
            s.put(chunk, ch.streams[0 .. n * H4]);
            @memcpy(own, row(ch.streams, n - 1, H4));
        } else {
            try gpu.get(own[0..H4], b.streams + (n - 1) * H4 * 4);
            pp.mark(.out);
            pp.fold();
        }
        st.streams = own;
        if (done + n >= tokens.len or st.chunk_hook != null) hyper.pre(c, st, &m.mixer, st.x[0..H], null);
        st.pos = p0 + n;
        done += n;
        if (st.chunk_hook) |h| { // (other streams may step meanwhile: mm_bf16's sums for them)
            try d.plePull(st);
            gpu.bf_tc = false;
            defer gpu.bf_tc = true;
            try h.f(h.ctx);
        }
    }
    const t_fin = ttft.now();
    defer ttft.add(.finish, t_fin);
    if (lent) |l| { // the streamer's writes done first (release syncs its streams)
        if (xp) |x| x.release();
        lent = null;
        xpf.lent = null;
        const t0 = ttft.now();
        gpu.restore(l) catch |e| { // (its region dropped: no garbage read as the lm_head)
            restoreFailed(gpu, m);
            return e;
        };
        if (ttft.on()) std.debug.print("prefill: lm_head back in VRAM in {d} ms\n", .{(ttft.now() - t0) / 1_000_000});
    }
    try d.plePull(st);
    try d.pull(st);
}

/// The lm_head's bytes did not go back up: its region goes (the device step then fails as
/// not resident, loudly, rather than reading what the ring left there).
fn restoreFailed(gpu: anytype, m: *const Model) void {
    gpu.failed = true;
    @import("../gpu/hal.zig").noteRetired(error.GpuTransferFailed); // the lm_head could not go back up
    gpu.drop(m.lm_head);
    std.debug.print("zn: prefill: the lm_head could not go back to VRAM\n", .{});
}

/// Whether plePart runs wholly on the device for layer li (its kernels and buffers made).
pub fn pleOnDev(c: anytype, d: *Dev, p: anytype, ps: anytype, li: usize) bool {
    if (hal.metal or p.kernel > 16 or d.k_ple_pf_off or c.ple_embed_dim > c.hidden_size) return false;
    if (d.gpu.find(p.key) == null or d.gpu.find(p.value) == null) return false;
    if (d.k_ple_pf == null) for ([_][:0]const u8{ "k_ple_norms_n", "k_ple_conv_n", "k_ple_ring_n" }) |k| {
        _ = d.gpu.func(k) catch return false;
    };
    _ = d.pleLayer(c, p, ps, li) catch return false;
    return true;
}

/// prefill.plePart on the GPU: streams stay in VRAM (no 434 MB/chunk PCIe roundtrip);
/// only the gathered embeddings and the tiny conv ring cross PCIe. Falls back to CPU if needed.
pub fn plePart(c: anytype, st: *State, d: *Dev, b: *Bufs, p: anytype, ps: anytype, li: usize, ch: *prefill.Chunk, chunk: []const u32) !void {
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const E = c.ple_embed_dim;
    const n = chunk.len;
    const gpu = d.gpu;
    if (E > H or gpu.find(p.key) == null or gpu.find(p.value) == null) {
        const synced = try d.plePullLayer(st, li);
        try gpu.get(ch.streams[0 .. n * H4], b.streams);
        prefill.plePart(c, st, p, ps, ch, chunk);
        if (synced) try d.plePushLayer(st, li);
        try gpu.put(b.streams, ch.streams[0 .. n * H4]);
        return;
    }
    const t0 = @import("gpu.zig").Gpu.now();
    defer st.prof.ple += @import("gpu.zig").Gpu.now() - t0;
    @import("ple.zig").gatherChunk(c, st, p, ps, chunk, ch.emb[0 .. n * E]);
    try gpu.put(b.x, ch.emb[0 .. n * E]);
    try gpu.mmDevEach(&.{ p.key, p.value }, n, b.x, &.{ b.normed, b.y });
    if (!hal.metal and p.kernel <= 16 and !d.k_ple_pf_off) {
        const fresh = d.pledev[li] == null;
        if (d.pleLayer(c, p, ps, li)) |pd| {
            if (d.k_ple_pf == null) {
                const k0 = gpu.func("k_ple_norms_n") catch null;
                const k1 = gpu.func("k_ple_conv_n") catch null;
                const k2 = gpu.func("k_ple_ring_n") catch null;
                if (k0 != null and k1 != null and k2 != null) d.k_ple_pf = .{ k0.?, k1.?, k2.? } else d.k_ple_pf_off = true;
            }
            if (d.k_ple_pf) |kp| {
                try d.pleClaim(st, pd, ps, fresh);
                var p_st = b.streams;
                var p_key = b.normed;
                var p_val = b.y;
                var p_k1p = pd.key1p;
                var p_q1p = pd.query1p;
                var p_c1p = pd.conv1p;
                var p_cin = b.gate; // aliased to qkv (H4 floats/tok), free before GDN/attn
                var Hu: u32 = @intCast(H);
                var hcu: u32 = @intCast(c.hc_count);
                var eps: f32 = c.rms_norm_eps;
                var pn = [_]?*anyopaque{ &p_st, &p_key, &p_val, &p_k1p, &p_q1p, &p_c1p, &p_cin, &Hu, &hcu, &eps };
                try gpu.launch(kp[0], .{ @intCast(n), hcu, 1 }, .{ 256, 1, 1 }, 0, &pn);

                var p_cw = pd.convw;
                var p_ring = pd.ring;
                var next0: u32 = @intCast(ps.next);
                var frames: u32 = @intCast(pd.frames);
                var H4u: u32 = @intCast(H4);
                var Ku: u32 = @intCast(p.kernel);
                var dil: u32 = @intCast(p.dilation);
                var nu: u32 = @intCast(n);
                var pc = [_]?*anyopaque{ &p_st, &p_key, &p_cin, &p_cw, &p_ring, &next0, &frames, &H4u, &Ku, &dil, &nu };
                try gpu.launch(kp[1], .{ @intCast((H4 + 255) / 256), @intCast((n + 7) / 8), 1 }, .{ 256, 1, 1 }, 0, &pc);

                const keep: u32 = @intCast(@min(n, pd.frames));
                var pr = [_]?*anyopaque{ &p_cin, &p_ring, &next0, &frames, &H4u, &nu };
                try gpu.launch(kp[2], .{ @intCast((H4 + 255) / 256), keep, 1 }, .{ 256, 1, 1 }, 0, &pr);

                ps.next = (ps.next + n) % pd.frames;
                return;
            }
        } else |_| {}
    }
    const synced = try d.plePullLayer(st, li);
    try gpu.get(ch.streams[0 .. n * H4], b.streams);
    try gpu.get(ch.pkey[0 .. n * H4], b.normed);
    try gpu.get(ch.pval[0 .. n * H], b.y);
    @import("ple.zig").coreChunk(c, p, ps, st.pool, ch.streams[0 .. n * H4], ch.pkey[0 .. n * H4], ch.pval[0 .. n * H], n, ch.gate[0 .. n * H4]);
    if (synced) try d.plePushLayer(st, li);
    try gpu.put(b.streams, ch.streams[0 .. n * H4]);
}

/// Gather compact token embeddings (BF16 raw = 8x smaller upload, F32 = 4x smaller) into b.x
/// and broadcast to all hc streams on the GPU; falls back to embedChunk when disabled or unsupported.
fn embedToGpu(d: *Dev, st: *const State, table: @import("mat.zig").Mat, chunk: []const u32, p0: usize, scratch: []f32, bx: Ptr, bstreams: Ptr, H: usize, hc: usize) !void {
    const gpu = d.gpu;
    const n = chunk.len;
    const gpu_on = !hal.metal and !embed_gpu_off and !d.k_embed_pf_off and n <= 65535;
    if (gpu_on) {
        if (d.k_embed_pf == null) {
            const k0 = gpu.func("k_embed_bf16_expand") catch null;
            const k1 = gpu.func("k_embed_f32_expand") catch null;
            if (k0 != null and k1 != null) d.k_embed_pf = .{ k0.?, k1.? } else d.k_embed_pf_off = true;
        }
        if (d.k_embed_pf) |ke| {
            const per_task = 16;
            const tasks = (n + per_task - 1) / per_task;
            if (table.enc == .bf16 and st.spans.items.len == 0 and st.weight_probe == null) {
                const raw = std.mem.sliceAsBytes(scratch)[0 .. n * H * 2];
                const Ctx = struct {
                    table: @import("mat.zig").Mat,
                    chunk: []const u32,
                    raw: []u8,
                    H: usize,
                    fn work(x: *anyopaque, k: usize) void {
                        const j: *@This() = @ptrCast(@alignCast(x));
                        const rb = j.H * 2;
                        for (k * per_task..@min(j.chunk.len, (k + 1) * per_task)) |t| {
                            @memcpy(j.raw[t * rb ..][0..rb], j.table.rowsView(j.chunk[t], 1).data);
                        }
                    }
                };
                var ctx: Ctx = .{ .table = table, .chunk = chunk, .raw = raw, .H = H };
                if (st.pool) |pl| pl.run(tasks, &ctx, Ctx.work) else for (0..tasks) |k| Ctx.work(&ctx, k);
                try gpu.segEnd();
                try hal.Backend.upload(bx, raw, gpu.stream);
                var ps = bx;
                var pd = bstreams;
                var Hu: u32 = @intCast(H);
                var hcu: u32 = @intCast(hc);
                var nu: u32 = @intCast(n);
                var pa = [_]?*anyopaque{ &ps, &pd, &Hu, &hcu, &nu };
                try gpu.launch(ke[0], .{ @intCast((H + 255) / 256), nu, 1 }, .{ 256, 1, 1 }, 0, &pa);
                return;
            }
            const compact = scratch[0 .. n * H];
            const Ctx = struct {
                st: *const State,
                table: @import("mat.zig").Mat,
                chunk: []const u32,
                p0: usize,
                out: []f32,
                H: usize,
                fn work(x: *anyopaque, k: usize) void {
                    const j: *@This() = @ptrCast(@alignCast(x));
                    for (k * per_task..@min(j.chunk.len, (k + 1) * per_task)) |t| {
                        j.st.embed(j.table, j.chunk[t], j.p0 + t, j.out[t * j.H ..][0..j.H]);
                    }
                }
            };
            var ctx: Ctx = .{ .st = st, .table = table, .chunk = chunk, .p0 = p0, .out = compact, .H = H };
            if (st.pool) |pl| if (st.weight_probe == null) pl.run(tasks, &ctx, Ctx.work) else for (0..tasks) |k| Ctx.work(&ctx, k) else for (0..tasks) |k| Ctx.work(&ctx, k);
            try gpu.put(bx, compact);
            var ps = bx;
            var pd = bstreams;
            var Hu: u32 = @intCast(H);
            var hcu: u32 = @intCast(hc);
            var nu: u32 = @intCast(n);
            var pa = [_]?*anyopaque{ &ps, &pd, &Hu, &hcu, &nu };
            try gpu.launch(ke[1], .{ @intCast((H + 255) / 256), nu, 1 }, .{ 256, 1, 1 }, 0, &pa);
            return;
        }
    }
    embedChunk(st, table, chunk, p0, scratch, H, hc);
    try gpu.put(bstreams, scratch[0 .. n * H * hc]);
}

/// The chunk's embedding rows into each token's hc streams. The table's rows fault in from
/// the disk (4 KB each, scattered), so the pool reads them a few tokens a task.
fn embedChunk(st: *const State, table: @import("mat.zig").Mat, chunk: []const u32, p0: usize, streams: []f32, H: usize, hc: usize) void {
    const per_task = 16;
    const Ctx = struct {
        st: *const State,
        table: @import("mat.zig").Mat,
        chunk: []const u32,
        p0: usize,
        streams: []f32,
        H: usize,
        hc: usize,
        fn work(x: *anyopaque, k: usize) void {
            const j: *@This() = @ptrCast(@alignCast(x));
            for (k * per_task..@min(j.chunk.len, (k + 1) * per_task)) |t| {
                const r = j.streams[t * j.H * j.hc ..][0 .. j.H * j.hc];
                j.st.embed(j.table, j.chunk[t], j.p0 + t, r[0..j.H]);
                for (1..j.hc) |s| @memcpy(r[s * j.H ..][0..j.H], r[0..j.H]);
            }
        }
    };
    var ctx: Ctx = .{ .st = st, .table = table, .chunk = chunk, .p0 = p0, .streams = streams, .H = H, .hc = hc };
    const tasks = (chunk.len + per_task - 1) / per_task;
    if (st.pool) |pl| if (st.weight_probe == null) return pl.run(tasks, &ctx, Ctx.work);
    for (0..tasks) |k| Ctx.work(&ctx, k);
}

/// VRAM fit(d, b, c, n) has yet to take: past what is held, a whole new set of the buffers,
/// the F16 copy (its scales a sixteenth) and the GDN scratch (each made before the old goes).
fn fitBytes(d: *const Dev, b: *const Bufs, c: anytype, n: usize) u64 {
    const bq = 2 * n * c.hidden_size * c.hc_count;
    const scr = Dev.scratchLen(c.num_v_heads, n);
    return b.growBytes(c, n) + (if (bq > d.gpu.bcap) bq + bq / 16 else 0) + (if (scr > d.scr_cap) 4 * scr else 0);
}

/// The buffers for chunks of n, the GEMMs' input copy (F16 of the widest input) and the GDN
/// core's scratch; on a refusal the buffers go back.
fn fit(d: *Dev, b: *Bufs, c: anytype, n: usize) !void {
    if (hal.ctxDead()) return error.NoVramForPrefill; // a dead context: the host path
    errdefer b.free(d);
    try b.ensure(d, c, n);
    try d.gpu.ensureBq(2 * n * c.hidden_size * c.hc_count);
    try d.gdnScratch(c.num_v_heads, n);
}

/// Groups (on the CPU: ZINC_PF_GSEL=0, or tracing) and GPU attention of a chunk prepared
/// (queries on the GPU, qprep); staged (pinned), in two parts: the second half's groups
/// are picked while the GPU attends the first.
fn attnParts(c: anytype, st: *State, x: *PfAttn, as: *attn.AttnState, li: usize, p0: usize, n: usize, iq: []const f32, sel: []u32, out: Ptr, staged: bool) !void {
    const kb = c.idx_budget / c.idx_group;
    const h = if (staged and n >= 128 and !split_off) n / 2 else n;
    try x.kvUp(li, as, p0, n); // all of it first: K/V from pageable RAM may wait on the stream
    var at: usize = 0;
    while (at < n) {
        const cnt = if (at == 0) h else n - h;
        try attn.chunkSelPart(c, st, as, li, p0, n, iq, sel, at, cnt);
        try x.attend(li, p0 + at, cnt, &.{}, &.{}, sel[at * kb ..], out, at);
        at += cnt;
    }
}

/// Tests: tokens a chunk, as ZINC_PREFILL_CHUNK.
pub var pin: ?usize = null;
/// Prompts shorter than this keep the lm_head where it is (tests lower it).
pub var lend_min: usize = 1024;
/// ZINC_PF_SPLIT=0: attention's groups and GPU work in one part (A/B).
var split_off = false;
/// ZINC_PF_ROUTE=0: streamed experts' routing on the CPU from the logits (A/B).
var route_off = false;
/// ZINC_INJ_RMS4=1 opt-in: k_inject_rms_q4 (and its sm_120 twin) sum in a different
/// order than the loop path, so both stay off until the env asks for them. preAdd reads
/// injRms4Enabled() directly: round/batch calls never set inj_rms4_off, and its stale
/// false default let them run the fast kernels whatever the env said.
pub fn injRms4Enabled() bool {
    const v = libc.getenv("ZINC_INJ_RMS4") orelse return false;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}
/// ZINC_PF_EMBED_GPU=0: disable compact GPU embed expand (A/B).
var embed_gpu_off = false;

/// attn.chunkBy's picker at long context: the GPU's groups (pf_sel), then attention over
/// gathered K/V (pf_attn's gather mode) when their union fits.
const GatherBy = struct {
    s: *PfSel,
    x: ?*PfAttn,
    out: Ptr,
    nv4: bool,
    pool: ?*@import("pool.zig").Pool = null,
    pub fn chunkSel(g: *GatherBy, li: usize, groups: anytype, p0: usize, n: usize, iq: []const f32, sel: []u32) !void {
        return g.s.chunkSel(li, groups, p0, n, iq, sel);
    }
    pub fn attend(g: *GatherBy, li: usize, as: *const attn.AttnState, p0: usize, n: usize, q: []const f32, sel: []const u32) !bool {
        _ = li;
        const x = g.x orelse return false;
        return x.gatherAttendPool(g.pool, as, g.nv4, p0, n, q, sel, g.out);
    }
};

/// Context past which a prefill frees decode's mirror first.
pub var long_from: usize = 16384;

/// A retired conversation's long-context mirror grant back to the planner.
pub fn releaseLong(st: *const State) void {
    const d = st.trunk orelse return;
    const a = d.ad orelse return;
    if (a.st == st) a.releaseLong();
}

/// Free the selection's device keys kept for st's next slice.
pub fn dropSel(st: *const State) void {
    const d = st.trunk orelse return;
    const x = d.pfs orelse return;
    if (x.owner != @as(*const anyopaque, st)) return;
    x.deinit();
    d.pfs = null;
}

/// Free attention's device K/V kept for st's next slice (a prompt cut short).
pub fn dropKept(st: *const State) void {
    const d = st.trunk orelse return;
    const x = d.pfa orelse return;
    if (x.owner != @as(*const anyopaque, st)) return;
    x.deinit();
    d.pfa = null;
}

/// All a prompt keeps between its slices, st's prompt cut short: the device K/V, the keys
/// and the raised chunk's buffers.
pub fn dropCut(st: *const State) void {
    const d = st.trunk orelse return;
    const owner: *const anyopaque = st;
    const kept = (if (d.pfa) |x| x.owner == owner else false) or (if (d.pfs) |x| x.owner == owner else false);
    dropKept(st);
    dropSel(st);
    if (!kept) return;
    dropChunk(d);
    if (d.pf.cap == 0) return;
    d.gpu.dropSlots(); // (int8 slots may point into them)
    d.pf.free(d);
    d.gpu.dropBq();
    d.dropScratch();
}

/// Prefill's inner timers at a point, for ZINC_TTFT_PROF's breakdown.
const Prof = struct {
    busy: u64,
    moe: u64,
    attn: u64,
    gdn: u64,
    ple: u64,
    hyper: u64,
    fn take(st: *const State, gpu: anytype) Prof {
        const p = st.prof;
        return .{ .busy = gpu.busy_ns, .moe = p.moe, .attn = p.attn, .gdn = p.gdn, .ple = p.ple, .hyper = p.hyper };
    }
    fn since(now_: Prof, then: Prof) void {
        ttft.addInner(.gpu_wait, now_.busy - then.busy);
        ttft.addInner(.experts, now_.moe - then.moe);
        ttft.addInner(.attn, now_.attn - then.attn);
        ttft.addInner(.gdn, now_.gdn - then.gdn);
        ttft.addInner(.ple, now_.ple - then.ple);
        ttft.addInner(.hyper, now_.hyper - then.hyper);
    }
};

/// b.y = layer li's routed experts for the chunk: routed on the CPU, experts [0, eg)
/// streamed to the GPU, the rest on the CPU meanwhile.
/// Whether k_route_n picks the experts (ad_route holds 32 a token; ZINC_PF_ROUTE=0: no).
pub fn gpuRoutes(k: usize) bool {
    return !route_off and k <= 32;
}

const Owed = struct { info: PfSel.GpuPrepInfo, from: [*]const u8 };

/// Whether a resident layer's picks and new K/V come down while the GPU goes on
/// (ZINC_PF_AHEAD=0: it waits for each, as before).
fn rowsAhead(k: usize) bool {
    const S = struct {
        var on: ?bool = null;
    };
    if (S.on == null) S.on = if (libc.getenv("ZINC_PF_AHEAD")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    return S.on.? and hal.vulkan() and gpuRoutes(k);
}

fn routeN(c: anytype, gpu: anytype, b: *Bufs, n: usize) !void {
    var pl = b.logits;
    var Eu: u32 = @intCast(c.num_experts);
    var ku: u32 = @intCast(c.top_k);
    var norm: u32 = @intFromBool(c.norm_topk_prob);
    var ps = b.rsel;
    var pw = b.rw;
    var p = [_]?*anyopaque{ &pl, &Eu, &ku, &norm, &ps, &pw };
    try gpu.launch(try gpu.func("k_route_n"), .{ @intCast(n), 1, 1 }, .{ 32, 1, 1 }, 0, &p);
}

/// ahead: routeAhead has the picks.
fn routedOnGpuRes(c: anytype, st: *State, x: *xpf.XPf, ch: *prefill.Chunk, b: *Bufs, li: usize, n: usize, ahead: bool) !void {
    const H = c.hidden_size;
    const E = c.num_experts;
    const gpu = x.gpu;
    const k = c.top_k;
    if (ahead) {
        try x.routeLand(ch.mb.sel[0 .. n * k], ch.mb.wts[0 .. n * k]);
        moe.sortSlots(&ch.mb, n * k, E);
    } else if (!gpuRoutes(k)) {
        try gpu.get(ch.mb.logits[0 .. n * E], b.logits);
        moe.group(c, st, li, &ch.mb, n, ch.xs[0 .. n * H]);
    } else {
        try routeN(c, gpu, b, n);
        try gpu.get(@ptrCast(ch.mb.sel[0 .. n * k]), b.rsel);
        try gpu.get(ch.mb.wts[0 .. n * k], b.rw);
        moe.sortSlots(&ch.mb, n * k, E);
    }
    const rtr = @import("route_trace.zig");
    if (rtr.on()) rtr.add(c.layer_kinds.len, E, k, li, n, k, k, ch.mb.sel, ch.mb.wts);
    pp.mark(.route);
    const tm = @import("gpu.zig").Gpu.now();
    defer st.prof.moe += @import("gpu.zig").Gpu.now() - tm;
    var used: usize = 0;
    if (ttft.on()) for (0..E) |e| {
        used += @intFromBool(ch.mb.start[e + 1] > ch.mb.start[e]);
    };
    try x.launchRes(li, &ch.mb, n, b.x);
    ttft.experts(used, E, 0);
    try x.finish(n, b.y, false);
    pp.mark(.xsum);
}

fn routedOnGpu(c: anytype, st: *State, mo: *const moe.Moe, x: *xpf.XPf, ch: *prefill.Chunk, b: *Bufs, li: usize, n: usize) !void {
    const H = c.hidden_size;
    const E = c.num_experts;
    const gpu = x.gpu;
    const share = x.eg < E;
    const k = c.top_k;
    if (share) try gpu.get(ch.xs[0 .. n * H], b.x);
    if (!gpuRoutes(k)) {
        try gpu.get(ch.mb.logits[0 .. n * E], b.logits);
        moe.group(c, st, li, &ch.mb, n, ch.xs[0 .. n * H]); // (x only for hooks, off here)
    } else { // routed on the GPU (moe.route's picks and weights): n x k of each down, not the logits
        var pl = b.logits;
        var Eu: u32 = @intCast(E);
        var ku: u32 = @intCast(k);
        var norm: u32 = @intFromBool(c.norm_topk_prob);
        var ps = b.rsel;
        var pw = b.rw;
        var p = [_]?*anyopaque{ &pl, &Eu, &ku, &norm, &ps, &pw };
        try gpu.launch(try gpu.func("k_route_n"), .{ @intCast(n), 1, 1 }, .{ 32, 1, 1 }, 0, &p);
        try gpu.get(@ptrCast(ch.mb.sel[0 .. n * k]), b.rsel);
        try gpu.get(ch.mb.wts[0 .. n * k], b.rw);
        moe.sortSlots(&ch.mb, n * k, E);
    }
    const rtr = @import("route_trace.zig");
    if (rtr.on()) rtr.add(c.layer_kinds.len, E, k, li, n, k, k, ch.mb.sel, ch.mb.wts);
    pp.mark(.route);
    const tm = @import("gpu.zig").Gpu.now();
    defer st.prof.moe += @import("gpu.zig").Gpu.now() - tm;
    var used: usize = 0;
    if (ttft.on()) for (x.gpuIds(li)) |e| {
        used += @intFromBool(ch.mb.start[e + 1] > ch.mb.start[e]);
    };
    const c0 = x.copied; // (the copies launch queues: this layer's late pieces and the next ones)
    try x.launch(li, &ch.mb, n, b.x);
    ttft.experts(used, x.eg, x.copied - c0);
    if (share) {
        const ys = ch.ys[0 .. n * H];
        @memset(ys, 0);
        const t1 = @import("gpu.zig").Gpu.now();
        moe.bpBatchIds(c, st, mo.bp.?, &ch.mb, n, ch.xs[0 .. n * H], ys, x.cpuIds(li));
        x.noteCpu(li, &ch.mb, @as(f64, @floatFromInt(@import("gpu.zig").Gpu.now() - t1)) / 1e6);
        try gpu.put(b.y, ys);
        pp.mark(.xcpu);
    }
    try x.finish(n, b.y, share);
    pp.mark(.xsum);
}

/// A prompt's chunks: tokens each, whether the routed experts may stream to the GPU, and
/// whether the lm_head's VRAM is lent to the streamer meanwhile.
pub const Plan = struct { per: usize, stream: bool = true, lend: bool = false };

/// Modelled ms of a layer of a chunk of n (xpf_cost.zig at the streamer's rates, its CPU's
/// calibrated by the shares it ran): the experts streamed at the GPU share it would pick, or
/// all on the CPU; routing uniform (the plan comes before any chunk's).
fn layerMs(xs: ?*const xpf.XPf, c: anytype, n: usize, stream: bool) f64 {
    const E = c.num_experts;
    if (E > 1024 or n == 0) return 0;
    const k = if (xs) |x| x.rates() else xc.Cost.fromEnv();
    const s = xc.Shape.of(E, c.top_k, c.hidden_size, c.moe_inter, expertBytes(c));
    var u: [1024]f32 = undefined;
    var id: [1024]u16 = undefined;
    @memset(u[0..E], 1 / @as(f32, @floatFromInt(E)));
    for (id[0..E], 0..) |*v, e| v.* = @intCast(e);
    if (!stream) return xc.layerMs(k, s, u[0..E], n, 0, 0, 0);
    const pe = @max(1, @min(E, if (xpf.Opts.fromEnv()) |o| o.piece else 32));
    const held = if (xs) |x| x.heldMean() else 0; // a cache at the plan's streamer: its held experts off the copy term
    const eg = xc.pick(k, s, u[0..E], id[0..E], n, pe, .id, held);
    return xc.layerMs(k, s, u[0..E], n, eg, xc.runsOf(id[0..E], eg, pe), xc.heldShare(held, eg));
}

/// Modelled ms of a prompt of n_tok in chunks of per, every layer.
fn promptMs(xs: ?*const xpf.XPf, c: anytype, n_tok: usize, per: usize, layers: usize, stream: bool) f64 {
    var ms = @as(f64, @floatFromInt(n_tok / per)) * layerMs(xs, c, per, stream);
    if (n_tok % per > 0) ms += layerMs(xs, c, n_tok % per, stream);
    return ms * @as(f64, @floatFromInt(layers));
}

/// Whether a chunk of n streams its experts at less modelled time than the CPU takes them.
fn streamPays(xs: ?*const xpf.XPf, c: anytype, n: usize) bool {
    return layerMs(xs, c, n, true) < layerMs(xs, c, n, false);
}

/// Bytes of a routed expert in the streamed formats (BP3 gate_up, Q4 down, their scales).
fn expertBytes(c: anytype) usize {
    const H = c.hidden_size;
    const I = c.moe_inter;
    return 2 * I / 8 * (H / 128) * 384 + 2 * I * (H / 128) * 2 + H / 8 * (I / 128) * 512 + H * (I / 128) * 2;
}

/// Modelled ms of lending the lm_head (down and back up, pageable, ~10 GB/s each way).
const lend_ms_per_gb: f64 = 200;

/// The chunk plan: ZINC_PREFILL_CHUNK pins the tokens a chunk; else the caller's, raised
/// (768 to 4096) when VRAM holds the bigger buffers beside attention's K/V (one slot: layers
/// take turns) and the streamer's least (a layer of ring and its work buffers). Each way to
/// run the prompt (experts streamed or on the CPU, the lm_head lent to the ring or not) gets
/// its largest chunk; the least modelled time wins. ZINC_PF_LEND=0|1 and ZINC_XPF=0 pin
/// those choices. `head`: bytes the lm_head would lend (0: none).
fn resCount(m: *const Model, d: *const Dev) usize {
    if (hal.metal) return 0;
    const xc_ = d.xc orelse return 0;
    const c = &m.cfg;
    var n: usize = 0;
    for (m.layers, 0..) |*l, li| {
        if (xc_.resident(li) and xpf.resEligible(l.moe.bp, c.num_experts, c.hidden_size, c.moe_inter)) n += 1;
    }
    return n;
}

fn chunkPlan(m: *const Model, st: *const State, d: *Dev, n_tok: usize, per: usize, head: usize) Plan {
    const lend_env: ?bool = if (std.c.getenv("ZINC_PF_LEND")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else null;
    const can_lend = head > 0 and (lend_env orelse true) and n_tok >= lend_min;
    const pinned: ?usize = if (std.c.getenv("ZINC_PREFILL_CHUNK")) |v| @max(1, std.fmt.parseInt(usize, std.mem.span(v), 10) catch per) else pin;
    const hooks = st.calib != null or st.collect != null or st.weight_probe != null or st.bf16_experts;
    const opts = xpf.Opts.fromEnv();
    const can_stream = !d.xpf_off and !hooks and opts != null;
    // (every layer resident: no ring to lend the lm_head's VRAM to)
    if (pinned) |pc| return .{ .per = pc, .lend = can_stream and can_lend and (lend_env orelse (n_tok > pc and resCount(m, d) < m.layers.len)) };
    if (per < 256 or n_tok <= per or hooks) return .{ .per = per };
    const c = &m.cfg;
    const H = c.hidden_size;
    var buf: usize = 0;
    for (Bufs.allocSizes(c)) |sz| buf += 4 * sz;
    // the GEMMs' F16 inputs and the GDN core's scratch, a token
    const tok = buf + 2 * H * c.hc_count + 4 * c.num_v_heads * (2 * 128 + 1);
    var n_attn: usize = 0;
    for (c.layer_kinds) |k| n_attn += @intFromBool(k == .indexed_attention);
    const held = if (d.pfa) |x| PfAttn.slotBytes(c, x.slots, n_attn, x.cap, x.n_cap) else 0;
    const held_sel = if (d.pfs) |x| PfSel.bytes(c, n_attn, x.cap, x.n_cap) else 0;
    // (with decode's expert cache: what it gives back on a refusal, hal.oom_hook)
    const cache = if (hal.oom_hook != null) if (@import("xadapt.zig").active) |a| a.x.heldBytes() else 0 else 0;
    const free = @import("placement.zig").avail(d.gpu) + d.pf.cap * buf + held + held_sel + cache;
    const layers = m.layers.len;
    const n_res = resCount(m, d);
    const need_ring = n_res < layers;
    // (none fits: the caller's chunk, the streamer and attention asking for themselves)
    var best: Plan = .{ .per = per, .stream = can_stream };
    var best_ms = std.math.inf(f64);
    const cands = [_]usize{ 4096, 3072, 2048, 1536, 1024, 768 };
    for ([_]bool{ true, false }) |stream| {
        if (stream and !can_stream) continue;
        for ([_]bool{ false, true }) |lend| {
            if (lend and !(stream and can_lend and need_ring)) continue;
            const lent: usize = if (lend) head else 0;
            for (0..cands.len + 1) |i| {
                const cand = if (i < cands.len) cands[i] else per; // (the caller's last)
                if (i < cands.len and cand <= per) continue;
                // attention at its least (a slot of K/V: layers take turns sending theirs up)
                const kv = PfAttn.slotBytes(c, 1, n_attn, st.pos + n_tok + st.pf_ahead, cand);
                const sel = PfSel.bytes(c, n_attn, st.pos + n_tok + st.pf_ahead, cand);
                const xp = if (stream and cand >= opts.?.min_tokens) streamDriverBytesRes(c, cand, lent, need_ring, false) else 0;
                // (attention leaves 300 MB free; 50 MB of slack)
                if (cand * tok + xp + kv + sel + (350 << 20) > free) continue;
                const n = @min(cand, n_tok);
                const eff_layers = if (stream) layers - n_res else layers;
                var ms = promptMs(d.xpf, c, n_tok, n, eff_layers, stream);
                if (lend) ms += lend_ms_per_gb * @as(f64, @floatFromInt(head)) / 1e9;
                if (ms < best_ms) {
                    best_ms = ms;
                    best = .{ .per = n, .stream = stream, .lend = lend };
                }
                break; // (the largest that fits)
            }
        }
    }
    if (lend_env) |v| best.lend = v and best.stream and can_lend;
    return best;
}

/// VRAM the expert streamer asks the driver for, at chunks of n with `lent` bytes lent
/// (xpf.acquire's carving: ring and work buffers there if they fit, else the ring alone):
/// a layer of ring, its work buffers, and the 300 MB it leaves free.
fn streamDriverBytes(c: anytype, n: usize, lent: usize) u64 {
    return streamDriverBytesRes(c, n, lent, true, true);
}

fn streamDriverBytesRes(c: anytype, n: usize, lent: usize, with_ring: bool, with_reserve: bool) u64 {
    const H = c.hidden_size;
    const I = c.moe_inter;
    const ring = if (with_ring) c.num_experts * expertBytes(c) else 0;
    const gu_b: usize = if (2 * I <= H) 0 else 8 * I;
    const act = n * (H + H / 16 + c.top_k * (gu_b + I + I / 16 + 4 * H + 16));
    const res: u64 = if (with_reserve) (300 << 20) else 0;
    if (ring + act + 8 * 256 <= lent) return 0;
    if (with_ring and ring / 2 <= lent) return act + res;
    return ring + act + res;
}

/// The expert streamer for chunks of up to `cap` tokens (made on first use), or null: the
/// routed experts stay on the CPU (hooks that need them there, no bitplane experts, too
/// small a chunk, ZINC_XPF=0, or a refused budget).
fn streamer(m: *const Model, st: *State, d: *Dev, cap: usize) ?*xpf.XPf {
    if (st.calib != null or st.collect != null or st.weight_probe != null or st.bf16_experts or d.xpf_off) return null;
    const o = xpf.Opts.fromEnv() orelse return null;
    const n_res = resCount(m, d);
    if (cap < o.min_tokens) return null;
    const res_opt: ?xpf.XPf.Res = if (n_res > 0) .{ .ptrs = d.xc.?.res, .stride = d.xc.?.slot_bytes, .off = d.xc.?.off } else null;
    if (d.xpf) |x| {
        // (experts attached again since: its spans are stale)
        const same = if (x.spans.len == 0) true else for (m.layers, 0..) |*l, li| {
            if (x.has(li)) break if (l.moe.bp) |bp| x.spans[0][0].ptr == bp.gu[0].data else false;
        } else false;
        const rewarm = x.unpinned_warm and !@import("warm.zig").pinUnsafe(); // can pin now
        if (x.cap >= cap and same and !rewarm and x.matchesRes(res_opt)) return x;
        x.deinit();
        d.xpf = null;
    }
    const c = &m.cfg;
    var layers: [256]?@import("bpx.zig").Layer = undefined;
    if (m.layers.len > layers.len) return null;
    for (m.layers, layers[0..m.layers.len]) |*l, *o2| o2.* = if (l.moe.bp) |bp| bp else null;
    const io: ?std.Io = if (st.pool) |p| p.io else null;
    const want_ring = cap >= o.min_tokens;
    d.xpf = xpf.XPf.initRes(d.gpa, d.gpu, io, layers[0..m.layers.len], c.num_experts, c.hidden_size, c.moe_inter, c.top_k, cap, o, res_opt, want_ring) catch |e| blk: {
        @import("diag.zig").set("{s}", .{@errorName(e)});
        break :blk null;
    };
    const x = d.xpf orelse {
        // VRAM short now: this prompt's experts on the CPU, the next asks again
        if (!xpf.XPf.short) d.xpf_off = true;
        if (!@import("builtin").is_test) std.debug.print("prefill experts stay on the CPU{s}: {s}\n", .{ if (xpf.XPf.short) " for this prompt" else "", @import("diag.zig").last });
        return null;
    };
    x.min_tokens = o.min_tokens;
    attachCache(x, d, m); // held experts copy device-to-device (B3); null: as before
    if (!@import("builtin").is_test) std.debug.print("prefill experts on the GPU: {d} layers resident, {d} streamed ({d} of {d} a layer, {d} slots of {d} ({d} MB), {s}, copy {d:.1} GB/s{s})\n", .{ x.n_res, x.spans.len, x.eg, c.num_experts, x.R, x.pe, x.R * x.slot_bytes >> 20, if (x.spans.len == 0) "all resident" else if (x.reg != null) "pinned in place" else "through a pinned ring", x.cost.copy_gbs, if (xpf.measured_copy_gbs != null) " measured" else "" });
    return x;
}

/// The decode cache (d.xc) as the streamer sees it: experts it holds copy
/// device-to-device into the ring instead of re-streaming from RAM (audit B3, ~25% of
/// a copy-bound layer on a small card). Only when the slot layout is the streamer's:
/// same H/I/E, slot bytes equal to one expert's four spans, spans at the slot's
/// offsets (bits square: streamer BP3/Q4, cache widest bits BP3/Q4). Else null, and
/// the streamer copies exactly as before.
fn attachCache(x: *xpf.XPf, d: *Dev, m: *const Model) void {
    const cs = cacheSrc(d, m, x) orelse {
        x.attachCache(null);
        return;
    };
    x.attachCache(cs);
}

fn cacheSrc(d: *Dev, m: *const Model, x: *const xpf.XPf) ?xpf.CacheSrc {
    // opt-in until measured (review-b19): the cost credit moves the GPU/CPU split, so prefill bits change vs main
    const on = if (libc.getenv("ZINC_XPF_REUSE")) |v| std.mem.span(v)[0] == '1' else false;
    if (!on) return null;
    const xcch = d.xc orelse return null;
    const c = &m.cfg;
    if (xcch.hidden != x.H or xcch.inter != x.I or xcch.experts != x.E) return null;
    var xb: usize = 0;
    for (x.per) |p| xb += p;
    if (xcch.slot_bytes != xb) return null;
    var co: usize = 0;
    for (x.per, xcch.off) |p, o| {
        if (o != co) return null;
        co += p;
    }
    if (c.num_experts == 0 or xcch.layers != m.layers.len) return null;
    const Ad = struct {
        fn held(ctx: *anyopaque, li: usize, e: usize) ?Ptr {
            const a: *xcache.XCache = @ptrCast(@alignCast(ctx));
            return a.held(li, e);
        }
        fn share(ctx: *anyopaque, li: usize) f32 {
            const a: *xcache.XCache = @ptrCast(@alignCast(ctx));
            return a.heldShare(li); // occupancy (landed slots), not the quota
        }
        fn ready(ctx: *anyopaque) anyerror!void {
            const a: *xcache.XCache = @ptrCast(@alignCast(ctx));
            return a.waitFills();
        }
    };
    return .{ .ctx = xcch, .held = Ad.held, .held_share = Ad.share, .ready = Ad.ready };
}

test "chunk buffers that run out of memory partway are all freed" {
    const testing = std.testing;
    const Gpu = @import("gpu.zig").Gpu;
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var d: Dev = undefined;
    d.gpu = gpu;
    const c = .{ .hidden_size = 64, .hc_count = 2, .num_v_heads = 2, .v_head_dim = 8, .num_heads = 2, .head_dim = 8, .num_kv_heads = 1, .num_k_heads = 1, .k_head_dim = 8, .hc_lowrank = 4, .idx_heads = 1, .idx_head_dim = 8, .num_experts = 4, .shared_inter = 16, .top_k = 2 };
    var b: Bufs = .{};
    // allocF32 takes a host buffer from gpu.gpa: the sixth buffer fails
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 5 });
    gpu.gpa = failing.allocator();
    const r = b.ensure(&d, c, 3);
    gpu.gpa = testing.allocator;
    try testing.expectError(error.OutOfMemory, r);
    for (b.all()) |p| try testing.expectEqual(@as(Ptr, 0), p.*);
    try b.ensure(&d, c, 3);
    try testing.expectEqual(@as(usize, 3), b.cap);
    b.free(&d);
}

test "the plan's yardstick at the real shape: streaming pays at any chunk; a lent lm_head holds the ring" {
    const testing = std.testing;
    const c = .{ .hidden_size = 2048, .moe_inter = 512, .top_k = 8, .num_experts = 256 };
    // (xpf_cost: the CPU reads each expert's weights, ~40 us, however few tokens it has)
    for ([_]usize{ 64, 512, 4096 }) |n| try testing.expect(streamPays(null, c, n));
    // 11K tokens: 4 chunks of 3072 streamed beat 11 of 1024, and the CPU's experts at 4096
    try testing.expect(promptMs(null, c, 11089, 3072, 40, true) < promptMs(null, c, 11089, 1024, 40, true));
    try testing.expect(promptMs(null, c, 11089, 1024, 40, true) < promptMs(null, c, 11089, 4096, 40, false));
    // the bf16 lm_head (1017 MB) holds a layer's ring and its buffers at 2048; with gu aliased
    // into yk, int8's 500 MB holds both at 2048 and holds the ring at 4096
    try testing.expectEqual(@as(u64, 0), streamDriverBytes(c, 2048, 1017 << 20));
    try testing.expectEqual(@as(u64, 0), streamDriverBytes(c, 2048, 500 << 20));
    const ring = 256 * expertBytes(c);
    try testing.expectEqual(streamDriverBytes(c, 4096, 0) - ring, streamDriverBytes(c, 4096, 500 << 20));
}

test "chunkPlan/leave keep exactly one 300MB reserve (PR75 e7c391ee double-count fix)" {
    const testing = std.testing;
    const c = .{ .hidden_size = 2048, .moe_inter = 512, .top_k = 8, .num_experts = 256 };
    // the no-reserve form must be exactly the with-reserve form minus 300MB (or 0 when lent covers it)
    const with_res = streamDriverBytesRes(c, 2048, 0, true, true);
    const no_res = streamDriverBytesRes(c, 2048, 0, true, false);
    try testing.expectEqual(with_res -| (300 << 20), no_res);
    const with_res2 = streamDriverBytesRes(c, 2048, 500 << 20, true, true);
    const no_res2 = streamDriverBytesRes(c, 2048, 500 << 20, true, false);
    try testing.expectEqual(with_res2 -| (300 << 20), no_res2);
}
