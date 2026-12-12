//! Prefill with the trunk resident on the GPU, the batched counterpart of devstep.zig: a
//! chunk's streams stay in VRAM through every layer; hyper-connections, GDN (batched
//! projections, then the recurrence token by token) and the shared expert run there. Each
//! layer crosses PCIe for its routed experts (x and router logits down, the sum up). The PLE
//! layer and attention's norms, cache rows and group keys run on the CPU around their own
//! copies; the indexer's selection and attention on the GPU when its K/V fit (pf_attn.zig).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const Hyper = @import("hyper.zig").Hyper;
const Dev = @import("devstep.zig").Dev;
const prefill = @import("prefill.zig");
const hyper = @import("hyper.zig");
const attn = @import("attn.zig");
const moe = @import("moe.zig");
const xpf = @import("xpf.zig");
const xc = @import("xpf_cost.zig");
const xres = @import("xpf_res.zig");
const PfAttn = @import("pf_attn.zig").PfAttn;
const PfSel = @import("pf_sel.zig").PfSel;
const ttft = @import("ttft.zig");
const pp = @import("pf_prof.zig");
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

    /// [buffer, host]: buffers kept in another's VRAM, their uses never overlapping (normed
    /// and gate live inside pre; raw from the GDN projections to the core, qkv inside it,
    /// pq in attention layers only). ~96 KB a token less: longer chunks fit.
    const aliases = [_][2]usize{ .{ 1, 7 }, .{ 3, 21 }, .{ 12, 7 } };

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
    return preFold(d, b, c, h, norm, n, with_inject, .none);
}

/// What the norm of pre folds in first (one pass over the streams, not three): the last
/// block's inject (k_inject), after the MoE also its shared expert's scaled add (add_sig).
pub const Fold = enum { none, inject, inject_sh };

/// The fold done on its own (no pre follows: a PLE layer next, the chunk's end).
pub fn flushFold(d: *Dev, b: *Bufs, c: anytype, n: usize, f: Fold) !void {
    if (f == .inject_sh) {
        var y = b.y;
        var shy = b.shy;
        var sc = b.scale;
        var Hu: u32 = @intCast(c.hidden_size);
        var nn: u32 = @intCast(n);
        var pa = [_]?*anyopaque{ &y, &shy, &sc, &Hu, &nn };
        try d.gpu.launch(d.k.add_sig, grid(c.hidden_size * n), .{ 256, 1, 1 }, 0, &pa);
    }
    if (f != .none) try inject(d, b, c, n);
}

fn foldOn() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (libc.getenv("ZINC_PF_FOLD")) |e| !std.mem.eql(u8, std.mem.span(e), "0") else hal.vulkan();
    return S.v.?;
}

pub fn preFold(d: *Dev, b: *Bufs, c: anytype, h: *const Hyper, norm: Ptr, n: usize, with_inject: bool, fold_in: Fold) !void {
    const gpu = d.gpu;
    var H: u32 = @intCast(c.hidden_size);
    var hc: u32 = @intCast(c.hc_count);
    var nn: u32 = @intCast(n);
    var streams = b.streams;
    var nrm = norm;
    var normed = b.normed;
    var eps: f32 = c.rms_norm_eps;
    // each multiply's int8 x made by the kernel before it (Gpu.rowsQ), as the step does
    const nq = if (H % 64 == 0) try gpu.rowsQ(b.normed, H * hc, n) else null; // (each group in 64s)
    const fold: Fold = if (nq == null or !foldOn() or c.hidden_size > 4 * 64 * 32) blk: { // (k_add_rms_qn: 4 pieces a warp)
        try flushFold(d, b, c, n, fold_in);
        break :blk .none;
    } else fold_in;
    if (nq) |q| {
        var xq = q.xq;
        var xs = q.xs;
        if (fold != .none) {
            var y = b.y;
            var shy: Ptr = if (fold == .inject_sh) b.shy else 0;
            var sc = b.scale;
            var inj = b.inj;
            var p1 = [_]?*anyopaque{ &streams, &y, &shy, &sc, &inj, &nrm, &normed, &xq, &xs, &H, &eps, &hc };
            try gpu.launch(try gpu.func("k_add_rms_qn"), .{ hc * nn, 1, 1 }, .{ 1024, 1, 1 }, 0, &p1);
        } else {
            var p1 = [_]?*anyopaque{ &streams, &nrm, &normed, &xq, &xs, &H, &eps, &hc };
            try gpu.launch(d.k.rms_q, .{ hc * nn, 1, 1 }, .{ 1024, 1, 1 }, 0, &p1);
        }
    } else {
        var p1 = [_]?*anyopaque{ &streams, &nrm, &normed, &H, &eps, &hc };
        try gpu.launch(d.k.rms, .{ hc * nn, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
    }
    if (with_inject) try gpu.mmDevEach(&.{ h.down, h.inject.? }, n, b.normed, &.{ b.rank, b.inj }) else try gpu.mmDev(h.down, n, b.normed, b.rank);
    var rank = b.rank;
    var nr: u32 = @intCast(c.hc_lowrank * n);
    var inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc));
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
    const mq = if (with_inject and !hal.vulkan() and H % 64 == 0) try gpu.rowsQ(b.x, H, n) else null;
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

/// Feed `tokens` into st through the GPU-resident trunk (same result as prefill.run). The
/// chunk's streams come down anyway (for the last row): a sink reads them, no extra copy.
/// A Chunk kept on the device step between prompts (Dev.pf_chunk), for this model, of at
/// least `cap` tokens: its host arrays are allocated, and their pages faulted in, once.
pub const KeptChunk = struct {
    arena: std.heap.ArenaAllocator,
    ch: prefill.Chunk,
    cap: usize,
    m: *const Model,
};

fn keptChunk(d: *Dev, m: *const Model, n: usize) !*prefill.Chunk {
    if (d.pf_chunk) |k| {
        if (k.m == m and k.cap >= n) return &k.ch;
        k.arena.deinit();
        d.gpa.destroy(k);
        d.pf_chunk = null;
    }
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

/// Set by a caller whose chunks start from its own streams ([tokens][hc H], host), not the
/// token embeddings: the MTP head's prompt pass (mtp.feedBatch).
/// While a sink reads a chunk: the prompt's tokens after it (a feed nested in the sink,
/// MTP's, keeps its prefill buffers for them as this run does).
pub var sink_ahead: usize = 0;
/// As streams_in, in VRAM ([tokens][hc H] f32): copied on the device (MTP's fuseDev).
pub var streams_dev: ?Ptr = null;
pub var streams_in: ?[]const f32 = null;

pub fn run(m: *const Model, st: *State, d: *Dev, tokens: []const u32, per_in: usize, sink: ?prefill.Sink) !void {
    const rt = @import("route_trace.zig");
    const was = rt.prefill;
    rt.prefill = true;
    defer rt.prefill = was;
    const c = &m.cfg;
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const E = c.num_experts;
    const gpu = d.gpu;
    const t_setup = ttft.now();
    split_off = if (libc.getenv("ZINC_PF_SPLIT")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
    route_off = if (libc.getenv("ZINC_PF_ROUTE")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
    const prof0 = Prof.take(st, gpu);
    defer Prof.take(st, gpu).since(prof0);
    try gpu.segEnd();
    const graphs = gpu.graphs_on;
    gpu.graphs_on = false; // chunk sizes vary
    defer gpu.graphs_on = graphs;
    gpu.bf_tc = true; // a bf16 trunk's GEMMs on the tensor cores
    defer gpu.bf_tc = false;
    // decode's attention mirror is rebuilt from the host after every prefill (push marks it
    // stale): a long prompt takes its VRAM meanwhile (~300 MB at 11K tokens)
    if (tokens.len >= 1024) if (d.ad) |a| a.dropMirror();
    const b = &d.pf;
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
    // Plan first: mirrors and the expert cache give back what the chunk needs before it
    // allocates (the oom_hook shrinks once here, not on a mid-chunk refusal).
    {
        var need: u64 = 0;
        for (Bufs.allocSizes(c)) |sz| need += 4 * sz * @min(tokens.len, per);
        need += 2 * @min(tokens.len, per) * c.hidden_size * c.hc_count * 4;
        need += 4 * c.num_v_heads * (2 * 128 + 1) * @min(tokens.len, per);
        if (d.ad) |a| need += a.bytes();
        if (d.pfa) |x| need += PfAttn.slotBytes(c, x.slots, x.slots, x.cap, x.n_cap);
        if (d.pfs) |x| {
            var na: usize = 0;
            for (c.layer_kinds) |k| na += @intFromBool(k == .indexed_attention);
            need += PfSel.bytes(c, na, x.cap, x.n_cap);
        }
        const free = gpu.freeVram();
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
    // raised chunks' buffers go back to decode afterwards (int8 slots may point into them),
    // the GEMMs' F16 copy and the GDN scratch too (~50 KB a token: ~200 MB at 4096)
    // (kept while more of the prompt follows: the next slice would reallocate ~250 ms of them)
    defer if (per > per_in and b.cap > per_in and st.pf_ahead == 0) {
        gpu.dropSlots();
        b.free(d);
        gpu.dropBq();
        d.dropScratch();
    };
    const row = prefill.row;
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const idn = (c.idx_heads + 1) * c.idx_head_dim;

    const own = st.streams;
    defer st.streams = own;
    // the GDN state goes up once and comes back once (was 4 MB a layer a chunk); on an error
    // too, so a disconnect between chunks keeps a consistent state to resume from.
    // A GPU PLE step may hold the rings in VRAM: plePart below runs the CPU core on the host.
    try d.plePull(st);
    try d.push(st);
    pp.begin(gpu.stream);
    defer pp.report(tokens.len);
    d.gdn_on_dev = true;
    defer d.gdn_on_dev = false;
    errdefer d.pull(st) catch {};
    // attention first: it takes more off the CPU than the streamed experts
    const ahead = st.pf_ahead;
    const total = st.pos + tokens.len + ahead;
    // at long context decode's mirror (rebuilt after the prompt anyway) gives up its VRAM
    if (total > long_from) if (d.ad) |x| x.dropMirror();
    // (leaving the expert ring its least: fewer K/V slots, not CPU experts)
    const leave = if (xpf.Opts.fromEnv()) |o| (if (plan.stream and @min(tokens.len, per) >= o.min_tokens and !d.xpf_off) streamDriverBytes(c, @min(tokens.len, per), if (lent) |l| l.host.len else 0) else 0) else 0;
    // decode's expert cache (serve) gives back what attention's K/V, the selection's keys and the ring want
    if (hal.oom_hook) |h| if (tokens.len >= 1024) {
        var n_attn: usize = 0;
        for (c.layer_kinds) |k| n_attn += @intFromBool(k == .indexed_attention);
        const want = PfAttn.slotBytes(c, n_attn, n_attn, total, @min(tokens.len, per)) + PfSel.bytes(c, n_attn, total, @min(tokens.len, per)) + (300 << 20) + leave;
        const free = gpu.freeVram();
        if (want > free) _ = h(want - free);
    };
    // the selection first: index keys are 1/16 of K/V's bytes and take the most CPU time
    const pfs = if (st.kv_f32 or st.trace != null or tokens.len + ahead < PfAttn.min_tokens) null else PfSel.take(&d.pfs, st.allocator, gpu, c, st, total, @min(tokens.len, per)) catch null;
    defer if (ahead == 0 or pfs == null) dropSel(st);
    errdefer dropSel(st);
    const pfa = if (PfAttn.force_gather or st.kv_f32 or st.kv_codec != .bf16 or tokens.len + ahead < PfAttn.min_tokens) null else PfAttn.take(&d.pfa, st.allocator, gpu, c, st, st.layers, st.pos, total, @min(tokens.len, per), leave) catch null;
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
    const xr = residentRunner(m, st, d, @min(tokens.len, per));
    const all_res = if (xr) |r| for (m.layers, 0..) |*l, li| {
        if (l.moe.bp != null and !r.has(li)) break false;
    } else true else false;
    const xp = if (plan.stream and !all_res) streamer(m, st, d, @min(tokens.len, per)) else null;
    defer if (xp) |x| x.release(); // its VRAM back to decode
    var warm: @import("ple_warm.zig").Warm = undefined;
    const warming = warm.begin(m, st, tokens, per);
    defer if (warming) warm.stop();
    var xw: @import("pf_warm.zig").Warm = .{}; // CPU-path experts read ahead at route
    defer xw.stop();
    var done: usize = 0;
    ttft.add(.setup, t_setup);
    ttft.note(0, 0, (tokens.len + per - 1) / per, if (xp != null and tokens.len >= xp.?.min_tokens) "GPU trunk, streamed experts" else "GPU trunk, CPU experts");
    if (ttft.on()) std.debug.print("prefill: {d} tokens in chunks of {d} (asked {d}), VRAM free {d} MB, attention {s}, experts {s}, streamer {d} slots{s}, lm_head lent {d} MB ({d} ms down)\n", .{ tokens.len, per, per_in, gpu.freeVram() >> 20, if (pfa != null) "GPU" else "CPU", if (plan.stream) "streamed" else "on the CPU (planned)", if (xp) |x| x.R else 0, if (xp) |x| (if (x.carve) " in the lm_head's VRAM" else "") else "", if (lent) |l| l.host.len >> 20 else 0, lend_ns / 1_000_000 });
    while (done < tokens.len) {
        if (warming) warm.advance(done);
        const t_chunk = ttft.now();
        defer ttft.add(.chunks, t_chunk);
        const chunk = tokens[done..@min(tokens.len, done + per)];
        const n = chunk.len;
        const p0 = st.pos;
        if (streams_dev) |sd| try gpu.copy(b.streams, sd + done * H4 * 4, n * H4) else {
            if (streams_in) |si| @memcpy(ch.streams[0 .. n * H4], si[done * H4 ..][0 .. n * H4]) else embedChunk(st, m.embed, chunk, p0, ch.streams, H, c.hc_count);
            try gpu.put(b.streams, ch.streams[0 .. n * H4]);
        }
        if (st.taps) |tp| try tp.ensureDev(gpu, n, c.hc_count);
        pp.mark(.embed);
        // (a short tail whose copy would cost more than the CPU's experts: on the CPU)
        const on_gpu = if (xp) |x| n >= x.min_tokens and streamPays(x, c, n) and try x.begin(n) else false;
        if (ttft.on()) std.debug.print("  chunk at {d}: {d} tokens, experts on the GPU {d} of {d}\n", .{ done, n, if (on_gpu) xp.?.eg else 0, E });
        var pend: Fold = .none; // the last MoE's add_sig and inject, not yet done
        for (m.layers, st.layers, 0..) |*layer, *ls, li| {
            if (layer.ple) |*p| {
                try flushFold(d, b, c, n, pend);
                pend = .none;
                try plePart(c, st, d, b, p, &ls.ple.?, ch, chunk, li);
                pp.mark(.ple);
            }
            try preFold(d, b, c, &layer.attn_hc, d.attn_norm[li], n, true, pend);
            pend = .none;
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
                    pp.mark(.attn_mm);
                    const on_dev = pfa != null and pfa.?.has(li) and attn.batched(n);
                    if (!on_dev) try gpu.get(ch.qg[0 .. n * 2 * q_dim], b.pq); // (else they stay: qprep)
                    try gpu.get(ch.kk[0 .. n * kv_dim], b.pk);
                    try gpu.get(ch.vv[0 .. n * kv_dim], b.pv);
                    try gpu.get(ch.iq[0 .. n * idn], b.pi);
                    const t0 = @import("gpu.zig").Gpu.now();
                    const gsel = pfs != null and attn.batched(n);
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
                        var gb: GatherBy = .{ .s = pfs.?, .x = pfg, .out = b.o, .nv4 = st.kv_codec == .nvfp4 };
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
                },
            }
            try preFold(d, b, c, &layer.mlp_hc, d.mlp_norm[li], n, true, .inject);
            pp.mark(.hyper);
            const mo = &layer.moe;
            try gpu.mmDevEach(&.{ mo.router, mo.sh_gate, mo.sh_up, mo.sh_scale }, n, b.x, &.{ b.logits, b.sg, b.su, b.scale });
            var sg = b.sg;
            var su = b.su;
            var S: u32 = @intCast(c.shared_inter * n);
            var ps = [_]?*anyopaque{ &sg, &su, &S };
            try gpu.launch(d.k.silu_mul, grid(S), .{ 256, 1, 1 }, 0, &ps);
            try gpu.mmDev(mo.sh_down, n, b.sg, b.shy);
            pp.mark(.moe_mm);
            if (xr != null and xr.?.has(li) and n >= res_min) {
                try residentOnGpu(c, st, xr.?, ch, b, li, n);
            } else if (on_gpu and xp.?.has(li)) {
                try routedOnGpu(c, st, mo, xp.?, ch, b, li, n);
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
            pend = .inject_sh; // (into the next layer's pre)
            pp.mark(.hyper);
        }
        try flushFold(d, b, c, n, pend);
        pend = .none;
        if (st.taps) |tp| try tp.fetch(gpu, n);
        // (no sink: only the last row is read below)
        if (sink == null and st.taps == null) try gpu.get(ch.streams[(n - 1) * H4 .. n * H4], b.streams + (n - 1) * H4 * 4) else try gpu.get(ch.streams[0 .. n * H4], b.streams);
        pp.mark(.out);
        pp.fold();
        sink_ahead = ahead + (tokens.len - done - n);
        if (sink) |s| s.put(chunk, ch.streams[0 .. n * H4]);
        sink_ahead = 0;
        st.streams = row(ch.streams, n - 1, H4);
        hyper.pre(c, st, &m.mixer, st.x[0..H], null);
        @memcpy(own, st.streams);
        st.streams = own;
        st.pos = p0 + n;
        done += n;
        if (st.chunk_hook) |h| { // (other streams may step meanwhile: mm_bf16's sums for them)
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

/// The PLE n-gram table in VRAM for prefill's gathers (k_ple_gather): a q4g32 extract's
/// rows (ple_file), 16 shards a buffer, uploaded on first use and their file pages dropped,
/// so a long prompt neither reads the drive nor fills RAM with them. ZINC_PLE_GPU=0: off.
const PleDev = struct {
    p: *const anyopaque,
    bufs: [16]Ptr = @splat(0),
    bases: Ptr = 0, // [shards] u64
    hot: Ptr = 0,
    ids: Ptr = 0, // [cap][ncol] u32
    ids_cap: usize = 0,
    host_ids: []u32 = &.{},
    k: hal.Func = null,
    rows: Ptr = 0, // [rows_cap][embed] f32: devRowsHost's gathered rows
    rows_cap: usize = 0,
};
var ple_dev: ?PleDev = null;
var ple_dev_off = false;

/// The PLE table into VRAM now (zn serve's start), not in the first prompt's prefill
/// (~11 GB read: seconds). Nothing when it would not be used there.
pub fn preloadPle(m: *const Model, d: *Dev) void {
    const c = &m.cfg;
    for (m.layers) |*l| if (l.ple) |*p| {
        if (c.ple_embed_dim == (c.ngram_size - 1) * c.heads_per_ngram * p.row_dim) _ = pleDev(d.gpu, p);
        return;
    };
}

fn pleDev(gpu: anytype, p: *const @import("ple.zig").Ple) ?*PleDev {
    if (ple_dev) |*x| return if (x.p == @as(*const anyopaque, p)) x else null;
    if (ple_dev_off or !hal.vulkan()) return null;
    if (std.c.getenv("ZINC_PLE_GPU")) |v| if (std.mem.eql(u8, std.mem.span(v), "0")) {
        ple_dev_off = true;
        return null;
    };
    ple_dev_off = true; // (until it is made)
    const rowq = @import("../quant/rowq.zig");
    if (p.tables.len == 0 or p.tables.len > 16 * 16 or p.tables[0].codec != .q4g32) return null;
    const rb = p.tables[0].codec.rowBytes(p.row_dim);
    const shard = p.rows_per_shard * rb;
    const base = p.tables[0].data.ptr;
    for (p.tables, 0..) |t, i| if (t.data.ptr != base + i * shard or t.data.len != shard) return null;
    _ = rowq;
    var x: PleDev = .{ .p = p };
    const nb = (p.tables.len + 15) / 16;
    const per_buf = 16 * shard;
    const total = p.tables.len * shard;
    var addrs: [256]u64 = undefined;
    for (0..nb) |bi| {
        const len = @min(per_buf, total - bi * per_buf);
        x.bufs[bi] = B.alloc(len) catch return null;
        for (bi * 16..@min(p.tables.len, bi * 16 + 16)) |si| addrs[si] = x.bufs[bi] + (si - bi * 16) * shard;
    }
    // read from the file (not the mapping: its pages would stay in this process's RAM), in
    // page-aligned pieces from the rows' start (the 4 KiB header), each split over the buffers
    const path = p.file orelse return null;
    const dio = @import("../sys/dio.zig");
    const f = dio.File.open(path) catch return null;
    defer f.close();
    const piece = 64 << 20;
    const buf = std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.page), piece) catch return null;
    defer std.heap.page_allocator.free(buf);
    const hdr = @import("ple_file.zig").header_size;
    var g: usize = 0; // bytes of rows done
    while (g < total) {
        const want = @min(piece, std.mem.alignForward(usize, total - g, dio.page));
        const got = f.readPages(hdr + g, buf[0..want]) catch return null;
        const use = @min(got, total - g);
        if (use == 0) return null;
        var u: usize = 0;
        while (u < use) { // across a buffer boundary: two uploads
            const bi = (g + u) / per_buf;
            const in_b = (g + u) % per_buf;
            const n_ = @min(use - u, per_buf - in_b);
            B.upload(x.bufs[bi] + in_b, buf[u..][0..n_], gpu.stream) catch return null;
            u += n_;
        }
        B.syncStream(gpu.stream) catch return null;
        g += use;
    }
    x.bases = B.alloc(8 * p.tables.len) catch return null;
    B.upload(x.bases, std.mem.sliceAsBytes(addrs[0..p.tables.len]), gpu.stream) catch return null;
    const hot_len = p.tables[0].hot.len;
    x.hot = B.alloc(@max(16, hot_len)) catch return null;
    if (hot_len > 0) { // (after the rows in the file): page-aligned windows over them
        const hot_lo = hdr + total;
        const hot_hi = hot_lo + hot_len;
        var pos = std.mem.alignBackward(usize, hot_lo, dio.page);
        while (pos < hot_hi) {
            const want = @min(piece, std.mem.alignForward(usize, hot_hi - pos, dio.page));
            const got = f.readPages(pos, buf[0..want]) catch return null;
            if (got == 0) return null;
            const lo2 = @max(pos, hot_lo);
            const hi2 = @min(pos + got, hot_hi);
            if (hi2 > lo2) B.upload(x.hot + (lo2 - hot_lo), buf[lo2 - pos ..][0 .. hi2 - lo2], gpu.stream) catch return null;
            B.syncStream(gpu.stream) catch return null;
            pos += got;
        }
    }
    B.syncStream(gpu.stream) catch return null;
    x.k = gpu.func("k_ple_gather") catch return null;
    if (@import("builtin").os.tag == .windows) @import("../sys/win_mem.zig").trimWorkingSet();
    ple_dev = x;
    if (!(if (std.c.getenv("ZINC_PLE_HOST_ROWS")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false)) @import("ple.zig").dev_rows = devRowsHost;
    ple_dev_off = false;
    std.debug.print("zn: PLE n-gram rows in VRAM for prefill ({d:.2} GiB)\n", .{@as(f64, @floatFromInt(total + hot_len)) / (1 << 30)});
    return &ple_dev.?;
}

/// gatherChunk's rows into b.x on the device: the row ids on the CPU (the hashes), the rows
/// from the table in VRAM.
fn gatherDev(c: anytype, gpu: anytype, x: *PleDev, p: *const @import("ple.zig").Ple, ps: anytype, chunk: []const u32, out: Ptr) !void {
    try gatherIds(c, gpu, x, p, ps.hist, chunk, out);
    for (chunk) |tok| @import("ple.zig").push(ps.hist, tok);
}

/// The host PLE paths' rows (ple.dev_rows: decode steps, batched and tree rounds) from the
/// VRAM table: gathered there and brought down (emb [n][embed]), no disk reads. False when
/// the table is not in VRAM for p (the host reads them).
fn devRowsHost(c: *const @import("config.zig").Config, st: *const State, p: *const @import("ple.zig").Ple, before: []const u32, tokens: []const u32, emb: []f32) bool {
    const x = if (ple_dev) |*v| v else return false;
    if (x.p != @as(*const anyopaque, p) or tokens.len == 0) return false;
    const d = st.dev orelse st.trunk orelse return false;
    const gpu = d.gpu;
    const E = c.ple_embed_dim;
    if (emb.len < tokens.len * E) return false;
    if (x.rows_cap < tokens.len) {
        gpu.segEnd() catch return false;
        if (x.rows != 0) B.free(x.rows);
        x.rows = 0;
        x.rows_cap = 0;
        x.rows = B.alloc(4 * @max(tokens.len, 64) * E) catch return false;
        x.rows_cap = @max(tokens.len, 64);
    }
    gatherIds(c, gpu, x, p, before, tokens, x.rows) catch return false;
    gpu.get(emb[0 .. tokens.len * E], x.rows) catch return false;
    return true;
}

fn gatherIds(c: anytype, gpu: anytype, x: *PleDev, p: *const @import("ple.zig").Ple, before: []const u32, chunk: []const u32, out: Ptr) !void {
    const ple = @import("ple.zig");
    const n = chunk.len;
    const ncol = (c.ngram_size - 1) * c.heads_per_ngram;
    if (x.ids_cap < n * ncol) {
        try gpu.segEnd();
        if (x.ids != 0) B.free(x.ids);
        x.ids = 0;
        x.ids = try B.alloc(4 * n * ncol);
        if (x.host_ids.len > 0) std.heap.page_allocator.free(x.host_ids);
        x.host_ids = try std.heap.page_allocator.alloc(u32, n * ncol);
        x.ids_cap = n * ncol;
    }
    var h: [ple.max_hist]u32 = undefined;
    for (chunk, 0..) |tok, t| {
        const hist = ple.histAt(before, chunk, t, &h);
        var it = ple.RowIds.init(c, p, hist, tok);
        var col: usize = 0;
        while (it.next()) |r| : (col += 1) x.host_ids[t * ncol + col] = @intCast(r);
    }
    try gpu.put(x.ids, @ptrCast(x.host_ids[0 .. n * ncol]));
    var pb = x.bases;
    var ph = x.hot;
    var pi = x.ids;
    var po = out;
    var rps: u32 = @intCast(p.rows_per_shard);
    var rb: u32 = @intCast(p.tables[0].codec.rowBytes(p.row_dim));
    var cols: u32 = @intCast(p.row_dim);
    var nc: u32 = @intCast(ncol);
    var pp_ = [_]?*anyopaque{ &pb, &ph, &pi, &po, &rps, &rb, &cols, &nc };
    try gpu.launch(x.k, .{ nc, @intCast(n), 1 }, .{ 64, 1, 1 }, 0, &pp_);
}

/// prefill.plePart with its two projections on the device (the tensor cores for bf16): x
/// takes the embeddings, normed and y the keys and values (all free until pre).
pub fn plePart(c: anytype, st: *State, d: *Dev, b: *Bufs, p: anytype, ps: anytype, ch: *prefill.Chunk, chunk: []const u32, li: usize) !void {
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const E = c.ple_embed_dim;
    const n = chunk.len;
    if (E > H or d.gpu.find(p.key) == null or d.gpu.find(p.value) == null) {
        try d.gpu.get(ch.streams[0 .. n * H4], b.streams);
        prefill.plePart(c, st, p, ps, ch, chunk);
        return d.gpu.put(b.streams, ch.streams[0 .. n * H4]);
    }
    const t0 = @import("gpu.zig").Gpu.now();
    defer st.prof.ple += @import("gpu.zig").Gpu.now() - t0;
    if (st.trace == null and st.weight_probe == null and E == (c.ngram_size - 1) * c.heads_per_ngram * p.row_dim) if (pleDev(d.gpu, p)) |x| {
        try gatherDev(c, d.gpu, x, p, ps, chunk, b.x);
    } else {
        @import("ple.zig").gatherChunk(c, st, p, ps, chunk, ch.emb[0 .. n * E]);
        try d.gpu.put(b.x, ch.emb[0 .. n * E]);
    } else {
        @import("ple.zig").gatherChunk(c, st, p, ps, chunk, ch.emb[0 .. n * E]);
        try d.gpu.put(b.x, ch.emb[0 .. n * E]);
    }
    try d.gpu.mmDevEach(&.{ p.key, p.value }, n, b.x, &.{ b.normed, b.y });
    // the core in VRAM too (the streams stay; no sync): cin in b.gate (free until pre)
    if (pleCoreGpu() and st.trace == null and st.weight_probe == null) if (try d.pleClaim(c, st, p, ps, li)) |pd| {
        try pleCoreDev(c, d, b, p, ps, pd, n);
        return;
    };
    try d.gpu.get(ch.streams[0 .. n * H4], b.streams);
    try d.gpu.get(ch.pkey[0 .. n * H4], b.normed);
    try d.gpu.get(ch.pval[0 .. n * H], b.y);
    @import("ple.zig").coreChunk(c, p, ps, st.pool, ch.streams[0 .. n * H4], ch.pkey[0 .. n * H4], ch.pval[0 .. n * H], n, ch.gate[0 .. n * H4]);
    try d.gpu.put(b.streams, ch.streams[0 .. n * H4]);
}

/// ZINC_PLE_CORE_GPU=0: prefill's PLE core on the host (the streams down and back a layer).
fn pleCoreGpu() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (libc.getenv("ZINC_PLE_CORE_GPU")) |e| !std.mem.eql(u8, std.mem.span(e), "0") else !hal.metal and !hal.hip;
    return S.v.?;
}

/// ple.zig coreChunk on the device: k_ple_norm_n, the conv (k_ple_conv_n) reading the
/// resident ring, then k_ple_ring_n keeping the chunk's last inputs in it.
fn pleCoreDev(c: anytype, d: *Dev, b: *Bufs, p: anytype, ps: anytype, pd: @import("devstep.zig").PleDev, n: usize) !void {
    const gpu = d.gpu;
    const H4 = c.hidden_size * c.hc_count;
    var streams = b.streams;
    var key = b.normed;
    var value = b.y;
    var key1p = pd.key1p;
    var query1p = pd.query1p;
    var conv1p = pd.conv1p;
    var cin = b.gate;
    var convw = pd.convw;
    var ring = pd.ring;
    var H: u32 = @intCast(c.hidden_size);
    var hc: u32 = @intCast(c.hc_count);
    var eps: f32 = c.rms_norm_eps;
    var p1 = [_]?*anyopaque{ &streams, &key, &value, &key1p, &query1p, &conv1p, &cin, &H, &hc, &eps };
    try gpu.launch(try gpu.func("k_ple_norm_n"), .{ hc, @intCast(n), 1 }, .{ 256, 1, 1 }, 0, &p1);
    var pos: u32 = @intCast(ps.next);
    var frames: u32 = @intCast(pd.frames);
    var h4: u32 = @intCast(H4);
    var K: u32 = @intCast(p.kernel);
    var dil: u32 = @intCast(p.dilation);
    const gx: u32 = @intCast((H4 + 255) / 256);
    var p2 = [_]?*anyopaque{ &streams, &key, &cin, &convw, &ring, &pos, &frames, &h4, &K, &dil };
    try gpu.launch(try gpu.func("k_ple_conv_n"), .{ gx, @intCast(n), 1 }, .{ 256, 1, 1 }, 0, &p2);
    var nn: u32 = @intCast(n);
    var mm: u32 = @intCast(@min(n, pd.frames));
    var p3 = [_]?*anyopaque{ &cin, &ring, &pos, &frames, &h4, &nn, &mm };
    try gpu.launch(try gpu.func("k_ple_ring_n"), .{ gx, mm, 1 }, .{ 256, 1, 1 }, 0, &p3);
    ps.next = (ps.next + n) % pd.frames;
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

/// attn.chunkBy's picker at long context: the GPU's groups (pf_sel), then attention over
/// gathered K/V (pf_attn's gather mode) when their union fits.
const GatherBy = struct {
    s: *PfSel,
    x: ?*PfAttn,
    out: Ptr,
    nv4: bool,
    pub fn chunkSel(g: *GatherBy, li: usize, groups: anytype, p0: usize, n: usize, iq: []const f32, sel: []u32) !void {
        return g.s.chunkSel(li, groups, p0, n, iq, sel);
    }
    pub fn attend(g: *GatherBy, li: usize, as: *const attn.AttnState, p0: usize, n: usize, q: []const f32, sel: []const u32) !bool {
        _ = li;
        const x = g.x orelse return false;
        return x.gatherAttend(as, g.nv4, p0, n, q, sel, g.out);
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

fn routedOnGpu(c: anytype, st: *State, mo: *const moe.Moe, x: *xpf.XPf, ch: *prefill.Chunk, b: *Bufs, li: usize, n: usize) !void {
    const H = c.hidden_size;
    const E = c.num_experts;
    const gpu = x.gpu;
    const share = x.eg < E;
    if (share) try gpu.get(ch.xs[0 .. n * H], b.x);
    try routeChunk(c, st, gpu, ch, b, li, n);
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

/// b.y = layer li's routed experts for the chunk, read from decode's resident VRAM copies.
fn residentOnGpu(c: anytype, st: *State, r: *xres.XRes, ch: *prefill.Chunk, b: *Bufs, li: usize, n: usize) !void {
    try routeChunk(c, st, r.gpu, ch, b, li, n);
    const tm = @import("gpu.zig").Gpu.now();
    defer st.prof.moe += @import("gpu.zig").Gpu.now() - tm;
    try r.run(li, &ch.mb, n, b.x, b.y);
    pp.mark(.xsum);
}

/// The chunk's routing into ch.mb (sel, wts, grouped by expert): on the GPU (k_route_n)
/// where it can, else from the logits on the CPU.
fn routeChunk(c: anytype, st: *State, gpu: anytype, ch: *prefill.Chunk, b: *Bufs, li: usize, n: usize) !void {
    const H = c.hidden_size;
    const E = c.num_experts;
    const k = c.top_k;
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
    if (!stream) return xc.layerMs(k, s, u[0..E], n, 0, 0);
    const pe = @max(1, @min(E, if (xpf.Opts.fromEnv()) |o| o.piece else 32));
    const eg = xc.pick(k, s, u[0..E], id[0..E], n, pe, .id);
    return xc.layerMs(k, s, u[0..E], n, eg, xc.runsOf(id[0..E], eg, pe));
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
fn chunkPlan(m: *const Model, st: *const State, d: *Dev, n_tok: usize, per: usize, head: usize) Plan {
    const lend_env: ?bool = if (std.c.getenv("ZINC_PF_LEND")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else null;
    const can_lend = head > 0 and (lend_env orelse true) and n_tok >= lend_min;
    const pinned: ?usize = if (std.c.getenv("ZINC_PREFILL_CHUNK")) |v| @max(1, std.fmt.parseInt(usize, std.mem.span(v), 10) catch per) else pin;
    const hooks = st.calib != null or st.collect != null or st.weight_probe != null or st.bf16_experts;
    const opts = xpf.Opts.fromEnv();
    const can_stream = !d.xpf_off and !hooks and opts != null;
    if (pinned) |pc| return .{ .per = pc, .lend = can_stream and can_lend and (lend_env orelse (n_tok > pc)) };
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
    const free = d.gpu.freeVram() + d.pf.cap * buf + held + held_sel + cache;
    const layers = m.layers.len;
    // (none fits: the caller's chunk, the streamer and attention asking for themselves)
    var best: Plan = .{ .per = per, .stream = can_stream };
    var best_ms = std.math.inf(f64);
    const cands = [_]usize{ 4096, 3072, 2048, 1536, 1024, 768 };
    for ([_]bool{ true, false }) |stream| {
        if (stream and !can_stream) continue;
        for ([_]bool{ false, true }) |lend| {
            if (lend and !(stream and can_lend)) continue;
            const lent: usize = if (lend) head else 0;
            for (0..cands.len + 1) |i| {
                const cand = if (i < cands.len) cands[i] else per; // (the caller's last)
                if (i < cands.len and cand <= per) continue;
                // attention at its least (a slot of K/V: layers take turns sending theirs up)
                const kv = PfAttn.slotBytes(c, 1, n_attn, st.pos + n_tok + st.pf_ahead, cand);
                const sel = PfSel.bytes(c, n_attn, st.pos + n_tok + st.pf_ahead, cand);
                const xp = if (stream and cand >= opts.?.min_tokens) streamDriverBytes(c, cand, lent) else 0;
                // (attention leaves 300 MB free; 50 MB of slack)
                if (cand * tok + xp + kv + sel + (350 << 20) > free) continue;
                const n = @min(cand, n_tok);
                var ms = promptMs(d.xpf, c, n_tok, n, layers, stream);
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
    const H = c.hidden_size;
    const I = c.moe_inter;
    const ring = c.num_experts * expertBytes(c);
    const act = n * (H + H / 16 + c.top_k * (9 * I + I / 16 + 4 * H + 16));
    if (ring + act + 8 * 256 <= lent) return 0;
    if (ring <= lent) return act + (300 << 20);
    return ring + act + (300 << 20);
}

/// Chunks below this many tokens keep resident layers' experts on the CPU.
const res_min = 16;

/// Prefill's experts read from decode's resident VRAM layers (xpf_res.zig), or null.
fn residentRunner(m: *const Model, st: *State, d: *Dev, cap: usize) ?*xres.XRes {
    if (st.calib != null or st.collect != null or st.weight_probe != null or st.bf16_experts) return null;
    if (cap < res_min) return null;
    const xcc = d.xc orelse return null;
    if (d.pf_xres) |r| { // (kept between prompts: its buffers made once)
        if (r.xc == xcc and r.cap >= cap) return r;
        r.deinit();
        d.pf_xres = null;
    }
    const c = &m.cfg;
    var layers: [256]?@import("bpx.zig").Layer = undefined;
    if (m.layers.len > layers.len) return null;
    for (m.layers, layers[0..m.layers.len]) |*l, *o2| o2.* = if (l.moe.bp) |bp| bp else null;
    const r = xres.XRes.init(d.gpa, d.gpu, xcc, layers[0..m.layers.len], c.num_experts, c.hidden_size, c.moe_inter, c.top_k, cap) catch |e| {
        std.debug.print("prefill: resident experts unavailable ({s})\n", .{@errorName(e)});
        return null;
    };
    if (r != null and ttft.on()) std.debug.print("prefill experts read from resident VRAM\n", .{});
    d.pf_xres = r;
    return r;
}

/// The expert streamer for chunks of up to `cap` tokens (made on first use), or null: the
/// routed experts stay on the CPU (hooks that need them there, no bitplane experts, too
/// small a chunk, ZINC_XPF=0, or a refused budget).
fn streamer(m: *const Model, st: *State, d: *Dev, cap: usize) ?*xpf.XPf {
    if (st.calib != null or st.collect != null or st.weight_probe != null or st.bf16_experts or d.xpf_off) return null;
    const o = xpf.Opts.fromEnv() orelse return null;
    if (cap < o.min_tokens) return null;
    if (d.xpf) |x| {
        // (experts attached again since: its spans are stale)
        const same = for (m.layers, 0..) |*l, li| {
            if (x.has(li)) break if (l.moe.bp) |bp| x.spans[0][0].ptr == bp.gu[0].data else false;
        } else false;
        const rewarm = x.unpinned_warm and !@import("warm.zig").pinUnsafe(); // can pin now
        if (x.cap >= cap and same and !rewarm) return x;
        x.deinit();
        d.xpf = null;
    }
    const c = &m.cfg;
    var layers: [256]?@import("bpx.zig").Layer = undefined;
    if (m.layers.len > layers.len) return null;
    for (m.layers, layers[0..m.layers.len]) |*l, *o2| o2.* = if (l.moe.bp) |bp| bp else null;
    const io: ?std.Io = if (st.pool) |p| p.io else null;
    d.xpf = xpf.XPf.init(d.gpa, d.gpu, io, layers[0..m.layers.len], c.num_experts, c.hidden_size, c.moe_inter, c.top_k, cap, o) catch |e| blk: {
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
    if (!@import("builtin").is_test) std.debug.print("prefill experts on the GPU: {d} of {d} a layer, {d} slots of {d} ({d} MB), {s}\n", .{ x.eg, c.num_experts, x.R, x.pe, x.R * x.slot_bytes >> 20, if (x.reg != null) "pinned in place" else "through a pinned ring" });
    return x;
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
    // the bf16 lm_head (1017 MB) holds a layer's ring and its buffers at 2048; int8's the ring
    try testing.expectEqual(@as(u64, 0), streamDriverBytes(c, 2048, 1017 << 20));
    const ring = 256 * expertBytes(c);
    try testing.expectEqual(streamDriverBytes(c, 2048, 0) - ring, streamDriverBytes(c, 2048, 500 << 20));
}
