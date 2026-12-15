const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const Config = @import("config.zig").Config;
const mat = @import("mat.zig");
const Mat = mat.Mat;
const QMat = @import("qmat.zig").QMat;
const matmat = @import("matmat.zig");
const Gpu = @import("gpu.zig").Gpu;
const bpx = @import("bpx.zig");
const matvec = mat.matvec;
const State = @import("state.zig").State;
const Pool = @import("pool.zig").Pool;
const route_trace = @import("route_trace.zig");
const predict_trace = @import("predict_trace.zig");
const math = @import("math.zig");
const sigmoid = math.sigmoid;
const silu = math.silu;
const axpy = math.axpy;
const selectTopK = math.selectTopK;

pub const Moe = struct {
    router: Mat, // [E, H]
    gate_up: Mat, // [E * 2I, H]   expert e owns rows [e*2I, (e+1)*2I): first I gate, last I up
    down: Mat, // [E * H, I]
    sh_gate: Mat, // [S, H]
    sh_up: Mat, // [S, H]
    sh_down: Mat, // [H, S]
    sh_scale: Mat, // [1, H]
    q_gate_up: ?QMat = null, // quantized copies of gate_up and down, from an experts file
    q_down: ?QMat = null,
    bp: ?bpx.Layer = null, // bitplane copies for the AVX-512 kernels, from a bitplane experts file
};

const max_k = 64;

/// Layers whose routed experts run BF16 despite a quantized file (`zn kld
/// --bf16-layer`, paired attribution; empty off). Checked in step and batch.
pub var bf16_layers: []const usize = &.{};

fn layerIsBf16(li: usize) bool {
    for (bf16_layers) |l| if (l == li) return true;
    return false;
}

/// ZINC_BF16_DOWN=1: with a qmat experts file, down stays BF16 (measures down's share of the KL).
pub fn bf16Down() bool {
    if (bf16_down == null) bf16_down = libc.getenv("ZINC_BF16_DOWN") != null;
    return bf16_down.?;
}
pub var bf16_down: ?bool = null;

/// Top-k experts for one token's router logits, and their mixing weights.
/// exp in f64, rounded once: the GPU's k_route gets the same weights bit for bit.
fn exp(x: f32) f32 {
    return @floatCast(@exp(@as(f64, x)));
}

pub fn route(c: *const Config, logits: []const f32, sel: []u32, wts: []f32) void {
    selectTopK(logits, sel);
    weightsOf(c, logits, sel, wts);
}

/// route's weights for a chosen set (sel ascending): exp(l - max) over the chosen sum
/// (norm_topk_prob) or over every logit's, in order, as route always did.
pub fn weightsOf(c: *const Config, logits: []const f32, sel: []const u32, wts: []f32) void {
    var max_l: f32 = -std.math.inf(f32);
    for (logits) |l| max_l = @max(max_l, l);
    var denom: f32 = 0.0;
    for (sel, wts) |e, *wt| wt.* = exp(logits[e] - max_l);
    if (c.norm_topk_prob) {
        for (wts) |wt| denom += wt;
    } else {
        for (logits) |l| denom += exp(l - max_l);
    }
    for (wts) |*wt| wt.* /= denom;
}

/// ZINC_ROUTE_BIAS=<eps> (0: off, the default): prefer an expert already in VRAM when the
/// router nearly ties. eps is a relative bound on the router scores (probabilities): a
/// resident expert outside the top-k swaps in for the weakest non-resident one inside it
/// while p_resident >= (1 - eps) * p_weak inside, i.e. l_res - l_weak >= log(1 - eps) on
/// the logits. Repeated (strongest resident against weakest non-resident, ties as
/// selectTopK's) until neither side qualifies; sel stays ascending and the weights are
/// renormalized as route's. Off until measured on the real model (zn kld --route-bias).
/// route_bias_override is the test/kld seam over the env.
pub var route_bias_override: ?f32 = null;
var route_bias_env: ?f32 = null;

pub fn clampRouteBias(e: f32) f32 {
    if (!std.math.isFinite(e) or e < 0) return 0;
    return @min(e, 0.99);
}

pub fn routeBiasEps() f32 {
    if (route_bias_override) |e| return clampRouteBias(e);
    if (route_bias_env == null) {
        route_bias_env = if (std.c.getenv("ZINC_ROUTE_BIAS")) |v| clampRouteBias(std.fmt.parseFloat(f32, std.mem.span(v)) catch 0) else 0;
    }
    return route_bias_env.?;
}

/// The near-tie swaps of routeBiased on an ascending sel (logits form): at most k swaps,
/// each replacing the weakest non-resident inside with the strongest resident outside
/// while their logits differ by at least log(1 - eps) (lower expert id wins a resident
/// tie, higher loses a weakness tie -- ad_bias in matvec.cu does the same). The number
/// of swaps. eps <= 0 changes nothing.
pub fn biasSwap(logits: []const f32, sel: []u32, resident: []const bool, eps: f32) usize {
    if (eps <= 0 or sel.len == 0) return 0;
    const thr = std.math.log1p(-eps); // < 0: l_res - l_weak >= thr keeps p_res >= (1-eps) p_weak
    var swaps: usize = 0;
    while (swaps < sel.len) : (swaps += 1) {
        var weak: ?usize = null;
        for (sel) |e| {
            if (resident[e]) continue;
            if (weak == null or logits[e] <= logits[weak.?]) weak = e;
        }
        const w = weak orelse break;
        var best: ?usize = null;
        for (0..logits.len) |e| {
            if (!resident[e] or std.mem.indexOfScalar(u32, sel, @intCast(e)) != null) continue;
            if (best == null or logits[e] > logits[best.?]) best = e;
        }
        const b = best orelse break;
        if (logits[b] - logits[w] < thr) break;
        for (sel) |*e| if (e.* == w) {
            e.* = @intCast(b);
        };
        std.mem.sort(u32, sel, {}, std.sort.asc(u32));
    }
    return swaps;
}

/// route, then the near-tie resident swaps (resident[e] of this layer), weights redone
/// for the swapped set; eps <= 0 is route bit for bit. Returns the swaps.
pub fn routeBiased(c: *const Config, logits: []const f32, sel: []u32, wts: []f32, resident: []const bool, eps: f32) usize {
    route(c, logits, sel, wts);
    const n = biasSwap(logits, sel, resident, eps);
    if (n > 0) weightsOf(c, logits, sel, wts);
    return n;
}

pub fn step(c: *const Config, st: *State, m: *const Moe, li: usize, x: []const f32, out: []f32) void {
    const start = st.decodeNow();
    const H = c.hidden_size;
    const E = c.num_experts;

    const logits = st.moe_logits[0..E];
    const S = c.shared_inter;
    var scale: [1]f32 = undefined;
    // the router and the shared expert's input projections read the same x: one GPU trip
    st.matvecs(&.{ m.router, m.sh_gate, m.sh_up, m.sh_scale }, x, &.{ logits, st.moe_sg[0..S], st.moe_su[0..S], &scale });
    st.timeDecode(.shared_router, start);
    if (st.ptrace) predict_trace.noteDraftX(x);
    routed(c, st, m, li, x, logits, out);
    const shared_start = st.decodeNow();
    sharedOut(c, st, m, scale[0], st.moe_y[0..H], out);
    st.timeDecode(.shared_router, shared_start);
}

/// out = the routed experts' weighted sum for x, given the router's logits for x.
pub fn routed(c: *const Config, st: *State, m: *const Moe, li: usize, x: []const f32, logits: []const f32, out: []f32) void {
    const router_start = st.decodeNow();
    const n = routeSel(c, st, li, logits);
    st.timeDecode(.shared_router, router_start);
    const routed_start = st.decodeNow();
    defer st.timeDecode(.routed, routed_start);
    runExpertsLi(c, st, m, li, x, st.moe_sel[0..n], st.moe_w[0..n], out);
}

/// Route one token: st.moe_sel/moe_w[0..returned] get the experts and their weights (after
/// tracing, the histogram and dynamic top-k).
pub fn routeSel(c: *const Config, st: *State, li: usize, logits: []const f32) usize {
    const top_k = c.top_k;
    var sel = st.moe_sel[0..top_k];
    var wts = st.moe_w[0..top_k];
    route(c, logits, sel, wts);
    // ZINC_ROUTE_BIAS: devstep hands this layer's VRAM-resident set over (st.route_resident
    // with st.bias_li == li) before routing; every other caller leaves it unset, no swaps.
    if (routeBiasEps() > 0 and st.bias_li == li) {
        const n = biasSwap(logits, sel, st.route_resident, routeBiasEps());
        if (n > 0) {
            weightsOf(c, logits, sel, wts);
            st.bias_swaps += n;
        }
    }
    st.bias_li = null;
    if (st.routes) |g| g.put(li, 1, sel, top_k);

    if (st.trace) |tr| {
        if (tr.router) |r| {
            for (sel, 0..) |e, i| r[li * top_k + i] = e;
        }
    }
    if (st.route_hist) |h| for (sel) |e| {
        h[li * c.num_experts + e] += 1;
    };
    // dynamic top-k: drop experts whose weight is below the threshold (fewer bytes read)
    if (st.min_expert_w > 0) {
        const kept = prune(sel, wts, st.min_expert_w);
        st.experts_skipped += top_k - kept;
        sel = sel[0..kept];
        wts = wts[0..kept];
    }
    if (route_trace.on()) route_trace.add(c.layer_kinds.len, c.num_experts, top_k, li, 1, top_k, sel.len, sel, wts);
    if (st.ptrace) predict_trace.layer(li, st.x[0..c.hidden_size], sel, wts);
    return sel.len;
}

/// Drop experts weighted below thr (the heaviest stays), renormalize; how many are kept.
/// sel is in expert order, so the heaviest is found, not taken as the first.
fn prune(sel: []u32, wts: []f32, thr: f32) usize {
    const top = std.mem.indexOfMax(f32, wts);
    var kept: usize = 0;
    var sum: f32 = 0;
    for (sel, wts, 0..) |e, w, i| {
        if (w < thr and i != top) continue;
        sel[kept] = e;
        wts[kept] = w;
        sum += w;
        kept += 1;
    }
    for (wts[0..kept]) |*w| w.* /= sum;
    return kept;
}

test "prune keeps the heaviest expert, not the first in expert order" {
    var sel = [_]u32{ 3, 10, 20 };
    var wts = [_]f32{ 0.05, 0.9, 0.05 };
    try std.testing.expectEqual(@as(usize, 1), prune(&sel, &wts, 0.1));
    try std.testing.expectEqual(@as(u32, 10), sel[0]);
    try std.testing.expectEqual(@as(f32, 1), wts[0]);
    var sel2 = [_]u32{ 1, 2 };
    var wts2 = [_]f32{ 0.4, 0.6 }; // none passes: the heavier stays
    try std.testing.expectEqual(@as(usize, 1), prune(&sel2, &wts2, 0.9));
    try std.testing.expectEqual(@as(u32, 2), sel2[0]);
}

test "route bias eps=0 is route bit for bit, and eps>0 only swaps within the bound" {
    var cfg: Config = undefined;
    cfg.top_k = 3;
    cfg.norm_topk_prob = true;
    const logits = [_]f32{ 5, 4, 3.9, 3.8, 0, 0 };
    const resident = [_]bool{ false, false, false, true, true, false };
    var sel0: [3]u32 = undefined;
    var w0: [3]f32 = undefined;
    route(&cfg, &logits, &sel0, &w0);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, &sel0);
    var sel: [3]u32 = undefined;
    var w: [3]f32 = undefined;
    try std.testing.expectEqual(@as(usize, 0), routeBiased(&cfg, &logits, &sel, &w, &resident, 0));
    try std.testing.expectEqualSlices(u32, &sel0, &sel);
    try std.testing.expectEqualSlices(u8, @ptrCast(&w0), @ptrCast(&w));
    // eps=0.1: only expert 3 (logit 3.8) is within 10% of the weakest chosen non-resident
    // (expert 2, 3.9): exp(-0.1)=0.905 < 0.9? no: 0.905 > 0.9, it swaps; expert 4 (0) never does
    try std.testing.expectEqual(@as(usize, 1), routeBiased(&cfg, &logits, &sel, &w, &resident, 0.1));
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 3 }, &sel);
    var sum: f32 = 0;
    for (w) |x| sum += x;
    try std.testing.expect(@abs(sum - 1.0) < 1e-6);
    for (sel, w) |e, x| try std.testing.expectEqual(exp(logits[e] - 5) / (exp(0) + exp(-1) + exp(-1.2)), x);
    // too small an eps, or nobody resident outside: no swap
    try std.testing.expectEqual(@as(usize, 0), routeBiased(&cfg, &logits, &sel, &w, &resident, 0.05));
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, &sel);
    const none = [_]bool{ false, false, false, false, false, false };
    try std.testing.expectEqual(@as(usize, 0), routeBiased(&cfg, &logits, &sel, &w, &none, 0.5));
    // two swaps at once, and the norm-off weights stay route's (over every logit)
    cfg.norm_topk_prob = false;
    const res2 = [_]bool{ false, true, true, false, false, true };
    const l2 = [_]f32{ 5, 4.95, 4.9, 4.8, 4.7, 4.85 };
    try std.testing.expectEqual(@as(usize, 1), routeBiased(&cfg, &l2, &sel, &w, &res2, 0.2));
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 5 }, &sel);
    var all: f32 = 0;
    for (l2) |l| all += exp(l - 5);
    for (sel, w) |e, x| try std.testing.expectEqual(exp(l2[e] - 5) / all, x);
    // malformed eps clamps to off (see routeBiasEps)
    try std.testing.expectEqual(@as(f32, 0), clampRouteBias(-1));
    try std.testing.expectEqual(@as(f32, 0), clampRouteBias(std.math.nan(f32)));
    try std.testing.expectEqual(@as(f32, 0.99), clampRouteBias(2));
}

/// out = sum of wts[i] * expert sel[i](x).
pub fn runExperts(c: *const Config, st: *State, m: *const Moe, x: []const f32, sel: []const u32, wts: []const f32, out: []f32) void {
    runExpertsLi(c, st, m, std.math.maxInt(usize), x, sel, wts, out);
}

fn runExpertsLi(c: *const Config, st: *State, m: *const Moe, li: usize, x: []const f32, sel: []const u32, wts: []const f32, out: []f32) void {
    const H = c.hidden_size;
    const I = c.moe_inter;

    const q = !st.bf16_experts and !layerIsBf16(li) and m.q_gate_up != null;
    // only the bf16 experts stream from disk; quantized ones are meant to stay in RAM, and the
    // 16 madvise calls a layer cost real time
    if (st.prefetch and !q and (m.bp == null or st.bf16_experts)) for (sel) |e| {
        m.gate_up.rowsView(e * 2 * I, 2 * I).willNeed();
        m.down.rowsView(e * H, H).willNeed();
    };

    @memset(out, 0.0);
    const gu = st.moe_gu[0 .. 2 * I];
    const y = st.moe_y[0..H];
    const t0 = Gpu.now();
    defer st.expert_ns += Gpu.now() - t0;
    if (m.bp != null and !st.bf16_experts and !layerIsBf16(li)) {
        bpStep(c, st, m.bp.?, sel, x);
        for (wts, 0..) |wt, i| axpy(wt, st.moe_y[i * H ..][0..H], out);
    } else if (st.pool) |pool| {
        // every expert's gate_up in one dispatch, then every down in another
        const W = matmat.W;
        var ws: [max_k]W = undefined;
        var xs: [max_k][]const f32 = undefined;
        var ys: [max_k][]f32 = undefined;
        for (sel, 0..) |e, i| {
            ws[i] = if (q) .{ .q = m.q_gate_up.?.rowsView(e * 2 * I, 2 * I) } else .{ .m = m.gate_up.rowsView(e * 2 * I, 2 * I) };
            xs[i] = x;
            ys[i] = st.moe_gu[i * 2 * I ..][0 .. 2 * I];
        }
        matmat.several(pool, ws[0..sel.len], xs[0..sel.len], ys[0..sel.len]);
        for (sel, 0..) |e, i| {
            const g = ys[i];
            for (g[0..I], g[I..]) |*a, u| a.* = silu(a.*) * u;
            ws[i] = if (q and !bf16Down()) .{ .q = m.q_down.?.rowsView(e * H, H) } else .{ .m = m.down.rowsView(e * H, H) };
            xs[i] = g[0..I];
            ys[i] = st.moe_y[i * H ..][0..H];
        }
        matmat.several(pool, ws[0..sel.len], xs[0..sel.len], ys[0..sel.len]);
        for (wts, 0..) |wt, i| axpy(wt, ys[i], out);
    } else for (sel, wts) |e, wt| {
        if (q) st.qmatvec(m.q_gate_up.?.rowsView(e * 2 * I, 2 * I), x, gu) else st.matvec(m.gate_up.rowsView(e * 2 * I, 2 * I), x, gu);
        for (gu[0..I], gu[I..]) |*g, u| g.* = silu(g.*) * u;
        if (q and !bf16Down()) st.qmatvec(m.q_down.?.rowsView(e * H, H), gu[0..I], y) else st.matvec(m.down.rowsView(e * H, H), gu[0..I], y);
        axpy(wt, y, out);
    }
}

/// The bitplane experts sel on x, each one's output unweighted: [sel.len][H] (moe_y).
pub fn expertRows(c: *const Config, st: *State, m: *const Moe, x: []const f32, sel: []const u32) []const f32 {
    const t0 = Gpu.now();
    defer st.expert_ns += Gpu.now() - t0;
    if (sel.len > 0) bpStep(c, st, m.bp.?, sel, x);
    return st.moe_y[0 .. sel.len * c.hidden_size];
}

/// out += the shared expert's output, its gate/up already in moe_sg/moe_su.
fn sharedOut(c: *const Config, st: *State, m: *const Moe, scale: f32, y: []f32, out: []f32) void {
    const S = c.shared_inter;
    const sg = st.moe_sg[0..S];
    for (sg, st.moe_su[0..S]) |*g, u| g.* = silu(g.*) * u;
    st.matvec(m.sh_down, sg, y);
    axpy(sigmoid(scale), y, out);
}

/// Scratch for `batch`, sized for chunks of up to `n` tokens.
pub const Batch = struct {
    sel: []u32, // [n * k]
    wts: []f32, // [n * k]
    order: []u32, // [n * k] token slots grouped by expert
    start: []u32, // [E + 1]
    xs: []f32, // [n][H] gathered inputs of one expert
    gu: []f32, // [n][2I]
    act: []f32, // [n][I]
    ys: []f32, // [n][H]
    logits: []f32, // [n][E]
    sg: []f32, // [n][S]
    su: []f32, // [n][S]
    scale: []f32, // [n]
    aqx: []align(64) i8, // [n][H] int8 inputs for the bitplane kernels
    sumx: []i32, // [n][gH] (bpBatch), per 64 values
    scx: []f32, // [n][gH]
    slot_y: []f32, // [n*k][H] one output per (token, expert) slot
    // bpSplit, up to split_max tokens: each slot's gate_up output, its down input as int8,
    // sums and scales per 64 ([s][2I], [s][I], [s][I/64]; s = slots)
    sgu: []f32,
    saq: []align(64) i8,
    ssum: []i32,
    ssc: []f32,
    /// xtier: true only when the caller is a real prefill chunk (prefill.run,
    /// prefill_dev.run, coldread_bench). Decode batches (spec rounds, defer_rows,
    /// batch.zig multi-stream) leave it false, keeping origin/main's decode
    /// behaviour: their uses join counts (the decay clock), not pfcounts.
    prefill: bool = false,

    pub fn init(a: std.mem.Allocator, c: *const Config, n: usize) !Batch {
        const k = c.top_k;
        const s = @min(n, split_max) * k;
        return .{
            .sgu = try a.alloc(f32, s * 2 * c.moe_inter),
            .saq = try a.alignedAlloc(i8, .fromByteUnits(64), s * c.moe_inter),
            .ssum = try a.alloc(i32, s * bpx.actGroups(c.moe_inter)),
            .ssc = try a.alloc(f32, s * bpx.actGroups(c.moe_inter)),
            .aqx = try a.alignedAlloc(i8, .fromByteUnits(64), n * c.hidden_size), // kernels read 8-byte words
            .sumx = try a.alloc(i32, n * bpx.actGroups(c.hidden_size)),
            .scx = try a.alloc(f32, n * bpx.actGroups(c.hidden_size)),
            .slot_y = try a.alloc(f32, n * k * c.hidden_size),
            .logits = try a.alloc(f32, n * c.num_experts),
            .sg = try a.alloc(f32, n * c.shared_inter),
            .su = try a.alloc(f32, n * c.shared_inter),
            .scale = try a.alloc(f32, n),
            .sel = try a.alloc(u32, n * k),
            .wts = try a.alloc(f32, n * k),
            .order = try a.alloc(u32, n * k),
            .start = try a.alloc(u32, c.num_experts + 1),
            .xs = try a.alloc(f32, n * c.hidden_size),
            .gu = try a.alloc(f32, n * 2 * c.moe_inter),
            .act = try a.alloc(f32, n * c.moe_inter),
            .ys = try a.alloc(f32, n * c.hidden_size),
        };
    }
};

/// `step` for n tokens at once (x and out are [n][H]): each routed expert is read once
/// and applied to every token that chose it.
pub fn batch(c: *const Config, st: *State, m: *const Moe, li: usize, b: *const Batch, n: usize, x: []const f32, out: []f32) void {
    const H = c.hidden_size;
    const E = c.num_experts;
    const router_start = st.decodeNow();
    st.matmat(m.router, n, x[0 .. n * H], b.logits[0 .. n * E]);
    st.timeDecode(.shared_router, router_start);
    batchRouted(c, st, m, li, b, n, x, out);
    const shared_start = st.decodeNow();
    defer st.timeDecode(.shared_router, shared_start);
    const S = c.shared_inter;
    st.matmat(m.sh_gate, n, x[0 .. n * H], b.sg[0 .. n * S]);
    st.matmat(m.sh_up, n, x[0 .. n * H], b.su[0 .. n * S]);
    for (b.sg[0 .. n * S], b.su[0 .. n * S]) |*g, u| g.* = silu(g.*) * u;
    st.matmat(m.sh_down, n, b.sg[0 .. n * S], b.ys[0 .. n * H]);
    st.matmat(m.sh_scale, n, x[0 .. n * H], b.scale[0..n]);
    for (0..n) |t| axpy(sigmoid(b.scale[t]), b.ys[t * H ..][0..H], out[t * H ..][0..H]);
}

/// Route n tokens (logits in b.logits) and group their slots by expert (b.order, b.start).
/// x feeds the calibration and collection hooks only.
pub fn group(c: *const Config, st: *State, li: usize, b: *const Batch, n: usize, x: []const f32) void {
    const H = c.hidden_size;
    const E = c.num_experts;
    const k = c.top_k;
    const router_start = st.decodeNow();
    defer st.timeDecode(.shared_router, router_start);
    for (0..n) |t| route(c, b.logits[t * E ..][0..E], b.sel[t * k ..][0..k], b.wts[t * k ..][0..k]);
    if (st.calib) |cb| for (0..n) |t| cb.addToken(li, x[t * H ..][0..H]);
    if (st.collect) |h| h.tokens(h.ctx, x[0 .. n * H]);
    sortSlots(b, n * k, E);
}

/// b.order = slots 0..ns grouped by expert (b.sel); expert e's run from b.start[e].
pub fn sortSlots(b: *const Batch, ns: usize, E: usize) void {
    @memset(b.start[0 .. E + 1], 0);
    for (b.sel[0..ns]) |e| b.start[e + 1] += 1;
    for (1..E + 1) |e| b.start[e] += b.start[e - 1];
    var next: [1024]u32 = undefined;
    std.debug.assert(E <= next.len);
    @memcpy(next[0..E], b.start[0..E]);
    for (b.sel[0..ns], 0..) |e, slot| {
        b.order[next[e]] = @intCast(slot);
        next[e] += 1;
    }
}

/// out = the routed experts' weighted sums for n tokens, the router's logits already in b.logits.
pub fn batchRouted(c: *const Config, st: *State, m: *const Moe, li: usize, b: *const Batch, n: usize, x: []const f32, out: []f32) void {
    const router_start = st.decodeNow();
    routeBatch(c, li, b, n);
    if (st.ptrace) predict_trace.batchLayer(st.allocator, li, x, b.sel, b.wts, n);
    if (st.routes) |g| g.put(li, n, b.sel, c.top_k);
    st.timeDecode(.shared_router, router_start);
    batchChosen(c, st, m, li, b, n, x, out);
}

/// The n tokens' experts and weights (b.sel, b.wts) from their router logits in b.logits.
pub fn routeBatch(c: *const Config, li: usize, b: *const Batch, n: usize) void {
    const E = c.num_experts;
    const k = c.top_k;
    for (0..n) |t| route(c, b.logits[t * E ..][0..E], b.sel[t * k ..][0..k], b.wts[t * k ..][0..k]);
    if (route_trace.on()) route_trace.add(c.layer_kinds.len, E, k, li, n, k, k, b.sel, b.wts);
}

/// batchRouted with the choice made (b.sel, b.wts); slots of weight 0 are skipped (their
/// experts run elsewhere, e.g. from the VRAM cache).
pub fn batchChosen(c: *const Config, st: *State, m: *const Moe, li: usize, b: *const Batch, n: usize, x: []const f32, out: []f32) void {
    chosen(c, st, m, li, b, n, x, out);
}

/// batchChosen for bitplane experts without the sums: each slot's output in b.slot_y, for
/// a caller that adds them to the GPU's in routing order (round_x.mixed).
pub fn batchSlots(c: *const Config, st: *State, m: *const Moe, li: usize, b: *const Batch, n: usize, x: []const f32) void {
    std.debug.assert(m.bp != null and !st.bf16_experts);
    chosen(c, st, m, li, b, n, x, null);
}

fn chosen(c: *const Config, st: *State, m: *const Moe, li: usize, b: *const Batch, n: usize, x: []const f32, out_: ?[]f32) void {
    const H = c.hidden_size;
    const E = c.num_experts;
    const I = c.moe_inter;
    const k = c.top_k;
    const router_start = st.decodeNow();
    if (st.calib) |cb| for (0..n) |t| cb.addToken(li, x[t * H ..][0..H]);
    if (st.collect) |h| h.tokens(h.ctx, x[0 .. n * H]);

    st.timeDecode(.shared_router, router_start);
    const routed_start = st.decodeNow();
    defer st.timeDecode(.routed, routed_start);
    // group the n*k (token, expert) slots by expert
    @memset(b.start, 0);
    for (b.sel[0 .. n * k], b.wts[0 .. n * k]) |e, w| b.start[e + 1] += @intFromBool(w != 0);
    for (1..E + 1) |e| b.start[e] += b.start[e - 1];
    {
        var next: [1024]u32 = undefined;
        std.debug.assert(E <= next.len);
        @memcpy(next[0..E], b.start[0..E]);
        for (b.sel[0 .. n * k], 0..) |e, slot| {
            if (b.wts[slot] == 0) continue;
            b.order[next[e]] = @intCast(slot);
            next[e] += 1;
        }
    }

    const q = !st.bf16_experts and !layerIsBf16(li) and m.q_gate_up != null;
    const W = matmat.W;
    const wgu: W = if (q) .{ .q = m.q_gate_up.? } else .{ .m = m.gate_up };
    const wdn: W = if (q and !bf16Down()) .{ .q = m.q_down.? } else .{ .m = m.down };
    // only bf16 experts stream from disk; with a bitplane or quantized file this would read
    // the 60 GB checkpoint's experts for nothing (and push the real ones out of RAM)
    if (st.prefetch and !q and (m.bp == null or st.bf16_experts)) for (0..E) |e| {
        if (b.start[e + 1] == b.start[e]) continue;
        wgu.rowsView(e * 2 * I, 2 * I).willNeed();
        wdn.rowsView(e * H, H).willNeed();
    };

    if (out_) |o| @memset(o[0 .. n * H], 0);
    const t0 = Gpu.now();
    if (m.bp != null and !st.bf16_experts and !layerIsBf16(li)) {
        bpBatch(c, st, m.bp.?, b, n, x, out_, 0, E);
    } else for (0..E) |e| {
        const out = out_.?;
        const slots = b.order[b.start[e]..b.start[e + 1]];
        const ne = slots.len;
        if (ne == 0) continue;
        for (slots, 0..) |slot, j| @memcpy(b.xs[j * H ..][0..H], x[(slot / k) * H ..][0..H]);
        if (st.calib) |cb| for (0..ne) |j| cb.addGateUp(li, e, b.xs[j * H ..][0..H]);
        projectExpert(st, wgu.rowsView(e * 2 * I, 2 * I), ne, b.xs[0 .. ne * H], b.gu[0 .. ne * 2 * I]);
        for (0..ne) |j| {
            const g = b.gu[j * 2 * I ..][0 .. 2 * I];
            for (b.act[j * I ..][0..I], g[0..I], g[I..]) |*a, gv, u| a.* = silu(gv) * u;
            if (st.calib) |cb| {
                cb.addDown(li, e, b.act[j * I ..][0..I]);
                cb.addDownWeighted(li, e, b.wts[slots[j]], b.act[j * I ..][0..I]);
            }
        }
        if (st.collect) |h| h.expert(h.ctx, e, slots, b.xs[0 .. ne * H], b.act[0 .. ne * I]);
        projectExpert(st, wdn.rowsView(e * H, H), ne, b.act[0 .. ne * I], b.ys[0 .. ne * H]);
        for (slots, 0..) |slot, j| axpy(b.wts[slot], b.ys[j * H ..][0..H], out[(slot / k) * H ..][0..H]);
    }
    st.expert_ns += Gpu.now() - t0;
}

fn projectExpert(st: *const State, w: matmat.W, n: usize, x: []const f32, y: []f32) void {
    if (st.weight_probe) |p| {
        if (w == .m and p.project(p.ctx, st, w.m, n, x, y)) return;
    }
    matmat.run(st.pool, w, n, x, y);
}

/// Decode: each selected expert on one pool thread with the bitplane kernels; outputs to
/// moe_y[i]. The shared input is quantized to int8 once.
fn bpStep(c: *const Config, st: *State, bp: bpx.Layer, sel: []const u32, x: []const f32) void {
    const H = c.hidden_size;
    var aq: [8192]i8 align(64) = undefined;
    var sum: [8192 / bpx.ag]i32 = undefined;
    var scale: [8192 / bpx.ag]f32 = undefined;
    const na = H / bpx.ag;
    var xr: [8192]f32 align(64) = undefined;
    @memcpy(xr[0..H], x);
    bpx.quantRot(bpx.guSigns(bp), xr[0..H], aq[0..H], sum[0..na], scale[0..na]);
    const Job = struct {
        c: *const Config,
        st: *State,
        bp: bpx.Layer,
        sel: []const u32,
        aq: []const i8,
        sum: []const i32,
        scale: []const f32,
        fn work(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            expertBp(j.c, j.bp, j.sel[i], j.aq, j.sum, j.scale, j.st.moe_gu[i * 2 * j.c.moe_inter ..][0 .. 2 * j.c.moe_inter], j.st.moe_y[i * j.c.hidden_size ..][0..j.c.hidden_size]);
        }
    };
    // (timed by the caller, moe.step) The default follows THIS call's pool and expert count.
    const dp = defaultParts(st.pool, sel.len);
    const np = if (libc.getenv("ZINC_EXPERT_PARTS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch dp else dp;
    if (np > 1) {
        bpx.experts(st.pool, bp, sel, aq[0..H], sum[0..na], scale[0..na], c.moe_inter, H, np, st.moe_gu[0 .. sel.len * 2 * c.moe_inter], st.moe_y[0 .. sel.len * H]);
        return;
    }
    @import("xtier.zig").note(bp, sel); // residency tiers count uses (bpx.experts notes its own)
    var job: Job = .{ .c = c, .st = st, .bp = bp, .sel = sel, .aq = aq[0..H], .sum = sum[0..na], .scale = scale[0..na] };
    if (st.pool) |pl| pl.run(sel.len, &job, Job.work) else for (0..sel.len) |i| Job.work(&job, i);
}

/// Row ranges per expert in decode (ZINC_EXPERT_PARTS overrides).
/// Spreads nc CPU misses across all pool threads (capped at 8 parts for 5+ threads,
/// 4 for <= 4 threads) so 1-4 misses do not leave most cores idle.
fn defaultParts(pool: ?*@import("pool.zig").Pool, nc: usize) usize {
    const p = pool orelse return 1;
    if (p.threads.len == 0 or nc == 0) return 1;
    const nt = p.threads.len + 1;
    if (nt <= 4) return @min(4, (8 + nc - 1) / nc);
    return @max(2, @min(8, (nt + nc - 1) / nc));
}

test "audit-parts: decode parts follow this call's pool and expert count" {
    const P = @import("pool.zig").Pool;
    const g1 = try P.create(std.testing.allocator, std.testing.io, 1);
    defer g1.destroy();
    const g4 = try P.create(std.testing.allocator, std.testing.io, 4);
    defer g4.destroy();
    const g8 = try P.create(std.testing.allocator, std.testing.io, 8);
    defer g8.destroy();
    // 4 threads and 8 threads: nc 0..8 -> parts
    const w4 = [_]usize{ 1, 4, 4, 3, 2, 2, 2, 2, 1 };
    const w8 = [_]usize{ 1, 8, 4, 3, 2, 2, 2, 2, 2 };
    for (w4, w8, 0..) |e4, e8, nc| {
        try std.testing.expectEqual(e4, defaultParts(g4, nc));
        try std.testing.expectEqual(e8, defaultParts(g8, nc));
        try std.testing.expectEqual(@as(usize, 1), defaultParts(g1, nc));
        try std.testing.expectEqual(@as(usize, 1), defaultParts(null, nc));
    }
}

/// One expert: y = down(silu(gate) * up) with int8 activations.
fn expertBp(c: *const Config, bp: bpx.Layer, e: u32, aq: []const i8, sum: []const i32, scale: []const f32, gu: []f32, y: []f32) void {
    const I = c.moe_inter;
    bpx.xmat.gemv(&bp.gu[e], aq.ptr, sum.ptr, scale.ptr, gu.ptr);
    for (gu[0..I], gu[I..]) |*a, u| a.* = math.siluX(a.*) * u;
    var aq2: [8192]i8 align(64) = undefined;
    var sum2: [8192 / bpx.ag]i32 = undefined;
    var s2: [8192 / bpx.ag]f32 = undefined;
    const n2 = I / bpx.ag;
    bpx.quantRot(bpx.dnSigns(bp), gu[0..I], aq2[0..I], sum2[0..n2], s2[0..n2]);
    bpx.xmat.gemv(&bp.dn[e], &aq2, &sum2, &s2, y.ptr);
}

/// Prefill: each active expert of [e_lo, e_hi) on a pool thread, its tokens through the
/// bitplane kernels: batched (each tile decoded once) from bpx.gemm_min tokens, one by one
/// below. out += their weighted outputs.
pub fn bpBatch(c: *const Config, st: *State, bp: bpx.Layer, b: *const Batch, n: usize, x: []const f32, out_: ?[]f32, e_lo: usize, e_hi: usize) void {
    bpBatchOf(c, st, bp, b, n, x, out_, e_lo, e_hi, null);
}

/// bpBatch over the experts `ids` (xpf's CPU share).
pub fn bpBatchIds(c: *const Config, st: *State, bp: bpx.Layer, b: *const Batch, n: usize, x: []const f32, out: []f32, ids: []const u16) void {
    bpBatchOf(c, st, bp, b, n, x, out, 0, ids.len, ids);
}

fn bpBatchOf(c: *const Config, st: *State, bp: bpx.Layer, b: *const Batch, n: usize, x: []const f32, out_: ?[]f32, e_lo: usize, e_hi: usize, ids: ?[]const u16) void {
    const H = c.hidden_size;
    const k = c.top_k;
    const gH = bpx.actGroups(H);
    var xr: [8192]f32 align(64) = undefined;
    for (0..n) |t| {
        @memcpy(xr[0..H], x[t * H ..][0..H]);
        bpx.quantRot(bpx.guSigns(bp), xr[0..H], b.aqx[t * H ..][0..H], b.sumx[t * gH ..][0..gH], b.scx[t * gH ..][0..gH]);
    }
    const Job = struct {
        c: *const Config,
        bp: bpx.Layer,
        b: *const Batch,
        e_lo: usize,
        ids: ?[]const u16,
        pf: bool,
        fn work(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const e = if (j.ids) |d| d[i] else j.e_lo + i;
            const HH = j.c.hidden_size;
            const kk = j.c.top_k;
            const g = bpx.actGroups(HH);
            const N = bpx.max_tokens;
            var ap: [N][*]const i8 = undefined;
            var sp: [N][*]const i32 = undefined;
            var sc: [N][*]const f32 = undefined;
            var yp: [N][*]f32 = undefined;
            var slots = j.b.order[j.b.start[e]..j.b.start[e + 1]];
            if (slots.len > 0 and !j.pf) @import("xtier.zig").noteDecode(j.bp, @intCast(e));
            while (slots.len > 0) {
                const nt = @min(slots.len, N);
                for (slots[0..nt], 0..) |slot, s| {
                    const t = slot / kk;
                    ap[s] = j.b.aqx[t * HH ..].ptr;
                    sp[s] = j.b.sumx[t * g ..].ptr;
                    sc[s] = j.b.scx[t * g ..].ptr;
                    yp[s] = j.b.slot_y[slot * HH ..].ptr;
                }
                bpx.expertTokens(j.bp, e, ap[0..nt], sp[0..nt], sc[0..nt], j.c.moe_inter, yp[0..nt], if (j.pf) .prefill else .decode);
                slots = slots[nt..];
            }
        }
    };
    var job: Job = .{ .c = c, .bp = bp, .b = b, .e_lo = e_lo, .ids = ids, .pf = b.prefill };
    const split = ids == null and (if (st.pool) |pl| bpSplit(c, pl, bp, b, n, e_lo, e_hi) else false);
    if (!split) if (st.pool) |pl| pl.run(e_hi - e_lo, &job, Job.work) else for (0..e_hi - e_lo) |i| Job.work(&job, i);
    const out = out_ orelse return; // the caller sums slot_y
    var mine: [1024]bool = undefined;
    if (ids) |d| {
        @memset(mine[0..c.num_experts], false);
        for (d) |e| mine[e] = true;
    }
    for (0..n * k) |slot| {
        const e = b.sel[slot];
        if (if (ids != null) !mine[e] else e < e_lo or e >= e_hi) continue;
        axpy(b.wts[slot], b.slot_y[slot * H ..][0..H], out[(slot / k) * H ..][0..H]);
    }
}

/// Batch rows bpSplit takes (its scratch is sized for them; decode's rounds are smaller).
pub const split_max = 64;

/// bpBatch with fewer experts than half the threads (decode's CPU misses): each expert's row
/// tiles split across the pool, gate_up then down, so every thread reads. Each row's
/// arithmetic is expertTokens'. False: not taken.
fn bpSplit(c: *const Config, pl: *Pool, bp: bpx.Layer, b: *const Batch, n: usize, e_lo: usize, e_hi: usize) bool {
    const I = c.moe_inter;
    if (n > split_max or b.sgu.len < n * c.top_k * 2 * I) return false;
    var list: [16]u16 = undefined;
    var na: usize = 0;
    for (e_lo..e_hi) |e| {
        const ne = b.start[e + 1] - b.start[e];
        if (ne == 0) continue;
        if (ne > bpx.max_tokens or na == list.len) return false;
        list[na] = @intCast(e);
        na += 1;
    }
    const per = (pl.threads.len + 1) / @max(na, 1);
    if (na == 0 or per < 2) return false;
    const Job = struct {
        c: *const Config,
        bp: bpx.Layer,
        b: *const Batch,
        list: []const u16,
        per: usize,
        down: bool,
        pf: bool,
        fn work(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const HH = j.c.hidden_size;
            const II = j.c.moe_inter;
            const kk = j.c.top_k;
            const e = j.list[i / j.per];
            const part = i % j.per;
            const m = if (j.down) j.bp.dn[e] else j.bp.gu[e];
            const t0 = m.n_row_tiles * part / j.per;
            const t1 = m.n_row_tiles * (part + 1) / j.per;
            if (t0 == t1) return;
            if (!j.down and part == 0) {
                if (j.pf) @import("xtier.zig").notePrefill(j.bp, @as(u32, e)) else @import("xtier.zig").noteDecode(j.bp, @as(u32, e));
            }
            const sub = m.tiles(t0, t1);
            const g = bpx.actGroups(HH);
            const g2 = bpx.actGroups(II);
            const N = bpx.max_tokens;
            var ap: [N][*]const i8 = undefined;
            var sp: [N][*]const i32 = undefined;
            var sc: [N][*]const f32 = undefined;
            var yp: [N][*]f32 = undefined;
            const slots = j.b.order[j.b.start[e]..j.b.start[e + 1]];
            for (slots, 0..) |slot, s| {
                yp[s] = if (j.down) j.b.slot_y[slot * HH + t0 * 8 ..].ptr else j.b.sgu[slot * 2 * II + t0 * 8 ..].ptr;
                if (j.down) {
                    ap[s] = j.b.saq[slot * II ..].ptr;
                    sp[s] = j.b.ssum[slot * g2 ..].ptr;
                    sc[s] = j.b.ssc[slot * g2 ..].ptr;
                } else {
                    const t = slot / kk;
                    ap[s] = j.b.aqx[t * HH ..].ptr;
                    sp[s] = j.b.sumx[t * g ..].ptr;
                    sc[s] = j.b.scx[t * g ..].ptr;
                }
            }
            const nt = slots.len;
            if (nt >= bpx.gemm_min) bpx.xmat.gemm(&sub, ap[0..nt], sp[0..nt], sc[0..nt], yp[0..nt]) else for (0..nt) |s| bpx.xmat.gemv(&sub, ap[s], sp[s], sc[s], yp[s]);
        }
    };
    var job: Job = .{ .c = c, .bp = bp, .b = b, .list = list[0..na], .per = per, .down = false, .pf = b.prefill };
    pl.run(na * per, &job, Job.work);
    const g2 = bpx.actGroups(I);
    for (list[0..na]) |e| for (b.order[b.start[e]..b.start[e + 1]]) |slot| {
        const gu = b.sgu[slot * 2 * I ..][0 .. 2 * I];
        for (gu[0..I], gu[I..]) |*a, u| a.* = silu(a.*) * u;
        bpx.quantRot(bpx.dnSigns(bp), gu[0..I], b.saq[slot * I ..][0..I], b.ssum[slot * g2 ..][0..g2], b.ssc[slot * g2 ..][0..g2]);
    };
    job.down = true;
    pl.run(na * per, &job, Job.work);
    return true;
}
