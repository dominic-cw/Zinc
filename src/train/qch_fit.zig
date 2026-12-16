//! Fitting the correction head to a teacher: AdamW over batches of positions held in memory,
//! KL(teacher top-k + tail || corrected) through the frozen lm_head; the values with the best
//! validation loss are kept. evalFull scores against full teacher logits.
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const Mat = @import("../engine/mat.zig").Mat;
const Pool = @import("../engine/pool.zig").Pool;
const kld = @import("../engine/kld.zig");
const gemm = @import("gemm.zig");
const nn = @import("nn.zig");
const loss = @import("loss.zig");
const Net = @import("qch.zig").Net;
const dv = @import("../engine/draft_vocab.zig");
const topkmod = @import("../cli/kld_topk.zig");

/// Positions: the quantized model's lm_head input and the teacher's top-k log-probabilities
/// (full: its logits, for evalFull; next: the text's next tokens, for perplexity).
pub const Set = struct {
    n: usize,
    k: usize,
    x: []const f32, // [n][H]
    ids: []const u32, // [n][k]
    lq: []const f32,
    full: []const f32 = &.{}, // [n][V]
    next: []const u32 = &.{},
    topk_ref: []const u8 = &.{}, // Q4ZT window bytes when full is empty (evalTopk)
    topk_k: usize = 0,

    /// Positions i..i+m (V from full's length: lm may be a draft vocabulary's rows).
    pub fn slice(s: Set, H: usize, i: usize, m: usize) Set {
        const V = if (s.n > 0) s.full.len / s.n else 0;
        return .{ .n = m, .k = s.k, .x = s.x[i * H ..][0 .. m * H], .ids = if (s.k > 0) s.ids[i * s.k ..][0 .. m * s.k] else &.{}, .lq = if (s.k > 0) s.lq[i * s.k ..][0 .. m * s.k] else &.{}, .full = if (s.full.len > 0) s.full[i * V ..][0 .. m * V] else &.{}, .next = if (s.next.len > 0) s.next[i..][0..m] else &.{}, .topk_ref = if (s.topk_ref.len > 0) s.topk_ref[i * topkmod.recBytes(s.topk_k) ..][0 .. m * topkmod.recBytes(s.topk_k)] else &.{}, .topk_k = s.topk_k };
    }
};

/// Top-k KL and top-1 against a Q4ZT record (kld_topk.position); net null: uncorrected.
pub fn evalTopk(gpa: std.mem.Allocator, pool: ?*Pool, net: ?*Net, lm: Mat, s: Set, rec: []const u8) !Metrics {
    const V = lm.rows;
    const H = lm.cols;
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const c: nn.Ctx = .{ .gpa = gpa, .a = ar.allocator(), .pool = pool };
    var r: Metrics = .{};
    var nll: f64 = 0;
    var nll_t: f64 = 0;
    const B = 256;
    const z = try c.alloc(B * V);
    const xc = try c.alloc(B * H);
    var i: usize = 0;
    while (i < s.n) : (i += B) {
        const m = @min(B, s.n - i);
        const x = s.x[i * H ..][0 .. m * H];
        if (net) |nt| _ = try nt.forward(c, m, x, xc) else @memcpy(xc[0 .. m * H], x);
        try gemm.fwd(gpa, pool, lm, m, xc[0 .. m * H], z[0 .. m * V]);
        for (0..m) |j| {
            const p = topkmod.position(rec[(i + j) * topkmod.recBytes(s.topk_k) ..][0..topkmod.recBytes(s.topk_k)], s.topk_k, z[j * V ..][0..V], s.next[i + j]);
            r.kl += p.kl;
            r.top1 += @floatFromInt(@intFromBool(p.top1));
            nll += p.nll;
            nll_t += p.nll_ref;
        }
    }
    const nf: f64 = @floatFromInt(@max(s.n, 1));
    r.kl /= nf;
    r.top1 /= nf;
    r.ppl = @exp(nll / nf);
    r.ppl_teacher = @exp(nll_t / nf);
    return r;
}

pub const Opts = struct {
    epochs: usize = 30,
    batch: usize = 128,
    lr: f32 = 2e-3,
    wd: f32 = 0,
    patience: usize = 4,
    keep_best: bool = true, // false: the last epoch's values (overfitting curves)
    seed: u64 = 1,
    map: ?[]const ?u32 = null, // a draft vocabulary's rows (lm_head its rows): loss.runCond
};

/// lm's rows `ids`, in its encoding (the same values): a draft vocabulary's head for
/// Opts.map.
pub fn rowsOf(a: std.mem.Allocator, lm: Mat, ids: []const u32) !Mat {
    const rb = lm.rowBytes();
    const buf = try a.alloc(u8, ids.len * rb);
    for (ids, 0..) |t, i| @memcpy(buf[i * rb ..][0..rb], lm.data[t * rb ..][0..rb]);
    return .{ .enc = lm.enc, .rows = ids.len, .cols = lm.cols, .data = buf };
}

/// The n ids holding the most of the teacher's top-k mass over s: a draft vocabulary.
pub fn vocabByMass(a: std.mem.Allocator, V: usize, n: usize, s: Set) ![]u32 {
    const c = try a.alloc(u32, V);
    @memset(c, 0);
    for (s.ids[0 .. s.n * s.k], s.lq[0 .. s.n * s.k]) |t, q| c[t] +|= @intFromFloat(@exp(q) * 65536);
    return dv.build(a, V, n, c, &.{});
}

pub const Curve = struct { train: f64, val: f64 };

pub const Result = struct { before: f64, best: f64, epochs: usize, curve: [64]Curve = undefined };

fn topkLoss(gpa: std.mem.Allocator, pool: ?*Pool, net: *Net, lm: Mat, s: Set, o: Opts, grad: bool) !loss.Stats {
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const c: nn.Ctx = .{ .gpa = gpa, .a = ar.allocator(), .pool = pool };
    const H = net.H;
    const xc = try c.alloc(s.n * H);
    const f = try net.forward(c, s.n, s.x, xc);
    const dx = if (grad) try c.zeros(s.n * H) else null;
    const sc = 1 / @as(f32, @floatFromInt(s.n));
    const st = if (o.map) |mp| try loss.runCond(c, lm, mp, s.n, s.k, xc, s.ids, s.lq, sc, dx) else try loss.run(c, lm, s.n, s.k, xc, s.ids, s.lq, sc, dx);
    if (grad) try net.backward(c, s.n, f, dx.?);
    return st;
}

/// Mean top-k KL over s, in batches.
pub fn meanLoss(gpa: std.mem.Allocator, pool: ?*Pool, net: *Net, lm: Mat, s: Set, o: Opts) !f64 {
    var l: f64 = 0;
    var i: usize = 0;
    while (i < s.n) : (i += 512) l += (try topkLoss(gpa, pool, net, lm, s.slice(net.H, i, @min(512, s.n - i)), o, false)).loss;
    return l / @as(f64, @floatFromInt(@max(s.n, 1)));
}

pub fn train(gpa: std.mem.Allocator, pool: ?*Pool, net: *Net, lm: Mat, tr: Set, val: Set, o: Opts, out: ?*std.Io.Writer) !Result {
    const H = net.H;
    const m = try gpa.alloc(f32, net.theta.len);
    defer gpa.free(m);
    const v = try gpa.alloc(f32, net.theta.len);
    defer gpa.free(v);
    const best = try gpa.dupe(f32, net.theta);
    defer gpa.free(best);
    @memset(m, 0);
    @memset(v, 0);
    var res: Result = .{ .before = try meanLoss(gpa, pool, net, lm, val, o), .best = 0, .epochs = 0 };
    res.best = res.before;
    const nb = (tr.n + o.batch - 1) / o.batch;
    const order = try gpa.alloc(u32, nb);
    defer gpa.free(order);
    for (order, 0..) |*b, i| b.* = @intCast(i);
    var prng = std.Random.DefaultPrng.init(o.seed);
    var t: f32 = 0;
    var stale: usize = 0;
    for (0..@min(o.epochs, 64)) |e| {
        try shutdown.check();
        prng.random().shuffle(u32, order);
        var tl: f64 = 0;
        for (order) |bi| {
            const i = bi * o.batch;
            @memset(net.grad, 0);
            tl += (try topkLoss(gpa, pool, net, lm, tr.slice(H, i, @min(o.batch, tr.n - i)), o, true)).loss;
            t += 1;
            const lr = o.lr * (0.1 + 0.45 * (1 + @cos(std.math.pi * @as(f32, @floatFromInt(e)) / @as(f32, @floatFromInt(o.epochs)))));
            adam(net.theta, net.grad, m, v, t, lr, o.wd);
        }
        const vl = try meanLoss(gpa, pool, net, lm, val, o);
        res.curve[e] = .{ .train = tl / @as(f64, @floatFromInt(tr.n)), .val = vl };
        res.epochs = e + 1;
        if (out) |w| try w.print("  epoch {d}: train {d:.5} val {d:.5}\n", .{ e + 1, res.curve[e].train, vl });
        if (vl < res.best) {
            res.best = vl;
            @memcpy(best, net.theta);
            stale = 0;
        } else {
            stale += 1;
            if (o.patience > 0 and stale >= o.patience) break;
        }
    }
    if (o.keep_best) @memcpy(net.theta, best);
    return res;
}

fn adam(p: []f32, g: []const f32, m: []f32, v: []f32, t: f32, lr: f32, wd: f32) void {
    const b1: f32 = 0.9;
    const b2: f32 = 0.999;
    const c1 = 1 - std.math.pow(f32, b1, t);
    const c2 = 1 - std.math.pow(f32, b2, t);
    for (p, g, m, v) |*pp, gg, *mm, *vv| {
        mm.* = b1 * mm.* + (1 - b1) * gg;
        vv.* = b2 * vv.* + (1 - b2) * gg * gg;
        pp.* -= lr * ((mm.* / c1) / (@sqrt(vv.* / c2) + 1e-8) + wd * pp.*);
    }
}

pub const Metrics = struct { kl: f64 = 0, top1: f64 = 0, ppl: f64 = 0, ppl_teacher: f64 = 0 };

/// Exact KL(teacher || corrected) over the full vocabulary, top-1 agreement and perplexity
/// of s.next. net null: uncorrected.
pub fn evalFull(gpa: std.mem.Allocator, pool: ?*Pool, net: ?*Net, lm: Mat, s: Set) !Metrics {
    const V = lm.rows;
    const H = lm.cols;
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const c: nn.Ctx = .{ .gpa = gpa, .a = ar.allocator(), .pool = pool };
    var r: Metrics = .{};
    var nll: f64 = 0;
    var nll_t: f64 = 0;
    var i: usize = 0;
    const B = 256;
    const z = try c.alloc(B * V);
    const xc = try c.alloc(B * H);
    while (i < s.n) : (i += B) {
        const m = @min(B, s.n - i);
        const x = s.x[i * H ..][0 .. m * H];
        if (net) |nt| _ = try nt.forward(c, m, x, xc) else @memcpy(xc[0 .. m * H], x);
        try gemm.fwd(gpa, pool, lm, m, xc[0 .. m * H], z[0 .. m * V]);
        for (0..m) |j| {
            const p = s.full[(i + j) * V ..][0..V];
            const q = z[j * V ..][0..V];
            r.kl += kld.kl(p, q);
            r.top1 += @floatFromInt(@intFromBool(argmax(p) == argmax(q)));
            if (s.next.len > 0) {
                nll -= logp(q, s.next[i + j]);
                nll_t -= logp(p, s.next[i + j]);
            }
        }
    }
    const nf: f64 = @floatFromInt(@max(s.n, 1));
    r.kl /= nf;
    r.top1 /= nf;
    r.ppl = @exp(nll / nf);
    r.ppl_teacher = @exp(nll_t / nf);
    return r;
}

fn argmax(x: []const f32) usize {
    var b: usize = 0;
    for (x, 0..) |v, i| if (v > x[b]) {
        b = i;
    };
    return b;
}

fn logp(z: []const f32, t: u32) f64 {
    var mx: f32 = -std.math.inf(f32);
    for (z) |v| mx = @max(mx, v);
    var s: f64 = 0;
    for (z) |v| s += @exp(v - mx);
    return z[t] - mx - @log(s);
}
