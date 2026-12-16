//! KL(target || head) over the full vocabulary from a target's top-k log-probabilities plus
//! its tail mass (spread over the tail as the head spreads it), and dL/dxf through lm_head.
//! With a draft vocabulary (lm_head its rows, `map` each id's row or null) targets outside it
//! join the tail, and agreement needs the target's argmax inside it. runCond instead drops
//! them and renormalizes: KL between the two distributions conditioned on the vocabulary.
const std = @import("std");
const Mat = @import("../engine/mat.zig").Mat;
const gemm = @import("gemm.zig");
const Ctx = @import("nn.zig").Ctx;

pub const Stats = struct {
    loss: f64 = 0, // summed over positions
    agree: usize = 0, // head argmax = target argmax
    n: usize = 0,
};

/// Rows of 64 positions: logits, then dz in place, then dxf += dz lm_head (scaled by `scale`,
/// so a step's mean loss has the gradient). dxf null: loss only.
pub fn run(c: Ctx, lm_head: Mat, n: usize, k: usize, xf: []const f32, ids: []const u32, lq: []const f32, scale: f32, dxf: ?[]f32) !Stats {
    return runMap(c, lm_head, null, n, k, xf, ids, lq, scale, dxf);
}

pub fn runMap(c: Ctx, lm_head: Mat, map: ?[]const ?u32, n: usize, k: usize, xf: []const f32, ids: []const u32, lq: []const f32, scale: f32, dxf: ?[]f32) !Stats {
    return go(c, lm_head, map, false, n, k, xf, ids, lq, scale, dxf);
}

/// runMap on the target conditioned on the draft vocabulary (qch-train --vocab): the head
/// cannot hold mass outside it, so the target's mass there must not land in the tail.
pub fn runCond(c: Ctx, lm_head: Mat, map: []const ?u32, n: usize, k: usize, xf: []const f32, ids: []const u32, lq: []const f32, scale: f32, dxf: ?[]f32) !Stats {
    return go(c, lm_head, map, true, n, k, xf, ids, lq, scale, dxf);
}

fn go(c: Ctx, lm_head: Mat, map: ?[]const ?u32, cond: bool, n: usize, k: usize, xf: []const f32, ids: []const u32, lq: []const f32, scale: f32, dxf: ?[]f32) !Stats {
    const H = lm_head.cols;
    const V = lm_head.rows;
    if (k > 256) return error.KTooLarge; // Job's fixed buffers; qch-train caps --k at 256
    const nb = @min(n, 64);
    const z = try c.gpa.alloc(f32, nb * V);
    defer c.gpa.free(z);
    var st: Stats = .{};
    var i: usize = 0;
    while (i < n) : (i += nb) {
        const m = @min(nb, n - i);
        try gemm.fwd(c.gpa, c.pool, lm_head, m, xf[i * H ..][0 .. m * H], z[0 .. m * V]);
        var job: Job = .{ .z = z, .V = V, .k = k, .ids = ids[i * k ..][0 .. m * k], .lq = lq[i * k ..][0 .. m * k], .scale = scale, .grad = dxf != null, .map = map, .cond = cond };
        if (c.pool) |p| p.run(m, &job, Job.work) else for (0..m) |r| Job.work(&job, r);
        for (job.loss[0..m], job.agree[0..m]) |l, a| {
            st.loss += l;
            st.agree += @intFromBool(a);
        }
        if (dxf) |d| try gemm.bwdX(c.gpa, c.pool, lm_head, m, z[0 .. m * V], d[i * H ..][0 .. m * H]);
    }
    st.n = n;
    return st;
}

const Job = struct {
    z: []f32,
    V: usize,
    k: usize,
    ids: []const u32,
    lq: []const f32,
    scale: f32,
    grad: bool,
    map: ?[]const ?u32,
    cond: bool = false,
    loss: [64]f64 = undefined,
    agree: [64]bool = undefined,

    fn work(p: *anyopaque, r: usize) void {
        const j: *Job = @ptrCast(@alignCast(p));
        const z = j.z[r * j.V ..][0..j.V];
        var idb: [256]u32 = undefined;
        var lqb: [256]f32 = undefined;
        var nk: usize = 0; // the targets with a row
        var out: f64 = 0; // the target's mass on those without
        for (j.ids[r * j.k ..][0..j.k], j.lq[r * j.k ..][0..j.k]) |t, q| {
            const row = if (j.map) |m| m[t] orelse {
                out += @exp(q);
                continue;
            } else t;
            idb[nk] = row;
            lqb[nk] = q;
            nk += 1;
        }
        const ids = idb[0..nk];
        const lq = lqb[0..nk];
        if (j.cond and out > 0) {
            const l: f32 = @floatCast(@log(@max(1 - out, 1e-12)));
            for (lq) |*q| q.* -= l;
        }
        const top1 = if (j.map) |m| m[j.ids[r * j.k]] else j.ids[r * j.k];
        var mx: f32 = -std.math.inf(f32);
        var arg: usize = 0;
        for (z, 0..) |v, t| if (v > mx) {
            mx = v;
            arg = t;
        };
        j.agree[r] = top1 != null and arg == top1.?;
        var all: f64 = 0;
        for (z) |v| all += @exp(v - mx);
        var top: f64 = 0; // the head's mass on the target's ids
        var qk: f64 = 0;
        for (ids, lq) |t, q| {
            top += @exp(z[t] - mx);
            qk += @exp(q);
        }
        const tail = @max(all - top, all * 1e-30); // the head's tail (unnormalized)
        const lse = @log(all) + mx;
        const qt = @max(0, 1 - qk);
        var loss: f64 = 0;
        for (ids, lq) |t, q| loss += @exp(q) * (q - (z[t] - lse));
        const lpt = @log(tail) + mx - lse;
        if (qt > 1e-12) loss += qt * (@log(qt) - lpt);
        j.loss[r] = loss;
        if (!j.grad) return;
        // tail: p_j (1 - qt / pt) = e^(z_j - mx) (pt - qt) / tail; top-k: p_j - q_j
        var zt: [256]f32 = undefined;
        for (ids, 0..) |t, q| zt[q] = z[t];
        const tf: f32 = @floatCast((tail / all - qt) / tail);
        for (z) |*v| v.* = @exp(v.* - mx) * tf;
        for (ids, lq, 0..) |t, q, s| z[t] = @floatCast(@exp(zt[s] - lse) - @exp(q));
        for (z) |*v| v.* *= j.scale;
    }
};

test "loss rejects k above its stack buffers" {
    var ar = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer ar.deinit();
    const c: Ctx = .{ .gpa = std.testing.allocator, .a = ar.allocator(), .pool = null };
    var w: [16]f32 = @splat(0.1);
    const lm = gemm.fm(2, 8, &w);
    var xf: [8]f32 = @splat(0);
    var ids: [300]u32 = @splat(0);
    var lq: [300]f32 = @splat(-1);
    try std.testing.expectError(error.KTooLarge, run(c, lm, 1, 300, &xf, &ids, &lq, 1, null));
}

test "loss over a draft vocabulary: dxf matches finite differences, outside targets join the tail" {
    const gpa = std.testing.allocator;
    const V = 12;
    const H = 8;
    const n = 3;
    const k = 4;
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    var w: [V * H]f32 = undefined;
    for (&w) |*v| v.* = r.floatNorm(f32);
    const sub = [_]u32{ 0, 2, 3, 5, 7, 8, 11 }; // the draft vocabulary's rows of w
    var ws: [sub.len * H]f32 = undefined;
    for (sub, 0..) |t, i| @memcpy(ws[i * H ..][0..H], w[t * H ..][0..H]);
    var map: [V]?u32 = @splat(null);
    for (sub, 0..) |t, i| map[t] = @intCast(i);
    const lm = gemm.fm(sub.len, H, &ws);
    var xf: [n * H]f32 = undefined;
    for (&xf) |*v| v.* = r.floatNorm(f32);
    const ids = [_]u32{ 3, 4, 0, 9, 1, 2, 5, 6, 7, 8, 10, 11 }; // 4 and 9, 1, 6, 10 outside
    const lq = [_]f32{ -0.5, -1.5, -2.5, -3.0, -0.6, -1.9, -2.2, -4.0, -1.0, -1.2, -2.0, -3.3 }; // each row sums under 1
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const c: Ctx = .{ .gpa = gpa, .a = ar.allocator(), .pool = null };
    var dxf: [n * H]f32 = @splat(0);
    const s = try runMap(c, lm, &map, n, k, &xf, &ids, &lq, 1, &dxf);
    try std.testing.expect(s.loss > 0);
    const eps: f32 = 1e-3;
    for (0..n * H) |i| {
        const x0 = xf[i];
        xf[i] = x0 + eps;
        const up = (try runMap(c, lm, &map, n, k, &xf, &ids, &lq, 1, null)).loss;
        xf[i] = x0 - eps;
        const dn = (try runMap(c, lm, &map, n, k, &xf, &ids, &lq, 1, null)).loss;
        xf[i] = x0;
        try std.testing.expectApproxEqAbs((up - dn) / (2 * eps), dxf[i], 2e-3 + 0.02 * @abs(dxf[i]));
    }
    // row 2's argmax target (9) is outside: never agrees
    try std.testing.expect(s.agree <= 2);
    // conditioned: dxf matches finite differences, the loss is KL(p|S || softmax over S)
    // with the target's tail over S \ targets spread as the head spreads it
    @memset(&dxf, 0);
    const sc = try runCond(c, lm, &map, n, k, &xf, &ids, &lq, 1, &dxf);
    for (0..n * H) |i| {
        const x0 = xf[i];
        xf[i] = x0 + eps;
        const up = (try runCond(c, lm, &map, n, k, &xf, &ids, &lq, 1, null)).loss;
        xf[i] = x0 - eps;
        const dn = (try runCond(c, lm, &map, n, k, &xf, &ids, &lq, 1, null)).loss;
        xf[i] = x0;
        try std.testing.expectApproxEqAbs((up - dn) / (2 * eps), dxf[i], 2e-3 + 0.02 * @abs(dxf[i]));
    }
    var want: f64 = 0;
    for (0..n) |p| {
        var z: [sub.len]f64 = undefined;
        var zs: f64 = 0;
        for (0..sub.len) |q| {
            var d: f64 = 0;
            for (0..H) |h| d += @as(f64, ws[q * H + h]) * xf[p * H + h];
            z[q] = d;
            zs += @exp(d);
        }
        var out: f64 = 0;
        for (ids[p * k ..][0..k], lq[p * k ..][0..k]) |t, q| {
            if (map[t] == null) out += @exp(q);
        }
        var in: f64 = 0;
        var top: f64 = 0;
        for (ids[p * k ..][0..k], lq[p * k ..][0..k]) |t, q| if (map[t]) |row| {
            const pt = @exp(q) / (1 - out);
            const st = @exp(z[row]) / zs;
            want += pt * @log(pt / st);
            in += pt;
            top += st;
        };
        if (1 - in > 1e-12) want += (1 - in) * @log((1 - in) / (1 - top));
    }
    try std.testing.expectApproxEqAbs(want, sc.loss, 1e-4 * (1 + want));
}
