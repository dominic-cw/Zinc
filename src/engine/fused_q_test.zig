//! The fused int8 variants no model-shaped test reaches (k_rank_act_q, k_silu_mul_q) against
//! their two separate launches (the float op, then k_quant_x): same floats, codes and scales.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const hal = @import("../gpu/hal.zig");

const n = 384; // values, a multiple of 64

test "k_rank_act_q and k_silu_mul_q equal the float op then k_quant_x, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var prng = std.Random.DefaultPrng.init(0xf05ed);
    const rnd = prng.random();
    var x: [n]f32 = undefined;
    var u: [n]f32 = undefined;
    for (&x, &u) |*a, *b| {
        a.* = rnd.floatNorm(f32) * 3;
        b.* = rnd.floatNorm(f32);
    }
    var bufs: [2][3]hal.DevPtr = undefined; // per way: values, codes, scales
    for (&bufs) |*b| b.* = .{ try gpu.allocF32(n), try gpu.allocF32(n / 4), try gpu.allocF32(n / 64) };
    defer for (bufs) |b| for (b) |p| gpu.freeDev(p);
    const du = try gpu.allocF32(n);
    defer gpu.freeDev(du);
    try gpu.put(du, &u);
    const warps = [3]u32{ (n / 64 + 7) / 8, 1, 1 }; // a warp per 64
    const each = [3]u32{ (n + 255) / 256, 1, 1 };
    for ([_]bool{ false, true }) |silu| {
        for (bufs, 0..) |b, way| {
            try gpu.put(b[0], &x);
            var v = b[0];
            var q = b[1];
            var s = b[2];
            var pu = du;
            var cnt: u32 = n;
            var inv_hc: f32 = 0.25;
            if (way == 0) { // fused
                var pr = [_]?*anyopaque{ &v, &q, &s, &cnt, &inv_hc };
                var ps = [_]?*anyopaque{ &v, &pu, &q, &s, &cnt };
                if (silu) try gpu.launch(try gpu.func("k_silu_mul_q"), warps, .{ 256, 1, 1 }, 0, &ps) else try gpu.launch(try gpu.func("k_rank_act_q"), warps, .{ 256, 1, 1 }, 0, &pr);
            } else {
                var pr = [_]?*anyopaque{ &v, &cnt, &inv_hc };
                var ps = [_]?*anyopaque{ &v, &pu, &cnt };
                if (silu) try gpu.launch(try gpu.func("k_silu_mul"), each, .{ 256, 1, 1 }, 0, &ps) else try gpu.launch(try gpu.func("k_rank_act"), each, .{ 256, 1, 1 }, 0, &pr);
                var pq = [_]?*anyopaque{ &v, &q, &s, &cnt };
                try gpu.launch(try gpu.func("k_quant_x"), warps, .{ 256, 1, 1 }, 0, &pq);
            }
        }
        var got: [2][3][]f32 = undefined;
        for (&got, bufs) |*g, b| for (g, b, [_]usize{ n, n / 4, n / 64 }) |*o, p, len| {
            o.* = try testing.allocator.alloc(f32, len);
            try gpu.get(o.*, p);
        };
        defer for (got) |g| for (g) |o| testing.allocator.free(o);
        for (0..3) |i| try testing.expectEqualSlices(u32, @ptrCast(got[1][i]), @ptrCast(got[0][i]));
    }
    try testing.expect(!gpu.failed);
}

test "k_hc_up_mix equals k_rank_act_q, mvs_q8q8_256_16 and k_mix_q, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal) return @import("../testkit.zig").skip("CUDA/Vulkan only", .{});
    const H = 2048;
    const rb = 272; // 256 int8, 4 f16 scales, padding
    var prng = std.Random.DefaultPrng.init(0x4c5e);
    const rnd = prng.random();
    const wb = try testing.allocator.alignedAlloc(u8, .@"16", 4 * H * rb);
    defer testing.allocator.free(wb);
    for (0..4 * H) |r| {
        const row = wb[r * rb ..][0..rb];
        for (row[0..256]) |*b| b.* = rnd.int(u8);
        for (0..4) |g| std.mem.writeInt(u16, row[256 + 2 * g ..][0..2], @bitCast(@as(f16, @floatCast(0.0004 + 0.0001 * rnd.float(f32)))), .little);
        @memset(row[264..], 0);
    }
    var rank: [260]f32 = undefined;
    for (&rank) |*v| v.* = rnd.floatNorm(f32) * 20;
    const normed = try testing.allocator.alloc(f32, 4 * H);
    defer testing.allocator.free(normed);
    for (normed) |*v| v.* = rnd.floatNorm(f32);
    const dw = try gpu.allocF32(wb.len / 4);
    const dr = try gpu.allocF32(260);
    const dn = try gpu.allocF32(4 * H);
    const dg = try gpu.allocF32(4 * H);
    defer for ([_]hal.DevPtr{ dw, dr, dn, dg }) |p| gpu.freeDev(p);
    try gpu.put(dw, @as([*]const f32, @ptrCast(wb.ptr))[0 .. wb.len / 4]);
    try gpu.put(dn, normed);
    var outs: [2][3]hal.DevPtr = undefined; // per way: out, codes, scales
    for (&outs) |*b| b.* = .{ try gpu.allocF32(H), try gpu.allocF32(H / 4), try gpu.allocF32(H / 64) };
    defer for (outs) |b| for (b) |p| gpu.freeDev(p);
    const rq = [2]hal.DevPtr{ try gpu.allocF32(256 / 4), try gpu.allocF32(256 / 64) };
    defer for (rq) |p| gpu.freeDev(p);
    var inv_hc: f32 = 0.25;
    var pw = dw;
    var pr = dr;
    var pn = dn;
    var pg = dg;
    { // apart (k_rank_act_q rewrites the rank's floats)
        try gpu.put(dr, &rank);
        var nr: u32 = 256;
        var q = rq[0];
        var s = rq[1];
        var p1 = [_]?*anyopaque{ &pr, &q, &s, &nr, &inv_hc };
        try gpu.launch(try gpu.func("k_rank_act_q"), .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var rows: u32 = 4 * H;
        if (hal.vulkan()) {
            var cols: u32 = 256;
            var p2 = [_]?*anyopaque{ &pw, &q, &s, &pg, &rows, &cols };
            try gpu.launch(try gpu.func("mv_warp_q8q8"), .{ (rows + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
        } else {
            var p2 = [_]?*anyopaque{ &pw, &q, &s, &pg, &rows };
            try gpu.launch(try gpu.func("mvs_q8q8_256_16"), .{ 4 * H * 16 / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
        }
        var o = outs[0][0];
        var oq = outs[0][1];
        var os = outs[0][2];
        var hh: u32 = H;
        var hc: u32 = 4;
        var p3 = [_]?*anyopaque{ &pn, &pg, &o, &oq, &os, &hh, &hc };
        try gpu.launch(try gpu.func("k_mix_q"), .{ (H / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p3);
    }
    { // fused (128-block k_hc_up_mix4 across 2 back-to-back launches to verify counter reset)
        try gpu.ensureHcumCnt(H / 64);
        var o = outs[1][0];
        var oq = outs[1][1];
        var os = outs[1][2];
        var pc = gpu.hcum_cnt;
        var hh: u32 = H;
        for (0..2) |_| {
            try gpu.put(dr, &rank);
            var p = [_]?*anyopaque{ &pw, &pr, &pn, &o, &oq, &os, &pc, &hh, &inv_hc };
            try gpu.launch(try gpu.func("k_hc_up_mix4"), .{ H / 16, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
        }
    }
    var got: [2][3][]f32 = undefined;
    for (&got, outs) |*g, b| for (g, b, [_]usize{ H, H / 4, H / 64 }) |*o, p, len| {
        o.* = try testing.allocator.alloc(f32, len);
        try gpu.get(o.*, p);
    };
    defer for (got) |g| for (g) |o| testing.allocator.free(o);
    if (hal.vulkan()) {
        for (got[0][0], got[1][0]) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
        for (got[0][2], got[1][2]) |a, b| try testing.expectApproxEqAbs(a, b, 1e-6);
        const qa: []const i8 = @ptrCast(got[0][1]);
        const qb: []const i8 = @ptrCast(got[1][1]);
        for (qa, qb) |a, b| try testing.expect(@abs(@as(i16, a) - @as(i16, b)) <= 1);
    } else {
        for (0..3) |i| try testing.expectEqualSlices(u32, @ptrCast(got[0][i]), @ptrCast(got[1][i]));
    }
    try testing.expect(!gpu.failed);
}

test "k_hc_up_mix equals k_hc_up_mix_ref bit for bit (seeds, magnitudes); timing" {
    var gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return @import("../testkit.zig").skip("CUDA only (mv_spec.cuh)", .{});
    const H = 2048;
    const rb = 272; // 256 int8, 4 f16 scales, padding
    const Case = struct { seed: u64, rank_scale: f32, norm_scale: f32, inv_hc: f32 };
    const cases = [_]Case{
        .{ .seed = 0x4c5e, .rank_scale = 20, .norm_scale = 1, .inv_hc = 0.25 },
        .{ .seed = 0x1234, .rank_scale = 0.001, .norm_scale = 0.001, .inv_hc = 0.25 },
        .{ .seed = 0x9999, .rank_scale = 1e4, .norm_scale = 100, .inv_hc = 0.25 },
        .{ .seed = 0x777, .rank_scale = 0, .norm_scale = 3, .inv_hc = 0.25 }, // zero rank: quantizer m == 0
        .{ .seed = 0x4242, .rank_scale = 3, .norm_scale = 0, .inv_hc = 0.25 }, // zero normed: mixed output 0
        .{ .seed = 0x5150, .rank_scale = 2, .norm_scale = 1, .inv_hc = 1.0 },
        .{ .seed = 0x5151, .rank_scale = 2, .norm_scale = 1, .inv_hc = 0.1 },
    };
    const dw = try gpu.allocF32(4 * H * rb / 4);
    const dr = try gpu.allocF32(256);
    const dn = try gpu.allocF32(4 * H);
    defer for ([_]hal.DevPtr{ dw, dr, dn }) |p| gpu.freeDev(p);
    var outs: [2][3]hal.DevPtr = undefined; // per way: out, codes, scales
    for (&outs) |*b| b.* = .{ try gpu.allocF32(H), try gpu.allocF32(H / 4), try gpu.allocF32(H / 64) };
    defer for (outs) |b| for (b) |p| gpu.freeDev(p);
    var got: [2][3][]f32 = undefined;
    for (&got, outs) |*g, b| for (g, b, [_]usize{ H, H / 4, H / 64 }) |*o, p, len| {
        _ = p;
        o.* = try testing.allocator.alloc(f32, len);
    };
    defer for (got) |g| for (g) |o| testing.allocator.free(o);
    const wb = try testing.allocator.alignedAlloc(u8, .@"16", 4 * H * rb);
    defer testing.allocator.free(wb);
    var rank: [256]f32 = undefined;
    const normed = try testing.allocator.alloc(f32, 4 * H);
    defer testing.allocator.free(normed);
    for (cases) |c| {
        var prng = std.Random.DefaultPrng.init(c.seed);
        const rnd = prng.random();
        for (0..4 * H) |r| {
            const row = wb[r * rb ..][0..rb];
            for (row[0..256]) |*b| b.* = rnd.int(u8);
            for (0..4) |g| std.mem.writeInt(u16, row[256 + 2 * g ..][0..2], @bitCast(@as(f16, @floatCast(0.0004 + 0.0001 * rnd.float(f32)))), .little);
            @memset(row[264..], 0);
        }
        for (&rank) |*v| v.* = rnd.floatNorm(f32) * c.rank_scale;
        for (normed) |*v| v.* = rnd.floatNorm(f32) * c.norm_scale;
        try gpu.put(dw, @as([*]const f32, @ptrCast(wb.ptr))[0 .. wb.len / 4]);
        try gpu.put(dr, &rank);
        try gpu.put(dn, normed);
        var pw = dw;
        var pr = dr;
        var pn = dn;
        var hh: u32 = H;
        var inv = c.inv_hc;
        for ([_]u8{ 0, 1 }) |way| {
            var o = outs[way][0];
            var oq = outs[way][1];
            var os = outs[way][2];
            var p = [_]?*anyopaque{ &pw, &pr, &pn, &o, &oq, &os, &hh, &inv };
            const f = if (way == 0) try gpu.func("k_hc_up_mix_ref") else try gpu.func("k_hc_up_mix");
            try gpu.launch(f, .{ H / 64, 1, 1 }, .{ if (way == 0) @as(u32, 1024) else 512, 1, 1 }, 0, &p);
        }
        for (&got, outs) |*g, b| for (g, b) |*o, p| try gpu.get(o.*, p);
        for (0..3) |i| try testing.expectEqualSlices(u32, @ptrCast(got[0][i]), @ptrCast(got[1][i]));
    }
    try testing.expect(!gpu.failed);
    { // timing: 1000 launches each, same buffers (the last case's inputs)
        var pw = dw;
        var pr = dr;
        var pn = dn;
        var hh: u32 = H;
        var inv: f32 = 0.25;
        var mark: [1]f32 = undefined;
        const us = struct {
            fn run(g: *Gpu, f: hal.Func, blk: u32, p: []?*anyopaque, reps: usize, mk: *[1]f32, mp: hal.DevPtr) !f64 {
                try g.launch(f, .{ H / 64, 1, 1 }, .{ blk, 1, 1 }, 0, p);
                try g.get(mk, mp); // waits for the warm-up run
                const t0 = Gpu.now();
                for (0..reps) |_| try g.launch(f, .{ H / 64, 1, 1 }, .{ blk, 1, 1 }, 0, p);
                try g.get(mk, mp);
                return @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3 / @as(f64, @floatFromInt(reps));
            }
        }.run;
        var o0 = outs[0][0];
        var oq0 = outs[0][1];
        var os0 = outs[0][2];
        var p_ref = [_]?*anyopaque{ &pw, &pr, &pn, &o0, &oq0, &os0, &hh, &inv };
        var o1 = outs[1][0];
        var oq1 = outs[1][1];
        var os1 = outs[1][2];
        var p_new = [_]?*anyopaque{ &pw, &pr, &pn, &o1, &oq1, &os1, &hh, &inv };
        const t_ref = try us(gpu, try gpu.func("k_hc_up_mix_ref"), 1024, &p_ref, 1000, &mark, outs[0][0]);
        const t_new = try us(gpu, try gpu.func("k_hc_up_mix"), 512, &p_new, 1000, &mark, outs[0][0]);
        std.debug.print("k_hc_up_mix timing (H=2048, 1000 launches): ref {d:.2} us, new {d:.2} us\n", .{ t_ref, t_new });
    }
    try testing.expect(!gpu.failed);
}

test "k_mv_silu_q8_512 equals k_silu_mul_q then mvs_q8q8_512_32, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return @import("../testkit.zig").skip("CUDA only (mv_spec.cuh)", .{});
    const rows = 2048;
    const rb = 528; // 512 int8, 8 f16 scales
    var prng = std.Random.DefaultPrng.init(0x511);
    const rnd = prng.random();
    const wb = try testing.allocator.alignedAlloc(u8, .@"16", rows * rb);
    defer testing.allocator.free(wb);
    for (0..rows) |r| {
        const row = wb[r * rb ..][0..rb];
        for (row[0..512]) |*b| b.* = rnd.int(u8);
        for (0..8) |g| std.mem.writeInt(u16, row[512 + 2 * g ..][0..2], @bitCast(@as(f16, @floatCast(0.0004 + 0.0001 * rnd.float(f32)))), .little);
    }
    var g: [512]f32 = undefined;
    var u: [512]f32 = undefined;
    for (&g, &u) |*a, *b| {
        a.* = rnd.floatNorm(f32) * 3;
        b.* = rnd.floatNorm(f32);
    }
    const dw = try gpu.allocF32(wb.len / 4);
    const dg = try gpu.allocF32(512);
    const du = try gpu.allocF32(512);
    const dq = try gpu.allocF32(512 / 4);
    const ds = try gpu.allocF32(512 / 64);
    const y = [2]hal.DevPtr{ try gpu.allocF32(rows), try gpu.allocF32(rows) };
    defer for ([_]hal.DevPtr{ dw, dg, du, dq, ds, y[0], y[1] }) |p| gpu.freeDev(p);
    try gpu.put(dw, @as([*]const f32, @ptrCast(wb.ptr))[0 .. wb.len / 4]);
    try gpu.put(du, &u);
    var pw = dw;
    var pg = dg;
    var pu = du;
    var pq = dq;
    var ps = ds;
    var nn: u32 = 512;
    var nr: u32 = rows;
    { // apart (k_silu_mul_q rewrites g)
        try gpu.put(dg, &g);
        var p1 = [_]?*anyopaque{ &pg, &pu, &pq, &ps, &nn };
        try gpu.launch(try gpu.func("k_silu_mul_q"), .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var py = y[0];
        var p2 = [_]?*anyopaque{ &pw, &pq, &ps, &py, &nr };
        try gpu.launch(try gpu.func("mvs_q8q8_512_32"), .{ rows * 32 / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
    }
    { // fused (r1 and r2 both bit-exact)
        try gpu.put(dg, &g);
        var py = y[1];
        var p = [_]?*anyopaque{ &pw, &pg, &pu, &py, &nr };
        try gpu.launch(try gpu.func("k_mv_silu_q8_512_r2"), .{ rows / 16, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
    var got: [2][]f32 = undefined;
    for (&got, y) |*o, p| {
        o.* = try testing.allocator.alloc(f32, rows);
        try gpu.get(o.*, p);
    }
    defer for (got) |o| testing.allocator.free(o);
    try testing.expectEqualSlices(u32, @ptrCast(got[0]), @ptrCast(got[1]));
    try testing.expect(!gpu.failed);
}

test "k_mix_qn equals k_mix then k_quant_x over n tokens, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal) return error.SkipZigTest; // (no Metal twin)
    const H = 2048;
    const hc = 4;
    const T = 16;
    var prng = std.Random.DefaultPrng.init(0x313);
    const rnd = prng.random();
    const a = testing.allocator;
    const ng = try a.alloc(f32, 2 * T * hc * H); // normed, then gate
    defer a.free(ng);
    for (ng) |*v| v.* = rnd.floatNorm(f32) * 2;
    const dng = try gpu.allocF32(ng.len);
    defer gpu.freeDev(dng);
    try gpu.put(dng, ng);
    var bufs: [2][3]hal.DevPtr = undefined; // per way: values, codes, scales
    for (&bufs) |*b| b.* = .{ try gpu.allocF32(T * H), try gpu.allocF32(T * H / 4), try gpu.allocF32(T * H / 64) };
    defer for (bufs) |b| for (b) |p| gpu.freeDev(p);
    for ([_]u32{ 2, 3, T }) |nt| {
        for (bufs, 0..) |b, way| {
            var pn = dng;
            var pg = dng + 4 * T * hc * H;
            var o = b[0];
            var q = b[1];
            var s = b[2];
            var hh: u32 = H;
            var hcc: u32 = hc;
            var nn = nt;
            if (way == 0) {
                var p = [_]?*anyopaque{ &pn, &pg, &o, &q, &s, &hh, &hcc, &nn };
                try gpu.launch(try gpu.func("k_mix_qn"), .{ (H * nt / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
            } else {
                var p = [_]?*anyopaque{ &pn, &pg, &o, &hh, &hcc, &nn };
                try gpu.launch(try gpu.func("k_mix"), .{ (H * nt + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
                var cnt: u32 = H * nt;
                var pq = [_]?*anyopaque{ &o, &q, &s, &cnt };
                try gpu.launch(try gpu.func("k_quant_x"), .{ (H * nt / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &pq);
            }
        }
        var got: [2][3][]f32 = undefined;
        for (&got, bufs) |*g, b| for (g, b, [_]usize{ nt * H, nt * H / 4, nt * H / 64 }) |*o, p, len| {
            o.* = try a.alloc(f32, len);
            try gpu.get(o.*, p);
        };
        defer for (got) |g| for (g) |o| a.free(o);
        for (0..3) |i| try testing.expectEqualSlices(u32, @ptrCast(got[1][i]), @ptrCast(got[0][i]));
    }
    try testing.expect(!gpu.failed);
}

// R75 review (3b54aeb5/4cbf61b5): new fused kernels get unfused oracles at real-model shapes.
const gz = @import("gpu.zig");
const Mat = @import("mat.zig").Mat;
const q8RowBytes = @import("mat.zig").q8RowBytes;

fn rndF32(rnd: std.Random, out: []f32, scale: f32) void {
    for (out) |*v| v.* = rnd.floatNorm(f32) * scale;
}

fn expectCloseTol(a: []const f32, b: []const f32, tol: f32) !void {
    try testing.expectEqual(a.len, b.len);
    var worst: f32 = 0;
    var wi: usize = 0;
    for (a, b, 0..) |x, y, i| {
        const d = @abs(x - y);
        if (d > worst) {
            worst = d;
            wi = i;
        }
    }
    std.debug.print("r75 oracle maxdiff {e} at {d} (tol {e})\n", .{ worst, wi, tol });
    for (a, b) |x, y| try testing.expect(@abs(x - y) <= tol * @max(1.0, @abs(y)));
}

test "r75: k_mv_silu_q6_512_r2 equals unfused silu+matvec at 2048x512" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA only", .{});
    const aa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(aa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7531);
    const rnd = prng.random();
    const rows = 2048;
    const cols = 512;
    const g = try a.alloc(f32, cols);
    const u = try a.alloc(f32, cols);
    rndF32(rnd, g, 3);
    rndF32(rnd, u, 1);
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(rnd.floatNorm(f32) * 0.3);
    const m6: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    const rb6 = gz.q6gRowBytes(cols, 64);
    const rb8 = q8RowBytes(cols);
    const buf8 = try a.alloc(u8, rows * rb8);
    @memset(buf8, 0);
    const frow = try a.alloc(f32, cols);
    const codes = try a.alloc(i8, cols);
    for (0..rows) |r| {
        m6.row(r, frow);
        const row6 = try a.alloc(u8, rb6);
        defer a.free(row6);
        gz.quantRowQ6G(frow, row6, 64);
        gz.unpackQ6(row6, codes);
        const d8 = buf8[r * rb8 ..][0..rb8];
        for (codes, d8[0..cols]) |c, *b| b.* = @bitCast(c);
        @memcpy(d8[cols..][0 .. 2 * (cols / 64)], row6[cols / 4 * 3 ..][0 .. 2 * (cols / 64)]);
    }
    const m8: Mat = .{ .enc = .q8r64, .rows = rows, .cols = cols, .data = buf8 };
    try gpu.uploadQ6(m6);
    try gpu.uploadQ8(m8);
    defer gpu.drop(m6);
    defer gpu.drop(m8);
    gpu.act8 = true;
    const dg = try gpu.allocF32(cols);
    const du = try gpu.allocF32(cols);
    defer gpu.freeDev(dg);
    defer gpu.freeDev(du);
    try gpu.put(du, u);
    const y6 = try gpu.allocF32(rows);
    const y8 = try gpu.allocF32(rows);
    defer gpu.freeDev(y6);
    defer gpu.freeDev(y8);
    {
        try gpu.put(dg, g);
        const dq = try gpu.allocF32(cols / 4);
        const ds = try gpu.allocF32(cols / 64);
        defer gpu.freeDev(dq);
        defer gpu.freeDev(ds);
        var pg = dg;
        var pu = du;
        var pq = dq;
        var ps = ds;
        var nn: u32 = cols;
        var p1 = [_]?*anyopaque{ &pg, &pu, &pq, &ps, &nn };
        try gpu.launch(try gpu.func("k_silu_mul_q"), .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var pw = gpu.find(m8).?;
        var py = y8;
        var nr: u32 = rows;
        var p2 = [_]?*anyopaque{ &pw, &pq, &ps, &py, &nr };
        try gpu.launch(try gpu.func("mvs_q8q8_512_32"), .{ rows * 32 / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
    }
    {
        try gpu.put(dg, g);
        var pw = gpu.find(m6).?;
        var pg = dg;
        var pu = du;
        var py = y6;
        var nr: u32 = rows;
        var p = [_]?*anyopaque{ &pw, &pg, &pu, &py, &nr };
        try gpu.launch(try gpu.func("k_mv_silu_q6_512_r2"), .{ rows / 16, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
    const host6 = try a.alloc(f32, rows);
    const host8 = try a.alloc(f32, rows);
    try gpu.get(host6, y6);
    try gpu.get(host8, y8);
    try testing.expect(host8[rows - 1] != 0);
    try expectCloseTol(host6, host8, 1e-4);
    try testing.expect(!gpu.failed);
}

test "r75: k_mv_silu_q4_512_r2 equals unfused silu+matvec at 2048x512" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA only", .{});
    const aa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(aa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7535);
    const rnd = prng.random();
    const rows = 2048;
    const cols = 512;
    const g = try a.alloc(f32, cols);
    const u = try a.alloc(f32, cols);
    rndF32(rnd, g, 3);
    rndF32(rnd, u, 1);
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(rnd.floatNorm(f32) * 0.3);
    const m4: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    const rb4 = gz.q4gRowBytes(cols, 64);
    const rb8 = q8RowBytes(cols);
    const buf8 = try a.alloc(u8, rows * rb8);
    @memset(buf8, 0);
    const frow = try a.alloc(f32, cols);
    for (0..rows) |r| {
        m4.row(r, frow);
        const row4 = try a.alloc(u8, rb4);
        defer a.free(row4);
        gz.quantRowQ4G(frow, row4, 64);
        const dst = buf8[r * rb8 ..][0..rb8];
        var j: usize = 0;
        while (j < cols) : (j += 8) {
            for (0..4) |k| {
                const byte = row4[j / 2 + k];
                dst[j + k] = @bitCast(@as(i8, @intCast(@as(i32, byte & 15) - 8)));
                dst[j + k + 4] = @bitCast(@as(i8, @intCast(@as(i32, byte >> 4) - 8)));
            }
        }
        @memcpy(dst[cols..][0 .. 2 * (cols / 64)], row4[cols / 2 .. cols / 2 + 2 * (cols / 64)]);
    }
    const m8: Mat = .{ .enc = .q8r64, .rows = rows, .cols = cols, .data = buf8 };
    try gpu.uploadQ4(m4);
    try gpu.uploadQ8(m8);
    defer gpu.drop(m4);
    defer gpu.drop(m8);
    gpu.act8 = true;
    const dg = try gpu.allocF32(cols);
    const du = try gpu.allocF32(cols);
    defer gpu.freeDev(dg);
    defer gpu.freeDev(du);
    try gpu.put(du, u);
    const y4 = try gpu.allocF32(rows);
    const y8 = try gpu.allocF32(rows);
    defer gpu.freeDev(y4);
    defer gpu.freeDev(y8);
    {
        try gpu.put(dg, g);
        const dq = try gpu.allocF32(cols / 4);
        const ds = try gpu.allocF32(cols / 64);
        defer gpu.freeDev(dq);
        defer gpu.freeDev(ds);
        var pg = dg;
        var pu = du;
        var pq = dq;
        var ps = ds;
        var nn: u32 = cols;
        var p1 = [_]?*anyopaque{ &pg, &pu, &pq, &ps, &nn };
        try gpu.launch(try gpu.func("k_silu_mul_q"), .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var pw = gpu.find(m8).?;
        var py = y8;
        var nr: u32 = rows;
        var p2 = [_]?*anyopaque{ &pw, &pq, &ps, &py, &nr };
        try gpu.launch(try gpu.func("mvs_q8q8_512_32"), .{ rows * 32 / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
    }
    {
        try gpu.put(dg, g);
        var pw = gpu.find(m4).?;
        var pg = dg;
        var pu = du;
        var py = y4;
        var nr: u32 = rows;
        var p = [_]?*anyopaque{ &pw, &pg, &pu, &py, &nr };
        try gpu.launch(try gpu.func("k_mv_silu_q4_512_r2"), .{ rows / 16, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
    const host4 = try a.alloc(f32, rows);
    const host8 = try a.alloc(f32, rows);
    try gpu.get(host4, y4);
    try gpu.get(host8, y8);
    try testing.expect(host8[rows - 1] != 0);
    try expectCloseTol(host4, host8, 1e-4);
    try testing.expect(!gpu.failed);
}

test "r75: k_hc_up_mix4_q6 equals q6-unpacked k_hc_up_mix4 at H=2048" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA only", .{});
    const aa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(aa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7532);
    const rnd = prng.random();
    const H = 2048;
    const cols = 256;
    const rows = 4 * H;
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(rnd.floatNorm(f32) * 0.3);
    const m6: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    const rb6 = gz.q6gRowBytes(cols, 64);
    const rb8g = Gpu.q8gRowBytes(cols, 6);
    const buf8 = try a.alloc(u8, rows * rb8g);
    @memset(buf8, 0);
    const frow = try a.alloc(f32, cols);
    const codes = try a.alloc(i8, cols);
    for (0..rows) |r| {
        m6.row(r, frow);
        const row6 = try a.alloc(u8, rb6);
        defer a.free(row6);
        gz.quantRowQ6G(frow, row6, 64);
        gz.unpackQ6(row6, codes);
        const d8 = buf8[r * rb8g ..][0..rb8g];
        for (codes, d8[0..cols]) |c, *b| b.* = @bitCast(c);
        @memcpy(d8[cols..][0 .. 2 * (cols / 64)], row6[cols / 4 * 3 ..][0 .. 2 * (cols / 64)]);
    }
    const m8: Mat = .{ .enc = .q8r64, .rows = rows, .cols = cols, .data = buf8 };
    try gpu.uploadQ6(m6);
    try gpu.uploadQ8(m8);
    defer gpu.drop(m6);
    defer gpu.drop(m8);
    gpu.act8 = true;
    const rank = try a.alloc(f32, 256);
    const normed = try a.alloc(f32, 4 * H);
    rndF32(rnd, rank, 20);
    rndF32(rnd, normed, 1);
    const dr = try gpu.allocF32(256);
    const dn = try gpu.allocF32(4 * H);
    defer gpu.freeDev(dr);
    defer gpu.freeDev(dn);
    try gpu.put(dn, normed);
    var outs: [2][3]hal.DevPtr = undefined;
    for (&outs) |*o| o.* = .{ try gpu.allocF32(H), try gpu.allocF32(H / 4), try gpu.allocF32(H / 64) };
    defer for (outs) |o| for (o) |p| gpu.freeDev(p);
    try gpu.ensureHcumCnt(H / 64);
    var inv_hc: f32 = 0.25;
    var hh: u32 = H;
    {
        try gpu.put(dr, rank);
        var pw = gpu.find(m8).?;
        var pr = dr;
        var pn = dn;
        var o = outs[0][0];
        var oq = outs[0][1];
        var os = outs[0][2];
        var pc = gpu.hcum_cnt;
        var p = [_]?*anyopaque{ &pw, &pr, &pn, &o, &oq, &os, &pc, &hh, &inv_hc };
        try gpu.launch(try gpu.func("k_hc_up_mix4"), .{ H / 16, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
    {
        try gpu.put(dr, rank);
        var pw = gpu.find(m6).?;
        var pr = dr;
        var pn = dn;
        var o = outs[1][0];
        var oq = outs[1][1];
        var os = outs[1][2];
        var pc = gpu.hcum_cnt;
        var p = [_]?*anyopaque{ &pw, &pr, &pn, &o, &oq, &os, &pc, &hh, &inv_hc };
        try gpu.launch(try gpu.func("k_hc_up_mix4_q6"), .{ H / 16, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
    var got: [2][3][]f32 = undefined;
    for (&got, outs) |*g, o| for (g, o, [_]usize{ H, H / 4, H / 64 }) |*x, p, len| {
        x.* = try a.alloc(f32, len);
        try gpu.get(x.*, p);
    };
    defer for (got) |g| for (g) |o| a.free(o);
    try testing.expect(got[0][0][H - 1] != 0);
    try expectCloseTol(got[1][0], got[0][0], 1e-6);
    try expectCloseTol(got[0][0], got[1][0], 1e-6);
    const fb0: []const f32 = got[0][0];
    const fb1: []const f32 = got[1][0];
    _ = fb0;
    _ = fb1;
    try testing.expect(!gpu.failed);
}

test "r75: mm_q4q8_tc80(s) equals unpacked mm_q8q8_tc80 at odd shapes" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA only", .{});
    const tc0 = (try gpu.func80("mm_q4q8_tc80")) orelse return @import("../testkit.zig").skip("sm80 only", .{});
    const tc1 = (try gpu.func80("mm_q4q8_tc80s")) orelse return @import("../testkit.zig").skip("sm80 only", .{});
    const aa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(aa);
    defer arena.deinit();
    const a = arena.allocator();
    gpu.act8 = true;
    const cols = 512;
    const rb4 = gz.q4gRowBytes(cols, 64);
    const rb8 = q8RowBytes(cols);
    const shapes = [_][3]usize{ .{ 1024, 64, 1 }, .{ 1001, 128, 0 }, .{ 63, 100, 0 }, .{ 1, 64, 0 } };
    for (shapes) |sh| {
        const rows = sh[0];
        const ntok = sh[1];
        const want80 = sh[2] == 1;
        var prng = std.Random.DefaultPrng.init(0x7533 + rows);
        const rnd = prng.random();
        const raw = try a.alloc(u16, rows * cols);
        for (raw) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(rnd.floatNorm(f32) * 0.3);
        const m4: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        const buf8 = try a.alloc(u8, rows * rb8);
        @memset(buf8, 0);
        const frow = try a.alloc(f32, cols);
        for (0..rows) |r| {
            m4.row(r, frow);
            const row4 = try a.alloc(u8, rb4);
            defer a.free(row4);
            gz.quantRowQ4G(frow, row4, 64);
            const dst = buf8[r * rb8 ..][0..rb8];
            var j: usize = 0;
            while (j < cols) : (j += 8) {
                for (0..4) |k| {
                    const byte = row4[j / 2 + k];
                    dst[j + k] = @bitCast(@as(i8, @intCast(@as(i32, byte & 15) - 8)));
                    dst[j + k + 4] = @bitCast(@as(i8, @intCast(@as(i32, byte >> 4) - 8)));
                }
            }
            @memcpy(dst[cols..][0 .. 2 * (cols / 64)], row4[cols / 2 .. cols / 2 + 2 * (cols / 64)]);
        }
        const m8: Mat = .{ .enc = .q8r64, .rows = rows, .cols = cols, .data = buf8 };
        defer gpu.drop(m4);
        defer gpu.drop(m8);
        try gpu.uploadQ4(m4);
        try gpu.uploadQ8(m8);
        const xh = try a.alloc(f32, ntok * cols);
        for (xh) |*v| v.* = rnd.floatNorm(f32);
        const dx = try gpu.allocF32(ntok * cols);
        defer gpu.freeDev(dx);
        try gpu.put(dx, xh);
        const q = (try gpu.rowsQ(dx, cols, ntok)).?;
        { // rowsQ only allocates bq/bs; run the quantize launch mmDev would (k_quant_x on dx)
            var px = dx;
            var pqx = q.xq;
            var psx = q.xs;
            var flat: u32 = @intCast(ntok * cols);
            var pqxl = [_]?*anyopaque{ &px, &pqx, &psx, &flat };
            try gpu.launch(try gpu.func("k_quant_x"), .{ @intCast((ntok * cols / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &pqxl);
        }
        const dy4 = try gpu.allocF32(ntok * rows);
        const dy8 = try gpu.allocF32(ntok * rows);
        defer gpu.freeDev(dy4);
        defer gpu.freeDev(dy8);
        const bm: u32 = if (want80) 128 else 64;
        var qq = q.xq;
        var qs = q.xs;
        var rr: u32 = @intCast(rows);
        var cc: u32 = @intCast(cols);
        var nn: u32 = @intCast(ntok);
        {
            const dw8 = try gpu.allocF32(rows * rb8 / 4);
            defer gpu.freeDev(dw8);
            var ps4 = gpu.find(m4).?;
            var pd8 = dw8;
            var pu = [_]?*anyopaque{ &ps4, &pd8, &rr, &cc };
            try gpu.launch(try gpu.func("k_q4_unpack"), .{ rr, 1, 1 }, .{ 256, 1, 1 }, 0, &pu);
            var pw8 = dw8;
            var py8 = dy8;
            var p8 = [_]?*anyopaque{ &pw8, &qq, &qs, &py8, &rr, &cc, &nn };
            const f = if (want80) (try gpu.func80("mm_q8q8_tc80")).? else (try gpu.func80("mm_q8q8_tc80s")).?;
            try gpu.launch(f, .{ (rr + bm - 1) / bm * ((nn + 127) / 128), 1, 1 }, .{ 256, 1, 1 }, 0, &p8);
        }
        {
            var pw4 = gpu.find(m4).?;
            var py4 = dy4;
            var p4 = [_]?*anyopaque{ &pw4, &qq, &qs, &py4, &rr, &cc, &nn };
            const f = if (want80) tc0 else tc1;
            try gpu.launch(f, .{ (rr + bm - 1) / bm * ((nn + 127) / 128), 1, 1 }, .{ 256, 1, 1 }, 0, &p4);
        }
        const h4 = try a.alloc(f32, ntok * rows);
        const h8 = try a.alloc(f32, ntok * rows);
        defer a.free(h4);
        defer a.free(h8);
        try gpu.get(h4, dy4);
        try gpu.get(h8, dy8);
        std.debug.print("r75 q4tc diag rows={d} tok={d} h8first={e} h8last={e} h4first={e} h4last={e} failed={}\n", .{ rows, ntok, h8[0], h8[h8.len - 1], h4[0], h4[h4.len - 1], gpu.failed });
        try testing.expect(h8[ntok * rows - 1] != 0);
        std.debug.print("r75 q4tc rows={d} n={d} want80={} first=({e},{e}) last=({e},{e})\n", .{ rows, ntok, want80, h4[0], h8[0], h4[h4.len - 1], h8[h8.len - 1] });
        try expectCloseTol(h4, h8, 1e-4);
    }
    try testing.expect(!gpu.failed);
}

test "r75: k_inject_rms_q4 equals k_inject_rms_q at H=2048" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA only", .{});
    const aa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(aa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7534);
    const rnd = prng.random();
    const H = 2048;
    const hc = 4;
    const T = 1;
    const streams0 = try a.alloc(f32, T * H * hc);
    const y = try a.alloc(f32, T * H);
    const shy = try a.alloc(f32, T * H);
    const scale = try a.alloc(f32, T);
    const inj = try a.alloc(f32, T * hc);
    const w = try a.alloc(f32, H * hc);
    rndF32(rnd, streams0, 2);
    rndF32(rnd, y, 1);
    rndF32(rnd, shy, 1);
    rndF32(rnd, scale, 1);
    rndF32(rnd, inj, 1);
    rndF32(rnd, w, 1);
    const dy = try gpu.allocF32(T * H);
    const dshy = try gpu.allocF32(T * H);
    const dsc = try gpu.allocF32(T);
    const dinj = try gpu.allocF32(T * hc);
    const dw = try gpu.allocF32(H * hc);
    defer gpu.freeDev(dy);
    defer gpu.freeDev(dshy);
    defer gpu.freeDev(dsc);
    defer gpu.freeDev(dinj);
    defer gpu.freeDev(dw);
    try gpu.put(dy, y);
    try gpu.put(dshy, shy);
    try gpu.put(dsc, scale);
    try gpu.put(dinj, inj);
    try gpu.put(dw, w);
    var bufs: [2][4]hal.DevPtr = undefined;
    for (&bufs) |*b| b.* = .{ try gpu.allocF32(T * H * hc), try gpu.allocF32(T * H * hc), try gpu.allocF32(T * H * hc / 4), try gpu.allocF32(T * H * hc / 64) };
    defer for (bufs) |b| for (b) |p| gpu.freeDev(p);
    var eps: f32 = 1e-6;
    for (bufs, 0..) |b, way| {
        try gpu.put(b[0], streams0);
        var pstreams = b[0];
        var py = dy;
        var pshy = dshy;
        var psc = dsc;
        var pinj = dinj;
        var pw_ = dw;
        var po = b[1];
        var pq = b[2];
        var ps = b[3];
        var grp: u32 = H;
        var hcc: u32 = hc;
        if (way == 0) {
            var pp = [_]?*anyopaque{ &pstreams, &py, &pshy, &psc, &pinj, &pw_, &po, &pq, &ps, &grp, &hcc, &eps };
            try gpu.launch(try gpu.func("k_inject_rms_q"), .{ hc * T, 1, 1 }, .{ 1024, 1, 1 }, 0, &pp);
        } else {
            var pp = [_]?*anyopaque{ &pstreams, &py, &pshy, &psc, &pinj, &pw_, &po, &pq, &ps, &eps };
            try gpu.launch(try gpu.func("k_inject_rms_q4"), .{ T, 1, 1 }, .{ 256, 1, 1 }, 0, &pp);
        }
    }
    const want = try a.alloc(f32, T * H * hc);
    const got = try a.alloc(f32, T * H * hc);
    try gpu.get(want, bufs[0][1]);
    try gpu.get(got, bufs[1][1]);
    try expectCloseTol(got, want, 1e-4);
    const sw = try a.alloc(f32, T * H * hc);
    const sg = try a.alloc(f32, T * H * hc);
    try gpu.get(sw, bufs[0][0]);
    try gpu.get(sg, bufs[1][0]);
    try expectCloseTol(sg, sw, 1e-6);
    try testing.expect(!gpu.failed);
}

test "r75: mm_hc_up_mix_tc80 equals unfused rank+up+mix at H=2048, n=64/100" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA only", .{});
    const kf = (try gpu.func80("mm_hc_up_mix_tc80")) orelse return @import("../testkit.zig").skip("sm80 only", .{});
    gpu.act8 = true;
    const aa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(aa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7536);
    const rnd = prng.random();
    const H = 2048;
    const rows = 4 * H;
    const cols = 256;
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(rnd.floatNorm(f32) * 0.3);
    const mup: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    try gpu.uploadQ8(mup);
    defer gpu.drop(mup);
    const dw = gpu.find(mup).?;
    for ([_]usize{ 64, 100 }) |ntok| {
        const rank = try a.alloc(f32, ntok * cols);
        const normed = try a.alloc(f32, ntok * 4 * H); // arena-owned, freed with the arena
        rndF32(rnd, rank, 20);
        for (normed) |*v| v.* = rnd.floatNorm(f32);
        const dr = try gpu.allocF32(ntok * cols);
        const dn = try gpu.allocF32(ntok * 4 * H);
        defer gpu.freeDev(dr);
        defer gpu.freeDev(dn);
        try gpu.put(dn, normed);
        var outs: [2][3]hal.DevPtr = undefined;
        for (&outs) |*o| o.* = .{ try gpu.allocF32(ntok * H), try gluAlloc(gpu, ntok * H / 4), try gpu.allocF32(ntok * H / 64) };
        defer for (outs) |o| for (o) |p| gpu.freeDev(p);
        var inv_hc: f32 = 0.25;
        var hh: u32 = H;
        var nn: u32 = @intCast(ntok);
        { // oracle: exactly preAfterNorm's unfused path (k_rank_act_q, mmDev, k_mix_qn)
            try gpu.put(dr, rank);
            const rq = try gpu.allocF32(ntok * cols / 4);
            const rs = try gpu.allocF32(ntok * cols / 64);
            const dgate = try gpu.allocF32(ntok * 4 * H);
            defer gpu.freeDev(rq);
            defer gpu.freeDev(rs);
            defer gpu.freeDev(dgate);
            var pr = dr;
            var pq = rq;
            var ps = rs;
            var nr: u32 = @intCast(ntok * cols);
            var p1 = [_]?*anyopaque{ &pr, &pq, &ps, &nr, &inv_hc };
            try gpu.launch(try gpu.func("k_rank_act_q"), .{ @intCast((ntok * cols / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
            gpu.bq_pre = false;
            try gpu.mmDev(mup, ntok, dr, dgate); // (re-quantizes dr itself; same codes)
            var pg = dgate;
            var pn = dn;
            var o = outs[0][0];
            var oq = outs[0][1];
            var os = outs[0][2];
            var hc4: u32 = 4;
            var p3 = [_]?*anyopaque{ &pn, &pg, &o, &oq, &os, &hh, &hc4, &nn };
            try gpu.launch(try gpu.func("k_mix_qn"), .{ @intCast((H * ntok / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &p3);
        }
        { // new fused TC kernel (xq buffer: rowsQ would share bq; use a scratch alloc + 0 scales path with xq=null? kernel checks xq)
            try gpu.put(dr, rank);
            var pw = dw;
            var pr = dr;
            var pn = dn;
            var o = outs[1][0];
            var pq: hal.DevPtr = 0;
            var ps: hal.DevPtr = 0;
            var p = [_]?*anyopaque{ &pw, &pr, &pn, &o, &pq, &ps, &hh, &nn, &inv_hc };
            try gpu.launch(kf, .{ @intCast((H / 64) * ((ntok + 63) / 64)), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
        }
        const h0 = try a.alloc(f32, ntok * H);
        const h1 = try a.alloc(f32, ntok * H);
        defer a.free(h0);
        defer a.free(h1);
        try gpu.get(h0, outs[0][0]);
        try gpu.get(h1, outs[1][0]);
        std.debug.print("r75 hcpf n={d} first=({e},{e}) mid=({e},{e}) last=({e},{e}) failed={}\n", .{ ntok, h0[0], h1[0], h0[h0.len / 2], h1[h1.len / 2], h0[h0.len - 1], h1[h1.len - 1], gpu.failed });
        try testing.expect(h0[h0.len - 1] != 0);
        try expectCloseTol(h1, h0, 2e-3);
    }
    try testing.expect(!gpu.failed);
}

fn gluAlloc(gpu: *Gpu, nf: usize) !hal.DevPtr {
    return gpu.allocF32(nf);
}

test "r75: fused prefill hyper-up mix is off by default (ZINC_HC_PF unset)" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA only", .{});
    if (gpu.mod80 == null) return @import("../testkit.zig").skip("sm80 only", .{});
    gpu.act8 = true;
    const aa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(aa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7537);
    const rnd = prng.random();
    const H = 2048;
    const rows = 4 * H;
    const cols = 256;
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(rnd.floatNorm(f32) * 0.3);
    const mup: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    try gpu.uploadQ8(mup);
    defer gpu.drop(mup);
    const ntok = 64;
    const dr = try gpu.allocF32(ntok * cols);
    const dn = try gpu.allocF32(ntok * 4 * H);
    const dout = try gpu.allocF32(ntok * H);
    defer gpu.freeDev(dr);
    defer gpu.freeDev(dn);
    defer gpu.freeDev(dout);
    // With no ZINC_HC_PF in the environment, hcUpMixPrefill must decline so prefill
    // takes the unfused mmDev+k_mix_qn path (default numerics = pre-4cbf61b5).
    const took = try gpu.hcUpMixPrefill(mup, ntok, dr, dn, dout, false, 4, 0.25);
    try testing.expect(!took);
    try testing.expect(!gpu.failed);
}
