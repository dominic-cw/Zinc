//! Rotated experts in the VRAM cache, bit for bit the CPU's, at the real expert shape.
const std = @import("std");
const testing = std.testing;
const rot = @import("rot.zig");
const bpx = @import("bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const xcache = @import("xcache.zig");
const xrot = @import("xrot.zig");
const Gpu = @import("gpu.zig").Gpu;
const Mat = @import("mat.zig").Mat;

fn relErr(want: []const f32, got: []const f32) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (want, got) |w, g| {
        num += (w - g) * (w - g);
        den += w * w;
    }
    return @sqrt(num / den);
}

test "the cache's rotated x and expert match the CPU's rotated expert" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(9);
    const rnd = prng.random();
    const H = 2048;
    const I = 512;
    const G = 128;
    const r = try rot.Rot.init(a, rot.default_seed, 3, H, I);

    // R x on the GPU equals the CPU's within int8 rounding
    const x = try a.alloc(f32, H);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const xd = try gpu.allocF32(H);
    defer gpu.freeDev(xd);
    try gpu.put(xd, x);
    const xr = (try xrot.XRot.init(gpa, gpu, H, I)).?;
    // owned by the cache below; the ledger has its buffers as scratch
    const ledger = @import("../gpu/hal.zig").ledger;
    for ([_]@TypeOf(xr.xq){ xr.xq, xr.xs }) |p| try testing.expectEqual(@import("../mem/mem.zig").Vram.scratch, ledger.of(p).?.acct);
    try xr.x(xd, r.gu_seed);
    var q: [H / 4]f32 = undefined;
    var qs: [H / 64]f32 = undefined;
    try gpu.get(&q, xr.xq);
    try gpu.get(&qs, xr.xs);
    const qi: []const i8 = std.mem.bytesAsSlice(i8, std.mem.sliceAsBytes(&q));
    const want = try a.dupe(f32, x);
    rot.rotate(r.gu, want);
    for (want, 0..) |w, i| try testing.expectApproxEqAbs(w, @as(f32, @floatFromInt(qi[i])) * qs[i / 64], 0.51 * qs[i / 64] + 1e-6);
    { // and bit for bit the CPU's int8 R x
        var aq: [H]i8 align(64) = undefined;
        var sum: [H / bpx.ag]i32 = undefined;
        var s: [H / bpx.ag]f32 = undefined;
        bpx.quantRot(r.gu, try a.dupe(f32, x), &aq, &sum, &s);
        try testing.expectEqualSlices(i8, &aq, qi);
        try testing.expectEqualSlices(f32, &s, &qs);
    }

    // one rotated expert, cached, against the CPU kernels
    const wg = try a.alloc(f32, 2 * I * H);
    for (wg) |*v| v.* = rnd.floatNorm(f32) * 0.05;
    const wd = try a.alloc(f32, H * I);
    for (wd) |*v| v.* = rnd.floatNorm(f32) * 0.05;
    const gd = try a.alignedAlloc(u8, .@"64", 2 * I / 8 * (H / G) * bp3.tile_bytes);
    const gs = try a.alloc(u16, 2 * I * (H / G));
    _ = bpx.quantExpertRot(null, Mat{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, 3, null, r.gu, gd, gs);
    const dd = try a.alignedAlloc(u8, .@"64", H / 8 * (I / G) * q4.tile_bytes);
    const ds = try a.alloc(u16, H * (I / G));
    _ = bpx.quantExpertRot(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 4, null, r.dn, dd, ds);
    const gu = [_]bp3.Bp3Matrix{.{ .rows = 2 * I, .cols = H, .n_groups = H / G, .n_row_tiles = 2 * I / 8, .planes = gd.ptr, .scales_f16 = gs.ptr, .zeros_f16 = null }};
    const dn = [_]q4.Q4Matrix{.{ .rows = H, .cols = I, .n_groups = I / G, .n_row_tiles = H / 8, .nibbles = dd.ptr, .scales_f16 = ds.ptr, .zeros_f16 = null }};
    const l: bpx.Layer = .{ .gu = &.{bpx.XMat.ofBp3(gu[0])}, .dn = &.{bpx.XMat.ofQ4(dn[0])}, .rot = r };
    const cpu = try a.alloc(f32, H);
    {
        var aq: [H]i8 align(64) = undefined;
        var sum: [H / bpx.ag]i32 = undefined;
        var s: [H / bpx.ag]f32 = undefined;
        const xc = try a.dupe(f32, x);
        bpx.quantRot(r.gu, xc, &aq, &sum, &s);
        const ap = [_][*]const i8{&aq};
        const sp = [_][*]const i32{&sum};
        const cp = [_][*]const f32{&s};
        const yp = [_][*]f32{cpu.ptr};
        bpx.expertTokens(l, 0, &ap, &sp, &cp, I, &yp, .decode);
    }
    const xc = (try xcache.XCache.init(gpa, gpu, 1, 1, H, I, 8 << 20, 2, .{})).?;
    defer xc.deinit();
    xc.rot = xr;
    try xc.missed(0, 0, l);
    try xc.missed(0, 0, l);
    try xc.flushFills();
    const slot = xc.lookup(0, 0).?;
    xc.rot_seed = r.dn_seed;
    try xc.run(&.{slot}, &.{1}, xr.xq, xr.xs);
    const got = try a.alloc(f32, H);
    try gpu.get(got, xc.yg);
    const e = relErr(cpu, got);
    // without the h rotation on the GPU the outputs would not match at all
    xc.rot = null;
    try xc.run(&.{slot}, &.{1}, xr.xq, xr.xs);
    try gpu.get(got, xc.yg);
    xc.rot = xr;
    const e0 = relErr(cpu, got);
    std.debug.print("cached rotated expert vs CPU: relative difference {d:.4} (h unrotated: {d:.3})\n", .{ e, e0 });
    try testing.expect(e == 0 and e0 > 0.5);
}
