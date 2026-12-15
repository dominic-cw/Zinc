//! The GPU tower against the CPU one (small widths, odd grids), its tensor-core kernels
//! against its scalar ones (real widths, the largest grid), batches and resident weights.
const std = @import("std");
const vision = @import("vision.zig");
const vg = @import("vision_gpu.zig");
const vr = @import("vision_rand.zig");
const Gpu = @import("gpu.zig").Gpu;
const Mat = @import("mat.zig").Mat;
const mem = @import("../mem/mem.zig");

const Diff = struct { cos: f64, worst: f32, scale: f32 };

fn diff(want: []const f32, got: []const f32) Diff {
    var d: Diff = .{ .cos = 0, .worst = 0, .scale = 0 };
    var ab: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    for (want, got) |w, x| {
        ab += w * x;
        aa += w * w;
        bb += x * x;
        d.worst = @max(d.worst, @abs(w - x));
        d.scale = @max(d.scale, @abs(w));
    }
    d.cos = ab / @sqrt(aa * bb);
    return d;
}

fn gpuRun(a: std.mem.Allocator, g: *Gpu, v: *const vision.Vision, px: []const f32, gh: usize, gw: usize, ref: bool) ![]f32 {
    vg.force_ref = ref;
    defer vg.force_ref = null;
    const out = try a.alloc(f32, gh * gw / 4 * v.c.out);
    if (!try vg.encode(v, a, g, .{}, &.{.{ .patches = px, .gh = gh, .gw = gw, .out = out }})) return error.SkipZigTest;
    return out;
}

test "the GPU tower matches the CPU one (tensor-core and scalar, bf16 f16 f32, odd grids)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = Gpu.init(std.testing.allocator, 0) catch return error.SkipZigTest;
    defer g.deinit();
    const C = vision.VConfig;
    const cases = [_]struct { c: C, enc: Mat.Enc, gh: usize, gw: usize }{
        // head 12: the scalar attention under either GEMM
        .{ .c = .{ .depth = 2, .hidden = 24, .heads = 2, .inter = 40, .out = 12, .patch = 2, .merge = 2, .pos_side = 3 }, .enc = .f32, .gh = 6, .gw = 10 },
        // head 72 (the real one) and 64: flash attention, tails of every tile
        .{ .c = .{ .depth = 2, .hidden = 144, .heads = 2, .inter = 200, .out = 64, .patch = 4, .merge = 2, .pos_side = 4 }, .enc = .bf16, .gh = 14, .gw = 12 },
        .{ .c = .{ .depth = 2, .hidden = 144, .heads = 2, .inter = 200, .out = 64, .patch = 4, .merge = 2, .pos_side = 4 }, .enc = .f16, .gh = 18, .gw = 40 },
        .{ .c = .{ .depth = 1, .hidden = 128, .heads = 2, .inter = 136, .out = 32, .patch = 2, .merge = 2, .pos_side = 5 }, .enc = .bf16, .gh = 34, .gw = 6 },
    };
    for (cases) |cs| {
        const v = try vr.make(a, 5, cs.c, cs.enc, false);
        const px = try vr.patches(a, 6, cs.c, cs.gh, cs.gw);
        const want = try a.alloc(f32, cs.gh * cs.gw / 4 * cs.c.out);
        try v.encode(a, null, px, cs.gh, cs.gw, want);
        for ([_]bool{ false, true }) |ref| {
            const d = diff(want, try gpuRun(a, g, &v, px, cs.gh, cs.gw, ref));
            std.debug.print("vision gpu ({s}) vs cpu, {d}x{d} hd {d}: cos {d:.7}, worst {e} of {d}\n", .{ if (ref) "scalar" else "mma", cs.gh, cs.gw, cs.c.hidden / cs.c.heads, d.cos, d.worst, d.scale });
            try std.testing.expect(d.cos > 0.9999);
            try std.testing.expect(d.worst <= 2e-2 * @max(d.scale, 1));
        }
    }
}

test "the tensor-core tower matches the scalar one at real widths and the largest grids" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = Gpu.init(std.testing.allocator, 0) catch return error.SkipZigTest;
    defer g.deinit();
    const c: vision.VConfig = .{ .depth = 1 };
    const v = try vr.make(a, 3, c, .bf16, true);
    for ([_][2]usize{ .{ 128, 128 }, .{ 64, 256 }, .{ 46, 30 } }) |gg| {
        if (!vg.fits(&v, g, gg[0] * gg[1])) return error.SkipZigTest;
        const px = try vr.patches(a, 4, c, gg[0], gg[1]);
        const want = try gpuRun(a, g, &v, px, gg[0], gg[1], true);
        const d = diff(want, try gpuRun(a, g, &v, px, gg[0], gg[1], false));
        std.debug.print("vision mma vs scalar, {d}x{d}: cos {d:.7}, worst {e} of {d}\n", .{ gg[0], gg[1], d.cos, d.worst, d.scale });
        try std.testing.expect(d.cos > 0.9999);
    }
}

test "a batch of images encodes as each alone; resident weights as streamed" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = Gpu.init(std.testing.allocator, 0) catch return error.SkipZigTest;
    defer g.deinit();
    const c: vision.VConfig = .{ .depth = 2, .hidden = 144, .heads = 2, .inter = 200, .out = 64, .patch = 4, .merge = 2, .pos_side = 4 };
    const v = try vr.make(a, 7, c, .bf16, false);
    const un0 = mem.vram.getPtrConst(.untagged).taken.load(.monotonic);
    const vis0 = mem.vram.getPtrConst(.vision).taken.load(.monotonic);
    const grids = [_][2]usize{ .{ 4, 6 }, .{ 20, 14 }, .{ 2, 2 } };
    var imgs: [3]vision.Img = undefined;
    var alone: [3][]f32 = undefined;
    for (grids, &imgs, &alone, 0..) |gg, *im, *al, i| {
        const px = try vr.patches(a, 10 + i, c, gg[0], gg[1]);
        im.* = .{ .patches = px, .gh = gg[0], .gw = gg[1], .out = try a.alloc(f32, gg[0] * gg[1] / 4 * c.out) };
        al.* = try gpuRun(a, g, &v, px, gg[0], gg[1], false);
    }
    try std.testing.expect(try vg.encode(&v, a, g, .{}, &imgs));
    for (imgs, alone) |im, al| try std.testing.expect(diff(al, im.out).worst <= 1e-5);

    var res = try vg.Resident.init(a, g, &v, 0) orelse return error.SkipZigTest;
    defer res.deinit(a);
    const out = try a.alloc(f32, imgs[1].out.len);
    try std.testing.expect(try vg.encode(&v, a, g, .{ .resident = &res }, &.{.{ .patches = imgs[1].patches, .gh = 20, .gw = 14, .out = out }}));
    try std.testing.expectEqualSlices(f32, alone[1], out);
    // the ledger: the tower's weights and run buffers are `vision`, none untagged
    try std.testing.expectEqual(un0, mem.vram.getPtrConst(.untagged).taken.load(.monotonic));
    try std.testing.expect(mem.vram.getPtrConst(.vision).taken.load(.monotonic) > vis0);
}
