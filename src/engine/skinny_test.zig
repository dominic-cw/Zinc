//! The skinny multiplies (rounds) give each row's floats exactly as a one-row matvec does.
const std = @import("std");
const testing = std.testing;
const Mat = @import("mat.zig").Mat;
const gpu_zig = @import("gpu.zig");
const Gpu = gpu_zig.Gpu;
const descr = @import("descr.zig");
const sf = @import("../pack/safetensors.zig");

const Up = enum { q8, q8g5, q8g4, q8f, bf16, f16, f32 };

/// mmDev of n rows against n mvDev calls (int8 x made by quantX, as the step's are).
fn check(gpu: *Gpu, a: std.mem.Allocator, rnd: std.Random, up: Up, rows: usize, cols: usize) !void {
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = sf.f32ToBf16(rnd.floatNorm(f32));
    var m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    switch (up) {
        .q8 => try gpu.uploadQ8(m),
        .q8g5 => try gpu.uploadQ8G(m, 5, true),
        .q8g4 => try gpu.uploadQ8G(m, 4, true),
        .q8f => try gpu.uploadQ8G(m, 6, true),
        .bf16 => try gpu.upload(m),
        .f16, .f32 => {
            const f = try a.alloc(f32, rows * cols);
            for (f, raw) |*o, r| o.* = @bitCast(@as(u32, r) << 16);
            if (up == .f32) {
                m = .{ .enc = .f32, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(f) };
            } else {
                const h = try a.alloc(f16, rows * cols);
                for (h, f) |*o, v| o.* = @floatCast(v);
                m = .{ .enc = .f16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(h) };
            }
            try gpu.upload(m);
        },
    }
    const n_max = gpu_zig.skinny_max;
    const xh = try a.alloc(f32, n_max * cols);
    for (xh) |*v| v.* = rnd.floatNorm(f32);
    const X = try gpu.allocF32(n_max * cols);
    defer gpu.freeDev(X);
    const Y = try gpu.allocF32(n_max * rows);
    defer gpu.freeDev(Y);
    const x1 = try gpu.allocF32(cols);
    defer gpu.freeDev(x1);
    defer gpu.dropSlots(); // 8 slots only
    try gpu.put(X, xh);
    const want = try a.alloc(f32, n_max * rows);
    for (0..n_max) |t| {
        try gpu.copy(x1, X + t * cols * 4, cols);
        try gpu.quantX(x1, cols);
        try gpu.mvDev(m, x1, Y + t * rows * 4);
    }
    try gpu.get(want, Y);
    const got = try a.alloc(f32, n_max * rows);
    for (2..n_max + 1) |n| { // (every count has a loop of its own)
        try gpu.mmDev(m, n, X, Y);
        try gpu.get(got[0 .. n * rows], Y);
        try testing.expectEqualSlices(f32, want[0 .. n * rows], got[0 .. n * rows]);
    }
}

/// The shared expert's gate and up (512 rows each, 1024 together: a warp a row, not a block).
fn group(gpu: *Gpu, a: std.mem.Allocator, rnd: std.Random) !void {
    const rows = 512;
    const cols = 2048;
    var ms: [2]Mat = undefined;
    for (&ms) |*m| {
        const raw = try a.alloc(u16, rows * cols);
        for (raw) |*v| v.* = sf.f32ToBf16(rnd.floatNorm(f32));
        m.* = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    }
    try gpu.uploadQ8Many(&ms);
    const n = 3;
    const xh = try a.alloc(f32, n * cols);
    for (xh) |*v| v.* = rnd.floatNorm(f32);
    const X = try gpu.allocF32(n * cols);
    defer gpu.freeDev(X);
    const x1 = try gpu.allocF32(cols);
    defer gpu.freeDev(x1);
    const Y = try gpu.allocF32(n * 2 * rows);
    defer gpu.freeDev(Y);
    defer gpu.dropSlots();
    try gpu.put(X, xh);
    const want = try a.alloc(f32, n * 2 * rows);
    for (0..n) |t| {
        try gpu.copy(x1, X + t * cols * 4, cols);
        try gpu.quantX(x1, cols);
        try gpu.mvDevMany(&ms, x1, Y + t * 2 * rows * 4);
    }
    try gpu.get(want, Y);
    const got = try a.alloc(f32, n * rows);
    for (ms, 0..) |m, k| {
        try gpu.mmDev(m, n, X, Y);
        try gpu.get(got, Y);
        for (0..n) |t| try testing.expectEqualSlices(f32, want[(t * 2 + k) * rows ..][0..rows], got[t * rows ..][0..rows]);
    }
}

test "skinny multiplies: each row's floats are the one-row matvec's, every format and kernel" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (@import("../gpu/hal.zig").metal) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x5c1);
    gpu.act8 = true;
    defer gpu.dropSlots();
    // the model's widths (shape-specialized kernels), then the generic ones
    for ([_]?*const descr.Desc{ &descr.qwen4_35b_a3b, null }) |model| {
        gpu.spec.model = model;
        inline for (comptime descr.qwen4_35b_a3b.widths()) |w| {
            for ([_]usize{ 37, 1030 }) |rows| for ([_]Up{ .q8, .q8g5, .bf16 }) |up| {
                try check(gpu, arena.allocator(), prng.random(), up, rows, w);
            };
        }
    }
    for ([_]usize{ 64, 192 }) |cols| for ([_]Up{ .q8, .q8g4, .q8f, .bf16, .f16, .f32 }) |up| {
        try check(gpu, arena.allocator(), prng.random(), up, 1030, cols);
    };
    for ([_]usize{ 1, 17, 36 }) |cols| for ([_]Up{ .bf16, .f16, .f32 }) |up| {
        try check(gpu, arena.allocator(), prng.random(), up, 5, cols);
    };
    // a group (the step runs it whole): each member alone in a round sums as the group
    gpu.spec.model = &descr.qwen4_35b_a3b;
    try group(gpu, arena.allocator(), prng.random());
    gpu.act8 = false; // int8 weights with float x
    try check(gpu, arena.allocator(), prng.random(), .q8, 300, 2048);
    try testing.expect(!gpu.failed);
}

/// The trunk's upload groups (offload.zig) at the model's shapes, as the plain step runs them
/// (one matvec a group) and as rounds do (each member, n rows): every row bit for bit.
fn trunkGroup(gpu: *Gpu, a: std.mem.Allocator, rnd: std.Random, shapes: []const [2]usize, q8: bool) !void {
    const cols = shapes[0][1];
    const ms = try a.alloc(Mat, shapes.len);
    var total: usize = 0;
    for (ms, shapes) |*m, sh| {
        const raw = try a.alloc(u16, sh[0] * cols);
        for (raw) |*v| v.* = sf.f32ToBf16(rnd.floatNorm(f32));
        m.* = .{ .enc = .bf16, .rows = sh[0], .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        total += sh[0];
    }
    if (ms.len == 1) {
        try (if (q8) gpu.uploadQ8(ms[0]) else gpu.upload(ms[0]));
    } else try (if (q8) gpu.uploadQ8ManyG(ms, 6, false) else gpu.uploadMany(ms));
    const n_max = gpu_zig.skinny_max;
    const xh = try a.alloc(f32, n_max * cols);
    for (xh) |*v| v.* = rnd.floatNorm(f32);
    const X = try gpu.allocF32(n_max * cols);
    defer gpu.freeDev(X);
    const x1 = try gpu.allocF32(cols);
    defer gpu.freeDev(x1);
    const Y = try gpu.allocF32(n_max * total);
    defer gpu.freeDev(Y);
    defer gpu.dropSlots();
    try gpu.put(X, xh);
    // the plain step: x to int8 once, the group in one launch, [t][m0 | m1 | ...]
    for (0..n_max) |t| {
        try gpu.copy(x1, X + t * cols * 4, cols);
        try gpu.quantX(x1, cols);
        try gpu.mvDevMany(ms, x1, Y + t * total * 4);
    }
    const want = try a.alloc(f32, n_max * total);
    try gpu.get(want, Y);
    const ys = try a.alloc(u64, ms.len);
    const got = try a.alloc(f32, n_max * total);
    for (2..n_max + 1) |n| {
        // each member alone (mmDev), then on one int8 x (mmDevEach): [i][t][rows_i]
        for (0..2) |how| {
            var off: usize = 0;
            for (ms, ys) |m, *y| {
                y.* = Y + off * 4;
                if (how == 0) try gpu.mmDev(m, n, X, y.*);
                off += n * m.rows;
            }
            if (how == 1) try gpu.mmDevEach(ms, n, X, ys);
            try gpu.get(got[0 .. n * total], Y);
            off = 0;
            for (ms) |m| {
                for (0..n) |t| {
                    var r0: usize = 0;
                    for (ms) |o| {
                        if (o.data.ptr == m.data.ptr) break;
                        r0 += o.rows;
                    }
                    try testing.expectEqualSlices(f32, want[t * total + r0 ..][0..m.rows], got[off + t * m.rows ..][0..m.rows]);
                }
                off += n * m.rows;
            }
        }
        // the group as one ([t][m0 | m1 | ...], as attention's q | k | v | idx)
        try gpu.mmDevMany(ms, n, X, Y);
        try gpu.get(got[0 .. n * total], Y);
        try testing.expectEqualSlices(f32, want[0 .. n * total], got[0 .. n * total]);
    }
}

test "round rows match the plain step bit for bit: every trunk shape, 2 to 16 rows" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const hal = @import("../gpu/hal.zig");
    if (hal.metal) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7a1c);
    gpu.act8 = true;
    const d = descr.qwen4_35b_a3b;
    gpu.spec.model = &d;
    const h: usize = d.hidden;
    const h4 = d.hc * h;
    const vd = d.v_heads * d.v_dim;
    const qd = d.q_heads * d.head_dim;
    const kvd = d.kv_heads * d.head_dim;
    const Group = struct { shapes: []const [2]usize, q8: bool = true };
    const groups = [_]Group{
        .{ .shapes = &.{ .{ d.hc_lowrank, h4 }, .{ d.hc, h4 } } }, // hyper down | inject
        .{ .shapes = &.{.{ d.hc_lowrank, h4 }} }, // the mixer's down
        .{ .shapes = &.{.{ h4, d.hc_lowrank }} }, // hyper up
        .{ .shapes = &.{ .{ 2 * d.k_heads * d.k_dim + vd, h }, .{ vd, h }, .{ d.v_heads, h }, .{ d.v_heads, h } } }, // qkv | z | a | b
        .{ .shapes = &.{.{ h, vd }} }, // GDN out
        .{ .shapes = &.{ .{ 2 * qd, h }, .{ kvd, h }, .{ kvd, h }, .{ (d.idx_heads + 1) * d.idx_head_dim, h } } }, // q | k | v | idx
        .{ .shapes = &.{.{ h, qd }} }, // attention o
        .{ .shapes = &.{ .{ d.experts, h }, .{ 1, h } }, .q8 = false }, // router | shared scale (BF16)
        .{ .shapes = &.{ .{ d.shared_inter, h }, .{ d.shared_inter, h } } }, // shared gate | up
        .{ .shapes = &.{.{ h, d.shared_inter }} }, // shared down
    };
    // (descr.shapes, member by member)
    inline for (comptime d.shapes()) |s| {
        const found = for (groups) |g| {
            var r: usize = 0;
            for (g.shapes) |m| r += m[0];
            if (r == s.rows and g.shapes[0][1] == s.cols) break true;
        } else false;
        try testing.expect(found);
    }
    for (groups) |g| try trunkGroup(gpu, arena.allocator(), prng.random(), g.shapes, g.q8);
    if (!hal.vulkan()) try testing.expect(for (gpu.spec.names.items) |nm| {
        if (std.mem.startsWith(u8, nm, "mms_")) break true;
    } else false); // (the shape-specialized round kernels ran)
    try testing.expect(!gpu.failed);
}
