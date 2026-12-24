//! ple_vram.zig on a real Vulkan device: every row, hot ones too, reads the same from
//! mapped VRAM as from the host table, and deinit puts the host table back.
const std = @import("std");
const testing = std.testing;
const hal = @import("../gpu/hal.zig");
const ple = @import("ple.zig");
const ple_vram = @import("ple_vram.zig");
const rowq = @import("../quant/rowq.zig");
const Gpu = @import("gpu.zig").Gpu;
const Config = @import("config.zig").Config;

test "PLE table in mapped VRAM: the same rows, and the host's back after" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal or !hal.vulkan()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const codec: rowq.Codec = .q4g32;
    const cols = 128;
    const rows = 5000;
    const n_hot = 7;
    const rb = codec.rowBytes(cols);
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    const data = try gpa.alloc(u8, 3 * rows * rb);
    defer gpa.free(data);
    const hot = try gpa.alloc(u8, n_hot * 2 * cols);
    defer gpa.free(hot);
    r.bytes(hot);
    var x: [cols]f32 = undefined;
    for (0..3 * rows) |i| {
        const out = data[i * rb ..][0..rb];
        if (i % 11 == 0) {
            rowq.markHot(codec, cols, @intCast(i % n_hot), out);
        } else {
            for (&x) |*v| v.* = r.floatNorm(f32);
            rowq.encodeRow(codec, &x, out);
        }
    }
    var ts: [3]rowq.Table = undefined;
    for (&ts, 0..) |*t, i| {
        t.* = try rowq.Table.init(codec, rows, cols, data[i * rows * rb ..][0 .. rows * rb]);
        t.hot = hot;
    }
    var p: ple.Ple = undefined;
    p = .{ .shards = &.{}, .tables = &ts, .rows_per_shard = rows, .row_dim = cols, .n_heads = 1, .mult = &.{}, .sizes = &.{}, .offs = &.{}, .key = undefined, .value = undefined, .key1p = &.{}, .query1p = &.{}, .conv1p = &.{}, .conv = &.{}, .kernel = 1, .dilation = 1 };
    var c: Config = undefined;
    try testing.expect(try ple_vram.move(gpa, testing.io, null, &c, &p, std.math.maxInt(u64)) == null); // no row cache
    try ple.attachCache(testing.io, &c, &p, 1 << 20);
    defer ple.release(&p);
    try testing.expect(try ple_vram.move(gpa, testing.io, null, &c, &p, ple_vram.spare) == null); // no room
    var h = (try ple_vram.move(gpa, testing.io, null, &c, &p, std.math.maxInt(u64))).?;
    {
        defer h.deinit();
        try testing.expect(p.tables[0].uncached and p.tables[0].data.ptr != ts[0].data.ptr and p.cache != null);
        try testing.expectEqual(data.len + hot.len, h.bytes);
        var raw: [ple.max_row_bytes]u8 = undefined;
        var got: [cols]f32 = undefined;
        for (0..3 * rows) |i| {
            ple.fetchRaw(&p, i, raw[0..rb]);
            try testing.expectEqualSlices(u8, data[i * rb ..][0..rb], raw[0..rb]);
            p.tables[0].decode(raw[0..rb], &got);
            ts[0].decode(data[i * rb ..][0..rb], &x);
            try testing.expectEqualSlices(u32, @ptrCast(&x), @ptrCast(&got)); // (bits: hot rows are random)
        }
    }
    try testing.expect(p.tables.ptr == &ts and p.cache != null and ple.cacheOf(&p) != null);
}

test "token embeddings in mapped VRAM: the same rows, and the file's back after" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal or !hal.vulkan()) return error.SkipZigTest;
    const engine = @import("model.zig");
    const gpa = testing.allocator;
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var m = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer m.deinit();
    const was = m.embed;
    if (was.data.ptr == m.lm_head.data.ptr) return error.SkipZigTest;
    try testing.expect(try ple_vram.moveEmbed(null, &m, ple_vram.spare) == null); // no room
    var e = (try ple_vram.moveEmbed(null, &m, std.math.maxInt(u64))).?;
    {
        defer e.deinit();
        try testing.expect(m.embed.uncached and m.embed.data.ptr != was.data.ptr);
        const a = try gpa.alloc(f32, was.cols);
        defer gpa.free(a);
        const b = try gpa.alloc(f32, was.cols);
        defer gpa.free(b);
        for (0..was.rows) |r| {
            was.row(r, a);
            m.embed.row(r, b);
            try testing.expectEqualSlices(f32, a, b);
        }
    }
    try testing.expect(!m.embed.uncached and m.embed.data.ptr == was.data.ptr);
}
