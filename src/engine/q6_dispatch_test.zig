//! q6 trunk weights through the Gpu's dispatch (n = 1, skinny, GEMM, chunked GEMM, groups): each
//! output is bit-identical to the int8 weight holding the same codes and scales.
const std = @import("std");
const testing = std.testing;
const Mat = @import("mat.zig").Mat;
const q8RowBytes = @import("mat.zig").q8RowBytes;
const gz = @import("gpu.zig");
const Gpu = gz.Gpu;
const hal = @import("../gpu/hal.zig");
const descr = @import("descr.zig");
const prec = @import("gpu_prec.zig");
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const devstep = @import("devstep.zig");
const tiny = @import("testdata.zig");

const Pair = struct { m8: Mat, m6: Mat };

/// Two host copies (regions are keyed by host address) of one q8r64 matrix whose codes are
/// quantRowQ6G's: the int8 copy goes up as is, the other is re-quantized to q6 at upload,
/// which reproduces the codes (a group's largest code is +-31, so its scale comes back).
fn makePair(a: std.mem.Allocator, rnd: std.Random, rows: usize, cols: usize) !Pair {
    const rb8 = q8RowBytes(cols);
    const rb6 = gz.q6gRowBytes(cols, 64);
    const d8 = try a.alloc(u8, rows * rb8);
    const d6 = try a.alloc(u8, rows * rb8);
    @memset(d8, 0);
    const f = try a.alloc(f32, cols);
    const row6 = try a.alloc(u8, rb6);
    const codes = try a.alloc(i8, cols);
    for (0..rows) |r| {
        for (f) |*v| v.* = rnd.floatNorm(f32) * 3;
        gz.quantRowQ6G(f, row6, 64);
        gz.unpackQ6(row6, codes);
        const row8 = d8[r * rb8 ..][0..rb8];
        for (codes, row8[0..cols]) |c, *b| b.* = @bitCast(c);
        @memcpy(row8[cols..][0 .. 2 * (cols / 64)], row6[cols / 4 * 3 ..][0 .. 2 * (cols / 64)]);
    }
    @memcpy(d6, d8);
    return .{
        .m8 = .{ .enc = .q8r64, .rows = rows, .cols = cols, .data = d8 },
        .m6 = .{ .enc = .q8r64, .rows = rows, .cols = cols, .data = d6 },
    };
}

fn setup(gpu: *Gpu) !void {
    if (hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA and Vulkan only (q4/q6 kernels)", .{});
    gpu.act8 = true;
    gpu.spec.model = &descr.qwen4_35b_a3b;
}

fn randomX(a: std.mem.Allocator, gpu: *Gpu, rnd: std.Random, n: usize, cols: usize) !hal.DevPtr {
    const h = try a.alloc(f32, n * cols);
    for (h) |*v| v.* = rnd.floatNorm(f32);
    const d = try gpu.allocF32(n * cols);
    try gpu.put(d, h);
    return d;
}

fn expectSame(gpu: *Gpu, a: std.mem.Allocator, y8: hal.DevPtr, y6: hal.DevPtr, len: usize) !void {
    const w = try a.alloc(f32, len);
    const g = try a.alloc(f32, len);
    try gpu.get(w, y8);
    try gpu.get(g, y6);
    try testing.expect(w[len - 1] != 0);
    try testing.expectEqualSlices(u32, @ptrCast(w), @ptrCast(g));
}

/// One matrix, every n: the q6 copy's outputs against the int8 copy's.
fn checkMat(gpu: *Gpu, a: std.mem.Allocator, rnd: std.Random, rows: usize, cols: usize, ns: []const usize) !void {
    const p = try makePair(a, rnd, rows, cols);
    const before = gpu.resident_bytes;
    try gpu.uploadQ8(p.m8);
    const q8_bytes = gpu.resident_bytes - before;
    try gpu.uploadQ6(p.m6);
    try testing.expectEqual(rows * gz.q6gRowBytes(cols, 64), gpu.resident_bytes - before - q8_bytes);
    try testing.expect(q8_bytes > rows * gz.q6gRowBytes(cols, 64));
    try testing.expect(gpu.residentQ6(p.m6) and !gpu.residentQ6(p.m8));
    try testing.expectEqual(@as(?bool, true), gpu.residentQ8(p.m6));
    for (ns) |n| {
        const x = try randomX(a, gpu, rnd, n, cols);
        const y8 = try gpu.allocF32(n * rows);
        const y6 = try gpu.allocF32(n * rows);
        defer for ([_]hal.DevPtr{ x, y8, y6 }) |d| gpu.freeDev(d);
        if (n == 1) {
            try gpu.quantX(x, cols);
            try gpu.mvDev(p.m8, x, y8);
            try gpu.mvDev(p.m6, x, y6); // (its int8 x is the slot's)
            try expectSame(gpu, a, y8, y6, rows);
            // and with no slot for x: the int8 copy of x comes from bq
            const x2 = try gpu.allocF32(cols);
            defer gpu.freeDev(x2);
            const hx = try a.alloc(f32, cols);
            try gpu.get(hx, x);
            try gpu.put(x2, hx);
            const y6b = try gpu.allocF32(rows);
            defer gpu.freeDev(y6b);
            try gpu.mvDev(p.m6, x2, y6b);
            try expectSame(gpu, a, y8, y6b, rows);
        } else {
            try gpu.mmDev(p.m8, n, x, y8);
            try gpu.mmDev(p.m6, n, x, y6);
            try expectSame(gpu, a, y8, y6, n * rows);
        }
    }
    try testing.expect(!gpu.failed);
}

test "q6 weights: n = 1, skinny and GEMM outputs equal the int8 weights', every model width" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    try setup(gpu);
    defer gpu.dropSlots();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x6d6d);
    const rnd = prng.random();
    // n: 1 (mvs), 3 (mms), 64 (the GEMM), 40 under 256 rows is mm_q8's float path
    inline for (.{ 2048, 4096, 512, 8192 }) |cols| {
        try checkMat(gpu, arena.allocator(), rnd, 301, cols, &.{ 1, 3, 64 });
        try checkMat(gpu, arena.allocator(), rnd, 1030, cols, &.{ 1, 3, 16, 64 });
    }
    try checkMat(gpu, arena.allocator(), rnd, 200, 2048, &.{ 40, 20 });
    try checkMat(gpu, arena.allocator(), rnd, 256, 256, &.{ 1, 5, 64 });
    // the dp4a GEMM, and the batched kernel in place of the skinny ones
    gz.tc_off = true;
    defer gz.tc_off = false;
    try checkMat(gpu, arena.allocator(), rnd, 301, 2048, &.{ 64, 33 });
    gz.skinny_off = true;
    defer gz.skinny_off = false;
    try checkMat(gpu, arena.allocator(), rnd, 301, 4096, &.{ 3, 64 });
}

test "q6 weights: row chunks give the unchunked GEMM's outputs, ragged last chunk included" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    try setup(gpu);
    defer gpu.dropSlots();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x6e6e);
    const rnd = prng.random();
    const cap = gz.q6_chunk_cap;
    defer gz.q6_chunk_cap = cap;
    gz.q6_chunk_cap = 1024 * q8RowBytes(2048); // 1024 rows a chunk: 3000 rows are 1024 + 1024 + 952
    try checkMat(gpu, arena.allocator(), rnd, 3000, 2048, &.{ 64, 37 });
    try testing.expect(!gpu.bq_keep); // (not left set for the next multiply)
    try testing.expect(gpu.q6y_cap > 0 and gpu.q6w_cap == 1024 * q8RowBytes(2048));
    gz.tc_off = true;
    defer gz.tc_off = false;
    try checkMat(gpu, arena.allocator(), rnd, 2100, 2048, &.{ 33, 64 });
    // each member of a group, and the group, and mmDevEach (x quantized once for every chunk)
    const p = try makePair(arena.allocator(), rnd, 2048, 2048);
    const q = try makePair(arena.allocator(), rnd, 1500, 2048);
    try gpu.uploadQ8Many(&.{ p.m8, q.m8 });
    try gpu.uploadQ6Many(&.{ p.m6, q.m6 });
    const n = 48;
    const x = try randomX(arena.allocator(), gpu, rnd, n, 2048);
    defer gpu.freeDev(x);
    const rows = p.m8.rows + q.m8.rows;
    const y8 = try gpu.allocF32(n * rows);
    const y6 = try gpu.allocF32(n * rows);
    defer gpu.freeDev(y8);
    defer gpu.freeDev(y6);
    try gpu.mmDevMany(&.{ p.m8, q.m8 }, n, x, y8);
    try gpu.mmDevMany(&.{ p.m6, q.m6 }, n, x, y6);
    try expectSame(gpu, arena.allocator(), y8, y6, n * rows);
    const e8 = [2]hal.DevPtr{ try gpu.allocF32(n * p.m8.rows), try gpu.allocF32(n * q.m8.rows) };
    const e6 = [2]hal.DevPtr{ try gpu.allocF32(n * p.m8.rows), try gpu.allocF32(n * q.m8.rows) };
    defer for (e8 ++ e6) |d| gpu.freeDev(d);
    try gpu.mmDevEach(&.{ p.m8, q.m8 }, n, x, &e8);
    try gpu.mmDevEach(&.{ p.m6, q.m6 }, n, x, &e6);
    try expectSame(gpu, arena.allocator(), e8[0], e6[0], n * p.m8.rows);
    try expectSame(gpu, arena.allocator(), e8[1], e6[1], n * q.m8.rows);
    try testing.expect(!gpu.failed);
}

test "q6 weights: groups run as one matrix, one-row and skinny, like the int8 group" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    try setup(gpu);
    defer gpu.dropSlots();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x6f6f);
    const rnd = prng.random();
    for ([_]usize{ 2048, 4096 }) |cols| {
        const p = try makePair(arena.allocator(), rnd, 700, cols);
        const q = try makePair(arena.allocator(), rnd, 330, cols);
        const r = try makePair(arena.allocator(), rnd, 64, cols);
        try gpu.uploadQ8Many(&.{ p.m8, q.m8, r.m8 });
        try gpu.uploadQ6Many(&.{ p.m6, q.m6, r.m6 });
        const rows = p.m8.rows + q.m8.rows + r.m8.rows;
        for ([_]usize{ 1, 3, 64 }) |n| {
            const x = try randomX(arena.allocator(), gpu, rnd, n, cols);
            defer gpu.freeDev(x);
            const y8 = try gpu.allocF32(n * rows);
            const y6 = try gpu.allocF32(n * rows);
            defer gpu.freeDev(y8);
            defer gpu.freeDev(y6);
            if (n == 1) try gpu.quantX(x, cols);
            try gpu.mmDevMany(&.{ p.m8, q.m8, r.m8 }, n, x, y8);
            try gpu.mmDevMany(&.{ p.m6, q.m6, r.m6 }, n, x, y6);
            try expectSame(gpu, arena.allocator(), y8, y6, n * rows);
        }
        // a member alone (its rows are less than the group's: the group's sums go by the group)
        const x = try randomX(arena.allocator(), gpu, rnd, 3, cols);
        defer gpu.freeDev(x);
        const a8 = try gpu.allocF32(3 * q.m8.rows);
        const a6 = try gpu.allocF32(3 * q.m8.rows);
        defer gpu.freeDev(a8);
        defer gpu.freeDev(a6);
        try gpu.mmDev(q.m8, 3, x, a8);
        try gpu.mmDev(q.m6, 3, x, a6);
        try expectSame(gpu, arena.allocator(), a8, a6, 3 * q.m8.rows);
    }
    try testing.expect(!gpu.failed);
}

test "q6 direct TC GEMM equals unpack+TC (both tiles, ragged)" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    try setup(gpu);
    defer gpu.dropSlots();
    defer gz.tc_off = false;
    defer gz.q6tc_off = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x1206);
    const rnd = prng.random();
    // >1024 rows exercises the 128-row tile; small rows the 64-row tile; n ragged.
    for ([_][2]usize{ .{ 1030, 2048 }, .{ 300, 512 }, .{ 130, 4096 } }) |rc| {
        const rows = rc[0];
        const cols = rc[1];
        const p = try makePair(arena.allocator(), rnd, rows, cols);
        try gpu.uploadQ8(p.m8);
        try gpu.uploadQ6(p.m6);
        for ([_]usize{ 64, 100, 257 }) |n| {
            const x = try randomX(arena.allocator(), gpu, rnd, n, cols);
            defer gpu.freeDev(x);
            const y8 = try gpu.allocF32(n * rows);
            const y6 = try gpu.allocF32(n * rows);
            defer gpu.freeDev(y8);
            defer gpu.freeDev(y6);
            try gpu.mmDev(p.m8, n, x, y8); // unpack+TC reference
            try gpu.mmDev(p.m6, n, x, y6); // direct q6 TC (if loaded)
            try expectSame(gpu, arena.allocator(), y8, y6, n * rows);
            if (gpu.mod80 != null) {
                gz.q6tc_off = true; // force the unpack path on the q6 weights
                try gpu.mmDev(p.m6, n, x, y6);
                gz.q6tc_off = false;
                try expectSame(gpu, arena.allocator(), y8, y6, n * rows);
            }
        }
    }
    try testing.expect(!gpu.failed);
}

test "q6 weights: k_q6_unpack makes uploadQ8's bytes, padding included" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    try setup(gpu);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7070);
    const a = arena.allocator();
    inline for (.{ 256, 2048, 512 }) |cols| {
        const rows = 70;
        const p = try makePair(a, prng.random(), rows, cols);
        try gpu.uploadQ6(p.m6);
        const rb8 = q8RowBytes(cols);
        const dst = try gpu.allocF32(rows * rb8 / 4);
        defer gpu.freeDev(dst);
        var ps = gpu.find(p.m6).?;
        var pd = dst;
        var r: u32 = rows;
        var c: u32 = cols;
        var params = [_]?*anyopaque{ &ps, &pd, &r, &c };
        try gpu.launch(try gpu.func("k_q6_unpack"), .{ rows, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
        const got = try a.alloc(f32, rows * rb8 / 4);
        try gpu.get(got, dst);
        try testing.expectEqualSlices(u8, p.m8.data, std.mem.sliceAsBytes(got));
    }
}

test "q6 weights: host-path matvec, matmat and matvecs equal the device step's, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    try setup(gpu);
    defer gpu.dropSlots();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7171);
    const a = arena.allocator();
    const rnd = prng.random();
    const cols = 2048;
    // two matrices: matvecs runs them in one host-path round trip
    const p = try makePair(a, rnd, 301, cols);
    const q = try makePair(a, rnd, 130, cols);
    try gpu.uploadQ8(p.m8);
    try gpu.uploadQ8(q.m8);
    try gpu.uploadQ6(p.m6);
    try gpu.uploadQ6(q.m6);
    for ([_]usize{ 1, 3, 40 }) |n| {
        const x = try a.alloc(f32, n * cols);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        const host = try a.alloc(f32, n * p.m6.rows);
        const ok = if (n == 1) gpu.matvec(p.m6, x, host) else gpu.matmat(p.m6, n, x, host);
        try testing.expect(ok);
        try testing.expect(!gpu.failed);
        // the same multiply through the device step's dispatch
        const dx = try gpu.allocF32(n * cols);
        const dy = try gpu.allocF32(n * p.m6.rows);
        defer gpu.freeDev(dx);
        defer gpu.freeDev(dy);
        try gpu.put(dx, x);
        if (n == 1) try gpu.quantX(dx, cols); // (the int8 copy the mvs kernels read)
        try gpu.mmDev(p.m6, n, dx, dy);
        const dev = try a.alloc(f32, n * p.m6.rows);
        try gpu.get(dev, dy);
        try testing.expectEqualSlices(u32, @ptrCast(dev), @ptrCast(host));
        // and the int8 copy holding the same codes and scales
        const d8 = try gpu.allocF32(n * p.m8.rows);
        defer gpu.freeDev(d8);
        try gpu.mmDev(p.m8, n, dx, d8);
        const ref = try a.alloc(f32, n * p.m8.rows);
        try gpu.get(ref, d8);
        try testing.expectEqualSlices(u32, @ptrCast(ref), @ptrCast(host));
    }
    // matvecs: one x, both q6 matrices, one host-path round trip each
    {
        const x = try a.alloc(f32, cols);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        const yp = try a.alloc(f32, p.m6.rows);
        const yq = try a.alloc(f32, q.m6.rows);
        try testing.expect(gpu.matvecs(&.{ p.m6, q.m6 }, x, &.{ yp, yq }));
        try testing.expect(!gpu.failed);
        const dx = try gpu.allocF32(cols);
        const dp = try gpu.allocF32(p.m6.rows);
        const dq = try gpu.allocF32(q.m6.rows);
        defer for ([_]hal.DevPtr{ dx, dp, dq }) |d| gpu.freeDev(d);
        try gpu.put(dx, x);
        try gpu.mvDev(p.m6, dx, dp);
        try gpu.mvDev(q.m6, dx, dq);
        const rp = try a.alloc(f32, p.m6.rows);
        const rq = try a.alloc(f32, q.m6.rows);
        try gpu.get(rp, dp);
        try gpu.get(rq, dq);
        try testing.expectEqualSlices(u32, @ptrCast(rp), @ptrCast(yp));
        try testing.expectEqualSlices(u32, @ptrCast(rq), @ptrCast(yq));
    }
    try testing.expect(!gpu.failed);
}

test "q6 weights: no int8 activations or kernel falls back for that matrix, not for the run" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    try setup(gpu);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7272);
    const p = try makePair(arena.allocator(), prng.random(), 256, 512);
    try gpu.uploadQ6(p.m6);
    const x = try arena.allocator().alloc(f32, 512);
    const y = try arena.allocator().alloc(f32, 256);
    @memset(x, 1);
    // with int8 activations the host path runs on the GPU
    try testing.expect(gpu.matvec(p.m6, x, y));
    try testing.expect(!gpu.failed);
    // without them it returns false for that multiply (the CPU computes it), and keeps the GPU
    gpu.act8 = false;
    try testing.expect(!gpu.matvec(p.m6, x, y));
    try testing.expect(!gpu.matmats(&.{p.m6}, 1, x, &.{y}));
    try testing.expect(!gpu.failed);
    // the device step still says why (its caller has no CPU fallback): an error, not the int8 path
    const dx = try gpu.allocF32(512);
    defer gpu.freeDev(dx);
    const dy = try gpu.allocF32(256);
    defer gpu.freeDev(dy);
    try testing.expectError(error.Q6NeedsAct8, gpu.mvDev(p.m6, dx, dy));
    try testing.expectError(error.Q6NeedsAct8, gpu.mmDev(p.m6, 3, dx, dy));
    // and a missing specialized kernel is the same kind of fallback on CUDA, not a dead GPU
    // (Vulkan's packed matvec is generic across widths, so it still runs on the GPU)
    gpu.act8 = true;
    gpu.spec.model = null;
    try testing.expectEqual(hal.vulkan(), gpu.matvec(p.m6, x, y));
    try testing.expect(!gpu.failed);
    gpu.spec.model = &descr.qwen4_35b_a3b;
    try testing.expect(gpu.matvec(p.m6, x, y)); // later calls still use the GPU
    try testing.expect(!gpu.failed);
}

test "q6 upload: the switch's matrices go up as q6 at q6's size, excluded roles stay int8" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    try setup(gpu);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ckpt = model_zig.Checkpoint.init(testing.allocator);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(testing.allocator, &ckpt, tiny.config);
    defer model.deinit();
    prec.q6_test_any = true; // (the tiny model has no descriptor)
    defer prec.q6_test_any = false;

    // roles: only routers are excluded from q6 now that fused hc_up_mix4_q6 and mv_silu_q6_512 exist
    const l = &model.layers[0];
    try testing.expect(!prec.q6Excluded(&model, l.attn_hc.up) and !prec.q6Excluded(&model, l.mlp_hc.up));
    try testing.expect(!prec.q6Excluded(&model, l.moe.sh_down) and !prec.q6Excluded(&model, model.mixer.up));
    try testing.expect(prec.q6Excluded(&model, l.moe.router));
    try testing.expect(!prec.q6Excluded(&model, model.lm_head) and !prec.q6Excluded(&model, l.moe.sh_gate));
    try testing.expect(!prec.q6Excluded(&model, l.gdn.?.qkv) and !prec.q6Excluded(&model, l.attn_hc.down));
    try testing.expectEqual(Gpu.q8Ok(l.moe.sh_down), prec.q6Role(&model, l.moe.sh_down));
    try testing.expectEqual(Gpu.q8Ok(l.attn_hc.up), prec.q6Role(&model, l.attn_hc.up));

    // the plan's sizes drop with the switch on, by exactly the q8-to-q6 difference
    var total8: u64 = 0;
    var total6: u64 = 0;
    for (offload.classSizes(&model)) |z| total8 += z.q8;
    prec.trunk_q6 = true;
    defer prec.trunk_q6 = false;
    for (offload.classSizes(&model)) |z| total6 += z.q8;
    var list: std.ArrayList(Mat) = .empty;
    try offload.collect(a, &list, &model, false);
    var saved: u64 = 0;
    for (list.items) |m| if (prec.classOf(&model, m) != null and prec.q6Role(&model, m)) {
        saved += m.rows * (q8RowBytes(m.cols) - gz.q6gRowBytes(m.cols, 64));
    };
    try testing.expect(saved > 0);
    try testing.expectEqual(total8 - saved, total6);

    const s = try offload.upload(gpu, &model, .{ .q8 = true, .q6 = true, .reserve = 0 });
    var q6_bytes: u64 = 0;
    var n6: usize = 0;
    for (list.items) |m| {
        if (gpu.find(m) == null) continue;
        const want = prec.classOf(&model, m) != null and prec.q6Role(&model, m);
        try testing.expectEqual(want, gpu.residentQ6(m));
        if (want) {
            q6_bytes += m.rows * gz.q6gRowBytes(m.cols, 64);
            n6 += 1;
        } else if (Gpu.q8Ok(m) and prec.classOf(&model, m) != .router) try testing.expectEqual(@as(?bool, true), gpu.residentQ8(m));
    }
    try testing.expect(n6 > 0);
    try testing.expectEqual(q6_bytes, s.q6_bytes);
    try testing.expectEqual(Gpu.q8Ok(l.attn_hc.up), gpu.residentQ6(l.attn_hc.up));
    try testing.expectEqual(Gpu.q8Ok(l.moe.sh_down), gpu.residentQ6(l.moe.sh_down));
}

test "q6: a decoder with no descriptor (MTP's) keeps the trunk's kernel table" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(testing.allocator);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(testing.allocator, &ckpt, tiny.config);
    defer model.deinit();
    _ = try offload.upload(gpu, &model, .{ .reserve = 0 });
    // the trunk's descriptor, as gpu_opt.setup sets it for ZINC_TRUNK_Q6
    gpu.spec.model = &descr.qwen4_35b_a3b;
    prec.trunk_q6 = true;
    defer prec.trunk_q6 = false;
    const dev = try devstep.Dev.init(testing.allocator, gpu, &model);
    defer dev.deinit();
    // the tiny model matches no descriptor: q6's trunk table stays (q6 picks need it)
    try testing.expectEqual(&descr.qwen4_35b_a3b, gpu.spec.model);
}

test "q4 weights: n = 1, skinny, unpack, and upload roles match int8 of the same codes" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    try setup(gpu);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x94a7_4001);
    const rnd = prng.random();

    // Verify k_q4_unpack, mvs_q4q8 (RW=1, RW=2), mms_q4q8, and mmPacked against uploadQ8 of the
    // exact same quantized 4-bit codes & f16 scales on key model widths.
    for ([_][2]usize{ .{ 128, 512 }, .{ 1024, 2048 }, .{ 64, 4096 } }) |sh| {
        const rows = sh[0];
        const cols = sh[1];
        const raw = try a.alloc(u16, rows * cols);
        for (raw) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(rnd.floatNorm(f32));
        const m4: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };

        // Reference q8r64 bytes built by unpacking quantRowQ4G on CPU
        const rb4 = gz.q4gRowBytes(cols, 64);
        const rb8 = q8RowBytes(cols);
        const q4_buf = try a.alloc(u8, rows * rb4);
        const q8_ref = try a.alloc(u8, rows * rb8);
        @memset(q8_ref, 0);
        const frow = try a.alloc(f32, cols);
        for (0..rows) |r| {
            m4.row(r, frow);
            gz.quantRowQ4G(frow, q4_buf[r * rb4 ..][0..rb4], 64);
            const src = q4_buf[r * rb4 ..][0..rb4];
            const dst = q8_ref[r * rb8 ..][0..rb8];
            var j: usize = 0;
            while (j < cols) : (j += 8) {
                for (0..4) |k| {
                    const byte = src[j / 2 + k];
                    dst[j + k] = @bitCast(@as(i8, @intCast(@as(i32, byte & 15) - 8)));
                    dst[j + k + 4] = @bitCast(@as(i8, @intCast(@as(i32, byte >> 4) - 8)));
                }
            }
            @memcpy(dst[cols .. cols + 2 * (cols / 64)], src[cols / 2 .. cols / 2 + 2 * (cols / 64)]);
        }
        const m8: Mat = .{ .enc = .q8r64, .rows = rows, .cols = cols, .data = q8_ref };

        try gpu.uploadQ4(m4);
        try gpu.uploadQ8(m8);
        defer gpu.drop(m4);
        defer gpu.drop(m8);
        try testing.expect(gpu.residentQ4(m4));

        // n = 1 (RW=1 and RW=2), skinny n = 4, GEMM n = 20, and coop/TC GEMM n = 70
        for ([_]usize{ 1, 4, 20, 70 }) |n| {
            const xh = try a.alloc(f32, n * cols);
            for (xh) |*v| v.* = rnd.floatNorm(f32);
            const dx = try gpu.allocF32(n * cols);
            defer gpu.freeDev(dx);
            const dy4 = try gpu.allocF32(n * rows);
            defer gpu.freeDev(dy4);
            const dy8 = try gpu.allocF32(n * rows);
            defer gpu.freeDev(dy8);
            try gpu.put(dx, xh);
            const got4 = try a.alloc(f32, n * rows);
            const got8 = try a.alloc(f32, n * rows);
            if (n == 1) {
                try gpu.quantX(dx, cols);
                try gpu.mvDev(m4, dx, dy4);
                try gpu.mvDev(m8, dx, dy8);
            } else {
                try gpu.mmDev(m4, n, dx, dy4);
                try gpu.mmDev(m8, n, dx, dy8);
            }
            try gpu.get(got4, dy4);
            try gpu.get(got8, dy8);
            for (got4, got8) |x4, x8| {
                const diff = @abs(x4 - x8);
                try testing.expect(diff <= 1e-4 * @max(1.0, @abs(x8)));
            }
        }
    }
}
