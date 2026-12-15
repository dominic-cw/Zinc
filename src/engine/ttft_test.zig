//! ZINC_TTFT_PROF's breakdown on the tiny model: the CPU prefill path (backend-neutral,
//! no GPU needed) and the GPU-resident trunk (skipped without one).
const std = @import("std");
const testing = std.testing;
const mz = @import("model.zig");
const tiny = @import("testdata.zig");
const ttft = @import("ttft.zig");

test "TTFT lookup phase measures the prefix lookup, not prefill" {
    const was = ttft.enabled;
    defer ttft.enabled = was;
    ttft.enabled = true;
    ttft.begin();
    try std.Io.sleep(testing.io, .fromMilliseconds(20), .awake);
    ttft.add(.lookup, ttft.lookupStart());
    try std.Io.sleep(testing.io, .fromMilliseconds(20), .awake);
    try testing.expect(ttft.acc[@backingInt(ttft.Phase.lookup)] < 40 * std.time.ns_per_ms);
}

test "TTFT phases on the tiny model: a short turn, then one that reuses it" {
    const gpa = testing.allocator;
    const gpu = mz.Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try mz.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    _ = try mz.offload.upload(gpu, &model, .{ .reserve = 0 });
    const dev = try mz.devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();
    var s = try mz.Session.init(gpa, &model, null);
    defer s.deinit();
    s.st.gpu = gpu;
    s.st.trunk = dev;
    s.st.dev = dev;
    const was = ttft.enabled;
    defer ttft.enabled = was;
    ttft.enabled = true;
    var prompt: [30]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(7 + i * 5);
    for ([_]usize{ 23, 30 }) |n| {
        ttft.begin();
        const out = try s.generate(gpa, prompt[0..n], 3, null, .{});
        gpa.free(out);
    }
    try testing.expectEqual(@as(usize, 23), s.reused_tokens);
}
