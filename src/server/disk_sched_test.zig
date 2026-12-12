//! The disk cache under the scheduler: an agent's long turns are saved off the scheduler's
//! thread, at most one save a gap, and a fresh session still resumes from the file.
const std = @import("std");
const testing = std.testing;
const Session = @import("../engine/model.zig").Session;
const disk_cache = @import("../engine/disk_cache.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const sch = @import("scheduler_test.zig");

/// What disk_cache's hook saw: saves, and whether one ran on the scheduler's thread.
const Spy = struct {
    var s: ?*Scheduler = null;
    var saves: std.atomic.Value(u32) = .init(0);
    var on_sched: std.atomic.Value(bool) = .init(false);

    fn hook(_: u64, _: u64) void {
        if (std.Thread.getCurrentId() == s.?.tid.load(.acquire)) on_sched.store(true, .release);
        _ = saves.fetchAdd(1, .acq_rel);
    }
};

test "scheduler: long turns save to disk off its thread, one a gap, and resume" {
    const gpa = testing.allocator;
    var rig: sch.Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir);
    var set = rig.settings();
    set.prefill_chunk = 256;
    set.disk = .{ .io = testing.io, .dir = dir, .variant = 42 };
    var slots = try Slots.init(gpa, &rig.model, set, 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 512 });
    defer s.destroy();
    Spy.s = s;
    Spy.saves.store(0, .release);
    Spy.on_sched.store(false, .release);
    disk_cache.on_save = Spy.hook;
    defer disk_cache.on_save = null;
    try s.start();

    // an agent's three turns, each adding 1,100 tokens (a save needs 1,024 new)
    var p: [3302]u32 = undefined;
    for (&p, 0..) |*t, i| t.* = @intCast((i * 13 + 5) % 250);
    for ([_]usize{ 1100, 2200, 3300 }) |n| {
        var one = [_]sch.Client{.{ .prompt = p[0..n], .max = 2 }};
        defer one[0].got.deinit(gpa);
        try sch.runAll(s, &rig.model, &one);
        try testing.expectEqual(@as(?anyerror, null), one[0].err);
    }
    var waited: usize = 0; // the save may still be writing
    while (Spy.saves.load(.acquire) == 0 and waited < 3000) : (waited += 1) std.Io.sleep(testing.io, .fromMilliseconds(10), .awake) catch {};
    s.stop();
    try testing.expect(!Spy.on_sched.load(.acquire));
    try testing.expectEqual(@as(u32, 1), Spy.saves.load(.acquire));

    // a restart: a fresh session resumes from the file and answers as a fresh prefill does
    var b = try Session.init(gpa, &rig.model, null);
    defer b.deinit();
    b.disk = .{ .io = testing.io, .dir = dir, .variant = 42 };
    const got = try b.generate(gpa, &p, 3, null, .{});
    defer gpa.free(got);
    try testing.expectEqual(@as(u64, 1), b.disk_loads);
    var fresh = try Session.init(gpa, &rig.model, null);
    defer fresh.deinit();
    const want = try fresh.generate(gpa, &p, 3, null, .{});
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, got);
}
