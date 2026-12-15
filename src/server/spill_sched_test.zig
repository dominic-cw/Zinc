//! The prefix-cache eviction spill runs on the saver's thread, never the scheduler's:
//! an entry evicted by the tiny budget is written by the helper, and stop drains it.
const std = @import("std");
const testing = std.testing;
const Session = @import("../engine/model.zig").Session;
const ConvStore = @import("../engine/conv_store.zig").Store;
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const sch = @import("scheduler_test.zig");

const Spy = struct {
    var s: ?*Scheduler = null;
    var saves: std.atomic.Value(u32) = .init(0);
    var on_sched: std.atomic.Value(bool) = .init(false);

    fn hook(_: u64, _: u64) void {
        if (std.Thread.getCurrentId() == s.?.tid.load(.acquire)) on_sched.store(true, .release);
        _ = saves.fetchAdd(1, .acq_rel);
    }
};

test "scheduler: a spilled prefix is written off its thread and survives stop" {
    const gpa = testing.allocator;
    var rig: sch.Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir);
    var store = ConvStore.init(testing.io, gpa, dir, 1, 1 << 40);
    store.min_tokens = 0;
    var set = rig.settings();
    set.conv = &store;
    set.prefill_chunk = 256;
    set.max_context = 4096;
    var slots = try Slots.init(gpa, &rig.model, set, 1, std.math.maxInt(usize));
    defer slots.deinit();
    // prefix_every=256: prefill leaves periodic entries on the scheduler thread.
    // Shrunk to nothing (the idle sweep's eviction), they spill through the saver.
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 512, .prefix_budget = 1 << 62, .prefix_every = 256, .conv_idle_ns = 0 });
    defer s.destroy();
    Spy.s = s;
    Spy.saves.store(0, .release);
    Spy.on_sched.store(false, .release);
    ConvStore.on_save = Spy.hook;
    defer ConvStore.on_save = null;
    try s.start();
    while (s.tid.load(.acquire) == 0) std.Thread.yield() catch {};

    var p: [1202]u32 = undefined;
    for (&p, 0..) |*t, i| t.* = @intCast((i * 13 + 5) % 250);
    var one = [_]sch.Client{.{ .prompt = p[0..600], .max = 2 }};
    defer one[0].got.deinit(gpa);
    try testing.expect(s.cache.min_len <= 600); // the end-of-prompt share is kept
    try sch.runAll(s, &rig.model, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
    try testing.expect(s.cache.entries.items.len >= 1);
    store.min_tokens = 2048; // the sweep's saveConv stays out of this test: only the eviction spill may write
    // the idle sweep's eviction, on the scheduler thread (conv_idle_ns=0): it
    // shrinks the cache to nothing when idle; wait for it to spill there.
    // Spy.saves may lag spilled by the helper's write, but on_sched never waits:
    // a synchronous spill would already have set it by the time spilled moves.
    var spun: usize = 0;
    while (s.cache.spilled == 0 and spun < 200_000) : (spun += 1) std.Io.sleep(testing.io, .fromMilliseconds(5), .awake) catch {};
    var two = [_]sch.Client{.{ .prompt = p[0..1200], .max = 2 }};
    defer two[0].got.deinit(gpa);
    try sch.runAll(s, &rig.model, &two);
    try testing.expectEqual(@as(?anyerror, null), two[0].err);
    s.stop(); // stop drains the queued spill before it returns
    try testing.expect(!Spy.on_sched.load(.acquire));
    try testing.expect(Spy.saves.load(.acquire) >= 1);
    try testing.expect(s.cache.spilled >= 1);
    // the files resume a fresh session, as synchronous spills did: the spilled
    // periodic entries cover prompt[0..256] and prompt[0..512]
    var b = try Session.init(gpa, &rig.model, null);
    defer b.deinit();
    b.conv = &store;
    const got = try b.generate(gpa, p[0..1200], 3, null, .{});
    defer gpa.free(got);
    try testing.expect(b.reused_tokens >= 256);
    var fresh = try Session.init(gpa, &rig.model, null);
    defer fresh.deinit();
    const want = try fresh.generate(gpa, p[0..1200], 3, null, .{});
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, got);
}
