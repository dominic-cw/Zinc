//! The repeat guard in the scheduler sees accepted draft tokens, as on the serial
//! path: a drafted looping reply ends at the same produced count as without a drafter.
const std = @import("std");
const repeat_guard = @import("../tok/repeat_guard.zig");
const testing = std.testing;
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const sch = @import("scheduler_test.zig");

fn runOnce(rig: *sch.Rig, drafts: bool, plain: []const u32) !struct { got: []u32, looping: bool, accepted: u64 } {
    const gpa = testing.allocator;
    const p = sch.long[0..24];
    const ps = [_][]const u32{p};
    const rs = [_][]const u32{plain};
    var oracle: sch.Oracle = .{ .prompts = &ps, .replies = &rs, .wrong = 99 };
    var set = rig.settings();
    if (drafts) set.speculative = .{ .drafter = oracle.drafter(), .max_draft = 3 };
    var slots = try Slots.init(gpa, &rig.model, set, 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    try s.start();
    var one = [_]sch.Client{.{ .prompt = p, .max = 200, .params = .{ .temperature = 0, .frequency_penalty = -2 }, .guard_repeat = true }};
    defer one[0].got.deinit(gpa);
    try sch.runAll(s, &rig.model, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
    return .{ .got = try gpa.dupe(u32, one[0].got.items), .looping = one[0].looping, .accepted = s.accepted };
}

test "scheduler: the repeat guard sees accepted draft tokens (drafted loop ends as undrafted)" {
    const gpa = testing.allocator;
    // the tiny model's loop, cut at its first 3 copies (the tokens a real loop must run: repeat_guard's tests)
    const cover = repeat_guard.short_cover;
    repeat_guard.short_cover = 0;
    defer repeat_guard.short_cover = cover;
    var rig: sch.Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const p = sch.long[0..24];
    const plain_client: sch.Client = .{ .prompt = p, .max = 200, .params = .{ .temperature = 0, .frequency_penalty = -2 } };
    const plain = try sch.aloneOn(gpa, &rig.model, rig.gpu, rig.dev, &plain_client);
    defer gpa.free(plain);
    const undrafted = try runOnce(&rig, false, plain);
    defer gpa.free(undrafted.got);
    try testing.expect(undrafted.looping);
    try testing.expect(undrafted.got.len < 200); // the guard, not the budget, ended it
    const drafted = try runOnce(&rig, true, plain);
    defer gpa.free(drafted.got);
    try testing.expect(drafted.accepted > 0); // drafts really were accepted
    try testing.expect(drafted.looping);
    // the guard saw every accepted token: it stops at the same produced count
    try testing.expectEqualSlices(u32, undrafted.got, drafted.got);
}
