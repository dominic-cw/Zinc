//! The thinking budget on the tiny model: the bridge and </think> go in at the cap, the
//! reply carries on from the same state, and the answer cap cuts it.
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const testdata = @import("testdata.zig");
const Session = @import("session.zig").Session;
const Budget = @import("think_budget.zig").Budget;

const Rec = struct {
    ids: std.ArrayList(u32) = .empty,
    fn on(r: *Rec, id: u32) !void {
        try r.ids.append(testing.allocator, id);
    }
};

test "at the cap the bridge and </think> go in; only they are prefilled" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55, 66, 77 };

    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    const free = try plain.generate(gpa, &prompt, 12, null, .{});
    defer gpa.free(free);
    try testing.expect(free.len >= 4);
    // an end token the model does not pick by itself
    var end: u32 = 3;
    while (std.mem.indexOfScalar(u32, free, end) != null) end += 1;

    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    const bridge = [_]u32{ 5, 6 };
    var b: Budget = .{ .limit = 3, .end = end, .bridge = &bridge, .answer = 4 };
    s.think = &b;
    var r: Rec = .{};
    defer r.ids.deinit(gpa);
    const n = try s.generateStream(gpa, &prompt, 40, null, .{}, &r, Rec.on);
    try testing.expectEqual(n, r.ids.items.len);
    try testing.expect(s.think == &b);
    try testing.expect(b.cut);
    try testing.expectEqual(@as(usize, 3), b.thought);
    // greedy: the same first tokens, then the injected ones, then up to 4 answer tokens
    try testing.expectEqualSlices(u32, free[0..3], r.ids.items[0..3]);
    try testing.expectEqualSlices(u32, &.{ 5, 6, end }, r.ids.items[3..6]);
    try testing.expect(r.ids.items.len <= 6 + 4);
    try testing.expect(r.ids.items.len > 6); // never ends on the bridge: an answer follows
    if (b.answered == 4) try testing.expect(s.truncated);
    // the continuation reused the whole first part
    try testing.expectEqual(prompt.len + 3, s.reused_tokens);
    // the end-of-prompt snapshot is still the user's prompt (/retry comes back to it)
    try testing.expectEqualSlices(u32, &prompt, s.snap_tokens.items);
    try testing.expectEqualSlices(u32, &prompt, s.history.items[0..prompt.len]);
    try testing.expectEqualSlices(u32, r.ids.items[0..6], s.history.items[prompt.len..][0..6]);

    // a model that ends thinking by itself gets no bridge
    var s2 = try Session.init(gpa, &model, null);
    defer s2.deinit();
    var b2: Budget = .{ .limit = 50, .end = free[1], .bridge = &bridge };
    s2.think = &b2;
    var r2: Rec = .{};
    defer r2.ids.deinit(gpa);
    _ = try s2.generateStream(gpa, &prompt, 12, null, .{}, &r2, Rec.on);
    try testing.expect(!b2.cut);
    try testing.expectEqualSlices(u32, free, r2.ids.items);
}

test "answer now closes the thinking with the bridge; pressing nothing changes nothing" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55, 66, 77 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    const free = try plain.generate(gpa, &prompt, 12, null, .{});
    defer gpa.free(free);
    var end: u32 = 3;
    while (std.mem.indexOfScalar(u32, free, end) != null) end += 1;
    const bridge = [_]u32{ 5, 6 };
    // not pressing: identical to the plain reply (no bridge, no cut)
    {
        var s = try Session.init(gpa, &model, null);
        defer s.deinit();
        var flag = std.atomic.Value(bool).init(false);
        var b: Budget = .{ .limit = 50, .end = end, .bridge = &bridge, .answer = 50, .answer_now = &flag };
        s.think = &b;
        var r: Rec = .{};
        defer r.ids.deinit(gpa);
        _ = try s.generateStream(gpa, &prompt, 12, null, .{}, &r, Rec.on);
        try testing.expect(!b.cut and !b.asked); // its own answer budget: the 50 cap stands, the flag never set
        try testing.expectEqualSlices(u32, free, r.ids.items);
    }
    // pressing after 2 thinking tokens: bridge + </think>, then an answer follows
    {
        var s = try Session.init(gpa, &model, null);
        defer s.deinit();
        var flag = std.atomic.Value(bool).init(false);
        var b: Budget = .{ .limit = 5000, .end = end, .bridge = &bridge, .answer = 6, .answer_now = &flag };
        s.think = &b;
        const Setter = struct {
            flag: *std.atomic.Value(bool),
            n: usize = 0,
            fn on(self: *@This(), id: u32) !void {
                _ = id;
                self.n += 1;
                if (self.n >= 3) self.flag.store(true, .release);
            }
        };
        var setter: Setter = .{ .flag = &flag };
        // drive through a wrapper on_token that flips the flag after 2 tokens, then records
        const Wrap = struct {
            setter: *Setter,
            rec: *Rec,
            fn on(w: *@This(), id: u32) !void {
                try w.setter.on(id);
                try w.rec.on(id);
            }
        };
        var rec: Rec = .{};
        defer rec.ids.deinit(gpa);
        var wrap: Wrap = .{ .setter = &setter, .rec = &rec };
        _ = try s.generateStream(gpa, &prompt, 40, null, .{}, &wrap, Wrap.on);
        try testing.expect(b.cut and b.asked);
        try testing.expect(b.thought < 5000);
        try testing.expect(std.mem.indexOfScalarPos(u32, rec.ids.items, 0, end) != null);
        const at = std.mem.indexOfScalarPos(u32, rec.ids.items, 0, end).?;
        try testing.expect(at >= 2 and rec.ids.items.len > at + 1); // an answer after </think>
    }
}

test "under one shared cap the thinking leaves room: an answer always follows" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55, 66, 77 };
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    const bridge = [_]u32{ 5, 6 };
    // a thinking cap far over the whole request cap (no separate answer budget)
    const free = try s.generate(gpa, &prompt, 12, null, .{});
    defer gpa.free(free);
    var end: u32 = 3; // an end token the model does not pick by itself
    while (std.mem.indexOfScalar(u32, free, end) != null) end += 1;
    var b: Budget = .{ .limit = 5000, .end = end, .bridge = &bridge };
    s.think = &b;
    var r: Rec = .{};
    defer r.ids.deinit(gpa);
    _ = try s.generateStream(gpa, &prompt, 20, null, .{}, &r, Rec.on);
    try testing.expect(b.cut);
    try testing.expect(b.thought < 20 - 3);
    // thinking, bridge, </think>, then answer tokens
    try testing.expect(r.ids.items.len > b.thought + bridge.len + 1);
}

test "past the cap's bridge the thinking's presence penalty is off" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55, 66, 77 };
    const bridge = [_]u32{ 5, 6 };
    const limit = 8;
    var probe = try Session.init(gpa, &model, null);
    defer probe.deinit();
    const free = try probe.generate(gpa, &prompt, 60, null, .{ .presence_penalty = 100 });
    defer gpa.free(free);
    var end: u32 = 7; // never picked, so only the cap closes the thinking
    while (std.mem.indexOfScalar(u32, free, end) != null) end += 1;

    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    var b: Budget = .{ .limit = limit, .end = end, .bridge = &bridge };
    s.think = &b;
    var r: Rec = .{};
    defer r.ids.deinit(gpa);
    _ = try s.generateStream(gpa, &prompt, 40, null, .{ .think = .{ .presence = 100, .end = end } }, &r, Rec.on);
    try testing.expect(b.cut);
    try testing.expectEqualSlices(u32, free[0..limit], r.ids.items[0..limit]); // penalised thinking
    // the answer: plain greedy after the prompt, the thinking and the bridge
    const at = limit + bridge.len + 1;
    const full = try std.mem.concat(gpa, u32, &.{ &prompt, r.ids.items[0..at] });
    defer gpa.free(full);
    var fresh = try Session.init(gpa, &model, null);
    defer fresh.deinit();
    const tail = try fresh.generate(gpa, full, r.ids.items.len - at, null, .{});
    defer gpa.free(tail);
    try testing.expectEqualSlices(u32, tail, r.ids.items[at..]);
}
