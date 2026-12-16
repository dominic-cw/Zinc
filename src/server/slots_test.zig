const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const testdata = @import("../engine/testdata.zig");
const Image = @import("../engine/session.zig").Image;
const slots = @import("slots.zig");
const Slots = slots.Slots;

const Tiny = struct {
    ckpt: engine.Checkpoint,
    model: engine.Model,

    fn init(self: *Tiny) !void {
        self.ckpt = engine.Checkpoint.init(testing.allocator);
        errdefer self.ckpt.deinit();
        try self.ckpt.addSafetensors(testdata.model);
        self.model = try engine.Model.init(testing.allocator, &self.ckpt, testdata.config);
    }

    fn deinit(self: *Tiny) void {
        self.model.deinit();
        self.ckpt.deinit();
    }
};

/// One conversation's turns: the prompt grows by the reply (or another rendering of it).
const Conv = struct {
    prompt: std.ArrayList(u32) = .empty,
    images: []const Image = &.{},
    slot: ?*engine.Session = null,
    turns: usize = 0,

    fn deinit(c: *Conv) void {
        c.prompt.deinit(testing.allocator);
    }

    /// Run a turn in `sl`; the reply equals a fresh session's. Returns the tokens reused.
    fn turn(c: *Conv, sl: *Slots, settings: slots.Settings) !usize {
        const gpa = testing.allocator;
        const s = try sl.pick(c.prompt.items, c.images);
        defer sl.finish();
        const got = try s.generate(gpa, c.prompt.items, 4, null, .{});
        defer gpa.free(got);
        const reused = s.reused_tokens;
        var fresh = try engine.Session.init(gpa, sl.model, null);
        defer fresh.deinit();
        fresh.st.gpu = settings.gpu;
        fresh.st.dev = settings.dev;
        fresh.st.trunk = settings.dev;
        fresh.images = c.images;
        const want = try fresh.generate(gpa, c.prompt.items, 4, null, .{});
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, got);
        c.slot = s;
        // even turns: the reply as generated; odd: re-rendered (the snapshot's prefix)
        c.turns += 1;
        if (c.turns % 2 == 1) try c.prompt.appendSlice(gpa, got) else try c.prompt.appendSlice(gpa, &.{ 5, 6 });
        try c.prompt.append(gpa, 99);
        return reused;
    }
};

fn conv(tokens: []const u32) !Conv {
    var c: Conv = .{};
    try c.prompt.appendSlice(testing.allocator, tokens);
    return c;
}

test "slots: two alternating conversations each reuse their own prefix" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{}, 3, std.math.maxInt(usize));
    defer sl.deinit();
    var a = try conv(&.{ 11, 22, 33, 44, 55 });
    defer a.deinit();
    var b = try conv(&.{ 3, 141, 59, 26, 5, 35 });
    defer b.deinit();
    for (0..4) |round| {
        const ra = try a.turn(&sl, .{});
        const rb = try b.turn(&sl, .{});
        if (round == 0) {
            try testing.expectEqual(@as(usize, 0), ra + rb);
        } else {
            try testing.expect(ra > 0 and rb > 0);
        }
        try testing.expect(a.slot.? != b.slot.?);
    }
    try testing.expectEqual(@as(u64, 0), sl.evictions);
    const r = try sl.report(testing.allocator);
    defer testing.allocator.free(r);
    try testing.expect(std.mem.indexOf(u8, r, "\"requests\":4") != null);
}

test "slots: a third and fourth conversation evict the least recently used" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{}, 2, std.math.maxInt(usize));
    defer sl.deinit();
    var a = try conv(&.{ 11, 22, 33, 44, 55 });
    defer a.deinit();
    var b = try conv(&.{ 3, 141, 59, 26, 5, 35 });
    defer b.deinit();
    var c = try conv(&.{ 200, 201, 202 });
    defer c.deinit();
    var d = try conv(&.{ 7, 8, 9, 10 });
    defer d.deinit();
    _ = try a.turn(&sl, .{});
    _ = try b.turn(&sl, .{});
    _ = try a.turn(&sl, .{}); // b is now the least recently used
    try testing.expectEqual(@as(usize, 0), try c.turn(&sl, .{}));
    try testing.expectEqual(@as(u64, 1), sl.evictions);
    try testing.expect(try a.turn(&sl, .{}) > 0); // a kept its slot
    try testing.expectEqual(@as(usize, 0), try d.turn(&sl, .{})); // evicts c
    try testing.expectEqual(@as(usize, 0), try b.turn(&sl, .{})); // b is gone: from scratch
    try testing.expectEqual(@as(u64, 3), sl.evictions);
}

test "slots: over the budget the least recently used slots go, never the serving one" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{}, 3, std.math.maxInt(usize));
    defer sl.deinit();
    var a = try conv(&.{ 11, 22, 33, 44, 55 });
    defer a.deinit();
    var b = try conv(&.{ 3, 141, 59, 26, 5, 35 });
    defer b.deinit();
    _ = try a.turn(&sl, .{});
    const one = sl.usedBytes();
    try testing.expect(one > 0);
    sl.budget = one + one / 2; // room for a only
    _ = try b.turn(&sl, .{});
    try testing.expectEqual(@as(u64, 1), sl.evictions);
    try testing.expect(sl.usedBytes() <= sl.budget);
    try testing.expectEqual(@as(usize, 0), try a.turn(&sl, .{})); // evicted: from scratch
    // a budget too small for anything still serves (and keeps) the active slot
    sl.budget = 0;
    try testing.expect(try a.turn(&sl, .{}) > 0);
    try testing.expectEqual(@as(usize, 1), live(&sl));
}

fn live(sl: *Slots) usize {
    var n: usize = 0;
    for (sl.sessions) |s| n += @intFromBool(s != null);
    return n;
}

test "slots: a prompt the session would refuse evicts nothing" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{ .max_context = 16 }, 1, std.math.maxInt(usize));
    defer sl.deinit();
    var a = try conv(&.{ 11, 22, 33, 44, 55 });
    defer a.deinit();
    _ = try a.turn(&sl, .{});
    const long: [16]u32 = @splat(3);
    try testing.expectError(error.ContextTooLong, sl.pick(&long, &.{}));
    try testing.expectError(error.EmptyPrompt, sl.pick(&.{}, &.{}));
    try testing.expectEqual(@as(u64, 0), sl.evictions);
    try testing.expect(try a.turn(&sl, .{}) > 0);
}

test "slots: a request never continues another conversation's state" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{}, 2, std.math.maxInt(usize));
    defer sl.deinit();
    var a = try conv(&.{ 11, 22, 33, 44, 55 });
    defer a.deinit();
    _ = try a.turn(&sl, .{});
    _ = try a.turn(&sl, .{});
    const a_hist = try testing.allocator.dupe(u32, a.slot.?.history.items);
    defer testing.allocator.free(a_hist);
    // shares a's first tokens, then differs: a free slot, from scratch, and a untouched
    var b = try conv(&.{ 11, 22, 33, 77 });
    defer b.deinit();
    try testing.expectEqual(@as(usize, 0), try b.turn(&sl, .{}));
    try testing.expect(b.slot.? != a.slot.?);
    try testing.expectEqualSlices(u32, a_hist, a.slot.?.history.items);
    // with no free slot the least recently used one (a) is reset, not continued
    var c = try conv(&.{ 11, 22, 33, 45 });
    defer c.deinit();
    _ = try b.turn(&sl, .{});
    try testing.expectEqual(@as(usize, 0), try c.turn(&sl, .{}));
    try testing.expectEqual(@as(usize, 0), try a.turn(&sl, .{}));
}

test "slots: with no free slot a diverged prompt picks the slot it shares the longest prefix with" {
    // A client that rewrites an early turn (compaction, edited system prompt) matches
    // no slot exactly, yet one slot still holds the longest common prefix: with a
    // periodic prefix cache the reuse then cuts the re-prefill to after the edit.
    // Evicting the least recently used slot instead loses that whole shared prefix.
    // (With a free slot the free slot still wins, as before.)
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{}, 2, std.math.maxInt(usize));
    defer sl.deinit();
    var a = try conv(&.{ 11, 22, 33, 44, 55 });
    defer a.deinit();
    var b = try conv(&.{ 3, 141, 59, 26, 5, 35 });
    defer b.deinit();
    _ = try a.turn(&sl, .{});
    _ = try a.turn(&sl, .{}); // slot 0: history past token 3, then diverges below
    const a_slot = a.slot.?;
    _ = try b.turn(&sl, .{}); // slot 1: every slot taken now
    _ = try a.turn(&sl, .{}); // a is the most recently used again
    var c = try conv(&.{ 11, 22, 33, 77 });
    defer c.deinit();
    try testing.expectEqual(@as(usize, 0), try c.turn(&sl, .{}));
    try testing.expect(c.slot.? == a_slot); // the shared prefix's slot, not an eviction
    try testing.expectEqual(@as(u64, 0), sl.evictions);
}

test "slots: a diverged prompt under a tight budget evicts the LRU slot, not the LCP one" {
    // The LCP pick must not break the kv-budget invariant: room for one conversation,
    // the LCP slot is the most recently used, a different slot is least recently used.
    // A diverged prompt that needs a whole new prefill still evicts the LRU slot (as
    // before); taking the LCP slot and then evicting the MRU-adjacent one in enforce
    // would evict the wrong conversation and break the budget for one extra turn.
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{}, 3, std.math.maxInt(usize));
    defer sl.deinit();
    var a = try conv(&.{ 11, 22, 33, 44, 55 });
    defer a.deinit();
    var b = try conv(&.{ 3, 141, 59, 26, 5, 35 });
    defer b.deinit();
    _ = try a.turn(&sl, .{});
    const a_slot = a.slot.?;
    _ = try b.turn(&sl, .{});
    var d = try conv(&.{ 200, 201, 202, 203 });
    defer d.deinit();
    _ = try d.turn(&sl, .{}); // all three slots live
    try testing.expectEqual(@as(usize, 3), live(&sl));
    _ = try b.turn(&sl, .{}); // b: middle
    _ = try a.turn(&sl, .{}); // a (the LCP slot for c): most recently used
    sl.budget = sl.usedBytes() - 1; // just under three conversations: two fit
    var c = try conv(&.{ 11, 22, 33, 77 }); // shares a's first tokens, then diverges
    defer c.deinit();
    try testing.expectEqual(@as(usize, 0), try c.turn(&sl, .{}));
    // pre-fix: c took a's (MRU, LCP) slot and enforce then evicted d, the LRU:
    // a's live conversation is gone. The invariant wants the LRU slot taken
    // (d), a kept, and exactly one eviction for c's turn.
    try testing.expect(c.slot.? != a_slot); // the LRU slot (d) went, not a (MRU)
    try testing.expect(sl.usedBytes() <= sl.budget);
    try testing.expect(try a.turn(&sl, .{}) > 0); // a survived c's turn
}

test "slots: the same tokens with another image get their own slot" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const gpa = testing.allocator;
    const H = t.model.cfg.hidden_size;
    const emb = try gpa.alloc(f32, 4 * H);
    defer gpa.free(emb);
    for (emb, 0..) |*e, i| e.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    const img_a = [_]Image{.{ .start = 2, .h = 1, .w = 2, .emb = emb[0 .. 2 * H], .hash = 1 }};
    const img_b = [_]Image{.{ .start = 2, .h = 1, .w = 2, .emb = emb[2 * H ..], .hash = 2 }};
    var sl = try Slots.init(gpa, &t.model, .{}, 2, std.math.maxInt(usize));
    defer sl.deinit();
    var a = try conv(&.{ 11, 22, 7, 7, 33 });
    defer a.deinit();
    a.images = &img_a;
    var b = try conv(&.{ 11, 22, 7, 7, 33 });
    defer b.deinit();
    b.images = &img_b;
    for (0..3) |round| {
        const ra = try a.turn(&sl, .{});
        const rb = try b.turn(&sl, .{});
        try testing.expect(a.slot.? != b.slot.?);
        if (round > 0) try testing.expect(ra > 0 and rb > 0);
    }
    try testing.expectEqual(@as(u64, 0), sl.evictions);
}

test "slots: alternating conversations with a shared MTP drafter keep plain outputs" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(try @import("../engine/mtp.zig").tinyMtpFile(arena.allocator(), t.model.cfg));
    var head = try engine.Mtp.init(gpa, &t.model, &ckpt);
    defer head.deinit();
    var drafter = try engine.spec.MtpDrafter.init(gpa, &head);
    defer drafter.deinit(gpa);
    const settings: slots.Settings = .{ .speculative = .{ .drafter = drafter.drafter(), .max_draft = 3 }, .prefill_chunk = 5 };
    var sl = try Slots.init(gpa, &t.model, settings, 2, std.math.maxInt(usize));
    defer sl.deinit();
    var a = try conv(&.{ 11, 22, 33, 44, 55, 66, 77 });
    defer a.deinit();
    var b = try conv(&.{ 3, 141, 59, 26, 5, 35, 89, 79 });
    defer b.deinit();
    for (0..3) |round| {
        const ra = try a.turn(&sl, settings);
        const rb = try b.turn(&sl, settings);
        if (round > 0) try testing.expect(ra > 0 and rb > 0);
    }
    try testing.expect(a.slot.?.spec_stats.drafted > 0);
}

test "slots: on the GPU-resident trunk each slot's GDN state goes up for its decode only" {
    const gpa = testing.allocator;
    const gpu = engine.Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    _ = try @import("../engine/offload.zig").upload(gpu, &t.model, .{ .reserve = 0 });
    const dev = try engine.devstep.Dev.init(gpa, gpu, &t.model);
    defer dev.deinit();
    const settings: slots.Settings = .{ .gpu = gpu, .dev = dev };
    var sl = try Slots.init(gpa, &t.model, settings, 2, std.math.maxInt(usize));
    defer sl.deinit();
    var a = try conv(&.{ 11, 22, 33, 44, 55 });
    defer a.deinit();
    var b = try conv(&.{ 3, 141, 59, 26, 5, 35 });
    defer b.deinit();
    // each reply equals a fresh session's on the same Dev: b's decode never sees a's state
    for (0..3) |round| {
        const ra = try a.turn(&sl, settings);
        const rb = try b.turn(&sl, settings);
        if (round > 0) try testing.expect(ra > 0 and rb > 0);
    }
    try testing.expect(!gpu.failed);
}

test "slots: the default budget holds one conversation at least, n at most" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const one = slots.perConversation(&t.model, 1024);
    try testing.expect(one > 0);
    try testing.expectEqual(one, slots.defaultBudget(&t.model, 1024, 3, 0));
    try testing.expectEqual(3 * one, slots.defaultBudget(&t.model, 1024, 3, std.math.maxInt(usize)));
    try testing.expectEqual(2 * one, slots.defaultBudget(&t.model, 1024, 3, 4 * one));
    // a 1M cap: half the free RAM, at least one working-size conversation, not 1M's worth
    const work = slots.perConversation(&t.model, engine.placement.working);
    try testing.expectEqual(work, slots.defaultBudget(&t.model, 1 << 20, 3, 0));
    try testing.expectEqual(2 * work, slots.defaultBudget(&t.model, 1 << 20, 3, 4 * work));
}

test "slots: setBudget drops idle slots but the latest; the hook brackets requests" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{}, 3, std.math.maxInt(usize));
    defer sl.deinit();
    const H = struct {
        in: i32 = 0,
        n: u32 = 0,
        fn enter(p: *anyopaque) void {
            const h: *@This() = @ptrCast(@alignCast(p));
            h.in += 1;
            h.n += 1;
        }
        fn leave(p: *anyopaque) void {
            const h: *@This() = @ptrCast(@alignCast(p));
            h.in -= 1;
        }
    };
    var h: H = .{};
    sl.hook = .{ .ctx = &h, .enter = H.enter, .leave = H.leave };
    var a = try conv(&.{ 11, 22, 33, 44, 55 });
    defer a.deinit();
    var b = try conv(&.{ 3, 141, 59, 26, 5, 35 });
    defer b.deinit();
    _ = try a.turn(&sl, .{});
    _ = try b.turn(&sl, .{});
    try testing.expectError(error.EmptyPrompt, sl.pick(&.{}, &.{}));
    try testing.expectEqual(@as(i32, 0), h.in);
    try testing.expectEqual(@as(u32, 2), h.n);
    const full = sl.budget;
    sl.setBudget(0);
    try testing.expectEqual(@as(u64, 1), sl.evictions);
    try testing.expect(try b.turn(&sl, .{}) > 0); // b was the latest: kept
    sl.setBudget(full);
    try testing.expectEqual(@as(usize, 0), try a.turn(&sl, .{}));
    try testing.expectEqual(@as(u64, 1), sl.evictions);
}

test "slots: dropIdle spares a busy slot (the RAM-reclaim guard)" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{}, 3, std.math.maxInt(usize));
    defer sl.deinit();
    var a = try conv(&.{ 11, 22, 33, 44, 55 });
    defer a.deinit();
    var b = try conv(&.{ 3, 141, 59, 26, 5, 35 });
    defer b.deinit();
    _ = try a.turn(&sl, .{});
    _ = try b.turn(&sl, .{});
    const bi = sl.pickIndex(b.prompt.items, &.{}) catch unreachable;
    try testing.expect(!sl.dropIdle(bi)); // busy mid-request: kept
    try testing.expect(sl.sessions[bi] != null);
    sl.release(bi);
    try testing.expect(sl.dropIdle(bi)); // idle now: dropped
    try testing.expect(sl.sessions[bi] == null);
}

// The side-request exception keys on the newcomer's prompt: a long new conversation in a
// fresh slot (its recorded history is still 0) evicts the long idle one at pick, as before.
test "slots: a long newcomer in a fresh slot still evicts the long idle conversation at pick" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{}, 3, std.math.maxInt(usize));
    defer sl.deinit();
    var la: [300]u32 = undefined;
    for (&la, 0..) |*v, i| v.* = @intCast((i * 37 + 5) % 250);
    var a = try conv(&la);
    defer a.deinit();
    _ = try a.turn(&sl, .{});
    const one = sl.usedBytes();
    sl.budget = one + one / 2; // room for a only
    var lc: [300]u32 = undefined;
    for (&lc, 0..) |*v, i| v.* = @intCast((i * 53 + 11) % 250 + 1);
    _ = try sl.pick(&lc, &.{});
    defer sl.finish();
    try testing.expectEqual(@as(u64, 1), sl.evictions); // before c's prefill, not after it
}

// A lowered budget (the governor's setBudget) has no side-request exception: a long idle
// conversation goes even when the latest slot is a short request.
test "slots: setBudget reclaims a long idle conversation when the latest is short" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{}, 3, std.math.maxInt(usize));
    defer sl.deinit();
    var la: [300]u32 = undefined;
    for (&la, 0..) |*v, i| v.* = @intCast((i * 37 + 5) % 250);
    var a = try conv(&la);
    defer a.deinit();
    var b = try conv(&.{ 3, 141, 59, 26, 5, 35 });
    defer b.deinit();
    _ = try a.turn(&sl, .{});
    _ = try b.turn(&sl, .{});
    sl.setBudget(0);
    try testing.expectEqual(@as(u64, 1), sl.evictions); // a went; b, the latest, stays
    try testing.expect(try b.turn(&sl, .{}) > 0);
}

// Harnesses send several side requests between turns (title, then summary): the second
// one must take the first one's slot, not the long conversation's.
test "slots: two side requests in a row keep the long conversation" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var sl = try Slots.init(testing.allocator, &t.model, .{}, 3, std.math.maxInt(usize));
    defer sl.deinit();
    var la: [300]u32 = undefined;
    for (&la, 0..) |*v, i| v.* = @intCast((i * 37 + 5) % 250);
    var a = try conv(&la);
    defer a.deinit();
    var b = try conv(&.{ 3, 141, 59, 26, 5, 35 });
    defer b.deinit();
    var c = try conv(&.{ 200, 201, 202 });
    defer c.deinit();
    _ = try a.turn(&sl, .{});
    sl.budget = sl.usedBytes(); // one conversation
    _ = try b.turn(&sl, .{});
    _ = try c.turn(&sl, .{});
    try testing.expect(try a.turn(&sl, .{}) > 0); // a kept its slot through both
}
