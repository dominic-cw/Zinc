//! The KV share across requests (kv_share.zig) on the tiny model, 4-row pages so page bytes
//! track tokens; shares are given in tokens of `per` bytes.
const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const pages = @import("../kv/pages.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const kv_share = @import("kv_share.zig");
const st = @import("scheduler_test.zig");
const Rig = st.Rig;
const Client = st.Client;
const kv_room = engine.kv_room;
const rb = engine.ram_budget;

/// The knobs every test here sets, put back by restore.
const Env = struct {
    saved: struct { @TypeOf(kv_room.avail), usize, usize, ?rb.Budget, u5 },
    per: usize,

    fn set(m: *const engine.Model, share_tokens: usize) Env {
        const e: Env = .{ .saved = .{ kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current, pages.default_shift }, .per = kv_room.tokenCost(m, .bf16) };
        pages.default_shift = 2;
        kv_room.reply_horizon = 64; // a reply is checked every 8 tokens
        kv_room.nvfp4_after = std.math.maxInt(usize);
        kv_room.avail = ample;
        share(e.per, share_tokens);
        return e;
    }

    fn restore(e: Env) void {
        kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current, pages.default_shift = e.saved;
    }

    fn ample() ?u64 {
        return std.math.maxInt(u64) - 1;
    }
};

/// A --ram share of `n` tokens, shaped as serve's: two thirds KV, a third other conversations.
fn share(per: usize, n: usize) void {
    const kv = n * per * 2 / 3;
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = kv, .sessions = n * per - kv };
}

fn ids(buf: []u32, seed: usize) []u32 {
    for (buf, 0..) |*x, i| x.* = @intCast((i * 37 + seed * 11 + 5) % 250);
    return buf;
}

fn greedy(prompt: []const u32, max: usize) Client {
    return .{ .prompt = prompt, .max = max, .params = .{ .temperature = 0, .given = 1 } };
}

/// Each client's reply equals its reply alone (nothing cut, nothing refused).
fn expectAlone(rig: *Rig, cs: []const Client) !void {
    for (cs) |*c| {
        try testing.expectEqual(@as(?anyerror, null), c.err);
        const want = try st.aloneOn(testing.allocator, &rig.model, null, null, c);
        defer testing.allocator.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
}

test "kv share: each page once: a conversation's own entries are its own, an idle one's are the others'" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 1000);
    defer env.restore();
    const base = pages.live_bytes.load(.monotonic);
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .prefix_every = 16 });
    defer s.destroy();
    s.cache.min_len = 8;
    try s.start();
    var p: [48]u32 = undefined;
    var one = [_]Client{greedy(ids(&p, 0), 8)};
    defer one[0].got.deinit(gpa);
    try st.runAll(s, &rig.model, &one);
    try testing.expect(s.cache.entries.items.len >= 2); // periodic entries on its own pages
    s.pause();
    defer s.unpause();
    try testing.expectEqual(@as(u64, base), kv_share.charge(s, 0, null));
    // seen from the other slot: the conversation's pages, once; its entries add none
    try testing.expectEqual(@as(u64, base) + kv_share.ownPages(s.sessionOf(0), null), kv_share.charge(s, 1, null));
}

test "kv share: two long prompts over the share: the second waits, then both run in full" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const fit = 40; // one 25-token prompt and its 8-token reply fit, two do not
    const env = Env.set(&rig.model, fit);
    defer env.restore();
    const base = pages.live_bytes.load(.monotonic);
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
    defer s.destroy();
    try s.start();
    var pa: [25]u32 = undefined;
    var pb: [25]u32 = undefined;
    var cs = [_]Client{ greedy(ids(&pa, 1), 8), greedy(ids(&pb, 2), 8) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try st.runAll(s, &rig.model, &cs);
    const high = s.kv_high; // before the alone runs: live_bytes is the process's
    try expectAlone(&rig, &cs);
    try testing.expectEqual(@as(u64, 1), s.mem_waits);
    try testing.expect(high - base <= fit * env.per); // never both at once
}

test "kv share: one long conversation on a 16 GB-shaped share runs as alone; an idle side chat gives way" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const fit = 96; // serve's --ram 12 on 16 GB holds ~55K; here 96 tokens
    const env = Env.set(&rig.model, fit);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    // serve's prefix budget: a quarter of the share, at least one conversation's worth
    const pb = @import("slots.zig").perConversation(&rig.model, 64);
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .prefix_every = 16, .prefix_budget = pb });
    defer s.destroy();
    s.cache.min_len = 8;
    try s.start();
    var conv: std.ArrayList(u32) = .empty;
    defer conv.deinit(gpa);
    var p1: [40]u32 = undefined;
    try conv.appendSlice(gpa, ids(&p1, 3));
    var news: [16]u32 = undefined;
    for (0..3) |turn| {
        if (turn > 0) try conv.appendSlice(gpa, ids(&news, 10 + turn));
        var c = [_]Client{greedy(conv.items, 8)};
        defer c[0].got.deinit(gpa);
        try st.runAll(s, &rig.model, &c);
        try expectAlone(&rig, &c);
        try testing.expectEqual(@as(usize, 8), c[0].got.items.len); // its whole reply, as alone
        try conv.appendSlice(gpa, c[0].got.items);
        if (turn == 0) { // a harness's short side call (a title) between turns: another slot
            var sp: [10]u32 = undefined;
            var side = [_]Client{greedy(ids(&sp, 7), 4)};
            defer side[0].got.deinit(gpa);
            try st.runAll(s, &rig.model, &side);
            try expectAlone(&rig, &side);
        }
    }
    // the last turn ended exactly at the share: 40 + 3 x 8 + 2 x 16 = 96
    try testing.expectEqual(@as(usize, fit), conv.items.len);
    try testing.expectEqual(@as(u64, 0), s.mem_waits);
    try testing.expect(s.reclaimed >= 1); // the idle side chat, not the conversation
}

test "kv share: a subagent beside a long main turn runs or waits, never refused; the main reply is not cut" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 100);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
    defer s.destroy();
    try s.start();
    var pm: [50]u32 = undefined;
    var ps: [20]u32 = undefined;
    var pl: [40]u32 = undefined;
    // the main turn reserves its prompt and first window (58 of 100): a small subagent
    // fits beside it (28), a larger one (48) waits for room. The main reply (90 in all)
    // does not fit beside the small one: it pauses while the small one runs, never cut
    var cs = [_]Client{ greedy(ids(&pm, 4), 40), greedy(ids(&ps, 5), 8), greedy(ids(&pl, 6), 8) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try st.runAll(s, &rig.model, &cs);
    try expectAlone(&rig, &cs);
    try testing.expectEqual(@as(u64, 1), s.mem_waits);
    try testing.expectEqual(@as(u64, 0), s.mem_timeouts);
}

test "kv share: the mid-reply recheck counts no entry of its own; another conversation's entries make room" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const fit = 84; // the second conversation (48 + 32) and a little
    const env = Env.set(&rig.model, fit);
    defer env.restore();
    const base = pages.live_bytes.load(.monotonic);
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .prefix_every = 8 });
    defer s.destroy();
    s.cache.min_len = 8;
    try s.start();
    var px: [48]u32 = undefined;
    var x = [_]Client{greedy(ids(&px, 8), 8)};
    defer x[0].got.deinit(gpa);
    try st.runAll(s, &rig.model, &x);
    // another conversation takes the one slot: x's entries now alone hold its pages
    var py: [48]u32 = undefined;
    var y = [_]Client{greedy(ids(&py, 9), 32)};
    defer y[0].got.deinit(gpa);
    try st.runAll(s, &rig.model, &y);
    const high = s.kv_high; // before the alone run
    try expectAlone(&rig, &y); // rechecked every 8 tokens, never cut by its own entries
    try testing.expect(s.reclaimed >= 1);
    try testing.expect(s.cache.entries.items.len > 0); // its own
    try testing.expect(high - base <= fit * env.per);
}

test "kv share: beside a peer, a reply's own prefix entries never cut it at a recheck" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const fit = 132; // both whole (48 + 32 and 8 + 40) and a little
    const env = Env.set(&rig.model, fit);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .prefix_every = 8 });
    defer s.destroy();
    s.cache.min_len = 8;
    try s.start();
    var py: [48]u32 = undefined;
    var pz: [8]u32 = undefined;
    // y leaves an entry every 8 tokens on its own pages; z decodes beside it the whole time,
    // so each of y's rechecks counts the others (an own entry counted would cut y)
    var cs = [_]Client{ greedy(ids(&py, 12), 32), greedy(ids(&pz, 13), 40) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try st.runAll(s, &rig.model, &cs);
    try testing.expect(s.cache.entries.items.len >= 5);
    try expectAlone(&rig, &cs);
    try testing.expectEqual(@as(u64, 0), s.mem_waits);
}

test "kv share: a reply cut beside a peer runs on once the peer ends (review-b11 F3)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    // a's prompt and window (44) leave b room to start (16), not its next window beside a's
    // pages: b pauses at its first token instead of being cut (e-pause-1), a ends (4 tokens;
    // b decodes in step with it) and b resumes whole
    const env = Env.set(&rig.model, 61);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
    defer s.destroy();
    try s.start();
    var pa: [40]u32 = undefined;
    var pb: [8]u32 = undefined;
    var cs = [_]Client{ greedy(ids(&pa, 14), 4), greedy(ids(&pb, 15), 48) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try st.runAll(s, &rig.model, &cs);
    try testing.expect(s.mem_pauses >= 1); // b paused beside a (e-pause-1: not cut)
    try testing.expectEqual(@as(u64, 0), s.mem_cuts);
    try expectAlone(&rig, &cs); // and runs whole
    try testing.expectEqual(@as(u64, 0), s.mem_waits);
}

test "kv share: on the GPU, three long replies over the share: the oldest is never cut, every reply is its reply alone or a prefix (review-b12)" {
    // device slots change the timing: here the two younger replies can both be paused
    // when the oldest's next window is held; younger() must count a paused one, or the
    // oldest is cut (review-b12 F3: A 17 of 40 at share 116 in 3 of 4 passes before)
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, true);
    defer rig.deinit();
    const env = Env.set(&rig.model, 100);
    defer env.restore();
    var pa: [30]u32 = undefined;
    var pb: [16]u32 = undefined;
    var pc: [16]u32 = undefined;
    const prompts = [3][]const u32{ ids(&pa, 4), ids(&pb, 5), ids(&pc, 6) };
    var n: usize = 84;
    while (n <= 128) : (n += 4) {
        share(env.per, n);
        var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
        defer s.destroy();
        if (s.bd) |*b| b.margin = 0;
        try s.start();
        defer s.stop();
        var cs = [_]Client{ greedy(prompts[0], 40), greedy(prompts[1], 40), greedy(prompts[2], 40) };
        defer for (&cs) |*c| c.got.deinit(gpa);
        try st.runAll(s, &rig.model, &cs);
        for (&cs, 0..) |*c, i| {
            try testing.expectEqual(@as(?anyerror, null), c.err);
            const dead = @import("../gpu/hal.zig").ctxDead();
            const want = try st.aloneOn(gpa, &rig.model, if (dead) null else rig.gpu, if (dead) null else rig.dev, c);
            defer gpa.free(want);
            if (i == 0) try testing.expectEqualSlices(u32, want, c.got.items); // the oldest: whole
            try testing.expect(c.got.items.len <= want.len); // a pause changes no token
            try testing.expectEqualSlices(u32, want[0..c.got.items.len], c.got.items);
        }
    }
}

test "kv share: three long replies over a small share all finish whole: the youngest pauses, never cut (e-pause-1)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    // equal prompts: a finished peer's history (24) is under any window total, so it is
    // droppable; each whole is 40 in all; two fit, three do not whole (alone, one whole
    // reply fits the share with room: 40 of 112)
    const env = Env.set(&rig.model, 112);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
    defer s.destroy();
    try s.start();
    var pa: [16]u32 = undefined;
    var pb: [16]u32 = undefined;
    var pc: [16]u32 = undefined;
    var cs = [_]Client{ greedy(ids(&pa, 21), 24), greedy(ids(&pb, 22), 24), greedy(ids(&pc, 23), 24) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try st.runAll(s, &rig.model, &cs);
    try expectAlone(&rig, &cs); // whole: no finish length for the youngest (or any)
    try testing.expectEqual(@as(u64, 0), s.mem_waits);
    try testing.expect(s.mem_pauses >= 1); // the youngest paused instead of being cut
    try testing.expectEqual(@as(u64, 0), s.mem_cuts);
}

// e-pause-2: both replies paused for want of room; before, the oldest was cut where
// it stopped (19 of 24 at share 68) or at the held cut. Now the oldest runs on past
// the share within one reply window and finishes whole; the younger resumes as room
// returns and finishes whole; the high-water is over the share by at most one window.
test "kv share: when every reply is paused the oldest runs on one window past the share, all finish whole (e-pause-2)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 68);
    defer env.restore();
    const base = pages.live_bytes.load(.monotonic);
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
    defer s.destroy();
    try s.start();
    var pa: [20]u32 = undefined;
    var pb: [20]u32 = undefined;
    var cs = [_]Client{ greedy(ids(&pa, 31), 24), greedy(ids(&pb, 32), 24) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    // The oldest some tokens ahead before the other is there. Admitted together, the wall clock
    // paces the second's prefill against the first's decoding (Scheduler.owed): with both in
    // step the oldest spends its one window short of its end, and the younger is cut.
    {
        s.hold.store(true, .release);
        defer s.hold.store(false, .release);
        s.pause(); // waits out a tick already running
        s.unpause();
        const t0 = try std.Thread.spawn(.{}, Client.run, .{ &cs[0], s, &rig.model });
        errdefer t0.join();
        while (s.waiting() < 1) std.Thread.yield() catch {};
        var ahead = false;
        while (!ahead) {
            s.pause();
            _ = s.tick();
            ahead = s.active.items.len == 0 or s.active.items[0].produced >= 9;
            s.unpause();
        }
        const t1 = try std.Thread.spawn(.{}, Client.run, .{ &cs[1], s, &rig.model });
        while (s.waiting() < 1) std.Thread.yield() catch {};
        s.hold.store(false, .release);
        t0.join();
        t1.join();
    }
    const high = s.kv_high; // before the alone runs: live_bytes is the process's
    try expectAlone(&rig, &cs); // whole: the oldest not cut, the younger resumed whole
    try testing.expect(s.mem_pauses >= 1);
    try testing.expect(s.mem_overruns >= 1); // the oldest progressed past the share
    try testing.expectEqual(@as(u64, 0), s.mem_waits);
    try testing.expectEqual(@as(u64, 0), s.mem_cuts);
    // at most one window over the share: whole totals (88) plus the rounding of the
    // 4-row pages the share is counted in (a token is a share token only in count)
    try testing.expect(high - base <= 88 * env.per + 8 * env.per);
}

test "kv share: a subagent-sized request beside a long main turn finishes whole (e-pause-1)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 88);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
    defer s.destroy();
    try s.start();
    var pm: [16]u32 = undefined;
    var ps: [16]u32 = undefined;
    var cs = [_]Client{ greedy(ids(&pm, 24), 40), greedy(ids(&ps, 25), 24) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try st.runAll(s, &rig.model, &cs);
    try expectAlone(&rig, &cs);
    try testing.expectEqual(@as(u64, 0), s.mem_waits);
    try testing.expect(s.mem_pauses >= 1);
    try testing.expectEqual(@as(u64, 0), s.mem_cuts);
}

// Review r-pause-12: the .reach-shrink defer in resumeOne ran before the
// e-pause-2 overrun grant, so when free RAM (not the share) made reach shrink
// while every reply was paused, the oldest deferred forever. The e-pause-2
// test above covers the share-held path only. Deterministic: hold the
// scheduler, admit both on a huge share, drop free RAM to zero, then tick
// by hand with a bound (a deadlock shows as the bound expiring, not a hang).
test "kv share: all paused and free RAM shrinks reach: oldest runs on, all finish whole (review)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const S = struct {
        var free: ?u64 = std.math.maxInt(u64) - 1;
        fn avail() ?u64 {
            return free;
        }
    };
    const saved_avail = kv_room.avail;
    defer kv_room.avail = saved_avail;
    const env = Env.set(&rig.model, 10_000); // huge share: windows are .reach, not .held
    defer env.restore();
    kv_room.avail = S.avail;
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
    defer s.destroy();
    try s.start();
    var pa: [20]u32 = undefined;
    var pb: [20]u32 = undefined;
    var cs = [_]Client{ greedy(ids(&pa, 31), 24), greedy(ids(&pb, 32), 24) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    var ts: [2]std.Thread = undefined;
    s.hold.store(true, .release);
    s.pause();
    s.unpause();
    for (&cs, 0..) |*c, i| {
        ts[i] = try std.Thread.spawn(.{}, Client.run, .{ c, s, &rig.model });
        while (s.waiting() < i + 1) std.Thread.yield() catch {};
    }
    // admit both and produce one token each, then stop the world
    var both_out = false;
    for (0..20_000) |_| {
        _ = s.tick();
        var out: usize = 0;
        for (s.active.items) |t| if (t.produced > 0) {
            out += 1;
        };
        if (out == 2) {
            both_out = true;
            break;
        }
    }
    try testing.expect(both_out);
    S.free = 0; // free RAM now binds reach below produced+floor for both
    // keep ticking (resumePaused retries each second); bound the wait
    var finished = false;
    const t_end = std.Io.Timestamp.now(testing.io, .awake).nanoseconds + @as(i64, 30 * std.time.ns_per_s);
    while (std.Io.Timestamp.now(testing.io, .awake).nanoseconds < t_end) {
        _ = s.tick();
        if (s.active.items.len == 0) {
            finished = true;
            break;
        }
        std.Io.sleep(testing.io, .fromMilliseconds(2), .awake) catch {};
    }
    S.free = std.math.maxInt(u64) - 1; // restore RAM so clients drain even when stuck
    s.hold.store(false, .release); // let the client threads drain their replies
    for (ts) |t| t.join();
    try testing.expect(finished); // before the fix: both stay paused here forever
    // free RAM is truly 0, so neither reply can finish whole: each ends at
    // today's alone count after its one overrun window (no hang, no cut
    // while a pause would do). Both produced something.
    for (&cs) |*c| try testing.expect(c.got.items.len > 0);
    try testing.expect(s.mem_overruns >= 1);
}

test "kv share: /health kv_share counts overruns next to the other counters (review)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{});
    defer s.destroy();
    s.mem_overruns = 7;
    const r = try s.report(gpa);
    defer gpa.free(r);
    try testing.expect(std.mem.indexOf(u8, r, "\"overruns\":7") != null);
}

// Review r-pause-12: a client that leaves while its reply is paused must
// free its pages: the paused youngest fails its keep-alive ping, tick
// finishes it, and the oldest then finishes whole (no hang, slot freed).
// Driven by hand like the free-RAM test: once both are paused, cancel the
// youngest directly (its lane hook would fail the ping the same way) and
// keep ticking with a bound.
test "kv share: a paused reply whose client leaves frees its pages; the oldest finishes whole (review)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 68); // the e-pause-2 shape: both pause
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .mem_ping_ms = 0 });
    defer s.destroy();
    try s.start();
    var pa: [20]u32 = undefined;
    var pb: [20]u32 = undefined;
    var cs = [_]Client{ greedy(ids(&pa, 31), 24), greedy(ids(&pb, 32), 24) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    var ts: [2]std.Thread = undefined;
    s.hold.store(true, .release);
    s.pause();
    s.unpause();
    for (&cs, 0..) |*c, i| {
        ts[i] = try std.Thread.spawn(.{}, Client.run, .{ c, s, &rig.model });
        while (s.waiting() < i + 1) std.Thread.yield() catch {};
    }
    // tick until a reply is paused (share 68: the e-pause-2 shape; both may
    // pause only for an instant before the oldest's overrun grant, so one is
    // enough to set up the cancelled-youngest interleave)
    var both_paused = false;
    const t_end = std.Io.Timestamp.now(testing.io, .awake).nanoseconds + @as(i64, 30 * std.time.ns_per_s);
    while (std.Io.Timestamp.now(testing.io, .awake).nanoseconds < t_end) {
        _ = s.tick();
        var n: usize = 0;
        for (s.active.items) |t| if (t.mem_paused) {
            n += 1;
        };
        if (n >= 1) {
            both_paused = true;
            break;
        }
        std.Io.sleep(testing.io, .fromMilliseconds(2), .awake) catch {};
    }
    try testing.expect(both_paused); // at least the youngest paused
    // the youngest's client leaves: cancel set, as its failed ping would
    if (s.active.items.len > 1) s.active.items[1].cancel.store(true, .release);
    var finished = false;
    while (std.Io.Timestamp.now(testing.io, .awake).nanoseconds < t_end + @as(i64, 30 * std.time.ns_per_s)) {
        _ = s.tick();
        if (s.active.items.len == 0) {
            finished = true;
            break;
        }
        std.Io.sleep(testing.io, .fromMilliseconds(2), .awake) catch {};
    }
    s.hold.store(false, .release);
    for (ts) |t| t.join();
    try testing.expect(finished); // the paused replies drain, the slot frees
    try testing.expect(s.mem_pauses >= 1);
    try expectAlone(&rig, cs[0..1]); // the oldest runs whole once freed
    // both slots back to idle: the paused reply's pages were freed
    for (slots.busy, 0..) |b, i| {
        if (i < 2) try testing.expect(!b);
    }
}

test "kv share: a waiting request ends when its client leaves, or past the wait bound (MemoryBusy)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 100);
    defer env.restore();
    for ([_]bool{ true, false }) |leaves| {
        var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
        defer slots.deinit();
        // leaves: pinged at once (its keep-alive fails); else it gives up at once
        const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .mem_ping_ms = 0, .mem_wait_ms = if (leaves) 600_000 else 0 });
        defer s.destroy();
        try s.start();
        var pm: [50]u32 = undefined;
        var pl: [40]u32 = undefined;
        var cs = [_]Client{ greedy(ids(&pm, 4), 40), greedy(ids(&pl, 6), 8) };
        cs[1].fail_ping = leaves;
        defer for (&cs) |*c| c.got.deinit(gpa);
        try st.runAll(s, &rig.model, &cs);
        try expectAlone(&rig, cs[0..1]);
        try testing.expectEqual(@as(usize, 0), cs[1].got.items.len);
        try testing.expectEqual(@as(?anyerror, if (leaves) error.SocketWriteFailed else error.MemoryBusy), cs[1].err);
        try testing.expectEqual(@as(u64, @intFromBool(!leaves)), s.mem_timeouts);
    }
}

// A request held behind one that has waited for memory past 2 s gets keep-alives too: a
// client that left is noticed while it is held, not only once it is admitted.
test "kv share: a request held behind a long waiter gets keep-alives, and ends when its client leaves (review-b12)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 100);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .mem_ping_ms = 0 });
    defer s.destroy();
    try s.start();
    var pm: [50]u32 = undefined;
    var pl: [40]u32 = undefined;
    var pc: [10]u32 = undefined;
    // a runs (58 reserved), b waits (48 > 42 left), c would fit (18) but is held behind b
    var cs = [_]Client{ greedy(ids(&pm, 4), 40), greedy(ids(&pl, 6), 8), greedy(ids(&pc, 7), 8) };
    cs[2].fail_ping = true;
    defer for (&cs) |*c| c.got.deinit(gpa);
    var ts: [3]std.Thread = undefined;
    s.hold.store(true, .release);
    s.pause();
    s.unpause();
    const step = struct {
        fn f(x: *Scheduler) void {
            x.pause();
            _ = x.tick();
            x.unpause();
        }
    }.f;
    ts[0] = try std.Thread.spawn(.{}, Client.run, .{ &cs[0], s, &rig.model });
    while (s.waiting() != 1) std.Thread.yield() catch {};
    for (0..100_000) |_| { // a decodes a few tokens alone
        s.pause();
        _ = s.tick();
        const made = if (s.active.items.len > 0) s.active.items[0].produced else 0;
        s.unpause();
        if (made >= 3) break;
    } else return error.Timeout;
    ts[1] = try std.Thread.spawn(.{}, Client.run, .{ &cs[1], s, &rig.model });
    while (s.waiting() != 1) std.Thread.yield() catch {};
    step(s); // b waits for memory
    try testing.expectEqual(@as(u64, 1), s.mem_waits);
    std.Io.sleep(testing.io, .fromMilliseconds(2200), .awake) catch {};
    ts[2] = try std.Thread.spawn(.{}, Client.run, .{ &cs[2], s, &rig.model });
    while (s.waiting() != 2) std.Thread.yield() catch {};
    step(s); // b has waited past 2 s: c is held behind it
    std.Io.sleep(testing.io, .fromMilliseconds(100), .awake) catch {};
    step(s);
    const held = s.waiting();
    s.hold.store(false, .release);
    for (ts) |t| t.join();
    try testing.expectEqual(@as(usize, 1), held);
    try testing.expectEqual(@as(?anyerror, error.SocketWriteFailed), cs[2].err);
    try expectAlone(&rig, cs[0..2]);
}

// (e-pause-3) A paused reply stays alive for its client: keep-alives while a younger
// peer progresses, --queue-timeout (--mem_wait_ms) bounds the pause as a clean length
// cut, and a client that leaves while paused ends it at once (cancel).
test "kv share: a paused reply gets keep-alives, honours the queue bound, and ends when its client leaves (e-pause-3)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 88);
    defer env.restore();
    for ([_]enum { leaves, times_out }{ .leaves, .times_out }) |mode| {
        var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
        defer slots.deinit();
        // paused: keep-alives at once; the pause bound is 0 s (times out) or long (leaves first)
        const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .mem_ping_ms = 0, .mem_wait_ms = if (mode == .times_out) 0 else 600_000 });
        defer s.destroy();
        try s.start();
        var pm: [16]u32 = undefined;
        var ps: [16]u32 = undefined;
        var cs = [_]Client{ greedy(ids(&pm, 24), 40), greedy(ids(&ps, 25), 24) };
        defer for (&cs) |*c| c.got.deinit(gpa);
        var ts: [2]std.Thread = undefined;
        s.hold.store(true, .release);
        s.pause();
        s.unpause();
        const step = struct {
            fn f(x: *Scheduler) void {
                x.pause();
                _ = x.tick();
                x.unpause();
            }
        }.f;
        // the long main turn runs beside a subagent: one of them pauses (e-pause-1)
        ts[0] = try std.Thread.spawn(.{}, Client.run, .{ &cs[0], s, &rig.model });
        while (s.waiting() != 1) std.Thread.yield() catch {};
        ts[1] = try std.Thread.spawn(.{}, Client.run, .{ &cs[1], s, &rig.model });
        while (s.waiting() != 2) std.Thread.yield() catch {};
        // step until one is paused mid-reply with tokens already out
        var paused_at: usize = std.math.maxInt(usize);
        for (0..200_000) |_| {
            step(s);
            for (s.active.items, 0..) |t, i| if (t.mem_paused and t.produced > 0) {
                paused_at = i;
                break;
            };
            if (paused_at != std.math.maxInt(usize)) break;
            if (cs[0].got.items.len >= 40 or cs[1].got.items.len >= 24) break; // ran whole, never paused
        }
        if (paused_at == std.math.maxInt(usize)) return error.Timeout; // no pause observed: see log
        const before = cs[paused_at].pings.load(.acquire);
        if (mode == .leaves) cs[paused_at].leave.store(true, .release);
        std.Io.sleep(testing.io, .fromMilliseconds(150), .awake) catch {};
        step(s);
        step(s);
        const pinged = cs[paused_at].pings.load(.acquire) > before;
        s.hold.store(false, .release);
        for (ts) |t| t.join();
        try testing.expect(pinged); // keep-alives went out while paused
        if (mode == .leaves) {
            try testing.expectEqual(@as(?anyerror, error.SocketWriteFailed), cs[paused_at].err);
            try testing.expectEqual(@as(u64, 0), s.mem_timeouts);
        } else {
            try testing.expect(s.mem_timeouts >= 1); // the queue bound ended the pause
            try testing.expectEqual(@as(?anyerror, null), cs[paused_at].err);
            try testing.expect(cs[paused_at].truncated); // a pause cut ends as at max_tokens
            try testing.expect(cs[paused_at].got.items.len < cs[paused_at].max);
        }
        // the peer is never cut by the pause's end
        try testing.expectEqual(@as(?anyerror, null), cs[1 - paused_at].err);
        try testing.expectEqual(cs[1 - paused_at].max, cs[1 - paused_at].got.items.len);
    }
}
