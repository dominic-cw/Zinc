//! Compaction with slots, the scheduler and the prefix cache: the turn after a swap reuses the
//! unchanged start from the cache, the next message is never held up by idle work, and a
//! running read-ahead draft (docs/29) forbids a swap under its tokens.
const std = @import("std");
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const cs = @import("conv_store.zig");
const cr = @import("compact_run.zig");
const compact = @import("compact.zig");
const ct = @import("compact_test.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const Value = std.json.Value;

/// 200 letters: the start of every prompt is longer than three prefix-cache checkpoints (64 tokens).
const long_instructions = "Answer in plain words and keep every reply short. " ++ "Answer in plain words and keep every reply short. " ++ "Answer in plain words and keep every reply short. " ++ "Answer in plain words and keep every reply short. ";

fn post(r: *ct.Rig, cfg: http.ServerConfig, content: []const u8) ![]const u8 {
    const al = r.arena.allocator();
    const body = try std.fmt.allocPrint(al, "{{\"content\":\"{s}\",\"settings\":{{\"thinking\":\"off\",\"tools\":false,\"instructions\":\"{s}\"}}}}", .{ content, r.instructions });
    const req = try std.fmt.allocPrint(al, "POST /zinc/conversations/{s}/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ r.id, body.len, body });
    const out = try hf.exchange(std.testing.allocator, cfg, req);
    defer std.testing.allocator.free(out);
    return al.dupe(u8, out);
}

fn lastStats(r: *ct.Rig) !std.json.ObjectMap {
    var c = try r.load();
    defer c.deinit();
    const m = c.msgs.items[c.msgs.items.len - 1];
    const st = m.object.get("stats") orelse return error.NoStats;
    return (try @import("conv_io.zig").cloneValue(r.arena.allocator(), st)).object;
}

test "after a swap the next turn reuses the unchanged start from the prefix cache" {
    const gpa = std.testing.allocator;
    var r: ct.Rig = undefined;
    try r.init(8192, .{ .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    r.instructions = long_instructions;
    var sl = try Slots.init(gpa, &r.model, .{ .max_context = 8192 }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const sched = try Scheduler.create(gpa, std.testing.io, &sl, .{ .chunk = 64, .prefix_every = 64 });
    defer sched.destroy();
    try sched.start();
    var cfg = r.cfg;
    cfg.loaded_model = null;
    cfg.slots = &sl;
    cfg.scheduler = sched;
    try r.fill(18);
    // turn 1, no compaction: the whole prompt is prefilled and leaves a cache entry every 64 tokens
    cfg.compact.at = 1 << 20;
    _ = try post(&r, cfg, "first");
    const s1 = try lastStats(&r);
    const first_prompt = s1.get("prompt_n").?.integer + s1.get("cache_n").?.integer;
    try std.testing.expect(first_prompt > 2000);

    // turn 2: over the trigger, so the conversation is compacted before it runs
    var stub: ct.Stub = .{ .s = ct.good };
    cr.test_writer = stub.writer();
    defer cr.test_writer = null;
    cfg.compact.at = @intCast(@divTrunc(first_prompt * 8, 10));
    const reply = try post(&r, cfg, "second");
    try std.testing.expect(std.mem.indexOf(u8, reply, "\"type\":\"compacted\"") != null);
    const s2 = try lastStats(&r);
    const second_prompt = s2.get("prompt_n").?.integer + s2.get("cache_n").?.integer;
    try std.testing.expect(second_prompt < first_prompt);
    // the start (system prompt, over 200 tokens) is unchanged: its checkpoints hit; the summary is new
    try std.testing.expect(s2.get("cache_n").?.integer >= 192);
    try std.testing.expect(s2.get("cache_n").?.integer < second_prompt - 300);
}

const Block = struct {
    entered: std.atomic.Value(u32) = .init(0),
    fn f(ctx: *anyopaque, _: std.mem.Allocator, _: []const Value, _: u8) anyerror!compact.Sections {
        const self: *Block = @ptrCast(@alignCast(ctx));
        // re-entry (the second post's own idle writer): give up at once, never spin
        if (self.entered.fetchAdd(1, .monotonic) > 0) return error.Aborted;
        // a summary that never finishes by itself: it ends when a request arrives
        for (0..20_000) |_| {
            if (cr.userWaiting()) return error.Aborted;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
        return error.Timeout;
    }
};

test "the next message is served while idle work runs, and the idle work gives way" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no AF_UNIX socketpair
    const gpa = std.testing.allocator;
    var r: ct.Rig = undefined;
    try r.init(8192, .{ .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    var sl = try Slots.init(gpa, &r.model, .{ .max_context = 8192 }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const sched = try Scheduler.create(gpa, std.testing.io, &sl, .{ .chunk = 64 });
    defer sched.destroy();
    try sched.start();
    var cfg = r.cfg;
    cfg.loaded_model = null;
    cfg.slots = &sl;
    cfg.scheduler = sched;
    try r.fill(8);
    cfg.compact.at = 1 << 20;
    _ = try post(&r, cfg, "first");
    var c = try r.load();
    defer c.deinit();
    const n1 = (try ct.ids(r.arena.allocator(), &r, &c)).len;
    // the prompt sits between 60% and 100% of the trigger: after a reply the summary is written ahead
    cfg.compact.at = n1 * 12 / 10;
    var block: Block = .{};
    cr.test_writer = .{ .ctx = &block, .f = Block.f };
    defer cr.test_writer = null;

    var fds: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(0, std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
    const al = r.arena.allocator();
    const body = try std.fmt.allocPrint(al, "{{\"content\":\"again\",\"settings\":{{\"thinking\":\"off\",\"tools\":false,\"instructions\":\"{s}\"}}}}", .{r.instructions});
    try http.writeAll(fds[1], try std.fmt.allocPrint(al, "POST /zinc/conversations/{s}/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ r.id, body.len, body }));
    const conn = try std.Thread.spawn(.{}, http.testConnection, .{ gpa, cfg, fds[0] });
    // the client gets its whole reply and the end of the stream while the idle work runs
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(gpa);
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = std.c.read(fds[1], &buf, buf.len);
        if (n <= 0) break;
        try got.appendSlice(gpa, buf[0..@intCast(n)]);
    }
    _ = std.c.close(fds[1]);
    try std.testing.expect(std.mem.endsWith(u8, got.items, "data: [DONE]\n\n"));
    var waited: usize = 0;
    while (block.entered.load(.acquire) == 0) : (waited += 1) {
        if (waited > 30_000) return error.Timeout;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    // a message to the same conversation now: no 409, and the idle work stops
    const reply = try post(&r, cfg, "and more");
    try std.testing.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 200"));
    try std.testing.expect(std.mem.indexOf(u8, reply, "\"type\":\"stored\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, reply, "already being written") == null);
    conn.join();
    var after = try r.load();
    defer after.deinit();
    try std.testing.expectEqual(@as(usize, 0), after.compactions.items.len); // nothing half-done was stored
    try std.testing.expectEqual(@as(usize, 22), after.msgs.items.len);
}

test "a summary written ahead puts the live prompt back: the next turn still hits the cache" {
    const gpa = std.testing.allocator;
    var r: ct.Rig = undefined;
    try r.init(8192, .{ .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    var sl = try Slots.init(gpa, &r.model, .{ .max_context = 8192 }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const sched = try Scheduler.create(gpa, std.testing.io, &sl, .{ .chunk = 64, .prefix_every = 64 });
    defer sched.destroy();
    try sched.start();
    var cfg = r.cfg;
    cfg.loaded_model = null;
    cfg.slots = &sl;
    cfg.scheduler = sched;
    try r.fill(8);
    cfg.compact.at = 1 << 20;
    _ = try post(&r, cfg, "first");
    // the trigger from the real first turn's stats (cache_n + prompt_n), not ct.ids:
    // the HTTP prompt carries the default system prompt and runtime block (~1k tokens)
    // that the rig's bare instructions do not, so ct.ids undercounts it
    const first = try lastStats(&r);
    const n1: usize = @intCast(first.get("cache_n").?.integer + first.get("prompt_n").?.integer);
    // after "again" the count is ~n1 + one short exchange: 60%..100% of the trigger
    cfg.compact.at = n1 * 12 / 10;
    var stub: ct.Stub = .{ .s = ct.good };
    cr.test_writer = stub.writer();
    defer cr.test_writer = null;
    // "again" ends past 60% of the trigger: the summary is written after the reply
    _ = try post(&r, cfg, "again");
    try std.testing.expectEqual(@as(u8, 1), stub.attempts);
    const before = try lastStats(&r);
    const prompt = before.get("prompt_n").?.integer + before.get("cache_n").?.integer;
    _ = try post(&r, cfg, "and now");
    const s = try lastStats(&r);
    try std.testing.expectEqual(@as(u8, 1), stub.attempts); // nothing new was written
    // the whole earlier prompt (and its reply) is reused, not only what the summary's prompt shared
    try std.testing.expect(s.get("cache_n").?.integer >= prompt);
}

test "read-ahead: a running draft forbids the swap, nothing is stored, the send still works" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no AF_UNIX socketpair
    const gpa = std.testing.allocator;
    var r: ct.Rig = undefined;
    try r.init(8192, .{ .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    var sl = try Slots.init(gpa, &r.model, .{ .max_context = 8192 }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const sched = try Scheduler.create(gpa, std.testing.io, &sl, .{ .chunk = 64, .prefix_every = 64 });
    defer sched.destroy();
    try sched.start();
    var cfg = r.cfg;
    cfg.loaded_model = null;
    cfg.slots = &sl;
    cfg.scheduler = sched;
    try r.fill(18);
    cfg.compact.at = 1 << 20;
    _ = try post(&r, cfg, "first");
    const s1 = try lastStats(&r);
    const n1: usize = @intCast(s1.get("cache_n").?.integer + s1.get("prompt_n").?.integer);
    cfg.compact.at = @intCast(@divTrunc(n1 * 8, 10)); // the next send is over the trigger
    // a writer that records whether a draft was running when a summary was written
    const Rec = struct {
        id: []const u8,
        attempts: u8 = 0,
        under_draft: u8 = 0,
        fn f(ctx: *anyopaque, _: std.mem.Allocator, _: []const Value, _: u8) anyerror!compact.Sections {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.attempts += 1;
            if (@import("draft.zig").running(self.id)) self.under_draft += 1;
            return ct.good;
        }
    };
    var rec: Rec = .{ .id = r.id };
    cr.test_writer = .{ .ctx = &rec, .f = Rec.f };
    defer cr.test_writer = null;
    // a draft with a long typed text (whitespace-cut, so it prefills): run it on its
    // own thread through the same cfg the send uses (the scheduler picks its slot)
    const text = "tell me about zebras and their stripes in some detail please, and why a zebra has them at all, tell me more about zebras now";
    const al = r.arena.allocator();
    const dbody = try std.fmt.allocPrint(al, "{{\"content\":\"{s}\",\"settings\":{{\"thinking\":\"off\",\"tools\":false,\"instructions\":\"{s}\"}}}}", .{ text, r.instructions });
    const dreq = try std.fmt.allocPrint(al, "POST /zinc/conversations/{s}/draft HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ r.id, dbody.len, dbody });
    var fds: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
    try http.writeAll(fds[1], dreq);
    // Hold the scheduler before the draft is filed, and wait out a tick already
    // running: the draft stays queued (running() counts a queued draft) and cannot
    // finish (it reuses the slot's whole history, so one tick would complete it
    // before the send's swap check). Holding only after running() raced: when no
    // tick had admitted the draft yet, its own queued ticket made waiting() nonzero
    // below, the hold was released at once and the draft could end first.
    sched.hold.store(true, .release);
    defer sched.hold.store(false, .release); // an early return must not leave it held
    sched.pause();
    sched.unpause();
    const dth = try std.Thread.spawn(.{}, http.testConnection, .{ gpa, cfg, fds[0] });
    var djoined = false;
    defer if (!djoined) {
        sched.hold.store(false, .release);
        dth.join();
    };
    // wait until the draft's ticket is filed, then send: the send's pre-turn
    // compaction must see the draft and store nothing; release the hold once the
    // send's own ticket is filed too, i.e. after its swap check.
    const draft = @import("draft.zig");
    var waited: usize = 0;
    while (!draft.running(r.id) or sched.waiting() < 1) : (waited += 1) {
        if (waited > 30_000) return error.Timeout;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    const Sender = struct {
        r: *ct.Rig,
        cfg: http.ServerConfig,
        text: []const u8,
        reply: []const u8 = "",
        err: ?anyerror = null,
        fn run(s: *@This()) void {
            s.reply = post(s.r, s.cfg, s.text) catch |e| {
                s.err = e;
                return;
            };
        }
    };
    var sender: Sender = .{ .r = &r, .cfg = cfg, .text = text };
    const sth = try std.Thread.spawn(.{}, Sender.run, .{&sender});
    var sjoined = false;
    defer if (!sjoined) {
        sched.hold.store(false, .release);
        sth.join();
    };
    waited = 0;
    while (sched.waiting() < 2) : (waited += 1) { // the draft's ticket and the send's
        if (waited > 30_000) return error.Timeout;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    sched.hold.store(false, .release);
    sth.join();
    sjoined = true;
    if (sender.err) |e| return e;
    const reply = sender.reply;
    try std.testing.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 200"));
    try std.testing.expect(std.mem.indexOf(u8, reply, "already being written") == null);
    // no compaction before the turn (it would stream a "compacted" event), and the
    // turn itself generated normally: a draft forbids the swap, it must not stop the send
    try std.testing.expect(std.mem.indexOf(u8, reply, "\"type\":\"compacted\"") == null);
    dth.join();
    djoined = true;
    _ = std.c.close(fds[1]);
    try std.testing.expectEqual(@as(u8, 0), rec.under_draft); // no summary was written under the draft
    var c = try r.load();
    defer c.deinit();
    const stats = c.msgs.items[c.msgs.items.len - 1].object.get("stats").?;
    try std.testing.expect(stats.object.get("stopped").?.bool == false);
}
