//! A long reply against the slots' budget (issue #73): the conversations idle beside it make
//! room as it grows, and under a --ram plan concurrent replies share it. Stepped by hand.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const Thread = std.Thread;
const testing = std.testing;
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const engine = @import("../engine/model.zig");
const slots_mod = @import("slots.zig");
const Slots = slots_mod.Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const kv_room = engine.kv_room;
const rb = engine.ram_budget;

fn ample() ?u64 {
    return std.math.maxInt(u64) - 1;
}

/// Tick `s` until its first active ticket produced `want` (10 min wall bound; a
/// fixed tick count expires on a loaded box before the connection thread files).
fn tickProduced(s: *Scheduler, want: usize) !void {
    const deadline = @import("../sys/os.zig").monoNs() + 600 * std.time.ns_per_s;
    while (true) {
        s.pause();
        _ = s.tick();
        const made = if (s.active.items.len > 0) s.active.items[0].produced else 0;
        s.unpause();
        if (made >= want) return;
        if (@import("../sys/os.zig").monoNs() > deadline) return error.Timeout;
        std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
}

/// Tick `s` until both calls are done (10 min wall bound).
fn tickBothDone(s: *Scheduler, a: *Call, b: *Call) !void {
    const deadline = @import("../sys/os.zig").monoNs() + 600 * std.time.ns_per_s;
    while (!(a.done.load(.acquire) and b.done.load(.acquire))) {
        if (@import("../sys/os.zig").monoNs() > deadline) return error.Timeout;
        s.pause();
        _ = s.tick();
        s.unpause();
        std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
}

/// Wait until `s.waiting()==want` (10 min wall bound), then report.
fn waitWaiting(s: *Scheduler, want: usize) !void {
    const deadline = @import("../sys/os.zig").monoNs() + 600 * std.time.ns_per_s;
    while (s.waiting() != want) {
        if (@import("../sys/os.zig").monoNs() > deadline) return error.Timeout;
        std.Io.sleep(testing.io, .fromMicroseconds(100), .awake) catch {};
    }
}

fn chat(comptime content: []const u8, comptime max: []const u8) []const u8 {
    return "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"max_tokens\":" ++ max ++ ",\"messages\":[{\"role\":\"user\",\"content\":\"" ++ content ++ "\"}]}";
}

const Call = struct {
    cfg: http.ServerConfig,
    req: []const u8,
    out: []u8 = &.{},
    done: std.atomic.Value(bool) = .init(false),
    fn run(c: *Call) void {
        c.out = hf.exchange(testing.allocator, c.cfg, c.req) catch &.{};
        c.done.store(true, .release);
    }
    fn tokens(c: *const Call) !usize {
        const k = "\"completion_tokens\":";
        const at = std.mem.indexOf(u8, c.out, k) orelse return error.NoUsage;
        var it = std.mem.tokenizeAny(u8, c.out[at + k.len ..], ",}");
        return std.fmt.parseInt(usize, it.next().?, 10);
    }
};

/// The tiny model's ids but EOS (7) and <|im_end|> (300): a reply runs to max_tokens.
pub fn noEnd(ids: *[318]u32) []const u32 {
    var n: usize = 0;
    for (0..320) |i| if (i != 7 and i != 300) {
        ids[n] = @intCast(i);
        n += 1;
    };
    return ids;
}

const Env = struct {
    ckpt: engine.Checkpoint,
    model: engine.Model,
    tok: @import("../tok/bpe.zig").Tokenizer,
    saved: struct { @TypeOf(kv_room.avail), usize, ?rb.Budget },
    ids: [318]u32 = undefined, // noEnd's
    out: engine.RestrictedOutput = undefined,

    fn init(e: *Env) !void {
        e.out = try engine.RestrictedOutput.init(testing.allocator, noEnd(&e.ids));
        e.ckpt = engine.Checkpoint.init(testing.allocator);
        try e.ckpt.addSafetensors(engine.testdata.model);
        e.model = try engine.Model.init(testing.allocator, &e.ckpt, engine.testdata.config);
        e.tok = try @import("http_sched_test.zig").tokenizer(testing.allocator);
        e.saved = .{ kv_room.avail, kv_room.reply_horizon, rb.current };
        kv_room.avail = ample;
        kv_room.reply_horizon = 32; // re-checked every 4 reply tokens
        try http.ignoreSigpipe(null);
    }
    fn deinit(e: *Env) void {
        kv_room.avail, kv_room.reply_horizon, rb.current = e.saved;
        e.tok.deinit();
        e.model.deinit();
        e.ckpt.deinit();
        testing.allocator.free(e.out.logits);
    }
    /// KV bytes a 256-token page holds over every attention layer.
    fn page(e: *const Env) usize {
        return 256 * kv_room.tokenBytes(&e.model, .bf16);
    }
};

/// Tick `s` by hand until every call is answered; the most the slots held at once, counting
/// only ticks after which `idle` (null: any) still held an idle conversation.
fn stepped(s: *Scheduler, sl: *Slots, calls: []Call, idle: ?usize) !usize {
    var ts: [4]std.Thread = undefined;
    for (calls, 0..) |*c, i| ts[i] = try std.Thread.spawn(.{}, Call.run, .{c});
    var worst: usize = 0;
    while (true) {
        var all = true;
        for (calls) |*c| all = all and c.done.load(.acquire);
        if (all) break;
        s.pause();
        _ = s.tick();
        const counts = if (idle) |i| sl.sessions[i] != null and !sl.busy[i] else true;
        if (counts) worst = @max(worst, sl.usedBytes());
        s.unpause();
    }
    for (ts[0..calls.len]) |t| t.join();
    return worst;
}

test "kv budget: a long reply evicts the idle conversation as it grows, not past the slots' budget" {
    var e: Env = undefined;
    try e.init();
    defer e.deinit();
    rb.current = null; // no plan: free RAM is ample, the slots' budget alone binds
    var sl = try Slots.init(testing.allocator, &e.model, .{ .output = e.out }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const s = try Scheduler.create(testing.allocator, testing.io, &sl, .{ .chunk = 64 });
    defer s.destroy();
    try s.start();
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &sl, .scheduler = s, .tokenizer = &e.tok, .max_tokens = 4, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };
    const first = try hf.exchange(testing.allocator, cfg, chat("abcdefgh", "4"));
    testing.allocator.free(first);
    s.hold.store(true, .release);
    s.pause();
    const used0 = sl.usedBytes(); // slot 0, idle from here
    s.unpause();
    try testing.expect(sl.sessions[0] != null and used0 > 0);
    // the second conversation's prompt fits beside the first; its reply does not
    sl.budget = used0 + slots_mod.perConversation(&e.model, 0) + e.page();
    var calls = [_]Call{.{ .cfg = cfg, .req = chat("zyxwvuts", "1500") }};
    const worst = try stepped(s, &sl, &calls, 0);
    s.hold.store(false, .release);
    defer testing.allocator.free(calls[0].out);
    errdefer std.debug.print("worst {d} budget {d} page {d} used0 {d} tokens {d}\n", .{ worst, sl.budget, e.page(), used0, calls[0].tokens() catch 0 });
    try testing.expect(sl.evictions >= 1);
    try testing.expect(try calls[0].tokens() > 1000); // no plan: the reply itself is not cut
    try testing.expect(worst <= sl.budget + 2 * e.page()); // pages come 256 tokens at a time
}

test "kv budget: under a --ram plan two long replies share it, cut where it is full" {
    var e: Env = undefined;
    try e.init();
    defer e.deinit();
    const cap = slots_mod.perConversation(&e.model, 1200);
    // a plan whose KV + sessions shares hold one 1200-token conversation; serve gives the
    // slots that much (serve.zig: planned)
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = cap, .sessions = 0 };
    var sl = try Slots.init(testing.allocator, &e.model, .{ .output = e.out }, 2, cap);
    defer sl.deinit();
    const s = try Scheduler.create(testing.allocator, testing.io, &sl, .{ .chunk = 64 });
    defer s.destroy();
    try s.start();
    s.hold.store(true, .release);
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &sl, .scheduler = s, .tokenizer = &e.tok, .max_tokens = 4, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };
    var calls = [_]Call{ .{ .cfg = cfg, .req = chat("abcdefgh", "1100") }, .{ .cfg = cfg, .req = chat("zyxwvuts", "1100") } };
    const worst = try stepped(s, &sl, &calls, null);
    s.hold.store(false, .release);
    defer for (&calls) |*c| testing.allocator.free(c.out);
    var sum: usize = 0;
    var least: usize = std.math.maxInt(usize);
    errdefer std.debug.print("worst {d} cap {d} page {d} sum {d}\n{s}\n", .{ worst, cap, e.page(), sum, calls[0].out });
    for (&calls) |*c| {
        try testing.expect(std.mem.indexOf(u8, c.out, "\"finish_reason\":\"length\"") != null);
        const n = try c.tokens();
        sum += n;
        least = @min(least, n);
    }
    // the plan holds about 1200 tokens in all: the younger reply is cut where it is full
    // beside the older, which pauses meanwhile and runs on once that one's idle
    // conversation is evicted (kv_share.zig)
    try testing.expect(least < 1100);
    try testing.expect(worst <= cap + 2 * 2 * e.page() + slots_mod.perConversation(&e.model, 0)); // pages, and the states the share does not count
}

test "kv budget: under a plan the slots' budget only evicts: a reply runs to the plan's fit, even at budget 0" {
    var e: Env = undefined;
    try e.init();
    defer e.deinit();
    const body = "{\"max_tokens\":500,\"messages\":[{\"role\":\"user\",\"content\":\"abcdefgh\"}]}";
    const p = try http.promptIds(testing.allocator, &e.tok, .openai, body, .{});
    defer p.deinit(testing.allocator);
    const cap = (p.ids.len + 200) * kv_room.heldTok(&e.model, .bf16);
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = cap, .sessions = 0 };
    var sl = try Slots.init(testing.allocator, &e.model, .{ .output = e.out }, 1, cap);
    defer sl.deinit();
    const s = try Scheduler.create(testing.allocator, testing.io, &sl, .{ .chunk = 64 });
    defer s.destroy();
    try s.start();
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &sl, .scheduler = s, .tokenizer = &e.tok, .max_tokens = 500, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };
    // serve's budget (the plan's share, which also counts recurrent state), then the
    // governor's under pressure (0: evict every idle conversation)
    for ([_]usize{ cap, 0 }) |b| {
        sl.budget = b;
        var c: Call = .{ .cfg = cfg, .req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ body };
        c.run();
        defer testing.allocator.free(c.out);
        try testing.expectEqual(@as(usize, 200), try c.tokens());
    }
}

test "kv budget (review-b11 F3): under a plan a newcomer that fits alone waits for the running reply, then runs whole; neither is cut short" {
    var e: Env = undefined;
    try e.init();
    defer e.deinit();
    const ba = "{\"max_tokens\":400,\"messages\":[{\"role\":\"user\",\"content\":\"abcdefghabcdefghabcdefghabcdefghabcdefghabcdefghabcdefghabcdefgh\"}]}";
    const bb = "{\"max_tokens\":40,\"messages\":[{\"role\":\"user\",\"content\":\"zyxwvutszyxwvutszyxwvutszyxwvutszyxwvutszyxwvutszyxwvutszyxwvuts\"}]}";
    const pa = try http.promptIds(testing.allocator, &e.tok, .openai, ba, .{});
    defer pa.deinit(testing.allocator);
    const pb = try http.promptIds(testing.allocator, &e.tok, .openai, bb, .{});
    defer pb.deinit(testing.allocator);
    // each prompt fits the share alone with room for a reply; both prompts together do not
    const cap = (pa.ids.len + pb.ids.len - 4) * kv_room.heldTok(&e.model, .bf16);
    try testing.expect(pb.ids.len + 40 < pa.ids.len + pb.ids.len - 4);
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = cap, .sessions = 0 };
    var sl = try Slots.init(testing.allocator, &e.model, .{ .output = e.out }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const s = try Scheduler.create(testing.allocator, testing.io, &sl, .{ .chunk = 64 });
    defer s.destroy();
    try s.start();
    s.hold.store(true, .release);
    defer s.hold.store(false, .release);
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &sl, .scheduler = s, .tokenizer = &e.tok, .max_tokens = 400, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };
    const hdr = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n";
    var a: Call = .{ .cfg = cfg, .req = hdr ++ ba };
    var b: Call = .{ .cfg = cfg, .req = hdr ++ bb };
    const ta = try std.Thread.spawn(.{}, Call.run, .{&a});
    var ja = false;
    defer if (!ja) {
        s.hold.store(false, .release);
        ta.join();
    };
    try waitWaiting(s, 1);
    // A decodes a few tokens alone, then B arrives
    try tickProduced(s, 3);
    const tb = try std.Thread.spawn(.{}, Call.run, .{&b});
    var jb = false;
    defer if (!jb) {
        s.hold.store(false, .release);
        tb.join();
    };
    try waitWaiting(s, 1);
    try tickBothDone(s, &a, &b);
    s.hold.store(false, .release);
    ta.join();
    ja = true;
    tb.join();
    jb = true;
    defer testing.allocator.free(a.out);
    defer testing.allocator.free(b.out);
    errdefer std.debug.print("review-b11 repro: A {d} tokens, B {d} tokens (B fits alone with {d} to spare)\n", .{ a.tokens() catch 0, b.tokens() catch 0, pa.ids.len - 4 - 40 });
    // i73 alone: B got 1 token and A 51 (its budget lowered while B prefilled, for good).
    // With kv_share admission counts A's KV and window: B waits, then runs whole; A keeps
    // all it fits alone (the share less its prompt)
    try testing.expectEqual(pb.ids.len - 4, try a.tokens());
    try testing.expectEqual(@as(usize, 40), try b.tokens());
    try testing.expectEqual(@as(u64, 1), s.mem_waits);
}

test "keepalive flag on: a request queued for memory past the wait bound still gets its 503 + Retry-After" {
    var e: Env = undefined;
    try e.init();
    defer e.deinit();
    http.test_early200 = true; // ZINC_EARLY_200=1
    defer http.test_early200 = null;
    http.test_interval_ms = 0; // every ping is due: the early 200 would fire pre-admission
    defer http.test_interval_ms = null;
    defer http.resetEarlyHeaders();
    const body = "{\"max_tokens\":400,\"messages\":[{\"role\":\"user\",\"content\":\"abcdefgh\"}]}";
    const p = try http.promptIds(testing.allocator, &e.tok, .openai, body, .{});
    defer p.deinit(testing.allocator);
    // two prompts of p.ids.len fit alone; a prompt plus its first reply window plus the
    // other's reservation does not, so the second waits past the 10 ms bound
    const reply_floor = 32; // kv_room.replyFloor() in Env.init
    const cap = (2 * p.ids.len + reply_floor + 4) * kv_room.heldTok(&e.model, .bf16);
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = cap, .sessions = 0 };
    var sl = try Slots.init(testing.allocator, &e.model, .{ .output = e.out }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    // a 10 ms memory-wait bound: the second request is refused (503) while queued
    const s = try Scheduler.create(testing.allocator, testing.io, &sl, .{ .chunk = 64, .mem_wait_ms = 10 });
    defer s.destroy();
    try s.start();
    s.hold.store(true, .release); // stepped by hand below (pause/unpause like the F3 test)
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &sl, .scheduler = s, .tokenizer = &e.tok, .max_tokens = 400, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };
    const hdr = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n";
    var a: Call = .{ .cfg = cfg, .req = hdr ++ body };
    var b: Call = .{ .cfg = cfg, .req = hdr ++ body };
    const ta = try Thread.spawn(.{}, Call.run, .{&a});
    var ja = false;
    defer if (!ja) {
        s.hold.store(false, .release);
        ta.join();
    };
    try waitWaiting(s, 1);
    // A alone: tick until it is admitted and producing
    try tickProduced(s, 3);
    const tb = try Thread.spawn(.{}, Call.run, .{&b});
    var jb = false;
    defer if (!jb) {
        s.hold.store(false, .release);
        tb.join();
    };
    try waitWaiting(s, 1);
    // B waits for memory beside A; its 10 ms bound passes while A is held mid-reply
    try tickBothDone(s, &a, &b);
    s.hold.store(false, .release);
    ta.join();
    ja = true;
    tb.join();
    jb = true;
    defer testing.allocator.free(a.out);
    defer testing.allocator.free(b.out);
    try testing.expectStringStartsWith(b.out, "HTTP/1.1 503");
    try testing.expect(std.mem.indexOf(u8, b.out, "Retry-After: 10\r\n") != null);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, b.out, "HTTP/1.1 "));
}
