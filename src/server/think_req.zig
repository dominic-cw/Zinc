//! A chat request's thinking budget (tok/think_level.zig) for Session.think.
//! API turns honour the client's explicit ask; Zinc Auto (judged on the user's
//! typed words) only when the turn opts in (turn_mode.features). Harness turns
//! always may (their settings name no level, so Auto is their default). An API
//! turn that names no budget or effort can also be capped by time (TimeCap, opt-in).
const std = @import("std");
const bpe = @import("../tok/bpe.zig");
const think_level = @import("../tok/think_level.zig");
const think_budget = @import("../engine/think_budget.zig");
const turn_mode = @import("turn_mode.zig");
const sampler = @import("../tok/sampler.zig");

/// Seconds of thinking an API turn with no budget or effort gets, at the measured rate;
/// 0: no time cap. 90 since the 12-12 eval A/B (tool calls 24/30 and coding 28/30 with and
/// without it; coding took ~30% less time).
pub const think_seconds = 90;

/// The time cap: `seconds` (0: none) at `rate_x10` (the last reply's decode tok/s x 10;
/// 0: nothing measured yet, no cap).
pub const TimeCap = struct { seconds: u32 = 0, rate_x10: u32 = 0 };

/// ZINC_THINK_SECONDS (90: about 900 tokens at 10 tok/s), else think_seconds; 0: off.
pub fn seconds() u32 {
    const v = std.c.getenv("ZINC_THINK_SECONDS") orelse return think_seconds;
    return std.fmt.parseInt(u32, std.mem.span(v), 10) catch think_seconds;
}

/// `limit`, or the tokens `t.seconds` decode at `t.rate_x10` if fewer.
pub fn timeCapped(limit: usize, t: TimeCap) usize {
    if (t.seconds == 0 or t.rate_x10 == 0) return limit;
    const n: usize = @intCast(@as(u64, t.seconds) * t.rate_x10 / 10);
    return @min(limit, n);
}

/// ZINC_THINK_PRESENCE: the presence penalty while thinking of requests that do not say; null: unset.
pub fn envPresence() ?f32 {
    return parsePresence(std.mem.span(std.c.getenv("ZINC_THINK_PRESENCE") orelse return null));
}

fn parsePresence(s: []const u8) ?f32 {
    const v = std.fmt.parseFloat(f32, s) catch return null;
    return if (std.math.isFinite(v)) std.math.clamp(v, -2, 2) else null;
}

/// `p` with a presence penalty for the thinking alone (SampleParams.think): the request's
/// `thinking_presence_penalty`, else `default` (envPresence). As with the other defaults, a
/// client that sent its own sampling (`given`) does not get `default`, or on a harness turn
/// (`fills`: unset fields take defaults) only when it sent presence_penalty itself.
pub fn withPresence(p: sampler.SampleParams, given: u32, tok: *const bpe.Tokenizer, root: ?std.json.ObjectMap, thinking: bool, fills: bool, default: ?f32) sampler.SampleParams {
    if (!thinking) return p;
    const own: ?f32 = if (root) |r| if (r.get(presence_field)) |v| switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    } else null else null;
    const kept = if (fills) given & sampler.SampleParams.given_presence != 0 else given != 0;
    const x = own orelse (if (kept) null else default) orelse return p;
    var out = p;
    out.think = .{ .presence = std.math.clamp(x, -2, 2), .end = tok.special_to_id.get("</think>") orelse return p };
    return out;
}

pub const presence_field = "thinking_presence_penalty";

/// Null when the prompt does not open a <think> or there is no request object. The
/// request's max_tokens still caps thinking and answer together.
pub fn budget(a: std.mem.Allocator, tok: *const bpe.Tokenizer, root: ?std.json.ObjectMap, thinking: bool) !?think_budget.Budget {
    return budgetFor(a, tok, root, thinking, .{ .mode = .harness }, .{});
}

/// As budget; an API turn whose client names no budget or effort (Auto included) also
/// stops thinking at `time`. An explicit ask always wins; harness turns are never capped.
pub fn budgetFor(a: std.mem.Allocator, tok: *const bpe.Tokenizer, root: ?std.json.ObjectMap, thinking: bool, turn: turn_mode.Turn, time: TimeCap) !?think_budget.Budget {
    if (!thinking) return null;
    const r = root orelse return null;
    const allow_auto = turn_mode.features(turn).auto_thinking;
    const msg = try think_level.typedUser(a, r);
    var cap = think_level.budgetFor(r, msg, allow_auto) orelse 0;
    if (turn.mode == .api and think_level.fromRequest(r) == .auto) cap = timeCapped(cap, time);
    return think_budget.init(a, tok, cap, std.math.maxInt(usize));
}

test "a request's level becomes a budget; no thinking, no budget" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tok = try @import("../cli/chat/chat_test.zig").tinyTokenizer(arena.allocator());
    const v = try std.json.parseFromSlice(std.json.Value, a, "{\"reasoning_effort\":\"low\",\"messages\":[]}", .{});
    defer v.deinit();
    const b = (try budget(arena.allocator(), &tok, v.value.object, true)).?;
    try std.testing.expectEqual(@as(usize, think_level.low), b.limit);
    try std.testing.expectEqual(tok.special_to_id.get("</think>").?, b.end);
    try std.testing.expect(b.bridge.len > 0);
    try std.testing.expect((try budget(arena.allocator(), &tok, v.value.object, false)) == null);
}

test "the thinking's presence penalty: the request's, else the default unless the client samples itself" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tok = try @import("../cli/chat/chat_test.zig").tinyTokenizer(arena.allocator());
    const end = tok.special_to_id.get("</think>").?;
    const S = sampler.SampleParams;
    const p: S = .{ .temperature = 1 };
    const v = try std.json.parseFromSlice(std.json.Value, a, "{\"thinking_presence_penalty\":3}", .{});
    defer v.deinit();
    const own = v.value.object;
    // nothing asked, nothing set: unchanged
    try std.testing.expect(withPresence(p, 0, &tok, null, true, false, null).think == null);
    // the default, for the thinking only
    const d = withPresence(p, 0, &tok, null, true, false, 0.5);
    try std.testing.expectEqual(S.Think{ .presence = 0.5, .end = end }, d.think.?);
    try std.testing.expectEqual(@as(f32, 0), d.presence_penalty);
    try std.testing.expect(withPresence(p, 0, &tok, null, false, false, 0.5).think == null); // no thinking
    // a client with its own sampling: no default on an API turn; a harness turn fills it
    // unless presence itself was sent
    try std.testing.expect(withPresence(p, S.given_temperature, &tok, null, true, false, 0.5).think == null);
    try std.testing.expect(withPresence(p, S.given_temperature, &tok, null, true, true, 0.5).think != null);
    try std.testing.expect(withPresence(p, S.given_presence, &tok, null, true, true, 0.5).think == null);
    // the request's own field always holds, clamped as presence_penalty is
    try std.testing.expectEqual(@as(f32, 2), withPresence(p, S.given_presence, &tok, own, true, false, 0.5).think.?.presence);
    try std.testing.expectEqual(@as(?f32, 0.5), parsePresence("0.5"));
    try std.testing.expectEqual(@as(?f32, 2), parsePresence("9"));
    try std.testing.expectEqual(@as(?f32, null), parsePresence("nan"));
    try std.testing.expectEqual(@as(?f32, null), parsePresence("x"));
}

test "API turns honour the client's budget; Auto only on the X-Zinc-Think opt-in" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const tok = try @import("../cli/chat/chat_test.zig").tinyTokenizer(aa);
    const explicit = try std.json.parseFromSlice(std.json.Value, a, "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16000},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
    defer explicit.deinit();
    try std.testing.expectEqual(@as(usize, 16000), (try budgetFor(aa, &tok, explicit.value.object, true, .{ .mode = .api }, .{})).?.limit);
    const noask = try std.json.parseFromSlice(std.json.Value, a, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
    defer noask.deinit();
    try std.testing.expectEqual(@as(usize, think_level.high), (try budgetFor(aa, &tok, noask.value.object, true, .{ .mode = .api }, .{})).?.limit);
    try std.testing.expectEqual(@as(usize, think_level.low), (try budgetFor(aa, &tok, noask.value.object, true, .{ .mode = .api, .think_auto = true }, .{})).?.limit);
    try std.testing.expectEqual(@as(usize, think_level.low), (try budget(aa, &tok, noask.value.object, true)).?.limit); // harness default
}

test "Auto judges the typed words: a tool_result turn looks back, a reminder is stripped" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const tok = try @import("../cli/chat/chat_test.zig").tinyTokenizer(aa);
    const cc = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"<system-reminder>ctx</system-reminder>write a game in rust\"}]},{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":\"body\"}]}]}";
    const v = try std.json.parseFromSlice(std.json.Value, a, cc, .{});
    defer v.deinit();
    // lastUser would see the tool_result turn (no text); typedUser judges the typed ask
    try std.testing.expectEqual(@as(usize, 0), think_level.lastUser(v.value.object).len);
    try std.testing.expectEqualStrings("write a game in rust", try think_level.typedUser(aa, v.value.object));
    try std.testing.expectEqual(@as(usize, think_level.high / 2), (try budget(aa, &tok, v.value.object, true)).?.limit);
}

test "with ZINC_THINK_SECONDS=90 an API turn that names no budget thinks about 90 s at the measured rate; an explicit ask is not capped" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const tok = try @import("../cli/chat/chat_test.zig").tinyTokenizer(aa);
    const api: turn_mode.Turn = .{ .mode = .api };
    const slow: TimeCap = .{ .seconds = 90, .rate_x10 = 100 }; // ZINC_THINK_SECONDS=90 at 10 tok/s
    const fast: TimeCap = .{ .seconds = 90, .rate_x10 = 1000 }; // at 100 tok/s
    const Case = struct { body: []const u8, turn: turn_mode.Turn = api, time: TimeCap = slow, want: usize };
    const code = "{\"messages\":[{\"role\":\"user\",\"content\":\"write a game in rust\"}]}";
    const cases = [_]Case{
        .{ .body = code, .want = 900 }, // no ask: high (8192), stopped at 90 s x 10 tok/s
        .{ .body = code, .time = fast, .want = think_level.high }, // a fast box keeps 8192
        .{ .body = code, .time = .{ .seconds = 90 }, .want = think_level.high }, // no rate measured yet
        .{ .body = code, .time = .{ .seconds = think_seconds, .rate_x10 = 100 }, .want = 900 }, // the default: 90 s
        .{ .body = code, .turn = .{ .mode = .api, .think_auto = true }, .want = 900 }, // Auto (4096) is capped too
        .{ .body = "{\"chat_template_kwargs\":{\"enable_thinking\":true},\"messages\":[]}", .want = 900 }, // thinking on, no budget
        .{ .body = "{\"thinking\":{\"type\":\"adaptive\"},\"messages\":[]}", .want = 900 },
        .{ .body = "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16000},\"messages\":[]}", .want = 16000 },
        .{ .body = "{\"reasoning_effort\":\"high\",\"messages\":[]}", .want = think_level.high },
        .{ .body = "{\"output_config\":{\"effort\":\"low\"},\"messages\":[]}", .want = think_level.low },
        .{ .body = code, .turn = .{ .mode = .harness }, .want = think_level.high / 2 }, // harness: its own level
    };
    for (cases) |c| {
        const v = try std.json.parseFromSlice(std.json.Value, a, c.body, .{});
        defer v.deinit();
        const b = (try budgetFor(aa, &tok, v.value.object, true, c.turn, c.time)).?;
        try std.testing.expectEqual(c.want, b.limit);
    }
    try std.testing.expectEqual(@as(usize, 225), timeCapped(8192, .{ .seconds = 90, .rate_x10 = 25 })); // 2.5 tok/s
}

test "the time cap is 90 s by default and ZINC_THINK_SECONDS=0 turns it off" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    _ = env.unsetenv("ZINC_THINK_SECONDS");
    try std.testing.expectEqual(@as(u32, 90), seconds()); // the default since the 12-12 A/B
    try std.testing.expectEqual(@as(usize, 900), timeCapped(8192, .{ .seconds = seconds(), .rate_x10 = 100 }));
    _ = env.setenv("ZINC_THINK_SECONDS", "0", 1);
    defer _ = env.unsetenv("ZINC_THINK_SECONDS");
    try std.testing.expectEqual(@as(u32, 0), seconds());
    try std.testing.expectEqual(@as(usize, 8192), timeCapped(8192, .{ .seconds = seconds(), .rate_x10 = 100 }));
}
