//! /v1 turns' guards, on the tiny model: a looping reply ends early with length (serial
//! and scheduler, buffered and streamed); one that does not loop comes back token for
//! token as it would without the guard; every API path notes the rate the thinking cap reads.
const std = @import("std");
const repeat_guard = @import("../tok/repeat_guard.zig");
const testing = std.testing;
const http = @import("http.zig");
const engine = @import("../engine/model.zig");
const turn_mode = @import("turn_mode.zig");
const sched_test = @import("http_sched_test.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;

pub const max = 400;
// greedy, and a negative frequency penalty: the tiny model repeats itself (it never does
// greedily on its own: its replies end by themselves)
pub const looping = "\"max_tokens\":400,\"temperature\":0,\"frequency_penalty\":-2,\"chat_template_kwargs\":{\"enable_thinking\":false}";
pub const user = "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]";

fn request(alloc: std.mem.Allocator, path: []const u8, body: []const u8) ![]u8 {
    return std.fmt.allocPrint(alloc, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ path, body.len, body });
}

pub fn post(alloc: std.mem.Allocator, cfg: http.ServerConfig, path: []const u8, body: []const u8) !std.json.Parsed(std.json.Value) {
    const req = try request(alloc, path, body);
    defer alloc.free(req);
    const r = try http.handleRequest(alloc, cfg, req);
    defer alloc.free(r.body);
    try testing.expectEqualStrings("200 OK", r.status);
    return std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
}

/// A streamed reply's whole body.
fn stream(alloc: std.mem.Allocator, cfg: http.ServerConfig, path: []const u8, body: []const u8) !sched_test.Peer {
    var p: sched_test.Peer = .{ .req = try request(alloc, path, body) };
    p.run(cfg);
    alloc.free(p.req);
    return p;
}

/// The number after `key` in `s`.
fn after(s: []const u8, key: []const u8) !usize {
    const at = (std.mem.indexOf(u8, s, key) orelse return error.Missing) + key.len;
    var end = at;
    while (end < s.len and std.ascii.isDigit(s[end])) end += 1;
    return std.fmt.parseInt(usize, s[at..end], 10);
}

pub fn get(v: std.json.Value, path: []const []const u8) std.json.Value {
    var x = v;
    for (path) |k| x = if (x == .array) x.array.items[std.fmt.parseInt(usize, k, 10) catch 0] else x.object.get(k).?;
    return x;
}

/// A looping reply stops early, and every API says it was cut.
fn expectLoopEndsEarly(alloc: std.mem.Allocator, cfg: http.ServerConfig, buffered: bool) !void {
    if (buffered) {
        const p = try post(alloc, cfg, "/v1/chat/completions", "{" ++ looping ++ "," ++ user ++ "}");
        defer p.deinit();
        try testing.expectEqualStrings("length", get(p.value, &.{ "choices", "0", "finish_reason" }).string);
        try testing.expect(get(p.value, &.{ "usage", "completion_tokens" }).integer < max / 4);
        const r = try post(alloc, cfg, "/v1/responses", "{\"max_output_tokens\":400,\"temperature\":0,\"frequency_penalty\":-2,\"input\":\"abc\"}");
        defer r.deinit();
        try testing.expectEqualStrings("incomplete", get(r.value, &.{"status"}).string);
    }
    var o = try stream(alloc, cfg, "/v1/chat/completions", "{\"stream\":true,\"stream_options\":{\"include_usage\":true}," ++ looping ++ "," ++ user ++ "}");
    defer o.body.deinit(alloc);
    try testing.expect(std.mem.indexOf(u8, o.body.items, "\"finish_reason\":\"length\"") != null);
    try testing.expect(try after(o.body.items, "\"completion_tokens\":") < max / 4);
    var a = try stream(alloc, cfg, "/v1/messages", "{\"stream\":true," ++ looping ++ "," ++ user ++ "}");
    defer a.body.deinit(alloc);
    try testing.expect(std.mem.indexOf(u8, a.body.items, "\"stop_reason\":\"max_tokens\"") != null);
    try testing.expect(try after(a.body.items, "\"output_tokens\":") < max / 4);
    // the next reply, ended by a stop string, is not reported as cut
    var t = try stream(alloc, cfg, "/v1/chat/completions", "{\"stream\":true,\"max_tokens\":40,\"temperature\":0,\"stop\":[\"t\"],\"chat_template_kwargs\":{\"enable_thinking\":false}," ++ user ++ "}");
    defer t.body.deinit(alloc);
    try testing.expect(std.mem.indexOf(u8, t.body.items, "\"finish_reason\":\"stop\"") != null);
}

test "an API turn that loops ends early with length (serial session and scheduler)" {
    const alloc = testing.allocator;
    // the tiny model's loop, cut at its first 3 copies (the tokens a real loop must run: repeat_guard's tests)
    const cover = repeat_guard.short_cover;
    repeat_guard.short_cover = 0;
    defer repeat_guard.short_cover = cover;
    var tok = try sched_test.tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    try testing.expect(turn_mode.features(.{ .mode = .api }).repeat_guard);

    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    try expectLoopEndsEarly(alloc, .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = max }, true);

    var slots = try Slots.init(alloc, &model, .{ .max_context = 4096 }, 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(alloc, testing.io, &slots, .{ .chunk = 64 });
    defer s.destroy();
    try s.start();
    try expectLoopEndsEarly(alloc, .{ .io = testing.io, .slots = &slots, .scheduler = s, .tokenizer = &tok, .max_tokens = max, .queue_timeout_ms = 30_000 }, false);
}

test "an API reply that does not loop is the same with the guard as without it" {
    const alloc = testing.allocator;
    var tok = try sched_test.tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    var plain = try engine.Session.init(alloc, &model, null);
    defer plain.deinit();
    const cfg: http.ServerConfig = .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = max };
    // long greedy replies that end by themselves (about 400 and 300 tokens)
    for ([_][]const u8{ "zz", "x y z" }) |c| {
        const body = try std.fmt.allocPrint(alloc, "{{\"max_tokens\":{d},\"temperature\":0,\"chat_template_kwargs\":{{\"enable_thinking\":false}},\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}}]}}", .{ max, c });
        defer alloc.free(body);
        const p = try post(alloc, cfg, "/v1/chat/completions", body);
        defer p.deinit();
        try testing.expect(!session.looping);
        // the same request, rendered and sampled as serve does, on a session with no guard
        var prompt = try http.promptIds(alloc, &tok, .openai, body, .{});
        defer prompt.deinit(alloc);
        const gp = http.parseGenParams(alloc, body, cfg.max_tokens, cfg.default_sample);
        const sample = http.applySample(gp.sample, cfg.default_sample, prompt.thinking, false, turn_mode.features(.{ .mode = .api }));
        try testing.expect(!plain.guard_repeat);
        const ids = try plain.generate(alloc, prompt.ids, max, tok.special_to_id.get("<|im_end|>"), sample);
        defer alloc.free(ids);
        try testing.expect(ids.len > 200);
        const text = try tok.decode(alloc, ids);
        defer alloc.free(text);
        try testing.expectEqualStrings(text, get(p.value, &.{ "choices", "0", "message", "content" }).string);
        try testing.expectEqual(@as(i64, @intCast(ids.len)), get(p.value, &.{ "usage", "completion_tokens" }).integer);
    }
}

test "every API path notes the decode rate the thinking time cap reads" {
    const alloc = testing.allocator;
    var tok = try sched_test.tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    const cfg: http.ServerConfig = .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = max };
    const off = "\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}";
    const Case = struct { path: []const u8, body: []const u8, streamed: bool = false };
    const cases = [_]Case{
        .{ .path = "/v1/messages", .body = "{\"max_tokens\":20," ++ off ++ "," ++ user ++ "}" },
        .{ .path = "/v1/responses", .body = "{\"max_output_tokens\":20," ++ off ++ ",\"input\":\"abc\"}" },
        .{ .path = "/v1/chat/completions", .body = "{\"max_tokens\":20," ++ off ++ "," ++ user ++ "}" },
        .{ .path = "/v1/messages", .body = "{\"stream\":true,\"max_tokens\":20," ++ off ++ "," ++ user ++ "}", .streamed = true },
        .{ .path = "/v1/responses", .body = "{\"stream\":true,\"max_output_tokens\":20," ++ off ++ ",\"input\":\"abc\"}", .streamed = true },
    };
    for (cases) |c| {
        http.noteRate(.{ .tokens = 2, .first_ns = 1, .last_ns = 1 + 10 * std.time.ns_per_s }); // 0.1 tok/s
        try testing.expectEqual(@as(u32, 1), http.thinkClock().rate_x10);
        if (c.streamed) {
            var p = try stream(alloc, cfg, c.path, c.body);
            p.body.deinit(alloc);
        } else {
            const p = try post(alloc, cfg, c.path, c.body);
            p.deinit();
        }
        // the tiny model's own rate now: far above 0.1 tok/s
        testing.expect(http.thinkClock().rate_x10 > 10) catch |e| {
            std.debug.print("{s} streamed={}: rate_x10 {d}\n", .{ c.path, c.streamed, http.thinkClock().rate_x10 });
            return e;
        };
    }
}
