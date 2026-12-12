//! /zinc/stats and the per-request max_context, over a socket on the tiny fixture model.
const std = @import("std");
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const bpe = @import("../tok/bpe.zig");
const engine = @import("../engine/model.zig");

fn send(cfg: http.ServerConfig, req: []const u8) ![]u8 {
    return hf.exchange(std.testing.allocator, cfg, req);
}

fn expectReply(cfg: http.ServerConfig, req: []const u8, status: []const u8, fragment: []const u8) !void {
    const r = try send(cfg, req);
    defer std.testing.allocator.free(r);
    std.testing.expect(std.mem.startsWith(u8, r, status) and std.mem.indexOf(u8, r, fragment) != null) catch |e| {
        std.debug.print("reply: {s}\n", .{r});
        return e;
    };
}

test "/zinc/stats: same key as /v1, JSON shape without a model" {
    try http.ignoreSigpipe(null);
    const cfg: http.ServerConfig = .{ .api_key = "k", .read_timeout_ms = 2000, .test_peer = .other };
    const get = "GET /zinc/stats HTTP/1.1\r\nHost: localhost\r\n";
    try expectReply(cfg, get ++ "\r\n", "HTTP/1.1 401", "authentication_error");
    try expectReply(cfg, get ++ "Authorization: Bearer x\r\n\r\n", "HTTP/1.1 401", "authentication_error");
    const r = try send(cfg, get ++ "Authorization: Bearer k\r\n\r\n");
    defer std.testing.allocator.free(r);
    try std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 200"));
    const body = r[std.mem.indexOf(u8, r, "\r\n\r\n").? + 4 ..];
    var p = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{});
    defer p.deinit();
    const o = p.value.object;
    if (@import("builtin").os.tag != .windows) { // Windows: cpu and memory come from /proc (not probed yet)
        try std.testing.expect(o.get("cpu").?.object.get("cores").?.integer > 0);
        try std.testing.expect(o.get("memory").?.object.get("total").?.integer > 0);
    }
    const e = o.get("engine").?.object;
    try std.testing.expectEqual(false, e.get("loaded").?.bool);
    try std.testing.expectEqual(@as(i64, 0), e.get("context").?.object.get("limit").?.integer);
    // the setup routes are behind the same key
    try expectReply(cfg, "GET /zinc/setup/status HTTP/1.1\r\nHost: localhost\r\n\r\n", "HTTP/1.1 401", "authentication_error");
    try expectReply(cfg, "POST /zinc/setup/start HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}", "HTTP/1.1 401", "authentication_error");
    try expectReply(cfg, "GET /zinc/setup/status HTTP/1.1\r\nHost: localhost\r\nx-api-key: k\r\n\r\n", "HTTP/1.1 200", "\"set_up\":false");
    try expectReply(cfg, "POST /zinc/setup/start HTTP/1.1\r\nHost: localhost\r\nx-api-key: k\r\nContent-Length: 2\r\n\r\n{}", "HTTP/1.1 409", "not in setup mode");
}

test "max_context: caps the reply, refuses a prompt over it, must fit the server's" {
    const a = std.testing.allocator;
    try http.ignoreSigpipe(null);
    const tok_json =
        \\{"added_tokens":[{"id":4,"content":"<|im_end|>","special":true}],
        \\ "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"hi":3},"merges":[]}}
    ;
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(a, tok_json);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(a);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(a, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(a, &model, null);
    defer session.deinit();
    session.max_context = 256;
    const cfg: http.ServerConfig = .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = 8, .read_timeout_ms = 2000 };

    const head = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: ";
    const msgs = "\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]";
    var buf: [512]u8 = undefined;
    const post = struct {
        fn f(b: []u8, extra: []const u8) ![]const u8 {
            const body_len = 2 + msgs.len + extra.len;
            const n = (try std.fmt.bufPrint(b, head ++ "{d}\r\n\r\n", .{body_len})).len;
            const rest = try std.mem.concat(std.testing.allocator, u8, &.{ "{", msgs, extra, "}" });
            defer std.testing.allocator.free(rest);
            @memcpy(b[n..][0..rest.len], rest);
            return b[0 .. n + rest.len];
        }
    }.f;

    // the prompt's length, from a request without a limit
    const r0 = try send(cfg, try post(&buf, ",\"n_predict\":0"));
    defer a.free(r0);
    const at = std.mem.indexOf(u8, r0, "\"prompt_tokens\":").? + "\"prompt_tokens\":".len;
    const n = try std.fmt.parseInt(usize, r0[at .. at + std.mem.indexOfNone(u8, r0[at..], "0123456789").?], 10);

    var ex: [64]u8 = undefined;
    try expectReply(cfg, try post(&buf, try std.fmt.bufPrint(&ex, ",\"max_context\":{d}", .{n + 1})), "HTTP/1.1 200", "\"finish_reason\":\"length\"");
    try expectReply(cfg, try post(&buf, try std.fmt.bufPrint(&ex, ",\"max_context\":{d}", .{n + 1})), "HTTP/1.1 200", "\"completion_tokens\":1,");
    try expectReply(cfg, try post(&buf, try std.fmt.bufPrint(&ex, ",\"max_context\":{d}", .{n})), "HTTP/1.1 400", "context_length_exceeded");
    try expectReply(cfg, try post(&buf, try std.fmt.bufPrint(&ex, ",\"stream\":true,\"max_context\":{d}", .{n})), "HTTP/1.1 400", "context_length_exceeded");
    try expectReply(cfg, try post(&buf, try std.fmt.bufPrint(&ex, ",\"stream\":true,\"max_context\":{d}", .{n + 1})), "HTTP/1.1 200", "\"finish_reason\":\"length\"");
    try expectReply(cfg, try post(&buf, ",\"max_context\":257"), "HTTP/1.1 400", "max_context must be");
    try expectReply(cfg, try post(&buf, ",\"stream\":true,\"max_context\":\"x\""), "HTTP/1.1 400", "max_context must be");

    // context use shows in the stats
    try expectReply(cfg, "GET /zinc/stats HTTP/1.1\r\nHost: localhost\r\n\r\n", "HTTP/1.1 200", "\"limit\":256");
}
