//! API-spec conformance of the OpenAI, Responses and Anthropic replies.
const std = @import("std");
const http = @import("http.zig");
const ctl = @import("../tok/ctl.zig");
const responses = @import("responses.zig");
const pull_mtp = @import("../cli/pull_mtp.zig");
const seccomp = @import("../tools/seccomp.zig");
const mcp_stdio = @import("../tools/mcp_stdio.zig");
const mcp_rpc = @import("../tools/mcp_rpc.zig");
const conv_turn = @import("conv_turn.zig");
const settings_api = @import("settings_api.zig");
const stream_decoder = @import("../tok/stream_decoder.zig");
const testing = std.testing;
const bpe = @import("../tok/bpe.zig");
const engine = @import("../engine/model.zig");

fn has(s: []const u8, needle: []const u8) bool {
    return std.mem.indexOf(u8, s, needle) != null;
}

test "OpenAI chat: created on the reply and every chunk, the role first, no bogus call from a cut one" {
    const a = testing.allocator;
    const full = try http.formatOpenAiResponse(a, ctl.marked("hi<|im_end|>"));
    defer a.free(full);
    try testing.expect(has(full, "\"created\":"));

    const sse = try http.formatOpenAiSse(a, ctl.marked("hi<|im_end|>"));
    defer a.free(sse);
    try testing.expect(std.mem.startsWith(u8, sse, "data: {"));
    const first = sse[6..std.mem.indexOf(u8, sse, "\n\n").?];
    try testing.expect(has(first, "\"delta\":{\"role\":\"assistant\",\"content\":\"\"}"));
    try testing.expect(has(first, "\"created\":"));
    var it = std.mem.splitSequence(u8, sse, "\n\n");
    while (it.next()) |rec| {
        if (rec.len == 0 or std.mem.eql(u8, rec, "data: [DONE]")) continue;
        try testing.expect(has(rec, "\"created\":") and has(rec, "\"object\":\"chat.completion.chunk\""));
    }

    // the model's output ends inside a <tool_call>: finish_reason length, no call
    const cut = ctl.marked("ok<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/ma");
    const r = try http.formatOpenAiResponse(a, cut);
    defer a.free(r);
    try testing.expect(has(r, "\"finish_reason\":\"length\"") and !has(r, "tool_calls"));
    const s = try http.formatOpenAiSse(a, cut);
    defer a.free(s);
    try testing.expect(has(s, "\"finish_reason\":\"length\"") and !has(s, "tool_calls"));
    const ant = try http.formatAnthropicResponse(a, cut);
    defer a.free(ant);
    try testing.expect(has(ant, "\"stop_reason\":\"max_tokens\"") and !has(ant, "tool_use"));
}

test "a tool call in JSON form reaches its tool" {
    const a = testing.allocator;
    const r = try http.formatOpenAiResponse(a, ctl.marked("<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.zig\"}}\n</tool_call>"));
    defer a.free(r);
    try testing.expect(has(r, "\"name\":\"read_file\"") and has(r, "\"finish_reason\":\"tool_calls\""));
    try testing.expect(has(r, "{\\\"path\\\":\\\"a.zig\\\"}") and !has(r, "unknown_tool"));
}

test "Anthropic buffered SSE carries usage in message_start and message_delta" {
    const a = testing.allocator;
    const s = try http.formatAnthropicSse(a, ctl.marked("hi<|im_end|>"));
    defer a.free(s);
    try testing.expect(has(s, "\"stop_sequence\":null,\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}"));
    try testing.expect(has(s, "},\"usage\":{\"input_tokens\":"));
}

test "chat completions: n above 1 and max_tokens of 0 or less are 400" {
    const a = testing.allocator;
    const head = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const msg = ",\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]";
    inline for ([_][]const u8{ "{\"n\":2" ++ msg ++ "}", "{\"n\":2.5" ++ msg ++ "}", "{\"max_tokens\":0" ++ msg ++ "}", "{\"max_completion_tokens\":-5" ++ msg ++ "}", "{\"temperature\":\"hot\"" ++ msg ++ "}" }) |body| {
        const r = try http.handleRequest(a, .{}, head ++ body);
        defer a.free(r.body);
        try testing.expectEqualStrings("400 Bad Request", r.status);
        try testing.expect(has(r.body, "\"type\":\"invalid_request_error\""));
    }
    // n of 1 and llama.cpp's -1 (no limit) pass the check (then: no model)
    const ok = try http.handleRequest(a, .{}, head ++ "{\"n\":1,\"max_tokens\":-1" ++ msg ++ "}");
    defer a.free(ok.body);
    try testing.expectEqualStrings("503 Service Unavailable", ok.status);
}

test "request checks: previous_response_id, parameters on every API, and a required conversation" {
    const a = testing.allocator;
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(a,
        \\{"added_tokens":[{"id":4,"content":"<|im_end|>","special":true}], "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"hi":3},"merges":[]}}
    );
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(a);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(a, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(a, &model, null);
    defer session.deinit();
    const cfg: http.ServerConfig = .{ .model_path = "fixture", .loaded_model = &session, .tokenizer = &tok, .max_tokens = 3, .default_sample = .{ .temperature = 0, .given = 1 } };
    // B4: previous_response_id with a string is a 400 naming the reason; null is fine.
    {
        const head = "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n\r\n";
        const r = try http.handleRequest(a, cfg, head ++ "{\"previous_response_id\":\"resp_x\",\"input\":\"abc\"}");
        defer a.free(r.body);
        try testing.expectEqualStrings("400 Bad Request", r.status);
        try testing.expect(has(r.body, "previous_response_id is not supported: Zinc keeps no response state; send the whole conversation in input"));
        const ok = try http.handleRequest(a, cfg, head ++ "{\"previous_response_id\":null,\"input\":\"abc\"}");
        defer a.free(ok.body);
        try testing.expectEqualStrings("200 OK", ok.status);
    }
    // B6: invalid length/sampling fields are 400 on every API.
    const bad = [_][2][]const u8{
        .{ "/v1/responses", "{\"max_output_tokens\":0,\"input\":\"abc\"}" },
        .{ "/v1/messages", "{\"max_tokens\":0,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}" },
        .{ "/v1/chat/completions", "{\"n\":2.5,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}" },
        .{ "/v1/chat/completions", "{\"temperature\":\"hot\",\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}" },
        .{ "/v1/messages", "{\"top_p\":\"x\",\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}" },
        .{ "/v1/responses", "{\"temperature\":\"hot\",\"input\":\"abc\"}" },
    };
    for (bad) |c| {
        const req = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\n\r\n{s}", .{ c[0], c[1] });
        defer a.free(req);
        const r = try http.handleRequest(a, cfg, req);
        defer a.free(r.body);
        try testing.expectEqualStrings("400 Bad Request", r.status);
        try testing.expect(has(r.body, "\"type\":\"invalid_request_error\""));
        // a bad field is not a context overflow (clients compact or give up on that code)
        try testing.expect(!has(r.body, "context_length_exceeded"));
        if (has(c[1], "\"temperature\":\"hot\"")) try testing.expect(has(r.body, "temperature must be a number"));
        if (has(c[1], "\"top_p\":\"x\"")) try testing.expect(has(r.body, "top_p must be a number"));
    }
    // B7: no conversation is a 400 on chat completions and messages.
    const no_conv = [_][2][]const u8{
        .{ "/v1/chat/completions", "{}" },
        .{ "/v1/chat/completions", "{\"messages\":[]}" },
        .{ "/v1/chat/completions", "{\"messages\":\"x\"}" },
        .{ "/v1/messages", "{}" },
        .{ "/v1/messages", "{\"messages\":[]}" },
        .{ "/v1/messages", "{\"messages\":\"x\"}" },
        .{ "/v1/responses", "{}" },
        .{ "/v1/responses", "{\"input\":[]}" },
    };
    for (no_conv) |c| {
        const req = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\n\r\n{s}", .{ c[0], c[1] });
        defer a.free(req);
        const r = try http.handleRequest(a, cfg, req);
        defer a.free(r.body);
        try testing.expectEqualStrings("400 Bad Request", r.status);
    }
    // and a one-message body still answers
    const one = try http.handleRequest(a, cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}");
    defer a.free(one.body);
    try testing.expectEqualStrings("200 OK", one.status);
    // max_tokens -1 (no limit) and n_predict 0 still answer
    const neg = try http.handleRequest(a, cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"max_tokens\":-1,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}");
    defer a.free(neg.body);
    try testing.expectEqualStrings("200 OK", neg.status);
    const np0 = try http.handleRequest(a, cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"n_predict\":0,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}");
    defer a.free(np0.body);
    try testing.expectEqualStrings("200 OK", np0.status);
    // n: null is OpenAI's default (1), as temperature/top_p/max_tokens null are
    const nnull = try http.handleRequest(a, cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"n\":null,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}");
    defer a.free(nnull.body);
    try testing.expectEqualStrings("200 OK", nnull.status);
}

test "a failure after the SSE headers is an SSE error, not a second status line" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no AF_UNIX socketpair
    var fds: [2]std.c.fd_t = undefined;
    try testing.expectEqual(0, std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
    defer _ = std.c.close(fds[1]);
    conv_turn.fail(fds[0], true, error.OutOfMemory);
    conv_turn.fail(fds[0], false, error.OutOfMemory);
    _ = std.c.close(fds[0]);
    var buf: [1024]u8 = undefined;
    const n: usize = @intCast(std.c.read(fds[1], &buf, buf.len));
    const got = buf[0..n];
    try testing.expect(std.mem.startsWith(u8, got, "data: {\"error\":{\"message\":\"not enough memory"));
    try testing.expect(has(got, "--lite"));
    try testing.expect(has(got, "HTTP/1.1 500")); // the pre-headers one
    try testing.expect(std.mem.indexOf(u8, got, "HTTP/1.1").? > 0);
}

test "writeAtomic: concurrent writers use their own temp files" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}/settings.json", .{tmp.sub_path});
    const W = struct {
        fn run(p: []const u8, i: usize) void {
            var ar = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer ar.deinit();
            for (0..20) |_| settings_api.writeAtomic(ar.allocator(), testing.io, p, if (i % 2 == 0) "{\"a\":1}" else "{\"b\":22}") catch @panic("write");
        }
    };
    var ts: [4]std.Thread = undefined;
    for (&ts, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, W.run, .{ path, i });
    for (ts) |t| t.join();
    const got = try std.Io.Dir.cwd().readFileAlloc(io, path, testing.allocator, .limited(1 << 10));
    defer testing.allocator.free(got);
    try testing.expect(std.mem.eql(u8, got, "{\"a\":1}") or std.mem.eql(u8, got, "{\"b\":22}"));
    var d = try tmp.dir.openDir(io, ".", .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |e| try testing.expect(!std.mem.endsWith(u8, e.name, ".tmp"));
}

test "pull --mtp: an unexpected index or header is an error, not a panic" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        "[]",
        "{\"mtp.a\":5}",
        "{\"mtp.a\":{\"dtype\":\"F32\",\"shape\":[1]}}",
        "{\"mtp.a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,4]}}",
        "{\"mtp.a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[-1,4]}}",
        "{\"mtp.a\":{\"dtype\":7,\"shape\":[1],\"data_offsets\":[0,4]}}",
        "{\"mtp.a\":{\"dtype\":\"F32\",\"shape\":\"x\",\"data_offsets\":[0,4]}}",
        "{\"mtp.a\":{\"dtype\":\"F32\",\"shape\":[1.5],\"data_offsets\":[0,4]}}",
    }) |h| {
        var pieces: std.ArrayList(pull_mtp.Piece) = .empty;
        try testing.expectError(error.BadIndex, pull_mtp.plan(a, &.{"s"}, &.{h}, &.{0}, &pieces));
    }
}

test "the seccomp memfd is CLOEXEC: only the bwrap child is handed it" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const fd = try seccomp.memfd(testing.allocator);
    if (fd < 0) return error.SkipZigTest;
    defer _ = std.c.close(fd);
    const flags = std.c.fcntl(fd, std.c.F.GETFD, @as(c_int, 0));
    try testing.expect(flags & std.c.FD_CLOEXEC != 0);
}

test "MCP stdio: a send to a server that never reads fails at its deadline" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const a = testing.allocator;
    var s = try mcp_stdio.spawn(a, testing.io, "sleep", &.{"30"}, &.{});
    defer s.deinit();
    const big = try a.alloc(u8, 4 << 20);
    defer a.free(big);
    @memset(big, 'x');
    try testing.expectError(error.Timeout, s.send(big, mcp_rpc.now(testing.io) + 300));
}

const Sink = struct {
    out: *std.ArrayList(u8),
    pub fn write(self: @This(), data: []const u8) !void {
        try self.out.appendSlice(testing.allocator, data);
    }
};

/// The event names of an SSE text, in order.
fn names(a: std.mem.Allocator, sse: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var it = std.mem.splitSequence(u8, sse, "\n\n");
    while (it.next()) |rec| {
        if (!std.mem.startsWith(u8, rec, "event: ")) continue;
        try out.appendSlice(a, rec[7..std.mem.indexOfScalar(u8, rec, '\n').?]);
        try out.append(a, ' ');
    }
    return out.toOwnedSlice(a);
}

test "Responses stream: documented events in order, incomplete when cut by length" {
    const a = testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    const Em = responses.Emitter(Sink);
    var em: Em = .{ .alloc = a, .sink = .{ .out = &buf }, .tools = null, .id = 7, .model = "m", .truncated = true };
    defer em.deinit();
    var dec = stream_decoder.StreamDecoder.initWithThinking(a, true);
    defer dec.deinit();
    try em.begin();
    try dec.feed(ctl.marked("plan</think>said<tool_call>\n<function=f>\n</function>\n</tool_call>"), &em, Em.onEvent);
    try dec.flush(&em, Em.onEvent);
    a.free(try em.finish(.{}));
    const n = try names(a, buf.items);
    defer a.free(n);
    try testing.expectEqualStrings(
        "response.created response.output_item.added response.reasoning_summary_part.added response.reasoning_summary_text.delta " ++
            "response.reasoning_summary_text.done response.reasoning_summary_part.done response.output_item.done " ++
            "response.output_item.added response.content_part.added response.output_text.delta response.output_text.done " ++
            "response.content_part.done response.output_item.done " ++
            "response.output_item.added response.function_call_arguments.delta response.function_call_arguments.done response.output_item.done " ++
            "response.incomplete ",
        n,
    );
}
