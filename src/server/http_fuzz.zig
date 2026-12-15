//! Fuzz targets for the server: raw bytes over a socket, the router, and what the
//! formatters make of arbitrary model output.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const fuzz = @import("../fuzz.zig");
const ctl = @import("../tok/ctl.zig");
const http = @import("http.zig");
const responses = @import("responses.zig");
const bpe = @import("../tok/bpe.zig");
const engine = @import("../engine/model.zig");

const H = "Host: localhost\r\n";
pub const req_seeds = [_][]const u8{
    "GET /health HTTP/1.1\r\n" ++ H ++ "\r\n",
    "GET /v1/models HTTP/1.1\r\n" ++ H ++ "Authorization: Bearer k\r\n\r\n",
    "GET /props HTTP/1.1\r\n" ++ H ++ "x-api-key: k\r\nOrigin: http://localhost:8080\r\n\r\n",
    "POST /tokenize HTTP/1.1\r\n" ++ H ++ "Content-Length: 17\r\n\r\n{\"content\":\"abc\"}",
    "POST /v1/chat/completions HTTP/1.1\r\n" ++ H ++ "x-api-key: k\r\nContent-Length: 63\r\n\r\n{\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}",
    "POST /v1/messages?beta=true HTTP/1.1\r\n" ++ H ++ "x-api-key: k\r\n\r\n{\"stream\":true,\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"enabled\"}}",
    "POST /v1/responses HTTP/1.1\r\n" ++ H ++ "x-api-key: k\r\n\r\n{\"max_output_tokens\":2,\"input\":\"abc\",\"stop\":[\"b\"],\"tools\":[{\"type\":\"function\",\"name\":\"f\"}]}",
    "GET /v1/model/placement HTTP/1.1\r\n" ++ H ++ "x-api-key: k\r\n\r\n",
    "HEAD /index.html HTTP/1.1\r\n" ++ H ++ "Transfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n0\r\n\r\n",
};

/// Send `in`, half-close, and collect the reply while connection() runs (a reader thread,
/// so a long reply cannot block it).
pub fn exchange(a: std.mem.Allocator, cfg: http.ServerConfig, in: []const u8) ![]u8 {
    var fds: [2]libc.fd_t = undefined;
    if (libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds) != 0) return error.Socket;
    defer _ = libc.close(fds[1]);
    const Reader = struct {
        fn run(fd: libc.fd_t, out: *std.ArrayList(u8)) void {
            var buf: [4096]u8 = undefined;
            while (true) {
                const n = libc.read(fd, &buf, buf.len);
                if (n <= 0) return;
                out.appendSlice(std.testing.allocator, buf[0..@intCast(n)]) catch return;
            }
        }
    };
    var reply: std.ArrayList(u8) = .empty;
    errdefer reply.deinit(std.testing.allocator);
    // a socket pair holds 8 KiB on macOS (~200 on Linux): make room, or the write blocks
    // (Windows: the pair is loopback TCP with autotuned buffers)
    if (@import("builtin").os.tag != .windows) {
        var have: c_int = 0;
        var sz: std.c.socklen_t = @sizeOf(c_int);
        _ = std.c.getsockopt(fds[1], std.c.SOL.SOCKET, std.c.SO.SNDBUF, @ptrCast(&have), &sz);
        const want: c_int = @intCast(@min(in.len + 65536, 8 << 20));
        if (want > have) for ([2]u32{ std.c.SO.SNDBUF, std.c.SO.RCVBUF }, [2]std.c.fd_t{ fds[1], fds[0] }) |o, fd| {
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, o, std.mem.asBytes(&want), @sizeOf(c_int));
        };
    }
    // Written (and half-closed) before connection() runs, as a client that sent it all; but
    // from a thread, since the buffer can be short of the input (setsockopt is capped by
    // net.core.wmem_max): a write still blocked after 2 s lets connection() start reading.
    // The reader starts after that: on Windows a shutdown() waits out a recv() in progress.
    const Writer = struct {
        fn run(fd: libc.fd_t, bytes: []const u8, done: *std.atomic.Value(bool)) void {
            defer done.store(true, .release);
            var off: usize = 0;
            while (off < bytes.len) {
                const n = libc.write(fd, bytes[off..].ptr, bytes.len - off);
                if (n <= 0) break;
                off += @intCast(n);
            }
            _ = libc.shutdown(fd, libc.SHUT.WR);
        }
    };
    var written: std.atomic.Value(bool) = .init(false);
    const w = try std.Thread.spawn(.{}, Writer.run, .{ fds[1], in, &written });
    const t0 = std.Io.Clock.awake.now(std.testing.io);
    while (!written.load(.acquire) and t0.durationTo(std.Io.Clock.awake.now(std.testing.io)).toMilliseconds() < 2000)
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    const t = try std.Thread.spawn(.{}, Reader.run, .{ fds[1], &reply });
    http.connection(a, cfg, fds[0]); // closes fds[0]
    w.join();
    t.join();
    return reply.toOwnedSlice(std.testing.allocator);
}

fn socketOne(cfg: http.ServerConfig, a: std.mem.Allocator, in: []const u8) !void {
    const reply = try exchange(a, cfg, in);
    defer std.testing.allocator.free(reply);
    if (reply.len > 0 and !std.mem.startsWith(u8, reply, "HTTP/1.1 ")) return error.Invariant;
}

test "fuzz: raw requests over a socket, no model" {
    try http.ignoreSigpipe(null);
    try fuzz.run("http_socket", &req_seeds, .{ .iters = 300 }, http.ServerConfig{ .api_key = "k", .read_timeout_ms = 2000, .test_peer = .other }, socketOne);
}

fn routerOne(cfg: http.ServerConfig, a: std.mem.Allocator, in: []const u8) !void {
    const r = try http.handleRequest(a, cfg, in);
    defer a.free(r.body);
    if (std.mem.eql(u8, r.content_type, "application/json")) try fuzz.expectJson(a, r.body);
}

test "fuzz: the router, no model" {
    try fuzz.run("http_router", &req_seeds, .{}, http.ServerConfig{ .api_key = "k" }, routerOne);
}

test "fuzz: chat over a socket through the tiny model" {
    const gpa = std.testing.allocator;
    try http.ignoreSigpipe(null);
    const tok_json = try outputTokenizer(gpa);
    defer gpa.free(tok_json);
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(gpa, tok_json);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    session.max_context = 256;
    const cfg: http.ServerConfig = .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = 16, .api_key = "k", .read_timeout_ms = 2000 };
    const chat_fuzz = @import("../tok/chat_fuzz.zig");
    var cases = try chat_fuzz.seeds(gpa);
    defer cases.deinit();
    var bodies: std.ArrayList([]const u8) = .empty;
    defer bodies.deinit(gpa);
    for (cases.value.array.items) |c| try bodies.append(gpa, c.object.get("request").?.string);
    try bodies.appendSlice(gpa, &.{ "{\"stream\":true,\"max_tokens\":2,\"stop\":[\"a\"],\"seed\":1,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}", "{\"stream\":true,\"input\":\"abc\",\"stream_options\":{\"include_usage\":true}}" });
    var ctx: ModelCtx = .{ .cfg = cfg };
    try fuzz.run("http_model", bodies.items, .{ .iters = 30, .json = true }, &ctx, modelOne);
    if (fuzz.itersFor(30) > 1000) std.debug.print("http_model: {d} of {d} replies were 200; {d} had tool calls, {d} reasoning\n", .{ ctx.ok, ctx.n, ctx.calls, ctx.think });
}

const ModelCtx = struct { cfg: http.ServerConfig, ok: usize = 0, n: usize = 0, calls: usize = 0, think: usize = 0 };

/// One body to each chat route, as sent and streamed, framed by EOF.
fn modelOne(c: *ModelCtx, a: std.mem.Allocator, body: []const u8) !void {
    const streamed = if (body.len > 0 and body[0] == '{') try std.mem.concat(a, u8, &.{ "{\"stream\":true,", body[1..] }) else try a.dupe(u8, body);
    defer a.free(streamed);
    for (0..6) |i| {
        const route = ([_][]const u8{ "/v1/chat/completions", "/v1/messages", "/v1/responses" })[i % 3];
        const req = try std.mem.concat(a, u8, &.{ "POST ", route, " HTTP/1.1\r\nHost: localhost\r\nx-api-key: k\r\n\r\n", if (i < 3) body else streamed });
        defer a.free(req);
        const reply = try exchange(a, c.cfg, req);
        defer std.testing.allocator.free(reply);
        if (!std.mem.startsWith(u8, reply, "HTTP/1.1 ")) return error.Invariant;
        c.n += 1;
        c.ok += @intFromBool(std.mem.startsWith(u8, reply, "HTTP/1.1 200"));
        // the live streams and replies build JSON by hand: each must parse
        const split = std.mem.indexOf(u8, reply, "\r\n\r\n") orelse return error.Invariant;
        const head = reply[0..split];
        c.calls += @intFromBool(std.mem.indexOf(u8, reply, "\"arguments\"") != null or std.mem.indexOf(u8, reply, "tool_use") != null);
        c.think += @intFromBool(std.mem.indexOf(u8, reply, "reasoning") != null or std.mem.indexOf(u8, reply, "thinking_delta") != null);
        const rest = reply[split + 4 ..];
        if (std.mem.indexOf(u8, head, "text/event-stream") != null) {
            try expectSse(a, rest);
        } else if (std.mem.indexOf(u8, head, "application/json") != null) try fuzz.expectJson(a, rest);
    }
}

/// A 320-token vocabulary (the tiny model's) whose random output is full of thinking,
/// tool calls, quotes, backslashes and control bytes.
fn outputTokenizer(gpa: std.mem.Allocator) ![]u8 {
    // ids 8..59 are specials, tool-call tags on most, so whole calls turn up in 16 tokens
    const specials = [_][]const u8{ "<think>", "</think>", "<tool_call>", "</tool_call>" };
    // JSON-escaped vocabulary strings
    const pieces = [_][]const u8{ "<function=f>\\n", "<parameter=x>\\n", "</parameter>\\n", "</function>\\n", "\\\"", "\\\\", "\\n", "\\u0001", "{\\\"name\\\":", "\\u00e6", "\\u0120" };
    var b: std.ArrayList(u8) = .empty;
    errdefer b.deinit(gpa);
    try b.appendSlice(gpa, "{\"added_tokens\":[{\"id\":7,\"content\":\"<|im_end|>\",\"special\":true}");
    for (8..60) |id| try b.print(gpa, ",{{\"id\":{d},\"content\":\"{s}\",\"special\":true}}", .{ id, specials[if (id < 10) id - 8 else 2 + id % 2] });
    try b.appendSlice(gpa, "],\"model\":{\"vocab\":{");
    var first = true;
    for (0..320) |id| {
        if (id >= 7 and id < 60) continue;
        if (!first) try b.append(gpa, ',');
        first = false;
        const p = pieces[id % pieces.len]; // keys made unique by the id
        if (id < pieces.len) try b.print(gpa, "\"{s}\":{d}", .{ p, id }) else try b.print(gpa, "\"{s}t{d}\":{d}", .{ p, id, id });
    }
    try b.appendSlice(gpa, "},\"merges\":[]}}");
    return b.toOwnedSlice(gpa);
}

fn formatOne(_: void, a: std.mem.Allocator, raw: []const u8) !void {
    const in = try ctl.markAlloc(a, raw); // its tags as control tokens, as a marked decode has them
    defer a.free(in);
    for ([_]*const fn (std.mem.Allocator, []const u8) anyerror![]u8{ http.formatOpenAiResponse, http.formatAnthropicResponse }) |f| {
        const s = try f(a, in);
        defer a.free(s);
        try fuzz.expectJson(a, s);
    }
    for ([_]*const fn (std.mem.Allocator, []const u8) anyerror![]u8{ http.formatOpenAiSse, http.formatAnthropicSse }) |f| {
        const s = try f(a, in);
        defer a.free(s);
        try expectSse(a, s);
    }
    const r = try responses.format(a, in, true, null, &.{}, .{});
    defer a.free(r);
    try fuzz.expectJson(a, r);
    if (http.parseToolCallAlloc(a, raw)) |p| {
        defer p.deinit(a);
        try fuzz.expectJson(a, p.arguments);
    } else |_| {}
}

/// Every `data:` line is JSON or [DONE].
fn expectSse(a: std.mem.Allocator, s: []const u8) !void {
    var lines = std.mem.splitScalar(u8, s, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const d = line["data: ".len..];
        if (!std.mem.eql(u8, d, "[DONE]")) try fuzz.expectJson(a, d);
    }
}

test "an OpenAI SSE tool-call chunk is valid JSON (it closed the choice twice)" {
    const a = std.testing.allocator;
    const s = try http.formatOpenAiSse(a, ctl.marked("<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"));
    defer a.free(s);
    try std.testing.expect(std.mem.indexOf(u8, s, "\"tool_calls\":[{") != null);
    try expectSse(a, s);
}

test "a tool argument cut inside a character stays JSON, so Anthropic keeps it" {
    const a = std.testing.allocator;
    const p = try http.parseToolCallAlloc(a, "<function=f>\n<parameter=x\xe6>\nab\xe6\x97\n</parameter>\n</function>");
    defer p.deinit(a);
    try std.testing.expectEqualStrings("{\"x\xef\xbf\xbd\": \"ab\xef\xbf\xbd\"}", p.arguments);
    const s = try http.formatAnthropicResponse(a, ctl.marked("<tool_call>\n<function=f>\n<parameter=x>\n\xff\n</parameter>\n</function>\n</tool_call>"));
    defer a.free(s);
    try std.testing.expect(std.mem.indexOf(u8, s, "\"input\":{\"x\": \"\xef\xbf\xbd\"}") != null);
}

test "fuzz: model output to OpenAI, Anthropic and Responses JSON and SSE" {
    const seeds = [_][]const u8{
        "<think>Check main.zig</think>Opening caf\xc3\xa9.<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.zig\n</parameter>\n</function>\n</tool_call><|im_end|>",
        "<think>Plan</think>x<tool_call>{\"name\":\"ls\",\"arguments\":{}}</tool_call><|im_end|>",
        "plain \xf0\x9f\x99\x82 text cut in a char \xe6\x97",
        "<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call><tool_call><function=b></function></tool_call>",
    };
    try fuzz.run("format", &seeds, .{}, {}, formatOne);
}
