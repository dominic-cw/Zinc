//! zn serve behind a LiteLLM proxy (issue #71), over real loopback TCP: the proxy's request
//! verbatim, a proxy that gives up mid-reply (it closes; a FIN, never a hangup), and the
//! accept loop when no thread can be started.
const std = @import("std");
const builtin = @import("builtin");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const http = @import("http.zig");
const engine = @import("../engine/model.zig");
const fixture = @import("../tok/grammar_fixture.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;

/// What LiteLLM 1.113.2 (openai/ provider, OpenAI SDK 3.66.0) sent upstream for a plain
/// chat request, captured with a socket listener. The key is the test config's dummy.
const head = "POST /v1/chat/completions HTTP/1.1\r\nhost: 127.0.0.1:18731\r\nconnection: keep-alive\r\n" ++
    "accept-encoding: gzip, deflate\r\nauthorization: Bearer sk-local-dummy\r\naccept: application/json\r\n" ++
    "content-type: application/json\r\nuser-agent: AsyncOpenAI/Python 3.66.0\r\nx-stainless-lang: python\r\n" ++
    "x-stainless-package-version: 3.66.0\r\nx-stainless-os: Linux\r\nx-stainless-arch: x64\r\n" ++
    "x-stainless-runtime: CPython\r\nx-stainless-runtime-version: 3.13.15\r\nx-stainless-async: async:asyncio\r\n" ++
    "x-stainless-raw-response: true\r\nx-stainless-retry-count: 0\r\nx-stainless-read-timeout: 6000.0\r\n";
const captured = head ++ "content-length: 86\r\n\r\n" ++
    "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi in one word.\"}]}";
/// The same request with fields LiteLLM passes through that keep the tiny model going to the
/// server's default limit (no max_tokens, as LiteLLM sends it): a string it never finishes.
const long_body = "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi in one word.\"}]," ++
    "\"chat_template_kwargs\":{\"enable_thinking\":false},\"response_format\":{\"type\":\"json_schema\",\"json_schema\":" ++
    "{\"name\":\"x\",\"schema\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":1000000}},\"required\":[\"a\"]}}}}";
const long = head ++ std.fmt.comptimePrint("content-length: {d}\r\n\r\n", .{long_body.len}) ++ long_body;

fn nowMs() i64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1000 + @divTrunc(@as(i64, ts.nsec), 1_000_000);
}

/// A connected loopback TCP pair: .{ server side, client side }.
fn tcpPair() ![2]libc.fd_t {
    const l = libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
    if (l < 0) return error.SocketFailed;
    defer _ = libc.close(l);
    var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    if (libc.bind(l, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) != 0) return error.BindFailed;
    if (libc.listen(l, 1) != 0) return error.ListenFailed;
    var len: libc.socklen_t = @sizeOf(libc.sockaddr.in);
    _ = libc.getsockname(l, @ptrCast(&addr), &len);
    const c = libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
    if (c < 0) return error.SocketFailed;
    errdefer _ = libc.close(c);
    if (libc.connect(c, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) != 0) return error.ConnectFailed;
    const s = libc.accept(l, null, null);
    if (s < 0) return error.AcceptFailed;
    return .{ s, c };
}

fn readAll(fd: libc.fd_t, out: *std.ArrayList(u8)) void {
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = libc.read(fd, &buf, buf.len);
        if (n <= 0) return;
        out.appendSlice(testing.allocator, buf[0..@intCast(n)]) catch return;
    }
}

/// The client: sends `req`, then reads the reply to the end, or (`leave`) closes once the
/// server has read it and is queued or generating, as a proxy does at its timeout.
const Client = struct {
    fd: libc.fd_t,
    req: []const u8,
    leave: bool = false,
    half_close: bool = false,
    reply: std.ArrayList(u8) = .empty,

    arrivals: u64 = 0, // model_arrivals before the request was sent

    /// The request (and a half-close) go out before connection() starts: it never sees
    /// the request without the half-close that follows it.
    fn send(c: *Client) !void {
        c.arrivals = http.model_arrivals.load(.acquire);
        try http.writeAll(c.fd, c.req);
        if (c.half_close) _ = libc.shutdown(c.fd, libc.SHUT.WR);
    }

    fn run(c: *Client) void {
        if (!c.leave) return readAll(c.fd, &c.reply);
        // queued or generating once it asks for the model: its request was read in full
        while (http.model_arrivals.load(.acquire) == c.arrivals) std.Thread.yield() catch {};
        std.Io.sleep(testing.io, .fromMilliseconds(100), .awake) catch {};
        _ = libc.close(c.fd);
        c.fd = -1;
    }
};

/// The tiny model as `zn serve` runs it (slots and the scheduler) or as one session.
const Rig = struct {
    tok: @import("../tok/bpe.zig").Tokenizer,
    ckpt: engine.Checkpoint,
    model: engine.Model,
    session: engine.Session,
    slots: Slots,
    sched: *Scheduler,

    fn init(r: *Rig) !void {
        const a = testing.allocator;
        r.tok = try fixture.tokenizer(a);
        r.ckpt = engine.Checkpoint.init(a);
        try r.ckpt.addSafetensors(engine.testdata.model);
        r.model = try engine.Model.init(a, &r.ckpt, engine.testdata.config);
        r.session = try engine.Session.init(a, &r.model, null);
        r.slots = try Slots.init(a, &r.model, .{ .max_context = 8192 }, 2, std.math.maxInt(usize));
        r.sched = try Scheduler.create(a, testing.io, &r.slots, .{ .chunk = 64 });
        try r.sched.start();
    }

    fn deinit(r: *Rig) void {
        r.sched.destroy();
        r.slots.deinit();
        r.session.deinit();
        r.model.deinit();
        r.ckpt.deinit();
        r.tok.deinit();
    }

    fn cfg(r: *Rig, batched: bool, max_tokens: usize) http.ServerConfig {
        const base: http.ServerConfig = .{ .io = testing.io, .tokenizer = &r.tok, .max_tokens = max_tokens, .default_sample = .{ .temperature = 0, .given = 1 } };
        var c = base;
        if (batched) {
            c.slots = &r.slots;
            c.scheduler = r.sched;
        } else c.loaded_model = &r.session;
        return c;
    }

    /// Tokens generated so far, on every session.
    fn produced(r: *Rig) u64 {
        var n = r.session.tokens_generated;
        for (r.slots.sessions) |s| if (s) |x| {
            n += x.tokens_generated;
        };
        return n;
    }
};

/// `req` over TCP to connection(); the client per `c` (fd and req filled in here).
fn exchange(cfg: http.ServerConfig, req: []const u8, c: *Client) !void {
    const fds = try tcpPair();
    c.fd = fds[1];
    c.req = req;
    try c.send();
    const t = try std.Thread.spawn(.{}, Client.run, .{c});
    http.testConnection(testing.allocator, cfg, fds[0]); // closes fds[0]
    t.join();
    if (c.fd >= 0) _ = libc.close(c.fd);
}

test "LiteLLM's request, captured verbatim, gets a chat completion over TCP" {
    var previous: libc.Sigaction = undefined;
    try http.ignoreSigpipe(&previous);
    defer _ = libc.sigaction(.PIPE, &previous, null);
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    for ([_]bool{ false, true }) |batched| {
        var c: Client = .{ .fd = -1, .req = "" };
        defer c.reply.deinit(testing.allocator);
        try exchange(r.cfg(batched, 64), captured, &c);
        try testing.expectStringStartsWith(c.reply.items, "HTTP/1.1 200 OK\r\n");
        try testing.expect(std.mem.indexOf(u8, c.reply.items, "\"object\":\"chat.completion\"") != null);
        try testing.expect(std.mem.indexOf(u8, c.reply.items, "\"finish_reason\":") != null);
    }
}

test "a proxy that closes mid-reply (no max_tokens) stops the generation and frees the model" {
    var previous: libc.Sigaction = undefined;
    try http.ignoreSigpipe(&previous);
    defer _ = libc.sigaction(.PIPE, &previous, null);
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    const limit = 3000; // the server's default stands in for 131072
    for ([_]bool{ false, true }) |batched| {
        const cfg = r.cfg(batched, limit);
        const before = r.produced();
        var c: Client = .{ .fd = -1, .req = "", .leave = true };
        defer c.reply.deinit(testing.allocator);
        try exchange(cfg, long, &c);
        const n = r.produced() - before;
        std.debug.print("batched={} tokens generated for a client that left: {d} of {d}\n", .{ batched, n, limit });
        try testing.expect(n < limit / 2);
        // the model is free: the next client is answered
        var next: Client = .{ .fd = -1, .req = "" };
        defer next.reply.deinit(testing.allocator);
        try exchange(r.cfg(batched, 8), captured, &next);
        try testing.expectStringStartsWith(next.reply.items, "HTTP/1.1 200 OK\r\n");
    }
}

test "a client that half-closes after its request still gets the whole reply over TCP" {
    var previous: libc.Sigaction = undefined;
    try http.ignoreSigpipe(&previous);
    defer _ = libc.sigaction(.PIPE, &previous, null);
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    for ([_]bool{ false, true }) |batched| {
        var c: Client = .{ .fd = -1, .req = "", .half_close = true };
        defer c.reply.deinit(testing.allocator);
        try exchange(r.cfg(batched, 40), long, &c);
        try testing.expectStringStartsWith(c.reply.items, "HTTP/1.1 200 OK\r\n");
        try testing.expect(std.mem.indexOf(u8, c.reply.items, "\"completion_tokens\":40") != null);
    }
}

test "a client that closes while queued for the model leaves the queue (TCP)" {
    var previous: libc.Sigaction = undefined;
    try http.ignoreSigpipe(&previous);
    defer _ = libc.sigaction(.PIPE, &previous, null);
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    var cfg = r.cfg(false, 8);
    cfg.queue_timeout_ms = 20_000;
    var keep: [2]libc.fd_t = undefined; // the generation holding the model
    try testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &keep));
    defer for (keep) |f| {
        _ = libc.close(f);
    };
    try http.lockModel(cfg, keep[0]);
    defer http.unlockModel(cfg);
    const t0 = nowMs();
    var c: Client = .{ .fd = -1, .req = "", .leave = true };
    defer c.reply.deinit(testing.allocator);
    try exchange(cfg, captured, &c);
    const ms = nowMs() - t0;
    std.debug.print("queued client left; connection ended after {d} ms\n", .{ms});
    try testing.expect(ms < 5_000);
}

test "a connection that gets no thread is a 503 at once; /v1/models answers during a generation" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var previous: libc.Sigaction = undefined;
    try http.ignoreSigpipe(&previous);
    defer _ = libc.sigaction(.PIPE, &previous, null);
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    var cfg = r.cfg(false, 8);
    cfg.queue_timeout_ms = 3_000;
    var keep: [2]libc.fd_t = undefined; // a long generation holds the model
    try testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &keep));
    defer for (keep) |f| {
        _ = libc.close(f);
    };
    try http.lockModel(cfg, keep[0]);
    defer http.unlockModel(cfg);

    // thread creation fails (RLIMIT_NPROC 0: EAGAIN, as a full map count or memory gives)
    var old: libc.rlimit = undefined;
    if (libc.getrlimit(.NPROC, &old) != 0) return error.SkipZigTest;
    var none = old;
    none.cur = 0;
    if (libc.setrlimit(.NPROC, &none) != 0) return error.SkipZigTest;
    var restored = false;
    defer if (!restored) {
        _ = libc.setrlimit(.NPROC, &old);
    };
    if (std.Thread.spawn(.{}, struct {
        fn f() void {}
    }.f, .{})) |t| { // root is not held to the limit: nothing to test
        t.join();
        return error.SkipZigTest;
    } else |_| {}
    var chat: [2]libc.fd_t = undefined;
    try testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &chat));
    defer _ = libc.close(chat[1]);
    try http.writeAll(chat[1], captured);
    const t0 = nowMs();
    http.testDispatch(testing.allocator, cfg, chat[0]); // the accept loop's call
    const ms = nowMs() - t0;
    _ = libc.setrlimit(.NPROC, &old);
    restored = true;
    var reply: std.ArrayList(u8) = .empty;
    defer reply.deinit(testing.allocator);
    readAll(chat[1], &reply);
    std.debug.print("no thread: dispatch returned after {d} ms: {s}\n", .{ ms, reply.items[0..@min(reply.items.len, 12)] });
    try testing.expect(ms < 1_000);
    try testing.expectStringStartsWith(reply.items, "HTTP/1.1 503");

    // threads again: the model list answers while the model is still held
    var models: [2]libc.fd_t = undefined;
    try testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &models));
    defer _ = libc.close(models[1]);
    try http.writeAll(models[1], "GET /v1/models HTTP/1.1\r\nhost: 127.0.0.1:18731\r\nuser-agent: litellm/1.113.2\r\n\r\n");
    http.testDispatch(testing.allocator, cfg, models[0]);
    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(testing.allocator);
    readAll(models[1], &list);
    try testing.expectStringStartsWith(list.items, "HTTP/1.1 200 OK\r\n");
    try testing.expect(std.mem.indexOf(u8, list.items, "\"id\":\"" ++ http.model_id ++ "\"") != null);
}
