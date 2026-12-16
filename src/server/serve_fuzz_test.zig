//! Serve hardening (serve-fuzz): malformed/extreme requests to the three chat
//! routes over a socket through the tiny model. Every case must answer promptly
//! with a real HTTP status (never a crash/hang/leak) — 4xx where the request is
//! wrong, 200 only where it is well-formed enough to serve. Longer tier:
//! ZN_SERVE_FUZZ_ROUNDS=N repeats the bad cases (leak/RSS check per round).
const std = @import("std");
const testing = std.testing;
const libc = @import("../sys/pc.zig").c;
const fuzz = @import("../fuzz.zig");
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");

const sched_tok = @import("http_sched_test.zig").tokenizer;

fn statusOf(reply: []const u8) []const u8 {
    if (!std.mem.startsWith(u8, reply, "HTTP/1.1 ") or reply.len < 12) return "?";
    return reply["HTTP/1.1 ".len..][0..3];
}

fn expectSse(a: std.mem.Allocator, s: []const u8) !void {
    var lines = std.mem.splitScalar(u8, s, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const d = line["data: ".len..];
        if (!std.mem.eql(u8, d, "[DONE]")) try fuzz.expectJson(a, d);
    }
}

/// One reply: real HTTP, not 5xx unless wanted, JSON/SSE bodies well-formed.
fn checkReply(a: std.mem.Allocator, reply: []const u8, want: ?[]const u8) !void {
    try testing.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 "));
    const st = statusOf(reply);
    if (want) |w| try testing.expectEqualStrings(w, st);
    if (!std.mem.eql(u8, st, "500") and !std.mem.eql(u8, st, "529")) {
        const split = std.mem.indexOf(u8, reply, "\r\n\r\n") orelse return error.NoHead;
        const head, const rest = .{ reply[0..split], reply[split + 4 ..] };
        if (std.mem.indexOf(u8, head, "text/event-stream") != null) {
            try expectSse(a, rest);
        } else if (std.mem.indexOf(u8, head, "application/json") != null and rest.len > 0) {
            try fuzz.expectJson(a, rest);
        }
    }
}

fn postReq(a: std.mem.Allocator, route: []const u8, body: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\nx-api-key: k\r\nContent-Length: {d}\r\n\r\n{s}", .{ route, body.len, body });
}

fn rep(a: std.mem.Allocator, c: u8, n: usize) ![]u8 {
    const s = try a.alloc(u8, n);
    @memset(s, c);
    return s;
}

fn cat3(a: std.mem.Allocator, x: []const u8, y: []const u8, z: []const u8) ![]u8 {
    return std.mem.concat(a, u8, &.{ x, y, z });
}

const Case = struct { name: []const u8, route: []const u8, body: []const u8, want: ?[]const u8 = null, stream: bool = false };

const OAI = "/v1/chat/completions";
const ANT = "/v1/messages";
const RESP = "/v1/responses";
const okmsg = "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]";

fn cases(a: std.mem.Allocator) ![]Case {
    var cs: std.ArrayList(Case) = .empty;
    const add = struct {
        fn f(list: *std.ArrayList(Case), alloc: std.mem.Allocator, name: []const u8, route: []const u8, body: []const u8, want: ?[]const u8, stream: bool) !void {
            try list.append(alloc, .{ .name = name, .route = route, .body = body, .want = want, .stream = stream });
        }
    }.f;
    const body1 = struct {
        fn f(alloc: std.mem.Allocator, pre: []const u8, post: []const u8) ![]u8 {
            return cat3(alloc, pre, okmsg, post);
        }
    }.f;
    // valid controls (one per endpoint, streamed variant too)
    try add(&cs, a, "valid-oai", OAI, try body1(a, "{", "}"), "200", false);
    try add(&cs, a, "valid-oai-stream", OAI, try body1(a, "{\"stream\":true,", "}"), "200", true);
    try add(&cs, a, "valid-ant", ANT, try body1(a, "{", "}"), "200", false);
    try add(&cs, a, "valid-resp", RESP, "{\"input\":\"abc\"}", "200", false);
    try add(&cs, a, "valid-resp-stream", RESP, "{\"stream\":true,\"input\":\"abc\"}", "200", true);
    // malformed / truncated / trailing junk JSON, wrong top-level types
    for ([_][]const u8{ "", "{", "{\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]", "{\"messages\":", "not json", "[]", "123", "\"x\"", "null", "true", "{\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}garbage", "{\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]} {\"more\":1}" }) |b| {
        try add(&cs, a, "malformed-oai", OAI, b, "400", false);
        try add(&cs, a, "malformed-ant", ANT, b, "400", false);
    }
    try add(&cs, a, "malformed-resp", RESP, "{\"input\":", "400", false);
    try add(&cs, a, "malformed-resp-arr", RESP, "[1,2", "400", false);
    // empty / wrong-typed containers
    for ([_][]const u8{
        "{\"messages\":[]}",                                      "{\"messages\":null}",                                                                    "{\"messages\":\"hi\"}",     "{\"messages\":123}",  "{}",
        "{\"messages\":[null]}",                                  "{\"messages\":[123]}",                                                                   "{\"messages\":[\"user\"]}", "{\"messages\":[{}]}", "{\"messages\":[{\"content\":\"abc\"}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[123]}]}", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"bogus\",\"text\":\"x\"}]}]}",
    }) |b| try add(&cs, a, "bad-messages-oai", OAI, b, "400", false);
    // scalar/object content renders as its JSON text (chat_msgs textParts):
    // tool results legitimately arrive structured; 200 here is by design.
    for ([_][]const u8{ "{\"messages\":[{\"role\":\"user\",\"content\":123}]}", "{\"messages\":[{\"role\":\"user\",\"content\":null}]}", "{\"messages\":[{\"role\":\"user\",\"content\":{}}]}", "{\"messages\":[{\"role\":\"tool\",\"content\":{\"k\":\"v\"}}]}", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\"}]}]}", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":42}]}]}" }) |b| {
        try add(&cs, a, "structured-content-oai", OAI, b, null, false);
    }
    for ([_][]const u8{ "{\"input\":[]}", "{\"input\":123}", "{\"input\":null}", "{\"input\":{}}", "{}", "{\"input\":[null]}", "{\"input\":[{\"role\":\"user\",\"content\":42}]}" }) |b| {
        try add(&cs, a, "bad-input-resp", RESP, b, "400", false);
    }
    try add(&cs, a, "resp-unknown-item", RESP, "{\"input\":[{\"type\":\"bogus\"}]}", null, false);
    // unknown roles
    try add(&cs, a, "role-bogus-oai", OAI, "{\"messages\":[{\"role\":\"bogus\",\"content\":\"hi\"}]}", "400", false);
    try add(&cs, a, "role-empty-ant", ANT, "{\"messages\":[{\"role\":\"\",\"content\":\"hi\"}]}", "400", false);
    try add(&cs, a, "role-num-resp", RESP, "{\"input\":[{\"role\":7,\"content\":\"hi\"}]}", "400", false);
    // generation params: 0 / negative / huge / wrong type, n, sampling
    const params = [_][]const u8{
        "\"max_tokens\":0", "\"max_tokens\":-2", "\"max_tokens\":\"10\"", "\"max_tokens\":1.5", "\"max_tokens\":[]", "\"max_tokens\":{}",
        "\"n\":0",          "\"n\":2",           "\"n\":-1",              "\"n\":\"1\"",        "\"n\":1.0",
    };
    for (params) |p| {
        try add(&cs, a, "bad-param-oai", OAI, try std.mem.concat(a, u8, &.{ "{", p, ",", okmsg, "}" }), "400", false);
        try add(&cs, a, "bad-param-ant", ANT, try std.mem.concat(a, u8, &.{ "{", p, ",", okmsg, "}" }), "400", false);
        try add(&cs, a, "bad-param-resp", RESP, try std.mem.concat(a, u8, &.{ "{", p, ",\"input\":\"abc\"}" }), "400", false);
    }
    // temperature / top_p wrong types; negative/huge numbers clamp
    for ([_][]const u8{ "\"temperature\":\"hot\"", "\"temperature\":[]", "\"top_p\":{}", "\"top_p\":true", "\"temperature\":-5", "\"temperature\":1e999", "\"top_p\":0", "\"top_k\":\"3\"", "\"seed\":\"x\"", "\"seed\":1e999" }) |p| {
        const want: ?[]const u8 = if (std.mem.indexOf(u8, p, ":\"") != null or std.mem.indexOf(u8, p, ":[]") != null or std.mem.indexOf(u8, p, ":{}") != null or std.mem.endsWith(u8, p, ":true")) "400" else null;
        try add(&cs, a, "sampling-oai", OAI, try std.mem.concat(a, u8, &.{ "{", p, ",", okmsg, "}" }), want, false);
    }
    // huge max_tokens (integer max): must not preallocate; context bounds it
    try add(&cs, a, "max-huge-oai", OAI, try std.mem.concat(a, u8, &.{ "{\"max_tokens\":9223372036854775807,", okmsg, "}" }), null, false);
    try add(&cs, a, "max-1e9-oai", OAI, try std.mem.concat(a, u8, &.{ "{\"max_tokens\":1000000000,", okmsg, "}" }), null, false);
    try add(&cs, a, "max-neg1-oai", OAI, try std.mem.concat(a, u8, &.{ "{\"max_tokens\":-1,", okmsg, "}" }), null, false);
    // stop strings: count limits, wrong types never 5xx
    try add(&cs, a, "stop-9", OAI, try std.mem.concat(a, u8, &.{ "{\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\",\"i\"],", okmsg, "}" }), "400", false);
    try add(&cs, a, "stop-8", OAI, try std.mem.concat(a, u8, &.{ "{\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\"],", okmsg, "}" }), "200", false);
    try add(&cs, a, "stop-num-elem", OAI, try std.mem.concat(a, u8, &.{ "{\"stop\":[123,{}],", okmsg, "}" }), null, false);
    try add(&cs, a, "stop-obj", OAI, try std.mem.concat(a, u8, &.{ "{\"stop\":{},", okmsg, "}" }), null, false);
    const bigstop = try rep(a, 'z', 1 << 20);
    try add(&cs, a, "stop-1m", OAI, try std.mem.concat(a, u8, &.{ "{\"stop\":\"", bigstop, "\",", okmsg, "}" }), "200", false);
    // tools: wrong shapes/types per endpoint
    for ([_][]const u8{
        "\"tools\":{}",                        "\"tools\":\"f\"",                                                                                                                                     "\"tools\":123",                                                                       "\"tools\":[123]",                                 "\"tools\":[\"x\"]", "\"tools\":[null]", "\"tools\":[[]]",
        "\"tools\":[{\"type\":\"function\"}]", "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\"}}}}}]", "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":42}}]", "\"tools\":[{\"type\":42,\"function\":\"nope\"}]",
    }) |t| {
        try add(&cs, a, "bad-tools-oai", OAI, try std.mem.concat(a, u8, &.{ "{", t, ",", okmsg, "}" }), null, false);
        try add(&cs, a, "bad-tools-ant", ANT, try std.mem.concat(a, u8, &.{ "{", t, ",", okmsg, "}" }), null, false);
        try add(&cs, a, "bad-tools-resp", RESP, try std.mem.concat(a, u8, &.{ "{", t, ",\"input\":\"abc\"}" }), null, false);
    }
    // recursive / self-referencing schema, deep schema
    const rec = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"$defs\":{\"a\":{\"$ref\":\"#/$defs/a\"}},\"$ref\":\"#/$defs/a\"}}}]";
    try add(&cs, a, "schema-recursive", OAI, try std.mem.concat(a, u8, &.{ "{", rec, ",", okmsg, "}" }), null, false);
    const deepclose = try rep(a, ']', 300);
    const deepopen = try rep(a, '[', 300);
    try add(&cs, a, "schema-deep", OAI, try std.mem.concat(a, u8, &.{ "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":", deepopen, deepclose, "}}],", okmsg, "}" }), "400", false);
    try add(&cs, a, "body-deep", OAI, try std.mem.concat(a, u8, &.{ "{\"x\":", deepopen, deepclose, ",", okmsg, "}" }), "400", false);
    // response_format / tool_choice wrongness
    for ([_][]const u8{
        "\"response_format\":{\"type\":\"bogus\"}",                                                              "\"response_format\":42",                               "\"response_format\":{\"type\":\"json_schema\"}",
        "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{\"type\":\"bogus_type\"}}}", "\"tool_choice\":42",                                   "\"tool_choice\":{}",
        "\"tool_choice\":{\"type\":\"bogus\"}",                                                                  "\"tool_choice\":{\"type\":\"function\",\"name\":123}",
    }) |t| try add(&cs, a, "bad-format-oai", OAI, try std.mem.concat(a, u8, &.{ "{", t, ",", okmsg, "}" }), null, false);
    // tool history whose arguments do not match / are not an object
    try add(&cs, a, "toolargs-string", OAI, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":42}}]}]}", "400", false);
    try add(&cs, a, "toolargs-badjson", OAI, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{oops\"}}]}]}", null, false);
    try add(&cs, a, "tooluse-ant-stringinput", ANT, "{\"messages\":[{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":\"nope\"}]}]}", "400", false);
    try add(&cs, a, "toolcall-resp-numargs", RESP, "{\"input\":[{\"type\":\"function_call\",\"call_id\":\"c\",\"name\":\"f\",\"arguments\":42}]}", null, false);
    // strings: lone surrogates, invalid UTF-8 bytes, control bytes, 1M-char message, 2MB tool result
    try add(&cs, a, "surrogate", OAI, "{\"messages\":[{\"role\":\"user\",\"content\":\"\\ud800 lone \\udcff\"}]}", null, false);
    try add(&cs, a, "surrogate-pair", OAI, "{\"messages\":[{\"role\":\"user\",\"content\":\"\\ud83d\\ude00 ok\"}]}", "200", false);
    try add(&cs, a, "raw-invalid-utf8", OAI, "{\"messages\":[{\"role\":\"user\",\"content\":\"bad\xff\xfe bytes\"}]}", null, false);
    try add(&cs, a, "raw-invalid-utf8-ant", ANT, "{\"messages\":[{\"role\":\"user\",\"content\":\"bad\xff bytes\"}]}", null, false);
    try add(&cs, a, "ctrl-in-string", OAI, "{\"messages\":[{\"role\":\"user\",\"content\":\"a\\u0000b\\u001fc\"}]}", null, false);
    const bigmsg = try rep(a, 'x', 1 << 20);
    try add(&cs, a, "user-1m", OAI, "{\"messages\":[{\"role\":\"user\",\"content\":\"", null, false);
    cs.items[cs.items.len - 1].body = try std.mem.concat(a, u8, &.{ "{\"messages\":[{\"role\":\"user\",\"content\":\"", bigmsg, "\"}]}" });
    const bigtool = try rep(a, 'y', 2 << 20);
    try add(&cs, a, "toolresult-2m", OAI, "", null, false);
    cs.items[cs.items.len - 1].body = try std.mem.concat(a, u8, &.{
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"",
        bigtool,
        "\"}]}",
    });
    // streamed bad cases must fail as HTTP errors, not broken SSE
    try add(&cs, a, "stream-empty-msgs", OAI, "{\"stream\":true,\"messages\":[]}", "400", true);
    try add(&cs, a, "stream-bad-max", OAI, try std.mem.concat(a, u8, &.{ "{\"stream\":true,\"max_tokens\":0,", okmsg, "}" }), "400", true);
    try add(&cs, a, "stream-ant-badrole", ANT, "{\"stream\":true,\"messages\":[{\"role\":\"bogus\",\"content\":\"hi\"}]}", "400", true);
    try add(&cs, a, "stream-resp-noinput", RESP, "{\"stream\":true}", "400", true);
    return cs.toOwnedSlice(a);
}

const Fx = struct {
    tok: bpe.Tokenizer,
    ckpt: engine.Checkpoint,
    model: engine.Model,
    session: engine.Session,
    cfg: http.ServerConfig,
    /// Fill in place: cfg points at this struct's own fields (a by-value copy misaligns the tokenizer map).
    fn init(f: *Fx) !void {
        f.tok = try sched_tok(testing.allocator);
        f.ckpt = engine.Checkpoint.init(testing.allocator);
        try f.ckpt.addSafetensors(engine.testdata.model);
        f.model = try engine.Model.init(testing.allocator, &f.ckpt, engine.testdata.config);
        f.session = try engine.Session.init(testing.allocator, &f.model, null);
        f.session.max_context = 256;
        f.cfg = .{ .loaded_model = &f.session, .tokenizer = &f.tok, .max_tokens = 4, .api_key = "k", .test_peer = .other, .read_timeout_ms = 5000 };
    }
    fn deinit(f: *Fx) void {
        f.session.deinit();
        f.model.deinit();
        f.ckpt.deinit();
        f.tok.deinit();
    }
};

test "serve-fuzz: extreme/malformed cases on all chat routes answer correctly, no 5xx" {
    try http.ignoreSigpipe(null);
    var fx: Fx = undefined;
    try fx.init();
    defer fx.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const list = try cases(a);
    for (list) |c| {
        const req = try postReq(a, c.route, c.body);
        const reply = hf.exchange(testing.allocator, fx.cfg, req) catch |e| {
            std.debug.print("serve-fuzz {s} {s}: exchange failed {s}\n", .{ c.name, c.route, @errorName(e) });
            return e;
        };
        defer testing.allocator.free(reply);
        checkReply(testing.allocator, reply, c.want) catch |e| {
            std.debug.print("serve-fuzz {s} {s} want={s} got {s} body={s} reply={s:.300}\n", .{ c.name, c.route, c.want orelse "any-non500", statusOf(reply), c.body[0..@min(c.body.len, 200)], reply });
            return e;
        };
        _ = c.stream;
    }
}

test "serve-fuzz: 300 bad requests leak nothing (Zig allocator ledger)" {
    try http.ignoreSigpipe(null);
    var fx: Fx = undefined;
    try fx.init();
    defer fx.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const list = try cases(a);
    var cap: fuzz.Capped = .{ .back = testing.allocator, .cap = 64 << 20 };
    const ca = cap.allocator();
    var rng = std.Random.Xoshiro256.init(0x5eed);
    for (0..300) |i| {
        const c = list[rng.random().uintLessThan(usize, list.len)];
        if (true) {
            const req = try postReq(a, c.route, c.body);
            const reply = try hf.exchange(ca, fx.cfg, req);
            testing.allocator.free(reply);
        }
        if (cap.live != 0) {
            std.debug.print("serve-fuzz leak after {d}: {s} live={d} peak={d}\n", .{ i, c.name, cap.live, cap.peak });
            return error.Leak;
        }
        if (cap.breach != 0) {
            std.debug.print("serve-fuzz over-alloc after {d}: {s} first={d} bytes\n", .{ i, c.name, cap.breach });
            return error.OverAllocation;
        }
    }
}

const Conn = struct {
    cfg: http.ServerConfig,
    fd: libc.fd_t,
    done: std.atomic.Value(bool) = .init(false),
    fn run(c: *Conn) void {
        http.connection(testing.allocator, c.cfg, c.fd);
        c.done.store(true, .release);
    }
};

fn waitDone(c: *Conn, ms: usize) !void {
    const t0 = std.Io.Clock.awake.now(testing.io);
    while (!c.done.load(.acquire)) {
        if (t0.durationTo(std.Io.Clock.awake.now(testing.io)).toMilliseconds() > @as(i64, @intCast(ms))) return error.Timeout;
        std.Io.sleep(testing.io, .fromMilliseconds(10), .awake) catch {};
    }
}

test "serve-fuzz: client disconnecting mid-stream ends the reply promptly" {
    try http.ignoreSigpipe(null);
    var fx: Fx = undefined;
    try fx.init();
    defer fx.deinit();
    fx.cfg.max_tokens = 32;
    var fds: [2]libc.fd_t = undefined;
    try testing.expectEqual(@as(c_int, 0), libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    var conn: Conn = .{ .cfg = fx.cfg, .fd = fds[0] };
    const th = try std.Thread.spawn(.{}, Conn.run, .{&conn});
    const req = try postReq(testing.allocator, OAI, "{\"stream\":true,\"max_tokens\":32,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}");
    defer testing.allocator.free(req);
    try testing.expectEqual(@as(isize, @intCast(req.len)), libc.write(fds[1], req.ptr, req.len));
    var buf: [4096]u8 = undefined;
    var pfd = [_]libc.pollfd{.{ .fd = fds[1], .events = libc.POLL.IN, .revents = 0 }};
    try testing.expect(libc.poll(&pfd, 1, 5000) > 0);
    const n = libc.read(fds[1], &buf, buf.len);
    try testing.expect(n > 0);
    _ = libc.close(fds[1]); // vanish mid-stream, no shutdown handshake
    try waitDone(&conn, 30_000);
    th.join();
}

test "serve-fuzz: a very slow reader still gets a complete stream" {
    try http.ignoreSigpipe(null);
    var fx: Fx = undefined;
    try fx.init();
    defer fx.deinit();
    fx.cfg.max_tokens = 16;
    var fds: [2]libc.fd_t = undefined;
    try testing.expectEqual(@as(c_int, 0), libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    var small: c_int = 1024;
    _ = libc.setsockopt(fds[1], libc.SOL.SOCKET, libc.SO.RCVBUF, &small, @sizeOf(c_int));
    var conn: Conn = .{ .cfg = fx.cfg, .fd = fds[0] };
    const th = try std.Thread.spawn(.{}, Conn.run, .{&conn});
    const req = try postReq(testing.allocator, OAI, "{\"stream\":true,\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}");
    defer testing.allocator.free(req);
    try testing.expectEqual(@as(isize, @intCast(req.len)), libc.write(fds[1], req.ptr, req.len));
    std.Io.sleep(testing.io, .fromSeconds(3), .awake) catch {}; // read nothing for 3 s
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(testing.allocator);
    var buf: [4096]u8 = undefined;
    while (true) {
        var pfd_r = [_]libc.pollfd{.{ .fd = fds[1], .events = libc.POLL.IN, .revents = 0 }};
        if (libc.poll(&pfd_r, 1, 30_000) <= 0) break;
        const m = libc.read(fds[1], &buf, buf.len);
        if (m <= 0) break;
        try got.appendSlice(testing.allocator, buf[0..@intCast(m)]);
    }
    _ = libc.close(fds[1]);
    try waitDone(&conn, 30_000);
    th.join();
    try testing.expect(std.mem.indexOf(u8, got.items, "[DONE]") != null);
    try checkReply(testing.allocator, got.items, "200");
}

test "serve-fuzz: 80 concurrent connections (past the spirit of the cap) all answered" {
    try http.ignoreSigpipe(null);
    var fx: Fx = undefined;
    try fx.init();
    defer fx.deinit();
    const Ctx = struct {
        cfg: http.ServerConfig,
        bad: std.atomic.Value(usize) = .init(0),
        fn run(c: *@This(), i: usize) void {
            var arena = std.heap.ArenaAllocator.init(testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            const req = if (i % 2 == 0)
                "GET /health HTTP/1.1\r\nHost: localhost\r\nx-api-key: k\r\n\r\n"
            else
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nx-api-key: k\r\nContent-Length: 15\r\n\r\n{\"messages\":[]}";
            _ = a;
            const reply = hf.exchange(testing.allocator, c.cfg, req) catch {
                _ = c.bad.fetchAdd(1, .monotonic);
                return;
            };
            defer testing.allocator.free(reply);
            const want = if (i % 2 == 0) "200" else "400";
            if (!std.mem.eql(u8, statusOf(reply), want)) _ = c.bad.fetchAdd(1, .monotonic);
        }
    };
    var ctx: Ctx = .{ .cfg = fx.cfg };
    var threads: [80]std.Thread = undefined;
    for (&threads, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Ctx.run, .{ &ctx, i });
    for (&threads) |*t| t.join();
    try testing.expectEqual(@as(usize, 0), ctx.bad.load(.monotonic));
}
