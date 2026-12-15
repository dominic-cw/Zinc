//! Request framing limits and static-UI paths against hostile input.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const fuzz = @import("../fuzz.zig");
const http = @import("http.zig");
const static_ui = @import("static_ui.zig");
const hf = @import("http_fuzz.zig");
const tools = @import("../tools/tools.zig");
const files_test = @import("../tools/files_test.zig");
const fixture = @import("../tok/grammar_fixture.zig");

fn status(reply: []const u8) []const u8 {
    if (!std.mem.startsWith(u8, reply, "HTTP/1.1 ")) return reply[0..@min(reply.len, 12)];
    return reply["HTTP/1.1 ".len..][0..3];
}

fn expectStatus(cfg: http.ServerConfig, req: []const u8, want: []const u8) !void {
    const reply = try hf.exchange(std.testing.allocator, cfg, req);
    defer std.testing.allocator.free(reply);
    try std.testing.expectEqualStrings(want, status(reply));
}

const get = "GET /health HTTP/1.1\r\nHost: localhost\r\n";

test "Transfer-Encoding in any form is 411: bodies are framed by Content-Length only" {
    try http.ignoreSigpipe(null);
    for ([_][]const u8{
        "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        "Content-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        "transfer-encoding : identity\r\n\r\n",
        "Transfer-Encoding: gzip, chunked\r\nContent-Length: 0\r\n\r\n",
    }) |rest| {
        const req = try std.mem.concat(std.testing.allocator, u8, &.{ get, rest });
        defer std.testing.allocator.free(req);
        try expectStatus(.{}, req, "411");
    }
}

test "headers past 64 KiB are 431, ended or not; many small headers under it pass" {
    const gpa = std.testing.allocator;
    try http.ignoreSigpipe(null);
    var b: std.ArrayList(u8) = .empty;
    defer b.deinit(gpa);
    try b.appendSlice(gpa, get);
    for (0..4000) |_| try b.appendSlice(gpa, "X-A: b\r\n"); // 32 KiB in 4000 headers
    try b.appendSlice(gpa, "\r\n");
    try expectStatus(.{}, b.items, "200");
    b.shrinkRetainingCapacity(b.items.len - 2);
    for (0..5000) |_| try b.appendSlice(gpa, "X-A: b\r\n");
    try expectStatus(.{}, b.items, "431"); // never ended
    try b.appendSlice(gpa, "\r\n");
    try expectStatus(.{}, b.items, "431");
    // one long line, bare LFs (no CRLF blank line ever comes)
    const long = try gpa.alloc(u8, 70 * 1024);
    defer gpa.free(long);
    @memset(long, '\n');
    try expectStatus(.{}, long, "431");
}

test "a body that stops short of Content-Length gets 408 at the deadline" {
    try http.ignoreSigpipe(null);
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    const req = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1000\r\n\r\n{\"messages\":";
    try std.testing.expectEqual(@as(isize, req.len), libc.write(fds[1], req, req.len));
    const t0 = std.Io.Clock.awake.now(std.testing.io);
    http.connection(std.testing.allocator, .{ .read_timeout_ms = 300 }, fds[0]); // closes fds[0]
    const ms = t0.durationTo(std.Io.Clock.awake.now(std.testing.io)).toMilliseconds();
    var buf: [64]u8 = undefined;
    const n = libc.read(fds[1], &buf, buf.len);
    try std.testing.expect(n > 0);
    try std.testing.expectEqualStrings("408", status(buf[0..@intCast(n)]));
    try std.testing.expect(ms >= 250 and ms < 5000);
}

test "a refused peer gets its 401 after the headers: a 16 MB body is never waited for" {
    try http.ignoreSigpipe(null);
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    const req = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 16000000\r\n\r\n[0,";
    try std.testing.expectEqual(@as(isize, req.len), libc.write(fds[1], req, req.len));
    const t0 = std.Io.Clock.awake.now(std.testing.io);
    http.connection(std.testing.allocator, .{ .api_key = "k", .test_peer = .other, .read_timeout_ms = 4000 }, fds[0]);
    const ms = t0.durationTo(std.Io.Clock.awake.now(std.testing.io)).toMilliseconds();
    var buf: [64]u8 = undefined;
    const n = libc.read(fds[1], &buf, buf.len);
    try std.testing.expect(n > 0);
    try std.testing.expectEqualStrings("401", status(buf[0..@intCast(n)]));
    try std.testing.expect(ms < 2500); // not the 4 s read deadline
}

/// `[0,0,...,0]`, `n` values.
fn zeros(a: std.mem.Allocator, n: usize) ![]u8 {
    const b = try a.alloc(u8, 2 * n + 1);
    @memset(b, ',');
    b[0] = '[';
    for (0..n) |i| b[1 + 2 * i] = '0';
    b[b.len - 1] = ']';
    return b;
}

fn post(a: std.mem.Allocator, path: []const u8, extra: []const u8, body: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\n{s}Content-Length: {d}\r\n\r\n{s}", .{ path, extra, body.len, body });
}

test "a refused 1 MB JSON body costs no allocation past the headers (no read, no parse)" {
    const gpa = std.testing.allocator;
    try http.ignoreSigpipe(null);
    const body = try zeros(gpa, 500_000);
    defer gpa.free(body);
    // a remote peer without the key, and a web page's POST to loopback (a foreign Origin)
    const T = struct { cfg: http.ServerConfig, extra: []const u8, want: []const u8 };
    for ([_]T{
        .{ .cfg = .{ .api_key = "k", .test_peer = .other }, .extra = "", .want = "401" },
        .{ .cfg = .{}, .extra = "Origin: https://evil.com\r\n", .want = "403" },
    }) |c| {
        const req = try post(gpa, "/v1/chat/completions", c.extra, body);
        defer gpa.free(req);
        var cap: @import("../fuzz.zig").Capped = .{ .back = gpa, .cap = 64 << 20 };
        const reply = try hf.exchange(cap.allocator(), c.cfg, req);
        defer gpa.free(reply);
        try std.testing.expectEqualStrings(c.want, status(reply));
        try std.testing.expect(cap.peak < 64 << 10);
    }
}

test "a JSON body of more than 262144 values is 413 before it is parsed; uploads are bytes" {
    const gpa = std.testing.allocator;
    try http.ignoreSigpipe(null);
    const big = try zeros(gpa, 300_000);
    defer gpa.free(big);
    const ok = try zeros(gpa, 200_000);
    defer gpa.free(ok);
    for ([_][]const u8{ "/v1/chat/completions", "/v1/messages", "/zinc/settings", "/zinc/conversations" }) |p| {
        const req = try post(gpa, p, "", big);
        defer gpa.free(req);
        try expectStatus(.{}, req, "413");
    }
    const under = try post(gpa, "/v1/chat/completions", "", ok);
    defer gpa.free(under);
    const r = try hf.exchange(gpa, .{}, under);
    defer gpa.free(r);
    try std.testing.expect(!std.mem.eql(u8, status(r), "413"));
    const up = try post(gpa, "/zinc/files", "X-Filename: zeros.json\r\n", big);
    defer gpa.free(up);
    const u = try hf.exchange(gpa, .{}, up);
    defer gpa.free(u);
    try std.testing.expect(!std.mem.eql(u8, status(u), "413"));
}

test "a tailnet device without the key gets plain chat: Zinc's tools and harness mode need it" {
    const gpa = std.testing.allocator;
    try http.ignoreSigpipe(null);
    const T = struct { extra: []const u8, body: []const u8, key: bool, refused: bool };
    for ([_]T{
        .{ .extra = "X-Zinc-Tools: true\r\n", .body = "{\"messages\":[]}", .key = false, .refused = true },
        .{ .extra = "", .body = "{\"zinc_tools\":true,\"messages\":[]}", .key = false, .refused = true },
        .{ .extra = "X-Zinc-Mode: harness\r\n", .body = "{\"messages\":[]}", .key = false, .refused = true },
        .{ .extra = "", .body = "{\"messages\":[]}", .key = false, .refused = false },
        .{ .extra = "", .body = "{\"tools\":[{\"type\":\"web_search\"}],\"messages\":[]}", .key = false, .refused = false },
        .{ .extra = "X-Zinc-Tools: true\r\n", .body = "{\"messages\":[]}", .key = true, .refused = false },
    }) |c| {
        const extra = try std.mem.concat(gpa, u8, &.{ c.extra, if (c.key) "x-api-key: k\r\n" else "" });
        defer gpa.free(extra);
        const req = try post(gpa, "/v1/chat/completions", extra, c.body);
        defer gpa.free(req);
        const r = try hf.exchange(gpa, .{ .api_key = "k", .test_peer = .tailscale }, req);
        defer gpa.free(r);
        std.testing.expectEqual(c.refused, std.mem.eql(u8, status(r), "401")) catch |e| {
            std.debug.print("{s} {s}: {s}\n", .{ c.extra, c.body, r });
            return e;
        };
    }
}

test "B9: handlers see exactly Content-Length bytes: an upload and /tokenize trailing junk" {
    try http.ignoreSigpipe(null);
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try files_test.tmpStore(a, &tmp);
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a }, .env = .{ .io = std.testing.io, .store = &store } };
    defer rt.reg.deinit();
    var tok = try fixture.tokenizer(a);
    defer tok.deinit();
    const cfg: http.ServerConfig = .{ .io = std.testing.io, .tokenizer = &tok, .tools = &rt };
    // one write: Content-Length 2 with body "hi" followed by a pipelined request as junk
    const up = "POST /zinc/files HTTP/1.1\r\nHost: localhost\r\nX-Filename: a.txt\r\nContent-Length: 2\r\n\r\nhiGET /health HTTP/1.1\r\n\r\n";
    const r = try hf.exchange(gpa, cfg, up);
    defer gpa.free(r);
    try std.testing.expectEqualStrings("200", status(r));
    const split = std.mem.indexOf(u8, r, "\r\n\r\n") orelse return error.NoSplit;
    const info = try std.json.parseFromSliceLeaky(tools.files.Info, a, r[split + 4 ..], .{});
    try std.testing.expectEqualStrings("hi", try store.read(a, info.id));
    // trailing junk past the declared length must not reach the JSON parser
    try expectStatus(cfg, "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Length: 15\r\n\r\n{\"content\":\"x\"}junk", "200");
}

test "B10: Expect: 100-continue is answered before the body" {
    try http.ignoreSigpipe(null);
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    var tok = try fixture.tokenizer(std.testing.allocator);
    defer tok.deinit();
    const cfg: http.ServerConfig = .{ .io = std.testing.io, .tokenizer = &tok, .read_timeout_ms = 5000 };
    const th = try std.Thread.spawn(.{}, http.connection, .{ std.testing.allocator, cfg, fds[0] });
    defer th.join();
    const hdrs = "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\n";
    try std.testing.expectEqual(@as(isize, hdrs.len), libc.write(fds[1], hdrs, hdrs.len));
    var buf: [4096]u8 = undefined;
    var pfd = [_]libc.pollfd{.{ .fd = fds[1], .events = libc.POLL.IN, .revents = 0 }};
    try std.testing.expect(libc.poll(&pfd, 1, 200) > 0);
    const n = libc.read(fds[1], &buf, buf.len);
    try std.testing.expect(n > 0);
    try std.testing.expect(std.mem.indexOf(u8, buf[0..@intCast(n)], "HTTP/1.1 100 Continue") != null);
    try std.testing.expectEqual(@as(isize, 2), libc.write(fds[1], "{}", 2));
    var got: usize = 0;
    while (got == 0 or std.mem.indexOf(u8, buf[0..got], "\r\n\r\n") == null) {
        var pfd2 = [_]libc.pollfd{.{ .fd = fds[1], .events = libc.POLL.IN, .revents = 0 }};
        if (libc.poll(&pfd2, 1, 2000) <= 0) break;
        const m = libc.read(fds[1], (buf[@min(got, buf.len - 1)..]).ptr, buf.len - @min(got, buf.len - 1));
        if (m <= 0) break;
        got += @intCast(m);
    }
    try std.testing.expect(std.mem.indexOf(u8, buf[0..got], "HTTP/1.1 400") != null or std.mem.indexOf(u8, buf[0..got], "HTTP/1.1 200") != null);
}

test "B7: GET /zinc/files streams a 3 MiB file; traversal and symlink get 404; keyless tailscale 401/403" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    try http.ignoreSigpipe(null);
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try files_test.tmpStore(a, &tmp);
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a }, .env = .{ .io = std.testing.io, .store = &store } };
    defer rt.reg.deinit();
    const cfg: http.ServerConfig = .{ .io = std.testing.io, .tools = &rt };
    const ws = try store.workspace(a, "c1");
    const big = try a.alloc(u8, 3 << 20);
    for (big, 0..) |*c, i| c.* = @truncate(i * 31 + 7);
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = try std.fs.path.join(a, &.{ ws, "big.bin" }), .data = big });
    // symlink out: workspace is <root>/workspaces/c1, so ../../secret.txt is <root>/secret.txt
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = try std.fs.path.join(a, &.{ store.root, "secret.txt" }), .data = "SECRET" });
    var wdir = try std.Io.Dir.cwd().openDir(std.testing.io, ws, .{});
    defer wdir.close(std.testing.io);
    try wdir.symLink(std.testing.io, "../../secret.txt", "escape", .{});
    for ([_][]const u8{ "GET /zinc/files/w/c1/big.bin HTTP/1.1\r\nHost: localhost\r\n\r\n", "GET /zinc/files/w/c1/escape HTTP/1.1\r\nHost: localhost\r\n\r\n", "GET /zinc/files/w/c1/%2e%2e%2fsecret.txt HTTP/1.1\r\nHost: localhost\r\n\r\n" }) |req| {
        const r = try hf.exchange(gpa, cfg, req);
        defer gpa.free(r);
        if (std.mem.startsWith(u8, req, "GET /zinc/files/w/c1/big")) {
            try std.testing.expectEqualStrings("200", status(r));
            try std.testing.expect(std.mem.indexOf(u8, r, "Content-Length: 3145728") != null);
            const sp = std.mem.indexOf(u8, r, "\r\n\r\n").?;
            try std.testing.expectEqualStrings(big, r[sp + 4 ..]);
        } else {
            try std.testing.expectEqualStrings("404", status(r));
            try std.testing.expect(std.mem.indexOf(u8, r, "SECRET") == null);
        }
    }
    // an upload downloads too (streamed <id>/data)
    const doc = try store.save(a, "up.bin", "upload-bytes");
    const up_req = try std.fmt.allocPrint(a, "GET /zinc/files/{s} HTTP/1.1\r\nHost: localhost\r\n\r\n", .{doc.id});
    const ur = try hf.exchange(gpa, cfg, up_req);
    defer gpa.free(ur);
    try std.testing.expectEqualStrings("200", status(ur));
    try std.testing.expect(std.mem.endsWith(u8, ur, "upload-bytes"));
    const ts: http.ServerConfig = .{ .io = std.testing.io, .tools = &rt, .api_key = "k", .test_peer = .tailscale };
    const r = try hf.exchange(gpa, ts, "GET /zinc/files/w/c1/big.bin HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer gpa.free(r);
    try std.testing.expect(std.mem.eql(u8, status(r), "401") or std.mem.eql(u8, status(r), "403"));
}

fn pathOne(_: void, _: std.mem.Allocator, in: []const u8) !void {
    var buf: [4096]u8 = undefined;
    const rel = static_ui.path(in, &buf) catch return;
    if (rel.len == 0 or rel[0] == '/' or std.mem.indexOfScalar(u8, rel, 0) != null or
        std.mem.indexOfScalar(u8, rel, '\\') != null) return error.Invariant;
    var parts = std.mem.splitScalar(u8, rel, '/');
    while (parts.next()) |p| {
        if (p.len == 0 and parts.index == null) break;
        if (p.len == 0 or p[0] == '.') return error.Invariant;
    }
}

test "fuzz: static UI request targets never name a parent, a dotfile or an absolute path" {
    const seeds = [_][]const u8{ "/", "/app.js?v=1", "/_app/immutable/x.js", "/%2e%2e/x", "/a/%2E./b", "/chat/saved/", "/%61pp.js", "/a%2fb", "/..%5c" };
    try fuzz.run("static_path", &seeds, .{ .iters = 2000 }, {}, pathOne);
}

fn pathSmith(_: void, s: *std.testing.Smith) !void {
    var buf: [512]u8 = undefined;
    const n = s.slice(&buf);
    try pathOne({}, std.testing.allocator, buf[0..n]);
}

// coverage-guided under `zig build test --fuzz`; one input otherwise
test "fuzz (std): static UI request targets" {
    try std.testing.fuzz({}, pathSmith, .{ .corpus = &.{ "/", "/%2e%2e/x", "/a/b.js?v=1" } });
}

const UiCtx = struct { cfg: http.ServerConfig };

fn uiOne(c: UiCtx, a: std.mem.Allocator, in: []const u8) !void {
    const req = try std.mem.concat(a, u8, &.{ "GET ", in, " HTTP/1.1\r\nHost: localhost\r\n\r\n" });
    defer a.free(req);
    const reply = try hf.exchange(a, c.cfg, req);
    defer std.testing.allocator.free(reply);
    if (std.mem.indexOf(u8, reply, "SECRET-") != null) return error.Invariant;
}

test "fuzz: --ui DIR never serves a file outside it (symlinks, encodings, NULs)" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: symlinks need privilege
    const io = std.testing.io;
    try http.ignoreSigpipe(null);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "ui", .default_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "secret.txt", .data = "SECRET-outside" });
    var root = try tmp.dir.openDir(io, "ui", .{});
    defer root.close(io);
    try root.createDir(io, "_app", .default_dir);
    try root.writeFile(io, .{ .sub_path = "index.html", .data = "<head></head>index" });
    try root.writeFile(io, .{ .sub_path = "_app/a.js", .data = "js" });
    try root.writeFile(io, .{ .sub_path = ".env", .data = "SECRET-dotfile" });
    _ = libc.symlinkat("../secret.txt", root.handle, "link.txt");
    _ = libc.symlinkat("..", root.handle, "up");
    _ = libc.symlinkat("/etc", root.handle, "etc");
    { // positive control: the invariant is not passing on 404s alone
        const r = try hf.exchange(std.testing.allocator, .{ .io = io, .ui_dir = root }, "GET /_app/a.js HTTP/1.1\r\nHost: localhost\r\n\r\n");
        defer std.testing.allocator.free(r);
        try std.testing.expectEqualStrings("200", status(r));
        try std.testing.expect(std.mem.endsWith(u8, r, "\r\n\r\njs"));
    }
    const seeds = [_][]const u8{ "/", "/_app/a.js", "/link.txt", "/up/secret.txt", "/etc/passwd", "/.env", "/%2e%2e/secret.txt", "/_app/%2e%2e/%2e%2e/secret.txt", "/%2fetc/passwd", "/a.js%00.html", "//secret.txt" };
    try fuzz.run("ui_dir", &seeds, .{ .iters = 300 }, UiCtx{ .cfg = .{ .io = io, .ui_dir = root } }, uiOne);
}
