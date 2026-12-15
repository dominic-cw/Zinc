//! MCP client tests: a fake stdio server (src/testdata/mcp_fake.py) and a fake HTTP one.
const std = @import("std");
const mcp = @import("mcp.zig");
const FakeHttp = @import("mcp_fake_http.zig");
const t = std.testing;
const a = t.allocator;

const Fake = struct {
    tmp: t.TmpDir,
    script: []const u8,
    mark: []const u8,
    buf: [std.fs.max_path_bytes]u8 = undefined,

    fn init(f: *Fake) !void {
        std.Io.Dir.cwd().access(t.io, "/usr/bin/python3", .{}) catch return error.SkipZigTest;
        f.tmp = t.tmpDir(.{});
        try f.tmp.dir.writeFile(t.io, .{ .sub_path = "fake.py", .data = @embedFile("../testdata/mcp_fake.py") });
        const root = f.buf[0..try f.tmp.dir.realPath(t.io, &f.buf)];
        f.script = try std.fmt.allocPrint(a, "{s}/fake.py", .{root});
        f.mark = try std.fmt.allocPrint(a, "{s}/mark", .{root});
    }

    fn deinit(f: *Fake) void {
        a.free(f.script);
        a.free(f.mark);
        f.tmp.cleanup();
    }

    fn cfg(f: *Fake, name: []const u8, env: []const mcp.KV) mcp.Config {
        return .{ .name = name, .command = "/usr/bin/python3", .args = (&f.script)[0..1], .env = env };
    }

    fn starts(f: *Fake) !usize {
        const s = std.Io.Dir.cwd().readFileAlloc(t.io, f.mark, a, .limited(4096)) catch return 0;
        defer a.free(s);
        return std.mem.count(u8, s, "start");
    }
};

fn expectCall(c: *mcp.Client, name: []const u8, args: []const u8, text: []const u8, is_error: bool) !void {
    const r = try c.call(name, args);
    defer r.deinit(a);
    try t.expectEqualStrings(text, r.text);
    try t.expectEqual(is_error, r.is_error);
}

test "mcp stdio: initialize, paginated list, calls, errors, content summaries" {
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    const c = try mcp.Client.start(a, t.io, f.cfg("fake", &.{}));
    defer c.stop();
    try t.expectEqualStrings("2025-06-18", c.version);
    const tools = try c.listTools();
    defer mcp.freeTools(a, tools);
    try t.expectEqual(@as(usize, 5), tools.len);
    try t.expectEqualStrings("echo", tools[0].name);
    try t.expectEqualStrings("Echoes", tools[0].description);
    try t.expect(std.mem.indexOf(u8, tools[0].schema_json, "\"properties\"") != null);
    try t.expectEqualStrings("pic", tools[4].name);
    // a notification and a server ping arrive before the answer; the ping gets answered
    try expectCall(c, "echo", "{\"text\":\"hi \\\"there\\\"\"}", "echo: hi \"there\" (pinged)", false);
    try expectCall(c, "fail", "", "it failed", true);
    try expectCall(c, "nope", "{}", "error: unknown tool: nope", true);
    try expectCall(c, "pic", "{}", "a picture\n[image: image/png, 6 bytes]\ninline\n[resource: file:///b.bin]\n[link: c file:///c]", false);
    try t.expectError(error.BadArguments, c.call("echo", "{not json"));
}

test "mcp stdio: protocol version negotiation" {
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    const old = try mcp.Client.start(a, t.io, f.cfg("fake", &.{.{ .name = "FAKE_VERSION", .value = "2024-11-05" }}));
    defer old.stop();
    try t.expectEqualStrings("2024-11-05", old.version);
    try t.expectError(error.UnsupportedProtocolVersion, mcp.Client.start(a, t.io, f.cfg("fake", &.{.{ .name = "FAKE_VERSION", .value = "1999-01-01" }})));
}

test "mcp stdio: a timeout, then the late reply is skipped and calls go on" {
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var cfg = f.cfg("fake", &.{});
    cfg.timeout_ms = 300;
    const c = try mcp.Client.start(a, t.io, cfg);
    defer c.stop();
    try t.expectError(error.Timeout, c.call("sleep", "{\"s\":1}"));
    c.cfg.timeout_ms = 10_000;
    try expectCall(c, "echo", "{\"text\":\"after\"}", "echo: after (pinged)", false);
}

test "mcp stdio: a crash fails the call; writing to the dead pipe is an error, not SIGPIPE" {
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    const c = try mcp.Client.start(a, t.io, f.cfg("fake", &.{}));
    defer c.stop();
    try t.expectError(error.ServerDied, c.call("crash", "{}"));
    try t.expect(c.dead());
    c.t.stdio.dead = false; // force a real write to the closed pipe
    try t.expectError(error.ServerDied, c.call("echo", "{}"));
}

test "mcp manager: namespacing, lazy restart after a crash, bad and disabled servers" {
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    const env = [_]mcp.KV{.{ .name = "FAKE_MARK", .value = f.mark }};
    var off = f.cfg("off", &env);
    off.enabled = false;
    const cfgs = [_]mcp.Config{
        f.cfg("fake", &env),
        off,
        f.cfg("bad__name", &env),
        .{ .name = "missing", .command = "/nonexistent/server" },
    };
    var m = try mcp.Manager.init(a, t.io, &cfgs);
    defer m.deinit();
    try t.expectEqual(@as(usize, 0), try f.starts()); // lazy: nothing started yet
    try t.expectEqual(@as(?anyerror, error.BadServerName), m.status("bad__name"));
    const tools = try m.listTools(); // manager-owned: do not free
    try t.expectEqual(@as(usize, 1), try f.starts()); // "off" never started
    try t.expect(m.status("missing") != null);
    try t.expect(m.status("fake") == null);
    try t.expectEqual(@as(usize, 5), tools.len);
    try t.expectEqualStrings("mcp__fake__echo", tools[0].name);

    const r = try m.call("mcp__fake__echo", "{\"text\":\"x\"}");
    r.deinit(a);
    try t.expectError(error.ServerDied, m.call("mcp__fake__crash", "{}"));
    try t.expectEqual(@as(usize, 1), try f.starts()); // not replayed
    const r2 = try m.call("mcp__fake__echo", "{\"text\":\"back\"}");
    defer r2.deinit(a);
    try t.expectEqualStrings("echo: back (pinged)", r2.text);
    try t.expectEqual(@as(usize, 2), try f.starts());
    try t.expectError(error.UnknownTool, m.call("mcp__off__echo", "{}"));
    try t.expectError(error.UnknownTool, m.call("web_search", "{}"));
}

test "mcp http: session, SSE with pagination, server ping, expiry re-init, timeout, DELETE" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: fake server uses POSIX sockets
    var srv: FakeHttp = .{ .fd = -1, .port = 0 };
    try srv.start();
    defer srv.stop();
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/mcp", .{srv.port});
    defer a.free(url);
    const c = try mcp.Client.start(a, t.io, .{ .name = "web", .url = url, .timeout_ms = 10_000 });
    var stopped = false;
    defer if (!stopped) c.stop();
    try t.expectEqualStrings("2025-03-26", c.version);
    try t.expectEqualStrings("s1", c.t.http.session.?);
    const tools = try c.listTools();
    defer mcp.freeTools(a, tools);
    try t.expectEqual(@as(usize, 2), tools.len);
    try t.expectEqualStrings("one", tools[0].name);
    try t.expectEqualStrings("first", tools[0].description);
    try t.expectEqualStrings("two", tools[1].name);
    try t.expect(srv.ponged);
    try expectCall(c, "hello", "{}", "http hello", false);
    srv.expire = true;
    try expectCall(c, "again", "{}", "http again", false);
    try t.expectEqualStrings("s2", c.t.http.session.?);
    // only the call that is meant to time out gets a short deadline; the others must not, or a
    // loaded machine times out a call that was merely slow to be scheduled
    c.cfg.timeout_ms = 500;
    try t.expectError(error.Timeout, c.call("sleep", "{}"));
    try t.expectEqual(@as(u32, 0), srv.bad);
    c.cfg.timeout_ms = 10_000;
    c.stop();
    stopped = true;
    try t.expect(srv.deleted);
}
