//! Pause and resume through serve's routes: caches go to zero and come back; the routes
//! are behind the usual checks.
const std = @import("std");
const t = std.testing;
const http = @import("http.zig");
const gov = @import("../gov/governor.zig");
const Idle = @import("../gov/idle.zig").Idle;
const RowCache = @import("../engine/ple_cache.zig").RowCache;

test "POST /zinc/pause and /zinc/resume: PLE cache to zero ways and back; key required remotely" {
    const a = t.allocator;
    const c = (try RowCache.create(1 << 20, 64, 0)).?;
    defer c.destroy();
    var idle: Idle = .{ .caches = &.{c} };
    defer idle.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try @import("../gov/sample.zig").fakeRoot(t.io, tmp.dir);
    var rb: [128]u8 = undefined;
    var g = gov.Governor.init(t.io, .{ .root = try std.fmt.bufPrint(&rb, ".zig-cache/tmp/{s}", .{tmp.sub_path}), .psi_trigger = false, .idle = &idle, .idle_release_ms = 60_000 });
    defer g.deinit();
    const cfg: http.ServerConfig = .{ .governor = &g };
    const Case = struct { []const u8, []const u8, []const u8 };
    for ([_]Case{
        .{ "POST /zinc/pause HTTP/1.1\r\nHost: localhost\r\n\r\n", "200 OK", "\"state\":\"paused\"" },
        .{ "GET /zinc/power HTTP/1.1\r\nHost: localhost\r\n\r\n", "200 OK", "\"state\":\"paused\"" },
        .{ "POST /zinc/resume HTTP/1.1\r\nHost: localhost\r\n\r\n", "200 OK", "\"state\":\"active\"" },
        .{ "GET /zinc/pause HTTP/1.1\r\nHost: localhost\r\n\r\n", "405 Method Not Allowed", "POST" },
    }, 0..) |k, i| {
        const r = try http.handleRequest(a, cfg, k[0]);
        defer a.free(r.body);
        try t.expectEqualStrings(k[1], r.status);
        try t.expect(std.mem.indexOf(u8, r.body, k[2]) != null);
        if (i == 0) try t.expectEqual(@as(u32, 0), c.live.load(.acquire));
        if (i == 2) try t.expectEqual(@as(u32, 8), c.live.load(.acquire));
    }
    try t.expectEqual(@as(u64, 1), idle.releases);
    // idle: released after the configured time with no request, back on the next request
    g.idle_since.store(gov.nowMs() -| 61_000, .monotonic);
    g.tick(false, gov.nowMs());
    try t.expectEqual(@import("../gov/idle.zig").State.idle, idle.state.load(.acquire));
    g.enter();
    g.leave();
    try t.expectEqual(@import("../gov/idle.zig").State.active, idle.state.load(.acquire));
    // a remote peer: the key, as on every route; a bad Host: refused
    const remote: http.ServerConfig = .{ .governor = &g, .api_key = "k", .test_peer = .other };
    for ([_]struct { http.ServerConfig, []const u8, []const u8 }{
        .{ remote, "POST /zinc/pause HTTP/1.1\r\nHost: localhost\r\n\r\n", "401 Unauthorized" },
        .{ remote, "POST /zinc/pause HTTP/1.1\r\nHost: localhost\r\nx-api-key: k\r\n\r\n", "200 OK" },
        .{ cfg, "POST /zinc/resume HTTP/1.1\r\nHost: evil.example\r\n\r\n", "403 Forbidden" },
    }) |k| {
        const r = try http.handleRequest(a, k[0], k[1]);
        defer a.free(r.body);
        try t.expectEqualStrings(k[2], r.status);
    }
    // without a governor: 501
    const r = try http.handleRequest(a, .{}, "POST /zinc/pause HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer a.free(r.body);
    try t.expectEqualStrings("501 Not Implemented", r.status);
}

test "POST /zinc/pause while a request runs: 409 busy, not paused" {
    var idle: Idle = .{};
    defer idle.deinit();
    var g = gov.Governor.init(t.io, .{ .root = "/nonexistent", .psi_trigger = false, .idle = &idle, .idle_release_ms = 60_000, .pause_deadline_ms = 50 });
    defer g.deinit();
    const cfg: http.ServerConfig = .{ .governor = &g };
    g.enter(); // a request holds the gate
    const r = try http.handleRequest(t.allocator, cfg, "POST /zinc/pause HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer t.allocator.free(r.body);
    try t.expectEqualStrings("409 Conflict", r.status);
    try t.expect(std.mem.indexOf(u8, r.body, "busy: a request is running; run `zn pause` again when it ends") != null);
    try t.expectEqual(@import("../gov/idle.zig").State.active, idle.state.load(.acquire));
    g.leave();
}
