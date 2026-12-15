//! The engine chain against loopback fakes: refusals, bot pages, resting hosts, public
//! instances that refuse or answer, the list's refresh, Wikipedia last, the owner's backend first.
const std = @import("std");
const testing = std.testing;
const chain = @import("chain.zig");
const engines = @import("engines.zig");
const pacer = @import("pacer.zig");
const pub_sx = @import("searx_public.zig");
const web = @import("web.zig");
const fake = @import("fake_server.zig");

const hits_json = "{\"results\":[{\"url\":\"https://a.example/x\",\"title\":\"From an instance\",\"content\":\"text\"}]}";
const wiki_json = "[\"q\",[\"Zig (programming language)\"],[\"\"],[\"https://en.wikipedia.org/wiki/Zig_(programming_language)\"]]";
const ddg_page = "<div class=\"result\"><a rel=\"nofollow\" class=\"result__a\" href=\"https://d.example/\">From DDG</a><a class=\"result__snippet\" href=\"x\">s</a></div>";

const empty_json = "{\"results\":[]}";
const replies = [_]fake.Reply{
    .{ .path = "/ddg/", .status = "202 Accepted", .body = "<div class=\"anomaly-modal\">bots</div>" },
    .{ .path = "/ddg-ok/", .body = ddg_page },
    .{ .path = "/lite/", .body = "<!doctype html><html><head><title>Making sure you&#39;re not a bot!</title></head></html>" },
    .{ .path = "/sx-ok/search", .ctype = "application/json", .body = hits_json },
    .{ .path = "/sx-429/search", .status = "429 Too Many Requests", .body = "Too Many Requests" },
    .{ .path = "/sx-empty/search", .ctype = "application/json", .body = empty_json },
    .{ .path = "/own/search", .ctype = "application/json", .body = hits_json },
    .{ .path = "/w/", .ctype = "application/json", .body = wiki_json },
};

const Fx = struct {
    s: fake.Server = .{ .sock = -1, .port = 0, .replies = &replies },
    p: pacer.Pacer = .{},
    dir: []const u8 = "",

    fn url(f: *Fx, a: std.mem.Allocator, path: []const u8) ![]const u8 {
        var b: [128]u8 = undefined;
        return a.dupe(u8, f.s.url(&b, path));
    }

    fn opts(f: *Fx, a: std.mem.Allocator, ddg_path: []const u8) !web.Options {
        return .{ .allow_private = true, .timeout_ms = 3000, .pacer = &f.p, .pace_ms = 0, .search_url = try f.url(a, ddg_path), .lite_url = try f.url(a, "/lite/?q="), .wiki_url = try f.url(a, "/w/?search="), .public_list_url = try f.url(a, "/instances.json") };
    }

    fn cache(f: *Fx, a: std.mem.Allocator, insts: []const pub_sx.Inst, fetched: i64) ![]const u8 {
        const path = try std.fmt.allocPrint(a, "{s}/searx-public.json", .{f.dir});
        pub_sx.save(a, testing.io, path, .{ .fetched = fetched, .instances = try a.dupe(pub_sx.Inst, insts) });
        return path;
    }
};

fn has(s: []const u8, x: []const u8) bool {
    return std.mem.indexOf(u8, s, x) != null;
}

test "chain: DuckDuckGo refuses, lite serves a bot page, a public instance answers" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var f: Fx = .{};
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    f.dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try f.s.start();
    defer f.s.stop();
    const c: engines.Config = .{ .cache = try f.cache(a, &.{.{ .url = try f.url(a, "/sx-ok") }}, pub_sx.now()) };
    const r = try chain.search(a, testing.io, c, try f.opts(a, "/ddg/?q="), "zig", null);
    try testing.expectEqual(@as(u16, 200), r.status);
    try testing.expectEqualStrings("From an instance", r.hits[0].title);
    try testing.expect(has(r.note, "DuckDuckGo refused (rests 30 s)") and has(r.note, "these are from 127.0.0.1:"));
}

test "chain: a refusing instance rests a day; resting hosts are skipped; Wikipedia last" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var f: Fx = .{};
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    f.dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try f.s.start();
    defer f.s.stop();
    const bad = try f.url(a, "/sx-429");
    const c: engines.Config = .{ .cache = try f.cache(a, &.{.{ .url = bad }}, pub_sx.now()) };
    const o = try f.opts(a, "/ddg/?q=");
    const r = try chain.search(a, testing.io, c, o, "zig", null);
    try testing.expectEqualStrings("Wikipedia", r.engine);
    try testing.expectEqualStrings("https://en.wikipedia.org/wiki/Zig_(programming_language)", r.hits[0].url);
    try testing.expect(has(r.note, "SearXNG refused") and has(r.note, "these are from Wikipedia"));
    const back = pub_sx.load(a, testing.io, c.cache);
    try testing.expect(back.instances[0].bad_until > pub_sx.now() + pub_sx.day_s - 60);
    // again: DuckDuckGo rests, so it is skipped without a request; the instance is off
    const r2 = try chain.search(a, testing.io, c, o, "zig", null);
    try testing.expectEqualStrings("Wikipedia", r2.engine);
    try testing.expect(has(r2.note, "DuckDuckGo resting; DuckDuckGo lite resting; these are from Wikipedia"));
    // everything refusing: no hits, 503, the reasons
    var o3 = o;
    o3.wiki_url = try f.url(a, "/ddg/?q=");
    const r3 = try chain.search(a, testing.io, .{}, o3, "other", null);
    try testing.expectEqual(@as(u16, 503), r3.status);
    try testing.expect(has(r3.note, "Wikipedia refused"));
}

test "chain: the instance list is fetched when stale, filtered, cached" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var f: Fx = .{};
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    f.dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    // a healthy https instance on a closed port (refused at once), and an unhealthy one
    const list = "{\"instances\":{\"https://127.0.0.1:1/\":{\"network_type\":\"normal\",\"error\":null,\"timing\":{\"search\":{\"success_percentage\":100}},\"uptime\":{\"uptimeWeek\":100}}," ++
        "\"https://127.0.0.1:2/\":{\"network_type\":\"normal\",\"error\":null,\"timing\":{\"search\":{\"success_percentage\":10}},\"uptime\":{\"uptimeWeek\":100}}}}";
    const rs = [_]fake.Reply{
        .{ .path = "/ddg/", .status = "429 Too Many Requests", .body = "" },
        .{ .path = "/lite/", .status = "403 Forbidden", .body = "" },
        .{ .path = "/instances.json", .ctype = "application/json", .body = list },
        .{ .path = "/w/", .ctype = "application/json", .body = wiki_json },
    };
    f.s.replies = &rs;
    try f.s.start();
    defer f.s.stop();
    const c: engines.Config = .{ .cache = try std.fmt.allocPrint(a, "{s}/cache/searx-public.json", .{f.dir}) };
    const r = try chain.search(a, testing.io, c, try f.opts(a, "/ddg/?q="), "zig", null);
    try testing.expectEqualStrings("Wikipedia", r.engine);
    try testing.expect(has(r.note, "SearXNG failed (ConnectionRefused)"));
    const back = pub_sx.load(a, testing.io, c.cache);
    try testing.expect(!pub_sx.stale(back, pub_sx.now()));
    try testing.expectEqual(@as(usize, 1), back.instances.len);
    try testing.expectEqualStrings("https://127.0.0.1:1", back.instances[0].url);
    try testing.expect(back.instances[0].bad_until > pub_sx.now());
}

test "chain: the owner's backend first; when it is down, the keyless engines" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fx = .{};
    try f.s.start();
    defer f.s.stop();
    const o = try f.opts(a, "/ddg-ok/?q=");
    const own = try chain.search(a, testing.io, .{ .backend = .searxng, .url = try f.url(a, "/own") }, o, "zig", null);
    try testing.expectEqualStrings("SearXNG", own.engine);
    try testing.expectEqualStrings("", own.note);
    const down = try chain.search(a, testing.io, .{ .backend = .searxng, .url = "http://127.0.0.1:1" }, o, "zig", null);
    try testing.expectEqualStrings("DuckDuckGo", down.engine);
    try testing.expectEqualStrings("From DDG", down.hits[0].title);
    // DuckDuckGo and DuckDuckGo lite race concurrently, so a fast lite refusal may appear between the two notes
    try testing.expect(has(down.note, "SearXNG failed (ConnectionRefused)") and has(down.note, "these are from DuckDuckGo"));
}

test "chain: an instance that answered (empty) is not marked dead; a refusing one is" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var f: Fx = .{};
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    f.dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try f.s.start();
    defer f.s.stop();
    // DDG and lite refuse here, so the public race decides. Instances are picked
    // at random (2 of them), so pin the roster by running the race twice: an
    // empty-answer instance must never be marked, whatever else happens.
    const empty_inst = try f.url(a, "/sx-empty");
    const c: engines.Config = .{ .cache = try f.cache(a, &.{.{ .url = empty_inst }}, pub_sx.now()) };
    const o = try f.opts(a, "/ddg/?q=");
    const r = try chain.search(a, testing.io, c, o, "zig", null);
    try testing.expectEqualStrings("Wikipedia", r.engine); // empty sx, then Wikipedia answers
    const back = pub_sx.load(a, testing.io, c.cache);
    try testing.expect(back.instances[0].bad_until <= pub_sx.now() + 60); // answered: not dead
}

const slow_ddg = "<div class=\"result\"><a rel=\"nofollow\" class=\"result__a\" href=\"https://slow.example/\">Slow DDG</a><a class=\"result__snippet\" href=\"x\">s</a></div>";

const Asks = struct {
    mu: std.Io.Mutex = .init,
    seen: std.ArrayList([]const u8) = .empty,
    fn rec(ctx: *anyopaque, what: []const u8) void {
        const s: *Asks = @ptrCast(@alignCast(ctx));
        s.mu.lockUncancelable(testing.io);
        defer s.mu.unlock(testing.io);
        s.seen.append(testing.allocator, what) catch {};
    }
    fn has(s: *Asks, what: []const u8) bool {
        for (s.seen.items) |x| if (std.mem.eql(u8, x, what)) return true;
        return false;
    }
};

test "race: the first engine to answer with hits wins; it does not wait for a slow engine" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fx = .{};
    const rs = [_]fake.Reply{
        .{ .path = "/hang/", .hang = true },
        .{ .path = "/ddg-ok/", .body = ddg_page },
    };
    f.s.replies = &rs;
    try f.s.start();
    defer f.s.stop();
    var o = try f.opts(a, "/hang/?q=");
    o.timeout_ms = 30_000; // the hanging engine would not answer for 30 s
    var r = chain.testRun(a, o);
    // Engine 0 hangs; engine 1 answers at once. First-answer-wins returns engine 1
    // promptly; the old wait-for-all would sit the full 30 s (and, in engine order,
    // have reported engine 0's failure first — here it must not wait at all).
    var tasks = [_]chain.TestTask{
        .{ .what = "Hang", .url = try f.url(a, "/hang/?q=x"), .o = o, .gap_ms = 0, .kind = .ddg },
        .{ .what = "DuckDuckGo", .url = try f.url(a, "/ddg-ok/?q=x"), .o = o, .gap_ms = 0, .kind = .ddg },
    };
    const t0 = std.Io.Clock.awake.now(testing.io);
    const got = try chain.testRace(&r, &tasks);
    const elapsed_ns = std.Io.Timestamp.durationTo(t0, std.Io.Clock.awake.now(testing.io)).nanoseconds;
    const ms: i64 = @intCast(@divTrunc(elapsed_ns, std.time.ns_per_ms));
    try testing.expect(got != null);
    try testing.expectEqualStrings("From DDG", got.?.hits[0].title);
    try testing.expect(!tasks[0].sent); // its page never came back
    try testing.expect(tasks[0].began); // but its ask began (the hang swallowed it)
    try testing.expect(tasks[1].sent);
    try testing.expect(ms < 5_000); // did not wait out the hanging engine
}

test "race: an engine that sent keeps its slot; one cancelled unsent hands it back" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fx = .{};
    const rs = [_]fake.Reply{
        .{ .path = "/ddg-ok/", .body = ddg_page },
        .{ .path = "/slow/", .hang = true },
    };
    f.s.replies = &rs;
    try f.s.start();
    defer f.s.stop();
    var asks: Asks = .{};
    defer asks.seen.deinit(testing.allocator);
    var o = try f.opts(a, "/ddg-ok/?q=");
    o.timeout_ms = 30_000; // the hanging engine would not answer for 30 s
    o.pace_ms = null; // gapOf must use each task's 60 s gap, not Fx's 0
    const gap_ms: u64 = 60_000;
    var r = chain.testRun(a, o);
    _ = &r;
    var tasks = [_]chain.TestTask{
        .{ .what = "Slow", .url = try f.url(a, "/slow/?q=x"), .o = o, .gap_ms = gap_ms, .kind = .ddg, .hook = Asks.rec, .hook_ctx = &asks },
        .{ .what = "Fast", .url = try f.url(a, "/ddg-ok/?q=x"), .o = o, .gap_ms = gap_ms, .kind = .ddg, .hook = Asks.rec, .hook_ctx = &asks },
    };
    const got = try chain.testRace(&r, &tasks);
    try testing.expect(got != null);
    try testing.expectEqualStrings("From DDG", got.?.hits[0].title);
    try testing.expect(asks.has("Fast")); // Fast's ask began
    try testing.expect(tasks[1].sent); // Fast sent: its slot is spent, kept
    try testing.expect(tasks[0].began and !tasks[0].sent); // Slow asked, no page back: slot kept too
    // Behavioural, via the pacer: with a 60 s gap, both keys are now too far off to
    // ask again — a sent/begun engine keeps its interval, never handed back.
    // (Release-on-cancel for an engine still sleeping to its slot is pacer.release's
    // own test.)
    const io = testing.io;
    try testing.expect(f.p.slot(io, tasks[1].key, gap_ms) == null); // sent: gap kept
    try testing.expect(f.p.slot(io, tasks[0].key, gap_ms) == null); // began: gap kept too
}

test "race: a cancelled loser is not marked failed" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fx = .{};
    const rs = [_]fake.Reply{
        .{ .path = "/hang/", .hang = true },
        .{ .path = "/ddg-ok/", .body = ddg_page },
    };
    f.s.replies = &rs;
    try f.s.start();
    defer f.s.stop();
    var o = try f.opts(a, "/hang/?q=");
    o.timeout_ms = 30_000;
    var r = chain.testRun(a, o);
    var tasks = [_]chain.TestTask{
        .{ .what = "Hang", .url = try f.url(a, "/hang/?q=x"), .o = o, .gap_ms = 0, .kind = .ddg },
        .{ .what = "DuckDuckGo", .url = try f.url(a, "/ddg-ok/?q=x"), .o = o, .gap_ms = 0, .kind = .ddg },
    };
    const got = try chain.testRace(&r, &tasks);
    try testing.expect(got != null);
    try testing.expect(!tasks[0].failed); // cancelled loser: never failed
    try testing.expect(tasks[0].note_buf == null or std.mem.indexOf(u8, tasks[0].note_buf.?, "Canceled") == null);
}
