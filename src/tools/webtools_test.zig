//! web_search and fetch_url against captured-shape pages on the loopback fake server.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const tool = @import("tool.zig");
const webtools = @import("webtools.zig");
const Server = @import("fake_server.zig").Server;

const Fx = struct {
    s: Server,
    env: tool.Env = .{},
    t: tool.Cites = .{},
    buf: [128]u8 = undefined,
    lines: std.ArrayList(u8) = .empty,
    p: @import("pacer.zig").Pacer = .{},

    fn prog(ctx: *anyopaque, line: []const u8) void {
        const ls: *std.ArrayList(u8) = @ptrCast(@alignCast(ctx));
        ls.appendSlice(std.testing.allocator, line) catch {};
        ls.append(std.testing.allocator, '\n') catch {};
    }
    fn callP(f: *Fx, a: std.mem.Allocator, args: []const u8) !tool.Result {
        var c: tool.Ctx = .{ .arena = a, .env = &f.env, .conversation = "w", .first_source = f.t.next(), .turn = &f.t, .progress = prog, .progress_ctx = &f.lines };
        const v = try std.json.parseFromSliceLeaky(std.json.Value, a, args, .{});
        return tool.intoTurn(&f.t, a, try webtools.fetchUrl(undefined, &c, v.object));
    }

    fn call(f: *Fx, a: std.mem.Allocator, name: []const u8, args: []const u8) !tool.Result {
        // as the loop does: the call numbers alone, then its result joins the turn's table
        var c: tool.Ctx = .{ .arena = a, .env = &f.env, .conversation = "w", .first_source = f.t.next(), .turn = &f.t };
        const v = try std.json.parseFromSliceLeaky(std.json.Value, a, args, .{});
        const fun = if (std.mem.eql(u8, name, "web_search")) &webtools.webSearch else &webtools.fetchUrl;
        return tool.intoTurn(&f.t, a, try fun(undefined, &c, v.object));
    }

    fn fetch(f: *Fx, a: std.mem.Allocator, path: []const u8, extra: []const u8) !tool.Result {
        return f.call(a, "fetch_url", try std.fmt.allocPrint(a, "{{\"url\":\"{s}\"{s}}}", .{ f.s.url(&f.buf, path), extra }));
    }

    fn fetchP(f: *Fx, a: std.mem.Allocator, path: []const u8) !tool.Result {
        return f.callP(a, try std.fmt.allocPrint(a, "{{\"url\":\"{s}\"}}", .{f.s.url(&f.buf, path)}));
    }
};

fn nowMs() i64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
}

fn has(s: []const u8, x: []const u8) bool {
    return std.mem.indexOf(u8, s, x) != null;
}

const replies = [_]@import("fake_server.zig").Reply{
    .{ .path = "/html/", .body = @embedFile("testdata/web/ddg_llm.html") },
    .{ .path = "/abs/2612.01234", .body = @embedFile("testdata/web/arxiv_abs.html") },
    .{ .path = "/list/cs.AI/recent", .body = @embedFile("testdata/web/arxiv_list.html") },
    .{ .path = "/news", .body = @embedFile("testdata/web/news.html") },
    .{ .path = "/search", .ctype = "application/json", .body = "{\"results\":[{\"url\":\"https://searx.example/a\",\"title\":\"From SearXNG\",\"content\":\"a hit\",\"publishedDate\":null}]}" },
    .{ .path = "/brave", .status = "401 Unauthorized", .ctype = "application/json", .body = "{}" },
    .{ .path = "/blocked/", .status = "202 Accepted", .body = "<div class=\"anomaly-modal\">bots</div>" },
    .{ .path = "/lite/", .body = "<table><tr><td><a rel=\"nofollow\" href=\"https://example.org/llm-news\" class='result-link'>LLM news this week</a></td></tr><tr><td class='result-snippet'>What is new in language models.</td></tr></table>" },
    .{ .path = "/lite-late/", .delay_ms = 1000, .body = "<table><tr><td><a rel=\"nofollow\" href=\"https://example.org/llm-news\" class='result-link'>LLM news this week</a></td></tr><tr><td class='result-snippet'>What is new in language models.</td></tr></table>" },
    .{ .path = "/mirror-abs/1", .body = "mirror page body text here" },
    .{ .path = "/hang", .hang = true },
};

test "fetch_url (harness): progress at once, mirror retry on a slow first byte" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fx = .{ .s = .{ .sock = -1, .port = 0, .replies = &replies } };
    try f.s.start();
    defer f.s.stop();
    defer f.lines.deinit(std.testing.allocator);
    f.env = .{ .io = testing.io, .web = .{ .allow_private = true, .timeout_ms = 3000, .pace_ms = 0 } };
    // progress first, then the page
    const p = try f.fetchP(a, "/news");
    try testing.expect(has(f.lines.items, "fetching 127.0.0.1"));
    try testing.expect(p.ok);
    // no mirror for this host (the mirror rule is arXiv-shaped): the timeout surfaces.
    // (A loopback hang cannot pose as arxiv.org, so the retry itself is exercised by
    // timing here: cut at first_byte, not at the deadline.)
    var b2: [128]u8 = undefined;
    const hang_url = try a.dupe(u8, f.s.url(&b2, "/hang"));
    const web = @import("web.zig");
    const t0 = nowMs();
    try testing.expectError(error.FirstByteTimeout, web.get(a, testing.io, hang_url, .{ .allow_private = true, .timeout_ms = 3000, .first_byte_ms = 300 }));
    try testing.expect(nowMs() - t0 < 2000);
}

test "web_search: junk out, one number per page, dates, a repeat costs nothing" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fx = .{ .s = .{ .sock = -1, .port = 0, .replies = &replies } };
    try f.s.start();
    defer f.s.stop();
    f.env = .{ .io = testing.io, .web = .{ .allow_private = true, .timeout_ms = 3000, .pace_ms = 0, .pacer = &f.p, .search_url = try a.dupe(u8, f.s.url(&f.buf, "/html/?q=")), .lite_url = try a.dupe(u8, f.s.url(&f.buf, "/lite-late/?q=")), .wiki_url = try a.dupe(u8, f.s.url(&f.buf, "/lite/?q=")) } };
    const r = try f.call(a, "web_search", "{\"query\":\"newest large language model research\",\"recency\":\"month\",\"n\":8}");
    try testing.expect(r.ok);
    try testing.expect(std.mem.startsWith(u8, r.text, "Results for \"newest large language model research 20")); // the year added
    try testing.expect(has(r.text, "\" (past month; today is 20") and has(r.text, "(the newest asked: added the year)\n"));
    try testing.expect(!has(r.text, "arxiv.org/list") and !has(r.text, "/tag/llm") and !has(r.text, "Sign in"));
    try testing.expect(has(r.text, "arxiv.org \u{b7} 2026-12-03\n"));
    try testing.expect(!has(r.text, "[9]")); // Wikipedia's footnote marks are not citations
    try testing.expect(has(r.text, "(Left out: 3 listing, search or login pages; 2 duplicates or more from the same site.)"));
    try testing.expect(has(r.preview, "[1] "));
    for (r.sources, 1..) |s, n| try testing.expectEqual(n, s.n);
    const again = try f.call(a, "web_search", "{\"query\":\"Newest large language model  research\"}");
    try testing.expect(std.mem.startsWith(u8, again.text, "Already searched this turn; its results were [1] [2]"));
    try testing.expectEqual(@as(usize, 0), again.sources.len);
}

test "fetch_url's icon fetch: a stalled icon costs the page at most its 2 s budget, once" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fx = .{ .s = .{ .sock = -1, .port = 0, .replies = &.{
        .{ .path = "/page", .body = "<html><head><title>T</title><link rel=icon href=/stall></head><body><p>hello icon world</p></body></html>" },
        .{ .path = "/stall", .hang = true },
        .{ .path = "/favicon.ico", .hang = true },
    } } };
    try f.s.start();
    defer f.s.stop();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    var cache: @import("favicons.zig").Cache = .{ .dir = try std.fmt.allocPrint(a, "{s}/favicons", .{root}), .io = t.io };
    f.env = .{ .io = t.io, .web = .{ .allow_private = true, .timeout_ms = 15_000, .pace_ms = 0 }, .favicons = &cache };
    const t0 = std.Io.Clock.awake.now(t.io);
    const r = try f.fetch(a, "/page", "");
    const ms = t0.durationTo(std.Io.Clock.awake.now(t.io)).toMilliseconds();
    try t.expect(has(r.text, "hello icon world")); // the page still answered
    try t.expect(r.sources[0].icon == null); // the stalled icon was never cached
    try t.expect(ms < 6_000); // old: 2 tries x the page's 15 s = 30 s
}

test "fetch_url: the relevant sections of an article, a listing said to be one, section=N" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fx = .{ .s = .{ .sock = -1, .port = 0, .replies = &replies } };
    try f.s.start();
    defer f.s.stop();
    f.env = .{ .io = testing.io, .web = .{ .allow_private = true, .timeout_ms = 3000, .pace_ms = 0 } };
    const p = try f.fetch(a, "/abs/2612.01234", ",\"query\":\"computer-use agents task success\"");
    try testing.expect(std.mem.startsWith(u8, p.text, "[1] Lookahead Preference Models for Computer-Use Agents\nhttp://127.0.0.1:"));
    try testing.expect(has(p.text, "/abs/2612.01234 \u{b7} 127.0.0.1 \u{b7} 2026-12-07\n"));
    try testing.expect(has(p.text, "Abstract:Choosing a plausible action"));
    try testing.expect(!has(p.text, "Access Paper") and !has(p.text, "Log in"));
    try testing.expectEqualStrings("2026-12-07", p.sources[0].date);
    // the same page again: the same number
    const p2 = try f.fetch(a, "/abs/2612.01234", ",\"section\":1");
    try testing.expectEqual(@as(usize, 1), p2.sources[0].n);
    const l = try f.fetch(a, "/list/cs.AI/recent", "");
    try testing.expect(has(l.text, "This is a listing page"));
    try testing.expectEqual(@as(usize, 2), l.sources[0].n);
    // a long article: the section about the query, the rest by number
    f.env.max_result = 2200; // budget 1176 bytes
    const n = try f.fetch(a, "/news", ",\"query\":\"editor named style\"");
    try testing.expect(has(n.text, "picked for \"editor named style\""));
    try testing.expect(has(n.text, "New editing for a new model"));
    try testing.expect(has(n.text, "Not shown: \u{a7}"));
    try testing.expect(has(n.text, "Call fetch_url with section=N to read one."));
    try testing.expect(n.text.len < 3000);
    const s1 = try f.fetch(a, "/news", ",\"section\":1");
    try testing.expect(has(s1.text, "Example Labs\u{2019} quiet season is over."));
}

test "backends: SearXNG on a private address, a failing one falls back to DuckDuckGo" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fx = .{ .s = .{ .sock = -1, .port = 0, .replies = &replies } };
    try f.s.start();
    defer f.s.stop();
    // no allow_private: only the configured SearXNG URL may be private
    f.env = .{ .io = testing.io, .web = .{ .timeout_ms = 3000, .pace_ms = 0, .pacer = &f.p }, .search = .{ .backend = .searxng, .url = try a.dupe(u8, f.s.url(&f.buf, "")) } };
    const r = try f.call(a, "web_search", "{\"query\":\"x\"}");
    try testing.expect(has(r.text, "[1] From SearXNG\nhttps://searx.example/a"));
    try testing.expectError(error.PrivateAddress, f.fetch(a, "/news", "")); // fetches still refuse it
    var b2: [128]u8 = undefined;
    f.env = .{ .io = testing.io, .web = .{ .allow_private = true, .timeout_ms = 3000, .pace_ms = 0, .pacer = &f.p, .search_url = try a.dupe(u8, f.s.url(&b2, "/html/?q=")), .lite_url = try a.dupe(u8, f.s.url(&b2, "/lite/?q=")), .wiki_url = try a.dupe(u8, f.s.url(&b2, "/lite/?q=")) }, .search = .{ .backend = .brave, .key = "secret-key", .url = try a.dupe(u8, f.s.url(&f.buf, "/brave")) } };
    const fb = try f.call(a, "web_search", "{\"query\":\"llm research\"}");
    // first-answer race: lite may win, so the engine named may be either DDG host
    try testing.expect(has(fb.text, "(Brave failed (Unauthorized); these are from DuckDuckGo"));
    try testing.expect(!has(fb.text, "secret-key"));
    // DuckDuckGo's 202: once more after a pause, then the lite page; "latest": year and a month
    var b3: [128]u8 = undefined;
    var b4: [128]u8 = undefined;
    f.env = .{ .io = testing.io, .web = .{ .allow_private = true, .timeout_ms = 3000, .pace_ms = 0, .pacer = &f.p, .search_url = try a.dupe(u8, f.s.url(&b3, "/blocked/?q=")), .lite_url = try a.dupe(u8, f.s.url(&b4, "/lite-late/?q=")) } };
    const lt = try f.call(a, "web_search", "{\"query\":\"latest LLM news\"}");
    try testing.expect(lt.ok);
    try testing.expect(has(lt.text, " (past month; today is ") and has(lt.text, "(the newest asked: added the year and kept to the past month)"));
    if (!has(lt.text, "(DuckDuckGo refused")) std.debug.print("lt.text: {s}\n", .{lt.text});
    try testing.expect(has(lt.text, "(DuckDuckGo refused (rests 30 s); these are from DuckDuckGo lite)"));
    try testing.expect(has(lt.text, "] LLM news this week\nhttps://example.org/llm-news"));
}
