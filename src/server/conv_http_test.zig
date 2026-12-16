//! /zinc/conversations end to end on the tiny model over a socket: CRUD and search, turns
//! that reuse the stored prefix, a title, reattaching to a running reply, stop keeping the
//! partial reply, export/import, and the access rule.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const cs = @import("conv_store.zig");
const engine = @import("../engine/model.zig");
const tiny = @import("../cli/chat/chat_test.zig").tinyTokenizer;
const live = @import("conv_live.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;

pub const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    tmp: std.testing.TmpDir,
    ckpt: engine.Checkpoint,
    model: engine.Model,
    session: engine.Session,
    store: cs.Store,
    cfg: http.ServerConfig,

    pub fn init(f: *Fixture) !void {
        const gpa = std.testing.allocator;
        f.arena = .init(gpa);
        const a = f.arena.allocator();
        f.tmp = std.testing.tmpDir(.{});
        f.ckpt = engine.Checkpoint.init(gpa);
        try f.ckpt.addSafetensors(engine.testdata.model);
        f.model = try engine.Model.init(gpa, &f.ckpt, engine.testdata.config);
        f.session = try engine.Session.init(gpa, &f.model, null);
        f.session.max_context = 4096;
        const tok = try a.create(@import("../tok/bpe.zig").Tokenizer);
        tok.* = try tiny(a);
        const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
        f.store = .{ .io = std.testing.io, .dir = try std.fmt.allocPrint(a, "{s}/.zinc/conversations", .{home}) };
        f.cfg = .{ .io = std.testing.io, .loaded_model = &f.session, .tokenizer = tok, .max_tokens = 8, .read_timeout_ms = 5000, .conv_store = &f.store, .home = home };
        try http.ignoreSigpipe(null);
    }
    pub fn deinit(f: *Fixture) void {
        f.session.deinit();
        f.model.deinit();
        f.ckpt.deinit();
        f.tmp.cleanup();
        f.arena.deinit();
    }
    /// The whole reply to one request (headers included).
    pub fn call(f: *Fixture, cfg: http.ServerConfig, method: []const u8, target: []const u8, body: []const u8) ![]const u8 {
        const a = f.arena.allocator();
        const req = try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ method, target, body.len, body });
        const r = try hf.exchange(std.testing.allocator, cfg, req);
        defer std.testing.allocator.free(r);
        return a.dupe(u8, r);
    }
    pub fn json(f: *Fixture, method: []const u8, target: []const u8, body: []const u8) !std.json.Value {
        const r = try f.call(f.cfg, method, target, body);
        std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 200")) catch |e| {
            std.debug.print("{s} {s}: {s}\n", .{ method, target, r });
            return e;
        };
        return std.json.parseFromSliceLeaky(std.json.Value, f.arena.allocator(), r[std.mem.indexOf(u8, r, "\r\n\r\n").? + 4 ..], .{});
    }
    pub fn path(f: *Fixture, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.allocPrint(f.arena.allocator(), fmt, args);
    }
};

pub fn stats(msg: std.json.Value) std.json.ObjectMap {
    return msg.object.get("stats").?.object;
}

test "conversations over HTTP: turns reuse the prefix, title, search, rename, export, import" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const id = (try f.json("POST", "/zinc/conversations", "{}")).object.get("id").?.string;
    const s1 = try f.call(f.cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), "{\"content\":\"hello zebra\",\"settings\":{\"thinking\":\"off\"}}");
    try std.testing.expect(std.mem.indexOf(u8, s1, "text/event-stream") != null);
    try std.testing.expect(std.mem.indexOf(u8, s1, "\"type\":\"start\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, s1, "\"delta\":{},\"finish_reason\":\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, s1, "event: zinc\ndata: {\"type\":\"title\"") != null);
    try std.testing.expect(std.mem.endsWith(u8, s1, "data: [DONE]\n\n"));

    var c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    var msgs = c.object.get("messages").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), msgs.len);
    try std.testing.expectEqualStrings("hello zebra", msgs[0].object.get("content").?.string);
    try std.testing.expect(c.object.get("title").?.string.len > 0);
    const first = stats(msgs[1]);
    const first_prompt = first.get("prompt_n").?.integer + first.get("cache_n").?.integer;

    // the second turn starts from the first one's state (after the title, too)
    _ = try f.call(f.cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), "{\"content\":\"and again\",\"settings\":{\"thinking\":\"off\"}}");
    c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    msgs = c.object.get("messages").?.array.items;
    try std.testing.expectEqual(@as(usize, 4), msgs.len);
    try std.testing.expect(stats(msgs[3]).get("cache_n").?.integer > first_prompt); // the reply too
    const second_prompt = stats(msgs[3]).get("prompt_n").?.integer + stats(msgs[3]).get("cache_n").?.integer;
    const second_reply = stats(msgs[3]).get("predicted_n").?.integer;
    // the next turn extends the session's own tokens: the last prompt and its reply as
    // generated (the stored ids), not the reply's text encoded again
    _ = try f.call(f.cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), "{\"content\":\"third\",\"settings\":{\"thinking\":\"off\"}}");
    c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    msgs = c.object.get("messages").?.array.items;
    try std.testing.expect(stats(msgs[5]).get("cache_n").?.integer >= second_prompt + second_reply - 1);
    try std.testing.expect(msgs[3].object.get("ids") != null);

    // regenerate replaces the last reply
    _ = try f.call(f.cfg, "POST", try f.path("/zinc/conversations/{s}/regenerate", .{id}), "{\"settings\":{\"thinking\":\"off\"}}");
    c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    try std.testing.expectEqual(@as(usize, 6), c.object.get("messages").?.array.items.len);

    const other = (try f.json("POST", "/zinc/conversations", "{\"title\":\"Groceries\"}")).object.get("id").?.string;
    try std.testing.expectEqual(@as(usize, 2), (try f.json("GET", "/zinc/conversations", "")).array.items.len);
    const hits = (try f.json("GET", "/zinc/conversations?q=ZEBRA", "")).array.items;
    try std.testing.expectEqual(@as(usize, 1), hits.len);
    try std.testing.expectEqualStrings(id, hits[0].object.get("id").?.string);
    try std.testing.expectEqual(@as(usize, 1), (try f.json("GET", "/zinc/conversations?q=grocer", "")).array.items.len);

    _ = try f.json("PATCH", try f.path("/zinc/conversations/{s}", .{id}), "{\"title\":\"Zebra chat\"}");
    const md = try f.call(f.cfg, "GET", try f.path("/zinc/conversations/{s}/export?format=md", .{id}), "");
    try std.testing.expect(std.mem.indexOf(u8, md, "# Zebra chat") != null and std.mem.indexOf(u8, md, "hello zebra") != null);
    const exp = try f.call(f.cfg, "GET", try f.path("/zinc/conversations/{s}/export?format=json", .{id}), "");
    const imported = try f.json("POST", "/zinc/conversations/import", exp[std.mem.indexOf(u8, exp, "\r\n\r\n").? + 4 ..]);
    const copy = try f.json("GET", try f.path("/zinc/conversations/{s}", .{imported.object.get("id").?.string}), "");
    try std.testing.expectEqualStrings("Zebra chat", copy.object.get("title").?.string);
    try std.testing.expectEqual(@as(usize, 6), copy.object.get("messages").?.array.items.len);
    const up = try f.json("POST", "/zinc/conversations/import", "{\"conv\":{\"id\":\"u\",\"name\":\"Up\",\"currNode\":\"b\"},\"messages\":[{\"id\":\"a\",\"role\":\"user\",\"content\":\"q\",\"parent\":null},{\"id\":\"b\",\"role\":\"assistant\",\"content\":\"r\",\"parent\":\"a\"}]}");
    try std.testing.expectEqual(@as(usize, 1), up.object.get("ids").?.array.items.len);

    _ = try f.json("DELETE", try f.path("/zinc/conversations/{s}", .{other}), "");
    try std.testing.expect(std.mem.startsWith(u8, try f.call(f.cfg, "GET", try f.path("/zinc/conversations/{s}", .{other}), ""), "HTTP/1.1 404"));
    try std.testing.expect(std.mem.startsWith(u8, try f.call(f.cfg, "GET", "/zinc/conversations/..%2fx", ""), "HTTP/1.1 404"));
}

/// Waits until `v` reaches `want`, polling, for at most `ms` (generous: loaded machines).
fn waitFor(v: *std.atomic.Value(u8), want: u8, ms: u64) !void {
    var waited: u64 = 0;
    while (v.load(.acquire) < want) : (waited += 1) {
        if (waited >= ms) return error.Timeout;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
}

/// After a token: until the reader stops (`seen` 2), or the ticket's tokens are taken and the
/// reader has had nothing new for 300 ms (the token made no delta). At most 30 s.
fn settle(seen: *std.atomic.Value(u8), got: *std.atomic.Value(usize), t: *@import("lane.zig").Ticket) void {
    var last = got.load(.acquire);
    var quiet: u64 = 0;
    for (0..30_000) |_| {
        if (seen.load(.acquire) >= 2) return;
        t.take();
        const pending = t.out.items.len;
        t.lock.unlock();
        const n = got.load(.acquire);
        quiet = if (n != last or pending > 0) 0 else quiet + 1;
        last = n;
        if (quiet >= 300) return;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
}

test "conversations over HTTP: a client that leaves does not stop the turn; reattach; stop" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    // with the scheduler, whose hold freezes the turn while the test looks at it
    const gpa = std.testing.allocator;
    var sl = try Slots.init(gpa, &f.model, .{ .max_context = 1 << 20 }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const sched = try Scheduler.create(gpa, std.testing.io, &sl, .{ .chunk = 64 });
    defer sched.destroy();
    try sched.start();
    var cfg = f.cfg;
    cfg.loaded_model = null;
    cfg.slots = &sl;
    cfg.scheduler = sched;
    cfg.max_tokens = 100_000;
    const id = (try f.json("POST", "/zinc/conversations", "{\"title\":\"t\"}")).object.get("id").?.string;
    const a = f.arena.allocator();

    // the first client reads the start and hangs up; the turn goes on (held until the
    // second client is attached)
    sched.hold.store(true, .release);
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    const body = "{\"content\":\"tell me everything\",\"settings\":{\"thinking\":\"off\",\"seed\":1}}"; // the same reply every run
    try http.writeAll(fds[1], try std.fmt.allocPrint(a, "POST /zinc/conversations/{s}/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ id, body.len, body }));
    const turn = try std.Thread.spawn(.{}, http.testConnection, .{ std.testing.allocator, cfg, fds[0] });
    var buf: [256]u8 = undefined;
    _ = libc.read(fds[1], &buf, buf.len);
    _ = libc.close(fds[1]);
    while (!live.running(id)) std.Thread.yield() catch {};

    // a second client reattaches: everything from the start, then on; it shows as streaming,
    // and /stop after the first delta ends it with the reply so far stored. The scheduler stays
    // held: this thread steps it a tick at a time, so the turn cannot end before the stop.
    const Second = struct {
        fn run(fx: *Fixture, c2: http.ServerConfig, conv: []const u8, out: *std.ArrayList(u8), streaming: *bool, seen: *std.atomic.Value(u8), got: *std.atomic.Value(usize)) void {
            var p: [2]libc.fd_t = undefined;
            _ = libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &p);
            var rb: [256]u8 = undefined;
            const req = std.fmt.bufPrint(&rb, "GET /zinc/conversations/{s}/stream HTTP/1.1\r\nHost: localhost\r\n\r\n", .{conv}) catch return;
            http.writeAll(p[1], req) catch return;
            const t = std.Thread.spawn(.{}, http.testConnection, .{ std.testing.allocator, c2, p[0] }) catch return;
            defer t.join();
            defer _ = libc.close(p[1]);
            var b: [4096]u8 = undefined;
            while (true) {
                const n = libc.read(p[1], &b, b.len);
                if (n <= 0) break;
                out.appendSlice(std.testing.allocator, b[0..@intCast(n)]) catch break;
                got.store(out.items.len, .release);
                if (seen.load(.acquire) == 0) seen.store(1, .release); // attached
                if (seen.load(.acquire) == 1 and std.mem.indexOf(u8, out.items, "\"delta\":{\"") != null) {
                    const g = fx.json("GET", fx.path("/zinc/conversations/{s}", .{conv}) catch return, "") catch return;
                    const ms = g.object.get("messages").?.array.items;
                    streaming.* = ms[ms.len - 1].object.get("streaming").?.bool;
                    _ = live.stop(conv);
                    seen.store(2, .release); // stopped
                }
            }
        }
    };
    var again: std.ArrayList(u8) = .empty;
    defer again.deinit(std.testing.allocator);
    var was_streaming = false;
    var seen: std.atomic.Value(u8) = .init(0);
    var got: std.atomic.Value(usize) = .init(0);
    const second = try std.Thread.spawn(.{}, Second.run, .{ &f, cfg, id, &again, &was_streaming, &seen, &got });
    var sjoined = false;
    var tjoined = false;
    defer if (!tjoined) {
        sched.hold.store(false, .release);
        second.join();
        turn.join();
    };
    try waitFor(&seen, 1, 60_000);
    var made: usize = 0;
    var had = false;
    while (seen.load(.acquire) < 2) {
        sched.pause();
        _ = sched.tick();
        const t: ?*@import("lane.zig").Ticket = if (sched.active.items.len > 0) sched.active.items[0] else null;
        const now = if (t) |x| x.produced else made;
        sched.unpause();
        if (t != null) had = true else if (had) break; // ended unstopped: the checks below fail
        if (now > made) settle(&seen, &got, t.?); // let the reader see this token before the next
        made = now;
    }
    sched.hold.store(false, .release);
    second.join();
    sjoined = true;
    turn.join();
    tjoined = true;
    try std.testing.expect(was_streaming);
    try std.testing.expect(std.mem.indexOf(u8, again.items, "\"type\":\"start\"") != null);
    try std.testing.expect(std.mem.endsWith(u8, again.items, "data: [DONE]\n\n"));
    try std.testing.expect(std.mem.indexOf(u8, again.items, "\"timings\":{\"prompt_n\"") != null);

    const c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    const msgs = c.object.get("messages").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), msgs.len);
    try std.testing.expect(msgs[1].object.get("streaming") == null);
    try std.testing.expect(stats(msgs[1]).get("stopped").?.bool);
    const said = msgs[1].object.get("content").?.string.len + (if (msgs[1].object.get("reasoning")) |r| r.string.len else 0);
    try std.testing.expect(said > 0);
    try std.testing.expect(std.mem.startsWith(u8, try f.call(cfg, "GET", try f.path("/zinc/conversations/{s}/stream", .{id}), ""), "HTTP/1.1 404"));
}

test "conversations over HTTP: the access rule" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const T = struct { peer: ?@import("access.zig").Peer, key: ?[]const u8, auth: []const u8, want: []const u8 };
    const cases = [_]T{
        .{ .peer = null, .key = null, .auth = "", .want = "HTTP/1.1 200" },
        // a tailnet device chats without the key; history, admin and settings need it
        .{ .peer = .tailscale, .key = "k", .auth = "", .want = "HTTP/1.1 401" },
        .{ .peer = .tailscale, .key = null, .auth = "", .want = "HTTP/1.1 403" },
        .{ .peer = .tailscale, .key = "k", .auth = "x-api-key: k\r\n", .want = "HTTP/1.1 200" },
        .{ .peer = .other, .key = null, .auth = "", .want = "HTTP/1.1 403" },
        .{ .peer = .other, .key = "k", .auth = "", .want = "HTTP/1.1 401" },
        .{ .peer = .other, .key = "k", .auth = "Authorization: Bearer k\r\n", .want = "HTTP/1.1 200" },
    };
    for (cases) |c| for ([_][]const u8{ "/zinc/conversations", "/zinc/admin", "/zinc/settings" }) |p| {
        var cfg = f.cfg;
        cfg.test_peer = c.peer;
        cfg.api_key = c.key;
        const req = try std.fmt.allocPrint(f.arena.allocator(), "GET {s} HTTP/1.1\r\nHost: localhost\r\n{s}\r\n", .{ p, c.auth });
        const r = try hf.exchange(std.testing.allocator, cfg, req);
        defer std.testing.allocator.free(r);
        std.testing.expect(std.mem.startsWith(u8, r, c.want)) catch |e| {
            std.debug.print("{s} {any}: {s}\n", .{ p, c.peer, r });
            return e;
        };
    };
}

test "conversations over HTTP with slots and the scheduler: turns extend, titles evict nothing" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const gpa = std.testing.allocator;
    var sl = try Slots.init(gpa, &f.model, .{ .max_context = 4096 }, 3, std.math.maxInt(usize));
    defer sl.deinit();
    const sched = try Scheduler.create(gpa, std.testing.io, &sl, .{ .chunk = 64 });
    defer sched.destroy();
    try sched.start();
    var cfg = f.cfg;
    cfg.loaded_model = null;
    cfg.slots = &sl;
    cfg.scheduler = sched;
    var ids: [2][]const u8 = undefined;
    for (&ids) |*id| id.* = (try f.json("POST", "/zinc/conversations", "{}")).object.get("id").?.string;
    var first: [2]i64 = undefined;
    for (0..2) |turn| for (ids, 0..) |id, k| {
        const msg = try f.path("{{\"content\":\"turn {d} of {d}\",\"settings\":{{\"thinking\":\"off\"}}}}", .{ turn, k });
        const r = try f.call(cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), msg);
        try std.testing.expect(std.mem.endsWith(u8, r, "data: [DONE]\n\n"));
        if (turn == 0) try std.testing.expect(std.mem.indexOf(u8, r, "\"type\":\"title\"") != null);
        const c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
        const msgs = c.object.get("messages").?.array.items;
        const st = stats(msgs[msgs.len - 1]);
        if (turn == 0) first[k] = st.get("prompt_n").?.integer + st.get("cache_n").?.integer else try std.testing.expect(st.get("cache_n").?.integer > first[k]);
    };
    // a title's state stays in its slot (the conversation goes on in another), demoted so
    // that slot is the next reused: at most one eviction a title, never a conversation
    try std.testing.expect(sl.evictions <= ids.len);
}

test "conversations over HTTP: after a restart the next turn restores the saved state" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const gpa = std.testing.allocator;
    const dir = try f.path("{s}/convcache", .{f.cfg.home.?});
    var cache = @import("../engine/conv_store.zig").Store.init(std.testing.io, gpa, dir, 1, 1 << 40);
    cache.min_tokens = 8;
    var cfg = f.cfg;
    cfg.loaded_model = null;
    const long = "{\"content\":\"" ++ "a long question about zebras and their stripes, a long question about zebras and their stripes, a long question about zebras and their stripes, a long question about zebras and their stripes, a long question about zebras and their stripes, a long question about zebras and their stripes, a long question about zebras and their stripes, a long question about zebras and their stripes, " ++ "\",\"settings\":{\"thinking\":\"off\",\"seed\":3}}";
    const id = (try f.json("POST", "/zinc/conversations", "{}")).object.get("id").?.string;
    {
        var sl = try Slots.init(gpa, &f.model, .{ .max_context = 4096, .conv = &cache }, 1, std.math.maxInt(usize));
        defer sl.deinit();
        cfg.slots = &sl;
        _ = try f.call(cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), long);
        try std.testing.expectEqual(@as(usize, 0), sl.saveAll()); // what serve does at a stop
    }
    // a new process: the stored conversation's next turn reads its state back
    var sl = try Slots.init(gpa, &f.model, .{ .max_context = 4096, .conv = &cache }, 1, std.math.maxInt(usize));
    defer sl.deinit();
    cfg.slots = &sl;
    _ = try f.call(cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), "{\"content\":\"and then?\",\"settings\":{\"thinking\":\"off\"}}");
    const c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    const msgs = c.object.get("messages").?.array.items;
    try std.testing.expectEqual(@as(usize, 4), msgs.len);
    const st = stats(msgs[3]);
    try std.testing.expect(st.get("restored_n").?.integer > 300);
    try std.testing.expect(st.get("cache_n").?.integer >= st.get("restored_n").?.integer);
}

test "conversations over HTTP: a server stop ends a turn at its next token, partial stored" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const shutdown = @import("../sys/shutdown.zig");
    defer shutdown.reset();
    var cfg = f.cfg;
    cfg.max_tokens = 100_000;
    f.session.max_context = 1 << 20;
    const id = (try f.json("POST", "/zinc/conversations", "{}")).object.get("id").?.string;
    const a = f.arena.allocator();
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    const body = "{\"content\":\"tell me everything\",\"settings\":{\"thinking\":\"off\",\"seed\":1}}";
    try http.writeAll(fds[1], try std.fmt.allocPrint(a, "POST /zinc/conversations/{s}/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ id, body.len, body }));
    const Reader = struct {
        fn run(fd: libc.fd_t, out: *std.ArrayList(u8)) void {
            var stopped = false;
            var b: [4096]u8 = undefined;
            while (true) {
                const n = libc.read(fd, &b, b.len);
                if (n <= 0) break;
                out.appendSlice(std.testing.allocator, b[0..@intCast(n)]) catch break;
                if (!stopped and std.mem.indexOf(u8, out.items, "\"delta\":{\"") != null) {
                    stopped = true;
                    shutdown.request();
                }
            }
        }
    };
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(std.testing.allocator);
    const r = try std.Thread.spawn(.{}, Reader.run, .{ fds[1], &got });
    http.testConnection(std.testing.allocator, cfg, fds[0]);
    r.join();
    _ = libc.close(fds[1]);
    shutdown.reset();
    try std.testing.expect(std.mem.endsWith(u8, got.items, "data: [DONE]\n\n"));
    try std.testing.expect(std.mem.indexOf(u8, got.items, "\"type\":\"title\"") == null);
    const c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    const msgs = c.object.get("messages").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), msgs.len);
    try std.testing.expect(stats(msgs[1]).get("stopped").?.bool);
    try std.testing.expect(stats(msgs[1]).get("predicted_n").?.integer > 0);
    try std.testing.expect(msgs[1].object.get("streaming") == null);
}
