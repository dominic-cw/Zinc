//! Each generation's time caps (engine/gen_limit.zig, issue #73): lane.run's checks with a
//! fake scheduler, then every route over HTTP, batched and serial, on a fake clock.
const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const gl = engine.gen_limit;
const lane = @import("lane.zig");
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const Fixture = @import("conv_http_test.zig").Fixture;

var clock: std.atomic.Value(u64) = .init(1000);
var reads: std.atomic.Value(u64) = .init(0);
var step: u64 = 0; // added at each read (the serial test's clock moves by itself)

fn fakeNow() u64 {
    _ = reads.fetchAdd(1, .monotonic);
    return clock.fetchAdd(step, .monotonic);
}

/// Spin until `ok(ctx)`: a loaded machine gets 10 minutes of wall time (a fixed
/// iteration count could expire before the woken thread is even scheduled).
fn until(ctx: anytype, comptime ok: fn (@TypeOf(ctx)) bool) !void {
    const deadline = @import("../sys/os.zig").monoNs() + 600 * std.time.ns_per_s;
    while (@import("../sys/os.zig").monoNs() < deadline) {
        if (ok(ctx)) return;
        std.Io.sleep(testing.io, .fromMicroseconds(100), .awake) catch {};
    }
    return error.Timeout;
}

/// Join `th` with `sched` released, so a failed wait cannot strand the thread on
/// freed state (defer order: this runs before the defers above it).
fn stopAndJoin(sched: *Scheduler, th: std.Thread) void {
    sched.hold.store(false, .release);
    th.join();
}

/// A scheduler this test plays by hand: it keeps the ticket and moves it.
const Fake = struct {
    t: std.atomic.Value(?*lane.Ticket) = .init(null),
    beat: std.atomic.Value(u64) = .init(0),
    queue: lane.Queue = undefined,
    got: usize = 0,
    joined: bool = false, // stop() joined the run thread (join-once)
    produced: usize = 0,
    session: engine.Session = undefined,

    fn submit(ctx: *anyopaque, t: *lane.Ticket) void {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        f.t.store(t, .release);
    }
    fn onToken(f: *Fake, _: u32) anyerror!void {
        f.got += 1;
    }
    fn run(f: *Fake) void {
        f.produced = f.session.generateStream(testing.allocator, &.{ 1, 2, 3 }, 50, null, .{}, f, onToken) catch 0;
    }
    fn start(f: *Fake, lim: gl.Limit) !struct { std.Thread, *lane.Ticket } {
        f.queue = .{ .ctx = f, .submit = submit, .gpa = testing.allocator, .io = testing.io, .beat = &f.beat };
        f.session = engine.Session.front(testing.allocator, undefined, .{ .ctx = &f.queue, .f = lane.run }, 4096);
        f.session.limit = lim;
        const th = try std.Thread.spawn(.{}, run, .{f});
        errdefer f.stop(th); // a failed wait must not strand the thread on this stack frame
        try until(f, struct {
            fn ok(x: *Fake) bool {
                return x.t.load(.acquire) != null;
            }
        }.ok);
        return .{ th, f.t.load(.acquire).? };
    }
    /// End f's reply and join its thread (every exit of a Fake test goes through here).
    fn stop(f: *Fake, th: std.Thread) void {
        if (f.joined) return;
        f.joined = true;
        if (f.t.load(.acquire)) |tk| end(tk);
        th.join();
    }
};

/// lane.run has read the clock thrice since (a whole poll saw what came before), or cut `t`.
fn polled(t: *lane.Ticket) !void {
    const W = struct { r0: u64, t: *lane.Ticket };
    try until(W{ .r0 = reads.load(.acquire), .t = t }, struct {
        fn ok(w: W) bool {
            return reads.load(.acquire) >= w.r0 + 3 or cancelled(w.t);
        }
    }.ok);
}

fn ping(t: *lane.Ticket) !void {
    t.take();
    t.pings += 1;
    t.lock.unlock();
    try until(t, struct {
        fn ok(x: *lane.Ticket) bool {
            x.take();
            defer x.lock.unlock();
            return x.pings == 0;
        }
    }.ok);
}

fn give(t: *lane.Ticket, ids: []const u32) !void {
    t.take();
    defer t.lock.unlock();
    try t.out.appendSlice(testing.allocator, ids);
}

fn end(t: *lane.Ticket) void {
    t.take();
    t.done = true;
    t.lock.unlock();
}

fn cancelled(t: *lane.Ticket) bool {
    return t.cancel.load(.acquire);
}

fn useFakeClock() *const fn () u64 {
    const saved = gl.now;
    gl.now = fakeNow;
    step = 0;
    return saved;
}

test "gen limit: a prompt that prefills slowly, chunk by chunk, is not idle" {
    const saved = useFakeClock();
    defer gl.now = saved;
    var f: Fake = .{};
    const th, const t = try f.start(.{ .idle_ns = 100 });
    defer f.stop(th);
    for (0..6) |_| { // 540 ns in all, never 100 without a chunk
        _ = clock.fetchAdd(90, .monotonic);
        try polled(t);
        try ping(t);
    }
    try give(t, &.{ 7, 8 });
    try polled(t);
    try testing.expect(!cancelled(t));
    f.stop(th);
    try testing.expectEqual(@as(usize, 2), f.produced);
    try testing.expect(!f.session.truncated and f.session.limit.cut == null);
}

test "gen limit: another request's progress (the beat) is not idle" {
    const saved = useFakeClock();
    defer gl.now = saved;
    var f: Fake = .{};
    const th, const t = try f.start(.{ .idle_ns = 100 });
    defer f.stop(th);
    for (0..6) |_| {
        _ = clock.fetchAdd(90, .monotonic);
        try polled(t);
        _ = f.beat.fetchAdd(1, .monotonic);
        try polled(t);
    }
    try testing.expect(!cancelled(t));
    f.stop(th);
    try testing.expect(!f.session.truncated and f.session.limit.cut == null);
}

// (e-pause-3) A paused reply: the scheduler keeps pinging it (keep-alives) while a peer
// progresses. Its own pings must not touch the idle clock; only the peer's beat (or its
// own tokens) does. So beside a progressing peer it is never cut past --gen-idle, and
// once nothing progresses anywhere it still cuts, cleanly.
test "gen limit: a paused request's keep-alives are not idle progress, the peer's beat is" {
    const saved = useFakeClock();
    defer gl.now = saved;
    var f: Fake = .{};
    const th, const t = try f.start(.{ .idle_ns = 100 });
    defer f.stop(th);
    try give(t, &.{ 7, 8 }); // output started; now it pauses
    try polled(t);
    for (0..6) |_| { // long past idle from its last token: pings beside a progressing peer
        _ = clock.fetchAdd(90, .monotonic);
        try polled(t);
        try ping(t); // keep-alive out (must not touch)
        _ = f.beat.fetchAdd(1, .monotonic); // the peer's round (the only touch)
        try polled(t);
    }
    const held_alive = !cancelled(t); // not cut while paused beside a progressing peer
    // nothing progresses anywhere now: pings alone must not hold it alive.
    _ = clock.fetchAdd(150, .monotonic);
    try polled(t);
    try testing.expect(cancelled(t));
    try ping(t);
    _ = f.beat.fetchAdd(1, .monotonic);
    try polled(t);
    try testing.expect(cancelled(t));
    f.stop(th);
    try testing.expect(held_alive);
    try testing.expectEqual(@as(usize, 2), f.produced);
    try testing.expect(f.session.truncated and f.session.limit.cut == .idle);
}

// (e-pause-3, review r-pause-3) A reply that already produced output and then pauses:
// its own keep-alive pings alone must NOT reset --gen-idle (the peer beat masked this
// in the test above). No beat at all here: ping-only must still cut past the cap.
test "gen limit: a paused reply's own keep-alives alone are not progress (no peer beat)" {
    const saved = useFakeClock();
    defer gl.now = saved;
    var f: Fake = .{};
    const th, const t = try f.start(.{ .idle_ns = 100 });
    defer f.stop(th);
    try give(t, &.{ 7, 8 }); // output started; now it pauses
    try polled(t);
    for (0..6) |_| { // long past idle from its last token, pings only, no beat
        _ = clock.fetchAdd(90, .monotonic);
        try polled(t);
        try ping(t);
        try polled(t);
    }
    const was_cut = cancelled(t); // pings alone held nothing alive
    f.stop(th);
    try testing.expect(was_cut);
    try testing.expectEqual(@as(usize, 2), f.produced);
    try testing.expect(f.session.truncated and f.session.limit.cut == .idle);
}

test "gen limit: no progress past the idle cap ends the reply as at max_tokens" {
    const saved = useFakeClock();
    defer gl.now = saved;
    var f: Fake = .{};
    const th, const t = try f.start(.{ .idle_ns = 100 });
    defer f.stop(th);
    try give(t, &.{7});
    try polled(t);
    _ = clock.fetchAdd(150, .monotonic);
    try until(t, cancelled);
    f.stop(th);
    try testing.expectEqual(@as(usize, 1), f.produced);
    try testing.expect(f.session.truncated and f.session.limit.cut == .idle);
}

test "gen limit: steady progress past the wall cap ends the reply" {
    const saved = useFakeClock();
    defer gl.now = saved;
    var f: Fake = .{};
    const th, const t = try f.start(.{ .max_ns = 300 });
    defer f.stop(th);
    var steps: usize = 0;
    while (!cancelled(t)) : (steps += 1) {
        try testing.expect(steps < 10);
        _ = clock.fetchAdd(90, .monotonic);
        try give(t, &.{1});
        try polled(t);
    }
    try testing.expect(steps >= 3); // not before 300 ns after the first token
    f.stop(th);
    try testing.expect(f.session.truncated and f.session.limit.cut == .wall);
}

test "gen limit: a long prefill past the wall cap is not cut (the wall counts from the first token)" {
    const saved = useFakeClock();
    defer gl.now = saved;
    var f: Fake = .{};
    const th, const t = try f.start(.{ .max_ns = 300, .idle_ns = 200 });
    defer f.stop(th);
    for (0..8) |_| { // 8 prefill chunks, 90 ns apart: 720 ns, past the wall, never idle
        _ = clock.fetchAdd(90, .monotonic);
        try ping(t);
        try polled(t);
        try testing.expect(!cancelled(t));
    }
    try give(t, &.{1});
    try polled(t);
    try testing.expect(!cancelled(t));
    f.stop(th);
    try testing.expect(f.session.limit.cut == null);
}

const Call = struct {
    cfg: http.ServerConfig,
    req: []const u8,
    out: []u8 = &.{},
    done: std.atomic.Value(bool) = .init(false),
    fn run(c: *Call) void {
        c.out = hf.exchange(testing.allocator, c.cfg, c.req) catch &.{};
        c.done.store(true, .release);
    }
};

fn post(a: std.mem.Allocator, target: []const u8, body: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ target, body.len, body });
}

fn has(out: []const u8, s: []const u8) bool {
    return std.mem.indexOf(u8, out, s) != null;
}

test "gen limit: every route, batched: a stalled model ends the reply cleanly, finish length" {
    const saved = useFakeClock();
    defer gl.now = saved;
    var fx: Fixture = undefined;
    try fx.init();
    defer fx.deinit();
    const gpa = testing.allocator;
    var sl = try Slots.init(gpa, &fx.model, .{ .max_context = 4096 }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const sched = try Scheduler.create(gpa, testing.io, &sl, .{ .chunk = 64 });
    defer sched.destroy();
    try sched.start();
    var cfg = fx.cfg;
    cfg.loaded_model = null;
    cfg.slots = &sl;
    cfg.scheduler = sched;
    cfg.max_tokens = 64;
    cfg.gen_limit = .{ .idle_ns = 100 };
    const a = fx.arena.allocator();
    const id = (try fx.json("POST", "/zinc/conversations", "{}")).object.get("id").?.string;
    const msg = "{\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]";
    const resp = "{\"max_output_tokens\":64,\"input\":\"abc\"";
    const Case = struct { target: []const u8, body: []const u8, want: []const []const u8 };
    const cases = [_]Case{
        .{ .target = "/v1/chat/completions", .body = msg ++ "}", .want = &.{ "\"finish_reason\":\"length\"", "\"completion_tokens\":0" } },
        .{ .target = "/v1/chat/completions", .body = msg ++ ",\"stream\":true,\"stream_options\":{\"include_usage\":true}}", .want = &.{ "\"finish_reason\":\"length\"", "\"completion_tokens\":0", "data: [DONE]" } },
        .{ .target = "/v1/messages", .body = msg ++ "}", .want = &.{ "\"stop_reason\":\"max_tokens\"", "\"output_tokens\":0" } },
        .{ .target = "/v1/messages", .body = msg ++ ",\"stream\":true}", .want = &.{ "\"stop_reason\":\"max_tokens\"", "\"output_tokens\":0", "event: message_stop" } },
        .{ .target = "/v1/responses", .body = resp ++ "}", .want = &.{ "\"status\":\"incomplete\"", "\"output_tokens\":0" } },
        .{ .target = "/v1/responses", .body = resp ++ ",\"stream\":true}", .want = &.{ "event: response.incomplete", "\"output_tokens\":0" } },
        .{ .target = try fx.path("/zinc/conversations/{s}/messages", .{id}), .body = "{\"content\":\"abc\",\"settings\":{\"thinking\":\"off\",\"max_tokens\":64}}", .want = &.{ "\"finish_reason\":\"length\"", "data: [DONE]" } },
    };
    for (cases) |c| {
        sched.hold.store(true, .release);
        var call: Call = .{ .cfg = cfg, .req = try post(a, c.target, c.body) };
        const th = try std.Thread.spawn(.{}, Call.run, .{&call});
        var joined = false;
        defer if (!joined) stopAndJoin(sched, th);
        try until(sched, struct {
            fn ok(s: *Scheduler) bool {
                return s.waiting() == 1;
            }
        }.ok);
        _ = clock.fetchAdd(150, .monotonic); // no beat while held: idle
        try until(sched, struct {
            fn ok(s: *Scheduler) bool {
                while (!s.lock.tryLock()) std.atomic.spinLoopHint();
                defer s.lock.unlock();
                return s.incoming.items[0].cancel.load(.acquire);
            }
        }.ok);
        sched.hold.store(false, .release);
        th.join();
        joined = true;
        defer gpa.free(call.out);
        try testing.expectStringStartsWith(call.out, "HTTP/1.1 200");
        for (c.want) |w| testing.expect(has(call.out, w)) catch |e| {
            std.debug.print("{s}: no {s} in\n{s}\n", .{ c.target, w, call.out });
            return e;
        };
    }
    // the conversation keeps the cut reply as cut
    const conv = try fx.json("GET", try fx.path("/zinc/conversations/{s}", .{id}), "");
    const msgs = conv.object.get("messages").?.array.items;
    try testing.expect(@import("conv_http_test.zig").stats(msgs[msgs.len - 1]).get("truncated").?.bool);
}

test "gen limit: serial serving cuts between tokens, past the wall cap" {
    const saved = useFakeClock();
    defer gl.now = saved;
    defer step = 0;
    const alloc = testing.allocator;
    var tok = try @import("http_sched_test.zig").tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    session.max_context = 4096;
    var ids: [318]u32 = undefined;
    session.output = try engine.RestrictedOutput.init(alloc, @import("kv_budget_sched_test.zig").noEnd(&ids));
    defer alloc.free(session.output.?.logits);
    var a = std.heap.ArenaAllocator.init(alloc);
    defer a.deinit();
    const req = try post(a.allocator(), "/v1/chat/completions", "{\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}");
    for ([_]u64{ 0, 5 }, [_]usize{ 64, 2 }) |cap, want| { // off: the whole 64; on: cut
        step = 1; // every read is a nanosecond on: begin, the prefill, then two a token
        const cfg: http.ServerConfig = .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = 64, .default_sample = .{ .temperature = 0, .given = 1 }, .gen_limit = .{ .max_ns = cap } };
        const out = try hf.exchange(alloc, cfg, req);
        defer alloc.free(out);
        try testing.expect(has(out, "\"finish_reason\":\"length\""));
        const at = std.mem.indexOf(u8, out, "\"completion_tokens\":") orelse return error.NoUsage;
        var it = std.mem.tokenizeAny(u8, out[at + "\"completion_tokens\":".len ..], ",}");
        const n = try std.fmt.parseInt(usize, it.next().?, 10);
        // on: the wall clock starts at the first token (two clock reads a token after it), so a
        // 5 ns cap ends the reply a few tokens in, never at its 64
        if (cap == 0) try testing.expectEqual(want, n) else try testing.expect(n >= 2 and n <= 5);
    }
}

test "gen limit: the tool loop's step is cut too, and the turn ends there" {
    const saved = useFakeClock();
    defer gl.now = saved;
    step = 1;
    defer step = 0;
    const alloc = testing.allocator;
    const at = @import("agent_test.zig");
    const tools = @import("../tools/tools.zig");
    var tok = try @import("../tok/grammar_fixture.zig").tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var rt: tools.Runtime = .{ .reg = .{ .gpa = alloc }, .max_steps = 3 };
    defer rt.reg.deinit();
    try at.registry(&rt.reg);
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    var log: at.Log = .{};
    defer log.log.deinit(alloc);
    const cfg: http.ServerConfig = .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = 400, .tools = &rt, .gen_limit = .{ .max_ns = 5 } };
    var o = try @import("agent.zig").chatTurn(alloc, cfg, .{ .body = at.body, .conversation = "t-1", .mode = .harness }, log.sink());
    defer o.deinit();
    try testing.expect(o.truncated);
    try testing.expectEqual(@as(usize, 1), o.gens.len); // no tool ran, no second step
    try testing.expect(o.gens[0].produced <= 3);
    // the call the cut left open is not in the ids (a stored reply would replay it)
    try testing.expect(std.mem.indexOfScalar(u32, o.ids[o.gens[0].prompt..], tok.special_to_id.get("<tool_call>").?) == null);
}

test "gen limit: a reply decoding on the scheduler is cut mid-way, and its stream ends cleanly" {
    const saved = useFakeClock();
    defer gl.now = saved;
    const alloc = testing.allocator;
    var tok = try @import("http_sched_test.zig").tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var ids: [318]u32 = undefined;
    const out = try engine.RestrictedOutput.init(alloc, @import("kv_budget_sched_test.zig").noEnd(&ids));
    defer alloc.free(out.logits);
    var sl = try Slots.init(alloc, &model, .{ .max_context = 4096, .output = out }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const sched = try Scheduler.create(alloc, testing.io, &sl, .{ .chunk = 64 });
    defer sched.destroy();
    try sched.start();
    sched.hold.store(true, .release); // stepped here
    defer sched.hold.store(false, .release);
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &sl, .scheduler = sched, .tokenizer = &tok, .max_tokens = 200, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000, .gen_limit = .{ .max_ns = 1000 } };
    var a = std.heap.ArenaAllocator.init(alloc);
    defer a.deinit();
    var call: Call = .{ .cfg = cfg, .req = try post(a.allocator(), "/v1/chat/completions", "{\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}") };
    const th = try std.Thread.spawn(.{}, Call.run, .{&call});
    var joined = false;
    defer if (!joined) stopAndJoin(sched, th);
    try until(sched, struct {
        fn ok(x: *Scheduler) bool {
            return x.waiting() == 1;
        }
    }.ok);
    var t: ?*lane.Ticket = null;
    for (0..10_000) |_| { // a few tokens out
        sched.pause();
        _ = sched.tick();
        if (sched.active.items.len > 0) t = sched.active.items[0];
        const made = if (t) |x| x.produced else 0;
        sched.unpause();
        if (made >= 5) break;
    } else return error.Timeout;
    // The ticket is cut only when a tick runs lane.run's limit check, which the
    // connection thread polls between tokens: tick until the reply is done. (Not
    // until t.cancel: the ticket is on that thread's stack, gone once it is cut.) The clock
    // passes the cap at each: the cap counts from when that thread takes the first token,
    // which may be only now.
    {
        const deadline = @import("../sys/os.zig").monoNs() + 600 * std.time.ns_per_s;
        while (!call.done.load(.acquire)) {
            if (@import("../sys/os.zig").monoNs() > deadline) return error.Timeout;
            _ = clock.fetchAdd(5000, .monotonic);
            sched.pause();
            _ = sched.tick();
            sched.unpause();
            std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
    th.join();
    joined = true;
    defer alloc.free(call.out);
    try testing.expect(has(call.out, "\"finish_reason\":\"length\"") and has(call.out, "data: [DONE]"));
    const at = std.mem.indexOf(u8, call.out, "\"completion_tokens\":") orelse return error.NoUsage;
    var it = std.mem.tokenizeAny(u8, call.out[at + "\"completion_tokens\":".len ..], ",}");
    const n = try std.fmt.parseInt(usize, it.next().?, 10);
    try testing.expect(n >= 5 and n < 200);
}
