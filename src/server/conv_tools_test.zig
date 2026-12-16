//! A stored conversation turn through zn's tool loop on the tiny model: a built-in call
//! (a stub web_search) is stored as the reply's step, with its result, and the next turn
//! sends the call and the result again, reusing the turn's tokens.
const std = @import("std");
const testing = std.testing;
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const cs = @import("conv_store.zig");
const engine = @import("../engine/model.zig");
const fixture = @import("../tok/grammar_fixture.zig");
const tools = @import("../tools/tools.zig");
const conv_tools = @import("conv_tools.zig");
const conv_ids = @import("conv_ids.zig");

const Web = struct {
    fn call(_: *const tools.tool.Tool, c: *tools.tool.Ctx, args: std.json.ObjectMap) anyerror!tools.tool.Result {
        return .{ .text = try std.fmt.allocPrint(c.arena, "[{d}] zebras have stripes ({s})", .{ c.first_source, tools.tool.str(args, "query") orelse "?" }), .summary = "Found 1 page" };
    }
};

fn post(a: std.mem.Allocator, cfg: http.ServerConfig, path: []const u8, body: []const u8) ![]const u8 {
    const req = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ path, body.len, body });
    const r = try hf.exchange(testing.allocator, cfg, req);
    defer testing.allocator.free(r);
    return a.dupe(u8, r);
}

/// Where a stored reply's ids end in the session's tokens `h` (whole after its turn, or after
/// a prime): how much of the history the next turn can reuse through that reply.
fn keptEnd(a: std.mem.Allocator, h: []const u32, reply: std.json.ObjectMap) !usize {
    const ids = conv_ids.decode(a, cs.str(reply, "ids") orelse return error.NoIds) orelse return error.NoIds;
    return (std.mem.indexOf(u32, h, ids) orelse return error.ReplyNotInSession) + ids.len;
}

test "conversation turns with tools: the step is stored and sent again next turn" {
    const gpa = testing.allocator;
    try http.ignoreSigpipe(null);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tok = try fixture.tokenizer(gpa);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    session.max_context = 8192;
    var rt: tools.Runtime = .{ .reg = .{ .gpa = gpa }, .max_steps = 2 };
    defer rt.reg.deinit();
    try rt.reg.add(.{ .name = "web_search", .description = "Search the web", .schema = "{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"enum\":[\"zebra\"]}},\"required\":[\"query\"]}", .verb = "Searching", .subject = "query", .untrusted = true, .call = Web.call });
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var store: cs.Store = .{ .io = testing.io, .dir = try std.fmt.allocPrint(a, "{s}/.zinc/conversations", .{home}) };
    // 400: the tiny model's path through a forced call depends on the prompt's text
    // (the system prompt grew it; the /v1 loop tests got the same raise)
    const cfg: http.ServerConfig = .{ .io = testing.io, .loaded_model = &session, .tokenizer = &tok, .max_tokens = 400, .read_timeout_ms = 5000, .conv_store = &store, .home = home, .tools = &rt };

    const id = try store.create(a, ""); // untitled: the title and the prefix prime run
    const path = try std.fmt.allocPrint(a, "/zinc/conversations/{s}/messages", .{id});
    const first = try post(a, cfg, path, "{\"content\":\"hi\",\"settings\":{\"thinking\":\"off\",\"seed\":3,\"temperature\":0,\"tool_choice\":\"required\"}}");
    try testing.expect(std.mem.indexOf(u8, first, "event: zinc\ndata: {\"type\":\"tool_start\"") != null);
    try testing.expect(std.mem.endsWith(u8, first, "data: [DONE]\n\n"));
    var c = try store.load(gpa, id);
    defer c.deinit();
    const reply = c.msgs.items[1].object;
    const step = reply.get("tools").?.array.items[0].object;
    try testing.expectEqualStrings("web_search", cs.str(step, "name").?);
    try testing.expect(std.mem.indexOf(u8, cs.str(step, "text").?, "zebras have stripes") != null);
    try testing.expect(reply.get("tainted").?.bool);
    try testing.expectEqualStrings("steps", cs.str(reply, "ids_span").?); // replies + tool turns
    // content_parts are stored, aligned, and join to today's content
    if (reply.get("content_parts")) |cp| {
        try testing.expect(cp == .array and cp.array.items.len >= 2);
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(gpa);
        for (cp.array.items) |p| try joined.appendSlice(gpa, p.string);
        try testing.expectEqualStrings(cs.str(reply, "content").?, joined.items);
    } else return error.MissingContentParts;
    try testing.expect(std.mem.indexOf(u8, first, "\"type\":\"text_round\"") != null);
    try testing.expect(std.mem.indexOf(u8, first, "\"type\":\"reasoning_round\"") != null);

    // the next turn with tools reuses the last prompt + reply, tool turns included: all that
    // turn 1 processed but a call its last reply left open, which the stored ids leave out
    // (loop.beforeCalls: no call is replayed unanswered). Whether the tiny model opens one
    // follows the prompt, which names the conversation's start to the minute (the runtime
    // block), so what was left out is measured (where the stored ids end in the session)
    const s1 = reply.get("stats").?.object;
    const all1 = s1.get("cache_n").?.integer + s1.get("prompt_n").?.integer + s1.get("predicted_n").?.integer;
    const dropped = @max(0, all1 - @as(i64, @intCast(try keptEnd(a, session.history.items, reply))));
    try testing.expect(dropped < s1.get("predicted_n").?.integer); // only generated tokens
    _ = try post(a, cfg, path, "{\"content\":\"more\",\"settings\":{\"thinking\":\"off\",\"tool_choice\":\"none\"}}");
    var c2 = try store.load(gpa, id);
    defer c2.deinit();
    const s2 = c2.msgs.items[3].object.get("stats").?.object;
    try testing.expect(s2.get("cache_n").?.integer >= all1 - 1 - dropped);

    // tools off for the next turn: its prompt still holds the call and its result
    _ = try post(a, cfg, path, "{\"content\":\"and?\",\"settings\":{\"thinking\":\"off\",\"tools\":false}}");
    const shown = try tok.decode(gpa, session.history.items);
    defer gpa.free(shown);
    try testing.expect(std.mem.indexOf(u8, shown, "zebras have stripes") != null);
    try testing.expect(std.mem.indexOf(u8, shown, "web_search") != null);
    var d = try store.load(gpa, id);
    defer d.deinit();
    try testing.expectEqual(@as(usize, 6), d.msgs.items.len);
}

test "conversation turns with tools: a reply that left a call open is reused next turn too" {
    // A turn whose last reply opened a call and was cut there keeps ids up to the call
    // (loop.beforeCalls), but the session processed the call: its state is no prefix of the
    // next prompt. On a titled conversation (no title, so no prime after it) the next turn
    // reused only the last step's prompt and prefilled the reply again (conv_turn primes it
    // back now). The ending is forced: thinking is over its budget at once (the bridge and
    // </think> go in, think_budget), then the required call, whose tag the grammar forces as
    // the control token, and a long forced argument keeps it open past max_tokens.
    const gpa = testing.allocator;
    try http.ignoreSigpipe(null);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tok = try fixture.tokenizer(gpa);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    session.max_context = 8192;
    var rt: tools.Runtime = .{ .reg = .{ .gpa = gpa }, .max_steps = 2 };
    defer rt.reg.deinit();
    const long = comptime blk: {
        var b: [7 * 80]u8 = undefined;
        for (0..80) |i| @memcpy(b[i * 7 ..][0..7], "zebras ");
        const out = b;
        break :blk &out;
    };
    try rt.reg.add(.{ .name = "web_search", .description = "Search the web", .schema = "{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"enum\":[\"" ++ long ++ "\"]}},\"required\":[\"query\"]}", .verb = "Searching", .subject = "query", .untrusted = true, .call = Web.call });
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    // no clock in the prompt (the system prompt off: no runtime block), so every run is the same
    try tmp.dir.createDirPath(testing.io, ".zinc");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = ".zinc/settings.json", .data = "{\"prompt\":{\"enabled\":false}}" });
    var store: cs.Store = .{ .io = testing.io, .dir = try std.fmt.allocPrint(a, "{s}/.zinc/conversations", .{home}) };
    const cfg: http.ServerConfig = .{ .io = testing.io, .loaded_model = &session, .tokenizer = &tok, .max_tokens = 400, .read_timeout_ms = 5000, .conv_store = &store, .home = home, .tools = &rt };
    const id = try store.create(a, "t"); // titled: no title job, no prime after it
    const path = try std.fmt.allocPrint(a, "/zinc/conversations/{s}/messages", .{id});
    // max_tokens at most twice (bridge + 2) leaves thinking no token (think_budget.thinkLimit);
    // the bridge and </think> take bridge + 1, and the call has 40 of its hundreds of tokens,
    // which the session takes in but for the last run (constrained.run feeds runs of 16)
    const bridge = (try tok.encode(a, @import("../engine/think_budget.zig").bridge_text)).len;
    try testing.expect(bridge >= 40); // so bridge + 41 is at most twice (bridge + 2)
    const body = try std.fmt.allocPrint(a, "{{\"content\":\"hi\",\"settings\":{{\"thinking\":\"low\",\"seed\":3,\"temperature\":0,\"tool_choice\":\"required\",\"max_tokens\":{d}}}}}", .{bridge + 41});
    try testing.expect(std.mem.endsWith(u8, try post(a, cfg, path, body), "data: [DONE]\n\n"));
    var c = try store.load(gpa, id);
    defer c.deinit();
    const reply = c.msgs.items[1].object;
    const s1 = reply.get("stats").?.object;
    const ids1 = conv_ids.decode(a, cs.str(reply, "ids") orelse "") orelse &.{};
    // the forced ending: cut inside the call, which never ran; its dropped-call error
    // rides the stored ids (tool_fail), so kept ids can outnumber generated ones
    try testing.expect(s1.get("truncated").?.bool);
    try testing.expect(reply.get("tools") == null);
    try testing.expect(std.mem.indexOfScalar(u32, ids1, tok.special_to_id.get("<tool_call>").?) == null);
    const kept = try keptEnd(a, session.history.items, reply);
    _ = try post(a, cfg, path, "{\"content\":\"more\",\"settings\":{\"thinking\":\"low\",\"max_tokens\":4,\"tool_choice\":\"none\"}}");
    var c2 = try store.load(gpa, id);
    defer c2.deinit();
    const s2 = c2.msgs.items[3].object.get("stats").?.object;
    // the reply is reused too, up to the open call (before: only the step's prompt)
    try testing.expect(s2.get("cache_n").?.integer >= kept);
}

const Calc = struct {
    fn call(_: *const tools.tool.Tool, c: *tools.tool.Ctx, _: std.json.ObjectMap) anyerror!tools.tool.Result {
        return .{ .text = try c.arena.dupe(u8, "4"), .summary = "Added" };
    }
};

test "conversation turns: settings.project_instructions starts the turn tainted" {
    const gpa = testing.allocator;
    try http.ignoreSigpipe(null);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tok = try fixture.tokenizer(gpa);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    session.max_context = 8192;
    var rt: tools.Runtime = .{ .reg = .{ .gpa = gpa }, .max_steps = 2 };
    defer rt.reg.deinit();
    // a trusted tool only: nothing but the setting can taint these turns
    try rt.reg.add(.{ .name = "calc", .description = "Add", .schema = "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\",\"enum\":[\"a\"]}},\"required\":[\"x\"]}", .verb = "Adding", .subject = "x", .call = Calc.call });
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var store: cs.Store = .{ .io = testing.io, .dir = try std.fmt.allocPrint(a, "{s}/.zinc/conversations", .{home}) };
    const cfg: http.ServerConfig = .{ .io = testing.io, .loaded_model = &session, .tokenizer = &tok, .max_tokens = 400, .read_timeout_ms = 5000, .conv_store = &store, .home = home, .tools = &rt };
    for ([_]bool{ false, true }) |flag| {
        const id = try store.create(a, "t");
        const path = try std.fmt.allocPrint(a, "/zinc/conversations/{s}/messages", .{id});
        const body = try std.fmt.allocPrint(a, "{{\"content\":\"hi\",\"settings\":{{\"instructions\":\"Use tabs.\",\"project_instructions\":{s},\"thinking\":\"off\",\"seed\":3,\"max_tokens\":8,\"tool_choice\":\"none\"}}}}", .{if (flag) "true" else "false"});
        const r = try post(a, cfg, path, body);
        try testing.expect(std.mem.endsWith(u8, r, "data: [DONE]\n\n"));
        var c = try store.load(gpa, id);
        defer c.deinit();
        const reply = c.msgs.items[1].object;
        const tainted = if (reply.get("tainted")) |v| v.bool else false;
        try testing.expectEqual(flag, tainted);
    }
}

const live = @import("conv_live.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const approvals = @import("../tools/approvals.zig");

/// A conversation with tools on the tiny model (conversation turns are harness turns).
const Conv = struct {
    arena: std.heap.ArenaAllocator,
    tok: @import("../tok/bpe.zig").Tokenizer,
    ckpt: engine.Checkpoint,
    model: engine.Model,
    session: engine.Session,
    rt: tools.Runtime,
    tmp: std.testing.TmpDir,
    store: cs.Store,
    cfg: http.ServerConfig,
    id: []const u8,
    path: []const u8,

    fn init(c: *Conv, max_steps: usize) !void {
        const gpa = testing.allocator;
        try http.ignoreSigpipe(null);
        c.arena = .init(gpa);
        const a = c.arena.allocator();
        c.tok = try fixture.tokenizer(gpa);
        c.ckpt = engine.Checkpoint.init(gpa);
        try c.ckpt.addSafetensors(engine.testdata.model);
        c.model = try engine.Model.init(gpa, &c.ckpt, engine.testdata.config);
        c.session = try engine.Session.init(gpa, &c.model, null);
        c.session.max_context = 8192;
        c.rt = .{ .reg = .{ .gpa = gpa }, .max_steps = max_steps };
        c.tmp = testing.tmpDir(.{});
        const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{c.tmp.sub_path});
        c.store = .{ .io = testing.io, .dir = try std.fmt.allocPrint(a, "{s}/.zinc/conversations", .{home}) };
        c.cfg = .{ .io = testing.io, .loaded_model = &c.session, .tokenizer = &c.tok, .max_tokens = 400, .read_timeout_ms = 60000, .conv_store = &c.store, .home = home, .tools = &c.rt };
        c.id = try c.store.create(a, "t");
        c.path = try std.fmt.allocPrint(a, "/zinc/conversations/{s}/messages", .{c.id});
    }
    fn deinit(c: *Conv) void {
        c.rt.reg.deinit();
        c.session.deinit();
        c.model.deinit();
        c.ckpt.deinit();
        c.tok.deinit();
        c.tmp.cleanup();
        c.arena.deinit();
    }
    /// The last stored message (the reply).
    fn reply(c: *Conv) !std.json.ObjectMap {
        const cv = try c.store.load(c.arena.allocator(), c.id);
        return cv.msgs.items[cv.msgs.items.len - 1].object;
    }
};

const first_turn = "{\"content\":\"hi\",\"settings\":{\"thinking\":\"off\",\"seed\":3,\"temperature\":0,\"tool_choice\":\"required\"}}";
const calc_schema = "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\",\"enum\":[\"a\"]}},\"required\":[\"x\"]}";

/// Every call in the session's tokens has its result after it, and none is left open
/// (past the system prompt, whose tools block shows the call format).
fn answered(c: *Conv) !void {
    const all = try c.tok.decode(c.arena.allocator(), c.session.history.items);
    const shown = all[std.mem.indexOf(u8, all, "<|im_start|>user").?..];
    const calls = std.mem.count(u8, shown, "<tool_call>");
    try testing.expect(calls > 0);
    try testing.expectEqual(calls, std.mem.count(u8, shown, "</tool_call>"));
    try testing.expectEqual(calls, std.mem.count(u8, shown, "<|im_start|>tool\n"));
}

const StopTool = struct {
    fn call(_: *const tools.tool.Tool, c: *tools.tool.Ctx, _: std.json.ObjectMap) anyerror!tools.tool.Result {
        _ = live.stop(c.conversation); // the user presses Stop while the tool runs
        return .{ .text = try c.arena.dupe(u8, "4"), .summary = "Added" };
    }
};

test "conversation tools turn: Stop while a tool runs keeps its step, ends cleanly, and the next turn answers the call" {
    var c: Conv = undefined;
    try c.init(4);
    defer c.deinit();
    const a = c.arena.allocator();
    try c.rt.reg.add(.{ .name = "calc", .description = "Add", .schema = calc_schema, .verb = "Adding", .subject = "x", .call = StopTool.call });
    const r = try post(a, c.cfg, c.path, first_turn);
    try testing.expect(std.mem.indexOf(u8, r, "\"tool_start\"") != null);
    try testing.expect(std.mem.indexOf(u8, r, "data: {\"error\"") == null); // before: {"error":{"message":"StopSequence"}}
    try testing.expect(std.mem.endsWith(u8, r, "data: [DONE]\n\n"));
    const m = try c.reply();
    const st = m.get("stats").?.object;
    try testing.expect(st.get("error") == null);
    try testing.expect(st.get("stopped").?.bool);
    try testing.expectEqual(@as(usize, 1), m.get("tools").?.array.items.len); // the step that ran
    try testing.expectEqualStrings("calc", cs.str(m.get("tools").?.array.items[0].object, "name").?);
    try testing.expectEqualStrings("steps", cs.str(m, "ids_span").?); // its ids hold the tool turn
    // the next turn: 200, and its prompt has the call followed by its result
    const r2 = try post(a, c.cfg, c.path, "{\"content\":\"more\",\"settings\":{\"thinking\":\"off\",\"tool_choice\":\"none\",\"max_tokens\":4}}");
    try testing.expect(std.mem.startsWith(u8, r2, "HTTP/1.1 200"));
    try answered(&c);
}

test "conversation tools turn: Stop during an approval wait ends it at once; the next message is not refused" {
    var c: Conv = undefined;
    try c.init(4);
    defer c.deinit();
    const a = c.arena.allocator();
    const saved = tools.settings.source;
    defer tools.settings.source = saved;
    tools.settings.source = struct {
        fn f() tools.settings.Settings {
            return .{ .mode = .manual };
        }
    }.f;
    try c.rt.reg.add(.{ .name = "calc", .description = "Add", .schema = calc_schema, .verb = "Adding", .subject = "x", .call = Calc.call });
    // a reader on the live stream presses Stop when the approval is asked
    const Reader = struct {
        conv: []const u8,
        buf: std.ArrayList(u8) = .empty,
        stopped_ns: std.atomic.Value(u64) = .init(0),
        fn w(r: *@This(), d: []const u8) bool {
            r.buf.appendSlice(testing.allocator, d) catch return false;
            if (r.stopped_ns.load(.acquire) == 0 and std.mem.indexOf(u8, r.buf.items, "\"type\":\"tool_approval\"") != null) {
                r.stopped_ns.store(@import("../sys/os.zig").monoNs(), .release);
                _ = live.stop(r.conv);
            }
            return true;
        }
        fn run(r: *@This(), over: *const std.atomic.Value(bool)) void {
            while (!live.follow(r.conv, r, w)) {
                if (over.load(.acquire)) return;
                approvals.sleepMs(1);
            }
        }
    };
    var rd: Reader = .{ .conv = c.id };
    defer rd.buf.deinit(testing.allocator);
    var done: std.atomic.Value(bool) = .init(false);
    const reader = try std.Thread.spawn(.{}, Reader.run, .{ &rd, &done });
    const Post = struct {
        fn run(cc: *Conv, out: *[]const u8, fin: *std.atomic.Value(bool)) void {
            out.* = post(cc.arena.allocator(), cc.cfg, cc.path, first_turn) catch "";
            fin.store(true, .release);
        }
    };
    var resp: []const u8 = "";
    const turn = try std.Thread.spawn(.{}, Post.run, .{ &c, &resp, &done });
    // the turn ends within a second of the stop (before: the wait ran to its 10 minutes;
    // the test then denies the call itself so it can end)
    // Generous wall bounds: generation to the approval can take minutes on a
    // loaded box, so count from the stop, not from the spawn.
    {
        const deadline = @import("../sys/os.zig").monoNs() + 600 * std.time.ns_per_s;
        while (!done.load(.acquire) and rd.stopped_ns.load(.acquire) == 0) {
            if (@import("../sys/os.zig").monoNs() > deadline) break;
            approvals.sleepMs(5);
        }
    }
    {
        const t0 = rd.stopped_ns.load(.acquire);
        const deadline = if (t0 != 0) t0 + 30 * std.time.ns_per_s else @import("../sys/os.zig").monoNs();
        while (!done.load(.acquire) and @import("../sys/os.zig").monoNs() < deadline) approvals.sleepMs(5);
    }
    const in_time = done.load(.acquire);
    if (!in_time) if (std.mem.indexOf(u8, rd.buf.items, "\"type\":\"tool_approval\",\"id\":\"")) |at| {
        _ = approvals.decide(std.mem.sliceTo(rd.buf.items[at + "\"type\":\"tool_approval\",\"id\":\"".len ..], '"'), c.id, .deny);
    };
    turn.join();
    reader.join();
    try testing.expect(rd.stopped_ns.load(.acquire) != 0);
    try testing.expect(in_time);
    try testing.expect(std.mem.indexOf(u8, resp, "data: {\"error\"") == null);
    const m = try c.reply();
    try testing.expect(m.get("stats").?.object.get("stopped").?.bool);
    const step = m.get("tools").?.array.items[0].object;
    try testing.expectEqualStrings("Stopped by the user", cs.str(step, "summary").?);
    // the conversation takes its next message (before: 409 for as long as the wait ran)
    const r2 = try post(a, c.cfg, c.path, "{\"content\":\"more\",\"settings\":{\"thinking\":\"off\",\"seed\":3,\"temperature\":0,\"tool_choice\":\"none\",\"max_tokens\":4}}");
    try testing.expect(std.mem.startsWith(u8, r2, "HTTP/1.1 200"));
    try answered(&c);
}

test "conversation tools turn: Stop while the reply is written (scheduler) ends it at a token, no error" {
    var c: Conv = undefined;
    try c.init(4);
    defer c.deinit();
    try c.rt.reg.add(.{ .name = "calc", .description = "Add", .schema = calc_schema, .verb = "Adding", .subject = "x", .call = Calc.call });
    const gpa = testing.allocator;
    var sl = try Slots.init(gpa, &c.model, .{ .max_context = 1 << 20 }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const sched = try Scheduler.create(gpa, testing.io, &sl, .{ .chunk = 64 });
    defer sched.destroy();
    try sched.start();
    var cfg = c.cfg;
    cfg.loaded_model = null;
    cfg.slots = &sl;
    cfg.scheduler = sched;
    cfg.max_tokens = 100_000;
    // held: this thread steps the scheduler, so the reply cannot end before the stop
    sched.hold.store(true, .release);
    const Post = struct {
        fn run(cc: *Conv, cf: http.ServerConfig, out: *[]const u8) void {
            out.* = post(cc.arena.allocator(), cf, cc.path, "{\"content\":\"tell me everything\",\"settings\":{\"thinking\":\"off\",\"seed\":1,\"tool_choice\":\"none\"}}") catch "";
        }
    };
    var resp: []const u8 = "";
    const turn = try std.Thread.spawn(.{}, Post.run, .{ &c, cfg, &resp });
    // step the reply to 3 tokens (at most 60 s: the tools prompt is long on a debug build)
    var made: usize = 0;
    const until = @import("../sys/os.zig").monoNs() + 60 * std.time.ns_per_s;
    while (made < 3 and @import("../sys/os.zig").monoNs() < until) {
        sched.pause();
        _ = sched.tick();
        if (sched.active.items.len > 0) made = sched.active.items[0].produced;
        sched.unpause();
        std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    const stopped = live.stop(c.id); // the reply is being written: Stop
    sched.hold.store(false, .release);
    turn.join(); // before any check: the turn uses this test's state
    try testing.expect(made >= 3 and stopped);
    try testing.expect(std.mem.indexOf(u8, resp, "data: {\"error\"") == null); // before: "StopSequence"
    try testing.expect(std.mem.endsWith(u8, resp, "data: [DONE]\n\n"));
    const m = try c.reply();
    const st = m.get("stats").?.object;
    try testing.expect(st.get("error") == null);
    try testing.expect(st.get("stopped").?.bool);
    try testing.expect(st.get("predicted_n").?.integer < 1000); // ended at a token, not at max_tokens
    try testing.expect(m.get("ids") != null); // the next turn keeps the prefix
}

test "anyAttachments: any user message with a non-empty attachments array" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mk = struct {
        fn v(al: std.mem.Allocator, json: []const u8) !std.json.Value {
            return std.json.parseFromSliceLeaky(std.json.Value, al, json, .{});
        }
    };
    const none = try mk.v(a, "[{\"role\":\"user\",\"content\":\"hi\"}]");
    try testing.expect(!conv_tools.anyAttachments(none.array.items));
    const empty = try mk.v(a, "[{\"role\":\"user\",\"content\":\"hi\",\"attachments\":[]}]");
    try testing.expect(!conv_tools.anyAttachments(empty.array.items));
    const one = try mk.v(a, "[{\"role\":\"user\",\"content\":\"hi\",\"attachments\":[{\"id\":\"abc\"}]}]");
    try testing.expect(conv_tools.anyAttachments(one.array.items));
    const later = try mk.v(a, "[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"see\",\"attachments\":[\"0000000000000001\"]}]");
    try testing.expect(conv_tools.anyAttachments(later.array.items));
    const asst_only = try mk.v(a, "[{\"role\":\"assistant\",\"content\":\"ok\",\"attachments\":[{\"id\":\"abc\"}]}]");
    try testing.expect(!conv_tools.anyAttachments(asst_only.array.items));
    try testing.expect(!conv_tools.anyAttachments(&.{}));
}

test "conversation turns: an attachment starts the turn tainted" {
    const gpa = testing.allocator;
    try http.ignoreSigpipe(null);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tok = try fixture.tokenizer(gpa);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    session.max_context = 8192;
    var rt: tools.Runtime = .{ .reg = .{ .gpa = gpa }, .max_steps = 2 };
    defer rt.reg.deinit();
    // a trusted tool only: nothing but the attachment can taint these turns
    try rt.reg.add(.{ .name = "calc", .description = "Add", .schema = "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\",\"enum\":[\"a\"]}},\"required\":[\"x\"]}", .verb = "Adding", .subject = "x", .call = Calc.call });
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var store: cs.Store = .{ .io = testing.io, .dir = try std.fmt.allocPrint(a, "{s}/.zinc/conversations", .{home}) };
    const cfg: http.ServerConfig = .{ .io = testing.io, .loaded_model = &session, .tokenizer = &tok, .max_tokens = 400, .read_timeout_ms = 5000, .conv_store = &store, .home = home, .tools = &rt };
    for ([_]bool{ false, true }) |flag| {
        const id = try store.create(a, "t");
        const path = try std.fmt.allocPrint(a, "/zinc/conversations/{s}/messages", .{id});
        const atts = if (flag) ",\"attachments\":[{\"id\":\"0000000000000001\"}]" else "";
        const body = try std.fmt.allocPrint(a, "{{\"content\":\"hi\"{s},\"settings\":{{\"thinking\":\"off\",\"seed\":3,\"max_tokens\":8,\"tool_choice\":\"none\"}}}}", .{atts});
        const r = try post(a, cfg, path, body);
        try testing.expect(std.mem.endsWith(u8, r, "data: [DONE]\n\n"));
        var c = try store.load(gpa, id);
        defer c.deinit();
        const reply = c.msgs.items[1].object;
        const tainted = if (reply.get("tainted")) |v| v.bool else false;
        try testing.expectEqual(flag, tainted);
    }
}
