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

    // the next turn with tools reuses the last prompt + reply, tool turns included
    const s1 = reply.get("stats").?.object;
    const all1 = s1.get("cache_n").?.integer + s1.get("prompt_n").?.integer + s1.get("predicted_n").?.integer;
    _ = try post(a, cfg, path, "{\"content\":\"more\",\"settings\":{\"thinking\":\"off\",\"tool_choice\":\"none\"}}");
    var c2 = try store.load(gpa, id);
    defer c2.deinit();
    const s2 = c2.msgs.items[3].object.get("stats").?.object;
    try testing.expect(s2.get("cache_n").?.integer >= all1 - 1);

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
