//! zn chat with the control-tag cases (tok/ctl_cases.zig): the local reply (turn.zig) and
//! the agent loop (agent_turn.zig) keep tag text written as ordinary tokens as text, and
//! run a call whose file content holds every tag, whole. The session replays real ids.
const std = @import("std");
const engine = @import("../../engine/model.zig");
const testdata = @import("../../engine/testdata.zig");
const turn = @import("turn.zig");
const Convo = @import("convo.zig").Convo;
const cc = @import("../../tok/ctl_cases.zig");
const Script = @import("../../server/ctl_http_test.zig").Script;
const tools_mod = @import("../../tools/tools.zig");
const agent_turn = @import("agent_turn.zig");
const testing = std.testing;

const Out = struct {
    a: std.mem.Allocator,
    think: std.ArrayList(u8) = .empty,
    text: std.ArrayList(u8) = .empty,
    fn thinking(ctx: *anyopaque, s: []const u8) anyerror!void {
        const o: *Out = @ptrCast(@alignCast(ctx));
        try o.think.appendSlice(o.a, s);
    }
    fn textf(ctx: *anyopaque, s: []const u8) anyerror!void {
        const o: *Out = @ptrCast(@alignCast(ctx));
        try o.text.appendSlice(o.a, s);
    }
    fn stop(_: *anyopaque) bool {
        return false;
    }
    fn sink(o: *Out) turn.Sink {
        return .{ .ctx = o, .thinking = thinking, .text = textf, .stop = stop };
    }
};

const Rig = struct {
    ckpt: engine.Checkpoint,
    model: engine.Model,
    session: engine.Session,
    tok: @import("../../tok/bpe.zig").Tokenizer,

    fn init(r: *Rig) !void {
        r.ckpt = engine.Checkpoint.init(testing.allocator);
        try r.ckpt.addSafetensors(testdata.model);
        r.model = try engine.Model.init(testing.allocator, &r.ckpt, testdata.config);
        r.session = try engine.Session.init(testing.allocator, &r.model, null);
        r.session.max_context = 4096;
        r.tok = try cc.tokenizer(testing.allocator);
    }
    fn deinit(r: *Rig) void {
        r.tok.deinit();
        r.session.deinit();
        r.model.deinit();
        r.ckpt.deinit();
    }
};

test "zn chat: a reply's tag text stays text; reasoning and answer split as the reference has them" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    var eng: turn.Engine = .{ .gpa = testing.allocator, .session = &r.session, .tok = &r.tok, .max_tokens = 400 };
    defer eng.deinit();
    for (try cc.cases(a)) |c| {
        var script: Script = .{ .ids = c.ids };
        r.session.runner = script.runner();
        defer r.session.runner = null;
        var convo = Convo.init(testing.allocator);
        defer convo.deinit();
        if (!c.thinking) convo.think = .off;
        try convo.add(.{ .role = .user, .content = "hi" });
        var out: Out = .{ .a = a };
        var rep = try eng.reply(&convo, out.sink());
        defer rep.deinit(testing.allocator);
        try testing.expectEqualStrings(rep.text, out.text.items);
        if (c.expect.tool_calls.len == 0) {
            try cc.expectMatches(a, c, .{ .reasoning = rep.reasoning, .content = rep.text });
        } else { // local chat runs no tools: the call shows as its text, whole
            try testing.expectEqualStrings(c.expect.reasoning_content orelse "", std.mem.trim(u8, rep.reasoning, " \n"));
            const body = c.expect.tool_calls[0].arguments.object.get("content") orelse c.expect.tool_calls[0].arguments.object.get("path").?;
            try testing.expect(std.mem.indexOf(u8, rep.text, body.string) != null);
        }
    }
}

var written: std.ArrayList(u8) = .empty;

fn write(_: *const tools_mod.tool.Tool, c: *tools_mod.tool.Ctx, args: std.json.ObjectMap) anyerror!tools_mod.tool.Result {
    written.clearRetainingCapacity();
    try written.appendSlice(testing.allocator, tools_mod.tool.str(args, "content") orelse "");
    return .{ .text = try c.arena.dupe(u8, "written"), .summary = "Wrote" };
}

test "zn chat agent: a call whose file content holds every tag runs with it whole" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    defer written.deinit(testing.allocator);
    var eng: turn.Engine = .{ .gpa = testing.allocator, .session = &r.session, .tok = &r.tok, .max_tokens = 400 };
    defer eng.deinit();
    var reg: tools_mod.tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "write_file", .description = "write", .schema = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}", .free = true, .call = write });
    const cases = try cc.cases(a);
    var script: Script = .{ .ids = cases[0].ids, .then = cases[2].ids };
    r.session.runner = script.runner();
    var ag: agent_turn.Agent = .{ .gpa = testing.allocator, .io = testing.io, .eng = &eng, .reg = &reg, .tenv = .{ .io = testing.io }, .pin_mode = true };
    var convo = Convo.init(testing.allocator);
    defer convo.deinit();
    try convo.add(.{ .role = .user, .content = "write the tag table" });
    const Sink = struct {
        fn on(_: *anyopaque, _: tools_mod.loop.Event) anyerror!void {}
    };
    var o = try ag.runMax(&convo, .{ .ctx = undefined, .f = Sink.on }, 3);
    defer o.deinit();
    try testing.expectEqual(@as(usize, 1), o.steps.len);
    try testing.expectEqualStrings("write_file", o.steps[0].name);
    try testing.expectEqualStrings(cases[0].expect.tool_calls[0].arguments.object.get("content").?.string, written.items);
}
