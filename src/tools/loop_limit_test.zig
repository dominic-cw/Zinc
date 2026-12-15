//! A tool round whose next step no longer fits the context ends the turn, and says so: an
//! event and finish "length", never a silent stop that reads as a finished answer.
const std = @import("std");
const testing = std.testing;
const loop = @import("loop.zig");
const tool = @import("tool.zig");
const fixture = @import("../tok/grammar_fixture.zig");

const call_rf = "<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>";

/// Step 0 asks for a tool; step 1 fails as the engine would past the limit.
const Full = struct {
    tok: *const @import("../tok/bpe.zig").Tokenizer,
    err: anyerror,
    n: usize = 0,
    fn step(ctx: *anyopaque, a: std.mem.Allocator, _: []const u32, _: loop.Choice, _: loop.Sink) anyerror!loop.StepOut {
        const f: *Full = @ptrCast(@alignCast(ctx));
        f.n += 1;
        if (f.n > 1) return f.err;
        const calls = try a.alloc([]const u8, 1);
        calls[0] = call_rf["<tool_call>".len .. call_rf.len - "</tool_call>".len];
        return .{ .ids = try f.tok.encode(a, call_rf), .calls = calls };
    }
};

fn read(_: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
    return .{ .text = try c.arena.dupe(u8, "page"), .summary = "Read" };
}

const Log = struct {
    a: std.mem.Allocator,
    log: std.ArrayList(u8) = .empty,
    fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const l: *Log = @ptrCast(@alignCast(ctx));
        if (ev == .zinc) try l.log.print(l.a, "{s}\n", .{ev.zinc});
    }
};

test "kv fit: a tool loop past the context at step 1 reports it (event, finish length)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "read_file", .description = "read", .schema = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}", .verb = "Reading", .subject = "path", .call = read });
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    for ([_]anyerror{ error.ContextTooLargeForMemory, error.ContextTooLong }) |e| {
        var full: Full = .{ .tok = &tok, .err = e };
        var ev: Log = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &full, .step = Full.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Log.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 2), full.n); // the tool ran, the next step did not fit
        try testing.expectEqualStrings("length", o.finish());
        try testing.expect(std.mem.indexOf(u8, ev.log.items, "\"type\":\"context_full\"") != null);
        // the ids keep the call's result and an empty answer (a stored reply splices them in)
        try testing.expectEqualStrings(call_rf ++ "<|im_end|>\n<|im_start|>tool\npage\n<|im_end|>\n<|im_start|>assistant\n<think></think>", try tok.decode(a, o.ids[prompt.len..]));
    }
}
