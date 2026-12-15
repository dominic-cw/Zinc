//! The loop over a scripted generator: prompts only grow, client calls end the turn, the
//! step limit holds, manual mode waits for a decision.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const loop = @import("loop.zig");
const tool = @import("tool.zig");
const approvals = @import("approvals.zig");
const builtins = @import("builtins.zig");
const files_test = @import("files_test.zig");
const fixture = @import("../tok/grammar_fixture.zig");
const prefetch = @import("prefetch.zig");
const engines = @import("engines.zig");
const webtools = @import("webtools.zig");

const Script = struct {
    tok: *const @import("../tok/bpe.zig").Tokenizer,
    replies: []const []const u8, // raw model text per step
    prompts: std.ArrayList([]const u32) = .empty,
    choices: std.ArrayList(loop.Choice) = .empty,
    last: []const u32 = &.{},
    /// set during the first step (the "answer now" race in tests)
    flag: ?*std.atomic.Value(bool) = null,
    truncated: bool = false,
    /// the reply never closes its thinking (every token is reasoning)
    open_think: bool = false,
    dropped_first: []const u8 = "",

    fn step(ctx: *anyopaque, a: std.mem.Allocator, prompt: []const u32, choice: loop.Choice, sink: loop.Sink) anyerror!loop.StepOut {
        const s: *Script = @ptrCast(@alignCast(ctx));
        try s.prompts.append(a, prompt);
        try s.choices.append(a, choice);
        if (s.flag) |f| if (s.prompts.items.len == 1) f.store(true, .release); // pressed mid-step
        const i = @min(s.prompts.items.len - 1, s.replies.len - 1);
        const text = s.replies[i];
        var calls: std.ArrayList([]const u8) = .empty;
        var rest = text;
        while (std.mem.indexOf(u8, rest, "<tool_call>")) |at| {
            const end = std.mem.indexOf(u8, rest, "</tool_call>") orelse break; // a call the cut left open
            try calls.append(a, rest[at + "<tool_call>".len .. end]);
            rest = rest[end + "</tool_call>".len ..];
        }
        if (std.mem.indexOf(u8, text, "<tool_call>") != 0) try sink.send(.{ .content = std.mem.sliceTo(text, '<') });
        const reused = if (s.last.len > 0 and std.mem.startsWith(u32, prompt, s.last)) s.last.len else 0;
        const ids = try s.tok.encode(a, text);
        s.last = try std.mem.concat(a, u32, &.{ prompt, ids });
        return .{ .ids = ids, .calls = calls.items, .reused = reused, .truncated = s.truncated, .reasoning = if (s.open_think) ids.len else 0, .dropped_call = if (s.prompts.items.len == 1) s.dropped_first else "" };
    }
};

const Echo = struct {
    fn call(_: *const tool.Tool, c: *tool.Ctx, args: std.json.ObjectMap) anyerror!tool.Result {
        return .{ .text = try std.fmt.allocPrint(c.arena, "page for {s}", .{tool.str(args, "path") orelse "?"}), .summary = "Read 1 page", .sources = &.{.{ .n = 1, .title = "T", .url = "http://x" }} };
    }
};

const Events = struct {
    a: std.mem.Allocator,
    log: std.ArrayList(u8) = .empty,
    fctx: ?*const fn (ctx: *anyopaque, ev: loop.Event) anyerror!void = null,
    fopaque: ?*anyopaque = null,
    fail_on: ?[]const u8 = null,
    fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const e: *Events = @ptrCast(@alignCast(ctx));
        if (e.fail_on) |w| if (ev == .step and std.mem.eql(u8, ev.step.name, w)) return error.Boom;
        if (e.fctx) |fc| return fc(e.fopaque.?, ev);
        switch (ev) {
            .zinc => |z| try e.log.print(e.a, "{s}\n", .{z}),
            .client_call => |c| try e.log.print(e.a, "client {s} {s}\n", .{ c.name, c.arguments }),
            else => {},
        }
    }
};

fn setup(reg: *tool.Registry) !void {
    try reg.add(.{ .name = "read_file", .description = "read", .schema = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}", .verb = "Reading", .subject = "path", .call = Echo.call });
}

fn fakeSearch(a: std.mem.Allocator, _: std.Io, _: engines.Config, _: @import("web.zig").Options, _: []const u8, _: ?engines.Recency) anyerror!engines.Found {
    const hs = try a.alloc(@import("ddg.zig").Hit, 1);
    hs[0] = .{ .title = "T1", .url = "https://example.org/a", .snippet = "snip" };
    return .{ .hits = hs, .engine = "fake" };
}

const call_rf = "<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>";

// --- streamed prefill (tools-instant/serial) ---
const StreamSlow = struct {
    fn callSlow(_: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
        const page = "The quick brown fox jumps over the lazy dog. " ++ "Pack my box with five dozen liquor jugs. " ++ "How vexingly quick daft zebras jump! " ++ "Sphinx of black quartz, judge my vow.";
        var i: usize = 0;
        while (i < page.len) {
            const n = @min(page.len, i + 13);
            c.send(page[i..n]);
            i = n;
        }
        return .{ .text = try c.arena.dupe(u8, page), .summary = "Slow page" };
    }
    fn callDie(_: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
        c.send("The quick brown fox jumps over the lazy dog. Partial output before the crash.");
        return error.Boom;
    }
    fn callRenumber(_: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
        c.send("[1] alpha page\nsome body text here\n");
        return .{ .text = "[9] alpha page\nsome body text here\n", .summary = "Read" }; // final differs from emitted: rollback
    }
    fn callWarm(_: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
        c.warm = true; // warm shell served it: no stream (item 8)
        return .{ .text = "warm page", .summary = "Warm" };
    }
};

const Rec = struct {
    fed: std.ArrayList(u32) = .empty, // c allocator: the worker feeds
    begins: usize = 0,
    finishes: usize = 0,
    rollbacks: usize = 0,
    releases: usize = 0,
    begin_bases: std.ArrayList(usize) = .empty, // history len at each begin
    fed_at_rollback: usize = 0,
    fail_at: usize = 0,
    fail_begin: bool = false,
    fed_n: usize = 0,
    cap_fed: usize = 0, // tokens fed by the stream under the cap test
    fn prefiller(r: *Rec) loop.Prefiller {
        return .{ .ctx = r, .begin = begin, .feed = feed, .finish = finish, .release_for_tool = release, .rollback = rollback };
    }
    fn begin(ctx: *anyopaque, _: std.mem.Allocator, history: []const u32, _: []const loop.Seg) anyerror!void {
        const r: *Rec = @ptrCast(@alignCast(ctx));
        if (r.fail_begin) return error.Boom;
        r.begins += 1;
        r.begin_bases.append(std.heap.c_allocator, history.len) catch {};
    }
    fn feed(ctx: *anyopaque, _: std.mem.Allocator, ids: []const u32) anyerror!void {
        const r: *Rec = @ptrCast(@alignCast(ctx));
        if (r.fail_at > 0 and r.fed_n + ids.len >= r.fail_at) return error.Boom;
        r.fed_n += ids.len;
        try r.fed.appendSlice(std.heap.c_allocator, ids);
    }
    fn finish(ctx: *anyopaque, _: std.mem.Allocator, _: []const loop.Seg) anyerror!void {
        const r: *Rec = @ptrCast(@alignCast(ctx));
        r.finishes += 1;
    }
    fn release(ctx: *anyopaque) void {
        const r: *Rec = @ptrCast(@alignCast(ctx));
        r.releases += 1;
    }
    fn rollback(ctx: *anyopaque) void {
        const r: *Rec = @ptrCast(@alignCast(ctx));
        r.rollbacks += 1;
        r.fed_at_rollback = r.fed.items.len;
        r.fed.clearRetainingCapacity();
    }
    fn deinit(r: *Rec) void {
        r.fed.deinit(std.heap.c_allocator);
        r.begin_bases.deinit(std.heap.c_allocator);
    }
};

const slow_call = "<tool_call>\n<function=slow>\n</function>\n</tool_call>";

/// 39 digits + " rest...": byte 39 is a space, exactly the last shown byte at
/// max_result 40, so the clip note's newline joins it in one pre-token piece.
fn clipFull(a: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    for (0..39) |i| try out.append(a, @intCast('0' + i % 10));
    try out.appendSlice(a, " rest of the page and more text\n");
    return out.items;
}

const ClipSpace = struct {
    fn call(_: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
        const full = try clipFull(c.arena);
        c.send(full[0..40]); // emit exactly the shown prefix, as run_code does via capEmit
        return .{ .text = full, .summary = "Clipped" };
    }
};

/// Byte-level (GPT-2 unicode) tokenizer minimal for B6: printable ASCII +
/// newline, plus merges: id 0 = \u{120} (space), 95 = \u{10a} (newline),
/// 96 = their merge (space+newline one token, as in the real vocabulary).
fn b6Tokenizer(gpa: std.mem.Allocator) !@import("../tok/bpe.zig").Tokenizer {
    var vocab: std.ArrayList([]const u8) = .empty;
    defer vocab.deinit(gpa);
    errdefer for (vocab.items) |t| gpa.free(t);
    for (0x20..0x7f) |ci| {
        const tok: []const u8 = if (ci == ' ') "\u{120}" else &.{@intCast(ci)};
        try vocab.append(gpa, try gpa.dupe(u8, tok));
    }
    try vocab.append(gpa, try gpa.dupe(u8, "\u{10a}")); // 95: newline
    try vocab.append(gpa, try gpa.dupe(u8, "\u{120}\u{10a}")); // 96: space+newline
    for ([_][]const u8{ "<|im_end|>", "<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|endoftext|>" }) |s|
        try vocab.append(gpa, try gpa.dupe(u8, s)); // 97..103
    const t = try @import("../tok/bpe.zig").Tokenizer.init(gpa, vocab.items, &.{.{ 0, 95, 96 }}, &.{
        .{ "<|im_end|>", 97 },     .{ "<|im_start|>", 98 }, .{ "<think>", 99 },
        .{ "</think>", 100 },      .{ "<tool_call>", 101 }, .{ "</tool_call>", 102 },
        .{ "<|endoftext|>", 103 },
    });
    for (vocab.items) |v| gpa.free(v); // init duped them
    return t;
}
const die_call = "<tool_call>\n<function=die>\n</function>\n</tool_call>";

test "streamed tool result: fed tokens prefix the final text; a dying tool rolls back" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "slow", .description = "s", .schema = "{}", .call = StreamSlow.callSlow });
    try reg.add(.{ .name = "die", .description = "d", .schema = "{}", .call = StreamSlow.callDie });
    const tenv: tool.Env = .{ .max_result = 1 << 20 };
    {
        var rec: Rec = .{};
        defer rec.deinit();
        var script: Script = .{ .tok = &tok, .replies = &.{ slow_call, "done" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller() }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 1), rec.finishes);
        try testing.expectEqual(@as(usize, 0), rec.rollbacks);
        try testing.expect(rec.fed.items.len > 10);
        const p1 = script.prompts.items[1];
        var found = false;
        if (rec.fed.items.len > 0 and p1.len >= rec.fed.items.len) {
            var i: usize = 0;
            while (i + rec.fed.items.len <= p1.len) : (i += 1) {
                if (std.mem.eql(u32, rec.fed.items, p1[i .. i + rec.fed.items.len])) {
                    found = true;
                    break;
                }
            }
        }
        try testing.expect(found);
    }
    {
        var rec: Rec = .{};
        defer rec.deinit();
        var script: Script = .{ .tok = &tok, .replies = &.{ die_call, "done" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller() }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 1), rec.rollbacks);
        try testing.expect(!o.steps[0].ok);
        try testing.expectEqualStrings("done", o.content);
        const p1 = try tok.decode(a, script.prompts.items[1]);
        try testing.expect(std.mem.indexOf(u8, p1, "error: Boom") != null);
    }
}

test "streamed prefill: driver failure rolls back; cap stops streaming; parallel never streams" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "slow", .description = "s", .schema = "{}", .call = StreamSlow.callSlow });
    try reg.add(.{ .name = "clipsp", .description = "c", .schema = "{}", .call = ClipSpace.call });
    // item 5: OOM/failure before finish: the worker is joined and rolled back
    {
        var rec: Rec = .{ .fail_at = 5 };
        defer rec.deinit();
        var script: Script = .{ .tok = &tok, .replies = &.{ slow_call, "done" } };
        var ev: Events = .{ .a = a };
        const tenv: tool.Env = .{ .max_result = 1 << 20 };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller() }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 1), rec.rollbacks);
        try testing.expectEqual(@as(usize, 0), rec.finishes);
        try testing.expect(o.steps[0].ok);
        const p1 = try tok.decode(a, script.prompts.items[1]);
        try testing.expect(std.mem.indexOf(u8, p1, "The quick brown fox") != null);
        try testing.expectEqualStrings("done", o.content);
    }
    // item 3: output over the cap stops streaming at the cap (no rollback past it)
    {
        var rec: Rec = .{};
        defer rec.deinit();
        var script: Script = .{ .tok = &tok, .replies = &.{ slow_call, "done" } };
        var ev: Events = .{ .a = a };
        const tenv: tool.Env = .{ .max_result = 40 }; // page is ~170 bytes
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller() }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        // fed tokens decode to <= the 40-byte cap (plus the clip note's tokens
        // are fed as the tail, never past the cap by the streamed prefix)
        const fed_text = try tok.decode(a, rec.fed.items);
        try testing.expect(fed_text.len <= 40 + 8); // a token can straddle by <1 piece
        try testing.expect(std.mem.indexOf(u8, o.steps[0].text, "[... cut:") != null);
    }
    // B6: a space exactly at the cap joins the clip note's newline into one
    // token; the streamed tail + note must equal the one-segment encoding
    {
        var rec: Rec = .{};
        defer rec.deinit();
        var btok = try b6Tokenizer(testing.allocator);
        defer btok.deinit();
        var script: Script = .{ .tok = &btok, .replies = &.{ "<tool_call>\n<function=clipsp>\n</function>\n</tool_call>", "done" } };
        var ev: Events = .{ .a = a };
        const tenv: tool.Env = .{ .max_result = 40 };
        var o = try loop.run(testing.allocator, .{ .tok = &btok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller() }, .{ .prompt = try btok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 0), rec.rollbacks);
        try testing.expectEqual(@as(usize, 1), rec.finishes);
        const segs = [_]loop.Seg{.{ .text = o.steps[0].text, .special = false }};
        const want = try btok.encodeSegments(a, &segs);
        try std.testing.expectEqualSlices(u32, want, rec.fed.items);
    }
    // item 8 (corrected): a parallel env still streams a single-call round
    // (serial); only a multi-call parallel round never streams.
    {
        var rec: Rec = .{};
        defer rec.deinit();
        var script: Script = .{ .tok = &tok, .replies = &.{ slow_call, "done" } };
        var ev: Events = .{ .a = a };
        const tenv: tool.Env = .{ .max_result = 1 << 20 };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller(), .parallel = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 1), rec.begins);
        try testing.expectEqual(@as(usize, 1), rec.finishes);
        try testing.expect(o.steps[0].ok);
    }
    {
        var rec: Rec = .{};
        defer rec.deinit();
        const slow2 = "<tool_call>\n<function=slow>\n</function>\n</tool_call>";
        var script: Script = .{ .tok = &tok, .replies = &.{ slow_call ++ slow2, "done" } };
        var ev: Events = .{ .a = a };
        const tenv: tool.Env = .{ .max_result = 1 << 20 };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller(), .parallel = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 2), o.steps.len);
        try testing.expectEqual(@as(usize, 0), rec.begins);
        try testing.expectEqual(@as(usize, 0), rec.fed.items.len);
        try testing.expect(o.steps[0].ok and o.steps[1].ok);
    }
}

test "streamed prefill: after a rollback the next call streams from the history base" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "renum", .description = "r", .schema = "{}", .call = StreamSlow.callRenumber });
    try reg.add(.{ .name = "slow", .description = "s", .schema = "{}", .call = StreamSlow.callSlow });
    const renum_call = "<tool_call>\n<function=renum>\n</function>\n</tool_call>";
    var rec: Rec = .{};
    defer rec.deinit();
    var script: Script = .{ .tok = &tok, .replies = &.{ renum_call ++ slow_call, "done" } };
    var ev: Events = .{ .a = a };
    const tenv: tool.Env = .{ .max_result = 1 << 20 };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller() }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 2), o.steps.len);
    try testing.expectEqualStrings("[9] alpha page\nsome body text here\n", o.steps[0].text);
    try testing.expectEqual(@as(usize, 1), rec.rollbacks); // renumbered: rolled back
    // item 4: the second call began from the step history, not the bad prefix;
    // both begins saw the same base (history), the second not the fed tokens
    try testing.expectEqual(@as(usize, 2), rec.begin_bases.items.len);
    try testing.expectEqual(rec.begin_bases.items[0], rec.begin_bases.items[1]);
    try testing.expect(o.steps[1].ok);
    try testing.expectEqualStrings("done", o.content);
}

test "streamed prefill: a warm-shell call never begins a stream" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "warm_code", .description = "w", .schema = "{}", .call = StreamSlow.callWarm });
    // warm flag is set only by the tool itself; here the tool sets it before
    // emitting nothing, so the streamer (created pre-call) must stay unbegun:
    // the worker begins lazily at the first byte and there is none.
    const warm_call = "<tool_call>\n<function=warm_code>\n</function>\n</tool_call>";
    var rec: Rec = .{};
    defer rec.deinit();
    var script: Script = .{ .tok = &tok, .replies = &.{ warm_call, "done" } };
    var ev: Events = .{ .a = a };
    const tenv: tool.Env = .{ .max_result = 1 << 20 };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller() }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 0), rec.begins);
    try testing.expectEqual(@as(usize, 0), rec.finishes);
    try testing.expectEqualStrings("warm page", o.steps[0].text);
}

test "truncated step runs each distinct completed call once" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    // same call repeated 5 times by a looping truncated generation: runs once
    {
        var script: Script = .{ .tok = &tok, .replies = &.{call_rf ++ call_rf ++ call_rf ++ call_rf ++ call_rf}, .truncated = true };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expect(o.truncated);
        try testing.expectEqual(@as(usize, 1), o.steps.len);
        try testing.expectEqual(@as(usize, 1), o.gens.len);
    }
    // two different calls both run (once each, order kept)
    {
        const call_b = "<tool_call>\n<function=read_file>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>";
        var script: Script = .{ .tok = &tok, .replies = &.{call_rf ++ call_b ++ call_rf ++ call_b}, .truncated = true };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 2), o.steps.len);
        try testing.expectEqualStrings("a", o.steps[0].args.object.get("path").?.string);
        try testing.expectEqualStrings("b", o.steps[1].args.object.get("path").?.string);
    }
}

test "built-in calls run and the prompt grows by appending only" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "ok" ++ call_rf, "done" } };
    var ev: Events = .{ .a = a };
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 3), o.gens.len);
    try testing.expectEqual(@as(usize, 2), o.steps.len);
    try testing.expectEqualStrings("okdone", o.content);
    try testing.expectEqualStrings("stop", o.finish());
    for (o.gens[1..], o.gens[0 .. o.gens.len - 1]) |g, prev| try testing.expectEqual(prev.prompt + prev.produced, g.reused);
    const p1 = try tok.decode(a, script.prompts.items[1]);
    try testing.expect(std.mem.endsWith(u8, p1, "</tool_call><|im_end|>\n<|im_start|>tool\npage for a\n<|im_end|>\n<|im_start|>assistant\n<think></think>"));
    // content_parts: one per reply, joined = content; last part is the final answer
    try testing.expectEqual(@as(usize, 3), o.content_parts.len);
    try testing.expectEqualStrings("", o.content_parts[0]);
    try testing.expectEqualStrings("ok", o.content_parts[1]);
    try testing.expectEqualStrings("done", o.content_parts[2]);
    try testing.expectEqual(@as(usize, 3), o.reasoning_parts.len);
    try testing.expectEqualStrings("okdone", o.content);
    try testing.expectEqual(loop.Choice.request, script.choices.items[0]);
    try testing.expectEqual(loop.Choice.auto, script.choices.items[1]);
    try testing.expect(std.mem.indexOf(u8, ev.log.items, "\"type\":\"tool_start\",\"id\":\"t") != null);
    try testing.expect(std.mem.indexOf(u8, ev.log.items, "\"summary\":\"Reading \u{201c}a\u{201d}\"") != null);
    try testing.expect(std.mem.indexOf(u8, ev.log.items, "\"sources\":[{\"n\":1,\"title\":\"T\",\"url\":\"http://x\",") != null);
}

test "updates: content with tool_calls in one round, two rounds, second-only, none" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    // text before the call in the same reply lands in that round's part
    {
        var script: Script = .{ .tok = &tok, .replies = &.{ "checking" ++ call_rf, "final" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqualStrings("checking", o.content_parts[0]);
        try testing.expectEqualStrings("final", o.content_parts[1]);
        try testing.expectEqualStrings("checkingfinal", o.content);
        try testing.expectEqual(@as(usize, 0), o.steps[0].round);
    }
    // text only in the second reply: first part empty
    {
        var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "only second" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqualStrings("", o.content_parts[0]);
        try testing.expectEqualStrings("only second", o.content_parts[1]);
        try testing.expectEqualStrings("only second", o.content);
    }
    // no text at all: parts are empty strings, content is empty
    {
        var script: Script = .{ .tok = &tok, .replies = &.{call_rf} };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .max_steps = 1 }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 1), o.content_parts.len);
        // the only step is also the last: its call did not run, and B5 says so, in its part too
        try testing.expect(std.mem.indexOf(u8, o.content, "[Stopped: the step limit was reached") != null);
        try testing.expectEqualStrings(o.content, o.content_parts[0]);
        try testing.expectEqualStrings("length", o.finish());
    }
}

test "a client tool ends the turn; the step limit ends it without tools" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    {
        var script: Script = .{ .tok = &tok, .replies = &.{"<tool_call>\n<function=mine>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"} };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = true }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqualStrings("tool_calls", o.finish());
        try testing.expectEqualStrings("mine", o.client_calls[0].name);
        try testing.expectEqualStrings("client mine {\"x\": \"1\"}\n", ev.log.items);
    }
    {
        var script: Script = .{ .tok = &tok, .replies = &.{call_rf} };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .max_steps = 3 }, .{ .prompt = prompt, .thinking = true }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 3), o.gens.len);
        try testing.expectEqual(@as(usize, 3), o.steps.len); // the last one did not run
        try testing.expectEqualStrings("Not run (step limit)", o.steps[2].summary);
        try testing.expectEqual(loop.Choice.none, script.choices.items[2]);
        const p1 = try tok.decode(a, script.prompts.items[1]);
        try testing.expect(std.mem.endsWith(u8, p1, "<|im_start|>assistant\n<think>"));
    }
}

test "B5: a tool call on the last step is not dropped silently (finish length, note)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    var script: Script = .{ .tok = &tok, .replies = &.{call_rf} };
    var ev: Events = .{ .a = a };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .max_steps = 2 }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqualStrings("length", o.finish());
    try testing.expect(std.mem.endsWith(u8, o.content, "\n\n[Stopped: the step limit was reached before this tool call ran. Say continue to go on.]"));
    // a stored conversation rebuilds its text from the parts (conv_tools.run): the note is there too
    try testing.expect(std.mem.endsWith(u8, o.content_parts[o.content_parts.len - 1], "[Stopped: the step limit was reached before this tool call ran. Say continue to go on.]"));
    // the call that ran, then the last step's call as a step that says it did not run
    try testing.expectEqual(@as(usize, 2), o.steps.len);
    try testing.expect(o.steps[0].ok);
    try testing.expectEqualStrings("Not run (step limit)", o.steps[1].summary);
    try testing.expectEqual(@as(usize, 1), o.steps[1].round);
    try testing.expectEqual(@as(usize, 2), script.prompts.items.len); // nothing generated after
    // the stored ids answer both calls, then the note (they extend the session's tokens)
    try testing.expect(!o.kv_ahead);
    try testing.expectEqualStrings(call_rf ++ tool_turn ++ call_rf ++ "<|im_end|>\n<|im_start|>tool\nNot run: the step limit was reached before this call ran.\n<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n[Stopped: the step limit was reached before this tool call ran. Say continue to go on.]", try tok.decode(a, o.ids[prompt.len..]));
}

/// The tool turn after call_rf, up to the next reply's open (thinking off).
const tool_turn = "<|im_end|>\n<|im_start|>tool\npage for a\n<|im_end|>\n<|im_start|>assistant\n<think></think>";

test "a turn that ends with no reply to its calls: the ids hold their results, never an open call" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const half = "<tool_call>\n<function=read_file>\n<parameter=path>\n";
    // ahead: the ids leave out what the session processed (the open call), so the
    // conversation primes the stored history back before the next turn (conv_turn)
    const cases = [_]struct { reply: []const u8, thinking: bool, steps: usize, want: []const u8, open: bool = false, ahead: bool = false }{
        // cut (a time cap, max_tokens) after a complete call: it ran; an empty answer follows
        .{ .reply = call_rf, .thinking = false, .steps = 1, .want = call_rf ++ tool_turn },
        .{ .reply = call_rf, .thinking = true, .steps = 1, .want = call_rf ++ "<|im_end|>\n<|im_start|>tool\npage for a\n<|im_end|>\n<|im_start|>assistant\n<think></think>" },
        // cut inside a call: what was written of it never ran, so the ids end before it
        .{ .reply = "Let me look." ++ half, .thinking = false, .steps = 0, .want = "Let me look.", .ahead = true },
        // a call ran, the next was cut mid-way: the first keeps its result, the second goes
        .{ .reply = call_rf ++ half, .thinking = false, .steps = 1, .want = call_rf ++ tool_turn, .ahead = true },
        // cut in its thinking: the ids close it, as the stored reasoning renders
        .{ .reply = "Hmm, let me", .thinking = true, .steps = 0, .want = "Hmm, let me</think>", .open = true },
    };
    for (cases) |c| {
        const prompt = try tok.encode(a, "hi");
        var script: Script = .{ .tok = &tok, .replies = &.{c.reply}, .truncated = true, .open_think = c.open };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = c.thinking }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqualStrings("length", o.finish());
        try testing.expectEqual(c.steps, o.steps.len);
        try testing.expectEqual(@as(usize, 1), script.prompts.items.len); // nothing generated after
        try testing.expectEqualStrings(c.want, try tok.decode(a, o.ids[prompt.len..]));
        try testing.expectEqual(c.steps > 0, o.ids_steps); // a stored reply splices them as "steps"
        try testing.expectEqual(c.ahead, o.kv_ahead);
    }
}

test "answer now during a tool round cancels the call (pairing kept) and an answer follows" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    // pressed: the call is cancelled, pairing kept, the final step is `none`, then an answer
    {
        var flag = std.atomic.Value(bool).init(false);
        var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "done" }, .flag = &flag };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f, .answer_now = &flag });
        defer o.deinit();
        try testing.expectEqualStrings("done", o.content);
        try testing.expectEqual(@as(usize, 1), o.steps.len);
        try testing.expect(!o.steps[0].ok);
        try testing.expectEqualStrings("Cancelled by the user", o.steps[0].summary);
        try testing.expectEqual(loop.Choice.none, script.choices.items[1]);
        const p1 = try tok.decode(a, script.prompts.items[1]);
        // pairing: the call was in the reply; its cancelled result follows in the tool turn
        try testing.expect(std.mem.indexOf(u8, p1, "<tool_call>") != null);
        try testing.expect(std.mem.indexOf(u8, p1, "Cancelled by the user (answer now)") != null);
    }
    // not pressing changes nothing: the call runs
    {
        var flag = std.atomic.Value(bool).init(false);
        var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "done" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f, .answer_now = &flag });
        defer o.deinit();
        try testing.expect(o.steps[0].ok);
        try testing.expectEqualStrings("Read 1 page", o.steps[0].summary);
    }
    // cancelled calls never count toward the doom streak: three answer-now cancels
    // of the same failing call, with the guard on, must not trip it
    {
        var flag = std.atomic.Value(bool).init(false);
        var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "done" }, .flag = &flag };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .doom_guard = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f, .answer_now = &flag });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 1), o.steps.len); // cancelled, not doom-stopped
        try testing.expect(std.mem.indexOf(u8, o.content, "same tool call") == null);
        try testing.expect(std.mem.indexOf(u8, ev.log.items, "doom_loop") == null);
    }
}

test "doom guard needs the harness flag; off, the same failing call loops to the step cap" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    const Fail = struct {
        fn call(_: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
            return .{ .ok = false, .text = try std.fmt.allocPrint(c.arena, "{s}", .{"nope"}), .summary = "failed" };
        }
    };
    try reg.add(.{ .name = "read_file", .description = "read", .schema = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}", .verb = "Reading", .subject = "path", .call = Fail.call });
    const prompt = try tok.encode(a, "hi");
    // off (the /v1 default): runs to the step cap, no doom note
    {
        var script: Script = .{ .tok = &tok, .replies = &.{call_rf} };
        var ev: Events = .{ .a = a };
        const tenv: tool.Env = .{};
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .max_steps = 6 }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 6), o.gens.len);
        try testing.expect(std.mem.indexOf(u8, o.content, "same tool call") == null);
        try testing.expect(std.mem.indexOf(u8, ev.log.items, "doom_loop") == null);
    }
    // on (harness): stops after the third identical failure
    {
        var script: Script = .{ .tok = &tok, .replies = &.{call_rf} };
        var ev: Events = .{ .a = a };
        const tenv: tool.Env = .{};
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .max_steps = 6, .doom_guard = true }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 3), o.steps.len);
        try testing.expect(std.mem.indexOf(u8, o.content, "same tool call") != null);
        try testing.expect(std.mem.indexOf(u8, ev.log.items, "doom_loop") != null);
    }
}

test "manual mode: a denied call reaches the model as denied" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "done" } };
    const Decider = struct {
        log: Events,
        fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
            const d: *@This() = @ptrCast(@alignCast(ctx));
            try Events.f(&d.log, ev);
        }
        fn tick(ctx: *anyopaque) anyerror!void {
            const d: *@This() = @ptrCast(@alignCast(ctx));
            // the approval event is out: deny the call it names
            const at = std.mem.indexOf(u8, d.log.log.items, "\"id\":\"") orelse return;
            const id = std.mem.sliceTo(d.log.log.items[at + 6 ..], '"');
            _ = approvals.decide(id, "c9", .deny);
        }
    };
    var dec: Decider = .{ .log = .{ .a = a } };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .mode = .manual }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false, .conversation = "c9" }, .{ .ctx = &dec, .f = Decider.f, .tick = Decider.tick });
    defer o.deinit();
    try testing.expect(std.mem.indexOf(u8, dec.log.log.items, "\"type\":\"tool_approval\"") != null);
    try testing.expect(!o.steps[0].ok);
    const p1 = try tok.decode(a, script.prompts.items[1]);
    try testing.expect(std.mem.indexOf(u8, p1, "The user denied this tool call.") != null);
}

test "manual mode: a decision sent the instant tool_approval arrives finds its call" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "done" } };
    // a scripted approver: allows the call from inside the send of its tool_approval
    const Sync = struct {
        log: Events,
        found: bool = false,
        fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
            const d: *@This() = @ptrCast(@alignCast(ctx));
            try Events.f(&d.log, ev);
            if (ev != .zinc or std.mem.indexOf(u8, ev.zinc, "\"type\":\"tool_approval\"") == null) return;
            const at = std.mem.indexOf(u8, ev.zinc, "\"id\":\"").?;
            d.found = approvals.decide(std.mem.sliceTo(ev.zinc[at + 6 ..], '"'), "c10", .allow);
        }
    };
    var sync: Sync = .{ .log = .{ .a = a } };
    const t0 = @import("../sys/os.zig").monoNs();
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .mode = .manual, .approval_timeout_ms = 3000 }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false, .conversation = "c10" }, .{ .ctx = &sync, .f = Sync.f });
    defer o.deinit();
    const ms = (@import("../sys/os.zig").monoNs() - t0) / std.time.ns_per_ms;
    try testing.expect(sync.found); // before: 404, "no such call is waiting"
    try testing.expect(ms < 1000); // before: the wait ran to its timeout, then denied
    try testing.expect(o.steps.len == 1 and o.steps[0].ok);
    try testing.expect(std.mem.indexOf(u8, sync.log.log.items, "\"type\":\"tool_start\"") != null);
}

test "auto mode: an MCP tool runs without asking until untrusted content taints the turn" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "read_file", .description = "r", .schema = "{}", .untrusted = true, .call = Echo.call });
    try reg.add(.{ .name = "mcp__s__t", .description = "m", .schema = "{}", .untrusted = true, .call = Echo.call });
    const tenv: tool.Env = .{};
    const mcp = "<tool_call>\n<function=mcp__s__t>\n</function>\n</tool_call>";
    // the MCP call before anything untrusted runs at once
    var s1: Script = .{ .tok = &tok, .replies = &.{ mcp, "done" } };
    var d1: Allow = .{ .log = .{ .a = a } };
    var o1 = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &s1, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &d1, .f = Allow.f, .tick = Allow.tick });
    defer o1.deinit();
    try testing.expect(std.mem.indexOf(u8, d1.log.log.items, "tool_approval") == null);
    // a file read taints the turn: the MCP call after it now asks (and runs on allow)
    var s2: Script = .{ .tok = &tok, .replies = &.{ call_rf, mcp, "done" } };
    var d2: Allow = .{ .log = .{ .a = a } };
    var o2 = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &s2, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &d2, .f = Allow.f, .tick = Allow.tick });
    defer o2.deinit();
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, d2.log.log.items, "\"type\":\"tool_approval\""));
    try testing.expect(o2.tainted and o2.steps[1].ok);
}

test "a built-in the turn did not offer never runs (web-search-only, no grammar)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    try reg.add(.{ .name = "mcp__s__t", .description = "m", .schema = "{}", .untrusted = true, .call = Echo.call });
    const tenv: tool.Env = .{};
    const offered = try std.json.parseFromSliceLeaky(std.json.Value, a, "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\"}}]", .{});
    var script: Script = .{ .tok = &tok, .replies = &.{ "<tool_call>\n<function=mcp__s__t>\n</function>\n</tool_call>", "done" } };
    var ev: Events = .{ .a = a };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false, .tools = offered }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 0), o.steps.len);
    try testing.expectEqual(@as(usize, 1), o.client_calls.len);
}

const Allow = struct {
    log: Events,
    fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const d: *@This() = @ptrCast(@alignCast(ctx));
        try Events.f(&d.log, ev);
    }
    fn tick(ctx: *anyopaque) anyerror!void {
        const d: *@This() = @ptrCast(@alignCast(ctx));
        const key = "tool_approval\",\"id\":\"";
        const at = std.mem.lastIndexOf(u8, d.log.log.items, key) orelse return;
        _ = approvals.decide(std.mem.sliceTo(d.log.log.items[at + key.len ..], '"'), null, .allow);
    }
};

/// One gated call's outcome: approvals asked, whether it ran, the model-facing text.
const GateRes = struct { approvals: usize, ok: bool, text: []const u8, starts: usize, tainted: bool };

fn gateAsks(a: std.mem.Allocator, name: []const u8, mode: @import("settings.zig").Mode, tainted: bool, can_ask: bool, allowed_url: ?[]const u8, instructions_tainted: bool, parallel: bool) !GateRes {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    const schema = "{}";
    try reg.add(.{ .name = "web_search", .description = "s", .schema = schema, .untrusted = true, .free = true, .call = Echo.call });
    try reg.add(.{ .name = "fetch_url", .description = "f", .schema = schema, .verb = "Reading", .subject = "url", .untrusted = true, .free = true, .call = Echo.call });
    try reg.add(.{ .name = "read_file", .description = "r", .schema = schema, .untrusted = true, .call = Echo.call });
    try reg.add(.{ .name = "run_code", .description = "c", .schema = schema, .call = Echo.call });
    try reg.add(.{ .name = "mcp__s__t", .description = "m", .schema = schema, .untrusted = true, .call = Echo.call });
    const tenv: tool.Env = .{};
    const call = if (std.mem.eql(u8, name, "fetch_url"))
        try aa.dupe(u8, "<tool_call>\n<function=fetch_url>\n<parameter=url>\nhttps://example.org/new\n</parameter>\n</function>\n</tool_call>")
    else
        try std.fmt.allocPrint(aa, "<tool_call>\n<function={s}>\n</function>\n</tool_call>", .{name});
    var s: Script = .{ .tok = &tok, .replies = &.{ call, "done" } };
    var d: Allow = .{ .log = .{ .a = aa } };
    var ev: Events = .{ .a = aa };
    var o: loop.Outcome = .{ .arena = .init(testing.allocator) };
    defer o.deinit();
    o.tainted = tainted;
    if (allowed_url) |u| try o.allowUrl(u);
    try loop.runInto(&o, .{ .tok = &tok, .gen = .{ .ctx = &s, .step = Script.step }, .reg = &reg, .tenv = &tenv, .mode = mode, .parallel = parallel }, .{ .prompt = try tok.encode(aa, "hi"), .thinking = false, .conversation = "m1", .project_instructions = instructions_tainted }, if (can_ask) .{ .ctx = &d, .f = Allow.f, .tick = Allow.tick } else .{ .ctx = &ev, .f = Events.f, .can_ask = false });
    const log = if (can_ask) d.log.log.items else ev.log.items;
    return .{ .approvals = std.mem.count(u8, log, "\"type\":\"tool_approval\""), .ok = o.steps.len > 0 and o.steps[0].ok, .text = try a.dupe(u8, if (o.steps.len > 0) o.steps[0].text else ""), .starts = std.mem.count(u8, log, "\"type\":\"tool_start\""), .tainted = o.tainted };
}

/// How many approvals one call of `name` asks for in `mode`, with untrusted content in or not.
fn asks(name: []const u8, mode: @import("settings.zig").Mode, tainted: bool) !usize {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const r = try gateAsks(arena.allocator(), name, mode, tainted, true, null, false, false);
    try testing.expect(r.ok);
    return r.approvals;
}

test "approvals per tool per mode: the taint gate asks for new fetches and MCP in every mode" {
    // untainted: exactly as before (search/fetch free; the rest follow the mode)
    for ([_][]const u8{ "web_search", "fetch_url" }) |n| {
        try testing.expectEqual(@as(usize, 0), try asks(n, .manual, false));
        try testing.expectEqual(@as(usize, 0), try asks(n, .auto, false));
    }
    for ([_][]const u8{ "read_file", "run_code", "mcp__s__t" }) |n| try testing.expectEqual(@as(usize, 1), try asks(n, .manual, false));
    for ([_][]const u8{ "read_file", "run_code", "mcp__s__t" }) |n| try testing.expectEqual(@as(usize, 0), try asks(n, .auto, false));
    // tainted: web_search still free; fetch_url to a new URL and any MCP call ask
    // in every mode; everything else follows the mode as before
    try testing.expectEqual(@as(usize, 0), try asks("web_search", .manual, true));
    try testing.expectEqual(@as(usize, 0), try asks("web_search", .auto, true));
    try testing.expectEqual(@as(usize, 1), try asks("fetch_url", .manual, true));
    try testing.expectEqual(@as(usize, 1), try asks("fetch_url", .auto, true));
    try testing.expectEqual(@as(usize, 1), try asks("mcp__s__t", .manual, true));
    try testing.expectEqual(@as(usize, 1), try asks("mcp__s__t", .auto, true));
    for ([_][]const u8{ "read_file", "run_code" }) |n| {
        try testing.expectEqual(@as(usize, 1), try asks(n, .manual, true));
        try testing.expectEqual(@as(usize, 0), try asks(n, .auto, true));
    }
}

test "taint gate: an allowed URL does not ask, a new one does; instructions taint counts" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const url = "https://example.org/new";
    for ([_]@import("settings.zig").Mode{ .auto, .manual }) |mode| {
        // tainted + already-allowed URL: no prompt, runs
        var r = try gateAsks(a, "fetch_url", mode, true, true, url, false, false);
        try testing.expectEqual(@as(usize, 0), r.approvals);
        try testing.expect(r.ok);
        // tainted + new URL: one prompt, then runs on allow (also in parallel, via runRound)
        r = try gateAsks(a, "fetch_url", mode, true, true, null, false, false);
        try testing.expectEqual(@as(usize, 1), r.approvals);
        try testing.expect(r.ok);
        r = try gateAsks(a, "fetch_url", mode, true, true, null, false, true);
        try testing.expectEqual(@as(usize, 1), r.approvals);
        try testing.expect(r.ok);
        // untainted + new URL: unchanged, no prompt
        r = try gateAsks(a, "fetch_url", mode, false, true, null, false, false);
        try testing.expectEqual(@as(usize, 0), r.approvals);
        try testing.expect(r.ok);
    }
    // AGENTS.md/CLAUDE.md instructions in the prompt taint the turn from the start
    const ri = try gateAsks(a, "fetch_url", .auto, false, true, null, true, false);
    try testing.expectEqual(@as(usize, 1), ri.approvals);
    try testing.expect(ri.ok and ri.tainted);
    const rm = try gateAsks(a, "mcp__s__t", .auto, false, true, null, true, false);
    try testing.expectEqual(@as(usize, 1), rm.approvals);
    try testing.expect(rm.ok);
}

test "taint gate: a client that cannot ask is refused with the reason, nothing runs" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rf = try gateAsks(a, "fetch_url", .auto, true, false, null, false, false);
    try testing.expectEqual(@as(usize, 0), rf.approvals);
    try testing.expectEqual(@as(usize, 0), rf.starts); // never started
    try testing.expect(!rf.ok);
    try testing.expect(std.mem.indexOf(u8, rf.text, "blocked: this turn read untrusted content; fetch_url to example.org needs approval") != null);
    const rm = try gateAsks(a, "mcp__s__t", .auto, true, false, null, false, false);
    try testing.expect(!rm.ok and rm.starts == 0);
    try testing.expect(std.mem.indexOf(u8, rm.text, "blocked: this turn read untrusted content; mcp__s__t needs approval") != null);
    // instructions-tainted, no-ask client: same refusal
    const ri = try gateAsks(a, "fetch_url", .auto, false, false, null, true, false);
    try testing.expect(!ri.ok and ri.starts == 0);
    try testing.expect(std.mem.indexOf(u8, ri.text, "blocked: this turn read untrusted content; fetch_url to example.org") != null);
    // untainted + no-ask client in auto: unchanged, the fetch runs
    const ru = try gateAsks(a, "fetch_url", .auto, false, false, null, false, false);
    try testing.expect(ru.ok and ru.starts == 1);
    // tainted + allowed URL + no-ask client: runs (no approval needed)
    const ra = try gateAsks(a, "fetch_url", .auto, true, false, "https://example.org/new", false, false);
    try testing.expect(ra.ok and ra.starts == 1);
}

const Slow = struct {
    /// Tracks the most calls running at once (the overlap the harness did not have).
    running: std.atomic.Value(i64) = .init(0),
    peak: std.atomic.Value(i64) = .init(0),
    delay_ms: u64 = 0,
    serial_max: std.atomic.Value(i64) = .init(0),
    /// Deterministic overlap: a call blocks until `barrier_n` calls are in, then all
    /// proceed. A serial round can never reach it, so it waits out one bounded timeout
    /// (150 ms, once) and reports not-met — no wall-clock assertion anywhere.
    barrier_n: i64 = 0,
    in_barrier: std.atomic.Value(i64) = .init(0),
    barrier_met: std.atomic.Value(bool) = .init(false),

    fn bump(s: *Slow, ser: bool) void {
        const n = s.running.fetchAdd(1, .acq_rel) + 1;
        if (ser) {
            var cur = s.serial_max.load(.acquire);
            while (cur < n) {
                if (s.serial_max.cmpxchgStrong(cur, n, .acq_rel, .monotonic)) |c| {
                    cur = c;
                } else break;
            }
        } else while (true) {
            const cur = s.peak.load(.acquire);
            if (n <= cur or s.peak.cmpxchgStrong(cur, n, .acq_rel, .monotonic) == null) break;
        }
    }
    fn call(_: *const tool.Tool, c: *tool.Ctx, args: std.json.ObjectMap) anyerror!tool.Result {
        return .{ .text = try std.fmt.allocPrint(c.arena, "slow {s}", .{tool.str(args, "path") orelse "?"}), .summary = "Slow" };
    }
    fn work(s: *Slow, ser: bool, c: *tool.Ctx, args: std.json.ObjectMap) anyerror!tool.Result {
        s.bump(ser);
        defer _ = s.running.fetchSub(1, .acq_rel);
        if (s.barrier_n > 0) {
            // Count only calls in at once: arrive, wait for the full house, leave.
            // Serially the count never reaches barrier_n, each call times out alone.
            const inside = s.in_barrier.fetchAdd(1, .acq_rel) + 1;
            defer _ = s.in_barrier.fetchSub(1, .acq_rel);
            if (inside >= s.barrier_n) s.barrier_met.store(true, .release);
            var waited_ms: u64 = 0;
            while (s.in_barrier.load(.acquire) < s.barrier_n and waited_ms < 150) : (waited_ms += 2) {
                std.atomic.spinLoopHint();
                var ts: libc.timespec = .{ .sec = 0, .nsec = 2 * 1_000_000 };
                _ = libc.nanosleep(&ts, null);
            }
            if (s.in_barrier.load(.acquire) >= s.barrier_n) s.barrier_met.store(true, .release);
        } else if (s.delay_ms > 0) {
            const ts: libc.timespec = .{ .sec = @intCast(s.delay_ms / 1000), .nsec = @intCast((s.delay_ms % 1000) * 1_000_000) };
            _ = libc.nanosleep(&ts, null);
        }
        return call(undefined, c, args);
    }
};

fn tcalls(a: std.mem.Allocator, name: []const u8, paths: []const []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (paths) |p| try out.print(a, "<tool_call>\n<function={s}>\n<parameter=path>\n{s}\n</parameter>\n</function>\n</tool_call>", .{ name, p });
    return out.items;
}

test "parallel round: 3 calls meet at a barrier, order kept, run_code stays serial (deterministic)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    var slow: Slow = .{};
    const slowTool = struct {
        slow: *Slow,
        ser: bool,
        fn f(t: *const tool.Tool, c: *tool.Ctx, args: std.json.ObjectMap) anyerror!tool.Result {
            const s: *Slow = @ptrCast(@alignCast(t.ctx.?));
            _ = serTag(t);
            return s.work(serTag(t), c, args);
        }
        fn serTag(t: *const tool.Tool) bool {
            return std.mem.eql(u8, t.name, "run_code");
        }
    };
    _ = slowTool;
    try reg.add(.{ .name = "fetch_url", .description = "f", .schema = "{}", .verb = "Reading", .subject = "path", .free = true, .ctx = &slow, .call = struct {
        fn f(t: *const tool.Tool, c: *tool.Ctx, args: std.json.ObjectMap) anyerror!tool.Result {
            const s: *Slow = @ptrCast(@alignCast(t.ctx.?));
            return s.work(false, c, args);
        }
    }.f });
    try reg.add(.{ .name = "run_code", .description = "c", .schema = "{}", .verb = "Running", .serial = true, .ctx = &slow, .call = struct {
        fn f(t: *const tool.Tool, c: *tool.Ctx, args: std.json.ObjectMap) anyerror!tool.Result {
            const s: *Slow = @ptrCast(@alignCast(t.ctx.?));
            return s.work(true, c, args);
        }
    }.f });
    const tenv: tool.Env = .{};
    const round = try tcalls(a, "fetch_url", &.{ "a", "b", "c" });
    const run2 = try tcalls(a, "run_code", &.{ "x", "y" });
    const run3 = try std.fmt.allocPrint(a, "{s}{s}done", .{ round, run2 });
    // Deterministic overlap: each call blocks until 3 are in at once. Serially that
    // never happens (one bounded wait per call, then it proceeds); in parallel all
    // 3 meet. No assertion below reads a clock.
    slow.barrier_n = 3;
    // serial: the barrier is never met, peak stays 1
    var s1: Script = .{ .tok = &tok, .replies = &.{ round, "done" } };
    var e1: Events = .{ .a = a };
    slow.running.store(0, .release);
    slow.peak.store(0, .release);
    slow.in_barrier.store(0, .release);
    slow.barrier_met.store(false, .release);
    var o1 = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &s1, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &e1, .f = Events.f });
    defer o1.deinit();
    try testing.expectEqual(@as(usize, 3), o1.steps.len);
    try testing.expectEqualStrings("slow a", o1.steps[0].text);
    try testing.expectEqualStrings("slow b", o1.steps[1].text);
    try testing.expectEqualStrings("slow c", o1.steps[2].text);
    try testing.expectEqual(@as(i64, 1), slow.peak.load(.acquire));
    try testing.expect(!slow.barrier_met.load(.acquire));
    // parallel (harness): all 3 are in at once, so the barrier is met; order kept
    var s2: Script = .{ .tok = &tok, .replies = &.{ round, "done" } };
    var e2: Events = .{ .a = a };
    slow.running.store(0, .release);
    slow.peak.store(0, .release);
    slow.serial_max.store(0, .release);
    slow.in_barrier.store(0, .release);
    slow.barrier_met.store(false, .release);
    var o2 = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &s2, .step = Script.step }, .reg = &reg, .tenv = &tenv, .parallel = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &e2, .f = Events.f });
    defer o2.deinit();
    try testing.expectEqual(@as(usize, 3), o2.steps.len);
    try testing.expectEqualStrings("slow a", o2.steps[0].text);
    try testing.expectEqualStrings("slow b", o2.steps[1].text);
    try testing.expectEqualStrings("slow c", o2.steps[2].text);
    try testing.expect(slow.barrier_met.load(.acquire));
    try testing.expectEqual(@as(i64, 3), slow.peak.load(.acquire));
    // run_code in a parallel round: serial calls never overlap, even beside fetchers;
    // give them their own short delay so any overlap would show in serial_max
    slow.barrier_n = 0;
    slow.delay_ms = 30;
    slow.in_barrier.store(0, .release);
    slow.barrier_met.store(false, .release);
    var s3: Script = .{ .tok = &tok, .replies = &.{ run3, "done" } };
    var e3: Events = .{ .a = a };
    slow.running.store(0, .release);
    slow.serial_max.store(0, .release);
    var o3 = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &s3, .step = Script.step }, .reg = &reg, .tenv = &tenv, .parallel = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &e3, .f = Events.f });
    defer o3.deinit();
    try testing.expectEqual(@as(usize, 5), o3.steps.len);
    try testing.expectEqualStrings("slow x", o3.steps[3].text);
    try testing.expectEqualStrings("slow y", o3.steps[4].text);
    try testing.expectEqual(@as(i64, 1), slow.serial_max.load(.acquire));
}

test "run_code through the loop: real code in the sandbox, its files, no host files" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    if (builtins.sandbox.check(a, testing.io) != null) return error.SkipZigTest;
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try files_test.tmpStore(a, &tmp);
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try builtins.addAll(&reg);
    const tenv: tool.Env = .{ .io = testing.io, .store = &store };
    const py = "<tool_call>\n<function=run_code>\n<parameter=language>\npython\n</parameter>\n<parameter=code>\nopen('sq.txt','w').write(str(sum(i*i for i in range(10))))\nprint('sum', 285)\n</parameter>\n</function>\n</tool_call>";
    const sh = "<tool_call>\n<function=run_code>\n<parameter=language>\nbash\n</parameter>\n<parameter=code>\ncat sq.txt; cat /etc/passwd ~/.ssh/id_rsa\n</parameter>\n</function>\n</tool_call>";
    var script: Script = .{ .tok = &tok, .replies = &.{ py, sh, "done" } };
    var ev: Events = .{ .a = a };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false, .conversation = "c1" }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 2), o.steps.len);
    try testing.expect(o.steps[0].ok and std.mem.indexOf(u8, o.steps[0].text, "stdout:\nsum 285\n") != null);
    try testing.expectEqualStrings("/zinc/files/w/c1/sq.txt", o.steps[0].files[0].url);
    // the workspace persists between calls; the host's files do not exist inside
    try testing.expect(!o.steps[1].ok);
    try testing.expect(std.mem.indexOf(u8, o.steps[1].text, "stdout:\n285") != null);
    try testing.expect(std.mem.indexOf(u8, o.steps[1].text, "root:") == null);
    try testing.expectEqualStrings("done", o.content);
}

// Speculative search (search while thinking): a scripted generator that streams a
// quoted query in reasoning, then calls web_search. The real webSearch runs against
// the fake engine; its request count is the fake's, via the prefetch search_fn.
const SearchScript = struct {
    tok: *const @import("../tok/bpe.zig").Tokenizer,
    replies: []const []const u8,
    i: usize = 0,
    fn step(ctx: *anyopaque, a: std.mem.Allocator, _: []const u32, _: loop.Choice, sink: loop.Sink) anyerror!loop.StepOut {
        const s: *SearchScript = @ptrCast(@alignCast(ctx));
        const idx = @min(s.i, s.replies.len - 1);
        const text = s.replies[idx];
        s.i += 1;
        // stream reasoning in two chunks, so the cue+quote can straddle a chunk;
        // the tool call itself is never reasoning, so it is not split.
        const call_at = std.mem.indexOf(u8, text, "<tool_call>") orelse text.len;
        const split = if (call_at > 0) std.mem.indexOf(u8, text[0..call_at], "\x00") else null;
        if (split) |at| {
            try sink.send(.{ .reasoning = text[0..at] });
            try sink.send(.{ .reasoning = text[at + 1 .. call_at] });
        } else if (call_at > 0) try sink.send(.{ .reasoning = text[0..call_at] });
        var calls: std.ArrayList([]const u8) = .empty;
        var rest = text;
        while (std.mem.indexOf(u8, rest, "<tool_call>")) |at| {
            const end = std.mem.indexOf(u8, rest, "</tool_call>").?;
            try calls.append(a, rest[at + "<tool_call>".len .. end]);
            rest = rest[end + "</tool_call>".len ..];
        }
        const ids = try s.tok.encode(a, text);
        return .{ .ids = ids, .calls = calls.items };
    }
};

fn searchCall(a: std.mem.Allocator, q: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "<tool_call>\n<function=web_search>\n<parameter=query>\n{s}\n</parameter>\n</function>\n</tool_call>", .{q});
}

test "search while thinking: a matching call uses the prefetch, a different one searches, off stays off" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "web_search", .description = "s", .schema = webtools.search_schema, .verb = "Searching", .subject = "query", .untrusted = true, .free = true, .call = webtools.webSearch });
    const mk = struct {
        fn tenv(p: *prefetch.Prefetch, off: bool) tool.Env {
            return .{ .io = std.testing.io, .web = .{ .allow_private = true, .pace_ms = 0, .timeout_ms = 3000 }, .search_off = off, .prefetch = p };
        }
    }.tenv;
    // matching: reasoning says search for "zig release notes", the call asks that
    {
        var p: prefetch.Prefetch = .{ .search_fn = fakeSearch };
        const tenv = mk(&p, false);
        var s: SearchScript = .{ .tok = &tok, .replies = &.{ try std.fmt.allocPrint(a, "I should search for \x00\"zig release notes\" first.\n{s}", .{try searchCall(a, "zig release notes")}), "done" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &s, .step = SearchScript.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = true }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        defer p.join();
        try testing.expectEqual(@as(usize, 1), p.fired);
        try testing.expect(o.steps.len == 1 and o.steps[0].ok);
        try testing.expect(std.mem.indexOf(u8, o.steps[0].text, "example.org/a") != null);
    }
    // non-matching: the call asks something else; the prefetch is discarded (fired once, spent)
    {
        var p: prefetch.Prefetch = .{ .search_fn = fakeSearch };
        const tenv = mk(&p, false);
        var s: SearchScript = .{ .tok = &tok, .replies = &.{ try std.fmt.allocPrint(a, "Let me search for \x00\"zig release notes\" first.\n{s}", .{try searchCall(a, "python packed arrays")}), "done" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &s, .step = SearchScript.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = true }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        defer p.join();
        try testing.expectEqual(@as(usize, 1), p.fired); // fired once for the thought query
        try testing.expect(o.steps.len == 1); // the real call still ran (chain, no network in test)
    }
    // off switch: search_off means the detector never fires
    {
        var p: prefetch.Prefetch = .{ .search_fn = fakeSearch };
        const tenv = mk(&p, true);
        var s: SearchScript = .{ .tok = &tok, .replies = &.{ "I should search for \x00\"zig release notes\"。", "done" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &s, .step = SearchScript.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = true }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 0), p.fired);
    }
    // unwired (no Env.prefetch): nothing fires; the real call still searches
    {
        var p: prefetch.Prefetch = .{ .search_fn = fakeSearch };
        const tenv: tool.Env = .{ .io = std.testing.io, .web = .{ .allow_private = true, .pace_ms = 0, .timeout_ms = 3000 } };
        var s: SearchScript = .{ .tok = &tok, .replies = &.{ try std.fmt.allocPrint(a, "I should search for \x00\"zig release notes\" first.\n{s}", .{try searchCall(a, "zig release notes")}), "done" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &s, .step = SearchScript.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = true }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        defer p.join();
        try testing.expectEqual(@as(usize, 0), p.fired);
    }
}

test "description arg: ignored by the tool, carried on the step and the events" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const with_desc = "<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n<parameter=description>\nRead the notes file\n</parameter>\n</function>\n</tool_call>";
    var script: Script = .{ .tok = &tok, .replies = &.{ with_desc, call_rf, "done" } };
    var ev: Events = .{ .a = a };
    const tenv: tool.Env = .{};
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 2), o.steps.len);
    try testing.expectEqualStrings("Read the notes file", o.steps[0].description);
    try testing.expectEqualStrings("", o.steps[1].description); // without it still runs
    try testing.expect(std.mem.indexOf(u8, ev.log.items, "\"description\":\"Read the notes file\"") != null);
    const stored = try std.json.Stringify.valueAlloc(a, o.steps, .{});
    try testing.expect(std.mem.indexOf(u8, stored, "\"description\":\"Read the notes file\"") != null);
}

test "streamed prefill: parallel env with one call streams; a never-begun streamer stops the step's streaming" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "slow", .description = "s", .schema = "{}", .call = StreamSlow.callSlow });
    try reg.add(.{ .name = "warm_code", .description = "w", .schema = "{}", .call = StreamSlow.callWarm });
    const warm_call = "<tool_call>\n<function=warm_code>\n</function>\n</tool_call>";
    const tenv: tool.Env = .{ .max_result = 1 << 20 };
    // parallel env, single call: must stream (the harness single-call fast path)
    {
        var rec: Rec = .{};
        defer rec.deinit();
        var script: Script = .{ .tok = &tok, .replies = &.{ slow_call, "done" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller(), .parallel = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 1), rec.begins);
        try testing.expectEqual(@as(usize, 1), rec.finishes);
        try testing.expect(rec.fed.items.len > 10);
    }
    // warm (never emits, never begins) then slow in the same step: the slow
    // call must NOT begin on the never-begun streamer's empty base
    {
        var rec: Rec = .{};
        defer rec.deinit();
        var script: Script = .{ .tok = &tok, .replies = &.{ warm_call ++ slow_call, "done" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller(), .parallel = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 2), o.steps.len);
        try testing.expectEqual(@as(usize, 0), rec.begins);
        try testing.expectEqual(@as(usize, 0), rec.finishes);
    }
}

const OrderRec = struct {
    a: std.mem.Allocator,
    seq: std.ArrayList(u8) = .empty,
    fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const o: *OrderRec = @ptrCast(@alignCast(ctx));
        switch (ev) {
            .zinc => |z| {
                if (std.mem.indexOf(u8, z, "\"tool_start\"") != null) try o.seq.append(o.a, 'S');
                if (std.mem.indexOf(u8, z, "\"tool_end\"") != null) try o.seq.append(o.a, 'E');
            },
            .step => try o.seq.append(o.a, 'P'),
            else => {},
        }
    }
};

test "serial step events interleave: each .step right after its call, before the next runs" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "slow", .description = "s", .schema = "{}", .call = StreamSlow.callSlow });
    try reg.add(.{ .name = "other", .description = "o", .schema = "{}", .call = StreamSlow.callSlow });
    const other_call = "<tool_call>\n<function=other>\n</function>\n</tool_call>";
    const tenv: tool.Env = .{ .max_result = 1 << 20 };
    var script: Script = .{ .tok = &tok, .replies = &.{ slow_call ++ other_call, "done" } };
    var ord: OrderRec = .{ .a = a };
    defer ord.seq.deinit(a);
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ord, .f = OrderRec.f });
    defer o.deinit();
    // S E P S E P: each step event right after its tool_end, before the next call
    try testing.expectEqualStrings("SEPSEP", ord.seq.items);
}

test "a sink failure on .step after streaming rolls back and joins the worker" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "slow", .description = "s", .schema = "{}", .call = StreamSlow.callSlow });
    const tenv: tool.Env = .{ .max_result = 1 << 20 };
    var rec: Rec = .{};
    defer rec.deinit();
    var script: Script = .{ .tok = &tok, .replies = &.{ slow_call, "done" } };
    var ev: Events = .{ .a = a, .fail_on = "slow" };
    try testing.expectError(error.Boom, loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller() }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f }));
    // the streamed tokens were rolled back before the error escaped (never
    // freed under a running worker)
    try testing.expectEqual(@as(usize, 1), rec.rollbacks);
}

test "runRound carries harness_warm into the parallel ctx" {
    const WarmSeen = struct {
        fn call(_: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
            return .{ .text = try c.arena.dupe(u8, if (c.harness_warm) "warm" else "cold"), .summary = "s" };
        }
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "warm_code", .description = "w", .schema = "{}", .call = WarmSeen.call });
    try reg.add(.{ .name = "slow", .description = "s", .schema = "{}", .call = StreamSlow.callSlow });
    const tenv: tool.Env = .{ .max_result = 1 << 20 };
    const warm_call = "<tool_call>\n<function=warm_code>\n</function>\n</tool_call>";
    const other_call = "<tool_call>\n<function=slow>\n</function>\n</tool_call>";
    var script: Script = .{ .tok = &tok, .replies = &.{ warm_call ++ other_call, "done" } };
    var ev: Events = .{ .a = a };
    var o: loop.Outcome = .{ .arena = .init(testing.allocator), .harness_warm = true };
    defer o.deinit();
    try loop.runInto(&o, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .parallel = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    try testing.expectEqual(@as(usize, 2), o.steps.len);
    try testing.expectEqualStrings("warm", o.steps[0].text);
}

test "streamed prefill: after a call that did not stream, the rest of the step does not stream" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "warm_code", .description = "w", .schema = "{}", .call = StreamSlow.callWarm });
    try reg.add(.{ .name = "slow", .description = "s", .schema = "{}", .call = StreamSlow.callSlow });
    const warm_call = "<tool_call>\n<function=warm_code>\n</function>\n</tool_call>";
    var rec: Rec = .{};
    defer rec.deinit();
    // one serial step: the warm call never begins, so the slow call after it must not stream either
    var script: Script = .{ .tok = &tok, .replies = &.{ warm_call ++ slow_call, "done" } };
    var ev: Events = .{ .a = a };
    const tenv: tool.Env = .{ .max_result = 1 << 20 };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .prefill = rec.prefiller(), .parallel = false }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 2), o.steps.len);
    try testing.expectEqual(@as(usize, 0), rec.begins);
    try testing.expect(o.steps[0].ok and o.steps[1].ok);
}

/// A sink whose stop flag the test (or a tool) sets: what Tap.stopped reads in a conversation.
const Stopper = struct {
    log: Events,
    flag: std.atomic.Value(bool) = .init(false),
    /// set the flag when this zinc event type goes out (the user presses Stop then)
    on: ?[]const u8 = null,
    fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const s: *Stopper = @ptrCast(@alignCast(ctx));
        try Events.f(&s.log, ev);
        if (s.on) |w| if (ev == .zinc and std.mem.indexOf(u8, ev.zinc, w) != null) s.flag.store(true, .release);
    }
    fn stopped(ctx: *anyopaque) bool {
        const s: *Stopper = @ptrCast(@alignCast(ctx));
        return s.flag.load(.acquire);
    }
    fn sink(s: *Stopper) loop.Sink {
        return .{ .ctx = s, .f = f, .stopped = stopped };
    }
};

/// A tool that presses Stop while it runs (its ctx: the flag).
fn pressStop(t: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
    const flag: *std.atomic.Value(bool) = @ptrCast(@alignCast(t.ctx.?));
    flag.store(true, .release);
    return .{ .text = try c.arena.dupe(u8, "ran"), .summary = "Ran" };
}

const call_stop = "<tool_call>\n<function=stopper>\n</function>\n</tool_call>";

test "stop: while a call runs the rest are cancelled, nothing more is generated, the ids answer every call" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    const tenv: tool.Env = .{};
    // serial (/v1) and parallel (harness; the tools run alone, in order, as run_code does)
    for ([_]bool{ false, true }) |parallel| {
        var st: Stopper = .{ .log = .{ .a = a } };
        var reg: tool.Registry = .{ .gpa = testing.allocator };
        defer reg.deinit();
        try setup(&reg);
        try reg.add(.{ .name = "stopper", .description = "s", .schema = "{}", .verb = "Running", .serial = true, .ctx = &st.flag, .call = pressStop });
        const prompt = try tok.encode(a, "hi");
        var script: Script = .{ .tok = &tok, .replies = &.{ call_stop ++ call_rf, "done" } };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .parallel = parallel }, .{ .prompt = prompt, .thinking = false }, st.sink());
        defer o.deinit();
        try testing.expect(o.stopped);
        try testing.expectEqualStrings("stop", o.finish());
        try testing.expectEqual(@as(usize, 1), script.prompts.items.len); // no step after the stop
        try testing.expectEqual(@as(usize, 2), o.steps.len);
        try testing.expect(o.steps[0].ok);
        try testing.expectEqualStrings("Stopped by the user", o.steps[1].summary);
        try testing.expectEqualStrings("Stopped by the user: the call was not run.", o.steps[1].text);
        try testing.expect(o.ids_steps);
        try testing.expectEqualStrings(call_stop ++ call_rf ++ "<|im_end|>\n<|im_start|>tool\nran\n<|im_end|>\n<|im_start|>tool\nStopped by the user: the call was not run.\n<|im_end|>\n<|im_start|>assistant\n<think></think>", try tok.decode(a, o.ids[prompt.len..]));
        // the cancelled call never started; if it had (parallel: tool_start in phase 1), its end has the same id
        if (std.mem.indexOf(u8, st.log.log.items, "\"name\":\"read_file\"")) |_| {
            const want = try std.fmt.allocPrint(a, "\"type\":\"tool_end\",\"id\":\"{s}\"", .{o.steps[1].id});
            try testing.expect(std.mem.indexOf(u8, st.log.log.items, want) != null);
        }
    }
}

test "stop: during the generation its calls are cancelled, never run; before it nothing is generated" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    {
        var st: Stopper = .{ .log = .{ .a = a } };
        var script: Script = .{ .tok = &tok, .replies = &.{ "Looking." ++ call_rf, "done" }, .flag = &st.flag }; // pressed mid-step
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = true }, st.sink());
        defer o.deinit();
        try testing.expect(o.stopped);
        try testing.expectEqual(@as(usize, 1), script.prompts.items.len);
        try testing.expectEqual(@as(usize, 1), o.steps.len);
        try testing.expectEqualStrings("Stopped by the user", o.steps[0].summary);
        try testing.expect(std.mem.indexOf(u8, st.log.log.items, "tool_start") == null); // never ran
        try testing.expectEqualStrings("Looking." ++ call_rf ++ "<|im_end|>\n<|im_start|>tool\nStopped by the user: the call was not run.\n<|im_end|>\n<|im_start|>assistant\n<think></think>", try tok.decode(a, o.ids[prompt.len..]));
    }
    {
        // stopped in its thinking: the ids close it, as the stored reasoning renders
        var st: Stopper = .{ .log = .{ .a = a } };
        var script: Script = .{ .tok = &tok, .replies = &.{"Hmm, let me"}, .flag = &st.flag, .open_think = true };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = true }, st.sink());
        defer o.deinit();
        try testing.expect(o.stopped);
        try testing.expectEqualStrings("Hmm, let me</think>", try tok.decode(a, o.ids[prompt.len..]));
    }
    {
        var st: Stopper = .{ .log = .{ .a = a } };
        st.flag.store(true, .release); // stopped while pasted URLs were fetched
        var script: Script = .{ .tok = &tok, .replies = &.{"done"} };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = false }, st.sink());
        defer o.deinit();
        try testing.expect(o.stopped);
        try testing.expectEqual(@as(usize, 0), script.prompts.items.len);
        try testing.expectEqual(@as(usize, 0), o.gens.len);
    }
}

test "stop: an approval wait ends at once, the call stopped, not denied" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    var st: Stopper = .{ .log = .{ .a = a }, .on = "\"type\":\"tool_approval\"" };
    var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "done" } };
    const t0 = @import("../sys/os.zig").monoNs();
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .mode = .manual, .approval_timeout_ms = 5000 }, .{ .prompt = prompt, .thinking = false, .conversation = "c11" }, st.sink());
    defer o.deinit();
    try testing.expect((@import("../sys/os.zig").monoNs() - t0) / std.time.ns_per_ms < 1000);
    try testing.expect(o.stopped);
    try testing.expectEqual(@as(usize, 1), script.prompts.items.len);
    try testing.expectEqualStrings("Stopped by the user", o.steps[0].summary);
    try testing.expectEqualStrings(call_rf ++ "<|im_end|>\n<|im_start|>tool\nStopped by the user: the call was not run.\n<|im_end|>\n<|im_start|>assistant\n<think></think>", try tok.decode(a, o.ids[prompt.len..]));
}

test "a cut reply's repeated calls and a doom stop: the ids answer every call they hold" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    {
        // one call written three times by a looping reply cut by a cap: run once, one card,
        // but each repeat gets a tool turn (before: 3 calls, 1 result)
        var reg: tool.Registry = .{ .gpa = testing.allocator };
        defer reg.deinit();
        try setup(&reg);
        var script: Script = .{ .tok = &tok, .replies = &.{call_rf ++ call_rf ++ call_rf}, .truncated = true };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .parallel = true }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 1), o.steps.len);
        const ids = try tok.decode(a, o.ids[prompt.len..]);
        try testing.expectEqual(@as(usize, 3), std.mem.count(u8, ids, "<tool_call>"));
        try testing.expectEqual(@as(usize, 3), std.mem.count(u8, ids, "<|im_start|>tool\n"));
        try testing.expectEqual(@as(usize, 2), std.mem.count(u8, ids, "the same call came earlier in this reply"));
    }
    {
        // the doom guard's stop: the third failure's result is in the ids, then the note
        // (before: the ids ended in that call, unanswered, and the note was not in them)
        const Fail = struct {
            fn call(_: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
                return .{ .ok = false, .text = try c.arena.dupe(u8, "nope"), .summary = "failed" };
            }
        };
        var reg: tool.Registry = .{ .gpa = testing.allocator };
        defer reg.deinit();
        try reg.add(.{ .name = "read_file", .description = "read", .schema = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}", .verb = "Reading", .subject = "path", .call = Fail.call });
        var script: Script = .{ .tok = &tok, .replies = &.{call_rf} };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .max_steps = 6, .doom_guard = true }, .{ .prompt = prompt, .thinking = true }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 3), o.steps.len);
        try testing.expect(o.ids_steps);
        const ids = try tok.decode(a, o.ids[prompt.len..]);
        try testing.expectEqual(@as(usize, 3), std.mem.count(u8, ids, "<tool_call>"));
        try testing.expectEqual(@as(usize, 3), std.mem.count(u8, ids, "<|im_start|>tool\n"));
        try testing.expect(std.mem.endsWith(u8, ids, "<|im_start|>assistant\n<think></think>\n\n[Stopped: the same tool call kept failing in a loop. Try a different approach.]"));
        // the note rides the last reply's part too (a stored conversation renders from it)
        try testing.expect(std.mem.endsWith(u8, o.content_parts[o.content_parts.len - 1], "Try a different approach.]"));
    }
}
test "harness: unknown tool is counted, fed back as a tool error, and the turn continues" {
    const tf = @import("../server/tool_fail.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const bad = "<tool_call>\n<function=reed_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>";
    var script: Script = .{ .tok = &tok, .replies = &.{ bad, "fixed" } };
    var ev: Events = .{ .a = a };
    const before = tf.counts();
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .harness = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqualStrings("fixed", o.content);
    try std.testing.expectEqual(@as(usize, 0), o.client_calls.len);
    try std.testing.expectEqual(@as(u64, before[1] + 1), tf.counts()[1]);
    const p1 = try tok.decode(a, script.prompts.items[1]);
    try testing.expect(std.mem.indexOf(u8, p1, "no tool named 'reed_file'") != null);
    try testing.expect(std.mem.indexOf(u8, p1, "available: read_file") != null);
}

test "harness: schema mismatch is counted, fed back, and the tool never runs" {
    const tf = @import("../server/tool_fail.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    // path is declared string; the model sends it as an integer via JSON form
    var script: Script = .{ .tok = &tok, .replies = &.{ "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":42}}</tool_call>", "done" } };
    var ev: Events = .{ .a = a };
    const before = tf.counts();
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .harness = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqualStrings("done", o.content);
    try std.testing.expectEqual(@as(u64, before[2] + 1), tf.counts()[2]);
    try std.testing.expectEqual(@as(usize, 1), o.steps.len);
    try testing.expect(!o.steps[0].ok);
    try testing.expect(std.mem.indexOf(u8, o.steps[0].text, "expected string") != null);
}

test "harness: a dropped builtin parameter is counted and fed back, never run" {
    const tf = @import("../server/tool_fail.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const bad = "<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n<parameter=x>\n1\n</function>\n</tool_call>";
    var script: Script = .{ .tok = &tok, .replies = &.{ bad, "recovered" } };
    var ev: Events = .{ .a = a };
    const before = tf.counts();
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .harness = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqualStrings("recovered", o.content);
    try testing.expectEqual(@as(usize, 0), o.steps.len);
    try testing.expectEqual(@as(u64, before[0] + 1), tf.counts()[0]);
    const p1 = try tok.decode(a, script.prompts.items[1]);
    try testing.expect(std.mem.indexOf(u8, p1, "could not be parsed") != null);
}

test "harness: in-thinking and truncated drops are fed back as tool errors" {
    const tf = @import("../server/tool_fail.zig");
    for ([_]struct { dropped: []const u8, want: []const u8, kind: usize }{ .{ .dropped = "in_thinking", .want = "inside <think>", .kind = 4 }, .{ .dropped = "truncated", .want = "cut off", .kind = 3 } }) |tc| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var tok = try fixture.tokenizer(testing.allocator);
        defer tok.deinit();
        var reg: tool.Registry = .{ .gpa = testing.allocator };
        defer reg.deinit();
        try setup(&reg);
        const tenv: tool.Env = .{};
        var script: Script = .{ .tok = &tok, .replies = &.{ "thinking", "answered" }, .dropped_first = tc.dropped };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .harness = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expect(std.mem.endsWith(u8, o.content, "answered")); // first reply's text precedes it
        _ = tf;
        const p1 = try tok.decode(a, script.prompts.items[1]);
        try testing.expect(std.mem.indexOf(u8, p1, tc.want) != null);
    }
}

test "api turn: an unknown name still routes to the client, uncounted" {
    const tf = @import("../server/tool_fail.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    var script: Script = .{ .tok = &tok, .replies = &.{"<tool_call>\n<function=mine>\n</function>\n</tool_call>"} };
    var ev: Events = .{ .a = a };
    const before = tf.counts();
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 1), o.client_calls.len);
    try std.testing.expectEqual(@as(u64, before[1]), tf.counts()[1]);
}

test "harness review: bad call + offered client tool never leaks the pseudo-call; the client call stands" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const offered = try std.json.parseFromSliceLeaky(std.json.Value, a, "[{\"type\":\"function\",\"function\":{\"name\":\"mine\"}}]", .{});
    var script: Script = .{ .tok = &tok, .replies = &.{"<tool_call>\n<function=reed_file>\n</function>\n</tool_call><tool_call>\n<function=mine>\n</function>\n</tool_call>"} };
    var ev: Events = .{ .a = a };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .harness = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false, .tools = offered }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 1), o.client_calls.len);
    try testing.expectEqualStrings("mine", o.client_calls[0].name);
    try testing.expect(std.mem.indexOf(u8, ev.log.items, "__tool_error__") == null);
}

test "harness review: bad call on the last step is answered in the ids and nothing more generates" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    var script: Script = .{ .tok = &tok, .replies = &.{ "<tool_call>\n<function=reed_file>\n</function>\n</tool_call>", "more" } };
    var ev: Events = .{ .a = a };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .harness = true, .max_steps = 1 }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 1), script.prompts.items.len);
    try testing.expectEqual(@as(usize, 0), o.client_calls.len);
    const ids = try tok.decode(a, o.ids[prompt.len..]);
    try testing.expect(std.mem.indexOf(u8, ids, "no tool named 'reed_file'") != null);
    try testing.expect(std.mem.indexOf(u8, ev.log.items, "__tool_error__") == null);
}

test "harness review: schema accepts nullable, untyped and union-typed arguments" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "maybe", .description = "m", .schema = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":[\"string\",\"null\"]},\"n\":{}}}", .call = Echo.call });
    const tenv: tool.Env = .{};
    var script: Script = .{ .tok = &tok, .replies = &.{ "<tool_call>{\"name\":\"maybe\",\"arguments\":{\"path\":null,\"n\":42}}</tool_call>", "done" } };
    var ev: Events = .{ .a = a };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .harness = true }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 1), o.steps.len);
    try testing.expect(o.steps[0].ok);
}

test "harness review: a truncated step feeds its drop back once, then ends (no extra generation)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    var script: Script = .{ .tok = &tok, .replies = &.{ "thinking", "answered" }, .dropped_first = "truncated", .truncated = true };
    var ev: Events = .{ .a = a };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .harness = true }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 1), script.prompts.items.len);
    const ids = try tok.decode(a, o.ids[prompt.len..]);
    try testing.expect(std.mem.indexOf(u8, ids, "cut off before it finished") != null);
}
