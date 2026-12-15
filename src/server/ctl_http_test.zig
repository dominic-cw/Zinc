//! The control-tag cases (tok/ctl_cases.zig) through every HTTP emitter, live and buffered,
//! for OpenAI, Anthropic and Responses, and through the tool loop: the session's runner
//! replays a case's real Qwen4 ids, and each client sees what the reference parse sees.
const std = @import("std");
const testing = std.testing;
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const agent = @import("agent.zig");
const engine = @import("../engine/model.zig");
const cc = @import("../tok/ctl_cases.zig");
const tools = @import("../tools/tools.zig");
const Value = std.json.Value;

/// Replays `ids` as the reply, ending at the stop id as the engine does (unreported).
pub const Script = struct {
    ids: []const u32 = &.{},
    /// later generations (the tool loop's next steps) answer this instead
    then: []const u32 = &.{},
    n: usize = 0,

    pub fn runner(s: *Script) engine.Session.Runner {
        return .{ .ctx = s, .f = run };
    }
    fn run(ctx: *anyopaque, _: *engine.Session, _: std.mem.Allocator, _: []const u32, max: usize, stop: ?u32, _: @import("../tok/sampler.zig").SampleParams, cb_ctx: *anyopaque, cb: *const fn (*anyopaque, u32) anyerror!void) anyerror!usize {
        const s: *Script = @ptrCast(@alignCast(ctx));
        const ids = if (s.n == 0) s.ids else s.then;
        s.n += 1;
        var k: usize = 0;
        for (ids) |id| {
            if (id == stop or k == max) break;
            try cb(cb_ctx, id);
            k += 1;
        }
        return k;
    }
};

const Fixture = struct {
    ckpt: engine.Checkpoint,
    model: engine.Model,
    session: engine.Session,
    tok: @import("../tok/bpe.zig").Tokenizer,

    fn init(f: *Fixture) !void {
        const gpa = testing.allocator;
        f.ckpt = engine.Checkpoint.init(gpa);
        try f.ckpt.addSafetensors(engine.testdata.model);
        f.model = try engine.Model.init(gpa, &f.ckpt, engine.testdata.config);
        f.session = try engine.Session.init(gpa, &f.model, null);
        f.session.max_context = 4096;
        f.tok = try cc.tokenizer(gpa);
        try http.ignoreSigpipe(null);
    }
    fn deinit(f: *Fixture) void {
        f.tok.deinit();
        f.session.deinit();
        f.model.deinit();
        f.ckpt.deinit();
    }
};

const Api = enum { openai, anthropic, responses };

fn request(a: std.mem.Allocator, api: Api, stream: bool, thinking: bool) ![]const u8 {
    const off = if (thinking) "" else "\"chat_template_kwargs\":{\"enable_thinking\":false},";
    const s = if (stream) "true" else "false";
    const route, const body = switch (api) {
        .openai => .{ "/v1/chat/completions", try std.fmt.allocPrint(a, "{{{s}\"stream\":{s},\"max_tokens\":400,\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}", .{ off, s }) },
        .anthropic => .{ "/v1/messages", try std.fmt.allocPrint(a, "{{{s}\"stream\":{s},\"model\":\"m\",\"max_tokens\":400,\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}", .{ off, s }) },
        .responses => .{ "/v1/responses", try std.fmt.allocPrint(a, "{{{s}\"stream\":{s},\"max_output_tokens\":400,\"input\":\"hi\"}}", .{ off, s }) },
    };
    return std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ route, body.len, body });
}

fn str(v: ?Value) []const u8 {
    const x = v orelse return "";
    return if (x == .string) x.string else "";
}

fn get(v: Value, key: []const u8) ?Value {
    return if (v == .object) v.object.get(key) else null;
}

fn items(v: ?Value) []const Value {
    const x = v orelse return &.{};
    return if (x == .array) x.array.items else &.{};
}

/// Each `data:` line's JSON (not [DONE]).
fn events(a: std.mem.Allocator, body: []const u8) ![]const Value {
    var out: std.ArrayList(Value) = .empty;
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: ") or std.mem.eql(u8, line, "data: [DONE]")) continue;
        try out.append(a, try std.json.parseFromSliceLeaky(Value, a, line["data: ".len..], .{}));
    }
    return out.items;
}

/// What a client of `api` reads from the reply body.
fn read(a: std.mem.Allocator, api: Api, stream: bool, body: []const u8) !cc.Got {
    var r: std.ArrayList(u8) = .empty;
    var t: std.ArrayList(u8) = .empty;
    var calls: std.ArrayList(cc.GotCall) = .empty;
    var args: std.ArrayList(std.ArrayList(u8)) = .empty;
    const whole: ?Value = if (stream) null else try std.json.parseFromSliceLeaky(Value, a, body, .{});
    switch (api) {
        .openai => if (whole) |v| {
            const m = get(items(get(v, "choices"))[0], "message").?;
            try r.appendSlice(a, str(get(m, "reasoning_content")));
            try t.appendSlice(a, str(get(m, "content")));
            for (items(get(m, "tool_calls"))) |c| try calls.append(a, .{ .name = str(get(get(c, "function").?, "name")), .arguments = str(get(get(c, "function").?, "arguments")) });
        } else for (try events(a, body)) |e| {
            const ch = items(get(e, "choices"));
            if (ch.len == 0) continue;
            const d = get(ch[0], "delta") orelse continue;
            try r.appendSlice(a, str(get(d, "reasoning_content")));
            try t.appendSlice(a, str(get(d, "content")));
            for (items(get(d, "tool_calls"))) |c| try calls.append(a, .{ .name = str(get(get(c, "function").?, "name")), .arguments = str(get(get(c, "function").?, "arguments")) });
        },
        .anthropic => if (whole) |v| {
            for (items(get(v, "content"))) |b| {
                const kind = str(get(b, "type"));
                if (std.mem.eql(u8, kind, "thinking")) try r.appendSlice(a, str(get(b, "thinking")));
                if (std.mem.eql(u8, kind, "text")) try t.appendSlice(a, str(get(b, "text")));
                if (std.mem.eql(u8, kind, "tool_use")) try calls.append(a, .{ .name = str(get(b, "name")), .arguments = try std.json.Stringify.valueAlloc(a, get(b, "input").?, .{}) });
            }
        } else for (try events(a, body)) |e| {
            if (get(e, "content_block")) |b| if (std.mem.eql(u8, str(get(b, "type")), "tool_use")) {
                try calls.append(a, .{ .name = str(get(b, "name")), .arguments = "" });
                try args.append(a, .empty);
            };
            const d = get(e, "delta") orelse continue;
            try r.appendSlice(a, str(get(d, "thinking")));
            try t.appendSlice(a, str(get(d, "text")));
            if (get(d, "partial_json")) |p| try args.items[args.items.len - 1].appendSlice(a, p.string);
        },
        .responses => {
            var resp = whole;
            if (stream) for (try events(a, body)) |e| {
                if (std.mem.eql(u8, str(get(e, "type")), "response.completed")) resp = get(e, "response");
            };
            for (items(get(resp.?, "output"))) |o| {
                const kind = str(get(o, "type"));
                if (std.mem.eql(u8, kind, "reasoning")) for (items(get(o, "summary"))) |p| try r.appendSlice(a, str(get(p, "text")));
                if (std.mem.eql(u8, kind, "message")) for (items(get(o, "content"))) |p| try t.appendSlice(a, str(get(p, "text")));
                if (std.mem.eql(u8, kind, "function_call")) try calls.append(a, .{ .name = str(get(o, "name")), .arguments = str(get(o, "arguments")) });
            }
        },
    }
    for (args.items, calls.items[calls.items.len - args.items.len ..]) |j, *c| c.arguments = j.items;
    return .{ .reasoning = r.items, .content = t.items, .calls = calls.items };
}

test "tags written as text reach OpenAI, Anthropic and Responses clients whole, live and buffered" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const cfg: http.ServerConfig = .{ .loaded_model = &f.session, .tokenizer = &f.tok, .max_tokens = 400 };
    for (try cc.cases(a)) |c| for ([_]Api{ .openai, .anthropic, .responses }) |api| for ([_]bool{ false, true }) |stream| {
        var script: Script = .{ .ids = c.ids };
        f.session.runner = script.runner();
        defer f.session.runner = null;
        const reply = try hf.exchange(testing.allocator, cfg, try request(a, api, stream, c.thinking));
        defer testing.allocator.free(reply);
        errdefer std.debug.print("{t} stream={} reply:\n{s}\n", .{ api, stream, reply });
        try testing.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 200"));
        const body = reply[std.mem.indexOf(u8, reply, "\r\n\r\n").? + 4 ..];
        try cc.expectMatches(a, c, try read(a, api, stream, body));
    };
}

/// The tool loop's write_file: keeps what it was asked to write.
const Recorder = struct {
    var got: std.ArrayList(u8) = .empty;
    fn call(_: *const tools.tool.Tool, c: *tools.tool.Ctx, args: std.json.ObjectMap) anyerror!tools.tool.Result {
        got.clearRetainingCapacity();
        try got.appendSlice(testing.allocator, tools.tool.str(args, "content") orelse "");
        return .{ .text = try c.arena.dupe(u8, "written"), .summary = "Wrote" };
    }
};

test "the tool loop runs a call whose file content holds every tag, whole" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    defer Recorder.got.deinit(testing.allocator);
    var rt: tools.Runtime = .{ .reg = .{ .gpa = testing.allocator }, .max_steps = 3 };
    defer rt.reg.deinit();
    try rt.reg.add(.{ .name = "write_file", .description = "Write a file", .schema = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}", .verb = "Writing", .subject = "path", .free = true, .call = Recorder.call });
    const c = (try cc.cases(a))[0];
    const want = c.expect.tool_calls[0].arguments.object.get("content").?.string;
    try testing.expect(std.mem.indexOf(u8, want, "</tool_call>") != null and std.mem.indexOf(u8, want, "<think>") != null);
    var script: Script = .{ .ids = c.ids, .then = (try cc.cases(a))[2].ids };
    f.session.runner = script.runner();
    const cfg: http.ServerConfig = .{ .loaded_model = &f.session, .tokenizer = &f.tok, .max_tokens = 400, .tools = &rt };
    const Sink = struct {
        fn on(_: *anyopaque, _: tools.loop.Event) anyerror!void {}
    };
    var o = try agent.chatTurn(testing.allocator, cfg, .{ .body = "{\"max_tokens\":400,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .conversation = "ctl-1", .mode = .harness }, .{ .ctx = undefined, .f = Sink.on });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 1), o.steps.len);
    try testing.expectEqualStrings("write_file", o.steps[0].name);
    try testing.expectEqualStrings(want, Recorder.got.items);
}

test "a web UI conversation turn keeps tag text as text: reasoning and answer as the reference" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: @import("conv_http_test.zig").Fixture = undefined;
    try f.init();
    defer f.deinit();
    var tok = try cc.tokenizer(testing.allocator);
    defer tok.deinit();
    f.cfg.tokenizer = &tok;
    f.cfg.max_tokens = 400;
    for (try cc.cases(a)) |c| {
        if (c.expect.tool_calls.len > 0) continue; // conversations may run tools: replies only here
        var script: Script = .{ .ids = c.ids };
        f.session.runner = script.runner();
        defer f.session.runner = null;
        const id = (try f.json("POST", "/zinc/conversations", "{}")).object.get("id").?.string;
        const body = if (c.thinking) "{\"content\":\"hi\",\"settings\":{\"thinking\":\"high\"}}" else "{\"content\":\"hi\",\"settings\":{\"thinking\":\"off\"}}";
        _ = try f.call(f.cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), body);
        const conv = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
        const reply = conv.object.get("messages").?.array.items[1].object;
        try cc.expectMatches(a, c, .{ .reasoning = str(reply.get("reasoning")), .content = str(reply.get("content")) });
    }
}
