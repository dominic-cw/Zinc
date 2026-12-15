//! Headless mode's output (harness-only, never on /v1 turns): `zn chat -p` with
//! --output-format text|json|stream-json. Text and json print only the final answer on
//! stdout (json as one object); stream-json writes one event per line as the turn runs:
//! reasoning and content deltas, tool calls, tool results, and a final usage line. A
//! deadline (--timeout) turns into a non-zero exit; see chat.zig's driveHeadless.
const std = @import("std");
const loop = @import("../../tools/loop.zig");
const turn = @import("turn.zig");
const agent_turn = @import("agent_turn.zig");
const tools_mod = @import("../../tools/tools.zig");
const vocab_zig = @import("../../tok/grammar_vocab.zig");
const config = @import("../../config.zig");

pub const Format = enum { text, json, stream_json };

pub fn parseFormat(s: []const u8) ?Format {
    if (std.mem.eql(u8, s, "text")) return .text;
    if (std.mem.eql(u8, s, "json")) return .json;
    if (std.mem.eql(u8, s, "stream-json")) return .stream_json;
    return null;
}

/// The deadline for a headless run, from --timeout SEC (0: none). `now` is a monotonic
/// timestamp in nanoseconds (std.Io.Timestamp.now(io, .awake)).
pub const Deadline = struct {
    end_ns: ?i64 = null,

    pub fn init(io: std.Io, timeout_s: f64) Deadline {
        if (!(timeout_s > 0)) return .{};
        const now: i64 = @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
        const add: i64 = @intFromFloat(@min(timeout_s * 1e9, 9.0e18));
        return .{ .end_ns = now +| add };
    }

    pub fn expired(d: Deadline, io: std.Io) bool {
        const end = d.end_ns orelse return false;
        return std.Io.Timestamp.now(io, .awake).nanoseconds >= end;
    }
};

/// Why a headless run ended the way it did, for the exit code (0 final answer,
/// non-zero error/timeout; chat.zig maps it).
pub const Outcome = enum { ok, error_reply, timeout, truncated };

/// The final numbers: the last generation's stats, as JSON usage fields.
pub const Usage = struct {
    prompt: usize = 0,
    reused: usize = 0,
    tokens: usize = 0,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    truncated: bool = false,
};

/// Rendering a headless reply. `text` is the plain one-shot display (chat.zig's
/// Display); here only the JSON shapes live, plus the stream-json event sink.
pub const Headless = struct {
    fmt: Format,
    out: *std.Io.Writer,
    gpa: std.mem.Allocator,
    /// the last sink event's error line, for the stderr note on failure
    err_msg: []const u8 = "",
    /// names of tool calls refused this run (approval needed / tainted gate)
    refused: std.ArrayList([]const u8) = .empty,

    /// stream-json and json: like text, but each delta and tool step is one JSON line.
    pub fn sink(h: *Headless) loop.Sink {
        return .{ .ctx = h, .f = onEvent, .can_ask = false }; // headless: nobody can approve
    }

    fn onEvent(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const h: *Headless = @ptrCast(@alignCast(ctx));
        if (ev == .step) {
            const s = ev.step;
            if (!s.ok) _ = collectRefused(h, s.name, s.summary);
        }
        if (h.fmt != .stream_json) return; // text/json: the final answer is printed whole
        switch (ev) {
            .reasoning => |s| try h.line(.{ .type = "reasoning_delta", .text = s }),
            .content => |s| try h.line(.{ .type = "text_delta", .text = s }),
            .zinc => |z| try h.zinc(z),
            .client_call => |c| try h.line(.{ .type = "tool_call", .name = c.name, .arguments = c.arguments }),
            .step => |s| try h.line(.{ .type = "tool_result", .name = s.name, .ok = s.ok, .summary = s.summary, .preview = s.preview, .ms = s.ms }),
            .round_start, .round_end, .answer_now, .zinc_progress => {},
        }
    }

    const Ev = struct {
        type: []const u8,
        text: ?[]const u8 = null,
        name: ?[]const u8 = null,
        arguments: ?[]const u8 = null,
        ok: ?bool = null,
        summary: ?[]const u8 = null,
        preview: ?[]const u8 = null,
        ms: ?u64 = null,
        usage: ?Usage = null,
        outcome: ?[]const u8 = null,
        refused: ?[]const []const u8 = null,
    };

    fn line(h: *Headless, ev: Ev) !void {
        const s = try std.json.Stringify.valueAlloc(h.gpa, ev, .{ .emit_null_optional_fields = false });
        defer h.gpa.free(s);
        try h.out.writeAll(s);
        try h.out.writeAll("\n");
        try h.out.flush();
    }

    /// A zinc tool event (tool_start/tool_end/tool_approval) as its own stream-json line.
    fn zinc(h: *Headless, z: []const u8) !void {
        // tool_start/tool_end already arrive verbatim; approvals are surfaced as errors
        // in headless mode (nobody can answer), which the caller turns into an exit code.
        if (std.mem.indexOf(u8, z, "\"tool_approval\"") != null) {
            // unreachable in auto mode with can_ask=false (the loop refuses the call
            // itself); kept so a future askable sink surfaces it instead of hanging
            h.err_msg = "a tool call needs approval; headless mode cannot ask";
            return error.ToolApproval;
        }
        const kind = if (std.mem.indexOf(u8, z, "\"tool_start\"") != null) "tool_call" else if (std.mem.indexOf(u8, z, "\"context_full\"") != null) "context_full" else "tool_result";
        try h.out.writeAll("{\"type\":\"");
        try h.out.writeAll(kind);
        try h.out.writeAll("\",\"zinc\":");
        try h.out.writeAll(z);
        try h.out.writeAll("}\n");
        try h.out.flush();
    }

    /// The final line of a stream-json run; also the whole --output-format json object.
    pub fn finish(h: *Headless, text: []const u8, reasoning: []const u8, u: Usage, outcome: Outcome) !void {
        switch (h.fmt) {
            .text => {},
            .stream_json => try h.line(.{ .type = "final", .text = text, .usage = u, .outcome = @tagName(outcome), .refused = h.refused.items }),
            .json => {
                const doc = .{
                    .answer = text,
                    .reasoning = reasoning,
                    .usage = .{ .prompt_tokens = u.prompt, .cached_tokens = u.reused, .completion_tokens = u.tokens, .total_tokens = u.prompt + u.tokens },
                    .truncated = u.truncated,
                    .outcome = @tagName(outcome),
                    .refused = h.refused.items,
                };
                const s = try std.json.Stringify.valueAlloc(h.gpa, doc, .{});
                defer h.gpa.free(s);
                try h.out.writeAll(s);
                try h.out.writeAll("\n");
                try h.out.flush();
            },
        }
    }

    /// One stderr line naming refused calls; silent when none (exit code is 0, D5a).
    pub fn noteRefused(h: *Headless, w: *std.Io.Writer) !void {
        if (h.refused.items.len == 0) return;
        try w.print("zn chat: {d} tool call(s) were refused (nobody can approve in -p): ", .{h.refused.items.len});
        for (h.refused.items, 0..) |n, i| {
            if (i > 0) try w.writeAll(", ");
            try w.writeAll(n);
        }
        try w.writeAll(". --allowed-tools pre-approves tools; fetch_url and MCP calls after AGENTS.md or web content still need approval.\n");
        try w.flush();
    }
};

/// Collect a refused step: a failed step whose summary is an approval/gate refusal.
fn collectRefused(h: *Headless, name: []const u8, summary: []const u8) bool {
    if (!std.mem.startsWith(u8, summary, "Needs approval") and !std.mem.startsWith(u8, summary, "Blocked")) return false;
    h.refused.append(h.gpa, name) catch return false;
    return true;
}

/// Split `--allowed-tools a,b` (commas and spaces separate; "" is the empty list).
pub fn allowedList(a: std.mem.Allocator, spec: ?[]const u8) !?[][]const u8 {
    const s = spec orelse return null;
    var list: std.ArrayList([]const u8) = .empty;
    var it = std.mem.tokenizeAny(u8, s, ", \t");
    while (it.next()) |t| if (t.len > 0) try list.append(a, t);
    return list.items;
}

/// One headless task (chat.zig's driveHeadless calls this): the message goes in as a
/// user turn, the agent loop runs it with zn's tools, and the reply is rendered in the
/// chosen --output-format. Exit 0 on a final answer, non-zero on error/timeout.
pub fn run(x: anytype, c: anytype, eng: *turn.Engine) !u8 {
    const a = x.arena;
    const io = x.io;
    const gpa = x.gpa;
    const deadline = Deadline.init(io, x.o.timeout_s);
    // the built-ins (and the user's MCP servers), as serve registers them
    const data = try std.fmt.allocPrint(a, "{s}/{s}", .{ x.home, config.dataDirName(io, x.home) });
    var store: tools_mod.files.Store = .{ .root = data, .io = io };
    var search = tools_mod.engines.load(a, io, try std.fmt.allocPrint(a, "{s}/search.json", .{data}));
    search.cache = try std.fmt.allocPrint(a, "{s}/cache/searx-public.json", .{data});
    var reg: tools_mod.tool.Registry = .{ .gpa = gpa };
    defer reg.deinit();
    if (!x.o.no_tools) try tools_mod.builtins.addAll(&reg);
    var mcps: ?tools_mod.builtins.mcp.Manager = null;
    defer if (mcps) |*m| m.deinit();
    if (!x.o.no_tools) {
        const mcp = tools_mod.builtins.mcp;
        const cfgs = try mcp.config.load(a, io, try std.fmt.allocPrint(a, "{s}/mcp.json", .{data}));
        if (cfgs.len > 0) {
            mcps = try mcp.Manager.init(gpa, io, cfgs);
            try tools_mod.builtins.addMcp(&reg, a, &mcps.?);
        }
    }
    // the grammar trie for tool calls, built once; null: a fresh one per step
    var gv: ?vocab_zig.Vocab = null;
    if (reg.list.items.len > 0) gv = vocab_zig.Vocab.init(gpa, eng.tok, eng.session.model.cfg.vocab_size) catch null;
    defer if (gv) |*v| v.deinit();

    // the message run() already assembled: -p - arrives here as the piped stdin text
    // (chat.zig skips its own stdin read for "-"), and -p TEXT with piped stdin has
    // both joined. Only a bare "-" reaching here means stdin was never read.
    var message: []const u8 = x.message;
    if (std.mem.eql(u8, message, "-")) { // fallback: the prompt is all of stdin
        var buf: [4096]u8 = undefined;
        var r = std.Io.File.stdin().reader(io, &buf);
        message = try r.interface.allocRemaining(a, .limited(64 << 20));
    }
    const msg = std.mem.trim(u8, message, " \t\r\n");
    if (msg.len == 0) {
        try x.stderr.writeAll("zn chat: empty message\n");
        return @backingInt(config.ExitCode.usage);
    }
    // the user turn (with any attached image), as Chat.send does
    var m: @import("convo.zig").Msg = .{ .role = .user, .content = msg };
    if (c.image) |img| {
        m.image = img.b64;
        m.mime = img.mime;
    }
    try c.convo.add(m);
    if (c.image) |img| gpa.free(img.b64);
    c.image = null;

    const allowed = try allowedList(a, x.o.allowed_tools);
    var agent: agent_turn.Agent = .{
        .gpa = gpa,
        .io = io,
        .eng = eng,
        .reg = &reg,
        .conversation = c.conv_id,
        .allowed = allowed,
        .project_instructions = @import("instructions.zig").fromProject(c.instructions.labels), // the repo's files, not the user's own
        .tenv = .{ .io = io, .store = &store, .search = search },
        .grammar_vocab = if (gv) |*v| v else null,
    };
    // the deadline as the generation's stop hook (checked between tokens)
    const StopCtx = struct {
        d: Deadline,
        io: std.Io,
        fn f(ctx: *anyopaque) bool {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            return s.d.expired(s.io);
        }
    };
    var stop_ctx: StopCtx = .{ .d = deadline, .io = io };
    agent.stop_requested = StopCtx.f;
    agent.stop_ctx = &stop_ctx;

    var hl: Headless = .{ .fmt = x.o.out_format, .out = x.stdout, .gpa = gpa };
    defer hl.refused.deinit(gpa);
    c.headless_refused = &hl;
    defer c.headless_refused = null;
    // text still streams through the display; json/stream-json go through the sink only
    const sink: loop.Sink = if (x.o.out_format == .text) .{ .ctx = c, .f = textSink, .can_ask = false } else hl.sink();
    if (x.o.out_format == .text) c.disp.begin();
    var failed_oc: ?Outcome = null;
    var disp_ended = false;
    const outcome = agent.runMax(&c.convo, sink, x.o.max_turns) catch |e| blk: {
        if (x.o.out_format == .text) {
            c.disp.end() catch {};
            disp_ended = true;
        }
        const oc: Outcome = if (deadline.expired(io)) .timeout else .error_reply;
        failed_oc = oc;
        try x.stderr.print("zn chat: {s}{s}\n", .{ @errorName(e), if (hl.err_msg.len > 0) hl.err_msg else "" });
        try x.stderr.flush();
        break :blk loop.Outcome{ .arena = .init(gpa) };
    };
    var o = outcome;
    defer o.deinit();
    if (x.o.out_format == .text and !disp_ended) c.disp.end() catch {};
    const timed_out = deadline.expired(io);
    const oc: Outcome = failed_oc orelse if (timed_out) .timeout else if (o.truncated) .truncated else .ok;
    // the reply joins the conversation (and the store, as a saved chat does)
    try c.convo.add(.{ .role = .assistant, .content = o.content, .reasoning = o.reasoning });
    try c.persist();
    if (hl.refused.items.len > 0) try hl.noteRefused(x.stderr);
    const usage = Usage{ .prompt = agent.last.prompt, .reused = agent.last.reused, .tokens = agent.last.tokens, .prefill_ns = agent.last.prefill_ns, .decode_ns = agent.last.decode_ns, .truncated = oc == .truncated };
    if (x.o.out_format != .text) {
        try hl.finish(o.content, o.reasoning, usage, oc);
    }
    return if (oc == .ok) 0 else 1;
}

/// Text format: the reply through the chat's own display (markdown, thinking aside).
fn textSink(ctx: *anyopaque, ev: loop.Event) anyerror!void {
    const c: *@import("repl.zig").Chat = @ptrCast(@alignCast(ctx));
    switch (ev) {
        .reasoning => |s| try c.disp.sink().thinking(c.disp.sink().ctx, s),
        .content => |s| try c.disp.sink().text(c.disp.sink().ctx, s),
        .step => |s| {
            if (c.headless_refused) |h| {
                if (!s.ok) _ = collectRefused(h, s.name, s.summary);
            }
        },
        .zinc, .client_call, .round_start, .round_end, .answer_now, .zinc_progress => {}, // tool chatter belongs on stderr; the status line covers it
    }
}

test "formats, allowed-tools lists, deadlines" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    try std.testing.expectEqual(Format.text, parseFormat("text").?);
    try std.testing.expectEqual(Format.json, parseFormat("json").?);
    try std.testing.expectEqual(Format.stream_json, parseFormat("stream-json").?);
    try std.testing.expectEqual(null, parseFormat("ndjson"));
    try std.testing.expectEqual(null, parseFormat("JSON"));

    try std.testing.expect(try allowedList(aa, null) == null);
    const l = (try allowedList(aa, "read_file, run_code,,web_search")).?;
    try std.testing.expectEqual(@as(usize, 3), l.len);
    try std.testing.expectEqualStrings("read_file", l[0]);
    try std.testing.expectEqualStrings("run_code", l[1]);
    try std.testing.expectEqualStrings("web_search", l[2]);
    try std.testing.expectEqual(@as(usize, 0), (try allowedList(aa, "")).?.len);

    const io = std.testing.io;
    try std.testing.expect(!Deadline.init(io, 0).expired(io));
    try std.testing.expect(!Deadline.init(io, 3600).expired(io));
    var past: Deadline = .{ .end_ns = 0 };
    try std.testing.expect(past.expired(io));
}

test "stream-json events and the json final object" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var h: Headless = .{ .fmt = .stream_json, .out = &out.writer, .gpa = a };
    try h.sink().send(.{ .reasoning = "think \"x\"" });
    try h.sink().send(.{ .content = "hello\nworld" });
    try h.sink().send(.{ .zinc = "{\"type\":\"tool_start\",\"id\":\"t1\",\"name\":\"read_file\"}" });
    try h.sink().send(.{ .step = .{ .id = "t1", .name = "read_file", .ok = true, .summary = "Read 1 page", .ms = 12, .preview = "hi", .args = .null } });
    try h.finish("final answer", "why", .{ .prompt = 100, .reused = 40, .tokens = 9, .prefill_ns = 1, .decode_ns = 2 }, .ok);
    const got = out.written();
    var lines = std.mem.splitScalar(u8, got, '\n');
    var n: usize = 0;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const v = try std.json.parseFromSliceLeaky(std.json.Value, a, line, .{});
        try std.testing.expect(v.object.get("type") != null);
        n += 1;
    }
    try std.testing.expectEqual(@as(usize, 5), n);
    try std.testing.expect(std.mem.indexOf(u8, got, "\"text_delta\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, got, "\"final\"") != null);

    var out2: std.Io.Writer.Allocating = .init(a);
    defer out2.deinit();
    var hj: Headless = .{ .fmt = .json, .out = &out2.writer, .gpa = a };
    try hj.finish("the answer", "", .{ .prompt = 10, .tokens = 3 }, .ok);
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, std.mem.trim(u8, out2.written(), "\n"), .{});
    try std.testing.expectEqualStrings("the answer", v.object.get("answer").?.string);
    try std.testing.expectEqual(@as(i64, 13), v.object.get("usage").?.object.get("total_tokens").?.integer);
    // B6: json carries an (empty) refused list even when nothing was refused
    try std.testing.expectEqual(@as(usize, 0), v.object.get("refused").?.array.items.len);
}

test "B6: refused steps are collected; the note names them; clean runs stay silent" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var h: Headless = .{ .fmt = .stream_json, .out = &out.writer, .gpa = a };
    // a refused run_code (manual mode) and a blocked MCP call are named;
    // an ok step and an ordinary error are not
    try h.sink().send(.{ .step = .{ .id = "t1", .name = "run_code", .ok = false, .summary = "Needs approval (stream the request to approve)", .ms = 0, .preview = "", .args = .null } });
    try h.sink().send(.{ .step = .{ .id = "t2", .name = "mcp__x__y", .ok = false, .summary = "Blocked (tainted turn)", .ms = 0, .preview = "", .args = .null } });
    try h.sink().send(.{ .step = .{ .id = "t3", .name = "read_file", .ok = true, .summary = "Needs approval", .ms = 1, .preview = "", .args = .null } });
    try h.sink().send(.{ .step = .{ .id = "t4", .name = "read_file", .ok = false, .summary = "boom", .ms = 1, .preview = "", .args = .null } });
    try std.testing.expectEqual(@as(usize, 2), h.refused.items.len);
    try std.testing.expectEqualStrings("run_code", h.refused.items[0]);
    try std.testing.expectEqualStrings("mcp__x__y", h.refused.items[1]);
    try h.finish("ans", "", .{}, .ok);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"refused\":[\"run_code\",\"mcp__x__y\"]") != null);
    // the json shape carries the same list
    var out2: std.Io.Writer.Allocating = .init(a);
    defer out2.deinit();
    var hj: Headless = .{ .fmt = .json, .out = &out2.writer, .gpa = a };
    try hj.sink().send(.{ .step = .{ .id = "t1", .name = "run_code", .ok = false, .summary = "Needs approval (stream the request to approve)", .ms = 0, .preview = "", .args = .null } });
    try hj.finish("ans", "", .{}, .ok);
    try std.testing.expect(std.mem.indexOf(u8, out2.written(), "\"refused\":[\"run_code\"]") != null);
    // the stderr note: names + counts, one line (exit code unchanged, B6/D5a)
    var err: std.Io.Writer.Allocating = .init(a);
    defer err.deinit();
    try h.noteRefused(&err.writer);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "refused") != null);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "run_code") != null);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "mcp__x__y") != null);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "--allowed-tools") != null);
    // auto mode / nothing refused: no note at all
    var err2: std.Io.Writer.Allocating = .init(a);
    defer err2.deinit();
    var hc: Headless = .{ .fmt = .text, .out = &out.writer, .gpa = a };
    try hc.noteRefused(&err2.writer);
    try std.testing.expectEqual(@as(usize, 0), err2.written().len);
    // textSink collects too (the path .text format takes through Chat)
    try std.testing.expect(collectRefused(&h, "fetch_url", "Blocked (tainted turn)"));
    try std.testing.expect(!collectRefused(&h, "read_file", "Read 1 page"));
    try std.testing.expectEqual(@as(usize, 3), h.refused.items.len);
}

test "B6: manual mode refuses a scripted run_code through the real loop; auto runs it clean" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try @import("chat_test.zig").tinyTokenizer(a);
    defer tok.deinit();
    var reg: tools_mod.tool.Registry = .{ .gpa = gpa };
    defer reg.deinit();
    const Call = struct {
        fn call(_: *const tools_mod.tool.Tool, c: *tools_mod.tool.Ctx, _: std.json.ObjectMap) anyerror!tools_mod.tool.Result {
            return .{ .text = try std.fmt.allocPrint(c.arena, "ran", .{}), .summary = "Ran" };
        }
    };
    try reg.add(.{ .name = "run_code", .description = "run", .schema = "{}", .call = Call.call });
    const Script = struct {
        tok: *const @import("../../tok/bpe.zig").Tokenizer,
        replies: []const []const u8,
        n: usize = 0,
        fn step(ctx: *anyopaque, alloc: std.mem.Allocator, _: []const u32, _: loop.Choice, sink: loop.Sink) anyerror!loop.StepOut {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            const text = s.replies[@min(s.n, s.replies.len - 1)];
            s.n += 1;
            var calls: std.ArrayList([]const u8) = .empty;
            var rest = text;
            while (std.mem.indexOf(u8, rest, "<tool_call>")) |at| {
                const end = std.mem.indexOf(u8, rest, "</tool_call>").?;
                try calls.append(alloc, rest[at + "<tool_call>".len .. end]);
                rest = rest[end + "</tool_call>".len ..];
            }
            if (std.mem.indexOf(u8, text, "<tool_call>") != 0) try sink.send(.{ .content = std.mem.sliceTo(text, '<') });
            return .{ .ids = try s.tok.encode(alloc, text), .calls = calls.items };
        }
    };
    const tenv: tools_mod.tool.Env = .{};
    // manual mode: run_code is refused (can_ask=false) and names itself in refused
    {
        var out: std.Io.Writer.Allocating = .init(a);
        defer out.deinit();
        var h: Headless = .{ .fmt = .json, .out = &out.writer, .gpa = a };
        var script: Script = .{ .tok = &tok, .replies = &.{ "<tool_call>\n<function=run_code>\n<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call>", "done" } };
        var o: loop.Outcome = .{ .arena = .init(gpa) };
        defer o.deinit();
        const prompt = try tok.encode(a, "run it");
        try loop.runInto(&o, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .mode = .manual, .max_steps = 8 }, .{ .prompt = prompt, .thinking = false, .conversation = "b6test" }, h.sink());
        try std.testing.expectEqual(@as(usize, 1), h.refused.items.len);
        try std.testing.expectEqualStrings("run_code", h.refused.items[0]);
        try h.finish("done", "", .{}, .ok);
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"refused\":[\"run_code\"]") != null);
        var err: std.Io.Writer.Allocating = .init(a);
        defer err.deinit();
        try h.noteRefused(&err.writer);
        try std.testing.expect(std.mem.indexOf(u8, err.written(), "refused") != null);
        try std.testing.expect(std.mem.indexOf(u8, err.written(), "run_code") != null);
    }
    // auto mode: the call runs, nothing refused, no note
    {
        var out: std.Io.Writer.Allocating = .init(a);
        defer out.deinit();
        var h: Headless = .{ .fmt = .json, .out = &out.writer, .gpa = a };
        var script: Script = .{ .tok = &tok, .replies = &.{ "<tool_call>\n<function=run_code>\n<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call>", "done" } };
        var o: loop.Outcome = .{ .arena = .init(gpa) };
        defer o.deinit();
        const prompt = try tok.encode(a, "run it");
        try loop.runInto(&o, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .mode = .auto, .max_steps = 8 }, .{ .prompt = prompt, .thinking = false, .conversation = "b6test" }, h.sink());
        try std.testing.expectEqual(@as(usize, 0), h.refused.items.len);
        var err: std.Io.Writer.Allocating = .init(a);
        defer err.deinit();
        try h.noteRefused(&err.writer);
        try std.testing.expectEqual(@as(usize, 0), err.written().len);
    }
}
