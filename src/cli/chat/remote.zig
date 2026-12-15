//! `zn chat` as a client of a running `zn serve`: each turn is one streamed OpenAI chat
//! request with the whole conversation, so the server's slots and prefix cache apply.
const std = @import("std");
const libc = @import("../../sys/pc.zig").c;
const hc = @import("../hclient.zig");
const sampler = @import("../../tok/sampler.zig");
const turn = @import("turn.zig");
const Convo = @import("convo.zig").Convo;
const think_level = @import("../../tok/think_level.zig");

pub const Remote = struct {
    gpa: std.mem.Allocator,
    port: u16,
    key: ?[]const u8 = null,
    params: sampler.SampleParams = .{},
    /// the answer budget (/max); 0: 32K
    max_tokens: usize = 0,
    seed: ?u64 = null,
    n_ctx: usize = 0,
    vision: bool = false,
    model_path: []const u8 = "",
    slots: usize = 0,
    last: turn.Stats = .{},
    /// Opt in to Zinc's tools (zinc_tools); off once the server's context proved too small for them.
    tools: bool = true,
    /// The system text carries AGENTS.md/CLAUDE.md (chat.zig loadInstructions): the
    /// server starts each turn tainted (zinc_project_instructions, the injection gate).
    project_instructions: bool = false,
    /// the server's message for the last failed reply
    err_buf: [256]u8 = undefined,
    err_msg: []const u8 = "",
    /// Stable per-process conversation id sent as zinc_conversation: without
    /// it every harness turn names a fresh workspace/shell and "always"
    /// approvals last one turn. Set lazily by ensureConvId (body() calls it).
    conv_id_buf: [32]u8 = undefined,
    conv_id: []const u8 = "",
    /// Resumed stored conversation id: sent as zinc_conversation instead of the nonce.
    resumed_conv_id: ?[]const u8 = null,

    /// conv_id's own copy of a resumed id: the Chat frees its conv_id on /clear or /history.
    resumed_buf: [80]u8 = undefined,

    pub fn ensureConvId(r: *Remote) void {
        if (r.conv_id.len > 0) return;
        if (r.resumed_conv_id) |id| {
            if (id.len > 0 and id.len <= r.resumed_buf.len) {
                @memcpy(r.resumed_buf[0..id.len], id);
                r.conv_id = r.resumed_buf[0..id.len];
                return;
            }
        }
        var seed: [8]u8 = undefined;
        std.Io.Threaded.global_single_threaded.io().random(&seed);
        const n = std.mem.readInt(u64, &seed, .little);
        r.conv_id = convIdFmt(&r.conv_id_buf, n);
    }

    /// "chatremote-" + 16 hex digits: 27 bytes, so the buffer always holds it.
    fn convIdFmt(buf: *[32]u8, n: u64) []const u8 {
        return std.fmt.bufPrint(buf, "chatremote-{x:0>16}", .{n}) catch unreachable;
    }

    /// The server's defaults from /props (sampling, context, images).
    pub fn init(gpa: std.mem.Allocator, arena: std.mem.Allocator, port: u16, key: ?[]const u8) !Remote {
        var r: Remote = .{ .gpa = gpa, .port = port, .key = key };
        const resp = try hc.fetch(arena, "GET", port, "/props", key, "", 10);
        if (resp.status == 401) return error.Unauthorized;
        if (resp.status != 200) return error.BadReply;
        const v = std.json.parseFromSliceLeaky(std.json.Value, arena, resp.body, .{}) catch return error.BadReply;
        if (v != .object) return error.BadReply;
        const o = v.object;
        if (o.get("model_path")) |m| if (m == .string) {
            r.model_path = m.string;
        };
        r.slots = @intCast(int(o.get("total_slots")) orelse 0);
        if (o.get("modalities")) |m| if (m == .object) if (m.object.get("vision")) |x| {
            r.vision = x == .bool and x.bool;
        };
        const d = o.get("default_generation_settings") orelse return r;
        if (d != .object) return r;
        r.n_ctx = @intCast(int(d.object.get("n_ctx")) orelse 0);
        const p = d.object.get("params") orelse return r;
        if (p != .object) return r;
        if (num(p.object.get("temperature"))) |t| r.params.temperature = t;
        if (num(p.object.get("top_p"))) |t| r.params.top_p = t;
        if (num(p.object.get("min_p"))) |t| r.params.min_p = t;
        if (int(p.object.get("top_k"))) |k| r.params.top_k = @intCast(k);
        return r;
    }

    /// The answer budget: /max, else 128K (the server bounds it by its context).
    fn answer(r: *const Remote) usize {
        return if (r.max_tokens > 0) r.max_tokens else 131072;
    }

    pub fn limit(r: *const Remote) usize {
        return r.n_ctx;
    }

    pub fn hasVision(r: *const Remote) bool {
        return r.vision;
    }

    /// The request: sampling settings, then the conversation's own fields.
    pub fn body(r: *Remote, a: std.mem.Allocator, convo: *const Convo) ![]u8 {
        r.ensureConvId();
        const c = try convo.toJson(a);
        var out: std.Io.Writer.Allocating = .init(a);
        const w = &out.writer;
        // max_tokens counts the thinking too: the answer's budget plus the thinking's
        const last = convo.last();
        const think = think_level.budget(convo.think, if (last) |m| m.content else "") orelse 0;

        try w.print("{{\"stream\":true,{s}\"zinc_conversation\":\"{s}\",\"stream_options\":{{\"include_usage\":true}},\"max_tokens\":{d},", .{ if (r.tools) "\"zinc_tools\":true," else "", r.conv_id, r.answer() + think });
        if (r.project_instructions) try w.writeAll("\"zinc_project_instructions\":true,");
        if (r.seed) |s| try w.print("\"seed\":{d},", .{@as(i64, @bitCast(s))});
        // send only the sampling fields the user set (given bits): per-turn defaults are the server's
        {
            const p = r.params;
            if (p.given & sampler.SampleParams.given_temperature != 0) try w.print("\"temperature\":{d},", .{p.temperature});
            if (p.given & sampler.SampleParams.given_top_p != 0) try w.print("\"top_p\":{d},", .{p.top_p});
            if (p.given & sampler.SampleParams.given_top_k != 0) try w.print("\"top_k\":{d},", .{p.top_k});
            if (p.given & sampler.SampleParams.given_min_p != 0) try w.print("\"min_p\":{d},", .{p.min_p});
            if (p.given & sampler.SampleParams.given_presence != 0) try w.print("\"presence_penalty\":{d},", .{p.presence_penalty});
            if (p.given & sampler.SampleParams.given_frequency != 0) try w.print("\"frequency_penalty\":{d},", .{p.frequency_penalty});
            if (p.given & sampler.SampleParams.given_repetition != 0) try w.print("\"repetition_penalty\":{d},", .{p.repetition_penalty});
        }

        try w.writeAll(std.mem.trimStart(u8, c[1..], " \n"));
        return out.toOwnedSlice();
    }

    /// One turn. A server whose context cannot hold Zinc's tool prompt refuses the opt-in
    /// turn with the context-limit error: say so once and chat without the tools.
    pub fn reply(r: *Remote, convo: *const Convo, sink: turn.Sink) !turn.Reply {
        return r.replyOnce(convo, sink) catch |e| {
            if (e != error.Server or !r.tools or std.mem.indexOf(u8, r.err_msg, "context limit") == null) return e;
            r.tools = false;
            std.debug.print("zn: this server's context ({d} tokens) cannot hold Zinc's tool prompt: chatting without tools (start the server with a larger --ctx, 16384 or more, to use them)\n", .{r.n_ctx});
            return r.replyOnce(convo, sink);
        };
    }

    fn replyOnce(r: *Remote, convo: *const Convo, sink: turn.Sink) !turn.Reply {
        var arena_state = std.heap.ArenaAllocator.init(r.gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();
        r.err_msg = "";
        const fd = hc.connect(r.port, 600) orelse return r.fail("the server stopped answering", .{});
        defer _ = libc.close(fd);
        try hc.sendHead(a, fd, "POST", r.port, "/v1/chat/completions", r.key, "X-Zinc-Mode: harness\r\n", try r.body(a, convo));
        var s: Stream = .{ .r = r, .sink = sink, .a = a };
        errdefer s.out.deinit(r.gpa);
        errdefer s.think.deinit(r.gpa);
        try s.run(fd);
        r.last = s.stats;
        r.last.limit = r.n_ctx;
        r.last.max = r.answer();
        return .{ .text = try s.out.toOwnedSlice(r.gpa), .reasoning = try s.think.toOwnedSlice(r.gpa), .stats = r.last };
    }

    fn fail(r: *Remote, comptime fmt: []const u8, args: anytype) error{Server} {
        r.err_msg = std.fmt.bufPrint(&r.err_buf, fmt, args) catch "server error";
        return error.Server;
    }

    /// POST /zinc/tools/approve {conversation,id,decision} (docs/29).
    pub fn approve(r: *Remote, id: []const u8, conv: []const u8, decision: []const u8) !void {
        var arena_state = std.heap.ArenaAllocator.init(r.gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();
        const payload = try std.fmt.allocPrint(a, "{{\"conversation\":\"{s}\",\"id\":\"{s}\",\"decision\":\"{s}\"}}", .{ conv, id, decision });
        const fd = hc.connect(r.port, 10) orelse return error.Server;
        defer _ = libc.close(fd);
        try hc.send(a, fd, "POST", r.port, "/zinc/tools/approve", r.key, payload);
        var buf: [512]u8 = undefined;
        const n = libc.read(fd, &buf, buf.len);
        if (n < 12 or hc.status(buf[0..@intCast(n)]) != 200) return error.Server;
    }
};

/// Reading the SSE reply: deltas to the sink, timings to the stats.
const Stream = struct {
    r: *Remote,
    sink: turn.Sink,
    a: std.mem.Allocator,
    out: std.ArrayList(u8) = .empty,
    think: std.ArrayList(u8) = .empty,
    stats: turn.Stats = .{},
    head: bool = false,
    status: u16 = 0,

    fn run(s: *Stream, fd: libc.fd_t) !void {
        var pending: std.ArrayList(u8) = .empty;
        var buf: [8192]u8 = undefined;
        while (true) {
            if (s.sink.stop(s.sink.ctx)) { // hanging up cancels the request
                s.stats.interrupted = true;
                return;
            }
            var pfd = [1]libc.pollfd{.{ .fd = fd, .events = libc.POLL.IN, .revents = 0 }};
            if (libc.poll(&pfd, 1, 100) == 0) continue;
            const n = libc.read(fd, &buf, buf.len);
            if (n <= 0) break;
            try pending.appendSlice(s.a, buf[0..@intCast(n)]);
            if (!s.head) {
                const at = std.mem.indexOf(u8, pending.items, "\r\n\r\n") orelse continue;
                s.status = hc.status(pending.items);
                s.head = true;
                pending.replaceRangeAssumeCapacity(0, at + 4, &.{});
            }
            if (s.status != 200) continue; // a JSON error body: read it whole
            while (std.mem.indexOf(u8, pending.items, "\n\n")) |end| {
                const done = try s.event(pending.items[0..end]);
                pending.replaceRangeAssumeCapacity(0, end + 2, &.{});
                if (done) return;
            }
        }
        if (s.status != 200) return s.r.fail("{s}", .{errorText(s.a, pending.items) orelse "the server refused the request"});
        if (!s.head) return s.r.fail("the server closed the connection", .{});
        return s.r.fail("the stream ended before [DONE]: the server dropped the reply", .{});
    }

    /// One SSE event; true at [DONE].
    fn event(s: *Stream, ev: []const u8) !bool {
        if (std.mem.indexOf(u8, ev, "event: zinc") != null) {
            var zl = std.mem.splitScalar(u8, ev, '\n');
            while (zl.next()) |l| if (std.mem.startsWith(u8, l, "data: ")) try s.zincEvent(l[6..]);
            return false;
        }
        var lines = std.mem.splitScalar(u8, ev, '\n');
        while (lines.next()) |l| {
            if (!std.mem.startsWith(u8, l, "data: ")) continue; // keep-alives
            const d = l[6..];
            if (std.mem.eql(u8, d, "[DONE]")) return true;
            const v = std.json.parseFromSliceLeaky(std.json.Value, s.a, d, .{}) catch continue;
            if (v != .object) continue;
            if (errorText(s.a, d)) |m| return s.r.fail("{s}", .{m});
            if (v.object.get("timings")) |t| if (t == .object) s.timings(t.object);
            const ch = v.object.get("choices") orelse continue;
            if (ch != .array or ch.array.items.len == 0 or ch.array.items[0] != .object) continue;
            const c = ch.array.items[0].object;
            if (c.get("finish_reason")) |f| if (f == .string and std.mem.eql(u8, f.string, "length")) {
                s.stats.truncated = true;
            };
            const delta = c.get("delta") orelse continue;
            if (delta != .object) continue;
            if (str(delta.object.get("reasoning_content"))) |t| {
                try s.think.appendSlice(s.r.gpa, t);
                try s.sink.thinking(s.sink.ctx, t);
            }
            if (str(delta.object.get("content"))) |t| {
                try s.out.appendSlice(s.r.gpa, t);
                try s.sink.text(s.sink.ctx, t);
            }
        }
        return false;
    }

    /// A zinc tool event: tool_start -> live line; tool_end -> summary; tool_approval -> prompt + POST.
    fn zincEvent(s: *Stream, json: []const u8) !void {
        const v = std.json.parseFromSliceLeaky(std.json.Value, s.a, json, .{}) catch return;
        if (v != .object) return;
        const o = v.object;
        const typ = str(o.get("type")) orelse return;
        if (std.mem.eql(u8, typ, "tool_start")) { // live line shows what runs; tool_end clears it
            const line = str(o.get("summary")) orelse "";
            if (line.len > 0) if (s.sink.tool_start) |f| try f(s.sink.ctx, line);
            return;
        }
        if (std.mem.eql(u8, typ, "tool_end")) {
            const ok = if (o.get("ok")) |b| b == .bool and b.bool else true;
            const ms: i64 = if (o.get("ms")) |m| if (m == .integer) m.integer else 0 else 0;
            if (s.sink.tool) |f| try f(s.sink.ctx, json, str(o.get("summary")) orelse "", str(o.get("preview")) orelse "", ok, ms);
            return;
        }
        if (std.mem.eql(u8, typ, "context_full")) { // the stats line says why the turn was cut
            s.stats.context_full = true;
            s.stats.truncated = true;
            return;
        }
        if (std.mem.eql(u8, typ, "tool_approval")) {
            const id = str(o.get("id")) orelse return;
            const conv = str(o.get("conversation")) orelse "";
            const args = if (o.get("args")) |a2| std.json.Stringify.valueAlloc(s.a, a2, .{}) catch "{}" else "{}";
            const decision: []const u8 = blk: { // allow / deny / always, as answered
                if (s.sink.approve) |f| break :blk try f(s.sink.ctx, str(o.get("name")) orelse "tool", args, conv);
                break :blk "deny";
            };
            try s.r.approve(id, conv, decision);
        }
    }

    fn timings(s: *Stream, t: std.json.ObjectMap) void {
        const new: usize = @intCast(int(t.get("prompt_n")) orelse 0);
        s.stats.reused = @intCast(int(t.get("cache_n")) orelse 0);
        s.stats.prompt = new + s.stats.reused;
        s.stats.tokens = @intCast(int(t.get("predicted_n")) orelse 0);
        s.stats.prefill_ns = @intFromFloat(@max(0, (num(t.get("prompt_ms")) orelse 0) * 1e6));
        s.stats.decode_ns = @intFromFloat(@max(0, (num(t.get("predicted_ms")) orelse 0) * 1e6));
        s.stats.context = s.stats.prompt + s.stats.tokens;
    }
};

/// {"error":{"message":...}} -> the message.
fn errorText(a: std.mem.Allocator, json: []const u8) ?[]const u8 {
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) catch return null;
    if (v != .object) return null;
    const e = v.object.get("error") orelse return null;
    if (e == .string) return e.string;
    if (e != .object) return null;
    return str(e.object.get("message"));
}

fn str(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn int(v: ?std.json.Value) ?u64 {
    const x = v orelse return null;
    return if (x == .integer and x.integer >= 0) @intCast(x.integer) else null;
}

fn num(v: ?std.json.Value) ?f32 {
    const x = v orelse return null;
    return switch (x) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

test "the request carries the settings and the conversation" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var c = Convo.init(gpa);
    defer c.deinit();
    try c.add(.{ .role = .user, .content = "hi" });
    var r: Remote = .{ .gpa = gpa, .port = 1, .seed = 7, .max_tokens = 99 };
    r.params.top_k = 5;
    r.params.given |= sampler.SampleParams.given_top_k;
    r.params.presence_penalty = 1.5;
    r.params.given |= sampler.SampleParams.given_presence;
    const b = try r.body(a, &c);
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, b, .{});
    try std.testing.expect(v.object.get("stream").?.bool);
    // a stable zinc_conversation rides every turn (warm shells + approvals persist)
    try std.testing.expect(v.object.get("zinc_conversation").?.string.len > 0);
    const conv1 = v.object.get("zinc_conversation").?.string;
    // the answer's 99 and an auto thinking budget for a short message
    try std.testing.expectEqual(@as(i64, 99 + 512), v.object.get("max_tokens").?.integer);
    try std.testing.expect(v.object.get("thinking_budget") == null);
    c.think = .{ .tokens = 300 };
    const b2 = try r.body(a, &c);
    const v2 = try std.json.parseFromSliceLeaky(std.json.Value, a, b2, .{});
    try std.testing.expectEqual(@as(i64, 399), v2.object.get("max_tokens").?.integer);
    try std.testing.expectEqualStrings(conv1, v2.object.get("zinc_conversation").?.string); // stable across turns
    try std.testing.expectEqual(@as(i64, 300), v2.object.get("thinking_budget").?.integer);
    try std.testing.expectEqual(@as(i64, 7), v.object.get("seed").?.integer);
    try std.testing.expectEqual(@as(i64, 5), v.object.get("top_k").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), v.object.get("presence_penalty").?.float, 1e-9);
    try std.testing.expect(v.object.get("temperature") == null and v.object.get("top_p") == null); // only user-set fields go out
    try std.testing.expectEqualStrings("Bad", errorText(a, "{\"error\":{\"message\":\"Bad\"}}").?);
    // the opt-in is on by default and off once the context proved too small for it
    try std.testing.expect(v.object.get("zinc_tools").?.bool);
    r.tools = false;
    const b3 = try r.body(a, &c);
    const v3 = try std.json.parseFromSliceLeaky(std.json.Value, a, b3, .{});
    try std.testing.expect(v3.object.get("zinc_tools") == null and v3.object.get("stream").?.bool);
    // repo instructions in the system text: the server must start the turn tainted
    try std.testing.expect(v3.object.get("zinc_project_instructions") == null);
    r.project_instructions = true;
    const b4 = try r.body(a, &c);
    const v4 = try std.json.parseFromSliceLeaky(std.json.Value, a, b4, .{});
    try std.testing.expect(v4.object.get("zinc_project_instructions").?.bool);
}

test "a stream that drops before [DONE] is an error" {
    const gpa = std.testing.allocator;
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[0]);
    const sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
    try std.testing.expectEqual(@as(isize, sse.len), libc.write(fds[1], sse, sse.len));
    _ = libc.close(fds[1]);
    const T = struct {
        fn no(_: *anyopaque) bool {
            return false;
        }
        fn put(_: *anyopaque, _: []const u8) anyerror!void {}
    };
    var dummy: u8 = 0;
    var r: Remote = .{ .gpa = gpa, .port = 1 };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var s: Stream = .{ .r = &r, .sink = .{ .ctx = &dummy, .thinking = T.put, .text = T.put, .stop = T.no }, .a = arena.allocator() };
    defer s.out.deinit(gpa);
    try std.testing.expectError(error.Server, s.run(fds[0]));
    try std.testing.expect(std.mem.indexOf(u8, r.err_msg, "before [DONE]") != null);
}

test "B7: body() sends the resumed conversation id, not a nonce" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var c = Convo.init(gpa);
    defer c.deinit();
    try c.add(.{ .role = .user, .content = "hi" });
    var r: Remote = .{ .gpa = gpa, .port = 1, .resumed_conv_id = "c-resumed-1" };
    const b = try r.body(a, &c);
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, b, .{});
    try std.testing.expectEqualStrings("c-resumed-1", v.object.get("zinc_conversation").?.string);
    // the id is copied: the Chat frees its conv_id on /clear or /history N, and the
    // next turn must not send freed bytes (simulated: the source is overwritten)
    var src = "c-resumed-2".*;
    var r3: Remote = .{ .gpa = gpa, .port = 1, .resumed_conv_id = &src };
    _ = try r3.body(a, &c);
    @memset(&src, 0xaa);
    const b3 = try r3.body(a, &c);
    const v3 = try std.json.parseFromSliceLeaky(std.json.Value, a, b3, .{});
    try std.testing.expectEqualStrings("c-resumed-2", v3.object.get("zinc_conversation").?.string);
    // with conv_id cleared (g5-headless-optional-clear.patch does it in Chat.newConversation),
    // the next turn names the newly resumed conversation
    r3.conv_id = "";
    r3.resumed_conv_id = "c-other";
    const b4 = try r3.body(a, &c);
    const v4 = try std.json.parseFromSliceLeaky(std.json.Value, a, b4, .{});
    try std.testing.expectEqualStrings("c-other", v4.object.get("zinc_conversation").?.string);
    // without a resumed id a per-process nonce is still minted and stable
    var r2: Remote = .{ .gpa = gpa, .port = 1 };
    const b2 = try r2.body(a, &c);
    const v2 = try std.json.parseFromSliceLeaky(std.json.Value, a, b2, .{});
    try std.testing.expect(std.mem.startsWith(u8, v2.object.get("zinc_conversation").?.string, "chatremote-"));
}

test "remote conversation ids are distinct and never the fallback" {
    var b1: [32]u8 = undefined;
    var b2: [32]u8 = undefined;
    const x = Remote.convIdFmt(&b1, 0xffff_ffff_ffff_ffff);
    const y = Remote.convIdFmt(&b2, 1);
    try std.testing.expectEqual(@as(usize, 27), x.len);
    try std.testing.expect(!std.mem.eql(u8, x, y));
    try std.testing.expect(!std.mem.eql(u8, x, "chatremote-0") and !std.mem.eql(u8, y, "chatremote-0"));
}
