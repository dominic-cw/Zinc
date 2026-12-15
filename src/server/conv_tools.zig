//! A conversation turn through zn's tool loop (agent.chatTurn, docs/29): its events go to
//! the turn's stream, its steps are stored as the reply's `tools` (with the whole result
//! in `text`, so later turns resend the calls and results), and untrusted content in the
//! history marks the next turns tainted.
const std = @import("std");
const agent = @import("agent.zig");
const tools = @import("../tools/tools.zig");
const cs = @import("conv_store.zig");
const ct = @import("conv_turn.zig");
const shutdown = @import("../sys/shutdown.zig");
const Value = std.json.Value;

/// Run `t` with the tools (the caller holds the model, as for any conversation turn).
pub fn run(t: *ct.Turn, attachments: []const []const u8, tainted: bool) !void {
    var tap: Tap = .{ .t = t };
    var o = try agent.chatTurn(t.a, t.cfg, .{ .body = t.body, .msgs = t.msgs, .conversation = t.conv_id, .attachments = attachments, .tainted = tainted, .guard = false, .mode = .harness }, tap.sink());
    defer o.deinit();
    const a = t.a;
    t.content.clearRetainingCapacity();
    t.content_parts.clearRetainingCapacity();
    t.reasoning_parts.clearRetainingCapacity();
    // content_parts come from the loop (per reply); t.content stays their join
    var joined: std.ArrayList(u8) = .empty;
    for (o.content_parts) |p| {
        try joined.appendSlice(a, p);
        try t.content_parts.append(a, try a.dupe(u8, p));
    }
    try t.content.appendSlice(a, joined.items);
    for (o.reasoning_parts) |p| try t.reasoning_parts.append(a, try a.dupe(u8, p));
    if (t.content_parts.items.len == 0) try t.content_parts.append(a, try a.dupe(u8, o.content));
    if (t.reasoning_parts.items.len == 0) try t.reasoning_parts.append(a, try a.dupe(u8, o.reasoning));
    t.reasoning.clearRetainingCapacity();
    try t.reasoning.appendSlice(a, o.reasoning);
    t.tools.clearRetainingCapacity(); // Tap's, step by step; the loop's list is the whole one
    for (o.steps) |s| try t.tools.append(a, try stepValue(a, s));
    t.tainted = o.tainted;
    // the turn's tokens after its first prompt: replies and tool turns (conv_ids.splice); a
    // cut turn's too (the loop ends them so every call in them keeps its result)
    t.ids.clearRetainingCapacity();
    if (o.gens.len > 0 and o.ids.len >= o.gens[0].prompt and o.client_calls.len == 0) {
        try t.ids.appendSlice(a, o.ids[o.gens[0].prompt..]);
        t.after_end_think = !o.thinking;
        t.ids_steps = o.ids_steps;
        t.kv_ahead = o.kv_ahead;
    }
    var s: ct.Stats = .{ .stopped = o.stopped, .truncated = o.truncated and !o.stopped };
    for (o.gens, 0..) |g, i| {
        if (i == 0) s.cache_n = g.reused;
        s.prompt_n += g.prompt -| g.reused;
        s.predicted_n += g.produced;
        s.prompt_ms += @as(f64, @floatFromInt(g.prompt_ns)) / std.time.ns_per_ms;
        s.predicted_ms += @as(f64, @floatFromInt(g.work_ns)) / std.time.ns_per_ms;
    }
    s.rates();
    t.stats = s;
    @import("reqlog.zig").round(o.round.decode_ms, o.round.execute_ms, o.round.prefill_ms, o.round.next_token_ms);
    @import("stats.zig").recordRound(.{ .decode_ms = o.round.decode_ms, .execute_ms = o.round.execute_ms, .prefill_ms = o.round.prefill_ms, .next_token_ms = o.round.next_token_ms });
}

/// The loop's events into the turn's stream. /stop or a server stop is the loop's to see
/// (Sink.stopped): the generation ends at the next token, an approval wait ends, calls not
/// run yet are cancelled, and the turn ends with what came (a normal end, no error).
const Tap = struct {
    t: *ct.Turn,
    saved_ms: i64 = 0,
    saved_len: usize = 0, // the text's length at the last clocked save
    round: usize = 0,

    fn sink(p: *Tap) tools.loop.Sink {
        return .{ .ctx = p, .f = f, .tick = tick, .answer_now = p.t.answer_now, .stopped = stopped };
    }
    fn stopped(ctx: *anyopaque) bool {
        const p: *Tap = @ptrCast(@alignCast(ctx));
        return p.t.stop.load(.acquire) or shutdown.requested();
    }
    fn ensureRound(t: *ct.Turn, k: usize) !void {
        while (t.content_parts.items.len <= k) {
            try t.content_parts.append(t.a, try t.a.dupe(u8, ""));
            try t.reasoning_parts.append(t.a, try t.a.dupe(u8, ""));
        }
    }

    fn extend(dst: *[]const u8, a: std.mem.Allocator, s: []const u8) !void {
        const joined = try std.mem.concat(a, u8, &.{ dst.*, s });
        dst.* = joined;
    }

    fn f(ctx: *anyopaque, ev: tools.loop.Event) anyerror!void {
        const p: *Tap = @ptrCast(@alignCast(ctx));
        const t = p.t;
        var now_save = false;
        switch (ev) {
            .round_start => |k| {
                p.round = k;
                try ensureRound(t, k);
                t.sink.zinc(t.a, .{ .type = "text_round", .round = k });
                t.sink.zinc(t.a, .{ .type = "reasoning_round", .round = k });
            },
            .round_end => |k| {
                p.round = k;
                try ensureRound(t, k);
            },
            .reasoning => |x| {
                try ensureRound(t, p.round);
                try extend(&t.reasoning_parts.items[p.round], t.a, x);
                try t.reasoning.appendSlice(t.a, x);
                t.sink.delta(t.a, "reasoning_content", x);
            },
            .content => |x| {
                try ensureRound(t, p.round);
                try extend(&t.content_parts.items[p.round], t.a, x);
                try t.content.appendSlice(t.a, x);
                t.sink.delta(t.a, "content", x);
            },
            .zinc => |z| t.sink.write(try std.fmt.allocPrint(t.a, "event: zinc\ndata: {s}\n\n", .{z})),
            .zinc_progress => |pr| t.sink.write(try toolProgress(t.a, pr.id, pr.line)),
            .step => |s| {
                // the reply's steps so far, saved at once: a long tool may run next, and a
                // crash or restart then keeps this one (its card, and the next prompt's call)
                try t.tools.append(t.a, try stepValue(t.a, s));
                if (t.cfg.tools) |rt| if (rt.reg.find(s.name)) |tl| if (tl.untrusted) {
                    t.tainted = true;
                };
                now_save = true;
            },
            .client_call, .answer_now => {}, // conversations send no client tools
        }
        // the store only appends, and every snapshot holds all the steps so far (up to 32
        // KiB each): text is saved on a clock that slows with them (2 s a step), and only
        // when it grew, so a turn appends about linearly in its time, not steps x time
        const now = cs.nowMs();
        const every: i64 = 2000 * @as(i64, @intCast(@max(1, t.tools.items.len)));
        const grown = t.content.items.len + t.reasoning.items.len;
        if (t.progress) |cb| if (now_save or (now - p.saved_ms >= every and grown != p.saved_len)) {
            if (now_save or p.saved_ms != 0) cb(t);
            p.saved_ms = now;
            p.saved_len = grown;
        };
    }
    fn tick(ctx: *anyopaque) anyerror!void {
        const p: *Tap = @ptrCast(@alignCast(ctx));
        p.t.sink.write(": keep-alive\n\n");
    }
};

/// A step as the stored reply's `tools` keeps it.
fn stepValue(a: std.mem.Allocator, s: tools.loop.Step) !Value {
    return std.json.parseFromSliceLeaky(Value, a, try std.json.Stringify.valueAlloc(a, s, .{}), .{});
}

/// A tool_progress record: `line` is model-influenced (it carries the host of a
/// model-supplied URL), so it goes through JSON, never raw into the SSE frame.
pub fn toolProgress(a: std.mem.Allocator, id: []const u8, line: []const u8) ![]const u8 {
    const js = try std.json.Stringify.valueAlloc(a, .{ .type = "tool_progress", .id = id, .summary = line }, .{});
    return std.fmt.allocPrint(a, "event: zinc\ndata: {s}\n\n", .{js});
}

/// Whether an earlier reply brought untrusted content in (its `tainted` flag).
pub fn taintedHistory(msgs: []const Value) bool {
    for (msgs) |m| if (m.object.get("tainted")) |v| if (v == .bool and v.bool) return true;
    return false;
}

/// Whether any user message carries a non-empty `attachments` array.
pub fn anyAttachments(msgs: []const Value) bool {
    for (msgs) |m| {
        if (m != .object) continue;
        if (!std.mem.eql(u8, cs.str(m.object, "role") orelse "", "user")) continue;
        if (m.object.get("attachments")) |v| if (v == .array and v.array.items.len > 0) return true;
    }
    return false;
}

/// The last user message's attachment ids.
pub fn lastAttachments(a: std.mem.Allocator, msgs: []const Value) ![]const []const u8 {
    var i = msgs.len;
    while (i > 0) {
        i -= 1;
        const o = msgs[i].object;
        if (!std.mem.eql(u8, cs.str(o, "role") orelse "", "user")) continue;
        var out: std.ArrayList([]const u8) = .empty;
        if (o.get("attachments")) |v| if (v == .array) for (v.array.items) |x| switch (x) {
            .string => |s| try out.append(a, s),
            .object => |xo| if (cs.str(xo, "id")) |id| try out.append(a, id),
            else => {},
        };
        return out.items;
    }
    return &.{};
}

/// The stored steps of an assistant message as the OpenAI messages before its answer: an
/// assistant message with the calls, then one tool message per result.
pub fn writeSteps(j: *std.json.Stringify, a: std.mem.Allocator, steps: []const Value) !void {
    var any = false;
    for (steps) |s| any = any or s == .object;
    if (!any) return;
    try j.beginObject();
    try j.objectField("role");
    try j.write("assistant");
    try j.objectField("content");
    try j.write("");
    try j.objectField("tool_calls");
    try j.beginArray();
    for (steps) |s| if (s == .object) {
        const args = try std.json.Stringify.valueAlloc(a, s.object.get("args") orelse Value{ .object = .empty }, .{});
        try j.write(.{ .id = cs.str(s.object, "id") orelse "", .type = "function", .function = .{ .name = cs.str(s.object, "name") orelse "", .arguments = args } });
    };
    try j.endArray();
    try j.endObject();
    for (steps) |s| if (s == .object) {
        try j.write(.{ .role = "tool", .tool_call_id = cs.str(s.object, "id") orelse "", .content = cs.str(s.object, "text") orelse cs.str(s.object, "preview") orelse "" });
    };
}

/// Write one reply's tool call(s) (steps of round k) as assistant+tool messages, the
/// reply's own visible text and reasoning kept exactly (byte-stable prefix across reloads).
fn writeRound(j: *std.json.Stringify, a: std.mem.Allocator, content: []const u8, reasoning: []const u8, steps: []const Value) !void {
    try j.beginObject();
    try j.objectField("role");
    try j.write("assistant");
    try j.objectField("content");
    try j.write(content);
    try j.objectField("reasoning_content");
    try j.write(if (reasoning.len > 0) reasoning else @as(?[]const u8, null));
    try j.objectField("tool_calls");
    try j.beginArray();
    for (steps) |s| {
        const args = try std.json.Stringify.valueAlloc(a, s.object.get("args") orelse Value{ .object = .empty }, .{});
        try j.write(.{ .id = cs.str(s.object, "id") orelse "", .type = "function", .function = .{ .name = cs.str(s.object, "name") orelse "", .arguments = args } });
    }
    try j.endArray();
    try j.endObject();
    for (steps) |s| {
        try j.write(.{ .role = "tool", .tool_call_id = cs.str(s.object, "id") orelse "", .content = cs.str(s.object, "text") orelse cs.str(s.object, "preview") orelse "" });
    }
}

/// A step's round, clamped to the last reply (steps run before the first reply, or by a final
/// reply that was cut off, share the round of the reply they ride with).
fn roundOf(s: Value, last: usize) usize {
    const rv = s.object.get("round") orelse return 0;
    return if (rv == .integer and rv.integer >= 0) @min(@as(usize, @intCast(rv.integer)), last) else 0;
}

/// How many assistant turns `writeReply` writes for this message: one per distinct round with
/// steps (the legacy shape without `content_parts`: one). conv_ids.splice skips that many.
pub fn stepTurns(a: std.mem.Allocator, o: std.json.ObjectMap) usize {
    const st = o.get("tools") orelse return 0;
    if (st != .array) return 0;
    var any = false;
    for (st.array.items) |s| if (s == .object) {
        any = true;
        break;
    };
    if (!any) return 0;
    const parts = partsOf(a, o, "content_parts") catch return 1;
    if (parts.len == 0) return 1;
    var seen: std.ArrayList(usize) = .empty;
    defer seen.deinit(a);
    for (st.array.items) |s| if (s == .object) {
        const k = roundOf(s, parts.len - 1);
        if (std.mem.indexOfScalar(usize, seen.items, k) == null) seen.append(a, k) catch return 1;
    };
    return seen.items.len;
}

/// The stored reply as the messages before the next prompt: one assistant turn per round
/// that made calls (its `content_parts[k]` text, that round's calls, then the tool results),
/// the last round's turn carrying no text (the caller writes the final answer itself).
/// Without `content_parts` (legacy): one empty-content tool_calls message.
pub fn writeReply(j: *std.json.Stringify, a: std.mem.Allocator, m: Value) !void {
    const o = m.object;
    var steps: std.ArrayList(Value) = .empty;
    if (o.get("tools")) |st| if (st == .array) for (st.array.items) |s| if (s == .object) try steps.append(a, s);
    if (steps.items.len == 0) return;
    const parts = try partsOf(a, o, "content_parts");
    if (parts.len == 0) {
        try writeSteps(j, a, steps.items);
        return;
    }
    const rparts = try partsOf(a, o, "reasoning_parts");
    const last = parts.len - 1;
    var k: usize = 0;
    while (k <= last) : (k += 1) {
        var mine: std.ArrayList(Value) = .empty;
        for (steps.items) |s| if (roundOf(s, last) == k) try mine.append(a, s);
        if (mine.items.len == 0) continue;
        // (steps on the last round: the loop ended there; its text is the final message's)
        if (k == last) {
            try writeRound(j, a, "", "", mine.items);
        } else try writeRound(j, a, parts[k], if (k < rparts.len) rparts[k] else "", mine.items);
    }
}

fn partsOf(a: std.mem.Allocator, o: std.json.ObjectMap, key: []const u8) ![]const []const u8 {
    const v = o.get(key) orelse return &.{};
    if (v != .array) return &.{};
    const res = try a.alloc([]const u8, v.array.items.len);
    for (v.array.items, res) |x, *r| r.* = if (x == .string) x.string else "";
    return res;
}

test "conversation tools: each step joins the reply's tools and is saved at once, tainted when untrusted" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const P = struct {
        var saves: usize = 0;
        var steps: usize = 0;
        var tainted: bool = false;
        fn save(t: *ct.Turn) void {
            saves += 1;
            steps = t.tools.items.len;
            tainted = t.tainted;
        }
        fn none(_: *const tools.tool.Tool, _: *tools.tool.Ctx, _: std.json.ObjectMap) anyerror!tools.tool.Result {
            return error.Unused;
        }
    };
    var rt: tools.Runtime = .{ .reg = .{ .gpa = std.testing.allocator } };
    defer rt.reg.deinit();
    try rt.reg.add(.{ .name = "web_search", .description = "s", .schema = "{}", .untrusted = true, .call = P.none });
    var stop: std.atomic.Value(bool) = .init(false);
    var sink: ct.Sink = .{ .fd = -1, .gone = true };
    var t: ct.Turn = .{ .a = a, .cfg = .{ .tools = &rt }, .conv_id = "c", .body = "{}", .sink = &sink, .stop = &stop, .progress = P.save };
    var tap: Tap = .{ .t = &t };
    try Tap.f(&tap, .{ .content = "Looking." }); // text: saved every 2 s (the clock starts)
    try std.testing.expectEqual(@as(usize, 0), P.saves);
    const step: tools.loop.Step = .{ .id = "t1", .name = "web_search", .args = .{ .object = .empty }, .ok = true, .summary = "Found", .ms = 1, .preview = "p", .text = "zebras" };
    try Tap.f(&tap, .{ .step = step });
    try std.testing.expectEqual(@as(usize, 1), P.saves); // at once (before: never; the tools came at the end)
    try std.testing.expectEqual(@as(usize, 1), P.steps);
    try std.testing.expect(P.tainted);
    try std.testing.expectEqualStrings("zebras", cs.str(t.tools.items[0].object, "text").?);
    // nothing is saved on the clock while the text does not grow (a long tool's events)
    tap.saved_ms = cs.nowMs() - 2500;
    try Tap.f(&tap, .{ .zinc = "{}" });
    try std.testing.expectEqual(@as(usize, 1), P.saves);
    try Tap.f(&tap, .{ .content = " More." });
    try std.testing.expectEqual(@as(usize, 2), P.saves);
    // two steps held: text waits 2 s a step
    try Tap.f(&tap, .{ .step = step });
    try std.testing.expectEqual(@as(usize, 3), P.saves); // the step's own save
    tap.saved_ms = cs.nowMs() - 3000;
    try Tap.f(&tap, .{ .content = " Again." });
    try std.testing.expectEqual(@as(usize, 3), P.saves);
    tap.saved_ms = cs.nowMs() - 4500;
    try Tap.f(&tap, .{ .content = "!" });
    try std.testing.expectEqual(@as(usize, 4), P.saves);
}

test "toolProgress: a hostile line is JSON-escaped and carries the call id" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // The line carries the host of a model-supplied URL: quotes/newlines in it
    // must not break out of the JSON string or forge an SSE record.
    const frame = try toolProgress(a, "call_42", "fetching evil\".com\ninjected\"};{\"type\":\"x\"}…");
    try std.testing.expect(std.mem.startsWith(u8, frame, "event: zinc\ndata: "));
    try std.testing.expect(std.mem.endsWith(u8, frame, "\n\n"));
    const js = std.mem.trimEnd(u8, frame["event: zinc\ndata: ".len..], "\n");
    const v = try std.json.parseFromSliceLeaky(Value, a, js, .{});
    try std.testing.expectEqualStrings("tool_progress", v.object.get("type").?.string);
    try std.testing.expectEqualStrings("call_42", v.object.get("id").?.string);
    try std.testing.expectEqualStrings("fetching evil\".com\ninjected\"};{\"type\":\"x\"}…", v.object.get("summary").?.string);
    // nothing unescaped leaked into the frame
    try std.testing.expect(std.mem.indexOf(u8, frame, "injected\"}") == null);
}

test "writeReply: a turn per call round, steps on the last round and before the first reply kept" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mk = struct {
        fn msg(al: std.mem.Allocator, rounds: []const i64, nparts: usize) !Value {
            var steps = std.json.Array.init(al);
            for (rounds, 0..) |round, i| {
                var s: std.json.ObjectMap = .empty;
                try s.put(al, "id", .{ .string = try std.fmt.allocPrint(al, "c{d}", .{i}) });
                try s.put(al, "name", .{ .string = "fetch_url" });
                try s.put(al, "round", .{ .integer = round });
                try s.put(al, "text", .{ .string = "page" });
                try steps.append(.{ .object = s });
            }
            var parts = std.json.Array.init(al);
            for (0..nparts) |i| try parts.append(.{ .string = try std.fmt.allocPrint(al, "p{d}", .{i}) });
            var o: std.json.ObjectMap = .empty;
            try o.put(al, "tools", .{ .array = steps });
            try o.put(al, "content_parts", .{ .array = parts });
            return .{ .object = o };
        }
        fn count(al: std.mem.Allocator, m: Value, needle: []const u8) !usize {
            var aw: std.Io.Writer.Allocating = .init(al);
            var j: std.json.Stringify = .{ .writer = &aw.writer };
            try j.beginArray();
            try writeReply(&j, al, m);
            try j.endArray();
            return std.mem.count(u8, aw.written(), needle);
        }
    };
    // three generations, calls on rounds 0 and 1: two assistant turns, two tool results, no answer text
    const three = try mk.msg(a, &.{ 0, 1 }, 3);
    try std.testing.expectEqual(@as(usize, 2), stepTurns(a, three.object));
    try std.testing.expectEqual(@as(usize, 2), try mk.count(a, three, "\"role\":\"assistant\""));
    try std.testing.expectEqual(@as(usize, 2), try mk.count(a, three, "\"role\":\"tool\""));
    try std.testing.expectEqual(@as(usize, 0), try mk.count(a, three, "p2"));
    // a pasted URL fetched before the only reply (round 0, one part): its steps are still written
    const pasted = try mk.msg(a, &.{0}, 1);
    try std.testing.expectEqual(@as(usize, 1), stepTurns(a, pasted.object));
    try std.testing.expectEqual(@as(usize, 1), try mk.count(a, pasted, "\"role\":\"tool\""));
    // steps only on the last round (the turn was stopped there): one turn, no text of the final part
    const cut = try mk.msg(a, &.{2}, 3);
    try std.testing.expectEqual(@as(usize, 1), stepTurns(a, cut.object));
    try std.testing.expectEqual(@as(usize, 1), try mk.count(a, cut, "\"role\":\"tool\""));
    try std.testing.expectEqual(@as(usize, 0), try mk.count(a, cut, "p2"));
}
