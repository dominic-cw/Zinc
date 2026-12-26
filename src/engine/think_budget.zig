//! A cap on thinking tokens (Session.think). At the cap the reply stops, a short bridge and
//! </think> go in, and a second generateStream carries on from the same state: the history
//! is a prefix of the new prompt, so only the bridge is prefilled.
const std = @import("std");
const sampler = @import("../tok/sampler.zig");
const Session = @import("session.zig").Session;
const Tokenizer = @import("../tok/bpe.zig").Tokenizer;

/// Said before </think> at the cap, so the answer does not start mid-thought.
pub const bridge_text = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";

pub const Budget = struct {
    /// thinking tokens before the bridge goes in
    limit: usize,
    /// answer tokens (after </think>); past it the reply is cut (Session.truncated)
    answer: usize = std.math.maxInt(usize),
    /// the </think> token
    end: u32,
    /// tokens before `end` ("\n\n" and a phrase), the caller's tokenizer's
    bridge: []const u32 = &.{},
    /// what the last reply did
    thought: usize = 0,
    cut: bool = false,
    answered: usize = 0,
    /// "Answer now" (server flag, CLI key): at the next token the bridge goes in as at
    /// the cap. Null: never.
    answer_now: ?*const std.atomic.Value(bool) = null,
    /// the flag ended this thinking
    asked: bool = false,
};

/// A budget of `limit` thinking and `answer` answer tokens; null if the tokenizer has no
/// </think>. The bridge is allocated in `a`.
pub fn init(a: std.mem.Allocator, tok: *const Tokenizer, limit: usize, answer: usize) !?Budget {
    const end = tok.special_to_id.get("</think>") orelse return null;
    return .{ .limit = limit, .answer = answer, .end = end, .bridge = try tok.encode(a, bridge_text) };
}

/// Thinking never eats the answer: under one shared cap (a server's max_tokens, no separate
/// answer budget) a quarter of it, 256 at least, stays for the bridge and the answer.
pub fn thinkLimit(b: *const Budget, max_tokens: usize) usize {
    if (b.answer != std.math.maxInt(usize)) return b.limit;
    const keep = @min(max_tokens / 2, @max(256, max_tokens / 4)) + b.bridge.len + 2;
    return @min(b.limit, max_tokens -| keep);
}

/// Session.generateStream with `b` in force; the prompt ends inside an open <think>.
pub fn run(
    s: *Session,
    b: *Budget,
    alloc: std.mem.Allocator,
    prompt: []const u32,
    max_tokens: usize,
    stop_id: ?u32,
    params: sampler.SampleParams,
    ctx: anytype,
    comptime on_token: fn (@TypeOf(ctx), u32) anyerror!void,
) !usize {
    const W = struct {
        b: *Budget,
        ctx: @TypeOf(ctx),
        think: bool = true,
        limit: usize,
        why: enum { none, think, answer, client } = .none,
        ids: std.ArrayList(u32) = .empty,
        alloc: std.mem.Allocator,
        s: *Session,
        max: usize,
        sized: bool = false,

        fn on(w: *@This(), id: u32) anyerror!void {
            if (!w.sized) { // admitted: the reply's real cap is known now (Session.granted)
                w.sized = true;
                w.limit = thinkLimit(w.b, w.s.replyCap(w.max));
            }
            if (w.think) {
                if (id == w.b.end) {
                    w.think = false;
                } else if (w.b.answer_now != null and w.b.answer_now.?.load(.acquire)) {
                    w.b.asked = true;
                    w.why = .think; // as at the cap: bridge and </think> follow
                    return error.StopSequence;
                } else if (w.b.thought >= w.limit) {
                    w.why = .think;
                    return error.StopSequence;
                } else w.b.thought += 1;
            } else {
                if (w.b.answered >= w.b.answer) {
                    w.why = .answer;
                    return error.StopSequence;
                }
                w.b.answered += 1;
            }
            try w.pass(id);
            // the last answer token goes out but is not fed: the state then leads into
            // prompt + reply, and a continuation prefills one token (as a plain cap does)
            if (!w.think and w.b.answered == w.b.answer) {
                w.why = .answer;
                return error.StopSequence;
            }
        }

        /// To the caller; its StopSequence (a stop string, Ctrl+C) ends the reply.
        fn pass(w: *@This(), id: u32) anyerror!void {
            on_token(w.ctx, id) catch |e| {
                if (e == error.StopSequence) w.why = .client;
                return e;
            };
            try w.ids.append(w.alloc, id);
        }
    };
    b.thought = 0;
    b.cut = false;
    b.asked = false;
    b.answered = 0;
    var w: W = .{ .b = b, .ctx = ctx, .alloc = alloc, .limit = thinkLimit(b, max_tokens), .s = s, .max = max_tokens };
    defer w.ids.deinit(alloc);
    const images = s.images;
    _ = try s.streamPlain(alloc, prompt, max_tokens, stop_id, params, &w, W.on);
    if (w.why == .answer) s.truncated = true;
    if (w.why != .think or s.limit.cut != null) return w.ids.items.len; // a time cap: no answer leg
    const room = @min(s.replyCap(max_tokens), s.max_context -| prompt.len);
    if (w.ids.items.len + b.bridge.len + 2 >= room) { // no room for an answer: a cut reply
        s.truncated = true;
        return w.ids.items.len;
    }

    // a speculative round may have fed past the stop: those tokens are thinking too
    var next: std.ArrayList(u32) = .empty;
    defer next.deinit(alloc);
    try next.appendSlice(alloc, prompt);
    try next.appendSlice(alloc, w.ids.items);
    const past = if (s.runner == null) extra(s.history.items, next.items, b.end, stop_id, s.model.cfg.eos_token_id) else null;
    if (past) |more| {
        for (more) |id| {
            w.pass(id) catch |e| return if (e == error.StopSequence) w.ids.items.len else e;
            if (s.constraint) |c| c.advance(id);
        }
        next.shrinkRetainingCapacity(prompt.len); // rebuilt from what went out
        try next.appendSlice(alloc, w.ids.items);
    }
    b.cut = true;
    for (b.bridge) |id| (try inject(s, &w, &next, alloc, id)) orelse return w.ids.items.len;
    (try inject(s, &w, &next, alloc, b.end)) orelse return w.ids.items.len;
    w.think = false;
    const left = s.replyCap(max_tokens) -| w.ids.items.len;
    if (left == 0 or next.items.len + 1 >= s.max_context) {
        s.truncated = true;
        return w.ids.items.len;
    }

    const saved = if (s.generation_usage) |u| u.prompt_ns else 0;
    s.images = images;
    s.mid_reply = true;
    defer s.mid_reply = false;
    var answer = params; // </think> went in unsampled: the counts have not seen it
    answer.think = null;
    _ = try s.streamPlain(alloc, next.items, left, stop_id, answer, &w, W.on);
    if (s.generation_usage) |u| u.prompt_ns = saved;
    if (w.why == .answer) s.truncated = true;
    return w.ids.items.len;
}

/// One injected token: out to the caller, into the next prompt. Null: the caller stopped.
fn inject(s: *Session, w: anytype, next: *std.ArrayList(u32), alloc: std.mem.Allocator, id: u32) !?void {
    w.pass(id) catch |e| return if (e == error.StopSequence) null else e;
    if (s.constraint) |c| c.advance(id);
    try next.append(alloc, id);
}

/// The history's tokens past `base` when it extends it with thinking only, else null.
fn extra(history: []const u32, base: []const u32, end: u32, stop_id: ?u32, eos: u32) ?[]const u32 {
    if (history.len <= base.len or !std.mem.eql(u32, history[0..base.len], base)) return null;
    const more = history[base.len..];
    for (more) |id| if (id == end or id == eos or id == stop_id) return null;
    return more;
}

test "a shared cap keeps room for the answer" {
    var b: Budget = .{ .limit = 8192, .end = 1, .bridge = &.{ 1, 2, 3 } };
    try std.testing.expectEqual(@as(usize, 8192), thinkLimit(&b, 131072));
    try std.testing.expectEqual(@as(usize, 1000 - 256 - 5), thinkLimit(&b, 1000));
    try std.testing.expectEqual(@as(usize, 100 - 50 - 5), thinkLimit(&b, 100)); // half stays for the answer at most
    try std.testing.expectEqual(@as(usize, 0), thinkLimit(&b, 10));
    b.answer = 500; // its own answer budget: the limit stands
    try std.testing.expectEqual(@as(usize, 8192), thinkLimit(&b, 1000));
}

test "extra takes only thinking past the base" {
    const h = [_]u32{ 1, 2, 3, 4, 5 };
    try std.testing.expectEqualSlices(u32, &.{ 4, 5 }, extra(&h, h[0..3], 9, null, 8).?);
    try std.testing.expect(extra(&h, h[0..3], 5, null, 8) == null);
    try std.testing.expect(extra(&h, &.{ 1, 7 }, 9, null, 8) == null);
    try std.testing.expect(extra(&h, &h, 9, null, 8) == null);
}
