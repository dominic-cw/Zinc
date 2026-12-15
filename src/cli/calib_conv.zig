//! One self-generated calibration conversation. The seed, an OpenAI chat request body, is
//! rendered with the chat template and the model writes the assistant turn. A turn that
//! ends in a tool call gets a tool reply written by the model too, then the next turn.
//! The text is the full rendered conversation, template tokens included.
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const chat = @import("../tok/chat.zig");
const sampler = @import("../tok/sampler.zig");

pub const Limits = struct {
    turn_tokens: usize = 1536,
    tool_tokens: usize = 256,
    turns: usize = 4,
    context: usize = 6144,
};

/// Collects a turn's tokens; stops at a control token that cannot occur inside a turn.
const Turn = struct {
    a: std.mem.Allocator,
    tok: *const bpe.Tokenizer,
    ids: *std.ArrayList(u32),
    text: *std.ArrayList(u8),
    fn on(t: *Turn, id: u32) !void {
        const b = t.tok.tokenBytes(id);
        if (std.mem.startsWith(u8, b, "<|") and t.tok.special_to_id.get(b) == id) return error.StopSequence;
        if (shutdown.requested()) return error.StopSequence;
        try t.ids.append(t.a, id);
        try t.tok.appendDecodedToken(t.a, t.text, id);
    }
};

fn scaffold(a: std.mem.Allocator, tok: *const bpe.Tokenizer, s: []const u8, ids: *std.ArrayList(u32), text: *std.ArrayList(u8)) !void {
    try ids.appendSlice(a, try tok.encode(a, s));
    try text.appendSlice(a, s);
}

/// Generate one turn into ids and text; returns the turn's text.
fn turn(a: std.mem.Allocator, s: *engine.Session, tok: *const bpe.Tokenizer, params: sampler.SampleParams, max: usize, ids: *std.ArrayList(u32), text: *std.ArrayList(u8)) ![]const u8 {
    const at = text.items.len;
    const prompt = try a.dupe(u32, ids.items);
    var t: Turn = .{ .a = a, .tok = tok, .ids = ids, .text = text };
    _ = try s.generateStream(a, prompt, max, tok.special_to_id.get("<|im_end|>"), params, &t, Turn.on);
    return text.items[at..];
}

/// Append the rendered conversation for seed `body` to text; returns its token ids
/// (what tok.encode gives for the appended text).
pub fn conversation(a: std.mem.Allocator, s: *engine.Session, tok: *const bpe.Tokenizer, body: []const u8, params: sampler.SampleParams, lim: Limits, out: *std.ArrayList(u8)) ![]const u32 {
    const p = try chat.encode(a, .openai, body, .{});
    var ids: std.ArrayList(u32) = .empty;
    try ids.appendSlice(a, try tok.encodeSegments(a, p.segments));
    var text: std.ArrayList(u8) = .empty;
    try text.appendSlice(a, try p.text(a));
    for (0..lim.turns) |k| {
        if (ids.items.len + lim.turn_tokens > lim.context) break;
        // as chat.encode opens the reply
        if (k > 0) try scaffold(a, tok, if (p.effort == .off) "<|im_start|>assistant\n<think></think>" else "<|im_start|>assistant\n<think>", &ids, &text);
        const at = ids.items.len;
        _ = try turn(a, s, tok, params, lim.turn_tokens, &ids, &text);
        // a call ends at its control </tool_call>; the same text as ordinary tokens is not one
        const called = if (tok.special_to_id.get("</tool_call>")) |c| std.mem.indexOfScalar(u32, ids.items[at..], c) != null else false;
        try scaffold(a, tok, "<|im_end|>\n", &ids, &text);
        if (!called or k + 1 == lim.turns) break;
        if (ids.items.len + lim.tool_tokens + lim.turn_tokens > lim.context) break;
        try scaffold(a, tok, "<|im_start|>tool\n", &ids, &text);
        const r = try turn(a, s, tok, params, lim.tool_tokens, &ids, &text);
        // the template's tool turn: content, newline, end
        if (!std.mem.endsWith(u8, r, "\n")) try scaffold(a, tok, "\n", &ids, &text);
        try scaffold(a, tok, "<|im_end|>\n", &ids, &text);
    }
    // a seed that ends after its assistant turn needs no more; one ending on a user turn did
    if (!std.mem.endsWith(u8, text.items, "<|im_end|>\n")) try scaffold(a, tok, "<|im_end|>\n", &ids, &text);
    try out.appendSlice(a, text.items);
    return ids.items;
}

/// A byte-level tokenizer with the chat control tokens, for tests on the tiny model.
pub fn testTokenizer(a: std.mem.Allocator, vocab_size: usize) !bpe.Tokenizer {
    const specials = [_][]const u8{ "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>" };
    const vocab = try a.alloc([]const u8, vocab_size);
    defer a.free(vocab);
    const bytes = try a.alloc(u8, 256);
    defer a.free(bytes);
    for (0..vocab_size) |i| {
        if (i < 256) bytes[i] = @intCast(i);
        vocab[i] = if (i < 256) bytes[i..][0..1] else if (i - 256 < specials.len) specials[i - 256] else "";
    }
    var sp: [specials.len]struct { []const u8, u32 } = undefined;
    for (&sp, specials, 0..) |*x, t, i| x.* = .{ t, @intCast(256 + i) };
    return bpe.Tokenizer.init(a, vocab, &.{}, &sp);
}

fn expectWellFormed(text: []const u8) !void {
    try std.testing.expect(std.mem.startsWith(u8, text, "<|im_start|>system\n"));
    try std.testing.expect(std.mem.endsWith(u8, text, "<|im_end|>\n"));
    var it = std.mem.splitSequence(u8, text, "<|im_start|>");
    _ = it.next();
    while (it.next()) |t| {
        var ok = false;
        for ([_][]const u8{ "system\n", "user\n", "assistant\n", "tool\n" }) |r| ok = ok or std.mem.startsWith(u8, t, r);
        try std.testing.expect(ok);
        // one turn: exactly one end, at its end
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, t, "<|im_end|>"));
        try std.testing.expect(std.mem.endsWith(u8, t, "<|im_end|>\n"));
    }
}

test "calib-gen on the tiny model: well-formed rendered conversations, tool turns included" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var s = try engine.Session.init(gpa, &model, null);
    defer s.deinit();
    var tok = try testTokenizer(a, model.cfg.vocab_size);
    const seeds = [_][]const u8{
        \\{"messages":[{"role":"user","content":"Write a haiku about rain."}]}
        ,
        \\{"reasoning_effort":"none","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]}
        ,
        \\{"tools":[{"type":"function","function":{"name":"ls","description":"List a directory","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],
        \\ "messages":[{"role":"user","content":"What is in src?"},{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"ls","arguments":{"path":"src"}}}]},
        \\ {"role":"tool","content":"main.zig"},{"role":"user","content":"And tests?"}]}
    };
    // every byte and control token; then only a tool call's end and im_end, so turns call tools
    var all: [263]u32 = undefined;
    for (&all, 0..) |*v, i| v.* = @intCast(i);
    const tools = [_]u32{ tok.special_to_id.get("</tool_call>").?, tok.special_to_id.get("<|im_end|>").? };
    var tool_turns: usize = 0;
    for ([_][]const u32{ &all, &tools }) |allowed| {
        s.output = try engine.RestrictedOutput.init(a, allowed);
        for (seeds, 0..) |seed, k| {
            s.prng = .init(k);
            var out: std.ArrayList(u8) = .empty;
            const ids = try conversation(a, &s, &tok, seed, .{ .temperature = 0.8, .top_p = 0.95, .top_k = 20 }, .{ .turn_tokens = 24, .tool_tokens = 6, .turns = 3, .context = 400 }, &out);
            try expectWellFormed(out.items);
            try std.testing.expectEqualSlices(u32, try tok.encode(a, out.items), ids);
            if (k < 2) tool_turns += std.mem.count(u8, out.items, "<|im_start|>tool\n");
        }
    }
    try std.testing.expect(tool_turns > 0); // written by the model
}
