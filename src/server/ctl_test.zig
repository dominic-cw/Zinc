//! Replies whose ordinary text spells the control tags (tok/ctl_cases.zig: real Qwen4 ids)
//! come out as the vendor's id-based parse has them: a call writing a file full of tags
//! round-trips whole, an answer naming <think> stays visible, a written <|im_end|> ends
//! nothing. Here through the decoder and the tool-call parser, token by token with a stop
//! filter (the live emitters) and the whole reply at once (the buffered replies).
const std = @import("std");
const testing = std.testing;
const cc = @import("../tok/ctl_cases.zig");
const sd = @import("../tok/stream_decoder.zig");
const stops = @import("stops.zig");
const tool_call = @import("tool_call.zig");

pub const Collect = struct {
    a: std.mem.Allocator,
    reasoning: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(cc.GotCall) = .empty,

    pub fn on(c: *Collect, ev: sd.Event) !void {
        switch (ev.kind) {
            .thinking => try c.reasoning.appendSlice(c.a, ev.data),
            .text => try c.content.appendSlice(c.a, ev.data),
            .tool_call => {
                const p = try tool_call.parse(c.a, ev.data, null);
                try c.calls.append(c.a, .{ .name = try c.a.dupe(u8, p.name), .arguments = p.arguments }); // name points into ev.data
            },
            .stop => {},
        }
    }

    pub fn got(c: *const Collect) cc.Got {
        return .{ .reasoning = c.reasoning.items, .content = c.content.items, .calls = c.calls.items };
    }
};

test "tags written as text: decoder and parser agree with the reference, live and buffered" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try cc.tokenizer(testing.allocator);
    defer tok.deinit();
    // stop strings that start like tag text, so the filter holds tags back and lets them go
    const held = [_][]const u8{ "</tool_call>\n\nUser:", "<think> and opens", "<|im_end|>\n<|im_start|>" };
    for (try cc.cases(a)) |c| {
        { // token by token, as the live emitters, the tool loop and zn chat feed it
            var col: Collect = .{ .a = a };
            var dec = sd.StreamDecoder.initWithThinking(a, c.thinking);
            var filt: stops.StopFilter = .{ .stops = &held };
            var text: std.ArrayList(u8) = .empty;
            var safe: std.ArrayList(u8) = .empty;
            for (c.ids) |id| {
                text.clearRetainingCapacity();
                try tok.appendDecodedTokenMarked(a, &text, id);
                try filt.push(a, text.items, &safe);
                try dec.feed(safe.items, &col, Collect.on);
            }
            try testing.expect(filt.hit == null);
            try dec.feed(filt.rest(), &col, Collect.on);
            try dec.flush(&col, Collect.on);
            try cc.expectMatches(a, c, col.got());
        }
        { // the whole reply, as the buffered replies feed it after their stop cut
            var col: Collect = .{ .a = a };
            var dec = sd.StreamDecoder.initWithThinking(a, c.thinking);
            const text = try tok.decodeMarked(a, c.ids);
            const cut = try stops.cut(a, &held, text);
            try testing.expectEqual(text.len, cut.end);
            try dec.feed(text, &col, Collect.on);
            try dec.flush(&col, Collect.on);
            try cc.expectMatches(a, c, col.got());
        }
    }
}
