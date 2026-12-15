const std = @import("std");
const ctl = @import("ctl.zig");

pub const EventKind = enum { text, thinking, tool_call, stop };

pub const Event = struct {
    kind: EventKind,
    data: []const u8,
};

/// Pure-Zig streaming decoder for Qwen4 coding-agent output, fed a marked decode
/// (Tokenizer.appendDecodedTokenMarked): only a generated control token switches mode;
/// the same characters as ordinary text stay text, as in the reference's id-based parse.
/// - Guarantees valid UTF-8 boundaries across arbitrary token/byte splits
/// - Parses <think>...</think> into .thinking events (Anthropic thinking / OpenAI reasoning)
/// - Parses <tool_call>...</tool_call> into complete .tool_call JSON payloads
/// - Catches <|im_end|> / <|endoftext|> without leaking partial stop tags
pub const StreamDecoder = struct {
    const Mode = enum { text, thinking, tool_call, stopped };

    const open_think = ctl.mark ++ "<think>";
    const close_think = ctl.mark ++ "</think>";
    const open_tool = ctl.mark ++ "<tool_call>";
    const close_tool = ctl.mark ++ "</tool_call>";
    const stop_im_end = ctl.mark ++ "<|im_end|>";
    const stop_eot = ctl.mark ++ "<|endoftext|>";

    mode: Mode = .text,
    pending: std.ArrayList(u8) = .empty,
    tool_buf: std.ArrayList(u8) = .empty,
    fix: std.ArrayList(u8) = .empty, // clean()'s copy
    cut_tool: bool = false, // flush found an unfinished <tool_call>
    tool_in_think: []const u8 = "", // a call kind seen this step (truncated/in_thinking): fed back by the harness loop (StepOut), counted in tool_fail
    tool_in_think_counted: bool = false,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator) StreamDecoder {
        return initWithThinking(alloc, false);
    }

    pub fn initWithThinking(alloc: std.mem.Allocator, thinking: bool) StreamDecoder {
        return .{ .allocator = alloc, .mode = if (thinking) .thinking else .text };
    }

    pub fn deinit(self: *StreamDecoder) void {
        self.pending.deinit(self.allocator);
        self.tool_buf.deinit(self.allocator);
        self.fix.deinit(self.allocator);
    }

    /// `s`, or a copy with U+FFFD for invalid bytes (a reply cut inside a character):
    /// JSON writers would make an invalid string a number array. A mark whose tag has no
    /// meaning here (a stray </think>, a <tool_call> inside thinking) is dropped: its tag
    /// shows as the text it is.
    fn clean(self: *StreamDecoder, s: []const u8) ![]const u8 {
        if (std.unicode.utf8ValidateSlice(s)) return s;
        self.fix.clearRetainingCapacity();
        var i: usize = 0;
        while (i < s.len) {
            if (std.mem.startsWith(u8, s[i..], ctl.mark)) {
                i += ctl.mark.len;
                continue;
            }
            const n = std.unicode.utf8ByteSequenceLength(s[i]) catch 0;
            if (n > 0 and i + n <= s.len and std.unicode.utf8ValidateSlice(s[i..][0..n])) {
                try self.fix.appendSlice(self.allocator, s[i..][0..n]);
                i += n;
            } else {
                try self.fix.appendSlice(self.allocator, "\u{fffd}");
                i += 1;
            }
        }
        return self.fix.items;
    }

    fn utf8SafeLen(s: []const u8) usize {
        if (s.len == 0) return 0;
        var i: usize = s.len;
        const limit = if (s.len > 4) s.len - 4 else 0;
        while (i > limit) {
            i -= 1;
            const b = s[i];
            if (b < 0x80) return s.len;
            if ((b & 0xC0) != 0x80) {
                const needed: usize = if ((b & 0xE0) == 0xC0) 2 else if ((b & 0xF0) == 0xE0) 3 else 4;
                return if (s.len - i >= needed) s.len else i;
            }
        }
        return s.len;
    }

    fn partialTagSuffix(s: []const u8, tags: []const []const u8) usize {
        var max_keep: usize = 0;
        for (tags) |tag| {
            const max_k = @min(s.len, tag.len - 1);
            var k: usize = max_k;
            while (k > max_keep) : (k -= 1) {
                if (std.mem.eql(u8, s[s.len - k ..], tag[0..k])) {
                    max_keep = k;
                    break;
                }
            }
        }
        return max_keep;
    }

    /// Feed arbitrary bytes and invoke `on_event(ctx, Event)` for each clean event.
    pub fn feed(self: *StreamDecoder, chunk: []const u8, ctx: anytype, comptime on_event: fn (@TypeOf(ctx), Event) anyerror!void) !void {
        if (self.mode == .stopped or chunk.len == 0) return;
        try self.pending.appendSlice(self.allocator, chunk);

        while (self.pending.items.len > 0 and self.mode != .stopped) {
            const buf = self.pending.items;
            switch (self.mode) {
                .text => {
                    const tags = [_][]const u8{ open_think, open_tool, stop_im_end, stop_eot };
                    var earliest_pos: ?usize = null;
                    var earliest_tag: usize = 0;
                    for (tags, 0..) |tag, ti| {
                        if (std.mem.indexOf(u8, buf, tag)) |p| {
                            if (earliest_pos == null or p < earliest_pos.?) {
                                earliest_pos = p;
                                earliest_tag = ti;
                            }
                        }
                    }
                    if (earliest_pos) |p| {
                        if (p > 0) try on_event(ctx, .{ .kind = .text, .data = try self.clean(buf[0..p]) });
                        const skip = p + tags[earliest_tag].len;
                        std.mem.copyForwards(u8, buf[0 .. buf.len - skip], buf[skip..]);
                        self.pending.items.len -= skip;
                        switch (earliest_tag) {
                            0 => self.mode = .thinking,
                            1 => {
                                self.tool_buf.clearRetainingCapacity();
                                self.mode = .tool_call;
                            },
                            else => {
                                self.mode = .stopped;
                                try on_event(ctx, .{ .kind = .stop, .data = "" });
                            },
                        }
                    } else {
                        const keep = partialTagSuffix(buf, &tags);
                        const emit_len = utf8SafeLen(buf[0 .. buf.len - keep]);
                        if (emit_len == 0) break;
                        try on_event(ctx, .{ .kind = .text, .data = try self.clean(buf[0..emit_len]) });
                        std.mem.copyForwards(u8, buf[0 .. buf.len - emit_len], buf[emit_len..]);
                        self.pending.items.len -= emit_len;
                    }
                },
                .thinking => {
                    const tags = [_][]const u8{ close_think, stop_im_end, stop_eot, open_tool };
                    var pos: usize = buf.len;
                    var next_tag: usize = 0;
                    for (tags, 0..) |tag, i| {
                        if (std.mem.indexOf(u8, buf, tag)) |p| {
                            if (p < pos) {
                                pos = p;
                                next_tag = i;
                            }
                        }
                    }
                    // a <tool_call> inside <think>: it is reasoning, never a call.
                    // Count it once per decoder and keep the tag text in the
                    // reasoning, so clients see exactly what the model wrote.
                    if (next_tag == 3 and pos < buf.len) {
                        if (!self.tool_in_think_counted) @import("../server/tool_fail.zig").note(.in_thinking, "<tool_call> inside <think>");
                        self.tool_in_think_counted = true;
                        self.tool_in_think = "in_thinking";
                    }
                    if (pos < buf.len) {
                        // emit through the <tool_call> tag itself: it stays reasoning text
                        const emit_to = if (next_tag == 3) pos + tags[next_tag].len else pos;
                        if (emit_to > 0) try on_event(ctx, .{ .kind = .thinking, .data = try self.clean(buf[0..emit_to]) });
                        const skip = pos + tags[next_tag].len;
                        std.mem.copyForwards(u8, buf[0 .. buf.len - skip], buf[skip..]);
                        self.pending.items.len -= skip;
                        self.mode = if (next_tag == 0) .text else if (next_tag == 3) .thinking else .stopped;
                        if (self.mode == .stopped) try on_event(ctx, .{ .kind = .stop, .data = "" });
                    } else {
                        const keep = partialTagSuffix(buf, &tags);
                        const emit_len = utf8SafeLen(buf[0 .. buf.len - keep]);
                        if (emit_len == 0) break;
                        try on_event(ctx, .{ .kind = .thinking, .data = try self.clean(buf[0..emit_len]) });
                        std.mem.copyForwards(u8, buf[0 .. buf.len - emit_len], buf[emit_len..]);
                        self.pending.items.len -= emit_len;
                    }
                },
                .tool_call => {
                    const tags = [_][]const u8{close_tool};
                    if (std.mem.indexOf(u8, buf, close_tool)) |p| {
                        try self.tool_buf.appendSlice(self.allocator, buf[0..p]);
                        const skip = p + close_tool.len;
                        std.mem.copyForwards(u8, buf[0 .. buf.len - skip], buf[skip..]);
                        self.pending.items.len -= skip;
                        const trimmed = std.mem.trim(u8, self.tool_buf.items, " \t\r\n");
                        try on_event(ctx, .{ .kind = .tool_call, .data = try self.clean(trimmed) });
                        self.tool_buf.clearRetainingCapacity();
                        self.mode = .text;
                    } else {
                        const keep = partialTagSuffix(buf, &tags);
                        const move_len = buf.len - keep;
                        if (move_len == 0) break;
                        try self.tool_buf.appendSlice(self.allocator, buf[0..move_len]);
                        std.mem.copyForwards(u8, buf[0..keep], buf[move_len..]);
                        self.pending.items.len = keep;
                    }
                },
                .stopped => break,
            }
        }
    }

    pub fn flush(self: *StreamDecoder, ctx: anytype, comptime on_event: fn (@TypeOf(ctx), Event) anyerror!void) !void {
        if (self.mode == .tool_call) { // cut inside a call: no call, and the caller says "length"
            if (!self.cut_tool) @import("../server/tool_fail.zig").note(.truncated, "cut inside <tool_call>");
            self.tool_in_think = "truncated";
            self.cut_tool = true;
            self.pending.clearRetainingCapacity();
            self.tool_buf.clearRetainingCapacity();
            return;
        }
        if (self.mode == .stopped or self.pending.items.len == 0) return;
        const kind: EventKind = if (self.mode == .thinking) .thinking else .text;
        const data = try self.clean(self.pending.items);
        if (data.len > 0) try on_event(ctx, .{ .kind = kind, .data = data });
        self.pending.clearRetainingCapacity();
    }
};

test "StreamDecoder: split UTF-8, <think>, multi-<tool_call>, and stop tag fuzz" {
    const alloc = std.testing.allocator;
    const sample = ctl.marked(
        "<think>Plan: check file 🚀</think>" ++
            "Running read_file now.\n" ++
            "<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/main.zig\"}}\n</tool_call>" ++
            "<tool_call>{\"name\":\"run\",\"arguments\":{\"cmd\":\"zig build test\"}}</tool_call>" ++
            "Done!<|im_end|>TRAILING_GARBAGE",
    );

    const Collector = struct {
        alloc: std.mem.Allocator,
        text: std.ArrayList(u8) = .empty,
        think: std.ArrayList(u8) = .empty,
        tools: std.ArrayList([]u8) = .empty,
        stopped: bool = false,

        fn cb(self: *@This(), ev: Event) !void {
            switch (ev.kind) {
                .text => {
                    try std.testing.expect(std.unicode.utf8ValidateSlice(ev.data));
                    try self.text.appendSlice(self.alloc, ev.data);
                },
                .thinking => {
                    try std.testing.expect(std.unicode.utf8ValidateSlice(ev.data));
                    try self.think.appendSlice(self.alloc, ev.data);
                },
                .tool_call => try self.tools.append(self.alloc, try self.alloc.dupe(u8, ev.data)),
                .stop => self.stopped = true,
            }
        }
        fn deinit(self: *@This()) void {
            self.text.deinit(self.alloc);
            self.think.deinit(self.alloc);
            for (self.tools.items) |t| self.alloc.free(t);
            self.tools.deinit(self.alloc);
        }
    };

    // Test every chunk size 1..17 + 200 random chunk splits
    var prng = std.Random.DefaultPrng.init(0x57EA_3D0C);
    const rnd = prng.random();
    for (0..434) |i| {
        const prefilled = i >= 217;
        const trial = i % 217;
        var dec = StreamDecoder.initWithThinking(alloc, prefilled);
        defer dec.deinit();
        var col = Collector{ .alloc = alloc };
        defer col.deinit();

        var pos: usize = if (prefilled) (ctl.mark ++ "<think>").len else 0;
        while (pos < sample.len) {
            const step = if (trial < 17) trial + 1 else rnd.intRangeAtMost(usize, 1, 9);
            const end = @min(sample.len, pos + step);
            try dec.feed(sample[pos..end], &col, Collector.cb);
            pos = end;
        }
        try dec.flush(&col, Collector.cb);

        try std.testing.expect(col.stopped);
        try std.testing.expectEqualStrings("Plan: check file 🚀", col.think.items);
        try std.testing.expectEqualStrings("Running read_file now.\nDone!", col.text.items);
        try std.testing.expectEqual(@as(usize, 2), col.tools.items.len);
        try std.testing.expectEqualStrings("{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/main.zig\"}}", col.tools.items[0]);
        try std.testing.expectEqualStrings("{\"name\":\"run\",\"arguments\":{\"cmd\":\"zig build test\"}}", col.tools.items[1]);
    }

    for ([_][]const u8{ ctl.marked("Plan 🚀<|im_end|></think>ignored"), ctl.marked("Plan 🚀<|endoftext|></think>ignored") }) |interrupted| {
        for (0..interrupted.len + 1) |split| {
            var dec = StreamDecoder.initWithThinking(alloc, true);
            defer dec.deinit();
            var col = Collector{ .alloc = alloc };
            defer col.deinit();
            try dec.feed(interrupted[0..split], &col, Collector.cb);
            try dec.feed(interrupted[split..], &col, Collector.cb);
            try dec.flush(&col, Collector.cb);
            try std.testing.expect(col.stopped);
            try std.testing.expectEqualStrings("Plan 🚀", col.think.items);
            try std.testing.expectEqualStrings("", col.text.items);
        }
    }
}

test "StreamDecoder: a call cut before </tool_call> is dropped and flagged" {
    const C = struct {
        n: usize = 0,
        fn cb(self: *@This(), _: Event) !void {
            self.n += 1;
        }
    };
    var c: C = .{};
    var d = StreamDecoder.init(std.testing.allocator);
    defer d.deinit();
    try d.feed(ctl.marked("<tool_call>\n{\"name\":\"read_fi"), &c, C.cb);
    try d.flush(&c, C.cb);
    try std.testing.expectEqual(@as(usize, 0), c.n);
    try std.testing.expect(d.cut_tool);
}

/// `s` fed in two pieces at every split point gives `want`: "[k:data]" runs, k = x text,
/// t thinking, c one call (stop events left out).
fn eventsAtEverySplit(s: []const u8, thinking: bool, want: []const u8) !void {
    const a = std.testing.allocator;
    const C = struct {
        out: std.ArrayList(u8) = .empty,
        last: ?EventKind = null,
        fn cb(self: *@This(), ev: Event) !void {
            if (ev.kind == .stop) return;
            if (self.last != ev.kind or ev.kind == .tool_call) {
                if (self.last != null) try self.out.append(a, ']');
                try self.out.print(a, "[{c}:", .{"xtcs"[@backingInt(ev.kind)]});
            }
            self.last = ev.kind;
            try self.out.appendSlice(a, ev.data);
        }
    };
    for (0..s.len + 1) |split| {
        var c: C = .{};
        defer c.out.deinit(a);
        var d = StreamDecoder.initWithThinking(a, thinking);
        defer d.deinit();
        try d.feed(s[0..split], &c, C.cb);
        try d.feed(s[split..], &c, C.cb);
        try d.flush(&c, C.cb);
        if (c.last != null) try c.out.append(a, ']');
        try std.testing.expectEqualStrings(want, c.out.items);
    }
}

test "StreamDecoder: tag text written as ordinary tokens stays text; only control tokens switch" {
    // text: plain <think>, <tool_call>, </tool_call>, <|im_end|> are answer text
    try eventsAtEverySplit("say <think> or <tool_call>x</tool_call> then <|im_end|> <|endoftext|>!", false, "[x:say <think> or <tool_call>x</tool_call> then <|im_end|> <|endoftext|>!]");
    // thinking: a plain </think> or <|im_end|> does not end it; the control </think> does
    try eventsAtEverySplit("not yet </think> or <|im_end|>" ++ ctl.mark ++ "</think>answer", true, "[t:not yet </think> or <|im_end|>][x:answer]");
    // a call's body keeps a plain </tool_call> and <think>; the control </tool_call> closes it
    try eventsAtEverySplit(ctl.mark ++ "<tool_call>a = \"</tool_call>\"; <think>" ++ ctl.mark ++ "</tool_call>after", false, "[c:a = \"</tool_call>\"; <think>][x:after]");
    // a control tag with no meaning in its mode shows as its text, without the mark
    try eventsAtEverySplit(ctl.marked("a</think>b</tool_call>c"), false, "[x:a</think>b</tool_call>c]");
    try eventsAtEverySplit(ctl.marked("r<tool_call><think>s</think>t"), true, "[t:r<tool_call><think>s][x:t]");
    // a bare mark (a stop string cut right after it) adds no empty event
    try eventsAtEverySplit("ok" ++ ctl.mark, false, "[x:ok]");
}

test "StreamDecoder: a cut call counts truncated once; a call in thinking counts in_thinking once" {
    const alloc = std.testing.allocator;
    const tf = @import("../server/tool_fail.zig");
    const C = struct {
        text: std.ArrayList(u8) = .empty,
        think: std.ArrayList(u8) = .empty,
        tools: usize = 0,
        fn cb(self: *@This(), ev: Event) !void {
            switch (ev.kind) {
                .text => try self.text.appendSlice(alloc, ev.data),
                .thinking => try self.think.appendSlice(alloc, ev.data),
                .tool_call => self.tools += 1,
                .stop => {},
            }
        }
    };
    {
        var c: C = .{};
        defer c.text.deinit(alloc);
        defer c.think.deinit(alloc);
        var d = StreamDecoder.init(alloc);
        defer d.deinit();
        const before = tf.counts()[3];
        try d.feed(ctl.marked("<tool_call>\n{\"name\":\"read_fi"), &c, C.cb);
        try d.flush(&c, C.cb);
        try d.flush(&c, C.cb);
        try std.testing.expectEqual(@as(usize, 0), c.tools);
        try std.testing.expectEqual(@as(u64, before + 1), tf.counts()[3]);
    }
    {
        var c: C = .{};
        defer c.text.deinit(alloc);
        defer c.think.deinit(alloc);
        var d = StreamDecoder.init(alloc);
        defer d.deinit();
        const before = tf.counts()[4];
        try d.feed(ctl.marked("<think>plan <tool_call>x</tool_call> then stop</think>answer"), &c, C.cb);
        try d.flush(&c, C.cb);
        try std.testing.expectEqualStrings("plan <tool_call>x</tool_call> then stop", c.think.items);
        try std.testing.expectEqualStrings("answer", c.text.items);
        try std.testing.expectEqual(@as(usize, 0), c.tools);
        try std.testing.expectEqualStrings("in_thinking", d.tool_in_think);
        try std.testing.expectEqual(@as(u64, before + 1), tf.counts()[4]);
    }
}

test "StreamDecoder: a reply cut inside a character flushes U+FFFD, not raw bytes" {
    const C = struct {
        out: std.ArrayList(u8) = .empty,
        fn cb(self: *@This(), ev: Event) !void {
            try self.out.appendSlice(std.testing.allocator, ev.data);
        }
    };
    var c: C = .{};
    defer c.out.deinit(std.testing.allocator);
    var d = StreamDecoder.init(std.testing.allocator);
    defer d.deinit();
    try d.feed("ok \xf0\x9f", &c, C.cb);
    try d.flush(&c, C.cb);
    try std.testing.expect(std.unicode.utf8ValidateSlice(c.out.items));
    try std.testing.expectEqualStrings("ok \u{fffd}\u{fffd}", c.out.items);
}
