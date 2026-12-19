//! Zinc's repetition guard (token level): a reply is looping when some n-gram span keeps
//! repeating 3+ times for `short_cover` tokens, or the same paragraph is restated 3+ times. Wired into Session,
//! chat and the HTTP layer (harness and /v1 turns) so a looping reply stops cleanly.
//! A tool call's body is not watched (Skip), nor is a grammar-constrained reply (Session).
const std = @import("std");
const bpe = @import("bpe.zig");

pub const max_span = 128;
/// Tokens a short loop (3+ copies of a gram in the span) must run before it counts. A grid,
/// a tile map or a table row is that repetitive for a few hundred tokens and is not a loop:
/// three copies within the span alone cut a 24x10 map after 18 tokens (finish "length").
/// 0 trips at the first 3 copies, as before. Tests set it; Guard.init reads it.
pub var short_cover: usize = 1500;

/// Note appended when a reply is stopped for looping (harness-only).
pub const loop_note = "\n\n[Stopped: the reply was repeating itself.]";

/// Note appended once when the agent loop stops a doom-looping turn.
pub const doom_note = "\n\n[Stopped: the same tool call kept failing in a loop. Try a different approach.]";

/// A span the guard does not watch, its open token to its close: a tool call's body
/// (arrays of like objects, repeated edits) is repetitive by nature, and must stay whole.
pub const Skip = struct { open: u32, close: u32 };

/// `<tool_call>` .. `</tool_call>` in `tok`, when it has both as tokens.
pub fn toolSpan(tok: *const bpe.Tokenizer) ?Skip {
    return .{ .open = tok.special_to_id.get("<tool_call>") orelse return null, .close = tok.special_to_id.get("</tool_call>") orelse return null };
}

pub const Guard = struct {
    /// n-gram length watched for a loop (windows of this many tokens).
    n: usize = 16,
    span: std.ArrayList(u32) = .empty,
    grams: std.AutoHashMapUnmanaged(u64, void) = .empty,
    /// Not watched: from `skip.open` through `skip.close`.
    skip: ?Skip = null,
    inside: bool = false,
    /// short_cover at init: tokens the current short loop must run before it trips.
    cover: usize = 0,
    /// Tokens since the current short loop's first repeat (0: none), and since its last.
    run: usize = 0,
    gap: usize = 0,

    pub fn init(alloc: std.mem.Allocator, n: usize) !Guard {
        var g: Guard = .{ .n = if (n == 0) 16 else n, .cover = short_cover };
        try g.span.ensureTotalCapacity(alloc, max_span);
        return g;
    }

    pub fn deinit(g: *Guard, alloc: std.mem.Allocator) void {
        g.span.deinit(alloc);
        g.grams.deinit(alloc);
    }

    /// Feed one generated token; true when a span of n tokens has now repeated 3+ times.
    pub fn feed(g: *Guard, alloc: std.mem.Allocator, id: u32) !bool {
        if (g.skip) |s| {
            if (g.inside or id == s.open) {
                g.inside = id != s.close;
                return false;
            }
        }
        if (g.span.items.len >= max_span) g.span.replaceRangeAssumeCapacity(0, 1, &.{});
        try g.span.append(alloc, id);
        if (g.span.items.len < g.n) return false;
        const h = hash(g.span.items[g.span.items.len - g.n ..]);
        if (g.grams.get(h)) |_| {
            // count occurrences of this gram in the recent span
            const tail = g.span.items[g.span.items.len - g.n ..];
            var seen: usize = 0;
            var i: usize = 0;
            while (i + g.n <= g.span.items.len) : (i += 1) {
                // compare the token windows themselves, not only hashes: a hash
                // collision must not cut repetitive-but-distinct code/JSON
                if (std.mem.eql(u32, g.span.items[i..][0..g.n], tail)) seen += 1;
            }
            if (seen >= 3) return g.loopRuns();
        } else try g.grams.put(alloc, h, {});
        g.quiet();
        return false;
    }

    /// The tail gram has 3+ copies in the span: the short loop runs on (gaps under the
    /// span count as part of it, so a loop with small variations still adds up); true once
    /// it has run `cover` tokens.
    fn loopRuns(g: *Guard) bool {
        g.run += g.gap + 1;
        g.gap = 0;
        return g.run >= g.cover;
    }

    /// No 3 copies at this token: a short loop ends once a whole span passes without one.
    fn quiet(g: *Guard) void {
        if (g.run == 0) return;
        g.gap += 1;
        if (g.gap >= max_span) {
            g.run = 0;
            g.gap = 0;
        }
    }

    fn hash(gram: []const u32) u64 {
        var h: u64 = 0x9e3779b97f4a7c15;
        for (gram) |t| {
            h ^= @as(u64, t) +% 0x9e3779b97f4a7c15 +% (h << 6) +% (h >> 2);
        }
        return h;
    }
};

/// Paragraphs (blank-line separated) of normalized text, repeated 3+ times.
pub fn restatedParagraph(text: []const u8) bool {
    var norm = std.ArrayList(u8).empty;
    defer norm.deinit(std.heap.page_allocator);
    // normalize: lowercase, collapse whitespace
    var prev_space = true;
    for (text) |c| {
        const lc: u8 = if (c >= 'A' and c <= 'Z') c + 32 else c;
        if (lc == ' ' or lc == '\t' or lc == '\r') {
            if (!prev_space) {
                norm.append(std.heap.page_allocator, ' ') catch return false;
                prev_space = true;
            }
        } else {
            norm.append(std.heap.page_allocator, lc) catch return false;
            prev_space = false;
        }
    }
    var paras: std.StringHashMapUnmanaged(usize) = .empty;
    defer paras.deinit(std.heap.page_allocator);
    var it = std.mem.splitSequence(u8, norm.items, "\n\n");
    while (it.next()) |p| {
        const q = std.mem.trim(u8, p, " \n");
        if (q.len < 40) continue;
        const g = paras.getOrPutContext(std.heap.page_allocator, q, std.hash_map.StringContext{}) catch return false;
        if (!g.found_existing) g.value_ptr.* = 0;
        g.value_ptr.* += 1;
        if (g.value_ptr.* >= 3) return true;
    }
    return false;
}

test "span repeats three times trip the guard; ordinary text does not" {
    const a = std.testing.allocator;
    var g = try Guard.init(a, 4);
    defer g.deinit(a);
    g.cover = 0; // the span rule alone (short_cover: its own test)
    const seq = [_]u32{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 };
    var hit = false;
    for (seq) |t| hit = try g.feed(a, t);
    try std.testing.expect(hit);

    var g2 = try Guard.init(a, 4);
    defer g2.deinit(a);
    hit = false;
    for ([_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 5, 6, 7, 13 }) |t| hit = try g2.feed(a, t);
    try std.testing.expect(!hit);
}

test "hash is wrapping shift, not saturating: same windows still match, distinct windows do not collide by saturation" {
    // a saturating <<| would collapse large hashes; the guard must still find the
    // true token-window repeats (compared as tokens, not hashes) and skip others
    const a = std.testing.allocator;
    var g = try Guard.init(a, 4);
    defer g.deinit(a);
    g.cover = 0;
    const seq = [_]u32{ 0xffffffff, 0xfffffffe, 0xfffffffd, 0x12345678, 0xffffffff, 0xfffffffe, 0xfffffffd, 0x12345678, 0xffffffff, 0xfffffffe, 0xfffffffd, 0x12345678 };
    var hit = false;
    for (seq) |t| hit = try g.feed(a, t);
    try std.testing.expect(hit);
}

test "a paragraph restated three times is caught; distinct text is not" {
    const p = "the quick brown fox jumps over the lazy dog repeatedly";
    const text = try std.fmt.allocPrint(std.testing.allocator, "{s}\n\n{s}\n\n{s}\n", .{ p, p, p });
    defer std.testing.allocator.free(text);
    try std.testing.expect(restatedParagraph(text));
    try std.testing.expect(!restatedParagraph("one distinct paragraph of some length here.\n\nanother distinct paragraph follows it.\n"));
}

test "a tool call's body is not watched; the text after it is" {
    const a = std.testing.allocator;
    const open = 900;
    const close = 901;
    var obj: [24]u32 = undefined; // one 24-token object, repeated six times
    for (&obj, 0..) |*t, i| t.* = @intCast(i + 10);
    var g = try Guard.init(a, 0);
    defer g.deinit(a);
    g.cover = 0;
    g.skip = .{ .open = open, .close = close };
    try std.testing.expect(!try g.feed(a, open));
    for (0..6) |_| for (obj) |t| try std.testing.expect(!try g.feed(a, t));
    try std.testing.expect(!try g.feed(a, close));
    try std.testing.expect(!g.inside);
    // the same six objects as plain text trip it
    var hit = false;
    for (0..6) |_| for (obj) |t| {
        hit = hit or try g.feed(a, t);
    };
    try std.testing.expect(hit);
    // a guard with no span to skip trips inside a tool call too
    var plain = try Guard.init(a, 0);
    defer plain.deinit(a);
    plain.cover = 0;
    hit = false;
    for (0..6) |_| for (obj) |t| {
        hit = hit or try plain.feed(a, t);
    };
    try std.testing.expect(hit);
}

/// A village tile map's row as tokens: `w` tiles (tile 1 is grass, 2 a path) with a
/// separator (3) between and a newline (4) at the end; `path` is where the path runs.
fn mapRow(buf: []u32, w: usize, path: usize) []u32 {
    var k: usize = 0;
    for (0..w) |i| {
        buf[k] = if (i == path) 2 else 1;
        buf[k + 1] = if (i + 1 == w) 4 else 3;
        k += 2;
    }
    return buf[0..k];
}

test "a tile map, grid or table is not a loop: three copies in the span need short_cover tokens" {
    const a = std.testing.allocator;
    var g = try Guard.init(a, 0);
    defer g.deinit(a);
    try std.testing.expectEqual(short_cover, g.cover);
    // a 24x10 grass map with a path down one column, then another just like it: under
    // the old rule the first row alone (18 tokens in) ended the reply with length
    var buf: [48]u32 = undefined;
    for (0..2) |_| for (0..10) |r| for (mapRow(&buf, 24, if (r < 5) 7 else 30)) |t| {
        try std.testing.expect(!try g.feed(a, t));
    };
    // ordinary text after it, then a map again: each counts from its own start
    for (0..200) |i| try std.testing.expect(!try g.feed(a, @intCast(1000 + i)));
    for (0..10) |_| for (mapRow(&buf, 24, 99)) |t| try std.testing.expect(!try g.feed(a, t));
}

test "a reply that keeps looping is still cut, once it has run short_cover tokens" {
    const a = std.testing.allocator;
    const phrase = [_]u32{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 };
    var g = try Guard.init(a, 0);
    defer g.deinit(a);
    var fed: usize = 0;
    const hit = done: {
        for (0..1000) |_| for (phrase) |t| {
            fed += 1;
            if (try g.feed(a, t)) break :done true;
        };
        break :done false;
    };
    try std.testing.expect(hit);
    // its third copy starts the loop (token 41 of the reply); cut short_cover tokens on
    try std.testing.expect(fed >= short_cover and fed < short_cover + 3 * phrase.len);

    // a loop that varies a little (one token in each copy changes) still adds up
    var v = try Guard.init(a, 0);
    defer v.deinit(a);
    var varied = false;
    for (0..1000) |c| {
        var copy = phrase ++ [_]u32{ 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59 };
        copy[39] = @intCast(100 + c); // a counter at the end of each copy
        for (copy) |t| varied = varied or try v.feed(a, t);
        if (varied) break;
    }
    try std.testing.expect(varied);
}
