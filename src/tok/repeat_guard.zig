//! Zinc's repetition guard (token level): a reply is looping when some n-gram span keeps
//! repeating 3+ times for `short_cover` tokens, when a block longer than the span (up to
//! `max_period` tokens) is copied back to back (Long), or the same paragraph is restated
//! 3+ times. Wired into Session,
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

/// Longest period of a back-to-back loop the guard catches beyond the span. A model stuck in
/// a loop restates a whole paragraph block (1,019 tokens in one live reply, 127 copies) that
/// the 128-token span never holds three copies of.
pub const max_period = 8192;
/// Tokens a long loop must match (each token the same as the one a period back, give or
/// take an edit per `long_slack` tokens) before it trips, and at least 3 periods (4 copies):
/// three identical test bodies or config blocks the user asked for are not a loop, nor are
/// the like rows of a big map (20 rows of the same fields, 128 tokens each). The live
/// 1,019-token loop trips in its 4th copy, a 700-token one in its 6th: under a minute of
/// decode, not the whole reply.
pub const long_cover = 3072;
pub const long_slack = 128;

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
    /// Tokens of the current short loop whose tail gram had its 3 copies.
    hits: usize = 0,
    long: Long = .{},

    pub fn init(alloc: std.mem.Allocator, n: usize) !Guard {
        var g: Guard = .{ .n = if (n == 0) 16 else n, .cover = short_cover };
        try g.span.ensureTotalCapacity(alloc, max_span);
        return g;
    }

    pub fn deinit(g: *Guard, alloc: std.mem.Allocator) void {
        g.span.deinit(alloc);
        g.grams.deinit(alloc);
        g.long.deinit(alloc);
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
            if (seen >= 3) {
                if (g.loopRuns()) return true;
                return g.long.feed(alloc, id, g.n);
            }
        } else try g.grams.put(alloc, h, {});
        g.quiet();
        return g.long.feed(alloc, id, g.n);
    }

    /// The tail gram has 3+ copies in the span: the short loop runs on (gaps under the
    /// span count as part of it, so a loop with small variations still adds up); true once
    /// it has run `cover` tokens, at least half of them repeats. A JSON list of like objects
    /// shares its keys and markup (a sixth of its tokens) but not its values: not a loop.
    fn loopRuns(g: *Guard) bool {
        g.run += g.gap + 1;
        g.gap = 0;
        g.hits += 1;
        return g.run >= g.cover and 2 * g.hits >= g.run;
    }

    /// No 3 copies at this token: a short loop ends once a whole span passes without one.
    fn quiet(g: *Guard) void {
        if (g.run == 0) return;
        g.gap += 1;
        if (g.gap >= max_span) {
            g.run = 0;
            g.gap = 0;
            g.hits = 0;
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

/// The long-loop rule: a block too long for the span, copied back to back. Each n-gram's last
/// end is kept; a gram seen again P tokens back (P past what the span covers, up to
/// `max_period`) makes P the candidate period, and from then on each token is checked against
/// the one P back, O(1) a token. A copy may differ by an edit per `long_slack` tokens; an
/// inserted or dropped token shifts the period a little, and the run carries over to it.
/// Trips when the matched run reaches max(long_cover, 3P). Code, tables and JSON lists whose
/// items share markup but not their values never get near: their copies differ every line.
pub const Long = struct {
    /// Recent tokens; `base` is the absolute index of hist[0].
    hist: std.ArrayList(u32) = .empty,
    base: u64 = 0,
    /// Each n-gram's hash to its last end (absolute index past its last token).
    last: std.AutoHashMapUnmanaged(u64, u64) = .empty,
    /// Candidate period (0: none), tokens matched under it (carried over shifts), mismatches
    /// among them, and the mismatch count at the last match.
    p: usize = 0,
    run: usize = 0,
    miss: usize = 0,
    miss_at_hit: usize = 0,
    /// The period that broke last, its run and misses, and when: a shifted copy picks it up.
    was_p: usize = 0,
    was_run: usize = 0,
    was_miss: usize = 0,
    was_at: u64 = 0,

    const keep = 2 * max_period;

    pub fn deinit(l: *Long, alloc: std.mem.Allocator) void {
        l.hist.deinit(alloc);
        l.last.deinit(alloc);
    }

    /// Feed one token (after the span rule saw it); true when a long loop has run its course.
    pub fn feed(l: *Long, alloc: std.mem.Allocator, id: u32, n: usize) !bool {
        if (l.hist.items.len >= 2 * keep) try l.trim(alloc, n);
        try l.hist.append(alloc, id);
        const h = l.hist.items;
        const end = l.base + h.len;
        if (l.p != 0) {
            if (id == h[h.len - 1 - l.p]) {
                l.run += 1;
                l.miss_at_hit = l.miss;
                if (l.run >= @max(long_cover, 3 * l.p)) return true;
            } else {
                l.miss += 1;
                if (l.miss > 1 + l.run / long_slack) l.drop(end);
            }
        }
        if (h.len < n) return false;
        const gop = try l.last.getOrPut(alloc, Guard.hash(h[h.len - n ..]));
        const prev = if (gop.found_existing) gop.value_ptr.* else 0;
        gop.value_ptr.* = end;
        if (l.p != 0) return false;
        // just after a run broke: a copy shifted by an inserted or dropped token lines up
        // again a few tokens off the old period, and the run goes on (only while it stays
        // within the slack: values that differ copy after copy never add up)
        if (l.was_p != 0) {
            if (end - l.was_at > 4 * n) {
                l.was_p = 0;
            } else {
                if (l.was_miss <= 1 + (l.was_run + n) / long_slack) {
                    const near = @max(4, l.was_p / 32);
                    for (0..2 * near + 1) |k| {
                        // nearest first: 0, -1, +1, -2, +2, ...
                        const q = if (k % 2 == 0) l.was_p + k / 2 else l.was_p -| (k + 1) / 2;
                        if (q <= (max_span - n) / 2 or q > max_period or q + n > h.len) continue;
                        if (!std.mem.eql(u32, h[h.len - n ..], h[h.len - n - q ..][0..n])) continue;
                        l.p = q;
                        l.run = l.was_run + n;
                        l.miss = l.was_miss;
                        l.miss_at_hit = l.miss;
                        l.was_p = 0;
                        return false;
                    }
                }
                return false; // no other period while the old one may line up again
            }
        }
        if (!gop.found_existing) return false;
        const p: usize = @intCast(end - prev);
        if (p <= (max_span - n) / 2 or p > max_period or p + n > h.len) return false;
        // compare the windows themselves: a hash collision must not start a run
        if (!std.mem.eql(u32, h[h.len - n ..], h[h.len - n - p ..][0..n])) return false;
        l.p = p;
        l.run = n;
        l.miss = 0;
        l.miss_at_hit = 0;
        return false;
    }

    fn drop(l: *Long, end: u64) void {
        l.was_p = l.p;
        l.was_run = l.run;
        l.was_miss = l.miss_at_hit + 1; // the tokens since the last match: one edit
        l.was_at = end;
        l.p = 0;
        l.run = 0;
        l.miss = 0;
    }

    /// Keep the last `keep` tokens (a candidate period always fits) and rebuild the gram
    /// table from them, so a 100K-token reply stays small and no period is forgotten.
    fn trim(l: *Long, alloc: std.mem.Allocator, n: usize) !void {
        const cut = l.hist.items.len - keep;
        std.mem.copyForwards(u32, l.hist.items, l.hist.items[cut..]);
        l.hist.shrinkRetainingCapacity(keep);
        l.base += cut;
        l.last.clearRetainingCapacity();
        const h = l.hist.items;
        if (h.len < n) return;
        for (n..h.len + 1) |e| try l.last.put(alloc, Guard.hash(h[e - n .. e]), l.base + e);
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

/// Feeds `ids`; the index of the token that tripped the guard, or null.
fn feedAll(a: std.mem.Allocator, g: *Guard, ids: []const u32) !?usize {
    for (ids, 0..) |t, i| if (try g.feed(a, t)) return i;
    return null;
}

/// Prose-like tokens: words from a 6,000-token vocabulary with a little punctuation.
fn prose(r: std.Random, out: *std.ArrayList(u32), a: std.mem.Allocator, len: usize) !void {
    for (0..len) |_| try out.append(a, if (r.uintLessThan(u32, 12) == 0) r.uintLessThan(u32, 8) + 10 else r.uintLessThan(u32, 6000) + 1000);
}

/// The live loop's shape: one block of `len` tokens (a paragraph restated twice inside it, as
/// in the reply that ran 127 copies of 1,019 tokens to max_tokens) after `lead` tokens of
/// fresh text; the index where its copies start.
fn loopReply(r: std.Random, a: std.mem.Allocator, out: *std.ArrayList(u32), lead: usize, len: usize, copies: usize) !usize {
    try prose(r, out, a, lead);
    var block: std.ArrayList(u32) = .empty;
    defer block.deinit(a);
    const para = len / 5;
    try prose(r, &block, a, para);
    try prose(r, &block, a, len - 2 * para);
    try block.ensureUnusedCapacity(a, para);
    block.appendSliceAssumeCapacity(block.items[0..para]);
    const start = out.items.len;
    for (0..copies) |_| try out.appendSlice(a, block.items);
    return start;
}

test "a 1,019-token block copied back to back (the live loop) trips in its 5th copy" {
    // the short rule alone never caught it: no 3 copies of a 16-gram fit in the 128-token span
    const a = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(7);
    var seq: std.ArrayList(u32) = .empty;
    defer seq.deinit(a);
    const start = try loopReply(rng.random(), a, &seq, 1486, 1019, 127);
    var g = try Guard.init(a, 0);
    defer g.deinit(a);
    const at = (try feedAll(a, &g, seq.items)) orelse return error.NotCaught;
    // the restated paragraph inside the block first offers a short period, which breaks
    try std.testing.expect(at >= start + 1019 + long_cover and at < start + 5 * 1019);
}

test "long blocks of 60 to 4,000 tokens repeated: caught within a few copies; three copies pass" {
    const a = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(11);
    for ([_]usize{ 60, 130, 300, 700, 1019, 2500, 4000, 8000 }) |len| {
        var seq: std.ArrayList(u32) = .empty;
        defer seq.deinit(a);
        const start = try loopReply(rng.random(), a, &seq, 500, len, 3);
        var g = try Guard.init(a, 0);
        defer g.deinit(a);
        // three copies (a block the user asked to repeat) are never cut
        try std.testing.expectEqual(@as(?usize, null), try feedAll(a, &g, seq.items));
        // copies on and on: cut once max(long_cover, 3 periods) tokens match
        const block = try a.dupe(u32, seq.items[start..][0..len]);
        defer a.free(block);
        for (0..@max(long_cover, 3 * len) / len + 2) |_| try seq.appendSlice(a, block);
        var g2 = try Guard.init(a, 0);
        defer g2.deinit(a);
        const at = (try feedAll(a, &g2, seq.items)) orelse return error.NotCaught;
        const need = @max(long_cover, 3 * len);
        try std.testing.expect(at >= start + len + need - 1 and at <= start + len + need + len / 5 + 96); // the inner paragraph first offers a period that breaks
        if (len >= 700) try std.testing.expect(at < start + 6 * len); // a few copies
    }
}

test "a near-verbatim long loop (a word changed, one dropped, one added per copy) is caught" {
    const a = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(13);
    const r = rng.random();
    var block: std.ArrayList(u32) = .empty;
    defer block.deinit(a);
    try prose(r, &block, a, 900);
    var seq: std.ArrayList(u32) = .empty;
    defer seq.deinit(a);
    try prose(r, &seq, a, 300);
    const start = seq.items.len;
    for (0..40) |c| {
        for (block.items, 0..) |t, i| {
            if (i == (c * 97) % 900) continue; // a dropped token
            try seq.append(a, if (i == (c * 389 + 50) % 900) 999 else t); // a changed one
            if (i == (c * 211 + 400) % 900) try seq.append(a, 998); // an added one
        }
    }
    var g = try Guard.init(a, 0);
    defer g.deinit(a);
    const at = (try feedAll(a, &g, seq.items)) orelse return error.NotCaught;
    try std.testing.expect(at < start + 8 * 900);
}

/// JSON-like token run for one number: its digits (ids 100..109), most significant first.
fn digits(out: *std.ArrayList(u32), a: std.mem.Allocator, v: u32) !void {
    var buf: [10]u32 = undefined;
    var k: usize = 0;
    var x = v;
    while (true) {
        buf[k] = 100 + x % 10;
        k += 1;
        x /= 10;
        if (x == 0) break;
    }
    while (k > 0) {
        k -= 1;
        try out.append(a, buf[k]);
    }
}

test "long legit structure is not a loop: prose, a big map, JSON objects, code, a long reply" {
    const a = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(17);
    const r = rng.random();
    var seq: std.ArrayList(u32) = .empty;
    defer seq.deinit(a);
    // 20K tokens of prose
    try prose(r, &seq, a, 20_000);
    // a 64x40 map (tiles 1..6, separator 3, newline 4): 20 rows alike (the same coast and
    // fields, 2,560 tokens), then an island that grows and shrinks across 12 rows, then 8 more
    // rows alike. (Open sea, one tile over and over, is the short rule's: 750 tiles trip it.)
    var land: [64]u32 = undefined;
    for (&land) |*t| t.* = r.uintLessThan(u32, 6) + 1;
    for (0..40) |row| for (0..64) |col| {
        const w = if (row >= 20 and row < 32) @min(row - 20, 31 - row) * 3 + 1 else 0;
        const isl = col + w >= 32 and col < 32 + w;
        try seq.append(a, if (isl) 7 else land[col]);
        try seq.append(a, if (col == 63) 4 else 30);
    };
    try prose(r, &seq, a, 300);
    // a 24x10 village map (twice), as the short rule's test
    var buf: [48]u32 = undefined;
    for (0..2) |_| for (0..10) |row| try seq.appendSlice(a, mapRow(&buf, 24, if (row < 5) 7 else 30));
    try prose(r, &seq, a, 300); // a sentence or two between the parts
    // a JSON list of 200 objects alike but for their numbers
    for (0..200) |i| {
        try seq.appendSlice(a, &.{ 40, 41, 42 }); // {"id":
        try digits(&seq, a, @intCast(1000 + i));
        try seq.appendSlice(a, &.{ 43, 44, 45, 46, 47 }); // ,"name":"item
        try digits(&seq, a, @intCast(i));
        try seq.appendSlice(a, &.{ 48, 49, 50 }); // ","price":
        try digits(&seq, a, r.uintLessThan(u32, 100_000));
        try seq.appendSlice(a, &.{ 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68 }); // ,"tags":[...],"ok":true}
    }
    try prose(r, &seq, a, 300); // a sentence or two between the parts
    // code: 300 lines of one shape with new names and values, then 40 functions of one shape
    for (0..300) |i| {
        try seq.appendSlice(a, &.{ 70, 71, 72, 73 }); // "    try m.put("
        try digits(&seq, a, @intCast(i));
        try seq.appendSlice(a, &.{ 74, 75 });
        try digits(&seq, a, r.uintLessThan(u32, 1 << 20));
        try seq.appendSlice(a, &.{ 76, 77, 78 }); // ");\n"
    }
    for (0..40) |_| {
        try seq.appendSlice(a, &.{ 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91 });
        try prose(r, &seq, a, 60);
        try seq.appendSlice(a, &.{ 92, 93, 94, 95, 96, 97 });
    }
    try prose(r, &seq, a, 300); // a sentence or two between the parts
    // three identical 1,000-token test bodies, and more prose: a 100K-token reply
    var body: std.ArrayList(u32) = .empty;
    defer body.deinit(a);
    try prose(r, &body, a, 1000);
    for (0..3) |_| try seq.appendSlice(a, body.items);
    try prose(r, &seq, a, 100_000 - @min(seq.items.len, 99_000));
    var g = try Guard.init(a, 0);
    defer g.deinit(a);
    try std.testing.expectEqual(@as(?usize, null), try feedAll(a, &g, seq.items));
    // and the guard stays small
    try std.testing.expect(g.long.hist.items.len <= 4 * max_period);
    try std.testing.expect(g.long.last.count() <= 4 * max_period);
}
