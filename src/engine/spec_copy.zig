//! Drafts copied from text already seen: an edited file, a quoted passage, repeated
//! boilerplate. The last tokens are looked up in the prompt and the reply so far; what
//! followed them there is the draft, free but for its rows of the round. Beside a drafter
//! (the MTP head) it runs only where its tokens a ms, by the acceptance measured for
//! matches of that length, beat the drafter's.
const std = @import("std");
const spec = @import("spec.zig");
const cost = @import("spec_cost.zig");
const Index = @import("spec_ngram.zig").Index;

pub const Copy = struct {
    index: Index,
    /// Draft i's acceptance given the ones before it held, by the match's length.
    p: [edges.len + 1][max]f64 = .{ @splat(0.8), @splat(0.9), @splat(0.95) },
    b: usize = 0, // the last match's length class
    losing: u32 = 0, // matches in a row left to the drafter

    pub const max = 15; // Depth times rounds of up to 18 rows
    pub const default = 7;
    pub const min_match = 8;
    const edges = [_]usize{ 16, 32 };
    const probe_every = 16;

    /// The most tokens a round copies: ZINC_SPEC_COPY=N, 0 turns copying off.
    pub fn depth() usize {
        const v = std.c.getenv("ZINC_SPEC_COPY") orelse return default;
        return @min(max, std.fmt.parseInt(usize, std.mem.span(v), 10) catch default);
    }

    pub fn init(gpa: std.mem.Allocator) !Copy {
        return .{ .index = try Index.init(gpa, .{ .min_match = min_match, .max_match = min_match }) };
    }

    pub fn deinit(c: *Copy) void {
        c.index.deinit();
    }

    /// The index follows history, which grows a round at a time and may have been cut back.
    fn sync(c: *Copy, history: []const u32) !void {
        const have = c.index.tokens.items;
        var n = @min(have.len, history.len);
        while (n > 0 and have[n - 1] != history[n - 1]) n -= 1;
        c.index.truncate(n);
        for (history[n..]) |t| try c.index.append(t);
    }

    /// Drafts for the round after history (its pending token last), into out: how many, 0
    /// where there is no match or `rival` (the drafter's tokens a ms) is better.
    pub fn propose(c: *Copy, history: []const u32, out: []u32, d: *const spec.Depth, rival: f64) usize {
        c.sync(history) catch return 0;
        const at = c.index.find(history) orelse return 0;
        const n = @min(out.len, history.len - at, max);
        if (n == 0) return 0;
        var len: usize = min_match;
        while (len < edges[edges.len - 1] and len < at and history[at - 1 - len] == history[history.len - 1 - len]) len += 1;
        c.b = 0;
        for (edges) |e| c.b += @intFromBool(len >= e);
        var k: usize = 0;
        var best = rival;
        for (1..n + 1) |i| {
            const v = cost.chainTokens(&c.p[c.b], i) / d.lineMs(i + 1);
            if (v > best) {
                best = v;
                k = i;
            }
        }
        if (k == 0) { // tried now and then all the same: the acceptance stays fresh
            c.losing += 1;
            if (c.losing % probe_every != 0) return 0;
            k = @min(n, 2);
        }
        @memcpy(out[0..k], history[at..][0..k]);
        return k;
    }

    /// The last proposal's result.
    pub fn observe(c: *Copy, accepted: usize, drafted: usize) void {
        for (c.p[c.b][0..@min(drafted, accepted + 1, max)], 0..) |*x, i| {
            x.* += 0.12 * (@as(f64, @floatFromInt(@intFromBool(i < accepted))) - x.*);
        }
    }
};

const testing = std.testing;

test "copies what followed the last match, longer matches trusted sooner" {
    var c = try Copy.init(testing.allocator);
    defer c.deinit();
    var h: [100]u32 = undefined;
    for (&h, 0..) |*x, i| x.* = @intCast(i % 60); // 60.. repeats 0..39: a match of 40
    const d: spec.Depth = .{ .from_table = true };
    var out: [7]u32 = undefined;
    try testing.expectEqual(@as(usize, 7), c.propose(&h, &out, &d, 0.04));
    try testing.expectEqual(@as(usize, 2), c.b);
    for (out, 40..) |t, i| try testing.expectEqual(@as(u32, @intCast(i)), t);
    // nothing seen before: no draft; a rival no copy can beat: none either
    try testing.expectEqual(@as(usize, 0), c.propose(h[0..60], &out, &d, 0.04));
    try testing.expectEqual(@as(usize, 0), c.propose(&h, &out, &d, 1e9));
}

test "copies that fail give way to the drafter, and are tried again now and then" {
    var c = try Copy.init(testing.allocator);
    defer c.deinit();
    var h: [100]u32 = undefined;
    for (&h, 0..) |*x, i| x.* = @intCast(i % 60);
    const d: spec.Depth = .{ .from_table = true };
    const rival = 2.0 / d.roundMs(3);
    var out: [7]u32 = undefined;
    var used: usize = 0;
    for (0..200) |_| {
        const n = c.propose(&h, &out, &d, rival);
        if (n == 0) continue;
        used += 1;
        c.observe(0, n);
    }
    try testing.expect(used > 5 and used < 40);
}

test "the index follows a history cut back and rewritten" {
    var c = try Copy.init(testing.allocator);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    var h: std.ArrayList(u32) = .empty;
    defer h.deinit(testing.allocator);
    const d: spec.Depth = .{ .from_table = true };
    var out: [7]u32 = undefined;
    for (0..400) |_| {
        for (0..r.uintAtMost(usize, 12)) |_| try h.append(testing.allocator, r.uintLessThan(u32, 3));
        if (r.uintLessThan(u32, 4) == 0) h.items.len -= r.uintAtMost(usize, @min(h.items.len, 9));
        const n = c.propose(h.items, &out, &d, 0);
        try testing.expectEqual(h.items.len, c.index.tokens.items.len);
        try testing.expect(n <= out.len);
    }
}
