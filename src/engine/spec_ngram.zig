const std = @import("std");
const spec = @import("spec.zig");

pub const Options = struct {
    min_match: usize = 2,
    max_match: usize = 12,
};

/// One hash table per length keeps append work proportional to max_match.
/// Each history position stores the previous position for each hash, so
/// rollback restores the old table heads without rebuilding the index.
/// Compact 32-bit hashes and links keep storage linear in history length for
/// a fixed match range. Positions are one-based. Zero ends a chain.
pub const Index = struct {
    const Table = struct {
        heads: std.AutoHashMapUnmanaged(u32, u32) = .empty,
        removals: usize = 0,

        fn remove(self: *Table, key: u32) void {
            _ = self.heads.remove(key);
            self.removals += 1;
            // Bound the extra probe work from tombstones during repeated rollback.
            if (self.removals >= self.heads.capacity() / 8) {
                self.heads.rehash(std.hash_map.AutoContext(u32){});
                self.removals = 0;
            }
        }
    };
    const Hash = struct {
        value: u64 = 0xcbf29ce484222325,

        // Walk from the newest token back to compute all suffix hashes in one pass.
        fn extend(self: *Hash, token: u32) u32 {
            self.value = (self.value ^ token) *% 0x100000001b3;
            return @truncate(self.value ^ (self.value >> 32));
        }
    };

    allocator: std.mem.Allocator,
    min_match: usize,
    max_match: usize,
    tables: []Table,
    tokens: std.ArrayList(u32) = .empty,
    previous: std.ArrayList(u32) = .empty,

    pub fn init(allocator: std.mem.Allocator, options: Options) !Index {
        if (options.min_match == 0 or options.min_match > options.max_match or
            options.max_match > std.math.maxInt(u32)) return error.InvalidMatchRange;
        const tables = try allocator.alloc(Table, options.max_match - options.min_match + 1);
        @memset(tables, .{});
        return .{
            .allocator = allocator,
            .min_match = options.min_match,
            .max_match = options.max_match,
            .tables = tables,
        };
    }

    pub fn deinit(self: *Index) void {
        for (self.tables) |*table| table.heads.deinit(self.allocator);
        self.allocator.free(self.tables);
        self.tokens.deinit(self.allocator);
        self.previous.deinit(self.allocator);
        self.* = undefined;
    }

    /// Clear the history and retain capacity for the next prompt.
    pub fn reset(self: *Index) void {
        for (self.tables) |*table| {
            table.heads.clearRetainingCapacity();
            table.removals = 0;
        }
        self.tokens.clearRetainingCapacity();
        self.previous.clearRetainingCapacity();
    }

    /// Append one prompt or generated token. Allocation failure leaves the index valid.
    pub fn append(self: *Index, token: u32) !void {
        const end = self.tokens.items.len + 1;
        const position = std.math.cast(u32, end) orelse return error.HistoryTooLong;
        const longest = @min(end, self.max_match);
        const count = longest -| (self.min_match - 1);
        try self.tokens.ensureUnusedCapacity(self.allocator, 1);
        try self.previous.ensureUnusedCapacity(self.allocator, count);
        for (self.tables[0..count]) |*table| try table.heads.ensureUnusedCapacity(self.allocator, 1);

        self.tokens.appendAssumeCapacity(token);
        if (count == 0) return;
        const row = self.previous.addManyAsSliceAssumeCapacity(count);
        var hash: Hash = .{};
        for (1..longest + 1) |length| {
            const key = hash.extend(self.tokens.items[end - length]);
            if (length < self.min_match) continue;
            const column = length - self.min_match;
            const entry = self.tables[column].heads.getOrPutAssumeCapacity(key);
            row[column] = if (entry.found_existing) entry.value_ptr.* else 0;
            entry.value_ptr.* = position;
        }
    }

    /// Remove all tokens after len. len must be at most the indexed length.
    pub fn truncate(self: *Index, len: usize) void {
        std.debug.assert(len <= self.tokens.items.len);
        while (self.tokens.items.len > len) {
            const end = self.tokens.items.len;
            const longest = @min(end, self.max_match);
            const count = longest -| (self.min_match - 1);
            if (count != 0) {
                const row_start = self.previous.items.len - count;
                var hash: Hash = .{};
                for (1..longest + 1) |length| {
                    const key = hash.extend(self.tokens.items[end - length]);
                    if (length < self.min_match) continue;
                    const column = length - self.min_match;
                    const prior = self.previous.items[row_start + column];
                    const table = &self.tables[column];
                    if (prior == 0) {
                        table.remove(key);
                    } else {
                        table.heads.getPtr(key).?.* = prior;
                    }
                }
                self.previous.items.len = row_start;
            }
            self.tokens.items.len -= 1;
        }
    }

    // Rows grow by one link per token until they reach the configured width.
    fn rowStart(self: *const Index, end: usize) usize {
        const earlier_rows = end - self.min_match;
        const ramp = @min(earlier_rows, self.tables.len - 1);
        return ramp * (ramp + 1) / 2 + (earlier_rows - ramp) * self.tables.len;
    }

    /// history must be the indexed sequence, with all appends and truncations
    /// already applied to this drafter. out may be empty.
    pub fn propose(self: *const Index, history: []const u32, out: []u32) usize {
        if (out.len == 0) return 0;
        const prior = self.find(history) orelse return 0;
        const count = @min(out.len, history.len - prior);
        @memcpy(out[0..count], self.tokens.items[prior..][0..count]);
        return count;
    }

    /// Where the longest match of history's last tokens ends (the latest of equals): what
    /// followed it starts there. history as for propose.
    pub fn find(self: *const Index, history: []const u32) ?usize {
        const end = history.len;
        std.debug.assert(end == self.tokens.items.len);
        if (end <= self.min_match) return null;

        var length = @min(end - 1, self.max_match);
        const row = self.rowStart(end);
        while (length >= self.min_match) : (length -= 1) {
            const column = length - self.min_match;
            const suffix = history[end - length ..];
            // The current suffix is the bucket head. Its link skips itself.
            var prior: usize = self.previous.items[row + column];
            while (prior != 0) {
                // Hash collisions share a chain. Check tokens before drafting.
                if (std.mem.eql(u32, history[prior - length .. prior], suffix)) return prior;
                prior = self.previous.items[self.rowStart(prior) + column];
            }
        }
        return null;
    }
};

pub const AdaptiveDepth = struct {
    max_depth: usize,
    accepted_ema: f64 = 0,

    pub fn init(max_depth: usize) AdaptiveDepth {
        std.debug.assert(max_depth > 0);
        return .{ .max_depth = max_depth };
    }

    pub fn observe(self: *AdaptiveDepth, accepted: usize, drafted: usize) void {
        if (drafted == 0) return;
        const sample: f64 = @floatFromInt(@min(accepted, drafted));
        self.accepted_ema += 0.25 * (sample - self.accepted_ema);
    }

    /// Allow one more token than the rounded acceptance estimate to probe deeper.
    pub fn suggest(self: AdaptiveDepth) usize {
        const depth = @round(self.accepted_ema) + 1;
        if (depth >= @as(f64, @floatFromInt(self.max_depth))) return self.max_depth;
        return @intFromFloat(depth);
    }
};

/// Index only the history visible to the verifier, including its pending sample.
/// Token recycling (arXiv 2408.08696, ZINC_SPEC_RECYCLE=1): with no match, a chain of the
/// model's last top token after each token (every verified node's, drafts' included).
pub const Lookup = struct {
    index: Index,
    depth: AdaptiveDepth,
    recycle: bool = false,
    /// Overrides spec.adaptDefault() (tests pin the fixed depth without the environment).
    adapt: ?bool = null,
    next: std.ArrayList(u32) = .empty, // [token] its last top successor, none: not seen
    recycled: u64 = 0, // proposals that came from it

    pub const none = std.math.maxInt(u32);

    pub fn init(allocator: std.mem.Allocator, max_depth: usize, options: Options) !Lookup {
        if (max_depth == 0) return error.InvalidDraftDepth;
        const on = if (std.c.getenv("ZINC_SPEC_RECYCLE")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        return .{ .index = try Index.init(allocator, options), .depth = .init(max_depth), .recycle = on };
    }

    pub fn deinit(self: *Lookup) void {
        self.next.deinit(self.index.allocator);
        self.index.deinit();
    }

    fn rows(ctx: *anyopaque, nodes: []const u32, top: []const u32) void {
        const self: *Lookup = @ptrCast(@alignCast(ctx));
        for (nodes, top) |t, n| {
            if (t >= self.next.items.len) {
                const old = self.next.items.len;
                self.next.resize(self.index.allocator, t + 1) catch return;
                @memset(self.next.items[old..], none);
            }
            self.next.items[t] = n;
        }
    }

    /// The recycled chain after root.
    fn chain(self: *Lookup, root: u32, out: []u32) usize {
        var t = root;
        for (out, 0..) |*o, i| {
            const n = if (t < self.next.items.len) self.next.items[t] else none;
            if (n == none) return i;
            o.* = n;
            t = n;
        }
        return out.len;
    }

    pub fn specOptions(self: *Lookup) spec.Options {
        return .{
            .drafter = .{ .ctx = self, .propose = propose, .prompt = prompt, .observe = observe, .rows = if (self.recycle) rows else null },
            .max_draft = self.depth.max_depth,
            .min_accept = 0.4,
            .adapt = self.adapt orelse spec.adaptDefault(),
        };
    }

    fn prompt(ctx: *anyopaque, prefix: []const u32, kept: bool) void {
        const self: *Lookup = @ptrCast(@alignCast(ctx));
        const indexed = self.index.tokens.items;
        const common = @min(prefix.len, indexed.len);
        if (!kept or !std.mem.eql(u32, prefix[0..common], indexed[0..common])) {
            self.index.reset();
            self.depth.accepted_ema = 0;
        } else if (prefix.len < indexed.len) {
            self.index.truncate(prefix.len);
            self.depth.accepted_ema = 0;
        }
    }

    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *Lookup = @ptrCast(@alignCast(ctx));
        // Between prompt callbacks, each proposal extends the previous history.
        // This also catches up after plain steps while the acceptance gate is paused.
        for (history[self.index.tokens.items.len..]) |token| self.index.append(token) catch return 0;
        const lim = out[0..@min(out.len, self.depth.suggest())];
        const n = self.index.propose(history, lim);
        if (n > 0 or !self.recycle or history.len == 0) return n;
        const r = self.chain(history[history.len - 1], lim);
        self.recycled += @intFromBool(r > 0);
        return r;
    }

    fn observe(ctx: *anyopaque, accepted: usize, drafted: usize) void {
        const self: *Lookup = @ptrCast(@alignCast(ctx));
        self.depth.observe(accepted, drafted);
    }
};

pub fn bruteForce(history: []const u32, out: []u32, options: Options) usize {
    if (history.len <= options.min_match) return 0;
    var length = @min(options.max_match, history.len - 1);
    while (length >= options.min_match) : (length -= 1) {
        const suffix = history[history.len - length ..];
        var end = history.len - 1;
        while (end >= length) : (end -= 1) {
            if (std.mem.eql(u32, history[end - length .. end], suffix)) {
                const count = @min(out.len, history.len - end);
                @memcpy(out[0..count], history[end..][0..count]);
                return count;
            }
        }
    }
    return 0;
}

test "randomized proposals agree with brute force after append, truncate, and reset" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x6483c615);
    const random = prng.random();
    const ranges = [_]Options{ .{}, .{ .min_match = 1, .max_match = 1 }, .{
        .min_match = 3,
        .max_match = 19,
    }, .{ .min_match = 7, .max_match = 7 } };
    for (ranges) |options| {
        var drafter = try Index.init(allocator, options);
        defer drafter.deinit();
        for ([_]u32{ 1, 2, 3, 13, 0 }) |alphabet| {
            var history: [256]u32 = undefined;
            var len: usize = 0;
            drafter.reset();
            for (0..4000) |_| {
                if (len == history.len or (len != 0 and random.uintLessThan(u8, 12) == 0)) {
                    len = if (random.boolean()) len - 1 else random.uintLessThan(usize, len);
                    drafter.truncate(len);
                } else {
                    const token = if (alphabet == 0) random.int(u32) else random.uintLessThan(u32, alphabet);
                    try drafter.append(token);
                    history[len] = token;
                    len += 1;
                }

                var actual: [24]u32 = @splat(0);
                var expected: [24]u32 = @splat(0);
                const limit = random.uintLessThan(usize, actual.len + 1);
                const count = drafter.propose(history[0..len], actual[0..limit]);
                try std.testing.expectEqual(bruteForce(history[0..len], expected[0..limit], options), count);
                try std.testing.expectEqualSlices(u32, &expected, &actual);
            }
        }
    }
}

test "longest match can overlap the current suffix and its continuation" {
    const history = [_]u32{ 1, 2, 3, 1, 2, 3, 1, 2, 3 };
    var drafter = try Index.init(std.testing.allocator, .{});
    defer drafter.deinit();
    for (history) |token| try drafter.append(token);

    var out: [8]u32 = undefined;
    const count = drafter.propose(&history, &out);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, out[0..count]);
}

test "latest equal match wins and rollback restores the previous match" {
    const history = [_]u32{ 1, 2, 7, 1, 2, 8, 1, 2 };
    var drafter = try Index.init(std.testing.allocator, .{});
    defer drafter.deinit();
    for (history) |token| try drafter.append(token);

    var out: [1]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 1), drafter.propose(&history, &out));
    try std.testing.expectEqual(@as(u32, 8), out[0]);
    drafter.truncate(5);
    try std.testing.expectEqual(@as(usize, 1), drafter.propose(history[0..5], &out));
    try std.testing.expectEqual(@as(u32, 7), out[0]);
}

test "longer match wins over a newer shorter match" {
    const history = [_]u32{ 9, 1, 2, 7, 8, 1, 2, 6, 9, 1, 2 };
    var drafter = try Index.init(std.testing.allocator, .{});
    defer drafter.deinit();
    for (history) |token| try drafter.append(token);

    var out: [1]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 1), drafter.propose(&history, &out));
    try std.testing.expectEqual(@as(u32, 7), out[0]);
}

test "a newer hash collision does not hide an exact match" {
    const a = [_]u32{ 299158413, 1011969545 };
    const b = [_]u32{ 4267337167, 4013619585 };
    var hash_a: Index.Hash = .{};
    var hash_b: Index.Hash = .{};
    _ = hash_a.extend(a[1]);
    _ = hash_b.extend(b[1]);
    try std.testing.expectEqual(hash_a.extend(a[0]), hash_b.extend(b[0]));

    const history = a ++ [_]u32{7} ++ b ++ [_]u32{8} ++ a;
    var drafter = try Index.init(std.testing.allocator, .{ .max_match = 2 });
    defer drafter.deinit();
    for (history) |token| try drafter.append(token);

    var out: [1]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 1), drafter.propose(&history, &out));
    try std.testing.expectEqual(@as(u32, 7), out[0]);
    drafter.truncate(3);
    for (a) |token| try drafter.append(token);
    try std.testing.expectEqual(@as(usize, 1), drafter.propose(&(history[0..3].* ++ a), &out));
    try std.testing.expectEqual(@as(u32, 7), out[0]);
}

test "adaptive depth rises with acceptance and drops with rejection" {
    var depth = AdaptiveDepth.init(6);
    try std.testing.expectEqual(@as(usize, 1), depth.suggest());
    depth.observe(0, 0);
    try std.testing.expectEqual(@as(usize, 1), depth.suggest());
    depth.observe(4, 4);
    try std.testing.expectEqual(@as(usize, 2), depth.suggest());
    for (0..16) |_| depth.observe(6, 6);
    try std.testing.expectEqual(@as(usize, 6), depth.suggest());
    for (0..16) |_| depth.observe(0, 6);
    try std.testing.expectEqual(@as(usize, 1), depth.suggest());
}

test "ReleaseFast timing for one million appends and 100000 proposals" {
    if (@import("builtin").mode != .fast) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const history = try allocator.alloc(u32, 1_000_000);
    defer allocator.free(history);
    var prng = std.Random.DefaultPrng.init(123);
    const random = prng.random();
    for (history[0 .. history.len - 24]) |*token| token.* = random.int(u32);
    for (history[history.len - 24 ..], 0..) |*token, i| token.* = @intCast(i % 12);

    var drafter = try Index.init(allocator, .{});
    defer drafter.deinit();
    const io = std.testing.io;
    const append_start = std.Io.Timestamp.now(io, .awake);
    for (history) |token| try drafter.append(token);
    const propose_start = std.Io.Timestamp.now(io, .awake);

    var out: [16]u32 = undefined;
    var drafted: usize = 0;
    for (0..100_000) |_| {
        drafted += drafter.propose(history, &out);
        std.mem.doNotOptimizeAway(&out);
    }
    const finish = std.Io.Timestamp.now(io, .awake);
    try std.testing.expectEqual(@as(usize, 1_200_000), drafted);
    std.debug.print("\n1M appends: {d} ms | 100k proposals: {d} us\n", .{
        @divTrunc(append_start.durationTo(propose_start).nanoseconds, std.time.ns_per_ms),
        @divTrunc(propose_start.durationTo(finish).nanoseconds, std.time.ns_per_us),
    });
}
