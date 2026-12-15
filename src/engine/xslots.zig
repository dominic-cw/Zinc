//! The expert cache's bookkeeping, without the GPU (xcache.zig runs it, `zn bench xcache`
//! replays traces through it). Each layer owns slots [base[l], base[l+1]).
//! lfu (default): every use bumps the expert's count (by its router weight if `weighted`),
//! halved every `half` tokens; a token's
//! misses are candidates, and after the token the `fills` that gain most over their layer's
//! weakest slot are admitted. lru2 (ZINC_XCACHE_POLICY=lru2, the old one): least recently
//! used, admitted on the second miss, first come in layer order. Strata's batched swaps are
//! lfu with every 2, margin 1.5, min_count 2, half 16.6 (x0.92 a round) and many fills.
const std = @import("std");

pub const Policy = enum { lru2, lfu };
pub const Fill = struct { li: u32, e: u32, slot: u32 };
pub const max_fills = 256;
const max_cand = 4096;
const busy: i32 = -2; // owner: being filled; slot_of: chosen, not landed

pub const Opts = struct {
    policy: Policy = .lfu,
    fills: usize = 3, // admissions a token (3 staged behind the lm_head)
    empty_fills: usize = 0, // extra admissions a token into empty slots (fast cold-cache warmup)
    half: f32 = 64, // lfu: tokens for a count to halve
    weighted: bool = false, // lfu: a use counts its router weight (lookupW), not 1
    res_layers: usize = 0, // xcache: the first layers are resident (no slots)
    every: u32 = 1, // lfu: admit every this many tokens, the round's misses together
    margin: f32 = 0, // lfu: a candidate must beat its layer's weakest slot by more
    min_count: f32 = 0, // lfu: ... and count at least this
    rebal: u32 = 0, // tokens between per-layer quota rebalances (shares); 0: fixed quotas
    bits: [2]u8 = .{ 4, 4 }, // xcache: the widest gate_up and down formats (a slot's size)

    /// Strata's adaptation (docs/research/strata-comparison.md section 1).
    pub fn strata(fills: usize) Opts {
        return .{ .fills = fills, .every = 2, .margin = 1.5, .min_count = 2, .half = 16.6 };
    }
};

pub const Slots = struct {
    layers: usize,
    experts: usize,
    o: Opts,
    base: []u32, // [L + 1]
    slot_of: []i32, // [L][E] slot or -1
    owner: []i32, // [slots] expert or -1
    used: []u64, // [slots] lru2: last use
    misses: []u8, // [L][E] lru2
    cnt: []f32, // [L][E] lfu: count at `at`
    at: []u32, // [L][E] lfu: token of the count
    cand: []u32, // lfu: this token's misses, li * E + e
    vic: []u32, // [L] lfu: the layer's weakest slot ...
    vsc: []f32, // [L] ... its score
    vok: []bool, // [L] ... known this pick
    n_cand: usize = 0,
    clock: u64 = 0,
    token: u32 = 0,
    fills_left: usize = 0,
    pending: [max_fills]Fill = undefined,
    n_pending: usize = 0,
    hits: u64 = 0,
    lookups: u64 = 0,
    fills: u64 = 0,

    /// quota[l] slots for layer l.
    pub fn init(gpa: std.mem.Allocator, experts: usize, quota: []const usize, o: Opts) !Slots {
        const L = quota.len;
        var oo = o;
        if (!(oo.half > 0)) oo.half = 64; // 0/-1/NaN would NaN every score (inf: no decay, kept)
        var s: Slots = .{ .layers = L, .experts = experts, .o = oo, .base = &.{}, .slot_of = &.{}, .owner = &.{}, .used = &.{}, .misses = &.{}, .cnt = &.{}, .at = &.{}, .cand = &.{}, .vic = &.{}, .vsc = &.{}, .vok = &.{} };
        s.o.fills = @min(o.fills, max_fills);
        s.fills_left = s.o.fills;
        errdefer s.deinit(gpa);
        s.base = try gpa.alloc(u32, L + 1);
        s.base[0] = 0;
        for (quota, 0..) |q, l| s.base[l + 1] = s.base[l] + @as(u32, @intCast(@min(q, experts)));
        const n = s.base[L];
        s.slot_of = try gpa.alloc(i32, L * experts);
        s.owner = try gpa.alloc(i32, n);
        s.used = try gpa.alloc(u64, n);
        s.misses = try gpa.alloc(u8, L * experts);
        s.cnt = try gpa.alloc(f32, L * experts);
        s.at = try gpa.alloc(u32, L * experts);
        s.cand = try gpa.alloc(u32, max_cand);
        s.vic = try gpa.alloc(u32, L);
        s.vsc = try gpa.alloc(f32, L);
        s.vok = try gpa.alloc(bool, L);
        @memset(s.slot_of, -1);
        @memset(s.owner, -1);
        @memset(s.used, 0);
        @memset(s.misses, 0);
        @memset(s.cnt, 0);
        @memset(s.at, 0);
        return s;
    }

    pub fn deinit(s: *Slots, gpa: std.mem.Allocator) void {
        for ([_][]u32{ s.base, s.at, s.cand, s.vic }) |b| gpa.free(b);
        gpa.free(s.vsc);
        gpa.free(s.vok);
        for ([_][]i32{ s.slot_of, s.owner }) |b| gpa.free(b);
        gpa.free(s.used);
        gpa.free(s.misses);
        gpa.free(s.cnt);
    }

    pub fn total(s: *const Slots) usize {
        return s.base[s.layers];
    }

    /// The expert's count now.
    pub fn score(s: *const Slots, i: usize) f32 {
        const dt: f32 = @floatFromInt(s.token -% s.at[i]);
        return s.cnt[i] * std.math.exp2(-dt / s.o.half);
    }

    /// The slot of (layer, expert) if cached; counts the use.
    pub fn lookup(s: *Slots, li: usize, e: usize) ?u32 {
        return s.lookupW(li, e, 1);
    }

    /// lookup, the use counted as w.
    pub fn lookupW(s: *Slots, li: usize, e: usize, w: f32) ?u32 {
        s.lookups += 1;
        const i = li * s.experts + e;
        if (s.o.policy == .lfu) {
            s.cnt[i] = s.score(i) + (if (s.o.weighted) w else 1);
            s.at[i] = s.token;
        }
        const sl = s.slot_of[i];
        if (sl < 0) return null;
        s.clock += 1;
        s.used[@intCast(sl)] = s.clock;
        s.hits += 1;
        return @intCast(sl);
    }

    /// The slot of (layer, expert) if it has landed, counting nothing: the prefill
    /// streamer copying an expert is not a use (no LFU/LRU score, no hit).
    pub fn peek(s: *const Slots, li: usize, e: usize) ?u32 {
        const sl = s.slot_of[li * s.experts + e];
        return if (sl < 0) null else @intCast(sl);
    }

    /// Experts of layer li a slot actually holds (landed, peeked): the quota
    /// (base[li+1]-base[li]) is only capacity; occupancy is what the streamer
    /// can copy device-to-device, so the cost model credits this, not the quota.
    pub fn heldCount(s: *const Slots, li: usize) usize {
        var n: usize = 0;
        for (0..s.experts) |e| n += @intFromBool(s.peek(li, e) != null);
        return n;
    }

    pub fn beginToken(s: *Slots) void {
        s.fills_left = s.o.fills;
        s.drop(); // left by a failed step
        if (s.token % @max(1, s.o.every) == 0) s.n_cand = 0;
        s.token +%= 1;
    }

    /// After a miss. lru2 may queue a fill now (returned); lfu decides in endToken.
    pub fn missed(s: *Slots, li: usize, e: usize) ?Fill {
        if (s.base[li + 1] == s.base[li]) return null;
        if (s.o.policy == .lfu) {
            if (s.n_cand < max_cand) s.cand[s.n_cand] = @intCast(li * s.experts + e);
            s.n_cand += @intFromBool(s.n_cand < max_cand);
            return null;
        }
        const i = li * s.experts + e;
        if (s.fills_left == 0) return null;
        if (s.misses[i] < 1) {
            s.misses[i] += 1;
            return null;
        }
        s.misses[i] = 0;
        s.fills_left -= 1;
        var victim: usize = s.base[li];
        for (s.base[li]..s.base[li + 1]) |sl| {
            if (s.used[sl] < s.used[victim]) victim = sl;
        }
        return s.take(li, e, victim);
    }

    /// The slot is taken now (no lookup hits it until land), filled after the step.
    fn take(s: *Slots, li: usize, e: usize, victim: usize) Fill {
        if (s.owner[victim] >= 0) s.slot_of[li * s.experts + @as(usize, @intCast(s.owner[victim]))] = -1;
        s.owner[victim] = busy;
        s.clock += 1;
        s.used[victim] = s.clock;
        const f: Fill = .{ .li = @intCast(li), .e = @intCast(e), .slot = @intCast(victim) };
        // a layer of one slot can pick it twice a token: the later expert takes it
        for (s.pending[0..s.n_pending]) |*p| if (p.slot == victim) {
            p.* = f;
            return f;
        };
        s.pending[s.n_pending] = f;
        s.n_pending += 1;
        return f;
    }

    /// The layer's weakest slot (an empty one first; not one being filled) and its score.
    fn weakest(s: *const Slots, li: usize) struct { u32, f32 } {
        var v: u32 = s.base[li];
        var vs: f32 = std.math.inf(f32);
        for (s.base[li]..s.base[li + 1]) |sl| {
            const o = s.owner[sl];
            if (o == busy) continue;
            const sc: f32 = if (o < 0) -1 else s.score(li * s.experts + @as(usize, @intCast(o)));
            if (sc < vs) {
                v = @intCast(sl);
                vs = sc;
            }
        }
        return .{ v, vs };
    }

    /// lfu: admit the token's best candidates (each must beat its layer's weakest slot).
    /// When empty_fills > fills, empty slots (vsc < 0) may admit up to empty_fills per token
    /// while evictions (vsc >= 0) stay capped at fills.
    pub fn endToken(s: *Slots) void {
        if (s.o.policy != .lfu or s.n_cand == 0 or s.token % @max(1, s.o.every) != 0) return;
        @memset(s.vok, false);
        const cap_empty = @min(max_fills, @max(s.o.fills, s.o.empty_fills));
        var empty_left: usize = cap_empty -| s.n_pending;
        while (s.fills_left > 0 or empty_left > 0) {
            var best: ?usize = null;
            var best_empty = false;
            var gain: f32 = s.o.margin;
            for (s.cand[0..s.n_cand], 0..) |i, ci| {
                if (s.slot_of[i] != -1) continue; // cached, or picked already
                if (s.o.min_count > 0 and s.score(i) < s.o.min_count) continue;
                const li = i / s.experts;
                if (!s.vok[li]) {
                    s.vic[li], s.vsc[li] = s.weakest(li);
                    s.vok[li] = true;
                }
                const is_empty = s.vsc[li] < 0;
                if (!is_empty and s.fills_left == 0) continue;
                if (empty_left == 0) continue; // total cap: every pick spends empty_left
                const g = s.score(i) - s.vsc[li];
                if (g > gain) {
                    best = ci;
                    best_empty = is_empty;
                    gain = g;
                }
            }
            const i = s.cand[best orelse break];
            const li = i / s.experts;
            // empty_left is also the total cap (rowbuf is sized cap_empty slots): every pick
            // spends it, but only evictions spend fills_left. The PR also spent fills_left on
            // empty picks, so a burst into empty slots starved evictions in full layers.
            empty_left -= 1;
            if (!best_empty) s.fills_left -= 1;
            _ = s.take(li, i % s.experts, s.vic[li]);
            s.slot_of[i] = busy; // not a candidate again until it lands
            s.vok[li] = false;
        }
    }

    /// The queued fills are in VRAM: lookups find them now.
    pub fn land(s: *Slots) void {
        for (s.pending[0..s.n_pending]) |p| {
            s.fills += 1;
            s.owner[p.slot] = @intCast(p.e);
            s.slot_of[p.li * s.experts + p.e] = @intCast(p.slot);
        }
        s.n_pending = 0;
    }

    /// New quotas (xadapt.zig, between steps): each layer keeps its strongest entries (lfu:
    /// count, lru2: recency), the rest are evicted; pending fills are dropped. Returns, for
    /// each new slot, the old slot it took over or -1 (empty); the caller frees it.
    pub fn resize(s: *Slots, gpa: std.mem.Allocator, quota: []const usize) ![]i32 {
        std.debug.assert(quota.len == s.layers);
        s.drop();
        var n: usize = 0;
        for (quota) |q| n += @min(q, s.experts);
        const from = try gpa.alloc(i32, n);
        errdefer gpa.free(from);
        const owner = try gpa.alloc(i32, n);
        errdefer gpa.free(owner);
        const used = try gpa.alloc(u64, n);
        errdefer gpa.free(used);
        const keys = try gpa.alloc(struct { k: f64, sl: u32 }, @max(1, s.total()));
        defer gpa.free(keys);
        @memset(from, -1);
        @memset(owner, -1);
        @memset(used, 0);
        var at: u32 = 0;
        for (0..s.layers) |l| {
            var m: usize = 0;
            for (s.base[l]..s.base[l + 1]) |sl| if (s.owner[sl] >= 0) {
                const i = l * s.experts + @as(usize, @intCast(s.owner[sl]));
                keys[m] = .{ .k = if (s.o.policy == .lfu) s.score(i) else @floatFromInt(s.used[sl]), .sl = @intCast(sl) };
                m += 1;
            };
            const Key = @TypeOf(keys[0]);
            std.mem.sort(Key, keys[0..m], {}, struct {
                fn f(_: void, a: Key, b: Key) bool {
                    return a.k > b.k;
                }
            }.f);
            const q: u32 = @intCast(@min(quota[l], s.experts));
            for (keys[0..m], 0..) |kv, j| {
                const e: usize = @intCast(s.owner[kv.sl]);
                if (j < q) {
                    from[at + j] = @intCast(kv.sl);
                    owner[at + j] = @intCast(e);
                    used[at + j] = s.used[kv.sl];
                    s.slot_of[l * s.experts + e] = @intCast(at + j);
                } else s.slot_of[l * s.experts + e] = -1;
            }
            s.base[l] = at;
            at += q;
        }
        s.base[s.layers] = at;
        gpa.free(s.owner);
        gpa.free(s.used);
        s.owner = owner;
        s.used = used;
        return from;
    }

    /// Empty slot sl: no owner, and its expert's slot_of is -1.
    pub fn evict(s: *Slots, sl: usize) void {
        const e = s.owner[sl];
        if (e >= 0) for (0..s.layers) |l| if (sl >= s.base[l] and sl < s.base[l + 1]) {
            s.slot_of[l * s.experts + @as(usize, @intCast(e))] = -1;
            break;
        };
        s.owner[sl] = -1;
    }

    /// Forget the pending fills: their slots stay empty.
    fn drop(s: *Slots) void {
        for (s.pending[0..s.n_pending]) |p| {
            s.owner[p.slot] = -1;
            if (s.slot_of[p.li * s.experts + p.e] == busy) s.slot_of[p.li * s.experts + p.e] = -1;
        }
        s.n_pending = 0;
    }
};

test "empty_fills: burst into empty slots does not starve evictions in full layers" {
    const gpa = std.testing.allocator;
    var s = try Slots.init(gpa, 32, &.{ 4, 4 }, .{ .fills = 3, .empty_fills = 32, .half = std.math.inf(f32) });
    defer s.deinit(gpa);
    // layer 1 full: experts 0..3 landed once (score 1)
    s.beginToken();
    for (0..4) |e| {
        _ = s.lookup(1, e);
        _ = s.missed(1, e);
    }
    s.endToken();
    s.land();
    // token 2: layer 0 empty slots, hot candidates (score 20); layer 1 hot candidates (score 10)
    s.beginToken();
    for (0..4) |e| {
        for (0..20) |_| _ = s.lookup(0, e);
        _ = s.missed(0, e);
    }
    for (0..4) |e| {
        for (0..10) |_| _ = s.lookup(1, 4 + e);
        _ = s.missed(1, 4 + e);
    }
    s.endToken();
    var l0: usize = 0;
    var l1: usize = 0;
    for (s.pending[0..s.n_pending]) |p| {
        if (p.li == 0) l0 += 1 else l1 += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), l0); // all empty slots burst-filled
    try std.testing.expectEqual(@as(usize, 3), l1); // evictions still get the full fills budget
}

test "init: a half that is not > 0 becomes the default (inf keeps: no decay)" {
    const gpa = std.testing.allocator;
    for ([_]f32{ 0, -1, std.math.nan(f32) }) |h| {
        var s = try Slots.init(gpa, 8, &.{3}, .{ .half = h });
        defer s.deinit(gpa);
        try std.testing.expectEqual(@as(f32, 64), s.o.half);
    }
    var s = try Slots.init(gpa, 8, &.{3}, .{ .half = std.math.inf(f32) });
    defer s.deinit(gpa);
    try std.testing.expectEqual(std.math.inf(f32), s.o.half);
}

test "resize keeps each layer's strongest entries and drops the rest" {
    const gpa = std.testing.allocator;
    var s = try Slots.init(gpa, 8, &.{ 3, 3 }, .{ .fills = 8 });
    defer s.deinit(gpa);
    // layer 0: expert 1 used 3 times, 2 twice, 5 once; layer 1: expert 7 once
    for ([_][2]usize{ .{ 0, 1 }, .{ 0, 1 }, .{ 0, 1 }, .{ 0, 2 }, .{ 0, 2 }, .{ 0, 5 }, .{ 1, 7 } }) |u| {
        _ = s.lookup(u[0], u[1]);
        _ = s.missed(u[0], u[1]);
    }
    s.endToken();
    s.land();
    try std.testing.expect(s.slot_of[5] >= 0 and s.slot_of[8 + 7] >= 0);
    const from = try s.resize(gpa, &.{ 2, 4 });
    defer gpa.free(from);
    try std.testing.expectEqual(@as(usize, 6), s.total());
    try std.testing.expect(s.slot_of[1] >= 0 and s.slot_of[2] >= 0 and s.slot_of[5] == -1);
    const e7: usize = @intCast(s.slot_of[8 + 7]);
    try std.testing.expect(e7 >= 2 and from[e7] >= 3); // moved to layer 1's new range
    try std.testing.expectEqual(@as(?u32, @intCast(e7)), s.lookup(1, 7));
    try std.testing.expectEqual(@as(i32, -1), from[5]); // an empty new slot
}
