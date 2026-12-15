//! Per-layer slot quotas from the lfu counts (Opts.rebal): the slots the layers hold go to
//! the strongest (layer, expert) counts of all layers, at least `floor` a used layer. A layer
//! holding no slots (resident, or not cacheable) keeps none.
const std = @import("std");
const Slots = @import("xslots.zig").Slots;

/// Slots a used layer keeps whatever its counts (ZINC_XCACHE_FLOOR).
pub var floor: usize = 2;
/// Marginal score ratio required before stealing a warm slot from another layer (ZINC_XCACHE_REBAL_MARGIN).
pub var margin: f32 = 1.25;
/// Minimum slot moves required before rewriting quotas (avoids one-slot churn).
pub const min_moves: usize = 2;

/// Rebalance s now (between tokens, nothing pending); returns resize's map, or null if
/// nothing moved. The caller frees it.
pub fn rebalance(gpa: std.mem.Allocator, s: *Slots) !?[]i32 {
    const q = try gpa.alloc(usize, s.layers);
    defer gpa.free(q);
    const moved = try sharesHyst(gpa, s, floor, margin, 0, q);
    if (moved < min_moves) return null;
    return try s.resize(gpa, q);
}

/// Hysteresis-guarded marginal rebalancing starting from current per-layer quotas:
/// only transfers a slot from donor d to receiver r when r's next uncached expert beats
/// d's weakest held slot by `ratio` (or d holds an empty slot). Caps transfers per step
/// at `max_moves` (0 => max(4, total / 16)). Returns the number of slots moved.
pub fn sharesHyst(gpa: std.mem.Allocator, s: *const Slots, least: usize, ratio: f32, max_moves_in: usize, out: []usize) !usize {
    const L = s.layers;
    const E = s.experts;
    const sc = try gpa.alloc(f32, L * E);
    defer gpa.free(sc);
    const held = try gpa.alloc(usize, L);
    defer gpa.free(held);
    var total: usize = 0;
    var used: usize = 0;
    for (0..L) |l| {
        const q = s.base[l + 1] - s.base[l];
        out[l] = q;
        total += q;
        used += @intFromBool(q > 0);
        held[l] = s.heldCount(l);
        const row = sc[l * E ..][0..E];
        for (row, 0..) |*v, e| v.* = s.score(l * E + e);
        std.mem.sort(f32, row, {}, std.sort.desc(f32));
    }
    if (used < 2) return 0;
    const fl = @min(least, E, total / used);
    const max_moves = if (max_moves_in > 0) max_moves_in else @max(4, total / 16);
    var moved: usize = 0;
    while (moved < max_moves) {
        var best_r: ?usize = null;
        var best_gain: f32 = 0;
        for (0..L) |l| {
            const cur = s.base[l + 1] - s.base[l];
            if (cur == 0 or out[l] < cur or out[l] >= E) continue;
            const g = sc[l * E + out[l]];
            if (g > best_gain or (g == best_gain and g > 0 and best_r != null and out[l] < out[best_r.?])) {
                best_gain = g;
                best_r = l;
            }
        }
        const r = best_r orelse break;
        var best_d: ?usize = null;
        var best_drop: f32 = std.math.inf(f32);
        for (0..L) |l| {
            const cur = s.base[l + 1] - s.base[l];
            if (l == r or out[l] > cur or out[l] <= fl) continue;
            const drop: f32 = if (held[l] < out[l]) 0 else sc[l * E + out[l] - 1];
            if (drop < best_drop or (drop == best_drop and best_d != null and out[l] > out[best_d.?])) {
                best_drop = drop;
                best_d = l;
            }
        }
        const d = best_d orelse break;
        if (best_drop > 0 and best_gain < ratio * best_drop) break;
        out[d] -= 1;
        out[r] += 1;
        moved += 1;
    }
    return moved;
}

pub fn shares(gpa: std.mem.Allocator, s: *const Slots, least: usize, out: []usize) !void {
    const L = s.layers;
    const E = s.experts;
    const sc = try gpa.alloc(f32, L * E);
    defer gpa.free(sc);
    const at = try gpa.alloc(usize, L);
    defer gpa.free(at);
    var total: usize = 0;
    var used: usize = 0;
    for (0..L) |l| {
        const q = s.base[l + 1] - s.base[l];
        total += q;
        const row = sc[l * E ..][0..E];
        for (row, 0..) |*v, e| v.* = s.score(l * E + e);
        std.mem.sort(f32, row, {}, std.sort.desc(f32));
        out[l] = 0;
        at[l] = if (q == 0) E else 0;
        used += @intFromBool(q > 0 and row[0] > 0);
    }
    const fl = if (used == 0) 0 else @min(least, E, total / used);
    var left = total;
    for (0..L) |l| if (at[l] < E and sc[l * E] > 0) {
        out[l] = fl;
        at[l] = fl;
        left -= fl;
    };
    while (left > 0) : (left -= 1) {
        var b: ?usize = null;
        for (0..L) |l| {
            if (at[l] >= E) continue;
            const v = sc[l * E + at[l]];
            const bb = b orelse {
                b = l;
                continue;
            };
            const w = sc[bb * E + at[bb]];
            if (v > w or (v == w and out[l] < out[bb])) b = l;
        }
        const l = b orelse break;
        out[l] += 1;
        at[l] += 1;
    }
}

test "the slots follow the counts; floors, empty layers and the total hold" {
    const t = std.testing;
    var s = try Slots.init(t.allocator, 8, &.{ 4, 4, 0, 4 }, .{ .half = 1e9 });
    defer s.deinit(t.allocator);
    // layer 0: one hot expert; layer 1: six warm ones; layer 3: unused
    for (0..6) |_| {
        s.beginToken();
        _ = s.lookup(0, 1);
        for (0..6) |e| _ = s.lookup(1, e);
        _ = s.lookup(2, 0);
        s.land();
    }
    var q: [4]usize = undefined;
    try shares(t.allocator, &s, 1, &q);
    // six to the warm layer, the unused slots spread evenly
    try t.expectEqualSlices(usize, &.{ 3, 6, 0, 3 }, q[0..]);
    var s2 = try Slots.init(t.allocator, 8, &.{ 2, 2, 0, 2 }, .{ .half = 1e9 });
    defer s2.deinit(t.allocator);
    s2.beginToken();
    for (0..6) |e| _ = s2.lookup(1, e);
    _ = s2.lookup(0, 1);
    try shares(t.allocator, &s2, 1, &q);
    try t.expectEqualSlices(usize, &.{ 1, 5, 0, 0 }, q[0..]);
}

test "hysteresis holds near-tied warm slots and shifts slots to clearly hotter layers" {
    const t = std.testing;
    var s = try Slots.init(t.allocator, 8, &.{ 3, 3 }, .{ .half = 1e9, .fills = 8 });
    defer s.deinit(t.allocator);
    // Warm both layers with similar scores: hysteresis must not churn
    for (0..4) |_| {
        s.beginToken();
        for (0..4) |e| {
            _ = s.lookup(0, e);
            _ = s.missed(0, e);
            _ = s.lookup(1, e);
            _ = s.missed(1, e);
        }
        s.endToken();
        s.land();
    }
    var q: [2]usize = undefined;
    const m0 = try sharesHyst(t.allocator, &s, 1, 1.25, 0, &q);
    try t.expectEqual(@as(usize, 0), m0);
    // Now make all 4 active experts in layer 1 clearly hotter than layer 0's weakest slot
    for (0..4) |_| {
        s.beginToken();
        for (0..4) |e| _ = s.lookup(1, e);
        s.land();
    }
    const m1 = try sharesHyst(t.allocator, &s, 1, 1.25, 0, &q);
    try t.expect(m1 >= 1 and q[1] > 3 and q[0] < 3 and q[0] + q[1] == 6);
}
