//! round()'s policy on the tiny model's experts file, mapped from disk (12-11 memory audit,
//! finding 1): no drop under budget, drops free, history kept, unrouted experts never copied.
const std = @import("std");
const testing = std.testing;
const mz = @import("model.zig");
const bpx = @import("bpx.zig");
const rot = @import("rot.zig");
const xtier = @import("xtier.zig");

const all = std.math.maxInt(u64);

/// An empty tier over the experts file (5 layers x 8 experts).
const Fix = struct {
    arena: std.heap.ArenaAllocator,
    ck: mz.Checkpoint,
    model: mz.Model,
    tmp: testing.TmpDir,
    t: *xtier.Tiers,

    fn init(f: *Fix) !void {
        const gpa = testing.allocator;
        const rt = @import("rot_test.zig");
        f.arena = .init(gpa);
        errdefer f.arena.deinit();
        const a = f.arena.allocator();
        f.ck = mz.Checkpoint.init(gpa);
        errdefer f.ck.deinit();
        try f.ck.addSafetensors(try rt.widen(a));
        f.model = try mz.Model.init(gpa, &f.ck, try rt.wideConfig(a));
        errdefer f.model.deinit();
        const l = bpx.Layout.forModel(&f.model);
        const bytes = try a.alignedAlloc(u8, .fromByteUnits(4096), l.fileBytes());
        var sink: bpx.MemSink = .{ .bytes = bytes };
        _ = try bpx.fillRot(gpa, null, &f.model, null, rot.default_seed, false, &sink, null);
        f.tmp = testing.tmpDir(.{});
        errdefer f.tmp.cleanup();
        try f.tmp.dir.writeFile(testing.io, .{ .sub_path = "x.q4x", .data = bytes });
        const mapped = try f.ck.mapFile(testing.io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/x.q4x", .{f.tmp.sub_path}));
        try bpx.attach(&f.model, mapped);
        const layers = try a.alloc(bpx.Layer, f.model.layers.len);
        for (layers, f.model.layers) |*d, ly| d.* = ly.moe.bp.?;
        f.t = try xtier.Tiers.create(gpa, layers, mapped, 0, false);
        f.t.hyst = xtier.hyst_default;
        f.t.max_hot = f.t.counts.len;
    }

    fn deinit(f: *Fix) void {
        f.t.setBudget(0); // the file mapping back before the checkpoint unmaps it
        f.t.destroy(testing.allocator);
        f.model.deinit();
        f.ck.deinit();
        f.tmp.cleanup();
        f.arena.deinit();
    }

    fn size(f: *Fix, set: []const usize) u64 {
        var b: u64 = 0;
        for (set) |i| b += f.t.expert_bytes[i];
        return b;
    }

    /// Four experts of one size (page interiors differ with alignment), lowest index first.
    fn four(f: *Fix) ![4]usize {
        const eb = f.t.expert_bytes;
        for (eb, 0..) |b, i| {
            var got: [4]usize = undefined;
            var k: usize = 0;
            for (eb[i..], i..) |c, j| if (c == b and k < 4) {
                got[k] = j;
                k += 1;
            };
            if (k == 4 and b > 0) return got;
        }
        return error.NoFourAlike;
    }

    fn route(f: *Fix, i: usize, uses: u32) void {
        f.t.counts[i].store(uses, .monotonic);
    }

    fn nhot(f: *Fix) usize {
        var k: usize = 0;
        for (f.t.hot) |h| k += @intFromBool(h);
        return k;
    }
};

test "xtier round: nothing is dropped while the tier is under budget" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const t = f.t;
    const last = t.counts.len - 1;
    t.budget.store(t.total / 2, .release);
    f.route(last, 5);
    t.round(all);
    try testing.expect(t.hot[last]);
    // it is not routed again; two others are, every round, and the budget has room
    for (0..4) |_| {
        f.route(1, 3);
        f.route(2, 3);
        t.round(all);
    }
    try testing.expect(t.hot[last] and t.hot[1] and t.hot[2]);
    try testing.expectEqual(@as(u64, 0), t.drops);
}

test "xtier round: an expert never routed is never copied, whatever the room" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const t = f.t;
    const last = t.counts.len - 1;
    t.budget.store(t.total / 2, .release);
    f.route(3, 2);
    f.route(last, 1);
    t.round(all);
    for (t.hot, 0..) |h, i| try testing.expectEqual(i == 3 or i == last, h);
    try testing.expectEqual(f.size(&.{ 3, last }), t.resident.load(.acquire));
}

test "xtier round: drops to make room do not use up the round's moves" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const t = f.t;
    const p = try f.four();
    t.budget.store(f.size(p[0..2]), .release); // full at two
    f.route(p[0], 5);
    f.route(p[1], 5);
    t.round(all);
    try testing.expect(t.hot[p[0]] and t.hot[p[1]]);
    // two far hotter experts arrive; the round may copy one expert's bytes
    f.route(p[3], 100);
    f.route(p[2], 90);
    t.round(f.size(p[3..]));
    try testing.expectEqual(@as(usize, 2), f.nhot()); // still full: one swapped, not two dropped
    try testing.expect(t.hot[p[3]] and !t.hot[p[2]]);
    try testing.expectEqual(f.size(p[0..2]), t.resident.load(.acquire));
}

test "xtier round: one use outlives later rounds (no integer halving to zero)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const t = f.t;
    const p = try f.four(); // p[1] is as big as p[3] and comes first in the file
    t.budget.store(0, .release); // no room yet
    f.route(p[3], 1);
    t.round(all);
    for (0..2) |_| {
        f.route(p[0], 100);
        t.round(all);
    }
    t.budget.store(f.size(&.{ p[0], p[3] }), .release);
    t.round(all);
    for (t.hot, 0..) |h, i| try testing.expectEqual(i == p[0] or i == p[3], h);
}

test "xtier round: a lowered budget drops the coldest until it fits" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const t = f.t;
    t.budget.store(f.size(&.{ 4, 5, 6 }), .release);
    f.route(4, 9);
    f.route(5, 3);
    f.route(6, 6);
    t.round(all);
    try testing.expectEqual(@as(usize, 3), f.nhot());
    t.budget.store(f.size(&.{4}), .release);
    t.round(all);
    for (t.hot, 0..) |h, i| try testing.expectEqual(i == 4, h);
    try testing.expectEqual(f.size(&.{4}), t.resident.load(.acquire));
}

test "xtier round: a seeded tier copies the last session's hot set first" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const t = f.t;
    const p = try f.four();
    const prior = try testing.allocator.alloc(f32, t.score.len);
    defer testing.allocator.free(prior);
    @memset(prior, 0);
    prior[p[3]] = 5;
    prior[p[1]] = 3;
    prior[p[0]] = 0.25;
    prior[p[2]] = std.math.nan(f32); // a bad value seeds nothing
    t.seed(prior);
    t.budget.store(f.size(&.{ p[3], p[1] }), .release);
    t.round(all); // before any token is routed
    for (t.hot, 0..) |h, i| try testing.expectEqual(i == p[3] or i == p[1], h);
}

test "xtier rebalance: far from full a round moves fill_bytes, and only for round_ms" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const t = f.t;
    const saved = .{ xtier.fill_bytes, xtier.round_ms };
    defer xtier.fill_bytes, xtier.round_ms = saved;
    for (0..8) |i| f.route(i, 1);
    t.budget.store(t.total / 2, .release);
    xtier.round_ms = 0; // out of time at once: nothing is copied
    t.rebalance(1);
    try testing.expectEqual(@as(u64, 0), t.moves);
    xtier.round_ms = 60_000;
    xtier.fill_bytes = f.size(&.{ 0, 1, 2 });
    t.rebalance(1); // one byte a round, but the tier is far from full: three experts
    try testing.expectEqual(@as(usize, 3), f.nhot());
}

test "xtier round: copies stop short of vm.max_map_count, said once" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const t = f.t;
    for (0..8) |i| f.route(i, 1);
    t.budget.store(t.total / 2, .release);
    // a limit that leaves room for two experts' mappings over what the process maps now
    t.map_max = xtier.mapCount().? + xtier.map_margin + 2 * xtier.maps_per_expert + 7;
    t.round(all);
    try testing.expectEqual(@as(usize, 2), f.nhot());
    try testing.expect(t.map_capped);
    // at the limit the tier grows no more but still swaps in a far hotter expert
    t.map_max = xtier.mapCount().? + xtier.map_margin;
    f.route(20, 100);
    t.round(all);
    try testing.expectEqual(@as(usize, 2), f.nhot());
    try testing.expect(t.hot[20] and t.drops == 1);
    // deep in the margin it does not even swap
    t.map_max = xtier.mapCount().? + xtier.map_margin / 2;
    f.route(30, 1000);
    t.round(all);
    try testing.expectEqual(@as(u64, 3), t.moves);
}

test "xtier round: a tier whose budget holds every expert does not drop them all" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const t = f.t;
    t.budget.store(t.total, .release);
    for (0..t.counts.len) |i| f.route(i, 1);
    t.round(all);
    try testing.expectEqual(t.counts.len, f.nhot());
    t.round(all); // every expert hot: the whole-copy reset is only for a smaller budget
    try testing.expectEqual(t.counts.len, f.nhot());
    try testing.expectEqual(@as(u64, 0), t.drops);
}
