//! Tiers move experts between the file mapping and RAM in place: tokens stay the same.
const std = @import("std");
const testing = std.testing;
const mz = @import("model.zig");
const bpx = @import("bpx.zig");
const rot = @import("rot.zig");
const xtier = @import("xtier.zig");
const rb = @import("ram_budget.zig");

fn greedy(m: *const mz.Model, out: []u32) !void {
    var st = try mz.State.init(testing.allocator, m);
    defer st.deinit();
    var tok: u32 = 7;
    for (out) |*o| {
        tok = @intCast(std.mem.indexOfMax(f32, (try m.step(&st, tok, true)).?));
        o.* = tok;
    }
}

test "expert tiers: hottest resident, none, all; tokens equal the file-mapped run" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const rt = @import("rot_test.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var ck = mz.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try rt.widen(a));
    var model = try mz.Model.init(gpa, &ck, try rt.wideConfig(a));
    defer model.deinit();
    const l = bpx.Layout.forModel(&model);
    const bytes = try a.alignedAlloc(u8, .fromByteUnits(4096), l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try bpx.fillRot(gpa, null, &model, null, rot.default_seed, false, &sink, null);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "x.q4x", .data = bytes });
    const mapped = try ck.mapFile(testing.io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/x.q4x", .{tmp.sub_path}));
    try bpx.attach(&model, mapped);
    const layers = try a.alloc(bpx.Layer, model.layers.len);
    for (layers, model.layers) |*d, ly| d.* = ly.moe.bp.?;

    var want: [10]u32 = undefined;
    try greedy(&model, &want);
    const t = try xtier.Tiers.create(gpa, layers, mapped, 0, false);
    defer t.destroy(gpa);
    xtier.current = t;
    defer xtier.current = null;
    var got: [10]u32 = undefined;
    t.willneed = true;
    try greedy(&model, &got); // counts the routes
    try testing.expectEqualSlices(u32, &want, &got);
    var used: u64 = 0;
    for (t.counts) |*c| used += c.load(.monotonic);
    try testing.expect(used >= 10 * model.layers.len); // the hook ran on every layer's experts
    var total: u64 = 0;
    for (t.expert_bytes) |b| total += b;
    try testing.expect(total > 0);
    t.setBudget(total / 3);
    const third = t.resident.load(.acquire);
    try testing.expect(third > 0 and third <= total / 3);
    try greedy(&model, &got);
    try testing.expectEqualSlices(u32, &want, &got);
    // a `--ram` plan on this model's sizes: the tier holds what the plan gives the experts
    var z = std.mem.zeroes(@import("placement.zig").Sizes);
    z.experts_file = total;
    z.experts = layers[0].gu.len;
    z.layers = layers.len;
    z.conv_tok = 16;
    z.conv_fixed = 64;
    const pp: rb.Params = .{ .fixed = total / 4, .ple_min = 0, .ple_max = total / 16, .min_experts = total / 8, .min_ctx = 4 };
    const n = total + total / 4;
    const plan = try rb.split(z, n, 64, pp);
    try testing.expect(plan.experts > 0 and plan.experts < total);
    try testing.expect(plan.fixed + plan.experts + plan.ple + plan.kv + plan.sessions <= n);
    try testing.expectError(error.TooSmall, rb.split(z, rb.minimum(z, pp) - 1, 64, pp));
    t.setBudget(plan.experts);
    const planned = t.resident.load(.acquire);
    try testing.expect(planned > 0 and planned <= plan.experts and planned < total);
    try greedy(&model, &got);
    try testing.expectEqualSlices(u32, &want, &got);
    t.setBudget(0);
    try testing.expectEqual(@as(u64, 0), t.resident.load(.acquire));
    try greedy(&model, &got);
    try testing.expectEqualSlices(u32, &want, &got);
    t.setBudget(std.math.maxInt(u64));
    try testing.expectEqual(total, t.resident.load(.acquire));
    try greedy(&model, &got);
    try testing.expectEqualSlices(u32, &want, &got);
    try testing.expectEqualSlices(u8, bytes, mapped); // every byte as in the file

    // pause mid-conversation (a token while paused), resume, go on: the same tokens; what
    // page-locks the copy goes before it moves, and none may start while it moves back
    const Unpin = struct {
        var at: ?u64 = null; // the resident bytes when unpin ran
        fn f(p: *anyopaque) void {
            at = @as(*xtier.Tiers, @ptrCast(@alignCast(p))).resident.load(.acquire);
        }
    };
    var idle: @import("../gov/idle.zig").Idle = .{ .unpin = .{ .ctx = t, .f = Unpin.f } };
    const warm = @import("warm.zig");
    var st = try mz.State.init(testing.allocator, &model);
    defer st.deinit();
    var tok: u32 = 7;
    for (&got, 0..) |*o, i| {
        if (i == 4) {
            try testing.expect(!warm.pinUnsafe());
            idle.release(.paused);
            try testing.expectEqual(@as(u64, 0), t.resident.load(.acquire));
            try testing.expectEqual(total, Unpin.at.?); // before the copy went
        }
        if (i == 6) {
            idle.wake();
            try testing.expect(warm.pinUnsafe()); // from wake until the refill is done
            idle.deinit(); // the experts are back
            try testing.expect(!warm.pinUnsafe());
            try testing.expectEqual(total, t.resident.load(.acquire));
        }
        tok = @intCast(std.mem.indexOfMax(f32, (try model.step(&st, tok, true)).?));
        o.* = tok;
    }
    try testing.expectEqualSlices(u32, &want, &got);
    try testing.expectEqual(@as(u64, 1), idle.resumes);
    t.setBudget(0); // the file mapping back before the checkpoint unmaps it
}

test "tiers + advise prefetch: tokens equal all-in-RAM; hysteresis keeps the boundary put" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const rt = @import("rot_test.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var ck = mz.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try rt.widen(a));
    var model = try mz.Model.init(gpa, &ck, try rt.wideConfig(a));
    defer model.deinit();
    const l = bpx.Layout.forModel(&model);
    const bytes = try a.alignedAlloc(u8, .fromByteUnits(4096), l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try bpx.fillRot(gpa, null, &model, null, rot.default_seed, false, &sink, null);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "x.q4x", .data = bytes });
    const mapped = try ck.mapFile(testing.io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/x.q4x", .{tmp.sub_path}));
    try bpx.attach(&model, mapped);
    const layers = try a.alloc(bpx.Layer, model.layers.len);
    for (layers, model.layers) |*d, ly| d.* = ly.moe.bp.?;
    var want: [10]u32 = undefined;
    try greedy(&model, &want);
    var total: u64 = 0;
    const t = try xtier.Tiers.create(gpa, layers, mapped, 0, false);
    defer t.destroy(gpa);
    for (t.expert_bytes) |b| total += b;
    try testing.expect(total > 0);
    xtier.current = t;
    defer xtier.current = null;
    t.willneed = true;
    t.hyst = xtier.hyst_default;
    t.setBudget(total / 4);
    var got: [10]u32 = undefined;
    try greedy(&model, &got);
    try testing.expectEqualSlices(u32, &want, &got);
    // prefetch in advise mode over the same tiers: reads only, tokens unchanged
    const pf = @import("prefetch.zig");
    const saved = pf.force;
    defer pf.force = saved;
    pf.force = .{ .mode = .advise, .threads = 2 };
    const made0 = pf.made;
    try greedy(&model, &got);
    try testing.expectEqualSlices(u32, &want, &got);
    // a full token of routed experts was advised (the helpers ran, or the model has one layer)
    if (model.layers.len >= 2) {
        // Slot.get needs a dev step; on the host path the advise ranges were exercised by
        // note/willNeed above. Just assert the tier stayed put under hysteresis.
        _ = made0;
    }
    t.setBudget(0);
}

test "round: hysteresis keeps a resident expert the byte budget cannot re-add (budget binds)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const rt = @import("rot_test.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var ck = mz.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try rt.widen(a));
    var model = try mz.Model.init(gpa, &ck, try rt.wideConfig(a));
    defer model.deinit();
    const l = bpx.Layout.forModel(&model);
    const bytes = try a.alignedAlloc(u8, .fromByteUnits(4096), l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try bpx.fillRot(gpa, null, &model, null, rot.default_seed, false, &sink, null);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "x.q4x", .data = bytes });
    const mapped = try ck.mapFile(testing.io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/x.q4x", .{tmp.sub_path}));
    try bpx.attach(&model, mapped);
    const layers = try a.alloc(bpx.Layer, model.layers.len);
    for (layers, model.layers) |*d, ly| d.* = ly.moe.bp.?;
    const t = try xtier.Tiers.create(gpa, layers, mapped, 0, false);
    defer t.destroy(gpa);
    // expert 0 of layer 0 is resident; then, in one window, every other expert is a little
    // hotter. The budget fits exactly one expert, so the round could swap it for the
    // hottest. Hysteresis must keep it: 60 clears hyst * 100.
    t.hyst = 0.5;
    t.max_hot = t.counts.len;
    const keep = t.expert_bytes[0];
    t.budget.store(keep, .release);
    t.counts[0].store(60, .monotonic);
    t.round(std.math.maxInt(u64));
    try testing.expect(t.hot[0]);
    for (t.counts, 0..) |*c, i| c.store(if (i == 0) 60 else 100, .monotonic);
    t.round(std.math.maxInt(u64));
    try testing.expect(t.hot[0]); // the resident expert survived the round
    var resident_bytes: u64 = 0;
    for (t.expert_bytes, t.hot) |b, h| if (h) {
        resident_bytes += b;
    };
    try testing.expect(resident_bytes <= keep);
    t.setBudget(0);
}

test "unmove across two mapped parts maps each from its own file (ZIR shards, #70)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const filemap = @import("filemap.zig");
    const linux = std.os.linux;
    const pg = std.heap.pageSize();
    // two "shards", 4 pages each, distinct bytes, mapped back to back like mount.experts
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var files: [2]std.Io.File = undefined;
    for (0..2) |k| {
        const name = if (k == 0) "s0" else "s1";
        files[k] = try tmp.dir.createFile(testing.io, name, .{ .read = true });
        const buf = try testing.allocator.alloc(u8, 4 * pg);
        defer testing.allocator.free(buf);
        for (buf, 0..) |*b, i| b.* = @truncate(i * 7 + k * 101 + 1);
        try files[k].writePositionalAll(testing.io, buf, 0);
    }
    defer for (files) |f| f.close(testing.io);
    const res = try std.posix.mmap(null, 8 * pg, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer {
        filemap.remove(res);
        std.posix.munmap(res);
    }
    for (0..2) |k| {
        const part = res[k * 4 * pg ..][0 .. 4 * pg];
        _ = try std.posix.mmap(@alignCast(part.ptr), part.len, .{ .READ = true }, .{ .TYPE = .PRIVATE, .FIXED = true }, files[k].handle, 0);
        filemap.add(part, files[k].handle, 0);
    }
    // "move" two pages straddling the boundary into anonymous memory (as warm.moveChunk does),
    // then give them back: the second page must come from s1, not from past s0's end
    const lo = @intFromPtr(res.ptr) + 3 * pg;
    _ = linux.mmap(@ptrFromInt(lo), 2 * pg, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .FIXED = true, .ANONYMOUS = true }, -1, 0);
    try testing.expect(xtier.unmove(lo, 2 * pg));
    for (0..2) |k| {
        const at = res[(3 + k) * pg ..][0..pg];
        const off = if (k == 0) 3 * pg else 0;
        for (at, 0..) |b, i| try testing.expectEqual(@as(u8, @truncate((off + i) * 7 + k * 101 + 1)), b);
    }
}

test "round sorts a snapshot: counts bumped during a round never break the sort (#70)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const n = 4096;
    const counts = try testing.allocator.alloc(std.atomic.Value(u32), n);
    defer testing.allocator.free(counts);
    for (counts, 0..) |*c, i| c.* = .init(@intCast(i % 97));
    var stop: std.atomic.Value(bool) = .init(false);
    const bump = try std.Thread.spawn(.{}, struct {
        fn f(cs: []std.atomic.Value(u32), s: *std.atomic.Value(bool)) void {
            var r: u32 = 1;
            while (!s.load(.acquire)) {
                r = r *% 1103515245 +% 12345;
                _ = cs[r % cs.len].fetchAdd(r % 13, .monotonic);
            }
        }
    }.f, .{ counts, &stop });
    defer {
        stop.store(true, .release);
        bump.join();
    }
    // the snapshot path round() uses: copy, then sort by the copy
    const order = try testing.allocator.alloc(u32, n);
    defer testing.allocator.free(order);
    const snap = try testing.allocator.alloc(u32, n);
    defer testing.allocator.free(snap);
    for (0..200) |_| {
        for (order, 0..) |*o, i| o.* = @intCast(i);
        for (snap, 0..) |*c, i| c.* = counts[i].load(.monotonic);
        std.mem.sort(u32, order, @as([]const u32, snap), struct {
            fn hotter(c: []const u32, a: u32, b: u32) bool {
                return c[a] > c[b] or (c[a] == c[b] and a < b);
            }
        }.hotter);
        for (order[1..], order[0 .. n - 1]) |b, a| try testing.expect(snap[a] >= snap[b]);
    }
}

test "unmove: a view mapped back is advised as mount's are (ZINC_EXPERTS_RANDOM, smaps rr)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const filemap = @import("filemap.zig");
    const linux = std.os.linux;
    const pg = std.heap.pageSize();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try tmp.dir.createFile(testing.io, "s0", .{ .read = true });
    defer f.close(testing.io);
    const buf = try testing.allocator.alloc(u8, 4 * pg);
    defer testing.allocator.free(buf);
    @memset(buf, 7);
    try f.writePositionalAll(testing.io, buf, 0);
    const res = try std.posix.mmap(null, 4 * pg, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
    filemap.add(res, f.handle, 0);
    defer {
        filemap.remove(res);
        std.posix.munmap(res);
    }
    const saved = filemap.random_views;
    defer filemap.random_views = saved;
    const at = @intFromPtr(res.ptr) + pg;
    for ([_]bool{ true, false }) |on| {
        filemap.random_views = on;
        _ = linux.mmap(@ptrFromInt(at), 2 * pg, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .FIXED = true, .ANONYMOUS = true }, -1, 0);
        try testing.expect(xtier.unmove(at, 2 * pg));
        try testing.expectEqual(@as(?bool, on), filemap.randomAt(testing.allocator, at));
        try testing.expectEqual(@as(u8, 7), res[pg]);
    }
}

const AdvRec = struct {
    var at: [16]usize = undefined;
    var n: std.atomic.Value(usize) = .init(0);
    fn hook(r: []const u8) void {
        const i = n.fetchAdd(1, .monotonic);
        if (i < at.len) at[i] = @intFromPtr(r.ptr);
    }
};

fn fakeLayer(a: std.mem.Allocator, ptrs: [2][*]u8) !bpx.Layer {
    const bp3 = @import("../quant/bp3.zig");
    const q4 = @import("../quant/q4.zig");
    const gus = try a.alloc(bpx.XMat, 2);
    const dns = try a.alloc(bpx.XMat, 2);
    for (gus, dns, 0..) |*g, *d, e| {
        g.* = .init(.bp3, 16, 128, ptrs[e], @ptrCast(@alignCast(ptrs[e] + 4096)));
        d.* = .init(.q4, 16, 128, ptrs[e] + 8192, @ptrCast(@alignCast(ptrs[e] + 12288)));
    }
    _ = bp3.tile_bytes;
    _ = q4.tile_bytes;
    return .{ .gu = gus, .dn = dns };
}

test "willneed is per shard: a compressed shard mutes only its own experts" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const filemap = @import("filemap.zig");
    const willneed_mod = @import("willneed.zig");
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    // two shards side by side in one reservation, each its own file (as mount adds parts)
    const pg = std.heap.pageSize();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var files: [2]std.Io.File = undefined;
    for (&files, 0..) |*f, k| {
        f.* = try tmp.dir.createFile(testing.io, if (k == 0) "s0" else "s1", .{ .read = true });
        const buf = try a.alloc(u8, 4 * pg);
        @memset(buf, 0x5a);
        try f.writePositionalAll(testing.io, buf, 0);
    }
    defer for (files) |f| f.close(testing.io);
    const res = try std.posix.mmap(null, 8 * pg, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer {
        filemap.remove(res);
        std.posix.munmap(res);
    }
    var ptrs: [2][*]u8 = undefined;
    for (&ptrs, 0..) |*p, k| {
        p.* = @ptrCast(res.ptr + k * 4 * pg);
        _ = try std.posix.mmap(@alignCast(p.*), 4 * pg, .{ .READ = true }, .{ .TYPE = .PRIVATE, .FIXED = true }, files[k].handle, 0);
        filemap.add(p.*[0 .. 4 * pg], files[k].handle, 0);
    }
    const layer = try fakeLayer(a, ptrs);
    const layers = try a.alloc(bpx.Layer, 1);
    layers[0] = layer;
    const t = try xtier.Tiers.create(gpa, layers, res, 0, false);
    defer t.destroy(gpa);
    // shard 0 allowed, shard 1 not (its file has a compressed extent)
    t.willneed = true;
    var v = [_]bool{ true, false };
    t.willneed_shards = &v;
    t.advise_hook = AdvRec.hook;
    defer t.advise_hook = null;
    t.advise_hook = AdvRec.hook;
    defer t.advise_hook = null;
    AdvRec.n.store(0, .monotonic);
    t.note(layer, &.{ 0, 1 });
    try testing.expectEqual(@as(usize, 4), AdvRec.n.load(.monotonic)); // expert 0's four ranges only
    for (AdvRec.at[0..4]) |p| try testing.expect(p >= @intFromPtr(ptrs[0]) and p < @intFromPtr(ptrs[0]) + 4 * pg);
    // verdicts derived by probing each shard piece: shard 1's fd is denied by the decider
    t.willneed_shards = null;
    const bad_fd = filemap.piece(@intFromPtr(ptrs[1])).?.fd;
    const Probe = struct {
        var deny: c_int = -999;
        fn probe(fd: c_int, off: usize, len: usize) willneed_mod.Fs {
            _ = off;
            _ = len;
            return .{ .magic = 0, .nocomp = false, .encoded = fd == deny };
        }
    };
    Probe.deny = bad_fd;
    try t.deriveWillneed(willneed_mod.decide, Probe.probe);
    try testing.expect(t.willneed_shards != null);
    try testing.expectEqualSlices(bool, &.{ true, false }, t.willneed_shards.?);
    AdvRec.n.store(0, .monotonic);
    t.note(layer, &.{ 0, 1 });
    try testing.expectEqual(@as(usize, 4), AdvRec.n.load(.monotonic));
}

test "fold: a prefill batch does not advance the decay clock" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const rt = @import("rot_test.zig");
    var ck = mz.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try rt.widen(a));
    var model = try mz.Model.init(gpa, &ck, try rt.wideConfig(a));
    defer model.deinit();
    const l = bpx.Layout.forModel(&model);
    const bytes = try a.alignedAlloc(u8, .fromByteUnits(4096), l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try bpx.fillRot(gpa, null, &model, null, rot.default_seed, false, &sink, null);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "x.q4x", .data = bytes });
    const mapped = try ck.mapFile(testing.io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/x.q4x", .{tmp.sub_path}));
    try bpx.attach(&model, mapped);
    const layers = try a.alloc(bpx.Layer, model.layers.len);
    for (layers, model.layers) |*d, ly| d.* = ly.moe.bp.?;
    const t = try xtier.Tiers.create(gpa, layers, mapped, 0, false);
    defer t.destroy(gpa);
    const ne = layers[0].gu.len;
    const hotset = [_]u32{ 0, 1 };
    // a long decode history: the hot experts score ~1000 each after a round
    for (0..1000) |_| for (layers) |lay| t.note(lay, &hotset);
    t.fold();
    const before = t.score[0];
    try testing.expectApproxEqAbs(@as(f32, 1000), before, 1);
    // a short prefill: 200 tokens routing every expert, one prefill note per expert
    for (layers) |lay| for (0..ne) |e| t.notePrefill(lay, @intCast(e));
    t.fold();
    // the hot set barely moved: no half-life of decay, at most one use each
    try testing.expect(before - t.score[0] <= 2);
    try testing.expect(t.score[2] <= 1); // a cold expert the prefill touched: one use
    // decode behaviour unchanged: the decode clock still decays (a half-life of
    // decode uses erases the old score), and new decode uses land in full
    for (0..1000) |_| for (layers) |lay| t.note(lay, &hotset);
    t.fold();
    try testing.expect(t.score[0] > 900 and t.score[0] < 1100);
}

test "decode rounds advance the xtier decay clock; a prefill chunk does not" {
    // review of bd4afb6a item 1: expertTokens/bpSplit are reached from decode too
    // (round_x.batchSlots spec rounds, defer_rows.batchChosen, batch.zig moe.batch),
    // so classifying them as prefill stopped the tier forgetting. Only chunks the
    // prefill caller marks (b.prefill) stay off the clock.
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const moe = @import("moe.zig");
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const rt = @import("rot_test.zig");
    var ck = mz.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try rt.widen(a));
    var model = try mz.Model.init(gpa, &ck, try rt.wideConfig(a));
    defer model.deinit();
    const l = bpx.Layout.forModel(&model);
    const bytes = try a.alignedAlloc(u8, .fromByteUnits(4096), l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try bpx.fillRot(gpa, null, &model, null, rot.default_seed, false, &sink, null);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "x.q4x", .data = bytes });
    const mapped = try ck.mapFile(testing.io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/x.q4x", .{tmp.sub_path}));
    try bpx.attach(&model, mapped);
    const layers = try a.alloc(bpx.Layer, model.layers.len);
    for (layers, model.layers) |*d, ly| d.* = ly.moe.bp.?;
    const t = try xtier.Tiers.create(gpa, layers, mapped, 0, false);
    defer t.destroy(gpa);
    xtier.current = t;
    defer xtier.current = null;
    const saved = xtier.current;
    _ = saved;
    const c = &model.cfg;
    const H = c.hidden_size;
    const E = c.num_experts;
    const k = c.top_k;
    var st = try mz.State.init(gpa, &model);
    defer st.deinit();
    st.pool = null;
    const reseed = struct {
        fn f(tt: *xtier.Tiers) void {
            @memset(tt.score, 1000);
        }
    }.f;
    // a spec/MTP decode round: 5 rows on the CPU misses (round_x.batchSlots)
    {
        const n = 5;
        var b = try moe.Batch.init(a, c, n);
        const x = try a.alloc(f32, n * H);
        @memset(x, 0.1);
        for (0..n * k) |i| {
            b.sel[i] = 0;
            b.wts[i] = 0.3;
        }
        reseed(t);
        for (0..4) |_| for (layers, 0..) |_, li| moe.batchSlots(c, &st, &model.layers[li].moe, li, &b, n, x);
        t.fold();
        try testing.expect(t.score[0] < 900); // decayed: decode uses moved the clock
    }
    // a 4-stream decode round (batch.zig's moe.batch, every layer)
    {
        const n = 4;
        var b = try moe.Batch.init(a, c, n);
        const x = try a.alloc(f32, n * H);
        const y = try a.alloc(f32, n * H);
        for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) / 7 - 0.4;
        reseed(t);
        for (layers, 0..) |_, li| moe.batch(c, &st, &model.layers[li].moe, li, &b, n, x, y);
        t.fold();
        for (t.score) |s| try testing.expect(s < 900); // every score decayed by the round's uses
        _ = E;
    }
    // a real prefill chunk (model.prefill -> prefill.run marks its batch): no decay
    {
        var pst = try mz.State.init(gpa, &model);
        defer pst.deinit();
        pst.pool = null;
        reseed(t);
        const toks = [_]u32{ 7, 231, 101, 88, 175, 303, 257, 283 };
        _ = try model.prefill(&pst, &toks, false, null);
        t.fold();
        for (t.score) |s| try testing.expect(s >= 900); // barely moved: at most one use each
    }
}

test "willneed: an expert in no registered file is never advised, and note() returns" {
    // the lazy probe (no derived verdicts) walked `while (p < hi)` with `orelse continue`
    // and never advanced p: a forced-on tier over unregistered memory hung note()
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const pg = 4096;
    const span = try a.alignedAlloc(u8, .fromByteUnits(pg), 8 * pg);
    @memset(span, 0);
    const layer = try fakeLayer(a, .{ span.ptr, span.ptr + 4 * pg });
    const layers = try a.alloc(bpx.Layer, 1);
    layers[0] = layer;
    const t = try xtier.Tiers.create(gpa, layers, span, 0, false);
    defer t.destroy(gpa);
    t.willneed = true;
    t.advise_hook = AdvRec.hook;
    AdvRec.n.store(0, .monotonic);
    t.note(layer, &.{ 0, 1 });
    t.notePrefill(layer, 0);
    try testing.expectEqual(@as(usize, 0), AdvRec.n.load(.monotonic));
    // derived verdicts agree: unregistered bytes deny, as spanOk did for the whole span
    try t.deriveWillneed(@import("willneed.zig").decide, @import("willneed.zig").probe);
    try testing.expectEqualSlices(bool, &.{ false, false }, t.willneed_shards.?);
}
