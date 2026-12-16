//! Prefill checkpoints on the tiny model: an edit resumes from the nearest checkpoint with
//! the cold run's reply, another session's prompt finds them by content, evicted ones spill
//! to disk and come back with identical logits, and the budget holds.
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const pc = @import("prefix_cache.zig");
const Cache = pc.Cache;
const Store = @import("conv_store.zig").Store;

const T = struct {
    ckpt: model_zig.Checkpoint,
    model: model_zig.Model,
    tmp: testing.TmpDir,
    dir: []u8,

    fn init(t: *T) !void {
        t.ckpt = model_zig.Checkpoint.init(testing.allocator);
        try t.ckpt.addSafetensors(model_zig.testdata.model);
        t.model = try model_zig.Model.init(testing.allocator, &t.ckpt, model_zig.testdata.config);
        t.tmp = testing.tmpDir(.{});
        t.dir = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{t.tmp.sub_path});
    }
    fn deinit(t: *T) void {
        testing.allocator.free(t.dir);
        t.tmp.cleanup();
        t.model.deinit();
        t.ckpt.deinit();
    }
    fn store(t: *T) Store {
        return Store.init(testing.io, testing.allocator, t.dir, 7, 1 << 40);
    }
};

fn prompt(edit: ?usize) [100]u32 {
    var p: [100]u32 = undefined;
    for (&p, 0..) |*x, i| x.* = @intCast((i * 37 + 5) % 250);
    if (edit) |e| p[e] = 249;
    return p;
}

fn session(t: *T, c: *Cache) !model_zig.Session {
    var s = try model_zig.Session.init(testing.allocator, &t.model, null);
    s.prefixes = c;
    return s;
}

fn cache(every: usize) Cache {
    var c = Cache.init(testing.allocator, std.math.maxInt(usize));
    c.every = every;
    c.min_len = 8;
    return c;
}

test "checkpoints: an edit in the middle resumes from the nearest one with the cold run's reply" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const base = prompt(null);
    const edited = prompt(50);
    var c = cache(16);
    defer c.deinit();
    var a = try session(&t, &c);
    defer a.deinit();
    testing.allocator.free(try a.generate(testing.allocator, &base, 6, null, .{}));
    try testing.expect(c.entries.items.len >= 5); // 16, 32, 48, 64, 80, 96
    // another session: the edit is at 50, the nearest checkpoint at or before it is 48
    var b = try session(&t, &c);
    defer b.deinit();
    const got = try b.generate(testing.allocator, &edited, 6, null, .{});
    defer testing.allocator.free(got);
    try testing.expectEqual(@as(usize, 48), b.reused_tokens);
    try testing.expectEqual(pc.Source.shared, b.reuse_src.?);
    // the cold run, same checkpoint cadence
    var cold_c = cache(16);
    defer cold_c.deinit();
    var d = try session(&t, &cold_c);
    defer d.deinit();
    const want = try d.generate(testing.allocator, &edited, 6, null, .{});
    defer testing.allocator.free(want);
    try testing.expectEqual(@as(usize, 0), d.reused_tokens);
    try testing.expectEqualSlices(u32, want, got);
    // and with no cache at all
    var plain = try model_zig.Session.init(testing.allocator, &t.model, null);
    defer plain.deinit();
    const none = try plain.generate(testing.allocator, &edited, 6, null, .{});
    defer testing.allocator.free(none);
    try testing.expectEqualSlices(u32, want, none);
}

test "checkpoints: a prompt finds another session's prefix by content, longest first" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    var c = cache(32);
    defer c.deinit();
    const base = prompt(null);
    var a = try session(&t, &c);
    defer a.deinit();
    testing.allocator.free(try a.generate(testing.allocator, base[0..70], 3, null, .{}));
    var b = try session(&t, &c);
    defer b.deinit();
    testing.allocator.free(try b.generate(testing.allocator, &base, 3, null, .{}));
    try testing.expectEqual(@as(usize, 64), b.reused_tokens);
    try testing.expectEqual(@as(u64, 1), c.reuse_hits[@backingInt(pc.Source.shared)]);
    try testing.expectEqual(@as(u64, 64), c.reuse_tokens[@backingInt(pc.Source.shared)]);
    // a different first token matches nothing
    var other = base;
    other[0] +%= 1;
    try testing.expect(c.match(&other, &.{}) == null);
}

test "checkpoints: eviction takes unrestored periodic entries, then marked, then restored" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    var c = cache(0);
    defer c.deinit();
    const base = prompt(null);
    var st = try model_zig.State.init(testing.allocator, &t.model);
    defer st.deinit();
    _ = try t.model.prefill(&st, base[0..16], false, null);
    try c.putKind(&st, base[0..16], .periodic);
    _ = try t.model.prefill(&st, base[16..32], false, null);
    try c.putKind(&st, base[0..32], .marked);
    _ = try t.model.prefill(&st, base[32..48], false, null);
    try c.putKind(&st, base[0..48], .periodic);
    c.hit(c.match(base[0..40], &.{}).?); // the 32 was restored
    _ = try t.model.prefill(&st, base[48..64], false, null);
    // room for the entries but one: the newest stays, the periodic 16 and 48 go first
    c.budget = c.held;
    try c.putKind(&st, base[0..64], .marked);
    try testing.expect(c.held <= c.budget);
    try testing.expect(c.evictions >= 1);
    var has: [4]bool = @splat(false);
    for (c.entries.items) |e| has[e.len / 16 - 1] = true;
    try testing.expect(!has[0]); // 16: periodic, unrestored
    try testing.expect(has[1]); // 32: restored
    try testing.expect(has[3]); // 64: just made
}

test "checkpoints: an evicted entry spills to disk and reloads with identical logits" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    var store = t.store();
    var c = cache(0);
    defer c.deinit();
    c.spill = &store;
    const base = prompt(null);
    var st = try model_zig.State.init(testing.allocator, &t.model);
    defer st.deinit();
    _ = try t.model.prefill(&st, base[0..48], false, null);
    try c.put(&st, base[0..48]);
    try testing.expect(c.held > 0);
    c.shrinkTo(0);
    try testing.expectEqual(@as(usize, 0), c.held);
    try testing.expectEqual(@as(usize, 0), c.entries.items.len);
    try testing.expectEqual(@as(u64, 1), c.spilled);
    const want = try testing.allocator.dupe(f32, (try t.model.prefill(&st, base[48..], true, null)).?);
    defer testing.allocator.free(want);
    // from the file
    var b = try model_zig.State.init(testing.allocator, &t.model);
    defer b.deinit();
    const e = store.match(&base, b.kv_codec) orelse return error.NoMatch;
    try testing.expectEqual(@as(u64, 48), e.n);
    try testing.expectEqual(@as(?usize, 48), store.load(&b, &base, e));
    const got = (try t.model.prefill(&b, base[48..], true, null)).?;
    try testing.expectEqualSlices(f32, want, got);
    // a disk too slow to beat prefill is not written to
    c.cost.disk_bps = 1;
    var st2 = try model_zig.State.init(testing.allocator, &t.model);
    defer st2.deinit();
    _ = try t.model.prefill(&st2, base[0..20], false, null);
    c.budget = std.math.maxInt(usize);
    try c.put(&st2, base[0..20]);
    c.shrinkTo(0);
    try testing.expectEqual(@as(u64, 1), c.spilled);
}

fn countConvFiles(dir: []const u8) !usize {
    var d = try std.Io.Dir.cwd().openDir(testing.io, dir, .{ .iterate = true });
    defer d.close(testing.io);
    var n: usize = 0;
    var it = d.iterate();
    while (try it.next(testing.io)) |f| if (std.mem.endsWith(u8, f.name, ".conv")) {
        n += 1;
    };
    return n;
}

test "checkpoints: routine eviction spills prune shorter files of the same tokens (serve-soak)" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    var store = t.store();
    var c = cache(16);
    defer c.deinit();
    c.spill = &store;
    const base = prompt(null);
    var a = try session(&t, &c);
    defer a.deinit();
    testing.allocator.free(try a.generate(testing.allocator, &base, 4, null, .{}));
    const one = c.held / @max(1, c.entries.items.len);
    c.budget = @max(one * 4, 1 << 20); // over one entry, under the kept ones: puts past it evict (and spill)
    c.every = 0; // marked puts below, at growing lengths (a growing history's ends)
    var st = try model_zig.State.init(testing.allocator, &t.model);
    defer st.deinit();
    for (16..96) |n| {
        st.reset(&t.model);
        _ = try t.model.prefill(&st, base[0..n], false, null);
        c.putKind(&st, base[0..n], .marked) catch {}; // aTooLarge end is refused, never spilled
    }
    try testing.expect(c.evictions > 0);
    // growing histories spilled at every cadence step: without pruning, files
    // accumulate one per spill; with it, each spill prunes the shorter files
    // of the same tokens (the longest ends stay, bounded by the live entries).
    try testing.expect(c.spilled > 0);
    try testing.expect(try countConvFiles(t.dir) <= 6);
    const kept = try countConvFiles(t.dir);
    c.shrinkTo(0); // an explicit release still keeps the shorter checkpoints
    try testing.expect(try countConvFiles(t.dir) >= kept);
}

test "checkpoints: a session reloads a spilled checkpoint after an edit, same reply as cold" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    var store = t.store();
    var c = cache(16);
    defer c.deinit();
    c.spill = &store;
    const base = prompt(null);
    const edited = prompt(50);
    var a = try session(&t, &c);
    defer a.deinit();
    testing.allocator.free(try a.generate(testing.allocator, &base, 4, null, .{}));
    c.shrinkTo(0); // everything spills: a restart's worth
    try testing.expect(c.spilled >= 5);
    var b = try session(&t, &c);
    defer b.deinit();
    b.conv = &store;
    c.budget = std.math.maxInt(usize);
    const got = try b.generate(testing.allocator, &edited, 6, null, .{});
    defer testing.allocator.free(got);
    try testing.expectEqual(@as(usize, 48), b.reused_tokens);
    try testing.expectEqual(pc.Source.disk, b.reuse_src.?);
    var cold_c = cache(16);
    defer cold_c.deinit();
    var d = try session(&t, &cold_c);
    defer d.deinit();
    const want = try d.generate(testing.allocator, &edited, 6, null, .{});
    defer testing.allocator.free(want);
    try testing.expectEqualSlices(u32, want, got);
}

test "checkpoints: the budget holds through a long prompt; periodic entries are not made when four would not fit" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    var c = cache(16);
    defer c.deinit();
    var probe = try model_zig.State.init(testing.allocator, &t.model);
    defer probe.deinit();
    const pr = prompt(null);
    _ = try t.model.prefill(&probe, pr[0..16], false, null);
    try c.put(&probe, pr[0..16]);
    const one = c.held;
    c.shrinkTo(0);
    c.every = 16;
    c.budget = 3 * one; // three of them
    const base = prompt(null);
    var a = try session(&t, &c);
    defer a.deinit();
    testing.allocator.free(try a.generate(testing.allocator, &base, 3, null, .{}));
    try testing.expectEqual(@as(usize, 0), c.entries.items.len); // 4 x one > budget: none made
    c.budget = 40 * one;
    var b = try session(&t, &c);
    defer b.deinit();
    testing.allocator.free(try b.generate(testing.allocator, &base, 3, null, .{}));
    try testing.expect(c.held <= c.budget);
    try testing.expect(c.entries.items.len >= 5);
}

var fake_free: u64 = 0;
fn fakeFree(_: []const u8) u64 {
    return fake_free;
}

test "conv budget: a tenth of the free space, within 2 and 20 GiB, followed as the disk fills" {
    const cs = @import("conv_store.zig");
    const g: u64 = 1 << 30;
    try testing.expectEqual(2 * g, cs.autoBudget(0));
    try testing.expectEqual(2 * g, cs.autoBudget(10 * g)); // 1 GiB: raised to the floor
    try testing.expectEqual(5 * g, cs.autoBudget(50 * g));
    try testing.expectEqual(20 * g, cs.autoBudget(200 * g));
    try testing.expectEqual(20 * g, cs.autoBudget(10_000 * g)); // capped
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const saved = cs.freeBytes;
    defer cs.freeBytes = saved;
    cs.freeBytes = fakeFree;
    fake_free = 120 * g;
    var s = cs.Store.initAuto(testing.io, testing.allocator, t.dir, 7);
    try testing.expectEqual(12 * g, s.budget);
    // a save looks again: the disk filled
    var st = try model_zig.State.init(testing.allocator, &t.model);
    defer st.deinit();
    const base = prompt(null);
    _ = try t.model.prefill(&st, base[0..16], false, null);
    var sn = try @import("snapshot.zig").Snapshot.init(testing.allocator, &st);
    defer sn.deinit();
    try sn.save(&st);
    fake_free = 30 * g;
    try s.saveKeep(&sn, base[0..16]);
    try testing.expectEqual(3 * g, s.budget);
    // an explicit budget is never touched
    var e = cs.Store.init(testing.io, testing.allocator, t.dir, 7, 5 * g);
    try e.saveKeep(&sn, base[0..16]);
    try testing.expectEqual(5 * g, e.budget);
}
