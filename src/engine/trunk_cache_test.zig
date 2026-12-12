const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const tc = @import("trunk_cache.zig");
const model_zig = @import("model.zig");
const tiny = @import("testdata.zig");
const Mat = @import("mat.zig").Mat;
const Gpu = @import("gpu.zig").Gpu;

const Case = struct { ms: []const Mat, kind: tc.Kind, gl: u8 };

/// Every way upload stores the tiny model's trunk: int8 per 64 and per 32, float, groups.
fn cases(a: std.mem.Allocator, m: *const model_zig.Model) ![]Case {
    var list: std.ArrayList(Mat) = .empty;
    try model_zig.offload.collect(a, &list, m, false);
    var out: std.ArrayList(Case) = .empty;
    for (list.items) |*x| {
        const one: []const Mat = x[0..1];
        try out.append(a, .{ .ms = one, .kind = .raw, .gl = 0 });
        if (!Gpu.q8Ok(x.*)) continue;
        try out.append(a, .{ .ms = one, .kind = .q8, .gl = 6 });
        try out.append(a, .{ .ms = one, .kind = .q8, .gl = 5 });
        try out.append(a, .{ .ms = one, .kind = .q6, .gl = 6 });
    }
    const l = &m.layers[0];
    for ([_][]const Mat{ &.{ l.moe.sh_gate, l.moe.sh_up }, &.{ l.attn_hc.down, l.attn_hc.inject.? } }) |g| {
        try out.append(a, .{ .ms = try a.dupe(Mat, g), .kind = .raw, .gl = 0 });
        if (Gpu.q8Ok(g[0]) and g[0].cols == g[1].cols) try out.append(a, .{ .ms = try a.dupe(Mat, g), .kind = .q8, .gl = 6 });
        if (Gpu.q8Ok(g[0]) and g[0].cols == g[1].cols) try out.append(a, .{ .ms = try a.dupe(Mat, g), .kind = .q6, .gl = 6 });
    }
    return out.toOwnedSlice(a);
}

fn bytes(a: std.mem.Allocator, c: ?*tc.Cache, k: Case) ![]u8 {
    var hold: ?[]u8 = null;
    defer if (hold) |h| a.free(h);
    const b = switch (k.kind) {
        .q8 => try tc.q8Rows(a, c, k.ms, k.gl, Gpu.q8gRowBytes(k.ms[0].cols, k.gl), &hold),
        .q6 => try tc.q6Rows(a, c, k.ms, @import("gpu.zig").q6gRowBytes(k.ms[0].cols, 64), &hold),
        .raw => try tc.rawBytes(a, c, k.ms, &hold),
        .q4, .bp4, .q4g => unreachable,
    };
    return a.dupe(u8, b);
}

/// Each case through a cache in `dir`: the bytes must equal fresh ones.
fn run(dir: []const u8, id: u64, ks: []const Case) !tc.Stats {
    const a = testing.allocator;
    const c = try tc.Cache.open(a, testing.io, dir, id, &.{tiny.model});
    defer c.deinit();
    for (ks) |k| {
        const fresh = try bytes(a, null, k);
        defer a.free(fresh);
        const got = try bytes(a, c, k);
        defer a.free(got);
        try testing.expectEqualSlices(u8, fresh, got);
    }
    c.finish();
    return c.stats;
}

test "trunk cache: cached bytes equal converted ones, and a mismatch rebuilds" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ckpt = model_zig.Checkpoint.init(testing.allocator);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var m = try model_zig.Model.init(testing.allocator, &ckpt, tiny.config);
    defer m.deinit();
    const ks = try cases(a, &m);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/gpu", .{tmp.sub_path});

    // a file left by a start that died while writing goes; a live writer's stays
    try std.Io.Dir.cwd().createDirPath(testing.io, dir);
    const dead = try std.fmt.allocPrint(a, "{s}/0000000000000001.bin.999999999.tmp", .{dir});
    // pid 1 (init) runs on POSIX; Windows has none, so the live writer is this process there
    const live_pid: i64 = if (@import("builtin").os.tag == .windows) libc.getpid() else 1;
    const live = try std.fmt.allocPrint(a, "{s}/0000000000000002.bin.{d}.tmp", .{ dir, live_pid });
    for ([_][]const u8{ dead, live }) |p| try std.Io.Dir.cwd().writeFile(testing.io, .{ .sub_path = p, .data = "x" });

    const cold = try run(dir, 1, ks);
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(testing.io, dead, .{}));
    try std.Io.Dir.cwd().access(testing.io, live, .{}); // its writer runs
    try testing.expect(cold.misses > 0 and cold.hits == 0 and cold.written > 0);
    const warm = try run(dir, 1, ks);
    try testing.expectEqual(@as(u64, 0), warm.misses);
    try testing.expect(warm.hits >= cold.misses);
    // a new layout (int8 per 16) misses alone; the next run has all of it
    const more = try a.dupe(Case, ks);
    const q = for (ks) |k| {
        if (k.kind == .q8) break k;
    } else unreachable;
    more[0] = .{ .ms = q.ms, .kind = .q8, .gl = 4 };
    const mixed = try run(dir, 1, more);
    try testing.expectEqual(@as(u64, 1), mixed.misses);
    try testing.expectEqual(@as(u64, 0), (try run(dir, 1, more)).misses);
    // another model: its own file
    try testing.expectEqual(@as(u64, 0), (try run(dir, 2, ks)).hits);
    // a damaged file (truncated, or another version) is ignored and rewritten
    const path = try std.fmt.allocPrint(a, "{s}/{x:0>16}.bin", .{ dir, @as(u64, 1) });
    const f = try std.Io.Dir.cwd().openFile(testing.io, path, .{ .mode = .read_write });
    const size = (try f.stat(testing.io)).size;
    try f.setLength(testing.io, size - 1);
    f.close(testing.io);
    try testing.expectEqual(@as(u64, 0), (try run(dir, 1, more)).hits);
    try testing.expectEqual(@as(u64, 0), (try run(dir, 1, more)).misses);
    const g = try std.Io.Dir.cwd().openFile(testing.io, path, .{ .mode = .read_write });
    try g.writePositionalAll(testing.io, std.mem.asBytes(&(tc.version + 1)), 4);
    g.close(testing.io);
    try testing.expectEqual(@as(u64, 0), (try run(dir, 1, more)).hits);
}

test "trunk cache: q6 and int8 entries of one matrix are kept apart" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ckpt = model_zig.Checkpoint.init(testing.allocator);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var m = try model_zig.Model.init(testing.allocator, &ckpt, tiny.config);
    defer m.deinit();
    var list: std.ArrayList(Mat) = .empty;
    try model_zig.offload.collect(a, &list, &m, false);
    var both: std.ArrayList(Case) = .empty;
    for (list.items) |*x| if (Gpu.q8Ok(x.*)) {
        const one: []const Mat = x[0..1];
        try both.append(a, .{ .ms = one, .kind = .q6, .gl = 6 });
        try both.append(a, .{ .ms = one, .kind = .q8, .gl = 6 });
    };
    try testing.expect(both.items.len >= 2);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/gpu", .{tmp.sub_path});
    const c = try tc.Cache.open(a, testing.io, dir, 1, &.{tiny.model});
    const one = both.items[0].ms[0];
    try testing.expect(c.key(one, .q6, 6).? != c.key(one, .q8, 6).?);
    c.deinit();
    // each stored under its own key: a warm run reads every one back as it was written
    const cold = try run(dir, 1, both.items);
    try testing.expect(cold.misses > 0 and cold.hits == 0);
    const warm = try run(dir, 1, both.items);
    try testing.expectEqual(@as(u64, 0), warm.misses);
    try testing.expect(warm.hits >= cold.misses);
}

test "trunk cache: matrices outside the checkpoint's files are converted, not cached" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/gpu", .{tmp.sub_path});
    defer a.free(dir);
    const w = try a.alloc(u16, 4 * 64);
    defer a.free(w);
    for (w, 0..) |*x, i| x.* = @truncate(0x3f80 + i);
    const m: Mat = .{ .enc = .bf16, .rows = 4, .cols = 64, .data = std.mem.sliceAsBytes(w) };
    const c = try tc.Cache.open(a, testing.io, dir, 1, &.{tiny.model});
    defer c.deinit();
    const got = try bytes(a, c, .{ .ms = &.{m}, .kind = .q8, .gl = 6 });
    defer a.free(got);
    const fresh = try bytes(a, null, .{ .ms = &.{m}, .kind = .q8, .gl = 6 });
    defer a.free(fresh);
    try testing.expectEqualSlices(u8, fresh, got);
    try testing.expectEqual(@as(u64, 0), c.stats.misses + c.stats.hits);
}

// ZINC_BENCH_STARTUP=1: convert vs cached-read speed on a 256 MiB bf16 matrix.
test "trunk cache: conversion and cached-read speed (ZINC_BENCH_STARTUP=1)" {
    if (libc.getenv("ZINC_BENCH_STARTUP") == null) return error.SkipZigTest;
    const a = testing.allocator;
    const rows = 32768;
    const cols = 4096;
    const w = try a.alloc(u16, rows * cols);
    defer a.free(w);
    for (w, 0..) |*x, i| x.* = @truncate(0x3c00 + (i *% 2654435761) % 0x0800);
    const base = std.mem.sliceAsBytes(w);
    const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = base };
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/gpu", .{tmp.sub_path});
    defer a.free(dir);
    const rb = Gpu.q8gRowBytes(cols, 6);
    { // as upload converted before: one thread, row by row
        const out = try a.alloc(u8, rows * rb);
        defer a.free(out);
        const row = try a.alloc(f32, cols);
        defer a.free(row);
        const t0 = model_zig.startup.now();
        for (0..rows) |r| {
            m.row(r, row);
            @import("gpu.zig").quantRowQ8G(row, out[r * rb ..][0..rb], 64);
        }
        std.debug.print("one thread: {d:.3} s\n", .{@as(f64, @floatFromInt(model_zig.startup.now() - t0)) / 1e9});
    }
    for (0..2) |pass| {
        const c = try tc.Cache.open(a, testing.io, dir, 1, &.{base});
        defer c.deinit();
        const t0 = model_zig.startup.now();
        var hold: ?[]u8 = null;
        const b = try tc.q8Rows(a, c, &.{m}, 6, rb, &hold);
        var sum: u64 = 0;
        var i: usize = 0;
        while (i < b.len) : (i += 4096) sum +%= b[i];
        const t1 = model_zig.startup.now();
        if (hold) |h| a.free(h);
        c.finish();
        std.debug.print("{s}: {d:.3} s for {d} MiB bf16 ({d})\n", .{ if (pass == 0) "convert+write" else "cached read", @as(f64, @floatFromInt(t1 - t0)) / 1e9, base.len >> 20, sum & 1 });
    }
}

test "trunk cache: a package's q8r64 trunk is used directly, a raw checkpoint's is cached" {
    const a = testing.allocator;
    const rows = 32;
    const cols = 128;
    const rb = @import("mat.zig").q8RowBytes(cols);
    const data = try a.alloc(u8, rows * rb);
    defer a.free(data);
    for (data, 0..) |*v, i| v.* = @truncate(i * 37 + 11);
    const m: Mat = .{ .enc = .q8r64, .rows = rows, .cols = cols, .data = data };
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/gpu", .{tmp.sub_path});
    defer a.free(dir);
    tc.source_is_package = true;
    defer tc.source_is_package = false;
    const pkg = try tc.Cache.open(a, testing.io, dir, 7, &.{data});
    defer pkg.deinit();
    var hold: ?[]u8 = null;
    const got = try tc.q8Rows(a, pkg, &.{m}, 6, rb, &hold);
    try testing.expectEqualSlices(u8, data, got);
    try testing.expectEqual(@as(u64, 0), pkg.stats.written);
    pkg.finish();
    const pkg_file = try std.fmt.allocPrint(a, "{s}/{x:0>16}.bin", .{ dir, @as(u64, 7) });
    defer a.free(pkg_file);
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(testing.io, pkg_file, .{}));
    tc.source_is_package = false;
    const raw = try tc.Cache.open(a, testing.io, dir, 8, &.{data});
    defer raw.deinit();
    if (hold) |h| a.free(h);
    hold = null;
    const got2 = try tc.q8Rows(a, raw, &.{m}, 6, rb, &hold);
    try testing.expectEqualSlices(u8, data, got2);
    try testing.expect(raw.stats.written > 0);
    raw.finish();
    const raw_file = try std.fmt.allocPrint(a, "{s}/{x:0>16}.bin", .{ dir, @as(u64, 8) });
    defer a.free(raw_file);
    try std.Io.Dir.cwd().access(testing.io, raw_file, .{});
    tc.source_is_package = true;
    const rawm: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = data };
    const pkg2 = try tc.Cache.open(a, testing.io, dir, 9, &.{data});
    defer pkg2.deinit();
    if (hold) |h| a.free(h);
    hold = null;
    const got3 = try tc.rawBytes(a, pkg2, &.{rawm}, &hold);
    try testing.expectEqualSlices(u8, data, got3);
    try testing.expectEqual(@as(u64, 0), pkg2.stats.written);
    pkg2.finish();
    const pkg2_file = try std.fmt.allocPrint(a, "{s}/{x:0>16}.bin", .{ dir, @as(u64, 9) });
    defer a.free(pkg2_file);
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(testing.io, pkg2_file, .{}));
}

test "trunk cache: an MTP head's cached 4-bit experts equal freshly made ones" {
    const gpa = testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var base_ckpt = model_zig.Checkpoint.init(gpa);
    defer base_ckpt.deinit();
    try base_ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &base_ckpt, tiny.config);
    defer model.deinit();
    const file = try @import("mtp.zig").tinyMtpFile(arena.allocator(), model.cfg);
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(file);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}/gpu", .{tmp.sub_path});
    var heads: [3]model_zig.Mtp = undefined;
    for (&heads) |*h| h.* = try model_zig.Mtp.init(gpa, &model, &ckpt);
    defer for (&heads) |*h| h.deinit();
    try heads[0].quantizeExperts();
    for (heads[1..], 0..) |*h, pass| {
        const c = try tc.Cache.open(gpa, testing.io, dir, 9, &.{file});
        defer c.deinit();
        try h.quantizeExpertsCached(c);
        c.finish();
        try testing.expectEqual(@as(u64, if (pass == 0) 0 else 2), c.stats.hits);
        const want = heads[0].decoder.layers[0].moe;
        const got = h.decoder.layers[0].moe;
        try testing.expectEqualSlices(u8, want.q_gate_up.?.data, got.q_gate_up.?.data);
        try testing.expectEqualSlices(u8, want.q_down.?.data, got.q_down.?.data);
    }
}
