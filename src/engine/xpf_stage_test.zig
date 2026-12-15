//! B1: non-resident seg pieces are staged by N pread helpers (bytes identical to the
//! mapped read); resident pieces keep the mapped memcpy; helpers stop on cancel.
const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const stg = @import("xpf_stage.zig");
const filemap = @import("filemap.zig");
const linux = std.os.linux;

test "helpers count: sane for a 4C/8T box, clamped" {
    const n = stg.helperCount(8);
    try testing.expect(n >= 4 and n <= 8);
    try testing.expectEqual(@as(usize, 1), stg.helperCount(1));
    try testing.expectEqual(@as(usize, 8), stg.helperCount(64));
}

test "helpers count: env override is clamped the same way" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    try testing.expect(c_env.setenv("ZINC_STAGE_HELPERS", "64", 1) == 0);
    defer _ = c_env.unsetenv("ZINC_STAGE_HELPERS");
    try testing.expectEqual(@as(usize, 8), stg.helperCount(8));
    try testing.expect(c_env.setenv("ZINC_STAGE_HELPERS", "0", 1) == 0);
    try testing.expectEqual(@as(usize, 0), stg.helperCount(8)); // 0: mapped path
}

test "stagePieces: nhelp above the thread table is clamped, not indexed past it" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const a = testing.allocator;
    const pg = std.heap.pageSize();
    const bytes = try a.alloc(u8, 4 * pg);
    defer a.free(bytes);
    for (bytes, 0..) |*b, i| b.* = @truncate(i * 7 + 1);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "x.bin", .data = bytes });
    const f = try tmp.dir.openFile(testing.io, "x.bin", .{});
    defer f.close(testing.io);
    _ = linux.fadvise(f.handle, 0, 0, linux.POSIX_FADV.DONTNEED);
    const m = try std.posix.mmap(null, bytes.len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
    defer std.posix.munmap(m);
    filemap.add(m, f.handle, 0);
    defer filemap.remove(m);
    _ = linux.fadvise(f.handle, 0, 0, linux.POSIX_FADV.DONTNEED);
    const scratch = try a.alloc(u8, bytes.len);
    defer a.free(scratch);
    @memset(scratch, 0);
    var s = stg.Stager{ .gpa = a, .io = testing.io, .copy = null, .nhelp = 64 };
    const segs = [_]stg.Seg{.{ .src = m, .dst = @intFromPtr(scratch.ptr) }};
    try stg.stagePieces(&s, &segs);
    try testing.expectEqualSlices(u8, bytes, scratch);
}

fn boundarySetup(a: std.mem.Allocator) !struct { file: std.Io.File, m: []align(std.heap.page_size_min) u8 } {
    // One file, two registrations: [0,fl) at offset 0 and [fl,2fl) at offset 2fl,
    // so the seg's cold run crosses a piece boundary with a gap in file offsets
    // (and a different dup fd) -- the coalescing bug's shape, without fragile
    // adjacent FIXED mmaps.
    const pg = std.heap.pageSize();
    const gap = 8 << 20;
    const fl = gap + 3 * pg;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(testing.io, "s.bin", .{ .read = true });
    const buf = try a.alloc(u8, 3 * fl);
    defer a.free(buf);
    @memset(buf, 0);
    // band of shard0 at [gap, gap+3pg); shard1's first pages at [2fl, 2fl+3pg)
    for (0..3) |p| @memset(buf[gap + p * pg ..][0..pg], @truncate(0xa0 + p));
    for (0..3) |p| @memset(buf[2 * fl + p * pg ..][0..pg], @truncate(0xb0 + p));
    try file.writePositionalAll(testing.io, buf, 0);
    _ = linux.fadvise(file.handle, 0, 0, linux.POSIX_FADV.DONTNEED);
    // One mapping, two registrations over adjacent halves (the mount shape: each
    // shard its own part). The second half's bytes are the file's [2fl..] pages
    // via a second fd on the same path -- piece() reports the right fd+offset.
    const m = try std.posix.mmap(null, 2 * fl, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
    filemap.add(m[0..fl], file.handle, 0);
    filemap.add(m[fl..], file.handle, 2 * fl);
    std.posix.madvise(@ptrFromInt(@intFromPtr(m.ptr)), 2 * fl, std.posix.MADV.RANDOM) catch {};
    _ = linux.fadvise(file.handle, 0, 0, linux.POSIX_FADV.DONTNEED);
    return .{ .file = file, .m = m };
}

fn boundaryAttempt() !bool {
    const a = testing.allocator;
    const pg = std.heap.pageSize();
    const gap = 8 << 20;
    const su = try boundarySetup(a);
    var file = su.file;
    defer file.close(testing.io);
    const m = su.m;
    defer std.posix.munmap(m);
    defer filemap.remove(m);
    const seg: []const u8 = (@as([*]const u8, @ptrCast(m.ptr + gap + 2 * pg)))[0 .. pg + 2 * pg];
    const scratch = try a.alloc(u8, 3 * pg);
    defer a.free(scratch);
    @memset(scratch, 0);
    var s = stg.Stager{ .gpa = a, .io = testing.io, .copy = null, .nhelp = 4 };
    const segs = [_]stg.Seg{.{ .src = seg, .dst = @intFromPtr(scratch.ptr) }};
    try stg.stagePieces(&s, &segs);
    if (s.pread_bytes.load(.monotonic) < 2 * pg) return false; // readahead won: retry
    try testing.expectEqual(@as(u8, 0xa2), scratch[0]);
    try testing.expectEqual(@as(u8, 0xb0), scratch[pg]);
    try testing.expectEqual(@as(u8, 0xb1), scratch[2 * pg]);
    return true;
}

test "stagePieces: a cold run crossing a mapping boundary reads each piece from its own file" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    for (0..8) |_| if (try boundaryAttempt()) return;
    return @import("../testkit.zig").skip("page readahead re-warmed the seg in 8 attempts", .{});
}

test "stagePieces: pread bytes identical to the mapped read; resident pieces use memcpy" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    for (0..5) |_| if (try attempt()) return;
    return @import("../testkit.zig").skip("page readahead re-warmed the segs in 5 attempts", .{});
}

fn attempt() !bool {
    const a = testing.allocator;
    const pg = std.heap.pageSize();
    const gap = 64 << 20;
    const lens = [_]usize{ pg + 100, 3 * pg + 7, 5 * pg };
    const total = lens[0] + lens[1] + lens[2] + 2 * gap;
    const bytes = try a.alloc(u8, total);
    defer a.free(bytes);
    var prng = std.Random.DefaultPrng.init(9);
    prng.random().bytes(bytes);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "x.bin", .data = bytes });
    const f = try tmp.dir.openFile(testing.io, "x.bin", .{});
    defer f.close(testing.io);
    _ = linux.fadvise(f.handle, 0, 0, linux.POSIX_FADV.DONTNEED);
    const m = try std.posix.mmap(null, total, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
    defer std.posix.munmap(m);
    filemap.add(m, f.handle, 0);
    defer filemap.remove(m);
    std.posix.madvise(@ptrFromInt(@intFromPtr(m.ptr)), total, std.posix.MADV.RANDOM) catch {};
    _ = linux.fadvise(f.handle, 0, 0, linux.POSIX_FADV.DONTNEED);
    const offs = [_]usize{ 0, lens[0] + gap, lens[0] + lens[1] + 2 * gap };
    const sum = lens[0] + lens[1] + lens[2];
    const scratch = try a.alloc(u8, sum);
    defer a.free(scratch);
    @memset(scratch, 0);
    var s = stg.Stager{ .gpa = a, .io = testing.io, .copy = null, .nhelp = 4, .step = pg };
    // seg2's pages faulted in (resident); segs 1 and 3 stay cold, gaps untouched.
    const seg2 = m[offs[1]..][0..lens[1]];
    var p: usize = 0;
    while (p < lens[1]) : (p += pg) try testing.expect(seg2[p] == bytes[offs[1] + p]);
    try testing.expect(seg2[lens[1] - 1] == bytes[offs[1] + lens[1] - 1]);
    _ = linux.fadvise(f.handle, @intCast(offs[0]), @intCast(lens[0]), linux.POSIX_FADV.DONTNEED);
    _ = linux.fadvise(f.handle, @intCast(offs[2]), @intCast(lens[2]), linux.POSIX_FADV.DONTNEED);
    const dsts = [_]usize{ 0, lens[0], lens[0] + lens[1] };
    const segs = [_]stg.Seg{
        .{ .src = m[offs[0]..][0..lens[0]], .dst = @intFromPtr(scratch[dsts[0]..].ptr) },
        .{ .src = seg2, .dst = @intFromPtr(scratch[dsts[1]..].ptr) },
        .{ .src = m[offs[2]..][0..lens[2]], .dst = @intFromPtr(scratch[dsts[2]..].ptr) },
    };
    try stg.stagePieces(&s, &segs);
    for (0..3) |i| try testing.expectEqualSlices(u8, bytes[offs[i]..][0..lens[i]], scratch[dsts[i]..][0..lens[i]]);
    if (s.pread_bytes.load(.monotonic) < lens[0] + lens[2] - 2 * pg) return false; // readahead won
    try testing.expect(s.map_bytes.load(.monotonic) >= lens[1] - pg);
    try testing.expect(s.helpers.load(.monotonic) >= 2);
    s.stop.store(true, .release); // helpers stop cleanly on cancel (no hang)
    try testing.expectError(error.Cancelled, stg.stagePieces(&s, &segs));
    return true;
}
