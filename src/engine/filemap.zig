//! The model files mapped read-only, each with a file descriptor kept, so bytes read once
//! can give their pages back: unmapped here (MADV_DONTNEED; the file still holds them)
//! and dropped from the page cache (POSIX_FADV_DONTNEED). Only ranges marked droppable
//! (the PLE tables) are touched: a page warm.zig moved into RAM would read back as zeros.
//! Mapped file pages are what the kernel keeps longest; a 19 GB PLE table read at random
//! would otherwise fill the page cache and push a mapped experts file out.
const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const libc = @import("../sys/pc.zig").c;

const Map = struct { lo: usize, hi: usize, off: usize, fd: c_int };
const Range = struct { lo: usize, hi: usize };
const max = 256;
var maps: [max]Map = undefined;
var n: usize = 0;
var ranges: [1024]Range = undefined;
var nr: usize = 0;
var lock: std.atomic.Value(u32) = .init(0);

fn acquire() void {
    while (lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}
fn release() void {
    lock.store(0, .release);
}

/// m maps fd from byte `off` of the file; fd is duplicated (the caller may close its own).
pub fn add(m: []const u8, fd: anytype, off: usize) void {
    const os = @import("builtin").os.tag;
    if (os == .linux or os.isDarwin()) @import("../sys/guard.zig").noteMap(@intFromPtr(m.ptr), m.len, fdOf(fd), off);
    if (os != .linux) return;
    addFd(m, fd, off);
}

fn fdOf(fd: anytype) ?c_int {
    const os = @import("builtin").os.tag;
    if (os == .windows) return null;
    // f.handle is an fd_t on POSIX (and a HANDLE cast already on Windows,
    // excluded above); tests pass small ints too.
    return switch (@typeInfo(@TypeOf(fd))) {
        .int => @intCast(fd),
        .pointer => @intCast(@intFromPtr(fd)),
        else => null,
    };
}

fn addFd(m: []const u8, fd: c_int, off: usize) void {
    const d = libc.fcntl(fd, libc.F.DUPFD_CLOEXEC, @as(c_int, 0)); // not into a restart's exec
    if (d < 0) return;
    acquire();
    defer release();
    if (n == max) {
        _ = libc.close(d);
        return;
    }
    maps[n] = .{ .lo = @intFromPtr(m.ptr), .hi = @intFromPtr(m.ptr) + m.len, .off = off, .fd = d };
    n += 1;
}

/// m is about to be unmapped: fds of every registered entry inside it close (mount
/// registers one entry per mapped part, so parts 1..N-1 must not leak), and droppable
/// ranges inside it are forgotten.
pub fn remove(m: []const u8) void {
    const lo = @intFromPtr(m.ptr);
    const hi = lo + m.len;
    const os = @import("builtin").os.tag;
    if (os == .linux or os.isDarwin()) @import("../sys/guard.zig").forgetMap(lo, m.len);
    acquire();
    defer release();
    var i: usize = 0;
    while (i < nr) {
        if (ranges[i].lo >= lo and ranges[i].hi <= hi) {
            ranges[i] = ranges[nr - 1];
            nr -= 1;
        } else i += 1;
    }
    var j: usize = 0;
    while (j < n) {
        if (maps[j].lo >= lo and maps[j].hi <= hi) {
            _ = libc.close(maps[j].fd);
            maps[j] = maps[n - 1];
            n -= 1;
        } else j += 1;
    }
}

/// b's pages may be given back once read (a PLE table in a mapped file; bytes in no
/// registered mapping are ignored).
pub fn droppable(b: []const u8) void {
    const r: Range = .{ .lo = @intFromPtr(b.ptr), .hi = @intFromPtr(b.ptr) + b.len };
    acquire();
    defer release();
    for (ranges[0..nr]) |x| if (x.lo == r.lo and x.hi == r.hi) return;
    const in_map = for (maps[0..n]) |x| {
        if (r.lo >= x.lo and r.hi <= x.hi) break true;
    } else false;
    if (in_map and nr < ranges.len) {
        ranges[nr] = r;
        nr += 1;
    }
}

/// Give back the whole pages under b if they lie in a droppable range of a registered
/// mapping (else nothing).
pub fn drop(b: []const u8) void {
    if (@import("builtin").os.tag != .linux or b.len == 0) return;
    const page = std.heap.pageSize();
    const lo = @intFromPtr(b.ptr) & ~(page - 1);
    const hi = std.mem.alignForward(usize, @intFromPtr(b.ptr) + b.len, page);
    var fd: c_int = -1;
    var off: usize = 0;
    {
        acquire();
        defer release();
        const ok = for (ranges[0..nr]) |r| {
            // interior pages only: an edge page may hold other bytes
            if (lo >= std.mem.alignForward(usize, r.lo, page) and hi <= r.hi & ~(page - 1)) break true;
        } else false;
        if (!ok) return;
        for (maps[0..n]) |x| if (lo >= x.lo and hi <= std.mem.alignForward(usize, x.hi, page)) {
            fd = x.fd; // open until the checkpoint goes, with the model
            off = x.off + lo - x.lo;
            break;
        };
    }
    if (fd < 0) return;
    vmem.madvise(@ptrFromInt(lo), hi - lo, vmem.MADV.DONTNEED) catch return;
    _ = posix_fadvise(fd, @intCast(off), @intCast(hi - lo), 4); // DONTNEED
}

extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;

/// Hand interior pages of a file mapping back: madvise only, never a read.
/// Linux: DONTNEED (unmaps; the file still holds the bytes). Darwin: FREE_REUSABLE
/// (7) — pages become purgeable and are reclaimed under pressure first; FREE (5)
/// would need care on a writable copy, so it is not used. Whole pages only:
/// edge pages may share with other data.
pub fn releasePages(ptr: [*]const u8, len: usize) void {
    if (len == 0) return;
    const page = std.heap.pageSize();
    const lo = std.mem.alignForward(usize, @intFromPtr(ptr), page);
    const hi = std.mem.alignBackward(usize, @intFromPtr(ptr) + len, page);
    if (hi <= lo) return;
    const os = @import("builtin").os.tag;
    if (os == .linux) {
        std.posix.madvise(@ptrFromInt(lo), hi - lo, std.posix.MADV.DONTNEED) catch {};
    } else if (os.isDarwin()) {
        std.posix.madvise(@ptrFromInt(lo), hi - lo, 7) catch {}; // MADV_FREE_REUSABLE: purgeable, not unmapped
    }
}

/// One-pass sequential scan of a mapping: RANDOM so readahead does not pull the
/// whole file in (Darwin/Linux), then release what was just read.
pub fn scanOnce(ptr: [*]const u8, len: usize) void {
    if (len == 0) return;
    const os = @import("builtin").os.tag;
    if (os == .linux or os.isDarwin()) {
        const page = std.heap.pageSize();
        const lo = @intFromPtr(ptr) & ~(page - 1);
        std.posix.madvise(@ptrFromInt(lo), lo + len - @intFromPtr(ptr) + page, std.posix.MADV.RANDOM) catch {};
    }
    releasePages(ptr, len);
}

/// ZINC_EXPERTS_RANDOM=1: the experts' file views fault in only the page touched
/// (MADV_RANDOM), advised on each view once mapped: a MAP_FIXED view does not inherit the
/// advice of the reservation under it, so mount's old call never took effect. Off by
/// default: from cold, a 1.27 MB expert faults in 8x slower so than with the kernel's
/// read-around (21.5-26 against 2.6-3.1 ms, 12-11 probe), a stream 3-27x (coldread3).
pub var random_views: ?bool = null;

fn randomOn() bool {
    return random_views orelse if (std.c.getenv("ZINC_EXPERTS_RANDOM")) |v| v[0] == '1' else false;
}

/// Advise [p, p+len) MADV_RANDOM, page-aligned down. One call when the range is
/// whole (the normal case); a range over a hole fails ENOMEM as a whole, so on
/// failure walk page by page, skipping pages the kernel refuses. Returns false
/// only if some page could not be advised.
pub fn viewAdviceChecked(p: usize, len: usize) bool {
    if (@import("builtin").os.tag != .linux or len == 0 or !randomOn()) return true;
    const pg = std.heap.pageSize();
    const lo = std.mem.alignBackward(usize, p, pg);
    const hi = std.mem.alignForward(usize, p + len, pg);
    if (std.os.linux.errno(std.os.linux.madvise(@ptrFromInt(lo), hi - lo, 1)) == .SUCCESS) return true;
    var ok = true;
    var q = lo;
    while (q < hi) : (q += pg) {
        if (std.os.linux.errno(std.os.linux.madvise(@ptrFromInt(q), pg, 1)) != .SUCCESS) ok = false;
    }
    return ok;
}

pub fn viewAdvice(p: usize, len: usize) void {
    // madvise wants a page start: a package part is only 64-aligned (zir manifest), and
    // an unaligned one was refused (EINVAL) without a word (review-b18 finding 4).
    _ = viewAdviceChecked(p, len);
}

/// Whether the mapping holding p was advised MADV_RANDOM (`rr` in its smaps VmFlags);
/// null if unknown. Tests read viewAdvice back with it.
pub fn randomAt(gpa: std.mem.Allocator, p: usize) ?bool {
    // read() to the end: procfs reports a size of 0, so a stat-sized read gets nothing
    const fd = std.c.open("/proc/self/smaps", .{});
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var b: std.ArrayList(u8) = .empty;
    defer b.deinit(gpa);
    while (true) {
        b.ensureUnusedCapacity(gpa, 64 << 10) catch return null;
        const k = std.c.read(fd, b.unusedCapacitySlice().ptr, b.unusedCapacitySlice().len);
        if (k < 0) return null;
        if (k == 0) break;
        b.items.len += @intCast(k);
    }
    var in = false;
    var it = std.mem.splitScalar(u8, b.items, '\n');
    while (it.next()) |l| {
        if (std.mem.startsWith(u8, l, "VmFlags:")) {
            if (in) return std.mem.indexOf(u8, l, " rr") != null;
            continue;
        }
        const dash = std.mem.indexOfScalar(u8, l, '-') orelse continue;
        const sp = std.mem.indexOfScalarPos(u8, l, dash, ' ') orelse continue;
        const lo = std.fmt.parseInt(usize, l[0..dash], 16) catch continue;
        const hi = std.fmt.parseInt(usize, l[dash + 1 .. sp], 16) catch continue;
        in = p >= lo and p < hi;
    }
    return null;
}

pub const At = struct { fd: c_int, off: usize };

/// Bytes a WILLNEED asks for. The kernel reads at most max(device io size, file readahead)
/// a call: 4 MiB on btrfs (measured), 128-256 KiB on a stock ext4 NVMe disk, where one call
/// for a 786 KiB gate_up range read only its start.
pub const advise_chunk = 128 << 10;

/// Async read-ahead of b's pages (POSIX_FADV_WILLNEED on its mapping's fd, else
/// madvise WILLNEED): the caller is a helper thread, so a synchronous read there is
/// tolerable -- the step thread never waits on it (xtier/prefetch SSD tier, docs/38).
/// b may cross from one shard's mapping into the next: each piece goes to its own file.
pub fn advise(b: []const u8) void {
    if (b.len == 0) return;
    if (@import("builtin").os.tag == .linux) {
        if (lookup(@intFromPtr(b.ptr)) != null) return eachChunk(@intFromPtr(b.ptr), @intFromPtr(b.ptr) + b.len, {}, willneed);
    }
    const page = std.heap.pageSize();
    const lo = std.mem.alignBackward(usize, @intFromPtr(b.ptr), page);
    vmem.madvise(@ptrFromInt(lo), @intFromPtr(b.ptr) + b.len - lo, vmem.MADV.WILLNEED) catch {};
}

fn willneed(_: void, fd: c_int, off: usize, len: usize) void {
    _ = std.os.linux.fadvise(fd, @intCast(off), @intCast(len), std.os.linux.POSIX_FADV.WILLNEED);
}

/// f(ctx, fd, file offset, len) over [lo, hi) of the registered mappings, piece by piece,
/// at most advise_chunk a call; stops at the first byte in no mapping.
pub fn eachChunk(lo: usize, hi: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), c_int, usize, usize) void) void {
    var p = lo;
    while (p < hi) {
        const x = piece(p) orelse return;
        const end = @min(hi, x.hi);
        var q = p;
        while (q < end) : (q += advise_chunk) f(ctx, x.fd, x.off + (q - p), @min(advise_chunk, end - q));
        p = end;
    }
}

/// The registered file and offset behind address `p` (the fd lives with the mapping).
/// The registered mapping holding address p: its file, p's file offset, and where the
/// mapping ends. A ZIR package maps each shard as its own part, so a range may cross from
/// one into the next: walk it with this, never with one lookup for the whole range.
pub fn piece(p: usize) ?struct { fd: c_int, off: usize, hi: usize } {
    acquire();
    defer release();
    for (maps[0..n]) |x| if (p >= x.lo and p < x.hi) return .{ .fd = x.fd, .off = x.off + p - x.lo, .hi = x.hi };
    return null;
}

pub fn lookup(p: usize) ?At {
    acquire();
    defer release();
    for (maps[0..n]) |x| if (p >= x.lo and p < x.hi) return .{ .fd = x.fd, .off = x.off + p - x.lo };
    return null;
}

test "the kept descriptor closes on exec (a restart re-execs serve)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest; // add keeps nothing elsewhere (Windows: no exec, so no CLOEXEC)
    const fd = libc.open("/proc/self/exe", .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    defer _ = libc.close(fd);
    const page: [*]const u8 = @ptrFromInt(std.heap.pageSize());
    const m = page[0..1];
    add(m, fd, 0);
    defer remove(m);
    try std.testing.expect(libc.fcntl(maps[n - 1].fd, libc.F.GETFD) & std.posix.FD_CLOEXEC != 0);
}

test "filemap: remove clears every entry inside the mapping (mount adds one per part)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest; // add keeps nothing elsewhere
    const fd = std.c.open("/proc/self/exe", .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    defer _ = std.c.close(fd);
    const pg = std.heap.pageSize();
    const base: [*]u8 = @ptrFromInt(pg);
    const whole = base[0 .. 4 * pg];
    const n0 = n;
    var fds: [3]c_int = undefined;
    for (&fds, 0..) |*d, i| {
        add(base[i * pg ..][0..pg], fd, i * pg);
        d.* = maps[n - 1].fd;
    }
    try std.testing.expectEqual(n0 + 3, n);
    remove(whole);
    try std.testing.expectEqual(n0, n); // parts 1..N-1 must not leak a slot
    for (fds) |d| try std.testing.expectEqual(@as(c_int, -1), libc.fcntl(d, libc.F.GETFD)); // each dup closed
}

test "viewAdvice: a view at a 64-aligned part offset gets rr too (madvise wants its page)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const pg = std.heap.pageSize();
    const m = try std.posix.mmap(null, 4 * pg, .{ .READ = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(m);
    const saved = random_views;
    defer random_views = saved;
    random_views = true;
    viewAdvice(@intFromPtr(m.ptr) + 64, 2 * pg);
    try std.testing.expectEqual(@as(?bool, true), randomAt(std.testing.allocator, @intFromPtr(m.ptr) + 64));
}

test "viewAdviceChecked: unaligned view over a hole still advises every page" {
    // b18 finding 4: align down and check madvise; a range spanning an unmapped
    // page returns ENOMEM but the kernel advises the pages before it, so the
    // return alone must not skip the rest: page-at-a-time, bad pages skipped.
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const pg = std.heap.pageSize();
    const m = try std.posix.mmap(null, 5 * pg, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(m);
    std.posix.munmap(m[pg .. 2 * pg]);
    std.posix.munmap(m[3 * pg .. 4 * pg]);
    const saved = random_views;
    defer random_views = saved;
    random_views = true;
    try std.testing.expect(!viewAdviceChecked(@intFromPtr(m.ptr) + @as(usize, 64), 3 * pg));
    try std.testing.expectEqual(@as(?bool, true), randomAt(std.testing.allocator, @intFromPtr(m.ptr)));
    try std.testing.expectEqual(@as(?bool, true), randomAt(std.testing.allocator, @intFromPtr(m.ptr) + 2 * pg));
    try std.testing.expectEqual(@as(?bool, false), randomAt(std.testing.allocator, @intFromPtr(m.ptr) + 4 * pg));
}

test "advise: 128 KiB calls, each piece of a range to its own file (a range may cross shards)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest; // add keeps nothing elsewhere
    const fd = std.c.open("/proc/self/exe", .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    defer _ = std.c.close(fd);
    const R = struct {
        var got: [16][3]usize = undefined;
        var k: usize = 0;
        fn rec(_: void, f: c_int, off: usize, len: usize) void {
            got[k] = .{ @intCast(f), off, len };
            k += 1;
        }
    };
    const base: usize = 1 << 40; // never touched: eachChunk only looks the pieces up
    const a: [*]const u8 = @ptrFromInt(base);
    const b: [*]const u8 = @ptrFromInt(base + (300 << 10));
    add(a[0 .. 300 << 10], fd, 4096); // shard 0 from its offset 4096
    add(b[0 .. 1 << 20], fd, 0); // shard 1 right after it
    defer remove(a[0 .. (300 << 10) + (1 << 20)]);
    const fa: usize = @intCast(maps[n - 2].fd);
    const fb: usize = @intCast(maps[n - 1].fd);
    eachChunk(base + (100 << 10), base + (400 << 10), {}, R.rec);
    const want = [_][3]usize{
        .{ fa, 4096 + (100 << 10), 128 << 10 },
        .{ fa, 4096 + (228 << 10), 72 << 10 },
        .{ fb, 0, 100 << 10 },
    };
    try std.testing.expectEqual(want.len, R.k);
    for (want, R.got[0..R.k]) |w, g| try std.testing.expectEqual(w, g);
}
