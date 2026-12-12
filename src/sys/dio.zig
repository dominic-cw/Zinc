//! Reads that bypass the page cache: O_DIRECT on Linux, F_NOCACHE on macOS, whole 4 KiB
//! pages into aligned buffers. Callers block in pread, so their thread count is the queue
//! depth (Strata's PLE reader, docs/research/strata-comparison.md §3). Also: a random-read
//! probe for slow drives and a keep-alive for drives that sleep when idle.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const libc = @import("pc.zig").c;

pub const page = 4096;

pub const File = struct {
    fd: c_int,
    size: u64,
    direct: bool, // false: the filesystem refused O_DIRECT; reads are buffered
    leaky: bool = false, // O_DIRECT is honoured on paper but the pages land in the cache (compressed btrfs)

    /// Open `path` for direct reads (buffered if the filesystem refuses).
    pub fn open(path: [*:0]const u8) !File {
        var direct = true;
        var fd: c_int = -1;
        if (builtin.os.tag == .linux) fd = libc.open(path, .{ .ACCMODE = .RDONLY, .DIRECT = true, .CLOEXEC = true });
        if (fd < 0) {
            direct = false;
            fd = libc.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
            if (fd < 0) return error.Open;
            if (os.darwin) direct = libc.fcntl(fd, libc.F.NOCACHE, @as(c_int, 1)) == 0;
        }
        const size = libc.lseek(fd, 0, libc.SEEK.END);
        if (size < 0) {
            _ = libc.close(fd);
            return error.Open;
        }
        var f: File = .{ .fd = fd, .size = @intCast(size), .direct = direct };
        f.leaky = os.linux and direct and leaks(f);
        return f;
    }

    pub fn close(f: File) void {
        _ = libc.close(f.fd);
    }

    /// Whole pages from page-aligned `off` into `buf` (page-aligned, a multiple of a page);
    /// the bytes read (short only at the end of the file).
    pub fn readPages(f: File, off: u64, buf: []align(page) u8) !usize {
        std.debug.assert(off % page == 0 and buf.len % page == 0);
        var done: usize = 0;
        while (done < buf.len) {
            const n = libc.pread(f.fd, buf.ptr + done, buf.len - done, @intCast(off + done));
            if (n < 0) {
                if (libc._errno().* == @backingInt(libc.E.INTR)) continue;
                return error.Read;
            }
            if (n == 0) break;
            done += @intCast(n);
        }
        if (f.leaky) _ = posix_fadvise(f.fd, @intCast(off), @intCast(done), 4); // DONTNEED
        return done;
    }

    /// The bytes [off, off+out.len) via the pages covering them (`tmp`: two pages a row
    /// that may straddle one boundary). False on a read error.
    pub fn readAt(f: File, off: u64, out: []u8, tmp: []align(page) u8) bool {
        const lo = std.mem.alignBackward(u64, off, page);
        const hi = std.mem.alignForward(u64, off + out.len, page);
        if (hi - lo > tmp.len) return false;
        const n = f.readPages(lo, tmp[0..@intCast(hi - lo)]) catch return false;
        const at: usize = @intCast(off - lo);
        if (n < at + out.len) return false;
        @memcpy(out, tmp[at..][0..out.len]);
        return true;
    }
};

const sys = struct {
    extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
};
fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int {
    return if (os.linux) sys.posix_fadvise(fd, offset, len, advice) else 0; // macOS has none
}
extern "c" fn mincore(addr: *anyopaque, len: usize, vec: [*]u8) c_int;

/// Pages of [off, off+len) of `fd` in the page cache (mincore over a shared mapping).
pub fn cachedPages(fd: c_int, off: u64, len: u64) usize {
    if (!os.linux or len == 0) return 0;
    const m = std.posix.mmap(null, @intCast(len), .{ .READ = true }, .{ .TYPE = .SHARED }, fd, off) catch return 0;
    defer std.posix.munmap(m);
    const vec = std.heap.page_allocator.alloc(u8, (m.len + page - 1) / page) catch return 0;
    defer std.heap.page_allocator.free(vec);
    if (mincore(m.ptr, m.len, vec.ptr) != 0) return 0;
    var n: usize = 0;
    for (vec) |v| n += v & 1;
    return n;
}

/// Whether direct reads of `f` end up in the page cache anyway: btrfs reads compressed
/// extents through the cache. 16 spread pages, dropped, read, then looked for.
fn leaks(f: File) bool {
    const np = f.size / page;
    const n = @min(np, 16);
    if (n == 0) return false;
    var buf: [page]u8 align(page) = undefined;
    var hit: usize = 0;
    for (0..n) |i| {
        const off = (i * np / n) * page;
        _ = posix_fadvise(f.fd, @intCast(off), page, 4);
        if ((f.readPages(off, &buf) catch return false) != page) return false;
        hit += cachedPages(f.fd, off, page);
        _ = posix_fadvise(f.fd, @intCast(off), page, 4);
    }
    return hit * 2 >= n;
}

pub const Probe = struct {
    mb_s: f64, // 4 KiB random reads at queue depth `depth`
    p50_us: f64,
    p99_us: f64,

    /// Below this a table is better kept in RAM (Strata: DRAM-less drives read ~34 MB/s).
    pub const slow_mb_s = 100;
    pub fn slow(p: Probe) bool {
        return p.mb_s < slow_mb_s;
    }
};

/// `n` random page reads on `depth` threads over the first `span` bytes of f.
pub fn probe(f: File, span: u64, n: usize, depth: usize) !Probe {
    const pages = span / page;
    if (pages == 0 or n == 0) return error.Empty;
    const lat = try std.heap.page_allocator.alloc(u64, n);
    defer std.heap.page_allocator.free(lat);
    const W = struct {
        fn run(file: File, np: u64, out: []u64, seed: u64) void {
            var buf: [page]u8 align(page) = undefined;
            var rng = std.Random.DefaultPrng.init(seed);
            for (out) |*l| {
                const t0 = os.monoNs();
                _ = file.readPages(rng.random().uintLessThan(u64, np) * page, &buf) catch 0;
                l.* = os.monoNs() - t0;
            }
        }
    };
    const d = @max(1, @min(depth, 32, n));
    var ts: [32]?std.Thread = @splat(null);
    const t0 = os.monoNs();
    for (0..d) |i| {
        const part = lat[i * n / d .. (i + 1) * n / d];
        ts[i] = std.Thread.spawn(.{}, W.run, .{ f, pages, part, 0x5eed + i }) catch blk: {
            W.run(f, pages, part, 0x5eed + i);
            break :blk null;
        };
    }
    for (ts[0..d]) |t| if (t) |th| th.join();
    const secs = @as(f64, @floatFromInt(os.monoNs() - t0)) / 1e9;
    std.mem.sort(u64, lat, {}, std.sort.asc(u64));
    return .{
        .mb_s = @as(f64, @floatFromInt(n * page)) / 1e6 / @max(secs, 1e-9),
        .p50_us = @as(f64, @floatFromInt(lat[n / 2])) / 1e3,
        .p99_us = @as(f64, @floatFromInt(lat[@min(n - 1, n * 99 / 100)])) / 1e3,
    };
}

/// Reads one random page every `period_ms` when nothing else was read for that long, so a
/// drive that powers down after ~250 ms idle does not stall the next token 50-150 ms. Only
/// while in use: `linger_ms` after the last real read it stops pinging (an idle server
/// lets the drive sleep).
pub const KeepAlive = struct {
    f: File,
    period_ms: u64,
    linger_ms: u64 = 10_000,
    last: std.atomic.Value(u64) = .init(0), // monoNs of the last read (touch or ping)
    real: std.atomic.Value(u64) = .init(0), // ... of the last real read
    stop_flag: std.atomic.Value(bool) = .init(false),
    pings: std.atomic.Value(u64) = .init(0),
    thread: ?std.Thread = null,

    pub fn start(k: *KeepAlive) void {
        k.thread = std.Thread.spawn(.{}, run, .{k}) catch null;
    }

    pub fn stop(k: *KeepAlive) void {
        k.stop_flag.store(true, .release);
        if (k.thread) |t| t.join();
        k.thread = null;
    }

    /// A real read just happened.
    pub fn touch(k: *KeepAlive) void {
        const now = os.monoNs();
        k.last.store(now, .monotonic);
        k.real.store(now, .monotonic);
    }

    fn run(k: *KeepAlive) void {
        var buf: [page]u8 align(page) = undefined;
        var rng = std.Random.DefaultPrng.init(0xa11e);
        const np = @max(1, k.f.size / page);
        const ns = k.period_ms * std.time.ns_per_ms;
        while (!k.stop_flag.load(.acquire)) {
            sleepMs(@max(1, k.period_ms / 2));
            const now = os.monoNs();
            if (now -| k.last.load(.monotonic) < ns) continue;
            if (now -| k.real.load(.monotonic) > k.linger_ms * std.time.ns_per_ms) continue;
            _ = k.f.readPages(rng.random().uintLessThan(u64, np) * page, &buf) catch {};
            _ = k.pings.fetchAdd(1, .monotonic);
            k.last.store(os.monoNs(), .monotonic);
        }
    }
};

fn sleepMs(ms: u64) void {
    var ts: libc.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast((ms % 1000) * std.time.ns_per_ms) };
    _ = libc.nanosleep(&ts, &ts);
}

/// A scratch file of `pages` pages of `byte(i)` patterns, for tests (dir on a real disk).
pub fn testFile(dir: []const u8, name: []const u8, pages: usize, buf: *[std.fs.max_path_bytes]u8) ![:0]const u8 {
    const path = try std.fmt.bufPrintSentinel(buf, "{s}/{s}", .{ dir, name }, 0);
    const fd = libc.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(libc.mode_t, 0o600));
    if (fd < 0) return error.Open;
    defer _ = libc.close(fd);
    var b: [page]u8 = undefined;
    for (0..pages) |p| {
        for (&b, 0..) |*x, i| x.* = @truncate(p *% 131 +% i *% 7);
        if (libc.write(fd, &b, page) != page) return error.Write;
    }
    return path;
}

test "direct reads match the bytes; rows across a page boundary; probe and keep-alive run" {
    const t = std.testing;
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = testFile(".zig-cache", "dio-test.bin", 8, &pb) catch return error.SkipZigTest;
    defer _ = libc.unlink(path);
    const f = try File.open(path);
    defer f.close();
    try t.expectEqual(@as(u64, 8 * page), f.size);
    var tmp: [2 * page]u8 align(page) = undefined;
    var row: [136]u8 = undefined;
    for ([_]u64{ 0, 100, page - 60, 3 * page + 4000, 8 * page - 136 }) |off| {
        try t.expect(f.readAt(off, &row, &tmp));
        for (row, 0..) |x, i| {
            const at = off + i;
            try t.expectEqual(@as(u8, @truncate((at / page) *% 131 +% (at % page) *% 7)), x);
        }
    }
    try t.expect(!f.readAt(8 * page - 10, &row, &tmp)); // past the end
    const p = try probe(f, f.size, 64, 4);
    try t.expect(p.mb_s > 0 and p.p99_us >= p.p50_us);
    var k: KeepAlive = .{ .f = f, .period_ms = 2, .linger_ms = 40 };
    k.touch();
    k.start();
    sleepMs(30);
    try t.expect(k.pings.load(.monotonic) > 0); // pings while in use
    sleepMs(60);
    const n = k.pings.load(.monotonic);
    sleepMs(40);
    k.stop();
    try t.expectEqual(n, k.pings.load(.monotonic)); // then lets the drive sleep
}

test "direct reads leave nothing in the page cache, also where O_DIRECT is buffered underneath (compressed btrfs)" {
    if (!os.linux) return error.SkipZigTest;
    const t = std.testing;
    const pages = 1024; // 4 MiB of compressible pages: past btrfs's inline files
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = testFile(".zig-cache", "dio-leak.bin", pages, &pb) catch return error.SkipZigTest;
    defer _ = libc.unlink(path);
    const wfd = libc.open(path, .{ .ACCMODE = .RDONLY });
    try t.expect(wfd >= 0);
    _ = libc.fsync(wfd); // written back, so the cache can drop it
    _ = posix_fadvise(wfd, 0, 0, 4);
    const before = cachedPages(wfd, 0, pages * page);
    const f = try File.open(path);
    defer f.close();
    var rng = std.Random.DefaultPrng.init(7);
    var buf: [page]u8 align(page) = undefined;
    for (0..512) |_| _ = try f.readPages(rng.random().uintLessThan(u64, pages) * page, &buf);
    const after = cachedPages(wfd, 0, pages * page);
    _ = libc.close(wfd);
    // (f.leaky says whether this filesystem needed the drop: true on compressed btrfs)
    try t.expect(before < pages / 20);
    try t.expect(after < pages / 20);
}
