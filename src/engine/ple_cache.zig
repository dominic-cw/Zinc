//! Resident cache of PLE n-gram rows, as stored (BF16 or a row codec's bytes), keyed by
//! global row id. 8-way set associative, a spin lock and a clock hand a set. Memory is
//! anonymous, committed a 4 KB page at a time as slots fill, up to the budget. Slots are
//! laid out way by way, so `setWays` can give the top ways' pages back (the governor).
const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const mem = @import("../mem/mem.zig");

pub const ways = 8;
const ref_bit: u64 = 1 << 63;

const Set = struct {
    lock: std.atomic.Value(u32) = .init(0),
    hand: u32 = 0,
    tags: [ways]u64 = @splat(0), // row id + 1 (0: empty), ref_bit when used since the hand passed

    fn acquire(s: *Set) void {
        var spins: usize = 0;
        while (s.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            spins += 1;
            if (spins % 64 == 0) std.Thread.yield() catch {} else std.atomic.spinLoopHint();
        }
    }
    fn release(s: *Set) void {
        s.lock.store(0, .release);
    }
    fn find(s: *const Set, tag: u64) ?usize {
        for (s.tags, 0..) |t, w| if (t & ~ref_bit == tag) return w;
        return null;
    }
};

pub const RowCache = struct {
    sets: []Set,
    data: []align(std.heap.page_size_min) u8, // [ways][sets][row_bytes]
    row_bytes: usize,
    src: usize, // identifies the table the rows came from (ple.cacheSrc)
    hits: std.atomic.Value(u64) = .init(0),
    misses: std.atomic.Value(u64) = .init(0),
    live: std.atomic.Value(u32) = .init(ways), // ways in use, 0..ways

    /// A cache of at most `budget` bytes of `row_bytes` rows; null if it holds no set.
    pub fn create(budget: usize, row_bytes: usize, src: usize) !?*RowCache {
        const per_set = ways * row_bytes + @sizeOf(Set);
        const want = budget / per_set;
        if (want == 0 or row_bytes == 0) return null;
        const n_sets = std.math.floorPowerOfTwo(usize, want);
        // zeroed anonymous maps (an empty Set is all zero), committed as touched
        const sm = try anon(n_sets * @sizeOf(Set));
        errdefer vmem.munmap(sm);
        const dm = try anon(n_sets * ways * row_bytes);
        errdefer vmem.munmap(dm);
        const c = try std.heap.page_allocator.create(RowCache);
        const sets: [*]Set = @ptrCast(sm.ptr);
        c.* = .{ .sets = sets[0..n_sets], .data = dm, .row_bytes = row_bytes, .src = src };
        Live.add(c);
        return c;
    }

    pub fn destroy(c: *RowCache) void {
        Live.remove(c);
        vmem.munmap(c.data);
        vmem.munmap(@alignCast(std.mem.sliceAsBytes(c.sets)));
        std.heap.page_allocator.destroy(c);
    }

    pub fn bytes(c: *const RowCache) usize {
        return c.data.len + c.sets.len * @sizeOf(Set);
    }

    fn anon(len: usize) ![]align(std.heap.page_size_min) u8 {
        const m = try vmem.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        // 4 KB pages: random sets would commit 2 MB pages at once (THP "always")
        @import("../sys/os.zig").adviseLinux(m.ptr, m.len, "NOHUGEPAGE");
        return m;
    }

    fn setOf(c: *const RowCache, r: usize) usize {
        const h = (@as(u64, r) +% 1) *% 0x9E3779B97F4A7C15;
        return @intCast((h >> 32) & (c.sets.len - 1));
    }

    fn slot(c: *const RowCache, si: usize, w: usize) []u8 {
        return c.data[(w * c.sets.len + si) * c.row_bytes ..][0..c.row_bytes];
    }

    /// Use `n` ways a set (0: cache nothing). Shrinking forgets the rows past `n` and gives
    /// their pages back; growing commits pages again as rows land.
    pub fn setWays(c: *RowCache, n: u32) void {
        const k = @min(n, ways);
        c.live.store(k, .release); // a put reads it under its set's lock
        for (c.sets) |*s| {
            s.acquire();
            for (k..ways) |w| s.tags[w] = 0;
            s.release();
        }
        const from = std.mem.alignForward(usize, k * c.sets.len * c.row_bytes, std.heap.page_size_min);
        if (from < c.data.len) vmem.madvise(@alignCast(c.data.ptr + from), c.data.len - from, vmem.MADV.DONTNEED) catch {};
    }

    /// Row r into out (row_bytes); false if not cached.
    pub fn get(c: *RowCache, r: usize, out: []u8) bool {
        const si = c.setOf(r);
        const s = &c.sets[si];
        s.acquire();
        const w = s.find(@as(u64, r) + 1) orelse {
            s.release();
            _ = c.misses.fetchAdd(1, .monotonic);
            return false;
        };
        s.tags[w] |= ref_bit;
        @memcpy(out, c.slot(si, w));
        s.release();
        _ = c.hits.fetchAdd(1, .monotonic);
        return true;
    }

    pub fn has(c: *RowCache, r: usize) bool {
        const s = &c.sets[c.setOf(r)];
        s.acquire();
        defer s.release();
        return s.find(@as(u64, r) + 1) != null;
    }

    /// Cache row r's bytes, evicting the set's first unused row past the hand.
    pub fn put(c: *RowCache, r: usize, row: []const u8) void {
        const tag = @as(u64, r) + 1;
        const si = c.setOf(r);
        const s = &c.sets[si];
        s.acquire();
        defer s.release();
        const live = c.live.load(.acquire);
        if (live == 0 or s.find(tag) != null) return;
        const w = while (true) {
            const h = s.hand % live;
            s.hand = (h + 1) % live;
            if (s.tags[h] & ref_bit == 0) break h;
            s.tags[h] &= ~ref_bit;
        };
        s.tags[w] = tag;
        @memcpy(c.slot(si, w), row);
    }
};

/// The live caches, for the ledger's `ple` row (mem.zig): what their pages hold in RAM.
const Live = struct {
    var caches: [64]?*RowCache = @splat(null); // (one a PLE layer)
    var lost: usize = 0; // past the table: not counted, and the row says so
    var lock: std.atomic.Mutex = .unlocked;

    fn take() void {
        while (!lock.tryLock()) std.atomic.spinLoopHint();
    }
    fn add(c: *RowCache) void {
        take();
        defer lock.unlock();
        for (&caches) |*x| {
            if (x.* == null) {
                x.* = c;
                break;
            }
        } else lost += 1;
        mem.probe.set(.ple, held);
    }
    fn remove(c: *RowCache) void {
        take();
        defer lock.unlock();
        for (&caches) |*x| if (x.* == c) {
            x.* = null;
            return;
        };
        lost -|= 1;
    }
};

/// Bytes of the live caches in RAM: their resident pages on Linux (mincore, at table time
/// only), elsewhere the live ways' upper bound.
pub fn held() mem.Held {
    Live.take();
    defer Live.lock.unlock();
    var n: u64 = 0;
    for (Live.caches) |x| if (x) |c| {
        n += resident(std.mem.sliceAsBytes(c.sets)) orelse c.sets.len * @sizeOf(Set);
        n += resident(c.data) orelse c.live.load(.monotonic) * c.sets.len * c.row_bytes;
    };
    return .{ .bytes = n, .note = if (Live.lost > 0) "some caches past 64 not counted" else "" };
}

/// Resident bytes of a page-aligned mapping (Linux), else null.
fn resident(m: []const u8) ?u64 {
    if (@import("builtin").os.tag != .linux) return null;
    const page = std.heap.pageSize();
    var vec: [4096]u8 = undefined;
    var n: u64 = 0;
    var at: usize = 0;
    while (at < m.len) {
        const len = @min(m.len - at, vec.len * page);
        const rc = std.os.linux.mincore(@constCast(m.ptr + at), len, &vec);
        if (std.os.linux.errno(rc) != .SUCCESS) return null;
        for (vec[0 .. (len + page - 1) / page]) |v| n += v & 1;
        at += len;
    }
    return n * page;
}

test "rows come back as put; a tiny cache evicts" {
    const t = std.testing;
    const c = (try RowCache.create(2 * (ways * 4 + @sizeOf(Set)), 4, 0)).?;
    defer c.destroy();
    try t.expectEqual(@as(usize, 2), c.sets.len);
    var buf: [4]u8 = undefined;
    try t.expect(!c.get(5, &buf));
    for (0..100) |r| c.put(r, std.mem.asBytes(&@as(u32, @intCast(r * 3))));
    var n: usize = 0;
    for (0..100) |r| if (c.get(r, &buf)) {
        n += 1;
        try t.expectEqual(@as(u32, @intCast(r * 3)), std.mem.bytesToValue(u32, &buf));
    };
    try t.expectEqual(@as(usize, 2 * ways), n); // full, every row it has is right
    // after one sweep clears the read marks, a row read between inserts stays
    const keep = for (100..1000) |r| {
        if (c.setOf(r) == 0) break r;
    } else unreachable;
    c.put(keep, &buf);
    for (1000..3000) |r| if (c.setOf(r) == 0) {
        _ = c.get(keep, &buf);
        c.put(r, &buf);
        try t.expect(c.has(keep));
    };
    try t.expect((try RowCache.create(10, 4, 0)) == null);
}

test "fewer ways: rows past them go, the rest stay, and it grows back" {
    const t = std.testing;
    const rb = 4096; // a page a row, so dropped ways free whole pages
    const c = (try RowCache.create(4 * (ways * rb + @sizeOf(Set)), rb, 0)).?;
    defer c.destroy();
    var row: [rb]u8 = undefined;
    var buf: [rb]u8 = undefined;
    for (0..200) |r| {
        @memset(&row, @truncate(r));
        c.put(r, &row);
    }
    c.setWays(2);
    var n: usize = 0;
    for (0..200) |r| if (c.get(r, &buf)) {
        n += 1;
        try t.expectEqual(@as(u8, @truncate(r)), buf[0]);
        try t.expectEqual(@as(u8, @truncate(r)), buf[rb - 1]);
    };
    try t.expectEqual(2 * c.sets.len, n);
    for (200..400) |r| c.put(r, &row); // only the live ways fill
    n = 0;
    for (0..400) |r| n += @intFromBool(c.has(r));
    try t.expectEqual(2 * c.sets.len, n);
    c.setWays(0);
    c.put(1, &row);
    try t.expect(!c.has(1));
    c.setWays(ways);
    for (0..400) |r| {
        @memset(&row, @truncate(r));
        c.put(r, &row);
    }
    n = 0;
    for (0..400) |r| if (c.get(r, &buf)) {
        n += 1;
        try t.expectEqual(@as(u8, @truncate(r)), buf[rb - 1]);
    };
    try t.expectEqual(ways * c.sets.len, n);
}
