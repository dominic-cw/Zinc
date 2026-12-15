//! KV pages spilled to disk at very long context (docs/35: measured, not built before): a
//! page not selected for `keep` steps goes to an unlinked file with O_DIRECT writes; the
//! selected ones come back with parallel O_DIRECT reads (8 in flight: 4.4 us a 4 KiB page
//! vs 68 us on one thread). Only when RAM runs short: the caller (a governor rung) picks
//! how many. Pages are opaque bytes here; kv/pages.zig's tables are not wired to it yet.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const dio = @import("../sys/dio.zig");

pub const Spill = struct {
    fd: c_int,
    f: dio.File, // the same descriptor, for reads
    page_bytes: usize, // a slot: the page rounded up to 4 KiB
    free: std.ArrayList(u32) = .empty,
    n_slots: u32 = 0,
    gpa: std.mem.Allocator,
    bounce: []align(dio.page) u8,
    writes: u64 = 0,
    reads: u64 = 0,

    /// A spill file in `dir` (unlinked at once: it goes with the process) for pages of
    /// `page_bytes`.
    pub fn create(gpa: std.mem.Allocator, dir: []const u8, page_bytes: usize) !*Spill {
        var pb: [std.fs.max_path_bytes]u8 = undefined;
        const path = try std.fmt.bufPrintSentinel(&pb, "{s}/zn-kv-spill-{d}", .{ dir, libc.getpid() }, 0);
        var fd: c_int = -1;
        var direct = true;
        if (@import("builtin").os.tag == .linux) fd = std.c.open(path, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .DIRECT = true, .CLOEXEC = true }, @as(c_uint, 0o600));
        if (fd < 0) {
            direct = false;
            fd = std.c.open(path, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, @as(c_uint, 0o600));
        }
        if (fd < 0) return error.Open;
        _ = std.c.unlink(path);
        const pg = std.mem.alignForward(usize, page_bytes, dio.page);
        const s = try gpa.create(Spill);
        s.* = .{ .fd = fd, .f = .{ .fd = fd, .size = 0, .direct = direct }, .page_bytes = pg, .gpa = gpa, .bounce = try gpa.alignedAlloc(u8, .fromByteUnits(dio.page), pg) };
        return s;
    }

    pub fn destroy(s: *Spill) void {
        _ = std.c.close(s.fd);
        s.free.deinit(s.gpa);
        s.gpa.free(s.bounce);
        s.gpa.destroy(s);
    }

    /// Bytes on disk.
    pub fn diskBytes(s: *const Spill) u64 {
        return @as(u64, s.n_slots) * s.page_bytes;
    }

    /// Write a page out; its slot (give it back with drop once read back for good).
    pub fn put(s: *Spill, data: []const u8) !u32 {
        std.debug.assert(data.len <= s.page_bytes);
        const slot = s.free.pop() orelse blk: {
            s.n_slots += 1;
            break :blk s.n_slots - 1;
        };
        @memcpy(s.bounce[0..data.len], data);
        @memset(s.bounce[data.len..], 0);
        var done: usize = 0;
        while (done < s.page_bytes) {
            const n = std.c.pwrite(s.fd, s.bounce.ptr + done, s.page_bytes - done, @intCast(@as(u64, slot) * s.page_bytes + done));
            if (n <= 0) {
                if (n < 0 and std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                try s.free.append(s.gpa, slot);
                return error.Write;
            }
            done += @intCast(n);
        }
        s.writes += 1;
        return slot;
    }

    pub fn drop(s: *Spill, slot: u32) void {
        s.free.append(s.gpa, slot) catch {};
    }

    /// Bytes [off, off+out.len) of a spilled page: a selected group, not the whole page.
    pub const Item = struct { slot: u32, off: usize = 0, out: []u8 };

    /// Read every item (only the 4 KiB pages under it), `threads` reads in flight.
    pub fn getMany(s: *Spill, items: []const Item, threads: usize) !void {
        const W = struct {
            fn run(sp: *Spill, its: []const Item, next: *std.atomic.Value(usize), bad: *std.atomic.Value(bool)) void {
                const tmp = std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.page), sp.page_bytes + dio.page) catch return bad.store(true, .release);
                defer std.heap.page_allocator.free(tmp);
                while (true) {
                    const i = next.fetchAdd(1, .monotonic);
                    if (i >= its.len) return;
                    const it = its[i];
                    if (it.off + it.out.len > sp.page_bytes or !sp.f.readAt(@as(u64, it.slot) * sp.page_bytes + it.off, it.out, tmp)) bad.store(true, .release);
                }
            }
        };
        var next: std.atomic.Value(usize) = .init(0);
        var bad: std.atomic.Value(bool) = .init(false);
        var ts: [16]?std.Thread = @splat(null);
        const nt = @max(1, @min(threads, ts.len, items.len));
        for (ts[1..nt]) |*t| t.* = std.Thread.spawn(.{}, W.run, .{ s, items, &next, &bad }) catch null;
        W.run(s, items, &next, &bad);
        for (ts[1..nt]) |t| if (t) |th| th.join();
        if (bad.load(.acquire)) return error.Read;
        s.reads += items.len;
    }
};

/// Which pages to spill: the `n` least recently selected, none selected within `keep`
/// steps of `now` (last[i]: the step page i was last selected; maxInt: never spill).
pub fn coldest(gpa: std.mem.Allocator, last: []const u64, now: u64, keep: u64, n: usize) ![]u32 {
    var c: std.ArrayList(u32) = .empty;
    for (last, 0..) |l, i| if (l != std.math.maxInt(u64) and now -| l >= keep) try c.append(gpa, @intCast(i));
    std.mem.sort(u32, c.items, last, struct {
        fn older(ls: []const u64, a: u32, b: u32) bool {
            return ls[a] < ls[b] or (ls[a] == ls[b] and a < b);
        }
    }.older);
    c.shrinkRetainingCapacity(@min(n, c.items.len));
    return c.toOwnedSlice(gpa);
}

test "spilled pages read back bit for bit, in parallel; slots reused; coldest first" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: spill uses POSIX file calls
    const t = std.testing;
    const gpa = t.allocator;
    const s = Spill.create(gpa, ".zig-cache", 9000) catch return error.SkipZigTest;
    defer s.destroy();
    var pages: [12][9000]u8 = undefined;
    var rng = std.Random.DefaultPrng.init(3);
    var slots: [12]u32 = undefined;
    for (&pages, &slots) |*p, *sl| {
        rng.random().bytes(p);
        sl.* = try s.put(p);
    }
    try t.expectEqual(@as(u64, 12 * 3 * dio.page), s.diskBytes());
    var back: [12][9000]u8 = undefined;
    var items: [13]Spill.Item = undefined;
    for (items[0..12], &back, slots) |*o, *b, sl| o.* = .{ .slot = sl, .out = b };
    var group: [100]u8 = undefined; // a group straddling a 4 KiB boundary of page 7
    items[12] = .{ .slot = slots[7], .off = 4050, .out = &group };
    try s.getMany(&items, 8);
    for (pages, back) |p, b| try t.expectEqualSlices(u8, &p, &b);
    try t.expectEqualSlices(u8, pages[7][4050..4150], &group);
    s.drop(slots[3]);
    try t.expectEqual(slots[3], try s.put(&pages[0]));
    const last = [_]u64{ 50, 10, std.math.maxInt(u64), 30, 99, 5 };
    const c = try coldest(gpa, &last, 100, 20, 3);
    defer gpa.free(c);
    try t.expectEqualSlices(u32, &.{ 5, 1, 3 }, c);
}
