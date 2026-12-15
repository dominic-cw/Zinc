//! Paged token rows: pages of 2^shift rows, allocated lazily and shared between forks by
//! refcount. A row is written in place only if no other holder can see it: the page is
//! held once, or the row is the page's high water (`hw`, claimed atomically). Otherwise
//! the page is copied first (copy on write), so a full page stays as written.
const std = @import("std");

/// Rows per page of new tables, as a shift (tests use small pages).
pub var default_shift: u5 = 8;
/// Bytes of pages some table holds, over all tables: a shared page counts once.
pub var live_bytes = std.atomic.Value(usize).init(0);
/// Released pages a table keeps for reuse; the rest go back to the allocator.
pub const free_max = 2;

const head = 64;
const Header = struct {
    rc: std.atomic.Value(u32),
    hw: std.atomic.Value(u32), // rows written in the page by anyone
    size: usize, // data bytes
    alloc: std.mem.Allocator,
};
comptime {
    std.debug.assert(@sizeOf(Header) <= head);
}

/// A page's data; its header sits just before.
pub const Page = [*]align(head) u8;

fn hdr(p: Page) *Header {
    return @ptrFromInt(@intFromPtr(p) - head);
}

pub fn refs(p: Page) u32 {
    return hdr(p).rc.load(.acquire);
}

pub const Rows = struct {
    row_bytes: usize,
    shift: u5,
    len: usize = 0,
    pages: std.ArrayList(Page) = .empty,
    free: [free_max]?Page = @splat(null),

    pub fn init(row_bytes: usize) Rows {
        return .{ .row_bytes = row_bytes, .shift = default_shift };
    }

    pub fn deinit(r: *Rows, alloc: std.mem.Allocator) void {
        r.truncate(0);
        r.trim();
        r.pages.deinit(alloc);
    }

    pub fn pageRows(r: *const Rows) usize {
        return @as(usize, 1) << r.shift;
    }

    pub fn pageBytes(r: *const Rows) usize {
        return r.row_bytes << r.shift;
    }

    /// Bytes of the pages this table holds (shared or not).
    pub fn heldBytes(r: *const Rows) usize {
        return r.pages.items.len * r.pageBytes();
    }

    pub fn row(r: *const Rows, t: usize) []const u8 {
        std.debug.assert(t < r.len);
        return (r.pages.items[t >> r.shift] + (t & (r.pageRows() - 1)) * r.row_bytes)[0..r.row_bytes];
    }

    /// Mutable row t after `put` has claimed its page for this table.
    pub fn rowMut(r: *Rows, t: usize) []u8 {
        std.debug.assert(t < r.len);
        return (r.pages.items[t >> r.shift] + (t & (r.pageRows() - 1)) * r.row_bytes)[0..r.row_bytes];
    }

    /// Page i's rows below len.
    pub fn used(r: *const Rows, i: usize) []const u8 {
        return r.pages.items[i][0 .. @min(r.pageRows(), r.len - i * r.pageRows()) * r.row_bytes];
    }

    /// Row t to write (t <= len); rows past t are dropped.
    pub fn put(r: *Rows, alloc: std.mem.Allocator, t: usize) ![]u8 {
        if (t > r.len) return error.KvCacheGap;
        const pi = t >> r.shift;
        const off = t & (r.pageRows() - 1);
        if (pi == r.pages.items.len) {
            try r.pages.ensureUnusedCapacity(alloc, 1);
            r.pages.appendAssumeCapacity(try r.take(alloc));
        } else {
            const p = r.pages.items[pi];
            const h = hdr(p);
            if (h.rc.load(.acquire) == 1) {
                h.hw.store(@intCast(off), .release);
            } else if (h.hw.cmpxchgStrong(@intCast(off), @intCast(off + 1), .acq_rel, .acquire) != null) {
                const q = try r.take(alloc);
                @memcpy(q[0 .. off * r.row_bytes], p[0 .. off * r.row_bytes]);
                r.pages.items[pi] = q;
                r.release(p);
            }
        }
        r.dropPages(pi + 1);
        const p = r.pages.items[pi];
        hdr(p).hw.store(@intCast(off + 1), .release); // ours alone: claimed or held once
        r.len = t + 1;
        return (p + off * r.row_bytes)[0..r.row_bytes];
    }

    /// Keep the first n rows.
    pub fn truncate(r: *Rows, n: usize) void {
        if (n >= r.len) return;
        r.len = n;
        r.dropPages((n + r.pageRows() - 1) >> r.shift);
    }

    /// Return the kept free pages to the allocator.
    pub fn trim(r: *Rows) void {
        for (&r.free) |*f| if (f.*) |p| {
            freePage(p);
            f.* = null;
        };
    }

    /// Drop every row, then hold n rows of fresh pages to fill (through `fresh`).
    pub fn resetTo(r: *Rows, alloc: std.mem.Allocator, n: usize) !void {
        r.truncate(0);
        const np = (n + r.pageRows() - 1) >> r.shift;
        try r.pages.ensureTotalCapacity(alloc, np);
        while (r.pages.items.len < np) {
            const p = try r.take(alloc);
            r.pages.appendAssumeCapacity(p);
            r.len = @min(n, r.pages.items.len * r.pageRows());
            hdr(p).hw.store(@intCast(r.len - (r.pages.items.len - 1) * r.pageRows()), .release);
        }
    }

    /// Page i's rows below len, to write: only for pages this table holds alone.
    pub fn fresh(r: *Rows, i: usize) []u8 {
        std.debug.assert(refs(r.pages.items[i]) == 1);
        return r.pages.items[i][0..r.used(i).len];
    }

    /// Room to `assign` a table of n pages without allocating.
    pub fn reserve(r: *Rows, alloc: std.mem.Allocator, n: usize) !void {
        try r.pages.ensureTotalCapacity(alloc, n);
    }

    /// Become a fork of src: hold its pages (refcounts up), drop the others. Needs
    /// `reserve(src.pages.len)` first. A tail page held by just the two is handed back
    /// to its rows below len, so the next write needs no copy.
    pub fn assign(r: *Rows, src: *const Rows) void {
        if (r.row_bytes != src.row_bytes or r.shift != src.shift) {
            r.truncate(0);
            r.trim();
            r.row_bytes = src.row_bytes;
            r.shift = src.shift;
        }
        const n = src.pages.items.len;
        std.debug.assert(r.pages.capacity >= n);
        for (src.pages.items, 0..) |p, i| {
            if (i < r.pages.items.len and r.pages.items[i] == p) continue;
            _ = hdr(p).rc.fetchAdd(1, .acq_rel);
            if (i < r.pages.items.len) r.release(r.pages.items[i]) else r.pages.appendAssumeCapacity(p);
            r.pages.items[i] = p;
        }
        r.dropPages(n);
        r.len = src.len;
        const off = r.len & (r.pageRows() - 1);
        if (off != 0) {
            const h = hdr(r.pages.items[n - 1]);
            if (h.rc.load(.acquire) == 2) h.hw.store(@intCast(off), .release);
        }
    }

    fn dropPages(r: *Rows, n: usize) void {
        while (r.pages.items.len > n) r.release(r.pages.pop().?);
    }

    fn take(r: *Rows, alloc: std.mem.Allocator) !Page {
        const size = r.pageBytes();
        const p = for (&r.free) |*f| {
            if (f.*) |q| {
                f.* = null;
                break q;
            }
        } else blk: {
            const raw = try alloc.alignedAlloc(u8, .fromByteUnits(head), head + size);
            const p: Page = @alignCast(raw.ptr + head);
            hdr(p).* = .{ .rc = .init(0), .hw = .init(0), .size = size, .alloc = alloc };
            break :blk p;
        };
        hdr(p).rc.store(1, .release);
        hdr(p).hw.store(0, .release);
        _ = live_bytes.fetchAdd(size, .monotonic);
        return p;
    }

    fn release(r: *Rows, p: Page) void {
        const h = hdr(p);
        if (h.rc.fetchSub(1, .acq_rel) != 1) return;
        _ = live_bytes.fetchSub(h.size, .monotonic);
        if (h.size == r.pageBytes()) for (&r.free) |*f| if (f.* == null) {
            f.* = p;
            return;
        };
        freePage(p);
    }
};

fn freePage(p: Page) void {
    const h = hdr(p);
    const raw: [*]align(head) u8 = @ptrFromInt(@intFromPtr(p) - head);
    h.alloc.free(raw[0 .. head + h.size]);
}

const testing = std.testing;

fn fill(r: *Rows, a: std.mem.Allocator, from: usize, to: usize, tag: u8) !void {
    for (from..to) |t| @memset(try r.put(a, t), tag +% @as(u8, @truncate(t)));
}

fn expectRows(r: *const Rows, from: usize, to: usize, tag: u8) !void {
    for (from..to) |t| for (r.row(t)) |b| try testing.expectEqual(tag +% @as(u8, @truncate(t)), b);
}

fn fork(r: *const Rows, a: std.mem.Allocator) !Rows {
    var f = Rows.init(r.row_bytes);
    try f.reserve(a, r.pages.items.len);
    f.assign(r);
    return f;
}

test "pages: rows across pages, forks share, tails copy on write, reset frees" {
    const a = testing.allocator;
    const base = live_bytes.load(.monotonic);
    var r: Rows = .{ .row_bytes = 6, .shift = 2 }; // 4 rows a page
    defer r.deinit(a);
    try fill(&r, a, 0, 10, 0);
    try testing.expectEqual(@as(usize, 3), r.pages.items.len);
    try testing.expectEqual(base + 3 * 24, live_bytes.load(.monotonic));
    try expectRows(&r, 0, 10, 0);

    // a fork holds the same pages: nothing is copied
    var f = try fork(&r, a);
    defer f.deinit(a);
    for (r.pages.items, f.pages.items) |p, q| {
        try testing.expectEqual(p, q);
        try testing.expectEqual(@as(u32, 2), refs(p));
    }
    try testing.expectEqual(base + 3 * 24, live_bytes.load(.monotonic));

    // r appends at the shared tail's high water: claimed in place, no copy
    try fill(&r, a, 10, 11, 0);
    try testing.expectEqual(f.pages.items[2], r.pages.items[2]);
    // f writes row 10 too: r can see it, so f's tail is copied first
    try fill(&f, a, 10, 12, 100);
    try testing.expect(f.pages.items[2] != r.pages.items[2]);
    try testing.expectEqual(base + 4 * 24, live_bytes.load(.monotonic));
    try expectRows(&r, 0, 11, 0);
    try expectRows(&f, 0, 10, 0);
    try expectRows(&f, 10, 12, 100);

    // a rewind into a shared full page, then a write: copied, the other side unchanged
    f.truncate(5);
    try testing.expectEqual(@as(u32, 2), refs(r.pages.items[1]));
    try fill(&f, a, 5, 6, 200);
    try testing.expect(f.pages.items[1] != r.pages.items[1]);
    try expectRows(&r, 0, 11, 0);
    try expectRows(&f, 0, 5, 0);
    try expectRows(&f, 5, 6, 200);
    try testing.expectEqual(@as(u32, 2), refs(r.pages.items[0]));
    try testing.expectEqual(@as(u32, 1), refs(r.pages.items[1]));

    // reset frees: the free list keeps at most free_max pages
    f.truncate(0);
    r.truncate(0);
    try testing.expectEqual(base, live_bytes.load(.monotonic));
    try testing.expect(f.free[0] != null and r.free[0] != null);
    r.trim();
    try testing.expect(r.free[0] == null);
}

test "pages: a snapshot round trip copies nothing" {
    const a = testing.allocator;
    var st: Rows = .{ .row_bytes = 3, .shift = 2 };
    defer st.deinit(a);
    var snap = Rows.init(3);
    defer snap.deinit(a);
    try fill(&st, a, 0, 6, 0);
    try snap.reserve(a, st.pages.items.len);
    snap.assign(&st); // save at 6
    const tail = st.pages.items[1];
    for (0..3) |_| {
        try fill(&st, a, 6, 7, 50); // a rejected draft
        try testing.expectEqual(tail, st.pages.items[1]);
        try st.reserve(a, snap.pages.items.len);
        st.assign(&snap); // restore: the tail goes back to row 6
        try fill(&st, a, 6, 7, 0);
        try testing.expectEqual(tail, st.pages.items[1]);
        st.assign(&snap); // the next round starts from the snapshot again
    }
    // a third holder blocks the hand-back: then the write copies
    var other = try fork(&st, a);
    defer other.deinit(a);
    try fill(&st, a, 6, 7, 0);
    try st.reserve(a, snap.pages.items.len);
    st.assign(&snap);
    try fill(&st, a, 6, 7, 9);
    try testing.expect(st.pages.items[1] != tail);
    try expectRows(&snap, 0, 6, 0);
    try expectRows(&other, 0, 6, 0);
}

test "pages: resetTo holds fresh pages to fill" {
    const a = testing.allocator;
    var r: Rows = .{ .row_bytes = 2, .shift = 2 };
    defer r.deinit(a);
    try r.resetTo(a, 9);
    try testing.expectEqual(@as(usize, 9), r.len);
    for (0..r.pages.items.len) |i| for (r.fresh(i), 0..) |*b, j| {
        b.* = @truncate(i * 8 + j);
    };
    try testing.expectEqual(@as(usize, 2), r.used(2).len);
    try testing.expectEqualSlices(u8, &.{ 16, 17 }, r.row(8));
    try fill(&r, a, 9, 10, 0); // appends after the filled rows without a copy
    try testing.expectEqual(@as(usize, 3), r.pages.items.len);
}
