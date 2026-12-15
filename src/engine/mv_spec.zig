//! The matvecs built for the model's widths (mv_spec.cuh): threads a row (T) per shape,
//! from `zn tune`'s file for this GPU, driver and PTX if there is one, else the T that
//! matches the generic kernels bit for bit. ZINC_SPEC=0: the generic kernels only.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");

/// q6q8/q4q8: q6g/q4g weights x int8 activations; their T and shapes are q8q8's.
pub const Fmt = enum(u8) { q8q8, q8g, bf16, q6q8, q4q8 };

const descr = @import("descr.zig");

/// Ts built for a width of some descriptor: powers of two from 4 to 256, at most a row's
/// 16-byte loads and at most 16 of them a thread (mv_spec.cuh has each).
pub fn choices(fmt: Fmt, cols: usize) []const u16 {
    if (!descr.hasWidth(cols)) return &.{};
    const all = [_]u16{ 4, 8, 16, 32, 64, 128, 256 };
    const loads = cols / @as(usize, if (fmt == .bf16) 8 else 16);
    var lo: usize = 0;
    while (lo < all.len and loads / all[lo] > 16) lo += 1;
    var hi = lo;
    while (hi < all.len and all[hi] <= loads) hi += 1;
    return all[lo..hi];
}

/// The T that sums as the generic kernel does (a warp a row from 1024 rows, else a block
/// a row), or one a load each when the row has fewer loads; 0: none (the generic kernel).
pub fn default(fmt: Fmt, rows: usize, cols: usize) u16 {
    const cs = choices(fmt, cols);
    if (cs.len == 0) return 0;
    const want: u16 = if (rows >= 1024) 32 else 256;
    if (std.mem.indexOfScalar(u16, cs, want) != null) return want;
    const last = cs[cs.len - 1];
    return if (last < want and last == cols / @as(usize, if (fmt == .bf16) 8 else 16)) last else 0;
}

/// multi: the skinny kernel (mms_, n rows of x) at the T the one-row kernel uses.
/// rw: weight rows a T-thread group takes (mvs_..._r<rw>; 1 is the plain kernel).
pub const Key = struct { fmt: Fmt, rows: u32, cols: u32, multi: bool = false, rw: u16 = 1 };
pub const Pick = struct { f: hal.Func, t: u16, rw: u16 = 1 };
/// A tune line's pick: T, and the RW a 5-field line asked for (1 for a 4-field one).
pub const Tune = struct { t: u16, rw: u16 = 1 };

/// The RW forms built for a shape (mv_spec.cuh's MVS_RW_ instances): 2 for every
/// mvs_ kernel, 4 for q8q8 where N = C/16/T <= 4 (streaming ONE=true path keeps
/// registers low). q6q8 keeps its own kernels (RW = 1).
pub fn rwChoices(fmt: Fmt, cols: usize, t: u16) []const u16 {
    if (fmt == .q6q8 or t == 0) return &.{1};
    if (fmt == .q4q8) return &.{ 1, 2 };
    const n = cols / @as(usize, if (fmt == .bf16) 8 else 16) / t;
    return if (fmt == .q8q8 and n <= 4) &.{ 1, 2, 4 } else &.{ 1, 2 };
}

/// The RW a group takes: the heuristic (or `ask`, a 5-field tune line) capped by `cap`
/// (ZINC_MVS_RW) and by the built forms. 2 when a row has rows to spread and a thread's
/// loads fit (N <= 8), 4 when rows are plenty and they fit (N <= 4, q8q8),
/// else 1.
pub fn rwPick(fmt: Fmt, rows: usize, cols: usize, t: u16, ask: u16, cap: u16) u16 {
    const cs = rwChoices(fmt, cols, t);
    const n = cols / @as(usize, if (fmt == .bf16) 8 else 16) / t;
    var want: u16 = 1;
    if (rows >= 256 and n <= 8) want = 2;
    if (rows >= 1024 and fmt == .q8q8 and n <= 4) want = 4;
    want = @min(@max(want, ask), cap);
    var rw: u16 = 1;
    for (cs) |c| {
        if (c <= want) rw = c;
    }
    return rw;
}

pub const Table = struct {
    tuned: std.AutoHashMapUnmanaged(Key, Tune) = .empty,
    funcs: std.AutoHashMapUnmanaged(Key, Pick) = .empty,
    names: std.ArrayList([:0]u8) = .empty, // kept: profiles hold the pointers
    off: bool = false,
    /// ZINC_MVS_RW: the most weight rows a group takes (0 or 1: one, as before).
    max_rw: u16 = 1,
    model: ?*const descr.Desc = null, // set when the checkpoint matches one (Dev.init)

    pub fn deinit(s: *Table, gpa: std.mem.Allocator) void {
        s.tuned.deinit(gpa);
        s.funcs.deinit(gpa);
        for (s.names.items) |n| gpa.free(n);
        s.names.deinit(gpa);
    }

    /// Parse `zn tune`'s lines "fmt rows cols T [RW]"; bad lines are skipped.
    pub fn parse(s: *Table, gpa: std.mem.Allocator, text: []const u8) !void {
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        while (lines.next()) |line| {
            var it = std.mem.tokenizeScalar(u8, line, ' ');
            const fmt = std.meta.stringToEnum(Fmt, it.next() orelse continue) orelse continue;
            const r = std.fmt.parseInt(u32, it.next() orelse continue, 10) catch continue;
            const c = std.fmt.parseInt(u32, it.next() orelse continue, 10) catch continue;
            const t = std.fmt.parseInt(u16, it.next() orelse continue, 10) catch continue;
            if (std.mem.indexOfScalar(u16, choices(fmt, c), t) == null) continue;
            const rw = if (it.next()) |f| std.fmt.parseInt(u16, f, 10) catch continue else 1;
            try s.tuned.put(gpa, .{ .fmt = fmt, .rows = r, .cols = c }, .{ .t = t, .rw = rw });
        }
    }

    /// The kernel and T for a shape (null: the generic kernel). `func` looks names up.
    pub fn pick(s: *Table, gpa: std.mem.Allocator, k: Key, ctx: anytype, comptime func: anytype) !?Pick {
        if (s.off or s.model == null or choices(k.fmt, k.cols).len == 0) return null;
        const tf: Fmt = if (k.fmt == .q6q8 or k.fmt == .q4q8) .q8q8 else k.fmt; // (the int8 matvec's T)
        const tune = s.tuned.get(.{ .fmt = tf, .rows = k.rows, .cols = k.cols });
        const t = if (tune) |x| x.t else default(tf, k.rows, k.cols);
        if (t == 0) {
            try s.funcs.put(gpa, .{ .fmt = k.fmt, .rows = k.rows, .cols = k.cols, .multi = k.multi }, .{ .f = null, .t = 0 });
            return null;
        }
        const rw: u16 = if (k.multi or k.fmt == .q6q8) 1 else rwPick(k.fmt, k.rows, k.cols, t, if (tune) |x| x.rw else 1, s.max_rw);
        const ck: Key = .{ .fmt = k.fmt, .rows = k.rows, .cols = k.cols, .multi = k.multi, .rw = rw };
        if (s.funcs.get(ck)) |p| return if (p.t == 0) null else p;
        const name = if (rw > 1)
            try std.fmt.allocPrintSentinel(gpa, "{s}_{s}_{d}_{d}_r{d}", .{ if (k.multi) "mms" else "mvs", @tagName(k.fmt), k.cols, t, rw }, 0)
        else
            try std.fmt.allocPrintSentinel(gpa, "{s}_{s}_{d}_{d}", .{ if (k.multi) "mms" else "mvs", @tagName(k.fmt), k.cols, t }, 0);
        s.names.append(gpa, name) catch |e| {
            gpa.free(name);
            return e;
        };
        const p: Pick = .{ .f = try func(ctx, name.ptr), .t = t, .rw = rw };
        try s.funcs.put(gpa, ck, p);
        return p;
    }
};

/// Grid and block for `rows` rows at T threads a row; a group takes rw rows.
pub fn shape(rows: usize, t: u16, rw: u16) struct { grid: [3]u32, block: [3]u32 } {
    const groups = (rows + rw - 1) / rw;
    if (t > 32) return .{ .grid = .{ @intCast(groups), 1, 1 }, .block = .{ t, 1, 1 } };
    return .{ .grid = .{ @intCast((groups * t + 255) / 256), 1, 1 }, .block = .{ 256, 1, 1 } };
}

/// shape for a skinny kernel (mms_): a group of T threads takes skinnyRW rows.
pub fn shapeMulti(fmt: Fmt, rows: usize, cols: usize, t: u16) struct { grid: [3]u32, block: [3]u32 } {
    const n = cols / @as(usize, if (fmt == .bf16) 8 else 16) / t; // 16-byte loads a thread
    const rw: usize = switch (fmt) { // mv_spec.cuh skinnyRW
        .q8g => if (t > 32) std.math.clamp(4 / n, 1, 4) else std.math.clamp(8 / n, 1, 8),
        .bf16 => if (t > 32) 1 else if (n >= 8) 2 else std.math.clamp(16 / n, 1, 4),
        .q8q8, .q6q8, .q4q8 => if (t <= 32 and n >= 8) 2 else 1,
    };
    const s = shape((rows + rw - 1) / rw, t, 1);
    return .{ .grid = s.grid, .block = s.block };
}

/// ~/.zinc/tune/<gpu>-<hash>.txt: hash of the GPU, its driver and the PTX.
pub fn path(buf: []u8, home: []const u8, dir: []const u8, gpu: []const u8, ptx: []const u8) ![]u8 {
    var h = std.hash.Wyhash.init(0);
    h.update(gpu);
    h.update(driver());
    h.update(ptx);
    var name: [64]u8 = undefined;
    var n: usize = 0;
    for (gpu) |ch| {
        if (n == name.len) break;
        if (std.ascii.isAlphanumeric(ch)) {
            name[n] = std.ascii.toLower(ch);
            n += 1;
        }
    }
    return std.fmt.bufPrint(buf, "{s}/{s}/tune/{s}-{x:0>16}.txt", .{ home, dir, name[0..n], h.final() });
}

var drv_buf: [256]u8 = undefined;
/// /proc/driver/nvidia/version's first line ("" without it).
pub fn driver() []const u8 {
    const f = libc.fopen("/proc/driver/nvidia/version", "r") orelse return "";
    defer _ = libc.fclose(f);
    const n = libc.fread(&drv_buf, 1, drv_buf.len, f);
    const s = drv_buf[0..n];
    return s[0 .. std.mem.indexOfScalar(u8, s, '\n') orelse s.len];
}

test "defaults match the generic kernels' split; tune lines parse" {
    try std.testing.expectEqual(@as(u16, 32), default(.q8q8, 12352, 2048));
    try std.testing.expectEqual(@as(u16, 16), default(.q8q8, 8192, 256));
    try std.testing.expectEqual(@as(u16, 256), default(.q8q8, 260, 8192));
    try std.testing.expectEqual(@as(u16, 256), default(.bf16, 256, 2048));
    try std.testing.expectEqual(@as(u16, 0), default(.q8q8, 64, 48));
    var t: Table = .{};
    defer t.deinit(std.testing.allocator);
    try t.parse(std.testing.allocator, "q8q8 2048 4096 128\nq8q8 1 2048 7\nbad\n");
    try std.testing.expectEqual(@as(?Tune, .{ .t = 128 }), t.tuned.get(.{ .fmt = .q8q8, .rows = 2048, .cols = 4096 }));
    try std.testing.expectEqual(@as(usize, 1), t.tuned.count());
}

test "rw: a 4-field tune line is RW = 1, a 5-field one RW = 2; shape splits groups" {
    var t: Table = .{};
    defer t.deinit(std.testing.allocator);
    try t.parse(std.testing.allocator, "q8q8 2048 4096 128\nq8q8 4096 4096 128 2\n");
    try std.testing.expectEqual(@as(?Tune, .{ .t = 128, .rw = 1 }), t.tuned.get(.{ .fmt = .q8q8, .rows = 2048, .cols = 4096 }));
    try std.testing.expectEqual(@as(?Tune, .{ .t = 128, .rw = 2 }), t.tuned.get(.{ .fmt = .q8q8, .rows = 4096, .cols = 4096 }));
    const a = shape(1000, 32, 1);
    try std.testing.expectEqual([3]u32{ (1000 * 32 + 255) / 256, 1, 1 }, a.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, a.block);
    const b = shape(1000, 32, 2);
    try std.testing.expectEqual([3]u32{ (500 * 32 + 255) / 256, 1, 1 }, b.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, b.block);
    const c = shape(1000, 256, 4);
    try std.testing.expectEqual([3]u32{ 250, 1, 1 }, c.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, c.block);
}

test "rw: choices mirror the built forms; pick caps at ZINC_MVS_RW" {
    const n = 2048 / 16 / 32; // N = 4 at 2048 columns, T = 32
    try std.testing.expect(n == 4);
    try std.testing.expectEqualSlices(u16, &.{ 1, 2, 4 }, rwChoices(.q8q8, 2048, 32));
    try std.testing.expectEqualSlices(u16, &.{ 1, 2, 4 }, rwChoices(.q8q8, 2048, 128));
    try std.testing.expectEqualSlices(u16, &.{ 1, 2 }, rwChoices(.q8g, 2048, 128));
    try std.testing.expectEqualSlices(u16, &.{ 1, 2 }, rwChoices(.bf16, 2048, 256));
    try std.testing.expectEqualSlices(u16, &.{1}, rwChoices(.q6q8, 2048, 32));
    var t: Table = .{};
    defer t.deinit(std.testing.allocator);
    t.model = &descr.qwen4_35b_a3b;
    const Ctx = struct {
        fn f(_: @This(), _: [*:0]const u8) !hal.Func {
            return null;
        }
    };
    const old = t.max_rw;
    defer t.max_rw = old;
    // 12352 x 2048: T = 32, N = 4: RW up to 4
    t.max_rw = 1;
    try std.testing.expectEqual(@as(u16, 1), (try t.pick(std.testing.allocator, .{ .fmt = .q8q8, .rows = 12352, .cols = 2048 }, Ctx{}, Ctx.f)).?.rw);
    t.max_rw = 2;
    try std.testing.expectEqual(@as(u16, 2), (try t.pick(std.testing.allocator, .{ .fmt = .q8q8, .rows = 12352, .cols = 2048 }, Ctx{}, Ctx.f)).?.rw);
    t.max_rw = 4;
    try std.testing.expectEqual(@as(u16, 4), (try t.pick(std.testing.allocator, .{ .fmt = .q8q8, .rows = 12352, .cols = 2048 }, Ctx{}, Ctx.f)).?.rw);
    try std.testing.expectEqualStrings("mvs_q8q8_2048_32_r4", t.names.items[t.names.items.len - 1]);
    // the router's shape: T = 128, N = 1, a 5-field line asks for RW = 4
    try t.parse(std.testing.allocator, "q8q8 257 2048 128 4\n");
    try std.testing.expectEqual(@as(u16, 4), (try t.pick(std.testing.allocator, .{ .fmt = .q8q8, .rows = 257, .cols = 2048 }, Ctx{}, Ctx.f)).?.rw);
    try std.testing.expectEqualStrings("mvs_q8q8_2048_128_r4", t.names.items[t.names.items.len - 1]);
    // a skinny lookup keeps RW = 1
    try std.testing.expectEqual(@as(u16, 1), (try t.pick(std.testing.allocator, .{ .fmt = .q8q8, .rows = 12352, .cols = 2048, .multi = true }, Ctx{}, Ctx.f)).?.rw);
}
