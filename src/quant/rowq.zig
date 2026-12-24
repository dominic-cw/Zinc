//! Row codecs for lookup tables read one row at a time (the PLE n-gram tables).
//! A row is its payload, then one f16 scale (little endian) per group; no padding.
//!   q8g128: one int8 per value, groups of 128; value = q * scale.
//!   q4g32:  value i in byte i/2 (even i in the low nibble), groups of 32;
//!           value = (nibble - 8) * scale. The scale is searched for least squared error.
//!   q8g32:  as q8g128 in groups of 32, levels -128..127, scale searched likewise.
//! The last group of a row may be short, so any width works.
//! Measured on real PLE rows (near Gaussian, zero-centred): relative RMS error q8g128
//! 0.65%, q8g32 0.47%, q4g32 8.1%. Asymmetric g64 (same size as g32) 0.53%; a Hadamard
//! rotation gains nothing (rows are already Gaussian).
//! Symmetric g32 beat asymmetric g64 at the same 72 bytes per 128 values (8.6%).
const std = @import("std");
const vmem = @import("../sys/vmem.zig");

pub const Codec = enum {
    q8g128,
    q4g32,
    q8g32,

    /// A tag, or "q8" (q8g32) or "q4" (q4g32).
    pub fn parse(s: []const u8) ?Codec {
        if (std.mem.eql(u8, s, "q8")) return .q8g32;
        if (std.mem.eql(u8, s, "q4")) return .q4g32;
        return std.meta.stringToEnum(Codec, s);
    }

    pub fn group(c: Codec) usize {
        return switch (c) {
            .q8g128 => 128,
            .q4g32, .q8g32 => 32,
        };
    }

    fn payload(c: Codec, cols: usize) usize {
        return switch (c) {
            .q8g128, .q8g32 => cols,
            .q4g32 => (cols + 1) / 2,
        };
    }

    pub fn groups(c: Codec, cols: usize) usize {
        return (cols + c.group() - 1) / c.group();
    }

    /// Bytes of one encoded row of `cols` values.
    pub fn rowBytes(c: Codec, cols: usize) usize {
        return c.payload(cols) + 2 * c.groups(cols);
    }
};

fn toF16(v: f32) f16 {
    const m = std.math.floatMax(f16);
    return @floatCast(std.math.clamp(v, -m, m));
}

fn scaleAt(raw: []const u8, at: usize) f32 {
    return @as(f16, @bitCast(std.mem.readInt(u16, raw[at..][0..2], .little)));
}

fn putScale(out: []u8, at: usize, s: f16) void {
    std.mem.writeInt(u16, out[at..][0..2], @bitCast(s), .little);
}

fn qErr(x: []const f32, s: f32, lo: f32, hi: f32) f32 {
    var e: f32 = 0;
    for (x) |v| {
        const d = std.math.clamp(@round(v / s), lo, hi) * s - v;
        e += d * d;
    }
    return e;
}

fn q8Err(x: []const f32, s: f16) f32 {
    if (s == 0 or !std.math.isFinite(@as(f32, s))) return std.math.inf(f32);
    if (x.len != 32) return qErr(x, s, -128, 127);
    const V = @Vector(32, f32);
    const v: V = x[0..32].*;
    const sv: V = @splat(@as(f32, s));
    const q = std.math.clamp(@round(v / sv), @as(V, @splat(-128)), @as(V, @splat(127)));
    const d = q * sv - v;
    return @reduce(.Add, d * d);
}

/// The f16 scale of least squared error for a q8g32 group of absmax am: a grid over
/// 0.80..1.04 x am/127, then least-squares steps, then the f16 neighbours.
fn q8Scale(xs: []const f32, am: f32) f16 {
    var best: f16 = 0;
    var best_e = std.math.inf(f32);
    for (0..49) |k| {
        const s = toF16(am / 127 * (0.8 + 0.005 * @as(f32, @floatFromInt(k))));
        const e = q8Err(xs, s);
        if (e < best_e) {
            best_e = e;
            best = s;
        }
    }
    if (best == 0) return 0;
    for (0..4) |_| { // s = <x,q>/<q,q> for the current levels
        const sf: f32 = best;
        var xq: f32 = 0;
        var qq: f32 = 0;
        for (xs) |v| {
            const q = std.math.clamp(@round(v / sf), -128, 127);
            xq += v * q;
            qq += q * q;
        }
        const s = toF16(xq / qq);
        const e = q8Err(xs, s);
        if (!(e < best_e)) break;
        best = s;
        best_e = e;
    }
    const bits: i32 = @as(u16, @bitCast(best));
    var d: i32 = -4;
    while (d <= 4) : (d += 1) {
        const s: f16 = @bitCast(@as(u16, @intCast(std.math.clamp(bits + d, 1, 0x7bff))));
        const e = q8Err(xs, s);
        if (e < best_e) {
            best_e = e;
            best = s;
        }
    }
    return best;
}

/// Encode one row (x.len values) into out (rowBytes(x.len) bytes).
pub fn encodeRow(c: Codec, x: []const f32, out: []u8) void {
    std.debug.assert(out.len == c.rowBytes(x.len));
    const p = c.payload(x.len);
    @memset(out, 0);
    var g: usize = 0;
    while (g * c.group() < x.len) : (g += 1) {
        const lo = g * c.group();
        const xs = x[lo..@min(x.len, lo + c.group())];
        var m: f32 = 0; // the value of largest magnitude, signed
        for (xs) |v| if (@abs(v) > @abs(m)) {
            m = v;
        };
        switch (c) {
            .q8g128 => {
                const s = toF16(@abs(m) / 127);
                putScale(out, p + 2 * g, s);
                if (s == 0) continue;
                const sf: f32 = s;
                for (xs, lo..) |v, i| out[i] = @bitCast(@as(i8, @intFromFloat(std.math.clamp(@round(v / sf), -127, 127))));
            },
            .q8g32 => {
                const best = q8Scale(xs, @abs(m));
                putScale(out, p + 2 * g, best);
                if (best == 0) continue;
                const sf: f32 = best;
                for (xs, lo..) |v, i| out[i] = @bitCast(@as(i8, @intFromFloat(std.math.clamp(@round(v / sf), -128, 127))));
            },
            .q4g32 => {
                // largest value at level -8, scaled by 0.70..1.10; keep the best f16 scale
                var best: f16 = 0;
                var best_e = std.math.inf(f32);
                for (0..21) |k| {
                    const s = toF16(m * (0.7 + 0.02 * @as(f32, @floatFromInt(k))) / -8);
                    if (s == 0) continue;
                    const e = qErr(xs, s, -8, 7);
                    if (e < best_e) {
                        best_e = e;
                        best = s;
                    }
                }
                putScale(out, p + 2 * g, best);
                if (best == 0) {
                    for (lo..lo + xs.len) |i| out[i / 2] |= @as(u8, 8) << @intCast(4 * (i & 1));
                    continue;
                }
                const sf: f32 = best;
                for (xs, lo..) |v, i| {
                    const n: u8 = @intFromFloat(std.math.clamp(@round(v / sf), -8, 7) + 8);
                    out[i / 2] |= n << @intCast(4 * (i & 1));
                }
            },
        }
    }
}

/// Reference decode of one row into out (out.len values).
pub fn decodeRowScalar(c: Codec, raw: []const u8, out: []f32) void {
    std.debug.assert(raw.len == c.rowBytes(out.len));
    const p = c.payload(out.len);
    for (out, 0..) |*o, i| o.* = valueAt(c, raw, p, i);
}

fn valueAt(c: Codec, raw: []const u8, p: usize, i: usize) f32 {
    const q: i8 = switch (c) {
        .q8g128, .q8g32 => @bitCast(raw[i]),
        .q4g32 => @as(i8, @intCast((raw[i / 2] >> @intCast(4 * (i & 1))) & 15)) - 8,
    };
    return scaleAt(raw, p + 2 * (i / c.group())) * @as(f32, @floatFromInt(q));
}

/// Decode one row into out (out.len values): 16 or 32 values at a time, the tail scalar.
pub fn decodeRow(c: Codec, raw: []const u8, out: []f32) void {
    std.debug.assert(raw.len == c.rowBytes(out.len));
    const p = c.payload(out.len);
    var i: usize = 0;
    switch (c) {
        .q8g128, .q8g32 => while (i + 16 <= out.len) : (i += 16) {
            const s: @Vector(16, f32) = @splat(scaleAt(raw, p + 2 * (i / c.group())));
            const q: @Vector(16, i8) = @bitCast(raw[i..][0..16].*);
            out[i..][0..16].* = @as(@Vector(16, f32), @floatFromInt(q)) * s;
        },
        .q4g32 => while (i + 32 <= out.len) : (i += 32) {
            const s: @Vector(32, f32) = @splat(scaleAt(raw, p + 2 * (i / 32)));
            const b: @Vector(16, u8) = raw[i / 2 ..][0..16].*;
            const lo = b & @as(@Vector(16, u8), @splat(15));
            const hi = b >> @splat(4);
            const mask = comptime blk: {
                var m: [32]i32 = undefined;
                for (0..16) |k| {
                    m[2 * k] = k;
                    m[2 * k + 1] = ~@as(i32, k);
                }
                break :blk m;
            };
            const n: @Vector(32, u8) = @shuffle(u8, lo, hi, mask);
            const v = @as(@Vector(32, f32), @floatFromInt(n)) - @as(@Vector(32, f32), @splat(8));
            out[i..][0..32].* = v * s;
        },
    }
    for (out[i..], i..) |*o, k| o.* = valueAt(c, raw, p, k);
}

/// Encode rows of bf16 (src: rows*cols*2 bytes) into out (rows*rowBytes(cols)); scratch: cols f32.
pub fn encodeBf16Rows(c: Codec, cols: usize, src: []const u8, scratch: []f32, out: []u8) void {
    const rows = src.len / (2 * cols);
    const rb = c.rowBytes(cols);
    std.debug.assert(src.len == rows * cols * 2 and out.len == rows * rb and scratch.len == cols);
    for (0..rows) |r| {
        const row = src[r * cols * 2 ..][0 .. cols * 2];
        for (scratch, 0..) |*v, k| v.* = @bitCast(@as(u32, std.mem.readInt(u16, row[2 * k ..][0..2], .little)) << 16);
        encodeRow(c, scratch, out[r * rb ..][0..rb]);
    }
}

/// A hot row: kept exact in a table's side rows (BF16). Its encoded row holds the side
/// row's index in its first 4 bytes and 0xffff (an f16 NaN, never a scale) as first scale.
pub fn markHot(c: Codec, cols: usize, idx: u32, out: []u8) void {
    const p = c.payload(cols);
    std.debug.assert(p >= 4 and out.len == c.rowBytes(cols));
    @memset(out, 0);
    std.mem.writeInt(u32, out[0..4], idx, .little);
    std.mem.writeInt(u16, out[p..][0..2], 0xffff, .little);
}

/// The side row index of a marked row, else null.
pub fn hotIndex(c: Codec, cols: usize, raw: []const u8) ?u32 {
    const p = c.payload(cols);
    if (p < 4 or std.mem.readInt(u16, raw[p..][0..2], .little) != 0xffff) return null;
    return std.mem.readInt(u32, raw[0..4], .little);
}

/// An encoded table, rows x cols: a Mat for row codecs. Only the rows asked for are read.
pub const Table = struct {
    codec: Codec,
    rows: usize,
    cols: usize,
    data: []const u8,
    hot: []const u8 = &.{}, // side rows of marked rows, BF16 (shared by a file's shards)
    uncached: bool = false, // data and hot lie in VRAM the CPU maps (ple_vram.zig): copyUncached
    hot_id: u64 = 0, // ple_hot.hash of the hot row ids (the file header's hot_hash)

    pub fn init(codec: Codec, rows: usize, cols: usize, data: []const u8) error{BadTable}!Table {
        if (cols == 0 or data.len != rows * codec.rowBytes(cols)) return error.BadTable;
        return .{ .codec = codec, .rows = rows, .cols = cols, .data = data };
    }

    pub fn rowRaw(t: Table, r: usize) []const u8 {
        std.debug.assert(r < t.rows);
        const rb = t.codec.rowBytes(t.cols);
        return t.data[r * rb ..][0..rb];
    }

    pub fn row(t: Table, r: usize, out: []f32) void {
        std.debug.assert(out.len == t.cols);
        t.decode(t.rowRaw(r), out);
    }

    /// The side row a stored row points to, if it is hot.
    pub fn hotRow(t: Table, raw: []const u8) ?[]const u8 {
        if (t.hot.len == 0) return null;
        const i = hotIndex(t.codec, t.cols, raw) orelse return null;
        const rb = 2 * t.cols;
        return if ((@as(usize, i) + 1) * rb <= t.hot.len) t.hot[i * rb ..][0..rb] else null;
    }

    /// Decode a stored row (rowRaw's bytes, or a copy) into out.
    pub fn decode(t: Table, raw: []const u8, out: []f32) void {
        const h = t.hotRow(raw) orelse return decodeRow(t.codec, raw, out);
        var buf: [4096]u8 align(16) = undefined;
        const b = if (t.uncached and h.len <= buf.len) blk: {
            copyUncached(buf[0..h.len], h);
            break :blk buf[0..h.len];
        } else h;
        for (out, 0..) |*o, k| o.* = @bitCast(@as(u32, std.mem.readInt(u16, b[2 * k ..][0..2], .little)) << 16);
    }

    /// Start reading row r in now (it is needed soon).
    pub fn willNeed(t: Table, r: usize) void {
        advise(t.rowRaw(r), .willneed);
    }

    /// Rows are read from scattered places: no readahead.
    pub fn randomAccess(t: Table) void {
        advise(t.data, .random);
    }
};

/// Copy from memory the CPU does not cache (mapped VRAM) with streaming loads, which take a
/// whole line at once where plain ones fetch it again for every load.
pub fn copyUncached(dst: []u8, src: []const u8) void {
    const cpu = @import("builtin").cpu;
    const max = 4096;
    if (comptime !(cpu.arch == .x86_64 and cpu.has(.x86, .avx2))) return @memcpy(dst, src);
    if (src.len > max) return @memcpy(dst, src);
    var line: [max + 128]u8 align(32) = undefined;
    const lo = @intFromPtr(src.ptr) & ~@as(usize, 63); // (the rest of a line is mapped too)
    const n = @intFromPtr(src.ptr) + src.len - lo;
    var i: usize = 0;
    while (i < n) : (i += 32) {
        const v = asm ("vmovntdqa (%[p]), %[v]"
            : [v] "=x" (-> @Vector(32, u8)),
            : [p] "r" (lo + i),
            : .{ .memory = true });
        line[i..][0..32].* = v;
    }
    @memcpy(dst, line[@intFromPtr(src.ptr) - lo ..][0..src.len]);
}

test "copyUncached: any start and length" {
    var a: [4096 + 256]u8 align(64) = undefined;
    for (&a, 0..) |*x, i| x.* = @truncate(i *% 31 +% i / 256);
    var o: [4096]u8 = undefined;
    for ([_]usize{ 0, 1, 31, 32, 63, 64, 72 }) |at| for ([_]usize{ 0, 1, 63, 64, 72, 256, 4096 }) |n| {
        copyUncached(o[0..n], a[at..][0..n]);
        try std.testing.expectEqualSlices(u8, a[at..][0..n], o[0..n]);
    };
}

fn advise(bytes: []const u8, how: enum { willneed, random }) void {
    if (@import("builtin").os.tag != .linux or bytes.len == 0) return;
    const page = std.heap.pageSize();
    const start = @intFromPtr(bytes.ptr) & ~(page - 1);
    const len = @intFromPtr(bytes.ptr) + bytes.len - start;
    const adv: u32 = switch (how) {
        .willneed => vmem.MADV.WILLNEED,
        .random => vmem.MADV.RANDOM,
    };
    vmem.madvise(@ptrFromInt(start), len, adv) catch {};
}

/// Relative RMS error of encoding then decoding rows (x: rows*cols values).
pub fn relRms(gpa: std.mem.Allocator, c: Codec, cols: usize, x: []const f32) !f64 {
    const enc = try gpa.alloc(u8, c.rowBytes(cols));
    defer gpa.free(enc);
    const dec = try gpa.alloc(f32, cols);
    defer gpa.free(dec);
    var num: f64 = 0;
    var den: f64 = 0;
    for (0..x.len / cols) |r| {
        const row = x[r * cols ..][0..cols];
        encodeRow(c, row, enc);
        decodeRow(c, enc, dec);
        for (row, dec) |a, b| {
            num += (@as(f64, b) - a) * (@as(f64, b) - a);
            den += @as(f64, a) * a;
        }
    }
    return @sqrt(num / den);
}

test {
    _ = @import("rowq_test.zig");
}
