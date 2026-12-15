//! NVFP4: E2M1 values, one E4M3 scale per 16 values, one f32 second-level scale.
//! Assumptions (not checked against the official runtime):
//! - blocks run along head_dim, 16 contiguous values each;
//! - value i is in byte i/2, the even index in the low nibble;
//! - the second-level scale g is per row (one K or V head row per token),
//!   g = amax/(6*448), so block scales use the full E4M3 range. Encode
//!   takes g, so a calibrated per-tensor scale can replace it later;
//! - values are quantized against the decoded block scale; E2M1 rounds to
//!   nearest even and saturates at 6; it has no NaN, so NaN encodes as +0;
//! - the row amax ignores NaN and inf; a block amax ignores NaN, so inf
//!   saturates its block scale to 448 and itself to +-6 (+-amax of the row).
const std = @import("std");
const fp8 = @import("fp8.zig");

pub const blk = 16;
pub const head_dim = 256;

const mag = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };

pub fn e2m1Decode(c: u4) f32 {
    const v = mag[c & 7];
    return if (c & 8 != 0) -v else v;
}

pub fn e2m1Encode(x: f32) u4 {
    if (std.math.isNan(x)) return 0;
    const s: u4 = if (std.math.signbit(x)) 8 else 0;
    const a = @abs(x);
    // ties go to the even code (even mantissa)
    const m: u4 = if (a <= 0.25) 0 else if (a < 0.75) 1 else if (a <= 1.25) 2 else if (a < 1.75) 3 else if (a <= 2.5) 4 else if (a < 3.5) 5 else if (a <= 5) 6 else 7;
    return s | m;
}

/// Max |x| skipping NaN, and inf too unless keep_inf.
fn amax(x: []const f32, keep_inf: bool) f32 {
    var m: f32 = 0;
    for (x) |v| {
        if (!std.math.isNan(v) and (keep_inf or !std.math.isInf(v))) m = @max(m, @abs(v));
    }
    return m;
}

/// Default second-level scale for a row.
pub fn rowScale(x: []const f32) f32 {
    return amax(x, false) / (6 * fp8.max);
}

/// x.len % 16 == 0; q gets x.len/2 bytes, s gets x.len/16 scales.
pub fn encode(x: []const f32, g: f32, q: []u8, s: []u8) void {
    std.debug.assert(x.len % blk == 0 and q.len == x.len / 2 and s.len == x.len / blk);
    for (s, 0..) |*sb, b| {
        const xs = x[b * blk ..][0..blk];
        sb.* = if (g > 0) fp8.encode(amax(xs, true) / (6 * g)) else 0;
        const ds = fp8.decode(sb.*) * g;
        for (0..blk / 2) |j| {
            const lo: u8 = if (ds > 0) e2m1Encode(xs[2 * j] / ds) else 0;
            const hi: u8 = if (ds > 0) e2m1Encode(xs[2 * j + 1] / ds) else 0;
            q[b * blk / 2 + j] = lo | hi << 4;
        }
    }
}

pub fn decode(q: []const u8, s: []const u8, g: f32, out: []f32) void {
    std.debug.assert(out.len == q.len * 2 and s.len == out.len / blk);
    for (out, 0..) |*o, i| {
        const c: u4 = @truncate(q[i / 2] >> @intCast(4 * (i & 1)));
        o.* = e2m1Decode(c) * (fp8.decode(s[i / blk]) * g);
    }
}

/// One encoded K or V head row.
pub const Row = struct {
    q: [head_dim / 2]u8,
    s: [head_dim / blk]u8,
    g: f32,

    pub fn encodeF32(r: *Row, x: *const [head_dim]f32) void {
        r.g = rowScale(x);
        encode(x, r.g, &r.q, &r.s);
    }

    /// BF16 input, as AttnState stores K/V today.
    pub fn encodeBf16(r: *Row, x: *const [head_dim]u16) void {
        var f: [head_dim]f32 = undefined;
        for (&f, x) |*d, h| d.* = @bitCast(@as(u32, h) << 16);
        r.encodeF32(&f);
    }

    pub fn decodeF32(r: *const Row, out: *[head_dim]f32) void {
        decode(&r.q, &r.s, r.g, out);
    }
};

/// Bytes of an encoded row of `dim` values (dim % 16 == 0): codes, block scales, then g as
/// a little-endian f32. At dim 256 that is Row's 148 bytes, in Row's field order.
pub fn rowBytes(dim: usize) usize {
    return dim / 2 + dim / blk + 4;
}

pub fn encodeRow(x: []const f32, out: []u8) void {
    const n = x.len;
    std.debug.assert(out.len == rowBytes(n));
    const g = rowScale(x);
    encode(x, g, out[0 .. n / 2], out[n / 2 ..][0 .. n / blk]);
    std.mem.writeInt(u32, out[n / 2 + n / blk ..][0..4], @bitCast(g), .little);
}

fn rowG(row: []const u8) f32 {
    return @bitCast(std.mem.readInt(u32, row[row.len - 4 ..][0..4], .little));
}

pub fn decodeRow(row: []const u8, out: []f32) void {
    const n = out.len;
    decode(row[0 .. n / 2], row[n / 2 ..][0 .. n / blk], rowG(row), out);
}

pub const V16 = @Vector(16, f32);

const U16 = @Vector(16, u32);

/// The 16 E2M1 values of one block, unscaled: e2m1Decode's values built as f32 bits in
/// SIMD lanes (exponent e = m >> 1, mantissa bit m & 1; e = 0 is 0 or 0.5), not one by one.
pub fn block(q: *const [blk / 2]u8) V16 {
    const b: @Vector(8, u8) = q.*;
    const lo = b & @as(@Vector(8, u8), @splat(15));
    const hi = b >> @as(@Vector(8, u3), @splat(4));
    const c: @Vector(16, u8) = @shuffle(u8, lo, hi, [16]i32{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 });
    const u: U16 = c;
    const m = u & @as(U16, @splat(7));
    const e = m >> @as(@Vector(16, u5), @splat(1));
    const mb = m & @as(U16, @splat(1));
    const norm = ((e + @as(U16, @splat(126))) << @as(@Vector(16, u5), @splat(23))) | (mb << @as(@Vector(16, u5), @splat(22)));
    const sub = mb * @as(U16, @splat(126 << 23));
    const sign = (u & @as(U16, @splat(8))) << @as(@Vector(16, u5), @splat(28));
    return @bitCast(@select(u32, e > @as(U16, @splat(0)), norm, sub) | sign);
}

test "block decodes every byte as e2m1Decode does, signed zeros included" {
    for (0..256) |x| {
        const q: [8]u8 = @splat(@intCast(x));
        const v: [16]f32 = block(&q);
        for (0..8) |j| {
            try t.expectEqual(@as(u32, @bitCast(e2m1Decode(@truncate(x)))), @as(u32, @bitCast(v[2 * j])));
            try t.expectEqual(@as(u32, @bitCast(e2m1Decode(@truncate(x >> 4)))), @as(u32, @bitCast(v[2 * j + 1])));
        }
    }
}

/// a . decodeRow(row) without decoding the row to memory.
pub fn dotRow(a: []const f32, row: []const u8) f32 {
    const n = a.len;
    const s = row[n / 2 ..][0 .. n / blk];
    var acc: V16 = @splat(0); // one reduce a row, not one a block
    for (s, 0..) |sb, b| {
        const p = @as(V16, a[b * blk ..][0..blk].*) * block(row[b * blk / 2 ..][0 .. blk / 2]);
        acc += p * @as(V16, @splat(fp8.decode(sb)));
    }
    return @reduce(.Add, acc) * rowG(row);
}

/// y += w * decodeRow(row).
pub fn axpyRow(w: f32, row: []const u8, y: []f32) void {
    const n = y.len;
    const s = row[n / 2 ..][0 .. n / blk];
    const wg = w * rowG(row);
    for (s, 0..) |sb, b| {
        const ws: V16 = @splat(wg * fp8.decode(sb));
        const yb = y[b * blk ..][0..blk];
        yb.* = @as(V16, yb.*) + ws * block(row[b * blk / 2 ..][0 .. blk / 2]);
    }
}

/// Bytes per token per layer for K+V, split by part.
pub const Size = struct {
    values: usize,
    block_scales: usize,
    row_scales: usize,
    bf16: usize,

    pub fn total(z: Size) usize {
        return z.values + z.block_scales + z.row_scales;
    }

    pub fn bitsPerValue(z: Size) f64 {
        const n: f64 = @floatFromInt(z.bf16 / 2);
        return @as(f64, @floatFromInt(z.total() * 8)) / n;
    }
};

pub fn kvSize(dim: usize, kv_heads: usize) Size {
    const n = 2 * kv_heads * dim; // K and V
    return .{ .values = n / 2, .block_scales = n / blk, .row_scales = 2 * kv_heads * 4, .bf16 = n * 2 };
}

const t = std.testing;

test "kv size: head_dim 256, 2 heads" {
    const z = kvSize(head_dim, 2);
    std.debug.print("nvfp4 kv B/token/layer: values {d} + block scales {d} + row scales {d} = {d} ({d:.3} bit/value) vs bf16 {d}\n", .{ z.values, z.block_scales, z.row_scales, z.total(), z.bitsPerValue(), z.bf16 });
    try t.expectEqual(@as(usize, 512), z.values);
    try t.expectEqual(@as(usize, 64), z.block_scales);
    try t.expectEqual(@as(usize, 16), z.row_scales);
    try t.expectEqual(@as(usize, 592), z.total());
    try t.expectEqual(@as(usize, 2048), z.bf16);
    try t.expectEqual(@as(f64, 4.625), z.bitsPerValue());
    try t.expectEqual(@as(usize, 4 * @sizeOf(Row)), z.total());
}

test "e2m1 all 16 codes round trip, signed zero" {
    for (0..16) |i| {
        const c: u4 = @intCast(i);
        try t.expectEqual(c, e2m1Encode(e2m1Decode(c)));
    }
    try t.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(e2m1Decode(8))));
    try t.expectEqual(@as(u4, 8), e2m1Encode(-@as(f32, 0)));
    try t.expectEqual(@as(u4, 8), e2m1Encode(-0.2)); // rounds to -0
    try t.expectEqual(@as(f32, -6), e2m1Decode(15));
}

test "e2m1 midpoints round to even, neighbours to nearest; saturation; NaN" {
    for (0..7) |i| {
        const lo: u4 = @intCast(i);
        const mid = (mag[i] + mag[i + 1]) / 2;
        const even: u4 = if (lo & 1 == 0) lo else lo + 1;
        try t.expectEqual(even, e2m1Encode(mid));
        try t.expectEqual(even | 8, e2m1Encode(-mid));
        try t.expectEqual(lo, e2m1Encode(std.math.nextAfter(f32, mid, 0)));
        try t.expectEqual(lo + 1, e2m1Encode(std.math.nextAfter(f32, mid, 100)));
    }
    for ([_]f32{ 6.5, 100, std.math.inf(f32) }) |v| {
        try t.expectEqual(@as(u4, 7), e2m1Encode(v));
        try t.expectEqual(@as(u4, 15), e2m1Encode(-v));
    }
    try t.expectEqual(@as(u4, 0), e2m1Encode(std.math.nan(f32)));
}

test "nvfp4 exact block, packing order, subnormal block scale" {
    var x: [32]f32 = undefined;
    for (0..16) |i| x[i] = e2m1Decode(@intCast(i)); // block 0: amax 6, scale 1.0
    for (0..16) |i| x[16 + i] = e2m1Decode(@intCast(i)) * 0x1p-8; // scale 2^-8: subnormal E4M3
    var q: [16]u8 = undefined;
    var s: [2]u8 = undefined;
    encode(&x, 1.0, &q, &s);
    try t.expectEqual(@as(u8, 0x38), s[0]);
    try t.expectEqual(@as(u8, 0x02), s[1]);
    try t.expectEqual(@as(u8, 0x10), q[0]); // codes 0 (low), 1 (high)
    var y: [32]f32 = undefined;
    decode(&q, &s, 1.0, &y);
    for (x, y) |a, b| try t.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
}

test "nvfp4 zero row, underflowing block beside a huge one, non-finite" {
    var r: Row = undefined;
    var x: [head_dim]f32 = @splat(0);
    var y: [head_dim]f32 = undefined;
    r.encodeF32(&x);
    r.decodeF32(&y);
    try t.expectEqual(@as(f32, 0), r.g);
    for (y) |v| try t.expectEqual(@as(f32, 0), v);

    x[0] = 1e4;
    for (16..32) |i| x[i] = 1e-6; // block scale underflows E4M3 -> 0
    x[40] = std.math.inf(f32);
    x[41] = std.math.nan(f32);
    r.encodeF32(&x);
    r.decodeF32(&y);
    try t.expectApproxEqRel(@as(f32, 1e4), y[0], 1e-6);
    for (16..32) |i| try t.expectEqual(@as(f32, 0), y[i]);
    try t.expect(std.math.isFinite(y[40]) and y[40] > 0);
    try t.expectEqual(@as(f32, 0), y[41]);
}

test "nvfp4 gaussian rows: relative RMS error" {
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const rnd = prng.random();
    var se: f64 = 0;
    var sx: f64 = 0;
    for (0..256) |_| {
        var x: [head_dim]f32 = undefined;
        for (&x) |*v| v.* = rnd.floatNorm(f32);
        var r: Row = undefined;
        var y: [head_dim]f32 = undefined;
        r.encodeF32(&x);
        r.decodeF32(&y);
        for (x, y) |a, b| {
            se += (a - b) * (a - b);
            sx += a * a;
        }
    }
    const rel = @sqrt(se / sx);
    std.debug.print("nvfp4 gaussian rel rms err {d:.4}\n", .{rel});
    try t.expect(rel > 0.07 and rel < 0.13);
}

test "nvfp4 encode is deterministic and writes every byte" {
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    var x: [head_dim]f32 = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32) * 3;
    var a: Row = undefined;
    var b: Row = undefined;
    @memset(std.mem.asBytes(&a), 0x00);
    @memset(std.mem.asBytes(&b), 0xFF);
    a.encodeF32(&x);
    b.encodeF32(&x);
    try t.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
}

test "nvfp4 bf16 input matches f32 input" {
    var h: [head_dim]u16 = undefined;
    var x: [head_dim]f32 = undefined;
    for (&h, &x, 0..) |*d, *f, i| {
        d.* = @intCast(0x3F00 + (i * 37) % 0x200); // 0.5 .. ~2, some negative below
        if (i % 3 == 0) d.* |= 0x8000;
        f.* = @bitCast(@as(u32, d.*) << 16);
    }
    var a: Row = undefined;
    var b: Row = undefined;
    a.encodeBf16(&h);
    b.encodeF32(&x);
    try t.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
}

test "encodeRow is Row's bytes at 256; dotRow and axpyRow match decodeRow at 32" {
    var prng = std.Random.DefaultPrng.init(11);
    const rnd = prng.random();
    var x: [head_dim]f32 = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32);
    var r: Row = undefined;
    r.encodeF32(&x);
    var b: [148]u8 = undefined;
    try t.expectEqual(b.len, rowBytes(head_dim));
    encodeRow(&x, &b);
    try t.expectEqualSlices(u8, &r.q, b[0..128]);
    try t.expectEqualSlices(u8, &r.s, b[128..144]);
    try t.expectEqual(r.g, rowG(&b));

    var row: [22]u8 = undefined;
    try t.expectEqual(row.len, rowBytes(32));
    encodeRow(x[0..32], &row);
    var d: [32]f32 = undefined;
    decodeRow(&row, &d);
    const a = x[32..64];
    var want: f32 = 0;
    for (a, d) |p, q| want += p * q;
    try t.expectApproxEqRel(want, dotRow(a, &row), 1e-5);
    var y: [32]f32 = @splat(1);
    axpyRow(0.5, &row, &y);
    for (y, d) |got, q| try t.expectApproxEqAbs(1 + 0.5 * q, got, 1e-6);
}
