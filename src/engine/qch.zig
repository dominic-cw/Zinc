//! Quantization correction head (docs/37): x += B act(A n(x)) on the lm_head's input,
//! n(x) = x / rms(x), trained by zn qch-train so the quantized model's logits follow BF16's.
//! File `<experts>.qch`: Header, A f32 [r][H], B f32 [H][r].
const std = @import("std");
const silu = @import("math.zig").silu;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

pub const Header = extern struct {
    magic: [4]u8 = "ZQCH".*,
    version: u32 = 1,
    hidden: u32,
    rank: u32,
    act: u32, // 1: SiLU between A and B
    _pad: u32 = 0,
    experts_fp: u64, // the experts file it was trained beside (0: any)
};

pub const Qch = struct {
    H: usize,
    r: usize,
    act: bool,
    a: []const f32,
    b: []const f32,

    pub fn applyOne(q: *const Qch, x: []f32) void {
        q.applyRows(1, x);
    }

    /// apply with scratch on the stack, chunked so any H + r fits.
    pub fn applyRows(q: *const Qch, n: usize, x: []f32) void {
        if (q.H + q.r <= 8192) {
            var buf: [8192]f32 = undefined;
            q.apply(n, x, buf[0 .. q.H + q.r]);
            return;
        }
        const buf = std.heap.page_allocator.alloc(f32, q.H + q.r) catch unreachable; // a wide head's scratch is mandatory
        defer std.heap.page_allocator.free(buf);
        var off: usize = 0;
        while (off < n) : (off += 1) q.apply(1, x[off * q.H ..][0..q.H], buf);
    }

    /// x += B act(A n(x)) for each of the n rows of x ([n][H]); scratch holds H + r floats.
    pub fn apply(q: *const Qch, n: usize, x: []f32, scratch: []f32) void {
        const nx = scratch[0..q.H];
        const s = scratch[q.H..][0..q.r];
        for (0..n) |i| {
            const xi = x[i * q.H ..][0..q.H];
            var ss: f32 = 0;
            for (xi) |v| ss += v * v;
            const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(q.H)) + 1e-6);
            for (xi, nx) |v, *o| o.* = v * inv;
            for (s, 0..) |*o, k| {
                const d = dot(q.a[k * q.H ..][0..q.H], nx);
                o.* = if (q.act) silu(d) else d;
            }
            for (xi, 0..) |*o, j| o.* += dot(q.b[j * q.r ..][0..q.r], s);
        }
    }
};

fn dot(a: []const f32, b: []const f32) f32 {
    const V = @Vector(16, f32);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) acc += @as(V, a[i..][0..16].*) * @as(V, b[i..][0..16].*);
    var s = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

/// The head in `bytes` (kept, not copied) if it is one for this hidden size and experts file.
pub fn parse(bytes: []align(4) const u8, hidden: usize, experts_fp: ?u64) !Qch {
    if (bytes.len < @sizeOf(Header)) return error.BadQch;
    const h = std.mem.bytesToValue(Header, bytes[0..@sizeOf(Header)]);
    if (!std.mem.eql(u8, &h.magic, "ZQCH") or h.version != 1 or h.hidden != hidden or h.rank == 0 or h.act > 1) return error.BadQch;
    if (h.experts_fp != 0 and experts_fp != null and h.experts_fp != experts_fp.?) return error.QchOtherExperts;
    const n = 2 * @as(usize, h.rank) * hidden;
    if (bytes.len != @sizeOf(Header) + n * 4) return error.BadQch;
    const f: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, bytes[@sizeOf(Header)..]));
    return .{ .H = hidden, .r = h.rank, .act = h.act == 1, .a = f[0 .. n / 2], .b = f[n / 2 ..] };
}

/// The file bytes for A, B.
pub fn encode(gpa: std.mem.Allocator, hidden: usize, rank: usize, act: bool, experts_fp: u64, a: []const f32, b: []const f32) ![]align(4) u8 {
    const h: Header = .{ .hidden = @intCast(hidden), .rank = @intCast(rank), .act = @intFromBool(act), .experts_fp = experts_fp };
    const out = try gpa.alignedAlloc(u8, .@"4", @sizeOf(Header) + (a.len + b.len) * 4);
    @memcpy(out[0..@sizeOf(Header)], std.mem.asBytes(&h));
    @memcpy(out[@sizeOf(Header)..][0 .. a.len * 4], std.mem.sliceAsBytes(a));
    @memcpy(out[@sizeOf(Header) + a.len * 4 ..], std.mem.sliceAsBytes(b));
    return out;
}

/// An experts file's identity for Header.experts_fp: its size and first and last 64 KiB.
pub fn filePrint(b: []const u8) u64 {
    var h = std.hash.Wyhash.init(b.len);
    h.update(b[0..@min(b.len, 1 << 16)]);
    h.update(b[b.len - @min(b.len, 1 << 16) ..]);
    return h.final() | 1;
}

/// Per-forward: ZINC_QCH=0 turns a loaded head off. Read at every apply site, never
/// cached, so kld paired mode can flip it between candidates. Tests never set it
/// (the probe tests that do compare against a no-head run in the same process).
pub fn enabled() bool {
    const v = std.c.getenv("ZINC_QCH") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

test "enabled reads ZINC_QCH per call" {
    _ = unsetenv("ZINC_QCH");
    try std.testing.expect(enabled());
    _ = setenv("ZINC_QCH", "0", 1);
    defer _ = unsetenv("ZINC_QCH");
    try std.testing.expect(!enabled());
    _ = setenv("ZINC_QCH", "1", 1);
    try std.testing.expect(enabled());
}
