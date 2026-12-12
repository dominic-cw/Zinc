//! VRAM the decode attention mirror (attn_dev.zig) takes, and what to mirror in a budget.
const std = @import("std");
const nvfp4 = @import("../kv/nvfp4.zig");
const int8kv = @import("../kv/int8kv.zig");
const fp8 = @import("../kv/fp8.zig");

/// What the mirror holds: the KV codec, index keys in FP8 or f32.
pub const Shape = struct {
    nkv: usize,
    hd: usize,
    D: usize,
    gsz: usize,
    nv4: bool = false,
    i8: bool = false,
    f8: bool = false,

    /// Bytes of a token's K (or V) row, every KV head.
    pub fn kvRow(s: Shape) usize {
        return if (s.i8) s.nkv * int8kv.rowBytes(s.hd) else if (s.nv4) s.nkv * nvfp4.rowBytes(s.hd) else s.nkv * s.hd * 2;
    }

    /// Bytes of a group's index key.
    pub fn keyRow(s: Shape) usize {
        return if (s.f8) fp8.rowBytes(s.D) else s.D * 4;
    }

    /// VRAM of a mirror of cap tokens over `layers` layers (scores shared).
    pub fn bytes(s: Shape, layers: usize, cap: usize) usize {
        const ng = cap / s.gsz;
        return layers * (2 * cap * s.kvRow() + ng * s.keyRow() + s.D * 4) + ng * 4;
    }

    /// The most tokens `layers` layers fit in budget bytes.
    pub fn maxTokens(s: Shape, layers: usize, budget: usize) usize {
        const per = @as(f64, @floatFromInt(layers * 2 * s.kvRow())) + @as(f64, @floatFromInt(layers * s.keyRow() + 4)) / @as(f64, @floatFromInt(s.gsz));
        const fixed = layers * s.D * 4;
        if (budget <= fixed) return 0;
        return @intFromFloat(@as(f64, @floatFromInt(budget - fixed)) / per);
    }
};

/// layers: mirrored whole; keys: of the rest, those with only their index keys mirrored (the
/// GPU picks their groups, the CPU attends); f8: the keys in FP8 (f32 did not fit).
pub const Plan = struct { cap: usize, layers: usize, keys: usize = 0, f8: bool = false };

/// VRAM of `layers` layers' keys alone at cap tokens (scores shared).
pub fn keysBytes(s: Shape, layers: usize, cap: usize) usize {
    return layers * ((cap / s.gsz) * s.keyRow() + s.D * 4) + cap / s.gsz * 4;
}

/// plan, or when not every layer fits whole, index keys for as many layers as fit (the
/// GPU picks their groups, the CPU attends) and whole layers in what is left, whichever
/// costs less (estimate below). Keys in the shape's format: FP8 only when asked for.
pub fn planKeys(s: Shape, layers: usize, n: usize, more: usize, room: usize, min_room: usize, budget: usize) Plan {
    const p = plan(s, layers, n, more, room, min_room, budget);
    if (p.layers == layers or layers == 0) return p;
    const a = 8 * s.gsz;
    var best = p;
    var best_ms = cost(p, layers, n);
    for ([_]usize{ room, @min(room, min_room) }) |rm| {
        const cap = std.mem.alignForward(usize, n + more + rm, a);
        var kl = layers;
        while (kl > 0 and keysBytes(s, kl, cap) > budget) kl -= 1;
        if (kl == 0) continue;
        const full = @min(kl, (budget - keysBytes(s, kl, cap)) / (2 * cap * s.kvRow()));
        const q: Plan = .{ .cap = cap, .layers = full, .keys = kl - full, .f8 = s.f8 };
        const ms = cost(q, layers, n);
        if (ms < best_ms) {
            best = q;
            best_ms = ms;
        }
    }
    return best;
}

/// Decode ms a token the plan's partial layers add (zn bench long, a 3070 Ti): a keys-only
/// layer's pick and CPU attend ~0.6; a CPU layer's attend 0.34 plus its scan and top-k,
/// ~18 ns a group at 16 pool threads. Fewer threads are latency-bound a group, so the scan
/// costs 18*16/threads ns. Whole layers: ~0.
fn cost(q: Plan, layers: usize, n: usize) f64 {
    const cpu: f64 = @floatFromInt(layers - q.layers - q.keys);
    const keys: f64 = @floatFromInt(q.keys);
    const pick: f64 = if (prefer_keys) 0 else 0.6;
    const scan_ns: f64 = 18.0 * 16.0 / @as(f64, @floatFromInt(@max(threads, 1)));
    return keys * pick + cpu * (0.34 + @as(f64, @floatFromInt(n / 4)) * scan_ns * 1e-6);
}

/// Tests: keys-only layers at any length (short contexts would not pay for the pick).
pub var prefer_keys = false;

/// Pool threads scoring CPU layers (attn_dev sets it from the pool; 16: the measured box).
pub var threads: usize = 16;

/// The mirror for n + more tokens in budget bytes: all layers with room to grow (room), then
/// with what room the budget leaves (at least min_room), then the first few layers (0: none).
pub fn plan(s: Shape, layers: usize, n: usize, more: usize, room: usize, min_room: usize, budget: usize) Plan {
    const a = 8 * s.gsz;
    const big = std.mem.alignForward(usize, n + more + room, a);
    if (s.bytes(layers, big) <= budget) return .{ .cap = big, .layers = layers };
    const cap = std.mem.alignForward(usize, n + more + @min(room, min_room), a);
    const most = std.mem.alignBackward(usize, s.maxTokens(layers, budget), a);
    if (most >= cap and s.bytes(layers, most) <= budget) return .{ .cap = most, .layers = layers };
    var l = layers;
    while (l > 0 and s.bytes(l, cap) > budget) l -= 1;
    return .{ .cap = cap, .layers = l };
}

const real: Shape = .{ .nkv = 2, .hd = 256, .D = 128, .gsz = 4 };

test "mirror bytes per token at the real shapes" {
    const bf = real;
    const nv = Shape{ .nkv = 2, .hd = 256, .D = 128, .gsz = 4, .nv4 = true };
    const nf = Shape{ .nkv = 2, .hd = 256, .D = 128, .gsz = 4, .nv4 = true, .f8 = true };
    const i8s = Shape{ .nkv = 2, .hd = 256, .D = 128, .gsz = 4, .i8 = true };
    try std.testing.expectEqual(@as(usize, 1024), bf.kvRow());
    try std.testing.expectEqual(@as(usize, 296), nv.kvRow());
    try std.testing.expectEqual(@as(usize, 576), i8s.kvRow());
    try std.testing.expectEqual(@as(usize, 132), nf.keyRow());
    // a layer at 4096 tokens: K + V + keys (+ tail), the shared scores
    try std.testing.expectEqual(@as(usize, 4096 * 2048 + 1024 * 512 + 512 + 4096), bf.bytes(1, 4096));
    try std.testing.expectEqual(@as(usize, 4096 * 592 + 1024 * 132 + 512 + 4096), nf.bytes(1, 4096));
    try std.testing.expectEqual(@as(usize, 4096 * 1152 + 1024 * 512 + 512 + 4096), i8s.bytes(1, 4096));
}

test "plan: room, then the least room, then fewer layers, then none" {
    const s = real;
    const one = s.bytes(1, 8192);
    var p = plan(s, 10, 4000, 1, 4096, 64, 100 * one);
    try std.testing.expectEqual(Plan{ .cap = 8128, .layers = 10 }, p); // 4000 + 1 + 4096, aligned to 32
    p = plan(s, 10, 4000, 1, 4096, 64, 10 * s.bytes(1, 4096));
    try std.testing.expectEqual(Plan{ .cap = 4096, .layers = 10 }, p);
    p = plan(s, 10, 4000, 1, 4096, 64, 3 * s.bytes(1, 4096) + 10);
    try std.testing.expectEqual(Plan{ .cap = 4096, .layers = 3 }, p);
    p = plan(s, 10, 4000, 1, 4096, 64, 10 * s.bytes(1, 6000)); // part of the room
    try std.testing.expectEqual(Plan{ .cap = 5984, .layers = 10 }, p);
    p = plan(s, 10, 4000, 1, 4096, 64, 1000);
    try std.testing.expectEqual(@as(usize, 0), p.layers);
    // maxTokens agrees with bytes
    const n = s.maxTokens(10, 1 << 30);
    try std.testing.expect(s.bytes(10, n / 4 * 4) <= 1 << 30 and s.bytes(10, n + 8) > 1 << 30);
}

test "planKeys: keys for all layers when the scan costs more than a pick; f32 unless asked" {
    const s = real;
    // all fit whole: plan's answer
    try std.testing.expectEqual(plan(s, 10, 4000, 1, 4096, 64, 1 << 34), planKeys(s, 10, 4000, 1, 4096, 64, 1 << 34));
    // 1M tokens in 1.5 GiB: f32 keys for all 10 (1.25 GiB), no room for a whole layer
    const n = 1 << 20;
    var p = planKeys(s, 10, n, 1, n / 4, 1024, 3 << 29);
    try std.testing.expect(p.layers == 0 and p.keys == 10 and !p.f8 and p.cap >= n + 1);
    try std.testing.expect(keysBytes(s, 10, p.cap) <= 3 << 29);
    // 512 MiB: f32 keys for 3 layers, the rest on the CPU; FP8 only when asked for
    p = planKeys(s, 10, n, 1, n / 4, 1024, 1 << 29);
    try std.testing.expect(p.layers == 0 and p.keys == 3 and !p.f8);
    var s8 = s;
    s8.f8 = true;
    p = planKeys(s8, 10, n, 1, n / 4, 1024, 1 << 29);
    try std.testing.expect(p.keys == 10 and p.f8);
    // 128K in 2 GiB: keys for all and a few whole layers beside them
    p = planKeys(s, 10, 1 << 17, 1, 1 << 15, 1024, 2 << 30);
    try std.testing.expect(p.layers > 0 and p.layers + p.keys == 10 and !p.f8);
    try std.testing.expect(keysBytes(s, 10, p.cap) + p.layers * 2 * p.cap * s.kvRow() <= 2 << 30);
    // 48K in the owner's 0.83 GiB grant: a short scan, so plan's whole layers stay
    const b48: usize = 850 << 20;
    try std.testing.expectEqual(plan(s, 10, 48 << 10, 1, 12 << 10, 1024, b48), planKeys(s, 10, 48 << 10, 1, 12 << 10, 1024, b48));
    // nothing fits
    try std.testing.expectEqual(@as(usize, 0), planKeys(s, 10, n, 1, n / 4, 1024, 1 << 20).keys);
}

test "planKeys prices the scan by pool threads: 4 threads mirror keys at 48K, 16 do not" {
    const s = real;
    const b48: usize = 850 << 20;
    const t16 = threads;
    defer threads = t16;
    threads = 16; // the box the 18 ns/group was measured on
    var p = planKeys(s, 10, 48 << 10, 1, 12 << 10, 1024, b48);
    try std.testing.expectEqual(@as(usize, 0), p.keys);
    try std.testing.expectEqual(@as(usize, 8), p.layers);
    threads = 4; // scan priced 4x: keys for the 2 layers left on the CPU win
    p = planKeys(s, 10, 48 << 10, 1, 12 << 10, 1024, b48);
    try std.testing.expectEqual(@as(usize, 2), p.keys);
    try std.testing.expectEqual(@as(usize, 8), p.layers);
    try std.testing.expect(keysBytes(s, p.layers + p.keys, p.cap) + p.layers * 2 * p.cap * s.kvRow() <= b48);
}

test "max context the mirror fits, 10 attention layers, trunk loaded" {
    // budget = card - trunk (docs/22: 2.25 int8, 3.46 tiered, 4.31 GiB bf16) - 0.7 GB desktop
    // and scratch (devstep.makeCache's keep) - 256 MB the mirror leaves free; expert cache off
    const gib: f64 = 1 << 30;
    const mib: usize = 1 << 20;
    const Card = struct { name: []const u8, total: usize, trunk: f64 };
    const cards = [_]Card{
        .{ .name = "8 GB, int8 trunk", .total = 8192 * mib, .trunk = 2.25 },
        .{ .name = "8 GB, tiered trunk", .total = 8192 * mib, .trunk = 3.46 },
        .{ .name = "16 GB, bf16 trunk", .total = 16384 * mib, .trunk = 4.31 },
    };
    for (cards) |cd| {
        const budget = cd.total - @as(usize, @intFromFloat(cd.trunk * gib)) - 700 * mib - 256 * mib;
        var k: [3]usize = undefined;
        for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ true, true } }, &k) |f, *out| {
            var s = real;
            s.nv4 = f[0];
            s.f8 = f[1];
            out.* = s.maxTokens(10, budget);
        }
        std.debug.print("mirror max context, {s} ({d} MiB): bf16 {d}K, nvfp4 {d}K, nvfp4+fp8 keys {d}K tokens\n", .{ cd.name, budget / mib, k[0] / 1000, k[1] / 1000, k[2] / 1000 });
        try std.testing.expect(k[1] > 3 * k[0] and k[2] > k[1]);
    }
}
