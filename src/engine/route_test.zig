//! ad_route (k_route, k_route_n, k_xroute) against the serial ad_route_old (k_route_ref_n): the same
//! experts and weights bit for bit on ties, NaN, infinities, zeros and any magnitude, and its launch time.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const hal = @import("../gpu/hal.zig");

fn gpuOrSkip() !*Gpu {
    // k_route_ref_n (the serial reference) is CUDA's: Vulkan and Metal keep the old k_route
    if (hal.vulkan() or hal.metal) return @import("../testkit.zig").skip("CUDA only (k_route_ref)", .{});
    return Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
}

fn nowNs() u64 {
    return @intCast(std.Io.Timestamp.now(testing.io, .awake).nanoseconds);
}

/// One row of logits by kind: 0 normal, 1 exact ties, 2 large, 3 tiny, 4 some -inf, 5 all -inf,
/// 6 a duplicated max, 7 NaN (at 0, 1 or elsewhere), 8 zeros and +-inf, 9 all NaN.
fn fillRow(r: std.Random, row: []f32, kind: usize) void {
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);
    for (row) |*v| v.* = r.floatNorm(f32);
    switch (kind) {
        0 => {},
        1 => for (row) |*v| {
            v.* = @floor(v.* * 1.5);
        },
        2 => for (row) |*v| {
            v.* *= 1000;
        },
        3 => for (row) |*v| {
            v.* *= 1e-30;
        },
        4 => for (row) |*v| {
            if (r.uintLessThan(u32, 10) < 3) v.* = -inf;
        },
        5 => @memset(row, -inf),
        6 => {
            var m: f32 = -inf;
            for (row) |v| m = @max(m, v);
            for (0..4) |_| row[r.uintLessThan(usize, row.len)] = m;
        },
        7 => {
            switch (r.uintLessThan(u32, 3)) {
                0 => row[0] = nan,
                1 => row[1] = nan,
                else => row[r.uintLessThan(usize, row.len)] = nan,
            }
            for (0..r.uintLessThan(usize, 3)) |_| row[r.uintLessThan(usize, row.len)] = nan;
        },
        8 => {
            const pool = [_]f32{ 0.0, -0.0, 1.0, -1.0, inf, -inf };
            for (row) |*v| v.* = pool[r.uintLessThan(usize, pool.len)];
        },
        else => @memset(row, nan),
    }
}

fn routeUs(gpu: *Gpu, f: hal.Func, dl: hal.DevPtr, dout: hal.DevPtr) !f64 {
    const E: u32 = 256;
    var pl = dl;
    var Eu: u32 = E;
    var ku: u32 = 8;
    var nu: u32 = 1;
    var pt = dout;
    var pw = dout + 64;
    var p = [_]?*anyopaque{ &pl, &Eu, &ku, &nu, &pt, &pw };
    var sink: [16]f32 = undefined;
    for (0..10) |_| try gpu.launch(f, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &p);
    try gpu.get(sink[0..], dout);
    const t0 = nowNs();
    for (0..1000) |_| try gpu.launch(f, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &p);
    try gpu.get(sink[0..], dout);
    const t1 = nowNs();
    return @as(f64, @floatFromInt(t1 - t0)) / 1000.0 / 1000.0;
}

test "k_route: ad_route matches the serial reference bit for bit" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const a = testing.allocator;
    const E = 256;
    const n = 2000;
    const kmax = 32;
    var prng = std.Random.DefaultPrng.init(0x7e57);
    const r = prng.random();
    const l = try a.alloc(f32, n * E);
    defer a.free(l);
    const hn = try a.alloc(f32, 2 * n * kmax);
    defer a.free(hn);
    const hr = try a.alloc(f32, 2 * n * kmax);
    defer a.free(hr);
    const dl = try gpu.allocF32(n * E);
    defer gpu.freeDev(dl);
    const dnew = try gpu.allocF32(2 * n * kmax);
    defer gpu.freeDev(dnew);
    const dref = try gpu.allocF32(2 * n * kmax);
    defer gpu.freeDev(dref);
    for ([_]usize{ 8, 32 }) |k| for ([_]u32{ 0, 1 }) |norm| {
        for (0..n) |t| fillRow(r, l[t * E ..][0..E], t % 10);
        try gpu.put(dl, l);
        var pl = dl;
        var Eu: u32 = E;
        var ku: u32 = @intCast(k);
        var nu: u32 = norm;
        var ps = dnew;
        var pw = dnew + @as(hal.DevPtr, 4 * n * k);
        var pn = [_]?*anyopaque{ &pl, &Eu, &ku, &nu, &ps, &pw };
        try gpu.launch(try gpu.func("k_route_n"), .{ n, 1, 1 }, .{ 32, 1, 1 }, 0, &pn);
        ps = dref;
        pw = dref + @as(hal.DevPtr, 4 * n * k);
        var pr = [_]?*anyopaque{ &pl, &Eu, &ku, &nu, &ps, &pw };
        try gpu.launch(try gpu.func("k_route_ref_n"), .{ n, 1, 1 }, .{ 32, 1, 1 }, 0, &pr);
        try gpu.get(hn[0 .. 2 * n * k], dnew);
        try gpu.get(hr[0 .. 2 * n * k], dref);
        const un = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(hn[0 .. 2 * n * k]));
        const ur = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(hr[0 .. 2 * n * k]));
        for (un, ur, 0..) |x, y, idx| {
            if (x != y) {
                const field: []const u8 = if (idx < n * k) "id" else "w";
                const pos = if (idx < n * k) idx else idx - n * k;
                std.debug.print("k={d} norm={d} mismatch {s} row {d} slot {d}: new {x} ref {x} (row kind {d})\n", .{ k, norm, field, pos / k, pos % k, x, y, (pos / k) % 10 });
                return error.RouteMismatch;
            }
        }
    };
    try testing.expect(!gpu.failed);
}

test "k_route: launch time old vs new (1000 launches, wall clock)" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const dl = try gpu.allocF32(256);
    defer gpu.freeDev(dl);
    const dout = try gpu.allocF32(32);
    defer gpu.freeDev(dout);
    var prng = std.Random.DefaultPrng.init(0x51);
    const r = prng.random();
    var row: [256]f32 = undefined;
    for (&row) |*v| v.* = r.floatNorm(f32) * 2;
    try gpu.put(dl, &row);
    const old_us = try routeUs(gpu, try gpu.func("k_route_ref"), dl, dout);
    const new_us = try routeUs(gpu, try gpu.func("k_route"), dl, dout);
    std.debug.print("k_route E=256 k=8 norm=1: old {d:.2} us/launch, new {d:.2} us/launch (1000 launches, wall clock)\n", .{ old_us, new_us });
    try testing.expect(!gpu.failed);
}
