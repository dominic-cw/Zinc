//! The HIP HAL (hip_hal.c): needs ZINC_HIP=1 and a libamdhip64 (or the NVIDIA stand-in
//! src/gpu/hip/nv_shim.c via ZINC_HIP_LIB / ZINC_HIPRTC_LIB); skips otherwise (docs/37).
const std = @import("std");
const hal = @import("hal.zig");
const kit = @import("../testkit.zig");
const B = hal.Backend;

const compat = @embedFile("hip/compat.h");

const src =
    \\#include "zinc_hip_compat.h"
    \\extern "C" __global__ void k(const unsigned *a, const unsigned *b, const int *c, unsigned *vs, int *dp, int *dg, unsigned n) {
    \\    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < n) { vs[i] = zvsub4(a[i], b[i]); dp[i] = __dp4a((int)a[i], (int)b[i], c[i]); dg[i] = zdp4a_generic((int)a[i], (int)b[i], c[i]); }
    \\}
;

fn vsub4(a: u32, b: u32) u32 {
    var r: u32 = 0;
    for (0..4) |i| {
        const s: u5 = @intCast(8 * i);
        r |= @as(u32, @as(u8, @truncate(a >> s)) -% @as(u8, @truncate(b >> s))) << s;
    }
    return r;
}

fn dp4a(a: u32, b: u32, c: i32) i32 {
    var r = c;
    for (0..4) |i| {
        const s: u5 = @intCast(8 * i);
        r += @as(i32, @as(i8, @bitCast(@as(u8, @truncate(a >> s))))) * @as(i32, @as(i8, @bitCast(@as(u8, @truncate(b >> s)))));
    }
    return r;
}

/// The HAL, or a skip saying why not (never a ZINC_REQUIRE_GPU failure: HIP is opt-in).
fn open() !void {
    if (hal.metal) return kit.skip("HIP: not on Apple", .{});
    const v = std.c.getenv("ZINC_HIP") orelse return kit.skip("HIP: ZINC_HIP=1 not set", .{});
    if (!std.mem.eql(u8, std.mem.span(v), "1")) return kit.skip("HIP: ZINC_HIP=1 not set", .{});
    if (!B.init(0)) return kit.skip("HIP: {s}", .{B.hipStatus()});
}

test "hip: compat dp4a and vsub4 equal their CPU references on the device" {
    try open();
    defer B.shutdown();
    const mod = try B.loadSource(src, &.{.{ .name = "zinc_hip_compat.h", .text = compat }});
    defer B.unloadModule(mod);
    const f = try B.getFunc(mod, "k");
    const n = 4096;
    var prng = std.Random.DefaultPrng.init(0x41D);
    var a: [n]u32 = undefined;
    var b: [n]u32 = undefined;
    var c: [n]i32 = undefined;
    for (0..n) |i| a[i] = prng.random().int(u32);
    for (0..n) |i| b[i] = prng.random().int(u32);
    for (0..n) |i| c[i] = prng.random().int(i32) >> 8;
    const s = B.createStream();
    defer B.destroyStream(s);
    const da = try B.alloc(n * 4);
    defer B.free(da);
    const db = try B.alloc(n * 4);
    defer B.free(db);
    const dc = try B.alloc(n * 4);
    defer B.free(dc);
    const dv = try B.alloc(n * 4);
    defer B.free(dv);
    const dd = try B.alloc(n * 4);
    defer B.free(dd);
    const dg = try B.alloc(n * 4);
    defer B.free(dg);
    try B.upload(da, std.mem.sliceAsBytes(&a), s);
    try B.upload(db, std.mem.sliceAsBytes(&b), s);
    try B.upload(dc, std.mem.sliceAsBytes(&c), s);
    var pa = da;
    var pb = db;
    var pc = dc;
    var pv = dv;
    var pd = dd;
    var pg = dg;
    var pn: u32 = n;
    var params = [_]?*anyopaque{ &pa, &pb, &pc, &pv, &pd, &pg, &pn };
    try B.launch(f, .{ n / 256, 1, 1 }, .{ 256, 1, 1 }, 0, s, &params);
    var vs: [n]u32 = undefined;
    var dp: [n]i32 = undefined;
    var dp_g: [n]i32 = undefined;
    try B.download(std.mem.sliceAsBytes(&vs), dv, s);
    try B.download(std.mem.sliceAsBytes(&dp), dd, s);
    try B.download(std.mem.sliceAsBytes(&dp_g), dg, s);
    try B.syncStream(s);
    for (0..n) |i| {
        try std.testing.expectEqual(vsub4(a[i], b[i]), vs[i]);
        try std.testing.expectEqual(dp4a(a[i], b[i], c[i]), dp[i]);
        try std.testing.expectEqual(dp4a(a[i], b[i], c[i]), dp_g[i]);
    }
}

test "hip: device info, memory, events and a second thread" {
    try open();
    defer B.shutdown();
    const d = B.info() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(c_int, 32), d.warp_size);
    try std.testing.expect(d.vram_total > 0);
    const m = B.memInfo() orelse return error.TestUnexpectedResult;
    try std.testing.expect(m.free <= m.total);
    try std.testing.expectEqual(@as(usize, 0), B.vmmGranularity());
    try std.testing.expect(B.graphsAvailable());
    const s = B.createStream();
    defer B.destroyStream(s);
    const e0 = B.createTimedEvent();
    defer B.destroyEvent(e0);
    const e1 = B.createTimedEvent();
    defer B.destroyEvent(e1);
    try B.recordEvent(e0, s);
    try B.recordEvent(e1, s);
    try B.syncEvent(e1);
    try std.testing.expect(B.elapsedMs(e0, e1) >= 0);
    const T = struct {
        fn run(ok: *bool) void {
            const p = B.alloc(1 << 20) catch return;
            defer B.free(p);
            ok.* = B.memInfo() != null;
        }
    };
    var ok = false;
    const th = try std.Thread.spawn(.{}, T.run, .{&ok});
    th.join();
    try std.testing.expect(ok);
}

test "hip: graph capture and replay match direct launches" {
    try open();
    defer B.shutdown();
    try std.testing.expect(B.graphsAvailable());
    const mod = try B.loadSource(src, &.{.{ .name = "zinc_hip_compat.h", .text = compat }});
    defer B.unloadModule(mod);
    const f = try B.getFunc(mod, "k");
    const n = 1024;
    var prng = std.Random.DefaultPrng.init(0x91A7);
    var a: [n]u32 = undefined;
    var b: [n]u32 = undefined;
    var c: [n]i32 = undefined;
    for (0..n) |i| a[i] = prng.random().int(u32);
    for (0..n) |i| b[i] = prng.random().int(u32);
    for (0..n) |i| c[i] = prng.random().int(i32) >> 8;
    const s = B.createStream();
    defer B.destroyStream(s);
    const da = try B.alloc(n * 4);
    defer B.free(da);
    const db = try B.alloc(n * 4);
    defer B.free(db);
    const dc = try B.alloc(n * 4);
    defer B.free(dc);
    const dv = try B.alloc(n * 4);
    defer B.free(dv);
    const dd = try B.alloc(n * 4);
    defer B.free(dd);
    const dg = try B.alloc(n * 4);
    defer B.free(dg);
    try B.upload(da, std.mem.sliceAsBytes(&a), s);
    try B.upload(db, std.mem.sliceAsBytes(&b), s);
    try B.upload(dc, std.mem.sliceAsBytes(&c), s);
    try B.syncStream(s);

    var pa = da;
    var pb = db;
    var pc = dc;
    var pv = dv;
    var pd = dd;
    var pg = dg;
    var pn: u32 = n;
    var params = [_]?*anyopaque{ &pa, &pb, &pc, &pv, &pd, &pg, &pn };
    try std.testing.expect(B.captureBegin(s));
    try B.launch(f, .{ n / 256, 1, 1 }, .{ 256, 1, 1 }, 0, s, &params);
    const exec = B.captureEnd(s) orelse return error.TestUnexpectedResult;
    defer B.graphDestroy(exec);

    for (0..2) |iter| {
        if (iter == 1) {
            for (0..n) |i| c[i] +%= 7;
            try B.upload(dc, std.mem.sliceAsBytes(&c), s);
        }
        try std.testing.expect(B.graphLaunch(exec, s));
        var vs: [n]u32 = undefined;
        var dp: [n]i32 = undefined;
        var dp_g: [n]i32 = undefined;
        try B.download(std.mem.sliceAsBytes(&vs), dv, s);
        try B.download(std.mem.sliceAsBytes(&dp), dd, s);
        try B.download(std.mem.sliceAsBytes(&dp_g), dg, s);
        try B.syncStream(s);
        for (0..n) |i| {
            try std.testing.expectEqual(vsub4(a[i], b[i]), vs[i]);
            try std.testing.expectEqual(dp4a(a[i], b[i], c[i]), dp[i]);
            try std.testing.expectEqual(dp4a(a[i], b[i], c[i]), dp_g[i]);
        }
    }
}
