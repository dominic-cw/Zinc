//! The correction head (qch.zig) on device x rows, from existing kernels: group RMS with unit
//! weights, A and B as resident f32 matrices, SiLU (times ones), add.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const Mat = @import("mat.zig").Mat;
const Qch = @import("qch.zig").Qch;

pub const Dev = struct {
    a: Mat,
    b: Mat,
    act: bool,
    cap: usize, // rows a call
    ones: hal.DevPtr, // max(H, cap r) floats of 1
    nx: hal.DevPtr,
    s: hal.DevPtr,
    y: hal.DevPtr,
    k: [3]hal.Func, // rms, silu_mul, add

    pub fn init(gpu: *Gpu, q: *const Qch, cap: usize) !Dev {
        const a: Mat = .{ .enc = .f32, .rows = q.r, .cols = q.H, .data = std.mem.sliceAsBytes(q.a) };
        const b: Mat = .{ .enc = .f32, .rows = q.H, .cols = q.r, .data = std.mem.sliceAsBytes(q.b) };
        try gpu.upload(a);
        try gpu.upload(b);
        const n1 = @max(q.H, cap * q.r);
        const ones = try gpu.allocFor(.step, n1); // its buffers go with the device step
        const host = try gpu.gpa.alloc(f32, n1);
        defer gpu.gpa.free(host);
        @memset(host, 1);
        try gpu.put(ones, host);
        return .{ .a = a, .b = b, .act = q.act, .cap = cap, .ones = ones, .nx = try gpu.allocFor(.step, cap * q.H), .s = try gpu.allocFor(.step, cap * q.r), .y = try gpu.allocFor(.step, cap * q.H), .k = .{ try gpu.func("k_group_rms"), try gpu.func("k_silu_mul"), try gpu.func("k_add") } };
    }

    pub fn deinit(d: *Dev, gpu: *Gpu) void {
        gpu.drop(d.a);
        gpu.drop(d.b);
        for ([_]hal.DevPtr{ d.ones, d.nx, d.s, d.y }) |p| gpu.freeDev(p);
    }

    /// x[n][H] += B act(A n(x)) on the device, cap rows a pass.
    pub fn apply(d: *const Dev, gpu: *Gpu, x: hal.DevPtr, n: usize) !void {
        var i: usize = 0;
        while (i < n) : (i += d.cap) try d.part(gpu, x + i * d.a.cols * 4, @min(d.cap, n - i));
    }

    fn part(d: *const Dev, gpu: *Gpu, x: hal.DevPtr, n: usize) !void {
        const H = d.a.cols;
        const r = d.a.rows;
        var px = x;
        var pw = d.ones;
        var pn = d.nx;
        var g: u32 = @intCast(H);
        var eps: f32 = 1e-6;
        var one: u32 = 1;
        var p1 = [_]?*anyopaque{ &px, &pw, &pn, &g, &eps, &one };
        try gpu.launch(d.k[0], .{ @intCast(n), 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
        if (n == 1) try gpu.mvDev(d.a, d.nx, d.s) else try gpu.mmDev(d.a, n, d.nx, d.s);
        if (d.act) {
            var ps = d.s;
            var cnt: u32 = @intCast(n * r);
            var p2 = [_]?*anyopaque{ &ps, &pw, &cnt };
            try gpu.launch(d.k[1], .{ (cnt + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
        }
        if (n == 1) try gpu.mvDev(d.b, d.s, d.y) else try gpu.mmDev(d.b, n, d.s, d.y);
        var py = d.y;
        var cnt: u32 = @intCast(n * H);
        var p3 = [_]?*anyopaque{ &px, &py, &cnt };
        try gpu.launch(d.k[2], .{ (cnt + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p3);
    }
};

test "qch on the GPU equals the CPU head; its cost at the real shape (ZINC_QCH_BENCH=1)" {
    const gpa = std.testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var prng = std.Random.DefaultPrng.init(4);
    const bench = std.c.getenv("ZINC_QCH_BENCH") != null;
    const mem = @import("../mem/mem.zig");
    const un0 = mem.vram.getPtrConst(.untagged).taken.load(.monotonic);
    for ([_][2]usize{ .{ 128, 8 }, .{ 2048, 64 }, .{ 2048, 16 }, .{ 2048, 256 } }) |sh| {
        if (sh[1] != 64 and sh[0] == 2048 and !bench) continue;
        const H = sh[0];
        const r = sh[1];
        const w = try gpa.alloc(f32, 2 * r * H);
        defer gpa.free(w);
        for (w) |*v| v.* = prng.random().floatNorm(f32) * 0.05;
        const q: Qch = .{ .H = H, .r = r, .act = true, .a = w[0 .. r * H], .b = w[r * H ..] };
        var d = try Dev.init(gpu, &q, 4);
        defer d.deinit(gpu);
        const n = 6; // two passes of 4
        const x = try gpa.alloc(f32, n * H);
        defer gpa.free(x);
        for (x) |*v| v.* = prng.random().floatNorm(f32);
        const dx = try gpu.allocFor(.scratch, n * H);
        defer gpu.freeDev(dx);
        try gpu.put(dx, x);
        try d.apply(gpu, dx, n);
        const got = try gpa.alloc(f32, n * H);
        defer gpa.free(got);
        try gpu.get(got, dx);
        q.applyRows(n, x);
        for (x, got) |want, g| try std.testing.expectApproxEqAbs(want, g, 1e-4 + 1e-4 * @abs(want));
        if (!bench) continue;
        const reps = 500;
        const t0 = Gpu.now();
        for (0..reps) |_| try d.apply(gpu, dx, 1);
        try gpu.get(got[0..1], dx);
        std.debug.print("QCH|gpu apply H={d} r={d}: {d:.1} us a token (5 launches, outside a graph)\n", .{ H, r, @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3 / reps });
    }
    // the ledger: the head's buffers are the device step's, the test's input scratch
    try std.testing.expectEqual(un0, mem.vram.getPtrConst(.untagged).taken.load(.monotonic));
}
