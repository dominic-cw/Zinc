//! A block drafter's view of the target (DFlash2, dflash.zig): hidden states of chosen
//! layers for each position the target consumes. Target layer L's tap is the input of layer
//! L + 1 collapsed to one row: by default the mixed input its attention reads (hyper.pre of
//! layer L + 1's attn_hc), the form the Qwen4 DFlash2 drafter was trained on; with
//! ZINC_DFLASH_TAP=mean the plain mean of the four residual streams (llama.cpp's
//! hc_stream_mean, src/models/qwen4exp.cpp). Every forward path writes them for the tokens of
//! its call (a step, a round, a prefill chunk): token t's row is rows[t * width()..], the taps
//! one after another.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const Ptr = hal.DevPtr;

pub const Taps = struct {
    gpa: std.mem.Allocator,
    /// Target layer ids, as the drafter's config names them (the tap is layer id + 1's input).
    layers: []const usize,
    hidden: usize,
    mean: bool = false,
    rows: []f32 = &.{}, // host [cap][T * H]
    // device side: [T][dev_cap][H] (k_mix writes a slot's rows back to back)
    dev: Ptr = 0,
    dev_cap: usize = 0,
    ones: Ptr = 0, // [dev_cap][hc * H] of a large gate: k_mix's sigmoid gives 1, so a mean
    stage: []f32 = &.{}, // host [T][dev_cap][H], before reordering into rows

    pub fn init(gpa: std.mem.Allocator, layers: []const usize, hidden: usize) Taps {
        return .{ .gpa = gpa, .layers = layers, .hidden = hidden, .mean = meanFromEnv() };
    }

    pub fn meanFromEnv() bool {
        const v = std.c.getenv("ZINC_DFLASH_TAP") orelse return false;
        return std.mem.eql(u8, std.mem.span(v), "mean");
    }

    pub fn deinit(t: *Taps, gpu: ?*Gpu) void {
        t.gpa.free(t.rows);
        t.gpa.free(t.stage);
        if (gpu) |g| {
            if (t.dev != 0) g.freeDev(t.dev);
            if (t.ones != 0) g.freeDev(t.ones);
        }
        t.* = .{ .gpa = t.gpa, .layers = t.layers, .hidden = t.hidden, .mean = t.mean };
    }

    pub fn width(t: *const Taps) usize {
        return t.layers.len * t.hidden;
    }

    /// The tap slot read at the input of layer li, if any.
    pub fn slot(t: *const Taps, li: usize) ?usize {
        for (t.layers, 0..) |l, k| if (l + 1 == li) return k;
        return null;
    }

    /// Host rows for n tokens.
    pub fn ensure(t: *Taps, n: usize) !void {
        if (t.rows.len >= n * t.width()) return;
        t.gpa.free(t.rows);
        t.rows = &.{};
        t.rows = try t.gpa.alloc(f32, n * t.width());
    }

    /// Token tok's tap at layer li's input on the host: x is the mixed input, streams the
    /// residual streams ([hc][H]).
    pub fn put(t: *Taps, li: usize, tok: usize, x: []const f32, streams: []const f32) void {
        const k = t.slot(li) orelse return;
        const H = t.hidden;
        const out = t.rows[tok * t.width() + k * H ..][0..H];
        if (!t.mean) return @memcpy(out, x[0..H]);
        const hc = streams.len / H;
        @memset(out, 0);
        for (0..hc) |s| for (out, streams[s * H ..][0..H]) |*o, v| {
            o.* += v;
        };
        const inv = 1.0 / @as(f32, @floatFromInt(hc));
        for (out) |*o| o.* *= inv;
    }

    /// Device buffers for rounds of n tokens with hc streams.
    pub fn ensureDev(t: *Taps, gpu: anytype, n: usize, hc: usize) !void {
        try t.ensure(n);
        if (t.dev_cap >= n) return;
        const H = t.hidden;
        const dev = gpu.allocFor(.scratch, t.layers.len * n * H) catch |e| {
            hal.noteGrowFail("taps.ensureDev", t.layers.len * n * H * 4);
            if (t.dev != 0) gpu.freeDev(t.dev);
            if (t.ones != 0) gpu.freeDev(t.ones);
            t.dev = 0;
            t.ones = 0;
            t.dev_cap = 0;
            return e;
        };
        errdefer gpu.freeDev(dev);
        var ones: Ptr = 0;
        if (t.mean) {
            ones = gpu.allocFor(.scratch, n * hc * H) catch |e| {
                hal.noteGrowFail("taps.ensureDev", n * hc * H * 4);
                return e;
            };
            const big = try t.gpa.alloc(f32, n * hc * H);
            defer t.gpa.free(big);
            @memset(big, 1e4);
            try gpu.put(ones, big);
        }
        const stg = try t.gpa.alloc(f32, t.layers.len * n * H);
        if (t.dev != 0) gpu.freeDev(t.dev);
        if (t.ones != 0) gpu.freeDev(t.ones);
        t.gpa.free(t.stage);
        t.dev = dev;
        t.ones = ones;
        t.stage = stg;
        t.dev_cap = n;
    }

    /// The taps of layer li's input for n tokens on the device (k_mix, launched again into
    /// the tap slot): x [n][H] the mixed inputs, streams [n][hc][H] the residual streams.
    pub fn capture(t: *Taps, gpu: anytype, mix: hal.Func, li: usize, n: usize, hc: usize, x_normed: Ptr, x_gate: Ptr, streams: Ptr) !void {
        const k = t.slot(li) orelse return;
        std.debug.assert(n <= t.dev_cap);
        var H: u32 = @intCast(t.hidden);
        var nn: u32 = @intCast(n);
        var out: Ptr = t.dev + k * t.dev_cap * t.hidden * 4;
        var normed = if (t.mean) streams else x_normed;
        var gate = if (t.mean) t.ones else x_gate;
        var h: u32 = @intCast(hc);
        var p = [_]?*anyopaque{ &normed, &gate, &out, &H, &h, &nn };
        const total: usize = t.hidden * n;
        try gpu.launch(mix, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }

    /// Rows o..o+n to the front: a tree round's kept branch (it starts at row o).
    pub fn keep(t: *Taps, o: usize, n: usize) void {
        const W = t.width();
        std.mem.copyForwards(f32, t.rows[0 .. n * W], t.rows[o * W ..][0 .. n * W]);
    }

    /// The device taps of n tokens into rows (waits for the GPU).
    pub fn fetch(t: *Taps, gpu: anytype, n: usize) !void {
        const H = t.hidden;
        const T = t.layers.len;
        for (0..T) |k| try gpu.get(t.stage[k * n * H ..][0 .. n * H], t.dev + k * t.dev_cap * H * 4);
        for (0..n) |tok| for (0..T) |k| {
            @memcpy(t.rows[tok * T * H + k * H ..][0..H], t.stage[(k * n + tok) * H ..][0..H]);
        };
    }
};

test "Taps: slots at the layer after each target layer, mean of the streams" {
    var t = Taps.init(std.testing.allocator, &.{ 1, 3 }, 2);
    defer t.deinit(null);
    try std.testing.expectEqual(@as(?usize, 0), t.slot(2));
    try std.testing.expectEqual(@as(?usize, 1), t.slot(4));
    try std.testing.expectEqual(@as(?usize, null), t.slot(1));
    try t.ensure(2);
    t.put(2, 1, &.{ 5, 6 }, &.{ 1, 2, 3, 4 });
    try std.testing.expectEqualSlices(f32, &.{ 5, 6 }, t.rows[4..6]);
    t.mean = true;
    t.put(4, 1, &.{ 5, 6 }, &.{ 1, 2, 3, 4 });
    try std.testing.expectEqualSlices(f32, &.{ 2, 3 }, t.rows[6..8]);
}
