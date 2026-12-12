//! Expert deferral (KTransformers, SOSP'25; docs/24): a layer's lowest-weight routed experts
//! (ZINC_DEFER=k of them, or those under ZINC_DEFER_MINW=x; at least 2 stay) run on threads
//! of their own (defer_run.zig) while the GPU runs the next layer. Their weighted sum
//! lands at the end of that layer's MoE block, with its own layer's inject weights: it reaches
//! the input of layer L+2, as the paper's "k+2", so the CPU never holds up the next trunk.
//! Lossy, deterministic. Not in the last layer, resident layers or prefill. Rounds (batched,
//! verify) defer each row as Dev.step would (defer_rows.zig), so a stream's tokens do not
//! hang on whether it ran alone, among others or with drafts.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const devstep = @import("devstep.zig");
const Dev = devstep.Dev;
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const Moe = @import("moe.zig").Moe;
const Runner = @import("defer_run.zig").Runner;
const max_n = @import("defer_run.zig").max_n;
const axpy = @import("math.zig").axpy;

pub const Defer = struct {
    gpa: std.mem.Allocator,
    k: usize, // most deferred a layer (0: any under minw)
    minw: f32,
    threads: usize,
    hc: usize = 0,
    same_layer: bool = false, // tests: land in the layer itself (within rounding of off)
    run: ?*Runner = null,
    cap: usize = 0, // rows the buffers below hold (1 for Dev.step)
    inj: hal.DevPtr = 0, // [2][cap][hc] inject weights saved, by layer parity
    ydev: hal.DevPtr = 0, // [cap][H] the landing sums
    hy: []f32 = &.{}, // [2][cap][H] by job parity: a put may still read the other half
    ring: hal.HostRing = .{},
    w: []f32 = &.{}, // [jobs] the job's weights (Runner.row: their rows)
    nd: usize = 0,
    nrows: usize = 1, // rows of the pending job
    stage: @import("defer_rows.zig").Stage = .{}, // a round's next job
    kf: ?hal.Func = null, // k_fetch
    on: bool = false, // this layer defers (split said so)
    pend: ?usize = null, // layer whose experts are out
    due: ?usize = null, // layer whose sum is up, its inject not yet launched
    deferred: u64 = 0,
    routed: u64 = 0,
    kicked: u64 = 0, // layers whose experts went out
    landed: u64 = 0, // and whose sums came in
    owner: [2]?usize = .{ null, null }, // the layer whose inject weights each slot holds
    wrong: u64 = 0, // sums landed with another layer's weights, or not in the next layer

    /// ZINC_DEFER=k, ZINC_DEFER_MINW=x, ZINC_DEFER_THREADS=n (default 2; 0: the pool's idle
    /// workers, though the next Pool.run then waits for them); null when off.
    pub fn fromEnv(gpa: std.mem.Allocator) !?*Defer {
        const k = envInt("ZINC_DEFER") orelse 0;
        const mw: f32 = if (libc.getenv("ZINC_DEFER_MINW")) |v| std.fmt.parseFloat(f32, std.mem.span(v)) catch 0 else 0;
        if (k == 0 and mw <= 0) return null;
        return try create(gpa, k, mw, envInt("ZINC_DEFER_THREADS") orelse 2);
    }

    pub fn create(gpa: std.mem.Allocator, k: usize, minw: f32, threads: usize) !*Defer {
        const f = try gpa.create(Defer);
        f.* = .{ .gpa = gpa, .k = k, .minw = minw, .threads = threads };
        return f;
    }

    fn envInt(name: [*:0]const u8) ?usize {
        const v = libc.getenv(name) orelse return null;
        return std.fmt.parseInt(usize, std.mem.span(v), 10) catch null;
    }

    pub fn deinit(f: *Defer, d: *Dev) void {
        if (f.run) |r| r.destroy();
        f.freeBufs(d);
        f.gpa.free(f.w);
        f.stage.deinit(f.gpa);
        if (f.routed > 0) std.debug.print("expert deferral: {d} of {d} routed experts deferred (k {d}, minw {d})\n", .{ f.deferred, f.routed, f.k, f.minw });
        f.gpa.destroy(f);
    }

    fn freeBufs(f: *Defer, d: *Dev) void {
        if (f.inj != 0) d.gpu.freeDev(f.inj);
        if (f.ydev != 0) d.gpu.freeDev(f.ydev);
        d.gpu.hand.unmap(f.ring);
        if (f.ring.host_ptr != null) hal.Backend.freeHostRing(&f.ring) else f.gpa.free(f.hy);
        f.inj = 0;
        f.ydev = 0;
        f.ring = .{};
        f.hy = &.{};
        f.cap = 0;
    }

    /// Step start, before any launch: buffers on first use; a failed step's job dropped.
    pub fn begin(f: *Defer, d: *Dev, model: *const Model, st: *const State) !void {
        return f.beginRows(d, model, st, 1);
    }

    /// begin for a round of n rows.
    pub fn beginRows(f: *Defer, d: *Dev, model: *const Model, st: *const State, n: usize) !void {
        f.abort();
        if (f.cap >= n) return;
        const c = &model.cfg;
        const io = if (st.pool) |p| p.io else std.Io.Threaded.global_single_threaded.io();
        if (f.run == null) {
            f.run = try Runner.create(f.gpa, io, if (st.pool != null) f.threads else 0, c.hidden_size, c.moe_inter);
            if (f.threads == 0) f.run.?.pool = st.pool; // the pool's idle workers
        }
        f.hc = c.hc_count;
        f.freeBufs(d);
        f.inj = try d.gpu.allocFor(.scratch, 2 * n * c.hc_count);
        f.ydev = try d.gpu.allocFor(.scratch, n * c.hidden_size);
        f.hy = try devstep.hostBuf(f.gpa, &f.ring, 2 * n * c.hidden_size);
        d.gpu.hand.map(f.ring); // the sums go up by kernel, inside the segment
        if (f.w.len < n * max_n) {
            f.gpa.free(f.w);
            f.w = &.{};
            f.w = try f.gpa.alloc(f32, n * max_n);
        }
        f.cap = n;
    }

    pub fn abort(f: *Defer) void {
        if (f.run) |r| r.join();
        f.pend = null;
        f.due = null;
        f.owner = .{ null, null };
    }

    /// Reorders sel/wts: the immediate experts first (returns their count), deferred after.
    pub fn split(f: *Defer, model: *const Model, st: *const State, li: usize, res: bool, sel: []u32, wts: []f32) usize {
        f.on = layerOn(model, st, li, res);
        if (!f.on) return sel.len;
        f.routed += sel.len;
        const nd = pick(sel, wts, f.k, f.minw);
        f.deferred += nd;
        return sel.len - nd;
    }

    /// Before the layer's routed sum goes up: the last layer's deferred sum goes up too,
    /// and this layer's deferred experts (sel, wts) start on x.
    pub fn land(f: *Defer, d: *Dev, li: usize, m: *const Moe, x: []const f32, sel: []const u32, wts: []const f32) !void {
        if (f.pend) |l| try f.collect(d, l);
        if (!f.on) return;
        try f.save(d, li, d.inj, f.hc);
        f.owner[li % 2] = li;
        @memcpy(f.w[0..wts.len], wts);
        f.nd = wts.len;
        f.nrows = 1;
        try f.run.?.kick(m.bp.?, sel, x);
        f.kicked += 1;
        f.pend = li;
        if (f.same_layer) try f.collect(d, li);
    }

    /// Layer li's inject weights (n floats at src) kept by a kernel in the segment.
    pub fn save(f: *Defer, d: *Dev, li: usize, src: hal.DevPtr, n: usize) !void {
        if (f.kf == null) f.kf = try d.gpu.func("k_fetch");
        var s = src;
        var dst = Dev.off(f.inj, (li % 2) * f.cap * f.hc);
        var nn: u32 = @intCast(n);
        var p = [_]?*anyopaque{ &s, &dst, &nn };
        try d.gpu.launch(f.kf.?, .{ (nn + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }

    /// The pending job's sums, each row's in job order, up to ydev; due at layer l's end.
    pub fn collect(f: *Defer, d: *Dev, l: usize) !void {
        const r = f.run.?;
        r.join();
        const H = r.H;
        const hy = f.hy[(l % 2) * f.cap * H ..][0 .. f.nrows * H];
        @memset(hy, 0);
        for (f.w[0..f.nd], r.row[0..f.nd], 0..) |w, x, i| axpy(w, r.ys[i * H ..][0..H], hy[x * H ..][0..H]);
        try d.gpu.put(f.ydev, hy);
        f.pend = null;
        f.due = l;
    }

    /// Before layer li's addInto: streams += the landed sum, its layer's inject weights.
    pub fn inject(f: *Defer, d: *Dev, c: anytype, li: usize) !void {
        const l = f.due orelse return;
        f.due = null;
        f.landed += 1;
        if (f.owner[l % 2] != l or li != l + @intFromBool(!f.same_layer)) f.wrong += 1;
        var streams = d.streams;
        var y = f.ydev;
        var raw = Dev.off(f.inj, (l % 2) * f.cap * c.hc_count);
        var H: u32 = @intCast(c.hidden_size);
        var hc: u32 = @intCast(c.hc_count);
        var p = [_]?*anyopaque{ &streams, &y, &raw, &H, &hc };
        try d.gpu.launch(d.k.inject_raw, Dev.grid(c.hidden_size * c.hc_count), .{ 256, 1, 1 }, 0, &p);
    }
};

/// Whether layer li defers: not the last, not resident, bitplane experts.
pub fn layerOn(model: *const Model, st: *const State, li: usize, res: bool) bool {
    return li + 1 < model.layers.len and !res and model.layers[li].moe.bp != null and !st.bf16_experts;
}

/// Moves the deferred experts to the tail of sel/wts (each part in its old order); their
/// count. The lowest weights go first (ties: the later slot), at most k (0: no cap) and
/// only under minw if set; 2 stay immediate (1 when there are 2).
pub fn pick(sel: []u32, wts: []f32, k: usize, minw: f32) usize {
    const n = sel.len;
    if (n < 2 or n > max_n) return 0;
    const keep: usize = if (n >= 3) 2 else 1;
    var cap = n - keep;
    if (k > 0) cap = @min(cap, k);
    var out: [max_n]bool = @splat(false);
    var nd: usize = 0;
    while (nd < cap) : (nd += 1) {
        var lo: ?usize = null;
        for (wts, 0..) |w, i| {
            if (out[i] or (minw > 0 and w >= minw)) continue;
            if (lo == null or w <= wts[lo.?]) lo = i;
        }
        out[lo orelse break] = true;
    }
    var s: [max_n]u32 = undefined;
    var w: [max_n]f32 = undefined;
    var a: usize = 0;
    var b: usize = n - nd;
    for (sel, wts, out[0..n]) |e, x, o| {
        const j = if (o) &b else &a;
        s[j.*] = e;
        w[j.*] = x;
        j.* += 1;
    }
    @memcpy(sel, s[0..n]);
    @memcpy(wts, w[0..n]);
    return nd;
}

test "pick defers the lowest weights, keeps 2, honours k and minw" {
    var s = [_]u32{ 10, 11, 12, 13, 14 };
    var w = [_]f32{ 0.3, 0.05, 0.25, 0.1, 0.3 };
    try std.testing.expectEqual(@as(usize, 2), pick(&s, &w, 2, 0));
    try std.testing.expectEqualSlices(u32, &.{ 10, 12, 14, 11, 13 }, &s);
    try std.testing.expectEqualSlices(f32, &.{ 0.3, 0.25, 0.3, 0.05, 0.1 }, &w);
    var s2 = [_]u32{ 1, 2, 3, 4 };
    var w2 = [_]f32{ 0.1, 0.1, 0.1, 0.7 };
    try std.testing.expectEqual(@as(usize, 2), pick(&s2, &w2, 0, 0.5)); // keeps 2
    try std.testing.expectEqualSlices(u32, &.{ 1, 4, 2, 3 }, &s2);
    var s3 = [_]u32{ 1, 2, 3 };
    var w3 = [_]f32{ 0.5, 0.3, 0.2 };
    try std.testing.expectEqual(@as(usize, 0), pick(&s3, &w3, 0, 0.1)); // none under minw
    try std.testing.expectEqual(@as(usize, 1), pick(&s3, &w3, 4, 0)); // 3 experts: 2 stay
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, &s3);
}
