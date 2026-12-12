//! Deferred experts (defer.zig) off the critical path: kick returns at once, join waits.
//! On threads of their own, or with `pool` set on its idle workers (Pool.start; the next
//! Pool.run waits for them first). A job is (row, expert) pairs over rows of x (rounds).
const std = @import("std");
const bpx = @import("bpx.zig");
const silu = @import("math.zig").siluX;
const pool_mod = @import("pool.zig");
const Pool = pool_mod.Pool;
const Spin = pool_mod.Spin;

pub const max_n = 16; // experts a row
const closed: u64 = std.math.maxInt(u32);
const U32 = std.atomic.Value(u32);

pub const Runner = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    buf: []std.Thread, // threads[0..nt] started
    nt: usize = 0,
    epoch: U32 = .init(0),
    next: std.atomic.Value(u64) = .init(0), // epoch << 32 | next expert
    done: U32 = .init(0),
    n: U32 = .init(0), // atomic: a late worker checks its index against it (Pool.n_tasks)
    stop: bool = false,
    pool: ?*Pool = null,
    // the job: written before kick, read by the threads
    bp: bpx.Layer = undefined,
    sel: []u32 = &.{}, // [jobs] expert
    row: []u32 = &.{}, // [jobs] its row of x
    I: usize,
    H: usize,
    rows: usize = 0, // capacities
    jobs: usize = 0,
    xr: []align(64) f32 = &.{}, // [rows][H] x, rotated in place
    aq: []align(64) i8 = &.{}, // [rows][H] x, int8 (rotated if the experts are)
    sum: []i32 = &.{}, // [rows][H / ag]
    scale: []f32 = &.{},
    seen: []bool = &.{}, // [rows] quantized this kick (x rotates in place: once a row)
    gu: []f32 = &.{}, // [jobs][2I]
    ys: []f32 = &.{}, // [jobs][H] one output a job
    aq2: []align(64) i8 = &.{}, // [jobs][I] each job's down input, int8
    sum2: []i32 = &.{}, // [jobs][I / ag]
    s2: []f32 = &.{},

    /// n_threads 0: kick runs the job itself.
    pub fn create(gpa: std.mem.Allocator, io: std.Io, n_threads: usize, H: usize, I: usize) !*Runner {
        const r = try gpa.create(Runner);
        errdefer gpa.destroy(r);
        r.* = .{ .io = io, .gpa = gpa, .buf = &.{}, .I = I, .H = H };
        errdefer r.free();
        try r.grow(1, max_n);
        r.buf = try gpa.alloc(std.Thread, n_threads);
        errdefer r.stopThreads();
        for (r.buf) |*t| {
            t.* = try std.Thread.spawn(.{}, worker, .{r});
            r.nt += 1;
        }
        return r;
    }

    /// Room for `rows` rows of x and `jobs` jobs (no job running).
    fn grow(r: *Runner, rows: usize, jobs: usize) !void {
        const g = r.gpa;
        const H = r.H;
        const I = r.I;
        if (rows > r.rows) {
            const nr = @max(rows, 2 * r.rows);
            g.free(r.xr);
            g.free(r.aq);
            g.free(r.sum);
            g.free(r.scale);
            g.free(r.seen);
            r.rows = 0;
            r.xr = &.{};
            r.aq = &.{};
            r.sum = &.{};
            r.scale = &.{};
            r.seen = &.{};
            r.xr = try g.alignedAlloc(f32, .@"64", nr * H);
            r.aq = try g.alignedAlloc(i8, .@"64", nr * H);
            r.sum = try g.alloc(i32, nr * H / bpx.ag);
            r.scale = try g.alloc(f32, nr * H / bpx.ag);
            r.seen = try g.alloc(bool, nr);
            r.rows = nr;
        }
        if (jobs > r.jobs) {
            const nj = @max(jobs, 2 * r.jobs);
            r.freeJobs();
            r.sel = try g.alloc(u32, nj);
            r.row = try g.alloc(u32, nj);
            r.gu = try g.alloc(f32, nj * 2 * I);
            r.ys = try g.alloc(f32, nj * H);
            r.aq2 = try g.alignedAlloc(i8, .@"64", nj * I);
            r.sum2 = try g.alloc(i32, nj * I / bpx.ag);
            r.s2 = try g.alloc(f32, nj * I / bpx.ag);
            r.jobs = nj;
        }
    }

    fn freeJobs(r: *Runner) void {
        const g = r.gpa;
        g.free(r.sel);
        g.free(r.row);
        g.free(r.gu);
        g.free(r.ys);
        g.free(r.aq2);
        g.free(r.sum2);
        g.free(r.s2);
        r.sel = &.{};
        r.row = &.{};
        r.gu = &.{};
        r.ys = &.{};
        r.aq2 = &.{};
        r.sum2 = &.{};
        r.s2 = &.{};
        r.jobs = 0;
    }

    fn free(r: *Runner) void {
        r.gpa.free(r.xr);
        r.gpa.free(r.aq);
        r.gpa.free(r.sum);
        r.gpa.free(r.scale);
        r.gpa.free(r.seen);
        r.freeJobs();
    }

    fn stopThreads(r: *Runner) void {
        r.stop = true;
        _ = r.epoch.fetchAdd(1, .release);
        r.io.futexWake(u32, &r.epoch.raw, std.math.maxInt(u32));
        for (r.buf[0..r.nt]) |t| t.join();
        r.gpa.free(r.buf);
        r.buf = &.{};
        r.nt = 0;
    }

    pub fn destroy(r: *Runner) void {
        r.join();
        r.stopThreads();
        r.free();
        r.gpa.destroy(r);
    }

    /// Start the experts sel of layer bp on x (copied): ys[i] = expert sel[i](x).
    pub fn kick(r: *Runner, bp: bpx.Layer, sel: []const u32, x: []const f32) !void {
        const zero: [max_n]u32 = @splat(0);
        return r.kickRows(bp, sel, zero[0..sel.len], x);
    }

    /// Jobs over rows of x ([rows][H], copied): ys[i] = expert sel[i](x row[i]).
    pub fn kickRows(r: *Runner, bp: bpx.Layer, sel: []const u32, row: []const u32, x: []const f32) !void {
        r.join(); // the last job still reads aq, sel
        const H = r.H;
        const nr = x.len / H;
        try r.grow(nr, sel.len);
        @memcpy(r.xr[0..x.len], x);
        @memset(r.seen[0..nr], false);
        for (row) |i| {
            if (r.seen[i]) continue;
            r.seen[i] = true;
            const g = H / bpx.ag;
            bpx.quantRot(bpx.guSigns(bp), r.xr[i * H ..][0..H], r.aq[i * H ..][0..H], r.sum[i * g ..][0..g], r.scale[i * g ..][0..g]);
        }
        r.bp = bp;
        @memcpy(r.sel[0..sel.len], sel);
        @memcpy(r.row[0..sel.len], row);
        const n: u32 = @intCast(sel.len);
        if (r.pool) |p| return p.start(n, r, task);
        if (r.nt == 0 or n == 0) {
            for (0..n) |i| r.work(i);
            r.n.store(n, .monotonic);
            r.done.store(n, .release);
            return;
        }
        const e = r.epoch.load(.monotonic) +% 1;
        r.next.store(@as(u64, e) << 32 | closed, .release); // a late thread claims nothing
        r.n.store(n, .release); // after closing: a late worker must not see the new count
        r.done.store(0, .release);
        r.next.store(@as(u64, e) << 32, .release);
        r.epoch.store(e, .release);
        r.io.futexWake(u32, &r.epoch.raw, @intCast(@min(n, r.nt)));
    }

    /// Wait for the last kick's experts.
    pub fn join(r: *Runner) void {
        if (r.pool) |p| return p.finish();
        var s = Spin.init(@import("../sys/os.zig").monoNs);
        while (true) {
            const d = r.done.load(.acquire);
            if (d == r.n.load(.monotonic)) return;
            if (!s.expired()) continue;
            r.io.futexWaitUncancelable(u32, &r.done.raw, d);
        }
    }

    fn task(p: *anyopaque, i: usize) void {
        const r: *Runner = @ptrCast(@alignCast(p));
        r.work(i);
    }

    fn work(r: *Runner, i: usize) void {
        const I = r.I;
        const H = r.H;
        const n2 = I / bpx.ag;
        const g = H / bpx.ag;
        const x = r.row[i];
        const dq: Down = .{ .aq = @alignCast(r.aq2[i * I ..][0..I]), .sum = r.sum2[i * n2 ..][0..n2], .scale = r.s2[i * n2 ..][0..n2] };
        expert(r.bp, r.sel[i], r.aq[x * H ..][0..H], r.sum[x * g ..][0..g], r.scale[x * g ..][0..g], I, r.gu[i * 2 * I ..][0 .. 2 * I], dq, r.ys[i * H ..][0..H]);
    }

    fn worker(r: *Runner) void {
        var seen: u32 = 0;
        while (true) {
            var s = Spin.init(@import("../sys/os.zig").monoNs);
            while (r.epoch.load(.acquire) == seen) {
                if (!s.expired()) continue;
                r.io.futexWaitUncancelable(u32, &r.epoch.raw, seen);
            }
            seen = r.epoch.load(.acquire);
            if (r.stop) return;
            while (true) { // claim experts of job `seen`
                const v = r.next.load(.acquire);
                if (@as(u32, @truncate(v >> 32)) != seen) break;
                const i: u32 = @truncate(v);
                const n = r.n.load(.acquire); // job seen's count if the claim below succeeds
                if (i >= n) break;
                if (r.next.cmpxchgWeak(v, v + 1, .acq_rel, .acquire) != null) continue;
                r.work(i);
                if (r.done.fetchAdd(1, .acq_rel) + 1 == n) r.io.futexWake(u32, &r.done.raw, 1);
            }
        }
    }
};

/// An expert's down input, int8: [I], [I / ag], [I / ag].
pub const Down = struct { aq: []align(64) i8, sum: []i32, scale: []f32 };

/// y = down(silu(gate) * up)(x), as moe.expertBp.
pub fn expert(bp: bpx.Layer, e: u32, aq: []const i8, sum: []const i32, scale: []const f32, I: usize, gu: []f32, dq: Down, y: []f32) void {
    bpx.xmat.gemv(&bp.gu[e], aq.ptr, sum.ptr, scale.ptr, gu.ptr);
    for (gu[0..I], gu[I..]) |*a, u| a.* = silu(a.*) * u;
    bpx.quantRot(bpx.dnSigns(bp), gu[0..I], dq.aq, dq.sum, dq.scale);
    bpx.xmat.gemv(&bp.dn[e], dq.aq.ptr, dq.sum.ptr, dq.scale.ptr, y.ptr);
}

test "the runner's experts match bpx.experts bit for bit, whatever its threads" {
    const gpa = std.testing.allocator;
    const bp3 = @import("../quant/bp3.zig");
    const q4 = @import("../quant/q4.zig");
    const H = 256;
    const I = 128;
    const E = 6;
    var prng = std.Random.DefaultPrng.init(9);
    const rnd = prng.random();
    var gp: [E][2 * I / 8 * (H / 128) * bp3.tile_bytes + 4]u8 align(64) = undefined;
    var dp: [E][H / 8 * (I / 128) * q4.tile_bytes]u8 align(64) = undefined;
    var gs: [2 * I * (H / 128)]u16 align(64) = @splat(@bitCast(@as(f16, 0.01)));
    var ds: [H * (I / 128)]u16 align(64) = @splat(@bitCast(@as(f16, 0.01)));
    var gus: [E]bpx.XMat = undefined;
    var dns: [E]bpx.XMat = undefined;
    for (&gus, &dns, &gp, &dp) |*g, *d, *a, *b| {
        rnd.bytes(a);
        rnd.bytes(b);
        g.* = .init(.bp3, 2 * I, H, a, &gs);
        d.* = .init(.q4, H, I, b, &ds);
    }
    const l: bpx.Layer = .{ .gu = &gus, .dn = &dns };
    var x: [H]f32 = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32);
    const sel = [_]u32{ 4, 1, 5 };
    var aq: [H]i8 align(64) = undefined;
    var sum: [H / bpx.ag]i32 = undefined;
    var sc: [H / bpx.ag]f32 = undefined;
    var xr = x;
    bpx.quantRot(bpx.guSigns(l), &xr, &aq, &sum, &sc);
    var gu: [sel.len * 2 * I]f32 = undefined;
    var want: [sel.len * H]f32 = undefined;
    bpx.experts(null, l, &sel, &aq, &sum, &sc, I, H, 2, &gu, &want);
    const pool = try Pool.create(gpa, std.testing.io, 3);
    defer pool.destroy();
    for ([_]usize{ 0, 1, 3, 0 }, 0..) |t, k| {
        const r = try Runner.create(gpa, std.testing.io, t, H, I);
        defer r.destroy();
        if (k == 3) r.pool = pool;
        for (0..20) |_| {
            try r.kick(l, &sel, &x);
            r.join();
            try std.testing.expectEqualSlices(f32, &want, r.ys[0 .. sel.len * H]);
        }
        // rows: x's experts on row 1 (row 0 is noise) as on x alone, past max_n jobs
        var x2: [2 * H]f32 = undefined;
        for (x2[0..H]) |*v| v.* = rnd.floatNorm(f32);
        @memcpy(x2[H..], &x);
        var s2: [max_n + 3]u32 = undefined;
        var rw: [max_n + 3]u32 = undefined;
        for (&s2, &rw, 0..) |*e, *w, i| {
            e.* = sel[i % sel.len];
            w.* = if (i < max_n) 0 else 1;
        }
        try r.kickRows(l, &s2, &rw, &x2);
        r.join();
        for (max_n..s2.len) |i| try std.testing.expectEqualSlices(f32, want[(i % sel.len) * H ..][0..H], r.ys[i * H ..][0..H]);
    }
}

test "own threads, task counts growing and shrinking: every result bit for bit, done ends at n" {
    const gpa = std.testing.allocator;
    const bp3 = @import("../quant/bp3.zig");
    const q4 = @import("../quant/q4.zig");
    const H = 256;
    const I = 128;
    const E = 6;
    var prng = std.Random.DefaultPrng.init(9);
    const rnd = prng.random();
    var gp: [E][2 * I / 8 * (H / 128) * bp3.tile_bytes + 4]u8 align(64) = undefined;
    var dp: [E][H / 8 * (I / 128) * q4.tile_bytes]u8 align(64) = undefined;
    var gs: [2 * I * (H / 128)]u16 align(64) = @splat(@bitCast(@as(f16, 0.01)));
    var ds: [H * (I / 128)]u16 align(64) = @splat(@bitCast(@as(f16, 0.01)));
    var gus: [E]bpx.XMat = undefined;
    var dns: [E]bpx.XMat = undefined;
    for (&gus, &dns, &gp, &dp) |*g, *d, *a, *b| {
        rnd.bytes(a);
        rnd.bytes(b);
        g.* = .init(.bp3, 2 * I, H, a, &gs);
        d.* = .init(.q4, H, I, b, &ds);
    }
    const l: bpx.Layer = .{ .gu = &gus, .dn = &dns };
    var x2: [2 * H]f32 = undefined;
    for (&x2) |*v| v.* = rnd.floatNorm(f32);
    const sel3 = [_]u32{ 4, 1, 5 };
    var s2: [max_n + 3]u32 = undefined;
    var rw: [max_n + 3]u32 = undefined;
    for (&s2, &rw, 0..) |*e, *w, i| {
        e.* = sel3[i % sel3.len];
        w.* = if (i < max_n) 0 else 1;
    }
    const ref = try Runner.create(gpa, std.testing.io, 0, H, I);
    defer ref.destroy();
    for ([_]usize{ 1, 3 }) |nt| {
        const r = try Runner.create(gpa, std.testing.io, nt, H, I);
        defer r.destroy();
        const counts = [_]usize{ 1, max_n + 3, 2, max_n };
        for (0..3000) |k| {
            const n = counts[k % counts.len];
            try r.kickRows(l, s2[0..n], rw[0..n], &x2);
            r.join();
            try std.testing.expectEqual(@as(u32, @intCast(n)), r.done.load(.monotonic));
            try ref.kickRows(l, s2[0..n], rw[0..n], &x2);
            ref.join();
            try std.testing.expectEqualSlices(f32, ref.ys[0 .. n * H], r.ys[0 .. n * H]);
        }
    }
}

test "the runner takes a hidden size or expert width past 8192 (its buffers from the shapes)" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    for ([_][2]usize{ .{ 8192 + 128, 128 }, .{ 256, 8192 + 128 } }) |hi| {
        const H = hi[0];
        const I = hi[1];
        const gp = try gpa.alignedAlloc(u8, .@"64", 2 * I / 8 * (H / 128) * bpx.Kind.bp3.tileBytes() + 4);
        defer gpa.free(gp);
        const dp = try gpa.alignedAlloc(u8, .@"64", H / 8 * (I / 128) * bpx.Kind.q4.tileBytes());
        defer gpa.free(dp);
        const sc = try gpa.alignedAlloc(u16, .@"64", 2 * I * H / 128);
        defer gpa.free(sc);
        rnd.bytes(gp);
        rnd.bytes(dp);
        @memset(sc, @bitCast(@as(f16, 0.01)));
        var gus = [_]bpx.XMat{.init(.bp3, 2 * I, H, gp.ptr, sc.ptr)};
        var dns = [_]bpx.XMat{.init(.q4, H, I, dp.ptr, sc.ptr)};
        const l: bpx.Layer = .{ .gu = &gus, .dn = &dns };
        const x = try gpa.alloc(f32, H);
        defer gpa.free(x);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        const sel = [_]u32{ 0, 0 };
        const one = try Runner.create(gpa, std.testing.io, 0, H, I);
        defer one.destroy();
        try one.kick(l, &sel, x);
        one.join();
        const ys = one.ys[0 .. 2 * H];
        try std.testing.expect(std.mem.indexOfNone(f32, ys, &.{0}) != null);
        try std.testing.expectEqualSlices(f32, ys[0..H], ys[H..]);
        const r = try Runner.create(gpa, std.testing.io, 2, H, I);
        defer r.destroy();
        try r.kick(l, &sel, x);
        r.join();
        try std.testing.expectEqualSlices(f32, ys, r.ys[0 .. 2 * H]);
    }
}

test "rows past 64, rotated experts: a row with two jobs rotates once" {
    const gpa = std.testing.allocator;
    const H = 256;
    const I = 128;
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    const gp = try gpa.alignedAlloc(u8, .@"64", 2 * I / 8 * (H / 128) * bpx.Kind.bp3.tileBytes() + 4);
    defer gpa.free(gp);
    const dp = try gpa.alignedAlloc(u8, .@"64", H / 8 * (I / 128) * bpx.Kind.q4.tileBytes());
    defer gpa.free(dp);
    const sc = try gpa.alignedAlloc(u16, .@"64", 2 * I * H / 128);
    defer gpa.free(sc);
    rnd.bytes(gp);
    rnd.bytes(dp);
    @memset(sc, @bitCast(@as(f16, 0.01)));
    var gus = [_]bpx.XMat{.init(.bp3, 2 * I, H, gp.ptr, sc.ptr)};
    var dns = [_]bpx.XMat{.init(.q4, H, I, dp.ptr, sc.ptr)};
    const rt = try @import("rot.zig").Rot.init(gpa, 7, 0, H, I);
    defer gpa.free(rt.gu);
    defer gpa.free(rt.dn);
    const l: bpx.Layer = .{ .gu = &gus, .dn = &dns, .rot = rt };
    const rows = 70;
    const xs = try gpa.alloc(f32, rows * H);
    defer gpa.free(xs);
    for (xs) |*v| v.* = rnd.floatNorm(f32);
    const r = try Runner.create(gpa, std.testing.io, 0, H, I);
    defer r.destroy();
    const sel = [_]u32{ 0, 0 };
    try r.kick(l, &sel, xs[(rows - 1) * H ..][0..H]);
    r.join();
    const want = try gpa.dupe(f32, r.ys[0 .. 2 * H]);
    defer gpa.free(want);
    try r.kickRows(l, &sel, &.{ rows - 1, rows - 1 }, xs);
    r.join();
    try std.testing.expectEqualSlices(f32, want, r.ys[0 .. 2 * H]);
}
