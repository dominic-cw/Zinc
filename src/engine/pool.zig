const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const mat = @import("mat.zig");
const os = @import("../sys/os.zig");

/// Time a wait spins before sleeping (~0.5 ms): long enough to bridge a decode layer's
/// GPU phase, so the next dispatch does not pay a futex wake. A time, not a pause count:
/// PAUSE is ~140 cycles on Skylake/Kaby Lake but a few cycles elsewhere, so 40000 pauses
/// was ~1.3 ms there and far less on a short-PAUSE core.
pub const spin_budget_ns: u64 = 500 * std.time.ns_per_us;
const spin_check_every: u64 = 128; // pauses between clock checks

/// A spin wait against a monotonic clock, checked every `spin_check_every` pauses so
/// the clock call stays rare. `expired` pauses; it returns true once the budget is spent.
pub const Spin = struct {
    t0: u64,
    now_fn: *const fn () u64 = os.monoNs,
    n: u64 = 0,
    spent: bool = false,

    pub fn init(now_fn: *const fn () u64) Spin {
        return .{ .t0 = now_fn(), .now_fn = now_fn };
    }

    /// One pause; true (and latched) once the time budget is spent. Does not pause then.
    pub fn expired(s: *Spin) bool {
        if (s.spent) return true;
        s.n += 1;
        if (s.n % spin_check_every == 0 and s.now_fn() -| s.t0 >= spin_budget_ns) {
            s.spent = true;
            return true;
        }
        std.atomic.spinLoopHint();
        return false;
    }
};

/// Spin until `cond` holds: yield every 64 pauses (as ple_cache), and yield instead of
/// spinning past the time budget, so a long wait is bounded and never burns a core.
fn spinUntil(pool: *Pool, cond: *const fn (*anyopaque) bool, ctx: *anyopaque) void {
    var s = Spin.init(os.monoNs);
    var pauses: u64 = 0;
    while (!cond(ctx)) {
        pauses += 1;
        if (pauses % 64 == 0) {
            _ = pool.f2_gave_up.fetchAdd(1, .monotonic);
            std.Thread.yield() catch {};
        } else if (s.expired()) std.Thread.yield() catch {};
    }
}

/// Task index of a job being set up: no index is below it, so nothing can be claimed.
const closed: u64 = std.math.maxInt(u32);

const topo = @import("../gov/topo.zig");

/// Thread i (the caller is 0) on physical core i (sysfs topology): `.core` lets it use both
/// SMT siblings, `.cpu` only the first. On by default (`zn bench experts` on a loaded box:
/// 378 vs 608 us a layer; 16 threads on the SMT siblings 767): the caller (the step thread)
/// stays unpinned, core 0 left to it, so threads it starts later are not held to one core.
pub const Pin = enum { off, core, cpu };

/// .core unless ZINC_PIN=0 (or off); ZINC_PIN=cpu: .cpu. Tests: off (their pools run side by side).
pub fn pinFromEnv() Pin {
    const v = std.mem.span(libc.getenv("ZINC_PIN") orelse return if (@import("builtin").is_test) .off else .core);
    if (std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "off")) return .off;
    return if (std.mem.eql(u8, v, "cpu")) .cpu else .core;
}

/// Worker threads for row-parallel matvecs. Idle workers sleep on a futex.
pub const Pool = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    threads: []std.Thread,
    epoch: std.atomic.Value(u32) = .init(0),
    done: std.atomic.Value(u32) = .init(0), // tasks finished in this job
    next: std.atomic.Value(u64) = .init(0), // job epoch << 32 | next task index
    n_tasks: std.atomic.Value(u32) = .init(0),
    func: *const fn (*anyopaque, usize) void = undefined,
    ctx: *anyopaque = undefined,
    stop: bool = false,
    f2_gave_up: std.atomic.Value(u64) = .init(0), // runThen f2 spins that yielded (tests)
    bg: ?u32 = null, // epoch of a started job not waited for (start), its tasks
    bg_n: u32 = 0,

    /// `n_threads` counts the calling thread, so it spawns `n_threads - 1` workers. If a spawn
    /// fails, the workers already started are stopped and everything is freed once.
    pub fn create(gpa: std.mem.Allocator, io: std.Io, n_threads: usize) !*Pool {
        return createPinned(gpa, io, n_threads, pinFromEnv(), false);
    }

    /// With `caller`, the calling thread is pinned to core 0 too, for good.
    pub fn createPinned(gpa: std.mem.Allocator, io: std.Io, n_threads: usize, pin: Pin, caller: bool) !*Pool {
        const self = try gpa.create(Pool);
        errdefer gpa.destroy(self);
        const threads = try gpa.alloc(std.Thread, n_threads -| 1);
        errdefer gpa.free(threads);
        self.* = .{ .io = io, .gpa = gpa, .threads = threads[0..0] }; // grows as workers start
        var cores: [topo.max_cpus]topo.Mask = undefined;
        const n_cores = if (pin == .off) 0 else topo.cores(io, &cores);
        const on = n_cores >= n_threads; // one core each, or none pinned
        if (on) {
            // interleave cores across L3 caches (CCDs) so partial dispatches use both CCDs and double aggregate L3
            var l3g: [topo.max_cpus]topo.Mask = undefined;
            const ng = topo.l3(io, &l3g);
            if (ng >= 2) {
                var reordered: [topo.max_cpus]topo.Mask = undefined;
                var used: [topo.max_cpus]bool = @splat(false);
                var out_n: usize = 0;
                var picked = true;
                while (out_n < n_cores and picked) {
                    picked = false;
                    for (l3g[0..ng]) |grp| {
                        for (cores[0..n_cores], 0..) |cm, ci| {
                            if (!used[ci] and cm.intersectWith(grp).count() > 0) {
                                reordered[out_n] = cm;
                                out_n += 1;
                                used[ci] = true;
                                picked = true;
                                break;
                            }
                        }
                    }
                }
                for (cores[0..n_cores], 0..) |cm, ci| if (!used[ci]) {
                    reordered[out_n] = cm;
                    out_n += 1;
                };
                @memcpy(cores[0..n_cores], reordered[0..n_cores]);
            }
        }
        for (cores[0..n_cores]) |*m| if (pin == .cpu) {
            m.* = topo.first(m.*);
        };
        if (on and caller) _ = topo.pin(cores[0]);
        for (threads, 1..) |*t, i| {
            t.* = std.Thread.spawn(.{}, worker, .{ self, if (on) cores[i] else null }) catch |e| {
                self.stopWorkers();
                return e;
            };
            self.threads = threads[0 .. self.threads.len + 1];
        }
        return self;
    }

    fn stopWorkers(self: *Pool) void {
        self.stop = true;
        _ = self.epoch.fetchAdd(1, .release);
        self.io.futexWake(u32, &self.epoch.raw, std.math.maxInt(u32));
        for (self.threads) |t| t.join();
    }

    pub fn destroy(self: *Pool) void {
        self.finish();
        self.stopWorkers();
        self.gpa.free(self.threads);
        self.gpa.destroy(self);
    }

    /// Run `func(ctx, i)` for i in [0, n_tasks) across all threads; returns when all are done.
    /// It waits for the tasks, not the workers: a worker that wakes late finds the job taken.
    pub fn run(self: *Pool, n_tasks: usize, ctx: *anyopaque, func: *const fn (*anyopaque, usize) void) void {
        self.finish();
        if (n_tasks <= 1 or self.threads.len == 0) {
            for (0..n_tasks) |i| func(ctx, i);
            return;
        }
        const e = self.post(n_tasks, ctx, func, n_tasks - 1);
        self.drain(e);
        self.wait(@intCast(n_tasks));
    }

    /// run without waiting: the workers take the tasks, finish (or the next run) waits for
    /// them; ctx must live until then. With no workers the tasks run here.
    pub fn start(self: *Pool, n_tasks: usize, ctx: *anyopaque, func: *const fn (*anyopaque, usize) void) void {
        self.finish();
        if (n_tasks == 0 or self.threads.len == 0) {
            for (0..n_tasks) |i| func(ctx, i);
            return;
        }
        self.bg = self.post(n_tasks, ctx, func, n_tasks);
        self.bg_n = @intCast(n_tasks);
    }

    /// Wait for start's tasks, taking what is left of them.
    pub fn finish(self: *Pool) void {
        const e = self.bg orelse return;
        self.bg = null;
        self.drain(e);
        self.wait(self.bg_n);
    }

    /// Publish a job and wake `wake` workers; its epoch.
    fn post(self: *Pool, n_tasks: usize, ctx: *anyopaque, func: *const fn (*anyopaque, usize) void, wake: usize) u32 {
        const e = self.epoch.load(.monotonic) +% 1;
        // Close the last job before changing n_tasks: a late worker holding its counter
        // would otherwise check its index against the new count and claim a task again.
        self.next.store(@as(u64, e) << 32 | closed, .release);
        self.n_tasks.store(@intCast(n_tasks), .release);
        self.func = func;
        self.ctx = ctx;
        self.done.store(0, .monotonic);
        self.next.store(@as(u64, e) << 32, .release);
        self.epoch.store(e, .release);
        // as many workers as there are tasks beyond the caller's own
        self.io.futexWake(u32, &self.epoch.raw, @intCast(@min(wake, self.threads.len)));
        return e;
    }

    fn wait(self: *Pool, n: u32) void {
        var s = Spin.init(os.monoNs);
        while (true) {
            const d = self.done.load(.acquire);
            if (d == n) break;
            if (!s.expired()) continue;
            self.io.futexWaitUncancelable(u32, &self.done.raw, d);
        }
    }

    /// Take tasks of job `e` until there are none; a task is claimed by moving the counter.
    fn drain(self: *Pool, e: u32) void {
        while (true) {
            const v = self.next.load(.acquire);
            if (@as(u32, @truncate(v >> 32)) != e) return; // another job
            const i: u32 = @truncate(v);
            const n = self.n_tasks.load(.acquire); // job e's count if the claim below succeeds
            if (i >= n) return;
            if (self.next.cmpxchgWeak(v, v + 1, .acq_rel, .acquire) != null) continue;
            self.func(self.ctx, i);
            if (self.done.fetchAdd(1, .acq_rel) + 1 == n) self.io.futexWake(u32, &self.done.raw, 1);
        }
    }

    fn worker(self: *Pool, core: ?topo.Mask) void {
        if (core) |m| _ = topo.pin(m);
        var seen: u32 = 0;
        while (true) {
            var s = Spin.init(os.monoNs);
            while (self.epoch.load(.acquire) == seen) {
                if (!s.expired()) continue;
                self.io.futexWaitUncancelable(u32, &self.epoch.raw, seen);
            }
            seen = self.epoch.load(.acquire);
            if (self.stop) return;
            self.drain(seen);
        }
    }

    /// run(n, f), then f2 for i in [0, n) in the same dispatch: f2's task i starts once f's
    /// tasks of group i / g (g of them) are done, so no barrier between the two.
    pub fn runThen(self: *Pool, n: usize, g: usize, ctx: *anyopaque, f: *const fn (*anyopaque, usize) void, f2: *const fn (*anyopaque, usize) void) void {
        const T = struct {
            pool: *Pool,
            n: usize,
            g: usize,
            ctx: *anyopaque,
            f: *const fn (*anyopaque, usize) void,
            f2: *const fn (*anyopaque, usize) void,
            left: [64]std.atomic.Value(u32), // f's unfinished tasks a group
            fn work(p: *anyopaque, t: usize) void {
                const j: *@This() = @ptrCast(@alignCast(p));
                if (t < j.n) { // every f task is claimed before any f2 task: no deadlock
                    j.f(j.ctx, t);
                    _ = j.left[t / j.g].fetchSub(1, .release);
                    return;
                }
                const i = t - j.n;
                const C = struct {
                    left: *std.atomic.Value(u32),
                    fn holds(q: *anyopaque) bool {
                        const c: *@This() = @ptrCast(@alignCast(q));
                        return c.left.load(.acquire) == 0;
                    }
                };
                var holds: C = .{ .left = &j.left[i / j.g] };
                spinUntil(j.pool, C.holds, &holds);
                j.f2(j.ctx, i);
            }
        };
        if (g == 0 or n % g != 0 or n / g > 64) {
            self.run(n, ctx, f);
            return self.run(n, ctx, f2);
        }
        var t: T = .{ .pool = self, .n = n, .g = g, .ctx = ctx, .f = f, .f2 = f2, .left = undefined };
        for (t.left[0 .. n / g]) |*l| l.* = .init(@intCast(g));
        self.run(2 * n, &t, T.work);
    }

    pub fn matvec(self: *Pool, m: mat.Mat, x: []const f32, y: []f32) void {
        self.matvecOutput(m, x, null, y);
    }

    pub fn matvecGather(self: *Pool, m: mat.Mat, x: []const f32, row_ids: []const u32, y: []f32) void {
        std.debug.assert(row_ids.len == y.len);
        self.matvecOutput(m, x, row_ids, y);
    }

    fn matvecOutput(self: *Pool, m: mat.Mat, x: []const f32, row_ids: ?[]const u32, y: []f32) void {
        const Job = struct {
            m: mat.Mat,
            x: []const f32,
            y: []f32,
            chunk: usize,
            n: usize,
            row_ids: ?[]const u32,
            fn work(p: *anyopaque, i: usize) void {
                const j: *@This() = @ptrCast(@alignCast(p));
                const r0 = i * j.chunk;
                const r1 = @min(j.n, r0 + j.chunk);
                if (j.row_ids) |ids| {
                    mat.matvecGather(j.m, j.x, ids[r0..r1], j.y[r0..r1]);
                } else mat.matvecRange(j.m, j.x, j.y, r0, r1);
            }
        };
        const n = if (row_ids) |ids| ids.len else m.rows;
        if (n == 0) return;
        const want = @min(n, (self.threads.len + 1) * 4);
        var job: Job = .{ .m = m, .x = x, .y = y, .chunk = (n + want - 1) / want, .n = n, .row_ids = row_ids };
        self.run((n + job.chunk - 1) / job.chunk, &job, Job.work);
    }
};

test "Pool.matvec equals the serial kernel" {
    const gpa = std.testing.allocator;
    const pool = try Pool.create(gpa, std.testing.io, 4);
    defer pool.destroy();
    var prng = std.Random.DefaultPrng.init(7);
    const rows = 37;
    const cols = 50;
    var w: [rows * cols]f32 = undefined;
    var x: [cols]f32 = undefined;
    for (&w) |*v| v.* = prng.random().floatNorm(f32);
    for (&x) |*v| v.* = prng.random().floatNorm(f32);
    const m: mat.Mat = .{ .enc = .f32, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(&w) };
    var a: [rows]f32 = undefined;
    var b: [rows]f32 = undefined;
    mat.matvec(m, &x, &a);
    for (0..50) |_| {
        @memset(&b, 0);
        pool.matvec(m, &x, &b);
        try std.testing.expectEqualSlices(f32, &a, &b);
    }
}

test "runThen: each second task sees its group's first tasks done" {
    const gpa = std.testing.allocator;
    const pool = try Pool.create(gpa, std.testing.io, 6);
    defer pool.destroy();
    const J = struct {
        a: [48]std.atomic.Value(u32),
        ok: std.atomic.Value(u32),
        g: usize,
        fn f(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            if (i % 5 == 0) for (0..300) |_| std.atomic.spinLoopHint();
            j.a[i].store(1, .release);
        }
        fn f2(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const g0 = i / j.g * j.g;
            for (j.a[g0..][0..j.g]) |*x| if (x.load(.acquire) != 1) return;
            _ = j.ok.fetchAdd(1, .monotonic);
        }
    };
    for (0..2000) |round| {
        const g: usize = 1 + round % 4;
        const n = g * (1 + round % 12);
        var j: J = .{ .a = @splat(.init(0)), .ok = .init(0), .g = g };
        pool.runThen(n, g, &j, J.f, J.f2);
        try std.testing.expectEqual(@as(u32, @intCast(n)), j.ok.load(.monotonic));
    }
}

test "started jobs run every task once, waited for by finish or the next run" {
    const gpa = std.testing.allocator;
    const pool = try Pool.create(gpa, std.testing.io, 4);
    defer pool.destroy();
    const Job = struct {
        hits: [24]std.atomic.Value(u32) = @splat(.init(0)),
        fn work(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            for (0..100 * (i % 4)) |_| std.atomic.spinLoopHint();
            _ = j.hits[i].fetchAdd(1, .monotonic);
        }
    };
    for (0..2000) |round| {
        var a: Job = .{};
        var b: Job = .{};
        const n = 1 + round % 24;
        pool.start(n, &a, Job.work);
        if (round % 2 == 0) pool.finish() else pool.run(n, &b, Job.work);
        for (a.hits[0..n]) |h| try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
        for (b.hits[0..n]) |h| try std.testing.expectEqual(@as(u32, @intCast(round % 2)), h.load(.monotonic));
    }
}

test "every task of every job runs exactly once, whatever the task count" {
    const gpa = std.testing.allocator;
    const pool = try Pool.create(gpa, std.testing.io, 6);
    defer pool.destroy();
    const Job = struct {
        hits: [40]std.atomic.Value(u32),
        fn work(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            _ = j.hits[i].fetchAdd(1, .monotonic);
            if (i % 3 == 0) for (0..200) |_| std.atomic.spinLoopHint(); // uneven tasks
        }
    };
    for (0..3000) |round| {
        const n = 2 + round % 39;
        var job: Job = .{ .hits = @splat(.init(0)) };
        pool.run(n, &job, Job.work);
        for (job.hits[0..n]) |h| try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
        for (job.hits[n..]) |h| try std.testing.expectEqual(@as(u32, 0), h.load(.monotonic));
    }
}

test "spin budget is a time, not a pause count (fake clock)" {
    const Fake = struct {
        var step: u64 = 0;
        var now_ns: std.atomic.Value(u64) = .init(0);
        fn now() u64 {
            return now_ns.fetchAdd(step, .monotonic);
        }
    };
    // step = fake ns between clock checks (128 pauses): ~46 ns/pause (Kaby Lake PAUSE
    // ~140 cycles), ~3 ns (a short PAUSE), and a very short one. Expiry must land at
    // ~0.5 ms of fake time in every case, at very different pause counts.
    var counts: [3]u64 = undefined;
    for ([_]u64{ 5888, 384, 64 }, 0..) |step, k| {
        Fake.step = step;
        Fake.now_ns.store(0, .monotonic);
        var s: Spin = .{ .t0 = 0, .now_fn = Fake.now };
        var pauses: u64 = 0;
        while (!s.expired()) pauses += 1;
        counts[k] = pauses;
        const elapsed = Fake.now_ns.load(.monotonic);
        try std.testing.expect(elapsed >= spin_budget_ns);
        try std.testing.expect(elapsed < spin_budget_ns + 2 * step);
        try std.testing.expect(pauses > 0);
    }
    try std.testing.expect(counts[0] < counts[1] and counts[1] < counts[2]);
}

test "runThen: f2 stops spinning past the time budget behind a slow f" {
    const gpa = std.testing.allocator;
    const pool = try Pool.create(gpa, std.testing.io, 3);
    defer pool.destroy();
    const J = struct {
        io: std.Io,
        ok: std.atomic.Value(u32) = .init(0),
        fn f(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            if (i == 0) std.Io.sleep(j.io, .fromMilliseconds(3), .awake) catch {};
        }
        fn f2(p: *anyopaque, _: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            _ = j.ok.fetchAdd(1, .monotonic);
        }
    };
    var j: J = .{ .io = std.testing.io };
    const before = pool.f2_gave_up.load(.monotonic);
    const t0 = os.monoNs();
    pool.runThen(4, 2, &j, J.f, J.f2);
    const elapsed = os.monoNs() - t0;
    try std.testing.expectEqual(@as(u32, 4), j.ok.load(.monotonic));
    try std.testing.expect(elapsed >= 3 * std.time.ns_per_ms);
    try std.testing.expect(pool.f2_gave_up.load(.monotonic) > before);
}

test "a pinned pool runs every task (or runs unpinned where it cannot pin)" {
    const pool = try Pool.createPinned(std.testing.allocator, std.testing.io, 2, .core, false);
    defer pool.destroy();
    const Job = struct {
        n: std.atomic.Value(u32) = .init(0),
        fn work(p: *anyopaque, _: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            _ = j.n.fetchAdd(1, .monotonic);
        }
    };
    var job: Job = .{};
    pool.run(10, &job, Job.work);
    try std.testing.expectEqual(@as(u32, 10), job.n.load(.monotonic));
}
