//! The memory governor (docs/26 §5.1): a low-rate thread that reads PSI, MemAvailable, swap
//! traffic, cgroup events and free VRAM, keeps a pressure level, and walks the action
//! ladder. It changes memory only between requests: it holds the gate that serve's
//! requests take (Slots.hook), and never blocks on it.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const ladder = @import("ladder.zig");
const sample = @import("sample.zig");
const prio = @import("prio.zig");
const XLock = @import("xlock.zig").XLock;
const RowCache = @import("../engine/ple_cache.zig").RowCache;
const ways = @import("../engine/ple_cache.zig").ways;
const shutdown = @import("../sys/shutdown.zig");

pub const Level = ladder.Level;

/// Rungs, first given first. The prefix cache (batching branch) and the VRAM expert cache
/// have none yet: docs/26 §2 and §5.2.
pub const Rung = enum { ple_half, ple_min, tier, slots };

pub const Options = struct {
    caches: []const *RowCache = &.{},
    /// Session slots: set their budget (between requests); `budget` is the full one.
    slots_ctx: ?*anyopaque = null,
    set_budget: ?*const fn (*anyopaque, usize) void = null,
    budget: usize = 0,
    /// The experts' RAM tier: set its budget (between requests); `tier_budget` is the full one.
    tier_ctx: ?*anyopaque = null,
    set_tier: ?*const fn (*anyopaque, u64) void = null,
    tier_budget: u64 = 0,
    /// The experts when mlocked or floored (load.zig "locked", "cgroup"): unlocked (the
    /// floor lowered) when idle under pressure.
    experts: ?[]const u8 = null,
    floor_cg: ?@import("../sys/cgroup.zig").Cg = null,
    floor: u64 = 0,
    vram_free: ?*const fn () ?u64 = null,
    vram_keep: u64 = 512 << 20, // free below this is critical; the cache shrinks below it in one poll
    root: []const u8 = "", // fake /proc (tests)
    psi_trigger: bool = true,
    period_ms: u32 = 2000,
    /// Adaptive VRAM (engine/xadapt.zig), polled every vram_ms between the RAM ticks.
    vram_adapt: ?VramHook = null,
    /// Trunk upload left on the CPU at start: retried on the VRAM tick, gate held.
    trunk_retry: ?*const fn () bool = null,
    vram_ms: u32 = 250,
    /// Releases memory after idle_release_ms with no request, and on pause (idle.zig).
    idle: ?*Idle = null,
    idle_release_ms: u64 = 15 * 60_000,
    /// How long `pause` waits for running requests to end before reporting busy
    /// (100 s: under the CLI's 120 s socket timeout, so the user hears busy, not a timeout).
    pause_deadline_ms: u64 = 100_000,
};

/// `pause`: paused; busy (a request still ran at the deadline, nothing released);
/// failed (no idle unit here, or the experts are still being copied into RAM).
pub const PauseResult = enum { paused, busy, failed };
const Idle = @import("idle.zig").Idle;

/// decide: read free VRAM, set a budget; apply: work toward it while no request runs
/// (bounded; true if more is left); json: its state for /health.
pub const VramHook = struct {
    ctx: *anyopaque,
    decide: *const fn (*anyopaque, now_ms: u64) void,
    apply: *const fn (*anyopaque) bool,
    json: *const fn (*anyopaque, std.mem.Allocator) anyerror![]u8,
};

const Snap = struct {
    r: sample.Reading = .{},
    x: sample.Rates = .{},
    raw: u2 = 0,
    vram: ?u64 = null,
    triggers: u64 = 0,
};

pub const Governor = struct {
    /// The shrink watermark (gov/vram.zig Config.headroom): vram_keep's default.
    pub const headroom_bytes: u64 = 512 << 20;
    io: std.Io,
    o: Options,
    cfg: ladder.Config = .{},
    lad: ladder.Ladder,
    rungs: [4]Rung = undefined,
    reader: sample.Reader,
    prev: ?sample.Reading = null,
    psi_fd: ?libc.fd_t = null,
    xl: ?XLock = null,
    gate: std.atomic.Value(u32) = .init(0), // requests in flight, or gov_held: the governor
    level: std.atomic.Value(u8) = .init(0),
    idle_since: std.atomic.Value(u64) = .init(0),
    shrinks: u64 = 0,
    grows: u64 = 0,
    mu: std.atomic.Mutex = .unlocked,
    snap: Snap = .{},
    stop: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    pub fn init(io: std.Io, o: Options) Governor {
        var g: Governor = .{ .io = io, .o = o, .lad = .{ .rungs = 0 }, .reader = sample.Reader.init(io, o.root) };
        var n: u8 = 0;
        if (o.caches.len > 0) {
            g.rungs[n] = .ple_half;
            g.rungs[n + 1] = .ple_min;
            n += 2;
        }
        if (o.set_tier != null and o.tier_budget > 0) {
            g.rungs[n] = .tier;
            n += 1;
        }
        if (o.set_budget != null) {
            g.rungs[n] = .slots;
            n += 1;
        }
        g.lad.rungs = n;
        // --ram: the budget plan owns the RAM numbers; the ladder only acts on real pressure
        if (@import("../engine/ram_budget.zig").current != null) {
            g.cfg.target = @import("../engine/ram_budget.zig").ladder_target;
            g.cfg.green = @import("../engine/ram_budget.zig").ladder_target;
        }
        if (o.experts) |e| g.xl = .{ .bytes = e, .cg = o.floor_cg, .floor = o.floor };
        if (libc.getenv("ZINC_GOV_IDLE_MIN")) |v| if (std.fmt.parseInt(u64, std.mem.span(v), 10)) |m| {
            g.cfg.idle_unlock_ms = m * 60_000;
        } else |_| {};
        g.idle_since.store(nowMs(), .monotonic);
        if (o.psi_trigger and o.root.len == 0) g.psi_fd = armTrigger();
        return g;
    }

    pub fn start(g: *Governor) void {
        g.thread = std.Thread.spawn(.{}, loop, .{g}) catch null;
    }

    /// Stop the thread and wait for it (a stop wakes its sleep).
    pub fn halt(g: *Governor) void {
        g.stop.store(true, .release);
        _ = shutdown.wake(); // the poll in wait() must not sleep out its period
        if (g.thread) |t| t.join();
        g.thread = null;
    }

    pub fn deinit(g: *Governor) void {
        g.halt();
        if (g.psi_fd) |fd| _ = libc.close(fd);
        if (g.xl) |*x| x.deinit();
    }

    pub fn hook(g: *Governor) @import("../server/slots.zig").Slots.Hook {
        return .{ .ctx = g, .enter = enterHook, .leave = leaveHook, .spare = spareHook };
    }

    fn spareHook(p: *anyopaque) bool {
        return spare(@ptrCast(@alignCast(p)));
    }

    /// Whether speculative work (a draft prefill) may start: pressure level ok, the
    /// server awake (a draft never wakes a paused or released one) and no governor action.
    pub fn spare(g: *Governor) bool {
        if (g.level.load(.monotonic) != @backingInt(Level.ok)) return false;
        if (g.o.idle) |i| if (i.state.load(.acquire) != .active) return false;
        return g.gate.load(.monotonic) != gov_held;
    }

    fn enterHook(p: *anyopaque) void {
        enter(@ptrCast(@alignCast(p)));
    }
    fn leaveHook(p: *anyopaque) void {
        leave(@ptrCast(@alignCast(p)));
    }

    const gov_held = std.math.maxInt(u32);

    /// A request starts (others may be running: the scheduler): wait out a governor
    /// action, then lock the experts again if needed.
    pub fn enter(g: *Governor) void {
        while (true) {
            const n = g.gate.load(.monotonic);
            if (n != gov_held and g.gate.cmpxchgWeak(n, n + 1, .acquire, .monotonic) == null) break;
            if (n == gov_held) std.Io.sleep(g.io, .fromMilliseconds(1), .awake) catch {};
        }
        if (g.o.idle) |i| i.wake();
        if (g.xl) |*x| _ = x.relock(g.level.load(.monotonic) == @backingInt(Level.ok));
    }

    /// Free RAM and VRAM now (`zn pause`): wait up to `deadline_ms` for running
    /// requests, retrying the gate every 5 ms; then `busy` without pausing.
    pub fn pause(g: *Governor, deadline_ms: u64) PauseResult {
        const i = g.o.idle orelse return .failed;
        const t0 = nowMs();
        while (!g.tryGate()) {
            if (nowMs() -| t0 >= deadline_ms) return .busy;
            std.Io.sleep(g.io, .fromMilliseconds(5), .awake) catch {};
        }
        defer g.gate.store(0, .release);
        i.release(.paused);
        return if (i.state.load(.acquire) == .paused) .paused else .failed;
    }

    /// Undo pause or idle (`zn resume`); a request does it too.
    pub fn @"resume"(g: *Governor) bool {
        const i = g.o.idle orelse return false;
        i.wake();
        g.idle_since.store(nowMs(), .monotonic);
        return true;
    }

    pub fn leave(g: *Governor) void {
        g.idle_since.store(nowMs(), .monotonic);
        var n = g.gate.load(.monotonic); // an unpaired leave must not wrap to gov_held
        while (n != 0 and n != gov_held) n = g.gate.cmpxchgWeak(n, n - 1, .release, .monotonic) orelse break;
    }

    /// No request running: hold the gate (stored back to 0 after).
    fn tryGate(g: *Governor) bool {
        return g.gate.cmpxchgStrong(0, gov_held, .acquire, .monotonic) == null;
    }

    fn loop(g: *Governor) void {
        _ = prio.set(.helper); // not SCHED_IDLE: it must run when the desktop is busy
        var last: u64 = 0;
        while (!g.stop.load(.acquire)) {
            const fired = g.wait();
            if (g.stop.load(.acquire) or shutdown.requested()) break;
            const now = nowMs();
            if (g.o.trunk_retry) |r| _ = g.trunkTick(r);
            if (g.o.vram_adapt) |h| g.vramTick(h, now);
            if (!fired and now -| last < g.o.period_ms) continue;
            last = now;
            g.tick(fired, now);
        }
    }

    /// The VRAM budget's poll; between requests the governor applies it (gate held).
    pub fn vramTick(g: *Governor, h: VramHook, now: u64) void {
        h.decide(h.ctx, now);
        if (!g.tryGate()) return; // a request runs: its steps apply it
        defer g.gate.store(0, .release);
        _ = h.apply(h.ctx);
    }

    /// The trunk retry: only with the gate held (no request running); a request
    /// blocks on the gate rather than stepping onto matrices mid-upload.
    pub fn trunkTick(g: *Governor, r: *const fn () bool) bool {
        if (!g.tryGate()) return false;
        defer g.gate.store(0, .release);
        return r();
    }

    /// Sleep a period, or less if the PSI trigger fires; whether it fired.
    fn wait(g: *Governor) bool {
        if (@import("builtin").os.tag == .windows) return @import("../sys/win_mem.zig").waitLow(if (g.o.vram_adapt != null or g.o.trunk_retry != null) @min(g.o.period_ms, g.o.vram_ms) else g.o.period_ms);
        // -1 fds are skipped; a Ctrl+C wakes it through the self-pipe. Slice the
        // sleep (20 ms) so halt()/stop is seen promptly even before install() wrote
        // the pipe... (the pipe byte also wakes us, but only if fd() >= 0).
        var pfd = [_]libc.pollfd{
            .{ .fd = g.psi_fd orelse -1, .events = libc.POLL.PRI, .revents = 0 },
            .{ .fd = shutdown.fd(), .events = libc.POLL.IN, .revents = 0 },
        };
        const ms = if (g.o.vram_adapt != null or g.o.trunk_retry != null) @min(g.o.period_ms, g.o.vram_ms) else g.o.period_ms;
        var left: i32 = @intCast(ms);
        while (left > 0) {
            const slice = @min(left, 20);
            const n = libc.poll(&pfd, 2, slice);
            if (n > 0) return pfd[0].revents & libc.POLL.PRI != 0;
            if (g.stop.load(.acquire) or shutdown.requested()) return false;
            left -= slice;
        }
        return false;
    }

    /// One poll: read, classify, act. `now` in ms.
    pub fn tick(g: *Governor, trigger: bool, now: u64) void {
        const r = g.reader.take(now) orelse return;
        const x = if (g.prev) |p| sample.rates(p, r) else sample.Rates{};
        g.prev = r;
        const unlocked = if (g.xl) |*l| !l.locked.load(.acquire) else false;
        // unlocked experts count as available, but a request takes them back
        // and the warm start's experts copy will take its share
        const held = (if (unlocked) g.xl.?.bytes.len else 0) + @import("../engine/warm.zig").pendingBytes();
        const s: ladder.Sample = .{ .now_ms = now, .avail = r.mem.avail -| held, .some10 = r.p.some10, .full10 = r.p.full10, .trigger = trigger, .swapin = x.swapin, .cg_high = x.cg_high, .cg_max = x.cg_max, .regrow = g.regrow() };
        const a = g.lad.step(g.cfg, s);
        g.level.store(@backingInt(g.lad.level), .monotonic);
        // released (idle, paused): the caches are at 0 and wake restores them as they were
        const released = if (g.o.idle) |i| i.state.load(.acquire) != .active else false;
        if (a != .none and !released and g.tryGate()) {
            g.apply(a);
            g.lad.applied(a, now);
            g.gate.store(0, .release);
        }
        if (g.xl) |*l| if (!unlocked and ladder.unlockIdle(g.cfg, g.lad.level, now -| g.idle_since.load(.monotonic)) and g.tryGate()) {
            _ = l.unlock();
            g.gate.store(0, .release);
        };
        if (g.o.idle) |i| if (g.o.idle_release_ms > 0 and i.state.load(.acquire) == .active and now -| g.idle_since.load(.monotonic) >= g.o.idle_release_ms and g.tryGate()) {
            i.release(.idle);
            g.gate.store(0, .release);
        };
        const vram = if (g.o.vram_free) |f| f() else null;
        while (!g.mu.tryLock()) std.atomic.spinLoopHint();
        defer g.mu.unlock();
        g.snap = .{ .r = r, .x = x, .raw = ladder.raw(g.cfg, s), .vram = vram, .triggers = g.snap.triggers + @intFromBool(trigger) };
    }

    /// Bytes undoing the current top rung would take.
    fn regrow(g: *const Governor) u64 {
        if (g.lad.rung == 0) return 0;
        var total: u64 = 0;
        for (g.o.caches) |c| total += c.data.len;
        return switch (g.rungs[g.lad.rung - 1]) {
            .ple_half => total / 2,
            .ple_min => total * 3 / ways,
            .tier => g.o.tier_budget / 2, // the hottest half comes back
            .slots => 0, // slots refill as conversations come
        };
    }

    fn apply(g: *Governor, a: ladder.Action) void {
        const up = a == .shrink;
        const rung = g.rungs[if (up) g.lad.rung else g.lad.rung - 1];
        if (up) g.shrinks += 1 else g.grows += 1;
        switch (rung) {
            .ple_half => for (g.o.caches) |c| c.setWays(if (up) ways / 2 else ways),
            .ple_min => for (g.o.caches) |c| c.setWays(if (up) 1 else ways / 2),
            .tier => g.o.set_tier.?(g.o.tier_ctx.?, if (up) g.o.tier_budget / 2 else g.o.tier_budget),
            .slots => g.o.set_budget.?(g.o.slots_ctx.?, if (up) 0 else g.o.budget),
        }
    }

    /// Free VRAM's level against `vram_keep` (here the 512 MiB headroom): below it the
    /// cache is already shrinking, so critical is transient, not permanent at the level.
    fn vramLevel(g: *const Governor, free: u64) Level {
        return if (free < g.o.vram_keep) .critical else if (free < 2 * g.o.vram_keep) .tight else .ok;
    }

    /// The level string for /health at a given free figure (0 keep: always ok).
    pub fn vramLevelAt(keep: u64, free: u64) Level {
        if (keep == 0) return .ok;
        return if (free < keep) .critical else if (free < 2 * keep) .tight else .ok;
    }

    /// The state as a JSON object, for /health and the stats endpoint.
    pub fn json(g: *Governor, alloc: std.mem.Allocator) ![]u8 {
        while (!g.mu.tryLock()) std.atomic.spinLoopHint();
        const s = g.snap;
        g.mu.unlock();
        const xs = if (g.xl) |*l| (if (l.locked.load(.acquire)) "locked" else "unlocked") else "n/a";
        const ple_ways = if (g.o.caches.len > 0) g.o.caches[0].live.load(.monotonic) else 0;
        var vbuf: [96]u8 = undefined;
        const vram = if (s.vram) |v| try std.fmt.bufPrint(&vbuf, "{d},\"vram_level\":\"{s}\"", .{ v, @tagName(g.vramLevel(v)) }) else "null";
        const va = if (g.o.vram_adapt) |h| try h.json(h.ctx, alloc) else try alloc.dupe(u8, "null");
        defer alloc.free(va);
        var ib: [512]u8 = undefined;
        var iw: std.Io.Writer = .fixed(&ib);
        if (g.o.idle) |i| i.json(&iw) catch {} else iw.writeAll("null") catch {};
        return std.fmt.allocPrint(alloc, "{{\"idle\":{s},\"level\":\"{s}\",\"raw\":{d},\"rung\":{d},\"rungs\":{d},\"shrinks\":{d},\"grows\":{d},\"mem_available\":{d},\"mem_total\":{d},\"swap_free\":{d},\"psi_some10\":{d:.2},\"psi_full10\":{d:.2},\"psi_trigger\":{},\"psi_events\":{d},\"swapin_per_s\":{d:.0},\"swapout_per_s\":{d:.0},\"majflt_per_s\":{d:.0},\"cgroup_high\":{d},\"cgroup_max\":{d},\"ple_ways\":{d},\"experts\":\"{s}\",\"idle_s\":{d},\"vram_free\":{s},\"vram_adapt\":{s}}}", .{
            iw.buffered(),                                     @tagName(g.lad.level), s.raw,             g.lad.rung,   g.lad.rungs,  g.shrinks,        g.grows,
            s.r.mem.avail,                                     s.r.mem.total,         s.r.mem.swap_free, s.r.p.some10, s.r.p.full10, g.psi_fd != null, s.triggers,
            s.x.swapin,                                        s.x.swapout,           s.x.majflt,        s.r.ev.high,  s.r.ev.max,   ple_ways,         xs,
            (nowMs() -| g.idle_since.load(.monotonic)) / 1000, vram,                  va,
        });
    }
};

/// A PSI trigger: 500 ms stalled in a 2 s window (a 1 s window needs privilege). Null if refused.
fn armTrigger() ?libc.fd_t {
    if (@import("builtin").os.tag == .windows) return null; // wait() uses a memory resource notification
    const fd = libc.open("/proc/pressure/memory", .{ .ACCMODE = .RDWR, .NONBLOCK = true, .CLOEXEC = true }); // CLOEXEC: not into tool sandboxes
    if (fd < 0) return null;
    const t = "some 500000 2000000";
    if (libc.write(fd, t, t.len + 1) < 0) {
        _ = libc.close(fd);
        return null;
    }
    return fd;
}

pub fn nowMs() u64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1000 + @as(u64, @intCast(ts.nsec)) / 1_000_000;
}

test {
    _ = @import("governor_test.zig");
    _ = @import("vram.zig");
}

test "vram_level is not permanently critical at the 512 MiB headroom" {
    const MiB: u64 = 1 << 20;
    try std.testing.expectEqual(Level.critical, Governor.vramLevelAt(Governor.headroom_bytes, 300 * MiB));
    try std.testing.expectEqual(Level.tight, Governor.vramLevelAt(Governor.headroom_bytes, 512 * MiB));
    try std.testing.expectEqual(Level.tight, Governor.vramLevelAt(Governor.headroom_bytes, 700 * MiB));
    try std.testing.expectEqual(Level.ok, Governor.vramLevelAt(Governor.headroom_bytes, 1024 * MiB));
    try std.testing.expectEqual(Level.ok, Governor.vramLevelAt(Governor.headroom_bytes, 2048 * MiB));
    try std.testing.expectEqual(Level.ok, Governor.vramLevelAt(0, 0));
}
