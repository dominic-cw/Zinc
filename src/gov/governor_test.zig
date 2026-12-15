const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const t = std.testing;
const gov = @import("governor.zig");
const sample = @import("sample.zig");
const xlock = @import("xlock.zig");
const RowCache = @import("../engine/ple_cache.zig").RowCache;

const Fake = struct {
    tmp: std.testing.TmpDir,
    buf: [256]u8 = undefined,
    root: []const u8 = "",

    fn init(f: *Fake) !void {
        f.tmp = t.tmpDir(.{});
        try sample.fakeRoot(t.io, f.tmp.dir);
        f.root = try std.fmt.bufPrint(&f.buf, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    }

    /// RAM and stall: `avail_gb` available, `some10` % stalled.
    fn set(f: *Fake, avail_gb: u64, some10: f32) !void {
        var b: [256]u8 = undefined;
        const m = try std.fmt.bufPrint(&b, "MemTotal: 31876328 kB\nMemAvailable: {d} kB\nSwapFree: 0 kB\n", .{avail_gb << 20});
        try f.tmp.dir.writeFile(t.io, .{ .sub_path = "proc/meminfo", .data = m });
        var p: [256]u8 = undefined;
        const s = try std.fmt.bufPrint(&p, "some avg10={d:.2} avg60=0.00 avg300=0.00 total=1\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=1\n", .{some10});
        try f.tmp.dir.writeFile(t.io, .{ .sub_path = "proc/pressure/memory", .data = s });
    }
};

const Budget = struct {
    b: usize = 100,
    fn set(p: *anyopaque, b: usize) void {
        const x: *Budget = @ptrCast(@alignCast(p));
        x.b = b;
    }
};

test "governor: shrinks rung by rung under pressure, grows back when calm" {
    var f: Fake = .{ .tmp = undefined };
    try f.init();
    defer f.tmp.cleanup();
    const c = (try RowCache.create(1 << 20, 256, 0)).?;
    defer c.destroy();
    var bud: Budget = .{};
    const caches = [_]*RowCache{c};
    var g = gov.Governor.init(t.io, .{ .caches = &caches, .slots_ctx = &bud, .set_budget = Budget.set, .budget = 100, .root = f.root });
    defer g.deinit();
    try t.expectEqual(@as(u8, 3), g.lad.rungs);
    try f.set(3, 0); // tight: under the 4 GiB target
    g.tick(false, 10_000);
    try t.expectEqual(gov.Level.tight, g.lad.level);
    try t.expectEqual(@as(u32, 4), c.live.load(.monotonic));
    g.tick(true, 12_000); // the trigger: critical, next rung at once
    try t.expectEqual(gov.Level.critical, g.lad.level);
    try t.expectEqual(@as(u32, 1), c.live.load(.monotonic));
    // a request holds the gate: the governor waits
    g.enter();
    g.tick(false, 14_000);
    try t.expectEqual(@as(usize, 100), bud.b);
    g.leave();
    g.tick(false, 16_000);
    try t.expectEqual(@as(usize, 0), bud.b);
    const j = try g.json(t.allocator);
    defer t.allocator.free(j);
    try t.expect(std.mem.indexOf(u8, j, "\"level\":\"critical\"") != null);
    try t.expect(std.mem.indexOf(u8, j, "\"rung\":3") != null);
    try f.set(20, 0); // calm
    var now: u64 = 18_000;
    while (now < 400_000) : (now += 2000) g.tick(false, now);
    try t.expectEqual(gov.Level.ok, g.lad.level);
    try t.expectEqual(@as(u8, 0), g.lad.rung);
    try t.expectEqual(@as(u32, 8), c.live.load(.monotonic));
    try t.expectEqual(@as(usize, 100), bud.b);
    try t.expectEqual(@as(u64, 3), g.shrinks);
    try t.expectEqual(@as(u64, 3), g.grows);
}

test "governor: RAM the warm start's experts copy will take is not available" {
    var f: Fake = .{ .tmp = undefined };
    try f.init();
    defer f.tmp.cleanup();
    var g = gov.Governor.init(t.io, .{ .root = f.root });
    defer g.deinit();
    try f.set(5, 0); // above the 4 GiB target
    g.tick(false, 1000);
    try t.expectEqual(gov.Level.ok, g.lad.level);
    const warm = @import("../engine/warm.zig");
    defer warm.reset();
    warm.plan(@as([*]const u8, @ptrFromInt(1 << 30))[0 .. 2 << 30], .copy); // never run
    g.tick(false, 3000);
    try t.expectEqual(gov.Level.tight, g.lad.level);
}

test "governor: overlapping requests (the scheduler) both get in; the governor waits for both" {
    var f: Fake = .{ .tmp = undefined };
    try f.init();
    defer f.tmp.cleanup();
    var bud: Budget = .{};
    var g = gov.Governor.init(t.io, .{ .slots_ctx = &bud, .set_budget = Budget.set, .budget = 100, .root = f.root });
    defer g.deinit();
    g.enter();
    // a second request while the first decodes: it must not wait for the first to end
    var done: std.atomic.Value(bool) = .init(false);
    const S = struct {
        fn run(gg: *gov.Governor, d: *std.atomic.Value(bool)) void {
            gg.enter();
            d.store(true, .release);
        }
    };
    const th = try std.Thread.spawn(.{}, S.run, .{ &g, &done });
    var waited: usize = 0;
    while (!done.load(.acquire) and waited < 5000) : (waited += 1) try std.Io.sleep(t.io, .fromMilliseconds(2), .awake);
    const got_in = done.load(.acquire);
    if (!got_in) g.leave(); // unblock it so the thread ends
    th.join();
    try t.expect(got_in);
    try f.set(3, 0);
    g.tick(true, 10_000); // critical, but one request still runs
    g.leave();
    g.tick(true, 12_000);
    try t.expectEqual(@as(usize, 100), bud.b);
    g.leave();
    var now: u64 = 14_000;
    while (now < 20_000 and bud.b == 100) : (now += 2000) g.tick(true, now);
    try t.expectEqual(@as(usize, 0), bud.b);
}

test "governor: idle experts unlock under pressure and lock again on a request" {
    var f: Fake = .{ .tmp = undefined };
    try f.init();
    defer f.tmp.cleanup();
    const len = 1 << 20;
    const m = try vmem.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer vmem.munmap(m);
    if (!xlock.lockOnFault(m)) return error.SkipZigTest;
    defer _ = xlock.munlock(m);
    var g = gov.Governor.init(t.io, .{ .experts = m, .root = f.root });
    defer g.deinit();
    g.cfg.idle_unlock_ms = 0;
    try f.set(20, 0); // plenty: stay locked
    g.tick(false, 1000);
    try t.expect(g.xl.?.locked.load(.monotonic));
    try f.set(3, 6);
    g.tick(false, 3000);
    try t.expect(!g.xl.?.locked.load(.monotonic));
    g.enter();
    try t.expect(g.xl.?.locked.load(.monotonic));
    g.tick(false, 5000); // busy: no unlock mid-request
    try t.expect(g.xl.?.locked.load(.monotonic));
    g.leave();
}

test "governor: a cgroup floor is lowered when idle under pressure, set again on a request" {
    var f: Fake = .{ .tmp = undefined };
    try f.init();
    defer f.tmp.cleanup();
    for ([_][]const u8{ "memory.min", "memory.low" }) |n| {
        var b: [64]u8 = undefined;
        try f.tmp.dir.writeFile(t.io, .{ .sub_path = try std.fmt.bufPrint(&b, "sys/fs/cgroup/app.scope/{s}", .{n}), .data = "5000\n" });
    }
    const cg = @import("../sys/cgroup.zig").Cg.self(f.root).?;
    var buf: [4096]u8 = undefined;
    var g = gov.Governor.init(t.io, .{ .experts = &buf, .floor_cg = cg, .floor = 5000, .root = f.root });
    defer g.deinit();
    g.cfg.idle_unlock_ms = 0;
    try f.set(3, 6);
    g.tick(false, 3000);
    try t.expect(!g.xl.?.locked.load(.monotonic));
    try t.expectEqual(@as(u64, 0), cg.floor());
    g.enter();
    try t.expectEqual(@as(u64, 5000), cg.floor());
    g.leave();
}

test "governor: the VRAM hook decides every poll and applies only between requests" {
    const H = struct {
        decided: u32 = 0,
        applied: u32 = 0,
        fn decide(p: *anyopaque, _: u64) void {
            const h: *@This() = @ptrCast(@alignCast(p));
            h.decided += 1;
        }
        fn apply(p: *anyopaque) bool {
            const h: *@This() = @ptrCast(@alignCast(p));
            h.applied += 1;
            return false;
        }
        fn json(_: *anyopaque, a: std.mem.Allocator) anyerror![]u8 {
            return a.dupe(u8, "{\"slabs\":3}");
        }
    };
    var h: H = .{};
    var g = gov.Governor.init(t.io, .{ .psi_trigger = false, .root = "/nonexistent", .vram_adapt = .{ .ctx = &h, .decide = H.decide, .apply = H.apply, .json = H.json } });
    defer g.deinit();
    const hook = g.o.vram_adapt.?;
    g.vramTick(hook, 1);
    try t.expect(h.decided == 1 and h.applied == 1);
    g.enter(); // a request runs: decided, not applied (its steps apply it)
    g.vramTick(hook, 2);
    try t.expect(h.decided == 2 and h.applied == 1);
    g.leave();
    g.vramTick(hook, 3);
    try t.expectEqual(@as(u32, 2), h.applied);
    const j = try g.json(t.allocator);
    defer t.allocator.free(j);
    try t.expect(std.mem.indexOf(u8, j, "\"vram_adapt\":{\"slabs\":3}") != null);
}

const Tier = struct {
    b: u64 = 1000,
    fn set(p: *anyopaque, b: u64) void {
        const x: *Tier = @ptrCast(@alignCast(p));
        x.b = b;
    }
};

test "governor: the trunk retry runs only between requests, under the gate" {
    var g = gov.Governor.init(t.io, .{ .psi_trigger = false, .root = "/nonexistent" });
    defer g.deinit();
    const S = struct {
        var calls: u32 = 0;
        fn run() bool {
            calls += 1;
            return true;
        }
    };
    g.enter(); // a request runs: the retry must not upload under it
    try t.expect(!g.trunkTick(S.run));
    try t.expectEqual(@as(u32, 0), S.calls);
    g.leave();
    try t.expect(g.trunkTick(S.run));
    try t.expectEqual(@as(u32, 1), S.calls);
    try t.expectEqual(@as(u32, 0), g.gate.load(.monotonic)); // gate handed back
}

test "governor: a rung shrinks the experts' tier to half and gives it back" {
    var f: Fake = .{ .tmp = undefined };
    try f.init();
    defer f.tmp.cleanup();
    var tier: Tier = .{};
    var g = gov.Governor.init(t.io, .{ .tier_ctx = &tier, .set_tier = Tier.set, .tier_budget = 1000, .root = f.root });
    defer g.deinit();
    try t.expectEqual(@as(u8, 1), g.lad.rungs);
    try f.set(3, 0); // tight: under the 4 GiB target
    g.tick(false, 10_000);
    try t.expectEqual(@as(u64, 500), tier.b);
    try f.set(20, 0);
    var now: u64 = 12_000;
    while (now < 400_000) : (now += 2000) g.tick(false, now);
    try t.expectEqual(@as(u64, 1000), tier.b);
}

test "governor: pause while a request runs is busy, then pauses after it ends" {
    const Idle = @import("idle.zig").Idle;
    var idle: Idle = .{};
    defer idle.deinit();
    var g = gov.Governor.init(t.io, .{ .psi_trigger = false, .root = "/nonexistent", .idle = &idle });
    defer g.deinit();
    g.enter();
    try t.expectEqual(gov.PauseResult.busy, g.pause(50));
    try t.expectEqual(@import("idle.zig").State.active, idle.state.load(.acquire));
    g.leave();
    try t.expectEqual(gov.PauseResult.paused, g.pause(50));
    try t.expectEqual(@import("idle.zig").State.paused, idle.state.load(.acquire));
}

test "idle: wake restores the ladder's PLE ways and the current VRAM cap, not the old ones" {
    const Idle = @import("idle.zig").Idle;
    const xadapt = @import("../engine/xadapt.zig");
    const c = (try RowCache.create(1 << 20, 256, 0)).?;
    defer c.destroy();
    var a: xadapt.Adapt = undefined; // only the cap fields are used
    a.ceiling = .init(xadapt.none);
    a.cap = .init(xadapt.none);
    a.released = .init(false);
    xadapt.active = &a;
    defer xadapt.active = null;
    const placement = @import("../engine/placement.zig");
    const saved_plan = placement.current; // setCap maps the cap through the plan
    placement.current = null;
    defer placement.current = saved_plan;
    const caches = [_]*RowCache{c};
    var idle: Idle = .{ .caches = &caches };
    a.setCap(1 << 30); // admin cap before
    c.setWays(2); // the ladder's PLE rung
    idle.release(.idle);
    try t.expectEqual(@as(u32, 0), c.live.load(.monotonic));
    try t.expectEqual(@as(u64, 0), a.ceiling.load(.monotonic));
    a.setCap(2 << 30); // the admin changes it while released: the ceiling stays 0
    try t.expectEqual(@as(u64, 0), a.ceiling.load(.monotonic));
    idle.wake();
    try t.expectEqual(@as(u32, 2), c.live.load(.monotonic)); // not 8
    try t.expectEqual(@as(u64, 2 << 30), a.ceiling.load(.monotonic)); // the new cap
    idle.deinit();
}
