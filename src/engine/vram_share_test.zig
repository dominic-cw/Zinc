//! A card shared with another server (issue 74), GPU tier, widened tiny model: the cap on the
//! experts' VRAM holds at start and through every growth; the keep comes off what the cache
//! is first built with and off the MTP head's experts. Set through the environment
//! (placement.keepSet, cacheMax), as serve's flags and config.json end up.
const std = @import("std");
const t = std.testing;
const hal = @import("../gpu/hal.zig");
const mem = @import("../mem/mem.zig");
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const devstep = @import("devstep.zig");
const xcache = @import("xcache.zig");
const xadapt = @import("xadapt.zig");
const placement = @import("placement.zig");
const bpx = @import("bpx.zig");
const Wide = @import("determinism_test.zig").Wide;

const MiB: u64 = 1 << 20;

const c_env = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};

fn setMiB(name: [*:0]const u8, mb: u64) void {
    var buf: [32]u8 = undefined;
    _ = c_env.setenv(name, (std.fmt.bufPrintSentinel(&buf, "{d}", .{mb}, 0) catch unreachable).ptr, 1);
}

/// No knob set from outside (serve's want fields stay null in tests).
fn clean() bool {
    for ([_][*:0]const u8{ "ZINC_VRAM_KEEP_MB", "ZINC_XCACHE_MAX_MB", "ZINC_XCACHE_MB", "ZINC_XRES_LAYERS" }) |n| if (std.c.getenv(n) != null) return false;
    return true;
}

fn unsetAll() void {
    for ([_][*:0]const u8{ "ZINC_VRAM_KEEP_MB", "ZINC_XCACHE_MAX_MB", "ZINC_XCACHE_MB", "ZINC_XRES_LAYERS" }) |n| _ = c_env.unsetenv(n);
}

/// A mocked card the ledger fills (xadapt_test's): free is what zn's accounts and `outside` leave.
fn card(total: u64, outside: u64) xadapt.Vram {
    const all = mem.vramHeld() + mem.kernels.load(.monotonic);
    return .{ .total = total, .free = total -| outside -| all };
}

test "shared card: the experts' VRAM stays under the cap as the cache grows, gets its own VRAM back, or is given a budget" {
    if (!clean()) return error.SkipZigTest;
    const gpa = t.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.Backend.vmmGranularity() == 0) return error.SkipZigTest;
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    const c = &m.cfg;
    xcache.slot_stride = 8 << 20; // 40 MiB a slot a layer (5 layers), up to 8 slots
    xcache.slab_bytes = 2 << 20;
    defer xcache.slot_stride = null;
    defer xcache.slab_bytes = 64 << 20;
    const x = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{})).?;
    defer x.deinit();
    const Lin = struct {
        var per: u64 = 0;
        fn f(_: placement.Sizes, b: u64, _: placement.Want) placement.Split {
            return .{ .slots = @intCast(@min(8, b / per)) };
        }
    };
    Lin.per = x.layers * x.stride;
    xadapt.policy = Lin.f;
    defer xadapt.policy = placement.split;
    const saved_plan = placement.current;
    defer placement.current = saved_plan;
    placement.current = null;
    const cap = 3 * Lin.per; // 120 MiB: 3 of the 8 slots the card has room for
    setMiB("ZINC_XCACHE_MAX_MB", cap / MiB);
    defer unsetAll();
    const a = try xadapt.Adapt.create(gpa, x, m, 0, .{});
    defer a.destroy();
    a.max_layers = 0;
    a.setCap(0);
    const own = mem.vram.getPtr(.streams);
    const saved_own = own.*;
    defer own.* = saved_own;
    const total = mem.vramHeld() + mem.kernels.load(.monotonic) + (1 << 30) + (400 << 20);
    const out: u64 = (1 << 30) - (664 << 20); // ~1 GiB free: room for all 8 slots
    const now0 = @import("../gov/governor.zig").nowMs();
    a.ctl.calm_since = now0;
    a.decide(now0, card(total, out));
    var now = now0 + 6000;
    a.decide(now, card(total, out));
    while (a.work(true)) {}
    try t.expectEqual(@as(usize, 3), x.quota);
    try t.expect(x.heldBytes() <= cap);
    // later polls past more calms: still the cap
    for (0..4) |_| {
        now += 6000;
        a.decide(now, card(total, out));
        while (a.work(true)) {}
    }
    try t.expect(x.heldBytes() <= cap and x.quota == 3);
    // our own VRAM takes it all, then goes: back at once, to the cap only
    own.take(900 << 20);
    now += 250;
    a.decide(now, card(total, out));
    while (a.work(true)) {}
    try t.expect(x.quota < 3);
    own.give(900 << 20);
    now += 250;
    a.decide(now, card(total, out));
    while (a.work(true)) {}
    try t.expect(x.quota == 3 and x.heldBytes() <= cap);
    // a budget set directly (bench, tests) is held to it too
    a.setBudget(1 << 30);
    while (a.work(true)) {}
    try t.expect(x.quota == 3 and x.heldBytes() <= cap);
    // another server starts in the room the cap left (free 944 -> 644 MiB, keep 512): no
    // pressure, the cache keeps its slots (the grant is not past what zn holds)
    const cuts = a.ctl.shrinks;
    now += 250;
    a.decide(now, card(total, out + (300 << 20)));
    while (a.work(true)) {}
    try t.expect(x.quota == 3 and a.ctl.shrinks == cuts);
    // past keep it is pressure again: the cache gives
    now += 250;
    a.decide(now, card(total, out + (800 << 20)));
    while (a.work(true)) {}
    try t.expect(x.quota < 3 and a.ctl.shrinks == cuts + 1);
    try reported(a, cap);
}

test "shared card: a resident layer being filled stays under the cap beside the slots" {
    if (!clean()) return error.SkipZigTest;
    const gpa = t.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.Backend.vmmGranularity() == 0) return error.SkipZigTest;
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    const c = &m.cfg;
    xcache.slot_stride = 8 << 20; // slots in whole slabs (a resident layer is its real bytes)
    xcache.slab_bytes = 2 << 20;
    defer xcache.slot_stride = null;
    defer xcache.slab_bytes = 64 << 20;
    const x = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{})).?;
    defer x.deinit();
    // the policy always wants a resident layer and every slot of the others
    const All = struct {
        var experts: usize = 0;
        fn f(_: placement.Sizes, _: u64, _: placement.Want) placement.Split {
            return .{ .layers = 1, .slots = experts };
        }
    };
    All.experts = x.experts;
    xadapt.policy = All.f;
    defer xadapt.policy = placement.split;
    const saved_fill = xadapt.fill_step;
    defer xadapt.fill_step = saved_fill;
    xadapt.fill_step = 2; // the layer fills over several steps
    const per = x.experts * x.slot_bytes;
    // the end state exactly: one resident layer, every slot of the rest
    const cap = (x.layers - 1) * x.experts * x.stride + per;
    const before = x.layers * x.experts * x.stride + per; // every slot and the layer being filled
    var buf: [32]u8 = undefined;
    _ = c_env.setenv("ZINC_XCACHE_MAX_MB", (try std.fmt.bufPrintSentinel(&buf, "{d}", .{@as(f64, @floatFromInt(cap)) / (1 << 20)}, 0)).ptr, 1);
    defer unsetAll();
    const saved_plan = placement.current;
    defer placement.current = saved_plan;
    placement.current = null;
    const a = try xadapt.Adapt.create(gpa, x, m, 0, .{});
    defer a.destroy();
    a.setBudget(1 << 30);
    var peak: u64 = 0;
    var steps: usize = 0;
    while (a.work(false) and steps < 64) : (steps += 1) peak = @max(peak, x.heldBytes() + if (a.stage != null) per else 0);
    peak = @max(peak, x.heldBytes());
    std.debug.print("shared card: filling a resident layer under a {d} KiB cap: peak {d} KiB (all slots beside it: {d} KiB)\n", .{ cap >> 10, peak >> 10, before >> 10 });
    try t.expect(a.nres == 1 and x.quota == x.experts);
    try t.expect(peak <= cap);
}

/// /zinc/stats' vram_plan names the cap (apart: the red run builds these tests on the old code).
fn reported(a: *const xadapt.Adapt, cap: u64) !void {
    try t.expectEqual(@as(?u64, cap / MiB), a.report().cache_max_mb);
}

test "shared card: the keep is a standing margin: a program that takes it makes the cache give about as much again" {
    if (!clean()) return error.SkipZigTest;
    const gpa = t.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.Backend.vmmGranularity() == 0) return error.SkipZigTest;
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    const c = &m.cfg;
    xcache.slot_stride = 8 << 20;
    xcache.slab_bytes = 2 << 20;
    defer xcache.slot_stride = null;
    defer xcache.slab_bytes = 64 << 20;
    const x = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{})).?;
    defer x.deinit();
    const Lin = struct {
        var per: u64 = 0;
        fn f(_: placement.Sizes, b: u64, _: placement.Want) placement.Split {
            return .{ .slots = @intCast(@min(8, b / per)) };
        }
    };
    Lin.per = x.layers * x.stride;
    xadapt.policy = Lin.f;
    defer xadapt.policy = placement.split;
    const saved_plan = placement.current;
    defer placement.current = saved_plan;
    placement.current = null;
    const keep: u64 = 200 * MiB;
    const a = try xadapt.Adapt.create(gpa, x, m, 0, .{ .headroom = keep });
    defer a.destroy();
    a.max_layers = 0;
    a.setCap(0);
    const total = mem.vramHeld() + mem.kernels.load(.monotonic) + 600 * MiB;
    var out: u64 = 0;
    const now0 = @import("../gov/governor.zig").nowMs();
    a.ctl.calm_since = now0;
    a.decide(now0, card(total, out));
    a.decide(now0 + 6000, card(total, out));
    while (a.work(true)) {}
    const grown = x.heldBytes();
    try t.expect(x.quota > 0 and card(total, out).free >= keep);
    // another program takes the keep: zn frees it again (and its margin)
    out += keep;
    a.decide(now0 + 6250, card(total, out));
    while (a.work(true)) {}
    const given = grown - x.heldBytes();
    std.debug.print("shared card: keep {d} MiB taken by another program: the cache gave {d} MiB more\n", .{ keep / MiB, given / MiB });
    try t.expect(given >= keep / 2 and card(total, out).free >= keep);
}

test "shared card: the cache built at start leaves the keep free" {
    if (!clean()) return error.SkipZigTest;
    const gpa = t.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const saved_plan = placement.current;
    defer placement.current = saved_plan;
    placement.current = null; // the no-plan sizing: free VRAM less 700 MiB, 256 MB steps
    defer unsetAll();
    const free = gpu.freeVram();
    if (free < 1536 * MiB) return @import("../testkit.zig").skip("needs 1.5 GiB of free VRAM", .{});
    { // unset: a cache
        const d = try devstep.Dev.init(gpa, gpu, m);
        defer d.deinit();
        try t.expect(d.xc != null);
    }
    { // a keep that leaves less than a 256 MB step past the 700 MiB: none
        setMiB("ZINC_VRAM_KEEP_MB", (free >> 20) - 700 - 100);
        const d = try devstep.Dev.init(gpa, gpu, m);
        defer d.deinit();
        try t.expect(d.xc == null);
    }
}

test "shared card: the cache built at start stays under the cap, pinned layers too" {
    if (!clean()) return error.SkipZigTest;
    const gpa = t.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    const c = &m.cfg;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const saved_plan = placement.current;
    defer placement.current = saved_plan;
    placement.current = null;
    defer unsetAll();
    // four layers pinned resident, room for two under the cap (the tiny cache is under a slab)
    const per = xcache.XCache.slotBytesBits(c.hidden_size, c.moe_inter, bpx.widest(m)) * c.num_experts;
    if (m.layers.len < 4 or gpu.freeVram() < 1536 * MiB) return @import("../testkit.zig").skip("needs 4 layers and 1.5 GiB of free VRAM", .{});
    const cap = 2 * per;
    _ = c_env.setenv("ZINC_XRES_LAYERS", "4", 1);
    var buf: [32]u8 = undefined;
    _ = c_env.setenv("ZINC_XCACHE_MAX_MB", (try std.fmt.bufPrintSentinel(&buf, "{d}", .{@as(f64, @floatFromInt(cap)) / (1 << 20)}, 0)).ptr, 1);
    const d = try devstep.Dev.init(gpa, gpu, m);
    defer d.deinit();
    const x = d.xc orelse return error.TestUnexpectedResult;
    var nres: usize = 0;
    while (nres < x.layers and x.resident(nres)) nres += 1;
    std.debug.print("shared card: 4 layers pinned, cap {d} KiB: {d} resident, {d} slots a layer, {d} KiB held\n", .{ cap >> 10, nres, x.quota, x.heldBytes() >> 10 });
    try t.expect(nres == 2 and x.heldBytes() <= cap);
}

test "shared card: the MTP head's experts wait for the keep on the GPU" {
    if (!clean()) return error.SkipZigTest;
    const gpa = t.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const mtp_x = @import("mtp_x.zig");
    defer placement.mtp_want.store(0, .monotonic);
    defer unsetAll();
    const free = gpu.freeVram();
    if (free < 1536 * MiB) return @import("../testkit.zig").skip("needs 1.5 GiB of free VRAM", .{});
    const need = free / 2;
    try t.expect(mtp_x.room(gpu, need)); // zn's own margin: half the card is plenty
    setMiB("ZINC_VRAM_KEEP_MB", (free / 2 + 64 * MiB) >> 20);
    try t.expect(!mtp_x.room(gpu, need)); // the keep's room is not the head's
    try t.expectEqual(need, placement.mtp_want.load(.monotonic)); // asked the cache instead
}

extern "c" fn zinc_cuda_buf_alloc(bytes: usize) u64;
extern "c" fn zinc_cuda_buf_free(p: u64) void;

test "shared card: the MTP head's experts get their room from the cache when it holds enough" {
    if (!clean()) return error.SkipZigTest;
    const gpa = t.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const kit = @import("../testkit.zig");
    if (hal.vulkan() or hal.metal or hal.hip or hal.Backend.vmmGranularity() == 0) return kit.skip("CUDA's driver allocator and virtual memory", .{});
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    const c = &m.cfg;
    xcache.slot_stride = 8 << 20; // 40 MiB a slot a layer (5 layers), up to 8 slots
    xcache.slab_bytes = 2 << 20;
    defer xcache.slot_stride = null;
    defer xcache.slab_bytes = 64 << 20;
    const x = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{})).?;
    defer x.deinit();
    const Lin = struct {
        var per: u64 = 0;
        fn f(_: placement.Sizes, b: u64, _: placement.Want) placement.Split {
            return .{ .slots = @intCast(@min(8, b / per)) };
        }
    };
    Lin.per = x.layers * x.stride;
    xadapt.policy = Lin.f;
    defer xadapt.policy = placement.split;
    const saved_plan = placement.current;
    defer placement.current = saved_plan;
    placement.current = null;
    const keep = 256 * MiB;
    const a = try xadapt.Adapt.create(gpa, x, m, 0, .{ .headroom = keep });
    defer a.destroy();
    a.max_layers = 0;
    a.setBudget(8 * Lin.per);
    while (a.work(true)) {}
    try t.expectEqual(@as(usize, 8), x.quota);
    xadapt.active = a;
    defer xadapt.active = null;
    a.step_tid.store(std.Thread.getCurrentId(), .monotonic); // roundDone runs on the step thread
    defer placement.mtp_want.store(0, .monotonic);
    const mtp_x = @import("mtp_x.zig");
    // the card full but for keep + the head less 100 MiB: the cache (320 MiB) has that
    const need = 96 * MiB;
    const f0 = gpu.freeVram();
    if (f0 < 1024 * MiB) return kit.skip("needs 1 GiB of free VRAM", .{});
    const filler = zinc_cuda_buf_alloc(f0 - (keep + need - 100 * MiB));
    if (filler == 0) return error.SkipZigTest;
    defer zinc_cuda_buf_free(filler);
    // the governor's poll holds the adapter's lock: the hook cannot run, nothing shrinks,
    // and the next round asks again (a lost race must not park the head)
    while (!a.mu.tryLock()) {}
    try t.expect(!mtp_x.room(gpu, need));
    a.mu.unlock();
    try t.expectEqual(@as(usize, 8), x.quota);
    try t.expect(mtp_x.room(gpu, need));
    try t.expect(x.quota < 8 and gpu.freeVram() >= keep + need);
    try t.expectEqual(@as(u64, 0), placement.mtp_want.load(.monotonic));
    // more than the cache could give: it keeps its slots, the head waits
    const q = x.quota;
    const big = gpu.freeVram() + x.heldBytes();
    try t.expect(!mtp_x.room(gpu, big));
    try t.expectEqual(q, x.quota);
    try t.expectEqual(big, placement.mtp_want.load(.monotonic));
    // slots pinned (ZINC_XCACHE_MB), no resident layers: nothing could move, so no shrink
    // is asked for (no OOM retry counted, the calm kept), round after round
    a.w.xcache_mb = 64;
    a.refused.store(false, .monotonic);
    const oom0 = a.st.oom;
    const short = (gpu.freeVram() -| keep) + 50 * MiB;
    for (0..3) |_| try t.expect(!mtp_x.room(gpu, short));
    try t.expect(a.st.oom == oom0 and !a.refused.load(.monotonic) and x.quota == q);
}
