//! The expert cache beside four decoding streams (D5): zn's own VRAM is not pressure,
//! another program's is. GPU tier: the widened tiny model, a 40 MiB slot a layer, the
//! governor's VRAM poll as serve runs it. The card the controller polls is the test seam
//! (hal.fake_card: an outside holding, as in vram_share_test), never the real card's
//! reading: this GPU is shared, and in batch28 a real 0-bytes-free reading mid-decode
//! shrank the cache 8->3 and failed this test (merge-logs run-1213-063221).
const std = @import("std");
const testing = std.testing;
const hal = @import("../gpu/hal.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const Gpu = @import("../engine/gpu.zig").Gpu;
const offload = @import("../engine/offload.zig");
const devstep = @import("../engine/devstep.zig");
const xcache = @import("../engine/xcache.zig");
const xadapt = @import("../engine/xadapt.zig");
const placement = @import("../engine/placement.zig");
const gov = @import("../gov/governor.zig");
const mem = @import("../mem/mem.zig");
const dt = @import("../engine/determinism_test.zig");
const sch = @import("scheduler_test.zig");

const MiB: u64 = 1 << 20;

/// The card memInfo reports (hal.fake_card, read by the poll): `outside` is the other
/// program's holding, the ledger fills the rest — as vram_share_test's card() builds it.
/// The test moves `outside` to inject and release the other program.
var card: hal.FakeCard = .{ .total = 0, .outside = 0 };

fn otherMoves(by: i64) void {
    if (by >= 0) card.outside += @intCast(by) else card.outside -|= @intCast(-by); // saturating: releasing more than held floors at 0
}

test "otherMoves saturates at zero instead of wrapping the outside holding" {
    card = .{ .total = 100, .outside = 5 };
    otherMoves(-10); // more released than held: the holding floors at 0, never wraps
    try testing.expectEqual(@as(u64, 0), card.outside);
    otherMoves(10);
    try testing.expectEqual(@as(u64, 10), card.outside);
}

test "hal.fake_card is in the test runner's global snapshot, so a leak fails the test" {
    const kit = @import("../testkit.zig");
    const saved = hal.fake_card;
    defer hal.fake_card = saved;
    card = .{ .total = 1234567, .outside = 7654321 };
    hal.fake_card = &card;
    var set_hash: ?u64 = null;
    for (0..64) |i| {
        const g = kit.zincTestGlobal(i) orelse break;
        if (std.mem.eql(u8, g.name, "hal.fake_card")) set_hash = g.hash;
    }
    hal.fake_card = null;
    var null_hash: ?u64 = null;
    for (0..64) |i| {
        const g = kit.zincTestGlobal(i) orelse break;
        if (std.mem.eql(u8, g.name, "hal.fake_card")) null_hash = g.hash;
    }
    try testing.expect(set_hash != null); // tracked at all (the entry exists)
    try testing.expect(set_hash != null_hash); // and setting it moves the snapshot
}

/// Budget -> slots a layer by the cache's real stride (no resident layers).
const Lin = struct {
    var per: u64 = 1;
    var max: usize = 0;
    fn f(_: placement.Sizes, b: u64, _: placement.Want) placement.Split {
        return .{ .slots = @intCast(@min(max, b / per)) };
    }
};

/// Wait up to `ms` for the cache to reach `cond` against `q` slots a layer.
fn waitQuota(x: *const xcache.XCache, comptime cond: enum { eq, lt }, q: usize, ms: u64) bool {
    var waited: u64 = 0;
    while (waited < ms) : (waited += 50) {
        if (if (cond == .eq) x.quota == q else x.quota < q) return true;
        std.Io.sleep(testing.io, .fromMilliseconds(50), .awake) catch {};
    }
    return false;
}

test "VRAM: four streams keep the expert cache's slots; another program's VRAM takes them, its release gives them back" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip or hal.Backend.vmmGranularity() == 0) return @import("../testkit.zig").skip("CUDA's driver allocator and virtual memory", .{});
    xcache.slot_stride = 8 * MiB;
    xcache.slab_bytes = 2 << 20;
    defer xcache.slot_stride = null;
    defer xcache.slab_bytes = 64 << 20;
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    const dev = try devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    const x = dev.xc orelse return error.SkipZigTest;
    Lin.per = x.layers * x.stride;
    Lin.max = x.experts;
    xadapt.policy = Lin.f;
    defer xadapt.policy = placement.split;
    const saved_plan = placement.current;
    defer placement.current = saved_plan;
    placement.current = null;
    const a = try xadapt.Adapt.create(gpa, x, m, 0, .{ .calm_ms = 1000, .headroom = 512 * MiB });
    defer a.destroy();
    a.max_layers = 0;
    a.setCap(0);
    xadapt.active = a;
    defer xadapt.active = null;
    hal.oom_hook = xadapt.oomHook;
    defer hal.oom_hook = null;

    const set: @import("slots.zig").Settings = .{ .max_context = 4096, .gpu = gpu, .dev = dev, .prefill_chunk = 4 };
    var slots = try Slots.init(gpa, m, set, 4, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    try s.start();
    defer s.stop();
    { // kernels load at their first launch (the driver's VRAM): before the card is filled
        var one = [_]sch.Client{.{ .prompt = sch.long[0..6], .max = 8 }};
        defer one[0].got.deinit(gpa);
        try sch.runAll(s, m, &one);
    }
    // the controller polls the test's card, not the shared one: an outside holding that
    // leaves 1 GiB free over the ledger, however busy the real GPU is (the cache's own
    // slabs still allocate for real, so the card needs room for those)
    // outside starts at the kernels figure decide() adds on top of the ledger, so its
    // computed outside is 0 here and moves byte for byte with the other program's holding
    card = .{ .total = mem.vramHeld() + mem.kernels.load(.monotonic) + 1024 * MiB, .outside = mem.kernels.load(.monotonic) };
    hal.fake_card = &card;
    defer hal.fake_card = null;
    var g = gov.Governor.init(testing.io, .{ .vram_adapt = a.hook(), .psi_trigger = false, .period_ms = 3_600_000, .vram_ms = 50 });
    slots.hook = g.hook();
    defer slots.hook = null;
    g.start();
    defer g.deinit();
    // every slot fits with room to spare (320 MiB of 1 GiB)
    try testing.expect(waitQuota(x, .eq, x.experts, 3000));
    const full = x.quota;

    const st0 = a.st;
    for (0..3) |_| {
        var one = [_]sch.Client{.{ .prompt = sch.long[0..8], .max = 64 }};
        defer one[0].got.deinit(gpa);
        try sch.runAll(s, m, &one);
    }
    std.debug.print("VRAM own: 1 stream: slots {d} -> {d}, shrinks {d}, oom retries {d}\n", .{ full, x.quota, a.st.shrinks - st0.shrinks, a.st.oom - st0.oom });
    for (0..3) |_| {
        var cs: [4]sch.Client = undefined;
        for (&cs, 0..) |*c, i| c.* = .{ .prompt = sch.long[0 .. 6 + i * 3], .max = 64 };
        defer for (&cs) |*c| c.got.deinit(gpa);
        try sch.runAll(s, m, &cs);
        for (&cs) |*c| try testing.expectEqual(@as(?anyerror, null), c.err);
    }
    std.debug.print("VRAM own: +4 streams: slots {d} -> {d}, shrinks {d}, oom retries {d}, max batch {d}\n", .{ full, x.quota, a.st.shrinks - st0.shrinks, a.st.oom - st0.oom, s.max_batch });
    try testing.expect(s.max_batch >= 2 and s.bd.?.steps > 0); // they decoded together on the device
    try testing.expectEqual(st0.shrinks, a.st.shrinks); // not even for a moment
    try testing.expectEqual(st0.oom, a.st.oom);
    try testing.expectEqual(full, x.quota);

    // another program takes the mocked card down to 96 MiB under keep: the cache gives back
    otherMoves((1024 - 96) * MiB);
    try testing.expect(waitQuota(x, .lt, full, 2000));
    std.debug.print("VRAM own: another program: slots {d} -> {d}\n", .{ full, x.quota });
    // it leaves: after the calm, the slots come back
    otherMoves(-@as(i64, @intCast((1024 - 96) * MiB))); // back to the start
    try testing.expect(waitQuota(x, .eq, full, 5000));
}
