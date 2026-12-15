//! The VRAM ledger against the driver on the tiny model: what the accounts take is what free
//! VRAM loses, and frees give it back. GPU tier (tools/test_runner/tiers.zig).
const std = @import("std");
const testing = std.testing;
const mem = @import("mem.zig");
const hal = @import("../gpu/hal.zig");
const engine = @import("../engine/model.zig");
const Gpu = engine.Gpu;
const devstep = engine.devstep;
const BatchDev = @import("../engine/batch_dev.zig").BatchDev;
const xcache = @import("../engine/xcache.zig");
const argmax = @import("../tok/sampler.zig").argmax;
const tiny = engine.testdata;

const accounts = std.enums.values(mem.Vram);

fn snap() [accounts.len]u64 {
    var s: [accounts.len]u64 = undefined;
    for (accounts, &s) |a, *x| x.* = mem.vram.getPtrConst(a).get();
    return s;
}

fn sum(s: [accounts.len]u64) u64 {
    var n: u64 = 0;
    for (s) |x| n += x;
    return n;
}

fn free() u64 {
    return hal.Backend.memInfo().?.free;
}

/// The device step decoding one stream (its mirror on first use), two batched streams, and an
/// expert cache of the real expert shape: what serve holds besides the trunk.
const Setup = struct {
    dev: *devstep.Dev,
    bd: BatchDev,
    sts: [3]engine.State,
    x: *xcache.XCache,

    fn make(gpa: std.mem.Allocator, gpu: *Gpu, m: *const engine.Model) !Setup {
        var s: Setup = undefined;
        s.dev = try devstep.Dev.init(gpa, gpu, m);
        for (&s.sts) |*st| {
            st.* = try engine.State.init(gpa, m);
            st.gpu = gpu;
        }
        var tok = argmax((try m.prefill(&s.sts[0], &.{ 11, 22, 33, 44, 55 }, true, null)).?);
        try s.dev.push(&s.sts[0]);
        for (0..8) |_| tok = argmax((try s.dev.step(m, &s.sts[0], tok, true, null)).?);
        try s.dev.pull(&s.sts[0]);
        s.bd = BatchDev.init(gpa, s.dev, m);
        s.bd.margin = 0;
        for (s.sts[1..]) |*st| {
            _ = try m.prefill(st, &.{ 7, 7, 7 }, true, null);
            try s.bd.attach(st);
        }
        s.x = (try xcache.XCache.init(gpa, gpu, 2, 64, 2048, 512, 64 << 20, 8, .{})).?;
        try hal.Backend.syncStream(gpu.stream);
        return s;
    }

    fn drop(s: *Setup) void {
        s.x.deinit();
        for (s.sts[1..]) |*st| s.bd.detach(st) catch {};
        s.bd.deinit();
        s.dev.deinit();
        for (&s.sts) |*st| st.deinit();
    }
};

test "VRAM ledger: accounts follow the driver's free VRAM on the tiny model; frees give back" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return @import("../testkit.zig").noGpu("no GPU", .{});
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return @import("../testkit.zig").skip("CUDA's virtual memory counts the expert slabs", .{});
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var m = try engine.Model.init(gpa, &ckpt, tiny.config);
    defer m.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;

    // no room asked: every trunk matrix stays on the CPU (the ledger's RAM trunk); then all fit
    _ = try engine.offload.upload(gpu, &m, .{ .reserve = 1 << 50 });
    try testing.expectEqual(engine.offload.needed(&m), mem.ram.getPtrConst(.trunk).get());
    const t0 = snap();
    _ = try engine.offload.upload(gpu, &m, .{ .reserve = 0 });
    try testing.expectEqual(@as(u64, 0), mem.ram.getPtrConst(.trunk).get());
    const t1 = snap();
    try testing.expect(t1[@backingInt(mem.Vram.trunk)] > t0[@backingInt(mem.Vram.trunk)]);
    try testing.expectEqual(t0[@backingInt(mem.Vram.untagged)], t1[@backingInt(mem.Vram.untagged)]);

    // once to warm up: kernels load at their first launch, and that VRAM is the driver's
    var w = try Setup.make(gpa, gpu, &m);
    w.drop();

    // free VRAM is the machine's: another program may move it, so up to three tries
    var tries: usize = 0;
    while (true) : (tries += 1) {
        const f0 = free();
        const l0 = snap();
        const un0 = mem.vram.getPtrConst(.untagged).taken.load(.monotonic);
        var s = try Setup.make(gpa, gpu, &m);
        const f1 = free();
        const l1 = snap();
        // no ledger work a token: after a warm step, 16 more take fewer than one a token (a
        // buffer that grows by doubling may take one; a buffer a token would be 16 or 32)
        try s.dev.push(&s.sts[0]);
        var tok = argmax((try s.dev.step(&m, &s.sts[0], 9, true, null)).?);
        const ops0 = hal.ledger.ops.load(.monotonic);
        for (0..16) |_| tok = argmax((try s.dev.step(&m, &s.sts[0], tok, true, null)).?);
        const per = hal.ledger.ops.load(.monotonic) - ops0;
        try s.dev.pull(&s.sts[0]);
        try testing.expect(per < 16);
        s.drop();
        const l2 = snap();
        // every allocation of the step, the streams and the cache named its account (one
        // freed before this snapshot too: `taken` never goes down)
        try testing.expectEqual(un0, mem.vram.getPtrConst(.untagged).taken.load(.monotonic));
        // frees give back exactly what was taken, account by account (scratch that grew
        // stays with the Gpu: its quantized-input slots are keyed by device address)
        for (accounts, l0, l2) |a, x, y| if (a == .scratch) try testing.expect(y >= x) else try testing.expectEqual(x, y);
        for ([_]mem.Vram{ .step, .mirror, .streams, .experts }) |a| try testing.expect(l1[@backingInt(a)] > l0[@backingInt(a)]);
        const took = sum(l1) - sum(l0);
        const fell = f0 -| f1;
        // the driver hands out whole 2 MiB pages: a few of them, and 1/32, of slack
        const tol = (8 << 20) + took / 32;
        std.debug.print("ledger: took {d} B, free VRAM fell {d} B (tolerance {d}); untagged {d} B; {d} allocations and frees over 16 steps\n", .{ took, fell, tol, l1[@backingInt(mem.Vram.untagged)] - l0[@backingInt(mem.Vram.untagged)], per });
        try testing.expect(took > 48 << 20); // the slabs alone (~60 MiB): not a vacuous comparison
        if (@max(took, fell) - @min(took, fell) <= tol) break;
        if (tries == 2) return error.TestUnexpectedResult;
    }
}

test "VRAM ledger: a pinned host ring, touched, and RssAnon (staging is counted apart)" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return @import("../testkit.zig").noGpu("no GPU", .{});
    defer gpu.deinit();
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const Rss = struct {
        anon: u64,
        file: u64,
        shmem: u64,
        fn now() @This() {
            var buf: [8 * 1024]u8 = undefined;
            const t = mem.selfStatus(&buf);
            return .{ .anon = mem.field(t, "RssAnon").?, .file = mem.field(t, "RssFile").?, .shmem = mem.field(t, "RssShmem").? };
        }
    };
    const n = 64 << 20;
    const st0 = mem.ram.getPtrConst(.staging).get();
    const r0 = Rss.now();
    var ring = try hal.Backend.allocHostRing(n);
    defer hal.Backend.freeHostRing(&ring);
    const p: [*]u8 = @ptrCast(ring.host_ptr.?);
    for (0..n / 4096) |i| p[i * 4096] = 1; // every page touched
    const r1 = Rss.now();
    try testing.expectEqual(st0 + n, mem.ram.getPtrConst(.staging).get());
    const d = struct {
        fn of(a: u64, b: u64) i64 {
            return @as(i64, @intCast(b)) - @as(i64, @intCast(a));
        }
    };
    std.debug.print("pinned ring of {d} MiB ({s}): RssAnon {d} KiB, RssFile {d} KiB, RssShmem {d} KiB\n", .{ n >> 20, if (hal.vulkan()) "vulkan" else "cuda", @divTrunc(d.of(r0.anon, r1.anon), 1024), @divTrunc(d.of(r0.file, r1.file), 1024), @divTrunc(d.of(r0.shmem, r1.shmem), 1024) });
    // the ledger takes staging out of RssAnon's sum (mem.zig: anon = false): it must not be there
    try testing.expect(d.of(r0.anon, r1.anon) < n / 4);
}

test "VRAM ledger: NVML's figure for zn covers its accounts and the kernels (the context row)" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return @import("../testkit.zig").noGpu("no GPU", .{});
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return @import("../testkit.zig").skip("NVML counts CUDA's contexts", .{});
    const nvml = @import("../server/nvml.zig");
    const pv0 = nvml.procVram() orelse return @import("../testkit.zig").skip("NVML lists no figure for this process", .{});
    const p = try hal.Backend.allocFor(.scratch, 64 << 20);
    defer hal.Backend.free(p);
    const pv = nvml.procVram().?;
    const own = mem.vramHeld() + mem.kernels.load(.monotonic);
    std.debug.print("NVML: {d} MiB for zn ({d} before 64 MiB more), accounts and kernels {d} MiB, context {d} MiB\n", .{ pv >> 20, pv0 >> 20, own >> 20, (pv -| own) >> 20 });
    try testing.expect(pv >= own);
    var buf: [mem.max_rows]mem.Row = undefined;
    const rs = mem.rows(&buf, .{}, .{ .proc_vram = pv });
    try testing.expectEqualStrings("context", rs[1].name);
    try testing.expectEqual(@as(?u64, pv - own), rs[1].held);
}
