const std = @import("std");
const testing = std.testing;
const pf = @import("prefetch.zig");
const bpx = @import("bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const Mat = @import("mat.zig").Mat;
const filemap = @import("filemap.zig");
const safetensors = @import("../pack/safetensors.zig");
const xtier = @import("xtier.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn envGuard(name: [*:0]const u8, value: ?[*:0]const u8) void {
    if (value) |v| _ = setenv(name, v, 1) else _ = unsetenv(name);
}

test "lifetime: every router is an owned copy (layer 0 too); freeing the owner's and destroying before the experts is safe" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const L = 3;
    var ls: [L]bpx.Layer = undefined;
    for (&ls) |*l| l.* = try layer(a, 16, 256, 128);
    // the owner's router buffers, freed below while the threads are still running
    const owned = try gpa.alloc(u8, L * 16 * 32 * 2);
    @memset(owned, 0x3c);
    var rs: [L]Mat = undefined;
    for (&rs, 0..) |*r, li| r.* = .{ .enc = .bf16, .rows = 16, .cols = 32, .data = owned[li * 16 * 32 * 2 ..][0 .. 16 * 32 * 2] };
    // small hidden: create's x is 32 wide, so the leader copies 32 floats from a.handoff's x below
    const ah = try pf.Ahead.create(gpa, testing.io, &ls, &rs, 4, 32, .{ .threads = 3, .min_pct = 0 });
    // the documented lifetime: the prefetcher owns its router copies (layer 0 included - the old
    // code left its data empty), so the owner's may go now; the model's expert bytes are pointed
    // into by the layer copies, so destroy (join) comes before arena.deinit
    gpa.free(owned);
    for (ah.routers) |r| try testing.expectEqual(@as(usize, 16 * 32 * 2), r.data.len);
    const xs: [32]f32 = @splat(0.01);
    const sel = [_]u32{ 1, 2, 3, 4 };
    ah.handoff(0, &xs, null, &sel); // posts layer 1: the leader predicts from routers[1], the owned copy
    ah.release();
    var spins: usize = 0;
    while (ah.tag[1].load(.acquire) == 0 and spins < 10_000_000) : (spins += 1) std.atomic.spinLoopHint();
    try testing.expect(spins < 10_000_000);
    for (ah.pred[pf.max_k..][0..4]) |e| try testing.expect(e < 16); // real predictions, not maxInt padding
    // keep the threads busy a little, then destroy: joins before the arena (ls' bytes) is freed
    for (0..64) |tok| {
        for (0..L) |li| {
            ah.handoff(li, &xs, null, &sel);
            ah.release();
        }
        _ = tok;
    }
    ah.destroy();
}

test "predict picks the router's top experts, best first" {
    inline for (.{ 96, 128 }) |H| try predictCase(H); // matvec, then the bf16 kernel
}

fn predictCase(comptime H: usize) !void {
    const E = 64;
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    var w: [E * H]u16 = undefined;
    var x: [H]f32 = undefined;
    for (&w) |*v| v.* = safetensors.f32ToBf16(r.floatNorm(f32));
    for (&x) |*v| v.* = r.floatNorm(f32);
    const m: Mat = .{ .enc = .bf16, .rows = E, .cols = H, .data = std.mem.sliceAsBytes(&w) };
    var logits: [E]f32 = undefined;
    var got: [16]u32 = undefined;
    pf.predict(m, &x, &logits, &got);
    // reference: f64 dot products, every expert sorted
    var ref: [E]f64 = undefined;
    var order: [E]u32 = undefined;
    for (&ref, &order, 0..) |*l, *o, e| {
        var s: f64 = 0;
        for (0..H) |j| s += @as(f64, @as(f32, @bitCast(@as(u32, w[e * H + j]) << 16))) * x[j];
        l.* = s;
        o.* = @intCast(e);
    }
    std.mem.sort(u32, &order, &ref, struct {
        fn f(l: *const [E]f64, a: u32, b: u32) bool {
            return l[a] > l[b];
        }
    }.f);
    for (got, order[0..16]) |g, o| try testing.expectApproxEqAbs(ref[o], ref[g], 1e-4);
}

/// `n` experts of the given shape over one buffer of patterned bytes.
fn layer(a: std.mem.Allocator, n: usize, H: usize, I: usize) !bpx.Layer {
    const gus = try a.alloc(bpx.XMat, n);
    const dns = try a.alloc(bpx.XMat, n);
    for (gus, dns, 0..) |*g, *d, e| {
        const gt = 2 * I / 8 * (H / 128);
        const dt = H / 8 * (I / 128);
        const gp = try a.alloc(u8, gt * bp3.tile_bytes + 4);
        const dp = try a.alloc(u8, dt * q4.tile_bytes);
        const gs = try a.alloc(u16, gt * 8);
        const ds = try a.alloc(u16, dt * 8);
        for (gp, 0..) |*b, i| b.* = @truncate(i * 7 + e);
        for (dp, 0..) |*b, i| b.* = @truncate(i * 13 + e);
        @memset(gs, @bitCast(@as(f16, 0.01)));
        @memset(ds, @bitCast(@as(f16, 0.01)));
        g.* = .init(.bp3, 2 * I, H, gp.ptr, gs.ptr);
        d.* = .init(.q4, H, I, dp.ptr, ds.ptr);
    }
    return .{ .gu = gus, .dn = dns };
}

test "ranges cover each expert's four arrays" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const l = try layer(arena.allocator(), 3, 256, 128);
    var rg: [8][]const u8 = undefined;
    try testing.expectEqual(@as(usize, 8), pf.ranges(l, &.{ 2, 0 }, &rg));
    try testing.expectEqual(@intFromPtr(l.gu[2].data), @intFromPtr(rg[0].ptr));
    try testing.expectEqual(@as(usize, 256 * 2 * 128 * 3 / 8), rg[0].len); // 3 bits a weight
    try testing.expectEqual(@as(usize, 256 * 128 / 2), rg[6].len); // 4 bits
    try testing.expectEqual(@as(usize, 256 * 128 / 128 * 2), rg[7].len); // an f16 a group
}

test "create frees what it allocated when an allocation fails" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var ls: [2]bpx.Layer = undefined;
    for (&ls) |*l| l.* = try layer(arena.allocator(), 16, 256, 128);
    const w: [64]u8 = @splat(0);
    const r: Mat = .{ .enc = .bf16, .rows = 16, .cols = 2, .data = &w };
    const Make = struct {
        fn run(gpa: std.mem.Allocator, l: []const bpx.Layer, rs: []const Mat) !void {
            (try pf.Ahead.create(gpa, testing.io, l, rs, 4, 256, .{ .threads = 0 })).destroy();
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Make.run, .{ @as([]const bpx.Layer, &ls), @as([]const Mat, &.{ r, r, r }) });
}

test "the helpers read the given experts, score them, and pause when they miss" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const L = 3;
    var ls: [L]bpx.Layer = undefined;
    for (&ls) |*l| l.* = try layer(a, 16, 256, 128);
    const ah = try pf.Ahead.create(testing.allocator, testing.io, &ls, &.{}, 4, 256, .{ .threads = 3, .min_pct = 50 });
    defer ah.destroy();
    const sel = [_]u32{ 1, 2, 3, 4 };
    for (0..2 * 32) |tok| {
        for (0..L) |li| {
            ah.handoff(li, null, if (tok < 32) &sel else &.{ 9, 10, 11, 12 }, &sel);
            ah.release();
            // let the helpers finish the layer (any wait would do; they read ~1.3 MB)
            var spins: usize = 0;
            while (ah.done.load(.acquire) != ah.gen.load(.acquire) and spins < 1_000_000) : (spins += 1) std.atomic.spinLoopHint();
        }
    }
    const s = ah.st[1];
    try testing.expect(s.posted > 0 and s.done > 0);
    try testing.expect(s.hit8 >= 4 * 30 and s.hit8 <= 4 * 32); // the first 32 tokens' predictions hit
    try testing.expect(!ah.on); // the last 32 missed: paused
    try testing.expect(ah.sink.load(.monotonic) != 0);
}

test "advise: the ranges are advised at handoff, before the layer's experts run" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const L = 3;
    var ls: [L]bpx.Layer = undefined;
    for (&ls) |*l| l.* = try layer(a, 16, 256, 128);
    var buf: [4096]u8 = undefined;
    @memset(&buf, 0);
    filemap.add(&buf, -2, 0); // not a real fd: fadvise fails harmlessly, lookup routes to it
    defer filemap.remove(&buf);
    const ah = try pf.Ahead.create(testing.allocator, testing.io, &ls, &.{}, 4, 256, .{ .threads = 2, .mode = .advise });
    defer ah.destroy();
    const sel = [_]u32{ 1, 2, 3, 4 };
    ah.handoff(0, null, &sel, &sel); // posts layer 1; no release() yet
    var spins: usize = 0;
    while (ah.tseq.load(.seq_cst) != ah.gen.load(.acquire) and spins < 10_000_000) : (spins += 1) std.atomic.spinLoopHint();
    try testing.expect(spins < 10_000_000); // published while layer 0 has not released
}

/// The ranges advise mode advised (the leader calls it; read after tseq).
const Advised = struct {
    var at: [64]usize = undefined;
    var n: std.atomic.Value(usize) = .init(0);
    fn hook(r: []const u8) void {
        const i = n.fetchAdd(1, .monotonic);
        if (i < at.len) at[i] = @intFromPtr(r.ptr);
    }
};

test "advise: RAM-tier (hot) experts are never advised, cold ones are" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const L = 3;
    const E = 16;
    var ls: [L]bpx.Layer = undefined;
    for (&ls) |*l| l.* = try layer(arena.allocator(), E, 256, 128);
    var hot: [L * E]bool = @splat(false);
    hot[1 * E + 1] = true; // layer 1's experts 1 and 3 live in anonymous RAM
    hot[1 * E + 3] = true;
    hot[2 * E + 2] = true; // another layer's: no effect on layer 1
    pf.advise_hook = Advised.hook;
    defer pf.advise_hook = null;
    Advised.n.store(0, .monotonic);
    const ah = try pf.Ahead.create(testing.allocator, testing.io, &ls, &.{}, 4, 256, .{ .threads = 3, .mode = .advise });
    defer ah.destroy();
    ah.hot = &hot;
    const sel = [_]u32{ 1, 2, 3, 4 };
    ah.handoff(0, null, &sel, &sel); // posts layer 1
    var spins: usize = 0;
    while (ah.tseq.load(.seq_cst) != ah.gen.load(.acquire) and spins < 10_000_000) : (spins += 1) std.atomic.spinLoopHint();
    try testing.expect(spins < 10_000_000);
    var want: [8][]const u8 = undefined;
    _ = pf.ranges(ls[1], &.{ 2, 4 }, &want);
    try testing.expectEqual(@as(usize, 8), Advised.n.load(.monotonic)); // experts 2 and 4, four ranges each
    for (want, Advised.at[0..8]) |w, p| try testing.expectEqual(@intFromPtr(w.ptr), p);
    try testing.expectEqual(@as(usize, 1), ah.n_threads); // the leader only: advise touches nothing
}

test "load mode still reads RAM-tier experts (into the caches)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const E = 16;
    var ls: [2]bpx.Layer = undefined;
    for (&ls) |*l| l.* = try layer(arena.allocator(), E, 256, 128);
    var hot: [2 * E]bool = @splat(true); // a whole-copy tier: every expert hot
    const ah = try pf.Ahead.create(testing.allocator, testing.io, &ls, &.{}, 4, 256, .{ .threads = 3 });
    defer ah.destroy();
    try testing.expectEqual(@as(usize, 3), ah.n_threads);
    ah.hot = &hot;
    const sel = [_]u32{ 1, 2, 3, 4 };
    ah.handoff(0, null, &sel, &sel);
    for (ah.job.skip) |w| try testing.expectEqual(@as(u64, 0), w); // the caller wrote job: no race
    ah.release();
    var spins: usize = 0;
    while (ah.done.load(.acquire) != ah.gen.load(.acquire) and spins < 10_000_000) : (spins += 1) std.atomic.spinLoopHint();
    try testing.expect(spins < 10_000_000);
    try testing.expectEqual(@as(usize, 16), ah.n_rg); // all four experts touched
}

test "auto-enable: gated on resident experts and 8+ physical cores; env overrides both ways" {
    const gpa = testing.allocator;
    const rot = @import("rot_test.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var ck = @import("model.zig").Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try rot.widen(a));
    var model = try @import("model.zig").Model.init(gpa, &ck, try rot.wideConfig(a));
    defer model.deinit();
    const l = bpx.Layout.forModel(&model);
    const bytes = try a.alignedAlloc(u8, .fromByteUnits(4096), l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes };
    const r = @import("rot.zig");
    _ = try bpx.fillRot(gpa, null, &model, null, r.default_seed, false, &sink, null);
    try bpx.attach(&model, bytes);
    const pool = try @import("pool.zig").Pool.create(gpa, testing.io, 2);
    defer pool.destroy();
    var st = try @import("model.zig").State.init(gpa, &model);
    defer st.deinit();
    st.pool = pool;
    const layers = try a.alloc(bpx.Layer, model.layers.len);
    for (layers, model.layers) |*d, ly| d.* = ly.moe.bp.?;
    const t = try xtier.Tiers.create(gpa, layers, bytes, 0, false);
    defer t.destroy(gpa);
    const saved_tier = xtier.current;
    const saved_force = pf.force;
    const saved_phys = pf.phys_override;
    const saved_res = @import("warm.zig").fully_resident;
    defer xtier.current = saved_tier;
    defer pf.force = saved_force;
    defer pf.phys_override = saved_phys;
    defer @import("warm.zig").fully_resident = saved_res;
    const saved_pf = std.c.getenv("ZINC_PREFETCH");
    const saved_off = std.c.getenv("ZINC_PREFETCH_OFF");
    const saved_rp = std.c.getenv("ZINC_ROUTE_PREDICT");
    defer {
        envGuard("ZINC_PREFETCH", saved_pf);
        envGuard("ZINC_PREFETCH_OFF", saved_off);
        envGuard("ZINC_ROUTE_PREDICT", saved_rp);
    }
    _ = unsetenv("ZINC_PREFETCH_OFF");
    _ = unsetenv("ZINC_ROUTE_PREDICT");
    pf.force = null;
    var total: u64 = 0;
    for (t.expert_bytes) |b| total += b;
    // fully copied tier: layer-ahead load only when resident AND 8+ physical cores (injected)
    t.setBudget(total);
    xtier.current = t;
    _ = unsetenv("ZINC_PREFETCH");
    // GPU routing / the GPU loop turn the automatic prefetcher off: pin them off here (another test in
    // the same process may have left them on)
    const xr = @import("xroute.zig");
    const xr_on = xr.on;
    const xr_loop = xr.loop;
    defer {
        xr.on = xr_on;
        xr.loop = xr_loop;
    }
    xr.on = false;
    xr.loop = false;
    pf.phys_override = 8;
    var slot: pf.Slot = .{};
    const whole = slot.get(gpa, &model, &st, null);
    try testing.expect(whole != null); // (c) resident, 8 physical: on
    try testing.expectEqual(pf.Mode.load, whole.?.o.mode);
    slot.deinit();
    pf.phys_override = 4; // 4 physical / 8 logical
    var slot4: pf.Slot = .{};
    try testing.expect(slot4.get(gpa, &model, &st, null) == null); // (b) off
    slot4.deinit();
    // (a) no tier, experts file-mapped (warm.fully_resident=false): off at any core count
    xtier.current = null;
    @import("warm.zig").fully_resident = false;
    pf.phys_override = 16;
    var slotm: pf.Slot = .{};
    try testing.expect(slotm.get(gpa, &model, &st, null) == null);
    slotm.deinit();
    // no tier but resident (experts_mode ram/locked): on at 8+ physical, off at 4
    @import("warm.zig").fully_resident = true;
    var slotr: pf.Slot = .{};
    const got_r = slotr.get(gpa, &model, &st, null);
    try testing.expect(got_r != null);
    try testing.expectEqual(pf.Mode.load, got_r.?.o.mode);
    slotr.deinit();
    pf.phys_override = 4;
    var slotr4: pf.Slot = .{};
    try testing.expect(slotr4.get(gpa, &model, &st, null) == null);
    slotr4.deinit();
    xtier.current = t;
    pf.phys_override = 8;
    // partial tier: advise prefetcher turns itself on
    t.setBudget(total / 4);
    var slot2: pf.Slot = .{};
    const got = slot2.get(gpa, &model, &st, null);
    try testing.expect(got != null);
    defer slot2.deinit();
    try testing.expectEqual(pf.Mode.advise, got.?.o.mode);
    try testing.expectEqual(@as(usize, 1), got.?.n_threads); // no touchers in advise mode
    try testing.expect(got.?.hot != null and got.?.hot.?.ptr == t.hot.ptr); // the tier's hot bits
    // ZINC_PREFETCH=0 is the documented off switch, even with a partial tier
    _ = setenv("ZINC_PREFETCH", "0", 1);
    var slot3: pf.Slot = .{};
    try testing.expect(slot3.get(gpa, &model, &st, null) == null);
    slot3.deinit();
    // (d) ZINC_PREFETCH=1 forces it on even mapped and on 4 physical cores
    _ = setenv("ZINC_PREFETCH", "1", 1);
    xtier.current = null;
    @import("warm.zig").fully_resident = false;
    pf.phys_override = 4;
    var slot1: pf.Slot = .{};
    const got1 = slot1.get(gpa, &model, &st, null);
    try testing.expect(got1 != null);
    try testing.expectEqual(pf.Mode.load, got1.?.o.mode);
    slot1.deinit();
    _ = unsetenv("ZINC_PREFETCH");
}
