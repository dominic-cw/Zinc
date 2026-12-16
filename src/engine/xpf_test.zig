//! Streamed prefill experts (xpf.zig) against the CPU's bitplane kernels, small shapes.
const std = @import("std");
const testing = std.testing;
const bpx = @import("bpx.zig");
const rot = @import("rot.zig");
const moe = @import("moe.zig");
const xpf = @import("xpf.zig");
const xhot = @import("xhot.zig");
const Gpu = @import("gpu.zig").Gpu;
const Mat = @import("mat.zig").Mat;
const xcache = @import("xcache.zig");

const H = 256;
const I = 128;
const E = 8;
const K = 2;
const L = 3;
const N = 80;
const seed = 77;

const Rig = struct {
    bytes: []align(4096) u8,
    layers: [L]?bpx.Layer,
};

/// Three layers in the file layout, the middle one rotated.
fn rig(a: std.mem.Allocator, rnd: std.Random) !Rig {
    return rigGu(a, rnd, 3);
}

/// rig with gate_up in gu_bits (3: BP3, 4: Q4).
fn rigGu(a: std.mem.Allocator, rnd: std.Random, gu_bits: u8) !Rig {
    var l: bpx.Layout = .{ .layers = L, .experts = E, .hidden = H, .inter = I };
    if (gu_bits == 4) for (0..L) |li| {
        l.plan.gu[li] = .q4;
    };
    const bytes = try a.alignedAlloc(u8, .fromByteUnits(4096), l.fileBytes());
    @memset(bytes, 0);
    var r: Rig = .{ .bytes = bytes, .layers = undefined };
    const wg = try a.alloc(f32, 2 * I * H);
    const wd = try a.alloc(f32, H * I);
    for (0..L) |li| {
        const rt: ?rot.Rot = if (li == 1) try rot.Rot.init(a, seed, li, H, I) else null;
        for (0..E) |e| {
            for (wg) |*v| v.* = rnd.floatNorm(f32) * 0.05;
            for (wd) |*v| v.* = rnd.floatNorm(f32) * 0.05;
            const gs: [*]u16 = @ptrCast(@alignCast(bytes.ptr + l.guScalesAt(li, e)));
            const ds: [*]u16 = @ptrCast(@alignCast(bytes.ptr + l.dnScalesAt(li, e)));
            _ = bpx.quantExpertRot(null, Mat{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, gu_bits, null, if (rt) |x| x.gu else null, bytes[l.guPlanesAt(li, e)..][0..l.guPlanes(li)], gs[0..l.guScales()]);
            _ = bpx.quantExpertRot(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 4, null, if (rt) |x| x.dn else null, bytes[l.dnDataAt(li, e)..][0..l.dnData(li)], ds[0..l.dnScales()]);
        }
        r.layers[li] = try bpx.layerAt(a, bytes, l, li, if (li == 1) seed else null);
    }
    return r;
}

const Chunk = struct { b: moe.Batch, x: []f32 };

/// n tokens of random x, each routed to K distinct experts: expert 2 takes most tokens
/// (several work items), expert 5 none.
fn chunk(a: std.mem.Allocator, rnd: std.Random, n: usize) !Chunk {
    var b: moe.Batch = undefined;
    b.sel = try a.alloc(u32, n * K);
    b.wts = try a.alloc(f32, n * K);
    b.order = try a.alloc(u32, n * K);
    b.start = try a.alloc(u32, E + 1);
    for (0..n) |t| {
        const e0: u32 = if (rnd.float(f32) < 0.9) 2 else notFive(rnd);
        var e1 = notFive(rnd);
        while (e1 == e0) e1 = notFive(rnd);
        b.sel[t * K] = e0;
        b.sel[t * K + 1] = e1;
        const w = rnd.float(f32);
        b.wts[t * K] = w;
        b.wts[t * K + 1] = 1 - w;
    }
    moe.sortSlots(&b, n * K, E);
    const x = try a.alloc(f32, n * H);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    return .{ .b = b, .x = x };
}

fn notFive(rnd: std.Random) u32 {
    const e = rnd.uintLessThan(u32, E - 1);
    return if (e >= 5) e + 1 else e;
}

/// The CPU's sum over the slots whose expert is in `ids` (null: all).
fn cpuRef(a: std.mem.Allocator, l: bpx.Layer, c: Chunk, n: usize, ids: ?[]const u16) ![]f32 {
    const out = try a.alloc(f32, n * H);
    @memset(out, 0);
    for (0..n * K) |slot| {
        const e = c.b.sel[slot];
        if (ids) |d| if (std.mem.indexOfScalar(u16, d, @intCast(e)) == null) continue;
        const t = slot / K;
        var xr: [H]f32 align(64) = c.x[t * H ..][0..H].*;
        var aq: [H]i8 align(64) = undefined;
        var sum: [H / bpx.ag]i32 = undefined;
        var s: [H / bpx.ag]f32 = undefined;
        bpx.quantRot(bpx.guSigns(l), &xr, &aq, &sum, &s);
        var y: [H]f32 = undefined;
        bpx.expertTokens(l, e, &.{&aq}, &.{&sum}, &.{&s}, I, &.{&y}, .prefill);
        for (out[t * H ..][0..H], y) |*o, v| o.* += c.b.wts[slot] * v;
    }
    return out;
}

fn relErr(want: []const f32, got: []const f32) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (want, got) |w, g| {
        num += (w - g) * (w - g);
        den += w * w;
    }
    return @sqrt(num / den);
}

fn run(gpu: *Gpu, x: *xpf.XPf, a: std.mem.Allocator, r: Rig, c: Chunk, n: usize, li: usize) ![]f32 {
    const xd = try gpu.allocF32(n * H);
    defer gpu.freeDev(xd);
    const yd = try gpu.allocF32(n * H);
    defer gpu.freeDev(yd);
    try gpu.put(xd, c.x);
    try x.launch(li, &c.b, n, xd);
    const acc = x.eg < E;
    if (acc) try gpu.put(yd, try cpuRef(a, r.layers[li].?, c, n, x.cpuIds(li)));
    try x.finish(n, yd, acc);
    const got = try a.alloc(f32, n * H);
    try gpu.get(got, yd);
    return got;
}

test "experts the VRAM cache holds are not re-copied: device copies, bit-identical" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(21);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    const c = try chunk(a, rnd, N);
    // the decode cache, layer 0 resident (every expert held), layer 1 slots for 2
    const saved_slab = xcache.slab_bytes;
    xcache.slab_bytes = 1 << 16;
    defer xcache.slab_bytes = saved_slab;
    const sb = xcache.XCache.slotBytesBits(H, I, .{ 3, 4 }); // the rig's BP3/Q4 experts (the streamer's spans)
    const xcch = (try xcache.XCache.init(gpa, gpu, L, E, H, I, 2 * L * sb, K, .{ .res_layers = 1, .bits = .{ 3, 4 } })).?;
    defer xcch.deinit();
    try xcch.makeResident(0, r.layers[0].?, .experts);
    // fill two slots of layer 2 through the cache's own miss/fill path
    try xcch.missed(2, 1, r.layers[2].?);
    try xcch.missed(2, 3, r.layers[2].?);
    _ = xcch.decide();
    try xcch.flushFills();
    for ([_]bool{ true, false }) |pin| {
        const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3, .pin = pin, .cpu = 0, .mb = 64 })).?;
        defer x.deinit();
        if (x.stager) |st| st.step = 5000;
        // baseline: no cache attached, every expert streams from RAM
        try testing.expect(try x.begin(N));
        // the baseline copies the whole chunk's layers ahead (begin seeks layer 0)
        var bl: [L][]f32 = undefined;
        for (0..L) |li| bl[li] = try run(gpu, x, a, r, c, N, li);
        const c0 = x.copied;
        const base = try run(gpu, x, a, r, c, N, 0);
        try testing.expectEqual(x.reused, 0);
        _ = c0;
        // attach the cache: layer 0 resident (all held), layer 2 two slots (experts 1, 3)
        x.attachCache(cacheOf(xcch));
        defer x.attachCache(null);
        try x.share(x.eg - 1); // drains the copies in flight (a new chunk from the cache)
        try x.share(x.eg + 1);
        // a warm pass (pieces still in flight from the baseline go unused), then the
        // measured one: between two begins exactly one cycle of pieces issues
        for (0..2) |pass| {
            try testing.expect(try x.begin(N));
            const r1 = x.reused;
            const c1 = x.copied;
            var got: [L][]f32 = undefined;
            for (0..L) |li| got[li] = try run(gpu, x, a, r, c, N, li);
            if (pass == 0) continue;
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(base), std.mem.sliceAsBytes(got[0]));
            try testing.expect(try x.begin(N));
            // one cycle: layer 0's E experts and layer 2's two slots reused, the rest
            // (layer 1's E and layer 2's other E-2) streamed from RAM
            try testing.expectEqual(@as(u64, E + 2), x.reused - r1);
            try testing.expectEqual(@as(u64, (L * E - (E + 2)) * sb), x.copied - c1);
            // the slot layer (2) and the streamed rotated one (1): bit-identical too
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(bl[1]), std.mem.sliceAsBytes(got[1]));
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(bl[2]), std.mem.sliceAsBytes(got[2]));
        }
    }
}

// The streamer's cost credit counts only experts a slot actually holds (landed,
// Slots.peek), resident layers included — not the slot quota. An empty but large
// cache credits 0 (the split is no cache's); k landed experts credit k/E.
test "the cost credit is occupancy: empty slots credit nothing, landed experts credit k" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(23);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    const saved_slab = xcache.slab_bytes;
    xcache.slab_bytes = 1 << 16;
    defer xcache.slab_bytes = saved_slab;
    const sb = xcache.XCache.slotBytesBits(H, I, .{ 3, 4 });
    // quota 6 a layer, frontend layers 1-2, nothing landed yet
    const xcch = (try xcache.XCache.init(gpa, gpu, L, E, H, I, 2 * L * sb, K, .{ .bits = .{ 3, 4 } })).?;
    defer xcch.deinit();
    const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3, .pin = true, .mb = 64 })).?;
    defer x.deinit();
    const none = x.autoEg(N);
    x.attachCache(cacheOf(xcch));
    defer x.attachCache(null);
    try testing.expectEqual(@as(f32, 0), x.heldMean());
    try testing.expectEqual(none, x.autoEg(N));
    // land two experts in layer 0 through the cache's own miss/fill path
    try xcch.missed(0, 1, r.layers[0].?);
    try xcch.missed(0, 3, r.layers[0].?);
    _ = xcch.decide();
    try xcch.flushFills();
    try testing.expectApproxEqAbs(@as(f32, 2.0 / 3.0 / @as(f32, @floatFromInt(E))), x.heldMean(), 1e-6); // (2/E + 0 + 0)/3
}

/// The streamer's view of an XCache, as prefill_dev.cacheSrc builds it.
fn cacheOf(xcch: *xcache.XCache) xpf.CacheSrc {
    const Ad = struct {
        fn held(ctx: *anyopaque, li: usize, e: usize) ?@import("../gpu/hal.zig").DevPtr {
            const p: *xcache.XCache = @ptrCast(@alignCast(ctx));
            return p.held(li, e);
        }
        fn share(ctx: *anyopaque, li: usize) f32 {
            const p: *xcache.XCache = @ptrCast(@alignCast(ctx));
            return p.heldShare(li); // occupancy (landed slots), not the quota
        }
        fn ready(ctx: *anyopaque) anyerror!void {
            const p: *xcache.XCache = @ptrCast(@alignCast(ctx));
            return p.waitFills();
        }
    };
    return .{ .ctx = xcch, .held = Ad.held, .held_share = Ad.share, .ready = Ad.ready };
}

test "a fill still uploading is not what the streamer copies (D3 fills, B3 reuse)" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(22);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    const c = try chunk(a, rnd, N);
    const saved_slab = xcache.slab_bytes;
    xcache.slab_bytes = 1 << 16;
    defer xcache.slab_bytes = saved_slab;
    const sb = xcache.XCache.slotBytesBits(H, I, .{ 3, 4 });
    for ([_]bool{ true, false }) |pin| {
        const xcch = (try xcache.XCache.init(gpa, gpu, L, E, H, I, 2 * L * sb, K, .{ .bits = .{ 3, 4 } })).?;
        defer xcch.deinit();
        const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3, .pin = pin, .cpu = 0, .mb = 64 })).?;
        defer x.deinit();
        if (x.stager) |st| st.step = 5000;
        try testing.expect(try x.begin(N));
        var bl: [L][]f32 = undefined;
        for (0..L) |li| bl[li] = try run(gpu, x, a, r, c, N, li);
        x.attachCache(cacheOf(xcch));
        defer x.attachCache(null);
        try x.share(x.eg - 1); // drain and rewind: the next begin issues every piece anew
        try x.share(x.eg + 1);
        // the main stream busy 200 ms: the fills below wait on its tail (fmain), so they
        // land only after it. begin queues the first two layers' pieces at once (the ring
        // holds 2 * ppl), so layer 0's slots are what a copy stream would read too early.
        try gpu.spinNs(200_000_000);
        try xcch.missed(0, 1, r.layers[0].?);
        try xcch.missed(0, 3, r.layers[0].?);
        _ = xcch.decide();
        try xcch.flushFills();
        try testing.expect(try x.begin(N));
        var got: [L][]f32 = undefined;
        for (0..L) |li| got[li] = try run(gpu, x, a, r, c, N, li);
        try testing.expect(x.reused >= 2);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(bl[0]), std.mem.sliceAsBytes(got[0]));
    }
}

test "init refuses experts past max_experts" {
    const gpu = Gpu.init(std.testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    try testing.expect((try xpf.XPf.init(std.testing.allocator, gpu, null, &.{}, 1025, H, I, K, 80, .{})) == null);
}

test "init times the pinned copy once: the measured rate lands in the cost model" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    const r = try rig(arena.allocator(), prng.random());
    const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3, .mb = 64 })).?;
    defer x.deinit();
    const rate = xpf.measured_copy_gbs orelse return error.SkipZigTest;
    try testing.expect(rate >= 26 / @as(f64, 16) and rate <= 104); // the sanity band around 26 GB/s
    try testing.expectApproxEqAbs(rate, x.cost.copy_gbs, 1e-9);
}

test "an injected copy rate drives the cost model" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(12);
    const r = try rig(arena.allocator(), prng.random());
    const slow6 = struct {
        fn probe() ?f64 {
            return 6.5;
        }
    }.probe;
    const was = xpf.measured_copy_gbs;
    defer if (was) |w| {
        xpf.measured_copy_gbs = w;
    } else {
        xpf.measured_copy_gbs = null;
    };
    xpf.copy_probe = slow6;
    defer xpf.copy_probe = null;
    xpf.measured_copy_gbs = null; // (an earlier test in this process may have measured)
    const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3, .mb = 64 })).?;
    defer x.deinit();
    try testing.expectEqual(@as(f64, 6.5), xpf.measured_copy_gbs.?);
    try testing.expectEqual(@as(f64, 6.5), x.cost.copy_gbs);
}

test "streamed experts match the CPU's, plain and rotated, pinned and staged, with a CPU share" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    var worst: f64 = 0;
    defer std.debug.print("streamed experts vs CPU: relative difference at most {d:.4}\n", .{worst});
    for ([_]bool{ true, false }) |pin| for ([_]f32{ 0, 0.25 }) |cpu| {
        const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3, .pin = pin, .cpu = cpu, .mb = 64 })).?;
        defer x.deinit();
        try testing.expectEqual(pin, x.stager == null);
        if (x.stager) |st| st.step = 5000; // several staging buffers a span
        // three chunks: the second skips layer 1 (its copies in flight go unused), the
        // third comes after the VRAM was given back
        for (0..3) |round| {
            const n: usize = if (round == 1) 17 else N;
            if (round == 2) x.release();
            if (round == 1) try x.share(E - 3); // a new share between chunks (drains the copies)
            try testing.expect(try x.begin(n));
            for (0..L) |li| {
                if (round == 1 and li == 1) continue;
                const c = try chunk(a, rnd, n);
                const want = try cpuRef(a, r.layers[li].?, c, n, null);
                const e = relErr(want, try run(gpu, x, a, r, c, n, li));
                worst = @max(worst, e);
                if (e >= 0.03) std.debug.print("pin {} cpu {d} layer {d}: relative difference {d:.4}\n", .{ pin, cpu, li, e });
                try testing.expect(e < 0.03);
            }
        }
    };
}

fn grantMin(min: u64, _: u64) u64 {
    return min;
}

test "the tensor-core expert tiles give the dp4a tiles' floats, plain and rotated" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (!gpu.hasTc()) return error.SkipZigTest;
    const g = @import("gpu.zig");
    defer g.tc_off = false;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    for (0..2) |li| {
        const c = try chunk(a, rnd, N);
        var got: [2][]f32 = undefined;
        for (&got, [_]bool{ false, true }) |*out, off| {
            g.tc_off = off; // read at init: the tiles' kernels
            const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3 })).?;
            defer x.deinit();
            out.* = try run(gpu, x, a, r, c, N, li);
        }
        try testing.expectEqualSlices(f32, got[1], got[0]); // bit for bit
    }
}

test "the GEMMs decode the tiles exactly; the smallest ring the planner can grant streams" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(4);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    xpf.planner = grantMin;
    defer xpf.planner = null;
    xpf.XPf.no_alias_gu = true;
    defer xpf.XPf.no_alias_gu = false;
    const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3 })).?;
    defer x.deinit();
    try testing.expectEqual(x.ppl, x.R); // the floor: a layer
    const c = try chunk(a, rnd, N);
    const l = r.layers[0].?;
    _ = try run(gpu, x, a, r, c, N, 0);
    // gate_up and down from the kernels' own int8 inputs, in floats on the host
    const P = N * K;
    const xq = try a.alloc(f32, N * H / 4);
    const xs = try a.alloc(f32, N * H / 64);
    const gu = try a.alloc(f32, P * 2 * I);
    const aq = try a.alloc(f32, P * I / 4);
    const as = try a.alloc(f32, P * I / 64);
    const yk = try a.alloc(f32, P * H);
    for ([_][]f32{ xq, xs, gu, aq, as, yk }, [_]u64{ x.xq, x.xs, x.gu, x.aq, x.as, x.yk }) |h, d| try gpu.get(h, d);
    const xi: []const i8 = @ptrCast(xq);
    const ai: []const i8 = @ptrCast(aq);
    var codes: [H]u8 = undefined;
    for (0..P) |p| {
        const slot = c.b.order[p];
        const e = c.b.sel[slot];
        const t = slot / K;
        for (0..2 * I) |row| {
            bpx.bp3Row(&l.gu[e].asBp3(), row, codes[0..H]);
            const want = dot(codes[0..H], 3.5, l.gu[e].scales, row, xi[t * H ..][0..H], xs[t * H / 64 ..]);
            try testing.expectApproxEqAbs(want, gu[p * 2 * I + row], 1e-4 * (1 + @abs(want)));
        }
        for (0..H) |row| {
            bpx.q4Row(&l.dn[e].asQ4(), row, codes[0..I]);
            const want = dot(codes[0..I], 7.5, l.dn[e].scales, row, ai[p * I ..][0..I], as[p * I / 64 ..]);
            try testing.expectApproxEqAbs(want, yk[p * H + row], 1e-4 * (1 + @abs(want)));
        }
    }
}

fn dot(codes: []const u8, zp: f32, scales: [*]const u16, row: usize, q: []const i8, qs: []const f32) f32 {
    const ng = codes.len / 128;
    var s: f64 = 0;
    for (codes, q, 0..) |cd, v, i| {
        const w: f32 = @as(f16, @bitCast(bpx.scaleAt(scales, row, i / 128, ng)));
        s += @as(f64, w * (@as(f32, @floatFromInt(cd)) - zp)) * @as(f64, @as(f32, @floatFromInt(v)) * qs[i / 64]);
    }
    return @floatCast(s);
}

test "widened tiny model: a GPU-resident prefill with streamed experts matches the CPU prefill" {
    const gpa = testing.allocator;
    const mz = @import("model.zig");
    const rt = @import("rot_test.zig");
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var ck = mz.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try rt.widen(a));
    var model = try mz.Model.init(gpa, &ck, try rt.wideConfig(a));
    defer model.deinit();
    const l = bpx.Layout.forModel(&model);
    const file = try a.alignedAlloc(u8, .fromByteUnits(4096), l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = file };
    _ = try bpx.fillRot(gpa, null, &model, null, rot.default_seed, false, &sink, null);
    try bpx.attach(&model, file);
    _ = try @import("offload.zig").upload(gpu, &model, .{ .reserve = 0 });
    const dev = try mz.devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();
    const toks = [_]u32{ 7, 231, 101, 88, 175, 303, 257, 283, 173, 28, 34, 9, 140, 66 };
    var cpu = try mz.State.init(gpa, &model);
    defer cpu.deinit();
    const want = try a.dupe(f32, (try model.prefill(&cpu, &toks, true, null)).?);
    defer xpf.Opts.override = null;
    // streamed experts, all of them and half (the rest on the CPU beside), then none, for
    // scale; last half again, the CPU's half picked by the chunk before (adapt); then all
    // again with skip (late pieces copy only routed experts)
    var kls: [5]f64 = undefined;
    var outs: [5][]f32 = undefined;
    for ([_]f32{ 0, 0.5, -1, 0.5, 0 }, &kls, &outs, 0..) |share, *kl, *out, i| {
        xpf.Opts.override = if (share < 0) .{ .min_tokens = 1000 } else .{ .min_tokens = 4, .piece = 5, .mb = 64, .cpu = share, .adapt = i == 3, .order = if (i == 3) .hot else .auto, .skip = i == 4, .early = 1 };
        if (dev.xpf) |x| x.deinit();
        dev.xpf = null;
        var g = try mz.State.init(gpa, &model);
        defer g.deinit();
        g.gpu = gpu;
        g.trunk = dev;
        g.prefill_chunk = 6; // chunks of 6, 6 and 2 (the last on the CPU)
        const l0 = xpf.XPf.launches;
        out.* = try a.dupe(f32, (try model.prefill(&g, &toks, true, null)).?);
        kl.* = @import("kld.zig").kl(want, out.*);
        try testing.expectEqual(share >= 0, dev.xpf != null);
        try testing.expectEqual(share >= 0, xpf.XPf.launches > l0);
    }
    std.debug.print("widened tiny resident prefill vs CPU prefill: KL {e:.2} streamed experts, {e:.2} half streamed, {e:.2} CPU experts\n", .{ kls[0], kls[1], kls[2] });
    try testing.expect(kls[0] < 1e-3 and kls[1] < 1e-3 and kls[3] < 1e-3);
    // the trunk's rounding dominates those (they agree to 3 digits): the experts' own error,
    // against the same trunk with its experts on the CPU
    const kld = @import("kld.zig");
    const own = [3]f64{ kld.kl(outs[2], outs[0]), kld.kl(outs[2], outs[1]), kld.kl(outs[2], outs[3]) };
    std.debug.print("vs the resident prefill with CPU experts: KL {e:.2} streamed, {e:.2} half, {e:.2} half adapted\n", .{ own[0], own[1], own[2] });
    try testing.expect(own[0] < 1e-9 and own[1] < 1e-9);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(outs[0]), std.mem.sliceAsBytes(outs[4]));
    // adapted, token 0's experts of one layer land on the GPU, whose rotated int8 inputs
    // round one value the other way (sums in another order): ~7e-3 on its slots
    try testing.expect(own[2] < 1e-4);
    // the lm_head (80 KB) lent to the ring (two one-expert slots beside the work buffers):
    // the same floats as the ring from the driver, and the logits after its bytes go back
    const pd = @import("prefill_dev.zig");
    defer pd.pin = null;
    defer pd.lend_min = 1024;
    defer xpf.XPf.min_ring = null;
    pd.pin = 6;
    xpf.XPf.min_ring = 1;
    xpf.Opts.override = .{ .min_tokens = 4, .piece = 1, .mb = 64, .cpu = 0 };
    var lend_outs: [2][]f32 = undefined;
    for ([_]usize{ std.math.maxInt(usize), 0 }, &lend_outs) |lm, *out| {
        pd.lend_min = lm;
        if (dev.xpf) |x| x.deinit();
        dev.xpf = null;
        var g = try mz.State.init(gpa, &model);
        defer g.deinit();
        g.gpu = gpu;
        g.trunk = dev;
        g.prefill_chunk = 6;
        const c0 = xpf.XPf.carves;
        out.* = try a.dupe(f32, (try model.prefill(&g, &toks, true, null)).?);
        try testing.expectEqual(lm == 0, xpf.XPf.carves > c0);
    }
    try testing.expectEqualSlices(f32, lend_outs[0], lend_outs[1]);
    try testing.expect(!gpu.failed);
}

test "the CPU's share by chunk at the real shape: half at 256, 3/8 at 512, a quarter at 1024, none from 2048" {
    var x: xpf.XPf = undefined;
    x.E = 256;
    x.H = 2048;
    x.I = 512;
    x.k = 8;
    x.pe = 32;
    x.per = .{ 2 * 512 / 8 * 16 * 384, 2 * 512 * 16 * 2, 2048 / 8 * 4 * 512, 2048 * 4 * 2 };
    x.hsc = &.{};
    x.rank = &.{};
    x.order = .auto;
    x.eg = 0; // (no current share to keep)
    x.cost = .{};
    x.cpu_k = 1;
    x.cache = null; // (partial streamer: no VRAM cache attached)
    for ([_]usize{ 256, 512, 1024, 1536, 2048, 4096 }, [_]usize{ 128, 160, 192, 224, 256, 256 }) |n, eg| {
        try testing.expectEqual(eg, x.autoEg(n));
    }
    // the CPU's share measured twice the model's time: cpu_k moves half way, and
    // a CPU that slow gets fewer experts
    var id: [256]u16 = undefined;
    for (&id, 0..) |*v, e| v.* = @intCast(e);
    var lix = [_]i32{0};
    x.ids = &id;
    x.lix = &lix;
    x.eg = 128;
    var start: [257]u32 = undefined;
    for (&start, 0..) |*v, e| v.* = @intCast(16 * e); // 512 tokens, 16 slots an expert
    var b: moe.Batch = undefined;
    b.start = &start;
    x.cpu_t = .{ 0, 0 };
    x.noteCpu(0, &b, 2 * 128 * 40e-3); // the model: 128 experts read-bound at 40 us
    x.settle();
    try testing.expectApproxEqAbs(@as(f64, 1.5), x.cpu_k, 1e-9);
    // a CPU measured 40x the model's time (a slow AVX2 box): the factor must follow
    // it well past the old 4x clamp, or the split keeps experts on that CPU too long
    x.cpu_t = .{ 4000, 100 };
    x.settle();
    try testing.expectApproxEqAbs(@as(f64, 20.75), x.cpu_k, 1e-9);
    x.eg = 0;
    x.cpu_k = 2;
    try testing.expect(x.autoEg(512) > 160);
}

test "a route profile: the CPU takes the cold experts, all on the GPU is bit-identical" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(6);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    var h = try xhot.Hot.init(a, L, E);
    for (h.counts, 0..) |*c, i| c.* = if (i % E == 2) 1000 else rnd.uintLessThan(u32, 100);
    var cs: [L]Chunk = undefined;
    for (&cs) |*c| c.* = try chunk(a, rnd, N);
    for ([_]bool{ true, false }) |pin| {
        const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3, .pin = pin, .cpu = 0, .mb = 64, .adapt = false, .order = .hot })).?;
        defer x.deinit();
        var base: [L][]f32 = undefined;
        try testing.expect(try x.begin(N));
        for (0..L) |li| base[li] = try run(gpu, x, a, r, cs[li], N, li);
        try x.setHot(&h);
        try testing.expect(try x.begin(N));
        for (0..L) |li| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(base[li]), std.mem.sliceAsBytes(try run(gpu, x, a, r, cs[li], N, li)));
        try x.share(E - 3);
        try testing.expect(try x.begin(N));
        for (0..L) |li| {
            var rank: [E]u16 = undefined;
            h.rank(li, &rank);
            var cold = rank[E - 3 ..].*;
            std.mem.sort(u16, &cold, {}, std.sort.asc(u16));
            try testing.expectEqualSlices(u16, &cold, x.cpuIds(li));
            const want = try cpuRef(a, r.layers[li].?, cs[li], N, null);
            const e = relErr(want, try run(gpu, x, a, r, cs[li], N, li));
            try testing.expect(e < 0.03);
        }
    }
}

test "skip: late pieces wait for routing and copy only routed experts, bit-identical" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(8);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    var h = try xhot.Hot.init(a, L, E);
    for (h.counts, 0..) |*c, i| c.* = if (i % E == 5) 0 else 1 + rnd.uintLessThan(u32, 100); // 5: late
    var cs: [2][L]Chunk = undefined;
    for (&cs) |*ch| for (ch) |*c| {
        c.* = try chunk(a, rnd, N); // expert 5 unrouted
    };
    for ([_]bool{ true, false }) |pin| for ([_]xpf.Opts{ .{ .order = .id }, .{ .order = .hot } }) |ord| {
        var base: [2][L][]f32 = undefined;
        for ([_]bool{ false, true }) |skip| {
            var o = ord;
            o.piece = 3;
            o.pin = pin;
            o.cpu = 0;
            o.mb = 64;
            o.adapt = false;
            o.skip = skip;
            o.early = 1;
            const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, o)).?;
            defer x.deinit();
            if (ord.order == .hot) try x.setHot(&h);
            for (0..2) |round| {
                try testing.expect(try x.begin(N));
                // skip: layer 0's first piece alone before its routing
                if (skip and round == 0) try testing.expectEqual(@as(u64, 1), x.issued);
                const c0 = x.copied;
                for (0..L) |li| {
                    const got = try run(gpu, x, a, r, cs[round][li], N, li);
                    if (!skip) {
                        base[round][li] = got;
                        continue;
                    }
                    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(base[round][li]), std.mem.sliceAsBytes(got));
                }
                if (!skip) continue;
                // a layer's early piece, then its routed late experts (layer 0's early piece
                // went up before c0, the next chunk's during layer 2)
                var want: usize = 0;
                for (0..L) |li| {
                    for (x.ids[li * E ..][0..E], 0..) |e, p| {
                        if (p < 3 or cs[round][li].b.start[e + 1] > cs[round][li].b.start[e]) want += 1;
                    }
                }
                try testing.expect(want < L * E);
                try testing.expectEqual(want * (x.slot_bytes / x.pe), x.copied - c0);
            }
        }
    };
}

test "the CPU takes what the prompt's last chunk used least; a new prompt starts in id order" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 5, .cpu = 0.5, .mb = 64, .order = .hot })).?;
    defer x.deinit();
    try testing.expectEqualSlices(u16, &.{ 4, 5, 6, 7 }, x.cpuIds(0));
    for (0..2) |_| {
        try testing.expect(try x.begin(N));
        for (0..L) |li| {
            const c = try chunk(a, rnd, N);
            const want = try cpuRef(a, r.layers[li].?, c, N, null);
            try testing.expect(relErr(want, try run(gpu, x, a, r, c, N, li)) < 0.03);
            // next: the 3 least used (expert 5 none, then the fewest; ties by id)
            var cnt: [E]u32 = undefined;
            for (&cnt, 0..) |*v, e| v.* = c.b.start[e + 1] - c.b.start[e];
            var rank: [E]u16 = undefined;
            xhot.rankOf(&cnt, &rank);
            var cold = rank[E - 4 ..].*;
            std.mem.sort(u16, &cold, {}, std.sort.asc(u16));
            try testing.expectEqualSlices(u16, &cold, x.cpuIds(li));
        }
    }
    x.release();
    try testing.expectEqualSlices(u16, &.{ 4, 5, 6, 7 }, x.cpuIds(1));
}

test "the CPU's batched experts over a scattered set match one by one" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(9);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    var c = try chunk(a, rnd, N);
    var cfg: @import("config.zig").Config = undefined;
    cfg.hidden_size = H;
    cfg.top_k = K;
    cfg.moe_inter = I;
    cfg.num_experts = E;
    var st: @import("model.zig").State = undefined;
    st.pool = null;
    c.b.aqx = try a.alignedAlloc(i8, .fromByteUnits(64), N * H);
    c.b.sumx = try a.alloc(i32, N * bpx.actGroups(H));
    c.b.scx = try a.alloc(f32, N * bpx.actGroups(H));
    c.b.slot_y = try a.alloc(f32, N * K * H);
    for (0..L) |li| {
        const ids = [_]u16{ 1, 3, 4, 6 };
        const want = try cpuRef(a, r.layers[li].?, c, N, &ids);
        const got = try a.alloc(f32, N * H);
        @memset(got, 0);
        moe.bpBatchIds(&cfg, &st, r.layers[li].?, &c.b, N, c.x, got, &ids);
        try testing.expect(relErr(want, got) < 1e-6);
    }
}

test "experts streamed through a matrix's lent VRAM give the same floats; restore gives it back" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(6);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    const c = try chunk(a, rnd, N);
    const plain = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3 })).?;
    const want = try run(gpu, plain, a, r, c, N, 0);
    const slot = plain.slot_bytes;
    const act = plain.act;
    const ppl = plain.ppl;
    plain.deinit();
    defer xpf.lent = null;
    // a lender with room for the ring and work buffers, then for a layer's ring alone
    for ([_]usize{ act + 2 * ppl * slot + 4096, ppl * slot + 1024 }, [_]bool{ true, false }) |bytes, all| {
        const cols = 512;
        const rows = (bytes + 2 * cols - 1) / (2 * cols);
        const raw = try a.alloc(u16, rows * cols);
        for (raw) |*v| v.* = @as(u16, 0x3c00) + rnd.uintLessThan(u16, 512); // ~1.0-1.5
        const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        try gpu.upload(m);
        defer gpu.drop(m);
        const xv = try a.alloc(f32, cols);
        for (xv) |*v| v.* = rnd.float(f32) - 0.5;
        const y0 = try a.alloc(f32, rows);
        try testing.expect(gpu.matvec(m, xv, y0));
        const l = (try gpu.lend(m)).?;
        xpf.lent = .{ .dev = l.dev, .bytes = l.host.len };
        const x = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3 })).?;
        try testing.expect(x.carve and x.ring == l.dev);
        try testing.expectEqual(all, x.own == 0);
        const got = try run(gpu, x, a, r, c, N, 0);
        for (want, got) |w, g| try testing.expectEqual(w, g);
        x.deinit(); // (releases: the lent VRAM is not freed)
        xpf.lent = null;
        try gpu.restore(l);
        const y1 = try a.alloc(f32, rows);
        try testing.expect(gpu.matvec(m, xv, y1));
        try testing.expectEqualSlices(f32, y0, y1);
    }
}

test "resident VRAM experts match streamed prefill experts bit for bit" {
    const gpa = testing.allocator;
    const tcf_was = @import("gpu.zig").tcf_off;
    defer @import("gpu.zig").tcf_off = tcf_was;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    @import("gpu.zig").tcf_off = true; // (f16 cooperative matrices round their operands: the next test)
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(11);
    const rnd = prng.random();
    const r = try rig(a, rnd);
    const c = try chunk(a, rnd, N);
    const plain = (try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3 })).?;
    defer plain.deinit();
    const xc = (try xcache.XCache.init(gpa, gpu, L, E, H, I, 0, K, .{ .bits = .{ 3, 4 } })).?;
    defer xc.deinit();
    try xc.makeResident(0, r.layers[0].?, .experts);
    const res: xpf.XPf.Res = .{ .ptrs = xc.res, .stride = xc.slot_bytes, .off = xc.off };
    const xr = (try xpf.XPf.initRes(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3 }, res, true)).?;
    defer xr.deinit();
    try testing.expect(xr.hasRes(0) and !xr.has(0) and xr.has(1) and !xr.hasRes(1));
    try testing.expect(try xr.beginMode(N, true));
    const xd = try gpu.allocF32(N * H);
    defer gpu.freeDev(xd);
    const yd = try gpu.allocF32(N * H);
    defer gpu.freeDev(yd);
    try gpu.put(xd, c.x);
    const want0 = try run(gpu, plain, a, r, c, N, 0);
    try xr.launchRes(0, &c.b, N, xd);
    try xr.finish(N, yd, false);
    const got0 = try a.alloc(f32, N * H);
    try gpu.get(got0, yd);
    for (want0, got0) |w, g| try testing.expectEqual(w, g);
    // layer 1 still streams normally beside resident layer 0
    const want1 = try run(gpu, plain, a, r, c, N, 1);
    const got1 = try run(gpu, xr, a, r, c, N, 1);
    for (want1, got1) |w, g| try testing.expectEqual(w, g);
    // evicting resident layer 0 (as xadapt does under VRAM pressure) drops hasRes immediately
    const p0 = xc.res[0];
    try xc.setResident(0, 0);
    @import("../gpu/hal.zig").Backend.free(p0);
    try testing.expect(!xr.hasRes(0));
    try testing.expect(!xr.matchesRes(.{ .ptrs = xc.res, .stride = xc.slot_bytes, .off = xc.off }));
}

test "resident Q4 gate_up experts run on Vulkan's GPU prefill, as the CPU within rounding; never streamed" {
    const gpa = testing.allocator;
    const hal = @import("../gpu/hal.zig");
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(12);
    const rnd = prng.random();
    const r = try rigGu(a, rnd, 4);
    for (r.layers) |l| {
        try testing.expect(!xpf.layerEligible(l, E, H, I));
        try testing.expectEqual(hal.vulkan(), xpf.resEligible(l, E, H, I));
    }
    // nothing resident: nothing to run, the format does not stream
    try testing.expect(try xpf.XPf.init(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3 }) == null);
    if (!hal.vulkan()) return error.SkipZigTest; // k_xpf_gu4_res is Vulkan's
    const xc = (try xcache.XCache.init(gpa, gpu, L, E, H, I, 0, K, .{ .bits = .{ 4, 4 } })).?;
    defer xc.deinit();
    try xc.makeResident(0, r.layers[0].?, .experts);
    try xc.makeResident(1, r.layers[1].?, .experts); // the rotated one
    const res: xpf.XPf.Res = .{ .ptrs = xc.res, .stride = xc.slot_bytes, .off = xc.off };
    const xd = try gpu.allocF32(N * H);
    defer gpu.freeDev(xd);
    const yd = try gpu.allocF32(N * H);
    defer gpu.freeDev(yd);
    const tc_was = @import("gpu.zig").tc_off;
    defer @import("gpu.zig").tc_off = tc_was;
    const tcf_was = @import("gpu.zig").tcf_off;
    defer @import("gpu.zig").tcf_off = tcf_was;
    var first: [2][]f32 = undefined;
    for ([_]bool{ true, tc_was, tc_was }, [_]bool{ true, true, false }) |tc_off, tcf_off| { // the dp4a kernels, int8 cooperative matrices, f16 ones
        @import("gpu.zig").tc_off = tc_off;
        @import("gpu.zig").tcf_off = tcf_off;
        const x = (try xpf.XPf.initRes(gpa, gpu, testing.io, &r.layers, E, H, I, K, N, .{ .piece = 3 }, res, true)).?;
        defer x.deinit();
        try testing.expect(x.hasRes(0) and x.hasRes(1) and !x.hasRes(2) and !x.has(2) and x.n_res == 2);
        try testing.expect(try x.beginMode(N, false));
        for ([_]usize{ 1, 31, N }) |n| for (0..2) |li| {
            const c = try chunk(a, rnd, n);
            try gpu.put(xd, c.x);
            try x.launchRes(li, &c.b, n, xd);
            try x.finish(n, yd, false);
            const got = try a.alloc(f32, n * H);
            try gpu.get(got, yd);
            try testing.expect(relErr(try cpuRef(a, r.layers[li].?, c, n, null), got) < 6e-3);
        };
        const c = try fixedChunk(a);
        for (0..2) |li| {
            try gpu.put(xd, c.x);
            try x.launchRes(li, &c.b, N, xd);
            try x.finish(N, yd, false);
            const got = try a.alloc(f32, N * H);
            try gpu.get(got, yd);
            if (tc_off) first[li] = got else if (tcf_off) try testing.expectEqualSlices(f32, first[li], got) // same floats
            else try testing.expect(relErr(first[li], got) < 6e-3); // (f16 operands, and the int8 gate x up codes they move)
        }
    }
}

fn fixedChunk(a: std.mem.Allocator) !Chunk {
    var prng = std.Random.DefaultPrng.init(13);
    return chunk(a, prng.random(), N);
}
