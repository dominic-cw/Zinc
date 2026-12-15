//! The wired split-link (tlsplit.zig): with ZINC_TL_SPLIT on and the rule sending k>0 of the
//! misses to the GPU, missRows' rows are the CPU path's rows bit for bit (the down included),
//! and usable()'s refusals keep the old path. Kernel-level bit-exactness is split_test.zig's.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const bpx = @import("bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const hal = @import("../gpu/hal.zig");
const moe = @import("moe.zig");
const tlsplit = @import("tlsplit.zig");
const State = @import("state.zig").State;
const Pool = @import("pool.zig").Pool;
const Mat = @import("mat.zig").Mat;

const H = 2048;
const I = 512;
const E = 4;

fn planesBytes(m: bpx.XMat) usize {
    return m.n_row_tiles * m.n_groups * m.kind.tileBytes();
}
fn scalesBytes(m: bpx.XMat) usize {
    return m.n_row_tiles * m.n_groups * 8;
}

fn zeroMat(rows: usize, cols: usize) Mat {
    return .{ .enc = .f32, .rows = rows, .cols = cols, .data = &.{0} };
}

const Rig = struct {
    cfg: @import("config.zig").Config,
    m: moe.Moe,
    bp: bpx.Layer,
    x: []f32,
    cs: [3]u32 = .{ 2, 0, 3 },
    st: State,
    pool: *Pool,
    arena: std.heap.ArenaAllocator,

    fn build(gpa: std.mem.Allocator, seed: u64) !Rig {
        var arena = std.heap.ArenaAllocator.init(gpa);
        const a = arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const ng = H / 128;
        const ni = I / 128;
        const pb = 2 * I / 8 * ng * bp3.tile_bytes;
        const sb = (2 * I / 8) * ng * 8; // u16 scales per expert: row tiles x groups x 8 rows
        const db = H / 8 * ni * q4.tile_bytes;
        const dsb = (H / 8) * ni * 8;
        // laid like the file's layer: [E planes][E scales][E down][E down scales], each span
        // page-padded (the file's spans are page-aligned; the kernel reads scales as uint4)
        const pad = std.mem.alignForward(usize, E * pb, 4096);
        const mem = try a.alignedAlloc(u8, .fromByteUnits(4096), pad + E * sb * 2 + E * db + E * dsb * 2 + 8192);
        const planes = mem[0 .. E * pb];
        const sc0 = pad;
        const scales: []u16 = @alignCast(std.mem.bytesAsSlice(u16, mem[sc0..][0 .. E * sb * 2]));
        const dn: []u8 = mem[sc0 + E * sb * 2 ..][0 .. E * db];
        const dsc: []u16 = @alignCast(std.mem.bytesAsSlice(u16, mem[sc0 + E * sb * 2 + E * db ..][0 .. E * dsb * 2]));
        var wg: [2 * I * H]f32 = undefined;
        var wd: [H * I]f32 = undefined;
        for (0..E) |e| {
            for (&wg) |*v| v.* = rnd.floatNorm(f32) * 0.02;
            for (&wd) |*v| v.* = rnd.floatNorm(f32) * 0.02;
            _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(&wg) }, 0, 2 * I, 3, null, planes[e * pb ..][0..pb], scales[e * sb ..][0..sb]);
            _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(&wd) }, 0, H, 4, null, dn[e * db ..][0..db], dsc[e * dsb ..][0..dsb]);
        }
        const xg = try a.alloc(bpx.XMat, E);
        const xd = try a.alloc(bpx.XMat, E);
        for (0..E) |e| {
            xg[e] = .init(.bp3, 2 * I, H, planes[e * pb ..].ptr, @ptrCast(scales[e * sb ..].ptr));
            xd[e] = .init(.q4, H, I, dn[e * db ..].ptr, @ptrCast(dsc[e * dsb ..].ptr));
        }
        const bp: bpx.Layer = .{ .gu = xg, .dn = xd };
        const x = try a.alloc(f32, H);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        // the fields expertRows/bpStep read (the rest United by := defaults would need a
        // full Config; set them all, no defaults exist on this struct)
        const cfg: @import("config.zig").Config = .{
            .vocab_size = 64,
            .hidden_size = H,
            .layer_kinds = &.{},
            .rms_norm_eps = 1e-6,
            .eos_token_id = 0,
            .hc_count = 1,
            .hc_lowrank = 1,
            .conv_kernel = 4,
            .num_k_heads = 4,
            .k_head_dim = 128,
            .num_v_heads = 4,
            .v_head_dim = 128,
            .gate_act = .silu,
            .num_heads = 4,
            .num_kv_heads = 1,
            .head_dim = 128,
            .rope_theta = 10000,
            .rotary_dim = 128,
            .idx_heads = 1,
            .idx_head_dim = 128,
            .idx_budget = 1,
            .idx_group = 1,
            .num_experts = E,
            .top_k = 3,
            .moe_inter = I,
            .shared_inter = I,
            .norm_topk_prob = false,
            .ple_layer_ids = &.{},
            .ple_embed_dim = 0,
            .ple_conv_kernel = 0,
            .ngram_size = 0,
            .heads_per_ngram = 0,
        };
        const m: moe.Moe = .{
            .router = zeroMat(E, H),
            .gate_up = zeroMat(E * 2 * I, H),
            .down = zeroMat(E * H, I),
            .sh_gate = zeroMat(I, H),
            .sh_up = zeroMat(I, H),
            .sh_down = zeroMat(H, I),
            .sh_scale = zeroMat(1, H),
            .bp = bp,
        };
        const pool = try Pool.create(gpa, testing.io, 3);
        var st: State = undefined;
        @memset(std.mem.asBytes(&st), 0);
        st.pool = pool;
        st.moe_y = try a.alloc(f32, 3 * H);
        st.moe_gu = try a.alloc(f32, 3 * 2 * I);
        st.allocator = a;
        return .{ .cfg = cfg, .m = m, .bp = bp, .x = x, .st = st, .pool = pool, .arena = arena };
    }

    fn cpuRows(r: *Rig) []const f32 {
        @memset(r.st.moe_y, 0);
        return moe.expertRows(&r.cfg, &r.st, &r.m, r.x, &r.cs);
    }
};

test "split rows are the CPU rows bit for bit (k=1,2 of 3 misses)" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var rig = try Rig.build(gpa, 7);
    defer rig.arena.deinit();
    defer rig.pool.destroy();
    const want = try gpa.dupe(f32, rig.cpuRows());
    defer gpa.free(want);

    tlsplit.on = true;
    defer tlsplit.on = false;
    tlsplit.cpu_us = 300;
    tlsplit.pcie_us = 136;
    const sp_opt = tlsplit.Split.init(gpa, gpu, 1, 2 * I, H) catch return error.SkipZigTest;
    if (sp_opt) |sp| {
        defer sp.deinit(gpa, null);
        try testing.expect(tlsplit.usable(rig.bp));
        for ([_]usize{ 1, 2, 3 }) |k| {
            @memset(rig.st.moe_y, 0);
            const ran = tlsplit.missRows(&rig.cfg, &rig.st, &rig.m, sp, 0, rig.x, &rig.cs, k);
            try testing.expect(ran);
            try testing.expectEqualSlices(f32, want, rig.st.moe_y[0 .. 3 * H]);
        }
        // flag off: pick is 0 and missRows is the CPU path itself
        tlsplit.on = false;
        try testing.expectEqual(@as(usize, 0), tlsplit.pick(3));
        @memset(rig.st.moe_y, 0);
        _ = tlsplit.missRows(&rig.cfg, &rig.st, &rig.m, sp, 0, rig.x, &rig.cs, 0);
        try testing.expectEqualSlices(f32, want, rig.st.moe_y[0 .. 3 * H]);
    }
}

test "usable refuses what k_tl_gu cannot read exactly" {
    const t = testing;
    const gpa = testing.allocator;
    var rig = try Rig.build(gpa, 11);
    defer rig.arena.deinit();
    defer rig.pool.destroy();
    try t.expect(tlsplit.usable(rig.bp));
    // a non-BP3 gate_up
    var gu2 = try gpa.dupe(bpx.XMat, rig.bp.gu);
    defer gpa.free(gu2);
    gu2[0].kind = .bp2;
    const bp2: bpx.Layer = .{ .gu = gu2, .dn = rig.bp.dn };
    try t.expect(!tlsplit.usable(bp2));
    // a gap between experts' planes (the kernel's one stride would read the wrong bytes)
    var gu3 = try gpa.dupe(bpx.XMat, rig.bp.gu);
    defer gpa.free(gu3);
    gu3[1].data += 16;
    const bp3v: bpx.Layer = .{ .gu = gu3, .dn = rig.bp.dn };
    try t.expect(!tlsplit.usable(bp3v));
    // rotated layers quantize on the CPU differently: refused
    if (rig.bp.rot) |_| unreachable else {
        // (rig has none; the field alone must refuse)
        var bp4 = rig.bp;
        bp4.rot = .{ .gu = &.{}, .dn = &.{}, .gu_seed = 0, .dn_seed = 0 };
        try t.expect(!tlsplit.usable(bp4));
    }
}

test "k beyond the ring's 8 launch slots refuses (no silent overwrite)" {
    // launchGu writes cs[0..k] ids into an 8-slot ring and waitGu reads k rows of an
    // 8-row gu_host: k > 8 would write past both (missRows' pick() caps k at the cache's
    // max_hits today, but launchGu itself must refuse, not trust callers).
    try testing.expect(tlsplit.launchable(8));
    try testing.expect(!tlsplit.launchable(9));
    try testing.expect(!tlsplit.launchable(0));
}

test "a mapped layer blocks xtier moves until its Split deinits" {
    // layerDev page-locks a layer's experts; a tier round (mremap in place) under a live
    // device mapping reads moved bytes. Split.movesBlocked() is the gate xtier checks.
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var rig = try Rig.build(gpa, 13);
    defer rig.arena.deinit();
    defer rig.pool.destroy();
    const sp_opt = tlsplit.Split.init(gpa, gpu, 1, 2 * I, H) catch return error.SkipZigTest;
    if (sp_opt) |sp| {
        defer sp.deinit(gpa, null);
        try testing.expect(!tlsplit.movesBlocked());
        // map layer 0 (the launch itself is exercised by the bit-exact test above)
        var aq: [H]i8 = undefined;
        var sum: [H / bpx.ag]i32 = undefined;
        var asc: [H / bpx.ag]f32 = undefined;
        for (&aq) |*v| v.* = 1;
        for (&sum) |*v| v.* = H / bpx.ag;
        for (&asc) |*v| v.* = 1;
        _ = sp.launchGu(0, rig.bp, &rig.cs, 1, aq[0..], sum[0..], asc[0..], H);
        try testing.expect(tlsplit.movesBlocked());
        // a fresh Split with nothing mapped must not block, and this one's deinit
        // (deferred above) is what releases the block: pinned_layers is process-wide.
    }
}

test "split launch stays out of the graph segment (direct launch, no capture)" {
    // devstep calls missRows right after gpu.segEnd(), but sumMixed's puts open the next
    // segment; a buffered/captured k_tl_gu launch would never run until segEnd, and
    // waitGu would spin on a flag the graph replay sets only later. launchGu must
    // force a direct launch: end any open segment first, launch with graphs off.
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var rig = try Rig.build(gpa, 17);
    defer rig.arena.deinit();
    defer rig.pool.destroy();
    const sp_opt = tlsplit.Split.init(gpa, gpu, 1, 2 * I, H) catch return error.SkipZigTest;
    if (sp_opt) |sp| {
        defer sp.deinit(gpa, null);
        const want = try gpa.dupe(f32, rig.cpuRows());
        defer gpa.free(want);
        tlsplit.on = true;
        defer tlsplit.on = false;
        // open a segment exactly as sumMixed's puts would: a recorded launch stays
        // pending until segEnd. Without the fix, launchGu buffers k_tl_gu into it.
        const graphs0 = gpu.graphs_on;
        gpu.graphs_on = hal.Backend.graphsAvailable();
        defer gpu.graphs_on = graphs0;
        var z: u64 = 0;
        var ps = [_]?*anyopaque{ &z, &z, &z, &z, &z, &z, &z, &z, &z, &z, &z, &z, &z, &z, &z };
        _ = try gpu.launch(sp.k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &ps);
        const capturing = gpu.mode != .direct;
        if (capturing) {
            @memset(rig.st.moe_y, 0);
            const ran = tlsplit.missRows(&rig.cfg, &rig.st, &rig.m, sp, 0, rig.x, &rig.cs, 1);
            try testing.expect(ran); // the GPU leg ran now, not at the next segEnd
            try testing.expectEqual(@as(@TypeOf(gpu.mode), .direct), gpu.mode); // segment ended, nothing pending capture ahead of the spin
            try testing.expectEqualSlices(f32, want, rig.st.moe_y[0 .. 3 * H]);
        }
        gpu.graphs_on = graphs0;
        gpu.segAbort();
    }
}
