//! gdn_tree on random layers (the real dk = dv = 128 and an odd small shape): the pass gives
//! each branch's outputs as gdnRun on that branch alone, to the bit, and writes neither the
//! state nor the history; a commit of any kept prefix gives that run's state to the bit, and
//! the old chunkwise rounds' within their tolerance. ZINC_GDN_ROUND_BENCH=1 times old
//! (copies) against new rounds over 30 layers.
const std = @import("std");
const testing = std.testing;
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const devstep = @import("devstep.zig");
const gdn_tree = @import("gdn_tree.zig");
const Ptr = hal.DevPtr;

pub const Shape = struct { nk: usize, dk: usize, nv: usize, dv: usize, K: usize = 4 };

fn cfgOf(comptime s: Shape) type {
    return struct {
        pub const c = .{ .num_k_heads = s.nk, .k_head_dim = s.dk, .num_v_heads = s.nv, .v_head_dim = s.dv, .conv_kernel = s.K, .rms_norm_eps = 1e-6, .gate_act = .silu };
    };
}

fn fill(a: std.mem.Allocator, r: std.Random, n: usize, s: f32) ![]f32 {
    const v = try a.alloc(f32, n);
    for (v) |*x| x.* = r.floatNorm(f32) * s;
    return v;
}

/// One layer on the GPU: weights, state, a round's projections, outputs; a Dev stub on it.
pub fn Rig(comptime s: Shape) type {
    return struct {
        pub const c = cfgOf(s).c;
        pub const vd = s.nv * s.dv;
        pub const cd = 2 * s.nk * s.dk + vd;
        pub const ns = s.nv * s.dk * s.dv;
        pub const nh = (s.K - 1) * cd;
        gpu: *Gpu,
        d: devstep.Dev,
        gds: [1]?devstep.GdnDev,
        host_s: []f32,
        host_h: []f32,
        bufs: [12]Ptr = @splat(0),
        n: usize,

        pub fn init(x: *@This(), gpu: *Gpu, a: std.mem.Allocator, r: std.Random, n: usize) !void {
            x.* = .{ .gpu = gpu, .d = undefined, .gds = undefined, .host_s = try fill(a, r, ns, 0.05), .host_h = try fill(a, r, nh, 1), .n = n };
            const aexp = try fill(a, r, s.nv, 0.5);
            for (aexp) |*v| v.* = @abs(v.*);
            const host = [_][]const f32{ x.host_s, x.host_h, try fill(a, r, cd * s.K, 0.5), aexp, try fill(a, r, s.nv, 0.5), try fill(a, r, s.dv, 1), try fill(a, r, n * cd, 1), try fill(a, r, n * vd, 1), try fill(a, r, n * s.nv, 1), try fill(a, r, n * s.nv, 1) };
            for (host, 0..) |v, i| {
                x.bufs[i] = try gpu.allocF32(v.len);
                try gpu.put(x.bufs[i], v);
            }
            x.bufs[10] = try gpu.allocF32(n * vd); // o
            x.bufs[11] = try gpu.allocF32(n * cd + ns); // qkv, then the general kernel's scratch
            x.gds[0] = .{ .s = x.bufs[0], .hist = x.bufs[1], .conv = x.bufs[2], .a_exp = x.bufs[3], .dt_bias = x.bufs[4], .norm = x.bufs[5] };
            x.d = undefined;
            x.d.gpu = gpu;
            x.d.gdn = &x.gds;
            x.d.gdn_on_dev = true;
            x.d.kn = null;
            x.d.k128 = null;
            x.d.kc = null;
            x.d.kt = null;
            x.d.k_gdn_keep = null;
            x.d.scr = 0;
            x.d.scr_cap = 0;
            x.d.gdn_regs = false;
        }

        pub fn deinit(x: *@This()) void {
            for (x.bufs) |p| if (p != 0) x.gpu.freeDev(p);
            if (x.d.scr != 0) x.gpu.freeDev(x.d.scr);
        }

        pub fn reset(x: *@This()) !void {
            try x.gpu.put(x.bufs[0], x.host_s);
            try x.gpu.put(x.bufs[1], x.host_h);
        }

        pub fn pass(x: *@This(), segs: []const usize) !void {
            const b = x.bufs;
            var n: usize = 0;
            for (segs) |l| n += l;
            try gdn_tree.run(&x.d, c, 0, n, try gdn_tree.word(segs), b[6], b[7], b[8], b[9], b[10], b[11], b[11] + x.n * cd * 4);
        }

        /// rows [r0, r0 + n) run into the state in place (a commit, or the old rounds' run).
        pub fn rows(x: *@This(), r0: usize, n: usize, regs: bool) !void {
            const b = x.bufs;
            const off = devstep.Dev.off;
            x.d.gdn_regs = regs;
            defer x.d.gdn_regs = false;
            try x.d.gdnRun(c, 0, .{ .s = x.host_s, .hist = x.host_h }, n, off(b[6], r0 * cd), off(b[7], r0 * vd), off(b[8], r0 * s.nv), off(b[9], r0 * s.nv), off(b[10], r0 * vd), off(b[11], r0 * cd));
        }

        fn get(x: *@This(), a: std.mem.Allocator, p: Ptr, len: usize) ![]f32 {
            const v = try a.alloc(f32, len);
            try x.gpu.get(v, p);
            return v;
        }
    };
}

fn bits(x: []const f32) []const u32 {
    return @ptrCast(x);
}

fn check(comptime s: Shape, gpu: *Gpu, a: std.mem.Allocator, r: std.Random, segs: []const usize) !void {
    const R = Rig(s);
    var n: usize = 0;
    for (segs) |l| n += l;
    var x: R = undefined;
    try x.init(gpu, a, r, n);
    defer x.deinit();
    try x.pass(segs);
    const o = try x.get(a, x.bufs[10], n * R.vd);
    try testing.expectEqualSlices(u32, bits(x.host_s), bits(try x.get(a, x.bufs[0], R.ns)));
    try testing.expectEqualSlices(u32, bits(x.host_h), bits(try x.get(a, x.bufs[1], R.nh)));
    var r0: usize = 0;
    for (segs) |len| {
        for ([_]usize{ 1, (len + 1) / 2, len }) |kept| {
            try x.reset();
            try x.rows(r0, kept, true); // the commit
            const got_s = try x.get(a, x.bufs[0], R.ns);
            const got_h = try x.get(a, x.bufs[1], R.nh);
            // its outputs are the pass's for those rows
            try testing.expectEqualSlices(u32, bits(o[r0 * R.vd ..][0 .. kept * R.vd]), bits(try x.get(a, x.bufs[10] + r0 * R.vd * 4, kept * R.vd)));
            // state-only gdnKeep matches gdnRun's state and conv history to the bit
            try x.reset();
            const b = x.bufs;
            const off = devstep.Dev.off;
            try x.d.gdnKeep(R.c, 0, .{ .s = x.host_s, .hist = x.host_h }, kept, off(b[6], r0 * R.cd), off(b[7], r0 * R.vd), off(b[8], r0 * s.nv), off(b[9], r0 * s.nv), off(b[10], r0 * R.vd), off(b[11], r0 * R.cd));
            try testing.expectEqualSlices(u32, bits(got_s), bits(try x.get(a, x.bufs[0], R.ns)));
            try testing.expectEqualSlices(u32, bits(got_h), bits(try x.get(a, x.bufs[1], R.nh)));
            // and its state the old rounds' (chunkwise at dk 128) within their tolerance
            try x.reset();
            try x.rows(r0, kept, false);
            for (got_s, try x.get(a, x.bufs[0], R.ns)) |p, q| try testing.expectApproxEqAbs(q, p, 1e-4 * (1 + @abs(q)));
            try testing.expectEqualSlices(u32, bits(got_h), bits(try x.get(a, x.bufs[1], R.nh)));
        }
        r0 += len;
    }
}

test "a GDN round on the GPU: branches as run alone, the state untouched, any prefix kept" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7e3);
    const shapes = [_][]const usize{ &.{1}, &.{3}, &.{8}, &.{ 3, 3 }, &.{ 5, 1, 4 }, &.{ 2, 6, 3, 4 }, &.{ 9, 9, 9, 9 } };
    for (shapes) |segs| {
        try check(.{ .nk = 2, .dk = 128, .nv = 4, .dv = 128 }, gpu, a, prng.random(), segs);
        try check(.{ .nk = 2, .dk = 6, .nv = 4, .dv = 10 }, gpu, a, prng.random(), segs);
        try check(.{ .nk = 1, .dk = 40, .nv = 3, .dv = 72, .K = 3 }, gpu, a, prng.random(), segs);
    }
}

test {
    _ = @import("gdn_tree.zig");
    _ = @import("gdn_tree_bench.zig");
}
