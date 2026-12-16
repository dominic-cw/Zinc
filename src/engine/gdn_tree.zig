//! A speculative round's GDN layer on the GPU without state copies (gdn_tree.cuh): every
//! node, a chain or branches from the round's start, from the layer's VRAM state, which no
//! launch writes; keep commits the kept rows in place with gdnRun on the register kernel
//! (Dev.gdn_regs), the arithmetic the pass used. TreeWY / Twig's "no per-node snapshot",
//! ReplaySSM's rollback as nothing to undo. ZINC_GDN_SNAP=1 keeps the old copies.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Dev = @import("devstep.zig").Dev;
const Ptr = hal.DevPtr;

/// Most rows and branches a round can have (tree's bytes).
pub const max_rows = 255;
pub const max_segs = 9;

/// The kernels' tree word for branches of these lengths: byte i is branch i+1's first row.
pub fn word(segs: []const usize) !u64 {
    if (segs.len == 0 or segs.len > max_segs) return error.TreeUnsupported;
    var w: u64 = 0;
    var o: usize = 0;
    for (segs, 0..) |l, i| {
        if (l == 0) return error.TreeUnsupported;
        if (i > 0) w |= @as(u64, o) << @intCast(8 * (i - 1));
        o += l;
    }
    if (o > max_rows) return error.TreeUnsupported;
    return w;
}

/// Whether the pass keeps its columns in registers (else it needs scratch: scratchFloats).
pub fn inRegs(c: anytype) bool {
    return c.k_head_dim == 128 and c.v_head_dim <= 128;
}

/// Floats of scratch state the general kernel needs (none in registers).
pub fn scratchFloats(c: anytype) usize {
    return if (inRegs(c)) 0 else c.num_v_heads * c.k_head_dim * c.v_head_dim;
}

/// Layer li's GDN over n rows (projections raw, z, a, b in VRAM, [n][...]) from its state;
/// head outputs into o [n][vd]; qkv [n][cd] and scratch (scratchFloats) are scratch.
pub fn run(d: *Dev, c: anytype, li: usize, n: usize, tree: u64, raw: Ptr, zp: Ptr, ap: Ptr, bp: Ptr, op: Ptr, qkv: Ptr, scratch: Ptr) !void {
    const nk = c.num_k_heads;
    const dk = c.k_head_dim;
    const nv = c.num_v_heads;
    const dv = c.v_head_dim;
    const key_dim = nk * dk;
    const cd = 2 * key_dim + nv * dv;
    const gd = d.gdn[li].?;
    if (d.kn == null) d.kn = .{ try d.gpu.func("k_gdn_conv_n"), try d.gpu.func("k_l2norm_n"), try d.gpu.func("k_gdn_head_n") };
    if (d.kt == null) d.kt = .{ try d.gpu.func("k_gdn_conv_t"), try d.gpu.func("k_gdn_head_t"), try d.gpu.func("k_gdn_head_t128") };
    const kt = d.kt.?;
    var rawp = raw;
    var conv = gd.conv;
    var hist = gd.hist;
    var qkvp = qkv;
    var cdu: u32 = @intCast(cd);
    var K: u32 = @intCast(c.conv_kernel);
    var nn: u32 = @intCast(n);
    var tw = tree;
    var p1 = [_]?*anyopaque{ &rawp, &conv, &hist, &qkvp, &cdu, &K, &nn, &tw };
    try d.gpu.launch(kt[0], Dev.grid(cd), .{ 256, 1, 1 }, 0, &p1);
    // the q/k norms as gdnRun's: an inline copy rounds differently than k_l2norm_n
    // on some targets (sm_61 clang) and a commit must match the pass to the bit
    {
        var dku: u32 = @intCast(dk);
        var qs: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));
        var one: f32 = 1.0;
        var nku: u32 = @intCast(nk);
        const nb: u32 = @intCast(@min(1024, std.mem.alignForward(usize, dk, 32)));
        var kp = Dev.off(qkv, key_dim);
        var pq = [_]?*anyopaque{ &qkvp, &dku, &qs, &nku, &cdu };
        try d.gpu.launch(d.kn.?[1], .{ @intCast(n * nk), 1, 1 }, .{ nb, 1, 1 }, 0, &pq);
        var pk = [_]?*anyopaque{ &kp, &dku, &one, &nku, &cdu };
        try d.gpu.launch(d.kn.?[1], .{ @intCast(n * nk), 1, 1 }, .{ nb, 1, 1 }, 0, &pk);
    }
    var dku: u32 = @intCast(dk);
    var s = gd.s;
    var kd: u32 = @intCast(key_dim);
    var zz = zp;
    var aa = ap;
    var bb = bp;
    var aexp = gd.a_exp;
    var dtb = gd.dt_bias;
    var nw = gd.norm;
    var oo = op;
    var dvu: u32 = @intCast(dv);
    var rep: u32 = @intCast(nv / nk);
    var eps: f32 = c.rms_norm_eps;
    var gsl: u32 = if (c.gate_act == .silu) 1 else 0;
    var nvu: u32 = @intCast(nv);
    if (inRegs(c)) {
        var ph = [_]?*anyopaque{ &s, &qkvp, &cdu, &kd, &zz, &aa, &bb, &aexp, &dtb, &nw, &oo, &dvu, &rep, &eps, &gsl, &nvu, &nn, &tw };
        return d.gpu.launch(kt[2], .{ @intCast(nv), 1, 1 }, .{ if (hal.vulkan()) 512 else 128, 1, 1 }, 0, &ph); // (Vulkan: head1n's 512)
    }
    var w = scratch;
    var ph = [_]?*anyopaque{ &s, &w, &qkvp, &cdu, &kd, &zz, &aa, &bb, &aexp, &dtb, &nw, &oo, &dku, &dvu, &rep, &eps, &gsl, &nvu, &nn, &tw };
    const hb: u32 = @intCast(std.mem.alignForward(usize, dv, 32));
    try d.gpu.launch(kt[1], .{ @intCast(nv), 1, 1 }, .{ hb, 1, 1 }, @intCast(2 * dk * 4), &ph);
}

test "the tree word: each branch's first row a byte" {
    try std.testing.expectEqual(@as(u64, 0), try word(&.{5}));
    try std.testing.expectEqual(@as(u64, 3), try word(&.{ 3, 3 }));
    try std.testing.expectEqual(@as(u64, 4 | 5 << 8 | 7 << 16), try word(&.{ 4, 1, 2, 3 }));
    try std.testing.expectError(error.TreeUnsupported, word(&.{ 200, 100 }));
    try std.testing.expectError(error.TreeUnsupported, word(&.{}));
}
