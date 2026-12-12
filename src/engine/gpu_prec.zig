//! The precision each per-token matrix gets in VRAM when the trunk goes up as int8.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const Model = @import("model.zig").Model;
const Mat = @import("mat.zig").Mat;
const Hyper = @import("hyper.zig").Hyper;
const gpu_mod = @import("gpu.zig");
const Gpu = gpu_mod.Gpu;
const descr = @import("descr.zig");
const mv_spec = @import("mv_spec.zig");

/// router stays last (offload.n_classes).
pub const Class = enum { lm_head, mixer, hyper_down, hyper_up, hyper_inj, gdn_ab, gdn_qkv, gdn_z, gdn_out, attn, shared, ple, router };

/// q8: int8, a scale per 64, int8 activations. fine: int8, a scale per 2^fineGl(), float
/// activations. bf16: as stored.
pub const Prec = enum { q8, fine, bf16 };

/// Defaults of ZINC_GPU_EXACT and ZINC_GPU_FINE ("none" for neither). The model amplifies
/// errors in the GDN gates and the hyper-connections (real-model KL, 2026-12-07).
pub const default_exact = "none";
pub const default_fine = "none";
/// When VRAM allows (gpu_opt.setup decides): all hyper and GDN matrices bf16, which brings
/// the int8 trunk's KL vs bf16 from ~0.027 to ~0.0015 on the real model for +1.25 GiB.
pub const roomy_exact = "hyper,gdn";
pub var auto_exact: []const u8 = default_exact;

pub fn of(model: *const Model, m: Mat) Prec {
    const c = classOf(model, m) orelse return .q8;
    if (c == .router) return .bf16; // decides which experts run (docs/01 D7)
    if (inList(env("ZINC_GPU_EXACT", auto_exact), c)) return .bf16;
    if (inList(env("ZINC_GPU_FINE", default_fine), c)) return .fine;
    return .q8;
}

/// log2 of the fine group: ZINC_GPU_FINE_GROUP=16|32|64, default 32.
pub fn fineGl() u8 {
    const v = std.mem.span(libc.getenv("ZINC_GPU_FINE_GROUP") orelse return 5);
    return if (std.mem.eql(u8, v, "16")) 4 else if (std.mem.eql(u8, v, "64")) 6 else 5;
}

fn env(name: [*:0]const u8, default: []const u8) []const u8 {
    return if (libc.getenv(name)) |v| std.mem.span(v) else default;
}

/// `list` names classes, or the groups hyper, gdn and gdn_rest (qkv, z, out).
pub fn inList(list: []const u8, c: Class) bool {
    const t = @tagName(c);
    var it = std.mem.splitScalar(u8, list, ',');
    while (it.next()) |x| {
        if (std.mem.eql(u8, x, t)) return true;
        if (std.mem.eql(u8, x, "hyper") and std.mem.startsWith(u8, t, "hyper_")) return true;
        if (std.mem.eql(u8, x, "gdn") and std.mem.startsWith(u8, t, "gdn_")) return true;
        if (std.mem.eql(u8, x, "gdn_rest") and (c == .gdn_qkv or c == .gdn_z or c == .gdn_out)) return true;
    }
    return false;
}

pub fn classOf(model: *const Model, m: Mat) ?Class {
    const p = m.data.ptr;
    if (p == model.lm_head.data.ptr) return .lm_head;
    if (p == model.mixer.down.data.ptr or p == model.mixer.up.data.ptr) return .mixer;
    for (model.layers) |*l| {
        for ([_]*const Hyper{ &l.attn_hc, &l.mlp_hc }) |h| {
            if (p == h.down.data.ptr) return .hyper_down;
            if (p == h.up.data.ptr) return .hyper_up;
            if (h.inject) |j| if (p == j.data.ptr) return .hyper_inj;
        }
        if (l.gdn) |g| {
            if (p == g.a.data.ptr or p == g.b.data.ptr) return .gdn_ab;
            if (p == g.qkv.data.ptr) return .gdn_qkv;
            if (p == g.z.data.ptr) return .gdn_z;
            if (p == g.out.data.ptr) return .gdn_out;
        }
        if (l.attn) |a| for ([_]Mat{ a.q, a.k, a.v, a.o, a.idx }) |x| if (p == x.data.ptr) return .attn;
        const mo = l.moe;
        if (p == mo.router.data.ptr or p == mo.sh_scale.data.ptr) return .router;
        for ([_]Mat{ mo.sh_gate, mo.sh_up, mo.sh_down }) |x| if (p == x.data.ptr) return .shared;
        if (l.ple) |q| if (p == q.key.data.ptr or p == q.value.data.ptr) return .ple;
    }
    return null;
}

/// ZINC_TRUNK_Q6=1 and usable (Gpu.trunkQ6Usable): set once by gpu_opt.setup, before the plan.
pub var trunk_q6 = false;

/// ZINC_TRUNK_Q4 (Gpu.trunkQ4Usable): 0 off, 1 the trunk as q4g but the lm_head, 2 with it.
pub var trunk_q4: u8 = 0;

/// Whether `m`, were it int8 per 64, goes up as q4g: an int8-able matrix the q4 kernels take
/// (columns a multiple of 64), not the router (its picks), not a small one (little to save:
/// under 256 rows), the lm_head only at trunk_q4 2.
pub fn q4Role(model: *const Model, m: Mat) bool {
    if (trunk_q4 == 0 or !Gpu.q8Ok(m) or m.cols % 64 != 0 or m.rows < 256) return false;
    if (m.data.ptr == model.lm_head.data.ptr) return trunk_q4 >= 2;
    const c = classOf(model, m) orelse return false;
    return c != .router;
}

/// Whether `m`, were it stored as int8 per 64, goes up as q6 (Gpu.uploadQ6Many) instead: its
/// model has the specialized kernels (so every one-row matvec on it has an mvs_q6q8 kernel for
/// its width) and no fused kernel reads it as int8 (q6Excluded). The switch is `trunk_q6`'s.
pub fn q6Role(model: *const Model, m: Mat) bool {
    if (!Gpu.q8Ok(m)) return false;
    if (!q6_test_any and (mv_spec.choices(.q6q8, m.cols).len == 0 or descr.match(&model.cfg) == null)) return false;
    return !q6Excluded(model, m);
}

/// Tests: the tiny model has no descriptor and no model widths; q6Role skips those two checks.
pub var q6_test_any = false;

/// Matrices a fused kernel reads as int8 (k_hc_up_mix: the hyper-connections' up matvecs;
/// k_mv_silu_q8_512: the shared experts' down), and those outside the plan's classes.
pub fn q6Excluded(model: *const Model, m: Mat) bool {
    const c = classOf(model, m) orelse return true;
    if (c == .router or c == .hyper_up) return true;
    const p = m.data.ptr;
    if (p == model.mixer.up.data.ptr) return true;
    for (model.layers) |*l| if (p == l.moe.sh_down.data.ptr) return true;
    return false;
}

/// VRAM bytes of `m` as int8 per 64, fine int8 and bf16. With trunk_q6, `q8` is its q6 size
/// where it goes up as q6 (offload.kindOf), so the plan sees the VRAM that frees.
pub const Sizes = struct { q8: u64 = 0, fine: u64 = 0, bf16: u64 = 0 };

pub fn sizes(m: Mat) Sizes {
    return sizesFor(m, false);
}

pub fn sizesFor(m: Mat, q6: bool) Sizes {
    if (!Gpu.q8Ok(m)) return .{ .q8 = m.data.len, .fine = m.data.len, .bf16 = m.data.len };
    return .{ .q8 = m.rows * (if (q6) gpu_mod.q6gRowBytes(m.cols, 64) else if (trunk_q4 > 0 and m.cols % 64 == 0 and m.rows >= 256) gpu_mod.q4gRowBytes(m.cols) else Gpu.q8RowBytes(m.cols)), .fine = m.rows * Gpu.q8gRowBytes(m.cols, fineGl()), .bf16 = m.rows * m.cols * 2 };
}

test "class lists: names, groups and none" {
    try std.testing.expect(inList("gdn", .gdn_ab) and inList("gdn_rest", .gdn_z) and !inList("gdn_rest", .gdn_ab));
    try std.testing.expect(inList("attn,hyper", .hyper_inj) and !inList("none", .hyper_up) and !inList("", .attn));
    try std.testing.expect(!inList(default_exact, .gdn_ab) and !inList(default_fine, .hyper_down));
}
