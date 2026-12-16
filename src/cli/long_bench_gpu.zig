//! long_bench.zig's GPU parts: the decode kernels (attn_dev) on synthetic keys and KV.
const std = @import("std");
const Gpu = @import("../engine/gpu.zig").Gpu;
const attn_dev = @import("../engine/attn_dev.zig");
const cost = @import("../engine/long_cost.zig");
const nvfp4 = @import("../kv/nvfp4.zig");
const fp8 = @import("../kv/fp8.zig");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const f32ToBf16 = @import("../pack/safetensors.zig").f32ToBf16;
const lb = @import("long_bench.zig");

const s = cost.qwen4;
const dims: attn_dev.Dims = .{ .nh = s.nh, .nkv = s.nkv, .hd = s.hd, .rot = 64, .ih = s.ih, .D = s.D, .gsz = s.gsz, .kb = s.kb, .eps = 1e-6 };
const reps = 50;

/// Old kernels (one top-k block), then the new (score2, two levels); pick: a keys-only
/// layer's whole selection (iq up, sel down, a sync).
pub const Sel = struct { score: f64 = 0, score8: f64 = 0, topk: f64 = 0, score2: f64 = 0, score2_8: f64 = 0, topk2: f64 = 0, pick: f64 = 0 };

/// ms of a layer's score (f32 and FP8 keys) and top-k at n tokens.
pub fn select(gpa: std.mem.Allocator, gpu: *Gpu, r: std.Random, n: usize) !Sel {
    const ng = n / s.gsz;
    const a = try attn_dev.AttnDev.init(gpa, gpu, dims, 1);
    defer a.deinit();
    try a.reserve(n);
    const D = s.D;
    const chunk = 4096; // keys made and sent a slice at a time
    const dg = try B.alloc(ng * D * 4);
    defer B.free(dg);
    const d8 = try B.alloc(ng * fp8.rowBytes(D));
    defer B.free(d8);
    const kf = try gpa.alloc(f32, chunk * D);
    defer gpa.free(kf);
    const k8 = try gpa.alloc(u8, chunk * fp8.rowBytes(D));
    defer gpa.free(k8);
    var g: usize = 0;
    while (g < ng) : (g += chunk) {
        const m = @min(chunk, ng - g);
        for (kf[0 .. m * D]) |*v| v.* = r.floatNorm(f32);
        for (0..m) |i| fp8.encodeRow(kf[i * D ..][0..D], k8[i * fp8.rowBytes(D) ..][0..fp8.rowBytes(D)]);
        try B.upload(dg + g * D * 4, std.mem.sliceAsBytes(kf[0 .. m * D]), gpu.stream);
        try B.upload(d8 + g * fp8.rowBytes(D), k8[0 .. m * fp8.rowBytes(D)], gpu.stream);
    }
    const iq = try gpu.allocF32(s.ih * D);
    defer gpu.freeDev(iq);
    try gpu.put(iq, kf[0 .. s.ih * D]);
    a.setMeta(n);
    try gpu.put(a.meta, a.host_meta);
    var out: Sel = .{};
    out.score = try timeScore(a, gpu, dg, iq, false);
    out.score8 = try timeScore(a, gpu, d8, iq, true);
    out.topk = try timeTopk(a, gpu);
    // the new path: select (score2 and two levels) less score2 alone
    a.f8 = false;
    out.score2 = try timeSelect(a, gpu, dg, iq, true);
    out.topk2 = try timeSelect(a, gpu, dg, iq, false) - out.score2;
    a.f8 = true;
    out.score2_8 = try timeSelect(a, gpu, d8, iq, true);
    a.f8 = false;
    a.layers[0] = .{ .g = dg, .keys = true, .kg = ng };
    defer a.layers[0] = null; // dg is freed above
    var rows = @import("../kv/pages.zig").Rows.init(4 * D);
    rows.len = ng; // nothing new to send
    var sel: [512]u32 = undefined;
    var best: f64 = 1e9;
    for (0..3) |_| {
        const t0 = Gpu.now();
        for (0..reps) |_| try a.pick(0, &rows, kf[0 .. s.ih * D], &sel);
        best = @min(best, lb.ms(Gpu.now() - t0) / reps);
    }
    out.pick = best;
    return out;
}

fn timeTopk(a: *attn_dev.AttnDev, gpu: *Gpu) !f64 {
    var one: [1]f32 = undefined;
    var best: f64 = 1e9;
    for (0..3) |_| {
        const t0 = Gpu.now();
        for (0..reps) |_| try topk(a);
        try gpu.get(&one, a.sel);
        best = @min(best, lb.ms(Gpu.now() - t0) / reps);
    }
    return best;
}

/// select's time, or with score_only its score2 launch alone.
fn timeSelect(a: *attn_dev.AttnDev, gpu: *Gpu, keys: hal.DevPtr, iq: hal.DevPtr, score_only: bool) !f64 {
    var one: [1]f32 = undefined;
    var best: f64 = 1e9;
    const f = a.g2[@intFromBool(a.f8)];
    for (0..3) |_| {
        const t0 = Gpu.now();
        for (0..reps) |_| if (score_only) try score2(a, f, keys, iq) else try a.select(keys, iq);
        try gpu.get(&one, a.sel);
        best = @min(best, lb.ms(Gpu.now() - t0) / reps);
    }
    return best;
}

fn score2(a: *attn_dev.AttnDev, f: hal.Func, keys: hal.DevPtr, iq: hal.DevPtr) !void {
    const m = a.m;
    var g = keys;
    var q = iq;
    var me = a.meta;
    var sc = a.scores;
    var ih: u32 = @intCast(m.ih);
    var D: u32 = @intCast(m.D);
    var gs: u32 = @intCast(m.gsz);
    var kb: u32 = @intCast(m.kb);
    var inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.D)));
    var p = [_]?*anyopaque{ &g, &q, &me, &sc, &ih, &D, &gs, &kb, &inv };
    try a.gpu.launch(f, .{ @intCast((a.cap / m.gsz + 255) / 256), 1, 1 }, .{ 128, 1, 1 }, 0, &p);
}

fn timeScore(a: *attn_dev.AttnDev, gpu: *Gpu, keys: hal.DevPtr, iq: hal.DevPtr, f8: bool) !f64 {
    var one: [1]f32 = undefined;
    var best: f64 = 1e9;
    for (0..3) |_| {
        const t0 = Gpu.now();
        for (0..reps) |_| try score(a, keys, iq, f8);
        try gpu.get(&one, a.scores);
        best = @min(best, lb.ms(Gpu.now() - t0) / reps);
    }
    return best;
}

fn score(a: *attn_dev.AttnDev, keys: hal.DevPtr, iq: hal.DevPtr, f8: bool) !void {
    const m = a.m;
    var g = keys;
    var q = iq;
    var me = a.meta;
    var sc = a.scores;
    var ih: u32 = @intCast(m.ih);
    var D: u32 = @intCast(m.D);
    var gs: u32 = @intCast(m.gsz);
    var kb: u32 = @intCast(m.kb);
    var inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.D)));
    var p = [_]?*anyopaque{ &g, &q, &me, &sc, &ih, &D, &gs, &kb, &inv };
    const ng = a.cap / m.gsz;
    // Vulkan's k_attn_score stages only ih*(D+64) (keys from memory); CUDA/Metal stage keys too
    const smem: usize = if (hal.vulkan()) 4 * m.ih * (m.D + 64) else 4 * (64 * (m.D + 1) + m.ih * (m.D + 64));
    try a.gpu.launch(a.f[if (f8) 6 else 1], .{ @intCast((ng + 63) / 64), 1, 1 }, .{ @intCast(64 * m.ih), 1, 1 }, @intCast(smem), &p);
}

fn topk(a: *attn_dev.AttnDev) !void {
    var sc = a.scores;
    var me = a.meta;
    var se = a.sel;
    var gs: u32 = @intCast(a.m.gsz);
    var kb: u32 = @intCast(a.m.kb);
    var p = [_]?*anyopaque{ &sc, &me, &se, &gs, &kb };
    try a.gpu.launch(a.f[2], .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, &p);
}

/// ms of a layer's attend over 2048 selected tokens: BF16 and NVFP4 K/V.
pub fn attend(gpa: std.mem.Allocator, gpu: *Gpu, r: std.Random) ![2]f64 {
    const n = 65536;
    const a = try attn_dev.AttnDev.init(gpa, gpu, dims, 1);
    defer a.deinit();
    try a.reserve(n);
    const kvd = s.nkv * s.hd;
    const rb = nvfp4.rowBytes(s.hd);
    const kv = try B.alloc(n * kvd * 2);
    defer B.free(kv);
    const kv4 = try B.alloc(n * s.nkv * rb);
    defer B.free(kv4);
    const row = try gpa.alloc(f32, 4096 * kvd);
    defer gpa.free(row);
    const b16 = try gpa.alloc(u16, 4096 * kvd);
    defer gpa.free(b16);
    const b4 = try gpa.alloc(u8, 4096 * s.nkv * rb);
    defer gpa.free(b4);
    var t: usize = 0;
    while (t < n) : (t += 4096) {
        for (row) |*v| v.* = r.floatNorm(f32);
        for (b16, row) |*d, v| d.* = f32ToBf16(v);
        for (0..4096 * s.nkv) |i| nvfp4.encodeRow(row[i * s.hd ..][0..s.hd], b4[i * rb ..][0..rb]);
        try B.upload(kv + t * kvd * 2, std.mem.sliceAsBytes(b16), gpu.stream);
        try B.upload(kv4 + t * s.nkv * rb, b4, gpu.stream);
    }
    var sel: [512]u32 = undefined;
    lb.randomSel(r, &sel, n / s.gsz);
    try gpu.put(a.sel, @ptrCast(&sel));
    const proj = try gpu.allocF32(2 * s.nh * s.hd);
    defer gpu.freeDev(proj);
    try gpu.put(proj, row[0 .. 2 * s.nh * s.hd]);
    try gpu.put(a.q, row[0 .. s.nh * s.hd]);
    const o = try gpu.allocF32(s.nh * s.hd);
    defer gpu.freeDev(o);
    a.setMeta(n);
    try gpu.put(a.meta, a.host_meta);
    var best: [2]f64 = @splat(1e9);
    var one: [1]f32 = undefined;
    for (0..3) |_| for (0..2) |i| {
        a.nv4 = i == 1;
        const p = if (a.nv4) kv4 else kv;
        const t0 = Gpu.now();
        for (0..reps) |_| try a.attend(p, p, proj, o);
        try gpu.get(&one, o);
        best[i] = @min(best[i], lb.ms(Gpu.now() - t0) / reps);
    };
    return best;
}

/// ms of a prefill chunk's selection on the GPU (pf_sel.zig), keys already up.
pub fn prefill(gpa: std.mem.Allocator, gpu: *Gpu, keys: []const f32, iq: []const f32, ctx: usize, n: usize) !f64 {
    const PfSel = @import("../engine/pf_sel.zig").PfSel;
    const Rows = @import("../kv/pages.zig").Rows;
    var c: @import("../engine/config.zig").Config = undefined;
    c.layer_kinds = &.{.indexed_attention};
    c.idx_heads = s.ih;
    c.idx_head_dim = s.D;
    c.idx_group = s.gsz;
    c.idx_budget = s.gsz * s.kb;
    var rows = Rows.init(4 * s.D);
    defer rows.deinit(gpa);
    const ng = ctx / s.gsz;
    for (0..ng) |g| @memcpy(try rows.put(gpa, g), std.mem.sliceAsBytes(keys[g * s.D ..][0..s.D]));
    var slot: ?*PfSel = null;
    defer if (slot) |x| x.deinit();
    const x = (try PfSel.take(&slot, gpa, gpu, &c, &rows, ctx, n)) orelse return error.NoVram;
    var one: [1]f32 = undefined;
    var best: f64 = 1e9;
    for (0..3) |_| {
        const t0 = Gpu.now();
        try x.select(0, &rows, ctx - n, n, iq, 0, n);
        try gpu.get(&one, x.rows(0));
        best = @min(best, lb.ms(Gpu.now() - t0));
    }
    return best;
}
