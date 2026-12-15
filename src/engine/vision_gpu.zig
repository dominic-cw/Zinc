//! The vision tower on the GPU (kernels in gpu/vision.cu): f32 residual, f16 activations,
//! tensor-core GEMMs with fused bias/GELU/residual, and flash attention. Several images go
//! as one batch (attention per image). Weights stream up a layer at a time on a second
//! stream while the layer before runs, unless a Resident copy holds them all.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const vision = @import("vision.zig");
const Gpu = @import("gpu.zig").Gpu;
const Mat = @import("mat.zig").Mat;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Img = vision.Img;
const prof = @import("gpu_prof.zig");

/// VRAM left free for everything else.
const margin = 256 << 20;
/// Tokens a pass of the qkv and MLP GEMMs: bounds the scratch.
const chunk = 4096;
/// Scalar kernels instead of the tensor-core ones (null: ZINC_VISION_REF decides; always
/// on the sm_61 kernels).
pub var force_ref: ?bool = null;

const Kern = struct { mma: bool, flash: ?[*:0]const u8 };

fn pick(v: *const vision.Vision, g: *const Gpu) ?Kern {
    if (hal.vulkan()) return null; // (vision.cu has no Vulkan port: the CPU's)
    const c = v.c;
    if (c.hidden % c.heads != 0 or c.hidden % 8 != 0 or c.inter % 8 != 0 or c.out % 2 != 0) return null;
    const hd = c.hidden / c.heads;
    if (hd % 4 != 0) return null;
    for (v.blocks) |b| for ([_]Mat{ b.qkv, b.proj, b.fc1, b.fc2 }) |m| if (m.enc == .q8r64) return null;
    if (v.mfc1.enc == .q8r64 or v.mfc2.enc == .q8r64) return null;
    const ref = !g.hasMma() or (force_ref orelse (libc.getenv("ZINC_VISION_REF") != null));
    const flash: ?[*:0]const u8 = switch (hd) {
        64 => "vg_flash_8",
        72 => "vg_flash_9",
        128 => "vg_flash_16",
        else => null,
    };
    if ((ref or flash == null) and hd > 72) return null; // vg_attn_ref holds 72
    return .{ .mma = !ref, .flash = if (ref) null else flash };
}

fn al(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn k8(c: vision.VConfig) usize {
    return std.mem.alignForward(usize, c.patchDim(), 8);
}

/// Device bytes of n tokens' activations, tables and patch embedding.
fn actBytes(c: vision.VConfig, n: usize) usize {
    const H = c.hidden;
    return al(@max(n * H, n / 4 * c.out) * 4) + al(n * @max(H, k8(c)) * 2) + al(3 * n * H * 2) +
        al(@min(n, chunk) * @max(3 * H * 4, c.inter * 2)) + al(n * 8) + fixedBytes(c);
}

fn fixedBytes(c: vision.VConfig) usize {
    return al(c.pos_side * c.pos_side * c.hidden * 4) + al(c.hidden * 4) + al(c.hidden * k8(c) * 2) + al(c.hidden / c.heads);
}

fn setBytes(mats: []const Mat, vecs: []const []const f32) usize {
    var n: usize = 0;
    for (mats) |m| n += al(m.data.len);
    for (vecs) |x| n += al(x.len * 4);
    return n;
}

/// A layer's weights; the merger's fill two.
fn slotBytes(v: *const vision.Vision) usize {
    var n = al((mergerSet(v).bytes() + 1) / 2);
    for (v.blocks) |*b| n = @max(n, layerSet(b).bytes());
    return n;
}

/// Device bytes to encode n patches (two weight slots unless resident).
pub fn vramBytes(v: *const vision.Vision, n: usize, resident: bool) usize {
    return actBytes(v.c, n) + if (resident) 0 else 2 * slotBytes(v);
}

/// Whether n patches would run here now.
pub fn fits(v: *const vision.Vision, g: *Gpu, n: usize) bool {
    return !g.failed and pick(v, g) != null and g.freeVram() >= vramBytes(v, n, false) + margin;
}

/// A layer's (or the merger's) matrices and vectors, and where they sit on the device.
const Set = struct {
    mats: [4]Mat = undefined,
    nm: usize = 0,
    vecs: [8][]const f32 = undefined,
    nv: usize = 0,

    fn bytes(s: Set) usize {
        return setBytes(s.mats[0..s.nm], s.vecs[0..s.nv]);
    }

    fn put(s: Set, base: hal.DevPtr, st: hal.Stream) !Dev {
        var d: Dev = .{};
        var at = base;
        for (s.mats[0..s.nm], 0..) |m, i| {
            try B.upload(at, m.data, st);
            d.m[i] = at;
            at += al(m.data.len);
        }
        for (s.vecs[0..s.nv], 0..) |x, i| {
            try B.upload(at, std.mem.sliceAsBytes(x), st);
            d.f[i] = at;
            at += al(x.len * 4);
        }
        return d;
    }
};
const Dev = struct { m: [4]hal.DevPtr = @splat(0), f: [8]hal.DevPtr = @splat(0) };

/// qkv proj fc1 fc2; n1w n1b n2w n2b qkv_b proj_b fc1_b fc2_b.
fn layerSet(b: *const vision.Block) Set {
    return .{ .mats = .{ b.qkv, b.proj, b.fc1, b.fc2 }, .nm = 4, .vecs = .{ b.n1w, b.n1b, b.n2w, b.n2b, b.qkv_b, b.proj_b, b.fc1_b, b.fc2_b }, .nv = 8 };
}

/// fc1 fc2; fc1_b fc2_b norm_w norm_b.
fn mergerSet(v: *const vision.Vision) Set {
    var s: Set = .{ .nm = 2, .nv = 4 };
    s.mats[0] = v.mfc1;
    s.mats[1] = v.mfc2;
    s.vecs[0..4].* = .{ v.mfc1_b, v.mfc2_b, v.mnw, v.mnb };
    return s;
}

/// Every layer's weights in VRAM, kept between images (when there is room for them and a
/// full-size image besides): no uploads per image.
pub const Resident = struct {
    buf: hal.DevPtr,
    layers: []Dev,
    merger: Dev,

    /// Null when the VRAM is short (by `spare` too) or the tower cannot run here.
    pub fn init(a: std.mem.Allocator, g: *Gpu, v: *const vision.Vision, spare: usize) !?Resident {
        if (g.failed or pick(v, g) == null) return null;
        var total = mergerSet(v).bytes();
        for (v.blocks) |*b| total += layerSet(b).bytes();
        if (g.freeVram() < total + vramBytes(v, vision.max_patches, true) + margin + spare) return null;
        const buf = try B.allocFor(.vision, total);
        errdefer B.free(buf);
        const layers = try a.alloc(Dev, v.blocks.len);
        errdefer a.free(layers);
        var at = buf;
        for (v.blocks, layers) |*b, *d| {
            d.* = try layerSet(b).put(at, null);
            at += layerSet(b).bytes();
        }
        return .{ .buf = buf, .layers = layers, .merger = try mergerSet(v).put(at, null) };
    }

    pub fn deinit(r: *Resident, a: std.mem.Allocator) void {
        B.free(r.buf);
        a.free(r.layers);
    }
};

/// False when it cannot run here (the caller uses the CPU); errors are the hook's.
pub fn encode(v: *const vision.Vision, a: std.mem.Allocator, g: *Gpu, o: vision.Vision.Opts, imgs: []const Img) !bool {
    if (g.failed) return false;
    const k = pick(v, g) orelse {
        if (hal.vulkan()) std.debug.print("zn: vision on the CPU (the GPU tower is CUDA's only)\n", .{}) else std.debug.print("zn: vision on the CPU (the GPU tower takes float weights, widths a multiple of 8, heads of 64, 72 or 128; up to 72 without tensor cores)\n", .{});
        return false;
    };
    var n: usize = 0;
    for (imgs) |im| n += im.gh * im.gw;
    const need = vramBytes(v, n, o.resident != null) + margin;
    if (g.freeVram() < need) {
        std.debug.print("zn: vision on the CPU ({d} MiB of VRAM free, {d} MiB needed)\n", .{ g.freeVram() >> 20, need >> 20 });
        return false;
    }
    var r: Run = .{ .g = g, .v = v, .k = k, .n = n };
    defer r.deinit();
    r.go(a, o, imgs) catch |e| switch (e) {
        error.Hook => return r.hook_err.?,
        else => {
            std.debug.print("zn: vision on the GPU failed ({s}); using the CPU\n", .{@errorName(e)});
            return false;
        },
    };
    return true;
}

const Run = struct {
    g: *Gpu,
    v: *const vision.Vision,
    k: Kern,
    n: usize, // tokens, all images
    s: hal.Stream = null, // compute
    cs: hal.Stream = null, // weight uploads
    ev: [4]hal.Event = @splat(null), // uploaded, done: by slot
    bufs: [7]hal.DevPtr = @splat(0), // x, h, q, scratch, tok, fixed, two weight slots
    hook_err: ?anyerror = null,

    fn deinit(r: *Run) void {
        if (r.s != null) B.syncStream(r.s) catch {};
        if (r.cs != null) B.syncStream(r.cs) catch {};
        for (r.ev) |e| if (e != null) B.destroyEvent(e);
        for (r.bufs) |p| B.free(p);
        if (r.s != null) B.destroyStream(r.s);
        if (r.cs != null) B.destroyStream(r.cs);
    }

    fn launch(r: *Run, name: [*:0]const u8, grid: [3]u32, block: u32, args: anytype) !void {
        var vals = args;
        var params: [args.len]?*anyopaque = undefined;
        inline for (0..args.len) |i| params[i] = @ptrCast(&vals[i]);
        const f = try r.g.func(name);
        const rec = if (prof.on) prof.before(f, grid, r.s) else null; // ZINC_GPU_PROF=1
        defer prof.after(rec, r.s);
        try B.launch(f, grid, .{ block, 1, 1 }, 0, r.s, &params);
    }

    /// y[t] = act(m x[t] + b) for n tokens; x f16 (mode as vgPut).
    fn gemm(r: *Run, enc: Mat.Enc, w: hal.DevPtr, rows: usize, cols: usize, x: hal.DevPtr, y: hal.DevPtr, b: hal.DevPtr, n: usize, mode: u32) !void {
        const names = if (r.k.mma) [3][*:0]const u8{ "vg_mma_bf16", "vg_mma_f16", "vg_mma_f32" } else [3][*:0]const u8{ "vg_ref_bf16", "vg_ref_f16", "vg_ref_f32" };
        const tile: u32 = if (r.k.mma) 128 else 64;
        const R: u32 = @intCast(rows);
        const N: u32 = @intCast(n);
        try r.launch(names[@backingInt(enc)], .{ (R + tile - 1) / tile, (N + tile - 1) / tile, 1 }, 256, .{ w, x, y, b, R, @as(u32, @intCast(cols)), N, mode });
    }

    fn norm(r: *Run, x: hal.DevPtr, y: hal.DevPtr, w: hal.DevPtr, b: hal.DevPtr) !void {
        const N: u32 = @intCast(r.n);
        try r.launch("vg_layernorm", .{ (N + 7) / 8, 1, 1 }, 256, .{ x, y, w, b, @as(u32, @intCast(r.v.c.hidden)), N });
    }

    fn go(r: *Run, a: std.mem.Allocator, o: vision.Vision.Opts, imgs: []const Img) !void {
        const v = r.v;
        const c = v.c;
        const H = c.hidden;
        const n = r.n;
        const hd = H / c.heads;
        const K8 = k8(c);
        r.s = B.createStream() orelse return error.NoStream;
        r.cs = B.createStream() orelse return error.NoStream;
        for (&r.ev) |*e| e.* = B.createEvent() orelse return error.NoEvent;
        const sizes = [6]usize{ @max(n * H, n / 4 * c.out) * 4, n * @max(H, K8) * 2, 3 * n * H * 2, @min(n, chunk) * @max(3 * H * 4, c.inter * 2), n * 8, fixedBytes(c) };
        for (sizes, 0..) |sz, i| r.bufs[i] = try B.allocFor(.vision, sz);
        const sb = slotBytes(v);
        if (o.resident == null) r.bufs[6] = try B.allocFor(.vision, 2 * sb);
        const x, const h, const q, const scr, const tok, const fixed = r.bufs[0..6].*;
        const pos = fixed;
        const pbias = pos + al(c.pos_side * c.pos_side * H * 4);
        const pw = pbias + al(H * 4);
        const inv = pw + al(H * K8 * 2);
        try r.upload(a, imgs, K8, h, tok, pos, pbias, pw, inv);

        // embedding: bias and position grid, then the patches through the conv's matrix
        try r.launch("vg_pos", .{ @intCast(n), 1, 1 }, 256, .{ x, tok, pos, pbias, @as(u32, @intCast(H)), @as(u32, @intCast(c.pos_side)) });
        try r.gemm(.f16, pw, H, K8, h, x, 0, n, 3);

        const qs: f32 = std.math.log2e / @sqrt(@as(f32, @floatFromInt(hd)));
        const steps = v.blocks.len + 1; // the merger last
        var dev: [2]Dev = undefined;
        if (o.resident == null) {
            dev[0] = try layerSet(&v.blocks[0]).put(r.bufs[6], r.cs);
            try B.recordEvent(r.ev[0], r.cs);
        }
        for (0..steps) |i| {
            const slot = i % 2;
            const d = if (o.resident) |res| (if (i < v.blocks.len) res.layers[i] else res.merger) else blk: {
                try B.waitEvent(r.s, r.ev[slot]);
                break :blk dev[slot];
            };
            if (i < v.blocks.len) {
                const b = &v.blocks[i];
                try r.layer(b, d, x, h, q, scr, tok, inv, qs, imgs);
            } else try r.merger(d, x, h, q);
            try B.recordEvent(r.ev[2 + slot], r.s);
            // the next weights go up while this layer runs (its slot's last user is done)
            // (the merger takes both slots, after this layer)
            if (o.resident == null and i + 1 < steps) {
                const ns = 1 - slot;
                const last = i + 1 == v.blocks.len;
                try B.waitEvent(r.cs, r.ev[2 + ns]);
                if (last) try B.waitEvent(r.cs, r.ev[2 + slot]);
                const set = if (last) mergerSet(v) else layerSet(&v.blocks[i + 1]);
                dev[ns] = try set.put(r.bufs[6] + if (last) 0 else ns * sb, r.cs);
                try B.recordEvent(r.ev[ns], r.cs);
            }
            try B.syncEvent(r.ev[2 + slot]); // the hook sees real progress
            if (i < v.blocks.len) if (o.hook) |hk| for (imgs) |_| hk.f(hk.ctx) catch |e| {
                r.hook_err = e;
                return error.Hook;
            };
        }
        // x holds [n / 4][out]; each image's rows in order
        var off: usize = 0;
        for (imgs) |im| {
            const nm = im.gh * im.gw / 4;
            try B.download(std.mem.sliceAsBytes(im.out[0 .. nm * c.out]), x + off * c.out * 4, r.s);
            off += nm;
        }
        try B.syncStream(r.s);
        if (prof.on) prof.collect();
    }

    /// Host tables up: patches (f16, padded to K8), token places, the conv as f16, the position
    /// grid, rope frequencies.
    fn upload(r: *Run, a: std.mem.Allocator, imgs: []const Img, K8: usize, h: hal.DevPtr, tok: hal.DevPtr, pos: hal.DevPtr, pbias: hal.DevPtr, pw: hal.DevPtr, inv: hal.DevPtr) !void {
        const v = r.v;
        const c = v.c;
        const P = c.patchDim();
        const ph = try a.alloc(f16, r.n * K8);
        defer a.free(ph);
        const tt = try a.alloc([4]u16, r.n);
        defer a.free(tt);
        var t: usize = 0;
        for (imgs) |im| {
            for (0..im.gh * im.gw) |i| {
                const rc = vision.rowCol(i, im.gw, c.merge);
                tt[t] = .{ @intCast(rc[0]), @intCast(rc[1]), @intCast(im.gh), @intCast(im.gw) };
                const dst = ph[t * K8 ..][0..K8];
                for (dst[0..P], im.patches[i * P ..][0..P]) |*e, s| e.* = @floatCast(s);
                @memset(dst[P..], 0);
                t += 1;
            }
        }
        const w16 = try a.alloc(f16, c.hidden * K8);
        defer a.free(w16);
        const pwf = std.mem.bytesAsSlice(f32, v.patch_w.data);
        for (0..c.hidden) |row| {
            for (w16[row * K8 ..][0..P], pwf[row * P ..][0..P]) |*e, s| e.* = @floatCast(s);
            @memset(w16[row * K8 + P ..][0 .. K8 - P], 0);
        }
        const hd = c.hidden / c.heads;
        var fr: [64]f32 = undefined;
        for (fr[0 .. hd / 4], 0..) |*f, i| f.* = vision.ropeInv(c, i);
        try B.upload(h, std.mem.sliceAsBytes(ph), r.s);
        try B.upload(tok, std.mem.sliceAsBytes(tt), r.s);
        try B.upload(pos, std.mem.sliceAsBytes(v.pos), r.s);
        try B.upload(pbias, std.mem.sliceAsBytes(v.patch_b), r.s);
        try B.upload(pw, std.mem.sliceAsBytes(w16), r.s);
        try B.upload(inv, std.mem.sliceAsBytes(fr[0 .. hd / 4]), r.s);
        try B.syncStream(r.s); // before the host copies go
    }

    fn layer(r: *Run, b: *const vision.Block, d: Dev, x: hal.DevPtr, h: hal.DevPtr, q: hal.DevPtr, scr: hal.DevPtr, tok: hal.DevPtr, inv: hal.DevPtr, qs: f32, imgs: []const Img) !void {
        const c = r.v.c;
        const H = c.hidden;
        const n = r.n;
        const hd = H / c.heads;
        const N: u32 = @intCast(n);
        try r.norm(x, h, d.f[0], d.f[1]);
        var t0: usize = 0;
        while (t0 < n) : (t0 += chunk) {
            const m: usize = @min(chunk, n - t0);
            try r.gemm(b.qkv.enc, d.m[0], 3 * H, H, h + t0 * H * 2, scr, d.f[4], m, 0);
            const total: u32 = @intCast(m * 3 * c.heads * (hd / 2));
            try r.launch("vg_rope", .{ (total + 255) / 256, 1, 1 }, 256, .{ scr, q, tok, inv, @as(u32, @intCast(t0)), @as(u32, @intCast(m)), N, @as(u32, @intCast(c.heads)), @as(u32, @intCast(hd)), qs });
        }
        var off: usize = 0;
        for (imgs) |im| {
            const len: u32 = @intCast(im.gh * im.gw);
            const args = .{ q, n * H, N, @as(u32, @intCast(off)), len, h, @as(u32, @intCast(H)) };
            if (r.k.flash) |f|
                try r.launch(f, .{ (len + 127) / 128, @intCast(c.heads), 1 }, 256, args)
            else
                try r.launch("vg_attn_ref", .{ (len + 63) / 64, @intCast(c.heads), 1 }, 64, args ++ .{@as(u32, @intCast(hd))});
            off += len;
        }
        try r.gemm(b.proj.enc, d.m[1], H, H, h, x, d.f[5], n, 3);
        try r.norm(x, h, d.f[2], d.f[3]);
        t0 = 0;
        while (t0 < n) : (t0 += chunk) {
            const m: usize = @min(chunk, n - t0);
            try r.gemm(b.fc1.enc, d.m[2], c.inter, H, h + t0 * H * 2, scr, d.f[6], m, 1);
            try r.gemm(b.fc2.enc, d.m[3], H, c.inter, scr, x + t0 * H * 4, d.f[7], m, 3);
        }
    }

    /// Each 2x2 block's 4 normed patches as one vector: fc1, GELU, fc2 into x.
    fn merger(r: *Run, d: Dev, x: hal.DevPtr, h: hal.DevPtr, q: hal.DevPtr) !void {
        const v = r.v;
        const M = v.c.hidden * v.c.merge * v.c.merge;
        const nm = r.n / (v.c.merge * v.c.merge);
        try r.norm(x, h, d.f[2], d.f[3]);
        try r.gemm(v.mfc1.enc, d.m[0], M, M, h, q, d.f[0], nm, 2);
        try r.gemm(v.mfc2.enc, d.m[1], v.c.out, M, q, x, d.f[1], nm, 0);
    }
};
