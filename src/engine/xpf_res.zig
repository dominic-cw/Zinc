//! Prefill's routed experts on the GPU where decode already holds them: layers the expert
//! cache keeps resident in VRAM (ZINC_XRES_LAYERS, xcache.res) run their chunk's experts
//! straight from those slots with xpf.zig's kernels (k_xpf_*_r: an expert's tiles and
//! scales a slot apart), so nothing streams from RAM. On a unified-memory APU with every
//! layer resident this is the whole of prefill's experts; xpf.zig remains for the rest.
//! Vulkan only (the _r kernels); BP3 or Q4 gate_up, Q4 down. ZINC_XPF_RES=0 turns it off.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const bpx = @import("bpx.zig");
const moe = @import("moe.zig");
const xcache = @import("xcache.zig");

const Ptr = hal.DevPtr;
const TN = 32; // slots a work item (as xpf.zig)
const rot_max = 2048;

pub const XRes = struct {
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    xc: *xcache.XCache,
    E: usize,
    H: usize,
    I: usize,
    k: usize,
    cap: usize,
    gu4: []bool, // [layer] Q4 gate_up (else BP3)
    ok: []bool, // [layer] runs here
    seeds: []?[2]u32, // [layer] rotation seeds (gate_up, down)
    wmax: usize,
    host: []u32, // [work uint4 * wmax | order | inv | wts]
    all: Ptr = 0,
    xq: Ptr = 0,
    xs: Ptr = 0,
    gu: Ptr = 0,
    aq: Ptr = 0,
    as: Ptr = 0,
    yk: Ptr = 0,
    tab: Ptr = 0,
    // quant_x, rot_quant_xn, gu (BP3), gu (Q4), xc_act, xc_act_rot, dn, sum
    k_: [8]hal.Func = undefined,
    h: bool = false, // the _h kernels: 128 rows a workgroup
    h2: bool = false, // their _h2 tiling: 4 subgroups (128 threads)

    fn hOn() bool {
        if (libc.getenv("ZINC_XPF_H")) |v| return !std.mem.eql(u8, std.mem.span(v), "0");
        return true;
    }

    pub fn off() bool {
        if (libc.getenv("ZINC_XPF_RES")) |v| return std.mem.eql(u8, std.mem.span(v), "0");
        return false;
    }

    /// For chunks of up to `cap` tokens; null if no layer qualifies (or not Vulkan).
    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, xc: *xcache.XCache, layers: []const ?bpx.Layer, E: usize, H: usize, I: usize, k: usize, cap: usize) !?*XRes {
        if (!hal.vulkan() or off()) return null;
        const P = cap * k;
        if (P == 0 or P > 65535 or H % 128 != 0 or I % 128 != 0) return null;
        const x = try gpa.create(XRes);
        errdefer gpa.destroy(x);
        x.* = .{ .gpa = gpa, .gpu = gpu, .xc = xc, .E = E, .H = H, .I = I, .k = k, .cap = cap, .gu4 = &.{}, .ok = &.{}, .seeds = &.{}, .wmax = P / TN + E, .host = &.{} };
        x.gu4 = try gpa.alloc(bool, layers.len);
        x.ok = try gpa.alloc(bool, layers.len);
        x.seeds = try gpa.alloc(?[2]u32, layers.len);
        x.host = try gpa.alloc(u32, 4 * x.wmax + 3 * P);
        errdefer x.deinit();
        var n: usize = 0;
        for (layers, 0..) |l, li| {
            x.ok[li] = false;
            x.gu4[li] = false;
            x.seeds[li] = null;
            const ly = l orelse continue;
            if (li >= xc.res.len or xc.res[li] == 0) continue;
            if (!qualifies(ly, E, H, I)) continue;
            if (ly.rot) |r| {
                if (H > rot_max or I > rot_max) continue;
                x.seeds[li] = .{ r.gu_seed, r.dn_seed };
            }
            x.gu4[li] = ly.gu[0].kind == .q4;
            x.ok[li] = true;
            n += 1;
        }
        if (n == 0) {
            x.deinit();
            return null;
        }
        const tc = gpu.hasTc() and !@import("gpu.zig").tc_off;
        inline for (.{ "k_quant_x", "k_rot_quant_xn" }, 0..) |name, i| x.k_[i] = try gpu.func(name);
        x.k_[2] = try gpu.func(if (tc) "k_xpf_gu_r_tc" else "k_xpf_gu_r");
        // f16 cooperative matrices (no per-group int32 tile through shared memory), where
        // the device has them; ZINC_XPF_H=0 keeps the int8 kernels' floats
        const h = tc and hOn();
        x.h = h;
        // (ZINC_XPF_H2=0: the 8-subgroup tiles)
        const h2 = h and if (libc.getenv("ZINC_XPF_H2")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        x.h2 = h2;
        x.k_[3] = try gpu.func(if (h2) "k_xpf_gu_h2" else if (h) "k_xpf_gu_h" else if (tc) "k_xpf_gu4_r_tc" else "k_xpf_gu4_r");
        x.k_[4] = try gpu.func("k_xc_act");
        x.k_[5] = try gpu.func("k_xc_act_rot");
        x.k_[6] = try gpu.func(if (h2) "k_xpf_dn_h2" else if (h) "k_xpf_dn_h" else if (tc) "k_xpf_dn_r_tc" else "k_xpf_dn_r");
        x.k_[7] = try gpu.func("k_xpf_sum");
        x.all = try gpu.allocF32(1);
        try gpu.put(x.all, &.{@bitCast(@as(u32, 0xffffffff))});
        const sizes = [_]usize{ cap * H, cap * H / 16, P * 8 * I, P * I, P * I / 16, P * 4 * H, 4 * x.host.len };
        for ([_]*Ptr{ &x.xq, &x.xs, &x.gu, &x.aq, &x.as, &x.yk, &x.tab }, sizes) |p, sz| p.* = try B.alloc(sz);
        return x;
    }

    pub fn deinit(x: *XRes) void {
        B.syncStream(x.gpu.stream) catch {};
        for ([_]Ptr{ x.all, x.xq, x.xs, x.gu, x.aq, x.as, x.yk, x.tab }) |p| if (p != 0) B.free(p);
        x.gpa.free(x.gu4);
        x.gpa.free(x.ok);
        x.gpa.free(x.seeds);
        x.gpa.free(x.host);
        x.gpa.destroy(x);
    }

    pub fn has(x: *const XRes, li: usize) bool {
        return li < x.ok.len and x.ok[li];
    }

    /// y (device, [n][H]) = model layer li's routed experts for the n tokens of xd (device,
    /// [n][H]), routed and grouped in b (moe.sortSlots / moe.group).
    pub fn run(x: *XRes, li: usize, b: *const moe.Batch, n: usize, xd: Ptr, y: Ptr) !void {
        std.debug.assert(n <= x.cap and x.has(li));
        const gpu = x.gpu;
        const H = x.H;
        const I = x.I;
        const P = n * x.k;
        const Pc = x.cap * x.k;
        const work = x.host[0 .. 4 * x.wmax];
        const order = x.host[4 * x.wmax ..][0..Pc];
        const inv = x.host[4 * x.wmax + Pc ..][0..Pc];
        const wts = x.host[4 * x.wmax + 2 * Pc ..][0..Pc];
        // slots grouped by expert, experts in id order: order is the batch's own
        @memcpy(order[0..P], b.order[0..P]);
        @memcpy(wts[0..P], @as([]const u32, @ptrCast(b.wts[0..P])));
        for (order[0..P], 0..) |sl, i| inv[sl] = @intCast(i);
        var nw: u32 = 0;
        for (0..x.E) |e| {
            var t = b.start[e];
            while (t < b.start[e + 1]) : (t += TN) {
                work[4 * nw ..][0..4].* = .{ @intCast(e), t, @min(TN, b.start[e + 1] - t), 0 };
                nw += 1;
            }
        }
        if (nw == 0) return error.NoRoutedSlots;
        try gpu.put(x.tab, @ptrCast(x.host));
        // x to int8 per 64, rotated with the layer's signs if it has them
        var px = xd;
        var pq = x.xq;
        var ps = x.xs;
        const seeds = x.seeds[li];
        if (seeds) |sd| {
            var cols: u32 = @intCast(H);
            var seed = sd[0];
            var p = [_]?*anyopaque{ &px, &pq, &ps, &cols, &seed };
            try gpu.launch(x.k_[1], .{ @intCast(n), 1, 1 }, .{ @intCast(@min(1024, H / 2)), 1, 1 }, 0, &p);
        } else {
            var flat: u32 = @intCast(n * H);
            var p = [_]?*anyopaque{ &px, &pq, &ps, &flat };
            try gpu.launch(x.k_[0], .{ @intCast((n * H / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
        }
        const base = x.xc.res[li];
        const o = x.xc.off;
        var est: u64 = x.xc.slot_bytes;
        // gate_up of every slot: [P][2I] by position
        {
            var w = base + o[0];
            var sc = base + o[1];
            var wk = x.tab;
            var ord = x.tab + 16 * x.wmax;
            var kk: u32 = @intCast(x.k);
            var out = x.gu;
            var rows: u32 = @intCast(2 * I);
            var cols: u32 = @intCast(H);
            var p1 = [_]?*anyopaque{ &w, &sc, &wk, &pq, &ps, &ord, &kk, &out, &rows, &cols, &est };
            const bm: u32 = if (x.h and x.gu4[li]) 128 else 64;
            try gpu.launch(if (x.gu4[li]) x.k_[3] else x.k_[2], .{ rows / bm, nw, 1 }, .{ if (x.h2 and x.gu4[li]) 128 else 256, 1, 1 }, 0, &p1);
        }
        // silu(gate) * up to int8
        {
            var g = x.gu;
            var all = x.all;
            var a = x.aq;
            var as = x.as;
            var Iu: u32 = @intCast(I);
            if (seeds) |sd| {
                var seed = sd[1];
                var p2 = [_]?*anyopaque{ &g, &all, &a, &as, &Iu, &seed };
                try gpu.launch(x.k_[5], .{ @intCast(P), 1, 1 }, .{ @intCast(@min(1024, I / 2)), 1, 1 }, 0, &p2);
            } else {
                var p2 = [_]?*anyopaque{ &g, &all, &a, &as, &Iu };
                try gpu.launch(x.k_[4], .{ @intCast((I / 64 + 7) / 8), @intCast(P), 1 }, .{ 256, 1, 1 }, 0, &p2);
            }
        }
        // down of every slot: [P][H] by position
        {
            var wd = base + o[2];
            var sd2 = base + o[3];
            var wk = x.tab;
            var aq = x.aq;
            var asd = x.as;
            var yk = x.yk;
            var rows2: u32 = @intCast(H);
            var cols2: u32 = @intCast(I);
            var p3 = [_]?*anyopaque{ &wd, &sd2, &wk, &aq, &asd, &yk, &rows2, &cols2, &est };
            try gpu.launch(x.k_[6], .{ rows2 / @as(u32, if (x.h) 128 else 64), nw, 1 }, .{ if (x.h2) 128 else 256, 1, 1 }, 0, &p3);
        }
        // y = the weighted sum of each token's slots
        {
            var yk = x.yk;
            var w = x.tab + 4 * (4 * x.wmax + 2 * Pc);
            var pinv = x.tab + 4 * (4 * x.wmax + Pc);
            var py = y;
            var Hu: u32 = @intCast(H);
            var kk: u32 = @intCast(x.k);
            var nn: u32 = @intCast(n);
            var a: u32 = 0;
            var p = [_]?*anyopaque{ &yk, &w, &pinv, &py, &Hu, &kk, &nn, &a };
            try gpu.launch(x.k_[7], .{ @intCast((n * H + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
        }
    }
};

/// Every expert of the layer in BP3 or Q4 gate_up and Q4 down, no zeros, the shapes the
/// kernels take.
fn qualifies(l: bpx.Layer, E: usize, H: usize, I: usize) bool {
    if (l.gu.len != E or l.dn.len != E) return false;
    const gk = l.gu[0].kind;
    if (gk != .bp3 and gk != .q4) return false;
    for (l.gu, l.dn) |g, d| {
        if (g.kind != gk or d.kind != .q4) return false;
        if (g.rows != 2 * I or g.cols != H or g.n_groups != H / 128 or g.n_row_tiles != 2 * I / 8) return false;
        if (d.rows != H or d.cols != I or d.n_groups != I / 128 or d.n_row_tiles != H / 8) return false;
    }
    return true;
}
