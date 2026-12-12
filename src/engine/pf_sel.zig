//! Prefill's indexer selection on the GPU (matvec.cu k_pf_score, k_pf_topk): each
//! attention layer's f32 index keys stay in VRAM across a prompt's chunks (and slices, as
//! pf_attn's K/V do); a chunk's normed, roped index queries go up and its groups [n][kb] stay
//! on the device for pf_attn, or come down for the CPU's attend. Same sums and order as
//! indexer.selectChunk, so the CPU's groups to the bit. ZINC_PF_GSEL=0: the CPU selects.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const Config = @import("config.zig").Config;
const Rows = @import("../kv/pages.zig").Rows;
const Ptr = hal.DevPtr;

const reserve: u64 = 300 << 20; // VRAM left free
/// Bytes of a sub-batch's scores (tests shrink it).
pub var s_bytes: usize = 64 << 20;

pub const PfSel = struct {
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    lix: []i32, // model layer -> attention layer, or -1
    keys: []Ptr, // each attention layer's [cap/gsz][D] f32
    have: []usize, // groups up, each layer
    last: []f32, // each layer's last key up (a rewind changes it)
    cap: usize,
    n_cap: usize,
    tb: usize, // tokens a sub-batch
    iq: Ptr = 0, // [n_cap][(ih+1) D]
    s: Ptr = 0, // [tb][cap/gsz]
    sel: Ptr = 0, // [n_cap][kb]
    f: [2]hal.Func = @splat(null),
    ih: usize,
    D: usize,
    gsz: usize,
    kb: usize,
    owner: ?*const anyopaque = null,

    /// Whether the GPU picks prefill's groups (ZINC_PF_GSEL=0: the CPU does).
    pub fn on() bool {
        return if (std.c.getenv("ZINC_PF_GSEL")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    }

    /// Chunk-layers selected here (tests check the path ran).
    pub var calls: usize = 0;

    fn groupsCap(c: *const Config, cap: usize) usize {
        return std.mem.alignForward(usize, cap / c.idx_group + 1, 64);
    }

    fn subBatch(c: *const Config, cap: usize, n: usize) usize {
        return std.math.clamp(s_bytes / (4 * groupsCap(c, cap)) / 64 * 64, 64, std.mem.alignForward(usize, n, 64));
    }

    /// VRAM for `cap` tokens of context in chunks of n.
    pub fn bytes(c: *const Config, n_attn: usize, cap: usize, n: usize) u64 {
        const G = groupsCap(c, cap);
        const tb = subBatch(c, cap, n);
        const kb = c.idx_budget / c.idx_group;
        return n_attn * G * c.idx_head_dim * 4 + n * (c.idx_heads + 1) * c.idx_head_dim * 4 + tb * G * 4 + n * kb * 4;
    }

    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, cap: usize, n: usize) !?*PfSel {
        if (!on()) return null;
        var n_attn: usize = 0;
        for (c.layer_kinds) |k| n_attn += @intFromBool(k == .indexed_attention);
        if (n_attn == 0 or c.idx_budget / c.idx_group > 1 << 16) return null;
        const need = bytes(c, n_attn, cap, n);
        if (need + reserve > gpu.freeVram()) {
            // the adaptive VRAM planner may give cache VRAM back (as for prefill's expert ring)
            const p = @import("xpf.zig").planner orelse return null;
            if (p(need, need) < need) return null;
        }
        var f: [2]hal.Func = undefined;
        for (&f, [_][*:0]const u8{ "k_pf_score", "k_pf_topk" }) |*p, name| p.* = gpu.func(name) catch return null;
        const x = try gpa.create(PfSel);
        x.* = .{ .gpa = gpa, .gpu = gpu, .lix = &.{}, .keys = &.{}, .have = &.{}, .last = &.{}, .cap = cap, .n_cap = n, .tb = subBatch(c, cap, n), .f = f, .ih = c.idx_heads, .D = c.idx_head_dim, .gsz = c.idx_group, .kb = c.idx_budget / c.idx_group };
        errdefer x.deinit();
        x.lix = try gpa.alloc(i32, c.layer_kinds.len);
        var i: i32 = 0;
        for (c.layer_kinds, x.lix) |k, *l| {
            l.* = if (k == .indexed_attention) i else -1;
            i += @intFromBool(k == .indexed_attention);
        }
        x.keys = try gpa.alloc(Ptr, n_attn);
        @memset(x.keys, 0);
        x.have = try gpa.alloc(usize, n_attn);
        @memset(x.have, 0);
        x.last = try gpa.alloc(f32, n_attn * x.D);
        const G = groupsCap(c, cap);
        for (x.keys) |*p| p.* = try B.allocFor(.prefill, G * x.D * 4);
        x.iq = try B.allocFor(.prefill, n * (x.ih + 1) * x.D * 4);
        x.s = try B.allocFor(.prefill, x.tb * G * 4);
        x.sel = try B.allocFor(.prefill, n * x.kb * 4);
        return x;
    }

    pub fn deinit(x: *PfSel) void {
        B.syncStream(x.gpu.stream) catch {};
        for (x.keys) |p| if (p != 0) B.free(p);
        for ([_]Ptr{ x.iq, x.s, x.sel }) |p| if (p != 0) B.free(p);
        x.gpa.free(x.lix);
        x.gpa.free(x.keys);
        x.gpa.free(x.have);
        x.gpa.free(x.last);
        x.gpa.destroy(x);
    }

    /// slot's copy if it is st's and big enough (its keys checked), else a new one or null.
    pub fn take(slot: *?*PfSel, gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, st: *const anyopaque, cap: usize, n: usize) !?*PfSel {
        if (slot.*) |x| {
            if (x.owner == st and x.cap >= cap and x.n_cap >= n and x.gpu == gpu) return x;
            x.deinit();
            slot.* = null;
        }
        const x = try init(gpa, gpu, c, cap, n) orelse return null;
        x.owner = st;
        slot.* = x;
        return x;
    }

    pub fn has(x: *const PfSel, li: usize) bool {
        return li < x.lix.len and x.lix[li] >= 0;
    }

    /// Layer li's keys on the device up to the host's: those past the last still standing.
    fn keysUp(x: *PfSel, ix: usize, g: *const Rows) !void {
        const D = x.D;
        var h = @min(x.have[ix], g.len);
        if (h > 0 and !std.mem.eql(u8, g.row(h - 1), std.mem.sliceAsBytes(x.last[ix * D ..][0..D]))) h = 0;
        var t = h;
        while (t < g.len) {
            const end = @min(g.len, ((t >> g.shift) + 1) << g.shift);
            try B.upload(x.keys[ix] + t * D * 4, g.row(t).ptr[0 .. (end - t) * D * 4], x.gpu.stream);
            t = end;
        }
        x.have[ix] = g.len;
        if (g.len > 0) @memcpy(std.mem.sliceAsBytes(x.last[ix * D ..][0..D]), g.row(g.len - 1));
    }

    /// Groups of tokens [from, from + cnt) of a prepared chunk (attn.chunkPrep) of n at p0
    /// into the device's sel rows from..; iq the chunk's rows ((ih+1) D floats each).
    pub fn select(x: *PfSel, li: usize, groups: *const Rows, p0: usize, n: usize, iq: []const f32, from: usize, cnt: usize) !void {
        const ix: usize = @intCast(x.lix[li]);
        std.debug.assert(n <= x.n_cap and p0 + n <= x.cap and from + cnt <= n);
        calls += 1;
        const gpu = x.gpu;
        try gpu.segEnd();
        try x.keysUp(ix, groups);
        const id = (x.ih + 1) * x.D;
        try B.upload(x.iq + from * id * 4, std.mem.sliceAsBytes(iq[from * id ..][0 .. cnt * id]), gpu.stream);
        const G = groupsCap0(x);
        var t0: usize = 0;
        while (t0 < cnt) : (t0 += x.tb) {
            const nt = @min(x.tb, cnt - t0);
            const pos0 = p0 + from + t0;
            const gt: u32 = @intCast((pos0 + nt) / x.gsz); // groups the last token sees
            var q = x.iq + (from + t0) * id * 4;
            var stride: u32 = @intCast(id);
            var keys = x.keys[ix];
            var s = x.s;
            var ld: u32 = @intCast(G);
            var first: u32 = @intCast(pos0);
            var nn: u32 = @intCast(nt);
            var gs: u32 = @intCast(x.gsz);
            var kb: u32 = @intCast(x.kb);
            var ih: u32 = @intCast(x.ih);
            var D: u32 = @intCast(x.D);
            var inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(x.D)));
            if (gt > kb) {
                var p1 = [_]?*anyopaque{ &q, &stride, &keys, &s, &ld, &first, &nn, &gs, &kb, &ih, &D, &inv };
                try gpu.launch(x.f[0], .{ (gt + 63) / 64, (nn + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, &p1);
            }
            var se = x.sel + (from + t0) * x.kb * 4;
            var p2 = [_]?*anyopaque{ &s, &ld, &se, &first, &gs, &kb };
            try gpu.launch(x.f[1], .{ nn, 1, 1 }, .{ 1024, 1, 1 }, 0, &p2);
        }
    }

    fn groupsCap0(x: *const PfSel) usize {
        return std.mem.alignForward(usize, x.cap / x.gsz + 1, 64);
    }

    /// The device's sel rows [from, from + cnt) as a pointer (pf_attn reads them there).
    pub fn rows(x: *const PfSel, from: usize) Ptr {
        return x.sel + from * x.kb * 4;
    }

    /// sel rows [from, from + cnt) down into out (waits for the GPU).
    pub fn get(x: *PfSel, out: []u32, from: usize, cnt: usize) !void {
        try x.gpu.get(@ptrCast(out[from * x.kb ..][0 .. cnt * x.kb]), x.rows(from));
    }

    /// attn.chunkBy's picker: the whole chunk here, its groups down.
    pub fn chunkSel(x: *PfSel, li: usize, groups: *const Rows, p0: usize, n: usize, iq: []const f32, sel: []u32) !void {
        try x.select(li, groups, p0, n, iq, 0, n);
        try x.get(sel, 0, n);
    }
};
