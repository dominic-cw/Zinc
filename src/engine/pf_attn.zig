//! Prefill attention on the GPU (matvec.cu k_pf_attend; k_pf_attend_tc on cc 8.0+, F16 on
//! the tensor cores, its K/V kept F16 on the device). Queries are normed and roped here
//! (qprep); the CPU keeps K's norms and rope, the cache rows and the group keys
//! (attn.chunkPrep); the indexer's selection is pf_sel.zig's (its groups read in place);
//! each chunk's new K/V rows go up into a device copy held for the prefill, and the output
//! stays in VRAM for the o projection. ZINC_PF_ATTN=0 keeps attention on the CPU. While
//! more of a prompt follows (State.pf_ahead) the copy is kept for the next call (take).
//! Short of VRAM for every layer's K/V (long contexts), fewer slots hold them: a layer whose
//! slot holds another's sends its rows up again (~2 KB a context token), still far cheaper
//! than the CPU's attention.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const Config = @import("config.zig").Config;
const AttnState = @import("attn.zig").AttnState;
const State = @import("state.zig").State;
const Rows = @import("../kv/pages.zig").Rows;
const diag = @import("diag.zig");
const Ptr = hal.DevPtr;

const reserve: u64 = 300 << 20; // VRAM left free

pub const PfAttn = struct {
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    lix: []i32, // model layer -> attention layer, or -1
    kv: []Ptr, // K then V of each slot, [cap][kv_dim] BF16
    have: []usize, // rows up, each slot
    held: []i32, // the attention layer each slot holds, or -1 (layer ix in slot ix % slots)
    slots: usize,
    cap: usize, // tokens of context
    n_cap: usize, // tokens a chunk
    qd: Ptr = 0, // [n][q_dim] queries, then [n][q_dim] gates
    sd: Ptr = 0, // [n][kb] groups
    f: hal.Func = null,
    ftc: hal.Func = null, // k_pf_attend_tc (cc 8.0+), K/V F16 on the device then
    fh: hal.Func = null, // k_pf_attend_h (Vulkan, f16 cooperative matrices; ZINC_PF_ATTN_H=0 off)
    fh2: hal.Func = null, // k_pf_attend_h2, its second pass
    hscr: Ptr = 0, // its scores, [n][nkv][8][hmax] f32
    hmax: u32 = 0,
    cvt: hal.Func = null, // k_bf16_f16
    fq: hal.Func = null, // k_pf_qprep
    tab: Ptr = 0, // [n][rot] cos | sin, for qprep
    nrm: Ptr = 0, // q's norm weights
    rot: u32,
    eps: f32,
    nh: u32,
    nkv: u32,
    hd: u32,
    gsz: u32,
    kb: u32,
    owner: ?*const anyopaque = null, // the State whose rows these are (take)
    stage: hal.HostRing = .{}, // pinned groups: a part's upload never waits
    last: []u8 = &.{}, // each layer's last K and V row up, to check they still stand
    // gather mode (initGather): one K/V of cap rows for every layer, each call sending the
    // union of its groups and its recent rows (BF16; NVFP4 hosts decoded)
    gather: bool = false,
    gk: []u16 = &.{}, // staged K rows, then V rows
    gmap: []u32 = &.{}, // group -> its gathered index
    gsel: []u32 = &.{}, // the groups renumbered

    /// Chunk-layers attended here (tests check the path ran).
    pub var calls: usize = 0;
    /// Prompts shorter than this attend on the CPU (no device K/V to set up; tests lower it).
    pub var min_tokens: usize = 64;
    /// At most this many K/V slots (tests: layers taking turns).
    pub var max_slots: ?usize = null;
    /// Slots that took another layer's rows (tests check the turns happened).
    pub var refills: usize = 0;

    /// Bytes for `cap` tokens of context in chunks of `n`, every layer's K/V resident.
    pub fn bytes(c: *const Config, n_attn: usize, cap: usize, n: usize) u64 {
        return slotBytes(c, n_attn, n_attn, cap, n);
    }

    /// bytes with `slots` layers' K/V resident (the group keys are pf_sel.zig's).
    pub fn slotBytes(c: *const Config, slots: usize, n_attn: usize, cap: usize, n: usize) u64 {
        _ = n_attn;
        const kvd = c.num_kv_heads * c.head_dim;
        return slots * cap * kvd * 4 + n * (8 * c.num_heads * c.head_dim + 4 * (c.idx_budget / c.idx_group) + 4 * c.rotary_dim) + 4 * c.head_dim;
    }

    /// For contexts up to `cap` tokens in chunks of up to `n`; null when off, the shape is
    /// not the kernel's, or VRAM is short (the CPU attends).
    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, cap: usize, n: usize) !?*PfAttn {
        return initLeaving(gpa, gpu, c, cap, n, 0);
    }

    /// init that leaves `leave` bytes free beside its reserve (the expert ring's least), with
    /// as many K/V slots as fit (one at least).
    pub fn initLeaving(gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, cap: usize, n: usize, leave: u64) !?*PfAttn {
        if (libc.getenv("ZINC_PF_ATTN")) |v| if (std.mem.eql(u8, std.mem.span(v), "0")) return null;
        const rep = c.num_heads / @max(1, c.num_kv_heads);
        if (c.head_dim % 32 != 0 or c.head_dim > 256 or rep * 32 > 256 or c.num_heads % c.num_kv_heads != 0) return null;
        var n_attn: usize = 0;
        for (c.layer_kinds) |k| n_attn += @intFromBool(k == .indexed_attention);
        if (n_attn == 0) return null;
        const free = gpu.freeVram();
        var slots = @min(n_attn, max_slots orelse n_attn);
        while (slots > 0 and slotBytes(c, slots, n_attn, cap, n) + reserve + leave > free) slots -= 1;
        if (slots == 0) {
            diag.set("prefill attention wants {d} MB of VRAM, {d} MB free", .{ slotBytes(c, 1, n_attn, cap, n) >> 20, free >> 20 });
            return null;
        }
        const x = try gpa.create(PfAttn);
        x.* = .{ .gpa = gpa, .gpu = gpu, .lix = &.{}, .kv = &.{}, .have = &.{}, .held = &.{}, .slots = slots, .cap = cap, .n_cap = n, .nh = @intCast(c.num_heads), .nkv = @intCast(c.num_kv_heads), .hd = @intCast(c.head_dim), .gsz = @intCast(c.idx_group), .rot = @intCast(c.rotary_dim), .eps = c.rms_norm_eps, .kb = @intCast(c.idx_budget / c.idx_group) };
        errdefer x.deinit();
        x.lix = try gpa.alloc(i32, c.layer_kinds.len);
        var i: i32 = 0;
        for (c.layer_kinds, x.lix) |k, *l| {
            l.* = if (k == .indexed_attention) i else -1;
            i += @intFromBool(k == .indexed_attention);
        }
        x.kv = try gpa.alloc(Ptr, 2 * slots);
        @memset(x.kv, 0);
        x.have = try gpa.alloc(usize, slots);
        @memset(x.have, 0);
        x.held = try gpa.alloc(i32, slots);
        @memset(x.held, -1);
        x.last = try gpa.alloc(u8, n_attn * 4 * c.num_kv_heads * c.head_dim);
        const rb = cap * c.num_kv_heads * c.head_dim * 2;
        for (x.kv) |*p| p.* = try B.allocFor(.prefill, rb);
        x.qd = try B.allocFor(.prefill, n * 8 * c.num_heads * c.head_dim);
        x.sd = try B.allocFor(.prefill, n * 4 * x.kb);
        x.f = try gpu.func("k_pf_attend");
        if (rep == 8 and c.head_dim == 256 and tcOn()) if (try gpu.func80("k_pf_attend_tc")) |f| {
            x.ftc = f;
            x.cvt = (try gpu.func80("k_bf16_f16")).?;
        };
        if (hal.vulkan() and gpu.coop and rep == 8 and c.head_dim == 256 and attnHOn()) {
            x.hmax = @intCast(std.mem.alignForward(usize, x.kb * c.idx_group + c.idx_group, 32) + 32);
            x.hscr = try B.alloc(n * c.num_kv_heads * 8 * (x.hmax + 2) * 4); // scores, then (max, sum)
            x.fh = try gpu.func("k_pf_attend_h");
            x.fh2 = try gpu.func("k_pf_attend_h2");
        }
        x.fq = try gpu.func("k_pf_qprep");
        x.tab = try B.allocFor(.prefill, n * 4 * c.rotary_dim);
        x.nrm = try B.allocFor(.prefill, 4 * c.head_dim);
        x.stage = B.allocHostRing(n * 4 * x.kb) catch .{};
        return x;
    }

    /// Tests: no whole-context K/V, so the gather mode runs.
    pub var force_gather = false;
    /// Chunk-layers attended from gathered K/V, and those whose groups did not fit.
    pub var gathered: usize = 0;
    pub var gather_miss: usize = 0;

    /// Gather mode for contexts whose K/V does not fit (or NVFP4 hosts): up to `rows`
    /// gathered rows a call (VRAM permitting), chunks of up to n.
    pub fn initGather(gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, rows: usize, n: usize) !?*PfAttn {
        if (std.c.getenv("ZINC_PF_GATHER")) |v| if (std.mem.eql(u8, std.mem.span(v), "0")) return null;
        const kvd = c.num_kv_heads * c.head_dim;
        const fixed = bytes(c, 0, 0, n);
        const kvd0 = c.num_kv_heads * c.head_dim;
        // not reserved: the adaptive planner frees cache VRAM for it first
        if (gather_vram == null) if (@import("xpf.zig").planner) |p| {
            const want = @min(rows, max_gather) * 4 * kvd0 + fixed + reserve;
            if (gpu.freeVram() < want) _ = p(want, want);
        };
        const free = gpu.freeVram() -| reserve -| fixed;
        const kb = c.idx_budget / c.idx_group;
        const room = if (gather_vram) |g| @min(free, g) else free;
        const w = @min(rows, room / (4 * kvd), max_gather);
        if (w < @min(rows, kb * c.idx_group + n + c.idx_group)) return null; // (a call needs at most rows)
        // one "layer" holds the gathered K/V; every attention layer maps to it
        var one = c.*;
        var kinds: [1]@import("config.zig").LayerKind = .{.indexed_attention};
        one.layer_kinds = &kinds;
        const x = try init(gpa, gpu, &one, w, n) orelse return null;
        errdefer x.deinit();
        x.gpa.free(x.lix);
        x.lix = &.{};
        x.lix = try gpa.alloc(i32, c.layer_kinds.len);
        for (c.layer_kinds, x.lix) |k, *l| l.* = if (k == .indexed_attention) 0 else -1;
        x.gather = true;
        return x;
    }

    /// The most rows a gathered K/V holds.
    pub var max_gather: usize = 1 << 18;
    /// The plan's VRAM for it (placement.gather_bytes; null: no plan, what is free).
    pub var gather_vram: ?u64 = null;

    /// VRAM (and pageable RAM staging) of the largest gathered K/V.
    pub fn gatherBytes(c: *const Config) u64 {
        return max_gather * 4 * c.num_kv_heads * c.head_dim;
    }

    /// Layer li's attention for n tokens from p0 from the union of their groups (sel, host)
    /// and the chunk's recent rows, gathered from as; q holds the queries then the gates.
    /// false: the union does not fit (the caller attends).
    pub fn gatherAttend(x: *PfAttn, as: *const AttnState, nv4: bool, p0: usize, n: usize, q: []const f32, sel: []const u32, out: Ptr) !bool {
        const gsz: usize = x.gsz;
        const kb: usize = x.kb;
        const g0 = p0 / gsz; // groups before the chunk's recent rows
        const tail0 = g0 * gsz;
        const none = std.math.maxInt(u32);
        if (x.gmap.len < g0) x.gmap = try x.gpa.realloc(x.gmap, g0);
        const map = x.gmap[0..g0];
        @memset(map, none);
        for (0..n) |t| for (sel[t * kb ..][0..@min((p0 + t + 1) / gsz, kb)]) |g| {
            if (g < g0) map[g] = 0;
        };
        var u: usize = 0;
        for (map) |*m| if (m.* != none) {
            m.* = @intCast(u);
            u += 1;
        };
        const rows = u * gsz + p0 + n - tail0;
        if (rows > x.cap) {
            gather_miss += 1;
            return false;
        }
        gathered += 1;
        const kvd: usize = x.nkv * x.hd;
        if (x.gk.len < 2 * rows * kvd) x.gk = try x.gpa.realloc(x.gk, 2 * rows * kvd);
        const sk = x.gk[0 .. rows * kvd];
        const sv = x.gk[rows * kvd ..][0 .. rows * kvd];
        var r: usize = 0;
        for (map, 0..) |m, g| if (m != none) {
            for (0..gsz) |i| x.stageRow(as, nv4, g * gsz + i, sk[(r + i) * kvd ..][0..kvd], sv[(r + i) * kvd ..][0..kvd]);
            r += gsz;
        };
        for (tail0..p0 + n) |t| {
            x.stageRow(as, nv4, t, sk[r * kvd ..][0..kvd], sv[r * kvd ..][0..kvd]);
            r += 1;
        }
        const gpu = x.gpu;
        try gpu.segEnd();
        try B.upload(x.kv[0], std.mem.sliceAsBytes(sk), gpu.stream);
        try B.upload(x.kv[1], std.mem.sliceAsBytes(sv), gpu.stream);
        if (x.cvt != null) for (x.kv[0..2]) |d| { // F16 for the TC attend, as kvUp
            var pd = d;
            var cnt: u64 = rows * kvd;
            var pa = [_]?*anyopaque{ &pd, &cnt };
            try gpu.launch(x.cvt, .{ @intCast((cnt + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
        };
        if (x.gsel.len < n * kb) x.gsel = try x.gpa.realloc(x.gsel, n * kb);
        for (0..n) |t| for (sel[t * kb ..][0..@min((p0 + t + 1) / gsz, kb)], x.gsel[t * kb ..][0..@min((p0 + t + 1) / gsz, kb)]) |g, *d| {
            d.* = if (g < g0) map[g] else @intCast(u + g - g0);
        };
        const qd = x.nh * x.hd;
        const toff: u32 = @truncate(u * gsz -% tail0);
        try B.upload(x.qd, std.mem.sliceAsBytes(q[0 .. 2 * n * qd]), gpu.stream); // queries, then gates
        try B.upload(x.sd, std.mem.sliceAsBytes(x.gsel[0 .. n * kb]), gpu.stream);
        calls += 1;
        try x.launch(0, p0, n, x.qd, x.qd + 4 * n * qd, x.sd, out, 0, toff);
        return true; // (pageable uploads return once staged: gk may change now)
    }

    /// Token t's K and V rows in BF16 (decoded from NVFP4 when nv4).
    fn stageRow(x: *const PfAttn, as: *const AttnState, nv4: bool, t: usize, k: []u16, v: []u16) void {
        if (!nv4) {
            @memcpy(std.mem.sliceAsBytes(k), as.k.row(t));
            @memcpy(std.mem.sliceAsBytes(v), as.v.row(t));
            return;
        }
        const hd: usize = x.hd;
        const rb = @import("../kv/nvfp4.zig").rowBytes(hd);
        var f: [256]f32 = undefined;
        for ([_][]const u8{ as.k4.row(t), as.v4.row(t) }, [_][]u16{ k, v }) |src, dst| {
            for (0..x.nkv) |h| {
                @import("../kv/nvfp4.zig").decodeRow(src[h * rb ..][0..rb], f[0..hd]);
                for (dst[h * hd ..][0..hd], f[0..hd]) |*d, y| d.* = @import("../pack/safetensors.zig").f32ToBf16(y);
            }
        }
    }

    pub fn deinit(x: *PfAttn) void {
        B.syncStream(x.gpu.stream) catch {};
        x.gpa.free(x.gk);
        x.gpa.free(x.gmap);
        x.gpa.free(x.gsel);
        for (x.kv) |p| B.free(p);
        B.free(x.qd);
        B.free(x.sd);
        B.free(x.tab);
        B.free(x.nrm);
        if (x.hscr != 0) B.free(x.hscr);
        if (x.stage.host_ptr != null) B.freeHostRing(&x.stage);
        x.gpa.free(x.lix);
        x.gpa.free(x.kv);
        x.gpa.free(x.have);
        x.gpa.free(x.held);
        x.gpa.free(x.last);
        x.gpa.destroy(x);
    }

    /// Calls kept from (tests check the copy was reused).
    pub var kept: usize = 0;

    /// slot's copy if it is st's and holds what it needs, else a new one (or null, as init).
    /// Rows past p0, or whose last row changed (a rewind), go up again.
    pub fn take(slot: *?*PfAttn, gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, st: *const anyopaque, layers: anytype, p0: usize, cap: usize, n: usize, leave: u64) !?*PfAttn {
        // this path gathers BF16 rows (kvUp as.k/as.v, kept by check); coded KV
        // (int8/NVFP4, stacked prefill) must go through the CPU core instead.
        // st is the caller's *State (prefill_dev passes it).
        const sstate: *const State = @ptrCast(@alignCast(st));
        if (sstate.kv_f32 or sstate.kv_codec != .bf16) return null;
        if (slot.*) |x| {
            if (x.owner == st and x.cap >= cap and x.n_cap >= n and x.gpu == gpu) {
                x.check(layers, p0);
                kept += 1;
                return x;
            }
            x.deinit();
            slot.* = null;
        }
        const x = try initLeaving(gpa, gpu, c, cap, n, leave) orelse return null;
        x.owner = st;
        slot.* = x;
        return x;
    }

    fn check(x: *PfAttn, layers: anytype, p0: usize) void {
        for (x.lix, 0..) |ix_, li| if (ix_ >= 0) {
            const ix: usize = @intCast(ix_);
            const s = ix % x.slots;
            if (x.held[s] != ix_) continue;
            const h = x.have[s];
            if (h == 0) continue;
            const as = &layers[li].attn.?;
            const rb = as.k.row_bytes;
            const keep = h <= p0 and h <= as.k.len and
                std.mem.eql(u8, as.k.row(h - 1), x.last[2 * ix * rb ..][0..rb]) and
                std.mem.eql(u8, as.v.row(h - 1), x.last[(2 * ix + 1) * rb ..][0..rb]);
            if (!keep) x.have[s] = 0;
        };
    }

    /// Pinned room for a chunk's groups ([n_cap][kb]), or null.
    pub fn staged(x: *const PfAttn) ?[]u32 {
        const p: [*]u32 = @ptrCast(@alignCast(x.stage.host_ptr orelse return null));
        return p[0 .. x.n_cap * x.kb];
    }

    /// Whether model layer li attends here.
    pub fn has(x: *const PfAttn, li: usize) bool {
        return li < x.lix.len and x.lix[li] >= 0;
    }

    /// out (device, [n][q_dim]) = layer li's attention for the n tokens from p0, from
    /// chunkSelect's q (queries, then gates) and sel; as holds their cache rows already.
    pub fn run(x: *PfAttn, li: usize, as: *const AttnState, p0: usize, n: usize, q: []const f32, sel: []const u32, out: Ptr) !void {
        const qd = x.nh * x.hd;
        try x.kvUp(li, as, p0, n);
        return x.attend(li, p0, n, q[0 .. n * qd], q[n * qd ..][0 .. n * qd], sel, out, 0);
    }

    /// Layer li's K/V rows up to p0 + n on the device: those from p0 (or the first missing).
    pub fn kvUp(x: *PfAttn, li: usize, as: *const AttnState, p0: usize, n: usize) !void {
        const ix: usize = @intCast(x.lix[li]);
        const s = ix % x.slots;
        std.debug.assert(p0 + n <= x.cap);
        try x.gpu.segEnd();
        if (x.held[s] != x.lix[li]) { // another layer's rows: all of this one's go up
            refills += @intFromBool(x.held[s] >= 0);
            x.held[s] = x.lix[li];
            x.have[s] = 0;
        }
        const from = @min(x.have[s], p0);
        try up(x.gpu, x.kv[2 * s], &as.k, from, p0 + n);
        try up(x.gpu, x.kv[2 * s + 1], &as.v, from, p0 + n);
        x.have[s] = p0 + n;
        if (x.cvt != null) for ([_]Ptr{ x.kv[2 * s], x.kv[2 * s + 1] }) |d| { // F16 for the TC attend
            var p = d + from * as.k.row_bytes;
            var cnt: u64 = (p0 + n - from) * as.k.row_bytes / 2;
            var pa = [_]?*anyopaque{ &p, &cnt };
            try x.gpu.launch(x.cvt, .{ @intCast((cnt + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
        };
        const rb = as.k.row_bytes;
        @memcpy(x.last[2 * ix * rb ..][0..rb], as.k.row(p0 + n - 1));
        @memcpy(x.last[(2 * ix + 1) * rb ..][0..rb], as.v.row(p0 + n - 1));
    }

    /// The chunk's n queries and gates made on the GPU from the projection qg (device,
    /// [n][2 q_dim]): q's norm weights, tab [n][rot] cos | sin (attn.chunkPrep's). attend
    /// then takes empty q and gate.
    pub fn qprep(x: *PfAttn, qg: Ptr, norm: []const f32, tab: []const f32, n: usize) !void {
        const gpu = x.gpu;
        try gpu.segEnd();
        try B.upload(x.tab, std.mem.sliceAsBytes(tab[0 .. n * x.rot]), gpu.stream);
        try B.upload(x.nrm, std.mem.sliceAsBytes(norm[0..x.hd]), gpu.stream);
        var src = qg;
        var tb = x.tab;
        var nw = x.nrm;
        var q = x.qd;
        var g = x.qd + 4 * x.n_cap * x.nh * x.hd;
        var nh = x.nh;
        var hd = x.hd;
        var rot = x.rot;
        var eps = x.eps;
        var p = [_]?*anyopaque{ &src, &tb, &nw, &q, &g, &nh, &hd, &rot, &eps };
        try gpu.launch(x.fq, .{ @intCast(n), x.nh, 1 }, .{ @min(256, x.hd), 1, 1 }, 0, &p);
    }

    /// Attention for the n tokens from p0, `at` tokens into the chunk (K/V up, kvUp): its own
    /// regions of the device buffers and out, so a part goes up while the one before attends.
    pub fn attend(x: *PfAttn, li: usize, p0: usize, n: usize, q: []const f32, gate: []const f32, sel: []const u32, out: Ptr, at: usize) !void {
        const ix: usize = @intCast(x.lix[li]);
        const s = ix % x.slots;
        calls += 1;
        std.debug.assert(at + n <= x.n_cap and p0 + n <= x.have[s] and x.held[s] == x.lix[li]);
        const gpu = x.gpu;
        const qd = x.nh * x.hd;
        const pq = x.qd + 4 * at * qd;
        const pg = x.qd + 4 * (x.n_cap + at) * qd;
        const ps = x.sd + 4 * at * x.kb;
        if (q.len > 0) { // (empty: qprep made them)
            try B.upload(pq, std.mem.sliceAsBytes(q[0 .. n * qd]), gpu.stream);
            try B.upload(pg, std.mem.sliceAsBytes(gate[0 .. n * qd]), gpu.stream);
        }
        if (sel.len > 0) try B.upload(ps, std.mem.sliceAsBytes(sel[0 .. n * x.kb]), gpu.stream); // (else select's)
        return x.launch(s, p0, n, pq, pg, ps, out, at, 0);
    }

    /// attend with qprep's queries and the groups already on the device at sd (pf_sel.zig).
    pub fn attendDev(x: *PfAttn, li: usize, p0: usize, n: usize, sd: Ptr, out: Ptr, at: usize) !void {
        const s = @as(usize, @intCast(x.lix[li])) % x.slots;
        calls += 1;
        std.debug.assert(at + n <= x.n_cap and p0 + n <= x.have[s] and x.held[s] == x.lix[li]);
        const qd = x.nh * x.hd;
        try x.gpu.segEnd();
        return x.launch(s, p0, n, x.qd + 4 * at * qd, x.qd + 4 * (x.n_cap + at) * qd, sd, out, at, 0);
    }

    fn launch(x: *PfAttn, s: usize, p0: usize, n: usize, q_: Ptr, g_: Ptr, s_: Ptr, out: Ptr, at: usize, toff_: u32) !void {
        const qd = x.nh * x.hd;
        var pq = q_;
        var pg = g_;
        var ps = s_;
        var pk = x.kv[2 * s];
        var pv = x.kv[2 * s + 1];
        var po = out + 4 * at * qd;
        var first: u32 = @intCast(p0);
        var nh = x.nh;
        var nkv = x.nkv;
        var hd = x.hd;
        var gsz = x.gsz;
        var kb = x.kb;
        var scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(x.hd)));
        var toff = toff_;
        var p = [_]?*anyopaque{ &pq, &pg, &pk, &pv, &ps, &po, &first, &nh, &nkv, &hd, &gsz, &kb, &scale, &toff };
        if (x.ftc) |f| return x.gpu.launch(f, .{ @intCast(n), x.nkv, 1 }, .{ 128, 1, 1 }, 0, &p);
        if (x.fh) |f| {
            var sc = x.hscr;
            var hm = x.hmax;
            var ph = [_]?*anyopaque{ &pq, &pg, &pk, &pv, &ps, &po, &sc, &first, &nh, &nkv, &hd, &gsz, &kb, &scale, &toff, &hm };
            try x.gpu.launch(f, .{ @intCast(n), x.nkv, 1 }, .{ 256, 1, 1 }, 0, &ph);
            return x.gpu.launch(x.fh2, .{ @intCast(n), x.nkv, 1 }, .{ 256, 1, 1 }, 0, &ph);
        }
        try x.gpu.launch(x.f, .{ @intCast(n), x.nkv, 1 }, .{ 32 * (x.nh / x.nkv), 1, 1 }, 0, &p);
    }

    fn attnHOn() bool {
        return if (libc.getenv("ZINC_PF_ATTN_H")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    }

    /// Whether attend may take the tensor cores (ZINC_PF_TC=0 or ZINC_NO_TC=1: F32 dots).
    fn tcOn() bool {
        if (@import("gpu.zig").tc_off) return false;
        return if (libc.getenv("ZINC_PF_TC")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    }
};

/// Rows [from, to) of r to the device table d, a page's run at a time.
fn up(gpu: *Gpu, d: Ptr, r: *const Rows, from: usize, to: usize) !void {
    var t = from;
    while (t < to) {
        const end = @min(to, ((t >> r.shift) + 1) << r.shift);
        const first = r.row(t);
        try B.upload(d + t * r.row_bytes, first.ptr[0 .. (end - t) * r.row_bytes], gpu.stream);
        t = end;
    }
}
