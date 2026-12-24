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
const Pool = @import("pool.zig").Pool;
const diag = @import("diag.zig");
const mem = @import("../mem/mem.zig");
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
    ftc2: hal.Func = null, // k_pf_attend_tc2: 2-token packed MMA for dense prefix
    ftc4: hal.Func = null, // k_pf_attend_tc4: 4-token packed MMA for dense prefix
    ftc2s: hal.Func = null, // k_pf_attend_tc2_sparse: 2-token packed union MMA for sparse chunks
    ftc4s: hal.Func = null, // k_pf_attend_tc4_sparse: 4-token packed union MMA for sparse chunks
    cvt: hal.Func = null, // k_bf16_f16
    fnv4: hal.Func = null, // k_nv4_to_16: decode NVFP4 rows directly to FP16/BF16 on GPU
    fq: hal.Func = null, // k_pf_qprep
    fkv: hal.Func = null, // k_pf_kvprep
    nv4: bool = false, // device K/V sourced from NVFP4 host rows (as.k4/as.v4)
    nv4_buf: Ptr = 0, // device staging for raw NVFP4 upload chunks
    nv4_cap: usize = 0,
    kv_stage: Ptr = 0, // compact K+V staging for GPU kvprep -> host AttnState download
    kv_stage_cap: usize = 0,
    kv_ring: hal.HostRing = .{}, // kv_stage copied down whole, for its pages (Vulkan)
    tab: Ptr = 0, // [n][rot] cos | sin, for qprep/kvprep/idxprep
    nrm: Ptr = 0, // norm weights: [q hd | k hd | idx_q D | idx_k D]
    idx_d: u32 = 0,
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
    gnv4: []u8 = &.{}, // staged raw NVFP4 K rows, then V rows
    gmap: []u32 = &.{}, // group -> its gathered index
    gsrc: []u32 = &.{}, // gathered row -> source token index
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
        return slots * cap * kvd * 4 + n * (8 * c.num_heads * c.head_dim + 4 * (c.idx_budget / c.idx_group) + 4 * c.rotary_dim) + 4 * (2 * c.head_dim + 2 * c.idx_head_dim);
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
        const free = @import("placement.zig").avail(gpu);
        var slots = @min(n_attn, max_slots orelse n_attn);
        while (slots > 0 and slotBytes(c, slots, n_attn, cap, n) + reserve + leave > free) slots -= 1;
        if (slots == 0) {
            diag.set("prefill attention wants {d} MB of VRAM, {d} MB free", .{ slotBytes(c, 1, n_attn, cap, n) >> 20, free >> 20 });
            return null;
        }
        const x = try gpa.create(PfAttn);
        x.* = .{ .gpa = gpa, .gpu = gpu, .lix = &.{}, .kv = &.{}, .have = &.{}, .held = &.{}, .slots = slots, .cap = cap, .n_cap = n, .idx_d = @intCast(c.idx_head_dim), .nh = @intCast(c.num_heads), .nkv = @intCast(c.num_kv_heads), .hd = @intCast(c.head_dim), .gsz = @intCast(c.idx_group), .rot = @intCast(c.rotary_dim), .eps = c.rms_norm_eps, .kb = @intCast(c.idx_budget / c.idx_group) };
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
        if (rep == 8 and c.head_dim == 256 and tcOn()) {
            if (try gpu.func80("k_pf_attend_tc")) |f| {
                x.ftc = f;
                x.ftc2 = (try gpu.func80("k_pf_attend_tc2")) orelse null;
                x.ftc4 = (try gpu.func80("k_pf_attend_tc4")) orelse null;
                x.ftc2s = (try gpu.func80("k_pf_attend_tc2_sparse")) orelse null;
                x.ftc4s = (try gpu.func80("k_pf_attend_tc4_sparse")) orelse null;
                x.cvt = (try gpu.func80("k_bf16_f16")).?;
            } else if (hal.vulkan()) {
                if (gpu.func("k_pf_attend_tc") catch null) |f| {
                    x.ftc = f;
                    x.ftc2 = gpu.func("k_pf_attend_tc2") catch null;
                    x.ftc4 = gpu.func("k_pf_attend_tc4") catch null;
                    x.ftc2s = gpu.func("k_pf_attend_tc2_sparse") catch null;
                    x.ftc4s = gpu.func("k_pf_attend_tc4_sparse") catch null;
                    x.cvt = try gpu.func("k_bf16_f16");
                }
            }
        }
        x.fq = try gpu.func("k_pf_qprep");
        x.fkv = gpu.func("k_pf_kvprep") catch null;
        x.fnv4 = gpu.func("k_nv4_to_16") catch null;
        x.tab = try B.allocFor(.prefill, n * 4 * c.rotary_dim);
        x.nrm = try B.allocFor(.prefill, 4 * (2 * c.head_dim + 2 * c.idx_head_dim));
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
            if (@import("placement.zig").avail(gpu) < want) _ = p(want, want);
        };
        const free = @import("placement.zig").avail(gpu) -| reserve -| fixed;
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
        return x.gatherAttendPool(null, as, nv4, p0, n, q, sel, out);
    }

    pub fn gatherAttendPool(x: *PfAttn, pool: ?*@import("pool.zig").Pool, as: *const AttnState, nv4: bool, p0: usize, n: usize, q: []const f32, sel: []const u32, out: Ptr) !bool {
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
        const gpu = x.gpu;
        if (nv4 and x.fnv4 != null) {
            const rb = as.k4.row_bytes;
            if (x.gnv4.len < 2 * rows * rb) {
                const was = x.gnv4.len;
                x.gnv4 = try x.gpa.realloc(x.gnv4, 2 * rows * rb);
                mem.ram.getPtr(.gather).resize(was, x.gnv4.len);
            }
            const sk4 = x.gnv4[0 .. rows * rb];
            const sv4 = x.gnv4[rows * rb ..][0 .. rows * rb];
            var r: usize = 0;
            for (map, 0..) |m, g| if (m != none) {
                for (0..gsz) |i| {
                    @memcpy(sk4[(r + i) * rb ..][0..rb], as.k4.row(g * gsz + i));
                    @memcpy(sv4[(r + i) * rb ..][0..rb], as.v4.row(g * gsz + i));
                }
                r += gsz;
            };
            for (tail0..p0 + n) |t| {
                @memcpy(sk4[r * rb ..][0..rb], as.k4.row(t));
                @memcpy(sv4[r * rb ..][0..rb], as.v4.row(t));
                r += 1;
            }
            try gpu.segEnd();
            try x.uploadNv4Host(x.kv[0], sk4, rows, rb);
            try x.uploadNv4Host(x.kv[1], sv4, rows, rb);
        } else {
            if (x.gk.len < 2 * rows * kvd) {
                const was = x.gk.len * 2; // the ledger's `gather` (mem.zig)
                x.gk = try x.gpa.realloc(x.gk, 2 * rows * kvd);
                mem.ram.getPtr(.gather).resize(was, x.gk.len * 2);
            }
            const sk = x.gk[0 .. rows * kvd];
            const sv = x.gk[rows * kvd ..][0 .. rows * kvd];
            if (pool != null and rows >= 64) {
                if (x.gsrc.len < rows) x.gsrc = try x.gpa.realloc(x.gsrc, rows);
                const src = x.gsrc[0..rows];
                var r: usize = 0;
                for (map, 0..) |m, g| if (m != none) {
                    for (0..gsz) |i| src[r + i] = @intCast(g * gsz + i);
                    r += gsz;
                };
                for (tail0..p0 + n) |t| {
                    src[r] = @intCast(t);
                    r += 1;
                }
                const tasks = @min(rows, 4 * (pool.?.threads.len + 1));
                const Job = struct {
                    x: *const PfAttn,
                    as: *const AttnState,
                    nv4: bool,
                    src: []const u32,
                    sk: []u16,
                    sv: []u16,
                    rows: usize,
                    tasks: usize,
                    kvd: usize,
                    fn work(ptr: *anyopaque, ti: usize) void {
                        const j: *@This() = @ptrCast(@alignCast(ptr));
                        const r0 = ti * j.rows / j.tasks;
                        const r1 = (ti + 1) * j.rows / j.tasks;
                        for (r0..r1) |ri| j.x.stageRow(j.as, j.nv4, j.src[ri], j.sk[ri * j.kvd ..][0..j.kvd], j.sv[ri * j.kvd ..][0..j.kvd]);
                    }
                };
                var job: Job = .{ .x = x, .as = as, .nv4 = nv4, .src = src, .sk = sk, .sv = sv, .rows = rows, .tasks = tasks, .kvd = kvd };
                pool.?.run(tasks, &job, Job.work);
            } else {
                var r: usize = 0;
                for (map, 0..) |m, g| if (m != none) {
                    for (0..gsz) |i| x.stageRow(as, nv4, g * gsz + i, sk[(r + i) * kvd ..][0..kvd], sv[(r + i) * kvd ..][0..kvd]);
                    r += gsz;
                };
                for (tail0..p0 + n) |t| {
                    x.stageRow(as, nv4, t, sk[r * kvd ..][0..kvd], sv[r * kvd ..][0..kvd]);
                    r += 1;
                }
            }
            try gpu.segEnd();
            try B.upload(x.kv[0], std.mem.sliceAsBytes(sk), gpu.stream);
            try B.upload(x.kv[1], std.mem.sliceAsBytes(sv), gpu.stream);
            if (x.cvt != null) for (x.kv[0..2]) |d| { // F16 for the TC attend, as kvUp
                var pd = d;
                var cnt: u64 = rows * kvd;
                var pa = [_]?*anyopaque{ &pd, &cnt };
                try gpu.launch(x.cvt, .{ @intCast((cnt + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
            };
        }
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
        mem.ram.getPtr(.gather).resize(x.gk.len * 2, 0);
        mem.ram.getPtr(.gather).resize(x.gnv4.len, 0);
        x.gpa.free(x.gk);
        x.gpa.free(x.gnv4);
        x.gpa.free(x.gmap);
        x.gpa.free(x.gsrc);
        x.gpa.free(x.gsel);
        for (x.kv) |p| B.free(p);
        B.free(x.nv4_buf);
        if (x.kv_ring.host_ptr != null) B.freeHostRing(&x.kv_ring);
        B.free(x.kv_stage);
        B.free(x.qd);
        B.free(x.sd);
        B.free(x.tab);
        B.free(x.nrm);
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
        const sstate: *const State = @ptrCast(@alignCast(st));
        const nv4 = sstate.kv_codec == .nvfp4;
        if (sstate.kv_f32 or (sstate.kv_codec != .bf16 and !nv4)) return null;
        if (nv4 and (gpu.func("k_nv4_to_16") catch null) == null) return null;
        if (slot.*) |x| {
            if (x.serves(st, nv4, gpu, cap, n)) {
                x.check(layers, p0);
                kept += 1;
                return x;
            }
            x.deinit();
            slot.* = null;
        }
        const x = try initLeaving(gpa, gpu, c, cap, n, leave) orelse return null;
        x.nv4 = nv4;
        x.owner = st;
        slot.* = x;
        return x;
    }

    fn serves(x: *const PfAttn, st: *const anyopaque, nv4: bool, gpu: *const Gpu, cap: usize, n: usize) bool {
        return x.owner == st and x.nv4 == nv4 and x.cap >= cap and x.n_cap >= n and x.gpu == gpu;
    }

    /// VRAM take() has yet to get (every layer's K/V asked for): null when slot's copy
    /// serves (nothing made), else a new one less the old it frees first (0 when the old
    /// was larger: a new one is still made, its slots sized by the reserve).
    pub fn takeBytes(slot: ?*const PfAttn, st: *const anyopaque, gpu: *const Gpu, c: *const Config, n_attn: usize, cap: usize, n: usize) ?u64 {
        const sstate: *const State = @ptrCast(@alignCast(st));
        const nv4 = sstate.kv_codec == .nvfp4;
        const new = slotBytes(c, n_attn, n_attn, cap, n);
        const x = slot orelse return new;
        return if (x.serves(st, nv4, gpu, cap, n)) null else new -| slotBytes(c, x.slots, n_attn, x.cap, x.n_cap);
    }

    fn check(x: *PfAttn, layers: anytype, p0: usize) void {
        for (x.lix, 0..) |ix_, li| if (ix_ >= 0) {
            const ix: usize = @intCast(ix_);
            const s = ix % x.slots;
            if (x.held[s] != ix_) continue;
            const h = x.have[s];
            if (h == 0) continue;
            const as = &layers[li].attn.?;
            const rk = if (x.nv4) &as.k4 else &as.k;
            const rv = if (x.nv4) &as.v4 else &as.v;
            const rb = rk.row_bytes;
            const keep = h <= p0 and h <= rk.len and
                std.mem.eql(u8, rk.row(h - 1), x.last[2 * ix * rb ..][0..rb]) and
                std.mem.eql(u8, rv.row(h - 1), x.last[(2 * ix + 1) * rb ..][0..rb]);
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
        if (x.nv4) {
            try x.uploadNv4Rows(x.kv[2 * s], &as.k4, from, p0 + n);
            try x.uploadNv4Rows(x.kv[2 * s + 1], &as.v4, from, p0 + n);
            x.have[s] = p0 + n;
            const rb = as.k4.row_bytes;
            @memcpy(x.last[2 * ix * rb ..][0..rb], as.k4.row(p0 + n - 1));
            @memcpy(x.last[(2 * ix + 1) * rb ..][0..rb], as.v4.row(p0 + n - 1));
            return;
        }
        try up(x.gpu, x.kv[2 * s], &as.k, from, p0 + n);
        try up(x.gpu, x.kv[2 * s + 1], &as.v, from, p0 + n);
        x.have[s] = p0 + n;
        if (x.cvt != null) for ([_]Ptr{ x.kv[2 * s], x.kv[2 * s + 1] }) |d| { // F16 for the TC attend
            var p = d + from * as.k.row_bytes;
            var cnt: u64 = (p0 + n - from) * as.k.row_bytes / 2;
            var pa = [_]?*anyopaque{ &p, &cnt };
            const gx: u32 = if (hal.vulkan()) @intCast(@min((cnt + 2047) / 2048, 65535)) else @intCast((cnt + 255) / 256);
            try x.gpu.launch(x.cvt, .{ @max(1, gx), 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
        };
        const rb = as.k.row_bytes;
        @memcpy(x.last[2 * ix * rb ..][0..rb], as.k.row(p0 + n - 1));
        @memcpy(x.last[(2 * ix + 1) * rb ..][0..rb], as.v.row(p0 + n - 1));
    }

    fn ensureNv4Buf(x: *PfAttn, rows: usize, rb: usize) !void {
        // cap chunk rows so decodeNv4Chunk's 1D grid stays within Vulkan's 65535 workgroup minimum
        const max_grid_rows = @max(1, (65535 * 256) / @max(1, @as(usize, x.nkv) * (x.hd / 2)));
        const cap = @min(rows, 4096, max_grid_rows);
        if (x.nv4_cap >= cap and x.nv4_buf != 0) return;
        B.free(x.nv4_buf);
        x.nv4_buf = 0;
        x.nv4_cap = 0;
        x.nv4_buf = try B.allocFor(.prefill, cap * rb);
        x.nv4_cap = cap;
    }

    fn decodeNv4Chunk(x: *PfAttn, dst: Ptr, n_tok: usize) !void {
        var ps = x.nv4_buf;
        var pd = dst;
        var nrows: u64 = @as(u64, n_tok) * x.nkv;
        var hd = x.hd;
        var to_f16: u32 = @intFromBool(x.cvt != null);
        var pa = [_]?*anyopaque{ &ps, &pd, &nrows, &hd, &to_f16 };
        const threads: u64 = nrows * (x.hd / 2);
        try x.gpu.launch(x.fnv4, .{ @intCast((threads + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
    }

    fn uploadNv4Rows(x: *PfAttn, dst_base: Ptr, r: *const Rows, from: usize, to: usize) !void {
        if (from >= to) return;
        try x.ensureNv4Buf(to - from, r.row_bytes);
        const row16 = @as(usize, x.nkv) * x.hd * 2;
        var t0 = from;
        while (t0 < to) {
            const end = @min(to, t0 + x.nv4_cap);
            try upBase(x.gpu, x.nv4_buf, r, t0, end);
            try x.decodeNv4Chunk(dst_base + t0 * row16, end - t0);
            t0 = end;
        }
    }

    fn uploadNv4Host(x: *PfAttn, dst_base: Ptr, src: []const u8, rows: usize, rb: usize) !void {
        if (rows == 0) return;
        try x.ensureNv4Buf(rows, rb);
        const row16 = @as(usize, x.nkv) * x.hd * 2;
        var t0: usize = 0;
        while (t0 < rows) {
            const cnt = @min(rows - t0, x.nv4_cap);
            try B.upload(x.nv4_buf, src[t0 * rb ..][0 .. cnt * rb], x.gpu.stream);
            try x.decodeNv4Chunk(dst_base + t0 * row16, cnt);
            t0 += cnt;
        }
    }

    /// Whether GPU K/V + indexer prep is enabled (ZINC_PF_GPUPREP=0 disables for A/B).
    pub fn gpuPrepOn() bool {
        return if (libc.getenv("ZINC_PF_GPUPREP")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    }

    pub fn canGpuPrep(x: *const PfAttn) bool {
        return gpuPrepOn() and x.fkv != null and !x.gather and !hal.metal and x.hd <= 256 and x.rot <= x.hd and (!x.nv4 or x.hd % 16 == 0);
    }

    pub fn nrmIdxQ(x: *const PfAttn) Ptr {
        return x.nrm + 4 * (2 * @as(usize, x.hd));
    }

    pub fn nrmIdxK(x: *const PfAttn) Ptr {
        return x.nrm + 4 * (2 * @as(usize, x.hd) + @as(usize, x.idx_d));
    }

    /// Upload the chunk's RoPE cos/sin table once per chunk.
    pub fn setTab(x: *PfAttn, tab: []const f32, n: usize) !void {
        try x.gpu.segEnd();
        try B.upload(x.tab, std.mem.sliceAsBytes(tab[0 .. n * x.rot]), x.gpu.stream);
    }

    /// n rows from `src` into r's pages from row `base` on, a page a task.
    const Put = struct {
        r: *Rows,
        base: usize,
        n: usize,
        src: [*]const u8,
        fn all(pool: ?*Pool, r: *Rows, base: usize, n: usize, src: [*]const u8) void {
            var p: Put = .{ .r = r, .base = base, .n = n, .src = src };
            const tasks = ((base + n - 1) >> r.shift) - (base >> r.shift) + 1;
            if (pool) |pl| pl.run(tasks, &p, page) else for (0..tasks) |i| page(&p, i);
        }
        fn page(ctx: *anyopaque, i: usize) void {
            const p: *Put = @ptrCast(@alignCast(ctx));
            const pg = (p.base >> p.r.shift) + i;
            const lo = @max(p.base, pg << p.r.shift);
            const hi = @min(p.base + p.n, (pg + 1) << p.r.shift);
            const rb = p.r.row_bytes;
            @memcpy(p.r.rowMut(lo).ptr[0 .. (hi - lo) * rb], p.src[(lo - p.base) * rb ..][0 .. (hi - lo) * rb]);
        }
    };

    fn ensureRing(x: *PfAttn, need: usize) bool {
        if (x.kv_ring.host_ptr != null and x.kv_ring.bytes >= need) return true;
        if (x.kv_ring.host_ptr != null) B.freeHostRing(&x.kv_ring);
        x.kv_ring = .{};
        x.kv_ring = B.allocHostRing(need) catch return false;
        return true;
    }

    fn ensureKvStage(x: *PfAttn, need: usize) bool {
        if (x.kv_stage_cap >= need and x.kv_stage != 0) return true;
        B.free(x.kv_stage);
        if (x.kv_ring.host_ptr != null) B.freeHostRing(&x.kv_ring);
        x.kv_ring = .{};
        x.kv_stage = 0;
        x.kv_stage_cap = 0;
        x.kv_stage = B.allocFor(.prefill, need) catch return false;
        x.kv_stage_cap = need;
        return true;
    }

    /// GPU K/V prep: norm+rope K, write device K/V directly (F16/BF16, exact NVFP4 round-trip
    /// when nv4), and stage compact K/V bytes for kvFetchHost. Returns false if VRAM short.
    pub fn kvPrep(x: *PfAttn, li: usize, as: *const AttnState, p0: usize, n: usize, pk: Ptr, pv: Ptr, knorm: []const f32) !bool {
        if (!x.canGpuPrep()) return false;
        const rb_tok = if (x.nv4) as.k4.row_bytes else as.k.row_bytes;
        if (!x.ensureKvStage(2 * n * rb_tok)) return false;
        const ix: usize = @intCast(x.lix[li]);
        const s = ix % x.slots;
        std.debug.assert(p0 + n <= x.cap);
        try x.gpu.segEnd();
        if (x.held[s] != x.lix[li]) {
            refills += @intFromBool(x.held[s] >= 0);
            x.held[s] = x.lix[li];
            x.have[s] = 0;
        }
        const from = @min(x.have[s], p0);
        if (from < p0) {
            if (x.nv4) {
                try x.uploadNv4Rows(x.kv[2 * s], &as.k4, from, p0);
                try x.uploadNv4Rows(x.kv[2 * s + 1], &as.v4, from, p0);
            } else {
                try up(x.gpu, x.kv[2 * s], &as.k, from, p0);
                try up(x.gpu, x.kv[2 * s + 1], &as.v, from, p0);
                if (x.cvt != null) for ([_]Ptr{ x.kv[2 * s], x.kv[2 * s + 1] }) |d| {
                    var p = d + from * as.k.row_bytes;
                    var cnt: u64 = (p0 - from) * as.k.row_bytes / 2;
                    var pa = [_]?*anyopaque{ &p, &cnt };
                    try x.gpu.launch(x.cvt, .{ @intCast((cnt + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
                };
            }
        }
        const kn_dev = x.nrm + 4 * @as(usize, x.hd);
        try B.upload(kn_dev, std.mem.sliceAsBytes(knorm[0..x.hd]), x.gpu.stream);
        const row16 = @as(usize, x.nkv) * x.hd * 2;
        var p_kk = pk;
        var p_vv = pv;
        var p_tb = x.tab;
        var p_kn = kn_dev;
        var p_kd = x.kv[2 * s] + p0 * row16;
        var p_vd = x.kv[2 * s + 1] + p0 * row16;
        var p_kh = x.kv_stage;
        var p_vh = x.kv_stage + n * rb_tok;
        var nkv = x.nkv;
        var hd = x.hd;
        var rot = x.rot;
        var eps = x.eps;
        var flags: u32 = @as(u32, @intFromBool(x.cvt != null)) | (@as(u32, @intFromBool(x.nv4)) << 1);
        var pa = [_]?*anyopaque{ &p_kk, &p_vv, &p_tb, &p_kn, &p_kd, &p_vd, &p_kh, &p_vh, &nkv, &hd, &rot, &eps, &flags };
        try x.gpu.launch(x.fkv.?, .{ @intCast(n), x.nkv, 1 }, .{ @min(256, x.hd), 1, 1 }, 0, &pa);
        x.have[s] = p0 + n;
        return true;
    }

    /// Download compact K/V bytes staged by kvPrep into host AttnState rows p0..p0+n.
    /// Atomic from the caller's view: rows are claimed only after room for all of them
    /// exists, so a failed put (OOM) leaves AttnState exactly as it was (PR75 review).
    pub fn kvFetchHost(x: *PfAttn, li: usize, as: *AttnState, alloc: std.mem.Allocator, pool: ?*Pool, p0: usize, n: usize) !void {
        try x.gpu.segEnd();
        try B.syncStream(x.gpu.stream);
        return x.kvLand(li, as, alloc, pool, p0, n, false);
    }

    /// kvPrep's K/V bytes on their way to the host, with room for `more` bytes behind them
    /// (returned): no wait. kvLand(sent) stores them once the stream is past the copy, before
    /// the next kvSend. Null: no ring; kvFetchHost then.
    pub fn kvSend(x: *PfAttn, n: usize, row_bytes: usize, more: usize) !?struct { dev: Ptr, host: [*]const u8 } {
        const kv = 2 * n * row_bytes;
        if (!hal.vulkan() or hal.metal) return null;
        if (x.kv_ring.host_ptr == null or x.kv_ring.bytes < kv + more) try B.syncStream(x.gpu.stream); // (the old ring goes)
        if (!x.ensureRing(kv + more)) return null;
        try x.gpu.segEnd();
        try B.copy(x.kv_ring.dev_ptr, x.kv_stage, kv, x.gpu.stream);
        return .{ .dev = x.kv_ring.dev_ptr + kv, .host = @as([*]const u8, @ptrCast(x.kv_ring.host_ptr.?)) + kv };
    }

    pub fn kvLand(x: *PfAttn, li: usize, as: *AttnState, alloc: std.mem.Allocator, pool: ?*Pool, p0: usize, n: usize, sent: bool) !void {
        const ix: usize = @intCast(x.lix[li]);
        const rk: *Rows = if (x.nv4) &as.k4 else &as.k;
        const rv: *Rows = if (x.nv4) &as.v4 else &as.v;
        const rb = rk.row_bytes;
        const base: usize = if (x.nv4) p0 else rk.len;
        // claim room for every new page first (and for the page-table tails): a failure
        // here has touched nothing; the puts below then cannot fail on a fresh page
        const npages = (base + n + rk.pageRows() - 1) >> rk.shift;
        try rk.reserve(alloc, npages);
        try rv.reserve(alloc, npages);
        errdefer {
            rk.truncate(base);
            rv.truncate(base);
        }
        for (0..n) |t| {
            if (x.nv4) {
                _ = try rk.put(alloc, p0 + t);
                _ = try rv.put(alloc, p0 + t);
            } else {
                _ = try rk.put(alloc, rk.len);
                _ = try rv.put(alloc, rv.len);
            }
        }
        const kv_base: usize = if (x.nv4) p0 else rk.len - n;
        // one copy down, then the pages from it: a page a download was a round trip each, the
        // GPU idle for all of them
        const one = sent or (hal.vulkan() and !hal.metal and x.ensureRing(2 * n * rb));
        if (one) {
            if (!sent) {
                try B.copy(x.kv_ring.dev_ptr, x.kv_stage, 2 * n * rb, x.gpu.stream);
                try B.syncStream(x.gpu.stream);
            }
            const from = @as([*]const u8, @ptrCast(x.kv_ring.host_ptr.?));
            for ([_]*Rows{ rk, rv }, [_][*]const u8{ from, from + n * rb }) |r, src| Put.all(pool, r, kv_base, n, src);
        } else for ([_]*Rows{ rk, rv }, [_]Ptr{ x.kv_stage, x.kv_stage + n * rb }) |r, src_base| {
            var t: usize = 0;
            while (t < n) {
                const row_i = kv_base + t;
                const end = @min(kv_base + n, ((row_i >> r.shift) + 1) << r.shift);
                const cnt = end - row_i;
                try B.download(r.rowMut(row_i).ptr[0 .. cnt * rb], src_base + t * rb, x.gpu.stream);
                t += cnt;
            }
        }
        if (!sent) try B.syncStream(x.gpu.stream);
        @memcpy(x.last[2 * ix * rb ..][0..rb], rk.row(kv_base + n - 1));
        @memcpy(x.last[(2 * ix + 1) * rb ..][0..rb], rv.row(kv_base + n - 1));
    }

    /// The chunk's n queries and gates made on the GPU from the projection qg (device,
    /// [n][2 q_dim]): q's norm weights, tab [n][rot] cos | sin (empty if setTab already ran).
    pub fn qprep(x: *PfAttn, qg: Ptr, norm: []const f32, tab: []const f32, n: usize) !void {
        const gpu = x.gpu;
        try gpu.segEnd();
        if (tab.len > 0) try B.upload(x.tab, std.mem.sliceAsBytes(tab[0 .. n * x.rot]), gpu.stream);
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
        const qblk: u32 = if (!hal.vulkan() and !hal.hip and !hal.metal and x.hd <= 256) 32 else @min(256, x.hd);
        try gpu.launch(x.fq, .{ @intCast(n), x.nh, 1 }, .{ qblk, 1, 1 }, 0, &p);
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

    fn launch(x: *PfAttn, s: usize, p0_in: usize, n_in: usize, q_in: Ptr, g_in: Ptr, s_in: Ptr, out: Ptr, at_in: usize, toff_: u32) !void {
        const qd = x.nh * x.hd;
        var p0 = p0_in;
        var n = n_in;
        var pq = q_in;
        var pg = g_in;
        var ps = s_in;
        var at = at_in;
        var pk = x.kv[2 * s];
        var pv = x.kv[2 * s + 1];
        var nh = x.nh;
        var nkv = x.nkv;
        var hd = x.hd;
        var gsz = x.gsz;
        var kb = x.kb;
        var scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(x.hd)));
        var toff = toff_;
        const tc2s_on = tc2sOn();
        // dense prefix: tokens with p < kb * gsz see every prior token directly (2-token MMA)
        const dense_end = @as(usize, x.kb) * x.gsz;
        if (toff_ == 0 and p0 < dense_end) {
            const dn = @min(n, dense_end - p0);
            if (x.ftc4 != null and dn >= 4) {
                var po_d = out + 4 * at * qd;
                var first_d: u32 = @intCast(p0);
                var nu_d: u32 = @intCast(dn);
                var p4 = [_]?*anyopaque{ &pq, &pg, &pk, &pv, &po_d, &first_d, &nu_d, &nh, &nkv, &hd, &scale, &toff };
                try x.gpu.launch(x.ftc4.?, .{ @intCast((dn + 3) / 4), x.nkv, 1 }, .{ 256, 1, 1 }, 0, &p4);
                if (dn == n) return;
                p0 += dn;
                n -= dn;
                pq += 4 * dn * qd;
                pg += 4 * dn * qd;
                ps += 4 * dn * x.kb;
                at += dn;
            } else if (x.ftc2 != null and dn >= 2) {
                var po_d = out + 4 * at * qd;
                var first_d: u32 = @intCast(p0);
                var nu_d: u32 = @intCast(dn);
                var p2 = [_]?*anyopaque{ &pq, &pg, &pk, &pv, &po_d, &first_d, &nu_d, &nh, &nkv, &hd, &scale, &toff };
                try x.gpu.launch(x.ftc2.?, .{ @intCast((dn + 1) / 2), x.nkv, 1 }, .{ 128, 1, 1 }, 0, &p2);
                if (dn == n) return;
                p0 += dn;
                n -= dn;
                pq += 4 * dn * qd;
                pg += 4 * dn * qd;
                ps += 4 * dn * x.kb;
                at += dn;
            }
        }
        var po = out + 4 * at * qd;
        var first: u32 = @intCast(p0);
        if (x.ftc4s) |f4s| if (tc2s_on and n >= 4 and x.gsz > 0 and 16 % x.gsz == 0 and x.kb <= 512 and (p0 + n) / x.gsz <= 32768) {
            var nu: u32 = @intCast(n);
            var p4s = [_]?*anyopaque{ &pq, &pg, &pk, &pv, &ps, &po, &first, &nu, &nh, &nkv, &hd, &gsz, &kb, &scale, &toff };
            return x.gpu.launch(f4s, .{ @intCast((n + 3) / 4), x.nkv, 1 }, .{ 256, 1, 1 }, 0, &p4s);
        };
        if (x.ftc2s) |f2s| if (tc2s_on and n >= 2 and x.gsz > 0 and 16 % x.gsz == 0 and x.kb <= 512 and (p0 + n) / x.gsz <= 65536) {
            var nu: u32 = @intCast(n);
            var p2s = [_]?*anyopaque{ &pq, &pg, &pk, &pv, &ps, &po, &first, &nu, &nh, &nkv, &hd, &gsz, &kb, &scale, &toff };
            return x.gpu.launch(f2s, .{ @intCast((n + 1) / 2), x.nkv, 1 }, .{ 128, 1, 1 }, 0, &p2s);
        };
        var p = [_]?*anyopaque{ &pq, &pg, &pk, &pv, &ps, &po, &first, &nh, &nkv, &hd, &gsz, &kb, &scale, &toff };
        if (x.ftc) |f| return x.gpu.launch(f, .{ @intCast(n), x.nkv, 1 }, .{ 128, 1, 1 }, 0, &p);
        try x.gpu.launch(x.f, .{ @intCast(n), x.nkv, 1 }, .{ 32 * (x.nh / x.nkv), 1, 1 }, 0, &p);
    }

    var tc2s_cached: ?bool = null;
    fn tc2sOn() bool {
        if (tc2s_cached == null) tc2s_cached = if (libc.getenv("ZINC_PF_TC2S")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        return tc2s_cached.?;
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

/// Rows [from, to) of r to the device staging buffer d starting at offset 0.
fn upBase(gpu: *Gpu, d: Ptr, r: *const Rows, from: usize, to: usize) !void {
    var t = from;
    while (t < to) {
        const end = @min(to, ((t >> r.shift) + 1) << r.shift);
        const first = r.row(t);
        try B.upload(d + (t - from) * r.row_bytes, first.ptr[0 .. (end - t) * r.row_bytes], gpu.stream);
        t = end;
    }
}
