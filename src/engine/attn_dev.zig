//! attn.core for decode on the GPU (default; ZINC_GPU_ATTN=0 turns it off): norms, rope, the KV append, the
//! indexer's top groups and the attention run as five launches a layer, nothing coming back
//! mid-token. The host KV stays authoritative: each step's new rows go down in one copy
//! before the step's last download and land in the host pages after it. The device mirror
//! is rebuilt from the host when it may be stale (push, another state, a rewind, growth).
//! NVFP4 host KV is mirrored as its codes (prep encodes, attend decodes in registers);
//! ZINC_IDX_FP8=1 keeps the mirror's index keys in FP8 (the host's stay f32; opt-in,
//! default off: dominic's Vulkan-by-default change held back pending a KL check,
//! rule +0.005). What does
//! not fit in VRAM: index keys alone for every layer first (the GPU picks the groups, the
//! CPU attends; FP8 keys if f32 do not fit), whole layers in what is left (attn_fit.zig).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const Config = @import("config.zig").Config;
const State = @import("state.zig").State;
const AttnState = @import("attn.zig").AttnState;
const Rows = @import("../kv/pages.zig").Rows;
const nvfp4 = @import("../kv/nvfp4.zig");
const int8kv = @import("../kv/int8kv.zig");
const fit = @import("attn_fit.zig");
const Ptr = hal.DevPtr;

pub const Dims = struct {
    nh: usize,
    nkv: usize,
    hd: usize,
    rot: usize,
    ih: usize,
    D: usize,
    gsz: usize,
    kb: usize, // budget in groups
    eps: f32,

    pub fn of(c: *const Config) Dims {
        return .{ .nh = c.num_heads, .nkv = c.num_kv_heads, .hd = c.head_dim, .rot = c.rotary_dim, .ih = c.idx_heads, .D = c.idx_head_dim, .gsz = c.idx_group, .kb = c.idx_budget / c.idx_group, .eps = c.rms_norm_eps };
    }

    /// Shapes the kernels handle.
    pub fn ok(m: Dims) bool {
        return m.hd % 32 == 0 and m.hd <= 256 and m.nkv > 0 and m.nh % m.nkv == 0 and m.D <= 1024 and
            m.ih > 0 and m.ih <= 16 and m.scoreSmem() <= 48 << 10 and m.rot % 2 == 0 and
            m.rot <= @min(m.hd, m.D) and m.kb > 0 and m.gsz > 0;
    }

    /// Shared bytes of k_attn_score: 64 keys, the queries, the heads' dots.
    fn scoreSmem(m: Dims) usize {
        return 4 * (64 * (m.D + 1) + m.ih * (m.D + 64));
    }

    /// The Vulkan k_attn_score reads keys from memory: only the queries and the heads' dots.
    fn scoreSmemVk(m: Dims) usize {
        return 4 * m.ih * (m.D + 64);
    }

    fn kvd(m: Dims) usize {
        return m.nkv * m.hd;
    }

    /// Mirror bytes a token and layer: K and V (BF16) and the group keys.
    pub fn tokBytes(m: Dims) usize {
        return 4 * m.kvd() + 4 * m.D / m.gsz;
    }

    /// Bytes of an NVFP4 head row.
    pub fn rb(m: Dims) usize {
        return nvfp4.rowBytes(m.hd);
    }

    /// Bytes of an int8 head row.
    pub fn rbI8(m: Dims) usize {
        return int8kv.rowBytes(m.hd);
    }

    pub fn shape(m: Dims, nv4: bool, f8: bool) fit.Shape {
        return .{ .nkv = m.nkv, .hd = m.hd, .D = m.D, .gsz = m.gsz, .nv4 = nv4, .i8 = false, .f8 = f8 };
    }

    /// With int8 KV (CUDA's mirror; see AttnDev.i8).
    pub fn shapeI8(m: Dims, f8: bool) fit.Shape {
        return .{ .nkv = m.nkv, .hd = m.hd, .D = m.D, .gsz = m.gsz, .nv4 = false, .i8 = true, .f8 = f8 };
    }

    /// u32 words of a layer's staged row: K and V (BF16), the closed group, the tail.
    fn stageWords(m: Dims) usize {
        return m.kvd() + 2 * m.D;
    }
};

/// ZINC_KV_VRAM_ONLY=1: decode attention runs on the mirror or not at all. A mirror that
/// cannot hold every attention layer whole is not built in part (no keys-only layers, no
/// layers on the CPU core); serve refuses a request whose mirror would not fit
/// (fitsVram) and ends one whose mirror is lost mid-reply (error.AttentionNotInVram)
/// instead of running its attention on the CPU, which at long contexts is many times
/// slower. The host KV stays authoritative either way.
pub var vram_only = false;

/// vram_only from the environment (serve and chat read it once at start).
pub fn vramOnlyFromEnv() void {
    if (libc.getenv("ZINC_KV_VRAM_ONLY")) |v| vram_only = v[0] != 0 and v[0] != '0';
    if (vram_only) std.debug.print("zn: ZINC_KV_VRAM_ONLY: decode attention on the GPU only; a request whose KV mirror does not fit in VRAM is refused\n", .{});
}

test "vramShort: fits, else the shortfall and the tokens that fit" {
    var cfg: Config = undefined; // the real model's attention shapes
    cfg.num_heads = 16;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 256;
    cfg.rotary_dim = 64;
    cfg.idx_heads = 4;
    cfg.idx_head_dim = 128;
    cfg.idx_group = 4;
    cfg.idx_budget = 2048;
    cfg.rms_norm_eps = 1e-6;
    const m = Dims.of(&cfg);
    try std.testing.expect(m.ok());
    const sh = m.shape(false, false);
    const need = sh.bytes(2, std.mem.alignForward(usize, 1000 + min_room, 8 * m.gsz));
    try std.testing.expectEqual(@as(usize, 0), vramShort(&cfg, 2, false, 1000, need + vram_keep, 0));
    try std.testing.expect(last_vram_fit == null);
    // the conversation's own mirror counts as room (it is rebuilt in place)
    try std.testing.expectEqual(@as(usize, 0), vramShort(&cfg, 2, false, 1000, vram_keep, need));
    const short = vramShort(&cfg, 2, false, 1000, need / 2 + vram_keep, 0);
    try std.testing.expect(short > 0 and short <= need - need / 2);
    try std.testing.expect(last_vram_fit.? < 1000);
    // NVFP4 rows are smaller: more tokens fit in the same VRAM
    const bf = last_vram_fit.?;
    _ = vramShort(&cfg, 2, true, 1000 * 1000, need / 2 + vram_keep, 0);
    try std.testing.expect(last_vram_fit.? > bf);
}

test "rowsBudget: the plan's rows, but with ZINC_KV_VRAM_ONLY free VRAM alone bounds a mirror" {
    const was = vram_only;
    defer vram_only = was;
    vram_only = false;
    try std.testing.expectEqual(@as(usize, 40960 * 100), rowsBudget(40960, 100));
    try std.testing.expectEqual(@as(usize, std.math.maxInt(usize)), rowsBudget(std.math.maxInt(usize), 100));
    vram_only = true;
    try std.testing.expectEqual(@as(usize, std.math.maxInt(usize)), rowsBudget(40960, 100));
}

test "require: only with ZINC_KV_VRAM_ONLY, only when the GPU core was asked for" {
    const was = vram_only;
    defer vram_only = was;
    vram_only = false;
    try require(null, true);
    vram_only = true;
    try std.testing.expectError(error.AttentionNotInVram, require(null, true));
    try require(null, false); // ZINC_GPU_ATTN=0: the CPU core is what was asked for
}

/// With vram_only: error.AttentionNotInVram when this step's attention has no mirror
/// (`ga` null) though the GPU core was asked for (`wanted`).
pub fn require(ga: ?*const AttnDev, wanted: bool) error{AttentionNotInVram}!void {
    if (vram_only and wanted and ga == null) return error.AttentionNotInVram;
}

/// Tokens the last fitsVram refusal said fit (for the client's message).
pub var last_vram_fit: ?usize = null;

/// VRAM short of a mirror of every attention layer whole for `tokens` tokens (and the
/// room a build adds), given `free` bytes of VRAM plus `held` (this conversation's mirror
/// now, given back when it is rebuilt); 0: it fits. Sets last_vram_fit when short.
pub fn vramShort(cfg: *const Config, layers: usize, nv4: bool, tokens: usize, free: usize, held: usize) usize {
    const m = Dims.of(cfg);
    if (!m.ok() or layers == 0) return 0;
    const f8 = idxFp8AtInit();
    const sh = m.shape(nv4, f8 and m.D % 4 == 0);
    const room_b = (free -| vram_keep) +| held;
    const need = sh.bytes(layers, std.mem.alignForward(usize, tokens + min_room, 8 * m.gsz));
    if (need <= room_b) {
        last_vram_fit = null;
        return 0;
    }
    last_vram_fit = sh.maxTokens(layers, room_b) -| min_room;
    return need - room_b;
}

/// A layer's mirror (K, V rows; group keys; the open group's sum) and its norms; on when
/// mirrored (else its core runs on the CPU).
/// keys: only its index keys mirrored (kg of them current), its core on the CPU (pick).
pub const Layer = struct { k: Ptr = 0, v: Ptr = 0, g: Ptr = 0, tail: Ptr = 0, norms: Ptr = 0, tail0: Ptr = 0, on: bool = false, keys: bool = false, kg: usize = 0 };

/// Tokens of room past the context when the mirror is (re)built (tests shrink it).
pub var min_room: usize = 1024;
/// The most tokens the mirror may hold (placement's plan, counted in BF16 rows): its
/// bytes are the mirror's budget; past it, layers on the CPU core.
pub var max_cap: usize = std.math.maxInt(usize);
/// The plan's VRAM for the mirror (placement.attn_bytes; with --long-reserve the index keys
/// at --ctx too); the larger of this and max_cap's rows is the budget.
pub var plan_grant: usize = 0;
/// Past this many tokens the mirror takes long_keys of VRAM on demand (the adaptive
/// planner frees cache for it: xpf.planner) and gives it back when context is short again.
pub var long_from: usize = @import("placement.zig").working;
/// What a long context's mirror wants: every layer's f32 index keys at --ctx (keysGrant).
pub var long_keys: usize = 0;
/// VRAM the mirror leaves free (scratch allocated later); the operator's keep instead when
/// set (keepFree: the expert cache leaves that plus its band and the mirror's room).
pub var vram_keep: usize = 256 << 20;

/// Bytes mirrors planned for `cap` tokens may take together, at tok_bytes a token over
/// every layer. The plan sizes them for the working context and spills what is past it to
/// the CPU core; vram_only has no such spill, so there the free VRAM alone bounds a mirror,
/// as vramShort admits requests (else a context past the plan is admitted and then fails).
pub fn rowsBudget(cap: usize, tok_bytes: usize) usize {
    if (vram_only) return std.math.maxInt(usize);
    return std.math.mul(usize, cap, tok_bytes) catch std.math.maxInt(usize);
}

fn keepFree() usize {
    return @intCast(@import("placement.zig").keepSet() orelse vram_keep);
}
/// FP8 index keys in the mirror (opt-in ZINC_IDX_FP8=1 at init; off by default).
pub var idx_fp8 = false;

/// ZINC_IDX_FP8's word at mirror init: =0 forces f32, any other value forces FP8;
/// unset: idx_fp8 (plan's word, off by default: FP8 keys are opt-in, see the header).
pub fn idxFp8AtInit() bool {
    return if (libc.getenv("ZINC_IDX_FP8")) |v| v[0] != '0' else idx_fp8;
}
/// Keys-only layers when whole ones do not fit (ZINC_IDX_KEYS=0 at use: off, those on the CPU).
pub var keys_mode = true;
/// The lazy long grant (needLong): ON when the plan sets it (ZINC_LONG_KEYS=1; a plan with
/// --long-reserve already reserved the keys). Off by default until measured on the real model.
pub var long_on = false;
/// Selections made by pick (tests check the path ran).
pub var picks: usize = 0;
/// The mirror's VRAM budget in place of free - vram_keep (tests).
pub var budget: ?usize = null;
/// Before sizing: make `bytes` free past vram_keep if the expert cache borrowed them
/// (xadapt.mirrorGrant, ZINC_MIRROR_BORROW).
pub var grant: ?*const fn (bytes: u64, keep: u64) void = null;

pub const AttnDev = struct {
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    m: Dims,
    layers: []?Layer, // by model layer; null for the others
    cap: usize = 0, // tokens the mirror holds
    meta: Ptr = 0, // [n_tok, -, -, -, cos, sin, cos2, sin2]
    scores: Ptr = 0,
    sel: Ptr = 0,
    q: Ptr = 0,
    part: Ptr = 0,
    stage: Ptr = 0,
    host_meta: []f32 = &.{},
    host_stage: []u32 = &.{},
    ring: hal.HostRing = .{},
    splits: usize,
    chunk: usize,
    // prep, score, topk, attend, combine; prepq, score8, attend4, key8, attend8
    f: [10]hal.Func,
    combine_q: hal.Func,
    nv4: bool = false, // the mirror's K/V are NVFP4 (the host's codec at build)
    i8: bool = false, // the mirror's K/V are int8 (CUDA only; else the CPU core runs)
    f8: bool = false, // its index keys are FP8
    f8_cfg: bool = false, // asked for (else FP8 only when f32 keys do not fit)
    iqd: Ptr = 0, // a keys-only layer's index queries (pick)
    keys_ok: bool = true, // keys-only layers allowed (batch_dev's mirrors: no)
    long_held: usize = 0, // VRAM taken past long_from (0: none)
    // looked up lazily (null: the kernels above): score2, score2_8, topl, topf
    g2: [4]hal.Func = @splat(null),
    // FlashDecoding-GQA attend (null: per-head f[3/7/9]): bf16, nvfp4, int8
    gqa: [3]hal.Func = @splat(null),
    // Batched speculative-round kernels: prep_n, score_n, topk_n, attend_gqa_n, attend4_gqa_n, attend8_gqa_n, combine_n
    batch_k: [7]hal.Func = @splat(null),
    cs: Ptr = 0, // the two-level top-k's candidates: scores, then indices
    kst: Ptr = 0, // a page of f32 keys on the way to FP8
    stale: bool = true,
    off: bool = false, // building failed (out of VRAM): the CPU core until the next push
    st: ?*const State = null,
    pos: usize = 0, // the position the mirror takes next
    /// VRAM this mirror may take (several conversations' mirrors share the budget).
    limit: usize = std.math.maxInt(usize),
    /// Tokens it may hold in place of max_cap (an MTP head's mirror: its own plan).
    own_cap: ?usize = null,
    // a speculative round's tokens: a meta and a staged row set each (made on use)
    rcap: usize = 0,
    metas: Ptr = 0,
    stages: Ptr = 0,
    r_q: Ptr = 0,
    r_sel: Ptr = 0,
    r_part: Ptr = 0,
    r_scores: Ptr = 0,
    r_scores_cap: usize = 0,
    host_metas: []f32 = &.{},
    host_stages: []u32 = &.{},
    rring: hal.HostRing = .{},

    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, m: Dims, n_layers: usize) !*AttnDev {
        if (!m.ok()) return error.UnsupportedShape;
        const a = try gpa.create(AttnDev);
        errdefer gpa.destroy(a);
        const vis = m.kb * m.gsz + m.gsz; // most tokens a query sees
        const splits = @min(32, (vis + 63) / 64);
        const f8 = idxFp8AtInit() and m.D % 4 == 0;
        a.* = .{ .gpa = gpa, .gpu = gpu, .m = m, .layers = &.{}, .splits = splits, .chunk = (vis + splits - 1) / splits, .f = undefined, .combine_q = undefined, .f8 = f8, .f8_cfg = f8 };
        errdefer a.free();
        a.layers = try gpa.alloc(?Layer, n_layers);
        @memset(a.layers, null);
        // k_attn_attend8 is CUDA-only (no Vulkan twin): null elsewhere; int8 readiness
        // already refuses those backends, so it is never launched there.
        const i8_ok = !hal.vulkan() and !hal.metal;
        for (&a.f, [_][*:0]const u8{ "k_attn_prep", "k_attn_score", "k_attn_topk", "k_attn_attend", "k_attn_combine", "k_attn_prepq", "k_attn_score8", "k_attn_attend4", "k_attn_key8", "k_attn_attend8" }) |*f, n| f.* = gpu.func(n) catch |e| if (!i8_ok and std.mem.eql(u8, std.mem.span(n), "k_attn_attend8")) null else return e;
        a.combine_q = try gpu.func("k_attn_combine_q");
        for (&a.g2, [_][*:0]const u8{ "k_attn_score2", "k_attn_score2_8", "k_attn_topl", "k_attn_topf" }) |*f, n| f.* = gpu.func(n) catch null;
        if (!hal.metal) {
            for (&a.gqa, [_][*:0]const u8{ "k_attn_attend_gqa", "k_attn_attend4_gqa", "k_attn_attend8_gqa" }, 0..) |*f, n, idx| {
                if (idx == 2 and !i8_ok) continue;
                f.* = gpu.func(n) catch null;
            }
            for (&a.batch_k, [_][*:0]const u8{ "k_attn_prep_n", "k_attn_score_n", "k_attn_topk_n", "k_attn_attend_gqa_n", "k_attn_attend4_gqa_n", "k_attn_attend8_gqa_n", "k_attn_combine_n" }, 0..) |*f, n, idx| {
                if (idx == 5 and !i8_ok) continue;
                f.* = gpu.func(n) catch null;
            }
        }
        a.meta = try gpu.allocFor(.mirror, 4 + 2 * m.rot);
        a.sel = try gpu.allocFor(.mirror, m.kb);
        a.q = try gpu.allocFor(.mirror, m.nh * m.hd);
        a.iqd = try gpu.allocFor(.mirror, m.ih * m.D);
        a.part = try gpu.allocFor(.mirror, m.nh * splits * (m.hd + 2));
        a.stage = try gpu.allocFor(.mirror, n_layers * m.stageWords());
        a.host_meta = try gpa.alloc(f32, 4 + 2 * m.rot);
        const sw = n_layers * m.stageWords();
        if (B.allocHostRing(sw * 4)) |r| {
            a.ring = r;
            a.host_stage = @as([*]u32, @ptrCast(@alignCast(r.host_ptr.?)))[0..sw];
        } else |_| a.host_stage = try gpa.alloc(u32, sw);
        return a;
    }

    /// For a model's attention layers, their norms uploaded.
    pub fn forModel(gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, layers: anytype) !*AttnDev {
        const a = try init(gpa, gpu, Dims.of(c), layers.len);
        errdefer a.deinit();
        const m = a.m;
        for (layers, a.layers) |*l, *dl| {
            const at = l.attn orelse continue;
            dl.* = .{};
            dl.*.?.norms = try gpu.allocFor(.mirror, 2 * m.hd + 2 * m.D);
            for ([_][]const f32{ at.q_norm1p, at.k_norm1p, at.idx_q1p, at.idx_k1p }, [_]usize{ 0, m.hd, 2 * m.hd, 2 * m.hd + m.D }) |v, o| try gpu.put(dl.*.?.norms + o * 4, v);
        }
        return a;
    }

    pub fn deinit(a: *AttnDev) void {
        a.setLong(0);
        a.free();
        a.gpa.destroy(a);
    }

    fn free(a: *AttnDev) void {
        a.dropMirror();
        for (a.layers) |l| if (l) |x| {
            if (x.norms != 0) B.free(x.norms);
            if (x.tail0 != 0) B.free(x.tail0);
        };
        a.gpa.free(a.layers);
        for ([_]Ptr{ a.meta, a.sel, a.q, a.iqd, a.part, a.stage, a.kst, a.cs }) |p| if (p != 0) B.free(p);
        a.gpa.free(a.host_meta);
        a.freeRound();
        if (a.ring.host_ptr != null) B.freeHostRing(&a.ring) else a.gpa.free(a.host_stage);
    }

    pub fn dropMirror(a: *AttnDev) void {
        for (a.layers) |*l| if (l.*) |*x| {
            for ([_]*Ptr{ &x.k, &x.v, &x.g, &x.tail }) |p| {
                if (p.* != 0) B.free(p.*);
                p.* = 0;
            }
            x.on = false;
            x.keys = false;
            x.kg = 0;
        };
        if (a.scores != 0) B.free(a.scores);
        if (a.cs != 0) B.free(a.cs);
        a.scores = 0;
        a.cs = 0;
        a.cap = 0;
        a.stale = true;
    }

    /// Room for cap tokens' scores (the mirror's own buffers are build's).
    pub fn reserve(a: *AttnDev, cap: usize) !void {
        // Alloc-before-free, as in Gpu.reserve: scores contents are wipe-on-use,
        // so a refused grow keeps the old buffers usable at the old cap.
        const ng = cap / a.m.gsz;
        const cs_bytes = if (a.g2[2] != null and a.g2[3] != null and ng >= two_from) topBlocks(ng) * a.m.kb * 8 else 0;
        const ns: Ptr = a.gpu.allocFor(.scratch, ng) catch |e| {
            hal.noteGrowFail("attn_dev.reserve", ng * 4);
            return e;
        };
        errdefer a.gpu.freeDev(ns);
        var ncs: Ptr = 0;
        if (cs_bytes != 0) {
            ncs = B.allocFor(.scratch, cs_bytes) catch |e| {
                hal.noteGrowFail("attn_dev.reserve", cs_bytes);
                return e;
            };
        }
        if (a.scores != 0) B.free(a.scores);
        if (a.cs != 0) B.free(a.cs);
        a.scores = ns;
        a.cs = ncs;
        a.cap = cap;
    }

    /// Scores a block of the first top-k level (matvec.cu TK_CH).
    pub const tk_ch = 8192;
    /// Groups past which the top-k runs in two levels (one block is ~0.44 ms at 1M).
    pub var two_from: usize = 2 * tk_ch;
    /// Groups from which score2 runs (shorter: the old kernel, 0.009 against 0.018 ms at 8K).
    pub var score2_from: usize = tk_ch;

    fn topBlocks(ng: usize) usize {
        return (ng + tk_ch - 1) / tk_ch;
    }

    fn twoLevel(a: *const AttnDev) bool {
        return a.g2[2] != null and a.g2[3] != null and a.cap / a.m.gsz >= two_from;
    }

    /// Whether this step can run on the mirror; rebuilds it first when it may be stale.
    /// Call before the step's first launch (building syncs the stream).
    pub fn ready(a: *AttnDev, st: *const State) bool {
        return a.readyFor(st, 1);
    }

    /// ready for n tokens from st.pos (a speculative round).
    pub fn readyFor(a: *AttnDev, st: *const State, n: usize) bool {
        if (st.kv_f32 or a.off or (a.own_cap orelse max_cap) == 0) return false;
        const nv4 = st.kv_codec == .nvfp4;
        const is_i8 = st.kv_codec == .int8;
        if (nv4 and a.m.hd % nvfp4.blk != 0) return false;
        if (is_i8 and (a.m.hd % int8kv.blk != 0 or hal.vulkan() or hal.metal or a.f[9] == null)) return false;
        if (!a.stale and a.st == st and a.pos == st.pos and st.pos + n <= a.cap and a.nv4 == nv4 and a.i8 == is_i8 and !a.needLong(st.pos + n)) return true;
        // an int8 mirror on a backend without the kernels: the CPU core, cleanly
        if (is_i8 and (hal.vulkan() or hal.metal)) return false;
        a.build(st, n) catch |e| {
            a.dropMirror();
            if (e == error.KvMismatch) return false;
            std.debug.print("gpu attention: {s} at {d} tokens, on the CPU until the next push\n", .{ @errorName(e), st.pos });
            a.off = true;
            return false;
        };
        return true;
    }

    /// VRAM the mirror's rows take now.
    pub fn bytes(a: *const AttnDev) usize {
        var on: usize = 0;
        var ko: usize = 0;
        for (a.layers) |l| if (l) |x| {
            on += @intFromBool(x.on);
            ko += @intFromBool(x.keys);
        };
        const sh = if (a.i8) a.m.shapeI8(a.f8) else a.m.shape(a.nv4, a.f8);
        if (on + ko == 0) return 0;
        return fit.keysBytes(sh, on + ko, a.cap) + on * 2 * a.cap * sh.kvRow();
    }

    /// Whether n tokens want the long grant the mirror has not taken (and the plan lacks).
    pub fn needLong(a: *const AttnDev, n: usize) bool {
        return long_on and n > long_from and a.keys_ok and long_keys > a.long_held and long_keys > plan_grant and a.limit >= long_keys;
    }

    /// A long context's grant: the adaptive planner frees cache VRAM for long_keys first.
    fn takeLong(a: *AttnDev) void {
        if (@import("xpf.zig").planner) |p| _ = p(long_keys, long_keys);
        a.setLong(long_keys);
        long_takes += 1;
    }

    /// Long grants held over every mirror (xadapt.reserve).
    pub var long_total: std.atomic.Value(usize) = .init(0);

    /// Long grants taken (tests).
    pub var long_takes: usize = 0;

    /// A long conversation ended (retired): its mirror's VRAM back to the planner.
    pub fn releaseLong(a: *AttnDev) void {
        if (a.long_held == 0) return;
        a.dropMirror();
        a.setLong(0);
    }

    fn setLong(a: *AttnDev, v: usize) void {
        _ = long_total.fetchAdd(v, .monotonic);
        _ = long_total.fetchSub(a.long_held, .monotonic);
        a.long_held = v;
    }

    /// Whether layer li has only its index keys mirrored (pick, then the CPU attends).
    pub fn keysOn(a: *const AttnDev, li: usize) bool {
        return if (a.layers[li]) |x| x.keys else false;
    }

    /// Whether layer li's core runs on the mirror.
    pub fn has(a: *const AttnDev, li: usize) bool {
        return if (a.layers[li]) |x| x.on else false;
    }

    /// Whether every attention layer is mirrored.
    pub fn full(a: *const AttnDev) bool {
        for (a.layers) |l| if (l) |x| if (!x.on) return false;
        return true;
    }

    /// The host's K and V rows in the mirror's codec.
    fn kvRows(a: *const AttnDev, as: *AttnState) [2]*Rows {
        return if (a.i8) .{ &as.k8, &as.v8 } else if (a.nv4) .{ &as.k4, &as.v4 } else .{ &as.k, &as.v };
    }

    /// Mirror the host's KV, index keys and open group (st.pos tokens).
    fn build(a: *AttnDev, st: *const State, more: usize) !void {
        const m = a.m;
        const n = st.pos;
        const nv4 = st.kv_codec == .nvfp4;
        const is_i8 = st.kv_codec == .int8;
        for (st.layers, a.layers) |*ls, l| if (l != null) {
            const as = &ls.attn.?;
            const kv = if (is_i8) [2]*Rows{ &as.k8, &as.v8 } else if (nv4) [2]*Rows{ &as.k4, &as.v4 } else [2]*Rows{ &as.k, &as.v };
            if (kv[0].len != n or kv[1].len != n or as.groups.len != n / m.gsz or as.tail_n != n % m.gsz) return error.KvMismatch;
        };
        try a.gpu.segEnd(); // allocating and copying sync the stream: no capture open
        const grow = a.needLong(n + more);
        const shrink = n + more <= long_from and a.long_held > 0; // a long grant back
        if (shrink) a.setLong(0);
        if (n + more > a.cap or nv4 != a.nv4 or is_i8 != a.i8 or shrink or grow) {
            a.dropMirror();
            if (grow) a.takeLong();
            a.nv4 = nv4;
            a.i8 = is_i8;
            var want: usize = 0;
            for (a.layers) |l| want += @intFromBool(l != null);
            const planned = @max(plan_grant, a.long_held, rowsBudget(a.own_cap orelse max_cap, want * m.tokBytes()));
            const keep = keepFree();
            if (grant) |g| g(@min(planned, (n + more + @max(min_room, n / 4)) * want * m.tokBytes()), keep);
            const avail = if (B.memInfo()) |mi| mi.free -| keep else std.math.maxInt(usize);
            const bud = budget orelse @min(avail, planned, a.limit);
            const sh0 = m.shape(nv4, a.f8_cfg);
            const rm = @max(min_room, n / 4);
            fit.threads = if (st.pool) |pl| pl.threads.len + 1 else 1;
            const p = if (keys_mode and a.keys_ok and !keysOff() and !vram_only) fit.planKeys(sh0, want, n, more, rm, min_room, bud) else fit.plan(sh0, want, n, more, rm, min_room, bud);
            if (p.layers + p.keys == 0) return error.MirrorDoesNotFit;
            if (vram_only and p.layers < want) return error.MirrorDoesNotFit; // whole or not at all
            a.f8 = a.f8_cfg or p.f8;
            const sh = if (is_i8) m.shapeI8(a.f8) else m.shape(nv4, a.f8);
            if (p.layers < want) std.debug.print("gpu attention: {d} of {d} layers fit in VRAM at {d} tokens, {d} more with index keys alone{s}\n", .{ p.layers, want, n, p.keys, if (p.f8) " (FP8)" else "" });
            try a.reserve(p.cap);
            var k = p.layers + p.keys;
            for (a.layers) |*l| if (l.*) |*x| {
                if (k == 0) break;
                k -= 1;
                x.g = try B.allocFor(.mirror, p.cap / m.gsz * sh.keyRow());
                if (k < p.keys) {
                    x.keys = true;
                    continue;
                }
                x.k = try B.allocFor(.mirror, p.cap * sh.kvRow());
                x.v = try B.allocFor(.mirror, p.cap * sh.kvRow());
                x.tail = try B.allocFor(.mirror, m.D * 4);
                x.on = true;
            };
        }
        try a.gpu.segEnd();
        for (st.layers, a.layers) |*ls, *l| if (l.*) |*x| {
            if (x.on) try a.upLayer(&ls.attn.?, x.*, 0);
            if (x.keys) try a.upKeys(x, &ls.attn.?.groups, 0);
        };
        try B.syncStream(a.gpu.stream); // the host pages may change once this returns
        a.st = st;
        a.pos = n;
        a.stale = false;
    }

    /// A layer's host rows from token lo (keys from group lo/gsz) and open group up.
    fn upLayer(a: *AttnDev, as: *AttnState, x: Layer, lo: usize) !void {
        const s = a.gpu.stream;
        const kv = a.kvRows(as);
        try upRows(x.k, kv[0], lo, s);
        try upRows(x.v, kv[1], lo, s);
        if (a.f8) try a.upKeys8(x.g, &as.groups, lo / a.m.gsz) else try upRows(x.g, &as.groups, lo / a.m.gsz, s);
        try B.upload(x.tail, std.mem.sliceAsBytes(as.tail), s);
    }

    /// Rows lo.. of r to d (row t at t * row_bytes), a copy a page.
    fn upRows(d: Ptr, r: *const Rows, lo: usize, s: hal.Stream) !void {
        var t = lo;
        while (t < r.len) {
            const end = @min(r.len, (t / r.pageRows() + 1) * r.pageRows());
            const p = r.pages.items[t >> r.shift] + (t & (r.pageRows() - 1)) * r.row_bytes;
            try B.upload(d + t * r.row_bytes, p[0 .. (end - t) * r.row_bytes], s);
            t = end;
        }
    }

    /// f32 key rows lo.. of r to FP8 rows at d, through a page of staging (as prep encodes).
    fn upKeys8(a: *AttnDev, d: Ptr, r: *const Rows, lo: usize) !void {
        const s = a.gpu.stream;
        if (a.kst == 0) a.kst = try B.allocFor(.mirror, r.pageBytes());
        var t = lo;
        while (t < r.len) {
            const end = @min(r.len, (t / r.pageRows() + 1) * r.pageRows());
            const p = r.pages.items[t >> r.shift] + (t & (r.pageRows() - 1)) * r.row_bytes;
            try B.upload(a.kst, p[0 .. (end - t) * r.row_bytes], s);
            var src = a.kst;
            var dst = d + t * (a.m.D + 4);
            var D: u32 = @intCast(a.m.D);
            var ps = [_]?*anyopaque{ &src, &dst, &D };
            try B.launch(a.f[8], .{ @intCast(end - t), 1, 1 }, .{ 128, 1, 1 }, 0, s, &ps);
            t = end;
        }
    }

    /// Keys-only layer x's device keys from group lo to the host's (f32 or FP8).
    fn upKeys(a: *AttnDev, x: *Layer, r: *const Rows, lo: usize) !void {
        if (lo < r.len) {
            if (a.f8) try a.upKeys8(x.g, r, lo) else try upRows(x.g, r, lo, a.gpu.stream);
        }
        x.kg = r.len;
    }

    /// Keys-only layer li's top groups into sel (attn.core's selection at n_tok = meta's):
    /// the host's new keys and the token's index queries iq (normed, roped) go up, sel down.
    pub fn pick(a: *AttnDev, li: usize, groups: *const Rows, iq: []const f32, sel: []u32) !void {
        const x = &a.layers[li].?;
        picks += 1;
        try a.gpu.segEnd();
        try a.upKeys(x, groups, x.kg);
        try a.gpu.put(a.iqd, iq[0 .. a.m.ih * a.m.D]);
        try a.select(x.g, a.iqd);
        try a.gpu.get(@ptrCast(sel), a.sel);
    }

    /// Catch up with host rows written or cut since the mirror last matched (a speculative
    /// round): only rows from min(pos, st.pos) and the open group go up. A mirror that
    /// cannot (stale, another state, no room) is left to ready's rebuild.
    pub fn sync(a: *AttnDev, st: *const State) !void {
        if (a.stale or a.off or a.st != st or st.pos + 1 > a.cap or a.nv4 != (st.kv_codec == .nvfp4) or a.i8 != (st.kv_codec == .int8)) {
            a.stale = true;
            return;
        }
        errdefer a.stale = true;
        const m = a.m;
        const from = @min(a.pos, st.pos);
        try a.gpu.segEnd();
        for (st.layers, a.layers) |*ls, *l| if (l.*) |*x| if (x.on) {
            const as = &ls.attn.?;
            if (a.kvRows(as)[0].len != st.pos or as.groups.len != st.pos / m.gsz) return error.KvMismatch;
            try a.upLayer(as, x.*, from);
        } else if (x.keys) {
            x.kg = @min(x.kg, from / m.gsz); // pick sends the rest
        };
        if (from < st.pos) try B.syncStream(a.gpu.stream); // the host pages may change once this returns
        a.pos = st.pos;
    }

    /// Bookkeeping-only sync when the mirror already holds the exact kept rows and open tail:
    /// validates state, clamps keys-only `kg` to `from / gsz`, and updates `a.pos` without uploading.
    pub fn syncMeta(a: *AttnDev, st: *const State) !void {
        if (a.stale or a.off or a.st != st or st.pos + 1 > a.cap or a.nv4 != (st.kv_codec == .nvfp4) or a.i8 != (st.kv_codec == .int8)) {
            a.stale = true;
            return;
        }
        const m = a.m;
        const from = @min(a.pos, st.pos);
        for (a.layers) |*l| if (l.*) |*x| if (!x.on and x.keys) {
            x.kg = @min(x.kg, from / m.gsz);
        };
        a.pos = st.pos;
    }

    /// This token's position and rope tables (st.cos/sin hold its rotation).
    pub fn begin(a: *AttnDev, st: *const State) !void {
        const r2 = a.m.rot / 2;
        const pos = st.pos;
        a.setMeta(pos + 1);
        @memcpy(a.host_meta[4..][0..r2], st.cos[0..r2]);
        @memcpy(a.host_meta[4 + r2 ..][0..r2], st.sin[0..r2]);
        st.ropeAt(st.pos3(pos - pos % a.m.gsz), a.host_meta[4 + 2 * r2 ..][0..r2], a.host_meta[4 + 3 * r2 ..][0..r2]);
        try a.gpu.put(a.meta, a.host_meta);
    }

    fn keysOff() bool {
        const v = std.c.getenv("ZINC_IDX_KEYS") orelse return false;
        return std.mem.eql(u8, std.mem.span(v), "0");
    }

    pub fn setMeta(a: *AttnDev, n_tok: usize) void {
        a.host_meta[0] = @bitCast(@as(u32, @intCast(n_tok)));
    }

    /// Layer li's core: proj [qg | k | v | iq] from the projections, out the gated heads.
    pub fn layer(a: *AttnDev, li: usize, proj: Ptr, out: Ptr) !void {
        try a.layerWithQuant(li, proj, out, false);
    }

    pub fn layerWithQuant(a: *AttnDev, li: usize, proj: Ptr, out: Ptr, quant: bool) !void {
        const x = a.layers[li].?;
        try a.prep(x, li, proj);
        const iq = proj + 4 * (2 * a.m.nh * a.m.hd + 2 * a.m.kvd());
        try a.select(x.g, iq);
        try a.attendWithQuant(x.k, x.v, proj, out, quant);
    }

    fn prep(a: *AttnDev, x: Layer, li: usize, proj: Ptr) !void {
        const m = a.m;
        var p = proj;
        var q = a.q;
        var k = x.k;
        var v = x.v;
        var g = x.g;
        var t = x.tail;
        var sg = a.stage + li * m.stageWords() * 4;
        var me = a.meta;
        var nr = x.norms;
        var u = [_]u32{ @intCast(m.nh), @intCast(m.nkv), @intCast(m.hd), @intCast(m.rot), @intCast(m.ih), @intCast(m.D), @intCast(m.gsz) };
        var eps = m.eps;
        var rb: u32 = @intCast(if (a.i8) m.rbI8() else m.rb());
        var flags: u32 = @as(u32, @intFromBool(a.nv4)) | @as(u32, @intFromBool(a.f8)) << 1 | @as(u32, @intFromBool(a.i8)) << 2;
        var ps = [_]?*anyopaque{ &p, &q, &k, &v, &g, &t, &sg, &me, &nr, &u[0], &u[1], &u[2], &u[3], &u[4], &u[5], &u[6], &eps, &rb, &flags };
        const grid = [3]u32{ @intCast(m.nh + m.nkv + m.ih + 1), 1, 1 };
        try a.gpu.launch(a.f[if (flags == 0) 0 else 5], grid, .{ 256, 1, 1 }, 0, if (flags == 0) ps[0..17] else &ps);
    }

    /// The top groups of keys g (at most cap/gsz) for index queries iq into sel.
    pub fn select(a: *AttnDev, groups: Ptr, iq: Ptr) !void {
        const m = a.m;
        var g = groups;
        var q = iq;
        var me = a.meta;
        var sc = a.scores;
        var se = a.sel;
        var ih: u32 = @intCast(m.ih);
        var D: u32 = @intCast(m.D);
        var gs: u32 = @intCast(m.gsz);
        var kb: u32 = @intCast(m.kb);
        var inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.D)));
        var p1 = [_]?*anyopaque{ &g, &q, &me, &sc, &ih, &D, &gs, &kb, &inv };
        const ng = a.cap / m.gsz;
        const s2 = if (m.ih <= 4 and m.D <= 512 and m.D % 4 == 0 and ng >= score2_from) a.g2[@intFromBool(a.f8)] else null;
        if (s2) |f| {
            try a.gpu.launch(f, .{ @intCast(@max(1, (ng + 255) / 256)), 1, 1 }, .{ 128, 1, 1 }, 0, &p1);
        } else try a.gpu.launch(a.f[if (a.f8) 6 else 1], .{ @intCast(@max(1, (ng + 63) / 64)), 1, 1 }, .{ @intCast(64 * m.ih), 1, 1 }, @intCast(if (hal.vulkan()) m.scoreSmemVk() else m.scoreSmem()), &p1);
        if (a.twoLevel()) {
            var cs = a.cs;
            var ci = a.cs + topBlocks(ng) * m.kb * 4;
            var pl = [_]?*anyopaque{ &sc, &me, &cs, &ci, &gs, &kb };
            try a.gpu.launch(a.g2[2], .{ @intCast(topBlocks(ng)), 1, 1 }, .{ 1024, 1, 1 }, 0, &pl);
            var pf = [_]?*anyopaque{ &cs, &ci, &me, &se, &gs, &kb };
            return a.gpu.launch(a.g2[3], .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, &pf);
        }
        var p2 = [_]?*anyopaque{ &sc, &me, &se, &gs, &kb };
        try a.gpu.launch(a.f[2], .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, &p2);
    }

    /// Attention of q over sel's groups and the open tail of K, V; gated by proj into out.
    pub fn attend(a: *AttnDev, k: Ptr, v: Ptr, proj: Ptr, out: Ptr) !void {
        try a.attendWithQuant(k, v, proj, out, false);
    }

    pub fn attendWithQuant(a: *AttnDev, k: Ptr, v: Ptr, proj: Ptr, out: Ptr, quant: bool) !void {
        const m = a.m;
        var q = a.q;
        var kk = k;
        var vv = v;
        var se = a.sel;
        var me = a.meta;
        var pa = a.part;
        var u = [_]u32{ @intCast(m.nh), @intCast(m.nkv), @intCast(m.hd), @intCast(m.gsz), @intCast(m.kb), @intCast(a.chunk) };
        var scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.hd)));
        var rb: u32 = @intCast(if (a.i8) m.rbI8() else m.rb());
        var p1 = [_]?*anyopaque{ &q, &kk, &vv, &se, &me, &pa, &u[0], &u[1], &u[2], &u[3], &u[4], &u[5], &scale, &rb };
        const rep = if (m.nkv != 0 and m.nh % m.nkv == 0) m.nh / m.nkv else 0;
        const qh: usize = if (a.nv4 or a.i8) 4 else 2;
        const gqa_f = if (rep >= qh and rep % qh == 0 and m.hd <= 256 and m.hd % 32 == 0) a.gqa[if (a.i8) 2 else if (a.nv4) 1 else 0] else null;
        if (gqa_f) |gf| {
            try a.gpu.launch(gf, .{ @intCast(m.nh / qh), @intCast(a.splits), 1 }, .{ 128, 1, 1 }, 0, if (a.nv4 or a.i8) &p1 else p1[0..13]);
        } else {
            const grid = [3]u32{ @intCast(m.nh), @intCast(a.splits), 1 };
            try a.gpu.launch(a.f[if (a.i8) 9 else if (a.nv4) 7 else 3], grid, .{ 128, 1, 1 }, 0, if (a.nv4 or a.i8) &p1 else p1[0..13]);
        }
        var pr = proj;
        var o = out;
        var sp: u32 = @intCast(a.splits);
        if (quant and m.hd % 64 == 0 and m.hd <= 256) { // k_attn_combine_q's merged[256]
            if (try a.gpu.slotFor(out, m.nh * m.hd)) |sl| {
                var xq = sl.xq;
                var xs = sl.xs;
                var p2 = [_]?*anyopaque{ &pa, &pr, &o, &sp, &u[2], &xq, &xs };
                return a.gpu.launch(a.combine_q, .{ @intCast(m.nh), 1, 1 }, .{ @intCast(m.hd), 1, 1 }, 0, &p2);
            }
        }
        var p2 = [_]?*anyopaque{ &pa, &pr, &o, &sp, &u[2] };
        try a.gpu.launch(a.f[4], .{ @intCast(m.nh), 1, 1 }, .{ @intCast(m.hd), 1, 1 }, 0, &p2);
        if (quant) try a.gpu.quantX(out, m.nh * m.hd);
    }

    /// Queue the step's new rows down (lands with the step's next download).
    pub fn send(a: *AttnDev) !void {
        try a.gpu.segEnd();
        try B.download(std.mem.sliceAsBytes(a.host_stage), a.stage, a.gpu.stream);
    }

    /// After that download: token pos's rows into the host state, as attn.core leaves them.
    pub fn land(a: *AttnDev, st: *State, pos: usize) !void {
        errdefer a.stale = true;
        const m = a.m;
        const kvd = m.kvd();
        const rw = (if (a.i8) m.shapeI8(false) else m.shape(a.nv4, false)).kvRow();
        for (st.layers, a.layers, 0..) |*ls, l, li| if (l != null and l.?.on) {
            const as = &ls.attn.?;
            const w = a.host_stage[li * m.stageWords() ..][0..m.stageWords()];
            const kv = std.mem.sliceAsBytes(w[0..kvd]);
            const r = a.kvRows(as);
            @memcpy(try r[0].put(st.allocator, pos), kv[0..rw]);
            @memcpy(try r[1].put(st.allocator, pos), kv[rw..][0..rw]);
            if (as.tail_n == 0) as.tail_pos3 = st.pos3(pos);
            as.tail_n += 1;
            if (as.tail_n == m.gsz) {
                @memcpy(try as.groups.put(st.allocator, (pos + 1) / m.gsz - 1), std.mem.sliceAsBytes(w[kvd..][0..m.D]));
                as.tail_n = 0;
            }
            @memcpy(as.tail, @as([]const f32, @ptrCast(w[kvd + m.D ..][0..m.D])));
        };
        a.pos = pos + 1;
    }

    fn metaWords(a: *const AttnDev) usize {
        return 4 + 2 * a.m.rot;
    }

    fn freeRound(a: *AttnDev) void {
        for ([_]Ptr{ a.metas, a.stages, a.r_q, a.r_sel, a.r_part, a.r_scores }) |p| if (p != 0) B.free(p);
        a.gpa.free(a.host_metas);
        if (a.rring.host_ptr != null) B.freeHostRing(&a.rring) else a.gpa.free(a.host_stages);
        a.metas = 0;
        a.stages = 0;
        a.r_q = 0;
        a.r_sel = 0;
        a.r_part = 0;
        a.r_scores = 0;
        a.r_scores_cap = 0;
        a.host_metas = &.{};
        a.host_stages = &.{};
        a.rring = .{};
        a.rcap = 0;
    }

    /// A round of n tokens from st.pos: their positions and rope tables go up (one copy).
    /// segs: the round's paths, each from st.pos (a tree's branches; one for a chain).
    pub fn beginRound(a: *AttnDev, st: *State, segs: []const usize) !void {
        var n: usize = 0;
        for (segs) |l| n += l;
        const mw = a.metaWords();
        const sw = a.layers.len * a.m.stageWords();
        const ng = @max(1, a.cap / a.m.gsz);
        if (n > a.rcap) {
            try a.gpu.segEnd(); // allocating syncs: not inside a capture
            a.freeRound();
            a.metas = try a.gpu.allocFor(.mirror, n * mw);
            a.stages = try a.gpu.allocFor(.mirror, n * sw);
            if (a.batch_k[0] != null) {
                a.r_q = a.gpu.allocFor(.scratch, n * a.m.nh * a.m.hd) catch 0;
                a.r_sel = a.gpu.allocFor(.scratch, n * a.m.kb) catch 0;
                a.r_part = a.gpu.allocFor(.scratch, n * a.m.nh * a.splits * (a.m.hd + 2)) catch 0;
                a.r_scores = a.gpu.allocFor(.scratch, n * ng) catch 0;
                if (a.r_scores != 0) a.r_scores_cap = n * ng;
            }
            a.host_metas = try a.gpa.alloc(f32, n * mw);
            if (B.allocHostRing(n * sw * 4)) |r| {
                a.rring = r;
                a.host_stages = @as([*]u32, @ptrCast(@alignCast(r.host_ptr.?)))[0 .. n * sw];
            } else |_| a.host_stages = try a.gpa.alloc(u32, n * sw);
            a.rcap = n;
            for (a.layers) |*l| if (l.*) |*x| {
                if (x.tail0 == 0) x.tail0 = try a.gpu.allocFor(.mirror, a.m.D);
            };
        } else if (a.batch_k[0] != null and a.r_q != 0 and n * ng > a.r_scores_cap) {
            try a.gpu.segEnd();
            if (a.r_scores != 0) B.free(a.r_scores);
            a.r_scores = a.gpu.allocFor(.scratch, a.rcap * ng) catch 0;
            a.r_scores_cap = if (a.r_scores != 0) a.rcap * ng else 0;
        }
        const r2 = a.m.rot / 2;
        const one = a.host_meta;
        defer a.host_meta = one;
        var t: usize = 0;
        for (segs) |len| for (0..len) |j| {
            defer t += 1;
            const pos = st.pos + j;
            a.host_meta = a.host_metas[t * mw ..][0..mw];
            a.setMeta(pos + 1);
            st.ropeAt(st.pos3(pos), a.host_meta[4..][0..r2], a.host_meta[4 + r2 ..][0..r2]);
            st.ropeAt(st.pos3(pos - pos % a.m.gsz), a.host_meta[4 + 2 * r2 ..][0..r2], a.host_meta[4 + 3 * r2 ..][0..r2]);
        };
        try a.gpu.put(a.metas, a.host_metas[0 .. n * mw]);
        // each branch starts from the open group as it is now
        if (segs.len > 1) for (a.layers) |l| if (l) |x| try a.gpu.copy(x.tail0, x.tail, a.m.D);
    }

    /// Layer li's open group back to the round's start (the next branch).
    pub fn restartTail(a: *AttnDev, li: usize) !void {
        const x = a.layers[li].?;
        try a.gpu.copy(x.tail, x.tail0, a.m.D);
    }

    /// The round's node t into the host state at pos, as attn.core leaves it.
    pub fn landNode(a: *AttnDev, st: *State, t: usize, pos: usize) !void {
        const one = a.host_stage;
        defer a.host_stage = one;
        const sw = a.layers.len * a.m.stageWords();
        a.host_stage = a.host_stages[t * sw ..][0..sw];
        try a.land(st, pos);
    }

    /// Layer li's core for the round's token t.
    pub fn layerAt(a: *AttnDev, li: usize, t: usize, proj: Ptr, out: Ptr) !void {
        const meta = a.meta;
        const stage = a.stage;
        defer {
            a.meta = meta;
            a.stage = stage;
        }
        a.meta = a.metas + t * a.metaWords() * 4;
        a.stage = a.stages + t * a.layers.len * a.m.stageWords() * 4;
        try a.layer(li, proj, out);
    }

    /// Layer li's core for n consecutive chain tokens starting at t0 (5 batched launches vs 5n).
    pub fn layerRange(a: *AttnDev, li: usize, t0: usize, n: usize, proj0: Ptr, out0: Ptr) !void {
        const m = a.m;
        const pw = 2 * m.nh * m.hd + 2 * m.kvd() + (m.ih + 1) * m.D;
        const q_dim = m.nh * m.hd;
        const rep = if (m.nkv != 0 and m.nh % m.nkv == 0) m.nh / m.nkv else 0;
        const qh: usize = if (a.nv4 or a.i8) 4 else 2;
        const ng = @max(1, a.cap / m.gsz);
        const can_batch = n >= 2 and !a.twoLevel() and a.batch_k[0] != null and a.r_q != 0 and a.r_sel != 0 and a.r_part != 0 and a.r_scores != 0 and n * ng <= a.r_scores_cap and rep >= qh and rep % qh == 0 and m.hd <= 256 and m.hd % 32 == 0;
        if (!can_batch) {
            for (0..n) |i| try a.layerAt(li, t0 + i, proj0 + i * pw * 4, out0 + i * q_dim * 4);
            return;
        }
        const x = a.layers[li].?;
        const mw = a.metaWords();
        const sw = a.layers.len * m.stageWords();
        var pr = proj0;
        var q = a.r_q;
        var k = x.k;
        var v = x.v;
        var g = x.g;
        var tl = x.tail;
        var sg = a.stages + (t0 * sw + li * m.stageWords()) * 4;
        var me = a.metas + t0 * mw * 4;
        var nr = x.norms;
        var u = [_]u32{ @intCast(m.nh), @intCast(m.nkv), @intCast(m.hd), @intCast(m.rot), @intCast(m.ih), @intCast(m.D), @intCast(m.gsz) };
        var eps = m.eps;
        var rb: u32 = @intCast(if (a.i8) m.rbI8() else m.rb());
        var flags: u32 = @as(u32, @intFromBool(a.nv4)) | @as(u32, @intFromBool(a.f8)) << 1 | @as(u32, @intFromBool(a.i8)) << 2;
        var nu: u32 = @intCast(n);
        var pwu: u32 = @intCast(pw);
        var mwu: u32 = @intCast(mw);
        var swu: u32 = @intCast(sw);
        var p_prep = [_]?*anyopaque{ &pr, &q, &k, &v, &g, &tl, &sg, &me, &nr, &u[0], &u[1], &u[2], &u[3], &u[4], &u[5], &u[6], &eps, &rb, &flags, &nu, &pwu, &mwu, &swu };
        try a.gpu.launch(a.batch_k[0], .{ @intCast(m.nh + m.nkv + m.ih + 1), nu, 1 }, .{ 256, 1, 1 }, 0, &p_prep);

        var sc = a.r_scores;
        var kb: u32 = @intCast(m.kb);
        var inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.D)));
        var iq_off: u32 = @intCast(2 * m.nh * m.hd + 2 * m.kvd());
        var sc_stride: u32 = @intCast(ng);
        var f8u: u32 = @intFromBool(a.f8);
        var p_score = [_]?*anyopaque{ &g, &pr, &me, &sc, &u[4], &u[5], &u[6], &kb, &inv, &pwu, &iq_off, &mwu, &sc_stride, &f8u };
        try a.gpu.launch(a.batch_k[1], .{ @intCast(@max(1, (ng + 63) / 64)), nu, 1 }, .{ @intCast(64 * m.ih), 1, 1 }, @intCast(if (hal.vulkan()) m.scoreSmemVk() else m.scoreSmem()), &p_score);

        var se = a.r_sel;
        var p_topk = [_]?*anyopaque{ &sc, &me, &se, &u[6], &kb, &mwu, &sc_stride };
        try a.gpu.launch(a.batch_k[2], .{ nu, 1, 1 }, .{ 1024, 1, 1 }, 0, &p_topk);

        var pa = a.r_part;
        var ch: u32 = @intCast(a.chunk);
        var scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.hd)));
        if (a.nv4 or a.i8) {
            var p_att = [_]?*anyopaque{ &q, &k, &v, &se, &me, &pa, &u[0], &u[1], &u[2], &u[6], &kb, &ch, &scale, &rb, &mwu };
            try a.gpu.launch(a.batch_k[if (a.i8) 5 else 4], .{ @intCast(m.nh / qh), @intCast(a.splits), nu }, .{ 128, 1, 1 }, 0, &p_att);
        } else {
            var p_att = [_]?*anyopaque{ &q, &k, &v, &se, &me, &pa, &u[0], &u[1], &u[2], &u[6], &kb, &ch, &scale, &mwu };
            try a.gpu.launch(a.batch_k[3], .{ @intCast(m.nh / qh), @intCast(a.splits), nu }, .{ 128, 1, 1 }, 0, &p_att);
        }

        var o = out0;
        var sp: u32 = @intCast(a.splits);
        var p_comb = [_]?*anyopaque{ &pa, &pr, &o, &sp, &u[0], &u[2], &pwu };
        try a.gpu.launch(a.batch_k[6], .{ @intCast(m.nh), nu, 1 }, .{ @intCast(m.hd), 1, 1 }, 0, &p_comb);
    }

    /// Queue the round's n staged row sets down (land with the next download).
    pub fn sendRound(a: *AttnDev, n: usize) !void {
        try a.gpu.segEnd();
        const sw = a.layers.len * a.m.stageWords();
        try B.download(std.mem.sliceAsBytes(a.host_stages[0 .. n * sw]), a.stages, a.gpu.stream);
    }

    /// Layer li's open-group sum after the round's token t (from the staged rows).
    pub fn tailAfter(a: *const AttnDev, li: usize, t: usize) []const f32 {
        const m = a.m;
        const w = a.host_stages[t * a.layers.len * m.stageWords() + li * m.stageWords() ..][0..m.stageWords()];
        return @ptrCast(w[m.kvd() + m.D ..][0..m.D]);
    }
};
