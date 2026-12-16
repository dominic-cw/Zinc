//! DFlash2 block drafter (`gen --dflash DIR`): a small model that drafts a whole block of
//! tokens in one forward pass from the target's hidden states (DFlash, arXiv 2602.06036;
//! DFlash2 adds a grouped conv around each sublayer and a selector over the head's top-k).
//!
//! Ported from llama.cpp (MIT License, Copyright (c) 2023-2026 The ggml authors):
//! src/models/dflash.cpp (build_inject: the context K/V; build_layers: the block),
//! src/models/dflash2.cpp (build_dflash2_conv, build_dflash2_selector) and
//! common/speculative.cpp (common_speculative_impl_draft_dflash2: the block's tokens and the
//! greedy walk over the selector's lattice).
//!
//! The round: the target has consumed positions 0..p-1 and sampled the anchor (position p).
//! Each consumed position's taps (taps.zig: five target layers' inputs, concatenated) went
//! through fc and hidden_norm into every layer's K/V ring (`commit`, at accept). The block
//! [anchor, MASK x (B-1)] at positions p..p+B-1 runs causally over the ring and itself; row s
//! of the final hidden state gives the target lm_head's top-k candidates for position p+s and
//! the selector's gate; the walk picks one candidate a row, each scored given the one before.
//! The drafter's own weights, the K/V rings and the block run on the GPU (int8 weights, or
//! BF16 with ZINC_DFLASH_BF16=1); the two codebooks and the walk stay on the host. Without a
//! GPU the same forward runs on the CPU in f32 (the reference the GPU path is tested against).
const std = @import("std");
const mat = @import("mat.zig");
const Mat = mat.Mat;
const Checkpoint = @import("checkpoint.zig").Checkpoint;
const Gpu = @import("gpu.zig").Gpu;
const Pool = @import("pool.zig").Pool;
const hal = @import("../gpu/hal.zig");
const Taps = @import("taps.zig").Taps;
const spec = @import("spec.zig");
const Ptr = hal.DevPtr;

pub const Config = struct {
    hidden: usize,
    inter: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    eps: f32,
    theta: f64,
    block: usize,
    mask: u32,
    conv_k: usize,
    conv_group: usize,
    rank: usize,
    top_k: usize,
    window: usize, // 0: none
    causal: bool,
    targets: []const usize,

    pub fn qDim(c: Config) usize {
        return c.heads * c.head_dim;
    }
    pub fn kvDim(c: Config) usize {
        return c.kv_heads * c.head_dim;
    }
    pub fn groups(c: Config) usize {
        return c.hidden / c.conv_group;
    }
    /// A row of conv coefficients: [2 sides][conv_k taps][groups].
    pub fn dynDim(c: Config) usize {
        return 2 * c.conv_k * c.groups();
    }
};

const Raw = struct {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: ?usize = null,
    head_dim: ?usize = null,
    vocab_size: usize,
    rms_norm_eps: f64 = 1e-6,
    rope_theta: ?f64 = null,
    rope_parameters: ?struct { rope_theta: ?f64 = null, partial_rotary_factor: ?f64 = null } = null,
    sliding_window: ?usize = null,
    use_sliding_window: ?bool = null,
    is_causal: ?bool = null,
    block_size: ?usize = null,
    dflash_config: struct {
        block_size: ?usize = null,
        target_layer_ids: []const usize,
        mask_token_id: u32,
        conv_kernel_size: usize = 0,
        conv_group_size: usize = 0,
        selector_rank: usize = 0,
        selector_top_k: usize = 16,
        output_multiplier: ?f64 = null,
        final_logit_softcapping: ?f64 = null,
        attention_value_scale: ?f64 = null,
        shift_label: ?bool = null,
        attention_sink_bias: ?bool = null,
    },
};

pub fn parseConfig(a: std.mem.Allocator, json: []const u8) !Config {
    const r = std.json.parseFromSliceLeaky(Raw, a, json, .{ .ignore_unknown_fields = true }) catch return error.BadDFlashConfig;
    const d = r.dflash_config;
    const theta = if (r.rope_parameters) |p| p.rope_theta orelse r.rope_theta orelse 10000 else r.rope_theta orelse 10000;
    if (r.rope_parameters) |p| if (p.partial_rotary_factor) |f| if (f != 1) return error.UnsupportedDFlash;
    // the transforms llama.cpp applies only when set: none in the checkpoints this reads
    if (d.output_multiplier) |m| if (m != 1) return error.UnsupportedDFlash;
    if (d.final_logit_softcapping) |s| if (s != 0) return error.UnsupportedDFlash;
    if (d.attention_value_scale != null or (d.shift_label orelse false) or (d.attention_sink_bias orelse false)) return error.UnsupportedDFlash;
    const heads = r.num_attention_heads;
    if (heads == 0) return error.UnsupportedDFlash; // (head_dim below divides by it)
    const c: Config = .{
        .hidden = r.hidden_size,
        .inter = r.intermediate_size,
        .layers = r.num_hidden_layers,
        .heads = heads,
        .kv_heads = r.num_key_value_heads orelse heads,
        .head_dim = r.head_dim orelse r.hidden_size / heads,
        .vocab = r.vocab_size,
        .eps = @floatCast(r.rms_norm_eps),
        .theta = theta,
        .block = d.block_size orelse r.block_size orelse 16,
        .mask = d.mask_token_id,
        .conv_k = d.conv_kernel_size,
        .conv_group = d.conv_group_size,
        .rank = d.selector_rank,
        .top_k = d.selector_top_k,
        .window = if (r.use_sliding_window orelse (r.sliding_window != null)) r.sliding_window orelse 0 else 0,
        .causal = r.is_causal orelse false,
        .targets = d.target_layer_ids,
    };
    // sizes the divisions and modulos below, and the kernels, take as non-zero
    if (c.hidden == 0 or c.inter == 0 or c.layers == 0 or c.kv_heads == 0 or c.head_dim == 0 or c.vocab == 0) return error.UnsupportedDFlash;
    // DFlash2 only: the conv and the selector (DFlash1 samples the head's logits instead)
    if (c.conv_k == 0 or c.conv_group == 0 or c.hidden % c.conv_group != 0 or c.rank == 0) return error.UnsupportedDFlash;
    if (c.top_k == 0 or c.top_k > max_top_k or c.block < 2 or c.block > max_block or c.targets.len == 0) return error.UnsupportedDFlash;
    if (c.heads % c.kv_heads != 0 or c.head_dim % 32 != 0 or c.head_dim > 128) return error.UnsupportedDFlash;
    // the head's top-k are k distinct ids; a tap slot is found by its layer id (taps.zig), so a
    // repeated id would leave its second slot never written
    if (c.top_k > c.vocab) return error.UnsupportedDFlash;
    for (c.targets, 0..) |l, i| if (std.mem.indexOfScalar(usize, c.targets[0..i], l) != null) return error.UnsupportedDFlash;
    // the context keys sit in a ring of the window's rows; the GPU attention's scores in shared memory
    if (c.window == 0 or c.window > max_window) return error.UnsupportedDFlash;
    return c;
}

pub const max_top_k = 32;
pub const max_block = 16;
pub const max_window = 8192;

pub const Layer = struct {
    in_norm: []f32,
    post_norm: []f32,
    q_norm: []f32,
    k_norm: []f32,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
    conv_a: Mat, // attention_conv.kernel_projection: [dynDim][hidden]
    conv_f: Mat, // mlp_conv.kernel_projection
    base_a: []f32, // attention_conv.base_kernel: [2 sides][conv_k][hidden]
    base_f: []f32,
};

pub const Weights = struct {
    fc: Mat, // [hidden][targets * hidden]
    hidden_norm: []f32,
    norm: []f32,
    layers: []Layer,
    sel: Mat, // candidate_selector.hidden_projection: [rank][hidden]
    prev: Mat, // predecessor_codebook: [vocab][rank]
    next: Mat, // successor_codebook
};

pub fn loadWeights(a: std.mem.Allocator, ck: *const Checkpoint, c: Config) !Weights {
    const H = c.hidden;
    var buf: [128]u8 = undefined;
    const layers = try a.alloc(Layer, c.layers);
    for (layers, 0..) |*l, i| {
        const N = struct {
            fn f(b: []u8, li: usize, s: []const u8) []const u8 {
                return std.fmt.bufPrint(b, "layers.{d}.{s}", .{ li, s }) catch unreachable;
            }
        }.f;
        l.* = .{
            .in_norm = try ck.vecF32(a, N(&buf, i, "input_layernorm.weight"), &.{H}),
            .post_norm = try ck.vecF32(a, N(&buf, i, "post_attention_layernorm.weight"), &.{H}),
            .q_norm = try ck.vecF32(a, N(&buf, i, "self_attn.q_norm.weight"), &.{c.head_dim}),
            .k_norm = try ck.vecF32(a, N(&buf, i, "self_attn.k_norm.weight"), &.{c.head_dim}),
            .q = try ck.mat(N(&buf, i, "self_attn.q_proj.weight"), &.{ c.qDim(), H }),
            .k = try ck.mat(N(&buf, i, "self_attn.k_proj.weight"), &.{ c.kvDim(), H }),
            .v = try ck.mat(N(&buf, i, "self_attn.v_proj.weight"), &.{ c.kvDim(), H }),
            .o = try ck.mat(N(&buf, i, "self_attn.o_proj.weight"), &.{ H, c.qDim() }),
            .gate = try ck.mat(N(&buf, i, "mlp.gate_proj.weight"), &.{ c.inter, H }),
            .up = try ck.mat(N(&buf, i, "mlp.up_proj.weight"), &.{ c.inter, H }),
            .down = try ck.mat(N(&buf, i, "mlp.down_proj.weight"), &.{ H, c.inter }),
            .conv_a = try ck.mat(N(&buf, i, "attention_conv.kernel_projection.weight"), &.{ c.dynDim(), H }),
            .conv_f = try ck.mat(N(&buf, i, "mlp_conv.kernel_projection.weight"), &.{ c.dynDim(), H }),
            .base_a = try ck.vecF32(a, N(&buf, i, "attention_conv.base_kernel"), &.{ 2, c.conv_k, H }),
            .base_f = try ck.vecF32(a, N(&buf, i, "mlp_conv.base_kernel"), &.{ 2, c.conv_k, H }),
        };
    }
    return .{
        .fc = try ck.mat("fc.weight", &.{ H, c.targets.len * H }),
        .hidden_norm = try ck.vecF32(a, "hidden_norm.weight", &.{H}),
        .norm = try ck.vecF32(a, "norm.weight", &.{H}),
        .layers = layers,
        .sel = try ck.mat("candidate_selector.hidden_projection.weight", &.{ c.rank, H }),
        .prev = try ck.mat("candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank }),
        .next = try ck.mat("candidate_selector.successor_codebook", &.{ c.vocab, c.rank }),
    };
}

/// The block's head outputs, rows 1..B-1 (row s drafts position p + s): the target head's
/// top-k ids and logits, and the selector's gate.
pub const Heads = struct {
    cand: []u32, // [B-1][K], best first
    unary: []f32, // [B-1][K]
    gate: []f32, // [B-1][rank]
};

/// The lattice walk (llama.cpp common/speculative.cpp, DFlash2 draft): from the anchor, each
/// row's candidate with the best unary logit plus prev[pred] . gate[row] . next[candidate].
pub fn walk(c: Config, w: *const Weights, h: Heads, anchor: u32, out: []u32, scratch: []f32) usize {
    const R = c.rank;
    const K = c.top_k;
    const pv = scratch[0..R];
    const nv = scratch[R..][0..R];
    var pred = anchor;
    const n = @min(out.len, c.block - 1);
    for (0..n) |s| {
        w.prev.row(pred, pv);
        const g = h.gate[s * R ..][0..R];
        for (pv, g) |*x, y| x.* *= y;
        var best: usize = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (0..K) |k| {
            const id = h.cand[s * K + k];
            w.next.row(id, nv);
            var dot: f32 = 0;
            for (pv, nv) |x, y| dot += x * y;
            const v = h.unary[s * K + k] + dot;
            if (v > best_v) {
                best_v = v;
                best = k;
            }
        }
        pred = h.cand[s * K + best];
        out[s] = pred;
    }
    return n;
}

pub const DFlash = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    ckpt: Checkpoint,
    cfg: Config,
    w: Weights,
    embed: Mat, // the target's
    lm_head: Mat,
    pool: ?*Pool = null,
    bf16: bool = false, // the GPU side's matrices in BF16, not int8 (ZINC_DFLASH_BF16=1)
    taps: Taps,
    slots: usize, // ring rows per layer: position q at q % slots
    dev: ?*DevSide = null,
    // the CPU forward (no GPU): rings [L][slots][kvd]
    kr: []f32 = &.{},
    vr: []f32 = &.{},
    heads: Heads,
    walk_scratch: []f32,
    // positions: seen holds the target's consumed tokens; the ring has positions lo..len-1
    seen: std.ArrayList(u32) = .empty,
    lo: usize = 0,
    ready: bool = false,
    // spent: proposals, their time, the commits' time
    drafts: u64 = 0,
    draft_ns: u64 = 0,
    commit_ns: u64 = 0,
    dump: ?*Dump = null,

    /// dir holds config.json and model.safetensors. embed and lm_head are the target's.
    pub fn load(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, embed: Mat, lm_head: Mat, target_layers: usize) !*DFlash {
        const self = try gpa.create(DFlash);
        errdefer gpa.destroy(self);
        self.* = undefined;
        self.gpa = gpa;
        self.arena = .init(gpa);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        const json = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 20));
        self.cfg = try parseConfig(a, json);
        self.ckpt = Checkpoint.init(gpa);
        errdefer self.ckpt.deinit();
        try self.ckpt.addFile(io, try std.fs.path.join(a, &.{ dir, "model.safetensors" }));
        try self.setup(embed, lm_head, target_layers);
        if (std.c.getenv("ZINC_DFLASH_DUMP")) |d| {
            self.dump = try gpa.create(Dump);
            self.dump.?.* = .{ .io = io, .dir = std.mem.span(d) };
        }
        return self;
    }

    /// From a checkpoint already holding the drafter's tensors (tests).
    pub fn fromCheckpoint(gpa: std.mem.Allocator, cfg_json: []const u8, ck: Checkpoint, embed: Mat, lm_head: Mat, target_layers: usize) !*DFlash {
        const self = try gpa.create(DFlash);
        errdefer gpa.destroy(self);
        self.* = undefined;
        self.gpa = gpa;
        self.arena = .init(gpa);
        errdefer self.arena.deinit();
        self.cfg = try parseConfig(self.arena.allocator(), cfg_json);
        self.ckpt = ck;
        try self.setup(embed, lm_head, target_layers);
        return self;
    }

    fn setup(self: *DFlash, embed: Mat, lm_head: Mat, target_layers: usize) !void {
        const a = self.arena.allocator();
        const c = self.cfg;
        if (embed.cols != c.hidden or lm_head.cols != c.hidden or lm_head.rows != c.vocab or embed.rows < c.vocab or c.mask >= c.vocab) return error.DFlashTargetMismatch;
        // a tap is the input of the layer after a target layer: the last layer has none
        for (c.targets) |l| if (l + 1 >= target_layers) return error.DFlashTargetMismatch;
        self.w = try loadWeights(a, &self.ckpt, c);
        self.embed = embed;
        self.lm_head = lm_head;
        self.pool = null;
        self.bf16 = false;
        self.taps = Taps.init(self.gpa, c.targets, c.hidden);
        self.slots = c.window;
        self.dev = null;
        self.kr = &.{};
        self.vr = &.{};
        const B1 = c.block - 1;
        self.heads = .{ .cand = try a.alloc(u32, B1 * c.top_k), .unary = try a.alloc(f32, B1 * c.top_k), .gate = try a.alloc(f32, B1 * c.rank) };
        self.walk_scratch = try a.alloc(f32, 2 * c.rank);
        self.seen = .empty;
        self.lo = 0;
        self.ready = false;
        self.drafts = 0;
        self.draft_ns = 0;
        self.commit_ns = 0;
        self.dump = null;
    }

    pub fn deinit(self: *DFlash) void {
        if (self.dump) |d| {
            d.write() catch {};
            d.deinit(self.gpa);
            self.gpa.destroy(d);
        }
        self.taps.deinit(if (self.dev) |d| d.gpu else null);
        if (self.dev) |d| d.deinit(self);
        self.gpa.free(self.kr);
        self.gpa.free(self.vr);
        self.seen.deinit(self.gpa);
        self.ckpt.deinit();
        self.arena.deinit();
        self.gpa.destroy(self);
    }

    /// VRAM the GPU side takes: the int8 (or BF16) matrices, the rings and the buffers.
    pub fn gpuBytes(c: Config, bf16: bool) u64 {
        const H = c.hidden;
        const per_w: u64 = if (bf16) 2 else 1;
        var params: u64 = H * c.targets.len * H + c.rank * H;
        params += c.layers * (2 * c.qDim() * H + 2 * c.kvDim() * H + 3 * c.inter * H + 2 * c.dynDim() * H);
        const rings: u64 = 2 * c.layers * c.window * c.kvDim() * 4;
        const bufs: u64 = (commit_rows * (c.targets.len * H + H + 2 * c.kvDim()) + c.block * (8 * H + c.qDim() + c.inter * 2 + c.dynDim()) + (c.block - 1) * c.vocab) * 4;
        return params * per_w + params / 32 + rings + bufs;
    }

    pub const commit_rows = 512;

    /// Run on the GPU (the target's lm_head must be resident there).
    pub fn useGpu(self: *DFlash, gpu: *Gpu) !void {
        if (gpu.find(self.lm_head) == null) return error.NotResident;
        self.dev = try DevSide.init(self, gpu);
    }

    fn ensureCpuRings(self: *DFlash) !void {
        if (self.kr.len > 0) return;
        const n = self.cfg.layers * self.slots * self.cfg.kvDim();
        self.kr = try self.gpa.alloc(f32, n);
        errdefer {
            self.gpa.free(self.kr);
            self.kr = &.{};
        }
        self.vr = try self.gpa.alloc(f32, n);
    }

    pub fn drafter(self: *DFlash) spec.Drafter {
        return .{ .ctx = self, .propose = propose, .prompt = prompt, .accept = accept, .taps = true };
    }

    /// The prefix is in the target's state: keep what matches (cut back to it), else start
    /// empty at its end (positions with no taps: the drafts see no context before them).
    fn prompt(ctx: *anyopaque, prefix: []const u32, kept: bool) void {
        const self: *DFlash = @ptrCast(@alignCast(ctx));
        const n = prefix.len;
        const len = self.seen.items.len;
        if (kept and self.ready and n <= len and std.mem.eql(u32, prefix, self.seen.items[0..n])) {
            // ring rows of positions < len - slots were overwritten by later ones
            self.lo = @max(self.lo, len -| self.slots);
            if (self.lo < n or n == len) {
                self.lo = @min(self.lo, n);
                self.seen.shrinkRetainingCapacity(n);
                return;
            }
        }
        if (self.dump) |d| d.reset(n);
        self.seen.clearRetainingCapacity();
        self.seen.appendSlice(self.gpa, prefix) catch {
            self.ready = false;
            return;
        };
        self.lo = n;
        self.ready = true;
    }

    /// The tokens' taps (the pass that fed them wrote self.taps; the streams go unread).
    fn accept(ctx: *anyopaque, tokens: []const u32, _: []const f32) void {
        const self: *DFlash = @ptrCast(@alignCast(ctx));
        if (!self.ready or tokens.len == 0) return;
        const rows = self.taps.rows;
        std.debug.assert(rows.len >= tokens.len * self.taps.width());
        const t0 = Gpu.now();
        defer self.commit_ns += Gpu.now() - t0;
        self.seen.ensureUnusedCapacity(self.gpa, tokens.len) catch return self.stop();
        self.commit(rows[0 .. tokens.len * self.taps.width()], tokens.len, self.seen.items.len) catch return self.stop();
        self.seen.appendSliceAssumeCapacity(tokens);
        if (self.dump) |d| d.rows.appendSlice(self.gpa, rows[0 .. tokens.len * self.taps.width()]) catch {};
    }

    fn stop(self: *DFlash) void {
        self.ready = false; // no drafts until the next prompt starts over
    }

    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *DFlash = @ptrCast(@alignCast(ctx));
        if (!self.ready or out.len == 0 or history.len != self.seen.items.len + 1) return 0;
        const t0 = Gpu.now();
        defer self.draft_ns += Gpu.now() - t0;
        const p = self.seen.items.len;
        const anchor = history[history.len - 1];
        if (anchor >= self.cfg.vocab) return 0;
        self.block(anchor, p) catch return 0;
        self.drafts += 1;
        const n = walk(self.cfg, &self.w, self.heads, anchor, out, self.walk_scratch);
        if (self.dump) |d| d.block(self, anchor, p, out[0..n]) catch {};
        return n;
    }

    /// The context K/V of n positions from pos0 (rows: their taps).
    pub fn commit(self: *DFlash, rows: []const f32, n: usize, pos0: usize) !void {
        if (self.dev) |d| return d.commit(self, rows, n, pos0);
        try self.ensureCpuRings();
        const c = self.cfg;
        const H = c.hidden;
        const kvd = c.kvDim();
        const TW = self.taps.width();
        const g = try self.gpa.alloc(f32, H + 2 * kvd);
        defer self.gpa.free(g);
        for (0..n) |t| {
            const pos = pos0 + t;
            self.mv(self.w.fc, rows[t * TW ..][0..TW], g[0..H]);
            rms(g[0..H], self.w.hidden_norm, c.eps, g[0..H]);
            const k = g[H..][0..kvd];
            const v = g[H + kvd ..][0..kvd];
            for (self.w.layers, 0..) |*l, li| {
                self.mv(l.k, g[0..H], k);
                self.mv(l.v, g[0..H], v);
                for (0..c.kv_heads) |h| {
                    const kh = k[h * c.head_dim ..][0..c.head_dim];
                    rms(kh, l.k_norm, c.eps, kh);
                    rope(kh, pos, c.theta);
                }
                const at = (li * self.slots + pos % self.slots) * kvd;
                @memcpy(self.kr[at..][0..kvd], k);
                @memcpy(self.vr[at..][0..kvd], v);
            }
        }
    }

    fn mv(self: *const DFlash, m: Mat, x: []const f32, y: []f32) void {
        if (self.pool) |p| p.matvec(m, x, y) else mat.matvec(m, x, y);
    }

    /// The block from `anchor` at position p: self.heads.
    pub fn block(self: *DFlash, anchor: u32, p: usize) !void {
        if (self.dev) |d| return d.block(self, anchor, p);
        try self.ensureCpuRings();
        const c = self.cfg;
        const a = self.gpa;
        const B = c.block;
        const H = c.hidden;
        const D = c.dynDim();
        const qd = c.qDim();
        const kvd = c.kvDim();
        const hd = c.head_dim;
        const buf = try a.alloc(f32, B * (4 * H + D + qd + 2 * kvd + qd + 2 * c.inter) + c.vocab);
        defer a.free(buf);
        var at: usize = 0;
        const take = struct {
            fn f(b: []f32, o: *usize, len: usize) []f32 {
                defer o.* += len;
                return b[o.*..][0..len];
            }
        }.f;
        const x = take(buf, &at, B * H);
        const hn = take(buf, &at, B * H);
        const hc = take(buf, &at, B * H);
        const ob = take(buf, &at, B * H);
        const dyn = take(buf, &at, B * D);
        const q = take(buf, &at, B * qd);
        const kb = take(buf, &at, B * kvd);
        const vb = take(buf, &at, B * kvd);
        const ao = take(buf, &at, B * qd);
        const gb = take(buf, &at, B * c.inter);
        const ub = take(buf, &at, B * c.inter);
        const logits = take(buf, &at, c.vocab);
        for (0..B) |r| self.embed.row(if (r == 0) anchor else c.mask, x[r * H ..][0..H]);
        for (self.w.layers, 0..) |*l, li| {
            for (0..B) |r| rms(x[r * H ..][0..H], l.in_norm, c.eps, hn[r * H ..][0..H]);
            for (0..B) |r| self.mv(l.conv_a, hn[r * H ..][0..H], dyn[r * D ..][0..D]);
            conv(c, hn, dyn, l.base_a, 0, hc, false);
            for (0..B) |r| {
                self.mv(l.q, hc[r * H ..][0..H], q[r * qd ..][0..qd]);
                self.mv(l.k, hc[r * H ..][0..H], kb[r * kvd ..][0..kvd]);
                self.mv(l.v, hc[r * H ..][0..H], vb[r * kvd ..][0..kvd]);
                for (0..c.heads) |h| {
                    const v = q[r * qd + h * hd ..][0..hd];
                    rms(v, l.q_norm, c.eps, v);
                    rope(v, p + r, c.theta);
                }
                for (0..c.kv_heads) |h| {
                    const v = kb[r * kvd + h * hd ..][0..hd];
                    rms(v, l.k_norm, c.eps, v);
                    rope(v, p + r, c.theta);
                }
            }
            self.attend(li, p, q, kb, vb, ao);
            for (0..B) |r| self.mv(l.o, ao[r * qd ..][0..qd], ob[r * H ..][0..H]);
            conv(c, ob, dyn, l.base_a, 1, x, true);
            for (0..B) |r| rms(x[r * H ..][0..H], l.post_norm, c.eps, hn[r * H ..][0..H]);
            for (0..B) |r| self.mv(l.conv_f, hn[r * H ..][0..H], dyn[r * D ..][0..D]);
            conv(c, hn, dyn, l.base_f, 0, hc, false);
            for (0..B) |r| {
                self.mv(l.gate, hc[r * H ..][0..H], gb[r * c.inter ..][0..c.inter]);
                self.mv(l.up, hc[r * H ..][0..H], ub[r * c.inter ..][0..c.inter]);
                for (gb[r * c.inter ..][0..c.inter], ub[r * c.inter ..][0..c.inter]) |*g, u| g.* = g.* / (1 + @exp(-g.*)) * u;
                self.mv(l.down, gb[r * c.inter ..][0..c.inter], ob[r * H ..][0..H]);
            }
            conv(c, ob, dyn, l.base_f, 1, x, true);
        }
        for (0..B) |r| rms(x[r * H ..][0..H], self.w.norm, c.eps, hn[r * H ..][0..H]);
        const K = c.top_k;
        var ids: [max_top_k]u32 = undefined;
        for (1..B) |s| {
            const h = hn[s * H ..][0..H];
            self.mv(self.lm_head, h, logits);
            topK(logits, ids[0..K]);
            for (0..K) |k| {
                self.heads.cand[(s - 1) * K + k] = ids[k];
                self.heads.unary[(s - 1) * K + k] = logits[ids[k]];
            }
            self.mv(self.w.sel, h, self.heads.gate[(s - 1) * c.rank ..][0..c.rank]);
        }
    }

    /// The block's attention (CPU): row r over ring positions max(lo, p + r + 1 - window)..p-1
    /// and the block's rows 0..r (all of them if not causal).
    fn attend(self: *const DFlash, li: usize, p: usize, q: []const f32, kb: []const f32, vb: []const f32, out: []f32) void {
        const c = self.cfg;
        const hd = c.head_dim;
        const kvd = c.kvDim();
        const qd = c.qDim();
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const win = if (c.window > 0) c.window else self.slots;
        var sc: [1 << 16]f32 = undefined;
        for (0..c.block) |r| for (0..c.heads) |h| {
            const g = h / (c.heads / c.kv_heads);
            const qv = q[r * qd + h * hd ..][0..hd];
            const c0 = @max(self.lo, (p + r + 1) -| win);
            const nc = p -| c0;
            const nb = if (c.causal) r + 1 else c.block;
            const nk = nc + nb;
            var mx: f32 = -std.math.inf(f32);
            for (0..nk) |j| {
                const k = if (j < nc) self.kr[(li * self.slots + (c0 + j) % self.slots) * kvd + g * hd ..][0..hd] else kb[(j - nc) * kvd + g * hd ..][0..hd];
                var s: f32 = 0;
                for (qv, k) |x, y| s += x * y;
                sc[j] = s * scale;
                mx = @max(mx, sc[j]);
            }
            var sum: f32 = 0;
            for (sc[0..nk]) |*s| {
                s.* = @exp(s.* - mx);
                sum += s.*;
            }
            const o = out[r * qd + h * hd ..][0..hd];
            @memset(o, 0);
            for (0..nk) |j| {
                const v = if (j < nc) self.vr[(li * self.slots + (c0 + j) % self.slots) * kvd + g * hd ..][0..hd] else vb[(j - nc) * kvd + g * hd ..][0..hd];
                for (o, v) |*y, x| y.* += sc[j] / sum * x;
            }
        };
    }
};

/// ZINC_DFLASH_DUMP=DIR (the numeric check against a reference forward): the committed taps
/// (taps.f32, positions from `lo`) and the first blocks' inputs and outputs (blocks.bin, per
/// block u32 p, anchor, lo, drafts; then the drafts [B-1] u32, cand [B-1][K] u32, unary
/// [B-1][K] f32, gate [B-1][rank] f32), written at exit.
const Dump = struct {
    io: std.Io,
    dir: []const u8,
    lo: usize = 0,
    rows: std.ArrayList(f32) = .empty,
    blocks: std.ArrayList(u8) = .empty,
    n: usize = 0,
    const max_blocks = 32;

    fn reset(d: *Dump, lo: usize) void {
        d.lo = lo;
        d.rows.clearRetainingCapacity();
        d.blocks.clearRetainingCapacity();
        d.n = 0;
    }

    fn block(d: *Dump, df: *const DFlash, anchor: u32, p: usize, drafts: []const u32) !void {
        if (d.n == max_blocks) return;
        d.n += 1;
        const B1 = df.cfg.block - 1;
        var head: [4]u32 = .{ @intCast(p), anchor, @intCast(df.lo), @intCast(drafts.len) };
        var all: [max_block]u32 = @splat(0);
        @memcpy(all[0..drafts.len], drafts);
        const g = df.gpa;
        try d.blocks.appendSlice(g, std.mem.asBytes(&head));
        try d.blocks.appendSlice(g, std.mem.sliceAsBytes(all[0..B1]));
        try d.blocks.appendSlice(g, std.mem.sliceAsBytes(df.heads.cand));
        try d.blocks.appendSlice(g, std.mem.sliceAsBytes(df.heads.unary));
        try d.blocks.appendSlice(g, std.mem.sliceAsBytes(df.heads.gate));
    }

    fn write(d: *Dump) !void {
        var buf: [4096]u8 = undefined;
        for ([_][]const u8{ "taps.f32", "blocks.bin" }, [_][]const u8{ std.mem.sliceAsBytes(d.rows.items), d.blocks.items }) |name, bytes| {
            const path = try std.fmt.bufPrint(&buf, "{s}/{s}", .{ d.dir, name });
            try std.Io.Dir.cwd().writeFile(d.io, .{ .sub_path = path, .data = bytes });
        }
    }

    fn deinit(d: *Dump, g: std.mem.Allocator) void {
        d.rows.deinit(g);
        d.blocks.deinit(g);
    }
};

/// out = x / rms(x) * w (out may be x).
fn rms(x: []const f32, w: []const f32, eps: f32, out: []f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (out, x, w) |*o, v, s| o.* = v * inv * s;
}

/// NeoX rope over a whole head at `pos` (ggml_rope_ext, GGML_ROPE_TYPE_NEOX, n_rot = head).
fn rope(x: []f32, pos: usize, theta: f64) void {
    const half = x.len / 2;
    const lt = @log(theta);
    for (0..half) |i| {
        const ang: f32 = @as(f32, @floatFromInt(pos)) * @as(f32, @floatCast(@exp(-@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(x.len)) * lt)));
        const s = @sin(ang);
        const co = @cos(ang);
        const a = x[i];
        const b = x[i + half];
        x[i] = a * co - b * s;
        x[i + half] = a * s + b * co;
    }
}

/// llama.cpp build_dflash2_conv for one side over the block's rows.
fn conv(c: Config, x: []const f32, dyn: []const f32, base: []const f32, side: usize, out: []f32, accum: bool) void {
    const H = c.hidden;
    const G = c.groups();
    const K = c.conv_k;
    const D = c.dynDim();
    for (0..c.block) |r| for (0..H) |ch| {
        var acc: f32 = 0;
        var t: usize = 0;
        while (t < K and t <= r % c.block) : (t += 1) {
            acc += (base[(side * K + t) * H + ch] + dyn[r * D + side * K * G + t * G + ch / c.conv_group]) * x[(r - t) * H + ch];
        }
        if (accum) out[r * H + ch] += acc else out[r * H + ch] = acc;
    };
}

/// The k best of x, best first (ties: the lower id).
fn topK(x: []const f32, out: []u32) void {
    var n: usize = 0;
    for (x, 0..) |v, j| {
        if (n == out.len and !(v > x[out[n - 1]])) continue;
        var k = if (n < out.len) n else n - 1;
        while (k > 0 and v > x[out[k - 1]]) : (k -= 1) out[k] = out[k - 1];
        out[k] = @intCast(j);
        if (n < out.len) n += 1;
    }
}

/// The GPU side: weights resident, rings and buffers in VRAM, one wait a proposal.
const DevSide = struct {
    gpu: *Gpu,
    k: struct { rms: hal.Func, silu: hal.Func, conv: hal.Func, rope: hal.Func, ring: hal.Func, attn: hal.Func, topk: hal.Func },
    vecs: []Ptr, // per layer: in_norm, post_norm, q_norm, k_norm, base_a, base_f; then hidden_norm, norm
    kr: Ptr,
    vr: Ptr,
    feat: Ptr,
    g: Ptr,
    kc: Ptr,
    vc: Ptr,
    x: Ptr,
    hn: Ptr,
    hc: Ptr,
    ob: Ptr,
    dyn: Ptr,
    q: Ptr,
    kb: Ptr,
    vb: Ptr,
    ao: Ptr,
    gb: Ptr,
    ub: Ptr,
    logits: Ptr,
    out: Ptr, // [B-1][nb][K] vals, [B-1][nb][K] ids, [B-1][rank] gate
    host_out: []f32,
    host_emb: []f32,
    owned: std.ArrayList(Ptr) = .empty,
    const nb = 32; // top-k chunks a row

    fn init(df: *DFlash, gpu: *Gpu) !*DevSide {
        const c = df.cfg;
        const gpa = df.gpa;
        const d = try gpa.create(DevSide);
        d.* = undefined;
        d.gpu = gpu;
        d.owned = .empty;
        d.vecs = &.{};
        d.host_out = &.{};
        d.host_emb = &.{};
        errdefer d.deinit(df);
        const was = gpu.weights;
        gpu.weights = .mtp; // the ledger's account for drafters (mem.zig), as the plan counts it
        defer gpu.weights = was;
        inline for (.{ .{ "rms", "k_group_rms" }, .{ "silu", "k_silu_mul" }, .{ "conv", "k_df_conv" }, .{ "rope", "k_df_rope" }, .{ "ring", "k_df_ring" }, .{ "attn", "k_df_attn" }, .{ "topk", "k_df_topk" } }) |e|
            @field(d.k, e[0]) = try gpu.func(e[1]);
        const bf16 = df.bf16;
        const up = struct {
            fn f(g: *Gpu, m: Mat, b: bool) !void {
                if (b or !Gpu.q8Ok(m)) try g.upload(m) else try g.uploadQ8(m);
            }
        }.f;
        try up(gpu, df.w.fc, bf16);
        try up(gpu, df.w.sel, bf16);
        for (df.w.layers) |*l| for ([_]Mat{ l.q, l.k, l.v, l.o, l.gate, l.up, l.down, l.conv_a, l.conv_f }) |m| try up(gpu, m, bf16);
        const H = c.hidden;
        const L = c.layers;
        d.vecs = try gpa.alloc(Ptr, 6 * L + 2);
        @memset(d.vecs, 0);
        for (df.w.layers, 0..) |*l, i| for ([_][]const f32{ l.in_norm, l.post_norm, l.q_norm, l.k_norm, l.base_a, l.base_f }, 0..) |v, j| {
            d.vecs[6 * i + j] = try d.vec(v);
        };
        d.vecs[6 * L] = try d.vec(df.w.hidden_norm);
        d.vecs[6 * L + 1] = try d.vec(df.w.norm);
        const kvd = c.kvDim();
        const B = c.block;
        const C = @min(DFlash.commit_rows, df.slots);
        d.kr = try d.alloc(L * df.slots * kvd);
        d.vr = try d.alloc(L * df.slots * kvd);
        d.feat = try d.alloc(C * df.taps.width());
        d.g = try d.alloc(C * H);
        d.kc = try d.alloc(C * kvd);
        d.vc = try d.alloc(C * kvd);
        d.x = try d.alloc(B * H);
        d.hn = try d.alloc(B * H);
        d.hc = try d.alloc(B * H);
        d.ob = try d.alloc(B * H);
        d.dyn = try d.alloc(B * c.dynDim());
        d.q = try d.alloc(B * c.qDim());
        d.kb = try d.alloc(B * kvd);
        d.vb = try d.alloc(B * kvd);
        d.ao = try d.alloc(B * c.qDim());
        d.gb = try d.alloc(B * c.inter);
        d.ub = try d.alloc(B * c.inter);
        d.logits = try d.alloc((B - 1) * c.vocab);
        const no = (B - 1) * (2 * nb * c.top_k + c.rank);
        d.out = try d.alloc(no);
        d.host_out = try gpa.alloc(f32, no);
        d.host_emb = try gpa.alloc(f32, B * H);
        return d;
    }

    fn alloc(d: *DevSide, n: usize) !Ptr {
        try d.owned.ensureUnusedCapacity(std.heap.page_allocator, 1);
        const p = try d.gpu.allocFor(.mtp, n);
        d.owned.appendAssumeCapacity(p);
        return p;
    }

    fn vec(d: *DevSide, v: []const f32) !Ptr {
        const p = try d.alloc(v.len);
        try d.gpu.put(p, v);
        return p;
    }

    fn deinit(d: *DevSide, df: *DFlash) void {
        // the matrices' host memory (the mapped file) goes next: forget their VRAM copies
        d.gpu.drop(df.w.fc);
        d.gpu.drop(df.w.sel);
        for (df.w.layers) |*l| for ([_]Mat{ l.q, l.k, l.v, l.o, l.gate, l.up, l.down, l.conv_a, l.conv_f }) |m| d.gpu.drop(m);
        for (d.owned.items) |p| d.gpu.freeDev(p);
        d.owned.deinit(std.heap.page_allocator);
        if (d.vecs.len > 0) df.gpa.free(d.vecs);
        df.gpa.free(d.host_out);
        df.gpa.free(d.host_emb);
        df.gpa.destroy(d);
    }

    fn grid(n: usize) [3]u32 {
        return .{ @intCast((n + 255) / 256), 1, 1 };
    }

    /// out = x / rms(x) * w for rows of `group` floats (out may be x).
    fn norm(d: *DevSide, x: Ptr, w: Ptr, out: Ptr, rows: usize, group: usize, eps: f32) !void {
        var px = x;
        var pw = w;
        var po = out;
        var gr: u32 = @intCast(group);
        var e = eps;
        var one: u32 = 1;
        var p = [_]?*anyopaque{ &px, &pw, &po, &gr, &e, &one };
        try d.gpu.launch(d.k.rms, .{ @intCast(rows), 1, 1 }, .{ if (group >= 128) 128 else 32, 1, 1 }, 0, &p);
    }

    fn ropeRows(d: *DevSide, x: Ptr, rows: usize, heads: usize, hd: usize, stride: usize, pos0: usize, theta: f64) !void {
        var px = x;
        var st: u32 = @intCast(stride);
        var h: u32 = @intCast(hd);
        var p0: u32 = @intCast(pos0);
        var lt: f32 = @floatCast(@log(theta));
        var p = [_]?*anyopaque{ &px, &st, &h, &p0, &lt };
        try d.gpu.launch(d.k.rope, .{ @intCast(rows), @intCast(heads), 1 }, .{ @intCast((hd / 2 + 31) / 32 * 32), 1, 1 }, 0, &p);
    }

    fn convSide(d: *DevSide, c: Config, x: Ptr, base: Ptr, side: u32, out: Ptr, accum: bool) !void {
        var px = x;
        var pd = d.dyn;
        var pb = base;
        var po = out;
        var H: u32 = @intCast(c.hidden);
        var gs: u32 = @intCast(c.conv_group);
        var K: u32 = @intCast(c.conv_k);
        var B: u32 = @intCast(c.block);
        var n: u32 = @intCast(c.block);
        var s = side;
        var ds: u32 = @intCast(c.dynDim());
        var acc: u32 = @intFromBool(accum);
        var p = [_]?*anyopaque{ &px, &pd, &pb, &po, &H, &gs, &K, &B, &n, &s, &ds, &acc };
        try d.gpu.launch(d.k.conv, grid(c.hidden * c.block), .{ 256, 1, 1 }, 0, &p);
    }

    fn begin(d: *DevSide) bool {
        d.gpu.segEnd() catch {};
        const was = d.gpu.graphs_on;
        d.gpu.graphs_on = false; // positions change every call: launched as they come
        return was;
    }

    fn commit(d: *DevSide, df: *DFlash, rows: []const f32, n: usize, pos0: usize) !void {
        const c = df.cfg;
        const gpu = d.gpu;
        const was = d.begin();
        defer gpu.graphs_on = was;
        errdefer gpu.segAbort();
        const H = c.hidden;
        const kvd = c.kvDim();
        const TW = df.taps.width();
        const C = @min(DFlash.commit_rows, df.slots);
        const L = c.layers;
        var done: usize = 0;
        while (done < n) {
            const m = @min(C, n - done);
            const p0 = pos0 + done;
            try gpu.put(d.feat, rows[done * TW ..][0 .. m * TW]);
            try gpu.mmDev(df.w.fc, m, d.feat, d.g);
            try d.norm(d.g, d.vecs[6 * L], d.g, m, H, c.eps);
            for (df.w.layers, 0..) |*l, li| {
                try gpu.mmDevEach(&.{ l.k, l.v }, m, d.g, &.{ d.kc, d.vc });
                try d.norm(d.kc, d.vecs[6 * li + 3], d.kc, m * c.kv_heads, c.head_dim, c.eps);
                try d.ropeRows(d.kc, m, c.kv_heads, c.head_dim, kvd, p0, c.theta);
                for ([_]Ptr{ d.kc, d.vc }, [_]Ptr{ d.kr, d.vr }) |src, ring| {
                    var ps = src;
                    var st: u32 = @intCast(kvd);
                    var pr: Ptr = ring + li * df.slots * kvd * 4;
                    var dd: u32 = @intCast(kvd);
                    var sl: u32 = @intCast(df.slots);
                    var pp: u32 = @intCast(p0);
                    var nn: u32 = @intCast(m);
                    var p = [_]?*anyopaque{ &ps, &st, &pr, &dd, &sl, &pp, &nn };
                    try gpu.launch(d.k.ring, grid(kvd * m), .{ 256, 1, 1 }, 0, &p);
                }
            }
            done += m;
        }
        try gpu.segEnd();
    }

    fn block(d: *DevSide, df: *DFlash, anchor: u32, p: usize) !void {
        const c = df.cfg;
        const gpu = d.gpu;
        const was = d.begin();
        defer gpu.graphs_on = was;
        errdefer gpu.segAbort();
        const B = c.block;
        const H = c.hidden;
        const L = c.layers;
        const kvd = c.kvDim();
        const qd = c.qDim();
        for (0..B) |r| df.embed.row(if (r == 0) anchor else c.mask, d.host_emb[r * H ..][0..H]);
        try gpu.put(d.x, d.host_emb);
        const win = if (c.window > 0) c.window else df.slots;
        // Vulkan k_df_attn keeps a fixed shared tile (smem 0); the CUDA twin stages scores
        // in extern shared memory sized nk_max*4, so only Vulkan may pass 0.
        const nk_max = @min(p - @min(p, df.lo), win) + B;
        const attn_smem: u32 = if (hal.vulkan()) 0 else @intCast(nk_max * 4);
        for (df.w.layers, 0..) |*l, li| {
            const v = d.vecs[6 * li ..][0..6];
            try d.norm(d.x, v[0], d.hn, B, H, c.eps);
            try gpu.mmDev(l.conv_a, B, d.hn, d.dyn);
            try d.convSide(c, d.hn, v[4], 0, d.hc, false);
            try gpu.mmDevEach(&.{ l.q, l.k, l.v }, B, d.hc, &.{ d.q, d.kb, d.vb });
            try d.norm(d.q, v[2], d.q, B * c.heads, c.head_dim, c.eps);
            try d.norm(d.kb, v[3], d.kb, B * c.kv_heads, c.head_dim, c.eps);
            try d.ropeRows(d.q, B, c.heads, c.head_dim, qd, p, c.theta);
            try d.ropeRows(d.kb, B, c.kv_heads, c.head_dim, kvd, p, c.theta);
            {
                var pq = d.q;
                var pkb = d.kb;
                var pvb = d.vb;
                var pkr: Ptr = d.kr + li * df.slots * kvd * 4;
                var pvr: Ptr = d.vr + li * df.slots * kvd * 4;
                var po = d.ao;
                var nh: u32 = @intCast(c.heads);
                var nkv: u32 = @intCast(c.kv_heads);
                var hd: u32 = @intCast(c.head_dim);
                var pp: u32 = @intCast(p);
                var lo: u32 = @intCast(df.lo);
                var sl: u32 = @intCast(df.slots);
                var w: u32 = @intCast(win);
                var bb: u32 = @intCast(B);
                var causal: u32 = @intFromBool(c.causal);
                var scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
                var pa = [_]?*anyopaque{ &pq, &pkb, &pvb, &pkr, &pvr, &po, &nh, &nkv, &hd, &pp, &lo, &sl, &w, &bb, &causal, &scale };
                try gpu.launch(d.k.attn, .{ @intCast(B), @intCast(c.heads), 1 }, .{ @intCast(c.head_dim), 1, 1 }, attn_smem, &pa);
            }
            try gpu.mmDev(l.o, B, d.ao, d.ob);
            try d.convSide(c, d.ob, v[4], 1, d.x, true);
            try d.norm(d.x, v[1], d.hn, B, H, c.eps);
            try gpu.mmDev(l.conv_f, B, d.hn, d.dyn);
            try d.convSide(c, d.hn, v[5], 0, d.hc, false);
            try gpu.mmDevEach(&.{ l.gate, l.up }, B, d.hc, &.{ d.gb, d.ub });
            {
                var pg = d.gb;
                var pu = d.ub;
                var n: u32 = @intCast(B * c.inter);
                var ps = [_]?*anyopaque{ &pg, &pu, &n };
                try gpu.launch(d.k.silu, grid(B * c.inter), .{ 256, 1, 1 }, 0, &ps);
            }
            try gpu.mmDev(l.down, B, d.gb, d.ob);
            try d.convSide(c, d.ob, v[5], 1, d.x, true);
        }
        try d.norm(d.x, d.vecs[6 * L + 1], d.hn, B, H, c.eps);
        const B1 = B - 1;
        const K = c.top_k;
        const rows1: Ptr = d.hn + H * 4;
        try gpu.mmDev(df.lm_head, B1, rows1, d.logits);
        {
            var px = d.logits;
            var V: u32 = @intCast(c.vocab);
            var kk: u32 = @intCast(K);
            var pv = d.out;
            var pi: Ptr = d.out + B1 * nb * K * 4;
            var pt = [_]?*anyopaque{ &px, &V, &kk, &pv, &pi };
            try gpu.launch(d.k.topk, .{ nb, @intCast(B1), 1 }, .{ 256, 1, 1 }, 0, &pt);
        }
        const gate_at = 2 * B1 * nb * K;
        try gpu.mmDev(df.w.sel, B1, rows1, d.out + gate_at * 4);
        try gpu.get(d.host_out, d.out);
        // each row's K best of its nb chunks' K
        const vals = d.host_out[0 .. B1 * nb * K];
        const ids: []const u32 = @ptrCast(d.host_out[B1 * nb * K ..][0 .. B1 * nb * K]);
        for (0..B1) |s| {
            var best: [max_top_k]u32 = undefined; // indices into the row's nb * K
            const rv = vals[s * nb * K ..][0 .. nb * K];
            const ri = ids[s * nb * K ..][0 .. nb * K];
            var n: usize = 0;
            for (rv, ri, 0..) |val, id, j| {
                if (id == 0xffffffff) continue;
                const better = struct {
                    fn f(v1: f32, ia: u32, v2: f32, ib: u32) bool {
                        return v1 > v2 or (v1 == v2 and ia < ib);
                    }
                }.f;
                if (n == K and !better(val, id, rv[best[n - 1]], ri[best[n - 1]])) continue;
                var k = if (n < K) n else n - 1;
                while (k > 0 and better(val, id, rv[best[k - 1]], ri[best[k - 1]])) : (k -= 1) best[k] = best[k - 1];
                best[k] = @intCast(j);
                if (n < K) n += 1;
            }
            if (n < K) return error.DFlashTopK;
            for (0..K) |k| {
                df.heads.cand[s * K + k] = ri[best[k]];
                df.heads.unary[s * K + k] = rv[best[k]];
            }
        }
        @memcpy(df.heads.gate, d.host_out[gate_at..][0 .. B1 * c.rank]);
    }
};

// ---- tests: a tiny random drafter over the tiny target ----

const testing = std.testing;

/// config.json of a tiny DFlash2 drafter for a target of `hidden` and `vocab`.
pub fn tinyConfig(a: std.mem.Allocator, hidden: usize, vocab: usize, targets: []const usize) ![]const u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    try w.writer.print(
        \\{{"hidden_size":{d},"intermediate_size":40,"num_hidden_layers":2,"num_attention_heads":4,
        \\"num_key_value_heads":2,"head_dim":32,"vocab_size":{d},"rms_norm_eps":1e-6,
        \\"rope_parameters":{{"rope_theta":10000000,"partial_rotary_factor":1.0}},
        \\"sliding_window":6,"use_sliding_window":true,"is_causal":true,
        \\"dflash_config":{{"block_size":5,"target_layer_ids":
    , .{ hidden, vocab });
    try std.json.Stringify.value(targets, .{}, &w.writer);
    try w.writer.print(
        \\,"mask_token_id":{d},"conv_kernel_size":2,"conv_group_size":16,"selector_rank":8,"selector_top_k":4}}}}
    , .{vocab - 3});
    return w.written();
}

/// The tiny drafter's tensors as a safetensors file (BF16, seeded).
pub fn tinyFile(a: std.mem.Allocator, c: Config) ![]const u8 {
    const H = c.hidden;
    var names: std.ArrayList(struct { []const u8, [3]usize, usize, f32 }) = .empty;
    const add = struct {
        fn f(l: *std.ArrayList(struct { []const u8, [3]usize, usize, f32 }), al: std.mem.Allocator, name: []const u8, shape: []const usize, scale: f32) !void {
            var s: [3]usize = .{ 0, 0, 0 };
            @memcpy(s[0..shape.len], shape);
            try l.append(al, .{ name, s, shape.len, scale });
        }
    }.f;
    try add(&names, a, "fc.weight", &.{ H, c.targets.len * H }, 0.3);
    try add(&names, a, "hidden_norm.weight", &.{H}, -1);
    try add(&names, a, "norm.weight", &.{H}, -1);
    try add(&names, a, "candidate_selector.hidden_projection.weight", &.{ c.rank, H }, 0.5);
    try add(&names, a, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank }, 1);
    try add(&names, a, "candidate_selector.successor_codebook", &.{ c.vocab, c.rank }, 1);
    for (0..c.layers) |i| {
        const P = struct {
            fn f(al: std.mem.Allocator, li: usize, s: []const u8) ![]const u8 {
                return std.fmt.allocPrint(al, "layers.{d}.{s}", .{ li, s });
            }
        }.f;
        try add(&names, a, try P(a, i, "input_layernorm.weight"), &.{H}, -1);
        try add(&names, a, try P(a, i, "post_attention_layernorm.weight"), &.{H}, -1);
        try add(&names, a, try P(a, i, "self_attn.q_norm.weight"), &.{c.head_dim}, -1);
        try add(&names, a, try P(a, i, "self_attn.k_norm.weight"), &.{c.head_dim}, -1);
        try add(&names, a, try P(a, i, "self_attn.q_proj.weight"), &.{ c.qDim(), H }, 0.3);
        try add(&names, a, try P(a, i, "self_attn.k_proj.weight"), &.{ c.kvDim(), H }, 0.3);
        try add(&names, a, try P(a, i, "self_attn.v_proj.weight"), &.{ c.kvDim(), H }, 0.3);
        try add(&names, a, try P(a, i, "self_attn.o_proj.weight"), &.{ H, c.qDim() }, 0.2);
        try add(&names, a, try P(a, i, "mlp.gate_proj.weight"), &.{ c.inter, H }, 0.3);
        try add(&names, a, try P(a, i, "mlp.up_proj.weight"), &.{ c.inter, H }, 0.3);
        try add(&names, a, try P(a, i, "mlp.down_proj.weight"), &.{ H, c.inter }, 0.2);
        try add(&names, a, try P(a, i, "attention_conv.kernel_projection.weight"), &.{ c.dynDim(), H }, 0.1);
        try add(&names, a, try P(a, i, "mlp_conv.kernel_projection.weight"), &.{ c.dynDim(), H }, 0.1);
        try add(&names, a, try P(a, i, "attention_conv.base_kernel"), &.{ 2, c.conv_k, H }, 0.6);
        try add(&names, a, try P(a, i, "mlp_conv.base_kernel"), &.{ 2, c.conv_k, H }, 0.6);
    }
    var header: std.Io.Writer.Allocating = .init(a);
    const w = &header.writer;
    try w.writeByte('{');
    var payload: usize = 0;
    for (names.items, 0..) |e, i| {
        var size: usize = 2;
        for (e[1][0..e[2]]) |dim| size *= dim;
        if (i != 0) try w.writeByte(',');
        try w.print("\"{s}\":{{\"dtype\":\"BF16\",\"shape\":", .{e[0]});
        try std.json.Stringify.value(e[1][0..e[2]], .{}, w);
        try w.print(",\"data_offsets\":[{d},{d}]}}", .{ payload, payload + size });
        payload += size;
    }
    try w.writeByte('}');
    const hl = std.mem.alignForward(usize, header.written().len, 8);
    const file = try a.alloc(u8, 8 + hl + payload);
    std.mem.writeInt(u64, file[0..8], hl, .little);
    @memset(file[8..][0..hl], ' ');
    @memcpy(file[8..][0..header.written().len], header.written());
    var prng = std.Random.DefaultPrng.init(2602);
    const rng = prng.random();
    var off = 8 + hl;
    for (names.items) |e| {
        var count: usize = 1;
        for (e[1][0..e[2]]) |dim| count *= dim;
        for (0..count) |_| {
            // norms near 1 (scale < 0), the rest uniform in +-scale
            const v = if (e[3] < 0) 1 + (rng.float(f32) - 0.5) * 0.2 else (rng.float(f32) - 0.5) * 2 * e[3];
            std.mem.writeInt(u16, file[off..][0..2], @import("../pack/safetensors.zig").f32ToBf16(v), .little);
            off += 2;
        }
    }
    return file;
}

test "DFlash2 config: the checkpoint's fields" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const c = try parseConfig(arena.allocator(), try tinyConfig(arena.allocator(), 48, 320, &.{ 1, 3 }));
    try testing.expectEqual(@as(usize, 5), c.block);
    try testing.expectEqual(@as(usize, 6), c.window);
    try testing.expect(c.causal);
    try testing.expectEqual(@as(usize, 2 * 2 * 3), c.dynDim());
    try testing.expectEqualSlices(usize, &.{ 1, 3 }, c.targets);
    try testing.expectEqual(@as(f64, 1e7), c.theta);
}

/// config.json fields of the tiny drafter, with the ones the tests below break.
fn badConfig(a: std.mem.Allocator, heads: usize, kv_heads: usize, hidden: usize, vocab: usize, top_k: usize, targets: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a,
        \\{{"hidden_size":{d},"intermediate_size":40,"num_hidden_layers":2,"num_attention_heads":{d},
        \\"num_key_value_heads":{d},"vocab_size":{d},"sliding_window":6,"use_sliding_window":true,
        \\"dflash_config":{{"block_size":5,"target_layer_ids":{s},"mask_token_id":1,
        \\"conv_kernel_size":2,"conv_group_size":16,"selector_rank":8,"selector_top_k":{d}}}}}
    , .{ hidden, heads, kv_heads, vocab, targets, top_k });
}

test "DFlash2 config: sizes that would divide by zero, repeated taps and a top-k wider than the vocab are refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // the base: head_dim 128 / 4 heads = 32
    _ = try parseConfig(a, try badConfig(a, 4, 2, 128, 320, 4, "[1,3]"));
    try testing.expectError(error.UnsupportedDFlash, parseConfig(a, try badConfig(a, 4, 0, 128, 320, 4, "[1,3]"))); // kv heads 0: heads % 0
    try testing.expectError(error.UnsupportedDFlash, parseConfig(a, try badConfig(a, 0, 0, 128, 320, 4, "[1,3]"))); // heads 0: hidden / 0
    try testing.expectError(error.UnsupportedDFlash, parseConfig(a, try badConfig(a, 256, 256, 128, 320, 4, "[1,3]"))); // head_dim 128 / 256 = 0
    try testing.expectError(error.UnsupportedDFlash, parseConfig(a, try badConfig(a, 4, 2, 128, 320, 4, "[1,3,1]"))); // tap of layer 2 twice
    try testing.expectError(error.UnsupportedDFlash, parseConfig(a, try badConfig(a, 4, 2, 128, 3, 4, "[1,3]"))); // 4 best of 3 ids
}

test "topK: best first, ties to the lower id" {
    var ids: [3]u32 = undefined;
    topK(&.{ 1, 5, 3, 5, 0, 4 }, &ids);
    try testing.expectEqualSlices(u32, &.{ 1, 3, 5 }, &ids);
}

test "conv: taps restart at each block" {
    const c: Config = .{ .hidden = 2, .inter = 1, .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 2, .vocab = 4, .eps = 1e-6, .theta = 1e4, .block = 2, .mask = 0, .conv_k = 2, .conv_group = 2, .rank = 1, .top_k = 1, .window = 0, .causal = true, .targets = &.{0} };
    // base [side][tap][H], dyn rows [side][tap][group]
    const base = [_]f32{ 1, 1, 0.5, 0.5, 0, 0, 0, 0 };
    const dyn = [_]f32{ 0, 1, 0, 0, 0, 1, 0, 0 };
    const x = [_]f32{ 1, 2, 3, 4 };
    var out: [4]f32 = undefined;
    conv(c, &x, &dyn, &base, 0, &out, false);
    // row 0: tap 0 only; row 1: (1 + 0) * x1 + (0.5 + 1) * x0
    try testing.expectEqualSlices(f32, &.{ 1, 2, 3 + 1.5, 4 + 3 }, &out);
}
