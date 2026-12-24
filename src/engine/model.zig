const std = @import("std");
const config = @import("config.zig");
const mat = @import("mat.zig");
const checkpoint = @import("checkpoint.zig");
const hyper = @import("hyper.zig");
const ple = @import("ple.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");

const moe = @import("moe.zig");
pub const moe_mod = moe; // moe.zig itself (routeBiased, ZINC_ROUTE_BIAS)
const state = @import("state.zig");
const prefill_zig = @import("prefill.zig");

/// Generation scratch with token IDs in ascending order for sampling ties.
pub const RestrictedOutput = struct {
    ids: []const u32,
    logits: []f32,

    pub fn init(alloc: std.mem.Allocator, ids: []const u32) !RestrictedOutput {
        return .{ .ids = ids, .logits = try alloc.alloc(f32, ids.len) };
    }
};

pub const Config = config.Config;
pub const Error = config.Error;
pub const LayerKind = config.LayerKind;
pub const Checkpoint = checkpoint.Checkpoint;
pub const State = state.State;
pub const DecodeProfile = state.DecodeProfile;
pub const Mtp = @import("mtp.zig").Mtp;
pub const draft_vocab = @import("draft_vocab.zig");
pub const mtp_x = @import("mtp_x.zig");
pub const ple_vram = @import("ple_vram.zig");
pub const lowrank_head = @import("lowrank_head.zig");
pub const vision = @import("vision.zig");
pub const vision_lazy = @import("vision_lazy.zig");
pub const image = @import("image.zig");
pub const vision_input = @import("vision_input.zig");
pub const vision_rand = @import("vision_rand.zig");
pub const vision_gpu = @import("vision_gpu.zig");
pub const Trace = state.Trace;
pub const Hook = state.Hook;
pub const LayerHook = state.LayerHook;
pub const Pool = @import("pool.zig").Pool;
pub const spec = @import("spec.zig");
pub const dflash = @import("dflash.zig");
pub const drafter = @import("drafter.zig");
pub const spec_mix = @import("spec_mix.zig");
pub const taps = @import("taps.zig");
pub const Session = @import("session.zig").Session;
pub const Gpu = @import("gpu.zig").Gpu;
pub const offload = @import("offload.zig");
pub const gpu_prec = @import("gpu_prec.zig");
pub const descr = @import("descr.zig");
pub const placement = @import("placement.zig");
pub const ram_budget = @import("ram_budget.zig");
pub const placement_mac = @import("placement_mac.zig");
pub const kv_room = @import("kv_room.zig");
pub const gen_limit = @import("gen_limit.zig");
pub const qmat = @import("qmat.zig");
pub const quantize = @import("quantize.zig");
pub const xfile = @import("xfile.zig");
pub const xwrite = @import("xwrite.zig");
pub const kld = @import("kld.zig");
pub const bpx = @import("bpx.zig");
pub const rot = @import("rot.zig");
pub const devstep = @import("devstep.zig");
pub const xadapt = @import("xadapt.zig");
pub const xcache = @import("xcache.zig");
pub const ttft = @import("ttft.zig");
const filemap = @import("filemap.zig");
pub const calib = @import("calib.zig");
pub const gptq_layer = @import("gptq_layer.zig");
pub const xerr = @import("xerr.zig");
pub const xalloc = @import("xalloc.zig");
pub const gptq_probe = @import("gptq_probe.zig");
pub const xtune_probe = @import("xtune_probe.zig");
pub const testdata = @import("testdata.zig");
pub const qch_mod = @import("qch.zig");
pub const diag = @import("diag.zig");
pub const startup = @import("startup.zig");
pub const trunk_cache = @import("trunk_cache.zig");
pub const warm = @import("warm.zig");
pub const xtier = @import("xtier.zig");
pub const xtier3 = @import("xtier3.zig");
pub const willneed = @import("willneed.zig");
pub const pf_warm = @import("pf_warm.zig");
const Mat = mat.Mat;
const matvec = mat.matvec;
const Hyper = hyper.Hyper;
const Gdn = gdn.Gdn;
const Attn = attn.Attn;
const Moe = moe.Moe;
const Ple = ple.Ple;
const rowq = @import("../quant/rowq.zig");

pub const Layer = struct {
    kind: LayerKind,
    attn_hc: Hyper,
    mlp_hc: Hyper,
    gdn: ?Gdn = null,
    attn: ?Attn = null,
    moe: Moe,
    ple: ?Ple = null,
};

pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    cfg: Config,
    embed: Mat,
    lm_head: Mat,
    mixer: Hyper,
    layers: []Layer,
    inv_freq: []const f32, // [rotary_dim / 2]
    /// From a ZIR package: its verified experts fingerprint. The BF16 routed experts are
    /// then absent (empty `gate_up`/`down`) and the Q4ZB experts must be attached.
    experts_fp: ?u64 = null,
    /// The correction head beside the experts file (qch.zig), applied before lm_head.
    qch: ?qch_mod.Qch = null,

    pub fn init(gpa: std.mem.Allocator, ckpt: *const Checkpoint, config_json: []const u8) !Model {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const c = try Config.parse(a, config_json);

        return initWeights(&arena, ckpt, c, "model.language_model.", null);
    }

    pub fn initMtp(gpa: std.mem.Allocator, ckpt: *const Checkpoint, base: *const Model) !Model {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        var c = base.cfg;
        c.layer_kinds = &.{.indexed_attention};
        c.ple_layer_ids = &.{};
        return initWeights(&arena, ckpt, c, "mtp.", base);
    }

    fn initWeights(arena: *std.heap.ArenaAllocator, ckpt: *const Checkpoint, c: Config, prefix: []const u8, base: ?*const Model) !Model {
        const a = arena.allocator();
        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        var nb: [192]u8 = undefined;

        const L = struct {
            ckpt: *const Checkpoint,
            a: std.mem.Allocator,
            buf: *[192]u8,
            prefix: []const u8 = "",

            fn name(s: @This(), suffix: []const u8) []const u8 {
                return std.fmt.bufPrint(s.buf, "{s}{s}", .{ s.prefix, suffix }) catch unreachable;
            }
            fn mat(s: @This(), suffix: []const u8, shape: []const usize) !Mat {
                return s.ckpt.mat(s.name(suffix), shape);
            }
            /// Routed experts; a package has none in BF16 (Q4ZB instead): an empty matrix.
            fn experts(s: @This(), suffix: []const u8, shape: []const usize) !Mat {
                if (s.ckpt.experts != null and s.ckpt.get(s.name(suffix)) == null)
                    return .{ .enc = .bf16, .rows = 0, .cols = shape[shape.len - 1], .data = &.{} };
                return s.mat(suffix, shape);
            }
            fn vec(s: @This(), suffix: []const u8, shape: []const usize) ![]f32 {
                return s.ckpt.vecF32(s.a, s.name(suffix), shape);
            }
            fn norm1p(s: @This(), suffix: []const u8, n: usize) ![]f32 {
                const w = try s.vec(suffix, &.{n});
                for (w) |*v| v.* += 1.0;
                return w;
            }
            fn hyper(s: @This(), comptime sub: []const u8, cc: *const Config, combine: bool) !Hyper {
                const h4 = cc.hidden_size * cc.hc_count;
                return .{
                    .norm1p = try s.norm1p(sub ++ "hc_norm.weight", h4),
                    .down = try s.mat(sub ++ "input_mix_weight_down.weight", &.{ cc.hc_lowrank, h4 }),
                    .up = try s.mat(sub ++ "input_mix_weight_up.weight", &.{ h4, cc.hc_lowrank }),
                    .inject = if (combine) try s.mat(sub ++ "block_inject_weight.weight", &.{ cc.hc_count, h4 }) else null,
                };
            }
        };
        var ld: L = .{ .ckpt = ckpt, .a = a, .buf = &nb, .prefix = prefix };

        const embed = if (base) |m| m.embed else try ld.mat("embed_tokens.weight", &.{ c.vocab_size, H });
        if (base == null) embed.randomAccess();
        const mixer = try ld.hyper("hyper_connection_mixer.", &c, false);
        const lm_head = if (base) |m| m.lm_head else try ckpt.mat("lm_head.weight", &.{ c.vocab_size, H });

        const key_dim = c.num_k_heads * c.k_head_dim;
        const value_dim = c.num_v_heads * c.v_head_dim;
        const conv_dim = 2 * key_dim + value_dim;
        const q_dim = c.num_heads * c.head_dim;
        const kv_dim = c.num_kv_heads * c.head_dim;

        const layers = try a.alloc(Layer, c.numLayers());
        var pbuf: [64]u8 = undefined;
        for (layers, 0..) |*layer, li| {
            ld.prefix = try std.fmt.bufPrint(&pbuf, "{s}layers.{d}.", .{ prefix, li });
            layer.* = .{
                .kind = c.layer_kinds[li],
                .attn_hc = try ld.hyper("attn_hyper_connection.", &c, true),
                .mlp_hc = try ld.hyper("mlp_hyper_connection.", &c, true),
                .moe = .{
                    .router = try ld.mat("mlp.gate.weight", &.{ c.num_experts, H }),
                    .gate_up = try ld.experts("mlp.experts.gate_up_proj", &.{ c.num_experts, 2 * c.moe_inter, H }),
                    .down = try ld.experts("mlp.experts.down_proj", &.{ c.num_experts, H, c.moe_inter }),
                    .sh_gate = try ld.mat("mlp.shared_expert.gate_proj.weight", &.{ c.shared_inter, H }),
                    .sh_up = try ld.mat("mlp.shared_expert.up_proj.weight", &.{ c.shared_inter, H }),
                    .sh_down = try ld.mat("mlp.shared_expert.down_proj.weight", &.{ H, c.shared_inter }),
                    .sh_scale = try ld.mat("mlp.shared_expert_gate.weight", &.{ 1, H }),
                },
            };
            switch (layer.kind) {
                .linear_attention => {
                    const a_log = try ld.vec("linear_attn.A_log", &.{c.num_v_heads});
                    for (a_log) |*v| v.* = @exp(v.*);
                    layer.gdn = .{
                        .qkv = try ld.mat("linear_attn.in_proj_qkv.weight", &.{ conv_dim, H }),
                        .z = try ld.mat("linear_attn.in_proj_z.weight", &.{ value_dim, H }),
                        .a = try ld.mat("linear_attn.in_proj_a.weight", &.{ c.num_v_heads, H }),
                        .b = try ld.mat("linear_attn.in_proj_b.weight", &.{ c.num_v_heads, H }),
                        .out = try ld.mat("linear_attn.out_proj.weight", &.{ H, value_dim }),
                        .conv = try ld.vec("linear_attn.conv1d.weight", &.{ conv_dim, 1, c.conv_kernel }),
                        .a_exp = a_log,
                        .dt_bias = try ld.vec("linear_attn.dt_bias", &.{c.num_v_heads}),
                        .norm = try ld.vec("linear_attn.norm.weight", &.{c.v_head_dim}),
                    };
                },
                .indexed_attention => {
                    const D = c.idx_head_dim;
                    layer.attn = .{
                        .q = try ld.mat("self_attn.q_proj.weight", &.{ 2 * q_dim, H }),
                        .k = try ld.mat("self_attn.k_proj.weight", &.{ kv_dim, H }),
                        .v = try ld.mat("self_attn.v_proj.weight", &.{ kv_dim, H }),
                        .o = try ld.mat("self_attn.o_proj.weight", &.{ H, q_dim }),
                        .q_norm1p = try ld.norm1p("self_attn.q_norm.weight", c.head_dim),
                        .k_norm1p = try ld.norm1p("self_attn.k_norm.weight", c.head_dim),
                        .idx = try ld.mat("self_attn.indexer.index_qk_proj.weight", &.{ (c.idx_heads + 1) * D, H }),
                        .idx_q1p = try ld.norm1p("self_attn.indexer.q_layernorm.weight", D),
                        .idx_k1p = try ld.norm1p("self_attn.indexer.k_layernorm.weight", D),
                    };
                },
            }
            if (c.pleIndex(li)) |_| {
                const n_heads = (c.ngram_size - 1) * c.heads_per_ngram;
                const row_dim = c.ple_embed_dim / n_heads;
                const sizes = try ckpt.vecU64(a, ld.name("ple.ple_embedding.ngram_heads_vocab_sizes"), n_heads);
                const offs = try ckpt.vecU64(a, ld.name("ple.ple_embedding.ngram_heads_offsets"), n_heads);
                const mult = try ckpt.vecU64(a, ld.name("ple.ple_embedding.layer_multipliers"), c.ngram_size);
                for (mult) |m| {
                    if (std.math.mul(u64, m, c.vocab_size) catch null) |p| {
                        if (p >> 63 != 0) return checkpoint.Error.InvalidCheckpoint;
                    } else return checkpoint.Error.InvalidCheckpoint;
                }

                var shards: std.ArrayList(Mat) = .empty;
                var tables: std.ArrayList(rowq.Table) = .empty; // a package's q8g128/q4g32 rows
                var rows_per_shard: usize = 0;
                while (true) {
                    const n = shards.items.len + tables.items.len;
                    var sb: [64]u8 = undefined;
                    const sub = try std.fmt.bufPrint(&sb, "ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{n});
                    const rows = if (try ple.findTable(&ckpt.files, ld.name(sub), row_dim)) |t| blk: {
                        if (shards.items.len != 0) return checkpoint.Error.ShapeMismatch; // not mixed
                        try tables.append(a, t);
                        break :blk t.rows;
                    } else blk: {
                        const t = ckpt.get(ld.name(sub)) orelse break;
                        if (t.shape.len != 2 or t.shape[1] != row_dim or tables.items.len != 0) return checkpoint.Error.ShapeMismatch;
                        try shards.append(a, try ld.mat(sub, t.shape));
                        break :blk t.shape[0];
                    };
                    if (n == 0) rows_per_shard = rows;
                    if (rows != rows_per_shard) return checkpoint.Error.ShapeMismatch;
                }
                const n_shards = shards.items.len + tables.items.len;
                if (n_shards == 0) {
                    diag.set("checkpoint has no n-gram embedding shards for layer {d}", .{li});
                    return checkpoint.Error.MissingTensor;
                }
                for (shards.items) |sh| {
                    sh.randomAccess();
                    filemap.droppable(sh.data);
                }
                for (tables.items) |t| {
                    t.randomAccess();
                    filemap.droppable(t.data);
                }
                // a package's BF16 hot rows (zir/hot.zig): the marked rows point into them
                if (ckpt.get(ld.name("ple.ple_embedding.ngram_embedding.hot_rows"))) |h| {
                    const ids = ckpt.get(ld.name("ple.ple_embedding.ngram_embedding.hot_ids")) orelse return checkpoint.Error.MissingTensor;
                    if (tables.items.len == 0 or h.dtype != .bf16 or h.shape.len != 2 or h.shape[1] != row_dim or ids.shape.len != 1 or ids.shape[0] != h.shape[0])
                        return checkpoint.Error.ShapeMismatch;
                    for (tables.items) |*t| {
                        t.hot = h.data;
                        t.hot_id = @import("ple_hot.zig").hashBytes(ids.data);
                    }
                }
                const total_rows = rows_per_shard * n_shards;
                if (!pleHeadsOk(sizes, offs, total_rows)) return checkpoint.Error.ShapeMismatch;

                layer.ple = .{
                    .shards = shards.items,
                    .tables = tables.items,
                    .rows_per_shard = rows_per_shard,
                    .row_dim = row_dim,
                    .n_heads = n_heads,
                    .mult = mult,
                    .sizes = sizes,
                    .offs = offs,
                    .key = try ld.mat("ple.key_proj.weight", &.{ H4, c.ple_embed_dim }),
                    .value = try ld.mat("ple.value_proj.weight", &.{ H, c.ple_embed_dim }),
                    .key1p = try ld.norm1p("ple.norm_key.weight", H4),
                    .query1p = try ld.norm1p("ple.norm_query.weight", H4),
                    .conv1p = try ld.norm1p("ple.norm_conv.weight", H4),
                    .conv = try ld.vec("ple.conv1d.weight", &.{ H4, 1, c.ple_conv_kernel }),
                    .kernel = c.ple_conv_kernel,
                    .dilation = c.ngram_size,
                };
            }
        }

        const inv_freq = try a.alloc(f32, c.rotary_dim / 2);
        for (inv_freq, 0..) |*f, i| {
            const e = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(c.rotary_dim));
            f.* = 1.0 / std.math.pow(f32, @floatCast(c.rope_theta), e);
        }

        return .{
            .arena = arena.*,
            .cfg = c,
            .embed = embed,
            .lm_head = lm_head,
            .mixer = mixer,
            .layers = layers,
            .inv_freq = inv_freq,
            .experts_fp = if (base == null and ckpt.experts != null) ckpt.experts.?.fingerprint else null,
        };
    }

    /// Start reading in everything that every token touches (all but experts and the n-gram table),
    /// except what is already in VRAM.
    pub fn preload(self: *const Model, gpu: ?*const Gpu) void {
        const need = struct {
            fn f(g: ?*const Gpu, ms: []const Mat) void {
                for (ms) |m| if (g == null or g.?.find(m) == null) m.willNeed();
            }
        }.f;
        need(gpu, &.{ self.lm_head, self.mixer.down, self.mixer.up });
        for (self.layers) |*l| {
            for ([_]*const Hyper{ &l.attn_hc, &l.mlp_hc }) |h| need(gpu, &.{ h.down, h.up, h.inject.? });
            if (l.gdn) |g| need(gpu, &.{ g.qkv, g.z, g.a, g.b, g.out });
            if (l.attn) |a| need(gpu, &.{ a.q, a.k, a.v, a.o, a.idx });
            if (l.ple) |p| need(gpu, &.{ p.key, p.value });
            need(gpu, &.{ l.moe.router, l.moe.sh_gate, l.moe.sh_up, l.moe.sh_down, l.moe.sh_scale });
        }
    }

    pub fn deinit(self: *Model) void {
        for (self.layers) |*l| if (l.ple) |*p| ple.release(p); // threads read the mappings
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn step(self: *const Model, st: *State, token: u32, want_logits: bool) !?[]const f32 {
        return self.stepWithOutput(st, token, want_logits, null);
    }

    pub fn stepWithOutput(self: *const Model, st: *State, token: u32, want_logits: bool, output: ?RestrictedOutput) !?[]const f32 {
        if (st.dev) |d| {
            if (st.trace == null) {
                const start = st.decodeNow();
                const profile = st.decode_profile;
                st.decode_profile = null;
                defer {
                    st.decode_profile = profile;
                    st.timeDecode(.device, start);
                }
                if (profile) |timing| timing.device_calls += 1;
                return d.step(self, st, token, want_logits, output);
            }
        }
        const c = &self.cfg;
        const H = c.hidden_size;
        if (token >= c.vocab_size) return Error.TokenOutOfRange;

        st.embed(self.embed, token, st.pos, st.x[0..H]);
        for (0..c.hc_count) |s| @memcpy(st.streams[s * H ..][0..H], st.x[0..H]);
        return self.stepFromStreams(st, token, want_logits, output);
    }

    /// One greedy decode step on the GPU trunk: the argmax token only (Dev.stepArgmax);
    /// null without a trunk (or tracing, which bypasses it), so the caller falls back
    /// to the full-logits step. st.logits is not filled on the device path.
    pub fn stepArgmax(self: *const Model, st: *State, token: u32) !?u32 {
        if (st.trace != null) return null;
        const d = st.dev orelse return null;
        const start = st.decodeNow();
        const profile = st.decode_profile;
        st.decode_profile = null;
        defer {
            st.decode_profile = profile;
            st.timeDecode(.device, start);
        }
        if (profile) |timing| timing.device_calls += 1;
        return try d.stepArgmax(self, st, token);
    }

    /// Run the decoder and output mixer with input HC streams already in st.streams.
    pub fn stepFromStreams(self: *const Model, st: *State, token: u32, want_logits: bool, output: ?RestrictedOutput) !?[]const f32 {
        const c = &self.cfg;
        const H = c.hidden_size;
        if (st.decode_profile) |profile| profile.host_calls += 1;
        st.ropeAt(st.pos3(st.pos), st.cos, st.sin);

        // the n-gram rows depend only on the tokens: start reading them before layer 0
        for (self.layers, st.layers) |*layer, *ls| {
            if (layer.ple) |*p| ple.prefetch(c, p, &ls.ple.?, token);
        }
        const now = @import("gpu.zig").Gpu.now;
        const sp = &st.step_prof;
        for (self.layers, st.layers, 0..) |*layer, *ls, li| {
            var t = now();
            var phase_start = st.decodeNow();
            if (layer.ple) |*p| ple.step(c, st, p, &ls.ple.?, token);
            var u = now();
            sp.ple += u - t;
            st.timeDecode(.ple, phase_start);

            phase_start = st.decodeNow();
            hyper.pre(c, st, &layer.attn_hc, st.x[0..H], st.inj);
            if (st.taps) |tp| {
                try tp.ensure(1);
                tp.put(li, 0, st.x[0..H], st.streams);
            }
            t = now();
            sp.hyper += t - u;
            st.timeDecode(.hyper, phase_start);
            phase_start = st.decodeNow();
            switch (layer.kind) {
                .linear_attention => {
                    gdn.step(c, st, &layer.gdn.?, &ls.gdn.?, st.x[0..H], st.y[0..H]);
                    st.timeDecode(.gdn, phase_start);
                },
                .indexed_attention => {
                    try attn.step(c, st, &layer.attn.?, &ls.attn.?, li, st.x[0..H], st.y[0..H]);
                    st.timeDecode(.attn, phase_start);
                },
            }
            phase_start = st.decodeNow();
            hyper.inject(st.streams, st.y[0..H], st.inj);
            u = now();
            sp.mixer += u - t;
            st.timeDecode(.hyper, phase_start);

            phase_start = st.decodeNow();
            hyper.pre(c, st, &layer.mlp_hc, st.x[0..H], st.inj);
            t = now();
            sp.hyper += t - u;
            st.timeDecode(.hyper, phase_start);
            moe.step(c, st, &layer.moe, li, st.x[0..H], st.y[0..H]);
            const post_moe = st.decodeNow();
            hyper.inject(st.streams, st.y[0..H], st.inj);
            sp.moe += now() - t;
            st.timeDecode(.hyper, post_moe);

            if (st.layer_hook) |h| h.f(h.ctx, li, st.streams);
            if (st.trace) |tr| {
                if (tr.hidden) |h| @memcpy(h[li * st.streams.len ..][0..st.streams.len], st.streams);
            }
        }

        hyper.pre(c, st, &self.mixer, st.x[0..H], null);
        st.pos += 1;
        if (!want_logits) return null;
        return self.headLogits(st, output);
    }

    /// Logits from st.x: all of them, or only `output`'s allowed ids. Public for an
    /// exact-retry reuse (session.zig: the state already holds the whole prompt).
    pub fn headLogits(self: *const Model, st: *State, output: ?RestrictedOutput) []const f32 {
        const start = st.decodeNow();
        defer st.timeDecode(.head, start);
        const H = self.cfg.hidden_size;
        // correct a copy in st.y, never st.x: a snapshot saved after this head read
        // (Session.endPrompt) would otherwise hold the corrected x and a restored
        // exact retry would apply the correction a second time
        var x = st.x[0..H];
        if (self.qch) |*q| {
            if (qch_mod.enabled()) {
                @memcpy(st.y[0..H], st.x[0..H]);
                q.applyOne(st.y[0..H]);
                x = st.y[0..H];
            }
        }
        if (output) |o| {
            if (st.gpu != null) {
                // The GPU projects all rows. Keep only the allowed logits for sampling.
                st.matvec(self.lm_head, x, st.logits);
                for (o.ids, o.logits) |id, *logit| logit.* = st.logits[id];
            } else if (st.pool) |pool| {
                pool.matvecGather(self.lm_head, x, o.ids, o.logits);
            } else mat.matvecGather(self.lm_head, x, o.ids, o.logits);
            return o.logits;
        }
        const lg = st.logits[0..self.lm_head.rows]; // an MTP head's draft vocabulary: fewer
        st.matvec(self.lm_head, x, lg);
        return lg;
    }

    /// Feed `tokens` as `step` would, but a chunk at a time, layer by layer (prefill.zig).
    pub fn prefill(self: *const Model, st: *State, tokens: []const u32, want_logits: bool, output: ?RestrictedOutput) !?[]const f32 {
        return self.prefillFed(st, tokens, want_logits, output, null);
    }

    /// prefill that hands each chunk's final HC streams to `sink` (an MTP drafter's).
    pub fn prefillFed(self: *const Model, st: *State, tokens: []const u32, want_logits: bool, output: ?RestrictedOutput, sink: ?prefill_zig.Sink) !?[]const f32 {
        if (tokens.len == 0) return null;
        if (st.trace != null or tokens.len == 1) {
            ttft.note(0, 0, 0, "steps");
            var out: ?[]const f32 = null;
            for (tokens, 0..) |*t, i| {
                out = try self.stepWithOutput(st, t.*, want_logits and i + 1 == tokens.len, output);
                if (sink) |s| s.put(t[0..1], st.streams);
            }
            return out;
        }
        for (tokens) |t| if (t >= self.cfg.vocab_size) return Error.TokenOutOfRange;
        try prefill_zig.run(self, st, tokens, @max(1, st.prefill_chunk), null, null, sink);
        if (!want_logits) return null;
        const t0 = ttft.now();
        defer ttft.add(.head, t0);
        return self.headLogits(st, output);
    }

    /// One chunk, with an optional full vocabulary row for each input token.
    /// A null output replays the chunk without running the vocabulary head.
    pub fn decodeBatch(self: *const Model, st: *State, tokens: []const u32, logits: ?[]f32) !void {
        return self.decodeBatchStreams(st, tokens, logits, null);
    }

    /// decodeBatch that also copies each token's final HC streams into `streams`
    /// ([n][hidden * hc_count]), for an MTP drafter. Needs st.dev == null (the host step).
    pub fn decodeBatchStreams(self: *const Model, st: *State, tokens: []const u32, logits: ?[]f32, streams: ?[]f32) !void {
        if (tokens.len == 0) return;
        if (tokens.len == 1 and st.weight_probe == null) {
            const result = try self.step(st, tokens[0], logits != null);
            if (logits) |all| @memcpy(all, result.?);
            if (streams) |out| @memcpy(out[0..st.streams.len], st.streams);
            return;
        }
        for (tokens) |t| if (t >= self.cfg.vocab_size) return Error.TokenOutOfRange;
        try prefill_zig.run(self, st, tokens, tokens.len, logits, streams, null);
    }
};

test {
    _ = @import("gen_limit.zig");
    _ = @import("ktune.zig");
    _ = @import("xtier.zig");
    _ = @import("xtier_plan.zig");
    _ = @import("xtier_model.zig");
    _ = @import("golden_test.zig");
    _ = @import("gpu_test.zig");
    _ = @import("qch_dev.zig");
    _ = @import("qch_dev_test.zig");
    _ = @import("fused_q_test.zig");
    _ = @import("parity_gpu_test.zig");
    _ = @import("q6_kernel_test.zig");
    _ = @import("q6_dispatch_test.zig");
    _ = @import("attn_fit.zig");
    _ = @import("long_cost.zig");
    _ = @import("attn_dev_test.zig");
    _ = @import("q8g_test.zig");
    _ = @import("verify_test.zig");
    _ = @import("dflash.zig");
    _ = @import("drafter.zig");
    _ = @import("spec_mix.zig");
    _ = @import("dflash_test.zig");
    _ = @import("taps.zig");
    _ = @import("gdn_round.zig");
    _ = @import("gdn_tree_test.zig");
    _ = @import("round_x_test.zig");
    _ = @import("pf_xcache_test.zig");
    _ = @import("chain_test.zig");
    _ = @import("spec_cost.zig");
    _ = @import("spec_route.zig");
    _ = @import("spec_pick.zig");
    _ = @import("spec_sel_test.zig");
    _ = @import("qmat_test.zig");
    _ = @import("xfile_test.zig");
    _ = @import("xcache_test.zig");
    _ = @import("xroute_test.zig");
    _ = @import("route_test.zig");
    _ = @import("xslab.zig");
    _ = @import("xadapt.zig");
    _ = @import("determinism_test.zig");
    _ = @import("handoff_test.zig");
    _ = @import("split_test.zig");
    _ = @import("tlsplit.zig");
    _ = @import("tlsplit_test.zig");
    _ = @import("defer.zig");
    _ = @import("defer_run.zig");
    _ = @import("defer_test.zig");
    _ = @import("defer_round_test.zig");
    _ = @import("prefetch_test.zig");
    _ = @import("route_stats.zig");
    _ = @import("route_trace.zig");
    _ = @import("predict_trace.zig");
    _ = @import("xslots.zig");
    _ = @import("xsim_test.zig");
    _ = @import("xshares.zig");
    _ = @import("xsplit.zig");
    _ = @import("xfreq.zig");
    _ = @import("kld.zig");
    _ = @import("matmat.zig");
    _ = @import("bpx.zig");
    _ = @import("xmat.zig");
    _ = @import("xlayout.zig");
    _ = @import("xmixed_test.zig");
    _ = @import("xalloc.zig");
    _ = @import("xerr.zig");
    _ = @import("rot.zig");
    _ = @import("rot_test.zig");
    _ = @import("xrot_test.zig");
    _ = @import("xpf_test.zig");
    _ = @import("xpf_stage_test.zig");
    _ = @import("xhot.zig");
    _ = @import("xpf_cost.zig");
    _ = @import("pf_attn_test.zig");
    _ = @import("prefill_vram_test.zig");
    _ = @import("pf_sel_test.zig");
    _ = @import("needle_test.zig");
    _ = @import("ttft_test.zig");
    _ = @import("ple_drop_test.zig");
    _ = @import("ple_gpu_test.zig");
    _ = @import("ple_vram_test.zig");
    _ = @import("filemap.zig");
    _ = @import("willneed.zig");
    _ = @import("pf_warm.zig");
    _ = @import("linalg.zig");
    _ = @import("gptq.zig");
    _ = @import("refine.zig");
    _ = @import("xtune.zig");
    _ = @import("stune.zig");
    _ = @import("gptaq.zig");
    _ = @import("walk.zig");
    _ = @import("gptq_layer_test.zig");
    _ = @import("spec.zig");
    _ = @import("prefill_test.zig");
    _ = @import("math.zig");
    _ = @import("indexer.zig");
    _ = @import("pool.zig");
    _ = @import("session.zig");
    _ = @import("sensitivity.zig");
    _ = @import("batch.zig");
    _ = @import("batch_dev_test.zig");
    _ = @import("batch_pp_test.zig");
    _ = @import("prefix_cache.zig");
    _ = @import("conv_file.zig");
    _ = Mtp;
    _ = draft_vocab;
    _ = mtp_x;
    _ = ple_vram;
    _ = lowrank_head;
    _ = vision;
    _ = vision_lazy;
    _ = image;
    _ = vision_input;
    _ = vision_rand;
    _ = @import("vision_attn.zig");
    _ = @import("vision_gpu.zig");
    _ = @import("vision_gpu_test.zig");
    _ = @import("state.zig");
    _ = placement;
    _ = ram_budget;
    _ = placement_mac;
    _ = kv_room;
    _ = startup;
    _ = trunk_cache;
    _ = warm;
}

test "decodeBatchStreams gives each position's final streams, as step does" {
    const gpa = std.testing.allocator;
    var ckpt = Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var a = try State.init(gpa, &model);
    defer a.deinit();
    var b = try State.init(gpa, &model);
    defer b.deinit();
    const tokens = [_]u32{ 11, 22, 33, 44, 55 };
    const W = a.streams.len;
    const rows = try gpa.alloc(f32, tokens.len * W);
    defer gpa.free(rows);
    _ = try model.step(&a, 7, false);
    _ = try model.step(&b, 7, false);
    try model.decodeBatchStreams(&a, &tokens, null, rows);
    for (tokens, 0..) |t, i| {
        _ = try model.step(&b, t, false);
        for (b.streams, rows[i * W ..][0..W]) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-4);
    }
    try model.decodeBatchStreams(&a, tokens[0..1], null, rows[0..W]);
    _ = try model.step(&b, tokens[0], false);
    try std.testing.expectEqualSlices(f32, a.streams, rows[0..W]);
    for (b.streams, rows[0..W]) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-4);
}

/// Every PLE head's rows inside the table: not empty (the hash is taken modulo its size).
fn pleHeadsOk(sizes: []const u64, offs: []const u64, total_rows: usize) bool {
    for (sizes, offs) |n, o| {
        const end = std.math.add(u64, o, n) catch return false;
        if (n == 0 or end > total_rows) return false;
    }
    return true;
}

test "pleHeadsOk checks every head, empty ones and overflow" {
    try std.testing.expect(pleHeadsOk(&.{ 4, 4 }, &.{ 0, 4 }, 8));
    try std.testing.expect(!pleHeadsOk(&.{ 9, 4 }, &.{ 0, 4 }, 8)); // not only the last head
    try std.testing.expect(!pleHeadsOk(&.{ 0, 4 }, &.{ 0, 4 }, 8));
    try std.testing.expect(!pleHeadsOk(&.{ 2, 4 }, &.{ std.math.maxInt(u64), 4 }, 8));
}
