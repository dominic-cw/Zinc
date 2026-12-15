const std = @import("std");
const mem = @import("../mem/mem.zig");
const libc = @import("../sys/pc.zig").c;
const Model = @import("model.zig").Model;
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const ple = @import("ple.zig");
const mat = @import("mat.zig");
const Pool = @import("pool.zig").Pool;
const Gpu = @import("gpu.zig").Gpu;
const qmat = @import("qmat.zig");
const mm = @import("matmat.zig");
const Calib = @import("calib.zig").Calib;

/// Matrices smaller than this many weights are not worth a dispatch.
const par_threshold = 1 << 20;

pub const LayerState = struct {
    gdn: ?gdn.GdnState = null,
    attn: ?attn.AttnState = null,
    ple: ?ple.PleState = null,
};

/// `tokens` gets a chunk's MoE inputs [n][H]; `expert` gets expert e's (token, expert) slots
/// (token = slot / top_k), their inputs [ne][H] and activations silu(gate) * up [ne][I].
pub const Collect = struct {
    ctx: *anyopaque,
    tokens: *const fn (ctx: *anyopaque, x: []const f32) void,
    expert: *const fn (ctx: *anyopaque, e: usize, slots: []const u32, xs: []const f32, act: []const f32) void,
};

pub const KvCodec = enum { bf16, nvfp4, int8 };

/// The codec a fresh state starts in when --kv did not say (ZINC_KV, else BF16).
pub fn kvCodecEnv() KvCodec {
    // tests choose their codec themselves; the environment must not change their bounds
    if (@import("builtin").is_test) return .bf16;
    const v = libc.getenv("ZINC_KV") orelse return .bf16;
    const s = std.mem.span(v);
    if (std.mem.eql(u8, s, "nvfp4")) return .nvfp4;
    if (std.mem.eql(u8, s, "int8")) return .int8;
    return .bf16;
}

pub const Trace = struct {
    hidden: ?[]f32 = null,
    router: ?[]u32 = null,
    groups: ?[]i32 = null,
    ple_ids: ?[]u64 = null,
};

pub const Hook = struct {
    ctx: *anyopaque,
    f: *const fn (*anyopaque) anyerror!void,
};

/// Called with the HC streams after each layer of a host step (train/qch_test's adapters).
pub const LayerHook = struct {
    ctx: *anyopaque,
    f: *const fn (*anyopaque, usize, []f32) void,
};

/// CPU-only projection and lookup interception for the sensitivity search.
pub const WeightProbe = struct {
    ctx: *anyopaque,
    project: *const fn (*anyopaque, *const State, mat.Mat, usize, []const f32, []f32) bool,
    lookup: *const fn (*anyopaque, mat.Mat, usize, []f32) void,
};

/// An image's tokens in the sequence: from `start`, h x w merged patches (row-major); their
/// embeddings start at `emb` in State.img_emb.
pub const Span = struct { start: usize, h: usize, w: usize, emb: usize = 0 };

pub const DecodeProfile = struct {
    gdn: u64 = 0,
    attn: u64 = 0,
    routed: u64 = 0,
    shared_router: u64 = 0,
    hyper: u64 = 0,
    ple: u64 = 0,
    final_norm: u64 = 0,
    head: u64 = 0,
    sample: u64 = 0,
    device: u64 = 0,
    device_save_bytes: u64 = 0,
    device_restore_bytes: u64 = 0,
    host_calls: usize = 0,
    device_calls: usize = 0,
    /// Includes terminal samples and excludes the initial sample from prefill logits.
    samples: usize = 0,

    pub fn msPerToken(self: *const DecodeProfile, ns: u64) f64 {
        return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(@max(1, self.samples))) / 1e6;
    }
};

pub const State = struct {
    decode_profile: ?*DecodeProfile = null,
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    ledgered: usize = 0, // the arena's bytes in the ledger's `states` (mem.zig)
    pos: usize = 0,
    /// Images in the sequence so far, in order (M-RoPE: their tokens get 2D positions and the
    /// rope position stops being the sequence index).
    spans: std.ArrayList(Span) = .empty,
    img_emb: std.ArrayList(f32) = .empty, // the spans' encoder outputs, [token][hidden]
    pool: ?*Pool = null,
    /// Matrices resident here are multiplied on the GPU.
    gpu: ?*Gpu = null,
    /// Use the BF16 experts even when quantized ones are attached (for comparisons).
    bf16_experts: bool = false,
    /// Read ahead the experts a token routes to (for weights that are not all in RAM).
    prefetch: bool = false,
    /// Wall time in routed-expert multiplies (CPU), for gen's breakdown.
    expert_ns: u64 = 0,
    /// Wall time in the per-token parts of prefill: attention, GDN recurrence, PLE.
    prof: struct { attn: u64 = 0, gdn: u64 = 0, ple: u64 = 0, hyper: u64 = 0, moe: u64 = 0 } = .{},
    /// Wall time per part of single-token steps (GPU calls included in each part).
    step_prof: struct { ple: u64 = 0, mixer: u64 = 0, hyper: u64 = 0, moe: u64 = 0, wait: u64 = 0, fill: u64 = 0 } = .{},
    /// The GPU trunk, for prefill's GDN recurrence (always set when there is one; `dev` is
    /// what decode uses and the session switches it).
    trunk: ?*@import("devstep.zig").Dev = null,
    /// Decode on the GPU-resident trunk (devstep.zig) when set.
    dev: ?*@import("devstep.zig").Dev = null,
    /// A host round in flight: GDN layers run its pass, the state untouched until commit.
    gdn_round: ?*@import("gdn_round.zig").Round = null,
    /// Called after each prefill chunk (the server sends keep-alives and notices a client
    /// that left); an error stops the prefill.
    chunk_hook: ?Hook = null,
    weight_probe: ?WeightProbe = null,
    /// Gather expert input statistics during prefill (zn calib).
    calib: ?*Calib = null,
    /// Gets every routed expert's inputs during prefill (GPTQ Hessians; bf16 experts only).
    collect: ?Collect = null,
    /// Skip routed experts whose (normalized) weight is below this in decode (0: off).
    min_expert_w: f32 = 0,
    experts_skipped: u64 = 0,
    /// One layer's VRAM-resident experts for ZINC_ROUTE_BIAS (moe.routeSel): the caller
    /// (devstep) sets route_resident+bias_li just before routing that layer; routeSel
    /// consumes it. bias_swaps counts this state's near-tie swaps.
    route_resident: []const bool = &.{},
    bias_li: ?usize = null,
    bias_swaps: u64 = 0,
    /// Count of each (layer, expert) routing choice in decode, [L][E] (zn kld --route-hist).
    route_hist: ?[]u32 = null,
    /// Each row's routed experts while a speculative loop logs them (spec_sel.zig).
    routes: ?*@import("spec_route.zig").Log = null,
    /// ZINC_TRACE_DUMP: trace this state's decode steps (predict_trace.zig).
    /// One global sink: only one generation traces at a time (see beginGen).
    ptrace: bool = false,
    /// Keep the KV cache in f32 instead of BF16 (to compare with the f32 reference).
    kv_f32: bool = false,
    /// How the KV cache is stored when not kv_f32; set before the first token.
    /// ZINC_KV=nvfp4 picks NVFP4 at init.
    kv_codec: KvCodec = .bf16,
    /// KV bytes of the --ram share other requests hold or have reserved: kv_room leaves
    /// them out of this state's room. The scheduler sets it around a check (kv_share.zig);
    /// 0 elsewhere (the serial path, the CLI).
    charge: u64 = 0,
    /// Tokens per prefill chunk: more reads each expert fewer times but needs more scratch.
    prefill_chunk: usize = 512,
    /// Prompt tokens still to come after this prefill call (the scheduler's slices): GPU
    /// prefill keeps attention's device K/V for them.
    pf_ahead: usize = 0,
    /// A block drafter's taps (taps.zig): every forward path writes them for its tokens.
    taps: ?*@import("taps.zig").Taps = null,
    inv_freq: []const f32,
    trace: ?*const Trace = null,
    layer_hook: ?LayerHook = null,
    layers: []LayerState,
    streams: []f32,
    logits: []f32,
    x: []f32,
    y: []f32,
    inj: []f32,
    hc_normed: []f32,
    hc_rank: []f32,
    hc_gate: []f32,
    cos: []f32,
    sin: []f32,
    cos2: []f32,
    sin2: []f32,
    gdn_raw: []f32,
    gdn_qkv: []f32,
    gdn_z: []f32,
    gdn_a: []f32,
    gdn_b: []f32,
    gdn_o: []f32,
    attn_qg: []f32,
    attn_q: []f32,
    attn_gate: []f32,
    attn_k: []f32,
    attn_v: []f32,
    attn_out: []f32,
    attn_w: []f32,
    idx_qk: []f32,
    idx_sel: []u32,
    idx_scores: std.ArrayList(f32) = .empty,
    moe_logits: []f32,
    moe_sel: []u32,
    moe_w: []f32,
    moe_gu: []f32,
    moe_y: []f32,
    moe_sg: []f32,
    moe_su: []f32,
    ple_emb: []f32,
    ple_a: []f32,
    ple_b: []f32,

    pub inline fn io(self: *const State) std.Io {
        return if (self.pool) |p| p.io else std.Io.Threaded.global_single_threaded.io();
    }

    pub inline fn decodeNow(self: *const State) u64 {
        if (self.decode_profile == null) return 0;
        return @intCast(std.Io.Timestamp.now(self.io(), .awake).nanoseconds);
    }

    pub inline fn timeDecode(self: *const State, comptime phase: std.meta.FieldEnum(DecodeProfile), start: u64) void {
        if (self.decode_profile) |profile| @field(profile, @tagName(phase)) += self.decodeNow() - start;
    }

    pub fn init(gpa: std.mem.Allocator, model: *const Model) !State {
        const c = &model.cfg;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        const key_dim = c.num_k_heads * c.k_head_dim;
        const value_dim = c.num_v_heads * c.v_head_dim;
        const conv_dim = 2 * key_dim + value_dim;
        const q_dim = c.num_heads * c.head_dim;
        const kv_dim = c.num_kv_heads * c.head_dim;
        const budget_groups = c.idx_budget / c.idx_group;

        const zeroed = struct {
            fn f(al: std.mem.Allocator, n: usize) ![]f32 {
                const s = try al.alloc(f32, n);
                @memset(s, 0.0);
                return s;
            }
        }.f;

        const layers = try a.alloc(LayerState, c.numLayers());
        for (layers, model.layers) |*ls, *layer| {
            ls.* = .{};
            switch (layer.kind) {
                .linear_attention => ls.gdn = .{
                    .s = try zeroed(a, c.num_v_heads * c.k_head_dim * c.v_head_dim),
                    .hist = try zeroed(a, (c.conv_kernel - 1) * conv_dim),
                },
                .indexed_attention => ls.attn = .init(c, try zeroed(a, c.idx_head_dim)),
            }
            if (layer.ple) |p| {
                const hist = try a.alloc(u32, c.ngram_size - 1);
                @memset(hist, c.eos_token_id);
                ls.ple = .{
                    .hist = hist,
                    .ring = try zeroed(a, @max(1, (p.kernel - 1) * p.dilation) * H4),
                };
            }
        }

        var self: State = .{
            .allocator = gpa,
            .kv_codec = @import("kv_room.zig").start_codec orelse kvCodecEnv(),
            .ptrace = @import("predict_trace.zig").enabled(),
            .arena = undefined,
            .layers = layers,
            .inv_freq = model.inv_freq,
            .streams = try zeroed(a, H4),
            .logits = try zeroed(a, c.vocab_size),
            .x = try zeroed(a, H),
            .y = try zeroed(a, H),
            .inj = try zeroed(a, c.hc_count),
            .hc_normed = try zeroed(a, H4),
            .hc_rank = try zeroed(a, c.hc_lowrank),
            .hc_gate = try zeroed(a, H4),
            .cos = try zeroed(a, c.rotary_dim / 2),
            .sin = try zeroed(a, c.rotary_dim / 2),
            .cos2 = try zeroed(a, c.rotary_dim / 2),
            .sin2 = try zeroed(a, c.rotary_dim / 2),
            .gdn_raw = try zeroed(a, conv_dim),
            .gdn_qkv = try zeroed(a, conv_dim),
            .gdn_z = try zeroed(a, value_dim),
            .gdn_a = try zeroed(a, c.num_v_heads),
            .gdn_b = try zeroed(a, c.num_v_heads),
            .gdn_o = try zeroed(a, value_dim),
            .attn_qg = try zeroed(a, 2 * q_dim),
            .attn_q = try zeroed(a, q_dim),
            .attn_gate = try zeroed(a, q_dim),
            .attn_k = try zeroed(a, kv_dim),
            .attn_v = try zeroed(a, kv_dim),
            .attn_out = try zeroed(a, q_dim),
            .attn_w = try zeroed(a, c.num_heads * (budget_groups + 1) * c.idx_group), // per head
            .idx_qk = try zeroed(a, (c.idx_heads + 1) * c.idx_head_dim),
            .idx_sel = try a.alloc(u32, budget_groups),
            .moe_logits = try zeroed(a, c.num_experts),
            .moe_sel = try a.alloc(u32, c.top_k),
            .moe_w = try zeroed(a, c.top_k),
            .moe_gu = try zeroed(a, c.top_k * 2 * c.moe_inter),
            .moe_y = try zeroed(a, c.top_k * H),
            .moe_sg = try zeroed(a, c.shared_inter),
            .moe_su = try zeroed(a, c.shared_inter),
            .ple_emb = try zeroed(a, @max(1, c.ple_embed_dim)),
            .ple_a = try zeroed(a, H4),
            .ple_b = try zeroed(a, H4),
        };
        self.arena = arena; // after the last allocation, or the copy misses arena nodes
        self.ledgered = arena.queryCapacity();
        mem.ram.getPtr(.states).take(self.ledgered);
        return self;
    }

    pub fn deinit(self: *State) void {
        for (self.layers) |*ls| {
            if (ls.attn) |*as| as.deinit(self.allocator);
        }
        self.idx_scores.deinit(self.allocator);
        self.spans.deinit(self.allocator);
        self.img_emb.deinit(self.allocator);
        mem.ram.getPtr(.states).give(self.ledgered);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn reset(self: *State, model: *const Model) void {
        self.pos = 0;
        self.spans.clearRetainingCapacity();
        self.img_emb.clearRetainingCapacity();
        for (self.layers) |*ls| {
            if (ls.gdn) |*g| {
                @memset(g.s, 0.0);
                @memset(g.hist, 0.0);
            }
            if (ls.attn) |*as| {
                as.truncate(0); // pages go back (a few to each table's free list)
                as.groups.truncate(0);
                @memset(as.tail, 0.0);
                as.tail_n = 0;
            }
            if (ls.ple) |*p| {
                @memset(p.hist, model.cfg.eos_token_id);
                @memset(p.ring, 0.0);
                p.next = 0;
            }
        }
        // the host rings just changed: any resident device copies are stale now
        if (self.dev orelse self.trunk) |d| d.pleInvalidate(self);
    }

    pub fn matvec(self: *const State, m: mat.Mat, x: []const f32, y: []f32) void {
        if (self.gpu) |g| {
            if (g.matvec(m, x, y)) return;
        }
        if (self.pool) |p| {
            if (m.rows * m.cols >= par_threshold) return p.matvec(m, x, y);
        }
        mat.matvec(m, x, y);
    }

    /// ys[i] = ms[i] x: one GPU round trip when all are resident.
    pub fn matvecs(self: *const State, ms: []const mat.Mat, x: []const f32, ys: []const []f32) void {
        if (self.gpu) |g| {
            if (g.matvecs(ms, x, ys)) return;
        }
        for (ms, ys) |m, y| self.matvec(m, x, y);
    }

    /// matmat of several matrices over the same X: one GPU round trip when all are resident.
    pub fn matmats(self: *const State, ms: []const mat.Mat, n: usize, x: []const f32, ys: []const []f32) void {
        if (self.gpu) |g| {
            if (g.matmats(ms, n, x, ys)) return;
        }
        for (ms, ys) |m, y| self.matmat(m, n, x, y);
    }

    /// Y[t] = m X[t] for n tokens (X is [n][cols], Y is [n][rows]).
    pub fn matmat(self: *const State, m: mat.Mat, n: usize, x: []const f32, y: []f32) void {
        if (self.weight_probe) |p| {
            if (p.project(p.ctx, self, m, n, x, y)) return;
        }
        if (self.gpu) |g| {
            if (g.matmat(m, n, x, y)) return;
        }
        self.matmatCpu(m, n, x, y);
    }

    pub fn matmatCpu(self: *const State, m: mat.Mat, n: usize, x: []const f32, y: []f32) void {
        if (std.mem.alignForward(usize, m.cols, 16) > qmat.max_cols) {
            for (0..n) |t| self.matvec(m, x[t * m.cols ..][0..m.cols], y[t * m.rows ..][0..m.rows]);
            return;
        }
        mm.run(if (n * m.rows * m.cols >= par_threshold) self.pool else null, .{ .m = m }, n, x, y);
    }

    pub fn qmatvec(self: *const State, q: qmat.QMat, x: []const f32, y: []f32) void {
        if (self.pool) |p| {
            if (q.rows * q.cols >= par_threshold) return qmat.poolMatvec(p, q, x, y);
        }
        qmat.matvec(q, x, y);
    }

    /// An image at sequence index `start` (its pad tokens follow): h x w merged patches and
    /// their embeddings [h * w][hidden] from the vision encoder.
    pub fn addImage(self: *State, start: usize, h: usize, w: usize, emb: []const f32) !void {
        if (self.spans.items.len > 0) {
            const last = self.spans.items[self.spans.items.len - 1];
            if (start < last.start + last.h * last.w) return error.InvalidImage;
        }
        try self.spans.append(self.allocator, .{ .start = start, .h = h, .w = w, .emb = self.img_emb.items.len });
        errdefer _ = self.spans.pop();
        try self.img_emb.appendSlice(self.allocator, emb);
    }

    /// Keep the first n images (snapshot restore, rewinds).
    pub fn truncateSpans(self: *State, n: usize) void {
        if (n >= self.spans.items.len) return;
        self.img_emb.shrinkRetainingCapacity(self.spans.items[n].emb);
        self.spans.shrinkRetainingCapacity(n);
    }

    /// The input embedding of `token` at sequence index `i`: the image's encoder output for
    /// its pad tokens, the embedding table otherwise.
    pub fn embed(self: *const State, table: mat.Mat, token: u32, i: usize, out: []f32) void {
        for (self.spans.items) |sp| {
            if (i < sp.start) break;
            if (i < sp.start + sp.h * sp.w) {
                @memcpy(out, self.img_emb.items[sp.emb + (i - sp.start) * out.len ..][0..out.len]);
                return;
            }
        }
        self.weightRow(table, token, out);
    }

    pub fn weightRow(self: *const State, table: mat.Mat, index: usize, out: []f32) void {
        table.row(index, out);
        if (self.weight_probe) |p| p.lookup(p.ctx, table, index, out);
    }

    /// The rope position (t, h, w) of sequence index `i` (the reference's get_rope_index):
    /// text counts on from the running position; image token k of a span whose running
    /// position is b gets (b, b + k / w, b + k % w), and the image moves the running
    /// position on by max(h, w), not by its token count.
    pub fn pos3(self: *const State, i: usize) [3]i64 {
        var off: i64 = 0; // running position minus sequence index
        for (self.spans.items) |sp| {
            if (i < sp.start) break;
            const n = sp.h * sp.w;
            if (i < sp.start + n) {
                const k = i - sp.start;
                const b = @as(i64, @intCast(sp.start)) + off;
                return .{ b, b + @as(i64, @intCast(k / sp.w)), b + @as(i64, @intCast(k % sp.w)) };
            }
            off += @as(i64, @intCast(@max(sp.h, sp.w))) - @as(i64, @intCast(n));
        }
        const p = @as(i64, @intCast(i)) + off;
        return .{ p, p, p };
    }

    /// cos/sin for rope position p3: rotary pair i takes h when i % 3 == 1 (i < 33), w when
    /// i % 3 == 2 (i < 30), t otherwise (mrope_section 11, 11, 10, interleaved). Text has
    /// t = h = w, which is plain rope.
    pub fn ropeAt(self: *const State, p3: [3]i64, cos: []f32, sin: []f32) void {
        for (self.inv_freq, cos, sin, 0..) |f, *cc, *ss, i| {
            const axis: usize = if (i % 3 == 1 and i < 3 * 11) 1 else if (i % 3 == 2 and i < 3 * 10) 2 else 0;
            const angle = @as(f32, @floatFromInt(p3[axis])) * f;
            cc.* = @cos(angle);
            ss.* = @sin(angle);
        }
    }

    pub fn rope(self: *const State, pos: usize, cos: []f32, sin: []f32) void {
        const p: f32 = @floatFromInt(pos);
        for (self.inv_freq, cos, sin) |f, *cc, *ss| {
            const angle = p * f;
            cc.* = @cos(angle);
            ss.* = @sin(angle);
        }
    }
};

test "rope at 1.1M positions: f32 angles as transformers computes them; drift from f64 measured" {
    var st: State = undefined;
    st.spans = .empty;
    var inv: [32]f32 = undefined;
    for (&inv, 0..) |*f, i| f.* = 1.0 / std.math.pow(f32, 1e7, @as(f32, @floatFromInt(2 * i)) / 64.0);
    st.inv_freq = &inv;
    var c: [32]f32 = undefined;
    var s: [32]f32 = undefined;
    var worst: f64 = 0;
    for ([_]usize{ 1 << 20, 1_100_000 }) |p| {
        st.ropeAt(st.pos3(p), &c, &s);
        for (inv, c, s, 0..) |f, cc, ss, i| {
            // modeling_qwen3_*: (inv_freq.float() @ position_ids.float()), then cos/sin in f32
            const a32 = @as(f32, @floatFromInt(p)) * f;
            try std.testing.expectEqual(@cos(a32), cc);
            try std.testing.expectEqual(@sin(a32), ss);
            const a64 = @as(f64, @floatFromInt(p)) / std.math.pow(f64, 1e7, @as(f64, @floatFromInt(2 * i)) / 64.0);
            worst = @max(worst, @abs(@as(f64, cc) - @cos(a64)));
        }
    }
    std.debug.print("rope at 1.1M: f32 angles (the upstream's) differ from f64 by up to {d:.3} in cos\n", .{worst});
}

test "rope positions around an image follow get_rope_index; text is plain rope" {
    var st: State = undefined;
    st.spans = .empty;
    defer st.spans.deinit(std.testing.allocator);
    // 3 text tokens, an image of 2 x 3 merged patches, 2 text tokens
    try st.spans.append(std.testing.allocator, .{ .start = 3, .h = 2, .w = 3 });
    const want = [_][3]i64{
        .{ 0, 0, 0 }, .{ 1, 1, 1 }, .{ 2, 2, 2 },
        .{ 3, 3, 3 }, .{ 3, 3, 4 }, .{ 3, 3, 5 },
        .{ 3, 4, 3 }, .{ 3, 4, 4 }, .{ 3, 4, 5 },
        .{ 6, 6, 6 }, .{ 7, 7, 7 }, // the image moved the position on by max(2, 3), not 6
    };
    for (want, 0..) |w, i| try std.testing.expectEqual(w, st.pos3(i));
    // equal streams are plain rope, bit for bit
    var inv: [32]f32 = undefined;
    for (&inv, 0..) |*f, i| f.* = 1.0 / std.math.pow(f32, 1e7, @as(f32, @floatFromInt(2 * i)) / 64.0);
    st.inv_freq = &inv;
    var c1: [32]f32 = undefined;
    var s1: [32]f32 = undefined;
    var c2: [32]f32 = undefined;
    var s2: [32]f32 = undefined;
    st.rope(12345, &c1, &s1);
    st.ropeAt(.{ 12345, 12345, 12345 }, &c2, &s2);
    try std.testing.expectEqualSlices(f32, &c1, &c2);
    try std.testing.expectEqualSlices(f32, &s1, &s2);
}

test "image pad tokens take the image's embeddings; truncating spans drops them" {
    const a = std.testing.allocator;
    var st: State = undefined;
    st.allocator = a;
    st.spans = .empty;
    st.img_emb = .empty;
    st.weight_probe = null;
    defer st.spans.deinit(a);
    defer st.img_emb.deinit(a);
    var table = [_]f32{ 1, 1, 2, 2, 3, 3 }; // 3 tokens x 2 dims
    const m: mat.Mat = .{ .enc = .f32, .rows = 3, .cols = 2, .data = std.mem.sliceAsBytes(&table) };
    try st.addImage(1, 1, 2, &.{ 7, 7, 8, 8 }); // indices 1 and 2 are the image
    var out: [2]f32 = undefined;
    st.embed(m, 2, 0, &out);
    try std.testing.expectEqualSlices(f32, &.{ 3, 3 }, &out);
    st.embed(m, 2, 2, &out);
    try std.testing.expectEqualSlices(f32, &.{ 8, 8 }, &out);
    st.embed(m, 1, 3, &out);
    try std.testing.expectEqualSlices(f32, &.{ 2, 2 }, &out);
    try std.testing.expectError(error.InvalidImage, st.addImage(2, 1, 1, &.{ 0, 0 })); // overlaps
    st.truncateSpans(0);
    try std.testing.expectEqual(@as(usize, 0), st.img_emb.items.len);
    st.embed(m, 2, 2, &out);
    try std.testing.expectEqualSlices(f32, &.{ 3, 3 }, &out);
}
