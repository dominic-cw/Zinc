//! Decode with the trunk resident on the GPU: the residual streams, hyper-connections, GDN
//! (state included) and the shared expert never leave VRAM within a token. Each layer meets
//! the CPU once for its routed experts (x and the router logits down, the routed sum up);
//! attention and the PLE layer still run on the CPU around their own copies (attention on
//! the GPU unless ZINC_GPU_ATTN=0, attn_dev.zig). About 52 waits a token instead of ~330 round
//! trips. GDN state moves to the GPU after prefill (push) and back after decode (pull), so
//! prefill, snapshots and the disk cache are unchanged.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const Hyper = @import("hyper.zig").Hyper;
const Mat = @import("mat.zig").Mat;
const moe = @import("moe.zig");
const xcache = @import("xcache.zig");
const route_trace = @import("route_trace.zig");
const placement = @import("placement.zig");
const prefetch = @import("prefetch.zig");
const bpx = @import("bpx.zig");
const Defer = @import("defer.zig").Defer;
const xroute = @import("xroute.zig");
const tlsplit = @import("tlsplit.zig");
const qch = @import("qch.zig");

/// ZINC_OLD_GDN_HEAD=1: the two-pass head kernel (for A/B checks).
var old_head = false;
/// ZINC_SERIAL_SHARED=1: the shared expert after the routed ones instead of beside them (A/B).
pub var serial_shared = false;
/// ZINC_GDN_SEQ=1: prefill GDN token by token (k_gdn_head_n128), not chunkwise (A/B).
/// Rounds (at most this many tokens) always go token by token: one launch, the state read once.
pub const gdn_seq_max = 16;
pub var gdn_seq = false;
/// ZINC_NO_FUSE=1: decode's conv, head and int8 copy, and each streams update and the next
/// norm, as separate launches (A/B).
pub var no_fuse = false;
/// ZINC_RMS2048=1: the group-2048 fast paths in k_group_rms_q/k_add_rms_q/k_inject_rms_q
/// (different reduction order than the loop; off by default so default numerics stay put).
pub var rms2048 = false;
/// Resident layers route on the CPU (ZINC_CPU_ROUTE=1; tests set it).
pub var cpu_route = false;
/// Decode's attention core on the GPU too (attn_dev.zig); ZINC_GPU_ATTN=0 keeps it on the CPU.
pub var gpu_attn = false;
/// Decode's PLE core on the GPU (k_ple_core); ZINC_PLE_GPU=1 turns it on.
pub var ple_gpu = false;
/// zn bench step: the router's logits replaced by these, [layers][experts] in VRAM.
pub var bench_logits: ?hal.DevPtr = null;
const attn = @import("attn.zig");
const attn_dev = @import("attn_dev.zig");
const ple = @import("ple.zig");

const Ptr = hal.DevPtr;

pub const GdnDev = struct { s: Ptr, hist: Ptr, conv: Ptr, a_exp: Ptr, dt_bias: Ptr, norm: Ptr };

/// One layer's PLE buffers in VRAM: the token embedding in, key then value out, the norm
/// weights and conv taps uploaded once, and the conv ring (resident while ple_state is set).
pub const PleDev = struct { emb: Ptr, kv: Ptr, key1p: Ptr, query1p: Ptr, conv1p: Ptr, convw: Ptr, scratch: Ptr, ring: Ptr, frames: usize };

pub const Dev = struct {
    gpa: std.mem.Allocator = undefined,
    gpu: *Gpu = undefined,
    // per token (0 until init allocates them; every field has a default, so a
    // default-built Dev is zero, never garbage: see the Dev defaults test)
    streams: Ptr = 0,
    xl: Ptr = 0, // [H + E]: x, then router logits (downloaded together)
    y: Ptr = 0,
    normed: Ptr = 0,
    rank: Ptr = 0,
    gate: Ptr = 0,
    fuse_hc: bool = true, // k_hc_up_mix in pre (off while taps read d.gate)
    inj: Ptr = 0,
    raw: Ptr = 0,
    qkv: Ptr = 0,
    z: Ptr = 0,
    ga: Ptr = 0,
    gb: Ptr = 0,
    o: Ptr = 0,
    sg: Ptr = 0,
    su: Ptr = 0,
    scale: Ptr = 0,
    shy: Ptr = 0,
    logits: Ptr = 0,
    proj: Ptr = 0, // attention: [2 q_dim | kv | kv | idx], downloaded together
    aout: Ptr = 0, // attention core output, uploaded for the o projection
    // weights that are vectors, uploaded once
    attn_norm: []Ptr = &.{}, // per layer, attn_hc then mlp_hc norm1p
    mlp_norm: []Ptr = &.{},
    mixer_norm: Ptr = 0,
    gdn: []?GdnDev = &.{},
    host_xl: []f32 = &.{},
    host_y: []f32 = &.{},
    host_ple: []f32 = &.{}, // per layer, the PLE gather's output: page-locked, put by kernel in the
    // segment (a layer's own slice: nothing the stream still reads is written again)
    pinned: [3]hal.HostRing = .{ .{}, .{}, .{} }, // page-locked memory behind host_xl, host_y, host_ple
    resident_buf: []bool = &.{}, // ZINC_ROUTE_BIAS: one layer's resident set for the CPU route
    bias_swaps: u64 = 0, // its CPU-route swaps (the GPU route's are the XRoute's)
    k: Kernels = undefined,
    cnt: Ptr = 0, // per key head: blocks of k_gdn_conv_head1n done reading (zero between launches)
    owned: std.ArrayList(Ptr) = .empty,
    pf: @import("prefill_dev.zig").Bufs = .{}, // resident-prefill buffers
    pf_chunk: ?*@import("prefill_dev.zig").KeptChunk = null, // its host arrays, between a prompt's slices
    feed: @import("mtp_feed.zig").Bufs = .{}, // an MTP head's: a prompt's fusion
    xc: ?*xcache.XCache = null, // routed experts cached in VRAM
    ahead: prefetch.Slot = .{}, // routed experts read ahead into L3 (prefetch.zig)
    xpf: ?*@import("xpf.zig").XPf = null, // prefill's routed experts streamed to the GPU
    xpf_off: bool = false, // refused once: not asked again
    pfa: ?*@import("pf_attn.zig").PfAttn = null, // prefill attention's K/V, kept while a prompt goes on
    pfs: ?*@import("pf_sel.zig").PfSel = null, // prefill's index keys on the GPU, kept likewise
    gdn_on_dev: bool = false, // GDN state lives in VRAM for a whole prefill (gdnRun skips copies)
    kn: ?[3]hal.Func = null, // chunk GDN kernels, looked up once
    k128: ?hal.Func = null,
    kc: ?[3]hal.Func = null, // chunkwise GDN: prep, state, out
    kc_st_120: bool = false, // k_gdn_state_tc120 (64 cols/block, dynamic smem)
    scr: Ptr = 0, // its scratch (W, U, L), grown on demand
    scr_cap: usize = 0,
    // prefill chunk buffers (grown on demand): projections in, head outputs out
    cap: usize = 0,
    c_raw: Ptr = 0,
    c_z: Ptr = 0,
    c_a: Ptr = 0,
    c_b: Ptr = 0,
    c_o: Ptr = 0,
    c_qkv: Ptr = 0,
    ad: ?*attn_dev.AttnDev = null, // made at the first step with gpu_attn
    ad_failed: bool = false,
    ad_cap: ?usize = null, // the mirror's AttnDev.own_cap
    ad_no_keys: bool = false, // an MTP head's mirror: no keys-only layers, no long grant (mtp.zig)
    want_streams: bool = false, // step leaves the final streams in st.streams
    chain_hid: bool = false, // fuse norms d.streams on the device in place of uploading hid
    hid_norm: Ptr = 0, // device copy of the hidden norm (chain_hid)
    k_rms_w: ?hal.Func = null, // k_rms_w, looked up at the first chained draft
    logits_dst: Ptr = 0, // where the next logits step writes its row (0: d.logits)
    bank: usize = 0, // graph banks of its steps (Gpu.stepBeginAt): bank, bank + 1
    vf: ?*@import("verify_dev.zig").Verify = null, // speculative verify buffers, made on use
    dfr: ?*Defer = null, // expert deferral (defer.zig), ZINC_DEFER
    greedy_rounds: bool = false, // rounds bring back each row's argmax, not the rows (session)
    k_argmax: ?[2]hal.Func = null,
    greedy_step: bool = false, // stepFused argmaxes on the device, id only down (stepArgmax)
    step_id: u32 = 0, // that id
    conf_step: bool = false, // a greedy_step also leaves that id's probability in step_conf (Vulkan)
    step_conf: f32 = 0,
    am_conf: Ptr = 0, // k_topconf's: the id, then argmax_split parts of the softmax's sum
    k_topconf: hal.Func = null,
    am_part: Ptr = 0, // k_argmax stage one for one row: [argmax_split][2]
    am_ids: Ptr = 0, // k_argmax's id for one row (as f32 bits)
    k_mix_qn: ?hal.Func = null, // prefill_dev.pre's k_mix_qn (CUDA only), looked up on use
    k_inj_rms_q: ?hal.Func = null, // prefill_dev fused inject + group_rms_q (CUDA only)
    k_moe_inj_n: ?hal.Func = null, // prefill_dev fused add_sig + inject (CUDA only)
    kt: ?[3]hal.Func = null, // round GDN (gdn_tree.zig): conv, head, head for dk 128
    k_gdn_keep: ?hal.Func = null, // state-only GDN commit for dk 128, dv <= 128
    gdn_regs: bool = false, // gdnRun on the register kernel (a round's commit, as its pass)
    qd: ?*@import("qch_dev.zig").Dev = null, // the correction head (model.qch)
    xr: ?*xroute.XRoute = null, // routing and cache lookups on the GPU (xroute.zig)
    xr_off: bool = false, // refused once: not asked again
    tls: ?*tlsplit.Split = null, // split-link for cache misses (tlsplit.zig, ZINC_TL_SPLIT=1)
    pledev: []?PleDev = &.{}, // per layer, made at the first GPU PLE step
    ple_state: ?*State = null, // the state whose PLE rings live in pledev (host rings stale)
    ple_steps: u64 = 0, // PLE layers launched on the GPU (tests check the path ran)
    k_ple: ?hal.Func = null,
    k_ple_p: ?hal.Func = null, // device-pointer pos variant so CUDA graphs stay unbroken
    k_ple_pf: ?[3]hal.Func = null, // k_ple_norms_n, k_ple_conv_n, k_ple_ring_n
    k_gdn_conv2d: ?[2]hal.Func = null, // k_gdn_conv_n2d, k_gdn_hist_n
    k_inj_rms_q4: ?hal.Func = null,
    k_inj_rms_q4_120: ?hal.Func = null,
    k_embed_pf: ?[2]hal.Func = null, // k_embed_bf16_expand, k_embed_f32_expand
    k_ple_pf_off: bool = false,
    k_gdn_conv2d_off: bool = false,
    k_inj_rms_q4_off: bool = false,
    k_inj_rms_q4_120_off: bool = false,
    k_embed_pf_off: bool = false,
    gdn_conv2d_on: bool = true,
    ple_off: bool = false, // refused once: not asked again

    /// The GPU failed (sticky fault or a failed step): leave the device path for good.
    /// Frees the mirrors and round buffers' device memory without touching the dead
    /// context; Device state in VRAM is abandoned (callers rewind from snapshots).
    pub fn retire(d: *Dev) void {
        d.gpu.segAbort();
        d.gpu.graphs_on = false;
        if (d.tls) |s2| { // retiring unregisters nothing else's pins either: a live
            s2.deinit(d.gpa, d.xc); // split mapping must free before xpf's drop below
            d.tls = null;
        }
        d.ad_failed = true;
        if (d.ad) |a| {
            a.dropMirror();
            d.ad = null;
        }
        if (d.pfa) |x| {
            x.deinit();
            d.pfa = null;
        }
        if (d.pfs) |x| {
            x.deinit();
            d.pfs = null;
        }
        d.pf.free(d);
        d.dropScratch();
        if (d.xpf) |x| {
            x.release();
            d.xpf = null;
        }
        d.xpf_off = true;
    }

    /// Needs every per-token weight resident (offload.upload with nothing skipped).
    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, model: *const Model) !*Dev {
        const c = &model.cfg;
        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        const vd = c.num_v_heads * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        if (gpu.find(model.lm_head) == null) return error.NotResident;
        const d = try gpa.create(Dev);
        d.* = .{}; // every field's default: nothing holds garbage from here on
        d.gpa = gpa;
        d.gpu = gpu;
        d.gdn_conv2d_on = if (libc.getenv("ZINC_GDN_CONV2D")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        errdefer d.deinit();
        const A = struct {
            fn f(dv: *Dev, n: usize) !Ptr {
                const p = try dv.gpu.allocFor(.step, n);
                errdefer dv.gpu.freeDev(p);
                try dv.owned.append(dv.gpa, p);
                return p;
            }
            fn up(dv: *Dev, v: []const f32) !Ptr {
                const p = try f(dv, v.len);
                try dv.gpu.put(p, v);
                return p;
            }
        };
        d.streams = try A.f(d, H4);
        d.xl = try A.f(d, H + c.num_experts + 1);
        d.y = try A.f(d, H);
        d.normed = try A.f(d, H4);
        // outputs of matrices uploaded together sit back to back (Gpu.mvDevMany)
        d.rank = try A.f(d, c.hc_lowrank + c.hc_count);
        d.inj = off(d.rank, c.hc_lowrank);
        d.gate = try A.f(d, H4);
        d.raw = try A.f(d, cd + vd + 2 * c.num_v_heads);
        d.z = off(d.raw, cd);
        d.ga = off(d.raw, cd + vd);
        d.gb = off(d.ga, c.num_v_heads);
        d.qkv = try A.f(d, cd);
        d.o = try A.f(d, vd);
        d.sg = try A.f(d, 2 * c.shared_inter);
        d.su = off(d.sg, c.shared_inter);
        d.scale = off(d.xl, H + c.num_experts);
        d.shy = try A.f(d, H);
        d.logits = try A.f(d, c.vocab_size);
        d.am_part = try A.f(d, 2 * @import("round_dev.zig").argmax_split); // k_argmax stage one, one row
        d.am_ids = try A.f(d, 1); // its chosen id (f32 bits)
        d.am_conf = try A.f(d, 1 + @import("round_dev.zig").argmax_split);
        const q_dim = c.num_heads * c.head_dim;
        const kv_dim = c.num_kv_heads * c.head_dim;
        const idn = (c.idx_heads + 1) * c.idx_head_dim;
        d.proj = try A.f(d, 2 * q_dim + 2 * kv_dim + idn);
        d.aout = try A.f(d, q_dim);
        const L = model.layers.len;
        d.attn_norm = try gpa.alloc(Ptr, L);
        d.mlp_norm = try gpa.alloc(Ptr, L);
        d.gdn = try gpa.alloc(?GdnDev, L);
        d.pledev = try gpa.alloc(?PleDev, L);
        for (d.pledev) |*x| x.* = null;
        for (model.layers, 0..) |*l, li| {
            d.attn_norm[li] = try A.up(d, l.attn_hc.norm1p);
            d.mlp_norm[li] = try A.up(d, l.mlp_hc.norm1p);
            d.gdn[li] = null;
            if (l.gdn) |g| d.gdn[li] = .{
                .s = try A.f(d, c.num_v_heads * c.k_head_dim * c.v_head_dim),
                .hist = try A.f(d, (c.conv_kernel - 1) * cd),
                .conv = try A.up(d, g.conv),
                .a_exp = try A.up(d, g.a_exp),
                .dt_bias = try A.up(d, g.dt_bias),
                .norm = try A.up(d, g.norm),
            };
        }
        d.mixer_norm = try A.up(d, model.mixer.norm1p);
        // page-locked, so the copies each token are direct, not staged through the driver
        d.host_xl = try hostBuf(gpa, &d.pinned[0], @max(H + c.num_experts, 2 * q_dim + 2 * kv_dim + idn));
        d.host_y = try hostBuf(gpa, &d.pinned[1], H);
        d.resident_buf = try gpa.alloc(bool, c.num_experts); // freed with pinned in deinit
        // host_ple (pinned[2]) is made at the first GPU PLE step: with the PLE core on the
        // CPU it would only take a handoff slot from batch_pp's rings (handoff.zig has 6).
        for (d.pinned[0..2]) |r| gpu.hand.map(r);
        // one graph per run of launches between copies (ZINC_NO_GRAPHS=1: plain launches)
        old_head = libc.getenv("ZINC_OLD_GDN_HEAD") != null;
        serial_shared = libc.getenv("ZINC_SERIAL_SHARED") != null;
        gdn_seq = libc.getenv("ZINC_GDN_SEQ") != null;
        // on by default (ZINC_GPU_ATTN=0: the CPU core); tests set gpu_attn themselves
        if (libc.getenv("ZINC_GPU_ATTN")) |v| {
            gpu_attn = !std.mem.eql(u8, std.mem.span(v), "0");
        } else if (!@import("builtin").is_test) gpu_attn = true;
        // ZINC_KV_VRAM_ONLY=1: refuse or stop instead of the CPU attention core
        if (!@import("builtin").is_test) attn_dev.vramOnlyFromEnv();
        if (attn_dev.vram_only and !gpu_attn) std.debug.print("zn: ZINC_KV_VRAM_ONLY is set but ZINC_GPU_ATTN=0 keeps attention on the CPU: every request will be refused\n", .{});
        // the PLE core on the GPU (ZINC_PLE_GPU=1)
        if (libc.getenv("ZINC_PLE_GPU")) |v| ple_gpu = !std.mem.eql(u8, std.mem.span(v), "0");
        gpu.graphs_on = hal.Backend.graphsAvailable() and libc.getenv("ZINC_NO_GRAPHS") == null;
        // int8 activations into the int8 matvecs (ZINC_GPU_ACT8=0: float activations)
        gpu.act8 = if (libc.getenv("ZINC_GPU_ACT8")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        no_fuse = libc.getenv("ZINC_NO_FUSE") != null;
        rms2048 = blk: {
            const v = libc.getenv("ZINC_RMS2048") orelse break :blk false;
            break :blk !std.mem.eql(u8, std.mem.span(v), "0");
        };
        // its shape-specialized kernels; a q6 trunk keeps the descriptor gpu_opt.setup picked
        // (this decoder, e.g. MTP's one layer, need not match one, but q6 always needs its widths)
        if (@import("descr.zig").match(c)) |m| {
            gpu.spec.model = m;
        } else if (!@import("gpu_prec.zig").trunk_q6 and !@import("gpu_prec.zig").trunk_q4 and c.numLayers() != 1) {
            // a second device step on this GPU (the MTP head: one layer, no descriptor's pattern)
            // keeps the main model's, or its rounds and steps would fall back to the generic matvecs
            gpu.spec.model = null;
        }
        if (!@import("builtin").is_test) std.debug.print("kernels: {s}\n", .{if (gpu.spec.model) |m| m.name else "generic"});
        if (libc.getenv("ZINC_CPU_ROUTE") != null) cpu_route = true;
        if (libc.getenv("ZINC_XROUTE")) |v| {
            xroute.on = v[0] != '0';
            xroute.pipe = v[0] != '1';
        }
        // the cached layers' misses on the GPU too, nothing of them back to the host
        if (std.c.getenv("ZINC_GPU_LOOP")) |v| xroute.loop = v[0] != '0';
        d.xc = try makeCache(gpa, gpu, model);
        // split-link (tlsplit.zig): k of a cached layer's misses get their gate_up over PCIe
        tlsplit.fromEnv();
        if (tlsplit.on and d.xc != null and model.layers.len > 0) {
            if (model.layers[0].moe.bp) |bp0| {
                if (tlsplit.usable(bp0)) d.tls = tlsplit.Split.init(gpa, gpu, model.layers.len, 2 * c.moe_inter, c.hidden_size) catch null;
            }
        }
        d.dfr = try Defer.fromEnv(gpa);
        d.k = try kernels(gpu);
        d.cnt = try A.up(d, &@as([64]f32, @splat(0))); // zero bits: zero counts (64 key heads at most)
        if (!hal.metal and c.hidden_size >= 64) try gpu.ensureHcumCnt(c.hidden_size / 64);
        if (model.qch) |*q| {
            const qd = try gpa.create(@import("qch_dev.zig").Dev);
            errdefer gpa.destroy(qd);
            qd.* = try .init(gpu, q, 256);
            d.qd = qd;
        }
        return d;
    }

    pub const Kernels = struct { rms: hal.Func, rank: hal.Func, mix: hal.Func, inj_act: hal.Func, inject: hal.Func, inject_raw: hal.Func, conv: hal.Func, l2: hal.Func, head: hal.Func, head1: hal.Func, head1n: hal.Func, conv_head: hal.Func, rms_q: hal.Func, add_rms_q: hal.Func, rank_q: hal.Func, mix_q: hal.Func, silu_q: hal.Func, silu_mul: hal.Func, add_sig: hal.Func, moe_out: hal.Func };

    pub fn kernels(gpu: *Gpu) !Kernels {
        var k: Kernels = undefined;
        inline for (.{
            .{ "rms", "k_group_rms" },      .{ "rank", "k_rank_act" },          .{ "mix", "k_mix" },
            .{ "inj_act", "k_inject_act" }, .{ "inject_raw", "k_inject_raw" },  .{ "inject", "k_inject" },
            .{ "conv", "k_gdn_conv" },      .{ "l2", "k_l2norm" },              .{ "head", "k_gdn_head" },
            .{ "head1", "k_gdn_head1" },    .{ "head1n", "k_gdn_head1n" },      .{ "conv_head", "k_gdn_conv_head1n" },
            .{ "rms_q", "k_group_rms_q" },  .{ "add_rms_q", "k_add_rms_q" },    .{ "moe_out", "k_moe_out" },
            .{ "rank_q", "k_rank_act_q" },  .{ "mix_q", "k_mix_q" },            .{ "silu_q", "k_silu_mul_q" },
            .{ "silu_mul", "k_silu_mul" },  .{ "add_sig", "k_add_scaled_sig" },
        }) |e| @field(k, e[0]) = try gpu.func(e[1]);
        return k;
    }

    pub fn deinit(d: *Dev) void {
        d.ahead.deinit(); // its threads stop before the expert cache (slot_of) and anything else is freed
        if (d.qd) |q| {
            q.deinit(d.gpu);
            d.gpa.destroy(q);
        }
        if (d.dfr) |f| f.deinit(d); // its threads stop before anything is freed
        if (d.tls) |s2| s2.deinit(d.gpa, d.xc); // before xc: deinit reads xc.lbp, freed by x.deinit
        if (d.xpf) |x| x.deinit();
        if (d.xc) |x| {
            if (x.uses > 0) std.debug.print("expert cache: {d} slots a layer, {d:.1}% of routed experts served from VRAM ({d:.1}% of cached layers' lookups), {d} fills\n", .{ x.quota, 100 * x.hitRate(), 100 * @as(f64, @floatFromInt(x.s.hits)) / @as(f64, @floatFromInt(@max(1, x.s.lookups))), x.s.fills });
            if (moe.routeBiasEps() > 0) std.debug.print("route bias eps {d}: {d} swaps (CPU route {d}, GPU route {d})\n", .{ moe.routeBiasEps(), d.bias_swaps + (if (d.xr) |r| r.swaps else 0), d.bias_swaps, if (d.xr) |r| r.swaps else 0 });
            @import("xfreq.zig").save(x);
            x.deinit();
        }
        if (d.pfa) |x| x.deinit();
        if (d.pfs) |x| x.deinit();
        if (d.ad) |a| a.deinit();
        if (d.vf) |v| v.deinit(d);
        if (d.xr) |r| r.deinit(d.gpu);
        // int8 slots are found by buffer address: none may outlive the buffers freed here
        d.gpu.dropSlots();
        @import("mtp_feed.zig").drop(d);
        d.pf.free(d);
        @import("prefill_dev.zig").dropChunk(d);
        d.freeChunk();
        if (d.scr != 0) d.gpu.freeDev(d.scr);
        for (d.owned.items) |p| d.gpu.freeDev(p);
        d.owned.deinit(d.gpa);
        d.gpa.free(d.attn_norm);
        d.gpa.free(d.mlp_norm);
        d.gpa.free(d.gdn);
        d.gpa.free(d.pledev); // (its buffers are in owned, freed above)
        if (d.resident_buf.len != 0) d.gpa.free(d.resident_buf);
        for ([_][]f32{ d.host_xl, d.host_y, d.host_ple }, &d.pinned) |b, *r| {
            d.gpu.hand.unmap(r.*);
            if (r.host_ptr != null) hal.Backend.freeHostRing(r) else d.gpa.free(b);
        }
        d.gpa.destroy(d);
    }

    /// The chunkwise GDN core's scratch for n tokens of nv heads (prefill makes it before its
    /// first chunk, so it never fails halfway through one).
    pub fn gdnScratch(d: *Dev, nv: usize, n: usize) !void {
        const need = scratchLen(nv, n);
        if (need <= d.scr_cap) return;
        try d.gpu.segEnd(); // allocF32 syncs the stream: not inside a graph capture
        const p = d.gpu.allocFor(.scratch, need) catch |e| {
            hal.noteGrowFail("devstep.gdnScratch", need * 4);
            d.dropScratch();
            return e;
        };
        d.dropScratch();
        d.scr = p;
        d.scr_cap = need;
    }

    /// Floats of that scratch.
    pub fn scratchLen(nv: usize, n: usize) usize {
        return nv * ((n + 63) / 64) * 64 * (2 * 128 + 1);
    }

    /// Free that scratch (a raised prefill's: the next long chunk makes it again).
    pub fn dropScratch(d: *Dev) void {
        if (d.scr != 0) d.gpu.freeDev(d.scr);
        d.scr = 0;
        d.scr_cap = 0;
    }

    /// GDN state host -> GPU (after a prefill on the CPU). The attention mirror is rebuilt
    /// from the host at the next step; the host KV is kept current, so pull leaves it be.
    /// Between requests: the prefill streamer goes (its VRAM ring and its page-lock of the
    /// experts); the next long prefill makes it again (Idle.release, before the experts move).
    pub fn dropXpf(d: *Dev) void {
        if (d.tls) |s2| { // the idle unpin frees xpf's lock; the split's must go first
            s2.deinit(d.gpa, d.xc);
            d.tls = null;
        }
        if (d.xpf) |x| x.deinit();
        d.xpf = null;
    }

    pub fn push(d: *Dev, st: *const State) !void {
        // the PLE rings stay host-authoritative until a GPU PLE step uploads them: another
        // state's resident rings come back first, this state's go stale-by-design (dropped)
        if (d.ple_state) |old| if (!pleIs(old, @constCast(st))) try d.plePull(old);
        d.pleInvalidate(@constCast(st));
        if (d.ad) |a| {
            a.stale = true;
            a.off = false;
        }
        for (st.layers, d.gdn) |*ls, g| {
            if (g) |gd| {
                try d.gpu.put(gd.s, ls.gdn.?.s);
                try d.gpu.put(gd.hist, ls.gdn.?.hist);
            }
        }
    }

    /// GDN state GPU -> host (before the CPU prefills or snapshots again).
    pub fn pull(d: *Dev, st: *State) !void {
        for (st.layers, d.gdn) |*ls, g| {
            if (g) |gd| {
                try d.gpu.get(ls.gdn.?.s, gd.s);
                try d.gpu.get(ls.gdn.?.hist, gd.hist);
            }
        }
        try d.plePull(st);
    }

    /// The resident PLE rings (ple_state's) back to their host buffers; a no-op for any
    /// other state (its host rings are current). Call before anything reads a host ring:
    /// snapshots, multi-row rounds, prefills and host steps (ple.zig step, prefill uses).
    /// a and b are the same state (a State copied by value keeps its ring buffers), so
    /// every PLE layer's ring must be the other's.
    fn pleIs(a: *const State, b: *const State) bool {
        if (a == b) return true;
        if (a.layers.len != b.layers.len) return false;
        var any = false;
        for (a.layers, b.layers) |*la, *lb| {
            if (la.ple) |pa| {
                const pb = lb.ple orelse return false;
                if (pa.ring.ptr != pb.ring.ptr or pa.ring.len != pb.ring.len) return false;
                any = true;
            } else if (lb.ple != null) return false;
        }
        return any;
    }

    pub fn plePull(d: *Dev, st: *State) !void {
        const cur = d.ple_state orelse return;
        if (!pleIs(cur, st)) return;
        d.ple_state = null; // the host is authoritative again, even if a copy below fails
        for (st.layers, d.pledev) |*ls, pd| {
            if (ls.ple) |*ps| if (pd) |p| try d.gpu.get(ps.ring, p.ring);
        }
    }

    /// Pull only layer li's resident PLE ring back to host while keeping d.ple_state intact,
    /// so a single CPU fallback layer stays O(1) without invalidating other GPU PLE layers.
    pub fn plePullLayer(d: *Dev, st: *State, li: usize) !bool {
        const cur = d.ple_state orelse return false;
        if (!pleIs(cur, st)) return false;
        const pd = d.pledev[li] orelse return false;
        if (st.layers[li].ple) |*ps| {
            try d.gpu.get(ps.ring, pd.ring);
            return true;
        }
        return false;
    }

    /// Push layer li's updated host PLE ring back to its resident VRAM ring.
    pub fn plePushLayer(d: *Dev, st: *State, li: usize) !void {
        const cur = d.ple_state orelse return;
        if (!pleIs(cur, st)) return;
        const pd = d.pledev[li] orelse return;
        if (st.layers[li].ple) |*ps| try d.gpu.put(pd.ring, ps.ring);
    }

    /// Drop st's claim on the resident rings without copying: the host was just rewritten
    /// (a reset, a snapshot restore), so the device rings are stale.
    pub fn pleInvalidate(d: *Dev, st: *State) void {
        if (d.ple_state) |cur| if (pleIs(cur, st)) {
            d.ple_state = null;
        };
    }

    /// Layer li's PLE buffers, made once (weights up, ring zeroed: the copy in on sync-in).
    pub fn pleLayer(d: *Dev, c: anytype, p: anytype, ps: anytype, li: usize) !PleDev {
        if (d.pledev[li]) |pd| return pd;
        try d.gpu.segEnd(); // allocations sync the stream: not inside a graph capture
        try d.owned.ensureUnusedCapacity(d.gpa, 8); // (the appends below cannot fail)
        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        const frames = ps.ring.len / H4;
        var made: [8]Ptr = undefined;
        var nmade: usize = 0;
        errdefer for (made[0..nmade]) |x| d.gpu.freeDev(x);
        const A = struct {
            fn f(dv: *Dev, bag: *[8]Ptr, bn: *usize, n: usize) !Ptr {
                const x = try dv.gpu.allocFor(.step, n);
                bag[bn.*] = x;
                bn.* += 1;
                return x;
            }
            fn up(dv: *Dev, bag: *[8]Ptr, bn: *usize, v: []const f32) !Ptr {
                const x = try f(dv, bag, bn, v.len);
                try dv.gpu.put(x, v);
                return x;
            }
        };
        const alloc = A.f;
        const up = A.up;
        const pd: PleDev = .{
            .emb = try alloc(d, &made, &nmade, c.ple_embed_dim + 1), // +1 word for ring pos
            .kv = try alloc(d, &made, &nmade, H4 + H),
            .key1p = try up(d, &made, &nmade, p.key1p),
            .query1p = try up(d, &made, &nmade, p.query1p),
            .conv1p = try up(d, &made, &nmade, p.conv1p),
            .convw = try up(d, &made, &nmade, p.conv),
            .scratch = try alloc(d, &made, &nmade, H4),
            .ring = try alloc(d, &made, &nmade, frames * H4),
            .frames = frames,
        };
        for (made[0..nmade]) |x| d.owned.appendAssumeCapacity(x);
        d.pledev[li] = pd;
        return pd;
    }

    /// Ensure st owns the VRAM PLE rings (pulling any previous state's rings back and
    /// uploading st's rings on first claim or when layer li's device ring was just made).
    pub fn pleClaim(d: *Dev, st: *State, pd: PleDev, ps: *ple.PleState, fresh: bool) !void {
        if (d.ple_state == null or !pleIs(d.ple_state.?, st)) {
            if (d.ple_state) |old| try d.plePull(old);
            for (st.layers, d.pledev) |*ls, pdl| if (ls.ple) |*psl| if (pdl) |pl| {
                try d.gpu.put(pl.ring, psl.ring);
            };
            d.ple_state = st;
        } else if (fresh) {
            try d.gpu.put(pd.ring, ps.ring);
        }
    }

    /// host_ple, the gather's landing buffer, page-locked and mapped for puts by kernel.
    /// Made at the first GPU PLE step only (ZINC_PLE_GPU=1), so handoff keeps its slots for
    /// batch_pp when the PLE core runs on the CPU. With no free handoff slot the puts from
    /// it are copies (Handoff.map does nothing): still correct, just not by kernel.
    fn pleHost(d: *Dev, c: anytype) !void {
        if (d.host_ple.len != 0) return;
        d.host_ple = try hostBuf(d.gpa, &d.pinned[2], @max(1, d.pledev.len * (c.ple_embed_dim + 1)));
        d.gpu.hand.map(d.pinned[2]);
    }

    /// One token's PLE layer on the GPU (ple.zig step without the streams round trips):
    /// gather on the host, the two projections and k_ple_core in VRAM, the ring resident.
    /// False (nothing touched) when this layer cannot run there: the caller takes the CPU path.
    fn pleStep(d: *Dev, c: anytype, st: *State, p: anytype, ps: *ple.PleState, token: u32, li: usize) !bool {
        const gpu = d.gpu;
        if (d.ple_off or hal.metal or hal.hip) return false; // (no k_ple_core on Metal/HIP)
        if (gpu.find(p.key) == null or gpu.find(p.value) == null) return false;
        if (d.k_ple == null) {
            d.k_ple = gpu.func("k_ple_core") catch {
                d.ple_off = true;
                return false;
            };
            d.k_ple_p = gpu.func("k_ple_core_p") catch null;
        }
        const fresh = d.pledev[li] == null;
        const pd = d.pleLayer(c, p, ps, li) catch {
            d.ple_off = true;
            return false;
        };
        try pleHost(d, c);
        if (d.ple_state == null or !pleIs(d.ple_state.?, st)) { // sync this state's rings in
            if (d.ple_state) |old| try d.plePull(old);
            // every layer that has a device ring takes this state's (the others hold the
            // previous state's content: one claim covers them all)
            for (st.layers, d.pledev) |*ls, pdl| if (ls.ple) |*psl| if (pdl) |pl| {
                try gpu.put(pl.ring, psl.ring);
            };
            d.ple_state = st;
        } else if (fresh) {
            // a layer's first GPU step while the claim holds: its ring is new, the host's is
            try gpu.put(pd.ring, ps.ring);
        }
        var H: u32 = @intCast(c.hidden_size);
        const H4 = c.hidden_size * c.hc_count;
        const E = c.ple_embed_dim;
        const hp = d.host_ple[li * (E + 1) ..][0 .. E + 1];
        // the gather on the host, into this layer's page-locked ring: the put is a kernel in
        // the segment (no copy call, no segment end), as host_y's puts are
        ple.gather(c, st, p, ps, token, hp[0..E]);
        @memcpy(st.ple_emb[0..E], hp[0..E]);
        var pos: u32 = @intCast(ps.next);
        hp[E] = @bitCast(pos);
        try gpu.put(pd.emb, hp);
        try gpu.mvDevMany(&.{ p.key, p.value }, pd.emb, pd.kv);
        var streams = d.streams;
        var key = pd.kv;
        var value = off(pd.kv, H4);
        var key1p = pd.key1p;
        var query1p = pd.query1p;
        var conv1p = pd.conv1p;
        var convw = pd.convw;
        var scratch = pd.scratch;
        var ring = pd.ring;
        var frames: u32 = @intCast(pd.frames);
        var hc: u32 = @intCast(c.hc_count);
        var K: u32 = @intCast(p.kernel);
        var dil: u32 = @intCast(p.dilation);
        var eps: f32 = c.rms_norm_eps;
        if (d.k_ple_p) |kp| {
            var pos_ptr = off(pd.emb, E);
            var pa = [_]?*anyopaque{ &streams, &key, &value, &key1p, &query1p, &conv1p, &convw, &scratch, &ring, &pos_ptr, &frames, &H, &hc, &K, &dil, &eps };
            try gpu.launch(kp, .{ hc, 1, 1 }, .{ 1024, 1, 1 }, 0, &pa);
        } else {
            // fallback without k_ple_core_p: ring position changes every token
            try gpu.segEnd();
            const graphs = gpu.graphs_on;
            gpu.graphs_on = false;
            defer gpu.graphs_on = graphs;
            var pa = [_]?*anyopaque{ &streams, &key, &value, &key1p, &query1p, &conv1p, &convw, &scratch, &ring, &pos, &frames, &H, &hc, &K, &dil, &eps };
            try gpu.launch(d.k_ple.?, .{ hc, 1, 1 }, .{ 1024, 1, 1 }, 0, &pa);
        }
        ps.next = (ps.next + 1) % pd.frames;
        d.ple_steps += 1;
        return true;
    }

    fn freeChunk(d: *Dev) void {
        for ([_]*Ptr{ &d.c_raw, &d.c_z, &d.c_a, &d.c_b, &d.c_o, &d.c_qkv }) |p| {
            if (p.* != 0) d.gpu.freeDev(p.*);
            p.* = 0;
        }
        d.cap = 0;
    }

    /// Prefill's GDN recurrence for one layer on the GPU from host projections: they go up
    /// with the layer's state, the tokens run, the head outputs and the state come back.
    pub fn gdnChunk(d: *Dev, c: anytype, li: usize, gs: anytype, n: usize, raw: []const f32, z: []const f32, a: []const f32, b: []const f32, o: []f32) !void {
        const vd = c.num_v_heads * c.v_head_dim;
        const nv = c.num_v_heads;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        try d.gpu.segEnd();
        const graphs = d.gpu.graphs_on;
        d.gpu.graphs_on = false; // the launch count varies with the chunk
        defer d.gpu.graphs_on = graphs;
        try d.ensureChunk(c, n);
        try d.gpu.put(d.c_raw, raw[0 .. n * cd]);
        try d.gpu.put(d.c_z, z[0 .. n * vd]);
        try d.gpu.put(d.c_a, a[0 .. n * nv]);
        try d.gpu.put(d.c_b, b[0 .. n * nv]);
        try d.gdnRun(c, li, gs, n, d.c_raw, d.c_z, d.c_a, d.c_b, d.c_o, d.c_qkv);
        try d.gpu.get(o[0 .. n * vd], d.c_o);
    }

    fn ensureChunk(d: *Dev, c: anytype, n: usize) !void {
        if (n <= d.cap) return;
        const vd = c.num_v_heads * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        // alloc-before-free: the new set first (contents are scratch); on failure
        // drop the old set and fail, so pointers are never left freed-but-set.
        var nb: [6]Ptr = @splat(0);
        const sz = [_]usize{ cd, vd, c.num_v_heads, c.num_v_heads, vd, cd };
        for (&nb, sz) |*p, s| p.* = d.gpu.allocFor(.prefill, n * s) catch |e| {
            hal.noteGrowFail("devstep.ensureChunk", n * s * 4);
            for (nb) |q| if (q != 0) d.gpu.freeDev(q);
            d.freeChunk();
            return e;
        };
        d.freeChunk();
        d.c_raw = nb[0];
        d.c_z = nb[1];
        d.c_a = nb[2];
        d.c_b = nb[3];
        d.c_o = nb[4];
        d.c_qkv = nb[5];
        d.cap = n;
    }

    /// The GDN recurrence over n tokens whose projections are in VRAM (raw, z, a, b are
    /// [n][...]); writes the head outputs to o [n][vd]. The layer's state goes up from gs
    /// first and comes back after.
    pub fn gdnRun(d: *Dev, c: anytype, li: usize, gs: anytype, n: usize, raw: Ptr, zp: Ptr, ap: Ptr, bp: Ptr, op: Ptr, qkv: Ptr) !void {
        const nk = c.num_k_heads;
        const dk = c.k_head_dim;
        const nv = c.num_v_heads;
        const dv = c.v_head_dim;
        const key_dim = nk * dk;
        const vd = nv * dv;
        const cd = 2 * key_dim + vd;
        const gd = d.gdn[li].?;
        if (d.kn == null) d.kn = .{ try d.gpu.func("k_gdn_conv_n"), try d.gpu.func("k_l2norm_n"), try d.gpu.func("k_gdn_head_n") };
        const kn = d.kn.?;
        if (!d.gdn_on_dev) {
            try d.gpu.put(gd.s, gs.s);
            try d.gpu.put(gd.hist, gs.hist);
        }
        // three launches for the whole chunk: conv, the q/k norms, the recurrence
        var rawp = raw;
        var conv = gd.conv;
        var hist = gd.hist;
        var qkvp = qkv;
        var cdu: u32 = @intCast(cd);
        var K: u32 = @intCast(c.conv_kernel);
        var nn: u32 = @intCast(n);
        const conv2d_on = n > 64 and !hal.metal and d.gdn_conv2d_on and !d.k_gdn_conv2d_off;
        if (conv2d_on and d.k_gdn_conv2d == null) {
            const f0 = d.gpu.func("k_gdn_conv_n2d") catch null;
            const f1 = d.gpu.func("k_gdn_hist_n") catch null;
            if (f0 != null and f1 != null) d.k_gdn_conv2d = .{ f0.?, f1.? } else d.k_gdn_conv2d_off = true;
        }
        if (conv2d_on and d.k_gdn_conv2d != null) {
            const c2 = d.k_gdn_conv2d.?;
            var p1 = [_]?*anyopaque{ &rawp, &conv, &hist, &qkvp, &cdu, &K, &nn };
            try d.gpu.launch(c2[0], .{ @intCast((cd + 255) / 256), @intCast((n + 63) / 64), 1 }, .{ 256, 1, 1 }, 0, &p1);
            var ph = [_]?*anyopaque{ &rawp, &hist, &cdu, &K, &nn };
            try d.gpu.launch(c2[1], grid(cd), .{ 256, 1, 1 }, 0, &ph);
        } else {
            var p1 = [_]?*anyopaque{ &rawp, &conv, &hist, &qkvp, &cdu, &K, &nn };
            try d.gpu.launch(kn[0], grid(cd), .{ 256, 1, 1 }, 0, &p1);
        }
        var dku: u32 = @intCast(dk);
        var qs: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));
        var one: f32 = 1.0;
        var nku: u32 = @intCast(nk);
        const nb: u32 = @intCast(@min(1024, std.mem.alignForward(usize, dk, 32)));
        var kp = off(qkv, key_dim);
        var pq = [_]?*anyopaque{ &qkvp, &dku, &qs, &nku, &cdu };
        try d.gpu.launch(kn[1], .{ @intCast(n * nk), 1, 1 }, .{ nb, 1, 1 }, 0, &pq);
        var pk = [_]?*anyopaque{ &kp, &dku, &one, &nku, &cdu };
        try d.gpu.launch(kn[1], .{ @intCast(n * nk), 1, 1 }, .{ nb, 1, 1 }, 0, &pk);
        var s = gd.s;
        var kd: u32 = @intCast(key_dim);
        var zz = zp;
        var aa = ap;
        var bb = bp;
        var aexp = gd.a_exp;
        var dtb = gd.dt_bias;
        var nw = gd.norm;
        var oo = op;
        var dvu: u32 = @intCast(dv);
        var rep: u32 = @intCast(nv / nk);
        var eps: f32 = c.rms_norm_eps;
        var gsl: u32 = if (c.gate_act == .silu) 1 else 0;
        var nvu: u32 = @intCast(nv);
        var ph = [_]?*anyopaque{ &s, &qkvp, &cdu, &kd, &zz, &aa, &bb, &aexp, &dtb, &nw, &oo, &dku, &dvu, &rep, &eps, &gsl, &nvu, &nn };
        const hb: u32 = @intCast(std.mem.alignForward(usize, dv, 32));
        if (dk == 128 and dv == 128 and n > gdn_seq_max and !gdn_seq and !d.gdn_regs) { // chunkwise: prep, state, out
            const nch: u32 = @intCast((n + 63) / 64);
            try d.gdnScratch(nv, n);
            if (d.kc == null) {
                // TF32 (3-MMA, not bit-exact) is opt-in: the default stays the FP32 chunkwise kernels (PR75 review: lossy defaults need a KL check)
                const use_tc = !@import("gpu.zig").tc_off and if (libc.getenv("ZINC_GDN_TC")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
                const tc = if (use_tc) blk: {
                    if (hal.vulkan()) {
                        const p = d.gpu.func("k_gdn_prep_tc") catch break :blk null;
                        const st_f = d.gpu.func("k_gdn_state_tc") catch break :blk null;
                        const o_f = d.gpu.func("k_gdn_out_tc") catch break :blk null;
                        d.kc_st_120 = false;
                        break :blk [3]hal.Func{ p, st_f, o_f };
                    }
                    const p = try d.gpu.func80("k_gdn_prep_tc80") orelse break :blk null;
                    const st120 = try d.gpu.func120("k_gdn_state_tc120");
                    const st_f = st120 orelse (try d.gpu.func80("k_gdn_state_tc80") orelse break :blk null);
                    const o_f = try d.gpu.func80("k_gdn_out_tc80") orelse break :blk null;
                    d.kc_st_120 = st120 != null;
                    break :blk [3]hal.Func{ p, st_f, o_f };
                } else null;
                d.kc = tc orelse .{ try d.gpu.func("k_gdn_prep"), try d.gpu.func("k_gdn_state"), try d.gpu.func("k_gdn_out") };
            }
            const kc = d.kc.?;
            var scr = d.scr;
            var pp = [_]?*anyopaque{ &qkvp, &cdu, &kd, &aa, &bb, &aexp, &dtb, &scr, &rep, &nvu, &nn };
            try d.gpu.launch(kc[0], .{ @intCast(nv), nch, 1 }, .{ 256, 1, 1 }, 0, &pp);
            var ps = [_]?*anyopaque{ &s, &qkvp, &cdu, &kd, &scr, &oo, &rep, &nvu, &nn };
            try d.gpu.launch(kc[1], .{ @intCast(nv), 4, 1 }, .{ 256, 1, 1 }, if (d.kc_st_120) 41472 else 0, &ps);
            var po = [_]?*anyopaque{ &qkvp, &cdu, &kd, &zz, &nw, &scr, &oo, &rep, &nvu, &eps, &gsl, &nn };
            try d.gpu.launch(kc[2], .{ @intCast(nv), nch, 1 }, .{ 256, 1, 1 }, 0, &po);
        } else if (dk == 128 and dv <= 128) { // the state in registers (the real model's shape)
            if (d.k128 == null) d.k128 = try d.gpu.func("k_gdn_head_n128");
            try d.gpu.launch(d.k128.?, .{ @intCast(nv), 1, 1 }, .{ if (hal.vulkan()) 512 else 128, 1, 1 }, 0, &ph); // (Vulkan: head1n's 512)
        } else try d.gpu.launch(kn[2], .{ @intCast(nv), 1, 1 }, .{ hb, 1, 1 }, @intCast(2 * dk * 4), &ph);
        if (!d.gdn_on_dev) {
            try d.gpu.get(gs.s, gd.s);
            try d.gpu.get(gs.hist, gd.hist);
        }
    }

    /// State-only GDN commit over n kept tokens (verify_dev.keep): skips q/o/z/normw/o_all
    /// when dk == 128 and dv <= 128, matching gdnRun's state to the bit. The k norm runs
    /// as gdnRun's launch, not k_gdn_keep_n128's inline copy (rounds differently on sm_61).
    pub fn gdnKeep(d: *Dev, c: anytype, li: usize, gs: anytype, n: usize, raw: Ptr, zp: Ptr, ap: Ptr, bp: Ptr, op: Ptr, qkv: Ptr) !void {
        const nk = c.num_k_heads;
        const dk = c.k_head_dim;
        const nv = c.num_v_heads;
        const dv = c.v_head_dim;
        if (hal.metal or hal.vulkan() or dk != 128 or dv > 128 or !d.gdn_on_dev or (!d.gdn_regs and !gdn_seq and n > gdn_seq_max)) return d.gdnRun(c, li, gs, n, raw, zp, ap, bp, op, qkv);
        const key_dim = nk * dk;
        const cd = 2 * key_dim + nv * dv;
        const gd = d.gdn[li].?;
        if (d.kn == null) d.kn = .{ try d.gpu.func("k_gdn_conv_n"), try d.gpu.func("k_l2norm_n"), try d.gpu.func("k_gdn_head_n") };
        if (d.k_gdn_keep == null) d.k_gdn_keep = try d.gpu.func("k_gdn_keep_n128");
        var rawp = raw;
        var conv = gd.conv;
        var hist = gd.hist;
        var qkvp = qkv;
        var cdu: u32 = @intCast(cd);
        var K: u32 = @intCast(c.conv_kernel);
        var nn: u32 = @intCast(n);
        var p1 = [_]?*anyopaque{ &rawp, &conv, &hist, &qkvp, &cdu, &K, &nn };
        try d.gpu.launch(d.kn.?[0], grid(cd), .{ 256, 1, 1 }, 0, &p1);
        // k_l2norm_n on k alone, as gdnRun (k_gdn_keep_n128 reads the normalized k)
        var dku: u32 = @intCast(dk);
        var one: f32 = 1.0;
        var nku: u32 = @intCast(nk);
        var kp = off(qkv, key_dim);
        var pkq = [_]?*anyopaque{ &kp, &dku, &one, &nku, &cdu };
        try d.gpu.launch(d.kn.?[1], .{ @intCast(n * nk), 1, 1 }, .{ 128, 1, 1 }, 0, &pkq);
        var s = gd.s;
        var kd: u32 = @intCast(key_dim);
        var aa = ap;
        var bb = bp;
        var aexp = gd.a_exp;
        var dtb = gd.dt_bias;
        var dvu: u32 = @intCast(dv);
        var rep: u32 = @intCast(nv / nk);
        var nvu: u32 = @intCast(nv);
        var pk = [_]?*anyopaque{ &s, &qkvp, &cdu, &kd, &aa, &bb, &aexp, &dtb, &dvu, &rep, &nvu, &nn };
        try d.gpu.launch(d.k_gdn_keep.?, .{ @intCast(nv * 2), 1, 1 }, .{ 64, 1, 1 }, 0, &pk);
    }

    /// The attention mirror for this step, or null for the CPU core (made on first use).
    pub fn attnFor(d: *Dev, model: *const Model, st: *const State, n: usize) ?*attn_dev.AttnDev {
        // making or building the mirror syncs the stream: no capture may be open
        d.gpu.segEnd() catch return null;
        if (d.ad == null and !d.ad_failed) {
            d.ad = attn_dev.AttnDev.forModel(d.gpa, d.gpu, &model.cfg, model.layers) catch |e| blk: {
                std.debug.print("gpu attention: {s}, on the CPU instead\n", .{@errorName(e)});
                d.ad_failed = true;
                break :blk null;
            };
            if (d.ad) |a| {
                a.own_cap = d.ad_cap;
                if (d.ad_no_keys) a.keys_ok = false;
            }
        }
        const a = d.ad orelse return null;
        return if (a.readyFor(st, n)) a else null;
    }

    pub fn off(p: Ptr, floats: usize) Ptr {
        return p + floats * 4;
    }

    pub fn grid(n: usize) [3]u32 {
        return .{ @intCast((n + 255) / 256), 1, 1 };
    }

    /// Blocks of 256 threads for one warp per 64 values.
    fn warps64(n: usize) [3]u32 {
        return .{ @intCast((n / 64 + 7) / 8), 1, 1 };
    }

    /// hyper.pre on the GPU: x (in xl) gets the mixed input; inj the inject weights if wanted.
    /// normed_done: addInto already left the streams' norm in d.normed.
    fn pre(d: *Dev, c: anytype, h: *const Hyper, norm: Ptr, with_inject: bool, normed_done: bool) !void {
        const H: u32 = @intCast(c.hidden_size);
        const hc: u32 = @intCast(c.hc_count);
        if (!normed_done) try d.normStreams(c, norm);
        var normed = d.normed;
        if (with_inject) {
            try d.gpu.mvDevMany(&.{ h.down, h.inject.? }, d.normed, d.rank);
        } else try d.gpu.mvDev(h.down, d.normed, d.rank);
        var rank = d.rank;
        var nr: u32 = @intCast(c.hc_lowrank);
        var inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc));
        if (d.fuse_hc and !no_fuse and H % 64 == 0 and try d.gpu.hcUpMix(h.up, d.rank, d.normed, d.xl, hc, inv_hc)) return;
        if (try d.gpu.slotFor(d.rank, nr)) |sl| {
            var xq = sl.xq;
            var xs = sl.xs;
            var p2 = [_]?*anyopaque{ &rank, &xq, &xs, &nr, &inv_hc };
            try d.gpu.launch(d.k.rank_q, warps64(nr), .{ 256, 1, 1 }, 0, &p2);
        } else {
            var p2 = [_]?*anyopaque{ &rank, &nr, &inv_hc };
            try d.gpu.launch(d.k.rank, grid(nr), .{ 256, 1, 1 }, 0, &p2);
        }
        try d.gpu.mvDev(h.up, d.rank, d.gate);
        var gate = d.gate;
        var x = d.xl;
        var hh = H;
        var hcc = hc;
        var one: u32 = 1;
        if (try d.gpu.slotFor(d.xl, H)) |sl| {
            var xq = sl.xq;
            var xs = sl.xs;
            var p3 = [_]?*anyopaque{ &normed, &gate, &x, &xq, &xs, &hh, &hcc };
            try d.gpu.launch(d.k.mix_q, warps64(H), .{ 256, 1, 1 }, 0, &p3);
        } else {
            var p3 = [_]?*anyopaque{ &normed, &gate, &x, &hh, &hcc, &one };
            try d.gpu.launch(d.k.mix, grid(H), .{ 256, 1, 1 }, 0, &p3);
        }
        // the inject weights' activation happens in addInto (k_inject_raw)
    }

    /// pre's first step: d.normed = the streams' group RMS norm (norm), and its int8 copy.
    pub fn normStreams(d: *Dev, c: anytype, norm: Ptr) !void {
        const H: u32 = @intCast(c.hidden_size);
        const hc: u32 = @intCast(c.hc_count);
        var streams = d.streams;
        var nrm = norm;
        var normed = d.normed;
        var group = H;
        var eps: f32 = c.rms_norm_eps;
        var wmod = hc;
        // norm and int8 copy in one launch (each group must split into 64s)
        if (if (H % 64 == 0) try d.gpu.slotFor(d.normed, H * hc) else null) |sl| {
            var xq = sl.xq;
            var xs = sl.xs;
            var fast: u32 = @intFromBool(rms2048);
            var p1 = [_]?*anyopaque{ &streams, &nrm, &normed, &xq, &xs, &group, &eps, &wmod, &fast };
            try d.gpu.launch(d.k.rms_q, .{ hc, 1, 1 }, .{ 1024, 1, 1 }, 0, &p1);
        } else {
            var p1 = [_]?*anyopaque{ &streams, &nrm, &normed, &group, &eps, &wmod };
            try d.gpu.launch(d.k.rms, .{ hc, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
            try d.gpu.quantX(d.normed, H * hc);
        }
    }

    /// streams += the mixer's output (d.y), or with moe_end the MoE block's (d.y plus the
    /// gated shared expert), weighted by the inject weights. Given the next pre's norm, the
    /// same launch leaves its normStreams in d.normed and this returns true (pre skips it).
    pub fn addInto(d: *Dev, c: anytype, moe_end: bool, next_norm: ?Ptr) !bool {
        var streams = d.streams;
        var y = d.y;
        var shy = if (moe_end) d.shy else 0;
        var sc = if (moe_end) d.scale else 0;
        var inj = d.inj;
        var H: u32 = @intCast(c.hidden_size);
        var hc: u32 = @intCast(c.hc_count);
        if (next_norm) |nn| if (!no_fuse and H % 64 == 0) if (try d.gpu.slotFor(d.normed, H * hc)) |sl| {
            var nrm = nn;
            var normed = d.normed;
            var xq = sl.xq;
            var xs = sl.xs;
            var eps: f32 = c.rms_norm_eps;
            var fast: u32 = @intFromBool(rms2048);
            var p = [_]?*anyopaque{ &streams, &y, &shy, &sc, &inj, &nrm, &normed, &xq, &xs, &H, &eps, &hc, &fast };
            try d.gpu.launch(d.k.add_rms_q, .{ hc, 1, 1 }, .{ 1024, 1, 1 }, 0, &p);
            return true;
        };
        if (moe_end) {
            var p = [_]?*anyopaque{ &streams, &y, &shy, &sc, &inj, &H, &hc };
            try d.gpu.launch(d.k.moe_out, grid(H * hc), .{ 256, 1, 1 }, 0, &p);
        } else {
            var p = [_]?*anyopaque{ &streams, &y, &inj, &H, &hc };
            try d.gpu.launch(d.k.inject_raw, grid(H * hc), .{ 256, 1, 1 }, 0, &p);
        }
        return false;
    }

    /// Routing on the GPU for this step's cached layers (xroute.zig), or null: the CPU
    /// routes when something on the host needs its choices, or for lru2.
    fn xrFor(d: *Dev, model: *const Model, st: *const State) !?*xroute.XRoute {
        const x = d.xc orelse return null;
        if (!(xroute.on or xroute.loop) or d.xr_off or cpu_route or serial_shared or d.dfr != null or @import("handoff.zig").sync or hal.metal or hal.vulkan()) return null; // (k_xroute, k_xland: CUDA's)
        if (st.trace != null or route_trace.on() or st.route_hist != null or st.min_expert_w != 0) return null;
        if (x.s.o.policy != .lfu or d.pinned[0].host_ptr == null or d.pinned[1].host_ptr == null) return null;
        // slots to look up, for this model's layers (an MTP head's cache is one resident layer)
        if (x.quota == 0 or x.layers != model.layers.len or x.experts != model.cfg.num_experts) return null;
        try d.gpu.segEnd(); // its allocations sync the stream: no capture may be open
        if (d.xr == null) d.xr = xroute.XRoute.init(d.gpa, d.gpu, model.layers.len, model.cfg.num_experts, model.cfg.hidden_size) catch |e| {
            std.debug.print("gpu routing: {s}, on the CPU instead\n", .{@errorName(e)});
            d.xr_off = true;
            return null;
        };
        if (xroute.loop) if (!(d.xr.?.mapLayers(d.gpu, x, model) catch |e| {
            std.debug.print("gpu loop: {s}, the CPU routes instead\n", .{@errorName(e)});
            d.xr_off = true;
            return null;
        })) return null; // (pages still moving into RAM: the CPU routes this step)
        try d.xr.?.begin(d.gpu, x);
        return d.xr;
    }

    /// n floats from src to dst in VRAM, by kernel (inside the segment).
    fn copyIn(d: *Dev, src: Ptr, dst: Ptr, n: usize) !void {
        var s = src;
        var t = dst;
        var nn: u32 = @intCast(n);
        var p = [_]?*anyopaque{ &s, &t, &nn };
        try d.gpu.launch(try d.gpu.func("k_fetch"), grid(n), .{ 256, 1, 1 }, 0, &p);
    }

    /// First half of the shared expert (reads d.xl -> writes d.sg, d.su, optional d.scale).
    pub fn sharedIn(d: *Dev, c: anytype, m: anytype, scale_done: bool) !void {
        const gpu = d.gpu;
        try gpu.mvDevMany(&.{ m.sh_gate, m.sh_up }, d.xl, d.sg);
        if (!scale_done) {
            gpu.noBarrier();
            try gpu.mvDev(m.sh_scale, d.xl, d.scale);
        }
        _ = c;
    }

    /// Second half of the shared expert (reads d.sg/d.su -> writes d.shy).
    pub fn sharedOut(d: *Dev, c: anytype, m: anytype) !void {
        const gpu = d.gpu;
        if (!no_fuse and c.shared_inter == 512 and try gpu.mvSiluDown(m.sh_down, d.sg, d.su, d.shy)) return;
        var sg = d.sg;
        var su = d.su;
        var S: u32 = @intCast(c.shared_inter);
        if (try gpu.slotFor(d.sg, S)) |sl| {
            var xq = sl.xq;
            var xs = sl.xs;
            var p1 = [_]?*anyopaque{ &sg, &su, &xq, &xs, &S };
            try gpu.launch(d.k.silu_q, warps64(S), .{ 256, 1, 1 }, 0, &p1);
        } else {
            var p1 = [_]?*anyopaque{ &sg, &su, &S };
            try gpu.launch(d.k.silu_mul, grid(S), .{ 256, 1, 1 }, 0, &p1);
        }
        try gpu.mvDev(m.sh_down, d.sg, d.shy);
    }

    /// The shared expert of x (d.xl): d.shy and its gate's input d.scale.
    pub fn shared(d: *Dev, c: anytype, m: anytype, scale_done: bool) !void {
        try d.sharedIn(c, m, scale_done);
        try d.sharedOut(c, m);
    }

    fn gdnLayer(d: *Dev, c: anytype, g: anytype, gd: GdnDev) !void {
        try d.gpu.mvDevMany(&.{ g.qkv, g.z, g.a, g.b }, d.xl, d.raw);
        try d.gdnCore(c, gd);
        try d.gpu.mvDev(g.out, d.o, d.y);
    }

    /// The GDN layer between its projections (d.raw: qkv | z | a | b) and the out projection:
    /// conv, head and d.o's int8 copy, one launch for dk = dv = 128.
    pub fn gdnCore(d: *Dev, c: anytype, gd: GdnDev) !void {
        const nk = c.num_k_heads;
        const dk = c.k_head_dim;
        const nv = c.num_v_heads;
        const dv = c.v_head_dim;
        const key_dim = nk * dk;
        const vd = nv * dv;
        const cd = 2 * key_dim + vd;
        var raw = d.raw;
        if (dk == 128 and dv == 128 and c.conv_kernel <= 8 and nk <= 64 and !old_head and !no_fuse) {
            const sl = try d.gpu.slotFor(d.o, vd);
            var p = [_]Ptr{ gd.s, d.raw, gd.conv, gd.hist, d.cnt, gd.a_exp, gd.dt_bias, gd.norm, d.o, if (sl) |x| x.xq else 0, if (sl) |x| x.xs else 0 };
            var u = [_]u32{ @intCast(cd), @intCast(key_dim), @intCast(c.conv_kernel), @intCast(nv / nk) };
            var eps: f32 = c.rms_norm_eps;
            var gsl: u32 = if (c.gate_act == .silu) 1 else 0;
            var qs: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));
            var pc: [18]?*anyopaque = undefined;
            for (&p, 0..) |*x, i| pc[i] = x;
            for (&u, 11..) |*x, i| pc[i] = x;
            pc[15] = &eps;
            pc[16] = &gsl;
            pc[17] = &qs;
            return d.gpu.launch(d.k.conv_head, .{ @intCast(nv), 1, 1 }, .{ if (hal.vulkan()) @as(u32, 512) else 256, 1, 1 }, 0, &pc);
        }
        var conv = gd.conv;
        var hist = gd.hist;
        var qkv = d.qkv;
        var cdu: u32 = @intCast(cd);
        var K: u32 = @intCast(c.conv_kernel);
        var p1 = [_]?*anyopaque{ &raw, &conv, &hist, &qkv, &cdu, &K };
        try d.gpu.launch(d.k.conv, grid(cd), .{ 256, 1, 1 }, 0, &p1);
        var qp = d.qkv;
        var kp = off(d.qkv, key_dim);
        var dku: u32 = @intCast(dk);
        var qs: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));
        var one: f32 = 1.0;
        const nb: u32 = @intCast(@min(1024, std.mem.alignForward(usize, dk, 32)));
        const fused = dk == 128 and dv == 128 and !old_head; // norms inside the head kernel
        if (!fused) {
            var pq = [_]?*anyopaque{ &qp, &dku, &qs };
            try d.gpu.launch(d.k.l2, .{ @intCast(nk), 1, 1 }, .{ nb, 1, 1 }, 0, &pq);
            var pk = [_]?*anyopaque{ &kp, &dku, &one };
            try d.gpu.launch(d.k.l2, .{ @intCast(nk), 1, 1 }, .{ nb, 1, 1 }, 0, &pk);
        }
        var s = gd.s;
        var vp = off(d.qkv, 2 * key_dim);
        var z = d.z;
        var a = d.ga;
        var b = d.gb;
        var aexp = gd.a_exp;
        var dtb = gd.dt_bias;
        var nw = gd.norm;
        var o = d.o;
        var dvu: u32 = @intCast(dv);
        var rep: u32 = @intCast(nv / nk);
        var eps: f32 = c.rms_norm_eps;
        var gs: u32 = if (c.gate_act == .silu) 1 else 0;
        var ph = [_]?*anyopaque{ &s, &qp, &kp, &vp, &z, &a, &b, &aexp, &dtb, &nw, &o, &dku, &dvu, &rep, &eps, &gs };
        const hb: u32 = @intCast(std.mem.alignForward(usize, dv, 32));
        if (fused) {
            var phn = [_]?*anyopaque{ &s, &qp, &kp, &vp, &z, &a, &b, &aexp, &dtb, &nw, &o, &dku, &dvu, &rep, &eps, &gs, &qs };
            try d.gpu.launch(d.k.head1n, .{ @intCast(nv), 1, 1 }, .{ 512, 1, 1 }, 0, &phn);
        } else try d.gpu.launch(d.k.head, .{ @intCast(nv), 1, 1 }, .{ hb, 1, 1 }, @intCast(2 * dk * 4), &ph);
        try d.gpu.quantX(d.o, vd);
    }

    /// After the step's last wait: the final streams too, if wanted (an MTP head reads them).
    /// The stream is idle, so the copy waits on nothing.
    fn streamsOut(d: *Dev, st: *State) !void {
        if (d.want_streams) try hal.Backend.download(std.mem.sliceAsBytes(st.streams), d.streams, d.gpu.stream);
        if (st.taps) |tp| try tp.fetch(d.gpu, 1);
    }

    /// The expert cache's fills of this step (timed).
    fn fill(d: *Dev, st: *State) !void {
        const t0 = Gpu.now();
        defer st.step_prof.fill += Gpu.now() - t0;
        if (d.xc) |x| {
            x.fill_pool = st.pool;
            try x.flushFills();
        }
    }

    /// One decode step; same result as Model.stepWithOutput.
    pub fn step(d: *Dev, model: *const Model, st: *State, token: u32, want_logits: bool, output: anytype) !?[]const f32 {
        return d.stepFused(model, st, token, want_logits, output, null);
    }

    /// One decode step returning the greedy (argmax) token: the trunk runs as in step
    /// with logits, but k_argmax picks on the device and only the id (4 bytes) comes
    /// down; st.logits is left stale (nobody may read it for this step's row).
    pub fn stepArgmax(d: *Dev, model: *const Model, st: *State, token: u32) !u32 {
        d.greedy_step = true;
        defer d.greedy_step = false;
        _ = try d.stepFused(model, st, token, true, null, null);
        return d.step_id;
    }

    /// An MTP head's input: its normed embedding [H] and normed hidden streams [hc * H],
    /// fused on the GPU as fc_e(emb) + fc_h(each stream) instead of the token's embedding.
    /// hid_dev: the hidden streams are already in d.streams and are normed there (hid unused).
    pub const Fuse = struct { emb: []const f32, hid: []const f32, fc_e: Mat, fc_h: Mat, hid_dev: bool = false };

    /// step, from fused streams when `fuse` is set. Logits steps record in bank `d.bank`
    /// (`d.bank + 2` when `fuse.hid_dev` norms d.streams on-device), and non-logit steps in `d.bank + 1`.
    pub fn stepFused(d: *Dev, model: *const Model, st: *State, token: u32, want_logits: bool, output: anytype, fuse: ?Fuse) !?[]const f32 {
        const c = &model.cfg;
        d.fuse_hc = st.taps == null;
        const H = c.hidden_size;
        const E = c.num_experts;
        const gpu = d.gpu;
        const pinned_xl = d.pinned[0].host_ptr != null;
        const bank_off: usize = if (!want_logits) 1 else if (if (fuse) |f| f.hid_dev else false) 2 else 0;
        gpu.stepBeginAt(d.bank + bank_off);
        errdefer gpu.segAbort(); // no half-recorded segment outlives a failed step
        if (d.dfr) |f| try f.begin(d, model, st);
        errdefer if (d.dfr) |f| f.abort();
        if (fuse) |f| {
            try gpu.put(d.shy, f.emb);
            if (f.hid_dev) {
                // the previous draft's streams are still in d.streams: norm them there,
                // exactly as math.rmsNorm would on the host (k_rms_w keeps its order)
                if (d.k_rms_w == null) d.k_rms_w = try gpu.func("k_rms_w");
                std.debug.assert(d.hid_norm != 0);
                var streams = d.streams;
                var nrm = d.hid_norm;
                var normed = d.normed;
                var n: u32 = @intCast(H * c.hc_count);
                var eps: f32 = c.rms_norm_eps;
                var p = [_]?*anyopaque{ &streams, &nrm, &normed, &n, &eps };
                try gpu.launch(d.k_rms_w.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
            } else try gpu.put(d.normed, f.hid);
            try gpu.mvDev(f.fc_e, d.shy, d.y);
            try gpu.mmDev(f.fc_h, c.hc_count, d.normed, d.streams);
            var streams = d.streams;
            var y = d.y;
            var zero = d.cnt; // zeros between launches: 2 sigmoid(0) = 1, streams += y
            var Hu: u32 = @intCast(H);
            var hc: u32 = @intCast(c.hc_count);
            var p = [_]?*anyopaque{ &streams, &y, &zero, &Hu, &hc };
            try gpu.launch(d.k.inject_raw, grid(H * c.hc_count), .{ 256, 1, 1 }, 0, &p);
        } else {
            st.embed(model.embed, token, st.pos, st.x[0..H]);
            for (0..c.hc_count) |s| @memcpy(st.streams[s * H ..][0..H], st.x[0..H]);
            try gpu.put(d.streams, st.streams);
        }
        if (d.xc) |x| x.beginToken();
        if (st.taps) |tp| try tp.ensureDev(gpu, 1, c.hc_count);
        st.ropeAt(st.pos3(st.pos), st.cos, st.sin);
        const pos = st.pos;
        const ga = if (gpu_attn) d.attnFor(model, st, 1) else null;
        try attn_dev.require(ga, gpu_attn); // ZINC_KV_VRAM_ONLY: never the CPU core
        errdefer if (ga) |a| {
            a.stale = true;
        };
        if (ga) |a| try a.begin(st);
        for (model.layers, st.layers) |*layer, *ls| { // n-gram rows: start reading before layer 0
            if (layer.ple) |*p| ple.prefetch(c, p, &ls.ple.?, token);
        }
        var normed = false; // the last addInto did the next pre's norm
        const ahead = d.ahead.get(d.gpa, model, st, d.xc);
        const xr = if (ahead == null) try d.xrFor(model, st) else null;
        errdefer if (xr) |r| r.release(gpu); // no kernel left waiting for its go
        for (model.layers, st.layers, 0..) |*layer, *ls, li| {
            if (layer.ple) |*p| {
                std.debug.assert(!normed); // (the streams change on the CPU first)
                if (xr) |r| try xroute.drain(d, c, st, r);
                const t0 = Gpu.now();
                const done = if (ple_gpu) try d.pleStep(c, st, p, &ls.ple.?, token, li) else false;
                if (!done) {
                    try gpu.get(st.streams, d.streams);
                    ple.step(c, st, p, &ls.ple.?, token);
                    try gpu.put(d.streams, st.streams);
                }
                st.step_prof.ple += Gpu.now() - t0;
            }
            try d.pre(c, &layer.attn_hc, d.attn_norm[li], true, normed);
            if (st.taps) |tp| try tp.capture(gpu, d.k.mix, li, 1, c.hc_count, d.normed, d.gate, d.streams);
            switch (layer.kind) {
                .linear_attention => try d.gdnLayer(c, &layer.gdn.?, d.gdn[li].?),
                .indexed_attention => {
                    // projections on the GPU, one download, the core on the CPU (or the GPU
                    // with gpu_attn), o on the GPU
                    const a = &layer.attn.?;
                    const q_dim = c.num_heads * c.head_dim;
                    const kv_dim = c.num_kv_heads * c.head_dim;
                    const idn = (c.idx_heads + 1) * c.idx_head_dim;
                    try gpu.mvDevMany(&.{ a.q, a.k, a.v, a.idx }, d.xl, d.proj); // q | k | v | idx
                    if (ga != null and ga.?.has(li)) { // the core on the GPU too: nothing comes back
                        const g = ga.?;
                        try g.layerWithQuant(li, d.proj, d.aout, !no_fuse);
                        if (no_fuse) try gpu.quantX(d.aout, q_dim);
                    } else {
                        const hp = d.host_xl[0 .. 2 * q_dim + 2 * kv_dim + idn];
                        if (xr) |r| try xroute.drain(d, c, st, r);
                        try gpu.getWithPinned(hp, d.proj, pinned_xl);
                        const ao = st.attn_out[0..q_dim];
                        const t0 = Gpu.now();
                        const args = .{ c, st, a, &ls.attn.?, li, hp[0 .. 2 * q_dim], hp[2 * q_dim ..][0..kv_dim], hp[2 * q_dim + kv_dim ..][0..kv_dim], hp[2 * q_dim + 2 * kv_dim ..][0..idn], ao };
                        // keys-only: the GPU picks the groups from its copy of the keys
                        if (ga != null and ga.?.keysOn(li)) try @call(.auto, attn.coreBy, args ++ .{ga.?}) else try @call(.auto, attn.core, args);
                        st.step_prof.mixer += Gpu.now() - t0;
                        try gpu.put(d.aout, ao);
                        try gpu.quantX(d.aout, q_dim);
                    }
                    try gpu.mvDev(a.o, d.aout, d.y);
                },
            }
            normed = try d.addInto(c, false, d.mlp_norm[li]);
            try d.pre(c, &layer.mlp_hc, d.mlp_norm[li], true, normed);
            // router and shared-expert inputs on the GPU; the routed experts on the CPU
            const m = &layer.moe;
            const scale_done = try gpu.mvDevSmallPair(.{ m.router, m.sh_scale }, d.xl, off(d.xl, H));
            if (!scale_done) try gpu.mvDev(m.router, d.xl, off(d.xl, H));
            if (bench_logits) |b| try d.copyIn(off(b, li * E), off(d.xl, H), E);
            const xs = gpu.xslot(d.xl, H);
            const res = if (d.xc) |x| x.resident(li) and m.bp != null and bpx.cacheable(m.bp.?) and !st.bf16_experts and xs != null else false;
            // a resident layer routes on the GPU too, and nothing comes back (the CPU routes
            // when tracing, counting or thinning the experts, or with ZINC_CPU_ROUTE=1)
            const groute = res and !cpu_route and st.trace == null and !route_trace.on() and st.route_hist == null and st.min_expert_w == 0 and moe.routeBiasEps() == 0 and c.top_k <= 32;
            const cached = !res and d.xc != null and d.xc.?.quota > 0 and m.bp != null and bpx.cacheable(m.bp.?) and !st.bf16_experts and xs != null;
            if (cached and xr != null) {
                try xroute.layer(d, c, st, xr.?, li, m);
                const last = li + 1 == model.layers.len;
                const next: ?Ptr = if (last) d.mixer_norm else if (model.layers[li + 1].ple == null) d.attn_norm[li + 1] else null;
                normed = try d.addInto(c, true, next);
                continue;
            }
            // routed as soon as the logits are made
            const tw = Gpu.now();
            if (groute) try d.xc.?.route(off(d.xl, H), E, c.top_k, c.norm_topk_prob) else {
                if (xr) |r| try xroute.drain(d, c, st, r);
                if (res) try gpu.getWithPinned(d.host_xl[H..][0..E], off(d.xl, H), pinned_xl) else try gpu.getWithPinned(d.host_xl[0 .. H + E], d.xl, pinned_xl);
            }
            st.step_prof.wait += Gpu.now() - tw;
            // Submit the shared work before CPU routing or expert work. On GPU-routed resident
            // layers overlap independent Wave 1 launches [route | shared gate/up | expert rot]
            // and Wave 2 [shared down | routed gate/up] without inter-launch Vulkan barriers.
            const vk_overlap = hal.vulkan() and groute and !serial_shared;
            if (!serial_shared and !vk_overlap) {
                try d.shared(c, m, scale_done);
                if (!groute) try gpu.segEnd();
            }
            const nsel = if (groute) 0 else blk: {
                // cached layer, husk routing: the bias sees the cache map as resident
                if (!res and d.xc != null and d.xc.?.quota > 0 and moe.routeBiasEps() > 0) {
                    const xc = d.xc.?;
                    const buf = d.resident_buf;
                    for (0..c.num_experts) |e| buf[e] = xc.s.slot_of[li * c.num_experts + e] >= 0;
                    st.route_resident = buf;
                    st.bias_li = li;
                }
                const before = st.bias_swaps;
                const n = moe.routeSel(c, st, li, d.host_xl[H..][0..E]);
                d.bias_swaps += st.bias_swaps - before;
                break :blk n;
            };
            if (d.xc) |x| x.note(li, if (groute) c.top_k else nsel);
            // deferred experts (defer.zig) move past the immediate ones
            const nim = if (d.dfr) |f| f.split(model, st, li, res, st.moe_sel[0..nsel], st.moe_w[0..nsel]) else nsel;
            const sel = st.moe_sel[0..nim];
            const wts = st.moe_w[0..nim];
            // resident layers need no read-ahead (their experts are in VRAM; GPU routing
            // leaves the CPU without their choices)
            if (!res) if (ahead) |a| a.handoff(li, d.host_xl[0..H], null, st.moe_sel[0..nsel]);
            if (res) {
                const xc = d.xc.?;
                if (vk_overlap) {
                    gpu.noBarrier();
                    try d.sharedIn(c, m, scale_done);
                    gpu.noBarrier();
                    const rin = try expertIn(xc, m, d.xl);
                    try d.sharedOut(c, m);
                    xc.setLayer(m.bp.?);
                    gpu.noBarrier();
                    try xc.runRouted(li, rin[0], rin[1], d.y);
                } else {
                    const rin = try expertIn(xc, m, d.xl);
                    xc.setLayer(m.bp.?);
                    if (groute) try xc.runRouted(li, rin[0], rin[1], d.y) else {
                        var es: [xcache.max_hits]u32 = undefined;
                        for (sel, 0..) |e, i| es[i] = @intCast(e);
                        try xc.runLayer(li, es[0..nsel], wts, rin[0], rin[1], d.y);
                    }
                }
                // defers nothing itself, but the last layer's deferred sum lands here
                if (d.dfr) |f| try f.land(d, li, m, d.host_xl[0..H], &.{}, &.{});
            } else if (d.xc != null and d.xc.?.quota > 0 and m.bp != null and bpx.cacheable(m.bp.?) and !st.bf16_experts and xs != null) {
                // cached experts run on the GPU while the CPU runs the rest
                const xc = d.xc.?;
                // (the GPU sums every expert in routing order: placement changes no bit)
                var hs: [xcache.max_hits]u32 = undefined;
                var cs: [xcache.max_hits]u32 = undefined;
                var codes: [xcache.max_hits]u32 = undefined;
                var nh: u32 = 0;
                var nc: u32 = 0;
                for (sel, wts, 0..) |e, w, j| {
                    if (xc.lookupW(li, e, w)) |slot| {
                        hs[nh] = slot;
                        codes[j] = nh;
                        nh += 1;
                    } else {
                        cs[nc] = e;
                        codes[j] = xcache.XCache.miss_bit | nc;
                        nc += 1;
                    }
                }
                const xin = try expertIn(xc, m, d.xl);
                xc.setLayer(m.bp.?);
                try xc.runEach(hs[0..nh], xin[0], xin[1]);
                // the hits start now, beside the CPU's experts below (a graph segment runs
                // only when it ends); their table rode in by k_fetch, and sumMixed's puts
                // stay inside the next segment (xc's pinned ring, audit D2)
                try gpu.segEnd();
                const t0 = Gpu.now();
                // split-link (tlsplit.zig, ZINC_TL_SPLIT=1): k of the misses' gate_up go to
                // the GPU over PCIe beside the CPU's rest; k=0 is expertRows exactly. The
                // misses keep routing order, and sumMixed sums in that order either way.
                var split_k: usize = 0;
                if (d.tls != null and tlsplit.on and bpx.cacheable(m.bp.?)) {
                    split_k = tlsplit.pick(nc);
                }
                if (split_k > 0) {
                    _ = tlsplit.missRows(c, st, m, d.tls, li, d.host_xl[0..H], cs[0..nc], split_k);
                } else {
                    _ = moe.expertRows(c, st, m, d.host_xl[0..H], cs[0..nc]);
                }
                const rows = st.moe_y[0 .. nc * H];
                st.step_prof.moe += Gpu.now() - t0;
                if (d.dfr) |f| try f.land(d, li, m, d.host_xl[0..H], st.moe_sel[nim..nsel], st.moe_w[nim..nsel]);
                try xc.sumMixed(codes[0..sel.len], wts, rows, d.y);
                for (cs[0..nc]) |e| try xc.missed(li, e, m.bp.?);
            } else {
                const t0 = Gpu.now();
                moe.runExperts(c, st, m, d.host_xl[0..H], sel, wts, d.host_y);
                st.step_prof.moe += Gpu.now() - t0;
                if (d.dfr) |f| try f.land(d, li, m, d.host_xl[0..H], st.moe_sel[nim..nsel], st.moe_w[nim..nsel]);
                try gpu.put(d.y, d.host_y);
            }
            if (ahead) |a| a.release();
            if (serial_shared) try d.shared(c, m, scale_done);
            // the gated shared expert, the inject and the next norm (not past a PLE layer)
            const last = li + 1 == model.layers.len;
            const next: ?Ptr = if (last) d.mixer_norm else if (model.layers[li + 1].ple == null) d.attn_norm[li + 1] else null;
            if (d.dfr) |f| try f.inject(d, c, li);
            normed = try d.addInto(c, true, next);
        }
        if (xr) |r| try xroute.drain(d, c, st, r);
        try d.pre(c, &model.mixer, d.mixer_norm, false, normed);
        st.pos += 1;
        // the new KV rows come down just before the step's last copy
        if (!want_logits) {
            if (ga) |a| try a.send();
            try gpu.getWithPinned(d.host_xl[0..1], d.xl, pinned_xl); // keep the step synchronous
            if (xr) |r| if (xroute.loop) try r.finish(gpu, d.xc.?);
            try d.streamsOut(st);
            if (ga) |a| try a.land(st, pos);
            try d.fill(st);
            return null;
        }
        if (d.qd) |q| if (qch.enabled()) try q.apply(gpu, d.xl, 1);
        const lrow = if (d.logits_dst != 0) d.logits_dst else d.logits;
        d.logits_dst = 0;
        try gpu.mvDev(model.lm_head, d.xl, lrow);
        if (xr) |r| if (xroute.loop) { // the counts while the lm_head runs
            gpu.waiting = true;
            defer gpu.waiting = false;
            try gpu.segEnd();
            try r.finish(gpu, d.xc.?);
        };
        if (d.xc) |x| if (x.decide() > 0) { // staged while the lm_head runs
            gpu.waiting = true; // (the logits' copy waits on this segment)
            defer gpu.waiting = false;
            try gpu.segEnd();
            const t0 = Gpu.now();
            try x.prepFillsPool(st.pool);
            st.step_prof.fill += Gpu.now() - t0;
        };
        if (ga) |a| try a.send();
        const lg = st.logits[0..model.lm_head.rows]; // (an MTP head's draft vocabulary: fewer)
        if (d.greedy_step) {
            // stepArgmax: k_argmax over the row on the device, the id only down
            // (output is null on that path). st.logits stays stale.
            try @import("round_dev.zig").argmax(d, lrow, model.lm_head.rows, 1, d.am_part, d.am_ids);
            if (d.conf_step) {
                const parts = @import("round_dev.zig").argmax_split;
                if (d.k_topconf == null) d.k_topconf = try gpu.func("k_topconf");
                var xp = lrow;
                var ip = d.am_ids;
                var op = d.am_conf;
                var Vu: u32 = @intCast(model.lm_head.rows);
                var p = [_]?*anyopaque{ &xp, &ip, &op, &Vu };
                try gpu.launch(d.k_topconf, .{ parts, 1, 1 }, .{ 1024, 1, 1 }, 0, &p);
                const got = d.host_xl[0 .. 1 + parts];
                try gpu.getWithPinned(got, d.am_conf, pinned_xl);
                d.step_id = @bitCast(got[0]);
                var s: f32 = 0;
                for (got[1..]) |v| s += v;
                d.step_conf = if (s > 0 and std.math.isFinite(s)) 1 / s else 0;
            } else {
                var id_bits: [1]f32 = undefined;
                try gpu.get(&id_bits, d.am_ids);
                d.step_id = @as(u32, @bitCast(id_bits[0]));
            }
            try d.streamsOut(st);
            if (ga) |a| try a.land(st, pos);
            try d.fill(st);
            return null;
        }
        try gpu.get(lg, lrow);
        try d.streamsOut(st);
        if (ga) |a| try a.land(st, pos);
        try d.fill(st);
        if (output) |o| {
            for (o.ids, o.logits) |id, *l| l.* = st.logits[id];
            return o.logits;
        }
        return lg;
    }
};

/// x's int8 copy for the cached experts: R x for rotated ones, else rounded as the CPU does.
fn expertIn(xc: *xcache.XCache, m: anytype, x: Ptr) ![2]Ptr {
    if (m.bp.?.rot) |r| {
        try xc.rot.?.x(x, r.gu_seed);
        xc.rot_seed = r.dn_seed;
        return .{ xc.rot.?.xq, xc.rot.?.xs };
    }
    return xc.quantIn(x);
}

/// n floats of page-locked host memory (ordinary memory if that fails).
pub fn hostBuf(gpa: std.mem.Allocator, ring: *hal.HostRing, n: usize) ![]f32 {
    if (hal.Backend.allocHostRing(n * 4)) |r| {
        ring.* = r;
        const p: [*]f32 = @ptrCast(@alignCast(r.host_ptr.?));
        return p[0..n];
    } else |_| return gpa.alloc(f32, n);
}

/// The VRAM expert cache for bitplane experts: the startup plan's size (placement.zig), else
/// The VRAM expert cache for bitplane experts: the startup plan's size (placement.zig), else
/// what VRAM is left keeping 700 MB, at most 3 GB (ZINC_XCACHE_MB sets it; 0 turns it off).
/// The operator's keep comes off free VRAM, and its cap bounds layers and slots together.
/// Its size decides which experts run on the GPU, not the logits (xexact.cuh replays the
/// CPU's kernels); the default is whole 256 MB steps and min_slots a layer (placement's
/// measurement), and it is printed. The adaptive runtime (xadapt) may later grow 1-7
/// slots; the built cache never does on its own. `zn bench xcache` should price 1-7
/// slots on the real model before any of this becomes a default.
fn makeCache(gpa: std.mem.Allocator, gpu: *Gpu, model: *const Model) !?*xcache.XCache {
    if (model.layers.len == 0 or model.layers[0].moe.bp == null or !gpu.act8) return null;
    const c = &model.cfg;
    const per = xcache.XCache.slotBytesBits(c.hidden_size, c.moe_inter, bpx.widest(model)) * c.num_experts;
    const cap = placement.cacheMax() orelse std.math.maxInt(u64);
    const nres = @min(residentLayers(gpu, model), cap / per);
    const room = ((cap - nres * per) / xcache.slab_bytes * xcache.slab_bytes) >> 20; // MB the slots may take, whole slabs
    const mb: u64 = @min(room, if (libc.getenv("ZINC_XCACHE_MB")) |v| std.fmt.parseInt(u64, std.mem.span(v), 10) catch 0 else if (placement.current) |p| planned(p, gpu, model, nres, per) else blk: {
        const free = gpu.freeVram() -| placement.keepBytes();
        const keep: u64 = 700 << 20;
        break :blk if (free > keep) @min((free - keep) >> 20, 3072, room) / 256 * 256 else 0;
    });
    if (mb == 0 and nres == 0 and !xcache.keep_empty) return null;
    const x = (xcache.XCache.init(gpa, gpu, model.layers.len, c.num_experts, c.hidden_size, c.moe_inter, mb << 20, c.top_k, opts: {
        var o = xcache.envOpts();
        o.res_layers = nres;
        o.bits = bpx.widest(model);
        break :opts o;
    }) catch |e| {
        std.debug.print("expert cache: {d} MB failed ({s}); none\n", .{ mb, @errorName(e) });
        return null;
    }) orelse return null;
    errdefer x.deinit();
    if (model.layers[0].moe.bp.?.rot != null) {
        x.rot = try @import("xrot.zig").XRot.init(gpa, gpu, c.hidden_size, c.moe_inter) orelse {
            x.deinit();
            return null;
        };
    }
    for (model.layers[0..nres], 0..) |*l, li| {
        if (!bpx.cacheable(l.moe.bp.?)) continue; // the cache takes up to 4-bit formats
        x.makeResident(li, l.moe.bp.?, .experts) catch |e| {
            std.debug.print("expert cache: layer {d} not resident ({s})\n", .{ li, @errorName(e) });
            break;
        };
    }
    if (!@import("builtin").is_test) std.debug.print("expert cache: {d} MB, {d} slots a layer; {d} layers' experts resident\n", .{ mb, x.quota, nres });
    if (gpa.alloc(?bpx.Layer, model.layers.len)) |bps| {
        defer gpa.free(bps);
        for (bps, model.layers) |*b, *l| b.* = l.moe.bp;
        @import("xfreq.zig").load(x, bps);
    } else |_| {}
    return x;
}

/// The plan's cache, shrunk if VRAM is short now of the mirror's and MTP head's room
/// still to come (the desktop may have grown since). Pure arithmetic on (plan, free,
/// nres, per, slot) so tests can check plan-vs-built agreement without a GPU.
fn plannedMb(p: placement.Plan, free: u64, nres: usize, per: u64, slot: u64, layers: usize) u64 {
    const keep = placement.headroom + p.keep + p.attn_bytes + placement.mtp_pending + nres * per;
    const mb = @min(p.xcache_mb, (free -| keep) >> 20) / 256 * 256;
    if (nres >= layers) return 0;
    return if ((mb << 20) / slot / (layers - nres) >= placement.min_slots) mb else 0;
}

fn planned(p: placement.Plan, gpu: *Gpu, model: *const Model, nres: usize, per: u64) u64 {
    const slot = xcache.XCache.slotBytesBits(model.cfg.hidden_size, model.cfg.moe_inter, bpx.widest(model));
    return plannedMb(p, gpu.freeVram(), nres, per, slot, model.layers.len);
}

/// Layers whose experts all go to VRAM (ZINC_XRES_LAYERS, else the plan's), as many as
/// fit now beside the room still to come; they come before the cache's slots.
fn residentLayers(gpu: *Gpu, model: *const Model) usize {
    const want: usize = if (libc.getenv("ZINC_XRES_LAYERS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0 else if (placement.current) |p| p.xres_layers else 0;
    if (want == 0) return 0;
    const c = &model.cfg;
    const per = xcache.XCache.slotBytesBits(c.hidden_size, c.moe_inter, bpx.widest(model)) * c.num_experts;
    const keep = placement.headroom + placement.keepBytes() + placement.mtp_pending + (if (placement.current) |p| p.attn_bytes else 0);
    return @min(want, model.layers.len, (gpu.freeVram() -| keep) / per);
}

/// Whether every per-token weight is in VRAM (the device step needs all of them).
pub fn allResident(gpu: *const Gpu, model: *const Model) bool {
    if (gpu.find(model.lm_head) == null) return false;
    for (model.layers) |*l| {
        if (gpu.find(l.moe.router) == null or gpu.find(l.moe.sh_down) == null or gpu.find(l.attn_hc.down) == null) return false;
        if (l.gdn) |g| if (gpu.find(g.qkv) == null or gpu.find(g.out) == null) return false;
    }
    return true;
}

test "Dev defaults: undefined fields are zero or null, not garbage" {
    const t = std.testing;
    const d: Dev = .{};
    try t.expectEqual(@as(usize, 0), d.cap);
    try t.expectEqual(@as(usize, 0), d.scr_cap);
    try t.expectEqual(@as(u64, 0), d.bias_swaps);
    try t.expectEqual(@as(u64, 0), d.ple_steps);
    try t.expectEqual(@as(usize, 0), d.bank);
    try t.expectEqual(@as(u32, 0), d.step_id);
    try t.expect(d.fuse_hc);
    try t.expectEqual(@as(usize, 0), d.host_xl.len);
    try t.expectEqual(@as(usize, 0), d.host_ple.len);
    try t.expectEqual(@as(Ptr, 0), d.scr);
    try t.expectEqual(@as(Ptr, 0), d.hid_norm);
    try t.expectEqual(@as(Ptr, 0), d.logits_dst);
    try t.expectEqual(@as(Ptr, 0), d.am_part);
    try t.expectEqual(@as(Ptr, 0), d.c_raw);
    try t.expectEqual(@as(Ptr, 0), d.pf.streams);
    try t.expectEqual(@as(usize, 0), d.pf.cap);
    try t.expect(d.ad == null);
    try t.expect(d.ad_cap == null);
    try t.expect(d.xc == null);
    try t.expect(d.xpf == null);
    try t.expect(d.pfa == null);
    try t.expect(d.pfs == null);
    try t.expect(d.vf == null);
    try t.expect(d.dfr == null);
    try t.expect(d.qd == null);
    try t.expect(d.xr == null);
    try t.expect(d.ple_state == null);
    try t.expect(d.k_ple == null);
    try t.expect(d.k_argmax == null);
    try t.expect(d.kn == null);
    try t.expect(d.owned.items.len == 0);
    try t.expect(d.pinned[0].host_ptr == null);
    try t.expect(!d.gdn_on_dev);
    try t.expect(!d.want_streams);
    try t.expect(!d.greedy_step);
}

test "plan and planned() agree on what is built (min_slots, 256 MB steps)" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const slot: u64 = 1_359_872;
    const per = slot * 256;
    // generous free VRAM: the built cache is the plan's, slots >= min_slots
    {
        const p = placement.plan(placement.qwen4, 4400 * MiB, null, .{ .ctx = 32768 });
        const built = plannedMb(p, 4400 * MiB, p.xres_layers, per, slot, 40);
        try t.expectEqual(p.xcache_mb, built);
        if (built > 0) try t.expect(built * MiB / slot / (40 - p.xres_layers) >= placement.min_slots);
    }
    // tight now (desktop grew): built is the plan shrunk to whole 256 MB steps, or 0
    // below min_slots - never a 1-7 slot cache (that is xadapt's adaptive path alone)
    {
        const p = placement.plan(placement.qwen4, 4400 * MiB, null, .{ .ctx = 32768 });
        for ([_]u64{ 3000 * MiB, 3500 * MiB, 4000 * MiB }) |free| {
            const built = plannedMb(p, free, p.xres_layers, per, slot, 40);
            try t.expect(built == 0 or built % 256 == 0);
            try t.expect(built <= p.xcache_mb);
            if (built > 0) try t.expect(built * MiB / slot / (40 - p.xres_layers) >= placement.min_slots);
        }
    }
    // the adaptive plan (1-7 slots) is never what devstep builds: planned() zeroes it
    {
        const pa = placement.plan(placement.qwen4, 4250 * MiB, null, .{ .ctx = 32768, .adaptive = true });
        try t.expect(pa.xcache_slots >= 1 and pa.xcache_slots < placement.min_slots);
        try t.expectEqual(@as(u64, 0), plannedMb(pa, 4250 * MiB, pa.xres_layers, per, slot, 40));
    }
}
