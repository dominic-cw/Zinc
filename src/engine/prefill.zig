//! Prompt prefill: a chunk of tokens goes through the model one layer at a time. Every
//! projection multiplies all the chunk's tokens at once, so each weight is read once per
//! chunk (batched on the GPU when resident). Only the small sequential parts run token by
//! token: the GDN recurrence, attention over the cache and the PLE conv ring.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const hyper = @import("hyper.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const ple = @import("ple.zig");
const moe = @import("moe.zig");
const groupRms = @import("math.zig").groupRms;
const Config = @import("config.zig").Config;
const now = @import("gpu.zig").Gpu.now;
const ttft = @import("ttft.zig");
const qch = @import("qch.zig");

/// Per-chunk activations, [n][dim] each.
pub const Chunk = struct {
    streams: []f32,
    normed: []f32,
    rank: []f32,
    gate: []f32,
    xs: []f32,
    ys: []f32,
    injs: []f32,
    raw: []f32,
    z: []f32,
    ga: []f32,
    gb: []f32,
    o: []f32,
    qg: []f32,
    kk: []f32,
    vv: []f32,
    iq: []f32,
    emb: []f32,
    pkey: []f32,
    pval: []f32,
    mb: moe.Batch,

    pub fn init(a: std.mem.Allocator, m: *const Model, n: usize) !Chunk {
        const c = &m.cfg;
        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        const vd = c.num_v_heads * c.v_head_dim;
        const q_dim = c.num_heads * c.head_dim;
        const kv_dim = c.num_kv_heads * c.head_dim;
        const f = struct {
            fn f(al: std.mem.Allocator, k: usize) ![]f32 {
                return al.alloc(f32, @max(1, k));
            }
        }.f;
        return .{
            .streams = try f(a, n * H4),
            .normed = try f(a, n * H4),
            .rank = try f(a, n * c.hc_lowrank),
            .gate = try f(a, n * H4),
            .xs = try f(a, n * H),
            .ys = try f(a, n * H),
            .injs = try f(a, n * c.hc_count),
            .raw = try f(a, n * (2 * c.num_k_heads * c.k_head_dim + vd)),
            .z = try f(a, n * vd),
            .ga = try f(a, n * c.num_v_heads),
            .gb = try f(a, n * c.num_v_heads),
            .o = try f(a, n * @max(vd, q_dim)),
            .qg = try f(a, n * 2 * q_dim),
            .kk = try f(a, n * kv_dim),
            .vv = try f(a, n * kv_dim),
            .iq = try f(a, n * (c.idx_heads + 1) * c.idx_head_dim),
            .emb = try f(a, n * c.ple_embed_dim),
            .pkey = try f(a, n * H4),
            .pval = try f(a, n * H),
            .mb = try moe.Batch.init(a, c, n),
        };
    }
};

pub fn row(buf: []f32, t: usize, dim: usize) []f32 {
    return buf[t * dim ..][0..dim];
}

/// Takes each chunk's tokens and final HC streams ([n][hidden * hc_count]) as the chunk
/// finishes, for an MTP drafter; the rows are valid only during the call.
pub const Sink = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, tokens: []const u32, rows: []const f32) void,

    /// Rows handed to sinks so far (tests check that prefill without one copies none).
    pub var rows_out: usize = 0;

    pub fn put(s: Sink, tokens: []const u32, rows: []const f32) void {
        rows_out += tokens.len;
        s.f(s.ctx, tokens, rows);
    }
};

/// Feed `tokens` into st; afterwards st.x holds the last token's final mix, as after `step`.
/// `streams`, if set, gets each token's final HC streams ([n][hidden * hc_count]); `sink`
/// gets them a chunk at a time.
pub fn run(m: *const Model, st: *State, tokens: []const u32, per: usize, logits: ?[]f32, streams: ?[]f32, sink: ?Sink) !void {
    const t_chunk = ttft.now();
    defer ttft.add(.chunks, t_chunk);
    const pstart = st.prof;
    const bstart = if (st.gpu) |g| g.busy_ns else 0;
    defer ttft.addProf(.{ bstart, pstart.attn, pstart.gdn, pstart.ple, pstart.hyper, pstart.moe }, st.prof, if (st.gpu) |g| g.busy_ns else 0);
    const rt = @import("route_trace.zig");
    const was = rt.prefill;
    rt.prefill = true;
    defer rt.prefill = was;
    // the trunk resident on the GPU when there is one (calibration, per-token logits and
    // a streams buffer use the host path)
    if (st.gdn_round != null and per < tokens.len) return error.RoundChunked; // one pass
    if (st.trunk) |d| {
        if (logits == null and streams == null and st.calib == null and st.gdn_round == null and libc.getenv("ZINC_NO_DEVPREFILL") == null) {
            const start = st.decodeNow();
            const profile = st.decode_profile;
            st.decode_profile = null;
            defer {
                st.decode_profile = profile;
                st.timeDecode(.device, start);
            }
            if (profile) |timing| timing.device_calls += 1;
            const pos0 = st.pos;
            if (@import("prefill_dev.zig").run(m, st, d, tokens, per, sink)) |_| return else |e| {
                // no VRAM even for small chunks, before any ran: the host path (per-matvec GPU)
                if (e != error.NoVramForPrefill or st.pos != pos0) return e;
                std.debug.print("zn: prefill: no VRAM for the GPU-resident trunk's buffers; the host path instead\n", .{});
            }
        }
    }
    const c = &m.cfg;
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    if (st.decode_profile) |profile| profile.host_calls += 1;
    var arena = std.heap.ArenaAllocator.init(st.allocator);
    defer arena.deinit();
    var ch = try Chunk.init(arena.allocator(), m, @min(tokens.len, per));
    ch.mb.prefill = true; // xtier: a real prefill chunk, off the decode decay clock

    const own = st.streams;
    defer st.streams = own;
    var warm: @import("ple_warm.zig").Warm = undefined;
    const warming = warm.begin(m, st, tokens, per);
    defer if (warming) warm.stop();
    var done: usize = 0;
    while (done < tokens.len) {
        if (warming) warm.advance(done);
        const chunk = tokens[done..@min(tokens.len, done + per)];
        const n = chunk.len;
        const p0 = st.pos;
        for (chunk, 0..) |tok, t| {
            st.embed(m.embed, tok, p0 + t, st.x[0..H]);
            for (0..c.hc_count) |s| @memcpy(row(ch.streams, t, H4)[s * H ..][0..H], st.x[0..H]);
        }
        if (st.taps) |tp| try tp.ensure(n);
        try layers(m, st, &ch, chunk, p0);
        if (streams) |out| @memcpy(out[done * H4 ..][0 .. n * H4], ch.streams[0 .. n * H4]);
        if (sink) |s| s.put(chunk, ch.streams[0 .. n * H4]);
        st.streams = row(ch.streams, n - 1, H4);
        if (logits) |all| {
            pre(c, st, &m.mixer, &ch, n, false);
            const V = c.vocab_size;
            const head_start = st.decodeNow();
            if (m.qch) |*q| if (qch.enabled()) q.applyRows(n, ch.xs[0 .. n * H]);
            st.matmat(m.lm_head, n, ch.xs[0 .. n * H], all[done * V ..][0 .. n * V]);
            st.timeDecode(.head, head_start);
            @memcpy(st.x[0..H], row(ch.xs, n - 1, H));
        } else {
            hyper.pre(c, st, &m.mixer, st.x[0..H], null);
        }
        @memcpy(own, st.streams);
        st.pos = p0 + n;
        done += n;
        if (st.chunk_hook) |h| try h.f(h.ctx);
    }
}

/// Every layer over a chunk whose input streams are in ch.streams, from position p0
/// (the MTP head runs its one layer this way too).
pub fn layers(m: *const Model, st: *State, ch: *Chunk, chunk: []const u32, p0: usize) !void {
    for (0..m.layers.len) |li| try layerOne(m, st, li, ch, chunk, p0);
}

/// Layer li over a chunk (its input streams in ch.streams, updated in place).
pub fn layerOne(m: *const Model, st: *State, li: usize, ch: *Chunk, chunk: []const u32, p0: usize) !void {
    const c = &m.cfg;
    const H = c.hidden_size;
    const n = chunk.len;
    const layer = &m.layers[li];
    const ls = &st.layers[li];
    if (layer.ple) |*p| plePart(c, st, p, &ls.ple.?, ch, chunk);
    pre(c, st, &layer.attn_hc, ch, n, true);
    if (st.taps) |tp| for (0..n) |t| tp.put(li, t, row(ch.xs, t, H), row(ch.streams, t, H * c.hc_count));
    switch (layer.kind) {
        .linear_attention => gdnPart(c, st, li, &layer.gdn.?, &ls.gdn.?, ch, n),
        .indexed_attention => try attnPart(c, st, &layer.attn.?, &ls.attn.?, li, ch, n, p0),
    }
    inject(st, H, c.hc_count, ch, n);
    pre(c, st, &layer.mlp_hc, ch, n, true);
    const tm = now();
    moe.batch(c, st, &layer.moe, li, &ch.mb, n, ch.xs[0 .. n * H], ch.ys[0 .. n * H]);
    st.prof.moe += now() - tm;
    inject(st, H, c.hc_count, ch, n);
}

const PreCtx = struct { cfg: *const Config, h: *const hyper.Hyper, ch: *Chunk };

/// hyper.pre for every token: xs gets the mixed input, injs the inject weights.
pub fn pre(cfg: *const Config, st: *State, h: *const hyper.Hyper, ch: *Chunk, n: usize, with_inject: bool) void {
    const t0 = now();
    defer st.prof.hyper += now() - t0;
    const start = st.decodeNow();
    var norm_end = start;
    defer st.timeDecode(.hyper, norm_end);
    const H = cfg.hidden_size;
    const hc = cfg.hc_count;
    const H4 = H * hc;
    const R = cfg.hc_lowrank;
    perToken(st, n, PreCtx{ .cfg = cfg, .h = h, .ch = ch }, struct {
        fn f(x: PreCtx, t: usize) void {
            const HH = x.cfg.hidden_size;
            const W = HH * x.cfg.hc_count;
            groupRms(row(x.ch.streams, t, W), x.h.norm1p, HH, x.cfg.rms_norm_eps, row(x.ch.normed, t, W));
        }
    }.f);
    if (!with_inject) {
        norm_end = st.decodeNow();
        if (st.decode_profile) |profile| profile.final_norm += norm_end - start;
    }
    st.matmat(h.down, n, ch.normed[0 .. n * H4], ch.rank[0 .. n * R]);
    hyper.rankAct(hc, ch.rank[0 .. n * R]);
    st.matmat(h.up, n, ch.rank[0 .. n * R], ch.gate[0 .. n * H4]);
    perToken(st, n, PreCtx{ .cfg = cfg, .h = h, .ch = ch }, struct {
        fn f(x: PreCtx, t: usize) void {
            const HH = x.cfg.hidden_size;
            const k = x.cfg.hc_count;
            hyper.mix(HH, k, row(x.ch.normed, t, HH * k), row(x.ch.gate, t, HH * k), row(x.ch.xs, t, HH));
        }
    }.f);
    if (with_inject) {
        st.matmat(h.inject.?, n, ch.normed[0 .. n * H4], ch.injs[0 .. n * hc]);
        hyper.injectAct(hc, ch.injs[0 .. n * hc]);
    }
}

/// f(ctx, t) for every token of the chunk, across the pool when there is one.
fn perToken(st: *State, n: usize, ctx: anytype, comptime f: anytype) void {
    const C = @TypeOf(ctx);
    const Job = struct {
        c: C,
        fn work(p: *anyopaque, t: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            f(j.c, t);
        }
    };
    var job: Job = .{ .c = ctx };
    if (st.pool) |pl| pl.run(n, &job, Job.work) else for (0..n) |t| Job.work(&job, t);
}

pub fn inject(st: *const State, H: usize, hc: usize, ch: *Chunk, n: usize) void {
    const start = st.decodeNow();
    defer st.timeDecode(.hyper, start);
    for (0..n) |t| hyper.inject(row(ch.streams, t, H * hc), row(ch.ys, t, H), row(ch.injs, t, hc));
}

pub fn plePart(cfg: *const Config, st: *State, p: *const ple.Ple, ps: *ple.PleState, ch: *Chunk, chunk: []const u32) void {
    // a GPU PLE step may hold this state's rings in VRAM (devstep.zig): bring them back
    // first (a no-op unless they are resident for this state)
    if (st.dev orelse st.trunk) |d| d.plePull(st) catch {};
    const start = st.decodeNow();
    defer st.timeDecode(.ple, start);
    const H = cfg.hidden_size;
    const H4 = H * cfg.hc_count;
    const E = cfg.ple_embed_dim;
    const n = chunk.len;
    const t0 = now();
    ple.gatherChunk(cfg, st, p, ps, chunk, ch.emb[0 .. n * E]);
    st.prof.ple += now() - t0;
    st.matmats(&.{ p.key, p.value }, n, ch.emb[0 .. n * E], &.{ ch.pkey[0 .. n * H4], ch.pval[0 .. n * H] });
    const t1 = now();
    ple.coreChunk(cfg, p, ps, st.pool, ch.streams[0 .. n * H4], ch.pkey[0 .. n * H4], ch.pval[0 .. n * H], n, ch.gate[0 .. n * H4]);
    st.prof.ple += now() - t1;
}

fn gdnPart(cfg: *const Config, st: *State, li: usize, g: *const gdn.Gdn, gs: *gdn.GdnState, ch: *Chunk, n: usize) void {
    const start = st.decodeNow();
    defer st.timeDecode(.gdn, start);
    const H = cfg.hidden_size;
    const nv = cfg.num_v_heads;
    const vd = nv * cfg.v_head_dim;
    const cd = 2 * cfg.num_k_heads * cfg.k_head_dim + vd;
    const xs = ch.xs[0 .. n * H];
    st.matmat(g.qkv, n, xs, ch.raw[0 .. n * cd]);
    st.matmat(g.z, n, xs, ch.z[0 .. n * vd]);
    st.matmat(g.a, n, xs, ch.ga[0 .. n * nv]);
    st.matmat(g.b, n, xs, ch.gb[0 .. n * nv]);
    const t0 = now();
    defer st.prof.gdn += now() - t0;
    if (st.gdn_round) |r| {
        r.pass(cfg, st.pool, li, g, gs, ch.raw, ch.z, ch.ga, ch.gb, ch.o);
        return st.matmat(g.out, n, ch.o[0 .. n * vd], ch.ys[0 .. n * H]);
    }
    const on_gpu = if (st.trunk) |d| blk: {
        d.gdnChunk(cfg, li, gs, n, ch.raw, ch.z, ch.ga, ch.gb, ch.o) catch break :blk false;
        break :blk true;
    } else false;
    if (!on_gpu) for (0..n) |t| gdn.core(cfg, st.pool, g, gs, row(ch.raw, t, cd), row(ch.z, t, vd), row(ch.ga, t, nv), row(ch.gb, t, nv), st.gdn_qkv[0..cd], row(ch.o, t, vd));
    st.matmat(g.out, n, ch.o[0 .. n * vd], ch.ys[0 .. n * H]);
}

fn attnPart(cfg: *const Config, st: *State, a: *const attn.Attn, as: *attn.AttnState, li: usize, ch: *Chunk, n: usize, p0: usize) !void {
    const start = st.decodeNow();
    defer st.timeDecode(.attn, start);
    const H = cfg.hidden_size;
    const q_dim = cfg.num_heads * cfg.head_dim;
    const kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const id = (cfg.idx_heads + 1) * cfg.idx_head_dim;
    const xs = ch.xs[0 .. n * H];
    st.matmat(a.q, n, xs, ch.qg[0 .. n * 2 * q_dim]);
    st.matmat(a.k, n, xs, ch.kk[0 .. n * kv_dim]);
    st.matmat(a.v, n, xs, ch.vv[0 .. n * kv_dim]);
    st.matmat(a.idx, n, xs, ch.iq[0 .. n * id]);
    const t0 = now();
    try attn.chunk(cfg, st, a, as, li, p0, n, ch.qg[0 .. n * 2 * q_dim], ch.kk[0 .. n * kv_dim], ch.vv[0 .. n * kv_dim], ch.iq[0 .. n * id], ch.o[0 .. n * q_dim]);
    st.prof.attn += now() - t0;
    st.matmat(a.o, n, ch.o[0 .. n * q_dim], ch.ys[0 .. n * H]);
}
