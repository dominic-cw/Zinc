const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const Config = @import("config.zig").Config;
const mat = @import("mat.zig");
const Mat = mat.Mat;
const matvec = mat.matvec;
const State = @import("state.zig").State;
const Pool = @import("pool.zig").Pool;
const math = @import("math.zig");
const sigmoid = math.sigmoid;
const dot = math.dot;
const axpy = math.axpy;
const rmsNorm = math.rmsNorm;
const rotate = math.rotate;
const selectTopK = math.selectTopK;
const indexer = @import("indexer.zig");
const scoreGroups = indexer.scoreGroups;
const safetensors = @import("../pack/safetensors.zig");
const f32ToBf16 = safetensors.f32ToBf16;
const bf16ToF32 = safetensors.bf16ToF32;
const nvfp4 = @import("../kv/nvfp4.zig");
const int8kv = @import("../kv/int8kv.zig");
const pages = @import("../kv/pages.zig");
const Rows = pages.Rows;

pub const Attn = struct {
    q: Mat, // [heads * 2*hd, H]   per head: [query | output gate]
    k: Mat, // [kv_heads * hd, H]
    v: Mat, // [kv_heads * hd, H]
    o: Mat, // [H, heads * hd]
    q_norm1p: []const f32, // [hd]
    k_norm1p: []const f32, // [hd]
    idx: Mat, // [(idx_heads + 1) * D, H]
    idx_q1p: []const f32, // [D]
    idx_k1p: []const f32, // [D]
};

pub const AttnState = struct {
    k: Rows, // BF16 rows of kv_dim, as the model was trained
    v: Rows,
    kf: Rows, // the same in f32 when State.kv_f32 (reference checks)
    vf: Rows,
    k4: Rows, // NVFP4 rows (kv_heads each) when State.kv_codec == .nvfp4
    v4: Rows,
    k8: Rows, // int8 rows when State.kv_codec == .int8
    v8: Rows,
    groups: Rows, // f32 rows of D: the pooled index key of each complete group
    tail: []f32, // [D] running sum of the unfinished group
    tail_n: usize = 0,
    tail_pos3: [3]i64 = .{ 0, 0, 0 }, // rope position of the unfinished group's first token

    pub fn init(c: *const Config, tail: []f32) AttnState {
        const kv_dim = c.num_kv_heads * c.head_dim;
        const r4 = c.num_kv_heads * nvfp4.rowBytes(c.head_dim);
        const r8 = if (c.head_dim % int8kv.blk == 0) c.num_kv_heads * int8kv.rowBytes(c.head_dim) else 0;
        return .{ .k = .init(2 * kv_dim), .v = .init(2 * kv_dim), .kf = .init(4 * kv_dim), .vf = .init(4 * kv_dim), .k4 = .init(r4), .v4 = .init(r4), .k8 = .init(r8), .v8 = .init(r8), .groups = .init(4 * c.idx_head_dim), .tail = tail };
    }

    /// The KV tables, every codec's.
    pub fn rows(as: *AttnState) [8]*Rows {
        return .{ &as.k, &as.v, &as.kf, &as.vf, &as.k4, &as.v4, &as.k8, &as.v8 };
    }

    /// The KV tables and the index keys: what a snapshot forks.
    pub fn tables(as: *AttnState) [9]*Rows {
        return as.rows() ++ [_]*Rows{&as.groups};
    }

    pub fn deinit(as: *AttnState, alloc: std.mem.Allocator) void {
        for (as.tables()) |r| r.deinit(alloc);
    }

    /// Keep the first n tokens' KV rows (index groups are the caller's).
    pub fn truncate(as: *AttnState, n: usize) void {
        for (as.rows()) |r| r.truncate(n);
    }

    /// Bytes of KV and index key pages held (shared ones too).
    pub fn heldBytes(as: *AttnState) usize {
        var n: usize = 0;
        for (as.tables()) |r| n += r.heldBytes();
        return n;
    }
};

pub fn step(c: *const Config, st: *State, a: *const Attn, as: *AttnState, li: usize, x: []const f32, out: []f32) !void {
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const qg = st.attn_qg[0 .. 2 * q_dim];
    const kk = st.attn_k[0..kv_dim];
    const vv = st.attn_v[0..kv_dim];
    const iq = st.idx_qk[0 .. (c.idx_heads + 1) * c.idx_head_dim];
    st.matvecs(&.{ a.q, a.k, a.v, a.idx }, x, &.{ qg, kk, vv, iq });
    try core(c, st, a, as, li, qg, kk, vv, iq, st.attn_out[0..q_dim]);
    st.matvec(a.o, st.attn_out[0..q_dim], out);
}

/// One token's attention at st.pos from its projections (qg = q x, kk, vv, iq = idx x;
/// kk and iq are normed and rotated in place). Writes the gated head outputs to attn_out.
pub fn core(c: *const Config, st: *State, a: *const Attn, as: *AttnState, li: usize, qg: []const f32, kk: []f32, vv: []const f32, iq: []f32, attn_out: []f32) !void {
    return coreBy(c, st, a, as, li, qg, kk, vv, iq, attn_out, null);
}

/// core with the groups picked by `by` past the budget: by.pick(li, groups, iq, sel) (the
/// GPU's copy of the keys, attn_dev.pick); null: scored here.
pub fn coreBy(c: *const Config, st: *State, a: *const Attn, as: *AttnState, li: usize, qg: []const f32, kk: []f32, vv: []const f32, iq: []f32, attn_out: []f32, by: anytype) !void {
    const q_dim = c.num_heads * c.head_dim;
    const q = st.attn_q[0..q_dim];
    const gate = st.attn_gate[0..q_dim];
    try prep(c, st, a, as, qg, kk, vv, iq, q, gate);
    const alloc = st.allocator;
    const D = c.idx_head_dim;
    const ih = c.idx_heads;
    const gsz = c.idx_group;

    const n_tok = st.pos + 1;
    const n_groups = n_tok / gsz;
    const budget_groups = c.idx_budget / gsz;
    const sel = st.idx_sel[0..@min(n_groups, budget_groups)];
    if (n_groups <= budget_groups) {
        for (sel, 0..) |*s, i| s.* = @intCast(i);
    } else if (@TypeOf(by) != @TypeOf(null)) {
        try by.pick(li, &as.groups, iq[0 .. ih * D], sel);
    } else {
        try st.idx_scores.resize(alloc, n_groups);
        const scores = st.idx_scores.items;
        scoreGroups(st.pool, iq[0 .. ih * D], .of(&as.groups, D), ih, D, scores);
        selectTopK(scores, sel);
    }
    traceGroups(c, st, li, sel);
    finish(c, st, as, st.pool, sel, n_tok, q, gate, st.attn_w, attn_out);
}

/// A token's sequential part at st.pos (st.cos/sin set): q normed and rotated and the gate
/// out of qg, the key normed, rotated and cached, the index key added to the open group.
fn prep(c: *const Config, st: *State, a: *const Attn, as: *AttnState, qg: []const f32, kk: []f32, vv: []const f32, iq: []f32, q: []f32, gate: []f32) !void {
    const nh = c.num_heads;
    const nkv = c.num_kv_heads;
    const hd = c.head_dim;
    const rot = c.rotary_dim;
    const eps = c.rms_norm_eps;
    const alloc = st.allocator;

    if (q.len > 0) for (0..nh) |h| { // (empty: the GPU's, chunkPrep)
        const qh = q[h * hd ..][0..hd];
        @memcpy(qh, qg[h * 2 * hd ..][0..hd]);
        @memcpy(gate[h * hd ..][0..hd], qg[h * 2 * hd + hd ..][0..hd]);
        rmsNorm(qh, a.q_norm1p, eps);
        rotate(qh[0..rot], st.cos, st.sin);
    };

    for (0..nkv) |h| {
        const kh = kk[h * hd ..][0..hd];
        rmsNorm(kh, a.k_norm1p, eps);
        rotate(kh[0..rot], st.cos, st.sin);
    }
    if (st.kv_f32) {
        @memcpy(try rowOf(f32, &as.kf, alloc), kk);
        @memcpy(try rowOf(f32, &as.vf, alloc), vv);
    } else if (st.kv_codec == .nvfp4) {
        try putNvfp4(alloc, as, st.pos, hd, kk, vv);
    } else if (st.kv_codec == .int8) {
        try putInt8(alloc, as, st.pos, hd, kk, vv);
    } else {
        for (try rowOf(u16, &as.k, alloc), kk) |*d, x| d.* = f32ToBf16(x);
        for (try rowOf(u16, &as.v, alloc), vv) |*d, x| d.* = f32ToBf16(x);
    }

    const D = c.idx_head_dim;
    const ih = c.idx_heads;
    const gsz = c.idx_group;
    for (0..ih) |h| {
        const qh = iq[h * D ..][0..D];
        rmsNorm(qh, a.idx_q1p, eps);
        rotate(qh[0..rot], st.cos, st.sin);
    }
    if (as.tail_n == 0) as.tail_pos3 = st.pos3(st.pos); // a group rotates by its first token
    for (as.tail, iq[ih * D ..][0..D]) |*t, kv| t.* += kv;
    as.tail_n += 1;
    if (as.tail_n == gsz) {
        const inv_g = 1.0 / @as(f32, @floatFromInt(gsz));
        for (as.tail) |*t| t.* *= inv_g;
        rmsNorm(as.tail, a.idx_k1p, eps);
        st.ropeAt(as.tail_pos3, st.cos2, st.sin2);
        rotate(as.tail[0..rot], st.cos2, st.sin2);
        @memcpy(try rowOf(f32, &as.groups, alloc), as.tail);
        @memset(as.tail, 0.0);
        as.tail_n = 0;
    }
}

pub fn traceGroups(c: *const Config, st: *const State, li: usize, sel: []const u32) void {
    const budget_groups = c.idx_budget / c.idx_group;
    if (st.trace) |tr| {
        if (tr.groups) |tg| {
            const rowv = tg[li * budget_groups ..][0..budget_groups];
            @memset(rowv, -1);
            for (sel, 0..) |s, i| rowv[i] = @intCast(s);
        }
    }
}

/// Gated attention of token n_tok - 1 over the groups sel and the open tail.
fn finish(c: *const Config, st: *const State, as: *const AttnState, pool: ?*Pool, sel: []const u32, n_tok: usize, q: []const f32, gate: []const f32, w: []f32, attn_out: []f32) void {
    const gsz = c.idx_group;
    const tail_start = n_tok / gsz * gsz;
    const n_vis = sel.len * gsz + (n_tok - tail_start);
    // pool and w come from the caller: chunk() runs finish from several tasks at once
    const nkv = c.num_kv_heads;
    const hd = c.head_dim;
    if (st.kv_f32) {
        attend(Paged(f32, .bf16), .of(&as.kf, &as.vf, nkv, hd), c, pool, sel, n_tok, tail_start, q, w, n_vis, attn_out);
    } else if (st.kv_codec == .nvfp4) {
        attend(Paged(u8, .nvfp4), .of(&as.k4, &as.v4, nkv, hd), c, pool, sel, n_tok, tail_start, q, w, n_vis, attn_out);
    } else if (st.kv_codec == .int8) {
        attend(Paged(u8, .int8), .of(&as.k8, &as.v8, nkv, hd), c, pool, sel, n_tok, tail_start, q, w, n_vis, attn_out);
    } else {
        attend(Paged(u16, .bf16), .of(&as.k, &as.v, nkv, hd), c, pool, sel, n_tok, tail_start, q, w, n_vis, attn_out);
    }
    for (attn_out, gate) |*o, g| o.* *= sigmoid(g);
}

/// Groups token `pos` attends: all closed ones up to the budget.
fn nSel(c: *const Config, pos: usize) usize {
    return @min((pos + 1) / c.idx_group, c.idx_budget / c.idx_group);
}

/// ZINC_IDX_SEQ=1 (or this): prefill attention runs core token by token.
pub var idx_seq = false;

/// Whether a chunk of n tokens selects all at once (chunkSelect), not token by token.
pub fn batched(n: usize) bool {
    return !(idx_seq or n < 4 or libc.getenv("ZINC_IDX_SEQ") != null);
}

/// A prefill chunk's attention: n tokens from position p0, one row each in qg, kk, vv, iq
/// and out (core's slices). Norms, rope, the cache and the index groups go token by token;
/// then the indexer selects for the whole chunk and blocks of tokens attend in parallel.
pub fn chunk(c: *const Config, st: *State, a: *const Attn, as: *AttnState, li: usize, p0: usize, n: usize, qg: []f32, kk: []f32, vv: []const f32, iq: []f32, out: []f32) !void {
    _ = try chunkBy(c, st, a, as, li, p0, n, qg, kk, vv, iq, out, null);
}

/// chunk with the groups picked by `by` (n >= 4): by.chunkSel(li, groups, p0, n, iq, sel)
/// (the GPU's, pf_sel.zig); null: indexer.selectChunk. If by has attend(li, as, p0, n, q,
/// sel) and it returns true, that attended (out untouched): true back.
pub fn chunkBy(c: *const Config, st: *State, a: *const Attn, as: *AttnState, li: usize, p0: usize, n: usize, qg: []f32, kk: []f32, vv: []const f32, iq: []f32, out: []f32, by: anytype) !bool {
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const D = c.idx_head_dim;
    const id = (c.idx_heads + 1) * D;
    const gsz = c.idx_group;
    const kb = c.idx_budget / gsz;
    if (!batched(n)) { // few tokens: pool over groups
        for (0..n) |t| {
            st.pos = p0 + t;
            st.ropeAt(st.pos3(st.pos), st.cos, st.sin);
            try core(c, st, a, as, li, qg[t * 2 * q_dim ..][0 .. 2 * q_dim], kk[t * kv_dim ..][0..kv_dim], vv[t * kv_dim ..][0..kv_dim], iq[t * id ..][0..id], out[t * q_dim ..][0..q_dim]);
        }
        return false;
    }
    const alloc = st.allocator;
    const q = try alloc.alloc(f32, 2 * n * q_dim); // [n][q_dim] q, then [n][q_dim] gates
    defer alloc.free(q);
    const gate = q[n * q_dim ..];
    const sel = try alloc.alloc(u32, n * kb);
    defer alloc.free(sel);
    if (@TypeOf(by) != @TypeOf(null)) {
        try chunkPrep(c, st, a, as, p0, n, qg, kk, vv, iq, q, null);
        try by.chunkSel(li, &as.groups, p0, n, iq, sel);
        if (@hasDecl(@typeInfo(@TypeOf(by)).pointer.child, "attend")) {
            if (try by.attend(li, as, p0, n, q, sel)) return true;
        }
    } else try chunkSelect(c, st, a, as, li, p0, n, qg, kk, vv, iq, q, sel);

    // blocks of tokens over the pool, each with its own softmax weights
    const blocks = @min(n, if (st.pool) |pl| 4 * (pl.threads.len + 1) else 1);
    const wn = st.attn_w.len;
    const w = try alloc.alloc(f32, blocks * wn);
    defer alloc.free(w);
    const Job = struct {
        c: *const Config,
        st: *const State,
        as: *const AttnState,
        p0: usize,
        n: usize,
        blocks: usize,
        kb: usize,
        sel: []const u32,
        q: []const f32,
        gate: []const f32,
        w: []f32,
        out: []f32,
        fn work(p: *anyopaque, b: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const qd = j.c.num_heads * j.c.head_dim;
            const wn_ = j.st.attn_w.len;
            for (b * j.n / j.blocks..(b + 1) * j.n / j.blocks) |t| {
                const pos = j.p0 + t;
                const s = j.sel[t * j.kb ..][0..nSel(j.c, pos)];
                finish(j.c, j.st, j.as, null, s, pos + 1, j.q[t * qd ..][0..qd], j.gate[t * qd ..][0..qd], j.w[b * wn_ ..][0..wn_], j.out[t * qd ..][0..qd]);
            }
        }
    };
    var job: Job = .{ .c = c, .st = st, .as = as, .p0 = p0, .n = n, .blocks = blocks, .kb = kb, .sel = sel, .q = q, .gate = gate, .w = w, .out = out };
    if (st.pool) |pl| pl.run(blocks, &job, Job.work) else Job.work(&job, 0);
    return false;
}

/// The chunk's norms, rope, cache rows and index groups token by token, then the indexer's
/// selection for all of it: q gets [n][q_dim] queries then [n][q_dim] gates, sel [n][kb]
/// groups (token t's first nSel). What attends next is the caller's (n >= 4).
pub fn chunkSelect(c: *const Config, st: *State, a: *const Attn, as: *AttnState, li: usize, p0: usize, n: usize, qg: []f32, kk: []f32, vv: []const f32, iq: []f32, q: []f32, sel: []u32) !void {
    try chunkPrep(c, st, a, as, p0, n, qg, kk, vv, iq, q, null);
    try chunkSelPart(c, st, as, li, p0, n, iq, sel, 0, n);
}

/// chunkSelect's first part: the n tokens' norms, rope, cache rows and group keys. With
/// tab the queries are the GPU's (pf_attn qprep): tab gets each token's cos then sin
/// ([n][rotary_dim]), qg and q go untouched.
pub fn chunkPrep(c: *const Config, st: *State, a: *const Attn, as: *AttnState, p0: usize, n: usize, qg: []f32, kk: []f32, vv: []const f32, iq: []f32, q: []f32, tab: ?[]f32) !void {
    if (tab) |tb| if (st.pool != null and !st.kv_f32 and st.kv_codec == .bf16 and n >= 64 and c.rotary_dim / 2 == st.inv_freq.len and parOn())
        return chunkPrepPar(c, st, a, as, p0, n, kk, vv, iq, tb);
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const id = (c.idx_heads + 1) * c.idx_head_dim;
    const r2 = c.rotary_dim / 2;
    for (0..n) |t| {
        st.pos = p0 + t;
        st.ropeAt(st.pos3(st.pos), st.cos, st.sin);
        if (tab) |tb| {
            @memcpy(tb[t * 2 * r2 ..][0..r2], st.cos[0..r2]);
            @memcpy(tb[t * 2 * r2 + r2 ..][0..r2], st.sin[0..r2]);
        }
        const qt = if (tab == null) q[t * q_dim ..][0..q_dim] else q[0..0];
        const gt = if (tab == null) q[(n + t) * q_dim ..][0..q_dim] else q[0..0];
        try prep(c, st, a, as, qg[t * 2 * q_dim ..][0 .. 2 * q_dim], kk[t * kv_dim ..][0..kv_dim], vv[t * kv_dim ..][0..kv_dim], iq[t * id ..][0..id], qt, gt);
    }
}

fn parOn() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("ZINC_PREP_PAR")) |e| !std.mem.eql(u8, std.mem.span(e), "0") else true;
    return S.v.?;
}

/// chunkPrep for the GPU's queries (tab), a BF16 KV: the rope table, K's and the index
/// queries' norms and rotations and the BF16 rows on the pool (a task 32 tokens, the rows
/// reserved first: pages, they do not move); the index key groups (a running tail) after.
fn chunkPrepPar(c: *const Config, st: *State, a: *const Attn, as: *AttnState, p0: usize, n: usize, kk: []f32, vv: []const f32, iq: []f32, tab: []f32) !void {
    const kv_dim = c.num_kv_heads * c.head_dim;
    const id = (c.idx_heads + 1) * c.idx_head_dim;
    const r2 = c.rotary_dim / 2;
    const alloc = st.allocator;
    const rows = try alloc.alloc([2][]u16, n);
    defer alloc.free(rows);
    for (rows) |*r| r.* = .{ try rowOf(u16, &as.k, alloc), try rowOf(u16, &as.v, alloc) };
    const per = 32;
    const Ctx = struct {
        c: *const Config,
        st: *const State,
        a: *const Attn,
        p0: usize,
        n: usize,
        kk: []f32,
        vv: []const f32,
        iq: []f32,
        tab: []f32,
        rows: [][2][]u16,
        kv_dim: usize,
        id: usize,
        r2: usize,
        fn work(x: *anyopaque, k: usize) void {
            const j: *@This() = @ptrCast(@alignCast(x));
            const cc = j.c;
            const hd = cc.head_dim;
            const rot = cc.rotary_dim;
            const D = cc.idx_head_dim;
            for (k * per..@min(j.n, (k + 1) * per)) |t| {
                const cs = j.tab[t * 2 * j.r2 ..][0..j.r2];
                const sn = j.tab[t * 2 * j.r2 + j.r2 ..][0..j.r2];
                j.st.ropeAt(j.st.pos3(j.p0 + t), cs, sn);
                const kt = j.kk[t * j.kv_dim ..][0..j.kv_dim];
                for (0..cc.num_kv_heads) |h| {
                    const kh = kt[h * hd ..][0..hd];
                    rmsNorm(kh, j.a.k_norm1p, cc.rms_norm_eps);
                    rotate(kh[0..rot], cs, sn);
                }
                for (j.rows[t][0], kt) |*d, v| d.* = f32ToBf16(v);
                for (j.rows[t][1], j.vv[t * j.kv_dim ..][0..j.kv_dim]) |*d, v| d.* = f32ToBf16(v);
                const qt = j.iq[t * j.id ..][0..j.id];
                for (0..cc.idx_heads) |h| {
                    const qh = qt[h * D ..][0..D];
                    rmsNorm(qh, j.a.idx_q1p, cc.rms_norm_eps);
                    rotate(qh[0..rot], cs, sn);
                }
            }
        }
    };
    var ctx: Ctx = .{ .c = c, .st = st, .a = a, .p0 = p0, .n = n, .kk = kk, .vv = vv, .iq = iq, .tab = tab, .rows = rows, .kv_dim = kv_dim, .id = id, .r2 = r2 };
    st.pool.?.run((n + per - 1) / per, &ctx, Ctx.work);
    // the index keys' groups in order (prep's tail)
    const D = c.idx_head_dim;
    const ih = c.idx_heads;
    const gsz = c.idx_group;
    for (0..n) |t| {
        if (as.tail_n == 0) as.tail_pos3 = st.pos3(p0 + t);
        for (as.tail, iq[t * id + ih * D ..][0..D]) |*tl, kv| tl.* += kv;
        as.tail_n += 1;
        if (as.tail_n == gsz) {
            const inv_g = 1.0 / @as(f32, @floatFromInt(gsz));
            for (as.tail) |*tl| tl.* *= inv_g;
            rmsNorm(as.tail, a.idx_k1p, c.rms_norm_eps);
            st.ropeAt(as.tail_pos3, st.cos2, st.sin2);
            rotate(as.tail[0..c.rotary_dim], st.cos2, st.sin2);
            @memcpy(try rowOf(f32, &as.groups, alloc), as.tail);
            @memset(as.tail, 0.0);
            as.tail_n = 0;
        }
    }
    st.pos = p0 + n - 1;
    st.ropeAt(st.pos3(st.pos), st.cos, st.sin); // (as the loop left them)
}

/// The groups of tokens [from, from + cnt) of a prepared chunk of n (chunkPrep).
pub fn chunkSelPart(c: *const Config, st: *State, as: *AttnState, li: usize, p0: usize, n: usize, iq: []const f32, sel: []u32, from: usize, cnt: usize) !void {
    const D = c.idx_head_dim;
    const id = (c.idx_heads + 1) * D;
    const kb = c.idx_budget / c.idx_group;
    try indexer.selectChunk(st.pool, st.allocator, iq[from * id ..], id, .of(&as.groups, D), c.idx_heads, D, p0 + from, cnt, c.idx_group, kb, sel[from * kb ..]);
    if (from + cnt == n) traceGroups(c, st, li, sel[(n - 1) * kb ..][0..nSel(c, p0 + n - 1)]);
}

/// A new row after the last, as T.
fn rowOf(comptime T: type, r: *Rows, alloc: std.mem.Allocator) ![]T {
    return @alignCast(std.mem.bytesAsSlice(T, try r.put(alloc, r.len)));
}

const V16 = @Vector(16, f32);
const U16 = @Vector(16, u32);

fn widen(b: *const [16]u16) V16 {
    const u: @Vector(16, u16) = b.*;
    return @bitCast(@as(U16, u) << @splat(16));
}

fn dotBf16(a: []const f32, b: []const u16) f32 {
    var acc: V16 = @splat(0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) acc += @as(V16, a[i..][0..16].*) * widen(b[i..][0..16]);
    var s = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += a[i] * bf16ToF32(b[i]);
    return s;
}

fn axpyBf16(w: f32, b: []const u16, y: []f32) void {
    const wv: V16 = @splat(w);
    var i: usize = 0;
    while (i + 16 <= y.len) : (i += 16) y[i..][0..16].* = @as(V16, y[i..][0..16].*) + wv * widen(b[i..][0..16]);
    while (i < y.len) : (i += 1) y[i] += w * bf16ToF32(b[i]);
}

/// NVFP4 KV: each token's K and V head rows are encoded once (nvfp4.encodeRow, from the
/// f32 rows, not BF16) and attend() dots against the codes, so nothing is dequantized but
/// the rows a token reads, and those only in registers. No BF16 window: results depend
/// only on the stored bytes, so a restored snapshot continues identically.
/// Row `pos` is written in place, so a rewind that only moved st.pos (mtp) stays right.
fn putNvfp4(alloc: std.mem.Allocator, as: *AttnState, pos: usize, hd: usize, kk: []const f32, vv: []const f32) !void {
    if (hd % nvfp4.blk != 0) return error.UnsupportedHeadDim;
    const rb = nvfp4.rowBytes(hd);
    const ko = try as.k4.put(alloc, pos);
    const vo = try as.v4.put(alloc, pos);
    for (0..kk.len / hd) |h| {
        nvfp4.encodeRow(kk[h * hd ..][0..hd], ko[h * rb ..][0..rb]);
        nvfp4.encodeRow(vv[h * hd ..][0..hd], vo[h * rb ..][0..rb]);
    }
}

/// Int8 KV, as putNvfp4.
fn putInt8(alloc: std.mem.Allocator, as: *AttnState, pos: usize, hd: usize, kk: []const f32, vv: []const f32) !void {
    if (hd % int8kv.blk != 0) return error.UnsupportedHeadDim;
    const rb = int8kv.rowBytes(hd);
    const ko = try as.k8.put(alloc, pos);
    const vo = try as.v8.put(alloc, pos);
    for (0..kk.len / hd) |h| {
        int8kv.encodeRow(kk[h * hd ..][0..hd], ko[h * rb ..][0..rb]);
        int8kv.encodeRow(vv[h * hd ..][0..hd], vo[h * rb ..][0..rb]);
    }
}

/// KV cache bytes per token per attention layer (K and V, every KV head).
pub fn kvBytesPerToken(codec: @import("state.zig").KvCodec, hd: usize, kv_heads: usize) usize {
    return 2 * kv_heads * switch (codec) {
        .bf16 => hd * 2,
        .nvfp4 => nvfp4.rowBytes(hd),
        .int8 => int8kv.rowBytes(hd),
    };
}

/// K and V rows through page tables: token t is row t & mask of page t >> shift. T is the
/// element: u16 BF16, f32, or u8 coded rows (NVFP4, or int8 when codec is .int8).
pub fn Paged(comptime T: type, comptime codec: @import("state.zig").KvCodec) type {
    return struct {
        K: []const pages.Page,
        V: []const pages.Page,
        shift: u5,
        mask: usize,
        rb: usize, // bytes a token row
        hb: usize, // bytes a head
        hd: usize,
        pub fn of(k: *const Rows, v: *const Rows, nkv: usize, hd: usize) @This() {
            return .{ .K = k.pages.items, .V = v.pages.items, .shift = k.shift, .mask = k.pageRows() - 1, .rb = k.row_bytes, .hb = k.row_bytes / nkv, .hd = hd };
        }
        pub inline fn at(r: @This(), p: []const pages.Page, t: usize, h: usize) [*]const u8 {
            return p[t >> r.shift] + (t & r.mask) * r.rb + h * r.hb;
        }
        fn dotK(r: @This(), q: []const f32, t: usize, h: usize) f32 {
            const b = r.at(r.K, t, h);
            return switch (T) {
                u8 => if (codec == .int8) int8kv.dotRow(q, b[0..r.hb]) else nvfp4.dotRow(q, b[0..r.hb]),
                u16 => dotBf16(q, @as([*]const u16, @ptrCast(@alignCast(b)))[0..r.hd]),
                else => dot(q, @as([*]const f32, @ptrCast(@alignCast(b)))[0..r.hd]),
            };
        }
        fn axpyV(r: @This(), w: f32, t: usize, h: usize, y: []f32) void {
            const b = r.at(r.V, t, h);
            switch (T) {
                u8 => if (codec == .int8) int8kv.axpyRow(w, b[0..r.hb], y) else nvfp4.axpyRow(w, b[0..r.hb], y),
                u16 => axpyBf16(w, @as([*]const u16, @ptrCast(@alignCast(b)))[0..r.hd], y),
                else => axpy(w, @as([*]const f32, @ptrCast(@alignCast(b)))[0..r.hd], y),
            }
        }
    };
}

/// K and V as contiguous BF16 (u16) or f32 rows of kv_dim per token: the layout before
/// pages, kept to check and time Paged against.
pub fn Plain(comptime T: type) type {
    return struct {
        K: []const T,
        V: []const T,
        kv_dim: usize,
        hd: usize,
        fn dotK(r: @This(), q: []const f32, t: usize, h: usize) f32 {
            const k = r.K[t * r.kv_dim + h * r.hd ..][0..r.hd];
            return if (T == u16) dotBf16(q, k) else dot(q, k);
        }
        fn axpyV(r: @This(), w: f32, t: usize, h: usize, y: []f32) void {
            const v = r.V[t * r.kv_dim + h * r.hd ..][0..r.hd];
            if (T == u16) axpyBf16(w, v, y) else axpy(w, v, y);
        }
    };
}

/// K and V as contiguous NVFP4 rows, `stride` bytes per token (as Plain).
pub const Nv4 = struct {
    K: []const u8,
    V: []const u8,
    stride: usize,
    rb: usize,
    fn dotK(r: Nv4, q: []const f32, t: usize, h: usize) f32 {
        return nvfp4.dotRow(q, r.K[t * r.stride + h * r.rb ..][0..r.rb]);
    }
    fn axpyV(r: Nv4, w: f32, t: usize, h: usize, y: []f32) void {
        nvfp4.axpyRow(w, r.V[t * r.stride + h * r.rb ..][0..r.rb], y);
    }
};

/// Softmax attention of every query head over the selected groups and the open tail.
pub fn attend(comptime R: type, kv: R, c: *const Config, pool: ?*Pool, sel: []const u32, n_tok: usize, tail_start: usize, q: []const f32, w_all: []f32, n_vis: usize, attn_out: []f32) void {
    const Ctx = struct {
        c: *const Config,
        kv: R,
        sel: []const u32,
        n_tok: usize,
        tail_start: usize,
        q: []const f32,
        w_all: []f32,
        n_vis: usize,
        attn_out: []f32,
        fn work(p: *anyopaque, h: usize) void {
            const x: *@This() = @ptrCast(@alignCast(p));
            attendHead(R, x.kv, x.c, x.sel, x.n_tok, x.tail_start, x.q, x.w_all[h * x.n_vis ..][0..x.n_vis], x.attn_out, h);
        }
    };
    var ctx: Ctx = .{ .c = c, .kv = kv, .sel = sel, .n_tok = n_tok, .tail_start = tail_start, .q = q, .w_all = w_all, .n_vis = n_vis, .attn_out = attn_out };
    // heads are independent; spread them once there is enough context to pay for it
    if (pool != null and n_tok >= 256) return pool.?.run(c.num_heads, &ctx, Ctx.work);
    const rep = c.num_heads / c.num_kv_heads;
    if (R == Paged(u16, .bf16) and c.head_dim % 16 == 0 and c.head_dim <= 256 and rep <= 16 and !noGroup()) {
        for (0..c.num_kv_heads) |g| attendGroup(kv, c, sel, n_tok, tail_start, q, w_all, n_vis, attn_out, g);
    } else for (0..c.num_heads) |h| Ctx.work(&ctx, h);
}

/// ZINC_ATTN_HEADS=1 (or this, true): BF16 attention head by head, not a KV head's group.
pub var no_group: ?bool = null;
fn noGroup() bool {
    if (no_group == null) no_group = libc.getenv("ZINC_ATTN_HEADS") != null;
    return no_group.?;
}

/// attendHead for every query head of KV head g: each BF16 K and V row is widened once for
/// all of them (was once a head: 8x the cache traffic). Each head's operations are the same
/// in the same order, so the result is bit for bit attendHead's.
fn attendGroup(kv: Paged(u16, .bf16), c: *const Config, sel: []const u32, n_tok: usize, tail_start: usize, q: []const f32, w_all: []f32, n_vis: usize, attn_out: []f32, g: usize) void {
    const hd = c.head_dim;
    const gsz = c.idx_group;
    const rep = c.num_heads / c.num_kv_heads;
    const nb = hd / 16;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const h0 = g * rep;
    var max_s: [16]f32 = @splat(-std.math.inf(f32));
    var row: [16]V16 = undefined;
    var n: usize = 0;
    var it = Visible{ .sel = sel, .gsz = gsz, .tail_start = tail_start, .n_tok = n_tok };
    while (it.next()) |t| : (n += 1) {
        const b: [*]const u16 = @ptrCast(@alignCast(kv.at(kv.K, t, g)));
        for (row[0..nb], 0..) |*r, i| r.* = widen(b[i * 16 ..][0..16]);
        for (0..rep) |r| {
            const qh = q[(h0 + r) * hd ..];
            var acc: V16 = @splat(0);
            for (row[0..nb], 0..) |k, i| acc += @as(V16, qh[i * 16 ..][0..16].*) * k;
            const s = @reduce(.Add, acc) * scale;
            w_all[(h0 + r) * n_vis + n] = s;
            max_s[r] = @max(max_s[r], s);
        }
    }
    var inv: [16]f32 = undefined;
    for (0..rep) |r| {
        var sum: f32 = 0.0;
        for (w_all[(h0 + r) * n_vis ..][0..n_vis]) |*s| {
            s.* = @exp(s.* - max_s[r]);
            sum += s.*;
        }
        inv[r] = 1.0 / sum;
        @memset(attn_out[(h0 + r) * hd ..][0..hd], 0.0);
    }
    n = 0;
    it = .{ .sel = sel, .gsz = gsz, .tail_start = tail_start, .n_tok = n_tok };
    while (it.next()) |t| : (n += 1) {
        const b: [*]const u16 = @ptrCast(@alignCast(kv.at(kv.V, t, g)));
        for (row[0..nb], 0..) |*r, i| r.* = widen(b[i * 16 ..][0..16]);
        for (0..rep) |r| {
            const wv: V16 = @splat(w_all[(h0 + r) * n_vis + n] * inv[r]);
            const oh = attn_out[(h0 + r) * hd ..];
            for (row[0..nb], 0..) |v, i| oh[i * 16 ..][0..16].* = @as(V16, oh[i * 16 ..][0..16].*) + wv * v;
        }
    }
}

/// The tokens a query sees, in attendHead's order: the selected groups', then the open tail.
const Visible = struct {
    sel: []const u32,
    gsz: usize,
    tail_start: usize,
    n_tok: usize,
    i: usize = 0,
    fn next(v: *Visible) ?usize {
        const in_sel = v.sel.len * v.gsz;
        defer v.i += 1;
        if (v.i < in_sel) return v.sel[v.i / v.gsz] * v.gsz + v.i % v.gsz;
        const t = v.tail_start + (v.i - in_sel);
        return if (t < v.n_tok) t else null;
    }
};

/// One query head's softmax attention over the selected groups and the open tail.
fn attendHead(comptime R: type, kv: R, c: *const Config, sel: []const u32, n_tok: usize, tail_start: usize, q: []const f32, w: []f32, attn_out: []f32, h: usize) void {
    const nh = c.num_heads;
    const hd = c.head_dim;
    const nkv = c.num_kv_heads;
    const gsz = c.idx_group;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const rep = nh / nkv;
    {
        const kvh = h / rep;
        const qh = q[h * hd ..][0..hd];
        var max_s: f32 = -std.math.inf(f32);
        var n: usize = 0;
        for (sel) |g| {
            for (g * gsz..g * gsz + gsz) |t| {
                const s = kv.dotK(qh, t, kvh) * scale;
                w[n] = s;
                max_s = @max(max_s, s);
                n += 1;
            }
        }
        for (tail_start..n_tok) |t| {
            const s = kv.dotK(qh, t, kvh) * scale;
            w[n] = s;
            max_s = @max(max_s, s);
            n += 1;
        }
        var sum: f32 = 0.0;
        for (w) |*s| {
            s.* = @exp(s.* - max_s);
            sum += s.*;
        }
        const inv_sum = 1.0 / sum;

        const oh = attn_out[h * hd ..][0..hd];
        @memset(oh, 0.0);
        n = 0;
        for (sel) |g| {
            for (g * gsz..g * gsz + gsz) |t| {
                kv.axpyV(w[n] * inv_sum, t, kvh, oh);
                n += 1;
            }
        }
        for (tail_start..n_tok) |t| {
            kv.axpyV(w[n] * inv_sum, t, kvh, oh);
            n += 1;
        }
    }
}

test "attend: a KV head's query heads at once give head-by-head bits, real shape" {
    const gpa = std.testing.allocator;
    var c: Config = undefined;
    c.num_heads = 16;
    c.num_kv_heads = 2;
    c.head_dim = 256;
    c.idx_group = 4;
    const n_tok = 203;
    const kvd = 2 * 256;
    var prng = std.Random.DefaultPrng.init(9);
    const r = prng.random();
    var kp: Rows = .init(kvd * 2);
    defer kp.deinit(gpa);
    var vp: Rows = .init(kvd * 2);
    defer vp.deinit(gpa);
    var row: [kvd]u16 = undefined;
    for (0..n_tok) |t| for ([_]*Rows{ &kp, &vp }) |rows| {
        for (&row) |*v| v.* = f32ToBf16(r.floatNorm(f32));
        @memcpy(try rows.put(gpa, t), std.mem.sliceAsBytes(&row));
    };
    var q: [16 * 256]f32 = undefined;
    for (&q) |*v| v.* = r.floatNorm(f32);
    var sel: [30]u32 = undefined;
    for (&sel, 0..) |*s, i| s.* = @intCast(i + r.uintLessThan(u32, 20));
    const n_vis = sel.len * 4 + 3;
    var w: [16 * n_vis]f32 = undefined;
    var want: [16 * 256]f32 = undefined;
    var got: [16 * 256]f32 = undefined;
    const kv = Paged(u16, .bf16).of(&kp, &vp, 2, 256);
    defer no_group = null;
    no_group = true;
    attend(Paged(u16, .bf16), kv, &c, null, &sel, n_tok, 200, &q, &w, n_vis, &want);
    no_group = false;
    attend(Paged(u16, .bf16), kv, &c, null, &sel, n_tok, 200, &q, &w, n_vis, &got);
    try std.testing.expectEqualSlices(f32, &want, &got);
}

test "attend: paged rows give the contiguous layout's output, pooled or not" {
    const gpa = std.testing.allocator;
    const nh = 4;
    const nkv = 2;
    const hd = 32;
    const n_tok = 299; // past 256: heads go to the pool; a 3-token open tail
    var c: Config = undefined;
    c.num_heads = nh;
    c.num_kv_heads = nkv;
    c.head_dim = hd;
    c.idx_group = 4;
    const pool = try Pool.create(gpa, std.testing.io, 3);
    defer pool.destroy();
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    var q: [nh * hd]f32 = undefined;
    for (&q) |*v| v.* = r.floatNorm(f32);
    var sel: [20]u32 = undefined;
    for (&sel, 0..) |*s, i| s.* = @intCast(i * 3 + r.uintLessThan(u32, 3));
    const n_vis = sel.len * 4 + 3;
    var w: [nh * n_vis]f32 = undefined;
    var want: [nh * hd]f32 = undefined;
    var got: [nh * hd]f32 = undefined;

    inline for (.{ u16, f32, u8 }) |T| {
        const rb = if (T == u8) nkv * nvfp4.rowBytes(hd) else nkv * hd * @sizeOf(T);
        const kc = try gpa.alloc(u8, n_tok * rb);
        defer gpa.free(kc);
        const vc = try gpa.alloc(u8, n_tok * rb);
        defer gpa.free(vc);
        for ([_][]u8{ kc, vc }) |buf| switch (T) {
            u8 => for (0..n_tok * nkv) |i| {
                var x: [hd]f32 = undefined;
                for (&x) |*v| v.* = r.floatNorm(f32);
                nvfp4.encodeRow(&x, buf[i * (rb / nkv) ..][0 .. rb / nkv]);
            },
            u16 => for (std.mem.bytesAsSlice(u16, buf)) |*v| {
                v.* = f32ToBf16(r.floatNorm(f32));
            },
            else => for (std.mem.bytesAsSlice(f32, buf)) |*v| {
                v.* = r.floatNorm(f32);
            },
        };
        var kp: Rows = .{ .row_bytes = rb, .shift = 3 };
        defer kp.deinit(gpa);
        var vp: Rows = .{ .row_bytes = rb, .shift = 3 };
        defer vp.deinit(gpa);
        for (0..n_tok) |t| {
            @memcpy(try kp.put(gpa, t), kc[t * rb ..][0..rb]);
            @memcpy(try vp.put(gpa, t), vc[t * rb ..][0..rb]);
        }
        for ([_]?*Pool{ null, pool }) |pl| {
            if (T == u8) {
                attend(Nv4, .{ .K = kc, .V = vc, .stride = rb, .rb = rb / nkv }, &c, pl, &sel, n_tok, 296, &q, &w, n_vis, &want);
            } else {
                const K: []const T = @alignCast(std.mem.bytesAsSlice(T, kc));
                const V: []const T = @alignCast(std.mem.bytesAsSlice(T, vc));
                attend(Plain(T), .{ .K = K, .V = V, .kv_dim = nkv * hd, .hd = hd }, &c, pl, &sel, n_tok, 296, &q, &w, n_vis, &want);
            }
            attend(Paged(T, if (T == u8) .nvfp4 else .bf16), .of(&kp, &vp, nkv, hd), &c, pl, &sel, n_tok, 296, &q, &w, n_vis, &got);
            try std.testing.expectEqualSlices(f32, &want, &got);
        }
    }
}
