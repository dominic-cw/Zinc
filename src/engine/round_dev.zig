//! A speculative round on the GPU-resident trunk: Dev.step for n tokens at once. As in the
//! step, each layer meets the CPU once, for its routed experts (all n tokens' x and router
//! logits down, their sums up); hyper-connections, GDN, the shared expert and attention
//! (attn_dev, a token after another) stay in VRAM. Each round size records its own graphs.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const xcache = @import("xcache.zig");
const devstep = @import("devstep.zig");
const Dev = devstep.Dev;
const prefill = @import("prefill.zig");
const prefill_dev = @import("prefill_dev.zig");
const Verify = @import("verify_dev.zig").Verify;
const attn = @import("attn.zig");
const defer_rows = @import("defer_rows.zig");
const batch_round = @import("batch_round.zig");
const round_x = @import("round_x.zig");
const row = prefill.row;
const grid = Dev.grid;
const qch = @import("qch.zig");

/// Graph banks (Gpu.stepBeginAt), in disjoint ranges: the device step 0 and 1, an MTP
/// head's steps head_bank and head_bank + 1, then chains, cuts and two-branch trees.
/// Lengths past graph_len get no bank: those run without graphs.
pub const head_bank = 2;
pub const graph_len = 14;
pub const max_branch = 9;
const chain_bank = head_bank + 3;
const cut_bank = chain_bank + graph_len;
const tree_bank = cut_bank + 2 * graph_len;

/// A chain of n tokens.
pub fn chainBank(n: usize) ?usize {
    return if (n < graph_len) chain_bank + n else null;
}

/// A cut back to n nodes of branch si (0 or 1).
pub fn cutBank(si: usize, n: usize) ?usize {
    return if (si < 2 and n < graph_len) cut_bank + si * graph_len + n else null;
}

/// A tree of two branches of len0 and len1 tokens (at most max_branch each).
pub fn treeBank(len0: usize, len1: usize) usize {
    return tree_bank + len0 * (max_branch + 1) + len1;
}

test "graph banks never collide" {
    var seen = std.AutoHashMap(usize, void).init(std.testing.allocator);
    defer seen.deinit();
    const put = struct {
        fn f(s: *std.AutoHashMap(usize, void), b: ?usize) !void {
            const k = b orelse return;
            try std.testing.expect(!s.contains(k));
            try s.put(k, {});
        }
    }.f;
    for ([_]usize{ 0, 1, head_bank, head_bank + 1, head_bank + 2 }) |b| try put(&seen, b);
    for (0..64) |n| try put(&seen, chainBank(n));
    for (0..2) |si| for (0..64) |n| try put(&seen, cutBank(si, n));
    for (0..max_branch + 1) |a| for (0..max_branch + 1) |b| try put(&seen, treeBank(a, b));
}

/// Where rounds' time goes (summed): wall, the routed experts on the CPU (routing included),
/// inside GPU calls (copies and waits: the trunk's kernels show up here), the rest is host
/// work and launches. slots: (token, expert) pairs; distinct: CPU experts read, layer by
/// layer; gpu_uses: pairs served from VRAM (resident layers, cache hits).
pub const Prof = struct {
    rounds: u64 = 0,
    tokens: u64 = 0,
    wall_ns: u64 = 0,
    expert_ns: u64 = 0,
    gpu_ns: u64 = 0,
    trips: u64 = 0,
    slots: u64 = 0,
    distinct: u64 = 0,
    gpu_uses: u64 = 0,
};

/// Feed `tokens` at st.pos: one chain, or a tree's branches back to back, each from st.pos
/// (segs: their lengths). Each node's logits and streams come out; the host state takes
/// nothing yet (verify_dev.keep lands the kept path), except from the CPU attention core.
pub fn run(d: *Dev, m: *const Model, st: *State, tokens: []const u32, segs: []const usize, v: *Verify, logits: []f32, streams: ?[]f32) !void {
    const now = @import("gpu.zig").Gpu.now;
    const w0 = now();
    const g0 = d.gpu.busy_ns;
    const r0 = d.gpu.trips;
    defer {
        v.prof.rounds += 1;
        v.prof.tokens += tokens.len;
        v.prof.wall_ns += now() - w0;
        v.prof.gpu_ns += d.gpu.busy_ns - g0;
        v.prof.trips += d.gpu.trips - r0;
    }
    const c = &m.cfg;
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const V = c.vocab_size;
    const n = tokens.len;
    const gpu = d.gpu;
    const b = &d.pf;
    const ch = &v.ch;
    const p0 = st.pos;
    try b.ensure(d, c, n);
    if (d.xc) |x| try x.reserveRows(n);
    if (d.dfr) |f| try f.beginRows(d, m, st, n);
    errdefer if (d.dfr) |f| f.abort();
    // the mirror before any launch (building syncs): rows from earlier rounds go up first
    if (d.ad) |a| if (!a.stale and a.pos != st.pos) try a.sync(st);
    var longest: usize = 0;
    for (segs) |l| longest = @max(longest, l);
    // rounds take the mirror whole: a part on the CPU would land rows before keep
    const ga = if (devstep.gpu_attn) if (d.attnFor(m, st, longest)) |a| (if (a.full()) a else null) else null else null;
    try @import("attn_dev.zig").require(ga, devstep.gpu_attn); // ZINC_KV_VRAM_ONLY: never the CPU core
    if (segs.len > 1 and (ga == null or segs.len > 2 or longest > max_branch)) return error.TreeUnsupported;
    errdefer if (ga) |a| {
        a.stale = true;
    };
    const bank = if (segs.len == 1) chainBank(n) else treeBank(segs[0], segs[1]);
    gpu.stepBeginAt(bank orelse 0);
    const graphs = gpu.graphs_on;
    if (bank == null) gpu.graphs_on = false;
    defer gpu.graphs_on = graphs;
    errdefer gpu.segAbort();
    d.gdn_on_dev = true;
    defer d.gdn_on_dev = false;
    if (d.xc) |x| x.beginToken();

    v.landed = ga == null;
    v.n_segs = segs.len;
    {
        var t: usize = 0;
        for (segs, 0..) |len, si| {
            v.seg_off[si] = t;
            v.seg_len[si] = len;
            for (0..len) |j| {
                st.embed(m.embed, tokens[t], p0 + j, st.x[0..H]);
                for (0..c.hc_count) |s| @memcpy(row(ch.streams, t, H4)[s * H ..][0..H], st.x[0..H]);
                t += 1;
            }
        }
    }
    try gpu.put(b.streams, ch.streams[0 .. n * H4]);
    for (m.layers, st.layers) |*layer, *ls| { // n-gram rows: read ahead (ZINC_PLE_ROUND_AHEAD)
        if (layer.ple) |*p| @import("ple.zig").prefetchRound(c, p, &ls.ple.?, tokens, segs);
    }
    if (st.taps) |tp| try tp.ensureDev(gpu, n, c.hc_count);
    if (ga) |a| try a.beginRound(st, segs);
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const idn = (c.idx_heads + 1) * c.idx_head_dim;
    const pw = 2 * q_dim + 2 * kv_dim + idn;
    var pending: ?prefill_dev.PendingInj = null;
    for (m.layers, st.layers, 0..) |*layer, *ls, li| {
        if (layer.ple) |*p| {
            if (pending) |pj| {
                try prefill_dev.finishPending(d, b, c, n, pj);
                pending = null;
            }
            // one path: the projections and core on the device, no stream round trip and no wait
            if (!(segs.len == 1 and pleRoundGpu() and st.trace == null and st.weight_probe == null and try v.plePathDev(c, st, d, b, p, li, tokens))) {
                try gpu.getWithPinned(ch.streams[0 .. n * H4], b.streams, v.pinned[0].host_ptr != null);
                for (0..segs.len) |si| try v.plePath(c, st, p, li, si, tokens);
                try gpu.put(b.streams, ch.streams[0 .. n * H4]);
            }
        }
        try prefill_dev.preAdd(d, b, c, &layer.attn_hc, d.attn_norm[li], n, true, pending);
        pending = null;
        if (st.taps) |tp| try tp.capture(gpu, d.k.mix, li, n, c.hc_count, b.normed, b.gate, b.streams);
        switch (layer.kind) {
            .linear_attention => {
                // the projections land in the round's saves (a cut back reruns from them)
                const g = &layer.gdn.?;
                const sv = v.gdn[li].?;
                try gpu.mmDevEach(&.{ g.qkv, g.z, g.a, g.b }, n, b.x, &.{ sv.raw, sv.z, sv.a, sv.b });
                if (v.tree != null) {
                    try v.gdnTree(d, c, li, b.o, b.qkv); // every node, the state untouched
                } else for (0..segs.len) |si| { // each branch from the round's starting state
                    if (si > 0) try v.restartGdn(d, ls, li);
                    try v.gdnPath(d, c, ls, li, si, b.o, b.qkv);
                }
                try gpu.mmDev(g.out, n, b.o, b.y);
            },
            .indexed_attention => {
                const a = &layer.attn.?;
                try gpu.mmDevMany(&.{ a.q, a.k, a.v, a.idx }, n, b.x, v.proj); // [n][q | k | v | idx]
                if (ga) |g| {
                    for (0..segs.len) |si| {
                        if (si > 0) try g.restartTail(li);
                        const t0 = v.seg_off[si];
                        try g.layerRange(li, t0, v.seg_len[si], v.proj + t0 * pw * 4, b.o + t0 * q_dim * 4);
                    }
                } else try cpuAttn(gpu, c, st, a, &ls.attn.?, li, v, p0, n, pw, b.o);
                try gpu.mmDev(a.o, n, b.o, b.y);
            },
        }
        try prefill_dev.preAdd(d, b, c, &layer.mlp_hc, d.mlp_norm[li], n, true, .{ .y = b.y });
        const mo = &layer.moe;
        try gpu.mmDevEach(&.{ mo.router, mo.sh_scale }, n, b.x, &.{ b.logits, b.scale }); // (uploaded together)
        if (devstep.serial_shared) try batch_round.shared(d, b, c, mo, n, false);
        // GPU-routed rows: the shared expert beside the routed experts' launches (overlap)
        const lap = !devstep.serial_shared and round_x.rowsAtOnce(d, c, st, mo, li, n);
        const SS = batch_round.SharedSide(@TypeOf(c), @TypeOf(mo));
        var ss: SS = .{ .d = d, .bf = b, .c = c, .mo = mo, .n = n, .scale = false };
        var side: xcache.Side = .{ .ctx = &ss, .f = SS.step, .n = 3 };
        if (lap) xcache.side = &side else {
            try round_x.begin(d, c, st, mo, li, n, ch); // the wait, then x (idle stream)
            try batch_round.sharedBeside(d, b, c, mo, n, false); // runs while the CPU runs the routed ones
        }
        const t0 = now();
        const xn = round_x.end(d, m, st, li, n, ch, &v.rx) catch |e| {
            xcache.side = null;
            return e;
        };
        if (lap) {
            xcache.side = null;
            try side.finish(); // (whatever ran no launch beside)
        }
        st.step_prof.moe += now() - t0;
        v.prof.expert_ns += now() - t0;
        v.prof.slots += xn.slots;
        v.prof.distinct += xn.distinct;
        v.prof.gpu_uses += xn.gpu;
        if (d.dfr) |f| {
            try defer_rows.land(f, d, li, mo.bp, ch.xs[0 .. n * H], b.inj, n);
            try defer_rows.inject(f, d, c, li, b.streams, n);
            try prefill_dev.finishPending(d, b, c, n, .{ .y = b.y, .shy = b.shy, .scale = b.scale });
        } else {
            pending = .{ .y = b.y, .shy = b.shy, .scale = b.scale };
        }
    }
    // every position's logits, the new KV rows and the streams: one wait
    try prefill_dev.preAdd(d, b, c, &m.mixer, d.mixer_norm, n, false, pending);
    if (d.qd) |q| if (qch.enabled()) try q.apply(gpu, b.x, n);
    try gpu.mmDev(m.lm_head, n, b.x, v.logits);
    if (d.greedy_rounds) try argmax(d, v.logits, V, n, v.am_part, v.ids); // the rows stay (verify_dev.rowTo)
    if (ga) |a| try a.sendRound(n);
    if (st.taps) |tp| try tp.fetch(gpu, n);
    // the final streams only leave the device when a drafter takes them (streams):
    // for lookup/greedy rounds the download was a full sync for data nobody reads
    // (st.streams is read only through that same accept hook, as the taps below,
    // and the plain step that follows a round rewrites it wholesale). The segEnd is
    // not optional either way: the async downloads below must stay behind the
    // buffered launches (the get used to provide it; without it they overtake).
    if (streams != null) try gpu.getWithPinned(ch.streams[0 .. n * H4], b.streams, v.pinned[0].host_ptr != null) else try gpu.segEnd();
    try v.pleLand(d, st, n);
    if (d.greedy_rounds) {
        try hal.Backend.download(std.mem.sliceAsBytes(v.host_ids[0..n]), v.ids, gpu.stream);
    } else try hal.Backend.download(std.mem.sliceAsBytes(logits[0 .. n * V]), v.logits, gpu.stream);
    if (d.xc) |x| try x.flushFills();
    if (streams) |out| {
        @memcpy(out[0 .. n * H4], ch.streams[0 .. n * H4]);
        @memcpy(st.streams, row(ch.streams, n - 1, H4));
    }
    st.pos = if (ga == null) p0 + n else p0; // the CPU core appended its rows
}

/// A one-path round's PLE step on the device: no wait for its streams, no round trip
/// (Vulkan; ZINC_PLE_ROUND_GPU=0: on the host, 1: on any backend that can).
fn pleRoundGpu() bool {
    if (ple_gpu == null) ple_gpu = if (std.c.getenv("ZINC_PLE_ROUND_GPU")) |e| !std.mem.eql(u8, std.mem.span(e), "0") else hal.vulkan();
    return ple_gpu.?;
}

/// pleRoundGpu's answer (null: not asked yet); tests set it.
pub var ple_gpu: ?bool = null;

/// Blocks a row in k_argmax's first stage (at most 32).
pub const argmax_split = 32;

/// ids[r] = sampler.argmax of row r of x ([n][V]); part is [n][argmax_split][2] scratch.
pub fn argmax(d: *Dev, x: hal.DevPtr, V: usize, n: usize, part: hal.DevPtr, ids: hal.DevPtr) !void {
    if (d.k_argmax == null) d.k_argmax = .{ try d.gpu.func("k_argmax"), try d.gpu.func("k_argmax_fin") };
    var xp = x;
    var Vu: u32 = @intCast(V);
    var pp = part;
    var p1 = [_]?*anyopaque{ &xp, &Vu, &pp };
    try d.gpu.launch(d.k_argmax.?[0], .{ argmax_split, @intCast(n), 1 }, .{ 1024, 1, 1 }, 0, &p1);
    var s: u32 = argmax_split;
    var ip = ids;
    var p2 = [_]?*anyopaque{ &pp, &s, &ip };
    try d.gpu.launch(d.k_argmax.?[1], .{ @intCast(n), 1, 1 }, .{ 32, 1, 1 }, 0, &p2);
}

/// The attention core on the CPU (no mirror): projections down, each token in turn, out up.
fn cpuAttn(gpu: *@import("gpu.zig").Gpu, c: anytype, st: *State, a: *const attn.Attn, as: *attn.AttnState, li: usize, v: *Verify, p0: usize, n: usize, pw: usize, out: hal.DevPtr) !void {
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const ch = &v.ch;
    const hp = v.hproj[0 .. n * pw];
    try gpu.get(hp, v.proj);
    for (0..n) |t| {
        const r = hp[t * pw ..][0..pw];
        st.pos = p0 + t;
        st.ropeAt(st.pos3(st.pos), st.cos, st.sin);
        try attn.core(c, st, a, as, li, r[0 .. 2 * q_dim], r[2 * q_dim ..][0..kv_dim], r[2 * q_dim + kv_dim ..][0..kv_dim], r[2 * q_dim + 2 * kv_dim ..], row(ch.o, t, q_dim));
        v.keepTail(li, t, as.tail);
    }
    st.pos = p0;
    try gpu.put(out, ch.o[0 .. n * q_dim]);
}
