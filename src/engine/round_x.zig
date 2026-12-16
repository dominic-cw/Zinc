//! A round's routed experts (round_dev.zig): every row's resident and cached experts on
//! the GPU, queued before the CPU runs the rest (grouped by expert, each read once for all
//! rows); deferred experts (defer_rows.zig) leave both. Each row's experts are summed in
//! routing order, as the CPU sums them (mixed): the cache changes no bit. The launches are
//! the same whatever the hits, so the round's graphs replay.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const devstep = @import("devstep.zig");
const Dev = devstep.Dev;
const State = @import("state.zig").State;
const Config = @import("config.zig").Config;
const moe = @import("moe.zig");
const bpx = @import("bpx.zig");
const xcache = @import("xcache.zig");
const prefill = @import("prefill.zig");
const Model = @import("model.zig").Model;
const defer_rows = @import("defer_rows.zig");
const Ptr = hal.DevPtr;
const off = Dev.off;
const mh = xcache.max_hits;

/// Device rows for cap tokens: int8 x, hit tables, the sums' codes and weights, the hits'
/// and the CPU's expert outputs.
pub const Scratch = struct {
    xq: Ptr, // [cap][H] i8
    xs: Ptr, // [cap][H/64]
    tw: Ptr, // [cap][1 + mh] u32 tables, [cap][1 + mh] codes, [cap][mh] weights (mixed)
    yk: Ptr, // [cap][mh][H] the hits' outputs
    yc: Ptr, // [cap * mh][H] the CPU's
    b_gu: Ptr = 0, // [b_cap * mh][2 * I] batched verify gate_up
    b_aq: Ptr = 0, // [b_cap * mh][I] i8 batched act
    b_as: Ptr = 0, // [b_cap * mh][I / 64] f32 batched act scales
    b_grp: Ptr = 0, // [1 + b_cap * mh * 18] u32 grouped distinct experts
    b_cap: usize = 0,
    host: []u32, // tw's host copy, then [cap * mh] the CPU's slots (mixed)
    cap: usize,
    k_quant: hal.Func = null,
    k_route: hal.Func = null, // k_route_t (CUDA only)

    /// v: anything with alloc(d, floats) !Ptr (Verify), a: host memory.
    pub fn make(v: anytype, d: *Dev, a: std.mem.Allocator, H: usize, cap: usize) !Scratch {
        const tw = cap * (2 + 3 * mh);
        const b_cap: usize = @min(cap, 16);
        const I: usize = if (d.xc) |xc_| xc_.inter else 0;
        const do_b = I > 0 and b_cap >= 2;
        return .{
            .xq = try v.alloc(d, cap * H / 4),
            .xs = try v.alloc(d, cap * H / 64),
            .tw = try v.alloc(d, tw),
            .yk = try v.alloc(d, cap * mh * H),
            .yc = try v.alloc(d, cap * mh * H),
            .b_gu = if (do_b) try v.alloc(d, b_cap * mh * 2 * I) else 0,
            .b_aq = if (do_b) try v.alloc(d, b_cap * mh * I / 4) else 0,
            .b_as = if (do_b) try v.alloc(d, b_cap * mh * I / 64) else 0,
            .b_grp = if (do_b) try v.alloc(d, 1 + b_cap * mh * 18) else 0,
            .b_cap = if (do_b) b_cap else 0,
            .host = try a.alloc(u32, tw + cap * mh),
            .cap = cap,
        };
    }
};

/// What the round's experts read: (row, expert) pairs, distinct CPU experts, GPU uses.
pub const Count = struct { slots: u64 = 0, distinct: u64 = 0, gpu: u64 = 0 };

const Plan = enum { cpu, routed, resident, cached };

/// ZINC_ROUND_CPU=1: every routed expert of a round on the CPU, as before (A/B).
var all_cpu: ?bool = null;

/// Which path layer li takes (as Dev.step decides).
fn plan(d: *Dev, c: *const Config, st: *const State, mo: anytype, li: usize) Plan {
    const H = c.hidden_size;
    if (all_cpu == null) all_cpu = libc.getenv("ZINC_ROUND_CPU") != null;
    if (all_cpu.?) return .cpu;
    const x = d.xc orelse return .cpu;
    if (st.bf16_experts or mo.bp == null or !bpx.cacheable(mo.bp.?) or !d.gpu.act8 or H % 64 != 0) return .cpu;
    if (x.resident(li)) {
        const thin = st.trace != null or st.route_hist != null or st.min_expert_w != 0;
        return if (!devstep.cpu_route and !thin and c.top_k <= 32) .routed else .resident;
    }
    return if (x.quota > 0) .cached else .cpu;
}

/// Whether end runs layer li's n rows' routed experts at once on the GPU (runRoutedRows).
pub fn rowsAtOnce(d: *Dev, c: *const Config, st: *const State, mo: anytype, li: usize, n: usize) bool {
    if (plan(d, c, st, mo, li) != .routed or !xcache.rowsBatched()) return false;
    const x = d.xc orelse return false;
    return n > 1 and x.canBatchRows(mo.bp != null and mo.bp.?.rot != null) and c.top_k <= xcache.max_hits;
}

/// Before the GPU's work: the router logits and x down (one wait), unless layer li routes
/// on the GPU. Then the caller queues the shared expert (batch_round.sharedBeside), and end
/// runs the routed ones.
pub fn begin(d: *Dev, c: *const Config, st: *const State, mo: anytype, li: usize, n: usize, ch: *prefill.Chunk) !void {
    if (plan(d, c, st, mo, li) == .routed) return;
    const bf = &d.pf;
    // ch.mb.logits and ch.xs are page-locked when they are the Verify's (verify_dev):
    // the gets then skip the pre-sync, and x waits properly (an async download into
    // pageable memory was read back without a wait on this path)
    const vf = d.vf;
    const xs_ring = vf != null and vf.?.pinned[1].host_ptr != null and ch.xs.ptr == vf.?.ch.xs.ptr;
    const lg_ring = vf != null and vf.?.pinned[2].host_ptr != null and ch.mb.logits.ptr == vf.?.ch.mb.logits.ptr;
    try d.gpu.getWithPinned(ch.mb.logits[0 .. n * c.num_experts], bf.logits, lg_ring);
    try d.gpu.getWithPinned(ch.xs[0 .. n * c.hidden_size], bf.x, xs_ring);
}

/// The routed experts of n rows into d.pf.y; with deferral, each row's deferred experts
/// staged (defer_rows.split) for the caller's defer_rows.land.
pub fn end(d: *Dev, m: *const Model, st: *State, li: usize, n: usize, ch: *prefill.Chunk, rx: *Scratch) !Count {
    const c = &m.cfg;
    const mo = &m.layers[li].moe;
    const H = c.hidden_size;
    const E = c.num_experts;
    const k = c.top_k;
    const gpu = d.gpu;
    const bf = &d.pf;
    var cnt: Count = .{ .slots = n * k };
    if (d.xc) |x| x.note(li, n * k);
    const p = plan(d, c, st, mo, li);
    if (d.dfr) |f| f.on = false; // until split says otherwise
    if (p == .cpu) {
        try defer_rows.routed(d.dfr, c, st, m, li, defer_rows.resident(d, m, st, li), &ch.mb, n, ch.xs[0 .. n * H], ch.ys[0 .. n * H]);
        cnt.distinct = distinct(ch, E);
        try gpu.put(bf.y, ch.ys[0 .. n * H]);
        return cnt;
    }
    const x = d.xc.?;
    const bp = mo.bp.?;
    x.setLayer(bp);
    cnt.gpu = n * k;
    if (p == .routed) { // nothing comes back
        if (xcache.rowsBatched()) {
            try x.routeRows(bf.logits, E, k, c.norm_topk_prob, n);
            if (n >= 2 and n <= rx.b_cap and x.canBatchRows(bp.rot != null)) {
                try x.quantRows(bf.x, rx.xq, rx.xs, n, if (bp.rot) |rt| rt.gu_seed else null);
                try x.runRoutedRowsBatch(li, n, k, rx.xq, rx.xs, rx.b_gu, rx.b_aq, rx.b_as, rx.b_grp, rx.yk, bf.y, if (bp.rot) |rt| rt.dn_seed else null);
            } else {
                try quant(d, rx, bp, H, n);
                for (0..n) |r| {
                    const q = try rowX(d, x, rx, bp, H, r);
                    try x.runRoutedRow(li, r, k, q[0], q[1], off(bf.y, r * H));
                }
            }
        } else {
            try quant(d, rx, bp, H, n);
            for (0..n) |r| {
                const q = try rowX(d, x, rx, bp, H, r);
                try x.route(off(bf.logits, r * E), E, k, c.norm_topk_prob);
                try x.runRouted(li, q[0], q[1], off(bf.y, r * H));
            }
        }
        return cnt;
    }
    moe.routeBatch(c, li, &ch.mb, n);
    if (st.routes) |g| g.put(li, n, ch.mb.sel, k);
    if (d.dfr) |f| try defer_rows.split(f, m, st, li, p == .resident, &ch.mb, n); // weight 0
    try quant(d, rx, bp, H, n);
    const R = struct {
        d: *Dev,
        x: *xcache.XCache,
        rx: *Scratch,
        bp: bpx.Layer,
        H: usize,
        pub const prequant = true;
        pub fn row(r: @This(), i: usize) ![2]Ptr {
            return rowX(r.d, r.x, r.rx, r.bp, r.H, i);
        }
        pub fn xIn(r: @This()) Ptr {
            return r.d.pf.x;
        }
    };
    cnt.gpu = try mixed(d, x, rx, c, st, mo, li, &ch.mb, n, ch.xs[0 .. n * H], p == .resident, true, R{ .d = d, .x = x, .rx = rx, .bp = bp, .H = H }, bf.y);
    cnt.distinct = distinct(ch, E);
    return cnt;
}

/// n rows' cached (or resident) experts, each row's summed into y + r H as the CPU sums
/// them (routing order: sumRows), so the cache changes no bit. Hits run on the GPU (each
/// row's int8 x from xr.row(r)), the rest on the CPU (hits' weights go to 0 in mb) while
/// they do; misses may fill the cache, unless `count` is false (prefill: peek only, no
/// LFU, hit/miss or candidate bookkeeping, review-b18 finding 3). How many hits.
pub fn mixed(d: *Dev, x: *xcache.XCache, rx: *Scratch, c: *const Config, st: *State, mo: anytype, li: usize, mb: *const moe.Batch, n: usize, xs: []const f32, resident: bool, count: bool, xr: anytype, y: Ptr) !u64 {
    const k = c.top_k;
    const H = c.hidden_size;
    const bp = mo.bp.?;
    const T = rx.host[0 .. n * (1 + mh)];
    const O = rx.host[rx.cap * (1 + mh) ..][0 .. n * (1 + mh)];
    const W: []f32 = @ptrCast(rx.host[2 * rx.cap * (1 + mh) ..][0 .. n * mh]);
    @memset(T, 0);
    @memset(O, 0);
    var misses: [16]u64 = @splat(0); // distinct, one bit an expert
    const slots = rx.host[rx.cap * (2 + 3 * mh) ..][0 .. n * k]; // the CPU's, in order
    var nm: u32 = 0;
    var hits: u64 = 0;
    for (0..n) |r| for (0..k) |j| {
        const w = mb.wts[r * k + j];
        if (w == 0) continue; // deferred
        const e = mb.sel[r * k + j];
        const t = &T[r * (1 + mh)];
        const o = &O[r * (1 + mh)];
        W[r * mh + o.*] = w;
        if (if (resident) e else if (count) x.lookupW(li, e, w) else x.peek(li, e)) |s| {
            T[r * (1 + mh) + 1 + t.*] = s;
            O[r * (1 + mh) + 1 + o.*] = t.*;
            t.* += 1;
            hits += 1;
            mb.wts[r * k + j] = 0; // not on the CPU
        } else {
            O[r * (1 + mh) + 1 + o.*] = xcache.XCache.miss_bit | nm;
            slots[nm] = @intCast(r * k + j);
            nm += 1;
            misses[e / 64] |= @as(u64, 1) << @intCast(e % 64);
        }
        o.* += 1;
    };
    try d.gpu.put(rx.tw, @ptrCast(rx.host[0 .. 2 * rx.cap * (1 + mh) + n * mh]));
    const pool = if (resident) x.res[li] else x.pool;
    var batched = false;
    if (n >= 2 and rx.b_cap >= 2 and x.canBatchRows(bp.rot != null)) {
        const dn_seed: ?u32 = if (bp.rot) |rt| rt.dn_seed else null;
        if (bp.rot == null and @hasDecl(@TypeOf(xr), "prequant") and @TypeOf(xr).prequant) {
            batched = true;
            var r0: usize = 0;
            while (r0 < n) : (r0 += rx.b_cap) {
                const cnt = @min(rx.b_cap, n - r0);
                try x.hitsRowsBatch(pool, off(rx.tw, r0 * (1 + mh)), 1 + mh, cnt, rx.xq + r0 * H, off(rx.xs, r0 * H / 64), rx.b_gu, rx.b_aq, rx.b_as, rx.b_grp, off(rx.yk, r0 * mh * H), null);
            }
        } else if (@hasDecl(@TypeOf(xr), "xIn")) {
            const gu_seed: ?u32 = if (bp.rot) |rt| rt.gu_seed else null;
            const x_in = xr.xIn();
            batched = true;
            var r0: usize = 0;
            while (r0 < n) : (r0 += rx.b_cap) {
                const cnt = @min(rx.b_cap, n - r0);
                try x.quantRows(off(x_in, r0 * H), rx.xq, rx.xs, cnt, gu_seed);
                try x.hitsRowsBatch(pool, off(rx.tw, r0 * (1 + mh)), 1 + mh, cnt, rx.xq, rx.xs, rx.b_gu, rx.b_aq, rx.b_as, rx.b_grp, off(rx.yk, r0 * mh * H), dn_seed);
            }
        }
    }
    if (!batched) for (0..n) |r| {
        const q = try xr.row(r);
        try x.hitsRow(pool, off(rx.tw, r * (1 + mh)), q[0], q[1], off(rx.yk, r * mh * H));
    };
    try d.gpu.segEnd(); // the GPU's share runs while the CPU runs the rest
    moe.batchSlots(c, st, mo, li, mb, n, xs);
    // the CPU's rows packed in their codes' order (slots[i] >= i: in place)
    for (slots[0..nm], 0..) |sl, i| if (sl != i) @memcpy(mb.slot_y[i * H ..][0..H], mb.slot_y[sl * H ..][0..H]);
    if (nm > 0) try d.gpu.put(rx.yc, mb.slot_y[0 .. nm * H]);
    try x.sumRows(n, off(rx.tw, rx.cap * (1 + mh)), off(rx.tw, 2 * rx.cap * (1 + mh)), rx.yk, rx.yc, y);
    if (!resident and count) for (misses, 0..) |w, i| {
        var b = w;
        while (b != 0) : (b &= b - 1) try x.missed(li, i * 64 + @ctz(b), bp);
    };
    return hits;
}

/// Experts the CPU read (ch.mb grouped by batchChosen).
fn distinct(ch: *const prefill.Chunk, E: usize) u64 {
    var n: u64 = 0;
    for (0..E) |e| n += @intFromBool(ch.mb.start[e + 1] > ch.mb.start[e]);
    return n;
}

/// Every row's x as int8 per 64, in one launch.
fn quant(d: *Dev, rx: *Scratch, bp: bpx.Layer, H: usize, n: usize) !void {
    if (bp.rot != null) return; // rowX makes R x
    if (rx.k_quant == null) rx.k_quant = try d.gpu.func("k_xe_quant");
    var px = d.pf.x;
    var pq = rx.xq;
    var ps = rx.xs;
    var cols: u32 = @intCast(n * H);
    var a = [_]?*anyopaque{ &px, &pq, &ps, &cols };
    try d.gpu.launch(rx.k_quant, .{ @intCast((n * H / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &a);
}

/// Row r's int8 x (R x for rotated experts, made into the rotation's buffers).
fn rowX(d: *Dev, x: *xcache.XCache, rx: *Scratch, bp: bpx.Layer, H: usize, r: usize) ![2]Ptr {
    if (bp.rot) |rt| {
        try x.rot.?.x(off(d.pf.x, r * H), rt.gu_seed);
        x.rot_seed = rt.dn_seed;
        return .{ x.rot.?.xq, x.rot.?.xs };
    }
    return .{ rx.xq + r * H, off(rx.xs, r * H / 64) };
}
