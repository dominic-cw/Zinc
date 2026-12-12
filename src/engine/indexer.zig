//! Learned-indexer scores and top-k group selection: one token (decode) or a whole prefill
//! chunk at once. Both give the same scores bit for bit (each dot product sums d in order,
//! with no fused multiply-add), so the same groups.
const std = @import("std");
const Pool = @import("pool.zig").Pool;
const dot = @import("math.zig").dot;
const Rows = @import("../kv/pages.zig").Rows;

/// Index keys of D floats each, 2^shift to a page; one page over a contiguous slice.
pub const Keys = struct {
    pages: []const [*]const f32,
    shift: u5,
    D: usize,
    len: usize,

    /// The keys in r (rows of D floats); valid until r changes.
    pub fn of(r: *const Rows, D: usize) Keys {
        std.debug.assert(r.row_bytes == D * 4);
        return .{ .pages = @ptrCast(r.pages.items), .shift = r.shift, .D = D, .len = r.len };
    }

    /// n keys at p[0]: p must outlive the view.
    pub fn flat(p: *const [*]const f32, D: usize, n: usize) Keys {
        return .{ .pages = p[0..1], .shift = 31, .D = D, .len = n };
    }

    pub fn key(k: Keys, g: usize) [*]const f32 {
        return k.pages[g >> k.shift] + (g & (k.pageKeys() - 1)) * k.D;
    }

    pub fn pageKeys(k: Keys) usize {
        return @as(usize, 1) << k.shift;
    }
};

/// Indexer score of every past group: sum over heads of relu(q_h . key) / sqrt(D). Long
/// contexts have thousands of groups a token, so ranges of them go to the pool (the same
/// arithmetic per group, so the same scores).
pub fn scoreGroups(pool: ?*Pool, iq: []const f32, keys: Keys, ih: usize, D: usize, scores: []f32) void {
    const Job = struct {
        iq: []const f32,
        keys: Keys,
        ih: usize,
        D: usize,
        scores: []f32,
        const per = 512;
        fn work(p: *anyopaque, t: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const inv_sqrt_d = 1.0 / @sqrt(@as(f32, @floatFromInt(j.D)));
            const g1 = @min(j.scores.len, (t + 1) * per);
            scoreRange(j, t * per, g1, inv_sqrt_d);
        }
        /// Scores groups lo..hi. Eight at a time, each head's dot in a vector register as
        /// scoreBlock does: per group the d sum is still in order (no FMA), so the bits
        /// match scoreBlock and the GPU, in any order across groups. The remainder is
        /// the scalar chain (dot, in order). Keys land in one page (8 groups at a time).
        fn scoreRange(j: *@This(), lo0: usize, hi: usize, inv_sqrt_d: f32) void {
            var lo = lo0;
            const nb = 8;
            const V8 = @Vector(nb, f32);
            const zero8: V8 = @splat(0.0);
            while (lo + nb <= hi and (lo & (j.keys.pageKeys() - 1)) + nb <= j.keys.pageKeys()) {
                const base = j.keys.key(lo);
                var sum: V8 = zero8;
                for (0..j.ih) |h| {
                    var acc: V8 = zero8;
                    const qh = j.iq[h * j.D ..][0..j.D];
                    for (qh, 0..) |qv, d| {
                        var kv: [nb]f32 = undefined;
                        inline for (0..nb) |k| kv[k] = base[k * j.D + d];
                        acc += @as(V8, @splat(qv)) * @as(V8, kv);
                    }
                    sum += @max(acc, zero8);
                }
                const outv: [nb]f32 = sum * @as(V8, @splat(inv_sqrt_d));
                inline for (0..nb) |k| j.scores[lo + k] = outv[k];
                lo += nb;
            }
            while (lo < hi) : (lo += 1) {
                const key = j.keys.key(lo)[0..j.D];
                var sum: f32 = 0.0;
                for (0..j.ih) |h| sum += @max(dot(j.iq[h * j.D ..][0..j.D], key), 0.0);
                j.scores[lo] = sum * inv_sqrt_d;
            }
        }
    };
    var job: Job = .{ .iq = iq, .keys = keys, .ih = ih, .D = D, .scores = scores };
    const tasks = (scores.len + Job.per - 1) / Job.per;
    if (pool != null and tasks > 1) pool.?.run(tasks, &job, Job.work) else for (0..tasks) |t| Job.work(&job, t);
}

/// Tokens per block: one SIMD lane each.
pub const L = 16;
const V = @Vector(L, f32);
const max_qd = 1024; // ih * D a block's transposed queries hold

/// The chunk's selections. Token t (at position p0 + t, iq row t with `stride` floats, the
/// ih queries first) sees the n_g = (p0+t+1)/gsz groups closed by then; it gets groups
/// 0..n_g at or under the budget kb, else its top kb (ties to the lower index, ascending),
/// in sel[t*kb..][0..min(n_g, kb)]. Blocks of L tokens go to the pool and stream over key
/// tiles, so no tokens x groups score matrix exists. A token keeps up to 2kb candidates
/// that beat its running kb-th best and cuts them back to kb when full. Under the order
/// (score down, index up) the top kb is one set whatever order the groups come in, so with
/// finite scores (relu sums are) it is the set selectTopK picks.
pub fn selectChunk(pool: ?*Pool, alloc: std.mem.Allocator, iq: []const f32, stride: usize, keys: Keys, ih: usize, D: usize, p0: usize, n: usize, gsz: usize, kb: usize, sel: []u32) !void {
    std.debug.assert(ih * D <= max_qd and keys.len >= (p0 + n) / gsz);
    const cs = try alloc.alloc(f32, n * 2 * kb); // candidate scores
    defer alloc.free(cs);
    const ci = try alloc.alloc(u32, n * 2 * kb); // and groups
    defer alloc.free(ci);
    const Job = struct {
        iq: []const f32,
        stride: usize,
        keys: Keys,
        ih: usize,
        D: usize,
        p0: usize,
        n: usize,
        gsz: usize,
        kb: usize,
        sel: []u32,
        cs: []f32,
        ci: []u32,
        fn work(p: *anyopaque, b: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            selectBlock(j, b * L, @min(L, j.n - b * L));
        }
    };
    var job: Job = .{ .iq = iq, .stride = stride, .keys = keys, .ih = ih, .D = D, .p0 = p0, .n = n, .gsz = gsz, .kb = kb, .sel = sel, .cs = cs, .ci = ci };
    const blocks = (n + L - 1) / L;
    if (pool) |pl| pl.run(blocks, &job, Job.work) else for (0..blocks) |b| Job.work(&job, b);
}

const U = @Vector(L, u32);

fn selectBlock(j: anytype, t0: usize, tn: usize) void {
    const kb = j.kb;
    const D = j.D;
    var lim: [L]u32 = @splat(0); // a lane takes groups below this (0: it does not score)
    var gmax: usize = 0;
    for (0..tn) |i| {
        const ng = (j.p0 + t0 + i + 1) / j.gsz;
        gmax = @max(gmax, ng);
        if (ng > kb) {
            lim[i] = @intCast(ng);
        } else for (j.sel[(t0 + i) * kb ..][0..ng], 0..) |*s, g| {
            s.* = @intCast(g);
        }
    }
    if (gmax <= kb) return;

    var qt: [max_qd]V = undefined; // [h*D + d] lane i = token t0+i
    for (0..j.ih * D) |k| {
        var v: [L]f32 = @splat(0);
        for (0..tn) |i| v[i] = j.iq[(t0 + i) * j.stride + k];
        qt[k] = v;
    }
    var cnt: [L]usize = @splat(0);
    var ts: [L]f32 = @splat(-std.math.inf(f32)); // running kb-th best: take all at first
    var ti: [L]u32 = @splat(std.math.maxInt(u32));
    const limv: U = lim;
    const tile = 64;
    var buf: [tile][L]f32 = undefined;
    var g: usize = 0;
    while (g < gmax) : (g += tile) {
        const gt = @min(tile, gmax - g);
        var k: usize = 0;
        while (k < gt) { // runs within a page: one a tile when pages hold 64n keys
            const run = @min(gt - k, j.keys.pageKeys() - ((g + k) & (j.keys.pageKeys() - 1)));
            const base = j.keys.key(g + k);
            var r: usize = 0;
            while (r + 8 <= run) : (r += 8) scoreBlock(8, qt[0 .. j.ih * D], base + r * D, j.ih, D, buf[k + r ..][0..8]);
            while (r < run) : (r += 1) scoreBlock(1, qt[0 .. j.ih * D], base + r * D, j.ih, D, buf[k + r ..][0..1]);
            k += run;
        }
        for (0..gt) |gi| {
            const gg: u32 = @intCast(g + gi);
            const s: V = buf[gi];
            const gv: U = @splat(gg);
            const tsv: V = ts;
            const tiv: U = ti;
            const one: U = @splat(1);
            const zero: U = @splat(0);
            const beats = @select(u32, s > tsv, one, zero) | (@select(u32, s == tsv, one, zero) & @select(u32, gv < tiv, one, zero));
            const take = beats & @select(u32, gv < limv, one, zero);
            if (@reduce(.Or, take) == 0) continue;
            var bits: @Int(.unsigned, L) = @bitCast(take != zero); // lanes taking it
            while (bits != 0) : (bits &= bits - 1) {
                const i = @ctz(bits);
                const c = (t0 + i) * 2 * kb;
                j.cs[c + cnt[i]] = buf[gi][i];
                j.ci[c + cnt[i]] = gg;
                cnt[i] += 1;
                if (cnt[i] == 2 * kb) {
                    cut(j.cs[c..][0..cnt[i]], j.ci[c..][0..cnt[i]], kb);
                    cnt[i] = kb;
                    ts[i] = j.cs[c + kb - 1];
                    ti[i] = j.ci[c + kb - 1];
                }
            }
        }
    }
    for (0..tn) |i| {
        if (lim[i] == 0) continue;
        const c = (t0 + i) * 2 * kb;
        cut(j.cs[c..][0..cnt[i]], j.ci[c..][0..cnt[i]], kb);
        const out = j.sel[(t0 + i) * kb ..][0..kb];
        @memcpy(out, j.ci[c..][0..kb]);
        std.mem.sort(u32, out, {}, std.sort.asc(u32));
    }
}

/// Scores of the nb keys at keys for every lane, summed exactly as scoreGroups sums them.
inline fn scoreBlock(comptime nb: usize, qt: []const V, keys: [*]const f32, ih: usize, D: usize, out: *[nb][L]f32) void {
    const zero: V = @splat(0);
    var sum: [nb]V = @splat(zero);
    for (0..ih) |h| {
        var acc: [nb]V = @splat(zero);
        const qh = qt[h * D ..][0..D];
        for (qh, 0..) |qv, d| {
            inline for (0..nb) |k| acc[k] += qv * @as(V, @splat(keys[k * D + d]));
        }
        inline for (0..nb) |k| sum[k] += @max(acc[k], zero);
    }
    const inv: V = @splat(1.0 / @sqrt(@as(f32, @floatFromInt(D))));
    inline for (0..nb) |k| out[k] = sum[k] * inv;
}

/// Group a (score sa) ranks below group b; no two groups tie, their indices differ.
fn worse(sa: f32, a: u32, sb: f32, b: u32) bool {
    return sa < sb or (sa == sb and a > b);
}

/// Quickselect: the kb best candidates to the front, the kb-th best at kb-1.
fn cut(cs: []f32, ci: []u32, kb: usize) void {
    const p = kb - 1;
    var lo: usize = 0;
    var hi: usize = cs.len;
    while (hi - lo > 1) {
        swap(cs, ci, lo + (hi - lo) / 2, hi - 1);
        const ps = cs[hi - 1];
        const pi = ci[hi - 1];
        var st = lo;
        for (lo..hi - 1) |x| { // branchless Lomuto: swap always, keep it if it beats the pivot
            const xs = cs[x];
            const xi = ci[x];
            cs[x] = cs[st];
            ci[x] = ci[st];
            cs[st] = xs;
            ci[st] = xi;
            st += @intFromBool(ps < xs) | (@intFromBool(ps == xs) & @intFromBool(pi > xi));
        }
        swap(cs, ci, st, hi - 1);
        if (st == p) return;
        if (st < p) lo = st + 1 else hi = st;
    }
}

fn swap(cs: []f32, ci: []u32, a: usize, b: usize) void {
    std.mem.swap(f32, &cs[a], &cs[b]);
    std.mem.swap(u32, &ci[a], &ci[b]);
}

/// The per-token path (attn.core) for each token of a chunk.
fn selectEach(pool: ?*Pool, alloc: std.mem.Allocator, iq: []const f32, stride: usize, keys: Keys, ih: usize, D: usize, p0: usize, n: usize, gsz: usize, kb: usize, sel: []u32) !void {
    const scores = try alloc.alloc(f32, (p0 + n) / gsz);
    defer alloc.free(scores);
    for (0..n) |t| {
        const ng = (p0 + t + 1) / gsz;
        const s = sel[t * kb ..][0..@min(ng, kb)];
        if (ng <= kb) {
            for (s, 0..) |*v, g| v.* = @intCast(g);
        } else {
            scoreGroups(pool, iq[t * stride ..][0 .. ih * D], keys, ih, D, scores[0..ng]);
            @import("math.zig").selectTopK(scores[0..ng], s);
        }
    }
}

test "a chunk selects the same groups as token by token" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    const pool = try Pool.create(a, std.testing.io, 4);
    defer pool.destroy();
    const Case = struct { ih: usize, D: usize, kb: usize, groups: usize, n: usize, off: usize };
    const cases = [_]Case{
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 600, .n = 512, .off = 0 }, // crosses the budget
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 600, .n = 64, .off = 2 },
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 1500, .n = 512, .off = 3 },
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 1500, .n = 7, .off = 1 },
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 1500, .n = 1, .off = 0 },
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 1500, .n = 64, .off = 0 },
        .{ .ih = 3, .D = 16, .kb = 2, .groups = 40, .n = 37, .off = 1 }, // the tiny model's shape
    };
    for (cases) |cs| {
        const gsz = 4;
        const p0 = cs.groups * gsz + cs.off - cs.n; // groups close inside the chunk
        const stride = (cs.ih + 1) * cs.D;
        const iq = try a.alloc(f32, cs.n * stride);
        defer a.free(iq);
        const keys = try a.alloc(f32, cs.groups * cs.D);
        defer a.free(keys);
        for (iq) |*v| v.* = r.floatNorm(f32);
        for (keys) |*v| v.* = r.floatNorm(f32);
        // ties: a quarter of the keys repeat an earlier one, and some are coarse
        for (1..cs.groups) |g| switch (r.uintLessThan(u8, 8)) {
            0, 1 => @memcpy(keys[g * cs.D ..][0..cs.D], keys[r.uintLessThan(usize, g) * cs.D ..][0..cs.D]),
            2 => for (keys[g * cs.D ..][0..cs.D]) |*v| {
                v.* = @round(v.*);
            },
            else => {},
        };
        const want = try a.alloc(u32, cs.n * cs.kb);
        defer a.free(want);
        const got = try a.alloc(u32, cs.n * cs.kb);
        defer a.free(got);
        const kf = Keys.flat(&keys.ptr, cs.D, cs.groups);
        try selectEach(pool, a, iq, stride, kf, cs.ih, cs.D, p0, cs.n, gsz, cs.kb, want);
        for ([_]?*Pool{ null, pool }) |pl| {
            @memset(got, 0);
            try selectChunk(pl, a, iq, stride, kf, cs.ih, cs.D, p0, cs.n, gsz, cs.kb, got);
            for (0..cs.n) |t| {
                const m = @min((p0 + t + 1) / gsz, cs.kb);
                try std.testing.expectEqualSlices(u32, want[t * cs.kb ..][0..m], got[t * cs.kb ..][0..m]);
            }
        }
    }
}

test "indexer scores are the same with and without the pool" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(21);
    const r = prng.random();
    const ih = 4;
    const D = 128;
    const n = 2000;
    const iq = try a.alloc(f32, ih * D);
    defer a.free(iq);
    const keys = try a.alloc(f32, n * D);
    defer a.free(keys);
    for (iq) |*v| v.* = r.floatNorm(f32);
    for (keys) |*v| v.* = r.floatNorm(f32);
    const s1 = try a.alloc(f32, n);
    defer a.free(s1);
    const s2 = try a.alloc(f32, n);
    defer a.free(s2);
    const kf = Keys.flat(&keys.ptr, D, n);
    scoreGroups(null, iq, kf, ih, D, s1);
    const pool = try Pool.create(a, std.testing.io, 4);
    defer pool.destroy();
    scoreGroups(pool, iq, kf, ih, D, s2);
    try std.testing.expectEqualSlices(f32, s1, s2);
}

test "8-at-a-time scoring matches the scalar chain bit for bit, paged or not" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(99);
    const r = prng.random();
    const pool = try Pool.create(a, std.testing.io, 4);
    defer pool.destroy();
    // scalar oracle: in-order dot per head (math.dot), independent of scoreGroups
    const oracle = struct {
        fn f(iq: []const f32, key: []const f32, ih: usize, D: usize) f32 {
            var sum: f32 = 0.0;
            for (0..ih) |h| sum += @max(dot(iq[h * D ..][0..D], key), 0.0);
            return sum * (1.0 / @sqrt(@as(f32, @floatFromInt(D))));
        }
    };
    for ([_]struct { ih: usize, D: usize, ng: usize }{ .{ .ih = 4, .D = 128, .ng = 2001 }, .{ .ih = 3, .D = 16, .ng = 41 }, .{ .ih = 1, .D = 1, .ng = 9 } }) |cs| {
        const iq = try a.alloc(f32, cs.ih * cs.D);
        defer a.free(iq);
        const keys = try a.alloc(f32, cs.ng * cs.D);
        defer a.free(keys);
        for (iq) |*v| v.* = r.floatNorm(f32);
        for (keys) |*v| v.* = r.floatNorm(f32);
        const want = try a.alloc(f32, cs.ng);
        defer a.free(want);
        for (0..cs.ng) |g| want[g] = oracle.f(iq, keys[g * cs.D ..][0..cs.D], cs.ih, cs.D);
        const got = try a.alloc(f32, cs.ng);
        defer a.free(got);
        const kf = Keys.flat(&keys.ptr, cs.D, cs.ng);
        for ([_]?*Pool{ null, pool }) |pl| {
            scoreGroups(pl, iq, kf, cs.ih, cs.D, got);
            try std.testing.expectEqualSlices(u32, @ptrCast(want), @ptrCast(got));
        }
        var rows: Rows = .{ .row_bytes = cs.D * 4, .shift = 3 };
        defer rows.deinit(a);
        for (0..cs.ng) |g| @memcpy(try rows.put(a, g), std.mem.sliceAsBytes(keys[g * cs.D ..][0..cs.D]));
        scoreGroups(pool, iq, Keys.of(&rows, cs.D), cs.ih, cs.D, got);
        try std.testing.expectEqualSlices(u32, @ptrCast(want), @ptrCast(got));
    }
}

test "paged keys score and select as contiguous ones, bit for bit" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(33);
    const r = prng.random();
    const pool = try Pool.create(a, std.testing.io, 4);
    defer pool.destroy();
    const ih = 4;
    const D = 128;
    const kb = 512;
    const gsz = 4;
    const ng = 1531; // a ragged last page for every shift
    const n = 100;
    const p0 = ng * gsz - n;
    const stride = (ih + 1) * D;
    const iq = try a.alloc(f32, n * stride);
    defer a.free(iq);
    const keys = try a.alloc(f32, ng * D);
    defer a.free(keys);
    for (iq) |*v| v.* = r.floatNorm(f32);
    for (keys) |*v| v.* = r.floatNorm(f32);
    const kf = Keys.flat(&keys.ptr, D, ng);
    const want_s = try a.alloc(f32, ng);
    defer a.free(want_s);
    const got_s = try a.alloc(f32, ng);
    defer a.free(got_s);
    const want = try a.alloc(u32, n * kb);
    defer a.free(want);
    const got = try a.alloc(u32, n * kb);
    defer a.free(got);
    scoreGroups(null, iq, kf, ih, D, want_s);
    try selectChunk(null, a, iq, stride, kf, ih, D, p0, n, gsz, kb, want);
    for ([_]u5{ 2, 3, 6, 8 }) |shift| {
        var rows: Rows = .{ .row_bytes = D * 4, .shift = shift };
        defer rows.deinit(a);
        for (0..ng) |g| @memcpy(try rows.put(a, g), std.mem.sliceAsBytes(keys[g * D ..][0..D]));
        const kp = Keys.of(&rows, D);
        for ([_]?*Pool{ null, pool }) |pl| {
            scoreGroups(pl, iq, kp, ih, D, got_s);
            try std.testing.expectEqualSlices(u32, @ptrCast(want_s), @ptrCast(got_s));
            @memset(got, 0);
            try selectChunk(pl, a, iq, stride, kp, ih, D, p0, n, gsz, kb, got);
            try std.testing.expectEqualSlices(u32, want, got);
        }
    }
}
