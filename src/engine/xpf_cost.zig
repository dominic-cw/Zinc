//! A streamed-expert layer's time for a chunk, given which experts the GPU takes (xpf.zig
//! autoEg): the copy stream needs copy(eg); the main line needs the trunk, then the GPU's
//! expert kernels beside the CPU's share. Layer = max(copy, trunk + max(gpu, cpu)).
//! Rates at 8 of 256 2048x512 experts (3070 Ti, 9700X at 8 threads; docs/33), scaled.
//! `copy_gbs` instead is measured at startup (xpf.zig `measuredCopyGbs`, one short
//! pinned copy); the default here is only what it falls back to.
const std = @import("std");
const xhot = @import("xhot.zig");

pub const Cost = struct {
    copy_gbs: f64 = 26, // pinned RAM -> VRAM
    trunk_us: f64 = 6, // a GDN layer's serial GPU work a token (round 3: ~3.8)
    gpu_us: f64 = 1.95, // the streamed expert kernels a token, every slot (4.0 ms at 2048)
    slot_us: f64 = 2.1, // the CPU's kernels a slot when compute-bound (17 us a token at 2048)
    read_us: f64 = 40, // the CPU reading an expert's weights (fits the sweep: 1/2, 3/8, 1/4 at 256-1024)
    trip_us: f64 = 0.5, // x down and y up a token when the CPU has a share
    trust: f64 = 0.5, // of a profile (else of the chunk before), the rest uniform: chunks drift
    run_us: f64 = 7, // a run of adjacent experts' four copies (6.7 -> 7.0 ms a layer, 256 tokens)
    late_us: f64 = 100, // skip: routing read back to the late copies queued (trunk modelled)

    /// ZINC_XPF_COST=copy_gbs,trunk_us,gpu_us,slot_us,read_us,trip_us,trust,run_us,late_us
    /// (empty keeps one).
    pub fn fromEnv() Cost {
        var c: Cost = .{};
        const v = std.c.getenv("ZINC_XPF_COST") orelse return c;
        var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
        inline for (.{ "copy_gbs", "trunk_us", "gpu_us", "slot_us", "read_us", "trip_us", "trust", "run_us", "late_us" }) |f| {
            if (it.next()) |s| @field(c, f) = std.fmt.parseFloat(f64, s) catch @field(c, f);
        }
        return c;
    }
};

/// GB/s of a pinned host-to-device copy of `bytes` timed at `ms` (stream events or wall
/// clock), the rate the copy term uses; a rate the modelled copy could not sustain (a
/// clock's tick, a launch-only time) or a non-positive one keeps `fallback`: measured
/// rates only ever widen the gap from it by the sanity band.
pub fn copyRate(bytes: usize, ms: f64, fallback: f64) f64 {
    if (!(ms > 0) or bytes == 0) return fallback;
    const r = @as(f64, @floatFromInt(bytes)) / (ms * 1e6); // bytes / ms -> GB/s
    return if (r > 0 and r <= 256) r else fallback;
}

/// The copy rate a measured one may replace `fallback` with, by its own plausibility
/// band around it (a PCIe 3.0 x8 link is ~4x under the modelled 26; a tick or a failed
/// queue is not a rate at all). The default machine measures near the fallback, so its
/// split is unchanged.
pub fn saneCopyRate(measured: f64) f64 {
    const fallback: f64 = 26;
    if (!(measured > 0)) return fallback;
    return std.math.clamp(measured, fallback / 16, fallback * 4);
}

/// The CPU factor the next split uses, from this chunk's measured share `ms` over the
/// modelled `model_ms` on cpu_k's base. Unbounded above (a CPU 40-60x the modelled
/// slot, audit 1211-cpu F3, must be expressible or the split strands experts on it);
/// the floor keeps a fast CPU from zeroing the CPU terms. Half-way per settle.
pub fn nextCpuK(k: f64, ms: f64, model_ms: f64) f64 {
    if (!(model_ms >= 1)) return k;
    return 0.5 * k + 0.5 * @max(ms / model_ms, 0.05);
}

/// A layer's shape: experts, top-k, and the scale of a slot (k*H*I) and an expert's bytes
/// against the reference (8 x 2048 x 512, 1.36 MB).
pub const Shape = struct {
    E: usize,
    k: usize,
    expert_bytes: usize,
    work: f64 = 1, // H * I / (2048 * 512)

    pub fn of(E: usize, k: usize, H: usize, I: usize, expert_bytes: usize) Shape {
        return .{ .E = E, .k = k, .expert_bytes = expert_bytes, .work = @as(f64, @floatFromInt(H * I)) / (2048 * 512) };
    }
};

/// How many of a layer's streamed experts arrive over PCIe: one the VRAM expert cache
/// already holds (xpf.zig CacheSrc) is copied device-to-device, ~free against a 6.5-26
/// GB/s host copy, so it leaves the copy term (audit B3: on an 8 GB card 25-29% of a
/// layer's copy). 1: every expert streamed from RAM, as before; a held share scales
/// the copy bytes down but not the per-run launch cost.
pub const held_all: f32 = 1;

/// ms for a layer of n tokens: share m[p] of the choices goes to the expert in place p, the
/// first eg on the GPU, copied in `runs` runs; `held` of them come from the VRAM cache
/// (device-to-device, not over PCIe; 0 with no cache attached: the model as before).
pub fn layerMs(c: Cost, s: Shape, m: []const f32, n: usize, eg: usize, runs: usize, held: f32) f64 {
    const nf: f64 = @floatFromInt(n);
    const slots = nf * @as(f64, @floatFromInt(s.k));
    const xb: f64 = @floatFromInt(s.expert_bytes);
    const copy = xb * @max(0, @as(f64, @floatFromInt(eg)) - @as(f64, held)) / (c.copy_gbs * 1e6) + c.run_us * @as(f64, @floatFromInt(runs)) / 1e3;
    const read = c.read_us * xb / 1359872;
    var hot: f64 = 0;
    var cpu: f64 = 0;
    for (m, 0..) |p, i| {
        const sl = slots * p;
        if (i < eg) {
            hot += p;
        } else {
            // an expert touched by few slots is bound by reading its weights
            cpu += @max(sl * c.slot_us * s.work, read * (1 - @exp(-sl)));
        }
    }
    if (eg < s.E) cpu += c.trip_us * nf * s.work;
    const gpu = c.gpu_us * nf * s.work * hot;
    return @max(copy, (c.trunk_us * nf + @max(gpu, cpu)) / 1e3);
}

/// With skip, a layer's pieces [0, je) copy before its routing is known, the rest after and
/// only their routed experts. The early copies must outlast the gap from the layer before's
/// last copy to this layer's routing (that layer's last piece of kernels, then the trunk:
/// measured, else modelled) or the copy stream idles. The fewest whole pieces that do.
pub fn earlyPieces(c: Cost, s: Shape, n: usize, eg: usize, pe: usize, trunk_ms: ?f64) usize {
    const ppl = (eg + pe - 1) / pe;
    const per = @as(f64, @floatFromInt(s.expert_bytes * pe)) / (c.copy_gbs * 1e6);
    const nf: f64 = @floatFromInt(n);
    const gap = (trunk_ms orelse (c.trunk_us * nf + c.late_us) / 1e3) + tail(c, s, n, ppl);
    const j: usize = @intFromFloat(@min(1e6, @ceil(gap / per)));
    return std.math.clamp(j, 1, ppl);
}

/// A piece's kernels (after its copy, the last of a layer ends it).
fn tail(c: Cost, s: Shape, n: usize, ppl: usize) f64 {
    return c.gpu_us * @as(f64, @floatFromInt(n)) * s.work / @as(f64, @floatFromInt(ppl)) / 1e3;
}

/// ms for a layer of n tokens with skip: shares m and routing odds pr by place (1 or 0 when
/// known), the first `early` places copied whatever the routing (runs_e copy runs), the
/// routed late ones in runs_l. The copy stream, or the trunk then the late copies and the
/// last piece's kernels, the GPU's kernels or the CPU's (the trunk as layerMs has it, or
/// trunk_ms; the host's turn to launch is in both).
pub fn layerSkipMs(c: Cost, s: Shape, m: []const f32, pr: []const f32, n: usize, eg: usize, early: usize, pe: usize, runs_e: f64, runs_l: f64, trunk_ms: ?f64, held: f32) f64 {
    const nf: f64 = @floatFromInt(n);
    const slots = nf * @as(f64, @floatFromInt(s.k));
    const xb: f64 = @floatFromInt(s.expert_bytes);
    const read = c.read_us * xb / 1359872;
    var late: f64 = 0;
    var hot: f64 = 0;
    var cpu: f64 = 0;
    // held experts copy device-to-device: out of the late odds, and the early pieces
    // count only what still rides PCIe (held <= eg, clamped in heldShare)
    const held_e = @min(held, @as(f32, @floatFromInt(early)));
    const held_l = @max(0, held - held_e);
    for (m, 0..) |p, i| {
        const sl = slots * p;
        if (i < eg) {
            hot += p;
            if (i >= early) late += pr[i];
        } else cpu += @max(sl * c.slot_us * s.work, read * (1 - @exp(-sl))); // as layerMs
    }
    if (eg < s.E) cpu += c.trip_us * nf * s.work;
    const gpu = c.gpu_us * nf * s.work * hot;
    const to_copy = @max(0, late - held_l);
    const cl = (to_copy * xb / c.copy_gbs + c.run_us * runs_l * 1e3) / 1e6;
    const copy = (@max(0, @as(f64, @floatFromInt(early)) - held_e) * xb / c.copy_gbs + c.run_us * runs_e * 1e3) / 1e6 + cl;
    const tr = trunk_ms orelse c.trunk_us * nf / 1e3;
    return @max(copy, tr + @max(cl + tail(c, s, n, (eg + pe - 1) / pe), @max(gpu, cpu) / 1e3));
}

/// Copy runs with skip, early and late (expected), places ids with routing odds pr.
pub fn runsSkip(ids: []const u16, pr: []const f32, early: usize, eg: usize, pe: usize) [2]f64 {
    var r = [2]f64{ 0, 0 };
    for (0..eg) |p| {
        const adj = p % pe != 0 and ids[p] == ids[p - 1] + 1;
        const on: f64 = if (!adj) 0 else if (p - 1 < early) 1 else pr[p - 1];
        if (p < early) r[0] += 1 - on else r[1] += pr[p] * (1 - on);
    }
    return r;
}

/// The odds some token of n routes to each expert: from the chunk before's counts cnt (a
/// half added to each), else from shares sc.
pub fn odds(cnt: []const u32, sc: []const f32, n: usize, k: usize, out: []f32) void {
    var tot: f64 = 0;
    for (cnt) |v| tot += @floatFromInt(v);
    const nk: f64 = @floatFromInt(n * k);
    const h = 0.5 * @as(f64, @floatFromInt(cnt.len));
    for (out, cnt, sc) |*o, v, q| {
        const l = if (tot > 0) nk * (@as(f64, @floatFromInt(v)) + 0.5) / (tot + h) else nk * q;
        o.* = @floatCast(1 - @exp(-l));
    }
}

/// With skip, a layer's order at je early pieces: shares sc and odds pr by id; hottest first
/// (rank) puts the likeliest routed early and the unlikeliest late. ms modelled; ties id.
pub fn skipBest(c: Cost, s: Shape, sc: []const f32, pr: []const f32, rank: []const u16, n: usize, eg: usize, pe: usize, je: usize, o: Order, trunk_ms: ?f64, held: f32) Choice {
    const early = @min(eg, je * pe);
    var best: Choice = .{ .ms = std.math.inf(f64), .hot = false };
    for ([_]bool{ false, true }) |hot| {
        if ((hot and o == .id) or (!hot and o == .hot)) continue;
        var ids: [1024]u16 = undefined;
        var m: [1024]f32 = undefined;
        var p: [1024]f32 = undefined;
        if (hot) {
            xhot.split(rank, early, eg, ids[0..s.E]);
        } else for (ids[0..s.E], 0..) |*v, e| {
            v.* = @intCast(e);
        }
        for (ids[0..s.E], m[0..s.E], p[0..s.E]) |e, *a, *b| {
            a.* = sc[e];
            b.* = pr[e];
        }
        const rs = runsSkip(ids[0..s.E], p[0..s.E], early, eg, pe);
        const t = layerSkipMs(c, s, m[0..s.E], p[0..s.E], n, eg, early, pe, rs[0], rs[1], trunk_ms, held);
        if (t < best.ms * (1 - 1e-9)) best = .{ .ms = t, .hot = hot };
    }
    return best;
}

/// The model's us for the CPU's kernels over experts `ids` with slots start[e + 1] - start[e]
/// (the trips up and down not included: noteCpu times the kernels alone).
pub fn cpuUs(c: Cost, s: Shape, start: []const u32, ids: []const u16) f64 {
    const read = c.read_us * @as(f64, @floatFromInt(s.expert_bytes)) / 1359872;
    var us: f64 = 0;
    for (ids) |e| {
        const sl: f64 = @floatFromInt(start[e + 1] - start[e]);
        if (sl > 0) us += @max(sl * c.slot_us * s.work, read);
    }
    return us;
}

/// Copy runs when the first eg of `rank` stream in ascending id, pieces of pe.
pub fn runsOf(rank: []const u16, eg: usize, pe: usize) usize {
    var on: [1024]bool = undefined;
    @memset(on[0..rank.len], false);
    for (rank[0..eg]) |e| on[e] = true;
    var runs: usize = 0;
    var p: usize = 0;
    for (on[0..rank.len], 0..) |o, e| if (o) {
        if (p % pe == 0 or !on[e - 1]) runs += 1;
        p += 1;
    };
    return runs;
}

/// Which experts the CPU takes: the coldest by rank (hot), the highest ids (id), or the
/// faster of the two a layer (auto). ZINC_XPF_ORDER.
pub const Order = enum { auto, hot, id };
pub const Choice = struct { ms: f64, hot: bool };

/// A layer with expected shares sc (by id) and rank: its ms in the faster allowed order.
pub fn layerBest(c: Cost, s: Shape, sc: []const f32, rank: []const u16, n: usize, eg: usize, pe: usize, o: Order, held: f32) Choice {
    const ti = if (o == .hot) std.math.inf(f64) else layerMs(c, s, sc, n, eg, (eg + pe - 1) / pe, held);
    if (o == .id) return .{ .ms = ti, .hot = false };
    var m: [1024]f32 = undefined;
    for (m[0..s.E], rank) |*v, e| v.* = sc[e];
    const th = layerMs(c, s, m[0..s.E], n, eg, runsOf(rank, eg, pe), held);
    return if (th < ti) .{ .ms = th, .hot = true } else .{ .ms = ti, .hot = false };
}

/// The held experts' share of a layer's candidates: `held` is the fraction of the
/// layer's experts the VRAM cache holds (resident: 1; slots: landed/E). Returns
/// the count out of `eg` streamed, at most eg. With no cache attached the caller
/// passes 0 and the split is exactly as before.
pub fn heldShare(held: f32, eg: usize) f32 {
    if (!(held > 0) or eg == 0) return 0;
    return @min(@as(f32, @floatFromInt(eg)), @as(f32, @floatFromInt(eg)) * held);
}

/// The layers' summed ms at eg (sc and rank [layer][E]).
pub fn total(c: Cost, s: Shape, sc: []const f32, rank: []const u16, n: usize, eg: usize, pe: usize, o: Order, held: f32) f64 {
    var t: f64 = 0;
    var l: usize = 0;
    while (l < sc.len) : (l += s.E) t += layerBest(c, s, sc[l..][0..s.E], rank[l..][0..s.E], n, eg, pe, o, heldShare(held, eg)).ms;
    return t;
}

/// The GPU's experts for n tokens: whole pieces of pe, at least one, the least summed time;
/// ties keep more on the GPU.
pub fn pick(c: Cost, s: Shape, sc: []const f32, rank: []const u16, n: usize, pe: usize, o: Order, held: f32) usize {
    var best: f64 = std.math.inf(f64);
    var at: usize = s.E;
    var eg: usize = s.E;
    while (true) {
        const t = total(c, s, sc, rank, n, eg, pe, o, held);
        if (t < best * (1 - 1e-9)) {
            best = t;
            at = eg;
        }
        if (eg <= pe) break;
        eg -= pe;
    }
    return at;
}

test "uniform routing at the real shape: half at 256, 3/8 at 512, 1/4 at 1024, none from 2048" {
    const s = Shape.of(256, 8, 2048, 512, 1359872);
    var m: [256]f32 = @splat(1.0 / 256.0);
    var id: [256]u16 = undefined;
    for (&id, 0..) |*v, e| v.* = @intCast(e);
    for ([_]usize{ 256, 512, 1024, 1536, 2048, 4096 }, [_]usize{ 128, 160, 192, 224, 256, 256 }) |n, eg| {
        try std.testing.expectEqual(eg, pick(.{}, s, &m, &id, n, 32, .auto, 0));
    }
    // a skewed layer (Zipf 1, the hot experts at random ids): the cold tail is cheap, so
    // hottest first wins where the CPU has a share, despite its copy runs
    var r = std.Random.DefaultPrng.init(1);
    var rank = id;
    r.random().shuffle(u16, &rank);
    var sum: f32 = 0;
    for (rank, 1..) |e, k| {
        m[e] = 1 / @as(f32, @floatFromInt(k));
        sum += m[e];
    }
    for (&m) |*p| p.* /= sum;
    try std.testing.expect(layerBest(.{}, s, &m, &rank, 1024, 192, 32, .auto, 0).hot);
    try std.testing.expectEqual(@as(usize, 8), runsOf(&id, 256, 32));
    try std.testing.expect(runsOf(&rank, 192, 32) > 8);
}

test "measured copy and CPU rates: injected rates drive the split, defaults untouched at 26 GB/s" {
    // the conversion: bytes and ms in, GB/s out; at the old constant it reproduces it
    try std.testing.expectApproxEqAbs(@as(f64, 26), copyRate(26_000_000, 1, 26), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 6.5), copyRate(6_500_000, 1, 26), 1e-9);
    try std.testing.expectEqual(@as(f64, 26), copyRate(26_000_000, 0, 26)); // no time: fallback
    try std.testing.expectEqual(@as(f64, 26), copyRate(0, 1, 26)); // no bytes: fallback
    // the sanity band: PCIe 3.0 x8 (~6.5) passes, junk falls back or clamps to the band
    try std.testing.expectEqual(@as(f64, 6.5), saneCopyRate(6.5));
    try std.testing.expectEqual(@as(f64, 26), saneCopyRate(0));
    try std.testing.expectEqual(@as(f64, 104), saneCopyRate(1e9));
    // a slower link really does double the copy-bound layer (all experts streamed)
    const s = Shape.of(256, 8, 2048, 512, 1359872);
    var m: [256]f32 = @splat(1.0 / 256.0);
    const fast = layerMs(.{}, s, &m, 256, 256, 8, 0);
    const slow = layerMs(.{ .copy_gbs = 13 }, s, &m, 256, 256, 8, 0);
    try std.testing.expect(slow > 1.9 * fast);
    // a CPU measured 40x the model's slot: nextCpuK follows it past the old 4x clamp,
    // and at that rate the split keeps every expert on the GPU
    try std.testing.expectApproxEqAbs(@as(f64, 20.75), nextCpuK(1.5, 4000, 100), 1e-9);
    try std.testing.expectEqual(@as(f64, 1.5), nextCpuK(1.5, 4000, 0)); // too little modelled: no move
    var id: [256]u16 = undefined;
    for (&id, 0..) |*v, e| v.* = @intCast(e);
    try std.testing.expectEqual(@as(usize, 160), pick(.{}, s, &m, &id, 512, 32, .auto, 0));
    try std.testing.expectEqual(@as(usize, 256), pick(.{ .slot_us = 84, .read_us = 1600 }, s, &m, &id, 512, 32, .auto, 0));
    // held experts (VRAM cache, B3): a quarter held takes a quarter off the copy term,
    // and on a PCIe 3.0 x8 link (6.5 GB/s) the freed copy buys more GPU experts
    try std.testing.expect(heldShare(0, 160) == 0);
    try std.testing.expectApproxEqAbs(@as(f32, 40), heldShare(0.25, 160), 1e-6);
    const held_ms = layerMs(.{ .copy_gbs = 6.5 }, s, &m, 256, 256, 8, 64);
    const full_ms = layerMs(.{ .copy_gbs = 6.5 }, s, &m, 256, 256, 8, 0);
    try std.testing.expect(held_ms < full_ms);
    try std.testing.expect(pick(.{ .copy_gbs = 6.5 }, s, &m, &id, 256, 32, .auto, 0.25) >= pick(.{ .copy_gbs = 6.5 }, s, &m, &id, 256, 32, .auto, 0));
}

test "skip: early pieces cover the trunk; the late copies pay where experts go unrouted" {
    const s = Shape.of(256, 8, 2048, 512, 1359872);
    // a piece copies in 1.67 ms; the modelled trunk at 512 tokens is 3.2 ms, at 2048 12.4
    try std.testing.expectEqual(@as(usize, 2), earlyPieces(.{}, s, 512, 256, 32, null));
    try std.testing.expectEqual(@as(usize, 8), earlyPieces(.{}, s, 2048, 256, 32, null));
    try std.testing.expectEqual(@as(usize, 5), earlyPieces(.{}, s, 2048, 256, 32, 7.0));
    try std.testing.expectEqual(@as(usize, 8), earlyPieces(.{}, s, 512, 256, 32, 60)); // attention
    try std.testing.expectEqual(@as(usize, 1), earlyPieces(.{}, s, 256, 256, 32, 0.2));
    // 512 tokens, a third of the late places unrouted: the copy shrinks by that third
    var m: [256]f32 = undefined;
    for (&m, 0..) |*p, i| p.* = if (i >= 64 and i % 3 == 0) 0 else 1;
    var sum: f32 = 0;
    for (m) |p| sum += p;
    for (&m) |*p| p.* /= sum;
    const all = layerMs(.{}, s, &m, 512, 256, 8, 0);
    var id: [256]u16 = undefined;
    for (&id, 0..) |*v, e| v.* = @intCast(e);
    var pr: [256]f32 = undefined;
    for (&pr, m) |*o, p| o.* = if (p > 0) 1 else 0;
    const rs = runsSkip(&id, &pr, 64, 256, 32);
    try std.testing.expectEqual(@as(f64, 2), rs[0]);
    try std.testing.expectEqual(@as(f64, 66), rs[1]); // after each gap, and at pieces
    const sk = layerSkipMs(.{}, s, &m, &pr, 512, 256, 64, 32, rs[0], rs[1], null, 0);
    try std.testing.expect(sk < 0.8 * all);
    try std.testing.expectApproxEqAbs(all, layerSkipMs(.{}, s, &m, &pr, 512, 256, 256, 32, 8, 0, null, 0), 1e-9);
    // half unrouted at random ids, known from the chunk before: hottest first puts them
    // late, id order copies half its early pieces for nothing
    var r = std.Random.DefaultPrng.init(2);
    var rank = id;
    r.random().shuffle(u16, &rank);
    var cnt: [256]u32 = undefined;
    for (rank, 0..) |e, i| cnt[e] = if (i >= 128) 0 else 32; // half unrouted
    var od: [256]f32 = undefined;
    odds(&cnt, &m, 512, 8, &od);
    try std.testing.expect(od[rank[0]] > 0.999 and od[rank[255]] < 0.5);
    for (&m, cnt) |*p, v| p.* = @as(f32, @floatFromInt(v)) / 4096;
    try std.testing.expect(skipBest(.{}, s, &m, &od, &rank, 512, 256, 32, 2, .auto, null, 0).hot);
    try std.testing.expect(!skipBest(.{}, s, &m, &od, &id, 512, 256, 32, 2, .auto, null, 0).hot); // (no ranking: a tie)
}

/// Shares in `rank` order from counts, `trust` of them and the rest uniform (all uniform
/// where a layer has none).
pub fn shares(cnt: []const u32, rank: []const u16, trust: f64, out: []f32) void {
    var all: f64 = 0;
    for (cnt) |v| all += @floatFromInt(v);
    const u = 1 / @as(f64, @floatFromInt(out.len));
    for (out, rank) |*o, e| o.* = if (all == 0) @floatCast(u) else @floatCast(trust * @as(f64, @floatFromInt(cnt[e])) / all + (1 - trust) * u);
}
