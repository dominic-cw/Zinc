//! Paired KL comparison (`zn kld --ref-topk ... --experts-a A --experts-b B`): both
//! candidates are scored on the SAME rows of the cached top-k references, and the
//! per-row difference (B - A) gets a bootstrap 95% interval. Resampling rows (fixed
//! seed) is the headline interval; a window-block interval rides along because rows
//! inside one window are correlated text.
const std = @import("std");
const topk = @import("kld_topk.zig");

pub const default_resamples: usize = 2000;
pub const default_seed: u64 = 42;
/// Rows a domain is scored on in paired mode unless --rows says otherwise. Sized in
/// docs/04: at the paired-difference sd Basalt's intervals imply (~0.25), 65,536 rows
/// give a 95% half-width of ~0.0019, under half the 0.005 delta worth resolving.
pub const default_rows: usize = 65_536;
/// The delta worth resolving; `requiredRows` sizes a run for half of it.
pub const target_delta: f64 = 0.005;

pub const Ci = struct {
    n: usize = 0,
    mean: f64 = 0,
    lo: f64 = 0, // 2.5th percentile of the bootstrap means
    hi: f64 = 0, // 97.5th
    sd: f64 = 0, // sample sd of the per-row values
    se: f64 = 0, // sd of the bootstrap means
};

const Stats = struct { mean: f64, sd: f64 };

fn sampleStats(xs: []const f64) Stats {
    if (xs.len == 0) return .{ .mean = 0, .sd = 0 };
    var s: f64 = 0;
    for (xs) |x| s += x;
    const m = s / @as(f64, @floatFromInt(xs.len));
    if (xs.len < 2) return .{ .mean = m, .sd = 0 };
    var v: f64 = 0;
    for (xs) |x| v += (x - m) * (x - m);
    return .{ .mean = m, .sd = @sqrt(v / @as(f64, @floatFromInt(xs.len - 1))) };
}

fn percentile(sorted: []const f64, p: f64) f64 {
    if (sorted.len == 0) return 0;
    const i: usize = @min(sorted.len - 1, @as(usize, @intFromFloat(p * @as(f64, @floatFromInt(sorted.len - 1)))));
    return sorted[i];
}

fn finish(a: std.mem.Allocator, boot: []f64, st: Stats, n: usize) Ci {
    defer a.free(boot);
    if (boot.len == 0) return .{ .n = n, .mean = st.mean, .lo = st.mean, .hi = st.mean, .sd = st.sd };
    std.mem.sort(f64, boot, {}, std.sort.asc(f64));
    const bs = sampleStats(boot);
    return .{ .n = n, .mean = st.mean, .lo = percentile(boot, 0.025), .hi = percentile(boot, 0.975), .sd = st.sd, .se = bs.sd };
}

/// Bootstrap mean of `xs`: resample rows with replacement, `resamples` times, fixed seed.
pub fn bootstrapMean(a: std.mem.Allocator, xs: []const f64, seed: u64, resamples: usize) !Ci {
    if (xs.len == 0 or resamples == 0) return .{ .n = xs.len };
    const boot = try a.alloc(f64, resamples);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    const n: f64 = @floatFromInt(xs.len);
    for (boot) |*b| {
        var s: f64 = 0;
        for (0..xs.len) |_| s += xs[r.uintLessThan(u32, @intCast(xs.len))];
        b.* = s / n;
    }
    return finish(a, boot, sampleStats(xs), xs.len);
}

/// Bootstrap means of two series over the SAME resampled rows (KL delta and top-1 delta):
/// one draw per row feeds both, so the pair costs one pass.
pub fn bootstrapPair(a: std.mem.Allocator, xs: []const f64, ys: []const f64, seed: u64, resamples: usize) ![2]Ci {
    std.debug.assert(xs.len == ys.len);
    if (xs.len == 0 or resamples == 0) return .{ .{}, .{} };
    const bx = try a.alloc(f64, resamples);
    const by = try a.alloc(f64, resamples);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    const n: f64 = @floatFromInt(xs.len);
    for (bx, by) |*mx, *my| {
        var sx: f64 = 0;
        var sy: f64 = 0;
        for (0..xs.len) |_| {
            const i = r.uintLessThan(u32, @intCast(xs.len));
            sx += xs[i];
            sy += ys[i];
        }
        mx.* = sx / n;
        my.* = sy / n;
    }
    return .{ finish(a, bx, sampleStats(xs), xs.len), finish(a, by, sampleStats(ys), ys.len) };
}

/// Bootstrap mean over blocks (windows): resample whole windows with replacement; a
/// resample's mean is its summed rows over its summed counts.
pub fn bootstrapBlocks(a: std.mem.Allocator, sums: []const f64, counts: []const usize, seed: u64, resamples: usize) !Ci {
    std.debug.assert(sums.len == counts.len);
    var tot: usize = 0;
    for (counts) |c| tot += c;
    if (sums.len == 0 or tot == 0 or resamples == 0) return .{ .n = tot };
    var mean: f64 = 0;
    for (sums) |s| mean += s;
    mean /= @floatFromInt(tot);
    const boot = try a.alloc(f64, resamples);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (boot) |*b| {
        var s: f64 = 0;
        var c: usize = 0;
        for (0..sums.len) |_| {
            const i = r.uintLessThan(u32, @intCast(sums.len));
            s += sums[i];
            c += counts[i];
        }
        b.* = if (c > 0) s / @as(f64, @floatFromInt(c)) else 0;
    }
    var ci = finish(a, boot, .{ .mean = mean, .sd = 0 }, tot);
    ci.sd = 0;
    return ci;
}

/// Rows needed for a 95% interval half-width of `target_delta / 2` at this per-row sd:
/// n = (1.96 * sd / half)^2, so a true delta of 0.005 lands clear of zero.
pub fn requiredRows(sd: f64) usize {
    if (sd <= 0) return 0;
    const half = target_delta / 2;
    const n = (1.959964 * sd / half) * (1.959964 * sd / half);
    return @max(@as(usize, 1), @as(usize, @intFromFloat(@ceil(n))));
}

pub const CiJson = struct {
    mean: f64 = 0,
    lo: f64 = 0,
    hi: f64 = 0,
    sd: f64 = 0,
    se: f64 = 0,
    block_lo: f64 = 0,
    block_hi: f64 = 0,
};

fn ciJson(c: Ci, block: Ci) CiJson {
    return .{ .mean = c.mean, .lo = c.lo, .hi = c.hi, .sd = c.sd, .se = c.se, .block_lo = block.lo, .block_hi = block.hi };
}

pub const DomainRow = struct {
    name: []const u8 = "",
    positions: usize = 0,
    kl_a: f64 = 0,
    kl_b: f64 = 0,
    mass_a: f64 = 0,
    mass_b: f64 = 0,
    delta_kl: CiJson = .{},
    delta_top1: CiJson = .{},
    top1_a: f64 = 0,
    top1_b: f64 = 0,
    required_rows: usize = 0, // for a 0.005 delta at this domain's delta sd
};

pub const Candidate = struct {
    experts: []const u8 = "",
    env: ?[]const u8 = null,
};

/// Free every candidate's rows (the report above holds only their figures).
pub fn freeRows(a: std.mem.Allocator, rows: []topk.Rows) void {
    for (rows) |*r| r.deinit(a);
}

pub const Report = struct {
    schema: []const u8 = "zinc-paired-kl/1",
    seed: u64 = default_seed,
    resamples: usize = default_resamples,
    rows_per_domain: usize = default_rows,
    a: Candidate = .{},
    b: Candidate = .{},
    delta: []const u8 = "B - A (negative KL delta: B is closer to the reference)",
    domains: []DomainRow = &.{},
    pooled: DomainRow = .{},
};

fn meanOf(xs: []const f64) f64 {
    return sampleStats(xs).mean;
}

/// One domain (or the pooled rows): A/B means, paired bootstrap intervals for the
/// per-row deltas, and the window-block intervals.
fn domainRow(a: std.mem.Allocator, name: []const u8, ra: *const topk.Rows, rb: *const topk.Rows, seed: u64, resamples: usize) !DomainRow {
    std.debug.assert(ra.kl.items.len == rb.kl.items.len);
    const n = ra.kl.items.len;
    const dkl = try a.alloc(f64, n);
    const dtop = try a.alloc(f64, n);
    for (dkl, dtop, ra.kl.items, rb.kl.items, ra.top1.items, rb.top1.items) |*dk, *dt, ka, kb, ta, tb| {
        dk.* = kb - ka;
        dt.* = tb - ta;
    }
    const pair = try bootstrapPair(a, dkl, dtop, seed, resamples);
    // window deltas: both candidates ran the same windows in the same order
    const w = @min(ra.win_sum.items.len, rb.win_sum.items.len);
    const wsum = try a.alloc(f64, w);
    const wtsum = try a.alloc(f64, w);
    const wcount = try a.alloc(usize, w);
    for (0..w) |i| {
        wsum[i] = rb.win_sum.items[i] - ra.win_sum.items[i];
        wtsum[i] = rb.win_top1_sum.items[i] - ra.win_top1_sum.items[i];
        wcount[i] = ra.win_n.items[i];
    }
    const bkl = try bootstrapBlocks(a, wsum, wcount, seed +% 1, resamples);
    const btop = try bootstrapBlocks(a, wtsum, wcount, seed +% 2, resamples);
    const nf: f64 = @floatFromInt(n);
    return .{
        .name = name,
        .positions = n,
        .kl_a = meanOf(ra.kl.items),
        .kl_b = meanOf(rb.kl.items),
        .mass_a = if (n > 0) ra.mass / nf else 0,
        .mass_b = if (n > 0) rb.mass / nf else 0,
        .delta_kl = ciJson(pair[0], bkl),
        .delta_top1 = ciJson(pair[1], btop),
        .top1_a = meanOf(ra.top1.items),
        .top1_b = meanOf(rb.top1.items),
        .required_rows = requiredRows(pair[0].sd),
    };
}

/// The full report from both candidates' per-domain rows.
pub fn build(a: std.mem.Allocator, names: []const []const u8, rows_a: []const topk.Rows, rows_b: []const topk.Rows, cand_a: Candidate, cand_b: Candidate, rows_cap: usize, seed: u64, resamples: usize) !Report {
    const rows = try a.alloc(DomainRow, names.len);
    for (rows, names, rows_a, rows_b) |*r, name, *ra, *rb| {
        r.* = try domainRow(a, name, ra, rb, seed, resamples);
    }
    // pooled: every row together (domains weigh by their positions)
    var pa: topk.Rows = .{};
    var pb: topk.Rows = .{};
    for (rows_a) |*r| {
        try pa.kl.appendSlice(a, r.kl.items);
        try pa.top1.appendSlice(a, r.top1.items);
        try pa.win_sum.appendSlice(a, r.win_sum.items);
        try pa.win_top1_sum.appendSlice(a, r.win_top1_sum.items);
        try pa.win_n.appendSlice(a, r.win_n.items);
        pa.mass += r.mass;
    }
    for (rows_b) |*r| {
        try pb.kl.appendSlice(a, r.kl.items);
        try pb.top1.appendSlice(a, r.top1.items);
        try pb.win_sum.appendSlice(a, r.win_sum.items);
        try pb.win_top1_sum.appendSlice(a, r.win_top1_sum.items);
        pb.mass += r.mass;
    }
    // Pooled block bootstrap must resample windows within each domain, not across the
    // pooled list; domainRow on the concatenated rows would mix them. It is the one
    // place the pooled row interval is reused for blocks below in pooledBlock().
    const pooled = try domainRow(a, "pooled", &pa, &pb, seed, resamples);
    const pooled2 = try pooledBlock(a, names.len, rows_a, rows_b, pooled, seed, resamples);
    return .{
        .seed = seed,
        .resamples = resamples,
        .rows_per_domain = rows_cap,
        .a = cand_a,
        .b = cand_b,
        .domains = rows,
        .pooled = pooled2,
    };
}

fn pooledBlock(a: std.mem.Allocator, domains: usize, rows_a: []const topk.Rows, rows_b: []const topk.Rows, base: DomainRow, seed: u64, resamples: usize) !DomainRow {
    if (domains == 0 or resamples == 0) return base;
    // per-domain window delta sums/counts, kept apart for stratified resampling
    const boot_kl = try a.alloc(f64, resamples);
    const boot_top = try a.alloc(f64, resamples);
    var rng = std.Random.DefaultPrng.init(seed +% 3);
    const r = rng.random();
    for (boot_kl, boot_top) |*bk, *bt| {
        var sk: f64 = 0;
        var st: f64 = 0;
        var c: usize = 0;
        for (rows_a, rows_b) |*ra, *rb| {
            const w = @min(ra.win_sum.items.len, rb.win_sum.items.len);
            if (w == 0) continue;
            for (0..w) |_| {
                const i = r.uintLessThan(u32, @intCast(w));
                sk += rb.win_sum.items[i] - ra.win_sum.items[i];
                st += rb.win_top1_sum.items[i] - ra.win_top1_sum.items[i];
                c += ra.win_n.items[i];
            }
        }
        bk.* = if (c > 0) sk / @as(f64, @floatFromInt(c)) else 0;
        bt.* = if (c > 0) st / @as(f64, @floatFromInt(c)) else 0;
    }
    var out = base;
    const ck = finish(a, boot_kl, .{ .mean = base.delta_kl.mean, .sd = 0 }, base.positions);
    const ct = finish(a, boot_top, .{ .mean = base.delta_top1.mean, .sd = 0 }, base.positions);
    out.delta_kl.block_lo = ck.lo;
    out.delta_kl.block_hi = ck.hi;
    out.delta_top1.block_lo = ct.lo;
    out.delta_top1.block_hi = ct.hi;
    return out;
}

pub fn printReport(rep: *const Report, out: *std.Io.Writer) !void {
    try out.print("paired KL, B - A (negative: B closer to the reference); rows bootstrap 95%, {d} resamples, seed {d}\n", .{ rep.resamples, rep.seed });
    try out.print("  A: {s}", .{rep.a.experts});
    if (rep.a.env) |e| try out.print(" ({s})", .{e});
    try out.print("\n  B: {s}", .{rep.b.experts});
    if (rep.b.env) |e| try out.print(" ({s})", .{e});
    try out.writeAll("\n");
    try out.print("  {s:<10} {s:>7}  {s:>7} {s:>7}  {s:<25} {s:<25}  {s:>6} {s:>6} {s:>6}\n", .{ "domain", "pos", "KL A", "KL B", "delta KL [95% rows]", "delta KL [95% windows]", "top1 A", "top1 B", "dTop1" });
    for (rep.domains) |*d| try printRow(d, out);
    try printRow(&rep.pooled, out);
    const under = rep.pooled.delta_kl.hi - rep.pooled.delta_kl.lo > target_delta;
    if (under) {
        try out.print("  note: the pooled interval is wider than {d}: under-powered for a {d} delta at this sd (needs ~{d} rows a domain)\n", .{ target_delta, target_delta, rep.pooled.required_rows });
    }
    try out.writeAll("  how to read: an interval clear of zero is a decision; one covering zero is not, however the means look.\n");
}

fn printRow(d: *const DomainRow, out: *std.Io.Writer) !void {
    const k = d.delta_kl;
    const t = d.delta_top1;
    try out.print("  {s:<10} {d:>7}  {d:.4} {d:.4}  {d:.4} [{d:.4}, {d:.4}] (sd {d:.3})  [{d:.4}, {d:.4}] blk  {d:.1}% {d:.1}% {d:.2}pt\n", .{
        d.name,         d.positions,    d.kl_a,       d.kl_b, k.mean, k.lo, k.hi, k.sd, k.block_lo, k.block_hi,
        100 * d.top1_a, 100 * d.top1_b, 100 * t.mean,
    });
}

test {
    _ = @import("kld_paired_test.zig");
}
