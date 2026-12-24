pub const Drafter = struct {
    ctx: *anyopaque,
    /// History includes the pending last sample. Return the number of tokens
    /// written to out. The returned count must be at most out.len.
    propose: *const fn (ctx: *anyopaque, history: []const u32, out: []u32) usize,
    /// Called before prefill with the prefix already in the model state. If `kept` is true,
    /// the state came from the previous request or its prompt snapshot.
    prompt: ?*const fn (ctx: *anyopaque, prefix: []const u32, kept: bool) void = null,
    /// For stream-fed drafters. The state consumed `tokens` (a prefill chunk or a round
    /// starting with the old pending sample). Each token has one row in `streams`.
    accept: ?*const fn (ctx: *anyopaque, tokens: []const u32, streams: []const f32) void = null,
    /// Called when Session snapshots the state at the end of the prompt.
    mark: ?*const fn (ctx: *anyopaque) void = null,
    /// Feedback from a verifier round that received a proposal.
    observe: ?*const fn (ctx: *anyopaque, accepted: usize, drafted: usize) void = null,
    /// A block drafter (DFlash2): accept reads the target's taps of the tokens (State.taps,
    /// taps.zig, its own), not the final streams, and a proposal costs the same at any depth.
    taps: bool = false,
    /// The last proposal's confidences (each draft's probability under the drafter), one
    /// a draft; the count written (spec_pick cuts low ones).
    confidence: ?*const fn (ctx: *anyopaque, out: []f32) usize = null,
    /// In accept's place for a round this drafter did not draft (copied drafts, spec_copy):
    /// its work may wait for the next proposal.
    acceptLate: ?*const fn (ctx: *anyopaque, tokens: []const u32, streams: []const f32) void = null,
    /// Before propose: work acceptLate put off, timed apart from the drafts.
    catchUp: ?*const fn (ctx: *anyopaque) void = null,
    /// After a round: each verified node and the model's top token after it (recycling).
    rows: ?*const fn (ctx: *anyopaque, nodes: []const u32, top: []const u32) void = null,
};

/// Each batch with drafts copies the recurrent state once. Rejection
/// restores the snapshot and adds one batched replay of the retained inputs.
pub const Options = struct {
    drafter: Drafter,
    max_draft: usize = 4,
    /// Rounds without drafts (plain steps) for `pause` rounds whenever the running share
    /// of drafts accepted falls under this (0: never).
    min_accept: f32 = 0,
    pause: u32 = 16,
    /// A second drafter (prompt lookup next to MTP): on the device trunk, its
    /// draft is verified as a second branch of the same round (a two-branch tree).
    alt: ?Drafter = null,
    /// Depth from measured acceptance and round times (Depth), instead of max_draft always.
    adapt: bool = false,
    /// Several sources (spec_mix.zig): it plans each round; drafter and alt are its two.
    mix: ?*@import("spec_mix.zig").Mix = null,
    /// Depth's acceptance by position before its first round (null: 0.5 each).
    prior: ?[]const f64 = null,
};

/// The untuned Qwen4 MTP head's chained acceptance on a chat reply (zn mtp-accept, 400
/// positions, 2026-12-08): ZINC_SPEC_PRIOR=1 starts Depth there (code accepts ~0.8).
pub const mtp_prior = [_]f64{ 0.69, 0.65, 0.63, 0.58 };

/// MTP drafts start from mtp_prior unless ZINC_SPEC_PRIOR=0.
pub fn priorDefault() bool {
    return if (std.c.getenv("ZINC_SPEC_PRIOR")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
}

/// gen and serve adapt the depth unless ZINC_SPEC_FIXED=1 (always max_draft, and the gate).
pub fn adaptDefault() bool {
    return libc.getenv("ZINC_SPEC_FIXED") == null;
}

/// Two-branch rounds at this temperature (ZINC_TREE_GREEDY=1: only greedy ones, as before).
pub fn treeAt(temperature: f32) bool {
    return temperature <= 0 or libc.getenv("ZINC_TREE_GREEDY") == null;
}

/// Online draft depth (Options.adapt): each draft position's acceptance (given the ones
/// before it held) and the ms of a round of n rows, running averages (a size's first time
/// dropped: graphs record then); picks the depth with the most tokens a second (spec_cost),
/// 0 when plain steps win. Plain steps come first, until one is timed, and every 64th round
/// after; every 8th goes one deeper than the best, so the next position's acceptance stays
/// known (probe). Sizes not timed yet take the cost model's shape through the closest timed
/// one. For spec_pick: the second branch's acceptance, each size's distinct CPU experts,
/// the ms of one (fit to rounds' deviations from their size's mean), guess calibration.
pub const Depth = struct {
    pub const max = 8;
    pub const sizes = 2 * max + 3; // rows of a two-branch round, + 1
    pub const bins = 10;
    p: [max]f64 = @splat(0.5),
    pb: [max]f64 = @splat(0.5),
    pn: [max]f64 = @splat(prior_weight), // observations behind p (the prior counts prior_weight)
    pbn: [max]f64 = @splat(prior_weight),
    from_table: bool = false, // costs from table_ms before any is timed (seed: the MTP head); else the shape's
    cur: usize = 2, // the last pick, kept unless another beats it by switch_gain
    ms: [sizes]f64 = @splat(0), // [rows], 0: not timed yet
    dist: [sizes]f64 = @splat(-1), // [rows] distinct CPU experts, -1: not known
    seen: [sizes]u8 = @splat(0),
    draft_ms: f64 = 0,
    rounds: u64 = 0,
    /// A proposal's time does not grow with its depth (a block drafter): draft_ms is a
    /// proposal's, not a draft's.
    fixed_draft: bool = false,
    probe: bool = false, // the last pick went one deeper
    line: Line = .{}, // recent rounds' ms by rows (lineMs)
    cal: [bins]f64 = @splat(0.5), // acceptance by draft confidence (tenths), and its weight
    cal_n: [bins]f64 = @splat(0),
    fit_rd: f64 = 0, // decayed sums: ms deviation x distinct deviation, distinct deviation^2
    fit_dd: f64 = 0,
    guessed: f64 = 0, // decayed sums of spec_pick's guesses and the distinct that came
    got: f64 = 0,
    /// Round costs by context (below 4K, 16K, 64K tokens, past): ms, dist and seen are the
    /// bucket's in use; atContext swaps them (a bucket new to it starts from the last one's).
    tab: [ctx_edges.len + 1]Costs = @splat(.{}),
    bucket: usize = 0,

    pub const ctx_edges = [_]usize{ 4096, 16384, 65536 };
    const Costs = struct { ms: [sizes]f64 = @splat(0), dist: [sizes]f64 = @splat(-1), seen: [sizes]u8 = @splat(0), used: bool = false };

    pub const prior_weight = 3.0;
    pub const min_gain = 0.06; // the slowest an acceptance estimate moves
    pub const switch_gain = 1.03;
    /// Measured verify rounds of 1, 2, 3, 5 rows on the real model (bf16 trunk, 2026-12-08;
    /// 4 interpolated), ms: the cost before any round of the run is timed.
    pub const table_ms = [_]f64{ 20.2, 31.5, 37.1, 44.1, 51.1 };

    fn priorMs(d: *const Depth, n: usize) f64 {
        return if (d.from_table) tableMs(n) else shape.roundMs(n);
    }

    fn tableMs(n: usize) f64 {
        if (n <= table_ms.len) return table_ms[n - 1];
        return table_ms[table_ms.len - 1] + 7 * @as(f64, @floatFromInt(n - table_ms.len));
    }

    // zn bench round's rig at 40 layers, 20% of expert uses from VRAM
    const shape: cost.Costs = .{ .trunk_ms = 11.7, .row_ms = 1.5, .expert_ms = 0.028, .vram = 0.2 };

    pub fn observe(d: *Depth, accepted: usize, drafted: usize) void {
        update(&d.p, &d.pn, accepted, drafted);
    }

    /// The drafts' confidences of a round that accepted `accepted` of them.
    pub fn observeConf(d: *Depth, conf: []const f32, accepted: usize) void {
        for (conf[0..@min(conf.len, accepted + 1)], 0..) |c, i| {
            const b = bin(c);
            d.cal_n[b] = @min(d.cal_n[b] + 1, 50);
            d.cal[b] += (@as(f64, @floatFromInt(@intFromBool(i < accepted))) - d.cal[b]) / d.cal_n[b];
        }
    }

    /// Acceptance of draft position i at confidence c: its bin's, toward position i's.
    pub fn confAccept(d: *const Depth, i: usize, c: f32) f64 {
        const b = bin(c);
        return (d.cal_n[b] * d.cal[b] + 4 * d.p[@min(i, max - 1)]) / (d.cal_n[b] + 4);
    }

    fn bin(c: f32) usize {
        return @min(bins - 1, @as(usize, @intFromFloat(@max(0, c) * bins)));
    }

    /// A two-branch round's second branch, `drafted` of its drafts verified.
    pub fn observeAlt(d: *Depth, accepted: usize, drafted: usize) void {
        update(&d.pb, &d.pbn, accepted, drafted);
    }

    /// A mean of the prior and what came, then a running average once min_gain is the larger.
    fn update(p: *[max]f64, n: *[max]f64, accepted: usize, drafted: usize) void {
        for (0..@min(drafted, max, accepted + 1)) |i| {
            const hit: f64 = @floatFromInt(@intFromBool(i < accepted));
            n[i] += 1;
            p[i] += @max(min_gain, 1 / n[i]) * (hit - p[i]);
        }
    }

    /// A round of `rows` took ns, its drafts draft_ns; distinct: CPU experts read, if known.
    pub fn timed(d: *Depth, rows: usize, ns: u64, draft_ns: u64, drafted: usize, distinct: ?usize) void {
        if (rows == 0 or rows >= d.ms.len) return;
        if (drafted > 0) ema(&d.draft_ms, @as(f64, @floatFromInt(draft_ns)) / 1e6 / @as(f64, @floatFromInt(if (d.fixed_draft) 1 else drafted)));
        d.seen[rows] +|= 1;
        if (d.seen[rows] <= 1) return;
        const ms = @as(f64, @floatFromInt(ns)) / 1e6;
        if (rows > 1) d.line.add(@floatFromInt(rows), ms);
        if (distinct) |n| {
            const x: f64 = @floatFromInt(n);
            if (d.seen[rows] > 2 and d.dist[rows] >= 0) {
                const dx = x - d.dist[rows];
                d.fit_rd = 0.98 * d.fit_rd + (ms - d.ms[rows]) * dx;
                d.fit_dd = 0.98 * d.fit_dd + dx * dx;
            }
            d.dist[rows] = if (d.dist[rows] < 0) x else d.dist[rows] + 0.2 * (x - d.dist[rows]);
        }
        ema(&d.ms[rows], ms);
    }

    /// spec_pick guessed `guess` distinct experts for a round that read `got`.
    pub fn calibrate(d: *Depth, guess: f64, got: usize) void {
        d.guessed = 0.9 * d.guessed + guess;
        d.got = 0.9 * d.got + @as(f64, @floatFromInt(got));
    }

    pub fn ratio(d: *const Depth) f64 {
        if (d.guessed < 1) return 1;
        return std.math.clamp(d.got / d.guessed, 0.25, 4);
    }

    /// ms of one CPU expert: the fit, pulled toward the shape's (2000 expert^2 of weight).
    pub fn expertMs(d: *const Depth) f64 {
        const w0 = 2000;
        const e0 = shape.expert_ms;
        return std.math.clamp((d.fit_rd + w0 * e0) / (d.fit_dd + w0), e0 / 4, e0 * 4);
    }

    fn distAt(d: *const Depth, n: usize) f64 {
        var near: usize = 0;
        for (1..d.dist.len) |i| if (d.dist[i] >= 0 and (near == 0 or absDiff(i, n) < absDiff(near, n))) {
            near = i;
        };
        const f: f64 = @floatFromInt(n);
        if (near == 0) return shape.layers * (1 - shape.vram) * shape.distinct(f);
        return d.dist[near] * shape.distinct(f) / shape.distinct(@floatFromInt(near));
    }

    /// ms of a round of n rows less its routed experts (at least a quarter of it).
    pub fn baseMs(d: *const Depth, n: usize) f64 {
        const all = d.roundMs(n);
        return @max(all / 4, all - d.expertMs() * d.distAt(n));
    }

    /// (a stall, as a reply's first draft or a page fault, moves it no more than a slow round)
    fn ema(x: *f64, v: f64) void {
        x.* = if (x.* == 0) v else x.* + 0.2 * (@min(v, 1.5 * x.*) - x.*);
    }

    /// Recent rounds of two rows and more as a line in their rows: decayed sums.
    const Line = struct {
        w: f64 = 0,
        x: f64 = 0,
        y: f64 = 0,
        xx: f64 = 0,
        xy: f64 = 0,

        fn add(l: *Line, rows: f64, ms: f64) void {
            const v = if (l.w > 4) @min(ms, 1.5 * l.at(rows)) else ms;
            inline for (.{ "w", "x", "y", "xx", "xy" }, .{ 1, rows, v, rows * rows, rows * v }) |f, a| @field(l, f) = 0.97 * @field(l, f) + a;
        }

        /// A few rounds' worth of a usual row's cost steadies the slope where sizes hardly vary.
        fn at(l: *const Line, rows: f64) f64 {
            const mx = l.x / l.w;
            const my = l.y / l.w;
            const slope = (l.xy - l.w * mx * my + 8 * row_ms) / (l.xx - l.w * mx * mx + 8);
            return my + std.math.clamp(slope, 1, 8) * (rows - mx);
        }

        const row_ms = 2.8;
    };

    /// ms of a round of n rows from all recent rounds: unlike a size's own mean, one that
    /// was slow for a while is not avoided for good. Few rounds yet: roundMs.
    pub fn lineMs(d: *const Depth, n: usize) f64 {
        if (n < 2 or d.line.w < 4) return d.roundMs(n);
        return d.line.at(@floatFromInt(n));
    }

    pub fn roundMs(d: *const Depth, n: usize) f64 {
        if (d.ms[n] > 0) return d.ms[n];
        var near: usize = 0; // the closest timed size
        for (1..d.ms.len) |i| if (d.ms[i] > 0 and (near == 0 or absDiff(i, n) < absDiff(near, n))) {
            near = i;
        };
        if (near == 0) return d.priorMs(n);
        return d.ms[near] * d.priorMs(n) / d.priorMs(near);
    }

    fn absDiff(a: usize, b: usize) usize {
        return if (a > b) a - b else b - a;
    }

    /// The best tokens a ms of plain steps and of up to `most` of the drafter's drafts.
    pub fn bestRate(d: *const Depth, most: usize) f64 {
        var best: f64 = 1 / d.roundMs(1);
        for (1..@min(most, max) + 1) |i| {
            const draft = if (d.fixed_draft) d.draft_ms else @as(f64, @floatFromInt(i)) * d.draft_ms;
            best = @max(best, cost.chainTokens(&d.p, i) / (d.roundMs(i + 1) + draft));
        }
        return best;
    }

    pub fn pick(d: *Depth, most: usize) usize {
        const top = @min(most, max);
        d.rounds += 1;
        d.probe = false;
        if ((d.ms[1] == 0 and !d.from_table) or d.rounds % 64 == 0) return 0; // a plain step's time first, then fresh
        var k: usize = 0;
        var best: f64 = 1 / d.roundMs(1);
        var at_cur: f64 = 0;
        for (1..top + 1) |i| {
            const draft = if (d.fixed_draft) d.draft_ms else @as(f64, @floatFromInt(i)) * d.draft_ms;
            const v = cost.chainTokens(&d.p, i) / (d.roundMs(i + 1) + draft);
            if (i == d.cur) at_cur = v;
            if (v > best) {
                best = v;
                k = i;
            }
        }
        if (d.cur == 0) at_cur = 1 / d.roundMs(1);
        if (d.cur <= top and best < at_cur * switch_gain) k = d.cur; // no flapping on noise
        d.cur = k;
        if (d.rounds % d.probeEvery(k) == 0 and k < top) {
            d.probe = true;
            return k + 1;
        }
        return k;
    }

    /// Rounds between probes: 16 when drafting; when plain, from 4 (drafts nearly pay) to 64.
    fn probeEvery(d: *const Depth, k: usize) u64 {
        if (k > 0) return 16;
        return 4 + @as(u64, @intFromFloat(60 * (1 - @min(1, d.p[0] / 0.6))));
    }

    /// Acceptance by position before the first round (the last repeats).
    pub fn seed(d: *Depth, prior: []const f64) void {
        if (d.rounds > 0 or prior.len == 0) return;
        d.from_table = true;
        if (d.draft_ms == 0) d.draft_ms = 0.6; // bench mtp's, until timed
        for (&d.p, 0..) |*x, i| x.* = prior[@min(i, prior.len - 1)];
    }

    /// Round costs for a context of pos tokens from here on.
    pub fn atContext(d: *Depth, pos: usize) void {
        var b: usize = 0;
        while (b < ctx_edges.len and pos >= ctx_edges[b]) b += 1;
        if (b == d.bucket) return;
        d.tab[d.bucket] = .{ .ms = d.ms, .dist = d.dist, .seen = d.seen, .used = true };
        if (d.tab[b].used) {
            d.ms = d.tab[b].ms;
            d.dist = d.tab[b].dist;
            d.seen = d.tab[b].seen;
        }
        d.bucket = b;
    }

    /// The measured round costs by context and rows (ms, distinct CPU experts) beside the
    /// model's (spec_cost at the bench rig's shape), one line a context seen.
    pub fn table(d: *const Depth, out: *std.Io.Writer) !void {
        var t = d.tab;
        t[d.bucket] = .{ .ms = d.ms, .dist = d.dist, .seen = d.seen, .used = true };
        for (t, 0..) |c, b| {
            if (!c.used) continue;
            if (b < ctx_edges.len) try out.print("  verify cost, context < {d}K:", .{ctx_edges[b] / 1024}) else try out.print("  verify cost, context >= {d}K:", .{ctx_edges[b - 1] / 1024});
            for (1..9) |n| if (c.seen[n] > 1) {
                try out.print(" {d} rows {d:.1} ms", .{ n, c.ms[n] });
                if (c.dist[n] >= 0) try out.print(" ({d:.0} experts)", .{c.dist[n]});
                try out.print(" [modelled {d:.1}]", .{shape.roundMs(n)});
            };
            try out.print("; {d:.3} ms a CPU expert (fit)\n", .{d.expertMs()});
        }
    }

    /// The most common pick of n (tests).
    fn usual(d: *Depth, n: usize) usize {
        var c: [max + 1]usize = @splat(0);
        for (0..n) |_| c[d.pick(max)] += 1;
        return std.mem.indexOfMax(usize, &c);
    }
};

const cost = @import("spec_cost.zig");

/// Rounds of the measured cost table: drafts hold with per-position acceptance `a` (given the
/// ones before them); the controller from `mtp_prior` (or cold); tokens a ms. Fixed depth
/// `fixed` (0..4) instead when given. The costs jitter +-5% from a fixed generator.
fn simulate(accept: []const []const f64, per: usize, fixed: ?usize, seeded: bool) f64 {
    var prng = std.Random.DefaultPrng.init(11);
    const rnd = prng.random();
    var d: Depth = .{};
    if (seeded) d.seed(&mtp_prior);
    var toks: f64 = 0;
    var ms: f64 = 0;
    for (accept) |a| for (0..per) |_| {
        const k = fixed orelse d.pick(4);
        var acc: usize = 0;
        while (acc < k and rnd.float(f64) < a[@min(acc, a.len - 1)]) acc += 1;
        const v = Depth.tableMs(k + 1) * (0.95 + 0.1 * rnd.float(f64));
        const t = v + 0.6 * @as(f64, @floatFromInt(k));
        d.timed(k + 1, @intFromFloat(v * 1e6), @intFromFloat(0.6e6 * @as(f64, @floatFromInt(k))), k, null);
        d.observe(acc, k);
        toks += @floatFromInt(acc + 1);
        ms += t;
    };
    return toks / ms;
}

fn bestFixed(accept: []const []const f64, per: usize) f64 {
    var best: f64 = 0;
    for (0..5) |k| best = @max(best, simulate(accept, per, k, true));
    return best;
}

test "Depth: simulated rounds on the measured costs, within 3% of the best fixed depth, never below plain" {
    const code = [_]f64{ 0.785, 0.80, 0.805, 0.82 };
    const chat = [_]f64{ 0.69, 0.65, 0.63, 0.58 };
    const junk = [_]f64{ 0.05, 0.05 };
    const plain = 1 / Depth.table_ms[0];
    for ([_][]const []const f64{ &.{&code}, &.{&chat} }) |seq| {
        const ad = simulate(seq, 6000, null, true);
        try std.testing.expect(ad >= 0.97 * bestFixed(seq, 6000));
    }
    // code, then a chat reply, then code again: the controller follows (800 rounds each)
    const swing: []const []const f64 = &.{ &code, &chat, &code };
    try std.testing.expect(simulate(swing, 800, null, true) >= 0.97 * bestFixed(swing, 800));
    // drafts that never hold: close to plain steps
    try std.testing.expect(simulate(&.{&junk}, 6000, null, true) >= 0.97 * plain);
    // cold start on a short reply is no worse than plain either
    try std.testing.expect(simulate(&.{&chat}, 150, null, true) >= plain);
}

test "Depth: a prior seeds acceptance before the first round only" {
    var d: Depth = .{};
    d.seed(&mtp_prior);
    try std.testing.expectEqual(@as(f64, 0.69), d.p[0]);
    try std.testing.expectEqual(@as(f64, 0.58), d.p[7]);
    _ = d.pick(4);
    d.observe(0, 1);
    const p0 = d.p[0];
    d.seed(&.{0.9});
    try std.testing.expectEqual(p0, d.p[0]);
}

test "Depth: round costs by context, each bucket kept, a new one starting from the last" {
    var d: Depth = .{};
    for (0..3) |_| for (1..4) |n| d.timed(n, 10 * n * std.time.ns_per_ms, 0, 0, null);
    const short = d.ms;
    d.atContext(20000);
    try std.testing.expectEqual(short, d.ms); // the start
    for (0..20) |_| for (1..4) |n| d.timed(n, 30 * n * std.time.ns_per_ms, 0, 0, null);
    try std.testing.expect(d.ms[2] > 50);
    const long = d.ms;
    d.atContext(100);
    try std.testing.expectEqual(short, d.ms);
    d.atContext(17000);
    try std.testing.expectEqual(long, d.ms);
    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try d.table(&w);
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "context < 4K: 1 rows 10.0 ms") != null);
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "context < 64K:") != null);
}

test "Depth: deep while drafts hold, plain once they miss, back after" {
    var d: Depth = .{};
    for (0..2) |_| for (1..10) |n| d.timed(n, (10 + n) * std.time.ns_per_ms, 0, 0, null); // cheap rows
    for (0..60) |_| {
        const k = d.pick(8);
        d.observe(k, k); // every draft holds
    }
    try std.testing.expect(d.usual(16) >= 6);
    for (0..60) |_| {
        const k = d.pick(8);
        d.observe(0, k);
    }
    try std.testing.expectEqual(0, d.usual(16));
    for (0..200) |_| {
        const k = d.pick(8);
        d.observe(k, k);
    }
    try std.testing.expect(d.usual(16) >= 4);
    // dear rows: shallower
    var e: Depth = .{};
    for (0..2) |_| for (1..10) |n| e.timed(n, 10 * n * std.time.ns_per_ms, 0, 0, null);
    @memset(&e.p, 0.7);
    try std.testing.expect(e.usual(16) <= 1);
}

test "Depth: measured argmax-step costs gate drafting - misses back off, repeat prompts draft" {
    // measured shape of the real-model run (n-lookup-2.out): a plain argmax step
    // 15 ms, a round of 2 rows 35 ms. Expected accepted x plain ms must cover the
    // round's extra ms for a draft to be worth it.
    var d: Depth = .{};
    for (0..2) |_| {
        d.timed(1, 15 * std.time.ns_per_ms, 0, 0, null);
        d.timed(2, 35 * std.time.ns_per_ms, 0, 0, null);
    }
    @memset(&d.p, 0.0); // drafts that never hold
    for (0..64) |_| try std.testing.expectEqual(@as(usize, 0), d.usual(1));
    // expected accepted 0.4 of the 1 extra row the 35 ms round buys over 15 ms:
    // 0.4 * 15 = 6 < 35 ms: the regular pick stays plain (probes aside, <= 1 in 32)
    @memset(&d.p, 0.4);
    var probes: usize = 0;
    for (0..64) |_| probes += @intFromBool(d.pick(8) > 0);
    try std.testing.expect(probes * 16 <= 64); // at most 1 in 16 rounds is a probe
    try std.testing.expectEqual(@as(usize, 0), d.usual(16));
    // a repeat prompt: drafts hold (0.9): expected 0.9 * 15 > 35 - 15 pays
    @memset(&d.p, 0.9);
    var drafted: usize = 0;
    for (0..64) |_| if (d.pick(8) > 0) {
        drafted += 1;
    };
    try std.testing.expect(drafted > 0);
    // cheap rounds (the tiny model): drafts pay at modest acceptance
    var e: Depth = .{};
    for (0..2) |_| for (1..10) |n| e.timed(n, (10 + n) * std.time.ns_per_ms, 0, 0, null);
    @memset(&e.p, 0.9);
    try std.testing.expect(e.usual(64) >= 1);
}

pub const RoundTiming = struct {
    rounds: u64 = 0,
    total_ns: u64 = 0,
    propose_ns: u64 = 0,
    sample_ns: u64 = 0,
};

pub const Stats = struct {
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    /// Emitted tokens from verifier rounds, excluding the initial sample and stops.
    tokens: u64 = 0,
    /// Classify by the number of valid draft tokens passed to verification.
    draft: RoundTiming = .{},
    no_draft: RoundTiming = .{},
    save_ns: u64 = 0,
    verify_ns: u64 = 0,
    restore_ns: u64 = 0,
    replay_ns: u64 = 0,
    plain_ns: u64 = 0,
    device_verify_ns: u64 = 0,
    device_cutback_ns: u64 = 0,
    save_bytes: u64 = 0,
    restore_bytes: u64 = 0,
    /// Spent in the drafter (proposing and taking each round's streams): time, GPU trips.
    head_ns: u64 = 0,
    /// Rounds that verified two branches, and those the second drafter's branch won.
    tree_rounds: u64 = 0,
    alt_wins: u64 = 0,
    head_trips: u64 = 0,
    /// Rounds where spec_sel (fixed-depth/mix opt-in) verified fewer drafts than proposed.
    sel_trimmed: u64 = 0,

    pub fn tokensPerRound(self: Stats) f64 {
        if (self.rounds == 0) return 0;
        return @as(f64, @floatFromInt(self.tokens)) / @as(f64, @floatFromInt(self.rounds));
    }
};

pub const default_lookup_depth: usize = 8;

pub const Lookup = @import("spec_ngram.zig").Lookup;

/// Greedy MTP drafts, chained: the head reads the main model's streams for the last
/// consumed position and the pending sample, then its own streams for each further draft.
/// The MTP cache holds a teacher-forced entry per consumed position, the prompt's included
/// (fed a chunk at a time during prefill); chained entries are dropped after each proposal.
/// Sampling verifies the drafts as point masses (sampler.verify), as for any drafter.
pub const MtpDrafter = struct {
    mtp: *Mtp,
    alloc: std.mem.Allocator,
    hidden: []f32, // the main model's final streams at the last consumed position
    /// The main state's tokens the drafter has seen; the cache covers base..len-1 (entry j
    /// pairs position base+j's streams with token base+j+1), `hidden` is position len-1's.
    seen: std.ArrayList(u32) = .empty,
    base: usize = 0, // where the cache starts: past a prefix whose streams it never saw
    ready: bool = false, // false until prompt, and after a failed feed
    fed: bool = false, // the cache already holds the entry for `hidden`
    mark_len: usize = 0, // seen.len at the last mark (0: none), and `hidden` then
    mark_hidden: []f32,
    drafted: bool = false, // since the last accept (the head's experts follow it: Mtp.roundDone)
    /// ZINC_SPEC_MIN_P (0: off): the chain ends before the draft where the product of the
    /// head's top-1 probabilities falls under this (EVICT's confidence, as a threshold).
    min_p: f32 = 0,
    conf: [32]f32 = undefined, // the last proposal's top probabilities (ZINC_SPEC_CONF=0: none)
    n_conf: usize = 0,
    conf_on: bool = true,
    /// The first draft's runner-up as a second branch (sibling(); ZINC_SPEC_SIBLING=n): sib_len
    /// tokens, the head drafting on from it; sib_at: the history length they are for.
    sib_len: usize = 0,
    sib: [8]u32 = undefined,
    sib_n: usize = 0,
    sib_at: usize = 0,
    sib_hidden: []f32 = &.{}, // the head's streams after the first draft's entry
    /// Entries (streams, token) of copied rounds (acceptLate), fed together before the head
    /// next drafts: a run of them costs it one batch, not a step a token.
    late_h: std.ArrayList(f32) = .empty,
    late_t: std.ArrayList(u32) = .empty,
    const late_max = 128;

    pub fn init(alloc: std.mem.Allocator, mtp: *Mtp) !MtpDrafter {
        const w = mtp.state.streams.len;
        const hidden = try alloc.alloc(f32, 3 * w);
        const min_p: f32 = if (std.c.getenv("ZINC_SPEC_MIN_P")) |v| std.fmt.parseFloat(f32, std.mem.span(v)) catch 0 else 0;
        const off = if (std.c.getenv("ZINC_SPEC_CONF")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
        return .{ .mtp = mtp, .alloc = alloc, .hidden = hidden[0..w], .mark_hidden = hidden[w..][0..w], .sib_hidden = hidden[2 * w ..], .min_p = min_p, .conf_on = !off };
    }

    pub fn deinit(self: *MtpDrafter, alloc: std.mem.Allocator) void {
        alloc.free(self.hidden.ptr[0 .. 3 * self.hidden.len]);
        self.seen.deinit(self.alloc);
        self.late_h.deinit(self.alloc);
        self.late_t.deinit(self.alloc);
    }

    /// Feed what acceptLate put off.
    fn settle(self: *MtpDrafter) !void {
        if (self.late_t.items.len == 0) return;
        defer self.dropLate();
        try self.mtp.feedBatch(self.late_h.items, self.late_t.items);
    }

    fn dropLate(self: *MtpDrafter) void {
        self.late_h.clearRetainingCapacity();
        self.late_t.clearRetainingCapacity();
    }

    pub fn drafter(self: *MtpDrafter) Drafter {
        return .{ .ctx = self, .propose = propose, .prompt = prompt, .accept = accept, .mark = mark, .confidence = confidence, .acceptLate = acceptLate, .catchUp = catchUp };
    }

    fn catchUp(ctx: *anyopaque) void {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        self.settle() catch self.stop();
    }

    fn confidence(ctx: *anyopaque, out: []f32) usize {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        const n = @min(out.len, self.n_conf);
        @memcpy(out[0..n], self.conf[0..n]);
        return n;
    }

    /// Mtp.draftNext, the draft's top probability kept as conf[i]. hidden null: the
    /// chained path, the previous draft's streams in VRAM.
    fn next(self: *MtpDrafter, hidden: ?[]const f32, token: u32, pos: usize, i: usize) !u32 {
        const m = self.mtp;
        const want_conf = self.conf_on and i < self.conf.len;
        // (a sibling branch reads the first draft's whole row)
        if (want_conf and self.sib_len == 0 and m.topOn() and (hidden != null or m.chainOn())) {
            const r = try m.draftTop(hidden, token, pos);
            self.conf[i] = r.conf;
            self.n_conf = i + 1;
            return r.id;
        }
        if (hidden == null and m.chainOn()) {
            const r = try m.draftChain(token, pos, want_conf);
            if (want_conf) {
                self.conf[i] = topProb(r.logits.?, r.index);
                self.n_conf = i + 1;
            }
            return r.id;
        }
        const h = hidden.?;
        if (!want_conf) return m.draftNext(h, token, pos);
        const lg = try m.draftLogits(h, token, pos);
        const j = sampler.argmax(lg);
        self.conf[i] = topProb(lg, j);
        self.n_conf = i + 1;
        return if (m.vocab) |v| v[j] else @intCast(j);
    }

    /// Bring the cache to `prefix`: keep it, cut it back to the last mark, or start empty
    /// at prefix.len (positions whose streams are gone: a disk-cache hit, a rebuilt state).
    fn prompt(ctx: *anyopaque, prefix: []const u32, kept: bool) void {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        const m = self.mtp;
        const n = prefix.len;
        if (self.ready and self.fed) m.truncate(m.state.pos - 1) catch unreachable;
        self.fed = false;
        const same = kept and self.ready and n <= self.seen.items.len and std.mem.eql(u32, prefix, self.seen.items[0..n]);
        if (same and n == self.seen.items.len) return;
        if (same) self.settle() catch return self.stop() else self.dropLate();
        if (same and n == self.mark_len and n > self.base) {
            m.truncate(n - 1 - self.base) catch unreachable;
            self.seen.shrinkRetainingCapacity(n);
            @memcpy(self.hidden, self.mark_hidden);
            return;
        }
        m.reset();
        self.seen.clearRetainingCapacity();
        self.base = n;
        self.mark_len = 0;
        self.ready = true;
        self.seen.appendSlice(self.alloc, prefix) catch self.stop();
    }

    fn mark(ctx: *anyopaque) void {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        self.mark_len = 0;
        if (!self.ready or self.seen.items.len <= self.base) return;
        self.mark_len = self.seen.items.len;
        @memcpy(self.mark_hidden, self.hidden);
    }

    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        const m = self.mtp;
        // history ends with the pending sample; anything else means the cache fell behind
        if (!self.ready or out.len == 0 or self.seen.items.len <= self.base or history.len != self.seen.items.len + 1) return 0;
        if (self.fed) {
            m.truncate(m.state.pos - 1) catch unreachable; // a proposal without accept
            self.fed = false;
        }
        self.settle() catch {
            self.stop();
            return 0;
        };
        const pos = m.state.pos;
        var path: f32 = 1;
        self.n_conf = 0;
        self.sib_n = 0;
        var n: usize = 0;
        while (n < out.len) : (n += 1) {
            const chained = n > 0 and m.chainOn();
            const h: ?[]const f32 = if (n == 0) self.hidden else if (chained) null else m.hidden() catch break;
            const tok = self.next(h, if (n == 0) history[history.len - 1] else out[n - 1], pos + n, n) catch break;
            self.fed = true;
            if (n == 0 and self.sib_len > 0) if (self.runnerUp(tok)) |t| {
                self.sib[0] = t;
                self.sib_n = 1;
                self.sib_at = history.len;
                if (m.hidden()) |hh| @memcpy(self.sib_hidden, hh) else |_| self.sib_n = 0;
            };
            if (self.min_p > 0 and n < self.n_conf) {
                path *= self.conf[n];
                if (path < self.min_p) break;
            }
            out[n] = tok;
        }
        if (!self.fed) return 0;
        m.truncate(pos + 1) catch unreachable; // keep only the teacher-forced entry
        if (self.sib_n > 0 and self.sib_len > 1) { // the sibling's own chain, then cut back
            while (self.sib_n < @min(self.sib_len, self.sib.len)) : (self.sib_n += 1) {
                const h = if (self.sib_n == 1) self.sib_hidden else (m.hidden() catch break);
                self.sib[self.sib_n] = m.draftNext(h, self.sib[self.sib_n - 1], pos + self.sib_n) catch break;
            }
            m.truncate(pos + 1) catch unreachable;
        }
        self.drafted = true;
        return n;
    }

    /// The best draft but `best` of the last draft's logits (as a token id).
    fn runnerUp(self: *MtpDrafter, best: u32) ?u32 {
        const m = self.mtp;
        const lg = m.state.logits[0..m.decoder.lm_head.rows];
        var j: ?usize = null;
        for (lg, 0..) |v, i| {
            const t: u32 = if (m.vocab) |vv| vv[i] else @intCast(i);
            if (t == best or !std.math.isFinite(v)) continue;
            if (j == null or v > lg[j.?]) j = i;
        }
        const i = j orelse return null;
        return if (m.vocab) |vv| vv[i] else @intCast(i);
    }

    /// The second branch: the last proposal's runner-up chain (a two-branch round's).
    pub fn sibling(self: *MtpDrafter) Drafter {
        return .{ .ctx = self, .propose = sibPropose };
    }

    fn sibPropose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        if (self.sib_n == 0 or history.len != self.sib_at) return 0;
        const n = @min(self.sib_n, out.len);
        @memcpy(out[0..n], self.sib[0..n]);
        self.sib_n = 0;
        return n;
    }

    fn accept(ctx: *anyopaque, tokens: []const u32, streams: []const f32) void {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        const m = self.mtp;
        const w = self.hidden.len;
        if (!self.ready or tokens.len == 0) return;
        self.seen.ensureUnusedCapacity(self.alloc, tokens.len) catch return self.stop();
        self.settle() catch return self.stop();
        // the first token pairs with `hidden`, unless the cache starts here
        if (self.seen.items.len > self.base and !self.fed) m.feed(self.hidden, tokens[0], m.state.pos) catch return self.stop();
        m.feedBatch(streams[0 .. (tokens.len - 1) * w], tokens[1..]) catch return self.stop();
        @memcpy(self.hidden, streams[(tokens.len - 1) * w ..][0..w]);
        self.seen.appendSliceAssumeCapacity(tokens);
        self.fed = false;
        m.roundDone(self.drafted);
        self.drafted = false;
    }

    fn acceptLate(ctx: *anyopaque, tokens: []const u32, streams: []const f32) void {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        // (the head has its entry for these already, or no first one: as accept)
        if (self.fed or self.drafted or tokens.len == 0 or tokens.len > late_max or self.seen.items.len <= self.base) return accept(ctx, tokens, streams);
        if (!self.ready) return;
        self.seen.ensureUnusedCapacity(self.alloc, tokens.len) catch return self.stop();
        self.putOff(tokens, streams) catch return self.stop();
        self.seen.appendSliceAssumeCapacity(tokens);
        self.mtp.roundDone(false);
    }

    fn putOff(self: *MtpDrafter, tokens: []const u32, streams: []const f32) !void {
        const w = self.hidden.len;
        if (self.late_t.items.len + tokens.len > late_max) try self.settle();
        try self.late_h.ensureTotalCapacity(self.alloc, late_max * w);
        try self.late_t.ensureTotalCapacity(self.alloc, late_max);
        self.late_h.appendSliceAssumeCapacity(self.hidden);
        self.late_h.appendSliceAssumeCapacity(streams[0 .. (tokens.len - 1) * w]);
        self.late_t.appendSliceAssumeCapacity(tokens);
        @memcpy(self.hidden, streams[(tokens.len - 1) * w ..][0..w]);
    }

    fn stop(self: *MtpDrafter) void {
        self.dropLate();
        self.ready = false; // out of memory: no drafts until the next prompt rebuilds
    }
};

const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const Mtp = @import("mtp.zig").Mtp;
const sampler = @import("../tok/sampler.zig");

/// softmax(lg)[j] for j the argmax: 1 / sum of exp(l - lg[j]).
pub fn topProb(lg: []const f32, j: usize) f32 {
    const V = @Vector(16, f32);
    const top = lg[j];
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + 16 <= lg.len) : (i += 16) acc += @exp(@as(V, lg[i..][0..16].*) - @as(V, @splat(top)));
    var s = @reduce(.Add, acc);
    while (i < lg.len) : (i += 1) s += @exp(lg[i] - top);
    return if (s > 0 and std.math.isFinite(s)) 1 / s else 0;
}

test "topProb and the confidence calibration" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), topProb(&.{ 0, 0, -std.math.inf(f32) }, 0), 1e-6);
    var d: Depth = .{};
    for (0..40) |_| d.observeConf(&.{ 0.95, 0.15 }, 1); // sure drafts hold, unsure miss
    try std.testing.expect(d.confAccept(0, 0.97) > 0.85 and d.confAccept(1, 0.1) < 0.15);
    try std.testing.expectApproxEqAbs(0.5, d.confAccept(0, 0.5), 1e-9); // no data: position's
}

test "MTP drafter: after rounds that accept 0..k drafts, it drafts as a teacher-forced head" {
    const gpa = std.testing.allocator;
    const engine = @import("model.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var mckpt = engine.Checkpoint.init(gpa);
    defer mckpt.deinit();
    try mckpt.addSafetensors(try @import("mtp.zig").tinyMtpFile(arena.allocator(), model.cfg));
    var heads: [2]Mtp = undefined;
    var drafters: [2]MtpDrafter = undefined;
    for (&heads, &drafters) |*h, *d| {
        h.* = try Mtp.init(gpa, &model, &mckpt);
        d.* = try MtpDrafter.init(gpa, h);
    }
    defer for (&heads, &drafters) |*h, *d| {
        d.deinit(gpa);
        h.deinit();
    };
    const da = drafters[0].drafter(); // fed verify-batch rows, rounds restored on rejection
    const db = drafters[1].drafter(); // a fresh head fed one step at a time
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    var ref = try engine.State.init(gpa, &model);
    defer ref.deinit();
    var snap = try @import("snapshot.zig").Snapshot.init(gpa, &st);
    defer snap.deinit();
    const V = model.cfg.vocab_size;
    const W = st.streams.len;
    const logits = try arena.allocator().alloc(f32, 5 * V);
    const rows = try arena.allocator().alloc(f32, 5 * W);

    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.appendSlice(gpa, &prompt);
    // the prompt: chunks of 2 into one head, single steps into the other
    da.prompt.?(da.ctx, &.{}, false);
    db.prompt.?(db.ctx, &.{}, false);
    st.prefill_chunk = 2;
    _ = try model.prefillFed(&st, &prompt, false, null, .{ .ctx = da.ctx, .f = da.accept.? });
    for (prompt) |t| {
        _ = try model.step(&ref, t, false);
        db.accept.?(db.ctx, &.{t}, ref.streams);
    }
    try std.testing.expectEqual(prompt.len - 1, heads[0].state.pos);
    var last: u32 = 100;
    var accepted_counts: [5]usize = @splat(0);
    for (0..16) |r| {
        const k = 1 + r % 4;
        const a = (r * 3) % (k + 1);
        accepted_counts[a] += 1;
        var tokens: [5]u32 = undefined;
        var other: [4]u32 = undefined;
        try history.append(gpa, last);
        try std.testing.expectEqual(k, da.propose(da.ctx, history.items, tokens[1..][0..k]));
        try std.testing.expectEqual(k, db.propose(db.ctx, history.items, other[0..k]));
        _ = history.pop();
        try std.testing.expectEqualSlices(u32, other[0..k], tokens[1..][0..k]);
        for (heads[0].state.logits, heads[1].state.logits) |x, y| try std.testing.expectApproxEqAbs(y, x, 1e-3);
        try std.testing.expectEqual(heads[1].state.pos, heads[0].state.pos);

        // verify all k drafts in one batch, as Session does, but accept only a of them
        tokens[0] = last;
        try snap.save(&st);
        try model.decodeBatchStreams(&st, tokens[0 .. k + 1], logits[0 .. (k + 1) * V], rows[0 .. (k + 1) * W]);
        const consumed = a + 1;
        if (consumed < k + 1) {
            try snap.restore(&st);
            try model.decodeBatch(&st, tokens[0..consumed], null);
        }
        da.accept.?(da.ctx, tokens[0..consumed], rows[0 .. consumed * W]);
        for (tokens[0..consumed]) |t| {
            _ = try model.step(&ref, t, false);
            db.accept.?(db.ctx, &.{t}, ref.streams);
        }
        try history.appendSlice(gpa, tokens[0..consumed]);
        last = @intCast((tokens[a] + 1 + r) % V); // a replacement unlike the draft
    }
    for (accepted_counts) |n| try std.testing.expect(n > 0);
    try std.testing.expectEqual(history.items.len - 1, heads[0].state.pos);

    // rounds whose drafts were copied: neither head drafts, one is fed at once, one later
    for (0..6) |r| {
        var tokens: [5]u32 = undefined;
        const n = 1 + (r * 2) % 5;
        for (tokens[0..n], 0..) |*t, i| t.* = @intCast((last + 7 * i) % V);
        try model.decodeBatchStreams(&st, tokens[0..n], logits[0 .. n * V], rows[0 .. n * W]);
        da.acceptLate.?(da.ctx, tokens[0..n], rows[0 .. n * W]);
        for (tokens[0..n]) |t| {
            _ = try model.step(&ref, t, false);
            db.accept.?(db.ctx, &.{t}, ref.streams);
        }
        try history.appendSlice(gpa, tokens[0..n]);
        last = @intCast((last + 31) % V);
    }
    try std.testing.expect(heads[0].state.pos < heads[1].state.pos);

    // min_p: nothing passes 2, everything passes the smallest float; the cache is the same
    var cut: [4]u32 = undefined;
    var full: [4]u32 = undefined;
    try history.append(gpa, last);
    drafters[0].min_p = 2;
    try std.testing.expectEqual(0, da.propose(da.ctx, history.items, &cut));
    drafters[0].min_p = std.math.floatMin(f32);
    const got = da.propose(da.ctx, history.items, &cut);
    try std.testing.expectEqual(db.propose(db.ctx, history.items, &full), 4);
    try std.testing.expectEqualSlices(u32, full[0..got], cut[0..got]);
    try std.testing.expect(got > 0);
    try std.testing.expectEqual(heads[1].state.pos, heads[0].state.pos);
}
