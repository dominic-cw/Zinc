//! Drafter mixing: prompt lookup, MTP and DFlash2 as sources of a round's drafts. Each
//! source keeps its acceptance by position and its cost (a fixed part per proposal, as a
//! block drafter's one pass, and a part per draft, as MTP's chain); Depth gives a round's
//! time by rows. Each round the plan with the most expected tokens a ms wins: a plain
//! step, one source's chain, or two sources' chains as a two-branch tree verified in one
//! round. The session sees two drafters: `primary` (plan and first branch, and every
//! source's prompt/accept/mark) and `second` (the tree's other branch). A block drafter
//! (DFlash2) reads the target's taps itself; an MTP head takes the final streams.
const std = @import("std");
const spec = @import("spec.zig");
const cost = @import("spec_cost.zig");
const Gpu = @import("gpu.zig").Gpu;

pub const Kind = enum { lookup, mtp, dflash };
pub const max_k = spec.Depth.max;

pub const Source = struct {
    kind: Kind,
    d: spec.Drafter,
    p: [max_k]f64 = @splat(0.5), // draft i's acceptance given the ones before it held
    fixed_ms: f64 = 0, // a proposal's cost, any length (a block pass, a lookup)
    per_ms: f64 = 0, // each draft's (a chained head)
    last: u64 = 0, // the round it was last verified
    picked: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,

    pub fn costMs(s: *const Source, k: usize) f64 {
        return if (k == 0) 0 else s.fixed_ms + @as(f64, @floatFromInt(k)) * s.per_ms;
    }

    pub fn observe(s: *Source, accepted: usize, drafted: usize) void {
        for (0..@min(drafted, max_k, accepted + 1)) |i| {
            const hit: f64 = @floatFromInt(@intFromBool(i < accepted));
            s.p[i] += 0.15 * (hit - s.p[i]);
        }
        s.drafted += drafted;
        s.accepted += accepted;
        if (s.d.observe) |o| o(s.d.ctx, accepted, drafted);
    }

    fn timed(s: *Source, ns: u64, k: usize) void {
        if (k == 0) return;
        const ms = @as(f64, @floatFromInt(ns)) / 1e6;
        const x = if (s.kind == .mtp) &s.per_ms else &s.fixed_ms;
        const v = if (s.kind == .mtp) ms / @as(f64, @floatFromInt(k)) else ms;
        x.* = if (x.* == 0) v else x.* + 0.2 * (v - x.*);
    }
};

pub const Pick = struct { src: usize, k: usize };
pub const Plan = struct { a: ?Pick = null, b: ?Pick = null, value: f64 = 0 };

/// spec_sel trims a mix round's plan after plan() (session.zig): syncPlan keeps plan_now
/// honest for propose/observe when ZINC_SPEC_EVICT is on (default).
pub const Mix = struct {
    srcs: [3]Source = undefined,
    n: usize = 0,
    rounds: u64 = 0,
    plan_now: Plan = .{},
    /// The lookup source's drafts for this round (it proposes first: it is nearly free).
    look: [max_k]u32 = undefined,
    look_n: usize = 0,
    /// Set: always this plan, its depths cut to what each source has (tests, A/B).
    fixed: ?Plan = null,
    /// Rounds left without trees (a tree went unverified: no mirror or no room for it).
    no_trees: u32 = 0,
    /// Rounds spec_sel cut this plan (trimmed there; here only the plan sync is kept).
    trimmed: u64 = 0,

    pub fn add(m: *Mix, kind: Kind, d: spec.Drafter) void {
        std.debug.assert(m.n < m.srcs.len);
        m.srcs[m.n] = .{ .kind = kind, .d = d };
        m.n += 1;
    }

    fn find(m: *Mix, kind: Kind) ?usize {
        for (m.srcs[0..m.n], 0..) |s, i| if (s.kind == kind) return i;
        return null;
    }

    /// ms of a round of n rows: Depth's (measured, else its shape), past its sizes linear.
    pub fn roundMs(depth: *const spec.Depth, n: usize) f64 {
        const top = depth.ms.len - 1;
        if (n <= top) return depth.roundMs(n);
        const a = depth.roundMs(top - 1);
        const b = depth.roundMs(top);
        return b + (b - a) * @as(f64, @floatFromInt(n - top));
    }

    fn chainValue(m: *const Mix, depth: *const spec.Depth, s: usize, k: usize) f64 {
        const src = &m.srcs[s];
        return cost.chainTokens(&src.p, k) / (roundMs(depth, k + 1) + src.costMs(k));
    }

    fn treeValue(m: *const Mix, depth: *const spec.Depth, a: Pick, b: Pick) f64 {
        const sa = &m.srcs[a.src];
        const sb = &m.srcs[b.src];
        return cost.treeTokens(&sa.p, a.k, &sb.p, b.k) / (roundMs(depth, a.k + b.k + 2) + sa.costMs(a.k) + sb.costMs(b.k));
    }

    /// Choose this round's drafts (at most `most` a branch); tree: a second branch may be
    /// verified beside. Plain steps first until one is timed, and every 64th round; every
    /// 8th round the pick goes one deeper, and every 16th the stalest source is tried.
    pub fn plan(m: *Mix, depth: *const spec.Depth, most_in: usize, tree: bool, history: []const u32) Plan {
        m.rounds += 1;
        const most = @min(most_in, max_k);
        m.look_n = 0;
        m.plan_now = .{};
        if (m.n == 0 or most == 0) return m.plan_now;
        if (m.fixed == null and (depth.ms[1] == 0 or m.rounds % 64 == 0)) return m.plan_now;
        var avail: [3]usize = @splat(most); // drafts each source can give
        if (m.find(.lookup)) |li| {
            const s = &m.srcs[li];
            const t0 = Gpu.now();
            m.look_n = s.d.propose(s.d.ctx, history, m.look[0..most]);
            s.timed(Gpu.now() - t0, @max(m.look_n, 1));
            avail[li] = m.look_n;
        }
        if (m.fixed) |f| {
            m.plan_now = f;
            inline for (.{ "a", "b" }) |br| if (@field(m.plan_now, br)) |*pk| {
                pk.k = @min(pk.k, avail[pk.src]);
            };
            const pl = &m.plan_now; // a branch with nothing: the other alone
            if (pl.b != null and pl.b.?.k == 0) pl.b = null;
            const b = pl.b;
            if (pl.a != null and pl.a.?.k == 0) pl.* = .{ .a = b };
            return pl.*;
        }
        m.no_trees -|= 1;
        var best: Plan = .{ .value = 1 / roundMs(depth, 1) };
        for (0..m.n) |s| for (1..avail[s] + 1) |k| {
            const v = m.chainValue(depth, s, k);
            if (v > best.value) best = .{ .a = .{ .src = s, .k = k }, .value = v };
        };
        if (tree and m.no_trees == 0) for (0..m.n) |s1| for (0..m.n) |s2| {
            if (s1 == s2) continue;
            for (1..avail[s1] + 1) |k1| for (1..avail[s2] + 1) |k2| {
                const v = m.treeValue(depth, .{ .src = s1, .k = k1 }, .{ .src = s2, .k = k2 });
                if (v > best.value) best = .{ .a = .{ .src = s1, .k = k1 }, .b = .{ .src = s2, .k = k2 }, .value = v };
            };
        };
        if (m.rounds % 16 == 8) { // the stalest source (that can draft), alone
            var st: ?usize = null;
            for (0..m.n) |s| if (avail[s] > 0 and (st == null or m.srcs[s].last < m.srcs[st.?].last)) {
                st = s;
            };
            if (st) |s| if (best.a == null or best.a.?.src != s) {
                best = .{ .a = .{ .src = s, .k = @min(avail[s], 2) } };
            };
        } else if (m.rounds % 8 == 0) if (best.a) |*a| {
            a.k = @min(a.k + 1, avail[a.src]);
        };
        m.plan_now = best;
        return best;
    }

    /// The session verified a planned tree as one chain: no trees for 256 rounds.
    pub fn treeFailed(m: *Mix) void {
        m.no_trees = 256;
    }

    /// A round planned without the mix (a grammar's forced run, a paused gate): no source
    /// proposes or is scored.
    pub fn skip(m: *Mix) void {
        m.plan_now = .{};
        m.look_n = 0;
    }

    fn proposeFrom(m: *Mix, pk: ?Pick, history: []const u32, out: []u32) usize {
        const p = pk orelse return 0;
        const s = &m.srcs[p.src];
        const k = @min(p.k, out.len);
        if (k == 0) return 0;
        s.picked += 1;
        if (s.kind == .lookup) {
            const n = @min(k, m.look_n);
            @memcpy(out[0..n], m.look[0..n]);
            return n;
        }
        const t0 = Gpu.now();
        const n = s.d.propose(s.d.ctx, history, out[0..k]);
        s.timed(Gpu.now() - t0, k);
        return n;
    }

    /// spec_sel (session.zig) cut plan_now's depths or swapped its branches for this
    /// round: the sources score what was verified, not what was planned.
    pub fn syncPlan(m: *Mix, ka: usize, kb: usize, swapped: bool) void {
        const pl = &m.plan_now;
        if (swapped) { // the second branch ran as the chain
            if (pl.b) |*b| b.k = ka;
            pl.* = .{ .a = pl.b };
        } else {
            if (pl.a) |*a| a.k = @min(a.k, ka);
            if (pl.b) |*b| b.k = @min(b.k, kb);
        }
        if (pl.b != null and pl.b.?.k == 0) pl.b = null;
        if (pl.a != null and pl.a.?.k == 0) pl.* = .{ .a = pl.b };
    }

    fn observeAt(m: *Mix, pk: ?Pick, accepted: usize, drafted: usize) void {
        const p = pk orelse return;
        const s = &m.srcs[p.src];
        s.last = m.rounds;
        s.observe(accepted, drafted);
    }

    // ---- the session's two drafters ----

    pub fn primary(m: *Mix) spec.Drafter {
        // taps: no source reads the final streams (the session keeps none for accept)
        var taps = true;
        for (m.srcs[0..m.n]) |s| if (s.kind == .mtp) {
            taps = false;
        };
        return .{ .ctx = m, .propose = pPropose, .prompt = pPrompt, .accept = pAccept, .mark = pMark, .observe = pObserve, .taps = taps };
    }

    pub fn second(m: *Mix) spec.Drafter {
        return .{ .ctx = m, .propose = sPropose, .observe = sObserve };
    }

    fn of(ctx: *anyopaque) *Mix {
        return @ptrCast(@alignCast(ctx));
    }
    fn pPropose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const m = of(ctx);
        return m.proposeFrom(m.plan_now.a, history, out);
    }
    fn sPropose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const m = of(ctx);
        return m.proposeFrom(m.plan_now.b, history, out);
    }
    fn pObserve(ctx: *anyopaque, accepted: usize, drafted: usize) void {
        const m = of(ctx);
        m.observeAt(m.plan_now.a, accepted, drafted);
    }
    fn sObserve(ctx: *anyopaque, accepted: usize, drafted: usize) void {
        const m = of(ctx);
        m.observeAt(m.plan_now.b, accepted, drafted);
    }
    fn pPrompt(ctx: *anyopaque, prefix: []const u32, kept: bool) void {
        for (of(ctx).srcs[0..of(ctx).n]) |s| if (s.d.prompt) |f| f(s.d.ctx, prefix, kept);
    }
    fn pAccept(ctx: *anyopaque, tokens: []const u32, streams: []const f32) void {
        for (of(ctx).srcs[0..of(ctx).n]) |s| if (s.d.accept) |f| f(s.d.ctx, tokens, streams);
    }
    fn pMark(ctx: *anyopaque) void {
        for (of(ctx).srcs[0..of(ctx).n]) |s| if (s.d.mark) |f| f(s.d.ctx);
    }
};

const tt = std.testing;

/// A source that proposes `tok` k times; its acceptance is decided by the test's verifier.
const Fake = struct {
    tok: u32,
    calls: usize = 0,
    fn drafter(f: *Fake) spec.Drafter {
        return .{ .ctx = f, .propose = propose };
    }
    fn propose(ctx: *anyopaque, _: []const u32, out: []u32) usize {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        f.calls += 1;
        @memset(out, f.tok);
        return out.len;
    }
};

fn timedDepth(row_ms: f64) spec.Depth {
    var d: spec.Depth = .{};
    for (0..2) |_| for (1..d.ms.len) |n| d.timed(n, @intFromFloat((10 + row_ms * @as(f64, @floatFromInt(n))) * 1e6), 0, 0, null);
    return d;
}

test "mix: the source whose drafts hold wins; costs push toward the cheap one; plain when all miss" {
    var good: Fake = .{ .tok = 1 };
    var bad: Fake = .{ .tok = 2 };
    var m: Mix = .{};
    m.add(.mtp, good.drafter());
    m.add(.dflash, bad.drafter());
    const depth = timedDepth(0.5);
    var counts: [2]usize = @splat(0);
    for (0..400) |_| {
        const pl = m.plan(&depth, 7, false, &.{});
        var out: [8]u32 = undefined;
        const a = pl.a orelse continue;
        const n = m.primary().propose(&m, &.{}, &out);
        counts[a.src] += 1;
        m.primary().observe.?(&m, if (out[0] == 1) n else 0, n);
    }
    try tt.expect(counts[0] > 5 * counts[1] and counts[1] > 0); // the bad one still probed
    try tt.expect(m.srcs[0].p[0] > 0.9 and m.srcs[1].p[0] < 0.2);
    // equal acceptance: the one with no draft cost wins
    var c: Mix = .{};
    c.add(.mtp, good.drafter());
    c.add(.dflash, good.drafter());
    for (&c.srcs) |*s| @memset(&s.p, 0.6);
    c.srcs[0].per_ms = 3;
    c.srcs[1].fixed_ms = 1;
    try tt.expectEqual(1, c.plan(&depth, 7, false, &.{}).a.?.src);
    // nothing holds: plain steps
    var z: Mix = .{};
    z.add(.dflash, bad.drafter());
    @memset(&z.srcs[0].p, 0.02);
    try tt.expectEqual(null, z.plan(&depth, 7, false, &.{}).a);
}

test "mix: two sources that each hold half the time go in one tree when rows are cheap" {
    var x: Fake = .{ .tok = 1 };
    var y: Fake = .{ .tok = 2 };
    var m: Mix = .{};
    m.add(.mtp, x.drafter());
    m.add(.dflash, y.drafter());
    for (&m.srcs) |*s| @memset(&s.p, 0.5);
    const cheap = timedDepth(0.2);
    m.rounds = 1;
    const pl = m.plan(&cheap, 4, true, &.{});
    try tt.expect(pl.a != null and pl.b != null and pl.a.?.src != pl.b.?.src);
    // dear rows: one chain at most
    const dear = timedDepth(20);
    m.rounds = 1;
    try tt.expectEqual(null, m.plan(&dear, 4, true, &.{}).b);
}

test "mix syncPlan: expert pricing cuts depths and swaps branches the sources then score" {
    var x: Fake = .{ .tok = 1 };
    var y: Fake = .{ .tok = 2 };
    var m: Mix = .{};
    m.add(.mtp, x.drafter());
    m.add(.dflash, y.drafter());
    m.plan_now = .{ .a = .{ .src = 0, .k = 4 }, .b = .{ .src = 1, .k = 3 } };
    m.syncPlan(2, 1, false); // trimmed both
    try tt.expectEqual(2, m.plan_now.a.?.k);
    try tt.expectEqual(1, m.plan_now.b.?.k);
    // observe scores only the verified depths (2 and 1), not the planned 4 and 3
    var out: [8]u32 = undefined;
    const na = m.primary().propose(&m, &.{}, &out);
    const nb = m.second().propose(&m, &.{}, &out);
    try tt.expectEqual(2, na);
    try tt.expectEqual(1, nb);
    // swapped: the second branch ran as the chain and its source scores it
    m.plan_now = .{ .a = .{ .src = 0, .k = 4 }, .b = .{ .src = 1, .k = 3 } };
    m.syncPlan(2, 0, true);
    try tt.expect(m.plan_now.b == null);
    try tt.expectEqual(1, m.plan_now.a.?.src);
    try tt.expectEqual(2, m.plan_now.a.?.k);
    // cut to zero: the other branch stands alone
    m.plan_now = .{ .a = .{ .src = 0, .k = 4 }, .b = .{ .src = 1, .k = 3 } };
    m.syncPlan(0, 2, false);
    try tt.expectEqual(1, m.plan_now.a.?.src);
    try tt.expectEqual(2, m.plan_now.a.?.k);
}
