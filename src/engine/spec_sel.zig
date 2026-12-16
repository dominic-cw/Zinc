//! spec_pick for a decode loop (Session, the server's rounds): choose before a round, learn
//! its rows' routing after. Adaptive rounds price their drafts here; fixed-depth and
//! mix rounds opt in through the same switch (Sel.onSetup, on by default).
//! ZINC_SPEC_EVICT=0: off (every draft verified, as before);
//! ZINC_SPEC_ROUTE_KEY=pair: guess by (previous, token); ZINC_SPEC_ROUTE_STATS=1: print the
//! guesses' recall at exit.
const std = @import("std");
const sr = @import("spec_route.zig");
const pick = @import("spec_pick.zig");
const Depth = @import("spec.zig").Depth;
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;

pub const max_rows = 66;

/// Tests: any prefixes, at random, in place of spec_pick's (output must not change).
pub var chaos: ?std.Random = null;

pub const Sel = struct {
    gpa: std.mem.Allocator,
    log: sr.Log,
    table: sr.Table,
    pair: bool,
    stats: bool,
    recall: sr.Recall = .{},
    rounds: u64 = 0,
    trimmed: u64 = 0, // rounds that verified fewer drafts than proposed
    // the round's rows: [root, a..., root, b...] (la = a.len + 1)
    toks: [max_rows]u32 = undefined,
    prev: u32 = 0,
    la: usize = 0,
    n: usize = 0,
    guess: f64 = -1, // spec_pick's, for the rows laid out (-1: none)

    /// The switch for rounds Depth.pick does not govern (fixed-depth and mix rounds):
    /// on by default, ZINC_SPEC_EVICT=0 turns expert pricing off there too.
    pub fn onSetup() bool {
        const v = std.c.getenv("ZINC_SPEC_EVICT") orelse return true;
        return !std.mem.eql(u8, std.mem.span(v), "0");
    }

    pub fn on() bool {
        return onSetup();
    }

    /// Null when off or the model is too wide for it.
    pub fn create(gpa: std.mem.Allocator, m: *const Model) ?*Sel {
        const c = &m.cfg;
        const L = m.layers.len;
        if (!on() or c.num_experts > 256 or L > pick.max_layers or c.top_k == 0) return null;
        const s = gpa.create(Sel) catch return null;
        s.* = .{ .gpa = gpa, .log = undefined, .table = undefined, .pair = env("ZINC_SPEC_ROUTE_KEY", "pair"), .stats = env("ZINC_SPEC_ROUTE_STATS", "1") };
        s.log = sr.Log.init(gpa, L, c.num_experts, c.top_k, max_rows) catch return fail(s);
        s.table = sr.Table.init(gpa, L, c.top_k, 14) catch {
            s.log.deinit(gpa);
            return fail(s);
        };
        return s;
    }

    fn fail(s: *Sel) ?*Sel {
        s.gpa.destroy(s);
        return null;
    }

    pub fn destroy(s: *Sel) void {
        if (s.stats and s.recall.rows > 0) std.debug.print("spec route guesses: {d} rows, {d} known, recall {d:.1}%; {d} of {d} rounds trimmed\n", .{ s.recall.rows, s.recall.known, s.recall.pct(), s.trimmed, s.rounds });
        s.log.deinit(s.gpa);
        s.table.deinit(s.gpa);
        s.gpa.destroy(s);
    }

    /// The best prefixes of a and b (root after prev) by d's model; ka >= min_a.
    pub fn choose(s: *Sel, d: *const Depth, st: *const State, prev: u32, root: u32, a: []const u32, b: []const u32, min_a: usize, min_b: usize, pa: ?[]const f64) pick.Pick {
        if (pick.rows(a.len, b.len) >= Depth.sizes) return .{ .ka = a.len, .kb = b.len, .guess = -1 };
        s.log.xc = if (st.dev) |dv| dv.xc else null;
        var base: [Depth.sizes]f64 = undefined;
        for (&base, 0..) |*x, n| x.* = if (n == 0) 0 else d.baseMs(n);
        const m: pick.Model = .{ .L = s.log.L, .k = s.log.k, .log = &s.log, .table = &s.table, .pair = s.pair, .pa = pa orelse &d.p, .pb = &d.pb, .base = &base, .expert_ms = d.expertMs(), .ratio = d.ratio(), .miss = s.miss(), .recall = s.recall.estimate() };
        return pick.choose(&m, prev, root, a, b, min_a, min_b);
    }

    /// choose on a round's drafts in place: out[0..k] the chain (the second branch moves
    /// there when it goes alone), alt the second branch; own: the first drafter's drafts.
    /// conf: the first drafter's confidences for own (Drafter.confidence), if any.
    pub fn apply(s: *Sel, d: *const Depth, st: *const State, prev: u32, root: u32, out: []u32, k: usize, alt: []const u32, own: []const u32, conf: []const f32) Applied {
        var r: Applied = .{ .k = k, .kb = alt.len, .own = own.len, .guess = -1 };
        if (k + alt.len == 0) return r;
        // each position's acceptance from its draft's confidence where known
        var pa: [max_rows]f64 = undefined;
        const np = @min(k, max_rows);
        for (pa[0..np], 0..) |*x, i| x.* = if (i < conf.len and i < own.len) d.confAccept(i, conf[i]) else d.p[@min(i, Depth.max - 1)];
        var p = s.choose(d, st, prev, root, out[0..k], alt, if (d.probe) k else 0, if (d.probe) alt.len else 0, if (np > 0 and conf.len > 0) pa[0..np] else null);
        if (chaos) |c| p = .{ .ka = c.uintAtMost(usize, k), .kb = c.uintAtMost(usize, alt.len), .guess = -1 };
        s.rounds += 1;
        s.trimmed += @intFromBool(p.ka < k or p.kb < alt.len);
        r.guess = p.guess;
        r.kb = p.kb;
        r.k = p.ka;
        if (p.ka == 0 and p.kb > 0) { // the second branch as the chain
            @memcpy(out[0..p.kb], alt[0..p.kb]);
            r.k = p.kb;
            r.kb = 0;
        }
        r.own = lead(own, out[0..r.k]);
        r.swapped = p.ka == 0 and p.kb > 0;
        return r;
    }

    /// Share of routed experts the last round read on the CPU (1 without a cache).
    fn miss(s: *const Sel) f64 {
        var all: usize = 0;
        var cpu: usize = 0;
        for (s.log.ex[0 .. s.log.rows * s.log.L * s.log.k]) |v| if (v != sr.none) {
            all += 1;
            cpu += @intFromBool(v & sr.cached_bit == 0);
        };
        return if (all == 0) 1 else @as(f64, @floatFromInt(cpu)) / @as(f64, @floatFromInt(all));
    }

    /// The round about to run: root (after prev), then a, and b as a second branch if any.
    pub fn begin(s: *Sel, st: *State, prev: u32, root: u32, a: []const u32, b: []const u32, guess: f64) void {
        s.guess = -1;
        s.n = 0;
        const n = if (b.len > 0) a.len + b.len + 2 else a.len + 1;
        if (n > max_rows) return;
        s.prev = prev;
        s.la = a.len + 1;
        s.toks[0] = root;
        @memcpy(s.toks[1..][0..a.len], a);
        if (b.len > 0) {
            s.toks[s.la] = root;
            @memcpy(s.toks[s.la + 1 ..][0..b.len], b);
        }
        s.n = n;
        s.guess = guess;
        s.log.begin(if (st.dev) |dv| dv.xc else null);
        st.routes = &s.log;
    }

    /// The round failed: stop logging (st holds the log only for a round).
    pub fn abort(s: *Sel, st: *State) void {
        s.log.on = false;
        st.routes = null;
    }

    /// After the round: learn its rows; the distinct CPU experts it read (for Depth.timed).
    pub fn end(s: *Sel, d: *Depth, st: *State) ?usize {
        s.abort(st);
        const rows = s.log.rows;
        if (s.n == 0 or rows == 0) return null;
        // a tree that ran as a chain, or a plain step instead: the first rows
        const tree = rows == s.n and s.n > s.la;
        if (!tree and rows > s.la) return null;
        var idx: [max_rows]usize = undefined;
        for (0..rows) |r| {
            idx[r] = r;
            const first = r == 0 or (tree and r == s.la);
            const key = sr.keyOf(if (first) s.prev else s.toks[r - 1], s.toks[r], s.pair);
            const row = s.log.row(r);
            s.recall.score(s.table.get(key), row, s.log.k);
            s.table.learn(key, row);
        }
        const got = s.log.cpuDistinct(idx[0..rows]);
        if (s.guess >= 0 and rows == s.n) d.calibrate(s.guess, got);
        return got;
    }
};

/// After apply: the chain's length, the second branch's, the first drafter's drafts in the
/// chain (its verified count), spec_pick's guess.
pub const Applied = struct { k: usize, kb: usize, own: usize, guess: f64, swapped: bool = false };

/// The second drafter's drafts a round verifies: its branch, or the part the chain holds.
pub fn altVerified(alt: []const u32, kb: usize, chain: []const u32) usize {
    if (kb > 0) return kb;
    const m = @min(alt.len, chain.len);
    return if (std.mem.eql(u32, alt[0..m], chain[0..m])) m else 0;
}

fn lead(a: []const u32, b: []const u32) usize {
    var i: usize = 0;
    while (i < a.len and i < b.len and a[i] == b[i]) i += 1;
    return i;
}

fn env(name: [*:0]const u8, want: []const u8) bool {
    const v = std.c.getenv(name) orelse return false;
    return std.mem.eql(u8, std.mem.span(v), want);
}
