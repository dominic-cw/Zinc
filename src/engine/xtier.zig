//! Expert residency tiers for small RAM: the hottest experts (by routed uses) move into
//! anonymous memory in place (warm.moveChunk), the rest stay file-mapped and fault in from
//! the SSD when routed (the prefetcher, ZINC_PREFETCH=1, reads them ahead). Every address
//! stays valid and reads the same bytes, so outputs are unchanged. setBudget(0) gives all
//! the copied RAM back (idle, pause); a larger budget brings the hottest back. Linux only.
const std = @import("std");
const linux = std.os.linux;
const bpx = @import("bpx.zig");
const prefetch = @import("prefetch.zig");
const filemap = @import("filemap.zig");
const wn_mod = @import("willneed.zig");
const warm = @import("warm.zig");
const os = @import("../sys/os.zig");

pub const Tiers = struct {
    layers: []const bpx.Layer,
    counts: []std.atomic.Value(u32), // [layer * experts + e], decode uses since the last round
    pfcounts: []std.atomic.Value(u32), // prefill uses since the last round (fold adds at most 1 each)
    score: []f32, // the uses before, decayed: round's order (written under mu only, so the
    // sort's keys hold still; sorting live counts crashed std.mem.sort, #70)
    hot: []bool, // resident (anonymous); written under mu, read unlocked: atomic bytes
    expert_bytes: []u64, // page-interior bytes a move covers, per expert
    resident: std.atomic.Value(u64) = .init(0),
    budget: std.atomic.Value(u64),
    mu: std.atomic.Mutex = .unlocked, // one rebalance at a time
    moves: u64 = 0,
    drops: u64 = 0,
    last_li: std.atomic.Value(usize) = .init(0),
    span: []const u8, // the experts file's mapping
    total: u64 = 0, // every expert's movable bytes
    max_hot: usize, // experts a partial tier may hold (tests; vm.max_map_count: mapRoom)
    /// vm.max_map_count to keep under (0: the sysctl's; tests set a low one), and whether
    /// it has stopped a round (said once).
    map_max: usize = 0,
    map_capped: bool = false,
    /// WILLNEED on route, per expert: only where every file piece the expert lives in
    /// allows it (willneed.zig's probe per piece; compressed, it reads synchronously).
    /// `willneed` is the master switch (ZINC_XTIER_WILLNEED=0, tests forcing it on);
    /// `willneed_shards` holds the verdict per expert (null: probed lazily into
    /// `wn_cache` on first route). Written before threads start, read unlocked after.
    willneed: bool = false,
    willneed_shards: ?[]const bool = null,
    wn_owned: bool = false,
    wn_cache: []std.atomic.Value(u8) = &.{}, // per expert: 0 unknown, 1 allow, 2 deny
    /// Tests: in place of filemap.advise (the ranges note() advises).
    advise_hook: ?*const fn ([]const u8) void = null,
    /// A full tier swaps a resident expert out only for one it scores under this share of
    /// (hysteresis: a fluid conversation must not thrash the boundary; `beats`). 0: a lead
    /// of one use is enough. Set from ZINC_XTIER_HYST or by load_tier (docs/38).
    hyst: f32 = 0,
    /// Routed uses over which a score halves: a clock of uses, not of time, so an idle
    /// server keeps its history (half_per_expert uses an expert).
    half_uses: f64 = 1,

    pub fn create(gpa: std.mem.Allocator, layers: []const bpx.Layer, span: []const u8, budget: u64, all_hot: bool) !*Tiers {
        const ne = layers[0].gu.len;
        const n = layers.len * ne;
        const t = try gpa.create(Tiers);
        t.* = .{ .layers = layers, .span = span, .max_hot = n, .counts = try gpa.alloc(std.atomic.Value(u32), n), .pfcounts = try gpa.alloc(std.atomic.Value(u32), n), .score = try gpa.alloc(f32, n), .hot = try gpa.alloc(bool, n), .expert_bytes = try gpa.alloc(u64, n), .wn_cache = try gpa.alloc(std.atomic.Value(u8), n), .budget = .init(budget), .half_uses = half_per_expert * @as(f64, @floatFromInt(n)) };
        @memset(t.counts, .init(0));
        @memset(t.pfcounts, .init(0));
        @memset(t.wn_cache, .init(0));
        @memset(t.score, 0);
        @memset(t.hot, all_hot);
        var total: u64 = 0;
        for (layers, 0..) |l, li| for (0..ne) |e| {
            var rs: [4][]const u8 = undefined;
            _ = prefetch.ranges(l, &.{@intCast(e)}, &rs);
            var b: u64 = 0;
            for (rs) |r| b += interior(r)[1] - interior(r)[0];
            t.expert_bytes[li * ne + e] = b;
            total += b;
        };
        t.total = total;
        t.resident.store(if (all_hot) total else 0, .release);
        return t;
    }

    /// Experts this round may still copy without the process's mappings passing
    /// vm.max_map_count - map_margin (below 0: how far into the margin it is): past the
    /// sysctl every mmap and mremap fails, the GPU driver's and malloc's too. Debian's
    /// 65530 caps a --ram 12 tier near 6,100 experts (memory audit 12-11). Counting
    /// /proc/self/maps (12 ms at 60K mappings) is skipped when the limit is far above all
    /// the tier could add.
    fn mapRoom(t: *const Tiers) isize {
        const lim = if (t.map_max > 0) t.map_max else sysMaxMaps();
        if (t.map_max == 0 and lim >= maps_per_expert * t.hot.len + (64 << 10)) return std.math.maxInt(isize);
        const now = mapCount() orelse return min_room;
        return @divFloor(@as(isize, @intCast(lim)) - map_margin - @as(isize, @intCast(now)), maps_per_expert);
    }

    fn capped(t: *Tiers) void {
        if (t.map_capped) return;
        t.map_capped = true;
        var nh: usize = 0;
        for (t.hot) |h| nh += @intFromBool(h);
        const lim = if (t.map_max > 0) t.map_max else sysMaxMaps();
        if (!@import("builtin").is_test) std.debug.print("zn: experts tier: {d} experts in RAM, no more: vm.max_map_count is {d} (sysctl -w vm.max_map_count=262144 lifts it)\n", .{ nh, lim });
    }

    pub fn destroy(t: *Tiers, gpa: std.mem.Allocator) void {
        gpa.free(t.counts);
        gpa.free(t.pfcounts);
        gpa.free(t.score);
        gpa.free(t.hot);
        gpa.free(t.expert_bytes);
        gpa.free(t.wn_cache);
        if (t.wn_owned) if (t.willneed_shards) |s| std.heap.page_allocator.free(s);
        gpa.destroy(t);
    }

    fn layerOf(t: *Tiers, l: bpx.Layer) ?usize {
        const g = t.last_li.load(.monotonic);
        if (g < t.layers.len and t.layers[g].gu.ptr == l.gu.ptr) return g;
        for (t.layers, 0..) |x, li| if (x.gu.ptr == l.gu.ptr) {
            t.last_li.store(li, .monotonic);
            return li;
        };
        return null;
    }

    /// Experts `sel` of layer `l` were routed (the step thread; a few atomics): decode
    /// uses, which advance the decay clock in fold().
    pub fn note(t: *Tiers, l: bpx.Layer, sel: []const u32) void {
        const li = t.layerOf(l) orelse return;
        const ne = t.layers[0].gu.len;
        for (sel) |e| if (e < ne) {
            _ = t.counts[li * ne + e].fetchAdd(1, .monotonic);
            if (t.willneed and !@atomicLoad(bool, &t.hot[li * ne + e], .monotonic) and t.wnAllowed(li, e)) t.willNeed(li, e);
        };
    }

    /// One prefill use of expert `e` of layer `l`: counted apart from decode, and fold()
    /// adds at most one use per expert per round without advancing the decay clock, so a
    /// short prompt cannot halve a long decode history (~40K near-flat uses: bpx/moe).
    pub fn notePrefill(t: *Tiers, l: bpx.Layer, e: u32) void {
        const li = t.layerOf(l) orelse return;
        const ne = t.layers[0].gu.len;
        if (e >= ne) return;
        _ = t.pfcounts[li * ne + e].fetchAdd(1, .monotonic);
        // the cold read still starts at route time (coldread_bench measures it here)
        if (t.willneed and !@atomicLoad(bool, &t.hot[li * ne + e], .monotonic) and t.wnAllowed(li, e)) t.willNeed(li, e);
    }

    /// Whether route-time WILLNEED may read expert `e` of layer `li`: its file pieces'
    /// verdicts (willneed.zig), probed once per piece and cached per expert.
    fn wnAllowed(t: *Tiers, li: usize, e: u32) bool {
        const ix = li * t.layers[0].gu.len + e;
        if (t.willneed_shards) |s| return ix < s.len and s[ix];
        if (ix >= t.wn_cache.len) return true;
        return switch (t.wn_cache[ix].load(.monotonic)) {
            1 => true,
            2 => false,
            else => blk: {
                const ok = t.probeExpert(li, e);
                t.wn_cache[ix].store(if (ok) 1 else 2, .monotonic);
                break :blk ok;
            },
        };
    }

    /// decide() for every file piece of this expert's four ranges.
    fn probeExpert(t: *Tiers, li: usize, e: u32) bool {
        var rs: [4][]const u8 = undefined;
        _ = prefetch.ranges(t.layers[li], &.{e}, &rs);
        for (rs) |r| {
            if (r.len == 0) continue;
            var p = @intFromPtr(r.ptr);
            const hi = p + r.len;
            while (p < hi) {
                const x = filemap.piece(p) orelse return false; // not a registered file: as spanOk
                const end = @min(hi, x.hi);
                if (!wn_mod.decide(wn_mod.probe(x.fd, x.off, end - p))) return false;
                p = end;
            }
        }
        return true;
    }

    /// Per-expert WILLNEED verdicts over the whole span, probed piece by piece (load_tier).
    pub fn deriveWillneed(t: *Tiers, decide: *const fn (wn_mod.Fs) bool, probe: *const fn (c_int, usize, usize) wn_mod.Fs) !void {
        const ne = t.layers[0].gu.len;
        const out = try std.heap.page_allocator.alloc(bool, t.hot.len);
        errdefer std.heap.page_allocator.free(out);
        @memset(out, true);
        for (t.layers, 0..) |lay, li| {
            for (0..ne) |e| {
                var rs: [4][]const u8 = undefined;
                _ = prefetch.ranges(lay, &.{@intCast(e)}, &rs);
                for (rs) |r| {
                    if (r.len == 0) continue;
                    var p = @intFromPtr(r.ptr);
                    const hi = p + r.len;
                    while (p < hi) {
                        const x = filemap.piece(p) orelse {
                            out[li * ne + e] = false; // not a registered file: as spanOk
                            break;
                        };
                        const end = @min(hi, x.hi);
                        if (!decide(probe(x.fd, x.off, end - p))) out[li * ne + e] = false;
                        p = end;
                    }
                }
            }
        }
        if (t.willneed_shards) |old| if (t.wn_owned) std.heap.page_allocator.free(old);
        t.willneed_shards = out;
        t.wn_owned = true;
    }

    /// Start reading a cold expert's pages (async readahead): a layer's misses then load
    /// together (bench-lowram experts: 8 in flight 2.6 GB/s vs 0.3 one fault at a time).
    fn willNeed(t: *Tiers, li: usize, e: u32) void {
        var rs: [4][]const u8 = undefined;
        _ = prefetch.ranges(t.layers[li], &.{e}, &rs);
        for (rs) |r| (t.advise_hook orelse &filemap.advise)(r);
    }

    /// Keep the hottest experts within `budget` bytes resident (0: none); waits for a
    /// round in progress. All or none move the whole span at once (one mapping, 2 MB
    /// pages, warm.swapIn's 4 threads), not expert by expert.
    pub fn setBudget(t: *Tiers, budget: u64) void {
        if (@import("tlsplit.zig").movesBlocked()) return; // a split mapping lives: mremap would move its pages
        _ = warm.moving.fetchAdd(1, .acq_rel); // no page-lock may start over pages moving
        defer _ = warm.moving.fetchSub(1, .acq_rel);
        t.budget.store(budget, .release);
        while (!t.mu.tryLock()) std.Thread.yield() catch {};
        defer t.mu.unlock();
        if (t.span.len > 0 and (budget == 0 or budget >= t.total)) return t.whole(budget > 0);
        t.round(std.math.maxInt(u64));
    }

    fn whole(t: *Tiers, hot: bool) void {
        const lo, const hi = interior(t.span);
        const ok = if (hot) warm.swapIn(t.span) else hi <= lo or unmove(lo, hi - lo);
        if (!ok) return;
        for (t.hot) |*h| @atomicStore(bool, h, hot, .monotonic);
        t.resident.store(if (hot) t.total else 0, .release);
        if (hot) t.moves += 1 else t.drops += 1;
    }

    /// A driver round: at most `max_move` bytes, or fill_bytes while the tier is far from
    /// full (start, a seeded tier, after idle), copying for at most round_ms either way.
    pub fn rebalance(t: *Tiers, max_move: u64) void {
        if (@import("tlsplit.zig").movesBlocked()) return; // (see setBudget)
        _ = warm.moving.fetchAdd(1, .acq_rel);
        defer _ = warm.moving.fetchSub(1, .acq_rel);
        if (!t.mu.tryLock()) return;
        defer t.mu.unlock();
        const far = t.resident.load(.acquire) + max_move < t.budget.load(.acquire);
        t.roundUntil(if (far) @max(max_move, fill_bytes) else max_move, os.monoNs() + round_ms * std.time.ns_per_ms);
    }

    /// Scores from the last session (xfreq, [layer][expert], 0 for what VRAM holds): the
    /// first rounds copy that hot set in, before any token is routed.
    pub fn seed(t: *Tiers, prior: []const f32) void {
        if (prior.len != t.score.len) return;
        while (!t.mu.tryLock()) std.Thread.yield() catch {};
        defer t.mu.unlock();
        for (t.score, prior) |*sc, p| if (std.math.isFinite(p) and p > 0) {
            sc.* += p;
        };
    }

    /// Copy routed experts in, hottest first, while the budget has room; a full tier swaps
    /// its coldest out only for an expert that `beats` it. Nothing leaves under budget except
    /// to fit a lowered one, an expert never routed is never copied, and drops do not count
    /// toward `max_move`; copies stop short of vm.max_map_count (mapRoom). The old round
    /// dropped under budget, halved its counts to 0 and filled ties in file order: it
    /// churned (12-11 memory audit, finding 1).
    pub fn round(t: *Tiers, max_move: u64) void {
        t.roundUntil(max_move, std.math.maxInt(u64));
    }

    /// round, copying only until the monotonic clock reads `until`.
    fn roundUntil(t: *Tiers, max_move: u64, until: u64) void {
        if (!os.linux) return;
        // from a whole copy, cold holes would split the mapping as badly: start from none
        // (only to shrink: a tier whose budget holds every expert keeps them)
        const budget = t.budget.load(.acquire);
        if (t.span.len > 0 and budget < t.total and std.mem.allEqual(bool, t.hot, true)) t.whole(false);
        t.fold();
        const order = std.heap.page_allocator.alloc(u32, t.hot.len) catch return;
        defer std.heap.page_allocator.free(order);
        // the resident coldest first (the victims), then the routed rest hottest first
        var nh: usize = 0;
        for (t.hot, 0..) |h, i| if (h) {
            order[nh] = @intCast(i);
            nh += 1;
        };
        var nc = nh;
        for (t.hot, t.score, 0..) |h, sc, i| if (!h and sc > 0) {
            order[nc] = @intCast(i);
            nc += 1;
        };
        std.mem.sort(u32, order[0..nh], @as([]const f32, t.score), colder);
        std.mem.sort(u32, order[nh..nc], @as([]const f32, t.score), hotter);
        const vic = order[0..nh];
        var v: usize = 0;
        var held = nh;
        // a lowered budget (the governor, idle) or cap: the coldest go until it fits
        while (v < vic.len and (t.resident.load(.acquire) > budget or held > t.max_hot)) : (v += 1) {
            if (t.apply(vic[v], false)) held -= 1;
        }
        var moved: u64 = 0;
        var room: ?isize = null; // experts the mapping limit allows, counted once a round
        var swaps: usize = cap_swaps;
        for (order[nh..nc]) |i| {
            if (moved >= max_move or held >= t.max_hot or os.monoNs() >= until) break;
            const need = t.expert_bytes[i];
            const full = t.resident.load(.acquire) + need > budget;
            if (full and (v == vic.len or !beats(t.score[i], t.score[vic[v]], t.hyst))) return;
            const r = room orelse t.mapRoom(); // only when about to copy: it reads maps
            room = r - 1;
            if (r <= 0) {
                // at the limit the tier grows no more, but still swaps: a dropped expert's
                // file view maps back and merges with its neighbours, so a swap leaves the
                // count about where it was (a few a round, recounted the next; none once
                // deep in the margin)
                t.capped();
                if (r <= min_room or swaps == 0 or v == vic.len or !beats(t.score[i], t.score[vic[v]], t.hyst)) return;
                swaps -= 1;
                if (t.apply(vic[v], false)) held -= 1;
                v += 1;
            }
            while (t.resident.load(.acquire) + need > budget) : (v += 1) {
                // candidates only get colder and victims hotter: none after this one wins
                if (v == vic.len or !beats(t.score[i], t.score[vic[v]], t.hyst)) return;
                if (t.apply(vic[v], false)) held -= 1;
            }
            if (!t.apply(i, true)) return;
            held += 1;
            moved += need;
        }
    }

    /// The uses since the last round into the scores, the old part decayed by those uses
    /// (exact halving of integers took a once-routed expert to 0 in two rounds). Prefill
    /// uses join at most one each and do not advance the decay clock (notePrefill).
    pub fn fold(t: *Tiers) void {
        var used: u64 = 0;
        for (t.counts) |*c| used += c.load(.monotonic);
        const f: f32 = @floatCast(std.math.exp2(-@as(f64, @floatFromInt(used)) / t.half_uses));
        for (t.counts, t.pfcounts, t.score) |*c, *pc, *sc| {
            const pf = pc.swap(0, .monotonic);
            sc.* = sc.* * f + @as(f32, @floatFromInt(c.swap(0, .monotonic))) + @as(f32, @floatFromInt(@min(pf, 1)));
        }
    }

    fn apply(t: *Tiers, i: usize, hot: bool) bool {
        if (!os.linux) return false;
        const ne = t.layers[0].gu.len;
        var rs: [4][]const u8 = undefined;
        _ = prefetch.ranges(t.layers[i / ne], &.{@intCast(i % ne)}, &rs);
        for (rs, 0..) |r, k| {
            const lo, const hi = interior(r);
            if (hi <= lo or (if (hot) warm.moveChunk(lo, hi - lo) else unmove(lo, hi - lo))) continue;
            // failed part way (ENOMEM at the mapping limit): what moved goes back to the
            // file, so the expert is wholly where `hot` says (a drop may stay half done:
            // both halves read the same bytes, and it is retried)
            if (hot) for (rs[0..k]) |b| {
                const l2, const h2 = interior(b);
                if (h2 > l2) _ = unmove(l2, h2 - l2);
            };
            return false;
        }
        @atomicStore(bool, &t.hot[i], hot, .monotonic);
        if (hot) {
            _ = t.resident.fetchAdd(t.expert_bytes[i], .acq_rel);
            t.moves += 1;
        } else {
            _ = t.resident.fetchSub(t.expert_bytes[i], .acq_rel);
            t.drops += 1;
        }
        return true;
    }

    pub fn json(t: *const Tiers, w: *std.Io.Writer) !void {
        var nh: usize = 0;
        for (t.hot) |*h| nh += @intFromBool(@atomicLoad(bool, h, .monotonic)); // unlocked
        try w.print("{{\"resident_mb\":{d},\"budget_mb\":{d},\"hot\":{d},\"experts\":{d},\"max_hot\":{d},\"map_capped\":{},\"moves\":{d},\"drops\":{d}}}", .{ t.resident.load(.acquire) >> 20, t.budget.load(.acquire) >> 20, nh, t.hot.len, t.max_hot, t.map_capped, t.moves, t.drops });
    }
};

fn hotter(sc: []const f32, a: u32, b: u32) bool {
    return sc[a] > sc[b] or (sc[a] == sc[b] and a < b);
}

fn colder(sc: []const f32, a: u32, b: u32) bool {
    return hotter(sc, b, a);
}

pub const hyst_default: f32 = 0.5;
/// A score halves over this many routed uses an expert: ~640 tokens of the 35B at 80% of
/// its experts from VRAM. Replay (12-11 traces): 4 read the SSD less than 8, 32 and 128.
pub const half_per_expert: f64 = 4;

/// Whether a candidate scoring c takes the place of a resident scoring v at hysteresis h:
/// at least one use ahead, and v under h * c.
pub fn beats(c: f32, v: f32, h: f32) bool {
    return c >= v + 1 and !(h > 0 and v >= c * h);
}

/// Mappings one copied expert can add (each of its 4 ranges splits a file mapping in
/// three), and those kept free beyond the process's own count for the rest of it
/// (threads, malloc, the GPU driver, sessions).
pub const maps_per_expert = 8;
pub const map_margin = 8192;
/// At the limit: swaps a round, and how deep into the margin they may go (in experts).
const cap_swaps = 32;
const min_room = -map_margin / 2 / maps_per_expert;

/// vm.max_map_count (the kernel default 65530 if unreadable).
fn sysMaxMaps() usize {
    var buf: [32]u8 = undefined;
    const fd = std.c.open("/proc/sys/vm/max_map_count", .{});
    if (fd < 0) return 65530;
    defer _ = std.c.close(fd);
    const k = std.c.read(fd, &buf, buf.len);
    if (k <= 0) return 65530;
    return std.fmt.parseInt(usize, std.mem.trim(u8, buf[0..@intCast(k)], " \n"), 10) catch 65530;
}

/// This process's mappings: the lines of /proc/self/maps (null if unreadable).
pub fn mapCount() ?usize {
    const fd = std.c.open("/proc/self/maps", .{});
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var buf: [16 << 10]u8 = undefined;
    var n: usize = 0;
    while (true) {
        const k = std.c.read(fd, &buf, buf.len);
        if (k < 0) return null;
        if (k == 0) return n;
        for (buf[0..@intCast(k)]) |c| n += @intFromBool(c == '\n');
    }
}

/// The whole pages inside r (edge pages hold a neighbour's bytes: they stay as they are).
fn interior(r: []const u8) [2]usize {
    const lo = std.mem.alignForward(usize, @intFromPtr(r.ptr), std.heap.pageSize());
    const hi = std.mem.alignBackward(usize, @intFromPtr(r.ptr) + r.len, std.heap.pageSize());
    return .{ lo, @max(lo, hi) };
}

/// Map the file back over [at, at+n) (copied pages freed); false if not file-backed.
/// The range may cross from one mapped part into the next (ZIR shards are separate
/// files): each piece is mapped from its own file. Mapping it all from the first file ran
/// past that shard's end, and the first touch across the boundary raised SIGBUS (#70).
/// Every byte must be file-backed before anything changes.
pub fn unmove(at: usize, n: usize) bool {
    if (!os.linux) return false;
    const end = at + n;
    var p = at;
    while (p < end) p = @min(end, (filemap.piece(p) orelse return false).hi);
    p = at;
    while (p < end) {
        const f = filemap.piece(p).?;
        const len = @min(end, f.hi) - p;
        const rc = linux.mmap(@ptrFromInt(p), len, .{ .READ = true }, .{ .TYPE = .PRIVATE, .FIXED = true }, f.fd, @intCast(f.off));
        if (linux.errno(rc) != .SUCCESS) return false;
        filemap.viewAdvice(p, len); // as mount advised the view (so it can merge back)
        p += len;
    }
    return true;
}

/// The tiers of the attached experts (load.zig), read by bpx.experts and the governor.
pub var current: ?*Tiers = null;

var driver: ?std.Thread = null;
var stopping: std.atomic.Value(bool) = .init(false);
/// Bytes a background round may move (copying 256 MB takes ~0.1-0.3 s); while far from
/// full, up to fill_bytes (replay, 12-11: SSD reads in the first 256 tokens 90 -> 49 a
/// token); and copying stops round_ms into the 2 s period, leaving decode the SSD.
pub var round_bytes: u64 = 256 << 20;
pub var fill_bytes: u64 = 1 << 30;
pub var round_ms: u64 = 500;

/// Rebalance `current` every `period_ms` on a background thread while experts are routed.
pub fn startDriver(period_ms: u64) void {
    warm.no_pin = true; // it moves pages under the span at any time: never page-lock it
    stopping.store(false, .release);
    driver = std.Thread.spawn(.{}, drive, .{period_ms}) catch null;
}

pub fn stopDriver() void {
    stopping.store(true, .release);
    if (driver) |d| d.join();
    driver = null;
    warm.no_pin = false;
}

/// Before the experts are unmapped (after warm.stop, which cuts moves short): the driver
/// joined and a round or budget change under way finished (idle's refill: Idle.deinit).
pub fn stop() void {
    stopDriver();
    const t = current orelse return;
    while (!t.mu.tryLock()) std.Thread.yield() catch {};
    t.mu.unlock();
}

fn drive(period_ms: u64) void {
    _ = @import("../gov/prio.zig").set(.helper);
    while (!stopping.load(.acquire)) {
        // slice the sleep: stop() joins this thread and must not wait out the period
        var slept: u64 = 0;
        while (slept < period_ms and !stopping.load(.acquire)) {
            const step = @min(period_ms - slept, 20);
            var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(step * @as(u64, 1_000_000)) };
            _ = std.c.nanosleep(&ts, &ts);
            slept += step;
        }
        const t = current orelse continue;
        if (warm.busy()) continue;
        t.rebalance(round_bytes); // cheap with nothing to do: no route since, or no room
    }
}

pub fn note(l: bpx.Layer, sel: []const u32) void {
    if (current) |t| t.note(l, sel);
}

/// A prefill use (only batches whose caller set moe.Batch.prefill: prefill.run,
/// prefill_dev.run, coldread_bench): capped in fold(), off the decode decay clock.
pub fn notePrefill(l: bpx.Layer, e: u32) void {
    if (current) |t| t.notePrefill(l, e);
}

/// One decode use (the batched CPU paths on decode: moe.bpBatchOf/bpSplit via
/// batchSlots/batchChosen/moe.batch, and expertTokens with .decode).
pub fn noteDecode(l: bpx.Layer, e: u32) void {
    if (current) |t| t.note(l, &.{e});
}

test {
    _ = @import("xtier_test.zig");
    _ = @import("xtier_round_test.zig");
}

test "hysteresis: a resident expert gives way only to a clear lead" {
    const t = std.testing;
    // a candidate at 100, hyst 0.5: a resident at 60 or 50 stays; at 49 it goes
    try t.expect(!beats(100, 60, 0.5));
    try t.expect(!beats(100, 50, 0.5));
    try t.expect(beats(100, 49, 0.5));
    try t.expect(!beats(1.5, 1, 0)); // off: still a whole use ahead
    try t.expect(beats(2, 1, 0));
}
