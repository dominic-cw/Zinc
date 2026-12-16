//! States at the end of prompt prefixes that conversations share (an agent's system prompt
//! and tool list), for every slot: a new conversation whose prompt starts with one restores
//! it instead of prefilling it. GDN state is a copy at that position; KV pages are forks
//! (refcounted, kv/pages.zig), counted once however many entries share them. Past the
//! byte budget, entries never restored go first, then the least recently used; a worthwhile
//! one is written to disk first (conv_store) and read back on a hit when that beats prefill.
//! A pinned entry (serve's warmed system prompt, server/warm_prompt.zig) is never dropped.
const std = @import("std");
const State = @import("state.zig").State;
const Snapshot = @import("snapshot.zig").Snapshot;
const Image = @import("session.zig").Image;
const conv_store = @import("conv_store.zig");
const mem = @import("../mem/mem.zig");
const Saver = @import("disk_saver.zig").Saver;

pub const Entry = struct {
    tokens: []u32,
    hash: u64,
    snap: Snapshot,
    bytes: usize,
    used: u64,
    len: usize,
    uses: u64 = 0, // restores
    kind: Kind = .marked,

    /// Eviction order, lowest first: unrestored periodic, unrestored marked, restored;
    /// pinned never (null).
    fn rank(e: *const Entry) ?u8 {
        return if (e.kind == .pinned) null else if (e.uses > 0) 2 else if (e.kind == .periodic) 0 else 1;
    }
};

/// periodic: left by prefill's own cadence; marked: at a system turn's end or where
/// conversations part; pinned: serve's warmed prefix, kept until another is pinned.
pub const Kind = enum { periodic, marked, pinned };

/// Where a chat prompt's shareable prefixes end (0: none): after its first turn (the
/// tools) and after its leading system turns, each at the next turn's <|im_start|> (`turn`).
/// Turns are told apart by their role's first token; data never holds control tokens.
pub fn turnMarks(prompt: []const u32, turn: u32) [2]usize {
    var m: [2]usize = @splat(0);
    if (prompt.len < 2 or prompt[0] != turn) return m;
    var i: usize = 1;
    while (std.mem.indexOfScalarPos(u32, prompt, i, turn)) |at| {
        if (m[0] == 0) m[0] = at;
        m[1] = at;
        if (at + 1 >= prompt.len or prompt[at + 1] != prompt[1]) break;
        i = at + 1;
    }
    return m;
}

/// What a reload from disk costs against prefilling again (both measured as they happen).
pub const Cost = struct {
    tps: f64 = 1500, // prefill tokens/s
    disk_bps: f64 = 1.5e9, // bytes/s, NVMe

    /// Whether reading `bytes` beats prefilling `tokens` (with a margin: reads stall the lane).
    pub fn reloadWins(c: Cost, tokens: usize, bytes: u64) bool {
        if (tokens < 16) return false;
        const redo = @as(f64, @floatFromInt(tokens)) / c.tps;
        const read = @as(f64, @floatFromInt(bytes)) / c.disk_bps;
        return redo > 1.25 * read;
    }

    pub fn noteTps(c: *Cost, tokens: usize, ns: u64) void {
        if (tokens < 256 or ns == 0) return;
        const x = @as(f64, @floatFromInt(tokens)) * 1e9 / @as(f64, @floatFromInt(ns));
        c.tps = 0.8 * c.tps + 0.2 * x;
    }

    pub fn noteDisk(c: *Cost, bytes: u64, ns: u64) void {
        if (bytes < (1 << 20) or ns == 0) return;
        const x = @as(f64, @floatFromInt(bytes)) * 1e9 / @as(f64, @floatFromInt(ns));
        c.disk_bps = 0.8 * c.disk_bps + 0.2 * x;
    }
};

/// Where a reused prefix came from.
pub const Source = enum { slot, shared, disk };

const fnv = 0x100000001b3;

/// A token prefix's key: FNV-1a over its tokens (extendable one token at a time).
pub fn hashOf(tokens: []const u32) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (tokens) |t| h = (h ^ (t +% 1)) *% fnv;
    return h;
}

const Key = struct { hash: u64, len: usize };

pub const Cache = struct {
    gpa: std.mem.Allocator,
    entries: std.ArrayList(*Entry) = .empty,
    by_key: std.AutoHashMapUnmanaged(Key, *Entry) = .empty,
    lens: std.ArrayList(usize) = .empty, // distinct entry lengths, ascending
    /// KV page -> (entries holding it, bytes): shared pages count once.
    pages: std.AutoHashMapUnmanaged(usize, Held) = .empty,
    budget: usize,
    /// Shorter prefixes are not worth a snapshot: a fork costs the recurrent state's copy
    /// (tens of MB, ~10 ms) against ~64 tokens of prefill.
    min_len: usize = 64,
    /// Prefill leaves an entry every `every` tokens (absolute positions: the same prefix
    /// leaves the same ones in every conversation); 0: none.
    every: usize = 1024,
    clock: u64 = 0,
    held: usize = 0,
    copies: usize = 0, // held's copied state; the rest KV pages (the ledger's notes, mem.zig)
    hits: u64 = 0,
    puts: u64 = 0,
    evictions: u64 = 0,
    rejected: u64 = 0, // states larger than the whole budget
    /// Evicted entries worth reading back go to a file here (engine/conv_store.zig).
    /// The write runs on `saver`'s helper when set (scheduler/serve); otherwise it is
    /// synchronous on the caller's thread (tests, ZINC_SERIAL).
    spill: ?*conv_store.Store = null,
    /// Off-thread spill writer (engine/disk_saver.zig): spillOut only forks the entry
    /// there; null in tests and ZINC_SERIAL (synchronous, as before).
    saver: ?*Saver = null,
    /// Cost figures learned from finished spills, off-thread (a finished spill notes
    /// its bytes and time here on the helper thread).
    spill_cost: @import("disk_saver.zig").CostSink = .{},
    cost: Cost = .{},
    spilled: u64 = 0,
    reuse_hits: [3]u64 = @splat(0), // by Source
    reuse_tokens: [3]u64 = @splat(0),
    misses: u64 = 0,

    const Held = struct { n: u32, bytes: usize };

    pub fn init(gpa: std.mem.Allocator, budget: usize) Cache {
        return .{ .gpa = gpa, .budget = budget };
    }

    pub fn deinit(c: *Cache) void {
        mem.prefix_states.resize(c.copies, 0);
        mem.prefix_kv.resize(c.held - c.copies, 0);
        for (c.entries.items) |e| c.drop(e);
        c.entries.deinit(c.gpa);
        c.by_key.deinit(c.gpa);
        c.lens.deinit(c.gpa);
        c.pages.deinit(c.gpa);
    }

    fn drop(c: *Cache, e: *Entry) void {
        e.snap.deinit();
        c.gpa.free(e.tokens);
        c.gpa.destroy(e);
    }

    /// The longest entry that is a proper prefix of `prompt` with no image inside it: one
    /// pass of the prompt's prefix hashes against the entries' keys.
    pub fn match(c: *Cache, prompt: []const u32, images: []const Image) ?*Entry {
        var best: ?*Entry = null;
        var h: u64 = 0xcbf29ce484222325;
        var at: usize = 0;
        for (c.lens.items) |n| {
            if (n >= prompt.len) break;
            if (images.len > 0 and images[0].start < n) break;
            for (prompt[at..n]) |t| h = (h ^ (t +% 1)) *% fnv;
            at = n;
            const e = c.by_key.get(.{ .hash = h, .len = n }) orelse continue;
            if (std.mem.eql(u32, e.tokens, prompt[0..n])) best = e;
        }
        if (best) |e| {
            c.clock += 1;
            e.used = c.clock;
        }
        return best;
    }

    /// The next place past `from` where prefill leaves an entry of its own accord (0: none):
    /// a multiple of `every`, short of `end` and not past the first image (at `img`).
    pub fn nextPeriodic(c: *const Cache, from: usize, end: usize, img: ?usize) usize {
        if (c.every == 0) return 0;
        const n = (from / c.every + 1) * c.every;
        if (n >= end or n < c.min_len or (img != null and img.? < n)) return 0;
        return n;
    }

    /// Its figures as a JSON field, for /health. Read without a lock.
    pub fn json(c: *const Cache, alloc: std.mem.Allocator) ![]u8 {
        const r = c.reuse_hits;
        const t = c.reuse_tokens;
        return std.fmt.allocPrint(alloc, "\"prefix_cache\":{{\"entries\":{d},\"bytes\":{d},\"budget\":{d},\"hits\":{d},\"puts\":{d},\"evictions\":{d},\"too_large\":{d},\"spilled\":{d},\"misses\":{d},\"every\":{d},\"min_len\":{d},\"reuse\":{{\"slot\":{{\"hits\":{d},\"tokens\":{d}}},\"shared\":{{\"hits\":{d},\"tokens\":{d}}},\"disk\":{{\"hits\":{d},\"tokens\":{d}}}}}}}", .{ c.entries.items.len, c.held, c.budget, c.hits, c.puts, c.evictions, c.rejected, c.spilled, c.misses, c.every, c.min_len, r[0], t[0], r[1], t[1], r[2], t[2] });
    }

    /// A request reused `tokens` of its prompt from `src` (0 tokens: it reused nothing).
    pub fn noteReuse(c: *Cache, src: Source, tokens: usize) void {
        if (tokens == 0) {
            c.misses += 1;
            return;
        }
        c.reuse_hits[@backingInt(src)] += 1;
        c.reuse_tokens[@backingInt(src)] += tokens;
    }

    /// e was restored.
    pub fn hit(c: *Cache, e: *Entry) void {
        c.hits += 1;
        e.uses += 1;
    }

    /// Keep st's state as the end of `tokens` (st.pos == tokens.len), unless held already.
    pub fn put(c: *Cache, st: *State, tokens: []const u32) !void {
        return c.putKind(st, tokens, .marked);
    }

    /// put as `kind`: periodic entries go first when room is short and are not made at all
    /// when four would not fit; a pinned one replaces the last pinned (pin).
    pub fn putKind(c: *Cache, st: *State, tokens: []const u32, kind: Kind) !void {
        std.debug.assert(st.pos == tokens.len);
        if (tokens.len < c.min_len) return;
        if (kind == .pinned and c.pin(tokens)) return;
        const periodic = kind == .periodic;
        const h = hashOf(tokens);
        c.clock += 1;
        if (c.by_key.get(.{ .hash = h, .len = tokens.len })) |e| if (std.mem.eql(u32, e.tokens, tokens)) {
            e.used = c.clock;
            return;
        };
        // weighed before the fork: a refused one costs no copy of the recurrent state
        const bytes = bytesFor(st);
        if (bytes > c.budget or (periodic and bytes * 4 > c.budget)) {
            c.rejected += 1;
            return error.TooLarge;
        }
        const e = try c.gpa.create(Entry);
        errdefer c.gpa.destroy(e);
        e.tokens = try c.gpa.dupe(u32, tokens);
        errdefer c.gpa.free(e.tokens);
        e.snap = try Snapshot.init(c.gpa, st);
        errdefer e.snap.deinit();
        try e.snap.save(st);
        e.* = .{ .tokens = e.tokens, .hash = h, .snap = e.snap, .bytes = bytesOf(&e.snap), .used = c.clock, .len = tokens.len, .kind = kind };
        std.debug.assert(e.bytes == bytes);
        try c.pages.ensureUnusedCapacity(c.gpa, @intCast(pageCount(&e.snap)));
        try c.by_key.put(c.gpa, .{ .hash = h, .len = tokens.len }, e);
        errdefer _ = c.by_key.remove(.{ .hash = h, .len = tokens.len });
        try c.entries.append(c.gpa, e);
        c.addLen(tokens.len) catch {};
        c.puts += 1;
        c.account(e, 1);
        if (kind == .pinned) _ = c.pin(tokens);
        while (c.held > c.budget and c.evict(e, true)) {} // put pressure: prune on spill
    }

    /// The entry ending exactly at the end of `tokens`, if held (marked used).
    fn find(c: *Cache, tokens: []const u32) ?*Entry {
        const e = c.by_key.get(.{ .hash = hashOf(tokens), .len = tokens.len }) orelse return null;
        if (!std.mem.eql(u32, e.tokens, tokens)) return null;
        c.clock += 1;
        e.used = c.clock;
        return e;
    }

    /// Make the entry for `tokens` the pinned one (the last pinned goes back to marked);
    /// false: none held.
    pub fn pin(c: *Cache, tokens: []const u32) bool {
        const e = c.find(tokens) orelse return false;
        for (c.entries.items) |x| if (x.kind == .pinned) {
            x.kind = .marked;
        };
        e.kind = .pinned;
        return true;
    }

    /// The pinned entry to the spill store, kept in memory (serve's stop: a restart reads it
    /// back). Saving a conversation that extends it later supersedes the file.
    pub fn spillPinned(c: *Cache) void {
        for (c.entries.items) |e| if (e.kind == .pinned) c.spillOut(e, false);
    }

    fn addLen(c: *Cache, n: usize) !void {
        const at = std.sort.lowerBound(usize, c.lens.items, n, struct {
            fn f(k: usize, x: usize) std.math.Order {
                return std.math.order(k, x);
            }
        }.f);
        if (at < c.lens.items.len and c.lens.items[at] == n) return;
        try c.lens.insert(c.gpa, at, n);
    }

    fn lenGone(c: *Cache, n: usize) void {
        for (c.entries.items) |e| if (e.len == n) return;
        if (std.mem.indexOfScalar(usize, c.lens.items, n)) |i| _ = c.lens.orderedRemove(i);
    }

    /// Drop one entry other than `keep`: never restored first (periodic ones before the
    /// marked), then least recently used; never the pinned one. A worthwhile one goes to
    /// disk on its way out. `prune` (a budget eviction under serving load, not an explicit
    /// shrink/release): its spill prunes shorter files of the same tokens, so they do
    /// not accumulate one per cadence step (serve-soak). false: nothing left to drop.
    fn evict(c: *Cache, keep: ?*Entry, prune: bool) bool {
        var at: ?usize = null;
        for (c.entries.items, 0..) |e, i| if (e != keep) {
            const r = e.rank() orelse continue;
            const b = if (at) |j| c.entries.items[j] else e;
            const br = b.rank().?;
            if (at == null or r < br or (r == br and e.used < b.used)) at = i;
        };
        c.removeAt(at orelse return false, prune);
        return true;
    }

    /// Entry `at` out: to disk if worth it, its pages and copies freed.
    fn removeAt(c: *Cache, at: usize, prune: bool) void {
        const e = c.entries.swapRemove(at);
        c.spillOut(e, prune);
        _ = c.by_key.remove(.{ .hash = e.hash, .len = e.len });
        c.account(e, -1);
        c.evictions += 1;
        const n = e.len;
        c.drop(e);
        c.lenGone(n);
    }

    /// evict, among the entries that alone hold some KV page (dropping one frees that page;
    /// pages a live state shares stay): room for a request (server/kv_share.zig). false: none.
    pub fn evictFreeing(c: *Cache) bool {
        var at: ?usize = null;
        for (c.entries.items, 0..) |e, i| {
            const r = e.rank() orelse continue;
            if (!soleHolder(&e.snap)) continue;
            const b = if (at) |j| c.entries.items[j] else e;
            const br = b.rank().?;
            if (at == null or r < br or (r == br and e.used < b.used)) at = i;
        }
        c.removeAt(at orelse return false, true); // room for a request: a routine eviction
        return true;
    }

    fn spillOut(c: *Cache, e: *Entry, prune_shorter: bool) void {
        const s = c.spill orelse return;
        if (!c.cost.reloadWins(e.len, e.bytes)) return;
        if (c.saver) |sv| {
            // off the caller's thread: clone the snapshot (KV forked, copies copied)
            // and queue it; the helper writes. A full queue drops the spill (the entry
            // still goes; a later hit re-writes it). A stopped saver refuses: that is
            // serve's stop, where no helper runs any more and the pinned spill must
            // still land, so fall through to the synchronous write below.
            if (!sv.isStopped()) {
                const queued = sv.offerSpill(&e.snap, e.tokens, e.bytes, prune_shorter);
                if (queued) c.spilled += 1;
                return;
            }
        }
        const t0 = std.Io.Timestamp.now(s.io, .awake).nanoseconds;
        const wrote = (if (prune_shorter) s.saveSpillWrote(&e.snap, e.tokens) else s.saveKeepWrote(&e.snap, e.tokens)) catch return;
        const dt: u64 = @intCast(@max(1, std.Io.Timestamp.now(s.io, .awake).nanoseconds - t0));
        if (wrote) c.cost.noteDisk(e.bytes, dt); // a touch is no disk figure
        c.spilled += 1;
    }

    /// The idle release: every entry but the pinned one goes, the worthwhile ones to disk.
    /// With a saver only as many as its queue takes now: the rest go at a later sweep
    /// (shrinkTo(0) would drop those past the queue's bound unwritten).
    pub fn releaseIdle(c: *Cache) void {
        while (c.entries.items.len > 0) {
            if (c.saver) |sv| if (sv.full()) return;
            if (!c.evict(null, false)) return; // an explicit release keeps every checkpoint
        }
    }

    /// Free memory down to `budget` bytes (the governor, lite mode, idle release), spilling
    /// what is worth reading back; the pinned entry stays.
    pub fn shrinkTo(c: *Cache, budget: usize) void {
        c.budget = budget;
        while (c.held > c.budget and c.evict(null, false)) {}
    }

    /// held: the copies plus every KV page, each once.
    fn account(c: *Cache, e: *Entry, dir: i2) void {
        const was = .{ c.copies, c.held - c.copies };
        defer {
            mem.prefix_states.resize(was[0], c.copies);
            mem.prefix_kv.resize(was[1], c.held - c.copies);
        }
        if (dir > 0) c.copies += e.snap.copy_bytes else c.copies -= e.snap.copy_bytes;
        if (dir > 0) c.held += e.snap.copy_bytes else c.held -= e.snap.copy_bytes;
        for (e.snap.layers) |l| if (l.kv) |kv| for (kv) |r| for (r.pages.items) |p| {
            const k = @intFromPtr(p);
            if (dir > 0) {
                const g = c.pages.getOrPutAssumeCapacity(k);
                if (!g.found_existing) {
                    g.value_ptr.* = .{ .n = 0, .bytes = r.pageBytes() };
                    c.held += r.pageBytes();
                }
                g.value_ptr.n += 1;
            } else if (c.pages.getPtr(k)) |g| {
                g.n -= 1;
                if (g.n == 0) {
                    c.held -= g.bytes;
                    _ = c.pages.remove(k);
                }
            }
        };
    }
};

fn pageCount(s: *const Snapshot) usize {
    var n: usize = 0;
    for (s.layers) |l| if (l.kv) |kv| for (kv) |r| {
        n += r.pages.items.len;
    };
    return n;
}

/// Whether s alone holds one of its KV pages.
fn soleHolder(s: *const Snapshot) bool {
    for (s.layers) |l| if (l.kv) |kv| for (kv) |r| for (r.pages.items) |p| {
        if (@import("../kv/pages.zig").refs(p) == 1) return true;
    };
    return false;
}

/// bytesOf a snapshot of `st`, without making it.
fn bytesFor(st: *State) usize {
    // x/streams ride in a snapshot's arena but are not counted either way: the
    // entry's bytes are asserted equal to this estimate
    var n: usize = 0;
    for (st.layers) |*ls| {
        if (ls.gdn) |g| n += std.mem.sliceAsBytes(g.s).len + std.mem.sliceAsBytes(g.hist).len;
        if (ls.attn) |*as| {
            n += std.mem.sliceAsBytes(as.tail).len;
            for (as.tables()) |r| n += r.heldBytes();
        }
        if (ls.ple) |p| n += std.mem.sliceAsBytes(p.hist).len + std.mem.sliceAsBytes(p.ring).len;
    }
    return n;
}

/// Copied state plus every KV page held (shared ones too: they stay pinned).
fn bytesOf(s: *const Snapshot) usize {
    var n = s.copy_bytes;
    for (s.layers) |l| if (l.kv) |kv| for (kv) |r| {
        n += r.heldBytes();
    };
    return n;
}

const testing = std.testing;
const testdata = @import("testdata.zig");
const model_zig = @import("model.zig");

test "prefix cache: a longest proper prefix restores; past the budget unrestored entries go first" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var m = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer m.deinit();
    var toks: [40]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % 250);
    var st = try State.init(gpa, &m);
    defer st.deinit();
    _ = try m.prefill(&st, toks[0..16], false, null);
    var c = Cache.init(gpa, std.math.maxInt(usize));
    defer c.deinit();
    c.min_len = 8;
    try c.put(&st, toks[0..16]);
    const one = c.held;
    try c.put(&st, toks[0..16]); // held already
    try testing.expectEqual(@as(u64, 1), c.puts);
    _ = try m.prefill(&st, toks[16..24], false, null);
    try c.put(&st, toks[0..24]);
    // shared KV pages count once: the second entry adds less than the first
    try testing.expect(c.held - one < one);
    try testing.expectEqual(@as(usize, 24), c.match(&toks, &.{}).?.len);
    try testing.expectEqual(@as(usize, 16), c.match(toks[0..20], &.{}).?.len);
    try testing.expect(c.match(toks[0..16], &.{}) == null); // not a proper prefix
    var other = toks;
    other[3] +%= 1;
    try testing.expect(c.match(&other, &.{}) == null);
    const img = [_]Image{.{ .start = 20, .h = 1, .w = 1, .emb = &.{}, .hash = 0 }};
    try testing.expectEqual(@as(usize, 16), c.match(&toks, &img).?.len);
    // the restored state continues as the original did
    var a = try State.init(gpa, &m);
    defer a.deinit();
    try c.match(toks[0..30], &.{}).?.snap.restore(&a);
    const want = try gpa.dupe(f32, (try m.prefill(&st, toks[24..30], true, null)).?);
    defer gpa.free(want);
    const got = (try m.prefill(&a, toks[24..30], true, null)).?;
    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4);
    // the budget: entries never restored go first (the 16 was, the 24 not), the newest stays
    c.hit(c.match(toks[0..20], &.{}).?);
    _ = try m.prefill(&st, toks[30..36], false, null);
    c.budget = c.held + (c.held - one) / 2; // no room for a third
    try c.put(&st, toks[0..36]);
    try testing.expect(c.held <= c.budget);
    try testing.expectEqual(@as(u64, 1), c.evictions);
    try testing.expectEqual(@as(usize, 36), c.match(&toks, &.{}).?.len);
    try testing.expectEqual(@as(usize, 16), c.match(toks[0..30], &.{}).?.len);
    // pinned (serve's warmed prefix): passed over by eviction, kept by shrinkTo
    try testing.expect(c.pin(toks[0..36]) and !c.pin(toks[0..35]));
    _ = try m.prefill(&st, toks[36..40], false, null);
    try c.put(&st, &toks); // over budget: the restored 16 goes, not the pinned 36
    try testing.expectEqual(@as(u64, 2), c.evictions);
    try testing.expectEqual(@as(usize, 36), c.match(toks[0..38], &.{}).?.len);
    c.shrinkTo(0);
    try testing.expectEqual(@as(usize, 1), c.entries.items.len);
    try testing.expectEqual(Kind.pinned, c.entries.items[0].kind);
}

test "ledger: the prefix cache's notes on kv and states follow held; deinit gives them back" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var m = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer m.deinit();
    var toks: [24]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % 250);
    var st = try State.init(gpa, &m);
    defer st.deinit();
    const k0 = mem.prefix_kv.get();
    const s0 = mem.prefix_states.get();
    var c = Cache.init(gpa, std.math.maxInt(usize));
    c.min_len = 8;
    _ = try m.prefill(&st, toks[0..16], false, null);
    try c.put(&st, toks[0..16]);
    _ = try m.prefill(&st, toks[16..24], false, null);
    try c.put(&st, &toks);
    try testing.expect(c.copies > 0 and c.held > c.copies);
    try testing.expectEqual(s0 + c.copies, mem.prefix_states.get());
    try testing.expectEqual(k0 + c.held - c.copies, mem.prefix_kv.get());
    c.budget = c.held - 1; // one entry goes
    c.shrinkTo(c.budget);
    try testing.expectEqual(@as(u64, 1), c.evictions);
    try testing.expectEqual(s0 + c.copies, mem.prefix_states.get());
    try testing.expectEqual(k0 + c.held - c.copies, mem.prefix_kv.get());
    c.deinit(); // the other entry, never evicted
    try testing.expectEqual(s0, mem.prefix_states.get());
    try testing.expectEqual(k0, mem.prefix_kv.get());
}

test "prefix cache: a periodic entry over a quarter of the budget is refused before any copy" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var m = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer m.deinit();
    var toks: [16]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % 250);
    var st = try State.init(gpa, &m);
    defer st.deinit();
    _ = try m.prefill(&st, &toks, false, null);
    var ref = try Snapshot.init(gpa, &st);
    defer ref.deinit();
    try ref.save(&st);
    // no allocation may happen: the refusal comes first (small RAM: past ~7K tokens)
    var none = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    var c = Cache.init(none.allocator(), bytesOf(&ref) * 3);
    defer c.deinit();
    c.min_len = 8;
    try testing.expectError(error.TooLarge, c.putKind(&st, &toks, .periodic));
    try testing.expectEqual(@as(u64, 1), c.rejected);
    try testing.expectEqual(@as(usize, 0), none.allocations);
    // a marked entry of that size fits
    c.gpa = gpa;
    try c.putKind(&st, &toks, .marked);
    try testing.expectEqual(bytesOf(&ref), c.held);
}

test "prefix cache: turn marks end the first and the leading system turns" {
    const t = 9; // <|im_start|>; 1: system, 2: user
    try testing.expectEqual([2]usize{ 4, 8 }, turnMarks(&.{ t, 1, 5, 6, t, 1, 5, 6, t, 2, 7 }, t));
    try testing.expectEqual([2]usize{ 3, 3 }, turnMarks(&.{ t, 1, 5, t, 2, 7, t, 1 }, t));
    try testing.expectEqual([2]usize{ 0, 0 }, turnMarks(&.{ 1, 5, t, 2 }, t)); // no chat
    try testing.expectEqual([2]usize{ 0, 0 }, turnMarks(&.{ t, 1, 5 }, t));
}

test {
    _ = @import("ckpt_test.zig");
}
