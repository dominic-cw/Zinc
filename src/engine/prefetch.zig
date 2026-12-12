//! Routed-expert prefetch for the GPU-trunk decode. While the GPU runs layer L+1's mixer the
//! CPU waits; helper threads predict L+1's experts from layer L's MoE input (router L+1
//! times x_L, both on the host) and read their bitplane bytes into the caches, so the
//! expert run finds them in L3. Layer 0 gets the last token's layer-0 experts. Reads only:
//! results never change. ZINC_PREFETCH=1 turns it on (ZINC_PF_THREADS, ZINC_PF_MODE=load|
//! hint|advise, ZINC_PF_MIN: % hit rate under which it pauses); with a partial RAM tier
//! (xtier.current) it turns itself on in advise mode (fadvise WILLNEED of the predicted
//! ranges: the SSD tier, docs/38). ZINC_ROUTE_PREDICT=1 prints, at exit, how well the
//! prediction and the last token's experts matched (route_stats.zig).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const prio = @import("../gov/prio.zig");
const bpx = @import("bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const mat = @import("mat.zig");
const Mat = mat.Mat;
const math = @import("math.zig");
const rs = @import("route_stats.zig");
const topo = @import("../gov/topo.zig");

pub const max_k = 16; // predicted experts kept (top-16 recall is logged)
const max_e = 1024;
const max_h = 8192;
const unit = 16 << 10; // bytes a helper claims at a time (a cancel waits for at most one)
const max_ranges = 4 * max_k;
const window = 32; // tokens between hit-rate checks
const probe = 16; // paused: predict one token in this many

pub const Mode = enum { load, hint, advise };

/// threads 0: predict on the caller, touch nothing (stats only).
pub const Opts = struct { threads: usize = 3, mode: Mode = .load, min_pct: u32 = 50, stats: bool = false };

/// The byte ranges of a layer's experts `sel`: gate_up planes and scales, down data and scales.
pub fn ranges(l: bpx.Layer, sel: []const u32, out: [][]const u8) usize {
    for (sel, 0..) |e, i| {
        const g = &l.gu[e];
        const d = &l.dn[e];
        const gt = g.n_row_tiles * g.n_groups;
        const dt = d.n_row_tiles * d.n_groups;
        out[4 * i ..][0..4].* = .{
            g.data[0 .. gt * g.kind.tileBytes()],
            std.mem.sliceAsBytes(g.scales[0 .. gt * 8]),
            d.data[0 .. dt * d.kind.tileBytes()],
            std.mem.sliceAsBytes(d.scales[0 .. dt * 8]),
        };
    }
    return 4 * sel.len;
}

/// Read b into the caches: one load (or prefetcht2 hint) a 64-byte line.
pub fn touch(b: []const u8, mode: Mode) u64 {
    var s: u64 = 0;
    var i: usize = 0;
    switch (mode) {
        .load => while (i < b.len) : (i += 64) {
            s +%= @as(*const volatile u8, &b[i]).*;
        },
        .hint => while (i < b.len) : (i += 64) @prefetch(b.ptr + i, .{ .locality = 1 }),
        .advise => {}, // whole ranges are advised at publish (see Ahead.publish)
    }
    return s;
}

/// The top out.len experts of router times x, best first.
pub fn predict(router: Mat, x: []const f32, logits: []f32, out: []u32) void {
    if (router.enc == .bf16 and router.cols % 32 == 0) {
        const w: [*]align(1) const u16 = @ptrCast(router.data.ptr);
        for (logits, 0..) |*l, r| l.* = dotBf16(w + r * router.cols, x);
    } else mat.matvec(router, x, logits);
    math.selectTopK(logits, out);
    std.mem.sort(u32, out, logits, struct {
        fn f(l: []f32, a: u32, b: u32) bool {
            return l[a] > l[b] or (l[a] == l[b] and a < b);
        }
    }.f);
}

const U32 = std.atomic.Value(u32);
const Skip = [max_e / 64]u64;

pub const Ahead = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    o: Opts,
    layers: []bpx.Layer,
    routers: []Mat, // owned copies of every router (layer 0 included): the threads read these, never the model's
    k: usize,
    // main -> leader (futexes: post for jobs, ev for gen and rel changes)
    gen: U32 = .init(0), // bumped at each layer's handoff: cancels the touching in flight
    rel: U32 = .init(0), // gen whose experts ran: its prediction may be touched
    post: U32 = .init(0),
    ev: U32 = .init(0),
    lock: std.atomic.Value(bool) = .init(false), // job_*, x
    x: []f32,
    job: struct { gen: u32 = 0, li: usize = 0, n: usize = 0, touch: bool = false, set: [max_k]u32 = undefined, skip: Skip = undefined } = .{},
    // leader -> main
    pred: []u32, // [L][max_k]
    tag: []U32, // [L] gen of the job that wrote pred
    logits: []f32, // the leader's
    // leader -> touchers: tseq is the job being touched, 0 while rg is rewritten
    tseq: U32 = .init(0),
    active: U32 = .init(0),
    rg: [max_ranges][]const u8 = undefined,
    first: [max_ranges + 1]usize = undefined, // units before each range
    n_rg: usize = 0,
    next: std.atomic.Value(usize) = .init(0),
    left: std.atomic.Value(usize) = .init(0),
    done: U32 = .init(0), // gen whose touching finished
    stop: std.atomic.Value(bool) = .init(false),
    threads: [8]std.Thread = undefined,
    n_threads: usize = 0,
    sink: std.atomic.Value(u64) = .init(0),
    // main only
    asked: []u32, // [L] gen of the job posted for the layer
    cached: ?[]const i32 = null, // [L][E] VRAM cache slot or -1 (xcache.slot_of): not read ahead
    hot: ?[]const bool = null, // [L][E] xtier.hot: in anonymous RAM, advise mode skips them
    paused: u64 = 0, // tokens not read ahead
    st: []rs.Layer,
    prev: []u32, // [L][max_k] last token's experts
    prev_n: []usize,
    main_logits: []f32,
    tokens: u64 = 0,
    on: bool = true, // touching (off while the hit rate is low)
    win_hit: u64 = 0,
    win_all: u64 = 0,

    pub fn create(gpa: std.mem.Allocator, io: std.Io, layers: []const bpx.Layer, routers: []const Mat, k: usize, hidden: usize, o: Opts) !*Ahead {
        std.debug.assert(k <= max_k and hidden <= max_h and layers.len >= 2);
        const L = layers.len;
        const a = try gpa.create(Ahead);
        a.* = .{ .gpa = gpa, .io = io, .o = o, .k = k, .layers = &.{}, .routers = &.{}, .x = &.{}, .pred = &.{}, .tag = &.{}, .logits = &.{}, .asked = &.{}, .st = &.{}, .prev = &.{}, .prev_n = &.{}, .main_logits = &.{} };
        errdefer a.free(); // what is allocated so far: the rest is empty
        a.layers = try gpa.dupe(bpx.Layer, layers);
        a.routers = try gpa.alloc(Mat, routers.len);
        for (a.routers, routers) |*d, r| {
            std.debug.assert(r.rows <= max_e);
            d.* = r;
            d.data = &.{};
        }
        if (routers.len > 0) for (a.routers, routers) |*d, r| {
            d.data = try gpa.dupe(u8, r.data);
        };
        a.x = try gpa.alloc(f32, hidden);
        a.pred = try gpa.alloc(u32, L * max_k);
        a.tag = try gpa.alloc(U32, L);
        a.logits = try gpa.alloc(f32, max_e);
        a.asked = try gpa.alloc(u32, L);
        a.st = try gpa.alloc(rs.Layer, L);
        a.prev = try gpa.alloc(u32, L * max_k);
        a.prev_n = try gpa.alloc(usize, L);
        a.main_logits = try gpa.alloc(f32, max_e);
        @memset(a.tag, .init(0));
        @memset(a.asked, 0);
        @memset(a.st, .{});
        @memset(a.prev_n, 0);
        if (o.threads > 0) {
            a.threads[0] = try std.Thread.spawn(.{}, leader, .{a});
            a.n_threads = 1;
            // advise reads whole ranges at publish: touchers would only walk the units
            for (1..if (o.mode == .advise) 1 else @min(o.threads, a.threads.len)) |i| {
                a.threads[i] = std.Thread.spawn(.{}, toucher, .{a}) catch break;
                a.n_threads += 1;
            }
        }
        return a;
    }

    /// Stop and join every thread. Call before freeing or moving anything the threads read:
    /// the model's expert bytes (the layer copies here only point into them).
    pub fn destroy(a: *Ahead) void {
        a.stop.store(true, .seq_cst);
        for ([_]*U32{ &a.post, &a.ev, &a.tseq }) |w| {
            _ = w.fetchAdd(1, .seq_cst);
            a.io.futexWake(u32, &w.raw, std.math.maxInt(u32));
        }
        for (a.threads[0..a.n_threads]) |t| t.join();
        if (a.o.stats) rs.print(a.st, a.k);
        if (a.o.threads > 0 and a.tokens > 0) std.debug.print("expert prefetch: {d} of {d} tokens paused (under {d}% hits)\n", .{ a.paused, a.tokens, a.o.min_pct });
        a.free();
    }

    fn free(a: *Ahead) void {
        for (a.routers) |r| a.gpa.free(r.data); // every router here is a copy made in create
        inline for (.{ "layers", "routers", "x", "pred", "tag", "logits", "asked", "st", "prev", "prev_n", "main_logits" }) |f| a.gpa.free(@field(a, f));
        a.gpa.destroy(a);
    }

    fn bump(a: *Ahead) void {
        _ = a.ev.fetchAdd(1, .seq_cst);
        a.io.futexWake(u32, &a.ev.raw, 1);
    }

    /// Layer li's experts `sel` are known and its MoE input x is on the host: score li's
    /// prediction, cancel its prefetch, and ask for the next layer's (`given`, else
    /// predicted from x; layer 0 gets this token's layer 0).
    pub fn handoff(a: *Ahead, li: usize, x: ?[]const f32, given: ?[]const u32, sel: []const u32) void {
        const g = a.cancel();
        if (li == 0) a.token();
        a.score(li, sel);
        if (!(a.on or a.o.stats or a.tokens % probe == 0)) return;
        const t = (li + 1) % a.layers.len;
        const set = given orelse if (t == 0) a.prev[0..a.prev_n[0]] else null;
        if (set) |s| if (s.len == 0) return; // nothing to read ahead (layer 0 resident on the first token)
        if (set == null and (x == null or a.routers.len <= t)) return;
        if (a.o.threads == 0) { // stats only: predict here
            const pr = a.pred[t * max_k ..][0..max_k];
            if (set) |s| copySet(pr, s) else predictAll(a.routers[t], x.?, a.main_logits, pr);
            a.tag[t].store(g, .monotonic);
        } else if (a.lock.cmpxchgStrong(false, true, .acquire, .monotonic) != null) return; // being read
        a.asked[t] = g;
        a.st[t].posted += 1;
        if (a.o.threads == 0) return;
        a.job.gen = g;
        a.job.li = t;
        a.job.touch = a.on;
        a.job.n = if (set) |s| s.len else 0;
        a.job.skip = @splat(0);
        const E = a.layers[0].gu.len;
        if (a.cached) |cs| for (cs[t * E ..][0..E], 0..) |slot, e| {
            if (slot >= 0) a.job.skip[e / 64] |= @as(u64, 1) << @intCast(e % 64);
        };
        // RAM-tier experts are anonymous copies (warm.moveChunk dropped their file pages):
        // WILLNEED would read them from the SSD again for nothing. Load mode still reads them.
        if (a.o.mode == .advise) if (a.hot) |h| for (h[t * E ..][0..E], 0..) |*b, e| {
            if (@atomicLoad(bool, b, .monotonic)) a.job.skip[e / 64] |= @as(u64, 1) << @intCast(e % 64);
        };
        if (set) |s| @memcpy(a.job.set[0..s.len], s) else @memcpy(a.x, x.?);
        a.lock.store(false, .release);
        a.post.store(g, .release);
        a.io.futexWake(u32, &a.post.raw, 1);
    }

    /// Stop the touching in flight; the new gen.
    pub fn cancel(a: *Ahead) u32 {
        const g = a.gen.fetchAdd(1, .seq_cst) + 1;
        a.bump();
        return g;
    }

    /// Layer li's experts ran: the predicted ones may be read now.
    pub fn release(a: *Ahead) void {
        a.rel.store(a.gen.load(.monotonic), .release);
        a.bump();
    }

    fn score(a: *Ahead, li: usize, sel: []const u32) void {
        std.debug.assert(sel.len <= max_k);
        const s = &a.st[li];
        s.actual += sel.len;
        const prev = a.prev[li * max_k ..][0..max_k];
        if (a.prev_n[li] > 0) {
            s.reuse += rs.overlap(sel, prev[0..a.prev_n[li]]);
            s.reuse_n += sel.len;
        }
        @memcpy(prev[0..sel.len], sel);
        a.prev_n[li] = sel.len;
        const g = a.asked[li];
        if (g == 0) return;
        a.asked[li] = 0;
        a.win_all += sel.len;
        if (a.tag[li].load(.acquire) != g) {
            s.late += 1;
            return;
        }
        if (a.done.load(.acquire) == g) s.done += 1;
        const pr = a.pred[li * max_k ..][0..max_k];
        const h = rs.overlap(sel, pr[0..a.k]);
        s.scored += sel.len;
        s.hit8 += h;
        s.hit16 += rs.overlap(sel, pr);
        a.win_hit += h;
    }

    /// A new token: every `window` tokens, touch only while enough predictions hit.
    fn token(a: *Ahead) void {
        a.tokens += 1;
        a.paused += @intFromBool(!a.on);
        if (a.tokens % window != 0 or a.win_all == 0) return;
        a.on = a.win_hit * 100 >= a.win_all * a.o.min_pct;
        a.win_hit = 0;
        a.win_all = 0;
    }

    fn leader(a: *Ahead) void {
        _ = prio.set(.helper);
        var seen: u32 = 0;
        var x: [max_h]f32 = undefined;
        while (true) {
            var p = a.post.load(.acquire);
            while (p == seen and !a.stop.load(.acquire)) {
                a.io.futexWaitUncancelable(u32, &a.post.raw, p);
                p = a.post.load(.acquire);
            }
            if (a.stop.load(.acquire)) return;
            seen = p;
            while (a.lock.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
            const j = a.job;
            if (j.n == 0) @memcpy(x[0..a.x.len], a.x);
            a.lock.store(false, .release);
            if (a.gen.load(.acquire) != j.gen) continue; // stale
            const pr = a.pred[j.li * max_k ..][0..max_k];
            if (j.n > 0) copySet(pr, j.set[0..j.n]) else predictAll(a.routers[j.li], x[0..a.x.len], a.logits, pr);
            a.tag[j.li].store(j.gen, .release);
            if (!j.touch or !(a.o.mode == .advise or a.waitRelease(j.gen))) continue;
            var go: [max_k]u32 = undefined; // the top k, less experts the GPU runs
            var n: usize = 0;
            for (pr[0..a.k]) |e| if (e < max_e and j.skip[e / 64] >> @intCast(e % 64) & 1 == 0) {
                go[n] = e;
                n += 1;
            };
            a.publish(j.gen, j.li, go[0..n]);
            if (a.o.mode == .advise) a.done.store(j.gen, .release) else a.work(j.gen); // advised in publish
        }
    }

    /// Wait until job g's layer has run its experts; false if the job went stale first.
    fn waitRelease(a: *Ahead, g: u32) bool {
        while (true) {
            const e = a.ev.load(.acquire);
            if (a.gen.load(.acquire) != g or a.stop.load(.acquire)) return false;
            if (a.rel.load(.acquire) == g) return true;
            a.io.futexWaitUncancelable(u32, &a.ev.raw, e);
        }
    }

    fn publish(a: *Ahead, g: u32, li: usize, sel: []const u32) void {
        a.tseq.store(0, .seq_cst);
        while (a.active.load(.seq_cst) != 0) std.atomic.spinLoopHint();
        a.n_rg = ranges(a.layers[li], sel, &a.rg);
        if (a.o.mode == .advise) for (a.rg[0..a.n_rg]) |r| (advise_hook orelse &@import("filemap.zig").advise)(r); // SSD tier: the kernel reads them in parallel while this layer runs (docs/38)
        a.first[0] = 0;
        for (a.rg[0..a.n_rg], 0..) |r, i| a.first[i + 1] = a.first[i] + (r.len + unit - 1) / unit;
        a.next.store(0, .monotonic);
        a.left.store(a.first[a.n_rg], .monotonic);
        a.tseq.store(g, .seq_cst);
        a.io.futexWake(u32, &a.tseq.raw, std.math.maxInt(u32));
    }

    fn work(a: *Ahead, g: u32) void {
        var s: u64 = 0;
        const n = a.first[a.n_rg];
        while (a.gen.load(.monotonic) == g) {
            const u = a.next.fetchAdd(1, .monotonic);
            if (u >= n) break;
            var i: usize = 0;
            while (a.first[i + 1] <= u) i += 1;
            const r = a.rg[i];
            const at = (u - a.first[i]) * unit;
            s +%= touch(r[at..@min(r.len, at + unit)], a.o.mode);
            if (a.left.fetchSub(1, .acq_rel) == 1) a.done.store(g, .release);
        }
        _ = a.sink.fetchAdd(s, .monotonic);
    }

    fn toucher(a: *Ahead) void {
        _ = prio.set(.helper);
        var seen: u32 = 0;
        while (!a.stop.load(.acquire)) {
            const t = a.tseq.load(.seq_cst);
            if (t == 0 or t == seen) {
                a.io.futexWaitUncancelable(u32, &a.tseq.raw, t);
                continue;
            }
            _ = a.active.fetchAdd(1, .seq_cst);
            if (a.tseq.load(.seq_cst) == t and !a.stop.load(.acquire)) {
                seen = t;
                a.work(t);
            }
            _ = a.active.fetchSub(1, .seq_cst);
        }
    }
};

/// A bf16 row times x, 32 at a time (~5x mat.matvec here: 25 us for 256 x 2048, cold).
fn dotBf16(w: [*]align(1) const u16, x: []const f32) f32 {
    const V = @Vector(16, f32);
    var a0: V = @splat(0);
    var a1: V = @splat(0);
    var i: usize = 0;
    while (i < x.len) : (i += 32) {
        const v0: @Vector(16, u32) = @as(@Vector(16, u16), w[i..][0..16].*);
        const v1: @Vector(16, u32) = @as(@Vector(16, u16), w[i + 16 ..][0..16].*);
        a0 += @as(V, @bitCast(v0 << @splat(16))) * @as(V, x[i..][0..16].*);
        a1 += @as(V, @bitCast(v1 << @splat(16))) * @as(V, x[i + 16 ..][0..16].*);
    }
    return @reduce(.Add, a0 + a1);
}

/// predict into all of pr (no expert past the router's count).
fn predictAll(router: Mat, x: []const f32, logits: []f32, pr: []u32) void {
    if (router.data.len < router.rows * router.rowBytes()) { // a router this prefetcher does not own: predict nothing
        @memset(pr, std.math.maxInt(u32));
        return;
    }
    const n = @min(pr.len, router.rows);
    predict(router, x, logits[0..router.rows], pr[0..n]);
    @memset(pr[n..], std.math.maxInt(u32));
}

fn copySet(pr: []u32, s: []const u32) void {
    @memcpy(pr[0..s.len], s);
    @memset(pr[s.len..], std.math.maxInt(u32));
}

/// The default with no ZINC_PREFETCH set (ZINC_PREFETCH=0/ZINC_PREFETCH_OFF turn every
/// mode off, in Slot.get). Kept modes: 1. a partial RAM tier: advise (docs/38: the SSD tail
/// is on the critical path, no core gate); 2. fully resident experts on 8+ physical cores:
/// load, the layer-ahead prefetcher (measured on a 9700X + 3070 Ti, release, gate prompts:
/// code 72.7 -> 79.3 tok/s, prose 79.2 -> 82.6, identical text). `phys` is a physical-core
/// count (0 = unknown: see physicalCores); `resident=false` is file-mapped experts (and the
/// no-tier gen/bench/eval case): never load mode, since touching mapped pages is disk reads.
pub fn defaultOpts(partial: bool, resident: bool, phys: usize, off: bool) ?Opts {
    if (off) return null;
    if (partial) return Opts{ .mode = .advise };
    if (resident and phys >= 8) return Opts{};
    return null;
}

/// Physical cores through the repo's one topology counter (gov/topo.cores: Linux sysfs,
/// Windows GetLogicalProcessorInformationEx). 0 = unknown (macOS has no topo.cores, or no
/// sysfs): Slot.get falls back to sys/os.defaultThreads() (perflevel0 physical CPUs on
/// macOS, logical/2 elsewhere), still a physical-core estimate, never the logical count.
pub fn physicalCores(io: std.Io) usize {
    var cs: [topo.max_cpus]topo.Mask = undefined;
    return topo.cores(io, &cs);
}

/// Test seam (like `force`): pins the physical-core count Slot.get sees, whatever the host.
pub var phys_override: ?usize = null;

/// Options from the environment, null when neither variable is set.
pub fn envOpts() ?Opts {
    const on = flag("ZINC_PREFETCH");
    const stats = flag("ZINC_ROUTE_PREDICT");
    if (!on and !stats) return null;
    var o: Opts = .{ .stats = stats, .threads = if (on) num("ZINC_PF_THREADS") orelse 3 else 0 };
    o.min_pct = @intCast(num("ZINC_PF_MIN") orelse o.min_pct);
    if (libc.getenv("ZINC_PF_MODE")) |v| o.mode = if (std.mem.eql(u8, std.mem.span(v), "hint")) .hint else if (std.mem.eql(u8, std.mem.span(v), "advise")) .advise else .load;
    return o;
}

fn flag(name: [*:0]const u8) bool {
    const v = libc.getenv(name) orelse return false;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

fn flag_is(name: [*:0]const u8, want: []const u8) bool {
    const v = std.c.getenv(name) orelse return false;
    return std.mem.eql(u8, std.mem.span(v), want);
}

fn num(name: [*:0]const u8) ?usize {
    const v = libc.getenv(name) orelse return null;
    return std.fmt.parseInt(usize, std.mem.span(v), 10) catch null;
}

/// Dev's prefetcher, made at the first step that can use it (bitplane experts, a pool).
pub const Slot = struct {
    a: ?*Ahead = null,
    tried: bool = false,

    pub fn get(s: *Slot, gpa: std.mem.Allocator, model: *const Model, st: *const State, xc: ?*const XCache) ?*Ahead {
        if (s.tried) { // the cache may have been freed and replaced since (mtp_x, tests): refresh, never dangle
            if (s.a) |a| {
                a.cached = if (xc) |x| x.s.slot_of else null;
                a.hot = tierHot(model);
            }
            if (st.bf16_experts) return null;
            return s.a;
        }
        if (st.bf16_experts) return null;
        s.tried = true;
        // Anti-regret (docs/38): with a partial RAM tier the SSD tail is on the critical
        // path, so the layer-ahead prefetch turns itself on in advise mode when no
        // ZINC_PREFETCH/ZINC_ROUTE_PREDICT is set. Otherwise (no tier, or a whole-copy tier)
        // load mode turns on only for fully resident experts on 8+ physical cores: mapped
        // experts would make its touches disk reads, and 3 helper threads on fewer physical
        // cores steal from decode. ZINC_PREFETCH=0 still turns it off (including an explicit
        // =1 request being replaced by =0); force, used by tests, wins over the environment.
        const tier = @import("xtier.zig").current;
        const partial = if (tier) |t| t.budget.load(.acquire) < t.total else false;
        // Resident: a whole-copy tier (budget >= total, all_hot copy), or warm.fully_resident
        // (load.zig: experts_mode ram/locked/cgroup). No tier + not resident = file-mapped.
        const resident = if (tier) |t| t.budget.load(.acquire) >= t.total else @import("warm.zig").fully_resident;
        const pool = st.pool orelse return skip("no thread pool");
        const phys = phys_override orelse blk: {
            const n = physicalCores(pool.io);
            break :blk if (n > 0) n else @import("../sys/os.zig").defaultThreads();
        };
        const o = force orelse blk: {
            if (flag_is("ZINC_PREFETCH", "0")) return null; // the documented off switch, even with a tier
            // GPU routing / the GPU loop are a different strategy for the same misses: an automatic
            // prefetcher would silently replace an explicit choice of theirs (only ZINC_PREFETCH=1 combines them)
            const xr = @import("xroute.zig");
            break :blk envOpts() orelse defaultOpts(partial, resident, phys, flag("ZINC_PREFETCH_OFF") or xr.on or xr.loop) orelse return null;
        };
        const c = &model.cfg;
        const L = model.layers.len;
        if (L < 2) return null; // (an MTP head)
        if (model.layers[0].moe.bp == null) return skip("no bitplane experts file");
        if (c.top_k > max_k or c.num_experts > max_e or c.hidden_size > max_h) return skip("model too wide");
        const ls = gpa.alloc(bpx.Layer, L) catch return null;
        defer gpa.free(ls);
        const rt = gpa.alloc(Mat, L) catch return null;
        defer gpa.free(rt);
        for (model.layers, ls, rt) |*l, *b, *r| {
            b.* = l.moe.bp orelse return null;
            r.* = l.moe.router;
        }
        s.a = Ahead.create(gpa, pool.io, ls, rt, c.top_k, c.hidden_size, o) catch null;
        const a = s.a orelse return skip("out of memory");
        made += 1;
        if (xc) |x| a.cached = x.s.slot_of;
        a.hot = tierHot(model);
        return a;
    }

    /// The expert cache behind `cached` is about to be freed or replaced: stop reading it.
    /// Call before freeing it (the next get() re-reads the new one).
    pub fn detach(s: *Slot) void {
        if (s.a) |a| a.cached = null;
    }

    pub fn deinit(s: *Slot) void {
        if (s.a) |a| a.destroy();
        s.* = .{};
    }
};

/// The RAM tier's hot bits, if the tier (a global) holds this model's experts.
fn tierHot(model: *const Model) ?[]const bool {
    const t = @import("xtier.zig").current orelse return null;
    const b = model.layers[0].moe.bp orelse return null;
    if (t.layers.len != model.layers.len or t.hot.len != t.layers.len * b.gu.len or t.layers[0].gu.ptr != b.gu.ptr) return null;
    return t.hot;
}

/// Tests: options in place of the environment's.
pub var force: ?Opts = null;
pub var advise_hook: ?*const fn ([]const u8) void = null; // tests: in place of filemap.advise
pub var made: usize = 0; // prefetchers made (tests)
fn skip(why: []const u8) ?*Ahead {
    std.debug.print("expert prefetch off: {s}\n", .{why});
    return null;
}

const Model = @import("model.zig").Model;
const XCache = @import("xcache.zig").XCache;
const State = @import("state.zig").State;

test "prefetch defaults: advise on a partial tier, layer-ahead load only for resident experts on 8+ physical cores" {
    // kept: partial tier -> advise, any cores, any residency (docs/38 anti-regret)
    try std.testing.expectEqual(Mode.advise, defaultOpts(true, false, 4, false).?.mode);
    try std.testing.expectEqual(Mode.advise, defaultOpts(true, true, 16, false).?.mode);
    // (a) mapped experts: never load mode automatically, whatever the cores
    try std.testing.expect(defaultOpts(false, false, 16, false) == null);
    try std.testing.expect(defaultOpts(false, false, 0, false) == null);
    // (b) 4 physical cores (8 logical): off even when resident
    try std.testing.expect(defaultOpts(false, true, 4, false) == null);
    try std.testing.expect(defaultOpts(false, true, 7, false) == null);
    // (c) resident on 8+ physical cores: on, load mode, 3 threads
    try std.testing.expectEqual(Mode.load, defaultOpts(false, true, 8, false).?.mode);
    try std.testing.expectEqual(@as(usize, 3), defaultOpts(false, true, 16, false).?.threads);
    // (e) unknown physical count (0, the macOS/no-sysfs path before the fallback): off
    try std.testing.expect(defaultOpts(false, true, 0, false) == null);
    // the off switch beats every mode
    try std.testing.expect(defaultOpts(true, false, 4, true) == null);
    try std.testing.expect(defaultOpts(false, true, 16, true) == null);
}
