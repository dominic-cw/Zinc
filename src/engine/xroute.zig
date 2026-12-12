//! Decode routing on the GPU for layers with cached experts: k_route picks the experts,
//! k_xlookup finds the cached ones in a map in VRAM, and the hits run at once. The host reads
//! a flag in mapped memory: a layer whose experts are all cached sends nothing else down, one
//! with misses its x for the CPU, which writes back each miss's row. The k experts land
//! summed in routing order, as the CPU sums them (k_xland), and the host still counts every
//! use in layer order: the cache changes as it does with the CPU routing (same experts, same
//! logits, bit for bit). Only lfu: lru2 evicts mid-token, so the map would lag.
//! The host runs a layer behind: layer l + 1's segment is queued before the host takes layer
//! l's flag, and its first kernel (k_xland) waits for the host's go only if l missed.
//! Anything else that waits on the GPU drains the pending layer first.
//! ZINC_GPU_LOOP=1 (loop): nothing of a cached layer comes back. k_xloop_route gives each
//! routed expert its matrices' addresses, a hit's slot or a scratch slot that k_xloop_copy
//! fills with a miss's bytes straight from the experts file (page-locked and mapped; whole
//! lines over the bus, faster than the kernels reading it in place), and k_xloop_mv runs
//! all k. The host counts the logs after the step's last layer is queued (finish), while
//! the GPU runs on, so the fills are decided from the same counts in the same order.
//! ZINC_ROUTE_BIAS=<eps> (moe.zig): the same near-tie resident swaps on the GPU routing
//! (ad_bias in matvec.cu, against the cache map), counted in log word 18 and x.swaps.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const XCache = @import("xcache.zig").XCache;
const Moe = @import("moe.zig").Moe;
const moe = @import("moe.zig");

/// Off until measured on the real model. ZINC_XROUTE=2 (any value but 0 or 1) turns it on as
/// designed, the host a layer behind; =1 on with each flag taken at once; =0 the CPU routes.
pub var on = false;
pub var pipe = true;
/// ZINC_GPU_LOOP=1: the cached layers' misses on the GPU too, from mapped host memory; no
/// host round trip in a cached layer. Off by default.
pub var loop = false;
const copy_blocks: u32 = 64;
const stride_w = 32; // u32 words of a layer's log: ids 8 | wts 8 | hit mask | k
const none = std.math.maxInt(u32);

pub const XRoute = struct {
    gpa: std.mem.Allocator,
    layers: usize,
    experts: usize,
    ring: hal.HostRing = .{}, // flags [L] | go [L] | logs [L][stride_w]
    rows: hal.HostRing = .{}, // the CPU's rows of a layer's misses, [8][hidden]
    mirror: hal.HostRing = .{}, // the map as last uploaded, [L][E]
    fresh: bool = false, // the device map matches the mirror
    map: hal.DevPtr = 0,
    st: hal.DevPtr = 0, // misses of the last lookup
    k: [2]hal.Func = .{ null, null },
    pend: ?Pend = null, // the layer whose flag the host has not taken yet
    routed: u64 = 0, // layers routed here
    all_hit: u64 = 0, // of them, with nothing for the CPU
    swaps: u64 = 0, // ZINC_ROUTE_BIAS swaps made here (log word 18)
    // loop: the whole layer on the GPU
    kl: hal.Func = null, // k_xloop_route
    htab: hal.DevPtr = 0, // [L][E][4] u64: an expert's gate_up tiles, scales, down tiles, scales (mapped)
    mapped: []usize = &.{}, // [L] the layer's first tiles' address when htab took it, 0: not yet
    regs: std.ArrayList([2]usize) = .empty, // page ranges page-locked here, by address
    ent: hal.DevPtr = 0, // [8][4] u64 the entries' addresses | cnt u32 (16 bytes) | w [8] f32 | src [8][4] u64
    kc: hal.Func = null, // k_xloop_copy
    scratch: hal.DevPtr = 0, // [8] slots the misses are copied into
    sizes: [][4]u32 = &.{}, // [L] bytes of a layer's gate_up tiles, scales, down tiles, scales
    q: []Pend = &.{}, // the layers queued this step, in order (finish counts their logs)
    qn: usize = 0,
    misses: u64 = 0, // misses run from host memory

    pub const View = struct { ids: []const u32, wts: []const f32, mask: u32 };
    const Pend = struct { li: usize, m: *const Moe };

    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, layers: usize, experts: usize, hidden: usize) !*XRoute {
        if (experts > 1024) return error.TooManyExperts; // k_xroute's block
        const x = try gpa.create(XRoute);
        x.* = .{ .gpa = gpa, .layers = layers, .experts = experts };
        errdefer x.deinit(gpu);
        x.k = .{ try gpu.func("k_xroute"), try gpu.func("k_xland") };
        x.ring = try B.allocHostRing(layers * (2 + stride_w) * 4);
        x.mirror = try B.allocHostRing(layers * experts * 4);
        x.rows = try B.allocHostRing(8 * hidden * 4);
        x.map = try gpu.allocFor(.scratch, layers * experts);
        x.st = try gpu.allocFor(.scratch, 2); // misses | swaps (k_xroute/k_xloop_route)
        x.mapped = try gpa.alloc(usize, layers);
        @memset(x.mapped, 0);
        x.q = try gpa.alloc(Pend, layers);
        return x;
    }

    pub fn deinit(x: *XRoute, gpu: *Gpu) void {
        x.release(gpu);
        for ([_]*hal.HostRing{ &x.ring, &x.mirror, &x.rows }) |r| if (r.host_ptr != null) B.freeHostRing(r);
        for ([_]hal.DevPtr{ x.map, x.st, x.htab, x.ent, x.scratch }) |p| if (p != 0) gpu.freeDev(p);
        if (x.sizes.len != 0) x.gpa.free(x.sizes);
        x.unlock();
        x.regs.deinit(x.gpa);
        x.gpa.free(x.mapped);
        x.gpa.free(x.q);
        x.gpa.destroy(x);
    }

    fn words(x: *const XRoute) [*]volatile u32 {
        return @ptrCast(@alignCast(x.ring.host_ptr.?));
    }

    /// A layer's log word (xroute_test reads word 18, the swaps).
    pub fn logWord(x: *const XRoute, li: usize, i: usize) u32 {
        const w = x.words();
        const log: [*]volatile u32 = @volatileCast(w + 2 * x.layers + li * stride_w);
        return log[i];
    }

    /// Flags and gos to 0 (nothing may be waiting on a go).
    pub fn clear(x: *XRoute) void {
        if (x.ring.host_ptr != null) @memset(x.words()[0 .. 2 * x.layers], 0);
    }

    /// After a failed step: every go given, so no kernel waits for a host that left; then idle.
    pub fn release(x: *XRoute, gpu: *Gpu) void {
        gpu.segAbort();
        x.pend = null;
        if (x.ring.host_ptr != null) @memset(x.words()[x.layers .. 2 * x.layers], 1);
        B.syncStream(gpu.stream) catch {};
    }

    /// At the start of a step (the GPU idle): clear the flags; the cache's map goes up if
    /// it changed (fills landed, a resize).
    pub fn begin(x: *XRoute, gpu: *Gpu, xc: *const XCache) !void {
        x.clear();
        x.pend = null;
        x.qn = 0;
        const m: [*]u32 = @ptrCast(@alignCast(x.mirror.host_ptr.?));
        var changed = !x.fresh;
        for (0..x.layers * x.experts) |i| {
            const sl = xc.s.slot_of[i];
            const v = if (sl >= 0) xc.phys[@intCast(sl)] else none;
            changed = changed or m[i] != v;
            m[i] = v;
        }
        if (!changed) return;
        try gpu.segEnd();
        x.fresh = false;
        try B.upload(x.map, std.mem.sliceAsBytes(m[0 .. x.layers * x.experts]), gpu.stream);
        x.fresh = true;
    }

    /// loop: every cached layer's experts readable by the GPU where they lie (page-locked
    /// and mapped once a layer), their addresses in htab. false: not this step, the pages
    /// still moving into RAM (warm.zig, xtier). Outside any graph segment.
    pub fn mapLayers(x: *XRoute, gpu: *Gpu, xc: *const XCache, model: anytype) !bool {
        var todo = false;
        var moved = false; // experts attached again since: the old ranges go, every layer anew
        for (model.layers, 0..) |*l, li| if (cached(xc, li, l.moe.bp)) {
            const a = @intFromPtr(l.moe.bp.?.gu[0].data);
            todo = todo or x.mapped[li] != a;
            moved = moved or (x.mapped[li] != 0 and x.mapped[li] != a);
        };
        if (!todo) return true;
        if (@import("warm.zig").pinUnsafe()) return false;
        if (moved) {
            try B.syncStream(gpu.stream);
            x.unlock();
            @memset(x.mapped, 0);
        }
        if (x.kl == null) x.kl = try gpu.func("k_xloop_route");
        if (x.htab == 0) x.htab = try gpu.allocFor(.scratch, x.layers * x.experts * 8);
        if (x.ent == 0) x.ent = try gpu.allocFor(.scratch, 64 + 4 + 8 + 64);
        if (x.sizes.len == 0) x.sizes = try x.gpa.alloc([4]u32, x.layers);
        if (x.scratch == 0) {
            x.kc = try gpu.func("k_xloop_copy");
            x.scratch = try gpu.allocFor(.scratch, 8 * xc.slot_bytes / 4);
        }
        const tab = try x.gpa.alloc(u64, x.experts * 4);
        defer x.gpa.free(tab);
        for (model.layers, 0..) |*l, li| {
            if (!cached(xc, li, l.moe.bp)) continue;
            const bp = l.moe.bp.?;
            if (x.mapped[li] == @intFromPtr(bp.gu[0].data)) continue;
            if (bp.gu.len != x.experts or bp.dn.len != x.experts) return error.XLoopExperts;
            var lo: usize = std.math.maxInt(usize);
            var hi: usize = 0;
            for (bp.gu, bp.dn, 0..) |*g, *dn, e| for ([_]*const @import("bpx.zig").XMat{ g, dn }, 0..) |mt, j| {
                const t = @intFromPtr(mt.data);
                const sc = @intFromPtr(mt.scales);
                // k_xe_mv's loads: 16 bytes of tiles, 2 of scales
                if (t % 16 != 0 or sc % 2 != 0) return error.XLoopAlign;
                lo = @min(lo, @min(t, sc));
                hi = @max(hi, @max(t + mt.n_row_tiles * mt.n_groups * mt.kind.tileBytes(), sc + mt.rows * mt.n_groups * 2));
                tab[e * 4 + 2 * j] = t;
                tab[e * 4 + 2 * j + 1] = sc;
                x.sizes[li][2 * j] = @intCast(mt.n_row_tiles * mt.n_groups * mt.kind.tileBytes());
                x.sizes[li][2 * j + 1] = @intCast(mt.rows * mt.n_groups * 2);
            };
            try x.lock(lo, hi);
            try B.upload(x.htab + li * x.experts * 32, std.mem.sliceAsBytes(tab), gpu.stream);
            x.mapped[li] = @intFromPtr(bp.gu[0].data);
        }
        try B.syncStream(gpu.stream); // (tab is freed)
        return true;
    }

    /// Every range lock page-locked, unlocked.
    fn unlock(x: *XRoute) void {
        for (x.regs.items) |r| B.hostUnregister(@as([*]const u8, @ptrFromInt(r[0]))[0 .. r[1] - r[0]]);
        x.regs.clearRetainingCapacity();
    }

    /// A layer whose experts the loop reads (a cache layer, not a resident one).
    fn cached(xc: *const XCache, li: usize, bp: anytype) bool {
        const b = bp orelse return false;
        return !xc.resident(li) and b.gu.len > 0 and @import("bpx.zig").cacheable(b);
    }

    /// Page-lock and map [lo, hi) where no range of ours has: the kernels read it at the
    /// host's own addresses (unified addressing), so a matrix may span two ranges.
    fn lock(x: *XRoute, lo_: usize, hi_: usize) !void {
        const page = std.heap.pageSize();
        const lo = std.mem.alignBackward(usize, lo_, page);
        const hi = std.mem.alignForward(usize, hi_, page);
        var cur = lo;
        var i: usize = 0;
        while (cur < hi) {
            // the next range of ours at or past cur (regs sorted, disjoint)
            while (i < x.regs.items.len and x.regs.items[i][1] <= cur) i += 1;
            const end = if (i < x.regs.items.len) @min(hi, x.regs.items[i][0]) else hi;
            if (end > cur) {
                const r = @as([*]const u8, @ptrFromInt(cur))[0 .. end - cur];
                const m = B.hostMap(r) orelse return error.XLoopHostMap;
                if (m.owned) {
                    try x.regs.insert(x.gpa, i, .{ cur, end });
                    i += 1;
                }
                if (m.dev != cur) return error.XLoopNotUnified; // (a range of ours stays listed)
            }
            if (i < x.regs.items.len) cur = @max(end, x.regs.items[i][1]) else cur = hi;
        }
    }

    /// loop: route layer li and give each routed expert its matrices' addresses (ent), the
    /// log to the host.
    pub fn route(x: *XRoute, gpu: *Gpu, xc: *const XCache, li: usize, logits: hal.DevPtr, k: usize, norm: bool) !void {
        var lg = logits;
        var E: u32 = @intCast(x.experts);
        var kk: u32 = @intCast(k);
        var nm: u32 = @intFromBool(norm);
        var mp = x.map + li * x.experts * 4;
        var ht = x.htab + li * x.experts * 32;
        var pool: u64 = xc.pool;
        var stride: u64 = xc.stride;
        var o: [4]u64 = .{ xc.off[0], xc.off[1], xc.off[2], xc.off[3] };
        var ent = x.ent;
        var cnt = x.ent + 256;
        var w = x.ent + 272;
        var log = x.ring.dev_ptr + (2 * x.layers + li * stride_w) * 4;
        var fl = x.ring.dev_ptr + li * 4;
        var sc: u64 = x.scratch;
        var sb: u64 = xc.slot_bytes;
        var src = x.ent + 320;
        var be: f32 = moe.routeBiasEps();
        var swp = x.st; // one word past misses: st[0] misses, st[1] swaps (k_xloop_route)
        var p = [_]?*anyopaque{ &lg, &E, &kk, &nm, &mp, &ht, &pool, &stride, &o[0], &o[1], &o[2], &o[3], &ent, &cnt, &w, &log, &fl, &sc, &sb, &src, &be, &swp };
        try gpu.launch(x.kl, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &p);
        var dst = x.scratch;
        var n = x.sizes[li];
        var p2 = [_]?*anyopaque{ &src, &dst, &sb, &o[0], &o[1], &o[2], &o[3], &n[0], &n[1], &n[2], &n[3] };
        try gpu.launch(x.kc, .{ copy_blocks, 8, 1 }, .{ 256, 1, 1 }, 0, &p2);
    }

    /// loop, after the step's last layer is queued: each queued layer's log counted as the
    /// CPU's routing counts it (every use, then its misses offered to the cache), in layer
    /// order, before the fills are decided. The host waits for flags only: no kernel waits.
    pub fn finish(x: *XRoute, gpu: *Gpu, xc: *XCache) !void {
        defer x.qn = 0;
        for (x.q[0..x.qn]) |p| {
            const v = try x.wait(gpu, p.li);
            for (v.ids, v.wts, 0..) |e, w, i| {
                const hit = xc.lookupW(p.li, e, w) != null;
                if (hit != (v.mask >> @intCast(i) & 1 != 0)) return error.XRouteMismatch;
            }
            for (v.ids, 0..) |e, i| if (v.mask >> @intCast(i) & 1 == 0) {
                x.misses += 1;
                try xc.missed(p.li, e, p.m.bp.?);
            };
        }
    }

    /// Route layer li from its logits (k of them, norm as moe.route) and look the choice
    /// up: the hits into xc's table, the flag set. xin is the layer's MoE input; hx where
    /// its copy goes in mapped memory (n floats).
    pub fn lookup(x: *XRoute, gpu: *Gpu, xc: *const XCache, li: usize, logits: hal.DevPtr, k: usize, norm: bool, xin: hal.DevPtr, hx: hal.DevPtr, n: usize) !void {
        var lg = logits;
        var E: u32 = @intCast(x.experts);
        var kk: u32 = @intCast(k);
        var nm: u32 = @intFromBool(norm);
        var tb = xc.table;
        var w = xc.wts;
        var mp = x.map + li * x.experts * 4;
        var st = x.st;
        var log = x.ring.dev_ptr + (2 * x.layers + li * stride_w) * 4;
        var xp = xin;
        var hp = hx;
        var nn: u32 = @intCast(n);
        var fl = x.ring.dev_ptr + li * 4;
        var be: f32 = moe.routeBiasEps();
        var swp = x.st + 4; // one word past misses
        var p = [_]?*anyopaque{ &lg, &E, &kk, &nm, &mp, &tb, &w, &st, &log, &xp, &hp, &nn, &fl, &be, &swp };
        try gpu.launch(x.k[0], .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, &p);
    }

    /// Wait for layer li's flag (its segment launched): its choice and which hit.
    pub fn wait(x: *XRoute, gpu: *Gpu, li: usize) !View {
        const w = x.words();
        try B.waitFlag(&w[li], gpu.stream);
        const log: [*]const u32 = @volatileCast(w + 2 * x.layers + li * stride_w);
        const k = log[17];
        if (k > 8) return error.XRouteBadLog;
        x.routed += 1;
        x.all_hit += @intFromBool(w[li] == 1);
        x.swaps += log[18]; // word 18: this layer's route-bias swaps (0 with eps off)
        return .{ .ids = log[0..k], .wts = @ptrCast(log[8..][0..k]), .mask = log[16] };
    }

    /// Layer li's miss rows are in `rows`: its k_xland may go on.
    pub fn go(x: *XRoute, li: usize) void {
        @atomicStore(u32, @volatileCast(&x.words()[x.layers + li]), 1, .release);
    }

    /// y = layer li's k experts in routing order (its log), as the CPU sums them: the hits'
    /// outputs yk (hit order), the misses' rows from the CPU (once the host says go).
    pub fn land(x: *XRoute, gpu: *Gpu, li: usize, yk: hal.DevPtr, y: hal.DevPtr, n: usize) !void {
        var st = x.st;
        var g0 = x.ring.dev_ptr + (x.layers + li) * 4;
        var log = x.ring.dev_ptr + (2 * x.layers + li * stride_w) * 4;
        var rw = x.rows.dev_ptr;
        var g = yk;
        var yy = y;
        var nn: u32 = @intCast(n);
        var p = [_]?*anyopaque{ &st, &g0, &log, &rw, &g, &yy, &nn };
        try gpu.launch(x.k[1], .{ @intCast((n + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
};

/// One cached layer's routed experts (devstep: router logits in d.xl[H..], xs the int8 x):
/// route, look up, run the shared expert and the hits (unsummed); the segment goes, then
/// the host takes the previous pending layer (or this one, without pipe). The sum lands in
/// d.y first thing in the next segment.
pub fn layer(d: anytype, c: anytype, st: anytype, r: *XRoute, li: usize, m: *const Moe) !void {
    const gpu = d.gpu;
    const xc = d.xc.?;
    const H = c.hidden_size;
    if (loop) return loopLayer(d, c, r, li, m);
    try r.lookup(gpu, xc, li, d.xl + H * 4, c.top_k, c.norm_topk_prob, d.xl, d.pinned[0].dev_ptr, H);
    try d.shared(c, m, false);
    // x as the CPU's experts quantize it (rotated: R x)
    var xin = try xc.quantIn(d.xl);
    if (m.bp.?.rot) |ro| {
        try xc.rot.?.x(d.xl, ro.gu_seed);
        xc.rot_seed = ro.dn_seed;
        xin = .{ xc.rot.?.xq, xc.rot.?.xs };
    }
    xc.setLayer(m.bp.?);
    xc.note(li, c.top_k); // the routed path skips the host's note()
    try xc.hitsRow(xc.pool, xc.table, xin[0], xin[1], xc.yk);
    try gpu.segEnd();
    try drain(d, c, st, r);
    r.pend = .{ .li = li, .m = m };
    if (!pipe) try drain(d, c, st, r);
    try r.land(gpu, li, xc.yk, d.y, H);
}

/// loop's layer: route, the shared expert, all k experts from where they lie, summed in d.y;
/// the layer queued for finish. Nothing comes back, nothing waits.
fn loopLayer(d: anytype, c: anytype, r: *XRoute, li: usize, m: *const Moe) !void {
    const xc = d.xc.?;
    const H = c.hidden_size;
    try r.route(d.gpu, xc, li, d.xl + H * 4, c.top_k, c.norm_topk_prob);
    try d.shared(c, m, false);
    // x as the CPU's experts quantize it (rotated: R x)
    var xin = try xc.quantIn(d.xl);
    if (m.bp.?.rot) |ro| {
        try xc.rot.?.x(d.xl, ro.gu_seed);
        xc.rot_seed = ro.dn_seed;
        xin = .{ xc.rot.?.xq, xc.rot.?.xs };
    }
    xc.setLayer(m.bp.?);
    xc.note(li, c.top_k);
    try xc.runEntries(r.ent, r.ent + 256, r.ent + 272, xin[0], xin[1], d.y);
    r.q[r.qn] = .{ .li = li, .m = m };
    r.qn += 1;
}

/// The pending layer's host part: its flag, every use counted as the CPU's routing counts
/// it, the misses run here and its go given. Before anything that waits on the GPU.
pub fn drain(d: anytype, c: anytype, st: anytype, r: *XRoute) !void {
    const p = r.pend orelse return;
    r.pend = null;
    try d.gpu.segEnd(); // the segment that waits for its go
    const xc = d.xc.?;
    const H = c.hidden_size;
    const tw = Gpu.now();
    const v = try r.wait(d.gpu, p.li);
    st.step_prof.wait += Gpu.now() - tw;
    var cs: [8]u32 = undefined;
    var nc: usize = 0;
    for (v.ids, v.wts, 0..) |e, w, i| {
        const hit = xc.lookupW(p.li, e, w) != null;
        if (hit != (v.mask >> @intCast(i) & 1 != 0)) return error.XRouteMismatch;
        if (hit) continue;
        cs[nc] = e;
        nc += 1;
    }
    if (nc > 0) {
        const t0 = Gpu.now();
        const rows = @import("moe.zig").expertRows(c, st, p.m, d.host_xl[0..H], cs[0..nc]);
        @memcpy(@as([*]f32, @ptrCast(@alignCast(r.rows.host_ptr.?)))[0..rows.len], rows);
        st.step_prof.moe += Gpu.now() - t0;
        r.go(p.li);
        for (cs[0..nc]) |e| try xc.missed(p.li, e, p.m.bp.?);
    }
}
