//! VRAM expert cache. Routing is concentrated (the busiest 10% of a layer's experts take about
//! half its choices), so a few percent of the experts in VRAM serve much of the expert work on
//! the GPU while the CPU runs the rest. Each layer owns a fixed number of slots (docs/01 D24);
//! xslots.zig picks what they hold. A slot holds an expert as the file stores it (8x128 tiles
//! and f16 scales, BP2/BP3/Q4: bpx.cacheable), so a fill is a copy; the kernels (xexact.cuh)
//! decode the tiles and give the CPU's bits.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const bpx = @import("bpx.zig");
const xrot = @import("xrot.zig");
const xslots = @import("xslots.zig");
const xshares = @import("xshares.zig");
const xslab = @import("xslab.zig");
const mem = @import("../mem/mem.zig");

const Ptr = hal.DevPtr;
pub const max_hits = 8;
/// Rows table/wts are sized for once, at init: a round's first reserveRows used to
/// free and realloc them, moving the pointers every plain-step graph segment had
/// hashed in - the next plain step re-recorded them all (80 on the 40-layer rig).
pub const max_route_rows = 66; // the widest round (spec_sel.max_rows)
/// Slab size of the slot pool (xslab.zig) and a slot stride other than slot_bytes (tests: a
/// slab a rank of slots on the tiny model).
pub var slab_bytes: usize = 64 << 20;
pub var slot_stride: ?usize = null;
/// Tests: that setQuotas copy (of the moved entries) fails.
pub var fail_copy: ?usize = null;
/// Make a cache with no slots rather than none (serve, when xadapt may grow it).
pub var keep_empty = false;
/// ZINC_ROUTE_ROWS=0: a round routes a row a launch, as before (A/B); tests set it.
pub var route_rows_on: ?bool = null;

pub fn rowsBatched() bool {
    if (route_rows_on == null) route_rows_on = if (std.c.getenv("ZINC_ROUTE_ROWS")) |v| v[0] != '0' else true;
    return route_rows_on.?;
}

/// ZINC_XCACHE_POLICY (lfu, lru2), ZINC_XCACHE_FILLS (a token), ZINC_XCACHE_HALF (tokens),
/// ZINC_XCACHE_WEIGHTED=1 (lfu counts router weight, not uses), ZINC_XCACHE_STRATA=N (Strata's
/// batched swaps, N fills a round), ZINC_XCACHE_REBAL=N (per-layer quotas every N tokens).
/// lru2 is the old cache exactly: 2 fills a token unless ZINC_XCACHE_FILLS says otherwise.
/// A chain of launches to run beside a multi-row experts call (Vulkan overlap): step i goes
/// in right after its launch i, without a barrier, so it may run alongside it. Step i may
/// read only what steps < i wrote, and nothing the routed launch i touches. The caller
/// runs what is left (finish) after the routed experts.
pub const Side = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, i: usize) anyerror!void,
    n: usize,
    done: usize = 0,

    fn after(sd: *Side, gpu: *Gpu) !void {
        if (sd.done >= sd.n) return;
        gpu.noBarrier();
        try sd.f(sd.ctx, sd.done);
        sd.done += 1;
    }

    /// The steps not yet run, in order (each after a barrier).
    pub fn finish(sd: *Side) !void {
        while (sd.done < sd.n) : (sd.done += 1) try sd.f(sd.ctx, sd.done);
    }
};
pub var side: ?*Side = null; // set around one multi-row experts call by its caller

pub fn envOpts() xslots.Opts {
    var o: xslots.Opts = .{};
    if (libc.getenv("ZINC_XCACHE_POLICY")) |v| o.policy = std.meta.stringToEnum(xslots.Policy, std.mem.span(v)) orelse o.policy;
    if (o.policy == .lru2) o.fills = 2 else o.empty_fills = 32;
    if (libc.getenv("ZINC_XCACHE_FILLS")) |v| {
        o.fills = @min(64, std.fmt.parseInt(usize, std.mem.span(v), 10) catch o.fills);
        o.empty_fills = o.fills;
    }
    if (libc.getenv("ZINC_XCACHE_EMPTY_FILLS")) |v| o.empty_fills = @min(64, std.fmt.parseInt(usize, std.mem.span(v), 10) catch o.empty_fills);
    if (libc.getenv("ZINC_XCACHE_HALF")) |v| { // inf ok (no decay); 0/-1/NaN would NaN the counts
        const h = std.fmt.parseFloat(f32, std.mem.span(v)) catch 0;
        if (h > 0) o.half = h;
    }
    if (libc.getenv("ZINC_XCACHE_WEIGHTED")) |v| o.weighted = v[0] != '0';
    if (libc.getenv("ZINC_XCACHE_STRATA")) |v| o = xslots.Opts.strata(@min(64, std.fmt.parseInt(usize, std.mem.span(v), 10) catch 16)); // (rowbuf: fills x a slot, pinned)
    if (libc.getenv("ZINC_XCACHE_REBAL")) |v|
        o.rebal = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0
    else
        o.rebal = 128;
    if (libc.getenv("ZINC_XCACHE_FLOOR")) |v| xshares.floor = std.fmt.parseInt(usize, std.mem.span(v), 10) catch xshares.floor;
    if (libc.getenv("ZINC_XCACHE_REBAL_MARGIN")) |v| {
        const m = std.fmt.parseFloat(f32, std.mem.span(v)) catch 0;
        if (m >= 1.0) xshares.margin = m;
    }
    return o;
}

pub const XCache = struct {
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    layers: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    quota: usize, // slots per layer
    slot_bytes: usize,
    pool: Ptr, // region.base: slot p at pool + p * stride
    stride: usize,
    region: xslab.Region,
    phys: []u32 = &.{}, // [slots] xslots slot -> pool slot (resizing moves slots between slabs)
    res: []Ptr = &.{}, // [L] every expert of a resident layer, by expert; 0: not resident
    s: xslots.Slots, // what the slots hold; fills land after the step (flushFills)
    lbp: []bpx.Layer, // [L] each layer's experts, for its fills
    // per-layer work buffers in VRAM
    table: Ptr, // [count | slots..] u32; routeRows: [rows][1 + k]
    wts: Ptr, // [max_hits] f32; routeRows: [rows][k]
    route_rows: usize = max_route_rows, // rows table/wts hold (sized once at init, never moved)
    gu: Ptr, // [max_hits][2I] f32
    aq: Ptr, // [max_hits][I] i8
    as: Ptr, // [max_hits][I/64] f32
    yk: Ptr, // [max_hits][H] f32
    yg: Ptr, // [H] f32
    xq: Ptr, // [H] i8: x quantized as the CPU does it (quantIn)
    xs: Ptr, // [H/64] f32
    mix: Ptr, // [n | codes] u32, [w] f32 (max_hits each), [max_hits][H] f32 CPU rows: sumMixed
    mixbuf: []f32 = &.{}, // its host copy, in `putr` when the ring took it (else gpa'd)
    putr: hal.HostRing = .{}, // mixbuf + runEach's table, mapped: puts stay in the segment (k_fetch)
    putbuf: []f32 = &.{}, // runEach's table [1 + max_hits]; putHits stays on the stack (looped callers rewrite it per row within a segment)
    rowbuf: []u8, // [fills a token][slot_bytes], page-locked if it can be (async uploads)
    pin: hal.HostRing = .{},
    n_staged: usize = 0, // pending fills copied into rowbuf already (prepFills)
    sent: hal.Event = null, // recorded after the last fills' uploads (rowbuf free again)
    fstream: hal.Stream = null, // fills upload here (D3): they overlap the next token's compute
    fdone: hal.Event = null, // recorded after the last queued fills on fstream
    fmain: hal.Event = null, // a token's main-stream tail, for the next fills to wait on
    fills_waited: bool = false, // the main stream has waited on fdone since the last flush (tests read it)
    fill_pool: ?*@import("pool.zig").Pool = null, // worker pool for parallel fill staging
    k: [7]hal.Func,
    kl: hal.Func = null, // k_xloop_mv (CUDA only, made on first use: runEntries)
    kb: [6]hal.Func = .{ null, null, null, null, null, null }, // k_xe_group_rows, k_xe_mv_grp, k_xe_act_rows, k_xe_sum_routed_rows, k_xe_rot_x_rows, k_xe_act_rot_rows
    /// Rotated experts (xrot.zig): h goes in rotated by the layer's rot_seed (set per layer).
    rot: ?*xrot.XRot = null,
    rot_seed: u32 = 0,
    /// The layer's zero points (gate_up, down), set by setLayer only: per-layer format state
    /// goes through it, so no path that runs a layer can leave a field of it stale.
    layer_zp: [2]f32 = .{ 3.5, 7.5 },
    /// Routed decode entries of every layer (note), and those on resident layers: with
    /// s.hits, the hit rate per routed entry as Strata counts it.
    uses: u64 = 0,
    res_uses: u64 = 0,
    /// The layer's formats (gate_up, down), set with layer_zp (setLayer).
    kinds: [2]bpx.Kind = .{ .bp3, .q4 },
    /// Where gate_up's tiles, its scales, down's tiles and its scales sit in a slot.
    off: [4]usize = .{ 0, 0, 0, 0 },
    bits: [2]u8 = .{ 4, 4 }, // the widest formats a slot takes (o.bits)
    /// Run after every step's fills (xadapt.zig resizes here, between steps).
    after_step: ?struct { ctx: *anyopaque, f: *const fn (*anyopaque) void } = null,

    const mix_head = 1 + 2 * max_hits;
    /// sumMixed's code for the CPU's row i
    pub const miss_bit: u32 = 1 << 31;

    /// VRAM bytes of one cached expert, at most Q4 (the widest format the cache takes).
    pub fn slotBytes(hidden: usize, inter: usize) usize {
        return slotBytesBits(hidden, inter, .{ 4, 4 });
    }

    /// slotBytes for gate_up and down formats of at most bits[0], bits[1].
    pub fn slotBytesBits(hidden: usize, inter: usize, bits: [2]u8) usize {
        return offsets(hidden, inter, bits)[4];
    }

    /// Byte offsets in a slot: gate_up tiles, scales, down tiles, scales, end (16-aligned).
    fn offsets(hidden: usize, inter: usize, bits: [2]u8) [5]usize {
        const a = std.mem.alignForward;
        const ng = hidden / bpx.xmat.G;
        const ni = inter / bpx.xmat.G;
        var o: [5]usize = undefined;
        o[0] = 0;
        o[1] = a(usize, 2 * inter / 8 * ng * @as(usize, bits[0]) * bpx.xmat.G, 16);
        o[2] = o[1] + a(usize, 2 * inter * ng * 2, 16);
        o[3] = o[2] + a(usize, hidden / 8 * ni * @as(usize, bits[1]) * bpx.xmat.G, 16);
        o[4] = o[3] + a(usize, hidden * ni * 2, 16);
        return o;
    }

    /// Layer bp's formats for the kernels that follow (before running any of its experts).
    pub fn setLayer(x: *XCache, bp: bpx.Layer) void {
        x.layer_zp = bpx.zeroPoints(bp);
        x.kinds = .{ bp.gu[0].kind, bp.dn[0].kind };
    }

    /// Up to `budget` bytes of slots, for the layers past o.res_layers; null if that is less
    /// than a slot a layer, or if a token can route to more than max_hits experts (the hit
    /// lists are that long). A budget of 0 gives no slots, for resident layers only.
    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, layers: usize, experts: usize, hidden: usize, inter: usize, budget: u64, top_k: usize, o: xslots.Opts) !?*XCache {
        if (top_k > max_hits) return null;
        const ofs = offsets(hidden, inter, o.bits);
        const slot_bytes = ofs[4];
        std.debug.assert((slot_stride orelse slot_bytes) % 16 == 0); // k_xe_mv's 16-byte loads
        const nres = @min(o.res_layers, layers);
        const quota: usize = if (nres == layers) 0 else @intCast(@min(experts, budget / slot_bytes / (layers - nres)));
        if (quota == 0 and budget != 0) return null;
        const q = try gpa.alloc(usize, layers);
        defer gpa.free(q);
        for (q, 0..) |*v, l| v.* = if (l < nres) 0 else quota;
        const x = try gpa.create(XCache);
        const n = quota * (layers - nres);
        // empty first, so deinit can unwind a partial init (it also destroys x)
        x.* = .{ .gpa = gpa, .gpu = gpu, .layers = layers, .experts = experts, .hidden = hidden, .inter = inter, .quota = quota, .slot_bytes = slot_bytes, .pool = 0, .stride = slot_stride orelse slot_bytes, .region = .{ .gpa = gpa, .slab = 0, .fixed = true }, .s = undefined, .lbp = &.{}, .table = 0, .wts = 0, .gu = 0, .aq = 0, .as = 0, .yk = 0, .yg = 0, .xq = 0, .xs = 0, .mix = 0, .rowbuf = &.{}, .k = undefined };
        x.s = xslots.Slots.init(gpa, experts, q, o) catch |e| {
            gpa.destroy(x);
            return e;
        };
        errdefer x.deinit();
        x.off = ofs[0..4].*;
        x.bits = o.bits;
        x.region = try xslab.Region.initFor(.experts, gpa, layers * experts * x.stride, slab_bytes, n * x.stride);
        x.pool = x.region.base;
        x.phys = try gpa.alloc(u32, n);
        for (x.phys, 0..) |*v, i| v.* = @intCast(i);
        x.lbp = try gpa.alloc(bpx.Layer, layers);
        x.table = try gpu.allocFor(.scratch, max_route_rows * (1 + max_hits));
        x.wts = try gpu.allocFor(.scratch, max_route_rows * max_hits);
        x.gu = try gpu.allocFor(.scratch, max_hits * 2 * inter);
        x.aq = try gpu.allocFor(.scratch, max_hits * inter / 4);
        x.as = try gpu.allocFor(.scratch, max_hits * inter / 64);
        x.yk = try gpu.allocFor(.scratch, max_hits * hidden);
        x.yg = try gpu.allocFor(.scratch, hidden);
        x.xq = try gpu.allocFor(.scratch, hidden / 4);
        x.xs = try gpu.allocFor(.scratch, hidden / 64);
        x.mix = try gpu.allocFor(.scratch, mix_head + max_hits * hidden);
        // runEach and sumMixed upload through one mapped ring, so their puts are k_fetch
        // launches inside the segment, not pageable copies that cut it (audit D2). The
        // real model's mixbuf is mix_head + 8*2048 floats, over handoff.max_n, so the
        // ring puts the head and the rows separately, as the CPU's rows are ready.
        // One use a segment: the next layer's get ends it before these are rewritten.
        const putn = mix_head + (1 + max_hits) + max_hits * hidden;
        if (hal.Backend.allocHostRing(putn * 4)) |r| blk: {
            x.putr = r;
            x.mixbuf = @as([*]f32, @ptrCast(@alignCast(r.host_ptr.?)))[0 .. mix_head + max_hits * hidden];
            x.putbuf = @as([*]f32, @ptrCast(@alignCast(r.host_ptr.?)))[mix_head + max_hits * hidden ..][0 .. putn - (mix_head + max_hits * hidden)];
            break :blk;
        } else |_| {
            x.mixbuf = try gpa.alloc(f32, mix_head + max_hits * hidden);
            x.putbuf = try gpa.alloc(f32, putn - (mix_head + max_hits * hidden));
        }
        if (!gpu.hand.mapped(x.mixbuf)) gpu.hand.map(x.putr); // a full maps set: puts stay copies
        const nb = @max(1, @max(x.s.o.fills, x.s.o.empty_fills)) * slot_bytes;
        x.rowbuf = if (hal.Backend.allocHostRing(nb)) |r| blk: {
            x.pin = r;
            break :blk @as([*]u8, @ptrCast(r.host_ptr.?))[0..nb];
        } else |_| try gpa.alloc(u8, nb);
        x.k = .{ try gpu.func("k_xe_mv"), try gpu.func("k_xe_act"), try gpu.func("k_xe_sum"), try gpu.func("k_route"), try gpu.func("k_xe_quant"), try gpu.func("k_xe_sum_rows"), if (hal.metal) null else gpu.func("k_route_rows") catch null };
        if (!hal.metal) {
            x.kb = .{
                gpu.func("k_xe_group_rows") catch null,
                gpu.func("k_xe_mv_grp") catch null,
                gpu.func("k_xe_act_rows") catch null,
                gpu.func("k_xe_sum_routed_rows") catch null,
                gpu.func("k_xe_rot_x_rows") catch null,
                gpu.func("k_xe_act_rot_rows") catch null,
            };
        }
        return x;
    }

    pub fn deinit(x: *XCache) void {
        if (x.rot) |r| r.deinit(x.gpa);
        hal.Backend.syncStream(x.gpu.stream) catch {};
        if (x.fstream != null) hal.Backend.syncStream(x.fstream) catch {}; // fills write the pool: done before it goes
        x.region.deinit();
        if (x.putr.host_ptr != null) {
            x.gpu.hand.unmap(x.putr);
            hal.Backend.freeHostRing(&x.putr);
        } else {
            x.gpa.free(x.mixbuf);
            x.gpa.free(x.putbuf);
        }
        x.gpa.free(x.phys);
        for (x.res) |p| if (p != 0) hal.Backend.free(p);
        x.gpa.free(x.res);
        for ([_]Ptr{ x.table, x.wts, x.gu, x.aq, x.as, x.yk, x.yg, x.xq, x.xs, x.mix }) |p| x.gpu.freeDev(p);
        x.s.deinit(x.gpa);
        x.gpa.free(x.lbp);
        if (x.sent != null) hal.Backend.destroyEvent(x.sent);
        if (x.fdone != null) hal.Backend.destroyEvent(x.fdone);
        if (x.fmain != null) hal.Backend.destroyEvent(x.fmain);
        if (x.fstream != null) hal.Backend.destroyStream(x.fstream);
        if (x.pin.host_ptr != null) {
            hal.Backend.syncStream(x.gpu.stream) catch {}; // (the main stream may still read the pool; fstream synced above, before its destroy)
            hal.Backend.freeHostRing(&x.pin);
        } else x.gpa.free(x.rowbuf);
        x.gpa.destroy(x);
    }

    /// Every expert of layer li in VRAM, indexed by expert: no lookups, fills or CPU work.
    /// acct: the ledger's account (the MTP head's experts are `mtp`, as the plan has them).
    pub fn makeResident(x: *XCache, li: usize, bp: bpx.Layer, acct: mem.Vram) !void {
        if (x.res.len == 0) {
            x.res = try x.gpa.alloc(Ptr, x.layers);
            @memset(x.res, 0);
        }
        const p = try hal.Backend.allocFor(acct, x.experts * x.slot_bytes);
        errdefer hal.Backend.free(p);
        for (0..x.experts) |e| {
            try x.fillAt(p + e * x.slot_bytes, &bp.gu[e], &bp.dn[e], x.rowbuf[0..x.slot_bytes]);
            try hal.Backend.syncStream(x.gpu.stream); // before rowbuf is written again
        }
        x.res[li] = p;
    }

    /// n routed entries of layer li (decode, verify rows included).
    pub fn note(x: *XCache, li: usize, n: usize) void {
        x.uses += n;
        if (x.resident(li)) x.res_uses += n;
    }

    /// Share of the noted entries served from VRAM (resident layers and slot hits).
    pub fn hitRate(x: *const XCache) f64 {
        return if (x.uses == 0) 0 else @as(f64, @floatFromInt(x.s.hits + x.res_uses)) / @as(f64, @floatFromInt(x.uses));
    }

    pub fn resident(x: *const XCache, li: usize) bool {
        return li < x.res.len and x.res[li] != 0;
    }

    /// The slot of (layer, expert) if cached (and count the use).
    pub fn lookup(x: *XCache, li: usize, e: usize) ?u32 {
        return if (x.s.lookup(li, e)) |sl| x.phys[sl] else null;
    }

    /// lookup, the use counted as the router's weight w.
    pub fn lookupW(x: *XCache, li: usize, e: usize, w: f32) ?u32 {
        return if (x.s.lookupW(li, e, w)) |sl| x.phys[sl] else null;
    }

    /// The slot of (layer, expert) if it has landed, counting nothing (Slots.peek,
    /// physical slot): prefill may serve experts decode filled, but its uses are not
    /// decode's, so they must not move LFU, hit/miss stats or admission (B4).
    pub fn peek(x: *XCache, li: usize, e: usize) ?u32 {
        return if (x.s.peek(li, e)) |sl| x.phys[sl] else null;
    }

    /// Device pointer of (layer, expert) if the VRAM cache already holds it: a resident
    /// layer's expert, else a landed slot (no use counted: a copy is not routing, and it
    /// would skew decode's LFU and hit rate). The expert sits at off[] per span, so a
    /// streamer whose spans match the slot's (bits square with the file's) can copy it
    /// device-to-device instead of re-streaming it from RAM (audit B3). The copy goes on
    /// the main stream after waitFills: fills, resizes and frees are all ordered on it.
    pub fn held(x: *XCache, li: usize, e: usize) ?Ptr {
        if (x.resident(li)) return x.res[li] + e * x.slot_bytes;
        const sl = x.s.peek(li, e) orelse return null;
        return x.pool + x.phys[sl] * x.stride;
    }

    /// Share of a layer's experts resident in the cache (resident: 1; else landed
    /// slots / experts): what the streamer can reuse, not the slot quota. The
    /// prefill cost model (xpf.zig heldShare) credits exactly this.
    pub fn heldShare(x: *const XCache, li: usize) f32 {
        if (x.resident(li)) return 1;
        return @floatCast(@as(f64, @floatFromInt(x.s.heldCount(li))) / @as(f64, @floatFromInt(x.experts)));
    }

    /// The main stream waits for fills still uploading on the fill stream (D3), as the
    /// decode step's first pool reader does: for a reader outside it (prefill's streamer).
    pub fn waitFills(x: *XCache) !void {
        return x.fillsReady();
    }

    /// VRAM the slots and resident layers hold.
    pub fn heldBytes(x: *const XCache) u64 {
        var n: u64 = x.region.bytes();
        for (x.res) |p| n += @intFromBool(p != 0) * x.experts * x.slot_bytes;
        return n;
    }

    /// Between steps (no fill pending): the first `nres` layers hold no slots, the others
    /// `quota` each. Slabs are mapped before and unmapped after; an entry kept from a slab
    /// that goes moves down first (a copy in VRAM). A refused map changes nothing.
    pub fn setQuota(x: *XCache, nres: usize, quota: usize) !void {
        const q = try x.gpa.alloc(usize, x.layers);
        defer x.gpa.free(q);
        for (q, 0..) |*v, l| v.* = if (l < nres) 0 else @min(quota, x.experts);
        try x.setQuotas(q, quota);
    }

    /// setQuota with each layer's own quota (xshares); `quota` is the nominal one a layer.
    pub fn setQuotas(x: *XCache, q: []const usize, quota: usize) !void {
        try x.fillsReady(); // the copy loop reads and writes pool slots fills may still hold (D3)
        var total: usize = 0;
        for (q) |v| total += @min(v, x.experts);
        const r = &x.region;
        const slabs = if (r.fixed) r.mapped else std.math.divCeil(usize, total * x.stride, r.slab) catch unreachable;
        if (r.fixed and total * x.stride > r.bytes()) return error.Fixed;
        if (slabs > r.mapped) try r.resize(slabs);
        const cap = if (r.fixed) r.bytes() / x.stride else slabs * r.slab / x.stride;
        const phys = try x.gpa.alloc(u32, total);
        var phys_owned = true; // until installed below (errdefer frees the rest)
        errdefer if (phys_owned) x.gpa.free(phys);
        var taken = try std.DynamicBitSetUnmanaged.initEmpty(x.gpa, @max(cap, 1));
        defer taken.deinit(x.gpa);
        x.n_staged = 0;
        const from = try x.s.resize(x.gpa, q);
        defer x.gpa.free(from);
        const none = std.math.maxInt(u32);
        for (from, phys) |f, *p| {
            p.* = none;
            if (f >= 0 and x.phys[@intCast(f)] < cap) {
                p.* = x.phys[@intCast(f)];
                taken.set(p.*);
            }
        }
        // s has the new layout now: phys is installed before any return below, so the
        // two never disagree. A failed copy evicts its entry (and later moved ones,
        // their copies skipped); the slabs stay mapped for the caller to retry.
        var next: u32 = 0;
        var moved: usize = 0;
        var failed: ?anyerror = null;
        for (from, phys, 0..) |f, *p, sl| if (p.* == none) {
            while (taken.isSet(next)) next += 1;
            taken.set(next);
            if (f >= 0) {
                if (failed != null) {
                    x.s.evict(sl);
                } else if (fail_copy != null and fail_copy.? == moved) {
                    failed = error.GpuTransferFailed;
                    x.s.evict(sl);
                } else {
                    hal.Backend.copy(x.pool + next * x.stride, x.pool + x.phys[@intCast(f)] * x.stride, x.slot_bytes, x.gpu.stream) catch |e| {
                        failed = e;
                        x.s.evict(sl);
                    };
                }
                moved += 1;
            }
            p.* = next;
        };
        x.gpa.free(x.phys);
        x.phys = phys;
        phys_owned = false;
        x.quota = quota;
        if (failed) |e| return e;
        if (slabs < r.mapped) {
            hal.Backend.syncStream(x.gpu.stream) catch |e| return e; // slots and phys agree; slabs stay mapped
            try r.resize(slabs);
        }
    }

    /// Publish a filled layer (every expert at p + e * slot_bytes), or take one back (p = 0;
    /// the caller frees it once the GPU is done with it).
    pub fn setResident(x: *XCache, li: usize, p: Ptr) !void {
        if (x.res.len == 0) {
            x.res = try x.gpa.alloc(Ptr, x.layers);
            @memset(x.res, 0);
        }
        x.res[li] = p;
    }

    /// At the start of a token: refill the budget of fills.
    pub fn beginToken(x: *XCache) void {
        x.s.beginToken();
        x.n_staged = 0;
        x.fills_waited = false; // every token waits once, filled or not: its graph segments stay put
    }

    /// After a miss: the expert may be admitted (xslots), filled after the step.
    pub fn missed(x: *XCache, li: usize, e: usize, bp: bpx.Layer) !void {
        x.lbp[li] = bp;
        _ = x.s.missed(li, e);
    }

    /// Decide the token's fills (xslots.endToken); how many.
    pub fn decide(x: *XCache) usize {
        x.s.endToken();
        return x.s.n_pending;
    }

    /// Decide the token's fills and stage them now (while the GPU runs the lm_head);
    /// flushFills uploads.
    pub fn prepFills(x: *XCache) !void {
        return x.prepFillsPool(x.fill_pool);
    }

    /// Stage queued expert fills across the CPU thread pool when multiple fills are pending.
    pub fn prepFillsPool(x: *XCache, pool: ?*@import("pool.zig").Pool) !void {
        x.s.endToken();
        const s = &x.s;
        if (x.n_staged >= s.n_pending) return;
        // sent names the fill stream since D3: host work, so sync it (a stream wait would still queue behind this token's main-stream launches)
        if (x.sent != null) try hal.Backend.syncEvent(x.sent);
        const start = x.n_staged;
        const count = s.n_pending - start;
        if (pool != null and count >= 2) {
            const Job = struct {
                x: *const XCache,
                start: usize,
                fn work(ptr: *anyopaque, ti: usize) void {
                    const j: *@This() = @ptrCast(@alignCast(ptr));
                    const i = j.start + ti;
                    const p = j.x.s.pending[i];
                    const bp = j.x.lbp[p.li];
                    j.x.stage(&bp.gu[p.e], &bp.dn[p.e], j.x.rowbuf[i * j.x.slot_bytes ..][0..j.x.slot_bytes]);
                }
            };
            var job: Job = .{ .x = x, .start = start };
            pool.?.run(count, &job, Job.work);
        } else {
            for (s.pending[start..s.n_pending], start..) |p, i| {
                const bp = x.lbp[p.li];
                x.stage(&bp.gu[p.e], &bp.dn[p.e], x.buf(i));
            }
        }
        x.n_staged = s.n_pending;
    }

    fn buf(x: *XCache, i: usize) []u8 {
        return x.rowbuf[i * x.slot_bytes ..][0..x.slot_bytes];
    }

    /// After the step (outside any graph segment): upload the queued experts on the fill
    /// stream and only then let lookups find them. The uploads run ahead of the next token
    /// (D3); the first kernel that reads the pool waits on fdone in hitKernels. A fill is
    /// only ever queued by flushFills, so fdone names exactly the slots lookups can hit.
    /// Every pool reader waits on it first: hitKernels (pool_ == pool), runEntries (ent
    /// may name pool slots), and setQuotas' copies below. Resident reads never do.
    pub fn flushFills(x: *XCache) !void {
        defer if (x.after_step) |h| h.f(h.ctx); // last: after the fills' uploads are queued
        defer x.rebalance();
        defer x.n_staged = 0;
        try x.prepFills();
        if (x.s.n_pending == 0) return;
        // The copy stream waits on the main stream's tail first: a slot being overwritten
        // may still be read by the step's last kernels (and rowbuf reused, below, is
        // covered by prepFills' syncEvent on sent). The tail event is recorded here, so
        // this wait drains nothing already queued behind it: uploads only.
        if (x.fstream == null) {
            x.fstream = hal.Backend.createStream() orelse return error.NoGpu;
            x.fdone = hal.Backend.createEvent();
            x.fmain = hal.Backend.createEvent();
        }
        if (x.fdone == null or x.fmain == null) return error.NoGpu;
        try x.gpu.segEnd(); // fmain must name the step's last launches, not sit inside a live segment
        try hal.Backend.recordEvent(x.fmain, x.gpu.stream);
        try hal.Backend.waitEvent(x.fstream, x.fmain);
        if (x.sent == null) x.sent = hal.Backend.createEvent();
        // sent now names the copy stream: prepFills syncs it before rowbuf is rewritten.
        defer hal.Backend.recordEvent(x.sent, x.fstream) catch {};
        defer hal.Backend.recordEvent(x.fdone, x.fstream) catch {};
        for (x.s.pending[0..x.s.n_pending], 0..) |p, i| try hal.Backend.upload(x.pool + x.phys[p.slot] * x.stride, x.buf(i), x.fstream);
        x.s.land();
        x.fills_waited = false;
    }

    /// The main stream waits for the queued fills before a kernel reads the pool. The open
    /// segment ends first (put() does the same): a recorded graph has no node for the wait,
    /// so the wait goes on the stream between segments and later launches start a new one.
    /// The segment ends once a token whether or not anything was filled (beginToken): a cut
    /// only after fills moved every later segment's number, and the step's graphs were
    /// re-recorded each time a token with fills followed one without.
    fn fillsReady(x: *XCache) !void {
        if (x.fills_waited) return;
        try x.gpu.segEnd();
        if (x.fdone != null) try hal.Backend.waitEvent(x.gpu.stream, x.fdone);
        x.fills_waited = true;
    }

    /// Every o.rebal tokens: shift slots toward hotter layers with hysteresis (xshares), same total.
    fn rebalance(x: *XCache) void {
        const rb = x.s.o.rebal;
        if (rb == 0 or x.s.token < rb or x.s.token % rb != 0 or x.s.n_pending != 0) return;
        const q = x.gpa.alloc(usize, x.layers) catch return;
        defer x.gpa.free(q);
        const moved = xshares.sharesHyst(x.gpa, &x.s, xshares.floor, xshares.margin, 0, q) catch return;
        if (moved >= xshares.min_moves) x.setQuotas(q, x.quota) catch {};
    }

    /// Copy one expert into b and upload it to dst.
    fn fillAt(x: *XCache, dst: Ptr, gu: *const bpx.XMat, dn: *const bpx.XMat, b: []u8) !void {
        x.stage(gu, dn, b);
        try hal.Backend.upload(dst, b, x.gpu.stream);
    }

    /// One expert's slot bytes into b: its tiles and scales as stored, copied (the rest of
    /// a block, for a format narrower than the slot's, zero).
    pub fn stage(x: *const XCache, gu: *const bpx.XMat, dn: *const bpx.XMat, b: []u8) void {
        std.debug.assert(b.len == x.slot_bytes and gu.kind.bits() <= x.bits[0] and dn.kind.bits() <= x.bits[1]);
        put(gu, b[x.off[0]..x.off[1]], b[x.off[1]..x.off[2]]);
        put(dn, b[x.off[2]..x.off[3]], b[x.off[3]..]);
    }

    fn put(m: *const bpx.XMat, tiles: []u8, scales: []u8) void {
        const tb = m.n_row_tiles * m.n_groups * m.kind.tileBytes();
        const sb = m.rows * m.n_groups * 2;
        @memcpy(tiles[0..tb], m.data[0..tb]);
        @memset(tiles[tb..], 0);
        @memcpy(scales[0..sb], std.mem.sliceAsBytes(m.scales[0 .. sb / 2]));
        @memset(scales[sb..], 0);
    }

    /// Run the hits (slots and weights, at most max_hits) on x, whose int8 copy is xq/xs;
    /// the weighted sum lands in yg. The launches are the same whatever the hits.
    pub fn run(x: *XCache, slots: []const u32, weights: []const f32, xq: Ptr, xs: Ptr) !void {
        try x.putHits(slots, weights);
        return x.runOn(x.pool, x.stride, xq, xs, x.yg);
    }

    /// x [hidden] in VRAM as int8 per 64, rounded as the CPU's experts round it (the GPU's
    /// own int8 copies round ties to even): the input of runHits for unrotated experts.
    pub fn quantIn(x: *XCache, xf: Ptr) ![2]Ptr {
        var px = xf;
        var pq = x.xq;
        var ps = x.xs;
        var c: u32 = @intCast(x.hidden);
        var p = [_]?*anyopaque{ &px, &pq, &ps, &c };
        try x.gpu.launch(x.k[4], .{ @intCast((x.hidden / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
        return .{ x.xq, x.xs };
    }

    /// run on the hits already in table/wts (xroute.zig's lookup put them there).
    pub fn runHits(x: *XCache, xq: Ptr, xs: Ptr) !void {
        return x.runOn(x.pool, x.stride, xq, xs, x.yg);
    }

    /// The hits' outputs into yk, unsummed: sumMixed adds them with the CPU's.
    pub fn runEach(x: *XCache, slots: []const u32, xq: Ptr, xs: Ptr) !void {
        const pb = x.putbuf;
        const tbl = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(pb[0 .. 1 + max_hits]));
        tbl[0] = @intCast(slots.len);
        @memset(tbl[1..], 0);
        @memcpy(tbl[1..][0..slots.len], slots);
        try x.gpu.put(x.table, pb[0 .. 1 + max_hits]);
        return x.hitKernels(x.pool, x.stride, x.table, xq, xs, x.yk);
    }

    /// y = sum over the routed experts in routing order of w[o] * expert o's output, as the
    /// CPU sums them (moe.runExperts): codes[o] is hit i (runHits' order) or miss_bit | i, the
    /// CPU's row i of cpu. Placement changes no bit of y.
    pub fn sumMixed(x: *XCache, codes: []const u32, w: []const f32, cpu: []const f32, y: Ptr) !void {
        const H = x.hidden;
        const mb = x.mixbuf;
        const head = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(mb[0 .. 1 + max_hits]));
        head[0] = @intCast(codes.len);
        @memcpy(head[1..][0..codes.len], codes);
        @memcpy(mb[1 + max_hits ..][0..w.len], w);
        @memcpy(mb[mix_head..][0..cpu.len], cpu);
        // head and rows in two puts (the rows alone reach handoff.max_n on the real model),
        // both at fixed sizes: k_fetch's length is a launch parameter, so rows sized by this
        // token's misses changed the segment's graph signature (a re-record whenever the
        // miss count moved; no misses even cut the segment). Rows past cpu.len go unread.
        try x.gpu.put(x.mix, mb[0..mix_head]);
        try x.gpu.put(x.mix + mix_head * 4, mb[mix_head..][0 .. max_hits * H]);
        var yk = x.yk;
        var yc = x.mix + mix_head * 4;
        var ord = x.mix;
        var wp = x.mix + (1 + max_hits) * 4;
        var cnt = x.table;
        var yp = y;
        var Hu: u32 = @intCast(H);
        var p = [_]?*anyopaque{ &yk, &yc, &ord, &wp, &cnt, &yp, &Hu };
        try x.gpu.launch(x.k[2], .{ @intCast((H + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }

    /// run on resident layer li: `experts` are expert numbers; the sum into y.
    pub fn runLayer(x: *XCache, li: usize, experts: []const u32, weights: []const f32, xq: Ptr, xs: Ptr, y: Ptr) !void {
        try x.putHits(experts, weights);
        return x.runOn(x.res[li], x.slot_bytes, xq, xs, y);
    }

    /// Run resident layer li on what route chose, the sum written to y: nothing comes back.
    pub fn runRouted(x: *XCache, li: usize, xq: Ptr, xs: Ptr, y: Ptr) !void {
        return x.runOn(x.res[li], x.slot_bytes, xq, xs, y);
    }

    /// runRouted on a table and weights of route's form made elsewhere (k_route_t's rows).
    pub fn runRoutedAt(x: *XCache, li: usize, table: Ptr, wts: Ptr, xq: Ptr, xs: Ptr, y: Ptr) !void {
        return x.runRowStride(x.res[li], x.slot_bytes, table, wts, xq, xs, y);
    }

    /// runRouted for row r of a routeRows launch.
    pub fn runRoutedRow(x: *XCache, li: usize, r: usize, k: usize, xq: Ptr, xs: Ptr, y: Ptr) !void {
        return x.runRowStride(x.res[li], x.slot_bytes, x.table + r * (1 + k) * 4, x.wts + r * k * 4, xq, xs, y);
    }

    /// moe.route on the GPU: the choice into table, the weights into wts.
    pub fn route(x: *XCache, logits: Ptr, experts: usize, k: usize, norm: bool) !void {
        return x.routeAt(logits, experts, k, norm, x.table, x.wts);
    }

    fn routeAt(x: *XCache, logits: Ptr, experts: usize, k: usize, norm: bool, table: Ptr, wts: Ptr) !void {
        var lp = logits;
        var e: u32 = @intCast(experts);
        var kk: u32 = @intCast(k);
        var nm: u32 = @intFromBool(norm);
        var tb = table;
        var wp = wts;
        var p = [_]?*anyopaque{ &lp, &e, &kk, &nm, &tb, &wp };
        try x.gpu.launch(x.k[3], .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &p);
    }

    /// n rows of moe.route in one launch: row r's choice into table [r (1 + k)], its
    /// weights at wts + r k. Without k_route_rows (Vulkan, HIP, Metal) or for one row, n
    /// k_route launches, each at its row's place: the same bytes.
    pub fn routeRows(x: *XCache, logits: Ptr, experts: usize, k: usize, norm: bool, n: usize) !void {
        if (n == 0) return;
        std.debug.assert(k <= max_hits);
        // table/wts hold the round's rows: reserveRows(n) at its start (a capture can't allocate)
        if (n > x.route_rows) return error.RouteRowsUnreserved;
        if (n == 1 or x.k[6] == null) {
            for (0..n) |r| try x.routeAt(logits + r * experts * 4, experts, k, norm, x.table + r * (1 + k) * 4, x.wts + r * k * 4);
            return;
        }
        var lp = logits;
        var e: u32 = @intCast(experts);
        var kk: u32 = @intCast(k);
        var nm: u32 = @intFromBool(norm);
        var tb = x.table;
        var wp = x.wts;
        var p = [_]?*anyopaque{ &lp, &e, &kk, &nm, &tb, &wp };
        try x.gpu.launch(x.k[6], .{ @intCast(n), 1, 1 }, .{ 32, 1, 1 }, 0, &p);
    }

    /// Before a round of n rows: table/wts hold n rows. They are sized once at init
    /// (max_route_rows), so this only checks: reallocating would move the pointers
    /// the plain step's recorded graphs hashed in, forcing their re-recording.
    pub fn reserveRows(x: *XCache, n: usize) !void {
        if (n <= x.route_rows) return;
        return error.RouteRowsUnreserved;
    }

    fn putHits(x: *XCache, slots: []const u32, weights: []const f32) !void {
        var tbl: [1 + max_hits]u32 = @splat(0);
        tbl[0] = @intCast(slots.len);
        @memcpy(tbl[1..][0..slots.len], slots);
        var w: [max_hits]f32 = @splat(0);
        @memcpy(w[0..weights.len], weights);
        try x.gpu.put(x.table, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(&tbl)));
        try x.gpu.put(x.wts, &w);
    }

    /// The hits in table/wts on pool, the weighted sum into y.
    fn runOn(x: *XCache, pool_: Ptr, stride: usize, xq: Ptr, xs: Ptr, y: Ptr) !void {
        return x.runRowStride(pool_, stride, x.table, x.wts, xq, xs, y);
    }

    fn runRowStride(x: *XCache, pool_: Ptr, stride: usize, table: Ptr, wts: Ptr, xq: Ptr, xs: Ptr, y: Ptr) !void {
        try x.hitKernels(pool_, stride, table, xq, xs, x.yk);
        var yk = x.yk;
        var yc: Ptr = 0;
        var ord: Ptr = 0;
        var wp = wts;
        var cnt = table;
        var yp = y;
        var Hu: u32 = @intCast(x.hidden);
        var p = [_]?*anyopaque{ &yk, &yc, &ord, &wp, &cnt, &yp, &Hu };
        try x.gpu.launch(x.k[2], .{ @intCast((x.hidden + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }

    /// Whether multi-row grouped verify/serving expert batching is enabled (ZINC_ROUND_BATCH=0 disables).
    var batch_cached: ?bool = null;
    pub fn batchOn() bool {
        if (batch_cached == null) batch_cached = if (libc.getenv("ZINC_ROUND_BATCH")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        return batch_cached.?;
    }

    pub fn canBatchRows(x: *const XCache, rotated: bool) bool {
        if (!batchOn() or x.kb[0] == null or x.kb[1] == null or x.kb[2] == null or x.kb[3] == null or x.hidden > 2048 or x.inter > 2048) return false;
        return !rotated or (x.kb[4] != null and x.kb[5] != null);
    }

    /// Quantize (and FWHT-rotate when rot_seed is set) n contiguous rows from x_in into xq/xs.
    pub fn quantRows(x: *XCache, x_in: Ptr, xq: Ptr, xs: Ptr, n: usize, rot_seed: ?u32) !void {
        if (rot_seed) |s| {
            var px = x_in;
            var pq = xq;
            var ps = xs;
            var Hu: u32 = @intCast(x.hidden);
            var su: u32 = s;
            var p = [_]?*anyopaque{ &px, &pq, &ps, &Hu, &su };
            try x.gpu.launch(x.kb[4].?, .{ @intCast(n), 1, 1 }, .{ 1024, 1, 1 }, 0, &p);
            return;
        }
        var px = x_in;
        var pq = xq;
        var ps = xs;
        var cols: u32 = @intCast(n * x.hidden);
        var p = [_]?*anyopaque{ &px, &pq, &ps, &cols };
        try x.gpu.launch(x.k[4], .{ @intCast((n * x.hidden / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }

    /// Batched gate_up, act, down across n <= 16 rows: groups distinct experts so each expert's weights load once.
    pub fn hitsRowsBatch(x: *XCache, pool_: Ptr, table: Ptr, tstride: usize, n: usize, xq: Ptr, xs: Ptr, b_gu: Ptr, b_aq: Ptr, b_as: Ptr, b_grp: Ptr, yk: Ptr, dn_rot_seed: ?u32) !void {
        std.debug.assert(n >= 1 and n <= 16);
        if (pool_ == x.pool) try x.fillsReady();
        const stride = if (pool_ == x.pool) x.stride else x.slot_bytes;
        const I = x.inter;
        const H = x.hidden;
        {
            var pt = table;
            var nu: u32 = @intCast(n);
            var ts: u32 = @intCast(tstride);
            var pg = b_grp;
            var p0 = [_]?*anyopaque{ &pt, &nu, &ts, &pg };
            try x.gpu.launch(x.kb[0].?, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &p0);
            if (side) |sc| try sc.after(x.gpu);
        }
        const max_g: u32 = @intCast(n * max_hits);
        var pool = pool_;
        var pg = b_grp;
        var sb: u64 = stride;
        var moff: u64 = x.off[0];
        var soff: u64 = x.off[1];
        var pxq = xq;
        var pxs = xs;
        var xr1: u64 = H;
        var xh1: u64 = 0;
        var gu = b_gu;
        var ors1: u32 = @intCast(max_hits * 2 * I);
        var nrow: u32 = @intCast(2 * I);
        var cols: u32 = @intCast(H);
        var zp: f32 = x.layer_zp[0];
        var L1 = lanes(H);
        var f1: u32 = x.kinds[0].bits();
        var p1 = [_]?*anyopaque{ &pool, &pg, &sb, &moff, &soff, &pxq, &pxs, &xr1, &xh1, &gu, &ors1, &nrow, &cols, &zp, &L1, &f1 };
        try x.gpu.launch(x.kb[1].?, .{ blocks(2 * I), max_g, 1 }, .{ 256, 1, 1 }, 0, &p1);
        if (side) |sc| try sc.after(x.gpu);
        if (dn_rot_seed) |s| {
            var pt = table;
            var ts: u32 = @intCast(tstride);
            var mhu: u32 = max_hits;
            var aq = b_aq;
            var as = b_as;
            var Iu: u32 = @intCast(I);
            var su: u32 = s;
            var p2 = [_]?*anyopaque{ &gu, &pt, &ts, &mhu, &aq, &as, &Iu, &su };
            try x.gpu.launch(x.kb[5].?, .{ max_hits, @intCast(n), 1 }, .{ @intCast(@min(1024, I / 2)), 1, 1 }, 0, &p2);
            if (side) |sc| try sc.after(x.gpu);
        } else {
            var pt = table;
            var ts: u32 = @intCast(tstride);
            var mhu: u32 = max_hits;
            var aq = b_aq;
            var as = b_as;
            var Iu: u32 = @intCast(I);
            var p2 = [_]?*anyopaque{ &gu, &pt, &ts, &mhu, &aq, &as, &Iu };
            try x.gpu.launch(x.kb[2].?, .{ @intCast((I / 64 + 7) / 8), max_hits, @intCast(n) }, .{ 256, 1, 1 }, 0, &p2);
            if (side) |sc| try sc.after(x.gpu);
        }
        var moff2: u64 = x.off[2];
        var soff2: u64 = x.off[3];
        var aq = b_aq;
        var as = b_as;
        var xr2: u64 = max_hits * I;
        var xh2: u64 = I;
        var pyk = yk;
        var ors2: u32 = @intCast(max_hits * H);
        var rows2: u32 = @intCast(H);
        var cols2: u32 = @intCast(I);
        var zp2: f32 = x.layer_zp[1];
        var L2 = lanes(I);
        var f2: u32 = x.kinds[1].bits();
        var p3 = [_]?*anyopaque{ &pool, &pg, &sb, &moff2, &soff2, &aq, &as, &xr2, &xh2, &pyk, &ors2, &rows2, &cols2, &zp2, &L2, &f2 };
        try x.gpu.launch(x.kb[1].?, .{ blocks(H), max_g, 1 }, .{ 256, 1, 1 }, 0, &p3);
        if (side) |sc| try sc.after(x.gpu);
    }

    /// Batched resident GPU-routed experts across n <= 16 rows (after routeRows).
    pub fn runRoutedRowsBatch(x: *XCache, li: usize, n: usize, k: usize, xq: Ptr, xs: Ptr, b_gu: Ptr, b_aq: Ptr, b_as: Ptr, b_grp: Ptr, yk: Ptr, y: Ptr, dn_rot_seed: ?u32) !void {
        try x.hitsRowsBatch(x.res[li], x.table, 1 + k, n, xq, xs, b_gu, b_aq, b_as, b_grp, yk, dn_rot_seed);
        var pyk = yk;
        var pt = x.table;
        var ts: u32 = @intCast(1 + k);
        var pw = x.wts;
        var ws: u32 = @intCast(k);
        var py = y;
        var Hu: u32 = @intCast(x.hidden);
        var mhu: u32 = max_hits;
        var p4 = [_]?*anyopaque{ &pyk, &pt, &ts, &pw, &ws, &py, &Hu, &mhu };
        try x.gpu.launch(x.kb[3].?, .{ @intCast((x.hidden + 255) / 256), @intCast(n), 1 }, .{ 256, 1, 1 }, 0, &p4);
        if (side) |sc| try sc.after(x.gpu);
    }

    /// A row's hits (its own table, [count | slots]) unsummed into yk ([max_hits][H]) for
    /// sumRows: pool is `pool` (its slab stride) or a resident layer's res[li] (slot_bytes).
    pub fn hitsRow(x: *XCache, pool_: Ptr, table: Ptr, xq: Ptr, xs: Ptr, yk: Ptr) !void {
        return x.hitKernels(pool_, if (pool_ == x.pool) x.stride else x.slot_bytes, table, xq, xs, yk);
    }

    /// sumMixed for n rows (round_x.mixed): ord [n][1 + max_hits] codes, w [n][max_hits],
    /// row r's hits at yk + r max_hits H, the CPU's rows at yc; row r's sum to y + r H.
    pub fn sumRows(x: *XCache, n: usize, ord: Ptr, w: Ptr, yk: Ptr, yc: Ptr, y: Ptr) !void {
        var pk = yk;
        var pc = yc;
        var po = ord;
        var pw = w;
        var py = y;
        var Hu: u32 = @intCast(x.hidden);
        var m: u32 = max_hits;
        var p = [_]?*anyopaque{ &pk, &pc, &po, &pw, &py, &Hu, &m };
        try x.gpu.launch(x.k[5], .{ @intCast((x.hidden + 255) / 256), @intCast(n), 1 }, .{ 256, 1, 1 }, 0, &p);
    }

    /// A layer's k experts from k_xloop_route's entries (ent [8][4] addresses, a hit's slot or
    /// a miss's mapped file bytes; cnt[0] = k, w the weights, all in route order): gate_up,
    /// act, down into yk, summed into y in route order as runRouted's.
    pub fn runEntries(x: *XCache, ent: Ptr, cnt: Ptr, w: Ptr, xq: Ptr, xs: Ptr, y: Ptr) !void {
        try x.fillsReady(); // ent may name pool slots a fill is writing (D3)
        if (x.kl == null) x.kl = try x.gpu.func("k_xloop_mv");
        const I = x.inter;
        const H = x.hidden;
        var pe = ent;
        var which: u32 = 0;
        var c = cnt;
        var pxq = xq;
        var pxs = xs;
        var xstride: u64 = 0;
        var gu = x.gu;
        var nrow: u32 = @intCast(2 * I);
        var cols: u32 = @intCast(H);
        var zp: f32 = x.layer_zp[0];
        var L1 = lanes(H);
        var f1: u32 = x.kinds[0].bits();
        var p1 = [_]?*anyopaque{ &pe, &which, &c, &pxq, &pxs, &xstride, &gu, &nrow, &cols, &zp, &L1, &f1 };
        try x.gpu.launch(x.kl, .{ blocks(2 * I), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var aq = x.aq;
        var as = x.as;
        var Iu: u32 = @intCast(I);
        var p2 = [_]?*anyopaque{ &gu, &c, &aq, &as, &Iu };
        if (x.rot) |r| try r.act(gu, cnt, aq, as, I, max_hits, x.rot_seed) else try x.gpu.launch(x.k[1], .{ @intCast((I / 64 + 7) / 8), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p2);
        var which2: u32 = 2;
        var xstride2: u64 = I;
        var yk = x.yk;
        var rows2: u32 = @intCast(H);
        var cols2: u32 = @intCast(I);
        var zp2: f32 = x.layer_zp[1];
        var L2 = lanes(I);
        var f2: u32 = x.kinds[1].bits();
        var p3 = [_]?*anyopaque{ &pe, &which2, &c, &aq, &as, &xstride2, &yk, &rows2, &cols2, &zp2, &L2, &f2 };
        try x.gpu.launch(x.kl, .{ blocks(H), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p3);
        var yc: Ptr = 0;
        var ord: Ptr = 0;
        var wp = w;
        var yp = y;
        var Hu: u32 = @intCast(H);
        var p4 = [_]?*anyopaque{ &yk, &yc, &ord, &wp, &c, &yp, &Hu };
        try x.gpu.launch(x.k[2], .{ @intCast((H + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &p4);
    }

    /// gate_up, act, down of the hits in table into yk_.
    fn hitKernels(x: *XCache, pool_: Ptr, stride: usize, table: Ptr, xq: Ptr, xs: Ptr, yk_: Ptr) !void {
        if (pool_ == x.pool) try x.fillsReady(); // the pool is what the fills write (D3)
        const I = x.inter;
        const H = x.hidden;
        var pool = pool_;
        var sl = table + 4;
        var cnt = table;
        var sb: u64 = stride;
        var moff: u64 = x.off[0];
        var soff: u64 = x.off[1];
        var pxq = xq;
        var pxs = xs;
        var xstride: u64 = 0; // gate_up: every hit reads the same x
        var gu = x.gu;
        var nrow: u32 = @intCast(2 * I);
        var cols: u32 = @intCast(H);
        var zp: f32 = x.layer_zp[0];
        var L1 = lanes(H);
        var f1: u32 = x.kinds[0].bits();
        var p1 = [_]?*anyopaque{ &pool, &sl, &cnt, &sb, &moff, &soff, &pxq, &pxs, &xstride, &gu, &nrow, &cols, &zp, &L1, &f1 };
        try x.gpu.launch(x.k[0], .{ blocks(2 * I), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var aq = x.aq;
        var as = x.as;
        var Iu: u32 = @intCast(I);
        var p2 = [_]?*anyopaque{ &gu, &cnt, &aq, &as, &Iu };
        if (x.rot) |r| try r.act(gu, cnt, aq, as, I, max_hits, x.rot_seed) else try x.gpu.launch(x.k[1], .{ @intCast((I / 64 + 7) / 8), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p2);
        var moff2: u64 = x.off[2];
        var soff2: u64 = x.off[3];
        var xstride2: u64 = I;
        var yk = yk_;
        var rows2: u32 = @intCast(H);
        var cols2: u32 = @intCast(I);
        var zp2: f32 = x.layer_zp[1];
        var L2 = lanes(I);
        var f2: u32 = x.kinds[1].bits();
        var p3 = [_]?*anyopaque{ &pool, &sl, &cnt, &sb, &moff2, &soff2, &aq, &as, &xstride2, &yk, &rows2, &cols2, &zp2, &L2, &f2 };
        try x.gpu.launch(x.k[0], .{ blocks(H), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p3);
    }

    /// k_xe_mv's lanes a row: cols / 64 terms over a power of two up to a warp.
    fn lanes(cols: usize) u32 {
        return @intCast(@min(32, std.math.ceilPowerOfTwoAssert(usize, cols / 64)));
    }
    /// k_xe_mv's blocks: 8 warps of XE_RW (4) rows.
    fn blocks(n: usize) u32 {
        return @intCast((n + 31) / 32);
    }
};

test "no cache when a token can pick more experts than the hit lists hold" {
    // returns before touching the GPU
    const gpu: *Gpu = undefined;
    try std.testing.expect(try XCache.init(std.testing.allocator, gpu, 2, 64, 128, 128, 1 << 30, max_hits + 1, .{}) == null);
}
