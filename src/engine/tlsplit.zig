//! The wired split-link (docs/36 §1, audit 1211 D1): on a VRAM-cache miss, k of the misses get
//! their BP3 gate_up from k_tl_gu reading the experts' host RAM in place over PCIe while the
//! CPU runs the rest in full and every split expert's down. Bit-identical by construction: the
//! CPU quantizes x exactly as bpStep does, the kernel matches the BP3 oracle (split_test.zig),
//! SiLU and the down stay on the path they already take. Behind ZINC_TL_SPLIT=1 (default off);
//! even then the section-2 rule (xsplit.TlCost) picks k from the measured rates, and k=0 is
//! the old path to the bit.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const bpx = @import("bpx.zig");
const moe = @import("moe.zig");
const State = @import("state.zig").State;
const Config = @import("config.zig").Config;
const warm = @import("warm.zig");
const xsplit = @import("xsplit.zig");
const math = @import("math.zig");

/// Enabled (ZINC_TL_SPLIT=1; tests set it). Off by default.
pub var on = false;
/// Layers this Split has page-locked (hostMap owned) or mapped (dev_pl != 0): their
/// pages must not move (warm.moving / xtier rounds) while a mapping lives. layerDev
/// checks this counter against 0; xtier's driver and setBudget check it too (a lock
/// taken while moving==0, then a round starting right after, would mremap pages
/// under a live device mapping). Tests read it.
pub var pinned_layers: u32 = 0;

pub fn launchable(k: usize) bool {
    return k >= 1 and k <= 8;
}
pub fn movesBlocked() bool {
    return pinned_layers > 0;
}
/// The measured rates behind the rule (tests set them, env overrides). Defaults: the owner's
/// box measured (PCIe 4.0 x16 ~24 GB/s: a 786 KB gate_up ~33 us + ~5 us kernel; 23 us expert).
pub var cpu_us: f64 = 23;
pub var pcie_us: f64 = 38;
var env_read = false;

pub fn fromEnv() void {
    if (env_read) return;
    env_read = true;
    if (libc.getenv("ZINC_TL_SPLIT")) |v| on = !std.mem.eql(u8, std.mem.span(v), "0");
    if (libc.getenv("ZINC_TL_CPU_US")) |v| cpu_us = std.fmt.parseFloat(f64, std.mem.span(v)) catch cpu_us;
    if (libc.getenv("ZINC_TL_PCIE_US")) |v| pcie_us = std.fmt.parseFloat(f64, std.mem.span(v)) catch pcie_us;
}

/// How many of m misses' gate_ups go to the GPU, by the rule; 0 unless the flag is on.
pub fn pick(m: usize) usize {
    if (!on or m == 0) return 0;
    const c: xsplit.TlCost = .{ .cpu_us = cpu_us, .pcie_us = pcie_us };
    return c.pickGu(m);
}

/// A layer's gate_up is usable only if it is BP3 (k_tl_gu's format, no zero points), unrotated
/// (the CPU's own quantization then matches), 16-byte aligned (the kernel's uint4 reads), and
/// its experts back to back (one base + stride for the kernel). The file's layout satisfies
/// all of it (xlayout.zig); hand-built layers may not.
pub fn usable(bp: bpx.Layer) bool {
    if (bp.gu.len == 0 or bp.rot != null) return false;
    if (bp.gu[0].kind != .bp3) return false;
    const m0 = bp.gu[0];
    if (@intFromPtr(m0.data) % 16 != 0 or @intFromPtr(m0.scales) % 2 != 0) return false;
    for (bp.gu[1..], 1..) |g, e| {
        if (g.kind != .bp3) return false;
        if (@intFromPtr(g.data) != @intFromPtr(m0.data) + e * planesBytes(m0)) return false;
        if (@intFromPtr(g.scales) != @intFromPtr(m0.scales) + e * scalesBytes(m0)) return false;
    }
    return true;
}

fn planesBytes(m: bpx.XMat) usize {
    return m.n_row_tiles * m.n_groups * m.kind.tileBytes();
}
fn scalesBytes(m: bpx.XMat) usize { // bytes
    return m.n_row_tiles * m.n_groups * 8 * 2;
}
fn scalesCount(m: bpx.XMat) usize { // u16 elements (the kernel's sstride unit)
    return m.n_row_tiles * m.n_groups * 8;
}

const max_blocks = 96; // persistent blocks (docs/36: ~96 beside the shared expert)

pub const Split = struct {
    gpu: *Gpu,
    ring: hal.HostRing,
    k: hal.Func,
    rows: usize, // gate_up rows per expert (2I)
    gu_host: []f32, // [8][rows] gate_up rows read back from the kernel
    dev_pl: []u64 = &.{}, // [layers] mapped planes base per layer (0: unmapped)
    dev_sc: []u64 = &.{}, // [layers] mapped scales base per layer
    owned_pl: []bool = &.{}, // [layers] we page-locked it (unregister at deinit)
    owned_sc: []bool = &.{},
    seq: u32 = 0,
    n_gpu: u64 = 0,
    n_miss: u64 = 0,

    // ring layout (bytes from ring.host_ptr): aq [hidden] i8, 16-aligned sum, asc, ids (8),
    // flags (go, done), 16-aligned out [8][rows] f32. The kernel reads the small parts first.
    fn offSum(h: usize) usize {
        return std.mem.alignForward(usize, h, 16);
    }
    fn offAsc(h: usize) usize {
        return offSum(h) + 8 * (h / 128);
    }
    fn offIds(h: usize) usize {
        return offAsc(h) + 8 * (h / 128); // asc is 2*ng f32 = 8*ng bytes
    }
    fn offGo(h: usize) usize {
        return offIds(h) + 4 * 8;
    }
    fn offOut(h: usize) usize {
        return std.mem.alignForward(usize, offGo(h) + 8, 16);
    }

    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, layers: usize, rows: usize, hidden: usize) !?*Split {
        if (hal.vulkan() or hal.metal or hal.hip) return null;
        if (rows == 0 or rows % 8 != 0 or hidden % 128 != 0 or hidden / 128 > 16) return null;
        const f = gpu.func("k_tl_gu") catch return null;
        const s = try gpa.create(Split);
        errdefer gpa.destroy(s);
        const ring_bytes = offOut(hidden) + 8 * rows * 4;
        s.* = .{
            .gpu = gpu,
            .ring = try B.allocHostRing(ring_bytes),
            .k = f,
            .rows = rows,
            .gu_host = try gpa.alloc(f32, 8 * rows),
            .dev_pl = try gpa.alloc(u64, layers),
            .dev_sc = try gpa.alloc(u64, layers),
            .owned_pl = try gpa.alloc(bool, layers),
            .owned_sc = try gpa.alloc(bool, layers),
        };
        @memset(s.dev_pl, 0);
        @memset(s.dev_sc, 0);
        @memset(s.owned_pl, false);
        @memset(s.owned_sc, false);
        return s;
    }

    /// Unregister every span this Split page-locked (owned ones only; a range xpf locked is
    /// xpf's to free). bp_of(li) gives layer li's planes/scales host bases again (the XCache
    /// keeps each layer's, so Dev needs no model pointer of its own).
    pub fn deinit(s: *Split, gpa: std.mem.Allocator, x: anytype) void {
        B.syncStream(s.gpu.stream) catch {}; // a queued k_tl_gu must not read the ring as it frees
        for (s.dev_pl, 0..) |p, li| {
            if (p == 0) continue;
            if (pinned_layers > 0) pinned_layers -= 1;
            if (x == null or li >= x.?.lbp.len) continue;
            const bp = x.?.lbp[li];
            const m0 = bp.gu[0];
            if (s.owned_pl[li]) B.hostUnregister(m0.data[0 .. bp.gu.len * planesBytes(m0)]);
            if (s.owned_sc[li]) B.hostUnregister(std.mem.sliceAsBytes(@as([*]u16, m0.scales)[0 .. bp.gu.len * scalesBytes(m0) / 2])); // u16 count
        }
        B.freeHostRing(&s.ring);
        gpa.free(s.gu_host);
        gpa.free(s.dev_pl);
        gpa.free(s.dev_sc);
        gpa.free(s.owned_pl);
        gpa.free(s.owned_sc);
        gpa.destroy(s);
    }

    /// The device base of layer li's gate_up planes/scales, page-locking both spans on first
    /// use. Null when it must not: pages warm/xtier are moving (pinUnsafe), or the driver
    /// refuses. A span xpf already locked maps owned=false and stays mapped (xpf unregisters
    /// only at its own deinit, after decode's split is gone). The spans are unregistered here
    /// at deinit; xtier moves are refused while any mapping lives (warm.no_pin is not set by
    /// us: pinUnsafe gates the mapping, and setBudget's moves need warm.moving which the
    /// step thread holds around the split's use... see devstep: the launch is inside the
    /// step, moves happen between steps under their own lock and after a stream sync).
    fn layerDev(s: *Split, li: usize, bp: bpx.Layer) ?[2]u64 {
        if (comptime hal.metal) return null; // metal.Backend has no hostMap; init refused already
        if (s.dev_pl[li] != 0) return .{ s.dev_pl[li], s.dev_sc[li] };
        if (warm.pinUnsafe()) return null;
        const m0 = bp.gu[0];
        const pl = m0.data[0 .. bp.gu.len * planesBytes(m0)];
        const scb = @as([*]u16, m0.scales)[0 .. bp.gu.len * (scalesBytes(m0) / 2)]; // u16 count
        const pm = B.hostMap(pl) orelse return null;
        const sm = B.hostMap(std.mem.sliceAsBytes(scb)) orelse {
            if (pm.owned) B.hostUnregister(pl);
            return null;
        };
        s.dev_pl[li] = pm.dev;
        s.dev_sc[li] = sm.dev;
        s.owned_pl[li] = pm.owned;
        s.owned_sc[li] = sm.owned;
        pinned_layers += 1; // xtier moves (mremap) are refused while any mapping lives
        return .{ pm.dev, sm.dev };
    }

    /// Launch k_tl_gu for cs[0..k]. The go flag is stored last, after every launch param and
    /// ring byte is written. Returns this launch's seq (waitGu's key), or null if it never
    /// launched (the caller then runs those experts on the CPU). The launch is direct,
    /// never graph-captured: waitGu spins on `done` before any segEnd could replay a
    /// captured launch, so a captured k_tl_gu would deadlock the step thread.
    pub fn launchGu(s: *Split, li: usize, bp: bpx.Layer, cs: []const u32, k: usize, aq: []const i8, sum: []const i32, asc: []const f32, hidden: usize) ?u32 {
        if (!launchable(k) or hidden % 128 != 0 or hidden / 128 > 16 or aq.len < hidden or sum.len < 2 * (hidden / 128) or asc.len < 2 * (hidden / 128)) return null;
        const dev = s.layerDev(li, bp) orelse return null;
        const hb: [*]u8 = @ptrCast(s.ring.host_ptr.?);
        const ng = hidden / 128;
        @memcpy(hb[0..hidden], std.mem.sliceAsBytes(aq[0..hidden]));
        const hsum: [*]i32 = @ptrCast(@alignCast(hb + offSum(hidden)));
        const hasc: [*]f32 = @ptrCast(@alignCast(hb + offAsc(hidden)));
        const hids: [*]u32 = @ptrCast(@alignCast(hb + offIds(hidden)));
        const hgo: [*]volatile u32 = @ptrCast(@alignCast(hb + offGo(hidden)));
        const hdone: [*]volatile u32 = @ptrCast(@alignCast(hb + offGo(hidden) + 4));
        const htout: [*]u32 = @ptrCast(@alignCast(hb + offGo(hidden) + 8)); // unused pad (alignment)
        _ = htout;
        for (0..2 * ng) |i| {
            hsum[i] = sum[i];
            hasc[i] = asc[i];
        }
        for (cs[0..k], 0..) |e, i| hids[i] = e;
        hdone[0] = 0;
        s.seq += 1;
        if (s.seq == 0) s.seq = 1; // 0 is never a want
        const seqv = s.seq;
        const d = s.ring.dev_ptr;
        var a_pl: u64 = dev[0];
        var a_sc: u64 = dev[1];
        var pstride: u64 = @intCast(planesBytes(bp.gu[0]));
        var sstride: u64 = @intCast(scalesCount(bp.gu[0])); // u16 elements: the kernel's scales + e*sstride indexes ushort* (split_test's sc)
        var a_ids: u64 = d + offIds(hidden);
        var n_e: u32 = @intCast(k);
        var n_r: u32 = @intCast(s.rows);
        var n_g: u32 = @intCast(ng);
        var a_aq: u64 = d;
        var a_sum: u64 = d + offSum(hidden);
        var a_asc: u64 = d + offAsc(hidden);
        var a_go: u64 = d + offGo(hidden);
        var wantv: u32 = seqv;
        var a_out: u64 = d + offOut(hidden);
        var a_done: u64 = d + offGo(hidden) + 4;
        const items: u32 = @intCast((k * (s.rows / 8) + 1) / 2);
        const blocks: u32 = @min(max_blocks, @max(1, items));
        var ps = [_]?*anyopaque{ &a_pl, &a_sc, &pstride, &sstride, &a_ids, &n_e, &n_r, &n_g, &a_aq, &a_sum, &a_asc, &a_go, &wantv, &a_out, &a_done };
        // direct launch: end any open segment (sumMixed's puts would open the next one
        // right after), and keep this launch out of graph capture entirely.
        s.gpu.segEnd() catch return null;
        const graphs = s.gpu.graphs_on;
        s.gpu.graphs_on = false;
        defer s.gpu.graphs_on = graphs;
        s.gpu.launch(s.k, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, &ps) catch return null;
        hgo[0] = seqv; // last: every block spins on it before reading the ring
        s.n_gpu += k;
        return seqv;
    }

    /// Wait for seq's done flag and copy the gate_up rows into gu_host. false: it never ran.
    pub fn waitGu(s: *Split, seq: u32, hidden: usize, k: usize) bool {
        const hb: [*]u8 = @ptrCast(s.ring.host_ptr.?);
        const hdone: [*]volatile u32 = @ptrCast(@alignCast(hb + offGo(hidden) + 4));
        var spins: u32 = 0;
        while (hdone[0] != seq) {
            spins += 1;
            if (spins > 100_000_000) return false; // ~seconds: treat as never launched
            std.atomic.spinLoopHint();
        }
        @memcpy(s.gu_host[0 .. k * s.rows], @as([*]const f32, @ptrCast(@alignCast(hb + offOut(hidden))))[0 .. k * s.rows]);
        return true;
    }
};

/// act = silu(gate)*up from gu (the GPU's rows), then the down: exactly bpStep's second half,
/// pool-split into row ranges as bpx.experts does. y is [sel.len][H].
pub fn downRows(c: *const Config, bp: bpx.Layer, sel: []const u32, gu: []const f32, y: []f32, pool: ?*@import("pool.zig").Pool) void {
    const I = c.moe_inter;
    const H = c.hidden_size;
    const Job = struct {
        bp: bpx.Layer,
        sel: []const u32,
        gu: []const f32,
        y: []f32,
        I: usize,
        H: usize,
        parts: usize,
        fn work(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const e = i / j.parts;
            const m = &j.bp.dn[j.sel[e]];
            const nt = m.n_row_tiles;
            const t0 = (i % j.parts) * nt / j.parts;
            const t1 = ((i % j.parts) + 1) * nt / j.parts;
            if (t0 == t1) return;
            const g = j.gu[e * 2 * j.I ..][0 .. 2 * j.I];
            var act: [8192]f32 align(64) = undefined;
            for (act[0..j.I], g[0..j.I], g[j.I..]) |*a, gv, u| a.* = math.siluX(gv) * u;
            var aq2: [8192]i8 align(64) = undefined;
            var sum2: [8192 / bpx.ag]i32 = undefined;
            var s2: [8192 / bpx.ag]f32 = undefined;
            const n2 = j.I / bpx.ag;
            bpx.quantRot(bpx.dnSigns(j.bp), act[0..j.I], aq2[0..j.I], sum2[0..n2], s2[0..n2]);
            const v = m.tiles(t0, t1);
            bpx.xmat.gemv(&v, &aq2, &sum2, &s2, j.y[e * j.H + t0 * 8 ..].ptr);
        }
    };
    const np: usize = blk: {
        const pl = pool orelse break :blk 1;
        if (pl.threads.len == 0 or sel.len == 0) break :blk 1;
        break :blk if (pl.threads.len + 1 >= 5) 2 else @min(4, (8 + sel.len - 1) / sel.len);
    };
    var job: Job = .{ .bp = bp, .sel = sel, .gu = gu, .y = y, .I = I, .H = H, .parts = np };
    if (pool) |pl| {
        if (np > 1) {
            pl.run(sel.len * np, &job, Job.work);
            return;
        }
    }
    for (0..sel.len * np) |i| Job.work(&job, i);
}

/// The misses' rows with the split: cs[0..k] gate_up on the GPU (launched first, beside the
/// CPU's cs[k..] in full), their downs after. Rows land in moe_y in cs order: [cs.len][H].
/// aq/sum/asc is bpStep's quantization of x, shared with the full experts (computed here if
/// the caller passed none: pass x and nulls). Returns false if the GPU leg never launched
/// (cs[0..k] then ran in full too, so the rows are still right).
pub fn missRows(c: *const Config, st: *State, m: *const moe.Moe, s: ?*Split, li: usize, x: []const f32, cs: []const u32, k: usize) bool {
    const H = c.hidden_size;
    const bp = m.bp.?;
    if (cs.len == 0) return false;
    const sp = s orelse {
        _ = moe.expertRows(c, st, m, x, cs);
        return false;
    };
    sp.n_miss += cs.len;
    if (k == 0 or k > cs.len or !usable(bp)) {
        _ = moe.expertRows(c, st, m, x, cs);
        return false;
    }
    // bpStep's quantization of x (unrotated layers only; usable() refused rot)
    var aq: [8192]i8 align(64) = undefined;
    var sum: [8192 / bpx.ag]i32 = undefined;
    var asc: [8192 / bpx.ag]f32 = undefined;
    const na = H / bpx.ag;
    bpx.quantAct(x, aq[0..H], sum[0..na], asc[0..na]);
    const seq = sp.launchGu(li, bp, cs, k, aq[0..H], sum[0..na], asc[0..na], H) orelse {
        _ = moe.expertRows(c, st, m, x, cs);
        return false;
    };
    // the rest in full, beside the GPU's gate_ups; expertRows writes moe_y[0..]
    if (cs.len > k) {
        _ = moe.expertRows(c, st, m, x, cs[k..]);
        const rest = (cs.len - k) * H;
        std.mem.copyBackwards(f32, st.moe_y[k * H ..][0..rest], st.moe_y[0..rest]);
    }
    if (!sp.waitGu(seq, H, k)) {
        // the kernel never finished: recompute the split experts in full (rows 0..k).
        // expertRows(cs[0..k]) writes moe_y[0..k*H], clobbering the rest's rows when
        // k > cs.len-k, so park the rest first (or redo everything if that fails).
        const rest_n = (cs.len - k) * H;
        if (cs.len > k) {
            const tmp = st.allocator.alloc(f32, rest_n) catch {
                _ = moe.expertRows(c, st, m, x, cs);
                return false;
            };
            defer st.allocator.free(tmp);
            @memcpy(tmp, st.moe_y[k * H ..][0..rest_n]);
            _ = moe.expertRows(c, st, m, x, cs[0..k]);
            @memcpy(st.moe_y[k * H ..][0..rest_n], tmp);
        } else {
            _ = moe.expertRows(c, st, m, x, cs[0..k]);
        }
        return false;
    }
    downRows(c, bp, cs[0..k], sp.gu_host[0 .. k * 2 * c.moe_inter], st.moe_y[0 .. k * H], st.pool);
    return true;
}
