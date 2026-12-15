//! A short chunk's routed experts through the VRAM expert cache (audit 1211 B4): under
//! xpf's 256 tokens prefill ran every expert on the CPU and never consulted the cache
//! decode had filled. Same split as a decode round (round_x.mixed): hits and resident
//! experts on the GPU, misses on the CPU while they run, each row summed in routing
//! order, so no bit changes. Opt-in (ZINC_PF_XCACHE=1) until measured: lookups peek (no LFU,
//! hit/miss or candidate bookkeeping), so decode policy after a prompt is as with it off
//! (review-b18 finding 3: counting moved printed hits 84% -> 28%, tiny model).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const Dev = @import("devstep.zig").Dev;
const State = @import("state.zig").State;
const Config = @import("config.zig").Config;
const Gpu = @import("gpu.zig").Gpu;
const bpx = @import("bpx.zig");
const moe = @import("moe.zig");
const prefill = @import("prefill.zig");
const round_x = @import("round_x.zig");
const xcache = @import("xcache.zig");
const pf_warm = @import("pf_warm.zig");
const Ptr = hal.DevPtr;
const off = Dev.off;

/// Hits served from VRAM by short-prefill chunks (tests check the path ran).
pub var hits: u64 = 0;
/// Tests: force the path on or off whatever ZINC_PF_XCACHE says.
pub var override: ?bool = null;

pub fn enabled() bool {
    if (override) |o| return o;
    const v = libc.getenv("ZINC_PF_XCACHE") orelse return false;
    return std.mem.span(v)[0] == '1';
}

/// round_x.Scratch for chunks of up to cap rows, made on first use and freed by deinit.
pub const Scratch = struct {
    rx: ?round_x.Scratch = null,
    owned: std.ArrayList(Ptr) = .empty,
    failed: bool = false,

    /// get as a bool: false, and the CPU path for the rest of the prompt, if VRAM refuses
    /// it (cap: at most the 255 rows this path takes, ~34 MB at H 2048).
    pub fn ok(s: *Scratch, d: *Dev, a: std.mem.Allocator, H: usize, cap: usize) bool {
        if (s.failed) return false;
        _ = s.get(d, a, H, cap) catch {
            s.failed = true;
            return false;
        };
        return true;
    }

    fn alloc(s: *Scratch, gpu: *Gpu, gpa: std.mem.Allocator, n: usize) !Ptr {
        try s.owned.ensureUnusedCapacity(gpa, 1);
        const p = try gpu.allocFor(.scratch, n);
        s.owned.appendAssumeCapacity(p);
        return p;
    }

    pub fn get(s: *Scratch, d: *Dev, a: std.mem.Allocator, H: usize, cap: usize) !*round_x.Scratch {
        if (s.rx) |*r| {
            std.debug.assert(r.cap >= cap);
            return r;
        }
        const A = struct {
            s: *Scratch,
            gpu: *Gpu,
            a: std.mem.Allocator,
            pub fn alloc(t: @This(), _: *Dev, n: usize) !Ptr {
                return t.s.alloc(t.gpu, t.a, n);
            }
        };
        s.rx = try round_x.Scratch.make(A{ .s = s, .gpu = d.gpu, .a = a }, d, a, H, cap);
        return &s.rx.?;
    }

    pub fn deinit(s: *Scratch, d: *Dev, a: std.mem.Allocator) void {
        if (s.rx) |r| a.free(r.host);
        for (s.owned.items) |p| d.gpu.freeDev(p);
        s.owned.deinit(a);
        s.* = .{};
    }
};

/// The cache can serve layer li of this state (round_x.plan's cached/resident arms).
pub fn usable(d: *Dev, c: *const Config, st: *const State, mo: anytype, li: usize) bool {
    if (!enabled() or d.dfr != null) return false;
    const x = d.xc orelse return false;
    if (st.bf16_experts or mo.bp == null or !bpx.cacheable(mo.bp.?) or !d.gpu.act8) return false;
    if (c.hidden_size % 64 != 0 or c.top_k > xcache.max_hits) return false;
    if (st.trace != null or st.route_hist != null or st.min_expert_w != 0 or st.ptrace) return false;
    return x.resident(li) or (x.quota > 0 and x.region.mapped > 0);
}

/// Layer li's routed experts for n rows into b.y (d.pf.y): x and the logits are on the
/// host already (ch.xs, ch.mb.logits), x also on the device (b.x, the caller's). The
/// caller uploads the sum. Returns how many expert uses the GPU served.
pub fn run(d: *Dev, c: *const Config, st: *State, mo: anytype, li: usize, n: usize, ch: *prefill.Chunk, b: anytype, rx: *round_x.Scratch) !u64 {
    const H = c.hidden_size;
    const x = d.xc.?;
    const bp = mo.bp.?;
    x.setLayer(bp); // no note(): prefill is left out of the decode hit rate, as mixed's peek
    moe.routeBatch(c, li, &ch.mb, n);
    if (st.routes) |g| g.put(li, n, ch.mb.sel, c.top_k);
    try quant(d, rx, bp, H, n);
    const R = struct {
        d: *Dev,
        x: *xcache.XCache,
        rx: *round_x.Scratch,
        bp: bpx.Layer,
        H: usize,
        pub const prequant = true;
        pub fn row(r: @This(), i: usize) ![2]Ptr {
            return rowX(r.d, r.x, r.rx, r.bp, r.H, i);
        }
    };
    const got = try round_x.mixed(d, x, rx, c, st, mo, li, &ch.mb, n, ch.xs[0 .. n * H], x.resident(li), false, R{ .d = d, .x = x, .rx = rx, .bp = bp, .H = H }, b.y);
    hits += got;
    return got;
}

/// pf_warm's mask for the experts the CPU will read: the routed ones but those a slot holds;
/// false on a resident layer (VRAM serves all of it). Reading VRAM's experts from the file
/// would only take the disk from the misses.
pub fn cpuMask(x: *const xcache.XCache, li: usize, logits: []const f32, n: usize, k: usize, E: usize, mask: *pf_warm.Mask) bool {
    if (x.resident(li)) return false;
    mask.* = @splat(0);
    pf_warm.routed(logits, n, k, E, mask);
    for (0..E) |e| if (x.s.slot_of[li * x.experts + e] >= 0) {
        mask[e / 64] &= ~(@as(u64, 1) << @intCast(e % 64));
    };
    return true;
}

/// pf_warm.Warm.layer for this path: only what cpuMask leaves.
pub fn warm(w: *pf_warm.Warm, io: std.Io, x: *const xcache.XCache, li: usize, bp: bpx.Layer, logits: []const f32, n: usize, k: usize) void {
    var mask: pf_warm.Mask = undefined;
    if (bp.gu.len > mask.len * 64) return; // (layer() posts nothing past pf_warm's max_e either)
    if (cpuMask(x, li, logits, n, k, bp.gu.len, &mask)) w.post(io, li, bp, &mask);
}

/// Every row's x as int8 per 64 in one launch, as round_x.quant (rotated x is per row).
fn quant(d: *Dev, rx: *round_x.Scratch, bp: bpx.Layer, H: usize, n: usize) !void {
    if (bp.rot != null) return;
    if (rx.k_quant == null) rx.k_quant = try d.gpu.func("k_xe_quant");
    var px = d.pf.x;
    var pq = rx.xq;
    var ps = rx.xs;
    var cols: u32 = @intCast(n * H);
    var a = [_]?*anyopaque{ &px, &pq, &ps, &cols };
    try d.gpu.launch(rx.k_quant, .{ @intCast((n * H / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &a);
}

/// Row r's int8 x (R x for rotated experts, made into the rotation's buffers).
fn rowX(d: *Dev, x: *xcache.XCache, rx: *round_x.Scratch, bp: bpx.Layer, H: usize, r: usize) ![2]Ptr {
    if (bp.rot) |rt| {
        try x.rot.?.x(off(d.pf.x, r * H), rt.gu_seed);
        x.rot_seed = rt.dn_seed;
        return .{ x.rot.?.xq, x.rot.?.xs };
    }
    return .{ rx.xq + r * H, off(rx.xs, r * H / 64) };
}

test "cpuMask: no read-ahead for a resident layer or an expert a slot holds" {
    const t = std.testing;
    var x: xcache.XCache = undefined;
    x.experts = 8;
    x.res = &.{};
    var slot_of: [16]i32 = @splat(-1);
    x.s.slot_of = &slot_of;
    var lg = [_]f32{ 9, 8, 7, 0, 0, 0, 0, 0 }; // one row: experts 0, 1, 2
    var m: pf_warm.Mask = undefined;
    try t.expect(cpuMask(&x, 1, &lg, 1, 3, 8, &m) and m[0] == 0b111);
    slot_of[8 + 1] = 0; // layer 1's expert 1 in a slot
    try t.expect(cpuMask(&x, 1, &lg, 1, 3, 8, &m) and m[0] == 0b101);
    var res = [_]hal.DevPtr{ 0, 4096 };
    x.res = &res;
    try t.expect(!cpuMask(&x, 1, &lg, 1, 3, 8, &m));
}

test {
    _ = @import("pf_xcache_test.zig");
}
