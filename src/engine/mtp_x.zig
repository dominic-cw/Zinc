//! The MTP head's routed experts as bitplane rows (Q4 gate_up and down, 128-weight groups)
//! in VRAM: one resident layer of the head's own XCache (~0.4 GB), so a draft never waits
//! on the CPU. Held while speculation drafts, given
//! back after a window of rounds with only Depth's probes (Hold).
const std = @import("std");
const sampler = @import("../tok/sampler.zig");
const bpx = @import("bpx.zig");
const xl = @import("xlayout.zig");
const xcache = @import("xcache.zig");
const placement = @import("placement.zig");
const trunk_cache = @import("trunk_cache.zig");
const Config = @import("config.zig").Config;
const Moe = @import("moe.zig").Moe;
const Pool = @import("pool.zig").Pool;
const Gpu = @import("gpu.zig").Gpu;
const Dev = @import("devstep.zig").Dev;

pub fn layout(c: *const Config) xl.Layout {
    return .{ .layers = 1, .experts = c.num_experts, .hidden = c.hidden_size, .inter = c.moe_inter, .plan = xl.Plan.uniform(.q4, .q4) };
}

/// The rows of `m` (the head's one layer), through the cache when given.
pub fn build(gpa: std.mem.Allocator, pool: ?*Pool, m: *const Moe, c: *const Config, cache: ?*trunk_cache.Cache) ![]align(64) u8 {
    const l = layout(c);
    if (!l.ok()) return error.UnsupportedShape;
    const bytes = try gpa.alignedAlloc(u8, .@"64", l.fileBytes());
    errdefer gpa.free(bytes);
    @memset(bytes, 0);
    const key = if (cache) |ch| ch.key(m.gate_up, .bp4, 128) else null;
    if (if (key) |k| cache.?.get(k, bytes.len) else null) |b| {
        @memcpy(bytes, b);
        return bytes;
    }
    const I2 = 2 * l.inter;
    const gd = try gpa.alloc(u8, l.guPlanes(0));
    defer gpa.free(gd);
    const gs = try gpa.alloc(u16, l.guScales());
    defer gpa.free(gs);
    const dd = try gpa.alloc(u8, l.dnData(0));
    defer gpa.free(dd);
    const ds = try gpa.alloc(u16, l.dnScales());
    defer gpa.free(ds);
    for (0..l.experts) |e| {
        _ = bpx.quantExpert(pool, m.gate_up, e * I2, I2, 4, null, gd, gs);
        _ = bpx.quantExpert(pool, m.down, e * l.hidden, l.hidden, 4, null, dd, ds);
        @memcpy(bytes[l.guPlanesAt(0, e)..][0..gd.len], gd);
        @memcpy(bytes[l.guScalesAt(0, e)..][0 .. 2 * gs.len], std.mem.sliceAsBytes(gs));
        @memcpy(bytes[l.dnDataAt(0, e)..][0..dd.len], dd);
        @memcpy(bytes[l.dnScalesAt(0, e)..][0 .. 2 * ds.len], std.mem.sliceAsBytes(ds));
    }
    if (key) |k| cache.?.put(k, bytes);
    return bytes;
}

/// The plan reserved the head's experts a resident layer (placement.mtp_x), unless
/// ZINC_MTP_XHOST keeps them on the CPU. No plan (a bench, a test) counts as planned:
/// Hold alone then decides, as before. Callers gate on this before creating a Hold.
pub fn planned() bool {
    if (std.c.getenv("ZINC_MTP_XHOST") != null) return false;
    return if (placement.current) |p| p.vram == null or p.mtp_x else true;
}

/// VRAM of the head's experts as one resident layer.
pub fn gpuBytes(c: *const Config) u64 {
    return xcache.XCache.slotBytes(c.hidden_size, c.moe_inter) * c.num_experts;
}

/// The head's experts into VRAM for its device step d (between steps).
pub fn take(gpa: std.mem.Allocator, d: *Dev, bp: bpx.Layer, c: *const Config) !void {
    if (d.xc != null) return;
    if (!d.gpu.act8 or !bpx.cacheable(bp)) return error.Unsupported;
    var o = xcache.envOpts();
    o.res_layers = 1;
    const x = (try xcache.XCache.init(gpa, d.gpu, 1, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, o)) orelse return error.Unsupported;
    errdefer x.deinit();
    try x.makeResident(0, bp, .mtp); // the plan's mtp row has them (placement.mtp_bytes)
    d.xc = x;
    d.xpf_off = false; // prefill's experts ask again: they run from this layer
}

/// Back to the CPU's rows (between steps).
pub fn give(d: *Dev) void {
    const x = d.xc orelse return;
    if (d.xpf) |p| p.deinit(); // (reads this layer's slots)
    d.xpf = null;
    d.ahead.detach(); // the prefetcher stops reading this cache's slot_of before it is freed
    d.xc = null;
    x.deinit();
}

/// When to hold the experts in VRAM, shared by every slot's copy of the head: per window
/// of rounds, the share that drafted (Depth's probes alone are 1 in 8) and a head entry's
/// time in each state; held but not 5% faster: given back, not taken for `cool` windows.
pub const Hold = struct {
    rounds: u32 = 0,
    drafted: u32 = 0,
    ms: [2]f64 = .{ 0, 0 }, // a head entry's wall ms: on the CPU, held
    wall: u64 = 0, // this window's head entries (every slot's): ns, count
    entries: u64 = 0,
    cool: u32 = 0,
    pub const window = 128;
    pub const give_below = 0.2; // share of rounds that drafted
    pub const take_above = 0.3;
    pub const cool_windows = 16;

    pub const Do = enum { keep, take, give };

    /// A head entry took ns (any slot's).
    pub fn add(h: *Hold, ns: u64) void {
        h.wall += ns;
        h.entries += 1;
    }

    /// A round went by.
    pub fn round(h: *Hold, drafted: bool, held: bool) Do {
        h.rounds += 1;
        h.drafted += @intFromBool(drafted);
        if (h.rounds < window) return .keep;
        const share = @as(f64, @floatFromInt(h.drafted)) / window;
        if (h.entries > 0) {
            const v = @as(f64, @floatFromInt(h.wall)) / 1e6 / @as(f64, @floatFromInt(h.entries));
            const m = &h.ms[@intFromBool(held)];
            m.* = if (m.* == 0) v else m.* + 0.5 * (v - m.*);
        }
        h.rounds = 0;
        h.drafted = 0;
        h.wall = 0;
        h.entries = 0;
        if (held and share < give_below) return .give;
        if (held and h.ms[0] > 0 and h.ms[1] > 0.95 * h.ms[0]) {
            h.cool = cool_windows;
            return .give;
        }
        if (!held and h.cool > 0) {
            h.cool -= 1;
            return .keep;
        }
        if (!held and share > take_above) return .take;
        return .keep;
    }
};

/// Free VRAM covers `need` (and a head still to upload) past the margin zn keeps: with
/// serve's expert cache, the controller's keep, the cache giving back now the rest when it
/// holds that much (xadapt.mtpGrant); else the operator's keep or half placement's headroom.
/// Short: placement.mtp_want keeps the cache from growing into it, and the head waits.
pub fn room(gpu: *Gpu, need: u64) bool {
    const want = need + placement.mtp_pending;
    const xadapt = @import("xadapt.zig");
    const ok = if (xadapt.active != null) xadapt.mtpGrant(want) else gpu.freeVram() >= want + (placement.keepSet() orelse placement.headroom / 2);
    placement.mtp_want.store(if (ok) 0 else need, .monotonic);
    return ok;
}

test "Hold: gives back when only probes draft or when held is not faster" {
    var h: Hold = .{};
    var d: Hold.Do = .keep;
    const W = struct {
        // two slots' entries interleaved, as serve's slots share one Hold
        fn run(hh: *Hold, every: usize, held: bool, ms: u64) Hold.Do {
            var r: Hold.Do = .keep;
            for (0..Hold.window) |i| {
                hh.add(ms * std.time.ns_per_ms);
                hh.add(ms * std.time.ns_per_ms);
                r = hh.round(i % every == 0, held);
            }
            return r;
        }
    };
    try std.testing.expectEqual(.give, W.run(&h, 8, true, 1)); // probes only
    try std.testing.expectEqual(.keep, W.run(&h, 8, false, 2));
    try std.testing.expectEqual(.take, W.run(&h, 2, false, 2));
    try std.testing.expectEqual(.keep, W.run(&h, 4, true, 1)); // held, faster
    // held but no faster: given back and left on the CPU for a while
    d = W.run(&h, 2, true, 2);
    d = W.run(&h, 2, true, 3);
    try std.testing.expectEqual(.give, d);
    try std.testing.expectEqual(.keep, W.run(&h, 2, false, 2));
}

test "bitplane head experts: drafts close to the BF16 ones" {
    const engine = @import("model.zig");
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var parsed = try std.json.parseFromSlice(std.json.Value, a, engine.testdata.config, .{});
    const tc = parsed.value.object.getPtr("text_config").?;
    inline for (.{ .{ "hidden_size", 128 }, .{ "moe_intermediate_size", 128 }, .{ "num_experts", 16 } }) |kv| try tc.object.put(a, kv[0], .{ .integer = kv[1] });
    const cfg = try engine.Config.parse(a, try std.json.Stringify.valueAlloc(a, parsed.value, .{}));
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    const lm = try a.alloc(u16, cfg.vocab_size * cfg.hidden_size);
    for (lm) |*w| w.* = @import("../pack/safetensors.zig").f32ToBf16(r.floatNorm(f32) * 0.05);
    const m: @import("mat.zig").Mat = .{ .enc = .bf16, .rows = cfg.vocab_size, .cols = cfg.hidden_size, .data = std.mem.sliceAsBytes(lm) };
    var base: engine.Model = undefined;
    base.cfg = cfg;
    base.embed = m;
    base.lm_head = m;
    var ck = engine.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try @import("mtp.zig").tinyMtpFile(a, cfg));
    var heads: [2]engine.Mtp = undefined;
    for (&heads) |*h| h.* = try engine.Mtp.init(gpa, &base, &ck);
    defer for (&heads) |*h| h.deinit();
    try heads[1].bitplaneExperts(null);
    heads[1].decoder.layers[0].moe.bp = heads[1].bp; // the rows on the CPU
    const W = heads[0].state.streams.len;
    const hid = try a.alloc(f32, W);
    var err: f64 = 0;
    var mag: f64 = 0;
    for (0..6) |pos| {
        for (hid) |*v| v.* = r.floatNorm(f32);
        const t: u32 = @intCast(r.uintLessThan(usize, cfg.vocab_size));
        const want = try a.dupe(f32, try heads[0].draftLogits(hid, t, pos));
        const got = try heads[1].draftLogits(hid, t, pos);
        for (want, got) |x, y| {
            err += @abs(x - y);
            mag += @abs(x);
        }
    }
    try std.testing.expect(err < 0.1 * mag);

    // on the GPU: the head's device step with its experts in VRAM, then given back
    const gpu = Gpu.init(gpa, 0) catch return;
    defer gpu.deinit();
    try gpu.uploadQ8(m);
    var h = try engine.Mtp.init(gpa, &base, &ck);
    defer h.deinit();
    try h.bitplaneExperts(null);
    h.useGpu(gpu);
    if (h.dev == null) return error.SkipZigTest;
    // no plan here counts as planned (mtp_x.planned): taken at load, not by Hold
    try std.testing.expect(h.x_planned and h.expertsHeld());
    // the ledger has the head's resident experts as mtp (the plan's row), not as experts
    const tag = @import("../gpu/hal.zig").ledger.of(h.dev.?.xc.?.res[0]).?;
    try std.testing.expectEqual(@import("../mem/mem.zig").Vram.mtp, tag.acct);
    try std.testing.expectEqual(gpuBytes(&cfg), tag.bytes);
    const t: u32 = 7;
    const on = try a.dupe(f32, try h.draftLogits(hid, t, 0));
    try std.testing.expectEqual(0, h.state.step_prof.moe); // no CPU experts
    var buf: [160]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try h.where(&w);
    try std.testing.expect(std.mem.startsWith(u8, w.buffered(), "zn: MTP head: its own device step, attention on the ") and std.mem.endsWith(u8, w.buffered(), "routed experts in VRAM\n"));
    try h.truncate(0);
    h.giveExperts();
    try std.testing.expect(!h.expertsHeld() and h.decoder.layers[0].moe.bp == null);
    h.decoder.layers[0].moe.bp = h.bp; // the same rows on the CPU
    const off = try h.draftLogits(hid, t, 0);
    try std.testing.expect(h.state.step_prof.moe > 0); // the CPU's rows ran
    try std.testing.expectEqual(sampler.argmax(on), sampler.argmax(off)); // greedy drafts identical
    err = 0;
    mag = 0;
    for (on, off) |x, y| {
        err += @abs(x - y);
        mag += @abs(y);
    }
    std.debug.print("head experts in VRAM vs the CPU's rows: relative L1 {e:.2}\n", .{err / mag});
    try std.testing.expect(err < 0.02 * mag);
    // planned but given back: the line says so, and roundDone retakes (never hands back)
    var buf2: [160]u8 = undefined;
    var w2: std.Io.Writer = .fixed(&buf2);
    try h.where(&w2);
    try std.testing.expect(std.mem.endsWith(u8, w2.buffered(), "routed experts on the host (no room yet)\n"));
    h.roundDone(false);
    try std.testing.expect(h.expertsHeld());
    h.roundDone(true);
    try std.testing.expect(h.expertsHeld() and h.x_planned);
}

test "unplanned plan (no room) and ZINC_MTP_XHOST=1: no Hold, experts never held" {
    const engine = @import("model.zig");
    const gpa = std.testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var parsed = try std.json.parseFromSlice(std.json.Value, a, engine.testdata.config, .{});
    const tc = parsed.value.object.getPtr("text_config").?;
    inline for (.{ .{ "hidden_size", 128 }, .{ "moe_intermediate_size", 128 }, .{ "num_experts", 16 } }) |kv| try tc.object.put(a, kv[0], .{ .integer = kv[1] });
    const cfg = try engine.Config.parse(a, try std.json.Stringify.valueAlloc(a, parsed.value, .{}));
    var base: engine.Model = undefined;
    base.cfg = cfg;
    var ck = engine.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try @import("mtp.zig").tinyMtpFile(a, cfg));
    // (a,b) act like the GPU test above: shared lm/embed rows sized for the head
    const lm = try a.alloc(u16, cfg.vocab_size * cfg.hidden_size);
    @memset(lm, 0);
    const m: @import("mat.zig").Mat = .{ .enc = .bf16, .rows = cfg.vocab_size, .cols = cfg.hidden_size, .data = std.mem.sliceAsBytes(lm) };
    base.embed = m;
    base.lm_head = m;
    try gpu.uploadQ8(m);
    // both scenarios in one head factory, freed each time
    const Head = struct {
        fn make(g: std.mem.Allocator, ar: std.mem.Allocator, b: *engine.Model, c: *engine.Checkpoint, gp: *Gpu) !engine.Mtp {
            _ = ar;
            var h = try engine.Mtp.init(g, b, c);
            try h.bitplaneExperts(null);
            h.useGpu(gp);
            if (h.dev == null) return error.SkipZigTest;
            return h;
        }
        fn free(h: *engine.Mtp) void {
            h.giveExperts();
            h.deinit();
        }
    };
    const saved = placement.current;
    defer placement.current = saved;
    {
        // no-room plan: vram set, mtp_x false -> planned() false
        placement.current = .{ .vram = 1 << 30, .mtp_bytes = 1, .mtp_x = false };
        const want0 = placement.mtp_want.load(.monotonic);
        var h = try Head.make(gpa, a, &base, &ck, gpu);
        defer Head.free(&h);
        try std.testing.expect(!engine.Mtp.xPlanned() and !h.x_planned and h.hold == null and !h.expertsHeld());
        for (0..300) |_| h.roundDone(true); // >128 drafted rounds: still nothing
        try std.testing.expect(!h.expertsHeld() and placement.mtp_want.load(.monotonic) == want0);
    }
    {
        // ZINC_MTP_XHOST=1: env vetoes planned() even with no plan at all
        const c_env = struct {
            extern "c" fn setenv(n: [*:0]const u8, v: [*:0]const u8, o: c_int) c_int;
            extern "c" fn unsetenv(n: [*:0]const u8) c_int;
        };
        _ = c_env.setenv("ZINC_MTP_XHOST", "1", 1);
        defer _ = c_env.unsetenv("ZINC_MTP_XHOST");
        placement.current = null;
        const want0 = placement.mtp_want.load(.monotonic);
        var h = try Head.make(gpa, a, &base, &ck, gpu);
        defer Head.free(&h);
        try std.testing.expect(!engine.Mtp.xPlanned() and !h.x_planned and h.hold == null and !h.expertsHeld());
        for (0..300) |_| h.roundDone(true);
        try std.testing.expect(!h.expertsHeld() and placement.mtp_want.load(.monotonic) == want0);
    }
}

test "on the GPU: head experts that fail to load after their room was given are not tried again each round" {
    const engine = @import("model.zig");
    const hal = @import("../gpu/hal.zig");
    const gpa = std.testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var parsed = try std.json.parseFromSlice(std.json.Value, a, engine.testdata.config, .{});
    const tc = parsed.value.object.getPtr("text_config").?;
    inline for (.{ .{ "hidden_size", 128 }, .{ "moe_intermediate_size", 128 }, .{ "num_experts", 16 } }) |kv| try tc.object.put(a, kv[0], .{ .integer = kv[1] });
    const cfg = try engine.Config.parse(a, try std.json.Stringify.valueAlloc(a, parsed.value, .{}));
    var base: engine.Model = undefined;
    base.cfg = cfg;
    var ck = engine.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try @import("mtp.zig").tinyMtpFile(a, cfg));
    const lm = try a.alloc(u16, cfg.vocab_size * cfg.hidden_size);
    @memset(lm, 0);
    const m: @import("mat.zig").Mat = .{ .enc = .bf16, .rows = cfg.vocab_size, .cols = cfg.hidden_size, .data = std.mem.sliceAsBytes(lm) };
    base.embed = m;
    base.lm_head = m;
    try gpu.uploadQ8(m);
    const saved = placement.current;
    defer placement.current = saved;
    placement.current = null; // no plan: planned, roundDone (re)takes
    var h = try engine.Mtp.init(gpa, &base, &ck);
    defer h.deinit();
    try h.bitplaneExperts(null);
    h.useGpu(gpu);
    if (h.dev == null) return error.SkipZigTest;
    defer h.giveExperts();
    h.giveExperts();
    // the room is there (no adapter: free VRAM), the layer's allocation is refused
    const need = gpuBytes(&cfg);
    hal.refuse_above = need - 1;
    defer hal.refuse_above = null;
    h.roundDone(true);
    try std.testing.expect(!h.expertsHeld());
    const ops = hal.ledger.ops.load(.monotonic);
    for (0..5) |_| h.roundDone(true);
    try std.testing.expect(!h.expertsHeld());
    try std.testing.expectEqual(ops, hal.ledger.ops.load(.monotonic)); // no VRAM touched again
}
