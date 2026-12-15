//! Decode is a function of the tokens: identical runs from fresh states give the same logits
//! bit for bit, with the VRAM expert cache filling and evicting, whatever its size or policy
//! (its kernels replay the CPU's, xexact.cuh), and whatever the threads.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const qwen4 = @import("model.zig");
const offload = @import("offload.zig");
const xcache = @import("xcache.zig");
const bpx = @import("bpx.zig");
const Pool = @import("pool.zig").Pool;
const tiny = @import("testdata.zig");
const safetensors = @import("../pack/safetensors.zig");

/// The tiny model at hidden 128, expert width 128 (whole bitplane groups), with Q4ZB experts.
pub const Wide = struct {
    /// Experts a token (of 8); defer_test raises it to defer up to 4.
    pub var top_k: usize = 3;
    arena: std.heap.ArenaAllocator,
    ckpt: qwen4.Checkpoint,
    model: qwen4.Model,

    pub fn init(w: *Wide) !void {
        const gpa = testing.allocator;
        w.arena = .init(gpa);
        errdefer w.arena.deinit();
        const a = w.arena.allocator();
        var cfg = try std.mem.replaceOwned(u8, a, tiny.config, "\"hidden_size\": 48", "\"hidden_size\": 128");
        cfg = try std.mem.replaceOwned(u8, a, cfg, "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 128");
        cfg = try std.mem.replaceOwned(u8, a, cfg, "\"num_experts_per_tok\": 3", try std.fmt.allocPrint(a, "\"num_experts_per_tok\": {d}", .{top_k}));
        w.ckpt = qwen4.Checkpoint.init(gpa);
        errdefer w.ckpt.deinit();
        try w.ckpt.addSafetensors(try widen(a));
        w.model = try qwen4.Model.init(gpa, &w.ckpt, cfg);
        errdefer w.model.deinit();
        const l = bpx.Layout.forModel(&w.model);
        const bytes = try a.alignedAlloc(u8, .@"64", l.fileBytes());
        @memset(bytes, 0);
        const Sink = struct {
            buf: []u8,
            pub fn put(s: *@This(), at: usize, d: []const u8) !void {
                @memcpy(s.buf[at..][0..d.len], d);
            }
        };
        var sink: Sink = .{ .buf = bytes };
        _ = try bpx.fillRot(gpa, null, &w.model, null, rotate_seed, false, &sink, null);
        try bpx.attach(&w.model, bytes);
    }

    pub fn deinit(w: *Wide) void {
        w.model.deinit();
        w.ckpt.deinit();
        w.arena.deinit();
    }
};

/// The tiny checkpoint with 48 -> 128 and the experts' 20 -> 128, random weights.
pub fn widen(a: std.mem.Allocator) ![]u8 {
    var ck = qwen4.Checkpoint.init(testing.allocator);
    defer ck.deinit();
    try ck.addSafetensors(tiny.model);
    var names: std.ArrayList([]const u8) = .empty;
    var it = ck.map.keyIterator();
    while (it.next()) |k| try names.append(a, k.*);
    std.mem.sort([]const u8, names.items, {}, struct {
        fn f(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.f);
    var hdr: std.Io.Writer.Allocating = .init(a);
    var data: std.ArrayList(u8) = .empty;
    var prng = std.Random.DefaultPrng.init(0x21a);
    try hdr.writer.writeByte('{');
    for (names.items, 0..) |n, i| {
        const t = ck.get(n).?;
        const ex = std.mem.indexOf(u8, n, ".mlp.experts.") != null;
        const shape = try a.dupe(usize, t.shape);
        for (shape) |*d| d.* = switch (d.*) {
            48 => 128,
            192 => 512,
            20, 40 => if (ex) d.* * 128 / 20 else d.*,
            else => d.*,
        };
        const start = data.items.len;
        if (t.dtype == .i64) try data.appendSlice(a, t.data) else {
            var count: usize = 1;
            for (shape) |d| count *= d;
            for (0..count) |_| {
                const v = safetensors.f32ToBf16(prng.random().floatNorm(f32) * 0.1);
                try data.appendSlice(a, std.mem.asBytes(&v));
            }
        }
        if (i > 0) try hdr.writer.writeByte(',');
        try hdr.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ n, if (t.dtype == .i64) "I64" else "BF16" });
        try std.json.Stringify.value(shape, .{}, &hdr.writer);
        try hdr.writer.print(",\"data_offsets\":[{d},{d}]}}", .{ start, data.items.len });
    }
    try hdr.writer.writeByte('}');
    const h = hdr.written();
    const out = try a.alloc(u8, 8 + h.len + data.items.len);
    std.mem.writeInt(u64, out[0..8], h.len, .little);
    @memcpy(out[8..][0..h.len], h);
    @memcpy(out[8 + h.len ..], data.items);
    return out;
}

const n_tok = 96;
var bf16_experts = false;
var all_resident = false; // every layer's experts in VRAM instead of slots
pub var cache_opts: @import("xslots.zig").Opts = .{};
pub var resident_mask: u64 = 0; // these layers' experts in VRAM (defer_test.zig)
/// The last run's deferral counts: layers kicked, sums landed, landed wrong (defer_test.zig).
pub var last_dfr: [3]u64 = .{ 0, 0, 0 };
/// The last run's GPU-routed layers and, of them, those with every expert cached (xroute.zig).
pub var last_xr: [2]u64 = .{ 0, 0 };
pub var last_xr_made = false;
/// The last run's host round trips (Gpu.trips: upload-launch-download-wait).
pub var last_trips: u64 = 0;
/// The last run's misses whose expert ran from mapped host memory (xroute.loop).
pub var last_host_misses: u64 = 0;
pub var rotate_seed: ?u64 = null; // Wide's experts Hadamard-rotated (`quant --rotate`)
/// Expert deferral for run's device step (defer_test.zig).
pub var dfr: ?struct { k: usize, minw: f32 = 0, threads: usize = 0, same: bool = false } = null;

pub fn tokens() [n_tok]u32 {
    var t: [n_tok]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xde7);
    for (&t) |*v| v.* = prng.random().uintLessThan(u32, 320);
    return t;
}

/// Every position's logits from a fresh state (and a fresh device step with `slots` cache
/// slots a layer, 0 for none, when gpu is set).
pub fn run(w: *Wide, gpu: ?*Gpu, pool: ?*Pool, slots: usize, stats: ?*[2]u64) ![]f32 {
    return runN(w, gpu, pool, slots, stats, n_tok);
}

/// run over the first n of tokens(), with the host round trips in last_trips.
pub fn runN(w: *Wide, gpu: ?*Gpu, pool: ?*Pool, slots: usize, stats: ?*[2]u64, n: usize) ![]f32 {
    const gpa = testing.allocator;
    const trips0 = if (gpu) |g| g.trips else 0;
    const m = &w.model;
    const V = m.cfg.vocab_size;
    var st = try qwen4.State.init(gpa, m);
    defer st.deinit();
    st.pool = pool;
    st.bf16_experts = bf16_experts;
    var dev: ?*qwen4.devstep.Dev = null;
    defer if (dev) |d| d.deinit();
    if (gpu) |g| {
        st.gpu = g;
        const d = try qwen4.devstep.Dev.init(gpa, g, m);
        dev = d;
        if (dfr) |o| {
            d.dfr = try @import("defer.zig").Defer.create(gpa, o.k, o.minw, o.threads);
            d.dfr.?.same_layer = o.same;
        }
        if (d.xc) |x| x.deinit();
        d.xc = null;
        const c = &m.cfg;
        const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
        if (slots > 0) d.xc = try xcache.XCache.init(gpa, g, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, slots * m.layers.len * sb, c.top_k, cache_opts);
        if (slots > 0) try testing.expectEqual(slots, d.xc.?.quota);
        if (resident_mask != 0) {
            d.xc = try xcache.XCache.init(gpa, g, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{});
            for (m.layers, 0..) |*l, li| if (resident_mask >> @intCast(li) & 1 != 0) try d.xc.?.makeResident(li, l.moe.bp.?, .experts);
        }
        if (all_resident) {
            d.xc = try xcache.XCache.init(gpa, g, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{});
            for (m.layers, 0..) |*l, li| if (bpx.cacheable(l.moe.bp.?)) try d.xc.?.makeResident(li, l.moe.bp.?, .experts);
        }
        if (d.xc) |x| if (m.layers[0].moe.bp.?.rot != null) {
            x.rot = try @import("xrot.zig").XRot.init(gpa, g, c.hidden_size, c.moe_inter) orelse return error.SkipZigTest;
        };
        try d.push(&st);
        st.dev = d;
    }
    const out = try gpa.alloc(f32, n * V);
    errdefer gpa.free(out);
    const toks = tokens();
    for (toks[0..n], 0..) |t, i| @memcpy(out[i * V ..][0..V], (try m.step(&st, t, true)).?);
    last_trips = if (gpu) |g| g.trips - trips0 else 0;
    if (dev) |d| if (d.dfr) |f| {
        last_dfr = .{ f.kicked, f.landed, f.wrong };
    };
    if (dev) |d| if (stats) |s| {
        s.* = .{ d.xc.?.s.hits, d.xc.?.s.fills };
    };
    last_host_misses = if (dev) |d| if (d.xr) |r| r.misses else 0 else 0;
    last_xr = if (dev) |d| if (d.xr) |r| .{ r.routed, r.all_hit } else .{ 0, 0 } else .{ 0, 0 };
    last_xr_made = if (dev) |d| d.xr != null else false;
    return out;
}

test "decode with the expert cache filling and evicting is the same run to run, bit for bit" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    try testing.expect(qwen4.devstep.allResident(gpu, &w.model));
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    var s: [2]u64 = undefined;
    const a = try run(&w, gpu, pool, 2, &s);
    defer gpa.free(a);
    // the cache was busy: hits, and more fills than slots (evictions)
    try testing.expect(s[0] > 50 and s[1] > 2 * w.model.layers.len);
    for (0..3) |_| {
        const b = try run(&w, gpu, pool, 2, null);
        defer gpa.free(b);
        try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(a)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(b)));
    }
    try testing.expect(!gpu.failed);
}

fn sameBits(a: []const f32, b: []const f32) !void {
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(a)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(b)));
}

/// Cache off, then on at 1, 2, 3 and 8 slots, both policies: one set of logits.
fn cacheOnOff(seed: ?u64) !void {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    rotate_seed = seed;
    defer rotate_seed = null;
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    const off = try run(&w, gpu, pool, 0, null);
    defer gpa.free(off);
    defer cache_opts = .{};
    for ([_]usize{ 1, 2, 3, 8 }) |slots| for ([_]@import("xslots.zig").Opts{ .{}, .{ .policy = .lru2, .fills = 2 } }) |o| {
        cache_opts = o;
        var s: [2]u64 = undefined;
        const on = try run(&w, gpu, pool, slots, &s);
        defer gpa.free(on);
        try testing.expect(s[0] > 0); // experts ran on the GPU
        try sameBits(off, on);
    };
    try testing.expect(!gpu.failed);
}

test "decode with the expert cache on is decode with it off, bit for bit, at any size" {
    try cacheOnOff(null);
}

test "rotated experts: the cache on or off gives the same logits bit for bit" {
    try cacheOnOff(0x5eed);
}

test "decode is the same with the expert prefetch on and off, bit for bit" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    const prefetch = @import("prefetch.zig");
    defer prefetch.force = null;
    const a = try run(&w, gpu, pool, 2, null);
    defer gpa.free(a);
    const made = prefetch.made;
    for ([_]prefetch.Opts{ .{ .min_pct = 0, .stats = true }, .{ .threads = 0, .stats = true }, .{ .mode = .hint, .min_pct = 100 } }) |o| {
        prefetch.force = o;
        const b = try run(&w, gpu, pool, 2, null);
        defer gpa.free(b);
        try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(a)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(b)));
    }
    try testing.expectEqual(made + 3, prefetch.made);
}

test "decode on the CPU is the same with one thread or several, bit for bit" {
    const gpa = testing.allocator;
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const a = try run(&w, null, null, 0, null);
    defer gpa.free(a);
    for ([_]usize{ 2, 5 }) |n| {
        const pool = try Pool.create(gpa, testing.io, n);
        defer pool.destroy();
        const b = try run(&w, null, pool, 0, null);
        defer gpa.free(b);
        try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(a)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(b)));
    }
}

test "decode on the CPU gives the same logits with every kernel table, bit for bit" {
    const gpa = testing.allocator;
    const kern = @import("../cpu/kern.zig");
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const prev = kern.active();
    defer kern.use(prev);
    kern.use(&kern.scalar);
    const want = try run(&w, null, null, 0, null); // the oracles, one expert a task
    defer gpa.free(want);
    // 4 threads: top_k 3 runs as 3 row parts an expert (moe.defaultParts)
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    var buf: [5]*const kern.Table = undefined;
    for (kern.available(&buf)) |k| {
        kern.use(k);
        const got = try run(&w, null, pool, 0, null);
        defer gpa.free(got);
        sameBits(want, got) catch |e| {
            std.debug.print("table {s}\n", .{@tagName(k.isa)});
            return e;
        };
    }
}

/// Mean KL(p || q) over the positions, and the worst logit difference relative to 1 + |p|.
pub fn gap(p: []const f32, q: []const f32) [2]f64 {
    const kld = @import("kld.zig");
    var s: f64 = 0;
    var w: f64 = 0;
    for (0..n_tok) |i| s += kld.kl(p[i * 320 ..][0..320], q[i * 320 ..][0..320]);
    for (p, q) |a, b| w = @max(w, @abs(a - b) / (1 + @abs(a)));
    return .{ s / n_tok, w };
}

test "with cached experts decode is no further from the original experts than without" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    bf16_experts = true; // the original weights: what both expert paths approximate
    defer bf16_experts = false;
    const truth = try run(&w, null, null, 0, null);
    bf16_experts = false;
    defer gpa.free(truth);
    const cpu = try run(&w, null, null, 0, null);
    defer gpa.free(cpu);
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    var r: [3][]f32 = undefined;
    var g: [3][2]f64 = undefined;
    for (&r, &g, [_]usize{ 0, 2, 8 }) |*o, *e, slots| {
        o.* = try run(&w, gpu, null, slots, null);
        e.* = gap(truth, o.*);
    }
    defer for (r) |o| gpa.free(o);
    const t = gap(cpu, r[0]);
    const x = gap(r[0], r[2]);
    std.debug.print("mean KL vs the original experts: cache off {e:.3}, 2 slots {e:.3}, every expert {e:.3}; " ++
        "CPU vs GPU trunk {e:.2}, cache off vs every expert {e:.2}\n", .{ g[0][0], g[1][0], g[2][0], t[0], x[0] });
    try testing.expect(g[1][0] <= 1.1 * g[0][0] and g[2][0] <= 1.1 * g[0][0]);
}

/// KL of resident layers and of every expert cached, each against the CPU's experts.
fn residentGaps(seed: ?u64) ![2]f64 {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    rotate_seed = seed;
    defer rotate_seed = null;
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const none = try run(&w, gpu, null, 0, null);
    defer gpa.free(none);
    // 8 slots: every expert, after warm-up
    cache_opts = .{ .policy = .lru2, .fills = 2 };
    const ev = run(&w, gpu, null, 8, null);
    cache_opts = .{};
    const every = try ev;
    defer gpa.free(every);
    all_resident = true;
    defer all_resident = false;
    const res = run(&w, gpu, null, 0, null);
    all_resident = false;
    const r = try res;
    defer gpa.free(r);
    try sameBits(none, r);
    try sameBits(none, every);
    return .{ gap(none, r)[0], gap(none, every)[0] };
}

test "with every layer's experts resident in VRAM decode is as close as with cached experts" {
    // the same tiles and kernels as cached experts: no further from the CPU's experts than they are
    const g = try residentGaps(null);
    try testing.expect(g[0] == 0 and g[1] == 0); // the CPU's logits, bit for bit
}

test "resident layers take the rotated input of rotated experts" {
    const g = try residentGaps(0x5eed);
    try testing.expect(g[0] == 0 and g[1] == 0);
}

test "resident layers routed on the GPU decode exactly as when routed on the CPU" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    all_resident = true;
    defer all_resident = false;
    const g = try run(&w, gpu, null, 0, null);
    defer gpa.free(g);
    qwen4.devstep.cpu_route = true;
    defer qwen4.devstep.cpu_route = false;
    const h = run(&w, gpu, null, 0, null);
    qwen4.devstep.cpu_route = false;
    const cpu = try h;
    defer gpa.free(cpu);
    // the same experts and weights each token: the same logits bit for bit
    const d = gap(cpu, g);
    const g2 = try run(&w, gpu, null, 0, null);
    defer gpa.free(g2);
    std.debug.print("GPU vs CPU routing on resident layers: mean KL {e:.2}, worst rel diff {e:.2}\n", .{ d[0], d[1] });
    try testing.expectEqualSlices(f32, cpu, g);
}

test "a mixed-format file on the GPU: cached and resident layers stay as close as the CPU's" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    // BP2, Q4 and BP3 gate_up (each its own zero point on the GPU), a Q8 layer the cache skips
    var l = bpx.Layout.forModel(&w.model);
    const gk = [_]bpx.Kind{ .bp2, .q4, .q8, .bp3, .bp2 };
    const dk = [_]bpx.Kind{ .bp3, .q8, .q4, .bp2, .q4 };
    for (0..l.layers) |li| {
        l.plan.gu[li] = gk[li % 5];
        l.plan.dn[li] = dk[li % 5];
    }
    const bytes = try w.arena.allocator().alignedAlloc(u8, .@"64", l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try bpx.fillPlan(gpa, null, &w.model, null, null, &l.plan, false, &sink, null);
    try bpx.attach(&w.model, bytes);
    bf16_experts = true;
    defer bf16_experts = false;
    const truth = try run(&w, null, null, 0, null);
    bf16_experts = false;
    defer gpa.free(truth);
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const off = try run(&w, gpu, null, 0, null);
    defer gpa.free(off);
    const every = try run(&w, gpu, null, 8, null);
    defer gpa.free(every);
    all_resident = true;
    defer all_resident = false;
    const res = try run(&w, gpu, null, 0, null);
    all_resident = false;
    defer gpa.free(res);
    // every format replayed bit for bit (a wrong zero point would be ~100x off)
    try sameBits(off, every);
    try sameBits(off, res);
    try testing.expect(gap(truth, off)[0] < 1);
}
