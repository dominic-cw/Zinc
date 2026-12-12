//! pf_warm asks for exactly the routed experts' pages that are not resident (the plan,
//! checked through an injected issue: untouched anonymous pages are never resident).
const std = @import("std");
const testing = std.testing;
const bpx = @import("bpx.zig");
const pw = @import("pf_warm.zig");
const prefetch = @import("prefetch.zig");
const filemap = @import("filemap.zig");
const xtier = @import("xtier.zig");

const Rec = struct {
    var mu: std.atomic.Mutex = .unlocked;
    var got: [256][2]usize = undefined;
    var n: usize = 0;
    fn issue(lo: usize, hi: usize) void {
        while (!mu.tryLock()) std.atomic.spinLoopHint();
        defer mu.unlock();
        if (n < got.len) got[n] = .{ lo, hi };
        n += 1;
    }
    fn count() usize {
        while (!mu.tryLock()) std.atomic.spinLoopHint();
        defer mu.unlock();
        return n;
    }
};

const lay: bpx.Layout = .{ .layers = 1, .experts = 8, .hidden = 256, .inter = 128 };

/// One layer over fresh anonymous pages (none resident until written).
fn anonLayer(a: std.mem.Allocator) !struct { l: bpx.Layer, m: []align(std.heap.page_size_min) u8 } {
    const m = try std.posix.mmap(null, lay.fileBytes(), .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    return .{ .l = try bpx.layerAt(a, m, lay, 0, null), .m = m };
}

/// The page-aligned span of each of expert e's ranges.
fn want(l: bpx.Layer, e: u32) [4][2]usize {
    var rs: [4][]const u8 = undefined;
    _ = prefetch.ranges(l, &.{e}, &rs);
    var w: [4][2]usize = undefined;
    const pg = std.heap.pageSize();
    for (rs, &w) |r, *x| x.* = .{ std.mem.alignBackward(usize, @intFromPtr(r.ptr), pg), std.mem.alignForward(usize, @intFromPtr(r.ptr) + r.len, pg) };
    return w;
}

test "routed: the union of each token's top k; every expert from n*k = 8E" {
    var logits: [3 * 8]f32 = @splat(0);
    logits[0 * 8 + 1] = 5;
    logits[0 * 8 + 6] = 4; // token 0: {1, 6}
    logits[1 * 8 + 6] = 5;
    logits[1 * 8 + 2] = 4; // token 1: {2, 6}
    logits[2 * 8 + 7] = 3;
    logits[2 * 8 + 1] = 2; // token 2: {1, 7}
    var mask: [1024 / 64]u64 = @splat(0);
    pw.routed(&logits, 3, 2, 8, &mask);
    try testing.expectEqual(@as(u64, 1 << 1 | 1 << 2 | 1 << 6 | 1 << 7), mask[0]);
    @memset(&mask, 0);
    var many: [32 * 8]f32 = @splat(0);
    pw.routed(&many, 32, 2, 8, &mask); // 64 slots for 8 experts
    try testing.expectEqual(@as(u64, 0xff), mask[0]);
}

test "expert: its four ranges where not resident, split around a resident page; tier-hot: nothing" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const x = try anonLayer(arena.allocator());
    defer std.posix.munmap(x.m);
    Rec.n = 0;
    pw.expert(Rec.issue, x.l, 0, 3);
    try testing.expectEqual(@as(usize, 4), Rec.n);
    try testing.expectEqualSlices([2]usize, &want(x.l, 3), Rec.got[0..4]);
    // a page in the middle of expert 5's gate_up is in RAM: that range comes in two runs
    const w5 = want(x.l, 5);
    const pg = std.heap.pageSize();
    const mid = w5[0][0] + pg * ((w5[0][1] - w5[0][0]) / pg / 2);
    @as(*u8, @ptrFromInt(mid)).* = 1;
    Rec.n = 0;
    pw.expert(Rec.issue, x.l, 0, 5);
    try testing.expectEqual(@as(usize, 5), Rec.n);
    try testing.expectEqual([2]usize{ w5[0][0], mid }, Rec.got[0]);
    try testing.expectEqual([2]usize{ mid + pg, w5[0][1] }, Rec.got[1]);
    // the tier moved expert 2 into RAM: no read of the file for it
    const ls = [_]bpx.Layer{x.l};
    const t = try xtier.Tiers.create(testing.allocator, &ls, x.m, 0, false);
    defer t.destroy(testing.allocator);
    t.hot[2] = true;
    const saved = xtier.current;
    xtier.current = t;
    defer xtier.current = saved;
    Rec.n = 0;
    pw.expert(Rec.issue, x.l, 0, 2);
    try testing.expectEqual(@as(usize, 0), Rec.n);
    pw.expert(Rec.issue, x.l, 0, 4); // not hot: read
    try testing.expectEqual(@as(usize, 4), Rec.n);
}

test "Warm: helpers ask for every routed expert once a layer is routed; stop joins them" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const x = try anonLayer(arena.allocator());
    defer std.posix.munmap(x.m);
    const fd = std.c.open("/proc/self/exe", .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    defer _ = std.c.close(fd);
    filemap.add(x.m, fd, 0); // "file-mapped": the helpers start (issue is recorded, not run)
    defer filemap.remove(x.m);
    const saved = xtier.current;
    xtier.current = null;
    defer xtier.current = saved;
    var w: pw.Warm = .{ .issue = Rec.issue };
    defer w.stop();
    Rec.n = 0;
    var logits: [2 * 8]f32 = @splat(0);
    logits[0] = 3;
    logits[4] = 2; // token 0: {0, 4}
    logits[8 + 4] = 3;
    logits[8 + 7] = 2; // token 1: {4, 7}
    w.layer(testing.io, 0, x.l, &logits, 2, 2);
    if (w.n == 0) return error.SkipZigTest; // ZINC_PF_WARM=0 in the environment
    var spins: usize = 0;
    while (Rec.count() < 12 and spins < 2000) : (spins += 1) try std.Io.sleep(testing.io, .fromMilliseconds(1), .awake);
    w.stop();
    try testing.expectEqual(@as(usize, 12), Rec.n); // 3 experts x 4 ranges, each once
    var all: [12][2]usize = undefined;
    for ([_]u32{ 0, 4, 7 }, 0..) |e, i| all[i * 4 ..][0..4].* = want(x.l, e);
    for (all) |r| {
        const hit = for (Rec.got[0..12]) |g| {
            if (g[0] == r[0] and g[1] == r[1]) break true;
        } else false;
        try testing.expect(hit);
    }
}

test "the experts' outputs are bit-identical with the helpers reading the file under them" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const moe = @import("moe.zig");
    const linux = std.os.linux;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(4);
    const rnd = prng.random();
    const bytes = try a.alloc(u8, lay.fileBytes());
    rnd.bytes(bytes);
    for (0..lay.experts) |e| { // sane scales
        for (std.mem.bytesAsSlice(u16, bytes[lay.guScalesAt(0, e)..][0 .. 2 * lay.guScales()])) |*s| s.* = @bitCast(@as(f16, 0.01));
        for (std.mem.bytesAsSlice(u16, bytes[lay.dnScalesAt(0, e)..][0 .. 2 * lay.dnScales()])) |*s| s.* = @bitCast(@as(f16, 0.01));
    }
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "x.bin", .data = bytes });
    const f = try tmp.dir.openFile(testing.io, "x.bin", .{});
    defer f.close(testing.io);
    var cfg: @import("config.zig").Config = undefined;
    cfg.hidden_size = lay.hidden;
    cfg.top_k = 2;
    cfg.moe_inter = lay.inter;
    cfg.num_experts = lay.experts;
    cfg.shared_inter = lay.inter;
    cfg.norm_topk_prob = true;
    var st: @import("state.zig").State = undefined;
    st.pool = null;
    const n = 5;
    var b = try moe.Batch.init(a, &cfg, n);
    const x = try a.alloc(f32, n * lay.hidden);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    var logits: [n * 8]f32 = undefined;
    for (&logits) |*v| v.* = rnd.floatNorm(f32);
    var ys: [2][]f32 = undefined;
    const saved = xtier.current;
    xtier.current = null;
    defer xtier.current = saved;
    for (&ys, [_]bool{ false, true }) |*y, on| {
        _ = linux.fadvise(f.handle, 0, 0, linux.POSIX_FADV.DONTNEED);
        const m = try std.posix.mmap(null, bytes.len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
        defer std.posix.munmap(m);
        filemap.add(m, f.handle, 0);
        defer filemap.remove(m);
        const l = try bpx.layerAt(a, m, lay, 0, null);
        var w: pw.Warm = .{ .on = on };
        defer w.stop();
        w.layer(testing.io, 0, l, &logits, n, 2);
        for (0..n) |t| moe.route(&cfg, logits[t * 8 ..][0..8], b.sel[t * 2 ..][0..2], b.wts[t * 2 ..][0..2]);
        moe.sortSlots(&b, n * 2, 8);
        y.* = try a.alloc(f32, n * lay.hidden);
        @memset(y.*, 0);
        moe.bpBatch(&cfg, &st, l, &b, n, x, y.*, 0, 8);
    }
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ys[0]), std.mem.sliceAsBytes(ys[1]));
    try testing.expect(std.mem.indexOfNone(f32, ys[0], &.{0}) != null); // they computed something
}

test "GPU trunk prefill with file-mapped experts: the helpers run, the logits are bit for bit the same" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const mz = @import("model.zig");
    const rt = @import("rot_test.zig");
    const xpf = @import("xpf.zig");
    const Gpu = @import("gpu.zig").Gpu;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var ck = mz.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try rt.widen(a));
    var model = try mz.Model.init(gpa, &ck, try rt.wideConfig(a));
    defer model.deinit();
    const l = bpx.Layout.forModel(&model);
    const bytes = try a.alignedAlloc(u8, .fromByteUnits(4096), l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try bpx.fillRot(gpa, null, &model, null, @import("rot.zig").default_seed, false, &sink, null);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "x.q4x", .data = bytes });
    try bpx.attach(&model, try ck.mapFile(testing.io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/x.q4x", .{tmp.sub_path})));
    _ = try @import("offload.zig").upload(gpu, &model, .{ .reserve = 0 });
    const dev = try mz.devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();
    const saved = xtier.current;
    xtier.current = null;
    defer xtier.current = saved;
    xpf.Opts.override = .{ .min_tokens = 1000 }; // every routed expert on the CPU
    defer xpf.Opts.override = null;
    defer pw.override = null;
    const toks = [_]u32{ 7, 231, 101, 88, 175, 303, 257, 283, 173, 28, 34, 9, 140, 66 };
    const pool = try @import("pool.zig").Pool.create(gpa, testing.io, 2); // the helpers start with a pool
    defer pool.destroy();
    var outs: [2][]f32 = undefined;
    for (&outs, [_]bool{ false, true }) |*out, on| {
        pw.override = on;
        var g = try mz.State.init(gpa, &model);
        defer g.deinit();
        g.pool = pool;
        g.gpu = gpu;
        g.trunk = dev;
        g.prefill_chunk = 6;
        const p0 = pw.posted.load(.monotonic);
        out.* = try a.dupe(f32, (try model.prefill(&g, &toks, true, null)).?);
        try testing.expectEqual(on, pw.posted.load(.monotonic) > p0);
    }
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(outs[0]), std.mem.sliceAsBytes(outs[1]));
}
