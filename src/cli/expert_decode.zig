//! Decode half of `zn bench experts`: 8 random experts a layer from 4 layers' worth (~350 MB,
//! 10x the L3), rounds interleaved (the box is shared: min and median of 7). An expert comes
//! back only after the other 255 (Walk): no L3 hits. "read" streams the same bytes in the same
//! tasks with no compute: the memory ceiling for the kernels.
const std = @import("std");
const bpx = @import("../engine/bpx.zig");
const Pool = @import("../engine/pool.zig").Pool;
const Gpu = @import("../engine/gpu.zig").Gpu;

pub const L = 4; // layers of experts, so the pool is well past L3
const rounds = 7;
const steps = 200; // layers a timing

/// The two pool sizes timed: `want` (0: os.defaultThreads, zn gen's default: half the logical
/// CPUs, a Mac's performance cores) and every logical CPU (0 when that is no more).
pub fn threadCounts(want: usize) [2]usize {
    const lo = if (want > 0) want else @import("../sys/os.zig").defaultThreads();
    const all = std.Thread.getCpuCount() catch lo;
    return .{ lo, if (all > lo) all else 0 };
}

test "threadCounts: the asked count (else the default), then all CPUs if more" {
    const all = std.Thread.getCpuCount() catch 1;
    try std.testing.expectEqual(@import("../sys/os.zig").defaultThreads(), threadCounts(0)[0]);
    try std.testing.expectEqual(@as(usize, 3), threadCounts(3)[0]);
    try std.testing.expectEqual(if (all > 3) all else 0, threadCounts(3)[1]);
    try std.testing.expectEqual(@as(usize, 0), threadCounts(all)[1]); // no row past the machine
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, rnd: std.Random, ls: [L]bpx.Layer, H: usize, I: usize, layer_bytes: usize, threads: usize, out: *std.Io.Writer) !void {
    const K = 8;
    const aq = try gpa.alignedAlloc(i8, .@"64", H);
    const sum = try gpa.alloc(i32, H / bpx.ag);
    const sc = try gpa.alloc(f32, H / bpx.ag);
    const x = try gpa.alloc(f32, H);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    bpx.quantAct(x, aq, sum, sc);
    const gu = try gpa.alloc(f32, K * 2 * I);
    const y = try gpa.alloc(f32, K * H);
    const Cfg = struct { threads: usize, parts: usize, read: bool, pin: bool = false, first: bool = false, stream: bool = false, pf: usize = 0 };
    const lo, const hi = threadCounts(threads); // 8 and 16 on a 9700X; hi 0: no SMT rows
    const cfgs = [_]Cfg{
        .{ .threads = lo, .parts = 2, .read = true },
        .{ .threads = lo, .parts = 1, .read = false },
        .{ .threads = lo, .parts = 2, .read = false },
        .{ .threads = lo, .parts = 4, .read = false },
        .{ .threads = hi, .parts = 2, .read = true },
        .{ .threads = hi, .parts = 2, .read = false },
        .{ .threads = hi, .parts = 4, .read = false },
        // ZINC_PIN A/B: workers 1-7 on cores 1-7 (both siblings), the caller free
        .{ .threads = lo, .parts = 2, .read = false, .pin = true },
        // ZINC_PIN=cpu: the first sibling only (SMT siblings left to the OS)
        .{ .threads = lo, .parts = 2, .read = false, .pin = true, .first = true },
        // machine ceiling: sequential experts (ids in order), same threads/parts as read
        .{ .threads = lo, .parts = 2, .read = true, .stream = true },
        // software-prefetch distance in the read tasks (ZINC_PF_READ lines ahead)
        .{ .threads = lo, .parts = 2, .read = true, .pf = pfRead() },
    };
    var us: [cfgs.len][rounds]f64 = undefined;
    const pools: [4]*Pool = .{ try Pool.createPinned(gpa, io, lo, .off, false), try Pool.createPinned(gpa, io, @max(hi, 1), .off, false), try Pool.createPinned(gpa, io, lo, .core, false), try Pool.createPinned(gpa, io, lo, .cpu, false) };
    defer for (pools) |p| p.destroy();
    for (0..rounds) |r| for (cfgs, 0..) |c, ci| {
        if (c.threads == 0) continue;
        const pool = pools[if (c.first) 3 else if (c.pin) 2 else @intFromBool(c.threads == hi and c.threads != lo)];
        var sel: [K]u32 = undefined;
        var seq_state: usize = 0;
        var t0: u64 = 0;
        var w: Walk = .init(rnd, ls[0].gu.len);
        for (0..steps + 10) |li| {
            if (li == 10) t0 = Gpu.now();
            const l = ls[w.next(rnd, &sel)];
            if (c.stream) _ = stream(pool, ls[li % L], c.parts, &seq_state, c.pf) else if (c.read) _ = read(pool, l, &sel, c.parts, c.pf) else bpx.experts(pool, l, &sel, aq, sum, sc, I, H, c.parts, gu, y);
        }
        us[ci][r] = @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3 / steps;
    };
    try out.print("decode expert phase: {d} random experts a layer ({d:.2} MB), {d} MB pool; best / median of {d}\n", .{ K, @as(f64, @floatFromInt(layer_bytes)) / 1e6, L * ls[0].gu.len * layer_bytes / K / 1_000_000, rounds });
    for (cfgs, &us) |c, *u| {
        if (c.threads == 0) continue;
        std.mem.sort(f64, u, {}, std.sort.asc(f64));
        const gb = @as(f64, @floatFromInt(layer_bytes)) / 1e3;
        try out.print("  {d:>2} threads{s}, {d} part(s), {s}: {d:>6.1} / {d:>6.1} us a layer ({d:>5.1} / {d:>5.1} GB/s; x40 = {d:.1} ms a token)\n", .{ c.threads, if (c.stream) " stream" else if (c.first) " pin cpu" else if (c.pin) " pinned" else "", c.parts, if (c.read) "read  " else "kernel", u[0], u[rounds / 2], gb / u[0], gb / u[rounds / 2], u[0] * 40 / 1e3 });
    }
    try out.flush();
}

fn pfRead() usize {
    const libc = @import("../sys/pc.zig").c;
    const v = libc.getenv("ZINC_PF_READ") orelse return 0;
    return std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
}

/// Machine ceiling: experts in id order (0..7, 8..15, ..., wrapping per layer), 2 parts,
/// same pool dispatch as `read` — what this RAM does for a straight stream, no Walk.
fn stream(pool: *Pool, l: bpx.Layer, parts: usize, at: *usize, pf: usize) u64 {
    var sel: [8]u32 = undefined;
    const n: usize = l.gu.len;
    for (&sel, 0..) |*s, i| s.* = @intCast((at.* + i) % n);
    at.* = (at.* + sel.len) % n;
    return read(pool, l, &sel, parts, pf);
}

fn sumPrefetch(p: [*]const u8, n: usize, pf_lines: usize) u64 {
    var acc: @Vector(8, u64) = @splat(0);
    var i: usize = 0;
    const d = pf_lines * 64;
    while (i + 64 <= n) : (i += 64) {
        if (pf_lines > 0 and i + d < n) @prefetch(p + i + d, .{ .rw = .read, .locality = 3 });
        acc +%= @as(*align(1) const @Vector(8, u64), @ptrCast(p + i)).*;
    }
    return @reduce(.Add, acc);
}

/// The tasks of bpx.experts (one dispatch), each only summing its bytes (in the layer's own
/// formats); their wrapping sum.
fn read(pool: *Pool, l: bpx.Layer, sel: []const u32, parts: usize, pf: usize) u64 {
    const Job = struct {
        l: bpx.Layer,
        sel: []const u32,
        parts: usize,
        pf: usize,
        sink: std.atomic.Value(u64) = .init(0),
        fn sumBytes(j: *@This(), p: [*]const u8, n: usize) void {
            _ = j.sink.fetchAdd(sumPrefetch(p, n, j.pf), .monotonic);
        }
        fn part(j: *@This(), ms: []const bpx.XMat, i: usize) void {
            const m = ms[j.sel[i / j.parts]];
            const v = m.tiles(i % j.parts * m.n_row_tiles / j.parts, (i % j.parts + 1) * m.n_row_tiles / j.parts);
            j.sumBytes(v.data, v.n_row_tiles * v.n_groups * v.kind.tileBytes());
            j.sumBytes(@ptrCast(v.scales), v.n_row_tiles * v.n_groups * 16);
        }
        fn gateUp(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            j.part(j.l.gu, i);
        }
        fn down(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            j.part(j.l.dn, i);
        }
    };
    var job: Job = .{ .l = l, .sel = sel, .parts = parts, .pf = pf };
    pool.runThen(sel.len * parts, parts, &job, Job.gateUp, Job.down);
    return job.sink.load(.monotonic);
}

/// Layers in turn, each layer's experts in a shuffled order (reshuffled when used up): an
/// expert is read again only after every other one, the pool far past L3 in between.
pub const Walk = struct {
    perm: [L][256]u32,
    at: [L]usize = @splat(0),
    li: usize = 0,
    e: usize,

    pub fn init(rnd: std.Random, e: usize) Walk {
        std.debug.assert(e <= 256);
        var w: Walk = .{ .perm = undefined, .e = e };
        for (&w.perm) |*p| {
            for (p[0..e], 0..) |*v, i| v.* = @intCast(i);
            rnd.shuffle(u32, p[0..e]);
        }
        return w;
    }

    /// The next layer's index; sel gets its next experts (e a multiple of sel.len).
    pub fn next(w: *Walk, rnd: std.Random, sel: []u32) usize {
        const l = w.li;
        w.li = (l + 1) % L;
        if (w.at[l] + sel.len > w.e) {
            rnd.shuffle(u32, w.perm[l][0..w.e]);
            w.at[l] = 0;
        }
        @memcpy(sel, w.perm[l][w.at[l]..][0..sel.len]);
        w.at[l] += sel.len;
        return l;
    }
};

test "Walk gives distinct experts and every expert once a lap" {
    var prng = std.Random.DefaultPrng.init(1);
    var w: Walk = .init(prng.random(), 64);
    var seen: [L][64]u8 = @splat(@splat(0));
    var sel: [8]u32 = undefined;
    for (0..L * 8) |_| {
        const l = w.next(prng.random(), &sel);
        for (sel) |e| seen[l][e] += 1;
    }
    for (seen) |row| for (row) |n| try std.testing.expectEqual(@as(u8, 1), n);
}

/// sel.len distinct experts of e.
pub fn pick(rnd: std.Random, e: usize, sel: []u32) void {
    var n: usize = 0;
    while (n < sel.len) {
        const v = rnd.uintLessThan(u32, @intCast(e));
        if (std.mem.indexOfScalar(u32, sel[0..n], v) == null) {
            sel[n] = v;
            n += 1;
        }
    }
}

test "read sums each layer's own formats: a BP2 gate_up and a Q8 down, not past their ends" {
    const gpa = std.testing.allocator;
    const H = 256;
    const I = 128;
    const gb = 2 * I / 8 * (H / 128) * bpx.Kind.bp2.tileBytes();
    const db = H / 8 * (I / 128) * bpx.Kind.q8.tileBytes();
    const ns = 2 * I * (H / 128); // scales a matrix (at most)
    const data = try gpa.alignedAlloc(u8, .@"64", 2 * (gb + db));
    defer gpa.free(data);
    @memset(data, 0xff); // what lies past each matrix
    @memset(data[0..gb], 1);
    @memset(data[2 * gb ..][0..db], 2);
    const scales = try gpa.alignedAlloc(u16, .@"64", 4 * ns);
    defer gpa.free(scales);
    @memset(scales, 0xffff);
    @memset(scales[0..ns], 0);
    @memset(scales[2 * ns ..][0..ns], 0);
    var gu = [_]bpx.XMat{.init(.bp2, 2 * I, H, data.ptr, scales.ptr)};
    var dn = [_]bpx.XMat{.init(.q8, H, I, data[2 * gb ..].ptr, scales[2 * ns ..].ptr)};
    const pool = try Pool.create(gpa, std.testing.io, 2);
    defer pool.destroy();
    const lanes: u64 = (gb + 2 * db) / 8; // u64 lanes of 0x0101.. (gate_up) and twice that (down)
    for ([_]usize{ 1, 2 }) |parts| {
        try std.testing.expectEqual(lanes *% 0x0101010101010101, read(pool, .{ .gu = &gu, .dn = &dn }, &.{0}, parts, 0));
    }
}
