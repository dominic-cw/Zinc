//! `zn bench experts --prefill-gpu`: prefill's streamed experts (engine/xpf.zig) without a
//! model. 4 random layers in the real shapes and the file layout (~1.4 GB of RAM) stand in
//! for 40; tokens route to 8 of 256 experts. First the experts alone at ZINC_XPF_BENCH_N (copies,
//! kernels, both pipelined; pinned in place and through the pinned ring), then whole chunks
//! with a host sleep standing in for the trunk at N/4, N/2 and N, against the CPU's kernels.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const bpx = @import("../engine/bpx.zig");
const moe = @import("../engine/moe.zig");
const xpf = @import("../engine/xpf.zig");
const Gpu = @import("../engine/gpu.zig").Gpu;
const Pool = @import("../engine/pool.zig").Pool;
const B = @import("../gpu/hal.zig").Backend;

const H = 2048;
const I = 512;
const E = 256;
const K = 8;
var N: usize = 512; // ZINC_XPF_BENCH_N: the first part's chunk
const LH = 4; // layers in RAM
const L = 40; // layers a chunk

const Rig = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    pool: *Pool,
    layers: [L]?bpx.Layer,
    xd: u64,
    yd: u64,
    cpu: Cpu,
};

/// threads 0: the engine's default (os.defaultThreads).
pub fn run(io: std.Io, gpa: std.mem.Allocator, want_threads: usize, out: *std.Io.Writer) !u8 {
    const threads = if (want_threads > 0) want_threads else @import("../sys/os.zig").defaultThreads();
    const gpu = Gpu.init(gpa, 0) catch {
        try out.writeAll("no GPU\n");
        return 1;
    };
    defer gpu.deinit();
    if (libc.getenv("ZINC_XPF_BENCH_N")) |v| N = std.fmt.parseInt(usize, std.mem.span(v), 10) catch N;
    const lay: bpx.Layout = .{ .layers = LH, .experts = E, .hidden = H, .inter = I };
    const bytes = try gpa.alignedAlloc(u8, .fromByteUnits(4096), lay.fileBytes());
    defer gpa.free(bytes);
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    rnd.bytes(bytes);
    var r: Rig = .{ .io = io, .gpa = gpa, .gpu = gpu, .pool = try Pool.create(gpa, io, threads), .layers = undefined, .xd = try gpu.allocF32(N * H), .yd = try gpu.allocF32(N * H), .cpu = try Cpu.init(gpa, rnd, N) };
    defer r.pool.destroy();
    for (0..LH) |li| {
        const h = try bpx.layerAt(gpa, bytes, lay, li, null);
        for (h.gu) |g| @memset(g.scales[0 .. g.rows * g.n_groups], @bitCast(@as(f16, 0.01)));
        for (h.dn) |d| @memset(d.scales[0 .. d.rows * d.n_groups], @bitCast(@as(f16, 0.01)));
        var i = li;
        while (i < L) : (i += LH) r.layers[i] = h;
    }
    const xh = try gpa.alloc(f32, N * H);
    for (xh) |*v| v.* = rnd.floatNorm(f32);
    try gpu.put(r.xd, xh);
    const layer_mb = @as(f64, @floatFromInt(lay.layerBytes(0))) / 1e6;
    try out.print("prefill experts on the GPU: {d} of {d} experts a token, {d:.0} MB a layer ({d} layers in RAM stand in for {d})\n", .{ K, E, layer_mb, LH, L });
    if (std.c.getenv("ZINC_XPF_BENCH_HOT") != null) { // the skewed part alone
        try hotCold(&r, rnd, out);
        return 0;
    }
    const b = try chunk(gpa, rnd, N);
    for ([_]bool{ true, false }) |pin| {
        var o = xpf.Opts.fromEnv() orelse xpf.Opts{};
        o.pin = pin;
        o.cpu = 0;
        var t0 = Gpu.now();
        const x = try xpf.XPf.init(gpa, gpu, io, &r.layers, E, H, I, K, N, o) orelse return refused(out);
        defer x.deinit();
        const init_ms = ms(t0);
        try out.print("  {d} tokens, {s}: {d} slots of {d} experts ({d} MB of VRAM), set up in {d:.0} ms\n", .{ N, if (x.reg != null) "pinned in place" else "through a pinned ring", x.R, x.pe, x.R * x.slot_bytes >> 20, init_ms });
        t0 = Gpu.now();
        for (0..L * x.ppl) |g| {
            if (x.stager) |st| if (g >= 32) try st.wait(@intCast(g - 32)); // (64 jobs queued at most)
            try x.issue(g);
        }
        if (x.stager) |st| try st.wait(@intCast(L * x.ppl - 1));
        try B.syncStream(x.copy);
        const copy = ms(t0) / L;
        x.skip_copy = true; // kernels alone, on whatever the slots hold
        _ = try chunkMs(&r, x, &b, N, 0);
        const compute = try chunkMs(&r, x, &b, N, 0) / L;
        x.skip_copy = false;
        x.cur = 0;
        x.issued = 0;
        const both = try chunkMs(&r, x, &b, N, 0) / L;
        const overlap = (copy + compute - both) / @min(copy, compute);
        try out.print("    a layer: copy {d:.2} ms ({d:.1} GB/s), kernels {d:.2} ms, pipelined {d:.2} ms (overlap {d:.0}%, {s}-bound): ~{d:.0} tok/s for the experts alone\n", .{ copy, layer_mb / copy, compute, both, 100 * std.math.clamp(overlap, 0, 1), if (copy > compute) "copy" else "compute", @as(f64, @floatFromInt(N)) / (both * L / 1e3) });
        try out.flush();
    }
    try sweep(&r, rnd, out);
    try hotCold(&r, rnd, out);
    return 0;
}

/// Skewed routing, one popularity for every chunk (xsim_gen's global shape, rank^-0.3
/// exp(-rank/60) over a random order; ZINC_XPF_BENCH_SKEW=D: exp(-rank/D), 30 routes 66%
/// of the experts at 512 tokens, the real 32K prompt 68%): the auto share in id order
/// (today) against ranked by the chunk before (xpf adapt; a prompt whose chunks route
/// alike, the best case), then that with skip (late pieces copy only routed experts).
fn hotCold(r: *Rig, rnd: std.Random, out: *std.Io.Writer) !void {
    const t512: f64 = if (std.c.getenv("ZINC_XPF_BENCH_TRUNK")) |v| std.fmt.parseFloat(f64, std.mem.span(v)) catch 3 else 3;
    const dk: ?f32 = if (std.c.getenv("ZINC_XPF_BENCH_SKEW")) |v| std.fmt.parseFloat(f32, std.mem.span(v)) catch null else null;
    var p: [E]f32 = undefined;
    var perm: [E]u16 = undefined;
    for (&perm, 0..) |*v, i| v.* = @intCast(i);
    rnd.shuffle(u16, &perm);
    var sum: f32 = 0;
    for (perm, 1..) |e, rk| {
        const x: f32 = @floatFromInt(rk);
        p[e] = if (dk) |d| @exp(-x / d) else std.math.pow(f32, x, -0.3) * @exp(-x / 60);
        sum += p[e];
    }
    var top: f32 = 0;
    for (perm[0 .. E / 4]) |e| top += p[e] / sum;
    try out.print("  skewed routing (busiest quarter {d:.0}% of choices), auto share; tokens, experts routed, then eg, tok/s, MB copied a layer and the CPU measured over modelled: id order, hottest first by the chunk before, the faster a layer (auto), auto with skip:\n", .{100 * top});
    for ([_]usize{ N / 4, N / 2, N }) |n| {
        const b = try skewed(r.gpa, rnd, n, &p);
        const trunk = t512 * @as(f64, @floatFromInt(n)) / 512;
        var used: usize = 0;
        for (0..E) |e| used += @intFromBool(b.start[e + 1] > b.start[e]);
        try out.print("    {d:>6} {d:>3}", .{ n, used });
        for ([_]bool{ false, true, true, true }, [_]@import("../engine/xpf_cost.zig").Order{ .id, .hot, .auto, .auto }, 0..) |ad, od, vi| {
            var o = xpf.Opts.fromEnv() orelse xpf.Opts{};
            if (std.c.getenv("ZINC_XPF_CPU") == null) o.cpu = null; // (set: one share for all)
            o.adapt = ad;
            o.order = od;
            o.skip = vi == 3;
            const x = try xpf.XPf.init(r.gpa, r.gpu, r.io, &r.layers, E, H, I, K, N, o) orelse {
                _ = try refused(out);
                return;
            };
            defer x.deinit();
            _ = try chunkMs(r, x, &b, n, trunk); // (adapt learns the chunk, skip the gaps)
            var best: f64 = 1e9;
            const c0 = x.copied;
            launch_ms = 0;
            wait_ms = 0;
            for (0..3) |_| best = @min(best, try chunkMs(r, x, &b, n, trunk));
            const mb = @as(f64, @floatFromInt(x.copied - c0)) / 3e6 / L;
            try out.print("  {d:>3} {d:>7.0} {d:>4.0} k{d:.2} l{d:.1} w{d:.1}", .{ x.eg, tps(n, best), mb, x.cpu_k, launch_ms / 3 / L, wait_ms / 3 / L });
            if (x.skip) {
                const nl = @max(1, x.late_t[2]);
                try out.print(" je{d}/{d} gap{d:.1} late{d:.1}+{d:.1} {s}", .{ x.je[1], x.ppl, x.tr[1] * @as(f32, @floatFromInt(n)), x.late_t[0] / nl, x.late_t[1] / nl, if (x.reg != null) "pinned" else "staged" });
            }
        }
        try out.writeAll("\n");
        try out.flush();
    }
}

/// n tokens routed to K distinct experts each, drawn by popularity p (Gumbel top-K).
fn skewed(gpa: std.mem.Allocator, rnd: std.Random, n: usize, p: *const [E]f32) !moe.Batch {
    var b: moe.Batch = undefined;
    b.sel = try gpa.alloc(u32, n * K);
    b.wts = try gpa.alloc(f32, n * K);
    b.order = try gpa.alloc(u32, n * K);
    b.start = try gpa.alloc(u32, E + 1);
    var g: [E]f32 = undefined;
    for (0..n) |t| {
        for (&g, p) |*v, q| v.* = @log(q) - @log(-@log(rnd.float(f32) + 1e-12));
        for (0..K) |i| {
            const e = std.mem.indexOfMax(f32, &g);
            b.sel[t * K + i] = @intCast(e);
            b.wts[t * K + i] = 1.0 / @as(f32, K);
            g[e] = -std.math.inf(f32);
        }
    }
    moe.sortSlots(&b, n * K, E);
    return b;
}

/// Whole chunks, tok/s: a host sleep for the trunk (ZINC_XPF_BENCH_TRUNK ms a layer at 512
/// tokens, default 3: a GDN layer's ~12 at 2048, in proportion below), then the experts.
fn sweep(r: *Rig, rnd: std.Random, out: *std.Io.Writer) !void {
    const t512: f64 = if (libc.getenv("ZINC_XPF_BENCH_TRUNK")) |v| std.fmt.parseFloat(f64, std.mem.span(v)) catch 3 else 3;
    try out.print("  chunks, tok/s, with a {d:.0} ms trunk a layer at 512 tokens (a host sleep, in proportion):\n", .{t512});
    try out.writeAll("    tokens  CPU only       GPU  GPU+CPU 1/8  GPU+CPU 1/4  GPU+CPU 3/8  GPU+CPU 1/2  GPU+CPU 5/8\n");
    const shares = [_]f32{ 0, 0.125, 0.25, 0.375, 0.5, 0.625 };
    for ([_]usize{ N / 4, N / 2, N }) |n| {
        const b = try chunk(r.gpa, rnd, n);
        const trunk = t512 * @as(f64, @floatFromInt(n)) / 512;
        var t0 = Gpu.now();
        for (0..L) |li| {
            try sleep(r.io, trunk);
            r.cpu.run(r.pool, r.layers[li].?, &b, 0, E);
        }
        try out.print("    {d:>6} {d:>9.0}", .{ n, tps(n, ms(t0)) });
        for (shares) |share| {
            var o = xpf.Opts.fromEnv() orelse xpf.Opts{};
            o.cpu = share;
            const x = try xpf.XPf.init(r.gpa, r.gpu, r.io, &r.layers, E, H, I, K, N, o) orelse {
                _ = try refused(out);
                return;
            };
            defer x.deinit();
            _ = try chunkMs(r, x, &b, n, trunk);
            t0 = Gpu.now();
            const t = try chunkMs(r, x, &b, n, trunk);
            try out.print(" {d:>9.0}    ", .{tps(n, t)});
        }
        try out.writeAll("\n");
        try out.flush();
    }
    try out.writeAll("  (one run each; the RAM the CPU reads is the RAM the copies read)\n");
    try out.flush();
}

fn refused(out: *std.Io.Writer) !u8 {
    try out.writeAll("  refused: not enough VRAM for two pieces (ZINC_XPF_MB, ZINC_XPF_PIECE)\n");
    try out.flush();
    return 1;
}

fn ms(t0: u64) f64 {
    return @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6;
}

fn tps(n: usize, chunk_ms: f64) f64 {
    return @as(f64, @floatFromInt(n)) / (chunk_ms / 1e3);
}

fn sleep(io: std.Io, t_ms: f64) !void {
    if (t_ms > 0) try std.Io.sleep(io, .fromNanoseconds(@intFromFloat(t_ms * 1e6)), .awake);
}

/// ms for L layers of n tokens as prefill_dev runs them: trunk (a sleep), launch, the CPU's
/// share, finish, and the next layer's wait.
var launch_ms: f64 = 0; // host time in launch, summed (chunkMs)
var wait_ms: f64 = 0; // host time in the layer's last sync

fn chunkMs(r: *Rig, x: *xpf.XPf, b: *const moe.Batch, n: usize, trunk: f64) !f64 {
    const t0 = Gpu.now();
    if (!try x.begin(n)) return error.GpuOom;
    for (0..L) |li| {
        try sleep(r.io, trunk);
        const tl = Gpu.now();
        try x.launch(li, b, n, r.xd);
        launch_ms += ms(tl);
        if (x.eg < E) {
            const t1 = Gpu.now();
            r.cpu.runIds(r.pool, r.layers[li].?, b, x.cpuIds(li));
            x.noteCpu(li, b, ms(t1));
        }
        try x.finish(n, r.yd, x.eg < E);
        const tw = Gpu.now();
        try B.syncStream(r.gpu.stream);
        wait_ms += ms(tw);
    }
    return ms(t0);
}

/// n tokens routed to K distinct random experts each.
pub fn chunk(gpa: std.mem.Allocator, rnd: std.Random, n: usize) !moe.Batch {
    var b: moe.Batch = undefined;
    b.sel = try gpa.alloc(u32, n * K);
    b.wts = try gpa.alloc(f32, n * K);
    b.order = try gpa.alloc(u32, n * K);
    b.start = try gpa.alloc(u32, E + 1);
    for (0..n) |t| {
        var i: usize = 0;
        while (i < K) {
            const e = rnd.uintLessThan(u32, E);
            if (std.mem.indexOfScalar(u32, b.sel[t * K ..][0..i], e) != null) continue;
            b.sel[t * K + i] = e;
            b.wts[t * K + i] = 1.0 / @as(f32, K);
            i += 1;
        }
    }
    moe.sortSlots(&b, n * K, E);
    return b;
}

/// The CPU's batched kernels over a chunk's slots of some experts (as moe.bpBatch runs them).
pub const Cpu = struct {
    const G = H / bpx.ag + 1;
    aqx: []i8,
    sumx: []i32,
    scx: []f32,
    slot_y: []f32,

    pub fn init(gpa: std.mem.Allocator, rnd: std.Random, n: usize) !Cpu {
        const c: Cpu = .{ .aqx = try gpa.alignedAlloc(i8, .@"64", n * H), .sumx = try gpa.alloc(i32, n * G), .scx = try gpa.alloc(f32, n * G), .slot_y = try gpa.alloc(f32, n * K * H) };
        var x: [H]f32 = undefined;
        for (0..n) |t| {
            for (&x) |*v| v.* = rnd.floatNorm(f32);
            bpx.quantAct(&x, c.aqx[t * H ..][0..H], c.sumx[t * G ..][0 .. H / bpx.ag], c.scx[t * G ..][0 .. H / bpx.ag]);
        }
        return c;
    }

    const Job = struct {
        c: *const Cpu,
        l: bpx.Layer,
        b: *const moe.Batch,
        lo: usize,
        ids: ?[]const u16 = null,
        fn work(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const e = if (j.ids) |d| d[i] else j.lo + i;
            const M = bpx.max_tokens;
            var ap: [M][*]const i8 = undefined;
            var sp: [M][*]const i32 = undefined;
            var sc: [M][*]const f32 = undefined;
            var yp: [M][*]f32 = undefined;
            var slots = j.b.order[j.b.start[e]..j.b.start[e + 1]];
            while (slots.len > 0) {
                const nt = @min(slots.len, M);
                for (slots[0..nt], 0..) |slot, s| {
                    const t = slot / K;
                    ap[s] = j.c.aqx[t * H ..].ptr;
                    sp[s] = j.c.sumx[t * G ..].ptr;
                    sc[s] = j.c.scx[t * G ..].ptr;
                    yp[s] = j.c.slot_y[slot * H ..].ptr;
                }
                bpx.expertTokens(j.l, e, ap[0..nt], sp[0..nt], sc[0..nt], I, yp[0..nt], .prefill);
                slots = slots[nt..];
            }
        }
    };

    pub fn run(c: *const Cpu, pool: *Pool, l: bpx.Layer, b: *const moe.Batch, lo: usize, hi: usize) void {
        var job: Job = .{ .c = c, .l = l, .b = b, .lo = lo };
        pool.run(hi - lo, &job, Job.work);
    }

    /// The same over the experts `ids` (xpf's cpuIds).
    pub fn runIds(c: *const Cpu, pool: *Pool, l: bpx.Layer, b: *const moe.Batch, ids: []const u16) void {
        var job: Job = .{ .c = c, .l = l, .b = b, .lo = 0, .ids = ids };
        pool.run(ids.len, &job, Job.work);
    }
};
