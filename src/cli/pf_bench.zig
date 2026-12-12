//! `zn bench prefill`: the parts of a prefill layer at the real shapes on random weights, no
//! model: the trunk's GEMMs on the GPU, the routed experts' copies to and from it, the CPU's
//! batched experts and its chunk attention at a context. `zn bench experts --prefill-gpu`
//! times the streamed experts. ZINC_BENCH_TOKENS: chunk sizes (default 512,1024,2048);
//! ZINC_BENCH_THREADS: CPU threads (default 8); ZINC_BENCH_BF16=1: bf16 trunk (else int8).
const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const libc = @import("../sys/pc.zig").c;
const Gpu = @import("../engine/gpu.zig").Gpu;
const Mat = @import("../engine/mat.zig").Mat;
const Pool = @import("../engine/pool.zig").Pool;
const Config = @import("../engine/config.zig").Config;
const attn = @import("../engine/attn.zig");
const indexer = @import("../engine/indexer.zig");
const bpx = @import("../engine/bpx.zig");
const Rows = @import("../kv/pages.zig").Rows;
const xb = @import("xpf_bench.zig");
const PfAttn = @import("../engine/pf_attn.zig").PfAttn;
const B = @import("../gpu/hal.zig").Backend;
const f32ToBf16 = @import("../pack/safetensors.zig").f32ToBf16;

const H = 2048;
const H4 = 4 * H;
const E = 256;
// [rows, cols] of each matmul a layer, its hyper-connections, router and shared expert
const hc = [_][2]usize{ .{ 256, H4 }, .{ H4, 256 }, .{ 4, H4 } };
const moe_mm = [_][2]usize{ .{ 256, H }, .{ 512, H }, .{ 512, H }, .{ 1, H }, .{ H, 512 } };
const gdn = [_][2]usize{ .{ 8192, H }, .{ 4096, H }, .{ 32, H }, .{ 32, H }, .{ H, 4096 } };
const att = [_][2]usize{ .{ 8192, H }, .{ 512, H }, .{ 512, H }, .{ 640, H }, .{ H, 4096 } };

pub fn run(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer) !u8 {
    var ns_buf: [8]usize = undefined;
    const ns = sizes(&ns_buf);
    const th: usize = if (libc.getenv("ZINC_BENCH_THREADS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 8 else 8;
    const pool = try Pool.create(gpa, io, @max(1, th));
    defer pool.destroy();
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    try out.print("prefill parts at the real shapes, ms (best of 3; load {s})\n", .{loadAvg()});
    const gpu: ?*Gpu = Gpu.init(gpa, 0) catch null;
    defer if (gpu) |g| g.deinit();
    if (gpu) |g| try gpuParts(gpa, g, rnd, ns, out) else try out.writeAll("  no GPU: trunk skipped\n");
    try cpuExperts(gpa, pool, rnd, ns, out);
    try attnParts(gpa, pool, gpu, rnd, ns, out);
    return 0;
}

fn sizes(buf: []usize) []usize {
    const v = std.mem.span(libc.getenv("ZINC_BENCH_TOKENS") orelse return dflt(buf));
    var n: usize = 0;
    var it = std.mem.tokenizeScalar(u8, v, ',');
    while (it.next()) |s| if (n < buf.len) {
        buf[n] = std.fmt.parseInt(usize, s, 10) catch continue;
        n += 1;
    };
    return if (n == 0) dflt(buf) else buf[0..n];
}

fn dflt(buf: []usize) []usize {
    @memcpy(buf[0..3], &[_]usize{ 512, 1024, 2048 });
    return buf[0..3];
}

fn loadAvg() []const u8 {
    var b: [64]u8 = undefined;
    const f = libc.fopen("/proc/loadavg", "r") orelse return "?";
    defer _ = libc.fclose(f);
    const n = libc.fread(&b, 1, b.len, f);
    const s = std.mem.sliceTo(b[0..n], ' ');
    return std.heap.page_allocator.dupe(u8, s) catch "?";
}

fn ms(t0: u64) f64 {
    return @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6;
}

/// Trunk GEMMs a GDN and an attention layer, and the routed experts' round trip.
fn gpuParts(gpa: std.mem.Allocator, gpu: *Gpu, rnd: std.Random, ns: []const usize, out: *std.Io.Writer) !void {
    gpu.act8 = true;
    const bf = std.c.getenv("ZINC_BENCH_BF16") != null; // the trunk as a bf16 plan keeps it
    const all = hc ++ hc ++ moe_mm ++ gdn ++ att;
    var mats: [all.len]Mat = undefined;
    for (&mats, all) |*m, rc| {
        const raw = try gpa.alloc(u16, rc[0] * rc[1]);
        for (raw) |*v| v.* = f32ToBf16(rnd.floatNorm(f32) * 0.02);
        m.* = .{ .enc = .bf16, .rows = rc[0], .cols = rc[1], .data = std.mem.sliceAsBytes(raw) };
        if (bf) try gpu.upload(m.*) else try gpu.uploadQ8G(m.*, 6, false);
    }
    const nmax = std.mem.max(usize, ns);
    const xd = try gpu.allocF32(nmax * H4);
    defer gpu.freeDev(xd);
    const yd = try gpu.allocF32(nmax * H4);
    defer gpu.freeDev(yd);
    const host = try gpa.alloc(f32, nmax * H4);
    @memset(host, 0.5);
    var pin = try B.allocHostRing(nmax * H4 * 4);
    defer B.freeHostRing(&pin);
    const ph = @as([*]f32, @ptrCast(@alignCast(pin.host_ptr.?)))[0 .. nmax * H4];
    try out.writeAll("  GPU, a layer: trunk GEMMs (GDN layer, attention layer; GDN core and elementwise not included), routed round trip (x, logits down, y up)\n");
    try out.writeAll("    attention's copies (k, v, index q down), PLE's (streams down and up)\n");
    for (ns) |n| {
        const base = hc.len * 2 + moe_mm.len;
        const g = try chain(gpu, mats[0..base], mats[base..][0..gdn.len], n, xd, yd);
        const a = try chain(gpu, mats[0..base], mats[base + gdn.len ..][0..att.len], n, xd, yd);
        var trip: f64 = 1e9;
        for (0..3) |_| {
            const t0 = Gpu.now();
            try gpu.get(host[0 .. n * H], xd);
            try gpu.get(host[0 .. n * E], yd);
            try gpu.put(yd, host[0 .. n * H]);
            try gpu.get(host[0..1], yd);
            trip = @min(trip, ms(t0));
        }
        // streamed experts' routing: logits down and moe.route on the CPU, or k_route_n and
        // n x 8 picks and weights down (prefill_dev.routedOnGpu)
        var rt = [2]f64{ 1e9, 1e9 };
        {
            const moe = @import("../engine/moe.zig");
            var c: Config = undefined;
            c.norm_topk_prob = true;
            const sel = try gpa.alloc(u32, 2 * n * 8);
            defer gpa.free(sel);
            for (host[0 .. n * E], 0..) |*v, i| v.* = @floatFromInt((i * 7919) % 1013);
            try gpu.put(yd, host[0 .. n * E]);
            for (0..3) |_| {
                var t0 = Gpu.now();
                try gpu.get(host[0 .. n * E], yd);
                for (0..n) |t| moe.route(&c, host[t * E ..][0..E], sel[t * 8 ..][0..8], @ptrCast(sel[n * 8 + t * 8 ..][0..8]));
                rt[0] = @min(rt[0], ms(t0));
                t0 = Gpu.now();
                var pl = yd;
                var Eu: u32 = E;
                var ku: u32 = 8;
                var nu: u32 = 1;
                var ps = xd;
                var pw = xd + 4 * n * 8;
                var p = [_]?*anyopaque{ &pl, &Eu, &ku, &nu, &ps, &pw };
                try gpu.launch(try gpu.func("k_route_n"), .{ @intCast(n), 1, 1 }, .{ 32, 1, 1 }, 0, &p);
                try gpu.get(@ptrCast(sel), xd);
                rt[1] = @min(rt[1], ms(t0));
            }
        }
        try out.print("    {d:>5} tokens: routing, logits down + CPU {d:.2}, on the GPU {d:.2}\n", .{ n, rt[0], rt[1] });
        // attention: k, v [n][512], index q [n][640] down; q+gate [n][8192] down and up
        var down: f64 = 1e9;
        var upq: f64 = 1e9;
        var ple: f64 = 1e9;
        for (0..3) |_| {
            var t0 = Gpu.now();
            for ([_]usize{ 512, 512, 640 }) |w| try gpu.get(host[0 .. n * w], xd);
            down = @min(down, ms(t0));
            t0 = Gpu.now();
            try gpu.get(host[0 .. n * 8192], xd);
            try gpu.put(xd, ph[0 .. n * 8192]);
            try gpu.get(host[0..1], xd);
            upq = @min(upq, ms(t0));
            t0 = Gpu.now();
            try gpu.get(host[0 .. n * H4], xd);
            try gpu.put(xd, host[0 .. n * H4]);
            try gpu.get(host[0..1], xd);
            ple = @min(ple, ms(t0));
        }
        try out.print("    {d:>5} tokens: GDN layer {d:.2}, attention layer {d:.2}, round trip {d:.2}; attention down {d:.2} (q+gate's round trip, no more: {d:.2}); PLE {d:.2}\n", .{ n, g, a, trip, down, upq, ple });
        try out.flush();
    }
}

fn chain(gpu: *Gpu, common: []const Mat, own: []const Mat, n: usize, xd: u64, yd: u64) !f64 {
    if (libc.getenv("ZINC_BENCH_EACH") != null) for ([_][]const Mat{ common, own }) |set| for (set) |m| {
        var b1: f64 = 1e9;
        var o1: [1]f32 = undefined;
        for (0..4) |_| {
            const t0 = Gpu.now();
            for (0..5) |_| try gpu.mmDev(m, n, xd, yd);
            try gpu.get(&o1, yd);
            b1 = @min(b1, ms(t0) / 5);
        }
        std.debug.print("      {d} x {d}: {d:.3} ms\n", .{ m.rows, m.cols, b1 });
    };
    var best: f64 = 1e9;
    var one: [1]f32 = undefined;
    for (0..4) |r| {
        const t0 = Gpu.now();
        try layer(gpu, common, own, n, xd, yd);
        try gpu.get(&one, yd);
        if (r > 0) best = @min(best, ms(t0));
    }
    return best;
}

/// A layer's GEMMs as prefill_dev runs them: those on one input share its int8 copy.
fn layer(gpu: *Gpu, common: []const Mat, own: []const Mat, n: usize, xd: u64, yd: u64) !void {
    const ys: [4]u64 = @splat(yd);
    for (0..2) |h| { // hyper-connections: down and inject on the normed streams, then up
        const m = common[h * 3 ..][0..3];
        try gpu.mmDevEach(&.{ m[0], m[2] }, n, xd, ys[0..2]);
        try gpu.mmDev(m[1], n, xd, yd);
    }
    for ([_][]const Mat{ common[6..11], own }) |g| { // four on x, then the output
        try gpu.mmDevEach(g[0..4], n, xd, &ys);
        try gpu.mmDev(g[4], n, xd, yd);
    }
}

/// A layer's routed experts on the CPU's batched kernels (8 threads, ~1.4 GB of RAM).
fn cpuExperts(gpa: std.mem.Allocator, pool: *Pool, rnd: std.Random, ns: []const usize, out: *std.Io.Writer) !void {
    const lay: bpx.Layout = .{ .layers = 1, .experts = E, .hidden = H, .inter = 512 };
    const bytes = try gpa.alignedAlloc(u8, .fromByteUnits(4096), lay.fileBytes());
    defer gpa.free(bytes);
    rnd.bytes(bytes);
    const l = try bpx.layerAt(gpa, bytes, lay, 0, null);
    for (l.gu) |g| @memset(g.scales[0 .. g.rows * g.n_groups], @bitCast(@as(f16, 0.01)));
    for (l.dn) |d| @memset(d.scales[0 .. d.rows * d.n_groups], @bitCast(@as(f16, 0.01)));
    try out.writeAll("  CPU, a layer's routed experts (8 of 256 a token):");
    for (ns) |n| {
        const cpu = try xb.Cpu.init(gpa, rnd, n);
        const b = try xb.chunk(gpa, rnd, n);
        var best: f64 = 1e9;
        for (0..3) |_| {
            const t0 = Gpu.now();
            cpu.run(pool, l, &b, 0, E);
            best = @min(best, ms(t0));
        }
        try out.print(" {d} tokens {d:.1}", .{ n, best });
        try out.flush();
    }
    try out.writeAll("\n");
    if (libc.getenv("ZINC_BENCH_COLD")) |path| try cold(gpa, pool, rnd, bytes, lay, std.mem.span(path), ns, out);
}

/// ZINC_BENCH_COLD=FILE: the layer written to FILE and mapped, dropped from the page cache
/// before each run: a mapped experts file gone cold, as a short prompt meets it after the
/// page cache dropped the experts. FILE must be on a disk, not tmpfs.
fn cold(gpa: std.mem.Allocator, pool: *Pool, rnd: std.Random, bytes: []const u8, lay: bpx.Layout, path: []const u8, ns: []const usize, out: *std.Io.Writer) !void {
    const p = try gpa.dupeSentinel(u8, path, 0);
    const fd = libc.open(p, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(libc.mode_t, 0o600));
    if (fd < 0) return out.writeAll("  cold: cannot create the file\n");
    defer _ = libc.close(fd);
    defer _ = libc.unlink(p);
    var off: usize = 0;
    while (off < bytes.len) {
        const w = libc.write(fd, bytes[off..].ptr, @min(bytes.len - off, 64 << 20));
        if (w <= 0) return out.writeAll("  cold: write failed\n");
        off += @intCast(w);
    }
    _ = libc.fsync(fd);
    const map = vmem.mmap(null, bytes.len, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0) catch return out.writeAll("  cold: mmap failed\n");
    defer vmem.munmap(map);
    const l = try bpx.layerAt(gpa, map, lay, 0, null);
    try out.writeAll("  same, from a cold mapped file:");
    for (ns) |n| {
        const cpu = try xb.Cpu.init(gpa, rnd, n);
        const b = try xb.chunk(gpa, rnd, n);
        vmem.madvise(map.ptr, map.len, vmem.MADV.DONTNEED) catch {};
        if (@import("../sys/os.zig").linux) _ = posix_fadvise(fd, 0, 0, 4); // POSIX_FADV_DONTNEED
        const t0 = Gpu.now();
        cpu.run(pool, l, &b, 0, E);
        try out.print(" {d} tokens {d:.0}", .{ n, ms(t0) });
        try out.flush();
    }
    try out.writeAll("\n");
}

/// Prefill attention core of one layer (indexer selection, then blocks of tokens attending
/// in parallel, as attn.chunk) for a chunk at contexts of 4K and 32K tokens; then the
/// attend part on the GPU (pf_attn.zig, the queries and groups going up included).
fn attnParts(gpa: std.mem.Allocator, pool: *Pool, gpu: ?*Gpu, rnd: std.Random, ns: []const usize, out: *std.Io.Writer) !void {
    var c: Config = undefined;
    c.num_heads = 16;
    c.num_kv_heads = 2;
    c.head_dim = 256;
    c.idx_heads = 4;
    c.idx_group = 4;
    c.idx_budget = 2048;
    c.idx_head_dim = 128;
    c.rotary_dim = 64;
    c.rms_norm_eps = 1e-6;
    c.layer_kinds = &.{.indexed_attention};
    const ih = 4;
    const D = 128;
    const kb = 512;
    const kvd = c.num_kv_heads * c.head_dim;
    const qd = c.num_heads * c.head_dim;
    try out.writeAll("  a layer's chunk attention, CPU: select + attend; GPU: attend (one part), the context's K/V sent whole, select + attend in halves, groups and attend on the GPU, qprep:\n");
    for ([_]usize{ 4096, 32768 }) |p0| {
        try out.print("    context {d:>5}:", .{p0});
        const nmax = std.mem.max(usize, ns);
        const tot = p0 + nmax;
        var tail: [D]f32 = undefined;
        var as = attn.AttnState.init(&c, &tail);
        defer as.deinit(gpa);
        const kr = &as.k;
        const vr = &as.v;
        const gr = &as.groups;
        const pa: ?*PfAttn = if (gpu) |g| try PfAttn.init(gpa, g, &c, tot, nmax) else null;
        defer if (pa) |x| x.deinit();
        const od: u64 = if (gpu) |g| try g.allocF32(nmax * qd) else 0;
        defer if (gpu) |g| g.freeDev(od);
        const row = try gpa.alloc(u16, kvd);
        defer gpa.free(row);
        for (0..tot) |t| for ([_]*Rows{ kr, vr }) |r| {
            for (row) |*b| b.* = f32ToBf16(rnd.floatNorm(f32));
            @memcpy(try r.put(gpa, t), std.mem.sliceAsBytes(row));
        };
        var key: [D]f32 = undefined;
        for (0..tot / 4) |g| {
            for (&key) |*v| v.* = rnd.floatNorm(f32);
            @memcpy(try gr.put(gpa, g), std.mem.sliceAsBytes(&key));
        }
        for (ns) |n| {
            const iq = try gpa.alloc(f32, n * (ih + 1) * D);
            defer gpa.free(iq);
            for (iq) |*v| v.* = rnd.floatNorm(f32);
            const q = try gpa.alloc(f32, 2 * n * qd);
            defer gpa.free(q);
            for (q) |*v| v.* = rnd.floatNorm(f32) * 0.1;
            const o = try gpa.alloc(f32, n * qd);
            defer gpa.free(o);
            const sel = try gpa.alloc(u32, n * kb);
            defer gpa.free(sel);
            var t_sel: f64 = 1e9;
            var t_att: f64 = 1e9;
            for (0..2) |_| {
                const t0 = Gpu.now();
                try indexer.selectChunk(pool, gpa, iq, (ih + 1) * D, .of(gr, D), ih, D, p0, n, 4, kb, sel);
                const t1 = Gpu.now();
                try attendAll(gpa, pool, &c, kr, vr, sel, p0, n, kb, q, o);
                t_att = @min(t_att, ms(t1));
                t_sel = @min(t_sel, @as(f64, @floatFromInt(t1 - t0)) / 1e6);
            }
            // GPU attend in one part, q on the GPU (qprep's), groups from the pinned stage
            var t_gpu: f64 = 0;
            if (pa) |x| {
                const s = x.staged().?;
                @memcpy(s[0 .. n * kb], sel);
                try x.kvUp(0, &as, p0, n);
                try x.attend(0, p0, n, q[0 .. n * qd], q[n * qd ..][0 .. n * qd], s, od, 0); // q up
                const e0 = B.createTimedEvent();
                const e1 = B.createTimedEvent();
                defer B.destroyEvent(e0);
                defer B.destroyEvent(e1);
                t_gpu = 1e9;
                for (0..12) |i| {
                    try B.recordEvent(e0, gpu.?.stream);
                    try x.kvUp(0, &as, p0, n);
                    try x.attend(0, p0, n, &.{}, &.{}, s, od, 0);
                    try B.recordEvent(e1, gpu.?.stream);
                    try B.syncEvent(e1);
                    if (i > 0) t_gpu = @min(t_gpu, B.elapsedMs(e0, e1));
                }
            }
            // groups then GPU attend in two halves, the second's groups beside the first's attend
            var t_split: f64 = 0;
            if (pa) |x| if (x.staged()) |s| {
                t_split = 1e9;
                for (0..3) |_| {
                    const t0 = Gpu.now();
                    const h = n / 2;
                    try x.kvUp(0, &as, p0, n);
                    for ([_]usize{ 0, h }, [_]usize{ h, n - h }) |at, cnt| {
                        try indexer.selectChunk(pool, gpa, iq[at * (ih + 1) * D ..], (ih + 1) * D, .of(gr, D), ih, D, p0 + at, cnt, 4, kb, s[at * kb ..]);
                        try x.attend(0, p0 + at, cnt, &.{}, &.{}, s[at * kb ..], od, at);
                    }
                    try B.syncStream(gpu.?.stream);
                    t_split = @min(t_split, ms(t0));
                }
            };
            // groups and attend on the GPU (pf_sel): the CPU picks none
            var t_gsel: f64 = 0;
            if (pa) |x| {
                const PfSel = @import("../engine/pf_sel.zig").PfSel;
                var slot: ?*PfSel = null;
                defer if (slot) |y| y.deinit();
                // (cap tot: gr holds the largest chunk's groups too, and keysUp sends them all)
                if (try PfSel.take(&slot, gpa, gpu.?, &c, &as, tot, n)) |y| {
                    t_gsel = 1e9;
                    for (0..3) |_| {
                        try B.syncStream(gpu.?.stream);
                        const t0 = Gpu.now();
                        try x.kvUp(0, &as, p0, n);
                        try y.select(0, gr, p0, n, iq, 0, n);
                        try x.attendDev(0, p0, n, y.rows(0), od, 0);
                        try B.syncStream(gpu.?.stream);
                        t_gsel = @min(t_gsel, ms(t0));
                    }
                }
            }
            // the context's K/V sent again, as each slice did before it was kept (pf_attn take)
            var t_up: f64 = 0;
            if (pa) |x| {
                try B.syncStream(gpu.?.stream);
                x.have[0] = 0;
                const t0 = Gpu.now();
                try x.kvUp(0, &as, p0, n);
                try B.syncStream(gpu.?.stream);
                t_up = ms(t0);
            }
            // the queries' norms and rope on the GPU (qprep), its rope table going up
            var t_q: f64 = 0;
            if (pa) |x| {
                const dq = try gpu.?.allocF32(2 * n * qd);
                defer gpu.?.freeDev(dq);
                const tab = try gpa.alloc(f32, n * c.rotary_dim);
                defer gpa.free(tab);
                @memset(tab, 0.5);
                const nw: [256]f32 = @splat(1);
                t_q = 1e9;
                for (0..3) |_| {
                    try B.syncStream(gpu.?.stream);
                    const t0 = Gpu.now();
                    try x.qprep(dq, &nw, tab, n);
                    try B.syncStream(gpu.?.stream);
                    t_q = @min(t_q, ms(t0));
                }
            }
            try out.print(" {d} tokens {d:.1} + {d:.1} (GPU {d:.2}, K/V {d:.1}, halves {d:.1}, GPU groups {d:.1}, qprep {d:.2})", .{ n, t_sel, t_att, t_gpu, t_up, t_split, t_gsel, t_q });
            try out.flush();
        }
        try out.writeAll("\n");
    }
}

fn attendAll(gpa: std.mem.Allocator, pool: *Pool, c: *const Config, kr: *const Rows, vr: *const Rows, sel: []const u32, p0: usize, n: usize, kb: usize, q: []const f32, o: []f32) !void {
    const wn = c.num_heads * (kb * 4 + 4);
    const blocks = @min(n, 4 * (pool.threads.len + 1));
    const w = try gpa.alloc(f32, blocks * wn);
    defer gpa.free(w);
    const Job = struct {
        c: *const Config,
        kr: *const Rows,
        vr: *const Rows,
        sel: []const u32,
        p0: usize,
        n: usize,
        kb: usize,
        blocks: usize,
        q: []const f32,
        o: []f32,
        w: []f32,
        wn: usize,
        fn work(p: *anyopaque, b: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const d = j.c.num_heads * j.c.head_dim;
            for (b * j.n / j.blocks..(b + 1) * j.n / j.blocks) |t| {
                const pos = j.p0 + t;
                const ns = @min((pos + 1) / 4, j.kb);
                const n_tok = pos + 1;
                const ts = n_tok / 4 * 4;
                const n_vis = ns * 4 + (n_tok - ts);
                attn.attend(attn.Paged(u16, .bf16), .of(j.kr, j.vr, j.c.num_kv_heads, j.c.head_dim), j.c, null, j.sel[t * j.kb ..][0..ns], n_tok, ts, j.q[t * d ..][0..d], j.w[b * j.wn ..][0 .. j.c.num_heads * n_vis], n_vis, j.o[t * d ..][0..d]);
            }
        }
    };
    var job: Job = .{ .c = c, .kr = kr, .vr = vr, .sel = sel, .p0 = p0, .n = n, .kb = kb, .blocks = blocks, .q = q, .o = o, .w = w, .wn = wn };
    pool.run(blocks, &job, Job.work);
}

extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
