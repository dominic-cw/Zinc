//! `zn bench coldread`: a short prefill's routed experts on the CPU (moe.bpBatch, the
//! prefill_dev path for chunks under 256 tokens) over a real-shape experts file evicted
//! from the page cache before every run. Cells: plain faults; xtier's WILLNEED at route;
//! pf_warm's helpers; both; pf_warm plus a second warmer posting the next layer's set
//! (exact: an oracle; or 60% of it plus as many wrong experts: a predictor); and the
//! device floor (8 threads pread the same bytes, no compute). Cached: the same with every page
//! in RAM (the syscalls' cost). Uniform random routing (the worst case for reads).
//!   [--layers 6] [--tokens 14] [--runs 5] [--threads 4] [--gap-us 300] [--file P] [--compressed]
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const engine = @import("../engine/model.zig");
const bpx = engine.bpx;
const moe = @import("../engine/moe.zig");
const xtier = engine.xtier;
const filemap = @import("../engine/filemap.zig");
const pw = engine.pf_warm;
const Pool = @import("../engine/pool.zig").Pool;
const os = @import("../sys/os.zig");
const linux = std.os.linux;

const E = 256;
const K = 8;
const H = 2048;
const I = 512;

const Ahead = enum { none, oracle, p60 };
const Cell = struct { name: []const u8, note: bool = false, warm: bool = false, ahead: Ahead = .none, floor: bool = false, cached: bool = false, stage: bool = false };
const cells = [_]Cell{
    .{ .name = "plain faults" },
    .{ .name = "WILLNEED at route (xtier.note)", .note = true },
    .{ .name = "pf_warm helpers", .warm = true },
    .{ .name = "stager pread fill (B1)", .stage = true },
    .{ .name = "pf_warm + WILLNEED at route", .note = true, .warm = true },
    .{ .name = "pf_warm + next layer, exact", .warm = true, .ahead = .oracle },
    .{ .name = "pf_warm + next layer, 60% + 40% wrong", .warm = true, .ahead = .p60 },
    .{ .name = "device floor (8 x pread, no compute)", .floor = true },
    .{ .name = "cached, plain", .cached = true },
    .{ .name = "cached, WILLNEED at route", .cached = true, .note = true },
    .{ .name = "cached, pf_warm + WILLNEED", .cached = true, .note = true, .warm = true },
};

const Opts = struct { layers: usize = 6, tokens: usize = 14, runs: usize = 5, threads: usize = 4, gap_us: u64 = 300, file: ?[]const u8 = null, compressed: bool = false };

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    if (!os.linux) {
        try out.writeAll("zn bench coldread: Linux only\n");
        return 1;
    }
    var o: Opts = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const s = args[i];
        const v = if (i + 1 < args.len) args[i + 1] else "";
        if (std.mem.eql(u8, s, "--compressed")) {
            o.compressed = true;
            continue;
        }
        if (std.mem.eql(u8, s, "--file") and v.len > 0) o.file = v else if (std.mem.eql(u8, s, "--layers")) {
            o.layers = std.fmt.parseInt(usize, v, 10) catch return usage(out);
        } else if (std.mem.eql(u8, s, "--tokens")) {
            o.tokens = std.fmt.parseInt(usize, v, 10) catch return usage(out);
        } else if (std.mem.eql(u8, s, "--runs")) {
            o.runs = std.fmt.parseInt(usize, v, 10) catch return usage(out);
        } else if (std.mem.eql(u8, s, "--threads")) {
            o.threads = std.fmt.parseInt(usize, v, 10) catch return usage(out);
        } else if (std.mem.eql(u8, s, "--gap-us")) {
            o.gap_us = std.fmt.parseInt(u64, v, 10) catch return usage(out);
        } else return usage(out);
        i += 1;
    }
    if (o.layers == 0 or o.layers > 40 or o.tokens == 0 or o.tokens > 255 or o.runs == 0 or o.threads == 0) return usage(out);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const lay: bpx.Layout = .{ .layers = o.layers, .experts = E, .hidden = H, .inter = I };
    const path = o.file orelse try std.fmt.allocPrint(a, "{s}/coldread-experts.bin", .{scratch(a)});
    const pathz = try a.dupeSentinel(u8, path, 0);
    try makeFile(pathz, lay, o.compressed, out);
    const fd = std.c.open(pathz, .{});
    if (fd < 0) return error.Open;
    defer _ = std.c.close(fd);
    const pool = try Pool.create(gpa, io, o.threads);
    defer pool.destroy();
    var r: Rig = try .init(a, io, lay, fd, o, pool);
    try out.print("{s}: {d} layers x {d} experts ({d:.0} MB), {d} tokens x top-{d}, {d} threads, {d} us between layers, {d} runs a cell\n", .{ path, o.layers, E, mb(lay.fileBytes()), o.tokens, K, o.threads, o.gap_us, o.runs });
    try out.print("  routed: {d:.1} distinct experts a layer, {d:.0} MB a run; compressed extents: {?}, route WILLNEED gate: {}\n", .{ r.distinct(), mb(r.bytes()), engine.willneed.encoded(fd, 0, lay.fileBytes()), engine.willneed.decide(engine.willneed.probe(fd, 0, lay.fileBytes())) });
    try out.flush();
    const ms = try a.alloc([cells.len]f64, o.runs);
    for (0..o.runs) |ri| for (cells, 0..) |c, ci| {
        ms[ri][ci] = try r.cell(c);
    };
    try out.print("{s:<40} {s:>9} {s:>9} {s:>9} {s:>13} {s:>14}\n", .{ "cell (medians)", "ms total", "min", "max", "ms an expert", "x40 layers, s" });
    for (cells, 0..) |c, ci| {
        var v = try a.alloc(f64, o.runs);
        for (0..o.runs) |ri| v[ri] = ms[ri][ci];
        std.mem.sort(f64, v, {}, std.sort.asc(f64));
        const med = v[v.len / 2];
        const per_x = med / (r.distinct() * @as(f64, @floatFromInt(o.layers)));
        try out.print("{s:<40} {d:>9.1} {d:>9.1} {d:>9.1} {d:>13.3} {d:>14.2}\n", .{ c.name, med, v[0], v[v.len - 1], per_x, med / @as(f64, @floatFromInt(o.layers)) * 40 / 1e3 });
    }
    return 0;
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn bench coldread [--layers 6] [--tokens 14] [--runs 5] [--threads 4] [--gap-us 300] [--file PATH] [--compressed]\n");
    return 2;
}

fn scratch(a: std.mem.Allocator) []const u8 {
    if (std.c.getenv("ZINC_SCRATCH")) |s| return std.mem.span(s);
    return std.fmt.allocPrint(a, "{s}/data/zinc-scratch", .{std.mem.span(libc.getenv("HOME") orelse "/tmp")}) catch ".";
}

fn mb(b: usize) f64 {
    return @as(f64, @floatFromInt(b)) / 1e6;
}

/// The file in the layout, random codes and sane scales (0.005-0.02); kept if the size is
/// right. Not compressed (chattr +m, ext4's case) unless `compressed` (half of each 4 KiB zero).
fn makeFile(path: [:0]const u8, lay: bpx.Layout, compressed: bool, out: *std.Io.Writer) !void {
    const size = lay.fileBytes();
    {
        const f = std.c.open(path, .{});
        if (f >= 0) {
            defer _ = std.c.close(f);
            if (linux.lseek(f, 0, linux.SEEK.END) == size) return;
        }
    }
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c_uint, 0o600));
    if (fd < 0) return error.Open;
    defer _ = std.c.close(fd);
    if (!compressed) _ = @import("../engine/ple_extract.zig").noCompress(fd);
    var prng = std.Random.DefaultPrng.init(11);
    const rnd = prng.random();
    const hdr = std.mem.zeroes([@sizeOf(bpx.Header)]u8);
    if (std.c.write(fd, &hdr, hdr.len) != hdr.len) return error.Write;
    for (0..lay.layers) |li| {
        const buf = try std.heap.page_allocator.alloc(u8, lay.layerBytes(li));
        defer std.heap.page_allocator.free(buf);
        rnd.bytes(buf);
        if (compressed) {
            var p: usize = 0;
            while (p + 4096 <= buf.len) : (p += 4096) @memset(buf[p..][0..2048], 0);
        }
        const base = lay.layerOffset(li);
        for ([_][2]usize{ .{ lay.guScalesAt(li, 0), 2 * lay.guScales() }, .{ lay.dnScalesAt(li, 0), 2 * lay.dnScales() } }) |sr| {
            const sc = std.mem.bytesAsSlice(u16, buf[sr[0] - base ..][0 .. E * sr[1]]);
            for (sc) |*x| x.* = @bitCast(@as(f16, @floatCast(0.005 + 0.015 * rnd.float(f32))));
        }
        var p: usize = 0;
        while (p < buf.len) {
            const k = std.c.write(fd, buf[p..].ptr, @min(8 << 20, buf.len - p));
            if (k <= 0) return error.Write;
            p += @intCast(k);
        }
    }
    _ = std.c.fsync(fd);
    try out.print("wrote {s} ({d:.0} MB{s})\n", .{ path, mb(size), if (compressed) ", compressible" else ", not compressed" });
}

const Rig = struct {
    a: std.mem.Allocator,
    io: std.Io,
    lay: bpx.Layout,
    fd: c_int,
    o: Opts,
    pool: *Pool,
    cfg: engine.Config,
    b: moe.Batch,
    x: []f32,
    y: []f32,
    logits: [][]f32, // [layer][n][E], the same for every cell
    masks: []pw.Mask,
    guess: []pw.Mask, // masks: 60% of each kept, as many wrong experts added

    fn init(a: std.mem.Allocator, io: std.Io, lay: bpx.Layout, fd: c_int, o: Opts, pool: *Pool) !Rig {
        var cfg: engine.Config = undefined;
        cfg.hidden_size = H;
        cfg.top_k = K;
        cfg.moe_inter = I;
        cfg.num_experts = E;
        cfg.shared_inter = I;
        cfg.norm_topk_prob = true;
        var prng = std.Random.DefaultPrng.init(5);
        const rnd = prng.random();
        const n = o.tokens;
        var r: Rig = .{ .a = a, .io = io, .lay = lay, .fd = fd, .o = o, .pool = pool, .cfg = cfg, .b = undefined, .x = try a.alloc(f32, n * H), .y = try a.alloc(f32, n * H), .logits = try a.alloc([]f32, lay.layers), .masks = try a.alloc(pw.Mask, lay.layers), .guess = try a.alloc(pw.Mask, lay.layers) };
        r.b = try moe.Batch.init(a, &r.cfg, n);
        r.b.prefill = true; // a short prefill's experts, as prefill runs them (xtier)
        for (r.x) |*v| v.* = rnd.floatNorm(f32);
        for (r.logits, r.masks) |*l, *m| {
            l.* = try a.alloc(f32, n * E);
            for (l.*) |*v| v.* = rnd.floatNorm(f32);
            m.* = @splat(0);
            pw.routed(l.*, n, K, E, m);
        }
        for (r.masks, r.guess) |m, *g| {
            g.* = @splat(0);
            var dropped: usize = 0;
            for (0..E) |e| if (bit(&m, e)) {
                if (rnd.float(f32) < 0.6) g[e / 64] |= @as(u64, 1) << @intCast(e % 64) else dropped += 1;
            };
            while (dropped > 0) {
                const e = rnd.uintLessThan(usize, E);
                if (bit(&m, e) or bit(g, e)) continue;
                g[e / 64] |= @as(u64, 1) << @intCast(e % 64);
                dropped -= 1;
            }
        }
        return r;
    }

    fn distinct(r: *const Rig) f64 {
        var c: usize = 0;
        for (r.masks) |m| for (m) |w| {
            c += @popCount(w);
        };
        return @as(f64, @floatFromInt(c)) / @as(f64, @floatFromInt(r.masks.len));
    }

    fn bytes(r: *const Rig) usize {
        const per = r.lay.guExp(0, 0) + 2 * r.lay.guScales() + r.lay.dnExp(0, 0) + 2 * r.lay.dnScales();
        return @as(usize, @intFromFloat(r.distinct() * @as(f64, @floatFromInt(r.masks.len)))) * per;
    }

    /// One run of cell c: ms of the expert phase (all layers, gaps excluded).
    fn cell(r: *Rig, c: Cell) !f64 {
        const size = r.lay.fileBytes();
        if (!c.cached) _ = linux.fadvise(r.fd, 0, 0, linux.POSIX_FADV.DONTNEED);
        if (c.stage) _ = linux.fadvise(r.fd, 0, @intCast(r.lay.fileBytes()), linux.POSIX_FADV.DONTNEED);
        const m = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, r.fd, 0);
        defer std.posix.munmap(m);
        filemap.add(m, r.fd, 0);
        defer filemap.remove(m);
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const ls = try arena.allocator().alloc(bpx.Layer, r.lay.layers);
        for (ls, 0..) |*l, li| l.* = try bpx.layerAt(arena.allocator(), m, r.lay, li, null);
        if (c.cached) _ = try r.pass(ls, .{}, false, null); // warm every routed page first
        if (!c.cached and resident(m) > 0) std.debug.print("coldread: {d} pages cached before a cold run\n", .{resident(m)});
        if (c.floor) return r.floor(ls, @intFromPtr(m.ptr));
        if (c.stage) {
            // truly cold: fadvise(0,0,DONTNEED) left pages resident above, so evict the
            // whole span the way pkg_cache.py does, then remap the layers over it
            _ = linux.fadvise(r.fd, 0, @intCast(size), linux.POSIX_FADV.DONTNEED);
            return r.stage(ls);
        }
        var t: ?*xtier.Tiers = null;
        if (c.note) {
            t = try xtier.Tiers.create(std.heap.page_allocator, ls, m, 0, false);
            t.?.willneed = true;
            xtier.current = t;
        }
        defer if (t) |tt| {
            xtier.current = null;
            tt.destroy(std.heap.page_allocator);
        };
        return r.pass(ls, .{ .on = c.warm }, c.warm, switch (c.ahead) {
            .none => null,
            .oracle => r.masks,
            .p60 => r.guess,
        });
    }

    fn pass(r: *Rig, ls: []const bpx.Layer, w0: pw.Warm, warm: bool, ahead: ?[]const pw.Mask) !f64 {
        var w = w0;
        defer w.stop();
        var wa: pw.Warm = .{ .on = true }; // the next layer's set, beside w
        defer wa.stop();
        var st: engine.State = undefined;
        st.pool = r.pool;
        const n = r.o.tokens;
        var ns: u64 = 0;
        for (ls, 0..) |l, li| {
            const t0 = os.monoNs();
            const lg = r.logits[li];
            if (warm) w.layer(r.io, li, l, lg, n, K);
            if (ahead) |am| if (li + 1 < ls.len) wa.post(r.io, li + 1, ls[li + 1], &am[li + 1]);
            for (0..n) |tk| moe.route(&r.cfg, lg[tk * E ..][0..E], r.b.sel[tk * K ..][0..K], r.b.wts[tk * K ..][0..K]);
            moe.sortSlots(&r.b, n * K, E);
            @memset(r.y, 0);
            moe.bpBatch(&r.cfg, &st, l, &r.b, n, r.x, r.y, 0, E);
            ns += os.monoNs() - t0;
            var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(r.o.gap_us * 1000) };
            _ = std.c.nanosleep(&ts, &ts);
        }
        return @as(f64, @floatFromInt(ns)) / 1e6;
    }

    /// B1's stager fill over every routed expert's ranges, no compute: ms (the pinned-buffer
    /// memcpy the Stager uploads is the mmap arm of stagePieces, timed elsewhere).
    fn stage(r: *Rig, ls: []const bpx.Layer) !f64 {
        const stg = @import("../engine/xpf_stage.zig");
        var s = stg.Stager{ .gpa = r.a, .io = r.io, .copy = null, .nhelp = 8 };
        const t0 = os.monoNs();
        // one seg per layer's whole file span, into a layer-sized sink: the ranges the
        // Stager uploads, at the layer's scale (8 MB steps are the Stager's business).
        for (ls) |l| {
            const first: [*]const u8 = @ptrCast(l.gu[0].data);
            const last: [*]const u8 = l.dn[l.dn.len - 1].data;
            const last_len = l.dn[l.dn.len - 1].rows * l.dn[l.dn.len - 1].cols / 2;
            const src = first[0 .. (@intFromPtr(last) - @intFromPtr(first)) + last_len];
            const sink = try r.a.alloc(u8, src.len);
            defer r.a.free(sink);
            const one = [_]stg.Seg{.{ .src = src, .dst = @intCast(@intFromPtr(sink.ptr)) }};
            try stg.stagePieces(&s, &one);
        }
        const ns_total: f64 = @floatFromInt(os.monoNs() - t0);
        return ns_total / 1e6;
    }

    /// 8 threads pread every routed expert's ranges of every layer, no compute: ms.
    fn floor(r: *Rig, ls: []const bpx.Layer, base: usize) !f64 {
        var list: std.ArrayList([]const u8) = .empty;
        for (ls, r.masks) |l, mk| for (0..E) |e| if (mk[e / 64] >> @intCast(e % 64) & 1 != 0) {
            var rs: [4][]const u8 = undefined;
            _ = @import("../engine/prefetch.zig").ranges(l, &.{@intCast(e)}, &rs);
            try list.appendSlice(r.a, &rs);
        };
        const F = struct {
            fn work(items: []const []const u8, next: *std.atomic.Value(usize), at0: usize, fd: c_int) void {
                const buf = std.heap.page_allocator.alloc(u8, 1 << 20) catch return;
                defer std.heap.page_allocator.free(buf);
                while (true) {
                    const k = next.fetchAdd(1, .monotonic);
                    if (k >= items.len) return;
                    const it = items[k];
                    var off = @intFromPtr(it.ptr) - at0;
                    var left = it.len;
                    while (left > 0) {
                        const got = linux.pread(fd, buf.ptr, @min(left, buf.len), @intCast(off));
                        if (linux.errno(got) != .SUCCESS or got == 0) break;
                        off += got;
                        left -= got;
                    }
                }
            }
        };
        var next: std.atomic.Value(usize) = .init(0);
        var th: [8]std.Thread = undefined;
        const t0 = os.monoNs();
        for (&th) |*t| t.* = try std.Thread.spawn(.{}, F.work, .{ list.items, &next, base, r.fd });
        for (th) |t| t.join();
        return @as(f64, @floatFromInt(os.monoNs() - t0)) / 1e6;
    }
};

fn bit(m: *const pw.Mask, e: usize) bool {
    return m[e / 64] >> @intCast(e % 64) & 1 != 0;
}

/// Pages of m in the page cache.
fn resident(m: []align(std.heap.page_size_min) const u8) usize {
    const pg = std.heap.pageSize();
    var vec: [4096]u8 = undefined;
    var n: usize = 0;
    var p: usize = 0;
    while (p < m.len) {
        const np = @min(vec.len, (m.len - p + pg - 1) / pg);
        if (linux.errno(linux.mincore(@constCast(m.ptr + p), @min(np * pg, m.len - p), &vec)) != .SUCCESS) return 0;
        for (vec[0..np]) |v| n += v & 1;
        p += np * pg;
    }
    return n;
}
