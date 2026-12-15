const std = @import("std");
const Model = @import("model.zig").Model;
const Mat = @import("mat.zig").Mat;
const Hyper = @import("hyper.zig").Hyper;
const gpu_mod = @import("gpu.zig");
const Gpu = gpu_mod.Gpu;
const prec = @import("gpu_prec.zig");
const tc = @import("trunk_cache.zig");

pub const Options = struct {
    /// Also the routed experts (only sensible for small test models).
    experts: bool = false,
    /// Drop the host pages of each uploaded matrix. Only for mmap'd checkpoints:
    /// on anonymous memory this would zero the data.
    release_host: bool = false,
    /// VRAM left free for scratch buffers and the desktop.
    reserve: u64 = 512 << 20,
    /// Store weights as int8 with an f16 scale per 64 (half the VRAM of bf16).
    q8: bool = false,
    /// With q8: the precision classes of gpu_prec.zig (false: every int8-able one per 64).
    classes: bool = true,
    /// With q8: matrices that would go up as int8 per 64 and have q6/q4 kernels go up packed.
    q6: bool = false,
    q4: bool = false,
    /// The ledger account the matrices count in (mem.zig).
    acct: @import("../mem/mem.zig").Vram = .trunk,
};

pub const Summary = struct { matrices: usize = 0, bytes: u64 = 0, skipped_bytes: u64 = 0, skipped_host: u64 = 0, q8: bool = false, fine_bytes: u64 = 0, raw_bytes: u64 = 0, q6_bytes: u64 = 0, q4_bytes: u64 = 0, missing: u64 = 0, total: u64 = 0, group_failed: usize = 0 };

/// An upload that did not fit at start left matrices on the CPU (skipped_bytes > 0).
/// Retry it later (serve's governor tick) once free VRAM covers the missing bytes
/// plus the reserve upload kept: upload() skips what is already resident, so a
/// retry moves only the rest, in the same layout.
pub const Pending = struct {
    opts: Options = .{},
    missing: u64 = 0, // device bytes not resident
    needed: u64 = 0, // total trunk device bytes (resident + missing)

    pub fn of(s: Summary, opts: Options) Pending {
        return .{ .opts = opts, .missing = s.skipped_bytes, .needed = s.bytes + s.skipped_bytes };
    }

    pub fn fits(p: *const Pending, free: u64) bool {
        return p.missing > 0 and free >= p.missing + p.opts.reserve;
    }
};

/// The loud line when the trunk did not fit at start: free VRAM then, and what was needed.
pub fn formatShortfall(out: *std.Io.Writer, free_vram: u64, s: Summary) !void {
    if (s.skipped_bytes == 0) return;
    const gib = 1024.0 * 1024.0 * 1024.0;
    const g = struct {
        fn f(x: u64) f64 {
            return @as(f64, @floatFromInt(x)) / gib;
        }
    }.f;
    try out.print("zn: WARNING: only {d:.2} GiB VRAM free at start, but the trunk needs {d:.2} GiB: {d:.2} GiB did not fit and stays on the CPU for now (zn serve retries the upload when VRAM frees; restart zn if decode is slow in the meantime)\n", .{ g(free_vram), g(s.bytes + s.skipped_bytes), g(s.skipped_bytes) });
}

/// Bytes the per-token weights take on the host (their bf16 size in VRAM).
pub fn needed(model: *const Model) u64 {
    var list: std.ArrayList(Mat) = .empty;
    defer list.deinit(std.heap.page_allocator);
    collect(std.heap.page_allocator, &list, model, false) catch return 0;
    var n: u64 = 0;
    for (list.items) |m| n += m.data.len;
    return n;
}

const n_classes = @backingInt(prec.Class.router) + 1;

/// VRAM bytes per precision class (gpu_prec.Class), each as int8, fine int8 and bf16.
pub fn classSizes(model: *const Model) [n_classes]prec.Sizes {
    var out: [n_classes]prec.Sizes = @splat(.{});
    var list: std.ArrayList(Mat) = .empty;
    defer list.deinit(std.heap.page_allocator);
    collect(std.heap.page_allocator, &list, model, false) catch return out;
    for (list.items) |m| {
        const c = prec.classOf(model, m) orelse continue;
        const pack: prec.Pack = if (prec.trunk_q4 and prec.q4Role(model, m)) .q4 else if ((prec.trunk_q6 and prec.q6Role(model, m)) or (prec.trunk_q4 and prec.q6FallbackRole(model, m))) .q6 else .q8;
        const z = prec.sizesForPack(m, pack);
        const o = &out[@backingInt(c)];
        o.q8 += z.q8;
        o.fine += z.fine;
        o.bf16 += z.bf16;
    }
    return out;
}

/// Copy every matrix a token always reads (all but the experts and n-gram table) to VRAM,
/// as far as free VRAM allows.
pub fn upload(gpu: *Gpu, model: *const Model, opts: Options) !Summary {
    var list: std.ArrayList(Mat) = .empty;
    defer list.deinit(gpu.gpa);
    try collect(gpu.gpa, &list, model, opts.experts);

    var s: Summary = .{ .q8 = opts.q8 };
    const was = gpu.weights;
    gpu.weights = opts.acct;
    defer gpu.weights = was;
    var total: u64 = 0;
    for (list.items) |m| total += sizeOf(m, kindOf(model, opts, m));
    s.total = total;
    for (list.items) |m| if (gpu.find(m) == null) {
        s.missing += sizeOf(m, kindOf(model, opts, m));
    };
    var bar: @import("startup.zig").Progress = .{ .what = "zn: copying weights to the GPU", .total = total };
    defer bar.update(total);
    // matrices that read the same input go up together: the GPU runs each group as one
    for (model.layers) |*l| {
        for ([_]*const Hyper{ &l.attn_hc, &l.mlp_hc }) |h| if (h.inject) |inj| group(gpu, model, opts, &s, false, &.{ h.down, inj });
        if (l.gdn) |g| group(gpu, model, opts, &s, false, &.{ g.qkv, g.z, g.a, g.b });
        if (l.attn) |at| group(gpu, model, opts, &s, false, &.{ at.q, at.k, at.v, at.idx });
        group(gpu, model, opts, &s, false, &.{ l.moe.sh_gate, l.moe.sh_up });
        group(gpu, model, opts, &s, true, &.{ l.moe.router, l.moe.sh_scale });
    }
    for (list.items) |m| {
        const k = kindOf(model, opts, m);
        s.q8 = s.q8 or k != .raw;
        const size = sizeOf(m, k);
        if (gpu.find(m) == null) { // else it went up in a group
            if (s.skipped_bytes > 0 or gpu.freeVram() < size + opts.reserve) {
                s.skipped_bytes += size;
                s.skipped_host += m.data.len; // as the CPU reads it (needed's measure)
                continue;
            }
            if (opts.release_host and !cached(gpu, &.{m}, k)) m.willNeed();
            switch (k) {
                .raw => try gpu.upload(m),
                .q8 => try gpu.uploadQ8(m),
                .q6 => try gpu.uploadQ6(m),
                .q4 => try gpu.uploadQ4(m),
                .fine => try gpu.uploadQ8G(m, prec.fineGl(), true),
            }
            if (opts.release_host) m.dontNeed();
        }
        s.matrices += 1;
        s.bytes += size;
        bar.update(s.bytes);
        if (k == .fine) s.fine_bytes += size;
        if (k == .q6) s.q6_bytes += size;
        if (k == .q4) s.q4_bytes += size;
        if (k == .raw) s.raw_bytes += size;
    }
    if (opts.acct == .trunk) noteHost(s.skipped_host);
    return s;
}

/// The trunk's bytes the CPU runs, read from the mapped file: the ledger's RAM `trunk`
/// (file pages, not anonymous). All of it on a CPU run; after an upload, what did not fit.
pub fn noteHost(bytes: u64) void {
    @import("../mem/mem.zig").ram.getPtr(.trunk).set(bytes);
}

const Kind = enum { raw, q8, fine, q6, q4 };

/// Whether the trunk cache holds `ms` as `k`: then the checkpoint is not read ahead.
fn cached(gpu: *const Gpu, ms: []const Mat, k: Kind) bool {
    const gl: u8 = switch (k) {
        .raw => return tc.has(gpu.cache, ms, .raw, 0, 0),
        .q6 => return tc.has(gpu.cache, ms, .q6, 6, gpu_mod.q6gRowBytes(ms[0].cols, 64)),
        .q4 => return tc.has(gpu.cache, ms, .q4, 6, gpu_mod.q4gRowBytes(ms[0].cols, 64)),
        .q8 => 6,
        .fine => prec.fineGl(),
    };
    const pre = for (ms) |m| {
        if (m.enc == .q8r64) break true;
    } else false;
    const g: u8 = if (pre) 6 else gl;
    return tc.has(gpu.cache, ms, .q8, g, Gpu.q8gRowBytes(ms[0].cols, g));
}

/// q8r64 (from a package) is int8 already; without opts.q8 the rest goes up as stored.
fn kindOf(model: *const Model, opts: Options, m: Mat) Kind {
    const k = kindOf8(model, opts, m);
    if (k == .q8 and opts.q4 and prec.q4Role(model, m)) return .q4;
    return if (k == .q8 and ((opts.q6 and prec.q6Role(model, m)) or (opts.q4 and prec.q6FallbackRole(model, m)))) .q6 else k;
}

fn kindOf8(model: *const Model, opts: Options, m: Mat) Kind {
    if (m.enc == .q8r64) return .q8;
    if (!opts.q8 or !Gpu.q8Ok(m)) return .raw;
    if (!opts.classes) return if (prec.classOf(model, m) == .router) .raw else .q8;
    return switch (prec.of(model, m)) {
        .q8 => .q8,
        .fine => .fine,
        .bf16 => .raw,
    };
}

fn sizeOf(m: Mat, k: Kind) usize {
    return switch (k) {
        .raw => m.data.len,
        .q8 => m.rows * Gpu.q8RowBytes(m.cols),
        .fine => m.rows * Gpu.q8gRowBytes(m.cols, prec.fineGl()),
        .q6 => m.rows * gpu_mod.q6gRowBytes(m.cols, 64),
        .q4 => m.rows * gpu_mod.q4gRowBytes(m.cols, 64),
    };
}

/// Upload each run of `ms` that shares a layout as one buffer, if it fits; the rest is left
/// to the one-by-one loop. Float runs are eligible when opts.q8 or allow_raw is set.
fn group(gpu: *Gpu, model: *const Model, opts: Options, s: *Summary, allow_raw: bool, ms: []const Mat) void {
    var i: usize = 0;
    while (i < ms.len) {
        const k = kindOf(model, opts, ms[i]);
        var j = i + 1;
        while (j < ms.len and kindOf(model, opts, ms[j]) == k and ms[j].enc == ms[i].enc) j += 1;
        defer i = j;
        const run = ms[i..j];
        if (run.len < 2 or (k == .raw and !opts.q8 and !allow_raw)) continue;
        var size: usize = 0;
        for (run) |m| size += sizeOf(m, k);
        if (gpu.freeVram() < size + opts.reserve) continue;
        if (opts.release_host and !cached(gpu, run, k)) for (run) |m| m.willNeed();
        (switch (k) {
            .raw => gpu.uploadMany(run),
            .q8 => gpu.uploadQ8ManyG(run, 6, false),
            .q6 => gpu.uploadQ6Many(run),
            .q4 => gpu.uploadQ4Many(run),
            .fine => gpu.uploadQ8ManyG(run, prec.fineGl(), true),
        }) catch {
            s.group_failed += 1;
            continue;
        };
        if (opts.release_host) for (run) |m| m.dontNeed();
    }
}

pub fn collect(a: std.mem.Allocator, list: *std.ArrayList(Mat), model: *const Model, experts: bool) !void {
    for (model.layers) |*l| {
        try hyper(a, list, &l.attn_hc);
        try hyper(a, list, &l.mlp_hc);
        if (l.gdn) |g| try list.appendSlice(a, &.{ g.qkv, g.z, g.a, g.b, g.out });
        if (l.attn) |at| try list.appendSlice(a, &.{ at.q, at.k, at.v, at.o, at.idx });
        if (l.ple) |p| try list.appendSlice(a, &.{ p.key, p.value });
        const m = l.moe;
        try list.appendSlice(a, &.{ m.router, m.sh_gate, m.sh_up, m.sh_down, m.sh_scale });
        if (experts) try list.appendSlice(a, &.{ m.gate_up, m.down });
    }
    try hyper(a, list, &model.mixer);
    try list.append(a, model.lm_head);
}

fn hyper(a: std.mem.Allocator, list: *std.ArrayList(Mat), h: *const Hyper) !void {
    try list.appendSlice(a, &.{ h.down, h.up });
    if (h.inject) |m| try list.append(a, m);
}

test "Pending: fits only when free VRAM covers the missing trunk plus the reserve" {
    var p: Pending = .{ .opts = .{ .reserve = 100 }, .missing = 1000, .needed = 1500 };
    try std.testing.expect(!p.fits(0));
    try std.testing.expect(!p.fits(1099));
    try std.testing.expect(p.fits(1100));
    try std.testing.expect(p.fits(1 << 40));
    p.missing = 0;
    try std.testing.expect(!p.fits(1 << 40)); // complete: nothing waiting
}

test "formatShortfall prints WARNING with free and needed, and nothing when complete" {
    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try formatShortfall(&w, 0, .{});
    try std.testing.expectEqual(@as(usize, 0), w.buffered().len);
    const gib: u64 = 1 << 30;
    try formatShortfall(&w, 1 * gib, .{ .bytes = 1 * gib, .skipped_bytes = 2 * gib });
    const txt = w.buffered();
    try std.testing.expect(std.mem.indexOf(u8, txt, "WARNING") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "1.00 GiB") != null); // free at start
    try std.testing.expect(std.mem.indexOf(u8, txt, "3.00 GiB") != null); // needed
    try std.testing.expect(std.mem.indexOf(u8, txt, "2.00 GiB did not fit") != null);
}
