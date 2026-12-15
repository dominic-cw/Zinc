//! Experts in the bitplane formats of the hand-written AVX-512 kernels (src/quant, src/cpu):
//! by default gate_up as BP3 (3-bit, 128-weight groups), down as Q4 (4-bit, docs/01 D6); a
//! plan can give each layer BP2, BP3, Q4 or Q8 for either (xmat.zig, xlayout.zig). They run at
//! 176-189 GMAC/s a core against ~20 for qmat's kernel. Activations go in as int8 with one
//! scale per 64 values (quantAct), as the GPU's int8 path.
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const Model = @import("model.zig").Model;
const Pool = @import("pool.zig").Pool;
const quantize = @import("quantize.zig");
const qmat = @import("qmat.zig");
const xfile = @import("xfile.zig");
const Calib = @import("calib.zig").Calib;
const diag = @import("diag.zig");
const rot = @import("rot.zig");

const G = 128; // weights per group in both formats
/// Activation values per int8 scale (quantAct).
pub const ag = 64;
/// Sums and scales quantAct writes for cols values (whole 128-groups).
pub fn actGroups(cols: usize) usize {
    return 2 * ((cols + G - 1) / G);
}

const xl = @import("xlayout.zig");
pub const Header = xl.Header;
pub const Plan = xl.Plan;
pub const Layout = xl.Layout;
pub const xmat = @import("xmat.zig");
pub const Kind = xmat.Kind;
pub const XMat = xmat.XMat;

/// One layer's experts, ready for the kernels (every expert of a layer has the same formats).
pub const Layer = struct {
    gu: []const XMat,
    dn: []const XMat,
    rot: ?rot.Rot = null, // inputs go in rotated (x before gate_up, h before down)
    /// bpx.cacheable's verdict, computed once at attach (item 5: no per-token rescan).
    /// Null only for hand-built test/bench layers, where cacheable() computes it on
    /// the spot; attach (layerAt) always sets it.
    cacheable_: ?bool = null,
};

/// Use a bitplane experts file for every layer (sets moe.bp). The bytes must outlive the model.
pub fn attach(model: *Model, bytes: []const u8) !void {
    var l = Layout.forModel(model);
    if (!l.ok()) return bad("the model's shape is not whole 128-weight groups");
    if (bytes.len < @sizeOf(Header)) return bad("too short");
    if (@intFromPtr(bytes.ptr) % @alignOf(u16) != 0) return bad("not aligned in memory");
    const h = std.mem.bytesToValue(Header, bytes[0..@sizeOf(Header)]);
    if (!std.mem.eql(u8, &h.magic, "Q4ZB") or (h.version < 1 or h.version > 4)) return bad("not a bitplane experts file");
    if (std.mem.indexOfNone(u8, &h._pad, &.{0}) != null or h._r != 0 or h.rot > 1) return bad("unknown header fields");
    const a0 = model.arena.allocator();
    if (h.version == 4) {
        const kt_len = @as(usize, h.layers) * h.experts * 2;
        if (h.layers != l.layers or h.experts != l.experts) return bad("made for another model shape");
        if (bytes.len < @sizeOf(Header) + kt_len) return bad("too short for its kind table");
        l.plan = Header.planFromTable(&h, a0, bytes[@sizeOf(Header)..][0..kt_len], l.layers, l.experts) orelse return bad("unknown expert formats");
    } else l.plan = h.plan() orelse return bad("unknown expert formats");
    if (h.rot == 1 and !(rot.ok(l.hidden) and rot.ok(l.inter))) return bad("rotated, but the sizes are not powers of two");
    if (h.layers != l.layers or h.experts != l.experts or h.hidden != l.hidden or h.inter != l.inter) return bad("made for another model shape");
    if (h.fingerprint != xfile.fingerprint(model)) return bad("made from other weights");
    if (bytes.len != l.fileBytes()) return bad("wrong size (damaged or truncated)");
    const a = model.arena.allocator();
    for (model.layers, 0..) |*layer, li| layer.moe.bp = try layerAt(a, bytes, l, li, if (h.rot == 1) h.rot_seed else null);
}

/// Layer li's experts in a file's bytes (laid out as `l`), inputs rotated by `seed` if given.
pub fn layerAt(a: std.mem.Allocator, bytes: []const u8, l: Layout, li: usize, seed: ?u64) !Layer {
    const m = try layerMats(a, l, li, bytes);
    var lay: Layer = .{ .gu = m[0], .dn = m[1], .rot = if (seed) |sd| try rot.Rot.init(a, sd, li, l.hidden, l.inter) else null };
    lay.cacheable_ = computeCacheable(lay);
    return lay;
}

fn computeCacheable(l: Layer) bool {
    if (l.gu.len == 0) return false;
    for (l.gu, l.dn) |g, d| {
        if (g.kind != l.gu[0].kind or d.kind != l.dn[0].kind) return false;
        if (g.kind == .q8 or d.kind == .q8 or g.kind == .tcq3 or d.kind == .tcq3) return false;
    }
    return true;
}

/// Layer li's matrices in `bytes` (a whole file of layout l; tcq3 reads its table from the header).
pub fn layerMats(a: std.mem.Allocator, l: Layout, li: usize, bytes: []const u8) ![2][]XMat {
    const gu = try a.alloc(XMat, l.experts);
    const dn = try a.alloc(XMat, l.experts);
    for (0..l.experts) |e| {
        gu[e] = .init(l.guKind(li, e), 2 * l.inter, l.hidden, @constCast(bytes.ptr + l.guPlanesAt(li, e)), @ptrCast(@alignCast(@constCast(bytes.ptr + l.guScalesAt(li, e)))));
        dn[e] = .init(l.dnKind(li, e), l.hidden, l.inter, @constCast(bytes.ptr + l.dnDataAt(li, e)), @ptrCast(@alignCast(@constCast(bytes.ptr + l.dnScalesAt(li, e)))));
        if (gu[e].kind == .tcq3) gu[e].table = bytes[@offsetOf(Header, "tcq_table")..][0..128];
        if (dn[e].kind == .tcq3) dn[e].table = bytes[@offsetOf(Header, "tcq_table")..][0..128];
    }
    return .{ gu, dn };
}

/// Whether the VRAM cache can serve the layer exactly as stored. The GPU slots hold at
/// most 4-bit codes and the cache's kernels run one layer's formats for every expert,
/// so a layer mixing formats between experts (or carrying q8/tcq3) stays on the CPU.
pub fn cacheable(l: Layer) bool {
    return l.cacheable_ orelse computeCacheable(l);
}

/// The widest gate_up and down formats (bits) of the model's cacheable layers: the VRAM
/// cache's slot size (xcache.slotBytesBits); Q4 if none.
pub fn widest(model: anytype) [2]u8 {
    var b: [2]u8 = .{ 0, 0 };
    for (model.layers) |*l| if (l.moe.bp) |bp| if (cacheable(bp)) {
        for (bp.gu) |g| b[0] = @max(b[0], g.kind.bits());
        for (bp.dn) |d| b[1] = @max(b[1], d.kind.bits());
    };
    return if (b[0] == 0) .{ 4, 4 } else b;
}

/// The layer's zero points (gate_up, down), for the VRAM cache's kernels.
pub fn zeroPoints(l: Layer) [2]f32 {
    return .{ l.gu[0].kind.zp(), l.dn[0].kind.zp() };
}

fn bad(msg: []const u8) error{BadExpertsFile} {
    diag.set("{s}", .{msg});
    return error.BadExpertsFile;
}

/// Put 8 rows' codes (one group of 128 each) into a BP3 tile (the oracle's layout).
pub fn packBp3(codes: *const [8][G]u8, tile: []u8) void {
    xmat.pack(.bp3, codes, tile);
}

/// Put 8 rows' codes into a Q4 tile (the oracle's layout).
pub fn packQ4(codes: *const [8][G]u8, tile: []u8) void {
    xmat.pack(.q4, codes, tile);
}

/// Quantize one expert matrix (rows x cols of `m`, from row r0) into tiles and scales.
/// `bits` 2, 3, 4 or 8 (xmat.Kind). Returns the error stats.
pub fn quantExpert(pool: ?*Pool, m: @import("mat.zig").Mat, r0: usize, rows: usize, bits: u8, imp: ?[]const f32, data: []u8, scales: []u16) Stats {
    return quantExpertRot(pool, m, r0, rows, bits, imp, null, data, scales);
}

/// quantExpert of W R^T: each row rotated by `signs` (rot.rotate) first.
pub fn quantExpertRot(pool: ?*Pool, m: @import("mat.zig").Mat, r0: usize, rows: usize, bits: u8, imp: ?[]const f32, signs: ?[]const f32, data: []u8, scales: []u16) Stats {
    const Job = struct {
        m: @import("mat.zig").Mat,
        r0: usize,
        bits: u8,
        imp: ?[]const f32,
        signs: ?[]const f32,
        data: []u8,
        scales: []u16,
        stats: [xl.max_hidden / 8]Stats = @splat(.{}),
        tiles: usize,
        fn work(p: *anyopaque, rt: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const cols = j.m.cols;
            const ng = cols / G;
            const kind = Kind.ofBits(j.bits).?;
            const fmt = kind.format();
            var w: [qmat.max_cols]f32 = undefined;
            var codes: [8][qmat.max_cols]u8 = undefined;
            var d: [8][qmat.max_cols / G]f16 = undefined;
            const slot = rt;
            for (0..8) |rr| {
                const row = w[0..cols];
                j.m.row(j.r0 + rt * 8 + rr, row);
                if (j.signs) |s| rot.rotate(s, row);
                for (row, 0..) |v, c| j.stats[slot].energy += (if (j.imp) |im| im[c] else 1) * v * v;
                j.stats[slot].err += quantize.rowCodes(fmt, .{ .imp = j.imp }, row, codes[rr][0..cols], d[rr][0..ng]);
            }
            const tb = kind.tileBytes();
            for (0..ng) |g| {
                var tc: [8][G]u8 = undefined;
                for (0..8) |rr| @memcpy(&tc[rr], codes[rr][g * G ..][0..G]);
                const tile = j.data[(rt * ng + g) * tb ..][0..tb];
                xmat.pack(kind, &tc, tile);
                // kernel: w = ws (c - zp), ours: w = d (2c - (L-1)) = 2d (c - (L-1)/2)
                for (0..8) |rr| j.scales[(rt * ng + g) * 8 + rr] = @bitCast(@as(f16, @floatCast(2.0 * @as(f32, d[rr][g]))));
            }
        }
    };
    var job: Job = .{ .m = m, .r0 = r0, .bits = bits, .imp = imp, .signs = signs, .data = data, .scales = scales, .tiles = rows / 8 };
    std.debug.assert(job.tiles <= job.stats.len and m.cols <= qmat.max_cols);
    if (pool) |p| p.run(job.tiles, &job, Job.work) else for (0..job.tiles) |t| Job.work(&job, t);
    var s: Stats = .{};
    for (job.stats) |t| s.add(t);
    return s;
}

const Stats = @import("xwrite.zig").Stats;
pub const Totals = struct { gate_up: Stats = .{}, down: Stats = .{} };

/// Quantize every expert into `sink` (`put(offset, bytes)`), weighted by `calib` if given.
pub fn fill(gpa: std.mem.Allocator, pool: ?*Pool, model: *const Model, cal: ?*const Calib, release: bool, sink: anytype, log: ?*std.Io.Writer) !Totals {
    return fillRot(gpa, pool, model, cal, null, release, sink, log);
}

/// fill, every expert's inputs rotated (signs from `seed`) when given. A diagonal
/// importance is flat after a Hadamard rotation, so `cal` is then ignored.
pub fn fillRot(gpa: std.mem.Allocator, pool: ?*Pool, model: *const Model, cal: ?*const Calib, seed: ?u64, release: bool, sink: anytype, log: ?*std.Io.Writer) !Totals {
    return fillPlan(gpa, pool, model, cal, seed, &.{}, release, sink, log);
}

/// fillRot with each layer's formats from `plan`.
pub fn fillPlan(gpa: std.mem.Allocator, pool: ?*Pool, model: *const Model, cal_in: ?*const Calib, seed: ?u64, plan: *const Plan, release: bool, sink: anytype, log: ?*std.Io.Writer) !Totals {
    var l = Layout.forModel(model);
    l.plan = plan.*;
    if (l.plan.trellis(l.layers, l.experts)) return bad("tcq3 is quantized by GPTQ only (zn quant --gptq --bitplane)");
    const cal = if (seed != null) null else cal_in;
    const I2 = 2 * l.inter;
    const gu_d = try gpa.alloc(u8, l.guTiles() * (l.hidden / G) * Kind.q8.tileBytes());
    defer gpa.free(gu_d);
    const gu_s = try gpa.alloc(u16, l.guScales());
    defer gpa.free(gu_s);
    const dn_d = try gpa.alloc(u8, l.dnTiles() * (l.inter / G) * Kind.q8.tileBytes());
    defer gpa.free(dn_d);
    const dn_s = try gpa.alloc(u16, l.dnScales());
    defer gpa.free(dn_s);
    const imp_gu = try gpa.alloc(f32, l.hidden);
    defer gpa.free(imp_gu);
    const imp_dn = try gpa.alloc(f32, l.inter);
    defer gpa.free(imp_dn);
    var tot: Totals = .{};
    // writes of one expert overlap the quantization of the next
    var aw: AsyncSink(@TypeOf(sink.*)) = .{ .gpa = gpa, .inner = sink };
    defer aw.deinit();
    for (model.layers, 0..) |*layer, li| {
        var lt: Totals = .{};
        const r: ?rot.Rot = if (seed) |s| try rot.Rot.init(gpa, s, li, l.hidden, l.inter) else null;
        defer if (r) |x| x.deinit(gpa);
        for (0..l.experts) |e| {
            const gk = l.guKind(li, e);
            const dk = l.dnKind(li, e);
            const gd = gu_d[0..l.guExp(li, e)];
            const dd = dn_d[0..l.dnExp(li, e)];
            try shutdown.check(); // Ctrl+C: the caller drops the partial file
            if (release and e + 1 < l.experts) {
                layer.moe.gate_up.rowsView((e + 1) * I2, I2).willNeed();
                layer.moe.down.rowsView((e + 1) * l.hidden, l.hidden).willNeed();
            }
            if (cal) |cb| {
                cb.importance(li, e, false, imp_gu);
                cb.importance(li, e, true, imp_dn);
            }
            lt.gate_up.add(quantExpertRot(pool, layer.moe.gate_up, e * I2, I2, gk.bits(), if (cal != null) imp_gu else null, if (r) |x| x.gu else null, gd, gu_s));
            lt.down.add(quantExpertRot(pool, layer.moe.down, e * l.hidden, l.hidden, dk.bits(), if (cal != null) imp_dn else null, if (r) |x| x.dn else null, dd, dn_s));
            try aw.put(l.guPlanesAt(li, e), gd);
            try aw.put(l.guScalesAt(li, e), std.mem.sliceAsBytes(gu_s));
            try aw.put(l.dnDataAt(li, e), dd);
            try aw.put(l.dnScalesAt(li, e), std.mem.sliceAsBytes(dn_s));
            try aw.commit();
            if (release) {
                layer.moe.gate_up.rowsView(e * I2, I2).dontNeed();
                layer.moe.down.rowsView(e * l.hidden, l.hidden).dontNeed();
            }
        }
        tot.gate_up.add(lt.gate_up);
        tot.down.add(lt.down);
        if (log) |w| {
            try w.print("layer {d}/{d}: relative error gate_up {e:.3}, down {e:.3}\n", .{ li + 1, l.layers, lt.gate_up.rel(), lt.down.rel() });
            try w.flush();
        }
    }
    try aw.finish();
    const h = Header.make(xfile.fingerprint(model), l, seed);
    if (l.plan.perExpert()) {
        const kt = try gpa.alloc(u8, l.kindTableBytes());
        defer gpa.free(kt);
        Header.writeKindTable(l, kt);
        try sink.put(@sizeOf(Header), kt);
    }
    try sink.put(0, std.mem.asBytes(&h));
    return tot;
}

// ---- kernels ----

/// x as int8 (aq, padded to whole 128-groups) with one scale and sum per `ag` values
/// (actGroups(x.len) of each). Callers may transform x first: it only sees the floats.
pub fn quantAct(x: []const f32, aq: []i8, sum: []i32, scale: []f32) void {
    const n = actGroups(x.len);
    std.debug.assert(aq.len >= n * ag and sum.len >= n and scale.len >= n);
    @import("../cpu/kern.zig").active().act(x.ptr, x.len, aq.ptr, sum.ptr, scale.ptr);
}

/// quantAct of v, first rotated in place (R v; the 1/sqrt(n) goes into the scales) when
/// `signs` is given.
pub fn quantRot(signs: ?[]const f32, v: []f32, aq: []i8, sum: []i32, scale: []f32) void {
    quantAct(rotIf(signs, v), aq, sum, scale);
    if (signs != null) {
        const k = 1 / @sqrt(@as(f32, @floatFromInt(v.len)));
        for (scale[0..actGroups(v.len)]) |*s| s.* *= k;
    }
}

fn rotIf(signs: ?[]const f32, v: []f32) []f32 {
    if (signs) |s| rot.apply(s, v);
    return v;
}

/// The layer's sign vectors for x (gate_up) and h (down), or null.
pub fn guSigns(l: Layer) ?[]const f32 {
    return if (l.rot) |r| r.gu else null;
}
pub fn dnSigns(l: Layer) ?[]const f32 {
    return if (l.rot) |r| r.dn else null;
}

pub fn gemvGateUp(m: *const bp3.Bp3Matrix, aq: []const i8, sum: []const i32, scale: []const f32, y: []f32) void {
    xmat.gemv(&XMat.ofBp3(m.*), aq.ptr, sum.ptr, scale.ptr, y.ptr);
}

pub fn gemvDown(m: *const q4.Q4Matrix, aq: []const i8, sum: []const i32, scale: []const f32, y: []f32) void {
    xmat.gemv(&XMat.ofQ4(m.*), aq.ptr, sum.ptr, scale.ptr, y.ptr);
}

/// gemvGateUp for several tokens at once (each tile decoded once); bit for bit the same y.
pub fn gemmGateUp(m: *const bp3.Bp3Matrix, aq: []const [*]const i8, sum: []const [*]const i32, scale: []const [*]const f32, y: []const [*]f32) void {
    xmat.gemm(&XMat.ofBp3(m.*), aq, sum, scale, y);
}

/// gemvDown for several tokens at once.
pub fn gemmDown(m: *const q4.Q4Matrix, aq: []const [*]const i8, sum: []const [*]const i32, scale: []const [*]const f32, y: []const [*]f32) void {
    xmat.gemm(&XMat.ofQ4(m.*), aq, sum, scale, y);
}

/// Tokens per expertTokens call, and the count from which it uses the batched kernels.
pub const max_tokens = 64;
const max_inter = xl.max_inter; // bounds expertTokens' stack buffers (~600 KB)
const ng2 = max_inter / ag;
pub var gemm_min: usize = 2; // zn bench experts: batched wins from 2 tokens

/// Expert e over up to max_tokens tokens (int8 inputs aq/sum/scale, outputs y[t][H]):
/// y = down(silu(gate) * up)(x), one gemv a token below gemm_min tokens, batched from it.
pub const TokUse = enum { prefill, decode };

pub fn expertTokens(l: Layer, e: usize, aq: []const [*]const i8, sum: []const [*]const i32, scale: []const [*]const f32, inter: usize, y: []const [*]f32, kind: TokUse) void {
    const nt = aq.len;
    std.debug.assert(nt <= max_tokens and inter <= max_inter);
    const xt = @import("xtier.zig");
    if (kind == .prefill) xt.notePrefill(l, @intCast(e)) else xt.noteDecode(l, @intCast(e)); // caller classifies (moe.Batch.prefill)
    const silu = @import("math.zig").siluX;
    var gu: [max_tokens * 2 * max_inter]f32 align(64) = undefined;
    var aq2: [max_tokens * max_inter]i8 align(64) = undefined;
    var sum2: [max_tokens * ng2]i32 = undefined;
    var s2: [max_tokens * ng2]f32 = undefined;
    var gp: [max_tokens][*]f32 = undefined;
    var ap: [max_tokens][*]const i8 = undefined;
    var sp: [max_tokens][*]const i32 = undefined;
    var cp: [max_tokens][*]const f32 = undefined;
    const batched = nt >= gemm_min;
    for (0..nt) |t| gp[t] = gu[t * 2 * inter ..].ptr;
    if (batched) xmat.gemm(&l.gu[e], aq, sum, scale, gp[0..nt]) else for (0..nt) |t| xmat.gemv(&l.gu[e], aq[t], sum[t], scale[t], gp[t]);
    for (0..nt) |t| {
        const g = gu[t * 2 * inter ..][0 .. 2 * inter];
        for (g[0..inter], g[inter..]) |*a, u| a.* = silu(a.*) * u;
        quantRot(dnSigns(l), g[0..inter], aq2[t * inter ..][0..inter], sum2[t * ng2 ..][0 .. inter / ag], s2[t * ng2 ..][0 .. inter / ag]);
        ap[t] = aq2[t * inter ..].ptr;
        sp[t] = sum2[t * ng2 ..].ptr;
        cp[t] = s2[t * ng2 ..].ptr;
    }
    if (batched) xmat.gemm(&l.dn[e], ap[0..nt], sp[0..nt], cp[0..nt], y) else for (0..nt) |t| xmat.gemv(&l.dn[e], ap[t], sp[t], cp[t], y[t]);
}

/// A sink over a byte buffer.
pub const MemSink = struct {
    bytes: []u8,
    pub fn put(self: *MemSink, at: usize, data: []const u8) !void {
        @memcpy(self.bytes[at..][0..data.len], data);
    }
};

test "bitplane packing: kernels equal a float dot of the same codes, scales and int8 x" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    const rows = 16;
    const cols = 256;
    const w = try gpa.alloc(f32, rows * cols);
    defer gpa.free(w);
    for (w) |*v| v.* = rnd.floatNorm(f32);
    const m: @import("mat.zig").Mat = .{ .enc = .f32, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(w) };
    var x: [cols]f32 = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32);
    var aq: [cols]i8 align(64) = undefined; // the kernels read it in 8-byte words
    for (0..4) |i| x[i * 61] = 30; // outliers: groups' scales differ
    var sum: [cols / ag]i32 = undefined;
    var scale: [cols / ag]f32 = undefined;
    quantAct(&x, &aq, &sum, &scale);
    inline for ([_]u8{ 3, 4 }) |bits| {
        const tb = if (bits == 3) bp3.tile_bytes else q4.tile_bytes;
        const data = try gpa.alloc(u8, rows / 8 * cols / G * tb);
        defer gpa.free(data);
        const scales = try gpa.alloc(u16, rows / 8 * cols / G * 8);
        defer gpa.free(scales);
        _ = quantExpert(null, m, 0, rows, bits, null, data, scales);
        var got: [rows]f32 = undefined;
        var oracle: [rows]f32 = undefined;
        if (bits == 3) {
            const bm: bp3.Bp3Matrix = .{ .rows = rows, .cols = cols, .n_groups = cols / G, .n_row_tiles = rows / 8, .planes = data.ptr, .scales_f16 = scales.ptr, .zeros_f16 = null };
            gemvGateUp(&bm, &aq, &sum, &scale, &got);
            bp3.quarry_gemv_bp3_oracle(&bm, &aq, &sum, &scale, &oracle);
        } else {
            const qm: q4.Q4Matrix = .{ .rows = rows, .cols = cols, .n_groups = cols / G, .n_row_tiles = rows / 8, .nibbles = data.ptr, .scales_f16 = scales.ptr, .zeros_f16 = null };
            gemvDown(&qm, &aq, &sum, &scale, &got);
            q4.zinc_gemv_q4_oracle(&qm, &aq, &sum, &scale, &oracle);
        }
        // reference from our own quantizer: same codes and scales, same int8 x
        const fmt: qmat.Format = .{ .bits = bits, .levels = @as(u8, 1) << bits, .group = G };
        const lm1: f32 = @floatFromInt(fmt.levels - 1);
        for (0..rows) |r| {
            var codes: [cols]u8 = undefined;
            var d: [cols / G]f16 = undefined;
            _ = quantize.rowCodes(fmt, .{}, w[r * cols ..][0..cols], &codes, &d);
            var ref: f64 = 0;
            for (0..cols) |c| ref += @as(f64, @as(f32, d[c / G]) * (2.0 * @as(f32, @floatFromInt(codes[c])) - lm1)) * @as(f64, @as(f32, @floatFromInt(aq[c])) * scale[c / ag]);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), oracle[r], 2e-3 * (1 + @abs(oracle[r])));
            try std.testing.expectApproxEqAbs(oracle[r], got[r], 1e-4 * (1 + @abs(oracle[r])));
        }
    }
}

/// Codes of row r (cols of them) from a BP3 matrix: the inverse of packBp3.
pub fn bp3Row(m: *const bp3.Bp3Matrix, r: usize, codes: []u8) void {
    XMat.ofBp3(m.*).rowCodes(r, codes);
}

/// Codes of row r from a Q4 matrix: the inverse of packQ4.
pub fn q4Row(m: *const q4.Q4Matrix, r: usize, codes: []u8) void {
    XMat.ofQ4(m.*).rowCodes(r, codes);
}

/// The f16 scale of (row r, group g), as stored for the kernels (w = s (code - zp)).
pub fn scaleAt(scales: [*]const u16, r: usize, g: usize, ng: usize) u16 {
    return scales[((r / 8) * ng + g) * 8 + r % 8];
}

test "bitplane rows unpack to the codes that were packed" {
    var codes: [8][G]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(8);
    for (&codes) |*row| for (row) |*c| {
        c.* = prng.random().int(u3);
    };
    var tile: [bp3.tile_bytes]u8 = undefined;
    packBp3(&codes, &tile);
    var sc: [8]u16 = @splat(0);
    const m: bp3.Bp3Matrix = .{ .rows = 8, .cols = G, .n_groups = 1, .n_row_tiles = 1, .planes = &tile, .scales_f16 = &sc, .zeros_f16 = null };
    var got: [G]u8 = undefined;
    for (0..8) |r| {
        bp3Row(&m, r, &got);
        try std.testing.expectEqualSlices(u8, &codes[r], &got);
    }
    for (&codes) |*row| for (row) |*c| {
        c.* = prng.random().int(u4);
    };
    var t4: [q4.tile_bytes]u8 = undefined;
    packQ4(&codes, &t4);
    const m4: q4.Q4Matrix = .{ .rows = 8, .cols = G, .n_groups = 1, .n_row_tiles = 1, .nibbles = &t4, .scales_f16 = &sc, .zeros_f16 = null };
    for (0..8) |r| {
        q4Row(&m4, r, &got);
        try std.testing.expectEqualSlices(u8, &codes[r], &got);
    }
}

/// Row tiles [t0, t1) of a BP3 matrix as a matrix of its own (rows are stored in 8-row tiles).
pub fn bp3Tiles(m: *const bp3.Bp3Matrix, t0: usize, t1: usize) bp3.Bp3Matrix {
    var v = m.*;
    v.rows = (t1 - t0) * 8;
    v.n_row_tiles = t1 - t0;
    v.planes = m.planes + t0 * m.n_groups * bp3.tile_bytes;
    v.scales_f16 = m.scales_f16 + t0 * m.n_groups * 8;
    if (m.zeros_f16) |z| v.zeros_f16 = z + t0 * m.n_groups * 8;
    return v;
}

/// Row tiles [t0, t1) of a Q4 matrix.
pub fn q4Tiles(m: *const q4.Q4Matrix, t0: usize, t1: usize) q4.Q4Matrix {
    var v = m.*;
    v.rows = (t1 - t0) * 8;
    v.n_row_tiles = t1 - t0;
    v.nibbles = m.nibbles + t0 * m.n_groups * q4.tile_bytes;
    v.scales_f16 = m.scales_f16 + t0 * m.n_groups * 8;
    if (m.zeros_f16) |z| v.zeros_f16 = z + t0 * m.n_groups * 8;
    return v;
}

/// One token through the experts `sel`: y[i] = down_i(silu(gate_i) * up_i)(x), x given as
/// int8 (aq, sum, scale: see quantAct). Each expert's rows are split in `parts` row ranges, so 8 experts
/// make 8 * parts tasks per phase: every thread gets work, and one slow thread no longer
/// holds up the layer. gu is [sel][2I], y is [sel][H].
pub fn experts(pool: ?*Pool, l: Layer, sel: []const u32, aq: []const i8, sum: []const i32, scale: []const f32, inter: usize, hidden: usize, parts: usize, gu: []f32, y: []f32) void {
    @import("xtier.zig").note(l, sel); // residency tiers count uses
    const Job = struct {
        l: Layer,
        sel: []const u32,
        aq: []const i8,
        sum: []const i32,
        scale: []const f32,
        I: usize,
        H: usize,
        parts: usize,
        gu: []f32,
        y: []f32,
        fn range(nt: usize, np: usize, part: usize) [2]usize {
            return .{ part * nt / np, (part + 1) * nt / np };
        }
        fn gateUp(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const e = i / j.parts;
            const m = &j.l.gu[j.sel[e]];
            const t = range(m.n_row_tiles, j.parts, i % j.parts);
            if (t[0] == t[1]) return;
            const v = m.tiles(t[0], t[1]);
            xmat.gemv(&v, j.aq.ptr, j.sum.ptr, j.scale.ptr, j.gu[e * 2 * j.I + t[0] * 8 ..].ptr);
        }
        fn down(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const e = i / j.parts;
            const m = &j.l.dn[j.sel[e]];
            const t = range(m.n_row_tiles, j.parts, i % j.parts);
            if (t[0] == t[1]) return;
            // each part redoes the expert's activation (I values): nothing shared, no barrier
            const g = j.gu[e * 2 * j.I ..][0 .. 2 * j.I];
            var act: [8192]f32 = undefined;
            for (act[0..j.I], g[0..j.I], g[j.I..]) |*a, gv, u| a.* = @import("math.zig").siluX(gv) * u;
            var aq2: [8192]i8 align(64) = undefined;
            var sum2: [8192 / ag]i32 = undefined;
            var s2: [8192 / ag]f32 = undefined;
            const n2 = j.I / ag;
            quantRot(dnSigns(j.l), act[0..j.I], aq2[0..j.I], sum2[0..n2], s2[0..n2]);
            const v = m.tiles(t[0], t[1]);
            xmat.gemv(&v, &aq2, &sum2, &s2, j.y[e * j.H + t[0] * 8 ..].ptr);
        }
    };
    var job: Job = .{ .l = l, .sel = sel, .aq = aq, .sum = sum, .scale = scale, .I = inter, .H = hidden, .parts = parts, .gu = gu, .y = y };
    const n = sel.len * parts;
    // an expert's down parts start when its gate/up parts are done: one dispatch a layer
    if (pool) |pl| return pl.runThen(n, parts, &job, Job.gateUp, Job.down);
    for (0..n) |i| Job.gateUp(&job, i);
    for (0..n) |i| Job.down(&job, i);
}

test "experts split into row ranges give exactly the whole-matrix result" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(11);
    const rnd = prng.random();
    const H = 256;
    const I = 128;
    const E = 3;
    const Mat = @import("mat.zig").Mat;
    var gus: [E]bp3.Bp3Matrix = undefined;
    var dns: [E]q4.Q4Matrix = undefined;
    for (0..E) |e| {
        const wg = try a.alloc(f32, 2 * I * H);
        for (wg) |*v| v.* = rnd.floatNorm(f32);
        const wd = try a.alloc(f32, H * I);
        for (wd) |*v| v.* = rnd.floatNorm(f32);
        const gd = try a.alloc(u8, 2 * I / 8 * (H / G) * bp3.tile_bytes);
        const gs = try a.alloc(u16, 2 * I * (H / G));
        _ = quantExpert(null, .{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, 3, null, gd, gs);
        const dd = try a.alloc(u8, H / 8 * (I / G) * q4.tile_bytes);
        const ds = try a.alloc(u16, H * (I / G));
        _ = quantExpert(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 4, null, dd, ds);
        gus[e] = .{ .rows = 2 * I, .cols = H, .n_groups = H / G, .n_row_tiles = 2 * I / 8, .planes = gd.ptr, .scales_f16 = gs.ptr, .zeros_f16 = null };
        dns[e] = .{ .rows = H, .cols = I, .n_groups = I / G, .n_row_tiles = H / 8, .nibbles = dd.ptr, .scales_f16 = ds.ptr, .zeros_f16 = null };
    }
    var xg: [E]XMat = undefined;
    var xd: [E]XMat = undefined;
    for (0..E) |e| {
        xg[e] = .ofBp3(gus[e]);
        xd[e] = .ofQ4(dns[e]);
    }
    const l: Layer = .{ .gu = &xg, .dn = &xd };
    const x = try a.alloc(f32, H);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    var aq: [H]i8 align(64) = undefined;
    var sum: [H / ag]i32 = undefined;
    var scale: [H / ag]f32 = undefined;
    quantAct(x, &aq, &sum, &scale);
    const sel = [_]u32{ 2, 0 };
    // reference: whole matrices, as moe.expertBp does
    var want: [sel.len * H]f32 = undefined;
    for (sel, 0..) |e, i| {
        var gu: [2 * I]f32 = undefined;
        gemvGateUp(&gus[e], &aq, &sum, &scale, &gu);
        var act: [I]f32 = undefined;
        for (&act, gu[0..I], gu[I..]) |*o, g, u| o.* = @import("math.zig").siluX(g) * u;
        var aq2: [I]i8 align(64) = undefined;
        var sum2: [I / ag]i32 = undefined;
        var s2: [I / ag]f32 = undefined;
        quantAct(&act, &aq2, &sum2, &s2);
        gemvDown(&dns[e], &aq2, &sum2, &s2, want[i * H ..][0..H]);
    }
    const pool = try Pool.create(gpa, std.testing.io, 4);
    defer pool.destroy();
    for ([_]?*Pool{ null, pool }) |pl| {
        for ([_]usize{ 1, 2, 3, 4 }) |parts| {
            var gu: [sel.len * 2 * I]f32 = undefined;
            var got: [sel.len * H]f32 = undefined;
            experts(pl, l, &sel, &aq, &sum, &scale, I, H, parts, &gu, &got);
            try std.testing.expectEqualSlices(f32, &want, &got);
        }
    }
}

test "batched kernels give exactly the per-token gemv results" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(12);
    const rnd = prng.random();
    const H = 512;
    const I = 256;
    const Mat = @import("mat.zig").Mat;
    const wg = try a.alloc(f32, 2 * I * H);
    for (wg) |*v| v.* = rnd.floatNorm(f32);
    const wd = try a.alloc(f32, H * I);
    for (wd) |*v| v.* = rnd.floatNorm(f32);
    const gd = try a.alloc(u8, 2 * I / 8 * (H / G) * bp3.tile_bytes + 4);
    const gs = try a.alloc(u16, 2 * I * (H / G));
    _ = quantExpert(null, Mat{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, 3, null, gd, gs);
    const dd = try a.alloc(u8, H / 8 * (I / G) * q4.tile_bytes);
    const ds = try a.alloc(u16, H * (I / G));
    _ = quantExpert(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 4, null, dd, ds);
    var gu = [_]bp3.Bp3Matrix{.{ .rows = 2 * I, .cols = H, .n_groups = H / G, .n_row_tiles = 2 * I / 8, .planes = gd.ptr, .scales_f16 = gs.ptr, .zeros_f16 = null }};
    var dn = [_]q4.Q4Matrix{.{ .rows = H, .cols = I, .n_groups = I / G, .n_row_tiles = H / 8, .nibbles = dd.ptr, .scales_f16 = ds.ptr, .zeros_f16 = null }};
    const T = 33;
    const x = try a.alloc(f32, T * H);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const aq = try a.alignedAlloc(i8, .@"64", T * H);
    const na = H / ag;
    const sum = try a.alloc(i32, T * na);
    const sc = try a.alloc(f32, T * na);
    var ap: [T][*]const i8 = undefined;
    var sp: [T][*]const i32 = undefined;
    var cp: [T][*]const f32 = undefined;
    for (0..T) |t| {
        if (t % 3 == 0) x[t * H + 7 * t] = 25; // some outliers
        quantAct(x[t * H ..][0..H], aq[t * H ..][0..H], sum[t * na ..][0..na], sc[t * na ..][0..na]);
        ap[t] = aq[t * H ..].ptr;
        sp[t] = sum[t * na ..].ptr;
        cp[t] = sc[t * na ..].ptr;
    }
    // down reads the first I values (I / ag sums and scales) of each token's x
    const want = try a.alloc(f32, T * 2 * I);
    const got = try a.alloc(f32, T * 2 * I);
    const want2 = try a.alloc(f32, T * H);
    const got2 = try a.alloc(f32, T * H);
    var yp: [T][*]f32 = undefined;
    // also an odd number of row tiles, the last one partial
    var vg = bp3Tiles(&gu[0], 1, gu[0].n_row_tiles);
    vg.rows -= 3;
    var vd = q4Tiles(&dn[0], 1, dn[0].n_row_tiles);
    vd.rows -= 3;
    for ([_]bp3.Bp3Matrix{ gu[0], vg }, [_]q4.Q4Matrix{ dn[0], vd }) |mg, md| {
        for (0..T) |t| {
            gemvGateUp(&mg, aq[t * H ..][0..H], sum[t * na ..][0..na], sc[t * na ..][0..na], want[t * 2 * I ..][0..mg.rows]);
            gemvDown(&md, aq[t * H ..][0..I], sum[t * na ..][0 .. I / ag], sc[t * na ..][0 .. I / ag], want2[t * H ..][0..md.rows]);
        }
        for ([_]usize{ 1, 2, 5, 16, 33 }) |nt| {
            @memset(got, 0);
            @memset(got2, 0);
            for (0..nt) |t| yp[t] = got[t * 2 * I ..].ptr;
            gemmGateUp(&mg, ap[0..nt], sp[0..nt], cp[0..nt], yp[0..nt]);
            for (0..nt) |t| yp[t] = got2[t * H ..].ptr;
            gemmDown(&md, ap[0..nt], sp[0..nt], cp[0..nt], yp[0..nt]);
            for (0..nt) |t| {
                try std.testing.expectEqualSlices(u32, @ptrCast(want[t * 2 * I ..][0..mg.rows]), @ptrCast(got[t * 2 * I ..][0..mg.rows]));
                try std.testing.expectEqualSlices(u32, @ptrCast(want2[t * H ..][0..md.rows]), @ptrCast(got2[t * H ..][0..md.rows]));
            }
        }
    }
    // a whole expert: per-token below gemm_min, batched from it
    const l: Layer = .{ .gu = &.{XMat.ofBp3(gu[0])}, .dn = &.{XMat.ofQ4(dn[0])} };
    const saved = gemm_min;
    defer gemm_min = saved;
    for (0..T) |t| yp[t] = want2[t * H ..].ptr;
    gemm_min = max_tokens + 1;
    expertTokens(l, 0, &ap, &sp, &cp, I, &yp, .decode);
    for (0..T) |t| yp[t] = got2[t * H ..].ptr;
    gemm_min = 1;
    expertTokens(l, 0, &ap, &sp, &cp, I, &yp, .decode);
    try std.testing.expectEqualSlices(u32, @ptrCast(want2), @ptrCast(got2));
}

/// Wraps a sink so the file writes of one expert run on a thread while the next expert is
/// quantized: put() copies, commit() hands the expert's pieces over (after the previous
/// expert's writes finished), finish() waits for the last.
pub fn AsyncSink(comptime S: type) type {
    return struct {
        const Self = @This();
        const Piece = struct { at: usize, off: usize, len: usize };
        gpa: std.mem.Allocator,
        inner: *S,
        bytes: [2]std.ArrayList(u8) = .{ .empty, .empty },
        pieces: [2]std.ArrayList(Piece) = .{ .empty, .empty },
        cur: usize = 0,
        thread: ?std.Thread = null,
        failed: ?anyerror = null,

        pub fn deinit(s: *Self) void {
            s.finish() catch {};
            for (&s.bytes, &s.pieces) |*b, *p| {
                b.deinit(s.gpa);
                p.deinit(s.gpa);
            }
        }

        pub fn put(s: *Self, at: usize, data: []const u8) !void {
            const b = &s.bytes[s.cur];
            try s.pieces[s.cur].append(s.gpa, .{ .at = at, .off = b.items.len, .len = data.len });
            try b.appendSlice(s.gpa, data);
        }

        fn write(s: *Self, which: usize) void {
            for (s.pieces[which].items) |p| {
                s.inner.put(p.at, s.bytes[which].items[p.off..][0..p.len]) catch |e| {
                    s.failed = e;
                    return;
                };
            }
        }

        pub fn commit(s: *Self) !void {
            try s.wait();
            s.thread = try std.Thread.spawn(.{}, write, .{ s, s.cur });
            s.cur ^= 1;
            s.bytes[s.cur].clearRetainingCapacity();
            s.pieces[s.cur].clearRetainingCapacity();
        }

        fn wait(s: *Self) !void {
            if (s.thread) |t| t.join();
            s.thread = null;
            if (s.failed) |e| return e;
        }

        pub fn finish(s: *Self) !void {
            try s.wait();
        }
    };
}

test "the async sink writes the same bytes as writing directly" {
    const gpa = std.testing.allocator;
    const want = try gpa.alloc(u8, 1 << 16);
    defer gpa.free(want);
    const got = try gpa.alloc(u8, 1 << 16);
    defer gpa.free(got);
    @memset(want, 0);
    @memset(got, 0);
    var direct: MemSink = .{ .bytes = want };
    var inner: MemSink = .{ .bytes = got };
    var s: AsyncSink(MemSink) = .{ .gpa = gpa, .inner = &inner };
    defer s.deinit();
    var prng = std.Random.DefaultPrng.init(4);
    const rnd = prng.random();
    var data: [700]u8 = undefined;
    for (0..60) |round| {
        for (0..4) |_| { // an expert's four pieces
            const n = rnd.intRangeAtMost(usize, 1, data.len);
            const at = rnd.uintLessThan(usize, want.len - n);
            rnd.bytes(data[0..n]);
            try direct.put(at, data[0..n]);
            try s.put(at, data[0..n]);
        }
        if (round % 2 == 0) try s.commit();
    }
    try s.commit();
    try s.finish();
    try std.testing.expectEqualSlices(u8, want, got);
}

test "attach refuses a file whose layout the model cannot use" {
    const gpa = std.testing.allocator;
    const model_zig = @import("model.zig");
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(model_zig.testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, model_zig.testdata.config);
    defer model.deinit();
    // the tiny model's hidden (48) is not whole 128-weight groups: the layout is empty
    const l = Layout.forModel(&model);
    try std.testing.expect(!l.ok());
    const buf = try gpa.alignedAlloc(u8, .@"64", l.fileBytes());
    defer gpa.free(buf);
    @memset(buf, 0);
    const h: Header = .{ .fingerprint = xfile.fingerprint(&model), .layers = @intCast(l.layers), .experts = @intCast(l.experts), .hidden = @intCast(l.hidden), .inter = @intCast(l.inter) };
    @memcpy(buf[0..@sizeOf(Header)], std.mem.asBytes(&h));
    try std.testing.expectError(error.BadExpertsFile, attach(&model, buf));
    for (model.layers) |layer| try std.testing.expect(layer.moe.bp == null);
}
