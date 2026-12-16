//! The correction head on the widened tiny model (docs/37): trainer and runtime agree, a short
//! fit helps on held-out text. ZINC_QCH_SWEEP=1 prints the variant/rank tables (qch_sweep.zig).
const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const qrt = @import("../engine/qch.zig");
const bpx = @import("../engine/bpx.zig");
const rot = @import("../engine/rot.zig");
const gl = @import("../engine/gptq_layer.zig");
const Wide = @import("../engine/determinism_test.zig").Wide;
const fit = @import("qch_fit.zig");
const Net = @import("qch.zig").Net;
const data = @import("data.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

/// Wide (RTN experts, unrotated) or, with gptq, the experts zn compile makes (GPTQ rotated,
/// refine, scale tune, GPTAQ).
pub const Bed = struct {
    w: Wide,
    ar: std.heap.ArenaAllocator,

    pub fn init(b: *Bed, gptq: bool) !void {
        try b.w.init();
        b.ar = .init(testing.allocator);
        if (!gptq) return;
        const m = &b.w.model;
        const a = b.ar.allocator();
        var st = try engine.State.init(testing.allocator, m);
        defer st.deinit();
        st.bf16_experts = true;
        var prng = std.Random.DefaultPrng.init(0xca1); // calibration: uniform ids, not the texts
        const ids = try a.alloc(u32, 512);
        for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(m.cfg.vocab_size));
        const l = bpx.Layout.forModel(m);
        const bytes = try a.alignedAlloc(u8, .@"64", l.fileBytes());
        @memset(bytes, 0);
        var sink: bpx.MemSink = .{ .bytes = bytes };
        _ = try gl.fill(testing.allocator, null, m, &st, ids, .{ .window = 256, .chunk = 128, .rot_seed = rot.default_seed, .refine = 1, .scale_tune = true, .gptaq = true, .cap = 200 }, .{ .bpx = l }, &sink, null);
        try bpx.attach(m, bytes);
    }

    pub fn deinit(b: *Bed) void {
        b.ar.deinit();
        b.w.deinit();
    }
};

/// n tokens sampled at temperature 0.8 from the BF16 model.
pub fn sample(a: std.mem.Allocator, m: *const engine.Model, n: usize, seed: u64) ![]u32 {
    var st = try engine.State.init(testing.allocator, m);
    defer st.deinit();
    st.bf16_experts = true;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const out = try a.alloc(u32, n);
    var t: u32 = rnd.uintLessThan(u32, @intCast(m.cfg.vocab_size));
    for (out) |*o| {
        o.* = t;
        const z = (try m.step(&st, t, true)).?;
        var mx: f32 = -std.math.inf(f32);
        for (z) |v| mx = @max(mx, v);
        var s: f32 = 0;
        for (z) |v| s += @exp((v - mx) / 0.8);
        var u = rnd.float(f32) * s;
        t = @intCast(z.len - 1);
        for (z, 0..) |v, i| {
            u -= @exp((v - mx) / 0.8);
            if (u <= 0) {
                t = @intCast(i);
                break;
            }
        }
    }
    return out;
}

/// Positions from windows of `win` + 1 tokens, each from fresh states: the quantized model's
/// lm_head input (xq) beside the BF16 model's (xb) and its logits. With `at`, both models'
/// HC streams after that layer too (sq, sb).
pub const Data = struct {
    n: usize = 0,
    k: usize,
    xq: []f32,
    xb: []f32,
    full: []f32,
    ids: []u32,
    lq: []f32,
    next: []u32,
    sq: []f32 = &.{},
    sb: []f32 = &.{},

    pub fn set(d: Data) fit.Set {
        return .{ .n = d.n, .k = d.k, .x = d.xq, .ids = d.ids, .lq = d.lq, .full = d.full, .next = d.next };
    }
};

pub fn collect(a: std.mem.Allocator, m: *const engine.Model, toks: []const u32, win: usize, k: usize, hook: ?engine.LayerHook, at: ?usize) !Data {
    const gpa = testing.allocator;
    const H = m.cfg.hidden_size;
    const V = m.cfg.vocab_size;
    const nw = toks.len / (win + 1);
    const n = nw * win;
    var d: Data = .{ .n = n, .k = k, .xq = try a.alloc(f32, n * H), .xb = try a.alloc(f32, n * H), .full = try a.alloc(f32, n * V), .ids = try a.alloc(u32, n * k), .lq = try a.alloc(f32, n * k), .next = try a.alloc(u32, n) };
    var ref = try engine.State.init(gpa, m);
    defer ref.deinit();
    ref.bf16_experts = true;
    var got = try engine.State.init(gpa, m);
    defer got.deinit();
    got.layer_hook = hook;
    const W = got.streams.len;
    const L = m.layers.len;
    const hq = try gpa.alloc(f32, L * W);
    defer gpa.free(hq);
    const hb = try gpa.alloc(f32, L * W);
    defer gpa.free(hb);
    const tq: engine.Trace = .{ .hidden = hq };
    const tb: engine.Trace = .{ .hidden = hb };
    if (at != null) {
        d.sq = try a.alloc(f32, n * W);
        d.sb = try a.alloc(f32, n * W);
        got.trace = &tq;
        ref.trace = &tb;
    }
    var p: usize = 0;
    for (0..nw) |wi| {
        const t = toks[wi * (win + 1) ..][0 .. win + 1];
        ref.reset(m);
        got.reset(m);
        for (0..win) |i| {
            const zb = (try m.step(&ref, t[i], true)).?;
            @memcpy(d.full[p * V ..][0..V], zb);
            _ = (try m.step(&got, t[i], true)).?;
            @memcpy(d.xq[p * H ..][0..H], got.x[0..H]);
            @memcpy(d.xb[p * H ..][0..H], ref.x[0..H]);
            if (at) |li| {
                @memcpy(d.sq[p * W ..][0..W], hq[li * W ..][0..W]);
                @memcpy(d.sb[p * W ..][0..W], hb[li * W ..][0..W]);
            }
            data.topk(zb, d.ids[p * k ..][0..k], d.lq[p * k ..][0..k]);
            d.next[p] = t[i + 1];
            p += 1;
        }
    }
    return d;
}

test "qch: zero B is exact, runtime equals trainer, a short fit lowers validation KL" {
    const gpa = testing.allocator;
    var b: Bed = undefined;
    try b.init(false);
    defer b.deinit();
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const a = ar.allocator();
    const m = &b.w.model;
    const H = m.cfg.hidden_size;
    const win = 64;
    const tr = try collect(a, m, try sample(a, m, 16 * (win + 1), 11), win, 16, null, null);
    const va = try collect(a, m, try sample(a, m, 4 * (win + 1), 22), win, 16, null, null);
    const te = try collect(a, m, try sample(a, m, 4 * (win + 1), 33), win, 16, null, null);
    const base = try fit.evalFull(gpa, null, null, m.lm_head, te.set());
    var net = try Net.init(gpa, H, 8, true, 1);
    defer net.deinit();
    const zero = try fit.evalFull(gpa, null, &net, m.lm_head, te.set());
    try testing.expectEqual(base.kl, zero.kl);
    const r = try fit.train(gpa, null, &net, m.lm_head, tr.set(), va.set(), .{ .epochs = 12, .batch = 64 }, null);
    try testing.expect(r.best < r.before);
    const after = try fit.evalFull(gpa, null, &net, m.lm_head, te.set());
    std.debug.print("qch tiny: held-out KL {d:.4} -> {d:.4} (rank 8, {d} train positions)\n", .{ base.kl, after.kl, tr.n });
    try testing.expect(after.kl < base.kl * 1.02); // a random model: little to learn (docs/37)

    // the runtime (engine/qch.zig) on the file's bytes gives the trainer's x'
    const bytes = try qrt.encode(a, H, 8, true, 0, net.a(), net.b());
    const al = try a.alignedAlloc(u8, .@"4", bytes.len);
    @memcpy(al, bytes);
    const q = try qrt.parse(al, H, 7);
    const n = 8;
    const x = try a.dupe(f32, te.xq[0 .. n * H]);
    const scratch = try a.alloc(f32, H + 8);
    q.apply(n, x, scratch);
    var ca = std.heap.ArenaAllocator.init(gpa);
    defer ca.deinit();
    const want = try a.alloc(f32, n * H);
    _ = try net.forward(.{ .gpa = gpa, .a = ca.allocator(), .pool = null }, n, te.xq[0 .. n * H], want);
    for (x, want) |g, w| try testing.expectApproxEqAbs(w, g, 1e-5 + 1e-5 * @abs(w));
    try testing.expectError(error.BadQch, qrt.parse(al, H + 1, null));
    try testing.expectError(error.QchOtherExperts, qrt.parse(try qrt.encode(a, H, 8, true, 5, net.a(), net.b()), H, 7));
}

/// Logits of `toks` by steps, then by one decodeBatch and a prefill (its last row).
fn paths(a: std.mem.Allocator, m: *const engine.Model, toks: []const u32) ![3][]f32 {
    const V = m.cfg.vocab_size;
    var st = try engine.State.init(testing.allocator, m);
    defer st.deinit();
    const steps = try a.alloc(f32, toks.len * V);
    for (toks, 0..) |t, i| @memcpy(steps[i * V ..][0..V], (try m.step(&st, t, true)).?);
    st.reset(m);
    const batch = try a.alloc(f32, toks.len * V);
    try m.decodeBatch(&st, toks, batch);
    st.reset(m);
    st.prefill_chunk = 4;
    return .{ steps, batch, try a.dupe(f32, (try m.prefill(&st, toks, true, null)).?) };
}

test "qch in the engine: none and a zero B give the same bits; steps, batches and prefill agree" {
    const gpa = testing.allocator;
    var b: Bed = undefined;
    try b.init(false);
    defer b.deinit();
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const a = ar.allocator();
    const m = &b.w.model;
    const H = m.cfg.hidden_size;
    const V = m.cfg.vocab_size;
    const toks = [_]u32{ 7, 231, 101, 88, 175, 303, 257, 283, 173, 28 };
    const none = try paths(a, m, &toks);
    var net = try Net.init(gpa, H, 4, true, 3);
    defer net.deinit();
    m.qch = .{ .H = H, .r = 4, .act = true, .a = net.a(), .b = net.b() };
    defer m.qch = null;
    const zero = try paths(a, m, &toks);
    for (none, zero) |x, y| try testing.expectEqualSlices(f32, x, y);
    for (net.b(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.05 - 0.1;
    const on = try paths(a, m, &toks);
    try testing.expect(!std.mem.eql(f32, none[0], on[0]));
    // the head moves each path's logits the same way (the paths differ a little already)
    for (0..toks.len * V) |i| try near(on[0][i] - none[0][i], on[1][i] - none[1][i]);
    const last = (toks.len - 1) * V;
    for (0..V) |i| try near(on[0][last + i] - none[0][last + i], on[2][i] - none[2][i]);
}

test "qch in the engine: ZINC_QCH is read per forward, not only at load" {
    // kld paired mode flips ZINC_QCH between candidates via setEnvPair: with a head
    // loaded, =0 must score exactly the no-head logits on every path, =1 (and unset)
    // the corrected ones.
    const gpa = testing.allocator;
    var b: Bed = undefined;
    try b.init(false);
    defer b.deinit();
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const a = ar.allocator();
    const m = &b.w.model;
    const H = m.cfg.hidden_size;
    const toks = [_]u32{ 7, 231, 101, 88, 175, 303, 257, 283, 173, 28 };
    const none = try paths(a, m, &toks);
    var net = try Net.init(gpa, H, 4, true, 3);
    defer net.deinit();
    for (net.b(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.05 - 0.1;
    m.qch = .{ .H = H, .r = 4, .act = true, .a = net.a(), .b = net.b() };
    defer m.qch = null;
    _ = setenv("ZINC_QCH", "0", 1);
    defer _ = unsetenv("ZINC_QCH");
    const off = try paths(a, m, &toks);
    for (none, off) |x, y| try testing.expectEqualSlices(f32, x, y);
    _ = setenv("ZINC_QCH", "1", 1);
    const on = try paths(a, m, &toks);
    try testing.expect(!std.mem.eql(f32, none[0], on[0]));
    _ = unsetenv("ZINC_QCH");
    const unset = try paths(a, m, &toks);
    for (on, unset) |x, y| try testing.expectEqualSlices(f32, x, y);
}

fn near(want: f32, got: f32) !void {
    try testing.expectApproxEqAbs(want, got, 2e-3 + 0.02 * @abs(want));
}
