//! The correction head on the device step and in verify rounds: steps move the logits as host
//! steps do, a round gives the steps' logits with it on (round_x_test's setup).
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model = @import("model.zig");
const Pool = @import("pool.zig").Pool;
const verify_dev = @import("verify_dev.zig");
const kld = @import("kld.zig");
const dt = @import("determinism_test.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const prompt = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79 };
const toks = [_]u32{ 17, 250, 99, 4, 61 };

const Path = enum { host, steps, round };

/// toks' logits after the prompt: host steps, device steps or one verify round.
fn run(m: *const model.Model, gpu: *Gpu, pool: *Pool, path: Path) ![]f32 {
    const gpa = testing.allocator;
    const V = m.cfg.vocab_size;
    var st = try model.State.init(gpa, m);
    defer st.deinit();
    st.pool = pool;
    const out = try gpa.alloc(f32, toks.len * V);
    errdefer gpa.free(out);
    if (path != .host) st.gpu = gpu;
    _ = try m.prefill(&st, &prompt, false, null);
    if (path == .host) {
        for (toks, 0..) |t, i| @memcpy(out[i * V ..][0..V], (try m.step(&st, t, true)).?);
        return out;
    }
    const d = try model.devstep.Dev.init(gpa, gpu, m);
    defer d.deinit();
    try testing.expect((d.qd != null) == (m.qch != null));
    try d.push(&st);
    st.dev = d;
    if (path == .steps) {
        for (toks, 0..) |t, i| @memcpy(out[i * V ..][0..V], (try m.step(&st, t, true)).?);
    } else {
        try verify_dev.run(m, &st, d, &toks, &.{toks.len}, out, null);
        try verify_dev.keep(m, &st, d, 0, &toks, toks.len);
    }
    try testing.expectEqual(prompt.len + toks.len, st.pos);
    return out;
}

test "qch on the GPU: device steps and verify rounds move the logits as host steps do" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    const H = m.cfg.hidden_size;
    const V = m.cfg.vocab_size;
    const r = 4;
    const ab = try gpa.alloc(f32, 2 * r * H);
    defer gpa.free(ab);
    for (ab, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.03 - 0.09;
    var off: [3][]f32 = undefined;
    var on: [3][]f32 = undefined;
    for (std.enums.values(Path), 0..) |p, i| off[i] = try run(m, gpu, pool, p);
    m.qch = .{ .H = H, .r = r, .act = false, .a = ab[0 .. r * H], .b = ab[r * H ..] };
    defer m.qch = null;
    for (std.enums.values(Path), 0..) |p, i| on[i] = try run(m, gpu, pool, p);
    defer for (off, on) |x, y| {
        gpa.free(x);
        gpa.free(y);
    };
    // device steps: the head moves each logit as on the host
    var moved: f32 = 0;
    for (on[0], off[0], on[1], off[1]) |h1, h0, d1, d0| {
        moved = @max(moved, @abs(h1 - h0));
        try testing.expectApproxEqAbs(h1 - h0, d1 - d0, 3e-3 + 0.02 * @abs(h1 - h0));
    }
    try testing.expect(moved > 0.1);
    // a round: the steps' logits, head and all
    for (0..2) |k| {
        const s = if (k == 0) off else on;
        var kl: f64 = 0;
        for (0..toks.len) |i| kl += kld.kl(s[1][i * V ..][0..V], s[2][i * V ..][0..V]);
        std.debug.print("qch on the GPU, a round vs steps, head {s}: mean KL {e:.2}\n", .{ if (k == 0) "off" else "on", kl / toks.len });
        try testing.expect(kl / toks.len < 1e-6);
    }
}

test "qch wider than the 8192 scratch still parses and applies" {
    const gpa = testing.allocator;
    const H = 8192;
    const r = 256;
    const a = try gpa.alloc(f32, r * H);
    defer gpa.free(a);
    const b = try gpa.alloc(f32, H * r);
    defer gpa.free(b);
    @memset(a, 0.001);
    @memset(b, 0.002);
    const bytes = try model.qch_mod.encode(gpa, H, r, false, 1, a, b);
    defer gpa.free(bytes);
    const q = try model.qch_mod.parse(bytes, H, 1);
    const x = try gpa.alloc(f32, 2 * H);
    defer gpa.free(x);
    for (x) |*v| v.* = 1;
    q.applyRows(2, x);
    try testing.expect(x[0] > 1);
}

test "review: wide Qch applyRows is exact per-row under concurrency" {
    const gpa = testing.allocator;
    const H = 8192;
    const r = 256;
    const a = try gpa.alloc(f32, r * H);
    defer gpa.free(a);
    const b = try gpa.alloc(f32, H * r);
    defer gpa.free(b);
    var prng = std.Random.DefaultPrng.init(5);
    for (a) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.01;
    for (b) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.01;
    const bytes = try model.qch_mod.encode(gpa, H, r, false, 1, a, b);
    defer gpa.free(bytes);
    const q = try model.qch_mod.parse(bytes, H, 1);
    const n = 8;
    const x0 = try gpa.alloc(f32, n * H);
    defer gpa.free(x0);
    for (x0, 0..) |*v, i| v.* = @floatFromInt(i % 7 + 1);
    const want = try gpa.dupe(f32, x0);
    defer gpa.free(want);
    q.applyRows(n, want);
    const got = try gpa.dupe(f32, x0);
    defer gpa.free(got);
    const Ctx = struct {
        q: model.qch_mod.Qch,
        x: []f32,
        n: usize,
        H: usize,
        th: []std.Thread,
        fn work(c: *@This(), t: usize) void {
            const m = c.n / c.th.len;
            c.q.applyRows(m, c.x[t * m * c.H ..][0 .. m * c.H]);
        }
    };
    var c: Ctx = .{ .q = q, .x = got, .n = n, .H = H, .th = undefined };
    var ths: [4]std.Thread = undefined;
    c.th = &ths;
    for (&ths, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Ctx.work, .{ &c, i });
    for (ths) |t| t.join();
    try testing.expectEqualSlices(f32, want, got);
}

test "qch on the GPU: ZINC_QCH=0 over a loaded head is the no-head logits" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    const H = m.cfg.hidden_size;
    const r = 4;
    const ab = try gpa.alloc(f32, 2 * r * H);
    defer gpa.free(ab);
    for (ab, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.03 - 0.09;
    m.qch = .{ .H = H, .r = r, .act = false, .a = ab[0 .. r * H], .b = ab[r * H ..] };
    defer m.qch = null;
    const off = try run(m, gpu, pool, .steps);
    defer gpa.free(off);
    _ = setenv("ZINC_QCH", "0", 1);
    defer _ = unsetenv("ZINC_QCH");
    const muted = try run(m, gpu, pool, .steps);
    defer gpa.free(muted);
    m.qch = null;
    const bare = try run(m, gpu, pool, .steps);
    defer gpa.free(bare);
    for (muted, bare) |x, y| try testing.expectApproxEqAbs(y, x, 3e-3 + 0.02 * @abs(y));
    try testing.expect(!std.mem.eql(f32, off, bare));
}
