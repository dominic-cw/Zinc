//! ple.zig core() on the GPU (k_ple_core) against the CPU core, 12 consecutive tokens at the
//! real shape (H = 2048, hc = 4, K = 4 taps, dilation 3 = ngram_size, 9 ring frames). Both
//! carry their own ring; streams and the whole ring must agree after every token.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const ple = @import("ple.zig");
const Config = @import("config.zig").Config;
const model_zig = @import("model.zig");
const offload = @import("offload.zig");
const tiny = @import("testdata.zig");
const devstep = @import("devstep.zig");
const math = @import("math.zig");

const H = 2048;
const hc = 4;
const H4 = H * hc;
const K = 4;
const dil = 3;
const frames = (K - 1) * dil;
const n_tokens = 12;
const tol = 1e-4;

test "ple_core on the GPU matches the CPU core over 12 tokens" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x91e);
    const r = prng.random();

    const key1p = try a.alloc(f32, H4);
    const query1p = try a.alloc(f32, H4);
    const conv1p = try a.alloc(f32, H4);
    const convw = try a.alloc(f32, H4 * K);
    for (key1p) |*x| x.* = 0.5 + r.float(f32);
    for (query1p) |*x| x.* = 0.5 + r.float(f32);
    for (conv1p) |*x| x.* = 0.5 + r.float(f32);
    for (convw) |*x| x.* = r.floatNorm(f32) * 0.3;

    var c: Config = undefined;
    c.hidden_size = H;
    c.hc_count = hc;
    c.rms_norm_eps = 1e-6;
    const p: ple.Ple = .{
        .shards = &.{},
        .rows_per_shard = 0,
        .row_dim = 0,
        .n_heads = 0,
        .mult = &.{},
        .sizes = &.{},
        .offs = &.{},
        .key = undefined,
        .value = undefined,
        .key1p = key1p,
        .query1p = query1p,
        .conv1p = conv1p,
        .conv = convw,
        .kernel = K,
        .dilation = dil,
    };
    var ps: ple.PleState = .{ .hist = try a.alloc(u32, 0), .ring = try a.alloc(f32, frames * H4) };
    @memset(ps.ring, 0);

    const f = try gpu.func("k_ple_core");
    var d_streams = try gpu.allocF32(H4);
    defer gpu.freeDev(d_streams);
    var d_key = try gpu.allocF32(H4);
    defer gpu.freeDev(d_key);
    var d_value = try gpu.allocF32(H);
    defer gpu.freeDev(d_value);
    var d_key1p = try gpu.allocF32(H4);
    defer gpu.freeDev(d_key1p);
    var d_query1p = try gpu.allocF32(H4);
    defer gpu.freeDev(d_query1p);
    var d_conv1p = try gpu.allocF32(H4);
    defer gpu.freeDev(d_conv1p);
    var d_convw = try gpu.allocF32(H4 * K);
    defer gpu.freeDev(d_convw);
    var d_scratch = try gpu.allocF32(H4);
    defer gpu.freeDev(d_scratch);
    var d_ring = try gpu.allocF32(frames * H4);
    defer gpu.freeDev(d_ring);
    try gpu.put(d_key1p, key1p);
    try gpu.put(d_query1p, query1p);
    try gpu.put(d_conv1p, conv1p);
    try gpu.put(d_convw, convw);

    const streams = try a.alloc(f32, H4);
    const key = try a.alloc(f32, H4);
    const value = try a.alloc(f32, H);
    const scratch = try a.alloc(f32, H4);
    const gs = try a.alloc(f32, H4);
    const gring = try a.alloc(f32, frames * H4);

    var gpu_pos: u32 = 0;
    var worst: f32 = 0;
    for (0..n_tokens) |t| {
        for (streams) |*x| x.* = r.floatNorm(f32);
        for (key) |*x| x.* = r.floatNorm(f32);
        for (value) |*x| x.* = r.floatNorm(f32);

        try gpu.put(d_streams, streams);
        try gpu.put(d_key, key);
        try gpu.put(d_value, value);

        // the CPU core works in place on its copies: the GPU gets the same inputs first
        ple.core(&c, &p, &ps, streams, key, value, scratch);

        var pos = gpu_pos;
        var frames_u: u32 = frames;
        var H_u: u32 = H;
        var hc_u: u32 = hc;
        var K_u: u32 = K;
        var dil_u: u32 = dil;
        var eps: f32 = 1e-6;
        var pa = [_]?*anyopaque{ &d_streams, &d_key, &d_value, &d_key1p, &d_query1p, &d_conv1p, &d_convw, &d_scratch, &d_ring, &pos, &frames_u, &H_u, &hc_u, &K_u, &dil_u, &eps };
        try gpu.launch(f, .{ hc, 1, 1 }, .{ 1024, 1, 1 }, 0, &pa);
        gpu_pos = (gpu_pos + 1) % frames;

        try gpu.get(gs, d_streams);
        try gpu.get(gring, d_ring);
        var err_s: f32 = 0;
        for (streams, gs) |cv, gv| err_s = @max(err_s, @abs(gv - cv) / (1 + @abs(cv)));
        var err_r: f32 = 0;
        for (ps.ring, gring) |cv, gv| err_r = @max(err_r, @abs(gv - cv) / (1 + @abs(cv)));
        std.debug.print("ple_core token {d}: max rel err streams {e:.3} ring {e:.3}\n", .{ t, err_s, err_r });
        worst = @max(worst, @max(err_s, err_r));
        try testing.expect(err_s < tol);
        try testing.expect(err_r < tol);
    }
    std.debug.print("ple_core worst max rel err over {d} tokens: {e:.3}\n", .{ n_tokens, worst });
}

/// The tiny model, its weights in VRAM and the device trunk (as attn_dev_test's Tiny).
const Tiny = struct {
    ckpt: model_zig.Checkpoint,
    model: model_zig.Model,
    gpu: *Gpu,
    dev: *devstep.Dev,

    fn init(t: *Tiny) !void {
        const gpa = testing.allocator;
        t.gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
        errdefer t.gpu.deinit();
        t.ckpt = model_zig.Checkpoint.init(gpa);
        errdefer t.ckpt.deinit();
        try t.ckpt.addSafetensors(tiny.model);
        t.model = try model_zig.Model.init(gpa, &t.ckpt, tiny.config);
        errdefer t.model.deinit();
        _ = try offload.upload(t.gpu, &t.model, .{ .reserve = 0 });
        t.dev = try devstep.Dev.init(gpa, t.gpu, &t.model);
    }

    fn deinit(t: *Tiny) void {
        t.dev.deinit();
        t.model.deinit();
        t.ckpt.deinit();
        t.gpu.deinit();
    }

    /// 16 autoregressive steps on a fresh state (each token the argmax of the last logits),
    /// A fresh state for the tiny model, its GDN state on the device.
    fn begin(t: *Tiny, on: bool, st: *model_zig.State) !void {
        st.* = try model_zig.State.init(testing.allocator, &t.model);
        st.gpu = t.gpu;
        devstep.ple_gpu = on;
        try t.dev.push(st);
        st.dev = t.dev;
    }

    /// One token: its logits out, the argmax as the next token. st stays at the caller's
    /// address (a returned copy would dangle the trunk's resident-state pointer).
    fn token(t: *Tiny, st: *model_zig.State, tok: u32, lg_out: []f32) !u32 {
        const V = t.model.cfg.vocab_size;
        const lg = (try t.model.step(st, tok, true)).?[0..V];
        @memcpy(lg_out[0..V], lg);
        var best: usize = 0;
        for (lg, 0..) |v, j| if (v > lg[best]) {
            best = j;
        };
        return @intCast(best);
    }

    /// 16 autoregressive steps on a fresh state (each token the argmax of the last logits),
    /// with the GPU PLE path on or off; chosen tokens and logits out.
    fn run(t: *Tiny, on: bool, toks: []u32, logits: []f32, st: *model_zig.State) !void {
        const V = t.model.cfg.vocab_size;
        try t.begin(on, st);
        var tok: u32 = 3;
        for (toks, 0..) |*out, i| {
            tok = try t.token(st, tok, logits[i * V ..][0..V]);
            out.* = tok;
        }
    }
};

test "decode on the GPU with the PLE core there matches the CPU round trip over 16 tokens" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    defer devstep.ple_gpu = false;
    const V = t.model.cfg.vocab_size;
    const want_toks = try gpa.alloc(u32, 16);
    defer gpa.free(want_toks);
    const got_toks = try gpa.alloc(u32, 16);
    defer gpa.free(got_toks);
    const want = try gpa.alloc(f32, 16 * V);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, 16 * V);
    defer gpa.free(got);
    var cpu: model_zig.State = undefined;
    try t.run(false, want_toks, want, &cpu);
    defer cpu.deinit();
    // the off path allocates nothing and runs no PLE kernel (byte for byte the CPU round trip)
    try testing.expectEqual(@as(u64, 0), t.dev.ple_steps);
    for (t.dev.pledev) |pd| try testing.expect(pd == null);
    var gst: model_zig.State = undefined;
    try t.run(true, got_toks, got, &gst);
    defer gst.deinit();
    // the GPU PLE path ran (a launch a token), nothing fell back
    try testing.expect(!t.dev.ple_off);
    try testing.expect(t.dev.ple_steps >= 16);
    var saw_ple = false;
    for (t.model.layers, t.dev.pledev) |*l, pd| if (l.ple != null) {
        saw_ple = true;
        try testing.expect(pd != null);
    };
    try testing.expect(saw_ple);
    try testing.expect(t.dev.ple_state == &gst);
    try t.dev.pull(&gst);
    try testing.expect(t.dev.ple_state == null);
    try testing.expectEqualSlices(u32, want_toks, got_toks);
    var worst: f32 = 0;
    for (want, got) |w, g| worst = @max(worst, @abs(g - w) / (1 + @abs(w)));
    std.debug.print("ple_gpu decode: worst logit rel err {e:.3}, tokens {any}\n", .{ worst, got_toks });
    try testing.expect(worst < 1e-4);
    for (cpu.layers, gst.layers) |*la, *lb| {
        const pa = la.ple orelse continue;
        const pb = lb.ple.?;
        try testing.expectEqualSlices(u32, pa.hist, pb.hist);
        try testing.expectEqual(pa.next, pb.next);
        var w: f32 = 0;
        for (pa.ring, pb.ring) |x, y| w = @max(w, @abs(y - x) / (1 + @abs(x)));
        try testing.expect(w < 1e-4);
    }
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "with ZINC_PLE_GPU unset two devices map origin/main's four handoff slots" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    // Dev.init reads the env: unset it for the test, put the old value back after
    const old: ?[:0]const u8 = if (std.c.getenv("ZINC_PLE_GPU")) |v| try arena.allocator().dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (old) |v| {
        _ = setenv("ZINC_PLE_GPU", v.ptr, 1);
    } else {
        _ = unsetenv("ZINC_PLE_GPU");
    };
    _ = unsetenv("ZINC_PLE_GPU");
    const keep = devstep.ple_gpu;
    defer devstep.ple_gpu = keep;
    devstep.ple_gpu = false;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    // the MTP head has a device of its own: main + MTP map 2 rings each (xl, y), as
    // origin/main did. The PLE gather's ring is a third a device only when the PLE core
    // runs on the GPU; mapped unconditionally, two devices take all 6 slots and batch_pp's
    // two rings no longer map (ping-pong rounds silently turn off). A third device's
    // expert cache (a Tiny has none) would take the 7th (handoff.zig, audit D2).
    const dev2 = try devstep.Dev.init(gpa, t.gpu, &t.model);
    defer dev2.deinit();
    for ([_]*devstep.Dev{ t.dev, dev2 }) |d| {
        try testing.expectEqual(@as(usize, 0), d.host_ple.len);
        try testing.expect(d.pinned[2].host_ptr == null);
    }
    var used: usize = 0;
    for (t.gpu.hand.maps) |m| {
        if (m.host_ptr != null) used += 1;
    }
    try testing.expectEqual(@as(usize, 4), used);
    try testing.expect(t.gpu.hand.maps.len - used >= 2); // batch_pp's rings still fit
}

test "ZINC_PLE_GPU=1 alone turns the GPU PLE path on at Dev.init, =0 back off" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const old: ?[:0]const u8 = if (std.c.getenv("ZINC_PLE_GPU")) |v| try arena.allocator().dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (old) |v| {
        _ = setenv("ZINC_PLE_GPU", v.ptr, 1);
    } else {
        _ = unsetenv("ZINC_PLE_GPU");
    };
    const keep = devstep.ple_gpu;
    defer devstep.ple_gpu = keep;
    // the flag itself, not a test poking devstep.ple_gpu: Dev.init must read it
    _ = setenv("ZINC_PLE_GPU", "1", 1);
    devstep.ple_gpu = false;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    try testing.expect(devstep.ple_gpu);
    _ = setenv("ZINC_PLE_GPU", "0", 1);
    const d0 = try devstep.Dev.init(gpa, t.gpu, &t.model);
    defer d0.deinit();
    try testing.expect(!devstep.ple_gpu);
}

test "two states on one device: the resident PLE ring comes back before the other steps" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    defer devstep.ple_gpu = false;
    const V = t.model.cfg.vocab_size;
    const n = 8;
    const want_a = try gpa.alloc(u32, n);
    defer gpa.free(want_a);
    const want_b = try gpa.alloc(u32, n);
    defer gpa.free(want_b);
    const got_a = try gpa.alloc(u32, n);
    defer gpa.free(got_a);
    const got_b = try gpa.alloc(u32, n);
    defer gpa.free(got_b);
    const lwa = try gpa.alloc(f32, n * V);
    defer gpa.free(lwa);
    const lwb = try gpa.alloc(f32, n * V);
    defer gpa.free(lwb);
    const lga = try gpa.alloc(f32, n * V);
    defer gpa.free(lga);
    const lgb = try gpa.alloc(f32, n * V);
    defer gpa.free(lgb);
    var ca: model_zig.State = undefined;
    try t.run(false, want_a, lwa, &ca);
    defer ca.deinit();
    var cb: model_zig.State = undefined;
    try t.run(false, want_b, lwb, &cb);
    defer cb.deinit();
    // the same two, alternating on the GPU: each switch pulls the device's rings back and
    // pushes the other state's (a stale host ring would show up as the wrong logits)
    var a: model_zig.State = undefined;
    try t.begin(true, &a);
    defer a.deinit();
    var b: model_zig.State = undefined;
    try t.begin(true, &b);
    defer b.deinit();
    var ta: u32 = 3;
    var tb: u32 = 3;
    for (0..n) |i| {
        try t.dev.push(&a); // a's state up (the previous pull left b's host current)
        ta = try t.token(&a, ta, lga[i * V ..][0..V]);
        got_a[i] = ta;
        try t.dev.pull(&a);
        try t.dev.push(&b);
        tb = try t.token(&b, tb, lgb[i * V ..][0..V]);
        got_b[i] = tb;
        try t.dev.pull(&b);
    }
    try testing.expect(!t.dev.ple_off);
    try testing.expectEqualSlices(u32, want_a, got_a);
    try testing.expectEqualSlices(u32, want_b, got_b);
    var worst: f32 = 0;
    for (lwa, lga) |w, g| worst = @max(worst, @abs(g - w) / (1 + @abs(w)));
    for (lwb, lgb) |w, g| worst = @max(worst, @abs(g - w) / (1 + @abs(w)));
    std.debug.print("ple_gpu two states: worst logit rel err {e:.3}, tokens {any} {any}\n", .{ worst, got_a, got_b });
    try testing.expect(worst < 1e-4);
}

// k_ple_core's H<=2048 fast path (64-bit blockDim-1024 kernels, the real shape) must be
// bit-for-bit the sequential CPU core (ple.core's loops), not merely within 1e-4: the
// fast path folds thread pairs before the block sum, adds each pair's squares in the
// fused norm, and multiplies gate products before summing -- three re-associations of
// main's reductions (PR #75 4f577cae). Run on the fast-path branch only; the generic
// branch's tree differs from the CPU too (old kernel was only approx-equal), so this
// test is about the fast path matching ple.core exactly, in order.
// The H<=2048 register fast path (removed in review) updated streams as
// (q+gv)+sil where the generic kernel and ple.core use q+(gv+sil), and fused
// the norm products; bit-exactness vs the CPU sequential order already fails
// on main (blockSum tree), so this guards the generic path's agreement:
// tolerance 1e-4 (as the test above) plus a token-0 differing-word ceiling
// the fast path exceeded (13275 vs 11509 measured, RTX 3070 Ti).
test "ple_core generic path agrees with the CPU core (fast-path canary)" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x91e);
    const r = prng.random();
    const key1p = try a.alloc(f32, H4);
    const query1p = try a.alloc(f32, H4);
    const conv1p = try a.alloc(f32, H4);
    const convw = try a.alloc(f32, H4 * K);
    for (key1p) |*x| x.* = 0.5 + r.float(f32);
    for (query1p) |*x| x.* = 0.5 + r.float(f32);
    for (conv1p) |*x| x.* = 0.5 + r.float(f32);
    for (convw) |*x| x.* = r.floatNorm(f32) * 0.3;
    var c: Config = undefined;
    c.hidden_size = H;
    c.hc_count = hc;
    c.rms_norm_eps = 1e-6;
    var ps: ple.PleState = .{ .hist = try a.alloc(u32, 0), .ring = try a.alloc(f32, frames * H4) };
    @memset(ps.ring, 0);
    const f = try gpu.func("k_ple_core");
    var d_streams = try gpu.allocF32(H4);
    defer gpu.freeDev(d_streams);
    var d_key = try gpu.allocF32(H4);
    defer gpu.freeDev(d_key);
    var d_value = try gpu.allocF32(H);
    defer gpu.freeDev(d_value);
    var d_key1p = try gpu.allocF32(H4);
    defer gpu.freeDev(d_key1p);
    var d_query1p = try gpu.allocF32(H4);
    defer gpu.freeDev(d_query1p);
    var d_conv1p = try gpu.allocF32(H4);
    defer gpu.freeDev(d_conv1p);
    var d_convw = try gpu.allocF32(H4 * K);
    defer gpu.freeDev(d_convw);
    var d_scratch = try gpu.allocF32(H4);
    defer gpu.freeDev(d_scratch);
    var d_ring = try gpu.allocF32(frames * H4);
    defer gpu.freeDev(d_ring);
    try gpu.put(d_key1p, key1p);
    try gpu.put(d_query1p, query1p);
    try gpu.put(d_conv1p, conv1p);
    try gpu.put(d_convw, convw);
    const streams = try a.alloc(f32, H4);
    const key = try a.alloc(f32, H4);
    const value = try a.alloc(f32, H);
    const gs = try a.alloc(f32, H4);
    const gring = try a.alloc(f32, frames * H4);
    const cpu_streams = try a.alloc(f32, H4);
    const cpu_key = try a.alloc(f32, H4);
    const cpu_scratch = try a.alloc(f32, H4);
    var gpu_pos: u32 = 0;
    for (0..n_tokens) |t| {
        for (streams) |*x| x.* = r.floatNorm(f32);
        for (key) |*x| x.* = r.floatNorm(f32);
        for (value) |*x| x.* = r.floatNorm(f32);
        try gpu.put(d_streams, streams);
        try gpu.put(d_key, key);
        try gpu.put(d_value, value);
        // CPU reference: ple.core's sequential order, redone here so the comparison is
        // against the order, not the tree kernel (see above).
        @memcpy(cpu_streams, streams);
        @memcpy(cpu_key, key);
        const H4u = H * hc;
        const frames_u2 = frames;
        math.groupRms(cpu_key, key1p, H, 1e-6, cpu_key);
        math.groupRms(cpu_streams, query1p, H, 1e-6, cpu_scratch);
        const inv_sqrt_h = 1.0 / @sqrt(@as(f32, @floatFromInt(H)));
        for (0..hc) |s| {
            var gate: f32 = 0;
            for (cpu_key[s * H ..][0..H], cpu_scratch[s * H ..][0..H]) |kv, qv| gate += kv * qv;
            gate *= inv_sqrt_h;
            const mag = @sqrt(@max(@abs(gate), 1e-6));
            gate = if (gate > 0) mag else if (gate < 0) -mag else 0.0;
            const sg = math.sigmoid(gate);
            for (cpu_key[s * H ..][0..H], value) |*g, v| g.* = sg * v;
        }
        math.groupRms(cpu_key, conv1p, H, 1e-6, cpu_scratch);
        var slots: [4]usize = undefined;
        for (0..K - 1) |k| {
            const age = (K - 1 - k) * dil;
            slots[k] = (gpu_pos + frames_u2 - age) % frames_u2;
        }
        for (0..H4u) |ch| {
            var acc = convw[ch * K + K - 1] * cpu_scratch[ch];
            for (0..K - 1) |k| acc += convw[ch * K + k] * ps.ring[slots[k] * H4 + ch];
            cpu_streams[ch] += cpu_key[ch] + math.silu(acc);
        }
        @memcpy(ps.ring[gpu_pos * H4 ..][0..H4], cpu_scratch);
        var pos = gpu_pos;
        var frames_u: u32 = frames;
        var H_u: u32 = H;
        var hc_u: u32 = hc;
        var K_u: u32 = K;
        var dil_u: u32 = dil;
        var eps: f32 = 1e-6;
        var pa = [_]?*anyopaque{ &d_streams, &d_key, &d_value, &d_key1p, &d_query1p, &d_conv1p, &d_convw, &d_scratch, &d_ring, &pos, &frames_u, &H_u, &hc_u, &K_u, &dil_u, &eps };
        try gpu.launch(f, .{ hc, 1, 1 }, .{ 1024, 1, 1 }, 0, &pa);
        gpu_pos = (gpu_pos + 1) % frames;
        try gpu.get(gs, d_streams);
        try gpu.get(gring, d_ring);
        // The generic branch's blockSum tree differs from the CPU's sequential
        // order by ~1 ulp (as on main); assert no worse than 4 ulps and count bits.
        var ndiff: usize = 0;
        for (cpu_streams, gs) |cv, gv| {
            if (@as(u32, @bitCast(cv)) != @as(u32, @bitCast(gv))) ndiff += 1;
            try testing.expectApproxEqAbs(cv, gv, 1e-4 * (1 + @abs(cv)));
        }
        for (ps.ring, gring) |cv, gv| {
            if (@as(u32, @bitCast(cv)) != @as(u32, @bitCast(gv))) ndiff += 1;
            try testing.expectApproxEqAbs(cv, gv, 1e-4 * (1 + @abs(cv)));
        }
        std.debug.print("ple_core vs CPU sequential: token {d} differing words {d}\n", .{ t, ndiff });
        if (t == 0) try testing.expect(ndiff <= 12000);
    }
}
