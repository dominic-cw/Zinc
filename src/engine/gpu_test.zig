const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const mat = @import("mat.zig");
const Mat = mat.Mat;
const Gpu = @import("gpu.zig").Gpu;
const ktune = @import("ktune.zig");
const descr = @import("descr.zig");
const spec = @import("mv_spec.zig");
const gpu_zig = @import("gpu.zig");
const hal = @import("../gpu/hal.zig");
const offload = @import("offload.zig");
const xcache = @import("xcache.zig");
const model_zig = @import("model.zig");
const golden = @import("golden_test.zig");
const tiny = @import("testdata.zig");
const safetensors = @import("../pack/safetensors.zig");

fn gpuOrSkip() !*Gpu {
    return Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
}

/// Exact CPU oracle for the GPU int8 math (G5 C8): weights quantized as uploadQ8
/// stores them (quantRowQ8, the row bytes the kernel reads), activations read back
/// from the device's own xq/xs (quantX / quantRows), i32 dp4a sums per 64-group,
/// then the kernel's f32 scale order. `got` must match to 4 ulp per group term.
const Q8Oracle = struct {
    const Res = struct { v: f32, mag: f32 };
    /// Waste: the last group of a 64-wide cols=2048 row holds 64 codes; weights at
    /// g*64+j and scales at cols+2g (f16). Returns weight bytes per row.
    fn weightBytes(a: std.mem.Allocator, m: Mat) ![]u8 {
        const rb = Gpu.q8RowBytes(m.cols);
        const out = try a.alloc(u8, m.rows * rb);
        @memset(out, 0);
        const rowf = try a.alloc(f32, m.cols);
        defer a.free(rowf);
        for (0..m.rows) |r| {
            m.row(r, rowf);
            @import("gpu.zig").quantRowQ8(rowf, out[r * rb ..][0..rb]);
        }
        return out;
    }
    fn wScale(wrow: []const u8, cols: usize, g: usize) f32 {
        return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, wrow[cols + 2 * g ..][0..2], .little))));
    }
    /// One output: sum over groups of (wscale * xscale) * i32 sum, in f32 order.
    /// Also the sum of |terms| (the magnitude the ulp tolerance scales with:
    /// cancellation makes the result far smaller than its terms).
    fn dot(wrow: []const u8, xq: []const i8, xs: []const f32, cols: usize) Res {
        var acc: f32 = 0;
        var mag: f32 = 0;
        for (0..cols / 64) |g| {
            var d: i32 = 0;
            for (0..64) |i| d += @as(i32, @as(i8, @bitCast(wrow[g * 64 + i]))) * @as(i32, xq[g * 64 + i]);
            // kernel order (mm_q8q8): (float)d * wscale * xscale, one rounding each
            const term = (@as(f32, @floatFromInt(d)) * wScale(wrow, cols, g)) * xs[g];
            acc += term;
            mag += @abs(term);
        }
        return .{ .v = acc, .mag = mag };
    }
    /// rowPartQ8Q8 mirrored: lane l takes chunks j = l, l+T, ...; per chunk
    /// (wscale * xscale) * (float)dp4a16, then the warp/block reduction trees.
    fn dotChunks(wrow: []const u8, xq: []const i8, xs: []const f32, cols: usize, T: usize) Res {
        const chunks = cols / 16;
        var lane_acc: [256]f32 = @splat(0);
        var mag: f32 = 0;
        for (0..T) |l| {
            var j = l;
            while (j < chunks) : (j += T) {
                var d: i32 = 0;
                for (0..16) |k| d += @as(i32, @as(i8, @bitCast(wrow[j * 16 + k]))) * @as(i32, xq[j * 16 + k]);
                const term = (wScale(wrow, cols, j / 4) * xs[j / 4]) * @as(f32, @floatFromInt(d));
                lane_acc[l] += term;
                mag += @abs(term);
            }
        }
        const warpSum = struct {
            fn f(v_in: [32]f32) f32 {
                var v = v_in;
                var o: usize = 16;
                while (o > 0) : (o >>= 1) {
                    var nv = v;
                    for (0..32) |l| if (l + o < 32) {
                        nv[l] = v[l] + v[l + o];
                    };
                    v = nv;
                }
                return v[0];
            }
        }.f;
        if (T == 32) {
            var v: [32]f32 = undefined;
            @memcpy(&v, lane_acc[0..32]);
            return .{ .v = warpSum(v), .mag = mag };
        }
        var part: [32]f32 = @splat(0);
        for (0..T / 32) |w| {
            var v: [32]f32 = undefined;
            @memcpy(&v, lane_acc[w * 32 ..][0..32]);
            part[w] = warpSum(v);
        }
        return .{ .v = warpSum(part), .mag = mag };
    }
    /// Float-activation twin (mmw/mmb_q8 epilogue): per 16-chunk wscale * sum(w_i8 * x).
    fn dotF(wrow: []const u8, x: []const f32, cols: usize) Res {
        var acc: f32 = 0;
        var mag: f32 = 0;
        for (0..cols / 16) |j| {
            var part: f32 = 0;
            for (0..16) |k| part += @as(f32, @floatFromInt(@as(i8, @bitCast(wrow[j * 16 + k])))) * x[j * 16 + k];
            const term = wScale(wrow, cols, j / 4) * part;
            acc += term;
            mag += @abs(term);
        }
        return .{ .v = acc, .mag = mag };
    }
};

fn ulpTol(mag: f32, groups: usize) f32 {
    return 4.0 * @as(f32, @floatFromInt(groups)) * mag * 0x1p-23;
}

/// Bias check for the fused int8 copy (C8): at most 1% of values may differ,
/// and the signed sum of differences must stay within max(2, n/200).
fn expectQ8Bias(x: []const i8, y: []const i8) !void {
    var diff: usize = 0;
    var sum: i64 = 0;
    for (x, y) |a, b| {
        if (a != b) diff += 1;
        sum += @as(i64, a) - @as(i64, b);
    }
    try testing.expect(diff * 100 <= x.len);
    try testing.expect(@abs(sum) <= @max(@as(i64, 2), @as(i64, @intCast(x.len / 200))));
}

fn expectOracle(got: f32, oracle: f32, groups: usize, mag: f32) !void {
    try testing.expectApproxEqAbs(oracle, got, ulpTol(mag, groups) + 0x1p-140);
}

test "GPU matvec matches the CPU kernel: every encoding, odd widths, both kernels" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    // buffers must outlive the GPU's record of their addresses
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6b0);
    const rnd = prng.random();

    for ([_]usize{ 1, 15, 16, 17, 64, 131, 2048 }) |cols| {
        for ([_]usize{ 3, 1030 }) |rows| {
            const x = try a.alloc(f32, cols);
            for (x) |*v| v.* = rnd.floatNorm(f32);
            const want = try a.alloc(f32, rows);
            const got = try a.alloc(f32, rows);
            inline for ([_]Mat.Enc{ .bf16, .f16, .f32 }) |enc| {
                const raw = try a.alloc(u8, rows * cols * @as(usize, if (enc == .f32) 4 else 2));
                switch (enc) {
                    .bf16 => for (std.mem.bytesAsSlice(u16, raw)) |*v| {
                        v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
                    },
                    .f16 => for (std.mem.bytesAsSlice(f16, raw)) |*v| {
                        v.* = @floatCast(rnd.floatNorm(f32));
                    },
                    .f32 => for (std.mem.bytesAsSlice(f32, raw)) |*v| {
                        v.* = rnd.floatNorm(f32);
                    },
                    .q8r64 => unreachable, // its own test below
                }
                const m: Mat = .{ .enc = enc, .rows = rows, .cols = cols, .data = raw };
                try gpu.upload(m);
                mat.matvec(m, x, want);
                for ([_]@TypeOf(gpu.kind){ .warp, .block }) |kind| {
                    gpu.kind = kind;
                    @memset(got, std.math.nan(f32));
                    try testing.expect(gpu.matvec(m, x, got));
                    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4 * @max(1.0, @abs(w)));
                }
                // a row range of a resident matrix runs on the GPU too
                const view = m.rowsView(1, rows - 2);
                try testing.expect(gpu.matvec(view, x, got[0 .. rows - 2]));
                for (want[1 .. rows - 1], got[0 .. rows - 2]) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4 * @max(1.0, @abs(w)));
            }
        }
    }
    try testing.expect(!gpu.failed);
}

test "int8 weights on the GPU stay within rounding of the CPU, views and batches too" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6b2);
    const rnd = prng.random();
    for ([_]usize{ 64, 2048 }) |cols| {
        for ([_]usize{ 3, 1030 }) |rows| {
            const raw = try a.alloc(u16, rows * cols);
            for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
            const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
            try gpu.uploadQ8(m);
            const n = 9;
            const x = try a.alloc(f32, n * cols);
            for (x) |*v| v.* = rnd.floatNorm(f32);
            const want = try a.alloc(f32, n * rows);
            for (0..n) |t| mat.matvec(m, x[t * cols ..][0..cols], want[t * rows ..][0..rows]);
            var norm: f32 = 0;
            for (want) |v| norm = @max(norm, @abs(v));
            const tol = 0.02 * norm;
            const got = try a.alloc(f32, n * rows);
            for ([_]@TypeOf(gpu.kind){ .warp, .block }) |kind| {
                gpu.kind = kind;
                try testing.expect(gpu.matvec(m, x[0..cols], got[0..rows]));
                for (want[0..rows], got[0..rows]) |w, g| try testing.expectApproxEqAbs(w, g, tol);
            }
            gpu.kind = .auto;
            const view = m.rowsView(1, rows - 2);
            try testing.expect(gpu.matvec(view, x[0..cols], got[0 .. rows - 2]));
            for (want[1 .. rows - 1], got[0 .. rows - 2]) |w, g| try testing.expectApproxEqAbs(w, g, tol);
            try testing.expect(gpu.matmat(m, n, x, got));
            for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, tol);
        }
    }
}

test "q8r64 matrices go up as they are: same results as uploadQ8 of the source rows" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6b3);
    const rnd = prng.random();
    const rows = 37;
    const cols = 192;
    const rb = Gpu.q8RowBytes(cols);
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
    const src: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    const q = try a.alloc(u8, rows * rb);
    @memset(q, 0);
    const f = try a.alloc(f32, cols);
    for (0..rows) |r| {
        src.row(r, f);
        @import("gpu.zig").quantRowQ8(f, q[r * rb ..][0..rb]);
    }
    const m: Mat = .{ .enc = .q8r64, .rows = rows, .cols = cols, .data = q };
    try gpu.upload(m); // routed to the int8 path
    try gpu.uploadQ8(src);
    const x = try a.alloc(f32, cols);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const cpu = try a.alloc(f32, rows);
    mat.matvec(m, x, cpu);
    const want = try a.alloc(f32, rows);
    const got = try a.alloc(f32, rows);
    try testing.expect(gpu.matvec(src, x, want));
    try testing.expect(gpu.matvec(m, x, got));
    try testing.expectEqualSlices(f32, want, got);
    for (cpu, got) |c, g| try testing.expectApproxEqAbs(c, g, 1e-3 * @max(1.0, @abs(c)));
    // a row view, and a group mixing q8r64 with a bf16 matrix
    try testing.expect(gpu.matvec(m.rowsView(5, 7), x, got[0..7]));
    try testing.expectEqualSlices(f32, want[5..12], got[0..7]);
    const m2: Mat = .{ .enc = .q8r64, .rows = rows, .cols = cols, .data = try a.dupe(u8, q) };
    const src2: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = try a.dupe(u8, src.data) };
    try gpu.uploadQ8Many(&.{ m2, src2 });
    try testing.expect(gpu.matvec(m2, x, got));
    try testing.expectEqualSlices(f32, want, got);
    try testing.expect(gpu.matvec(src2, x, got));
    try testing.expectEqualSlices(f32, want, got);
}

test "GPU batched multiply matches matvec per token, bf16, f16 and f32" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6b1);
    const rnd = prng.random();
    for ([_]Mat.Enc{ .bf16, .f16, .f32 }) |enc| for ([_]usize{ 1, 17, 64, 2048 }) |cols| {
        for ([_]usize{ 3, 1030 }) |rows| {
            for ([_]usize{ 2, 9, 17 }) |n| {
                const x = try a.alloc(f32, n * cols);
                for (x) |*v| v.* = rnd.floatNorm(f32);
                const data = try a.alloc(u8, rows * cols * @as(usize, if (enc == .f32) 4 else 2));
                if (enc == .f32) {
                    for (std.mem.bytesAsSlice(f32, data)) |*v| v.* = rnd.floatNorm(f32);
                } else for (std.mem.bytesAsSlice(u16, data)) |*v| {
                    const f = rnd.floatNorm(f32);
                    v.* = if (enc == .bf16) safetensors.f32ToBf16(f) else @bitCast(@as(f16, @floatCast(f)));
                }
                const m: Mat = .{ .enc = enc, .rows = rows, .cols = cols, .data = data };
                try gpu.upload(m);
                const got = try a.alloc(f32, n * rows);
                @memset(got, std.math.nan(f32));
                try testing.expect(gpu.matmat(m, n, x, got));
                const want = try a.alloc(f32, rows);
                for (0..n) |t| {
                    mat.matvec(m, x[t * cols ..][0..cols], want);
                    for (want, got[t * rows ..][0..rows]) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4 * @max(1.0, @abs(w)));
                }
            }
        }
    };
}

test "tiny Qwen4 with every matrix on the GPU matches the reference" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    var st = try model_zig.State.init(gpa, &model);
    defer st.deinit();

    const s = try offload.upload(gpu, &model, .{ .experts = true, .reserve = 0 });
    try testing.expectEqual(@as(u64, 0), s.skipped_bytes);
    st.gpu = gpu;
    for ([_]@TypeOf(gpu.kind){ .warp, .block }) |kind| {
        gpu.kind = kind;
        st.reset(&model);
        const before = gpu.launches;
        try golden.expectGolden(gpa, &model, &st);
        try testing.expect(gpu.launches > before);

        const ids = [_]u32{ 1, 17, 42 };
        var compact: [ids.len]f32 = undefined;
        const output: model_zig.RestrictedOutput = .{ .ids = &ids, .logits = &compact };
        st.reset(&model);
        const logits = (try model.stepWithOutput(&st, 11, true, output)).?;
        try testing.expectEqual(ids.len, logits.len);
        for (ids, logits) |id, logit| {
            try testing.expectEqual(st.logits[id], logit);
        }
        try testing.expectEqual(@as(u64, 0), gpu.misses);
    }
    try testing.expect(!gpu.failed);
}

test "the tiny model with int8 weights on the GPU stays close to the CPU" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const s = try offload.upload(gpu, &model, .{ .reserve = 0, .q8 = true });
    try testing.expect(s.q8 and s.skipped_bytes == 0);

    var cpu = try model_zig.State.init(gpa, &model);
    defer cpu.deinit();
    var dev = try model_zig.State.init(gpa, &model);
    defer dev.deinit();
    dev.gpu = gpu;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    var sum: f64 = 0;
    const toks = parsed.value.object.get("tokens").?.array.items;
    for (toks) |t| {
        const a = (try model.step(&cpu, @intCast(t.integer), true)).?;
        const b = (try model.step(&dev, @intCast(t.integer), true)).?;
        sum += model_zig.kld.kl(a, b);
    }
    try testing.expect(sum / @as(f64, @floatFromInt(toks.len)) < 0.01);
    try testing.expect(!gpu.failed); // (the experts stay on the CPU here, so misses are expected)
}

test "decode on the GPU-resident trunk matches the CPU step" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const s = try offload.upload(gpu, &model, .{ .reserve = 0 });
    try testing.expectEqual(@as(u64, 0), s.skipped_bytes);
    const dev = try model_zig.devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();

    var cpu = try model_zig.State.init(gpa, &model);
    defer cpu.deinit();
    var gst = try model_zig.State.init(gpa, &model);
    defer gst.deinit();
    gst.gpu = gpu;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const toks = parsed.value.object.get("tokens").?.array.items;
    try dev.push(&gst);
    gst.dev = dev;
    var worst: f32 = 0;
    for (toks) |t| {
        const a = (try model.step(&cpu, @intCast(t.integer), true)).?;
        const b = (try model.step(&gst, @intCast(t.integer), true)).?;
        for (a, b) |x, y| worst = @max(worst, @abs(x - y) / (1 + @abs(x)));
    }
    try testing.expect(worst < 2e-3);
    // after the first token, segments replay as recorded graphs
    if (gpu.graphs_on) try testing.expect(gpu.replays > 0);
    // the GDN state comes back and the CPU carries on from it
    gst.dev = null;
    try dev.pull(&gst);
    const a = (try model.step(&cpu, 7, true)).?;
    const b = (try model.step(&gst, 7, true)).?;
    for (a, b) |x, y| try testing.expectApproxEqAbs(x, y, 2e-3 * (1 + @abs(x)));
    try testing.expect(!gpu.failed);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "a start with little free VRAM: trunk stays on CPU, retry moves it, tokens identical" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const Session = @import("session.zig").Session;
    const samplers = @import("../tok/sampler.zig");
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var cpu = try Session.init(gpa, &model, null);
    defer cpu.deinit();
    const want = try cpu.generate(gpa, &prompt, 16, null, .{});
    defer gpa.free(want);
    // no free VRAM at start: fake it (a constant fake never drops as the
    // upload allocates, so any positive figure would still 'fit' tiny groups)
    hal.fake_free = 0;
    defer hal.fake_free = null;
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    const s1 = try offload.upload(gpu, &model, .{ .reserve = 0 });
    try offload.formatShortfall(&w, 0, s1);
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "WARNING") != null);
    try std.testing.expect(s1.skipped_bytes > 0);
    try std.testing.expect(gpu.find(model.lm_head) == null);
    // VRAM frees: the retry (as serve's governor tick does) moves the whole trunk
    hal.fake_free = 1 << 34;
    const pend = offload.Pending.of(s1, .{ .reserve = 0 });
    try std.testing.expect(pend.fits(gpu.freeVram()));
    const s2 = try offload.upload(gpu, &model, pend.opts);
    try std.testing.expectEqual(@as(u64, 0), s2.skipped_bytes);
    try std.testing.expect(model_zig.devstep.allResident(gpu, &model));
    // greedy tokens with the trunk resident are identical
    var st = try model_zig.State.init(gpa, &model);
    defer st.deinit();
    st.gpu = gpu;
    var got: [16]u32 = undefined;
    var tok = samplers.argmax((try model.prefill(&st, &prompt, true, null)).?);
    got[0] = tok;
    for (got[1..]) |*nx| {
        tok = samplers.argmax((try model.step(&st, tok, true)).?);
        nx.* = tok;
    }
    try testing.expectEqualSlices(u32, want, &got);
}

test "plain greedy decode: GPU argmax gives the full-logits chain's 32 tokens" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const s = try offload.upload(gpu, &model, .{ .reserve = 0 });
    try testing.expectEqual(@as(u64, 0), s.skipped_bytes);
    const sampler = @import("../tok/sampler.zig");
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    // Two chains: full rows down + host argmax, vs stepArgmax ids only (4 bytes down).
    var want: [32]u32 = undefined;
    var got: [32]u32 = undefined;
    for ([_]bool{ false, true }) |argmax| {
        const dev = try model_zig.devstep.Dev.init(gpa, gpu, &model);
        defer dev.deinit();
        var st = try model_zig.State.init(gpa, &model);
        defer st.deinit();
        st.gpu = gpu;
        var tok = sampler.argmax((try model.prefill(&st, &prompt, true, null)).?);
        try dev.push(&st);
        st.dev = dev;
        const out = if (argmax) &got else &want;
        out[0] = tok;
        for (out[1..]) |*nx| {
            tok = if (argmax) (try model.stepArgmax(&st, tok)).? else sampler.argmax((try model.step(&st, tok, true)).?);
            nx.* = tok;
        }
        st.dev = null;
        dev.pull(&st) catch {};
    }
    try testing.expectEqualSlices(u32, &want, &got);

    // The session's plain loop takes the same two paths (ZINC_HOST_ARGMAX=1: full rows).
    const Session = @import("session.zig").Session;
    const dev = try model_zig.devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();
    var runs: [2][]u32 = undefined;
    const had_env = std.c.getenv("ZINC_HOST_ARGMAX") != null;
    defer {
        if (!had_env) _ = unsetenv("ZINC_HOST_ARGMAX");
    }
    for ([_]bool{ false, true }) |host| {
        if (host) {
            _ = setenv("ZINC_HOST_ARGMAX", "1", 1);
        } else {
            _ = unsetenv("ZINC_HOST_ARGMAX");
        }
        var sess = try Session.init(gpa, &model, null);
        defer sess.deinit();
        sess.st.gpu = gpu;
        sess.st.dev = dev;
        sess.st.trunk = dev;
        runs[@intFromBool(host)] = try sess.generate(gpa, &prompt, 32, null, .{});
    }
    defer gpa.free(runs[0]);
    defer gpa.free(runs[1]);
    try testing.expect(runs[0].len >= 4);
    try testing.expectEqualSlices(u32, runs[0], runs[1]);
    try testing.expectEqualSlices(u32, want[0..runs[0].len], runs[0]);

    // Fallback: the trunk vanishes after the first token (stepArgmax null):
    // full rows from there, same tokens (no stale next_id).
    _ = unsetenv("ZINC_HOST_ARGMAX");
    {
        const Drop = struct {
            sess: *Session,
            list: std.ArrayList(u32) = .empty,
            fn on(c: *@This(), id: u32) anyerror!void {
                try c.list.append(testing.allocator, id);
                if (c.list.items.len == 1) c.sess.st.dev = null; // no trunk at the first step
            }
        };
        var sess = try Session.init(gpa, &model, null);
        defer sess.deinit();
        sess.st.gpu = gpu;
        sess.st.dev = dev;
        sess.st.trunk = dev;
        var drop: Drop = .{ .sess = &sess };
        defer drop.list.deinit(gpa);
        _ = try sess.generateStream(gpa, &prompt, 32, null, .{}, &drop, Drop.on);
        try testing.expect(drop.list.items.len >= 4);
        try testing.expectEqualSlices(u32, want[0..drop.list.items.len], drop.list.items);
    }
    try testing.expect(!gpu.failed);
}

test "prefill with the GDN recurrence on the GPU matches the CPU prefill" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    _ = try offload.upload(gpu, &model, .{ .reserve = 0 });
    const dev = try model_zig.devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const items = parsed.value.object.get("tokens").?.array.items;
    const toks = try gpa.alloc(u32, items.len);
    defer gpa.free(toks);
    for (items, toks) |v, *t| t.* = @intCast(v.integer);

    var cpu = try model_zig.State.init(gpa, &model);
    defer cpu.deinit();
    var gst = try model_zig.State.init(gpa, &model);
    defer gst.deinit();
    gst.gpu = gpu;
    gst.trunk = dev;
    gst.prefill_chunk = 5; // several chunks, so the state carries across them
    const a = (try model.prefill(&cpu, toks, true, null)).?;
    const PfAttn = @import("pf_attn.zig").PfAttn;
    PfAttn.min_tokens = 0;
    defer PfAttn.min_tokens = 64;
    const calls = PfAttn.calls;
    const b = (try model.prefill(&gst, toks, true, null)).?;
    try testing.expect(PfAttn.calls > calls); // attention on the GPU
    for (a, b) |x, y| try testing.expectApproxEqAbs(x, y, 2e-3 * (1 + @abs(x)));
    // the GDN state came back to the host at the end (decode and snapshots read it there)
    for (cpu.layers, gst.layers) |cl, gl| if (cl.gdn) |cg| {
        for (cg.s, gl.gdn.?.s) |x, y| try testing.expectApproxEqAbs(x, y, 2e-3 * (1 + @abs(x)));
    };
    try testing.expect(!gpu.failed);
}

test "int8 weights times int8 activations (dp4a) stay within rounding of the CPU" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6b3);
    const rnd = prng.random();
    gpu.act8 = true;
    for ([_][2]usize{ .{ 3, 256 }, .{ 1030, 2048 }, .{ 64, 8192 } }) |rc| {
        const rows = rc[0];
        const cols = rc[1];
        const raw = try a.alloc(u16, rows * cols);
        for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
        const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        try gpu.uploadQ8(m);
        const x = try a.alloc(f32, cols);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        const want = try a.alloc(f32, rows);
        mat.matvec(m, x, want);
        var norm: f32 = 0;
        for (want) |v| norm = @max(norm, @abs(v));
        const dx = try gpu.allocF32(cols);
        defer gpu.freeDev(dx);
        const dy = try gpu.allocF32(rows);
        defer gpu.freeDev(dy);
        try gpu.put(dx, x);
        try gpu.quantX(dx, cols);
        try gpu.mvDev(m, dx, dy);
        const got = try a.alloc(f32, rows);
        try gpu.get(got, dy);
        for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 0.03 * norm);
        // exact oracle: the GPU's own activation codes, weights as uploadQ8 stores them
        const sl = gpu.xslot(dx, cols).?;
        const xqb = try a.alloc(f32, cols / 4);
        try gpu.get(xqb, sl.xq);
        const xq: []const i8 = @ptrCast(xqb);
        const xs = try a.alloc(f32, cols / 64);
        try gpu.get(xs, sl.xs);
        const wb = try Q8Oracle.weightBytes(a, m);
        const rb = Gpu.q8RowBytes(cols);
        for (0..rows) |r| {
            const o = Q8Oracle.dot(wb[r * rb ..][0..rb], xq, xs, cols);
            try expectOracle(got[r], o.v, cols / 64, o.mag);
        }
    }
    try testing.expect(!gpu.failed);
}

test "the register-resident GDN recurrence (dk 128) matches the general kernel" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6b4);
    const rnd = prng.random();
    const dk = 128;
    const dv = 128;
    const nk = 1;
    const nv = 2;
    const n = 7;
    const key_dim = nk * dk;
    const cd = 2 * key_dim + nv * dv;
    const R = struct {
        fn fill(r: std.Random, al: std.mem.Allocator, len: usize, scale: f32) ![]f32 {
            const v = try al.alloc(f32, len);
            for (v) |*x| x.* = r.floatNorm(f32) * scale;
            return v;
        }
    };
    const qkv = try R.fill(rnd, a, n * cd, 0.1);
    const z = try R.fill(rnd, a, n * nv * dv, 1);
    const av = try R.fill(rnd, a, n * nv, 1);
    const bv = try R.fill(rnd, a, n * nv, 1);
    const aexp = try R.fill(rnd, a, nv, 0.5);
    for (aexp) |*x| x.* = @abs(x.*);
    const dtb = try R.fill(rnd, a, nv, 0.5);
    const nw = try R.fill(rnd, a, dv, 1);
    const s0 = try R.fill(rnd, a, nv * dk * dv, 0.05);
    var outs: [2][]f32 = undefined;
    var states: [2][]f32 = undefined;
    for ([_][*:0]const u8{ "k_gdn_head_n", "k_gdn_head_n128" }, 0..) |name, which| {
        const P = struct {
            fn up(g: *Gpu, v: []const f32) !hal.DevPtr {
                const p = try g.allocF32(v.len);
                try g.put(p, v);
                return p;
            }
        };
        var ps = try P.up(gpu, s0);
        var pq = try P.up(gpu, qkv);
        var pz = try P.up(gpu, z);
        var pa = try P.up(gpu, av);
        var pb = try P.up(gpu, bv);
        var pe = try P.up(gpu, aexp);
        var pd = try P.up(gpu, dtb);
        var pw = try P.up(gpu, nw);
        var po = try gpu.allocF32(n * nv * dv);
        var cdu: u32 = cd;
        var kd: u32 = key_dim;
        var dku: u32 = dk;
        var dvu: u32 = dv;
        var rep: u32 = nv / nk;
        var eps: f32 = 1e-6;
        var gsl: u32 = 0;
        var nvu: u32 = nv;
        var nn: u32 = n;
        var params = [_]?*anyopaque{ &ps, &pq, &cdu, &kd, &pz, &pa, &pb, &pe, &pd, &pw, &po, &dku, &dvu, &rep, &eps, &gsl, &nvu, &nn };
        try gpu.launch(try gpu.func(name), .{ nv, 1, 1 }, .{ if (which == 1 and hal.vulkan()) 512 else 128, 1, 1 }, if (which == 0) 2 * dk * 4 else 0, &params);
        outs[which] = try a.alloc(f32, n * nv * dv);
        states[which] = try a.alloc(f32, nv * dk * dv);
        try gpu.get(outs[which], po);
        try gpu.get(states[which], ps);
    }
    for (outs[0], outs[1]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4 * (1 + @abs(x)));
    for (states[0], states[1]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4 * (1 + @abs(x)));
}

fn gdnFill(al: std.mem.Allocator, r: std.Random, len: usize, scale: f32) ![]f32 {
    const v = try al.alloc(f32, len);
    for (v) |*x| x.* = r.floatNorm(f32) * scale;
    return v;
}

/// Random prefill GDN inputs: nv value heads, nv/2 key heads, dk = dv = 128; q and k as
/// k_l2norm_n leaves them (unit length, q times 1/sqrt(dk)).
const GdnIn = struct {
    n: usize,
    nv: usize,
    qkv: []f32,
    z: []f32,
    a: []f32,
    b: []f32,
    aexp: []f32,
    dtb: []f32,
    nw: []f32,
    s0: []f32,
    const dk = 128;

    /// slow: decay near 1, so the state lives through all the tokens; alike: each key head's
    /// keys one direction plus 0.2 noise (a far from diagonal triangular system).
    const Kind = enum { plain, slow, alike };

    fn init(al: std.mem.Allocator, r: std.Random, n: usize, nv: usize, kind: Kind) !GdnIn {
        const nk = nv / 2;
        const cd = (2 * nk + nv) * dk;
        const g: GdnIn = .{ .n = n, .nv = nv, .qkv = try gdnFill(al, r, n * cd, 1), .z = try gdnFill(al, r, n * nv * dk, 1), .a = try gdnFill(al, r, n * nv, 1), .b = try gdnFill(al, r, n * nv, 1), .aexp = try gdnFill(al, r, nv, 0.5), .dtb = try gdnFill(al, r, nv, 0.5), .nw = try gdnFill(al, r, dk, 1), .s0 = try gdnFill(al, r, nv * dk * dk, 0.05) };
        for (g.aexp) |*x| x.* = @abs(x.*) * @as(f32, if (kind == .slow) 0.01 else 1);
        if (kind == .alike) {
            const base = try gdnFill(al, r, nk * dk, 1);
            for (0..n) |t| for (g.qkv[t * cd + nk * dk ..][0 .. nk * dk], base) |*x, y| {
                x.* = y + 0.2 * x.*;
            };
        }
        for (0..n * 2 * nk) |i| {
            const v = g.qkv[(i / (2 * nk)) * cd + (i % (2 * nk)) * dk ..][0..dk];
            var ss: f32 = 0;
            for (v) |x| ss += x * x;
            const q: f32 = if (i % (2 * nk) < nk) 1.0 / @sqrt(@as(f32, dk)) else 1.0;
            for (v) |*x| x.* *= q / @sqrt(ss + 1e-6);
        }
        return g;
    }

    /// Token by token (k_gdn_head_n128) or chunkwise (prep, state, out): outputs into o and
    /// the final state into s after one run, or after 1 + reps runs, returning ms a run.
    fn run(g: GdnIn, gpu: *Gpu, chunked: bool, reps: usize, o: []f32, s: []f32) !f64 {
        const nk = g.nv / 2;
        const nch = (g.n + 63) / 64;
        var bufs: [10]hal.DevPtr = @splat(0);
        defer for (bufs) |p| if (p != 0) gpu.freeDev(p);
        for ([_][]const f32{ g.s0, g.qkv, g.z, g.a, g.b, g.aexp, g.dtb, g.nw }, 0..) |v, i| {
            bufs[i] = try gpu.allocF32(v.len);
            try gpu.put(bufs[i], v);
        }
        bufs[8] = try gpu.allocF32(g.n * g.nv * dk);
        bufs[9] = try gpu.allocF32(g.nv * nch * 64 * (2 * dk + 1));
        var ps, var pq, var pz, var pa, var pb, var pe, var pd, var pw, var po, var scr = bufs;
        var cdu: u32 = @intCast((2 * nk + g.nv) * dk);
        var kd: u32 = @intCast(nk * dk);
        var dku: u32 = dk;
        var dvu: u32 = dk;
        var rep: u32 = 2;
        var eps: f32 = 1e-6;
        var gsl: u32 = 1;
        var nvu: u32 = @intCast(g.nv);
        var nn: u32 = @intCast(g.n);
        var p_seq = [_]?*anyopaque{ &ps, &pq, &cdu, &kd, &pz, &pa, &pb, &pe, &pd, &pw, &po, &dku, &dvu, &rep, &eps, &gsl, &nvu, &nn };
        var p_prep = [_]?*anyopaque{ &pq, &cdu, &kd, &pa, &pb, &pe, &pd, &scr, &rep, &nvu, &nn };
        var p_state = [_]?*anyopaque{ &ps, &pq, &cdu, &kd, &scr, &po, &rep, &nvu, &nn };
        var p_out = [_]?*anyopaque{ &pq, &cdu, &kd, &pz, &pw, &scr, &po, &rep, &nvu, &eps, &gsl, &nn };
        const use_tc = !@import("gpu.zig").tc_off and if (libc.getenv("ZINC_GDN_TC")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        var st_120 = false;
        const kc = if (use_tc) blk: {
            if (hal.vulkan()) {
                const p = gpu.func("k_gdn_prep_tc") catch break :blk null;
                const st_f = gpu.func("k_gdn_state_tc") catch break :blk null;
                const o_f = gpu.func("k_gdn_out_tc") catch break :blk null;
                break :blk [3]hal.Func{ p, st_f, o_f };
            }
            const p = try gpu.func80("k_gdn_prep_tc80") orelse break :blk null;
            const st120 = try gpu.func120("k_gdn_state_tc120");
            const st_f = st120 orelse (try gpu.func80("k_gdn_state_tc80") orelse break :blk null);
            const o_f = try gpu.func80("k_gdn_out_tc80") orelse break :blk null;
            st_120 = st120 != null;
            break :blk [3]hal.Func{ p, st_f, o_f };
        } else null;
        const f = [_]hal.Func{
            try gpu.func("k_gdn_head_n128"),
            if (kc) |k| k[0] else try gpu.func("k_gdn_prep"),
            if (kc) |k| k[1] else try gpu.func("k_gdn_state"),
            if (kc) |k| k[2] else try gpu.func("k_gdn_out"),
        };
        const nvg: u32 = @intCast(g.nv);
        const ncg: u32 = @intCast(nch);
        var t0: u64 = 0;
        for (0..reps + 1) |i| {
            if (i == 1) {
                try gpu.get(o[0..1], po); // waits for the warm-up run
                t0 = Gpu.now();
            }
            if (chunked) {
                try gpu.launch(f[1], .{ nvg, ncg, 1 }, .{ 256, 1, 1 }, 0, &p_prep);
                try gpu.launch(f[2], .{ nvg, 4, 1 }, .{ 256, 1, 1 }, if (st_120) 41472 else 0, &p_state);
                try gpu.launch(f[3], .{ nvg, ncg, 1 }, .{ 256, 1, 1 }, 0, &p_out);
            } else try gpu.launch(f[0], .{ nvg, 1, 1 }, .{ if (hal.vulkan()) 512 else 128, 1, 1 }, 0, &p_seq);
        }
        try gpu.get(o[0..1], po);
        const ms = if (reps == 0) 0 else @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6 / @as(f64, @floatFromInt(reps));
        try gpu.get(o, po);
        try gpu.get(s, ps);
        return ms;
    }
};

test "the chunkwise GDN recurrence matches the token-by-token kernel, ragged lengths too" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6d4);
    const Case = struct { n: usize, nv: usize = 4, kind: GdnIn.Kind = .plain };
    const cases = [_]Case{ .{ .n = 1 }, .{ .n = 7 }, .{ .n = 64 }, .{ .n = 65 }, .{ .n = 200 }, .{ .n = 512 }, .{ .n = 512, .kind = .slow }, .{ .n = 200, .kind = .alike }, .{ .n = 512, .kind = .alike }, .{ .n = 512, .nv = 32 } };
    for (cases) |cs| {
        const n = cs.n;
        const g = try GdnIn.init(a, prng.random(), n, cs.nv, cs.kind);
        var o: [2][]f32 = undefined;
        var s: [2][]f32 = undefined;
        for (0..2) |w| {
            o[w] = try a.alloc(f32, n * g.nv * GdnIn.dk);
            s[w] = try a.alloc(f32, g.s0.len);
            _ = try g.run(gpu, w == 1, 0, o[w], s[w]);
        }
        var eo: f32 = 0;
        var es: f32 = 0;
        for (o[0], o[1]) |x, y| eo = @max(eo, @abs(x - y) / (1 + @abs(x)));
        for (s[0], s[1]) |x, y| es = @max(es, @abs(x - y) / (1 + @abs(x)));
        if (libc.getenv("ZINC_GDN_BENCH") != null) std.debug.print("GDN chunkwise {d} tokens, {d} heads, {s}: out {e:.2} state {e:.2}\n", .{ n, cs.nv, @tagName(cs.kind), eo, es });
        for (o[0], o[1]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4 * (1 + @abs(x)));
        for (s[0], s[1]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4 * (1 + @abs(x)));
    }
}

test "gdnRun with ZINC_GDN_CONV2D on and off gives identical bits" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6e6);
    const r = prng.random();
    const devstep = model_zig.devstep;
    const c = .{ .num_k_heads = 2, .k_head_dim = 128, .num_v_heads = 4, .v_head_dim = 128, .conv_kernel = 4, .rms_norm_eps = 1e-6, .gate_act = .silu };
    const n = 200;
    const vd = 4 * 128;
    const cd = 2 * 2 * 128 + vd;
    var bufs: [12]hal.DevPtr = @splat(0);
    defer for (bufs) |p| if (p != 0) gpu.freeDev(p);
    const host = [_][]f32{
        try gdnFill(a, r, 4 * 128 * 128, 0.05), try gdnFill(a, r, 3 * cd, 1), try gdnFill(a, r, cd * 4, 0.5),
        try gdnFill(a, r, 4, 0.5),              try gdnFill(a, r, 4, 0.5),    try gdnFill(a, r, 128, 1),
        try gdnFill(a, r, n * cd, 1),           try gdnFill(a, r, n * vd, 1), try gdnFill(a, r, n * 4, 1),
        try gdnFill(a, r, n * 4, 1),
    };
    for (host[3]) |*x| x.* = @abs(x.*);
    for (host, 0..) |v, i| {
        bufs[i] = try gpu.allocF32(v.len);
        try gpu.put(bufs[i], v);
    }
    bufs[10] = try gpu.allocF32(n * vd);
    bufs[11] = try gpu.allocF32(n * cd);
    var gds = [_]std.meta.Child(@FieldType(devstep.Dev, "gdn")){.{ .s = bufs[0], .hist = bufs[1], .conv = bufs[2], .a_exp = bufs[3], .dt_bias = bufs[4], .norm = bufs[5] }};
    var d: devstep.Dev = undefined;
    d.gpu = gpu;
    d.gdn = &gds;
    d.gdn_on_dev = false;
    d.kn = null;
    d.k128 = null;
    d.kc = null;
    d.scr = 0;
    d.scr_cap = 0;
    d.gdn_regs = false;
    d.gdn_conv2d_on = true;
    d.k_gdn_conv2d = null;
    d.k_gdn_conv2d_off = false;
    d.kc_st_120 = false;
    defer if (d.scr != 0) gpu.freeDev(d.scr);
    var o: [2][]f32 = undefined;
    var s: [2][]f32 = undefined;
    for (0..2) |w| {
        d.gdn_conv2d_on = w == 1;
        d.k_gdn_conv2d = null;
        d.k_gdn_conv2d_off = false;
        const gs = .{ .s = try a.dupe(f32, host[0]), .hist = try a.dupe(f32, host[1]) };
        try d.gdnRun(c, 0, gs, n, bufs[6], bufs[7], bufs[8], bufs[9], bufs[10], bufs[11]);
        o[w] = try a.alloc(f32, n * vd);
        try gpu.get(o[w], bufs[10]);
        s[w] = gs.s;
    }
    try testing.expectEqualSlices(u32, @ptrCast(o[0]), @ptrCast(o[1]));
    try testing.expectEqualSlices(u32, @ptrCast(s[0]), @ptrCast(s[1]));
    try testing.expect(!gpu.failed);
}

test "gdnRun default does not pick the TF32 tc80 kernels (PR75 afd1918d)" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (gpu.func80("k_gdn_prep_tc80") catch null == null) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6e8);
    const r = prng.random();
    const devstep = model_zig.devstep;
    const c = .{ .num_k_heads = 2, .k_head_dim = 128, .num_v_heads = 4, .v_head_dim = 128, .conv_kernel = 4, .rms_norm_eps = 1e-6, .gate_act = .silu };
    const n = 200;
    const vd = 4 * 128;
    const cd = 2 * 2 * 128 + vd;
    var bufs: [12]hal.DevPtr = @splat(0);
    defer for (bufs) |p| if (p != 0) gpu.freeDev(p);
    const host = [_][]f32{
        try gdnFill(a, r, 4 * 128 * 128, 0.05), try gdnFill(a, r, 3 * cd, 1), try gdnFill(a, r, cd * 4, 0.5),
        try gdnFill(a, r, 4, 0.5),              try gdnFill(a, r, 4, 0.5),    try gdnFill(a, r, 128, 1),
        try gdnFill(a, r, n * cd, 1),           try gdnFill(a, r, n * vd, 1), try gdnFill(a, r, n * 4, 1),
        try gdnFill(a, r, n * 4, 1),
    };
    for (host, 0..) |v, i| {
        bufs[i] = try gpu.allocF32(v.len);
        try gpu.put(bufs[i], v);
    }
    bufs[10] = try gpu.allocF32(n * vd);
    bufs[11] = try gpu.allocF32(n * cd);
    var gds = [_]std.meta.Child(@FieldType(devstep.Dev, "gdn")){
        .{ .s = bufs[0], .hist = bufs[1], .conv = bufs[2], .a_exp = bufs[3], .dt_bias = bufs[4], .norm = bufs[5] },
    };
    var d: devstep.Dev = undefined;
    d.gpu = gpu;
    d.gdn = &gds;
    d.gdn_on_dev = false;
    d.kn = null;
    d.k128 = null;
    d.kc = null;
    d.scr = 0;
    d.scr_cap = 0;
    d.gdn_regs = false;
    d.gdn_conv2d_on = true;
    d.k_gdn_conv2d = null;
    d.k_gdn_conv2d_off = false;
    d.kc_st_120 = false;
    defer if (d.scr != 0) gpu.freeDev(d.scr);
    defer devstep.gdn_seq = false;
    devstep.gdn_seq = false;
    const gs = .{ .s = try a.dupe(f32, host[0]), .hist = try a.dupe(f32, host[1]) };
    try d.gdnRun(c, 0, gs, n, bufs[6], bufs[7], bufs[8], bufs[9], bufs[10], bufs[11]);
    try testing.expect(d.kc != null);
    const kc = d.kc.?;
    const tc_prep = (try gpu.func80("k_gdn_prep_tc80")).?;
    try testing.expect(kc[0] != tc_prep);
}

test "gdnRun default (no ZINC_GDN_TC) matches the sequential FP32 recurrence (PR75 afd1918d)" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6e7);
    const r = prng.random();
    const devstep = model_zig.devstep;
    const c = .{ .num_k_heads = 2, .k_head_dim = 128, .num_v_heads = 4, .v_head_dim = 128, .conv_kernel = 4, .rms_norm_eps = 1e-6, .gate_act = .silu };
    const n = 512;
    const vd = 4 * 128;
    const cd = 2 * 2 * 128 + vd;
    var bufs: [12]hal.DevPtr = @splat(0);
    defer for (bufs) |p| if (p != 0) gpu.freeDev(p);
    const host = [_][]f32{
        try gdnFill(a, r, 4 * 128 * 128, 0.05), try gdnFill(a, r, 3 * cd, 1), try gdnFill(a, r, cd * 4, 0.5),
        try gdnFill(a, r, 4, 0.5),              try gdnFill(a, r, 4, 0.5),    try gdnFill(a, r, 128, 1),
        try gdnFill(a, r, n * cd, 1),           try gdnFill(a, r, n * vd, 1), try gdnFill(a, r, n * 4, 1),
        try gdnFill(a, r, n * 4, 1),
    };
    for (host[3]) |*x| x.* = @abs(x.*);
    for (host, 0..) |v, i| {
        bufs[i] = try gpu.allocF32(v.len);
        try gpu.put(bufs[i], v);
    }
    bufs[10] = try gpu.allocF32(n * vd);
    bufs[11] = try gpu.allocF32(n * cd);
    var gds = [_]std.meta.Child(@FieldType(devstep.Dev, "gdn")){
        .{ .s = bufs[0], .hist = bufs[1], .conv = bufs[2], .a_exp = bufs[3], .dt_bias = bufs[4], .norm = bufs[5] },
    };
    var d: devstep.Dev = undefined;
    d.gpu = gpu;
    d.gdn = &gds;
    d.gdn_on_dev = false;
    d.kn = null;
    d.k128 = null;
    d.kc = null;
    d.scr = 0;
    d.scr_cap = 0;
    d.gdn_regs = false;
    d.gdn_conv2d_on = true;
    d.k_gdn_conv2d = null;
    d.k_gdn_conv2d_off = false;
    d.kc_st_120 = false;
    defer if (d.scr != 0) gpu.freeDev(d.scr);
    defer devstep.gdn_seq = false;
    var o: [2][]f32 = undefined;
    var s: [2][]f32 = undefined;
    for (0..2) |w| {
        devstep.gdn_seq = w == 0;
        const gs = .{ .s = try a.dupe(f32, host[0]), .hist = try a.dupe(f32, host[1]) };
        try d.gdnRun(c, 0, gs, n, bufs[6], bufs[7], bufs[8], bufs[9], bufs[10], bufs[11]);
        o[w] = try a.alloc(f32, n * vd);
        try gpu.get(o[w], bufs[10]);
        s[w] = gs.s;
    }
    try testing.expect(d.scr != 0);
    for (o[0], o[1]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4 * (1 + @abs(x)));
    for (s[0], s[1]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4 * (1 + @abs(x)));
}

test "k_df_attn over a 2049-key row matches the CPU attention" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hd = 32;
    const nk = 2048;
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    const qh = try gdnFill(a, r, hd, 1);
    const kbh = try gdnFill(a, r, hd, 1);
    const vbh = try gdnFill(a, r, hd, 1);
    const krh = try gdnFill(a, r, nk * hd, 1);
    const vrh = try gdnFill(a, r, nk * hd, 1);
    var q = try gpu.allocF32(hd);
    defer gpu.freeDev(q);
    var kb = try gpu.allocF32(hd);
    defer gpu.freeDev(kb);
    var vb = try gpu.allocF32(hd);
    defer gpu.freeDev(vb);
    var kr = try gpu.allocF32(nk * hd);
    defer gpu.freeDev(kr);
    var vr = try gpu.allocF32(nk * hd);
    defer gpu.freeDev(vr);
    var out = try gpu.allocF32(hd);
    defer gpu.freeDev(out);
    try gpu.put(q, qh);
    try gpu.put(kb, kbh);
    try gpu.put(vb, vbh);
    try gpu.put(kr, krh);
    try gpu.put(vr, vrh);
    var nh: u32 = 1;
    var nkv: u32 = 1;
    var hdu: u32 = @intCast(hd);
    var pp: u32 = @intCast(nk);
    var lo: u32 = 0;
    var sl: u32 = @intCast(nk);
    var w: u32 = 0;
    var bb: u32 = 1;
    var causal: u32 = 0;
    var scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    var pa = [_]?*anyopaque{ &q, &kb, &vb, &kr, &vr, &out, &nh, &nkv, &hdu, &pp, &lo, &sl, &w, &bb, &causal, &scale };
    try gpu.launch(try gpu.func("k_df_attn"), .{ 1, 1, 1 }, .{ 32, 1, 1 }, if (hal.vulkan()) 0 else @as(u32, @intCast((nk + 1) * 4)), &pa);
    const got = try a.alloc(f32, hd);
    try gpu.get(got, out);
    // CPU oracle over nk context keys plus the one block key (causal=0): 2049 > the 1024 tile
    var mx: f32 = -std.math.inf(f32);
    var sc = try a.alloc(f32, nk + 1);
    for (0..nk + 1) |j| {
        const k = if (j < nk) krh[j * hd ..][0..hd] else kbh;
        var sv: f32 = 0;
        for (qh, k) |x, y| sv += x * y;
        sc[j] = sv * scale;
        mx = @max(mx, sc[j]);
    }
    var sum: f32 = 0;
    for (sc) |*x| {
        x.* = @exp(x.* - mx);
        sum += x.*;
    }
    for (0..hd) |d| {
        var acc: f32 = 0;
        for (0..nk + 1) |j| acc += sc[j] * (if (j < nk) vrh[j * hd + d] else vbh[d]);
        try testing.expectApproxEqAbs(acc / sum, got[d], 1e-4 * (1 + @abs(acc / sum)));
    }
}

test "gdnRun gives the same outputs and state chunkwise as with ZINC_GDN_SEQ" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6e5);
    const r = prng.random();
    const devstep = model_zig.devstep;
    const c = .{ .num_k_heads = 2, .k_head_dim = 128, .num_v_heads = 4, .v_head_dim = 128, .conv_kernel = 4, .rms_norm_eps = 1e-6, .gate_act = .silu };
    const n = 200;
    const vd = 4 * 128;
    const cd = 2 * 2 * 128 + vd;
    var bufs: [12]hal.DevPtr = @splat(0);
    defer for (bufs) |p| if (p != 0) gpu.freeDev(p);
    const host = [_][]f32{
        try gdnFill(a, r, 4 * 128 * 128, 0.05), try gdnFill(a, r, 3 * cd, 1), try gdnFill(a, r, cd * 4, 0.5), // s, hist, conv
        try gdnFill(a, r, 4, 0.5), try gdnFill(a, r, 4, 0.5), try gdnFill(a, r, 128, 1), // a_exp, dt_bias, norm
        try gdnFill(a, r, n * cd, 1), try gdnFill(a, r, n * vd, 1), try gdnFill(a, r, n * 4, 1), try gdnFill(a, r, n * 4, 1), // raw, z, a, b
    };
    for (host[3]) |*x| x.* = @abs(x.*);
    for (host, 0..) |v, i| {
        bufs[i] = try gpu.allocF32(v.len);
        try gpu.put(bufs[i], v);
    }
    bufs[10] = try gpu.allocF32(n * vd); // o
    bufs[11] = try gpu.allocF32(n * cd); // qkv
    var gds = [_]std.meta.Child(@FieldType(devstep.Dev, "gdn")){.{ .s = bufs[0], .hist = bufs[1], .conv = bufs[2], .a_exp = bufs[3], .dt_bias = bufs[4], .norm = bufs[5] }};
    var d: devstep.Dev = undefined;
    d.gpu = gpu;
    d.gdn = &gds;
    d.gdn_on_dev = false;
    d.kn = null;
    d.k128 = null;
    d.kc = null;
    d.scr = 0;
    d.scr_cap = 0;
    d.gdn_regs = false;
    d.gdn_conv2d_on = true;
    d.k_gdn_conv2d = null;
    d.k_gdn_conv2d_off = false;
    d.kc_st_120 = false;
    defer if (d.scr != 0) gpu.freeDev(d.scr);
    defer devstep.gdn_seq = false;
    var o: [2][]f32 = undefined;
    var s: [2][]f32 = undefined;
    for (0..2) |w| {
        devstep.gdn_seq = w == 0;
        const gs = .{ .s = try a.dupe(f32, host[0]), .hist = try a.dupe(f32, host[1]) };
        try d.gdnRun(c, 0, gs, n, bufs[6], bufs[7], bufs[8], bufs[9], bufs[10], bufs[11]);
        o[w] = try a.alloc(f32, n * vd);
        try gpu.get(o[w], bufs[10]);
        s[w] = gs.s;
    }
    try testing.expect(d.scr != 0); // the chunkwise path ran
    for (o[0], o[1]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4 * (1 + @abs(x)));
    for (s[0], s[1]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4 * (1 + @abs(x)));
}

test "ZINC_GDN_BENCH=1: time the prefill GDN kernels at 512, 2048 and 4096 tokens, 32 heads" {
    if (libc.getenv("ZINC_GDN_BENCH") == null) return error.SkipZigTest;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xbe4c);
    for ([_]usize{ 512, 2048, 4096 }) |n| {
        const g = try GdnIn.init(a, prng.random(), n, 32, .plain);
        const o = try a.alloc(f32, n * 32 * GdnIn.dk);
        const s = try a.alloc(f32, g.s0.len);
        // the best of several tries, taken in turn (a desktop GPU changes its clocks)
        var seq: f64 = 1e9;
        var chunked: f64 = 1e9;
        for (0..5) |_| {
            seq = @min(seq, try g.run(gpu, false, 50, o, s));
            chunked = @min(chunked, try g.run(gpu, true, 50, o, s));
        }
        std.debug.print("GDN prefill {d} tokens x 32 heads: token by token {d:.3} ms, chunkwise {d:.3} ms\n", .{ n, seq, chunked });
    }
}

test "decode GDN head kernels for dk 128 (one pass, norms folded in) match the general one" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x1e4d);
    const rnd = prng.random();
    const dk = 128;
    const dv = 128;
    const nk = 2;
    const nv = 4;
    const R = struct {
        fn fill(r: std.Random, al: std.mem.Allocator, len: usize, scale: f32) ![]f32 {
            const v = try al.alloc(f32, len);
            for (v) |*x| x.* = r.floatNorm(f32) * scale;
            return v;
        }
        fn up(g: *Gpu, v: []const f32) !hal.DevPtr {
            const p = try g.allocF32(v.len);
            try g.put(p, v);
            return p;
        }
    };
    const q = try R.fill(rnd, a, nk * dk, 1);
    const k = try R.fill(rnd, a, nk * dk, 1);
    const v = try R.fill(rnd, a, nv * dv, 1);
    const z = try R.fill(rnd, a, nv * dv, 1);
    const av = try R.fill(rnd, a, nv, 1);
    const bv = try R.fill(rnd, a, nv, 1);
    const aexp = try R.fill(rnd, a, nv, 0.5);
    for (aexp) |*x| x.* = @abs(x.*);
    const dtb = try R.fill(rnd, a, nv, 0.5);
    const nw = try R.fill(rnd, a, dv, 1);
    const s0 = try R.fill(rnd, a, nv * dk * dv, 0.05);
    var outs: [3][]f32 = undefined;
    var states: [3][]f32 = undefined;
    for (0..3) |which| { // general, one pass, one pass with the norms inside
        var ps = try R.up(gpu, s0);
        var pq = try R.up(gpu, q);
        var pk = try R.up(gpu, k);
        var pv = try R.up(gpu, v);
        var pz = try R.up(gpu, z);
        var pa = try R.up(gpu, av);
        var pb = try R.up(gpu, bv);
        var pe = try R.up(gpu, aexp);
        var pd = try R.up(gpu, dtb);
        var pw = try R.up(gpu, nw);
        var po = try gpu.allocF32(nv * dv);
        var dku: u32 = dk;
        var dvu: u32 = dv;
        var rep: u32 = nv / nk;
        var eps: f32 = 1e-6;
        var gsl: u32 = 1;
        var qs: f32 = 1.0 / @sqrt(@as(f32, dk));
        var one: f32 = 1.0;
        if (which < 2) {
            const l2 = try gpu.func("k_l2norm");
            var p1 = [_]?*anyopaque{ &pq, &dku, &qs };
            try gpu.launch(l2, .{ nk, 1, 1 }, .{ 128, 1, 1 }, 0, &p1);
            var p2 = [_]?*anyopaque{ &pk, &dku, &one };
            try gpu.launch(l2, .{ nk, 1, 1 }, .{ 128, 1, 1 }, 0, &p2);
        }
        var params = [_]?*anyopaque{ &ps, &pq, &pk, &pv, &pz, &pa, &pb, &pe, &pd, &pw, &po, &dku, &dvu, &rep, &eps, &gsl, &qs };
        switch (which) {
            0 => try gpu.launch(try gpu.func("k_gdn_head"), .{ nv, 1, 1 }, .{ dv, 1, 1 }, 2 * dk * 4, params[0..16]),
            1 => try gpu.launch(try gpu.func("k_gdn_head1"), .{ nv, 1, 1 }, .{ 512, 1, 1 }, 0, params[0..16]),
            else => try gpu.launch(try gpu.func("k_gdn_head1n"), .{ nv, 1, 1 }, .{ 512, 1, 1 }, 0, &params),
        }
        outs[which] = try a.alloc(f32, nv * dv);
        states[which] = try a.alloc(f32, nv * dk * dv);
        try gpu.get(outs[which], po);
        try gpu.get(states[which], ps);
    }
    for (1..3) |w| {
        for (outs[0], outs[w]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4 * (1 + @abs(x)));
        for (states[0], states[w]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4 * (1 + @abs(x)));
    }
}

test "the int8 prefill GEMM matches the CPU per token, ragged rows and token counts" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x9e3);
    const rnd = prng.random();
    for ([_]usize{ 64, 2048 }) |cols| {
        for ([_]usize{ 3, 70, 1030 }) |rows| {
            const raw = try a.alloc(u16, rows * cols);
            for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
            const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
            try gpu.uploadQ8(m);
            for ([_]usize{ 2, 9, 33, 40, 2049 }) |n| {
                if (n > 40 and cols > 64) continue; // a 2048-token chunk's grid, cheaply
                const x = try a.alloc(f32, n * cols);
                for (x) |*v| v.* = rnd.floatNorm(f32);
                const want = try a.alloc(f32, n * rows);
                for (0..n) |t| mat.matvec(m, x[t * cols ..][0..cols], want[t * rows ..][0..rows]);
                var norm: f32 = 0;
                for (want) |v| norm = @max(norm, @abs(v));
                const dx = try gpu.allocF32(n * cols);
                defer gpu.freeDev(dx);
                const dy = try gpu.allocF32(n * rows);
                defer gpu.freeDev(dy);
                try gpu.put(dx, x);
                gpu.bq_of = @splat(0); // so the oracle below reads only a copy this launch made
                try gpu.mmDev(m, n, dx, dy);
                const got = try a.alloc(f32, n * rows);
                try gpu.get(got, dy);
                for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 0.03 * norm);
                // exact oracle; small n goes through the skinny kernel (float
                // activations: oracle from x itself), the GEMM quantizes x to bq/bs
                const wb = try Q8Oracle.weightBytes(a, m);
                const rb = Gpu.q8RowBytes(cols);
                if (gpu.bq_of[0] == dx and gpu.bq_of[1] == cols and gpu.bq_of[2] == n and gpu.bq_of[3] == 0) {
                    // the launch quantized x to bq/bs (skinny q8q8 or the GEMM)
                    const xqb = try a.alloc(f32, n * cols / 4);
                    try gpu.get(xqb, gpu.bq);
                    const xq: []const i8 = @ptrCast(xqb);
                    const xs = try a.alloc(f32, n * (cols / 64));
                    try gpu.get(xs, gpu.bs);
                    for (0..n) |t| for (0..rows) |r| {
                        const wrow = wb[r * rb ..][0..rb];
                        // skinny (n <= 16) splits each group into 16-chunks and
                        // warp-trees them; the GEMM sums whole groups in order
                        const o: Q8Oracle.Res = if (n <= 16) Q8Oracle.dotChunks(wrow, xq[t * cols ..][0..cols], xs[t * (cols / 64) ..][0 .. cols / 64], cols, if (rows >= 1024) 32 else 256) else Q8Oracle.dot(wrow, xq[t * cols ..][0..cols], xs[t * (cols / 64) ..][0 .. cols / 64], cols);
                        try expectOracle(got[t * rows + r], o.v, cols / 64, o.mag);
                    };
                } else if (gpu.bq_of[0] == dx and gpu.bq_of[1] == cols and gpu.bq_of[2] == n and gpu.bq_of[3] == 1) {
                    // F16 activations (bf16 tc path): codes are f16 pairs, scale per token
                    const xhb = try a.alloc(f32, n * cols / 2);
                    try gpu.get(xhb, gpu.bq);
                    const xh: []const f16 = @ptrCast(xhb);
                    // F16 activations: the same-chunk float dot over the f16 codes
                    const xf = try a.alloc(f32, n * cols);
                    for (xh, 0..) |h, i| xf[i] = @floatCast(h);
                    for (0..n) |t| for (0..rows) |r| {
                        const o = Q8Oracle.dotF(wb[r * rb ..][0..rb], xf[t * cols ..][0..cols], cols);
                        try expectOracle(got[t * rows + r], o.v, cols / 64, o.mag);
                    };
                } else {
                    // float activations (mmw/mmb_q8): per 16-chunk, wscale * sum(w_i8 * x)
                    for (0..n) |t| for (0..rows) |r| {
                        const o = Q8Oracle.dotF(wb[r * rb ..][0..rb], x[t * cols ..][0..cols], cols);
                        try expectOracle(got[t * rows + r], o.v, cols / 64, o.mag);
                    };
                }
            }
        }
    }
    try testing.expect(!gpu.failed);
}

test "the tensor-core GEMM gives mm_q8q8's floats, ragged rows and token counts" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    defer gpu_zig.tc_off = false;
    const tcf_was = gpu_zig.tcf_off;
    defer gpu_zig.tcf_off = tcf_was;
    gpu_zig.tcf_off = true; // (Vulkan's f16 GEMMs round their operands: the next test)
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const calls0 = gpu_zig.tc_calls;
    const calls80 = gpu_zig.tc80_calls;
    var prng = std.Random.DefaultPrng.init(0x7c1);
    const rnd = prng.random();
    for ([_][2]usize{ .{ 256, 64 }, .{ 1030, 512 }, .{ 300, 2048 } }) |rc| {
        const rows = rc[0];
        const cols = rc[1];
        const raw = try a.alloc(u16, rows * cols);
        for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
        const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        try gpu.uploadQ8(m);
        for ([_]usize{ 64, 100, 513 }) |n| {
            const x = try a.alloc(f32, n * cols);
            for (x) |*v| v.* = rnd.floatNorm(f32);
            const dx = try gpu.allocF32(n * cols);
            defer gpu.freeDev(dx);
            const dy = try gpu.allocF32(n * rows);
            defer gpu.freeDev(dy);
            try gpu.put(dx, x);
            var got: [2][]f32 = undefined;
            for (&got, [_]bool{ true, false }) |*g, off| {
                gpu_zig.tc_off = off;
                try gpu.mmDev(m, n, dx, dy);
                g.* = try a.alloc(f32, n * rows);
                try gpu.get(g.*, dy);
            }
            try testing.expectEqualSlices(f32, got[1], got[0]); // bit for bit
        }
    }
    try testing.expect(gpu_zig.tc_calls > calls0 or !gpu.hasTc());
    try testing.expect(gpu_zig.tc80_calls > calls80 or gpu.mod80 == null); // m16n8k32 on cc >= 8.0
    try testing.expect(!gpu.failed);
}

test "Vulkan's f16 GEMMs: int8 and q4 weights within f16 rounding of mm_q8q8, any token scale" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (!hal.vulkan() or !gpu.coop) return error.SkipZigTest;
    gpu.act8 = true;
    const was = gpu_zig.tcf_off;
    defer gpu_zig.tcf_off = was;
    gpu_zig.tcf_off = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xf16);
    const rnd = prng.random();
    const calls0 = gpu_zig.tcf_calls;
    for ([_]bool{ false, true }) |q4| for ([_][2]usize{ .{ 256, 64 }, .{ 1030, 512 }, .{ 300, 2048 }, .{ 130, 8192 } }) |rc| {
        const rows = rc[0];
        const cols = rc[1];
        const raw = try a.alloc(u16, rows * cols);
        for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32) * 0.02);
        const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        if (q4) try gpu.uploadQ4(m) else try gpu.uploadQ8(m);
        for ([_]usize{ 128, 200, 513 }) |n| {
            const x = try a.alloc(f32, n * cols);
            // tokens from 1e-8 to 1e8, far past f16's range at both ends, and all-zero ones
            for (x, 0..) |*v, i| v.* = if (i / cols % 19 == 18) 0 else rnd.floatNorm(f32) * std.math.pow(f32, 10, @floatFromInt(@as(i32, @intCast(i / cols % 17)) - 8));
            const dx = try gpu.allocF32(n * cols);
            defer gpu.freeDev(dx);
            const dy = try gpu.allocF32(n * rows);
            defer gpu.freeDev(dy);
            try gpu.put(dx, x);
            var got: [2][]f32 = undefined;
            for (&got, [_]bool{ false, true }) |*g, off| { // f16 matrices, then the int8 ones
                gpu_zig.tcf_off = off;
                const c0 = gpu_zig.tcf_calls;
                try gpu.mmDev(m, n, dx, dy);
                // (under 16 blocks of 64 rows x 32 tokens, int8 activations as decode's)
                const blocks = (rows + 63) / 64 * ((n + 31) / 32);
                try testing.expectEqual(!off and blocks >= 16, gpu_zig.tcf_calls > c0);
                g.* = try a.alloc(f32, n * rows);
                try gpu.get(g.*, dy);
            }
            for (0..n) |t| {
                var e2: f64 = 0; // a token's error against its outputs, by their own size
                var n2: f64 = 0;
                for (got[0][t * rows ..][0..rows], got[1][t * rows ..][0..rows]) |g, w| {
                    e2 += @as(f64, g - w) * (g - w);
                    n2 += @as(f64, w) * w;
                }
                try testing.expect(@sqrt(e2) <= 1.5e-3 * @sqrt(n2));
            }
        }
    };
    try testing.expect(gpu_zig.tcf_calls > calls0);
    try testing.expect(!gpu.failed);
}

test "bf16 GEMM on the tensor cores: within 2e-3 of |w x| (2-norm) of exact, ragged shapes" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    defer gpu_zig.tc_off = false;
    gpu.bf_tc = true; // (prefill_dev's)
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const calls0 = gpu_zig.bf80_calls;
    const tcf0 = gpu_zig.tcf_calls;
    var prng = std.Random.DefaultPrng.init(0xbf16);
    const rnd = prng.random();
    for ([_][2]usize{ .{ 32, 64 }, .{ 300, 2048 }, .{ 1030, 512 } }) |rc| {
        const rows = rc[0];
        const cols = rc[1];
        const raw = try a.alloc(u16, rows * cols);
        for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32) * 0.02);
        const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        try gpu.upload(m);
        for ([_]usize{ 17, 100, 513 }) |n| {
            const x = try a.alloc(f32, n * cols);
            // rows of very different sizes, with outliers (the F16 copy is scaled a row)
            for (x, 0..) |*v, i| v.* = rnd.floatNorm(f32) * std.math.pow(f32, 10, @floatFromInt(@as(i32, @intCast(i / cols % 9)) - 4)) * @as(f32, if (i % 61 == 0) 40 else 1);
            const dx = try gpu.allocF32(n * cols);
            defer gpu.freeDev(dx);
            const dy = try gpu.allocF32(n * rows);
            defer gpu.freeDev(dy);
            try gpu.put(dx, x);
            var got: [2][]f32 = undefined;
            for (&got, [_]bool{ false, true }) |*g, off| { // the tensor cores, then mm_bf16
                gpu_zig.tc_off = off;
                try gpu.mmDev(m, n, dx, dy);
                g.* = try a.alloc(f32, n * rows);
                try gpu.get(g.*, dy);
            }
            // each output within 2e-3 of the 2-norm of its products (F16 x: ~3e-4 typical),
            // and their RMS within 5e-4; mm_bf16's F32 sums within K 2^-24 of the 1-norm
            var e2: f64 = 0;
            var n2: f64 = 0;
            for (0..n) |t| {
                var r = t % 7; // a seventh of the rows, all tokens
                while (r < rows) : (r += 7) {
                    var s: f64 = 0;
                    var mag: f64 = 0;
                    var sq: f64 = 0;
                    for (0..cols) |j| {
                        const p = @as(f64, safetensors.bf16ToF32(raw[r * cols + j])) * x[t * cols + j];
                        s += p;
                        mag += @abs(p);
                        sq += p * p;
                    }
                    const e = @abs(got[0][t * rows + r] - s);
                    try testing.expect(e <= 2e-3 * @sqrt(sq) + 1e-30);
                    try testing.expect(@abs(got[1][t * rows + r] - s) <= @as(f64, @floatFromInt(cols)) * 0x1p-24 * mag + 1e-30);
                    e2 += e * e;
                    n2 += sq;
                }
            }
            try testing.expect(@sqrt(e2) <= 5e-4 * @sqrt(n2));
        }
    }
    try testing.expect(gpu_zig.bf80_calls > calls0 or gpu.mod80 == null);
    if (hal.vulkan() and gpu.coop and !gpu_zig.tcf_off) try testing.expect(gpu_zig.tcf_calls > tcf0);
    try testing.expect(!gpu.failed);
}

test "mmDevEach failing part way leaves no int8 copy for the next mmDev to reuse" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    _ = try gpu.func("mm_q8q8"); // (not on Metal yet: it would fail before the case tested)
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x5e1);
    const rnd = prng.random();
    const rows = 256;
    const cols = 64;
    const n = 128; // enough blocks for the GEMM (its int8 copy)
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
    const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    try gpu.uploadQ8(m);
    const gone: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(try a.dupe(u16, raw)) };
    const x = try a.alloc(f32, n * cols);
    var dx: [2]hal.DevPtr = undefined;
    var dy: [2]hal.DevPtr = undefined;
    for (&dx, &dy) |*p, *q| {
        p.* = try gpu.allocF32(n * cols);
        q.* = try gpu.allocF32(n * rows);
    }
    defer for (dx, dy) |p, q| {
        gpu.freeDev(p);
        gpu.freeDev(q);
    };
    for (x) |*v| v.* = rnd.floatNorm(f32);
    try gpu.put(dx[0], x);
    try testing.expectError(error.NotResident, gpu.mmDevEach(&.{ m, gone }, n, dx[0], &.{ dy[0], dy[0] }));
    for (x) |*v| v.* = rnd.floatNorm(f32); // x changes: its int8 copy must be made again
    for (dx) |p| try gpu.put(p, x);
    var got: [2][]f32 = undefined;
    for (&got, dx, dy) |*g, p, q| {
        try gpu.mmDev(m, n, p, q);
        g.* = try a.alloc(f32, n * rows);
        try gpu.get(g.*, q);
    }
    try testing.expectEqualSlices(f32, got[1], got[0]);
}

test "matrices uploaded as a group run as one and match the CPU; ungrouped ones too" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6a1);
    const rnd = prng.random();
    const cols = 512;
    const heights = [_]usize{ 70, 5, 1030 };
    for (0..2) |grouped| {
        var ms: [heights.len]Mat = undefined;
        for (&ms, heights) |*m, rows| {
            const raw = try a.alloc(u16, rows * cols);
            for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
            m.* = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        }
        if (grouped == 1) try gpu.uploadQ8Many(&ms) else for (ms) |m| try gpu.uploadQ8(m);
        const x = try a.alloc(f32, cols);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        var total: usize = 0;
        for (heights) |h| total += h;
        const want = try a.alloc(f32, total);
        var at: usize = 0;
        for (ms) |m| {
            mat.matvec(m, x, want[at..][0..m.rows]);
            at += m.rows;
        }
        var norm: f32 = 0;
        for (want) |v| norm = @max(norm, @abs(v));
        const dx = try gpu.allocF32(cols);
        defer gpu.freeDev(dx);
        const dy = try gpu.allocF32(total);
        defer gpu.freeDev(dy);
        try gpu.put(dx, x);
        try gpu.quantX(dx, cols);
        const l0 = gpu.launches;
        try gpu.mvDevMany(&ms, dx, dy);
        try testing.expectEqual(@as(u64, if (grouped == 1) 1 else heights.len), gpu.launches - l0);
        const got = try a.alloc(f32, total);
        try gpu.get(got, dy);
        for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 0.02 * norm);
        // exact oracle on the GPU's own activation codes (xq/xs made by quantX)
        const sl = gpu.xslot(dx, cols).?;
        const xqb = try a.alloc(f32, cols / 4);
        try gpu.get(xqb, sl.xq);
        const xq: []const i8 = @ptrCast(xqb);
        const xs = try a.alloc(f32, cols / 64);
        try gpu.get(xs, sl.xs);
        var at2: usize = 0;
        for (ms) |m| {
            const wb = try Q8Oracle.weightBytes(a, m);
            const rb = Gpu.q8RowBytes(cols);
            for (0..m.rows) |r| {
                const o = Q8Oracle.dot(wb[r * rb ..][0..rb], xq, xs, cols);
                try expectOracle(got[at2 + r], o.v, cols / 64, o.mag);
            }
            at2 += m.rows;
        }
    }
    try testing.expect(!gpu.failed);
}

test "router and shared scale use one launch and keep the separate projections' bits" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const cols = 64;
    const rows = 256;
    var prng = std.Random.DefaultPrng.init(0x17d);
    const rnd = prng.random();
    var w: [(rows + 1) * cols]u16 = undefined;
    for (&w) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
    const ms: [2]Mat = .{
        .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(w[0 .. rows * cols]) },
        .{ .enc = .bf16, .rows = 1, .cols = cols, .data = std.mem.sliceAsBytes(w[rows * cols ..]) },
    };
    try gpu.uploadMany(&ms);
    const dx = try gpu.allocF32(cols + rows + 1);
    defer gpu.freeDev(dx);
    const dy = dx + cols * 4;
    var x: [cols]f32 = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32);
    try gpu.put(dx, &x);
    try gpu.mvDev(ms[0], dx, dy);
    try gpu.mvDev(ms[1], dx, dy + rows * 4);
    var want: [rows + 1]f32 = undefined;
    try gpu.get(&want, dy);
    const launches = gpu.launches;
    try testing.expect(try gpu.mvDevSmallPair(ms, dx, dy));
    try testing.expectEqual(@as(u64, 1), gpu.launches - launches);
    var got: [rows + 1]f32 = undefined;
    try gpu.get(&got, dy);
    try testing.expectEqualSlices(u32, @ptrCast(&want), @ptrCast(&got));
}

test "the device step's init frees exactly what it made when an allocation fails" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    _ = try offload.upload(gpu, &model, .{ .reserve = 0 });
    try testing.checkAllAllocationFailures(gpa, struct {
        fn f(a: std.mem.Allocator, g: *Gpu, m: *const model_zig.Model) !void {
            const d = try model_zig.devstep.Dev.init(a, g, m);
            d.deinit();
        }
    }.f, .{ gpu, &model });
}

test "the expert cache's init frees exactly what it made when an allocation fails" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    try testing.checkAllAllocationFailures(testing.allocator, struct {
        fn f(a: std.mem.Allocator, g: *Gpu) !void {
            const x = (try xcache.XCache.init(a, g, 2, 4, 128, 128, 4 << 20, 2, .{})).?;
            x.deinit();
        }
    }.f, .{gpu});
}

test "an admitted expert is found only after its fill lands, after the step" {
    const bp3 = @import("../quant/bp3.zig");
    const q4 = @import("../quant/q4.zig");
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const H = 128;
    const I = 128;
    // one slot (an expert is ~25 KB here), two experts
    const x = (try xcache.XCache.init(testing.allocator, gpu, 1, 2, H, I, 30000, 2, .{ .policy = .lru2 })).?;
    defer x.deinit();
    try testing.expectEqual(@as(usize, 1), x.quota);
    var planes: [2 * I / 8 * bp3.tile_bytes]u8 = @splat(0);
    var nib: [H / 8 * q4.tile_bytes]u8 = @splat(0);
    var sc: [2 * I]u16 = @splat(0);
    const gu: bp3.Bp3Matrix = .{ .rows = 2 * I, .cols = H, .n_groups = 1, .n_row_tiles = 2 * I / 8, .planes = &planes, .scales_f16 = &sc, .zeros_f16 = null };
    const dn: q4.Q4Matrix = .{ .rows = H, .cols = I, .n_groups = 1, .n_row_tiles = H / 8, .nibbles = &nib, .scales_f16 = &sc, .zeros_f16 = null };
    const X = @import("bpx.zig").XMat;
    const bp: @import("bpx.zig").Layer = .{ .gu = &.{ X.ofBp3(gu), X.ofBp3(gu) }, .dn = &.{ X.ofQ4(dn), X.ofQ4(dn) } };
    // expert 0 is admitted on its second miss: the slot is taken, nothing is found yet
    try x.missed(0, 0, bp);
    try x.missed(0, 0, bp);
    try testing.expect(x.lookup(0, 0) == null);
    try testing.expectEqual(@as(i32, -2), x.s.owner[0]); // being filled
    try testing.expectEqual(@as(u64, 0), x.s.fills);
    // after the step the fill lands and lookups find it
    try x.flushFills();
    try testing.expectEqual(@as(?u32, 0), x.lookup(0, 0));
    try testing.expectEqual(@as(u64, 1), x.s.fills);
    // expert 1 takes the only slot: expert 0 is gone at once, 1 appears after the flush
    x.beginToken();
    try x.missed(0, 1, bp);
    try x.missed(0, 1, bp);
    try testing.expect(x.lookup(0, 0) == null and x.lookup(0, 1) == null);
    try x.flushFills();
    try testing.expectEqual(@as(?u32, 0), x.lookup(0, 1));
    try testing.expectEqual(@as(u64, 2), x.s.fills);
}

test "a grouped upload that runs out of memory leaves no region behind" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const cols = 64;
    var raw: [2][4 * cols]u16 = @splat(@splat(0x3f80));
    const ms = [2]Mat{
        .{ .enc = .bf16, .rows = 4, .cols = cols, .data = std.mem.sliceAsBytes(&raw[0]) },
        .{ .enc = .bf16, .rows = 4, .cols = cols, .data = std.mem.sliceAsBytes(&raw[1]) },
    };
    // room for one record: the second insert has to grow the list, and that fails
    try gpu.regions.ensureTotalCapacityPrecise(testing.allocator, 1);
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 2, .resize_fail_index = 0 });
    const gpa = gpu.gpa;
    gpu.gpa = failing.allocator();
    const r = gpu.uploadQ8Many(&ms);
    gpu.gpa = gpa;
    try testing.expectError(error.OutOfMemory, r);
    try testing.expect(gpu.find(ms[0]) == null and gpu.regions.items.len == 0);
    try gpu.uploadQ8Many(&ms);
    try testing.expect(gpu.find(ms[1]) != null);
}

test "a graph segment cut short by an error leaves the next step working" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (!hal.Backend.graphsAvailable()) return error.SkipZigTest;
    gpu.graphs_on = true;
    const k = try gpu.func("k_add");
    const y = try gpu.allocF32(4);
    defer gpu.freeDev(y);
    const x = try gpu.allocF32(4);
    defer gpu.freeDev(x);
    try gpu.put(x, &.{ 1, 2, 3, 4 });
    var py = y;
    var px = x;
    var n: u32 = 4;
    var params = [_]?*anyopaque{ &py, &px, &n };
    // a step that fails mid-capture: the next step starts clean
    gpu.stepBegin();
    try gpu.launch(k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
    try testing.expect(gpu.mode == .capturing);
    gpu.stepBegin();
    try testing.expect(gpu.mode == .direct);
    // record segment 0 (y = x), then fail while buffering its replay
    try gpu.launch(k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
    try gpu.segEnd();
    gpu.stepBegin();
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    const gpa = gpu.gpa;
    gpu.gpa = failing.allocator();
    const r = gpu.launch(k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
    gpu.gpa = gpa;
    try testing.expectError(error.OutOfMemory, r);
    try testing.expect(gpu.mode == .direct and gpu.pend.items.len == 0);
    // and the next step replays it (y = 2x)
    gpu.stepBegin();
    try gpu.launch(k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
    var got: [4]f32 = undefined;
    try gpu.get(&got, y);
    try testing.expectEqual(@as(u64, 1), gpu.replays);
    try testing.expectEqualSlices(f32, &.{ 2, 4, 6, 8 }, &got);
}

/// Just what Dev.gdnCore needs, at the real model's shape: 16 key heads and 32 value heads
/// of 128, conv kernel 4; random projections, state and history.
const GdnRig = struct {
    d: model_zig.devstep.Dev,
    gd: model_zig.devstep.GdnDev,
    host: [8][]f32, // s, hist, conv, a_exp, dt_bias, norm, raw for two tokens
    const c = .{ .num_k_heads = 16, .k_head_dim = 128, .num_v_heads = 32, .v_head_dim = 128, .conv_kernel = 4, .rms_norm_eps = 1e-6, .gate_act = .silu };
    const nv = 32;
    const vd = nv * 128;
    const cd = 2 * 16 * 128 + vd;

    fn init(gpu: *Gpu, a: std.mem.Allocator, r: std.Random) !GdnRig {
        const devstep = model_zig.devstep;
        var g: GdnRig = undefined;
        g.host = .{
            try gdnFill(a, r, nv * 128 * 128, 0.05), try gdnFill(a, r, 3 * cd, 1),           try gdnFill(a, r, cd * 4, 0.5),
            try gdnFill(a, r, nv, 0.5),              try gdnFill(a, r, nv, 0.5),             try gdnFill(a, r, 128, 1),
            try gdnFill(a, r, cd + vd + 2 * nv, 1),  try gdnFill(a, r, cd + vd + 2 * nv, 1),
        };
        for (g.host[3]) |*x| x.* = @abs(x.*);
        var p: [7]hal.DevPtr = undefined;
        for (&p, g.host[0..7]) |*x, v| x.* = try gpu.allocF32(v.len);
        g.gd = .{ .s = p[0], .hist = p[1], .conv = p[2], .a_exp = p[3], .dt_bias = p[4], .norm = p[5] };
        for (p[2..6], g.host[2..6]) |x, v| try gpu.put(x, v);
        g.d = undefined;
        g.d.gpu = gpu;
        g.d.k = try devstep.Dev.kernels(gpu);
        g.d.cnt = try gpu.allocF32(64);
        try gpu.put(g.d.cnt, &@as([64]f32, @splat(0)));
        g.d.raw = p[6];
        g.d.z = devstep.Dev.off(p[6], cd);
        g.d.ga = devstep.Dev.off(p[6], cd + vd);
        g.d.gb = devstep.Dev.off(g.d.ga, nv);
        g.d.qkv = try gpu.allocF32(cd);
        g.d.o = try gpu.allocF32(vd);
        return g;
    }

    /// Fresh state and history, then `toks` tokens (the two raw inputs in turn); launches made.
    fn run(g: *GdnRig, toks: usize) !u64 {
        const gpu = g.d.gpu;
        try gpu.put(g.gd.s, g.host[0]);
        try gpu.put(g.gd.hist, g.host[1]);
        const l0 = gpu.launches;
        for (0..toks) |t| {
            try gpu.put(g.d.raw, g.host[6 + t % 2]);
            try g.d.gdnCore(c, g.gd);
        }
        return gpu.launches - l0;
    }
};

/// b's floats within 1e-5 of a's, relative (absolute below 1).
fn expectClose(a: []const f32, b: []const f32) !void {
    for (a, b) |x, y| try testing.expectApproxEqAbs(x, y, 1e-5 * @max(1, @abs(x)));
}

test "decode GDN with conv, head and int8 copy in one launch matches the separate launches" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xc0f5);
    var g = try GdnRig.init(gpu, a, prng.random());
    const devstep = model_zig.devstep;
    defer devstep.no_fuse = false;
    var out: [2][5][]f32 = undefined; // o, s, hist, xq (as bytes), xs
    for (0..2) |w| {
        devstep.no_fuse = w == 0;
        // three tokens: the key heads' history must shift every time (counters reset)
        try testing.expectEqual(@as(u64, if (w == 0) 9 else 3), try g.run(3));
        const sl = gpu.xslot(g.d.o, GdnRig.vd).?;
        for (&out[w], [_]usize{ GdnRig.vd, g.host[0].len, g.host[1].len, GdnRig.vd / 4, GdnRig.vd / 64 }, [_]hal.DevPtr{ g.d.o, g.gd.s, g.gd.hist, sl.xq, sl.xs }) |*o, n, p| {
            o.* = try a.alloc(f32, n);
            try gpu.get(o.*, p);
        }
    }
    for (0..5) |i| if (i != 3) try expectClose(out[0][i], out[1][i]);
    const q0: []const i8 = @ptrCast(out[0][3]);
    const q1: []const i8 = @ptrCast(out[1][3]);
    for (q0, q1) |x, y| try testing.expect(@abs(@as(i32, x) - y) <= 1);
    try expectQ8Bias(q0, q1);
}

/// Just what Dev.addInto and normStreams need at the real model's shape (H 2048, 4 streams).
const AddRig = struct {
    d: model_zig.devstep.Dev,
    host: [6][]f32, // streams, y, shy, scale, inject weights (raw), norm
    norm: hal.DevPtr,
    const c = .{ .hidden_size = 2048, .hc_count = 4, .rms_norm_eps = 1e-6 };
    const H = c.hidden_size;
    const hc = c.hc_count;

    fn init(gpu: *Gpu, a: std.mem.Allocator, r: std.Random) !AddRig {
        var g: AddRig = undefined;
        g.host = .{ try gdnFill(a, r, H * hc, 1), try gdnFill(a, r, H, 1), try gdnFill(a, r, H, 1), try gdnFill(a, r, 1, 1), try gdnFill(a, r, hc, 1), try gdnFill(a, r, H * hc, 1) };
        var p: [6]hal.DevPtr = undefined;
        for (&p, g.host) |*x, v| {
            x.* = try gpu.allocF32(v.len);
            try gpu.put(x.*, v);
        }
        g.d = undefined;
        g.d.gpu = gpu;
        g.d.k = try model_zig.devstep.Dev.kernels(gpu);
        g.d.streams, g.d.y, g.d.shy, g.d.scale, g.d.inj, g.norm = p;
        g.d.normed = try gpu.allocF32(H * hc);
        return g;
    }

    /// From the starting streams, `n` times: addInto then the next pre's norm; launches made.
    fn run(g: *AddRig, moe_end: bool, n: usize) !u64 {
        const gpu = g.d.gpu;
        try gpu.put(g.d.streams, g.host[0]);
        const l0 = gpu.launches;
        for (0..n) |_| {
            if (!try g.d.addInto(c, moe_end, g.norm)) try g.d.normStreams(c, g.norm);
        }
        return gpu.launches - l0;
    }
};

test "a streams update and the next norm in one launch match the separate launches" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xadd5);
    var g = try AddRig.init(gpu, a, prng.random());
    const devstep = model_zig.devstep;
    defer devstep.no_fuse = false;
    const n = AddRig.H * AddRig.hc;
    for ([_]bool{ false, true }) |moe_end| {
        var out: [2][4][]f32 = undefined; // streams, normed, xq (as bytes), xs
        for (0..2) |w| {
            devstep.no_fuse = w == 0;
            try testing.expectEqual(@as(u64, if (w == 0) 4 else 2), try g.run(moe_end, 2));
            const sl = gpu.xslot(g.d.normed, n).?;
            for (&out[w], [_]usize{ n, n, n / 4, n / 64 }, [_]hal.DevPtr{ g.d.streams, g.d.normed, sl.xq, sl.xs }) |*o, len, p| {
                o.* = try a.alloc(f32, len);
                try gpu.get(o.*, p);
            }
        }
        for (0..4) |i| if (i != 2) try expectClose(out[0][i], out[1][i]);
        const q0: []const i8 = @ptrCast(out[0][2]);
        const q1: []const i8 = @ptrCast(out[1][2]);
        for (q0, q1) |x, y| try testing.expect(@abs(@as(i32, x) - y) <= 1);
        try expectQ8Bias(q0, q1);
    }
}

test "k_group_rms_q at group 2048 keeps the loop path's bits by default" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xadd6);
    const H = 2048;
    const xh = try a.alloc(f32, H);
    const wh = try gdnFill(a, prng.random(), H, 1);
    const xp = try gpu.allocF32(H);
    defer gpu.freeDev(xp);
    const wp = try gpu.allocF32(H);
    defer gpu.freeDev(wp);
    try gpu.put(wp, wh);
    const outq = try gpu.allocF32(H);
    defer gpu.freeDev(outq);
    const outr = try gpu.allocF32(H);
    defer gpu.freeDev(outr);
    const sl = (try gpu.slotFor(outq, H)) orelse return error.SkipZigTest;
    var eps: f32 = 1e-6;
    var group: u32 = H;
    var wmod: u32 = 1;
    var ndiff: usize = 0;
    for (0..64) |trial| {
        _ = trial;
        for (xh) |*v| v.* = prng.random().float(f32) * 2 - 1;
        try gpu.put(xp, xh);
        var px = xp;
        var pw = wp;
        var pq = outq;
        var pxq = sl.xq;
        var pxs = sl.xs;
        var fast: u32 = 0;
        var p1 = [_]?*anyopaque{ &px, &pw, &pq, &pxq, &pxs, &group, &eps, &wmod, &fast };
        try gpu.launch(try gpu.func("k_group_rms_q"), .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, &p1);
        var por = outr;
        var p2 = [_]?*anyopaque{ &px, &pw, &por, &group, &eps, &wmod };
        try gpu.launch(try gpu.func("k_group_rms"), .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, &p2);
        try gpu.segEnd();
        const got = try a.alloc(f32, 2 * H);
        defer a.free(got);
        try gpu.get(got[0..H], outq);
        try gpu.get(got[H..], outr);
        for (got[0..H], got[H..]) |x, y| {
            if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) ndiff += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), ndiff);
    try testing.expect(!gpu.failed);
}

test "ZINC_FUSE_BENCH=1: time the fused decode GDN and layer-boundary launches" {
    if (libc.getenv("ZINC_FUSE_BENCH") == null) return error.SkipZigTest;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xbe7c);
    var g = try GdnRig.init(gpu, arena.allocator(), prng.random());
    var b = try AddRig.init(gpu, arena.allocator(), prng.random());
    const devstep = model_zig.devstep;
    defer devstep.no_fuse = false;
    const segs = 40;
    const per = 50; // launches of a sequence per graph segment
    // [plain launches, graphs][gdn, boundary][separate, fused]: us a sequence
    var best: [2][2][2]f64 = @splat(@splat(@splat(1e9)));
    var sink: [1]f32 = undefined;
    const graphs_ok = hal.Backend.graphsAvailable();
    for (0..7) |_| for (0..2) |gr| for (0..2) |w| { // the best of several, in turn (clocks change)
        devstep.no_fuse = w == 0;
        defer gpu.graphs_on = false;
        for (0..2) |which| for (0..3) |pass| { // graphs: rerecorded, recorded, replayed
            gpu.graphs_on = false;
            _ = if (which == 0) try g.run(1) else try b.run(true, 1); // fresh state
            try gpu.get(&sink, g.d.o);
            gpu.graphs_on = gr == 1 and graphs_ok;
            gpu.stepBegin();
            const t0 = Gpu.now();
            for (0..segs) |_| {
                for (0..per) |_| {
                    if (which == 0) try g.d.gdnCore(GdnRig.c, g.gd) else if (!try b.d.addInto(AddRig.c, true, b.norm)) try b.d.normStreams(AddRig.c, b.norm);
                }
                try gpu.segEnd();
            }
            try gpu.get(&sink, g.d.o);
            const us = @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3 / (segs * per);
            if (pass == 2) best[gr][which][w] = @min(best[gr][which][w], us);
        };
    };
    for (0..2) |gr| {
        const how = if (gr == 0) "launched" else "in graphs";
        std.debug.print("decode GDN core (32 v heads x 128), {s}: separate {d:.2} us, fused {d:.2} us\n", .{ how, best[gr][0][0], best[gr][0][1] });
        std.debug.print("streams update + norm (H 2048 x 4), {s}: separate {d:.2} us, fused {d:.2} us\n", .{ how, best[gr][1][0], best[gr][1][1] });
    }
}

const attn_dev = @import("attn_dev.zig");
const Snapshot = @import("snapshot.zig").Snapshot;

/// The attention layers' KV rows, index keys and open groups agree: to the bit in the first
/// (its inputs are the same either way), within rounding after it.
fn expectSameKv(a: *model_zig.State, b: *model_zig.State) !void {
    try testing.expectEqual(a.pos, b.pos);
    var first = true;
    for (a.layers, b.layers) |*la, *lb| {
        const x = &(la.attn orelse continue);
        const y = &lb.attn.?;
        for ([_]*const @TypeOf(x.k){ &x.k, &x.v, &x.groups }, [_]*const @TypeOf(x.k){ &y.k, &y.v, &y.groups }, 0..) |r, s, i| {
            try testing.expectEqual(r.len, s.len);
            for (0..r.len) |t| {
                if (first) {
                    try testing.expectEqualSlices(u8, r.row(t), s.row(t));
                } else if (i < 2) {
                    for (std.mem.bytesAsSlice(u16, r.row(t)), std.mem.bytesAsSlice(u16, s.row(t))) |p, q|
                        try testing.expectApproxEqAbs(safetensors.bf16ToF32(p), safetensors.bf16ToF32(q), 2e-2);
                } else for (std.mem.bytesAsSlice(f32, r.row(t)), std.mem.bytesAsSlice(f32, s.row(t))) |p, q|
                    try testing.expectApproxEqAbs(p, q, 1e-3);
            }
        }
        try testing.expectEqual(x.tail_n, y.tail_n);
        try testing.expectEqualSlices(i64, &x.tail_pos3, &y.tail_pos3);
        if (first) try testing.expectEqualSlices(u32, @ptrCast(x.tail), @ptrCast(y.tail));
        first = false;
    }
}

test "decode with the attention core on the GPU matches the CPU core, past the indexer budget" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    _ = try offload.upload(gpu, &model, .{ .reserve = 0 });
    const dev = try model_zig.devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();
    defer model_zig.devstep.gpu_attn = false;
    const room = attn_dev.min_room;
    defer attn_dev.min_room = room;
    attn_dev.min_room = 8; // the mirror grows a few times

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const toks = parsed.value.object.get("tokens").?.array.items;
    const n = 2 * toks.len; // 86 tokens, the budget is 8
    const V = model.cfg.vocab_size;
    const want = try gpa.alloc(f32, n * V);
    defer gpa.free(want);
    var cpu = try model_zig.State.init(gpa, &model); // the CPU core on the device trunk
    defer cpu.deinit();
    cpu.gpu = gpu;
    try dev.push(&cpu);
    cpu.dev = dev;
    for (0..n) |i| @memcpy(want[i * V ..][0..V], (try model.step(&cpu, @intCast(toks[i % toks.len].integer), true)).?);

    model_zig.devstep.gpu_attn = true;
    var gst = try model_zig.State.init(gpa, &model);
    defer gst.deinit();
    gst.gpu = gpu;
    try dev.push(&gst);
    gst.dev = dev;
    var worst: f32 = 0;
    for (0..n) |i| {
        const b = (try model.step(&gst, @intCast(toks[i % toks.len].integer), true)).?;
        for (want[i * V ..][0..V], b) |x, y| worst = @max(worst, @abs(x - y) / (1 + @abs(x)));
    }
    try testing.expect(dev.ad != null and dev.ad.?.cap > 0); // it ran on the GPU
    std.debug.print("tiny decode, GPU attention core vs CPU core: worst logit error {e:.2}\n", .{worst});
    try testing.expect(worst < 1e-4);
    // norms, rope, BF16 rounding and the index keys are the CPU's to the bit
    try expectSameKv(&cpu, &gst);

    // two steps after the mirror last moved (it grows here once), every segment replays
    attn_dev.min_room = 1024;
    try dev.push(&gst);
    var cap: usize = 0;
    var same: usize = 0;
    var checked: usize = 0;
    var rr = gpu.rerecords;
    for (0..24) |_| {
        _ = try model.step(&gst, 9, false);
        same = if (dev.ad.?.cap == cap) same + 1 else 0;
        cap = dev.ad.?.cap;
        if (same >= 2 and gpu.graphs_on) {
            try testing.expectEqual(rr, gpu.rerecords);
            checked += 1;
        }
        rr = gpu.rerecords;
    }
    if (gpu.graphs_on) try testing.expect(checked >= 8);
    try testing.expect(!gpu.failed);
}

test "GPU attention: snapshots and CPU steps between pushes stay right" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    _ = try offload.upload(gpu, &model, .{ .reserve = 0 });
    const dev = try model_zig.devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();
    defer model_zig.devstep.gpu_attn = false;
    model_zig.devstep.gpu_attn = true;

    var cpu = try model_zig.State.init(gpa, &model);
    defer cpu.deinit();
    var gst = try model_zig.State.init(gpa, &model);
    defer gst.deinit();
    gst.gpu = gpu;
    const V = model.cfg.vocab_size;
    const Run = struct {
        fn gpuSteps(m: *const model_zig.Model, d: anytype, st: *model_zig.State, t0: u32, k: usize, out: ?[]f32) !void {
            try d.push(st);
            st.dev = d;
            for (0..k) |i| {
                const l = (try m.step(st, t0 + @as(u32, @intCast(i)), true)).?;
                if (out) |o| @memcpy(o[i * l.len ..][0..l.len], l);
            }
            st.dev = null;
            try d.pull(st);
        }
    };
    // the CPU prefills, the GPU decodes, the CPU again, then the GPU
    for (0..13) |i| _ = try model.step(&gst, @intCast(20 + i), false);
    try Run.gpuSteps(&model, dev, &gst, 40, 11, null);
    for (0..6) |i| _ = try model.step(&gst, @intCast(60 + i), false);
    try Run.gpuSteps(&model, dev, &gst, 70, 9, null);
    for (0..13) |i| _ = try model.step(&cpu, @intCast(20 + i), false);
    for (0..11) |i| _ = try model.step(&cpu, @intCast(40 + i), false);
    for (0..6) |i| _ = try model.step(&cpu, @intCast(60 + i), false);
    for (0..9) |i| _ = try model.step(&cpu, @intCast(70 + i), false);
    const a = (try model.step(&cpu, 5, true)).?;
    const b = (try model.step(&gst, 5, true)).?;
    for (a, b) |x, y| try testing.expectApproxEqAbs(x, y, 2e-3 * (1 + @abs(x)));

    // a snapshot, decode, restore, the same decode again: the same logits
    var snap = try Snapshot.init(gpa, &gst);
    defer snap.deinit();
    try snap.save(&gst);
    const first = try gpa.alloc(f32, 10 * V);
    defer gpa.free(first);
    const again = try gpa.alloc(f32, 10 * V);
    defer gpa.free(again);
    try Run.gpuSteps(&model, dev, &gst, 90, 10, first);
    try snap.restore(&gst);
    try Run.gpuSteps(&model, dev, &gst, 90, 10, again);
    for (first, again) |x, y| try testing.expectApproxEqAbs(x, y, 1e-5 * (1 + @abs(x)));
    try testing.expect(!gpu.failed);
}

/// Random index keys (a quarter repeat an earlier one, some coarse: ties) and queries.
fn indexerData(r: std.Random, keys: []f32, iq: []f32, D: usize) void {
    for (iq) |*v| v.* = r.floatNorm(f32);
    for (keys) |*v| v.* = r.floatNorm(f32);
    const ng = keys.len / D;
    for (1..ng) |g| switch (r.uintLessThan(u8, 8)) {
        0, 1 => @memcpy(keys[g * D ..][0..D], keys[r.uintLessThan(usize, g) * D ..][0..D]),
        2 => for (keys[g * D ..][0..D]) |*v| {
            v.* = @round(v.*);
        },
        else => {},
    };
}

test "GPU indexer scores and top groups are the CPU's, bit for bit, ties included" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const indexer = @import("indexer.zig");
    const math = @import("math.zig");
    var prng = std.Random.DefaultPrng.init(0xa77);
    const r = prng.random();
    const Case = struct { ih: usize, D: usize, kb: usize, ng: usize };
    for ([_]Case{
        .{ .ih = 4, .D = 128, .kb = 512, .ng = 300 }, // under budget: all of them
        .{ .ih = 4, .D = 128, .kb = 512, .ng = 513 },
        .{ .ih = 4, .D = 128, .kb = 512, .ng = 1531 },
        .{ .ih = 4, .D = 128, .kb = 512, .ng = 6000 },
        .{ .ih = 4, .D = 128, .kb = 512, .ng = 16384 }, // two top-k levels from here
        .{ .ih = 4, .D = 128, .kb = 512, .ng = 70001 }, // a ragged last block
        .{ .ih = 3, .D = 16, .kb = 2, .ng = 41 }, // the tiny model's shape
        .{ .ih = 3, .D = 16, .kb = 2, .ng = 20000 },
    }) |cs| {
        const m: attn_dev.Dims = .{ .nh = 2, .nkv = 1, .hd = 32, .rot = 8, .ih = cs.ih, .D = cs.D, .gsz = 4, .kb = cs.kb, .eps = 1e-6 };
        const a = try attn_dev.AttnDev.init(gpa, gpu, m, 1);
        defer a.deinit();
        try a.reserve((cs.ng + 7) * 4);
        const keys = try gpa.alloc(f32, cs.ng * cs.D);
        defer gpa.free(keys);
        const iq = try gpa.alloc(f32, cs.ih * cs.D);
        defer gpa.free(iq);
        indexerData(r, keys, iq, cs.D);
        const dk = try gpu.allocF32(keys.len);
        defer gpu.freeDev(dk);
        const dq = try gpu.allocF32(iq.len);
        defer gpu.freeDev(dq);
        try gpu.put(dk, keys);
        try gpu.put(dq, iq);
        a.setMeta(cs.ng * 4 + 3); // an open group of 3
        try gpu.put(a.meta, a.host_meta);
        try a.select(dk, dq);
        const k = @min(cs.ng, cs.kb);
        const got = try gpa.alloc(f32, k);
        defer gpa.free(got);
        try gpu.get(got, a.sel);
        const want = try gpa.alloc(u32, k);
        defer gpa.free(want);
        const scores = try gpa.alloc(f32, cs.ng);
        defer gpa.free(scores);
        indexer.scoreGroups(null, iq, indexer.Keys.flat(&keys.ptr, cs.D, cs.ng), cs.ih, cs.D, scores);
        if (cs.ng > cs.kb) {
            const gs = try gpa.alloc(f32, cs.ng);
            defer gpa.free(gs);
            try gpu.get(gs, a.scores);
            try testing.expectEqualSlices(u32, @ptrCast(scores), @ptrCast(gs));
            math.selectTopK(scores, want);
        } else for (want, 0..) |*w, i| {
            w.* = @intCast(i);
        }
        try testing.expectEqualSlices(u32, want, @ptrCast(got));
    }
    try testing.expect(!gpu.failed);
}

test "the GPU attention core at the real shapes: prep to the bit, output within rounding" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    const attn = @import("attn.zig");
    const indexer = @import("indexer.zig");
    const math = @import("math.zig");
    const Rows = @import("../kv/pages.zig").Rows;
    const Config = @import("config.zig").Config;
    const m: attn_dev.Dims = .{ .nh = 16, .nkv = 2, .hd = 256, .rot = 64, .ih = 4, .D = 128, .gsz = 4, .kb = 512, .eps = 1e-6 };
    const qd = m.nh * m.hd;
    const kvd = m.nkv * m.hd;
    const D = m.D;
    const r2 = m.rot / 2;
    var c: Config = undefined;
    c.num_heads = m.nh;
    c.num_kv_heads = m.nkv;
    c.head_dim = m.hd;
    c.idx_group = m.gsz;
    var prng = std.Random.DefaultPrng.init(0x5ea1);
    const r = prng.random();
    // past the budget with an open group of 3, then one that closes a group
    for ([_]usize{ 2103, 2104 }) |n_tok| {
        const pos = n_tok - 1;
        const ng0 = pos / m.gsz; // groups closed before this token
        const a = try attn_dev.AttnDev.init(gpa, gpu, m, 1);
        defer a.deinit();
        try a.reserve(n_tok + 8 * m.gsz);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const ar = arena.allocator();
        const norms = try ar.alloc(f32, 2 * m.hd + 2 * D);
        for (norms) |*v| v.* = 1 + 0.2 * r.floatNorm(f32);
        const proj = try ar.alloc(f32, 2 * qd + 2 * kvd + (m.ih + 1) * D);
        for (proj) |*v| v.* = r.floatNorm(f32);
        const keys = try ar.alloc(f32, (ng0 + 1) * D);
        const iq0 = try ar.alloc(f32, m.ih * D);
        indexerData(r, keys[0 .. ng0 * D], iq0, D);
        const tail = try ar.alloc(f32, D);
        for (tail) |*v| v.* = r.floatNorm(f32);
        const kv = try ar.alloc(u16, 2 * n_tok * kvd); // K rows, then V rows
        for (kv) |*v| v.* = safetensors.f32ToBf16(r.floatNorm(f32));
        for (a.host_meta[4..]) |*v| v.* = @cos(r.float(f32) * 6); // stands in for cos and sin
        a.setMeta(n_tok);
        // the device layer: K, V, keys and open group as the host has them
        const x: attn_dev.Layer = .{
            .k = try hal.Backend.alloc(a.cap * kvd * 2),
            .v = try hal.Backend.alloc(a.cap * kvd * 2),
            .g = try gpu.allocF32(a.cap / m.gsz * D),
            .tail = try gpu.allocF32(D),
            .norms = try gpu.allocF32(norms.len),
        };
        a.layers[0] = x; // freed with a
        try hal.Backend.upload(x.k, std.mem.sliceAsBytes(kv[0 .. pos * kvd]), gpu.stream);
        try hal.Backend.upload(x.v, std.mem.sliceAsBytes(kv[n_tok * kvd ..][0 .. pos * kvd]), gpu.stream);
        try gpu.put(x.g, keys[0 .. ng0 * D]);
        try gpu.put(x.tail, tail);
        try gpu.put(x.norms, norms);
        try gpu.put(a.meta, a.host_meta);
        const dp = try gpu.allocF32(proj.len);
        defer gpu.freeDev(dp);
        try gpu.put(dp, proj);
        const dout = try gpu.allocF32(qd);
        defer gpu.freeDev(dout);
        try a.layer(0, dp, dout);

        // attn.prep on the host
        const cs = a.host_meta[4..][0..r2];
        const sn = a.host_meta[4 + r2 ..][0..r2];
        const q = try ar.alloc(f32, qd);
        for (0..m.nh) |h| {
            const qh = q[h * m.hd ..][0..m.hd];
            @memcpy(qh, proj[h * 2 * m.hd ..][0..m.hd]);
            math.rmsNorm(qh, norms[0..m.hd], m.eps);
            math.rotate(qh[0..m.rot], cs, sn);
        }
        for (0..m.nkv) |h| {
            const kh = proj[2 * qd + h * m.hd ..][0..m.hd];
            math.rmsNorm(kh, norms[m.hd..][0..m.hd], m.eps);
            math.rotate(kh[0..m.rot], cs, sn);
            for (0..m.hd) |i| {
                kv[pos * kvd + h * m.hd + i] = safetensors.f32ToBf16(kh[i]);
                kv[(n_tok + pos) * kvd + h * m.hd + i] = safetensors.f32ToBf16(proj[2 * qd + kvd + h * m.hd + i]);
            }
        }
        const iq = proj[2 * qd + 2 * kvd ..][0 .. m.ih * D];
        for (0..m.ih) |h| {
            math.rmsNorm(iq[h * D ..][0..D], norms[2 * m.hd ..][0..D], m.eps);
            math.rotate(iq[h * D ..][0..m.rot], cs, sn);
        }
        for (tail, proj[2 * qd + 2 * kvd + m.ih * D ..][0..D]) |*t, v| t.* += v;
        const ng = n_tok / m.gsz;
        if (ng > ng0) {
            for (tail) |*t| t.* *= 1.0 / @as(f32, @floatFromInt(m.gsz));
            math.rmsNorm(tail, norms[2 * m.hd + D ..][0..D], m.eps);
            math.rotate(tail[0..m.rot], a.host_meta[4 + 2 * r2 ..][0..r2], a.host_meta[4 + 3 * r2 ..][0..r2]);
            @memcpy(keys[ng0 * D ..][0..D], tail);
            @memset(tail, 0);
        }
        // the device's rows, index queries, keys and open group are the same bits
        const got = try ar.alloc(f32, @max(kvd, ng * D));
        for ([_]hal.DevPtr{ x.k, x.v }, [_]usize{ pos, n_tok + pos }) |d, row| {
            try gpu.get(got[0 .. kvd / 2], d + pos * kvd * 2);
            try testing.expectEqualSlices(u16, kv[row * kvd ..][0..kvd], std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(got[0 .. kvd / 2])));
        }
        try gpu.get(got[0 .. m.ih * D], dp + 4 * (2 * qd + 2 * kvd));
        try testing.expectEqualSlices(u32, @ptrCast(iq), @ptrCast(got[0 .. m.ih * D]));
        try gpu.get(got[0 .. ng * D], x.g);
        try testing.expectEqualSlices(u32, @ptrCast(keys[0 .. ng * D]), @ptrCast(got[0 .. ng * D]));
        try gpu.get(got[0..D], x.tail);
        try testing.expectEqualSlices(u32, @ptrCast(tail), @ptrCast(got[0..D]));

        // the selection and the gated attention
        const scores = try ar.alloc(f32, ng);
        indexer.scoreGroups(null, iq, indexer.Keys.flat(&keys.ptr, D, ng), m.ih, D, scores);
        const sel = try ar.alloc(u32, m.kb);
        math.selectTopK(scores, sel);
        const gsel = try ar.alloc(f32, m.kb);
        try gpu.get(gsel, a.sel);
        try testing.expectEqualSlices(u32, sel, @ptrCast(gsel));
        var kr: Rows = .init(kvd * 2);
        defer kr.deinit(gpa);
        var vr: Rows = .init(kvd * 2);
        defer vr.deinit(gpa);
        for (0..n_tok) |t| {
            @memcpy(try kr.put(gpa, t), std.mem.sliceAsBytes(kv[t * kvd ..][0..kvd]));
            @memcpy(try vr.put(gpa, t), std.mem.sliceAsBytes(kv[(n_tok + t) * kvd ..][0..kvd]));
        }
        const ts = ng * m.gsz;
        const n_vis = m.kb * m.gsz + n_tok - ts;
        const w = try ar.alloc(f32, m.nh * n_vis);
        const want = try ar.alloc(f32, qd);
        attn.attend(attn.Paged(u16, .bf16), .of(&kr, &vr, m.nkv, m.hd), &c, null, sel, n_tok, ts, q, w, n_vis, want);
        for (0..m.nh) |h| for (0..m.hd) |i| {
            want[h * m.hd + i] *= math.sigmoid(proj[h * 2 * m.hd + m.hd + i]);
        };
        const out = try ar.alloc(f32, qd);
        try gpu.get(out, dout);
        for (want, out) |p, o| try testing.expectApproxEqAbs(p, o, 1e-4 * (1 + @abs(p)));

        defer gpu.dropSlots();
        try gpu.quantX(dout, qd);
        const sl = gpu.xslot(dout, qd).?;
        const codes = try ar.alloc(f32, qd / 4);
        const scales = try ar.alloc(f32, qd / 64);
        try gpu.get(codes, sl.xq);
        try gpu.get(scales, sl.xs);
        const launches = gpu.launches;
        try a.attendWithQuant(x.k, x.v, dp, dout, true);
        try testing.expectEqual(@as(u64, 2), gpu.launches - launches);
        try gpu.get(got[0..qd], dout);
        try testing.expectEqualSlices(u32, @ptrCast(out), @ptrCast(got[0..qd]));
        try gpu.get(got[0..codes.len], sl.xq);
        try testing.expectEqualSlices(u32, @ptrCast(codes), @ptrCast(got[0..codes.len]));
        try gpu.get(got[0..scales.len], sl.xs);
        try testing.expectEqualSlices(u32, @ptrCast(scales), @ptrCast(got[0..scales.len]));
    }
    try testing.expect(!gpu.failed);
}

test "ZINC_ATTN_BENCH=1: time a decode attention core at 4K and 32K tokens, GPU and CPU" {
    if (libc.getenv("ZINC_ATTN_BENCH") == null) return error.SkipZigTest;
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const attn = @import("attn.zig");
    const indexer = @import("indexer.zig");
    const math = @import("math.zig");
    const Rows = @import("../kv/pages.zig").Rows;
    const Config = @import("config.zig").Config;
    const pool = try @import("pool.zig").Pool.create(gpa, std.testing.io, 8);
    defer pool.destroy();
    // the real model's shape (16 query heads assumed)
    const m: attn_dev.Dims = .{ .nh = 16, .nkv = 2, .hd = 256, .rot = 64, .ih = 4, .D = 128, .gsz = 4, .kb = 512, .eps = 1e-6 };
    var c: Config = undefined;
    c.num_heads = m.nh;
    c.num_kv_heads = m.nkv;
    c.head_dim = m.hd;
    c.idx_group = m.gsz;
    var prng = std.Random.DefaultPrng.init(0xbe);
    const r = prng.random();
    for ([_]usize{ 4096, 32768 }) |n| {
        const ng = n / m.gsz;
        const kvd = m.nkv * m.hd;
        const a = try attn_dev.AttnDev.init(gpa, gpu, m, 1);
        defer a.deinit();
        try a.reserve(n + 8 * m.gsz);
        const keys = try gpa.alloc(f32, ng * m.D);
        defer gpa.free(keys);
        const proj = try gpa.alloc(f32, 2 * m.nh * m.hd + 2 * kvd + (m.ih + 1) * m.D);
        defer gpa.free(proj);
        indexerData(r, keys, proj, m.D);
        var kr: Rows = .init(kvd * 2);
        defer kr.deinit(gpa);
        var gr: Rows = .init(m.D * 4);
        defer gr.deinit(gpa);
        const kb16 = try gpa.alloc(u16, n * kvd);
        defer gpa.free(kb16);
        for (kb16) |*b| b.* = safetensors.f32ToBf16(r.floatNorm(f32));
        for (0..n) |t| @memcpy(try kr.put(gpa, t), std.mem.sliceAsBytes(kb16[t * kvd ..][0..kvd]));
        for (0..ng) |g| @memcpy(try gr.put(gpa, g), std.mem.sliceAsBytes(keys[g * m.D ..][0..m.D]));
        // device copies (K stands in for V too)
        const dkv = try hal.Backend.alloc(n * kvd * 2);
        defer hal.Backend.free(dkv);
        try hal.Backend.upload(dkv, std.mem.sliceAsBytes(kb16), gpu.stream);
        const dg = try gpu.allocF32(keys.len);
        defer gpu.freeDev(dg);
        try gpu.put(dg, keys);
        const dp = try gpu.allocF32(proj.len);
        defer gpu.freeDev(dp);
        try gpu.put(dp, proj);
        const out = try gpu.allocF32(m.nh * m.hd);
        defer gpu.freeDev(out);
        try gpu.put(a.q, proj[0 .. m.nh * m.hd]);
        a.setMeta(n);
        try gpu.put(a.meta, a.host_meta);
        const iq = dp + 4 * (2 * m.nh * m.hd + 2 * kvd);
        const reps = 200;
        var one: [1]f32 = undefined;
        var g_ms: [3]f64 = @splat(1e9); // both, select, attend
        for (0..3) |_| for (0..3) |part| {
            const t0 = Gpu.now();
            for (0..reps) |_| {
                if (part != 2) try a.select(dg, iq);
                if (part != 1) try a.attend(dkv, dkv, dp, out);
            }
            try gpu.get(&one, out);
            g_ms[part] = @min(g_ms[part], @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6 / reps);
        };
        const scores = try gpa.alloc(f32, ng);
        defer gpa.free(scores);
        const sel = try gpa.alloc(u32, m.kb);
        defer gpa.free(sel);
        const n_vis = m.kb * m.gsz;
        const w = try gpa.alloc(f32, m.nh * n_vis);
        defer gpa.free(w);
        var ao: [16 * 256]f32 = undefined;
        var c_ms: f64 = 1e9;
        for (0..3) |_| {
            const t0 = Gpu.now();
            for (0..20) |_| {
                indexer.scoreGroups(pool, proj[2 * m.nh * m.hd + 2 * kvd ..][0 .. m.ih * m.D], .of(&gr, m.D), m.ih, m.D, scores);
                math.selectTopK(scores, sel);
                attn.attend(attn.Paged(u16, .bf16), .of(&kr, &kr, m.nkv, m.hd), &c, pool, sel, n, n, proj[0 .. m.nh * m.hd], w, n_vis, &ao);
            }
            c_ms = @min(c_ms, @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6 / 20);
        }
        std.debug.print("attention core, {d} tokens: GPU {d:.3} ms (select {d:.3}, attend {d:.3}), CPU (8 threads) {d:.3} ms a layer\n", .{ n, g_ms[0], g_ms[1], g_ms[2], c_ms });
    }
}

test "a dropped matrix is forgotten: a new one at its address goes up afresh" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const a = testing.allocator;
    const raw = try a.alloc(u16, 64 * 64);
    defer a.free(raw);
    @memset(raw, 0x3f80); // 1.0
    const m: Mat = .{ .enc = .bf16, .rows = 64, .cols = 64, .data = std.mem.sliceAsBytes(raw) };
    try gpu.upload(m);
    try testing.expect(gpu.find(m) != null);
    gpu.drop(m);
    try testing.expect(gpu.find(m) == null);
    // the same bytes with other values, as a later allocation at that address would be
    @memset(raw, 0x4000); // 2.0
    try gpu.upload(m);
    var x: [64]f32 = @splat(1);
    var y: [64]f32 = undefined;
    try testing.expect(gpu.matvec(m, &x, &y));
    try testing.expectEqual(@as(f32, 128), y[0]);
}

test "prefill routes on the GPU only up to 32 experts a token (ad_route's room)" {
    const pd = @import("prefill_dev.zig");
    try testing.expect(pd.gpuRoutes(32) and !pd.gpuRoutes(33));
}

test "k_route_rows: every row's table and weights are the bytes n k_route launches write" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (hal.metal) return error.SkipZigTest; // k_route_rows has no Metal twin yet
    const max_n = 8;
    const E = 256;
    const k = 8;
    var prng = std.Random.DefaultPrng.init(0x51);
    const r = prng.random();
    const a = testing.allocator;
    const l = try a.alloc(f32, max_n * E);
    defer a.free(l);
    for (l, 0..) |*v, i| v.* = switch (i / E) {
        1 => 0.25, // a row of all-equal values
        2 => @floatFromInt((i % E) % 7), // many exact ties
        else => r.floatNorm(f32) * 2,
    };
    l[3 * E + 5] = l[3 * E + 11]; // an exact tie in a random row
    const dl = try gpu.allocF32(max_n * E);
    defer gpu.freeDev(dl);
    try gpu.put(dl, l);
    // one row's worth a launch into these, n rows at once into those
    const tab1 = try gpu.allocF32(max_n * (1 + k));
    defer gpu.freeDev(tab1);
    const w1 = try gpu.allocF32(max_n * k);
    defer gpu.freeDev(w1);
    const tab2 = try gpu.allocF32(max_n * (1 + k));
    defer gpu.freeDev(tab2);
    const w2 = try gpu.allocF32(max_n * k);
    defer gpu.freeDev(w2);
    const got1 = try a.alloc(f32, max_n * (1 + k));
    defer a.free(got1);
    const got2 = try a.alloc(f32, max_n * (1 + k));
    defer a.free(got2);
    const gw1 = try a.alloc(f32, max_n * k);
    defer a.free(gw1);
    const gw2 = try a.alloc(f32, max_n * k);
    defer a.free(gw2);
    for ([_]bool{ true, false }) |norm| {
        for (1..max_n + 1) |n| {
            for (0..n) |row| { // the old path: n launches, each at its row's place
                var pl = dl + row * E * 4;
                var Eu: u32 = E;
                var ku: u32 = k;
                var nu: u32 = @intFromBool(norm);
                var pt = tab1 + row * (1 + k) * 4;
                var pw = w1 + row * k * 4;
                var p = [_]?*anyopaque{ &pl, &Eu, &ku, &nu, &pt, &pw };
                try gpu.launch(try gpu.func("k_route"), .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &p);
            }
            var pl = dl;
            var Eu: u32 = E;
            var ku: u32 = k;
            var nu: u32 = @intFromBool(norm);
            var pt = tab2;
            var pw = w2;
            var p = [_]?*anyopaque{ &pl, &Eu, &ku, &nu, &pt, &pw };
            try gpu.launch(try gpu.func("k_route_rows"), .{ @intCast(n), 1, 1 }, .{ 32, 1, 1 }, 0, &p);
            try gpu.get(got1, tab1);
            try gpu.get(got2, tab2);
            try gpu.get(gw1, w1);
            try gpu.get(gw2, w2);
            try testing.expectEqualSlices(u32, @ptrCast(got1[0 .. n * (1 + k)]), @ptrCast(got2[0 .. n * (1 + k)]));
            try testing.expectEqualSlices(u32, @ptrCast(gw1[0 .. n * k]), @ptrCast(gw2[0 .. n * k]));
        }
    }
    try testing.expect(!gpu.failed);
}

test "k_route_n: moe.route's experts and weights for every token, bit for bit" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const moe = @import("moe.zig");
    const n = 300;
    const E = 256;
    const k = 8;
    var prng = std.Random.DefaultPrng.init(0x40);
    const r = prng.random();
    const a = testing.allocator;
    const l = try a.alloc(f32, n * E);
    defer a.free(l);
    for (l, 0..) |*v, i| v.* = if (i % 97 == 3) 0.5 else r.floatNorm(f32) * 2; // some ties
    const got = try a.alloc(f32, 2 * n * k);
    defer a.free(got);
    const dl = try gpu.allocF32(n * E);
    defer gpu.freeDev(dl);
    const dsw = try gpu.allocF32(2 * n * k);
    defer gpu.freeDev(dsw);
    try gpu.put(dl, l);
    for ([_]bool{ true, false }) |norm| {
        var c: @import("config.zig").Config = undefined;
        c.norm_topk_prob = norm;
        var pl = dl;
        var Eu: u32 = E;
        var ku: u32 = k;
        var nu: u32 = @intFromBool(norm);
        var ps = dsw;
        var pw = dsw + 4 * n * k;
        var p = [_]?*anyopaque{ &pl, &Eu, &ku, &nu, &ps, &pw };
        try gpu.launch(try gpu.func("k_route_n"), .{ n, 1, 1 }, .{ 32, 1, 1 }, 0, &p);
        try gpu.get(got, dsw);
        for (0..n) |t| {
            var sel: [k]u32 = undefined;
            var w: [k]f32 = undefined;
            moe.route(&c, l[t * E ..][0..E], &sel, &w);
            try testing.expectEqualSlices(u32, &sel, @ptrCast(got[t * k ..][0..k]));
            try testing.expectEqualSlices(f32, &w, got[n * k + t * k ..][0..k]);
        }
    }
    try testing.expect(!gpu.failed);
}

test "k_route_t: a round's rows routed into runOn's tables, moe.route's choice bit for bit" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (hal.vulkan()) return error.SkipZigTest; // (CUDA only)
    const moe = @import("moe.zig");
    const n = 16;
    const E = 256;
    const k = 8;
    const ts = 9; // [count | slots]: 1 + xcache.max_hits
    var prng = std.Random.DefaultPrng.init(0x41);
    const r = prng.random();
    var l: [n * E]f32 = undefined;
    for (&l, 0..) |*v, i| v.* = if (i % 97 == 3) 0.5 else r.floatNorm(f32) * 2;
    var got: [n * ts + n * k]f32 = undefined;
    const dl = try gpu.allocF32(n * E);
    defer gpu.freeDev(dl);
    const dt = try gpu.allocF32(got.len);
    defer gpu.freeDev(dt);
    try gpu.put(dl, &l);
    for ([_]bool{ true, false }) |norm| {
        var c: @import("config.zig").Config = undefined;
        c.norm_topk_prob = norm;
        var pl = dl;
        var Eu: u32 = E;
        var ku: u32 = k;
        var nu: u32 = @intFromBool(norm);
        var pt = dt;
        var pw = dt + 4 * n * ts;
        var tsu: u32 = ts;
        var wsu: u32 = k;
        var p = [_]?*anyopaque{ &pl, &Eu, &ku, &nu, &pt, &pw, &tsu, &wsu };
        try gpu.launch(try gpu.func("k_route_t"), .{ n, 1, 1 }, .{ 32, 1, 1 }, 0, &p);
        try gpu.get(&got, dt);
        const tab: []const u32 = @ptrCast(got[0 .. n * ts]);
        for (0..n) |t| {
            var sel: [k]u32 = undefined;
            var w: [k]f32 = undefined;
            moe.route(&c, l[t * E ..][0..E], &sel, &w);
            try testing.expectEqual(@as(u32, k), tab[t * ts]);
            try testing.expectEqualSlices(u32, &sel, tab[t * ts + 1 ..][0..k]);
            try testing.expectEqualSlices(f32, &w, got[n * ts + t * k ..][0..k]);
        }
    }
    try testing.expect(!gpu.failed);
}

test "ktune: deinit after tuning with no cache file (cold HOME) is clean" {
    // `zn tune` on a fresh machine: ktLoad finds no file, kt_arena stays
    // uninitialised, and deinit must not tear it down (rc 134 in the field).
    if (hal.vulkan() or hal.metal or hal.hip) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const home = try std.fmt.bufPrint(&buf, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    var home0: [std.Io.Dir.max_path_bytes]u8 = undefined;
    @memcpy(home0[0..home.len], home);
    home0[home.len] = 0;
    const prev = libc.getenv("HOME");
    const prev_dup: ?[]u8 = if (prev) |p| blk: {
        const src = std.mem.span(p);
        const s = try testing.allocator.alloc(u8, src.len + 1);
        @memcpy(s[0..src.len], src);
        s[src.len] = 0;
        break :blk s;
    } else null;
    defer if (prev_dup) |p| testing.allocator.free(p);
    defer {
        if (prev_dup) |p| _ = setenv("HOME", p.ptr[0 .. p.len - 1 :0], 1) else _ = unsetenv("HOME");
    }
    _ = setenv("HOME", home0[0..home.len :0], 1);
    _ = unsetenv("ZINC_TUNE");
    const gpu = try gpuOrSkip();
    gpu.act8 = true;
    const mem = @import("../mem/mem.zig");
    const un0 = mem.vram.getPtrConst(.untagged).taken.load(.monotonic);
    const sc0 = mem.vram.getPtrConst(.scratch).taken.load(.monotonic);
    _ = try gpu.ktTuneAll(&descr.qwen4_35b_a3b);
    try testing.expect(gpu.kt_file.entries.len > 0);
    // the ledger: the trials' buffers are scratch, none untagged
    try testing.expectEqual(un0, mem.vram.getPtrConst(.untagged).taken.load(.monotonic));
    try testing.expect(mem.vram.getPtrConst(.scratch).taken.load(.monotonic) > sc0);
    gpu.deinit(); // (the crash site: kt_arena was never initialised)
}

test "ktune: the tuner picks among real variants; picks match the reference bit for bit" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip) return error.SkipZigTest;
    gpu.act8 = true;
    gpu.spec.model = &descr.qwen4_35b_a3b;
    defer gpu.dropSlots();
    const picked = try gpu.ktTuneAll(&descr.qwen4_35b_a3b);
    try testing.expect(gpu.kt_file.entries.len > 0); // it timed and recorded picks
    _ = picked;
    // every picked shape still computes bit for bit what the generic kernel gives
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x177);
    const rnd = prng.random();
    for (gpu.kt_file.entries) |e| {
        if (!std.mem.eql(u8, e.kind, "mv")) continue;
        const rows: usize = e.rows;
        const cols: usize = e.cols;
        const raw = try a.alloc(u16, rows * cols);
        for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32) * 0.1);
        const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        try gpu.uploadQ8(m);
        defer gpu.drop(m);
        const xh = try a.alloc(f32, cols);
        for (xh) |*v| v.* = rnd.floatNorm(f32);
        const dx = try gpu.allocF32(cols);
        defer gpu.freeDev(dx);
        const dy = try gpu.allocF32(rows);
        defer gpu.freeDev(dy);
        try gpu.put(dx, xh);
        try gpu.quantX(dx, cols);
        const want = try a.alloc(f32, rows);
        const got = try a.alloc(f32, rows);
        gpu.spec.off = true;
        try gpu.mvDev(m, dx, dy);
        try gpu.get(want, dy);
        gpu.spec.off = false;
        gpu.spec.tuned.clearRetainingCapacity();
        gpu.spec.max_rw = 4; // the cached pick must win over the heuristic cap
        try gpu.mvDev(m, dx, dy);
        try gpu.get(got, dy);
        for (want, got) |w, g| try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    }
    try testing.expect(!gpu.failed);
}

test "mvDev without an int8 slot under a tuned RW pick computes the generic result" {
    // Regression (bench round/step rounds fault): mvHit's tuned-RW branch launched the
    // 5-param mvs_q8q8 kernel with 4 float-x params when no xslot existed. Drop the
    // slots and force a pick: must either take the generic path or a correct launch.
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip) return error.SkipZigTest;
    gpu.act8 = true;
    gpu.spec.model = &descr.qwen4_35b_a3b;
    gpu.dropSlots();
    gpu.ktEnable();
    gpu.kt_done.clearRetainingCapacity();
    // Seed the cache with an RW=2 pick for this shape (the tuner may or may not pick
    // it live; the bug is in the branch that consumes it, not the tuner's taste).
    const seeded = try testing.allocator.alloc(ktune.Entry, gpu.kt_file.entries.len + 1);
    defer testing.allocator.free(seeded);
    @memcpy(seeded[0 .. seeded.len - 1], gpu.kt_file.entries);
    seeded[seeded.len - 1] = .{ .kind = "mv", .fmt = "q8q8", .rows = 12352, .cols = 2048, .choice = 2, .ns_per = 1 };
    const keep_entries = gpu.kt_file.entries;
    gpu.kt_file.entries = seeded;
    defer gpu.kt_file.entries = keep_entries;
    const rows: usize = 12352;
    const cols: usize = 2048;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xbeef);
    const rnd = prng.random();
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32) * 0.1);
    const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    try gpu.uploadQ8(m);
    defer gpu.drop(m);
    const xh = try a.alloc(f32, cols);
    for (xh) |*v| v.* = rnd.floatNorm(f32);
    const dx = try gpu.allocF32(cols);
    defer gpu.freeDev(dx);
    const dy = try gpu.allocF32(rows);
    defer gpu.freeDev(dy);
    try gpu.put(dx, xh);
    // reference: generic kernels (spec and tune off), no slot
    gpu.spec.off = true;
    gpu.kt_off = true;
    gpu.dropSlots();
    try gpu.mvDev(m, dx, dy);
    const want = try a.alloc(f32, rows);
    try gpu.get(want, dy);
    // tuned pick live, still no slot. With no xslot, mvHit must take the generic
    // float-x kernel; the tune cache above holds an RW=2 pick for this shape.
    gpu.spec.off = false;
    gpu.kt_off = false;
    gpu.spec.max_rw = 4;
    gpu.graphs_on = hal.Backend.graphsAvailable(); // as devstep runs: the mis-launch faults in a capture
    defer gpu.segAbort();
    defer gpu.graphs_on = false;
    gpu.dropSlots();
    gpu.dropSlots();
    gpu.stepBegin();
    try gpu.mvDev(m, dx, dy);
    try gpu.segEnd();
    try gpu.mvDev(m, dx, dy); // a second segment, replayed: the recorded launch runs again
    try gpu.segEnd();
    const got = try a.alloc(f32, rows);
    try gpu.get(got, dy);
    for (want, got) |w, g| try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    try testing.expect(!gpu.failed);
}

test "hal.DevInfo peak bandwidth is memory clock x bus width, double data rate" {
    // 3070 Ti: 9501 MHz effective x 256 bit = 608 GB/s (GDDR6 is double data rate:
    // the reported clock is the effective rate, so peak = clock_khz * bus_bits / 8e6).
    var info: hal.DevInfo = std.mem.zeroes(hal.DevInfo);
    info.mem_clock_khz = 9_501_000;
    info.mem_bus_bits = 256;
    try testing.expectEqual(@as(f64, 608.064), info.peakGbs().?);
    info.mem_clock_khz = 0;
    try testing.expect(info.peakGbs() == null);
    info.mem_clock_khz = 9_501_000;
    info.mem_bus_bits = 0;
    try testing.expect(info.peakGbs() == null);
}

test "autotune inside an open graph segment does not sync the capturing stream" {
    // A first-use shape's tune syncs the stream; inside a capture that invalidates it
    // (900/901) and the whole step fails. Tuning must defer: no sync, no pick.
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip) return error.SkipZigTest;
    gpu.act8 = true;
    gpu.spec.model = &descr.qwen4_35b_a3b;
    gpu.ktEnable();
    gpu.kt_done.clearRetainingCapacity();
    if (!hal.Backend.graphsAvailable()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x177);
    const rnd = prng.random();
    // a shape with no cached pick on this machine (any cached pick returns early)
    const rows: usize = 4096;
    const cols: usize = 2048;
    const keep_entries = gpu.kt_file.entries;
    gpu.kt_file.entries = &.{};
    defer gpu.kt_file.entries = keep_entries;
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32) * 0.1);
    const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    try gpu.uploadQ8(m);
    defer gpu.drop(m);
    const hit = gpu_zig.Gpu.Hit{ .dev = gpu.find(m).?, .q8 = true, .gl = 6 };
    gpu.graphs_on = true;
    defer gpu.graphs_on = false;
    defer gpu.segAbort();
    gpu.stepBegin();
    const k = try gpu.func("k_add");
    const y = try gpu.allocF32(4);
    defer gpu.freeDev(y);
    var py = y;
    var px = y;
    var n: u32 = 4;
    var params = [_]?*anyopaque{ &py, &px, &n };
    try gpu.launch(k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
    try testing.expectEqual(@as(@TypeOf(gpu.mode), .capturing), gpu.mode);
    // inside the capture: the pick must come back empty without touching the stream
    try testing.expect(gpu.ktMvPick(hit, .bf16, rows, cols, y) == null);
    try testing.expectEqual(@as(@TypeOf(gpu.mode), .capturing), gpu.mode);
    try gpu.segEnd();
    try testing.expect(!gpu.failed);
}

test "Vulkan graph replay after its buffer is freed does not run" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (!hal.vulkan() or !hal.Backend.graphsAvailable()) return error.SkipZigTest;
    gpu.graphs_on = true;
    defer gpu.graphs_on = false;
    const k = try gpu.func("k_add");
    const x = try gpu.allocF32(4);
    defer gpu.freeDev(x);
    try gpu.put(x, &.{ 1, 2, 3, 4 });
    const y = try gpu.allocF32(4);
    var py = y;
    var px = x;
    var n: u32 = 4;
    var params = [_]?*anyopaque{ &py, &px, &n };
    gpu.stepBegin();
    try gpu.launch(k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
    try gpu.segEnd(); // segment 0 captured: y += x
    var got: [4]f32 = undefined;
    try gpu.get(&got, y);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, &got);
    // A buffer free drops every recorded graph (its address may be recycled), so
    // the next step re-records instead of replaying. Never relaunch with a freed
    // pointer: even the fresh capture would fault the device (observed: the
    // wait after it timed out x3 and the device was lost for the next test).
    const z = try gpu.allocF32(4);
    gpu.freeDev(z); // unrelated free: still drops the graph that baked y's address
    gpu.stepBegin();
    try gpu.launch(k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
    try gpu.segEnd();
    try std.testing.expect(gpu.replays == 0);
    try gpu.get(&got, y);
    try std.testing.expectEqualSlices(f32, &.{ 2, 4, 6, 8 }, &got); // re-recorded, ran on y
    gpu.freeDev(y); // the segment referencing a freed buffer is gone, not replayable
    try std.testing.expect(gpu.segs.items.len == 0);
}

test "a refused scratch grow is logged once and keeps the old scratch working" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xbeef);
    const rnd = prng.random();
    // one resident matrix; matvecs drive reserve() through runMany
    const rows: usize = 64;
    const cols: usize = 64;
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
    const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    try gpu.upload(m);
    defer gpu.drop(m);
    const x = try a.alloc(f32, cols);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const want = try a.alloc(f32, rows);
    const got = try a.alloc(f32, rows);
    mat.matvec(m, x, want);
    try testing.expect(gpu.matvec(m, x, got));
    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4 * @max(1.0, @abs(w)));
    try testing.expect(gpu.cap > 0);
    // Refuse the next grow: a bigger x (cols 128) needs reserve beyond cap. The
    // old cap-sized scratch must survive (alloc-before-free) and the failure be
    // logged once per site; the CPU path then still serves via matvecs=false.
    const m2raw = try a.alloc(u16, rows * 128);
    for (m2raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
    const m2: Mat = .{ .enc = .bf16, .rows = rows, .cols = 128, .data = std.mem.sliceAsBytes(m2raw) };
    try gpu.upload(m2);
    defer gpu.drop(m2);
    const x2 = try a.alloc(f32, 128);
    for (x2) |*v| v.* = rnd.floatNorm(f32);
    const got2 = try a.alloc(f32, rows);
    const before = hal.growFails("gpu.reserve").n;
    const saved = hal.refuse_above;
    defer hal.refuse_above = saved;
    hal.refuse_above = 256; // refuse the 512-byte grow (the old 256-byte scratch fits)
    const ok = gpu.matvec(m2, x2, got2);
    hal.refuse_above = saved;
    try testing.expect(!ok); // fell back for this matrix
    try testing.expect(hal.growFails("gpu.reserve").n > before); // logged
    try testing.expectEqual(@as(usize, 128), hal.growFails("gpu.reserve").last_bytes / 4);
    // old scratch intact: a refused grow kept dx/dy/cap (alloc-before-free);
    // the host path serves this call (matmats latched failed on the OOM, by
    // design: one GPU failure ends GPU use for the process).
    try testing.expect(gpu.dx != 0 and gpu.dy != 0 and gpu.cap >= 64);
    @memset(got, 0);
    mat.matvec(m, x, got);
    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4 * @max(1.0, @abs(w)));
}

test "Vulkan's f16 GEMMs in a whole prefill: the CPU's logits within their rounding" {
    if (!hal.vulkan()) return error.SkipZigTest;
    const mz = @import("model.zig");
    const pd = @import("prefill_dev.zig");
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const was = gpu_zig.tcf_off;
    defer gpu_zig.tcf_off = was;
    gpu_zig.tcf_off = false;
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(gpa, &ckpt, mz.testdata.config);
    defer model.deinit();
    _ = try mz.offload.upload(gpu, &model, .{ .reserve = 0 });
    const dev = try mz.devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();
    dev.xpf_off = true;
    pd.pin = 1024;
    defer pd.pin = null;
    var toks: [2260]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(21);
    for (&toks) |*x| x.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    const calls0 = gpu_zig.tcf_calls;
    // the worst logit of each length; their median, as the tiny model's near ties (a group,
    // an expert) turn on one weight's last bit
    var worst: [9]f32 = @splat(0);
    for (&worst, 0..) |*w, i| {
        const n = 868 + 174 * i;
        var cpu = try mz.State.init(gpa, &model);
        defer cpu.deinit();
        var g = try mz.State.init(gpa, &model);
        defer g.deinit();
        g.gpu = gpu;
        g.trunk = dev;
        g.prefill_chunk = 1024;
        const want = (try model.prefill(&cpu, toks[0..n], true, null)).?;
        const got = (try model.prefill(&g, toks[0..n], true, null)).?;
        for (want, got) |x, y| w.* = @max(w.*, @abs(x - y));
    }
    if (!gpu_zig.tcf_off) try testing.expect(gpu_zig.tcf_calls > calls0); // (off: the device has none)
    std.mem.sort(f32, &worst, {}, std.sort.asc(f32));
    std.debug.print("f16 prefill: worst logit off by {e:.1} (median of {d} lengths), {e:.1} at most\n", .{ worst[4], worst.len, worst[8] });
    try testing.expect(worst[4] < 8e-3);
}
