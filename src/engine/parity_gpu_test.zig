//! Direct kernel parity tests for the Vulkan/HIP/CUDA prefill, attention, GDN, PLE, and
//! batched multi-row round expert kernels against their single-row or CPU references.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const math = @import("math.zig");
const Mat = @import("mat.zig").Mat;
const nvfp4 = @import("../kv/nvfp4.zig");
const safetensors = @import("../pack/safetensors.zig");

fn f32ToF16Sat(v: f32) u16 {
    if (std.math.isNan(v)) return @bitCast(@as(f16, -65504.0));
    const c = std.math.clamp(v, -65504.0, 65504.0);
    return @bitCast(@as(f16, @floatCast(c)));
}

test "k_xe_group_rows matches CPU slot grouping across n = 1..16" {
    if (hal.metal) return error.SkipZigTest;
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const fk = try gpu.func("k_xe_group_rows");
    const tstride: u32 = 9;
    var prng = std.Random.DefaultPrng.init(0x9001);
    const rnd = prng.random();
    const d_tab = try B.allocFor(.scratch, 16 * tstride * 4);
    defer B.free(d_tab);
    const d_grp = try B.allocFor(.scratch, (1 + 128 * 18) * 4);
    defer B.free(d_grp);
    var tab: [16 * tstride]u32 = undefined;
    var got: [1 + 128 * 18]u32 = undefined;
    var exp_sl: [128]u32 = undefined;
    var exp_cnt: [128]u32 = undefined;
    var exp_pair: [128][16]u32 = undefined;

    for (1..17) |n_rows| {
        @memset(&tab, 0);
        var ng: u32 = 0;
        for (0..n_rows) |r| {
            const c: u32 = if (r == 0) 8 else rnd.uintLessThan(u32, 9);
            tab[r * tstride] = c;
            for (0..c) |i| {
                // small pool of slots forces collisions and multi-row groups
                const sl: u32 = rnd.uintLessThan(u32, 6);
                tab[r * tstride + 1 + i] = sl;
                var found: u32 = ng;
                for (0..ng) |g| {
                    if (exp_sl[g] == sl and exp_cnt[g] < 16) {
                        found = @intCast(g);
                        break;
                    }
                }
                const pair: u32 = (@as(u32, @intCast(r)) << 4) | @as(u32, @intCast(i));
                if (found == ng) {
                    exp_sl[ng] = sl;
                    exp_cnt[ng] = 1;
                    exp_pair[ng][0] = pair;
                    ng += 1;
                } else {
                    exp_pair[found][exp_cnt[found]] = pair;
                    exp_cnt[found] += 1;
                }
            }
        }
        try B.upload(d_tab, std.mem.sliceAsBytes(&tab), gpu.stream);
        var pt = d_tab;
        var nu: u32 = @intCast(n_rows);
        var ts: u32 = tstride;
        var pg = d_grp;
        var pa = [_]?*anyopaque{ &pt, &nu, &ts, &pg };
        try gpu.launch(fk, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &pa);
        try B.download(std.mem.sliceAsBytes(&got), d_grp, gpu.stream);
        try B.syncStream(gpu.stream);
        try testing.expectEqual(ng, got[0]);
        for (0..ng) |g| {
            const base = 1 + g * 18;
            try testing.expectEqual(exp_sl[g], got[base]);
            try testing.expectEqual(exp_cnt[g], got[base + 1]);
            for (0..exp_cnt[g]) |k| try testing.expectEqual(exp_pair[g][k], got[base + 2 + k]);
        }
    }
    try testing.expect(!gpu.failed);
}

test "k_xe_mv_grp equals per-row k_xe_mv bit for bit across all formats and L" {
    if (hal.metal) return error.SkipZigTest;
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const f_mv = try gpu.func("k_xe_mv");
    const f_grp = try gpu.func("k_xe_group_rows");
    const f_mvg = try gpu.func("k_xe_mv_grp");

    const rows: u32 = 32;
    const cols: u32 = 256;
    const ng_c: u32 = cols / 128;
    const n_slots: u32 = 4;
    const n_rows: u32 = 6;
    const mh: u32 = 4;
    const tstride: u32 = 1 + mh;

    var prng = std.Random.DefaultPrng.init(0x7e42);
    const rnd = prng.random();
    const a = testing.allocator;

    const xq = try a.alloc(i8, n_rows * cols);
    defer a.free(xq);
    const xs = try a.alloc(f32, n_rows * (cols / 64));
    defer a.free(xs);
    for (xq) |*v| v.* = rnd.intRangeAtMost(i8, -127, 127);
    for (xs) |*v| v.* = rnd.float(f32) * 0.25 + 0.01;

    var tab: [n_rows * tstride]u32 = @splat(0);
    for (0..n_rows) |r| {
        tab[r * tstride] = mh;
        for (0..mh) |i| tab[r * tstride + 1 + i] = rnd.uintLessThan(u32, n_slots);
    }

    const d_xq = try B.allocFor(.scratch, xq.len);
    defer B.free(d_xq);
    const d_xs = try B.allocFor(.scratch, xs.len * 4);
    defer B.free(d_xs);
    const d_tab = try B.allocFor(.scratch, tab.len * 4);
    defer B.free(d_tab);
    const d_grp = try B.allocFor(.scratch, (1 + 128 * 18) * 4);
    defer B.free(d_grp);
    const d_out_ref = try B.allocFor(.scratch, n_rows * mh * rows * 4);
    defer B.free(d_out_ref);
    const d_out_grp = try B.allocFor(.scratch, n_rows * mh * rows * 4);
    defer B.free(d_out_grp);
    try B.upload(d_xq, std.mem.sliceAsBytes(xq), gpu.stream);
    try B.upload(d_xs, std.mem.sliceAsBytes(xs), gpu.stream);
    try B.upload(d_tab, std.mem.sliceAsBytes(&tab), gpu.stream);

    {
        var pt = d_tab;
        var nu: u32 = n_rows;
        var ts: u32 = tstride;
        var pg = d_grp;
        var pa = [_]?*anyopaque{ &pt, &nu, &ts, &pg };
        try gpu.launch(f_grp, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &pa);
    }
    var ng_host: u32 = 0;
    try B.download(std.mem.asBytes(&ng_host), d_grp, gpu.stream);
    try B.syncStream(gpu.stream);

    const out_ref = try a.alloc(f32, n_rows * mh * rows);
    defer a.free(out_ref);
    const out_grp = try a.alloc(f32, n_rows * mh * rows);
    defer a.free(out_grp);

    for ([_]u32{ 2, 3, 4 }) |fmt| {
        const tb: u64 = fmt * 128;
        const mbytes: u64 = @as(u64, rows / 8) * ng_c * tb;
        const sbytes: u64 = @as(u64, rows) * ng_c * 2;
        const soff: u64 = std.mem.alignForward(u64, mbytes, 16);
        const slot_bytes: u64 = std.mem.alignForward(u64, soff + sbytes, 16);
        const pool_h = try a.alloc(u8, n_slots * slot_bytes);
        defer a.free(pool_h);
        for (0..n_slots) |sl| {
            const base = sl * slot_bytes;
            rnd.bytes(pool_h[base .. base + mbytes]);
            const sc: []u16 = @alignCast(std.mem.bytesAsSlice(u16, pool_h[base + soff .. base + soff + sbytes]));
            for (sc) |*v| v.* = @bitCast(@as(f16, @floatCast(rnd.float(f32) * 0.5 + 0.01)));
        }
        const d_pool = try B.allocFor(.scratch, pool_h.len);
        defer B.free(d_pool);
        try B.upload(d_pool, pool_h, gpu.stream);

        const zp: f32 = switch (fmt) {
            2 => 1.5,
            3 => 3.5,
            else => 7.5,
        };
        for ([_]u32{ 32, 16, 8, 4, 2 }) |L| {
            // reference: per-row k_xe_mv
            for (0..n_rows) |r| {
                var p_pool = d_pool;
                var p_slots = d_tab + (r * tstride + 1) * 4;
                var p_cnt = d_tab + r * tstride * 4;
                var sb = slot_bytes;
                var mo: u64 = 0;
                var so = soff;
                var pxq = d_xq + r * cols;
                var pxs = d_xs + r * (cols / 64) * 4;
                var xst: u64 = 0;
                var pout = d_out_ref + r * mh * rows * 4;
                var ru = rows;
                var cu = cols;
                var zpu = zp;
                var lu = L;
                var fu = fmt;
                var pa = [_]?*anyopaque{ &p_pool, &p_slots, &p_cnt, &sb, &mo, &so, &pxq, &pxs, &xst, &pout, &ru, &cu, &zpu, &lu, &fu };
                try gpu.launch(f_mv, .{ (rows + 31) / 32, mh, 1 }, .{ 256, 1, 1 }, 0, &pa);
            }
            // grouped: k_xe_mv_grp
            {
                var p_pool = d_pool;
                var p_grp = d_grp;
                var sb = slot_bytes;
                var mo: u64 = 0;
                var so = soff;
                var pxq = d_xq;
                var pxs = d_xs;
                var xrs: u64 = cols;
                var xhs: u64 = 0;
                var pout = d_out_grp;
                var ors: u32 = mh * rows;
                var ru = rows;
                var cu = cols;
                var zpu = zp;
                var lu = L;
                var fu = fmt;
                var pa = [_]?*anyopaque{ &p_pool, &p_grp, &sb, &mo, &so, &pxq, &pxs, &xrs, &xhs, &pout, &ors, &ru, &cu, &zpu, &lu, &fu };
                try gpu.launch(f_mvg, .{ (rows + 31) / 32, ng_host, 1 }, .{ 256, 1, 1 }, 0, &pa);
            }
            try B.download(std.mem.sliceAsBytes(out_ref), d_out_ref, gpu.stream);
            try B.download(std.mem.sliceAsBytes(out_grp), d_out_grp, gpu.stream);
            try B.syncStream(gpu.stream);
            try testing.expectEqualSlices(u32, @ptrCast(out_ref), @ptrCast(out_grp));
        }
    }
    try testing.expect(!gpu.failed);
}

test "multi-row xe act, rot, and sum kernels match single-row twins bit for bit" {
    if (hal.metal) return error.SkipZigTest;
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();

    const n_rows: u32 = 5;
    const mh: u32 = 4;
    const tstride: u32 = 1 + mh;
    const I: u32 = 128;
    const H: u32 = 128;
    const seed: u32 = 0x12345678;
    var prng = std.Random.DefaultPrng.init(0x5151);
    const rnd = prng.random();
    const a = testing.allocator;

    var tab: [n_rows * tstride]u32 = @splat(0);
    for (0..n_rows) |r| tab[r * tstride] = @intCast((r % mh) + 1);

    const gu = try a.alloc(f32, n_rows * mh * 2 * I);
    defer a.free(gu);
    for (gu) |*v| v.* = rnd.floatNorm(f32) * 2.0;

    const x = try a.alloc(f32, n_rows * H);
    defer a.free(x);
    for (x) |*v| v.* = rnd.floatNorm(f32) * 2.0;

    const yk = try a.alloc(f32, n_rows * mh * H);
    defer a.free(yk);
    for (yk) |*v| v.* = rnd.floatNorm(f32);

    const wts = try a.alloc(f32, n_rows * mh);
    defer a.free(wts);
    for (wts) |*v| v.* = rnd.float(f32);

    const d_tab = try B.allocFor(.scratch, tab.len * 4);
    defer B.free(d_tab);
    const d_gu = try B.allocFor(.scratch, gu.len * 4);
    defer B.free(d_gu);
    const d_x = try B.allocFor(.scratch, x.len * 4);
    defer B.free(d_x);
    const d_yk = try B.allocFor(.scratch, yk.len * 4);
    defer B.free(d_yk);
    const d_wts = try B.allocFor(.scratch, wts.len * 4);
    defer B.free(d_wts);
    try B.upload(d_tab, std.mem.sliceAsBytes(&tab), gpu.stream);
    try B.upload(d_gu, std.mem.sliceAsBytes(gu), gpu.stream);
    try B.upload(d_x, std.mem.sliceAsBytes(x), gpu.stream);
    try B.upload(d_yk, std.mem.sliceAsBytes(yk), gpu.stream);
    try B.upload(d_wts, std.mem.sliceAsBytes(wts), gpu.stream);

    // 1. k_xe_rot_x_rows vs k_xe_rot_x
    {
        const d_q0 = try B.allocFor(.scratch, n_rows * H);
        defer B.free(d_q0);
        const d_s0 = try B.allocFor(.scratch, n_rows * (H / 64) * 4);
        defer B.free(d_s0);
        const d_q1 = try B.allocFor(.scratch, n_rows * H);
        defer B.free(d_q1);
        const d_s1 = try B.allocFor(.scratch, n_rows * (H / 64) * 4);
        defer B.free(d_s1);
        const f0 = try gpu.func("k_xe_rot_x");
        const f1 = try gpu.func("k_xe_rot_x_rows");
        for (0..n_rows) |r| {
            var px = d_x + r * H * 4;
            var pq = d_q0 + r * H;
            var ps = d_s0 + r * (H / 64) * 4;
            var nu = H;
            var sd = seed;
            var pa = [_]?*anyopaque{ &px, &pq, &ps, &nu, &sd };
            try gpu.launch(f0, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
        }
        {
            var px = d_x;
            var pq = d_q1;
            var ps = d_s1;
            var nu = H;
            var sd = seed;
            var pa = [_]?*anyopaque{ &px, &pq, &ps, &nu, &sd };
            try gpu.launch(f1, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
        }
        const q0 = try a.alloc(u8, n_rows * H);
        defer a.free(q0);
        const q1 = try a.alloc(u8, n_rows * H);
        defer a.free(q1);
        const s0 = try a.alloc(u32, n_rows * (H / 64));
        defer a.free(s0);
        const s1 = try a.alloc(u32, n_rows * (H / 64));
        defer a.free(s1);
        try B.download(q0, d_q0, gpu.stream);
        try B.download(q1, d_q1, gpu.stream);
        try B.download(std.mem.sliceAsBytes(s0), d_s0, gpu.stream);
        try B.download(std.mem.sliceAsBytes(s1), d_s1, gpu.stream);
        try B.syncStream(gpu.stream);
        try testing.expectEqualSlices(u8, q0, q1);
        try testing.expectEqualSlices(u32, s0, s1);
    }

    // 2. k_xe_act_rows & k_xe_act_rot_rows vs k_xe_act & k_xe_act_rot
    for ([_]bool{ false, true }) |rot| {
        const d_q0 = try B.allocFor(.scratch, n_rows * mh * I);
        defer B.free(d_q0);
        const d_s0 = try B.allocFor(.scratch, n_rows * mh * (I / 64) * 4);
        defer B.free(d_s0);
        const d_q1 = try B.allocFor(.scratch, n_rows * mh * I);
        defer B.free(d_q1);
        const d_s1 = try B.allocFor(.scratch, n_rows * mh * (I / 64) * 4);
        defer B.free(d_s1);
        const f0 = try gpu.func(if (rot) "k_xe_act_rot" else "k_xe_act");
        const f1 = try gpu.func(if (rot) "k_xe_act_rot_rows" else "k_xe_act_rows");
        for (0..n_rows) |r| {
            var pgu = d_gu + r * mh * 2 * I * 4;
            var pc = d_tab + r * tstride * 4;
            var pq = d_q0 + r * mh * I;
            var ps = d_s0 + r * mh * (I / 64) * 4;
            var iu = I;
            var sd = seed;
            if (rot) {
                var pa = [_]?*anyopaque{ &pgu, &pc, &pq, &ps, &iu, &sd };
                try gpu.launch(f0, .{ mh, 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
            } else {
                var pa = [_]?*anyopaque{ &pgu, &pc, &pq, &ps, &iu };
                try gpu.launch(f0, .{ (I / 64 + 7) / 8, mh, 1 }, .{ 256, 1, 1 }, 0, &pa);
            }
        }
        {
            var pgu = d_gu;
            var pt = d_tab;
            var ts = tstride;
            var mhu = mh;
            var pq = d_q1;
            var ps = d_s1;
            var iu = I;
            var sd = seed;
            if (rot) {
                var pa = [_]?*anyopaque{ &pgu, &pt, &ts, &mhu, &pq, &ps, &iu, &sd };
                try gpu.launch(f1, .{ mh, n_rows, 1 }, .{ 256, 1, 1 }, 0, &pa);
            } else {
                var pa = [_]?*anyopaque{ &pgu, &pt, &ts, &mhu, &pq, &ps, &iu };
                try gpu.launch(f1, .{ (I / 64 + 7) / 8, mh, n_rows }, .{ 256, 1, 1 }, 0, &pa);
            }
        }
        const q0 = try a.alloc(u8, n_rows * mh * I);
        defer a.free(q0);
        const q1 = try a.alloc(u8, n_rows * mh * I);
        defer a.free(q1);
        const s0 = try a.alloc(u32, n_rows * mh * (I / 64));
        defer a.free(s0);
        const s1 = try a.alloc(u32, n_rows * mh * (I / 64));
        defer a.free(s1);
        try B.download(q0, d_q0, gpu.stream);
        try B.download(q1, d_q1, gpu.stream);
        try B.download(std.mem.sliceAsBytes(s0), d_s0, gpu.stream);
        try B.download(std.mem.sliceAsBytes(s1), d_s1, gpu.stream);
        try B.syncStream(gpu.stream);
        for (0..n_rows) |r| {
            const cnt = tab[r * tstride];
            for (0..cnt) |i| {
                const idx = r * mh + i;
                try testing.expectEqualSlices(u8, q0[idx * I ..][0..I], q1[idx * I ..][0..I]);
                try testing.expectEqualSlices(u32, s0[idx * (I / 64) ..][0 .. I / 64], s1[idx * (I / 64) ..][0 .. I / 64]);
            }
        }
    }

    // 3. k_xe_sum_routed_rows vs k_xe_sum
    {
        const d_y0 = try B.allocFor(.scratch, n_rows * H * 4);
        defer B.free(d_y0);
        const d_y1 = try B.allocFor(.scratch, n_rows * H * 4);
        defer B.free(d_y1);
        const f0 = try gpu.func("k_xe_sum");
        const f1 = try gpu.func("k_xe_sum_routed_rows");
        for (0..n_rows) |r| {
            var pyk = d_yk + r * mh * H * 4;
            var zero: hal.DevPtr = 0;
            var pw = d_wts + r * mh * 4;
            var pc = d_tab + r * tstride * 4;
            var py = d_y0 + r * H * 4;
            var hu = H;
            var pa = [_]?*anyopaque{ &pyk, &zero, &zero, &pw, &pc, &py, &hu };
            try gpu.launch(f0, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
        }
        {
            var pyk = d_yk;
            var pt = d_tab;
            var ts = tstride;
            var pw = d_wts;
            var ws = mh;
            var py = d_y1;
            var hu = H;
            var mhu = mh;
            var pa = [_]?*anyopaque{ &pyk, &pt, &ts, &pw, &ws, &py, &hu, &mhu };
            try gpu.launch(f1, .{ (H + 255) / 256, n_rows, 1 }, .{ 256, 1, 1 }, 0, &pa);
        }
        const y0 = try a.alloc(u32, n_rows * H);
        defer a.free(y0);
        const y1 = try a.alloc(u32, n_rows * H);
        defer a.free(y1);
        try B.download(std.mem.sliceAsBytes(y0), d_y0, gpu.stream);
        try B.download(std.mem.sliceAsBytes(y1), d_y1, gpu.stream);
        try B.syncStream(gpu.stream);
        try testing.expectEqualSlices(u32, y0, y1);
    }
    try testing.expect(!gpu.failed);
}

test "k_nv4_to_16 matches CPU BF16 and IEEE F16 RTE (subnormals, ties, saturation)" {
    if (hal.metal) return error.SkipZigTest;
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const fk = try gpu.func("k_nv4_to_16");

    const hd: u32 = 64;
    const rb: usize = hd / 2 + hd / 16 + 4;
    const n_rows: u64 = 5;
    const a = testing.allocator;

    const raw = try a.alloc(u8, n_rows * rb);
    defer a.free(raw);
    var src_f32: [hd]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x4f16);
    const rnd = prng.random();

    // row 0: normal random values
    for (&src_f32) |*v| v.* = rnd.floatNorm(f32) * 3.0;
    nvfp4.encodeRow(&src_f32, raw[0..rb]);
    // row 1: subnormals and midpoint ties around 2^-25..2^-14
    for (&src_f32, 0..) |*v, i| {
        const s: f32 = if (i % 2 == 0) 1.0 else -1.0;
        v.* = s * switch (i % 8) {
            0 => @as(f32, 0.0),
            1 => @as(f32, 0x1.0p-25),
            2 => @as(f32, 0x1.8p-25),
            3 => @as(f32, 0x1.0p-24),
            4 => @as(f32, 0x1.0p-15),
            5 => @as(f32, 0x1.0p-14),
            6 => @as(f32, 0x1.ffp-15),
            else => @as(f32, 0x1.0p-20),
        };
    }
    nvfp4.encodeRow(&src_f32, raw[rb .. 2 * rb]);
    // row 2: huge values exceeding FP16 max (+-65504)
    for (&src_f32, 0..) |*v, i| v.* = if (i % 2 == 0) 1.0e5 else -1.0e5;
    nvfp4.encodeRow(&src_f32, raw[2 * rb .. 3 * rb]);
    // row 3: all zeros
    @memset(&src_f32, 0.0);
    nvfp4.encodeRow(&src_f32, raw[3 * rb .. 4 * rb]);
    // row 4: crafted raw NVFP4 bytes with subnormal row scale to force exact F16 subnormal ties
    @memset(raw[4 * rb .. 5 * rb], 0);
    for (0..hd / 2) |j| raw[4 * rb + j] = @intCast(((j % 16) << 4) | ((j + 3) % 16));
    for (0..hd / 16) |b| raw[4 * rb + hd / 2 + b] = 0x38; // E4M3 1.0
    const tiny_scale: f32 = 0x1.0p-24;
    std.mem.writeInt(u32, raw[4 * rb + hd / 2 + hd / 16 ..][0..4], @bitCast(tiny_scale), .little);

    const d_src = try B.allocFor(.scratch, raw.len);
    defer B.free(d_src);
    const d_dst = try B.allocFor(.scratch, n_rows * hd * 2);
    defer B.free(d_dst);
    try B.upload(d_src, raw, gpu.stream);

    const want = try a.alloc(u16, n_rows * hd);
    defer a.free(want);
    const got = try a.alloc(u16, n_rows * hd);
    defer a.free(got);
    var dec: [hd]f32 = undefined;

    for ([_]u32{ 0, 1 }) |to_f16| {
        for (0..n_rows) |r| {
            nvfp4.decodeRow(raw[r * rb ..][0..rb], &dec);
            for (0..hd) |i| want[r * hd + i] = if (to_f16 != 0) f32ToF16Sat(dec[i]) else safetensors.f32ToBf16(dec[i]);
        }
        var ps = d_src;
        var pd = d_dst;
        var nr = n_rows;
        var hdu = hd;
        var tf = to_f16;
        var pa = [_]?*anyopaque{ &ps, &pd, &nr, &hdu, &tf };
        const threads: u64 = n_rows * (hd / 2);
        try gpu.launch(fk, .{ @intCast((threads + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
        try B.download(std.mem.sliceAsBytes(got), d_dst, gpu.stream);
        try B.syncStream(gpu.stream);
        try testing.expectEqualSlices(u16, want, got);
    }
    try testing.expect(!gpu.failed);
}

test "k_pf_kvprep, k_pf_idxprep, and k_pf_grp match CPU bit for bit" {
    if (hal.metal) return error.SkipZigTest;
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const f_kv = try gpu.func("k_pf_kvprep");
    const f_idx = try gpu.func("k_pf_idxprep");
    const f_grp = try gpu.func("k_pf_grp");

    const n_tok: u32 = 8;
    const nkv: u32 = 2;
    const hd: u32 = 64;
    const rot: u32 = 32;
    const ih: u32 = 4;
    const D: u32 = 64;
    const gsz: u32 = 4;
    const eps: f32 = 1e-6;
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7711);
    const rnd = prng.random();

    const kk = try a.alloc(f32, n_tok * nkv * hd);
    defer a.free(kk);
    const vv = try a.alloc(f32, n_tok * nkv * hd);
    defer a.free(vv);
    const tab = try a.alloc(f32, n_tok * rot);
    defer a.free(tab);
    const knorm = try a.alloc(f32, hd);
    defer a.free(knorm);
    for (kk) |*v| v.* = rnd.floatNorm(f32) * 2.0;
    for (vv) |*v| v.* = rnd.floatNorm(f32) * 2.0;
    for (0..n_tok) |t| {
        for (0..rot / 2) |i| {
            const ang = @as(f32, @floatFromInt(t * 7 + i)) * 0.13;
            tab[t * rot + i] = @cos(ang);
            tab[t * rot + rot / 2 + i] = @sin(ang);
        }
    }
    for (knorm) |*v| v.* = 1.0 + rnd.floatNorm(f32) * 0.1;

    const d_kk = try B.allocFor(.scratch, kk.len * 4);
    defer B.free(d_kk);
    const d_vv = try B.allocFor(.scratch, vv.len * 4);
    defer B.free(d_vv);
    const d_tab = try B.allocFor(.scratch, tab.len * 4);
    defer B.free(d_tab);
    const d_kn = try B.allocFor(.scratch, knorm.len * 4);
    defer B.free(d_kn);
    const d_kd = try B.allocFor(.scratch, n_tok * nkv * hd * 2);
    defer B.free(d_kd);
    const d_vd = try B.allocFor(.scratch, n_tok * nkv * hd * 2);
    defer B.free(d_vd);
    const d_kh = try B.allocFor(.scratch, n_tok * nkv * hd * 2);
    defer B.free(d_kh);
    const d_vh = try B.allocFor(.scratch, n_tok * nkv * hd * 2);
    defer B.free(d_vh);
    try B.upload(d_kk, std.mem.sliceAsBytes(kk), gpu.stream);
    try B.upload(d_vv, std.mem.sliceAsBytes(vv), gpu.stream);
    try B.upload(d_tab, std.mem.sliceAsBytes(tab), gpu.stream);
    try B.upload(d_kn, std.mem.sliceAsBytes(knorm), gpu.stream);

    // k_pf_kvprep across all 4 (nv4 x to_f16) combinations
    const rb_nv4: usize = hd / 2 + hd / 16 + 4;
    for ([_]u32{ 0, 1, 2, 3 }) |flags| {
        const to_f16 = (flags & 1) != 0;
        const nv4 = (flags & 2) != 0;
        var p_kk = d_kk;
        var p_vv = d_vv;
        var p_tb = d_tab;
        var p_kn = d_kn;
        var p_kd = d_kd;
        var p_vd = d_vd;
        var p_kh = d_kh;
        var p_vh = d_vh;
        var nkvu = nkv;
        var hdu = hd;
        var rotu = rot;
        var epsu = eps;
        var fl = flags;
        var pa = [_]?*anyopaque{ &p_kk, &p_vv, &p_tb, &p_kn, &p_kd, &p_vd, &p_kh, &p_vh, &nkvu, &hdu, &rotu, &epsu, &fl };
        try gpu.launch(f_kv, .{ n_tok, nkv, 1 }, .{ @min(256, hd), 1, 1 }, 0, &pa);

        const got_kd = try a.alloc(u16, n_tok * nkv * hd);
        defer a.free(got_kd);
        const got_vd = try a.alloc(u16, n_tok * nkv * hd);
        defer a.free(got_vd);
        const host_bytes: usize = if (nv4) n_tok * nkv * rb_nv4 else n_tok * nkv * hd * 2;
        const got_kh = try a.alloc(u8, host_bytes);
        defer a.free(got_kh);
        const got_vh = try a.alloc(u8, host_bytes);
        defer a.free(got_vh);
        try B.download(std.mem.sliceAsBytes(got_kd), d_kd, gpu.stream);
        try B.download(std.mem.sliceAsBytes(got_vd), d_vd, gpu.stream);
        try B.download(got_kh, d_kh, gpu.stream);
        try B.download(got_vh, d_vh, gpu.stream);
        try B.syncStream(gpu.stream);

        var y: [hd]f32 = undefined;
        var dec: [hd]f32 = undefined;
        var enc: [rb_nv4]u8 = undefined;
        for (0..n_tok) |t| {
            const cs = tab[t * rot ..][0 .. rot / 2];
            const sn = tab[t * rot + rot / 2 ..][0 .. rot / 2];
            for (0..nkv) |h| {
                const row = t * nkv + h;
                @memcpy(&y, kk[row * hd ..][0..hd]);
                math.rmsNorm(&y, knorm, eps);
                math.rotate(y[0..rot], cs, sn);
                const vp = vv[row * hd ..][0..hd];
                if (!nv4) {
                    const kh16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, got_kh));
                    const vh16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, got_vh));
                    for (0..hd) |i| {
                        const kb = safetensors.f32ToBf16(y[i]);
                        const vb = safetensors.f32ToBf16(vp[i]);
                        try testing.expectEqual(kb, kh16[row * hd + i]);
                        try testing.expectEqual(vb, vh16[row * hd + i]);
                        const kd_exp = if (to_f16) f32ToF16Sat(safetensors.bf16ToF32(kb)) else kb;
                        const vd_exp = if (to_f16) f32ToF16Sat(safetensors.bf16ToF32(vb)) else vb;
                        try testing.expectEqual(kd_exp, got_kd[row * hd + i]);
                        try testing.expectEqual(vd_exp, got_vd[row * hd + i]);
                    }
                } else {
                    nvfp4.encodeRow(&y, &enc);
                    try testing.expectEqualSlices(u8, &enc, got_kh[row * rb_nv4 ..][0..rb_nv4]);
                    nvfp4.decodeRow(&enc, &dec);
                    for (0..hd) |i| {
                        const kd_exp = if (to_f16) f32ToF16Sat(dec[i]) else safetensors.f32ToBf16(dec[i]);
                        try testing.expectEqual(kd_exp, got_kd[row * hd + i]);
                    }
                    nvfp4.encodeRow(vp, &enc);
                    try testing.expectEqualSlices(u8, &enc, got_vh[row * rb_nv4 ..][0..rb_nv4]);
                    nvfp4.decodeRow(&enc, &dec);
                    for (0..hd) |i| {
                        const vd_exp = if (to_f16) f32ToF16Sat(dec[i]) else safetensors.f32ToBf16(dec[i]);
                        try testing.expectEqual(vd_exp, got_vd[row * hd + i]);
                    }
                }
            }
        }
    }

    // k_pf_idxprep and k_pf_grp
    const stride = (ih + 1) * D;
    const pi = try a.alloc(f32, n_tok * stride);
    defer a.free(pi);
    const iqnorm = try a.alloc(f32, D);
    defer a.free(iqnorm);
    const iknorm = try a.alloc(f32, D);
    defer a.free(iknorm);
    for (pi) |*v| v.* = rnd.floatNorm(f32);
    for (iqnorm) |*v| v.* = 1.0 + rnd.floatNorm(f32) * 0.1;
    for (iknorm) |*v| v.* = 1.0 + rnd.floatNorm(f32) * 0.1;

    const d_pi = try B.allocFor(.scratch, pi.len * 4);
    defer B.free(d_pi);
    const d_iqn = try B.allocFor(.scratch, D * 4);
    defer B.free(d_iqn);
    const d_ikn = try B.allocFor(.scratch, D * 4);
    defer B.free(d_ikn);
    const d_iq = try B.allocFor(.scratch, pi.len * 4);
    defer B.free(d_iq);
    const n_grp: u32 = n_tok / gsz;
    const d_keys = try B.allocFor(.scratch, n_grp * D * 4);
    defer B.free(d_keys);
    try B.upload(d_pi, std.mem.sliceAsBytes(pi), gpu.stream);
    try B.upload(d_iqn, std.mem.sliceAsBytes(iqnorm), gpu.stream);
    try B.upload(d_ikn, std.mem.sliceAsBytes(iknorm), gpu.stream);

    {
        var p_pi = d_pi;
        var p_tb = d_tab;
        var p_qn = d_iqn;
        var p_iq = d_iq;
        var ihu = ih;
        var du = D;
        var rotu = rot;
        var epsu = eps;
        var pa = [_]?*anyopaque{ &p_pi, &p_tb, &p_qn, &p_iq, &ihu, &du, &rotu, &epsu };
        try gpu.launch(f_idx, .{ n_tok, ih, 1 }, .{ @min(256, D), 1, 1 }, 0, &pa);
    }
    {
        var p_pi = d_pi;
        var p_tb = d_tab;
        var p_kn = d_ikn;
        var p_ko = d_keys;
        var tc: u32 = 0;
        var ihu = ih;
        var du = D;
        var rotu = rot;
        var gszu = gsz;
        var epsu = eps;
        var pa = [_]?*anyopaque{ &p_pi, &p_tb, &p_kn, &p_ko, &tc, &ihu, &du, &rotu, &gszu, &epsu };
        try gpu.launch(f_grp, .{ n_grp, 1, 1 }, .{ @min(256, D), 1, 1 }, 0, &pa);
    }

    const got_iq = try a.alloc(f32, pi.len);
    defer a.free(got_iq);
    const got_keys = try a.alloc(f32, n_grp * D);
    defer a.free(got_keys);
    try B.download(std.mem.sliceAsBytes(got_iq), d_iq, gpu.stream);
    try B.download(std.mem.sliceAsBytes(got_keys), d_keys, gpu.stream);
    try B.syncStream(gpu.stream);

    var tmp: [D]f32 = undefined;
    for (0..n_tok) |t| {
        const cs = tab[t * rot ..][0 .. rot / 2];
        const sn = tab[t * rot + rot / 2 ..][0 .. rot / 2];
        for (0..ih) |h| {
            const o = t * stride + h * D;
            @memcpy(&tmp, pi[o..][0..D]);
            math.rmsNorm(&tmp, iqnorm, eps);
            math.rotate(tmp[0..rot], cs, sn);
            try testing.expectEqualSlices(u32, @ptrCast(&tmp), @ptrCast(got_iq[o..][0..D]));
        }
    }
    for (0..n_grp) |g| {
        const tok0 = g * gsz;
        for (0..D) |i| {
            var acc: f32 = 0;
            for (0..gsz) |dt| acc += pi[(tok0 + dt) * stride + ih * D + i];
            tmp[i] = acc * (1.0 / @as(f32, @floatFromInt(gsz)));
        }
        const cs = tab[tok0 * rot ..][0 .. rot / 2];
        const sn = tab[tok0 * rot + rot / 2 ..][0 .. rot / 2];
        math.rmsNorm(&tmp, iknorm, eps);
        math.rotate(tmp[0..rot], cs, sn);
        try testing.expectEqualSlices(u32, @ptrCast(&tmp), @ptrCast(got_keys[g * D ..][0..D]));
    }
    try testing.expect(!gpu.failed);
}

test "k_gdn_conv_n2d + k_gdn_hist_n equals k_gdn_conv_n bit for bit" {
    if (hal.metal) return error.SkipZigTest;
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const f_seq = try gpu.func("k_gdn_conv_n");
    const f_2d = try gpu.func("k_gdn_conv_n2d");
    const f_hist = try gpu.func("k_gdn_hist_n");

    const cd: u32 = 512;
    const n_tok: u32 = 130;
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x9d12);
    const rnd = prng.random();

    const raw = try a.alloc(f32, n_tok * cd);
    defer a.free(raw);
    for (raw) |*v| v.* = rnd.floatNorm(f32);

    const d_raw = try B.allocFor(.scratch, raw.len * 4);
    defer B.free(d_raw);
    const d_q0 = try B.allocFor(.scratch, raw.len * 4);
    defer B.free(d_q0);
    const d_q1 = try B.allocFor(.scratch, raw.len * 4);
    defer B.free(d_q1);
    try B.upload(d_raw, std.mem.sliceAsBytes(raw), gpu.stream);

    const q0 = try a.alloc(u32, raw.len);
    defer a.free(q0);
    const q1 = try a.alloc(u32, raw.len);
    defer a.free(q1);

    for ([_]u32{ 4, 3 }) |K| {
        const conv = try a.alloc(f32, cd * K);
        defer a.free(conv);
        const hist = try a.alloc(f32, (K - 1) * cd);
        defer a.free(hist);
        for (conv) |*v| v.* = rnd.floatNorm(f32) * 0.5;
        for (hist) |*v| v.* = rnd.floatNorm(f32);

        const d_conv = try B.allocFor(.scratch, conv.len * 4);
        defer B.free(d_conv);
        const d_h0 = try B.allocFor(.scratch, hist.len * 4);
        defer B.free(d_h0);
        const d_h1 = try B.allocFor(.scratch, hist.len * 4);
        defer B.free(d_h1);
        try B.upload(d_conv, std.mem.sliceAsBytes(conv), gpu.stream);
        try B.upload(d_h0, std.mem.sliceAsBytes(hist), gpu.stream);
        try B.upload(d_h1, std.mem.sliceAsBytes(hist), gpu.stream);

        {
            var pr = d_raw;
            var pc = d_conv;
            var ph = d_h0;
            var pq = d_q0;
            var cdu = cd;
            var ku = K;
            var nu = n_tok;
            var pa = [_]?*anyopaque{ &pr, &pc, &ph, &pq, &cdu, &ku, &nu };
            try gpu.launch(f_seq, .{ (cd + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
        }
        {
            var pr = d_raw;
            var pc = d_conv;
            var ph = d_h1;
            var pq = d_q1;
            var cdu = cd;
            var ku = K;
            var nu = n_tok;
            var pa = [_]?*anyopaque{ &pr, &pc, &ph, &pq, &cdu, &ku, &nu };
            try gpu.launch(f_2d, .{ (cd + 255) / 256, (n_tok + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, &pa);
            var pb = [_]?*anyopaque{ &pr, &ph, &cdu, &ku, &nu };
            try gpu.launch(f_hist, .{ (cd + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &pb);
        }

        const h0 = try a.alloc(u32, hist.len);
        defer a.free(h0);
        const h1 = try a.alloc(u32, hist.len);
        defer a.free(h1);
        try B.download(std.mem.sliceAsBytes(q0), d_q0, gpu.stream);
        try B.download(std.mem.sliceAsBytes(q1), d_q1, gpu.stream);
        try B.download(std.mem.sliceAsBytes(h0), d_h0, gpu.stream);
        try B.download(std.mem.sliceAsBytes(h1), d_h1, gpu.stream);
        try B.syncStream(gpu.stream);
        try testing.expectEqualSlices(u32, q0, q1);
        try testing.expectEqualSlices(u32, h0, h1);
    }
    try testing.expect(!gpu.failed);
}

test "k_inject_rms_q4 matches k_inject_rms_q within tolerance (with and without shy)" {
    if (hal.metal) return error.SkipZigTest;
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const fq = try gpu.func("k_inject_rms_q");
    const fq4 = try gpu.func("k_inject_rms_q4");

    const H: u32 = 2048;
    const hc: u32 = 4;
    const n_tok: u32 = 4;
    const eps: f32 = 1e-6;
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4141);
    const rnd = prng.random();

    const streams = try a.alloc(f32, n_tok * hc * H);
    defer a.free(streams);
    const y = try a.alloc(f32, n_tok * H);
    defer a.free(y);
    const shy = try a.alloc(f32, n_tok * H);
    defer a.free(shy);
    const scale = try a.alloc(f32, n_tok);
    defer a.free(scale);
    const inj = try a.alloc(f32, n_tok * hc);
    defer a.free(inj);
    const w = try a.alloc(f32, hc * H);
    defer a.free(w);
    for (streams) |*v| v.* = rnd.floatNorm(f32);
    for (y) |*v| v.* = rnd.floatNorm(f32) * 0.5;
    for (shy) |*v| v.* = rnd.floatNorm(f32) * 0.5;
    for (scale) |*v| v.* = rnd.floatNorm(f32);
    for (inj) |*v| v.* = rnd.float(f32) * 1.5;
    for (w) |*v| v.* = 1.0 + rnd.floatNorm(f32) * 0.1;

    const d_s0 = try B.allocFor(.scratch, streams.len * 4);
    defer B.free(d_s0);
    const d_s1 = try B.allocFor(.scratch, streams.len * 4);
    defer B.free(d_s1);
    const d_y = try B.allocFor(.scratch, y.len * 4);
    defer B.free(d_y);
    const d_shy = try B.allocFor(.scratch, shy.len * 4);
    defer B.free(d_shy);
    const d_sc = try B.allocFor(.scratch, scale.len * 4);
    defer B.free(d_sc);
    const d_inj = try B.allocFor(.scratch, inj.len * 4);
    defer B.free(d_inj);
    const d_w = try B.allocFor(.scratch, w.len * 4);
    defer B.free(d_w);
    const d_o0 = try B.allocFor(.scratch, streams.len * 4);
    defer B.free(d_o0);
    const d_o1 = try B.allocFor(.scratch, streams.len * 4);
    defer B.free(d_o1);
    const d_q0 = try B.allocFor(.scratch, streams.len);
    defer B.free(d_q0);
    const d_q1 = try B.allocFor(.scratch, streams.len);
    defer B.free(d_q1);
    const d_xs0 = try B.allocFor(.scratch, streams.len / 64 * 4);
    defer B.free(d_xs0);
    const d_xs1 = try B.allocFor(.scratch, streams.len / 64 * 4);
    defer B.free(d_xs1);
    try B.upload(d_y, std.mem.sliceAsBytes(y), gpu.stream);
    try B.upload(d_shy, std.mem.sliceAsBytes(shy), gpu.stream);
    try B.upload(d_sc, std.mem.sliceAsBytes(scale), gpu.stream);
    try B.upload(d_inj, std.mem.sliceAsBytes(inj), gpu.stream);
    try B.upload(d_w, std.mem.sliceAsBytes(w), gpu.stream);

    const o0 = try a.alloc(f32, streams.len);
    defer a.free(o0);
    const o1 = try a.alloc(f32, streams.len);
    defer a.free(o1);
    const q0 = try a.alloc(i8, streams.len);
    defer a.free(q0);
    const q1 = try a.alloc(i8, streams.len);
    defer a.free(q1);
    const xs0 = try a.alloc(f32, streams.len / 64);
    defer a.free(xs0);
    const xs1 = try a.alloc(f32, streams.len / 64);
    defer a.free(xs1);

    for ([_]bool{ false, true }) |with_shy| {
        try B.upload(d_s0, std.mem.sliceAsBytes(streams), gpu.stream);
        try B.upload(d_s1, std.mem.sliceAsBytes(streams), gpu.stream);
        var py = d_y;
        var pshy: hal.DevPtr = if (with_shy) d_shy else 0;
        var psc: hal.DevPtr = if (with_shy) d_sc else 0;
        var pinj = d_inj;
        var pw = d_w;
        var hu = H;
        var hcu = hc;
        var epsu = eps;
        var fastu: u32 = 0;
        {
            var ps = d_s0;
            var po = d_o0;
            var pq = d_q0;
            var pxs = d_xs0;
            var pa = [_]?*anyopaque{ &ps, &py, &pshy, &psc, &pinj, &pw, &po, &pq, &pxs, &hu, &epsu, &hcu, &fastu };
            try gpu.launch(fq, .{ hc * n_tok, 1, 1 }, .{ 1024, 1, 1 }, 0, &pa);
        }
        {
            var ps = d_s1;
            var po = d_o1;
            var pq = d_q1;
            var pxs = d_xs1;
            var pa = [_]?*anyopaque{ &ps, &py, &pshy, &psc, &pinj, &pw, &po, &pq, &pxs, &epsu };
            try gpu.launch(fq4, .{ n_tok, 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
        }
        try B.download(std.mem.sliceAsBytes(o0), d_o0, gpu.stream);
        try B.download(std.mem.sliceAsBytes(o1), d_o1, gpu.stream);
        try B.download(std.mem.sliceAsBytes(q0), d_q0, gpu.stream);
        try B.download(std.mem.sliceAsBytes(q1), d_q1, gpu.stream);
        try B.download(std.mem.sliceAsBytes(xs0), d_xs0, gpu.stream);
        try B.download(std.mem.sliceAsBytes(xs1), d_xs1, gpu.stream);
        try B.syncStream(gpu.stream);
        for (o0, o1) |v0, v1| try testing.expectApproxEqAbs(v0, v1, 1e-5 * (1 + @abs(v0)));
        for (xs0, xs1) |v0, v1| try testing.expectApproxEqAbs(v0, v1, 1e-5 * (1 + @abs(v0)));
        for (q0, q1) |v0, v1| try testing.expect(@abs(@as(i32, v0) - @as(i32, v1)) <= 1);
    }
    try testing.expect(!gpu.failed);
}

test "k_embed_bf16_expand and k_embed_f32_expand match CPU broadcast bit for bit" {
    if (hal.metal) return error.SkipZigTest;
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const f_bf = try gpu.func("k_embed_bf16_expand");
    const f_f32 = try gpu.func("k_embed_f32_expand");

    const H: u32 = 128;
    const hc: u32 = 4;
    const n_tok: u32 = 6;
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xeb16);
    const rnd = prng.random();

    const src_f32 = try a.alloc(f32, n_tok * H);
    defer a.free(src_f32);
    const src_bf16 = try a.alloc(u16, n_tok * H);
    defer a.free(src_bf16);
    for (src_f32, src_bf16) |*f, *b| {
        f.* = rnd.floatNorm(f32);
        b.* = safetensors.f32ToBf16(f.*);
    }

    const d_src = try B.allocFor(.scratch, src_f32.len * 4);
    defer B.free(d_src);
    const d_st = try B.allocFor(.scratch, n_tok * hc * H * 4);
    defer B.free(d_st);
    const got = try a.alloc(f32, n_tok * hc * H);
    defer a.free(got);

    // BF16 expand
    try B.upload(d_src, std.mem.sliceAsBytes(src_bf16), gpu.stream);
    {
        var ps = d_src;
        var pd = d_st;
        var hu = H;
        var hcu = hc;
        var nu = n_tok;
        var pa = [_]?*anyopaque{ &ps, &pd, &hu, &hcu, &nu };
        try gpu.launch(f_bf, .{ (H + 255) / 256, n_tok, 1 }, .{ 256, 1, 1 }, 0, &pa);
    }
    try B.download(std.mem.sliceAsBytes(got), d_st, gpu.stream);
    try B.syncStream(gpu.stream);
    for (0..n_tok) |t| {
        for (0..hc) |s| {
            for (0..H) |j| {
                const exp = safetensors.bf16ToF32(src_bf16[t * H + j]);
                try testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(got[(t * hc + s) * H + j])));
            }
        }
    }

    // F32 expand
    try B.upload(d_src, std.mem.sliceAsBytes(src_f32), gpu.stream);
    {
        var ps = d_src;
        var pd = d_st;
        var hu = H;
        var hcu = hc;
        var nu = n_tok;
        var pa = [_]?*anyopaque{ &ps, &pd, &hu, &hcu, &nu };
        try gpu.launch(f_f32, .{ (H + 255) / 256, n_tok, 1 }, .{ 256, 1, 1 }, 0, &pa);
    }
    try B.download(std.mem.sliceAsBytes(got), d_st, gpu.stream);
    try B.syncStream(gpu.stream);
    for (0..n_tok) |t| {
        for (0..hc) |s| {
            for (0..H) |j| {
                try testing.expectEqual(@as(u32, @bitCast(src_f32[t * H + j])), @as(u32, @bitCast(got[(t * hc + s) * H + j])));
            }
        }
    }
    try testing.expect(!gpu.failed);
}

test "hcUpMixPrefill matches unfused rank_act_q + mmDev + k_mix_qn" {
    if (hal.metal) return error.SkipZigTest;
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    gpu.act8 = true;
    const a = testing.allocator;
    const H: usize = 128;
    const hc: usize = 4;
    const cols: usize = 256;
    const rows: usize = hc * H;
    const n: usize = 69; // odd & ragged across 32- and 64-token tiles (tests half-warp tail)
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc));
    var prng = std.Random.DefaultPrng.init(0x4c09);
    const rnd = prng.random();

    const w_f32 = try a.alloc(f32, rows * cols);
    defer a.free(w_f32);
    for (w_f32) |*v| v.* = rnd.floatNorm(f32) * 0.2;
    const rank_h = try a.alloc(f32, n * cols);
    defer a.free(rank_h);
    for (rank_h) |*v| v.* = rnd.floatNorm(f32);
    const normed_h = try a.alloc(f32, n * hc * H);
    defer a.free(normed_h);
    for (normed_h) |*v| v.* = rnd.floatNorm(f32);

    const w_mat: Mat = .{ .data = std.mem.sliceAsBytes(w_f32), .rows = rows, .cols = cols, .enc = .f32 };
    _ = try gpu.uploadQ8(w_mat);

    const d_rank = try B.allocFor(.scratch, rank_h.len * 4);
    defer B.free(d_rank);
    const d_normed = try B.allocFor(.scratch, normed_h.len * 4);
    defer B.free(d_normed);
    const d_gate = try B.allocFor(.scratch, n * rows * 4);
    defer B.free(d_gate);
    const d_out0 = try B.allocFor(.scratch, n * H * 4);
    defer B.free(d_out0);
    const d_out1 = try B.allocFor(.scratch, n * H * 4);
    defer B.free(d_out1);

    // Unfused reference: k_rank_act_q -> mmDev -> k_mix_qn
    try B.upload(d_rank, std.mem.sliceAsBytes(rank_h), gpu.stream);
    try B.upload(d_normed, std.mem.sliceAsBytes(normed_h), gpu.stream);
    {
        const rk_q = (try gpu.rowsQ(d_rank, cols, n)).?;
        var pr = d_rank;
        var pxq = rk_q.xq;
        var pxs = rk_q.xs;
        var nr: u32 = @intCast(n * cols);
        var iv = inv_hc;
        var p1 = [_]?*anyopaque{ &pr, &pxq, &pxs, &nr, &iv };
        try gpu.launch(try gpu.func("k_rank_act_q"), .{ (nr / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
        try gpu.mmDev(w_mat, n, d_rank, d_gate);
        const oq = (try gpu.rowsQ(d_out0, H, n)).?;
        var pn = d_normed;
        var pg = d_gate;
        var po = d_out0;
        var oxq = oq.xq;
        var oxs = oq.xs;
        var hu: u32 = @intCast(H);
        var hcu: u32 = @intCast(hc);
        var nu: u32 = @intCast(n);
        var p2 = [_]?*anyopaque{ &pn, &pg, &po, &oxq, &oxs, &hu, &hcu, &nu };
        try gpu.launch(try gpu.func("k_mix_qn"), .{ (H * n / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
    }
    const o0 = try a.alloc(f32, n * H);
    defer a.free(o0);
    const q0 = try a.alloc(i8, n * H);
    defer a.free(q0);
    const s0 = try a.alloc(f32, n * H / 64);
    defer a.free(s0);
    try B.download(std.mem.sliceAsBytes(o0), d_out0, gpu.stream);
    try B.download(std.mem.sliceAsBytes(q0), gpu.bq, gpu.stream);
    try B.download(std.mem.sliceAsBytes(s0), gpu.bs, gpu.stream);
    try B.syncStream(gpu.stream);

    // Fused hcUpMixPrefill (with_q = true)
    try B.upload(d_rank, std.mem.sliceAsBytes(rank_h), gpu.stream);
    const ran = try gpu.hcUpMixPrefill(w_mat, n, d_rank, d_normed, d_out1, true, hc, inv_hc);
    if (!ran) return error.SkipZigTest;
    const o1 = try a.alloc(f32, n * H);
    defer a.free(o1);
    const q1 = try a.alloc(i8, n * H);
    defer a.free(q1);
    const s1 = try a.alloc(f32, n * H / 64);
    defer a.free(s1);
    try B.download(std.mem.sliceAsBytes(o1), d_out1, gpu.stream);
    try B.download(std.mem.sliceAsBytes(q1), gpu.bq, gpu.stream);
    try B.download(std.mem.sliceAsBytes(s1), gpu.bs, gpu.stream);
    try B.syncStream(gpu.stream);

    for (o0, o1) |v0, v1| try testing.expectApproxEqAbs(v0, v1, 1e-4 * (1 + @abs(v0)));
    for (s0, s1) |v0, v1| try testing.expectApproxEqAbs(v0, v1, 1e-4 * (1 + @abs(v0)));
    for (q0, q1) |v0, v1| try testing.expect(@abs(@as(i32, v0) - @as(i32, v1)) <= 1);

    // Fused hcUpMixPrefill (with_q = false)
    @memset(o1, 0);
    try B.upload(d_out1, std.mem.sliceAsBytes(o1), gpu.stream);
    const ran_noq = try gpu.hcUpMixPrefill(w_mat, n, d_rank, d_normed, d_out1, false, hc, inv_hc);
    try testing.expect(ran_noq);
    try testing.expect(!gpu.bq_keep);
    try B.download(std.mem.sliceAsBytes(o1), d_out1, gpu.stream);
    try B.syncStream(gpu.stream);
    for (o0, o1) |v0, v1| try testing.expectApproxEqAbs(v0, v1, 1e-4 * (1 + @abs(v0)));
    try testing.expect(!gpu.failed);
}
