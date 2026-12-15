const std = @import("std");

pub const group_size: usize = 128;
pub const group_bytes: usize = 48;
pub const row_tile: usize = 8;
pub const tile_bytes: usize = row_tile * group_bytes;

pub const Bp3Matrix = extern struct {
    rows: usize,
    cols: usize,
    n_groups: usize,
    n_row_tiles: usize,
    planes: [*]u8,
    scales_f16: [*]u16,
    zeros_f16: ?[*]u16,
};

extern "c" fn quarry_f32_to_f16(f: f32) u16;
extern "c" fn quarry_bp3_pack_group(codes: *const [128]u8, out_planes: *[48]u8) void;
extern "c" fn quarry_bp3_unpack_group(planes: *const [48]u8, out_codes: *[128]u8) void;
extern "c" fn quarry_bp3_set_code(mat: *Bp3Matrix, r: usize, c: usize, code: u8) void;
extern "c" fn quarry_bp3_quantize_matrix(w: [*]const f32, rows: usize, cols: usize, asym: bool, planes: [*]u8, scales: [*]u16, zeros: ?[*]u16) void;
pub extern "c" fn zinc_quantize_act_g64(x: [*]const f32, cols: usize, aq: [*]i8, sum: [*]i32, scale: [*]f32) void;
extern "c" fn quarry_fwht_f32_inplace(x: [*]f32, n: usize) void;
extern "c" fn quarry_fwht_ortho_f32_inplace(x: [*]f32, n: usize) void;
extern "c" fn zinc_pin_thread_cpu(cpu_id: c_int) void;
extern "c" fn zinc_now_sec() f64;

pub extern "c" fn quarry_gemv_bp3_oracle(mat: *const Bp3Matrix, aq: [*]const i8, sum_a: [*]const i32, act_scale: [*]const f32, out_y: [*]f32) void;
pub extern "c" fn quarry_gemv_bp3_avx512(mat: *const Bp3Matrix, aq: [*]const i8, sum_a: [*]const i32, act_scale: [*]const f32, out_y: [*]f32) void;
pub extern "c" fn quarry_gemv_bp3_zen5_asm(mat: *const Bp3Matrix, aq: [*]const i8, sum_a: [*]const i32, act_scale: [*]const f32, out_y: [*]f32) void;

/// Dispatch to the fastest safe BP3 kernel for the target CPU (Zen 5 ASM -> AVX2 -> C23 oracle).
pub fn gemvBest(mat: *const Bp3Matrix, aq: [*]const i8, sum_a: [*]const i32, act_scale: [*]const f32, out_y: [*]f32) void {
    const cpu = @import("builtin").cpu;
    if (cpu.arch == .x86_64 and @import("builtin").os.tag != .windows and // the asm is SysV-only
        std.Target.x86.featureSetHas(cpu.features, .avx512f) and
        std.Target.x86.featureSetHas(cpu.features, .avx512bw) and
        std.Target.x86.featureSetHas(cpu.features, .avx512vnni) and
        std.Target.x86.featureSetHas(cpu.features, .avx512vbmi) and
        std.Target.x86.featureSetHas(cpu.features, .gfni) and
        std.Target.x86.featureSetHas(cpu.features, .f16c))
    {
        quarry_gemv_bp3_zen5_asm(mat, aq, sum_a, act_scale, out_y);
    } else {
        quarry_gemv_bp3_avx512(mat, aq, sum_a, act_scale, out_y);
    }
}

pub fn numGroups(cols: usize) usize {
    return (cols + group_size - 1) / group_size;
}
pub fn numRowTiles(rows: usize) usize {
    return (rows + row_tile - 1) / row_tile;
}
pub fn planesBytes(rows: usize, cols: usize) usize {
    return numRowTiles(rows) * numGroups(cols) * tile_bytes + 4;
}
pub fn scalesCount(rows: usize, cols: usize) usize {
    return numRowTiles(rows) * numGroups(cols) * row_tile;
}

pub const OwnedBp3 = struct {
    mat: Bp3Matrix,
    planes: []align(64) u8,
    scales: []align(64) u16,
    zeros: ?[]align(64) u16,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, rows: usize, cols: usize, with_zeros: bool) !OwnedBp3 {
        const ng = numGroups(cols);
        const nrt = numRowTiles(rows);
        const pb = (planesBytes(rows, cols) + 63) & ~@as(usize, 63);
        const sc = (scalesCount(rows, cols) + 31) & ~@as(usize, 31);

        const p = try alloc.alignedAlloc(u8, .@"64", pb);
        errdefer alloc.free(p);
        @memset(p, 0);

        const s = try alloc.alignedAlloc(u16, .@"64", sc);
        errdefer alloc.free(s);
        @memset(s, 0);

        const z = if (with_zeros) blk: {
            const zb = try alloc.alignedAlloc(u16, .@"64", sc);
            @memset(zb, 0);
            break :blk zb;
        } else null;

        return .{
            .mat = .{ .rows = rows, .cols = cols, .n_groups = ng, .n_row_tiles = nrt, .planes = p.ptr, .scales_f16 = s.ptr, .zeros_f16 = if (z) |zb| zb.ptr else null },
            .planes = p,
            .scales = s,
            .zeros = z,
            .allocator = alloc,
        };
    }

    pub fn deinit(self: *OwnedBp3) void {
        self.allocator.free(self.planes);
        self.allocator.free(self.scales);
        if (self.zeros) |z| self.allocator.free(z);
        self.* = undefined;
    }
};

pub fn runBench(alloc: std.mem.Allocator, w: *std.Io.Writer) !void {
    zinc_pin_thread_cpu(0);
    const M = 2048;
    const K = 512;
    const ng = numGroups(K);

    var m = try OwnedBp3.init(alloc, M, K, false);
    defer m.deinit();

    const aq = try alloc.alignedAlloc(i8, .@"64", ng * 128);
    defer alloc.free(aq);
    const sa = try alloc.alignedAlloc(i32, .@"64", 2 * ng);
    defer alloc.free(sa);
    const y_ref = try alloc.alignedAlloc(f32, .@"64", M);
    defer alloc.free(y_ref);
    const y_c23 = try alloc.alignedAlloc(f32, .@"64", M);
    defer alloc.free(y_c23);
    const y_asm = try alloc.alignedAlloc(f32, .@"64", M);
    defer alloc.free(y_asm);

    var prng = std.Random.DefaultPrng.init(0x5EED_CAFE);
    prng.random().bytes(m.planes);
    @memset(m.scales, quarry_f32_to_f16(0.125));
    @memset(sa, 0);
    var asc: [K / 64]f32 = undefined;
    for (&asc, 0..) |*v, i| v.* = 0.01 + 0.005 * @as(f32, @floatFromInt(i % 3));
    for (0..K) |i| {
        const v: i8 = @intCast(@as(i32, @intCast(i % 251)) - 125);
        aq[i] = v;
        sa[i / 64] += v;
    }

    quarry_gemv_bp3_oracle(&m.mat, aq.ptr, sa.ptr, &asc, y_ref.ptr);
    quarry_gemv_bp3_avx512(&m.mat, aq.ptr, sa.ptr, &asc, y_c23.ptr);
    gemvBest(&m.mat, aq.ptr, sa.ptr, &asc, y_asm.ptr);
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(y_ref), std.mem.sliceAsBytes(y_c23))) return error.OracleMismatchC23;
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(y_ref), std.mem.sliceAsBytes(y_asm))) return error.OracleMismatchAsm;

    const macs: f64 = @floatFromInt(M * K);
    const o0 = zinc_now_sec();
    for (0..60) |_| quarry_gemv_bp3_oracle(&m.mat, aq.ptr, sa.ptr, &asc, y_ref.ptr);
    const g_ref = (macs * 60.0) / ((zinc_now_sec() - o0) * 1e9);

    for (0..200) |_| quarry_gemv_bp3_avx512(&m.mat, aq.ptr, sa.ptr, &asc, y_c23.ptr);
    const c0 = zinc_now_sec();
    for (0..5000) |_| quarry_gemv_bp3_avx512(&m.mat, aq.ptr, sa.ptr, &asc, y_c23.ptr);
    const g_c23 = (macs * 5000.0) / ((zinc_now_sec() - c0) * 1e9);

    for (0..200) |_| gemvBest(&m.mat, aq.ptr, sa.ptr, &asc, y_asm.ptr);
    const a0 = zinc_now_sec();
    for (0..5000) |_| gemvBest(&m.mat, aq.ptr, sa.ptr, &asc, y_asm.ptr);
    const g_asm = (macs * 5000.0) / ((zinc_now_sec() - a0) * 1e9);

    try w.print("gemv_bp3 (2048x512, core 0, bit-exact):\n", .{});
    try w.print("  c23 oracle:  {d:6.2} G-MAC/s\n", .{g_ref});
    try w.print("  c23 avx512:  {d:6.2} G-MAC/s  ({d:5.1}x)\n", .{ g_c23, g_c23 / g_ref });
    const pct = ((g_asm - g_c23) / g_c23) * 100.0;
    try w.print("  zen5 asm:    {d:6.2} G-MAC/s  ({d:5.1}x, {s}{d:.1}% vs c23)\n", .{
        g_asm, g_asm / g_ref, if (pct >= 0) "+" else "", pct,
    });
    try w.flush();
}

fn checkBitExact(alloc: std.mem.Allocator, mat: *const Bp3Matrix, aq: []const i8, sa: []const i32, sc: []const f32) !void {
    const yr = try alloc.alloc(f32, mat.rows);
    defer alloc.free(yr);
    const yc = try alloc.alloc(f32, mat.rows);
    defer alloc.free(yc);
    const ya = try alloc.alloc(f32, mat.rows);
    defer alloc.free(ya);
    quarry_gemv_bp3_oracle(mat, aq.ptr, sa.ptr, sc.ptr, yr.ptr);
    quarry_gemv_bp3_avx512(mat, aq.ptr, sa.ptr, sc.ptr, yc.ptr);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(yr), std.mem.sliceAsBytes(yc));
    // the asm needs AVX-512 VNNI + GFNI: only where the build assumes them (CI builds x86_64_v3)
    const f = @import("builtin").cpu.features;
    if (comptime @import("builtin").cpu.arch != .x86_64 or @import("builtin").os.tag == .windows or !(std.Target.x86.featureSetHas(f, .avx512vnni) and std.Target.x86.featureSetHas(f, .gfni))) return;
    quarry_gemv_bp3_zen5_asm(mat, aq.ptr, sa.ptr, sc.ptr, ya.ptr);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(yr), std.mem.sliceAsBytes(ya));
}

test "M2: bitplane identity" {
    var prng = std.Random.DefaultPrng.init(0x1111_2222);
    const rand = prng.random();
    for (0..10_000) |_| {
        var codes: [128]u8 = undefined;
        var out: [128]u8 = undefined;
        var planes: [48]u8 = undefined;
        var a: [128]i8 = undefined;
        var ref: i32 = 0;
        for (0..128) |i| {
            codes[i] = rand.int(u3);
            a[i] = @intCast(rand.intRangeAtMost(i32, -127, 127));
            ref += @as(i32, a[i]) * @as(i32, codes[i]);
        }
        quarry_bp3_pack_group(&codes, &planes);
        quarry_bp3_unpack_group(&planes, &out);
        try std.testing.expectEqualSlices(u8, &codes, &out);
        var d0: i32 = 0;
        var d1: i32 = 0;
        var d2: i32 = 0;
        for (0..4) |sb| for (0..32) |i| {
            const b = i >> 3;
            const sh: u3 = @intCast(i & 7);
            const av: i32 = a[sb * 32 + i];
            if (((planes[sb * 12 + b] >> sh) & 1) != 0) d0 += av;
            if (((planes[sb * 12 + 4 + b] >> sh) & 1) != 0) d1 += av;
            if (((planes[sb * 12 + 8 + b] >> sh) & 1) != 0) d2 += av;
        };
        try std.testing.expectEqual(ref, d0 + 2 * d1 + 4 * d2);
    }
}

test "M2: FWHT-2048 involution" {
    const N = 2048;
    var prng = std.Random.DefaultPrng.init(0x3333_4444);
    const rand = prng.random();
    var x: [N]f32 = undefined;
    var y: [N]f32 = undefined;
    var hx: [N]f32 = undefined;
    var hy: [N]f32 = undefined;

    for (0..N) |i| {
        x[i] = @floatFromInt(rand.intRangeAtMost(i32, -16, 16));
        hx[i] = x[i];
    }
    quarry_fwht_f32_inplace(&hx, N);
    quarry_fwht_f32_inplace(&hx, N);
    for (0..N) |i| try std.testing.expectEqual(x[i] * @as(f32, N), hx[i]);

    var d_orig: f64 = 0;
    var d_rot: f64 = 0;
    for (0..N) |i| {
        x[i] = rand.float(f32) * 2.0 - 1.0;
        y[i] = rand.float(f32) * 2.0 - 1.0;
        hx[i] = x[i];
        hy[i] = y[i];
        d_orig += @as(f64, x[i]) * @as(f64, y[i]);
    }
    quarry_fwht_ortho_f32_inplace(&hx, N);
    quarry_fwht_ortho_f32_inplace(&hy, N);
    for (0..N) |i| d_rot += @as(f64, hx[i]) * @as(f64, hy[i]);
    try std.testing.expect(@abs(d_orig - d_rot) < 1e-4);
}

test "M2: C23 AVX-512 and Zen 5 ASM bit-exact vs C23 oracle" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5EED_BEEF);
    const rand = prng.random();

    // 1M+ random (sym + asym)
    {
        const M = 2048;
        const K = 512;
        const ng = numGroups(K);
        const w = try alloc.alloc(f32, M * K);
        defer alloc.free(w);
        const x = try alloc.alloc(f32, K);
        defer alloc.free(x);
        const aq = try alloc.alloc(i8, ng * 128);
        defer alloc.free(aq);
        const sa = try alloc.alloc(i32, 2 * ng);
        defer alloc.free(sa);
        const asc = try alloc.alloc(f32, 2 * ng);
        defer alloc.free(asc);
        for (w) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
        for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
        zinc_quantize_act_g64(x.ptr, K, aq.ptr, sa.ptr, asc.ptr);

        var ms = try OwnedBp3.init(alloc, M, K, false);
        defer ms.deinit();
        quarry_bp3_quantize_matrix(w.ptr, M, K, false, ms.mat.planes, ms.mat.scales_f16, null);
        try checkBitExact(alloc, &ms.mat, aq, sa, asc);

        var ma = try OwnedBp3.init(alloc, M, K, true);
        defer ma.deinit();
        quarry_bp3_quantize_matrix(w.ptr, M, K, true, ma.mat.planes, ma.mat.scales_f16, ma.mat.zeros_f16);
        try checkBitExact(alloc, &ma.mat, aq, sa, asc);
    }

    // Zeros, min/max, subnormals, +-0.0
    {
        const M = 37;
        const K = 256;
        const ng = numGroups(K);
        var m = try OwnedBp3.init(alloc, M, K, true);
        defer m.deinit();
        const aq = try alloc.alloc(i8, ng * 128);
        defer alloc.free(aq);
        const sa = try alloc.alloc(i32, 2 * ng);
        defer alloc.free(sa);
        @memset(sa, 0);
        for (0..K) |i| {
            aq[i] = if ((i & 1) == 1) 127 else -127;
            sa[i / 64] += aq[i];
        }
        const specials = [_]u16{ 0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x3C00 };
        for (m.scales, 0..) |*s, i| s.* = specials[i % specials.len];
        for (m.zeros.?, 0..) |*z, i| z.* = specials[(i + 3) % specials.len];

        @memset(m.planes, 0x00);
        try checkBitExact(alloc, &m.mat, aq, sa, &.{ 0.125, 0.0, 3.0, 1e-3 });
        @memset(m.planes, 0xFF);
        try checkBitExact(alloc, &m.mat, aq, sa, &.{ 0.125, 0.0, 3.0, 1e-3 });
        rand.bytes(m.planes);
        try checkBitExact(alloc, &m.mat, aq, sa, &.{ 1.0, 0.5, 0.0, 2.0 });
        @memset(aq, 0);
        @memset(sa, 0);
        try checkBitExact(alloc, &m.mat, aq, sa, &.{ 0.0, 0.0, 0.0, 0.0 });
    }

    // Single non-zero + tail shapes
    {
        const ms = [_]usize{ 1, 3, 7, 8, 9, 31, 32, 33, 39 };
        const ks = [_]usize{ 1, 17, 63, 64, 65, 127, 129, 255, 513 };
        for (ms) |M| for (ks) |K| {
            const ng = numGroups(K);
            const w = try alloc.alloc(f32, M * K);
            defer alloc.free(w);
            const x = try alloc.alloc(f32, K);
            defer alloc.free(x);
            const aq = try alloc.alloc(i8, ng * 128);
            defer alloc.free(aq);
            const sa = try alloc.alloc(i32, 2 * ng);
            defer alloc.free(sa);
            const asc = try alloc.alloc(f32, 2 * ng);
            defer alloc.free(asc);
            for (w) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
            for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
            zinc_quantize_act_g64(x.ptr, K, aq.ptr, sa.ptr, asc.ptr);
            var m = try OwnedBp3.init(alloc, M, K, false);
            defer m.deinit();
            quarry_bp3_quantize_matrix(w.ptr, M, K, false, m.mat.planes, m.mat.scales_f16, null);
            try checkBitExact(alloc, &m.mat, aq, sa, asc);
        };
    }
}
