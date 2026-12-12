//! The expert kernels by instruction set, picked once at run time: x86 (AVX-512 + GFNI where
//! the build has it, as before), AVX2 (the v3 kernels in gemv_avx2.c), aarch64 NEON, + SDOT,
//! + SMMLA, and the scalar oracles. Every table gives the oracles' y bit for bit.
//! ZINC_ISA=scalar|x86|avx2|zen5|neon|dot|i8mm forces one.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const builtin = @import("builtin");
const bp2 = @import("../quant/bp2.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const xmat = @import("../engine/xmat.zig");
const Q8Matrix = xmat.Q8Matrix;

pub const Isa = enum { scalar, x86, avx2, zen5, neon, dot, i8mm };

fn Gemv(comptime T: type) type {
    return *const fn (*const T, [*]const i8, [*]const i32, [*]const f32, [*]f32) callconv(.c) void;
}
fn Gemm(comptime T: type) type {
    return ?*const fn (*const T, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) callconv(.c) void;
}
pub const Act = *const fn ([*]const f32, usize, [*]i8, [*]i32, [*]f32) callconv(.c) void;

pub const Table = struct {
    isa: Isa,
    bp2: Gemv(bp2.Bp2Matrix),
    bp3: Gemv(bp3.Bp3Matrix),
    q4: Gemv(q4.Q4Matrix),
    q8: Gemv(Q8Matrix),
    tcq3: Gemv(xmat.TcqMatrix) = xmat.zinc_gemv_tcq3_oracle, // the oracle on aarch64
    // null: one gemv a token
    mm_bp2: Gemm(bp2.Bp2Matrix) = null,
    mm_bp3: Gemm(bp3.Bp3Matrix) = null,
    mm_q4: Gemm(q4.Q4Matrix) = null,
    mm_q8: Gemm(Q8Matrix) = null,
    mm_tcq3: Gemm(xmat.TcqMatrix) = null,
    act: Act = q4.zinc_quantize_act_g64,
};

pub const scalar: Table = .{ .isa = .scalar, .bp2 = xmat.zinc_gemv_bp2g_oracle, .bp3 = bp3.quarry_gemv_bp3_oracle, .q4 = q4.zinc_gemv_q4_oracle, .q8 = xmat.zinc_gemv_q8_oracle };

pub const x86 = struct {
    pub extern "c" fn zinc_gemv_bp2g_avx512(*const bp2.Bp2Matrix, [*]const i8, [*]const i32, [*]const f32, [*]f32) void;
    extern "c" fn zinc_gemv_q8_avx512(*const Q8Matrix, [*]const i8, [*]const i32, [*]const f32, [*]f32) void;
    extern "c" fn zinc_gemm_q8(*const Q8Matrix, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) void;
    extern "c" fn zinc_gemm_bp3(*const bp3.Bp3Matrix, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) void;
    extern "c" fn zinc_gemm_q4(*const q4.Q4Matrix, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) void;
    extern "c" fn zinc_gemm_tcq3(*const xmat.TcqMatrix, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) void;
    // Zen 5 .S (gemv_q4_zen5.S, gemm_zen5.S); the C above stays their oracle
    pub extern "c" fn zinc_gemv_q4_zen5(*const q4.Q4Matrix, [*]const i8, [*]const i32, [*]const f32, [*]f32) void;
    pub extern "c" fn zinc_gemm_q4_zen5(*const q4.Q4Matrix, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) void;
    pub extern "c" fn zinc_gemm_bp2_zen5(*const bp2.Bp2Matrix, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) void;
    pub extern "c" fn zinc_gemm_bp3_zen5(*const bp3.Bp3Matrix, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) void;
    fn bp3Best(m: *const bp3.Bp3Matrix, a: [*]const i8, s: [*]const i32, c: [*]const f32, y: [*]f32) callconv(.c) void {
        bp3.gemvBest(m, a, s, c, y);
    }
    pub extern "c" fn quarry_gemv_bp3_avx2(*const bp3.Bp3Matrix, [*]const i8, [*]const i32, [*]const f32, [*]f32) void;
    extern "c" fn zinc_gemv_bp2g_avx2(*const bp2.Bp2Matrix, [*]const i8, [*]const i32, [*]const f32, [*]f32) void;
    extern "c" fn zinc_gemv_q4_avx2(*const q4.Q4Matrix, [*]const i8, [*]const i32, [*]const f32, [*]f32) void;
    extern "c" fn zinc_gemv_q8_avx2(*const Q8Matrix, [*]const i8, [*]const i32, [*]const f32, [*]f32) void;
    pub extern "c" fn zinc_quantize_act_g64_avx2([*]const f32, usize, [*]i8, [*]i32, [*]f32) void;
    extern "c" fn zinc_gemm_bp3_avx2(*const bp3.Bp3Matrix, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) void;
    extern "c" fn zinc_gemm_q4_avx2(*const q4.Q4Matrix, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) void;
    extern "c" fn zinc_gemm_bp2g_avx2(*const bp2.Bp2Matrix, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) void;
    extern "c" fn zinc_gemm_q8_avx2(*const Q8Matrix, usize, [*]const [*]const i8, [*]const [*]const i32, [*]const [*]const f32, [*]const [*]f32) void;
    fn has(f: std.Target.x86.Feature) bool {
        return std.Target.x86.featureSetHas(builtin.cpu.features, f);
    }
    // the batched BP3/Q4 kernels need what the build assumed before (xmat.gemm_ok)
    const gemm_ok = has(.avx512f) and has(.avx512bw) and has(.avx512vnni) and has(.gfni) and has(.f16c);
    pub const zen5 = gemm_ok and has(.avx512vl) and has(.avx512vbmi) and has(.bmi2) and builtin.os.tag != .windows; // the .S files are SysV asm, dropped on Windows (build.zig)
    pub const avx2_ok = has(.avx2) and has(.f16c) and has(.ssse3);
    const tcq3_ok = has(.avx512f) and has(.avx512bw) and has(.avx512vnni) and has(.avx512vbmi) and has(.f16c); // gemv_tcq_avx512.c's #if
    // the default table for a feature set: x86 where its AVX-512 kernels are real,
    // otherwise avx2_table (the x86 table's gemvs fall back to oracles without them).
    pub fn pickTable(f: std.Target.Cpu.Feature.Set) ?*const Table {
        const h = struct {
            fn has2(s: std.Target.Cpu.Feature.Set, x: std.Target.x86.Feature) bool {
                return std.Target.x86.featureSetHas(s, x);
            }
        }.has2;
        const g = h(f, .avx512f) and h(f, .avx512bw) and h(f, .avx512vnni) and h(f, .gfni) and h(f, .f16c);
        if (g) return &table;
        if (h(f, .avx2) and h(f, .f16c) and h(f, .ssse3)) return &avx2_table;
        return &table;
    }
    /// The zen5 table is never offered on Windows (its .S files are not assembled there).
    pub fn zen5Offered() bool {
        return builtin.os.tag != .windows and zen5;
    }
    pub fn pickForTest(f: std.Target.Cpu.Feature.Set) ?*const Table {
        return pickTable(f);
    }
    pub fn avx2_table_packed() bool {
        return avx2_ok;
    }
    const avx2_table: Table = .{
        .isa = .avx2,
        .bp2 = zinc_gemv_bp2g_avx2,
        .bp3 = quarry_gemv_bp3_avx2,
        .q4 = zinc_gemv_q4_avx2,
        .q8 = zinc_gemv_q8_avx2,
        .tcq3 = xmat.zinc_gemv_tcq3_oracle,
        .mm_bp2 = zinc_gemm_bp2g_avx2,
        .mm_bp3 = zinc_gemm_bp3_avx2,
        .mm_q4 = zinc_gemm_q4_avx2,
        .mm_q8 = zinc_gemm_q8_avx2,
        .act = zinc_quantize_act_g64_avx2,
    };
    const table: Table = .{
        .isa = .x86,
        .bp2 = zinc_gemv_bp2g_avx512, // each falls back to its oracle without AVX-512
        .bp3 = bp3Best,
        .q4 = if (zen5) zinc_gemv_q4_zen5 else q4.zinc_gemv_q4_avx512,
        .q8 = zinc_gemv_q8_avx512,
        .tcq3 = xmat.zinc_gemv_tcq3_avx512, // the oracle without AVX-512 VBMI
        .mm_bp2 = if (zen5) zinc_gemm_bp2_zen5 else null,
        .mm_bp3 = if (zen5) zinc_gemm_bp3_zen5 else if (gemm_ok) zinc_gemm_bp3 else null,
        .mm_q4 = if (zen5) zinc_gemm_q4_zen5 else if (gemm_ok) zinc_gemm_q4 else null,
        .mm_tcq3 = if (gemm_ok) zinc_gemm_tcq3 else null,
        .mm_q8 = zinc_gemm_q8,
    };
    // the .S Q4 gemv and Q4/BP3/BP2 gemm (zen5 builds); the C above stays their oracle
    // the .S files are SysV asm and not built on Windows (build.zig): never name their symbols there
    const asm_table: Table = if (builtin.os.tag == .windows) table else .{
        .isa = .zen5,
        .bp2 = zinc_gemv_bp2g_avx512,
        .bp3 = bp3Best,
        .q4 = zinc_gemv_q4_zen5,
        .q8 = zinc_gemv_q8_avx512,
        .mm_bp2 = zinc_gemm_bp2_zen5,
        .mm_bp3 = zinc_gemm_bp3_zen5,
        .mm_q4 = zinc_gemm_q4_zen5,
        .tcq3 = xmat.zinc_gemv_tcq3_avx512,
        .mm_tcq3 = zinc_gemm_tcq3,
        .mm_q8 = zinc_gemm_q8,
    };
};

fn Arm(comptime sfx: []const u8, comptime isa: Isa) type {
    return struct {
        const table: Table = .{
            .isa = isa,
            .bp2 = @extern(Gemv(bp2.Bp2Matrix), .{ .name = "zinc_gemv_bp2_" ++ sfx }),
            .bp3 = @extern(Gemv(bp3.Bp3Matrix), .{ .name = "zinc_gemv_bp3_" ++ sfx }),
            .q4 = @extern(Gemv(q4.Q4Matrix), .{ .name = "zinc_gemv_q4_" ++ sfx }),
            .q8 = @extern(Gemv(Q8Matrix), .{ .name = "zinc_gemv_q8_" ++ sfx }),
            .mm_bp2 = @extern(Gemm(bp2.Bp2Matrix), .{ .name = "zinc_gemm_bp2_" ++ sfx }),
            .mm_bp3 = @extern(Gemm(bp3.Bp3Matrix), .{ .name = "zinc_gemm_bp3_" ++ sfx }),
            .mm_q4 = @extern(Gemm(q4.Q4Matrix), .{ .name = "zinc_gemm_q4_" ++ sfx }),
            .mm_q8 = @extern(Gemm(Q8Matrix), .{ .name = "zinc_gemm_q8_" ++ sfx }),
            .act = @extern(Act, .{ .name = "zinc_quantize_act_g64_" ++ sfx }),
        };
    };
}

const arm = builtin.cpu.arch == .aarch64;
extern "c" fn zinc_arm_features() c_uint;

/// The tables this CPU can run, fastest first (scalar last).
pub fn available(buf: *[5]*const Table) []*const Table {
    var n: usize = 0;
    if (builtin.cpu.arch == .x86_64) {
        // AVX2 first when this CPU lacks the AVX-512 set the x86 kernels need: there
        // x86.table's gemvs are oracles, so avx2_table must lead, not trail.
        if (!x86.gemm_ok and x86.avx2_table_packed()) {
            buf[n] = &x86.avx2_table;
            n += 1;
        }
        buf[n] = &x86.table;
        n += 1;
        if (x86.zen5Offered()) { // not the default until measured on the real model
            buf[n] = &x86.asm_table;
            n += 1;
        }
        if (x86.avx2_ok and x86.gemm_ok) { // the v3 kernels, still forceable via ZINC_ISA=avx2
            buf[n] = &x86.avx2_table;
            n += 1;
        }
    } else if (arm) {
        const f = zinc_arm_features();
        if (f & 3 == 3) {
            buf[n] = &Arm("i8mm", .i8mm).table;
            n += 1;
        }
        if (f & 1 != 0) {
            buf[n] = &Arm("dot", .dot).table;
            n += 1;
        }
        buf[n] = &Arm("neon", .neon).table;
        n += 1;
    }
    buf[n] = &scalar;
    return buf[0 .. n + 1];
}

var cur: std.atomic.Value(?*const Table) = .init(null);

/// The table in use: the fastest available, or ZINC_ISA's if this CPU has it.
pub fn active() *const Table {
    if (cur.load(.acquire)) |t| return t;
    var buf: [5]*const Table = undefined;
    const all = available(&buf);
    var t = all[0];
    if (libc.getenv("ZINC_ISA")) |want| {
        for (all) |a| if (std.mem.eql(u8, @tagName(a.isa), std.mem.span(want))) {
            t = a;
        };
    }
    cur.store(t, .release);
    return t;
}

/// Use t from now on (tests, benches).
pub fn use(t: *const Table) void {
    cur.store(t, .release);
}

/// The kernel family a table runs, for log lines ("AVX2 kernels").
pub fn label(t: *const Table) []const u8 {
    return switch (t.isa) {
        // without the AVX-512 set in the build, x86's gemvs are the oracles
        .x86 => if (builtin.cpu.arch != .x86_64) "scalar" else if (x86.gemm_ok) "AVX-512" else "scalar",
        .zen5 => "AVX-512 (Zen 5 asm)",
        .avx2 => "AVX2",
        .neon => "NEON",
        .dot => "NEON dot",
        .i8mm => "NEON i8mm",
        .scalar => "scalar",
    };
}

/// Whether t runs tcq3 on the scalar oracle while its other formats have real kernels:
/// only an AVX-512 VBMI build has a tcq3 kernel (AVX2 and NEON run the oracle).
pub fn tcq3Slow(t: *const Table) bool {
    if (std.mem.eql(u8, label(t), "scalar")) return false; // every format is scalar there
    if (builtin.cpu.arch == .x86_64 and (t.isa == .x86 or t.isa == .zen5)) return !x86.tcq3_ok;
    return true;
}

test "tcq3Slow: AVX2 and NEON run tcq3 on the oracle, the all-scalar tables do not count" {
    try std.testing.expect(!tcq3Slow(&scalar));
    if (builtin.cpu.arch == .x86_64) {
        var f = builtin.cpu.features;
        for ([_]std.Target.x86.Feature{ .avx512f, .avx512bw, .avx512vnni, .gfni, .avx512vbmi }) |feat| f.removeFeature(@backingInt(feat));
        for ([_]std.Target.x86.Feature{ .avx2, .f16c, .ssse3 }) |feat| f.addFeature(@backingInt(feat));
        try std.testing.expect(tcq3Slow(x86.pickForTest(f).?)); // its .tcq3 is the oracle
        try std.testing.expectEqual(x86.gemm_ok and !x86.tcq3_ok, tcq3Slow(&x86.table));
    } else if (arm) try std.testing.expect(tcq3Slow(&Arm("neon", .neon).table));
}

test "label names the family each table runs" {
    try std.testing.expectEqualStrings("scalar", label(&scalar));
    if (builtin.cpu.arch != .x86_64) return;
    var f = builtin.cpu.features;
    for ([_]std.Target.x86.Feature{ .avx512f, .avx512bw, .avx512vnni, .gfni, .avx512vbmi }) |feat| f.removeFeature(@backingInt(feat));
    for ([_]std.Target.x86.Feature{ .avx2, .f16c, .ssse3 }) |feat| f.addFeature(@backingInt(feat));
    try std.testing.expectEqualStrings("AVX2", label(x86.pickForTest(f).?));
    try std.testing.expectEqualStrings(if (x86.gemm_ok) "AVX-512" else "scalar", label(&x86.table));
}

test {
    _ = @import("kern_test.zig");
    _ = @import("zen5_test.zig");
}
