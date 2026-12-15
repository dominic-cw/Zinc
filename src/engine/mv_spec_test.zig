const std = @import("std");
const testing = std.testing;
const Mat = @import("mat.zig").Mat;
const Gpu = @import("gpu.zig").Gpu;
const spec = @import("mv_spec.zig");
const descr = @import("descr.zig");
const sf = @import("../pack/safetensors.zig");

test "int8 mirror kernels are in both PTX builds" {
    // the branch claimed regenerated PTX while these were absent (null launched)
    inline for (.{ @embedFile("../gpu/matvec.ptx"), @embedFile("../gpu/matvec_sm61.ptx") }) |ptx| {
        for ([_][]const u8{ ".entry k_attn_attend8(", ".entry k_i8_rows(", ".entry k_attn_prepq(" }) |name| {
            try testing.expect(std.mem.indexOf(u8, ptx, name) != null);
        }
    }
}

test "the matvec instance list is what the descriptors generate" {
    const mv_gen = @import("mv_gen.zig");
    const text = mv_gen.render(&descr.all);
    try testing.expectEqualStrings(text.slice(), @embedFile("../gpu/mv_spec_instances.inc"));
}

test "every descriptor shape has its kernels in both PTX builds" {
    inline for (.{ @embedFile("../gpu/matvec.ptx"), @embedFile("../gpu/matvec_sm61.ptx") }) |ptx| {
        inline for (descr.all) |d| {
            inline for (comptime d.shapes()) |s| {
                for ([_]spec.Fmt{ .q8q8, .q8g, .bf16, .q6q8, .q4q8 }) |f| {
                    for (spec.choices(f, s.cols)) |t| {
                        inline for ([_][]const u8{ "mvs", "mms" }) |kind| {
                            var buf: [64]u8 = undefined;
                            const name = try std.fmt.bufPrint(&buf, ".entry {s}_{s}_{d}_{d}(", .{ kind, @tagName(f), s.cols, t });
                            try testing.expect(std.mem.indexOf(u8, ptx, name) != null);
                        }
                    }
                }
            }
        }
    }
}

test "every (width, T, RW) matvec is in both PTX builds" {
    inline for (.{ @embedFile("../gpu/matvec.ptx"), @embedFile("../gpu/matvec_sm61.ptx") }) |ptx| {
        inline for (descr.all) |d| inline for (comptime d.widths()) |w| {
            for ([_]spec.Fmt{ .q8q8, .q8g, .bf16, .q6q8, .q4q8 }) |f| for (spec.choices(f, w)) |t| for (spec.rwChoices(f, w, t)) |rw| {
                var buf: [64]u8 = undefined;
                const name = if (rw > 1)
                    try std.fmt.bufPrint(&buf, ".entry mvs_{s}_{d}_{d}_r{d}(", .{ @tagName(f), w, t, rw })
                else
                    try std.fmt.bufPrint(&buf, ".entry mvs_{s}_{d}_{d}(", .{ @tagName(f), w, t });
                try testing.expect(std.mem.indexOf(u8, ptx, name) != null);
            };
        };
    }
}

/// A kernel's 16-byte loads, single-byte loads from shared memory, and calls.
const Mix = struct { v4: usize = 0, b8: usize = 0, calls: usize = 0 };

/// Every kernel's Mix in a PTX module, in one pass.
fn mixes(a: std.mem.Allocator, ptx: []const u8) !std.StringHashMapUnmanaged(Mix) {
    var m: std.StringHashMapUnmanaged(Mix) = .empty;
    var name: ?[]const u8 = null;
    var k: Mix = .{};
    var lines = std.mem.tokenizeScalar(u8, ptx, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, ".entry ")) |i| {
            const rest = line[i + 7 ..];
            name = rest[0 .. std.mem.indexOfScalar(u8, rest, '(') orelse rest.len];
            k = .{};
            continue;
        }
        const n = name orelse continue;
        if (line[0] == '}') {
            try m.put(a, n, k);
            name = null;
            continue;
        }
        var words = std.mem.tokenizeAny(u8, line, " \t");
        const op = words.next() orelse continue;
        k.calls += @intFromBool(std.mem.startsWith(u8, op, "call"));
        if (!std.mem.startsWith(u8, op, "ld.")) continue;
        k.v4 += @intFromBool(std.mem.indexOf(u8, op, ".v4.") != null);
        if (std.mem.startsWith(u8, op, "ld.shared.")) for ([_][]const u8{ ".b8", ".u8", ".s8" }) |s| {
            k.b8 += @intFromBool(std.mem.endsWith(u8, op, s));
        };
    }
    return m;
}

test "the one-block-per-SM kernels stay at half threads with two blocks an SM" {
    // D4 (audits/1211-gpu.md): 32 blocks x 1024/512 threads is 1.6 waves on 20 SMs;
    // __launch_bounds__(512, 2) / (256, 2) in matvec.cu puts them in one wave. A rebuild
    // that loses the bounds (stale PTX) must fail here. (k_gdn_head1n stays at 512: its
    // 64 registers already fit two blocks an SM.)
    for ([_][]const u8{ @embedFile("../gpu/matvec.ptx"), @embedFile("../gpu/matvec_sm61.ptx") }) |ptx| {
        for ([_][2][]const u8{ .{ "k_hc_up_mix", ".maxntid 512" }, .{ "k_gdn_conv_head1n", ".maxntid 256" } }) |e| {
            var buf: [64]u8 = undefined;
            const at = std.mem.indexOf(u8, ptx, try std.fmt.bufPrint(&buf, ".entry {s}(", .{e[0]})) orelse return error.NoKernel;
            const seg = ptx[at..][0..@min(2000, ptx.len - at)];
            try testing.expect(std.mem.indexOf(u8, seg, e[1]) != null);
            try testing.expect(std.mem.indexOf(u8, seg, ".minnctapersm 2") != null);
        }
    }
}

test "the sm_61 PTX keeps nvcc's 16-byte loads and inlining in the matvecs and GEMMs" {
    // clang lost int4's alignment on shared tiles (a byte at a time: GEMMs 4-14x slower),
    // copied uint4s as 8-byte halves, and left mvsQ8G's lambda a call with its weights on
    // the stack (matvec.cu AL, zu4, ZI); nvcc's PTX is the yardstick
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const nv = try mixes(arena.allocator(), @embedFile("../gpu/matvec.ptx"));
    const p61 = try mixes(arena.allocator(), @embedFile("../gpu/matvec_sm61.ptx"));
    const named = [_][]const u8{ "mm_q8q8", "k_xpf_gu", "k_xpf_dn", "k_xloop_copy", "vg_ref_bf16", "vg_ref_f16", "vg_ref_f32" };
    var n: usize = 0;
    var it = p61.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        const listed = for (named) |s| {
            if (std.mem.eql(u8, k, s)) break true;
        } else std.mem.startsWith(u8, k, "mvs_") or std.mem.startsWith(u8, k, "mms_");
        if (!listed) continue;
        const want = nv.get(k) orelse return error.NoNvccTwin;
        const got = e.value_ptr.*;
        if (got.v4 < want.v4 or got.calls > want.calls or got.b8 > 8) { // (k_xpf_gu's bit planes: 3 bytes)
            std.debug.print("{s}: sm_61 {any}, nvcc {any}\n", .{ k, got, want });
            return error.NarrowerThanNvcc;
        }
        n += 1;
    }
    try testing.expect(n > 100);
}

fn wide(ptx: []const u8, name: []const u8) ![3]usize {
    var buf: [64]u8 = undefined;
    const at = std.mem.indexOf(u8, ptx, try std.fmt.bufPrint(&buf, ".entry {s}(", .{name})) orelse return error.NoKernel;
    const end = std.mem.indexOfPos(u8, ptx, at, "\n}") orelse return error.NoKernel;
    var n: [3]usize = .{ 0, 0, 0 }; // v4 loads, v2 loads, calls
    var lines = std.mem.tokenizeScalar(u8, ptx[at..end], '\n');
    while (lines.next()) |line| {
        var words = std.mem.tokenizeAny(u8, line, " \t");
        const op = words.next() orelse continue;
        if (std.mem.startsWith(u8, op, "ld.")) {
            if (std.mem.indexOf(u8, op, ".v4.") != null) n[0] += 1;
            if (std.mem.indexOf(u8, op, ".v2.") != null) n[1] += 1;
        }
        if (std.mem.startsWith(u8, op, "call.")) n[2] += 1;
    }
    return n;
}

test "the sm_61 PTX keeps nvcc's wide loads and inlining in the decode kernels" {
    // k_xe_mv/k_xloop_mv (xeRows in xexact.cuh): clang read the BP3 tiles a word at a time
    // (48 v2 loads) where nvcc takes int2 pairs (120); hoisting hr's branch (clang-only)
    // gives 88. The rest of nvcc's v2 count is it re-loading BP3's middle word overlapped
    // in both halves, not fewer bytes. k_route*/k_xroute/k_xloop_route called ad_route and
    // k_attn_attend4 called ad_attend under clang (ZI inlines all three).
    for ([_][]const u8{ "k_route", "k_route_n", "k_route_t", "k_route_rows", "k_xroute", "k_xloop_route", "k_attn_attend4", "k_attn_attend8" }) |k| {
        const nv = try wide(@embedFile("../gpu/matvec.ptx"), k);
        const got = try wide(@embedFile("../gpu/matvec_sm61.ptx"), k);
        try testing.expect(got[0] + got[1] >= nv[0] + nv[1] or nv[0] + nv[1] == 0);
        try testing.expect(got[2] <= nv[2]);
    }
    for ([_][]const u8{ "k_xe_mv", "k_xloop_mv" }) |k| {
        const got = try wide(@embedFile("../gpu/matvec_sm61.ptx"), k);
        // v4 counts as 2x v2 (clang upgrades some v2 + scalar pairs to v4)
        try testing.expect(got[0] >= 60 and got[0] * 2 + got[1] >= 60 * 2 + 88 and got[2] == 0);
    }
}

/// y for every T and RW of a shape against the generic kernel: bit for bit at the default T.
fn check(gpu: *Gpu, a: std.mem.Allocator, rnd: std.Random, fmt: spec.Fmt, rows: usize, cols: usize) !void {
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = sf.f32ToBf16(rnd.floatNorm(f32));
    const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    switch (fmt) {
        .q8q8 => try gpu.uploadQ8(m),
        .q8g => try gpu.uploadQ8G(m, 5, true),
        .bf16 => try gpu.upload(m),
        .q6q8, .q4q8 => unreachable, // (q6_dispatch_test)
    }
    const xh = try a.alloc(f32, cols);
    for (xh) |*v| v.* = rnd.floatNorm(f32);
    const x = try gpu.allocF32(cols);
    defer gpu.freeDev(x);
    const y = try gpu.allocF32(rows);
    defer gpu.freeDev(y);
    try gpu.put(x, xh);
    try gpu.quantX(x, cols);
    const want = try a.alloc(f32, rows);
    const got = try a.alloc(f32, rows);
    gpu.spec.off = true;
    try gpu.mvDev(m, x, y);
    try gpu.get(want, y);
    gpu.spec.off = false;
    const tol = 2e-5 * @sqrt(@as(f32, @floatFromInt(cols)));
    const dflt = spec.default(fmt, rows, cols);
    const k: spec.Key = .{ .fmt = fmt, .rows = @intCast(rows), .cols = @intCast(cols) };
    const old = gpu.spec.max_rw;
    defer gpu.spec.max_rw = old;
    for (spec.choices(fmt, cols)) |t| for (spec.rwChoices(fmt, cols, t)) |rw| {
        gpu.spec.max_rw = rw;
        try gpu.spec.tuned.put(gpu.gpa, k, .{ .t = t, .rw = rw });
        gpu.spec.funcs.clearRetainingCapacity();
        try gpu.mvDev(m, x, y);
        try gpu.get(got, y);
        // another order of the same sums: rounding of a sum of cols unit terms
        for (want, got) |w, g| {
            if (t == dflt) try testing.expectEqual(w, g) else try testing.expectApproxEqAbs(w, g, tol + 1e-5 * @abs(w));
        }
    };
    // the multi-row dispatch (mms_): n rows of x through the skinny kernel
    const n = 3;
    const xmh = try a.alloc(f32, n * cols);
    for (xmh, 0..) |*v, i| v.* = if (i < cols) xh[i] else rnd.floatNorm(f32);
    const xm = try gpu.allocF32(n * cols);
    defer gpu.freeDev(xm);
    const ym = try gpu.allocF32(n * rows);
    defer gpu.freeDev(ym);
    try gpu.put(xm, xmh);
    const wantm = try a.alloc(f32, n * rows);
    const gotm = try a.alloc(f32, n * rows);
    gpu.spec.off = true;
    try gpu.mmDev(m, n, xm, ym);
    try gpu.get(wantm, ym);
    gpu.spec.off = false;
    for (spec.choices(fmt, cols)) |t| {
        try gpu.spec.tuned.put(gpu.gpa, k, .{ .t = t }); // (pick looks the one-row key up for multi too)
        gpu.spec.funcs.clearRetainingCapacity();
        try gpu.mmDev(m, n, xm, ym);
        try gpu.get(gotm, ym);
        for (0..n) |r| for (wantm[r * rows ..][0..rows], gotm[r * rows ..][0..rows]) |w, g| {
            if (t == dflt) try testing.expectEqual(w, g) else try testing.expectApproxEqAbs(w, g, tol + 1e-5 * @abs(w));
        };
    }
}

test "specialized matvecs match the generic ones at the model's widths" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (@import("../gpu/hal.zig").vulkan()) return error.SkipZigTest; // (mv_spec.cuh: CUDA's only)
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x5bec);
    gpu.act8 = true;
    gpu.spec.model = &descr.qwen4_35b_a3b;
    defer gpu.dropSlots();
    inline for (comptime descr.qwen4_35b_a3b.shapes()) |s| {
        for ([_]spec.Fmt{ .q8q8, .q8g, .bf16 }) |f| {
            try check(gpu, arena.allocator(), prng.random(), f, s.rows, s.cols);
        }
    }
}

test "q6q8 takes the T of the int8 matvec: tuned or default, one kernel name" {
    var t: spec.Table = .{};
    defer t.deinit(testing.allocator);
    try t.parse(testing.allocator, "q8q8 2048 4096 128\n");
    t.model = &descr.qwen4_35b_a3b;
    const Ctx = struct {
        fn f(_: @This(), _: [*:0]const u8) !@import("../gpu/hal.zig").Func {
            return null;
        }
    };
    const tuned = (try t.pick(testing.allocator, .{ .fmt = .q6q8, .rows = 2048, .cols = 4096 }, Ctx{}, Ctx.f)).?;
    try testing.expectEqual(@as(u16, 128), tuned.t);
    const dflt = (try t.pick(testing.allocator, .{ .fmt = .q6q8, .rows = 12352, .cols = 2048 }, Ctx{}, Ctx.f)).?;
    try testing.expectEqual(spec.default(.q8q8, 12352, 2048), dflt.t);
    _ = (try t.pick(testing.allocator, .{ .fmt = .q6q8, .rows = 12352, .cols = 2048, .multi = true }, Ctx{}, Ctx.f)).?;
    try testing.expectEqualStrings("mms_q6q8_2048_32", t.names.items[t.names.items.len - 1]);
}
