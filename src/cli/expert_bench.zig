//! `zn bench experts`: the expert phase without a model, random bitplane experts in the real
//! shapes. Decode: expert_decode.zig. Prefill: a 512-token chunk, 8 random experts a token;
//! times one gemv a token against the batched kernels.
const std = @import("std");
const bpx = @import("../engine/bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const Pool = @import("../engine/pool.zig").Pool;
const Gpu = @import("../engine/gpu.zig").Gpu;
const decode = @import("expert_decode.zig");

pub const H = 2048;
pub const I = 512;
const E = 64;
const K = 8;
const N = 512; // prefill chunk

/// threads 0: the engine's default (os.defaultThreads); every logical CPU is timed too.
pub fn run(io: std.Io, gpa: std.mem.Allocator, threads: usize, out: *std.Io.Writer) !u8 {
    var prng = std.Random.DefaultPrng.init(2);
    const rnd = prng.random();
    var bytes_e: usize = 0;
    const ls = try randomLayers(gpa, rnd, &bytes_e);
    try decode.run(io, gpa, rnd, ls, H, I, K * bytes_e, threads, out);
    try rotCost(gpa, rnd, out);
    try prefill(io, gpa, rnd, ls[0], threads, out);
    return 0;
}

/// decode.L layers of E random experts in the real shapes; bytes_e: one expert's bytes.
pub fn randomLayers(gpa: std.mem.Allocator, rnd: std.Random, bytes_e: *usize) ![decode.L]bpx.Layer {
    const scale: u16 = @bitCast(@as(f16, 0.01));
    var ls: [decode.L]bpx.Layer = undefined;
    for (&ls) |*l| {
        const gus = try gpa.alloc(bpx.XMat, E);
        const dns = try gpa.alloc(bpx.XMat, E);
        for (gus, dns) |*g, *d| {
            const gp = try gpa.alignedAlloc(u8, .@"64", 2 * I / 8 * (H / 128) * bp3.tile_bytes + 4); // the kernels read 4 past
            const gs = try gpa.alignedAlloc(u16, .@"64", 2 * I * (H / 128));
            const dp = try gpa.alignedAlloc(u8, .@"64", H / 8 * (I / 128) * q4.tile_bytes);
            const ds = try gpa.alignedAlloc(u16, .@"64", H * (I / 128));
            rnd.bytes(gp);
            rnd.bytes(dp);
            @memset(gs, scale);
            @memset(ds, scale);
            g.* = .init(.bp3, 2 * I, H, gp.ptr, gs.ptr);
            d.* = .init(.q4, H, I, dp.ptr, ds.ptr);
            bytes_e.* = gp.len - 4 + gs.len * 2 + dp.len + ds.len * 2;
        }
        l.* = .{ .gu = gus, .dn = dns };
    }
    return ls;
}

/// Rotated experts' extra work a token (one thread, all of it serial): per layer, x (2048)
/// and h (512) for 8 experts x 2 row parts, each rotated and quantized, less plain quantAct.
fn rotCost(gpa: std.mem.Allocator, rnd: std.Random, out: *std.Io.Writer) !void {
    const rot = @import("../engine/rot.zig");
    const r = try rot.Rot.init(gpa, rot.default_seed, 0, H, I);
    defer r.deinit(gpa);
    var x: [H]f32 align(64) = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32);
    var aq: [H]i8 align(64) = undefined;
    var sum: [H / bpx.ag]i32 = undefined;
    var sc: [H / bpx.ag]f32 = undefined;
    var ns: [2]u64 = undefined;
    for ([_]bool{ false, true }, 0..) |on, k| {
        const reps = 2000;
        const t0 = Gpu.now();
        for (0..reps) |_| {
            var v = x;
            bpx.quantRot(if (on) r.gu else null, &v, &aq, &sum, &sc);
            for (0..2 * K) |_| {
                var h: [I]f32 align(64) = x[0..I].*;
                bpx.quantRot(if (on) r.dn else null, &h, aq[0..I], sum[0 .. I / bpx.ag], sc[0 .. I / bpx.ag]);
            }
        }
        ns[k] = (Gpu.now() - t0) / reps;
    }
    const extra = @as(f64, @floatFromInt(ns[1] -| ns[0])) / 1e3;
    try out.print("rotation: {d:.2} us a layer more than plain quantization (FWHT 2048 + 16 x 512, one thread; x40 layers = {d:.3} ms a token)\n", .{ extra, extra * 40 / 1e3 });
    try out.flush();
}

/// The prefill expert phase of one 512-token chunk and layer, as moe.bpBatch runs it.
fn prefill(io: std.Io, gpa: std.mem.Allocator, rnd: std.Random, l: bpx.Layer, want: usize, out: *std.Io.Writer) !void {
    const G = comptime bpx.actGroups(H);
    const aqx = try gpa.alignedAlloc(i8, .@"64", N * H);
    const sumx = try gpa.alloc(i32, N * G);
    const scx = try gpa.alloc(f32, N * G);
    const x = try gpa.alloc(f32, H);
    for (0..N) |t| {
        for (x) |*v| v.* = rnd.floatNorm(f32);
        bpx.quantAct(x, aqx[t * H ..][0..H], sumx[t * G ..][0..G], scx[t * G ..][0..G]);
    }
    const slot_y = try gpa.alloc(f32, N * K * H);
    const order = try gpa.alloc(u32, N * K);
    var start: [E + 1]u32 = undefined;
    const Job = struct {
        l: bpx.Layer,
        aqx: []const i8,
        sumx: []const i32,
        scx: []const f32,
        slot_y: []f32,
        order: []const u32,
        start: *const [E + 1]u32,
        fn work(p: *anyopaque, e: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            var ap: [bpx.max_tokens][*]const i8 = undefined;
            var sp: [bpx.max_tokens][*]const i32 = undefined;
            var sc: [bpx.max_tokens][*]const f32 = undefined;
            var yp: [bpx.max_tokens][*]f32 = undefined;
            var slots = j.order[j.start[e]..j.start[e + 1]];
            while (slots.len > 0) {
                const nt = @min(slots.len, bpx.max_tokens);
                for (slots[0..nt], 0..) |slot, i| {
                    const t = slot / K;
                    ap[i] = j.aqx[t * H ..].ptr;
                    sp[i] = j.sumx[t * G ..].ptr;
                    sc[i] = j.scx[t * G ..].ptr;
                    yp[i] = j.slot_y[slot * H ..].ptr;
                }
                bpx.expertTokens(j.l, e, ap[0..nt], sp[0..nt], sc[0..nt], I, yp[0..nt], .prefill);
                slots = slots[nt..];
            }
        }
    };
    var job: Job = .{ .l = l, .aqx = aqx, .sumx = sumx, .scx = scx, .slot_y = slot_y, .order = order, .start = &start };
    const macs: f64 = N * K * 3 * H * I;
    try out.print("prefill expert phase: {d}-token chunk, {d} of {d} random experts a token ({d:.1} GMAC a chunk-layer)\n", .{ N, K, E, macs / 1e9 });
    const saved = bpx.gemm_min;
    defer bpx.gemm_min = saved;
    // crossover: one thread, one expert (a different one each time) over nt tokens
    try out.print("  one expert, one thread, us (gemv a token / batched):", .{});
    for (1..9) |nt| {
        var ap: [8][*]const i8 = undefined;
        var sp: [8][*]const i32 = undefined;
        var cp: [8][*]const f32 = undefined;
        var yp: [8][*]f32 = undefined;
        for (0..nt) |t| {
            ap[t] = aqx[t * H ..].ptr;
            sp[t] = sumx[t * G ..].ptr;
            cp[t] = scx[t * G ..].ptr;
            yp[t] = slot_y[t * H ..].ptr;
        }
        var us: [2]f64 = undefined;
        for ([_]usize{ bpx.max_tokens + 1, 1 }, 0..) |gmin, i| {
            bpx.gemm_min = gmin;
            const reps = 200;
            const t0 = Gpu.now();
            for (0..reps) |r| bpx.expertTokens(l, (r * 7) % E, ap[0..nt], sp[0..nt], cp[0..nt], I, yp[0..nt], .prefill);
            us[i] = @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3 / reps;
        }
        try out.print(" {d}: {d:.0}/{d:.0}", .{ nt, us[0], us[1] });
    }
    try out.print("\n", .{});
    for (decode.threadCounts(want)) |threads| {
        if (threads == 0) continue;
        const pool = try Pool.create(gpa, io, threads);
        defer pool.destroy();
        for ([_]usize{ bpx.max_tokens + 1, 2, 4, 8 }) |gmin| {
            bpx.gemm_min = gmin;
            const layers = 30;
            var t0: u64 = 0;
            for (0..layers + 3) |li| {
                route(rnd, order, &start);
                if (li == 3) t0 = Gpu.now();
                pool.run(E, &job, Job.work);
            }
            const us = @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3 / layers;
            if (gmin > bpx.max_tokens) {
                try out.print("  {d:>2} threads, one gemv a token:   ", .{threads});
            } else try out.print("  {d:>2} threads, batched from {d} tokens:", .{ threads, gmin });
            try out.print(" {d:>8.0} us a chunk-layer ({d:>6.1} GMAC/s)\n", .{ us, macs / us / 1e3 });
            try out.flush();
        }
    }
}

/// K distinct random experts for each of N tokens, the slots grouped by expert.
fn route(rnd: std.Random, order: []u32, start: *[E + 1]u32) void {
    var sel: [N * K]u32 = undefined;
    for (0..N) |t| pick(rnd, sel[t * K ..][0..K]);
    @memset(start, 0);
    for (sel) |e| start[e + 1] += 1;
    for (1..E + 1) |e| start[e] += start[e - 1];
    var next: [E]u32 = start[0..E].*;
    for (sel, 0..) |e, slot| {
        order[next[e]] = @intCast(slot);
        next[e] += 1;
    }
}

fn pick(rnd: std.Random, sel: *[K]u32) void {
    decode.pick(rnd, E, sel);
}

test {
    _ = decode;
}
