//! attend() over paged KV against the contiguous layout, on random data at the real
//! model's attention shape. Args: [tokens] [selected groups] [threads (0: none)]
//! [page shift]. ZINC_NO_THP=1 turns off huge pages (the contiguous buffer gets them and
//! small pages cannot, which is most of the BF16 gap). Build with --release=fast.
const std = @import("std");
const libc = @import("sys/pc.zig").c;
const attn = @import("engine/attn.zig");
const Config = @import("engine/config.zig").Config;
const Pool = @import("engine/pool.zig").Pool;
const pages = @import("kv/pages.zig");
const nvfp4 = @import("kv/nvfp4.zig");
const int8kv = @import("kv/int8kv.zig");

const nh = 16;
const nkv = 2;
const hd = 256;
const gsz = 4;
const pr_set_thp_disable = 41;

pub fn main(init: std.process.Init) !void {
    if (libc.getenv("ZINC_NO_THP") != null) _ = std.os.linux.prctl(pr_set_thp_disable, 1, 0, 0, 0);
    const alloc = init.arena.allocator();
    var args = init.minimal.args.iterate();
    _ = args.next();
    const n = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else 32768;
    const k = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else n / gsz;
    const threads = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else 0;
    if (args.next()) |s| pages.default_shift = try std.fmt.parseInt(u5, s, 10);
    const pool: ?*Pool = if (threads > 0) try Pool.create(init.gpa, init.io, threads) else null;
    defer if (pool) |p| p.destroy();

    var c: Config = undefined;
    c.num_heads = nh;
    c.num_kv_heads = nkv;
    c.head_dim = hd;
    c.idx_group = gsz;

    var prng = std.Random.DefaultPrng.init(1);
    const r = prng.random();
    const q = try alloc.alloc(f32, nh * hd);
    for (q) |*v| v.* = r.floatNorm(f32);
    // k groups in order, one at random from each of k equal spans (all when k = n / gsz)
    const sel = try alloc.alloc(u32, k);
    const span = n / gsz / k;
    for (sel, 0..) |*s, i| s.* = @intCast(i * span + r.uintLessThan(usize, span));
    const n_vis = k * gsz;
    const w = try alloc.alloc(f32, nh * n_vis);
    const out_c = try alloc.alloc(f32, nh * hd);
    const out_p = try alloc.alloc(f32, nh * hd);

    for ([_][]const u8{ "bf16", "nvfp4", "int8" }) |codec| {
        const rb: usize = if (codec[0] == 'b') 2 * nkv * hd else if (codec[0] == 'n') nkv * nvfp4.rowBytes(hd) else nkv * int8kv.rowBytes(hd);
        const kc = try alloc.alloc(u8, n * rb);
        const vc = try alloc.alloc(u8, n * rb);
        if (codec[0] == 'b') {
            for (std.mem.bytesAsSlice(u16, kc)) |*x| x.* = bf16(r.floatNorm(f32));
            for (std.mem.bytesAsSlice(u16, vc)) |*x| x.* = bf16(r.floatNorm(f32));
        } else {
            var row: [hd]f32 = undefined;
            for (0..n * nkv) |i| for ([_][]u8{ kc, vc }) |buf| {
                for (&row) |*x| x.* = r.floatNorm(f32);
                if (codec[0] == 'n') nvfp4.encodeRow(&row, buf[i * (rb / nkv) ..][0 .. rb / nkv]) else int8kv.encodeRow(&row, buf[i * (rb / nkv) ..][0 .. rb / nkv]);
            };
        }
        var kp = pages.Rows.init(rb);
        var vp = pages.Rows.init(rb);
        for (0..n) |t| {
            @memcpy(try kp.put(init.gpa, t), kc[t * rb ..][0..rb]);
            @memcpy(try vp.put(init.gpa, t), vc[t * rb ..][0..rb]);
        }
        defer kp.deinit(init.gpa);
        defer vp.deinit(init.gpa);

        var best_c: u64 = std.math.maxInt(u64);
        var best_p: u64 = std.math.maxInt(u64);
        for (0..7) |_| {
            var t0 = std.Io.Clock.awake.now(init.io);
            if (codec[0] == 'b') {
                const K: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, kc));
                const V: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, vc));
                attn.attend(attn.Plain(u16), .{ .K = K, .V = V, .kv_dim = nkv * hd, .hd = hd }, &c, pool, sel, n, n, q, w, n_vis, out_c);
            } else if (codec[0] == 'n') attn.attend(attn.Nv4, .{ .K = kc, .V = vc, .stride = rb, .rb = rb / nkv }, &c, pool, sel, n, n, q, w, n_vis, out_c);
            // int8 has no contiguous layout: kernel time is the paged line below.
            best_c = @min(best_c, ns(init.io, t0));
            t0 = std.Io.Clock.awake.now(init.io);
            if (codec[0] == 'b') {
                attn.attend(attn.Paged(u16, .bf16), .of(&kp, &vp, nkv, hd), &c, pool, sel, n, n, q, w, n_vis, out_p);
            } else if (codec[0] == 'n') attn.attend(attn.Paged(u8, .nvfp4), .of(&kp, &vp, nkv, hd), &c, pool, sel, n, n, q, w, n_vis, out_p) else attn.attend(attn.Paged(u8, .int8), .of(&kp, &vp, nkv, hd), &c, pool, sel, n, n, q, w, n_vis, out_p);
            best_p = @min(best_p, ns(init.io, t0));
        }
        // int8's out_c is its previous codec's: compare only where a contiguous twin ran.
        const same = codec[0] == 'i' or std.mem.eql(u8, std.mem.sliceAsBytes(out_c), std.mem.sliceAsBytes(out_p));
        const fc: f64 = @floatFromInt(best_c);
        const fp: f64 = @floatFromInt(best_p);
        const c_desc = if (codec[0] == 'i') "paged only" else "contiguous";
        std.debug.print("{s}: {d} tokens, {d} attended, {d} threads: {s} {d:.3} ms, paged {d:.3} ms ({d:.1}%), {s}\n", .{ codec, n, n_vis, threads, c_desc, fc / 1e6, fp / 1e6, if (codec[0] == 'i') @as(f64, 0) else (fp / fc - 1) * 100, if (same) "same output" else "DIFFERENT OUTPUT" });
        if (!same) return error.OutputDiffers;
    }
}

fn bf16(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)) >> 16);
}

fn ns(io: std.Io, t0: std.Io.Timestamp) u64 {
    return @intCast(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds);
}
