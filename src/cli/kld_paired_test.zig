//! Paired bootstrap: coverage on a known distribution, identical candidates, JSON.
const std = @import("std");
const t = std.testing;
const paired = @import("kld_paired.zig");
const topk = @import("kld_topk.zig");
const engine = @import("../engine/model.zig");
const kld = @import("kld.zig");

test "bootstrap interval covers the true mean at ~95% over many seeds" {
    const a = t.allocator;
    // x ~ N(0.02, 0.25) by Box-Muller; true mean 0.02, sd 0.25 (docs/04 arithmetic)
    var covered: usize = 0;
    const seeds = 400;
    for (0..seeds) |s| {
        var rng = std.Random.DefaultPrng.init(10_000 + @as(u64, @intCast(s)));
        const r = rng.random();
        const xs = try a.alloc(f64, 512);
        defer a.free(xs);
        for (xs) |*x| {
            const uu = @max(r.float(f64), 1e-12);
            const vv = r.float(f64);
            const z = @sqrt(-2 * @log(uu)) * @cos(2 * std.math.pi * vv);
            x.* = 0.02 + 0.25 * z;
        }
        const ci = try paired.bootstrapMean(a, xs, 42, 200);
        // each CI's own seed is fixed; the sample varies, so coverage is over samples
        if (ci.lo <= 0.02 and 0.02 <= ci.hi) covered += 1;
    }
    const frac = @as(f64, @floatFromInt(covered)) / seeds;
    try t.expect(frac > 0.88 and frac < 0.99);
}

test "paired delta of identical candidates is 0 with a tight interval" {
    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    const n = 2000;
    const ka = try al.alloc(f64, n);
    const kb = try al.alloc(f64, n);
    const d = try al.alloc(f64, n);
    var rng = std.Random.DefaultPrng.init(7);
    const r = rng.random();
    for (ka, kb, d) |*x, *y, *dd| {
        x.* = r.float(f64);
        y.* = x.*;
        dd.* = y.* - x.*;
    }
    const pair = try paired.bootstrapPair(al, d, d, 42, 500);
    try t.expectApproxEqAbs(@as(f64, 0), pair[0].mean, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0), pair[0].lo, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0), pair[0].hi, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0), pair[0].sd, 0);
    // a real improvement: B = A - 0.01 on every row is found exactly
    for (d) |*dd| dd.* = -0.01;
    const pair2 = try paired.bootstrapPair(al, d, d, 42, 500);
    try t.expectApproxEqAbs(@as(f64, -0.01), pair2[0].mean, 1e-12);
    try t.expect(pair2[0].hi < 0);
}

test "requiredRows sizes a 0.005 delta; block bootstrap and report JSON" {
    try t.expectEqual(@as(usize, 0), paired.requiredRows(0));
    // sd 0.25: (1.96*0.25/0.0025)^2 = 38,416 rows for a half-width of 0.0025
    try t.expectEqual(@as(usize, 38_415), paired.requiredRows(0.25));
    try t.expect(paired.requiredRows(0.5) > paired.requiredRows(0.25));

    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    var ra: topk.Rows = .{};
    var rb: topk.Rows = .{};
    defer ra.deinit(al);
    defer rb.deinit(al);
    var rng = std.Random.DefaultPrng.init(3);
    const r = rng.random();
    for (0..4) |_| {
        var s_a: f64 = 0;
        var s_b: f64 = 0;
        var st_a: f64 = 0;
        var st_b: f64 = 0;
        for (0..50) |_| {
            const ka = r.float(f64) * 0.1;
            try ra.kl.append(al, ka);
            try rb.kl.append(al, ka * 0.9);
            try ra.top1.append(al, 1);
            try rb.top1.append(al, 1);
            s_a += ka;
            s_b += ka * 0.9;
            st_a += 1;
            st_b += 1;
        }
        try ra.win_sum.append(al, s_a);
        try rb.win_sum.append(al, s_b);
        try ra.win_top1_sum.append(al, st_a);
        try rb.win_top1_sum.append(al, st_b);
        try ra.win_n.append(al, 50);
        try rb.win_n.append(al, 50);
    }
    const rep = try paired.build(al, &.{"prose"}, &.{ra}, &.{rb}, .{
        .experts = "a.q4x",
    }, .{ .experts = "b.q4x" }, 65_536, 42, 500);
    try t.expectEqualStrings("zinc-paired-kl/1", rep.schema);
    try t.expectEqual(@as(usize, 1), rep.domains.len);
    try t.expect(rep.pooled.delta_kl.mean < 0);
    try t.expect(rep.pooled.delta_kl.hi < 0);
    try t.expect(rep.pooled.delta_kl.lo <= rep.pooled.delta_kl.mean and rep.pooled.delta_kl.mean <= rep.pooled.delta_kl.hi);
    try t.expectApproxEqAbs(@as(f64, 0), rep.pooled.delta_top1.mean, 1e-12);
    var w: std.Io.Writer.Allocating = .init(a);
    defer w.deinit();
    try std.json.Stringify.value(rep, .{}, &w.writer);
    const doc = try std.json.parseFromSliceLeaky(struct {
        schema: []const u8,
        seed: u64,
        resamples: usize,
        rows_per_domain: usize,
        a: struct { experts: []const u8 },
        b: struct { experts: []const u8 },
        domains: []struct {
            name: []const u8,
            positions: usize,
            kl_a: f64,
            kl_b: f64,
            delta_kl: struct { mean: f64, lo: f64, hi: f64, sd: f64, se: f64, block_lo: f64, block_hi: f64 },
            delta_top1: struct { mean: f64 },
            required_rows: usize,
        },
    }, al, w.written(), .{ .ignore_unknown_fields = true });
    try t.expectEqualStrings("a.q4x", doc.a.experts);
    try t.expectEqual(@as(usize, 200), doc.domains[0].positions);
    try t.expect(doc.domains[0].delta_kl.lo <= doc.domains[0].delta_kl.mean);
    try t.expect(doc.domains[0].delta_kl.hi >= doc.domains[0].delta_kl.mean);
}

test "paired end to end on the tiny model: same file twice is delta 0" {
    const io = t.io;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = engine.testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = engine.testdata.model });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"a":231,"b":101,"c":88,"d":175,"e":303,"f":257,"g":283,"h":173},"merges":[]}}
    });
    try tmp.dir.createDirPath(io, "kl");
    var txt: [96]u8 = undefined;
    for (0..12) |i| @memcpy(txt[i * 8 ..][0..8], "abcdefgh");
    try tmp.dir.writeFile(io, .{ .sub_path = "kl/code.txt", .data = &txt });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    const p = struct {
        fn f(al: std.mem.Allocator, d: []const u8, n: []const u8) []const u8 {
            return std.fs.path.join(al, &.{ d, n }) catch unreachable;
        }
    }.f;
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try t.expectEqual(0, try @import("quant.zig").run(io, gpa, a, &.{ "--model", dir, "--out", p(a, dir, "experts.q4x"), "--threads", "1" }, &out.writer));
    const common = [_][]const u8{ "--threads", "1", "--gpu", "off", "--batch", "7" };
    try t.expectEqual(0, try kld.run(io, gpa, a, &([_][]const u8{ "--model", dir, "--texts", p(a, dir, "kl"), "--save-topk", p(a, dir, "ref"), "--window", "40", "--topk", "16" } ++ common), &out.writer));
    out.clearRetainingCapacity();
    const json = p(a, dir, "paired.json");
    try t.expectEqual(0, try kld.run(io, gpa, a, &([_][]const u8{ "--model", dir, "--experts-a", p(a, dir, "experts.q4x"), "--experts-b", p(a, dir, "experts.q4x"), "--ref-topk", p(a, dir, "ref"), "--json", json, "--rows", "40", "--resamples", "200" } ++ common), &out.writer));
    try t.expect(std.mem.indexOf(u8, out.written(), "paired KL") != null);
    const body = try tmp.dir.readFileAlloc(io, "paired.json", a, .limited(1 << 20));
    const v = try std.json.parseFromSliceLeaky(struct {
        schema: []const u8,
        domains: []struct { name: []const u8, positions: usize, delta_kl: struct { mean: f64, lo: f64, hi: f64 } },
        pooled: struct { delta_kl: struct { mean: f64, lo: f64, hi: f64 } },
    }, a, body, .{ .ignore_unknown_fields = true });
    try t.expectEqualStrings("zinc-paired-kl/1", v.schema);
    try t.expectEqual(@as(usize, 40), v.domains[0].positions);
    try t.expectApproxEqAbs(@as(f64, 0), v.pooled.delta_kl.mean, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0), v.pooled.delta_kl.lo, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0), v.pooled.delta_kl.hi, 1e-9);
}

test "paired: --experts-a none is BF16 experts; --bf16-layer lines up; PLE recode toggles; load-time env refused" {
    const io = t.io;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = engine.testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = engine.testdata.model });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = engine.testdata.tokenizer });
    try tmp.dir.createDirPath(io, "kl");
    var txt: [96]u8 = undefined;
    for (0..12) |i| @memcpy(txt[i * 8 ..][0..8], "abcdefgh");
    try tmp.dir.writeFile(io, .{ .sub_path = "kl/code.txt", .data = &txt });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    const p = struct {
        fn f(al: std.mem.Allocator, d: []const u8, n: []const u8) []const u8 {
            return std.fs.path.join(al, &.{ d, n }) catch unreachable;
        }
    }.f;
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    const xd = engine.testdata;
    _ = xd;
    try t.expectEqual(0, try @import("quant.zig").run(io, gpa, a, &.{ "--model", dir, "--out", p(a, dir, "experts.q4x"), "--threads", "1" }, &out.writer));
    const common = [_][]const u8{ "--threads", "1", "--gpu", "off", "--batch", "7" };
    try t.expectEqual(0, try kld.run(io, gpa, a, &([_][]const u8{ "--model", dir, "--texts", p(a, dir, "kl"), "--save-topk", p(a, dir, "ref"), "--window", "40", "--topk", "16" } ++ common), &out.writer));
    const run2 = struct {
        fn f(al: std.mem.Allocator, io2: std.Io, g: std.mem.Allocator, args: []const []const u8, o: *std.Io.Writer.Allocating) !struct { rc: u8, body: []const u8 } {
            o.clearRetainingCapacity();
            const rc = try kld.run(io2, g, al, args, &o.writer);
            const body = o.written();
            return .{ .rc = rc, .body = body };
        }
    }.f;
    const rows = [_][]const u8{ "--rows", "40", "--resamples", "200" };
    // BF16 experts score the reference itself: KL ~0 (exact rows), and below quantized
    var r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts-a", "none", "--experts-b", p(a, dir, "experts.q4x"), "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "n.json") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    const v = try std.json.parseFromSliceLeaky(struct {
        pooled: struct { kl_a: f64, kl_b: f64, delta_kl: struct { mean: f64 } },
    }, a, try tmp.dir.readFileAlloc(io, "n.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    try t.expect(v.pooled.kl_a < 1e-6);
    try t.expect(v.pooled.kl_b > v.pooled.kl_a);
    _ = &r;
    // --bf16-layer on every layer: packaged candidate = BF16 experts, delta 0 lines up
    // (layer 2 is the PLE layer; all five layers here)
    r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts-a", "none", "--experts-b", p(a, dir, "experts.q4x"), "--bf16-layer", "0,1,2,3,4", "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "bl.json") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    const vb = try std.json.parseFromSliceLeaky(struct {
        pooled: struct { delta_kl: struct { mean: f64 } },
    }, a, try tmp.dir.readFileAlloc(io, "bl.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    try t.expectApproxEqAbs(@as(f64, 0), vb.pooled.delta_kl.mean, 1e-9);
    // PLE recode between candidates: q4 rows cost >0 KL against the BF16-rows reference
    r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts", p(a, dir, "experts.q4x"), "--env-a", "ZINC_PLE_CODEC=bf16", "--env-b", "ZINC_PLE_CODEC=q4", "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "ple.json") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    const vp = try std.json.parseFromSliceLeaky(struct {
        pooled: struct { kl_a: f64, kl_b: f64, delta_kl: struct { mean: f64, lo: f64, hi: f64 } },
    }, a, try tmp.dir.readFileAlloc(io, "ple.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    try t.expect(vp.pooled.delta_kl.mean > 0);
    try t.expect(vp.pooled.kl_b > vp.pooled.kl_a);
    _ = &r;
    defer _ = kld.setEnvPair("ZINC_PLE_CODEC=<unset>");
    // load-time switch refused (usage), never scored twice
    r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts", p(a, dir, "experts.q4x"), "--env-a", "ZINC_GPU_WEIGHTS=bf16", "--env-b", "ZINC_GPU_WEIGHTS=q8", "--ref-topk", p(a, dir, "ref") } ++ rows ++ common), &out);
    try t.expectEqual(1, r.rc);
    try t.expect(std.mem.indexOf(u8, r.body, "read at load") != null);
    _ = &r;
}

test "review: --bf16-layer one layer closes part of the gap; PLE state resets; env-pair --bf16-layer acts; both-none refused" {
    const io = t.io;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = engine.testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = engine.testdata.model });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = engine.testdata.tokenizer });
    try tmp.dir.createDirPath(io, "kl");
    var txt: [96]u8 = undefined;
    for (0..12) |i| @memcpy(txt[i * 8 ..][0..8], "abcdefgh");
    try tmp.dir.writeFile(io, .{ .sub_path = "kl/code.txt", .data = &txt });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    const p = struct {
        fn f(al: std.mem.Allocator, d: []const u8, n: []const u8) []const u8 {
            return std.fs.path.join(al, &.{ d, n }) catch unreachable;
        }
    }.f;
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try t.expectEqual(0, try @import("quant.zig").run(io, gpa, a, &.{ "--model", dir, "--out", p(a, dir, "experts.q4x"), "--threads", "1" }, &out.writer));
    const common = [_][]const u8{ "--threads", "1", "--gpu", "off", "--batch", "7" };
    try t.expectEqual(0, try kld.run(io, gpa, a, &([_][]const u8{ "--model", dir, "--texts", p(a, dir, "kl"), "--save-topk", p(a, dir, "ref"), "--window", "40", "--topk", "16" } ++ common), &out.writer));
    const run2 = struct {
        fn f(al: std.mem.Allocator, io2: std.Io, g: std.mem.Allocator, args: []const []const u8, o: *std.Io.Writer.Allocating) !struct { rc: u8, body: []const u8 } {
            o.clearRetainingCapacity();
            const rc = try kld.run(io2, g, al, args, &o.writer);
            return .{ .rc = rc, .body = o.written() };
        }
    }.f;
    const rows = [_][]const u8{ "--rows", "40", "--resamples", "200" };
    const Pooled = struct { pooled: struct { kl_a: f64, kl_b: f64, delta_kl: struct { mean: f64, lo: f64, hi: f64 } } };
    // baseline: none vs packaged (no bf16-layer)
    var r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts-a", "none", "--experts-b", p(a, dir, "experts.q4x"), "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "base.json") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    const base = try std.json.parseFromSliceLeaky(Pooled, a, try tmp.dir.readFileAlloc(io, "base.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    // one layer BF16 in BOTH candidates: B's KL must drop strictly (layer contributes)
    // but stay above A's ~0; delta must shrink vs baseline.
    r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts-a", "none", "--experts-b", p(a, dir, "experts.q4x"), "--bf16-layer", "0", "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "l0.json") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    const l0 = try std.json.parseFromSliceLeaky(Pooled, a, try tmp.dir.readFileAlloc(io, "l0.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    try t.expect(l0.pooled.kl_a < 1e-6);
    try t.expect(l0.pooled.kl_b < base.pooled.kl_b); // layer 0 BF16 must help B
    try t.expect(l0.pooled.delta_kl.mean < base.pooled.delta_kl.mean);
    try t.expect(l0.pooled.delta_kl.mean > 0); // other layers still quantized
    // env-pair --bf16-layer all layers + PLE bf16 vs q4: kl_b must move vs no-layer run
    r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts", p(a, dir, "experts.q4x"), "--env-a", "ZINC_PLE_CODEC=bf16", "--env-b", "ZINC_PLE_CODEC=q4", "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "ple0.json") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    const ple0 = try std.json.parseFromSliceLeaky(Pooled, a, try tmp.dir.readFileAlloc(io, "ple0.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts", p(a, dir, "experts.q4x"), "--env-a", "ZINC_PLE_CODEC=bf16", "--env-b", "ZINC_PLE_CODEC=q4", "--bf16-layer", "0,1,2,3,4", "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "ple1.json") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    const ple1 = try std.json.parseFromSliceLeaky(Pooled, a, try tmp.dir.readFileAlloc(io, "ple1.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    // with all experts BF16, B differs from A only by PLE q4; both kl_a and delta must change vs ple0 (which had shared quantized experts truth)
    try t.expect(@abs(ple1.pooled.kl_a - ple0.pooled.kl_a) > 1e-9 or @abs(ple1.pooled.delta_kl.mean - ple0.pooled.delta_kl.mean) > 1e-9);
    try t.expect(ple1.pooled.kl_a < ple0.pooled.kl_a); // BF16 experts closer to ref than shared quantized
    // reversed PLE pair: A=q4, B=bf16 must give delta < 0 (proves A really recoded bf16, B really reset)
    r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts", p(a, dir, "experts.q4x"), "--env-a", "ZINC_PLE_CODEC=q4", "--env-b", "ZINC_PLE_CODEC=bf16", "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "rev.json") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    const rev = try std.json.parseFromSliceLeaky(Pooled, a, try tmp.dir.readFileAlloc(io, "rev.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    try t.expect(rev.pooled.delta_kl.mean < 0);
    try t.expect(rev.pooled.kl_a > rev.pooled.kl_b);
    // both none refused
    r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts-a", "none", "--experts-b", "none", "--ref-topk", p(a, dir, "ref") } ++ rows ++ common), &out);
    try t.expectEqual(1, r.rc);
    try t.expect(std.mem.indexOf(u8, r.body, "cannot both be none") != null);
    _ = &r;
    defer _ = kld.setEnvPair("ZINC_PLE_CODEC=<unset>");
}

test "review: a .qch head beside candidate B's file does not leak onto the none candidate" {
    // load.experts attaches <file>.qch to model.qch; the none candidate must
    // score BF16 experts bare. With the leak, KL_A (none vs the BF16 reference)
    // is the head's distortion, not ~0.
    const io = t.io;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = engine.testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = engine.testdata.model });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = engine.testdata.tokenizer });
    try tmp.dir.createDirPath(io, "kl");
    var txt: [96]u8 = undefined;
    for (0..12) |i| @memcpy(txt[i * 8 ..][0..8], "abcdefgh");
    try tmp.dir.writeFile(io, .{ .sub_path = "kl/code.txt", .data = &txt });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    const p = struct {
        fn f(al: std.mem.Allocator, d: []const u8, n: []const u8) []const u8 {
            return std.fs.path.join(al, &.{ d, n }) catch unreachable;
        }
    }.f;
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try t.expectEqual(0, try @import("quant.zig").run(io, gpa, a, &.{ "--model", dir, "--out", p(a, dir, "experts.q4x"), "--threads", "1" }, &out.writer));
    // a bogus rank-1 head with big weights, fingerprinted to this file
    const xb = try tmp.dir.readFileAlloc(io, "experts.q4x", a, .limited(1 << 26));
    const H = 48;
    const qa = try a.alloc(f32, H);
    const qb = try a.alloc(f32, H);
    @memset(qa, 0.5);
    @memset(qb, 0.5);
    const qbytes = try engine.qch_mod.encode(gpa, H, 1, false, engine.qch_mod.filePrint(xb), qa, qb);
    defer gpa.free(qbytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "experts.q4x.qch", .data = qbytes });
    const common = [_][]const u8{ "--threads", "1", "--gpu", "off", "--batch", "7" };
    try t.expectEqual(0, try kld.run(io, gpa, a, &([_][]const u8{ "--model", dir, "--texts", p(a, dir, "kl"), "--save-topk", p(a, dir, "ref"), "--window", "40", "--topk", "16" } ++ common), &out.writer));
    const rc = try kld.run(io, gpa, a, &([_][]const u8{ "--model", dir, "--experts-a", "none", "--experts-b", p(a, dir, "experts.q4x"), "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "qh.json"), "--rows", "40", "--resamples", "200" } ++ common), &out.writer);
    try t.expectEqual(0, rc);
    const v = try std.json.parseFromSliceLeaky(struct {
        pooled: struct { kl_a: f64, kl_b: f64 },
    }, a, try tmp.dir.readFileAlloc(io, "qh.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    try t.expect(v.pooled.kl_a < 1e-6); // none scored bare, not through B's head
    try t.expect(v.pooled.kl_b > v.pooled.kl_a);
}

test "review: --bf16-layer on a package is refused (no BF16 experts to run)" {
    // A package has no BF16 routed experts: --bf16-layer there would silently
    // score the packaged experts twice (delta from experts 0 by construction),
    // the same failure the env-name refusal exists to prevent. Build the widened
    // tiny package (mount_test's widen + bpx.fill), verify it, then run kld with
    // an env pair + --bf16-layer on it: expect refusal, and the KV pair without
    // --bf16-layer still runs (control).
    const io = t.io;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const d = tmp.dir;
    // widened config + weights (hidden 48->128, moe_inter 20->128), as mount_test
    var cfg = try a.dupe(u8, engine.testdata.config);
    cfg = try std.mem.replaceOwned(u8, a, cfg, "\"hidden_size\": 48", "\"hidden_size\": 128");
    cfg = try std.mem.replaceOwned(u8, a, cfg, "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 128");
    const safetensors = @import("../pack/safetensors.zig");
    var ck0 = engine.Checkpoint.init(gpa);
    defer ck0.deinit();
    try ck0.addSafetensors(engine.testdata.model);
    var names: std.ArrayList([]const u8) = .empty;
    var it0 = ck0.map.keyIterator();
    while (it0.next()) |k| try names.append(a, k.*);
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    var hdr: std.Io.Writer.Allocating = .init(a);
    var data: std.ArrayList(u8) = .empty;
    var prng = std.Random.DefaultPrng.init(0x21a);
    try hdr.writer.writeByte('{');
    for (names.items, 0..) |n, i| {
        const tt = ck0.get(n).?;
        const ex = std.mem.indexOf(u8, n, ".mlp.experts.") != null;
        const shape = try a.dupe(usize, tt.shape);
        for (shape) |*dd| dd.* = switch (dd.*) {
            48 => 128,
            192 => 512,
            20, 40 => if (ex) dd.* * 128 / 20 else dd.*,
            else => dd.*,
        };
        const start = data.items.len;
        if (tt.dtype == .i64) try data.appendSlice(a, tt.data) else {
            var count: usize = 1;
            for (shape) |dd| count *= dd;
            for (0..count) |_| {
                const v = safetensors.f32ToBf16(prng.random().floatNorm(f32) * 0.1);
                try data.appendSlice(a, std.mem.asBytes(&v));
            }
        }
        if (i > 0) try hdr.writer.writeByte(',');
        try hdr.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ n, if (tt.dtype == .i64) "I64" else "BF16" });
        try std.json.Stringify.value(shape, .{}, &hdr.writer);
        try hdr.writer.print(",\"data_offsets\":[{d},{d}]}}", .{ start, data.items.len });
    }
    try hdr.writer.writeByte('}');
    const hh = hdr.written();
    const st_bytes = try a.alloc(u8, 8 + hh.len + data.items.len);
    std.mem.writeInt(u64, st_bytes[0..8], hh.len, .little);
    @memcpy(st_bytes[8..][0..hh.len], hh);
    @memcpy(st_bytes[8 + hh.len ..], data.items);
    // Q4ZB experts for the widened weights
    var ck = engine.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(st_bytes);
    var model0 = try engine.Model.init(gpa, &ck, cfg);
    defer model0.deinit();
    const lay = engine.bpx.Layout.forModel(&model0);
    try t.expect(lay.ok());
    const q4zb = try gpa.alignedAlloc(u8, .@"64", lay.fileBytes());
    defer gpa.free(q4zb);
    @memset(q4zb, 0);
    const Sink = struct {
        buf: []u8,
        pub fn put(s: *@This(), at: usize, dd: []const u8) !void {
            @memcpy(s.buf[at..][0..dd.len], dd);
        }
    };
    var sink2: Sink = .{ .buf = q4zb };
    _ = try engine.bpx.fill(gpa, null, &model0, null, false, &sink2, null);
    try d.createDirPath(io, "model");
    try d.writeFile(io, .{ .sub_path = "model/config.json", .data = cfg });
    try d.writeFile(io, .{ .sub_path = "model/model.safetensors", .data = st_bytes });
    try d.writeFile(io, .{ .sub_path = "model/tokenizer.json", .data = engine.testdata.tokenizer });
    try d.writeFile(io, .{ .sub_path = "experts.q4zb", .data = q4zb });
    const root = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    const zb = @import("../zir/build.zig");
    const zv = @import("../zir/verify.zig");
    const pkg = try std.fs.path.join(a, &.{ root, "pkg" });
    const o: zb.Options = .{
        .model_dir = try std.fs.path.join(a, &.{ root, "model" }),
        .experts = try std.fs.path.join(a, &.{ root, "experts.q4zb" }),
        .out_dir = pkg,
        .q8 = true,
        .shard_max = 64 << 10,
        .revision = "0123456789abcdef0123456789abcdef01234567",
    };
    _ = try zb.build(io, gpa, &o, null);
    _ = try zv.verify(io, gpa, pkg, null);
    // a reference for the widened raw model, then the refusal + control runs
    try d.createDirPath(io, "kl");
    var txt: [96]u8 = undefined;
    for (0..12) |i| @memcpy(txt[i * 8 ..][0..8], "abcdefgh");
    try d.writeFile(io, .{ .sub_path = "kl/code.txt", .data = &txt });
    const p = struct {
        fn f(al: std.mem.Allocator, dd: []const u8, n: []const u8) []const u8 {
            return std.fs.path.join(al, &.{ dd, n }) catch unreachable;
        }
    }.f;
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    const common = [_][]const u8{ "--threads", "1", "--gpu", "off", "--batch", "7" };
    const model_dir = try std.fs.path.join(a, &.{ root, "model" });
    try t.expectEqual(0, try kld.run(io, gpa, a, &([_][]const u8{ "--model", model_dir, "--texts", p(a, root, "kl"), "--save-topk", p(a, root, "ref"), "--window", "40", "--topk", "16" } ++ common), &out.writer));
    const run2 = struct {
        fn f(al: std.mem.Allocator, io2: std.Io, g: std.mem.Allocator, args: []const []const u8, o2: *std.Io.Writer.Allocating) !struct { rc: u8, body: []const u8 } {
            o2.clearRetainingCapacity();
            const rc = try kld.run(io2, g, al, args, &o2.writer);
            return .{ .rc = rc, .body = o2.written() };
        }
    }.f;
    const rows = [_][]const u8{ "--rows", "40", "--resamples", "200" };
    // control: KV pair on the package, no --bf16-layer: runs
    var r = try run2(a, io, gpa, &([_][]const u8{ "--model", pkg, "--env-a", "ZINC_KV=bf16", "--env-b", "ZINC_KV=nvfp4", "--ref-topk", p(a, root, "ref") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    _ = &r;
    // the bug: --bf16-layer on a package must be refused (nothing to run BF16)
    r = try run2(a, io, gpa, &([_][]const u8{ "--model", pkg, "--env-a", "ZINC_KV=bf16", "--env-b", "ZINC_KV=nvfp4", "--bf16-layer", "0", "--ref-topk", p(a, root, "ref") } ++ rows ++ common), &out);
    try t.expectEqual(1, r.rc);
    try t.expect(std.mem.indexOf(u8, r.body, "package") != null);
    _ = &r;
    defer _ = kld.setEnvPair("ZINC_PLE_CODEC=<unset>");
    defer _ = kld.setEnvPair("ZINC_KV=<unset>");
}

test "paired: ZINC_QCH=0 vs 1 scores the loaded head off and on; no head file: both score bare" {
    // The QCH acceptance gate is this pair. A: identical to the no-head run (the
    // quantized experts, scored bare); B: differs (the head moves the logits).
    // On current main ZINC_QCH is refused here (read at load) and the loaded head
    // ignores the switch either way, so both candidates score one model twice.
    const io = t.io;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = engine.testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = engine.testdata.model });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = engine.testdata.tokenizer });
    try tmp.dir.createDirPath(io, "kl");
    var txt: [96]u8 = undefined;
    for (0..12) |i| @memcpy(txt[i * 8 ..][0..8], "abcdefgh");
    try tmp.dir.writeFile(io, .{ .sub_path = "kl/code.txt", .data = &txt });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    const p = struct {
        fn f(al: std.mem.Allocator, d: []const u8, n: []const u8) []const u8 {
            return std.fs.path.join(al, &.{ d, n }) catch unreachable;
        }
    }.f;
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try t.expectEqual(0, try @import("quant.zig").run(io, gpa, a, &.{ "--model", dir, "--out", p(a, dir, "experts.q4x"), "--threads", "1" }, &out.writer));
    const xb = try tmp.dir.readFileAlloc(io, "experts.q4x", a, .limited(1 << 26));
    const H = 48;
    const qa = try a.alloc(f32, H);
    const qb = try a.alloc(f32, H);
    @memset(qa, 0.5);
    @memset(qb, 0.5);
    const qbytes = try engine.qch_mod.encode(gpa, H, 1, false, engine.qch_mod.filePrint(xb), qa, qb);
    defer gpa.free(qbytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "experts.q4x.qch", .data = qbytes });
    const common = [_][]const u8{ "--threads", "1", "--gpu", "off", "--batch", "7" };
    try t.expectEqual(0, try kld.run(io, gpa, a, &([_][]const u8{ "--model", dir, "--texts", p(a, dir, "kl"), "--save-topk", p(a, dir, "ref"), "--window", "40", "--topk", "16" } ++ common), &out.writer));
    const run2 = struct {
        fn f(al: std.mem.Allocator, io2: std.Io, g: std.mem.Allocator, args: []const []const u8, o: *std.Io.Writer.Allocating) !struct { rc: u8, body: []const u8 } {
            o.clearRetainingCapacity();
            const rc = try kld.run(io2, g, al, args, &o.writer);
            return .{ .rc = rc, .body = o.written() };
        }
    }.f;
    const rows = [_][]const u8{ "--rows", "40", "--resamples", "200" };
    const Pooled = struct { pooled: struct { kl_a: f64, kl_b: f64, delta_kl: struct { mean: f64 } } };
    // head beside the experts: A (ZINC_QCH=0) is the bare quantized model, B differs
    var r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts", p(a, dir, "experts.q4x"), "--env-a", "ZINC_QCH=0", "--env-b", "ZINC_QCH=1", "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "qch_pair.json") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    const v = try std.json.parseFromSliceLeaky(Pooled, a, try tmp.dir.readFileAlloc(io, "qch_pair.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    try t.expect(@abs(v.pooled.kl_b - v.pooled.kl_a) > 1e-9);
    _ = &r;
    // the same pair at 0/0: A scores exactly the bare quantized experts (delta 0)
    r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts", p(a, dir, "experts.q4x"), "--env-a", "ZINC_QCH=0", "--env-b", "ZINC_QCH=0", "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "qch00.json") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    const v00 = try std.json.parseFromSliceLeaky(Pooled, a, try tmp.dir.readFileAlloc(io, "qch00.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    try t.expectApproxEqAbs(v.pooled.kl_a, v00.pooled.kl_a, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0), v00.pooled.delta_kl.mean, 1e-9);
    _ = &r;
    // no head file: both candidates bare, delta 0
    try std.Io.Dir.cwd().deleteFile(io, p(a, dir, "experts.q4x.qch"));
    r = try run2(a, io, gpa, &([_][]const u8{ "--model", dir, "--experts", p(a, dir, "experts.q4x"), "--env-a", "ZINC_QCH=0", "--env-b", "ZINC_QCH=1", "--ref-topk", p(a, dir, "ref"), "--json", p(a, dir, "qch_nohead.json") } ++ rows ++ common), &out);
    try t.expectEqual(0, r.rc);
    const vn = try std.json.parseFromSliceLeaky(Pooled, a, try tmp.dir.readFileAlloc(io, "qch_nohead.json", a, .limited(1 << 20)), .{ .ignore_unknown_fields = true });
    try t.expectApproxEqAbs(@as(f64, 0), vn.pooled.delta_kl.mean, 1e-9);
    try t.expectApproxEqAbs(vn.pooled.kl_a, v00.pooled.kl_a, 1e-12);
    defer _ = kld.setEnvPair("ZINC_QCH=<unset>");
}
