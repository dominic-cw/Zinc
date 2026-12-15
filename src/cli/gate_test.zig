//! The gate on the tiny model: references saved over the golden tokens, judged against the
//! same model (passes) and one with a noisy lm_head (fails).
const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const tiny = @import("../engine/testdata.zig");
const kld = @import("kld.zig");
const gate = @import("gate.zig");
const check = gate.check;

test "long gate texts are held out from calib.txt (no shared 200-char window)" {
    const t = testing;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();
    const calib = cwd.readFileAlloc(io, "src/cli/calib.txt", a, .limited(4 << 20)) catch return error.SkipZigTest;
    // long: --tokens 16384 needs ~57KB at ~3.5 chars/token; longneedle: 32768 needs ~115KB.
    const want = [_]struct { path: []const u8, min: usize }{ .{ .path = "tools/gate/long.txt", .min = 57_000 }, .{ .path = "tools/gate/longneedle.txt", .min = 115_000 } };
    for (want) |w| {
        const text = cwd.readFileAlloc(io, w.path, a, .limited(1 << 20)) catch return error.SkipZigTest;
        try t.expect(text.len >= w.min);
        try t.expect(std.mem.startsWith(u8, text, "# Held-out"));
        try t.expect(std.mem.indexOf(u8, text, "Project Gutenberg") != null);
        // body only (past the header lines): no 200-char window may appear in calib.txt
        const body = std.mem.indexOf(u8, text, "\n\n") orelse continue;
        const b = text[body + 2 ..];
        var i: usize = 0;
        while (i + 200 <= b.len) : (i += 1) {
            try t.expect(std.mem.indexOf(u8, calib, b[i .. i + 200]) == null);
        }
    }
}

const Tiny = struct {
    bytes: []align(64) u8,
    ckpt: engine.Checkpoint,
    model: engine.Model,

    /// The tiny model; `noise` > 0 adds that many RMS of noise to lm_head.
    fn init(gpa: std.mem.Allocator, t: *Tiny, noise: f32) !void {
        t.bytes = try gpa.alignedAlloc(u8, .@"64", tiny.model.len);
        @memcpy(t.bytes, tiny.model);
        if (noise > 0) perturb(t.bytes, noise);
        t.ckpt = engine.Checkpoint.init(gpa);
        try t.ckpt.addSafetensors(t.bytes);
        t.model = try engine.Model.init(gpa, &t.ckpt, tiny.config);
    }

    fn deinit(t: *Tiny, gpa: std.mem.Allocator) void {
        t.model.deinit();
        t.ckpt.deinit();
        gpa.free(t.bytes);
    }
};

/// Gaussian noise on lm_head's BF16 values, `k` times their RMS (not an expert: same fingerprint).
fn perturb(bytes: []u8, k: f32) void {
    const hlen: usize = @intCast(std.mem.readInt(u64, bytes[0..8], .little));
    const hdr = bytes[8..][0..hlen];
    const at = std.mem.indexOf(u8, hdr, "\"lm_head.weight\"").?;
    const offs = std.mem.indexOfPos(u8, hdr, at, "\"data_offsets\":").? + 15;
    var it = std.mem.tokenizeAny(u8, hdr[offs..], "[], ");
    const a = std.fmt.parseInt(usize, it.next().?, 10) catch unreachable;
    const b = std.fmt.parseInt(usize, it.next().?, 10) catch unreachable;
    const w = std.mem.bytesAsSlice(u16, bytes[8 + hlen + a .. 8 + hlen + b]);
    var ss: f64 = 0;
    for (w) |v| {
        const f: f32 = @bitCast(@as(u32, v) << 16);
        ss += f * f;
    }
    const rms: f32 = @floatCast(@sqrt(ss / @as(f64, @floatFromInt(w.len))));
    var prng = std.Random.DefaultPrng.init(7);
    for (w) |*v| {
        const f: f32 = @as(f32, @bitCast(@as(u32, v.*) << 16)) + k * rms * prng.random().floatNorm(f32);
        v.* = @intCast(@as(u32, @bitCast(f)) >> 16);
    }
}

fn goldenTokens(gpa: std.mem.Allocator) ![]u32 {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const items = parsed.value.object.get("tokens").?.array.items;
    const t = try gpa.alloc(u32, items.len);
    for (t, items) |*d, v| d.* = @intCast(v.integer);
    return t;
}

/// Two references from the BF16 model: "code" (the golden tokens) and "prose" (them reversed).
fn saveRefs(gpa: std.mem.Allocator, m: *const engine.Model, fp: u64, out: *[2][]u8) !void {
    const toks = try goldenTokens(gpa);
    defer gpa.free(toks);
    for (out, 0..) |*o, i| {
        if (i == 1) std.mem.reverse(u32, toks);
        // a fresh state each, as separate kld --save runs: measure's reset must match it
        var st = try engine.State.init(gpa, m);
        defer st.deinit();
        var w: std.Io.Writer.Allocating = .init(gpa);
        errdefer w.deinit();
        const ppl = try kld.save(m, &st, toks, fp, &w.writer, null);
        try testing.expect(std.math.isFinite(ppl) and ppl > 1);
        o.* = try w.toOwnedSlice();
    }
}

/// Measure `m` against the refs and judge with `th`.
fn judge(a: std.mem.Allocator, m: *const engine.Model, fp: u64, refs: []const []const u8, th: *const check.Thresholds) !check.Report {
    const gpa = testing.allocator;
    var st = try engine.State.init(gpa, m);
    defer st.deinit();
    const rs = try gate.measure(gpa, m, &st, fp, refs, null);
    defer gate.freeResults(gpa, rs);
    return check.build(a, gpa, &.{ "code", "prose" }, &.{ "r/code.logits", "r/prose.logits" }, rs, th);
}

test "gate: the same model passes, a noisy lm_head fails, the JSON report has the fields" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var base: Tiny = undefined;
    try Tiny.init(gpa, &base, 0);
    defer base.deinit(gpa);
    const fp = engine.xfile.fingerprint(&base.model);
    var refs: [2][]u8 = undefined;
    try saveRefs(gpa, &base.model, fp, &refs);
    defer for (refs) |r| gpa.free(r);
    const rr: []const []const u8 = &.{ refs[0], refs[1] };
    try testing.expect(kld.refIds(refs[0], base.model.cfg.vocab_size, fp) != null);
    try testing.expect(kld.refIds(refs[0][0 .. refs[0].len - 1], base.model.cfg.vocab_size, fp) == null);
    try testing.expect(kld.refIds(refs[0], base.model.cfg.vocab_size, fp +% 1) == null);

    const th: check.Thresholds = .{ .sets = &.{ "prose", "code" } };
    // identical: KL 0 on every set (the second set starts from a reset state)
    const same = try judge(a, &base.model, fp, rr, &th);
    try testing.expectEqual(check.Verdict.pass, same.verdict);
    try testing.expectEqual(check.Kind.code, same.sets[0].kind);
    for (same.sets) |s| {
        try testing.expect(s.s.kl_max < 1e-9);
        try testing.expectEqual(@as(f64, 1), s.s.top1);
        try testing.expectEqual(@as(f64, 1), s.s.top5_overlap);
        try testing.expectApproxEqRel(s.s.ppl_ref, s.s.ppl_got, 1e-9);
    }
    try testing.expectEqual(same.sets[0].s.positions + same.sets[1].s.positions, same.overall.s.positions);
    // the default list wants tools and math too: missing sets fail
    try testing.expectEqual(check.Verdict.fail, (try judge(a, &base.model, fp, rr, &.{})).verdict);

    var noisy: Tiny = undefined;
    try Tiny.init(gpa, &noisy, 1.0);
    defer noisy.deinit(gpa);
    try testing.expectEqual(fp, engine.xfile.fingerprint(&noisy.model));
    const bad = try judge(a, &noisy.model, fp, rr, &th);
    std.debug.print("tiny gate, noisy lm_head: mean KL {d:.4}, p99 {d:.4}, top-1 {d:.3}\n", .{ bad.overall.s.kl_mean, bad.overall.s.kl_p99, bad.overall.s.top1 });
    try testing.expectEqual(check.Verdict.fail, bad.verdict);
    try testing.expect(bad.overall.s.kl_mean > th.mean_kl.fail);
    try testing.expectEqual(check.Verdict.fail, bad.sets[0].checks[0].verdict);
    try testing.expectEqualStrings("code_mean_kl", bad.sets[0].checks[0].metric);

    const meta: gate.report.Meta = .{
        .commit = "test",
        .model = "tiny",
        .model_fingerprint = fp,
        .experts = "none",
        .experts_fingerprint = gate.expertsFingerprint(refs[0]),
        .kv = "bf16",
        .ple = gate.pleCodec(&noisy.model),
        .act8 = "n/a (cpu)",
        .gpu_weights = gate.gpuWeights(&noisy.model, null),
        .prefill = 2048,
        .trunk_cpu_bytes = 1 << 30,
        .gpu = "off",
        .threads = 1,
        .thresholds_file = "built-in",
    };
    var w: std.Io.Writer.Allocating = .init(gpa);
    defer w.deinit();
    try gate.report.writeJson(a, &w.writer, &meta, &th, &bad);
    const doc = try std.json.parseFromSlice(std.json.Value, gpa, w.written(), .{});
    defer doc.deinit();
    const o = doc.value.object;
    try testing.expectEqualStrings("zinc-gate/1", o.get("schema").?.string);
    try testing.expectEqualStrings("test", o.get("commit").?.string);
    try testing.expectEqualStrings("fail", o.get("verdict").?.string);
    try testing.expectEqual(@as(usize, 16), o.get("model").?.object.get("fingerprint").?.string.len);
    try testing.expectEqual(@as(usize, 16), o.get("experts").?.object.get("fingerprint").?.string.len);
    const codecs = o.get("codecs").?.object;
    for ([_][]const u8{ "kv", "ple", "int8_activations", "gpu_weights" }) |k| _ = codecs.get(k).?.string;
    const tv = o.get("thresholds").?.object.get("values").?.object;
    try testing.expectEqual(@as(f64, 0.05), tv.get("mean_kl").?.object.get("fail").?.float);
    try testing.expectEqual(@as(f64, 0.04), tv.get("code_mean_kl").?.object.get("fail").?.float);
    const sets = o.get("sets").?.array.items;
    try testing.expectEqual(@as(usize, 2), sets.len);
    for ([_][]const u8{ "kl_mean", "kl_median", "kl_p99", "kl_max", "top1", "top5", "top5_overlap", "ppl_ref", "ppl_got", "ppl_delta" }) |k| _ = sets[0].object.get(k).?.float;
    try testing.expectEqualStrings("code", sets[0].object.get("kind").?.string);
    try testing.expect(o.get("overall").?.object.get("checks").?.array.items.len == 5);

    var t: std.Io.Writer.Allocating = .init(gpa);
    defer t.deinit();
    try gate.report.writeText(&t.writer, &meta, &bad);
    try testing.expect(std.mem.indexOf(u8, t.written(), "gate FAILED") != null);
    try testing.expect(std.mem.indexOf(u8, t.written(), "prefill 2048") != null);
    try testing.expect(std.mem.indexOf(u8, t.written(), "1.00 GiB of the trunk on the CPU: not what serve runs") != null);
    try testing.expectEqual(@as(i64, 2048), o.get("prefill").?.integer);
    try testing.expectEqual(@as(i64, 1 << 30), o.get("trunk_cpu_bytes").?.integer);
}

test "gate --prefill sets st.trunk through the helper run calls (GPU tier)" {
    const gpa = testing.allocator;
    const Gpu = engine.Gpu;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var base: Tiny = undefined;
    {
        base.bytes = try gpa.alignedAlloc(u8, .@"64", tiny.model.len);
        @memcpy(base.bytes, tiny.model);
        base.ckpt = engine.Checkpoint.init(gpa);
        try base.ckpt.addSafetensors(base.bytes);
        base.model = try engine.Model.init(gpa, &base.ckpt, tiny.config);
    }
    defer base.deinit(gpa);
    _ = try engine.offload.upload(gpu, &base.model, .{ .reserve = 0 });
    const dev = try engine.devstep.Dev.init(gpa, gpu, &base.model);
    defer dev.deinit();
    var st = try engine.State.init(gpa, &base.model);
    defer st.deinit();
    gate.setTrunkForPrefill(&st, dev, 64);
    try testing.expect(st.trunk == dev);
    var st2 = try engine.State.init(gpa, &base.model);
    defer st2.deinit();
    gate.setTrunkForPrefill(&st2, dev, 0);
    try testing.expect(st2.trunk == null);
}

fn join(a: std.mem.Allocator, root: []const u8, sub: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{s}/{s}", .{ root, sub });
}

test "zn gate on disk: exit 0 with the sets it has, 2 when the default four are wanted" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var base: Tiny = undefined;
    try Tiny.init(gpa, &base, 0);
    defer base.deinit(gpa);
    var refs: [2][]u8 = undefined;
    try saveRefs(gpa, &base.model, engine.xfile.fingerprint(&base.model), &refs);
    defer for (refs) |r| gpa.free(r);

    const d = tmp.dir;
    try d.createDirPath(io, "model");
    try d.createDirPath(io, "refs");
    try d.writeFile(io, .{ .sub_path = "model/config.json", .data = tiny.config });
    try d.writeFile(io, .{ .sub_path = "model/model.safetensors", .data = tiny.model });
    try d.writeFile(io, .{ .sub_path = "refs/code.logits", .data = refs[0] });
    try d.writeFile(io, .{ .sub_path = "refs/prose.logits", .data = refs[1] });
    try d.writeFile(io, .{ .sub_path = "two.json", .data = "{\"sets\":[\"code\",\"prose\"],\"max_ref_ppl\":1000000000000}" });
    try d.writeFile(io, .{ .sub_path = "def.json", .data = "{\"max_ref_ppl\":1000000000000}" });
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const common = [_][]const u8{ "--model", try join(a, root, "model"), "--experts", "none", "--refs", try join(a, root, "refs"), "--gpu", "off", "--threads", "2" };

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    const pass_args = common ++ [_][]const u8{ "--thresholds", try join(a, root, "two.json"), "--json", try join(a, root, "r.json") };
    try testing.expectEqual(@as(u8, 0), try gate.run(io, gpa, a, &pass_args, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "gate PASSED") != null);
    const json = try d.readFileAlloc(io, "r.json", a, .limited(1 << 20));
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
    try testing.expectEqualStrings("pass", doc.object.get("verdict").?.string);
    try testing.expectEqual(@as(usize, 2), doc.object.get("sets").?.array.items.len);

    out.clearRetainingCapacity();
    // default thresholds: the tiny model's own perplexity here exceeds 100, so the
    // stale-reference refusal fires before the missing-set verdict (exit 4: cannot run)
    try testing.expectEqual(@as(u8, 4), try gate.run(io, gpa, a, &common, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "refused") != null);
    // with the refusal limit raised, the default four sets are wanted: tools/math fail it
    out.clearRetainingCapacity();
    const default_args = common ++ [_][]const u8{ "--thresholds", try join(a, root, "def.json") };
    try testing.expectEqual(@as(u8, 3), try gate.run(io, gpa, a, &default_args, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "missing set 'tools': FAIL") != null);
}

fn join2(a: std.mem.Allocator, root: []const u8, sub: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{s}/{s}", .{ root, sub });
}

test "zn gate refuses a stale reference (absurd own perplexity) and buckets long sets" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var base: Tiny = undefined;
    try Tiny.init(gpa, &base, 0);
    defer base.deinit(gpa);
    const fp = engine.xfile.fingerprint(&base.model);
    var refs: [2][]u8 = undefined;
    try saveRefs(gpa, &base.model, fp, &refs);
    defer for (refs) |r| gpa.free(r);

    const d = tmp.dir;
    try d.createDirPath(io, "model");
    try d.createDirPath(io, "refs");
    try d.writeFile(io, .{ .sub_path = "model/config.json", .data = tiny.config });
    try d.writeFile(io, .{ .sub_path = "model/model.safetensors", .data = tiny.model });
    try d.writeFile(io, .{ .sub_path = "refs/code.logits", .data = refs[0] });
    try d.writeFile(io, .{ .sub_path = "refs/longprose.logits", .data = refs[1] });
    try d.writeFile(io, .{ .sub_path = "strict.json", .data = "{\"sets\":[\"code\"],\"max_ref_ppl\":100}" });
    try d.writeFile(io, .{ .sub_path = "loose.json", .data = "{\"sets\":[\"longprose\",\"longneedle\"],\"max_ref_ppl\":1000000000000}" });
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    // the tiny model's perplexity on its golden tokens is far past 100: refused, exit 4
    const strict = [_][]const u8{ "--model", try join(a, root, "model"), "--experts", "none", "--refs", try join(a, root, "refs"), "--thresholds", try join(a, root, "strict.json"), "--gpu", "off", "--threads", "2" };
    // only the code set wanted, but every .logits in the dir is checked: refusal names a set
    try testing.expectEqual(@as(u8, 4), try gate.run(io, gpa, a, &strict, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "refused") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "zn kld --save") != null);

    // --long with a permissive limit: buckets appear, longneedle missing fails.
    // loose.json names both long sets; the default --long sets apply only without --thresholds
    out.clearRetainingCapacity();
    const long_args = [_][]const u8{ "--long", "--model", try join(a, root, "model"), "--experts", "none", "--refs", try join(a, root, "refs"), "--thresholds", try join(a, root, "loose.json"), "--json", try join(a, root, "long.json"), "--gpu", "off", "--threads", "2" };
    try testing.expectEqual(@as(u8, 3), try gate.run(io, gpa, a, &long_args, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "[0-1k]") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "missing set 'longneedle': FAIL") != null);
    const json = try d.readFileAlloc(io, "long.json", a, .limited(1 << 20));
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
    const sets = doc.object.get("sets").?.array.items;
    try testing.expectEqual(@as(usize, 2), sets.len);
    const bk = sets[0].object.get("buckets").?.array.items;
    try testing.expect(bk.len >= 1);
    try testing.expectEqualStrings("0-1k", bk[0].object.get("name").?.string);
    try testing.expectEqual(@as(i64, 42), bk[0].object.get("positions").?.integer);
    _ = sets[0].object.get("ppl_ref_own").?.float;
    _ = join2;
}

test "gate --prefill 64: report shows it, first scored position is 63, verdict unchanged, prefill_n restored" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var base: Tiny = undefined;
    try Tiny.init(gpa, &base, 0);
    defer base.deinit(gpa);
    const fp = engine.xfile.fingerprint(&base.model);
    // 86 tokens (the golden tokens twice), so a 64-token prefill leaves positions to score
    const gt = try goldenTokens(gpa);
    defer gpa.free(gt);
    const toks = try gpa.alloc(u32, gt.len * 2);
    defer gpa.free(toks);
    @memcpy(toks[0..gt.len], gt);
    @memcpy(toks[gt.len..], gt);
    var refs: [2][]u8 = undefined;
    for (&refs, 0..) |*o, idx| {
        if (idx == 1) std.mem.reverse(u32, toks);
        var st = try engine.State.init(gpa, &base.model);
        defer st.deinit();
        var w: std.Io.Writer.Allocating = .init(gpa);
        errdefer w.deinit();
        _ = try kld.save(&base.model, &st, toks, fp, &w.writer, null);
        o.* = try w.toOwnedSlice();
    }
    defer for (refs) |r| gpa.free(r);

    // direct measure: the first scored position is the prefill's last token (63)
    kld.prefill_n = 64;
    defer kld.prefill_n = 0;
    {
        var st = try engine.State.init(gpa, &base.model);
        defer st.deinit();
        const rs = try gate.measure(gpa, &base.model, &st, fp, &refs, null);
        defer gate.freeResults(gpa, rs);
        try testing.expectEqual(@as(usize, 63), rs[0].first_pos);
        try testing.expectEqual(@as(usize, 63), rs[1].first_pos);
    }
    kld.prefill_n = 0;

    const d = tmp.dir;
    try d.createDirPath(io, "model");
    try d.createDirPath(io, "refs");
    try d.writeFile(io, .{ .sub_path = "model/config.json", .data = tiny.config });
    try d.writeFile(io, .{ .sub_path = "model/model.safetensors", .data = tiny.model });
    try d.writeFile(io, .{ .sub_path = "refs/code.logits", .data = refs[0] });
    try d.writeFile(io, .{ .sub_path = "refs/prose.logits", .data = refs[1] });
    try d.writeFile(io, .{ .sub_path = "two.json", .data = "{\"sets\":[\"code\",\"prose\"],\"max_ref_ppl\":1000000000000}" });
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const common = [_][]const u8{ "--model", try join(a, root, "model"), "--experts", "none", "--refs", try join(a, root, "refs"), "--thresholds", try join(a, root, "two.json"), "--gpu", "off", "--threads", "2" };

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try testing.expectEqual(@as(u8, 0), try gate.run(io, gpa, a, &common, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "85 positions") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "gate PASSED") != null);

    out.clearRetainingCapacity();
    const pre_args = common ++ [_][]const u8{ "--prefill", "64" };
    try testing.expectEqual(@as(u8, 0), try gate.run(io, gpa, a, &pre_args, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "prefill 64") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "22 positions") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "gate PASSED") != null);
    try testing.expectEqual(@as(usize, 0), kld.prefill_n);
}
