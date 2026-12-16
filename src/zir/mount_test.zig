//! Loading a package: the tiny model widened to 128 (so Q4ZB applies), real Q4ZB experts
//! from bpx.fill, packaged by the builder; logits against the raw checkpoint.
const std = @import("std");
const testing = std.testing;
const zb = @import("build.zig");
const zv = @import("verify.zig");
const mount = @import("mount.zig");
const engine = @import("../engine/model.zig");
const tiny = engine.testdata;
const Checkpoint = engine.Checkpoint;
const Mat = @import("../engine/mat.zig").Mat;
const safetensors = @import("../pack/safetensors.zig");
const load = @import("../cli/load.zig");
const gen = @import("../cli/gen.zig");
const ple = @import("../engine/ple.zig");
const rowq = @import("../quant/rowq.zig");
const tc = engine.trunk_cache;

const tok_json =
    \\{"added_tokens":[{"id":7,"content":"<|im_end|>","special":true}],
    \\ "model":{"type":"BPE","vocab":{"h":0,"i":1,"Ġ":2,"g":3,"o":4,"Ċ":5,"Ġgo":6},
    \\ "merges":["Ġ g","Ġg o"]}}
;

const Fx = struct {
    arena: std.heap.ArenaAllocator,
    tmp: testing.TmpDir,
    root: []const u8,
    cfg: []const u8,
    st: []const u8, // the raw safetensors
    q4zb: []align(64) u8,

    fn path(f: *Fx, sub: []const u8) []const u8 {
        return std.fmt.allocPrint(f.arena.allocator(), "{s}/{s}", .{ f.root, sub }) catch unreachable;
    }
    fn deinit(f: *Fx) void {
        testing.allocator.free(f.q4zb);
        f.tmp.cleanup();
        f.arena.deinit();
    }
};

/// The tiny checkpoint with hidden and expert width 128: same tensors, new random weights.
fn widen(a: std.mem.Allocator) ![]u8 {
    var ck = Checkpoint.init(testing.allocator);
    defer ck.deinit();
    try ck.addSafetensors(tiny.model);
    var names: std.ArrayList([]const u8) = .empty;
    var it = ck.map.keyIterator();
    while (it.next()) |k| try names.append(a, k.*);
    std.mem.sort([]const u8, names.items, {}, struct {
        fn f(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.f);
    var hdr: std.Io.Writer.Allocating = .init(a);
    var data: std.ArrayList(u8) = .empty;
    var prng = std.Random.DefaultPrng.init(0x21a);
    try hdr.writer.writeByte('{');
    for (names.items, 0..) |n, i| {
        const t = ck.get(n).?;
        const ex = std.mem.indexOf(u8, n, ".mlp.experts.") != null;
        const shape = try a.dupe(usize, t.shape);
        for (shape) |*d| d.* = switch (d.*) {
            48 => 128,
            192 => 512,
            20, 40 => if (ex) d.* * 128 / 20 else d.*,
            else => d.*,
        };
        const start = data.items.len;
        if (t.dtype == .i64) try data.appendSlice(a, t.data) else {
            var count: usize = 1;
            for (shape) |d| count *= d;
            for (0..count) |_| {
                const v = safetensors.f32ToBf16(prng.random().floatNorm(f32) * 0.1);
                try data.appendSlice(a, std.mem.asBytes(&v));
            }
        }
        if (i > 0) try hdr.writer.writeByte(',');
        try hdr.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ n, if (t.dtype == .i64) "I64" else "BF16" });
        try std.json.Stringify.value(shape, .{}, &hdr.writer);
        try hdr.writer.print(",\"data_offsets\":[{d},{d}]}}", .{ start, data.items.len });
    }
    try hdr.writer.writeByte('}');
    const h = hdr.written();
    const out = try a.alloc(u8, 8 + h.len + data.items.len);
    std.mem.writeInt(u64, out[0..8], h.len, .little);
    @memcpy(out[8..][0..h.len], h);
    @memcpy(out[8 + h.len ..], data.items);
    return out;
}

fn fixture() !Fx {
    const io = testing.io;
    const gpa = testing.allocator;
    var f: Fx = .{ .arena = .init(gpa), .tmp = testing.tmpDir(.{}), .root = undefined, .cfg = undefined, .st = undefined, .q4zb = &.{} };
    errdefer f.deinit();
    const a = f.arena.allocator();
    f.root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    var cfg = try a.dupe(u8, tiny.config);
    cfg = try std.mem.replaceOwned(u8, a, cfg, "\"hidden_size\": 48", "\"hidden_size\": 128");
    cfg = try std.mem.replaceOwned(u8, a, cfg, "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 128");
    f.cfg = cfg;
    f.st = try widen(a);

    // real Q4ZB experts for these weights
    var ck = Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(f.st);
    var model = try engine.Model.init(gpa, &ck, cfg);
    defer model.deinit();
    const l = engine.bpx.Layout.forModel(&model);
    try testing.expect(l.ok());
    f.q4zb = try gpa.alignedAlloc(u8, .@"64", l.fileBytes());
    @memset(f.q4zb, 0);
    const Sink = struct {
        buf: []u8,
        pub fn put(s: *@This(), at: usize, d: []const u8) !void {
            @memcpy(s.buf[at..][0..d.len], d);
        }
    };
    var sink: Sink = .{ .buf = f.q4zb };
    _ = try engine.bpx.fill(gpa, null, &model, null, false, &sink, null);

    const d = f.tmp.dir;
    try d.createDirPath(io, "model");
    try d.writeFile(io, .{ .sub_path = "model/config.json", .data = cfg });
    try d.writeFile(io, .{ .sub_path = "model/model.safetensors", .data = f.st });
    try d.writeFile(io, .{ .sub_path = "model/tokenizer.json", .data = tok_json });
    try d.writeFile(io, .{ .sub_path = "experts.q4x", .data = f.q4zb });
    return f;
}

fn opts(f: *Fx, out: []const u8, q8: bool) zb.Options {
    return .{
        .model_dir = f.path("model"),
        .experts = f.path("experts.q4x"),
        .out_dir = f.path(out),
        .q8 = q8,
        .shard_max = 64 << 10, // experts in many parts: mapped back to back
        .revision = "0123456789abcdef0123456789abcdef01234567",
    };
}

const tokens = [_]u32{ 7, 231, 101, 88, 175, 303, 257, 283, 173, 28, 34 };

/// Logits for every token in `tokens`, back to back.
fn logits(a: std.mem.Allocator, model: *const engine.Model) ![]f32 {
    var st = try engine.State.init(testing.allocator, model);
    defer st.deinit();
    return logits2(a, model, &st);
}

fn logits2(a: std.mem.Allocator, model: *const engine.Model, st: *engine.State) ![]f32 {
    const V = model.cfg.vocab_size;
    const out = try a.alloc(f32, tokens.len * V);
    for (tokens, 0..) |t, i| @memcpy(out[i * V ..][0..V], (try model.step(st, t, true)).?);
    return out;
}

fn rawLogits(f: *Fx, ck: *const Checkpoint) ![]f32 {
    var model = try engine.Model.init(testing.allocator, ck, f.cfg);
    defer model.deinit();
    try engine.bpx.attach(&model, f.q4zb);
    return logits(f.arena.allocator(), &model);
}

fn pkgModel(ck: *Checkpoint) !engine.Model {
    var model = try engine.Model.init(testing.allocator, ck, ck.files.get("config.json").?);
    errdefer model.deinit();
    try engine.bpx.attach(&model, ck.experts.?.bytes);
    return model;
}

test "zir load: a raw package gives the raw checkpoint's logits bit for bit" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    var raw = Checkpoint.init(gpa);
    defer raw.deinit();
    try raw.addSafetensors(f.st);
    const want = try rawLogits(&f, &raw);
    for (want) |v| try testing.expect(std.math.isFinite(v));

    const o = opts(&f, "pkg", false);
    _ = try zb.build(io, gpa, &o, null);
    try testing.expectError(error.NotVerified, mount.open(io, gpa, o.out_dir));
    _ = try zv.verify(io, gpa, o.out_dir, null);
    try testing.expect(mount.isPackage(io, o.out_dir) and !mount.isPackage(io, f.path("model")));
    {
        var pkg = try zv.open(io, gpa, o.out_dir);
        defer pkg.deinit();
        const ex = @import("manifest.zig").component(pkg.manifest(), "experts").?.entries[0];
        try testing.expect(ex.parts.len > 4); // mapped back to back into one range
    }
    var ck = try mount.open(io, gpa, o.out_dir);
    defer ck.deinit();
    try testing.expectEqualStrings(tok_json, ck.files.get("tokenizer.json").?);
    try testing.expect(ck.get("model.language_model.layers.0.mlp.experts.down_proj") == null);
    var model = try pkgModel(&ck);
    defer model.deinit();
    try testing.expectEqual(0, model.layers[0].moe.gate_up.rows);
    try testing.expectEqualSlices(u8, f.q4zb, ck.experts.?.bytes);
    // what kld and the disk cache key on: the same as from the BF16 experts
    var rm = try engine.Model.init(gpa, &raw, f.cfg);
    defer rm.deinit();
    try testing.expectEqual(engine.xfile.fingerprint(&rm), engine.xfile.fingerprint(&model));
    try testing.expectEqualSlices(f32, want, try logits(f.arena.allocator(), &model));

    // touched after the verify: refused until verified again
    const sf = try std.Io.Dir.cwd().openFile(io, f.path("pkg/manifest.json"), .{ .mode = .read_write });
    try sf.setTimestamps(io, .{ .modify_timestamp = .now });
    try sf.writePositionalAll(io, " ", (try sf.stat(io)).size);
    sf.close(io);
    try testing.expectError(error.StaleStamp, mount.open(io, gpa, o.out_dir));
}

test "zir load: q8r64 entries give the logits of their decoded rows" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    const a = f.arena.allocator();
    const o = opts(&f, "pkg", true);
    _ = try zb.build(io, gpa, &o, null);
    _ = try zv.verify(io, gpa, o.out_dir, null);
    var ck = try mount.open(io, gpa, o.out_dir);
    defer ck.deinit();
    var model = try pkgModel(&ck);
    defer model.deinit();
    try testing.expectEqual(Mat.Enc.q8r64, model.lm_head.enc);
    try testing.expectEqual(Mat.Enc.q8r64, model.layers[0].gdn.?.qkv.enc);
    try testing.expectEqual(Mat.Enc.bf16, model.layers[0].moe.router.enc); // exact

    // reference: the raw checkpoint with each q8r64 tensor replaced by its rows decoded to f32
    var ref = Checkpoint.init(gpa);
    defer ref.deinit();
    try ref.addSafetensors(f.st);
    var n_q8: usize = 0;
    var it = ck.map.iterator();
    while (it.next()) |kv| {
        const t = kv.value_ptr.*;
        if (!t.q8) {
            try testing.expectEqualSlices(u8, ref.get(kv.key_ptr.*).?.data, t.data);
            continue;
        }
        n_q8 += 1;
        const m = try ck.mat(kv.key_ptr.*, t.shape);
        const dec = try a.alloc(f32, m.rows * m.cols);
        for (0..m.rows) |r| m.row(r, dec[r * m.cols ..][0..m.cols]);
        ref.map.getPtr(kv.key_ptr.*).?.* = .{ .dtype = .f32, .shape = t.shape, .data = std.mem.sliceAsBytes(dec) };
    }
    try testing.expect(n_q8 > 10);
    const want = try rawLogits(&f, &ref);
    const got = try logits(a, &model);
    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4 * @max(1.0, @abs(w)));

    // and within int8 rounding of the BF16 weights
    var raw = Checkpoint.init(gpa);
    defer raw.deinit();
    try raw.addSafetensors(f.st);
    const bf = try rawLogits(&f, &raw);
    var worst: f32 = 0;
    var norm: f32 = 0;
    for (bf, got) |w, g| {
        worst = @max(worst, @abs(w - g));
        norm = @max(norm, @abs(w));
    }
    try testing.expect(worst < 0.15 * norm); // 0.09 of 1.8 here: 54 int8 matrices over 5 layers

    // on the GPU: q8r64 goes up as is (int8 even though bf16 would fit), same logits
    const on_gpu = (try gpuLogits(a, &model, false, false)) orelse return;
    // Token 8 is at a near tie: the CPU's own logits move 1.0e-2 from there in 23 of 400 runs
    // with every int8 tensor's decoded weights moved by at most one ulp. So from it on, a looser bound.
    const before_tie = 8 * (got.len / tokens.len);
    for (got, on_gpu, 0..) |c, d, i| try testing.expectApproxEqAbs(c, d, @as(f32, if (i < before_tie) 1e-3 else 2e-2) * @max(1.0, @abs(c)));
    // the GPU-resident decode step (what gen and serve run) equals the raw checkpoint's with
    // its weights made int8 at upload: the same bytes in VRAM
    var rm = try engine.Model.init(gpa, &raw, f.cfg);
    defer rm.deinit();
    try engine.bpx.attach(&rm, f.q4zb);
    // (classes off: the package's int8 is per 64 throughout)
    const want_dev = (try gpuLogitsC(a, &rm, true, true, false)).?;
    const got_dev = (try gpuLogits(a, &model, false, true)).?;
    try testing.expectEqualSlices(f32, want_dev, got_dev);
}

test "zir load: a package's int8 trunk writes no trunk cache file, logits unchanged" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    const a = f.arena.allocator();
    const o = opts(&f, "pkg", true);
    _ = try zb.build(io, gpa, &o, null);
    _ = try zv.verify(io, gpa, o.out_dir, null);
    var ck = try mount.open(io, gpa, o.out_dir);
    defer ck.deinit();
    try testing.expect(ck.package);
    var model = try pkgModel(&ck);
    defer model.deinit();
    const want = try logits(a, &model);
    // the trunk upload paths, through a cache keyed on the package's shards
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/gpu", .{tmp.sub_path});
    tc.source_is_package = ck.package;
    defer tc.source_is_package = false;
    const bases = try a.alloc([]const u8, ck.mappings.items.len);
    for (ck.mappings.items, bases) |m, *b| b.* = m;
    const c = try tc.Cache.open(gpa, io, dir, 42, bases);
    defer c.deinit();
    var q8_seen: usize = 0;
    for (model.layers[0..1]) |*l| {
        for ([_]Mat{ l.moe.sh_gate, l.moe.sh_up, if (l.gdn) |g| g.qkv else l.moe.sh_gate }) |m| {
            var hold: ?[]u8 = null;
            defer if (hold) |h| gpa.free(h);
            if (m.enc == .q8r64) {
                q8_seen += 1;
                const b = try tc.q8Rows(gpa, c, &.{m}, 6, @import("../engine/mat.zig").q8RowBytes(m.cols), &hold);
                try testing.expectEqualSlices(u8, m.data, b);
            } else {
                const b = try tc.rawBytes(gpa, c, &.{m}, &hold);
                try testing.expectEqualSlices(u8, m.data, b);
            }
        }
    }
    try testing.expect(q8_seen > 0);
    try testing.expectEqual(@as(u64, 0), c.stats.written);
    c.finish();
    const file = try std.fmt.allocPrint(a, "{s}/{x:0>16}.bin", .{ dir, @as(u64, 42) });
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, file, .{}));
    try testing.expectEqualSlices(f32, want, try logits(a, &model));
}

test "zir load: PLE tables in q8g128/q4g32 load as rowq tables, close to BF16" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    const a = f.arena.allocator();
    var raw = Checkpoint.init(gpa);
    defer raw.deinit();
    try raw.addSafetensors(f.st);
    var rm = try engine.Model.init(gpa, &raw, f.cfg);
    defer rm.deinit();
    try engine.bpx.attach(&rm, f.q4zb);
    const want = try logits(a, &rm);
    const rp = plePtr(&rm);
    var kl: [2]f64 = undefined;
    for ([_]rowq.Codec{ .q8g128, .q4g32 }, &kl, [_][]const u8{ "pq8", "pq4" }) |codec, *k, out| {
        var o = opts(&f, out, false); // only the PLE differs from the raw checkpoint
        o.ple_rows = codec;
        _ = try zb.build(io, gpa, &o, null);
        _ = try zv.verify(io, gpa, o.out_dir, null);
        var ck = try mount.open(io, gpa, o.out_dir);
        defer ck.deinit();
        var model = try pkgModel(&ck);
        defer model.deinit();
        const p = plePtr(&model);
        try testing.expectEqual(rp.shards.len, p.tables.len);
        try testing.expectEqual(0, p.shards.len);
        try testing.expectEqual(codec, p.tables[0].codec);
        try testing.expectEqual(rp.rows_per_shard, p.rows_per_shard);
        const got = try logits(a, &model);
        // the same rows as the raw model's tables encoded in memory: logits bit for bit
        const ts = try ple.encodeTables(gpa, rp, codec);
        defer ple.freeTables(gpa, ts);
        for (ts, p.tables) |x, y| try testing.expectEqualSlices(u8, x.data, y.data);
        rp.tables = ts;
        const enc = try logits(a, &rm);
        rp.tables = &.{};
        try testing.expectEqualSlices(f32, enc, got);
        try testing.expect(!std.mem.eql(f32, want, got));
        k.* = meanKl(want, got, rm.cfg.vocab_size);
    }
    std.debug.print("zir PLE tables, mean KL vs BF16: q8g128 {e:.3}, q4g32 {e:.3}\n", .{ kl[0], kl[1] });
    try testing.expect(kl[0] < kl[1]);
    try testing.expect(kl[0] < 1e-4 and kl[1] < 3e-2); // the bounds of ple_test's tiny-model test

    // a table of another width (here 24: twice the row bytes of 10) or a cut one is refused
    var ck = try mount.open(io, gpa, f.path("pq4"));
    defer ck.deinit();
    const sh0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    var kb: [256]u8 = undefined;
    const key = try a.dupe(u8, try ple.tableName(&kb, .q4g32, 10, sh0));
    const data = ck.files.get(key).?;
    try testing.expect(ck.files.remove(key));
    const wide = try a.dupe(u8, try ple.tableName(&kb, .q4g32, 24, sh0));
    try ck.files.put(a, wide, data[0 .. data.len - 7]); // 14 rows of 7 bytes = 7 of 14
    try testing.expectError(error.ShapeMismatch, engine.Model.init(gpa, &ck, f.cfg));
    try testing.expect(ck.files.remove(wide));
    try ck.files.put(a, key, data[0 .. data.len - 1]);
    try testing.expectError(error.ShapeMismatch, engine.Model.init(gpa, &ck, f.cfg));
}

test "zir load: q8g32 PLE with hot rows: marked rows read back exact BF16" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    const a = f.arena.allocator();
    try f.tmp.dir.writeFile(io, .{ .sub_path = "hot.txt", .data = "hi go\nhigo hi go hi\n" });
    var o = opts(&f, "phot", false);
    o.ple_rows = .q8g32;
    o.ple_hot = 6;
    o.hot_text = f.path("hot.txt");
    _ = try zb.build(io, gpa, &o, null);
    _ = try zv.verify(io, gpa, o.out_dir, null);
    {
        var pkg = try zv.open(io, gpa, o.out_dir);
        defer pkg.deinit();
        var needs = false;
        for (pkg.manifest().requires) |r| needs = needs or std.mem.eql(u8, r, "ple.hot1");
        try testing.expect(needs);
        // hot rows without the capability: refused
        const bad = try std.mem.replaceOwned(u8, a, pkg.raw, "\"ple.hot1\"", "\"codec.raw\"");
        try testing.expectError(error.BadEntry, @import("manifest.zig").parse(gpa, bad));
    }
    var ck = try mount.open(io, gpa, o.out_dir);
    defer ck.deinit();
    var model = try pkgModel(&ck);
    defer model.deinit();
    var raw = Checkpoint.init(gpa);
    defer raw.deinit();
    try raw.addSafetensors(f.st);
    var rm = try engine.Model.init(gpa, &raw, f.cfg);
    defer rm.deinit();
    const p = plePtr(&model);
    const rp = plePtr(&rm);
    const ids_t = ck.get("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.hot_ids").?;
    const n = ids_t.shape[0];
    try testing.expect(n > 0 and n <= 6);
    try testing.expectEqual(@import("../engine/ple_hot.zig").hashBytes(ids_t.data), p.tables[0].hot_id);
    try testing.expectEqual(n * 2 * p.row_dim, p.tables[0].hot.len);
    const want = try a.alloc(f32, p.row_dim);
    const got = try a.alloc(f32, p.row_dim);
    var hot_seen: usize = 0;
    for (0..rp.shards.len * rp.rows_per_shard) |r| {
        rp.shards[r / rp.rows_per_shard].row(r % rp.rows_per_shard, want);
        p.tables[r / p.rows_per_shard].row(r % p.rows_per_shard, got);
        const is_hot = for (0..n) |i| {
            if (std.mem.readInt(u32, ids_t.data[4 * i ..][0..4], .little) == r) break true;
        } else false;
        if (is_hot) {
            hot_seen += 1;
            try testing.expectEqualSlices(f32, want, got);
        } else {
            var enc: [64]u8 = undefined;
            const raw_row = enc[0..rowq.Codec.q8g32.rowBytes(p.row_dim)];
            rowq.encodeRow(.q8g32, want, raw_row);
            rowq.decodeRow(.q8g32, raw_row, want);
            try testing.expectEqualSlices(f32, want, got);
        }
    }
    try testing.expectEqual(n, hot_seen);
}

test "zir load: --mtp PKG drafts with the package's head and draft vocabulary" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    const a = f.arena.allocator();
    var raw = Checkpoint.init(gpa);
    defer raw.deinit();
    try raw.addSafetensors(f.st);
    var rm = try engine.Model.init(gpa, &raw, f.cfg);
    defer rm.deinit();
    const head = f.path("head.safetensors");
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = head, .data = try @import("../engine/mtp.zig").tinyMtpFile(a, rm.cfg) });
    const ids = [_]u32{ 0, 7, 101, 303 };
    try engine.draft_vocab.save(io, f.path("head.safetensors.vocab"), &ids);
    var o = opts(&f, "pm", false);
    o.mtp = head;
    _ = try zb.build(io, gpa, &o, null);
    _ = try zv.verify(io, gpa, o.out_dir, null);
    var ck = try mount.open(io, gpa, o.out_dir);
    defer ck.deinit();
    var model = try pkgModel(&ck);
    defer model.deinit();
    const pool = try engine.Pool.create(gpa, io, 1);
    defer pool.destroy();
    var from_pkg: gen.Mtp = .{};
    defer from_pkg.deinit(gpa);
    const so = try from_pkg.load(io, gpa, &model, pool, null, o.out_dir, 2, null);
    try testing.expectEqual(@as(usize, 2), so.max_draft);
    try testing.expectEqualSlices(u32, &ids, from_pkg.vocab.?);
    // only the mtp component is mapped (no second copy of the experts)
    try testing.expect(from_pkg.ckpt.?.experts == null and from_pkg.ckpt.?.get("lm_head.weight") == null);
    // the same head as from the file
    var from_file: gen.Mtp = .{};
    defer from_file.deinit(gpa);
    _ = try from_file.load(io, gpa, &model, pool, null, head, 2, null);
    var it = from_file.ckpt.?.map.iterator();
    while (it.next()) |kv| try testing.expectEqualSlices(u8, kv.value_ptr.data, from_pkg.ckpt.?.get(kv.key_ptr.*).?.data);
}

fn plePtr(model: *engine.Model) *ple.Ple {
    for (model.layers) |*l| if (l.ple) |*p| return p;
    unreachable;
}

/// Mean KL(want || got) over the rows of `tokens`.
fn meanKl(want: []const f32, got: []const f32, V: usize) f64 {
    var s: f64 = 0;
    for (0..tokens.len) |i| s += engine.kld.kl(want[i * V ..][0..V], got[i * V ..][0..V]);
    return s / tokens.len;
}

/// Logits with `model` uploaded to a fresh GPU (int8 when `q8`), per matvec or, with `dev`,
/// through the GPU-resident decode step; null without a GPU.
fn gpuLogits(a: std.mem.Allocator, model: *const engine.Model, q8: bool, dev: bool) !?[]f32 {
    return gpuLogitsC(a, model, q8, dev, true);
}

fn gpuLogitsC(a: std.mem.Allocator, model: *const engine.Model, q8: bool, dev: bool, classes: bool) !?[]f32 {
    const gpa = testing.allocator;
    const gpu = engine.Gpu.init(gpa, 0) catch return null;
    defer gpu.deinit();
    const s = try engine.offload.upload(gpu, model, .{ .reserve = 0, .q8 = q8, .classes = classes });
    try testing.expect(s.q8 and s.skipped_bytes == 0);
    var st = try engine.State.init(gpa, model);
    defer st.deinit();
    st.gpu = gpu;
    var d: ?*engine.devstep.Dev = null;
    defer if (d) |x| x.deinit();
    if (dev) {
        try testing.expect(engine.devstep.allResident(gpu, model));
        d = try engine.devstep.Dev.init(gpa, gpu, model);
        // no expert cache: its 66-byte rows at width 128 break the cache kernels' 8-byte loads (an
        // xcache limit at this shape; the real model's rows are 1056 and 264 bytes)
        if (d.?.xc) |x| x.deinit();
        d.?.xc = null;
        try d.?.push(&st);
        st.dev = d;
        st.trunk = d;
    }
    const out = try logits2(a, model, &st);
    try testing.expect(!gpu.failed);
    return out;
}

test "zir load: the CLI loads a package: config, tokenizer and experts from it, gen runs" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    const a = f.arena.allocator();
    const o = opts(&f, "pkg", true);
    _ = try zb.build(io, gpa, &o, null);
    var sink: std.Io.Writer.Allocating = .init(a);
    var ck: Checkpoint = undefined;
    try testing.expectError(error.NotVerified, load.model(io, gpa, a, o.out_dir, &ck, &sink.writer));
    _ = try zv.verify(io, gpa, o.out_dir, null);

    var model = try load.model(io, gpa, a, o.out_dir, &ck, &sink.writer);
    defer ck.deinit();
    defer model.deinit();
    try testing.expect(load.isPackage(&ck));
    try testing.expectEqualStrings(tok_json, load.modelFile(io, a, o.out_dir, &ck, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }).?);
    try testing.expect(load.modelFile(io, a, o.out_dir, &ck, &.{"generation_config.json"}) == null);
    try testing.expectError(error.NoBf16Experts, load.useExperts(io, a, &ck, &model, "none", &sink.writer));
    try testing.expectError(error.NeedsRawCheckpoint, load.needRaw(&ck, "quant", &sink.writer));
    const bytes = (try load.useExperts(io, a, &ck, &model, null, &sink.writer)).?;
    try testing.expectEqualSlices(u8, f.q4zb, bytes);
    try testing.expect(model.layers[0].moe.bp != null);

    const args = [_][]const u8{ "--model", o.out_dir, "--prompt", "hi go", "--max-tokens", "3", "--gpu", "off", "--threads", "1", "--no-ascii-only" };
    sink.clearRetainingCapacity();
    try testing.expectEqual(0, try gen.run(io, gpa, &args, &sink.writer));
    try testing.expect(std.mem.indexOf(u8, sink.written(), "experts from the package") != null);
}

/// Stand-in vision (two tensors of 40 KiB: two shards at 64 KiB) and MTP weights.
fn extras(a: std.mem.Allocator) ![]u8 {
    const n = 64 * 320 * 2;
    var hdr = try std.fmt.allocPrint(a, "{{\"model.visual.a.weight\":{{\"dtype\":\"BF16\",\"shape\":[64,320],\"data_offsets\":[0,{d}]}}," ++
        "\"model.visual.b.weight\":{{\"dtype\":\"BF16\",\"shape\":[64,320],\"data_offsets\":[{d},{d}]}}," ++
        "\"mtp.fc.weight\":{{\"dtype\":\"BF16\",\"shape\":[8,16],\"data_offsets\":[{d},{d}]}}}}", .{ n, n, 2 * n, 2 * n, 2 * n + 256 });
    while (hdr.len % 8 != 0) hdr = try std.mem.concat(a, u8, &.{ hdr, " " });
    const out = try a.alloc(u8, 8 + hdr.len + 2 * n + 256);
    std.mem.writeInt(u64, out[0..8], hdr.len, .little);
    @memcpy(out[8..][0..hdr.len], hdr);
    for (out[8 + hdr.len ..], 0..) |*b, i| b.* = @truncate(i *% 7 + i / 1001); // the two shards differ
    return out;
}

/// The shard files of component `comp`.
fn compShards(f: *Fx, m: *const @import("manifest.zig").Manifest, comp: []const u8) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    for (@import("manifest.zig").component(m, comp).?.entries) |e| for (e.parts) |p| {
        const s = f.path(try std.fmt.allocPrint(f.arena.allocator(), "pkg/shards/{s}", .{m.shards[p.shard].sha256}));
        for (out.items) |x| {
            if (std.mem.eql(u8, x, s)) break;
        } else try out.append(f.arena.allocator(), s);
    };
    return out.items;
}

test "zir load: vision and mtp may be left out at install, required parts may not" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    const a = f.arena.allocator();
    const cwd = std.Io.Dir.cwd();
    try f.tmp.dir.writeFile(io, .{ .sub_path = "extras.safetensors", .data = try extras(a) });
    var o = opts(&f, "pkg", false);
    o.mtp = f.path("extras.safetensors");
    try engine.draft_vocab.save(io, f.path("extras.safetensors.vocab"), &.{ 0, 3, 5 }); // the head's side file
    _ = try zb.build(io, gpa, &o, null);
    var pkg = try zv.open(io, gpa, o.out_dir);
    defer pkg.deinit();
    const vis = try compShards(&f, pkg.manifest(), "vision");
    const mtp = try compShards(&f, pkg.manifest(), "mtp");
    const ple_sh = try compShards(&f, pkg.manifest(), "ple");
    try testing.expect(vis.len == 2 and mtp.len == 1);
    const allow: zv.Options = .{ .allow_missing = true };

    _ = try zv.verify(io, gpa, o.out_dir, null);
    var raw = Checkpoint.init(gpa);
    defer raw.deinit();
    try raw.addSafetensors(f.st);
    const want = try rawLogits(&f, &raw);
    {
        var ck = try mount.open(io, gpa, o.out_dir);
        defer ck.deinit();
        try testing.expect(mount.present(&ck, "vision") and mount.present(&ck, "mtp"));
        const v = (try mount.draftVocab(gpa, &ck, 8)).?;
        defer gpa.free(v);
        try testing.expectEqualSlices(u32, &.{ 0, 3, 5 }, v);
        try testing.expectError(error.BadDraftVocab, mount.draftVocab(gpa, &ck, 5));
    }

    // vision removed after a full verify: refused until verified again, and only with the option
    const v0 = try cwd.readFileAlloc(io, vis[0], a, .unlimited);
    const v1 = try cwd.readFileAlloc(io, vis[1], a, .unlimited);
    for (vis) |p| try cwd.deleteFile(io, p);
    try testing.expectError(error.StaleStamp, mount.open(io, gpa, o.out_dir));
    try testing.expectError(error.MissingShard, zv.verify(io, gpa, o.out_dir, null));
    try testing.expectError(error.NotVerified, mount.open(io, gpa, o.out_dir));
    var r = try zv.verifyWith(io, gpa, o.out_dir, allow, null);
    try testing.expectEqual(1, r.n_absent);
    try testing.expectEqualStrings("vision", r.absent[0]);
    {
        var ck = try mount.open(io, gpa, o.out_dir);
        defer ck.deinit();
        try testing.expect(!mount.present(&ck, "vision") and mount.present(&ck, "mtp"));
        var model = try pkgModel(&ck);
        defer model.deinit();
        try testing.expectEqualSlices(f32, want, try logits(a, &model));
    }

    // mtp too; then through the CLI: verify with the flag, load says what is off
    try cwd.deleteFile(io, mtp[0]);
    try testing.expectError(error.StaleStamp, mount.open(io, gpa, o.out_dir));
    const zcli = @import("../cli/zir.zig");
    var sink: std.Io.Writer.Allocating = .init(a);
    try testing.expect(try zcli.run(io, gpa, &.{ "verify", "--allow-unsigned", o.out_dir }, &sink.writer) != 0);
    try testing.expect(try zcli.run(io, gpa, &.{ "verify", "--allow-missing-optional", o.out_dir }, &sink.writer) != 0); // unsigned
    try testing.expectEqual(0, try zcli.run(io, gpa, &.{ "verify", "--allow-missing-optional", "--allow-unsigned", o.out_dir }, &sink.writer));
    try testing.expect(std.mem.indexOf(u8, sink.written(), "mtp: not installed") != null);
    {
        var ck: Checkpoint = undefined;
        var model = try load.model(io, gpa, a, o.out_dir, &ck, &sink.writer);
        defer ck.deinit();
        defer model.deinit();
        try testing.expect(!mount.present(&ck, "vision") and !mount.present(&ck, "mtp"));
        try testing.expect(std.mem.indexOf(u8, sink.written(), "the package has no vision component") != null);
        try testing.expect(std.mem.indexOf(u8, sink.written(), "the package has no mtp component") != null);
    }

    // vision back: stale until verified; half of it: refused, even with the option
    try cwd.writeFile(io, .{ .sub_path = vis[0], .data = v0 });
    try cwd.writeFile(io, .{ .sub_path = vis[1], .data = v1 });
    try testing.expectError(error.StaleStamp, mount.open(io, gpa, o.out_dir));
    try cwd.deleteFile(io, vis[1]);
    try testing.expectError(error.StaleStamp, mount.open(io, gpa, o.out_dir));
    try testing.expectError(error.PartialComponent, zv.verifyWith(io, gpa, o.out_dir, allow, null));
    try cwd.writeFile(io, .{ .sub_path = vis[1], .data = v1 });
    try testing.expectError(error.NotVerified, mount.open(io, gpa, o.out_dir));
    r = try zv.verifyWith(io, gpa, o.out_dir, allow, null);
    try testing.expectEqualStrings("mtp", r.absent[0..r.n_absent][0]);
    {
        var ck = try mount.open(io, gpa, o.out_dir);
        defer ck.deinit();
        try testing.expect(mount.present(&ck, "vision") and !mount.present(&ck, "mtp"));
    }

    // a required shard is never optional
    try cwd.deleteFile(io, ple_sh[0]);
    try testing.expectError(error.MissingShard, mount.open(io, gpa, o.out_dir));
    try testing.expectError(error.MissingShard, zv.verify(io, gpa, o.out_dir, null));
    try testing.expectError(error.MissingShard, zv.verifyWith(io, gpa, o.out_dir, allow, null));
    try testing.expectError(error.NotVerified, mount.open(io, gpa, o.out_dir));
}

/// Resident pages of a mapping, Linux /proc/self/pagemap present bits over [ptr,ptr+len);
/// null elsewhere. (mincore reports page-cache presence for file mappings, which
/// readahead fills without faulting the PTEs — not residency.)
fn residentPages(ptr: [*]const u8, len: usize) ?usize {
    if (@import("builtin").os.tag != .linux) return null;
    const page = std.heap.pageSize();
    const npages = len / page;
    if (npages == 0) return 0;
    const io = testing.io;
    var f = std.Io.Dir.cwd().openFile(io, "/proc/self/pagemap", .{}) catch return null;
    defer f.close(io);
    var buf: [8192]u8 = undefined;
    var at: usize = @intFromPtr(ptr) / page * 8;
    var n: usize = 0;
    while (at < (@intFromPtr(ptr) / page + npages) * 8) {
        const want: usize = @min(buf.len, (@intFromPtr(ptr) / page + npages) * 8 - at);
        const got = f.readPositionalAll(io, buf[0..want], at) catch return null;
        if (got != want) return null;
        for (0..want / 8) |i| if (buf[i * 8 + 7] & 0x80 != 0) {
            n += 1;
        };
        at += want;
    }
    return n;
}

test "zir load: experts stay demand-faulted under a small --ram budget" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    const page = std.heap.pageSize();
    const o = opts(&f, "plazy", false);
    _ = try zb.build(io, gpa, &o, null);
    _ = try zv.verify(io, gpa, o.out_dir, null);
    var sink: std.Io.Writer.Allocating = .init(f.arena.allocator());
    defer sink.deinit();
    var ck: Checkpoint = undefined;
    var model = try load.model(io, gpa, f.arena.allocator(), o.out_dir, &ck, &sink.writer);
    defer ck.deinit();
    defer model.deinit();
    const w = ck.experts_window orelse return error.SkipZigTest; // single part: already lazy
    const pages = w.len / page;
    // Before attach: mount copied only edge pages (<=2 per 64 KiB part); the
    // file-backed interiors must still be cold. A whole-file copy (the macOS
    // flood) would fault every page here. (Linux mincore; null elsewhere.)
    if (residentPages(w.ptr, w.len)) |rp| {
        var interior_pages: usize = 0;
        for (w.file_ranges orelse &.{}) |r| interior_pages += (r[1] - r[0]) / page;
        try testing.expect(rp <= pages - interior_pages); // only copied edges resident
    }
    // Attach under a budget smaller than the file: the plan must really cap
    // resident experts (rb.current.experts < w.len), capResident must release
    // the tail, and the logits must stay bit-exact (demand faults read back).
    const rb = engine.ram_budget;
    const saved = .{ rb.request, rb.current };
    defer rb.request, rb.current = saved;
    // Smallest budget ram_budget.split accepts for this file (Params.minimum with
    // the real placement sizes, via a probe split), then use it: its experts share
    // is below the file. 4 GiB was larger than the tiny file and capped nothing.
    rb.request = null;
    rb.current = null;
    var z = engine.placement.qwen4;
    z.experts_file = w.len;
    const p = engine.ram_budget.Params{};
    // Find a total split() accepts whose experts share is below this file, by
    // stepping down 1 MiB from a start where room (n - fixed - ple - kv) is
    // safely positive (else split underflows); the share drops below the file
    // while room is still > sess0, above the underflow region. The old 4 GiB
    // request was larger than the whole tiny file and capped nothing.
    const kv_top: u64 = z.conv_fixed + @min(engine.placement.want.ctx, engine.placement.working) * z.conv_tok;
    const base: u64 = p.fixed + p.ple_max + kv_top + 2 * w.len;
    var probe: u64 = base + base / 31; // covers sess0 = n/32 at the result
    var at_min = try engine.ram_budget.split(z, probe, engine.placement.want.ctx, p);
    while (at_min.experts >= w.len) {
        probe -= 1 << 20;
        at_min = try engine.ram_budget.split(z, probe, engine.placement.want.ctx, p);
    }
    try testing.expect(at_min.experts < w.len);
    rb.request = probe;
    rb.current = null;
    _ = try load.useExperts(io, f.arena.allocator(), &ck, &model, null, &sink.writer);
    try testing.expect(rb.current != null);
    try testing.expect(rb.current.?.experts < w.len); // the budget really caps this file
    // Per-page present check: no run of 4+ resident pages past `keep` in a file range.
    if (residentPages(w.ptr, w.len)) |_| {
        const keep = @as(usize, @intCast(std.mem.alignBackward(u64, rb.current.?.experts, page)));
        const vec = try testing.allocator.alloc(u8, w.len / page * 8);
        defer testing.allocator.free(vec);
        var pm = std.Io.Dir.cwd().openFile(io, "/proc/self/pagemap", .{}) catch return error.SkipZigTest;
        defer pm.close(io);
        _ = try pm.readPositionalAll(io, vec, @intFromPtr(w.ptr) / page * 8);
        for (w.file_ranges orelse &.{}) |r| {
            const a: usize = @max(r[0], keep);
            if (r[1] <= a) continue;
            var run: usize = 0;
            var i: usize = a;
            while (i < r[1]) : (i += page) {
                const pno = i / page;
                run = if (vec[pno * 8 + 7] & 0x80 != 0) run + 1 else 0;
                try testing.expect(run < 4);
            }
        }
    }
    // Demand-faulted bytes read back exact: logits match the raw checkpoint's.
    var raw = Checkpoint.init(gpa);
    defer raw.deinit();
    try raw.addSafetensors(f.st);
    const want = try rawLogits(&f, &raw);
    const got = try logits(f.arena.allocator(), &model);
    // useExperts installed expert tiers (load_tier.setup) over this model: stop
    // their driver thread and clear the global before the model goes, so no
    // later test rebalances over freed layers.
    @import("../engine/xtier.zig").stop();
    if (@import("../engine/xtier.zig").current) |t| t.destroy(std.heap.page_allocator);
    @import("../engine/xtier.zig").current = null;
    try testing.expectEqualSlices(f32, want, got);
}

test "zir load: ZINC_EXPERTS_RANDOM advises the experts' file views themselves (smaps rr)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const o = opts(&f, "prand", false);
    _ = try zb.build(io, testing.allocator, &o, null);
    _ = try zv.verify(io, testing.allocator, o.out_dir, null);
    const filemap = @import("../engine/filemap.zig");
    const saved = filemap.random_views;
    defer filemap.random_views = saved;
    for ([_]bool{ true, false }) |on| {
        filemap.random_views = on;
        var sink: std.Io.Writer.Allocating = .init(f.arena.allocator());
        defer sink.deinit();
        var ck: Checkpoint = undefined;
        var model = try load.model(io, testing.allocator, f.arena.allocator(), o.out_dir, &ck, &sink.writer);
        defer ck.deinit();
        defer model.deinit();
        if (ck.experts_window) |w| {
            const r = (w.file_ranges orelse return error.SkipZigTest)[0];
            try testing.expectEqual(@as(?bool, on), filemap.randomAt(testing.allocator, @intFromPtr(w.ptr) + r[0]));
        } else {
            const b = ck.experts.?.bytes; // single part: bytes() view, advised in experts()
            try testing.expectEqual(@as(?bool, on), filemap.randomAt(testing.allocator, @intFromPtr(b.ptr)));
        }
    }
}

test "zir load: ZINC_EXPERTS_RANDOM advises a single-part package's experts view (smaps rr)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    var o = opts(&f, "prand1", false);
    o.shard_max = 1 << 30; // one part: experts() takes bytes(), not the window
    _ = try zb.build(io, testing.allocator, &o, null);
    _ = try zv.verify(io, testing.allocator, o.out_dir, null);
    const filemap = @import("../engine/filemap.zig");
    const saved = filemap.random_views;
    defer filemap.random_views = saved;
    for ([_]bool{ true, false }) |on| {
        filemap.random_views = on;
        var sink: std.Io.Writer.Allocating = .init(f.arena.allocator());
        defer sink.deinit();
        var ck: Checkpoint = undefined;
        var model = try load.model(io, testing.allocator, f.arena.allocator(), o.out_dir, &ck, &sink.writer);
        defer ck.deinit();
        defer model.deinit();
        try testing.expect(ck.experts_window == null); // the single-part path
        try testing.expectEqual(@as(?bool, on), filemap.randomAt(testing.allocator, @intFromPtr(ck.experts.?.bytes.ptr)));
    }
}

test "zir load: capResident never releases copied (non-file-backed) pages" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no anonymous mmap
    const page = std.heap.pageSize();
    const len = page * 64;
    const m = try std.posix.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(m);
    for (0..len / page) |i| m[i * page] = @truncate(i + 1); // copied bytes: only copy
    // Window whose file-backed range is pages [32,48): budget keeps 8 pages.
    // The copied tail past the budget must stay resident and exact; only the
    // file-backed range may go cold.
    const ranges = [_][2]usize{.{ page * 32, page * 48 }};
    mount.capResident(.{ .ptr = m.ptr, .len = len, .budget = page * 8, .file_ranges = &ranges });
    if (residentPages(m.ptr, len)) |rp| {
        try testing.expectEqual(@as(usize, len / page - 16), rp); // only [32,48) released
        for (48..64) |i| try testing.expectEqual(@as(u8, @truncate(i + 1)), m[i * page]); // copied tail intact
        for (0..8) |i| try testing.expectEqual(@as(u8, @truncate(i + 1)), m[i * page]);
    }
}

test "zir load: partEdges clamps a short mid-page congruent part" {
    const pg: usize = 4096;
    const addr: usize = pg + 100; // mid-page
    // 50-byte part, congruent (off % pg == addr % pg): no interior, whole part copied
    try std.testing.expectEqual([2]usize{ 50, 50 }, mount.partEdges(addr, 50, pg, true));
    // part ending exactly at the next page boundary: lead may reach n, tail=lead
    try std.testing.expectEqual([2]usize{ pg - 100, pg - 100 }, mount.partEdges(addr, pg - 100, pg, true));
    // longer congruent part: interior [lead, aligned tail)
    try std.testing.expectEqual([2]usize{ pg - 100, 2 * pg - 100 }, mount.partEdges(addr, 2 * pg, pg, true));
    // non-congruent: whole part copied
    try std.testing.expectEqual([2]usize{ 5000, 5000 }, mount.partEdges(addr, 5000, pg, false));
    // page-aligned start: no lead copy
    try std.testing.expectEqual([2]usize{ 0, pg }, mount.partEdges(0, pg + 10, pg, true));
}

test "zir load: capResident hands back pages past the budget without reading" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no anonymous mmap
    const page = std.heap.pageSize();
    const len = page * 64;
    const m = try std.posix.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(m);
    // Fault every page in, then cap to 8 pages: the tail must go cold again.
    for (0..len / page) |i| m[i * page] = 1;
    if (residentPages(m.ptr, len)) |rp| try testing.expectEqual(@as(usize, len / page), rp);
    mount.capResident(.{ .ptr = m.ptr, .len = len, .budget = page * 8 });
    if (residentPages(m.ptr, len)) |rp| try testing.expect(rp <= 8);
    // Untouched mapping: capResident faults nothing in.
    const m2 = try std.posix.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(m2);
    mount.capResident(.{ .ptr = m2.ptr, .len = len, .budget = page * 8 });
    if (residentPages(m2.ptr, len)) |rp| try testing.expectEqual(@as(usize, 0), rp);
}

test "zir pull --from: a directory mirror mounts and gens with no checkpoint present" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    const a = f.arena.allocator();
    const cwd = std.Io.Dir.cwd();
    const o = opts(&f, "pkg", true);
    _ = try zb.build(io, gpa, &o, null);
    try cwd.rename(o.out_dir, cwd, f.path("mirror"), io); // the built tree is the mirror
    const pull = @import("pull.zig");
    const dest = f.path("dl/zir");
    var po: pull.Options = .{ .dest = dest, .source = .{ .dir = f.path("mirror") }, .allow_unsigned = true, .free = 1 << 40 };
    _ = try pull.run(io, gpa, &po); // downloads, hash-checks, verifies, stamps
    // no checkpoint is named from here on: gen opens only the pulled tree
    var sink: std.Io.Writer.Allocating = .init(a);
    var ck: Checkpoint = undefined;
    var model = try load.model(io, gpa, a, dest, &ck, &sink.writer);
    defer ck.deinit();
    defer model.deinit();
    try testing.expect(load.isPackage(&ck));
    const args = [_][]const u8{ "--model", dest, "--prompt", "hi go", "--max-tokens", "3", "--gpu", "off", "--threads", "1", "--no-ascii-only" };
    sink.clearRetainingCapacity();
    try testing.expectEqual(0, try gen.run(io, gpa, &args, &sink.writer));
    try testing.expect(std.mem.indexOf(u8, sink.written(), "experts from the package") != null);
    // and with no model at all, the hint is zn pull
    var ck2: Checkpoint = undefined;
    sink.clearRetainingCapacity();
    try testing.expectError(error.FileNotFound, load.model(io, gpa, a, f.path("nowhere"), &ck2, &sink.writer));
    try testing.expect(std.mem.indexOf(u8, sink.written(), "zn pull") != null);
}
