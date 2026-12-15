//! ZIR on synthetic inputs: a small checkpoint with 128-wide experts and a fake Q4ZB file.
const std = @import("std");
const testing = std.testing;
const mf = @import("manifest.zig");
const zb = @import("build.zig");
const zv = @import("verify.zig");
const stamp = @import("stamp.zig");
const bpx = @import("../engine/bpx.zig");
const gpu = @import("../engine/gpu.zig");
const rowq = @import("../quant/rowq.zig");
const model_zig = @import("../engine/model.zig");
const tiny = @import("../engine/testdata.zig");
const Checkpoint = @import("../engine/checkpoint.zig").Checkpoint;
const Config = @import("../engine/config.zig").Config;

const T = struct { name: []const u8, dtype: []const u8 = "BF16", shape: []const usize };

fn fill(bytes: []u8, seed: u64) void {
    var r = std.Random.DefaultPrng.init(seed);
    for (std.mem.bytesAsSlice(u16, bytes)) |*v| {
        // bf16 in roughly [-2, 2]: sign, exponent 120..127, any mantissa
        v.* = @as(u16, r.random().int(u1)) << 15 | @as(u16, 120 + r.random().uintLessThan(u16, 8)) << 7 | r.random().int(u7);
    }
}

fn safetensors(a: std.mem.Allocator, ts: []const T) ![]u8 {
    var hdr: std.Io.Writer.Allocating = .init(a);
    var off: usize = 0;
    try hdr.writer.writeByte('{');
    for (ts, 0..) |t, i| {
        var n: usize = if (std.mem.eql(u8, t.dtype, "I64")) 8 else 2;
        for (t.shape) |d| n *= d;
        if (i > 0) try hdr.writer.writeByte(',');
        try hdr.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ t.name, t.dtype });
        try std.json.Stringify.value(t.shape, .{}, &hdr.writer);
        try hdr.writer.print(",\"data_offsets\":[{d},{d}]}}", .{ off, off + n });
        off += n;
    }
    try hdr.writer.writeByte('}');
    const h = hdr.written();
    const out = try a.alloc(u8, 8 + h.len + off);
    std.mem.writeInt(u64, out[0..8], h.len, .little);
    @memcpy(out[8..][0..h.len], h);
    fill(out[8 + h.len ..], 7);
    return out;
}

pub const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    tmp: testing.TmpDir,
    root: []const u8,
    opts: zb.Options,

    pub fn path(f: *Fixture, sub: []const u8) []const u8 {
        return std.fmt.allocPrint(f.arena.allocator(), "{s}/{s}", .{ f.root, sub }) catch unreachable;
    }

    pub fn deinit(f: *Fixture) void {
        f.tmp.cleanup();
        f.arena.deinit();
    }
};

const L = 5; // the tiny config's layer count
const E = 4;

pub fn fixture() !Fixture {
    const io = testing.io;
    var f: Fixture = .{ .arena = .init(testing.allocator), .tmp = testing.tmpDir(.{}), .root = undefined, .opts = undefined };
    errdefer f.deinit();
    const a = f.arena.allocator();
    f.root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});

    // the tiny config with 128-wide experts, so the Q4ZB layout applies
    var cfg = try a.dupe(u8, tiny.config);
    for ([_][2][]const u8{
        .{ "\"hidden_size\": 48", "\"hidden_size\": 128" },
        .{ "\"num_experts\": 8", "\"num_experts\": 4" },
        .{ "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 128" },
    }) |r| cfg = try std.mem.replaceOwned(u8, a, cfg, r[0], r[1]);

    var ts: std.ArrayList(T) = .empty;
    const lm = "model.language_model.";
    try ts.appendSlice(a, &.{
        .{ .name = "lm_head.weight", .shape = &.{ 8, 128 } },
        .{ .name = lm ++ "embed_tokens.weight", .shape = &.{ 8, 128 } },
        .{ .name = lm ++ "layers.0.linear_attn.in_proj_qkv.weight", .shape = &.{ 4, 128 } },
        .{ .name = lm ++ "layers.0.linear_attn.A_log", .shape = &.{4} },
        .{ .name = lm ++ "layers.0.mlp.gate.weight", .shape = &.{ E, 128 } },
        // 75 KiB (alone over the 64 KiB shard limit) then 50 KiB (rolls over to a new shard)
        .{ .name = lm ++ "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", .shape = &.{ 300, 128 } },
        .{ .name = lm ++ "layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", .shape = &.{ 200, 128 } },
        .{ .name = lm ++ "layers.1.ple.ple_embedding.layer_multipliers", .dtype = "I64", .shape = &.{3} },
        .{ .name = "model.visual.blocks.0.norm1.weight", .shape = &.{128} },
    });
    for (0..L) |li| {
        try ts.append(a, .{ .name = try std.fmt.allocPrint(a, lm ++ "layers.{d}.mlp.experts.gate_up_proj", .{li}), .shape = &.{ E, 256, 128 } });
        try ts.append(a, .{ .name = try std.fmt.allocPrint(a, lm ++ "layers.{d}.mlp.experts.down_proj", .{li}), .shape = &.{ E, 128, 128 } });
    }
    const st = try safetensors(a, ts.items);

    // a Q4ZB file with the right header; its payload is noise
    var ck = Checkpoint.init(testing.allocator);
    defer ck.deinit();
    try ck.addSafetensors(st);
    const c = try Config.parse(a, cfg);
    const l: bpx.Layout = .{ .layers = L, .experts = E, .hidden = 128, .inter = 128 };
    const ex = try a.alloc(u8, l.fileBytes());
    fill(ex, 9);
    const h: bpx.Header = .{ .fingerprint = try zb.fingerprint(&ck, &c), .layers = L, .experts = E, .hidden = 128, .inter = 128 };
    @memcpy(ex[0..@sizeOf(bpx.Header)], std.mem.asBytes(&h));

    const d = f.tmp.dir;
    try d.createDirPath(io, "model/tokenizer-compat");
    try d.writeFile(io, .{ .sub_path = "model/config.json", .data = cfg });
    try d.writeFile(io, .{ .sub_path = "model/model.safetensors", .data = st });
    try d.writeFile(io, .{ .sub_path = "model/tokenizer-compat/tokenizer.json", .data = "{\"model\":{}}" });
    try d.writeFile(io, .{ .sub_path = "model/chat_template.jinja", .data = "{{ messages }}" });
    try d.writeFile(io, .{ .sub_path = "model/LICENSE", .data = "Apache License 2.0" });
    try d.writeFile(io, .{ .sub_path = "experts.q4x", .data = ex });
    try d.writeFile(io, .{ .sub_path = "mtp.safetensors", .data = try safetensors(a, &.{.{ .name = "mtp.fc_hidden.weight", .shape = &.{ 4, 128 } }}) });
    f.opts = .{
        .model_dir = f.path("model"),
        .experts = f.path("experts.q4x"),
        .mtp = f.path("mtp.safetensors"),
        .out_dir = f.path("pkg"),
        .shard_max = 64 << 10, // many shards, experts in many parts
        .revision = "0123456789abcdef0123456789abcdef01234567",
    };
    return f;
}

fn readAt(f: *Fixture, m: *const mf.Manifest, p: mf.Part) ![]u8 {
    const a = f.arena.allocator();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(testing.io, f.path(try std.fmt.allocPrint(a, "pkg/shards/{s}", .{m.shards[p.shard].sha256})), a, .unlimited);
    return bytes[@intCast(p.offset)..][0..@intCast(p.bytes)];
}

fn find(m: *const mf.Manifest, name: []const u8) ?*const mf.Entry {
    for (m.components) |c| for (c.entries) |*e| if (std.mem.eql(u8, e.name, name)) return e;
    return null;
}

test "zir: build, verify, and the stored bytes are what the engine would make" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const s = try zb.build(io, testing.allocator, &f.opts, null);
    try testing.expect(s.shards > 8);
    const r = try zv.verify(io, testing.allocator, f.opts.out_dir, null);
    try testing.expectEqual(s.shards, r.shards);
    try testing.expectEqual(s.bytes, r.bytes);

    var pkg = try zv.open(io, testing.allocator, f.opts.out_dir);
    defer pkg.deinit();
    const m = pkg.manifest();
    for (mf.components) |k| try testing.expect(mf.component(m, k[0]) != null);
    const ple = mf.component(m, "ple").?.entries;
    try testing.expect(ple[0].parts[0].shard != ple[1].parts[0].shard);
    try testing.expect(ple[0].parts[0].bytes > f.opts.shard_max);
    try testing.expect(find(m, "model.language_model.layers.0.mlp.experts.down_proj") == null);
    try testing.expect(find(m, "model.language_model.layers.0.mlp.gate.weight").?.exact);
    try testing.expectEqual(mf.Codec.q8r64, find(m, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight").?.codec.?);
    try testing.expectEqual(mf.Codec.raw, find(m, "model.language_model.embed_tokens.weight").?.codec.?);
    try testing.expectEqualStrings("{{ messages }}", try readAt(&f, m, find(m, "chat_template.jinja").?.parts[0]));
    try testing.expectEqualStrings("Apache License 2.0", try readAt(&f, m, find(m, "LICENSE").?.parts[0]));
    try testing.expect(find(m, "model.visual.blocks.0.norm1.weight") != null);

    // lm_head: gpu.zig's int8 rows, byte for byte
    var ck = try Checkpoint.openDir(io, testing.allocator, f.opts.model_dir);
    defer ck.deinit();
    const src = ck.get("lm_head.weight").?.data;
    const got = try readAt(&f, m, find(m, "lm_head.weight").?.parts[0]);
    const rb = comptime gpu.Gpu.q8RowBytes(128);
    for (0..8) |row| {
        var w: [128]f32 = undefined;
        for (&w, 0..) |*v, i| v.* = @bitCast(@as(u32, std.mem.readInt(u16, src[row * 256 + 2 * i ..][0..2], .little)) << 16);
        var want: [rb]u8 = @splat(0);
        gpu.quantRowQ8(&w, &want);
        try testing.expectEqualSlices(u8, &want, got[row * rb ..][0..rb]);
    }

    // the experts parts concatenate back to the Q4ZB file
    const ex = try std.Io.Dir.cwd().readFileAlloc(io, f.opts.experts, f.arena.allocator(), .unlimited);
    const e = find(m, "experts").?;
    try testing.expect(e.parts.len > 1);
    var at: usize = 0;
    for (e.parts) |p| {
        const b = try readAt(&f, m, p);
        try testing.expectEqualSlices(u8, ex[at..][0..b.len], b);
        at += b.len;
    }
    try testing.expectEqual(ex.len, at);

    // a second build into the same place is refused
    try testing.expectError(error.PackageExists, zb.build(io, testing.allocator, &f.opts, null));
}

test "zir: a flipped byte or a missing shard fails verification" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    _ = try zb.build(io, testing.allocator, &f.opts, null);
    var pkg = try zv.open(io, testing.allocator, f.opts.out_dir);
    defer pkg.deinit();
    const m = pkg.manifest();
    const a = f.arena.allocator();
    const s0 = f.path(try std.fmt.allocPrint(a, "pkg/shards/{s}", .{m.shards[3].sha256}));
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, s0, a, .unlimited);
    bytes[bytes.len / 2] ^= 1; // same size: only the hash can catch it
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = s0, .data = bytes });
    try testing.expectError(error.HashMismatch, zv.verify(io, testing.allocator, f.opts.out_dir, null));
    bytes[bytes.len / 2] ^= 1;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = s0, .data = bytes[0 .. bytes.len - 1] });
    try testing.expectError(error.ShardSize, zv.verify(io, testing.allocator, f.opts.out_dir, null));
    try std.Io.Dir.cwd().deleteFile(io, s0);
    try testing.expectError(error.MissingShard, zv.verify(io, testing.allocator, f.opts.out_dir, null));
}

test "zir: verify writes a stamp; a missing, stale or damaged stamp is refused" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    const dir = f.opts.out_dir;
    _ = try zb.build(io, gpa, &f.opts, null);
    var pkg = try zv.open(io, gpa, dir);
    defer pkg.deinit();
    const m = pkg.manifest();
    try testing.expectError(error.NotVerified, stamp.check(io, gpa, dir, pkg.raw, m));
    _ = try zv.verify(io, gpa, dir, null);
    _ = try stamp.check(io, gpa, dir, pkg.raw, m);
    // another manifest than the one verified
    const other = try std.mem.concat(gpa, u8, &.{ pkg.raw, " " });
    defer gpa.free(other);
    try testing.expectError(error.StaleStamp, stamp.check(io, gpa, dir, other, m));
    // a shard touched after the verify (same size: only the mtime shows it)
    const a = f.arena.allocator();
    const s0 = f.path(try std.fmt.allocPrint(a, "pkg/shards/{s}", .{m.shards[2].sha256}));
    const sf = try std.Io.Dir.cwd().openFile(io, s0, .{ .mode = .read_write });
    const st = try sf.stat(io);
    try sf.setTimestamps(io, .{ .modify_timestamp = .{ .new = .{ .nanoseconds = st.mtime.nanoseconds - 1_000_000_000 } } });
    sf.close(io);
    try testing.expectError(error.StaleStamp, stamp.check(io, gpa, dir, pkg.raw, m));
    _ = try zv.verify(io, gpa, dir, null);
    _ = try stamp.check(io, gpa, dir, pkg.raw, m);
    // a damaged stamp
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = f.path("pkg/" ++ stamp.file_name), .data = "zir-stamp 2\ngarbage\n" });
    try testing.expectError(error.StaleStamp, stamp.check(io, gpa, dir, pkg.raw, m));
    // a flipped byte that keeps size and mtime: only a verify sees it, and that drops the stamp
    _ = try zv.verify(io, gpa, dir, null);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, s0, a, .unlimited);
    const before = try std.Io.Dir.cwd().statFile(io, s0, .{});
    bytes[bytes.len / 2] ^= 1;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = s0, .data = bytes });
    const sf2 = try std.Io.Dir.cwd().openFile(io, s0, .{ .mode = .read_write });
    try sf2.setTimestamps(io, .{ .modify_timestamp = .{ .new = before.mtime } });
    sf2.close(io);
    _ = try stamp.check(io, gpa, dir, pkg.raw, m);
    try testing.expectError(error.HashMismatch, zv.verify(io, gpa, dir, null));
    try testing.expectError(error.NotVerified, stamp.check(io, gpa, dir, pkg.raw, m));
}

/// Parse the built manifest, change it with `edit`, and expect mf.parse to refuse it.
fn refuse(f: *Fixture, want: anyerror, edit: *const fn (*std.json.Value, std.mem.Allocator) anyerror!void) !void {
    const a = f.arena.allocator();
    const raw = try std.Io.Dir.cwd().readFileAlloc(testing.io, f.path("pkg/manifest.json"), a, .unlimited);
    var v = try std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{});
    try edit(&v, a);
    const out = try std.json.Stringify.valueAlloc(a, v, .{});
    try testing.expectError(want, mf.parse(testing.allocator, out));
}

fn obj(v: std.json.Value, k: []const u8) *std.json.Value {
    return v.object.getPtr(k).?;
}

fn firstPart(v: *std.json.Value) *std.json.Value {
    // components[2] is "embed": one tensor, one part
    return &obj(obj(v.*, "components").array.items[2].object.getPtr("entries").?.array.items[0], "parts").array.items[0];
}

const edits = struct {
    fn schema(v: *std.json.Value, _: std.mem.Allocator) !void {
        obj(v.*, "schema").* = .{ .integer = 2 };
    }
    fn format(v: *std.json.Value, _: std.mem.Allocator) !void {
        obj(v.*, "format").* = .{ .string = "qpk" };
    }
    fn offset(v: *std.json.Value, _: std.mem.Allocator) !void {
        obj(firstPart(v).*, "offset").* = .{ .integer = 1 << 30 };
    }
    fn misaligned(v: *std.json.Value, _: std.mem.Allocator) !void {
        obj(firstPart(v).*, "offset").* = .{ .integer = 1 };
    }
    fn shardIndex(v: *std.json.Value, _: std.mem.Allocator) !void {
        obj(firstPart(v).*, "shard").* = .{ .integer = 9999 };
    }
    fn hash(v: *std.json.Value, _: std.mem.Allocator) !void {
        obj(obj(v.*, "shards").array.items[0], "sha256").* = .{ .string = "ABCD" };
    }
    fn hashUpper(v: *std.json.Value, a: std.mem.Allocator) !void {
        const s = obj(obj(v.*, "shards").array.items[0], "sha256");
        s.* = .{ .string = try std.ascii.allocUpperString(a, s.string) };
    }
    fn cap(v: *std.json.Value, _: std.mem.Allocator) !void {
        try obj(v.*, "requires").array.append(.{ .string = "codec.nvfp4" });
    }
    fn unused(v: *std.json.Value, a: std.mem.Allocator) !void {
        var s: std.json.ObjectMap = .empty;
        try s.put(a, "sha256", .{ .string = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff" });
        try s.put(a, "bytes", .{ .integer = 64 });
        try obj(v.*, "shards").array.append(.{ .object = s });
    }
    fn shape(v: *std.json.Value, a: std.mem.Allocator) !void {
        const e = &obj(v.*, "components").array.items[2].object.getPtr("entries").?.array.items[0];
        var dims = std.json.Array.init(a);
        try dims.appendSlice(&.{ .{ .integer = 9 }, .{ .integer = 128 } });
        obj(e.*, "shape").* = .{ .array = dims };
    }
    fn rowCodec3d(v: *std.json.Value, a: std.mem.Allocator) !void {
        // PLE first entry as q8g32 [2,64,1]: 128 rows of 1 col, rowBytes(1)=3, so 384 bytes.
        for (obj(v.*, "components").array.items) |*c| {
            if (!std.mem.eql(u8, obj(c.*, "name").string, "ple")) continue;
            const e = &obj(c.*, "entries").array.items[0];
            obj(e.*, "codec").* = .{ .string = "q8g32" };
            var dims = std.json.Array.init(a);
            try dims.appendSlice(&.{ .{ .integer = 2 }, .{ .integer = 64 }, .{ .integer = 1 } });
            obj(e.*, "shape").* = .{ .array = dims };
            obj(obj(e.*, "parts").array.items[0], "bytes").* = .{ .integer = 384 };
        }
        try obj(v.*, "requires").array.append(.{ .string = "codec.q8g32" });
    }
    fn fileName(v: *std.json.Value, _: std.mem.Allocator) !void {
        const e = &obj(v.*, "components").array.items[0].object.getPtr("entries").?.array.items[0];
        obj(e.*, "name").* = .{ .string = "../../.bashrc" };
    }
    fn empty(v: *std.json.Value, a: std.mem.Allocator) !void {
        obj(obj(v.*, "components").array.items[2], "entries").* = .{ .array = std.json.Array.init(a) };
    }
    fn wrongKind(v: *std.json.Value, _: std.mem.Allocator) !void {
        const e = &obj(v.*, "components").array.items[2].object.getPtr("entries").?.array.items[0];
        obj(e.*, "kind").* = .{ .string = "q4zb" };
    }
    fn missing(v: *std.json.Value, _: std.mem.Allocator) !void {
        _ = obj(v.*, "components").array.orderedRemove(1); // tokenizer
    }
};

test "zir: malformed manifests are refused" {
    var f = try fixture();
    defer f.deinit();
    _ = try zb.build(testing.io, testing.allocator, &f.opts, null);
    try refuse(&f, error.UnsupportedSchema, edits.schema);
    try refuse(&f, error.UnsupportedFormat, edits.format);
    try refuse(&f, error.BadOffset, edits.offset);
    try refuse(&f, error.BadOffset, edits.misaligned);
    try refuse(&f, error.BadOffset, edits.shardIndex);
    try refuse(&f, error.BadHash, edits.hash);
    try refuse(&f, error.BadHash, edits.hashUpper);
    try refuse(&f, error.UnknownCapability, edits.cap);
    try refuse(&f, error.UnusedShard, edits.unused);
    try refuse(&f, error.BadEntry, edits.shape);
    try refuse(&f, error.BadEntry, edits.rowCodec3d);
    try refuse(&f, error.BadEntry, edits.fileName);
    try refuse(&f, error.BadComponent, edits.missing);
    try refuse(&f, error.BadComponent, edits.empty);
    try refuse(&f, error.BadComponent, edits.wrongKind);
    try testing.expectError(error.BadManifest, mf.parse(testing.allocator, "{\"format\":\"zir\""));
}

test "zir: experts from other weights are refused at build" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const a = f.arena.allocator();
    const ex = try std.Io.Dir.cwd().readFileAlloc(io, f.opts.experts, a, .unlimited);
    ex[8] ^= 1; // fingerprint
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = f.opts.experts, .data = ex });
    try testing.expectError(error.BadExperts, zb.build(io, testing.allocator, &f.opts, null));
}

test "zir: the default revision needs config and every weight file to agree" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    f.opts.revision = null;
    const d = f.tmp.dir;
    const rev = "89abcdef0123456789abcdef0123456789abcdef\n";
    try d.createDirPath(io, "model/.cache/huggingface/download");
    try d.writeFile(io, .{ .sub_path = "model/.cache/huggingface/download/config.json.metadata", .data = rev });
    try testing.expectError(error.NoRevision, zb.build(io, testing.allocator, &f.opts, null));
    try d.writeFile(io, .{ .sub_path = "model/.cache/huggingface/download/model.safetensors.metadata", .data = rev });
    _ = try zb.build(io, testing.allocator, &f.opts, null);
    var pkg = try zv.open(io, testing.allocator, f.opts.out_dir);
    defer pkg.deinit();
    try testing.expectEqualStrings(rev[0..40], pkg.manifest().provenance.upstream_revision);
}

test "zir: every tiny-model tensor has a component; fingerprint matches xfile's" {
    var ck = Checkpoint.init(testing.allocator);
    defer ck.deinit();
    try ck.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(testing.allocator, &ck, tiny.config);
    defer model.deinit();
    try testing.expectEqual(model_zig.xfile.fingerprint(&model), try zb.fingerprint(&ck, &model.cfg));
    const o: zb.Options = .{ .model_dir = "", .experts = "", .out_dir = "" };
    var it = ck.map.iterator();
    var skipped: usize = 0;
    while (it.next()) |kv| {
        if (try zb.classify(kv.key_ptr.*, kv.value_ptr.*, &o) == null) skipped += 1;
    }
    try testing.expectEqual(2 * model.layers.len, skipped);
    try testing.expectError(error.UnknownTensor, zb.classify("decoder.weight", ck.get("lm_head.weight").?, &o));
    // --ple-q8 and --no-vision (the tiny n-gram rows are 10 wide: no whole 64-groups, stays raw)
    const pq: zb.Options = .{ .model_dir = "", .experts = "", .out_dir = "", .ple_q8 = true, .vision = false };
    const ng = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    try testing.expectEqual(mf.Codec.raw, (try zb.classify(ng, ck.get(ng).?, &pq)).?.codec);
    var wide = ck.get(ng).?;
    wide.shape = &.{ 2, 64 };
    try testing.expectEqual(mf.Codec.q8r64, (try zb.classify(ng, wide, &pq)).?.codec);
    try testing.expectEqual(mf.Codec.raw, (try zb.classify(ng, wide, &o)).?.codec);
    try testing.expect(try zb.classify("model.visual.x", wide, &pq) == null);
    // a row codec takes any width and wins over --ple-q8
    const pr: zb.Options = .{ .model_dir = "", .experts = "", .out_dir = "", .ple_q8 = true, .ple_rows = .q8g128 };
    try testing.expectEqual(mf.Codec.q8g128, (try zb.classify(ng, ck.get(ng).?, &pr)).?.codec);
}

test "zir: --ple-codec q4g32 stores rowq rows a Table reads back" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    f.opts.ple_rows = .q4g32;
    _ = try zb.build(io, testing.allocator, &f.opts, null);
    _ = try zv.verify(io, testing.allocator, f.opts.out_dir, null);
    var pkg = try zv.open(io, testing.allocator, f.opts.out_dir);
    defer pkg.deinit();
    const m = pkg.manifest();
    var has = false;
    for (m.requires) |r| has = has or std.mem.eql(u8, r, "codec.q4g32");
    try testing.expect(has);
    var ck = try Checkpoint.openDir(io, testing.allocator, f.opts.model_dir);
    defer ck.deinit();
    for (mf.component(m, "ple").?.entries) |e| {
        try testing.expectEqual(mf.Codec.q4g32, e.codec.?);
        const t = ck.get(e.name).?;
        const rows = t.shape[0];
        const want = try f.arena.allocator().alloc(u8, rows * rowq.Codec.q4g32.rowBytes(128));
        var scratch: [128]f32 = undefined;
        rowq.encodeBf16Rows(.q4g32, 128, t.data, &scratch, want);
        const got = try readAt(&f, m, e.parts[0]);
        try testing.expectEqualSlices(u8, want, got);
        const tab = try rowq.Table.init(.q4g32, rows, 128, got);
        var row: [128]f32 = undefined;
        tab.row(rows - 1, &row);
    }
}

// testdata/v1_manifest.json: this fixture's manifest from the builder before stage 3
test "zir: legacy options still give the stage-2 manifest byte for byte, and it parses" {
    var f = try fixture();
    defer f.deinit();
    _ = try zb.build(testing.io, testing.allocator, &f.opts, null);
    const m = try std.Io.Dir.cwd().readFileAlloc(testing.io, f.path("pkg/manifest.json"), f.arena.allocator(), .unlimited);
    const old = @embedFile("testdata/v1_manifest.json");
    try testing.expectEqualStrings(old, m);
    const p = try mf.parse(testing.allocator, old);
    p.deinit();
}

fn needsCap(m: *const mf.Manifest, cap: []const u8) bool {
    for (m.requires) |r| if (std.mem.eql(u8, r, cap)) return true;
    return false;
}

test "zir: rotated and per-layer experts files carry their seed and plan, in requires" {
    var f = try fixture();
    defer f.deinit();
    const io = testing.io;
    const a = f.arena.allocator();
    var l: bpx.Layout = .{ .layers = L, .experts = E, .hidden = 128, .inter = 128 };
    l.plan.gu[1] = .bp2;
    l.plan.dn[3] = .q8;
    const old = try std.Io.Dir.cwd().readFileAlloc(io, f.opts.experts, a, .unlimited);
    const fp = std.mem.bytesToValue(bpx.Header, old[0..@sizeOf(bpx.Header)]).fingerprint;
    const ex = try a.alloc(u8, l.fileBytes());
    fill(ex, 3);
    const h = bpx.Header.make(fp, l, 0x1234_5678_9abc_def0);
    @memcpy(ex[0..@sizeOf(bpx.Header)], std.mem.asBytes(&h));
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = f.opts.experts, .data = ex });
    _ = try zb.build(io, testing.allocator, &f.opts, null);
    _ = try zv.verify(io, testing.allocator, f.opts.out_dir, null);
    var pkg = try zv.open(io, testing.allocator, f.opts.out_dir);
    defer pkg.deinit();
    const m = pkg.manifest();
    try testing.expect(needsCap(m, "experts.rot1") and needsCap(m, "experts.plan1"));
    const q = find(m, "experts").?.q4zb.?;
    try testing.expectEqualStrings("123456789abcdef0", q.rot_seed.?);
    try testing.expectEqualStrings("bp2/q4", q.plan.?[1]);
    try testing.expectEqualStrings("bp3/q8", q.plan.?[3]);
    // a reader that lacks the capability refuses the package before reading the shape
    const bad = try std.mem.replaceOwned(u8, a, pkg.raw, "\"experts.rot1\"", "\"experts.rot9\"");
    try testing.expectError(error.UnknownCapability, mf.parse(testing.allocator, bad));
}
