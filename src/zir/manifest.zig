//! ZIR manifest (docs/23): types, JSON parse and full validation. Nothing in a manifest is
//! trusted until validate() passes; shard bytes are trusted only after their hash matches.
const std = @import("std");
const diag = @import("../engine/diag.zig");
const bpx = @import("../engine/bpx.zig");
const xl = @import("../engine/xlayout.zig");
const Gpu = @import("../engine/gpu.zig").Gpu;
const rowq = @import("../quant/rowq.zig");
pub const Dtype = @import("../pack/safetensors.zig").Dtype;

pub const format = "zir";
pub const schema: u32 = 1;
pub const align_bytes: u64 = 64; // every part starts here
pub const page: u64 = 4096; // experts parts: page-multiple pieces, mappable back to back
pub const max_manifest = 16 << 20;
pub const max_shards = 1 << 16;
pub const max_entries = 1 << 20;
pub const max_parts = 1 << 16;
pub const max_shard_bytes: u64 = 1 << 40;
pub const max_name = 512;
pub const max_dims = 8;

/// Capabilities a reader must have; any it does not know rejects the package.
/// experts.rot1: Hadamard-rotated inputs (rot_seed); experts.plan1: per-layer formats (plan);
/// ple.hot1: PLE row tables with BF16 hot rows beside them (rowq.markHot).
pub const known_caps = [_][]const u8{
    "arch.qwen4_moe", "codec.raw",    "codec.q8r64",   "codec.q8g128", "codec.q4g32", "codec.q8g32",
    "experts.q4zb1",  "experts.rot1", "experts.plan1", "ple.hot1",
};

pub const Kind = enum { file, tensor, q4zb };
pub const Codec = enum {
    raw,
    q8r64,
    q8g128, // rowq: PLE rows
    q4g32,
    q8g32,

    pub fn cap(c: Codec) []const u8 {
        return switch (c) {
            inline else => |k| "codec." ++ @tagName(k),
        };
    }

    /// The rowq codec behind this one, if any.
    pub fn row(c: Codec) ?rowq.Codec {
        return switch (c) {
            .q8g128 => .q8g128,
            .q4g32 => .q4g32,
            .q8g32 => .q8g32,
            else => null,
        };
    }
};

pub const Part = struct { shard: u32, offset: u64, bytes: u64 };
pub const Shard = struct { sha256: []const u8, bytes: u64 };
pub const Q4zb = struct {
    layers: u32,
    experts: u32,
    hidden: u32,
    inter: u32,
    fingerprint: []const u8,
    /// 16 hex digits: inputs Hadamard-rotated with this seed (header rot = 1).
    rot_seed: ?[]const u8 = null,
    /// Each layer's "gate_up/down" formats, e.g. "bp3/q4" (a version 2 header).
    plan: ?[]const []const u8 = null,
};

pub const Entry = struct {
    name: []const u8,
    kind: Kind,
    dtype: ?Dtype = null,
    shape: ?[]const u64 = null,
    codec: ?Codec = null,
    /// Never requantize (routers, shared-expert gate).
    exact: bool = false,
    q4zb: ?Q4zb = null,
    parts: []const Part,
};

pub const Component = struct { name: []const u8, optional: bool, entries: []const Entry };

pub const Provenance = struct {
    upstream_repo: []const u8,
    upstream_revision: []const u8,
    license: []const u8,
    notice: []const u8,
    modified: []const u8,
    converter: []const u8,
};

pub const Manifest = struct {
    format: []const u8,
    schema: u32,
    arch: []const u8,
    provenance: Provenance,
    requires: []const []const u8,
    shards: []const Shard,
    components: []const Component,
};

/// Component names and whether each may be left out.
pub const components = [_]struct { []const u8, bool }{
    .{ "config", false },  .{ "tokenizer", false }, .{ "embed", false },   .{ "trunk", false },
    .{ "lm_head", false }, .{ "ple", false },       .{ "experts", false }, .{ "mtp", true },
    .{ "vision", true },
};

pub const Error = error{
    BadManifest,
    UnsupportedFormat,
    UnsupportedSchema,
    UnknownCapability,
    BadHash,
    BadShard,
    BadOffset,
    BadEntry,
    BadComponent,
    DuplicateName,
    UnusedShard,
    OutOfMemory,
};

/// Parse and validate. Free with the returned Parsed's deinit().
pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) Error!std.json.Parsed(Manifest) {
    if (bytes.len > max_manifest) return fail(Error.BadManifest, "manifest larger than {d} bytes", .{max_manifest});
    // version gate first, so a newer layout fails as "unsupported", not "malformed"
    const Head = struct { format: []const u8, schema: u32 };
    const head = std.json.parseFromSlice(Head, gpa, bytes, .{ .ignore_unknown_fields = true }) catch
        return fail(Error.BadManifest, "manifest is not JSON with format and schema", .{});
    defer head.deinit();
    if (!std.mem.eql(u8, head.value.format, format)) return fail(Error.UnsupportedFormat, "format is '{s}', not 'zir'", .{head.value.format});
    if (head.value.schema != schema) return fail(Error.UnsupportedSchema, "schema {d}; this reader knows {d}", .{ head.value.schema, schema });
    const p = std.json.parseFromSlice(Manifest, gpa, bytes, .{ .ignore_unknown_fields = true, .duplicate_field_behavior = .@"error" }) catch |e| {
        if (e == error.OutOfMemory) return Error.OutOfMemory;
        return fail(Error.BadManifest, "manifest does not match schema {d} ({s})", .{ schema, @errorName(e) });
    };
    errdefer p.deinit();
    try validate(gpa, &p.value);
    return p;
}

pub fn write(m: *const Manifest, w: *std.Io.Writer) !void {
    try std.json.Stringify.value(m.*, .{ .whitespace = .indent_1, .emit_null_optional_fields = false }, w);
    try w.writeByte('\n');
}

fn fail(e: Error, comptime fmt: []const u8, args: anytype) Error {
    diag.set(fmt, args);
    return e;
}

pub fn isHex(s: []const u8, n: usize) bool {
    if (s.len != n) return false;
    for (s) |c| if (!std.ascii.isDigit(c) and !(c >= 'a' and c <= 'f')) return false;
    return true;
}

fn goodName(s: []const u8) bool {
    if (s.len == 0 or s.len > max_name) return false;
    for (s) |c| if (c < 0x20 or c == 0x7f) return false;
    return true;
}

/// A file entry's name becomes a file name at install: bare, no directories.
fn goodFileName(s: []const u8) bool {
    return goodName(s) and s[0] != '.' and std.mem.indexOfAny(u8, s, "/\\") == null;
}

/// Bytes a tensor takes in its codec; null if the shape/dtype/codec cannot be stored.
pub fn tensorBytes(dtype: Dtype, shape: []const u64, codec: Codec) ?u64 {
    if (shape.len == 0 or shape.len > max_dims) return null;
    var n: u64 = 1;
    for (shape) |d| {
        if (d == 0) return null;
        n = std.math.mul(u64, n, d) catch return null;
    }
    switch (codec) {
        .raw => return std.math.mul(u64, n, dtype.size()) catch null,
        .q8r64 => {
            if (dtype != .bf16 and dtype != .f16 and dtype != .f32) return null;
            const cols = shape[shape.len - 1];
            if (cols % 64 != 0 or cols > 1 << 32) return null;
            return std.math.mul(u64, n / cols, Gpu.q8RowBytes(@intCast(cols))) catch null;
        },
        .q8g128, .q4g32, .q8g32 => {
            if (dtype != .bf16 and dtype != .f16 and dtype != .f32) return null;
            const cols = shape[shape.len - 1];
            if (shape.len != 2 or cols > 1 << 32) return null;
            return std.math.mul(u64, n / cols, codec.row().?.rowBytes(@intCast(cols))) catch null;
        },
    }
}

/// The layout with the plan's formats; null if the plan cannot be read.
pub fn q4zbLayout(q: Q4zb) ?bpx.Layout {
    if (q.layers == 0 or q.layers > xl.max_layers) return null;
    var l: bpx.Layout = .{ .layers = q.layers, .experts = q.experts, .hidden = q.hidden, .inter = q.inter };
    const p = q.plan orelse return l;
    if (p.len != q.layers or p.len > xl.max_layers) return null;
    for (p, 0..) |s, li| {
        const slash = std.mem.indexOfScalar(u8, s, '/') orelse return null;
        l.plan.gu[li] = std.meta.stringToEnum(bpx.Kind, s[0..slash]) orelse return null;
        l.plan.dn[li] = std.meta.stringToEnum(bpx.Kind, s[slash + 1 ..]) orelse return null;
    }
    return l;
}

/// The capability a format needs beyond experts.plan1, if any. A new expert format (the
/// trellis tcqs7) gets its name here, so a reader without its kernels refuses the package.
pub fn kindCap(k: bpx.Kind) ?[]const u8 {
    return switch (k) {
        .bp2, .bp3, .q4, .q8 => null,
        // not in known_caps yet: zir build takes v1/v2 Q4ZB files only, so no package has it
        .tcq3 => "experts.tcq3",
    };
}

const Span = struct {
    shard: u32,
    lo: u64,
    hi: u64,
    fn less(_: void, a: Span, b: Span) bool {
        return if (a.shard != b.shard) a.shard < b.shard else a.lo < b.lo;
    }
};

pub fn validate(gpa: std.mem.Allocator, m: *const Manifest) Error!void {
    for (m.requires) |cap| {
        for (known_caps) |k| {
            if (std.mem.eql(u8, k, cap)) break;
        } else return fail(Error.UnknownCapability, "needs capability '{s}'", .{cap});
    }
    const pv = &m.provenance;
    if (pv.license.len == 0 or pv.upstream_repo.len == 0 or pv.upstream_revision.len == 0)
        return fail(Error.BadManifest, "provenance needs license, upstream repo and revision", .{});

    if (m.shards.len == 0 or m.shards.len > max_shards) return fail(Error.BadShard, "{d} shards", .{m.shards.len});
    var hashes: std.StringHashMapUnmanaged(void) = .empty;
    defer hashes.deinit(gpa);
    for (m.shards, 0..) |s, i| {
        if (!isHex(s.sha256, 64)) return fail(Error.BadHash, "shard {d}: sha256 is not 64 lowercase hex digits", .{i});
        if (s.bytes == 0 or s.bytes > max_shard_bytes) return fail(Error.BadShard, "shard {d}: {d} bytes", .{ i, s.bytes });
        const gop = try hashes.getOrPut(gpa, s.sha256);
        if (gop.found_existing) return fail(Error.BadShard, "shard {s} listed twice", .{s.sha256});
    }

    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(gpa);
    var names: std.StringHashMapUnmanaged(void) = .empty;
    defer names.deinit(gpa);
    var n_entries: usize = 0;
    for (m.components, 0..) |c, ci| {
        const known = for (components) |k| {
            if (std.mem.eql(u8, k[0], c.name)) break k;
        } else return fail(Error.BadComponent, "unknown component '{s}'", .{c.name});
        if (c.optional != known[1]) return fail(Error.BadComponent, "component '{s}': wrong optional flag", .{c.name});
        for (m.components[0..ci]) |o| if (std.mem.eql(u8, o.name, c.name)) return fail(Error.BadComponent, "component '{s}' twice", .{c.name});
        const want: Kind = if (std.mem.eql(u8, c.name, "config") or std.mem.eql(u8, c.name, "tokenizer")) .file else if (std.mem.eql(u8, c.name, "experts")) .q4zb else .tensor;
        if (c.entries.len == 0 or (want == .q4zb and c.entries.len != 1)) return fail(Error.BadComponent, "component '{s}': {d} entries", .{ c.name, c.entries.len });
        for (c.entries) |e| if (e.kind != want) return fail(Error.BadComponent, "component '{s}' holds a {s}", .{ c.name, @tagName(e.kind) });
        n_entries += c.entries.len;
        if (n_entries > max_entries) return fail(Error.BadEntry, "more than {d} entries", .{max_entries});
        for (c.entries) |*e| {
            try checkEntry(m, e);
            const gop = try names.getOrPut(gpa, e.name);
            if (gop.found_existing) return fail(Error.DuplicateName, "'{s}' twice", .{e.name});
            for (e.parts) |p| try spans.append(gpa, .{ .shard = p.shard, .lo = p.offset, .hi = p.offset + p.bytes });
        }
    }
    for (components) |k| {
        if (k[1]) continue;
        for (m.components) |c| {
            if (std.mem.eql(u8, c.name, k[0])) break;
        } else return fail(Error.BadComponent, "missing component '{s}'", .{k[0]});
    }

    // no overlaps, and every shard holds something (no unreferenced payload)
    std.mem.sort(Span, spans.items, {}, Span.less);
    var used: usize = 0;
    for (spans.items, 0..) |s, i| {
        if (i > 0 and spans.items[i - 1].shard == s.shard and spans.items[i - 1].hi > s.lo)
            return fail(Error.BadOffset, "parts overlap in shard {d} at {d}", .{ s.shard, s.lo });
        if (i == 0 or spans.items[i - 1].shard != s.shard) used += 1;
    }
    if (used != m.shards.len) return fail(Error.UnusedShard, "{d} of {d} shards are referenced", .{ used, m.shards.len });
}

fn checkEntry(m: *const Manifest, e: *const Entry) Error!void {
    if (!goodName(e.name)) return fail(Error.BadEntry, "bad entry name", .{});
    if (e.parts.len == 0 or e.parts.len > max_parts) return fail(Error.BadEntry, "'{s}': {d} parts", .{ e.name, e.parts.len });
    var total: u64 = 0;
    for (e.parts, 0..) |p, i| {
        if (p.shard >= m.shards.len) return fail(Error.BadOffset, "'{s}': shard {d} does not exist", .{ e.name, p.shard });
        const end = std.math.add(u64, p.offset, p.bytes) catch return fail(Error.BadOffset, "'{s}': offset overflows", .{e.name});
        if (p.bytes == 0 or end > m.shards[p.shard].bytes) return fail(Error.BadOffset, "'{s}': bytes {d}..{d} outside shard {d}", .{ e.name, p.offset, end, p.shard });
        if (p.offset % align_bytes != 0) return fail(Error.BadOffset, "'{s}': offset {d} not {d}-aligned", .{ e.name, p.offset, align_bytes });
        if (e.kind == .q4zb and (p.offset % page != 0 or (i + 1 < e.parts.len and p.bytes % page != 0)))
            return fail(Error.BadOffset, "'{s}': experts parts must be whole pages", .{e.name});
        total += p.bytes; // cannot overflow: each part fits a shard of at most 2^40 bytes, 2^16 parts
    }
    if (e.kind != .q4zb and e.parts.len != 1) return fail(Error.BadEntry, "'{s}': only experts span parts", .{e.name});
    switch (e.kind) {
        .file => {
            if (e.dtype != null or e.shape != null or e.codec != null or e.q4zb != null) return fail(Error.BadEntry, "'{s}': file with tensor fields", .{e.name});
            if (!goodFileName(e.name)) return fail(Error.BadEntry, "'{s}': file names are bare", .{e.name});
        },
        .tensor => {
            if (e.q4zb != null) return fail(Error.BadEntry, "'{s}': tensor with experts fields", .{e.name});
            const dt = e.dtype orelse return fail(Error.BadEntry, "'{s}': no dtype", .{e.name});
            const shape = e.shape orelse return fail(Error.BadEntry, "'{s}': no shape", .{e.name});
            const codec = e.codec orelse return fail(Error.BadEntry, "'{s}': no codec", .{e.name});
            if (e.exact and codec != .raw) return fail(Error.BadEntry, "'{s}': exact but quantized", .{e.name});
            const want = tensorBytes(dt, shape, codec) orelse return fail(Error.BadEntry, "'{s}': shape cannot use codec {s}", .{ e.name, @tagName(codec) });
            if (want != total) return fail(Error.BadEntry, "'{s}': {d} bytes, shape says {d}", .{ e.name, total, want });
            if (!needs(m, codec.cap())) return fail(Error.BadEntry, "'{s}': codec not in requires", .{e.name});
            const hot = std.mem.endsWith(u8, e.name, ".ngram_embedding.hot_rows") or std.mem.endsWith(u8, e.name, ".ngram_embedding.hot_ids");
            if (hot and !needs(m, "ple.hot1")) return fail(Error.BadEntry, "'{s}': ple.hot1 not in requires", .{e.name});
        },
        .q4zb => {
            if (e.dtype != null or e.shape != null or e.codec != null) return fail(Error.BadEntry, "'{s}': experts with tensor fields", .{e.name});
            const q = e.q4zb orelse return fail(Error.BadEntry, "'{s}': no experts shape", .{e.name});
            if (!isHex(q.fingerprint, 16)) return fail(Error.BadHash, "'{s}': fingerprint is not 16 lowercase hex digits", .{e.name});
            const l = q4zbLayout(q) orelse return fail(Error.BadEntry, "'{s}': unknown expert formats in plan", .{e.name});
            if (q.rot_seed) |r| if (!isHex(r, 16)) return fail(Error.BadHash, "'{s}': rot_seed is not 16 hex digits", .{e.name});
            if (q.rot_seed != null and !needs(m, "experts.rot1")) return fail(Error.BadEntry, "'{s}': experts.rot1 not in requires", .{e.name});
            if (q.plan != null and !needs(m, "experts.plan1")) return fail(Error.BadEntry, "'{s}': experts.plan1 not in requires", .{e.name});
            if (l.layers == 0 or l.experts == 0 or l.hidden == 0 or l.inter == 0 or !l.ok() or l.hidden > 1 << 20 or l.inter > 1 << 20 or l.experts > 1 << 16 or l.layers > 1 << 12)
                return fail(Error.BadEntry, "'{s}': experts shape cannot be Q4ZB", .{e.name});
            for (0..l.layers) |li| for ([_]bpx.Kind{ l.plan.gu[li], l.plan.dn[li] }) |k| if (kindCap(k)) |c| if (!needs(m, c))
                return fail(Error.BadEntry, "'{s}': {s} not in requires", .{ e.name, c });
            if (l.fileBytes() != total) return fail(Error.BadEntry, "'{s}': {d} bytes, Q4ZB shape says {d}", .{ e.name, total, l.fileBytes() });
            if (!needs(m, "experts.q4zb1")) return fail(Error.BadEntry, "'{s}': experts.q4zb1 not in requires", .{e.name});
        },
    }
}

fn needs(m: *const Manifest, cap: []const u8) bool {
    for (m.requires) |r| if (std.mem.eql(u8, r, cap)) return true;
    return false;
}

/// The component, or null.
pub fn component(m: *const Manifest, name: []const u8) ?*const Component {
    for (m.components) |*c| if (std.mem.eql(u8, c.name, name)) return c;
    return null;
}

test "q4zb entry with layers past max_layers and no plan is refused before the plan loop" {
    const m: Manifest = .{
        .format = format,
        .schema = schema,
        .arch = "arch.qwen4_moe",
        .provenance = .{ .upstream_repo = "r", .upstream_revision = "v", .license = "l", .notice = "n", .modified = "m", .converter = "c" },
        .requires = &.{ "experts.q4zb1", "experts.plan1" },
        .shards = &.{.{ .sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", .bytes = 4096 }},
        .components = &.{},
    };
    for ([_]u32{ 100000, 257 }) |layers| {
        const e: Entry = .{
            .name = "experts",
            .kind = .q4zb,
            .q4zb = .{ .layers = layers, .experts = 1, .hidden = 128, .inter = 128, .fingerprint = "0123456789abcdef" },
            .parts = &.{.{ .shard = 0, .offset = 0, .bytes = 4096 }},
        };
        try std.testing.expectError(Error.BadEntry, checkEntry(&m, &e));
    }
}
