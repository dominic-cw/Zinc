//! Open a ZIR package and check every shard against the manifest (`zn zir verify`).
const std = @import("std");
const mf = @import("manifest.zig");
const diag = @import("../engine/diag.zig");
const bpx = @import("../engine/bpx.zig");
const stamp = @import("stamp.zig");

pub const Package = struct {
    parsed: std.json.Parsed(mf.Manifest),
    raw: []u8,
    gpa: std.mem.Allocator,

    pub fn manifest(p: *const Package) *const mf.Manifest {
        return &p.parsed.value;
    }

    pub fn deinit(p: *Package) void {
        p.parsed.deinit();
        p.gpa.free(p.raw);
    }
};

/// Read and validate `dir/manifest.json`. Shards are not touched.
pub fn open(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) !Package {
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, "{s}/manifest.json", .{dir});
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(mf.max_manifest + 1)) catch |e| {
        diag.set("cannot read '{s}' ({s})", .{ path, @errorName(e) });
        return error.NoManifest;
    };
    errdefer gpa.free(raw);
    return .{ .parsed = try mf.parse(gpa, raw), .raw = raw, .gpa = gpa };
}

pub fn shardPath(buf: []u8, dir: []const u8, s: mf.Shard) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/shards/{s}", .{ dir, s.sha256 });
}

pub const Report = struct {
    shards: usize = 0,
    /// Shards actually re-hashed from disk (the rest were already hash-checked this run).
    rehashed: usize = 0,
    bytes: u64 = 0,
    manifest_sha256: [64]u8 = undefined,
    /// Optional components of the manifest that are not installed.
    absent: [mf.components.len][]const u8 = undefined,
    n_absent: usize = 0,
};

/// `allow_missing`: an optional component (vision, mtp) may be left out whole.
/// `fresh` (by shard index) marks shards hash-checked against the manifest in this
/// run (e.g. hashed while downloading in pull): they are size-checked, not re-hashed.
/// Empty hashes everything. `on_rehash` fires per shard hashed from disk (tests count reads).
pub const Options = struct {
    allow_missing: bool = false,
    fresh: []const bool = &.{},
    on_rehash: ?*const fn (usize) void = null,
    /// Set to the shard index when `checkShard` finds a hash mismatch (pull refetches it).
    damaged: ?*?u32 = null,
};

pub fn verify(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, log: ?*std.Io.Writer) !Report {
    return verifyWith(io, gpa, dir, .{}, log);
}

/// Re-hash every installed shard, check the experts header against the manifest, then write
/// the stamp. Names in the report's `absent` live as long as the static component names.
pub fn verifyWith(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, o: Options, log: ?*std.Io.Writer) !Report {
    var pkg = try open(io, gpa, dir);
    defer pkg.deinit();
    const m = pkg.manifest();
    try stamp.remove(io, dir);
    var r: Report = .{};
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(pkg.raw, &d, .{});
    _ = std.fmt.bufPrint(&r.manifest_sha256, "{x}", .{d}) catch unreachable;
    const set = try stamp.installed(io, dir, m, o.allow_missing);
    for (m.components, 0..) |c, ci| if (!stamp.has(set, ci)) {
        for (mf.components) |k| if (std.mem.eql(u8, k[0], c.name)) {
            r.absent[r.n_absent] = k[0];
        };
        r.n_absent += 1;
    };
    const use = try stamp.used(gpa, m, set);
    defer gpa.free(use);
    var n: usize = 0;
    for (use) |u| n += @intFromBool(u);
    const buf = try gpa.alloc(u8, 4 << 20);
    defer gpa.free(buf);
    for (m.shards, use, 0..) |s, u, si| {
        if (!u) continue;
        if (o.fresh.len == m.shards.len and o.fresh[si]) {
            try checkSize(io, dir, s);
        } else {
            if (o.on_rehash) |h| h(si);
            checkShard(io, dir, s, buf) catch |e| {
                if (e == error.HashMismatch) {
                    if (o.damaged) |dp| {
                        dp.* = @intCast(si);
                    }
                }
                return e;
            };
            r.rehashed += 1;
        }
        r.shards += 1;
        r.bytes += s.bytes;
        if (log) |w| {
            try w.print("\r  {d}/{d} shards ok", .{ r.shards, n });
            try w.flush();
        }
    }
    if (log) |w| try w.writeByte('\n');
    if (mf.component(m, "experts")) |c| for (c.entries) |*e| if (e.kind == .q4zb) try checkExperts(io, dir, m, e);
    try stamp.write(io, gpa, dir, pkg.raw, m, set); // loading checks this instead of the hashes
    return r;
}

/// Existence and size only, for a shard already hash-checked this run.
fn checkSize(io: std.Io, dir: []const u8, s: mf.Shard) !void {
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = try shardPath(&pb, dir, s);
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch {
        diag.set("shard {s} is missing", .{s.sha256});
        return error.MissingShard;
    };
    defer f.close(io);
    if ((try f.stat(io)).size != s.bytes) {
        diag.set("shard {s} has the wrong size", .{s.sha256});
        return error.ShardSize;
    }
}

fn checkShard(io: std.Io, dir: []const u8, s: mf.Shard, buf: []u8) !void {
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = try shardPath(&pb, dir, s);
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch {
        diag.set("shard {s} is missing", .{s.sha256});
        return error.MissingShard;
    };
    defer f.close(io);
    if ((try f.stat(io)).size != s.bytes) {
        diag.set("shard {s} has the wrong size", .{s.sha256});
        return error.ShardSize;
    }
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var off: u64 = 0;
    while (off < s.bytes) {
        const want: usize = @intCast(@min(buf.len, s.bytes - off));
        if (try f.readPositionalAll(io, buf[0..want], off) != want) return error.ShardSize;
        h.update(buf[0..want]);
        off += want;
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    var hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&hex, "{x}", .{d}) catch unreachable;
    if (!std.mem.eql(u8, &hex, s.sha256)) {
        diag.set("shard {s} is damaged (hash {s})", .{ s.sha256, &hex });
        return error.HashMismatch;
    }
}

fn checkExperts(io: std.Io, dir: []const u8, m: *const mf.Manifest, e: *const mf.Entry) !void {
    const q = e.q4zb.?;
    const p = e.parts[0];
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const f = try std.Io.Dir.cwd().openFile(io, try shardPath(&pb, dir, m.shards[p.shard]), .{});
    defer f.close(io);
    var hb: [@sizeOf(bpx.Header)]u8 = undefined;
    if (p.bytes < hb.len or try f.readPositionalAll(io, &hb, p.offset) != hb.len) return badExperts();
    const h = std.mem.bytesToValue(bpx.Header, &hb);
    var fp: [16]u8 = undefined;
    _ = std.fmt.bufPrint(&fp, "{x:0>16}", .{h.fingerprint}) catch unreachable;
    if (!std.mem.eql(u8, &h.magic, "Q4ZB") or (h.version < 1 or h.version > 3) or (h.version == 1) != (q.plan == null) or std.mem.indexOfNone(u8, &h._pad, &.{0}) != null or h._r != 0 or
        h.layers != q.layers or h.experts != q.experts or h.hidden != q.hidden or h.inter != q.inter or
        !std.mem.eql(u8, &fp, q.fingerprint)) return badExperts();
    // rotation and formats as the manifest says (validated: the layout parses)
    if (h.rot != @intFromBool(q.rot_seed != null)) return badExperts();
    if (q.rot_seed) |s| if (std.fmt.parseInt(u64, s, 16) catch unreachable != h.rot_seed) return badExperts();
    const want = mf.q4zbLayout(q).?.plan;
    const got = h.plan() orelse return badExperts();
    for (0..q.layers) |li| if (want.gu[li] != got.gu[li] or want.dn[li] != got.dn[li]) return badExperts();
}

fn badExperts() error{BadExperts} {
    diag.set("experts header does not match the manifest", .{});
    return error.BadExperts;
}
