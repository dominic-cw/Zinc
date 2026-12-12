//! The trunk as uploaded (int8 rows and scales, or the stored bytes), written once to
//! ~/.zinc/cache/gpu/<model>.bin, so later starts read it instead of converting the
//! checkpoint (often btrfs-compressed) again. One entry per matrix, layout and scale group,
//! keyed by where the matrix sits in the checkpoint's files; the file is keyed by the
//! model (file sizes and times, experts fingerprint) and this converter's version. Any
//! mismatch and it is rewritten; a run that misses entries writes a new file with what it used.
const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const libc = @import("../sys/pc.zig").c;
const Mat = @import("mat.zig").Mat;
const quantRowQ8G = @import("gpu.zig").quantRowQ8G;
const quantRowQ6G = @import("gpu.zig").quantRowQ6G;

pub const version: u32 = 1;

const Header = extern struct { magic: [4]u8 = "ZNTC".*, version: u32 = version, id: u64, n: u64, index_off: u64 };
const Entry = extern struct { key: u64, off: u64, len: u64 };

/// What upload stores for a matrix.
pub const Kind = enum(u8) { raw = 'r', q8 = 'q', q4 = '4', bp4 = 'b', q6 = '6', q4g = 'g' }; // bp4: mtp_x.zig; q6: gpu.quantRowQ6G rows

/// The checkpoint the next gpu_opt.setup uploads from (load.model and serve set it).
pub var source: ?*const @import("checkpoint.zig").Checkpoint = null;
/// The source is a ZIR package: its q8r64 entries are already the uploaded int8 bytes
/// and its raw entries the stored bytes, so neither is rewritten to the disk cache.
pub var source_is_package: bool = false;

/// The cache in ~/.zinc/cache/gpu (ZINC_GPU_CACHE=DIR; =0: none) for `ck`'s files, as `id`.
pub fn openDefault(gpa: std.mem.Allocator, ck: *const @import("checkpoint.zig").Checkpoint, id: u64) ?*Cache {
    source_is_package = ck.package;
    if (ck.mappings.items.len == 0 or @import("builtin").is_test) return null;
    const io = std.Io.Threaded.global_single_threaded.io();
    const env = if (libc.getenv("ZINC_GPU_CACHE")) |v| std.mem.span(v) else "";
    if (std.mem.eql(u8, env, "0")) return null;
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir = if (env.len > 0) env else blk: {
        const home = std.mem.span(libc.getenv("HOME") orelse return null);
        break :blk std.fmt.bufPrint(&buf, "{s}/{s}/cache/gpu", .{ home, @import("../config.zig").dataDirName(io, home) }) catch return null;
    };
    const bases: []const []const u8 = @ptrCast(ck.mappings.items);
    return Cache.open(gpa, io, dir, id, bases) catch null;
}

pub const Stats = struct { hits: u64 = 0, misses: u64 = 0, read: u64 = 0, written: u64 = 0 };

pub const Cache = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []u8,
    id: u64,
    bases: []const []const u8,
    old: []align(std.heap.page_size_min) const u8 = &.{},
    index: std.AutoHashMapUnmanaged(u64, Entry) = .empty,
    used: std.ArrayList(u64) = .empty, // hits in order: copied into a new file if one starts
    new: ?std.Io.File = null,
    new_path: []u8 = &.{},
    new_at: u64 = @sizeOf(Header),
    new_index: std.ArrayList(Entry) = .empty,
    broken: bool = false, // a write failed: stop writing
    stats: Stats = .{},

    /// The cache in `dir` for model `id`; `bases` are the checkpoint's mapped files.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, id: u64, bases: []const []const u8) !*Cache {
        std.Io.Dir.cwd().createDirPath(io, dir) catch {};
        noCompress(io, dir);
        const c = try gpa.create(Cache);
        errdefer gpa.destroy(c);
        c.* = .{ .gpa = gpa, .io = io, .id = id, .bases = bases, .path = try std.fmt.allocPrint(gpa, "{s}/{x:0>16}.bin", .{ dir, id }) };
        c.load() catch c.drop();
        prune(io, gpa, dir, c.path);
        return c;
    }

    fn load(c: *Cache) !void {
        const f = std.Io.Dir.cwd().openFile(c.io, c.path, .{}) catch return;
        defer f.close(c.io);
        const size: usize = @intCast((try f.stat(c.io)).size);
        if (size < @sizeOf(Header)) return error.Bad;
        c.old = try vmem.mmap(null, size, .{ .READ = true }, .{ .TYPE = .SHARED }, f.handle, 0);
        const h = std.mem.bytesToValue(Header, c.old[0..@sizeOf(Header)]);
        if (!std.mem.eql(u8, &h.magic, "ZNTC") or h.version != version or h.id != c.id) return error.Bad;
        const ilen = std.math.mul(u64, h.n, @sizeOf(Entry)) catch return error.Bad;
        if (h.index_off > size or (size - h.index_off) != ilen) return error.Bad;
        const es = std.mem.bytesAsSlice(Entry, c.old[@intCast(h.index_off)..]);
        try c.index.ensureTotalCapacity(c.gpa, @intCast(h.n));
        for (es) |e| {
            const end = std.math.add(u64, e.off, e.len) catch return error.Bad;
            if (e.off < @sizeOf(Header) or end > h.index_off) return error.Bad;
            c.index.putAssumeCapacity(e.key, e);
        }
        // read ahead in big requests: the upload walks the file in order
        vmem.madvise(@constCast(c.old.ptr), c.old.len, vmem.MADV.SEQUENTIAL) catch {};
    }

    fn drop(c: *Cache) void {
        if (c.old.len > 0) vmem.munmap(c.old);
        c.old = &.{};
        c.index.clearRetainingCapacity();
    }

    pub fn deinit(c: *Cache) void {
        if (c.new) |f| {
            f.close(c.io);
            std.Io.Dir.cwd().deleteFile(c.io, c.new_path) catch {};
        }
        c.drop();
        c.index.deinit(c.gpa);
        c.used.deinit(c.gpa);
        c.new_index.deinit(c.gpa);
        c.gpa.free(c.new_path);
        c.gpa.free(c.path);
        c.gpa.destroy(c);
    }

    /// The key of `m` stored as `kind` with a scale per 2^gl; null if it is not in a base.
    pub fn key(c: *const Cache, m: Mat, kind: Kind, gl: u8) ?u64 {
        const p = @intFromPtr(m.data.ptr);
        for (c.bases, 0..) |b, i| {
            const lo = @intFromPtr(b.ptr);
            if (p < lo or p + m.data.len > lo + b.len) continue;
            var h = std.hash.Wyhash.init(version);
            for ([_]u64{ i, p - lo, m.data.len, m.rows, m.cols, @backingInt(m.enc), @backingInt(kind), gl }) |v| h.update(std.mem.asBytes(&v));
            return h.final();
        }
        return null;
    }

    fn peek(c: *const Cache, k: u64, len: usize) ?Entry {
        const e = c.index.get(k) orelse return null;
        return if (e.len == len) e else null;
    }

    /// The bytes stored under `k` (`len` long), or null.
    pub fn get(c: *Cache, k: u64, len: usize) ?[]const u8 {
        const e = c.peek(k, len) orelse return null;
        const b = c.old[@intCast(e.off)..][0..len];
        c.stats.hits += 1;
        c.stats.read += len;
        if (c.new != null) c.append(k, b) else c.used.append(c.gpa, k) catch {
            c.broken = true;
        };
        return b;
    }

    /// Whether every key is stored (each len long), back to back: one read for a group.
    pub fn span(c: *Cache, keys: []const u64, lens: []const usize) ?[]const u8 {
        var end: ?u64 = null;
        var start: u64 = 0;
        for (keys, lens) |k, n| {
            const e = c.peek(k, n) orelse return null;
            if (end) |x| {
                if (e.off != x) return null;
            } else start = e.off;
            end = e.off + e.len;
        }
        for (keys, lens) |k, n| _ = c.get(k, n);
        return c.old[@intCast(start)..@intCast(end orelse start)];
    }

    /// Store `bytes` under `k` (a miss).
    pub fn put(c: *Cache, k: u64, bytes: []const u8) void {
        c.stats.misses += 1;
        if (c.broken) return;
        if (c.new == null) c.begin() catch {
            c.broken = true;
            return;
        };
        c.append(k, bytes);
    }

    fn begin(c: *Cache) !void {
        const pid = libc.getpid();
        c.new_path = try std.fmt.allocPrint(c.gpa, "{s}.{d}.tmp", .{ c.path, pid });
        c.new = try std.Io.Dir.cwd().createFile(c.io, c.new_path, .{ .truncate = true });
        noCompressFd(c.new.?.handle);
        for (c.used.items) |k| {
            const e = c.index.get(k).?;
            c.append(k, c.old[@intCast(e.off)..][0..@intCast(e.len)]);
        }
    }

    fn append(c: *Cache, k: u64, bytes: []const u8) void {
        if (c.broken) return;
        const f = c.new orelse return;
        f.writePositionalAll(c.io, bytes, c.new_at) catch {
            c.broken = true;
            return;
        };
        c.new_index.append(c.gpa, .{ .key = k, .off = c.new_at, .len = bytes.len }) catch {
            c.broken = true;
            return;
        };
        c.new_at += bytes.len;
        c.stats.written += bytes.len;
    }

    /// Finish a new file, if this run started one: index, header, then the final name.
    pub fn finish(c: *Cache) void {
        const f = c.new orelse return;
        c.new = null;
        defer f.close(c.io);
        const ok = !c.broken and blk: {
            f.writePositionalAll(c.io, std.mem.sliceAsBytes(c.new_index.items), c.new_at) catch break :blk false;
            const h: Header = .{ .id = c.id, .n = c.new_index.items.len, .index_off = c.new_at };
            f.writePositionalAll(c.io, std.mem.asBytes(&h), 0) catch break :blk false;
            break :blk true;
        };
        const cwd = std.Io.Dir.cwd();
        if (ok) cwd.rename(c.new_path, cwd, c.path, c.io) catch cwd.deleteFile(c.io, c.new_path) catch {} else cwd.deleteFile(c.io, c.new_path) catch {};
        if (ok) prune(c.io, c.gpa, std.fs.path.dirname(c.path) orelse ".", c.path);
    }
};

/// Keep the newest `keep` cache files in `dir` (each is the size of the trunk).
const keep = 3; // a trunk, an MTP head's experts, one more

fn prune(io: std.Io, a: std.mem.Allocator, dir: []const u8, current: []const u8) void {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return;
    defer d.close(io);
    const F = struct { name: []u8, t: i96 };
    var files: std.ArrayList(F) = .empty;
    defer {
        for (files.items) |f| a.free(f.name);
        files.deinit(a);
    }
    var it = d.iterate();
    while (it.next(io) catch null) |e| {
        if (e.kind != .file) continue;
        if (std.mem.endsWith(u8, e.name, ".tmp")) { // a start that died while writing
            if (!pidAlive(e.name)) d.deleteFile(io, e.name) catch {};
            continue;
        }
        if (!std.mem.endsWith(u8, e.name, ".bin")) continue;
        if (std.mem.eql(u8, e.name, std.fs.path.basename(current))) continue;
        const st = d.statFile(io, e.name, .{}) catch continue;
        const name = a.dupe(u8, e.name) catch return;
        files.append(a, .{ .name = name, .t = st.mtime.nanoseconds }) catch return a.free(name);
    }
    if (files.items.len < keep) return;
    std.mem.sort(F, files.items, {}, struct {
        fn newer(_: void, x: F, y: F) bool {
            return x.t > y.t;
        }
    }.newer);
    for (files.items[keep - 1 ..]) |f| d.deleteFile(io, f.name) catch {};
}

/// Whether the writer of "<id>.bin.<pid>.tmp" still runs.
fn pidAlive(name: []const u8) bool {
    const stem = name[0 .. name.len - ".tmp".len];
    const dot = std.mem.lastIndexOfScalar(u8, stem, '.') orelse return false;
    const pid = std.fmt.parseInt(i32, stem[dot + 1 ..], 10) catch return false;
    if (pid == libc.getpid()) return true;
    if (!@import("../sys/os.zig").linux) { // EPERM: it runs, as another user
        const rc = libc.kill(pid, @fromBackingInt(@intCast(0)));
        if (@import("builtin").os.tag == .windows) return rc == 0; // OpenProcess on a live pid
        return rc == 0 or libc.errno(rc) == .PERM;
    }
    var buf: [32]u8 = @splat(0);
    _ = std.fmt.bufPrint(buf[0 .. buf.len - 1], "/proc/{d}", .{pid}) catch return false;
    return libc.access(@ptrCast(&buf), 0) == 0;
}

/// chattr +m (btrfs: no compression) on a directory, so new files in it inherit it.
fn noCompress(io: std.Io, dir: []const u8) void {
    const d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return; // (not O_PATH: ioctl needs it)
    defer d.close(io);
    noCompressFd(d.handle);
}

fn noCompressFd(fd: std.posix.fd_t) void {
    if (@import("builtin").os.tag != .linux) return;
    const linux = std.os.linux;
    const GETFLAGS = 0x80086601;
    const SETFLAGS = 0x40086602;
    const NOCOMP = 0x400;
    var flags: c_long = 0;
    if (linux.errno(linux.ioctl(fd, GETFLAGS, @intFromPtr(&flags))) != .SUCCESS) return;
    if (flags & NOCOMP != 0) return;
    flags |= NOCOMP;
    _ = linux.ioctl(fd, SETFLAGS, @intFromPtr(&flags));
}

/// The int8 rows (a scale per 2^gl) of `ms` back to back, as the GPU stores them: from the
/// cache where it has them, else converted (and stored). q8r64 input is copied as is.
/// The result is `hold.*` or cache/checkpoint bytes.
pub fn q8Rows(gpa: std.mem.Allocator, cache: ?*Cache, ms: []const Mat, gl: u8, rb: usize, hold: *?[]u8) ![]const u8 {
    var keys: [8]u64 = undefined;
    var lens: [8]usize = undefined;
    var rows: usize = 0;
    for (ms) |m| rows += m.rows;
    const keyed = if (cache) |c| keysOf(c, ms, .q8, gl, rb, &keys, &lens) else false;
    if (keyed) if (cache.?.span(keys[0..ms.len], lens[0..ms.len])) |b| return b;
    if (ms.len == 1 and ms[0].enc == .q8r64) {
        // already the uploaded int8 bytes: from a package, use them directly, write nothing
        if (keyed and !source_is_package) cache.?.put(keys[0], ms[0].data);
        return ms[0].data;
    }
    const buf = try gpa.alloc(u8, rows * rb);
    hold.* = buf;
    @memset(buf, 0);
    var at: usize = 0;
    for (ms, 0..) |m, i| {
        const dst = buf[at * rb ..][0 .. m.rows * rb];
        at += m.rows;
        if (keyed) if (cache.?.get(keys[i], dst.len)) |b| {
            @memcpy(dst, b);
            continue;
        };
        try convert(gpa, m, gl, dst, rb, false);
        if (keyed) cache.?.put(keys[i], dst);
    }
    return buf;
}

/// q8Rows for the q6g layout (Gpu.q6gRowBytes): always converted from the matrix's floats, q8r64
/// input included. Cached under Kind.q6, so int8 entries are never read as q6 or the reverse.
pub fn q6Rows(gpa: std.mem.Allocator, cache: ?*Cache, ms: []const Mat, rb: usize, hold: *?[]u8) ![]const u8 {
    var keys: [8]u64 = undefined;
    var lens: [8]usize = undefined;
    var rows: usize = 0;
    for (ms) |m| rows += m.rows;
    const keyed = if (cache) |c| keysOf(c, ms, .q6, 6, rb, &keys, &lens) else false;
    if (keyed) if (cache.?.span(keys[0..ms.len], lens[0..ms.len])) |b| return b;
    const buf = try gpa.alloc(u8, rows * rb);
    hold.* = buf;
    @memset(buf, 0);
    var at: usize = 0;
    for (ms, 0..) |m, i| {
        const dst = buf[at * rb ..][0 .. m.rows * rb];
        at += m.rows;
        if (keyed) if (cache.?.get(keys[i], dst.len)) |b| {
            @memcpy(dst, b);
            continue;
        };
        try convert(gpa, m, 6, dst, rb, true);
        if (keyed) cache.?.put(keys[i], dst);
    }
    return buf;
}

/// q6Rows for the q4g layout (Gpu.q4gRowBytes, quantRowQ4G), cached under Kind.q4g.
pub fn q4gRows(gpa: std.mem.Allocator, cache: ?*Cache, ms: []const Mat, rb: usize, hold: *?[]u8) ![]const u8 {
    var keys: [8]u64 = undefined;
    var lens: [8]usize = undefined;
    var rows: usize = 0;
    for (ms) |m| rows += m.rows;
    const keyed = if (cache) |c| keysOf(c, ms, .q4g, 5, rb, &keys, &lens) else false;
    if (keyed) if (cache.?.span(keys[0..ms.len], lens[0..ms.len])) |b| return b;
    const buf = try gpa.alloc(u8, rows * rb);
    hold.* = buf;
    @memset(buf, 0);
    var at: usize = 0;
    for (ms, 0..) |m, i| {
        const dst = buf[at * rb ..][0 .. m.rows * rb];
        at += m.rows;
        if (keyed) if (cache.?.get(keys[i], dst.len)) |b| {
            @memcpy(dst, b);
            continue;
        };
        try convertQ4(gpa, m, dst, rb);
        if (keyed) cache.?.put(keys[i], dst);
    }
    return buf;
}

/// m's rows as q4g into dst (rows of rb bytes), on up to 16 threads.
fn convertQ4(gpa: std.mem.Allocator, m: Mat, dst: []u8, rb: usize) !void {
    const Job = struct {
        fn run(mm: Mat, d: []u8, r: usize, lo: usize, hi: usize, tmp: []f32) void {
            for (lo..hi) |i| {
                mm.row(i, tmp);
                @import("gpu.zig").quantRowQ4G(tmp, d[i * r ..][0..r]);
            }
        }
    };
    const nt: usize = if (m.rows * m.cols >= 1 << 20) @min(16, std.Thread.getCpuCount() catch 1) else 1;
    const tmp = try gpa.alloc(f32, m.cols * nt);
    defer gpa.free(tmp);
    var ts: [16]?std.Thread = @splat(null);
    const per = (m.rows + nt - 1) / nt;
    for (0..nt) |t| {
        const lo = @min(m.rows, t * per);
        const hi = @min(m.rows, lo + per);
        if (lo == hi) continue;
        const tb = tmp[t * m.cols ..][0..m.cols];
        if (t + 1 < nt) {
            ts[t] = std.Thread.spawn(.{}, Job.run, .{ m, dst, rb, lo, hi, tb }) catch null;
            if (ts[t] != null) continue;
        }
        Job.run(m, dst, rb, lo, hi, tb);
    }
    for (ts) |th| if (th) |x| x.join();
}

/// The stored bytes of `ms` back to back (float uploads), from the cache where it has them.
pub fn rawBytes(gpa: std.mem.Allocator, cache: ?*Cache, ms: []const Mat, hold: *?[]u8) ![]const u8 {
    var keys: [8]u64 = undefined;
    var lens: [8]usize = undefined;
    const keyed = if (cache) |c| keysOf(c, ms, .raw, 0, 0, &keys, &lens) else false;
    if (keyed) if (cache.?.span(keys[0..ms.len], lens[0..ms.len])) |b| return b;
    if (ms.len == 1) {
        if (keyed and !source_is_package) cache.?.put(keys[0], ms[0].data);
        return ms[0].data;
    }
    var len: usize = 0;
    for (ms) |m| len += m.data.len;
    const buf = try gpa.alloc(u8, len);
    hold.* = buf;
    var at: usize = 0;
    for (ms, 0..) |m, i| {
        const dst = buf[at..][0..m.data.len];
        at += m.data.len;
        if (keyed) if (cache.?.get(keys[i], dst.len)) |b| {
            @memcpy(dst, b);
            continue;
        };
        @memcpy(dst, m.data);
        if (keyed) cache.?.put(keys[i], dst);
    }
    return buf;
}

/// rb 0: the stored length.
fn keysOf(c: *const Cache, ms: []const Mat, kind: Kind, gl: u8, rb: usize, keys: *[8]u64, lens: *[8]usize) bool {
    if (ms.len > keys.len) return false;
    for (ms, 0..) |m, i| {
        keys[i] = c.key(m, kind, gl) orelse return false;
        lens[i] = if (rb == 0) m.data.len else m.rows * rb;
    }
    return true;
}

/// Whether every matrix of `ms` is stored as `kind` (then upload need not read ahead).
pub fn has(cache: ?*const Cache, ms: []const Mat, kind: Kind, gl: u8, rb: usize) bool {
    const c = cache orelse return false;
    for (ms) |m| {
        const k = c.key(m, kind, gl) orelse return false;
        _ = c.peek(k, if (rb == 0) m.data.len else m.rows * rb) orelse return false;
    }
    return true;
}

/// m's rows as int8 (q6: as q6g) into `dst` (rows of rb bytes, zeroed), on up to 8 threads when large.
fn convert(gpa: std.mem.Allocator, m: Mat, gl: u8, dst: []u8, rb: usize, q6: bool) !void {
    if (m.enc == .q8r64 and !q6) return @memcpy(dst, m.data); // the GPU's layout already (gl 6)
    const Job = struct {
        fn run(mm: Mat, g: u8, d: []u8, r: usize, lo: usize, hi: usize, tmp: []f32, six: bool) void {
            for (lo..hi) |i| {
                mm.row(i, tmp);
                if (six) quantRowQ6G(tmp, d[i * r ..][0..r], @as(usize, 1) << @intCast(g)) else quantRowQ8G(tmp, d[i * r ..][0..r], @as(usize, 1) << @intCast(g));
            }
        }
    };
    const nt: usize = if (m.rows * m.cols >= 1 << 22) @min(8, std.Thread.getCpuCount() catch 1) else 1;
    const tmp = try gpa.alloc(f32, m.cols * nt);
    defer gpa.free(tmp);
    var ts: [8]?std.Thread = @splat(null);
    const per = (m.rows + nt - 1) / nt;
    for (0..nt) |t| {
        const lo = @min(m.rows, t * per);
        const hi = @min(m.rows, lo + per);
        const tt = tmp[t * m.cols ..][0..m.cols];
        if (t + 1 < nt) ts[t] = std.Thread.spawn(.{}, Job.run, .{ m, gl, dst, rb, lo, hi, tt, q6 }) catch null;
        if (ts[t] == null) Job.run(m, gl, dst, rb, lo, hi, tt, q6);
    }
    for (ts) |t| if (t) |th| th.join();
}

test {
    _ = @import("trunk_cache_test.zig");
}
