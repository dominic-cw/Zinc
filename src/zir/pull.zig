//! `zn pull` of a package (docs/23 stage 3): manifest and signature first, the signature
//! checked before the manifest is parsed, then the free space, then the shards of the
//! chosen components in parallel, each resumed from `shards/<sha>.part` and hashed as it
//! streams, renamed only when its hash matches. The manifest is installed last, then
//! `verify` writes the stamp, re-hashing from disk only shards that were already present
//! (the freshly downloaded ones were hash-checked while streaming). From a URL or a directory.
const std = @import("std");
const mf = @import("manifest.zig");
const sign = @import("sign.zig");
const stamp = @import("stamp.zig");
const zv = @import("verify.zig");
const fetch = @import("fetch.zig");
const diag = @import("../engine/diag.zig");
const placement = @import("../engine/placement.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Source = union(enum) {
    url: []const u8, // ends in '/'
    dir: []const u8,
};

pub const Options = struct {
    dest: []const u8,
    source: Source,
    variant: ?[]const u8 = null,
    no_vision: bool = false,
    no_mtp: bool = false,
    jobs: usize = 4,
    /// Network retries of a shard (each resumes); 0 in tests that stop mid-shard.
    retries: usize = 3,
    allow_unsigned: bool = false,
    keys: []const [32]u8 = &sign.trusted,
    ram_gib: ?f64 = null, // total RAM, for the variant
    free: ?u64 = null, // free bytes at dest; null: ask the file system
    fetch: fetch.Options = .{},
    log: ?*std.Io.Writer = null,
    /// Fires per shard the closing verify re-hashes from disk (tests count reads).
    on_verify_rehash: ?*const fn (usize) void = null,
};

/// One package of a repository with several (`variants.json` at its root): best first.
pub const Variant = struct { name: []const u8, path: []const u8, bytes: u64 = 0, min_ram_gib: f64 = 0 };
pub const Variants = struct { variants: []const Variant };

/// RAM a variant wants: its experts in RAM (placement's rule) and half its PLE table cached.
pub fn minRamGib(experts_bytes: u64, ple_bytes: u64) f64 {
    const b = experts_bytes + ple_bytes / 2 + placement.ram_margin;
    return @as(f64, @floatFromInt(b)) / (1 << 30);
}

/// The best variant this machine has the RAM and disk for, else the smallest (the last).
/// `bytes` is the variant's full package size; 0 means unknown (disk not considered).
/// `have` bytes are already at the destination (a resumed pull), so only the remaining
/// bytes must fit the free space.
///
/// The lite package (q4g32 PLE) is opt-in only (owner decision D3): it is never
/// picked automatically until a real-model KL measurement says it is fine, so
/// the automatic choice skips any variant named "lite" and takes the best
/// other one that fits (the smallest non-lite, else the first variant). An
/// explicit --variant lite still selects it (see `run`).
pub fn isLite(v: *const Variant) bool {
    return std.mem.eql(u8, v.name, "lite");
}

pub fn choose(vs: []const Variant, ram_gib: f64, free_bytes: u64, have: u64) ?*const Variant {
    for (vs) |*v| {
        if (isLite(v)) continue;
        const disk_ok = v.bytes == 0 or v.bytes -| have + (1 << 30) <= free_bytes;
        if (v.min_ram_gib <= ram_gib and disk_ok) return v;
    }
    for (vs) |*v| if (!isLite(v)) return v;
    return if (vs.len > 0) &vs[vs.len - 1] else null;
}

/// File at the destination recording the chosen variant, so a resumed pull stays on it.
pub const marker_name = "variant";

pub fn storedVariant(io: std.Io, a: std.mem.Allocator, dest: []const u8) ?[]const u8 {
    const path = std.fmt.allocPrint(a, "{s}/" ++ marker_name, .{dest}) catch return null;
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4096)) catch return null;
    const name = std.mem.trim(u8, raw, " \r\n");
    return if (name.len == 0 or name.len > 64 or !safe(name)) null else name;
}

/// Bytes already at the destination: complete shards plus their `.part` resumes.
pub fn haveBytes(io: std.Io, a: std.mem.Allocator, dest: []const u8) u64 {
    const cwd = std.Io.Dir.cwd();
    var d = cwd.openDir(io, std.fmt.allocPrint(a, "{s}/shards", .{dest}) catch return 0, .{ .iterate = true }) catch return 0;
    defer d.close(io);
    var it = d.iterate();
    var tot: u64 = 0;
    while (it.next(io) catch null) |en| tot += (d.statFile(io, en.name, .{}) catch continue).size;
    return tot;
}

/// https://huggingface.co/REPO/resolve/REV/ for an "owner/name" id; a URL as given.
pub fn baseUrl(a: std.mem.Allocator, repo_or_url: []const u8, revision: []const u8) ![]const u8 {
    if (std.mem.startsWith(u8, repo_or_url, "https://") or std.mem.startsWith(u8, repo_or_url, "http://"))
        return if (std.mem.endsWith(u8, repo_or_url, "/")) repo_or_url else std.fmt.allocPrint(a, "{s}/", .{repo_or_url});
    if (std.mem.count(u8, repo_or_url, "/") != 1 or !safe(repo_or_url) or !safe(revision)) return error.BadRepo;
    return std.fmt.allocPrint(a, "https://huggingface.co/{s}/resolve/{s}/", .{ repo_or_url, revision });
}

fn safe(s: []const u8) bool {
    if (s.len == 0 or std.mem.indexOf(u8, s, "..") != null) return false;
    for (s) |c| if (!std.ascii.isAlphanumeric(c) and std.mem.indexOfScalar(u8, "._-/", c) == null) return false;
    return true;
}

pub const Result = struct {
    shards: usize = 0,
    /// Shards the closing verify re-hashed from disk (already-present ones only).
    rehashed: usize = 0,
    fetched: u64 = 0,
    absent: usize = 0,
    name_buf: [64]u8 = undefined,
    name_len: usize = 0,

    /// The variant installed, if the source had several.
    pub fn variant(r: *const Result) ?[]const u8 {
        return if (r.name_len == 0) null else r.name_buf[0..r.name_len];
    }
};

const Job = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    o: *const Options,
    m: *const mf.Manifest,
    todo: []const u32,
    fresh: []bool, // per shard index: hash-checked against the manifest in this run
    shard_prefix: []const u8, // source path of shards, relative to the root
    next: std.atomic.Value(usize) = .init(0),
    done: std.atomic.Value(u64) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    err: anyerror = error.Unexpected,
    err_msg: [256]u8 = undefined,
    err_len: usize = 0,
    mu: std.Io.Mutex = .init,

    fn fail(j: *Job, e: anyerror) void {
        j.mu.lockUncancelable(j.io);
        defer j.mu.unlock(j.io);
        if (j.failed.load(.acquire)) return;
        j.err = e;
        const m = diag.last;
        j.err_len = @min(m.len, j.err_msg.len);
        @memcpy(j.err_msg[0..j.err_len], m[0..j.err_len]);
        j.failed.store(true, .release);
    }
};

fn worker(j: *Job) void {
    var arena = std.heap.ArenaAllocator.init(j.gpa);
    defer arena.deinit();
    var client: ?fetch.Client = if (j.o.source == .url) fetch.Client.init(j.gpa, j.io, j.o.fetch) else null;
    defer if (client) |*c| c.deinit();
    const buf = j.gpa.alloc(u8, 1 << 20) catch return j.fail(error.OutOfMemory);
    defer j.gpa.free(buf);
    while (!j.failed.load(.acquire)) {
        const i = j.next.fetchAdd(1, .monotonic);
        if (i >= j.todo.len) return;
        _ = arena.reset(.retain_capacity);
        shard(j, arena.allocator(), if (client) |*c| c else null, j.m.shards[j.todo[i]], j.todo[i], buf) catch |e| return j.fail(e);
    }
}

/// One shard into dest/shards/<sha>, resumed from <sha>.part, kept only if its hash matches.
fn shard(j: *Job, a: std.mem.Allocator, c: ?*fetch.Client, s: mf.Shard, idx: u32, buf: []u8) !void {
    const io = j.io;
    const cwd = std.Io.Dir.cwd();
    const final = try std.fmt.allocPrint(a, "{s}/shards/{s}", .{ j.o.dest, s.sha256 });
    const part = try std.fmt.allocPrint(a, "{s}.part", .{final});
    var restarted = false;
    var tries: usize = 0;
    while (true) {
        const f = try cwd.createFile(io, part, .{ .truncate = false, .read = true });
        defer f.close(io);
        var have = (try f.stat(io)).size;
        if (have > s.bytes) {
            try f.setLength(io, 0);
            have = 0;
        }
        var sha = Sha256.init(.{});
        try fetch.hashPrefix(io, f, have, &sha, buf);
        _ = j.done.fetchAdd(have, .monotonic);
        const got = switch (j.o.source) {
            .url => |base| fetch.resumeInto(c.?, a, io, try std.fmt.allocPrint(a, "{s}{s}{s}", .{ base, j.shard_prefix, s.sha256 }), f, have, s.bytes, &sha, &j.done, buf),
            .dir => |d| copyFrom(io, try std.fmt.allocPrint(a, "{s}/{s}{s}", .{ d, j.shard_prefix, s.sha256 }), f, have, s.bytes, &sha, &j.done, buf),
        };
        got catch |e| {
            if (fatal(e) or tries >= j.o.retries) {
                if (!fatal(e)) diag.set("shard {s}: {s} after {d} retries; run it again to resume", .{ s.sha256, @errorName(e), tries });
                return e;
            }
            tries += 1;
            _ = j.done.fetchSub((try f.stat(io)).size, .monotonic);
            std.Io.sleep(io, .fromMilliseconds(@as(i64, 500) << @intCast(@min(tries, 6))), .awake) catch {};
            continue;
        };
        var d: [32]u8 = undefined;
        sha.final(&d);
        var hex: [64]u8 = undefined;
        _ = std.fmt.bufPrint(&hex, "{x}", .{d}) catch unreachable;
        if (std.mem.eql(u8, &hex, s.sha256)) {
            try f.sync(io);
            try cwd.rename(part, cwd, final, io);
            j.mu.lockUncancelable(io);
            j.fresh[idx] = true;
            j.mu.unlock(io);
            return;
        }
        // damaged: in what was there before (start over once) or in what came now
        _ = j.done.fetchSub(s.bytes, .monotonic);
        try f.setLength(io, 0);
        if (have == 0 or restarted) {
            cwd.deleteFile(io, part) catch {};
            diag.set("shard {s} came with another hash ({s}): the source is damaged", .{ s.sha256, &hex });
            return error.HashMismatch;
        }
        restarted = true;
    }
}

/// Errors a retry cannot fix: the request, the data or this disk. Network trouble of any
/// kind (resets, TLS, DNS, stalls, 5xx/429) is retried, resuming.
fn fatal(e: anyerror) bool {
    return switch (e) {
        error.HttpStatus, error.BadRange, error.BadUrl, error.UnsupportedScheme, error.TooManyRedirects, error.MissingShard, error.OutOfMemory, error.NoSpaceLeft, error.DiskQuota, error.AccessDenied, error.PermissionDenied, error.ReadOnlyFileSystem, error.FileTooBig, error.InputOutput => true,
        else => false,
    };
}

fn copyFrom(io: std.Io, path: []const u8, f: std.Io.File, have: u64, total: u64, sha: *Sha256, done: *std.atomic.Value(u64), buf: []u8) !void {
    const src = std.Io.Dir.cwd().openFile(io, path, .{}) catch {
        diag.set("'{s}' is missing in the mirror", .{path});
        return error.MissingShard;
    };
    defer src.close(io);
    var off = have;
    while (off < total) {
        const want: usize = @intCast(@min(buf.len, total - off));
        const n = try src.readPositionalAll(io, buf[0..want], off);
        if (n == 0) return error.ShortBody;
        try f.writePositionalAll(io, buf[0..n], off);
        sha.update(buf[0..n]);
        off += n;
        _ = done.fetchAdd(n, .monotonic);
    }
}

/// A file of the source (relative to its root); null if it is not there.
fn get(a: std.mem.Allocator, io: std.Io, c: ?*fetch.Client, src: Source, rel: []const u8, max: usize) !?[]u8 {
    return switch (src) {
        .url => |base| fetch.small(c.?, a, try std.fmt.allocPrint(a, "{s}{s}", .{ base, rel }), max),
        .dir => |d| std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/{s}", .{ d, rel }), a, .limited(max)) catch |e| switch (e) {
            error.FileNotFound => null,
            else => e,
        },
    };
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, o: *const Options) !Result {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var client: ?fetch.Client = if (o.source == .url) fetch.Client.init(gpa, io, o.fetch) else null;
    defer if (client) |*c| c.deinit();
    const cp: ?*fetch.Client = if (client) |*c| c else null;
    var r: Result = .{};

    // the destination exists before the variant is picked: its free space counts
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, try std.fmt.allocPrint(a, "{s}/shards", .{o.dest}));
    const free_at_dest = o.free orelse freeAt(a, o.dest);

    // the variant, if the source has several (they share root shards/)
    var prefix: []const u8 = "";
    if (try get(a, io, cp, o.source, "variants.json", 1 << 20)) |vj| {
        const vs = std.json.parseFromSliceLeaky(Variants, a, vj, .{ .ignore_unknown_fields = true }) catch return bad("variants.json is malformed");
        for (vs.variants) |v| if (!safe(v.path) or std.mem.startsWith(u8, v.path, "/")) return bad("variants.json names an unsafe path");
        // an explicit --variant wins, else the stored choice of an earlier pull, else choose()
        const wanted = o.variant orelse storedVariant(io, a, o.dest);
        const v = if (wanted) |name| for (vs.variants) |*v| {
            if (std.mem.eql(u8, v.name, name)) break v;
        } else {
            diag.set("no variant '{s}' in this repository", .{name});
            return error.NoVariant;
        } else choose(vs.variants, o.ram_gib orelse 64, free_at_dest, haveBytes(io, a, o.dest)) orelse return bad("variants.json lists none");
        if (v.name.len == 0 or v.name.len > r.name_buf.len) return bad("variants.json: bad variant name");
        @memcpy(r.name_buf[0..v.name.len], v.name);
        r.name_len = v.name.len;
        // record it at the destination before any shard moves, so an interrupted
        // pull resumes on this variant instead of silently switching
        try atomicWrite(io, a, o.dest, marker_name, v.name);
        prefix = try std.fmt.allocPrint(a, "{s}/", .{v.path});
    } else if (o.variant != null) return bad("this repository has one package, no variants");

    // signature over the raw bytes, before the manifest is parsed
    const raw = try get(a, io, cp, o.source, try std.fmt.allocPrint(a, "{s}manifest.json", .{prefix}), mf.max_manifest) orelse return bad("no manifest.json in the source");
    const sig = try get(a, io, cp, o.source, try std.fmt.allocPrint(a, "{s}" ++ sign.sig_name, .{prefix}), 4096);
    _ = try sign.require(raw, sig, o.keys, o.allow_unsigned);
    const parsed = try mf.parse(gpa, raw);
    defer parsed.deinit();
    const m = &parsed.value;

    var set: stamp.Set = 0;
    for (m.components, 0..) |c, ci| {
        const off = c.optional and ((o.no_vision and std.mem.eql(u8, c.name, "vision")) or (o.no_mtp and std.mem.eql(u8, c.name, "mtp")));
        if (off) r.absent += 1 else set |= @as(stamp.Set, 1) << @intCast(ci);
    }
    const use = try stamp.used(a, m, set);

    // what is left to fetch, and room for it
    var todo: std.ArrayList(u32) = .empty;
    var need: u64 = 0;
    var total: u64 = 0;
    for (m.shards, use, 0..) |s, u, i| {
        if (!u) continue;
        total += s.bytes;
        r.shards += 1;
        const fin = try std.fmt.allocPrint(a, "{s}/shards/{s}", .{ o.dest, s.sha256 });
        const st = cwd.statFile(io, fin, .{}) catch null;
        if (st != null and st.?.size == s.bytes) continue; // complete (verify hashes it)
        const part = cwd.statFile(io, try std.fmt.allocPrint(a, "{s}.part", .{fin}), .{}) catch null;
        need += s.bytes -| (if (part) |p| p.size else 0);
        try todo.append(a, @intCast(i));
    }
    const free = free_at_dest;
    if (o.log) |w| try w.print("zn pull: {d} shards, {d:.2} GiB ({d:.2} GiB to fetch), {d:.1} GiB free{s}{s}\n", .{ r.shards, gib(total), gib(need), gib(free), if (r.name_len > 0) ", variant " else "", r.name_buf[0..r.name_len] });
    if (need + (1 << 30) > free) {
        diag.set("needs {d:.2} GiB + 1 GiB spare in '{s}', {d:.2} GiB free", .{ gib(need), o.dest, gib(free) });
        return error.NoSpace;
    }

    const fresh = try a.alloc(bool, m.shards.len);
    @memset(fresh, false);
    var job: Job = .{ .io = io, .gpa = gpa, .o = o, .m = m, .todo = todo.items, .fresh = fresh, .shard_prefix = "shards/" };
    const n_threads = @max(1, @min(o.jobs, todo.items.len));
    const threads = try a.alloc(std.Thread, n_threads);
    var started: usize = 0;
    defer for (threads[0..started]) |t| t.join();
    for (threads) |*t| {
        t.* = try std.Thread.spawn(.{}, worker, .{&job});
        started += 1;
    }
    // done counts each shard's bytes as they are hashed, the old part's included
    var todo_bytes: u64 = 0;
    for (todo.items) |i| todo_bytes += m.shards[i].bytes;
    const had = todo_bytes - need;
    const t0 = std.Io.Clock.awake.now(io);
    while (true) {
        const finished = job.next.load(.acquire) >= todo.items.len + n_threads or job.failed.load(.acquire);
        if (o.log) |w| progress(w, job.done.load(.monotonic) -| had, need, t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds) catch {};
        if (finished) break;
        std.Io.sleep(io, .fromMilliseconds(250), .awake) catch {};
    }
    for (threads[0..started]) |t| t.join();
    started = 0;
    if (o.log) |w| try w.writeByte('\n');
    if (job.failed.load(.acquire)) {
        diag.set("{s}", .{job.err_msg[0..job.err_len]});
        return job.err;
    }
    r.fetched = need;

    // manifest last (its signature first), then verify writes the stamp; shards hashed
    // while streaming above are size-checked only, already-present ones re-hashed
    if (sig) |s| try atomicWrite(io, a, o.dest, sign.sig_name, s) else cwd.deleteFile(io, try std.fmt.allocPrint(a, "{s}/" ++ sign.sig_name, .{o.dest})) catch {};
    try atomicWrite(io, a, o.dest, "manifest.json", raw);
    var damaged: ?u32 = null;
    const rep = zv.verifyWith(io, gpa, o.dest, .{ .allow_missing = r.absent > 0, .fresh = fresh, .on_rehash = o.on_verify_rehash, .damaged = &damaged }, o.log) catch |e| {
        // a final shard kept from an earlier run is damaged (bit-rot/edit): refetch that one shard and re-verify once
        if (e != error.HashMismatch or damaged == null) return e;
        const di = damaged.?;
        const s = m.shards[di];
        const fin = try std.fmt.allocPrint(a, "{s}/shards/{s}", .{ o.dest, s.sha256 });
        cwd.deleteFile(io, fin) catch {};
        fresh[di] = false;
        const buf = try a.alloc(u8, 1 << 20);
        // variants share the root shards/ (docs/23), as the job above fetched them
        var j2: Job = .{ .io = io, .gpa = gpa, .o = o, .m = m, .todo = &.{}, .fresh = fresh, .shard_prefix = job.shard_prefix };
        shard(&j2, a, cp, s, di, buf) catch |e2| {
            // the damaged copy is gone, so a rerun fetches it like any missing shard
            diag.set("shard {s} was damaged and could not be refetched ({s}); run it again to resume", .{ s.sha256, @errorName(e2) });
            return e2;
        };
        r.fetched += s.bytes;
        var damaged2: ?u32 = null;
        const rep2 = zv.verifyWith(io, gpa, o.dest, .{ .allow_missing = r.absent > 0, .fresh = fresh, .on_rehash = o.on_verify_rehash, .damaged = &damaged2 }, o.log) catch |e2| {
            // name the shard that failed this time (another may be damaged too)
            const which = if (damaged2) |d2| m.shards[d2].sha256 else s.sha256;
            diag.set("shard {s} is damaged; delete {s}/shards/{s} and pull again", .{ which, o.dest, which });
            return e2;
        };
        r.rehashed = rep2.rehashed;
        return r;
    };
    r.rehashed = rep.rehashed;
    return r;
}

fn atomicWrite(io: std.Io, a: std.mem.Allocator, dir: []const u8, name: []const u8, data: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    const tmp = try std.fmt.allocPrint(a, "{s}/{s}.tmp", .{ dir, name });
    {
        const f = try cwd.createFile(io, tmp, .{ .truncate = true });
        defer f.close(io);
        try f.writeStreamingAll(io, data);
        try f.sync(io);
    }
    try cwd.rename(tmp, cwd, try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, name }), io);
}

fn freeAt(a: std.mem.Allocator, dir: []const u8) u64 {
    const z = a.dupeSentinel(u8, dir, 0) catch return 0;
    return @import("../engine/ple_extract.zig").freeBytes(z) orelse 0;
}

/// "  1.2/38.0 GiB  85.2 MiB/s  ETA 7m30s" on one line.
fn progress(w: *std.Io.Writer, done: u64, need: u64, ns: i96) !void {
    const s = @as(f64, @floatFromInt(@max(ns, 1))) / 1e9;
    const rate = @as(f64, @floatFromInt(done)) / s;
    try w.print("\r  {d:.2}/{d:.2} GiB  {d:.1} MiB/s", .{ gib(done), gib(need), rate / (1 << 20) });
    if (rate > 0 and done < need) {
        const eta: u64 = @intFromFloat(@as(f64, @floatFromInt(need - done)) / rate);
        try w.print("  ETA {d}m{d:0>2}s   ", .{ eta / 60, eta % 60 });
    } else try w.writeAll("               ");
    try w.flush();
}

fn bad(msg: []const u8) error{BadSource} {
    diag.set("{s}", .{msg});
    return error.BadSource;
}

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1 << 30);
}

test "variants: lite is never picked automatically; URLs" {
    const vs = [_]Variant{
        .{ .name = "default", .path = "default", .bytes = 42 << 30, .min_ram_gib = minRamGib(13 << 30, 22 << 30) },
        .{ .name = "lite", .path = "lite", .bytes = 31 << 30, .min_ram_gib = minRamGib(13 << 30, 11 << 30) },
    };
    const plenty: u64 = 1 << 40;
    try std.testing.expectEqualStrings("default", choose(&vs, 30, plenty, 0).?.name);
    // owner D3: lite (q4g32 PLE) is opt-in only until a real-model KL measurement
    // clears it: small RAM, small disk and "neither fits" all keep default here
    // (the exact need check in run() then refuses a too-small disk) and lite is
    // reachable only by an explicit --variant lite.
    try std.testing.expectEqualStrings("default", choose(&vs, 24, plenty, 0).?.name);
    try std.testing.expectEqualStrings("default", choose(&vs, 16, plenty, 0).?.name);
    try std.testing.expectEqualStrings("default", choose(&vs, 30, 35 << 30, 0).?.name);
    // half of default (21 GiB) already there: the remaining 21+1 GiB fit in 35
    try std.testing.expectEqualStrings("default", choose(&vs, 30, 35 << 30, 21 << 30).?.name);
    // neither fits: default (not lite), and the need check below refuses it
    try std.testing.expectEqualStrings("default", choose(&vs, 30, 1 << 30, 0).?.name);
    try std.testing.expectEqual(null, choose(&.{}, 30, plenty, 0));
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("https://huggingface.co/o/n/resolve/main/", try baseUrl(a, "o/n", "main"));
    try std.testing.expectEqualStrings("http://h:1/x/", try baseUrl(a, "http://h:1/x", "main"));
    try std.testing.expectError(error.BadRepo, baseUrl(a, "o/../n", "main"));
    try std.testing.expectError(error.BadRepo, baseUrl(a, "o/n", "a b"));
}
