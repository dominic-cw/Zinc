//! A verified ZIR package as a `Checkpoint` (docs/23 stage 2): tensors by name over mapped
//! shards, file entries by name, and the Q4ZB experts mapped back to back.
const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const mf = @import("manifest.zig");
const zv = @import("verify.zig");
const stamp = @import("stamp.zig");
const diag = @import("../engine/diag.zig");
const ple = @import("../engine/ple.zig");
const ckpt_zig = @import("../engine/checkpoint.zig");
const Checkpoint = ckpt_zig.Checkpoint;

/// Whether `dir` holds a package (a manifest.json).
pub fn isPackage(io: std.Io, dir: []const u8) bool {
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&pb, "{s}/manifest.json", .{dir}) catch return false;
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// Whether a package's checkpoint has optional component `comp` ("vision" or "mtp"): it may
/// be left out at build (`--no-vision`, no `--mtp`) or at install.
pub fn present(ck: *const Checkpoint, comp: []const u8) bool {
    const prefix = if (std.mem.eql(u8, comp, "vision")) "model.visual." else if (std.mem.eql(u8, comp, "mtp")) "mtp." else unreachable;
    var it = ck.map.keyIterator();
    while (it.next()) |k| if (std.mem.startsWith(u8, k.*, prefix)) return true;
    return false;
}

/// Name of the MTP head's draft vocabulary in a package: i32 [n] ids, ascending (the
/// `<head>.vocab` side file's ids, draft_vocab.zig).
pub const draft_vocab_name = "mtp.draft_vocab";

/// The package's draft vocabulary (allocated), or null if it has none.
pub fn draftVocab(gpa: std.mem.Allocator, ck: *const Checkpoint, vocab: usize) !?[]u32 {
    const t = ck.get(draft_vocab_name) orelse return null;
    if (t.dtype != .i32 or t.shape.len != 1 or t.shape[0] == 0) return error.BadDraftVocab;
    const ids = try gpa.alloc(u32, t.shape[0]);
    errdefer gpa.free(ids);
    for (ids, 0..) |*id, i| {
        id.* = std.mem.readInt(u32, t.data[4 * i ..][0..4], .little);
        if (id.* >= vocab or (i > 0 and id.* <= ids[i - 1])) return error.BadDraftVocab;
    }
    return ids;
}

/// Open the package in `dir`. Its stamp must match (`zn zir verify` writes it).
pub fn open(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) !Checkpoint {
    return openOnly(io, gpa, dir, null);
}

pub const ExpertsWindow = Checkpoint.ExpertsWindow;

/// Hand back file-backed experts pages past `budget` resident bytes (from the end: the
/// layers read first stay). Copied edge pages are never released: DONTNEED/FREE_REUSABLE
/// on them would discard the only copy of those weights. madvise only — reads nothing.
pub fn capResident(w: ExpertsWindow) void {
    if (w.budget == 0 or w.budget >= w.len) return;
    const page = std.heap.pageSize();
    const keep = std.mem.alignBackward(usize, w.budget, page);
    const fm = @import("../engine/filemap.zig");
    if (w.file_ranges) |rs| {
        for (rs) |r| {
            const lo = @max(r[0], keep);
            if (r[1] > lo) fm.releasePages(w.ptr + lo, r[1] - lo);
        }
    } else if (keep < w.len) fm.releasePages(w.ptr + keep, w.len - keep);
}

/// [lead, tail) copied edge bytes of one part of `n` bytes at address `addr`, page
/// `pg`: the interior [lead,tail) is mapped from the file when congruent (addr and
/// the part's file offset agree mod pg), else the whole part is copied ([0,n)).
/// Clamped to the part: a part shorter than a page starting mid-page has lead<=n
/// and tail=lead (no next page, no underflow).
pub fn partEdges(addr: usize, n: usize, pg: usize, congruent: bool) [2]usize {
    if (!congruent) return .{ n, n };
    const lead = @min(n, (pg - addr % pg) % pg);
    const tail = @min(n, std.mem.alignBackward(usize, addr + n, pg) -| addr);
    return .{ lead, @max(lead, tail) };
}

/// `open`, with only component `only` (the MTP head beside a model already loaded: its
/// experts are not mapped or copied twice).
pub fn openOnly(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, only: ?[]const u8) !Checkpoint {
    var pkg = try zv.open(io, gpa, dir);
    defer pkg.deinit();
    const m = pkg.manifest();
    if (!std.mem.eql(u8, m.arch, "qwen4_moe")) {
        diag.set("package is for '{s}', not qwen4_moe", .{m.arch});
        return error.UnsupportedArch;
    }
    const set = try stamp.check(io, gpa, dir, pkg.raw, m);

    var ck = Checkpoint.init(gpa);
    ck.package = true;
    errdefer ck.deinit();
    const a = ck.arena.allocator();
    const maps = try a.alloc(?[]const u8, m.shards.len);
    @memset(maps, null);
    const seen = try a.alloc(bool, m.shards.len);
    @memset(seen, false);
    var sh: Shards = .{ .io = io, .ck = &ck, .dir = dir, .m = m, .maps = maps, .seen = seen };
    for (m.components, 0..) |c, ci| for (c.entries) |*e| {
        if (!stamp.has(set, ci)) break; // optional and not installed: its features are off
        if (only) |o| if (!std.mem.eql(u8, o, c.name)) break;
        const name = try a.dupe(u8, e.name);
        switch (e.kind) {
            .file => try ck.files.put(a, name, try sh.bytes(e.parts[0])),
            .tensor => {
                const shape = try a.alloc(usize, e.shape.?.len);
                for (shape, e.shape.?) |*d, s| d.* = @intCast(s);
                const data = try sh.bytes(e.parts[0]);
                if (e.codec.?.row()) |rc| { // PLE rows: Model.init makes the rowq tables
                    if (shape.len != 2) return error.BadEntry;
                    var kb: [256]u8 = undefined;
                    try ck.files.put(a, try a.dupe(u8, try ple.tableName(&kb, rc, shape[1], name)), data);
                    continue;
                }
                try ck.map.put(a, name, .{ .dtype = e.dtype.?, .shape = shape, .data = data, .q8 = e.codec.? == .q8r64 });
            },
            .q4zb => ck.experts = .{
                .bytes = try sh.experts(e),
                .fingerprint = std.fmt.parseInt(u64, e.q4zb.?.fingerprint, 16) catch unreachable, // validated hex
            },
        }
    };
    return ck;
}

const Shards = struct {
    io: std.Io,
    ck: *Checkpoint,
    dir: []const u8,
    m: *const mf.Manifest,
    maps: []?[]const u8,
    seen: []bool,

    fn openShard(s: *Shards, i: u32) !std.Io.File {
        var pb: [std.fs.max_path_bytes]u8 = undefined;
        const path = try zv.shardPath(&pb, s.dir, s.m.shards[i]);
        const file = std.Io.Dir.cwd().openFile(s.io, path, .{}) catch {
            diag.set("shard {s} is missing", .{s.m.shards[i].sha256});
            return error.MissingShard;
        };
        if (!s.seen[i]) {
            s.seen[i] = true;
            s.ck.file_bytes += s.m.shards[i].bytes;
        }
        return file;
    }

    /// A part's bytes; its shard is mapped whole on first use.
    fn bytes(s: *Shards, p: mf.Part) ![]const u8 {
        if (s.maps[p.shard] == null) {
            const f = try s.openShard(p.shard);
            defer f.close(s.io);
            const len: usize = @intCast(s.m.shards[p.shard].bytes);
            if ((try f.stat(s.io)).size != len) return error.ShardSize; // the stamp saw it; changed since
            const mp = try vmem.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
            errdefer vmem.munmap(mp);
            try s.ck.mappings.append(s.ck.arena.allocator(), mp);
            @import("../engine/filemap.zig").add(mp, f.handle, 0);
            s.maps[p.shard] = mp;
            s.ck.ident +%= std.hash.Wyhash.hash(0, s.m.shards[p.shard].sha256); // content-named
        }
        return s.maps[p.shard].?[@intCast(p.offset)..][0..@intCast(p.bytes)];
    }

    /// The experts parts in one address range, mapped lazily page by page.
    /// Each part's interior whole pages are MAP_FIXED from its shard (so they
    /// fault in on demand and can be handed back); the at most one partial page
    /// at each end of a part is copied. Parts are 4 KiB-aligned in the file, so
    /// on 16 KiB-page macOS a part may start mid-page: its first page is copied,
    /// the rest map straight in. Nothing is read, hashed or copied whole here:
    /// the reservation holds no pages until they are touched. (The old code
    /// copied the whole 13 GiB file into anonymous memory whenever the page
    /// size was not 4 KiB — the load-time memory flood on Apple silicon.)
    /// Windows has no FIXED file views: the whole range is copied instead.
    fn experts(s: *Shards, e: *const mf.Entry) ![]const u8 {
        if (e.parts.len == 1) {
            const b = try s.bytes(e.parts[0]);
            @import("../engine/filemap.zig").viewAdvice(@intFromPtr(b.ptr), b.len);
            return b;
        }
        var total: usize = 0;
        for (e.parts) |p| total += @intCast(p.bytes);
        const pg = std.heap.pageSize();
        const win = @import("builtin").os.tag == .windows;
        const res = try vmem.mmap(null, std.mem.alignForward(usize, total, pg), .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        errdefer vmem.munmap(res);
        try s.ck.mappings.append(s.ck.arena.allocator(), res);
        // Interior pages become file-backed; edge bytes stay in the anonymous
        // reservation and are filled below. Demand faults: mmap itself reads nothing.
        // (Advice for the views goes on each view: filemap.viewAdvice.)
        var at: usize = 0;
        var file_ranges: std.ArrayList([2]usize) = .empty;
        errdefer file_ranges.deinit(s.ck.arena.allocator());
        for (e.parts) |p| {
            const f = try s.openShard(p.shard);
            defer f.close(s.io);
            const n: usize = @intCast(p.bytes);
            if ((try f.stat(s.io)).size < p.offset + n) return error.ShardSize;
            const dst = res[at..][0..n];
            if (win) { // no FIXED file views: copy the part into the reservation
                if (try f.readPositionalAll(s.io, dst, p.offset) != n) return error.ShardSize;
                at += n;
                continue;
            }
            const addr = @intFromPtr(dst.ptr);
            // Interior pages must be aligned in both the reservation and the shard;
            // that needs addr == p.offset (mod pg). Builder parts start at 0 in
            // their shard and are page-multiples long, so this holds at 1 GiB and
            // in the tests; a part where it does not is copied (its own bytes only).
            const congruent = addr % pg == p.offset % pg;
            // Clamp to this part: a short congruent part starting mid-page has
            // e0 > n (no next page) and alignBackward(addr+n) < addr (e1
            // underflows). Whole part copied then; edge copies stay in bounds.
            const e0, const e1 = partEdges(addr, n, pg, congruent);
            if (e1 > e0) {
                _ = try vmem.mmap(@alignCast(dst.ptr + e0), e1 - e0, .{ .READ = true }, .{ .TYPE = .PRIVATE, .FIXED = true }, f.handle, @intCast(p.offset + e0));
                @import("../engine/filemap.zig").viewAdvice(addr + e0, e1 - e0);
                // Register the file-backed interior only: edge pages are copied,
                // so lookup must not hand them a file offset (xtier/idle would
                // remap them from the file and lose the copied bytes).
                @import("../engine/filemap.zig").add(dst[e0..e1], f.handle, @intCast(p.offset + e0));
                try file_ranges.append(s.ck.arena.allocator(), .{ at + e0, at + e1 });
            }
            // Edge bytes (at most two partial pages a part, or the whole part when
            // !congruent): read exactly those.
            if (e0 > 0) if (try f.readPositionalAll(s.io, dst[0..e0], p.offset) != e0) return error.ShardSize;
            if (n > e1) if (try f.readPositionalAll(s.io, dst[e1..], p.offset + e1) != n - e1) return error.ShardSize;
            at += n;
        }
        s.ck.experts_window = .{ .ptr = res.ptr, .len = total, .budget = expertsBudget(total), .file_ranges = file_ranges.items };
        return res[0..total];
    }

    /// Resident experts the --ram plan allows (whole file when no plan: pages are
    /// still demand-faulted, so this only bounds what load keeps warm).
    fn expertsBudget(total: usize) usize {
        if (@import("../engine/model.zig").ram_budget.current) |b| return @intCast(b.experts);
        if (@import("../engine/model.zig").ram_budget.request) |_| return @min(total, 512 << 20); // plan made in load.attach
        return total;
    }
};
