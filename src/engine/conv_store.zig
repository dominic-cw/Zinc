//! Saved conversations (~/.zinc/cache/conv): each idle, evicted or shut-down conversation's
//! end-of-prompt state in one file named by a hash of its tokens and their count, so any
//! later prompt that extends it (another client, a restart) restores it instead of
//! prefilling. Files past the byte budget go oldest first; a hit refreshes its mtime.
const std = @import("std");
const conv_file = @import("conv_file.zig");
const State = @import("state.zig").State;
const KvCodec = @import("state.zig").KvCodec;
const Snapshot = @import("snapshot.zig").Snapshot;
const shutdown = @import("../sys/shutdown.zig");

pub const auto_min: u64 = 2 << 30;
pub const auto_max: u64 = 20 << 30;

/// The default budget: a tenth of the filesystem's free space, within 2 and 20 GiB.
pub fn autoBudget(free: u64) u64 {
    return std.math.clamp(free / 10, auto_min, auto_max);
}

/// Free bytes on the filesystem holding `path` (tests swap it).
pub var freeBytes: *const fn (path: []const u8) u64 = realFree;

fn realFree(path: []const u8) u64 {
    const fs = @import("../cli/fsinfo.zig");
    return if (fs.stat(fs.existing(path))) |s| s.free else auto_max * 10;
}

pub const Entry = struct { hash: u64, n: u64, size: u64 = 0, mtime: i96 = 0 };

pub const Store = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    dir: []const u8,
    variant: u64,
    budget: u64,
    /// Shorter conversations are cheap to prefill again (each file has ~60 MB of fixed state).
    min_tokens: usize = 2048,
    /// The budget follows the disk (autoBudget), looked at again at each save.
    auto: bool = false,
    lock: std.atomic.Mutex = .unlocked, // one budget pass at a time
    saves: std.atomic.Value(u64) = .init(0),
    loads: std.atomic.Value(u64) = .init(0),

    /// Tests: called after each finished save, on the thread that wrote it, with the
    /// file's bytes and the save's wall time (like disk_cache.on_save).
    pub var on_save: ?*const fn (bytes: u64, ns: u64) void = null;

    /// The directory is made uncompressed (chattr +m) so restores read at disk speed.
    pub fn init(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, variant: u64, budget: u64) Store {
        std.Io.Dir.cwd().createDirPath(io, dir) catch {};
        noCompress(io, dir);
        return .{ .io = io, .gpa = gpa, .dir = dir, .variant = variant, .budget = budget };
    }

    /// A store whose budget is autoBudget of its disk's free space.
    pub fn initAuto(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, variant: u64) Store {
        var s = init(io, gpa, dir, variant, autoBudget(freeBytes(dir)));
        s.auto = true;
        return s;
    }

    pub fn seed(self: *const Store, codec: KvCodec) u64 {
        return self.variant ^ (@as(u64, @backingInt(codec)) +% 0x9E37_79B9_7F4A_7C15);
    }

    /// The longest saved conversation `prompt` extends (with a token left to feed).
    pub fn match(self: *const Store, prompt: []const u32, codec: KvCodec) ?Entry {
        var d = std.Io.Dir.cwd().openDir(self.io, self.dir, .{ .iterate = true }) catch return null;
        defer d.close(self.io);
        var best: ?Entry = null;
        var buf: [64]u8 = undefined;
        var it = d.iterate();
        while (it.next(self.io) catch null) |e| {
            const x = parseName(e.name) orelse continue;
            if (x.n >= prompt.len or (best != null and x.n <= best.?.n)) continue;
            if (keyHash(self.seed(codec), prompt[0..@intCast(x.n)]) == x.hash) best = x;
        }
        if (best) |*b| if (d.statFile(self.io, nameOf(&buf, b.*), .{})) |st| {
            b.size = st.size;
        } else |_| {};
        return best;
    }

    /// Restore `st` (freshly reset) from the file `e`: tokens covered, null if it is no use.
    pub fn load(self: *Store, st: *State, prompt: []const u32, e: Entry) ?usize {
        var buf: [64]u8 = undefined;
        const p = std.fmt.allocPrint(self.gpa, "{s}/{s}", .{ self.dir, nameOf(&buf, e) }) catch return null;
        defer self.gpa.free(p);
        // names carry the variant and codec: a file that fails to load is damaged
        const n = (conv_file.load(self.io, self.gpa, p, st, prompt, self.variant) catch |err| {
            if (err != error.OutOfMemory) std.Io.Dir.cwd().deleteFile(self.io, p) catch {};
            return null;
        }) orelse return null;
        touch(self.io, p);
        _ = self.loads.fetchAdd(1, .monotonic);
        return n;
    }

    /// Save `snap` (the state after `tokens`); the files it extends go, then the budget is kept.
    pub fn save(self: *Store, snap: *const Snapshot, tokens: []const u32) !void {
        if (tokens.len < self.min_tokens) return;
        _ = try self.saveWith(snap, tokens, true);
    }

    /// save for the prefix cache's evicted entries: any length (the caller weighed it), and
    /// the shorter files of the same tokens stay (an edit resumes from them).
    pub fn saveKeep(self: *Store, snap: *const Snapshot, tokens: []const u32) !void {
        _ = try self.saveWith(snap, tokens, false);
    }

    /// saveKeep, saying whether it wrote (false: the file was there, only touched).
    pub fn saveKeepWrote(self: *Store, snap: *const Snapshot, tokens: []const u32) !bool {
        return self.saveWith(snap, tokens, false);
    }

    /// A routine prefix-cache spill (an eviction under serving load, not an explicit
    /// shrink/idle release): prune shorter files of the same tokens, as `save` does.
    /// Periodic spills at growing lengths would otherwise leave one file per cadence
    /// step forever (serve-soak: +0.3 files/turn until the byte budget thrashes).
    pub fn saveSpillWrote(self: *Store, snap: *const Snapshot, tokens: []const u32) !bool {
        return self.saveWith(snap, tokens, true);
    }

    fn saveWith(self: *Store, snap: *const Snapshot, tokens: []const u32, prune_shorter: bool) !bool {
        const t0 = std.Io.Timestamp.now(self.io, .awake).nanoseconds;
        const e: Entry = .{ .hash = keyHash(self.seed(snap.codec), tokens), .n = tokens.len };
        var buf: [64]u8 = undefined;
        const final = try std.fmt.allocPrint(self.gpa, "{s}/{s}", .{ self.dir, nameOf(&buf, e) });
        defer self.gpa.free(final);
        if (!prune_shorter) { // held already: refresh it
            if (std.Io.Dir.cwd().statFile(self.io, final, .{})) |_| {
                touch(self.io, final);
                return false;
            } else |_| {}
        }
        var r: [8]u8 = undefined;
        self.io.random(&r);
        const tmp = try std.fmt.allocPrint(self.gpa, "{s}.{x}.tmp", .{ final, std.mem.readInt(u64, &r, .little) });
        defer self.gpa.free(tmp);
        const cwd = std.Io.Dir.cwd();
        shutdown.temp(tmp); // a forced exit deletes it too
        defer shutdown.temp(null);
        const size = conv_file.save(self.io, self.gpa, tmp, snap, tokens, self.variant) catch |err| {
            cwd.deleteFile(self.io, tmp) catch {};
            return err;
        };
        try cwd.rename(tmp, cwd, final, self.io);
        _ = self.saves.fetchAdd(1, .monotonic);
        if (on_save) |f| f(size, @intCast(@max(0, std.Io.Timestamp.now(self.io, .awake).nanoseconds - t0)));
        while (!self.lock.tryLock()) std.atomic.spinLoopHint();
        defer self.lock.unlock();
        if (self.auto) self.budget = autoBudget(freeBytes(self.dir)); // a filling disk lowers it
        self.prune(tokens, e, snap.codec, prune_shorter) catch {};
        return true;
    }

    fn prune(self: *Store, tokens: []const u32, keep: Entry, codec: KvCodec, prune_shorter: bool) !void {
        var d = try std.Io.Dir.cwd().openDir(self.io, self.dir, .{ .iterate = true });
        defer d.close(self.io);
        var list: std.ArrayList(Entry) = .empty;
        defer list.deinit(self.gpa);
        var it = d.iterate();
        var buf: [64]u8 = undefined;
        while (try it.next(self.io)) |f| {
            const st = d.statFile(self.io, f.name, .{}) catch continue;
            var x = parseName(f.name) orelse {
                // a save that never finished (a crash): gone after an hour
                const age = std.Io.Timestamp.now(self.io, .real).nanoseconds - st.mtime.nanoseconds;
                if (std.mem.endsWith(u8, f.name, ".tmp") and age > std.time.ns_per_hour) d.deleteFile(self.io, f.name) catch {};
                continue;
            };
            // a shorter state of this conversation: the new file covers it
            if (prune_shorter and x.n < keep.n and keyHash(self.seed(codec), tokens[0..@intCast(x.n)]) == x.hash) {
                d.deleteFile(self.io, nameOf(&buf, x)) catch {};
                continue;
            }
            x.size = st.size;
            x.mtime = st.mtime.nanoseconds;
            try list.append(self.gpa, x);
        }
        const gone = try victims(self.gpa, list.items, self.budget, keep);
        defer self.gpa.free(gone);
        for (gone) |x| d.deleteFile(self.io, nameOf(&buf, x)) catch {};
    }
};

/// Oldest first, the files to delete so the rest fit `budget`; `keep` (just saved) goes last.
pub fn victims(a: std.mem.Allocator, files: []Entry, budget: u64, keep: Entry) ![]Entry {
    const Ctx = struct {
        keep: Entry,
        fn older(c: @This(), x: Entry, y: Entry) bool {
            const xk = x.hash == c.keep.hash and x.n == c.keep.n;
            const yk = y.hash == c.keep.hash and y.n == c.keep.n;
            if (xk != yk) return yk;
            return x.mtime < y.mtime;
        }
    };
    std.mem.sort(Entry, files, Ctx{ .keep = keep }, Ctx.older);
    var total: u64 = 0;
    for (files) |f| total += f.size;
    var out: std.ArrayList(Entry) = .empty;
    errdefer out.deinit(a);
    for (files) |f| {
        if (total <= budget) break;
        try out.append(a, f);
        total -= f.size;
    }
    return out.toOwnedSlice(a);
}

pub fn keyHash(seed: u64, tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(seed, std.mem.sliceAsBytes(tokens));
}

pub fn nameOf(buf: *[64]u8, e: Entry) []const u8 {
    return std.fmt.bufPrint(buf, "{x:0>16}-{d}.conv", .{ e.hash, e.n }) catch unreachable;
}

pub fn parseName(name: []const u8) ?Entry {
    if (!std.mem.endsWith(u8, name, ".conv") or name.len < 23 or name[16] != '-') return null;
    const hash = std.fmt.parseInt(u64, name[0..16], 16) catch return null;
    const n = std.fmt.parseInt(u64, name[17 .. name.len - 5], 10) catch return null;
    return .{ .hash = hash, .n = n };
}

fn touch(io: std.Io, path: []const u8) void {
    const f = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_write }) catch return;
    defer f.close(io);
    f.setTimestampsNow(io) catch {};
}

/// chattr +m (btrfs: no compression for files made here); a no-op elsewhere.
fn noCompress(io: std.Io, dir: []const u8) void {
    if (@import("builtin").os.tag != .linux) return; // raw Linux syscalls below
    const linux = std.os.linux;
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return; // not O_PATH: ioctl needs a real fd
    defer d.close(io);
    var flags: c_long = 0;
    if (linux.errno(linux.ioctl(d.handle, 0x80086601, @intFromPtr(&flags))) != .SUCCESS) return; // FS_IOC_GETFLAGS
    flags |= 0x400; // FS_NOCOMP_FL
    _ = linux.ioctl(d.handle, 0x40086602, @intFromPtr(&flags)); // FS_IOC_SETFLAGS
}
