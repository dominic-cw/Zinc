//! The workspace side of the sandbox: per-conversation dirs and the files a run made or changed.
//! Only regular files are reported, opened without following symlinks.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const beneath = @import("beneath.zig");

pub const File = struct {
    name: []u8, // relative to the workspace
    size: u64,
    /// The contents; empty when over the reporting budget (see `size`).
    bytes: []u8,
};

const Sig = struct { size: u64, mtime: i96, ctime: i96, inode: u64 };
pub const Snapshot = std.StringHashMapUnmanaged(Sig);

pub const max_files = 256;
pub const max_walk = 100_000;

/// `<base>/workspaces/<conversation>/`, created; ids are [A-Za-z0-9_-]{1,128}.
pub fn workspaceDir(a: std.mem.Allocator, io: std.Io, base: []const u8, conversation: []const u8) ![]u8 {
    if (conversation.len == 0 or conversation.len > 128) return error.BadConversationId;
    for (conversation) |c| if (!(std.ascii.isAlphanumeric(c) or c == '-' or c == '_')) return error.BadConversationId;
    const p = try std.fs.path.join(a, &.{ base, "workspaces", conversation });
    errdefer a.free(p);
    try std.Io.Dir.cwd().createDirPath(io, p);
    return p;
}

/// A regular file opened without following symlinks (or blocking on FIFOs), or null.
fn openRegular(io: std.Io, dir: std.Io.Dir, name: [:0]const u8) ?std.Io.File {
    if (@import("builtin").os.tag == .windows) return null; // no openat; the sandbox is off there
    const fd = libc.openat(dir.handle, name, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true });
    if (fd < 0) return null;
    const f: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = true } };
    const st = f.stat(io) catch {
        f.close(io);
        return null;
    };
    if (st.kind != .file) {
        f.close(io);
        return null;
    }
    return f;
}

/// Push a subdir onto the walker without following a symlink the guest swapped in
/// after readdir (std's `enter` opens with follow_symlinks = true).
fn enterNoFollow(ar: std.mem.Allocator, io: std.Io, w: *std.Io.Dir.SelectiveWalker, e: std.Io.Dir.Walker.Entry) !void {
    var nd = try e.dir.openDir(io, e.basename, .{ .iterate = true, .follow_symlinks = false });
    errdefer nd.close(io);
    try w.stack.append(ar, .{ .iter = nd.iterateAssumeFirstIteration(), .dirname_len = w.name_buffer.items.len - 1 });
}

/// Regular files under `root`; unreadable dirs are skipped and the walk stops at `max_walk`
/// entries or any other error, so code in the sandbox cannot break later runs.
pub fn snapshot(ar: std.mem.Allocator, io: std.Io, root: []const u8) !Snapshot {
    var cut = false;
    return snapshotCut(ar, io, root, &cut);
}

/// snapshot; `cut` is set when the walk stopped at `max_walk`.
pub fn snapshotCut(ar: std.mem.Allocator, io: std.Io, root: []const u8, cut: *bool) !Snapshot {
    var s: Snapshot = .empty;
    var d = try std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
    defer d.close(io);
    var w = try d.walkSelectively(ar);
    // `deinit` frees memory only: close every dir still on the stack (all but the
    // root item, whose dir is `d` above) on every exit, limit/error included.
    defer {
        while (w.stack.items.len > 1) w.leave(io);
        w.deinit();
    }
    var seen: usize = 0;
    while (w.next(io) catch null) |e| : (seen += 1) {
        if (seen >= max_walk) {
            cut.* = true;
            break;
        }
        if (e.kind == .directory) {
            // never follow a symlink swapped in after readdir: O_NOFOLLOW on the basename
            enterNoFollow(ar, io, &w, e) catch {};
            continue;
        }
        if (e.kind != .file and e.kind != .unknown) continue;
        const f = openRegular(io, e.dir, e.basename) orelse continue;
        defer f.close(io);
        const st = f.stat(io) catch continue;
        try s.put(ar, try ar.dupe(u8, e.path), .{ .size = st.size, .mtime = st.mtime.nanoseconds, .ctime = st.ctime.nanoseconds, .inode = @bitCast(st.inode) });
    }
    return s;
}

/// The snapshot's bytes; a walk that was cut counts as full (maxInt).
pub fn usage(s: Snapshot, cut: bool) u64 {
    if (cut) return std.math.maxInt(u64);
    var n: u64 = 0;
    var it = s.valueIterator();
    while (it.next()) |v| n +|= v.size;
    return n;
}

/// Files new or changed since `before`, contents included while under `budget` bytes in all.
pub fn changed(a: std.mem.Allocator, io: std.Io, root: []const u8, before: Snapshot, budget: usize) ![]File {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const after = try snapshot(arena.allocator(), io, root);
    var d = try std.Io.Dir.cwd().openDir(io, root, .{});
    defer d.close(io);
    var out: std.ArrayList(File) = .empty;
    errdefer freeFiles(a, out.items);
    var left = budget;
    var it = after.iterator();
    while (it.next()) |kv| {
        if (out.items.len >= max_files) break;
        if (before.get(kv.key_ptr.*)) |b| if (std.meta.eql(b, kv.value_ptr.*)) continue;
        const name = try a.dupe(u8, kv.key_ptr.*);
        errdefer a.free(name);
        var bytes: []u8 = &.{};
        if (kv.value_ptr.size <= left) {
            if (beneath.openRead(io, d, name) catch null) |f| {
                defer f.close(io);
                bytes = try a.alloc(u8, kv.value_ptr.size);
                const n = f.readPositionalAll(io, bytes, 0) catch 0;
                if (n != bytes.len) {
                    a.free(bytes);
                    bytes = &.{};
                }
                left -= bytes.len;
            }
        }
        try out.append(a, .{ .name = name, .size = kv.value_ptr.size, .bytes = bytes });
    }
    return out.toOwnedSlice(a);
}

pub fn freeFiles(a: std.mem.Allocator, files: []File) void {
    for (files) |f| {
        a.free(f.name);
        a.free(f.bytes);
    }
    a.free(files);
}
