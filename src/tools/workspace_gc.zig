//! Retention for stateless /v1 run_code workspaces (`workspaces/chat-<hex>`, one per request
//! without "zinc_conversation"): older than `max_age_s` go, then the oldest until the rest
//! fit `cap_bytes`, never one written to in the last `recent_s` (a live remote chat's: owner
//! 12-12). A workspace named by a stored conversation is never touched.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const sf = @import("sandbox_files.zig");
const shutdown = @import("../sys/shutdown.zig");

pub const max_age_s: i64 = 7 * 24 * 3600;
pub const cap_bytes: u64 = 10 << 30;
pub const recent_s: i64 = 24 * 3600;
pub const prefix = "chat-";
pub const remote_prefix = "chatremote-";

pub const Stats = struct { removed: usize = 0, bytes: u64 = 0, kept: usize = 0 };

const Ws = struct { name: []const u8, bytes: u64, newest_s: i64 };

fn oldestFirst(_: void, x: Ws, y: Ws) bool {
    return x.newest_s < y.newest_s;
}

/// One pass over `<data>/workspaces`. `referenced`: conversation ids that own workspaces.
pub fn sweep(gpa: std.mem.Allocator, io: std.Io, data: []const u8, referenced: []const []const u8, now_s: i64, age_s: i64, cap: u64) !Stats {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const root = try std.fs.path.join(a, &.{ data, "workspaces" });
    var dir = std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true }) catch return .{};
    defer dir.close(io);
    var list: std.ArrayList(Ws) = .empty;
    var it = dir.iterate();
    outer: while (try it.next(io)) |e| {
        if (e.kind != .directory or !(std.mem.startsWith(u8, e.name, prefix) or std.mem.startsWith(u8, e.name, remote_prefix))) continue;
        for (referenced) |r| if (std.mem.eql(u8, r, e.name)) continue :outer;
        const name = try a.dupe(u8, e.name);
        const path = try std.fs.path.join(a, &.{ root, name });
        var cut = false;
        const snap = sf.snapshotCut(a, io, path, &cut) catch continue;
        var newest: i96 = (dir.statFile(io, name, .{}) catch continue).mtime.nanoseconds;
        var vit = snap.valueIterator();
        while (vit.next()) |v| newest = @max(newest, v.mtime);
        try list.append(a, .{ .name = name, .bytes = if (cut) std.math.maxInt(u64) / 4 else sf.usage(snap, false), .newest_s = @intCast(@divTrunc(newest, std.time.ns_per_s)) });
    }
    std.mem.sort(Ws, list.items, {}, oldestFirst);
    var total: u64 = 0;
    for (list.items) |w| total +|= w.bytes;
    var st: Stats = .{};
    for (list.items) |w| {
        const old = now_s - w.newest_s > age_s;
        const recent = now_s - w.newest_s < recent_s; // the cap never takes one in use
        if (!old and (total <= cap or recent)) {
            st.kept += 1;
            continue;
        }
        dir.deleteTree(io, w.name) catch {
            st.kept += 1;
            continue;
        };
        total -|= w.bytes;
        st.removed += 1;
        st.bytes +|= w.bytes;
    }
    return st;
}

fn nowS(io: std.Io) i64 {
    return @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));
}

/// The ids of the stored conversations (the store's own list).
pub const Referenced = *const fn (ctx: *anyopaque, a: std.mem.Allocator) anyerror![]const []const u8;

pub const Job = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    data: []const u8,
    ctx: *anyopaque,
    referenced: Referenced,
    every_s: u64 = 3600,
    done: std.atomic.Value(bool) = .init(false),

    pub fn once(j: *Job) void {
        var arena = std.heap.ArenaAllocator.init(j.gpa);
        defer arena.deinit();
        const refs = j.referenced(j.ctx, arena.allocator()) catch return; // unsure what is owned: touch nothing
        const st = sweep(j.gpa, j.io, j.data, refs, nowS(j.io), max_age_s, cap_bytes) catch return;
        if (st.removed > 0) std.debug.print("zn serve: removed {d} stale run_code workspaces ({d} MB)\n", .{ st.removed, st.bytes >> 20 });
    }

    /// At start, then every `every_s` until `done` is set.
    pub fn run(j: *Job) void {
        j.once();
        var waited: u64 = 0;
        while (!j.done.load(.acquire)) {
            // poll the shutdown self-pipe in 20 ms slices: a stop (or done) must not
            // wait out a whole second, and a second Ctrl+C writes to the same pipe
            if (@import("builtin").os.tag == .windows) {
                var ts: libc.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
                _ = libc.nanosleep(&ts, null);
            } else {
                var pfd = [_]libc.pollfd{.{ .fd = shutdown.fd(), .events = libc.POLL.IN, .revents = 0 }};
                if (pfd[0].fd >= 0) {
                    _ = libc.poll(&pfd, 1, 20);
                } else {
                    var ts: libc.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
                    _ = libc.nanosleep(&ts, null);
                }
            }
            if (j.done.load(.acquire) or shutdown.requested()) break;
            waited += 20;
            if (waited >= j.every_s * 1000) {
                waited = 0;
                j.once();
            }
        }
    }
};

test "sweep: old and over-cap stateless workspaces go, referenced and others stay" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    for ([_][]const u8{ "chat-aaaa", "chat-bbbb", "chat-cccc", "chat-owned", "c1" }) |n| {
        const p = try std.fmt.allocPrint(a, "{s}/workspaces/{s}", .{ data, n });
        try std.Io.Dir.cwd().createDirPath(io, p);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/f.txt", .{p}), .data = "0123456789" });
    }
    const refs: []const []const u8 = &.{"chat-owned"};
    // a week later than the files: everything stateless and unreferenced is stale
    const later = nowS(io) + max_age_s + 60;
    const st = try sweep(std.testing.allocator, io, data, refs, later, max_age_s, cap_bytes);
    try std.testing.expectEqual(@as(usize, 3), st.removed);
    var ws = try std.Io.Dir.cwd().openDir(io, try std.fmt.allocPrint(a, "{s}/workspaces", .{data}), .{ .iterate = true });
    defer ws.close(io);
    try std.testing.expect(!std.meta.isError(ws.statFile(io, "chat-owned", .{})));
    try std.testing.expect(!std.meta.isError(ws.statFile(io, "c1", .{})));
    try std.testing.expect(std.meta.isError(ws.statFile(io, "chat-aaaa", .{})));
    // fresh ones stay; over the cap the oldest go first
    for ([_][]const u8{ "chat-n1", "chat-n2" }) |n| {
        const p = try std.fmt.allocPrint(a, "{s}/workspaces/{s}", .{ data, n });
        try std.Io.Dir.cwd().createDirPath(io, p);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/f.txt", .{p}), .data = "0123456789" });
    }
    const keep = try sweep(std.testing.allocator, io, data, refs, nowS(io), max_age_s, 1 << 20);
    try std.testing.expectEqual(@as(usize, 0), keep.removed);
    // Windows: sandbox_files sees no files (no openat; the sandbox is off), so no sizes for the cap
    if (@import("builtin").os.tag == .windows) return;
    // written to in the last day: the cap leaves them, even 20 bytes over a 10-byte cap
    const fresh = try sweep(std.testing.allocator, io, data, refs, nowS(io), max_age_s, 10);
    try std.testing.expectEqual(@as(usize, 0), fresh.removed);
    // Windows: sandbox_files sees no files (no openat; the sandbox is off), so no sizes for the cap
    if (@import("builtin").os.tag == .windows) return;
    const cut = try sweep(std.testing.allocator, io, data, refs, nowS(io) + recent_s + 3600, max_age_s, 10);
    try std.testing.expectEqual(@as(usize, 1), cut.removed); // a day on: 20 bytes over a 10-byte cap, one goes
}

test "B7: stale chatremote- workspaces are swept, referenced and fresh ones stay" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    for ([_][]const u8{ "chatremote-old", "chatremote-owned", "chat-aaaa" }) |n| {
        const p = try std.fmt.allocPrint(a, "{s}/workspaces/{s}", .{ data, n });
        try std.Io.Dir.cwd().createDirPath(io, p);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/f.txt", .{p}), .data = "0123456789" });
    }
    const refs: []const []const u8 = &.{"chatremote-owned"};
    const later = nowS(io) + max_age_s + 60;
    const st = try sweep(std.testing.allocator, io, data, refs, later, max_age_s, cap_bytes);
    // stale chatremote-old and chat-aaaa go; referenced chatremote-owned stays
    try std.testing.expectEqual(@as(usize, 2), st.removed);
    var ws = try std.Io.Dir.cwd().openDir(io, try std.fmt.allocPrint(a, "{s}/workspaces", .{data}), .{ .iterate = true });
    defer ws.close(io);
    try std.testing.expect(!std.meta.isError(ws.statFile(io, "chatremote-owned", .{})));
    try std.testing.expect(std.meta.isError(ws.statFile(io, "chatremote-old", .{})));
    try std.testing.expect(std.meta.isError(ws.statFile(io, "chat-aaaa", .{})));
    // a fresh chatremote- stays under the cap
    const p2 = try std.fmt.allocPrint(a, "{s}/workspaces/chatremote-fresh", .{data});
    try std.Io.Dir.cwd().createDirPath(io, p2);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/f.txt", .{p2}), .data = "0123456789" });
    const keep = try sweep(std.testing.allocator, io, data, refs, nowS(io), max_age_s, cap_bytes);
    try std.testing.expectEqual(@as(usize, 0), keep.removed);
    try std.testing.expect(!std.meta.isError(ws.statFile(io, "chatremote-fresh", .{})));
}
