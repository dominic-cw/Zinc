//! One-line explanations of common failures, each with the exact fix. Shared by
//! `zn chat` (auto-start, local load, remote replies), `zn serve` (startup) and
//! the API error bodies (message text only; shapes stay OpenAI/Anthropic standard).
const std = @import("std");

pub const Gib = 1 << 30;

pub fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / Gib;
}

/// Free RAM in bytes, or null when it cannot be read (no advice then).
pub fn freeRam(io: std.Io) ?u64 {
    var buf: [4096]u8 = undefined;
    const raw = std.Io.Dir.cwd().readFile(io, "/proc/meminfo", &buf) catch return null;
    const at = std.mem.indexOf(u8, raw, "MemAvailable:") orelse return null;
    var it = std.mem.tokenizeAny(u8, raw[at + 13 ..], " \t\n");
    const kb = std.fmt.parseInt(u64, it.next() orelse return null, 10) catch return null;
    return kb * 1024;
}

/// The one-line explanation of `err` (with `detail`, e.g. engine.diag.last, when useful).
/// `dir` is the user's model path: the FileNotFound line goes out unmirrored (never into
/// a telemetry ring); the other lines carry no user text and keep `out` as passed.
pub fn explain(out: *std.Io.Writer, err: anyerror, detail: []const u8, dir: []const u8) !void {
    switch (err) {
        error.FileNotFound, error.IsDir, error.NotDir => {
            // dir is user text (a model path): bypass the ring for this line
            try @import("telemetry.zig").unmirroredPrint(out, "model not found in '{s}'{s}: download it first with `zn setup` (or `zn pull --run`), or point --model at a checkpoint/ZIR package; check it with `zn doctor`\n", .{ dir, detail });
        },
        error.OutOfMemory => {
            try out.print("not enough memory{s}: free RAM (close other apps), or try `zn chat --lite` / `--ram 8` for a smaller footprint; `zn doctor` shows what this machine can hold\n", .{detail});
        },
        error.BindFailed, error.AddressInUse => {
            try out.print("the port is already in use{s}: another `zn serve` (or another program) has it; `zn status` names it, `zn stop` stops ours, or pick another port with --port\n", .{detail});
        },
        error.AccessDenied, error.PermissionDenied => {
            try out.print("permission denied{s}: check the model directory's read permissions (or run from a directory you can read)\n", .{detail});
        },
        error.Interrupted => {
            try out.print("interrupted{s}; nothing was loaded yet\n", .{detail});
        },
        else => {
            try out.print("could not start: {s}{s}; run `zn doctor` for what to fix\n", .{ @errorName(err), detail });
        },
    }
}

/// Does `dir` look like a checkpoint/ZIR package (config.json present, or manifest.json)?
pub fn modelPresent(io: std.Io, dir: []const u8) bool {
    for ([_][]const u8{ "/config.json", "/manifest.json" }) |suf| {
        var buf: [4096]u8 = undefined;
        const p = std.fmt.bufPrint(&buf, "{s}{s}", .{ dir, suf }) catch continue;
        std.Io.Dir.cwd().access(io, p, .{}) catch continue;
        return true;
    }
    return false;
}

fn fileBytes(path: [:0]const u8, a: std.mem.Allocator) ?[]u8 {
    // procfs files stat as size 0: readFileAlloc would return empty, so stream them
    return @import("fsinfo.zig").readAll(std.Io.Threaded.global_single_threaded.io(), a, path, 64 << 20);
}

/// The inode of the listening socket on `port` in /proc/net/tcp text (":1F90" hex port,
/// state 0A; inode is whitespace field 10: sl, local, rem, st, tx:rx, tr, retrnsmt, uid, timeout, inode).
pub fn listenInode(tcp: []const u8, port: u16) ?[]const u8 {
    var hex: [8]u8 = undefined;
    const ph = std.fmt.bufPrint(&hex, ":{X:0>4}", .{port}) catch return null;
    var lines = std.mem.splitScalar(u8, tcp, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, ph) == null) continue;
        var it = std.mem.tokenizeAny(u8, line, " \t\r");
        _ = it.next();
        _ = it.next();
        _ = it.next();
        const st = it.next() orelse continue;
        if (!std.mem.eql(u8, st, "0A")) continue;
        _ = it.next();
        _ = it.next();
        _ = it.next();
        _ = it.next();
        _ = it.next();
        return it.next();
    }
    return null;
}

/// Who listens on 127.0.0.1:`port`: "pid N (exe)" for the listening socket's owner, else null.
/// Linux: /proc/net/tcp's inode, then a scan of /proc/<pid>/fd for `socket:[inode]` links.
pub fn portOwner(a: std.mem.Allocator, port: u16) ?[]const u8 {
    const tcp = fileBytes("/proc/net/tcp", a) orelse return null;
    const inode = listenInode(tcp, port) orelse return null;
    return ownerName(a, inode);
}

fn ownerName(a: std.mem.Allocator, inode: []const u8) ?[]const u8 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var want_buf: [128]u8 = undefined;
    const want = std.fmt.bufPrint(&want_buf, "socket:[{s}]", .{inode}) catch return null;
    var root = std.Io.Dir.cwd().openDir(io, "/proc", .{ .iterate = true }) catch return null;
    defer root.close(io);
    var iter = root.iterate();
    while (iter.next(io) catch null) |e| {
        const pid = std.fmt.parseInt(i32, e.name, 10) catch continue;
        var db: [64]u8 = undefined;
        const dirp = std.fmt.bufPrint(&db, "/proc/{d}/fd", .{pid}) catch continue;
        var dir = std.Io.Dir.cwd().openDir(io, dirp, .{ .iterate = true }) catch continue;
        defer dir.close(io);
        var fit = dir.iterate();
        while (fit.next(io) catch null) |f| {
            var tb: [256]u8 = undefined;
            const tp = std.fmt.bufPrint(&tb, "{s}/{s}", .{ dirp, f.name }) catch continue;
            const z = a.dupe(u8, tp) catch continue;
            const zs = a.allocSentinel(u8, z.len, 0) catch continue;
            @memcpy(zs, z);
            var link: [256]u8 = undefined;
            const n = @import("../sys/pc.zig").c.readlink(zs.ptr, &link, link.len);
            if (n < 0) continue;
            if (std.mem.eql(u8, link[0..@intCast(n)], want)) {
                var pb: [64]u8 = undefined;
                const cp = std.fmt.bufPrintSentinel(&pb, "/proc/{d}/cmdline", .{pid}, 0) catch return null;
                const cmd = fileBytes(cp, a) orelse return std.fmt.allocPrint(a, "pid {d}", .{pid}) catch return null;
                const first = std.mem.sliceTo(cmd, 0);
                const exe = if (std.mem.lastIndexOfScalar(u8, first, '/')) |s| first[s + 1 ..] else first;
                return std.fmt.allocPrint(a, "pid {d} ({s})", .{ pid, exe }) catch return null;
            }
        }
    }
    return null;
}

/// One line for a failed auto-start: why, and the fix (model/port/RAM named specifically).
pub fn startupFailure(out: *std.Io.Writer, io: std.Io, a: std.mem.Allocator, dir: []const u8, port: u16, err: anyerror, detail: []const u8) !void {
    if (!modelPresent(io, dir)) {
        try out.print("zn chat: no model in '{s}': run `zn setup` (downloads it and builds the experts file) or `zn pull --run`; then `zn doctor` to check it\n", .{dir});
    } else if (portOwner(a, port)) |who| {
        try out.print("zn chat: port {d} is taken by {s}: `zn stop` stops our server, or serve on another --port; `zn doctor` checks the machine\n", .{ port, who });
    } else if (err == error.OutOfMemory) {
        try out.print("zn chat: could not start (not enough RAM){s}: close other apps or try `zn chat --lite`; `zn doctor` shows what fits\n", .{detail});
    } else {
        try explain(out, err, detail, dir);
    }
}

test "listenInode finds the LISTEN socket's inode, skips other states" {
    const tcp =
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n" ++
        "   0: 0100007F:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 424242 1 0000 100 0 0 10 0\n" ++
        "   1: 0100007F:1F90 0100007F:9C40 01 00000000:00000000 00:00000000 00:00000000  1000        0 999999 1 0000 100 0 0 10 0\n";
    try std.testing.expectEqualStrings("424242", listenInode(tcp, 8080).?);
    try std.testing.expect(listenInode(tcp, 9090) == null);
}

test "explain names the fix for missing model, OOM and bind failures" {
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try explain(&aw.writer, error.FileNotFound, "", "/m");
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "zn setup") != null);
    aw.clearRetainingCapacity();
    try explain(&aw.writer, error.OutOfMemory, "", "/m");
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "--lite") != null);
    aw.clearRetainingCapacity();
    try explain(&aw.writer, error.BindFailed, "", "/m");
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "already in use") != null);
}

test "portOwner names this process for a socket it listens on" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: portOwner reads /proc
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    defer _ = std.c.close(fd);
    var addr: std.c.sockaddr.in = .{ .family = std.c.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(fd, 4));
    var len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(fd, @ptrCast(&addr), &len));
    const port = std.mem.bigToNative(u16, addr.port);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const who = portOwner(arena.allocator(), port) orelse return error.TestUnexpectedResult;
    var buf: [64]u8 = undefined;
    const mine = try std.fmt.bufPrint(&buf, "pid {d}", .{std.c.getpid()});
    try std.testing.expect(std.mem.startsWith(u8, who, mine));
}

test "startupFailure: missing model is named before anything else" {
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try startupFailure(&aw.writer, std.testing.io, arena.allocator(), "/nonexistent-zn-dir-xyz", 8080, error.FileNotFound, "");
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "zn setup") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "/nonexistent-zn-dir-xyz") != null);
}
