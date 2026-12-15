//! Forked children take the signals, so the test runner never does.
const std = @import("std");
const c = @import("pc.zig").c;
const sd = @import("shutdown.zig");

fn sleepMs(ms: u32) void {
    var ts: c.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast(@as(u64, ms % 1000) * std.time.ns_per_ms) };
    _ = c.nanosleep(&ts, null);
}

fn nowMs() i64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1000 + @divTrunc(ts.nsec, std.time.ns_per_ms);
}

/// The child's exit code within `ms`; null (and the child killed) if it is still running.
pub fn waitExit(pid: c.pid_t, ms: u32) ?u8 {
    const deadline = nowMs() + ms;
    while (nowMs() < deadline) {
        var st: c_int = 0;
        if (c.waitpid(pid, &st, c.W.NOHANG) == pid) {
            const s: u32 = @bitCast(st);
            return if (c.W.IFEXITED(s)) c.W.EXITSTATUS(s) else 255;
        }
        sleepMs(10);
    }
    _ = c.kill(pid, .KILL);
    _ = c.waitpid(pid, null, 0);
    return null;
}

/// Quiet the child's stderr (the watchdog's notices).
fn quiet() void {
    const nul = c.open("/dev/null", .{ .ACCMODE = .WRONLY });
    if (nul >= 0) _ = c.dup2(nul, 2);
}

test "a signal wakes poll on the self-pipe; the second one forces exit 130" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no fork
    const pid = c.fork();
    if (pid == 0) {
        quiet();
        sd.watchdog_ms = 60_000;
        sd.spawnWatchdog() catch c._exit(2);
        sd.install() catch c._exit(2);
        _ = c.kill(c.getpid(), .INT);
        var p = [_]c.pollfd{.{ .fd = sd.fd(), .events = c.POLL.IN, .revents = 0 }};
        if (c.poll(&p, 1, 2000) != 1 or !sd.requested()) c._exit(3);
        sleepMs(50);
        _ = c.kill(c.getpid(), .TERM);
        sleepMs(5000);
        c._exit(7);
    }
    try std.testing.expect(pid > 0);
    const t0 = nowMs();
    try std.testing.expectEqual(@as(?u8, sd.forced_code), waitExit(pid, 4000));
    try std.testing.expect(nowMs() - t0 < 2000);
}

test "the watchdog forces the exit and removes the registered partial file" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no fork
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "out.new", .data = "partial" });
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&pbuf, "{s}/out.new", .{dir});
    const pid = c.fork();
    if (pid == 0) {
        quiet();
        sd.watchdog_ms = 200;
        sd.temp(path);
        sd.spawnWatchdog() catch c._exit(2);
        sd.install() catch c._exit(2);
        _ = c.kill(c.getpid(), .INT);
        sleepMs(5000); // a stop that never comes
        c._exit(7);
    }
    try std.testing.expect(pid > 0);
    try std.testing.expectEqual(@as(?u8, sd.forced_code), waitExit(pid, 4000));
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "out.new", .{}));
}

test "uninstall brings back the default action" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no fork
    const pid = c.fork();
    if (pid == 0) {
        sd.spawnWatchdog() catch c._exit(2);
        sd.install() catch c._exit(2);
        sd.uninstall();
        _ = c.kill(c.getpid(), .TERM);
        sleepMs(2000);
        c._exit(7);
    }
    var st: c_int = 0;
    _ = c.waitpid(pid, &st, 0);
    const s: u32 = @bitCast(st);
    try std.testing.expect(!c.W.IFEXITED(s));
}

extern "c" fn posix_openpt(flags: c_int) c_int;
extern "c" fn grantpt(fd: c_int) c_int;
extern "c" fn unlockpt(fd: c_int) c_int;
extern "c" fn ptsname(fd: c_int) ?[*:0]const u8;

pub const Pty = struct {
    m: c.fd_t,
    s: c.fd_t,
    pub fn open() ?Pty {
        if (@import("builtin").os.tag == .windows) return null; // no pty
        const m = posix_openpt(@bitCast(c.O{ .ACCMODE = .RDWR, .NOCTTY = true }));
        if (m < 0) return null;
        if (grantpt(m) != 0 or unlockpt(m) != 0) return close1(m);
        const s = c.open(ptsname(m) orelse return close1(m), .{ .ACCMODE = .RDWR, .NOCTTY = true });
        if (s < 0) return close1(m);
        return .{ .m = m, .s = s };
    }
    fn close1(m: c.fd_t) ?Pty {
        _ = c.close(m);
        return null;
    }
    pub fn close(p: Pty) void {
        _ = c.close(p.s);
        _ = c.close(p.m);
    }
};

test "restoreTerm puts back the settings from before raw mode" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no pty
    const p = Pty.open() orelse return error.SkipZigTest;
    defer p.close();
    const before = try sd.tcget(p.s);
    try std.testing.expect(before.lflag.ECHO and before.lflag.ICANON);
    var raw = before;
    raw.lflag.ECHO = false;
    raw.lflag.ICANON = false;
    raw.lflag.ISIG = false;
    try sd.tcset(p.s, raw);
    sd.trackTerm(p.s, before);
    sd.restoreTerm();
    const after = try sd.tcget(p.s);
    try std.testing.expect(after.lflag.ECHO and after.lflag.ICANON and after.lflag.ISIG);
    sd.restoreTerm(); // a second call is a no-op
}
