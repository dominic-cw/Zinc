//! Ctrl+C / SIGTERM: the first asks for a graceful stop, the second (or the watchdog) exits.
//! The handler only counts and writes a byte to two self-pipes: `fd()`'s, never drained, so
//! every poll() that includes it wakes; and the watchdog's own, which its thread drains
//! before it prints the notice and forces the exit. A quiet `request()` (a restart) never
//! arms it. Bytes are written only while a watchdog runs (or from a real signal): an
//! in-process test's request()/wake() leaves nothing behind in `fd()`'s pipe.
const std = @import("std");
const c = @import("pc.zig").c;
const win = @import("builtin").os.tag == .windows;
const con = @import("win_con.zig");

var count: std.atomic.Value(u32) = .init(0);
var pipe_fds: [2]c.fd_t = .{ -1, -1 };
/// The watchdog's own pipe: drained by its thread, so a poller on `fd()` never loses its byte.
var wd_fds: [2]c.fd_t = .{ -1, -1 };
/// Grace before the forced exit.
pub var watchdog_ms: u32 = 5000;
pub const forced_code = 130;

pub const Interrupted = error{Interrupted};

/// A stop was asked for (a signal, or `request`).
pub fn requested() bool {
    return count.load(.acquire) > 0;
}

/// A stop the watchdog will cut short (a signal; not a quiet restart's `request`).
pub fn timed() bool {
    return requested() and !no_watchdog.load(.acquire);
}

pub fn check() Interrupted!void {
    if (requested()) return error.Interrupted;
}

/// For `State.chunk_hook`: a long prefill stops between chunks.
pub fn chunkCheck(_: *anyopaque) anyerror!void {
    try check();
}

/// The self-pipe's read end, or -1 before `install` (poll ignores it).
pub fn fd() c.fd_t {
    return pipe_fds[0];
}

/// A quiet stop (restart) asked for no forced exit, however long the saves take.
/// A real signal clears it (and counts as the second ask, forcing the exit).
var no_watchdog: std.atomic.Value(bool) = .init(false);

/// Ask for a stop without a signal (restart, tests): wakes pollers through the self-pipe,
/// but does not arm the watchdog (only while a handler is installed; after uninstall() a
/// leaked watchdog thread may still poll this pipe, and a stray byte must not trip it).
pub fn request() void {
    no_watchdog.store(true, .seq_cst);
    if (count.fetchAdd(1, .acq_rel) == 0) since.store(monoMs(), .release);
    pulse();
}

/// Wake every poll() on fd() without asking for a stop (thread joins at shutdown).
/// Same handler guard as request(). The watchdog drains the byte and loops back:
/// only a real stop (count > 0, watchdog armed) starts its countdown.
pub fn wake() void {
    pulse();
}

/// A byte in both pipes, when something drains the watchdog's (a running watchdog thread).
fn pulse() void {
    if (!handled or !watching) return;
    if (pipe_fds[1] >= 0) _ = c.write(pipe_fds[1], "x", 1);
    if (wd_fds[1] >= 0) _ = c.write(wd_fds[1], "x", 1);
}

/// Tests: forget a request (the watchdog only runs after `install`).
pub fn reset() void {
    no_watchdog.store(false, .seq_cst);
    count.store(0, .release);
    since.store(0, .release);
    drain(pipe_fds[0]); // no stray byte wakes the next test's poll
    drain(wd_fds[0]);
}

fn onSignal(_: if (win) c.SIGNAL else c.SIG) callconv(.c) void {
    no_watchdog.store(false, .seq_cst); // a real signal re-arms the watchdog
    if (count.fetchAdd(1, .acq_rel) == 0) since.store(monoMs(), .release);
    if (pipe_fds[1] >= 0) _ = c.write(pipe_fds[1], "x", 1);
    if (wd_fds[1] >= 0) _ = c.write(wd_fds[1], "x", 1);
}

/// Tests: ask for a signal stop (arms the watchdog, unlike the quiet `request()`).
pub fn onSignalForTest() void {
    onSignal(.INT);
}

// when the first stop came (monotonic ms; clock_gettime is async-signal-safe)
var since: std.atomic.Value(i64) = .init(0);
/// Work at a stop (saving conversations) ends this long before the forced exit.
pub const margin_ms = 1000;

fn monoMs() i64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1000 + @divTrunc(ts.nsec, std.time.ns_per_ms);
}

/// A stop came and less than `margin_ms` is left before the watchdog's forced exit.
/// since is stored just after the count goes up: 0 there is a stop that just came.
pub fn overdue() bool {
    const s = since.load(.acquire);
    return !no_watchdog.load(.acquire) and requested() and s != 0 and monoMs() - s >= @as(i64, watchdog_ms) - margin_ms;
}

test "a stop whose time is not stored yet is not overdue" {
    defer reset();
    defer since.store(0, .release);
    since.store(0, .release);
    count.store(1, .release); // a signal between its two stores
    try std.testing.expect(!overdue());
}

/// Catch SIGINT and SIGTERM from here on (idempotent). Under is_test the watchdog
/// thread is not spawned (one process runs every test: it would leak and force-exit
/// the runner); a forked child running a real command spawns it via spawnWatchdog().
pub fn install() !void {
    if (!@import("builtin").is_test) {
        try spawnWatchdog();
    } else if (owner != c.getpid()) {
        try openPipe();
        owner = c.getpid();
        watching = false; // a forked child's threads did not survive the fork
    }
    setHandler(onSignal);
}

var owner: c.pid_t = 0;
var watching = false;

/// Open the self-pipe (once per process) and spawn the watchdog thread.
pub fn spawnWatchdog() !void {
    if (owner != c.getpid()) {
        try openPipe();
        owner = c.getpid();
        watching = false;
    }
    if (!watching) {
        (try std.Thread.spawn(.{}, watch, .{})).detach();
        watching = true;
    }
}

fn openPipe() !void {
    try openOne(&pipe_fds);
    try openOne(&wd_fds);
}

fn openOne(fds: *[2]c.fd_t) !void {
    if (win) { // a loopback socket pair: WSAPoll takes sockets only
        if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, fds) != 0) return error.PipeFailed;
        return;
    }
    if (@import("builtin").os.tag == .linux) {
        if (c.pipe2(fds, .{ .NONBLOCK = true, .CLOEXEC = true }) != 0) return error.PipeFailed;
        return;
    }
    if (c.pipe(fds) != 0) return error.PipeFailed; // macOS: no pipe2
    for (fds) |p| {
        _ = c.fcntl(p, c.F.SETFD, @as(c_int, c.FD_CLOEXEC));
        _ = c.fcntl(p, c.F.SETFL, c.fcntl(p, c.F.GETFL) | @as(c_int, @bitCast(c.O{ .NONBLOCK = true })));
    }
}

/// Back to the default action (the process dies on the next signal).
pub fn uninstall() void {
    setHandler(null);
}

/// Whether the handler is installed.
pub fn active() bool {
    return handled;
}

var handled = false;

fn setHandler(h: ?c.Sigaction.handler_fn) void {
    if (win) {
        con.onCtrl(if (h != null) onCtrl else null, watchdog_ms + 1000);
        handled = h != null;
        return;
    }
    const act: c.Sigaction = .{
        .handler = .{ .handler = h orelse c.SIG.DFL },
        .mask = std.posix.sigemptyset(),
        .flags = c.SA.RESTART,
    };
    _ = c.sigaction(.INT, &act, null);
    _ = c.sigaction(.TERM, &act, null);
    handled = h != null;
}

fn drain(rfd: c.fd_t) void {
    if (rfd < 0) return;
    var buf: [256]u8 = undefined;
    // poll before reading so a blocking Windows socketpair never hangs once drained
    var p = [_]c.pollfd{.{ .fd = rfd, .events = c.POLL.IN, .revents = 0 }};
    while (c.poll(&p, 1, 0) > 0 and (p[0].revents & c.POLL.IN) != 0) {
        if (c.read(rfd, &buf, buf.len) <= 0) break;
    }
}

fn onCtrl() void {
    onSignal(.INT);
}

fn watch() void {
    var p = [_]c.pollfd{.{ .fd = wd_fds[0], .events = c.POLL.IN, .revents = 0 }};
    while (true) {
        while (c.poll(&p, 1, -1) <= 0) {}
        drain(wd_fds[0]); // a bare wake()'s byte must not leave poll() returning at once, spinning here
        // Only a real stop (count > 0, watchdog armed) starts the countdown: a bare
        // wake (count 0) at a normal exit, or a quiet restart request, just loops back.
        if (count.load(.acquire) == 0 or no_watchdog.load(.seq_cst)) continue;
        say("\nzn: shutting down (Ctrl+C again to force)\n");
        var waited: u32 = 0;
        while (count.load(.acquire) < 2 and waited < watchdog_ms and !no_watchdog.load(.seq_cst)) : (waited += 10) {
            var ts: c.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
            _ = c.nanosleep(&ts, null);
        }
        if (no_watchdog.load(.seq_cst)) continue; // a restart superseded the signal stop
        say(if (count.load(.acquire) >= 2) "zn: forced exit\n" else "zn: shutdown took too long; forced exit\n");
        force();
    }
}

fn say(msg: []const u8) void {
    _ = c.write(2, msg.ptr, msg.len);
}

/// Exit now: the terminal back, the registered partial file removed, no other cleanup.
pub fn force() noreturn {
    exit(forced_code);
}

/// Exit with `code` the same way: terminal back, partial file gone, nothing else.
pub fn exit(code: u8) noreturn {
    restoreTerm();
    if (temp_len > 0) _ = c.unlink(@ptrCast(&temp_buf));
    c._exit(code);
}

// (No exit hooks: cleanups that take locks or spawn processes do not belong in
// exit()/force() — a forced exit's thread may hold the pool lock, and the pool
// is freed before any hook could run. Callers stop such state explicitly:
// warm_pool.stopScopes() before reexec and in Pool.deinit.)

// a partial output removed on a forced exit
var temp_buf: [std.Io.Dir.max_path_bytes + 1]u8 = undefined;
var temp_len: usize = 0;

/// Register (or with null, forget) a partial file that a forced exit should delete.
pub fn temp(path: ?[]const u8) void {
    temp_len = 0;
    const p = path orelse return;
    if (p.len >= temp_buf.len) return;
    @memcpy(temp_buf[0..p.len], p);
    temp_buf[p.len] = 0;
    temp_len = p.len;
}

// the terminal's settings before raw mode, put back on every exit
var term_fd: std.atomic.Value(c.fd_t) = .init(-1);
var term_saved: TermState = undefined;
/// The terminal settings raw mode replaces: termios, or the console input mode.
pub const TermState = if (win) u32 else std.posix.termios;

pub fn trackTerm(tfd: c.fd_t, saved: TermState) void {
    term_saved = saved;
    term_fd.store(tfd, .release);
}

/// Put the terminal back (idempotent): bracketed paste off, the cursor shown (a reply
/// hides it), the saved settings.
pub fn restoreTerm() void {
    const tfd = term_fd.swap(-1, .acq_rel);
    if (tfd < 0) return;
    const off = "\x1b[?2004l\x1b[?25h";
    _ = c.write(tfd, off, off.len);
    if (win) _ = con.setMode(tfd, term_saved) else tcset(tfd, term_saved) catch {};
}

const linux = @import("builtin").os.tag == .linux;

/// tcgetattr. On Linux the ioctl itself: glibc's writes its own 60-byte termios into Zig's
/// 44-byte (kernel) one and overran the caller's stack (a SEGV in ReleaseFast).
pub fn tcget(h: c.fd_t) !std.posix.termios {
    if (!linux) return std.posix.tcgetattr(h);
    var t: std.posix.termios = undefined;
    if (std.os.linux.errno(std.os.linux.tcgetattr(h, &t)) != .SUCCESS) return error.NotATerminal;
    return t;
}

pub fn tcset(h: c.fd_t, t: std.posix.termios) !void {
    if (!linux) return std.posix.tcsetattr(h, .NOW, t);
    if (std.os.linux.errno(std.os.linux.tcsetattr(h, .NOW, &t)) != .SUCCESS) return error.NotATerminal;
}

test "restoreTerm shows the cursor again" {
    if (win) return error.SkipZigTest; // pipes are sockets on Windows; no termios
    var p: [2]c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), c.pipe(&p));
    defer _ = c.close(p[0]);
    defer _ = c.close(p[1]);
    trackTerm(p[1], std.mem.zeroes(std.posix.termios));
    restoreTerm();
    var buf: [32]u8 = undefined;
    const n = c.read(p[0], &buf, buf.len);
    try std.testing.expect(n > 0 and std.mem.indexOf(u8, buf[0..@intCast(n)], "\x1b[?25h") != null);
}

test "request, check and reset" {
    reset();
    try check();
    request();
    try std.testing.expect(requested());
    try std.testing.expectError(error.Interrupted, check());
    reset();
    try std.testing.expect(!requested());
}

test "overdue only after a signal stop, near the watchdog (never after a quiet request)" {
    reset();
    defer reset();
    defer since.store(0, .release);
    try std.testing.expect(!overdue());
    const keep = watchdog_ms;
    defer watchdog_ms = keep;
    watchdog_ms = margin_ms;
    request(); // a restart: the watchdog is off, however long the saves take
    try std.testing.expect(requested());
    try std.testing.expect(!overdue());
    reset();
    count.store(1, .release); // a signal stop (onSignal's stores)
    since.store(monoMs(), .release);
    try std.testing.expect(overdue());
}

test "a bare wake and a quiet request do not force the watchdog exit" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no fork()
    // Forked child with a real watchdog (install() spawns none under is_test).
    const pid = c.fork();
    if (pid == 0) {
        const nul = c.open("/dev/null", .{ .ACCMODE = .WRONLY });
        if (nul >= 0) _ = c.dup2(nul, 2);
        watchdog_ms = 200;
        reset();
        spawnWatchdog() catch c._exit(2);
        setHandler(onSignal); // a handler, so wake()/request() write the pipe
        wake(); // bare: count 0 (governor halt at a normal exit)
        request(); // quiet stop (restart): count 1, no watchdog
        var ts: c.timespec = .{ .sec = 1, .nsec = 0 };
        _ = c.nanosleep(&ts, null); // well past the 200 ms a real stop would allow
        if (!requested()) c._exit(3);
        c._exit(0); // alive: neither wake nor request forced the exit
    }
    try std.testing.expect(pid > 0);
    const got = @import("shutdown_test.zig").waitExit(pid, 4000);
    try std.testing.expectEqual(@as(?u8, 0), got);
}

fn childCpuUs() i64 { // utime+stime of waited-for children (linux; 0 elsewhere)
    if (@import("builtin").os.tag != .linux) return 0;
    const ru = std.posix.getrusage(-1); // RUSAGE_CHILDREN
    const us = [_]i64{ ru.utime.sec, ru.utime.usec, ru.stime.sec, ru.stime.usec };
    return (us[0] + us[2]) * std.time.us_per_s + us[1] + us[3];
}

test "a bare wake does not leave the watchdog spinning" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const pid = c.fork();
    if (pid == 0) {
        const nul = c.open("/dev/null", .{ .ACCMODE = .WRONLY });
        if (nul >= 0) _ = c.dup2(nul, 2);
        reset();
        spawnWatchdog() catch c._exit(2);
        setHandler(onSignal); // a handler, so wake() writes the pipe
        wake();
        var ts: c.timespec = .{ .sec = 1, .nsec = 0 };
        _ = c.nanosleep(&ts, null);
        c._exit(0);
    }
    try std.testing.expect(pid > 0);
    const before = childCpuUs();
    const got = @import("shutdown_test.zig").waitExit(pid, 4000);
    try std.testing.expectEqual(@as(?u8, 0), got);
    // A spinning watchdog burns ~1 s of CPU in that second; a drained pipe, ~none.
    try std.testing.expect(childCpuUs() - before < 300_000);
}

fn pending(rfd: c.fd_t) bool {
    var p = [_]c.pollfd{.{ .fd = rfd, .events = c.POLL.IN, .revents = 0 }};
    return c.poll(&p, 1, 0) == 1;
}

test "request and wake leave no byte behind in the runner; reset drains what a watchdog run left" {
    // in-process, no watchdog thread: nothing is written to the pollers' pipe
    const keep = .{ handled, watching, owner, pipe_fds, wd_fds };
    defer {
        handled = keep[0];
        watching = keep[1];
        owner = keep[2];
        pipe_fds = keep[3];
        wd_fds = keep[4];
    }
    pipe_fds = .{ -1, -1 };
    wd_fds = .{ -1, -1 };
    try openPipe();
    defer for ([_]c.fd_t{ pipe_fds[0], pipe_fds[1], wd_fds[0], wd_fds[1] }) |f| {
        _ = c.close(f);
    };
    handled = true;
    watching = false;
    request();
    wake();
    try std.testing.expect(!pending(pipe_fds[0]));
    reset();
    // with a watchdog running the byte is written; reset() takes it back out
    watching = true;
    request();
    wake();
    try std.testing.expect(pending(pipe_fds[0]));
    try std.testing.expect(pending(wd_fds[0]));
    reset();
    try std.testing.expect(!pending(pipe_fds[0]) and !pending(wd_fds[0]));
    try std.testing.expect(!requested());
}

test {
    _ = @import("shutdown_test.zig");
}
