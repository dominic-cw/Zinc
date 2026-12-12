//! The terminal: raw mode, size, and reading keys without blocking generation.
const std = @import("std");
const libc = @import("../../sys/pc.zig").c;
const posix = std.posix;
const shutdown = @import("../../sys/shutdown.zig");
const win = @import("builtin").os.tag == .windows;
const con = @import("../../sys/win_con.zig");

extern "c" fn ioctl(fd: c_int, req: c_ulong, ...) c_int;

pub fn isTty(fd: libc.fd_t) bool {
    return libc.isatty(fd) == 1;
}

/// Colors and cursor movement: a terminal that is not TERM=dumb, and NO_COLOR unset.
pub fn fancy(fd: libc.fd_t) bool {
    if (!isTty(fd)) return false;
    if (libc.getenv("NO_COLOR") != null) return false;
    if (win) return con.enableVt(fd); // no TERM on Windows
    return editable(fd);
}

/// Cursor movement (the line editor): a terminal that is not TERM=dumb.
pub fn editable(fd: libc.fd_t) bool {
    if (!isTty(fd)) return false;
    if (win) return true; // no TERM on Windows
    const term = std.mem.span(libc.getenv("TERM") orelse return false);
    return term.len > 0 and !std.mem.eql(u8, term, "dumb");
}

pub fn width(fd: libc.fd_t) usize {
    if (win) return con.width(fd);
    var ws: posix.winsize = undefined;
    if (ioctl(fd, posix.T.IOCGWINSZ, &ws) != 0 or ws.col == 0) return 80;
    return ws.col;
}

var winch: std.atomic.Value(bool) = .init(false);

fn onWinch(_: if (win) libc.SIGNAL else std.c.SIG) callconv(.c) void {
    winch.store(true, .release);
}

/// SIGWINCH sets a flag. Other calls restart; poll never does, so readSome returns.
pub fn watchResize() void {
    if (win) return; // no SIGWINCH on Windows
    const act: libc.Sigaction = .{ .handler = .{ .handler = onWinch }, .mask = posix.sigemptyset(), .flags = libc.SA.RESTART };
    _ = libc.sigaction(@fromBackingInt(@intCast(28)), &act, null);
}

/// The terminal changed size since the last call.
pub fn resized() bool {
    return winch.swap(false, .acq_rel);
}

/// Raw input (no echo, no line buffering, Ctrl+C as a byte); output still maps \n to \r\n.
pub const Raw = struct {
    fd: libc.fd_t,
    saved: shutdown.TermState,
    out: *std.Io.Writer,

    pub fn enter(fd: libc.fd_t, out: *std.Io.Writer) !Raw {
        if (win) {
            const saved = con.rawIn() orelse return error.NotATerminal;
            shutdown.trackTerm(fd, saved);
            try out.writeAll("\x1b[?2004h");
            try out.flush();
            return .{ .fd = fd, .saved = saved, .out = out };
        }
        const saved = try shutdown.tcget(fd);
        var t = saved;
        t.iflag.ICRNL = false;
        t.iflag.IXON = false;
        t.iflag.BRKINT = false;
        t.iflag.ISTRIP = false;
        t.lflag.ICANON = false;
        t.lflag.ECHO = false;
        t.lflag.ISIG = false;
        t.lflag.IEXTEN = false;
        t.cc[@backingInt(posix.V.MIN)] = 1;
        t.cc[@backingInt(posix.V.TIME)] = 0;
        try shutdown.tcset(fd, t);
        shutdown.trackTerm(fd, saved); // put back on any exit, a forced one or a panic too
        // bracketed paste; modifyOtherKeys 1 so Shift+Enter is told from Enter (keys.zig)
        try out.writeAll("\x1b[?2004h\x1b[>4;1m");
        try out.flush();
        return .{ .fd = fd, .saved = saved, .out = out };
    }

    pub fn leave(r: *Raw) void {
        r.out.writeAll("\x1b[?2004l\x1b[>4;0m") catch {};
        r.out.flush() catch {};
        shutdown.restoreTerm();
    }
};

/// Wait up to `ms` (-1: forever) for input; read what is there. 0 bytes: timeout or EOF
/// (`eof` tells which; SIGTERM / SIGINT count as EOF).
pub fn readSome(fd: libc.fd_t, buf: []u8, ms: i32, eof: *bool) usize {
    if (win) return readSomeWin(fd, buf, ms, eof);
    var fds = [_]posix.pollfd{ .{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }, .{ .fd = shutdown.fd(), .events = posix.POLL.IN, .revents = 0 } };
    // libc.poll: a SIGWINCH (watchResize) ends the wait, so the prompt redraws at once
    const n: usize = if (shutdown.requested()) 0 else @intCast(@max(0, libc.poll(&fds, fds.len, ms)));
    if (shutdown.requested()) {
        eof.* = true;
        return 0;
    }
    if (n == 0 or fds[0].revents == 0) return 0;
    const got = posix.read(fd, buf) catch 0;
    if (got == 0) eof.* = true;
    return got;
}

// the console has no poll: wait for a key in slices so a stop is seen
fn readSomeWin(fd: libc.fd_t, buf: []u8, ms: i32, eof: *bool) usize {
    var left = ms;
    while (!shutdown.requested()) {
        const slice: i32 = if (left < 0) 100 else @min(left, 100);
        if (con.waitKey(slice)) {
            const got = libc.read(fd, buf.ptr, buf.len);
            if (got <= 0) eof.* = true;
            return if (got > 0) @intCast(got) else 0;
        }
        if (left >= 0) {
            left -= slice;
            if (left <= 0) return 0;
        }
    }
    eof.* = true;
    return 0;
}

/// During a reply: Ctrl+C on the input stops it; Ctrl+A (or a typed /now line) asks it to
/// answer now; anything else typed is kept for the prompt.
pub const Poller = struct {
    fd: libc.fd_t = 0,
    gpa: std.mem.Allocator,
    typeahead: std.ArrayList(u8) = .empty,
    /// when Ctrl+C last stopped a reply (a second tap right after does not quit)
    stopped_ms: i64 = 0,
    /// when Ctrl+C last cleared an empty prompt (a second one quits)
    cancel_ms: i64 = -10_000,
    /// "answer now" pressed (consumed by `answerNowCheck`)
    now: bool = false,
    /// the current line being typed during the reply (for /now)
    line: std.ArrayList(u8) = .empty,
    /// an Esc byte awaiting the next byte (lone Esc only stops, after 40 ms)
    esc_at: i64 = 0,
    esc_pending: bool = false,

    /// Feed bytes read during a reply. Esc handling: a lone Esc (nothing after it
    /// within 40 ms) stops; `[`/`O` sequences and bracketed paste are queued as
    /// input (typeahead) and never stop.
    pub fn feed(p: *Poller, buf: []const u8) bool {
        var i: usize = 0;
        while (i < buf.len) {
            const b = buf[i];
            if (p.esc_pending and b != 0x1b) {
                // the Esc was the head of a sequence: queue it all as input
                p.esc_pending = false;
                p.typeahead.append(p.gpa, 0x1b) catch {};
                p.line.append(p.gpa, 0x1b) catch {};
                continue; // reprocess this byte (it is part of the sequence)
            }
            if (b == 0x03) { // Ctrl+C interrupts at once
                p.stopped_ms = nowMs();
                return true;
            }
            if (b == 0x1b) {
                if (i + 1 < buf.len) { // a following byte arrived with it: not lone
                    p.typeahead.append(p.gpa, b) catch {};
                    p.line.append(p.gpa, b) catch {};
                    i += 1;
                    continue;
                }
                p.esc_pending = true;
                p.esc_at = nowMs();
                i += 1;
                continue;
            }
            if (b == 0x01) { // Ctrl+A
                p.now = true;
                i += 1;
                continue;
            }
            if (b == '\r' or b == '\n') {
                const t = std.mem.trim(u8, p.line.items, " \t");
                if (std.mem.eql(u8, t, "/now")) {
                    p.now = true;
                    p.line.clearRetainingCapacity();
                    i += 1;
                    continue;
                }
            }
            if (b == 0x7f or b == 0x08) {
                if (p.line.items.len > 0) p.line.shrinkRetainingCapacity(p.line.items.len - 1);
            } else {
                p.line.append(p.gpa, b) catch {};
            }
            p.typeahead.append(p.gpa, b) catch {};
            i += 1;
        }
        return false;
    }

    /// True once a lone Esc has waited 40 ms with no following byte.
    pub fn escStop(p: *Poller) bool {
        if (!p.esc_pending) return false;
        if (nowMs() - p.esc_at < 40) return false;
        p.esc_pending = false;
        p.stopped_ms = nowMs();
        return true;
    }

    pub fn check(ctx: *anyopaque) bool {
        const p: *Poller = @ptrCast(@alignCast(ctx));
        if (p.escStop()) return true;
        var buf: [256]u8 = undefined;
        var eof = false;
        const n = readSome(p.fd, &buf, 0, &eof);
        if (eof and shutdown.requested()) return true;
        return p.feed(buf[0..n]);
    }

    /// True once when answer-now was pressed since the last check.
    pub fn answerNowCheck(ctx: *anyopaque) bool {
        const p: *Poller = @ptrCast(@alignCast(ctx));
        if (!p.now) return false;
        p.now = false;
        return true;
    }
};

/// Echo one approval byte (raw mode has no echo); Enter echoes the newline.
pub fn echoByte(out: *std.Io.Writer, b: u8) void {
    if (b == '\r' or b == '\n') {
        out.writeAll("\r\n") catch {};
    } else if (b >= 0x20 and b != 0x7f) {
        _ = out.write(&.{b}) catch {};
    } else if (b == 0x7f or b == 0x08) {
        out.writeAll("\x08 \x08") catch {};
    }
    out.flush() catch {};
}

/// Read one approval answer from `fd`: echo each byte, Enter submits, Esc/Ctrl+C
/// cancel at once (deny), 60 s with no answer times out (deny). Returns the line
/// (into `buf`); a cancel/timeout returns an empty line. `out` may be null (tests
/// driving the bytes via Poller.feed-style logic pass a discarding writer).
pub fn readApprovalLine(fd: libc.fd_t, out: ?*std.Io.Writer, buf: []u8) []const u8 {
    var n: usize = 0;
    const start = nowMs();
    while (n < buf.len - 1) {
        if (nowMs() - start > 60_000) return "";
        var eof = false;
        var one: [1]u8 = undefined;
        const got = readSome(fd, &one, 200, &eof);
        if (got == 0) {
            if (eof) break;
            continue;
        }
        const b = one[0];
        if (b == 0x03 or b == 0x1b) { // Ctrl+C / Esc: cancel (deny)
            if (out) |w| echoByte(w, '\n');
            return "";
        }
        if (b == '\r' or b == '\n') {
            if (out) |w| echoByte(w, b);
            break;
        }
        if (b == 0x7f or b == 0x08) {
            if (out) |w| echoByte(w, b);
            if (n > 0) n -= 1;
            continue;
        }
        if (n < buf.len - 1) {
            buf[n] = b;
            n += 1;
        }
        if (out) |w| echoByte(w, b);
    }
    return buf[0..n];
}

pub fn nowMs() i64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1000 + @divTrunc(ts.nsec, std.time.ns_per_ms);
}

test "raw mode is undone by leave and by the exit path (signal, panic)" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no pty
    const Pty = @import("../../sys/shutdown_test.zig").Pty;
    const p = Pty.open() orelse return error.SkipZigTest;
    defer p.close();
    var sink: std.Io.Writer.Discarding = .init(&.{});
    for (0..2) |i| {
        var r = try Raw.enter(p.s, &sink.writer);
        try std.testing.expect(!(try shutdown.tcget(p.s)).lflag.ECHO);
        if (i == 0) r.leave() else shutdown.restoreTerm();
        const t = try shutdown.tcget(p.s);
        try std.testing.expect(t.lflag.ECHO and t.lflag.ICANON and t.lflag.ISIG);
    }
}

test "a lone Esc stops a reply; arrows and bracketed paste are queued, never stop" {
    var p: Poller = .{ .gpa = std.testing.allocator };
    defer p.typeahead.deinit(std.testing.allocator);
    defer p.line.deinit(std.testing.allocator);
    // arrow key: Esc [ A in one read -> queued as input, no stop
    try std.testing.expect(!p.feed("\x1b[A"));
    try std.testing.expectEqualStrings("\x1b[A", p.typeahead.items);
    p.typeahead.clearRetainingCapacity();
    // bracketed paste: Esc [ 2 0 0 ~ ... Esc [ 2 0 1 ~ -> queued, no stop
    try std.testing.expect(!p.feed("\x1b[200~hello\x1b[201~"));
    try std.testing.expect(std.mem.indexOf(u8, p.typeahead.items, "hello") != null);
    p.typeahead.clearRetainingCapacity();
    p.line.clearRetainingCapacity();
    // a lone Esc followed by nothing: pending, stops only after 40 ms
    try std.testing.expect(!p.feed("\x1b"));
    try std.testing.expect(p.esc_pending);
    try std.testing.expect(!p.escStop()); // too soon
    // back-date the Esc so the 40 ms window has passed (no sleeping in tests)
    p.esc_at = nowMs() - 100;
    try std.testing.expect(p.escStop());
    try std.testing.expect(!p.feed("\x1b[A")); // still not a stop
}

test "approval line: bytes are echoed, Esc/Ctrl+C cancel to deny" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no AF_UNIX socketpair
    var fds: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
    defer _ = std.c.close(fds[0]);
    defer _ = std.c.close(fds[1]);
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    _ = std.c.write(fds[1], "always\n", 7);
    var buf: [64]u8 = undefined;
    const ans = readApprovalLine(fds[0], &out.writer, &buf);
    try std.testing.expectEqualStrings("always", ans);
    try std.testing.expectEqualStrings("always\r\n", out.written());
    out.clearRetainingCapacity();
    _ = std.c.write(fds[1], "\x1b", 1);
    try std.testing.expectEqualStrings("", readApprovalLine(fds[0], &out.writer, &buf));
    _ = std.c.write(fds[1], "\x03", 1);
    try std.testing.expectEqualStrings("", readApprovalLine(fds[0], &out.writer, &buf));
    _ = std.c.close(fds[1]);
}

test "a stop request reads as EOF and stops a reply" {
    shutdown.request();
    defer shutdown.reset();
    var buf: [8]u8 = undefined;
    var eof = false;
    try std.testing.expectEqual(@as(usize, 0), readSome(0, &buf, -1, &eof));
    try std.testing.expect(eof);
    var p: Poller = .{ .fd = 0, .gpa = std.testing.allocator };
    try std.testing.expect(Poller.check(&p));
}
