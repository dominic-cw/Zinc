//! Winsock under win_c.zig's int fds; WSA errors land in the CRT errno.
const std = @import("std");
const ws = std.os.windows.ws2_32;

pub const timeval = ws.timeval;
pub const socklen_t = c_int;
pub const sockaddr = ws.sockaddr;
pub const AF = ws.AF;
pub const SOL = ws.SOL;
pub const SO = ws.SO;
pub const SOCK = struct {
    pub const STREAM = 1;
    pub const DGRAM = 2;
    pub const CLOEXEC = 0; // sockets are made non-inheritable anyway
    pub const NONBLOCK = 0x800; // applied with ioctlsocket(FIONBIO)
};
pub const SHUT = struct {
    pub const RD = 0;
    pub const WR = 1;
    pub const RDWR = 2;
};
pub const POLL = struct {
    pub const IN: i16 = 0x0300;
    pub const OUT: i16 = 0x0010;
    pub const ERR: i16 = 0x0001;
    pub const HUP: i16 = 0x0002;
    pub const NVAL: i16 = 0x0004;
    pub const PRI: i16 = 0x0400; // never passed to WSAPoll
};
pub const pollfd = extern struct { fd: c_int, events: i16, revents: i16 };

const SOCKET = usize;
const INVALID: SOCKET = ~@as(SOCKET, 0);
const WSAPOLLFD = extern struct { fd: SOCKET, events: i16, revents: i16 };
const api = struct {
    pub extern "ws2_32" fn WSAStartup(ver: u16, data: *[512]u8) callconv(.winapi) c_int;
    pub extern "ws2_32" fn WSAGetLastError() callconv(.winapi) c_int;
    pub extern "ws2_32" fn WSASocketW(af: c_int, ty: c_int, proto: c_int, info: ?*anyopaque, g: u32, flags: u32) callconv(.winapi) SOCKET;
    pub extern "ws2_32" fn WSAPoll(fds: [*]WSAPOLLFD, n: c_ulong, timeout: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn closesocket(s: SOCKET) callconv(.winapi) c_int;
    pub extern "ws2_32" fn bind(s: SOCKET, a: *const sockaddr, n: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn listen(s: SOCKET, n: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn accept(s: SOCKET, a: ?*sockaddr, n: ?*c_int) callconv(.winapi) SOCKET;
    pub extern "ws2_32" fn connect(s: SOCKET, a: *const sockaddr, n: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn recv(s: SOCKET, buf: [*]u8, n: c_int, flags: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn send(s: SOCKET, buf: [*]const u8, n: c_int, flags: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn shutdown(s: SOCKET, how: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn setsockopt(s: SOCKET, level: c_int, name: c_int, v: ?*const anyopaque, n: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn getsockopt(s: SOCKET, level: c_int, name: c_int, v: *anyopaque, n: *c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn getsockname(s: SOCKET, a: *sockaddr, n: *c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn getpeername(s: SOCKET, a: *sockaddr, n: *c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn ioctlsocket(s: SOCKET, cmd: c_long, arg: *c_ulong) callconv(.winapi) c_int;
    pub extern "kernel32" fn Sleep(ms: u32) callconv(.winapi) void;
    pub extern "kernel32" fn SetHandleInformation(h: *anyopaque, mask: u32, flags: u32) callconv(.winapi) c_int;
};

var started = std.atomic.Value(bool).init(false);
fn start() void {
    if (started.load(.acquire)) return;
    var data: [512]u8 = undefined;
    _ = api.WSAStartup(0x0202, &data); // counted: a second call is harmless
    started.store(true, .release);
}

fn s(fd: c_int) SOCKET {
    return @as(SOCKET, @as(u32, @bitCast(fd)));
}

/// -1, with errno set from WSAGetLastError (a receive timeout reads as EAGAIN, as on Linux).
fn fail() c_int {
    const e: c_int = switch (api.WSAGetLastError()) {
        10004 => 4, // WSAEINTR
        10035, 10060 => 11, // WSAEWOULDBLOCK, WSAETIMEDOUT
        10054, 10053 => 108, // WSAECONNRESET, WSAECONNABORTED
        10061 => 107, // WSAECONNREFUSED
        10038 => 128, // WSAENOTSOCK
        10048 => 100, // WSAEADDRINUSE
        else => 22,
    };
    std.c._errno().* = e;
    return -1;
}

fn wrap(h: SOCKET) c_int {
    if (h == INVALID) return fail();
    _ = api.SetHandleInformation(@ptrFromInt(h), 1, 0); // HANDLE_FLAG_INHERIT off
    return @intCast(h);
}

/// True if `fd` is a socket (as against a CRT fd).
pub fn isSock(fd: c_int) bool {
    if (fd < 0) return false;
    start();
    var ty: c_int = 0;
    var n: c_int = @sizeOf(c_int);
    return api.getsockopt(s(fd), SOL.SOCKET, SO.TYPE, &ty, &n) == 0;
}

pub fn socket(af: c_int, ty: c_int, proto: c_int) c_int {
    start();
    const fd = wrap(api.WSASocketW(af, ty & 0xff, proto, null, 0, 0x80)); // WSA_FLAG_NO_HANDLE_INHERIT
    if (fd >= 0 and ty & SOCK.NONBLOCK != 0) {
        var one: c_ulong = 1;
        _ = api.ioctlsocket(s(fd), @bitCast(@as(c_uint, 0x8004667e)), &one); // FIONBIO
    }
    return fd;
}

pub fn closesocket(fd: c_int) c_int {
    return if (api.closesocket(s(fd)) == 0) 0 else fail();
}
pub fn recv(fd: c_int, buf: [*]u8, n: usize) isize {
    const r = api.recv(s(fd), buf, @intCast(@min(n, 1 << 30)), 0);
    return if (r >= 0) r else fail();
}
pub fn send(fd: c_int, buf: [*]const u8, n: usize) isize {
    const r = api.send(s(fd), buf, @intCast(@min(n, 1 << 30)), 0);
    return if (r >= 0) r else fail();
}
pub fn bind(fd: c_int, a: *const sockaddr, n: socklen_t) c_int {
    return if (api.bind(s(fd), a, n) == 0) 0 else fail();
}
pub fn listen(fd: c_int, n: c_int) c_int {
    return if (api.listen(s(fd), n) == 0) 0 else fail();
}
pub fn accept(fd: c_int, a: ?*sockaddr, n: ?*socklen_t) c_int {
    return wrap(api.accept(s(fd), a, n));
}
pub fn connect(fd: c_int, a: *const sockaddr, n: socklen_t) c_int {
    return if (api.connect(s(fd), a, n) == 0) 0 else fail();
}
pub fn shutdown(fd: c_int, how: c_int) c_int {
    return if (api.shutdown(s(fd), how) == 0) 0 else fail();
}
pub fn getsockname(fd: c_int, a: *sockaddr, n: *socklen_t) c_int {
    return if (api.getsockname(s(fd), a, n) == 0) 0 else fail();
}
pub fn getpeername(fd: c_int, a: *sockaddr, n: *socklen_t) c_int {
    return if (api.getpeername(s(fd), a, n) == 0) 0 else fail();
}

/// SO_RCVTIMEO/SNDTIMEO take a timeval on POSIX and DWORD milliseconds here. SO_REUSEADDR
/// is dropped: on Windows it lets a second server bind a port in use.
pub fn setsockopt(fd: c_int, level: c_int, name: c_int, v: ?*const anyopaque, n: socklen_t) c_int {
    if (level == SOL.SOCKET and name == SO.REUSEADDR) return 0;
    if (level == SOL.SOCKET and (name == SO.RCVTIMEO or name == SO.SNDTIMEO) and n == @sizeOf(timeval)) {
        const tv: *const timeval = @ptrCast(@alignCast(v.?));
        const ms: u32 = @intCast(tv.sec * 1000 + @divTrunc(tv.usec, 1000));
        return if (api.setsockopt(s(fd), level, name, &ms, 4) == 0) 0 else fail();
    }
    return if (api.setsockopt(s(fd), level, name, v, n) == 0) 0 else fail();
}

/// WSAPoll over sockets; a non-socket entry (a CRT fd) counts as always readable.
pub fn poll(fds: [*]pollfd, n: usize, timeout: c_int) c_int {
    var buf: [16]WSAPOLLFD = undefined;
    var at: [16]usize = undefined; // buf[j] polls fds[at[j]]
    if (n > buf.len) return -1;
    var other: c_int = 0;
    var m: usize = 0;
    for (fds[0..n], 0..) |*p, i| {
        p.revents = 0;
        if (p.fd < 0) continue; // ignored, as POSIX does (WSAPoll would answer NVAL at once)
        if (!isSock(p.fd)) {
            p.revents = p.events & POLL.IN;
            if (p.revents != 0) other += 1;
            continue;
        }
        buf[m] = .{ .fd = s(p.fd), .events = p.events & (POLL.IN | POLL.OUT), .revents = 0 };
        at[m] = i;
        m += 1;
    }
    // WSAPoll with no sockets fails: sleep out the timeout instead
    if (m == 0) {
        if (other == 0 and timeout > 0) api.Sleep(@intCast(timeout));
        return other;
    }
    const r = api.WSAPoll(&buf, @intCast(m), if (other > 0) 0 else timeout);
    if (r < 0) return fail();
    var ready: c_int = other;
    for (buf[0..m], at[0..m]) |q, i| {
        const p = &fds[i];
        var rev = q.revents;
        // WSAPoll says POLLHUP on the peer's FIN, half-close included; POSIX keeps that a
        // readable EOF (read returns 0) and HUP for a dead connection, so do the same. With no
        // POLLIN asked nothing is ready: http.checkConnection watches a connection with events
        // 0 once its request is read, and a client that half-closed there has not left.
        if (rev & POLL.HUP != 0 and rev & POLL.ERR == 0) {
            rev &= ~@as(i16, POLL.HUP);
            if (p.events & POLL.IN != 0) rev |= POLL.IN;
        }
        p.revents = rev;
        if (rev != 0) ready += 1;
    }
    return ready;
}

/// A connected loopback TCP pair (Windows has no socketpair).
pub fn socketpair(af: c_int, ty: c_int, proto: c_int, out: *[2]c_int) c_int {
    _ = af;
    _ = proto;
    const l = socket(AF.INET, SOCK.STREAM, 0);
    if (l < 0) return -1;
    defer _ = closesocket(l);
    var a: sockaddr.in = .{ .port = 0, .addr = std.mem.nativeToBig(u32, 0x7f000001) };
    var len: socklen_t = @sizeOf(sockaddr.in);
    if (bind(l, @ptrCast(&a), len) != 0 or listen(l, 1) != 0 or getsockname(l, @ptrCast(&a), &len) != 0) return -1;
    const c0 = socket(AF.INET, ty, 0);
    if (c0 < 0) return -1;
    if (connect(c0, @ptrCast(&a), len) != 0) {
        _ = closesocket(c0);
        return -1;
    }
    const c1 = accept(l, null, null);
    if (c1 < 0) {
        _ = closesocket(c0);
        return -1;
    }
    out.* = .{ c0, c1 };
    return 0;
}

test "poll: a peer's half-close is a readable EOF, and no event where none was asked" {
    if (@import("builtin").os.tag != .windows) return error.SkipZigTest; // (the shim is Windows')
    const t = std.testing;
    const libc = @import("pc.zig").c;
    var pair: [2]c_int = undefined;
    try t.expectEqual(0, socketpair(AF.INET, SOCK.STREAM, 0, &pair));
    defer for (pair) |fd| {
        _ = libc.close(fd);
    };
    try t.expectEqual(0, libc.shutdown(pair[0], 1)); // SHUT_WR: pair[0] can still read
    var in = [_]pollfd{.{ .fd = pair[1], .events = POLL.IN, .revents = 0 }};
    try t.expectEqual(1, poll(&in, 1, 2000));
    try t.expectEqual(POLL.IN, in[0].revents);
    // http.checkConnection's watch on a request being answered
    var none = [_]pollfd{.{ .fd = pair[1], .events = 0, .revents = 0 }};
    try t.expectEqual(0, poll(&none, 1, 0));
    try t.expectEqual(0, none[0].revents);
}
