//! A loopback HTTP server for tests: canned replies by path, no internet needed.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

pub const Reply = struct { path: []const u8, status: []const u8 = "200 OK", ctype: []const u8 = "text/html", body: []const u8 = "", extra: []const u8 = "", hang: bool = false, delay_ms: u32 = 0 };

pub const Server = struct {
    sock: libc.fd_t,
    port: u16,
    replies: []const Reply,
    thread: ?std.Thread = null,
    quit: std.atomic.Value(bool) = .init(false),
    answers: [64]?std.Thread = @splat(null), // joined in stop: they read the server
    n: usize = 0,

    pub fn start(s: *Server) !void {
        s.sock = libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
        var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
        if (libc.bind(s.sock, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) < 0) return error.BindFailed;
        var len: libc.socklen_t = @sizeOf(libc.sockaddr.in);
        _ = libc.getsockname(s.sock, @ptrCast(&addr), &len);
        s.port = std.mem.bigToNative(u16, addr.port);
        if (libc.listen(s.sock, 16) < 0) return error.ListenFailed;
        s.thread = try std.Thread.spawn(.{}, loop, .{s});
    }

    pub fn stop(s: *Server) void {
        s.quit.store(true, .release);
        _ = libc.shutdown(s.sock, libc.SHUT.RDWR);
        _ = libc.close(s.sock);
        if (s.thread) |t| t.join();
        for (s.answers[0..s.n]) |t| if (t) |x| x.join();
    }

    pub fn url(s: *const Server, buf: []u8, path: []const u8) []const u8 {
        return std.fmt.bufPrint(buf, "http://127.0.0.1:{d}{s}", .{ s.port, path }) catch unreachable;
    }

    fn loop(s: *Server) void {
        while (!s.quit.load(.acquire)) {
            const fd = libc.accept(s.sock, null, null);
            if (fd < 0) return;
            if (s.n == s.answers.len) {
                _ = libc.close(fd);
                continue;
            }
            s.answers[s.n] = std.Thread.spawn(.{}, answer, .{ s, fd }) catch {
                _ = libc.close(fd);
                continue;
            };
            s.n += 1;
        }
    }

    fn answer(s: *Server, fd: libc.fd_t) void {
        defer _ = libc.close(fd);
        var buf: [4096]u8 = undefined;
        var n: usize = 0;
        while (std.mem.indexOf(u8, buf[0..n], "\r\n\r\n") == null and n < buf.len) {
            const r = libc.read(fd, buf[n..].ptr, buf.len - n);
            if (r <= 0) return;
            n += @intCast(r);
        }
        const line = std.mem.sliceTo(buf[0..n], '\r');
        var it = std.mem.splitScalar(u8, line, ' ');
        _ = it.next();
        const target = std.mem.sliceTo(it.next() orelse "", '?');
        for (s.replies) |r| if (std.mem.eql(u8, r.path, target)) {
            if (r.hang) {
                while (!s.quit.load(.acquire)) {
                    const ts: libc.timespec = .{ .sec = 0, .nsec = 20_000_000 };
                    _ = libc.nanosleep(&ts, null);
                }
                return;
            }
            var waited: u32 = 0;
            while (waited < r.delay_ms and !s.quit.load(.acquire)) {
                const ts: libc.timespec = .{ .sec = 0, .nsec = 20_000_000 };
                _ = libc.nanosleep(&ts, null);
                waited += 20;
            }
            if (s.quit.load(.acquire)) return;
            var head: [512]u8 = undefined;
            const h = std.fmt.bufPrint(&head, "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n{s}\r\n", .{ r.status, r.ctype, r.body.len, r.extra }) catch return;
            write(fd, h);
            write(fd, r.body);
            return;
        };
        write(fd, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    }

    fn write(fd: libc.fd_t, data: []const u8) void {
        var off: usize = 0;
        while (off < data.len) {
            const w = libc.write(fd, data[off..].ptr, data.len - off);
            if (w <= 0) return;
            off += @intCast(w);
        }
    }
};
