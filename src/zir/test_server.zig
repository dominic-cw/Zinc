//! A loopback HTTP server for pull tests: files under a directory, HTTP Range, and faults
//! (a body cut short, a flipped byte). No internet needed.
const std = @import("std");
const win = @import("builtin").os.tag == .windows;

pub const Server = struct {
    root: []const u8,
    gpa: std.mem.Allocator,
    sock: if (win) c_int else std.c.fd_t = -1,
    port: u16 = 0,
    thread: ?std.Thread = null,
    quit: std.atomic.Value(bool) = .init(false),
    answers: std.ArrayList(std.Thread) = .empty,
    /// Faults: the next `cuts` shard replies stop after `cut_at` body bytes; replies for
    /// paths containing `corrupt` have one byte flipped.
    cuts: std.atomic.Value(u32) = .init(0),
    cut_at: usize = 1000,
    corrupt: ?[]const u8 = null,
    /// Requests that asked for a range from a nonzero offset.
    ranged: std.atomic.Value(u32) = .init(0),
    requests: std.atomic.Value(u32) = .init(0),
    /// Fault: send headers + first 10 body bytes to a shard, then hold (no more data) until peer closes.
    stall_once: std.atomic.Value(u32) = .init(0),
    /// Fault: replies for paths containing `slow` trickle out `slow_piece` bytes every
    /// `slow_ms` (slow but moving), every time.
    slow: ?[]const u8 = null,
    slow_piece: usize = 4096,
    slow_ms: u64 = 100,
    /// Fault: accept but never answer (hold the accepted fd open until peer closes).
    hang_once: std.atomic.Value(u32) = .init(0),
    /// Fault: stay silent on the next `hang_shards` shard requests (after reading the head).
    hang_shards: std.atomic.Value(u32) = .init(0),
    accepted: std.atomic.Value(u32) = .init(0),

    pub fn start(s: *Server) !void {
        if (win) return error.SkipZigTest; // POSIX sockets
        s.sock = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
        var addr: std.c.sockaddr.in = .{ .family = std.c.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
        if (std.c.bind(s.sock, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) < 0) return error.BindFailed;
        var len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
        _ = std.c.getsockname(s.sock, @ptrCast(&addr), &len);
        s.port = std.mem.bigToNative(u16, addr.port);
        if (std.c.listen(s.sock, 64) < 0) return error.ListenFailed;
        s.thread = try std.Thread.spawn(.{}, loop, .{s});
    }

    pub fn stop(s: *Server) void {
        if (win) return;
        s.quit.store(true, .release);
        _ = std.c.shutdown(s.sock, std.c.SHUT.RDWR);
        _ = std.c.close(s.sock);
        if (s.thread) |t| t.join();
        for (s.answers.items) |t| t.join();
        s.answers.deinit(s.gpa);
    }

    pub fn url(s: *const Server, a: std.mem.Allocator) ![]const u8 {
        return std.fmt.allocPrint(a, "http://127.0.0.1:{d}/", .{s.port});
    }

    fn loop(s: *Server) void {
        while (!s.quit.load(.acquire)) {
            const fd = std.c.accept(s.sock, null, null);
            if (fd < 0) return;
            const t = std.Thread.spawn(.{}, answer, .{ s, fd }) catch {
                _ = std.c.close(fd);
                continue;
            };
            s.answers.append(s.gpa, t) catch t.join();
        }
    }

    fn answer(s: *Server, fd: std.c.fd_t) void {
        defer _ = std.c.close(fd);
        _ = s.accepted.fetchAdd(1, .monotonic);
        // hang_all: accept and stay silent (used before the request line exists, e.g. TLS)
        if (s.hang_once.load(.acquire) > 0) {
            var c = s.hang_once.load(.acquire);
            while (c > 0) : (c = s.hang_once.load(.acquire)) {
                if (s.hang_once.cmpxchgWeak(c, c - 1, .acq_rel, .acquire) == null) {
                    holdOpen(fd);
                    return;
                }
            }
        }
        _ = s.requests.fetchAdd(1, .monotonic);
        var buf: [4096]u8 = undefined;
        var n: usize = 0;
        while (std.mem.indexOf(u8, buf[0..n], "\r\n\r\n") == null and n < buf.len) {
            const r = std.c.read(fd, buf[n..].ptr, buf.len - n);
            if (r <= 0) return;
            n += @intCast(r);
        }
        const head = buf[0..n];
        var it = std.mem.splitScalar(u8, std.mem.sliceTo(head, '\r'), ' ');
        _ = it.next();
        const target = it.next() orelse return;
        var from: usize = 0;
        var lines = std.mem.splitSequence(u8, head, "\r\n");
        while (lines.next()) |l| {
            if (l.len > 13 and std.ascii.eqlIgnoreCase(l[0..13], "range: bytes=")) {
                from = std.fmt.parseInt(usize, std.mem.trimEnd(u8, l[13..], "-"), 10) catch 0;
            }
        }
        // hang_shards: consume one token per silent shard reply (retry-path tests)
        if (std.mem.indexOf(u8, target, "/shards/") != null and s.hang_shards.load(.acquire) > 0) {
            var c = s.hang_shards.load(.acquire);
            while (c > 0) : (c = s.hang_shards.load(.acquire)) {
                if (s.hang_shards.cmpxchgWeak(c, c - 1, .acq_rel, .acquire) == null) {
                    holdOpen(fd);
                    return;
                }
            }
        }
        if (std.mem.indexOf(u8, target, "..") != null) return write(fd, "HTTP/1.1 400 Bad\r\nContent-Length: 0\r\n\r\n");
        if (std.mem.startsWith(u8, target, "/r/")) { // a redirect hop, as huggingface.co to its CDN
            var rb: [600]u8 = undefined;
            return write(fd, std.fmt.bufPrint(&rb, "HTTP/1.1 302 Found\r\nLocation: {s}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", .{target[2..]}) catch return);
        }
        var pb: [512]u8 = undefined;
        const path = std.fmt.bufPrint(&pb, "{s}{s}", .{ s.root, target }) catch return;
        const data = std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, s.gpa, .unlimited) catch
            return write(fd, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        defer s.gpa.free(data);
        if (s.corrupt) |c| if (std.mem.indexOf(u8, target, c) != null) {
            data[data.len / 2] ^= 0x40;
        };
        if (from > 0) _ = s.ranged.fetchAdd(1, .monotonic);
        if (from > data.len) return write(fd, "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        var hb: [256]u8 = undefined;
        const h = if (from > 0)
            std.fmt.bufPrint(&hb, "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {d}-{d}/{d}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ from, data.len - 1, data.len, data.len - from }) catch return
        else
            std.fmt.bufPrint(&hb, "HTTP/1.1 200 OK\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{data.len}) catch return;
        write(fd, h);
        var body = data[from..];
        if (std.mem.indexOf(u8, target, "/shards/") != null and s.stall_once.load(.acquire) > 0) {
            _ = s.stall_once.fetchSub(1, .acq_rel);
            write(fd, body[0..@min(body.len, 10)]);
            // hold open, sending nothing, until the peer goes away (recv returns <=0)
            var junk: [64]u8 = undefined;
            while (std.c.recv(fd, junk[0..].ptr, junk.len, 0) > 0) {}
            return;
        }
        if (std.mem.indexOf(u8, target, "/shards/") != null and body.len > s.cut_at) {
            var c = s.cuts.load(.acquire);
            while (c > 0) : (c = s.cuts.load(.acquire)) {
                if (s.cuts.cmpxchgWeak(c, c - 1, .acq_rel, .acquire) == null) {
                    body = body[0..s.cut_at];
                    break;
                }
            }
        }
        if (s.slow) |sl| if (std.mem.indexOf(u8, target, sl) != null) {
            while (body.len > 0) {
                const k = @min(body.len, s.slow_piece);
                if (!sendAll(fd, body[0..k])) return;
                body = body[k..];
                var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(s.slow_ms * std.time.ns_per_ms) };
                _ = std.c.nanosleep(&ts, null);
            }
            return;
        };
        write(fd, body);
    }

    fn holdOpen(fd: std.c.fd_t) void {
        var sink: [64]u8 = undefined;
        while (std.c.recv(fd, sink[0..].ptr, sink.len, 0) > 0) {}
    }

    fn sendAll(fd: std.c.fd_t, data: []const u8) bool {
        var off: usize = 0;
        while (off < data.len) {
            const flags: u32 = if (@import("builtin").os.tag == .linux) std.c.MSG.NOSIGNAL else 0;
            const w = std.c.send(fd, data[off..].ptr, data.len - off, flags);
            if (w <= 0) return false;
            off += @intCast(w);
        }
        return true;
    }

    fn write(fd: std.c.fd_t, data: []const u8) void {
        var off: usize = 0;
        while (off < data.len) {
            const flags: u32 = if (@import("builtin").os.tag == .linux) std.c.MSG.NOSIGNAL else 0;
            const w = std.c.send(fd, data[off..].ptr, data.len - off, flags);
            if (w <= 0) return;
            off += @intCast(w);
        }
    }
};
