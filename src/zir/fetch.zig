//! HTTPS downloads for `zn pull` (std.http.Client, the platform's TLS roots): small files
//! whole, shards resumed into a partial file with HTTP Range and hashed as they stream.
//! Redirects are followed by hand so Range goes to every hop; HF_TOKEN goes only to
//! huggingface.co itself, never to the CDN it redirects to.
const std = @import("std");
const diag = @import("../engine/diag.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Options = struct {
    /// A generic client name: never anyone's identity.
    user_agent: []const u8 = "zinc-zir/1",
    token: ?[]const u8 = null,
    max_redirects: usize = 8,
    /// Connect (DNS+TCP) bound per hop; 0 = stall_s (60 s by default: generous, slow links still work).
    connect_s: u64 = 0,
    /// TLS handshake bound per hop; 0 = stall_s.
    tls_s: u64 = 0,
    /// No body read completes for this long: the watchdog shuts the socket down (resumable stall).
    stall_s: u64 = 60,
    /// Bytes per body read, so per watchdog bump: a shard slower than this per stall_s is
    /// stalled (64 KiB: ~1 KB/s at 60 s). A read fills the whole slice (readSliceShort), so a
    /// 1 MiB read would kill anything under ~17 KB/s, and lose the part read so far.
    read_chunk: usize = 64 << 10,
};

pub const Client = struct {
    http: std.http.Client,
    o: Options,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, o: Options) Client {
        return .{ .http = .{ .allocator = gpa, .io = io }, .o = o };
    }
    pub fn deinit(c: *Client) void {
        c.http.deinit();
    }
};

const Resp = struct { req: std.http.Client.Request, resp: std.http.Client.Response, status: u16 };

/// Resumable stall error (mapped from the watchdog's shutdown; pull retries with Range).
pub const Stalled = error{Stalled};
/// Connect (DNS+TCP) to a hop exceeded its bound; diag names host and bound. Retryable (pull retries).
pub const ConnectTimedOut = error{ConnectTimedOut};
/// TLS handshake with a hop exceeded its bound; diag names host and bound. Retryable.
pub const TlsTimedOut = error{TlsTimedOut};

fn nowNs(io: std.Io) i64 {
    return @intCast(std.Io.Clock.awake.now(io).nanoseconds);
}

/// Watchdog like `Dog` (mcp_http.zig): shutdown the socket when no progress for `stall_s`; absolute bound before a socket exists.
const Watch = struct {
    io: std.Io,
    stall_ns: i64,
    start: i64,
    last_progress: std.atomic.Value(i64),
    fd: std.atomic.Value(i32) = .init(-1),
    handled: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    fired: std.atomic.Value(bool) = .init(false),
    th: ?std.Thread = null,
    /// Held around the shutdown and around unhand: never shut an fd that was closed (and
    /// maybe reused by another job's socket) in between.
    lock: std.atomic.Mutex = .unlocked,

    fn init(io: std.Io, stall_s: u64) Watch {
        const t = nowNs(io);
        return .{ .io = io, .stall_ns = @intCast(stall_s * std.time.ns_per_s), .start = t, .last_progress = .init(t), .th = null };
    }
    fn startTh(w: *Watch) !void {
        w.th = try std.Thread.spawn(.{}, run, .{w});
    }
    fn run(w: *Watch) void {
        while (!w.done.load(.acquire)) {
            const t = nowNs(w.io);
            const base = @max(w.last_progress.load(.acquire), w.start);
            if (t -| base >= w.stall_ns) {
                while (!w.lock.tryLock()) std.atomic.spinLoopHint();
                const fd = w.fd.load(.acquire);
                if (fd >= 0) {
                    w.fired.store(true, .release);
                    _ = @import("../sys/pc.zig").c.shutdown(fd, 2);
                }
                w.lock.unlock();
                if (fd >= 0) return;
            }
            std.Io.sleep(w.io, .fromMilliseconds(10), .awake) catch {};
        }
    }
    fn bump(w: *Watch) void {
        w.last_progress.store(nowNs(w.io), .release);
    }
    fn hand(w: *Watch, fd: i32) void {
        w.fd.store(fd, .release);
        w.handled.store(true, .release);
        w.bump();
    }
    /// The socket is about to close: forget it first.
    fn unhand(w: *Watch) void {
        while (!w.lock.tryLock()) std.atomic.spinLoopHint();
        w.fd.store(-1, .release);
        w.lock.unlock();
    }
    fn stop(w: *Watch) void {
        w.done.store(true, .release);
        if (w.th) |t| t.join();
        w.th = null;
    }
    fn mapErr(w: *Watch, e: anyerror) anyerror {
        return if (w.fired.load(.acquire)) error.Stalled else e;
    }
};

fn fdOfReq(req: *const std.http.Client.Request) ?i32 {
    const conn = req.connection orelse return null;
    return @import("../sys/pc.zig").fdOf(conn.stream_reader.stream.socket.handle);
}

fn hostStr(uri: std.Uri, buf: []u8) []const u8 {
    const h = uri.host orelse return "?";
    return h.toRaw(buf) catch "?";
}

fn failTimedOut(uri: std.Uri, secs: u64, what: []const u8, is_tls: bool) anyerror {
    var buf: [256]u8 = undefined;
    const host = hostStr(uri, &buf);
    diag.set("{s}: {s} timed out after {d}s", .{ host, what, secs });
    return if (is_tls) error.TlsTimedOut else error.ConnectTimedOut;
}

const Sel = union(enum) { req: anyerror!std.http.Client.Request, tick: anyerror!void };

fn sleepFn(io: std.Io, ms: i64) anyerror!void {
    try io.sleep(.fromMilliseconds(ms), .awake);
}

fn requestFn(c: *Client, uri: std.Uri, extra: []const std.http.Header, auth: std.http.Client.Request.Headers.Value) anyerror!std.http.Client.Request {
    return c.http.request(.GET, uri, .{
        .redirect_behavior = .unhandled,
        .keep_alive = false,
        .headers = .{ .user_agent = .{ .override = c.o.user_agent }, .accept_encoding = .omit, .authorization = auth },
        .extra_headers = extra,
    });
}

/// `http.request` (DNS+TCP connect, then for https the TLS handshake) bounded.
/// One timer covers the whole leg: probing TCP first would open (and waste) a
/// second connection per hop. On expiry the request task is cancelled (std
/// Threaded interrupts its blocking syscalls with SIGIO) and drained with
/// `sel.cancel()`, not `cancelDiscard()`: a task that finished just as the
/// timer fired returns a live Request owning a pooled Connection, and only
/// draining it lets us deinit that Request (release/destroy the connection).
/// The timeout names TLS for https (connect is the first sub-leg of the same
/// request and is bounded by the same total) and connect for plain http.
fn boundedRequest(c: *Client, io: std.Io, uri: std.Uri, extra: []const std.http.Header, auth: std.http.Client.Request.Headers.Value) !std.http.Client.Request {
    const is_tls = std.ascii.eqlIgnoreCase(uri.scheme, "https");
    const conn_secs = if (c.o.connect_s != 0) c.o.connect_s else c.o.stall_s;
    const tls_secs = if (c.o.tls_s != 0) c.o.tls_s else c.o.stall_s;
    // Sequenced bound: connect gets conn_secs, then TLS gets tls_secs more. One
    // timer of conn+tls would name a slow connect as a TLS timeout; two sequential
    // selects would need a preconnected socket. The total bound is what matters.
    const secs = if (is_tls) conn_secs +| tls_secs else conn_secs;
    var buf: [2]Sel = undefined;
    var sel = std.Io.Select(Sel).init(io, &buf);
    sel.async(.tick, sleepFn, .{ io, @as(i64, @intCast(secs * 1000)) });
    sel.async(.req, requestFn, .{ c, uri, extra, auth });
    switch (sel.await() catch return error.Canceled) {
        .req => |r| {
            sel.cancelDiscard();
            return r;
        },
        .tick => {
            // Drain the request task; a just-finished task's Request must be deinited.
            while (sel.cancel()) |res| switch (res) {
                .req => |r| if (r) |req| {
                    var q = req;
                    q.deinit();
                } else |_| {},
                .tick => {},
            };
            return failTimedOut(uri, secs, if (is_tls) "TLS handshake" else "connect", is_tls);
        },
    }
}

/// send/head failure: if the watchdog fired, the host accepted and never answered --
/// report it as the connect-phase timeout (retryable), with the host named.
fn headErr(c: *Client, uri: std.Uri, watch: *Watch, e: anyerror) anyerror {
    if (watch.fired.load(.acquire)) return failTimedOut(uri, c.o.stall_s, "connect", false);
    return e;
}

fn hfHost(uri: std.Uri) bool {
    const h = uri.host orelse return false;
    var buf: [256]u8 = undefined;
    const s = h.toRaw(&buf) catch return false;
    return std.ascii.eqlIgnoreCase(s, "huggingface.co");
}

/// GET with redirects; `range_from` > 0 asks for the rest from there. The caller deinits req.
/// Connect/TLS are bounded in `boundedRequest`; the body via the caller bump() + watchdog.
fn open(c: *Client, arena: std.mem.Allocator, url: []const u8, range_from: u64, out: *Resp, watch: *Watch) !void {
    var cur = url;
    var hops: usize = 0;
    while (true) : (hops += 1) {
        const uri = std.Uri.parse(cur) catch return error.BadUrl;
        if (!std.mem.eql(u8, uri.scheme, "http") and !std.mem.eql(u8, uri.scheme, "https")) return error.UnsupportedScheme;
        var hb: [2][]const u8 = undefined;
        var extra: [2]std.http.Header = undefined;
        var n: usize = 0;
        if (range_from > 0) {
            hb[0] = try std.fmt.allocPrint(arena, "bytes={d}-", .{range_from});
            extra[n] = .{ .name = "Range", .value = hb[0] };
            n += 1;
        }
        const auth: std.http.Client.Request.Headers.Value = if (c.o.token != null and hfHost(uri)) .{ .override = try std.fmt.allocPrint(arena, "Bearer {s}", .{c.o.token.?}) } else .omit;
        const req = boundedRequest(c, c.http.io, uri, extra[0..n], auth) catch |e| return watch.mapErr(e);
        if (fdOfReq(&req)) |fd| watch.hand(fd);
        out.req = req;
        errdefer out.req.deinit();
        errdefer watch.unhand(); // runs first: the watchdog lets go before the close
        // backstop only, well after the watchdog: a timed-out recv is EAGAIN, which std's
        // debug Io treats as a programmer bug (panic), and at stall_s it races the watchdog
        setTimeout(&out.req, c.o.stall_s * 2 + 5);
        out.req.sendBodiless() catch |e| return headErr(c, uri, watch, e);
        out.resp = out.req.receiveHead(&.{}) catch |e| return headErr(c, uri, watch, e);
        out.status = @backingInt(out.resp.head.status);
        if (out.status >= 300 and out.status < 400) if (out.resp.head.location) |loc| {
            if (hops >= c.o.max_redirects) return error.TooManyRedirects;
            cur = try join(arena, cur, loc);
            watch.unhand();
            out.req.deinit();
            continue;
        };
        return;
    }
}

/// A redirect's Location against the URL it came from.
pub fn join(arena: std.mem.Allocator, base: []const u8, loc: []const u8) ![]const u8 {
    if (std.mem.startsWith(u8, loc, "http://") or std.mem.startsWith(u8, loc, "https://")) return arena.dupe(u8, loc);
    const after = (std.mem.indexOf(u8, base, "://") orelse return error.BadUrl) + 3;
    if (std.mem.startsWith(u8, loc, "//")) return std.fmt.allocPrint(arena, "{s}{s}", .{ base[0 .. after - 2], loc });
    const root_end = std.mem.indexOfScalarPos(u8, base, after, '/') orelse base.len;
    if (std.mem.startsWith(u8, loc, "/")) return std.fmt.allocPrint(arena, "{s}{s}", .{ base[0..root_end], loc });
    const path = std.mem.sliceTo(base, '?');
    const i = std.mem.lastIndexOfScalar(u8, path, '/') orelse return error.BadUrl;
    if (i < root_end) return std.fmt.allocPrint(arena, "{s}/{s}", .{ base[0..root_end], loc });
    return std.fmt.allocPrint(arena, "{s}{s}", .{ path[0 .. i + 1], loc });
}

/// A small file whole (manifest, signature, variants); null on 404.
pub fn small(c: *Client, arena: std.mem.Allocator, url: []const u8, max: usize) !?[]u8 {
    const io = c.http.io;
    var watch = Watch.init(io, c.o.stall_s);
    try watch.startTh();
    defer watch.stop();
    var r: Resp = undefined;
    try open(c, arena, url, 0, &r, &watch);
    defer r.req.deinit();
    defer watch.stop(); // runs first: no shutdown on the closed fd
    if (r.status == 404) return null;
    if (r.status != 200) return httpFail(url, r.status);
    var tb: [64]u8 = undefined;
    const rd = r.resp.reader(&tb);
    var body: std.ArrayList(u8) = .empty;
    while (true) {
        try body.ensureUnusedCapacity(arena, 16 << 10);
        const room = body.unusedCapacitySlice();
        const n = rd.readSliceShort(room) catch |e| return watch.mapErr(r.resp.bodyErr() orelse e);
        if (n == 0) break;
        watch.bump();
        body.items.len += n;
        if (body.items.len > max) return error.TooLarge;
    }
    return body.items;
}

/// 4xx (but 408 and 429) is the request's fault: HttpStatus, not worth a retry. 5xx, 408 and
/// 429 are the server's: HttpBusy.
fn httpFail(url: []const u8, status: u16) error{ HttpStatus, HttpBusy } {
    diag.set("{s}: HTTP {d}", .{ url, status });
    return if (status >= 500 or status == 408 or status == 429) error.HttpBusy else error.HttpStatus;
}

fn setTimeout(req: *std.http.Client.Request, stall_s: u64) void {
    const conn = req.connection orelse return;
    const fd = conn.stream_reader.stream.socket.handle;
    var tv: std.c.timeval = .{ .sec = @intCast(stall_s), .usec = 0 };
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv, @sizeOf(std.c.timeval));
}

/// Bytes of a part file that are already there; they are hashed into `sha`.
pub fn hashPrefix(io: std.Io, f: std.Io.File, n: u64, sha: *Sha256, buf: []u8) !void {
    var off: u64 = 0;
    while (off < n) {
        const want: usize = @intCast(@min(buf.len, n - off));
        if (try f.readPositionalAll(io, buf[0..want], off) != want) return error.ShortRead;
        sha.update(buf[0..want]);
        off += want;
    }
}

/// Continue `f` (holding `have` bytes, already in `sha`) up to `total` bytes from `url`.
/// `done` grows by each chunk written (and shrinks if the server restarts from zero).
pub fn resumeInto(c: *Client, arena: std.mem.Allocator, io: std.Io, url: []const u8, f: std.Io.File, have_in: u64, total: u64, sha: *Sha256, done: *std.atomic.Value(u64), buf: []u8) !void {
    var have = have_in;
    if (have >= total) return;
    var watch = Watch.init(io, c.o.stall_s);
    try watch.startTh();
    defer watch.stop();
    var r: Resp = undefined;
    try open(c, arena, url, have, &r, &watch);
    defer r.req.deinit();
    defer watch.stop(); // runs first: no shutdown on the closed fd
    switch (r.status) {
        206 => if (contentRangeStart(r.resp.head) != have) return error.BadRange,
        200 => if (have > 0) { // no ranges here: start over
            _ = done.fetchSub(have, .monotonic);
            have = 0;
            sha.* = .init(.{});
        },
        else => return httpFail(url, r.status),
    }
    try f.setLength(io, have);
    var tb: [64]u8 = undefined;
    const rd = r.resp.reader(&tb);
    while (have < total) {
        const want: usize = @intCast(@min(buf.len, @max(c.o.read_chunk, 1), total - have));
        const n = rd.readSliceShort(buf[0..want]) catch |e| return watch.mapErr(r.resp.bodyErr() orelse e);
        if (n == 0) return error.ShortBody; // the connection ended early: resumable
        watch.bump();
        try f.writePositionalAll(io, buf[0..n], have);
        sha.update(buf[0..n]);
        have += n;
        _ = done.fetchAdd(n, .monotonic);
    }
}

fn contentRangeStart(h: std.http.Client.Response.Head) ?u64 {
    var it = h.iterateHeaders();
    while (it.next()) |x| {
        if (!std.ascii.eqlIgnoreCase(x.name, "content-range")) continue;
        const v = std.mem.trim(u8, x.value, " ");
        if (!std.mem.startsWith(u8, v, "bytes ")) return null;
        const dash = std.mem.indexOfScalar(u8, v, '-') orelse return null;
        return std.fmt.parseInt(u64, v[6..dash], 10) catch null;
    }
    return null;
}

test "the token goes to huggingface.co only" {
    try std.testing.expect(hfHost(try std.Uri.parse("https://huggingface.co/o/n/resolve/main/x")));
    try std.testing.expect(hfHost(try std.Uri.parse("https://HuggingFace.co/x")));
    for ([_][]const u8{ "https://cdn-lfs.huggingface.co/x", "https://cas-bridge.xethub.hf.co/x", "https://huggingface.co.evil.com/x", "http://127.0.0.1:1/x" }) |u|
        try std.testing.expect(!hfHost(try std.Uri.parse(u)));
}

test "redirect locations resolve against the URL" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const b = "https://huggingface.co/o/r/resolve/main/shards/ab";
    try std.testing.expectEqualStrings("https://cdn.x/y", try join(a, b, "https://cdn.x/y"));
    try std.testing.expectEqualStrings("https://huggingface.co/api/x", try join(a, b, "/api/x"));
    try std.testing.expectEqualStrings("https://huggingface.co/o/r/resolve/main/shards/cd", try join(a, b, "cd"));
    try std.testing.expectEqualStrings("https://cdn.y/z", try join(a, b, "//cdn.y/z"));
}
