//! HTTP GET for the web tools: http(s) only, no private or Tailscale addresses (zn's own
//! API is key-less there), every redirect hop checked, a size cap and a deadline.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const net = std.Io.net;

pub const Options = struct {
    /// A generic client name: never anyone's identity.
    user_agent: []const u8 = "Mozilla/5.0 (compatible; zinc-tools/1.0)",
    timeout_ms: u64 = 15_000,
    /// Give up on a host that sends no first byte within this (0: only timeout_ms applies).
    first_byte_ms: u64 = 0,
    max_bytes: usize = 4 << 20,
    max_redirects: usize = 5,
    // web_search's keyless engines, in the order chain.zig asks them
    search_url: []const u8 = "https://html.duckduckgo.com/html/?q=",
    lite_url: []const u8 = "https://lite.duckduckgo.com/lite/?q=",
    public_list_url: []const u8 = "https://searx.space/data/instances.json",
    wiki_url: []const u8 = "https://en.wikipedia.org/w/api.php?action=opensearch&limit=5&namespace=0&format=json&search=",
    /// Tests: their own pacer, and no gaps.
    pacer: ?*@import("pacer.zig").Pacer = null,
    pace_ms: ?u64 = null,
    /// Tests: let the fake server on loopback through.
    allow_private: bool = false,
    /// Tests: false skips the check by name (a DNS answer that changed after it).
    name_check: bool = true,
    accept: []const u8 = "text/html,application/xhtml+xml,application/pdf,text/plain;q=0.9,*/*;q=0.5",
    /// A search backend's own headers (an API key: never sent on a redirect, see engines.zig).
    headers: []const std.http.Header = &.{},
    /// POST this JSON body instead of a GET.
    post: ?[]const u8 = null,
};

pub const Page = struct {
    status: u16,
    content_type: []const u8,
    body: []const u8,
    url: []const u8, // after redirects
    cut: bool = false, // body reached max_bytes
    /// Milliseconds until the response head arrived (first byte of this page).
    first_byte_ms: u64 = 0,
};

/// Fetch `url` within the deadline; allocations from `arena`. When first_byte_ms is set,
/// a host with no first byte by then is cancelled (error.FirstByteTimeout) so the caller
/// can retry elsewhere at once, instead of waiting out the whole deadline.
pub fn get(arena: std.mem.Allocator, io: std.Io, url: []const u8, o: Options) !Page {
    return getFlag(arena, io, url, o, null);
}

/// As `get`, plus an external abandon flag: when set, the fetch is cancelled
/// at once (error.Canceled) instead of waiting out the deadline. The search
/// race needs this because Io.Group cancellation cannot interrupt a blocking
/// fetch on another thread promptly: a flag polled beside the wait can. A
/// cancelled future is NOT awaited (await would wait out the worker and
/// re-raise its error, masking ours); the caller (the search race) joins its
/// own threads, and the worker's arena outlives it there.
///
/// A failed sleep means this task was cancelled: the worker is cancelled and
/// Canceled returned at once. (Breaking out and awaiting instead would wait
/// out the still-running worker to its own deadline.) await() runs only
/// once the worker has finished, so it returns at once.
pub fn getFlag(arena: std.mem.Allocator, io: std.Io, url: []const u8, o: Options, abandoned: ?*std.atomic.Value(bool)) !Page {
    var done: std.atomic.Value(bool) = .init(false);
    var head_at: std.atomic.Value(i64) = .init(-1);
    var fut = io.concurrent(worker, .{ arena, io, url, o, &done, &head_at }) catch return fetch(arena, io, url, o, null);
    // the clock, not a count of 5 ms sleeps: Windows sleeps in ~15.6 ms ticks (3x every deadline)
    const t0 = nowMs();
    var waited: u64 = 0;
    while (!done.load(.acquire)) : (waited = nowMs() - t0) {
        if (abandoned) |ab| if (ab.load(.acquire)) {
            _ = fut.cancel(io) catch {};
            return error.Canceled;
        };
        if (o.first_byte_ms > 0 and head_at.load(.acquire) < 0 and waited >= o.first_byte_ms) {
            _ = fut.cancel(io) catch {};
            return error.FirstByteTimeout;
        }
        if (waited >= o.timeout_ms) {
            _ = fut.cancel(io) catch {};
            return error.Timeout;
        }
        std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {
            _ = fut.cancel(io) catch {};
            return error.Canceled;
        };
        // No io.checkCancel here: the caller's own cancellation reaches this
        // task as a Group cancel, handled by abandoning above. (Spinning on
        // checkCancel only re-raised Canceled from an unrelated stale cancel
        // — the search race's Group.)
    }
    return fut.await(io);
}

fn worker(arena: std.mem.Allocator, io: std.Io, url: []const u8, o: Options, done: *std.atomic.Value(bool), head_at: *std.atomic.Value(i64)) anyerror!Page {
    defer done.store(true, .release);
    return fetch(arena, io, url, o, head_at);
}

fn nowMs() u64 {
    var ts: @import("../sys/pc.zig").c.timespec = undefined;
    _ = @import("../sys/pc.zig").c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1000 + @as(u64, @intCast(ts.nsec)) / 1_000_000;
}

fn fetch(arena: std.mem.Allocator, io: std.Io, url: []const u8, o: Options, head_at: ?*std.atomic.Value(i64)) !Page {
    var client: std.http.Client = .{ .allocator = arena, .io = io };
    defer client.deinit();
    const t0 = nowMs();
    var cur: []const u8 = url;
    var hops: usize = 0;
    while (true) : (hops += 1) {
        const uri = std.Uri.parse(cur) catch return error.BadUrl;
        if (!std.mem.eql(u8, uri.scheme, "http") and !std.mem.eql(u8, uri.scheme, "https")) return error.UnsupportedScheme;
        const host = try (uri.host orelse return error.BadUrl).toRawMaybeAlloc(arena);
        if (!o.allow_private and o.name_check) try checkHost(io, host);
        var extra: [8]std.http.Header = undefined;
        extra[0] = .{ .name = "Accept", .value = o.accept };
        const nh = 1 + @min(o.headers.len, extra.len - 1);
        @memcpy(extra[1..nh], o.headers[0 .. nh - 1]);
        var req = try client.request(if (o.post != null) .POST else .GET, uri, .{
            .redirect_behavior = .unhandled,
            .keep_alive = false,
            .headers = .{ .user_agent = .{ .override = o.user_agent }, .accept_encoding = .{ .override = "gzip, deflate" }, .content_type = if (o.post != null) .{ .override = "application/json" } else .default },
            .extra_headers = extra[0..nh],
        });
        defer req.deinit();
        // the address connected to: the name was resolved again (DNS rebinding)
        if (!o.allow_private) try checkPeer(@import("../sys/pc.zig").fdOf(req.connection.?.stream_reader.stream.socket.handle));
        if (o.post) |b| try req.sendBodyComplete(try arena.dupe(u8, b)) else try req.sendBodiless();
        var resp = try req.receiveHead(&.{});
        if (head_at) |h| if (h.load(.acquire) < 0) h.store(@intCast(nowMs() - t0), .release);
        const status: u16 = @backingInt(resp.head.status);
        if (status >= 300 and status < 400) if (resp.head.location) |loc| {
            if (hops >= o.max_redirects) return error.TooManyRedirects;
            cur = try join(arena, cur, uri, loc);
            continue;
        };
        const ctype = try arena.dupe(u8, resp.head.content_type orelse "");
        var transfer: [64]u8 = undefined;
        var dec: std.http.Decompress = undefined;
        const zbuf = try arena.alloc(u8, std.compress.flate.max_window_len);
        const r = resp.readerDecompressing(&transfer, &dec, zbuf);
        var body: std.ArrayList(u8) = .empty;
        var cut = false;
        while (true) {
            if (body.items.len >= o.max_bytes) {
                cut = true;
                break;
            }
            try body.ensureUnusedCapacity(arena, 16 * 1024);
            const room = body.unusedCapacitySlice();
            const n = r.readSliceShort(room[0..@min(room.len, o.max_bytes - body.items.len)]) catch return resp.bodyErr() orelse error.ReadFailed;
            if (n == 0) break;
            body.items.len += n;
        }
        return .{ .status = status, .content_type = ctype, .body = body.items, .url = cur, .cut = cut, .first_byte_ms = nowMs() - t0 };
    }
}

/// A redirect's Location against the URL it came from.
fn join(arena: std.mem.Allocator, base: []const u8, uri: std.Uri, loc: []const u8) ![]const u8 {
    if (std.mem.startsWith(u8, loc, "http://") or std.mem.startsWith(u8, loc, "https://")) return arena.dupe(u8, loc);
    if (std.mem.startsWith(u8, loc, "//")) return std.fmt.allocPrint(arena, "{s}:{s}", .{ uri.scheme, loc });
    const after = (std.mem.indexOf(u8, base, "://") orelse return error.BadUrl) + 3;
    const root_end = std.mem.indexOfScalarPos(u8, base, after, '/') orelse base.len;
    if (std.mem.startsWith(u8, loc, "/")) return std.fmt.allocPrint(arena, "{s}{s}", .{ base[0..root_end], loc });
    const path = std.mem.sliceTo(base, '?');
    const dir = if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| (if (i >= root_end) path[0 .. i + 1] else "") else "";
    if (dir.len == 0) return std.fmt.allocPrint(arena, "{s}/{s}", .{ base[0..root_end], loc });
    return std.fmt.allocPrint(arena, "{s}{s}", .{ dir, loc });
}

/// Refuse hosts that resolve to loopback, private, link-local, CGNAT/Tailscale addresses.
pub fn checkHost(io: std.Io, host: []const u8) !void {
    const h = std.mem.trim(u8, host, "[]");
    if (net.IpAddress.parse(h, 0)) |ip| return checkIp(ip) else |_| {}
    const name = net.HostName.init(h) catch return error.BadUrl;
    var buf: [32]net.HostName.LookupResult = undefined;
    var q: std.Io.Queue(net.HostName.LookupResult) = .init(&buf);
    try name.lookup(io, &q, .{ .port = 443 });
    var any = false;
    while (q.getOneUncancelable(io)) |r| switch (r) {
        .address => |ip| {
            any = true;
            try checkIp(ip);
        },
        else => {},
    } else |_| {}
    if (!any) return error.UnknownHostName;
}

/// The connected socket's peer, by the same rules (fails closed).
fn checkPeer(fd: libc.fd_t) !void {
    var ss: libc.sockaddr.storage = undefined;
    var len: libc.socklen_t = @sizeOf(libc.sockaddr.storage);
    if (libc.getpeername(fd, @ptrCast(&ss), &len) != 0) return error.PrivateAddress;
    const fam = @as(*const libc.sockaddr, @ptrCast(&ss)).family;
    if (fam == libc.AF.INET) return check4(@bitCast(@as(*const libc.sockaddr.in, @ptrCast(&ss)).addr));
    if (fam == libc.AF.INET6) return checkIp(.{ .ip6 = .{ .port = 0, .bytes = @as(*const libc.sockaddr.in6, @ptrCast(&ss)).addr } });
    return error.PrivateAddress;
}

pub fn checkIp(ip: net.IpAddress) !void {
    switch (ip) {
        .ip4 => |a| return check4(a.bytes),
        .ip6 => |a| {
            const b = a.bytes;
            if (std.mem.allEqual(u8, b[0..10], 0) and b[10] == 0xff and b[11] == 0xff) return check4(b[12..16].*);
            if (b[0] == 0x20 and b[1] == 0x02) return check4(b[2..6].*); // 2002::/16 (6to4: embedded v4)
            if (b[0] == 0x20 and b[1] == 0x01 and b[2] == 0 and b[3] == 0) return error.PrivateAddress; // 2001::/32 (Teredo)
            if (b[0] == 0x20 and b[1] == 0x01 and b[2] == 0x0d and b[3] == 0xb8) return error.PrivateAddress; // 2001:db8::/32 (documentation)
            if (b[0] == 0 and b[1] == 0x64 and b[2] == 0xff and b[3] == 0x9b and b[4] == 0 and b[5] == 1) return error.PrivateAddress; // 64:ff9b:1::/48 (local NAT64)
            if (std.mem.allEqual(u8, b[0..12], 0)) return error.PrivateAddress; // ::/96: ::, ::1, ::a.b.c.d
            if (std.mem.eql(u8, b[0..12], &[12]u8{ 0, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0 })) return error.PrivateAddress; // 64:ff9b::/96 (NAT64)
            if ((b[0] & 0xfe) == 0xfc) return error.PrivateAddress; // fc00::/7 (Tailscale's fd7a::/48 too)
            if (b[0] == 0xfe and (b[1] & 0xc0) == 0x80) return error.PrivateAddress; // fe80::/10
            if (b[0] == 0xff) return error.PrivateAddress;
        },
    }
}

fn check4(b: [4]u8) !void {
    const bad = b[0] == 0 or b[0] == 10 or b[0] == 127 or b[0] >= 224 or
        (b[0] == 169 and b[1] == 254) or (b[0] == 172 and (b[1] & 0xf0) == 16) or
        (b[0] == 192 and b[1] == 168) or (b[0] == 100 and (b[1] & 0xc0) == 64) or
        (b[0] == 198 and (b[1] & 0xfe) == 18) or (b[0] == 192 and b[1] == 0 and b[2] == 0) or
        (b[0] == 192 and b[1] == 0 and b[2] == 2) or (b[0] == 198 and b[1] == 51 and b[2] == 100) or
        (b[0] == 203 and b[1] == 0 and b[2] == 113); // TEST-NET-1/2/3 (documentation)
    if (bad) return error.PrivateAddress;
}

test "private, loopback and Tailscale addresses are refused" {
    const io = std.testing.io;
    for ([_][]const u8{ "127.0.0.1", "10.1.2.3", "192.168.0.1", "172.20.0.1", "100.100.1.1", "169.254.1.1", "::1", "fd7a:115c:a1e0::1", "fe80::1", "::ffff:127.0.0.1", "0.0.0.0", "198.18.0.1", "198.19.255.1", "192.0.0.8", "64:ff9b::a00:1", "::10.0.0.1", "::8.8.8.8", "2002:7f00:1::1", "2001:0:5ef5:79fd::1", "2001:db8::1", "64:ff9b:1::a00:1", "192.0.2.1", "198.51.100.1", "203.0.113.1" }) |h|
        try std.testing.expectError(error.PrivateAddress, checkHost(io, h));
    try checkHost(io, "93.184.215.14");
    try checkHost(io, "2606:4700::1111");
    try std.testing.expectError(error.PrivateAddress, checkHost(io, "localhost"));
}

test "redirect locations resolve against the page" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const base = "https://ex.com/a/b.html?x=1";
    const u = try std.Uri.parse(base);
    try std.testing.expectEqualStrings("https://ex.com/c", try join(a, base, u, "/c"));
    try std.testing.expectEqualStrings("https://ex.com/a/d", try join(a, base, u, "d"));
    try std.testing.expectEqualStrings("https://o.org/", try join(a, base, u, "//o.org/"));
    try std.testing.expectEqualStrings("http://z/", try join(a, base, u, "http://z/"));
    try std.testing.expectEqualStrings("https://ex.com/d", try join(a, "https://ex.com", try std.Uri.parse("https://ex.com"), "d"));
}

test {
    _ = @import("web_test.zig");
}
