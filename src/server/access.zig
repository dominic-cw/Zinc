//! Who may use the server (docs/29). Loopback peers need no key. Tailscale peers need none
//! to chat (/v1 chat routes, /v1/models, /health, the UI's files) and the key for the rest
//! (owner, 2026-12-11). Any other peer, and any request a proxy forwarded, needs the key.
//! Host/Origin are checked for keyless peers (a DNS-rebinding guard for browsers); MCP
//! edits and restarts need the key from every peer.
const std = @import("std");
const builtin = @import("builtin");
const libc = @import("../sys/pc.zig").c;

pub const Peer = enum { loopback, tailscale, other };
/// no_key: a route that needs the key while none is set.
pub const Verdict = enum { ok, forbidden, unauthorized, no_key };

pub fn classify4(a: [4]u8) Peer {
    if (a[0] == 127) return .loopback;
    if (a[0] == 100 and a[1] & 0xc0 == 64) return .tailscale; // 100.64.0.0/10
    return .other;
}

pub fn classify6(a: [16]u8) Peer {
    const lo: [16]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
    if (std.mem.eql(u8, &a, &lo)) return .loopback;
    if (std.mem.eql(u8, a[0..12], &[12]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff })) return classify4(a[12..16].*);
    if (std.mem.eql(u8, a[0..6], &[6]u8{ 0xfd, 0x7a, 0x11, 0x5c, 0xa1, 0xe0 })) return .tailscale; // fd7a:115c:a1e0::/48
    return .other;
}

/// The peer of a connected socket; AF_UNIX (tests, local tools) counts as loopback.
pub fn ofFd(fd: libc.fd_t) Peer {
    var ss: libc.sockaddr.storage = undefined;
    var len: libc.socklen_t = @sizeOf(libc.sockaddr.storage);
    if (libc.getpeername(fd, @ptrCast(&ss), &len) != 0) return .other;
    const fam = @as(*const libc.sockaddr, @ptrCast(&ss)).family;
    if (fam == libc.AF.UNIX) return .loopback;
    const p: Peer = if (fam == libc.AF.INET) classify4(@bitCast(@as(*const libc.sockaddr.in, @ptrCast(&ss)).addr)) else if (fam == libc.AF.INET6) classify6(@as(*const libc.sockaddr.in6, @ptrCast(&ss)).addr) else .other;
    return if (p == .tailscale) viaTailscale(p, localIsTailscale(fd)) else p;
}

/// A 100.64/10 source is a Tailscale peer only when it reached this machine's Tailscale
/// address: the range is also carrier-grade NAT and some cloud networks.
pub fn viaTailscale(p: Peer, local_ts: bool) Peer {
    return if (p == .tailscale and !local_ts) .other else p;
}

fn localIsTailscale(fd: libc.fd_t) bool {
    var ss: libc.sockaddr.storage = undefined;
    var len: libc.socklen_t = @sizeOf(libc.sockaddr.storage);
    if (libc.getsockname(fd, @ptrCast(&ss), &len) != 0) return false;
    const fam = @as(*const libc.sockaddr, @ptrCast(&ss)).family;
    if (fam == libc.AF.INET6) {
        const a = @as(*const libc.sockaddr.in6, @ptrCast(&ss)).addr;
        if (!std.mem.eql(u8, a[0..12], &[12]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff })) return classify6(a) == .tailscale;
        return std.meta.eql(tailscaleAddr(), a[12..16].*);
    }
    if (fam != libc.AF.INET) return false;
    const a: [4]u8 = @bitCast(@as(*const libc.sockaddr.in, @ptrCast(&ss)).addr);
    return std.meta.eql(tailscaleAddr(), a);
}

/// The access decision for one request from `peer` (only its request line and headers
/// are read: connection() decides before the body arrives).
pub fn check(key: ?[]const u8, peer_in: Peer, req: []const u8) Verdict {
    const peer = effective(peer_in, req);
    if (keyRoute(req) or (peer == .tailscale and !tailnetFree(req))) {
        if (peer != .other and !hostsOk(peer, req)) return .forbidden;
        const k = key orelse return .no_key;
        return if (hasKey(k, req)) .ok else .unauthorized;
    }
    if (peer != .other) return if (hostsOk(peer, req)) .ok else .forbidden;
    const k = key orelse return .forbidden; // no key set: only local and Tailscale peers
    return if (hasKey(k, req)) .ok else .unauthorized;
}

/// Who sent a request, for routes that decide more (settings_api: bind changes, MCP view).
pub const Caller = struct { peer: Peer = .other, keyed: bool = false };

pub fn caller(key: ?[]const u8, peer: Peer, req: []const u8) Caller {
    return .{ .peer = effective(peer, req), .keyed = if (key) |k| hasKey(k, req) else false };
}

/// A Tailscale peer without the key chats only: Zinc's own tools (`"zinc_tools": true`,
/// X-Zinc-Tools) and harness mode (X-Zinc-Mode) on /v1 need the key from it.
pub fn toolsVerdict(key: ?[]const u8, peer: Peer, req: []const u8) Verdict {
    const c = caller(key, peer, req);
    if (c.peer != .tailscale or c.keyed) return .ok;
    return if (key == null) .no_key else .unauthorized;
}

/// Headers a proxy adds: the socket is then the proxy's, not the client's, so the request
/// counts as a remote peer's (the key), whatever its address or Host.
const forwarded = [_][]const u8{ "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto", "Forwarded", "X-Real-IP", "Via" };

pub fn effective(peer: Peer, req: []const u8) Peer {
    if (peer == .other) return .other;
    var it = headers(req);
    while (it.next()) |h| for (forwarded) |n| if (std.ascii.eqlIgnoreCase(h.name, n)) return .other;
    return peer;
}

/// PUT /zinc/mcp (it names commands zn runs) and POST /zinc/admin/restart: key always.
pub fn keyRoute(req: []const u8) bool {
    const r = route(req) orelse return false;
    return (std.mem.eql(u8, r.method, "PUT") and std.mem.eql(u8, r.path, "/zinc/mcp")) or
        (std.mem.eql(u8, r.method, "POST") and std.mem.eql(u8, r.path, "/zinc/admin/restart"));
}

/// First path segments the API owns: a GET of anything else is the UI's files.
pub const api_roots = std.StaticStringMap(void).initComptime(.{
    .{"health"}, .{"props"}, .{"slots"}, .{"tokenize"}, .{"v1"}, .{"tools"}, .{"cors-proxy"}, .{"zinc"},
});

test "tailnet: /props is keyless (the web UI chats), admin still needs the key" {
    const host = " HTTP/1.1\r\nHost: 100.64.0.9:8080\r\n\r\n";
    try std.testing.expect(tailnetFree("GET /props" ++ host));
    try std.testing.expect(!tailnetFree("GET /zinc/admin" ++ host));
}

/// What a Tailscale peer may do without the key (owner, 2026-12-11): chat. The /v1 chat
/// routes, /v1/models, /health, /props (so the web UI can chat; it shows only the model
/// folder's name to them) and GET/HEAD of the UI's files. Settings, admin, MCP, files,
/// conversations, the system prompt, setup and the rest need it.
pub fn tailnetFree(req: []const u8) bool {
    const r = route(req) orelse return false;
    const get = std.mem.eql(u8, r.method, "GET");
    if (std.mem.eql(u8, r.method, "POST")) {
        for ([_][]const u8{ "/v1/chat/completions", "/v1/messages", "/v1/responses" }) |p| if (std.mem.eql(u8, r.path, p)) return true;
        return false;
    }
    // /props: the web UI needs it to chat (owner 12-11: a tailnet browser chats without the key too)
    if (get and (std.mem.eql(u8, r.path, "/health") or std.mem.eql(u8, r.path, "/props") or std.mem.eql(u8, r.path, "/v1/models") or std.mem.startsWith(u8, r.path, "/v1/models/"))) return true;
    if (!get and !std.mem.eql(u8, r.method, "HEAD")) return false;
    if (!std.mem.startsWith(u8, r.path, "/")) return false;
    return !api_roots.has(std.mem.sliceTo(std.mem.trimStart(u8, r.path, "/"), '/'));
}

const Route = struct { method: []const u8, path: []const u8 };

fn route(req: []const u8) ?Route {
    const line = req[0 .. std.mem.indexOf(u8, req, "\r\n") orelse req.len];
    var it = std.mem.splitScalar(u8, line, ' ');
    const method = it.next() orelse return null;
    const target = it.next() orelse return null;
    return .{ .method = method, .path = target[0 .. std.mem.indexOfScalar(u8, target, '?') orelse target.len] };
}

/// `localhost`, `127.0.0.1`, `[::1]`, this machine's Tailscale address, and for Tailscale
/// peers its MagicDNS name (full, or the first label). An optional `:port` (1-65535).
pub fn hostOk(peer: Peer, val: []const u8) bool {
    var host = val;
    if (std.mem.lastIndexOfScalar(u8, val, ':')) |c| if (!std.mem.endsWith(u8, val, "]")) {
        host = val[0..c];
        const p = val[c + 1 ..];
        if (p.len == 0 or p.len > 5) return false;
        for (p) |ch| if (!std.ascii.isDigit(ch)) return false;
        const n = std.fmt.parseInt(u32, p, 10) catch return false;
        if (n < 1 or n > 65535) return false;
    };
    if (std.ascii.eqlIgnoreCase(host, "localhost") or std.mem.eql(u8, host, "127.0.0.1") or std.mem.eql(u8, host, "[::1]")) return true;
    if (parse4(host)) |a| return if (ownAddr()) |o| std.meta.eql(a, o) else false;
    return peer == .tailscale and ownName(host);
}

/// This machine's MagicDNS name, no trailing dot ("box.tail1234.ts.net"): set once at start
/// by learnName, before any connection; "" when tailscaled could not say.
pub var own_name: []const u8 = "";
/// Tests: this machine's Tailscale address (null: from its interfaces, tailscaleAddr).
pub var test_addr: ?[4]u8 = null;

fn ownAddr() ?[4]u8 {
    return test_addr orelse tailscaleAddr();
}

fn ownName(host: []const u8) bool {
    if (own_name.len == 0) return false;
    const h = if (std.mem.endsWith(u8, host, ".")) host[0 .. host.len - 1] else host;
    return std.ascii.eqlIgnoreCase(h, own_name) or std.ascii.eqlIgnoreCase(h, std.mem.sliceTo(own_name, '.'));
}

var own_name_buf: [253]u8 = undefined;

/// Ask tailscaled (its LocalAPI socket) for this machine's MagicDNS name, once at start.
/// On any failure own_name stays "": then only the 100.x address passes the Host check.
pub fn learnName() void {
    if (comptime builtin.os.tag != .windows) {
        var buf: [64 << 10]u8 = undefined;
        const body = localApiStatus(&buf) orelse return;
        own_name = selfName(body, &own_name_buf) orelse return;
    }
}

/// `Self.DNSName` of a LocalAPI /status body, without the trailing dot, copied to `out`.
fn selfName(body: []const u8, out: []u8) ?[]const u8 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), body, .{}) catch return null;
    if (v != .object) return null;
    const s = v.object.get("Self") orelse return null;
    if (s != .object) return null;
    const d = s.object.get("DNSName") orelse return null;
    if (d != .string) return null;
    const name = std.mem.trimEnd(u8, d.string, ".");
    if (name.len == 0 or name.len > out.len) return null;
    for (name) |ch| if (!std.ascii.isAlphanumeric(ch) and ch != '-' and ch != '.') return null;
    @memcpy(out[0..name.len], name);
    return out[0..name.len];
}

/// GET /localapi/v0/status over tailscaled's socket (Linux, or tailscaled on macOS); the
/// body, or null. Two-second timeouts: a stuck daemon must not hold up the start.
fn localApiStatus(buf: []u8) ?[]const u8 {
    const c = std.c;
    for ([_][]const u8{ "/var/run/tailscale/tailscaled.sock", "/var/run/tailscaled.socket" }) |path| {
        const fd = c.socket(c.AF.UNIX, c.SOCK.STREAM, 0);
        if (fd < 0) return null;
        defer _ = c.close(fd);
        const tv: c.timeval = .{ .sec = 2, .usec = 0 };
        _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.RCVTIMEO, std.mem.asBytes(&tv), @sizeOf(c.timeval));
        _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.SNDTIMEO, std.mem.asBytes(&tv), @sizeOf(c.timeval));
        var sa: c.sockaddr.un = .{ .path = @splat(0) };
        @memcpy(sa.path[0..path.len], path);
        if (c.connect(fd, @ptrCast(&sa), @sizeOf(c.sockaddr.un)) != 0) continue;
        const req = "GET /localapi/v0/status?peers=false HTTP/1.0\r\nHost: local-tailscaled.sock\r\n\r\n";
        if (c.write(fd, req, req.len) != req.len) return null;
        var n: usize = 0;
        while (n < buf.len) {
            const r = c.read(fd, buf[n..].ptr, buf.len - n);
            if (r <= 0) break;
            n += @intCast(r);
        }
        const got = buf[0..n];
        if (!std.mem.startsWith(u8, got, "HTTP/1.0 200") and !std.mem.startsWith(u8, got, "HTTP/1.1 200")) return null;
        const at = std.mem.indexOf(u8, got, "\r\n\r\n") orelse return null;
        return got[at + 4 ..];
    }
    return null;
}

/// localhost, 127.0.0.1 or [::1], any port.
fn loopName(v: []const u8) bool {
    const h = if (std.mem.lastIndexOfScalar(u8, v, ':')) |c| (if (std.mem.endsWith(u8, v, "]")) v else v[0..c]) else v;
    return std.ascii.eqlIgnoreCase(h, "localhost") or std.mem.eql(u8, h, "127.0.0.1") or std.mem.eql(u8, h, "[::1]");
}

fn hostsOk(peer: Peer, req: []const u8) bool {
    var hosts: usize = 0;
    var origins: usize = 0;
    var host: []const u8 = "";
    var origin: ?[]const u8 = null;
    var it = headers(req);
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "Host")) {
            hosts += 1;
            host = h.val;
            if (!hostOk(peer, h.val)) return false;
        } else if (std.ascii.eqlIgnoreCase(h.name, "Origin")) {
            origins += 1;
            const rest = if (std.mem.startsWith(u8, h.val, "http://")) h.val[7..] else if (std.mem.startsWith(u8, h.val, "https://")) h.val[8..] else return false;
            origin = rest;
        }
    }
    // a page of this origin (or loopback to loopback): any *.ts.net (anyone's Funnel
    // site) could otherwise POST here (simple requests need no preflight)
    if (origin) |o| if (!std.ascii.eqlIgnoreCase(o, host) and !(loopName(o) and loopName(host))) return false;
    return hosts == 1 and origins <= 1;
}

/// The key in `Authorization: Bearer` or `x-api-key`, compared in constant time.
pub fn hasKey(key: []const u8, req: []const u8) bool {
    var ok = false;
    var it = headers(req);
    while (it.next()) |h| {
        var val = h.val;
        if (std.ascii.eqlIgnoreCase(h.name, "Authorization")) {
            if (val.len < 7 or !std.ascii.eqlIgnoreCase(val[0..7], "Bearer ")) continue;
            val = std.mem.trim(u8, val[7..], " \t");
        } else if (!std.ascii.eqlIgnoreCase(h.name, "x-api-key")) continue;
        if (val.len != key.len) continue;
        var diff: u8 = 0;
        for (val, key) |a, b| diff |= a ^ b;
        ok = ok or diff == 0;
    }
    return ok;
}

pub fn parse4(s: []const u8) ?[4]u8 {
    var out: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, s, '.');
    var i: usize = 0;
    while (it.next()) |part| : (i += 1) {
        if (i == 4 or part.len == 0 or part.len > 3) return null;
        for (part) |ch| if (!std.ascii.isDigit(ch)) return null;
        out[i] = std.fmt.parseInt(u8, part, 10) catch return null;
    }
    return if (i == 4) out else null;
}

const Header = struct { name: []const u8, val: []const u8 };
const HeaderIt = struct {
    lines: std.mem.SplitIterator(u8, .sequence),
    fn next(it: *HeaderIt) ?Header {
        while (it.lines.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            return .{ .name = std.mem.trim(u8, line[0..colon], " \t"), .val = std.mem.trim(u8, line[colon + 1 ..], " \t") };
        }
        return null;
    }
};

fn headers(req: []const u8) HeaderIt {
    const end = std.mem.indexOf(u8, req, "\r\n\r\n") orelse req.len;
    var it: HeaderIt = .{ .lines = std.mem.splitSequence(u8, req[0..end], "\r\n") };
    _ = it.lines.next(); // request line
    return it;
}

extern "c" fn getifaddrs(out: *?*IfAddrs) c_int;
extern "c" fn freeifaddrs(p: *IfAddrs) void;
const IfAddrs = extern struct {
    next: ?*IfAddrs,
    name: [*:0]const u8,
    flags: c_uint,
    addr: ?*libc.sockaddr,
    netmask: ?*libc.sockaddr,
    ifu: ?*libc.sockaddr,
    data: ?*anyopaque,
};

/// This machine's Tailscale IPv4 address (tailscale0, else a 100.64/10 one on another
/// tailscale* or a macOS utun interface); null if none.
pub fn tailscaleAddr() ?[4]u8 {
    if (@import("builtin").os.tag == .windows) return null; // no getifaddrs: pass --host
    var list: ?*IfAddrs = null;
    if (getifaddrs(&list) != 0) return null;
    defer if (list) |l| freeifaddrs(l);
    var best: ?[4]u8 = null;
    var p = list;
    while (p) |e| : (p = e.next) {
        const sa = e.addr orelse continue;
        if (sa.family != libc.AF.INET) continue;
        const a: [4]u8 = @bitCast(@as(*const libc.sockaddr.in, @ptrCast(@alignCast(sa))).addr);
        switch (tunnel(std.mem.span(e.name), a)) {
            .exact => return a,
            .maybe => best = best orelse a,
            .no => {},
        }
    }
    return best;
}

/// 100.64/10 on eth0, wlan0 or ppp0 is carrier-grade NAT (or a cloud network): its other
/// hosts are not Tailscale peers. Only Tailscale's own interfaces count.
const Tunnel = enum { exact, maybe, no };

fn tunnel(name: []const u8, a: [4]u8) Tunnel {
    if (classify4(a) != .tailscale) return .no;
    if (std.mem.eql(u8, name, "tailscale0")) return .exact;
    return if (std.mem.startsWith(u8, name, "tailscale") or std.mem.startsWith(u8, name, "utun")) .maybe else .no;
}

/// This machine on the tailnet, for the tests below: 100.101.1.2, "box.tail1234.ts.net".
fn ownForTest() void {
    test_addr = .{ 100, 101, 1, 2 };
    own_name = "box.tail1234.ts.net";
}

fn ownReset() void {
    test_addr = null;
    own_name = "";
}

test "MCP edits and restarts need the key from every peer" {
    ownForTest();
    defer ownReset();
    const put = "PUT /zinc/mcp HTTP/1.1\r\nHost: localhost\r\n";
    const rst = "POST /zinc/admin/restart?x=1 HTTP/1.1\r\nHost: 100.101.1.2\r\n";
    for ([_]Peer{ .loopback, .tailscale, .other }) |p| {
        try std.testing.expectEqual(Verdict.no_key, check(null, p, put ++ "\r\n"));
        try std.testing.expectEqual(Verdict.unauthorized, check("k", p, put ++ "\r\n"));
        try std.testing.expectEqual(Verdict.ok, check("k", p, put ++ "x-api-key: k\r\n\r\n"));
    }
    try std.testing.expectEqual(Verdict.unauthorized, check("k", .tailscale, rst ++ "\r\n"));
    try std.testing.expectEqual(Verdict.ok, check("k", .tailscale, rst ++ "Authorization: Bearer k\r\n\r\n"));
    try std.testing.expectEqual(Verdict.forbidden, check("k", .loopback, "PUT /zinc/mcp HTTP/1.1\r\nHost: evil.com\r\nx-api-key: k\r\n\r\n"));
    // reads stay keyless there
    try std.testing.expectEqual(Verdict.ok, check("k", .loopback, "GET /zinc/mcp HTTP/1.1\r\nHost: localhost\r\n\r\n"));
    try std.testing.expectEqual(Verdict.ok, check(null, .loopback, "PUT /zinc/settings HTTP/1.1\r\nHost: localhost\r\n\r\n"));
}

test "a 100.64/10 address on another interface (CGNAT) is not the Tailscale address" {
    const ts: [4]u8 = .{ 100, 101, 1, 2 };
    try std.testing.expectEqual(Tunnel.exact, tunnel("tailscale0", ts));
    try std.testing.expectEqual(Tunnel.maybe, tunnel("utun4", ts));
    try std.testing.expectEqual(Tunnel.maybe, tunnel("tailscale1", ts));
    for ([_][]const u8{ "eth0", "wlan0", "ppp0", "enp5s0", "en0" }) |n| try std.testing.expectEqual(Tunnel.no, tunnel(n, ts));
    try std.testing.expectEqual(Tunnel.no, tunnel("tailscale0", .{ 192, 168, 1, 2 }));
}

test "a 100.64/10 source that did not reach the Tailscale address is not trusted" {
    try std.testing.expectEqual(Peer.other, viaTailscale(.tailscale, false));
    try std.testing.expectEqual(Peer.tailscale, viaTailscale(.tailscale, true));
    try std.testing.expectEqual(Peer.loopback, viaTailscale(.loopback, false));
}

test "peers: loopback, Tailscale v4 and v6, others" {
    try std.testing.expectEqual(Peer.loopback, classify4(.{ 127, 0, 0, 1 }));
    try std.testing.expectEqual(Peer.tailscale, classify4(.{ 100, 64, 0, 1 }));
    try std.testing.expectEqual(Peer.tailscale, classify4(.{ 100, 127, 255, 254 }));
    try std.testing.expectEqual(Peer.other, classify4(.{ 100, 128, 0, 1 }));
    try std.testing.expectEqual(Peer.other, classify4(.{ 100, 63, 0, 1 }));
    try std.testing.expectEqual(Peer.other, classify4(.{ 192, 168, 1, 5 }));
    var v6: [16]u8 = @splat(0);
    v6[15] = 1;
    try std.testing.expectEqual(Peer.loopback, classify6(v6));
    v6 = .{ 0xfd, 0x7a, 0x11, 0x5c, 0xa1, 0xe0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9 }; // fd7a:115c:a1e0::/48 (tailscale ip -6)
    try std.testing.expectEqual(Peer.tailscale, classify6(v6));
    v6[5] = 0xe4; // the old, wrong prefix is not tailnet
    try std.testing.expectEqual(Peer.other, classify6(v6));
    v6 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 100, 100, 1, 2 };
    try std.testing.expectEqual(Peer.tailscale, classify6(v6));
}

test "access: keyless for loopback, chat-only for Tailscale, key for the rest" {
    ownForTest();
    defer ownReset();
    const get = "GET /zinc/admin HTTP/1.1\r\n";
    const chat = "POST /v1/chat/completions HTTP/1.1\r\n";
    const T = struct { key: ?[]const u8, peer: Peer, req: []const u8, want: Verdict };
    const cases = [_]T{
        .{ .key = null, .peer = .loopback, .req = get ++ "Host: localhost:8080\r\n\r\n", .want = .ok },
        .{ .key = "k", .peer = .loopback, .req = get ++ "Host: localhost\r\n\r\n", .want = .ok },
        .{ .key = "k", .peer = .tailscale, .req = chat ++ "Host: 100.101.1.2:8080\r\n\r\n", .want = .ok },
        .{ .key = null, .peer = .tailscale, .req = chat ++ "Host: box.tail1234.ts.net\r\nOrigin: http://box.tail1234.ts.net\r\n\r\n", .want = .ok },
        .{ .key = null, .peer = .tailscale, .req = chat ++ "Host: evil.com\r\n\r\n", .want = .forbidden },
        .{ .key = null, .peer = .loopback, .req = get ++ "Host: box\r\n\r\n", .want = .forbidden },
        .{ .key = null, .peer = .loopback, .req = get ++ "Host: localhost\r\nOrigin: https://evil.com\r\n\r\n", .want = .forbidden },
        // a page on another origin: anyone's Funnel site (*.ts.net), another tailnet host
        .{ .key = null, .peer = .tailscale, .req = chat ++ "Host: 100.101.1.2:8080\r\nOrigin: https://evil.tail99.ts.net\r\n\r\n", .want = .forbidden },
        .{ .key = null, .peer = .tailscale, .req = chat ++ "Host: box:8080\r\nOrigin: http://other:8080\r\n\r\n", .want = .forbidden },
        .{ .key = null, .peer = .loopback, .req = get ++ "Host: localhost:8080\r\nOrigin: http://100.64.0.7:8080\r\n\r\n", .want = .forbidden },
        .{ .key = null, .peer = .tailscale, .req = chat ++ "Host: Box:8080\r\nOrigin: http://box:8080\r\n\r\n", .want = .ok },
        .{ .key = null, .peer = .other, .req = get ++ "Host: 192.168.1.5\r\n\r\n", .want = .forbidden },
        .{ .key = "k", .peer = .other, .req = get ++ "Host: 192.168.1.5\r\n\r\n", .want = .unauthorized },
        .{ .key = "k", .peer = .other, .req = get ++ "Host: x\r\nAuthorization: Bearer k\r\n\r\n", .want = .ok },
        .{ .key = "k", .peer = .other, .req = get ++ "Host: x\r\nx-api-key: kk\r\n\r\n", .want = .unauthorized },
    };
    for (cases) |c| try std.testing.expectEqual(c.want, check(c.key, c.peer, c.req));
    try std.testing.expectEqual(@as(?[4]u8, .{ 100, 64, 1, 2 }), parse4("100.64.1.2"));
    try std.testing.expect(parse4("1.2.3") == null and parse4("1.2.3.256") == null);
}

test "a Tailscale peer without the key may chat, nothing else (owner, 2026-12-11)" {
    ownForTest();
    defer ownReset();
    const host = " HTTP/1.1\r\nHost: box:8080\r\n\r\n";
    const free = [_][]const u8{
        "POST /v1/chat/completions",    "POST /v1/messages?beta=true", "POST /v1/responses", "GET /v1/models",
        "GET /v1/models/qwen4-35b-a3b", "GET /health",                 "GET /",              "GET /_app/immutable/a.js",
        "HEAD /index.html",
    };
    inline for (free) |r| try std.testing.expectEqual(Verdict.ok, check("k", .tailscale, r ++ host));
    const keyed = [_][]const u8{
        "GET /zinc/admin",                   "PUT /zinc/admin",                      "GET /zinc/settings",        "PUT /zinc/settings",
        "GET /zinc/mcp",                     "GET /zinc/mcp/tools",                  "GET /zinc/conversations",   "POST /zinc/conversations",
        "GET /zinc/conversations/c1/stream", "POST /zinc/conversations/c1/messages", "POST /zinc/files",          "GET /zinc/files/abc",
        "GET /zinc/system-prompt",           "POST /zinc/setup/start",               "GET /zinc/setup/status",    "POST /zinc/tools/approve",
        "GET /slots",                        "POST /tokenize",                       "POST /zinc/pause",          "GET /v1/model/placement",
        "GET //zinc/admin",                  "OPTIONS /v1/chat/completions",         "GET http://box/zinc/admin", "POST /v1/chat/completions/x",
    };
    inline for (keyed) |r| {
        try std.testing.expectEqual(Verdict.unauthorized, check("k", .tailscale, r ++ host));
        try std.testing.expectEqual(Verdict.no_key, check(null, .tailscale, r ++ host));
        const with = try std.mem.concat(std.testing.allocator, u8, &.{ r, " HTTP/1.1\r\nHost: box:8080\r\nx-api-key: k\r\n\r\n" });
        defer std.testing.allocator.free(with);
        try std.testing.expectEqual(Verdict.ok, check("k", .tailscale, with));
        // loopback is unchanged: keyless
        try std.testing.expectEqual(Verdict.ok, check("k", .loopback, r ++ " HTTP/1.1\r\nHost: localhost:8080\r\n\r\n"));
    }
}

test "a Tailscale peer's Host is this machine's own address or MagicDNS name" {
    ownForTest();
    defer ownReset();
    for ([_][]const u8{ "100.101.1.2", "100.101.1.2:8080", "box", "BOX:8080", "box.tail1234.ts.net", "box.tail1234.ts.net.", "localhost:8080" }) |h|
        try std.testing.expect(hostOk(.tailscale, h));
    for ([_][]const u8{ "100.99.1.1", "100.64.0.7:8080", "other", "anything", "attacker.tail999.ts.net", "box.tail999.ts.net", "evil", "tail1234.ts.net", "" }) |h|
        try std.testing.expect(!hostOk(.tailscale, h));
    // loopback: its own names, and this machine's Tailscale address only
    try std.testing.expect(hostOk(.loopback, "100.101.1.2:8080") and !hostOk(.loopback, "100.99.1.1") and !hostOk(.loopback, "box"));
    // no name learned (no tailscaled): the address alone
    own_name = "";
    try std.testing.expect(hostOk(.tailscale, "100.101.1.2") and !hostOk(.tailscale, "box") and !hostOk(.tailscale, "box.tail1234.ts.net"));
}

test "a proxied request needs the key, whatever its peer or Host" {
    ownForTest();
    defer ownReset();
    for ([_][]const u8{ "X-Forwarded-For: 8.8.8.8", "x-forwarded-for: 127.0.0.1", "Forwarded: for=8.8.8.8", "X-Real-IP: 8.8.8.8", "X-Forwarded-Host: box", "X-Forwarded-Proto: https", "Via: 1.1 nginx" }) |h| {
        for ([_]Peer{ .loopback, .tailscale }) |p| for ([_][]const u8{ "GET /zinc/admin", "POST /v1/chat/completions" }) |r| {
            const req = try std.mem.concat(std.testing.allocator, u8, &.{ r, " HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n", h, "\r\n\r\n" });
            defer std.testing.allocator.free(req);
            try std.testing.expectEqual(Verdict.unauthorized, check("k", p, req));
            try std.testing.expectEqual(Verdict.forbidden, check(null, p, req));
            const keyed = try std.mem.concat(std.testing.allocator, u8, &.{ req[0 .. req.len - 2], "Authorization: Bearer k\r\n\r\n" });
            defer std.testing.allocator.free(keyed);
            try std.testing.expectEqual(Verdict.ok, check("k", p, keyed));
            try std.testing.expectEqual(Peer.other, caller("k", p, req).peer);
        };
    }
}
