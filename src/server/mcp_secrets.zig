//! What GET /zinc/mcp shows of mcp.json, and how a PUT of that view gets the stored values
//! back (settings_api.zig). Header and env values are hidden from everyone; a caller
//! without the key also sees no secret in args or urls.
const std = @import("std");
const Value = std.json.Value;
const Obj = std.json.ObjectMap;
const Allocator = std.mem.Allocator;

/// A hidden value; a PUT that sends it back keeps the stored one.
pub const hidden = "(hidden)";
const secret_maps = [_][]const u8{ "headers", "env" };

/// A copy of `v` with header and env values hidden; without the key, also the secrets in
/// args (after `--token`, `--api-key=`, `NAME=`; token-like values) and urls (userinfo,
/// query values, the fragment, token-like path segments).
pub fn view(a: Allocator, v: Value, keyed: bool) !Value {
    const list = v.object.get("servers") orelse return v;
    if (list != .array) return v;
    var out = try std.json.Array.initCapacity(a, list.array.items.len);
    for (list.array.items) |srv| {
        if (srv != .object) continue;
        var o = try srv.object.clone(a);
        for (secret_maps) |k| if (o.get(k)) |m| if (m == .object) {
            var h: Obj = .empty;
            for (m.object.keys()) |name| try h.put(a, name, .{ .string = hidden });
            try o.put(a, k, .{ .object = h });
        };
        if (!keyed) {
            if (o.get("url")) |u| if (u == .string) try o.put(a, "url", .{ .string = try url(a, u.string) });
            if (o.get("args")) |x| if (x == .array) {
                var args = try std.json.Array.initCapacity(a, x.array.items.len);
                for (x.array.items, 0..) |s, i| args.appendAssumeCapacity(if (s == .string) .{ .string = try arg(a, prevOf(x.array.items, i), s.string) } else s);
                try o.put(a, "args", .{ .array = args });
            };
        }
        out.appendAssumeCapacity(.{ .object = o });
    }
    var top = try v.object.clone(a);
    try top.put(a, "servers", .{ .array = out });
    return .{ .object = top };
}

/// A PUT (`v`, checked) over the stored `old`: hidden values come back from the server of
/// the same name. Hidden headers and env values only while its url and command are the
/// same (a secret must not follow a server to a new host); else they are dropped. An arg or
/// url still hidden matches nothing stored: the message to refuse it with.
pub fn restore(a: Allocator, v: Value, old: Value) !?[]const u8 {
    const olds: ?Value = if (old == .object) old.object.get("servers") else null;
    for (v.object.get("servers").?.array.items) |*srv| {
        const was = stored(olds, srv.object.get("name").?.string);
        if (srv.object.getPtr("url")) |u| if (std.mem.indexOf(u8, u.string, hidden) != null) {
            const ou = str(was, "url") orelse return "url: a (hidden) part matches nothing stored: send the whole url";
            if (!std.mem.eql(u8, try url(a, ou), u.string)) return "url: a (hidden) part matches nothing stored: send the whole url";
            u.* = .{ .string = ou };
        };
        if (srv.object.getPtr("args")) |list| {
            const sent = try a.dupe(Value, list.array.items); // as sent: the view's neighbours
            const olda: []const Value = if (was) |w| (if (w.get("args")) |x| (if (x == .array) x.array.items else &.{}) else &.{}) else &.{};
            for (list.array.items, 0..) |*x, i| if (std.mem.indexOf(u8, x.string, hidden) != null) {
                x.* = .{ .string = try match(a, olda, i, prevOf(sent, i), x.string) orelse return "args: a (hidden) value matches nothing stored: send the real one" };
            };
        }
        const moved = was == null or !same(str(srv.object, "url"), str(was, "url")) or !same(str(srv.object, "command"), str(was, "command"));
        for (secret_maps) |k| {
            const m = srv.object.getPtr(k) orelse continue;
            var i: usize = 0;
            while (i < m.object.count()) {
                const name = m.object.keys()[i];
                if (!std.mem.eql(u8, m.object.values()[i].string, hidden)) {
                    i += 1;
                    continue;
                }
                if (!moved) if (secret(was.?, k, name)) |val| {
                    m.object.values()[i] = .{ .string = val };
                    i += 1;
                    continue;
                };
                _ = m.object.orderedRemove(name);
            }
        }
    }
    return null;
}

fn prevOf(items: []const Value, i: usize) ?[]const u8 {
    return if (i > 0 and items[i - 1] == .string) items[i - 1].string else null;
}

/// The stored arg whose view is `want`, after an arg whose view is `prev`: the one at the
/// same place `i` first (two tokens under the same flag), else the first anywhere.
fn match(a: Allocator, olda: []const Value, i: usize, prev: ?[]const u8, want: []const u8) !?[]const u8 {
    if (i < olda.len and try fits(a, olda, i, prev, want)) return olda[i].string;
    for (0..olda.len) |j| if (try fits(a, olda, j, prev, want)) return olda[j].string;
    return null;
}

fn fits(a: Allocator, olda: []const Value, j: usize, prev: ?[]const u8, want: []const u8) !bool {
    const o = olda[j];
    if (o != .string or !std.mem.eql(u8, try arg(a, prevOf(olda, j), o.string), want)) return false;
    const p = if (prevOf(olda, j)) |x| try arg(a, prevOf(olda, j - 1), x) else null;
    if ((p == null) != (prev == null)) return false;
    return p == null or std.mem.eql(u8, p.?, prev.?);
}

fn stored(olds: ?Value, name: []const u8) ?Obj {
    const list = olds orelse return null;
    if (list != .array) return null;
    for (list.array.items) |s| if (s == .object) if (str(s.object, "name")) |n| if (std.mem.eql(u8, n, name)) return s.object;
    return null;
}

fn secret(was: Obj, map: []const u8, name: []const u8) ?[]const u8 {
    const m = was.get(map) orelse return null;
    if (m != .object) return null;
    const val = m.object.get(name) orelse return null;
    return if (val == .string and !std.mem.eql(u8, val.string, hidden)) val.string else null;
}

fn str(o: ?Obj, k: []const u8) ?[]const u8 {
    const v = (o orelse return null).get(k) orelse return null;
    return if (v == .string) v.string else null;
}

fn same(x: ?[]const u8, y: ?[]const u8) bool {
    if (x == null or y == null) return x == null and y == null;
    return std.mem.eql(u8, x.?, y.?);
}

/// A flag or variable name that marks a secret value.
fn secretName(name: []const u8) bool {
    for ([_][]const u8{ "token", "key", "secret", "passw", "auth", "bearer", "credential", "cookie", "session" }) |w|
        if (std.ascii.findIgnoreCase(name, w) != null) return true;
    return false;
}

/// A token by its look: GitHub, GitLab, Slack, OpenAI-style, Hugging Face, AWS, Google.
fn tokenShape(s: []const u8) bool {
    for ([_][]const u8{ "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_", "glpat-", "xoxb-", "xoxp-", "xoxa-", "sk-", "hf_", "AKIA", "AIza", "Bearer " }) |p|
        if (std.mem.startsWith(u8, s, p)) return true;
    return false;
}

/// 24+ characters of letters, digits, '-' and '_', with both letters and digits: a key.
fn looksRandom(s: []const u8) bool {
    if (s.len < 24) return false;
    var letters = false;
    var digits = false;
    for (s) |c| {
        if (std.ascii.isDigit(c)) digits = true else if (std.ascii.isAlphabetic(c)) letters = true else if (c != '-' and c != '_') return false;
    }
    return letters and digits;
}

/// An arg as a keyless caller sees it (`prev`: the arg before).
pub fn arg(a: Allocator, prev: ?[]const u8, s: []const u8) ![]const u8 {
    if (std.mem.startsWith(u8, s, "-")) {
        const eq = std.mem.indexOfScalar(u8, s, '=') orelse return s;
        return std.mem.concat(a, u8, &.{ s[0 .. eq + 1], if (secretName(s[0..eq])) hidden else try value(a, s[eq + 1 ..]) });
    }
    if (prev) |p| if (std.mem.startsWith(u8, p, "-") and std.mem.indexOfScalar(u8, p, '=') == null and secretName(p)) return hidden;
    if (std.mem.indexOfScalar(u8, s, '=')) |eq| if (eq > 0 and std.mem.indexOf(u8, s[0..eq], "/") == null and secretName(s[0..eq]))
        return std.mem.concat(a, u8, &.{ s[0 .. eq + 1], hidden });
    return value(a, s);
}

fn value(a: Allocator, s: []const u8) ![]const u8 {
    if (tokenShape(s) or looksRandom(s)) return hidden;
    return if (std.mem.indexOf(u8, s, "://") != null) url(a, s) else s;
}

/// `u` with its userinfo, query values, fragment and token-like path segments hidden.
pub fn url(a: Allocator, u: []const u8) ![]const u8 {
    const se = std.mem.indexOf(u8, u, "://") orelse return u;
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, u[0 .. se + 3]);
    var rest = u[se + 3 ..];
    const ae = std.mem.indexOfAny(u8, rest, "/?#") orelse rest.len;
    const auth = rest[0..ae];
    if (std.mem.lastIndexOfScalar(u8, auth, '@')) |at| {
        try out.appendSlice(a, hidden ++ "@");
        try out.appendSlice(a, auth[at + 1 ..]);
    } else try out.appendSlice(a, auth);
    rest = rest[ae..];
    const pe = std.mem.indexOfAny(u8, rest, "?#") orelse rest.len;
    var segs = std.mem.splitScalar(u8, rest[0..pe], '/');
    var first = true;
    while (segs.next()) |seg| : (first = false) {
        if (!first) try out.append(a, '/');
        try out.appendSlice(a, if (looksRandom(seg) or tokenShape(seg)) hidden else seg);
    }
    rest = rest[pe..];
    if (std.mem.startsWith(u8, rest, "?")) {
        const qe = std.mem.indexOfScalar(u8, rest, '#') orelse rest.len;
        try out.append(a, '?');
        var pairs = std.mem.splitScalar(u8, rest[1..qe], '&');
        var f = true;
        while (pairs.next()) |pair| : (f = false) {
            if (!f) try out.append(a, '&');
            const eq = std.mem.indexOfScalar(u8, pair, '=') orelse {
                if (pair.len > 0) try out.appendSlice(a, hidden);
                continue;
            };
            try out.appendSlice(a, pair[0 .. eq + 1]);
            try out.appendSlice(a, hidden);
        }
        rest = rest[qe..];
    }
    if (rest.len > 0) try out.appendSlice(a, "#" ++ hidden);
    return out.items;
}

test "keyless views hide args and url secrets, keep the rest" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("https://(hidden)@mcp.example/x?api_key=(hidden)&mode=(hidden)#(hidden)", try url(a, "https://user:pw@mcp.example/x?api_key=S&mode=fast#tok"));
    try std.testing.expectEqualStrings("https://mcp.zapier.com/api/mcp/s/(hidden)/mcp", try url(a, "https://mcp.zapier.com/api/mcp/s/a1b2c3d4e5f6g7h8i9j0k1l2m3/mcp"));
    try std.testing.expectEqualStrings("http://localhost:3000/mcp", try url(a, "http://localhost:3000/mcp"));
    const T = struct { prev: ?[]const u8, s: []const u8, want: []const u8 };
    for ([_]T{
        .{ .prev = "--token", .s = "abc", .want = hidden },
        .{ .prev = "--api-key", .s = "abc", .want = hidden },
        .{ .prev = null, .s = "--api-key=abc", .want = "--api-key=(hidden)" },
        .{ .prev = null, .s = "GITHUB_TOKEN=abc", .want = "GITHUB_TOKEN=(hidden)" },
        .{ .prev = null, .s = "ghp_abc", .want = hidden },
        .{ .prev = null, .s = "hf_abc", .want = hidden },
        .{ .prev = null, .s = "--url=https://u:p@h/x", .want = "--url=https://(hidden)@h/x" },
        .{ .prev = "-y", .s = "@modelcontextprotocol/server-filesystem", .want = "@modelcontextprotocol/server-filesystem" },
        .{ .prev = "--root", .s = "/srv/repo", .want = "/srv/repo" },
        .{ .prev = null, .s = "--verbose", .want = "--verbose" },
    }) |c| try std.testing.expectEqualStrings(c.want, try arg(a, c.prev, c.s));
}

test "a view PUT back gets each hidden arg its own stored value" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const old = try std.json.parseFromSliceLeaky(Value, a, "{\"servers\":[{\"name\":\"x\",\"command\":\"c\",\"args\":[\"--token\",\"A1\",\"--token\",\"B2\"]}]}", .{});
    const seen = try view(a, old, false);
    const back = try std.json.parseFromSliceLeaky(Value, a, try std.json.Stringify.valueAlloc(a, seen, .{}), .{});
    try std.testing.expect(try restore(a, back, old) == null);
    const args = back.object.get("servers").?.array.items[0].object.get("args").?.array.items;
    try std.testing.expectEqualStrings("A1", args[1].string);
    try std.testing.expectEqualStrings("B2", args[3].string);
}
