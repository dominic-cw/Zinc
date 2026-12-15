//! Parse the body of a `<tool_call>` the model wrote:
//!     <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>
//! A value stays a string unless the request's tool schema declares another type
//! (the vendor's rule: "75001" for a string parameter must not turn into a number).
const std = @import("std");
const pyjson = @import("../tok/pyjson.zig");
const chat = @import("../tok/chat.zig");
const Value = std.json.Value;

pub const Parsed = struct {
    name: []const u8, // points into the input
    arguments: []u8, // a JSON object, owned

    pub fn deinit(self: *const Parsed, alloc: std.mem.Allocator) void {
        alloc.free(self.arguments);
    }
};

/// Why a parse fell short (tool_fail.zig), or null for a clean call. Set only
/// on the failure paths; the name/arguments are what the old parser produced.
pub const Fault = struct {
    kind: @import("tool_fail.zig").Kind,
    detail: []const u8 = "",
};

/// Parse result plus its fault, when any.
pub const Check = struct { call: Parsed, fault: ?Fault = null };

fn field(v: ?Value, key: []const u8) ?Value {
    const val = v orelse return null;
    return if (val == .object) val.object.get(key) else null;
}

/// The JSON type the tools declare for `name`'s parameter `key`. Handles OpenAI
/// (`function.parameters`), bare, and Anthropic (`input_schema`) tool shapes.
fn declaredType(tools: ?Value, name: []const u8, key: []const u8) ?[]const u8 {
    const list = tools orelse return null;
    if (list != .array) return null;
    for (list.array.items) |t| {
        const f = field(t, "function") orelse t;
        const n = field(f, "name") orelse continue;
        if (n != .string or !std.mem.eql(u8, n.string, name)) continue;
        const schema = field(f, "parameters") orelse field(f, "input_schema");
        const ps = field(schema, "properties") orelse continue; // a stub (lazy MCP): keep looking
        const ty = field(field(ps, key), "type") orelse continue;
        switch (ty) {
            .string => |s| return s,
            .array => |alts| { // e.g. ["string", "null"]: a string wins, else the first
                var first: ?[]const u8 = null;
                for (alts.items) |a| {
                    if (a != .string) continue;
                    if (std.mem.eql(u8, a.string, "string")) return "string";
                    if (first == null) first = a.string;
                }
                return first;
            },
            else => return null,
        }
    }
    return null;
}

/// Drop the one newline the format puts after `>` and before `</parameter>`.
fn inner(v: []const u8) []const u8 {
    var s = v;
    if (std.mem.startsWith(u8, s, "\r\n")) s = s[2..] else if (std.mem.startsWith(u8, s, "\n")) s = s[1..];
    if (std.mem.endsWith(u8, s, "\r\n")) s = s[0 .. s.len - 2] else if (std.mem.endsWith(u8, s, "\n")) s = s[0 .. s.len - 1];
    return s;
}

fn isJson(alloc: std.mem.Allocator, s: []const u8) bool {
    const parsed = std.json.parseFromSlice(Value, alloc, s, .{}) catch return false;
    parsed.deinit();
    return true;
}

/// Model output cut inside a character: its bad bytes become U+FFFD, so the arguments
/// stay JSON (else Anthropic clients get `{}`).
fn utf8String(alloc: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    if (std.unicode.utf8ValidateSlice(s)) return pyjson.string(alloc, out, s);
    const fixed = try std.fmt.allocPrint(alloc, "{f}", .{std.unicode.fmtUtf8(s)});
    defer alloc.free(fixed);
    try pyjson.string(alloc, out, fixed);
}

/// The JSON form `{"name": .., "arguments": {..}}` (arguments may be a JSON string).
fn parseJson(alloc: std.mem.Allocator, body: []const u8) !?Parsed {
    const t = std.mem.trim(u8, body, " \t\r\n");
    if (t.len == 0 or t[0] != '{') return null;
    var p = std.json.parseFromSlice(Value, alloc, t, .{ .duplicate_field_behavior = .use_last }) catch return null;
    defer p.deinit();
    const n = field(p.value, "name") orelse return null;
    if (n != .string) return null;
    const at = std.mem.indexOf(u8, body, n.string) orelse return null; // escaped names fall through
    const a = field(p.value, "arguments") orelse field(p.value, "parameters");
    const args: []u8 = switch (a orelse .null) {
        .object => try std.json.Stringify.valueAlloc(alloc, a.?, .{}),
        .string => |s| if (isJsonObject(alloc, s)) try alloc.dupe(u8, s) else try alloc.dupe(u8, "{}"),
        else => try alloc.dupe(u8, "{}"),
    };
    return .{ .name = body[at..][0..n.string.len], .arguments = args };
}

fn isJsonObject(alloc: std.mem.Allocator, s: []const u8) bool {
    const parsed = std.json.parseFromSlice(Value, alloc, s, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object;
}

/// A `<parameter=` only counts at the start of the body or after a newline
/// (the reference's `_PARAMETER_RE`, `(?:^|\r?\n)<parameter=`), so the same
/// text inside a value does not open a new parameter.
fn paramStart(s: []const u8, from: usize) ?usize {
    var i = from;
    while (std.mem.indexOf(u8, s[i..], "<parameter=")) |hit| {
        const at = i + hit;
        if (at == 0) return at;
        if (s[at - 1] == '\n') return at;
        if (at >= 2 and s[at - 2] == '\r' and s[at - 1] == '\n') return at;
        i = at + 1;
    }
    return null;
}

/// Where a value ends: the `<` of the `</parameter>` after a newline, as the
/// reference requires (an inline one stays in the value). Leniency kept: a bare
/// `</parameter>` counts when no newline-anchored one comes before the next
/// anchored `<parameter=` or `</function>`.
fn paramEnd(s: []const u8) ?usize {
    const anchored = blk: {
        if (std.mem.indexOf(u8, s, "\n</parameter>")) |i| break :blk i + 1;
        break :blk null;
    };
    const bare = std.mem.indexOf(u8, s, "</parameter>") orelse return anchored;
    if (anchored) |a| {
        if (a <= bare) return a;
        // A bare close first, but an anchored one later: the anchored one wins
        // unless a new parameter or the function's end intervenes.
        const next = paramStart(s, bare + 1);
        const fn_at = std.mem.indexOf(u8, s, "</function>");
        const stops = [_]?usize{ next, fn_at };
        for (stops) |st| if (st) |x| if (x < a) return bare;
        return a;
    }
    return bare;
}

pub fn parse(alloc: std.mem.Allocator, body: []const u8, tools: ?Value) !Parsed {
    return (try check(alloc, body, tools)).call;
}

/// `parse`, plus the failure kind when the body is unparseable or a parameter
/// was dropped (unterminated). Still never rejects: the result is the old one.
pub fn check(alloc: std.mem.Allocator, body: []const u8, tools: ?Value) !Check {
    if (std.mem.indexOf(u8, body, "<function=") == null) if (try parseJson(alloc, body)) |j| return .{ .call = j };
    var args: std.ArrayList(u8) = .empty;
    errdefer args.deinit(alloc);
    try args.append(alloc, '{');
    var fault: ?Fault = null;

    const open = "<function=";
    const fpos = std.mem.indexOf(u8, body, open) orelse {
        try args.append(alloc, '}');
        const t = std.mem.trim(u8, body, " \t\r\n");
        @import("tool_fail.zig").note(.unparseable, if (t.len > 0) t[0..@min(t.len, 48)] else "empty tool call");
        return .{ .call = .{ .name = "unknown_tool", .arguments = try args.toOwnedSlice(alloc) }, .fault = .{ .kind = .unparseable } };
    };
    const after = body[fpos + open.len ..];
    const gt = std.mem.indexOfScalar(u8, after, '>') orelse after.len;
    const name = std.mem.trim(u8, after[0..gt], " \t\r\n");
    if (gt == after.len) fault = .{ .kind = .unparseable, .detail = "unterminated <function=" };

    // (key, rendered value) in first-seen order; a repeated key overwrites in
    // place, keeping its first position (the reference's `args[key] = ...`).
    var seen: std.StringArrayHashMapUnmanaged([]const u8) = .empty;
    defer seen.deinit(alloc);

    var rest = after[@min(gt + 1, after.len)..];
    while (true) {
        const ppos = paramStart(rest, 0) orelse break;
        const p = rest[ppos + "<parameter=".len ..];
        const pgt = std.mem.indexOfScalar(u8, p, '>') orelse {
            fault = .{ .kind = .unparseable, .detail = "unterminated <parameter=" };
            break;
        };
        const key = std.mem.trim(u8, p[0..pgt], " \t\r\n");
        const tail = p[pgt + 1 ..];
        const end = paramEnd(tail) orelse {
            fault = .{ .kind = .unparseable, .detail = key };
            break;
        };
        const value = inner(tail[0..end]);
        rest = tail[end + "</parameter>".len ..];

        var rendered: std.ArrayList(u8) = .empty;
        errdefer rendered.deinit(alloc);
        const ty = declaredType(tools, name, key) orelse "string";
        const typed = std.mem.trim(u8, value, " \t\r\n");
        if (!std.mem.eql(u8, ty, "string") and isJson(alloc, typed)) {
            try rendered.appendSlice(alloc, typed);
        } else try utf8String(alloc, &rendered, value);
        const slot = try seen.getOrPut(alloc, key);
        if (slot.found_existing) alloc.free(slot.value_ptr.*);
        slot.value_ptr.* = try rendered.toOwnedSlice(alloc);
    }
    for (seen.keys(), seen.values(), 0..) |k, v, i| {
        if (i > 0) try args.appendSlice(alloc, ", ");
        try utf8String(alloc, &args, k);
        try args.appendSlice(alloc, ": ");
        try args.appendSlice(alloc, v);
    }
    for (seen.values()) |v| alloc.free(v);
    try args.append(alloc, '}');
    if (fault) |f| {
        @import("tool_fail.zig").note(f.kind, if (f.detail.len > 0) f.detail else name);
    }
    return .{ .call = .{ .name = name, .arguments = try args.toOwnedSlice(alloc) }, .fault = fault };
}

test "values are typed by the schema and stay strings otherwise" {
    const alloc = std.testing.allocator;
    const tools_json =
        \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
        \\  "city":{"type":"string"},"zip":{"type":"string"},"days":{"type":"integer"},
        \\  "opts":{"type":"object"},"note":{"type":["null","string"]},"metric":{"type":"boolean"}}}}},
        \\ {"name":"read_file","input_schema":{"type":"object","properties":{"limit":{"type":"integer"}}}}]
    ;
    var tools = try std.json.parseFromSlice(Value, alloc, tools_json, .{});
    defer tools.deinit();

    const body = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=zip>\n75001\n</parameter>\n" ++
        "<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"units\": \"C\"}\n</parameter>\n" ++
        "<parameter=note>\n  two\nlines \n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n" ++
        "<parameter=extra>\n42\n</parameter>\n</function>";
    const tc = try parse(alloc, body, tools.value);
    defer tc.deinit(alloc);
    try std.testing.expectEqualStrings("get_weather", tc.name);
    try std.testing.expectEqualStrings(
        \\{"city": "Paris", "zip": "75001", "days": 3, "opts": {"units": "C"}, "note": "  two\nlines ", "metric": true, "extra": "42"}
    , tc.arguments);

    // Anthropic-shaped tool, and an integer the model got wrong stays as written
    const a = try parse(alloc, "<function=read_file>\n<parameter=limit>\n20\n</parameter>\n</function>", tools.value);
    defer a.deinit(alloc);
    try std.testing.expectEqualStrings("{\"limit\": 20}", a.arguments);
    const b = try parse(alloc, "<function=read_file>\n<parameter=limit>\nmany\n</parameter>\n</function>", tools.value);
    defer b.deinit(alloc);
    try std.testing.expectEqualStrings("{\"limit\": \"many\"}", b.arguments);

    // no schema at all: everything is a string; no parameters: empty object
    const c = try parse(alloc, "<function=noop>\n</function>", null);
    defer c.deinit(alloc);
    try std.testing.expectEqualStrings("noop", c.name);
    try std.testing.expectEqualStrings("{}", c.arguments);
    const d = try parse(alloc, "garbage", null);
    defer d.deinit(alloc);
    try std.testing.expectEqualStrings("unknown_tool", d.name);
}

test "a repeated parameter keeps the last value and stays valid JSON" {
    const alloc = std.testing.allocator;
    const tc = try parse(alloc, "<function=f>\n<parameter=x>\n1\n</parameter>\n<parameter=x>\n2\n</parameter>\n</function>", null);
    defer tc.deinit(alloc);
    try std.testing.expectEqualStrings("f", tc.name);
    try std.testing.expectEqualStrings("{\"x\": \"2\"}", tc.arguments);

    var parsed = try std.json.parseFromSlice(Value, alloc, tc.arguments, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("2", parsed.value.object.get("x").?.string);

    // The JSON form agrees: a duplicate key in its arguments keeps the last value.
    const j = try parse(alloc, "{\"name\":\"f\",\"arguments\":{\"x\":1,\"x\":2}}", null);
    defer j.deinit(alloc);
    try std.testing.expectEqualStrings("{\"x\":2}", j.arguments);

    // An OpenAI history echoing those arguments encodes again (was InvalidToolArguments).
    var arena_inst = std.heap.ArenaAllocator.init(alloc);
    defer arena_inst.deinit();
    const arena = arena_inst.allocator();
    const escaped = try std.json.Stringify.valueAlloc(arena, tc.arguments, .{});
    var body: std.ArrayList(u8) = .empty;
    try body.appendSlice(arena, "{\"messages\":[{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":");
    try body.appendSlice(arena, escaped);
    try body.appendSlice(arena, "}}]},{\"role\":\"user\",\"content\":\"hi\"}]}");
    _ = try chat.encode(arena, .openai, body.items, .{});
}

test "an inline closing tag stays in the value; the newline before it ends the value" {
    const alloc = std.testing.allocator;
    const a = try parse(alloc, "<function=w>\n<parameter=content>\nx = \"</parameter>\"\ny\n</parameter>\n</function>", null);
    defer a.deinit(alloc);
    try std.testing.expectEqualStrings("{\"content\": \"x = \\\"</parameter>\\\"\\ny\"}", a.arguments);

    // Exactly one trailing newline is the format's, so the second stays (reference value).
    const b = try parse(alloc, "<function=w>\n<parameter=a>\nv\n\n</parameter>\n</function>", null);
    defer b.deinit(alloc);
    try std.testing.expectEqualStrings("{\"a\": \"v\\n\"}", b.arguments);

    // Leniency kept: no newline before the closing tag, next parameter follows.
    const c = try parse(alloc, "<function=w>\n<parameter=a>\nv</parameter>\n<parameter=b>\nw\n</parameter>\n</function>", null);
    defer c.deinit(alloc);
    try std.testing.expectEqualStrings("{\"a\": \"v\", \"b\": \"w\"}", c.arguments);

    // CRLF line endings anchor the close the same way.
    const d = try parse(alloc, "<function=w>\r\n<parameter=a>\r\nv\r\n</parameter>\r\n</function>", null);
    defer d.deinit(alloc);
    try std.testing.expectEqualStrings("{\"a\": \"v\"}", d.arguments);
}

test "the JSON form parses to its tool" {
    const alloc = std.testing.allocator;
    const a = try parse(alloc, "\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n", null);
    defer a.deinit(alloc);
    try std.testing.expectEqualStrings("get_weather", a.name);
    try std.testing.expectEqualStrings("{\"city\":\"Paris\",\"days\":3}", a.arguments);
    const b = try parse(alloc, "{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":1}\"}", null);
    defer b.deinit(alloc);
    try std.testing.expectEqualStrings("f", b.name);
    try std.testing.expectEqualStrings("{\"x\":1}", b.arguments);
}

test "check: dropped parameter and garbage count as unparseable, a clean call does not" {
    const alloc = std.testing.allocator;
    const c0 = @import("tool_fail.zig").counts()[0];
    const a = try check(alloc, "<function=f>\n<parameter=x>\n1\n</parameter>\n<parameter=y>\n2\n</function>", null);
    defer a.call.deinit(alloc);
    try std.testing.expectEqualStrings("{\"x\": \"1\"}", a.call.arguments);
    try std.testing.expectEqual(@as(usize, @intCast(c0 + 1)), @as(usize, @intCast(@import("tool_fail.zig").counts()[0])));
    const b = try check(alloc, "garbage", null);
    defer b.call.deinit(alloc);
    try std.testing.expectEqualStrings("unknown_tool", b.call.name);
    try std.testing.expectEqual(@as(usize, @intCast(c0 + 2)), @as(usize, @intCast(@import("tool_fail.zig").counts()[0])));
    const c = try check(alloc, "<function=f>\n<parameter=x>\n1\n</parameter>\n</function>", null);
    defer c.call.deinit(alloc);
    try std.testing.expectEqual(@as(usize, @intCast(c0 + 2)), @as(usize, @intCast(@import("tool_fail.zig").counts()[0])));
    try std.testing.expect(c.fault == null);
}
