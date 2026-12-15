//! OpenAI / Anthropic request bodies -> one message list in the model's own terms.
const std = @import("std");
const pyjson = @import("pyjson.zig");
const srv = @import("chat_srv.zig");
const Value = std.json.Value;
const Obj = std.json.ObjectMap;

pub const Api = enum { openai, anthropic, responses };
pub const Effort = enum { xhigh, high, low, off };
pub const Role = enum { system, user, assistant, tool };

pub const Call = struct { id: ?[]const u8 = null, name: []const u8, args: ?Obj = null };

/// Text, or an image (`image`: its base64 bytes; `text` is then empty).
pub const Part = struct { text: []const u8, structured: bool = false, image: ?[]const u8 = null };

pub const Msg = struct {
    role: Role,
    parts: []const Part = &.{},
    reasoning: Part = .{ .text = "" },
    calls: []const Call = &.{},
    call_id: ?[]const u8 = null,
};

pub const Error = error{ InvalidRequest, UnsupportedContent, UnsupportedRole, InvalidToolArguments, PreviousResponseUnsupported, OutOfMemory };

fn str(o: Obj, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// An image content part of any of the three APIs, as a Part with its base64 data:
/// OpenAI {"type":"image_url","image_url":{"url":"data:...;base64,..."}}, Anthropic
/// {"type":"image","source":{"type":"base64","data":...}}, Responses {"type":"input_image",
/// "image_url":"data:..."}. Null when `o` is not an image; remote URLs are refused (zinc does
/// not fetch from the network).
pub fn imagePart(o: Obj) Error!?Part {
    const kind = str(o, "type") orelse return null;
    if (std.mem.eql(u8, kind, "image")) {
        const src = o.get("source") orelse return Error.InvalidRequest;
        if (src != .object or !std.mem.eql(u8, str(src.object, "type") orelse "", "base64")) return Error.UnsupportedContent;
        return .{ .text = "", .image = str(src.object, "data") orelse return Error.InvalidRequest };
    }
    const url = if (std.mem.eql(u8, kind, "image_url")) blk: {
        const u = o.get("image_url") orelse return Error.InvalidRequest;
        break :blk if (u == .string) u.string else if (u == .object) str(u.object, "url") orelse return Error.InvalidRequest else return Error.InvalidRequest;
    } else if (std.mem.eql(u8, kind, "input_image")) blk: {
        const u = o.get("image_url") orelse return Error.InvalidRequest;
        break :blk if (u == .string) u.string else if (u == .object) str(u.object, "url") orelse return Error.InvalidRequest else return Error.InvalidRequest;
    } else return null;
    // data:<media type>;base64,<data>
    if (!std.mem.startsWith(u8, url, "data:")) return Error.UnsupportedContent;
    const comma = std.mem.indexOfScalar(u8, url, ',') orelse return Error.InvalidRequest;
    if (std.mem.indexOf(u8, url[0..comma], ";base64") == null) return Error.UnsupportedContent;
    return .{ .text = "", .image = url[comma + 1 ..] };
}

fn b64Text(a: std.mem.Allocator, s: []const u8) ?[]u8 {
    var clean: std.ArrayList(u8) = .empty;
    for (s) |ch| if (!std.ascii.isWhitespace(ch)) clean.append(a, ch) catch return null;
    defer clean.deinit(a);
    const dec = std.base64.standard.Decoder;
    const n = dec.calcSizeForSlice(clean.items) catch return null;
    const out = a.alloc(u8, n) catch return null;
    dec.decode(out, clean.items) catch return null;
    return out;
}

/// An Anthropic `document` block as text parts: text sources (and base64 `text/*`)
/// are shown, `content` sources recurse, anything else (e.g. a PDF) is a placeholder.
/// A failed decode or missing media type still yields the placeholder, never an error,
/// so one document cannot brick the conversation history.
fn documentParts(a: std.mem.Allocator, o: Obj) Error![]const Part {
    const srcv = o.get("source") orelse return Error.InvalidRequest;
    if (srcv != .object) return Error.InvalidRequest;
    const src = srcv.object;
    const stype = str(src, "type") orelse "";
    const media = str(src, "media_type") orelse "";
    const title = str(o, "title");
    const placeholder = try std.fmt.allocPrint(a, "[document not shown: {s}]", .{if (media.len > 0) media else if (stype.len > 0) stype else "unknown"});
    if (std.mem.eql(u8, stype, "text")) {
        const data = str(src, "data") orelse "";
        const text = if (title) |t| try std.fmt.allocPrint(a, "{s}\n{s}", .{ t, data }) else data;
        return a.dupe(Part, &.{.{ .text = text }}) catch return Error.OutOfMemory;
    }
    if (std.mem.eql(u8, stype, "content")) {
        const inner = try textParts(a, src.get("content"));
        if (title == null) return inner;
        const out = a.alloc(Part, inner.len + 1) catch return Error.OutOfMemory;
        out[0] = .{ .text = try std.fmt.allocPrint(a, "{s}\n", .{title.?}) };
        @memcpy(out[1..], inner);
        return out;
    }
    if (std.mem.eql(u8, stype, "base64") and std.mem.startsWith(u8, media, "text/")) {
        if (b64Text(a, str(src, "data") orelse "")) |decoded| {
            const text = if (title) |t| try std.fmt.allocPrint(a, "{s}\n{s}", .{ t, decoded }) else decoded;
            return a.dupe(Part, &.{.{ .text = text }}) catch return Error.OutOfMemory;
        }
    }
    return a.dupe(Part, &.{.{ .text = placeholder }}) catch return Error.OutOfMemory;
}

/// Message content as its text and image parts, in order, exactly as sent: parts are
/// concatenated with no separator (a part that needs a newline carries it; see the
/// multi-part test in chat.zig). Text-bearing types: OpenAI "text", Responses
/// "input_text"/"output_text", Anthropic "text" (nested tool_result content too).
/// Audio and files are not supported.
fn textParts(a: std.mem.Allocator, v: ?Value) Error![]const Part {
    const val = v orelse return &.{};
    var list: std.ArrayList(Part) = .empty;
    switch (val) {
        .null => {},
        .string => |s| try list.append(a, .{ .text = s }),
        .array => |arr| for (arr.items) |item| switch (item) {
            .string => |s| try list.append(a, .{ .text = s }),
            .object => |o| {
                if (try imagePart(o)) |img| {
                    try list.append(a, img);
                    continue;
                }
                const kind = str(o, "type") orelse "";
                if (std.mem.eql(u8, kind, "document")) {
                    for (try documentParts(a, o)) |p| try list.append(a, p);
                    continue;
                }
                if (std.mem.eql(u8, kind, "tool_reference")) { // Claude Code's tool search: the tool is in `tools`
                    try list.append(a, .{ .text = try std.fmt.allocPrint(a, "Loaded tool: {s}\n", .{str(o, "tool_name") orelse "?"}) });
                    continue;
                }
                if (!isText(kind)) return Error.UnsupportedContent;
                try list.append(a, .{ .text = str(o, "text") orelse "" });
            },
            else => return Error.UnsupportedContent,
        },
        else => {
            var out: std.ArrayList(u8) = .empty;
            try pyjson.dumps(a, &out, val);
            try list.append(a, .{ .text = out.items, .structured = true });
        },
    }
    return list.items;
}

pub fn isText(kind: []const u8) bool {
    const map = std.StaticStringMap(void).initComptime(.{ .{ "text", {} }, .{ "input_text", {} }, .{ "output_text", {} } });
    return map.get(kind) != null;
}

/// All text parts of a content value, in order, joined exactly as sent (no separator):
/// a string is itself; an array contributes every string item and every text-bearing
/// object's `text` (`text`/`input_text`/`output_text`; images contribute nothing).
/// An image-only or malformed array yields "" here: this only feeds budget/url picks,
/// never the prompt, which chat.zig renders part by part.
pub fn flattenText(a: std.mem.Allocator, v: ?Value) ![]u8 {
    const val = v orelse return a.dupe(u8, "");
    var out: std.ArrayList(u8) = .empty;
    switch (val) {
        .null => {},
        .string => |s| try out.appendSlice(a, s),
        .array => |arr| for (arr.items) |item| switch (item) {
            .string => |s| try out.appendSlice(a, s),
            .object => |o| if (isText(str(o, "type") orelse "")) try out.appendSlice(a, str(o, "text") orelse ""),
            else => {},
        },
        else => {},
    }
    return try out.toOwnedSlice(a);
}

fn reasoningPart(a: std.mem.Allocator, value: Value) Error!Part {
    var out: std.ArrayList(u8) = .empty;
    var structured = false;
    switch (value) {
        .null => {},
        .string => |text| return .{ .text = text },
        .array => |array_value| for (array_value.items) |item| switch (item) {
            .string => |text| try out.appendSlice(a, text),
            .object => |o| {
                const kind = o.get("type") orelse .null;
                if (kind == .null or (kind == .string and std.mem.eql(u8, kind.string, "text"))) {
                    try out.appendSlice(a, str(o, "text") orelse "");
                } else {
                    try pyjson.dumps(a, &out, item);
                    structured = true;
                }
            },
            else => return error.InvalidRequest,
        },
        else => {
            try pyjson.dumps(a, &out, value);
            structured = true;
        },
    }
    return .{ .text = out.items, .structured = structured };
}

/// Tool arguments arrive as a JSON string (OpenAI) or an object.
fn arguments(a: std.mem.Allocator, v: ?Value) Error!?Obj {
    switch (v orelse return null) {
        .null => return null,
        .object => |o| return o,
        .string => |s| {
            if (std.mem.trim(u8, s, " \t\r\n").len == 0) return null;
            const parsed = std.json.parseFromSliceLeaky(Value, a, s, .{ .parse_numbers = false }) catch return Error.InvalidToolArguments;
            return if (parsed == .object) parsed.object else Error.InvalidToolArguments;
        },
        else => return Error.InvalidToolArguments,
    }
}

fn array(o: Obj, key: []const u8) []const Value {
    const v = o.get(key) orelse return &.{};
    return if (v == .array) v.array.items else &.{};
}

pub fn fromOpenAi(a: std.mem.Allocator, root: Obj, out: *std.ArrayList(Msg)) Error!void {
    const messages = root.get("messages") orelse return Error.InvalidRequest;
    if (messages != .array or messages.array.items.len == 0) return Error.InvalidRequest;
    for (messages.array.items) |mv| {
        if (mv != .object) return Error.InvalidRequest;
        const m = mv.object;
        const role_s = str(m, "role") orelse return Error.InvalidRequest;
        const role: Role = if (std.mem.eql(u8, role_s, "developer")) .system else std.meta.stringToEnum(Role, role_s) orelse return Error.UnsupportedRole;
        var msg: Msg = .{ .role = role, .parts = try textParts(a, m.get("content")) };
        if (role == .assistant) {
            msg.reasoning = try reasoningPart(a, m.get("reasoning_content") orelse m.get("reasoning") orelse .null);
            var calls: std.ArrayList(Call) = .empty;
            for (array(m, "tool_calls")) |cv| {
                if (cv != .object) return Error.InvalidRequest;
                const f = if (cv.object.get("function")) |fv| (if (fv == .object) fv.object else cv.object) else cv.object;
                try calls.append(a, .{ .id = str(cv.object, "id"), .name = str(f, "name") orelse "", .args = try arguments(a, f.get("arguments")) });
            }
            msg.calls = calls.items;
        }
        if (role == .tool) msg.call_id = str(m, "tool_call_id") orelse str(m, "id");
        try out.append(a, msg);
    }
}

/// Claude Code's first system block, "x-anthropic-billing-header: ...; cch=...;", changes
/// from request to request: kept, no system prompt after it would be reused.
fn dropBilling(a: std.mem.Allocator, s: Value) Error!Value {
    if (s != .array) return s;
    var keep = std.json.Array.init(a);
    for (s.array.items) |b| {
        const t = if (b == .object) str(b.object, "text") orelse "" else "";
        if (!std.mem.startsWith(u8, t, "x-anthropic-billing-header:")) try keep.append(b);
    }
    return .{ .array = keep };
}

pub fn fromAnthropic(a: std.mem.Allocator, root: Obj, out: *std.ArrayList(Msg)) Error!void {
    const messages = root.get("messages") orelse return Error.InvalidRequest;
    if (messages != .array or messages.array.items.len == 0) return Error.InvalidRequest;
    if (root.get("system")) |s0| {
        const s = try dropBilling(a, s0);
        const empty = switch (s) {
            .string => |t| t.len == 0,
            .array => |arr| arr.items.len == 0,
            else => true,
        };
        if (!empty) try out.append(a, .{ .role = .system, .parts = try textParts(a, s) });
    }
    for (messages.array.items) |mv| {
        if (mv != .object) return Error.InvalidRequest;
        const m = mv.object;
        const role = std.meta.stringToEnum(Role, str(m, "role") orelse return Error.InvalidRequest) orelse return Error.UnsupportedRole;
        var texts: std.ArrayList(Part) = .empty;
        var calls: std.ArrayList(Call) = .empty;
        var thinking: std.ArrayList(u8) = .empty;
        var results: usize = 0;
        var split = false;
        switch (m.get("content") orelse Value{ .null = {} }) {
            .string => |t| try texts.append(a, .{ .text = t }),
            .array => |blocks| for (blocks.items) |bv| {
                if (bv != .object) return Error.InvalidRequest;
                const b = bv.object;
                const kind = str(b, "type") orelse return Error.InvalidRequest;
                if (std.mem.eql(u8, kind, "text")) {
                    try texts.append(a, .{ .text = str(b, "text") orelse "" });
                } else if (try imagePart(b)) |img| {
                    try texts.append(a, img);
                } else if (std.mem.eql(u8, kind, "thinking")) {
                    try thinking.appendSlice(a, str(b, "thinking") orelse "");
                } else if (std.mem.eql(u8, kind, "tool_use")) {
                    try calls.append(a, .{ .id = str(b, "id"), .name = str(b, "name") orelse "", .args = try arguments(a, b.get("input")) });
                } else if (std.mem.eql(u8, kind, "server_tool_use")) {
                    try calls.append(a, .{ .id = str(b, "id"), .name = srv.modelName(str(b, "name") orelse ""), .args = try arguments(a, b.get("input")) });
                } else if (srv.isResult(kind)) {
                    // the turn so far, then the result as a tool turn; the reply goes on after it
                    if (texts.items.len > 0 or calls.items.len > 0 or thinking.items.len > 0)
                        try out.append(a, .{ .role = role, .parts = texts.items, .calls = calls.items, .reasoning = .{ .text = thinking.items } });
                    try out.append(a, .{ .role = .tool, .call_id = str(b, "tool_use_id"), .parts = try a.dupe(Part, &.{.{ .text = try srv.resultText(a, b) }}) });
                    texts = .empty;
                    calls = .empty;
                    thinking = .empty;
                    split = true;
                } else if (std.mem.eql(u8, kind, "tool_result")) {
                    // results go first, as their own tool turns; any text follows as the user turn
                    var parts = try textParts(a, b.get("content"));
                    if (b.get("is_error")) |ie| if (ie == .bool and ie.bool) {
                        // a failed result renders as an error (the server-tool marker); absent or
                        // false stays byte-identical, so the prefix cache keeps matching
                        const marked = try a.alloc(Part, parts.len + 1);
                        marked[0] = .{ .text = "error: " };
                        @memcpy(marked[1..], parts);
                        parts = marked;
                    };
                    try out.append(a, .{ .role = .tool, .call_id = str(b, "tool_use_id"), .parts = parts });
                    results += 1;
                } else if (std.mem.eql(u8, kind, "document")) {
                    try texts.appendSlice(a, try documentParts(a, b));
                } else if (!std.mem.eql(u8, kind, "redacted_thinking")) return Error.UnsupportedContent;
            },
            else => return Error.InvalidRequest,
        }
        if (texts.items.len > 0 or calls.items.len > 0 or thinking.items.len > 0 or (results == 0 and !split)) {
            try out.append(a, .{ .role = role, .parts = texts.items, .calls = calls.items, .reasoning = .{ .text = thinking.items } });
        }
    }
}

pub fn anthropicEffort(root: Obj) Effort {
    // Claude Code: "output_config": {"effort": "low" | "medium" | "high" | "max"}
    if (root.get("output_config")) |o| {
        if (o == .object) {
            const map = std.StaticStringMap(Effort).initComptime(.{
                .{ "low", .low }, .{ "medium", .high }, .{ "high", .high }, .{ "xhigh", .xhigh }, .{ "max", .xhigh },
            });
            if (map.get(str(o.object, "effort") orelse "")) |e| return e;
        }
    }
    return .high;
}

/// Put each run of tool results in the order of the calls they answer, when every id resolves.
pub fn reorderToolResults(a: std.mem.Allocator, msgs: []Msg) Error!void {
    var calls: []const Call = &.{};
    var i: usize = 0;
    while (i < msgs.len) {
        if (msgs[i].role != .tool) {
            if (msgs[i].role == .assistant) calls = msgs[i].calls;
            i += 1;
            continue;
        }
        const start = i;
        while (i < msgs.len and msgs[i].role == .tool) i += 1;
        const run = msgs[start..i];
        const pos = try a.alloc(usize, run.len);
        const resolved = for (run, pos) |tm, *p| {
            const id = tm.call_id orelse break false;
            p.* = for (calls, 0..) |c, ci| {
                if (c.id != null and std.mem.eql(u8, c.id.?, id)) break ci;
            } else break false;
        } else true;
        if (!resolved) continue;
        for (1..run.len) |j| { // stable insertion sort
            var k = j;
            while (k > 0 and pos[k - 1] > pos[k]) : (k -= 1) {
                std.mem.swap(usize, &pos[k - 1], &pos[k]);
                std.mem.swap(Msg, &run[k - 1], &run[k]);
            }
        }
    }
}

test "Anthropic history: server-tool blocks become a call and a tool turn; tool_reference loads" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sealed = try srv.seal(a, "[1] Zig\nhttps://ziglang.org/\n\n");
    const body = try std.fmt.allocPrint(a,
        \\{{"messages":[{{"role":"user","content":"zig?"}},{{"role":"assistant","content":[{{"type":"text","text":"Searching."}},
        \\ {{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{{"query":"zig"}}}},
        \\ {{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[{{"type":"web_search_result","url":"https://ziglang.org/","title":"Zig","encrypted_content":"{s}"}}]}},
        \\ {{"type":"text","text":"Zig [1]."}}]}},
        \\ {{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t","content":[{{"type":"tool_reference","tool_name":"WebSearch"}}]}}]}}]}}
    , .{sealed});
    var msgs: std.ArrayList(Msg) = .empty;
    try fromAnthropic(a, (try std.json.parseFromSliceLeaky(Value, a, body, .{})).object, &msgs);
    const want = [_]Role{ .user, .assistant, .tool, .assistant, .tool };
    try std.testing.expectEqual(want.len, msgs.items.len);
    for (want, msgs.items) |r, m| try std.testing.expectEqual(r, m.role);
    try std.testing.expectEqualStrings("web_search", msgs.items[1].calls[0].name);
    try std.testing.expectEqualStrings("[1] Zig\nhttps://ziglang.org/\n\n", msgs.items[2].parts[0].text);
    try std.testing.expectEqualStrings("Zig [1].", msgs.items[3].parts[0].text);
    try std.testing.expectEqualStrings("Loaded tool: WebSearch\n", msgs.items[4].parts[0].text);
}
