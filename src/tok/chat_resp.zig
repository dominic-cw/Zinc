//! OpenAI Responses API request (what Codex sends) -> the shared message list and tools.
const std = @import("std");
const pyjson = @import("pyjson.zig");
const m = @import("chat_msgs.zig");
const Value = std.json.Value;
const Obj = std.json.ObjectMap;
const Msg = m.Msg;
const Part = m.Part;
const Call = m.Call;
const Error = m.Error;

/// Our reasoning goes back to the client in `encrypted_content` behind this marker,
/// so the next request returns it verbatim.
pub const reasoning_tag = "zinc:";

fn str(o: Obj, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// Text of a content value: a string, or parts of type input_text / output_text / text.
fn texts(a: std.mem.Allocator, v: ?Value) Error![]const Part {
    const val = v orelse return &.{};
    var list: std.ArrayList(Part) = .empty;
    switch (val) {
        .null => {},
        .string => |s| try list.append(a, .{ .text = s }),
        .array => |arr| for (arr.items) |item| {
            if (item != .object) return Error.UnsupportedContent;
            const kind = str(item.object, "type") orelse "";
            if (try m.imagePart(item.object)) |img| {
                try list.append(a, img);
            } else if (std.mem.eql(u8, kind, "input_text") or std.mem.eql(u8, kind, "output_text") or std.mem.eql(u8, kind, "text")) {
                try list.append(a, .{ .text = str(item.object, "text") orelse "" });
            } else if (!std.mem.eql(u8, kind, "refusal")) return Error.UnsupportedContent;
        },
        else => return Error.UnsupportedContent,
    }
    return list.items;
}

fn reasoningText(a: std.mem.Allocator, o: Obj) Error![]const u8 {
    if (str(o, "encrypted_content")) |e| {
        if (std.mem.startsWith(u8, e, reasoning_tag)) return e[reasoning_tag.len..];
    }
    var out: std.ArrayList(u8) = .empty;
    for ([_][]const u8{ "content", "summary" }) |key| {
        const v = o.get(key) orelse continue;
        if (v != .array) continue;
        for (v.array.items) |p| {
            if (p != .object) continue;
            if (out.items.len > 0) try out.append(a, '\n');
            try out.appendSlice(a, str(p.object, "text") orelse "");
        }
        if (out.items.len > 0) break;
    }
    return out.items;
}

fn args(a: std.mem.Allocator, s: ?[]const u8) Error!?Obj {
    const t = std.mem.trim(u8, s orelse return null, " \t\r\n");
    if (t.len == 0) return null;
    const parsed = std.json.parseFromSliceLeaky(Value, a, t, .{ .parse_numbers = false }) catch return Error.InvalidToolArguments;
    return if (parsed == .object) parsed.object else Error.InvalidToolArguments;
}

/// The open assistant turn that reasoning and calls attach to, started on demand.
fn openAssistant(a: std.mem.Allocator, out: *std.ArrayList(Msg)) Error!*Msg {
    const n = out.items.len;
    if (n > 0 and out.items[n - 1].role == .assistant) return &out.items[n - 1];
    try out.append(a, .{ .role = .assistant });
    return &out.items[n];
}

pub fn fromResponses(a: std.mem.Allocator, root: Obj, out: *std.ArrayList(Msg)) Error!void {
    if (str(root, "previous_response_id")) |_| return Error.PreviousResponseUnsupported;
    const input0 = root.get("input") orelse return Error.InvalidRequest;
    if (input0 == .array and input0.array.items.len == 0) return Error.InvalidRequest;
    if (str(root, "instructions")) |s| {
        if (s.len > 0) try out.append(a, .{ .role = .system, .parts = try texts(a, .{ .string = s }) });
    }
    const input = input0;
    switch (input) {
        .string => try out.append(a, .{ .role = .user, .parts = try texts(a, input) }),
        .array => |items| for (items.items) |iv| {
            if (iv != .object) return Error.InvalidRequest;
            const it = iv.object;
            const kind = str(it, "type") orelse "message";
            if (std.mem.eql(u8, kind, "message")) {
                const role_s = str(it, "role") orelse return Error.InvalidRequest;
                const role: m.Role = if (std.mem.eql(u8, role_s, "developer")) .system else std.meta.stringToEnum(m.Role, role_s) orelse return Error.UnsupportedRole;
                const parts = try texts(a, it.get("content"));
                if (role == .assistant) {
                    const msg = try openAssistant(a, out);
                    if (msg.calls.len > 0) { // text after calls starts a new turn
                        try out.append(a, .{ .role = .assistant, .parts = parts });
                    } else msg.parts = try std.mem.concat(a, Part, &.{ msg.parts, parts });
                } else try out.append(a, .{ .role = role, .parts = parts });
            } else if (std.mem.eql(u8, kind, "reasoning")) {
                const n = out.items.len;
                const fresh = n == 0 or out.items[n - 1].role != .assistant or out.items[n - 1].parts.len > 0 or out.items[n - 1].calls.len > 0;
                if (fresh) try out.append(a, .{ .role = .assistant });
                out.items[out.items.len - 1].reasoning = .{ .text = try reasoningText(a, it) };
            } else if (std.mem.eql(u8, kind, "function_call") or std.mem.eql(u8, kind, "custom_tool_call")) {
                const msg = try openAssistant(a, out);
                var name = str(it, "name") orelse "";
                if (str(it, "namespace")) |ns| name = try std.fmt.allocPrint(a, "{s}{s}{s}", .{ ns, ns_sep, name });
                const call_args = if (std.mem.eql(u8, kind, "custom_tool_call")) blk: {
                    var o: Obj = .empty;
                    try o.put(a, "input", .{ .string = str(it, "input") orelse "" });
                    break :blk o;
                } else try args(a, str(it, "arguments"));
                msg.calls = try std.mem.concat(a, Call, &.{ msg.calls, &.{.{ .id = str(it, "call_id"), .name = name, .args = call_args }} });
            } else if (std.mem.eql(u8, kind, "function_call_output") or std.mem.eql(u8, kind, "custom_tool_call_output")) {
                const o = it.get("output") orelse Value{ .null = {} };
                const parts = if (o == .array) try texts(a, o) else switch (o) {
                    .string => try texts(a, o),
                    .null => &.{},
                    else => blk: {
                        var buf: std.ArrayList(u8) = .empty;
                        try pyjson.dumps(a, &buf, o);
                        break :blk try a.dupe(Part, &.{.{ .text = buf.items, .structured = true }});
                    },
                };
                try out.append(a, .{ .role = .tool, .call_id = str(it, "call_id"), .parts = parts });
            }
            // other items (web search calls, images, ...) carry nothing the model can use
        },
        .null => return Error.InvalidRequest, // no input at all: nothing to answer
        else => return Error.InvalidRequest,
    }
}

pub fn effort(root: Obj) m.Effort {
    const map = std.StaticStringMap(m.Effort).initComptime(.{
        .{ "none", .off },    .{ "minimal", .low }, .{ "low", .low },
        .{ "medium", .high }, .{ "high", .high },   .{ "xhigh", .xhigh },
    });
    if (root.get("reasoning")) |r| {
        if (r == .object) return map.get(str(r.object, "effort") orelse "high") orelse .high;
    }
    return .high;
}

/// Names of the request's namespace tools.
pub fn namespaces(a: std.mem.Allocator, root: Obj) Error![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    const tv = root.get("tools") orelse return &.{};
    if (tv != .array) return &.{};
    for (tv.array.items) |t| {
        if (t != .object or !std.mem.eql(u8, str(t.object, "type") orelse "", "namespace")) continue;
        try list.append(a, str(t.object, "name") orelse continue);
    }
    return list.items;
}

/// Namespaced tools are offered to the model as `namespace__tool`.
pub const ns_sep = "__";

/// Function tools in the chat-completions shape the template expects; namespaces are
/// flattened, and tools the model cannot use (web search, ...) dropped.
pub fn tools(a: std.mem.Allocator, root: Obj) Error![]const Value {
    var list: std.ArrayList(Value) = .empty;
    const tv = root.get("tools") orelse return &.{};
    if (tv != .array) return &.{};
    for (tv.array.items) |t| try addTool(a, &list, t, null);
    return list.items;
}

fn addTool(a: std.mem.Allocator, list: *std.ArrayList(Value), t: Value, ns: ?[]const u8) Error!void {
    if (t != .object) return;
    const kind = str(t.object, "type") orelse return;
    if (std.mem.eql(u8, kind, "namespace")) {
        if (ns != null) return; // namespaces do not nest
        const inner = t.object.get("tools") orelse return;
        if (inner != .array) return;
        for (inner.array.items) |x| try addTool(a, list, x, str(t.object, "name"));
        return;
    }
    const custom = std.mem.eql(u8, kind, "custom");
    if (!custom and !std.mem.eql(u8, kind, "function")) return;
    const base = str(t.object, "name") orelse return;
    var f: Obj = .empty;
    try f.put(a, "name", .{ .string = if (ns) |n| try std.fmt.allocPrint(a, "{s}{s}{s}", .{ n, ns_sep, base }) else base });
    try f.put(a, "description", t.object.get("description") orelse Value{ .string = "" });
    if (custom) { // freeform input: one string parameter
        const schema = std.json.parseFromSliceLeaky(Value, a, "{\"type\": \"object\", \"properties\": {\"input\": {\"type\": \"string\"}}, \"required\": [\"input\"]}", .{}) catch return Error.OutOfMemory;
        try f.put(a, "parameters", schema);
    } else try f.put(a, "parameters", t.object.get("parameters") orelse Value{ .object = .empty });
    var w: Obj = .empty;
    try w.put(a, "type", .{ .string = "function" });
    try w.put(a, "function", .{ .object = f });
    try list.append(a, .{ .object = w });
}

test "a Codex turn becomes system, user, assistant-with-calls and tool messages" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body =
        \\{"instructions":"be brief","reasoning":{"effort":"low"},
        \\ "tools":[{"type":"function","name":"exec_command","description":"run","parameters":{"type":"object"}},
        \\  {"type":"web_search"},{"type":"namespace","name":"mcp__x","tools":[{"type":"function","name":"go","parameters":{}}]}],
        \\ "input":[{"type":"message","role":"developer","content":[{"type":"input_text","text":"rules"}]},
        \\  {"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]},
        \\  {"type":"reasoning","summary":[],"encrypted_content":"zinc:let me look"},
        \\  {"type":"function_call","call_id":"c1","name":"exec_command","arguments":"{\"cmd\":\"ls\"}"},
        \\  {"type":"function_call","call_id":"c2","name":"exec_command","arguments":"{\"cmd\":\"pwd\"}"},
        \\  {"type":"function_call_output","call_id":"c1","output":"a b"},
        \\  {"type":"function_call_output","call_id":"c2","output":"/x"},
        \\  {"type":"message","role":"assistant","content":[{"type":"output_text","text":"done"}]}]}
    ;
    const root = (try std.json.parseFromSliceLeaky(Value, a, body, .{})).object;
    var msgs: std.ArrayList(Msg) = .empty;
    try fromResponses(a, root, &msgs);
    try std.testing.expectEqual(m.Effort.low, effort(root));
    const want = [_]m.Role{ .system, .system, .user, .assistant, .tool, .tool, .assistant };
    try std.testing.expectEqual(want.len, msgs.items.len);
    for (want, msgs.items) |r, msg| try std.testing.expectEqual(r, msg.role);
    try std.testing.expectEqualStrings("let me look", msgs.items[3].reasoning.text);
    try std.testing.expectEqual(@as(usize, 2), msgs.items[3].calls.len);
    try std.testing.expectEqualStrings("c2", msgs.items[3].calls[1].id.?);
    const ts = try tools(a, root);
    try std.testing.expectEqual(@as(usize, 2), ts.len);
    try std.testing.expectEqualStrings("mcp__x__go", ts[1].object.get("function").?.object.get("name").?.string);
}

test "previous_response_id is refused and a missing or empty input is invalid" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var msgs: std.ArrayList(Msg) = .empty;
    const with_prev = (try std.json.parseFromSliceLeaky(Value, a, "{\"previous_response_id\":\"resp_x\",\"input\":\"hi\"}", .{})).object;
    try std.testing.expectError(Error.PreviousResponseUnsupported, fromResponses(a, with_prev, &msgs));
    const null_prev = (try std.json.parseFromSliceLeaky(Value, a, "{\"previous_response_id\":null,\"input\":\"hi\"}", .{})).object;
    try fromResponses(a, null_prev, &msgs);
    try std.testing.expectEqual(@as(usize, 1), msgs.items.len);
    msgs.clearRetainingCapacity();
    const no_input = (try std.json.parseFromSliceLeaky(Value, a, "{}", .{})).object;
    try std.testing.expectError(Error.InvalidRequest, fromResponses(a, no_input, &msgs));
    const empty_input = (try std.json.parseFromSliceLeaky(Value, a, "{\"input\":[]}", .{})).object;
    try std.testing.expectError(Error.InvalidRequest, fromResponses(a, empty_input, &msgs));
}
