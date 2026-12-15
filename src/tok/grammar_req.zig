//! A chat request's constraint: response_format (OpenAI), text.format (Responses),
//! output_format (Anthropic), tools and tool_choice in each API's shape.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const bpe = @import("bpe.zig");
const schema = @import("grammar_schema.zig");
const gc = @import("grammar_constraint.zig");
pub const Vocab = @import("grammar_vocab.zig").Vocab;
const Api = @import("chat_msgs.zig").Api;
const Value = std.json.Value;
const Obj = std.json.ObjectMap;
const field = schema.field;

pub const Spec = struct { mode: gc.Mode, g: schema.Grammar };

fn str(v: ?Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

const Choice = union(enum) { none, auto, required, tool: []const u8 };

fn toolChoice(root: Obj) !Choice {
    const v = root.get("tool_choice") orelse return .auto;
    switch (v) {
        .null => return .auto,
        .string => |s| {
            if (std.mem.eql(u8, s, "none")) return .none;
            if (std.mem.eql(u8, s, "auto")) return .auto;
            if (std.mem.eql(u8, s, "required") or std.mem.eql(u8, s, "any")) return .required;
            return error.InvalidToolChoice;
        },
        .object => {
            // OpenAI {type:function, function:{name}}; Responses {type:function, name};
            // Anthropic {type: auto|any|tool|none, name}
            const t = str(v.object.get("type")) orelse return error.InvalidToolChoice;
            if (std.mem.eql(u8, t, "auto")) return .auto;
            if (std.mem.eql(u8, t, "none")) return .none;
            if (std.mem.eql(u8, t, "any") or std.mem.eql(u8, t, "required")) return .required;
            const name = str(field(v.object.get("function"), "name")) orelse str(v.object.get("name")) orelse return error.InvalidToolChoice;
            return .{ .tool = name };
        },
        else => return error.InvalidToolChoice,
    }
}

/// Whether tool calls may reach the client, and whether at most one may: the choice
/// plus the parallel flags. Parsed off the request root; invalid choice shapes are
/// the grammar's 400, so this tolerates them (an auto that emits no call limit).
pub const ToolPolicy = struct { no_tools: bool = false, single_call: bool = false };

pub fn toolPolicy(root: ?Obj) ToolPolicy {
    const r = root orelse return .{};
    const choice = toolChoice(r) catch .auto;
    var p: ToolPolicy = .{};
    if (choice == .none) p.no_tools = true;
    // OpenAI/Responses parallel_tool_calls:false; Anthropic tool_choice.disable_parallel_tool_use:true
    if (r.get("parallel_tool_calls")) |v| if (v == .bool and !v.bool) {
        p.single_call = true;
    };
    if (r.get("tool_choice")) |v| if (v == .object) {
        if (v.object.get("disable_parallel_tool_use")) |d| if (d == .bool and d.bool) {
            p.single_call = true;
        };
    };
    return p;
}

/// The JSON format asked for: null for none, else the schema (null schema: any JSON).
fn format(api: Api, root: Obj) !?struct { schema: ?Value, object: bool = false } {
    const f = switch (api) {
        .openai => root.get("response_format"),
        .responses => field(root.get("text"), "format"),
        .anthropic => root.get("output_format"),
    } orelse return null;
    if (f == .null) return null;
    const t = str(field(f, "type")) orelse return error.InvalidResponseFormat;
    if (std.mem.eql(u8, t, "text")) return null;
    if (std.mem.eql(u8, t, "json_object")) return .{ .schema = null, .object = true };
    if (!std.mem.eql(u8, t, "json_schema")) return error.InvalidResponseFormat;
    // OpenAI nests it under json_schema; Responses and Anthropic put it beside type
    const s = field(field(f, "json_schema"), "schema") orelse field(f, "schema") orelse return error.InvalidResponseFormat;
    return .{ .schema = s };
}

/// Constrain tool calls when the client did not ask for it (tool_choice auto). Off by default.
pub var auto_tools = false;

/// What the request constrains, if anything. `tools` is the list the prompt shows.
pub fn spec(arena: std.mem.Allocator, api: Api, root: Obj, tools: []const Value) !?Spec {
    const choice = try toolChoice(root);
    const json = try format(api, root);
    if (tools.len > 0) switch (choice) {
        .required => return .{ .mode = .tools_required, .g = try schema.fromTools(arena, tools, null) },
        .tool => |name| return .{ .mode = .tools_required, .g = try schema.fromTools(arena, tools, name) },
        // not asked for: unconstrained unless switched on (zn serve --tool-grammar). On by default
        // it steered Claude Code and pi into the wrong tool and forced optional args (2026-12-09
        // A/B: 0/3 passed with it, 3/3 without). Tools over 64 also go unconstrained, no 400.
        .auto => if (json == null and auto_tools) return if (schema.fromTools(arena, tools, null)) |g| .{ .mode = .tools_auto, .g = g } else |e| switch (e) {
            error.OutOfMemory => e,
            else => null,
        },
        .none => {},
    };
    if (json) |j| {
        // tool calls stay possible beside the format (auto): the root takes either
        const with = if (choice == .auto) tools else &.{};
        var g = try schema.fromSchemaAndTools(arena, j.schema, with);
        if (j.object) g.root = schema.any_obj_node;
        return .{ .mode = .json, .g = g };
    }
    return null;
}

/// One request's constraint and the memory its grammar lives in.
pub const Active = struct {
    arena: std.heap.ArenaAllocator,
    c: gc.Constraint,
    own: ?*Vocab = null,

    pub fn deinit(a: *Active, gpa: std.mem.Allocator) void {
        a.c.deinit();
        if (a.own) |v| {
            v.deinit();
            gpa.destroy(v);
        }
        a.arena.deinit();
        gpa.destroy(a);
    }
};

/// The request's constraint, or null when it asks for none. `shared` is the server's trie
/// (serve builds it at start); without one the request builds its own.
pub fn start(gpa: std.mem.Allocator, tok: *const bpe.Tokenizer, shared: ?*const Vocab, rows: usize, api: Api, root: ?Obj, tools: []const Value, thinking: bool, stops: [2]u32) !?*Active {
    const r = root orelse return null;
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const sp = (spec(arena.allocator(), api, r, tools) catch return error.InvalidResponseFormat) orelse {
        arena.deinit();
        return null;
    };
    const g = try arena.allocator().create(schema.Grammar);
    g.* = sp.g;
    const a = try gpa.create(Active);
    errdefer gpa.destroy(a);
    a.* = .{ .arena = arena, .c = undefined };
    const v = shared orelse blk: {
        const own = try gpa.create(Vocab);
        errdefer gpa.destroy(own);
        own.* = try Vocab.init(gpa, tok, rows);
        a.own = own;
        break :blk own;
    };
    errdefer if (a.own) |o| {
        o.deinit();
        gpa.destroy(o);
    };
    a.c = try gc.Constraint.init(gpa, v, tok, g, sp.mode, thinking, stops);
    a.c.batch = libc.getenv("ZINC_NO_FORCED_BATCH") == null; // A/B: forced tokens one step each
    return a;
}

test "request shapes: response_format, text.format, output_format, tool_choice" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const P = struct {
        fn mode(al: std.mem.Allocator, api: Api, body: []const u8) !?gc.Mode {
            const v = try std.json.parseFromSliceLeaky(Value, al, body, .{});
            const tools = if (v.object.get("tools")) |t| t.array.items else &.{};
            const s = try spec(al, api, v.object, tools) orelse return null;
            return s.mode;
        }
    };
    const tool_list = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]";
    const tool = tool_list;
    try std.testing.expectEqual(@as(?gc.Mode, null), try P.mode(a, .openai, "{}"));
    try std.testing.expectEqual(@as(?gc.Mode, .json), try P.mode(a, .openai, "{\"response_format\":{\"type\":\"json_object\"}}"));
    {
        // json_object is an object; tools beside a format stay callable
        const v = try std.json.parseFromSliceLeaky(Value, a, "{\"response_format\":{\"type\":\"json_object\"}," ++ tool_list ++ "}", .{});
        const s = (try spec(a, .openai, v.object, v.object.get("tools").?.array.items)).?;
        try std.testing.expectEqual(gc.Mode.json, s.mode);
        try std.testing.expectEqual(schema.any_obj_node, s.g.root);
        try std.testing.expectEqual(@as(usize, 1), s.g.tools.items.len);
    }
    try std.testing.expectEqual(@as(?gc.Mode, .json), try P.mode(a, .openai, "{\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"schema\":{\"type\":\"object\"}}}}"));
    try std.testing.expectEqual(@as(?gc.Mode, .json), try P.mode(a, .responses, "{\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"x\",\"schema\":{\"type\":\"integer\"}}}}"));
    try std.testing.expectEqual(@as(?gc.Mode, .json), try P.mode(a, .anthropic, "{\"output_format\":{\"type\":\"json_schema\",\"schema\":{\"type\":\"integer\"}}}"));
    try std.testing.expectEqual(@as(?gc.Mode, null), try P.mode(a, .openai, "{\"response_format\":{\"type\":\"text\"}}"));
    try std.testing.expectEqual(@as(?gc.Mode, null), try P.mode(a, .openai, "{" ++ tool ++ "}"));
    auto_tools = true;
    defer auto_tools = false;
    try std.testing.expectEqual(@as(?gc.Mode, .tools_auto), try P.mode(a, .openai, "{" ++ tool ++ "}"));
    try std.testing.expectEqual(@as(?gc.Mode, null), try P.mode(a, .openai, "{\"tool_choice\":\"none\"," ++ tool ++ "}"));
    try std.testing.expectEqual(@as(?gc.Mode, .tools_required), try P.mode(a, .openai, "{\"tool_choice\":\"required\"," ++ tool ++ "}"));
    try std.testing.expectEqual(@as(?gc.Mode, .tools_required), try P.mode(a, .openai, "{\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"f\"}}," ++ tool ++ "}"));
    try std.testing.expectEqual(@as(?gc.Mode, .tools_required), try P.mode(a, .anthropic, "{\"tool_choice\":{\"type\":\"tool\",\"name\":\"f\"}," ++ tool ++ "}"));
    try std.testing.expectEqual(@as(?gc.Mode, .tools_required), try P.mode(a, .anthropic, "{\"tool_choice\":{\"type\":\"any\"}," ++ tool ++ "}"));
    try std.testing.expectError(error.NoSuchTool, P.mode(a, .openai, "{\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"g\"}}," ++ tool ++ "}"));
    try std.testing.expectError(error.InvalidResponseFormat, P.mode(a, .openai, "{\"response_format\":{\"type\":\"yaml\"}}"));
    // tool policy: none drops calls; the parallel flags cap at one
    const pol = struct {
        fn of(al: std.mem.Allocator, body: []const u8) !ToolPolicy {
            const v = try std.json.parseFromSliceLeaky(Value, al, body, .{});
            return toolPolicy(v.object);
        }
    };
    try std.testing.expectEqual(ToolPolicy{}, try pol.of(a, "{}"));
    try std.testing.expectEqual(ToolPolicy{ .no_tools = true }, try pol.of(a, "{\"tool_choice\":\"none\"}"));
    try std.testing.expectEqual(ToolPolicy{ .no_tools = true }, try pol.of(a, "{\"tool_choice\":{\"type\":\"none\"}}"));
    try std.testing.expectEqual(ToolPolicy{ .single_call = true }, try pol.of(a, "{\"parallel_tool_calls\":false}"));
    try std.testing.expectEqual(ToolPolicy{ .single_call = true }, try pol.of(a, "{\"tool_choice\":{\"type\":\"auto\",\"disable_parallel_tool_use\":true}}"));
    try std.testing.expectEqual(ToolPolicy{}, try pol.of(a, "{\"parallel_tool_calls\":true,\"tool_choice\":{\"type\":\"auto\",\"disable_parallel_tool_use\":false}}"));
    try std.testing.expectEqual(ToolPolicy{ .no_tools = true, .single_call = true }, try pol.of(a, "{\"tool_choice\":\"none\",\"parallel_tool_calls\":false}"));
}
