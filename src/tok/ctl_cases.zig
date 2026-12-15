//! The control-tag cases (testdata/ctl_cases.json, made by tools/golden/make_ctl_cases.py
//! from the vendor's tokenizer and parser): replies in real Qwen4 ids whose ordinary text
//! spells the tags, and what parse_assistant_response_ids makes of them. Tests only.
const std = @import("std");
const bpe = @import("bpe.zig");

pub const json = @embedFile("../testdata/ctl_cases.json");

pub const Call = struct { name: []const u8, arguments: std.json.Value };

pub const Case = struct {
    name: []const u8,
    /// the prompt ends inside <think>
    thinking: bool,
    ids: []const u32,
    expect: struct { reasoning_content: ?[]const u8, content: ?[]const u8, tool_calls: []const Call },
};

/// A tokenizer.json with only the cases' tokens, at their real ids.
pub fn tokenizer(gpa: std.mem.Allocator) !bpe.Tokenizer {
    return bpe.Tokenizer.loadHuggingFaceJson(gpa, json);
}

pub fn cases(arena: std.mem.Allocator) ![]const Case {
    const File = struct { cases: []const Case };
    return (try std.json.parseFromSliceLeaky(File, arena, json, .{ .ignore_unknown_fields = true })).cases;
}

pub const GotCall = struct { name: []const u8, arguments: []const u8 };

/// What a consumer made of a case: reasoning, answer text, calls (arguments as JSON).
pub const Got = struct {
    reasoning: []const u8 = "",
    content: []const u8 = "",
    calls: []const GotCall = &.{},
};

/// `got` agrees with the reference parse of the same ids (ends trimmed: emitters trim
/// whitespace differently; the bug class this guards loses or moves whole spans).
pub fn expectMatches(arena: std.mem.Allocator, c: Case, got: Got) !void {
    errdefer std.debug.print("case \"{s}\": reasoning \"{s}\" content \"{s}\" calls {d}\n", .{ c.name, got.reasoning, got.content, got.calls.len });
    const ws = " \t\r\n";
    try std.testing.expectEqualStrings(std.mem.trim(u8, c.expect.reasoning_content orelse "", ws), std.mem.trim(u8, got.reasoning, ws));
    try std.testing.expectEqualStrings(std.mem.trim(u8, c.expect.content orelse "", ws), std.mem.trim(u8, got.content, ws));
    try std.testing.expectEqual(c.expect.tool_calls.len, got.calls.len);
    for (c.expect.tool_calls, got.calls) |want, have| {
        try std.testing.expectEqualStrings(want.name, have.name);
        const args = try std.json.parseFromSliceLeaky(std.json.Value, arena, have.arguments, .{});
        try std.testing.expectEqual(want.arguments.object.count(), args.object.count());
        var it = want.arguments.object.iterator();
        while (it.next()) |kv| try std.testing.expectEqualStrings(kv.value_ptr.string, args.object.get(kv.key_ptr.*).?.string);
    }
}

test "the fixture has every token its cases use" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var tok = try tokenizer(std.testing.allocator);
    defer tok.deinit();
    try std.testing.expect(tok.byte_level_unicode);
    for (try cases(arena.allocator())) |c| for (c.ids) |id| try std.testing.expect(tok.tokenBytes(id).len > 0);
}
