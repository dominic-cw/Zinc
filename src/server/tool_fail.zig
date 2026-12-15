//! Tool-call failure kinds: every dropped or failed call counts once, logs one
//! server line (`zn: tool call failed ...`), and carries the error text the
//! model (harness loop) or client sees instead of silence.
const std = @import("std");

pub const Kind = enum { unparseable, unknown_tool, schema_mismatch, truncated, in_thinking };

pub fn counts() [5]u64 {
    const out = [_]*std.atomic.Value(u64){ &n_unparseable, &n_unknown, &n_schema, &n_truncated, &n_thinking };
    var r: [5]u64 = undefined;
    for (out, &r) |c, *v| v.* = c.load(.monotonic);
    return r;
}

var n_unparseable: std.atomic.Value(u64) = .init(0);
var n_unknown: std.atomic.Value(u64) = .init(0);
var n_schema: std.atomic.Value(u64) = .init(0);
var n_truncated: std.atomic.Value(u64) = .init(0);
var n_thinking: std.atomic.Value(u64) = .init(0);

fn counter(k: Kind) *std.atomic.Value(u64) {
    return switch (k) {
        .unparseable => &n_unparseable,
        .unknown_tool => &n_unknown,
        .schema_mismatch => &n_schema,
        .truncated => &n_truncated,
        .in_thinking => &n_thinking,
    };
}

/// Count one failure and write its one log line. `detail`: the tool name or the
/// reason, as available (may be empty).
pub fn note(k: Kind, detail: []const u8) void {
    _ = counter(k).fetchAdd(1, .monotonic);
    if (@import("builtin").is_test) return;
    std.debug.print("zn: tool call failed ({s}) {s}\n", .{ @tagName(k), detail });
}

/// The error text for a failure the loop feeds back to the model.
pub fn message(a: std.mem.Allocator, k: Kind, name: []const u8, detail: []const u8, available: []const []const u8) ![]u8 {
    const list = try join(a, available);
    defer a.free(list);
    return switch (k) {
        .unknown_tool => try std.fmt.allocPrint(a, "error: no tool named '{s}'; available: {s}. Use one of those names exactly.", .{ name, list }),
        .schema_mismatch => try std.fmt.allocPrint(a, "error: arguments for '{s}' do not match its schema ({s}); fix the arguments and call it again. Available: {s}.", .{ name, detail, list }),
        .unparseable => try std.fmt.allocPrint(a, "error: that tool call could not be parsed; write it as <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>. Available: {s}.", .{list}),
        .truncated => try std.fmt.allocPrint(a, "error: that tool call was cut off before it finished; write the complete call again, shorter if needed. Available: {s}.", .{list}),
        .in_thinking => try std.fmt.allocPrint(a, "error: that tool call was inside <think> reasoning, so it never ran; put tool calls after </think>. Available: {s}.", .{list}),
    };
}

fn join(a: std.mem.Allocator, names: []const []const u8) ![]u8 {
    if (names.len == 0) return a.dupe(u8, "none");
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    for (names, 0..) |n, i| {
        if (i > 0) try out.appendSlice(a, ", ");
        try out.appendSlice(a, n);
    }
    return out.toOwnedSlice(a);
}

test "each kind counts once and its message names the tool and the available ones" {
    const a = std.testing.allocator;
    const kinds = [_]Kind{ .unparseable, .unknown_tool, .schema_mismatch, .truncated, .in_thinking };
    const before = counts();
    for (kinds) |k| note(k, "x");
    const after = counts();
    for (kinds, 0..) |k, i| {
        try std.testing.expectEqual(before[i] + 1, after[i]);
        _ = k;
    }
    const m = try message(a, .unknown_tool, "reed_file", "", &.{ "read_file", "run_code" });
    defer a.free(m);
    try std.testing.expect(std.mem.indexOf(u8, m, "no tool named 'reed_file'") != null);
    try std.testing.expect(std.mem.indexOf(u8, m, "read_file") != null);
    try std.testing.expect(std.mem.endsWith(u8, m, "exactly."));
    const t = try message(a, .in_thinking, "", "", &.{});
    defer a.free(t);
    try std.testing.expect(std.mem.indexOf(u8, t, "</think>") != null);
}
