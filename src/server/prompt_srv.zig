//! Zinc's system prompt in serve: a chat's system turns (sys_prompt.zig), GET
//! /zinc/system-prompt, and the /v1/chat/completions opt-in (settings prompt.api).
const std = @import("std");
const http = @import("http.zig");
const sys_prompt = @import("sys_prompt.zig");
const settings_api = @import("settings_api.zig");
const runtime_info = @import("runtime_info.zig");
const cs = @import("conv_store.zig");
const agent = @import("agent.zig");
const Value = std.json.Value;

/// A chat's system turns: the stable text, then the runtime block ("" when off).
pub const Parts = struct { system: []const u8 = "", runtime: []const u8 = "" };

pub fn forChat(a: std.mem.Allocator, cfg: http.ServerConfig, o: sys_prompt.Options, tools_on: bool, started_ms: i64) !Parts {
    const system = try sys_prompt.stable(a, o, tools_on);
    if (!o.enabled) return .{ .system = system };
    return .{ .system = system, .runtime = try sys_prompt.runtime(a, .{
        .started_ms = started_ms,
        .zone = runtime_info.zone(a, started_ms),
        .tools = if (tools_on) try builtins(a, cfg) else &.{},
        .machine = cfg.machine,
    }) };
}

/// zn's tools by name (built-ins and MCP's).
fn builtins(a: std.mem.Allocator, cfg: http.ServerConfig) ![]const []const u8 {
    const rt = cfg.tools orelse return &.{};
    var out: std.ArrayList([]const u8) = .empty;
    for (rt.reg.list.items) |t| try out.append(a, t.name);
    return out.items;
}

/// When a conversation started: its first user message's time, else its creation.
pub fn startedMs(msgs: []const Value, created: i64) i64 {
    for (msgs) |m| if (std.mem.eql(u8, cs.str(m.object, "role") orelse "", "user")) {
        if (m.object.get("time")) |t| if (t == .integer) return t.integer;
        break;
    };
    return created;
}

/// The saved settings (defaults without a home).
pub fn saved(a: std.mem.Allocator, cfg: http.ServerConfig) settings_api.Settings {
    const h = cfg.home orelse return .{};
    return settings_api.load(a, cfg.io.?, h);
}

/// GET /zinc/system-prompt: what a new chat gets now, and the built-in text.
pub fn handle(a: std.mem.Allocator, cfg: http.ServerConfig, method: []const u8, path: []const u8) !?settings_api.Reply {
    if (!std.mem.eql(u8, path, "/zinc/system-prompt") or !std.mem.eql(u8, method, "GET")) return null;
    const s = saved(a, cfg);
    const p = try forChat(a, cfg, settings_api.promptOptions(s), cfg.tools != null and s.tools.enabled, cs.nowMs());
    return .{ .status = "200 OK", .body = try std.json.Stringify.valueAlloc(a, .{ .default = sys_prompt.base, .system = p.system, .runtime = p.runtime }, .{}) };
}

/// POST /v1/chat/completions: an API turn gets no Zinc prompt (turn_mode.zig), so this is
/// gone from the request path (kept only for its tests). The saved `prompt.api` setting is
/// ignored on /v1; a client that wants tools opts in per request (docs/29).
pub fn forApi(a: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8) !?[]u8 {
    _ = a;
    _ = cfg;
    _ = req;
    return null;
}

/// A function tool's name, or a server-tool entry's type ("web_search").
fn toolName(t: Value) ?[]const u8 {
    if (t != .object) return null;
    if (t.object.get("function")) |f| if (f == .object) if (f.object.get("name")) |n| if (n == .string) return n.string;
    if (t.object.get("type")) |ty| if (ty == .string and std.mem.startsWith(u8, ty.string, "web_search")) return "web_search";
    return null;
}

/// The headers with Content-Length set for `body`, then the body.
fn withBody(a: std.mem.Allocator, head: []const u8, body: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var it = std.mem.splitSequence(u8, head, "\r\n");
    while (it.next()) |l| {
        if (std.ascii.startsWithIgnoreCase(l, "content-length:")) continue;
        try out.appendSlice(a, l);
        try out.appendSlice(a, "\r\n");
    }
    try out.print(a, "Content-Length: {d}\r\n\r\n{s}", .{ body.len, body });
    return out.items;
}

test "/v1: an API turn gets no Zinc prompt, whatever the saved settings" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cfg: http.ServerConfig = .{ .io = io, .home = home, .machine = "Test box" };
    const body = "{\"messages\":[{\"role\":\"system\",\"content\":\"Mine.\"},{\"role\":\"user\",\"content\":\"hi\"}]}";
    const req = try std.fmt.allocPrint(a, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\ncontent-length: {d}\r\n\r\n{s}", .{ body.len, body });
    try std.testing.expect(try forApi(a, cfg, req) == null);
    _ = try settings_api.handle(a, io, home, "PUT", "/zinc/settings", "{\"prompt\":{\"api\":true}}", null, .{});
    try std.testing.expect(try forApi(a, cfg, req) == null); // prompt.api no longer reaches /v1
    try std.testing.expect(try forApi(a, cfg, "GET /v1/models HTTP/1.1\r\n\r\n") == null);
}

test "a conversation's start: its first user message's time" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u = try cs.message(a, "m1", "user", "hi");
    try u.object.put(a, "time", .{ .integer = 1234 });
    try std.testing.expectEqual(@as(i64, 1234), startedMs(&.{u}, 99));
    try std.testing.expectEqual(@as(i64, 99), startedMs(&.{}, 99));
}

test "the switch: off sends no prompt and no runtime block; the tools' rules stay with tools on" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ms = 1796756580_000;
    const off = try forChat(a, .{}, .{ .enabled = false }, false, ms);
    try std.testing.expectEqualStrings("", off.system);
    try std.testing.expectEqualStrings("", off.runtime);
    const tools_on = try forChat(a, .{}, .{ .enabled = false, .instructions = "Hi" }, true, ms);
    try std.testing.expectEqualStrings(@import("../tools/guard.zig").text ++ "\n\nHi", tools_on.system);
    try std.testing.expectEqualStrings("", tools_on.runtime);
    const on = try forChat(a, .{ .machine = "Box" }, .{}, false, ms);
    try std.testing.expect(std.mem.indexOf(u8, on.runtime, "\nCurrent date and time: ") != null and std.mem.endsWith(u8, on.runtime, "\nMachine: Box"));
    // GET /zinc/system-prompt follows the saved switch
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cfg: http.ServerConfig = .{ .io = io, .home = home };
    try std.testing.expect(std.mem.indexOf(u8, (try handle(a, cfg, "GET", "/zinc/system-prompt")).?.body, "\"runtime\":\"Runtime facts") != null);
    _ = try settings_api.handle(a, io, home, "PUT", "/zinc/settings", "{\"prompt\":{\"enabled\":false}}", null, .{});
    const got = (try handle(a, cfg, "GET", "/zinc/system-prompt")).?.body;
    try std.testing.expect(std.mem.indexOf(u8, got, "\"system\":\"\",\"runtime\":\"\"") != null);
    try std.testing.expect(try handle(a, cfg, "PUT", "/zinc/system-prompt") == null);
}
