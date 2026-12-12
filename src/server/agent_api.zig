//! /v1/messages and /v1/responses through zn's tool loop, when the request opts in with a
//! standard server-tool entry (srv_tools.zig): only web search and web fetch, each bound
//! by its entry; the client's own tools still go back to it. Results in each API's shape.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const http = @import("http.zig");
const agent = @import("agent.zig");
const chat = @import("../tok/chat.zig");
const tools = @import("../tools/tools.zig");
const srv_tools = @import("srv_tools.zig");
const srv_anthropic = @import("srv_anthropic.zig");
const srv_responses = @import("srv_responses.zig");
const turn_mode = @import("turn_mode.zig");
const chat_resp = @import("../tok/chat_resp.zig");
const Value = std.json.Value;
const Obj = std.json.ObjectMap;

/// Whether this request runs zn's tools: a server-tool entry zn answers. An all-built-ins
/// zinc_tools opt-in is refused here (prepare/serve: no result shape for non-free tools
/// on these APIs, and it must not bypass the owner's approval mode) — `wants` must still
/// route it so serve can answer 400 instead of silently rendering it plain.
pub fn wants(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8, api: chat.Api) bool {
    if (cfg.tools == null or api == .openai) return false;
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const root = turn_mode.bodyJson(arena.allocator(), req);
    return wantsWith(arena.allocator(), cfg, turn_mode.classifyWith(req, root), root, api);
}

/// wants, for a request classified and parsed already (`root`: its object, else null;
/// `a`: an arena).
pub fn wantsWith(a: std.mem.Allocator, cfg: http.ServerConfig, t: turn_mode.Turn, root: ?Value, api: chat.Api) bool {
    if (cfg.tools == null or api == .openai) return false;
    if (t.tools == .all) return true;
    const r = root orelse return false;
    const opt = srv_tools.parse(a, api, r.object) catch return true; // its 400
    return opt.any();
}

pub const Prepared = struct { reg: *const tools.tool.Registry, list: []Value };

/// The guard, the request's tools without the server-tool entries, and the opted-in
/// built-ins in the API's shape; `list` is what the grammar and the loop see. `opt` is the
/// turn's opt-in from the whole request (body + X-Zinc-Tools header); .all is refused:
/// srv_*.result shapes only web search/fetch results, and non-free built-ins must not
/// bypass settings mode (chatTurn keeps it) — /v1/chat/completions runs them instead.
pub fn prepare(a: std.mem.Allocator, api: chat.Api, rt: *const tools.Runtime, root: *Obj, opt: turn_mode.ApiTools) !Prepared {
    if (opt == .all) return error.ZincToolsUnsupportedHere;
    const opt_sr = try a.create(srv_tools.Opt);
    opt_sr.* = try srv_tools.parse(a, api, root.*);
    if (opt_sr.refused) return error.UnsupportedServerTool;
    const reg = try a.create(tools.tool.Registry);
    reg.* = try srv_tools.registry(a, &rt.reg, opt_sr);
    try guard(a, api, root);
    var kept: std.ArrayList(Value) = .empty;
    if (root.get("tools")) |t| if (t == .array) for (t.array.items) |x| if (srv_tools.kindOf(api, x) == null) try kept.append(a, x);
    for (reg.list.items) |t| if (!agent.hasTool(kept.items, t.name)) try kept.append(a, try srv_tools.shape(a, api, t));
    try root.put(a, "tools", .{ .array = std.json.Array.fromOwnedSlice(a, kept.items) });
    const list = if (api == .responses) try a.dupe(Value, try chat.requestTools(a, .responses, root.*)) else kept.items;
    return .{ .reg = reg, .list = list };
}

/// tools.guard first in the system prompt (Anthropic `system`, Responses `instructions`).
fn guard(a: std.mem.Allocator, api: chat.Api, root: *Obj) !void {
    const key = if (api == .anthropic) "system" else "instructions";
    const g = tools.guard.text;
    switch (root.get(key) orelse Value.null) {
        .string => |s| try root.put(a, key, .{ .string = try std.mem.concat(a, u8, &.{ g, "\n\n", s }) }),
        .array => |arr| {
            var b: Obj = .empty;
            try b.put(a, "type", .{ .string = "text" });
            try b.put(a, "text", .{ .string = g ++ "\n\n" });
            var list = std.json.Array.init(a);
            try list.append(.{ .object = b });
            try list.appendSlice(arr.items);
            try root.put(a, key, .{ .array = list });
        },
        else => try root.put(a, key, .{ .string = g }),
    }
}

/// Answer on `fd`: SSE when the body asks for a stream, else one JSON reply.
pub fn serve(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8, fd: libc.fd_t, api: chat.Api) void {
    const body = if (std.mem.indexOf(u8, req, "\r\n\r\n")) |o| req[o + 4 ..] else "";
    const stream = http.wantsStream(alloc, req);
    const opt = agent.optIn(alloc, req);
    if (opt == .all) return http.reportChatFailure(fd, api, error.ZincToolsUnsupportedHere, false, null);
    const r: agent.Request = .{ .body = body, .fd = fd, .api = api, .tools_opt = opt, .mode = agent.modeOf(alloc, req), .think_auto = agent.thinkOptIn(alloc, req) };
    if (api == .anthropic) {
        var out = srv_anthropic.Out.init(alloc, fd, stream);
        defer out.deinit();
        var o = agent.chatTurn(alloc, cfg, r, out.sink()) catch |e| return http.reportChatFailure(fd, api, e, out.headers and stream, http.frontFit());
        defer o.deinit();
        out.end(&o) catch {};
        return;
    }
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const root = std.json.parseFromSliceLeaky(Value, arena.allocator(), body, .{}) catch return http.reportChatFailure(fd, api, error.InvalidRequest, false, null);
    const obj = if (root == .object) root.object else Obj.empty;
    const flat = chat.requestTools(arena.allocator(), .responses, obj) catch &.{};
    var out: srv_responses.Out = undefined;
    out.init(alloc, fd, stream, .{ .array = std.json.Array.fromOwnedSlice(arena.allocator(), @constCast(flat)) }, chat_resp.namespaces(arena.allocator(), obj) catch &.{});
    defer out.deinit();
    var o = agent.chatTurn(alloc, cfg, r, out.sink()) catch |e| return http.reportChatFailure(fd, api, e, out.headers and stream, http.frontFit());
    defer o.deinit();
    out.end(&o) catch {};
}

test {
    _ = @import("srv_tools.zig");
    _ = @import("srv_anthropic.zig");
    _ = @import("srv_responses.zig");
    _ = @import("agent_api_test.zig");
}
