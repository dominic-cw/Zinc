//! Harness turn or API turn (docs/29): the one place that decides. /v1/* is an API turn:
//! render exactly what the client sent; Zinc's prompt, runtime block, built-in tools and
//! prefetch reach it only on an explicit opt-in. /zinc/conversations* (web UI, zn chat via
//! the conversations API) is a harness turn: everything Zinc adds is on.
const std = @import("std");
const chat = @import("../tok/chat.zig");
const Value = std.json.Value;

pub const Mode = enum { harness, api };

/// An API turn's opt-in to Zinc's built-in tools.
pub const ApiTools = enum { none, search_only, all };

pub const Turn = struct {
    mode: Mode = .api,
    tools: ApiTools = .none,
    api: ?chat.Api = null,
    /// API opt-in to Zinc Auto thinking (`X-Zinc-Think: auto`); harness turns always may.
    think_auto: bool = false,
};

/// What a turn may add to the client's own messages (the split, as a table).
pub const Features = struct {
    zinc_prompt: bool,
    runtime_block: bool,
    builtin_tools: bool,
    tool_guard: bool,
    prefetch_urls: bool,
    read_ahead_drafts: bool,
    auto_compaction: bool,
    auto_thinking: bool,
    /// Looping-reply guard (tok/repeat_guard.zig): the reply ends; an API turn says length.
    repeat_guard: bool,
    /// Doom guard: the agent loop stops a tool call that keeps failing (it adds a note).
    doom_guard: bool,
    /// Harness turn (loop Env.harness): unknown/bad calls are counted and fed
    /// back as tool errors; API turns route unknown names to the client.
    harness: bool = false,
    /// Zinc's Qwen sampling defaults fill unset fields.
    zinc_defaults: bool,
};

pub fn features(t: Turn) Features {
    return switch (t.mode) {
        .harness => .{ .zinc_prompt = true, .runtime_block = true, .builtin_tools = true, .tool_guard = true, .prefetch_urls = true, .read_ahead_drafts = true, .auto_compaction = true, .auto_thinking = true, .repeat_guard = true, .doom_guard = true, .harness = true, .zinc_defaults = true },
        .api => .{
            .zinc_prompt = false,
            .runtime_block = false,
            .builtin_tools = t.tools != .none,
            .tool_guard = t.tools != .none,
            .prefetch_urls = false,
            .read_ahead_drafts = false,
            .auto_compaction = false,
            .auto_thinking = t.think_auto,
            .repeat_guard = true,
            .doom_guard = false,
            .zinc_defaults = false,
        },
    };
}

fn route(req: []const u8) struct { method: []const u8, path: []const u8 } {
    const line = std.mem.sliceTo(req, '\r');
    var it = std.mem.splitScalar(u8, line, ' ');
    const method = it.next() orelse "";
    const target = std.mem.sliceTo(it.next() orelse "", '?');
    return .{ .method = method, .path = target };
}

/// The request line and opt-in of a raw HTTP request (body and headers included); an API
/// route's body is parsed once, in `a`.
pub fn classify(a: std.mem.Allocator, req: []const u8) Turn {
    return classifyWith(req, if (apiOf(route(req)) != null) bodyJson(a, req) else null);
}

/// classify with the body parsed already (`root`: bodyJson's object, else null).
pub fn classifyWith(req: []const u8, root: ?Value) Turn {
    const r = route(req);
    if (std.mem.startsWith(u8, r.path, "/zinc/conversations")) return .{ .mode = .harness };
    const api = apiOf(r) orelse return .{};
    return .{ .mode = if (headerMode(req)) .harness else .api, .tools = apiTools(req, root), .api = api, .think_auto = thinkAuto(req) };
}

fn apiOf(r: anytype) ?chat.Api {
    if (!std.mem.eql(u8, r.method, "POST")) return null;
    if (std.mem.eql(u8, r.path, "/v1/chat/completions")) return .openai;
    if (std.mem.eql(u8, r.path, "/v1/messages")) return .anthropic;
    if (std.mem.eql(u8, r.path, "/v1/responses")) return .responses;
    return null;
}

/// `X-Zinc-Think: auto` (zn claude sends it): the client opts in to Zinc Auto thinking.
pub fn thinkAuto(req: []const u8) bool {
    const head = std.mem.sliceTo(req, '\r');
    var it = std.mem.splitSequence(u8, req[0 .. std.mem.indexOf(u8, req, "\r\n\r\n") orelse head.len], "\r\n");
    _ = it.next();
    while (it.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, line[0..colon], " "), "x-zinc-think")) continue;
        const v = std.mem.trim(u8, line[colon + 1 ..], " \t");
        return std.ascii.eqlIgnoreCase(v, "auto");
    }
    return false;
}

/// Body JSON, or null (bad/absent). Parsed in `a` (an arena at the call sites).
pub fn bodyJson(a: std.mem.Allocator, req: []const u8) ?Value {
    const off = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return null;
    const v = std.json.parseFromSliceLeaky(Value, a, req[off + 4 ..], .{}) catch return null;
    return if (v == .object) v else null;
}

fn headerValue(req: []const u8, name: []const u8) ?[]const u8 {
    const head = std.mem.sliceTo(req, '\r');
    var it = std.mem.splitSequence(u8, req[0 .. std.mem.indexOf(u8, req, "\r\n\r\n") orelse head.len], "\r\n");
    _ = it.next();
    while (it.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, line[0..colon], " "), name)) continue;
        return std.mem.trim(u8, line[colon + 1 ..], " \t");
    }
    return null;
}

fn headerOptIn(req: []const u8) bool {
    const v = headerValue(req, "x-zinc-tools") orelse return false;
    return std.ascii.eqlIgnoreCase(v, "true") or std.mem.eql(u8, v, "1");
}

/// `X-Zinc-Mode: harness`: remote zn chat marks its /v1 requests as harness turns
/// (docs/29), so Zinc's guards and defaults apply; a plain /v1 client stays an API turn.
fn headerMode(req: []const u8) bool {
    const v = headerValue(req, "x-zinc-mode") orelse return false;
    return std.ascii.eqlIgnoreCase(v, "harness");
}

/// A standard server-tool entry (web search/fetch) in `tools`: search and fetch only.
/// A client function tool of the same name is not an entry. The one predicate for this
/// (turn_mode classification and agent.zig's tool merge both use it).
pub fn isServerToolEntry(t: Value) bool {
    if (t != .object) return false;
    const ty = t.object.get("type") orelse return false;
    return ty == .string and (std.mem.startsWith(u8, ty.string, "web_search") or std.mem.startsWith(u8, ty.string, "web_fetch"));
}

fn hasServerEntry(root: Value) bool {
    const list = root.object.get("tools") orelse return false;
    if (list != .array) return false;
    for (list.array.items) |t| if (isServerToolEntry(t)) return true;
    return false;
}

/// `"zinc_tools": true` in the body or an `X-Zinc-Tools: true` header: all built-ins; a
/// server-tool entry: web search and fetch only. `root`: bodyJson's object, else null.
pub fn apiTools(req: []const u8, root: ?Value) ApiTools {
    if (headerOptIn(req)) return .all;
    const r = root orelse return .none;
    if (r.object.get("zinc_tools")) |v| if (v == .bool and v.bool) return .all;
    return if (hasServerEntry(r)) .search_only else .none;
}

test "classify: conversations are harness, /v1 is API, opt-in is explicit only" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const T = struct { req: []const u8, mode: Mode, tools: ApiTools };
    const cases = [_]T{
        .{ .req = "POST /zinc/conversations/x/messages HTTP/1.1\r\n\r\n{}", .mode = .harness, .tools = .none },
        .{ .req = "POST /zinc/conversations/x/draft HTTP/1.1\r\n\r\n{}", .mode = .harness, .tools = .none },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{\"messages\":[]}", .mode = .api, .tools = .none },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{\"zinc_tools\":true,\"messages\":[]}", .mode = .api, .tools = .all },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{\"zinc_tools\":false,\"messages\":[]}", .mode = .api, .tools = .none },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\nX-Zinc-Tools: true\r\n\r\n{\"messages\":[]}", .mode = .api, .tools = .all },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\nx-zinc-tools: 1\r\n\r\n{}", .mode = .api, .tools = .all },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\nX-Zinc-Tools: false\r\n\r\n{}", .mode = .api, .tools = .none },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{\"tools\":[{\"type\":\"web_fetch\"}]}", .mode = .api, .tools = .search_only },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{\"tools\":[{\"type\":\"web_search_preview\"}]}", .mode = .api, .tools = .search_only },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"web_search\"}}]}", .mode = .api, .tools = .none },
        .{ .req = "POST /v1/messages?beta=true HTTP/1.1\r\n\r\n{\"tools\":[{\"type\":\"web_search_20250305\",\"name\":\"web_search\"}]}", .mode = .api, .tools = .search_only },
        .{ .req = "POST /v1/messages HTTP/1.1\r\n\r\n{\"tools\":[{\"type\":\"web_fetch_20260318\",\"name\":\"web_fetch\"}]}", .mode = .api, .tools = .search_only },
        .{ .req = "POST /v1/messages HTTP/1.1\r\n\r\n{\"system\":\"mine\",\"messages\":[]}", .mode = .api, .tools = .none },
        .{ .req = "POST /v1/responses HTTP/1.1\r\n\r\n{\"tools\":[{\"type\":\"web_search\"}]}", .mode = .api, .tools = .search_only },
        .{ .req = "POST /v1/responses HTTP/1.1\r\n\r\n{\"zinc_tools\":true,\"input\":\"hi\"}", .mode = .api, .tools = .all },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\nX-Zinc-Mode: harness\r\n\r\n{\"messages\":[]}", .mode = .harness, .tools = .none },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\nX-Zinc-Mode: harness\r\n\r\n{\"zinc_tools\":true,\"messages\":[]}", .mode = .harness, .tools = .all },
        .{ .req = "POST /v1/messages HTTP/1.1\r\nx-zinc-mode: Harness\r\n\r\n{}", .mode = .harness, .tools = .none },
        .{ .req = "POST /v1/chat/completions HTTP/1.1\r\nX-Zinc-Mode: api\r\n\r\n{}", .mode = .api, .tools = .none },
        .{ .req = "GET /v1/models HTTP/1.1\r\n\r\n", .mode = .api, .tools = .none },
    };
    for (cases) |c| {
        const t = classify(a, c.req);
        try std.testing.expectEqual(c.mode, t.mode);
        try std.testing.expectEqual(c.tools, t.tools);
    }
    // a plain API turn adds nothing but the looping-reply guard (it only ends a reply);
    // an opt-in adds the tools (and their guard); a harness turn gets everything
    const plain = features(.{ .mode = .api });
    try std.testing.expectEqual(Features{ .zinc_prompt = false, .runtime_block = false, .builtin_tools = false, .tool_guard = false, .prefetch_urls = false, .read_ahead_drafts = false, .auto_compaction = false, .auto_thinking = false, .repeat_guard = true, .doom_guard = false, .zinc_defaults = false }, plain);
    const opt = features(.{ .mode = .api, .tools = .all });
    try std.testing.expect(opt.builtin_tools and opt.tool_guard and !opt.zinc_prompt and !opt.runtime_block and !opt.prefetch_urls and opt.repeat_guard and !opt.doom_guard and !opt.zinc_defaults);
    const har = features(.{ .mode = .harness });
    try std.testing.expect(har.zinc_prompt and har.runtime_block and har.builtin_tools and har.prefetch_urls and har.read_ahead_drafts and har.auto_compaction and har.auto_thinking and har.repeat_guard and har.doom_guard and har.zinc_defaults);
    // X-Zinc-Think: auto opts an API turn in to Zinc Auto; absent, never
    const th = classify(a, "POST /v1/messages HTTP/1.1\r\nX-Zinc-Think: auto\r\n\r\n{}");
    try std.testing.expect(th.think_auto and features(th).auto_thinking);
    try std.testing.expect(thinkAuto("POST /v1/messages HTTP/1.1\r\nx-zinc-think: AUTO\r\n\r\n{}"));
    try std.testing.expect(!thinkAuto("POST /v1/messages HTTP/1.1\r\nX-Zinc-Think: high\r\n\r\n{}"));
    try std.testing.expect(!thinkAuto("POST /v1/messages HTTP/1.1\r\n\r\n{\"x-zinc-think\":\"auto\"}"));
}
