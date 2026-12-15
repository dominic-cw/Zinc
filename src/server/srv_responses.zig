//! /v1/responses through zn's tool loop: the loop's events as Responses output items
//! (reasoning, message with url_citation annotations, web_search_call for each search or
//! page opened, function_call for the client), streamed or as one response object.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const http = @import("http.zig");
const responses = @import("responses.zig");
const tools = @import("../tools/tools.zig");
const loop = tools.loop;
const Value = std.json.Value;

const Fd = struct {
    fd: libc.fd_t,
    pub fn write(s: Fd, data: []const u8) !void {
        try http.writeAll(s.fd, data);
    }
};
const Em = responses.Emitter(Fd);

pub const Out = struct {
    arena: std.heap.ArenaAllocator,
    em: Em,
    fd: libc.fd_t,
    stream: bool,
    headers: bool = false,
    started: bool = false, // a web_search_call is open
    sources: std.ArrayList(responses.Source) = .empty,

    /// `out` must stay where it is (the emitter allocates from its arena).
    pub fn init(out: *Out, gpa: std.mem.Allocator, fd: libc.fd_t, stream: bool, tools_v: ?Value, namespaces: []const []const u8) void {
        out.* = .{ .arena = .init(gpa), .em = undefined, .fd = fd, .stream = stream };
        out.em = .{ .alloc = out.arena.allocator(), .sink = if (stream) .{ .fd = fd } else null, .tools = tools_v, .namespaces = namespaces, .id = responses.newId(), .model = http.model_id };
    }
    pub fn deinit(o: *Out) void {
        o.arena.deinit();
    }

    pub fn sink(o: *Out) loop.Sink {
        return .{ .ctx = o, .f = f, .tick = tick, .can_ask = false };
    }

    fn head(o: *Out) !void {
        if (o.headers) return;
        o.headers = true;
        if (!o.stream) return;
        try http.writeAll(o.fd, http.sse_headers);
        try o.em.begin();
    }

    fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const o: *Out = @ptrCast(@alignCast(ctx));
        try o.head();
        switch (ev) {
            .reasoning => |s| try o.em.onEvent(.{ .kind = .thinking, .data = s }),
            .content => |s| try o.em.onEvent(.{ .kind = .text, .data = s }),
            .round_start, .round_end => {},
            .client_call => |c| try o.em.callParsed(c.name, c.arguments),
            .zinc => |z| if (std.mem.indexOf(u8, z, "\"type\":\"tool_start\"") != null and !o.started) {
                try o.em.webStart();
                o.started = true;
            },
            .answer_now => {},
            .zinc_progress => {},
            .step => |s| {
                if (!o.started) try o.em.webStart();
                o.started = false;
                try o.em.webDone(s.ok, try o.action(s));
            },
        }
    }

    /// search (query, sources) or open_page (url).
    fn action(o: *Out, s: loop.Step) ![]const u8 {
        const a = o.arena.allocator();
        const args = if (s.args == .object) s.args.object else std.json.ObjectMap.empty;
        if (std.mem.eql(u8, s.name, "fetch_url"))
            return std.json.Stringify.valueAlloc(a, .{ .type = "open_page", .url = tools.tool.str(args, "url") orelse "" }, .{});
        const Url = struct { type: []const u8 = "url", url: []const u8 };
        const urls = try a.alloc(Url, s.sources.len);
        for (s.sources, urls) |src, *u| {
            u.* = .{ .url = src.url };
            try o.sources.append(a, .{ .n = src.n, .title = src.title, .url = src.url });
        }
        o.em.sources = o.sources.items;
        return std.json.Stringify.valueAlloc(a, .{ .type = "search", .query = tools.tool.str(args, "query") orelse "", .sources = urls }, .{});
    }

    fn tick(ctx: *anyopaque) anyerror!void {
        const o: *Out = @ptrCast(@alignCast(ctx));
        try http.checkConnection(o.fd);
        if (!o.stream) {
            try http.tickJson(o.fd);
            return;
        }
        try o.head();
        try http.writeAll(o.fd, ": keep-alive\n\n");
    }

    /// response.completed, or the whole response object.
    pub fn end(o: *Out, r: *const loop.Outcome) !void {
        try o.head();
        var out: usize = 0;
        var reasoning: usize = 0;
        for (r.gens) |g| {
            out += g.produced;
            reasoning += g.reasoning;
        }
        const p = if (r.gens.len > 0) r.gens[0] else loop.Gen{ .prompt = 0, .reused = 0, .produced = 0 };
        o.em.truncated = r.truncated;
        const final = try o.em.finish(.{ .input = p.prompt, .cached = p.reused, .output = out, .reasoning = reasoning, .truncated = r.truncated });
        if (!o.stream) http.sendHttp(o.fd, "200 OK", "application/json", final);
    }
};
