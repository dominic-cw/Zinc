//! /v1/messages through zn's tool loop: the loop's events as Anthropic content blocks
//! (thinking, text with citations, server_tool_use + web_search_tool_result /
//! web_fetch_tool_result, client tool_use), streamed as SSE or returned as one message.
const std = @import("std");
const conv_store = @import("conv_store.zig");
const libc = @import("../sys/pc.zig").c;
const http = @import("http.zig");
const tools = @import("../tools/tools.zig");
const srv = @import("../tok/chat_srv.zig");
const loop = tools.loop;
const Value = std.json.Value;

pub const Out = struct {
    arena: std.heap.ArenaAllocator,
    fd: libc.fd_t,
    stream: bool,
    headers: bool = false,
    id: u64,
    blocks: std.ArrayList([]const u8) = .empty, // finished blocks (JSON)
    open: enum { none, thinking, text } = .none,
    text: std.ArrayList(u8) = .empty,
    started: std.ArrayList([]const u8) = .empty, // server_tool_use ids sent
    sources: std.ArrayList(tools.tool.Source) = .empty, // search results, for citations
    searches: usize = 0,
    fetches: usize = 0,

    pub fn init(gpa: std.mem.Allocator, fd: libc.fd_t, stream: bool) Out {
        return .{ .arena = .init(gpa), .fd = fd, .stream = stream, .id = http.freshSeed(null) };
    }
    pub fn deinit(o: *Out) void {
        o.arena.deinit();
    }

    pub fn sink(o: *Out) loop.Sink {
        return .{ .ctx = o, .f = f, .tick = tick, .can_ask = false };
    }

    fn a(o: *Out) std.mem.Allocator {
        return o.arena.allocator();
    }

    fn sse(o: *Out, event: []const u8, data: anytype) anyerror!void {
        if (!o.stream) return;
        try o.head();
        const s = try std.fmt.allocPrint(o.a(), "event: {s}\ndata: {f}\n\n", .{ event, std.json.fmt(data, .{}) });
        try http.writeAll(o.fd, s);
    }

    fn head(o: *Out) anyerror!void {
        if (o.headers) return;
        o.headers = true;
        if (!o.stream) return;
        try http.writeAll(o.fd, http.sse_headers);
        try o.sse("message_start", .{ .type = "message_start", .message = .{ .id = try o.msgId(), .type = "message", .role = "assistant", .model = http.model_id, .content = [0]u32{}, .stop_reason = null, .stop_sequence = null, .usage = .{ .input_tokens = 0, .output_tokens = 0 } } });
    }

    fn msgId(o: *Out) ![]const u8 {
        return std.fmt.allocPrint(o.a(), "msg_zinc_{x}", .{o.id});
    }

    fn index(o: *Out) usize {
        return o.blocks.items.len;
    }

    /// A whole block: one content_block_start (its JSON as is), stop.
    fn whole(o: *Out, json: []const u8) !void {
        const v = try std.json.parseFromSliceLeaky(Value, o.a(), json, .{});
        try o.sse("content_block_start", .{ .type = "content_block_start", .index = o.index(), .content_block = v });
        try o.sse("content_block_stop", .{ .type = "content_block_stop", .index = o.index() });
        try o.blocks.append(o.a(), json);
    }

    fn openBlock(o: *Out, kind: @TypeOf(o.open)) !void {
        if (o.open == kind) return;
        try o.close();
        o.open = kind;
        o.text.clearRetainingCapacity();
        if (kind == .thinking)
            try o.sse("content_block_start", .{ .type = "content_block_start", .index = o.index(), .content_block = .{ .type = "thinking", .thinking = "", .signature = "" } })
        else
            try o.sse("content_block_start", .{ .type = "content_block_start", .index = o.index(), .content_block = .{ .type = "text", .text = "" } });
    }

    fn close(o: *Out) !void {
        const kind = o.open;
        if (kind == .none) return;
        o.open = .none;
        const i = o.index();
        const t = try o.a().dupe(u8, o.text.items);
        if (kind == .thinking) {
            try o.sse("content_block_delta", .{ .type = "content_block_delta", .index = i, .delta = .{ .type = "signature_delta", .signature = "zinc" } });
            try o.blocks.append(o.a(), try std.json.Stringify.valueAlloc(o.a(), .{ .type = "thinking", .thinking = t, .signature = "zinc" }, .{}));
        } else {
            const cites = try o.citations(t);
            for (cites) |c| try o.sse("content_block_delta", .{ .type = "content_block_delta", .index = i, .delta = .{ .type = "citations_delta", .citation = c } });
            const block = if (cites.len > 0)
                try std.json.Stringify.valueAlloc(o.a(), .{ .type = "text", .text = t, .citations = cites }, .{})
            else
                try std.json.Stringify.valueAlloc(o.a(), .{ .type = "text", .text = t }, .{});
            try o.blocks.append(o.a(), block);
        }
        try o.sse("content_block_stop", .{ .type = "content_block_stop", .index = i });
    }

    const Cite = struct { type: []const u8 = "web_search_result_location", url: []const u8, title: []const u8, encrypted_index: []const u8, cited_text: []const u8 };

    /// The search results the text cites as [n].
    fn citations(o: *Out, t: []const u8) ![]const Cite {
        var out: std.ArrayList(Cite) = .empty;
        var seen: std.ArrayList(usize) = .empty;
        var i: usize = 0;
        while (std.mem.indexOfScalarPos(u8, t, i, '[')) |p| {
            i = p + 1;
            const e = std.mem.indexOfScalarPos(u8, t, i, ']') orelse break;
            const n = std.fmt.parseInt(usize, t[i..e], 10) catch continue;
            if (std.mem.indexOfScalar(usize, seen.items, n) != null) continue;
            for (o.sources.items) |s| if (s.n == n) {
                try seen.append(o.a(), n);
                const idx = try srv.seal(o.a(), t[i..e]);
                try out.append(o.a(), .{ .url = s.url, .title = s.title, .encrypted_index = idx, .cited_text = s.title[0..conv_store.utf8Cut(s.title, 150)] });
                break;
            };
        }
        return out.items;
    }

    fn delta(o: *Out, kind: @TypeOf(o.open), s: []const u8) !void {
        if (kind == .text and o.open != .text and std.mem.trim(u8, s, " \t\r\n").len == 0) return;
        try o.openBlock(kind);
        try o.text.appendSlice(o.a(), s);
        if (kind == .thinking)
            try o.sse("content_block_delta", .{ .type = "content_block_delta", .index = o.index(), .delta = .{ .type = "thinking_delta", .thinking = s } })
        else
            try o.sse("content_block_delta", .{ .type = "content_block_delta", .index = o.index(), .delta = .{ .type = "text_delta", .text = s } });
    }

    /// server_tool_use, its input streamed as one input_json_delta.
    fn use(o: *Out, id: []const u8, name: []const u8, args: Value) !void {
        try o.close();
        const sid = try std.fmt.allocPrint(o.a(), "srvtoolu_{s}", .{id});
        try o.started.append(o.a(), id);
        const i = o.index();
        try o.sse("content_block_start", .{ .type = "content_block_start", .index = i, .content_block = .{ .type = "server_tool_use", .id = sid, .name = srv.clientName(name), .input = Value{ .object = .empty } } });
        try o.sse("content_block_delta", .{ .type = "content_block_delta", .index = i, .delta = .{ .type = "input_json_delta", .partial_json = try std.json.Stringify.valueAlloc(o.a(), args, .{}) } });
        try o.sse("content_block_stop", .{ .type = "content_block_stop", .index = i });
        try o.blocks.append(o.a(), try std.json.Stringify.valueAlloc(o.a(), .{ .type = "server_tool_use", .id = sid, .name = srv.clientName(name), .input = args }, .{}));
    }

    fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const o: *Out = @ptrCast(@alignCast(ctx));
        try o.head();
        switch (ev) {
            .reasoning => |s| try o.delta(.thinking, s),
            .content => |s| try o.delta(.text, s),
            // a new reply: close the prior text/thinking block so updates stay separate
            .round_start => try o.close(),
            .round_end => {},
            .zinc => |z| {
                const v = std.json.parseFromSliceLeaky(Value, o.a(), z, .{}) catch return;
                if (v != .object or !std.mem.eql(u8, str(v.object, "type"), "tool_start")) return;
                try o.use(str(v.object, "id"), str(v.object, "name"), v.object.get("args") orelse .{ .object = .empty });
            },
            .step => |s| {
                var seen = false;
                for (o.started.items) |x| seen = seen or std.mem.eql(u8, x, s.id);
                if (!seen) try o.use(s.id, s.name, s.args);
                try o.whole(try o.result(s));
            },
            .answer_now => {},
            .zinc_progress => {},
            .client_call => |c| {
                try o.close();
                const id = try std.fmt.allocPrint(o.a(), "toolu_zinc_{x}_{d}", .{ o.id, o.index() });
                const args = std.json.parseFromSliceLeaky(Value, o.a(), c.arguments, .{}) catch Value{ .object = .empty };
                const i = o.index();
                try o.sse("content_block_start", .{ .type = "content_block_start", .index = i, .content_block = .{ .type = "tool_use", .id = id, .name = c.name, .input = Value{ .object = .empty } } });
                try o.sse("content_block_delta", .{ .type = "content_block_delta", .index = i, .delta = .{ .type = "input_json_delta", .partial_json = try std.json.Stringify.valueAlloc(o.a(), args, .{}) } });
                try o.sse("content_block_stop", .{ .type = "content_block_stop", .index = i });
                try o.blocks.append(o.a(), try std.json.Stringify.valueAlloc(o.a(), .{ .type = "tool_use", .id = id, .name = c.name, .input = args }, .{}));
            },
        }
    }

    fn tick(ctx: *anyopaque) anyerror!void {
        const o: *Out = @ptrCast(@alignCast(ctx));
        try http.checkConnection(o.fd);
        if (!o.stream) {
            try http.tickJson(o.fd);
            return;
        }
        try o.head();
        try http.writeAll(o.fd, "event: ping\ndata: {\"type\":\"ping\"}\n\n");
    }

    const codes = [_][]const u8{ "max_uses_exceeded", "url_not_allowed", "invalid_tool_input", "too_many_requests" };

    fn code(s: loop.Step, fallback: []const u8) []const u8 {
        for (codes) |c| if (std.mem.eql(u8, s.summary, c)) return c;
        return fallback;
    }

    /// web_search_tool_result / web_fetch_tool_result for a step (the text the model saw
    /// sealed in encrypted_content, or as the fetched document).
    fn result(o: *Out, s: loop.Step) ![]const u8 {
        const al = o.a();
        const tid = try std.fmt.allocPrint(al, "srvtoolu_{s}", .{s.id});
        if (std.mem.eql(u8, s.name, "fetch_url")) {
            o.fetches += 1;
            if (!s.ok) return std.json.Stringify.valueAlloc(al, .{ .type = "web_fetch_tool_result", .tool_use_id = tid, .content = .{ .type = "web_fetch_tool_result_error", .error_code = code(s, "url_not_accessible") } }, .{});
            const url = if (s.sources.len > 0) s.sources[0].url else if (s.args == .object) str(s.args.object, "url") else "";
            const title = if (s.sources.len > 0) s.sources[0].title else url;
            return std.json.Stringify.valueAlloc(al, .{ .type = "web_fetch_tool_result", .tool_use_id = tid, .content = .{ .type = "web_fetch_result", .url = url, .content = .{ .type = "document", .source = .{ .type = "text", .media_type = "text/plain", .data = s.text }, .title = title }, .retrieved_at = try now(al) } }, .{});
        }
        o.searches += 1;
        if (!s.ok and s.sources.len == 0 and !std.mem.eql(u8, s.summary, "No results"))
            return std.json.Stringify.valueAlloc(al, .{ .type = "web_search_tool_result", .tool_use_id = tid, .content = .{ .type = "web_search_tool_result_error", .error_code = code(s, "unavailable") } }, .{});
        const Hit = struct { type: []const u8 = "web_search_result", url: []const u8, title: []const u8, encrypted_content: []const u8, page_age: ?[]const u8 = null };
        const hits = try al.alloc(Hit, s.sources.len);
        for (s.sources, hits, 0..) |src, *h, k| h.* = .{ .url = src.url, .title = src.title, .encrypted_content = try srv.seal(al, if (k == 0) s.text else "") };
        try o.sources.appendSlice(al, s.sources);
        return std.json.Stringify.valueAlloc(al, .{ .type = "web_search_tool_result", .tool_use_id = tid, .content = hits }, .{});
    }

    fn usage(o: *Out, r: *const loop.Outcome) struct { input_tokens: usize, cache_read_input_tokens: usize, output_tokens: usize, server_tool_use: struct { web_search_requests: usize, web_fetch_requests: usize } } {
        var out: usize = 0;
        for (r.gens) |g| out += g.produced;
        const p = if (r.gens.len > 0) r.gens[0] else loop.Gen{ .prompt = 0, .reused = 0, .produced = 0 };
        return .{ .input_tokens = p.prompt -| p.reused, .cache_read_input_tokens = p.reused, .output_tokens = out, .server_tool_use = .{ .web_search_requests = o.searches, .web_fetch_requests = o.fetches } };
    }

    fn stopReason(r: *const loop.Outcome) []const u8 {
        return if (r.client_calls.len > 0) "tool_use" else if (r.truncated) "max_tokens" else if (r.stop != null) "stop_sequence" else "end_turn";
    }

    /// The end of the turn: message_delta + message_stop, or the whole message.
    pub fn end(o: *Out, r: *const loop.Outcome) !void {
        try o.head();
        try o.close();
        if (o.stream) {
            try o.sse("message_delta", .{ .type = "message_delta", .delta = .{ .stop_reason = stopReason(r), .stop_sequence = if (std.mem.eql(u8, stopReason(r), "stop_sequence")) r.stop else null }, .usage = o.usage(r) });
            return o.sse("message_stop", .{ .type = "message_stop" });
        }
        var content: std.ArrayList(u8) = .empty;
        try content.append(o.a(), '[');
        for (o.blocks.items, 0..) |b, i| {
            if (i > 0) try content.append(o.a(), ',');
            try content.appendSlice(o.a(), b);
        }
        try content.append(o.a(), ']');
        const doc = try std.fmt.allocPrint(o.a(), "{{\"id\":\"{s}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{s}\",\"content\":{s},\"stop_reason\":\"{s}\",\"stop_sequence\":{f},\"usage\":{f}}}", .{ try o.msgId(), http.model_id, content.items, stopReason(r), std.json.fmt(if (std.mem.eql(u8, stopReason(r), "stop_sequence")) r.stop else null, .{}), std.json.fmt(o.usage(r), .{}) });
        http.sendHttp(o.fd, "200 OK", "application/json", doc);
    }
};

fn str(o: std.json.ObjectMap, key: []const u8) []const u8 {
    const v = o.get(key) orelse return "";
    return if (v == .string) v.string else "";
}

/// Now as ISO 8601 (UTC, seconds).
fn now(a: std.mem.Allocator) ![]const u8 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.REALTIME, &ts);
    const es: std.time.epoch.EpochSeconds = .{ .secs = @intCast(ts.sec) };
    const d = es.getEpochDay().calculateYearDay();
    const md = d.calculateMonthDay();
    const s = es.getDaySeconds();
    return std.fmt.allocPrint(a, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{ d.year, md.month.numeric(), md.day_index + 1, s.getHoursIntoDay(), s.getMinutesIntoHour(), s.getSecondsIntoMinute() });
}

test "citations name the cited search results; a fetch result carries the page as a document" {
    var o = Out.init(std.testing.allocator, -1, false);
    defer o.deinit();
    try o.sources.append(o.a(), .{ .n = 2, .title = "Zig", .url = "https://ziglang.org/" });
    const c = try o.citations("fast [2], again [2], not [7]");
    try std.testing.expectEqual(@as(usize, 1), c.len);
    try std.testing.expectEqualStrings("https://ziglang.org/", c[0].url);
    const src = [_]tools.tool.Source{.{ .n = 3, .title = "Page", .url = "https://a.org/" }};
    const r = try o.result(.{ .id = "t9", .name = "fetch_url", .args = .null, .ok = true, .summary = "", .ms = 0, .preview = "", .text = "[3] Page\n\nbody", .sources = &src });
    try std.testing.expect(std.mem.indexOf(u8, r, "\"type\":\"web_fetch_tool_result\",\"tool_use_id\":\"srvtoolu_t9\",\"content\":{\"type\":\"web_fetch_result\",\"url\":\"https://a.org/\",\"content\":{\"type\":\"document\",\"source\":{\"type\":\"text\",\"media_type\":\"text/plain\",\"data\":\"[3] Page\\n\\nbody\"},\"title\":\"Page\"},\"retrieved_at\":\"20") != null);
    const e = try o.result(.{ .id = "t8", .name = "fetch_url", .args = .null, .ok = false, .summary = "url_not_allowed", .ms = 0, .preview = "" });
    try std.testing.expect(std.mem.indexOf(u8, e, "\"error_code\":\"url_not_allowed\"") != null);
}

test "citations: a long title is cut on a UTF-8 boundary" {
    var o = Out.init(std.testing.allocator, -1, false);
    defer o.deinit();
    // 149 ASCII bytes, then "é" (2 bytes: 0xC3 0xA9) spanning bytes 149..150, then more text.
    var buf: [200]u8 = undefined;
    const tail = " and more text after the accent";
    @memset(buf[0..149], 'a');
    @memcpy(buf[149..151], "é");
    @memcpy(buf[151 .. 151 + tail.len], tail);
    const title = buf[0 .. 151 + tail.len];
    try std.testing.expect(title.len > 150);
    try o.sources.append(o.a(), .{ .n = 1, .title = title, .url = "https://example.org/" });
    const cites = try o.citations("x [1]");
    try std.testing.expectEqual(@as(usize, 1), cites.len);
    try std.testing.expect(std.unicode.utf8ValidateSlice(cites[0].cited_text));
    try std.testing.expect(cites[0].cited_text.len <= 150);
    try std.testing.expect(std.mem.startsWith(u8, title, cites[0].cited_text));
}
