//! Constrained requests end to end on the tiny model: its random outputs come back valid.
const std = @import("std");
const http = @import("http.zig");
const engine = @import("../engine/model.zig");
const fixture = @import("../tok/grammar_fixture.zig");
const testing = std.testing;
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;

const schema_json =
    \\{"type":"object","properties":{"ok":{"type":"boolean"},"name":{"enum":["a","b",null]},
    \\ "n":{"type":"integer"},"tags":{"type":"array","items":{"enum":["x","y"]},"maxItems":3},
    \\ "note":{"type":"string","maxLength":5}},"required":["ok","name","n","tags","note"]}
;

fn post(alloc: std.mem.Allocator, cfg: http.ServerConfig, path: []const u8, body: []const u8) !std.json.Parsed(std.json.Value) {
    const req = try std.fmt.allocPrint(alloc, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ path, body.len, body });
    defer alloc.free(req);
    const r = try http.handleRequest(alloc, cfg, req);
    defer alloc.free(r.body);
    testing.expectEqualStrings("200 OK", r.status) catch |e| {
        std.debug.print("{s}\n", .{r.body});
        return e;
    };
    return std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
}

fn get(v: std.json.Value, path: []const []const u8) std.json.Value {
    var x = v;
    for (path) |k| x = if (x == .array) x.array.items[std.fmt.parseInt(usize, k, 10) catch 0] else x.object.get(k).?;
    return x;
}

/// The reply parses and has the schema's shape.
fn checkObject(alloc: std.mem.Allocator, text: []const u8) !void {
    const p = try std.json.parseFromSlice(std.json.Value, alloc, text, .{});
    defer p.deinit();
    const o = p.value.object;
    try testing.expect(o.get("ok").? == .bool);
    try testing.expect(o.get("n").? == .integer);
    try testing.expect(o.get("tags").?.array.items.len <= 3);
    try testing.expect(o.get("note").?.string.len <= 5);
    const name = o.get("name").?;
    try testing.expect(name == .null or std.mem.eql(u8, name.string, "a") or std.mem.eql(u8, name.string, "b"));
}

test "json_schema and tool_choice requests on the tiny model return valid JSON" {
    const alloc = testing.allocator;
    var tok = try fixture.tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    const cfg: http.ServerConfig = .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = 300 };
    const off = "\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]";

    for (0..4) |seed| {
        const body = try std.fmt.allocPrint(alloc, "{{{s},\"seed\":{d},\"temperature\":1," ++
            "\"response_format\":{{\"type\":\"json_schema\",\"json_schema\":{{\"name\":\"r\",\"strict\":true,\"schema\":{s}}}}}}}", .{ off, seed, schema_json });
        defer alloc.free(body);
        const p = try post(alloc, cfg, "/v1/chat/completions", body);
        defer p.deinit();
        try checkObject(alloc, get(p.value, &.{ "choices", "0", "message", "content" }).string);
    }
    // Responses text.format, and json_object
    {
        const resp_off = "\"chat_template_kwargs\":{\"enable_thinking\":false},\"input\":\"hi\"";
        const body = "{" ++ resp_off ++ ",\"seed\":5,\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"r\",\"schema\":" ++ schema_json ++ "}}}";
        const p = try post(alloc, cfg, "/v1/responses", body);
        defer p.deinit();
        try checkObject(alloc, get(p.value, &.{ "output", "0", "content", "0", "text" }).string);
    }
    {
        const p = try post(alloc, cfg, "/v1/chat/completions", "{" ++ off ++ ",\"seed\":6,\"max_tokens\":60,\"response_format\":{\"type\":\"json_object\"}}");
        defer p.deinit();
        try testing.expect(get(p.value, &.{ "choices", "0", "message", "content" }) == .string);
    }
    // tool_choice naming a tool: a call to it, its arguments typed by the schema
    const tools =
        \\"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{
        \\ "path":{"type":"string","enum":["a.zig","b.md"]},"limit":{"type":"integer"},"follow":{"type":"boolean"}},
        \\ "required":["path","limit","follow"]}}},{"type":"function","function":{"name":"other","parameters":{}}}]
    ;
    for (0..3) |seed| {
        const body = try std.fmt.allocPrint(alloc, "{{{s},\"seed\":{d},\"temperature\":1,{s}" ++
            ",\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"read_file\"}}}}}}", .{ off, seed, tools });
        defer alloc.free(body);
        const p = try post(alloc, cfg, "/v1/chat/completions", body);
        defer p.deinit();
        const call = get(p.value, &.{ "choices", "0", "message", "tool_calls", "0", "function" });
        try testing.expectEqualStrings("read_file", call.object.get("name").?.string);
        const args = try std.json.parseFromSlice(std.json.Value, alloc, call.object.get("arguments").?.string, .{});
        defer args.deinit();
        try testing.expect(args.value.object.get("limit").? == .integer);
        try testing.expect(args.value.object.get("follow").? == .bool);
        const path = args.value.object.get("path").?.string;
        try testing.expect(std.mem.eql(u8, path, "a.zig") or std.mem.eql(u8, path, "b.md"));
    }
    // a schema the engine cannot take is a 400, not a crash
    const bad = "{" ++ off ++ ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"nope\"}}," ++ tools ++ "}";
    const req = try std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ bad.len, bad });
    defer alloc.free(req);
    const r = try http.handleRequest(alloc, cfg, req);
    defer alloc.free(r.body);
    try testing.expectEqualStrings("400 Bad Request", r.status);
}

/// One schema request with `seed`; its error, if any.
fn schemaRequest(cfg: http.ServerConfig, seed: usize, err: *?anyerror) void {
    const alloc = testing.allocator;
    const off = "\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]";
    const body = std.fmt.allocPrint(alloc, "{{{s},\"seed\":{d},\"temperature\":1," ++
        "\"response_format\":{{\"type\":\"json_schema\",\"json_schema\":{{\"name\":\"r\",\"strict\":true,\"schema\":{s}}}}}}}", .{ off, seed, schema_json }) catch |e| {
        err.* = e;
        return;
    };
    defer alloc.free(body);
    const p = post(alloc, cfg, "/v1/chat/completions", body) catch |e| {
        err.* = e;
        return;
    };
    defer p.deinit();
    checkObject(alloc, get(p.value, &.{ "choices", "0", "message", "content" }).string) catch |e| {
        err.* = e;
    };
}

/// Three schema requests at once through the scheduler, with and without a drafter.
fn throughScheduler(on_gpu: bool) !void {
    const alloc = testing.allocator;
    var tok = try fixture.tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    const Gpu = @import("../engine/gpu.zig").Gpu;
    const devstep = @import("../engine/devstep.zig");
    const gpu: ?*Gpu = if (on_gpu) Gpu.init(alloc, 0) catch return error.SkipZigTest else null;
    defer if (gpu) |g| g.deinit();
    var dev: ?*devstep.Dev = null;
    defer if (dev) |d| d.deinit();
    if (gpu) |g| {
        _ = try @import("../engine/offload.zig").upload(g, &model, .{ .reserve = 0 });
        dev = try devstep.Dev.init(alloc, g, &model);
    }
    for ([_]usize{ 0, 4 }) |lookup| { // forced runs go in as drafts with a drafter
        var slots = try Slots.init(alloc, &model, .{ .max_context = 4096, .lookup_depth = lookup, .gpu = gpu, .dev = dev }, 3, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(alloc, testing.io, &slots, .{});
        defer s.destroy();
        if (s.bd) |*b| b.margin = 0;
        try s.start();
        const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &slots, .scheduler = s, .tokenizer = &tok, .max_tokens = 300, .queue_timeout_ms = 30_000 };
        var errs: [3]?anyerror = @splat(null);
        var ts: [3]std.Thread = undefined;
        s.hold.store(true, .release); // all three in one batch
        for (&ts, &errs, 0..) |*t, *e, seed| t.* = try std.Thread.spawn(.{}, schemaRequest, .{ cfg, seed, e });
        while (s.waiting() < ts.len) std.Thread.yield() catch {};
        s.hold.store(false, .release);
        for (ts) |t| t.join();
        for (errs) |e| if (e) |x| return x;
        try testing.expect(s.max_batch >= 2);
        if (s.bd) |b| try testing.expect(b.steps > 0);
    }
}

test "constrained requests through the batching scheduler return valid JSON too" {
    try throughScheduler(false);
}

test "constrained requests through the scheduler on the GPU trunk return valid JSON" {
    try throughScheduler(true);
}
