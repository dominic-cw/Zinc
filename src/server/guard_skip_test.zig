//! What the repeat guard leaves alone, on the tiny model (serial session and scheduler): a
//! grammar-constrained reply comes back whole, and so does a tool call's repetitive body.
const std = @import("std");
const testing = std.testing;
const http = @import("http.zig");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const repeat_guard = @import("../tok/repeat_guard.zig");
const turn_mode = @import("turn_mode.zig");
const fixture = @import("../tok/grammar_fixture.zig");
const t = @import("api_guard_test.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;

/// The tiny model served alone and through the scheduler, with `tok`.
const Servers = struct {
    session: engine.Session,
    slots: Slots,
    sched: *Scheduler,

    fn init(s: *Servers, model: *engine.Model) !void {
        s.session = try engine.Session.init(testing.allocator, model, null);
        s.slots = try Slots.init(testing.allocator, model, .{ .max_context = 4096 }, 2, std.math.maxInt(usize));
        s.sched = try Scheduler.create(testing.allocator, testing.io, &s.slots, .{ .chunk = 64 });
        try s.sched.start();
    }

    fn deinit(s: *Servers) void {
        s.sched.destroy();
        s.slots.deinit();
        s.session.deinit();
    }

    fn cfgs(s: *Servers, tok: *const bpe.Tokenizer) [2]http.ServerConfig {
        return .{
            .{ .loaded_model = &s.session, .tokenizer = tok, .max_tokens = t.max },
            .{ .io = testing.io, .slots = &s.slots, .scheduler = s.sched, .tokenizer = tok, .max_tokens = t.max, .queue_timeout_ms = 30_000 },
        };
    }
};

fn tinyModel(ckpt: *engine.Checkpoint) !engine.Model {
    try ckpt.addSafetensors(engine.testdata.model);
    return engine.Model.init(testing.allocator, ckpt, engine.testdata.config);
}

test "a grammar-constrained reply is never cut: six identical objects come back whole" {
    const alloc = testing.allocator;
    var tok = try fixture.tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    var model = try tinyModel(&ckpt);
    defer model.deinit();
    var srv: Servers = undefined;
    try srv.init(&model);
    defer srv.deinit();
    const obj = "abcdefghijklmnopqrstuvwx"; // 24 one-letter tokens a copy
    const schema = "{\"type\":\"object\",\"properties\":{\"items\":{\"type\":\"array\",\"minItems\":6,\"maxItems\":6,\"items\":{\"const\":{\"ok\":\"" ++ obj ++ "\"}}}},\"required\":[\"items\"]}";
    const body = "{\"max_tokens\":400,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]," ++
        "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"r\",\"strict\":true,\"schema\":" ++ schema ++ "}}}";
    for (srv.cfgs(&tok)) |cfg| {
        const p = try t.post(alloc, cfg, "/v1/chat/completions", body);
        defer p.deinit();
        try testing.expectEqualStrings("stop", t.get(p.value, &.{ "choices", "0", "finish_reason" }).string);
        const text = t.get(p.value, &.{ "choices", "0", "message", "content" }).string;
        const j = try std.json.parseFromSlice(std.json.Value, alloc, text, .{});
        defer j.deinit();
        const items = j.value.object.get("items").?.array.items;
        try testing.expectEqual(@as(usize, 6), items.len);
        for (items) |it| try testing.expectEqualStrings(obj, it.object.get("ok").?.string);
        // and the guard would have cut it, were it watched
        const ids = try tok.encode(alloc, text);
        defer alloc.free(ids);
        var g = try repeat_guard.Guard.init(alloc, 0);
        defer g.deinit(alloc);
        g.cover = 0; // the span rule: ~150 tokens is under the short_cover a loop needs
        var hit = false;
        for (ids) |id| hit = hit or try g.feed(alloc, id);
        try testing.expect(hit);
    }
}

/// http_sched_test's tokenizer ("t12 " for id 12), with `open` read as <tool_call> and
/// `close` as </tool_call>.
fn toolTokenizer(alloc: std.mem.Allocator, open: u32, close: u32) !bpe.Tokenizer {
    var j: std.ArrayList(u8) = .empty;
    defer j.deinit(alloc);
    try j.print(alloc, "{{\"added_tokens\":[{{\"id\":300,\"content\":\"<|im_end|>\",\"special\":true}},{{\"id\":301,\"content\":\"<|im_start|>\",\"special\":true}}," ++
        "{{\"id\":{d},\"content\":\"<tool_call>\",\"special\":true}},{{\"id\":{d},\"content\":\"</tool_call>\",\"special\":true}}],\"model\":{{\"type\":\"BPE\",\"merges\":[],\"vocab\":{{", .{ open, close });
    for (0..300) |i| {
        if (i == open or i == close) continue;
        if (i < 26) try j.print(alloc, "\"{c}\":{d},", .{ @as(u8, @intCast('a' + i)), i }) else try j.print(alloc, "\"t{d} \":{d},", .{ i, i });
    }
    j.items.len -= 1;
    try j.appendSlice(alloc, "}}}");
    return bpe.Tokenizer.loadHuggingFaceJson(alloc, j.items);
}

test "a tool call's repetitive body is not cut; plain text that loops still is" {
    const alloc = testing.allocator;
    // the tiny model's loop, cut at its first 3 copies (the tokens a real loop must run: repeat_guard's tests)
    const cover = repeat_guard.short_cover;
    repeat_guard.short_cover = 0;
    defer repeat_guard.short_cover = cover;
    var plain_tok = try @import("http_sched_test.zig").tokenizer(alloc);
    defer plain_tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    var model = try tinyModel(&ckpt);
    defer model.deinit();
    var srv: Servers = undefined;
    try srv.init(&model);
    defer srv.deinit();
    const body = "{" ++ t.looping ++ "," ++ t.user ++ "}";
    // the looping reply's first token, from a session with no guard
    var plain = try engine.Session.init(alloc, &model, null);
    defer plain.deinit();
    var prompt = try http.promptIds(alloc, &plain_tok, .openai, body, .{});
    defer prompt.deinit(alloc);
    const gp = http.parseGenParams(alloc, body, t.max, srv.cfgs(&plain_tok)[0].default_sample);
    const sample = http.applySample(gp.sample, srv.cfgs(&plain_tok)[0].default_sample, prompt.thinking, false, turn_mode.features(.{ .mode = .api }));
    const first = try plain.generate(alloc, prompt.ids, 1, null, sample);
    defer alloc.free(first);
    const open = first[0];
    try testing.expect(open >= 26 and open < 299); // a "tN " token the prompt never uses
    // read as <tool_call>, that token opens a call whose body is the loop
    var tool_tok = try toolTokenizer(alloc, open, 299);
    defer tool_tok.deinit();
    for (srv.cfgs(&tool_tok), srv.cfgs(&plain_tok)) |with_call, without| {
        const p = try t.post(alloc, with_call, "/v1/chat/completions", body);
        defer p.deinit();
        try testing.expectEqual(@as(i64, t.max), t.get(p.value, &.{ "usage", "completion_tokens" }).integer);
        // the same reply as text: cut early, with length
        const q = try t.post(alloc, without, "/v1/chat/completions", body);
        defer q.deinit();
        try testing.expectEqualStrings("length", t.get(q.value, &.{ "choices", "0", "finish_reason" }).string);
        try testing.expect(t.get(q.value, &.{ "usage", "completion_tokens" }).integer < t.max / 4);
    }
}
