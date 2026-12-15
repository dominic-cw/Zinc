const std = @import("std");
const model_zig = @import("model.zig");
const Session = @import("session.zig").Session;
const testdata = @import("testdata.zig");
const fixture = @import("../tok/grammar_fixture.zig");
const grammar = @import("../tok/grammar.zig");
const schema = @import("../tok/grammar_schema.zig");
const Vocab = @import("../tok/grammar_vocab.zig").Vocab;
const gc = @import("../tok/grammar_constraint.zig");
const TinyMtp = @import("session.zig").TinyMtp;
const testing = std.testing;

pub const tools_json =
    \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{
    \\ "path":{"type":"string","enum":["src/main.zig","README.md"]},"offset":{"type":"integer"},
    \\ "limit":{"type":"integer"},"follow":{"type":"boolean"}},"required":["path","offset","limit","follow"]}}}]
;

const Run = struct { ids: []u32, forced: usize, truncated: bool };

/// Greedy constrained generation on the tiny model; the reply's ids.
fn generate(gpa: std.mem.Allocator, model: *const model_zig.Model, v: *const Vocab, tok: anytype, g: *const schema.Grammar, mode: gc.Mode, batch: bool, mtp: ?*TinyMtp) !Run {
    var s = try Session.init(gpa, model, null);
    defer s.deinit();
    const im_end = tok.special_to_id.get("<|im_end|>").?;
    var c = try gc.Constraint.init(gpa, v, tok, g, mode, false, .{ im_end, model.cfg.eos_token_id });
    defer c.deinit();
    c.batch = batch;
    s.constraint = &c;
    if (mtp) |m| s.speculative = .{ .drafter = m.drafter.drafter(), .max_draft = 3 };
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    const ids = try s.generate(gpa, &prompt, 200, im_end, .{});
    // history holds what was fed: the prompt and a prefix of the reply
    try testing.expect(std.mem.startsWith(u32, ids, s.history.items[prompt.len..]));
    return .{ .ids = ids, .forced = c.forced_tokens, .truncated = s.truncated };
}

/// Every byte taken, and the end reached unless cut off by max_tokens.
fn valid(g: *const schema.Grammar, root: grammar.State, text: []const u8, cut: bool) bool {
    var s = root;
    for (text) |b| if (!grammar.step(g, &s, b)) return false;
    return cut or grammar.canEnd(g, &s);
}

test "constrained greedy: forced runs fed in a batch equal one step a token, and MTP rounds" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var tok = try fixture.tokenizer(gpa);
    defer tok.deinit();
    var v = try Vocab.init(gpa, &tok, model.cfg.vocab_size);
    defer v.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try std.json.parseFromSliceLeaky(std.json.Value, a, tools_json, .{});
    const tg = try schema.fromTools(a, tools.array.items, null);
    const sg = try schema.fromSchema(a, try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"type":"object","properties":{"ok":{"type":"boolean"},"name":{"enum":["a","b"]},
        \\ "n":{"type":"integer"}},"required":["ok","name","n"]}
    , .{}));
    var mtp: TinyMtp = undefined;
    try mtp.init(gpa, &model);
    defer mtp.deinit(gpa);

    for ([_]struct { *const schema.Grammar, gc.Mode, grammar.State }{
        .{ &tg, .tools_required, grammar.callsRoot() },
        .{ &sg, .json, grammar.jsonRoot() },
    }) |case| {
        const batched = try generate(gpa, &model, &v, &tok, case[0], case[1], true, null);
        defer gpa.free(batched.ids);
        const stepped = try generate(gpa, &model, &v, &tok, case[0], case[1], false, null);
        defer gpa.free(stepped.ids);
        const drafted = try generate(gpa, &model, &v, &tok, case[0], case[1], true, &mtp);
        defer gpa.free(drafted.ids);
        try testing.expectEqualSlices(u32, stepped.ids, batched.ids);
        try testing.expectEqualSlices(u32, stepped.ids, drafted.ids);
        try testing.expect(batched.forced > 10);
        const text = try tok.decodeMarked(gpa, batched.ids); // the grammar's call tags are marked
        defer gpa.free(text);
        try testing.expect(valid(case[0], case[2], text, batched.truncated));
        if (case[1] == .json) try testing.expect(!batched.truncated);
    }
}
