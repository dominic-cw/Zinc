//! Constrained decoding costs: the vocab trie build and one mask per typical state on a real
//! tokenizer, then a tool call's tokens/s on the tiny model with forced runs batched and
//! stepped. Args: [tokenizer.json] (default ~/.q4z/models/tokenizer.json).
const std = @import("std");
const libc = @import("zinc").libc;
const zinc = @import("zinc");
const bpe = zinc.bpe;
const grammar = zinc.grammar;
const schema = zinc.grammar_schema;
const Vocab = zinc.grammar_vocab.Vocab;
const engine = zinc.engine;
const testdata = engine.testdata;
const fixture = zinc.grammar_fixture;
const gc = zinc.grammar_constraint;

const tools_json =
    \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{
    \\ "path":{"type":"string","enum":["src/main.zig","README.md"]},"offset":{"type":"integer"},
    \\ "limit":{"type":"integer"},"follow":{"type":"boolean"}},"required":["path","offset","limit","follow"]}}}]
;

const rows = 248320;

fn now(io: std.Io) u64 {
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    var args = init.minimal.args.iterate();
    _ = args.next();
    const home = std.mem.span(libc.getenv("HOME") orelse return error.NoHome);
    const path = args.next() orelse try std.fmt.allocPrint(a, "{s}/.q4z/models/tokenizer.json", .{home});
    const json = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256 << 20));
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(a, json);
    var t0 = now(io);
    var v = try Vocab.init(init.gpa, &tok, rows);
    defer v.deinit();
    std.debug.print("trie: {d} tokens, {d} nodes, built in {d:.1} ms\n", .{ v.order.len, v.nodes(), ms(now(io) - t0) });

    const tools = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{
        \\ "path":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"integer"}},"required":["path"]}}},
        \\ {"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{
        \\ "command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}}}]
    , .{});
    const tg = try schema.fromTools(a, tools.array.items, null);
    const sch = try schema.fromSchema(a, try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},
        \\ "tags":{"type":"array","items":{"type":"string"}}},"required":["name","age","tags"]}
    , .{}));
    const any = try schema.fromSchema(a, null);
    const bounded = try schema.fromSchema(a, try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"type\":\"string\",\"maxLength\":200}", .{}));
    const near: [199]u8 = comptime blk: { // '"', then 198 of 200 characters
        var s: [199]u8 = undefined;
        s[0] = '"';
        for (s[1..], 0..) |*x, i| x.* = 'a' + @as(u8, @intCast(i % 10));
        break :blk s;
    };
    const cases = [_]struct { []const u8, *const schema.Grammar, grammar.State, []const u8 }{
        .{ "json: start", &any, grammar.jsonRoot(), "" },
        .{ "json: in a string", &any, grammar.jsonRoot(), "{\"k\": \"some te" },
        .{ "json: after a value", &any, grammar.jsonRoot(), "{\"k\": [1, 2" },
        .{ "schema: in a string", &sch, grammar.jsonRoot(), "{\"name\": \"Bo" },
        .{ "maxLength: 2 left", &bounded, grammar.jsonRoot(), &near },
        .{ "maxLength: 20 left", &bounded, grammar.jsonRoot(), near[0..181] },
        .{ "maxLength: 100 left", &bounded, grammar.jsonRoot(), near[0..101] },
        .{ "schema: number", &sch, grammar.jsonRoot(), "{\"name\": \"Bo\", \"age\": 4" },
        .{ "schema: string array", &sch, grammar.jsonRoot(), "{\"name\": \"Bo\", \"age\": 4, \"tags\": [" },
        .{ "tool: name", &tg, grammar.callBody(), "\n<function=" },
        .{ "tool: raw value", &tg, grammar.callBody(), "\n<function=bash>\n<parameter=command>\nls -la" },
        .{ "tool: after newline", &tg, grammar.callBody(), "\n<function=bash>\n<parameter=command>\nls\n" },
        .{ "tool: integer", &tg, grammar.callBody(), "\n<function=read_file>\n<parameter=path>\na\n</parameter>\n<parameter=limit>\n" },
    };
    const bits = try a.alloc(u64, (rows + 63) / 64);
    for (cases) |c| {
        var s = c[2];
        for (c[3]) |b| if (!grammar.step(c[1], &s, b)) return error.BadCase;
        const reps = 50;
        v.mask(c[1], &s, bits); // warm
        t0 = now(io);
        for (0..reps) |_| v.mask(c[1], &s, bits);
        const per = ms(now(io) - t0) / reps;
        var n: usize = 0;
        for (bits) |w| n += @popCount(w);
        std.debug.print("{s:<24} {d:>7.3} ms  {d:>6} allowed\n", .{ c[0], per, n });
    }
    try realShare(init.gpa, io, &v, &tok, &tg);
    try forcedRuns(init.gpa, io);
}

/// On the real vocabulary: a typical call written token by token (the text's own tokens
/// where the grammar leaves a choice), the share forced, and a full-row mask's cost.
fn realShare(gpa: std.mem.Allocator, io: std.Io, v: *const Vocab, tok: *const bpe.Tokenizer, g: *const schema.Grammar) !void {
    const im_end = tok.special_to_id.get("<|im_end|>").?;
    var c = try gc.Constraint.init(gpa, v, tok, g, .tools_required, false, .{ im_end, im_end });
    defer c.deinit();
    const text = zinc.tok_ctl.marked("<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/engine/session.zig\n</parameter>\n" ++
        "<parameter=offset>\n120\n</parameter>\n<parameter=limit>\n80\n</parameter>\n</function>\n</tool_call>");
    var at: usize = 0;
    var total: usize = 0;
    const row = try gpa.alloc(f32, rows);
    defer gpa.free(row);
    var mask_ns: u64 = 0;
    var masked: usize = 0;
    while (at < text.len) {
        const q = c.forced();
        const id = if (q.len > 0) q[0] else blk: {
            @memset(row, 0);
            const t0 = now(io);
            _ = c.apply(row, null);
            mask_ns += now(io) - t0;
            masked += 1;
            // the text's own next token: its tags are control tokens (encode honours them)
            const plain = try std.mem.replaceOwned(u8, gpa, text[at..], zinc.tok_ctl.mark, "");
            defer gpa.free(plain);
            const ids = try tok.encode(gpa, plain);
            defer gpa.free(ids);
            break :blk ids[0];
        };
        if (!std.mem.startsWith(u8, text[at..], v.text[id])) return error.Diverged;
        at += v.text[id].len;
        c.advance(id);
        total += 1;
    }
    std.debug.print("real vocab, one call: {d} of {d} tokens forced; mask + row {d:.3} ms a sampled token\n", .{
        c.forced_tokens, total, ms(mask_ns) / @as(f64, @floatFromInt(masked)),
    });
}

/// The tiny model writing tool calls (tool_choice required, greedy): forced runs batched
/// against one decode step a token. The same tokens either way.
fn forcedRuns(gpa: std.mem.Allocator, io: std.Io) !void {
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var tok = try fixture.tokenizer(gpa);
    defer tok.deinit();
    var v = try Vocab.init(gpa, &tok, model.cfg.vocab_size);
    defer v.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const tools = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), tools_json, .{});
    const g = try schema.fromTools(arena.allocator(), tools.array.items, null);
    const im_end = tok.special_to_id.get("<|im_end|>").?;
    for ([_]bool{ false, true }) |batch| {
        var s = try engine.Session.init(gpa, &model, null);
        defer s.deinit();
        const prompt = [_]u32{ 11, 22, 33, 44, 55 };
        var tokens: usize = 0;
        var forced: usize = 0;
        var ns: u64 = 0;
        for (0..20) |_| {
            var c = try gc.Constraint.init(gpa, &v, &tok, &g, .tools_required, false, .{ im_end, model.cfg.eos_token_id });
            defer forced += c.forced_tokens;
            defer c.deinit();
            c.batch = batch;
            s.constraint = &c;
            const t0 = now(io);
            const ids = try s.generate(gpa, &prompt, 200, im_end, .{});
            ns += now(io) - t0;
            tokens += ids.len;
            gpa.free(ids);
        }
        std.debug.print("tool calls, forced runs {s}: {d:.0} tokens/s ({d} forced of {d})\n", .{
            if (batch) "batched" else "stepped", @as(f64, @floatFromInt(tokens)) / (ms(ns) / 1e3), forced, tokens,
        });
    }
}

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}
