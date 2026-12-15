const std = @import("std");
const grammar = @import("grammar.zig");
const schema = @import("grammar_schema.zig");
const ctl = @import("ctl.zig");
const Vocab = @import("grammar_vocab.zig").Vocab;
const testing = std.testing;

fn parse(a: std.mem.Allocator, json: []const u8) !std.json.Value {
    return std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
}

fn accepts(g: *const schema.Grammar, root: grammar.State, text: []const u8) bool {
    var s = root;
    for (text) |b| if (!grammar.step(g, &s, b)) return false;
    return grammar.canEnd(g, &s);
}

fn expectSchema(a: std.mem.Allocator, sch: ?[]const u8, good: []const []const u8, bad: []const []const u8) !void {
    const g = try schema.fromSchema(a, if (sch) |j| try parse(a, j) else null);
    for (good) |t| testing.expect(accepts(&g, grammar.jsonRoot(), t)) catch |e| {
        std.debug.print("rejected: {s}\n", .{t});
        return e;
    };
    for (bad) |t| testing.expect(!accepts(&g, grammar.jsonRoot(), t)) catch |e| {
        std.debug.print("accepted: {s}\n", .{t});
        return e;
    };
}

test "any JSON: canonical separators, escapes, numbers, UTF-8" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try expectSchema(arena.allocator(), null, &.{
        "{}",                                        "[]",                 "\"\"",         "0", "-12.5e+3", "true", "null",
        "{\"a\": [1, {\"b\": null}], \"c\": \"x\"}", "\"\\u00e9\\n\\\"\"", "\n{\"k\": 1}",
        "\"é漢🎉\"",
        "[1, 2]",
    }, &.{
        "{\"a\":1}", "[1,2]", "01",           "1.",               "-",        "\"\x01\"", "\"\\x\"", "tru",
        "{",         "\"a",   "\"\xc0\xaf\"", "\"\xed\xa0\x80\"", "\"\x80\"", "[1, ]",    "{} x",    "\n\n\n\n\n1",
    });
}

test "schemas: types, enums, required, order, nesting, arrays, lengths, unions, refs" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try expectSchema(a,
        \\{"type":"object","properties":{"name":{"type":"string","maxLength":3},"age":{"type":"integer"},
        \\ "tags":{"type":"array","items":{"enum":["x","y"]},"minItems":1,"maxItems":2},
        \\ "pet":{"type":"object","properties":{"kind":{"const":"cat"}},"required":["kind"]}},
        \\ "required":["name","tags"]}
    , &.{
        "{\"name\": \"bob\", \"tags\": [\"x\"]}",
        "{\"tags\": [\"x\"], \"name\": \"b\"}", // any key order is valid JSON Schema
        "{\"name\": \"\", \"age\": -3, \"tags\": [\"y\", \"x\"], \"pet\": {\"kind\": \"cat\"}}",
    }, &.{
        "{\"name\": \"bobby\", \"tags\": [\"x\"]}", // too long
        "{\"name\": \"b\"}", // required tags
        "{\"name\": \"b\", \"tags\": []}", // minItems
        "{\"name\": \"b\", \"tags\": [\"x\", \"x\", \"x\"]}", // maxItems
        "{\"name\": \"b\", \"age\": 1.5, \"tags\": [\"x\"]}", // integer
        "{\"name\": \"b\", \"tags\": [\"z\"]}", // enum
        "{\"name\": \"b\", \"tags\": [\"x\"], \"pet\": {}}", // nested required
        "{\"name\": \"b\", \"tags\": [\"x\"], \"extra\": 1}", // unknown key
    });
    try expectSchema(a,
        \\{"type":["string","null"]}
    , &.{ "null", "\"s\"" }, &.{ "1", "nul" });
    try expectSchema(a,
        \\{"anyOf":[{"type":"number"},{"type":"boolean"}]}
    , &.{ "1.5", "false" }, &.{"\"x\""});
    try expectSchema(a,
        \\{"$defs":{"node":{"type":"object","properties":{"next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},"required":["next"]}},
        \\ "$ref":"#/$defs/node"}
    , &.{ "{\"next\": null}", "{\"next\": {\"next\": null}}" }, &.{"{\"next\": 1}"});
    try expectSchema(a,
        \\{"enum":[1, 10, "a\"b"]}
    , &.{ "1", "10", "\"a\\\"b\"" }, &.{ "100", "\"a\"" });
    try expectSchema(a,
        \\{"type":"object"}
    , &.{ "{}", "{\"any\": [1]}" }, &.{"[]"});
}

const tools_json =
    \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
    \\  "city":{"type":"string"},"days":{"type":"integer"},"unit":{"type":"string","enum":["C","F"]},
    \\  "opts":{"type":"object","properties":{"deep":{"type":"boolean"}}}},"required":["city"]}}},
    \\ {"name":"noop","input_schema":{"type":"object","properties":{}}},
    \\ {"type":"function","function":{"name":"free"}}]
;

test "grammar: a literal of 70000 bytes is matched to its end" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = try a.alloc(u8, 70000);
    @memset(body, 'A');
    const sch = try std.fmt.allocPrint(a, "{{\"type\":\"string\",\"const\":\"{s}\"}}", .{body});
    const g = try schema.fromSchema(a, try parse(a, sch));
    var s = grammar.jsonRoot();
    try testing.expect(grammar.step(&g, &s, '"'));
    for (0..body.len) |i| {
        if (!grammar.step(&g, &s, 'A')) {
            std.debug.print("rejected byte {d} of the literal\n", .{i});
            return error.TestUnexpectedResult;
        }
    }
    try testing.expect(grammar.step(&g, &s, '"'));
    try testing.expect(grammar.canEnd(&g, &s));
    // the literal is complete: nothing more is accepted
    try testing.expect(!grammar.step(&g, &s, '"'));
}

test "tool calls: names, parameters, typed values, raw text" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try parse(a, tools_json);
    const g = try schema.fromTools(a, tools.array.items, null);
    const ok = [_][]const u8{
        ctl.marked("\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"),
        "\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n<parameter=city>\nNew\nYork </parameter> <\n</parameter>\n" ++
            ctl.marked("<parameter=unit>\nF\n</parameter>\n<parameter=opts>\n{\"deep\": true}\n</parameter>\n</function>\n</tool_call>"),
        ctl.marked("\n<function=noop>\n</function>\n</tool_call>"),
        ctl.marked("\n<function=free>\n<parameter=anything>\nx\n</parameter>\n</function>\n</tool_call>"),
        ctl.marked("\n<function=get_weather>\n<parameter=city>\n\n</parameter>\n</function>\n</tool_call>"),
    };
    for (ok) |t| try testing.expect(accepts(&g, grammar.callBody(), t));
    const bad = [_][]const u8{
        ctl.marked("\n<function=get_wether>\n</function>\n</tool_call>"), // unknown tool
        ctl.marked("\n<function=get_weather>\n</function>\n</tool_call>"), // city required
        ctl.marked("\n<function=get_weather>\n<parameter=town>\nx\n</parameter>\n</function>\n</tool_call>"), // unknown key
        ctl.marked("\n<function=get_weather>\n<parameter=city>\nx\n</parameter>\n<parameter=city>\ny\n</parameter>\n</function>\n</tool_call>"),
        ctl.marked("\n<function=get_weather>\n<parameter=city>\nx\n</parameter>\n<parameter=days>\nmany\n</parameter>\n</function>\n</tool_call>"),
        ctl.marked("\n<function=get_weather>\n<parameter=city>\nx\n</parameter>\n<parameter=unit>\nK\n</parameter>\n</function>\n</tool_call>"),
        ctl.marked("\n<function=noop>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"),
        ctl.marked("<function=noop>\n</function>\n</tool_call>"),
    };
    for (bad) |t| try testing.expect(!accepts(&g, grammar.callBody(), t));
    // a call frame finishes on its own: the stack is empty after </tool_call>
    var s = grammar.callBody();
    for (ok[2]) |b| try testing.expect(grammar.step(&g, &s, b));
    try testing.expectEqual(@as(u8, 0), s.len);

    // tool_choice required/specific: calls back to back, only the named tool
    const only = try schema.fromTools(a, tools.array.items, "noop");
    const call = ctl.marked("<tool_call>\n<function=noop>\n</function>\n</tool_call>");
    try testing.expect(accepts(&only, grammar.callsRoot(), call));
    try testing.expect(accepts(&only, grammar.callsRoot(), "\n" ++ call ++ call));
    try testing.expect(!accepts(&only, grammar.callsRoot(), ""));
    try testing.expect(!accepts(&only, grammar.callsRoot(), "hi" ++ call));
    try testing.expect(!accepts(&only, grammar.callsRoot(), ctl.marked("<tool_call>\n<function=free>\n</function>\n</tool_call>")));
    try testing.expectError(error.NoSuchTool, schema.fromTools(a, tools.array.items, "nope"));
    // over the 64-tool cap: an error, whatever the choice (grammar_req maps it
    // to unconstrained for auto, a 400 for required) - never a silent subset
    {
        var many: std.ArrayList(std.json.Value) = .empty;
        for (0..65) |i| {
            const nm = try std.fmt.allocPrint(a, "t{d}", .{i});
            var f: std.json.ObjectMap = .empty;
            try f.put(a, "name", .{ .string = nm });
            try f.put(a, "parameters", .{ .object = .empty });
            var o: std.json.ObjectMap = .empty;
            try o.put(a, "type", .{ .string = "function" });
            try o.put(a, "function", .{ .object = f });
            try many.append(a, .{ .object = o });
        }
        try testing.expectError(error.TooManyTools, schema.fromTools(a, many.items, null));
        const ok64 = try schema.fromTools(a, many.items[0..64], null);
        try testing.expectEqual(@as(usize, 64), ok64.tools.items.len);
    }

    // a JSON format beside tools (tool_choice auto): the value, or calls instead
    const both = try schema.fromSchemaAndTools(a, try parse(a, "{\"type\":\"integer\"}"), tools.array.items);
    try testing.expect(accepts(&both, grammar.jsonRoot(), "\n42"));
    try testing.expect(accepts(&both, grammar.jsonRoot(), "\n" ++ call));
    try testing.expect(!accepts(&both, grammar.jsonRoot(), "\"x\""));
    try testing.expect(!accepts(&both, grammar.jsonRoot(), "42" ++ call));
}

/// Brute force: a token is allowed when the state takes all its bytes.
fn bruteMask(g: *const schema.Grammar, s: *const grammar.State, texts: []const []const u8, id: usize) bool {
    if (texts[id].len == 0) return false;
    var t: grammar.State = undefined;
    s.copy(&t);
    for (texts[id]) |b| if (!grammar.step(g, &t, b)) return false;
    return true;
}

fn checkMasks(g: *const schema.Grammar, root: grammar.State, texts: []const []const u8, seed: u64) !void {
    var v = try Vocab.fromTexts(testing.allocator, texts);
    defer v.deinit();
    var bits: [4]u64 = undefined;
    var prng = std.Random.DefaultPrng.init(seed);
    for (0..40) |_| {
        var s = root;
        for (0..60) |_| {
            v.mask(g, &s, &bits);
            var allowed: [256]u32 = undefined;
            var n: usize = 0;
            for (0..texts.len) |id| {
                const got = bits[id >> 6] & (@as(u64, 1) << @intCast(id & 63)) != 0;
                try testing.expectEqual(bruteMask(g, &s, texts, id), got);
                if (got) {
                    allowed[n] = @intCast(id);
                    n += 1;
                }
            }
            if (n == 0 or s.len == 0) break;
            const pick = allowed[prng.random().uintLessThan(usize, n)];
            for (texts[pick]) |b| try testing.expect(grammar.step(g, &s, b));
        }
    }
}

const json_texts = [_][]const u8{
    "{",    "}",    "{\"",      "\"",     "\":", ": ",        ", ",   ",", "[",  "]",  "[\"", "\"]",
    "\"}",  "\",",  "name",     "\"name", "age", "\"age\": ", "a",    "b", "ab", "1",  "12",  "0",
    "-",    ".5",   "e3",       "true",   "tru", "e",         "null", " ", "\n", "\\", "\\n", "\\u00",
    "e9",
    "é",
    "\xc3", "\xa9", "\xe6\xbc", "\xa2",
    "漢字",
    "x\"",           "y\": ",       "\"}]", "\"\"", "", // empty: never allowed
    "\x01",          "\"a",         "a\"",  "]}",   "}, {",
    "{\"name\": \"", "\"tags\": [", "tags", "x",    "\"x\"",
    "\"y\"",
};

test "masks equal brute force over a small vocabulary (JSON, schema, tool calls)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const any = try schema.fromSchema(a, null);
    try checkMasks(&any, grammar.jsonRoot(), &json_texts, 1);
    const sch = try schema.fromSchema(a, try parse(a,
        \\{"type":"object","properties":{"name":{"type":"string","maxLength":4},"age":{"type":"integer"},
        \\ "tags":{"type":"array","items":{"enum":["x","y"]}}},"required":["name"]}
    ));
    try checkMasks(&sch, grammar.jsonRoot(), &json_texts, 2);
    const tools = try parse(a, tools_json);
    const tg = try schema.fromTools(a, tools.array.items, null);
    const call_texts = [_][]const u8{
        "\n",                       "<",    "<function=", "\n<function=", "get_weather", ">\n",              "noop",         "free",     "<parameter=", "city",
        ">",                        "days", "3",          "12",           "Paris",       "\n</parameter>\n", "</parameter>", "</",       "</function>", ctl.marked("\n</tool_call>"),
        ctl.marked("</tool_call>"), "unit", "C",          "F",            "K",           "opts",             "{\"deep\": ",  "true",     "}",           " ",
        "é",
        "\xc3",                     "\xa9", "a\n",        "\n<",          "x",           "y",                "parameter",    "function",
    };
    try checkMasks(&tg, grammar.callBody(), &call_texts, 3);
}

test "forced bytes: the next byte is unique in keys, punctuation and closing tags" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // single-property object: the key is forced (any order, but only one key)
    const g = try schema.fromSchema(a, try parse(a,
        \\{"type":"object","properties":{"name":{"enum":["get"]}},"required":["name"]}
    ));
    var s = grammar.jsonRoot();
    try testing.expect(grammar.nextBytes(&g, &s).count() > 1); // whitespace or '{'
    try testing.expect(grammar.step(&g, &s, '{'));
    var forced: std.ArrayList(u8) = .empty;
    while (grammar.nextBytes(&g, &s).count() == 1) {
        const b: u8 = @intCast(grammar.nextBytes(&g, &s).findFirstSet().?);
        try forced.append(a, b);
        try testing.expect(grammar.step(&g, &s, b));
    }
    try testing.expectEqualStrings("\"name\": \"get\"}", forced.items);
}
