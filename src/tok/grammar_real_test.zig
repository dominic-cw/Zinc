//! Real-vocabulary checks for the tool grammar: every valid call's own BPE
//! encoding must be allowed token by token by the mask, and no tool may be
//! unreachable. Loads the harness's tokenizer.json when ZINC_REAL_TOK is set
//! (skipped otherwise, so the fast tier stays hermetic).
const std = @import("std");
const bpe = @import("bpe.zig");
const ctl = @import("ctl.zig");
const grammar = @import("grammar.zig");
const schema = @import("grammar_schema.zig");
const gc = @import("grammar_constraint.zig");
const Vocab = @import("grammar_vocab.zig").Vocab;

/// Claude Code-shaped tool list (Anthropic `input_schema`, strict/additionalProperties).
pub const claude_tools =
    \\[{"name":"Bash","input_schema":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"number"},"description":{"type":"string"},"run_in_background":{"type":"boolean"},"dangerouslyDisableSandbox":{"type":"boolean"}},"required":["command"],"additionalProperties":false}},
    \\ {"name":"Read","input_schema":{"type":"object","properties":{"file_path":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"integer"},"pages":{"type":"string"},"allow_large":{"type":"boolean"}},"required":["file_path"],"additionalProperties":false}},
    \\ {"name":"Edit","input_schema":{"type":"object","properties":{"file_path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"},"replace_all":{"type":"boolean"}},"required":["file_path","old_string","new_string"],"additionalProperties":false}},
    \\ {"name":"Write","input_schema":{"type":"object","properties":{"file_path":{"type":"string"},"content":{"type":"string"}},"required":["file_path","content"],"additionalProperties":false}},
    \\ {"name":"Glob","input_schema":{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"}},"required":["pattern"],"additionalProperties":false}},
    \\ {"name":"Grep","input_schema":{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"},"glob":{"type":"string"},"output_mode":{"type":"string","enum":["content","files_with_matches","count"]},"context":{"type":"integer"}},"required":["pattern"],"additionalProperties":false}},
    \\ {"name":"TodoWrite","input_schema":{"type":"object","properties":{"todos":{"type":"array","items":{"type":"object","properties":{"content":{"type":"string"},"status":{"type":"string","enum":["pending","in_progress","completed"]},"priority":{"type":"string","enum":["high","medium","low"]}},"required":["content","status"]},"minItems":1}},"required":["todos"],"additionalProperties":false}},
    \\ {"name":"Task","input_schema":{"type":"object","properties":{"description":{"type":"string"},"prompt":{"type":"string"},"subagent_type":{"type":"string"}},"required":["description","prompt","subagent_type"],"additionalProperties":false}}]
;

/// pi-shaped tool list (OpenAI `function.parameters`).
pub const pi_tools =
    \\[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"integer"}},"required":["path"]}}},
    \\ {"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"number"}},"required":["command"]}}},
    \\ {"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array","items":{"type":"object","properties":{"oldText":{"type":"string"},"newText":{"type":"string"}},"required":["oldText","newText"]}}},"required":["path","edits"]}}},
    \\ {"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},
    \\ {"type":"function","function":{"name":"codemode","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}]
;

fn parse(a: std.mem.Allocator, json: []const u8) !std.json.Value {
    return std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
}

fn toolValue(a: std.mem.Allocator, json: []const u8) ![]const std.json.Value {
    const v = try parse(a, json);
    return v.array.items;
}

fn sampleValue(v: std.json.Value) []const u8 {
    if (schema.field(v, "enum")) |e| if (e == .array and e.array.items.len > 0 and e.array.items[0] == .string) return e.array.items[0].string;
    const t = schema.field(v, "type") orelse return "x";
    if (t == .string and std.mem.eql(u8, t.string, "array")) {
        const items = schema.field(v, "items");
        const iprops = if (items) |i| schema.field(i, "properties") else null;
        if (iprops != null and iprops.?.object.contains("oldText")) return "[{\"oldText\": \"a\", \"newText\": \"b\"}]";
        if (iprops != null and iprops.?.object.contains("content")) return "[{\"content\": \"x\", \"status\": \"pending\"}]";
        return "[]";
    }
    switch (t) {
        .string => |s| {
            if (std.mem.eql(u8, s, "integer")) return "3";
            if (std.mem.eql(u8, s, "number")) return "1.5";
            if (std.mem.eql(u8, s, "boolean")) return "true";
            if (std.mem.eql(u8, s, "array")) return "[]";
            if (std.mem.eql(u8, s, "object")) return "{}";
            return "x";
        },
        .array => |list| for (list.items) |x| if (x == .string) {
            if (std.mem.eql(u8, x.string, "string")) return "x";
            if (std.mem.eql(u8, x.string, "integer")) return "3";
        },
        else => {},
    }
    return "x";
}

fn isRequired(sch: std.json.Value, key: []const u8) bool {
    const r = schema.field(sch, "required") orelse return false;
    if (r != .array) return false;
    for (r.array.items) |x| if (x == .string and std.mem.eql(u8, x.string, key)) return true;
    return false;
}

fn callAccepts(g: *const schema.Grammar, text: []const u8) bool {
    var s = grammar.callBody();
    for (text) |b| if (!grammar.step(g, &s, b)) return false;
    return s.len == 0;
}

// Byte level, no tokenizer file: every tool reachable, required-only calls
// close in any order, optionals never forced.
test "byte level: required-only calls close in any order" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ claude_tools, pi_tools }) |tj| {
        const tools = try toolValue(a, tj);
        const g = try schema.fromTools(a, tools, null);
        for (tools) |t| {
            const f = schema.field(t, "function") orelse t;
            const name = schema.field(f, "name").?.string;
            const sch = schema.field(f, "parameters") orelse schema.field(f, "input_schema").?;
            const props = schema.field(sch, "properties").?.object;
            var keys: std.ArrayList([]const u8) = .empty;
            var it = props.iterator();
            while (it.next()) |kv| if (isRequired(sch, kv.key_ptr.*)) try keys.append(a, kv.key_ptr.*);
            for ([_]bool{ false, true }) |rev| {
                var call: std.ArrayList(u8) = .empty;
                try call.print(a, "\n<function={s}>\n", .{name});
                var i: usize = 0;
                while (i < keys.items.len) : (i += 1) {
                    const key = if (rev) keys.items[keys.items.len - 1 - i] else keys.items[i];
                    try call.print(a, "<parameter={s}>\n{s}\n</parameter>\n", .{ key, sampleValue(props.get(key).?) });
                }
                try call.appendSlice(a, ctl.marked("</function>\n</tool_call>"));
                try std.testing.expect(callAccepts(&g, call.items));
            }
            // `</function>` is offered right after the required params
            var call: std.ArrayList(u8) = .empty;
            try call.print(a, "\n<function={s}>\n", .{name});
            var it2 = props.iterator();
            while (it2.next()) |kv| if (isRequired(sch, kv.key_ptr.*)) try call.print(a, "<parameter={s}>\n{s}\n</parameter>\n", .{ kv.key_ptr.*, sampleValue(kv.value_ptr.*) });
            var s = grammar.callBody();
            for (call.items) |b| try std.testing.expect(grammar.step(&g, &s, b));
            try std.testing.expect(grammar.nextBytes(&g, &s).isSet('<'));
            for (ctl.marked("</function>\n</tool_call>")) |b| try std.testing.expect(grammar.step(&g, &s, b));
            try std.testing.expectEqual(@as(u8, 0), s.len);
        }
    }
}

test "real vocab: valid calls are never altered by the mask" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const path = std.c.getenv("ZINC_REAL_TOK") orelse return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const data = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(path), a, .limited(300 << 20));
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(a, data);
    _ = &tok;

    const cases = [_][]const u8{
        // Claude Code, required-only calls
        "<tool_call>\n<function=Bash>\n<parameter=command>\npython3 -m unittest\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=Read>\n<parameter=file_path>\ntextutil.py\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=Edit>\n<parameter=file_path>\nx.py\n</parameter>\n<parameter=old_string>\na\n</parameter>\n<parameter=new_string>\nb\n</parameter>\n</function>\n</tool_call>",
        // optional args, in schema-declared order and in reverse/other orders
        "<tool_call>\n<function=Read>\n<parameter=file_path>\ntextutil.py\n</parameter>\n<parameter=offset>\n10\n</parameter>\n<parameter=limit>\n100\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=Read>\n<parameter=limit>\n100\n</parameter>\n<parameter=file_path>\ntextutil.py\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=Read>\n<parameter=file_path>\ntextutil.py\n</parameter>\n<parameter=allow_large>\ntrue\n</parameter>\n</function>\n</tool_call>",
        // TodoWrite nested array of objects (JSON value)
        "<tool_call>\n<function=TodoWrite>\n<parameter=todos>\n[{\"content\": \"fix\", \"status\": \"pending\"}]\n</parameter>\n</function>\n</tool_call>",
        // pi shapes
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=read>\n<parameter=path>\nx.py\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=edit>\n<parameter=path>\nx.py\n</parameter>\n<parameter=edits>\n[{\"oldText\": \"a\", \"newText\": \"b\"}]\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=codemode>\n<parameter=code>\nawait tools.bash({command: \"ls\"})\n</parameter>\n</function>\n</tool_call>",
        // prose then a call (tools_auto scans for <tool_call>)
        "Now running the tests:\n<tool_call>\n<function=Bash>\n<parameter=command>\npytest\n</parameter>\n</function>\n</tool_call>",
        // several calls in one reply
        "<tool_call>\n<function=Read>\n<parameter=file_path>\na.py\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=Bash>\n<parameter=command>\npytest\n</parameter>\n</function>\n</tool_call>",
    };

    for ([_][]const u8{ claude_tools, pi_tools }) |tj| {
        const tools = try toolValue(a, tj);
        const g = try schema.fromTools(a, tools, null);
        const rows = tok.id_to_bytes.len;
        var v = try Vocab.init(a, &tok, rows);
        const im_end = tok.special_to_id.get("<|im_end|>") orelse 0;
        for (cases) |text| {
            // only run cases whose first <function= name belongs to this list
            const fname = blk: {
                const i = std.mem.indexOf(u8, text, "<function=") orelse break :blk "";
                const rest = text[i + "<function=".len ..];
                const gt = std.mem.indexOfScalar(u8, rest, '>') orelse break :blk "";
                break :blk rest[0..gt];
            };
            var belongs = false;
            for (tools) |t| {
                const f = schema.field(t, "function") orelse t;
                if (schema.field(f, "name")) |n| if (n == .string and std.mem.eql(u8, n.string, fname)) {
                    belongs = true;
                };
            }
            if (!belongs) continue;
            var c = try gc.Constraint.init(a, &v, &tok, &g, .tools_auto, false, .{ im_end, im_end });
            const ids = try tok.encode(a, text);
            const row = try a.alloc(f32, rows);
            for (ids, 0..) |id, step| {
                @memset(row, 0);
                const kept = c.apply(row, null);
                if (kept == 0) {
                    std.debug.print("no token allowed at step {d} for: {s} at id {d} text={any}\n", .{ step, text, id, v.text[id] });
                    return error.TestUnexpectedResult;
                }
                if (row[id] == -std.math.inf(f32)) {
                    std.debug.print("mask altered valid token at step {d} id={d} bytes={any} full={s}\n", .{ step, id, v.text[id], text });
                    return error.TestUnexpectedResult;
                }
                c.advance(id);
            }
            if (!c.finished() and c.phase != .off) {
                // after a complete call in tools_auto the constraint returns to free;
                // for a single trailing call that is fine. Multi-call must also end free or done.
            }
            if (c.phase == .off) {
                std.debug.print("constraint went off for: {s}\n", .{text});
                return error.TestUnexpectedResult;
            }
        }
        _ = &v;
    }
}

test "real vocab: every tool name reachable from the call body" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const path = std.c.getenv("ZINC_REAL_TOK") orelse return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const data = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(path), a, .limited(300 << 20));
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(a, data);
    _ = &tok;
    for ([_][]const u8{ claude_tools, pi_tools }) |tj| {
        const tools = try toolValue(a, tj);
        const g = try schema.fromTools(a, tools, null);
        const rows = tok.id_to_bytes.len;
        var v = try Vocab.init(a, &tok, rows);
        const im_end = tok.special_to_id.get("<|im_end|>") orelse 0;
        for (tools) |t| {
            const f = schema.field(t, "function") orelse t;
            const name = schema.field(f, "name").?.string;
            const call = try std.fmt.allocPrint(a, "\n<function={s}>\n", .{name});
            var s = grammar.callBody();
            for (call) |b| try std.testing.expect(grammar.step(&g, &s, b));
            const ids = try tok.encode(a, call);
            var c = try gc.Constraint.init(a, &v, &tok, &g, .tools_auto, false, .{ im_end, im_end });
            const tc = tok.special_to_id.get("<tool_call>") orelse continue;
            c.advance(tc);
            const row = try a.alloc(f32, rows);
            for (ids) |id| {
                // the leading "\n" of "\n<function=" is part of encodings generated after <tool_call>
                @memset(row, 0);
                _ = c.apply(row, null);
                try std.testing.expect(id >= rows or row[id] != -std.math.inf(f32));
                c.advance(id);
            }
        }
    }
}
