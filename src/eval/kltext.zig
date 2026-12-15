//! The KL texts: one file a domain in DIR/kl/, built from the fetched datasets, each
//! checked against the built-in calibration text (no shared 13-gram, ngram.zig).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const man = @import("manifest.zig");
const ngram = @import("ngram.zig");
const zipr = @import("../tools/zipr.zig");
const calib = @import("../cli/setup_steps.zig").calib_text;
const Value = std.json.Value;

/// Bytes a domain text holds: plenty for 12,800 tokens of any of them.
pub const cap = 200_000;

/// Write DIR/kl/DOMAIN.txt for every manifest domain. False if one shares a 13-gram
/// with the calibration text (it is still written, to inspect).
pub fn writeAll(io: std.Io, a: std.mem.Allocator, m: man.Manifest, dir: []const u8, out: *std.Io.Writer) !bool {
    var set = try ngram.Set.init(a, calib);
    defer set.deinit(a);
    const kl = try std.fs.path.join(a, &.{ dir, "kl" });
    try std.Io.Dir.cwd().createDirPath(io, kl);
    var clean = true;
    for (m.kl.domains) |d| {
        var srcs: std.ArrayList([]const u8) = .empty;
        var it = std.mem.tokenizeScalar(u8, d.from, ' ');
        while (it.next()) |name| {
            const ds = m.dataset(name) orelse return error.BadManifest;
            try srcs.append(a, try std.Io.Dir.cwd().readFileAlloc(io, try man.path(a, dir, ds), a, .limited(1 << 30)));
        }
        const text = try build(a, d.name, srcs.items);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/{s}.txt", .{ kl, d.name }), .data = text });
        const hits = set.count(text);
        try out.print("  kl/{s}.txt: {d} KB, {d} 13-grams shared with the calibration text{s}\n", .{ d.name, text.len >> 10, hits, if (hits > 0) "  CONTAMINATED" else "" });
        if (hits > 0) clean = false;
    }
    return clean;
}

/// The KL texts `zn eval fetch` wrote (~/.zinc/evals/kl/*.txt), none when absent: what
/// calibration must not see (zn compile, zn calib-gen).
pub fn heldOut(io: std.Io, a: std.mem.Allocator) ![]const []const u8 {
    const home = std.mem.span(libc.getenv("HOME") orelse return &.{});
    const dir = try std.fmt.allocPrint(a, "{s}/{s}/evals/kl", .{ home, @import("../config.zig").dataDirName(io, home) });
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return &.{};
    defer d.close(io);
    var l: std.ArrayList([]const u8) = .empty;
    var it = d.iterate();
    while (try it.next(io)) |e| if (std.mem.endsWith(u8, e.name, ".txt")) try l.append(a, try d.readFileAlloc(io, e.name, a, .limited(64 << 20)));
    return l.items;
}

/// 13-grams `text` shares with any of `held`.
pub fn shared(a: std.mem.Allocator, text: []const u8, held: []const []const u8) !usize {
    var s = try ngram.Set.init(a, text);
    defer s.deinit(a);
    var n: usize = 0;
    for (held) |h| n += s.count(h);
    return n;
}

/// One domain's text from its source files' bytes.
pub fn build(a: std.mem.Allocator, domain: []const u8, srcs: []const []const u8) ![]const u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    const eq = std.mem.eql;
    if (eq(u8, domain, "wiki")) {
        const z = try zipr.Zip.open(a, srcs[0]);
        const e = z.find("wikitext-2-raw/wiki.test.raw") orelse return error.BadDataset;
        try w.writer.writeAll(try z.read(a, e, 64 << 20));
    } else if (eq(u8, domain, "code")) {
        for (srcs) |s| try w.writer.writeAll(s);
    } else if (eq(u8, domain, "chat")) {
        try oasst(a, try zipr.inflate(a, srcs[0], .gzip, 1 << 30), &w.writer);
    } else if (eq(u8, domain, "tools")) {
        try hermes(a, srcs[0], &w.writer);
    } else if (eq(u8, domain, "math")) {
        try gsm(a, srcs[0], &w.writer);
    } else return error.UnknownDomain;
    return cut(w.written());
}

/// At most `cap` bytes, ended at a line.
fn cut(s: []const u8) []const u8 {
    if (s.len <= cap) return s;
    const nl = std.mem.lastIndexOfScalar(u8, s[0..cap], '\n') orelse cap;
    return s[0 .. nl + 1];
}

fn turn(w: *std.Io.Writer, role: []const u8, text: []const u8) !void {
    try w.print("<|im_start|>{s}\n{s}<|im_end|>\n", .{ role, text });
}

fn str(v: Value, k: []const u8) []const u8 {
    const x = if (v == .object) v.object.get(k) orelse return "" else return "";
    return if (x == .string) x.string else "";
}

/// English trees in order; at each turn the reply ranked first (rank 0, else the first).
fn oasst(a: std.mem.Allocator, body: []const u8, w: *std.Io.Writer) !void {
    var it = std.mem.tokenizeScalar(u8, body, '\n');
    while (it.next()) |l| {
        if (w.end > cap) return;
        const v = std.json.parseFromSliceLeaky(Value, a, l, .{}) catch continue;
        var m = (if (v == .object) v.object.get("prompt") else null) orelse continue;
        if (!std.mem.eql(u8, str(m, "lang"), "en")) continue;
        while (true) {
            try turn(w, if (std.mem.eql(u8, str(m, "role"), "prompter")) "user" else "assistant", str(m, "text"));
            const rs = m.object.get("replies") orelse break;
            if (rs != .array or rs.array.items.len == 0) break;
            var best = rs.array.items[0];
            for (rs.array.items) |r| if (r.object.get("rank")) |k| if (k == .integer and k.integer == 0) {
                best = r;
            };
            m = best;
        }
        try w.writeAll("\n");
    }
}

/// Function-calling conversations: system (with the tools), user, assistant tool calls,
/// tool results.
fn hermes(a: std.mem.Allocator, body: []const u8, w: *std.Io.Writer) !void {
    const v = try std.json.parseFromSliceLeaky(Value, a, body, .{});
    if (v != .array) return error.BadDataset;
    for (v.array.items) |c| {
        if (w.end > cap) return;
        const conv = (if (c == .object) c.object.get("conversations") else null) orelse continue;
        if (conv != .array) continue;
        for (conv.array.items) |m| {
            const from = str(m, "from");
            const role = if (std.mem.eql(u8, from, "human")) "user" else if (std.mem.eql(u8, from, "gpt")) "assistant" else from;
            try turn(w, role, str(m, "value"));
        }
        try w.writeAll("\n");
    }
}

/// Question and worked answer, calculator notes (<<48/2=24>>) dropped.
fn gsm(a: std.mem.Allocator, body: []const u8, w: *std.Io.Writer) !void {
    var it = std.mem.tokenizeScalar(u8, body, '\n');
    while (it.next()) |l| {
        if (w.end > cap) return;
        const v = try std.json.parseFromSliceLeaky(Value, a, l, .{});
        try w.print("Question: {s}\nAnswer: ", .{str(v, "question")});
        var s = str(v, "answer");
        while (std.mem.indexOf(u8, s, "<<")) |i| {
            try w.writeAll(s[0..i]);
            const j = std.mem.indexOfPos(u8, s, i, ">>") orelse break;
            s = s[j + 2 ..];
        }
        try w.print("{s}\n\n", .{s});
    }
}

const t = std.testing;

test "kltext: chat, tools and math renderings" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const trees =
        \\{"prompt":{"lang":"de","role":"prompter","text":"Hallo","replies":[]}}
        \\{"prompt":{"lang":"en","role":"prompter","text":"Hi?","replies":[{"role":"assistant","text":"worse","rank":1},{"role":"assistant","text":"Hello!","rank":0,"replies":[]}]}}
    ;
    var w: std.Io.Writer.Allocating = .init(a);
    try oasst(a, trees, &w.writer);
    try t.expectEqualStrings("<|im_start|>user\nHi?<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n\n", w.written());
    w.clearRetainingCapacity();
    try hermes(a, "[{\"conversations\":[{\"from\":\"human\",\"value\":\"q\"},{\"from\":\"gpt\",\"value\":\"<tool_call>x</tool_call>\"},{\"from\":\"tool\",\"value\":\"r\"}]}]", &w.writer);
    try t.expectEqualStrings("<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<tool_call>x</tool_call><|im_end|>\n<|im_start|>tool\nr<|im_end|>\n\n", w.written());
    w.clearRetainingCapacity();
    try gsm(a, "{\"question\":\"Q?\",\"answer\":\"2*3 = <<2*3=6>>6 so\\n#### 6\"}", &w.writer);
    try t.expectEqualStrings("Question: Q?\nAnswer: 2*3 = 6 so\n#### 6\n\n", w.written());
    try t.expectEqualStrings("ab\n", cut("ab\n"));
}
