const std = @import("std");
const bpe = @import("../tok/bpe.zig");

/// `zn tokenize --tokenizer FILE --text FILE`: the token ids, one line of JSON, for
/// comparing with the reference `tokenizers` library.
pub fn run(io: std.Io, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var tok_path: ?[]const u8 = null;
    var text_path: ?[]const u8 = null;
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--tokenizer")) tok_path = args[i + 1] else if (std.mem.eql(u8, args[i], "--text")) text_path = args[i + 1] else return badFlag(out, args[i]);
    }
    if (i != args.len) return badFlag(out, args[i]);
    if (tok_path == null or text_path == null) return usage(out);
    const cwd = std.Io.Dir.cwd();
    const tj = cwd.readFileAlloc(io, tok_path.?, arena, .limited(256 << 20)) catch |e| {
        try out.print("zn tokenize: cannot read tokenizer '{s}': {s}\n", .{ tok_path.?, @errorName(e) });
        try out.flush();
        return 1;
    };
    var tok = bpe.Tokenizer.loadHuggingFaceJson(arena, tj) catch |e| {
        try out.print("zn tokenize: cannot parse tokenizer '{s}': {s}\n", .{ tok_path.?, @errorName(e) });
        try out.flush();
        return 4;
    };
    const text = cwd.readFileAlloc(io, text_path.?, arena, .limited(64 << 20)) catch |e| {
        try out.print("zn tokenize: cannot read text file '{s}': {s}\n", .{ text_path.?, @errorName(e) });
        try out.flush();
        return 1;
    };
    const ids = tok.encode(arena, text) catch |e| {
        try out.print("zn tokenize: cannot encode '{s}': {s}\n", .{ text_path.?, @errorName(e) });
        try out.flush();
        return 1;
    };
    try out.writeAll("[");
    for (ids, 0..) |id, k| try out.print("{s}{d}", .{ if (k == 0) "" else ",", id });
    try out.writeAll("]\n");
    try out.flush();
    return 0;
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn tokenize --tokenizer tokenizer.json --text FILE\n");
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "tokenize", flag, "usage: zn tokenize --tokenizer tokenizer.json --text FILE\n");
}

test "tokenize: a missing --text file names the path and returns nonzero" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = @import("../engine/testdata.zig").tokenizer });
    var tok_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const tok_abs = try std.fmt.allocPrint(std.testing.allocator, "{s}/tokenizer.json", .{tok_buf[0..try tmp.dir.realPath(io, &tok_buf)]});
    defer std.testing.allocator.free(tok_abs);
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const code = try run(io, arena.allocator(), &.{ "--tokenizer", tok_abs, "--text", "/nonexistent/text-xyz" }, &out.writer);
    try std.testing.expect(code != 0);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "/nonexistent/text-xyz") != null);
}

test "tokenize: an unknown flag names the flag, shows usage, exits nonzero" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try std.testing.expectEqual(@as(u8, 1), try run(std.testing.io, std.testing.allocator, &.{"--bogus"}, &out.writer));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "zn tokenize: unknown flag '--bogus'\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn tokenize ") != null);
}
