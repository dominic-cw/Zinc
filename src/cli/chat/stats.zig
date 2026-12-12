//! The line after a reply: the most detailed form that fits the width.
const std = @import("std");
const Stats = @import("turn.zig").Stats;
const text = @import("text.zig");
const wrap = @import("wrap.zig");

pub const count = @import("../../sys/ui.zig").count;

/// "  41.2 tok/s    142 tok  ttft  0.84 s  prompt    23 (+1.1K cached)  mtp  78%  ctx 85/32K":
/// numbers right-aligned; the most detailed form that fits the width.
pub fn line(buf: []u8, s: Stats, width: usize) []const u8 {
    var a: [16]u8 = undefined;
    var b: [16]u8 = undefined;
    var c: [16]u8 = undefined;
    const ctx = .{ count(&a, s.context), count(&b, s.limit) };
    const first = if (s.ttft_ns > 0) s.ttft_ns else s.prefill_ns;
    const ttft = @as(f64, @floatFromInt(first)) / 1e9;
    const flag = if (s.interrupted) "  stopped" else if (s.context_full) "  cut: context full" else if (s.truncated) "  cut" else if (s.answered_now) "  answered now" else if (s.think_cut) "  thinking capped" else "";
    const pct: u64 = if (s.drafted == 0) 0 else s.accepted * 100 / s.drafted;
    var tmp: [256]u8 = undefined;
    var mid: [256]u8 = undefined;
    const head = std.fmt.bufPrint(&mid, "{d: >6.1} tok/s  {d: >5} tok  ttft {d: >5.2} s", .{ s.tokPerS(), s.tokens, ttft }) catch return "";
    const tail = std.fmt.bufPrint(&tmp, "  ctx {s}/{s}{s}", .{ ctx[0], ctx[1], flag }) catch return "";
    var full: [256]u8 = undefined;
    var more: []const u8 = "";
    var more_buf: [96]u8 = undefined;
    if (s.prompt > 0) more = std.fmt.bufPrint(&more_buf, "  prompt {d: >5} (+{s} cached)", .{ s.prompt -| s.reused, count(&c, s.reused) }) catch "";
    var mtp_buf: [32]u8 = undefined;
    const mtp = if (s.drafted > 0) std.fmt.bufPrint(&mtp_buf, "  mtp {d: >3}%", .{pct}) catch "" else "";
    var f2: [256]u8 = undefined;
    var f3: [256]u8 = undefined;
    const forms = [_][]const u8{
        std.fmt.bufPrint(&full, "{s}{s}{s}{s}", .{ head, more, mtp, tail }) catch "",
        std.fmt.bufPrint(&f2, "{s}{s}{s}", .{ head, mtp, tail }) catch "",
        std.fmt.bufPrint(&f3, "{s}{s}", .{ head, tail }) catch "",
    };
    for (forms) |f| if (f.len > 0 and text.width(f) <= width) {
        @memcpy(buf[0..f.len], f);
        return buf[0..f.len];
    };
    const short = std.fmt.bufPrint(buf, "{d:.1} tok/s  {d} tok  ctx {s}/{s}{s}", .{ s.tokPerS(), s.tokens, ctx[0], ctx[1], flag }) catch return "";
    const t = wrap.truncate(&tmp, short, width);
    if (t.ptr != buf.ptr) @memcpy(buf[0..t.len], t);
    return buf[0..t.len];
}

test "token counts in K and M" {
    var b: [16]u8 = undefined;
    try std.testing.expectEqualStrings("85", count(&b, 85));
    try std.testing.expectEqualStrings("1.5K", count(&b, 1536));
    try std.testing.expectEqualStrings("32K", count(&b, 32768));
    try std.testing.expectEqualStrings("4K", count(&b, 4096));
    try std.testing.expectEqualStrings("1M", count(&b, 1 << 20));
}

test "the stats line drops detail to fit" {
    var buf: [256]u8 = undefined;
    const s: Stats = .{ .tokens = 62, .prompt = 1123, .reused = 1100, .prefill_ns = 1_990_000_000, .ttft_ns = 2_100_000_000, .decode_ns = 2_541_666_667, .context = 85, .limit = 32768, .drafted = 40, .accepted = 31 };
    try std.testing.expectEqualStrings("  24.0 tok/s     62 tok  ttft  2.10 s  prompt    23 (+1.1K cached)  mtp  77%  ctx 85/32K", line(&buf, s, 100));
    try std.testing.expectEqualStrings("  24.0 tok/s     62 tok  ttft  2.10 s  mtp  77%  ctx 85/32K", line(&buf, s, 70));
    try std.testing.expectEqualStrings("  24.0 tok/s     62 tok  ttft  2.10 s  ctx 85/32K", line(&buf, .{ .tokens = 62, .prompt = 23, .prefill_ns = 2_100_000_000, .decode_ns = 2_541_666_667, .context = 85, .limit = 32768 }, 52));
    try std.testing.expect(text.width(line(&buf, s, 20)) <= 20);
}

// ZINC_UI_DEMO=1: the stats line after replies (stderr, between markers).
test "demo: chat stats lines" {
    if (std.c.getenv("ZINC_UI_DEMO") == null) return;
    const rows = [_]Stats{
        .{ .tokens = 142, .prompt = 38, .prefill_ns = 590_000_000, .ttft_ns = 640_000_000, .decode_ns = 4_700_000_000, .context = 180, .limit = 1 << 20 },
        .{ .tokens = 311, .prompt = 18500, .reused = 17900, .prefill_ns = 9_100_000_000, .ttft_ns = 9_300_000_000, .decode_ns = 11_200_000_000, .context = 18811, .limit = 1 << 20, .drafted = 400, .accepted = 312 },
        .{ .tokens = 2048, .prompt = 412, .reused = 380, .prefill_ns = 6_100_000_000, .decode_ns = 79_000_000_000, .context = 2460, .limit = 2048, .truncated = true },
    };
    var buf: [256]u8 = undefined;
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    for (rows) |s| aw.writer.print("{s}\n", .{line(&buf, s, 120)}) catch {};
    @import("../../sys/ui.zig").demo("AFTER", aw.written());
    aw.clearRetainingCapacity();
    for (rows) |s| aw.writer.print("\x1b[2m{s}\x1b[0m\n", .{line(&buf, s, 120)}) catch {};
    @import("../../sys/ui.zig").demo("AFTER-ANSI", aw.written());
}
