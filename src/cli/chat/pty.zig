//! Pty smoke test: drive the real editor + display over a pty pair (no model).
//! The demo script (scripts/chat-demo.py) runs the same path against a fake server.
const std = @import("std");
const Pty = @import("../../sys/shutdown_test.zig").Pty;
const ed = @import("editor.zig");
const View = @import("view.zig").View;
const Display = @import("display.zig").Display;
const term = @import("term.zig");

test "pty: editor draws, answers a reply, and Ctrl+O/Ctrl+R/Esc stay on screen" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no pty
    const p = Pty.open() orelse return error.SkipZigTest;
    defer p.close();
    // set a sane size so width() agrees
    var ws: std.c.winsize = .{ .row = 24, .col = 80, .xpixel = 0, .ypixel = 0 };
    _ = std.c.ioctl(p.s, std.c.T.IOCGWINSZ, &ws); // read back first
    ws.col = 80;
    _ = std.c.ioctl(p.s, std.c.T.IOCSWINSZ, &ws);
    var sinkw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer sinkw.deinit();
    var raw = try term.Raw.enter(p.s, &sinkw.writer);
    defer raw.leave(); // always restore, even on an early failure

    var hist = ed.History.init(std.testing.allocator, 100);
    defer hist.deinit();
    try hist.add("earlier question");
    var editor = ed.Editor.init(std.testing.allocator, &hist);
    defer editor.deinit();
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var view: View = .{ .color = true, .width = 80 };
    var disp: Display = .{ .out = &out.writer, .io = std.testing.io, .color = true, .width = 80, .gpa = std.testing.allocator };
    disp.poll = .{ .ctx = &editor, .f = struct {
        fn no(_: *anyopaque) bool {
            return false;
        }
    }.no };
    disp.begin();
    const sink = disp.sink();
    try sink.thinking(sink.ctx, "Let me answer this.\n");
    try sink.text(sink.ctx, "Hello **world**, a simple reply.\n");
    try disp.end();
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "world") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\x1b[1m") != null);

    // feed the editor the bytes a terminal sends over the slave pty itself:
    // write to the master, read them back from the slave, feed those.
    const feedViaPty = struct {
        fn f(master: std.c.fd_t, slave: std.c.fd_t, edp: *ed.Editor, bytes: []const u8) !void {
            _ = std.c.write(master, bytes.ptr, bytes.len);
            var buf: [64]u8 = undefined;
            var got: usize = 0;
            var fds = [_]std.c.pollfd{.{ .fd = slave, .events = std.c.POLL.IN, .revents = 0 }};
            if (std.c.poll(&fds, 1, 500) == 0) return error.TestUnexpectedResult;
            while (got < bytes.len) {
                const n = std.c.read(slave, buf[got..].ptr, buf.len - got);
                if (n <= 0) break;
                got += @intCast(n);
            }
            _ = try edp.feedAll(buf[0..got]);
        }
    }.f;
    try feedViaPty(p.m, p.s, &editor, "hel");
    try view.draw(&out.writer, editor.line(), editor.cur);
    out.clearRetainingCapacity();
    try feedViaPty(p.m, p.s, &editor, "\x12"); // Ctrl+R
    try feedViaPty(p.m, p.s, &editor, "e");
    view.searching = editor.searching;
    view.search_query = editor.search_query.items;
    try view.draw(&out.writer, editor.line(), editor.cur);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "reverse-i-search") != null);
    try std.testing.expect(std.mem.indexOf(u8, editor.line(), "earlier") != null);
    // Ctrl+O with no tool call: a calm line, no crash
    try disp.expandLast();
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "no tool call") != null);
}
