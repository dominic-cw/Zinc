//! `zn service install|uninstall|status|print`: `zn serve` as a systemd user service.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const config = @import("../config.zig");
const resid = @import("../sys/resid.zig");

const unit_name = "zn.service";

pub const Opts = struct {
    exe: []const u8,
    port: u16 = 8080,
    model: ?[]const u8 = null,
    sessions: ?usize = null,
    /// Optional KEY=value file, e.g. ZINC_API_KEY=... (kept out of the unit and `ps`).
    env_file: []const u8,
};

/// One ExecStart word: quoted, with systemd's specifiers (%) and variables ($) escaped.
pub fn quote(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| switch (c) {
        '"', '\\' => try w.print("\\{c}", .{c}),
        '%' => try w.writeAll("%%"),
        '$' => try w.writeAll("$$"),
        else => try w.writeByte(c),
    };
    try w.writeByte('"');
}

pub fn unitText(w: *std.Io.Writer, o: Opts) !void {
    try w.writeAll("[Unit]\nDescription=ZInC inference server (zn serve)\nAfter=network.target\n\n[Service]\nType=simple\nExecStart=");
    try quote(w, o.exe);
    try w.print(" serve --port {d}", .{o.port});
    if (o.model) |m| {
        try w.writeAll(" --model ");
        try quote(w, m);
    }
    if (o.sessions) |n| try w.print(" --sessions {d}", .{n});
    try w.writeAll("\nEnvironmentFile=-");
    // a path, not a command line: only specifiers need escaping
    for (o.env_file) |c| if (c == '%') try w.writeAll("%%") else try w.writeByte(c);
    // usage (1) and a missing or bad model (4) do not get better by restarting
    try w.writeAll("\nRestart=on-failure\nRestartSec=5\nRestartPreventExitStatus=1 4\nTimeoutStopSec=30\n");
    // a floor for the experts' pages: it holds where the slices above grant one (zn doctor)
    const floor = resid.need(@import("../engine/placement.zig").qwen4.experts_file);
    // the unit's own cgroup takes the floor: never re-run into a scope outside it
    try w.print("MemoryMin={d}\nMemoryLow={d}\nEnvironment=ZINC_NO_SCOPE=1\n\n[Install]\nWantedBy=default.target\n", .{ floor, floor });
}

fn systemctl(io: std.Io, a: std.mem.Allocator, args: []const []const u8) bool {
    const argv = a.alloc([]const u8, args.len + 2) catch return false;
    argv[0] = "systemctl";
    argv[1] = "--user";
    @memcpy(argv[2..], args);
    var child = std.process.spawn(io, .{ .argv = argv }) catch return false;
    const t = child.wait(io) catch return false;
    return t.success();
}

const usage =
    \\usage: zn service install [--port N] [--model DIR] [--sessions N] [--no-start]
    \\       zn service uninstall | status | print [options as for install]
    \\  A systemd user unit for `zn serve`; logs go to the journal (journalctl --user -u zn -f).
    \\  Devices, context and ASCII mode come from ~/.zinc/config.json (zn setup).
    \\
;

/// systemd exists only on Linux; elsewhere `zn service` explains itself and writes nothing.
pub fn supported(tag: std.Target.Os.Tag) bool {
    return tag == .linux;
}

pub fn run(io: std.Io, a: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    const bad = @backingInt(config.ExitCode.usage);
    if (!supported(@import("builtin").os.tag)) {
        try out.writeAll("zn service needs systemd (Linux). On macOS or Windows run `zn serve` (or use launchd / Task Scheduler)\n");
        try out.flush();
        return bad;
    }
    if (args.len == 0) {
        try out.writeAll(usage);
        try out.flush();
        return bad;
    }
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const data = try std.fmt.allocPrint(a, "{s}/{s}", .{ home, config.dataDirName(io, home) });
    var exe_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = libc.readlink("/proc/self/exe", &exe_buf, exe_buf.len);
    // the port zn serve would take (ZINC_PORT, config.json), so zn chat/status find it
    var o: Opts = .{ .exe = if (n > 0) exe_buf[0..@intCast(n)] else "zn", .port = @import("running.zig").servePort(io, a, home), .env_file = try std.fmt.allocPrint(a, "{s}/serve.env", .{data}) };
    var start = true;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const f = args[i];
        if (std.mem.eql(u8, f, "--no-start")) {
            start = false;
            continue;
        }
        if (i + 1 >= args.len) {
            _ = try @import("cli_io.zig").badFlag(out, "service", f, usage);
            return bad;
        }
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, f, "--port")) o.port = std.fmt.parseInt(u16, v, 10) catch {
            _ = try @import("cli_io.zig").badFlag(out, "service", f, usage);
            return bad;
        } else if (std.mem.eql(u8, f, "--model")) o.model = v else if (std.mem.eql(u8, f, "--sessions")) o.sessions = std.fmt.parseInt(usize, v, 10) catch {
            _ = try @import("cli_io.zig").badFlag(out, "service", f, usage);
            return bad;
        } else {
            _ = try @import("cli_io.zig").badFlag(out, "service", f, usage);
            return bad;
        }
    }
    const cfg_home = if (libc.getenv("XDG_CONFIG_HOME")) |x| std.mem.span(x) else try std.fmt.allocPrint(a, "{s}/.config", .{home});
    const dir = try std.fmt.allocPrint(a, "{s}/systemd/user", .{cfg_home});
    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, unit_name });
    const cmd = args[0];
    if (std.mem.eql(u8, cmd, "print")) {
        try unitText(out, o);
    } else if (std.mem.eql(u8, cmd, "install")) {
        var buf: std.Io.Writer.Allocating = .init(a);
        try unitText(&buf.writer, o);
        try std.Io.Dir.cwd().createDirPath(io, dir);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = buf.written() });
        try out.print("zn service: wrote {s}\n", .{path});
        try out.flush();
        if (!systemctl(io, a, &.{"daemon-reload"})) try out.writeAll("zn service: systemctl --user daemon-reload failed (is a user systemd running?)\n");
        if (start and !systemctl(io, a, &.{ "enable", "--now", unit_name })) try out.writeAll("zn service: could not start it; see systemctl --user status zn\n");
        try out.print("  logs:   journalctl --user -u zn -f\n  status: zn service status\n  an API key: ZINC_API_KEY=... in {s}\n", .{o.env_file});
        try lingerHint(io, a, out);
    } else if (std.mem.eql(u8, cmd, "uninstall")) {
        _ = systemctl(io, a, &.{ "disable", "--now", unit_name });
        std.Io.Dir.cwd().deleteFile(io, path) catch {};
        _ = systemctl(io, a, &.{"daemon-reload"});
        try out.print("zn service: removed {s}\n", .{path});
    } else if (std.mem.eql(u8, cmd, "status")) {
        try out.flush();
        _ = systemctl(io, a, &.{ "status", "--no-pager", unit_name });
        try lingerHint(io, a, out);
    } else {
        _ = try @import("cli_io.zig").badFlag(out, "service", cmd, usage);
        return bad;
    }
    try out.flush();
    return 0;
}

/// User services stop at logout and start at login unless lingering is on.
fn lingerHint(io: std.Io, a: std.mem.Allocator, out: *std.Io.Writer) !void {
    const user = std.mem.span(libc.getenv("USER") orelse return);
    const p = try std.fmt.allocPrint(a, "/var/lib/systemd/linger/{s}", .{user});
    if (std.Io.Dir.cwd().access(io, p, .{})) |_| return else |_| {}
    try out.print("  to start at boot without logging in:  loginctl enable-linger {s}\n", .{user});
}

test "service install --port x names the flag and returns 1 before writing" {
    if (!supported(@import("builtin").os.tag)) return error.SkipZigTest; // systemd only: elsewhere install stops before the flags
    const testing = std.testing;
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    try testing.expectEqual(@as(u8, 1), try run(testing.io, arena.allocator(), &.{ "install", "--port", "x" }, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "unknown flag '--port'") != null);
}

test "supported: systemd only on Linux" {
    try std.testing.expect(supported(.linux));
    try std.testing.expect(!supported(.macos));
    try std.testing.expect(!supported(.windows));
}

test "unit text: restart policy, journal, escaping" {
    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try unitText(&w, .{ .exe = "/home/a b/.local/bin/zn", .port = 9000, .model = "/m/100%\"$x", .sessions = 2, .env_file = "/h/.zinc/serve.env" });
    const t = w.buffered();
    try std.testing.expect(std.mem.indexOf(u8, t, "ExecStart=\"/home/a b/.local/bin/zn\" serve --port 9000 --model \"/m/100%%\\\"$$x\" --sessions 2\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "\nRestart=on-failure\n") != null);
    // no LimitMEMLOCK: past the user manager's hard limit systemd refuses to start the unit
    try std.testing.expect(std.mem.indexOf(u8, t, "LimitMEMLOCK") == null);
    try std.testing.expect(std.mem.indexOf(u8, t, "\nMemoryMin=18221105152\nMemoryLow=18221105152\nEnvironment=ZINC_NO_SCOPE=1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "\nRestartPreventExitStatus=1 4\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "\nEnvironmentFile=-/h/.zinc/serve.env\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, t, "[Install]\nWantedBy=default.target\n"));
    // no StandardOutput= override: the journal is systemd's default
    try std.testing.expect(std.mem.indexOf(u8, t, "StandardOutput") == null);
    w = .fixed(&buf);
    try unitText(&w, .{ .exe = "zn", .env_file = "e" });
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "ExecStart=\"zn\" serve --port 8080\n") != null);
}
