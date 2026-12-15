//! Plain `zn` (the main commands), `zn status` and `zn stop`.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const running = @import("running.zig");
const hc = @import("hclient.zig");
const rate = @import("chat/remote_info.zig").rate;
const cli_io = @import("cli_io.zig");

pub const no_args_usage = "usage: zn {s} (no arguments)\n";

/// `zn status|stop|pause|resume --bogus`: message + usage + usage status, else null.
pub fn badExtra(cmd: []const u8, args: []const []const u8, out: *std.Io.Writer) !?u8 {
    if (args.len == 0) return null;
    var u: [64]u8 = undefined;
    const usage = try std.fmt.bufPrint(&u, no_args_usage, .{cmd});
    return @as(?u8, try cli_io.badFlag(out, cmd, args[0], usage));
}

/// status/stop/power with the no-args check first; the valid path is unchanged.
pub fn runStatus(io: std.Io, a: std.mem.Allocator, t: running.Target, args: []const []const u8, out: *std.Io.Writer) !u8 {
    if (try badExtra("status", args, out)) |c| return c;
    return status(io, a, t, out);
}

pub fn runStop(io: std.Io, a: std.mem.Allocator, t: running.Target, args: []const []const u8, out: *std.Io.Writer) !u8 {
    if (try badExtra("stop", args, out)) |c| return c;
    return stop(io, a, t, 60, out);
}

pub fn runPower(a: std.mem.Allocator, t: running.Target, pause: bool, args: []const []const u8, out: *std.Io.Writer) !u8 {
    if (try badExtra(if (pause) "pause" else "resume", args, out)) |c| return c;
    return power(a, t, pause, out);
}

pub fn commands(io: std.Io, a: std.mem.Allocator, home: []const u8, out: *std.Io.Writer) !void {
    const t = running.target(io, a, home);
    try out.print(
        \\ZInC: a local Qwen4-35B-A3B
        \\
        \\  zn serve         start the server: chat UI and OpenAI/Anthropic APIs
        \\  zn chat          chat in the terminal (uses the running server if there is one)
        \\  zn setup         download the model, quantize the experts, pick devices
        \\  zn status        is the server running? its model, speed, memory, conversations
        \\  zn stop          stop the server (`zn serve` or `zn service`)
        \\  zn pause|resume  free the server's RAM and VRAM caches now / bring them back
        \\  zn doctor        check this machine
        \\  zn claude|codex  run Claude Code or Codex on the local model
        \\  zn compile       build the model package
        \\  zn bench model   measure speed and quality here
        \\  zn bench --share  one Markdown table to paste (system, placement, medians)
        \\
        \\  web UI: http://127.0.0.1:{d}   (when `zn serve` runs)
        \\  zn --help lists every command.
        \\
    , .{t.port});
    try out.flush();
}

/// Who serves on the port, or would: the server's pid (from /health) or the pid file's.
fn serverPid(io: std.Io, a: std.mem.Allocator, t: running.Target, h: ?std.json.ObjectMap) ?libc.pid_t {
    if (h) |o| if (o.get("pid")) |p| if (p == .integer) return @intCast(p.integer);
    return switch (running.pidState(io, a, t)) {
        .live => |p| p,
        else => null,
    };
}

fn int(o: std.json.ObjectMap, k: []const u8) i64 {
    const v = o.get(k) orelse return 0;
    return if (v == .integer) v.integer else 0;
}

/// The fetch-failure line for `power`: only a refused connection means no server;
/// anything else (a read timeout surfaces as BadReply) means a live server that
/// did not answer in time. `{d}` takes the port.
pub fn powerError(e: anyerror) []const u8 {
    return if (e == error.ConnectionRefused) "zn: no server on port {d}" else "zn: the server did not answer in 120 s";
}

/// `zn pause` / `zn resume`: POST /zinc/pause or /zinc/resume to the running server.
pub fn power(a: std.mem.Allocator, t: running.Target, pause: bool, out: *std.Io.Writer) !u8 {
    const path = if (pause) "/zinc/pause" else "/zinc/resume";
    defer out.flush() catch {};
    const r = hc.fetch(a, "POST", t.port, path, t.key, "", 120) catch |e| {
        if (e == error.ConnectionRefused) {
            try out.print(powerError(error.ConnectionRefused) ++ "\n", .{t.port});
        } else {
            try out.print("{s}\n", .{powerError(e)});
        }
        return 1;
    };
    if (r.status != 200) {
        try out.print("zn: {s}: HTTP {d}: {s}\n", .{ path, r.status, r.body });
        return 1;
    }
    try out.print("zn: {s}: {s}\n", .{ if (pause) "paused (RAM and VRAM caches freed; a request or `zn resume` brings them back)" else "resumed (experts come back in the background)", r.body });
    return 0;
}

/// VmRSS of the process in MiB.
fn rssMib(pid: libc.pid_t) ?u64 {
    var pb: [64]u8 = undefined;
    const fd = libc.open(std.fmt.bufPrintSentinel(&pb, "/proc/{d}/status", .{pid}, 0) catch return null, .{});
    if (fd < 0) return null;
    defer _ = libc.close(fd);
    var buf: [8192]u8 = undefined; // /proc files report size 0: read, not stat
    const n = libc.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    const s = buf[0..@intCast(n)];
    const at = std.mem.indexOf(u8, s, "VmRSS:") orelse return null;
    var it = std.mem.tokenizeAny(u8, s[at + 6 ..], " \t");
    return (std.fmt.parseInt(u64, it.next() orelse return null, 10) catch return null) >> 10;
}

/// The process's GPU memory in MiB (nvidia-smi), or null.
fn vramMib(a: std.mem.Allocator, io: std.Io, pid: libc.pid_t) ?u64 {
    const r = std.process.run(a, io, .{ .argv = &.{ "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits" }, .timeout = .{ .duration = .{ .raw = .fromSeconds(5), .clock = .awake } } }) catch return null;
    var lines = std.mem.splitScalar(u8, r.stdout, '\n');
    while (lines.next()) |l| {
        var f = std.mem.tokenizeAny(u8, l, ", ");
        const p = std.fmt.parseInt(libc.pid_t, f.next() orelse continue, 10) catch continue;
        if (p == pid) return std.fmt.parseInt(u64, f.next() orelse return null, 10) catch null;
    }
    return null;
}

fn propsModel(a: std.mem.Allocator, t: running.Target) ?[]const u8 {
    const r = hc.fetch(a, "GET", t.port, "/props", t.key, "", 3) catch return null;
    if (r.status != 200) return null;
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, r.body, .{}) catch return null;
    if (v != .object) return null;
    const m = v.object.get("model_path") orelse return null;
    return if (m == .string and m.string.len > 0) m.string else null;
}

pub fn status(io: std.Io, a: std.mem.Allocator, t: running.Target, out: *std.Io.Writer) !u8 {
    const svc = running.serviceInstalled(io, t);
    const svc_on = svc and running.serviceActive(io, a, t);
    const h = running.probe(a, t.port) orelse {
        switch (running.pidState(io, a, t)) {
            .live => |p| try out.print("zn: starting (pid {d}, loading the model); port {d}\n", .{ p, t.port }),
            .stale => |p| try out.print("zn: not running (removed a stale pid file: {d})\n", .{p}),
            .none => try out.print("zn: not running (port {d}); start it with `zn serve`\n", .{t.port}),
        }
        if (svc) try out.print("  service: installed, {s}\n", .{if (svc_on) "active (starting?)" else "inactive (systemctl --user start zn)"});
        try out.flush();
        return 1;
    };
    const pid = serverPid(io, a, t, h) orelse 0;
    const up: u64 = @intCast(@max(0, int(h, "uptime_s")));
    try out.print("zn: running on http://127.0.0.1:{d} (pid {d}, up {d}h{d:0>2}m){s}\n", .{ t.port, pid, up / 3600, up / 60 % 60, if (svc_on) " as the systemd service" else "" });
    var model: []const u8 = if (h.get("model")) |m| (if (m == .string) m.string else "?") else "?";
    if (propsModel(a, t)) |m| model = m;
    try out.print("  model:  {s}\n  speed:  {d:.1} tok/s last reply, {d} tokens generated\n", .{ model, rate(h), int(h, "tokens_generated") });
    if (rssMib(pid)) |r| try out.print("  memory: {d} MiB RAM", .{r}) else try out.writeAll("  memory: ? RAM");
    if (vramMib(a, io, pid)) |v| try out.print(", {d} MiB VRAM\n", .{v}) else try out.writeAll("\n");
    var live: usize = 0;
    var total: usize = 0;
    if (h.get("sessions")) |s| if (s == .array) for (s.array.items) |x| {
        total += 1;
        if (x == .object and int(x.object, "tokens") > 0) live += 1;
    };
    try out.print("  conversations: {d} held of {d} slots, {d} prefix reuses\n", .{ live, total, int(h, "prefix_reuses") });
    try out.flush();
    return 0;
}

/// The service through systemctl; else SIGTERM to the server (only a `zn serve` process)
/// and wait for it to go.
pub fn stop(io: std.Io, a: std.mem.Allocator, t: running.Target, wait_s: u32, out: *std.Io.Writer) !u8 {
    if (running.serviceActive(io, a, t)) {
        try out.writeAll("zn: stopping the service (systemctl --user stop zn)\n");
        try out.flush();
        const ok = running.systemctl(io, a, &.{ "stop", running.unit_name });
        try out.writeAll(if (ok) "zn: stopped\n" else "zn: systemctl --user stop zn failed\n");
        try out.flush();
        return if (ok) 0 else 1;
    }
    const pid = serverPid(io, a, t, running.probe(a, t.port)) orelse {
        try out.print("zn: no server running (port {d})\n", .{t.port});
        try out.flush();
        return 0;
    };
    if (!running.alive(pid)) {
        try out.print("zn: pid {d} is not a `zn serve` process; not stopping it\n", .{pid});
        try out.flush();
        return 1;
    }
    if (libc.kill(pid, .TERM) != 0) {
        try out.print("zn: cannot signal pid {d}\n", .{pid});
        try out.flush();
        return 1;
    }
    try out.print("zn: stopping the server (pid {d})...", .{pid});
    try out.flush();
    var ms: u32 = 0;
    while (running.alive(pid) and ms < wait_s * 1000) : (ms += 100) try std.Io.sleep(io, .fromMilliseconds(100), .awake);
    if (running.alive(pid)) {
        try out.print(" still running after {d}s (kill -9 {d} to force)\n", .{ wait_s, pid });
        try out.flush();
        return 1;
    }
    _ = running.pidState(io, a, t); // the file is stale now: remove it
    if (@import("builtin").os.tag == .windows)
        try out.print(" stopped in {d:.1}s (Windows: ended without the graceful save; unsaved conversations are lost)\n", .{@as(f64, @floatFromInt(ms)) / 1000})
    else
        try out.print(" stopped in {d:.1}s\n", .{@as(f64, @floatFromInt(ms)) / 1000});
    try out.flush();
    return 0;
}

test "ctl: powerError says 'no server' only for a refused connection" {
    const testing = std.testing;
    try testing.expectEqualStrings("zn: no server on port 9999", blk: {
        var b: [64]u8 = undefined;
        break :blk try std.fmt.bufPrint(&b, powerError(error.ConnectionRefused), .{9999});
    });
    for ([_]anyerror{ error.BadReply, error.ConnectionResetByPeer, error.WriteFailed }) |e| {
        try testing.expectEqualStrings("zn: the server did not answer in 120 s", powerError(e));
    }
}

test "ctl: an unknown flag names the flag, shows usage, exits nonzero" {
    const testing = std.testing;
    for ([_][]const u8{ "status", "stop", "pause", "resume" }) |cmd| {
        var out: std.Io.Writer.Allocating = .init(testing.allocator);
        defer out.deinit();
        const code = if (std.mem.eql(u8, cmd, "status"))
            try runStatus(testing.io, testing.allocator, .{ .data = "", .unit = "" }, &.{"--bogus"}, &out.writer)
        else if (std.mem.eql(u8, cmd, "stop"))
            try runStop(testing.io, testing.allocator, .{ .data = "", .unit = "" }, &.{"--bogus"}, &out.writer)
        else if (std.mem.eql(u8, cmd, "pause"))
            try runPower(testing.allocator, .{ .data = "", .unit = "" }, true, &.{"--bogus"}, &out.writer)
        else
            try runPower(testing.allocator, .{ .data = "", .unit = "" }, false, &.{"--bogus"}, &out.writer);
        try testing.expectEqual(@as(u8, @backingInt(@import("../config.zig").ExitCode.usage)), code);
        var mb: [64]u8 = undefined;
        const want = try std.fmt.bufPrint(&mb, "zn {s}: unknown flag '--bogus'\n", .{cmd});
        try testing.expect(std.mem.indexOf(u8, out.written(), want) != null);
        try testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn ") != null);
    }
}
