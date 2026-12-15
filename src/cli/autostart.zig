//! `zn chat` with no server running: start one via launch.ensureServer (main's
//! detached, lock-guarded launcher), keeping chat's progress line and the
//! friendly failure text. launch already prints `zn: starting Zinc … ready
//! in N s` plus the log tail on failure; autostart forwards that to `out`
//! and, on failure, appends startupFailure for the real model dir.
const std = @import("std");
const running = @import("running.zig");
const launch = @import("launch.zig");
const friendly = @import("friendly.zig");
const serve_stop_test = @import("serve_stop_test.zig");

pub const Opts = struct {
    /// Test seam passed through to launch.ensureServer (fake binary/port).
    exe_override: ?[]const u8 = null,
    timeout_s: u64 = launch.start_timeout_s,
    poll_ms: u64 = 250,
};

pub fn progressLine(out: *std.Io.Writer, ready_s: f64) !void {
    try out.print("zn chat: server ready in {d:.1} s\n", .{ready_s});
}

fn tailLine(log: []const u8) []const u8 {
    const t = std.mem.trimEnd(u8, log, " \t\r\n");
    const at = std.mem.lastIndexOfScalar(u8, t, '\n') orelse return t;
    const line = t[at + 1 ..];
    return if (line.len > 200) line[line.len - 200 ..] else line;
}

/// One `zn chat` progress line while the server loads (percent when the log
/// knows it); forwards nothing else — launch.ensureServer owns the lines.
pub fn logProgress(out: *std.Io.Writer, pct: ?u32) !void {
    if (pct) |p| {
        try out.print("zn chat: starting the server (loading model {d}%)...\n", .{p});
    } else {
        try out.writeAll("zn chat: starting the server (loading the model)...\n");
    }
}

/// Ensure a server answers on t.port. Returns true when one is up (already
/// was, or launch started it). On failure `err_out` gets startupFailure for
/// the real model `dir` (item 2) after launch's log tail.
pub fn ensureServer(io: std.Io, a: std.mem.Allocator, home: []const u8, t: running.Target, dir: []const u8, out: *std.Io.Writer, err_out: *std.Io.Writer, o: Opts) !bool {
    if (running.probe(a, t.port) != null) return true;
    const serve_args = try a.alloc([]const u8, 2);
    serve_args[0] = "--model";
    serve_args[1] = dir;
    // Straight to `out`: live progress, and no fixed buffer to overflow
    // (a WriteFailed mid-launch would skip killing a timed-out server).
    const ok = try launch.ensureServerOpts(io, a, home, t.port, serve_args, out, .{
        .exe_override = o.exe_override,
        .timeout_s = o.timeout_s,
        .poll_ms = o.poll_ms,
    });
    try out.flush();
    if (ok) return true;
    const logp = try std.fmt.allocPrint(a, "{s}/.zinc/serve.log", .{home});
    const tail = tailLine(std.Io.Dir.cwd().readFileAlloc(io, logp, a, .limited(64 << 10)) catch "");
    try friendly.startupFailure(err_out, io, a, dir, t.port, error.ServerDidNotStart, tail);
    try err_out.flush();
    return false;
}

test "progress line names the ready seconds" {
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try progressLine(&aw.writer, 3.0);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "ready in 3.0") != null);
    aw.clearRetainingCapacity();
    try logProgress(&aw.writer, 42);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "42%") != null);
}

// Item 7: ephemeral port, kill only our own child by its PID (recorded by the
// fake server in the log dir), reap it, skip when python3 is missing.
const fake_serve_py =
    "import sys,time,json,os\n" ++
    "from http.server import BaseHTTPRequestHandler,HTTPServer\n" ++
    "port=int(sys.argv[sys.argv.index('--port')+1]) if '--port' in sys.argv else 0\n" ++
    "pidfile=[a for a in sys.argv if a.endswith('/fake.pid')]\n" ++
    "open(pidfile[0],'w').write(str(os.getpid())) if pidfile else None\n" ++
    "print('zn: loading model 50%',flush=True)\n" ++
    "class H(BaseHTTPRequestHandler):\n" ++
    " def do_GET(self):\n" ++
    "  b=json.dumps({'status':'ok','engine':'zinc','model':'fake','model_loaded':True,'tensors':0,'pid':0,'uptime_s':0}).encode()\n" ++
    "  self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)\n" ++
    " def log_message(self,*a): pass\n" ++
    "HTTPServer(('127.0.0.1',port),H).serve_forever()\n";

test "auto-start with a fake server: ephemeral port, own PID reaped, skip without python3" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no fork/kill
    const io = std.testing.io;
    std.Io.Dir.cwd().access(io, "/usr/bin/python3", .{}) catch return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try tmp.dir.createDirPath(io, "models");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "fake_serve.py", .data = fake_serve_py });
    const data = try std.fmt.allocPrint(a, "{s}/.zinc", .{root});
    const home = root;
    const port = try serve_stop_test.freePort();
    const pid_path = try std.fmt.allocPrint(a, "{s}/fake.pid", .{root});
    const wrapper = try std.fmt.allocPrint(a, "#!/bin/sh\nexec python3 \"{s}/fake_serve.py\" \"$@\" \"{s}\"\n", .{ root, pid_path });
    try tmp.dir.writeFile(io, .{ .sub_path = "fake_zn", .data = wrapper });
    {
        const f = try std.fmt.allocPrint(a, "{s}/fake_zn", .{root});
        const zf = try a.allocSentinel(u8, f.len, 0);
        @memcpy(zf, f);
        _ = std.c.chmod(zf.ptr, 0o755);
    }
    const bin = try std.fmt.allocPrint(a, "{s}/fake_zn", .{root});
    const t: running.Target = .{ .data = data, .unit = "/nonexistent", .port = port };
    var child_pid: std.c.pid_t = 0;
    defer if (child_pid > 0) {
        _ = std.c.kill(child_pid, std.c.SIG.TERM);
        // launch's ensureServer reaped its immediate child (the wrapper's
        // exec'd python is that child); reap here if it is still ours.
        var status: c_int = 0;
        _ = std.c.waitpid(child_pid, &status, 0);
    };
    var outw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer outw.deinit();
    var errw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer errw.deinit();
    const ok = try ensureServer(io, a, home, t, try std.fmt.allocPrint(a, "{s}/models", .{root}), &outw.writer, &errw.writer, .{ .exe_override = bin, .timeout_s = 20, .poll_ms = 100 });
    try std.testing.expect(ok);
    try std.testing.expect(std.mem.indexOf(u8, outw.written(), "ready in") != null);
    // the fake recorded its own pid; that is the only pid we may signal
    const pid_text = tmp.dir.readFileAlloc(io, "fake.pid", a, .limited(64)) catch "";
    child_pid = std.fmt.parseInt(std.c.pid_t, std.mem.trim(u8, pid_text, " \t\r\n"), 10) catch 0;
    try std.testing.expect(child_pid > 0);
    _ = std.c.kill(child_pid, std.c.SIG.TERM);
    var status: c_int = 0;
    _ = std.c.waitpid(child_pid, &status, 0);
    child_pid = 0;
    // a second call finds it already running would need the server alive;
    // instead: after reap, probe is null
    try std.testing.expect(running.probe(a, port) == null);
}

test "auto-start failure names the missing model dir, not the data dir" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const home = root;
    try tmp.dir.createDirPath(io, ".zinc");
    const model_dir = try std.fmt.allocPrint(a, "{s}/no-model-here", .{root});
    const port = try serve_stop_test.freePort();
    const t: running.Target = .{ .data = try std.fmt.allocPrint(a, "{s}/.zinc", .{root}), .unit = "/nonexistent", .port = port };
    var outw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer outw.deinit();
    var errw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer errw.deinit();
    const ok = try ensureServer(io, a, home, t, model_dir, &outw.writer, &errw.writer, .{ .exe_override = "/bin/false", .timeout_s = 10, .poll_ms = 100 });
    try std.testing.expect(!ok);
    const said = try std.mem.concat(a, u8, &.{ outw.written(), errw.written() });
    try std.testing.expect(std.mem.indexOf(u8, said, "no-model-here") != null);
    try std.testing.expect(std.mem.indexOf(u8, said, "zn setup") != null);
}
