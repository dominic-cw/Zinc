//! The CLI against a real `zn serve` of the tiny model on a free port (HOME in a temp dir):
//! detection, `zn chat` as a client (two turns, the second reusing the first's tokens),
//! `zn status` and `zn stop`.
const std = @import("std");
const libc = @import("zinc").libc;
const zinc = @import("zinc");
const zn_exe = @import("zn_exe").zn_exe;
const t = std.testing;

comptime {
    _ = zinc.testkit; // the runner's weak zinc_test_global must link here too
}

test {
    _ = @import("e2e_gpu_test.zig"); // a stuck GPU driver, faked
}

/// One token per printable ASCII byte, plus the chat template's control tokens.
fn tokenizerJson(w: *std.Io.Writer) !void {
    try w.writeAll("{\"model\":{\"vocab\":{\"\\n\":10");
    for (0x20..0x7f) |b| {
        try w.writeAll(",\"");
        if (b == '"' or b == '\\') try w.writeByte('\\');
        try w.print("{c}\":{d}", .{ @as(u8, @intCast(b)), b });
    }
    try w.writeAll("},\"merges\":[]},\"added_tokens\":[");
    const specials = [_][]const u8{ "<|im_start|>", "<|im_end|>", "<think>", "</think>" };
    for (specials, 0..) |s, i| try w.print("{s}{{\"id\":{d},\"content\":\"{s}\"}}", .{ if (i > 0) "," else "", 200 + i, s });
    try w.writeAll("]}");
}

fn freePort() !u16 {
    const fd = libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
    defer _ = libc.close(fd);
    var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    if (libc.bind(fd, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) != 0) return error.BindFailed;
    var len: libc.socklen_t = @sizeOf(libc.sockaddr.in);
    _ = libc.getsockname(fd, @ptrCast(&addr), &len);
    return std.mem.bigToNative(u16, addr.port);
}

/// The rest of a bare environment: PATH, and on Windows SystemRoot, without which Winsock
/// finds no provider and zn serve cannot start.
fn putPath(m: *std.process.Environ.Map) !void {
    try m.put("PATH", "/usr/bin:/bin");
    if (@import("builtin").os.tag == .windows) try m.put("SystemRoot", std.mem.span(std.c.getenv("SystemRoot") orelse "C:\\Windows"));
}

const Server = struct {
    child: std.process.Child,
    port: u16,
    home: []const u8,
    target: zinc.running.Target,
};

/// The tiny model with the byte tokenizer in ROOT/model.
fn modelDir(io: std.Io, a: std.mem.Allocator, root: []const u8) ![]const u8 {
    const dir = try std.fmt.allocPrint(a, "{s}/model", .{root});
    try std.Io.Dir.cwd().createDirPath(io, dir);
    const files = .{ .{ "config.json", zinc.engine.testdata.config }, .{ "model.safetensors", zinc.engine.testdata.model } };
    inline for (files) |f| try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, f[0] }), .data = f[1] });
    var tj: std.Io.Writer.Allocating = .init(a);
    try tokenizerJson(&tj.writer);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{dir}), .data = tj.written() });
    return dir;
}

/// `zn serve` on the tiny model, up and answering /health.
fn start(io: std.Io, a: std.mem.Allocator, root: []const u8) !Server {
    return startCtx(io, a, root, "16384");
}

/// `zn serve --ram <ram_gb>` on the tiny model (the RSS-vs-plan test's server).
fn startRam(io: std.Io, a: std.mem.Allocator, root: []const u8, ram_gb: []const u8) !Server {
    const dir = try modelDir(io, a, root);
    const home = try std.fmt.allocPrint(a, "{s}/home", .{root});
    try std.Io.Dir.cwd().createDirPath(io, try std.fmt.allocPrint(a, "{s}/.zinc", .{home}));
    const port = try freePort();
    var env = std.process.Environ.Map.init(a);
    try env.put("HOME", home);
    try putPath(&env);
    try zinc.child.mark(&env);
    const ps = try std.fmt.allocPrint(a, "{d}", .{port});
    const log = try std.Io.Dir.cwd().createFile(io, try std.fmt.allocPrint(a, "{s}/serve.log", .{root}), .{});
    defer log.close(io);
    const child = try std.process.spawn(io, .{
        .argv = &.{ zn_exe, "serve", "--model", dir, "--port", ps, "--gpu", "off", "--threads", "1", "--sessions", "2", "--ctx", "16384", "--ram", ram_gb },
        .environ_map = &env,
        .stdin = .ignore,
        .stdout = .{ .file = log },
        .stderr = .{ .file = log },
    });
    var s: Server = .{ .child = child, .port = port, .home = home, .target = .{ .port = port, .data = try std.fmt.allocPrint(a, "{s}/.zinc", .{home}), .unit = "/nonexistent/zn.service" } };
    var i: usize = 0;
    while (zinc.running.probe(a, port) == null) : (i += 1) {
        if (i > 600) {
            s.child.kill(io);
            return error.ServerDidNotStart;
        }
        try std.Io.sleep(io, .fromMilliseconds(100), .awake);
    }
    return s;
}

fn startCtx(io: std.Io, a: std.mem.Allocator, root: []const u8, ctx: ?[]const u8) !Server {
    const dir = try modelDir(io, a, root);
    const home = try std.fmt.allocPrint(a, "{s}/home", .{root});
    try std.Io.Dir.cwd().createDirPath(io, try std.fmt.allocPrint(a, "{s}/.zinc", .{home}));
    const port = try freePort();
    var env = std.process.Environ.Map.init(a);
    try env.put("HOME", home);
    try putPath(&env);
    try zinc.child.mark(&env); // it dies with the test runner
    const ps = try std.fmt.allocPrint(a, "{d}", .{port});
    const log = try std.Io.Dir.cwd().createFile(io, try std.fmt.allocPrint(a, "{s}/serve.log", .{root}), .{});
    defer log.close(io);
    const args: []const []const u8 = if (ctx) |c| &.{ zn_exe, "serve", "--model", dir, "--port", ps, "--gpu", "off", "--threads", "1", "--sessions", "2", "--ctx", c } else &.{ zn_exe, "serve", "--model", dir, "--port", ps, "--gpu", "off", "--threads", "1", "--sessions", "2" };
    const child = try std.process.spawn(io, .{
        .argv = args,
        .environ_map = &env,
        .stdin = .ignore,
        .stdout = .{ .file = log },
        .stderr = .{ .file = log },
    });
    var s: Server = .{ .child = child, .port = port, .home = home, .target = .{ .port = port, .data = try std.fmt.allocPrint(a, "{s}/.zinc", .{home}), .unit = "/nonexistent/zn.service" } };
    var i: usize = 0;
    while (zinc.running.probe(a, port) == null) : (i += 1) {
        if (i > 600) {
            s.child.kill(io);
            return error.ServerDidNotStart;
        }
        try std.Io.sleep(io, .fromMilliseconds(100), .awake);
    }
    return s;
}

test "zn chat uses a running server; zn status and zn stop" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no pid_t (handle server)
    const io = t.io;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var s = try start(io, a, root);
    var stopped = false;
    defer if (!stopped) s.child.kill(io);

    // detection: ZInC answers /health; a closed port is nothing
    const h = zinc.running.probe(a, s.port).?;
    try t.expectEqual(s.child.id.?, @as(libc.pid_t, @intCast(h.get("pid").?.integer)));
    try t.expect(zinc.running.probe(a, try freePort()) == null);

    // the chat as a client: two turns, the second reuses the first's prompt and reply
    var r = try zinc.chat_remote.Remote.init(t.allocator, a, s.port, null);
    try t.expectEqual(@as(usize, 16384), r.n_ctx);
    r.max_tokens = 6;
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var c = zinc.chat_repl.Chat.init(t.allocator, io, .{ .remote = &r }, &out.writer, false);
    defer c.deinit();
    try t.expect(try c.line("/think off"));
    try t.expect(try c.line("/temp 0"));
    try t.expect(try c.line("hello there"));
    const first = r.last;
    try t.expect(first.tokens > 0 and first.prompt > 0);
    try t.expectEqual(@as(usize, 2), c.convo.msgs.items.len);
    try t.expect(try c.line("and again"));
    try t.expect(r.last.reused >= first.prompt);
    try t.expectEqual(@as(usize, 4), c.convo.msgs.items.len);
    try t.expect(try c.line("/retry"));
    try t.expectEqual(@as(usize, 4), c.convo.msgs.items.len);
    try t.expect(try c.line("/undo"));
    try t.expectEqual(@as(usize, 2), c.convo.msgs.items.len);
    try t.expect(try c.line("/stats"));
    try t.expect(std.mem.indexOf(u8, out.written(), "prefix reuses") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "error") == null);

    // zn status, then zn stop: SIGTERM to the server the pid file and /health name
    var so: std.Io.Writer.Allocating = .init(a);
    try t.expectEqual(@as(u8, 0), try zinc.ctl.status(io, a, s.target, &so.writer));
    try t.expect(std.mem.indexOf(u8, so.written(), "running on http://127.0.0.1:") != null);
    try t.expect(std.mem.indexOf(u8, so.written(), "conversations: ") != null);
    try t.expect(zinc.running.pidState(io, a, s.target) == .live);
    so.clearRetainingCapacity();
    try t.expectEqual(@as(u8, 0), try zinc.ctl.stop(io, a, s.target, 30, &so.writer));
    try t.expect(std.mem.indexOf(u8, so.written(), "stopped") != null);
    _ = try s.child.wait(io);
    stopped = true;
    try t.expect(zinc.running.probe(a, s.port) == null);
    // the pid file is gone (stale ones are removed); status says not running
    try t.expect(zinc.running.pidState(io, a, s.target) == .none);
    so.clearRetainingCapacity();
    try t.expectEqual(@as(u8, 1), try zinc.ctl.status(io, a, s.target, &so.writer));
    try t.expect(std.mem.indexOf(u8, so.written(), "not running") != null);
}

// `zn eval --dry --local` twice: it starts and stops its own server, runs every category
// (coding through the sandbox), saves a JSON line each time, and the second compares.
test "zn eval against the tiny model, end to end" {
    const io = t.io;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    if (!zinc.eval_sandbox.available(io, a)) return error.SkipZigTest; // no bwrap: coding cannot run
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const dir = try modelDir(io, a, root);
    const home = try std.fmt.allocPrint(a, "{s}/home", .{root});
    try std.Io.Dir.cwd().createDirPath(io, home);
    var env = std.process.Environ.Map.init(a);
    try env.put("HOME", home);
    try putPath(&env);
    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const data = try std.fmt.allocPrint(a, "{s}/evals", .{cwd_buf[0..try std.Io.Dir.cwd().realPath(io, &cwd_buf)]});
    const argv = [_][]const u8{ zn_exe, "eval", "--dry", "--local", dir, "--serve", "--gpu off --threads 1 --ctx 16384 --sessions 1", "--data", data, "--compare" };
    var outs: [2][]const u8 = undefined;
    for (&outs) |*o| {
        const r = try std.process.run(a, io, .{ .argv = &argv, .environ_map = &env, .timeout = .{ .duration = .{ .raw = .fromSeconds(300), .clock = .awake } } });
        o.* = r.stdout;
        if (r.term != .exited or r.term.exited != 0) std.debug.print("zn eval:\n{s}{s}\n", .{ r.stdout, r.stderr });
        try t.expect(r.term == .exited and r.term.exited == 0);
        for ([_][]const u8{ "coding", "tasks", "tools", "recall_1k", "math", "saved to" }) |w| try t.expect(std.mem.indexOf(u8, r.stdout, w) != null);
        try t.expect(std.mem.indexOf(u8, r.stdout, "ERROR") == null);
    }
    try t.expect(std.mem.indexOf(u8, outs[0], "no earlier valid run") != null);
    // greedy on the same server build: nothing flips
    try t.expect(std.mem.indexOf(u8, outs[1], "lost 0, gained 0") != null);
    try t.expect(std.mem.indexOf(u8, outs[1], "REGRESSION") == null);
    const body = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/.zinc/evals/dry.jsonl", .{home}), a, .limited(1 << 20));
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, body, "\n"));
    const rec = try std.json.parseFromSliceLeaky(zinc.eval_record.Record, a, body[0..std.mem.indexOfScalar(u8, body, '\n').?], .{ .ignore_unknown_fields = true });
    try t.expect(rec.valid);
    try t.expectEqual(@as(usize, 5), rec.cats.len);
    try t.expectEqual(@as(usize, 3), rec.cats[0].n); // coding: 3 items scored in the sandbox
    try t.expectEqualStrings("tasks", rec.cats[1].name);
    try t.expectEqual(@as(usize, 3), rec.cats[1].n); // tasks: 3 dry items (whole set picked evenly)
    try t.expect(rec.commit.len > 0);
    // every scored item has its reply in the trace
    const trace = try std.Io.Dir.cwd().readFileAlloc(io, rec.trace, a, .limited(1 << 20));
    var n: usize = 0;
    for (rec.cats) |c| n += c.n;
    try t.expectEqual(n, std.mem.count(u8, trace, "\n"));
    try t.expect(std.mem.indexOf(u8, trace, "\"id\":\"gsm/0\"") != null);
}

// The serve that `zn eval --local` starts dies with it, even when eval is SIGKILLed
// (sys/child.zig): no 13 GB orphan after a killed eval.
test "zn eval --local: a killed eval takes its server with it" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: poll on a pipe, no pid tree
    const io = t.io;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const dir = try modelDir(io, a, root);
    const home = try std.fmt.allocPrint(a, "{s}/home", .{root});
    try std.Io.Dir.cwd().createDirPath(io, home);
    var env = std.process.Environ.Map.init(a);
    try env.put("HOME", home);
    try putPath(&env);
    var eval = try std.process.spawn(io, .{
        .argv = &.{ zn_exe, "eval", "--dry", "--local", dir, "--serve", "--gpu off --threads 1 --ctx 4096 --sessions 1" },
        .environ_map = &env,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .ignore,
    });
    var killed = false;
    defer if (!killed) eval.kill(io);
    // its "starting zn serve on port N", then that server's pid from /health
    var out: std.ArrayList(u8) = .empty;
    const port = while (true) {
        var pf = [_]std.c.pollfd{.{ .fd = eval.stdout.?.handle, .events = std.c.POLL.IN, .revents = 0 }};
        if (std.c.poll(&pf, 1, 60_000) != 1) return error.NoServeLine;
        var b: [512]u8 = undefined;
        const n = std.c.read(pf[0].fd, &b, b.len);
        if (n <= 0) return error.EvalExited;
        try out.appendSlice(a, b[0..@intCast(n)]);
        const k = "starting zn serve on port ";
        const i = std.mem.indexOf(u8, out.items, k) orelse continue;
        const rest = out.items[i + k.len ..];
        const end = std.mem.indexOfScalar(u8, rest, ' ') orelse continue;
        break try std.fmt.parseInt(u16, rest[0..end], 10);
    };
    var pid: std.c.pid_t = 0;
    for (0..600) |_| {
        if (zinc.running.probe(a, port)) |h| {
            pid = @intCast(h.get("pid").?.integer);
            break;
        }
        try std.Io.sleep(io, .fromMilliseconds(100), .awake);
    }
    try t.expect(pid > 0);
    _ = std.c.kill(eval.id.?, .KILL);
    _ = eval.wait(io) catch {};
    killed = true;
    for (0..300) |_| {
        if (!zinc.running.alive(pid)) break;
        try std.Io.sleep(io, .fromMilliseconds(100), .awake);
    } else {
        _ = std.c.kill(pid, .KILL);
        return error.ServeOrphaned;
    }
}

/// One raw request; the reply's status line.
fn request(port: u16, req: []const u8, buf: []u8) ![]const u8 {
    const fd = libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
    defer _ = libc.close(fd);
    var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = std.mem.nativeToBig(u16, port), .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    if (libc.connect(fd, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) != 0) return error.ConnectFailed;
    _ = libc.write(fd, req.ptr, req.len);
    const n = libc.read(fd, buf.ptr, buf.len);
    if (n <= 0) return error.NoReply;
    const r = buf[0..@intCast(n)];
    return r[0 .. std.mem.indexOf(u8, r, "\r\n") orelse r.len];
}

test "POST /zinc/admin/restart stops gracefully and comes back in the same process" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no pid_t (handle server)
    const io = t.io;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    // the key from serve.env (zn setup's), read by a serve started by hand
    try tmp.dir.createDirPath(io, "home/.zinc");
    try tmp.dir.writeFile(io, .{ .sub_path = "home/.zinc/serve.env", .data = "ZINC_API_KEY=k1\n" });
    var s = try start(io, a, root);
    defer s.child.kill(io);
    var rb: [512]u8 = undefined;
    const rst = "POST /zinc/admin/restart HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n";
    try t.expectEqualStrings("HTTP/1.1 401 Unauthorized", try request(s.port, rst ++ "\r\n", &rb)); // loopback too
    try t.expectEqualStrings("HTTP/1.1 202 Accepted", try request(s.port, rst ++ "x-api-key: k1\r\n\r\n", &rb));
    // the stop path, then exec: the same pid answers again
    const log_path = try std.fmt.allocPrint(a, "{s}/serve.log", .{root});
    var i: usize = 0;
    while (true) : (i += 1) {
        const log = std.Io.Dir.cwd().readFileAlloc(io, log_path, a, .limited(1 << 20)) catch "";
        // the new process (it may write over the old one's lines): --ctx 16384 is dropped
        // on the way (the admin page owns it), so config.json's default applies
        if (std.mem.indexOf(u8, log, "restarting") != null and std.mem.indexOf(u8, log, "context 1M") != null and std.mem.indexOf(u8, log, " ready ") != null) break;
        if (i > 600) {
            std.debug.print("serve.log:\n{s}\n", .{log});
            return error.NoRestart;
        }
        try std.Io.sleep(io, .fromMilliseconds(100), .awake);
    }
    i = 0;
    while (zinc.running.probe(a, s.port) == null) : (i += 1) {
        if (i > 600) return error.NoRestart;
        try std.Io.sleep(io, .fromMilliseconds(100), .awake);
    }
    const h = zinc.running.probe(a, s.port).?;
    try t.expectEqual(s.child.id.?, @as(libc.pid_t, @intCast(h.get("pid").?.integer)));
}

test "zn chat on a small-context server: the tool prompt does not fit, it chats without tools and says so" {
    const io = t.io;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var s = try startCtx(io, a, root, "2048"); // Zinc's prompt and tools are far over 2048 byte tokens
    defer s.child.kill(io);
    var r = try zinc.chat_remote.Remote.init(t.allocator, a, s.port, null);
    try t.expectEqual(@as(usize, 2048), r.n_ctx);
    r.max_tokens = 6;
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var c = zinc.chat_repl.Chat.init(t.allocator, io, .{ .remote = &r }, &out.writer, false);
    defer c.deinit();
    try t.expect(try c.line("/think off"));
    try t.expect(try c.line("/temp 0"));
    try t.expect(try c.line("hello there"));
    try t.expect(!r.tools); // fell back
    try t.expect(r.last.tokens > 0 and r.last.prompt > 0);
    try t.expect(std.mem.indexOf(u8, out.written(), "error") == null);
}

test "a context of 2^62 in config.json starts at the model's 1M, not an overflow" {
    const io = t.io;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    try tmp.dir.createDirPath(io, "home/.zinc");
    try tmp.dir.writeFile(io, .{ .sub_path = "home/.zinc/config.json", .data = "{\"version\":2,\"ctx\":4611686018427387904}" });
    var s = startCtx(io, a, root, null) catch |e| {
        std.debug.print("serve.log:\n{s}\n", .{std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/serve.log", .{root}), a, .limited(1 << 20)) catch ""});
        return e;
    };
    defer s.child.kill(io);
    const r = try zinc.hclient.fetch(a, "GET", s.port, "/v1/models", null, "", 10);
    try t.expect(std.mem.indexOf(u8, r.body, "\"context_length\":1048576") != null);
}

test "a bad experts file stops serve with a printed reason, not a silent exit 4" {
    const io = t.io;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const dir = try modelDir(io, a, root);
    try tmp.dir.createDirPath(io, "home/.zinc");
    try tmp.dir.writeFile(io, .{ .sub_path = "garbage.q4x", .data = "garbage-not-an-experts-file" });
    const bad = try std.fmt.allocPrint(a, "{s}/garbage.q4x", .{root});
    var env = std.process.Environ.Map.init(a);
    try env.put("HOME", try std.fmt.allocPrint(a, "{s}/home", .{root}));
    try putPath(&env);
    const ps = try std.fmt.allocPrint(a, "{d}", .{try freePort()});
    const r = try std.process.run(a, io, .{ .argv = &.{ zn_exe, "serve", "--model", dir, "--port", ps, "--gpu", "off", "--threads", "1", "--ctx", "4096", "--experts", bad }, .environ_map = &env, .timeout = .{ .duration = .{ .raw = .fromSeconds(120), .clock = .awake } } });
    const said = try std.mem.concat(a, u8, &.{ r.stdout, r.stderr });
    t.expect(r.term == .exited and r.term.exited == 4 and std.mem.indexOf(u8, said, "garbage.q4x") != null) catch |e| {
        std.debug.print("zn serve: {any}\n{s}\n", .{ r.term, said });
        return e;
    };
}

// Real memory against the plan (audit wf-1211, measurement gap): serve the tiny model
// under --ram, read the server's RssAnon/VmRSS from /proc/<pid>/status after load and
// after a short greedy generation, and check them against the printed split.
// Linux only (/proc): skipped elsewhere.
test "RSS vs plan: RssAnon and VmRSS stay within the --ram budget and the planned accounts" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const io = t.io;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var s = try startRam(io, a, root, "12");
    defer s.child.kill(io);
    const pid: libc.pid_t = @intCast(s.child.id.?);
    const plan: u64 = 12 << 30; // --ram 12: the budget's total is the ceiling
    const after_load = zinc.rss_check.measured(pid);
    const a_load = after_load.rss_anon orelse return error.NoRssAnon;
    try t.expect(after_load.vm_rss.? >= a_load); // VmRSS ticks RssAnon up
    // the serve startup line (rss_check.serveLine) printed the same comparison
    const log = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/serve.log", .{root}), a, .limited(1 << 20));
    try t.expect(std.mem.indexOf(u8, log, "RSS vs plan (after load)") != null);
    try t.expect(std.mem.indexOf(u8, log, "within plan") != null);
    // accounts held vs planned, from /zinc/stats: held must not pass planned by more
    // than the stated tolerance (the plan is a ceiling; a cold run is far under it)
    const st = try zinc.hclient.fetch(a, "GET", s.port, "/zinc/stats", null, "", 10);
    try t.expectEqual(@as(u16, 200), st.status);
    var doc = try std.json.parseFromSliceLeaky(std.json.Value, a, st.body, .{});
    _ = &doc;
    const accts = doc.object.get("memory").?.object.get("ledger").?.object.get("accounts").?.array.items;
    var held_sum: u64 = 0;
    for (accts) |row| {
        if (!std.mem.eql(u8, row.object.get("pool").?.string, "ram")) continue;
        const name = row.object.get("account").?.string;
        if (std.mem.eql(u8, name, "runtime")) continue; // RssAnon less the accounts, no plan row
        const held: u64 = @intCast(row.object.get("held").?.integer);
        held_sum += held;
        if (row.object.get("plan")) |pr| {
            const planned: u64 = @intCast(pr.integer);
            const tol = zinc.rss_check.tol_floor + planned * zinc.rss_check.tol_pct / 100;
            if (held > planned + tol) std.debug.print("RSS vs plan: account {s} held {d} B, planned {d} B\n", .{ name, held, planned });
            try t.expect(held <= planned + tol);
        }
    }
    try t.expect(held_sum > 0); // the ledger's accounts actually hold the tiny model
    try t.expect(zinc.rss_check.withinPlan(plan, after_load));
    // a short greedy generation: same tokens, RSS still within plan, accounts still capped
    var r = try zinc.chat_remote.Remote.init(t.allocator, a, s.port, null);
    r.max_tokens = 6;
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var c = zinc.chat_repl.Chat.init(t.allocator, io, .{ .remote = &r }, &out.writer, false);
    defer c.deinit();
    try t.expect(try c.line("/think off"));
    try t.expect(try c.line("/temp 0"));
    try t.expect(try c.line("hello there"));
    try t.expect(r.last.tokens > 0);
    try t.expect(std.mem.indexOf(u8, out.written(), "error") == null);
    const after_gen = zinc.rss_check.measured(pid);
    try t.expect(zinc.rss_check.withinPlan(plan, after_gen));
    std.debug.print("RSS vs plan: after load RssAnon {d} B VmRSS {d} B; after generation RssAnon {d} B VmRSS {d} B; plan {d} B, tolerance {d}\n", .{ a_load, after_load.vm_rss.?, after_gen.rss_anon.?, after_gen.vm_rss.?, plan, zinc.rss_check.tol_floor });
}

fn countDirEntries(io: std.Io, path: []const u8) usize {
    var d = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch return 0;
    defer d.close(io);
    var n: usize = 0;
    var it = d.iterate();
    while (it.next(io) catch null) |_| n += 1;
    return n;
}

fn countProc(p: []const u8) usize {
    var d = std.Io.Dir.openDirAbsolute(std.testing.io, p, .{ .iterate = true }) catch return 0;
    defer d.close(std.testing.io);
    var n: usize = 0;
    var it = d.iterate();
    while (it.next(std.testing.io) catch null) |_| n += 1;
    return n;
}

fn procFdsThreads(pid: i32) struct { fds: usize, threads: usize } {
    const a = std.testing.allocator;
    const fdp = std.fmt.allocPrint(a, "/proc/{d}/fd", .{pid}) catch return .{ .fds = 0, .threads = 0 };
    defer a.free(fdp);
    const tp = std.fmt.allocPrint(a, "/proc/{d}/task", .{pid}) catch return .{ .fds = 0, .threads = 0 };
    defer a.free(tp);
    return .{ .fds = countProc(fdp), .threads = countProc(tp) };
}

test "serve soak (short): 100 turns over two growing histories leak no fds, threads or unbounded cache files" {
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);
    var s = try startCtx(io, a, root, "4096");
    defer s.child.kill(io);
    const pid: i32 = if (@import("builtin").os.tag == .windows) 0 else @intCast(s.child.id.?); // (Windows: a handle, and no /proc to read)
    const conv_dir = try std.fmt.allocPrint(a, "{s}/.zinc/cache/conv", .{s.home});
    defer a.free(conv_dir);
    // Two histories, each a JSON messages array body, growing by a tool-result
    // bulk every 7th turn; compacted (middle dropped) every 25th; a subagent
    // session every 20th turn, alternating the two extra APIs.
    var msgs: [2]std.ArrayList(u8) = .{ .empty, .empty };
    defer msgs[0].deinit(a);
    defer msgs[1].deinit(a);
    for (&msgs) |*m| try m.appendSlice(a, "[{\"role\":\"system\",\"content\":\"You are a coding agent. Be brief.\"}");
    const at_start = procFdsThreads(pid);
    var files_start: usize = countDirEntries(io, conv_dir);
    for (0..2) |si| {
        for (0..50) |k| {
            if (k > 0 and k % 25 == 0) { // compaction-style rewrite of early history
                msys_compact(a, &msgs[si]);
            }
            try msgs[si].appendSlice(a, ",");
            var chunk: std.Io.Writer.Allocating = .init(a);
            defer chunk.deinit();
            try chunk.writer.print("{{\"role\":\"user\",\"content\":\"s{d} turn {d} fix src/f{d}.zig ", .{ si, k, k });
            if (k % 7 == 0) for (0..2000) |_| try chunk.writer.writeByte('x');
            try chunk.writer.writeAll("\"}");
            try msgs[si].appendSlice(a, chunk.written());
            var body: std.Io.Writer.Allocating = .init(a);
            defer body.deinit();
            try body.writer.print("{{\"stream\":true,\"temperature\":0,\"max_tokens\":8,\"messages\":{s}]}}", .{msgs[si].items});
            const r = try zinc.hclient.fetch(a, "POST", s.port, "/v1/chat/completions", null, body.written(), 60);
            _ = r.body; // a slice of fetch's buffer: freed with it, not by us
            if (r.status == 400) { // the small ctx refuses: the client compacts and retries once
                msys_compact(a, &msgs[si]);
                body.clearRetainingCapacity();
                try body.writer.print("{{\"stream\":true,\"temperature\":0,\"max_tokens\":8,\"messages\":{s}]}}", .{msgs[si].items});
                const r2 = try zinc.hclient.fetch(a, "POST", s.port, "/v1/chat/completions", null, body.written(), 60);
                _ = r2.body;
            }
            if (k % 20 == 0) { // short-lived subagent beside the main sessions
                const sub = "{\"stream\":true,\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"sub: read src/a.zig\"}]}";
                const rs = try zinc.hclient.fetch(a, "POST", s.port, "/v1/chat/completions", null, sub, 30);
                _ = rs.body;
            }
        }
        _ = &files_start;
    }
    try std.Io.sleep(io, .fromMilliseconds(500), .awake); // let disconnects/saves settle
    const at_end = procFdsThreads(pid);
    const files_end = countDirEntries(io, conv_dir);
    const health = try zinc.hclient.fetch(a, "GET", s.port, "/health", null, "", 10);
    _ = health.body;
    std.debug.print("soak short: fds {d}->{d} threads {d}->{d} conv_files {d}->{d} health_bytes {d}\n", .{ at_start.fds, at_end.fds, at_start.threads, at_end.threads, files_start, files_end, health.body.len });
    try t.expect(at_end.fds <= at_start.fds + 4);
    try t.expect(at_end.threads <= at_start.threads + 4);
    // Bounded growth: checkpoints of distinct histories are kept (byte-budgeted
    // in conv_store), but same-conversation shorter files must not accumulate
    // one per eviction; 100 short turns stay far under that.
    try t.expect(files_end <= 60);
}

fn msys_compact(a: std.mem.Allocator, m: *std.ArrayList(u8)) void {
    const keep_from = std.mem.indexOf(u8, m.items[m.items.len / 2 ..], "{\"role\"") orelse return;
    const tail = m.items[m.items.len / 2 + keep_from ..];
    const head_len = std.mem.indexOfScalar(u8, m.items, '}') orelse return;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    out.appendSlice(a, m.items[0 .. head_len + 1]) catch return;
    out.appendSlice(a, ",{\"role\":\"user\",\"content\":\"[compacted]\"}") catch return;
    out.appendSlice(a, tail) catch return;
    m.clearRetainingCapacity();
    m.appendSlice(a, out.items) catch {};
}
