const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const http = @import("../server/http.zig");
const running = @import("running.zig");
const os_mod = @import("../sys/os.zig");

const setenv = @import("../sys/pc.zig").setenv;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;
extern "c" fn execvp(file: [*:0]const u8, argv: [*:null]const ?[*:0]const u8) c_int;
extern "c" fn setsid() c_int;
extern "c" fn kill(pid: c_int, sig: c_int) c_int;
extern "c" fn strerror(errnum: c_int) [*:0]const u8;
extern "c" fn dprintf(fd: c_int, format: [*:0]const u8, ...) c_int;
extern "c" fn flock(fd: c_int, op: c_int) c_int;

pub const zinc_model = http.model_id;
pub const pi_model = "zinc/" ++ http.model_id;
pub const start_timeout_s: u64 = 600;

pub const Agent = enum { claude, codex, pi, hermes, opencode };

pub const LaunchSpec = struct {
    binary: [:0]const u8,
    env_hint: []const u8,
    default_url: []const u8,
};

/// The exact env vars `zn <agent>` sets, as `KEY=value` (value not NUL-terminated).
pub fn agentEnv(a: std.mem.Allocator, agent: Agent, port: u16) ![]const [2][]const u8 {
    const base = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    const v1 = if (agent != .claude) try std.fmt.allocPrint(a, "{s}/v1", .{base}) else base;
    const arr = try a.alloc([2][]const u8, if (agent == .claude) 9 else 2);
    if (agent == .claude) {
        const rows = [_][2][]const u8{
            .{ "ANTHROPIC_BASE_URL", base },
            .{ "ANTHROPIC_AUTH_TOKEN", "zinc" },
            .{ "ANTHROPIC_MODEL", zinc_model },
            .{ "ANTHROPIC_SMALL_FAST_MODEL", zinc_model },
            .{ "ANTHROPIC_DEFAULT_HAIKU_MODEL", zinc_model },
            .{ "ANTHROPIC_DEFAULT_SONNET_MODEL", zinc_model },
            .{ "ANTHROPIC_DEFAULT_OPUS_MODEL", zinc_model },
            .{ "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1" },
            .{ "ANTHROPIC_CUSTOM_HEADERS", "X-Zinc-Think: auto" },
        };
        @memcpy(arr, &rows);
    } else {
        arr[0] = .{ "OPENAI_BASE_URL", v1 };
        arr[1] = .{ "OPENAI_API_KEY", "zinc" };
    }
    return arr;
}

fn envHint(a: std.mem.Allocator, agent: Agent, port: u16) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (try agentEnv(a, agent, port), 0..) |kv, i| {
        if (i > 0) try out.append(a, ' ');
        try out.print(a, "{s}={s}", .{ kv[0], kv[1] });
    }
    return out.items;
}

/// pi's argv prefix: `--model zinc/<model>` unless the user passed their own
/// `--model` (or `--model=...`).
pub fn piModelArgs(args: []const []const u8) []const []const u8 {
    for (args, 0..) |x, i| {
        if (std.mem.eql(u8, x, "--")) break;
        if (std.mem.eql(u8, x, "--model") and i + 1 < args.len) return &.{};
        if (std.mem.startsWith(u8, x, "--model=")) return &.{};
    }
    return &.{ "--model", pi_model };
}

pub fn hasOwnModel(args: []const []const u8) bool {
    return piModelArgs(args).len == 0;
}

pub const ServeSpawn = struct {
    argv: []const []const u8,
    log_path: []const u8,
    scoped: bool,
};

/// `zn serve --port <port> [serve_args...]`, wrapped when possible:
/// systemd-run --user --scope -p MemoryMax=22G -p MemorySwapMax=0.
/// Linux only when `systemd_run` is on PATH; plain otherwise (macOS included).
pub fn serveSpawnArgv(a: std.mem.Allocator, exe: []const u8, port: u16, serve_args: []const []const u8, use_systemd: bool) ![]const []const u8 {
    var v: std.ArrayList([]const u8) = .empty;
    // --quiet: systemd-run's "Running as unit" line otherwise garbles the
    // serve log (two writers, independent offsets).
    if (use_systemd) try v.appendSlice(a, &.{ "systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=22G", "-p", "MemorySwapMax=0", "--" });
    try v.append(a, exe);
    try v.append(a, "serve");
    try v.append(a, "--port");
    try v.append(a, try std.fmt.allocPrint(a, "{d}", .{port}));
    try v.appendSlice(a, serve_args);
    return v.items;
}

fn onPath(io: std.Io, a: std.mem.Allocator, name: []const u8) bool {
    const path = std.mem.span(libc.getenv("PATH") orelse "/usr/bin:/bin");
    var it = std.mem.tokenizeScalar(u8, path, ':');
    while (it.next()) |d| {
        const p = std.fs.path.join(a, &.{ d, name }) catch return false;
        defer a.free(p);
        std.Io.Dir.cwd().access(io, p, .{ .execute = true }) catch continue;
        return true;
    }
    return false;
}

pub fn systemdWanted(io: std.Io, a: std.mem.Allocator) bool {
    if (@import("builtin").os.tag != .linux) return false;
    if (libc.getenv("ZINC_NO_SCOPE") != null) return false;
    // systemd-run --user needs the user bus; without XDG_RUNTIME_DIR /
    // DBUS_SESSION_BUS_ADDRESS it dies instantly ("Failed to connect to user
    // scope bus ..."). Say so by going plain instead of failing.
    if (libc.getenv("XDG_RUNTIME_DIR") == null and libc.getenv("DBUS_SESSION_BUS_ADDRESS") == null) return false;
    return onPath(io, a, "systemd-run");
}

/// The detached `zn serve` to start (log at ~/.zinc/serve.log).
pub fn serveSpawn(io: std.Io, a: std.mem.Allocator, home: []const u8, port: u16, serve_args: []const []const u8) !ServeSpawn {
    // selfExe points into this stack buffer: dupe it, or the returned argv
    // holds poisoned bytes and execvp fails before the child writes a byte.
    var eb: [std.fs.max_path_bytes]u8 = undefined;
    const exe = dupeExe: {
        const got = os_mod.selfExe(&eb) orelse break :dupeExe try a.dupe(u8, "zn");
        break :dupeExe try a.dupe(u8, got);
    };
    const scoped = systemdWanted(io, a);
    return .{
        .argv = try serveSpawnArgv(a, exe, port, serve_args, scoped),
        .log_path = try std.fmt.allocPrint(a, "{s}/.zinc/serve.log", .{home}),
        .scoped = scoped,
    };
}

pub const ServerDecision = enum { alive, start, start_failed };

/// Whether a dead server must be started. Pure core of start-if-dead (mockable).
pub fn decideStart(alive: bool) ServerDecision {
    return if (alive) .alive else .start;
}

/// /health names our engine, so another process on the port does not fool us.
pub fn serverAlive(a: std.mem.Allocator, port: u16) bool {
    _ = http.isServerAlive(port);
    return running.probe(a, port) != null;
}

fn logTail(io: std.Io, a: std.mem.Allocator, path: []const u8, max: usize) []const u8 {
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 << 20)) catch return "";
    if (raw.len <= max) return raw;
    const from = raw.len - max;
    const nl = std.mem.indexOfScalarPos(u8, raw, from, '\n') orelse from;
    return raw[nl + 1 ..];
}

const win = @import("builtin").os.tag == .windows;
const wp = @import("../sys/win_proc.zig");

fn spawnDetached(io: std.Io, a: std.mem.Allocator, argv: []const []const u8, log_path: []const u8) !Detached {
    if (win) {
        var f = std.Io.Dir.cwd().createFile(io, log_path, .{ .truncate = true }) catch return error.SpawnFailed;
        defer f.close(io);
        _ = wp.writeLogHeader(io, &f, argv);
        const child = try a.create(std.process.Child); // outlives this frame: pollChild and kill use it
        child.* = std.process.spawn(io, .{ .argv = argv, .stdout = .{ .file = f }, .stderr = .{ .file = f } }) catch return error.SpawnFailed;
        return .{ .child = child };
    }
    const forked = std.c.fork();
    if (forked != 0) return if (forked > 0) .{ .pid = forked } else error.SpawnFailed;
    // child: new session, log as stdout+stderr from the first byte, detached
    // from the terminal. No chdir: the owner's cwd may hold relative paths in
    // --serve-args (e.g. --model ./m) and selfExe is absolute anyway.
    _ = setsid();
    // Post-fork in a possibly multithreaded parent (the test runner, or zn
    // after its io pool starts): the caller's allocator may hold a lock taken
    // at fork, so allocate with the lock-free page allocator instead.
    const pa = std.heap.page_allocator;
    const logp = pa.dupeSentinel(u8, log_path, 0) catch std.c._exit(127);
    // mode matters: O_CREAT without one made a 000 file the owner cannot read
    // back, hiding every failure (the original empty-log bug). APPEND: under
    // `systemd-run --scope` the grandchild writes through a fresh file
    // description at offset 0, which would overwrite earlier lines.
    const log = std.c.open(logp.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .APPEND = true }, @as(std.c.mode_t, 0o644));
    if (log < 0) std.c._exit(127);
    _ = std.c.dup2(log, 1);
    _ = std.c.dup2(log, 2);
    const devnull = std.c.open("/dev/null", .{ .ACCMODE = .RDONLY });
    if (devnull >= 0) {
        _ = std.c.dup2(devnull, 0);
        if (devnull > 2) _ = std.c.close(devnull);
    }
    if (log > 2) _ = std.c.close(log);
    _ = unsetenv("ZINC_PARENT_PID");
    const zargs = pa.alloc(?[*:0]u8, argv.len + 1) catch std.c._exit(127);
    for (argv, 0..) |x, i| zargs[i] = (pa.dupeSentinel(u8, x, 0) catch std.c._exit(127)).ptr;
    // must be NULL: pointing at "" adds a phantom empty argument that
    // zn serve rejects as an unknown flag (the second launcher bug)
    zargs[argv.len] = null;
    _ = dprintf(2, "zn-serve: starting %s", zargs[0].?);
    for (zargs[0..argv.len]) |z| _ = dprintf(2, " [%s]", z.?);
    _ = dprintf(2, "\n");
    _ = execvp(zargs[0].?, @ptrCast(zargs.ptr));
    _ = dprintf(2, "zn-serve: execvp %s failed: %s\n", zargs[0].?, strerror(std.c._errno().*));
    std.c._exit(127);
    unreachable;
}

const ChildEnd = union(enum) { running, exited: u8, signaled: u8 };

const Detached = union(enum) { pid: libc.pid_t, child: *std.process.Child };

fn pollChild(d: Detached) ?ChildEnd {
    switch (d) {
        .pid => |pid| {
            if (win) return null; // unreachable: Windows children only
            if (pid <= 0) return ChildEnd{ .exited = 127 };
            var status: c_int = 0;
            if (std.c.waitpid(pid, &status, std.c.W.NOHANG) != pid) return null;
            const s: u32 = @bitCast(status);
            if (std.c.W.IFEXITED(s)) return .{ .exited = @intCast(std.c.W.EXITSTATUS(s)) };
            if (std.c.W.IFSIGNALED(s)) return .{ .signaled = @intCast(s & 0x7f) };
            return .{ .exited = 127 };
        },
        .child => |ch| {
            if (!win) return null; // unreachable: Windows children only
            const h: *anyopaque = @ptrCast(ch.id.?);
            if (!wp.waitExit(h, 0)) return null;
            var code: u32 = 0;
            _ = wp.exitCode(h, &code);
            return .{ .exited = @intCast(@min(code, 255)) };
        },
    }
}

fn childEndText(end: ChildEnd) []const u8 {
    return switch (end) {
        .running => "still running",
        .exited => |c| if (c == 127) "exited 127 (exec failed, see log)" else "exited nonzero (see log)",
        .signaled => |s| if (s == 9) "killed by SIGKILL (OOM?)" else "killed by a signal (see log)",
    };
}

/// A scoped start that died on the user bus: the one retry-without-scope case.
fn scopeBusFailure(tail: []const u8) bool {
    return std.mem.indexOf(u8, tail, "Failed to connect to user") != null or
        std.mem.indexOf(u8, tail, "Failed to connect to bus") != null or
        std.mem.indexOf(u8, tail, "not defined (consider") != null;
}

/// Take the start lock (`<home>/.zinc/serve-start.lock`, held while its holder
/// starts the server and waits for /health). -1 when unavailable: start anyway.
fn startLock(io: std.Io, a: std.mem.Allocator, home: []const u8) c_int {
    if (@import("builtin").os.tag == .windows) return -1;
    const raw = std.fmt.allocPrint(a, "{s}/.zinc/serve-start.lock", .{home}) catch return -1;
    const path = a.dupeSentinel(u8, raw, 0) catch return -1;
    defer a.free(path);
    defer a.free(raw);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return -1;
    // flock(fd, LOCK_EX): blocks until the other launcher is done starting
    if (flock(fd, 2) != 0) {
        _ = std.c.close(fd);
        return -1;
    }
    _ = io;
    return fd;
}

fn startUnlock(fd: c_int) void {
    if (fd < 0 or win) return;
    _ = flock(fd, 8); // LOCK_UN
    _ = std.c.close(fd);
}

/// Start `zn serve` detached and wait for /health. False (with the reason and
/// the log tail on `out`) when it never comes up: the caller must not exec
/// the agent. A systemd scope that dies on the user bus is retried plain
/// once (no 22G cap then; said out loud).
pub fn ensureServer(io: std.Io, a: std.mem.Allocator, home: []const u8, port: u16, serve_args: []const []const u8, out: *std.Io.Writer) !bool {
    return ensureServerOpts(io, a, home, port, serve_args, out, .{});
}

/// Test seam for autostart's fake server: exe override, timeout, poll interval.
pub const EnsureOpts = struct {
    exe_override: ?[]const u8 = null,
    timeout_s: u64 = start_timeout_s,
    poll_ms: u64 = 250,
};

pub fn ensureServerOpts(io: std.Io, a: std.mem.Allocator, home: []const u8, port: u16, serve_args: []const []const u8, out: *std.Io.Writer, o: EnsureOpts) !bool {
    if (serverAlive(a, port)) return true;
    const dir0 = try std.fmt.allocPrint(a, "{s}/.zinc", .{home});
    std.Io.Dir.cwd().createDirPath(io, dir0) catch {};
    // two launchers racing a dead server would both spawn `zn serve`, and both
    // load the model before one of them fails to bind: serialize the start and
    // re-probe once the lock is ours (the other one may have brought it up).
    const lock = startLock(io, a, home);
    defer startUnlock(lock);
    if (serverAlive(a, port)) return true;
    var attempt: u8 = 0;
    while (attempt < 2) : (attempt += 1) {
        // attempt 0: as decided (scoped when usable); attempt 1: plain retry
        var eb: [std.fs.max_path_bytes]u8 = undefined;
        const exe = if (o.exe_override) |ov| try a.dupe(u8, ov) else exe_blk: {
            const got = os_mod.selfExe(&eb) orelse break :exe_blk try a.dupe(u8, "zn");
            break :exe_blk try a.dupe(u8, got);
        };
        const scoped = attempt == 0 and systemdWanted(io, a);
        const argv = try serveSpawnArgv(a, exe, port, serve_args, scoped);
        const log_path = try std.fmt.allocPrint(a, "{s}/.zinc/serve.log", .{home});
        if (attempt > 0) try out.print("\nzn: systemd scope unusable; retrying plain (no 22G cap)\n", .{});
        try out.print("zn: starting Zinc", .{});
        try out.flush();
        const detached = spawnDetached(io, a, argv, log_path) catch {
            try out.print("\nzn: could not start `zn serve` (see {s})\n", .{log_path});
            try out.flush();
            return false;
        };
        const t0 = std.Io.Clock.awake.now(io);
        var next_report: u64 = 5;
        while (true) {
            if (serverAlive(a, port)) {
                const secs: u64 = @intCast(@divTrunc(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds, std.time.ns_per_s));
                try out.print(" ready in {d} s\n", .{secs});
                try out.flush();
                return true;
            }
            const elapsed_s: u64 = @intCast(@divTrunc(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds, std.time.ns_per_s));
            if (pollChild(detached)) |end| {
                const tail = logTail(io, a, log_path, 2048);
                if (scoped and scopeBusFailure(tail)) break; // -> plain retry
                try out.print("\nzn: Zinc did not come up on 127.0.0.1:{d} ({s}). Last lines of {s}:\n{s}\n", .{ port, childEndText(end), log_path, tail });
                try out.flush();
                return false;
            }
            if (elapsed_s >= o.timeout_s) {
                _ = pollChild(detached); // reap state is final now either way
                try out.print("\nzn: Zinc did not come up on 127.0.0.1:{d} within {d} s (still running; killing it). Last lines of {s}:\n{s}\nRun it by hand to see the full error: zn serve --port {d}\n", .{ port, o.timeout_s, log_path, logTail(io, a, log_path, 2048), port });
                try out.flush();
                switch (detached) {
                    // comptime: a Debug Windows build keeps the call, and its CRT has no kill
                    .pid => |p| if (!win) {
                        _ = kill(p, 15);
                    },
                    .child => |c| c.kill(io),
                }
                return false;
            }
            if (elapsed_s >= next_report) {
                next_report = elapsed_s + 5;
                try out.print("\rzn: starting Zinc… {d} s (log {s})\x1b[K", .{ elapsed_s, log_path });
                try out.flush();
            }
            std.Io.sleep(io, .fromMilliseconds(@intCast(o.poll_ms)), .awake) catch {};
        }
    }
    return false;
}

pub fn splitServeArgs(args: []const []const u8) struct { rest: []const []const u8, serve: []const []const u8 } {
    for (args, 0..) |x, i| {
        if (std.mem.eql(u8, x, "--serve-args")) return .{ .rest = args[0..i], .serve = if (i + 1 < args.len) args[i + 1 ..] else &.{} };
    }
    return .{ .rest = args, .serve = &.{} };
}

pub fn specFor(agent: Agent) LaunchSpec {
    return switch (agent) {
        .claude => .{
            .binary = "claude",
            .env_hint = "ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=zinc ANTHROPIC_MODEL=qwen4-35b-a3b ANTHROPIC_SMALL_FAST_MODEL=qwen4-35b-a3b ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 ANTHROPIC_CUSTOM_HEADERS=X-Zinc-Think:auto",
            .default_url = "http://127.0.0.1:8080",
        },
        .codex => .{
            .binary = "codex",
            .env_hint = "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=zinc",
            .default_url = "http://127.0.0.1:8080/v1",
        },
        .pi => .{
            .binary = "pi",
            .env_hint = "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=zinc",
            .default_url = "http://127.0.0.1:8080/v1",
        },
        .opencode => .{
            .binary = "opencode",
            .env_hint = "OPENCODE_CONFIG_CONTENT='{\"provider\":{\"zinc\":...}}'",
            .default_url = "http://127.0.0.1:8080/v1",
        },
        .hermes => .{
            .binary = "hermes",
            .env_hint = "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=zinc",
            .default_url = "http://127.0.0.1:8080/v1",
        },
    };
}

pub fn persistPiConfig(io: std.Io, home: []const u8, port: u16, out: *std.Io.Writer) !void {
    var dir_buf: [512]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&dir_buf, "{s}/.pi/agent", .{home});
    try std.Io.Dir.cwd().createDirPath(io, dir_path);

    var file_buf: [512]u8 = undefined;
    const file_path = try std.fmt.bufPrint(&file_buf, "{s}/models.json", .{dir_path});

    var json_buf: [1024]u8 = undefined;
    const zinc = try std.fmt.bufPrint(&json_buf, "{{\"baseUrl\": \"http://127.0.0.1:{d}/v1\", \"apiKey\": \"zinc\", \"api\": \"openai-completions\", \"models\": [{{\"id\": \"qwen4-35b-a3b\", \"name\": \"Qwen4-35B-A3B (zinc local)\"}}]}}", .{port});
    // the user's other providers stay: only providers.zinc is set
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var root: std.json.Value = .{ .object = .empty };
    if (std.Io.Dir.cwd().readFileAlloc(io, file_path, a, .limited(4 << 20))) |old| {
        root = std.json.parseFromSliceLeaky(std.json.Value, a, old, .{}) catch return error.PiConfigNotJson;
        if (root != .object) return error.PiConfigNotJson;
    } else |e| if (e != error.FileNotFound) return e;
    const gp = try root.object.getOrPut(a, "providers");
    if (!gp.found_existing or gp.value_ptr.* != .object) gp.value_ptr.* = .{ .object = .empty };
    try gp.value_ptr.object.put(a, "zinc", try std.json.parseFromSliceLeaky(std.json.Value, a, zinc, .{}));
    const content = try std.json.Stringify.valueAlloc(a, root, .{ .whitespace = .indent_2 });
    const tmp = try std.fmt.allocPrint(a, "{s}.zinc-tmp", .{file_path});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = content });
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), file_path, io);
    try out.print("zn: wrote permanent pi provider config -> {s}\n", .{file_path});
    try out.flush();
}

/// Codex settings for zinc: our server as a Responses provider, and everything that adds
/// tools or prompt text a local model cannot afford off (MCP servers, apps, memories, ...).
/// MCP server names come from ~/.codex/config.toml (or $CODEX_HOME).
fn codexArgs(io: std.Io, a: std.mem.Allocator, port: u16) ![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    try list.appendSlice(a, &.{ "-m", http.model_id, "-c", "model_provider=zinc", "-c", "model_providers.zinc.name=zinc" });
    try list.appendSlice(a, &.{ "-c", try std.fmt.allocPrint(a, "model_providers.zinc.base_url=http://127.0.0.1:{d}/v1", .{port}) });
    try list.appendSlice(a, &.{ "-c", "model_providers.zinc.wire_api=responses", "-c", "web_search=disabled", "-c", "agents.enabled=false" });
    for ([_][]const u8{ "apps", "memories", "goals", "plugins", "image_generation", "browser_use", "computer_use", "in_app_browser" }) |f| {
        try list.appendSlice(a, &.{ "--disable", f });
    }
    const home = if (libc.getenv("CODEX_HOME")) |h| try a.dupe(u8, std.mem.span(h)) else try std.fmt.allocPrint(a, "{s}/.codex", .{std.mem.span(libc.getenv("HOME") orelse "/tmp")});
    const cfg_path = try std.fmt.allocPrint(a, "{s}/config.toml", .{home});
    const cfg = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(4 << 20)) catch return list.items;
    for (try mcpServers(a, cfg)) |name| {
        try list.appendSlice(a, &.{ "-c", try std.fmt.allocPrint(a, "mcp_servers.{s}.enabled=false", .{name}) });
    }
    return list.items;
}

/// opencode settings for zinc: an OpenAI-compatible provider pointing here as the model, and
/// the user's MCP servers (from ~/.config/opencode/opencode.json) switched off.
fn opencodeConfig(io: std.Io, a: std.mem.Allocator, port: u16) ![:0]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.print(a, "{{\"model\":\"zinc/{s}\",\"provider\":{{\"zinc\":{{\"npm\":\"@ai-sdk/openai-compatible\",\"name\":\"zinc (local)\",\"options\":{{\"baseURL\":\"http://127.0.0.1:{d}/v1\",\"apiKey\":\"zinc\"}},\"models\":{{\"{s}\":{{\"name\":\"Qwen4-35B-A3B (zinc)\",\"limit\":{{\"context\":1048576,\"output\":32768}}}}}}}}}}", .{ http.model_id, port, http.model_id });
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const path = try std.fmt.allocPrint(a, "{s}/.config/opencode/opencode.json", .{home});
    if (std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 << 20))) |raw| {
        if (std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{})) |v| {
            if (v == .object) if (v.object.get("mcp")) |m| if (m == .object and m.object.count() > 0) {
                try out.appendSlice(a, ",\"mcp\":{");
                var it = m.object.iterator();
                var first = true;
                while (it.next()) |kv| {
                    if (!first) try out.append(a, ',');
                    first = false;
                    try out.print(a, "\"{s}\":{{\"enabled\":false}}", .{kv.key_ptr.*});
                }
                try out.append(a, '}');
            };
        } else |_| {}
    } else |_| {}
    try out.append(a, '}');
    return out.toOwnedSliceSentinel(a, 0);
}

/// Names of the `[mcp_servers.NAME]` tables in a Codex config.
fn mcpServers(a: std.mem.Allocator, toml: []const u8) ![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    var lines = std.mem.splitScalar(u8, toml, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        const prefix = "[mcp_servers.";
        if (!std.mem.startsWith(u8, line, prefix)) continue;
        const rest = line[prefix.len..];
        const end = std.mem.indexOfAny(u8, rest, ".]") orelse continue;
        const name = rest[0..end];
        if (name.len == 0) continue;
        for (names.items) |n| {
            if (std.mem.eql(u8, n, name)) break;
        } else try names.append(a, name);
    }
    return names.items;
}

/// Set the exact env vars, start the server when it is not up, and exec the agent,
/// forwarding extra args. `--serve-args ...` goes to the auto-started `zn serve`.
/// `--dry-run` prints everything (incl. whether it would start the server).
pub fn runAgent(io: std.Io, alloc: std.mem.Allocator, agent: Agent, port: u16, persist: bool, extra_args: []const []const u8, out: *std.Io.Writer) !u8 {
    return runAgentAlive(io, alloc, agent, port, persist, extra_args, out, serverAlive(alloc, port));
}

fn runAgentAlive(io: std.Io, alloc: std.mem.Allocator, agent: Agent, port: u16, persist: bool, extra_args: []const []const u8, out: *std.Io.Writer, alive: bool) !u8 {
    _ = persist;
    const split = splitServeArgs(extra_args);
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const dry = blk: {
        for (split.rest) |x| if (std.mem.eql(u8, x, "--dry-run")) break :blk true;
        break :blk false;
    };
    // pi: always register the zinc provider so `zinc/qwen4-35b-a3b` resolves
    if (agent == .pi and !dry) persistPiConfig(io, home, port, out) catch |e| {
        try out.print("zn: could not write pi config ({s}); continuing\n", .{@errorName(e)});
        try out.flush();
    };
    var dry_run = false;
    var passthru: std.ArrayList([]const u8) = .empty;
    defer passthru.deinit(alloc);
    for (split.rest) |x| {
        if (std.mem.eql(u8, x, "--persist")) continue;
        if (std.mem.eql(u8, x, "--dry-run")) {
            dry_run = true;
            continue;
        }
        try passthru.append(alloc, x);
    }
    const sp = specFor(agent);
    const decision = decideStart(alive);
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const pre: []const []const u8 = switch (agent) {
        .codex => try codexArgs(io, a, port),
        .claude => &.{"--strict-mcp-config"},
        .pi => piModelArgs(passthru.items),
        else => &.{},
    };
    try passthru.insertSlice(alloc, 0, pre);
    const hint = try envHint(a, agent, port);
    if (dry_run) {
        if (decision == .alive) {
            try out.print("zn: server already running on 127.0.0.1:{d} (would not start it)\n", .{port});
        } else {
            const ss = try serveSpawn(io, a, home, port, split.serve);
            try out.print("zn: server not running on 127.0.0.1:{d}; would start the server:", .{port});
            for (ss.argv) |x| try out.print(" {s}", .{x});
            try out.print(" (log {s})\n", .{ss.log_path});
            if (agent == .pi) try out.print("zn: would write pi provider config -> {s}/.pi/agent/models.json (providers.zinc)\n", .{home});
        }
        try out.print("zn: {s} {s}", .{ hint, sp.binary });
        for (passthru.items) |x| try out.print(" {s}", .{x});
        try out.writeAll("\n");
        try out.flush();
        return 0;
    }
    if (decision == .start and !try ensureServer(io, a, home, port, split.serve, out)) return 1;
    if (agent == .opencode) {
        const cfg = try opencodeConfig(io, a, port);
        _ = setenv("OPENCODE_CONFIG_CONTENT", cfg.ptr, 1);
    }
    for (try agentEnv(a, agent, port)) |kv| {
        _ = setenv((try a.dupeSentinel(u8, kv[0], 0)).ptr, (try a.dupeSentinel(u8, kv[1], 0)).ptr, 1);
    }
    var argv = try alloc.alloc(?[*:0]const u8, passthru.items.len + 2);
    defer alloc.free(argv);
    argv[0] = sp.binary.ptr;
    for (passthru.items, 0..) |x, i| {
        const z = try alloc.allocSentinel(u8, x.len, 0);
        @memcpy(z, x);
        argv[i + 1] = z.ptr;
    }
    argv[passthru.items.len + 1] = null;
    if (win) { // no fork/exec: spawn the agent and wait for it
        var child = std.process.spawn(io, .{ .argv = blk: {
            var av = try alloc.alloc([]const u8, passthru.items.len + 1);
            av[0] = sp.binary;
            @memcpy(av[1..], passthru.items);
            break :blk av;
        } }) catch {
            try out.print("zn: could not launch '{s}' (not found in PATH). Run manually:\n  {s} {s}\n", .{ sp.binary, hint, sp.binary });
            try out.flush();
            return 127;
        };
        const term = child.wait(io) catch return 127;
        return switch (term) {
            .exited => |c| c,
            else => 127,
        };
    }
    _ = execvp(sp.binary.ptr, @ptrCast(argv.ptr));
    try out.print("zn: could not launch '{s}' (not found in PATH: install it, or run manually):\n  {s} {s}\n", .{ sp.binary, hint, sp.binary });
    try out.flush();
    return 127;
}

test "start lock excludes a second holder until released" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    try std.Io.Dir.cwd().createDirPath(io, try std.fmt.allocPrint(a, "{s}/.zinc", .{root}));
    const fd1 = startLock(io, a, root);
    try std.testing.expect(fd1 >= 0);
    defer startUnlock(fd1);
    // a non-blocking flock on a second fd must fail while fd1 holds it
    const raw = try std.fmt.allocPrint(a, "{s}/.zinc/serve-start.lock", .{root});
    defer a.free(raw);
    const path = try a.dupeSentinel(u8, raw, 0);
    defer a.free(path);
    const fd2 = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(std.c.mode_t, 0o644));
    try std.testing.expect(fd2 >= 0);
    defer _ = std.c.close(fd2);
    try std.testing.expect(flock(fd2, 2 | 4) != 0); // LOCK_EX|LOCK_NB
    startUnlock(fd1);
    try std.testing.expect(flock(fd2, 2 | 4) == 0);
    _ = flock(fd2, 8);
}

test "zn pi --persist keeps the user's other providers" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try tmp.dir.createDirPath(io, ".pi/agent");
    try tmp.dir.writeFile(io, .{ .sub_path = ".pi/agent/models.json", .data = "{\"providers\":{\"mine\":{\"baseUrl\":\"x\"}},\"other\":1}" });
    var buf: [256]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try persistPiConfig(io, home, 9000, &w);
    const got = try tmp.dir.readFileAlloc(io, ".pi/agent/models.json", a, .limited(1 << 16));
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, got, .{});
    const prov = v.object.get("providers").?.object;
    try std.testing.expect(prov.get("mine") != null and v.object.get("other") != null);
    try std.testing.expectEqualStrings("http://127.0.0.1:9000/v1", prov.get("zinc").?.object.get("baseUrl").?.string);
}

test "LaunchSpec returns exact OpenAI/Anthropic endpoints per agent" {
    try std.testing.expectEqualStrings("claude", specFor(.claude).binary);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.claude).env_hint, "ANTHROPIC_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.codex).env_hint, "OPENAI_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.pi).env_hint, "OPENAI_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.hermes).env_hint, "OPENAI_BASE_URL") != null);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const names = try mcpServers(arena.allocator(), "[mcp_servers.rea]\nurl = 1\n[mcp_servers.blender]\n[mcp_servers.blender.env]\nX = 1\n[other]\n");
    try std.testing.expectEqual(@as(usize, 2), names.len);
    try std.testing.expectEqualStrings("blender", names[1]);
}

test "the opencode config is valid JSON with a zinc provider as the model" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg = try opencodeConfig(std.testing.io, a, 8080);
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, cfg, .{});
    try std.testing.expectEqualStrings("zinc/" ++ http.model_id, v.object.get("model").?.string);
    try std.testing.expect(v.object.get("provider").?.object.get("zinc") != null);
}

test "spawnDetached: child stderr lands in a readable log from byte one; bad exe says why" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no /bin/sh
    if (os_mod.darwin) return error.SkipZigTest;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    // a good child: its marker must be in the log, file mode readable
    const log1 = try std.fmt.allocPrint(a, "{s}/ok.log", .{root});
    const pid1 = try spawnDetached(io, a, &.{ "/bin/sh", "-c", "echo marker-out; echo marker-err >&2; exit 3" }, log1);
    var end1: ?ChildEnd = null;
    for (0..200) |_| {
        if (pollChild(pid1)) |e| {
            end1 = e;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(25), .awake) catch {};
    }
    switch (end1 orelse return error.ChildStillRunning) {
        .exited => |c| try std.testing.expectEqual(@as(u8, 3), c),
        else => return error.TestUnexpectedResult,
    }
    const got1 = try std.Io.Dir.cwd().readFileAlloc(io, log1, a, .limited(1 << 16));
    try std.testing.expect(std.mem.indexOf(u8, got1, "marker-err") != null);
    try std.testing.expect(std.mem.indexOf(u8, got1, "starting /bin/sh") != null);
    // readability is proven by the read above (the old 000 log failed here)
    try std.testing.expect(got1.len > 0);
    // a missing exe: 127, and the log names the exec failure (was: silent)
    const log2 = try std.fmt.allocPrint(a, "{s}/bad.log", .{root});
    const pid2 = try spawnDetached(io, a, &.{"/nonexistent/zn-serve"}, log2);
    var end2: ?ChildEnd = null;
    for (0..200) |_| {
        if (pollChild(pid2)) |e| {
            end2 = e;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(25), .awake) catch {};
    }
    switch (end2 orelse return error.ChildStillRunning) {
        .exited => |c| try std.testing.expectEqual(@as(u8, 127), c),
        else => return error.TestUnexpectedResult,
    }
    const got2 = try std.Io.Dir.cwd().readFileAlloc(io, log2, a, .limited(1 << 16));
    try std.testing.expect(std.mem.indexOf(u8, got2, "execvp /nonexistent/zn-serve failed") != null);
    try std.testing.expect(scopeBusFailure("Failed to connect to user scope bus via local transport: $DBUS_SESSION_BUS_ADDRESS and $XDG_RUNTIME_DIR not defined (consider using"));
    try std.testing.expect(!scopeBusFailure("zn serve: no tokenizer.json"));
}

test "pi gets --model zinc/<model> unless the user gave one; claude env is complete" {
    const t = std.testing;
    try t.expectEqualStrings(pi_model, piModelArgs(&.{})[1]);
    try t.expectEqual(@as(usize, 0), piModelArgs(&.{ "--model", "x/y" }).len);
    try t.expectEqual(@as(usize, 0), piModelArgs(&.{"--model=x/y"}).len);
    try t.expect(hasOwnModel(&.{ "--provider", "zinc", "--model", "m" }));
    try t.expect(!hasOwnModel(&.{ "--", "--model" }));
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const env = try agentEnv(a, .claude, 8080);
    const want = [_][]const u8{ "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "ANTHROPIC_CUSTOM_HEADERS" };
    try t.expectEqual(want.len, env.len);
    for (want, env) |w, kv| try t.expectEqualStrings(w, kv[0]);
    try t.expectEqualStrings("http://127.0.0.1:8080", env[0][1]);
    for (env[2..7]) |kv| try t.expectEqualStrings(zinc_model, kv[1]);
    try t.expectEqualStrings("1", env[7][1]);
    // the Auto opt-in ride: Claude Code sends X-Zinc-Think: auto on every request
    try t.expectEqualStrings("X-Zinc-Think: auto", env[8][1]);
    try t.expect(std.mem.indexOf(u8, envHint(a, .claude, 8080) catch "", "ANTHROPIC_CUSTOM_HEADERS=X-Zinc-Think: auto") != null);
}

test "start-if-dead decision, serve spawn argv and --serve-args split" {
    const t = std.testing;
    try t.expectEqual(ServerDecision.alive, decideStart(true));
    try t.expectEqual(ServerDecision.start, decideStart(false));
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const plain = try serveSpawnArgv(a, "/x/zn", 9000, &.{ "--ctx", "32768" }, false);
    try t.expectEqualStrings("serve", plain[1]);
    try t.expectEqualStrings("9000", plain[3]);
    try t.expectEqualStrings("--ctx", plain[4]);
    const scoped = try serveSpawnArgv(a, "/x/zn", 9000, &.{}, true);
    try t.expectEqualStrings("systemd-run", scoped[0]);
    try t.expect(std.mem.indexOf(u8, try std.mem.join(a, " ", scoped), "MemoryMax=22G") != null);
    try t.expect(std.mem.indexOf(u8, try std.mem.join(a, " ", scoped), "MemorySwapMax=0") != null);
    const sp = splitServeArgs(&.{ "-p", "hi", "--serve-args", "--ctx", "9" });
    try t.expectEqual(@as(usize, 2), sp.rest.len);
    try t.expectEqual(@as(usize, 2), sp.serve.len);
    try t.expectEqual(@as(usize, 0), splitServeArgs(&.{"-p"}).serve.len);
    // dry-run with a mocked dead server: says it would start it, names the model
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    const rc = try runAgentAlive(t.io, a, .pi, 18080, false, &.{"--dry-run"}, &w, false);
    try t.expectEqual(@as(u8, 0), rc);
    const out = w.buffered();
    try t.expect(std.mem.indexOf(u8, out, "would start the server") != null);
    try t.expect(std.mem.indexOf(u8, out, "--model zinc/" ++ zinc_model) != null);
    try t.expect(std.mem.indexOf(u8, out, "serve.log") != null);
    var buf2: [8192]u8 = undefined;
    var w2 = std.Io.Writer.fixed(&buf2);
    _ = try runAgentAlive(t.io, a, .claude, 18080, false, &.{"--dry-run"}, &w2, true);
    try t.expect(std.mem.indexOf(u8, w2.buffered(), "would not start it") != null);
    try t.expect(std.mem.indexOf(u8, w2.buffered(), "ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b") != null);
}
