//! Finding the running server: its port and key, /health, the background pid file and the
//! systemd user service.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const config = @import("../config.zig");
const hc = @import("hclient.zig");

pub const unit_name = "zn.service";

pub const Target = struct {
    port: u16 = 8080,
    key: ?[]const u8 = null,
    /// ~/.zinc: serve.pid, serve.log, serve.env
    data: []const u8,
    /// the systemd unit's path (it may not exist)
    unit: []const u8,
};

fn env(name: [*:0]const u8) ?[]const u8 {
    const v = std.mem.span(libc.getenv(name) orelse return null);
    return if (v.len > 0) v else null;
}

/// Port: ZINC_PORT, config.json "port", the unit's --port, 8080. Key: ZINC_API_KEY,
/// serve.env, config.json "api_key".
pub fn target(io: std.Io, a: std.mem.Allocator, home: []const u8) Target {
    const data = std.fmt.allocPrint(a, "{s}/{s}", .{ home, config.dataDirName(io, home) }) catch home;
    const cfg_home = env("XDG_CONFIG_HOME") orelse std.fmt.allocPrint(a, "{s}/.config", .{home}) catch home;
    var t: Target = .{ .data = data, .unit = std.fmt.allocPrint(a, "{s}/systemd/user/{s}", .{ cfg_home, unit_name }) catch "" };
    const cj = readFile(io, a, data, "config.json");
    const unit = std.Io.Dir.cwd().readFileAlloc(io, t.unit, a, .limited(1 << 16)) catch "";
    t.port = if (env("ZINC_PORT")) |p| std.fmt.parseInt(u16, p, 10) catch 8080 else jsonInt(a, cj, "port") orelse unitPort(unit) orelse 8080;
    t.key = env("ZINC_API_KEY") orelse envFileKey(readFile(io, a, data, "serve.env")) orelse jsonStr(a, cj, "api_key");
    return t;
}

/// `zn serve`'s default port: ZINC_PORT, config.json "port", 8080.
pub fn servePort(io: std.Io, a: std.mem.Allocator, home: []const u8) u16 {
    if (env("ZINC_PORT")) |p| return std.fmt.parseInt(u16, p, 10) catch 8080;
    const data = std.fmt.allocPrint(a, "{s}/{s}", .{ home, config.dataDirName(io, home) }) catch return 8080;
    return jsonInt(a, readFile(io, a, data, "config.json"), "port") orelse 8080;
}

/// A count of seconds config.json gives `key` (null: none, or not a count).
pub fn configSecs(io: std.Io, a: std.mem.Allocator, home: []const u8, key: []const u8) ?u64 {
    const data = std.fmt.allocPrint(a, "{s}/{s}", .{ home, config.dataDirName(io, home) }) catch return null;
    const v = jsonField(a, readFile(io, a, data, "config.json"), key) orelse return null;
    return if (v == .integer) std.math.cast(u64, v.integer) else null;
}

fn readFile(io: std.Io, a: std.mem.Allocator, dir: []const u8, name: []const u8) []const u8 {
    const p = std.fmt.allocPrint(a, "{s}/{s}", .{ dir, name }) catch return "";
    return std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(1 << 16)) catch "";
}

fn jsonField(a: std.mem.Allocator, json: []const u8, k: []const u8) ?std.json.Value {
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) catch return null;
    return if (v == .object) v.object.get(k) else null;
}

fn jsonInt(a: std.mem.Allocator, json: []const u8, k: []const u8) ?u16 {
    const v = jsonField(a, json, k) orelse return null;
    return if (v == .integer) std.math.cast(u16, v.integer) else null;
}

fn jsonStr(a: std.mem.Allocator, json: []const u8, k: []const u8) ?[]const u8 {
    const v = jsonField(a, json, k) orelse return null;
    return if (v == .string and v.string.len > 0) v.string else null;
}

pub fn unitPort(unit: []const u8) ?u16 {
    const at = std.mem.indexOf(u8, unit, " --port ") orelse return null;
    const rest = unit[at + 8 ..];
    const end = std.mem.indexOfAny(u8, rest, " \n") orelse rest.len;
    return std.fmt.parseInt(u16, rest[0..end], 10) catch null;
}

pub fn envFileKey(text: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |raw| {
        const l = std.mem.trim(u8, raw, " \t\r");
        const p = "ZINC_API_KEY=";
        if (!std.mem.startsWith(u8, l, p)) continue;
        const v = std.mem.trim(u8, l[p.len..], "\"'");
        if (v.len > 0) return v;
    }
    return null;
}

/// The key `zn serve` uses when neither --api-key nor ZINC_API_KEY gives one: serve.env,
/// then config.json "api_key".
pub fn storedKey(io: std.Io, a: std.mem.Allocator, data: []const u8) ?[]const u8 {
    return envFileKey(readFile(io, a, data, "serve.env")) orelse jsonStr(a, readFile(io, a, data, "config.json"), "api_key");
}

/// `zn setup`: a random key appended to `<data>/serve.env` (0600) when none is stored;
/// returns the file's path when it wrote one, else null.
pub fn ensureKey(io: std.Io, a: std.mem.Allocator, data: []const u8) !?[]const u8 {
    if (storedKey(io, a, data) != null) return null;
    var rnd: [24]u8 = undefined;
    io.random(&rnd);
    const p = try std.fmt.allocPrint(a, "{s}/serve.env", .{data});
    const old = readFile(io, a, data, "serve.env");
    const sep = if (old.len > 0 and old[old.len - 1] != '\n') "\n" else "";
    const text = try std.fmt.allocPrint(a, "{s}{s}ZINC_API_KEY={x}\n", .{ old, sep, rnd });
    std.Io.Dir.cwd().createDirPath(io, data) catch {};
    const win = @import("builtin").os.tag == .windows;
    const f = try std.Io.Dir.cwd().createFile(io, p, .{ .permissions = if (win) .default_file else .fromMode(0o600) });
    defer f.close(io);
    if (!win) _ = libc.fchmod(f.handle, 0o600); // Windows: %LOCALAPPDATA% is the user's own
    try f.writeStreamingAll(io, text);
    return p;
}

/// /health of a ZInC server on the port, or null (nothing there, or not ZInC).
pub fn probe(a: std.mem.Allocator, port: u16) ?std.json.ObjectMap {
    const r = hc.fetch(a, "GET", port, "/health", null, "", 3) catch return null;
    if (r.status != 200) return null;
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, r.body, .{}) catch return null;
    if (v != .object) return null;
    const e = v.object.get("engine") orelse return null;
    if (e != .string or !std.mem.eql(u8, e.string, "zinc")) return null;
    return v.object;
}

// --- the background server's pid file ---

pub fn pidPath(a: std.mem.Allocator, t: Target) []const u8 {
    return std.fmt.allocPrint(a, "{s}/serve.pid", .{t.data}) catch "serve.pid";
}

/// A live `zn serve` process (not a zombie, not a reused pid).
pub fn alive(pid: libc.pid_t) bool {
    if (pid <= 0) return false;
    const os = @import("../sys/os.zig");
    if (@import("builtin").os.tag == .windows) return @import("../sys/win_proc.zig").isZn(pid);
    if (os.darwin) { // no /proc: sysctl KERN_PROCARGS2
        var b: [4096]u8 = undefined;
        return isServe(os.procArgs(pid, &b) orelse return false);
    }
    var p: [64]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&p, "/proc/{d}/cmdline", .{pid}, 0) catch return false;
    const fd = libc.open(path, .{});
    if (fd < 0) return false;
    defer _ = libc.close(fd);
    var buf: [4096]u8 = undefined;
    const n = libc.read(fd, &buf, buf.len);
    if (n <= 0) return false; // a zombie has no command line
    return isServe(buf[0..@intCast(n)]);
}

/// A command line (NUL-separated) with `serve` as a whole argument after the program.
pub fn isServe(cmdline: []const u8) bool {
    return std.mem.indexOf(u8, cmdline, "\x00serve\x00") != null;
}

pub const PidState = union(enum) { none, stale: libc.pid_t, live: libc.pid_t };

/// The pid file's process; a stale file (its process gone) is removed.
pub fn pidState(io: std.Io, a: std.mem.Allocator, t: Target) PidState {
    const path = pidPath(a, t);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64)) catch return .none;
    const pid = std.fmt.parseInt(libc.pid_t, std.mem.trim(u8, raw, " \n"), 10) catch 0;
    if (alive(pid)) return .{ .live = pid };
    std.Io.Dir.cwd().deleteFile(io, path) catch {};
    return .{ .stale = pid };
}

// --- the systemd user service ---

pub fn serviceInstalled(io: std.Io, t: Target) bool {
    if (!@import("service.zig").supported(@import("builtin").os.tag)) return false;
    std.Io.Dir.cwd().access(io, t.unit, .{}) catch return false;
    return true;
}

/// `systemctl --user ARGS...` succeeded.
pub fn systemctl(io: std.Io, a: std.mem.Allocator, args: []const []const u8) bool {
    const argv = a.alloc([]const u8, args.len + 2) catch return false;
    argv[0] = "systemctl";
    argv[1] = "--user";
    @memcpy(argv[2..], args);
    var child = std.process.spawn(io, .{ .argv = argv, .stdin = .ignore, .stdout = .ignore, .stderr = .ignore }) catch return false;
    const term = child.wait(io) catch return false;
    return term.success();
}

pub fn serviceActive(io: std.Io, a: std.mem.Allocator, t: Target) bool {
    return serviceInstalled(io, t) and systemctl(io, a, &.{ "is-active", "--quiet", unit_name });
}

test "unit port and env file key" {
    try std.testing.expectEqual(@as(?u16, 9000), unitPort("ExecStart=\"/x/zn\" serve --port 9000 --model \"m\"\n"));
    try std.testing.expectEqual(@as(?u16, 81), unitPort("ExecStart=\"zn\" serve --port 81\nEnv"));
    try std.testing.expectEqual(@as(?u16, null), unitPort("ExecStart=zn serve\n"));
    try std.testing.expectEqualStrings("k1", envFileKey("# x\nZINC_API_KEY=\"k1\"\n").?);
    try std.testing.expectEqual(@as(?[]const u8, null), envFileKey("ZINC_API_KEY=\n"));
}

test "setup stores a key once, kept with the file's other lines" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try tmp.dir.writeFile(io, .{ .sub_path = "serve.env", .data = "OTHER=1" });
    try std.testing.expect((try ensureKey(io, a, data)) != null);
    const k = storedKey(io, a, data).?;
    try std.testing.expectEqual(@as(usize, 48), k.len);
    try std.testing.expect((try ensureKey(io, a, data)) == null);
    try std.testing.expectEqualStrings(k, storedKey(io, a, data).?);
    try std.testing.expect(std.mem.startsWith(u8, try tmp.dir.readFileAlloc(io, "serve.env", a, .unlimited), "OTHER=1\nZINC_API_KEY="));
}

test "only `zn serve` counts as the server (a reused pid is left alone)" {
    try std.testing.expect(isServe("zn\x00serve\x00"));
    try std.testing.expect(isServe("/usr/bin/zn\x00serve\x00--port\x009000\x00"));
    try std.testing.expect(!isServe("python3\x00server.py\x00"));
    try std.testing.expect(!isServe("node\x00serve-static\x00"));
}

test "a stale pid file is removed; our own process is not a server" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const t: Target = .{ .data = data, .unit = "/nonexistent" };
    try std.testing.expectEqual(PidState.none, pidState(io, a, t));
    // the pid of a process that has exited (and been reaped): pid_max is far above it
    try tmp.dir.writeFile(io, .{ .sub_path = "serve.pid", .data = "2147483000\n" });
    try std.testing.expectEqual(PidState{ .stale = 2147483000 }, pidState(io, a, t));
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "serve.pid", .{}));
    // a live process that is not `zn serve` (this test runner) does not count
    const me = try std.fmt.allocPrint(a, "{d}", .{libc.getpid()});
    try tmp.dir.writeFile(io, .{ .sub_path = "serve.pid", .data = me });
    try std.testing.expect(pidState(io, a, t) == .stale);
    try std.testing.expect(!serviceInstalled(io, t));
}
