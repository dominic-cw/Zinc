//! ZInC's test runner: zig's default (server and terminal modes) plus tiers (tiers.zig) and
//! a line per test in ZINC_TEST_REPORT (status, ms, GPU used, name, skip reason) that
//! report.zig prints after the run. docs/TESTING.md.
const std = @import("std");
const builtin = @import("builtin");
const tiers = @import("tiers.zig");
const testing = std.testing;
const Io = std.Io;

pub const std_options: std.Options = .{ .logFn = log };

var log_err_count: usize = 0;
var stdin_buffer: [4096]u8 = undefined;
var stdout_buffer: [4096]u8 = undefined;
const rio: Io = Io.Threaded.global_single_threaded.io();
const gpa = std.heap.page_allocator;

const Status = enum { pass, fail, skip };

var tier: tiers.Tier = .all;
var require_gpu = false;
var report: ?Io.File = null; // written at its end: a crashed runner's successor adds to it
var last_leaks: usize = 0;
/// The leak checks (env, cwd, umask, rlimit, signals) are POSIX-only; Windows runs without them.
const posix = builtin.os.tag != .windows;

// set by the tests through testkit.zig (weak imports there)
var cur_reason: [256]u8 = undefined;
var cur_reason_len: usize = 0;
var cur_gpu = false;
var cur_refused = false;

/// kind 0: the reason for the coming skip; 1: the test used the GPU; 2: it was refused.
export fn zinc_test_note(kind: u8, ptr: [*]const u8, len: usize) void {
    if (kind == 2) cur_refused = true;
    if (kind != 0) {
        cur_gpu = true;
        return;
    }
    cur_reason_len = @min(len, cur_reason.len);
    @memcpy(cur_reason[0..cur_reason_len], ptr[0..cur_reason_len]);
}

/// False: the GPU is hidden from this test (the unit tier never touches it).
export fn zinc_test_gpu_allowed() bool {
    cur_gpu = true;
    return tier != .unit;
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

/// The CRT has no setenv/unsetenv: the tests' `extern "c" fn setenv` link to these
/// (the CRT's copy, which getenv reads, and the process block, which children inherit).
const win_env = struct {
    extern "c" fn _putenv_s(name: [*:0]const u8, value: [*:0]const u8) c_int;
    extern "kernel32" fn SetEnvironmentVariableA(name: [*:0]const u8, value: ?[*:0]const u8) callconv(.winapi) c_int;
    fn set(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) callconv(.c) c_int {
        if (overwrite == 0 and std.c.getenv(name) != null) return 0;
        _ = SetEnvironmentVariableA(name, value);
        return _putenv_s(name, value);
    }
    fn unset(name: [*:0]const u8) callconv(.c) c_int {
        _ = SetEnvironmentVariableA(name, null);
        return _putenv_s(name, ""); // an empty value removes it
    }
};
comptime {
    if (!posix) {
        @export(&win_env.set, .{ .name = "setenv" });
        @export(&win_env.unset, .{ .name = "unsetenv" });
    }
}

const GlobalFn = fn (i: usize, name_out: *[*:0]const u8, hash_out: *u64) callconv(.c) bool;
fn globalsFn() ?*const GlobalFn {
    return @extern(?*const GlobalFn, .{ .name = "zinc_test_global", .linkage = .weak });
}

const max_env = 512;
const Snap = struct {
    env_buf: [8192]u8 = undefined,
    env_len: usize = 0,
    env_ptrs: [max_env][*:0]u8 = undefined,
    env_n: usize = 0,
    cwd_buf: [4096]u8 = undefined,
    cwd_len: usize = 0,
    umask_v: if (posix) std.c.mode_t else u32 = 0,
    have_umask: bool = false,
    rl_cur: u64 = 0,
    rl_max: u64 = 0,
    have_rl: bool = false,
    sigs: [4]if (posix) std.c.Sigaction else void = undefined,
    have_sig: [4]bool = .{ false, false, false, false },
    tasks_before: usize = 0,
    leaked: bool = false,
};
const sigs = [_]std.c.SIG{ .INT, .TERM, .PIPE, .CHLD };
fn isBenignSig(hp: usize) bool {
    return hp == 0 or hp == 1 or hp == @intFromPtr(@as(?std.c.Sigaction.handler_fn, @ptrFromInt(std.math.maxInt(usize))));
}

fn envSnapshot(s: *Snap) void {
    s.env_len = 0;
    s.env_n = 0;
    var i: usize = 0;
    while (std.c.environ[i]) |e| : (i += 1) {
        if (s.env_n >= max_env) break;
        const str = std.mem.span(e);
        if (s.env_len + str.len + 1 > s.env_buf.len) break;
        @memcpy(s.env_buf[s.env_len .. s.env_len + str.len], str);
        s.env_buf[s.env_len + str.len] = 0;
        s.env_ptrs[s.env_n] = @ptrCast(&s.env_buf[s.env_len]);
        s.env_n += 1;
        s.env_len += str.len + 1;
    }
}
fn envFind(s: *Snap, name: []const u8) ?[]const u8 {
    for (s.env_ptrs[0..s.env_n]) |p| {
        const str = std.mem.span(p);
        const eq = std.mem.indexOfScalar(u8, str, '=') orelse continue;
        if (std.mem.eql(u8, str[0..eq], name)) return str[eq + 1 ..];
    }
    return null;
}
fn taskCount() usize {
    if (builtin.os.tag != .linux) return 0;
    const d = std.c.opendir("/proc/self/task") orelse return 0;
    defer _ = std.c.closedir(d);
    var n: usize = 0;
    while (std.c.readdir(d)) |e| {
        const name = std.mem.sliceTo(&e.name, 0);
        if (name.len == 0 or (name.len == 1 and name[0] == '.')) continue;
        if (name.len == 2 and std.mem.eql(u8, name, "..")) continue;
        n += 1;
    }
    return n;
}
fn snapshot(s: *Snap) void {
    if (!posix) return;
    envSnapshot(s);
    if (std.c.getcwd(&s.cwd_buf, s.cwd_buf.len)) |p| s.cwd_len = std.mem.span(@as([*:0]u8, @ptrCast(p))).len else s.cwd_len = 0;
    s.umask_v = std.c.umask(0);
    _ = std.c.umask(s.umask_v);
    s.have_umask = true;
    var r: std.c.rlimit = undefined;
    if (std.c.getrlimit(.NOFILE, &r) == 0) {
        s.rl_cur = r.cur;
        s.rl_max = r.max;
        s.have_rl = true;
    }
    for (sigs, 0..) |sig, i| {
        if (std.c.sigaction(sig, null, &s.sigs[i]) == 0) s.have_sig[i] = true;
    }
    s.tasks_before = taskCount();
}
fn restoreEnv(s: *Snap) void {
    var i: usize = 0;
    while (std.c.environ[i]) |e| : (i += 1) {
        const str = std.mem.span(e);
        const eq = std.mem.indexOfScalar(u8, str, '=') orelse continue;
        const name = str[0..eq];
        if (envFind(s, name) == null) {
            var nb: [256]u8 = undefined;
            if (name.len < nb.len) {
                @memcpy(nb[0..name.len], name);
                nb[name.len] = 0;
                _ = unsetenv(@ptrCast(&nb));
            }
        }
    }
    for (s.env_ptrs[0..s.env_n]) |p| {
        const str = std.mem.span(p);
        const eq = std.mem.indexOfScalar(u8, str, '=') orelse continue;
        var nb: [256]u8 = undefined;
        var vb: [4096]u8 = undefined;
        if (eq >= nb.len or str.len - eq - 1 >= vb.len) continue;
        @memcpy(nb[0..eq], str[0..eq]);
        nb[eq] = 0;
        const val = str[eq + 1 ..];
        @memcpy(vb[0..val.len], val);
        vb[val.len] = 0;
        _ = setenv(@ptrCast(&nb), @ptrCast(&vb), 1);
    }
}
fn checkLeaks(s: *Snap, test_name: []const u8) void {
    if (!posix) return;
    var cur = Snap{};
    envSnapshot(&cur);
    var i: usize = 0;
    while (std.c.environ[i]) |e| : (i += 1) {
        const str = std.mem.span(e);
        const eq = std.mem.indexOfScalar(u8, str, '=') orelse continue;
        const name = str[0..eq];
        const old = envFind(s, name);
        const new = str[eq + 1 ..];
        if (old == null) {
            std.debug.print("leaked env {s}: '{s}' set by '{s}'\n", .{ name, new, test_name });
            s.leaked = true;
        } else if (!std.mem.eql(u8, old.?, new)) {
            std.debug.print("leaked env {s} changed by '{s}'\n", .{ name, test_name });
            s.leaked = true;
        }
    }
    for (s.env_ptrs[0..s.env_n]) |p| {
        const str = std.mem.span(p);
        const eq = std.mem.indexOfScalar(u8, str, '=') orelse continue;
        const name = str[0..eq];
        if (envFind(&cur, name) == null) {
            std.debug.print("leaked env {s} unset by '{s}'\n", .{ name, test_name });
            s.leaked = true;
        }
    }
    restoreEnv(s);
    if (s.cwd_len > 0) {
        var now_buf: [4096]u8 = undefined;
        if (std.c.getcwd(&now_buf, now_buf.len)) |p| {
            const now_s = std.mem.span(@as([*:0]u8, @ptrCast(p)));
            if (!std.mem.eql(u8, now_s, s.cwd_buf[0..s.cwd_len])) {
                std.debug.print("leaked cwd: '{s}' left by '{s}' (was '{s}')\n", .{ now_s, test_name, s.cwd_buf[0..s.cwd_len] });
                s.leaked = true;
                var cb: [4096]u8 = undefined;
                @memcpy(cb[0..s.cwd_len], s.cwd_buf[0..s.cwd_len]);
                cb[s.cwd_len] = 0;
                _ = std.c.chdir(@ptrCast(&cb));
            }
        }
    }
    if (s.have_umask) {
        const cur_umask = std.c.umask(0);
        _ = std.c.umask(cur_umask);
        if (cur_umask != s.umask_v) {
            std.debug.print("leaked umask {o} by '{s}' (was {o})\n", .{ cur_umask, test_name, s.umask_v });
            s.leaked = true;
            _ = std.c.umask(s.umask_v);
        }
    }
    if (s.have_rl) {
        var r: std.c.rlimit = undefined;
        if (std.c.getrlimit(.NOFILE, &r) == 0 and (r.cur != s.rl_cur or r.max != s.rl_max)) {
            std.debug.print("leaked rlimit NOFILE cur={d} max={d} by '{s}' (was cur={d} max={d})\n", .{ r.cur, r.max, test_name, s.rl_cur, s.rl_max });
            s.leaked = true;
            var orig: std.c.rlimit = .{ .cur = @intCast(s.rl_cur), .max = @intCast(s.rl_max) };
            _ = std.c.setrlimit(.NOFILE, &orig);
        }
    }
    for (sigs, 0..) |sig, idx| {
        if (!s.have_sig[idx]) continue;
        var act: std.c.Sigaction = undefined;
        if (std.c.sigaction(sig, null, &act) != 0) continue;
        const a_hp: usize = @intFromPtr(act.handler.handler orelse @as(?std.c.Sigaction.handler_fn, @ptrFromInt(0)));
        const b_hp: usize = @intFromPtr(s.sigs[idx].handler.handler orelse @as(?std.c.Sigaction.handler_fn, @ptrFromInt(0)));
        if (a_hp != b_hp) {
            // SIGPIPE ignored by the HTTP server/tests (ignoreSigpipe) is intentional:
            // the socket tests set it for the whole process and it harms nothing else.
            // Only a handler swapped for a different non-default one is a leak;
            // DFL(0)/IGN(1) in the snapshot are both benign.
            if (!isBenignSig(a_hp) and !isBenignSig(b_hp)) {
                std.debug.print("leaked sigaction {s} handler by '{s}'\n", .{ @tagName(sig), test_name });
                s.leaked = true;
                _ = std.c.sigaction(sig, &s.sigs[idx], null);
            }
        }
    }
    const after = taskCount();
    if (after > s.tasks_before)
        std.debug.print("warning: thread growth {d}->{d} after '{s}'\n", .{ s.tasks_before, after, test_name });
}

fn env(name: [*:0]const u8) []const u8 {
    return std.mem.span(std.c.getenv(name) orelse return "");
}

pub fn main(init: std.process.Init.Minimal) void {
    tier = std.meta.stringToEnum(tiers.Tier, env("ZINC_TEST_TIER")) orelse .all;
    require_gpu = std.mem.eql(u8, env("ZINC_REQUIRE_GPU"), "1");
    if (std.c.getenv("ZINC_TEST_REPORT")) |p|
        report = Io.Dir.cwd().createFile(rio, std.mem.span(p), .{ .truncate = false }) catch null;
    var listen = false;
    var args = init.args.iterateAllocator(gpa) catch @panic("oom");
    _ = args.skip();
    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--listen=-")) listen = true else if (std.mem.startsWith(u8, a, "--seed="))
            testing.random_seed = std.fmt.parseUnsigned(u32, a["--seed=".len..], 0) catch @panic("bad --seed");
    }
    if (listen) mainServer(init) catch |e| std.debug.panic("test runner: {t}", .{e}) else mainTerminal(init);
}

fn selected() []u32 {
    var out: std.ArrayList(u32) = .empty;
    for (builtin.test_functions, 0..) |t, i|
        if (tier == .all or tiers.of(t.name) == tier) out.append(gpa, @intCast(i)) catch @panic("oom");
    const seed_s = env("ZINC_TEST_SHUFFLE");
    if (seed_s.len > 0) {
        const seed = std.fmt.parseInt(u64, seed_s, 0) catch @panic("bad ZINC_TEST_SHUFFLE");
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        rnd.shuffle(u32, out.items);
    }
    return out.items;
}

fn runOne(init: std.process.Init.Minimal, idx: u32) Status {
    testing.environ = init.environ;
    testing.allocator_instance = .init(std.heap.page_allocator, .{ .canary = 0xc3a701ba, .check_write_after_free = true });
    testing.io_instance = .init(testing.allocator, .{ .argv0 = .init(init.args), .environ = init.environ });
    testing.log_level = .warn;
    log_err_count = 0;
    cur_reason_len = 0;
    cur_gpu = false;
    cur_refused = false;
    var snap = Snap{};
    snapshot(&snap);
    // ZINC_TEST_VERBOSE=1: each name before it runs, so a hang names its test
    if (env("ZINC_TEST_VERBOSE").len > 0) std.debug.print("start {s}\n", .{builtin.test_functions[idx].name});
    var g_hashes: [64]u64 = undefined;
    var g_names: [64][*:0]const u8 = undefined;
    var g_n: usize = 0;
    if (globalsFn()) |gf| {
        var gi: usize = 0;
        while (gi < g_hashes.len) : (gi += 1) {
            var nm: [*:0]const u8 = "";
            var hh: u64 = 0;
            if (!gf(gi, &nm, &hh)) break;
            g_names[g_n] = nm;
            g_hashes[g_n] = hh;
            g_n += 1;
        }
    }
    const t = builtin.test_functions[idx];
    const t0 = now();
    var status: Status = .pass;
    var reason: []const u8 = "";
    if (t.func()) |_| {} else |e| switch (e) {
        error.SkipZigTest => {
            status = .skip;
            reason = cur_reason[0..cur_reason_len];
            if (reason.len == 0 and tier == .unit and cur_gpu) reason = "gpu: hidden in the unit tier";
            if (reason.len == 0 and cur_refused) reason = "gpu: no device, or VRAM short";
        },
        error.GpuOom => if (require_gpu) {
            status = .fail;
        } else {
            status = .skip;
            reason = "gpu: VRAM short mid-test (error.GpuOom)";
        },
        else => {
            if (@errorReturnTrace()) |tr| std.debug.dumpErrorReturnTrace(tr);
            status = .fail;
        },
    }
    // a green ZINC_REQUIRE_GPU=1 run means the GPU parts ran: a refused init fails the test
    if (require_gpu and tier != .unit and (cur_refused or (status == .skip and std.mem.startsWith(u8, reason, "gpu")))) {
        std.debug.print("ZINC_REQUIRE_GPU=1: '{s}' did not get the GPU ({s})\n", .{ t.name, if (reason.len > 0) reason else "init refused" });
        status = .fail;
    }
    const ms = (now() - t0) / std.time.ns_per_ms;
    checkLeaks(&snap, t.name);
    if (globalsFn()) |gf| {
        var gi: usize = 0;
        while (gi < g_n) : (gi += 1) {
            var nm: [*:0]const u8 = "";
            var hh: u64 = 0;
            _ = gf(gi, &nm, &hh);
            if (hh != g_hashes[gi]) {
                std.debug.print("leaked global {s} changed by '{s}'\n", .{ std.mem.span(g_names[gi]), t.name });
                snap.leaked = true;
            }
        }
    }
    testing.io_instance.deinit();
    last_leaks = testing.allocator_instance.deinit();
    if (snap.leaked) status = .fail;
    if (last_leaks != 0 or log_err_count != 0) status = .fail;
    if (report) |f| {
        var b: [1024]u8 = undefined;
        const line = std.fmt.bufPrint(&b, "{t}\t{d}\t{d}\t{s}\t{s}\n", .{ status, ms, @intFromBool(cur_gpu), t.name, reason }) catch "";
        f.writePositionalAll(rio, line, f.length(rio) catch 0) catch {};
    }
    return status;
}

fn now() u64 {
    return @intCast(Io.Timestamp.now(rio, .awake).nanoseconds);
}

fn mainServer(init: std.process.Init.Minimal) !void {
    var in: Io.File.Reader = .initStreaming(.stdin(), rio, &stdin_buffer);
    var out: Io.File.Writer = .initStreaming(.stdout(), rio, &stdout_buffer);
    var server: std.zig.Server = .{ .in = &in.interface, .out = &out.interface };
    try server.serveStringMessage(.zig_version, builtin.zig_version_string);
    const sel = selected();
    while (true) {
        const hdr = try server.receiveMessage();
        switch (hdr.tag) {
            .exit => return std.process.exit(0),
            .query_test_metadata => {
                if (report) |f| f.setLength(rio, 0) catch {};
                var bytes: std.ArrayList(u8) = .empty;
                try bytes.append(gpa, 0);
                const names = try gpa.alloc(u32, sel.len);
                const panics = try gpa.alloc(u32, sel.len);
                for (sel, names, panics) |i, *n, *p| {
                    n.* = @intCast(bytes.items.len);
                    try bytes.appendSlice(gpa, builtin.test_functions[i].name);
                    try bytes.append(gpa, 0);
                    p.* = 0;
                }
                try server.serveTestMetadata(.{ .names = names, .expected_panic_msgs = panics, .string_bytes = bytes.items });
            },
            .run_test => {
                const i = try server.receiveBody_u32();
                try server.serveStringMessage(.test_started, &.{});
                const st = runOne(init, sel[i]);
                const Flags = std.zig.Server.Message.TestResults.Flags;
                try server.serveTestResults(.{ .index = i, .flags = .{
                    .status = switch (st) {
                        .pass => .pass,
                        .fail => .fail,
                        .skip => .skip,
                    },
                    .fuzz = false,
                    .log_err_count = std.math.lossyCast(@FieldType(Flags, "log_err_count"), log_err_count),
                    .leak_count = std.math.lossyCast(@FieldType(Flags, "leak_count"), last_leaks),
                } });
            },
            else => std.debug.panic("test runner: unsupported message {d}", .{@backingInt(hdr.tag)}),
        }
    }
}

// terminal-mode debugging aids (docs/TESTING.md): ZINC_TEST_BAIL=1 stops at the first
// failure, ZINC_TEST_HANG_S=N exits naming a test that runs past N s, ZINC_TEST_FROM=text
// starts at the first test whose name contains it
var running = std.atomic.Value(u32).init(std.math.maxInt(u32));
var running_since = std.atomic.Value(u64).init(0);

fn hangWatch(limit_s: u64) void {
    while (true) {
        rio.sleep(.fromSeconds(1), .awake) catch {};
        const i = running.load(.acquire);
        if (i == std.math.maxInt(u32)) continue;
        if (now() -| running_since.load(.acquire) > limit_s * std.time.ns_per_s) {
            std.debug.print("HANG (> {d} s) {s}\n", .{ limit_s, builtin.test_functions[i].name });
            std.process.exit(4);
        }
    }
}

fn mainTerminal(init: std.process.Init.Minimal) void {
    const bail = env("ZINC_TEST_BAIL").len > 0;
    const from = env("ZINC_TEST_FROM");
    if (std.fmt.parseUnsigned(u64, env("ZINC_TEST_HANG_S"), 10)) |s| {
        if (std.Thread.spawn(.{}, hangWatch, .{s})) |t| t.detach() else |_| {}
    } else |_| {}
    var started = from.len == 0;
    var fails: usize = 0;
    for (selected()) |i| {
        const name = builtin.test_functions[i].name;
        if (!started and std.mem.indexOf(u8, name, from) == null) continue;
        started = true;
        running_since.store(now(), .release);
        running.store(i, .release);
        const st = runOne(init, i);
        running.store(std.math.maxInt(u32), .release);
        if (st != .fail) continue;
        fails += 1;
        std.debug.print("FAIL {s}\n", .{name});
        if (bail) break;
    }
    if (fails != 0) std.process.exit(1);
}

pub fn log(comptime level: std.log.Level, comptime scope: @EnumLiteral(), comptime format: []const u8, args: anytype) void {
    if (@backingInt(level) <= @backingInt(std.log.Level.err)) log_err_count +|= 1;
    if (@backingInt(level) <= @backingInt(testing.log_level))
        std.debug.print("[" ++ @tagName(scope) ++ "] (" ++ @tagName(level) ++ "): " ++ format ++ "\n", args);
}

/// Not a fuzzing build: run the corpus and the empty input, as zig's runner does.
pub fn fuzz(
    context: anytype,
    comptime testOne: fn (context: @TypeOf(context), *testing.Smith) anyerror!void,
    options: testing.FuzzInputOptions,
) anyerror!void {
    if (builtin.fuzz) @compileError("fuzzing needs zig's own test runner");
    for (options.corpus) |input| {
        var s: testing.Smith = .{ .in = input };
        try testOne(context, &s);
    }
    var s: testing.Smith = .{ .in = "" };
    try testOne(context, &s);
}
