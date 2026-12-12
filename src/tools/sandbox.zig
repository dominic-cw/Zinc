//! run_code: Python or bash in a bubblewrap sandbox. No network, no host files but /usr and a
//! read-write workspace at /work; per-process limits via prlimit, totals via a transient
//! systemd user scope (when there is a user manager), a seccomp filter (seccomp.zig), a
//! workspace quota, and a wall clock that kills the whole pid namespace.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const ws = @import("sandbox_files.zig");
const seccomp = @import("seccomp.zig");
const linux = std.os.linux;
const win = @import("builtin").os.tag == .windows;

pub const File = ws.File;
pub const workspaceDir = ws.workspaceDir;

pub const Limits = struct {
    cpu_s: u32 = 30,
    wall_ms: u32 = 60_000,
    mem_bytes: u64 = 2 << 30, // RLIMIT_AS
    file_bytes: u64 = 64 << 20, // RLIMIT_FSIZE
    procs: u32 = 64,
    tmp_bytes: u64 = 64 << 20, // /tmp and /dev/shm tmpfs each
    output_bytes: usize = 256 << 10, // per stream
    files_bytes: usize = 16 << 20, // all reported files together
    // all processes of one run together (the user scope; prlimit-only without one)
    scope_mem_bytes: u64 = 4 << 30, // MemoryMax, no swap
    scope_tasks: u32 = 128, // TasksMax
    scope_cpu_pct: u32 = 400, // CPUQuota
    /// The workspace's size: past it a run gets no writes (RLIMIT_FSIZE 0) until files go.
    quota_bytes: u64 = 1 << 30,
};

pub const Language = enum { python, bash };

pub const Options = struct {
    workspace: []const u8,
    language: Language,
    code: []const u8,
    limits: Limits = .{},
    /// Stdout as it arrives (streaming prefill): the tool result's bulk.
    emit: ?@import("tool.zig").Ctx.Emit = null,
};

pub const Result = struct {
    stdout: []u8,
    stderr: []u8,
    /// The command's exit code; 128+N when killed by signal N.
    exit_code: i32,
    files: []File,
    ms: u64,
    /// The wall clock or the CPU limit ran out.
    timed_out: bool,
    /// A heuristic: killed by SIGKILL/SEGV/ABRT/BUS, or an allocation failure on stderr.
    killed_oom: bool,
    /// stdout or stderr was cut at `output_bytes`.
    truncated: bool,
    /// The workspace is at its quota: this run could not write (or filled it).
    quota_full: bool = false,
    /// The run had a user scope (total memory/task/CPU limits).
    scoped: bool = false,

    pub fn deinit(r: *Result, a: std.mem.Allocator) void {
        a.free(r.stdout);
        a.free(r.stderr);
        ws.freeFiles(a, r.files);
    }
};

pub const missing_hint = if (win) win_hint else "run_code needs bubblewrap (bwrap) and prlimit: install the bubblewrap package; `zn doctor` checks it";

/// Windows has no bwrap/seccomp here, and a Job Object alone confines no files or network:
/// run_code stays off rather than run unsandboxed (docs/34-windows.md).
fn noSandbox() anyerror {
    return error.BwrapMissing;
}
const win_hint = "run_code is off on Windows: there is no sandbox for it yet (see docs/34-windows.md)";

/// The absolute path of `name` on PATH, or null.
pub fn which(a: std.mem.Allocator, io: std.Io, name: []const u8) ?[]u8 {
    const path = std.mem.span(libc.getenv("PATH") orelse "/usr/bin:/bin");
    var it = std.mem.tokenizeScalar(u8, path, ':');
    while (it.next()) |d| {
        const p = std.fs.path.join(a, &.{ d, name }) catch return null;
        if (std.Io.Dir.cwd().access(io, p, .{ .execute = true })) |_| return p else |_| a.free(p);
    }
    return null;
}

/// Null when sandboxing works here, else why not (for `zn doctor` and test skips).
pub fn check(a: std.mem.Allocator, io: std.Io) ?[]const u8 {
    if (win) return "no sandbox on Windows";
    var tmp_buf: [64]u8 = undefined;
    var rnd: [8]u8 = undefined;
    io.random(&rnd);
    const dir = std.fmt.bufPrint(&tmp_buf, "/tmp/zinc-sbx-{x}", .{rnd}) catch unreachable;
    std.Io.Dir.cwd().createDir(io, dir, if (win) .default_dir else .fromMode(0o700)) catch return "cannot create a temp workspace";
    defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};
    var r = run(a, io, .{ .workspace = dir, .language = .bash, .code = "true", .limits = .{ .wall_ms = 10_000 } }) catch |e| return switch (e) {
        error.BwrapMissing => "bwrap or prlimit not found",
        else => "bwrap failed to start",
    };
    defer r.deinit(a);
    return if (r.exit_code == 0) null else "bwrap cannot create namespaces (user namespaces disabled?)";
}

fn now(io: std.Io) i64 {
    return @intCast(@divTrunc(std.Io.Clock.awake.now(io).nanoseconds, std.time.ns_per_ms));
}

pub fn run(a: std.mem.Allocator, io: std.Io, o: Options) !Result {
    if (win) return noSandbox(); // missing_hint says why
    const t0 = now(io);
    const bwrap = which(a, io, "bwrap") orelse return error.BwrapMissing;
    defer a.free(bwrap);
    const prlimit = which(a, io, "prlimit") orelse return error.BwrapMissing;
    defer a.free(prlimit);

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    const work = try std.Io.Dir.cwd().realPathFileAlloc(io, o.workspace, ar);
    var cut = false;
    const before = try ws.snapshotCut(ar, io, work, &cut);
    const used = ws.usage(before, cut);
    var opts = o;
    // writes only up to the quota (per file; the size is checked again after the run)
    opts.limits.file_bytes = @min(o.limits.file_bytes, o.limits.quota_bytes -| used);

    // The script: a private host temp file, bound read-only outside /work.
    var rnd: [8]u8 = undefined;
    io.random(&rnd);
    const tmpdir = std.mem.span(libc.getenv("TMPDIR") orelse "/tmp");
    const code_path = try std.fmt.allocPrint(ar, "{s}/zinc-code-{x}", .{ tmpdir, rnd });
    {
        const f = try std.Io.Dir.cwd().createFile(io, code_path, .{ .exclusive = true, .permissions = if (win) .default_file else .fromMode(0o600) });
        defer f.close(io);
        try f.writeStreamingAll(io, o.code);
    }
    defer std.Io.Dir.cwd().deleteFile(io, code_path) catch {};

    const filter = try seccomp.memfd(ar);
    defer if (filter >= 0) {
        _ = libc.close(filter);
    };
    const scope = scoped(a, io);
    var argv: std.ArrayList([]const u8) = .empty;
    if (scope) try argv.appendSlice(ar, try scopeArgv(ar, io, opts.limits));
    try argv.appendSlice(ar, try buildArgv(ar, bwrap, prlimit, work, code_path, filter, opts));
    // bwrap is pid 1 inside, and its /proc/1/environ is readable: give it nothing of ours
    // (systemd-run gets the user bus, then `env -i` clears it).
    var env = std.process.Environ.Map.init(ar);
    try env.put("PATH", "/usr/bin:/bin");
    if (scope) for ([_][]const u8{ "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS" }) |k|
        if (libc.getenv(try ar.dupeSentinel(u8, k, 0))) |v| try env.put(k, std.mem.span(v));
    // the filter memfd is CLOEXEC; only bwrap gets it
    const pass: []const std.Io.File = if (filter >= 0) &.{.{ .handle = filter, .flags = .{ .nonblocking = false } }} else &.{};
    var child = try std.process.spawn(io, .{ .argv = argv.items, .environ_map = &env, .stdin = .ignore, .stdout = .pipe, .stderr = .pipe, .inherit_files = pass });
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var err: std.ArrayList(u8) = .empty;
    errdefer err.deinit(a);
    var truncated = false;
    var quota_hit = false;
    const timed_out = pump(a, io, &child, &out, &err, &truncated, t0 + o.limits.wall_ms, o.limits.output_bytes, work, o.limits.quota_bytes, used, &quota_hit, o.emit) catch |e| {
        child.kill(io);
        return e;
    };
    var code: i32 = 128 + 9;
    if (timed_out) child.kill(io) else switch (try child.wait(io)) {
        .exited => |c| code = c,
        .signal => |s| code = 128 + @as(i32, @intCast(@backingInt(s))),
        else => {},
    }
    const sig: i32 = if (code > 128) code - 128 else 0;
    const xcpu = sig == @backingInt(std.posix.SIG.XCPU);
    const oom = !timed_out and !xcpu and (sig == 9 or sig == 11 or sig == 6 or sig == 7 or
        (code != 0 and (std.mem.indexOf(u8, err.items, "MemoryError") != null or
            std.mem.indexOf(u8, err.items, "Cannot allocate memory") != null or
            std.mem.indexOf(u8, err.items, "out of memory") != null)));
    const files = try ws.changed(a, io, work, before, o.limits.files_bytes);
    var after_arena = std.heap.ArenaAllocator.init(a);
    defer after_arena.deinit();
    const after = try ws.snapshotCut(after_arena.allocator(), io, work, &cut);
    const full = used >= o.limits.quota_bytes or ws.usage(after, cut) >= o.limits.quota_bytes;
    return .{
        .stdout = try out.toOwnedSlice(a),
        .stderr = try err.toOwnedSlice(a),
        .exit_code = code,
        .files = files,
        .ms = @intCast(now(io) - t0),
        .timed_out = timed_out or xcpu,
        .killed_oom = oom,
        .truncated = truncated,
        .quota_full = quota_hit or full,
        .scoped = scope,
    };
}

var scope_state: std.atomic.Value(u8) = .init(0); // 0 unknown, 1 yes, 2 no

/// Whether `systemd-run --user --scope` works here (probed once, with the real properties).
pub fn scoped(a: std.mem.Allocator, io: std.Io) bool {
    switch (scope_state.load(.acquire)) {
        1 => return true,
        2 => return false,
        else => {},
    }
    const yes = probeScope(a, io);
    scope_state.store(if (yes) 1 else 2, .release);
    return yes;
}

fn probeScope(a: std.mem.Allocator, io: std.Io) bool {
    if (libc.getenv("XDG_RUNTIME_DIR") == null) return false;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    var argv: std.ArrayList([]const u8) = .empty;
    argv.appendSlice(ar, scopeArgv(ar, io, .{}) catch return false) catch return false;
    argv.append(ar, "true") catch return false;
    const r = std.process.run(ar, io, .{ .argv = argv.items }) catch return false;
    return r.term == .exited and r.term.exited == 0;
}

/// `systemd-run --user --scope ... -- env -i PATH=...`: the run's totals (a warm
/// shell's scope leader is bwrap itself: see warm.zig's scopeArgv).
pub fn scopeArgv(ar: std.mem.Allocator, io: std.Io, L: Limits) ![]const []const u8 {
    const base = try scopeBase(ar, io, L);
    const env = which(ar, io, "env") orelse return error.NoSystemdRun;
    return ar.dupe([]const u8, &.{ base[0], base[1], base[2], base[3], base[4], "-p", base[6], "-p", base[8], "-p", base[10], "-p", base[12], "--", env, "-i", "PATH=/usr/bin:/bin" });
}

/// `systemd-run --user --scope --quiet --collect -p MemoryMax=.. -p MemorySwapMax=0
/// -p TasksMax=.. -p CPUQuota=..%`: scope prefix without a leader command.
pub fn scopeBase(ar: std.mem.Allocator, io: std.Io, L: Limits) ![]const []const u8 {
    const run_ = which(ar, io, "systemd-run") orelse return error.NoSystemdRun;
    return ar.dupe([]const u8, &.{
        run_,                                                         "--user",                                                          "--scope",                                                       "--quiet",         "--collect",
        "-p",                                                         try std.fmt.allocPrint(ar, "MemoryMax={d}", .{L.scope_mem_bytes}), "-p",                                                            "MemorySwapMax=0", "-p",
        try std.fmt.allocPrint(ar, "TasksMax={d}", .{L.scope_tasks}), "-p",                                                              try std.fmt.allocPrint(ar, "CPUQuota={d}%", .{L.scope_cpu_pct}),
    });
}

fn buildArgv(ar: std.mem.Allocator, bwrap: []const u8, prlimit: []const u8, work: []const u8, code_path: []const u8, filter: i32, o: Options) ![]const []const u8 {
    const script = if (o.language == .python) "/code/main.py" else "/code/main.sh";
    var list: std.ArrayList([]const u8) = .empty;
    try list.appendSlice(ar, try bwrapArgv(ar, bwrap, work, if (filter >= 0) filter else -1, o.limits, .{ .host = code_path, .guest = script }));
    const L = o.limits;
    try list.appendSlice(ar, &.{
        prlimit, try std.fmt.allocPrint(ar, "--cpu={d}:{d}", .{ L.cpu_s, L.cpu_s + 1 }), try std.fmt.allocPrint(ar, "--as={d}", .{L.mem_bytes}), try std.fmt.allocPrint(ar, "--fsize={d}", .{L.file_bytes}), try std.fmt.allocPrint(ar, "--nproc={d}", .{L.procs}), "--core=0", "--nofile=1024", "--", if (o.language == .python) "python3" else "bash", script,
    });
    return list.items;
}

/// util-linux's choom, if installed.
fn choomPath() ?[]const u8 {
    if (win) return null;
    for ([_][:0]const u8{ "/usr/bin/choom", "/bin/choom" }) |p| if (libc.access(p, libc.X_OK) == 0) return p;
    return null;
}

test "sandbox runs ask the OOM killer to pick them first (when choom exists)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const v = try bwrapArgv(arena.allocator(), "/usr/bin/bwrap", "/tmp/w", -1, .{}, null);
    if (choomPath()) |c| {
        try std.testing.expectEqualStrings(c, v[0]);
        try std.testing.expectEqualStrings("1000", v[2]);
        try std.testing.expectEqualStrings("/usr/bin/bwrap", v[4]);
    } else try std.testing.expectEqualStrings("/usr/bin/bwrap", v[0]);
}

/// A read-only guest script bound into the sandbox (one-shot runs; warm.zig reads stdin).
pub const ScriptBind = struct { host: []const u8, guest: []const u8 };

/// The bwrap half shared by one-shot runs and warm shells (warm.zig): namespaces, binds,
/// env. `script` null: no script bind (a persistent interpreter reads its stdin).
pub fn bwrapArgv(ar: std.mem.Allocator, bwrap: []const u8, work: []const u8, filter: i32, L: Limits, script: ?ScriptBind) ![]const []const u8 {
    var v: std.ArrayList([]const u8) = .empty;
    // If the whole box runs out of memory, the kernel must pick the tool run, not zn: zn holds
    // most of a 16 GiB box. choom (util-linux) raises the score with no privilege, then execs.
    if (choomPath()) |c| try v.appendSlice(ar, &.{ c, "-n", "1000", "--" });
    try v.appendSlice(ar, &.{ bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--hostname", "zinc", "--ro-bind", "/usr", "/usr" });
    if (filter >= 0) try v.appendSlice(ar, &.{ "--seccomp", try std.fmt.allocPrint(ar, "{d}", .{filter}) });
    // /bin, /lib... are symlinks into /usr on merged systems, real dirs elsewhere.
    for ([_][]const u8{ "/bin", "/sbin", "/lib", "/lib64", "/lib32" }) |p| {
        var buf: [256]u8 = undefined;
        const n = libc.readlink(try ar.dupeSentinel(u8, p, 0), &buf, buf.len);
        if (n > 0) {
            try v.appendSlice(ar, &.{ "--symlink", try ar.dupe(u8, buf[0..@intCast(n)]), p });
        } else try v.appendSlice(ar, &.{ "--ro-bind-try", p, p });
    }
    for ([_][]const u8{ "/etc/ld.so.cache", "/etc/localtime", "/etc/alternatives" }) |p|
        try v.appendSlice(ar, &.{ "--ro-bind-try", p, p });
    const tmp = try std.fmt.allocPrint(ar, "{d}", .{L.tmp_bytes});
    try v.appendSlice(ar, &.{ "--proc", "/proc", "--dev", "/dev", "--size", tmp, "--tmpfs", "/dev/shm", "--size", tmp, "--tmpfs", "/tmp", "--bind", work, "/work" });
    if (script) |s| try v.appendSlice(ar, &.{ "--ro-bind", s.host, s.guest });
    try v.appendSlice(ar, &.{
        "--remount-ro", "/dev", "--remount-ro", "/", "--chdir", "/work", "--clearenv", "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin", "--setenv", "HOME", "/tmp", "--setenv", "LANG", "C.UTF-8", "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--setenv", "MPLBACKEND", "Agg", "--",
    });
    return v.items;
}

/// Reads both pipes until EOF and exit, capped, discarding the rest. True on the deadline.
/// Re-measures the workspace every 50 ms; past quota AND grown since the run started, kills the child
/// (quota_hit). A run that starts over quota already has RLIMIT_FSIZE 0 (no writes), so it may still
/// delete: killing it at the first check made deleting racy (2026-12-09 flake).
fn pump(a: std.mem.Allocator, io: std.Io, child: *std.process.Child, out: *std.ArrayList(u8), err: *std.ArrayList(u8), truncated: *bool, deadline: i64, cap: usize, work: []const u8, quota: u64, start_used: u64, quota_hit: *bool, emit: ?@import("tool.zig").Ctx.Emit) !bool {
    if (win) return true; // no pidfd, no poll on pipes; the sandbox never runs here
    const pid = @as(libc.pid_t, @intCast(child.id.?));
    const rc = linux.pidfd_open(pid, 0);
    const pidfd: i32 = if (linux.errno(rc) == .SUCCESS) @intCast(rc) else -1;
    defer if (pidfd >= 0) {
        _ = libc.close(pidfd);
    };
    var fds = [3]libc.pollfd{
        .{ .fd = child.stdout.?.handle, .events = linux.POLL.IN, .revents = 0 },
        .{ .fd = child.stderr.?.handle, .events = linux.POLL.IN, .revents = 0 },
        .{ .fd = pidfd, .events = linux.POLL.IN, .revents = 0 },
    };
    var exited = pidfd < 0;
    var buf: [65536]u8 = undefined;
    var next_check: i64 = now(io);
    while (fds[0].fd >= 0 or fds[1].fd >= 0 or !exited) {
        const left = deadline - now(io);
        if (left <= 0) return true;
        if (libc.poll(&fds, fds.len, @intCast(@min(left, 50))) < 0) continue;
        // quota enforcement mid-run: walk the workspace without failing the pump on errors
        if (now(io) >= next_check) {
            next_check = now(io) + 50;
            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            var c2 = false;
            const snap = ws.snapshotCut(arena.allocator(), io, work, &c2) catch null;
            // a cut walk counts as full, per usage()
            if (snap) |s| {
                const u = ws.usage(s, c2);
                if (u >= quota and u > start_used) {
                    quota_hit.* = true;
                    return true;
                }
            }
        }
        for (fds[0..2], [2]*std.ArrayList(u8){ out, err }, 0..) |*p, list, idx| {
            if (p.fd < 0 or p.revents == 0) continue;
            const n = libc.read(p.fd, &buf, buf.len);
            if (n <= 0) {
                p.fd = -1;
                continue;
            }
            if (idx == 0) if (emit) |e| e.put(buf[0..@intCast(n)]); // stdout as it lands
            const room = cap - @min(cap, list.items.len);
            const k = @min(room, @as(usize, @intCast(n)));
            try list.appendSlice(a, buf[0..k]);
            if (k < n) truncated.* = true;
        }
        if (fds[2].revents != 0) {
            exited = true;
            fds[2].fd = -1;
        }
    }
    return false;
}

test {
    _ = @import("sandbox_test.zig");
    _ = @import("seccomp.zig");
}
