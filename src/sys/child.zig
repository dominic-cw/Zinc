//! `zn` processes another `zn` starts (eval --local's serve, the e2e tests' servers) die
//! with it, even when it is SIGKILLed: the parent passes ZINC_PARENT_PID, the child asks
//! for SIGTERM at its parent's death (Linux PR_SET_PDEATHSIG; elsewhere nothing).
const std = @import("std");
const libc = @import("pc.zig").c;
const linux = @import("builtin").os.tag == .linux;

pub const key = "ZINC_PARENT_PID";

extern "c" fn pause() c_int;

/// First thing in main: SIGTERM (a graceful stop) when the parent dies; exit at once if it
/// is gone already.
pub fn dieWithParent() void {
    if (!linux) return;
    var b: [16]u8 = undefined;
    const v = take(@import("pc.zig").c.environ, key, &b) orelse return; // not for our children: we are their parent
    arm(std.fmt.parseInt(libc.pid_t, v, 10) catch return);
}

/// `name`'s value in `env` (copied to `buf`), emptied in place. Not unsetenv: that shifts
/// the array, which Zig's spawn reads with its length at startup (an assert, or in
/// ReleaseFast an unset pointer in the child's environment).
fn take(env: [*:null]?[*:0]u8, name: []const u8, buf: []u8) ?[]const u8 {
    var i: usize = 0;
    while (env[i]) |e| : (i += 1) {
        const kv = std.mem.span(e);
        if (kv.len <= name.len or kv[name.len] != '=' or !std.mem.eql(u8, kv[0..name.len], name)) continue;
        const v = kv[name.len + 1 ..];
        if (v.len == 0 or v.len > buf.len) return null;
        @memcpy(buf[0..v.len], v);
        v[0] = 0;
        return buf[0..v.len];
    }
    return null;
}

/// SIGTERM when `parent` dies (a forked child calls it with getppid()).
pub fn arm(parent: libc.pid_t) void {
    if (!linux) return;
    _ = std.os.linux.prctl(@backingInt(std.os.linux.PR.SET_PDEATHSIG), @backingInt(std.os.linux.SIG.TERM), 0, 0, 0);
    if (std.c.getppid() != parent) std.c._exit(1);
}

/// This process's environment with ZINC_PARENT_PID set to us, for spawning a `zn` child.
pub fn environ(a: std.mem.Allocator) !std.process.Environ.Map {
    var m = std.process.Environ.Map.init(a);
    var i: usize = 0;
    while (@import("pc.zig").c.environ[i]) |e| : (i += 1) {
        const kv = std.mem.span(e);
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
        try m.put(kv[0..eq], kv[eq + 1 ..]);
    }
    try mark(&m);
    return m;
}

/// Set ZINC_PARENT_PID in a child's environment.
pub fn mark(m: *std.process.Environ.Map) !void {
    var b: [16]u8 = undefined;
    try m.put(key, try std.fmt.bufPrint(&b, "{d}", .{@import("pc.zig").c.getpid()}));
}

test "the parent's pid leaves the environment without shifting it" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no POSIX environ block
    const a = std.testing.allocator;
    const strs = [_][:0]u8{ try a.dupeSentinel(u8, "A=1", 0), try a.dupeSentinel(u8, key ++ "=4242", 0), try a.dupeSentinel(u8, "B=2", 0) };
    defer for (strs) |s| a.free(s);
    var env: [3:null]?[*:0]u8 = .{ strs[0].ptr, strs[1].ptr, strs[2].ptr };
    var b: [16]u8 = undefined;
    try std.testing.expectEqualStrings("4242", take(&env, key, &b).?);
    try std.testing.expect(take(&env, key, &b) == null); // emptied: our children do not inherit it
    // a spawn copies the startup array by its startup length: still whole (unsetenv: an assert)
    const block: std.process.Environ = .{ .block = .{ .slice = @ptrCast(env[0..3 :null]) } };
    const copy = try block.createPosixBlock(a, .{});
    defer copy.deinit(a);
    try std.testing.expectEqual(@as(usize, 3), copy.slice.len);
    try std.testing.expectEqualStrings(key ++ "=", std.mem.span(copy.slice[1].?));
}

test "a child marked with our pid dies when we are killed" {
    if (!linux) return error.SkipZigTest;
    // a child forks a grandchild that arms it against the child; we kill the child
    var p: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, std.c.pipe(&p));
    const mid = std.c.fork();
    if (mid == 0) {
        const g = std.c.fork();
        if (g == 0) {
            arm(std.c.getppid());
            _ = std.c.write(p[1], "r", 1);
            while (true) _ = pause();
        }
        while (true) _ = pause();
    }
    _ = std.c.close(p[1]);
    var b: [1]u8 = undefined;
    try std.testing.expectEqual(1, std.c.read(p[0], &b, 1)); // the grandchild armed it
    _ = std.c.kill(mid, .KILL);
    _ = std.c.waitpid(mid, null, 0);
    // the grandchild's SIGTERM closes the pipe's last write end: EOF within 30 s
    var pf = [_]std.c.pollfd{.{ .fd = p[0], .events = std.c.POLL.IN, .revents = 0 }};
    try std.testing.expectEqual(1, std.c.poll(&pf, 1, 30_000));
    try std.testing.expectEqual(0, std.c.read(p[0], &b, 1));
    _ = std.c.close(p[0]);
}
