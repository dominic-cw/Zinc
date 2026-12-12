//! What differs between Linux and macOS, kept in one place. Linux-only hints (THP, PAGEOUT)
//! are no-ops elsewhere; clocks go through libc so both work.
const std = @import("std");
const vmem = @import("vmem.zig");
const libc = @import("pc.zig").c;
const builtin = @import("builtin");

pub const linux = builtin.os.tag == .linux;
pub const darwin = builtin.os.tag.isDarwin();
pub const windows = builtin.os.tag == .windows;

fn ns(clock: libc.clockid_t) u64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(clock, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Monotonic nanoseconds.
pub fn monoNs() u64 {
    return ns(.MONOTONIC);
}

/// Wall-clock nanoseconds since the epoch.
pub fn realNs() u64 {
    return ns(.REALTIME);
}

/// madvise with a Linux-only advice by name ("HUGEPAGE", "NOHUGEPAGE", ...); else nothing.
pub fn adviseLinux(p: [*]align(std.heap.page_size_min) u8, len: usize, comptime advice: []const u8) void {
    if (!linux) return;
    vmem.madvise(p, len, @field(vmem.MADV, advice)) catch {};
}

pub const MacMem = extern struct {
    total: u64,
    avail: u64,
    swap_total: u64,
    swap_used: u64,
    swapins: u64,
    swapouts: u64,
    pageins: u64,
    page_size: u64,
    pressure: c_int,
};
extern "c" fn zinc_mac_mem(out: *MacMem) bool;
extern "c" fn zinc_sysctl_str(name: [*:0]const u8, out: [*]u8, cap: usize) bool;
extern "c" fn zinc_sysctl_int(name: [*:0]const u8) c_longlong;

/// macOS memory (sysctl, host_statistics64) or Windows' (GlobalMemoryStatusEx); null on Linux.
pub fn macMem() ?MacMem {
    if (builtin.os.tag == .windows) {
        var m: MacMem = undefined;
        return if (@import("win_mem.zig").status(&m)) m else null;
    }
    if (!darwin) return null;
    var m: MacMem = undefined;
    return if (zinc_mac_mem(&m)) m else null;
}

/// A TCP socket with CLOEXEC: std.c.SOCK.CLOEXEC is Linux's (on macOS it is a std.posix
/// shim that raw socket() rejects), so elsewhere fcntl sets it.
pub fn tcpSocket() libc.fd_t {
    if (windows) return libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
    if (linux) return std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM | std.c.SOCK.CLOEXEC, 0);
    const s = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (s >= 0) _ = std.c.fcntl(s, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
    return s;
}

/// This executable's path, NUL-terminated in buf (/proc/self/exe on Linux, which a restart
/// can exec even after an update; _NSGetExecutablePath on macOS), or null.
pub fn selfExe(buf: []u8) ?[:0]const u8 {
    if (windows) {
        if (libc.readlink("/proc/self/exe", buf.ptr, buf.len - 1) <= 0) return null;
        const n = std.mem.indexOfScalar(u8, buf, 0) orelse buf.len;
        return buf[0..n :0];
    }
    if (darwin) {
        var n: u32 = @intCast(buf.len);
        if (std.c._NSGetExecutablePath(buf.ptr, &n) != 0) return null;
        const len = std.mem.indexOfScalar(u8, buf, 0) orelse return null;
        return buf[0..len :0];
    }
    const n = std.c.readlink("/proc/self/exe", buf.ptr, buf.len - 1);
    if (n <= 0) return null;
    buf[@intCast(n)] = 0;
    return buf[0..@intCast(n) :0];
}

extern "c" fn _NSGetArgc() *c_int;
extern "c" fn _NSGetArgv() *[*][*:0]u8;

/// Our argv, NUL-separated as /proc/self/cmdline has it; null if it does not fit.
pub fn cmdline(buf: []u8) ?[]const u8 {
    if (windows) { // no /proc/self/cmdline: the caller's buf "zn" is never consulted; null
        return null;
    }
    if (!darwin) {
        const fd = std.c.open("/proc/self/cmdline", .{ .ACCMODE = .RDONLY });
        if (fd < 0) return null;
        defer _ = std.c.close(fd);
        const n = std.c.read(fd, buf.ptr, buf.len);
        return if (n <= 0 or n == buf.len) null else buf[0..@intCast(n)];
    }
    var at: usize = 0;
    for (_NSGetArgv().*[0..@intCast(_NSGetArgc().*)]) |arg| {
        const s = std.mem.span(arg);
        if (at + s.len + 1 > buf.len) return null;
        @memcpy(buf[at..][0..s.len], s);
        buf[at + s.len] = 0;
        at += s.len + 1;
    }
    return buf[0..at];
}

extern "c" fn zinc_mac_proc_args(pid: c_int, out: [*]u8, cap: usize) c_long;

/// macOS: pid's argv NUL-separated, as /proc/PID/cmdline (null: gone, a zombie, not ours).
pub fn procArgs(pid: libc.pid_t, buf: []u8) ?[]const u8 {
    if (!darwin) return null;
    const n = zinc_mac_proc_args(pid, buf.ptr, buf.len);
    return if (n <= 0) null else buf[0..@intCast(n)];
}

extern "c" fn zinc_mac_cpu_ticks(busy: [*]u64, total: [*]u64, cap: c_int) c_int;
extern "c" fn zinc_mac_rss() u64;

/// macOS per-CPU busy and total ticks, [0] the sum (/proc/stat's layout); 0 elsewhere.
pub fn macCpuTicks(busy: []u64, total: []u64) usize {
    if (!darwin) return 0;
    return @intCast(@max(0, zinc_mac_cpu_ticks(busy.ptr, total.ptr, @intCast(@min(busy.len, total.len)))));
}

/// This process's resident bytes on macOS; null elsewhere.
pub fn macRss() ?u64 {
    return if (darwin) zinc_mac_rss() else null;
}

extern "c" fn zinc_mac_procs(pid: [*]c_int, rss: [*]u64, name: [*][32]u8, cap: c_int) c_int;

/// macOS: the processes we may inspect (pid, resident bytes, NUL-padded name); 0 elsewhere.
pub fn macProcs(pid: []c_int, rss: []u64, name: [][32]u8) usize {
    if (!darwin) return 0;
    return @intCast(@max(0, zinc_mac_procs(pid.ptr, rss.ptr, name.ptr, @intCast(@min(pid.len, rss.len, name.len)))));
}

/// A sysctl string ("machdep.cpu.brand_string"), or null.
pub fn sysctlStr(name: [*:0]const u8, buf: []u8) ?[]const u8 {
    if (!zinc_sysctl_str(name, buf.ptr, buf.len)) return null;
    return std.mem.sliceTo(buf, 0);
}

/// A sysctl integer ("hw.perflevel0.physicalcpu"), or null.
pub fn sysctlInt(name: [*:0]const u8) ?i64 {
    const v = zinc_sysctl_int(name);
    return if (v < 0) null else v;
}

/// Worker threads by default: one a core (CPUs / 2 with SMT, all CPUs without it); on Apple
/// chips the performance cores only, as a barrier waits for the slowest thread.
pub fn defaultThreads() usize {
    if (darwin) if (sysctlInt("hw.perflevel0.physicalcpu")) |p| return @intCast(@max(1, p));
    const n = std.Thread.getCpuCount() catch 2;
    return @max(1, if (linux and !smtActive()) n else n / 2);
}

/// Linux: whether SMT siblings run (/sys/devices/system/cpu/smt/active). A 4-core/4-thread
/// CPU reports 0 and must not lose half its cores. Unknown (old kernel): assume SMT.
fn smtActive() bool {
    if (!linux) return true;
    const fd = std.c.open("/sys/devices/system/cpu/smt/active", .{ .ACCMODE = .RDONLY });
    if (fd < 0) return true;
    defer _ = std.c.close(fd);
    var b: [8]u8 = undefined;
    const n = std.c.read(fd, &b, b.len);
    return smtFromText(if (n > 0) b[0..@intCast(n)] else "");
}

fn smtFromText(t: []const u8) bool {
    return !(t.len > 0 and t[0] == '0');
}

test "SMT off halves nothing; on or unknown halves" {
    try std.testing.expect(!smtFromText("0\n"));
    try std.testing.expect(smtFromText("1\n"));
    try std.testing.expect(smtFromText(""));
}

extern "c" fn zinc_free_bytes(path: [*:0]const u8) u64;

/// Free bytes for unprivileged users on the file system holding `path` (0 if unknown).
pub fn freeBytes(path: [*:0]const u8) u64 {
    return zinc_free_bytes(path);
}

test "the clocks move forward" {
    const a = monoNs();
    const b = monoNs();
    try std.testing.expect(b >= a and a > 0);
    try std.testing.expect(realNs() > 1_600_000_000 * std.time.ns_per_s);
    try std.testing.expect(freeBytes(".") > 0);
}

test "our executable and argv, as a restart re-execs them" {
    var b: [std.fs.max_path_bytes]u8 = undefined;
    const exe = selfExe(&b).?;
    try std.testing.expect(std.fs.path.isAbsolute(exe));
    var c: [64 << 10]u8 = undefined;
    if (windows) return std.testing.expect(cmdline(&c) == null); // no /proc/self/cmdline
    const cmd = cmdline(&c).?;
    try std.testing.expect(cmd.len > 0 and cmd[cmd.len - 1] == 0);
}

test "procArgs reads our own argv on macOS" {
    if (!darwin) return error.SkipZigTest;
    var b: [4096]u8 = undefined;
    const got = procArgs(std.c.getpid(), &b).?;
    var c: [64 << 10]u8 = undefined;
    const want = cmdline(&c).?;
    try std.testing.expectEqualStrings(want[0..@min(want.len, got.len)], got);
}
