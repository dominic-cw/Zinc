//! zn doctor's GPU probes. On Linux each driver is asked in a child `zn`, so one that never
//! answers a new context (a stuck nvidia_uvm) cannot hang the report: at the deadline the
//! child is SIGKILLed and left, never waited on (a thread stuck in the driver may not die).
//! Elsewhere the drivers are asked in this process, as before.
const std = @import("std");
const builtin = @import("builtin");
const libc = @import("../sys/pc.zig").c;
const preflight = @import("../preflight.zig");
const watch = @import("../gpu/init_watch.zig");
const monoNs = @import("../sys/os.zig").monoNs;
const linux = builtin.os.tag == .linux;

pub const Kind = enum { cuda, vulkan };

/// A child's answer: raw bytes (the same binary reads them).
pub const Probe = extern struct {
    magic: u32 = magic,
    cuda: preflight.CudaProbe = std.mem.zeroes(preflight.CudaProbe),
    vk: bool = false, // a Vulkan device with memory info
    vk_info: bool = false,
    vk_int8: bool = false,
    vk_free: u64 = 0,
    vk_total: u64 = 0,
    vk_desc: [640]u8 = @splat(0),
    vk_count: c_int = 0,
    vk_devs: [16]VkDev = @splat(.{}),

    pub const VkDev = extern struct {
        name: [128]u8 = @splat(0),
        vram_total: u64 = 0,
        vram_free: u64 = 0,
        cc_major: c_int = 0,
        cc_minor: c_int = 0,
        rank: c_int = 0,
        usable: bool = false,
    };
};
const magic: u32 = 0x5a475055;

pub const Answer = union(enum) { ok: Probe, timeout: u32, failed };

/// One driver, asked in this process.
pub fn ask(kind: Kind) Probe {
    var p: Probe = .{};
    switch (kind) {
        .cuda => preflight.probeCuda(&p.cuda, false),
        .vulkan => if (comptime !builtin.os.tag.isDarwin()) {
            const V = @import("../gpu/vulkan.zig").Backend;
            const n = V.deviceCount();
            p.vk_count = n;
            var i: c_int = 0;
            while (i < n and i < 16) : (i += 1) {
                const d = V.deviceInfo(i) orelse continue;
                var e: Probe.VkDev = .{ .vram_total = d.vram_total, .vram_free = d.vram_free, .cc_major = d.cc_major, .cc_minor = d.cc_minor, .rank = d.rank, .usable = d.usable };
                @memcpy(&e.name, &d.name);
                p.vk_devs[@intCast(i)] = e;
            }
            if (!V.init(0)) return p;
            const m = V.memInfo() orelse return p;
            p.vk = true;
            p.vk_free = m.free;
            p.vk_total = m.total;
            _ = V.describe(&p.vk_desc);
            if (V.info()) |d| {
                p.vk_info = true;
                p.vk_int8 = d.has_int8_dot;
            }
        },
    }
    return p;
}

/// `zn __gpu-probe cuda|vulkan`: ask, the answer on stdout.
pub fn child(arg: []const u8) u8 {
    const kind = std.meta.stringToEnum(Kind, arg) orelse return 2;
    const p = ask(kind);
    const b = std.mem.asBytes(&p);
    var off: usize = 0;
    while (off < b.len) {
        const n = libc.write(1, b[off..].ptr, b.len - off);
        if (n <= 0) return 1;
        off += @intCast(n);
    }
    return 0;
}

pub const Pending = struct {
    pid: c_int = -1,
    fd: c_int = -1,
    here: ?Probe = null,

    /// The child, started (Linux); elsewhere, or if it cannot start, asked here.
    pub fn start(io: std.Io, a: std.mem.Allocator, kind: Kind) Pending {
        if (!linux) return .{ .here = ask(kind) };
        var env = @import("../sys/child.zig").environ(a) catch return .{ .here = ask(kind) };
        var eb: [std.fs.max_path_bytes]u8 = undefined;
        const c = std.process.spawn(io, .{
            .exe = .{ .explicit = .{ .dir = .cwd(), .path = "/proc/self/exe" } }, // this very binary
            .argv = &.{ @import("../sys/os.zig").selfExe(&eb) orelse "zn", "__gpu-probe", @tagName(kind) },
            .environ_map = &env,
            .stdin = .ignore,
            .stdout = .pipe,
            .stderr = .ignore, // a stuck child must not hold our stderr (or stdout) open
        }) catch return .{ .here = ask(kind) };
        return .{ .pid = c.id.?, .fd = c.stdout.?.handle };
    }

    /// The answer by `deadline` (monotonic ns); past it, .timeout and the child is left.
    pub fn wait(p: *Pending, deadline: u64, limit_s: u32) Answer {
        if (p.here) |h| return .{ .ok = h };
        return if (comptime linux) p.waitChild(deadline, limit_s) else unreachable;
    }

    fn waitChild(p: *Pending, deadline: u64, limit_s: u32) Answer {
        defer _ = std.c.close(p.fd);
        var rec: Probe = undefined;
        const b = std.mem.asBytes(&rec);
        var got: usize = 0;
        while (got < b.len) {
            const now = monoNs();
            if (now >= deadline) {
                _ = std.c.kill(p.pid, .KILL);
                reap(p.pid);
                return .{ .timeout = limit_s };
            }
            var pf = [_]std.c.pollfd{.{ .fd = p.fd, .events = std.c.POLL.IN, .revents = 0 }};
            if (std.c.poll(&pf, 1, @intCast(@min((deadline - now) / std.time.ns_per_ms + 1, 1000))) <= 0) continue;
            const n = std.c.read(p.fd, b[got..].ptr, b.len - got);
            if (n <= 0) break; // it ended without an answer
            got += @intCast(n);
        }
        reap(p.pid);
        return if (got == b.len and rec.magic == magic) .{ .ok = rec } else .failed;
    }
};

/// Collect the child if it is gone within ~100 ms; else leave it (init reaps it later).
fn reap(pid: c_int) void {
    var st: c_int = 0;
    for (0..20) |_| {
        if (std.c.waitpid(pid, &st, std.c.W.NOHANG) != 0) return;
        const ts: std.c.timespec = .{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
        _ = std.c.nanosleep(&ts, null);
    }
}

/// When the probes give up: ZINC_GPU_INIT_TIMEOUT or 15 s after `t0`.
pub fn deadlineFrom(t0: u64) u64 {
    return t0 + @as(u64, watch.limitS()) * std.time.ns_per_s;
}
