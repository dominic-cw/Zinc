//! A wrong-ISA binary and a SIGBUS on mapped experts must say what happened.
//! The CPU check runs first in main, before any AVX2/AVX-512 code can fault
//! (audit: main itself is compiled for the build target, so the check is the
//! very first thing run() does; nothing before it touches vector instructions).
//! The SIGBUS handler runs only on a mapped model file (filemap registry);
//! async-signal-safe: write(2) and _exit only.
const std = @import("std");
const builtin = @import("builtin");
const c = @import("pc.zig").c;

pub const x86 = builtin.cpu.arch == .x86_64 and builtin.os.tag != .windows;
pub const posix = builtin.os.tag != .windows and !builtin.os.tag.isDarwin();
// macOS siginfo is a plain struct (addr field); Linux std.os.linux.siginfo_t.
// Both expose the fault address; the handler reads it positionally instead.
pub const have_signals = builtin.os.tag == .linux or builtin.os.tag.isDarwin();

pub const Feat = struct {
    leaf: u32, // cpuid leaf
    sub: u32, // subleaf for leaf 7
    reg: u32, // 0=eax 1=ebx 2=ecx 3=edx
    bit: u5,
    name: []const u8, // cpuinfo spelling
    zig: std.Target.x86.Feature,
};

/// Features a build may assume that have a cpuid bit: the union doctor
/// checks, plus the v3/v4 sets. Order is the report order.
pub const feats = [_]Feat{
    .{ .leaf = 1, .sub = 0, .reg = 2, .bit = 19, .name = "sse4_1", .zig = .sse4_1 },
    .{ .leaf = 1, .sub = 0, .reg = 2, .bit = 20, .name = "sse4_2", .zig = .sse4_2 },
    .{ .leaf = 1, .sub = 0, .reg = 2, .bit = 28, .name = "avx", .zig = .avx },
    .{ .leaf = 1, .sub = 0, .reg = 2, .bit = 29, .name = "fma", .zig = .fma },
    .{ .leaf = 1, .sub = 0, .reg = 2, .bit = 12, .name = "f16c", .zig = .f16c },
    .{ .leaf = 1, .sub = 0, .reg = 2, .bit = 9, .name = "movbe", .zig = .movbe },
    .{ .leaf = 1, .sub = 0, .reg = 2, .bit = 23, .name = "popcnt", .zig = .popcnt },
    .{ .leaf = 1, .sub = 0, .reg = 2, .bit = 30, .name = "rdrnd", .zig = .rdrnd },
    .{ .leaf = 7, .sub = 0, .reg = 1, .bit = 5, .name = "avx2", .zig = .avx2 },
    .{ .leaf = 7, .sub = 0, .reg = 1, .bit = 3, .name = "bmi2", .zig = .bmi2 },
    .{ .leaf = 7, .sub = 0, .reg = 1, .bit = 28, .name = "avx512f", .zig = .avx512f },
    .{ .leaf = 7, .sub = 0, .reg = 1, .bit = 30, .name = "avx512bw", .zig = .avx512bw },
    .{ .leaf = 7, .sub = 0, .reg = 1, .bit = 19, .name = "adx", .zig = .adx },
    .{ .leaf = 7, .sub = 0, .reg = 1, .bit = 17, .name = "avx512dq", .zig = .avx512dq },
    .{ .leaf = 7, .sub = 0, .reg = 1, .bit = 31, .name = "avx512vl", .zig = .avx512vl },
    .{ .leaf = 7, .sub = 0, .reg = 2, .bit = 8, .name = "gfni", .zig = .gfni },
    .{ .leaf = 7, .sub = 0, .reg = 2, .bit = 11, .name = "avx512_vnni", .zig = .avx512vnni },
    .{ .leaf = 7, .sub = 0, .reg = 2, .bit = 9, .name = "vaes", .zig = .vaes },
    .{ .leaf = 7, .sub = 0, .reg = 2, .bit = 1, .name = "avx512vbmi", .zig = .avx512vbmi },
    .{ .leaf = 7, .sub = 0, .reg = 2, .bit = 2, .name = "avx512vbmi2", .zig = .avx512vbmi2 },
    .{ .leaf = 7, .sub = 1, .reg = 0, .bit = 5, .name = "avx512_bf16", .zig = .avx512bf16 },
    .{ .leaf = 7, .sub = 1, .reg = 0, .bit = 4, .name = "avx_vnni", .zig = .avxvnni },
};

fn regOf(r: [4]u32, i: u32) u32 {
    return switch (i) {
        0 => r[0],
        1 => r[1],
        2 => r[2],
        else => r[3],
    };
}

/// CpuidSnapshot: leaf -> [eax,ebx,ecx,edx].
pub const Snap = struct {
    l1_ecx: u32,
    l1_edx: u32,
    l7_eax: u32,
    l7_ebx: u32,
    l7_ecx: u32,
    l7_edx: u32,
    l7s1_eax: u32,
};

fn leaf1() [4]u32 {
    var a: u32 = 0;
    var b: u32 = 0;
    var cc: u32 = 0;
    var d: u32 = 0;
    if (x86) asm volatile ("cpuid"
        : [_] "={eax}" (a),
          [_] "={ebx}" (b),
          [_] "={ecx}" (cc),
          [_] "={edx}" (d),
        : [_] "{eax}" (@as(u32, 1)),
    );
    return .{ a, b, cc, d };
}

fn leaf7(sub: u32) [4]u32 {
    var a: u32 = 0;
    var b: u32 = 0;
    var cc: u32 = 0;
    var d: u32 = 0;
    if (x86) asm volatile ("cpuid"
        : [_] "={eax}" (a),
          [_] "={ebx}" (b),
          [_] "={ecx}" (cc),
          [_] "={edx}" (d),
        : [_] "{eax}" (@as(u32, 7)),
          [_] "{ecx}" (sub),
    );
    return .{ a, b, cc, d };
}

pub fn nativeSnap() Snap {
    if (!x86) return .{ .l1_ecx = 0, .l1_edx = 0, .l7_eax = 0, .l7_ebx = 0, .l7_ecx = 0, .l7_edx = 0, .l7s1_eax = 0 };
    const r1 = leaf1();
    const r7 = leaf7(0);
    const r71 = leaf7(1);
    return .{ .l1_ecx = r1[2], .l1_edx = r1[3], .l7_eax = r7[0], .l7_ebx = r7[1], .l7_ecx = r7[2], .l7_edx = r7[3], .l7s1_eax = r71[0] };
}

fn hasBit(s: Snap, f: Feat) bool {
    const r: [4]u32 = switch (f.leaf) {
        1 => .{ 0, 0, s.l1_ecx, s.l1_edx },
        7 => if (f.sub == 0) .{ s.l7_eax, s.l7_ebx, s.l7_ecx, s.l7_edx } else .{ s.l7s1_eax, 0, 0, 0 },
        else => .{ 0, 0, 0, 0 },
    };
    return (regOf(r, f.reg) >> f.bit) & 1 != 0;
}

/// Names of features `assume` (a Zig feature set) that `snap` lacks,
/// space-separated into buf; "" when none. A name prints once if no row
/// for its Zig feature has the bit set (gfni has two cpuid rows). Pure.
pub fn missingNames(buf: []u8, assume: std.Target.Cpu.Feature.Set, snap: Snap) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    for (feats, 0..) |f, i| {
        if (!std.Target.x86.featureSetHas(assume, f.zig)) continue;
        var dup = false; // an earlier row with this name and Zig feature?
        for (feats[0..i]) |g| {
            if (g.zig == f.zig and std.mem.eql(u8, g.name, f.name)) dup = true;
        }
        if (dup) continue;
        var have = false;
        for (feats) |g| {
            if (g.zig == f.zig and hasBit(snap, g)) {
                have = true;
                break;
            }
        }
        if (!have) w.print("{s} ", .{f.name}) catch break;
    }
    return std.mem.trimEnd(u8, w.buffered(), " ");
}

/// The download the missing set points at: an AVX-512 build on a v3-only CPU
/// wants the v3 asset; anything else (v3 build, -Dcpu=native, aarch64) wants
/// a rebuild. Pure, so tests pin the wording.
pub fn advice(missing: []const u8, assume: std.Target.Cpu.Feature.Set) []const u8 {
    _ = missing;
    var is512 = false;
    for (feats) |f| {
        if (f.zig == .avx512vnni and std.Target.x86.featureSetHas(assume, f.zig)) is512 = true;
    }
    if (is512) return "download the x86_64_v3 release (zn-x86_64-linux-v3 / zn-x86_64-windows-v3.exe), or build from source: zig build -Dcpu=native --release=fast";
    return "build from source for this CPU: zig build -Dcpu=native --release=fast (or download the release that matches this CPU)";
}

test "guard: missingNames names only the assumed features the fake CPU lacks" {
    if (!x86) return error.SkipZigTest; // the guard (and nativeSnap) is x86 Linux/macOS only
    var buf: [256]u8 = undefined;
    const full = std.Target.x86.featureSet(&.{ .avx2, .f16c, .avx512f, .avx512bw, .avx512vnni, .gfni });
    // fake CPU: everything except avx512bw (leaf7 ebx bit30) and gfni (ecx bit8)
    const snap: Snap = .{
        .l1_ecx = std.math.maxInt(u32),
        .l1_edx = std.math.maxInt(u32),
        .l7_eax = std.math.maxInt(u32),
        .l7_ebx = ~(@as(u32, 1) << 30),
        .l7_ecx = ~(@as(u32, 1) << 8),
        .l7_edx = std.math.maxInt(u32),
        .l7s1_eax = std.math.maxInt(u32),
    };
    try std.testing.expectEqualStrings("avx512bw gfni", missingNames(&buf, full, snap));
    try std.testing.expectEqualStrings("", missingNames(&buf, std.Target.x86.featureSet(&.{.avx2}), snap));
    // a fake CPU with only leaf1 set: every leaf-7 assumption is missing
    const bare: Snap = .{ .l1_ecx = 0, .l1_edx = 0, .l7_eax = 0, .l7_ebx = 0, .l7_ecx = 0, .l7_edx = 0, .l7s1_eax = 0 };
    try std.testing.expectEqualStrings("avx2", missingNames(&buf, std.Target.x86.featureSet(&.{.avx2}), bare));
    try std.testing.expect(std.mem.indexOf(u8, missingNames(&buf, full, bare), "avx512_vnni") != null);
    try std.testing.expect(std.mem.indexOf(u8, missingNames(&buf, full, bare), "gfni") != null);
    // advice names the v3 download for an avx512 build, a rebuild otherwise
    try std.testing.expect(std.mem.indexOf(u8, advice("avx512bw", full), "x86_64_v3") != null);
    try std.testing.expect(std.mem.indexOf(u8, advice("avx2", std.Target.x86.featureSet(&.{.avx2})), "x86_64_v3") == null);
    // the native CPU does not miss what this build assumed (when x86_64)
    if (x86) try std.testing.expectEqualStrings("", missingNames(&buf, builtin.cpu.features, nativeSnap()));
}

pub const cpu_exit = 1;

/// The startup check: on an x86_64 build whose assumed features are missing
/// on this CPU, write the error to fd 2 and return cpu_exit (main exits
/// with it); otherwise 0. Call before anything that can run vector code.
pub fn checkCpu() u8 {
    if (!x86) return 0;
    var buf: [256]u8 = undefined;
    const missing = missingNames(&buf, builtin.cpu.features, nativeSnap());
    if (missing.len == 0) return 0;
    var line: [512]u8 = undefined;
    const text = std.fmt.bufPrint(&line, "zn: this zn was built for CPU features this CPU lacks: {s}; it would die with SIGILL. {s}.\n", .{ missing, advice(missing, builtin.cpu.features) }) catch "zn: built for a CPU this one cannot run (SIGILL)\n";
    wrc(text);
    return cpu_exit;
}

fn wrc(s: []const u8) void {
    var off: usize = 0;
    while (off < s.len) {
        const n = c.write(2, s[off..].ptr, s.len - off);
        if (n <= 0) break;
        off += @intCast(n);
    }
}

const wrAll = wrc;

// --- SIGBUS / SIGILL handlers (async-signal-safe: write and _exit only)

const max_files = 64;
const path_cap = std.fs.max_path_bytes;
const FileEnt = struct { lo: usize, hi: usize, off: usize, path: [path_cap]u8, len: usize };
var files: [max_files]FileEnt = undefined;
var nfiles: usize = 0;
var files_lock: std.atomic.Value(u32) = .init(0);

fn acquire() void {
    while (files_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}
fn release() void {
    files_lock.store(0, .release);
}

/// Register a mapped file range [ptr, ptr+len) at file offset `off`, with
/// its path (for the SIGBUS line). Called from filemap.add; the path comes
/// from /proc/self/fd/<fd> on Linux, /dev/fd where available, else empty.
pub fn noteMap(ptr: usize, len: usize, fd: ?c_int, off: usize) void {
    if (len == 0) return;
    var path: [path_cap]u8 = undefined;
    var plen: usize = 0;
    if (fd) |f| {
        var link: [64]u8 = undefined;
        const lp = if (builtin.os.tag == .linux) std.fmt.bufPrint(&link, "/proc/self/fd/{d}\x00", .{f}) catch "" else std.fmt.bufPrint(&link, "/dev/fd/{d}\x00", .{f}) catch "";
        if (lp.len != 0) {
            const n = c.readlink(@ptrCast(lp.ptr), &path, path.len);
            if (n > 0) plen = @intCast(n);
        }
    }
    acquire();
    defer release();
    if (nfiles == max_files) return;
    const e = &files[nfiles];
    e.* = .{ .lo = ptr, .hi = ptr + len, .off = off, .path = path, .len = plen };
    nfiles += 1;
}

/// Forget mappings inside [ptr, ptr+len) (filemap.remove / Checkpoint).
pub fn forgetMap(ptr: usize, len: usize) void {
    const lo = ptr;
    const hi = ptr + len;
    acquire();
    defer release();
    var i: usize = 0;
    while (i < nfiles) {
        if (files[i].lo >= lo and files[i].hi <= hi) {
            files[i] = files[nfiles - 1];
            nfiles -= 1;
        } else i += 1;
    }
}

/// The registered (path, file offset) for a fault address; null outside any
/// mapped model file. Pure enough for tests (no syscall).
pub fn lookupAddr(addr: usize) ?struct { path: []const u8, off: usize } {
    acquire();
    defer release();
    for (files[0..nfiles]) |*e| {
        if (addr >= e.lo and addr < e.hi) return .{ .path = e.path[0..e.len], .off = e.off + addr - e.lo };
    }
    return null;
}

const ExitAfterSignal = 1;

fn faultAddr(info: ?*const c.siginfo_t) usize {
    const i = info orelse return 0;
    if (builtin.os.tag == .linux) {
        // linux.siginfo: signo(4) errno(4) code(4) pad(4) then the union;
        // sigfault.addr is the union's first field, at offset 16.
        const b: *align(1) const [32]u8 = @ptrCast(i);
        return std.mem.readInt(usize, b[16..24][0..@sizeOf(usize)], .little);
    }
    return @intFromPtr(i.addr);
}

fn onBus(_: c.SIG, info: ?*const c.siginfo_t, _: ?*anyopaque) callconv(.c) void {
    const addr = faultAddr(info);
    if (lookupAddr(addr)) |hit| {
        var line: [1024]u8 = undefined;
        var w: std.Io.Writer = .fixed(&line);
        w.writeAll("zn: the model file was truncated or changed on disk while mapped (SIGBUS at ") catch {};
        if (hit.path.len != 0) w.print("{s}", .{hit.path}) catch {} else w.writeAll("<mapped file>") catch {};
        w.print("+offset {d}); re-run `zn zir verify`\n", .{hit.off}) catch {};
        wrAll(w.buffered());
        c._exit(ExitAfterSignal);
    }
    c._exit(ExitAfterSignal);
}

fn onIll(_: c.SIG, _: ?*const c.siginfo_t, _: ?*anyopaque) callconv(.c) void {
    var buf: [256]u8 = undefined;
    const missing = missingNames(&buf, builtin.cpu.features, nativeSnap());
    if (missing.len != 0) {
        var line: [512]u8 = undefined;
        const text = std.fmt.bufPrint(&line, "zn: illegal instruction (SIGILL): this zn needs CPU features this CPU lacks: {s}. {s}.\n", .{ missing, advice(missing, builtin.cpu.features) }) catch "zn: illegal instruction (SIGILL)\n";
        wrAll(text);
    } else {
        wrAll("zn: illegal instruction (SIGILL)\n");
    }
    c._exit(ExitAfterSignal);
}

pub var installed = false;
var alt_stack: [64 * 1024]u8 align(16) = undefined;

fn sigactionC(sig: c.SIG, act: ?*const c.Sigaction) c_int {
    const impl = struct {
        extern "c" fn sigaction(sig: c.SIG, act: ?*const c.Sigaction, oact: ?*c.Sigaction) c_int;
    };
    return impl.sigaction(sig, act, null);
}

/// Install the SIGBUS/SIGILL handlers on an alternate stack. Idempotent;
/// a no-op without signals (Windows). Never overrides a handler the user
/// already chose for SIGBUS/SIGILL (0 = default is the only overwritable).
pub fn install() void {
    if (!have_signals or installed) return;
    const ss: c.stack_t = .{ .sp = alt_stack[0..].ptr, .flags = @bitCast(@as(c_int, 0)), .size = alt_stack.len };
    const impl = struct {
        extern "c" fn sigaltstack(ss: ?*const c.stack_t, old_ss: ?*c.stack_t) c_int;
    };
    if (impl.sigaltstack(&ss, null) != 0) return;
    const mask = std.posix.sigemptyset();
    const flags: c_uint = c.SA.SIGINFO | c.SA.ONSTACK;
    const sa_bus: c.Sigaction = .{ .handler = .{ .sigaction = onBus }, .mask = mask, .flags = flags };
    _ = sigactionC(.BUS, &sa_bus);
    const sa_ill: c.Sigaction = .{ .handler = .{ .sigaction = onIll }, .mask = mask, .flags = flags };
    _ = sigactionC(.ILL, &sa_ill);
    installed = true;
}

test "guard: lookup finds a registered mapped file" {
    if (!have_signals) return error.SkipZigTest;
    const base: usize = 0x7000_0000;
    noteMap(base, 4096, null, 100);
    defer forgetMap(base, 4096);
    const hit = lookupAddr(base + 37) orelse return error.TestExpectedEqual;
    try std.testing.expectEqual(@as(usize, 137), hit.off);
    try std.testing.expect(lookupAddr(base - 1) == null);
    try std.testing.expect(lookupAddr(base + 4096) == null);
}

test "guard: SIGBUS on a truncated mapped file says what happened" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const path = try std.fmt.allocPrint(std.testing.allocator, "{s}/experts.q4zb\x00", .{dir});
    defer std.testing.allocator.free(path);
    const block: [4096]u8 = @splat(0xAB);
    {
        const f = try tmp.dir.createFile(io, "experts.q4zb", .{});
        defer f.close(io);
        for (0..8) |_| try f.writeStreamingAll(io, &block);
    }
    var fds: [2]c_int = undefined;
    try std.testing.expectEqual(@as(c_int, 0), c.pipe(&fds));
    const pid = c.fork();
    if (pid == 0) {
        _ = c.close(fds[0]);
        _ = c.dup2(fds[1], 2);
        _ = c.close(fds[1]);
        install();
        const fd = c.open(@ptrCast(path.ptr), .{ .ACCMODE = .RDWR });
        if (fd < 0) c._exit(2);
        const m = c.mmap(null, 32768, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (@intFromPtr(m) == std.math.maxInt(usize)) c._exit(3);
        noteMap(@intFromPtr(m), 32768, fd, 0);
        if (c.ftruncate(fd, @intCast(std.heap.pageSize())) != 0) c._exit(4);
        const sink: *volatile u8 = @ptrFromInt(@intFromPtr(m) + 16384);
        std.mem.doNotOptimizeAway(sink.*);
        c._exit(5); // unreachable when the handler fires
    }
    try std.testing.expect(pid > 0);
    _ = c.close(fds[1]);
    defer _ = c.close(fds[0]);
    var out: [2048]u8 = undefined;
    var nread: usize = 0;
    while (true) {
        const n = c.read(fds[0], out[nread..].ptr, out.len - nread);
        if (n <= 0) break;
        nread += @intCast(n);
    }
    const text = out[0..nread];
    var st: c_int = 0;
    try std.testing.expectEqual(@as(c_int, pid), c.waitpid(pid, &st, 0));
    try std.testing.expect(c.W.IFEXITED(@bitCast(st)));
    try std.testing.expectEqual(@as(u32, ExitAfterSignal), c.W.EXITSTATUS(@bitCast(st)));
    try std.testing.expect(std.mem.indexOf(u8, text, "truncated or changed on disk while mapped") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "SIGBUS at") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "experts.q4zb+offset 16384") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "zn zir verify") != null);
}
