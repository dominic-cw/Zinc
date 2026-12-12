//! A GPU driver that never answers a new context (on Linux usually a stuck nvidia_uvm:
//! running GPU programs keep working, new ones wait forever) gets one stderr line after
//! `limitS()` seconds instead of silence. The wait goes on: a cold driver can be slow.
const std = @import("std");
const builtin = @import("builtin");
const libc = @import("../sys/pc.zig").c;
const monoNs = @import("../sys/os.zig").monoNs;

pub const What = enum(u32) { cuda, vulkan, other };

/// Seconds before the line; ZINC_GPU_INIT_TIMEOUT overrides (1..3600).
pub const default_s: u32 = 15;

pub fn limitS() u32 {
    const v = std.c.getenv("ZINC_GPU_INIT_TIMEOUT") orelse return default_s;
    const n = std.fmt.parseInt(u32, std.mem.span(v), 10) catch return default_s;
    return std.math.clamp(n, 1, 3600);
}

pub fn message(buf: []u8, w: What, s: u32) []const u8 {
    const what = switch (w) {
        .cuda => "a new CUDA context is blocked",
        .vulkan => "a new Vulkan device is blocked",
        .other => "a new GPU device is blocked",
    };
    const uvm = if (builtin.os.tag == .linux and w == .cuda) " On Linux this is usually a stuck nvidia_uvm: running GPU programs keep working, new ones wait." else "";
    return std.fmt.bufPrint(buf, "zn: the GPU driver has not answered for {d} s ({s}).{s} zn keeps waiting; Ctrl+C to stop, or start with --gpu off.\n", .{ s, what, uvm }) catch buf[0..0];
}

/// `f(args)` with the watcher on.
pub fn run(w: What, f: anytype, args: anytype) Ret(@TypeOf(f)) {
    const t = begin(w);
    defer end(t);
    return @call(.auto, f, args);
}

fn Ret(comptime F: type) type {
    const info = @typeInfo(F);
    return (if (info == .pointer) @typeInfo(info.pointer.child) else info).@"fn".return_type.?;
}

var mu: std.atomic.Mutex = .unlocked;
var depth: u32 = 0;
var label: What = .cuda;
var done = std.atomic.Value(u32).init(0);
var watcher: ?std.Thread = null;
var said = std.atomic.Value(bool).init(false); // once a process
var hung = std.atomic.Value(bool).init(false);

/// Tests: limit in ms, a sink for the line, the fake hang (ms) the first call takes.
pub var test_limit_ms: ?u64 = null;
pub var test_sink: ?*const fn ([]const u8) void = null;
pub var test_hang_ms: ?u64 = null;

pub const Token = struct { prev: What };

pub fn begin(w: What) Token {
    lock();
    const t: Token = .{ .prev = label };
    @atomicStore(What, &label, w, .release);
    depth += 1;
    if (depth == 1) {
        done.store(0, .release);
        const ms = test_limit_ms orelse @as(u64, limitS()) * 1000;
        // the default stack: a 64 KiB one is EINVAL (the HAL's thread-locals are bigger)
        watcher = std.Thread.spawn(.{}, watch, .{ms}) catch null;
    }
    mu.unlock();
    hangHook();
    return t;
}

pub fn end(t: Token) void {
    lock();
    defer mu.unlock();
    @atomicStore(What, &label, t.prev, .release);
    depth -= 1;
    if (depth > 0) return;
    done.store(1, .release);
    io().futexWake(u32, &done.raw, 1);
    if (watcher) |th| th.join();
    watcher = null;
}

fn lock() void {
    while (!mu.tryLock()) std.atomic.spinLoopHint();
}

fn io() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

fn watch(ms: u64) void {
    const deadline = monoNs() + ms * std.time.ns_per_ms;
    while (done.load(.acquire) == 0) {
        const now = monoNs();
        if (now >= deadline) return say(ms);
        io().futexWaitTimeout(u32, &done.raw, 0, .{ .duration = .{ .raw = .fromNanoseconds(deadline - now), .clock = .awake } }) catch {};
    }
}

fn say(ms: u64) void {
    if (said.swap(true, .acq_rel)) return;
    var buf: [512]u8 = undefined;
    const s: u32 = @intCast(@max(1, ms / 1000));
    const line = message(&buf, @atomicLoad(What, &label, .acquire), s);
    if (test_sink) |f| return f(line);
    _ = libc.write(2, line.ptr, line.len); // one raw write: main's writers are not ours
}

/// ZINC_TEST_GPU_HANG=S (tests): the first guarded call waits S seconds, as a stuck driver.
fn hangHook() void {
    const ms = test_hang_ms orelse blk: {
        const v = std.c.getenv("ZINC_TEST_GPU_HANG") orelse return;
        break :blk (std.fmt.parseInt(u64, std.mem.span(v), 10) catch return) * 1000;
    };
    if (hung.swap(true, .acq_rel)) return;
    io().sleep(.fromMilliseconds(@intCast(ms)), .awake) catch {};
}

fn resetForTest() void {
    said.store(false, .release);
    hung.store(false, .release);
}

const T = struct {
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    var n: u32 = 0;
    fn sink(s: []const u8) void {
        n += 1;
        len = @min(s.len, buf.len);
        @memcpy(buf[0..len], s[0..len]);
    }
    fn setup(limit: u64, hang: ?u64) void {
        resetForTest();
        n = 0;
        test_sink = sink;
        test_limit_ms = limit;
        test_hang_ms = hang;
    }
    fn teardown() void {
        test_sink = null;
        test_limit_ms = null;
        test_hang_ms = null;
        resetForTest();
    }
    fn init(x: u32) bool {
        return x == 7;
    }
};

test "a blocked GPU init gets one line after the limit, and the wait goes on" {
    T.setup(100, 1000);
    defer T.teardown();
    const t0 = monoNs();
    try std.testing.expect(run(.cuda, T.init, .{7})); // the call still returns its value
    try std.testing.expect(monoNs() - t0 >= 1000 * std.time.ns_per_ms);
    try std.testing.expectEqual(@as(u32, 1), T.n);
    const line = T.buf[0..T.len];
    try std.testing.expect(std.mem.indexOf(u8, line, "has not answered for 1 s (a new CUDA context is blocked)") != null);
    try std.testing.expect(std.mem.endsWith(u8, line, "--gpu off.\n"));
    // once a process: a second slow init says nothing more
    test_hang_ms = null;
    _ = begin(.vulkan);
    io().sleep(.fromMilliseconds(250), .awake) catch {};
    end(.{ .prev = .cuda });
    try std.testing.expectEqual(@as(u32, 1), T.n);
}

test "a fast GPU init prints nothing" {
    T.setup(5000, null);
    defer T.teardown();
    try std.testing.expect(!run(.cuda, T.init, .{1}));
    try std.testing.expectEqual(@as(u32, 0), T.n); // end() joined the watcher: it never will
    try std.testing.expect(watcher == null);
    try std.testing.expectEqual(@as(u32, 0), depth);
}

test "nested guards: one watcher, the inner label names the stuck driver" {
    T.setup(100, null);
    defer T.teardown();
    const outer = begin(.other);
    const inner = begin(.vulkan);
    io().sleep(.fromMilliseconds(1000), .awake) catch {};
    end(inner);
    end(outer);
    try std.testing.expectEqual(@as(u32, 1), T.n);
    try std.testing.expect(std.mem.indexOf(u8, T.buf[0..T.len], "Vulkan device") != null);
    try std.testing.expect(std.mem.indexOf(u8, T.buf[0..T.len], "nvidia_uvm") == null);
}

test "the uvm hint is for CUDA on Linux only" {
    var b: [512]u8 = undefined;
    const m = message(&b, .cuda, 15);
    try std.testing.expectEqual(builtin.os.tag == .linux, std.mem.indexOf(u8, m, "nvidia_uvm") != null);
    try std.testing.expect(std.mem.startsWith(u8, m, "zn: the GPU driver has not answered for 15 s"));
}
