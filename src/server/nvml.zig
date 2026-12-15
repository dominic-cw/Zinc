//! GPU utilization, temperature and power from NVML (libnvidia-ml.so), opened on first use.
//! No library or no GPU: null, and the stats leave those fields out.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

pub const Reading = struct {
    utilization: ?f32 = null, // 0..1, kernels running
    memory_utilization: ?f32 = null, // 0..1, memory bus busy
    temperature_c: ?u32 = null,
    power_w: ?f32 = null,
    power_limit_w: ?f32 = null,
};

const Dev = ?*anyopaque;
/// nvmlProcessInfo_t (nvml.h: the v2 layout, which _v3 takes).
const Proc = extern struct { pid: c_uint, used: c_ulonglong, gi: c_uint, ci: c_uint };
const Fns = struct {
    util: *const fn (Dev, *[2]u32) callconv(.c) c_int,
    temp: *const fn (Dev, c_int, *u32) callconv(.c) c_int,
    power: *const fn (Dev, *u32) callconv(.c) c_int,
    limit: *const fn (Dev, *u32) callconv(.c) c_int,
    dev: Dev,
    // per process (procVram); an older library without them keeps the rest
    handle: *const fn (c_uint, *Dev) callconv(.c) c_int,
    count: ?*const fn (*c_uint) callconv(.c) c_int,
    procs: ?*const fn (Dev, *c_uint, [*]Proc) callconv(.c) c_int,
};

var once: std.atomic.Mutex = .unlocked;
var tried = false;
var fns: ?Fns = null;

fn open() ?Fns {
    const lib = libc.dlopen("libnvidia-ml.so.1", .{ .LAZY = true }) orelse
        libc.dlopen("libnvidia-ml.so", .{ .LAZY = true }) orelse return null;
    const init = sym(*const fn () callconv(.c) c_int, lib, "nvmlInit_v2") orelse return null;
    const handle = sym(*const fn (c_uint, *Dev) callconv(.c) c_int, lib, "nvmlDeviceGetHandleByIndex_v2") orelse return null;
    if (init() != 0) return null;
    var dev: Dev = null;
    if (handle(0, &dev) != 0) return null;
    return .{
        .util = sym(@FieldType(Fns, "util"), lib, "nvmlDeviceGetUtilizationRates") orelse return null,
        .temp = sym(@FieldType(Fns, "temp"), lib, "nvmlDeviceGetTemperature") orelse return null,
        .power = sym(@FieldType(Fns, "power"), lib, "nvmlDeviceGetPowerUsage") orelse return null,
        .limit = sym(@FieldType(Fns, "limit"), lib, "nvmlDeviceGetEnforcedPowerLimit") orelse return null,
        .dev = dev,
        .handle = handle,
        .count = sym(@typeInfo(@FieldType(Fns, "count")).optional.child, lib, "nvmlDeviceGetCount_v2"),
        .procs = sym(@typeInfo(@FieldType(Fns, "procs")).optional.child, lib, "nvmlDeviceGetComputeRunningProcesses_v3"),
    };
}

fn sym(comptime T: type, lib: *anyopaque, name: [*:0]const u8) ?T {
    return @ptrCast(@alignCast(libc.dlsym(lib, name) orelse return null));
}

fn get() ?Fns {
    if (!tried) {
        tried = true;
        fns = open();
    }
    return fns;
}

/// VRAM the driver counts for this process over every GPU: its context, the kernels'
/// modules, every allocation (the ledger's `context` row). null without NVML or its
/// per-process call, when this pid is not listed (another pid namespace), or when the
/// driver gives no figure (Windows' WDDM).
pub fn procVram() ?u64 {
    while (!once.tryLock()) std.atomic.spinLoopHint();
    defer once.unlock();
    const f = get() orelse return null;
    const count = f.count orelse return null;
    const procs = f.procs orelse return null;
    var n: c_uint = 0;
    if (count(&n) != 0) return null;
    const me: c_uint = @intCast(libc.getpid());
    var sum: ?u64 = null;
    for (0..n) |i| {
        var d: Dev = null;
        if (f.handle(@intCast(i), &d) != 0) continue;
        var ps: [64]Proc = undefined;
        var k: c_uint = ps.len;
        if (procs(d, &k, &ps) != 0) continue; // (more than 64 processes: not counted)
        for (ps[0..@min(k, ps.len)]) |p| if (p.pid == me) {
            if (p.used == std.math.maxInt(c_ulonglong)) return null;
            sum = (sum orelse 0) + p.used;
        };
    }
    return sum;
}

/// The first GPU's figures; null without NVML.
pub fn read() ?Reading {
    while (!once.tryLock()) std.atomic.spinLoopHint();
    defer once.unlock();
    const f = get() orelse return null;
    var r: Reading = .{};
    var u: [2]u32 = undefined; // nvmlUtilization_t: gpu, memory (percent)
    if (f.util(f.dev, &u) == 0) {
        r.utilization = @as(f32, @floatFromInt(u[0])) / 100;
        r.memory_utilization = @as(f32, @floatFromInt(u[1])) / 100;
    }
    var v: u32 = 0;
    if (f.temp(f.dev, 0, &v) == 0) r.temperature_c = v; // NVML_TEMPERATURE_GPU
    if (f.power(f.dev, &v) == 0) r.power_w = @as(f32, @floatFromInt(v)) / 1000; // mW
    if (f.limit(f.dev, &v) == 0) r.power_limit_w = @as(f32, @floatFromInt(v)) / 1000;
    return r;
}
