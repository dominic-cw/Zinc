//! The HAL on Vulkan (vulkan_hal.c): the CUDA Backend's calls, kernels from SPIR-V
//! (vk/*.comp, compiled by `zig build spirv`, the same names and parameters as matvec.cu).
const std = @import("std");
const hal = @import("hal.zig");
const DevPtr = hal.DevPtr;
const Stream = hal.Stream;
const Event = hal.Event;
const Module = hal.Module;
const Func = hal.Func;
const manifest = @import("vk/kernels.zig");
const watch = @import("init_watch.zig");

/// A kernel's SPIR-V, as the HAL reads it.
const Entry = extern struct { name: [*:0]const u8, spv: [*]const u8, len: usize };

/// Every kernel in the manifest, with its `.dot` twin (int8 dot product) where it has one.
pub const table = blk: {
    var n: usize = 0;
    for (manifest.list) |k| n += if (k.dot) 2 else 1;
    var t: [n]Entry = undefined;
    var i: usize = 0;
    for (manifest.list) |k| {
        for (if (k.dot) &[_][]const u8{ "", ".dot" } else &[_][]const u8{""}) |sfx| {
            const b = @embedFile("vk/spv/" ++ k.name ++ sfx ++ ".spv");
            t[i] = .{ .name = @ptrCast((k.name ++ sfx ++ "\x00").ptr), .spv = b.ptr, .len = b.len };
            i += 1;
        }
    }
    const final = t;
    break :blk final;
};

extern "c" fn zinc_vk_init(ordinal: c_int) bool;
extern "c" fn zinc_vk_device_count() c_int;
extern "c" fn zinc_vk_set_device(ordinal: c_int) bool;
extern "c" fn zinc_vk_shutdown() void;
extern "c" fn zinc_vk_dev_info(out: *hal.DevInfo) bool;
extern "c" fn zinc_vk_mem_info(free: *u64, total: *u64) bool;
extern "c" fn zinc_vk_describe(out: [*]u8, n: usize) void;

/// zinc_vk_device_info's per-device facts (vulkan_hal.c VkDevInfo)
pub const VkDevInfo = extern struct {
    name: [128]u8,
    vram_total: u64,
    vram_free: u64,
    cc_major: c_int,
    cc_minor: c_int,
    rank: c_int,
    usable: bool,
};
extern "c" fn zinc_vk_device_info(ordinal: c_int, out: *VkDevInfo) bool;
extern "c" fn zinc_vk_buf_alloc(bytes: usize) DevPtr;
extern "c" fn zinc_vk_buf_free(p: DevPtr) void;
extern "c" fn zinc_vk_buf_upload(dst: DevPtr, src: *const anyopaque, n: usize, s: Stream) bool;
extern "c" fn zinc_vk_buf_download(dst: *anyopaque, src: DevPtr, n: usize, s: Stream) bool;
extern "c" fn zinc_vk_buf_copy(dst: DevPtr, src: DevPtr, n: usize, s: Stream) bool;
extern "c" fn zinc_vk_stream_create() Stream;
extern "c" fn zinc_vk_stream_destroy(s: Stream) void;
extern "c" fn zinc_vk_stream_sync(s: Stream) bool;
extern "c" fn zinc_vk_graphs_available() bool;
extern "c" fn zinc_vk_capture_begin(s: Stream) bool;
extern "c" fn zinc_vk_capture_end(s: Stream, exec: *?*anyopaque) bool;
extern "c" fn zinc_vk_graph_launch(exec: *anyopaque, s: Stream) bool;
extern "c" fn zinc_vk_graph_destroy(exec: ?*anyopaque) void;
extern "c" fn zinc_vk_graph_broken(exec: ?*anyopaque) bool;
extern "c" fn zinc_vk_no_barrier(s: ?*anyopaque) void;
extern "c" fn zinc_vk_wait_flag(f: *const volatile u32, s: Stream) bool;
extern "c" fn zinc_vk_event_create() Event;
extern "c" fn zinc_vk_event_create_timed() Event;
extern "c" fn zinc_vk_event_destroy(e: Event) void;
extern "c" fn zinc_vk_event_record(e: Event, s: Stream) bool;
extern "c" fn zinc_vk_event_sync(e: Event) bool;
extern "c" fn zinc_vk_event_elapsed(a: Event, b: Event, ms: *f32) bool;
extern "c" fn zinc_vk_stream_wait_event(s: Stream, e: Event) bool;
extern "c" fn zinc_vk_host_register(p: *const anyopaque, n: usize) bool;
extern "c" fn zinc_vk_host_unregister(p: *const anyopaque) void;
extern "c" fn zinc_vk_host_ring_alloc(n: usize, out: *hal.HostRing) bool;
extern "c" fn zinc_vk_host_ring_free(r: *hal.HostRing) void;
extern "c" fn zinc_vk_load(e: [*]const Entry, n: usize) Module;
extern "c" fn zinc_vk_unload_module(m: Module) void;
extern "c" fn zinc_vk_get_func(m: Module, name: [*:0]const u8) Func;
extern "c" fn zinc_vk_param_sizes(f: Func, sizes: *[24]u8) c_int;
extern "c" fn zinc_vk_launch(f: Func, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, smem: u32, s: Stream, params: [*]?*anyopaque) bool;
extern "c" fn zinc_vk_pipe_creations() u32;

pub const Backend = struct {
    pub fn graphsAvailable() bool {
        return zinc_vk_graphs_available();
    }
    pub fn captureBegin(s: Stream) bool {
        return zinc_vk_capture_begin(s);
    }
    pub fn captureEnd(s: Stream) ?*anyopaque {
        var e: ?*anyopaque = null;
        return if (zinc_vk_capture_end(s, &e)) e else null;
    }
    pub fn graphLaunch(exec: *anyopaque, s: Stream) bool {
        return zinc_vk_graph_launch(exec, s);
    }
    pub fn graphDestroy(exec: ?*anyopaque) void {
        zinc_vk_graph_destroy(exec);
    }
    pub fn graphBroken(exec: ?*anyopaque) bool {
        return zinc_vk_graph_broken(exec);
    }
    pub fn noBarrier(s: Stream) void {
        zinc_vk_no_barrier(s);
    }
    pub fn init(ordinal: c_int) bool {
        return watch.run(.vulkan, zinc_vk_init, .{ordinal});
    }
    pub fn deviceCount() c_int {
        return watch.run(.vulkan, zinc_vk_device_count, .{});
    }
    /// Facts for enumerated device `ordinal` (no logical device created).
    pub fn deviceInfo(ordinal: c_int) ?VkDevInfo {
        var d: VkDevInfo = undefined;
        return if (zinc_vk_device_info(ordinal, &d)) d else null;
    }
    pub fn candidatesInto(buf: []hal.Cand) []hal.Cand {
        var k: usize = 0;
        for (buf, 0..) |*c, i| {
            const d = deviceInfo(@intCast(i)) orelse continue;
            c.* = .{ .ordinal = @intCast(i), .vram_total = d.vram_total, .vram_free = d.vram_free, .cc = d.cc_major * 10 + d.cc_minor, .usable = d.usable, .rank = d.rank };
            @memcpy(&c.name, &d.name);
            k += 1;
        }
        return buf[0..k];
    }
    pub fn setDevice(ordinal: c_int) bool {
        return watch.run(.vulkan, zinc_vk_set_device, .{ordinal});
    }
    pub fn shutdown() void {
        zinc_vk_shutdown();
    }
    pub fn info() ?hal.DevInfo {
        var d: hal.DevInfo = undefined;
        return if (zinc_vk_dev_info(&d)) d else null;
    }
    pub fn memInfo() ?struct { free: u64, total: u64 } {
        var f: u64 = 0;
        var t: u64 = 0;
        return if (zinc_vk_mem_info(&f, &t)) .{ .free = f, .total = t } else null;
    }
    /// The device, driver and features in one line (zn doctor).
    pub fn describe(buf: []u8) []const u8 {
        zinc_vk_describe(buf.ptr, buf.len);
        return std.mem.sliceTo(buf, 0);
    }
    pub fn alloc(bytes: usize) DevPtr {
        if (hal.ctxDead()) return 0;
        return zinc_vk_buf_alloc(bytes);
    }
    pub fn free(ptr: DevPtr) void {
        zinc_vk_buf_free(ptr);
    }
    pub fn upload(dst: DevPtr, src: []const u8, s: Stream) !void {
        if (hal.injectFailure()) return error.GpuTransferFailed;
        if (!zinc_vk_buf_upload(dst, src.ptr, src.len, s)) return error.GpuTransferFailed;
    }
    pub fn download(dst: []u8, src: DevPtr, s: Stream) !void {
        if (hal.injectFailure()) return error.GpuTransferFailed;
        if (!zinc_vk_buf_download(dst.ptr, src, dst.len, s)) return error.GpuTransferFailed;
    }
    pub fn copy(dst: DevPtr, src: DevPtr, bytes: usize, s: Stream) !void {
        if (hal.injectFailure()) return error.GpuTransferFailed;
        if (!zinc_vk_buf_copy(dst, src, bytes, s)) return error.GpuTransferFailed;
    }
    pub fn createStream() Stream {
        return zinc_vk_stream_create();
    }
    pub fn destroyStream(s: Stream) void {
        zinc_vk_stream_destroy(s);
    }
    pub fn syncStream(s: Stream) !void {
        if (hal.injectFailure()) return error.GpuSyncFailed;
        if (!zinc_vk_stream_sync(s)) return error.GpuSyncFailed;
    }
    pub fn waitFlag(f: *const volatile u32, s: Stream) !void {
        if (hal.injectFailure()) return error.GpuSyncFailed;
        if (!zinc_vk_wait_flag(f, s)) return error.GpuSyncFailed;
    }
    pub fn createEvent() Event {
        return zinc_vk_event_create();
    }
    pub fn createTimedEvent() Event {
        return zinc_vk_event_create_timed();
    }
    pub fn elapsedMs(a: Event, b: Event) f32 {
        var ms: f32 = 0;
        return if (zinc_vk_event_elapsed(a, b, &ms)) ms else 0;
    }
    pub fn destroyEvent(e: Event) void {
        zinc_vk_event_destroy(e);
    }
    pub fn recordEvent(e: Event, s: Stream) !void {
        if (!zinc_vk_event_record(e, s)) return error.GpuEventFailed;
    }
    pub fn syncEvent(e: Event) !void {
        if (!zinc_vk_event_sync(e)) return error.GpuEventFailed;
    }
    pub fn waitEvent(s: Stream, e: Event) !void {
        if (!zinc_vk_stream_wait_event(s, e)) return error.GpuEventFailed;
    }
    /// Import host memory in place: uploads from it skip the staging copy (false: unsupported).
    pub fn hostRegister(p: []const u8) bool {
        return zinc_vk_host_register(p.ptr, p.len);
    }
    pub fn hostUnregister(p: []const u8) void {
        zinc_vk_host_unregister(p.ptr);
    }
    pub fn allocHostRing(bytes: usize) !hal.HostRing {
        var r = hal.HostRing{};
        return if (zinc_vk_host_ring_alloc(bytes, &r)) r else error.GpuHostRingFailed;
    }
    pub fn freeHostRing(ring: *hal.HostRing) void {
        zinc_vk_host_ring_free(ring);
    }
    /// The embedded SPIR-V (the argument, PTX for CUDA, is not used).
    pub fn loadModule() !Module {
        return zinc_vk_load(&table, table.len) orelse error.PtxLoadFailed;
    }
    pub fn unloadModule(m: Module) void {
        zinc_vk_unload_module(m);
    }
    pub fn getFunc(m: Module, name: [*:0]const u8) !Func {
        return zinc_vk_get_func(m, name) orelse error.PtxFuncNotFound;
    }
    pub fn paramSizes(f: Func, out: *[24]u8) ?usize {
        const n = zinc_vk_param_sizes(f, out);
        return if (n < 0) null else @intCast(n);
    }
    /// Test only: pipelines created so far (rounded-smem key).
    pub fn pipeCreations() u32 {
        return zinc_vk_pipe_creations();
    }
    pub fn launch(f: Func, grid: [3]u32, block: [3]u32, smem: u32, s: Stream, params: []?*anyopaque) !void {
        if (!zinc_vk_launch(f, grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, s, params.ptr)) return error.GpuLaunchFailed;
    }
};

test "Vulkan HAL: transfers, a kernel, mapped memory, events" {
    const B = Backend;
    if (!@import("../testkit.zig").gpuAllowed() or !B.init(0)) return error.SkipZigTest;
    const R = 37;
    const C = 64;
    var w: [R * C]f32 = undefined;
    var x: [C]f32 = undefined;
    for (&w, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
    for (&x, 0..) |*v, i| v.* = @floatFromInt(i % 5);
    const dw = try nz(B.alloc(@sizeOf(@TypeOf(w))));
    defer B.free(dw);
    const dx = try nz(B.alloc(@sizeOf(@TypeOf(x))));
    defer B.free(dx);
    var ring = try B.allocHostRing(R * 4);
    defer B.freeHostRing(&ring);
    const s = B.createStream();
    defer B.destroyStream(s);
    try B.upload(dw, std.mem.asBytes(&w), s);
    try B.upload(dx, std.mem.asBytes(&x), s);
    const m = try B.loadModule();
    defer B.unloadModule(m);
    const f = try B.getFunc(m, "mv_warp_f32");
    var sz: [24]u8 = undefined;
    try std.testing.expectEqualSlices(u8, &.{ 8, 8, 8, 4, 4 }, sz[0..B.paramSizes(f, &sz).?]);
    var pw = dw;
    var px = dx;
    var py = ring.dev_ptr; // the kernel writes host memory directly
    var r: u32 = R;
    var c: u32 = C;
    var params = [_]?*anyopaque{ &pw, &px, &py, &r, &c };
    const e0 = B.createTimedEvent();
    defer B.destroyEvent(e0);
    const e1 = B.createTimedEvent();
    defer B.destroyEvent(e1);
    try B.recordEvent(e0, s);
    try B.launch(f, .{ (R * 32 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, s, &params);
    try B.recordEvent(e1, s);
    try B.syncEvent(e1);
    try std.testing.expect(B.elapsedMs(e0, e1) >= 0);
    const y: [*]const f32 = @ptrCast(@alignCast(ring.host_ptr.?));
    for (0..R) |i| {
        var want: f32 = 0;
        for (0..C) |k| want += w[i * C + k] * x[k];
        try std.testing.expectEqual(want, y[i]);
    }
    // a device copy, then a download on another stream after an event
    try B.copy(dw + 4, dx, C * 4, s);
    const ev = B.createEvent();
    defer B.destroyEvent(ev);
    try B.recordEvent(ev, s);
    try B.waitEvent(null, ev);
    var back: [C]f32 = undefined;
    try B.download(std.mem.asBytes(&back), dw + 4, null);
    try std.testing.expectEqualSlices(f32, &x, &back);
}

test "Vulkan pipeline smem rounding: growing smem reuses pipelines" {
    const B = Backend;
    if (!@import("../testkit.zig").gpuAllowed() or !B.init(0)) return error.SkipZigTest;
    const m = try B.loadModule();
    defer B.unloadModule(m);
    const f = try B.getFunc(m, "mv_warp_f32");
    var wbase: u32 = 0;
    var xbase: u32 = 0;
    var ybase: u32 = 0;
    var rows: u32 = 0;
    var cols: u32 = 0;
    var params = [_]?*anyopaque{ &wbase, &xbase, &ybase, &rows, &cols };
    const s = B.createStream();
    defer B.destroyStream(s);
    const before = B.pipeCreations();
    var smem: u32 = 4;
    while (smem <= 4 * 300) : (smem += 4) try B.launch(f, .{ 1, 1, 1 }, .{ 256, 1, 1 }, smem, s, &params);
    try B.syncStream(s);
    const made = B.pipeCreations() - before;
    std.debug.print("vulkan pipeline creations for smem 4..1200: {d}\n", .{made});
    try std.testing.expect(made <= 10);
}

fn nz(p: DevPtr) !DevPtr {
    return if (p == 0) error.GpuOom else p;
}
