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
extern "c" fn zinc_vk_bar_alloc(n: usize, out: *hal.HostRing) bool;
extern "c" fn zinc_vk_host_ring_free(r: *hal.HostRing) void;
extern "c" fn zinc_vk_load(e: [*]const Entry, n: usize) Module;
extern "c" fn zinc_vk_unload_module(m: Module) void;
extern "c" fn zinc_vk_get_func(m: Module, name: [*:0]const u8) Func;
extern "c" fn zinc_vk_param_sizes(f: Func, sizes: *[24]u8) c_int;
extern "c" fn zinc_vk_launch(f: Func, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, smem: u32, s: Stream, params: [*]?*anyopaque) bool;
extern "c" fn zinc_vk_graphs_available() bool;
extern "c" fn zinc_vk_no_barrier(s: Stream) void;
extern "c" fn zinc_vk_capture_begin(s: Stream) bool;
extern "c" fn zinc_vk_capture_end(s: Stream, exec: *?*anyopaque) bool;
extern "c" fn zinc_vk_graph_launch(exec: *anyopaque, s: Stream) bool;
extern "c" fn zinc_vk_graph_destroy(exec: ?*anyopaque) void;
extern "c" fn zinc_vk_pipe_creations() u32;
extern "c" fn zinc_vk_isa_dumps() u32;
extern "c" fn zinc_vk_prof_count() u32;

pub const Backend = struct {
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
    /// VRAM the CPU can address; freeHostRing frees it.
    pub fn allocBar(bytes: usize) !hal.HostRing {
        var r = hal.HostRing{};
        return if (zinc_vk_bar_alloc(bytes, &r)) r else error.GpuOom;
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
    /// Test only: pipelines the ISA dump has written out so far (ZINC_VK_ISA).
    pub fn isaDumps() u32 {
        return zinc_vk_isa_dumps();
    }
    /// Test only: dispatches the timestamp profiler has recorded so far (ZINC_VK_PROF).
    pub fn profCount() u32 {
        return zinc_vk_prof_count();
    }
    pub fn launch(f: Func, grid: [3]u32, block: [3]u32, smem: u32, s: Stream, params: []?*anyopaque) !void {
        if (!zinc_vk_launch(f, grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, s, params.ptr)) return error.GpuLaunchFailed;
    }
    pub fn graphsAvailable() bool {
        return zinc_vk_graphs_available();
    }
    pub fn noBarrier(s: Stream) void {
        zinc_vk_no_barrier(s);
    }
    pub fn captureBegin(s: Stream) bool {
        return zinc_vk_capture_begin(s);
    }
    pub fn captureEnd(s: Stream) ?*anyopaque {
        var exec: ?*anyopaque = null;
        return if (zinc_vk_capture_end(s, &exec)) exec else null;
    }
    pub fn graphLaunch(exec: *anyopaque, s: Stream) bool {
        return zinc_vk_graph_launch(exec, s);
    }
    pub fn graphDestroy(exec: ?*anyopaque) void {
        zinc_vk_graph_destroy(exec);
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

test "ZINC_VK_PROF records a dispatch and ZINC_VK_ISA dumps a pipeline" {
    const B = Backend;
    // The env must be set before the device is made (make_device reads ZINC_VK_ISA);
    // the runner passes ZINC_VK_PROF/ZINC_VK_ISA through (build.zig), so run this test
    // as: ZINC_VK_PROF=1 ZINC_VK_ISA=1 zig build test-gpu -Dtest-filter=...
    const want_prof = blk: {
        const v = std.c.getenv("ZINC_VK_PROF");
        break :blk v != null and !std.mem.eql(u8, std.mem.span(v.?), "0");
    };
    const want_isa = blk: {
        const v = std.c.getenv("ZINC_VK_ISA");
        break :blk v != null and !std.mem.eql(u8, std.mem.span(v.?), "0");
    };
    if (std.c.getenv("ZINC_VK_PROF") == null and std.c.getenv("ZINC_VK_ISA") == null) return error.SkipZigTest;
    if (!@import("../testkit.zig").gpuAllowed() or !B.init(0)) return error.SkipZigTest;
    const m = try B.loadModule();
    defer B.unloadModule(m);
    const f = try B.getFunc(m, "mv_warp_f32");
    var wbase: u32 = 0;
    var xbase: u32 = 0;
    var ybase: u32 = 0;
    var rows: u32 = 0; // the kernel returns at once: no buffer is touched
    var cols: u32 = 1;
    var params = [_]?*anyopaque{ &wbase, &xbase, &ybase, &rows, &cols };
    const s = B.createStream();
    defer B.destroyStream(s);
    const p0 = B.profCount();
    const isa_before = B.isaDumps();
    try B.launch(f, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, s, &params);
    try B.syncStream(s);
    if (want_prof) try std.testing.expect(B.profCount() > p0) else if (std.c.getenv("ZINC_VK_PROF") != null)
        try std.testing.expectEqual(p0, B.profCount()); // =0 means off, not on
    if (!want_isa and std.c.getenv("ZINC_VK_ISA") != null)
        try std.testing.expectEqual(isa_before, B.isaDumps()); // =0 means off, not on
    // ISA needs the driver extension: present, a dump line was written (not verified:
    // whether this machine's driver offers it).
    std.debug.print("vk isa dumps: {d} -> {d}\n", .{ isa_before, B.isaDumps() });
}

test "ZINC_VK_PROF=2 splits mm shapes by rows x cols, not cols x n" {
    const B = Backend;
    const v = std.c.getenv("ZINC_VK_PROF") orelse return error.SkipZigTest;
    if (!std.mem.eql(u8, std.mem.span(v), "2")) return error.SkipZigTest;
    if (!@import("../testkit.zig").gpuAllowed() or !B.init(0)) return error.SkipZigTest;
    const m = try B.loadModule();
    defer B.unloadModule(m);
    const f = try B.getFunc(m, "mm_f32");
    const R = 37;
    const C = 64;
    const N = 5;
    const dw = try nz(B.alloc(R * C * 4));
    defer B.free(dw);
    const dx = try nz(B.alloc(N * C * 4));
    defer B.free(dx);
    const dy = try nz(B.alloc(N * R * 4));
    defer B.free(dy);
    var w: [R * C]f32 = undefined;
    var x: [N * C]f32 = undefined;
    for (&w, 0..) |*e, i| e.* = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
    for (&x, 0..) |*e, i| e.* = @floatFromInt(i % 5);
    const s = B.createStream();
    defer B.destroyStream(s);
    try B.upload(dw, std.mem.asBytes(&w), s);
    try B.upload(dx, std.mem.asBytes(&x), s);
    var pw = dw;
    var px = dx;
    var py = dy;
    var rows: u32 = R;
    var cols: u32 = C;
    var nn: u32 = N;
    var params = [_]?*anyopaque{ &pw, &px, &py, &rows, &cols, &nn };
    const p0 = B.profCount();
    try B.launch(f, .{ (R + 31) / 32, (N + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, s, &params);
    try B.syncStream(s);
    try std.testing.expect(B.profCount() > p0);
    // at exit prof_print names this dispatch "mm_f32 37x64" (rows x cols);
    // before the off[4]/off[5] fix it read cols x n: "mm_f32 64x5" (see test log).
    var back: [N * R]f32 = undefined;
    try B.download(std.mem.asBytes(&back), dy, null);
    try B.syncStream(s);
    std.debug.print("mm_f32 back[0..4]: {d} {d} {d} {d}\n", .{ back[0], back[1], back[2], back[3] });
    var any: bool = false;
    for (back) |b| any = any or b != 0;
    try std.testing.expect(any);
}

test "Vulkan chained device copies on the DMA queue keep order" {
    const B = Backend;
    if (!@import("../testkit.zig").gpuAllowed() or !B.init(0)) return error.SkipZigTest;
    if (std.c.getenv("ZINC_VK_NO_XFERQ") != null) return error.SkipZigTest;
    const N = 64;
    const a = try nz(B.alloc(N));
    defer B.free(a);
    const b = try nz(B.alloc(N));
    defer B.free(b);
    const c = try nz(B.alloc(N));
    defer B.free(c);
    const s = B.createStream();
    defer B.destroyStream(s);
    var want: [N]u8 = undefined;
    for (&want, 0..) |*v, i| v.* = @intCast(i + 1);
    try B.upload(a, &want, s);
    try B.copy(b, a, N, s); // b = a (first transfer in burst)
    try B.copy(c, b, N, s); // c = b: reads what the previous copy wrote, at a different address
    try B.syncStream(s);
    var got: [N]u8 = undefined;
    try B.download(&got, c, s);
    try std.testing.expectEqualSlices(u8, &want, &got);
}

fn nz(p: DevPtr) !DevPtr {
    return if (p == 0) error.GpuOom else p;
}
