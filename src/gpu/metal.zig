//! The HAL on Apple GPUs (metal_hal.c): the CUDA Backend's calls, kernels from embedded MSL
//! (metal/*.metal, the same names and parameters as matvec.cu). Device pointers are host
//! addresses (unified memory), so transfers are memcpy after the queue drains.
const std = @import("std");
const hal = @import("hal.zig");
const DevPtr = hal.DevPtr;
const Stream = hal.Stream;
const Event = hal.Event;
const Module = hal.Module;
const Func = hal.Func;

/// Every MSL kernel, one library.
pub const source: [:0]const u8 = @embedFile("metal/common.metal") ++ @embedFile("metal/matvec.metal") ++
    @embedFile("metal/trunk.metal") ++ @embedFile("metal/experts.metal");

extern "c" fn zinc_mtl_init(ordinal: c_int) bool;
extern "c" fn zinc_mtl_device_count() c_int;
extern "c" fn zinc_mtl_set_device(ordinal: c_int) bool;
extern "c" fn zinc_mtl_shutdown() void;
extern "c" fn zinc_mtl_dev_info(out: *hal.DevInfo) bool;
extern "c" fn zinc_mtl_mem_info(free: *u64, total: *u64) bool;
extern "c" fn zinc_mtl_limits(max_buffer: *u64, unified: *bool) void;
extern "c" fn zinc_mtl_buf_alloc(bytes: usize) DevPtr;
extern "c" fn zinc_mtl_buf_free(p: DevPtr) void;
extern "c" fn zinc_mtl_buf_upload(dst: DevPtr, src: *const anyopaque, n: usize, s: Stream) bool;
extern "c" fn zinc_mtl_buf_download(dst: *anyopaque, src: DevPtr, n: usize, s: Stream) bool;
extern "c" fn zinc_mtl_buf_copy(dst: DevPtr, src: DevPtr, n: usize, s: Stream) bool;
extern "c" fn zinc_mtl_stream_create() Stream;
extern "c" fn zinc_mtl_stream_destroy(s: Stream) void;
extern "c" fn zinc_mtl_stream_sync(s: Stream) bool;
extern "c" fn zinc_mtl_event_create() Event;
extern "c" fn zinc_mtl_event_destroy(e: Event) void;
extern "c" fn zinc_mtl_event_record(e: Event, s: Stream) bool;
extern "c" fn zinc_mtl_event_sync(e: Event) bool;
extern "c" fn zinc_mtl_event_elapsed(a: Event, b: Event, ms: *f32) bool;
extern "c" fn zinc_mtl_stream_wait_event(s: Stream, e: Event) bool;
extern "c" fn zinc_mtl_host_register(p: *const anyopaque, n: usize) bool;
extern "c" fn zinc_mtl_host_unregister(p: *const anyopaque) void;
extern "c" fn zinc_mtl_host_ring_alloc(n: usize, out: *hal.HostRing) bool;
extern "c" fn zinc_mtl_host_ring_free(r: *hal.HostRing) void;
extern "c" fn zinc_mtl_load_source(src: [*:0]const u8) Module;
extern "c" fn zinc_mtl_unload_module(m: Module) void;
extern "c" fn zinc_mtl_get_func(m: Module, name: [*:0]const u8) Func;
extern "c" fn zinc_mtl_param_sizes(f: Func, sizes: *[24]u8) c_int;
extern "c" fn zinc_mtl_launch(f: Func, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, smem: u32, s: Stream, params: [*]?*anyopaque) bool;

pub const Backend = struct {
    /// Auto-pick bookkeeping, same shape as the Dispatch Backend (hal.zig);
    /// Metal has one device, so auto always means ordinal 0 there.
    pub var picked_ordinal: c_int = hal.auto_ordinal;
    pub var picked_why: []const u8 = "";
    pub fn init(ordinal: c_int) bool {
        return zinc_mtl_init(if (ordinal == hal.auto_ordinal) 0 else ordinal);
    }
    pub fn candidatesInto(buf: []hal.Cand) []hal.Cand {
        return buf[0..0];
    }
    pub fn deviceCount() c_int {
        return zinc_mtl_device_count();
    }
    pub fn setDevice(ordinal: c_int) bool {
        return zinc_mtl_set_device(if (ordinal == hal.auto_ordinal) 0 else ordinal);
    }
    /// HIP is not on Apple; gpu.zig names this in a branch Metal never takes.
    pub fn hipStatus() []const u8 {
        return "";
    }
    pub fn shutdown() void {
        zinc_mtl_shutdown();
        hal.ledger.clear();
    }
    pub fn info() ?hal.DevInfo {
        var d: hal.DevInfo = undefined;
        return if (zinc_mtl_dev_info(&d)) d else null;
    }
    pub fn memInfo() ?struct { free: u64, total: u64 } {
        var f: u64 = 0;
        var t: u64 = 0;
        if (!zinc_mtl_mem_info(&f, &t)) return null;
        return if (hal.fake_free) |x| .{ .free = x, .total = t } else .{ .free = f, .total = t };
    }
    /// The largest single buffer, and whether memory is unified.
    pub fn limits() struct { max_buffer: u64, unified: bool } {
        var m: u64 = 0;
        var u = false;
        zinc_mtl_limits(&m, &u);
        return .{ .max_buffer = m, .unified = u };
    }
    pub fn lastError() c_int {
        return 0; // Metal has no sticky context code; failures are per-call
    }
    pub fn alloc(bytes: usize) !DevPtr {
        return allocFor(.untagged, bytes);
    }
    /// As hal's: counted in account `a` until free.
    pub fn allocFor(a: @import("../mem/mem.zig").Vram, bytes: usize) !DevPtr {
        if (hal.ctxDead()) return error.GpuDead;
        if (hal.refuse_above) |r| if (bytes > r) return error.GpuOom;
        const p = zinc_mtl_buf_alloc(bytes);
        if (p == 0) return error.GpuOom;
        hal.ledger.note(p, a, bytes);
        return p;
    }
    pub fn free(ptr: DevPtr) void {
        hal.ledger.drop(ptr);
        zinc_mtl_buf_free(ptr);
    }
    /// No virtual memory here: xslab.zig falls back to one fixed allocation.
    pub fn vmmGranularity() usize {
        return 0;
    }
    pub fn vaReserve(_: usize) !DevPtr {
        return error.Unsupported;
    }
    pub fn vaFree(_: DevPtr, _: usize) void {}
    pub fn vmmMap(_: DevPtr, _: usize) !u64 {
        return error.Unsupported;
    }
    pub fn vmmMapFor(_: @import("../mem/mem.zig").Vram, _: DevPtr, _: usize) !u64 {
        return error.Unsupported;
    }
    pub fn vmmUnmap(_: DevPtr, _: usize, _: u64) void {}
    pub fn upload(dst: DevPtr, src: []const u8, s: Stream) !void {
        if (hal.injectFailure()) return error.GpuTransferFailed;
        if (!zinc_mtl_buf_upload(dst, src.ptr, src.len, s)) return error.GpuTransferFailed;
    }
    pub fn download(dst: []u8, src: DevPtr, s: Stream) !void {
        if (hal.injectFailure()) return error.GpuTransferFailed;
        if (!zinc_mtl_buf_download(dst.ptr, src, dst.len, s)) return error.GpuTransferFailed;
    }
    pub fn copy(dst: DevPtr, src: DevPtr, bytes: usize, s: Stream) !void {
        if (hal.injectFailure()) return error.GpuTransferFailed;
        if (!zinc_mtl_buf_copy(dst, src, bytes, s)) return error.GpuTransferFailed;
    }
    pub fn createStream() Stream {
        return zinc_mtl_stream_create();
    }
    pub fn destroyStream(s: Stream) void {
        zinc_mtl_stream_destroy(s);
    }
    pub fn syncStream(s: Stream) !void {
        if (hal.injectFailure()) return error.GpuSyncFailed;
        if (!zinc_mtl_stream_sync(s)) return error.GpuSyncFailed;
    }
    /// The flag is set once s drains (handoff.zig takes copies on Metal).
    pub fn waitFlag(_: *const volatile u32, s: Stream) !void {
        try syncStream(s);
    }
    pub fn createEvent() Event {
        return zinc_mtl_event_create();
    }
    pub fn createTimedEvent() Event {
        return zinc_mtl_event_create();
    }
    pub fn elapsedMs(a: Event, b: Event) f32 {
        var ms: f32 = 0;
        return if (zinc_mtl_event_elapsed(a, b, &ms)) ms else 0;
    }
    pub fn destroyEvent(e: Event) void {
        zinc_mtl_event_destroy(e);
    }
    pub fn recordEvent(e: Event, s: Stream) !void {
        if (!zinc_mtl_event_record(e, s)) return error.GpuEventFailed;
    }
    pub fn syncEvent(e: Event) !void {
        if (!zinc_mtl_event_sync(e)) return error.GpuEventFailed;
    }
    pub fn waitEvent(s: Stream, e: Event) !void {
        if (!zinc_mtl_stream_wait_event(s, e)) return error.GpuEventFailed;
    }
    /// Make host memory usable by kernels in place (no copy): its address is its DevPtr.
    pub fn hostRegister(p: []const u8) bool {
        return zinc_mtl_host_register(p.ptr, p.len);
    }
    pub fn hostUnregister(p: []const u8) void {
        zinc_mtl_host_unregister(p.ptr);
    }
    pub fn allocHostRing(bytes: usize) !hal.HostRing {
        var r = hal.HostRing{};
        return if (zinc_mtl_host_ring_alloc(bytes, &r)) r else error.GpuHostRingFailed;
    }
    pub fn freeHostRing(ring: *hal.HostRing) void {
        zinc_mtl_host_ring_free(ring);
    }
    /// MSL source here (the CUDA backend's PTX).
    pub fn loadPtx(src: [*:0]const u8) !Module {
        return zinc_mtl_load_source(src) orelse error.PtxLoadFailed;
    }
    pub fn unloadModule(m: Module) void {
        zinc_mtl_unload_module(m);
    }
    pub fn getFunc(m: Module, name: [*:0]const u8) !Func {
        return zinc_mtl_get_func(m, name) orelse error.PtxFuncNotFound;
    }
    /// Byte sizes of f's parameters, as gpu.zig's ptxParams reads them from PTX.
    pub fn paramSizes(f: Func, out: *[24]u8) ?usize {
        const n = zinc_mtl_param_sizes(f, out);
        return if (n < 0) null else @intCast(n);
    }
    pub fn graphsAvailable() bool {
        return false;
    }
    pub fn captureBegin(_: Stream) bool {
        return false;
    }
    pub fn captureEnd(_: Stream) ?*anyopaque {
        return null;
    }
    pub fn graphLaunch(_: *anyopaque, _: Stream) bool {
        return false;
    }
    pub fn graphDestroy(_: ?*anyopaque) void {}
    pub fn noBarrier(_: Stream) void {}
    pub fn onGraphInvalidate(_: *const fn () void) void {}
    pub fn launch(f: Func, grid: [3]u32, block: [3]u32, smem: u32, s: Stream, params: []?*anyopaque) !void {
        if (!zinc_mtl_launch(f, grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, s, params.ptr)) return error.GpuLaunchFailed;
    }
};

test "every kernel's buffer indices run 0, 1, 2, ... (the HAL binds CUDA parameter i to buffer i)" {
    var it = std.mem.splitSequence(u8, source, "kernel void ");
    _ = it.next();
    var n: usize = 0;
    while (it.next()) |rest| {
        const params = rest[0 .. std.mem.indexOfScalar(u8, rest, '{') orelse rest.len];
        var want: usize = 0;
        var at: usize = 0;
        while (std.mem.indexOfPos(u8, params, at, "[[buffer(")) |i| {
            const end = std.mem.indexOfScalarPos(u8, params, i, ')').?;
            try std.testing.expectEqual(want, try std.fmt.parseInt(usize, params[i + 9 .. end], 10));
            want += 1;
            at = end;
        }
        n += 1;
    }
    try std.testing.expect(n >= 30);
    // what Gpu.init looks up must be there, spelled out (no macros)
    for ([_][]const u8{ "mv_warp_bf16(", "mv_block_f16(", "mm_f32(", "mm_q8(", "mv_warp_q8g(", "k_mx_sel(" }) |k|
        try std.testing.expect(std.mem.indexOf(u8, source, k) != null);
}
