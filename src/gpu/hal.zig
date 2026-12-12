const std = @import("std");

pub const DevPtr = u64;
pub const Stream = ?*anyopaque;
pub const Event = ?*anyopaque;
pub const Module = ?*anyopaque;
pub const Func = ?*anyopaque;

pub const DevInfo = extern struct {
    name: [128]u8,
    vram_total: u64,
    vram_free: u64,
    cc_major: c_int,
    cc_minor: c_int,
    sm_count: c_int,
    warp_size: c_int,
    has_int8_dot: bool,
    has_fp16_mma: bool,

    pub fn nameSlice(self: *const DevInfo) []const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }
};

/// Zero-copy mapped host ring for 4 KB layer-boundary activations (docs/11 §4, docs/17 §6).
pub const HostRing = extern struct {
    host_ptr: ?*anyopaque = null,
    dev_ptr: DevPtr = 0,
    bytes: usize = 0,
};

/// Existing host memory a kernel can read (hostMap): its device address; owned when the
/// mapping page-locked it (hostUnregister frees it), else it lay in a range locked already.
pub const HostMap = struct { dev: DevPtr, owned: bool };

extern "c" fn zinc_cuda_init(device_ordinal: c_int) bool;
extern "c" fn zinc_cuda_device_count() c_int;
extern "c" fn zinc_cuda_set_device(device_ordinal: c_int) bool;
extern "c" fn zinc_cuda_shutdown() void;
extern "c" fn zinc_cuda_dev_info(out: *DevInfo) bool;
extern "c" fn zinc_cuda_mem_info(out_free: *u64, out_total: *u64) bool;
extern "c" fn zinc_cuda_buf_alloc(bytes: usize) DevPtr;
extern "c" fn zinc_cuda_buf_free(ptr: DevPtr) void;
extern "c" fn zinc_cuda_buf_upload(dst: DevPtr, src: *const anyopaque, bytes: usize, s: Stream) bool;
extern "c" fn zinc_cuda_buf_download(dst: *anyopaque, src: DevPtr, bytes: usize, s: Stream) bool;
extern "c" fn zinc_cuda_buf_copy(dst: DevPtr, src: DevPtr, bytes: usize, s: Stream) bool;
extern "c" fn zinc_cuda_vmm_granularity() usize;
extern "c" fn zinc_cuda_va_reserve(bytes: usize) DevPtr;
extern "c" fn zinc_cuda_va_free(p: DevPtr, bytes: usize) void;
extern "c" fn zinc_cuda_vmm_map(p: DevPtr, bytes: usize) u64;
extern "c" fn zinc_cuda_vmm_unmap(p: DevPtr, bytes: usize, h: u64) void;
extern "c" fn zinc_cuda_stream_create() Stream;
extern "c" fn zinc_cuda_graphs_available() bool;
extern "c" fn zinc_cuda_capture_begin(s: Stream) bool;
extern "c" fn zinc_cuda_capture_end(s: Stream, exec: *?*anyopaque) bool;
extern "c" fn zinc_cuda_graph_launch(exec: *anyopaque, s: Stream) bool;
extern "c" fn zinc_cuda_graph_destroy(exec: ?*anyopaque) void;
extern "c" fn zinc_cuda_stream_destroy(s: Stream) void;
extern "c" fn zinc_cuda_stream_sync(s: Stream) bool;
extern "c" fn zinc_cuda_wait_flag(f: *const volatile u32, s: Stream) bool;
extern "c" fn zinc_cuda_event_create() Event;
extern "c" fn zinc_cuda_event_create_timed() Event;
extern "c" fn zinc_cuda_event_elapsed(a: Event, b: Event, ms: *f32) bool;
extern "c" fn zinc_cuda_event_destroy(e: Event) void;
extern "c" fn zinc_cuda_event_record(e: Event, s: Stream) bool;
extern "c" fn zinc_cuda_event_sync(e: Event) bool;
extern "c" fn zinc_cuda_stream_wait_event(s: Stream, e: Event) bool;
extern "c" fn zinc_cuda_host_register(p: *const anyopaque, bytes: usize) bool;
extern "c" fn zinc_cuda_host_unregister(p: *const anyopaque) void;
extern "c" fn zinc_cuda_host_map(p: *const anyopaque, bytes: usize, owned: *bool) u64;
extern "c" fn zinc_cuda_host_ring_alloc(bytes: usize, out: *HostRing) bool;
extern "c" fn zinc_cuda_host_ring_free(ring: *HostRing) void;
extern "c" fn zinc_cuda_load_ptx(ptx_src: [*:0]const u8) Module;
extern "c" fn zinc_cuda_unload_module(mod: Module) void;
extern "c" fn zinc_cuda_get_func(mod: Module, name: [*:0]const u8) Func;
extern "c" fn zinc_cuda_launch(fn_ptr: Func, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, smem: u32, s: Stream, params: [*]?*anyopaque) bool;

/// ZINC_HIP=1 selects the AMD HIP HAL (hip_hal.c) over CUDA: the same calls, kernels from
/// source through hipRTC (docs/37). Set by Backend.init; never the default.
pub var hip = false;

/// The C entry point `name`: zinc_cuda_<name>, or zinc_hip_<name> when `hip`.
inline fn c(comptime name: []const u8) *const @TypeOf(@field(@This(), "zinc_cuda_" ++ name)) {
    const T = @TypeOf(@field(@This(), "zinc_cuda_" ++ name));
    return if (hip) @extern(*const T, .{ .name = "zinc_hip_" ++ name }) else &@field(@This(), "zinc_cuda_" ++ name);
}

extern "c" fn zinc_hip_load_source(src: [*:0]const u8, n: c_int, names: [*]const [*:0]const u8, texts: [*]const [*:0]const u8) Module;
extern "c" fn zinc_hip_status() [*:0]const u8;
extern "c" fn zinc_hip_arch() [*:0]const u8;

/// A named header for hipRTC (kernel source `#include "name"`).
pub const Header = struct { name: [*:0]const u8, text: [*:0]const u8 };

/// Called when an allocation is refused, with its size; true: VRAM was given back, retry.
pub var oom_hook: ?*const fn (bytes: usize) bool = null;
/// Tests: allocations of more bytes than this are refused (VRAM short, on any GPU).
pub var refuse_above: ?usize = null;

/// Apple GPUs run the Metal HAL (metal.zig); elsewhere CUDA or Vulkan, picked at init.
pub const metal = @import("builtin").os.tag.isDarwin();
pub const Backend = if (metal) @import("metal.zig").Backend else Dispatch;
const Vk = @import("vulkan.zig").Backend;

/// ZINC_GPU=cuda|vulkan|cpu; unset: CUDA when an NVIDIA driver answers, else Vulkan.
/// (On a Mac, ZINC_GPU=metal or ZINC_METAL=1 turns on Metal, still experimental.)
pub const Api = enum { none, cuda, vulkan };
pub var api: Api = .none;
var chosen = false;

/// Whether the Vulkan HAL is the one in use.
pub fn vulkan() bool {
    return !metal and api == .vulkan;
}

/// On a Mac: whether Metal is asked for (ZINC_GPU=metal or ZINC_METAL=1; ZINC_GPU=cpu wins).
pub fn metalWanted() bool {
    const want = if (std.c.getenv("ZINC_GPU")) |v| std.mem.span(v) else "";
    if (std.mem.eql(u8, want, "cpu")) return false;
    return std.mem.eql(u8, want, "metal") or std.c.getenv("ZINC_METAL") != null;
}

fn choose(ordinal: c_int) void {
    chosen = true;
    const want = if (std.c.getenv("ZINC_GPU")) |v| std.mem.span(v) else "";
    if (std.mem.eql(u8, want, "cpu") or std.mem.eql(u8, want, "metal")) return;
    const hip_on = if (std.c.getenv("ZINC_HIP")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    if (std.mem.eql(u8, want, "vulkan")) {
        api = .vulkan;
    } else if (hip_on or std.mem.eql(u8, want, "cuda") or zinc_cuda_init(ordinal)) {
        api = .cuda; // (ZINC_HIP=1: the Cuda struct's calls go to hip_hal.c)
    } else api = .vulkan;
}

/// Each call goes to the HAL `api` names.
const Dispatch = struct {
    pub fn init(ordinal: c_int) bool {
        const kit = @import("../testkit.zig"); // tests: as Cuda.init, the tier may hide the GPU
        const t = @import("builtin").is_test;
        if (t and !kit.gpuAllowed()) return false;
        if (!chosen) choose(ordinal);
        return switch (api) {
            .none => false,
            .cuda => Cuda.init(ordinal),
            .vulkan => blk: {
                const ok = Vk.init(ordinal) and (!t or kit.vramOk());
                if (t and !ok) kit.gpuRefused();
                break :blk ok;
            },
        };
    }
    pub fn deviceCount() c_int {
        if (!chosen) choose(0);
        return if (api == .vulkan) Vk.deviceCount() else if (api == .cuda) Cuda.deviceCount() else 0;
    }
    pub fn setDevice(ordinal: c_int) bool {
        return if (vulkan()) Vk.setDevice(ordinal) else Cuda.setDevice(ordinal);
    }
    pub fn shutdown() void {
        if (vulkan()) Vk.shutdown() else Cuda.shutdown();
    }
    pub fn info() ?DevInfo {
        return if (vulkan()) Vk.info() else Cuda.info();
    }
    pub fn memInfo() ?struct { free: u64, total: u64 } {
        if (vulkan()) {
            const m = Vk.memInfo() orelse return null;
            return .{ .free = m.free, .total = m.total };
        }
        const m = Cuda.memInfo() orelse return null;
        return .{ .free = m.free, .total = m.total };
    }
    pub fn alloc(bytes: usize) !DevPtr {
        if (refuse_above) |r| if (bytes > r) return error.GpuOom; // (tests: CUDA's and Vulkan's)
        if (!vulkan()) return Cuda.alloc(bytes);
        const p = Vk.alloc(bytes);
        if (p != 0) return p;
        if (oom_hook) |h| if (h(bytes)) {
            const q = Vk.alloc(bytes);
            if (q != 0) return q;
        };
        return error.GpuOom;
    }
    pub fn vmmGranularity() usize {
        return if (vulkan()) 0 else Cuda.vmmGranularity();
    }
    pub fn vaReserve(bytes: usize) !DevPtr {
        return if (vulkan()) error.Unsupported else Cuda.vaReserve(bytes);
    }
    pub fn vaFree(p: DevPtr, bytes: usize) void {
        if (!vulkan()) Cuda.vaFree(p, bytes);
    }
    pub fn vmmMap(p: DevPtr, bytes: usize) !u64 {
        return if (vulkan()) error.Unsupported else Cuda.vmmMap(p, bytes);
    }
    pub fn vmmUnmap(p: DevPtr, bytes: usize, h: u64) void {
        if (!vulkan()) Cuda.vmmUnmap(p, bytes, h);
    }
    pub fn free(ptr: DevPtr) void {
        if (vulkan()) Vk.free(ptr) else Cuda.free(ptr);
    }
    pub fn upload(dst: DevPtr, src: []const u8, s: Stream) !void {
        return if (vulkan()) Vk.upload(dst, src, s) else Cuda.upload(dst, src, s);
    }
    pub fn download(dst: []u8, src: DevPtr, s: Stream) !void {
        return if (vulkan()) Vk.download(dst, src, s) else Cuda.download(dst, src, s);
    }
    pub fn copy(dst: DevPtr, src: DevPtr, bytes: usize, s: Stream) !void {
        return if (vulkan()) Vk.copy(dst, src, bytes, s) else Cuda.copy(dst, src, bytes, s);
    }
    pub fn createStream() Stream {
        return if (vulkan()) Vk.createStream() else Cuda.createStream();
    }
    pub fn destroyStream(s: Stream) void {
        if (vulkan()) Vk.destroyStream(s) else Cuda.destroyStream(s);
    }
    pub fn syncStream(s: Stream) !void {
        return if (vulkan()) Vk.syncStream(s) else Cuda.syncStream(s);
    }
    pub fn waitFlag(f: *const volatile u32, s: Stream) !void {
        return if (vulkan()) Vk.waitFlag(f, s) else Cuda.waitFlag(f, s);
    }
    pub fn createEvent() Event {
        return if (vulkan()) Vk.createEvent() else Cuda.createEvent();
    }
    pub fn createTimedEvent() Event {
        return if (vulkan()) Vk.createTimedEvent() else Cuda.createTimedEvent();
    }
    pub fn elapsedMs(a: Event, b: Event) f32 {
        return if (vulkan()) Vk.elapsedMs(a, b) else Cuda.elapsedMs(a, b);
    }
    pub fn destroyEvent(e: Event) void {
        if (vulkan()) Vk.destroyEvent(e) else Cuda.destroyEvent(e);
    }
    pub fn recordEvent(e: Event, s: Stream) !void {
        return if (vulkan()) Vk.recordEvent(e, s) else Cuda.recordEvent(e, s);
    }
    pub fn syncEvent(e: Event) !void {
        return if (vulkan()) Vk.syncEvent(e) else Cuda.syncEvent(e);
    }
    pub fn waitEvent(s: Stream, e: Event) !void {
        return if (vulkan()) Vk.waitEvent(s, e) else Cuda.waitEvent(s, e);
    }
    pub fn hostRegister(p: []const u8) bool {
        return if (vulkan()) Vk.hostRegister(p) else Cuda.hostRegister(p);
    }
    pub fn hostUnregister(p: []const u8) void {
        if (vulkan()) Vk.hostUnregister(p) else Cuda.hostUnregister(p);
    }
    /// Page-lock p and map it so kernels read it at the returned device address (CUDA only;
    /// owned: free with hostUnregister; else it lay in a range page-locked already). null:
    /// not mapped, the caller keeps to VRAM.
    pub fn hostMap(p: []const u8) ?HostMap {
        if (vulkan() or hip or metal) return null;
        return Cuda.hostMap(p);
    }
    pub fn allocHostRing(bytes: usize) !HostRing {
        return if (vulkan()) Vk.allocHostRing(bytes) else Cuda.allocHostRing(bytes);
    }
    pub fn freeHostRing(ring: *HostRing) void {
        if (vulkan()) Vk.freeHostRing(ring) else Cuda.freeHostRing(ring);
    }
    /// PTX for CUDA; Vulkan loads its embedded SPIR-V and ignores it.
    pub fn loadPtx(ptx: [*:0]const u8) !Module {
        return if (vulkan()) Vk.loadModule() else Cuda.loadPtx(ptx);
    }
    /// HIP's kernels from source (hipRTC); not on Vulkan.
    pub fn loadSource(src: [*:0]const u8, headers: []const Header) !Module {
        return if (vulkan()) error.PtxLoadFailed else Cuda.loadSource(src, headers);
    }
    pub fn hipStatus() []const u8 {
        return if (vulkan()) "Vulkan in use" else Cuda.hipStatus();
    }
    pub fn hipArch() []const u8 {
        return if (vulkan()) "" else Cuda.hipArch();
    }
    pub fn unloadModule(m: Module) void {
        if (vulkan()) Vk.unloadModule(m) else Cuda.unloadModule(m);
    }
    pub fn getFunc(m: Module, name: [*:0]const u8) !Func {
        return if (vulkan()) Vk.getFunc(m, name) else Cuda.getFunc(m, name);
    }
    /// Vulkan: the sizes read from the SPIR-V; CUDA: null (gpu.zig reads the PTX).
    pub fn paramSizes(f: Func, out: *[24]u8) ?usize {
        return if (vulkan()) Vk.paramSizes(f, out) else null;
    }
    pub fn graphsAvailable() bool {
        return if (vulkan()) Vk.graphsAvailable() else Cuda.graphsAvailable();
    }
    pub fn captureBegin(s: Stream) bool {
        return if (vulkan()) Vk.captureBegin(s) else Cuda.captureBegin(s);
    }
    pub fn captureEnd(s: Stream) ?*anyopaque {
        return if (vulkan()) Vk.captureEnd(s) else Cuda.captureEnd(s);
    }
    pub fn graphLaunch(exec: *anyopaque, s: Stream) bool {
        return if (vulkan()) Vk.graphLaunch(exec, s) else Cuda.graphLaunch(exec, s);
    }
    pub fn graphDestroy(exec: ?*anyopaque) void {
        if (vulkan()) Vk.graphDestroy(exec) else Cuda.graphDestroy(exec);
    }
    /// Vulkan: a capture another command broke ran already; it is never launched again.
    pub fn graphBroken(exec: ?*anyopaque) bool {
        return vulkan() and Vk.graphBroken(exec);
    }
    pub fn launch(f: Func, grid: [3]u32, block: [3]u32, smem: u32, s: Stream, params: []?*anyopaque) !void {
        return if (vulkan()) Vk.launch(f, grid, block, smem, s, params) else Cuda.launch(f, grid, block, smem, s, params);
    }
};

const Cuda = struct {
    pub fn init(ordinal: c_int) bool {
        hip = if (std.c.getenv("ZINC_HIP")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        const kit = @import("../testkit.zig"); // tests: the tier may hide the GPU; VRAM budget
        const t = @import("builtin").is_test;
        if (t and !kit.gpuAllowed()) return false;
        const ok = c("init")(ordinal) and (!t or kit.vramOk());
        if (t and !ok) kit.gpuRefused();
        return ok;
    }
    pub fn deviceCount() c_int {
        return c("device_count")();
    }
    pub fn setDevice(ordinal: c_int) bool {
        return c("set_device")(ordinal);
    }
    pub fn shutdown() void {
        c("shutdown")();
    }
    pub fn info() ?DevInfo {
        var d: DevInfo = undefined;
        return if (c("dev_info")(&d)) d else null;
    }
    pub fn memInfo() ?struct { free: u64, total: u64 } {
        var f: u64 = 0;
        var t: u64 = 0;
        return if (c("mem_info")(&f, &t)) .{ .free = f, .total = t } else null;
    }
    /// On a refusal `oom_hook` may give VRAM back (xadapt.zig); then one retry.
    pub fn alloc(bytes: usize) !DevPtr {
        const p = c("buf_alloc")(bytes);
        if (p != 0) return p;
        if (oom_hook) |h| if (h(bytes)) {
            const q = c("buf_alloc")(bytes);
            if (q != 0) return q;
        };
        return error.GpuOom;
    }
    /// Virtual memory (xslab.zig): slab granularity, 0 if unsupported.
    pub fn vmmGranularity() usize {
        return c("vmm_granularity")();
    }
    pub fn vaReserve(bytes: usize) !DevPtr {
        const p = c("va_reserve")(bytes);
        return if (p != 0) p else error.GpuOom;
    }
    pub fn vaFree(p: DevPtr, bytes: usize) void {
        c("va_free")(p, bytes);
    }
    /// Back [p, p + bytes) with VRAM: its handle.
    pub fn vmmMap(p: DevPtr, bytes: usize) !u64 {
        const h = c("vmm_map")(p, bytes);
        return if (h != 0) h else error.GpuOom;
    }
    pub fn vmmUnmap(p: DevPtr, bytes: usize, h: u64) void {
        c("vmm_unmap")(p, bytes, h);
    }
    pub fn free(ptr: DevPtr) void {
        c("buf_free")(ptr);
    }
    pub fn upload(dst: DevPtr, src: []const u8, s: Stream) !void {
        if (!c("buf_upload")(dst, src.ptr, src.len, s)) return error.GpuTransferFailed;
    }
    pub fn download(dst: []u8, src: DevPtr, s: Stream) !void {
        if (!c("buf_download")(dst.ptr, src, dst.len, s)) return error.GpuTransferFailed;
    }
    /// VRAM -> VRAM, ordered on the stream.
    pub fn copy(dst: DevPtr, src: DevPtr, bytes: usize, s: Stream) !void {
        if (!c("buf_copy")(dst, src, bytes, s)) return error.GpuTransferFailed;
    }
    pub fn createStream() Stream {
        return c("stream_create")();
    }
    pub fn destroyStream(s: Stream) void {
        c("stream_destroy")(s);
    }
    pub fn syncStream(s: Stream) !void {
        if (!c("stream_sync")(s)) return error.GpuSyncFailed;
    }
    /// Wait for a kernel on s to set f (mapped host memory).
    pub fn waitFlag(f: *const volatile u32, s: Stream) !void {
        if (!c("wait_flag")(f, s)) return error.GpuSyncFailed;
    }
    pub fn createEvent() Event {
        return c("event_create")();
    }
    pub fn createTimedEvent() Event {
        return c("event_create_timed")();
    }
    /// Milliseconds between two recorded timed events (0 if unknown).
    pub fn elapsedMs(a: Event, b: Event) f32 {
        var ms: f32 = 0;
        return if (c("event_elapsed")(a, b, &ms)) ms else 0;
    }
    pub fn destroyEvent(e: Event) void {
        c("event_destroy")(e);
    }
    pub fn recordEvent(e: Event, s: Stream) !void {
        if (!c("event_record")(e, s)) return error.GpuEventFailed;
    }
    pub fn syncEvent(e: Event) !void {
        if (!c("event_sync")(e)) return error.GpuEventFailed;
    }
    /// Later work on s waits for e's last record; the host does not wait.
    pub fn waitEvent(s: Stream, e: Event) !void {
        if (!c("stream_wait_event")(s, e)) return error.GpuEventFailed;
    }
    /// Page-lock host memory in place, for async copies from it.
    pub fn hostRegister(p: []const u8) bool {
        return c("host_register")(p.ptr, p.len);
    }
    pub fn hostUnregister(p: []const u8) void {
        c("host_unregister")(p.ptr);
    }
    /// Page-lock p and map it into the device address space: the address kernels read it
    /// at, or null (CUDA's cuMemHostRegister with DEVICEMAP).
    pub fn hostMap(p: []const u8) ?HostMap {
        var owned = false;
        const d = zinc_cuda_host_map(p.ptr, p.len, &owned);
        return if (d != 0) .{ .dev = d, .owned = owned } else null;
    }
    pub fn allocHostRing(bytes: usize) !HostRing {
        var r = HostRing{};
        return if (c("host_ring_alloc")(bytes, &r)) r else error.GpuHostRingFailed;
    }
    pub fn freeHostRing(ring: *HostRing) void {
        c("host_ring_free")(ring);
    }
    /// HIP: compile (or fetch from the cache) kernel source with its headers.
    pub fn loadSource(src: [*:0]const u8, headers: []const Header) !Module {
        var names: [8][*:0]const u8 = undefined;
        var texts: [8][*:0]const u8 = undefined;
        for (headers, 0..) |h, i| {
            names[i] = h.name;
            texts[i] = h.text;
        }
        return zinc_hip_load_source(src, @intCast(headers.len), &names, &texts) orelse error.PtxLoadFailed;
    }
    /// Why the HIP HAL refused (empty if it did not).
    pub fn hipStatus() []const u8 {
        return std.mem.span(zinc_hip_status());
    }
    /// The HIP device's gfx name.
    pub fn hipArch() []const u8 {
        return std.mem.span(zinc_hip_arch());
    }
    pub fn loadPtx(ptx: [*:0]const u8) !Module {
        return c("load_ptx")(ptx) orelse error.PtxLoadFailed;
    }
    pub fn unloadModule(m: Module) void {
        c("unload_module")(m);
    }
    pub fn getFunc(m: Module, name: [*:0]const u8) !Func {
        return c("get_func")(m, name) orelse error.PtxFuncNotFound;
    }
    pub fn graphsAvailable() bool {
        return c("graphs_available")();
    }
    pub fn captureBegin(s: Stream) bool {
        return c("capture_begin")(s);
    }
    pub fn captureEnd(s: Stream) ?*anyopaque {
        var e: ?*anyopaque = null;
        return if (c("capture_end")(s, &e)) e else null;
    }
    pub fn graphLaunch(exec: *anyopaque, s: Stream) bool {
        return c("graph_launch")(exec, s);
    }
    pub fn graphDestroy(exec: ?*anyopaque) void {
        c("graph_destroy")(exec);
    }
    pub fn launch(f: Func, grid: [3]u32, block: [3]u32, smem: u32, s: Stream, params: []?*anyopaque) !void {
        if (!c("launch")(f, grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, s, params.ptr)) {
            return error.GpuLaunchFailed;
        }
    }
};

// Minimal sm_80+ PTX kernel: vec_add_f32(dst, a, b, n) — proves live zero-nvcc GPU kernel execution
// directly into a zero-copy mapped host ring on RTX 3070 Ti!
const ptx_vec_add: [:0]const u8 =
    \\.version 7.0
    \\.target sm_80
    \\.address_size 64
    \\.visible .entry vec_add_f32(
    \\    .param .u64 p_dst,
    \\    .param .u64 p_a,
    \\    .param .u64 p_b,
    \\    .param .u32 p_n
    \\) {
    \\    .reg .pred %p<2>;
    \\    .reg .b32  %r<5>;
    \\    .reg .f32  %f<4>;
    \\    .reg .b64  %rd<8>;
    \\    ld.param.u64 %rd1, [p_dst];
    \\    ld.param.u64 %rd2, [p_a];
    \\    ld.param.u64 %rd3, [p_b];
    \\    ld.param.u32 %r1,  [p_n];
    \\    mov.u32 %r2, %ctaid.x;
    \\    mov.u32 %r3, %ntid.x;
    \\    mov.u32 %r4, %tid.x;
    \\    mad.lo.s32 %r2, %r2, %r3, %r4;
    \\    setp.ge.u32 %p1, %r2, %r1;
    \\    @%p1 bra DONE;
    \\    mul.wide.u32 %rd4, %r2, 4;
    \\    add.s64 %rd5, %rd2, %rd4;
    \\    add.s64 %rd6, %rd3, %rd4;
    \\    add.s64 %rd7, %rd1, %rd4;
    \\    ld.global.f32 %f1, [%rd5];
    \\    ld.global.f32 %f2, [%rd6];
    \\    add.f32 %f3, %f1, %f2;
    \\    st.global.f32 [%rd7], %f3;
    \\DONE:
    \\    ret;
    \\}
;

test "M5 HAL: live CUDA Driver API, zero-copy host ring, and sm_86 PTX kernel execution" {
    if (metal or !Backend.init(0) or vulkan()) return error.SkipZigTest;
    defer Backend.shutdown();
    if (hip) return @import("../testkit.zig").skip("PTX only (HIP: hip_test.zig)", .{});

    const info = Backend.info() orelse return error.TestUnexpectedResult;
    try std.testing.expect(info.vram_total > 0);
    try std.testing.expect(info.has_int8_dot);
    try std.testing.expect(info.has_fp16_mma);

    const N: u32 = 2048;
    const bytes = N * @sizeOf(f32);

    var a_host: [N]f32 = undefined;
    var b_host: [N]f32 = undefined;
    for (0..N) |i| {
        a_host[i] = @as(f32, @floatFromInt(i)) * 0.25;
        b_host[i] = @as(f32, @floatFromInt(i)) * 0.75 + 1.0;
    }

    const d_a = try Backend.alloc(bytes);
    defer Backend.free(d_a);
    const d_b = try Backend.alloc(bytes);
    defer Backend.free(d_b);

    // Zero-copy mapped host ring receives GPU kernel output with ZERO cudaMemcpy D2H!
    var ring = try Backend.allocHostRing(bytes);
    defer Backend.freeHostRing(&ring);

    const stream = Backend.createStream();
    defer Backend.destroyStream(stream);

    try Backend.upload(d_a, std.mem.sliceAsBytes(&a_host), stream);
    try Backend.upload(d_b, std.mem.sliceAsBytes(&b_host), stream);

    const mod = try Backend.loadPtx(ptx_vec_add);
    defer Backend.unloadModule(mod);
    const func = try Backend.getFunc(mod, "vec_add_f32");

    var p_dst: u64 = ring.dev_ptr;
    var p_a: u64 = d_a;
    var p_b: u64 = d_b;
    var p_n: u32 = N;
    var params = [_]?*anyopaque{ &p_dst, &p_a, &p_b, &p_n };

    try Backend.launch(func, .{ (N + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    try Backend.syncStream(stream);

    const out: [*]const f32 = @ptrCast(@alignCast(ring.host_ptr.?));
    for (0..N) |i| {
        try std.testing.expectEqual(a_host[i] + b_host[i], out[i]);
    }
}

test "another thread can use the GPU (serve answers on connection threads)" {
    if (metal or !Backend.init(0)) return error.SkipZigTest;
    const T = struct {
        fn run(ok: *bool) void {
            const p = Backend.alloc(1 << 20) catch return;
            defer Backend.free(p);
            ok.* = Backend.memInfo() != null;
        }
    };
    var ok = false;
    const th = try std.Thread.spawn(.{}, T.run, .{&ok});
    th.join();
    try std.testing.expect(ok);
}

test "a thread's first GPU call can be a device copy" {
    if (metal or !Backend.init(0)) return error.SkipZigTest;
    const p = try Backend.alloc(4096);
    defer Backend.free(p);
    const T = struct {
        fn run(q: DevPtr, ok: *bool) void {
            Backend.copy(q + 2048, q, 2048, null) catch return;
            ok.* = true;
        }
    };
    var ok = false;
    const th = try std.Thread.spawn(.{}, T.run, .{ p, &ok });
    th.join();
    try std.testing.expect(ok);
}

test {
    _ = @import("metal.zig");
    if (!metal) _ = @import("hip_test.zig");
    if (!metal) _ = @import("vulkan.zig");
}
