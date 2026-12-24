const std = @import("std");
const mem = @import("../mem/mem.zig");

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
    mem_clock_khz: u32 = 0,
    mem_bus_bits: u32 = 0,

    pub fn nameSlice(self: *const DevInfo) []const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }

    /// DRAM peak bandwidth in GB/s: clock x bus, double data rate (the reported
    /// clock is the effective rate; 9501 MHz x 256 bit = 608 GB/s on a 3070 Ti).
    /// Null when the device does not say.
    pub fn peakGbs(self: *const DevInfo) ?f64 {
        if (self.mem_clock_khz == 0 or self.mem_bus_bits == 0) return null;
        return @as(f64, @floatFromInt(self.mem_clock_khz)) * @as(f64, @floatFromInt(self.mem_bus_bits)) / 4e6;
    }
};

/// Ordinal that means "pick for me" (auto `--gpu`): a capable card, most VRAM.
pub const auto_ordinal: c_int = -1;
/// Lowest CUDA compute capability zn's kernels run on (sm_61, Pascal).
pub const min_cc: c_int = 61;

pub fn ccOf(d: *const DevInfo) c_int {
    return d.cc_major * 10 + d.cc_minor;
}
/// A CUDA card zn can load kernels on: compute 6.1+.
pub fn cudaUsable(d: *const DevInfo) bool {
    return ccOf(d) >= min_cc;
}

/// One enumerated card, for picking (and zn doctor). Pure data: tests drive
/// pickDevice directly with fake lists.
pub const Cand = struct {
    ordinal: c_int,
    name: [128]u8 = @splat(0),
    vram_total: u64 = 0,
    vram_free: u64 = 0,
    cc: c_int = 0, // CUDA: cc*10; Vulkan: API version*10 (informational)
    usable: bool = false,
    rank: i32 = 0, // Vulkan device-type class: discrete 0 < integrated 1 < other 2

    pub fn nameSlice(self: *const Cand) []const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }
};

pub const Pick = struct { idx: ?usize, why: []const u8 };

/// CUDA rule: skip cards below compute 6.1; among the rest take the most VRAM
/// (total, then free; ties keep the lower ordinal). No capable card: null.
pub fn pickCuda(cands: []const Cand) Pick {
    var best: ?usize = null;
    for (cands, 0..) |cand, i| {
        if (!cand.usable) continue;
        const b = best orelse {
            best = i;
            continue;
        };
        const bb = cands[b];
        if (cand.vram_total > bb.vram_total or (cand.vram_total == bb.vram_total and cand.vram_free > bb.vram_free)) best = i;
    }
    const i = best orelse return .{ .idx = null, .why = "no CUDA card with compute 6.1+" };
    // ordinal 0 is only "first" when it is itself capable and won outright
    const why = if (cands[0].usable and i == 0) "first capable card" else "most VRAM of the capable cards";
    return .{ .idx = i, .why = why };
}

/// Vulkan rule: keep the type order (discrete, integrated, other -- the C list
/// is already so ordered), most VRAM within the best type present.
pub fn pickVulkan(cands: []const Cand) Pick {
    var best: ?usize = null;
    for (cands, 0..) |cand, i| {
        if (!cand.usable) continue;
        const b = best orelse {
            best = i;
            continue;
        };
        const bb = cands[b];
        if (cand.rank < bb.rank or (cand.rank == bb.rank and (cand.vram_total > bb.vram_total or (cand.vram_total == bb.vram_total and cand.vram_free > bb.vram_free)))) best = i;
    }
    const i = best orelse return .{ .idx = null, .why = "no usable Vulkan device" };
    return .{ .idx = i, .why = if (i == 0) "best device type" else "most VRAM in its device type" };
}

/// Stable-sort Vulkan candidates by (rank, ordinal); used with the C list.
pub fn sortVulkan(cands: []Cand) void {
    var i: usize = 1;
    while (i < cands.len) : (i += 1) {
        var j = i;
        while (j > 0 and (cands[j - 1].rank > cands[j].rank or (cands[j - 1].rank == cands[j].rank and cands[j - 1].ordinal > cands[j].ordinal))) : (j -= 1) {
            std.mem.swap(Cand, &cands[j - 1], &cands[j]);
        }
    }
}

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
extern "c" fn zinc_cuda_dev_info_at(ordinal: c_int, out: *DevInfo) bool;
extern "c" fn zinc_cuda_display() c_int;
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
extern "c" fn zinc_cuda_last_error() c_int;
extern "c" fn zinc_cuda_clear_last_error() void;
extern "c" fn zinc_hip_clear_last_error() void;

/// Faults after which the CUDA context is dead (every later call fails): illegal
/// address (700), launch failure (719), context destroyed/launch timeout/pending
/// launch (711/712/715), invalid context (711), unspecified launch (715/750 class).
pub fn stickyCode(code: c_int) bool {
    return switch (code) {
        700, 711, 712, 715, 719, 750 => true,
        else => false,
    };
}

/// The context is dead: allocations fail as GpuOom and memory info disappears, yet
/// host math still works. Recover by falling back to the host path for good (there
/// is no portable context rebuild: every device pointer and graph dies with it).
pub var ctx_dead = false;

/// The device path was retired by the server (a GPU failure latched the engine)
/// and lost its pointers: /health and /zinc/stats say retired even then. The
/// first failure's error name, for `gpu_error`.
pub var retired = std.atomic.Value(bool).init(false);
pub var retired_err = std.atomic.Value(u32).init(0); // 0: none; else 1 + the enum index

pub const FailKind = enum(u32) { none, GpuSyncFailed, GpuTransferFailed, GpuLaunchFailed, GpuGraphFailed, GpuEventFailed, GpuDead, GpuOom, Other };

/// GPU state for /health and /zinc/stats: none (no Gpu), ok (alive), retired.
pub const GpuState = struct {
    state: []const u8 = "none", // none | ok | retired
    error_name: ?[]const u8 = null,

    pub fn degraded(self: GpuState) bool {
        return std.mem.eql(u8, self.state, "retired");
    }
};

/// Record a retirement (first failure's name sticks; a later one does not rewrite it).
pub fn noteRetired(e: anyerror) void {
    const name = @errorName(e);
    const kind: FailKind = std.meta.stringToEnum(FailKind, name) orelse .Other;
    _ = retired_err.cmpxchgWeak(0, @backingInt(kind) + 1, .acq_rel, .acquire);
    retired.store(true, .release);
}

/// The retired error's name, if any.
pub fn retiredError() ?[]const u8 {
    const v = retired_err.load(.acquire);
    if (v == 0) return null;
    const k: FailKind = @fromBackingInt(@intCast(v - 1));
    return if (k == .none) null else @tagName(k);
}

/// Is the device path retired (by the engine latch, the scheduler or ctx_dead)?
pub fn isRetired() bool {
    return retired.load(.acquire) or ctxDead();
}

/// Tests only: clear the latch between tests (a real sticky fault kills the process's
/// GPU use for good; the runner would otherwise poison every later GPU test).
pub fn resetForTest() void {
    if (!@import("builtin").is_test) return;
    ctx_dead = false;
    retired.store(false, .release);
    retired_err.store(0, .release);
    fail_ops = 0;
    if (!metal and !vulkan() and api == .cuda) {
        zinc_cuda_clear_last_error();
        if (hip) zinc_hip_clear_last_error();
    }
}

pub fn ctxDead() bool {
    if (ctx_dead) return true;
    if (metal or vulkan() or api != .cuda) return false;
    if (stickyCode(Cuda.lastError())) {
        ctx_dead = true;
        return true;
    }
    return false;
}

/// Tests: the next `fail_ops` sync/transfer calls fail (injected fault), once each.
pub var fail_ops: usize = 0;
pub fn injectFailure() bool {
    if (fail_ops == 0) return false;
    fail_ops -= 1;
    return true;
}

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
extern "c" fn zinc_hip_last_error() c_int;

/// A named header for hipRTC (kernel source `#include "name"`).
pub const Header = struct { name: [*:0]const u8, text: [*:0]const u8 };

/// Called when an allocation is refused, with its size; true: VRAM was given back, retry.
pub var oom_hook: ?*const fn (bytes: usize) bool = null;
/// Tests: allocations of more bytes than this are refused (VRAM short, on any GPU).
pub var refuse_above: ?usize = null;
/// Tests: memInfo reports this many free bytes (VRAM pressure at planning time).
pub var fake_free: ?u64 = null;
/// Tests: a card of `total` bytes, `outside` of them another's: free is what the ledger
/// leaves, and an allocation past it is refused at once (counted; no oom_hook retry).
pub const FakeCard = struct {
    total: u64,
    outside: u64,
    refused: usize = 0,
    pub fn free(k: *const FakeCard) u64 {
        return k.total -| k.outside -| mem.vramHeld();
    }
};
pub var fake_card: ?*FakeCard = null;

const GrowTable = struct {
    var seen: [32][]const u8 = @splat("");
    var lock: std.atomic.Mutex = .unlocked;
    var fails: [32]u64 = @splat(0); // per site, for tests
    var last: [32]u64 = @splat(0); // its last asked bytes
};

/// Grow-by-realloc sites (engine buffers that free then take a bigger one) report a
/// failed grow here: once per site per run, with the size asked and the free VRAM then,
/// so a fragmentation failure (free >= ask, refused anyway) reads apart from a plain
/// shortage. Cheap: a small static table keyed by site name, no allocation, no clock.
pub fn noteGrowFail(site: []const u8, bytes: usize) void {
    while (!GrowTable.lock.tryLock()) std.atomic.spinLoopHint();
    defer GrowTable.lock.unlock();
    var i: usize = 0;
    while (i < GrowTable.seen.len and GrowTable.seen[i].len != 0 and !std.mem.eql(u8, GrowTable.seen[i], site)) i += 1;
    if (i == GrowTable.seen.len) return; // table full: stay silent rather than spam
    const first = GrowTable.seen[i].len == 0;
    if (first) GrowTable.seen[i] = site;
    GrowTable.fails[i] += 1;
    GrowTable.last[i] = bytes;
    if (!first) return;
    const free = if (Backend.memInfo()) |m| m.free else 0;
    std.debug.print("zn: VRAM grow failed at {s}: asked {d} bytes, {d} bytes free ({s})\n", .{ site, bytes, free, if (free >= bytes) "free covered the ask: fragmentation?" else "plain shortage" });
}

/// Tests: failed grows logged for `site` this run (and the last size asked).
pub fn growFails(site: []const u8) struct { n: u64, last_bytes: u64 } {
    while (!GrowTable.lock.tryLock()) std.atomic.spinLoopHint();
    defer GrowTable.lock.unlock();
    for (GrowTable.seen, GrowTable.fails, GrowTable.last) |s, n, b| {
        if (std.mem.eql(u8, s, site)) return .{ .n = n, .last_bytes = b };
    }
    return .{ .n = 0, .last_bytes = 0 };
}
/// First-start JIT message (docs audit wf-1211): loading PTX makes the
/// driver JIT-compile it (seconds for the multi-MB kernel sets) unless its
/// cache already holds the cubin (ms).
/// `timedLoad` warns only when such a load is still running after ~1 s, so
/// a cache hit prints nothing.
pub const jit_msg_ns: u64 = std.time.ns_per_s;
/// Tests: lower the wait so a 200 ms injected load crosses it.
pub var jit_warn_after_ns: u64 = jit_msg_ns;
pub const jit_msg = "zn: compiling GPU kernels for this card (first start only, can take a minute)\n";
/// Tests: capture the JIT line here instead of stderr.
pub var jit_sink: ?*std.Io.Writer = null;
var jit_announced: std.atomic.Value(bool) = .init(false);

/// The cc in PTX's `.target sm_NN` directive, or null if there is none.
pub fn ptxTargetCc(src: []const u8) ?u32 {
    const at = std.mem.indexOf(u8, src, ".target sm_") orelse return null;
    var cc: u32 = 0;
    var digits: usize = 0;
    for (src[at + ".target sm_".len ..]) |ch| {
        if (ch < '0' or ch > '9') break;
        cc = cc * 10 + (ch - '0');
        digits += 1;
    }
    return if (digits != 0) cc else null;
}

/// True when `src` is a PTX module (has `.target sm_NN`). cuModuleLoadData
/// JIT-compiles PTX on the device — a matching `.target` too: our PTX ships
/// no SASS, so even cc-matching PTX pays the JIT once per new module/driver
/// (the driver's cubin cache then serves it in ms). No `.target`: false.
pub fn isPtx(src: []const u8) bool {
    return ptxTargetCc(src) != null;
}

fn sleepNs(ns: u64) void {
    const pc = @import("../sys/pc.zig").c; // std.c on POSIX, shim on Windows
    var ts: pc.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    _ = pc.nanosleep(&ts, &ts);
}

fn writeJitMsg() void {
    if (jit_sink) |w| {
        w.writeAll(jit_msg) catch {};
    } else std.debug.print(jit_msg, .{});
}

const JitWatch = struct {
    done: std.atomic.Value(bool) = .init(false),
    wait_ns: u64,
    fn run(self: *JitWatch) void {
        var waited: u64 = 0;
        while (!self.done.load(.acquire)) {
            sleepNs(5 * std.time.ns_per_ms);
            waited += 5 * std.time.ns_per_ms;
            if (waited >= self.wait_ns and !self.done.load(.acquire)) {
                if (!jit_announced.swap(true, .acq_rel)) writeJitMsg();
                return;
            }
        }
    }
};

/// Run `load(ctx)`; while it runs (needs_jit), warn once if it passes
/// `jit_warn_after_ns` (a watcher thread, so the line lands during the
/// compile, not after it). A load that finishes sooner — a driver cache
/// hit — prints nothing. Once per process (jit_announced).
pub fn timedLoad(comptime Ctx: type, ctx: Ctx, comptime load: anytype, needs_jit: bool) !Module {
    if (!needs_jit or jit_announced.load(.acquire)) return load(ctx);
    var jw = JitWatch{ .wait_ns = jit_warn_after_ns };
    const th = std.Thread.spawn(.{}, JitWatch.run, .{&jw}) catch return load(ctx);
    defer {
        jw.done.store(true, .release);
        th.join();
    }
    return load(ctx);
}

/// The ledger's side in the HAL (mem.zig): each live device allocation's account and size,
/// so `free` gives back to the account that took it. 0 and unknown pointers give nothing.
pub const ledger = struct {
    var lock: std.atomic.Mutex = .unlocked;
    var map: std.AutoHashMapUnmanaged(DevPtr, Tag) = .empty;
    /// Allocations and frees counted so far (tests: none a token).
    pub var ops: std.atomic.Value(u64) = .init(0);
    pub const Tag = struct { acct: mem.Vram, bytes: u64 };

    fn take() void {
        while (!lock.tryLock()) std.atomic.spinLoopHint();
    }
    pub fn note(p: DevPtr, a: mem.Vram, bytes: u64) void {
        if (p == 0) return;
        take();
        defer lock.unlock();
        const g = map.getOrPut(std.heap.c_allocator, p) catch return; // (uncounted, then)
        if (g.found_existing) mem.vram.getPtr(g.value_ptr.acct).give(g.value_ptr.bytes);
        g.value_ptr.* = .{ .acct = a, .bytes = bytes };
        mem.vram.getPtr(a).take(bytes);
        _ = ops.fetchAdd(1, .monotonic);
    }
    pub fn drop(p: DevPtr) void {
        if (p == 0) return;
        take();
        defer lock.unlock();
        const kv = map.fetchRemove(p) orelse return;
        mem.vram.getPtr(kv.value.acct).give(kv.value.bytes);
        _ = ops.fetchAdd(1, .monotonic);
    }
    /// The context is gone: nothing is held.
    pub fn clear() void {
        take();
        defer lock.unlock();
        map.clearAndFree(std.heap.c_allocator);
        mem.vramReset();
    }
    /// Tests: p's account and size.
    pub fn of(p: DevPtr) ?Tag {
        take();
        defer lock.unlock();
        return map.get(p);
    }
};

/// Apple GPUs run the Metal HAL (metal.zig); elsewhere CUDA or Vulkan, picked at init.
pub const metal = @import("builtin").os.tag.isDarwin();
pub const Backend = if (metal) @import("metal.zig").Backend else Dispatch;
const Vk = @import("vulkan.zig").Backend;
/// A driver that never answers a new context gets a stderr line (init_watch.zig).
const watch = @import("init_watch.zig");

/// ZINC_GPU=cuda|vulkan|cpu; unset: CUDA when an NVIDIA driver answers, else Vulkan.
/// (On a Mac, ZINC_GPU=metal or ZINC_METAL=1 turns on Metal, still experimental.)
pub const Api = enum { none, cuda, vulkan };
pub var api: Api = .none;
var chosen = false;

/// Whether a display runs on the GPU (CUDA's KERNEL_EXEC_TIMEOUT: its watchdog); null when
/// it cannot be told (Vulkan, HIP). A Mac always has one.
pub fn displayOn() ?bool {
    if (comptime metal) return true;
    if (api != .cuda or hip) return null;
    const v = zinc_cuda_display();
    return if (v < 0) null else v != 0;
}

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
    // auto (-1) asks as ordinal 0 does: CUDA when any card answers, the pick after (was
    // init(-1), always false: an NVIDIA box ran on Vulkan, its display unknown)
    if (std.mem.eql(u8, want, "vulkan")) {
        api = .vulkan;
    } else if (hip_on or std.mem.eql(u8, want, "cuda") or watch.run(.cuda, zinc_cuda_init, .{@max(ordinal, 0)})) {
        api = .cuda; // (ZINC_HIP=1: the Cuda struct's calls go to hip_hal.c)
    } else api = .vulkan;
}

/// Each call goes to the HAL `api` names.
const Dispatch = struct {
    /// The card auto-pick chose (set by init on the auto path; -1 = none yet).
    pub var picked_ordinal: c_int = auto_ordinal;
    pub var picked_why: []const u8 = "";

    /// Every enumerated card on the chosen backend (CUDA: name/CC/VRAM per
    /// ordinal, Vulkan: per-device info) into `buf`. Empty when none answer.
    pub fn candidates(buf: []Cand) []Cand {
        if (!chosen) choose(0);
        if (api == .vulkan) return Vk.candidatesInto(buf);
        if (api == .cuda) return Cuda.candidatesInto(buf);
        return buf[0..0];
    }

    fn notePick(cand: *const Cand, why: []const u8) void {
        picked_ordinal = cand.ordinal;
        picked_why = why;
        std.debug.print("zn: GPU {d} picked: {s} ({d:.1} GiB, {s}); {s}\n", .{ cand.ordinal, cand.nameSlice(), @as(f64, @floatFromInt(cand.vram_total)) / (1 << 30), if (api == .cuda) "capable" else @tagName(backend_kind(cand)), why });
    }
    fn backend_kind(cand: *const Cand) enum { discrete, integrated, other } {
        return switch (cand.rank) {
            0 => .discrete,
            1 => .integrated,
            else => .other,
        };
    }

    pub fn init(ordinal: c_int) bool {
        const kit = @import("../testkit.zig"); // tests: as Cuda.init, the tier may hide the GPU
        const t = @import("builtin").is_test;
        if (t and !kit.gpuAllowed()) return false;
        if (!chosen) choose(ordinal);
        if (api == .cuda and ordinal == auto_ordinal) {
            const n = Cuda.deviceCount();
            if (n > 0) {
                var buf: [16]Cand = undefined;
                const m: usize = @intCast(@min(@max(n, 0), 16));
                const cs = Cuda.candidatesInto(buf[0..m]);
                const p = pickCuda(cs);
                if (p.idx) |i| {
                    notePick(&cs[i], p.why);
                    return Cuda.init(cs[i].ordinal);
                }
                std.debug.print("zn: no capable CUDA card (need compute 6.1+); --gpu off runs on the CPU\n", .{});
                return false;
            }
        }
        if (api == .vulkan and ordinal == auto_ordinal) {
            const n = Vk.deviceCount();
            if (n > 0) {
                var buf: [16]Cand = undefined;
                const m: usize = @intCast(@min(@max(n, 0), 16));
                const cs = Vk.candidatesInto(buf[0..m]);
                const p = pickVulkan(cs);
                if (p.idx) |i| {
                    notePick(&cs[i], p.why);
                    return Vk.init(cs[i].ordinal);
                }
                std.debug.print("zn: no usable Vulkan device; --gpu off runs on the CPU\n", .{});
                return false;
            }
        }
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
        ledger.clear();
    }
    pub fn info() ?DevInfo {
        return if (vulkan()) Vk.info() else Cuda.info();
    }
    pub const MemInfo = struct { free: u64, total: u64 };
    pub fn memInfo() ?MemInfo {
        if (ctxDead()) return null;
        const m = memInfoReal() orelse return null;
        if (fake_card) |k| return .{ .free = k.free(), .total = k.total };
        return if (fake_free) |f| .{ .free = f, .total = m.total } else m;
    }
    fn memInfoReal() ?MemInfo {
        if (vulkan()) {
            const m = Vk.memInfo() orelse return null;
            return .{ .free = m.free, .total = m.total };
        }
        const m = Cuda.memInfo() orelse {
            if (stickyCode(Cuda.lastError())) ctx_dead = true;
            return null;
        };
        return .{ .free = m.free, .total = m.total };
    }
    /// Device memory counted in `untagged` (allocFor names the account).
    pub fn alloc(bytes: usize) !DevPtr {
        return allocFor(.untagged, bytes);
    }
    /// Device memory counted in account `a` until `free`.
    pub fn allocFor(a: mem.Vram, bytes: usize) !DevPtr {
        const p = if (!first_alloc.load(.monotonic) and !first_alloc.swap(true, .acq_rel)) blk: { // the driver's first
            const t = watch.begin(if (vulkan()) .vulkan else .cuda);
            defer watch.end(t);
            break :blk try allocNow(bytes);
        } else try allocNow(bytes);
        ledger.note(p, a, bytes);
        return p;
    }
    var first_alloc = std.atomic.Value(bool).init(false);
    fn allocNow(bytes: usize) !DevPtr {
        if (ctxDead()) return error.GpuDead;
        if (refuse_above) |r| if (bytes > r) return error.GpuOom; // (tests: CUDA's and Vulkan's)
        if (fake_card) |k| if (bytes > k.free()) {
            k.refused += 1;
            return error.GpuOom;
        };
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
        return vmmMapFor(.untagged, p, bytes);
    }
    /// vmmMap counted in account `a` until vmmUnmap.
    pub fn vmmMapFor(a: mem.Vram, p: DevPtr, bytes: usize) !u64 {
        const h = if (vulkan()) return error.Unsupported else try Cuda.vmmMap(p, bytes);
        ledger.note(p, a, bytes);
        return h;
    }
    pub fn vmmUnmap(p: DevPtr, bytes: usize, h: u64) void {
        ledger.drop(p);
        if (!vulkan()) Cuda.vmmUnmap(p, bytes, h);
    }
    pub fn free(ptr: DevPtr) void {
        ledger.drop(ptr);
        if (vulkan()) Vk.free(ptr) else Cuda.free(ptr);
        if (vulkan() and ptr != 0) graphsInvalidate();
    }

    /// Vulkan command-buffer graphs bake device addresses in push constants: freeing a
    /// buffer may recycle its address, so every recorded graph on every stream is stale.
    /// Hooks registered by gpu.zig (the graph owner) run here; a no-op on other backends.
    pub fn graphsInvalidate() void {
        if (!vulkan()) return;
        var i: usize = 0;
        while (i < n_graph_hooks) : (i += 1) graph_hooks[i]();
    }
    const max_graph_hooks = 8;
    var graph_hooks: [max_graph_hooks]*const fn () void = @splat(&struct {
        fn f() void {}
    }.f);
    var n_graph_hooks: usize = 0;
    pub fn onGraphInvalidate(hook: *const fn () void) void {
        if (n_graph_hooks < max_graph_hooks) {
            graph_hooks[n_graph_hooks] = hook;
            n_graph_hooks += 1;
        }
    }
    pub fn upload(dst: DevPtr, src: []const u8, s: Stream) !void {
        if (injectFailure()) return error.GpuTransferFailed;
        return if (vulkan()) Vk.upload(dst, src, s) else Cuda.upload(dst, src, s);
    }
    pub fn download(dst: []u8, src: DevPtr, s: Stream) !void {
        if (injectFailure()) return error.GpuTransferFailed;
        return if (vulkan()) Vk.download(dst, src, s) else Cuda.download(dst, src, s);
    }
    pub fn copy(dst: DevPtr, src: DevPtr, bytes: usize, s: Stream) !void {
        if (injectFailure()) return error.GpuTransferFailed;
        return if (vulkan()) Vk.copy(dst, src, bytes, s) else Cuda.copy(dst, src, bytes, s);
    }
    pub fn createStream() Stream {
        return if (vulkan()) Vk.createStream() else Cuda.createStream();
    }
    pub fn destroyStream(s: Stream) void {
        if (vulkan()) Vk.destroyStream(s) else Cuda.destroyStream(s);
    }
    pub fn syncStream(s: Stream) !void {
        if (injectFailure()) return error.GpuSyncFailed;
        return if (vulkan()) Vk.syncStream(s) else Cuda.syncStream(s);
    }
    pub fn waitFlag(f: *const volatile u32, s: Stream) !void {
        if (injectFailure()) return error.GpuSyncFailed;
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
    /// Pinned host memory, counted in RAM's `staging`. Not in RssAnon: CUDA's pinned pages
    /// are the driver's shared mapping (RssShmem; 12-12, 3070 Ti: a touched 64 MiB ring
    /// moved RssAnon 0, RssShmem 64 MiB), so the ledger keeps staging out of `runtime`.
    pub fn allocHostRing(bytes: usize) !HostRing {
        const r = if (vulkan()) try Vk.allocHostRing(bytes) else try Cuda.allocHostRing(bytes);
        mem.ram.getPtr(.staging).take(r.bytes);
        return r;
    }
    pub fn freeHostRing(ring: *HostRing) void {
        if (ring.host_ptr != null) mem.ram.getPtr(.staging).give(ring.bytes);
        if (vulkan()) Vk.freeHostRing(ring) else Cuda.freeHostRing(ring);
    }
    /// VRAM the CPU can address too, uncached there and not cleared (Vulkan only), counted in
    /// account `a` until freeBar.
    pub fn allocBar(a: mem.Vram, bytes: usize) !HostRing {
        if (metal or !vulkan()) return error.Unsupported;
        if (ctxDead()) return error.GpuDead;
        const r = try Vk.allocBar(bytes);
        ledger.note(r.dev_ptr, a, bytes);
        return r;
    }
    pub fn freeBar(ring: *HostRing) void {
        ledger.drop(ring.dev_ptr);
        Vk.freeHostRing(ring);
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
    pub fn lastError() c_int {
        return if (vulkan() or metal) 0 else Cuda.lastError();
    }
    pub fn graphsAvailable() bool {
        return if (vulkan()) Vk.graphsAvailable() else Cuda.graphsAvailable();
    }
    pub fn noBarrier(s: Stream) void {
        if (vulkan()) Vk.noBarrier(s);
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
        const ok = watch.run(.cuda, c("init"), .{ordinal}) and (!t or kit.vramOk());
        if (t and !ok) kit.gpuRefused();
        return ok;
    }
    pub fn deviceCount() c_int {
        return watch.run(.cuda, c("device_count"), .{});
    }
    pub fn candidatesInto(buf: []Cand) []Cand {
        var k: usize = 0;
        for (buf, 0..) |*cand, i| {
            var d: DevInfo = undefined;
            if (!zinc_cuda_dev_info_at(@intCast(i), &d)) continue;
            cand.* = .{ .ordinal = @intCast(i), .vram_total = d.vram_total, .vram_free = d.vram_free, .cc = ccOf(&d), .usable = cudaUsable(&d) };
            @memcpy(&cand.name, &d.name);
            k += 1;
        }
        return buf[0..k];
    }
    pub fn setDevice(ordinal: c_int) bool {
        return watch.run(.cuda, c("set_device"), .{ordinal});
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
    pub fn lastError() c_int {
        return if (hip) zinc_hip_last_error() else zinc_cuda_last_error();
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
    /// First compile is slow like a JIT, so it gets the same one-line warning.
    pub fn loadSource(src: [*:0]const u8, headers: []const Header) !Module {
        var names: [8][*:0]const u8 = undefined;
        var texts: [8][*:0]const u8 = undefined;
        for (headers, 0..) |h, i| {
            names[i] = h.name;
            texts[i] = h.text;
        }
        const Ctx = struct { src: [*:0]const u8, names: *[8][*:0]const u8, texts: *[8][*:0]const u8, n: c_int };
        const ctx = Ctx{ .src = src, .names = &names, .texts = &texts, .n = @intCast(headers.len) };
        return timedLoad(Ctx, ctx, struct {
            fn load(k: Ctx) !Module {
                return zinc_hip_load_source(k.src, k.n, k.names, k.texts) orelse error.PtxLoadFailed;
            }
        }.load, true);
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
        return timedLoad([*:0]const u8, ptx, struct {
            fn load(p: [*:0]const u8) !Module {
                return c("load_ptx")(p) orelse error.PtxLoadFailed;
            }
        }.load, !hip and isPtx(std.mem.span(ptx)));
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

test "auto --gpu tries CUDA as --gpu 0 does: an NVIDIA card runs on CUDA, so its display is known" {
    const kit = @import("../testkit.zig");
    if (metal or hip or std.c.getenv("ZINC_GPU") != null or !kit.gpuAllowed()) return error.SkipZigTest;
    // (the probe makes ordinal 0 current: one card, so no other test's device moves)
    if (zinc_cuda_device_count() != 1) return kit.skip("one CUDA card", .{});
    const was_chosen = chosen;
    const was_api = api;
    defer {
        chosen = was_chosen;
        api = was_api;
    }
    chosen = false;
    choose(auto_ordinal);
    try std.testing.expectEqual(Api.cuda, api);
    try std.testing.expect(displayOn() != null);
}

fn fakeCand(ord: c_int, cc: c_int, total_gib: u64) Cand {
    var cand: Cand = .{ .ordinal = ord, .cc = cc, .vram_total = total_gib << 30, .vram_free = total_gib << 30 };
    cand.usable = cc >= min_cc;
    return cand;
}

test "pickCuda: K2200 (5.0) first, GTX 1080 (6.1) second picks the 1080" {
    const cs = [_]Cand{ fakeCand(0, 50, 4), fakeCand(1, 61, 8) };
    const p = pickCuda(&cs);
    try std.testing.expectEqual(@as(?usize, 1), p.idx);
    try std.testing.expectEqual(@as(c_int, 1), cs[p.idx.?].ordinal);
}

test "pickCuda: 1080 first, K2200 second picks the 1080" {
    const cs = [_]Cand{ fakeCand(0, 61, 8), fakeCand(1, 50, 4) };
    try std.testing.expectEqual(@as(?usize, 0), pickCuda(&cs).idx);
}

test "pickCuda: most VRAM among capable cards; equal cards keep the first" {
    const big = [_]Cand{ fakeCand(0, 61, 8), fakeCand(1, 86, 24) };
    try std.testing.expectEqual(@as(?usize, 1), pickCuda(&big).idx);
    const eq = [_]Cand{ fakeCand(0, 86, 8), fakeCand(1, 86, 8) };
    try std.testing.expectEqual(@as(?usize, 0), pickCuda(&eq).idx);
}

test "pickCuda: no capable card (only a K2200) picks nothing" {
    const cs = [_]Cand{fakeCand(0, 50, 4)};
    try std.testing.expectEqual(@as(?usize, null), pickCuda(&cs).idx);
    try std.testing.expectEqual(@as(?usize, null), pickCuda(&.{}).idx);
}

test "cudaUsable: 5.0 out, 6.1 in" {
    var d: DevInfo = std.mem.zeroes(DevInfo);
    d.cc_major = 5;
    d.cc_minor = 0;
    try std.testing.expect(!cudaUsable(&d));
    d.cc_major = 6;
    d.cc_minor = 1;
    try std.testing.expect(cudaUsable(&d));
}

test "pickVulkan: most VRAM within the best type; a bigger integrated loses" {
    var small: Cand = fakeCand(0, 13, 4);
    small.rank = 0;
    small.usable = true;
    var big: Cand = fakeCand(1, 13, 16);
    big.rank = 0;
    big.usable = true;
    var igpu: Cand = fakeCand(2, 13, 32);
    igpu.rank = 1;
    igpu.usable = true;
    const cs = [_]Cand{ small, big, igpu };
    try std.testing.expectEqual(@as(?usize, 1), pickVulkan(&cs).idx);
    const none = [_]Cand{fakeCand(0, 11, 8)}; // usable=false: API < 1.2
    try std.testing.expectEqual(@as(?usize, null), pickVulkan(&none).idx);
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

test "a slow first PTX load warns, a cache hit does not" {
    // The message logic, with an injected slow load (no GPU needed).
    var buf: [256]u8 = undefined;
    var aw: std.Io.Writer = .fixed(&buf);
    const saved = jit_sink;
    const saved_wait = jit_warn_after_ns;
    const saved_announced = jit_announced.swap(false, .acq_rel);
    defer jit_sink = saved;
    defer jit_warn_after_ns = saved_wait;
    defer _ = jit_announced.swap(saved_announced, .acq_rel);
    jit_sink = &aw;
    jit_warn_after_ns = 50 * std.time.ns_per_ms;
    const Ctx = struct { sleep_ns: u64 = 0, ran: bool = false };
    const load = struct {
        fn f(ctx: *Ctx) !Module {
            ctx.ran = true;
            if (ctx.sleep_ns != 0) sleepNs(ctx.sleep_ns);
            return @ptrFromInt(1);
        }
    }.f;
    // Slow load that needs JIT: the line appears (during the load).
    var slow = Ctx{ .sleep_ns = 200 * std.time.ns_per_ms };
    _ = try timedLoad(*Ctx, &slow, load, true);
    try std.testing.expect(slow.ran);
    try std.testing.expectEqualStrings(jit_msg, aw.buffered());
    // Fast load (driver cache hit): silent.
    aw = .fixed(&buf);
    var fast = Ctx{};
    _ = try timedLoad(*Ctx, &fast, load, true);
    try std.testing.expect(fast.ran);
    try std.testing.expectEqual(@as(usize, 0), aw.buffered().len);
    // Slow load, no JIT needed (matching SASS): silent.
    var sass = Ctx{ .sleep_ns = 200 * std.time.ns_per_ms };
    _ = try timedLoad(*Ctx, &sass, load, false);
    try std.testing.expect(sass.ran);
    try std.testing.expectEqual(@as(usize, 0), aw.buffered().len);
}

test "ptxTargetCc and isPtx" {
    try std.testing.expectEqual(@as(?u32, 61), ptxTargetCc(".target sm_61\n"));
    try std.testing.expectEqual(@as(?u32, 75), ptxTargetCc("x.target sm_75 "));
    try std.testing.expectEqual(@as(?u32, null), ptxTargetCc(".target"));
    try std.testing.expectEqual(@as(?u32, null), ptxTargetCc(".target sm_x"));
    // PTX ships no SASS: the driver JIT-compiles it even when .target
    // matches the card (e.g. sm_61 PTX on a cc 6.1 GTX 1080).
    try std.testing.expect(isPtx(".target sm_61"));
    try std.testing.expect(isPtx(".target sm_86"));
    try std.testing.expect(!isPtx("no target here"));
    try std.testing.expect(!isPtx(".target sm_x"));
}

test {
    _ = @import("metal.zig");
    if (!metal) _ = @import("hip_test.zig");
    if (!metal) _ = @import("vulkan.zig");
    _ = @import("vk/smem_test.zig");
}
