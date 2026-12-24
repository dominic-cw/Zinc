const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const mem = @import("../mem/mem.zig");
const Mat = @import("mat.zig").Mat;
const diag = @import("diag.zig");
const tcache = @import("trunk_cache.zig");
const spec = @import("mv_spec.zig");
const ktune = @import("ktune.zig");

/// The kernels: PTX, or MSL on Apple GPUs (the same names and parameters).
const ptx: [:0]const u8 = if (hal.metal) @import("../gpu/metal.zig").source else @embedFile("../gpu/matvec.ptx");
/// The same kernels for compute 6.x and older drivers (PTX ISA 6.4), without tensor cores.
const ptx61: [:0]const u8 = @embedFile("../gpu/matvec_sm61.ptx");
/// Compute 8.0+ kernels (int8 mma m16n8k32), loaded beside ptx on such cards.
const ptx80: [:0]const u8 = if (hal.metal) "" else @embedFile("../gpu/matvec_sm80.ptx");
/// Compute 12.0+ kernels (Blackwell 256-bit streaming, wider dynamic-smem TC/GDN/expert tiles).
const ptx120: [:0]const u8 = if (hal.metal) "" else @embedFile("../gpu/matvec_sm120.ptx");
/// ZINC_HIP=1: the same kernels as CUDA-dialect source for hipRTC (docs/37), no PTX.
const hip_src: [:0]const u8 = @embedFile("../gpu/matvec.cu");
const hip_headers = [_]hal.Header{
    .{ .name = "zinc_hip_compat.h", .text = @embedFile("../gpu/hip/compat.h") },
    .{ .name = "mv_spec.cuh", .text = @embedFile("../gpu/mv_spec.cuh") },
    .{ .name = "mv_spec_instances.inc", .text = @embedFile("../gpu/mv_spec_instances.inc") },
    .{ .name = "mm_skinny.cuh", .text = @embedFile("../gpu/mm_skinny.cuh") },
    .{ .name = "gdn_tree.cuh", .text = @embedFile("../gpu/gdn_tree.cuh") },
    .{ .name = "xexact.cuh", .text = @embedFile("../gpu/xexact.cuh") },
};
/// Below this many rows, a block per row keeps the card busy; above, a warp per row.
const warp_rows_min = 1024;
fn envIs(name: [*:0]const u8, val: []const u8) bool {
    return if (std.c.getenv(name)) |v| std.mem.eql(u8, std.mem.span(v), val) else false;
}
/// ZINC_NO_GROUP=1: matrices uploaded together still run one launch each (A/B).
var group_off = false;
/// ZINC_NO_GEMM=1: the old batched int8 kernel (float activations) for prefill (A/B).
var gemm_off = false;
/// ZINC_NO_TC=1: prefill GEMMs of 64+ tokens on dp4a (mm_q8q8), not the tensor cores.
pub var tc_off = false;
pub var tc_calls: usize = 0; // tests check the path ran
pub var tc80_calls: usize = 0;
pub var bf80_calls: usize = 0; // bf16 weights on the tensor cores (mm_bf16_tc80)
/// ZINC_BF16_TC=0: bf16 GEMMs on mm_bf16 (F32 activations, CUDA cores), not the tensor cores.
pub var bf_tc_off = false;
/// ZINC_VK_F16_GEMM=0 (Vulkan): prefill's GEMMs stay on the int8 cooperative matrices (and bf16
/// weights on mm_bf16), mm_q8q8's floats bit for bit; else the f16 ones (gemmf.comp), f32 sums.
pub var tcf_off = false;
pub var tcf_calls: usize = 0;
/// Direct q4g x q8 SM80 TC GEMM: opt-in ZINC_MM_Q4TC=1 (default off: the unpack+TC GEMM
/// path stays the default so default numerics are unchanged). ZINC_MM_Q4TC=0 also disables.
var q4tc_off = true;
/// ZINC_MM_Q6TC=0: disable direct q6g x q8 TC GEMM (A/B).
pub var q6tc_off = false;
/// Fused prefill hyper-up mix TC kernel: opt-in ZINC_HC_PF=1 (default off, same reason:
/// its reduction order differs from mmDev+k_mix_qn, so default prefill logits stay put).
var hcpf_off = true;
/// Up to this many rows of X run the skinny kernels (rounds); ZINC_NO_SKINNY=1: the
/// batched ones (A/B).
pub const skinny_max = 16;
pub var skinny_off = false;
/// Most bytes of int8 rows a q6 weight is unpacked into at a time (mmQ6): larger matrices
/// (the lm_head) are unpacked and multiplied in row chunks. Tests lower it.
pub var q6_chunk_cap: usize = 64 << 20;

/// Weights copied to VRAM, and one-token matvecs over them.
const prof = @import("gpu_prof.zig");
const handoff = @import("handoff.zig");

/// Byte sizes of a PTX entry's parameters (what the driver copies for a launch).
const Params = struct { n: u8 = 0, size: [Gpu.max_params]u8 = @splat(0) };

/// The parameters of entry `name` in `src`; null if missing or not all 4/8-byte scalars.
fn ptxParams(src: []const u8, name: []const u8) ?Params {
    var at: usize = 0;
    const start = while (std.mem.indexOfPos(u8, src, at, ".entry ")) |i| {
        at = i + 7;
        const rest = src[at..];
        if (std.mem.startsWith(u8, rest, name) and rest.len > name.len and rest[name.len] == '(') break at + name.len + 1;
    } else return null;
    const end = std.mem.indexOfScalarPos(u8, src, start, ')') orelse return null;
    var ps: Params = .{};
    var lines = std.mem.tokenizeScalar(u8, src[start..end], '\n');
    while (lines.next()) |line| {
        const t = std.mem.trim(u8, line, " \t,\r");
        if (t.len == 0) continue;
        if (!std.mem.startsWith(u8, t, ".param .") or t.len < 11 or ps.n == Gpu.max_params) return null;
        ps.size[ps.n] = switch (t[9]) { // .param .u32 / .f32 / .u64 ...
            '6' => 8,
            '3' => 4,
            else => return null,
        };
        ps.n += 1;
    }
    return ps;
}

/// ptxParams, or on Metal and Vulkan what the HAL read from the kernel.
fn kernelParams(f: hal.Func, src: []const u8, name: []const u8) ?Params {
    if (!hal.metal and !hal.vulkan()) return ptxParams(if (hal.hip) ptx else src, name);
    var sz: [24]u8 = undefined;
    const n = B.paramSizes(f, &sz) orelse return null;
    if (n > Gpu.max_params) return null;
    var ps: Params = .{ .n = @intCast(n) };
    @memcpy(ps.size[0..n], sz[0..n]);
    return ps;
}

pub const Gpu = struct {
    gpa: std.mem.Allocator,
    mod: hal.Module,
    mod80: hal.Module = null, // ptx80, on cc >= 8.0 beside the sm_75 kernels
    mod120: hal.Module = null, // ptx120, on cc >= 12.0 beside the sm_80 kernels
    src: [:0]const u8 = ptx, // the module's PTX (ptxParams)
    src80: [:0]const u8 = ptx80,
    src120: [:0]const u8 = ptx120,
    src_owned: bool = false,
    src80_owned: bool = false,
    src120_owned: bool = false,
    mma_ok: bool = false,
    warp: [3]hal.Func, // indexed by Mat.Enc
    block: [3]hal.Func,
    batch: [3]hal.Func, // n tokens at once
    q8: [3]hal.Func, // int8 weights: warp, block, batch
    q8g: [3]hal.Func, // int8 with a scale per 2^gl, float activations
    stream: hal.Stream,
    regions: std.ArrayList(Region) = .empty, // sorted by host address
    resident_bytes: u64 = 0,
    /// The ledger account weight uploads count in (offload.Options.acct sets it; uploads,
    /// like `regions`, run on one thread at a time).
    weights: mem.Vram = .trunk,
    dx: hal.DevPtr = 0,
    dy: hal.DevPtr = 0,
    hx: hal.HostRing = .{},
    hy: hal.HostRing = .{},
    cap: usize = 0, // floats in each of dx, dy, hx, hy
    launches: u64 = 0,
    misses: u64 = 0, // matvecs on matrices not in VRAM
    busy_ns: u64 = 0, // wall time inside GPU calls, copies and waits included
    trips: u64 = 0, // upload-launch-download-wait round trips
    failed: bool = false,
    kind: enum { auto, warp, block } = .auto, // tests force one kernel
    // CUDA graphs for the device step: each run of launches between copies is a segment,
    // recorded once and replayed with one call while its launches stay the same.
    graphs_on: bool = false,
    next_no_barrier: bool = false,
    seg: usize = 0,
    segs: std.ArrayList(Seg) = .empty,
    mode: enum { direct, capturing, buffering } = .direct,
    sig: u64 = 0,
    pend: std.ArrayList(Pending) = .empty,
    replays: u64 = 0,
    rerecords: u64 = 0,
    k_gemm: ?hal.Func = null, // mm_q8q8
    k_gemm_tc: ?hal.Func = null, // mm_q8q8_tc
    k_gemm_tc64: ?hal.Func = null, // mm_q8q8_tc64 (Vulkan 64x64 small-row tile)
    k_q4_tc: ?[2]hal.Func = null, // Vulkan direct q4 coop: mm_q4q8_tc, mm_q4q8_tc64
    k_q6_tc: ?[2]hal.Func = null, // Vulkan direct q6 coop: mm_q6q8_tc, mm_q6q8_tc64
    k_tck: ?[2]hal.Func = null, // Vulkan: mm_q8q8_tck, k_ksum
    k_tcf: ?[4]hal.Func = null, // Vulkan: mm_q8q8_tcf, mm_q4q8_tcf, mm_bf16_tcf, k_f16_rows (null: none here)
    coop: bool = false, // Vulkan: int8 cooperative matrices (mm_q8q8_tc)
    k_gemm80: ?[2]hal.Func = null, // mm_q8q8_tc80/tc120, mm_q8q8_tc80s/tc120s
    k_gemm80_smem: [2]u32 = .{ 0, 0 },
    k_bf80: ?[3]hal.Func = null, // k_f16_rows, mm_bf16_tc80, mm_bf16_tc80s
    bq: hal.DevPtr = 0, // int8 (or F16) copy of a token chunk for the GEMMs, and its scales
    bs: hal.DevPtr = 0,
    bcap: usize = 0, // bytes of bq (bs: a sixteenth)
    bq_of: [4]usize = @splat(0), // x, cols, n and kind (0 int8, 1 F16) bq holds; mmDevEach reuses it
    bq_keep: bool = false,
    bq_pre: bool = false, // rowsQ: a kernel wrote bq for the next multiply (one only)
    // int8 activations for int8 weights (dp4a): set by the device step
    act8: bool = false,
    /// bf16 GEMMs of 17+ tokens on the tensor cores (F16 activations): prefill_dev sets it;
    /// rounds and batches keep mm_bf16's floats (plain steps' sums).
    bf_tc: bool = false,
    xslots: [8]XSlot = undefined,
    n_xslots: usize = 0,
    hcum: ?hal.Func = null, // k_hc_up_mix4 (CUDA's mv_spec only); hcum_off: not in this module
    hcum_120: ?hal.Func = null, // k_hc_up_mix2_120 (Blackwell single-wave)
    hcum_q6: ?hal.Func = null, // k_hc_up_mix4_q6
    hcum_cnt: hal.DevPtr = 0, // zeroed atomic counters [hcum_cnt_n] for k_hc_up_mix4
    hcum_cnt_n: usize = 0,
    hcum_120_off: bool = false,
    kt_file: ktune.File = undefined, // autotune cache (ktune.zig); kt_loaded/kt_off gate it
    kt_loaded: bool = false,
    kt_off: bool = false, // ZINC_TUNE=0, or no cache home: today's choices, no timing
    kt_deadline: u64 = 0, // ktune budget for this process (mono ns)
    kt_arena: ?std.heap.ArenaAllocator = null, // parse storage for the cache file (ktLoad); null cold
    kt_done: std.HashMapUnmanaged(ktune.Key, void, ktune.KeyCtx, 80) = .empty, // keys already decided (cached, tuned this run, or skipped)
    kt_dirty: bool = false,
    gemm80s: std.HashMapUnmanaged(ktune.Key, u1, ktune.KeyCtx, 80) = .empty, // mm_q8q8_tc80/80s choice per (rows, cols, n); 1 = the 64-row tile
    hcum_off: bool = false,
    hcum_q6_off: bool = false,
    siluq: ?hal.Func = null, // k_mv_silu_q8_512, likewise
    siluq_q4: ?hal.Func = null, // k_mv_silu_q4_512_r2
    siluq_q6: ?hal.Func = null, // k_mv_silu_q6_512_r2
    siluq_off: bool = false,
    siluq_q4_off: bool = false,
    siluq_q6_off: bool = false,
    k8: ?[3]hal.Func = null, // k_quant_x, mv_warp_q8q8, mv_block_q8q8 (looked up once)
    k8_r2: ?[2]hal.Func = null, // Vulkan 2-row twins: mv_warp_q8q8_r2, mv_block_q8q8_r2
    k_q4_mv: ?[2]hal.Func = null, // Vulkan 2-row q4 decode: mv_warp_q4q8_r2, mv_block_q4q8_r2
    k_q6_mv: ?[2]hal.Func = null, // Vulkan 2-row q6 decode: mv_warp_q6q8_r2, mv_block_q6q8_r2
    k_skinny: [7][2]?hal.Func = @splat(@splat(null)), // [SkinnyFmt][warp]
    params: std.AutoHashMapUnmanaged(hal.Func, Params) = .empty, // sizes for graph records
    cache: ?*tcache.Cache = null, // the converted trunk on disk, during gpu_opt.setup
    waiting: bool = false, // segEnd called by get (profiles tell such segments apart)
    k_spin: hal.Func = null,
    hand: handoff.Handoff = .{}, // gets and puts by kernel (handoff.zig)
    spec: spec.Table = .{}, // matvecs built for the model's widths (mv_spec.zig)
    q6w: hal.DevPtr = 0, // scratch: q6 rows unpacked to int8 rows for the GEMMs (mmQ6), bytes in q6w_cap
    q6w_cap: usize = 0,
    q6y: hal.DevPtr = 0, // scratch: a row chunk's outputs, [n][chunk], before k_rows_scatter
    q6y_cap: usize = 0,
    k_q6: ?[2]hal.Func = null, // k_q6_unpack, k_rows_scatter
    k_q4_unpack: ?hal.Func = null,
    k_q4_80: ?[2]hal.Func = null, // mm_q4q8_tc80/tc120, mm_q4q8_tc80s/tc120s (direct q4x8 TC GEMM)
    k_q4_80_smem: [2]u32 = .{ 0, 0 },
    k_q4_80_off: bool = false,
    k_q6_80: ?[2]hal.Func = null, // mm_q6q8_tc80/tc120, mm_q6q8_tc80s/tc120s (direct q6x8 TC GEMM)
    k_q6_80_smem: [2]u32 = .{ 0, 0 },
    k_q6_80_off: bool = false,
    k_hcpf: ?hal.Func = null, // mm_hc_up_mix_tc80 (fused prefill hyper-up+mix)
    k_hcpf_off: bool = false,
    dropping_graphs: bool = false, // re-entry guard for dropGraphs (a free inside it)

    /// A resident matrix. Int8 ones have narrower rows on the device than on the host, so a
    /// row view maps by row index.
    const Region = struct { host: usize, len: usize, dev: hal.DevPtr, q8: bool = false, gl: u8 = 6, fact: bool = false, host_row: usize = 0, dev_row: usize = 0, owned: bool = true, group_rows: u32 = 0, q6: bool = false, q4: bool = false };
    /// fact: int8 weights read with float activations (never the dp4a kernels).
    /// q6/q4: q6g/q4g rows, only the q6/q4 kernels and unpack read them; q8 and gl 6 are
    /// set too, so nothing treats them as float rows.
    pub const Hit = struct { dev: hal.DevPtr, q8: bool, gl: u8 = 6, fact: bool = false, group_rows: u32 = 0, q6: bool = false, q4: bool = false };
    const Seg = struct { exec: ?*anyopaque = null, sig: u64 = 0 };
    pub const XSlot = struct { src: hal.DevPtr, cols: usize, xq: hal.DevPtr, xs: hal.DevPtr };
    /// Most kernel params a graph segment records (k_xloop_route has 22 with the route bias).
    const max_params = 24;
    pub const bank_segs = 1024;
    const Pending = struct { f: hal.Func, grid: [3]u32, block: [3]u32, smem: u32, no_barrier: bool = false, n: usize, vals: [max_params]u64 };

    pub fn init(gpa: std.mem.Allocator, ordinal: c_int) !*Gpu {
        prof.init();
        handoff.Handoff.init();
        group_off = libc.getenv("ZINC_NO_GROUP") != null;
        gemm_off = libc.getenv("ZINC_NO_GEMM") != null;
        skinny_off = libc.getenv("ZINC_NO_SKINNY") != null;
        if (hal.metal and !hal.metalWanted()) {
            diag.set("the Metal backend is experimental: ZINC_GPU=metal (or ZINC_METAL=1) turns it on (docs/32)", .{});
            return error.NoGpu;
        }
        tc_off = libc.getenv("ZINC_NO_TC") != null;
        bf_tc_off = if (libc.getenv("ZINC_BF16_TC")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
        tcf_off = if (libc.getenv("ZINC_VK_F16_GEMM")) |v| std.mem.eql(u8, std.mem.span(v), "0") else @import("builtin").is_test; // (tests compare floats: theirs say so)
        q4tc_off = if (libc.getenv("ZINC_MM_Q4TC")) |v| !std.mem.eql(u8, std.mem.span(v), "1") else true;
        q6tc_off = if (libc.getenv("ZINC_MM_Q6TC")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
        hcpf_off = if (libc.getenv("ZINC_HC_PF")) |v| !std.mem.eql(u8, std.mem.span(v), "1") else true;
        if (!B.init(ordinal)) {
            if (hal.hip) diag.set("HIP: {s}", .{B.hipStatus()}) else if (ordinal == hal.auto_ordinal) diag.set("no capable GPU (need compute 6.1+; see zn doctor)", .{}) else diag.set("no GPU {d} (no NVIDIA driver or Vulkan device, or ZINC_GPU=cpu)", .{ordinal});
            return error.NoGpu;
        }
        errdefer B.shutdown();
        const free0 = if (B.memInfo()) |m| m.free else 0;
        var src = ptx;
        var src_owned = false;
        var mma_ok = false;
        const mod = loadMod(gpa, &src, &src_owned, &mma_ok) orelse {
            if (src_owned) gpa.free(src);
            diag.set("the driver rejected the kernels (needs compute 6.1+ and a CUDA 10.1+ driver)", .{});
            return error.NoGpu;
        };
        errdefer if (src_owned) gpa.free(src);
        const self = try gpa.create(Gpu);
        errdefer gpa.destroy(self);
        self.* = .{ .gpa = gpa, .mod = mod, .src = src, .src_owned = src_owned, .mma_ok = mma_ok, .warp = undefined, .block = undefined, .batch = undefined, .q8 = undefined, .q8g = undefined, .stream = B.createStream() orelse return error.NoGpu };
        errdefer self.params.deinit(gpa);
        self.mod80 = load80(self);
        self.mod120 = load120(self);
        if (B.memInfo()) |m| mem.kernels.store(free0 -| m.free, .monotonic); // (the ledger's row)
        const has_mma = if (B.info()) |d| d.has_fp16_mma else false;
        self.coop = if (hal.vulkan()) has_mma else if (hal.hip) has_mma and (B.getFunc(self.mod, "mm_q8q8_tc") catch null) != null else false;
        errdefer if (self.mod80 != null) B.unloadModule(self.mod80);
        errdefer if (self.mod120 != null) B.unloadModule(self.mod120);
        errdefer if (self.src80_owned) gpa.free(self.src80);
        errdefer if (self.src120_owned) gpa.free(self.src120);
        // float encodings only: q8r64 matrices always go up as int8 (uploadQ8)
        inline for ([_]Mat.Enc{ .bf16, .f16, .f32 }, 0..) |enc, i| {
            comptime std.debug.assert(@backingInt(enc) == i);
            self.warp[i] = try self.func("mv_warp_" ++ @tagName(enc));
            self.block[i] = try self.func("mv_block_" ++ @tagName(enc));
            self.batch[i] = try self.func("mm_" ++ @tagName(enc));
        }
        self.q8 = .{ try self.func("mv_warp_q8"), try self.func("mv_block_q8"), try self.func("mm_q8") };
        self.q8g = .{ try self.func("mv_warp_q8g"), try self.func("mv_block_q8g"), try self.func("mm_q8g") };
        self.spec.off = if (libc.getenv("ZINC_SPEC")) |v| std.mem.eql(u8, std.mem.span(v), "0") else hal.vulkan(); // (none on Vulkan yet)
        // ZINC_MVS_RW: most weight rows a matvec group takes (default 1: the plain kernels)
        self.spec.max_rw = if (libc.getenv("ZINC_MVS_RW")) |v| std.fmt.parseInt(u16, std.mem.span(v), 10) catch 2 else 2;
        self.ktInit();
        self.loadTune();
        if (hal.vulkan()) {
            if (!graph_hook_done) {
                graph_hook_done = true;
                hal.Backend.onGraphInvalidate(&dropLiveGraphs);
            }
            liveAdd(self);
        }
        return self;
    }

    fn readPtxOverride(gpa: std.mem.Allocator, name: []const u8) ?[:0]u8 {
        const dir_z = libc.getenv("ZINC_PTX_DIR") orelse return null;
        const dir = std.mem.span(dir_z);
        if (dir.len == 0) return null;
        var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const p = std.fmt.bufPrint(&buf, "{s}/{s}", .{ dir, name }) catch return null;
        const io = std.Io.Threaded.global_single_threaded.io();
        return std.Io.Dir.cwd().readFileAllocOptions(io, p, gpa, .limited(64 << 20), .of(u8), 0) catch null;
    }

    /// An override module is usable only if it has the kernels init look up first
    /// (a stale matvec.ptx loads fine but lacks them: probe, else init dies later).
    fn modUsable(m: hal.Module, names: []const [*:0]const u8) bool {
        for (names) |n| _ = B.getFunc(m, n) catch return false;
        return true;
    }

    /// The sm_75 kernels, else (compute < 7.5, ZINC_PTX=61, or a driver older than the
    /// sm_75 PTX's CUDA 13.5) the sm_61 ones; `src` says which.
    fn loadMod(gpa: std.mem.Allocator, src: *[:0]const u8, owned: *bool, mma_ok: *bool) ?hal.Module {
        if (hal.metal or hal.vulkan()) return B.loadPtx(ptx) catch null; // MSL or SPIR-V: one set
        if (comptime !hal.metal) {
            if (hal.hip) {
                src.* = hip_src;
                return B.loadSource(hip_src, &hip_headers) catch null;
            }
        }
        const cc = if (B.info()) |d| d.cc_major * 10 + d.cc_minor else 0;
        const force = if (libc.getenv("ZINC_PTX")) |v| std.mem.eql(u8, std.mem.span(v), "61") else false;
        if (!force and cc >= 75) {
            if (readPtxOverride(gpa, "matvec.ptx")) |ov| {
                if (B.loadPtx(ov)) |m| {
                    if (modUsable(m, &.{
                        "mv_warp_bf16", "mv_warp_f16",  "mv_warp_f32", "mv_block_bf16", "mv_block_f16", "mv_block_f32",
                        "mm_bf16",      "mm_f16",       "mm_f32",      "mv_warp_q8",    "mv_block_q8",  "mm_q8",
                        "mv_warp_q8g",  "mv_block_q8g", "mm_q8g",
                    })) {
                        src.* = ov;
                        owned.* = true;
                        mma_ok.* = true;
                        return m;
                    }
                    B.unloadModule(m);
                    std.debug.print("zn: ZINC_PTX_DIR matvec.ptx lacks the core kernels; using the builtin ones\n", .{});
                } else |_| {}
                gpa.free(ov);
            }
            if (B.loadPtx(ptx)) |m| {
                mma_ok.* = true;
                return m;
            } else |_| {}
            std.debug.print("zn: the driver rejected the sm_75 kernels; using the sm_61 ones\n", .{});
        }
        if (readPtxOverride(gpa, "matvec_sm61.ptx")) |ov| {
            if (B.loadPtx(ov)) |m| {
                if (modUsable(m, &.{
                    "mv_warp_bf16", "mv_warp_f16",  "mv_warp_f32", "mv_block_bf16", "mv_block_f16", "mv_block_f32",
                    "mm_bf16",      "mm_f16",       "mm_f32",      "mv_warp_q8",    "mv_block_q8",  "mm_q8",
                    "mv_warp_q8g",  "mv_block_q8g", "mm_q8g",
                })) {
                    src.* = ov;
                    owned.* = true;
                    return m;
                }
                B.unloadModule(m);
                std.debug.print("zn: ZINC_PTX_DIR matvec_sm61.ptx lacks the core kernels; using the builtin ones\n", .{});
            } else |_| {}
            gpa.free(ov);
        }
        src.* = ptx61;
        return B.loadPtx(ptx61) catch null;
    }

    /// ptx80 on cc >= 8.0 beside the sm_75 kernels (not with ZINC_PTX=75 or 61), else null.
    fn load80(self: *Gpu) hal.Module {
        if (hal.metal or hal.vulkan()) return null;
        if (!self.hasMma()) return null;
        const d = B.info() orelse return null;
        if (d.cc_major < 8) return null;
        if (libc.getenv("ZINC_PTX")) |v| if (std.mem.eql(u8, std.mem.span(v), "75")) return null;
        if (readPtxOverride(self.gpa, "matvec_sm80.ptx")) |ov| {
            if (B.loadPtx(ov)) |m| {
                if (modUsable(m, &.{ "mm_bf16_tc80", "mm_q8q8_tc80", "k_f16_rows" })) {
                    self.src80 = ov;
                    self.src80_owned = true;
                    return m;
                }
                B.unloadModule(m);
                std.debug.print("zn: ZINC_PTX_DIR matvec_sm80.ptx lacks the core kernels; using the builtin ones\n", .{});
            } else |_| {}
            self.gpa.free(ov);
        }
        return B.loadPtx(ptx80) catch null;
    }

    /// Kernel `name` of ptx80, or null without it.
    pub fn func80(self: *Gpu, name: [*:0]const u8) !?hal.Func {
        if (self.mod80 == null) return null;
        const f = try B.getFunc(self.mod80, name);
        prof.name(f, name);
        const g = try self.params.getOrPut(self.gpa, f);
        if (!g.found_existing) g.value_ptr.* = ptxParams(self.src80, std.mem.span(name)) orelse {
            self.params.removeByPtr(g.key_ptr);
            return error.PtxParams;
        };
        return f;
    }

    /// ptx120 on cc >= 12.0 beside the sm_80 kernels (not with ZINC_PTX=80, 75 or 61), else null.
    fn load120(self: *Gpu) hal.Module {
        if (hal.metal or hal.vulkan() or hal.hip) return null;
        if (self.mod80 == null) return null;
        const d = B.info() orelse return null;
        if (d.cc_major < 12) return null;
        if (libc.getenv("ZINC_PTX")) |v| {
            const s = std.mem.span(v);
            if (std.mem.eql(u8, s, "80") or std.mem.eql(u8, s, "75") or std.mem.eql(u8, s, "61")) return null;
        }
        if (readPtxOverride(self.gpa, "matvec_sm120.ptx")) |ov| {
            if (B.loadPtx(ov)) |m| {
                self.src120 = ov;
                self.src120_owned = true;
                return m;
            } else |_| self.gpa.free(ov);
        }
        return B.loadPtx(ptx120) catch null;
    }

    /// Kernel `name` of ptx120, or null without it.
    pub fn func120(self: *Gpu, name: [*:0]const u8) !?hal.Func {
        if (self.mod120 == null) return null;
        const f = try B.getFunc(self.mod120, name);
        prof.name(f, name);
        const g = try self.params.getOrPut(self.gpa, f);
        if (!g.found_existing) g.value_ptr.* = ptxParams(self.src120, std.mem.span(name)) orelse {
            self.params.removeByPtr(g.key_ptr);
            return error.PtxParams;
        };
        return f;
    }

    /// Whether the tensor-core kernels (vision) are loaded.
    pub fn hasMma(self: *const Gpu) bool {
        return !hal.metal and !hal.vulkan() and self.mma_ok;
    }

    /// Whether mm_q8q8_tc runs: CUDA's tensor cores or Vulkan's cooperative matrices.
    pub fn hasTc(self: *const Gpu) bool {
        return self.hasMma() or self.coop;
    }

    /// zn tune's picks for this GPU, driver and PTX (none in tests).
    fn loadTune(self: *Gpu) void {
        if (@import("builtin").is_test) return;
        var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const p = self.tunePath(&buf) catch return;
        const io = std.Io.Threaded.global_single_threaded.io();
        const text = std.Io.Dir.cwd().readFileAlloc(io, p, self.gpa, .limited(1 << 20)) catch return;
        defer self.gpa.free(text);
        self.spec.parse(self.gpa, text) catch {};
    }

    // ---- per-GPU autotune (ktune.zig): one line per pick, the file is the cache ----

    fn ktHeader(self: *Gpu) !ktune.Header {
        const d = B.info() orelse return error.NoGpu;
        const cc = try std.fmt.allocPrint(self.gpa, "{d}.{d}", .{ d.cc_major, d.cc_minor });
        const gpu = try self.gpa.dupe(u8, d.nameSlice());
        const drv = try self.gpa.dupe(u8, spec.driver());
        return .{ .gpu = gpu, .cc = cc, .driver = drv, .zn = @import("build_info").commit };
    }

    /// Autotune cache path: ~/.zinc/cache/tune/<gpu>-<cc>-<hash>.json (ktune key:
    /// device name + cc + driver + zn version). Empty string: no cache (ZINC_TUNE=0).
    pub fn ktunePath(self: *Gpu, buf: []u8) ![]u8 {
        if (self.kt_off) return buf[0..0];
        const home = std.mem.span(libc.getenv("HOME") orelse return error.NoHome);
        const io = std.Io.Threaded.global_single_threaded.io();
        const d = B.info() orelse return error.NoGpu;
        var h = std.hash.Wyhash.init(0);
        h.update(d.nameSlice());
        h.update(&.{ @intCast(d.cc_major), @intCast(d.cc_minor) });
        h.update(spec.driver());
        h.update(@import("build_info").commit);
        h.update(self.src);
        if (self.mod80 != null) h.update(self.src80);
        if (self.mod120 != null) h.update(self.src120);
        var name: [64]u8 = undefined;
        var n: usize = 0;
        for (d.nameSlice()) |ch| {
            if (n == name.len) break;
            if (std.ascii.isAlphanumeric(ch)) {
                name[n] = std.ascii.toLower(ch);
                n += 1;
            }
        }
        return std.fmt.bufPrint(buf, "{s}/{s}/cache/tune/{s}-{d}.{d}-{x:0>16}.json", .{ home, @import("../config.zig").dataDirName(io, home), name[0..n], d.cc_major, d.cc_minor, h.final() });
    }

    fn ktInit(self: *Gpu) void {
        const off = if (libc.getenv("ZINC_TUNE")) |v| ktune.disabled(std.mem.span(v)) else false;
        self.kt_off = off or hal.metal or B.info() == null or libc.getenv("HOME") == null;
        if (@import("builtin").is_test) self.kt_off = true; // (the GPU test opts in explicitly)
        self.kt_deadline = now() + ktune.budget_ms * std.time.ns_per_ms;
        if (self.kt_off) return;
        self.ktLoad();
    }

    /// Load the cache; a stale or foreign file is dropped whole (the key changed).
    fn ktLoad(self: *Gpu) void {
        const h = self.ktHeader() catch return;
        // h.gpu/cc/driver are owned by kt_file from here on (freed in deinit)
        var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const p = self.ktunePath(&buf) catch return;
        const io = std.Io.Threaded.global_single_threaded.io();
        const text = std.Io.Dir.cwd().readFileAlloc(io, p, self.gpa, .limited(16 << 20)) catch {
            self.kt_file = .{ .version = 1, .gpu = h.gpu, .cc = h.cc, .driver = h.driver, .zn = h.zn, .entries = &.{} };
            self.kt_loaded = true;
            return;
        };
        defer self.gpa.free(text);
        // parse into storage that lives as long as the Gpu (kt_arena, freed in deinit)
        self.kt_arena = std.heap.ArenaAllocator.init(self.gpa);
        const f = ktune.File.parse(self.kt_arena.?.allocator(), text) orelse {
            self.kt_file = .{ .version = 1, .gpu = h.gpu, .cc = h.cc, .driver = h.driver, .zn = h.zn, .entries = &.{} };
            self.kt_loaded = true;
            return;
        };
        // (entries point into kt_arena)
        if (!ktune.File.valid(f, h)) {
            self.kt_file = .{ .version = 1, .gpu = h.gpu, .cc = h.cc, .driver = h.driver, .zn = h.zn, .entries = &.{} };
            self.kt_loaded = true;
            return;
        }
        var entries: []ktune.Entry = self.gpa.alloc(ktune.Entry, f.entries.len) catch {
            self.kt_file = .{ .version = 1, .gpu = h.gpu, .cc = h.cc, .driver = h.driver, .zn = h.zn, .entries = &.{} };
            self.kt_loaded = true;
            return;
        };
        for (f.entries, 0..) |e, i| {
            entries[i] = .{ .kind = self.kt_arena.?.allocator().dupe(u8, e.kind) catch e.kind, .fmt = self.kt_arena.?.allocator().dupe(u8, e.fmt) catch e.fmt, .rows = e.rows, .cols = e.cols, .n = e.n, .choice = e.choice, .ns_per = e.ns_per };
        }
        self.kt_file = .{ .version = 1, .gpu = h.gpu, .cc = h.cc, .driver = h.driver, .zn = h.zn, .entries = entries };
        self.kt_loaded = true;
    }

    /// Write the cache back (only when a pick changed). Never fatal.
    fn ktSave(self: *Gpu) void {
        if (self.kt_off or !self.kt_loaded or !self.kt_dirty) return;
        var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const p = self.ktunePath(&buf) catch return;
        const io = std.Io.Threaded.global_single_threaded.io();
        std.Io.Dir.cwd().createDirPath(io, std.Io.Dir.path.dirname(p).?) catch return;
        if (std.Io.Dir.cwd().createFileAtomic(io, p, .{ .replace = true })) |file0| {
            var file = file0;
            defer file.deinit(io);
            var wb: [8192]u8 = undefined;
            var w = file.file.writer(io, &wb);
            std.json.Stringify.value(self.kt_file, .{ .whitespace = .indent_2 }, &w.interface) catch return;
            w.interface.writeByte('\n') catch return;
            w.interface.flush() catch return;
            file.replace(io) catch return;
        } else |_| {}
    }

    fn ktNote(self: *Gpu, e: ktune.Entry) void {
        const entries = self.kt_file.entries;
        for (entries, 0..) |x, i| if (std.mem.eql(u8, x.kind, e.kind) and std.mem.eql(u8, x.fmt, e.fmt) and x.rows == e.rows and x.cols == e.cols and x.n == e.n) {
            var arr = @as([]ktune.Entry, @constCast(entries));
            arr[i] = e;
            self.kt_dirty = true;
            return;
        };
        const arr = self.gpa.alloc(ktune.Entry, entries.len + 1) catch return;
        @memcpy(arr[0..entries.len], entries);
        if (entries.len > 0) self.gpa.free(entries);
        arr[entries.len] = e;
        self.kt_file.entries = arr;
        self.kt_dirty = true;
    }

    /// `zn tune` (and tests): enable even under the test tier, fresh budget.
    pub fn ktEnable(self: *Gpu) void {
        self.kt_off = false;
        self.kt_deadline = now() + ktune.budget_ms * std.time.ns_per_ms;
        if (!self.kt_loaded) self.ktLoad();
    }

    /// The cached or freshly tuned RW for a matvec shape at the default T, or null
    /// (today's choice). Runs at most once per (fmt, rows, cols) per process.
    pub fn ktMvPick(self: *Gpu, w: Hit, enc: Mat.Enc, rows_n: usize, cols_n: usize, x: hal.DevPtr) ?u16 {
        if (self.kt_off or hal.vulkan() or hal.metal or hal.hip) return null;
        const sf: ?spec.Fmt = if (w.q6 or w.q4) null else if (w.q8) (if (w.gl == 6 and !w.fact) .q8q8 else if (w.gl == 5) .q8g else null) else if (enc == .bf16) .bf16 else null;
        const fmt = sf orelse return null;
        const t = spec.default(fmt, rows_n, cols_n);
        if (t == 0) return null;
        const key: ktune.Key = .{ .kind = .mv, .fmt = @tagName(fmt), .rows = @intCast(rows_n), .cols = @intCast(cols_n) };
        if (self.kt_done.contains(key)) return null;
        if (self.kt_loaded) if (ktune.File.find(self.kt_file, key)) |e| {
            self.kt_done.put(self.gpa, key, {}) catch {};
            const rw: u16 = @intCast(@max(1, @min(4, e.choice)));
            return if (std.mem.indexOfScalar(u16, spec.rwChoices(fmt, cols_n, t), rw) != null) rw else null;
        };
        // first use: time the bit-identical RW choices on the real resident weights.
        // x == 0 (launchQ8's caller has no float x): never tune; the cached pick above
        // still applies, and tuning would quantize a null pointer inside ktTuneMv.
        // Inside an open graph segment: defer too; tuning syncs the stream, and a
        // sync during capture invalidates it (900/901), failing the whole step.
        if (x == 0 or self.mode != .direct) return null;
        self.kt_done.put(self.gpa, key, {}) catch return null;
        return self.ktTuneMv(w, fmt, rows_n, cols_n, t, x);
    }

    const KtMv = struct {
        gpu: *Gpu,
        fmt: spec.Fmt,
        w_dev: hal.DevPtr,
        x: hal.DevPtr,
        rows: u32,
        cols: u32,
        y: hal.DevPtr,
        xq: hal.DevPtr,
        xs: hal.DevPtr,
        ref: []f32,
        fn impl(ctx: *anyopaque, choice: i64) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            const g = s.gpu;
            const rw: u16 = @intCast(choice);
            const t = spec.default(s.fmt, s.rows, s.cols);
            var b: [64]u8 = undefined;
            const nm = if (rw > 1)
                try std.fmt.bufPrint(&b, "mvs_{s}_{d}_{d}_r{d}", .{ @tagName(s.fmt), s.cols, t, rw })
            else
                try std.fmt.bufPrint(&b, "mvs_{s}_{d}_{d}", .{ @tagName(s.fmt), s.cols, t });
            const f = try g.funcOwned(nm);
            const sh = spec.shape(s.rows, t, rw);
            var pw = s.w_dev;
            var py = s.y;
            var rows: u32 = s.rows;
            switch (s.fmt) {
                .q8q8 => {
                    var pq = s.xq;
                    var ps = s.xs;
                    var p = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows };
                    g.launches += 1;
                    try B.launch(f, sh.grid, sh.block, 0, g.stream, p[0..5]);
                },
                .q8g, .bf16 => {
                    var px = s.x;
                    var p = [_]?*anyopaque{ &pw, &px, &py, &rows };
                    g.launches += 1;
                    try B.launch(f, sh.grid, sh.block, 0, g.stream, p[0..4]);
                },
                .q6q8, .q4q8 => unreachable,
            }
        }
        fn run(ctx: *anyopaque, choice: i64) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            try impl(ctx, choice);
            try B.syncStream(s.gpu.stream);
        }
        fn vfy(ctx: *anyopaque, choice: i64) bool {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            const g = s.gpu;
            impl(ctx, choice) catch return false;
            B.syncStream(g.stream) catch return false;
            const got = g.gpa.alloc(f32, s.rows) catch return false;
            defer g.gpa.free(got);
            g.get(got, s.y) catch return false;
            for (got, s.ref) |a, b| if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) return false;
            return true;
        }
    };

    /// Times every RW choice for (fmt, rows, cols) at the default T on the resident
    /// weights already in VRAM; the winner feeds the spec table's `ask` (and the
    /// cache). A variant that errors or mismatches is dropped, never fatal.
    fn ktTuneMv(self: *Gpu, w: Hit, fmt: spec.Fmt, rows_n: usize, cols_n: usize, t: u16, x: hal.DevPtr) ?u16 {
        if (self.mode != .direct) return null; // tuning syncs: never inside a segment
        if (now() >= self.kt_deadline) return null;
        const rws = spec.rwChoices(fmt, cols_n, t);
        if (rws.len < 2) return null;
        // suspend graph capture before quantX/get so trials never open a capture and sync inside it
        const graphs = self.graphs_on;
        self.graphs_on = false;
        defer self.graphs_on = graphs;
        var arena = std.heap.ArenaAllocator.init(self.gpa);
        defer arena.deinit();
        const aa = arena.allocator();
        var st: KtMv = .{ .gpu = self, .fmt = fmt, .w_dev = w.dev, .x = x, .rows = @intCast(rows_n), .cols = @intCast(cols_n), .y = 0, .xq = 0, .xs = 0, .ref = &.{} };
        st.y = self.allocFor(.scratch, rows_n) catch return null; // a trial's: the ledger's scratch
        defer self.freeDev(st.y);
        if (fmt == .q8q8) {
            if (self.xslot(x, cols_n)) |sl| {
                st.xq = sl.xq;
                st.xs = sl.xs;
            } else {
                self.quantX(x, cols_n) catch return null;
                if (self.xslot(x, cols_n)) |sl| {
                    st.xq = sl.xq;
                    st.xs = sl.xs;
                } else return null;
            }
        }
        st.ref = aa.alloc(f32, rows_n) catch return null;
        // the generic kernel at the default T: the reference every variant must match
        self.ktRunGeneric(w, fmt, rows_n, cols_n, x, &st) catch return null;
        self.get(st.ref, st.y) catch return null;
        var choices: [3]i64 = @splat(1);
        for (rws, 0..) |rw, i| choices[i] = rw;
        const r = ktune.tune(choices[0..rws.len], self.kt_deadline -| now(), ktune.monoNow, &st, KtMv.run, &st, KtMv.vfy, &st);
        if (r.timed == 0 and r.dropped == 0) return null;
        const win: u16 = @intCast(@max(1, @min(4, r.choice)));
        if (std.mem.indexOfScalar(u16, rws, win) == null) return null;
        self.ktNote(.{ .kind = "mv", .fmt = @tagName(fmt), .rows = @intCast(rows_n), .cols = @intCast(cols_n), .choice = win, .ns_per = r.ns_per });
        std.debug.print("zn tune: mv {s} {d}x{d}: RW {d} ({d} ns/run, {d} tried, {d} dropped)\n", .{ @tagName(fmt), rows_n, cols_n, win, r.ns_per, r.timed, r.dropped });
        return win;
    }

    fn ktRunGeneric(self: *Gpu, w: Hit, fmt: spec.Fmt, rows_n: usize, cols_n: usize, x: hal.DevPtr, st: *KtMv) !void {
        var pw = w.dev;
        var py = st.y;
        var rows: u32 = @intCast(rows_n);
        switch (fmt) {
            .q8q8 => {
                var pq = st.xq;
                var ps = st.xs;
                var cols_p: u32 = @intCast(cols_n);
                var p = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows, &cols_p };
                const f = if (rows_n >= warp_rows_min) (try self.act8Funcs())[1] else (try self.act8Funcs())[2];
                try B.launch(f, if (rows_n >= warp_rows_min) .{ (rows + 7) / 8, 1, 1 } else .{ rows, 1, 1 }, .{ 256, 1, 1 }, 0, self.stream, &p);
            },
            .q8g, .bf16 => {
                var px = x;
                var gl: u32 = w.gl;
                const f = self.funcs(w, .bf16)[if (rows_n >= warp_rows_min) 0 else 1];
                var cols_p: u32 = @intCast(cols_n);
                var p5 = [_]?*anyopaque{ &pw, &px, &py, &rows, &cols_p, &gl };
                const np: usize = if (fmt == .q8g) 6 else 5;
                try B.launch(f, if (rows_n >= warp_rows_min) .{ (rows + 7) / 8, 1, 1 } else .{ rows, 1, 1 }, .{ 256, 1, 1 }, 0, self.stream, p5[0..np]);
            },
            .q6q8, .q4q8 => unreachable,
        }
        try B.syncStream(self.stream);
    }

    /// The mm_q8q8_tc80 vs ...80s tile for (rows, cols, n): cached, or tuned on the
    /// real weights (both tiles are bit-identical; the check runs here too).
    pub fn ktGemm80(self: *Gpu, w: Hit, rows_n: usize, cols_n: usize, n: usize, bq: hal.DevPtr, bs: hal.DevPtr) u1 {
        const heuristic: u1 = if (self.mod120 != null) 1 else if (rows_n >= 1024) 0 else 1;
        if (self.kt_off or self.mod80 == null) return heuristic;
        const key: ktune.Key = .{ .kind = .gemm, .fmt = "q8q8", .rows = @intCast(rows_n), .cols = @intCast(cols_n), .n = @intCast(n) };
        if (self.gemm80s.get(key)) |v| return v;
        if (self.kt_done.contains(key)) return heuristic;
        self.kt_done.put(self.gpa, key, {}) catch return heuristic;
        if (self.kt_loaded) if (ktune.File.find(self.kt_file, key)) |e| {
            const v: u1 = @intCast(@as(u8, @intCast(@min(1, @max(0, e.choice)))));
            self.gemm80s.put(self.gpa, key, v) catch {};
            return v;
        };
        const v = self.ktTuneGemm80(heuristic, w, rows_n, cols_n, n, bq, bs);
        self.gemm80s.put(self.gpa, key, v) catch {};
        return v;
    }

    const KtGemm = struct {
        gpu: *Gpu,
        k: [2]hal.Func,
        smem: [2]u32,
        pw: hal.DevPtr,
        pq: hal.DevPtr,
        ps: hal.DevPtr,
        py: hal.DevPtr,
        rows: u32,
        cols: u32,
        nn: u32,
        ref: []f32,
        ylen: usize,
        fn grid(s: *@This(), choice: i64) [3]u32 {
            const bm: u32 = if (choice == 0) 128 else 64;
            return .{ (s.rows + bm - 1) / bm * ((s.nn + 127) / 128), 1, 1 };
        }
        fn impl(ctx: *anyopaque, choice: i64) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            var pg = [_]?*anyopaque{ &s.pw, &s.pq, &s.ps, &s.py, &s.rows, &s.cols, &s.nn };
            s.gpu.launches += 1;
            const c: usize = @intCast(choice);
            try B.launch(s.k[c], s.grid(choice), .{ 256, 1, 1 }, s.smem[c], s.gpu.stream, &pg);
        }
        fn run(ctx: *anyopaque, choice: i64) anyerror!void {
            try impl(ctx, choice);
            try B.syncStream(@as(*@This(), @ptrCast(@alignCast(ctx))).gpu.stream);
        }
        fn vfy(ctx: *anyopaque, choice: i64) bool {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            impl(ctx, choice) catch return false;
            B.syncStream(s.gpu.stream) catch return false;
            const got = s.gpu.gpa.alloc(f32, s.ylen) catch return false;
            defer s.gpu.gpa.free(got);
            s.gpu.get(got, s.py) catch return false;
            for (got, s.ref) |a, b| if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) return false;
            return true;
        }
    };

    fn ensureGemm80(self: *Gpu) !?[2]hal.Func {
        if (self.k_gemm80) |k| return k;
        if (self.mod120 != null) {
            if (try self.func120("mm_q8q8_tc120")) |f0| if (try self.func120("mm_q8q8_tc120s")) |f1| {
                self.k_gemm80 = .{ f0, f1 };
                self.k_gemm80_smem = .{ 87040, 39168 };
                return self.k_gemm80;
            };
        }
        if (self.mod80 != null) {
            self.k_gemm80 = .{ (try self.func80("mm_q8q8_tc80")).?, (try self.func80("mm_q8q8_tc80s")).? };
            self.k_gemm80_smem = .{ 0, 0 };
            return self.k_gemm80;
        }
        return null;
    }

    fn ktTuneGemm80(self: *Gpu, heuristic: u1, w: Hit, rows_n: usize, cols_n: usize, n: usize, bq: hal.DevPtr, bs: hal.DevPtr) u1 {
        if (self.mode != .direct) return heuristic; // tuning syncs: never inside a segment
        if (now() >= self.kt_deadline) return heuristic;
        const k80 = (self.ensureGemm80() catch return heuristic) orelse return heuristic;
        const graphs = self.graphs_on;
        self.graphs_on = false;
        defer self.graphs_on = graphs;
        var arena = std.heap.ArenaAllocator.init(self.gpa);
        defer arena.deinit();
        const aa = arena.allocator();
        const ylen = n * rows_n;
        var st: KtGemm = .{ .gpu = self, .k = k80, .smem = self.k_gemm80_smem, .pw = w.dev, .pq = bq, .ps = bs, .py = 0, .rows = @intCast(rows_n), .cols = @intCast(cols_n), .nn = @intCast(n), .ref = aa.alloc(f32, ylen) catch return heuristic, .ylen = ylen };
        st.py = self.allocFor(.scratch, ylen) catch return heuristic;
        defer self.freeDev(st.py);
        KtGemm.impl(&st, heuristic) catch return heuristic;
        B.syncStream(self.stream) catch return heuristic;
        self.get(st.ref, st.py) catch return heuristic;
        const r = ktune.tune(&.{ 0, 1 }, self.kt_deadline -| now(), ktune.monoNow, &st, KtGemm.run, &st, KtGemm.vfy, &st);
        const win: u1 = @intCast(@as(u8, @intCast(@min(1, @max(0, r.choice)))));
        self.ktNote(.{ .kind = "gemm", .fmt = "q8q8", .rows = @intCast(rows_n), .cols = @intCast(cols_n), .n = @intCast(n), .choice = win, .ns_per = r.ns_per });
        std.debug.print("zn tune: gemm q8q8 {d}x{d} n={d}: tile {s} ({d} ns/run, {d} tried, {d} dropped)\n", .{ rows_n, cols_n, n, if (win == 0) "tc80" else "tc80s", r.ns_per, r.timed, r.dropped });
        return win;
    }

    /// `zn tune` (and the GPU test): tune every hot shape for the one descriptor now,
    /// on fresh random weights already in VRAM. Returns the picks written.
    pub fn ktTuneAll(self: *Gpu, d: *const @import("descr.zig").Desc) !usize {
        // `zn tune` re-times on purpose: the cache is used by normal runs, not here
        self.kt_off = false;
        self.kt_deadline = now() + ktune.budget_ms * std.time.ns_per_ms * 4; // an explicit tune runs its shapes, bounded
        if (!self.kt_loaded) self.ktLoad();
        self.kt_done.clearRetainingCapacity();
        self.spec.model = d;
        const counts_before = self.kt_file.entries.len;
        // matvec shapes: a fresh matrix per shape, the real input already in VRAM
        for (comptime @import("descr.zig").all[0].shapes()) |s| {
            const rows = s.rows;
            const cols = s.cols;
            if (spec.default(.q8q8, rows, cols) == 0) continue;
            if (@as(usize, rows) * cols > (64 << 20)) continue; // (the lm_head: no room to hold it whole)
            const raw = try self.gpa.alloc(u16, @as(usize, rows) * cols);
            defer self.gpa.free(raw);
            var r = std.Random.DefaultPrng.init(@as(u64, rows) * 1000003 + cols);
            const rnd = r.random();
            for (raw) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(rnd.floatNorm(f32) * 0.1);
            const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
            try self.uploadQ8(m);
            const hit = self.findHit(m) orelse continue;
            const xh = try self.gpa.alloc(f32, cols);
            defer self.gpa.free(xh);
            for (xh) |*v| v.* = rnd.floatNorm(f32);
            const dx = try self.allocFor(.scratch, cols);
            defer self.freeDev(dx);
            try self.put(dx, xh);
            try self.quantX(dx, cols);
            _ = self.ktMvPick(hit, .bf16, rows, cols, dx);
            self.drop(m);
            self.dropSlots();
        }
        // GEMM tile: one prefill-ish shape (n = 64)
        {
            const rows: usize = 4096;
            const cols: usize = 2048;
            const n: usize = 64;
            const raw = try self.gpa.alloc(u16, rows * cols);
            defer self.gpa.free(raw);
            var r = std.Random.DefaultPrng.init(0x6e77);
            const rnd = r.random();
            for (raw) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(rnd.floatNorm(f32) * 0.1);
            const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
            try self.uploadQ8(m);
            const hit = self.findHit(m) orelse return @intCast(self.kt_file.entries.len - counts_before);
            const xh = try self.gpa.alloc(f32, n * cols);
            defer self.gpa.free(xh);
            for (xh) |*v| v.* = rnd.floatNorm(f32);
            const dx = try self.allocFor(.scratch, n * cols);
            defer self.freeDev(dx);
            try self.put(dx, xh);
            try self.quantRows(dx, cols, n, false);
            _ = self.ktGemm80(hit, rows, cols, n, self.bq, self.bs);
            self.drop(m);
        }
        self.ktSave();
        return self.kt_file.entries.len - counts_before;
    }

    /// Where zn tune keeps this machine's picks.
    pub fn tunePath(self: *const Gpu, buf: []u8) ![]u8 {
        const home = std.mem.span(libc.getenv("HOME") orelse return error.NoHome);
        const io = std.Io.Threaded.global_single_threaded.io();
        const d = B.info() orelse return error.NoGpu;
        return spec.path(buf, home, @import("../config.zig").dataDirName(io, home), d.nameSlice(), self.src);
    }

    /// A specialized kernel for this shape, null for the generic one (spec.Table.pick).
    pub fn specFor(self: *Gpu, fmt: spec.Fmt, rows: usize, cols: usize) !?spec.Pick {
        return self.spec.pick(self.gpa, .{ .fmt = fmt, .rows = @intCast(rows), .cols = @intCast(cols) }, self, func);
    }

    /// specFor's skinny twin (mms_: n rows of x, the same T and sums).
    fn specMulti(self: *Gpu, fmt: spec.Fmt, rows: usize, cols: usize) !?spec.Pick {
        return self.spec.pick(self.gpa, .{ .fmt = fmt, .rows = @intCast(rows), .cols = @intCast(cols), .multi = true }, self, func);
    }

    pub fn deinit(self: *Gpu) void {
        if (hal.vulkan()) liveRemove(self); // (frees below must not re-enter dropping this Gpu)
        self.ktSave();
        if (self.kt_loaded) {
            if (self.kt_file.entries.len > 0) self.gpa.free(self.kt_file.entries);
            if (self.kt_arena) |*a| a.deinit();
            self.gpa.free(self.kt_file.gpu);
            self.gpa.free(self.kt_file.cc);
            self.gpa.free(self.kt_file.driver);
        }
        self.kt_done.deinit(self.gpa);
        self.gemm80s.deinit(self.gpa);
        prof.report();
        self.hand.deinit();
        self.spec.deinit(self.gpa);
        B.free(self.bq); // (0 is a no-op)
        B.free(self.bs);
        if (prof.on) for (self.xslots[0..self.n_xslots]) |x| std.debug.print("xslot cols {d}\n", .{x.cols});
        for (self.xslots[0..self.n_xslots]) |x| {
            B.free(x.xq);
            B.free(x.xs);
        }
        self.segAbort();
        for (self.segs.items) |sg| B.graphDestroy(sg.exec);
        self.segs.deinit(self.gpa);
        self.pend.deinit(self.gpa);
        self.params.deinit(self.gpa);
        for (self.regions.items) |r| if (r.owned) B.free(r.dev);
        self.regions.deinit(self.gpa);
        self.freeScratch();
        B.free(self.q6w); // (0 is a no-op)
        B.free(self.q6y);
        B.free(self.hcum_cnt);
        B.destroyStream(self.stream);
        B.unloadModule(self.mod);
        if (self.mod120 != null) B.unloadModule(self.mod120);
        if (self.mod80 != null) B.unloadModule(self.mod80);
        if (self.src_owned) self.gpa.free(self.src);
        if (self.src80_owned) self.gpa.free(self.src80);
        if (self.src120_owned) self.gpa.free(self.src120);
        B.shutdown();
        self.gpa.destroy(self);
    }

    pub fn freeVram(_: *const Gpu) u64 {
        return if (B.memInfo()) |m| m.free else 0;
    }

    /// Copy `m` to VRAM; later matvecs on it, or on a row range of it, run on the GPU.
    pub fn upload(self: *Gpu, m: Mat) !void {
        return if (m.enc == .q8r64) self.uploadQ8(m) else self.uploadRaw(m);
    }

    fn uploadRaw(self: *Gpu, m: Mat) !void {
        if (self.find(m) != null) return;
        var hold: ?[]u8 = null;
        defer if (hold) |h| self.gpa.free(h);
        const src = try tcache.rawBytes(self.gpa, self.cache, &.{m}, &hold);
        const dev = try B.allocFor(self.weights, m.data.len);
        errdefer B.free(dev);
        // On the kernels' stream, and waited for: a default-stream copy from pageable memory
        // can return before the data lands, and a non-blocking stream does not wait for it.
        try B.upload(dev, src, self.stream);
        try B.syncStream(self.stream);
        const r: Region = .{ .host = @intFromPtr(m.data.ptr), .len = m.data.len, .dev = dev };
        var i = self.regions.items.len;
        while (i > 0 and self.regions.items[i - 1].host > r.host) i -= 1;
        try self.regions.insert(self.gpa, i, r);
        self.resident_bytes += m.data.len;
    }

    /// Forget m's VRAM copy (its host memory is about to go: a later allocation at the
    /// same address must not find it). Matrices uploaded as a group go together.
    pub fn drop(self: *Gpu, m: Mat) void {
        const lo = @intFromPtr(m.data.ptr);
        var i: usize = 0;
        while (i < self.regions.items.len) {
            const r = self.regions.items[i];
            if (r.host >= lo and r.host < lo + @max(m.data.len, 1)) {
                if (r.owned) B.free(r.dev);
                _ = self.regions.orderedRemove(i);
            } else i += 1;
        }
    }

    /// A matrix's VRAM lent out (lend): its device bytes wait on the host meanwhile.
    pub const Lent = struct { dev: hal.DevPtr, host: []u8 };

    /// Lend m's VRAM (prefill's expert ring takes the lm_head's): its bytes come down, the
    /// region stays (the same address after: recorded graphs stay valid), and nothing may
    /// read m until `restore`. The VRAM never goes back to the driver, so restore cannot be
    /// refused. Null if m is not resident alone in a buffer of its own.
    pub fn lend(self: *Gpu, m: Mat) !?Lent {
        const n = self.lendable(m);
        if (n == 0) return null;
        const r = self.regions.items[self.regionOf(m).?];
        const host = try self.gpa.alloc(u8, n);
        errdefer self.gpa.free(host);
        try self.segEnd();
        try B.syncStream(self.stream);
        try B.download(host, r.dev, self.stream);
        try B.syncStream(self.stream);
        return .{ .dev = r.dev, .host = host };
    }

    /// Bytes lend(m) would lend: m's device buffer if m is resident alone in it, else 0.
    pub fn lendable(self: *const Gpu, m: Mat) usize {
        const r = self.regions.items[self.regionOf(m) orelse return 0];
        if (!r.owned or r.len != m.data.len or (r.group_rows != 0 and r.group_rows != m.rows)) return 0;
        return if (r.q8) m.rows * r.dev_row else r.len;
    }

    fn regionOf(self: *const Gpu, m: Mat) ?usize {
        const p = @intFromPtr(m.data.ptr);
        for (self.regions.items, 0..) |x, i| if (x.host == p) return i;
        return null;
    }

    /// m's bytes back where lend found them (its borrowers done: their streams synced).
    pub fn restore(self: *Gpu, l: Lent) !void {
        defer self.gpa.free(l.host);
        try self.segEnd();
        try B.syncStream(self.stream);
        try B.upload(l.dev, l.host, self.stream);
        try B.syncStream(self.stream);
    }

    fn insertRegion(self: *Gpu, r: Region) !void {
        var i = self.regions.items.len;
        while (i > 0 and self.regions.items[i - 1].host > r.host) i -= 1;
        try self.regions.insert(self.gpa, i, r);
    }

    /// Device bytes of an int8 row (cols int8, cols/64 f16 scales, padded to 16).
    pub const q8RowBytes = @import("mat.zig").q8RowBytes;

    /// Device bytes of an int8 row with a scale per 2^gl.
    pub fn q8gRowBytes(cols: usize, gl: u8) usize {
        return std.mem.alignForward(usize, cols + 2 * (cols >> @intCast(gl)), 16);
    }

    /// Whether `m` can be stored as int8 (whole 64-weight groups only).
    pub fn q8Ok(m: Mat) bool {
        return m.cols % 64 == 0;
    }

    /// Copy `m` to VRAM as int8 with an f16 scale per 64 weights: half of bf16, for when the
    /// weights would not otherwise fit. A q8r64 matrix is in this layout already: copied as is.
    pub fn uploadQ8(self: *Gpu, m: Mat) !void {
        return self.uploadQ8G(m, 6, false);
    }

    /// uploadQ8 with an f16 scale per 2^gl weights (4 <= gl <= 6; q8r64 input keeps 6);
    /// fact: always float activations.
    pub fn uploadQ8G(self: *Gpu, m: Mat, gl: u8, fact: bool) !void {
        if (self.find(m) != null) return;
        if (!q8Ok(m)) return self.uploadRaw(m);
        return self.uploadQ8ManyG(&.{m}, gl, fact);
    }

    /// Matrices that read the same input, as int8 rows back to back in one buffer, so
    /// mvDevMany runs them as one matrix. Same width, all int8-able, none resident yet.
    pub fn uploadQ8Many(self: *Gpu, ms: []const Mat) !void {
        return self.uploadQ8ManyG(ms, 6, false);
    }

    pub fn uploadQ8ManyG(self: *Gpu, ms: []const Mat, gl_want: u8, fact: bool) !void {
        const cols = ms[0].cols;
        for (ms) |m| if (m.cols != cols or !q8Ok(m) or self.find(m) != null) return error.CannotGroup;
        var pre = false; // q8r64 rows are copied as is: per 64
        for (ms) |m| pre = pre or m.enc == .q8r64;
        const gl: u8 = if (pre) 6 else gl_want;
        std.debug.assert(gl >= 4 and gl <= 6);
        const rb = q8gRowBytes(cols, gl);
        var rows: usize = 0;
        for (ms) |m| rows += m.rows;
        var hold: ?[]u8 = null;
        defer if (hold) |b| self.gpa.free(b);
        const buf = try tcache.q8Rows(self.gpa, self.cache, ms, gl, rb, &hold);
        std.debug.assert(buf.len == rows * rb);
        // room first: the inserts below cannot fail, so no record outlives a freed buffer
        try self.regions.ensureUnusedCapacity(self.gpa, ms.len);
        const dev = try B.allocFor(self.weights, buf.len);
        errdefer B.free(dev);
        try B.upload(dev, buf, self.stream);
        try B.syncStream(self.stream);
        var off: usize = 0;
        for (ms, 0..) |m, i| {
            self.insertRegion(.{ .host = @intFromPtr(m.data.ptr), .len = m.data.len, .dev = dev + off * rb, .q8 = true, .gl = gl, .fact = fact, .host_row = m.rowBytes(), .dev_row = rb, .owned = i == 0, .group_rows = @intCast(rows) }) catch unreachable;
            off += m.rows;
        }
        self.resident_bytes += buf.len;
    }

    /// Copy `m` to VRAM as q6g rows (6-bit codes, an f16 scale per 64: quantRowQ6G), three
    /// quarters of int8's bytes. Only for the paths that have q6 kernels (dispatch in mvHit,
    /// skinny, mmQ6); a q8r64 matrix is re-quantized from its floats.
    pub fn uploadQ6(self: *Gpu, m: Mat) !void {
        if (self.find(m) != null) return;
        if (!q8Ok(m)) return self.uploadRaw(m);
        return self.uploadQ6Many(&.{m});
    }

    /// uploadQ8Many for q6g rows.
    pub fn uploadQ6Many(self: *Gpu, ms: []const Mat) !void {
        const cols = ms[0].cols;
        for (ms) |m| if (m.cols != cols or !q8Ok(m) or self.find(m) != null) return error.CannotGroup;
        const rb = q6gRowBytes(cols, 64);
        var rows: usize = 0;
        for (ms) |m| rows += m.rows;
        var hold: ?[]u8 = null;
        defer if (hold) |b| self.gpa.free(b);
        const buf = try tcache.q6Rows(self.gpa, self.cache, ms, rb, &hold);
        std.debug.assert(buf.len == rows * rb);
        try self.regions.ensureUnusedCapacity(self.gpa, ms.len);
        const dev = try B.allocFor(self.weights, buf.len);
        errdefer B.free(dev);
        try B.upload(dev, buf, self.stream);
        try B.syncStream(self.stream);
        var off: usize = 0;
        for (ms, 0..) |m, i| {
            self.insertRegion(.{ .host = @intFromPtr(m.data.ptr), .len = m.data.len, .dev = dev + off * rb, .q8 = true, .q6 = true, .gl = 6, .host_row = m.rowBytes(), .dev_row = rb, .owned = i == 0, .group_rows = @intCast(rows) }) catch unreachable;
            off += m.rows;
        }
        self.resident_bytes += buf.len;
    }

    /// ZINC_TRUNK_Q6=1, and every path a q6 weight takes has its kernels: CUDA's (not Vulkan,
    /// Metal or HIP), the specialized matvecs on (ZINC_SPEC), int8 activations (ZINC_GPU_ACT8)
    /// and the device step (ZINC_NO_DEVSTEP unset: the per-matvec path reads int8 rows).
    /// Read once, by gpu_opt.setup; says why in one line when the switch is set and ignored.
    pub fn trunkQ6Usable() bool {
        const on = std.c.getenv("ZINC_TRUNK_Q6") orelse return false;
        if (!std.mem.eql(u8, std.mem.span(on), "1")) return false;
        const why: ?[]const u8 = blk: {
            if (hal.metal or hal.hip) break :blk "only the CUDA and Vulkan backends have q6 kernels";
            if (!hal.vulkan() and envIs("ZINC_SPEC", "0")) break :blk "it needs the specialized kernels (ZINC_SPEC=0)";
            if (envIs("ZINC_GPU_ACT8", "0")) break :blk "it needs int8 activations (ZINC_GPU_ACT8=0)";
            if (std.c.getenv("ZINC_NO_DEVSTEP") != null) break :blk "it needs the device step (ZINC_NO_DEVSTEP)";
            break :blk null;
        };
        if (why) |w| {
            std.debug.print("zn: ZINC_TRUNK_Q6=1 ignored: {s}\n", .{w});
            return false;
        }
        return true;
    }

    /// Copy `m` to VRAM as q4g rows (4-bit biased codes, f16 scale per 64: quantRowQ4G).
    pub fn uploadQ4(self: *Gpu, m: Mat) !void {
        if (self.find(m) != null) return;
        if (!q8Ok(m)) return self.uploadRaw(m);
        return self.uploadQ4Many(&.{m});
    }

    /// uploadQ8Many for q4g rows.
    pub fn uploadQ4Many(self: *Gpu, ms: []const Mat) !void {
        const cols = ms[0].cols;
        for (ms) |m| if (m.cols != cols or !q8Ok(m) or self.find(m) != null) return error.CannotGroup;
        const rb = q4gRowBytes(cols, 64);
        var rows: usize = 0;
        for (ms) |m| rows += m.rows;
        var hold: ?[]u8 = null;
        defer if (hold) |b| self.gpa.free(b);
        const buf = try tcache.q4Rows(self.gpa, self.cache, ms, rb, &hold);
        std.debug.assert(buf.len == rows * rb);
        try self.regions.ensureUnusedCapacity(self.gpa, ms.len);
        const dev = try B.allocFor(self.weights, buf.len);
        errdefer B.free(dev);
        try B.upload(dev, buf, self.stream);
        try B.syncStream(self.stream);
        var off: usize = 0;
        for (ms, 0..) |m, i| {
            self.insertRegion(.{ .host = @intFromPtr(m.data.ptr), .len = m.data.len, .dev = dev + off * rb, .q8 = true, .q4 = true, .gl = 6, .host_row = m.rowBytes(), .dev_row = rb, .owned = i == 0, .group_rows = @intCast(rows) }) catch unreachable;
            off += m.rows;
        }
        self.resident_bytes += buf.len;
    }

    /// ZINC_TRUNK_Q4=1, and every path a q4 weight takes has its kernels (same gate as Q6).
    pub fn trunkQ4Usable() bool {
        const on = std.c.getenv("ZINC_TRUNK_Q4") orelse return false;
        if (!std.mem.eql(u8, std.mem.span(on), "1")) return false;
        const why: ?[]const u8 = blk: {
            if (hal.metal or hal.hip) break :blk "only the CUDA and Vulkan backends have q4 kernels";
            if (!hal.vulkan() and envIs("ZINC_SPEC", "0")) break :blk "it needs the specialized kernels (ZINC_SPEC=0)";
            if (envIs("ZINC_GPU_ACT8", "0")) break :blk "it needs int8 activations (ZINC_GPU_ACT8=0)";
            if (std.c.getenv("ZINC_NO_DEVSTEP") != null) break :blk "it needs the device step (ZINC_NO_DEVSTEP)";
            break :blk null;
        };
        if (why) |w| {
            std.debug.print("zn: ZINC_TRUNK_Q4=1 ignored: {s}\n", .{w});
            return false;
        }
        return true;
    }

    /// Float matrices of one encoding and width back to back in one buffer (as uploadQ8Many).
    pub fn uploadMany(self: *Gpu, ms: []const Mat) !void {
        for (ms) |m| if (m.enc != ms[0].enc or m.enc == .q8r64 or m.cols != ms[0].cols or self.find(m) != null) return error.CannotGroup;
        var rows: usize = 0;
        for (ms) |m| rows += m.rows;
        var hold: ?[]u8 = null;
        defer if (hold) |b| self.gpa.free(b);
        const buf = try tcache.rawBytes(self.gpa, self.cache, ms, &hold);
        const len = buf.len;
        var at: usize = 0;
        try self.regions.ensureUnusedCapacity(self.gpa, ms.len);
        const dev = try B.allocFor(self.weights, len);
        errdefer B.free(dev);
        try B.upload(dev, buf, self.stream);
        try B.syncStream(self.stream);
        at = 0;
        for (ms, 0..) |m, i| {
            self.insertRegion(.{ .host = @intFromPtr(m.data.ptr), .len = m.data.len, .dev = dev + at, .owned = i == 0, .group_rows = @intCast(rows) }) catch unreachable;
            at += m.data.len;
        }
        self.resident_bytes += len;
    }

    /// How many of ms (from the first) sit back to back in VRAM in one layout, and their rows.
    fn run0(self: *const Gpu, ms: []const Mat) ?struct { n: usize, rows: usize, hit: Hit } {
        const first = self.findHit(ms[0]) orelse return null;
        var next = first.dev;
        var n: usize = 0;
        var rows: usize = 0;
        for (ms) |m| {
            const h = self.findHit(m) orelse break;
            if (h.dev != next or h.q8 != first.q8 or h.q6 != first.q6 or h.q4 != first.q4 or h.gl != first.gl or h.fact != first.fact or m.enc != ms[0].enc or m.cols != ms[0].cols) break;
            next += m.rows * (if (h.q4) q4gRowBytes(m.cols, 64) else if (h.q6) q6gRowBytes(m.cols, 64) else if (h.q8) q8gRowBytes(m.cols, h.gl) else m.rowBytes());
            n += 1;
            rows += m.rows;
            if (group_off) break;
        }
        return .{ .n = n, .rows = rows, .hit = first };
    }

    /// Batch two small projections only when both keep the same per-row reduction.
    pub fn mvDevSmallPair(self: *Gpu, ms: [2]Mat, x: hal.DevPtr, y: hal.DevPtr) !bool {
        if (ms[0].rows + ms[1].rows >= warp_rows_min) return false;
        const r = self.run0(&ms) orelse return error.NotResident;
        if (r.n != ms.len) return false;
        if (prof.on) prof.shape(r.rows, ms[0].cols);
        try self.mvHit(r.hit, ms[0].enc, r.rows, ms[0].cols, x, y);
        return true;
    }

    /// y = [ms[0]; ms[1]; ...] x: one launch per run of matrices uploaded together, a
    /// matvec each otherwise. y holds the outputs back to back.
    pub fn mvDevMany(self: *Gpu, ms: []const Mat, x: hal.DevPtr, y: hal.DevPtr) !void {
        var i: usize = 0;
        var off: usize = 0;
        while (i < ms.len) {
            const r = self.run0(ms[i..]) orelse return error.NotResident;
            if (prof.on) prof.shape(r.rows, ms[i].cols);
            try self.mvHit(r.hit, ms[i].enc, r.rows, ms[i].cols, x, y + off * 4);
            i += r.n;
            off += r.rows;
        }
    }

    pub fn find(self: *const Gpu, m: Mat) ?hal.DevPtr {
        return if (self.findHit(m)) |h| h.dev else null;
    }

    /// Null for host weights, true for an int8 device copy, false for a native device copy.
    pub fn residentQ8(self: *const Gpu, m: Mat) ?bool {
        return if (self.findHit(m)) |hit| hit.q8 else null;
    }

    /// Whether m's device copy is q6g rows (residentQ8 is true for it too).
    pub fn residentQ6(self: *const Gpu, m: Mat) bool {
        return if (self.findHit(m)) |hit| hit.q6 else false;
    }

    /// Whether m's device copy is q4g rows (residentQ8 is true for it too).
    pub fn residentQ4(self: *const Gpu, m: Mat) bool {
        return if (self.findHit(m)) |hit| hit.q4 else false;
    }

    fn findHit(self: *const Gpu, m: Mat) ?Hit {
        const p = @intFromPtr(m.data.ptr);
        var lo: usize = 0;
        var hi = self.regions.items.len;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (self.regions.items[mid].host <= p) lo = mid + 1 else hi = mid;
        }
        if (lo == 0) return null;
        const r = self.regions.items[lo - 1];
        if (p + m.data.len > r.host + r.len) return null;
        if (!r.q8) return .{ .dev = r.dev + (p - r.host), .q8 = false, .group_rows = r.group_rows };
        // a row view: whole rows of the matrix, mapped by row index
        if ((p - r.host) % r.host_row != 0 or m.data.len % r.host_row != 0) return null;
        return .{ .dev = r.dev + (p - r.host) / r.host_row * r.dev_row, .q8 = true, .gl = r.gl, .fact = r.fact, .group_rows = r.group_rows, .q6 = r.q6, .q4 = r.q4 };
    }
    /// y = m x on the GPU when `m` is resident. False: the caller computes it.
    pub fn matvec(self: *Gpu, m: Mat, x: []const f32, y: []f32) bool {
        return self.matmat(m, 1, x, y);
    }

    /// Y[t] = m X[t] for n tokens (X is [n][cols], Y is [n][rows]); false as for matvec.
    pub fn matmat(self: *Gpu, m: Mat, n: usize, x: []const f32, y: []f32) bool {
        if (self.failed) return false;
        const w = self.findHit(m) orelse {
            self.misses += 1;
            return false;
        };
        self.run(w, m, n, x, y) catch |e| {
            if (!softHostError(e)) self.fail(e);
            std.debug.print("zn: GPU matvec failed ({s}); continuing on the CPU\n", .{@errorName(e)});
            return false;
        };
        return true;
    }

    /// One GPU failure ends GPU use for this process: latch `failed`, abort any open
    /// capture/buffered segment, and (sticky code) mark the HAL context dead.
    /// The host path then serves everything; the next request must not re-fail here.
    pub fn fail(self: *Gpu, e: anyerror) void {
        self.segAbort();
        self.failed = true;
        hal.noteRetired(e);
        if (e == error.GpuSyncFailed or e == error.GpuTransferFailed or e == error.GpuLaunchFailed or e == error.GpuGraphFailed or e == error.GpuEventFailed or e == error.GpuDead) {
            hal.ctx_dead = true;
        }
        if (hal.stickyCode(hal.Backend.lastError())) hal.ctx_dead = true;
    }
    pub fn dead(self: *const Gpu) bool {
        return self.failed or hal.ctx_dead;
    }

    /// Errors a host-path multiply falls back from for that matrix alone: the CPU computes it
    /// and later calls still use the GPU (q6 without int8 activations, or no kernel for it).
    fn softHostError(e: anyerror) bool {
        return e == error.Q6NeedsAct8 or e == error.Q6NoKernel;
    }

    fn run(self: *Gpu, w: Hit, m: Mat, n: usize, x: []const f32, y: []f32) !void {
        try self.runMany(&.{w}, &.{m}, n, x, &.{y});
    }

    /// Several matrices over the same input: one upload, a launch each, one download, one wait.
    fn runMany(self: *Gpu, ws: []const Hit, ms: []const Mat, n: usize, x: []const f32, ys: []const []f32) !void {
        const t0 = now();
        defer self.busy_ns += now() - t0;
        self.trips += 1;
        var total: usize = 0;
        for (ms, ys) |m, y| {
            std.debug.assert(x.len == n * m.cols and y.len == n * m.rows);
            total += y.len;
        }
        try self.reserve(@max(x.len, total));
        const hx: [*]f32 = @ptrCast(@alignCast(self.hx.host_ptr.?));
        const hy: [*]f32 = @ptrCast(@alignCast(self.hy.host_ptr.?));
        @memcpy(hx[0..x.len], x);
        try B.upload(self.dx, std.mem.sliceAsBytes(hx[0..x.len]), self.stream);

        var off: usize = 0;
        for (ws, ms, ys) |w, m, y| {
            if (w.q6 or w.q4) {
                // q6 rows have no float-activation kernels: run the device step's dispatch (the
                // int8 kernels on a quantized x, or the skinny ones) on the uploaded x. Direct
                // launches: the download below reads the outputs this same turn.
                const graphs = self.graphs_on;
                self.graphs_on = false;
                defer self.graphs_on = graphs;
                if (n > 1) {
                    try self.mmHit(w, m.enc, m.rows, m.cols, n, self.dx, self.dy + off * 4);
                } else {
                    try self.mvHit(w, m.enc, m.rows, m.cols, self.dx, self.dy + off * 4);
                }
                off += y.len;
                continue;
            }
            var pw = w.dev;
            var px = self.dx;
            var py = self.dy + off * 4;
            var rows: u32 = @intCast(m.rows);
            var cols: u32 = @intCast(m.cols);
            var nn: u32 = @intCast(n);
            var gl: u32 = w.gl;
            var params = [_]?*anyopaque{ &pw, &px, &py, &rows, &cols, &nn, &gl };
            const use_warp = switch (self.kind) {
                .auto => m.rows >= warp_rows_min,
                .warp => true,
                .block => false,
            };
            const f = self.funcs(w, m.enc);
            const g = w.q8 and w.gl != 6; // the q8g kernels take gl last
            if (n > 1) {
                try B.launch(f[2], .{ (rows + 7) / 8, (nn + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, self.stream, params[0..if (g) 7 else 6]);
            } else {
                var p1 = [_]?*anyopaque{ &pw, &px, &py, &rows, &cols, &gl };
                const k = if (use_warp) f[0] else f[1];
                const grid: [3]u32 = if (use_warp) .{ (rows + 7) / 8, 1, 1 } else .{ rows, 1, 1 };
                try B.launch(k, grid, .{ 256, 1, 1 }, 0, self.stream, p1[0..if (g) 6 else 5]);
            }
            off += y.len;
            self.launches += 1;
        }
        try B.download(std.mem.sliceAsBytes(hy[0..total]), self.dy, self.stream);
        try B.syncStream(self.stream);
        off = 0;
        for (ys) |y| {
            @memcpy(y, hy[off..][0..y.len]);
            off += y.len;
        }
    }

    /// ys[i] = ms[i] x, all on the GPU in one round trip; false (nothing done) unless every
    /// matrix is resident.
    pub fn matvecs(self: *Gpu, ms: []const Mat, x: []const f32, ys: []const []f32) bool {
        return self.matmats(ms, 1, x, ys);
    }

    /// matvecs for n tokens (x [n][cols], each ys[i] [n][rows]).
    pub fn matmats(self: *Gpu, ms: []const Mat, n: usize, x: []const f32, ys: []const []f32) bool {
        if (self.failed or ms.len > max_group) return false;
        var ws: [max_group]Hit = undefined;
        for (ms, 0..) |m, i| ws[i] = self.findHit(m) orelse return false;
        self.runMany(ws[0..ms.len], ms, n, x, ys) catch |e| {
            if (!softHostError(e)) self.fail(e);
            std.debug.print("zn: GPU matvec failed ({s}); continuing on the CPU\n", .{@errorName(e)});
            return false;
        };
        return true;
    }

    const max_group = 8;

    // ---- device-resident work (devstep.zig): inputs and outputs stay in VRAM ----

    fn funcOwned(self: *Gpu, name: []const u8) !hal.Func {
        const owned = try self.gpa.dupeSentinel(u8, name, 0);
        errdefer self.gpa.free(owned);
        const f = try self.func(owned.ptr);
        try self.spec.names.append(self.gpa, owned);
        return f;
    }

    pub fn func(self: *Gpu, name: [*:0]const u8) !hal.Func {
        const f = B.getFunc(self.mod, name) catch |e| {
            // ZINC_METAL=1 tests: a kernel not ported to MSL yet (docs/32 §3) skips, as no GPU does
            if (hal.metal and @import("builtin").is_test and e == error.PtxFuncNotFound) return error.SkipZigTest;
            return e;
        };
        prof.name(f, name);
        const g = try self.params.getOrPut(self.gpa, f);
        if (!g.found_existing) g.value_ptr.* = kernelParams(f, self.src, std.mem.span(name)) orelse {
            self.params.removeByPtr(g.key_ptr);
            return error.PtxParams;
        };
        return f;
    }

    /// n floats of VRAM, zeroed (the ledger's `untagged`: allocFor names the account).
    pub fn allocF32(self: *Gpu, n: usize) !hal.DevPtr {
        return self.allocFor(.untagged, n);
    }

    /// n floats of VRAM, zeroed, counted in account `a`.
    pub fn allocFor(self: *Gpu, a: mem.Vram, n: usize) !hal.DevPtr {
        const d = try B.allocFor(a, @max(1, n) * 4);
        errdefer B.free(d);
        const z = try self.gpa.alloc(f32, @max(1, n));
        defer self.gpa.free(z);
        @memset(z, 0);
        try B.upload(d, std.mem.sliceAsBytes(z), self.stream);
        try B.syncStream(self.stream);
        return d;
    }

    pub fn freeDev(self: *Gpu, d: hal.DevPtr) void {
        self.dropGraphs();
        B.free(d);
    }

    /// Forget every recorded graph: a buffer free may recycle its address for a different
    /// allocation, and a replay would write the old buffer's address. Next step re-records.
    /// Vulkan only: CUDA graphs are addressed by kernels, not baked buffer addresses alone,
    /// and main's CUDA path must not change.
    pub fn dropGraphs(self: *Gpu) void {
        if (!hal.vulkan() or self.dropping_graphs) return;
        self.dropping_graphs = true;
        defer self.dropping_graphs = false;
        self.segAbort();
        for (self.segs.items) |sg| B.graphDestroy(sg.exec);
        self.segs.clearRetainingCapacity();
    }

    // Every live Vulkan Gpu (fixed table, mutex-guarded): a free on any thread drops
    // every graph that baked the freed address. Registered at the end of a successful
    // init, so a failed init leaves no dangling entry (and needs none: it has no graphs).
    var graph_hook_done = false;
    var live_mu: std.atomic.Mutex = .unlocked;
    var live_items: [8]?*Gpu = @splat(null);
    fn liveLock() void {
        while (!live_mu.tryLock()) std.atomic.spinLoopHint();
    }
    fn liveAdd(g: *Gpu) void {
        liveLock();
        defer live_mu.unlock();
        for (&live_items) |*it| if (it.* == null) {
            it.* = g;
            return;
        };
    }
    fn liveRemove(g: *Gpu) void {
        liveLock();
        defer live_mu.unlock();
        for (&live_items) |*it| if (it.* == g) {
            it.* = null;
            return;
        };
    }
    fn dropLiveGraphs() void {
        var snapshot: [8]?*Gpu = undefined;
        {
            liveLock();
            defer live_mu.unlock();
            snapshot = live_items;
        }
        for (&snapshot) |*it| if (it.*) |g| g.dropGraphs();
    }

    /// Host -> VRAM, ordered on the stream.
    pub fn put(self: *Gpu, d: hal.DevPtr, data: []const f32) !void {
        if (try self.hand.put(self, d, data)) return;
        try self.segEnd();
        try B.upload(d, std.mem.sliceAsBytes(data), self.stream);
    }

    /// VRAM -> VRAM, n floats, ordered on the stream.
    pub fn copy(self: *Gpu, dst: hal.DevPtr, src: hal.DevPtr, n: usize) !void {
        try self.segEnd();
        try B.copy(dst, src, n * 4, self.stream);
    }

    /// Start of a device step: segments are numbered from here.
    pub fn stepBegin(self: *Gpu) void {
        self.stepBeginAt(0);
    }

    /// Start of a run of launches with its own graphs (bank): a speculative round of each
    /// size records its segments apart from the device step's.
    pub fn stepBeginAt(self: *Gpu, bank: usize) void {
        self.segAbort(); // left open only by an error in the last step
        self.seg = bank * bank_segs;
    }

    /// Drop an open segment after an error: end a capture (its launches never ran) and
    /// forget buffered launches.
    pub fn segAbort(self: *Gpu) void {
        self.next_no_barrier = false;
        if (self.mode == .capturing) B.graphDestroy(B.captureEnd(self.stream));
        self.mode = .direct;
        self.pend.clearRetainingCapacity();
    }

    /// Skip the Vulkan compute barrier before the next independent launch (also inside graphs).
    pub fn noBarrier(self: *Gpu) void {
        if (hal.vulkan() and !prof.on) self.next_no_barrier = true;
    }

    /// End the current segment: launch its graph (recorded now, or replayed if its launches
    /// match), or issue the buffered launches if they changed.
    pub fn segEnd(self: *Gpu) !void {
        self.next_no_barrier = false;
        prof.primed = false;
        if (self.mode == .direct) return self.pend.clearRetainingCapacity();
        const r = if (prof.segs) prof.segBefore(self.stream) else null;
        defer prof.segAfter(r, self.waiting, self.stream);
        return self.segRun();
    }

    fn segRun(self: *Gpu) !void {
        defer self.pend.clearRetainingCapacity();
        switch (self.mode) {
            .direct => return,
            .capturing => {
                self.mode = .direct;
                const exec = B.captureEnd(self.stream) orelse {
                    self.graphs_on = false; // the captured launches did not run: fail loudly
                    return error.GpuGraphFailed;
                };
                while (self.segs.items.len <= self.seg) self.segs.append(self.gpa, .{}) catch |e| {
                    B.graphDestroy(exec);
                    return e;
                };
                self.segs.items[self.seg] = .{ .exec = exec, .sig = self.sig };
                if (!B.graphLaunch(exec, self.stream)) return error.GpuLaunchFailed;
            },
            .buffering => {
                self.mode = .direct;
                const sg = &self.segs.items[self.seg];
                if (sg.sig == self.sig) {
                    if (!B.graphLaunch(sg.exec.?, self.stream)) return error.GpuLaunchFailed;
                    self.replays += 1;
                } else {
                    for (self.pend.items) |*pl| {
                        var ptrs: [max_params]?*anyopaque = undefined;
                        for (0..pl.n) |i| ptrs[i] = &pl.vals[i];
                        if (pl.no_barrier) B.noBarrier(self.stream);
                        try B.launch(pl.f, pl.grid, pl.block, pl.smem, self.stream, ptrs[0..pl.n]);
                    }
                    B.graphDestroy(sg.exec);
                    sg.* = .{}; // record it again next time
                    self.rerecords += 1;
                }
            },
        }
        self.seg += 1;
    }

    /// VRAM -> host; waits for everything queued before it.
    pub fn get(self: *Gpu, data: []f32, d: hal.DevPtr) !void {
        return self.getWithPinned(data, d, false);
    }

    pub fn getWithPinned(self: *Gpu, data: []f32, d: hal.DevPtr, pinned: bool) !void {
        self.waiting = true;
        defer self.waiting = false;
        const t0 = now();
        defer self.busy_ns += now() - t0;
        if (try self.hand.get(self, data, d)) {
            self.trips += 1;
            if (prof.on or prof.segs) {
                try B.syncStream(self.stream); // the events after the flag
                prof.collect();
            }
            return;
        }
        try self.segEnd();
        // wait (polled, with its deadline) first: a copy into pageable memory would block
        // in the driver until the queued work is done, with no limit
        if (!pinned) try B.syncStream(self.stream);
        try B.download(std.mem.sliceAsBytes(data), d, self.stream);
        try B.syncStream(self.stream);
        self.trips += 1;
        if (prof.on or prof.segs) prof.collect();
    }

    pub fn launch(self: *Gpu, f: hal.Func, grid: [3]u32, block: [3]u32, smem: u32, params: []?*anyopaque) !void {
        const nb = self.next_no_barrier;
        self.next_no_barrier = false;
        self.launches += 1;
        if (prof.on) {
            if (!prof.primed) try self.spin();
            const r = prof.before(f, grid, self.stream);
            defer prof.after(r, self.stream);
            return B.launch(f, grid, block, smem, self.stream, params);
        }
        if (!self.graphs_on) {
            if (nb) B.noBarrier(self.stream);
            return B.launch(f, grid, block, smem, self.stream, params);
        }
        const ps = self.params.get(f) orelse return error.PtxParams;
        errdefer self.segAbort(); // a failed launch ends the capture or the buffered run
        if (self.mode == .direct) { // first launch of a segment
            self.sig = 0xcbf29ce484222325;
            const have = self.seg < self.segs.items.len and self.segs.items[self.seg].exec != null;
            if (have) {
                self.mode = .buffering;
            } else if (B.captureBegin(self.stream)) {
                self.mode = .capturing;
            } else {
                if (nb) B.noBarrier(self.stream);
                return B.launch(f, grid, block, smem, self.stream, params);
            }
        }
        // signature: kernel, shape, overlap flag and every parameter in full
        var h = std.hash.Wyhash.init(self.sig);
        h.update(std.mem.asBytes(&f));
        h.update(std.mem.sliceAsBytes(&grid));
        h.update(std.mem.sliceAsBytes(&block));
        h.update(std.mem.asBytes(&smem));
        h.update(&.{@intFromBool(nb)});
        var pl: Pending = .{ .f = f, .grid = grid, .block = block, .smem = smem, .no_barrier = nb, .n = params.len, .vals = undefined };
        record(&pl, &h, ps, params);
        self.sig = h.final();
        if (self.mode == .capturing) {
            if (nb) B.noBarrier(self.stream);
            return B.launch(f, grid, block, smem, self.stream, params);
        }
        try self.pend.append(self.gpa, pl);
    }

    /// Queue a 500 us spin so the launches after it queue up behind it (ZINC_GPU_PROF=1).
    fn spin(self: *Gpu) !void {
        return self.spinNs(500_000);
    }

    /// Queue an ns-long spin (launches after it queue behind it: zn tune times them so).
    pub fn spinNs(self: *Gpu, ns_: u64) !void {
        if (self.k_spin == null) self.k_spin = try self.func("k_spin");
        var ns = ns_;
        var p = [_]?*anyopaque{&ns};
        try B.launch(self.k_spin, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, self.stream, &p);
        prof.primed = true;
    }

    /// Copy each parameter at its PTX size (zero-extended) and hash its size and bytes.
    fn record(pl: *Pending, h: *std.hash.Wyhash, ps: Params, params: []?*anyopaque) void {
        std.debug.assert(params.len == ps.n);
        for (params, 0..) |p, i| {
            const sz = ps.size[i];
            const bytes: [*]const u8 = @ptrCast(p.?);
            pl.vals[i] = 0;
            @memcpy(std.mem.asBytes(&pl.vals[i])[0..sz], bytes[0..sz]);
            h.update(&.{sz});
            h.update(bytes[0..sz]);
        }
    }

    /// Y[t] = [ms[0]; ms[1]; ...] X[t] for n tokens: each token's outputs back to back, as
    /// mvDevMany's. One multiply when the matrices went up together, a matvec each otherwise.
    pub fn mmDevMany(self: *Gpu, ms: []const Mat, n: usize, x: hal.DevPtr, y: hal.DevPtr) !void {
        var rows: usize = 0;
        for (ms) |m| rows += m.rows;
        if (n == 1) return self.mvDevMany(ms, x, y);
        if (self.run0(ms)) |r| if (r.n == ms.len) return self.mmHit(r.hit, ms[0].enc, rows, ms[0].cols, n, x, y);
        for (0..n) |t| {
            var off: usize = 0;
            for (ms) |m| {
                try self.mvDev(m, x + t * m.cols * 4, y + (t * rows + off) * 4);
                off += m.rows;
            }
        }
    }

    /// mmDev of each ms[i] into ys[i], all on x: x goes to int8 once.
    /// Members that went up together run as one skinny multiply (the plain step's launch).
    pub fn mmDevEach(self: *Gpu, ms: []const Mat, n: usize, x: hal.DevPtr, ys: []const hal.DevPtr) !void {
        if (!self.bq_pre) self.bq_of = @splat(0); // (x may have changed since bq was made)
        defer self.bq_keep = false; // (on an error too: the next mmDev's x may differ)
        var i: usize = 0;
        while (i < ms.len) {
            self.bq_keep = i > 0;
            if (try self.mmGroup(ms[i..], n, x, ys[i..])) |k| {
                i += k;
                continue;
            }
            try self.mmDev(ms[i], n, x, ys[i]);
            i += 1;
        }
    }

    /// ms[0] and the members uploaded with it after it (2 to 4) in one mms_ launch, each
    /// into its y; how many ran (null: none, run them one by one).
    fn mmGroup(self: *Gpu, ms: []const Mat, n: usize, x: hal.DevPtr, ys: []const hal.DevPtr) !?usize {
        if (n < 2 or n > skinny_max or skinny_off or hal.metal or ms.len < 2) return null;
        const r = self.run0(ms[0..@min(ms.len, 4)]) orelse return null;
        if (r.n < 2) return null;
        var out: Out = .{ .y = @splat(ys[r.n - 1]), .e = @splat(@intCast(r.rows)) };
        var e: usize = 0;
        for (0..r.n - 1) |j| {
            out.y[j] = ys[j];
            e += ms[j].rows;
            out.e[j] = @intCast(e);
        }
        const prev_keep = self.bq_keep;
        const prev_pre = self.bq_pre;
        const keep = self.takeKeep(x, ms[0].cols, n);
        if (try self.skinnySpec(r.hit, ms[0].enc, r.rows, ms[0].cols, n, x, out, keep)) return r.n;
        self.bq_keep = prev_keep;
        self.bq_pre = prev_pre;
        return null;
    }

    /// The next multiply is on the last one's x, unchanged since: its int8 copy stands.
    pub fn sameRows(self: *Gpu) void {
        self.bq_pre = self.bq_of[0] != 0;
    }

    /// Whether bq holds x's ([n][cols]) int8 copy for this multiply (mmDevEach, rowsQ);
    /// either way the next multiply asks again.
    fn takeKeep(self: *Gpu, x: hal.DevPtr, cols: usize, n: usize) bool {
        const keep = (self.bq_keep or self.bq_pre) and self.bq_of[0] == x and self.bq_of[1] == cols and self.bq_of[2] == n;
        self.bq_keep = false;
        self.bq_pre = false;
        return keep;
    }

    /// Y[t] = m X[t] for n tokens, X [n][cols] and Y [n][rows] in VRAM; no copy, no wait.
    pub fn mmDev(self: *Gpu, m: Mat, n: usize, x: hal.DevPtr, y: hal.DevPtr) !void {
        if (n == 1) return self.mvDev(m, x, y);
        const w = self.findHit(m) orelse return error.NotResident;
        return self.mmHit(w, m.enc, m.rows, m.cols, n, x, y);
    }

    fn mmHit(self: *Gpu, w: Hit, enc: Mat.Enc, rows_n: usize, cols_n: usize, n: usize, x: hal.DevPtr, y: hal.DevPtr) !void {
        if (w.q6 or w.q4) return self.mmPacked(w, enc, rows_n, cols_n, n, x, y);
        return self.mmI8(w, enc, rows_n, rows_n, cols_n, n, x, y);
    }

    /// Y = a q6 or q4 weight X: skinny rows go to mms_q6q8/q4q8; larger n unpacks to int8
    /// (k_q6_unpack / k_q4_unpack into q6w) and runs the int8 Tensor Core GEMMs.
    fn mmPacked(self: *Gpu, w: Hit, enc: Mat.Enc, rows_n: usize, cols_n: usize, n: usize, x: hal.DevPtr, y: hal.DevPtr) !void {
        if (n <= skinny_max and !skinny_off and !hal.metal) {
            const keep = self.takeKeep(x, cols_n, n);
            return self.skinny(w, enc, rows_n, cols_n, n, x, y, keep);
        }
        const tc_blocks = (rows_n + 63) / 64 * ((n + 31) / 32);
        // direct q4g x q8 Tensor Core GEMM: skips k_q4_unpack, q6w/q6y scratch, and halves weight bandwidth
        if (w.q4 and !q4tc_off and !self.k_q4_80_off and self.act8 and cols_n % 64 == 0 and n >= 64 and tc_blocks >= 16 and !tc_off and !gemm_off and self.mod80 != null) {
            if (self.k_q4_80 == null) {
                if (self.mod120 != null) {
                    const f0 = try self.func120("mm_q4q8_tc120");
                    const f1 = try self.func120("mm_q4q8_tc120s");
                    if (f0 != null and f1 != null) {
                        self.k_q4_80 = .{ f0.?, f1.? };
                        self.k_q4_80_smem = .{ 61440, 48128 };
                    }
                }
                if (self.k_q4_80 == null) {
                    const f0 = try self.func80("mm_q4q8_tc80");
                    const f1 = try self.func80("mm_q4q8_tc80s");
                    if (f0 != null and f1 != null) {
                        self.k_q4_80 = .{ f0.?, f1.? };
                        self.k_q4_80_smem = .{ 0, 0 };
                    } else self.k_q4_80_off = true;
                }
            }
            if (self.k_q4_80) |k| {
                const keep = self.takeKeep(x, cols_n, n);
                try self.quantRows(x, cols_n, n, keep);
                var pw = w.dev;
                var pq = self.bq;
                var ps = self.bs;
                var py = y;
                var rows: u32 = @intCast(rows_n);
                var cols: u32 = @intCast(cols_n);
                var nn: u32 = @intCast(n);
                var pg = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows, &cols, &nn };
                const bm: u32 = if (self.mod120 != null or rows_n < 1024) 64 else 128;
                const idx: usize = @intFromBool(bm == 64);
                return self.launch(k[idx], .{ (rows + bm - 1) / bm * ((nn + 127) / 128), 1, 1 }, .{ 256, 1, 1 }, self.k_q4_80_smem[idx], &pg);
            }
        }
        // direct q6g x q8 Tensor Core GEMM: skips k_q6_unpack and q6w/q6y scratch
        if (w.q6 and !q6tc_off and !self.k_q6_80_off and self.act8 and cols_n % 64 == 0 and n >= 64 and tc_blocks >= 16 and !tc_off and !gemm_off and self.mod80 != null) {
            if (self.k_q6_80 == null) {
                if (self.mod120 != null) {
                    const f0 = try self.func120("mm_q6q8_tc120");
                    const f1 = try self.func120("mm_q6q8_tc120s");
                    if (f0 != null and f1 != null) {
                        self.k_q6_80 = .{ f0.?, f1.? };
                        self.k_q6_80_smem = .{ 69632, 39168 };
                    }
                }
                if (self.k_q6_80 == null) {
                    const f0 = try self.func80("mm_q6q8_tc80");
                    const f1 = try self.func80("mm_q6q8_tc80s");
                    if (f0 != null and f1 != null) {
                        self.k_q6_80 = .{ f0.?, f1.? };
                        self.k_q6_80_smem = .{ 0, 0 };
                    } else self.k_q6_80_off = true;
                }
            }
            if (self.k_q6_80) |k| {
                const keep = self.takeKeep(x, cols_n, n);
                try self.quantRows(x, cols_n, n, keep);
                var pw = w.dev;
                var pq = self.bq;
                var ps = self.bs;
                var py = y;
                var rows: u32 = @intCast(rows_n);
                var cols: u32 = @intCast(cols_n);
                var nn: u32 = @intCast(n);
                var pg = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows, &cols, &nn };
                const bm: u32 = if (self.mod120 != null or rows_n < 1024) 64 else 128;
                const idx: usize = @intFromBool(bm == 64);
                return self.launch(k[idx], .{ (rows + bm - 1) / bm * ((nn + 127) / 128), 1, 1 }, .{ 256, 1, 1 }, self.k_q6_80_smem[idx], &pg);
            }
        }
        // Vulkan, f16 cooperative matrices: q4g64 as it is, no unpack
        if (w.q4 and self.act8 and !gemm_off and n >= 64 and tc_blocks >= 16) if (self.tcf(cols_n)) |k| {
            const keep = self.takeKeep(x, cols_n, n);
            try self.quantRows(x, cols_n, n, keep);
            return self.launchTcf(k[1], w.dev, rows_n, cols_n, n, y);
        };
        // Vulkan direct q4g/q6g x q8 cooperative-matrix GEMM: unpacks in fetch(), skips unpack scratch
        if (hal.vulkan() and self.coop and self.act8 and cols_n % 64 == 0 and n >= 64 and tc_blocks >= 16 and !tc_off and !gemm_off and ((w.q4 and !q4tc_off) or (w.q6 and !q6tc_off))) {
            const fns = if (w.q4) blk: {
                if (self.k_q4_tc == null) self.k_q4_tc = .{ try self.func("mm_q4q8_tc"), try self.func("mm_q4q8_tc64") };
                break :blk self.k_q4_tc.?;
            } else blk: {
                if (self.k_q6_tc == null) self.k_q6_tc = .{ try self.func("mm_q6q8_tc"), try self.func("mm_q6q8_tc64") };
                break :blk self.k_q6_tc.?;
            };
            const keep = self.takeKeep(x, cols_n, n);
            try self.quantRows(x, cols_n, n, keep);
            var pw = w.dev;
            var pq = self.bq;
            var ps = self.bs;
            var py = y;
            var rows: u32 = @intCast(rows_n);
            var cols: u32 = @intCast(cols_n);
            var nn: u32 = @intCast(n);
            var pg = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows, &cols, &nn };
            const g128 = (rows + 63) / 64 * ((nn + 127) / 128);
            if (g128 < 64) return self.launch(fns[1], .{ (rows + 63) / 64 * ((nn + 63) / 64), 1, 1 }, .{ 128, 1, 1 }, 0, &pg);
            return self.launch(fns[0], .{ g128, 1, 1 }, .{ 256, 1, 1 }, 0, &pg);
        }
        const rbp = if (w.q4) q4gRowBytes(cols_n, 64) else q6gRowBytes(cols_n, 64);
        const rb8 = @import("mat.zig").q8RowBytes(cols_n);
        var chunk = rows_n;
        if (rows_n * rb8 > q6_chunk_cap) chunk = @min(rows_n, @max(1024, q6_chunk_cap / rb8 / 1024 * 1024));
        if (chunk < rows_n) chunk = @min(chunk, @max(1024, q6_chunk_cap / 4 / n / 1024 * 1024)); // (q6y: [n][chunk] floats)
        if (self.k_q6 == null) self.k_q6 = .{ try self.func("k_q6_unpack"), try self.func("k_rows_scatter") };
        if (w.q4 and self.k_q4_unpack == null) self.k_q4_unpack = try self.func("k_q4_unpack");
        const unpack_f = if (w.q4) self.k_q4_unpack.? else self.k_q6.?[0];
        var r0: usize = 0;
        while (r0 < rows_n) : (r0 += chunk) {
            const cr = @min(chunk, rows_n - r0);
            try self.ensureQ6(cr * rb8, if (cr < rows_n) n * cr * 4 else 0);
            var ps = w.dev + r0 * rbp;
            var pd = self.q6w;
            var rows: u32 = @intCast(cr);
            var cols: u32 = @intCast(cols_n);
            var pu = [_]?*anyopaque{ &ps, &pd, &rows, &cols };
            try self.launch(unpack_f, .{ rows, 1, 1 }, .{ 256, 1, 1 }, 0, &pu);
            const wi: Hit = .{ .dev = self.q6w, .q8 = true, .gl = 6, .group_rows = w.group_rows };
            if (cr == rows_n) return self.mmI8(wi, enc, rows_n, rows_n, cols_n, n, x, y);
            try self.mmI8(wi, enc, cr, rows_n, cols_n, n, x, self.q6y);
            var py = y;
            var pt = self.q6y;
            var tr: u32 = @intCast(rows_n);
            var tr0: u32 = @intCast(r0);
            var nn: u32 = @intCast(n);
            var psc = [_]?*anyopaque{ &pt, &py, &rows, &tr, &tr0, &nn };
            try self.launch(self.k_q6.?[1], .{ @intCast((n * cr + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &psc);
            if (r0 + cr < rows_n) self.bq_keep = true; // (x as int8 is in bq now: the next chunk reuses it)
        }
    }

    /// q6w of `w_bytes` and q6y of `y_bytes` (0: not needed), or more.
    fn ensureQ6(self: *Gpu, w_bytes: usize, y_bytes: usize) !void {
        if (w_bytes <= self.q6w_cap and y_bytes <= self.q6y_cap) return;
        try self.segEnd(); // allocating syncs: not inside a capture
        if (w_bytes > self.q6w_cap) {
            var p = B.allocFor(.scratch, w_bytes) catch |e| {
                hal.noteGrowFail("gpu.ensureQ6", w_bytes);
                return e;
            };
            B.free(self.q6w);
            self.q6w = p;
            self.q6w_cap = w_bytes;
            _ = &p;
        }
        if (y_bytes > self.q6y_cap) {
            const p = B.allocFor(.scratch, y_bytes) catch |e| {
                hal.noteGrowFail("gpu.ensureQ6", y_bytes);
                return e;
            };
            B.free(self.q6y);
            self.q6y = p;
            self.q6y_cap = y_bytes;
        }
    }

    /// mmHit's int8 and float weights. dec_rows: the rows the kernel choices go by (m.rows
    /// but for a chunk of a q6 matrix: its whole).
    fn mmI8(self: *Gpu, w: Hit, enc: Mat.Enc, rows_n: usize, dec_rows: usize, cols_n: usize, n: usize, x: hal.DevPtr, y: hal.DevPtr) !void {
        std.debug.assert(!w.q6 and !w.q4);
        const m = struct { rows: usize, cols: usize }{ .rows = rows_n, .cols = cols_n };
        var pw = w.dev;
        var px = x;
        var py = y;
        var rows: u32 = @intCast(m.rows);
        var cols: u32 = @intCast(m.cols);
        var nn: u32 = @intCast(n);
        var gl: u32 = w.gl;
        var params = [_]?*anyopaque{ &pw, &px, &py, &rows, &cols, &nn, &gl };
        // enough 64-row x 32-token blocks to fill the GPU (zn bench gpu: 256x8192 at 256
        // tokens 1090 -> 152 us; 4x8192 is slower on the GEMM at any count)
        const blocks = (dec_rows + 63) / 64 * ((n + 31) / 32);
        const keep = self.takeKeep(x, m.cols, n);
        if (n <= skinny_max and !skinny_off and !hal.metal) {
            if (try self.skinnySpec(w, enc, m.rows, m.cols, n, x, .{ .y = @splat(y), .e = @splat(rows) }, keep)) return;
            return self.skinny(w, enc, m.rows, m.cols, n, x, y, keep);
        }
        // bf16 weights on the tensor cores: the tokens to F16 (scaled a row), F32 sums
        if (self.bf_tc and !w.q8 and enc == .bf16 and m.rows >= 32 and m.cols % 32 == 0 and !tc_off and !bf_tc_off and self.mod80 != null) {
            if (self.k_bf80 == null) self.k_bf80 = .{ (try self.func80("k_f16_rows")).?, (try self.func80("mm_bf16_tc80")).?, (try self.func80("mm_bf16_tc80s")).? };
            const k = self.k_bf80.?;
            const same = keep and self.bq_of[3] == 1;
            try self.ensureBq(2 * n * m.cols);
            var pq = self.bq;
            var ps = self.bs;
            if (!same) {
                var pc = cols;
                var pr = [_]?*anyopaque{ &px, &pq, &ps, &pc };
                try self.launch(k[0], .{ nn, 1, 1 }, .{ 256, 1, 1 }, 0, &pr);
            }
            self.bq_of = .{ x, m.cols, n, 1 };
            bf80_calls += 1;
            const bm: u32 = if (dec_rows >= 1024) 128 else 64;
            var pg = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows, &cols, &nn };
            return self.launch(k[@as(usize, 1) + @intFromBool(bm == 64)], .{ (rows + bm - 1) / bm * ((nn + 127) / 128), 1, 1 }, .{ 256, 1, 1 }, 0, &pg);
        }
        // the same on Vulkan's f16 cooperative matrices
        if (self.bf_tc and !w.q8 and enc == .bf16 and n >= 64 and !bf_tc_off) if (self.tcf(m.cols)) |k| {
            const same = keep and self.bq_of[3] == 1;
            try self.ensureBq(2 * n * m.cols);
            if (!same) {
                var pq = self.bq;
                var ps = self.bs;
                var pr = [_]?*anyopaque{ &px, &pq, &ps, &cols };
                try self.launch(k[3], .{ nn, 1, 1 }, .{ 256, 1, 1 }, 0, &pr);
            }
            self.bq_of = .{ x, m.cols, n, 1 };
            return self.launchTcf(k[2], w.dev, m.rows, m.cols, n, y);
        };
        // (fewer rows from 64 tokens: int8 as decode's matvecs, not float activations)
        if (w.q8 and !w.fact and w.gl == 6 and self.act8 and m.cols % 64 == 0 and (dec_rows >= 256 or n >= 64) and blocks >= 16 and !gemm_off) {
            // the tokens to int8 too, then the tiled GEMM (weights read once per 32 tokens)
            try self.quantRows(x, m.cols, n, keep);
            // its 16-byte reads: w a cuMemAlloc base + whole q8RowBytes rows, bq a base
            if (comptime !hal.metal) if (!hal.vulkan()) std.debug.assert(pw % 16 == 0 and self.bq % 16 == 0);
            var pq = self.bq;
            var ps = self.bs;
            var pg = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows, &cols, &nn };
            if (n >= 64 and !tc_off and self.hasTc()) {
                tc_calls += 1;
                if (try self.ensureGemm80()) |k| { // m16n8k32: 128 x 128 tiles, 64 x 128 under 1024 rows
                    tc80_calls += 1;
                    const tile = self.ktGemm80(w, m.rows, m.cols, n, self.bq, self.bs);
                    const bm: u32 = if (tile == 0) 128 else 64;
                    const idx: usize = @intFromBool(bm == 64);
                    return self.launch(k[idx], .{ (rows + bm - 1) / bm * ((nn + 127) / 128), 1, 1 }, .{ 256, 1, 1 }, self.k_gemm80_smem[idx], &pg);
                }
                if (m.rows >= 128 and m.rows <= 256 and m.cols >= 4096 and n <= 512 and y != self.q6y and self.tcf(m.cols) != null) {
                    if (self.k_tck == null) self.k_tck = .{ try self.func("mm_q8q8_tck"), try self.func("k_ksum") };
                    var part: u32 = 32; // 1,024 columns
                    var parts: u32 = (cols / 32 + part - 1) / part;
                    try self.ensureQ6(0, parts * n * m.rows * 4);
                    var pp = self.q6y;
                    var pk = [_]?*anyopaque{ &pw, &pq, &ps, &pp, &rows, &cols, &nn, &part };
                    tcf_calls += 1;
                    try self.launch(self.k_tck.?[0], .{ (rows + 127) / 128, (nn + 63) / 64, parts }, .{ 256, 1, 1 }, 0, &pk);
                    var count: u32 = rows * nn;
                    var pa = [_]?*anyopaque{ &pp, &py, &count, &parts };
                    return self.launch(self.k_tck.?[1], .{ (count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
                }
                if (m.rows >= 128) if (self.tcf(m.cols)) |k| return self.launchTcf(k[0], w.dev, m.rows, m.cols, n, y);
                if (self.k_gemm_tc == null) self.k_gemm_tc = try self.func("mm_q8q8_tc");
                if (hal.vulkan()) {
                    const g128 = (rows + 63) / 64 * ((nn + 127) / 128);
                    if (g128 < 64) {
                        if (self.k_gemm_tc64 == null) self.k_gemm_tc64 = self.func("mm_q8q8_tc64") catch null;
                        if (self.k_gemm_tc64) |k64| return self.launch(k64, .{ (rows + 63) / 64 * ((nn + 63) / 64), 1, 1 }, .{ 128, 1, 1 }, 0, &pg);
                    }
                    return self.launch(self.k_gemm_tc.?, .{ g128, 1, 1 }, .{ 256, 1, 1 }, 0, &pg);
                }
                return self.launch(self.k_gemm_tc.?, .{ (rows + 63) / 64, (nn + 63) / 64, 1 }, .{ 128, 1, 1 }, 0, &pg);
            }
            if (self.k_gemm == null) self.k_gemm = try self.func("mm_q8q8");
            return self.launch(self.k_gemm.?, .{ (rows + 63) / 64, (nn + 31) / 32, 1 }, .{ 256, 1, 1 }, 0, &pg);
        }
        const np: usize = if (w.q8 and w.gl != 6) 7 else 6;
        try self.launch(self.funcs(w, enc)[2], .{ (rows + 7) / 8, (nn + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, params[0..np]);
    }

    /// The f16 cooperative-matrix GEMMs for `cols` columns, or null: not Vulkan, no f16
    /// matrices on the device, or turned off.
    fn tcf(self: *Gpu, cols: usize) ?[4]hal.Func {
        if (!hal.vulkan() or tcf_off or tc_off or cols % 64 != 0) return null;
        if (self.k_tcf == null) {
            var k: [4]hal.Func = @splat(null);
            inline for (.{ "mm_q8q8_tcf", "mm_q4q8_tcf", "mm_bf16_tcf", "k_f16_rows" }, &k) |name, *f| f.* = self.func(name) catch {
                tcf_off = true;
                return null;
            };
            self.k_tcf = k;
        }
        return self.k_tcf;
    }

    /// One of them over bq and bs.
    fn launchTcf(self: *Gpu, f: hal.Func, w: hal.DevPtr, rows_n: usize, cols_n: usize, n: usize, y: hal.DevPtr) !void {
        tcf_calls += 1;
        var pw = w;
        var pq = self.bq;
        var ps = self.bs;
        var py = y;
        var rows: u32 = @intCast(rows_n);
        var cols: u32 = @intCast(cols_n);
        var nn: u32 = @intCast(n);
        var pg = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows, &cols, &nn };
        return self.launch(f, .{ (rows + 127) / 128, (nn + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, &pg);
    }

    /// x ([n][cols]) to int8 per 64 in bq and bs; keep: they hold it already (mmDevEach).
    fn quantRows(self: *Gpu, x: hal.DevPtr, cols: usize, n: usize, keep: bool) !void {
        const need = n * cols;
        const same = keep and self.bq_of[3] == 0; // (not an F16 copy)
        try self.ensureBq(need);
        var px = x;
        var pq = self.bq;
        var ps = self.bs;
        var flat: u32 = @intCast(need);
        var pqx = [_]?*anyopaque{ &px, &pq, &ps, &flat };
        if (!same) try self.launch((try self.act8Funcs())[0], .{ @intCast((need / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &pqx);
        self.bq_of = .{ x, cols, n, 0 };
    }

    /// Where a kernel that leaves x's ([n][cols]) int8 copy as quantRows does (k_group_rms_q,
    /// k_rank_act_q, k_mix_qn, k_silu_mul_q) writes it, so the next multiply, which must be on
    /// x and come before x changes, skips quantRows. Null: no int8 x here (or one row: mvDev).
    pub fn rowsQ(self: *Gpu, x: hal.DevPtr, cols: usize, n: usize) !?struct { xq: hal.DevPtr, xs: hal.DevPtr } {
        if (!self.act8 or n < 2 or cols % 64 != 0 or hal.metal) return null;
        try self.ensureBq(n * cols);
        self.bq_of = .{ x, cols, n, 0 };
        self.bq_pre = true;
        return .{ .xq = self.bq, .xs = self.bs };
    }

    /// bq of `bytes` or more, bs of a sixteenth (int8's scale per 64; F16's per token);
    /// prefill makes it before its first chunk.
    pub fn ensureBq(self: *Gpu, bytes: usize) !void {
        if (bytes <= self.bcap) return;
        try self.segEnd(); // allocating syncs: not inside a capture
        const bq = B.allocFor(.scratch, bytes) catch |e| {
            hal.noteGrowFail("gpu.ensureBq", bytes);
            return e;
        };
        errdefer B.free(bq);
        const bs = B.allocFor(.scratch, bytes / 16) catch |e| {
            hal.noteGrowFail("gpu.ensureBq", bytes / 16);
            return e;
        };
        self.dropBq();
        self.bq = bq;
        self.bs = bs;
        self.bcap = bytes;
    }

    /// Where an mms_ launch writes: up to 4 members of an upload group, rows [0, e[0]) to
    /// y[0], [e[0], e[1]) to y[1] and so on (a matrix alone: e all its rows).
    const Out = struct { y: [4]hal.DevPtr, e: [3]u32 };

    /// Y = W X for a few rows of X (rounds) on the shape-specialized mms_ kernel: the weights
    /// read once, each row summed as mvHit sums one. Kernel and T go by the upload group's
    /// rows (plain steps run each group whole), so a round's rows match plain steps' bit for
    /// bit. False: no such kernel here (nothing launched).
    fn skinnySpec(self: *Gpu, w: Hit, enc: Mat.Enc, rows_n: usize, cols_n: usize, n: usize, x: hal.DevPtr, out: Out, keep: bool) !bool {
        var pw = w.dev;
        var px = x;
        var rows: u32 = @intCast(rows_n);
        var nn: u32 = @intCast(n);
        var o = out;
        const key = @max(rows_n, w.group_rows); // the step's shape
        const q8q8 = w.q8 and !w.fact and self.act8 and cols_n % 64 == 0;
        const sf: ?spec.Fmt = if (q8q8) (if (w.q4) .q4q8 else if (w.q6) .q6q8 else .q8q8) else if (w.q8) (if (w.gl == 5) .q8g else null) else if (enc == .bf16) .bf16 else null;
        const fmt = sf orelse return false;
        const k = (try self.specMulti(fmt, key, cols_n)) orelse return false;
        if (prof.on) prof.shape(rows_n, cols_n);
        const sh = spec.shapeMulti(fmt, rows_n, cols_n, k.t);
        if (q8q8) {
            try self.quantRows(x, cols_n, n, keep);
            var pq = self.bq;
            var ps = self.bs;
            var p = [_]?*anyopaque{ &pw, &pq, &ps, &o.y[0], &o.y[1], &o.y[2], &o.y[3], &o.e[0], &o.e[1], &o.e[2], &rows, &nn };
            try self.launch(k.f, sh.grid, sh.block, 0, &p);
        } else {
            var p = [_]?*anyopaque{ &pw, &px, &o.y[0], &o.y[1], &o.y[2], &o.y[3], &o.e[0], &o.e[1], &o.e[2], &rows, &nn };
            try self.launch(k.f, sh.grid, sh.block, 0, &p);
        }
        return true;
    }

    /// skinnySpec's generic twin (mmw_ / mmb_), for shapes without an mms_ kernel.
    fn skinny(self: *Gpu, w: Hit, enc: Mat.Enc, rows_n: usize, cols_n: usize, n: usize, x: hal.DevPtr, y: hal.DevPtr, keep: bool) !void {
        var pw = w.dev;
        var px = x;
        var py = y;
        var rows: u32 = @intCast(rows_n);
        var cols: u32 = @intCast(cols_n);
        var nn: u32 = @intCast(n);
        var gl: u32 = w.gl;
        const key = @max(rows_n, w.group_rows); // the step's shape
        const warp = key >= warp_rows_min;
        const ggrid: [3]u32 = .{ if (warp) (rows + 7) / 8 else rows, (nn + 7) / 8, 1 };
        if (w.q6 or w.q4) { // mms_q6q8/q4q8 at the T mms_q8q8 would take (Vulkan: mmw/mmb_q6q8/q4q8)
            if (!self.act8 or cols_n % 64 != 0) return error.Q6NeedsAct8;
            if (hal.vulkan()) {
                try self.quantRows(x, cols_n, n, keep);
                var pq = self.bq;
                var ps = self.bs;
                if (prof.on) prof.shape(rows_n, cols_n);
                var p = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows, &cols, &nn };
                return self.launch(try self.skinnyFunc(if (w.q4) .q4q8 else .q6q8, warp), ggrid, .{ 256, 1, 1 }, 0, &p);
            }
            const fmt: spec.Fmt = if (w.q4) .q4q8 else .q6q8;
            const k = (try self.specMulti(fmt, key, cols_n)) orelse return error.Q6NoKernel;
            try self.quantRows(x, cols_n, n, keep);
            var pq = self.bq;
            var ps = self.bs;
            if (prof.on) prof.shape(rows_n, cols_n);
            // one matrix: every group member is y0 (Group.at's e0 = rows sends every row there)
            var p = [_]?*anyopaque{ &pw, &pq, &ps, &py, &py, &py, &py, &rows, &rows, &rows, &rows, &nn };
            const sh = spec.shapeMulti(fmt, rows_n, cols_n, k.t);
            return self.launch(k.f, sh.grid, sh.block, 0, &p);
        }
        if (prof.on) prof.shape(rows_n, cols_n);
        if (w.q8 and !w.fact and self.act8 and cols_n % 64 == 0) {
            try self.quantRows(x, cols_n, n, keep);
            var pq = self.bq;
            var ps = self.bs;
            var p = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows, &cols, &nn };
            return self.launch(try self.skinnyFunc(.q8q8, warp), ggrid, .{ 256, 1, 1 }, 0, &p);
        }
        const g: SkinnyFmt = if (w.q8) .q8 else switch (enc) {
            .bf16 => .bf16,
            .f16 => .f16,
            .f32 => .f32,
            .q8r64 => unreachable, // always int8 on the device
        };
        var p = [_]?*anyopaque{ &pw, &px, &py, &rows, &cols, &nn, &gl };
        return self.launch(try self.skinnyFunc(g, warp), ggrid, .{ 256, 1, 1 }, 0, &p);
    }

    const SkinnyFmt = enum { bf16, f16, f32, q8, q8q8, q4q8, q6q8 };

    /// mmw_<fmt> (a warp a row) or mmb_<fmt> (a block a row), looked up once.
    fn skinnyFunc(self: *Gpu, f: SkinnyFmt, warp: bool) !hal.Func {
        const slot = &self.k_skinny[@backingInt(f)][@intFromBool(warp)];
        if (slot.* == null) {
            var buf: [16]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "{s}_{s}", .{ if (warp) "mmw" else "mmb", @tagName(f) });
            slot.* = try self.funcOwned(name);
        }
        return slot.*.?;
    }

    /// Quantize the device vector x (cols floats) to int8 per 64 for the int8 matvecs that
    /// read it next. Call after every write to x; a no-op unless act8.
    fn act8Funcs(self: *Gpu) ![3]hal.Func {
        if (self.k8 == null) self.k8 = .{ try self.func("k_quant_x"), try self.func("mv_warp_q8q8"), try self.func("mv_block_q8q8") };
        return self.k8.?;
    }

    /// The int8 slot for x (made on first use); null without act8 or a free slot. A kernel
    /// that fills it itself (fused quantization) uses this instead of quantX.
    pub fn slotFor(self: *Gpu, x: hal.DevPtr, cols: usize) !?*XSlot {
        if (!self.act8 or cols % 64 != 0) return null;
        for (self.xslots[0..self.n_xslots]) |*sl| {
            if (sl.src == x and sl.cols == cols) return sl;
        }
        if (self.n_xslots == self.xslots.len) return null;
        const sl = &self.xslots[self.n_xslots];
        const xq = try B.allocFor(.scratch, cols);
        errdefer B.free(xq);
        sl.* = .{ .src = x, .cols = cols, .xq = xq, .xs = try B.allocFor(.scratch, cols / 64 * 4) };
        self.n_xslots += 1;
        return sl;
    }

    /// Forget every int8 slot (benchmarks that make many short-lived inputs).
    /// Free bq and bs (a raised prefill's: the next GEMM makes them at its own size).
    pub fn dropBq(self: *Gpu) void {
        self.bq_of = @splat(0);
        self.bq_pre = false;
        B.free(self.bq);
        B.free(self.bs);
        self.bq = 0;
        self.bs = 0;
        self.bcap = 0;
    }

    pub fn dropSlots(self: *Gpu) void {
        for (self.xslots[0..self.n_xslots]) |x| {
            B.free(x.xq);
            B.free(x.xs);
        }
        self.n_xslots = 0;
    }

    pub fn quantX(self: *Gpu, x: hal.DevPtr, cols: usize) !void {
        const slot = (try self.slotFor(x, cols)) orelse return;
        var px = x;
        var pq = slot.xq;
        var ps = slot.xs;
        var c: u32 = @intCast(cols);
        var params = [_]?*anyopaque{ &px, &pq, &ps, &c };
        const groups: u32 = @intCast(cols / 64);
        try self.launch((try self.act8Funcs())[0], .{ (groups + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
    }

    /// int8 rows times int8 x: the warp kernel for many rows, a block a row for few.
    fn launchQ8(self: *Gpu, w: hal.DevPtr, xq: hal.DevPtr, xs: hal.DevPtr, y: hal.DevPtr, rows_n: usize, cols_n: usize) !void {
        var pw = w;
        var pq = xq;
        var ps = xs;
        var py = y;
        var rows: u32 = @intCast(rows_n);
        var cols: u32 = @intCast(cols_n);
        var params = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows, &cols };
        if (try self.specFor(.q8q8, rows_n, cols_n)) |k| {
            const sh = spec.shape(rows_n, k.t, k.rw);
            return self.launch(k.f, sh.grid, sh.block, 0, params[0..5]);
        }
        if (!self.spec.off and self.spec.model != null) {
            // the autotuned RW at the default T (bit-identical to the generic kernel)
            const hit: Hit = .{ .dev = w, .q8 = true, .gl = 6 };
            if (self.ktMvPick(hit, .bf16, rows_n, cols_n, 0)) |rw| {
                if (rw > 1) {
                    var b: [64]u8 = undefined;
                    const nm = try std.fmt.bufPrint(&b, "mvs_q8q8_{d}_{d}_r{d}", .{ cols_n, spec.default(.q8q8, rows_n, cols_n), rw });
                    const f = try self.funcOwned(nm);
                    const sh = spec.shape(rows_n, spec.default(.q8q8, rows_n, cols_n), rw);
                    return self.launch(f, sh.grid, sh.block, 0, params[0..5]);
                }
            }
        }
        if (hal.vulkan()) {
            if (self.k8_r2 == null) self.k8_r2 = .{ try self.func("mv_warp_q8q8_r2"), try self.func("mv_block_q8q8_r2") };
            if (rows_n >= warp_rows_min) return self.launch(self.k8_r2.?[0], .{ (rows + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
            if (rows_n >= 128) return self.launch(self.k8_r2.?[1], .{ (rows + 1) / 2, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
            return self.launch((try self.act8Funcs())[2], .{ rows, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
        }
        if (rows_n >= warp_rows_min) return self.launch((try self.act8Funcs())[1], .{ (rows + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
        return self.launch((try self.act8Funcs())[2], .{ rows, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
    }

    /// The int8 copy of x made by quantX (null if there is none).
    pub fn xslot(self: *const Gpu, x: hal.DevPtr, cols: usize) ?struct { xq: hal.DevPtr, xs: hal.DevPtr } {
        for (self.xslots[0..self.n_xslots]) |sl| {
            if (sl.src == x and sl.cols == cols) return .{ .xq = sl.xq, .xs = sl.xs };
        }
        return null;
    }

    /// y = m x with x and y in VRAM; no copy, no wait. `m` must be resident.
    pub fn mvDev(self: *Gpu, m: Mat, x: hal.DevPtr, y: hal.DevPtr) !void {
        const w = self.findHit(m) orelse return error.NotResident;
        if (prof.on) prof.shape(m.rows, m.cols);
        return self.mvHit(w, m.enc, m.rows, m.cols, x, y);
    }

    /// Pre-allocate zeroed atomic counters for k_hc_up_mix4 before graph capture.
    pub fn ensureHcumCnt(self: *Gpu, ng: usize) !void {
        if (self.hcum_cnt_n >= ng) return;
        const n = @max(ng, 64);
        const p = try B.allocFor(.scratch, n * 4);
        const z = try self.gpa.alloc(f32, n);
        defer self.gpa.free(z);
        @memset(z, 0);
        try self.put(p, z);
        B.free(self.hcum_cnt);
        self.hcum_cnt = p;
        self.hcum_cnt_n = n;
    }

    /// k_rank_act_q, the hyper-connection's up matvec and k_mix_q in one launch (rank: the
    /// down projection's floats, out: the mixed input with its int8 slot), bit for bit what
    /// they give apart. False: this shape or backend has no such kernel; run them apart.
    pub fn hcUpMix(self: *Gpu, up: Mat, rank: hal.DevPtr, normed: hal.DevPtr, out: hal.DevPtr, hc: usize, inv_hc: f32) !bool {
        if (hal.metal or self.hcum_off or !self.act8 or hc != 4 or up.cols != 256 or up.rows % (4 * 64) != 0) return false;
        const w = self.findHit(up) orelse return false;
        if (!w.q8 or w.q4 or w.fact or w.gl != 6) return false;
        const H = up.rows / 4;
        if (!hal.vulkan()) {
            const fmt: spec.Fmt = if (w.q6) .q6q8 else .q8q8;
            const pk = (try self.specFor(fmt, up.rows, 256)) orelse return false;
            if (pk.t != 16) return false; // (its sums are T = 16's, bit-identical across RW)
        }
        const sl = (try self.slotFor(out, H)) orelse return false;
        const ng = H / 64;
        const kf_pair: struct { hal.Func, u32, u32 } = if (w.q6) blk: {
            if (self.hcum_q6_off) return false;
            if (self.hcum_q6 == null) self.hcum_q6 = self.func("k_hc_up_mix4_q6") catch {
                self.hcum_q6_off = true;
                return false;
            };
            break :blk .{ self.hcum_q6.?, @intCast(H / 16), 256 };
        } else blk: {
            if (self.mod120 != null and !self.hcum_120_off) {
                if (self.hcum_120 == null) self.hcum_120 = (self.func120("k_hc_up_mix1_120") catch null) orelse blk2: {
                    self.hcum_120_off = true;
                    break :blk2 null;
                };
                if (self.hcum_120) |f120| break :blk .{ f120, @intCast(H / 64), 512 };
            }
            if (self.hcum == null) self.hcum = self.func("k_hc_up_mix4") catch {
                self.hcum_off = true;
                return false;
            };
            break :blk .{ self.hcum.?, @intCast(H / 16), 256 };
        };
        if (self.hcum_cnt_n < ng) {
            if (self.mode != .direct) return false;
            try self.ensureHcumCnt(ng);
        }
        if (prof.on) prof.shape(up.rows, up.cols);
        var pw = w.dev;
        var pr = rank;
        var pn = normed;
        var po = out;
        var pq = sl.xq;
        var ps = sl.xs;
        var pc = self.hcum_cnt;
        var hh: u32 = @intCast(H);
        var iv = inv_hc;
        var params = [_]?*anyopaque{ &pw, &pr, &pn, &po, &pq, &ps, &pc, &hh, &iv };
        try self.launch(kf_pair[0], .{ kf_pair[1], 1, 1 }, .{ kf_pair[2], 1, 1 }, 0, &params);
        return true;
    }

    /// Fused prefill hyper-connection: silu(rank * inv_hc) quant + up GEMM (q8 or q6) + sigmoid mix
    /// + optional int8 quant of out, skipping the b.gate intermediate and k_mix_qn launch.
    pub fn hcUpMixPrefill(self: *Gpu, up: Mat, n: usize, rank: hal.DevPtr, normed: hal.DevPtr, out: hal.DevPtr, with_q: bool, hc: usize, inv_hc: f32) !bool {
        if (hcpf_off or self.k_hcpf_off or hal.metal or !self.act8 or gemm_off or hc != 4 or up.cols != 256 or n < 64 or up.rows % (4 * 64) != 0) return false;
        const use_sm80 = !hal.vulkan() and !hal.hip and !tc_off and self.mod80 != null;
        const use_vk_coop = hal.vulkan() and !tc_off and self.coop;
        const use_dp4a = !use_sm80 and !use_vk_coop;
        if (!use_sm80 and !use_vk_coop and !use_dp4a) return false;
        const w = self.findHit(up) orelse return false;
        if (!w.q8 or w.q4 or w.fact or w.gl != 6) return false;
        if (self.k_hcpf == null) {
            if (use_sm80) {
                self.k_hcpf = try self.func80("mm_hc_up_mix_tc80");
            } else if (use_vk_coop) {
                self.k_hcpf = self.func("mm_hc_up_mix_tc") catch null;
            } else {
                self.k_hcpf = self.func("mm_hc_up_mix") catch null;
            }
            if (self.k_hcpf == null) {
                self.k_hcpf_off = true;
                return false;
            }
        }
        const kf = self.k_hcpf.?;
        const H = up.rows / 4;
        var pw = w.dev;
        if (w.q6) {
            const rb8 = @import("mat.zig").q8RowBytes(256);
            try self.ensureQ6(up.rows * rb8, 0);
            if (self.k_q6 == null) self.k_q6 = .{ self.func("k_q6_unpack") catch return false, self.func("k_rows_scatter") catch return false };
            var ps_u = w.dev;
            var pd_u = self.q6w;
            var rows_u: u32 = @intCast(up.rows);
            var cols_u: u32 = 256;
            var pu = [_]?*anyopaque{ &ps_u, &pd_u, &rows_u, &cols_u };
            try self.launch(self.k_q6.?[0], .{ rows_u, 1, 1 }, .{ 256, 1, 1 }, 0, &pu);
            pw = self.q6w;
        }
        var pq: hal.DevPtr = 0;
        var ps: hal.DevPtr = 0;
        if (with_q) {
            const q = (try self.rowsQ(out, H, n)) orelse return false;
            pq = q.xq;
            ps = q.xs;
        } else {
            self.bq_keep = false;
        }
        var pr = rank;
        var pn = normed;
        var po = out;
        var hh: u32 = @intCast(H);
        var nn: u32 = @intCast(n);
        var iv = inv_hc;
        var params = [_]?*anyopaque{ &pw, &pr, &pn, &po, &pq, &ps, &hh, &nn, &iv };
        const tn: usize = if (use_dp4a) 32 else 64;
        const blk: u32 = if (use_vk_coop) 128 else 256;
        const grid_x: u32 = @intCast((H / 64) * ((n + tn - 1) / tn));
        try self.launch(kf, .{ grid_x, 1, 1 }, .{ blk, 1, 1 }, 0, &params);
        return true;
    }

    /// y = down (silu(g) * u): k_silu_mul_q and the down matvec (512 columns, T = 32) in one
    /// launch, bit for bit. False: no such kernel here; run them apart.
    pub fn mvSiluDown(self: *Gpu, down: Mat, g: hal.DevPtr, u: hal.DevPtr, y: hal.DevPtr) !bool {
        if (hal.metal or self.siluq_off or !self.act8 or down.cols != 512) return false;
        const w = self.findHit(down) orelse return false;
        if (!w.q8 or w.fact or w.gl != 6) return false;
        if (!hal.vulkan()) {
            const fmt: spec.Fmt = if (w.q4) .q4q8 else if (w.q6) .q6q8 else .q8q8;
            const pk = (try self.specFor(fmt, down.rows, 512)) orelse return false;
            if (pk.t != 32) return false; // (its sums are T = 32's, bit-identical across RW)
        }
        const kf = if (w.q4) blk: {
            if (self.siluq_q4_off) return false;
            if (self.siluq_q4 == null) self.siluq_q4 = self.func("k_mv_silu_q4_512_r2") catch {
                self.siluq_q4_off = true;
                return false;
            };
            break :blk self.siluq_q4.?;
        } else if (w.q6) blk: {
            if (self.siluq_q6_off) return false;
            if (self.siluq_q6 == null) self.siluq_q6 = self.func("k_mv_silu_q6_512_r2") catch {
                self.siluq_q6_off = true;
                return false;
            };
            break :blk self.siluq_q6.?;
        } else blk: {
            if (self.siluq == null) self.siluq = self.func("k_mv_silu_q8_512_r2") catch {
                self.siluq_off = true;
                return false;
            };
            break :blk self.siluq.?;
        };
        if (prof.on) prof.shape(down.rows, down.cols);
        var pw = w.dev;
        var pg = g;
        var pu = u;
        var py = y;
        var rows: u32 = @intCast(down.rows);
        var params = [_]?*anyopaque{ &pw, &pg, &pu, &py, &rows };
        try self.launch(kf, .{ @intCast((down.rows + 15) / 16), 1, 1 }, .{ 256, 1, 1 }, 0, &params);
        return true;
    }

    /// y = a q6 or q4 weight x, one row of x: mvs_q6q8/q4q8 on the int8 copy of x.
    fn mvPacked(self: *Gpu, w: Hit, rows_n: usize, cols_n: usize, x: hal.DevPtr, y: hal.DevPtr) !void {
        if (!self.act8 or cols_n % 64 != 0) return error.Q6NeedsAct8;
        if (hal.vulkan()) {
            var pq: hal.DevPtr = undefined;
            var ps: hal.DevPtr = undefined;
            if (self.xslot(x, cols_n)) |sl| {
                pq = sl.xq;
                ps = sl.xs;
            } else {
                try self.quantRows(x, cols_n, 1, false);
                pq = self.bq;
                ps = self.bs;
            }
            var pw = w.dev;
            var py = y;
            var rows: u32 = @intCast(rows_n);
            var cols: u32 = @intCast(cols_n);
            var params = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows, &cols };
            const fns = if (w.q4) blk: {
                if (self.k_q4_mv == null) self.k_q4_mv = .{ try self.func("mv_warp_q4q8_r2"), try self.func("mv_block_q4q8_r2") };
                break :blk self.k_q4_mv.?;
            } else blk: {
                if (self.k_q6_mv == null) self.k_q6_mv = .{ try self.func("mv_warp_q6q8_r2"), try self.func("mv_block_q6q8_r2") };
                break :blk self.k_q6_mv.?;
            };
            if (rows_n >= warp_rows_min) return self.launch(fns[0], .{ (rows + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
            return self.launch(fns[1], .{ (rows + 1) / 2, 1, 1 }, .{ 256, 1, 1 }, 0, &params);
        }
        const fmt: spec.Fmt = if (w.q4) .q4q8 else .q6q8;
        const k = (try self.specFor(fmt, rows_n, cols_n)) orelse return error.Q6NoKernel;
        var pq: hal.DevPtr = undefined;
        var ps: hal.DevPtr = undefined;
        if (self.xslot(x, cols_n)) |sl| {
            pq = sl.xq;
            ps = sl.xs;
        } else {
            try self.quantRows(x, cols_n, 1, false);
            pq = self.bq;
            ps = self.bs;
        }
        var pw = w.dev;
        var py = y;
        var rows: u32 = @intCast(rows_n);
        var params = [_]?*anyopaque{ &pw, &pq, &ps, &py, &rows };
        const sh = spec.shape(rows_n, k.t, k.rw);
        return self.launch(k.f, sh.grid, sh.block, 0, &params);
    }

    /// mvs_q8g and mvs_bf16 read w's rows and x 16 bytes at a time: rows of a descriptor width
    /// (q8gRowBytes, or 2 bytes a column) from a cuMemAlloc base, x a float row.
    fn vec16(w: hal.DevPtr, x: hal.DevPtr) void {
        if (comptime !hal.metal) if (!hal.vulkan()) std.debug.assert(w % 16 == 0 and x % 16 == 0);
    }

    fn mvHit(self: *Gpu, w: Hit, enc: Mat.Enc, rows_n: usize, cols_n: usize, x: hal.DevPtr, y: hal.DevPtr) !void {
        if (w.q6 or w.q4) return self.mvPacked(w, rows_n, cols_n, x, y);
        if (w.q8 and !w.fact and w.gl == 6 and self.act8) if (self.xslot(x, cols_n)) |sl| {
            return self.launchQ8(w.dev, sl.xq, sl.xs, y, rows_n, cols_n);
        };
        var pw = w.dev;
        var px = x;
        var py = y;
        var rows: u32 = @intCast(rows_n);
        var cols: u32 = @intCast(cols_n);
        var gl: u32 = w.gl;
        var params = [_]?*anyopaque{ &pw, &px, &py, &rows, &cols, &gl };
        const f = self.funcs(w, enc);
        const np: usize = if (w.q8 and w.gl != 6) 6 else 5;
        // gl == 6's int8 kernels take the float x (a slot would have gone to launchQ8
        // above); the tuned-RW branch below must therefore never fire for them: it
        // launches mvs_<fmt> with params[0..4], right only for a float-x fmt.
        const sf: ?spec.Fmt = if (w.q8) (if (w.gl == 5) .q8g else null) else if (enc == .bf16) .bf16 else null;
        if (sf) |fmt| if (try self.specFor(fmt, rows_n, cols_n)) |k| {
            vec16(pw, px);
            const sh = spec.shape(rows_n, k.t, k.rw);
            return self.launch(k.f, sh.grid, sh.block, 0, params[0..4]);
        };
        if (!self.spec.off and self.spec.model != null) {
            if (self.ktMvPick(w, enc, rows_n, cols_n, x)) |rw| {
                if (rw > 1) {
                    const fmt2 = sf orelse return self.launch(f[if (rows_n >= warp_rows_min) 0 else 1], if (rows_n >= warp_rows_min) .{ (rows + 7) / 8, 1, 1 } else .{ rows, 1, 1 }, .{ 256, 1, 1 }, 0, params[0..np]);
                    const t = spec.default(fmt2, rows_n, cols_n);
                    if (t != 0) {
                        vec16(pw, px);
                        var b: [64]u8 = undefined;
                        const nm = try std.fmt.bufPrint(&b, "mvs_{s}_{d}_{d}_r{d}", .{ @tagName(fmt2), cols_n, t, rw });
                        const kf = try self.funcOwned(nm);
                        const sh = spec.shape(rows_n, t, rw);
                        return self.launch(kf, sh.grid, sh.block, 0, params[0..4]);
                    }
                }
            }
        }
        if (rows_n >= warp_rows_min) {
            try self.launch(f[0], .{ (rows + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, params[0..np]);
        } else {
            try self.launch(f[1], .{ rows, 1, 1 }, .{ 256, 1, 1 }, 0, params[0..np]);
        }
    }

    /// Float-activation kernels (warp, block, batch) for a resident matrix.
    fn funcs(self: *const Gpu, w: Hit, enc: Mat.Enc) [3]hal.Func {
        std.debug.assert(!w.q6 and !w.q4); // int8 kernels on q6/q4 rows would read garbage
        if (w.q8) return if (w.gl == 6) self.q8 else self.q8g;
        const e = @backingInt(enc);
        return .{ self.warp[e], self.block[e], self.batch[e] };
    }

    pub fn now() u64 {
        return @import("../sys/os.zig").monoNs();
    }

    fn reserve(self: *Gpu, n: usize) !void {
        if (n <= self.cap) return;
        const cap = std.math.ceilPowerOfTwo(usize, n) catch n;
        // Alloc-before-free: the new pair first, so a refused grow keeps the old
        // scratch usable (never traded for a hole that may not fit). The caller
        // falls back for this call; the next smaller request still runs.
        const dx = B.allocFor(.scratch, cap * 4) catch |e| {
            hal.noteGrowFail("gpu.reserve", cap * 4);
            return e;
        };
        errdefer B.free(dx);
        const dy = B.allocFor(.scratch, cap * 4) catch |e| {
            hal.noteGrowFail("gpu.reserve", cap * 4);
            return e;
        };
        errdefer B.free(dy);
        var hx = B.allocHostRing(cap * 4) catch |e| {
            hal.noteGrowFail("gpu.reserve", cap * 4);
            return e;
        };
        const hy = B.allocHostRing(cap * 4) catch |e| {
            hal.noteGrowFail("gpu.reserve", cap * 4);
            B.freeHostRing(&hx);
            return e;
        };
        self.freeScratch();
        self.dx = dx;
        self.dy = dy;
        self.hx = hx;
        self.hy = hy;
        self.cap = cap;
    }

    fn freeScratch(self: *Gpu) void {
        if (self.dx != 0) B.free(self.dx);
        if (self.dy != 0) B.free(self.dy);
        if (self.hx.host_ptr != null) B.freeHostRing(&self.hx);
        if (self.hy.host_ptr != null) B.freeHostRing(&self.hy);
        self.dx = 0;
        self.dy = 0;
        self.cap = 0;
    }
};

/// One row as int8 with an f16 scale per 64 weights (scale = max |w| / 127).
pub fn quantRowQ8(w: []const f32, out: []u8) void {
    quantRowQ8G(w, out, 64);
}

/// quantRowQ8 with a scale per `gs` weights (Gpu.q8gRowBytes).
pub fn quantRowQ8G(w: []const f32, out: []u8, gs: usize) void {
    const cols = w.len;
    var g: usize = 0;
    while (g * gs < cols) : (g += 1) {
        const ws = w[g * gs ..][0..gs];
        var amax: f32 = 0;
        for (ws) |v| amax = @max(amax, @abs(v));
        const sc: f16 = @floatCast(amax / 127.0);
        const scf: f32 = sc;
        const inv: f32 = if (scf > 0) 1.0 / scf else 0;
        for (ws, 0..) |v, i| {
            const q = std.math.clamp(@round(v * inv), -127.0, 127.0);
            out[g * gs + i] = @bitCast(@as(i8, @intFromFloat(q)));
        }
        std.mem.writeInt(u16, out[cols + 2 * g ..][0..2], @bitCast(sc), .little);
    }
}

/// Q4G row layout: symmetric 4-bit codes in -7..7 stored biased by +8 (u = c + 8 in 1..15).
/// Eight codes pack into 4 bytes (low nibbles = c0..c3, high nibbles = c4..c7) for zero-shuffle
/// SWAR sign-extension on GPU. Followed by cols/gs f16 scales and zero padding to 16 bytes.
pub fn q4gRowBytes(cols: usize, gs: usize) usize {
    return std.mem.alignForward(usize, cols / 2 + 2 * (cols / gs), 16);
}

/// quantRowQ6G for 4-bit symmetric weights (-7..7, scale = max |w| / 7, q4gRowBytes layout).
pub fn quantRowQ4G(w: []const f32, out: []u8, gs: usize) void {
    const cols = w.len;
    std.debug.assert(cols % gs == 0 and gs % 8 == 0);
    const rb = q4gRowBytes(cols, gs);
    std.debug.assert(out.len >= rb);
    const scales_at = cols / 2;
    var g: usize = 0;
    while (g * gs < cols) : (g += 1) {
        const ws = w[g * gs ..][0..gs];
        var amax: f32 = 0;
        for (ws) |v| amax = @max(amax, @abs(v));
        const sc: f16 = @floatCast(amax / 7.0);
        const scf: f32 = sc;
        const inv: f32 = if (scf > 0) 1.0 / scf else 0;
        var j: usize = 0;
        while (j < gs) : (j += 8) {
            const off = (g * gs + j) / 2;
            for (0..4) |k| {
                const q0: i32 = @intFromFloat(std.math.clamp(@round(ws[j + k] * inv), -7.0, 7.0));
                const q1: i32 = @intFromFloat(std.math.clamp(@round(ws[j + k + 4] * inv), -7.0, 7.0));
                const n0: u8 = @intCast(q0 + 8);
                const n1: u8 = @intCast(q1 + 8);
                out[off + k] = n0 | (n1 << 4);
            }
        }
        std.mem.writeInt(u16, out[scales_at + 2 * g ..][0..2], @bitCast(sc), .little);
    }
    @memset(out[scales_at + 2 * (cols / gs) .. rb], 0);
}

/// Q6G row layout (CPU reference; not used by upload or the kernels yet).
/// Codes are 6-bit two's complement in -31..31. Four codes c0..c3 pack into 3 bytes,
/// little-endian: v = (c0 & 63) | (c1 & 63) << 6 | (c2 & 63) << 12 | (c3 & 63) << 18, stored
/// as v, v >> 8, v >> 16. A row is cols * 3 / 4 packed code bytes, then cols / gs f16 scales
/// (little-endian u16 bit patterns), then zero padding up to a multiple of 16 bytes.
/// Requires cols % gs == 0 and gs % 4 == 0.
pub fn q6gRowBytes(cols: usize, gs: usize) usize {
    return std.mem.alignForward(usize, cols / 4 * 3 + 2 * (cols / gs), 16);
}

/// quantRowQ8G with 31 in place of 127 (q6gRowBytes layout, scale = max |w| / 31).
pub fn quantRowQ6G(w: []const f32, out: []u8, gs: usize) void {
    const cols = w.len;
    std.debug.assert(cols % gs == 0 and gs % 4 == 0);
    const rb = q6gRowBytes(cols, gs);
    std.debug.assert(out.len >= rb);
    const scales_at = cols / 4 * 3;
    var g: usize = 0;
    while (g * gs < cols) : (g += 1) {
        const ws = w[g * gs ..][0..gs];
        var amax: f32 = 0;
        for (ws) |v| amax = @max(amax, @abs(v));
        const sc: f16 = @floatCast(amax / 31.0);
        const scf: f32 = sc;
        const inv: f32 = if (scf > 0) 1.0 / scf else 0;
        var j: usize = 0;
        while (j < gs) : (j += 4) {
            var v: u32 = 0;
            for (0..4) |k| {
                const q = std.math.clamp(@round(ws[j + k] * inv), -31.0, 31.0);
                const c: u32 = @as(u6, @bitCast(@as(i6, @intFromFloat(q))));
                v |= c << @intCast(6 * k);
            }
            const off = (g * gs + j) / 4 * 3;
            out[off] = @truncate(v);
            out[off + 1] = @truncate(v >> 8);
            out[off + 2] = @truncate(v >> 16);
        }
        std.mem.writeInt(u16, out[scales_at + 2 * g ..][0..2], @bitCast(sc), .little);
    }
    @memset(out[scales_at + 2 * (cols / gs) .. rb], 0);
}

/// Code i of a q6g row (see q6gRowBytes).
fn q6Code(row: []const u8, i: usize) i8 {
    const b = i / 4 * 3;
    const v: u32 = @as(u32, row[b]) | (@as(u32, row[b + 1]) << 8) | (@as(u32, row[b + 2]) << 16);
    const c: u6 = @truncate(v >> @intCast(6 * (i % 4)));
    return @as(i6, @bitCast(c));
}

/// Scale of group g of a q6g row with `cols` weights (f16 bits, widened to f32).
fn q6Scale(row: []const u8, cols: usize, g: usize) f32 {
    const bits = std.mem.readInt(u16, row[cols / 4 * 3 + 2 * g ..][0..2], .little);
    const sc: f16 = @bitCast(bits);
    return sc;
}

/// Unpack codes.len codes (a multiple of 4) from the packed prefix of a q6g row.
pub fn unpackQ6(row: []const u8, codes: []i8) void {
    std.debug.assert(codes.len % 4 == 0);
    for (codes, 0..) |*c, i| c.* = q6Code(row, i);
}

/// Dequantize a q6g row of out.len weights: out[i] = code_i * scale of group i / gs.
pub fn dequantRowQ6G(row: []const u8, gs: usize, out: []f32) void {
    const cols = out.len;
    std.debug.assert(cols % gs == 0 and gs % 4 == 0);
    for (out, 0..) |*o, i| {
        o.* = @as(f32, @floatFromInt(q6Code(row, i))) * q6Scale(row, cols, i / gs);
    }
}

/// CPU reference matvec on q6g rows: y[r] = sum_i dequant(w_ri) * x[i], accumulated in f64.
pub fn matvecQ6G(rows: []const u8, n_rows: usize, cols: usize, gs: usize, x: []const f32, y: []f32) void {
    std.debug.assert(cols % gs == 0 and gs % 4 == 0);
    const rb = q6gRowBytes(cols, gs);
    std.debug.assert(rows.len >= n_rows * rb and x.len >= cols and y.len >= n_rows);
    for (0..n_rows) |r| {
        const row = rows[r * rb ..][0..rb];
        var acc: f64 = 0;
        for (0..cols) |i| {
            const w = @as(f64, q6Code(row, i)) * @as(f64, q6Scale(row, cols, i / gs));
            acc += w * @as(f64, x[i]);
        }
        y[r] = @floatCast(acc);
    }
}

test "q6: pack and unpack round trip" {
    // Every code -31..31 (then 0 padding), scale exactly 1 because the group holds +-31.
    var w: [64]f32 = @splat(0);
    var c: i32 = -31;
    var i: usize = 0;
    while (c <= 31) : (c += 1) {
        w[i] = @floatFromInt(c);
        i += 1;
    }
    var row: [q6gRowBytes(64, 64)]u8 = undefined;
    quantRowQ6G(&w, &row, 64);
    var codes: [64]i8 = undefined;
    unpackQ6(&row, &codes);
    for (w, codes) |wv, cv| try std.testing.expectEqual(@as(i8, @intFromFloat(wv)), cv);

    // Random codes; +-31 in each group keeps the scale at exactly 1.
    var prng = std.Random.DefaultPrng.init(0x6a7);
    const rnd = prng.random();
    var rw: [128]f32 = undefined;
    for (&rw) |*v| v.* = @floatFromInt(rnd.intRangeAtMost(i32, -31, 31));
    rw[0] = 31;
    rw[1] = -31;
    rw[64] = 31;
    rw[65] = -31;
    var rrow: [q6gRowBytes(128, 64)]u8 = undefined;
    quantRowQ6G(&rw, &rrow, 64);
    var rcodes: [128]i8 = undefined;
    unpackQ6(&rrow, &rcodes);
    for (rw, rcodes) |wv, cv| try std.testing.expectEqual(@as(i8, @intFromFloat(wv)), cv);
}

test "q6: known bytes for codes 1 -1 31 -31" {
    // 6-bit fields: 1 = 000001, -1 = 111111, 31 = 011111, -31 = 100001 (33).
    // v = 1 | 63 << 6 | 31 << 12 | 33 << 18 = 0x85FFC1, so the bytes are C1 FF 85.
    const expected = [_]u8{ 0xC1, 0xFF, 0x85 };
    var w = [_]f32{ 1, -1, 31, -31 };
    var row: [q6gRowBytes(4, 4)]u8 = undefined;
    quantRowQ6G(&w, &row, 4);
    try std.testing.expectEqualSlices(u8, &expected, row[0..3]);
    var codes: [4]i8 = undefined;
    unpackQ6(&expected, &codes);
    try std.testing.expectEqualSlices(i8, &.{ 1, -1, 31, -31 }, &codes);
}

/// Test-local copy of quantRowQ8G's rule with 31 in place of 127: expected codes and scale bits.
fn q6TestRef(w: []const f32, gs: usize, codes: []i8, scales: []u16) void {
    const cols = w.len;
    var g: usize = 0;
    while (g * gs < cols) : (g += 1) {
        const ws = w[g * gs ..][0..gs];
        var amax: f32 = 0;
        for (ws) |v| amax = @max(amax, @abs(v));
        const sc: f16 = @floatCast(amax / 31.0);
        const scf: f32 = sc;
        const inv: f32 = if (scf > 0) 1.0 / scf else 0;
        for (ws, 0..) |v, i| {
            const q = std.math.clamp(@round(v * inv), -31.0, 31.0);
            codes[g * gs + i] = @intFromFloat(q);
        }
        scales[g] = @bitCast(sc);
    }
}

test "q6: codes and scales follow the q8 rule with 31" {
    var prng = std.Random.DefaultPrng.init(0x6b6);
    const rnd = prng.random();
    const shapes = [_][2]usize{ .{ 64, 64 }, .{ 256, 32 }, .{ 128, 16 } };
    for (shapes) |sh| {
        const cols = sh[0];
        const gs = sh[1];
        for (0..3) |variant| { // 0: normal, 1: an all-zero group, 2: one huge outlier
            const w = try std.testing.allocator.alloc(f32, cols);
            defer std.testing.allocator.free(w);
            for (w) |*v| v.* = rnd.floatNorm(f32);
            if (variant == 1) @memset(w[0..gs], 0);
            if (variant == 2) w[cols - 1] = 1e4;

            const rb = q6gRowBytes(cols, gs);
            const row = try std.testing.allocator.alloc(u8, rb);
            defer std.testing.allocator.free(row);
            @memset(row, 0xAA); // quantRowQ6G must overwrite the codes, scales and padding
            quantRowQ6G(w, row, gs);

            const ecodes = try std.testing.allocator.alloc(i8, cols);
            defer std.testing.allocator.free(ecodes);
            const escales = try std.testing.allocator.alloc(u16, cols / gs);
            defer std.testing.allocator.free(escales);
            q6TestRef(w, gs, ecodes, escales);

            const codes = try std.testing.allocator.alloc(i8, cols);
            defer std.testing.allocator.free(codes);
            unpackQ6(row, codes);
            try std.testing.expectEqualSlices(i8, ecodes, codes);
            for (escales, 0..) |s, g| {
                const got = std.mem.readInt(u16, row[cols / 4 * 3 + 2 * g ..][0..2], .little);
                try std.testing.expectEqual(s, got);
            }
            for (row[cols / 4 * 3 + 2 * (cols / gs) ..]) |b| try std.testing.expectEqual(@as(u8, 0), b);
        }
    }
}

/// Scale of group g of a q6g row, as f64 (test helper).
fn q6TestScale(row: []const u8, cols: usize, g: usize) f64 {
    const bits = std.mem.readInt(u16, row[cols / 4 * 3 + 2 * g ..][0..2], .little);
    const sc: f16 = @bitCast(bits);
    return sc;
}

test "q6: matvec stays within the rounding bound of the float product" {
    var prng = std.Random.DefaultPrng.init(0x3a7);
    const rnd = prng.random();
    const n_rows = 37;
    const cols = 256;
    for ([_]usize{ 64, 32 }) |gs| {
        const w = try std.testing.allocator.alloc(f32, n_rows * cols);
        defer std.testing.allocator.free(w);
        for (w) |*v| v.* = rnd.floatNorm(f32);
        const x = try std.testing.allocator.alloc(f32, cols);
        defer std.testing.allocator.free(x);
        for (x) |*v| v.* = rnd.floatNorm(f32);

        const rb = q6gRowBytes(cols, gs);
        const mat = try std.testing.allocator.alloc(u8, n_rows * rb);
        defer std.testing.allocator.free(mat);
        for (0..n_rows) |r| quantRowQ6G(w[r * cols ..][0..cols], mat[r * rb ..][0..rb], gs);

        const y = try std.testing.allocator.alloc(f32, n_rows);
        defer std.testing.allocator.free(y);
        matvecQ6G(mat, n_rows, cols, gs, x, y);

        const dq = try std.testing.allocator.alloc(f32, cols);
        defer std.testing.allocator.free(dq);
        for (0..n_rows) |r| {
            const row = mat[r * rb ..][0..rb];
            var yf: f64 = 0;
            var bound: f64 = 0;
            for (0..cols) |i| {
                yf += @as(f64, w[r * cols + i]) * @as(f64, x[i]);
                bound += @abs(@as(f64, x[i])) * q6TestScale(row, cols, i / gs) / 2;
            }
            try std.testing.expect(@abs(@as(f64, y[r]) - yf) <= bound + 1e-4 * (1 + @abs(yf)));

            dequantRowQ6G(row, gs, dq);
            var ed: f64 = 0;
            for (dq, x) |d, xv| ed += @as(f64, d) * @as(f64, xv);
            try std.testing.expect(@abs(@as(f64, y[r]) - ed) <= 1e-4 * (1 + @abs(ed)));
        }
    }
}

test "q6: row sizes" {
    // 64/64: 48 + 2 = 50 -> 64. 4096/64: 3072 + 128 = 3200. 256/32: 192 + 16 = 208 -> 208.
    try std.testing.expectEqual(@as(usize, 64), q6gRowBytes(64, 64));
    try std.testing.expectEqual(@as(usize, 3200), q6gRowBytes(4096, 64));
    try std.testing.expectEqual(@as(usize, 208), q6gRowBytes(256, 32));
    // Gpu.q8gRowBytes(4096, 6) = 4096 + 2 * 64 = 4224.
    try std.testing.expect(q6gRowBytes(4096, 64) < Gpu.q8gRowBytes(4096, 6));
}

test "kernel parameter sizes come from the PTX" {
    if (hal.metal) return error.SkipZigTest;
    const ps = ptxParams(ptx, "mv_warp_bf16").?;
    try std.testing.expectEqualSlices(u8, &.{ 8, 8, 8, 4, 4 }, ps.size[0..ps.n]);
    try std.testing.expect(ptxParams(ptx, "mv_warp_bf") == null);
    try std.testing.expect(ptxParams(".entry k(\n.param .b8 a[16]\n)", "k") == null);
}

test "the sm_61 PTX has every kernel but the tensor-core ones, with the same parameters" {
    if (hal.metal) return error.SkipZigTest;
    var it = std.mem.tokenizeSequence(u8, ptx, ".entry ");
    _ = it.next();
    var n: usize = 0;
    while (it.next()) |rest| {
        const name = rest[0 .. std.mem.indexOfScalar(u8, rest, '(') orelse continue];
        const a = ptxParams(ptx, name) orelse continue;
        const mma = std.mem.startsWith(u8, name, "vg_mma_") or std.mem.startsWith(u8, name, "vg_flash_") or std.mem.endsWith(u8, name, "_tc");
        const b = ptxParams(ptx61, name) orelse {
            try std.testing.expect(mma);
            continue;
        };
        try std.testing.expect(!mma);
        try std.testing.expectEqualSlices(u8, a.size[0..a.n], b.size[0..b.n]);
        n += 1;
    }
    try std.testing.expect(n > 50);
}

test "ZINC_PTX=61 loads the sm_61 kernels" {
    const g = Gpu.init(std.testing.allocator, 0) catch return error.SkipZigTest;
    defer g.deinit();
    const forced = if (libc.getenv("ZINC_PTX")) |v| std.mem.eql(u8, std.mem.span(v), "61") else false;
    if (!forced) return @import("../testkit.zig").skip("set ZINC_PTX=61 to run it", .{});
    try std.testing.expect(!g.hasMma());
    try std.testing.expectError(error.PtxFuncNotFound, B.getFunc(g.mod, "vg_mma_bf16"));
}

test "every Vulkan kernel has its PTX twin's parameter sizes" {
    if (hal.metal) return error.SkipZigTest;
    const V = @import("../gpu/vulkan.zig");
    if (!@import("../testkit.zig").gpuAllowed() or !V.Backend.init(0)) return error.SkipZigTest;
    const m = try V.Backend.loadModule();
    defer V.Backend.unloadModule(m);
    for (V.table) |e| {
        const name = std.mem.span(e.name);
        if (std.mem.endsWith(u8, name, ".dot")) continue;
        const twin_name: []const u8 = if (std.mem.eql(u8, name, "mv_warp_q4q8_r2") or std.mem.eql(u8, name, "mv_warp_q6q8_r2"))
            "mv_warp_q8q8"
        else if (std.mem.eql(u8, name, "mv_block_q4q8_r2") or std.mem.eql(u8, name, "mv_block_q6q8_r2"))
            "mv_block_q8q8"
        else if (std.mem.eql(u8, name, "mmw_q4q8") or std.mem.eql(u8, name, "mmw_q6q8"))
            "mmw_q8q8"
        else if (std.mem.eql(u8, name, "mmb_q4q8") or std.mem.eql(u8, name, "mmb_q6q8"))
            "mmb_q8q8"
        else if (std.mem.eql(u8, name, "mm_q4q8_tc") or std.mem.eql(u8, name, "mm_q4q8_tc64") or std.mem.eql(u8, name, "mm_q6q8_tc") or std.mem.eql(u8, name, "mm_q6q8_tc64"))
            "mm_q8q8"
        else if (std.mem.startsWith(u8, name, "k_xpf_gu4_res"))
            "k_xpf_gu_res"
        else if (std.mem.eql(u8, name, "k_xpf_dn_res_tcf"))
            "k_xpf_dn_res"
        else if (std.mem.eql(u8, name, "mm_bf16_tcf"))
            "mm_bf16_tc80"
        else if (std.mem.eql(u8, name, "mm_q8q8_tcf") or std.mem.eql(u8, name, "mm_q4q8_tcf"))
            "mm_q8q8"
        else
            name;
        const want = ptxParams(ptx, twin_name) orelse ptxParams(ptx80, twin_name) orelse
            (if (std.mem.endsWith(u8, twin_name, "_tc")) ptxParams(ptx, twin_name[0 .. twin_name.len - 3]) else null) orelse
            (if (std.mem.endsWith(u8, twin_name, "_tc64")) ptxParams(ptx, twin_name[0 .. twin_name.len - 5]) else null) orelse
            (if (std.mem.eql(u8, name, "mm_q8q8_tck") or std.mem.eql(u8, name, "k_ksum") or std.mem.eql(u8, name, "k_topconf")) continue else null) orelse // (Vulkan only)
            (if (std.mem.endsWith(u8, twin_name, "_r2")) ptxParams(ptx, twin_name[0 .. twin_name.len - 3]) else null) orelse
            return error.NoPtxTwin;
        var sz: [24]u8 = undefined;
        const f = V.Backend.getFunc(m, e.name) catch |err| {
            // (cooperative-matrix kernels load only where the device has them)
            if (std.mem.indexOf(u8, name, "_tc") != null and !V.Backend.info().?.has_fp16_mma) continue;
            return err;
        };
        const n = V.Backend.paramSizes(f, &sz).?;
        std.testing.expectEqualSlices(u8, want.size[0..want.n], sz[0..n]) catch |err| {
            std.debug.print("kernel {s}\n", .{name});
            return err;
        };
    }
}

test "every CUDA kernel but the listed CUDA-only ones is in the Vulkan manifest" {
    if (hal.metal) return error.SkipZigTest;
    const V = @import("../gpu/vulkan.zig");
    // shape-specialized matvecs (off on Vulkan), the vision tower (CPU on Vulkan), GPU routing (off by default),
    // the fused mv_spec kernels and k_route_t (their unfused twins run on Vulkan)
    const cuda_only = [_][]const u8{ "mvs_", "mms_", "vg_", "k_xroute", "k_xland", "k_xloop_", "k_hc_up_mix", "k_hc_up_mix_ref", "k_mv_silu_q8_512", "k_mv_silu_q4_512", "k_mv_silu_q6_512", "k_route_ref", "k_route_t", "k_attn_topl", "k_attn_topf", "k_attn_score2", "k_tl_gu", "k_i8_rows", "k_attn_attend8", "k_attn_attend8_gqa", "k_attn_attend8_gqa_n" };
    var it = std.mem.splitSequence(u8, ptx, ".entry ");
    _ = it.next();
    next: while (it.next()) |rest| {
        const name = rest[0 .. std.mem.indexOfScalar(u8, rest, '(') orelse continue];
        for (cuda_only) |p| if (std.mem.startsWith(u8, name, p)) continue :next;
        for (V.table) |e| if (std.mem.eql(u8, std.mem.span(e.name), name)) continue :next;
        std.debug.print("{s}: no Vulkan kernel (src/gpu/vk/kernels.zig)\n", .{name});
        return error.NoVulkanTwin;
    }
}

test "every local header included by matvec.cu under ZINC_HIP is in hip_headers" {
    const Sources = struct {
        fn hasHeader(name: []const u8) bool {
            for (hip_headers) |h| if (std.mem.eql(u8, std.mem.span(h.name), name)) return true;
            return false;
        }
        fn checkText(text: []const u8) !void {
            var lines = std.mem.splitScalar(u8, text, '\n');
            while (lines.next()) |line| {
                const t = std.mem.trim(u8, line, " \t\r");
                if (!std.mem.startsWith(u8, t, "#include \"")) continue;
                const rest = t["#include \"".len..];
                const end = std.mem.indexOfScalar(u8, rest, '"') orelse continue;
                const inc = rest[0..end];
                if (std.mem.eql(u8, inc, "vision.cu")) continue; // guarded by #ifndef ZINC_HIP
                if (!hasHeader(inc)) {
                    std.debug.print("HIP header missing from gpu.zig hip_headers: {s}\n", .{inc});
                    return error.MissingHipHeader;
                }
            }
        }
    };
    try Sources.checkText(hip_src);
    for (hip_headers) |h| try Sources.checkText(std.mem.span(h.text));
}

test "PTX override without the core kernels falls back to the builtin PTX" {
    // A stale ZINC_PTX_DIR/matvec.ptx loads fine as a module but lacks kernels Gpu.init
    // needs; it must be rejected (probe) instead of failing init with PtxFuncNotFound.
    if (hal.metal or hal.vulkan() or hal.hip) return error.SkipZigTest;
    if (!B.init(0)) return error.SkipZigTest;
    defer B.shutdown();
    const d = B.info() orelse return error.SkipZigTest;
    if (d.cc_major * 10 + d.cc_minor < 75) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const bogus: [:0]const u8 = ".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry vec_add_f32(.param .u64 p) { ret; }\n";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "matvec.ptx", .data = bogus });
    var dirbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dirpath = try std.fmt.bufPrint(&dirbuf, "{s}/{s}", .{ std.testing.TmpDir.parent_dir_path, tmp.sub_path });
    const envx = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    var dirz: [std.Io.Dir.max_path_bytes:0]u8 = undefined;
    @memcpy(dirz[0..dirpath.len], dirpath);
    dirz[dirpath.len] = 0;
    _ = envx.setenv("ZINC_PTX_DIR", &dirz, 1);
    defer _ = envx.unsetenv("ZINC_PTX_DIR");
    var src: [:0]const u8 = ptx;
    var owned = false;
    var mma_ok = false;
    const m = Gpu.loadMod(std.testing.allocator, &src, &owned, &mma_ok) orelse return error.SkipZigTest;
    defer B.unloadModule(m);
    try std.testing.expect(!owned); // bogus override rejected: builtin PTX in use
    try std.testing.expectEqual(@as([:0]const u8, ptx).ptr, src.ptr);
    if (owned) std.testing.allocator.free(src);
}

test "graph records read a u32 as 4 bytes and hash pointers in full" {
    var ps: Params = .{ .n = 2 };
    ps.size[0] = 8;
    ps.size[1] = 4;
    const sig = struct {
        fn f(p: Params, ptr: u64, n: *[2]u32) [2]u64 {
            var pl: Gpu.Pending = undefined;
            var h = std.hash.Wyhash.init(0);
            var pp = ptr;
            var params = [_]?*anyopaque{ &pp, &n[0] };
            Gpu.record(&pl, &h, p, &params);
            return .{ h.final(), pl.vals[1] };
        }
    }.f;
    var n = [2]u32{ 7, 0xdeadbeef }; // the word after the u32 must not be read
    const a = sig(ps, 0x1_0000_1000, &n);
    try std.testing.expectEqual(@as(u64, 7), a[1]);
    // same low 32 bits, another pointer: another graph
    try std.testing.expect(a[0] != sig(ps, 0x2_0000_1000, &n)[0]);
    n[1] = 0;
    try std.testing.expectEqual(a[0], sig(ps, 0x1_0000_1000, &n)[0]);
}
