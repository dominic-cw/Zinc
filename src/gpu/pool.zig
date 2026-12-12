const std = @import("std");
const hal = @import("hal.zig");

pub const Vendor = enum { nvidia_cuda, amd_rocm, intel_ze };

pub const NvidiaGen = enum {
    pascal_sm61, // GTX 1060 / 1070 / 1080 / 1080 Ti (DP4A INT8, FP32 acc)
    volta_sm70, // Titan V / V100
    turing_sm75, // RTX 2060 - 2080 Ti (FP16x2 + DP4A)
    ampere_sm80, // RTX 3060 - 3090 Ti / A100 (cp.async + bf16)
    ada_sm89, // RTX 4060 - 4090 (FP8 + L2 residency)
    hopper_sm90, // H100 / H200
    blackwell_sm120, // RTX 5070 - 5090 / B200 (FP4/FP8)
    legacy,

    pub fn fromComputeCap(major: c_int, minor: c_int) NvidiaGen {
        const cc = major * 10 + minor;
        if (cc >= 100) return .blackwell_sm120;
        if (cc >= 90) return .hopper_sm90;
        if (cc >= 89) return .ada_sm89;
        if (cc >= 80) return .ampere_sm80;
        if (cc >= 75) return .turing_sm75;
        if (cc >= 70) return .volta_sm70;
        if (cc >= 61) return .pascal_sm61;
        return .legacy;
    }

    pub fn ptxTarget(self: NvidiaGen) []const u8 {
        return switch (self) {
            .pascal_sm61 => "sm_61",
            .volta_sm70 => "sm_70",
            .turing_sm75 => "sm_75",
            .ampere_sm80 => "sm_80",
            .ada_sm89 => "sm_89",
            .hopper_sm90 => "sm_90",
            .blackwell_sm120 => "sm_90", // forward-compatible PTX ISA
            .legacy => "sm_61",
        };
    }

    pub fn label(self: NvidiaGen) []const u8 {
        return switch (self) {
            .pascal_sm61 => "Pascal (sm_61 DP4A)",
            .volta_sm70 => "Volta (sm_70)",
            .turing_sm75 => "Turing (sm_75 FP16x2+DP4A)",
            .ampere_sm80 => "Ampere (sm_80/86)",
            .ada_sm89 => "Ada Lovelace (sm_89)",
            .hopper_sm90 => "Hopper (sm_90)",
            .blackwell_sm120 => "Blackwell (sm_100/120)",
            .legacy => "Legacy CUDA",
        };
    }
};

const RocmDev = extern struct {
    name: [128]u8,
    vram_total: u64,
    vram_free: u64,
    cc_major: c_int,
    cc_minor: c_int,
    cu_count: c_int,
    warp_size: c_int,
};

const IntelDev = extern struct {
    name: [128]u8,
    vram_total: u64,
    eu_count: u32,
    simd_width: u32,
    device_id: u32,
};

const watch = @import("init_watch.zig");
extern "c" fn zinc_rocm_device_count() c_int;
extern "c" fn zinc_rocm_device_info(ordinal: c_int, out: *RocmDev) bool;
extern "c" fn zinc_intel_device_count() c_int;
extern "c" fn zinc_intel_device_info(ordinal: c_int, out: *IntelDev) bool;

pub const GpuDevice = struct {
    vendor: Vendor,
    ordinal: u32,
    name: [128]u8,
    vram_total: u64,
    vram_free: u64,
    nv_gen: NvidiaGen = .legacy,
    cc: c_int = 0,

    /// A CUDA card zn can run kernels on (compute 6.1+); other vendors: true.
    pub fn usable(self: *const GpuDevice) bool {
        return self.vendor != .nvidia_cuda or self.cc >= hal.min_cc;
    }

    pub fn nameSlice(self: *const GpuDevice) []const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }
};

pub const LayerRange = struct {
    gpu_index: usize,
    layer_start: usize,
    layer_end: usize, // exclusive
    holds_lm_head: bool,
};

/// Discover all available GPUs across NVIDIA CUDA, AMD ROCm HIP, and Intel Level Zero.
pub fn discoverAll(alloc: std.mem.Allocator) ![]GpuDevice {
    var list: std.ArrayList(GpuDevice) = .empty;
    errdefer list.deinit(alloc);

    // 1. NVIDIA CUDA devices: enumerate without a context per card (hal).
    if (!hal.metal and !hal.vulkan()) {
        var buf: [16]hal.Cand = undefined;
        const cs = hal.Backend.candidates(&buf);
        for (cs) |c| {
            var name: [128]u8 = @splat(0);
            @memcpy(&name, &c.name);
            try list.append(alloc, .{
                .vendor = .nvidia_cuda,
                .ordinal = @intCast(c.ordinal),
                .name = name,
                .vram_total = c.vram_total,
                .vram_free = c.vram_free,
                .nv_gen = NvidiaGen.fromComputeCap(@divTrunc(c.cc, 10), @mod(c.cc, 10)),
                .cc = c.cc,
            });
        }
    }

    // 2. AMD ROCm HIP devices
    const n_rocm = watch.run(.other, zinc_rocm_device_count, .{});
    var r: c_int = 0;
    while (r < n_rocm) : (r += 1) {
        var rd: RocmDev = undefined;
        if (watch.run(.other, zinc_rocm_device_info, .{ r, &rd })) {
            try list.append(alloc, .{
                .vendor = .amd_rocm,
                .ordinal = @intCast(r),
                .name = rd.name,
                .vram_total = rd.vram_total,
                .vram_free = rd.vram_free,
            });
        }
    }

    // 3. Intel Level Zero devices
    const n_intel = watch.run(.other, zinc_intel_device_count, .{});
    var ii: c_int = 0;
    while (ii < n_intel) : (ii += 1) {
        var id: IntelDev = undefined;
        if (watch.run(.other, zinc_intel_device_info, .{ ii, &id })) {
            try list.append(alloc, .{
                .vendor = .intel_ze,
                .ordinal = @intCast(ii),
                .name = id.name,
                .vram_total = id.vram_total,
                .vram_free = id.vram_total,
            });
        }
    }

    return list.toOwnedSlice(alloc);
}

/// Split `n_layers` proportionally across N heterogeneous GPUs (e.g. GTX 1080 8GB + GTX 1070 8GB).
pub fn planMultiGpuSplit(alloc: std.mem.Allocator, gpus: []const GpuDevice, n_layers: usize) ![]LayerRange {
    if (gpus.len == 0) return alloc.alloc(LayerRange, 0);
    var total_vram: u128 = 0;
    for (gpus) |g| total_vram += @max(g.vram_free, 1);

    const out = try alloc.alloc(LayerRange, gpus.len);
    var cursor: usize = 0;
    for (gpus, 0..) |g, i| {
        const by_vram: usize = @intCast((@as(u128, n_layers) * @as(u128, @max(g.vram_free, 1))) / total_vram);
        // a layer at least while there are enough for every GPU left (no empty ranges)
        const later = gpus.len - 1 - i;
        const room = (n_layers - cursor) -| later;
        const share: usize = if (later == 0) n_layers - cursor else @min(@max(by_vram, 1), room);
        const end = @min(n_layers, cursor + share);
        out[i] = .{
            .gpu_index = i,
            .layer_start = cursor,
            .layer_end = end,
            .holds_lm_head = (i + 1 == gpus.len),
        };
        cursor = end;
    }
    return out;
}

test "Multi-GPU split: a small GPU still gets a layer" {
    const g = std.mem.zeroes(GpuDevice);
    var gpus = [_]GpuDevice{ g, g };
    gpus[0].vram_free = 1 << 30;
    gpus[1].vram_free = 48 << 30;
    const s = try planMultiGpuSplit(std.testing.allocator, &gpus, 40);
    defer std.testing.allocator.free(s);
    try std.testing.expect(s[0].layer_end > s[0].layer_start);
    try std.testing.expectEqual(@as(usize, 40), s[1].layer_end);
}

test "Multi-GPU pool: GTX 1080 (sm_61) + GTX 1070 (sm_61) split 40 Qwen4 layers evenly" {
    const alloc = std.testing.allocator;
    const gpus = [_]GpuDevice{
        .{ .vendor = .nvidia_cuda, .ordinal = 0, .name = @splat(0), .vram_total = 8 << 30, .vram_free = 7 << 30, .nv_gen = NvidiaGen.fromComputeCap(6, 1) },
        .{ .vendor = .nvidia_cuda, .ordinal = 1, .name = @splat(0), .vram_total = 8 << 30, .vram_free = 7 << 30, .nv_gen = NvidiaGen.fromComputeCap(6, 1) },
    };
    try std.testing.expectEqual(NvidiaGen.pascal_sm61, gpus[0].nv_gen);
    try std.testing.expectEqualStrings("sm_61", gpus[0].nv_gen.ptxTarget());

    const split = try planMultiGpuSplit(alloc, &gpus, 40);
    defer alloc.free(split);
    try std.testing.expectEqual(@as(usize, 2), split.len);
    try std.testing.expectEqual(@as(usize, 0), split[0].layer_start);
    try std.testing.expectEqual(@as(usize, 20), split[0].layer_end);
    try std.testing.expectEqual(@as(usize, 20), split[1].layer_start);
    try std.testing.expectEqual(@as(usize, 40), split[1].layer_end);
    try std.testing.expect(split[1].holds_lm_head);
}
