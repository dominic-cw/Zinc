const std = @import("std");
const config = @import("config.zig");
const ExitCode = config.ExitCode;
const ram_budget = @import("engine/ram_budget.zig");
const placement = @import("engine/placement.zig");

/// Smallest RAM the engine can run with (`--ram` below this is refused in load.zig);
/// derived from the budget, ~3.3 GiB on the real model. Below the recommendation
/// (20 GiB free) zn still runs -- with --lite / a smaller --ram budget.
pub fn minRamBytes() u64 {
    return ram_budget.minimum(placement.qwen4, .{});
}

pub const Tier = enum {
    l0_1m,
    l0_768k,
    l0_512k,
    l1_512k,
    l2_512k,
    l3_lite,

    pub fn label(self: Tier) []const u8 {
        return switch (self) {
            .l0_1m => "L0 (1M ctx, 4-bit KV)",
            .l0_768k => "L0-768K (768K ctx, 4-bit KV)",
            .l0_512k => "L0-512K (512K ctx, 4-bit KV)",
            .l1_512k => "L1 (512K ctx, 4-bit KV, no engram cache)",
            .l2_512k => "L2 (512K ctx, 4-bit KV, 12.5 GiB pack)",
            .l3_lite => "L3 (--lite: 256K ctx, 4-bit KV, 8 GiB pack)",
        };
    }
};

pub fn probeTotalRamGib(io: std.Io) f64 {
    if (@import("sys/os.zig").macMem()) |m| return @as(f64, @floatFromInt(m.total)) / (1 << 30);
    var buf: [4096]u8 = undefined;
    const raw = std.Io.Dir.cwd().readFile(io, "/proc/meminfo", &buf) catch return 32.0;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemTotal:")) {
            var it = std.mem.tokenizeAny(u8, line["MemTotal:".len..], " \t");
            if (it.next()) |tok| {
                const kb = std.fmt.parseInt(u64, tok, 10) catch return 32.0;
                return @as(f64, @floatFromInt(kb)) / (1024.0 * 1024.0);
            }
        }
    }
    return 32.0;
}

pub const Sizing = struct {
    tier: Tier = .l3_lite,
    ctx_tokens: u32 = 0,
    pack_bytes: u64 = 0,
    kv_bits: u8 = 4,
    ctx_bytes: u64 = 0,
    engram_cache: u64 = 0,
    expert_cache: u64 = 0,
    slots_per_layer: u16 = 0,
    chunk_tokens: u32 = 16_384,
    threads: u8 = 8,
};

pub const CudaProbe = extern struct {
    gpu_available: bool,
    gpu_name: [128]u8,
    cc_major: c_int,
    cc_minor: c_int,
    driver_version: c_int,
    vram_total_bytes: u64,
    vram_free_bytes: u64,
    vram_used_bytes: u64,
    pcie_h2d_gbs: f64,
    vram_d2d_gbs: f64,
    dev_count: c_int = 0,
    devs: [16]Dev = @splat(.{}),

    pub const Dev = extern struct {
        name: [128]u8 = @splat(0),
        cc_major: c_int = 0,
        cc_minor: c_int = 0,
        vram_total_bytes: u64 = 0,
        vram_free_bytes: u64 = 0,
    };
};

pub const CpuFlags = extern struct {
    has_avx512f: bool,
    has_avx512bw: bool,
    has_avx512vnni: bool,
    has_avx512vbmi2: bool,
    has_avx512bf16: bool,
    has_gfni: bool,
    has_f16c: bool,
};

const StorageProbe = extern struct {
    nvme_read_gbs: f64,
    used_odirect: bool,
    disk_free_bytes: u64,
};

const HugepageProbe = extern struct {
    hugepage_2m_available: bool,
    madv_collapse_ok: bool,
};

extern "c" fn zinc_probe_cpu_flags(out: *CpuFlags) void;
extern "c" fn zinc_probe_cuda(out: *CudaProbe, run_bench: bool) void;
extern "c" fn zinc_bench_ddr(nthreads: u32, cpu_ids: [*]const c_int, out_triad: *f64, out_read: *f64) void;
extern "c" fn zinc_probe_storage(out: *StorageProbe, run_bench: bool) void;
extern "c" fn zinc_probe_hugepages(out: *HugepageProbe) void;
extern "c" fn zinc_set_high_priority(target_nice: c_int, out_actual_nice: *c_int) bool;

pub const Result = struct {
    ram_total: u64 = 0,
    ram_avail: u64 = 0,
    ram_used: u64 = 0,
    swap_total: u64 = 0,
    swap_used: u64 = 0,
    has_zram: bool = false,
    zram_orig: u64 = 0,
    zram_mem: u64 = 0,

    cpu_model_buf: [128]u8 = @splat(0),
    cpu_model_len: usize = 0,
    logical_cpus: u32 = 1,
    physical_cores: u32 = 1,
    phys_ids: [64]c_int = @splat(0),
    flags: CpuFlags = std.mem.zeroes(CpuFlags),

    nice_ok: bool = false,
    actual_nice: c_int = 0,

    ddr_triad_gbs: f64 = 0,
    ddr_read_gbs: f64 = 0,
    cuda: CudaProbe = std.mem.zeroes(CudaProbe),
    storage: StorageProbe = std.mem.zeroes(StorageProbe),
    hugepages: HugepageProbe = std.mem.zeroes(HugepageProbe),

    sizing: Sizing = .{},
    refuse_ram: bool = false, // below the engine minimum only; swap use merely warns

    pub fn cpuModel(self: *const Result) []const u8 {
        return if (self.cpu_model_len == 0) "unknown" else self.cpu_model_buf[0..self.cpu_model_len];
    }
    pub fn gpuName(self: *const Result) []const u8 {
        return std.mem.sliceTo(&self.cuda.gpu_name, 0);
    }
};

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1024.0 * 1024.0 * 1024.0);
}

fn readAbs(io: std.Io, path: []const u8, buf: []u8) ?[]const u8 {
    const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return null;
    defer f.close(io);
    const n = f.readPositionalAll(io, buf, 0) catch return null;
    return buf[0..n];
}

fn meminfoKb(content: []const u8, key: []const u8) u64 {
    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, key)) continue;
        var toks = std.mem.tokenizeAny(u8, line[key.len..], " \t");
        if (toks.next()) |num| return (std.fmt.parseInt(u64, num, 10) catch 0) * 1024;
    }
    return 0;
}

fn probeMemory(io: std.Io, pf: *Result) void {
    var buf: [8192]u8 = undefined;
    if (@import("sys/os.zig").macMem()) |m| {
        pf.ram_total = m.total >> 10; // kB, as meminfo
        pf.ram_avail = m.avail >> 10;
        pf.ram_used = pf.ram_total -| pf.ram_avail;
        pf.swap_total = m.swap_total >> 10;
        pf.swap_used = m.swap_used >> 10;
    }
    if (readAbs(io, "/proc/meminfo", &buf)) |s| {
        pf.ram_total = meminfoKb(s, "MemTotal:");
        pf.ram_avail = meminfoKb(s, "MemAvailable:");
        pf.ram_used = pf.ram_total -| pf.ram_avail;
        pf.swap_total = meminfoKb(s, "SwapTotal:");
        pf.swap_used = pf.swap_total -| meminfoKb(s, "SwapFree:");
    }
    var zbuf: [256]u8 = undefined;
    if (readAbs(io, "/sys/block/zram0/mm_stat", &zbuf)) |zs| {
        var toks = std.mem.tokenizeAny(u8, zs, " \t\r\n");
        const s_orig = toks.next() orelse return;
        _ = toks.next() orelse return;
        const s_mem = toks.next() orelse return;
        pf.zram_orig = std.fmt.parseInt(u64, s_orig, 10) catch 0;
        pf.zram_mem = std.fmt.parseInt(u64, s_mem, 10) catch 0;
        pf.has_zram = true;
    }
}

fn probeCpu(io: std.Io, pf: *Result) void {
    const n = std.Thread.getCpuCount() catch 1;
    pf.logical_cpus = @intCast(@max(n, 1));

    var cbuf: [16384]u8 = undefined;
    if (readAbs(io, "/proc/cpuinfo", &cbuf)) |s| {
        var lines = std.mem.splitScalar(u8, s, '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, "model name")) continue;
            if (std.mem.indexOfScalar(u8, line, ':')) |c| {
                const name = std.mem.trim(u8, line[c + 1 ..], " \t\r");
                const len = @min(name.len, pf.cpu_model_buf.len - 1);
                @memcpy(pf.cpu_model_buf[0..len], name[0..len]);
                pf.cpu_model_len = len;
                break;
            }
        }
    }

    var seen: [256]bool = @splat(false);
    var phys: u32 = 0;
    for (0..@min(pf.logical_cpus, 256)) |c| {
        if (phys >= 64) break;
        var pbuf: [128]u8 = undefined;
        const path = std.fmt.bufPrint(&pbuf, "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list", .{c}) catch break;
        var sbuf: [64]u8 = undefined;
        var primary: usize = c;
        if (readAbs(io, path, &sbuf)) |sv| {
            var toks = std.mem.tokenizeAny(u8, sv, ",- \t\r\n");
            if (toks.next()) |first| {
                const parsed = std.fmt.parseInt(usize, first, 10) catch c;
                if (parsed < 256) primary = parsed;
            }
        }
        if (!seen[primary]) {
            seen[primary] = true;
            pf.phys_ids[phys] = @intCast(primary);
            phys += 1;
        }
    }
    pf.physical_cores = if (phys > 0) phys else @max(1, pf.logical_cpus / 2);
    zinc_probe_cpu_flags(&pf.flags);
}

fn sizeMachine(pf: *Result) void {
    const GiB: f64 = 1024.0 * 1024.0 * 1024.0;
    const avail = gib(pf.ram_avail);
    var s = Sizing{ .threads = @intCast(@min(@max(pf.physical_cores, 1), 16)) };

    if (avail >= 28.0) {
        s.tier = .l0_1m;
        s.ctx_tokens = 1_048_576;
        s.pack_bytes = @intFromFloat(16.1 * GiB);
        s.ctx_bytes = @intFromFloat(5.73 * GiB);
        s.engram_cache = @intFromFloat(3.0 * GiB);
    } else if (avail >= 26.0) {
        s.tier = .l0_768k;
        s.ctx_tokens = 786_432;
        s.pack_bytes = @intFromFloat(16.1 * GiB);
        s.ctx_bytes = @intFromFloat(4.32 * GiB);
        s.engram_cache = @intFromFloat(3.0 * GiB);
    } else if (avail >= 24.0) {
        s.tier = .l0_512k;
        s.ctx_tokens = 524_288;
        s.pack_bytes = @intFromFloat(16.1 * GiB);
        s.ctx_bytes = @intFromFloat(2.90 * GiB);
        s.engram_cache = @intFromFloat(3.0 * GiB);
    } else if (avail >= 22.0) {
        s.tier = .l1_512k;
        s.ctx_tokens = 524_288;
        s.pack_bytes = @intFromFloat(16.1 * GiB);
        s.ctx_bytes = @intFromFloat(2.90 * GiB);
    } else if (avail >= 20.0) {
        s.tier = .l2_512k;
        s.ctx_tokens = 524_288;
        s.pack_bytes = @intFromFloat(12.5 * GiB);
        s.ctx_bytes = @intFromFloat(2.90 * GiB);
    } else if (avail >= gib(minRamBytes())) {
        // --lite-sized: ram_budget.lite (8 GiB) pack, half L2's context/KV. Not L2's figures.
        s.tier = .l3_lite;
        s.ctx_tokens = 262_144;
        s.pack_bytes = ram_budget.lite;
        s.ctx_bytes = @intFromFloat(1.45 * GiB);
    } else {
        pf.refuse_ram = true;
    }

    const resident: u64 = @intFromFloat(3.58 * GiB);
    const cap: u64 = @intFromFloat(2.20 * GiB);
    const floor: u64 = @intFromFloat(1.50 * GiB);
    if (pf.cuda.gpu_available and pf.cuda.vram_free_bytes > resident) {
        const spare = @min(pf.cuda.vram_free_bytes - resident, cap);
        if (spare >= floor) {
            s.expert_cache = spare;
            s.slots_per_layer = @intCast(spare / (40 * 1_442_840));
        }
    }
    pf.sizing = s;
}

/// CPU, memory and GPU facts without benchmarks or renicing.
pub fn probeBasic(io: std.Io, pf: *Result) void {
    probeHost(io, pf);
    probeCuda(&pf.cuda, false);
}

/// CPU and memory only (zn doctor asks the GPU in a child: doctor_gpu.zig).
pub fn probeHost(io: std.Io, pf: *Result) void {
    probeCpu(io, pf);
    probeMemory(io, pf);
}

/// hw_probe.c's CUDA probe (a new context), with the stuck-driver line (gpu/init_watch.zig).
pub fn probeCuda(out: *CudaProbe, bench: bool) void {
    @import("gpu/init_watch.zig").run(.cuda, zinc_probe_cuda, .{ out, bench });
}

/// The CUDA driver version code (cuDriverGetVersion, e.g. 12080), or 0 when no driver answered.
pub fn driverVersionMaybe() u32 {
    var p = std.mem.zeroes(CudaProbe);
    probeCuda(&p, false);
    return @intCast(@max(0, p.driver_version));
}

pub fn run(io: std.Io, w: *std.Io.Writer, bench: bool, json: bool) !ExitCode {
    var pf = Result{};
    const cfg = config.Config{};

    pf.nice_ok = zinc_set_high_priority(cfg.nice, &pf.actual_nice);
    probeCpu(io, &pf);
    probeMemory(io, &pf);
    zinc_probe_hugepages(&pf.hugepages);
    probeCuda(&pf.cuda, bench);
    zinc_probe_storage(&pf.storage, bench);
    sizeMachine(&pf);
    if (bench) zinc_bench_ddr(pf.sizing.threads, &pf.phys_ids, &pf.ddr_triad_gbs, &pf.ddr_read_gbs);

    if (json) try printJson(w, &pf) else try printHuman(w, &pf);
    try w.flush();
    return if (pf.refuse_ram) .refused_resource else .ok;
}

fn printJson(w: *std.Io.Writer, pf: *const Result) !void {
    try w.print(
        \\{{"model":"{s}","nice":{d},"cpu":"{s}","cores":{d},"ram_avail":{d},"swap_used":{d},"zram_mem":{d},"gpu":"{s}","vram_free":{d},"ddr_triad_gbs":{d:.2},"ddr_read_gbs":{d:.2},"pcie_h2d_gbs":{d:.2},"nvme_read_gbs":{d:.2},"madv_collapse":{},"tier":"{s}","ctx":{d},"refuse":{}}}
        \\
    , .{
        config.Model.repo_id,
        pf.actual_nice,
        pf.cpuModel(),
        pf.physical_cores,
        pf.ram_avail,
        pf.swap_used,
        pf.zram_mem,
        pf.gpuName(),
        pf.cuda.vram_free_bytes,
        pf.ddr_triad_gbs,
        pf.ddr_read_gbs,
        pf.cuda.pcie_h2d_gbs,
        pf.storage.nvme_read_gbs,
        pf.hugepages.madv_collapse_ok,
        pf.sizing.tier.label(),
        pf.sizing.ctx_tokens,
        pf.refuse_ram,
    });
}

fn printHuman(w: *std.Io.Writer, pf: *const Result) !void {
    try w.print("Model        {s}\n", .{config.Model.repo_id});
    try w.print("Priority     nice={d}{s}\n", .{ pf.actual_nice, if (pf.nice_ok) " ✓" else " (setcap cap_sys_nice=ep for -10)" });
    try w.print("CPU          {s} ({d}C/{d}T) AVX-512[F:{d} BW:{d} VNNI:{d} GFNI:{d} BF16:{d} F16C:{d}]\n", .{
        pf.cpuModel(),
        pf.physical_cores,
        pf.logical_cpus,
        @intFromBool(pf.flags.has_avx512f),
        @intFromBool(pf.flags.has_avx512bw),
        @intFromBool(pf.flags.has_avx512vnni),
        @intFromBool(pf.flags.has_gfni),
        @intFromBool(pf.flags.has_avx512bf16),
        @intFromBool(pf.flags.has_f16c),
    });
    try w.print("RAM          {d:.2} GiB total, {d:.2} used, {d:.2} avail   {s}\n", .{
        gib(pf.ram_total), gib(pf.ram_used), gib(pf.ram_avail),
        if (pf.refuse_ram) "✗" else if (gib(pf.ram_avail) < 20) "!" else "✓",
    });
    if (pf.has_zram) {
        try w.print("SWAP         {d:.2} GiB zram used ({d:.2} GiB RAM backing {d:.2} GiB)   {s}\n", .{
            gib(pf.swap_used), gib(pf.zram_mem), gib(pf.zram_orig),
            if (pf.swap_used > 256 * 1024 * 1024) "!" else "✓",
        });
    } else {
        try w.print("SWAP         {d:.2} / {d:.2} GiB   {s}\n", .{ gib(pf.swap_used), gib(pf.swap_total), if (pf.swap_used > 256 * 1024 * 1024) "!" else "✓" });
    }
    if (pf.cuda.gpu_available) {
        try w.print("GPU          {s} (sm_{d}{d}) — {d:.2} / {d:.2} GiB VRAM free\n", .{
            pf.gpuName(), pf.cuda.cc_major, pf.cuda.cc_minor, gib(pf.cuda.vram_free_bytes), gib(pf.cuda.vram_total_bytes),
        });
    }
    if (pf.ddr_triad_gbs > 0) {
        try w.print("DDR5         triad {d:.2} GB/s, read {d:.2} GB/s ({d} cores)\n", .{ pf.ddr_triad_gbs, pf.ddr_read_gbs, pf.sizing.threads });
    }
    if (pf.cuda.pcie_h2d_gbs > 0) {
        try w.print("PCIe / VRAM  H2D {d:.2} GB/s, D2D {d:.2} GB/s\n", .{ pf.cuda.pcie_h2d_gbs, pf.cuda.vram_d2d_gbs });
    }
    if (pf.storage.nvme_read_gbs > 0) {
        try w.print("NVMe         {d:.2} GB/s ({s}), {d:.1} GiB free\n", .{
            pf.storage.nvme_read_gbs, if (pf.storage.used_odirect) "O_DIRECT" else "buffered", gib(pf.storage.disk_free_bytes),
        });
    }
    try w.print("Huge pages   2 MiB THP: {s}, MADV_COLLAPSE: {s}\n\n", .{
        if (pf.hugepages.hugepage_2m_available) "yes" else "no",
        if (pf.hugepages.madv_collapse_ok) "ok" else "no",
    });

    try w.print("tier: {s}\n", .{pf.sizing.tier.label()});
    if (pf.refuse_ram) {
        try w.print("zn: refused — {d:.1} GiB available is less than the {d:.1} GiB the engine needs to run at all. Preflight sizes on available RAM, not total RAM (doctor checks total). Add RAM; --lite / a smaller --ram budget cannot go below that minimum.\n", .{ gib(pf.ram_avail), gib(minRamBytes()) });
    } else {
        try w.print("  ctx={d} ({d}-bit KV, {d:.2} GiB)  pack={d:.2} GiB  engram={d:.2} GiB  vram_cache={d:.2} GiB ({d} slots/layer)\n", .{
            pf.sizing.ctx_tokens,
            pf.sizing.kv_bits,
            gib(pf.sizing.ctx_bytes),
            gib(pf.sizing.pack_bytes),
            gib(pf.sizing.engram_cache),
            gib(pf.sizing.expert_cache),
            pf.sizing.slots_per_layer,
        });
        if (pf.sizing.tier == .l3_lite) try w.print("  below the recommendation ({d:.1} GiB available < 20 GiB available; 28 for 1M, 24 for 512K): runs; use --lite / a smaller --ram budget for best results\n", .{gib(pf.ram_avail)});
        if (pf.swap_used > 256 * 1024 * 1024) try w.print("  swap in use: model pages may be swapped out; close apps, then `sudo swapoff /dev/zram0 && sudo swapon /dev/zram0`\n", .{});
    }
}

test "preflight sizing: l3_lite is smaller than l2 and keyed on available RAM" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    // > minimum (~3.3 GiB) but < 20 GiB available: must get the lite figures, not L2's.
    var pf: Result = .{ .ram_avail = 8 * GiB, .ram_total = 32 * GiB, .physical_cores = 8 };
    sizeMachine(&pf);
    try t.expect(!pf.refuse_ram);
    try t.expectEqual(Tier.l3_lite, pf.sizing.tier);
    try t.expectEqual(@as(u32, 262_144), pf.sizing.ctx_tokens);
    try t.expectEqual(ram_budget.lite, pf.sizing.pack_bytes);
    try t.expect(pf.sizing.pack_bytes < @as(u64, 12 * GiB));
    try t.expect(pf.sizing.ctx_bytes < @as(u64, 2 * GiB));
    try t.expectEqualStrings("L3 (--lite: 256K ctx, 4-bit KV, 8 GiB pack)", pf.sizing.tier.label());
    // Same total RAM, but below the engine minimum available: refused (avail, not total).
    var poor: Result = .{ .ram_avail = 1 * GiB, .ram_total = 32 * GiB, .physical_cores = 8 };
    sizeMachine(&poor);
    try t.expect(poor.refuse_ram);
    // Human wording names available RAM and distinguishes it from doctor's total.
    var buf: [8192]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try printHuman(&w, &pf);
    try t.expect(std.mem.indexOf(u8, buf[0..w.end], "8.0 GiB available < 20 GiB available") != null);
    var buf2: [8192]u8 = undefined;
    var w2: std.Io.Writer = .fixed(&buf2);
    try printHuman(&w2, &poor);
    try t.expect(std.mem.indexOf(u8, buf2[0..w2.end], "available is less than") != null);
    try t.expect(std.mem.indexOf(u8, buf2[0..w2.end], "not total RAM (doctor checks total)") != null);
}
