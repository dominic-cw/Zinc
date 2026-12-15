//! `zn doctor [--model DIR] [--experts FILE] [--deep]`: checks the machine and the files,
//! says how to fix each problem, exits 2 when something blocks running.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const builtin = @import("builtin");
const chk = @import("doctor_check.zig");
const fsinfo = @import("fsinfo.zig");
const preflight = @import("../preflight.zig");
const config = @import("../config.zig");
const wizard = @import("wizard.zig");
const setup = @import("setup.zig");
const pull = @import("pull.zig");
const load = @import("load.zig");
const mount = @import("../zir/mount.zig");
const engine = @import("../engine/model.zig");
const ecfg = @import("../engine/config.zig");
const bpx = @import("../engine/bpx.zig");
const sandbox = @import("../tools/sandbox.zig");
const dg = @import("doctor_gpu.zig");
const monoNs = @import("../sys/os.zig").monoNs;
const watch = @import("../gpu/init_watch.zig");

const GiB = 1 << 30;
const mac = @import("../sys/os.zig").darwin;

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / GiB;
}

const Report = struct {
    out: *std.Io.Writer,
    color: bool,
    blocks: usize = 0,
    warns: usize = 0,

    pub fn line(r: *Report, lv: chk.Level, what: []const u8, comptime fmt: []const u8, args: anytype) !void {
        switch (lv) {
            .block => r.blocks += 1,
            .warn => r.warns += 1,
            else => {},
        }
        const tags = [_][2][]const u8{ .{ "\x1b[32m", " ok " }, .{ "\x1b[2m", " -- " }, .{ "\x1b[33m", "warn" }, .{ "\x1b[31m", "FAIL" } };
        const t = tags[@backingInt(lv)];
        if (r.color) try r.out.print("{s}{s}\x1b[0m", .{ t[0], t[1] }) else try r.out.writeAll(t[1]);
        try r.out.print(" {s: <12} " ++ fmt ++ "\n", .{what} ++ args);
    }
    pub fn fix(r: *Report, comptime fmt: []const u8, args: anytype) !void {
        try r.out.print("                  " ++ fmt ++ "\n", args);
    }
    fn section(r: *Report, name: []const u8) !void {
        if (r.color) try r.out.print("\n\x1b[1;36m{s}\x1b[0m\n", .{name}) else try r.out.print("\n{s}\n", .{name});
    }
};

const readAll = fsinfo.readAll;

fn size(io: std.Io, path: []const u8) ?u64 {
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return null;
    return st.size;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, a: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const data = try std.fmt.allocPrint(a, "{s}/{s}", .{ home, config.dataDirName(io, home) });
    const p = try setup.Paths.init(a, data);
    var model_dir = p.model;
    var experts = p.experts;
    var deep = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--deep")) deep = true else if (i + 1 < args.len and std.mem.eql(u8, args[i], "--model")) {
            i += 1;
            model_dir = args[i];
        } else if (i + 1 < args.len and std.mem.eql(u8, args[i], "--experts")) {
            i += 1;
            experts = args[i];
        } else {
            return @import("cli_io.zig").badFlag(out, "doctor", args[i], "usage: zn doctor [--model DIR] [--experts FILE] [--deep]\n  --deep also loads the model to check the experts file was made from it\n");
        }
    }
    var r: Report = .{ .out = out, .color = libc.isatty(1) != 0 };
    var pf: preflight.Result = .{};
    // the drivers answer in children (doctor_gpu.zig): a stuck one cannot hang the report
    const t0 = monoNs();
    var cu_p: dg.Pending = if (mac) .{} else .start(io, a, .cuda);
    preflight.probeHost(io, &pf);

    try r.section("Machine");
    if (mac) try @import("doctor_mac.zig").machine(&r) else {
        try cpu(io, a, &r, &pf);
        try memory(&r, &pf);
        const meminfo = readAll(io, a, "/proc/meminfo", 1 << 16) orelse "";
        try @import("doctor_resid.zig").check(&r, meminfo, userName(), if (meminfo.len == 0) pf.ram_avail << 10 else null);
        try out.flush();
        const cu = cu_p.wait(dg.deadlineFrom(t0), watch.limitS());
        // Vulkan after CUDA's context is gone, as before: neither sees the other's VRAM
        var vk_p: dg.Pending = .start(io, a, .vulkan);
        try gpu(io, a, &r, &pf, cu, vk_p.wait(dg.deadlineFrom(monoNs()), watch.limitS()));
    }

    try r.section("Storage");
    try storage(io, a, &r, data, p.model, pf.ram_total);

    try r.section("Files");
    try files(io, gpa, a, &r, model_dir, experts, p, deep);

    try r.section("Config");
    try savedConfig(io, a, &r, home, data);
    try vramKnobs(&r, wizard.loadDeviceConfig(io, home), readAll(io, a, try std.fmt.allocPrint(a, "{s}/serve.env", .{data}), 1 << 16) orelse "");
    try portCheck(io, a, &r);
    try r.section("Tools");
    if (mac) {
        try r.line(.info, "run_code", "the code tool is off on macOS: its sandbox is bubblewrap, which is Linux only", .{});
    } else if (sandbox.check(a, io)) |why| {
        try r.line(.warn, "run_code", "{s}: the code tool is off", .{why});
        if (@import("builtin").os.tag == .windows)
            try r.fix("run_code has no sandbox on Windows yet; the other tools work", .{})
        else
            try r.fix("install bubblewrap (pacman -S bubblewrap, apt install bubblewrap) and allow user namespaces", .{});
    } else try r.line(.ok, "run_code", "bubblewrap sandbox works (no network, workspace only)", .{});

    try out.print("\n{d} blocking, {d} warnings\n", .{ r.blocks, r.warns });
    if (r.blocks > 0) try out.writeAll(if (mac) "Fix the FAIL lines first; on a Mac the model comes from a Linux box (docs/32 §6).\n" else "Fix the FAIL lines first; `zn setup` does the downloads and the experts file.\n");
    try out.flush();
    return if (r.blocks > 0) @backingInt(config.ExitCode.refused_resource) else 0;
}

fn cpu(io: std.Io, a: std.mem.Allocator, r: *Report, pf: *const preflight.Result) !void {
    const info = readAll(io, a, "/proc/cpuinfo", 4 << 20) orelse "";
    var buf: [256]u8 = undefined;
    try r.line(.info, "CPU", "{s}, {d} cores / {d} threads", .{ pf.cpuModel(), pf.physical_cores, pf.logical_cpus });
    if (builtin.cpu.arch != .x86_64) { // ARM Linux: the kernel table picked at run time
        const k = @import("../cpu/kern.zig").active();
        return r.line(if (k.isa == .scalar or k.isa == .neon) .warn else .ok, "kernels", "expert kernels: {s}", .{@tagName(k.isa)});
    }
    const v = cpuVerdict(&buf, info, pf.flags, builtin.cpu.features);
    if (v.missing.len > 0) {
        try r.line(.block, "build", "this zn assumes CPU features this CPU lacks: {s}", .{v.missing});
        try r.fix("it may stop with an illegal instruction; build from source (install.sh does) or use the x86_64_v3 release", .{});
    }
    const x = std.Target.x86;
    const built = comptime x.featureSetHas(builtin.cpu.features, .avx512vnni) and x.featureSetHas(builtin.cpu.features, .gfni) and x.featureSetHas(builtin.cpu.features, .avx512bw);
    if (v.noInfo) try r.line(.info, "build", "other build features not checked: no /proc/cpuinfo", .{});
    if (v.have and built) {
        try r.line(.ok, "kernels", "AVX-512 with VNNI and GFNI: the expert kernels run at full speed", .{});
    } else if (v.have) {
        try r.line(.warn, "kernels", "the CPU has AVX-512 VNNI and GFNI but this build does not use them", .{});
        try r.fix("rebuild: zig build -Dcpu=native --release=fast, or install the avx512 release", .{});
    } else if (!v.noInfo and chk.hasFlag(info, "avx2") and chk.hasFlag(info, "f16c")) {
        try r.line(.info, "kernels", "AVX2 + F16C (no AVX-512): the AVX2 expert kernels are the default here; expect them slower than AVX-512, and DRAM-bound decode closer than the gap suggests", .{});
        try r.fix("ZINC_ISA=avx2 forces these kernels on any x86-64 v3 CPU (already the default on this one)", .{});
    } else {
        try r.line(.warn, "kernels", "no AVX2 + F16C: the experts run on the scalar kernels, much slower", .{});
    }
}

pub const CpuVerdict = struct { missing: []const u8, have: bool, noInfo: bool };

/// The build verdict from cpuinfo text, or (empty text: Windows) from the
/// cpuid flags preflight probed: only the features the flags cover can block.
pub fn cpuVerdict(buf: []u8, info: []const u8, flags: preflight.CpuFlags, built: std.Target.Cpu.Feature.Set) CpuVerdict {
    if (info.len == 0) {
        const cov = [_]struct { std.Target.x86.Feature, []const u8, bool }{
            .{ .avx512f, "avx512f", flags.has_avx512f },
            .{ .avx512bw, "avx512bw", flags.has_avx512bw },
            .{ .avx512vnni, "avx512_vnni", flags.has_avx512vnni },
            .{ .avx512vbmi2, "avx512_vbmi2", flags.has_avx512vbmi2 },
            .{ .avx512bf16, "avx512_bf16", flags.has_avx512bf16 },
            .{ .gfni, "gfni", flags.has_gfni },
            .{ .f16c, "f16c", flags.has_f16c },
        };
        var w: std.Io.Writer = .fixed(buf);
        for (cov) |c| if (std.Target.x86.featureSetHas(built, c[0]) and !c[2]) w.print("{s} ", .{c[1]}) catch break;
        return .{ .missing = std.mem.trimEnd(u8, w.buffered(), " "), .have = flags.has_avx512f and flags.has_avx512bw and flags.has_avx512vnni and flags.has_gfni and flags.has_f16c, .noInfo = true };
    }
    var have = true;
    for (chk.kernel_flags) |f| have = have and chk.hasFlag(info, f);
    return .{ .missing = chk.missingFeatures(buf, built, info), .have = have, .noInfo = false };
}

fn memory(r: *Report, pf: *const preflight.Result) !void {
    const total = gib(pf.ram_total);
    const avail = gib(pf.ram_avail);
    if (total < 14) {
        try r.line(.block, "RAM", "{d:.1} GiB total: the experts alone take 13 GiB; 16 GiB runs in --lite (hottest experts resident, the rest stream from disk)", .{total});
    } else if (total < 20) {
        const budget = @import("../engine/ram_budget.zig").autoLite(pf.ram_total) orelse @import("../engine/ram_budget.zig").auto_lite_budget;
        try r.line(.warn, "RAM", "{d:.1} GiB total, {d:.1} GiB available: zn keeps a {d:.0} GiB RAM budget by itself (the hottest experts in RAM, the rest read from disk); nothing to pass", .{ total, avail, gib(budget) });
        try r.fix("close heavy apps for more free RAM; `zn plan` shows the split. Skip --lite here: its 8 GiB budget leaves an agent little room for context", .{});
    } else try r.line(if (avail < 16) .warn else .ok, "RAM", "{d:.1} GiB total, {d:.1} GiB available{s}", .{ total, avail, if (avail < 16) " (close heavy apps: 16+ GiB free runs best)" else "" });
    if (pf.swap_used > 1 << 30) try r.line(.warn, "swap", "{d:.1} GiB in use: model pages may be swapped out", .{gib(pf.swap_used)});
}

fn gpu(io: std.Io, a: std.mem.Allocator, r: *Report, pf: *preflight.Result, cu: dg.Answer, vk: dg.Answer) !void {
    if (cu == .ok) pf.cuda = cu.ok.cuda;
    if (cu == .timeout) try stuck(r, true, cu.timeout, true);
    if (vk == .timeout) try stuck(r, false, vk.timeout, cu != .timeout);
    if (cu == .failed or vk == .failed) try r.line(.warn, "GPU", "a {s} probe ended without an answer (did the driver crash it?)", .{if (cu == .failed) "CUDA" else "Vulkan"});
    var vb: [16]u8 = undefined;
    const drv = chk.cudaVersion(&vb, pf.cuda.driver_version);
    const vk_on = try vulkan(r, if (vk == .ok) &vk.ok else null, pf.cuda.gpu_available or cu == .timeout);
    if (cu == .timeout) return; // no nvidia-smi below: it can hang on the same driver
    if (!pf.cuda.gpu_available) {
        if (vk_on or vk == .timeout) return;
        try r.line(.warn, "GPU", "no CUDA or Vulkan GPU found (driver {s}): the whole model runs on the CPU, much slower", .{drv});
        try r.fix("an NVIDIA GPU with compute 6.1+ and its driver ({s}), or an AMD or Intel GPU with a Vulkan 1.2 driver, speeds up decode and prefill", .{if (@import("builtin").os.tag == .windows) "nvcuda.dll" else "libcuda.so.1"});
        return;
    }
    const cc = pf.cuda.cc_major * 10 + pf.cuda.cc_minor;
    const k = chk.gpuKernels(cc, pf.cuda.driver_version);
    try r.line(if (k == .none) .warn else .ok, "GPU", "{s} (sm_{d}), {d:.1} of {d:.1} GiB VRAM free, CUDA driver {s}{s}", .{
        pf.gpuName(), cc, gib(pf.cuda.vram_free_bytes), gib(pf.cuda.vram_total_bytes), drv,
        switch (k) {
            .none => " (compute 6.1+ and CUDA 10.1+ needed)",
            .sm61 => if (cc >= 75) " (sm_61 kernels: the driver predates CUDA 13.5; vision without tensor cores)" else " (sm_61 kernels; vision without tensor cores)",
            .sm75 => "",
        },
    });
    if (k != .none and pf.cuda.vram_free_bytes < 3 * GiB) try r.line(.warn, "VRAM", "under 3 GiB free: the int8 trunk needs 2.25 GiB; close GPU apps", .{});
    // every CUDA card: capability and whether zn can use it (auto --gpu picks
    // the capable one with most VRAM; an explicit --gpu N pins its card)
    if (pf.cuda.dev_count > 1) {
        var j: c_int = 1;
        while (j < pf.cuda.dev_count and j < 16) : (j += 1) {
            const d = &pf.cuda.devs[@intCast(j)];
            const dcc = d.cc_major * 10 + d.cc_minor;
            const dk = chk.gpuKernels(dcc, pf.cuda.driver_version);
            const nm = std.mem.sliceTo(&d.name, 0);
            try r.line(if (dk == .none) .warn else .info, "GPU", "card {d}: {s} (sm_{d}), {d:.1} of {d:.1} GiB VRAM free: {s}", .{ j, nm, dcc, gib(d.vram_free_bytes), gib(d.vram_total_bytes), if (dk == .none) "zn cannot use it (need compute 6.1+)" else "zn can use it" });
        }
        // say which one auto would pick, when it cannot be ordinal 0
        var pick: ?c_int = null;
        var best_total: u64 = 0;
        var best_free: u64 = 0;
        var m: c_int = 0;
        while (m < pf.cuda.dev_count and m < 16) : (m += 1) {
            const d = &pf.cuda.devs[@intCast(m)];
            if (chk.gpuKernels(d.cc_major * 10 + d.cc_minor, pf.cuda.driver_version) == .none) continue;
            if (pick == null or d.vram_total_bytes > best_total or (d.vram_total_bytes == best_total and d.vram_free_bytes > best_free)) {
                pick = m;
                best_total = d.vram_total_bytes;
                best_free = d.vram_free_bytes;
            }
        }
        if (pick) |pk| {
            if (pk != 0) try r.line(.info, "GPU", "auto --gpu picks card {d} (most VRAM of the capable cards)", .{pk});
        } else try r.line(.warn, "GPU", "no CUDA card zn can use (need compute 6.1+): --gpu falls back to the CPU", .{});
    }
    // who else holds VRAM (the owner's startup: Discord's GPU process had ~1.1 GiB and
    // the expert cache planned 0 slots): name them, with a tip
    {
        const vu = @import("vram_users.zig");
        const users = vu.topUsers(io, a, 3);
        for (users) |u| {
            const nm = if (u.name.len > 0) u.name else "?";
            try r.line(.warn, "VRAM", "{s} (pid {d}) holds {d} MiB of VRAM", .{ nm, u.pid, u.mib });
        }
        if (vu.tip(users)) |t| try r.fix("{s}", .{t});
    }
}

/// A driver that did not answer a new context within the limit: FAIL, and what to do.
fn stuck(r: *Report, cuda: bool, s: u32, hints: bool) !void {
    try r.line(.block, if (cuda) "GPU" else "Vulkan", "the driver did not answer within {d} s (a new {s} is blocked)", .{ s, if (cuda) "CUDA context" else "Vulkan device" });
    if (!hints) return;
    if (cuda and builtin.os.tag == .linux) {
        try r.fix("on Linux usually a stuck nvidia_uvm: GPU programs already running keep working, new ones wait", .{});
        try r.fix("stop the programs using the GPU, then: sudo modprobe -r nvidia_uvm && sudo modprobe nvidia_uvm (or reboot)", .{});
    } else try r.fix("restart the GPU driver or reboot", .{});
    try r.fix("meanwhile --gpu off runs zn on the CPU", .{});
}

/// The first Vulkan GPU, as the Vulkan backend saw it (doctor_gpu.zig); false if none.
fn vulkan(r: *Report, p: ?*const dg.Probe, cuda: bool) !bool {
    const v = p orelse return false;
    if (!v.vk and v.vk_count == 0) return false;
    const used = if (std.c.getenv("ZINC_GPU")) |e| std.mem.eql(u8, std.mem.span(e), "vulkan") else !cuda;
    if (v.vk) {
        try r.line(.ok, "Vulkan", "{s}; {d:.1} of {d:.1} GiB free{s}", .{ std.mem.sliceTo(&v.vk_desc, 0), gib(v.vk_free), gib(v.vk_total), if (used) " (in use)" else " (ZINC_GPU=vulkan uses it)" });
        if (v.vk_info and !v.vk_int8) try r.line(.warn, "Vulkan", "no int8 dot product: the int8 kernels take the slower path", .{});
    }
    // every Vulkan device: type, VRAM, whether zn can use it
    if (v.vk_count > 1) {
        const kinds = [_][]const u8{ "discrete", "integrated", "other" };
        var j: c_int = 0;
        while (j < v.vk_count and j < 16) : (j += 1) {
            const d = &v.vk_devs[@intCast(j)];
            const nm = std.mem.sliceTo(&d.name, 0);
            const kind = kinds[@intCast(@min(@max(d.rank, 0), 2))];
            try r.line(if (d.usable) .info else .warn, "Vulkan", "device {d}: {s} ({s}, Vulkan {d}.{d}), {d:.1} of {d:.1} GiB VRAM free: {s}", .{ j, nm, kind, d.cc_major, d.cc_minor, gib(d.vram_free), gib(d.vram_total), if (d.usable) "zn can use it" else "zn cannot use it (need Vulkan 1.2+)" });
        }
    }
    return v.vk;
}

fn storage(io: std.Io, a: std.mem.Allocator, r: *Report, data: []const u8, raw: []const u8, ram_total: u64) !void {
    _ = ram_total; // the package need no longer varies with RAM (D3: always default)

    const models = std.fs.path.dirname(raw) orelse raw; // +m here covers raw/, experts and MTP
    const at = fsinfo.existing(raw);
    const st = fsinfo.stat(at) orelse {
        try r.line(.warn, "disk", "cannot stat {s}", .{at});
        return;
    };
    const fs = chk.fsName(st.magic);
    const none = size(io, try std.fmt.allocPrint(a, "{s}/config.json", .{raw})) == null;
    const official = @import("zir_pull.zig").official_repo;
    const pkg_here = mount.isPackage(io, raw);
    // what `zn pull` would fetch here: default (q8g32 PLE, ~42 GiB). Lite is opt-in
    // only (owner D3, pending a real-model KL measurement): never picked automatically,
    // so a small box gets default or nothing, never lite by itself.
    const pkg_need: u64 = 42 * GiB;
    const need: u64 = if (pkg_here or !none) 0 else if (official.len > 0) pkg_need else if (mac) 30 * GiB else 125 * GiB;
    try r.line(if (st.free < need) .block else .ok, "disk", "{s}: {s}, {d:.0} GiB free{s}", .{ data, fs, gib(st.free), if (st.free < need) (if (pkg_here) "" else if (official.len > 0) " (a ZIR package needs ~42 GiB; lite (~29 GiB) only with --variant lite)" else if (mac) " (a ZIR package needs ~25-30 GiB)" else " (the checkpoint and experts need ~120 GiB; or `zn pull` for a ZIR package, lite only with --variant lite)") else "" });
    if (st.magic != fsinfo.btrfs_magic) return;
    const mi = readAll(io, a, "/proc/self/mountinfo", 1 << 20) orelse return;
    const m = chk.mountFor(mi, at) orelse return;
    const c = chk.compression(m) orelse return;
    // an existing raw/ does not inherit +m from models/: both need it
    const nocomp = for ([_][]const u8{ models, raw }) |d| {
        const f = fsinfo.flags(d) orelse continue;
        if (!f.nocomp) break false;
    } else true;
    if (nocomp and !c.force) {
        try r.line(.ok, "compression", "btrfs compress={s}, but {s} has +m (no compression)", .{ c.algo, models });
        return;
    }
    try r.line(.warn, "compression", "btrfs {s}={s} on {s}: compressed model files make PLE row reads slow", .{ if (c.force) "compress-force" else "compress", c.algo, m.point });
    if (c.force) try r.fix("compress-force ignores chattr +m: keep the models on a subvolume or disk mounted without it", .{});
    try r.fix("before downloading:  mkdir -p {s} && chattr +m {s}   (zn setup does this)", .{ models, models });
    try r.fix("files already there stay compressed: copy each to a new name inside the dir and move it back", .{});
}

fn files(io: std.Io, gpa: std.mem.Allocator, a: std.mem.Allocator, r: *Report, dir: []const u8, experts: []const u8, p: setup.Paths, deep: bool) !void {
    const pkg = mount.isPackage(io, dir);
    var layout: ?bpx.Layout = null;
    if (pkg) {
        try r.line(.info, "model", "{s}: ZIR package (check it with `zn zir verify`)", .{dir});
    } else {
        const cfg_raw = readAll(io, a, try std.fmt.allocPrint(a, "{s}/config.json", .{dir}), 1 << 20);
        const idx = readAll(io, a, try std.fmt.allocPrint(a, "{s}/model.safetensors.index.json", .{dir}), 64 << 20);
        const single = size(io, try std.fmt.allocPrint(a, "{s}/model.safetensors", .{dir})) != null;
        if ((cfg_raw == null or (idx == null and !single)) and mac) {
            try r.line(.block, "model", "none in {s}: a Mac runs a ZIR package (~25-30 GiB), not the 104 GiB checkpoint", .{dir});
            try r.fix("build it on a Linux box (docs/32 §6), copy it here, then zn doctor --model DIR", .{});
            return;
        } else if (cfg_raw == null or (idx == null and !single)) {
            try r.line(.block, "checkpoint", "not downloaded in {s} (~104 GiB)", .{dir});
            try r.fix("zn pull   (ready-made ZIR package, ~29-42 GiB; no checkpoint or quant run)", .{});
            try r.fix("zn setup   (or: zn pull --run for the raw checkpoint)", .{});
        } else {
            const one: []const []const u8 = &.{"model.safetensors"};
            const shards: []const []const u8 = if (idx) |x| pull.parseShardIndex(a, x) catch &.{} else one;
            var bad: usize = 0;
            var bytes: u64 = 0;
            for (shards) |s| {
                const sp = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, s });
                bytes += size(io, sp) orelse 0;
                if (!pull.shardComplete(io, a, sp)) bad += 1;
            }
            if (bad > 0 or shards.len == 0) {
                try r.line(.block, "checkpoint", "{d} of {d} shards missing or incomplete in {s}", .{ bad, shards.len, dir });
                try r.fix("zn pull   (ready-made ZIR package, ~29-42 GiB)", .{});
                try r.fix("zn pull --run   (resumes; complete shards are kept)", .{});
            } else try r.line(.ok, "checkpoint", "{d} shards, {d:.1} GiB, all complete ({s})", .{ shards.len, gib(bytes), dir });
            if (ecfg.Config.parse(a, cfg_raw.?)) |c| {
                layout = .{ .layers = c.numLayers(), .experts = c.num_experts, .hidden = c.hidden_size, .inter = c.moe_inter };
            } else |e| try r.line(.block, "config.json", "unreadable: {s}", .{@errorName(e)});
        }
    }
    try expertsFile(io, gpa, a, r, dir, experts, layout, deep);
    if (size(io, p.mtp)) |n| {
        try r.line(.ok, "MTP head", "{s}, {d:.2} GiB (use with --mtp)", .{ p.mtp, gib(n) });
    } else try r.line(.info, "MTP head", "not downloaded (optional, 1.7 GB: zn pull --mtp)", .{});
}

fn expertsFile(io: std.Io, gpa: std.mem.Allocator, a: std.mem.Allocator, r: *Report, dir: []const u8, path: []const u8, layout: ?bpx.Layout, deep: bool) !void {
    const n = size(io, path) orelse {
        try r.line(.warn, "experts", "{s} not built: the BF16 experts (60 GB) are read from disk, very slow", .{path});
        try r.fix("zn setup   (builds it with GPTQ, ~15 min)", .{});
        return;
    };
    var head: [4096]u8 = undefined;
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return r.line(.block, "experts", "cannot open {s}", .{path});
    defer f.close(io);
    const got = f.readPositionalAll(io, &head, 0) catch 0;
    const l = layout orelse {
        try r.line(.info, "experts", "{s}, {d:.2} GiB (no checkpoint config to check it against)", .{ path, gib(n) });
        return;
    };
    const v = chk.checkExperts(head[0..got], n, l);
    const why: []const u8 = switch (v) {
        .bitplane => |b| if (b.rotated) "bitplane 3/4-bit, rotated" else "bitplane 3/4-bit",
        .qmat => "older qmat format (loads; remove it and run `zn setup` for the faster bitplane file)",
        .not_experts => "not a zinc experts file",
        .newer => "made by a newer zn: update zn",
        .wrong_shape => "made for a different model shape: rebuild it (zn setup)",
        .truncated => "shorter than its layout: rebuild it (zn setup)",
    };
    try r.line(v.level(), "experts", "{s}, {d:.2} GiB: {s}", .{ path, gib(n), why });
    if (v.level() == .block or !deep) return;
    var ckpt: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, a, dir, &ckpt, r.out) catch return r.line(.block, "fingerprint", "cannot load the model to compare", .{});
    defer ckpt.deinit();
    defer model.deinit();
    const want = engine.xfile.fingerprint(&model);
    if (chk.headerFingerprint(head[0..got]) == want) {
        try r.line(.ok, "fingerprint", "{x:0>16}: made from these weights", .{want});
    } else {
        try r.line(.block, "fingerprint", "made from other weights than {s}: rebuild it (zn setup)", .{dir});
    }
}

/// Item 5: another program (not our server) on the port is reported, not
/// ok. Our own server on the port is ok; anything else on it is a warn.
fn portLevel(who: []const u8, ours: bool) chk.Level {
    _ = who;
    return if (ours) .ok else .warn;
}

fn portCheck(io: std.Io, a: std.mem.Allocator, r: *Report) !void {
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const port = @import("running.zig").servePort(io, a, home);
    const fr = @import("friendly.zig");
    if (fr.portOwner(a, port)) |who| {
        const ours = @import("running.zig").probe(a, port) != null;
        const lv = portLevel(who, ours);
        try r.line(lv, "port", "{d} is in use by {s}{s}", .{ port, who, if (ours) " (zn serve)" else " (another program, not zn serve)" });
        if (ours) {
            try r.fix("`zn status` talks to it; `zn stop` stops ours, or serve on --port {d}", .{@import("../server/http.zig").suggestPort(port)});
        } else {
            try r.fix("stop it, or serve on --port {d}", .{@import("../server/http.zig").suggestPort(port)});
        }
    } else {
        try r.line(.info, "port", "{d} is free (no server listening)", .{port});
        try r.fix("start one with `zn serve --model <checkpoint dir>` (or `zn chat`)", .{});
    }
}

fn savedConfig(io: std.Io, a: std.mem.Allocator, r: *Report, home: []const u8, data: []const u8) !void {
    const path = try std.fmt.allocPrint(a, "{s}/config.json", .{data});
    if (size(io, path) == null) return r.line(.info, "config", "none yet (zn setup writes {s})", .{path});
    const c = wizard.loadDeviceConfig(io, home);
    if (c.version == 0 and c.mode == .auto) return r.line(.warn, "config", "{s} unreadable or from a newer zn: run zn setup", .{path});
    try r.line(.ok, "config", "{s}: devices {t}{s}, context {d}, ASCII input {s}", .{
        path, c.mode, if (c.n_ordinals == 0) "" else " (chosen GPUs)", c.ctx, if (c.ascii_only) "on" else "off",
    });
}

/// A shared card's VRAM knobs as serve would take them without flags: serve.env (zn
/// service's environment), else this shell's ZINC_*, else config.json.
fn vramKnobs(r: *Report, c: wizard.SavedConfig, env_file: []const u8) !void {
    const vk = @import("vram_knobs.zig");
    const k = vk.resolve(vk.fromEnvFile(env_file), c);
    if (!k.any()) return;
    var buf: [192]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try vk.describe(k, &w);
    try r.line(.info, "VRAM", "{s} (serve.env, ZINC_* or config.json; serve's flags override)", .{w.buffered()});
}

test "doctor names the shared-card VRAM knobs when set" {
    if (std.c.getenv("ZINC_VRAM_KEEP_MB") != null or std.c.getenv("ZINC_XCACHE_MAX_MB") != null) return error.SkipZigTest;
    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var r: Report = .{ .out = &w, .color = false };
    try vramKnobs(&r, .{}, "");
    try std.testing.expectEqual(@as(usize, 0), w.buffered().len);
    try vramKnobs(&r, .{ .expert_cache_max_mib = 1024 }, "ZINC_VRAM_KEEP_MB=3072\n");
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "experts at most 1024 MiB of VRAM, 3072 MiB of VRAM kept free for other programs") != null);
}

test {
    _ = chk;
    _ = fsinfo;
    _ = dg;
    _ = @import("doctor_resid.zig");
}

test "a GPU driver that never answers: a FAIL line with the fix, no nvidia-smi" {
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var r: Report = .{ .out = &w, .color = false };
    var pf: preflight.Result = .{};
    try gpu(std.testing.io, std.testing.allocator, &r, &pf, .{ .timeout = 15 }, .{ .ok = .{} });
    try std.testing.expectEqual(@as(usize, 1), r.blocks);
    const s = w.buffered();
    try std.testing.expect(std.mem.indexOf(u8, s, "FAIL GPU          the driver did not answer within 15 s (a new CUDA context is blocked)") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "--gpu off") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "no CUDA or Vulkan GPU found") == null);
    // a stuck Vulkan beside a working (absent) CUDA: its own FAIL, nothing claims "no GPU"
    var w2: std.Io.Writer = .fixed(&buf);
    var r2: Report = .{ .out = &w2, .color = false };
    try gpu(std.testing.io, std.testing.allocator, &r2, &pf, .{ .ok = .{} }, .{ .timeout = 3 });
    try std.testing.expectEqual(@as(usize, 1), r2.blocks);
    try std.testing.expect(std.mem.indexOf(u8, w2.buffered(), "FAIL Vulkan       the driver did not answer within 3 s (a new Vulkan device is blocked)") != null);
    try std.testing.expect(std.mem.indexOf(u8, w2.buffered(), "no CUDA or Vulkan GPU found") == null);
}

test "item 5: another program on the port is not ok" {
    try std.testing.expectEqual(chk.Level.warn, portLevel("pid 1 (python3)", false));
    try std.testing.expectEqual(chk.Level.ok, portLevel("pid 1 (zn)", true));
}

test "doctor: no /proc/cpuinfo uses cpuid flags for the block check and kernels" {
    const x = std.Target.x86;
    const set = x.featureSet(&.{ .avx512f, .avx512bw, .avx512vnni, .avx512vbmi2, .avx512bf16, .gfni, .f16c });
    const all = preflight.CpuFlags{ .has_avx512f = true, .has_avx512bw = true, .has_avx512vnni = true, .has_avx512vbmi2 = true, .has_avx512bf16 = true, .has_gfni = true, .has_f16c = true };
    var buf: [256]u8 = undefined;
    const ok = cpuVerdict(&buf, "", all, set);
    try std.testing.expectEqualStrings("", ok.missing);
    try std.testing.expect(ok.have);
    try std.testing.expect(ok.noInfo);
    var nof = all;
    nof.has_avx512f = false;
    var buf2: [256]u8 = undefined;
    const bad = cpuVerdict(&buf2, "", nof, set);
    try std.testing.expect(std.mem.indexOf(u8, bad.missing, "avx512f") != null);
    var buf3: [256]u8 = undefined;
    const v = cpuVerdict(&buf3, "flags : avx2 f16c\n", all, set);
    try std.testing.expect(!v.noInfo);
    try std.testing.expect(std.mem.indexOf(u8, v.missing, "avx512f") != null);
    try std.testing.expect(!v.have);
}

test "audit-ram: a 16 GB box (MemTotal ~15.5 GiB) is not blocked" {
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var r: Report = .{ .out = &w, .color = false };
    const pf: preflight.Result = .{ .ram_total = @intFromFloat(15.5 * GiB), .ram_avail = 8 * GiB, .swap_used = 0 };
    try memory(&r, &pf);
    try std.testing.expectEqual(@as(usize, 0), r.blocks);
}

/// The login name: USER, else the password entry of our uid.
fn userName() []const u8 {
    if (libc.getenv("USER")) |u| return std.mem.span(u);
    if (@import("builtin").os.tag == .windows) return std.mem.span(libc.getenv("USERNAME") orelse return "you");
    const pw = libc.getpwuid(libc.getuid()) orelse return "you";
    return std.mem.span(pw.name orelse return "you");
}
