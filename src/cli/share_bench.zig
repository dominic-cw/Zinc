//! `zn bench --share`: a short fixed benchmark on the installed model, printed as
//! one Markdown block on stdout (progress goes to stderr). Reuses the `zn gen` /
//! `zn bench model` load path and `Session.generateStream` (greedy, temperature 0,
//! raw frozen prompts: no chat template, so no thinking); no new decode path.
const std = @import("std");
const builtin = @import("builtin");
const libc = @import("../sys/pc.zig").c;
const config = @import("../config.zig");
const engine = @import("../engine/model.zig");
const hal = @import("../gpu/hal.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const gen = @import("gen.zig");
const env = @import("perf_env.zig");
const suite = @import("perf_suite.zig");
const dcheck = @import("doctor_check.zig");
const mount = @import("../zir/mount.zig");

const usage =
    \\usage: zn bench --share [--model DIR] [--gpu auto|off|N] [--experts FILE|none]
    \\         [--threads N] [--spec N|--spec 0] [--mtp FILE] [--dry]
    \\  Runs the fixed share suite (512- and 4K-token prefill, 256-token greedy decode
    \\  with --spec 0 and with the default speculation, first-token latency; median of
    \\  3 each) on the installed model and prints ONE Markdown table to stdout.
    \\  Progress and load messages go to stderr. --dry: the tiny test model, CPU only.
    \\
;

const prefill_tokens_small: usize = 512;
const prefill_tokens_big: usize = 4096;
const decode_tokens: usize = 256;
const repeats: usize = 3;

pub const System = struct {
    gpu: []const u8 = "unknown",
    cpu: []const u8 = "unknown",
    isa: []const u8 = "unknown",
    os: []const u8 = "unknown",
    ram_gib: f64 = 0,
    cores_phys: u32 = 0,
    cores_log: u32 = 0,
};

pub const Result = struct {
    gpu: []const u8,
    cpu: []const u8,
    isa: []const u8,
    os: []const u8,
    ram_gib: f64,
    cores_phys: u32,
    cores_log: u32,
    commit: []const u8,
    model: []const u8,
    experts: []const u8,
    cache_mb: u64,
    slots_per_layer: usize,
    resident_layers: usize,
    prefill_small_tps: f64,
    prefill_small_tokens: usize,
    prefill_big_tps: f64,
    prefill_big_tokens: usize,
    decode_plain_tps: f64,
    decode_default_tps: f64,
    decode_tokens: usize,
    ttft_s: f64,
};

fn esc(a: std.mem.Allocator, s: []const u8) []const u8 {
    const out = a.alloc(u8, s.len) catch return s;
    for (out, s) |*d, c| d.* = switch (c) {
        '|', '\n', '\r' => ' ',
        else => c,
    };
    return out;
}

/// The one Markdown block a tester pastes. Pure: fixed struct in, fixed text out.
pub fn render(a: std.mem.Allocator, r: *const Result, out: *std.Io.Writer) !void {
    try out.writeAll("### Zinc bench --share\n\n");
    try out.print("| | |\n|---|---|\n", .{});
    try out.print("| GPU | {s} |\n", .{esc(a, r.gpu)});
    try out.print("| CPU | {s} ({d} physical / {d} logical cores), {s} |\n", .{ esc(a, r.cpu), r.cores_phys, r.cores_log, esc(a, r.isa) });
    try out.print("| RAM | {d:.1} GiB |\n", .{r.ram_gib});
    try out.print("| OS | {s} |\n", .{esc(a, r.os)});
    try out.print("| zn | {s} |\n", .{esc(a, r.commit)});
    try out.print("| Model | {s} |\n", .{esc(a, r.model)});
    try out.print("| Experts | {s} |\n", .{esc(a, r.experts)});
    try out.print("| Placement | expert cache {d} MB, {d} slots/layer, {d} resident layers |\n\n", .{ r.cache_mb, r.slots_per_layer, r.resident_layers });
    try out.print("| metric | median of {d} |\n|---|---:|\n", .{repeats});
    try out.print("| Prefill {d} tok | {d:.1} tok/s |\n", .{ r.prefill_small_tokens, r.prefill_small_tps });
    try out.print("| Prefill {d} tok | {d:.1} tok/s |\n", .{ r.prefill_big_tokens, r.prefill_big_tps });
    try out.print("| Decode {d} tok, greedy, --spec 0 | {d:.1} tok/s |\n", .{ r.decode_tokens, r.decode_plain_tps });
    try out.print("| Decode {d} tok, greedy, default spec | {d:.1} tok/s |\n", .{ r.decode_tokens, r.decode_default_tps });
    try out.print("| First token ({d} tok prompt) | {d:.3} s |\n", .{ r.prefill_small_tokens, r.ttft_s });
}

/// AVX-512 needs the whole set the expert kernels dispatch on; AVX2 alone is the fallback.
fn isaLabel(flags: struct { avx512: bool, avx2: bool }) []const u8 {
    if (flags.avx512) return "AVX-512 (F/BW/VNNI/GFNI/F16C)";
    if (flags.avx2) return "AVX2";
    return "scalar/other";
}

fn isaOf(io: std.Io, a: std.mem.Allocator) []const u8 {
    if (builtin.cpu.arch == .aarch64) return "NEON (aarch64)";
    if (builtin.cpu.arch == .x86_64) {
        if (@import("../sys/os.zig").linux) {
            var buf: [16384]u8 = undefined;
            const info = env.read(io, "/proc/cpuinfo", &buf);
            const all = struct {
                fn has(s: []const u8, f: []const u8) bool {
                    return dcheck.hasFlag(s, f);
                }
            }.has;
            return isaLabel(.{
                .avx512 = all(info, "avx512f") and all(info, "avx512bw") and all(info, "avx512_vnni") and all(info, "gfni") and all(info, "f16c"),
                .avx2 = all(info, "avx2"),
            });
        }
        const f = builtin.cpu.features;
        const has = struct {
            fn h(set: @TypeOf(f), feat: std.Target.x86.Feature) bool {
                return std.Target.x86.featureSetHas(set, feat);
            }
        }.h;
        return isaLabel(.{
            .avx512 = has(f, .avx512f) and has(f, .avx512bw) and has(f, .avx512vnni) and has(f, .gfni) and has(f, .f16c),
            .avx2 = has(f, .avx2),
        });
    }
    return a.dupe(u8, @tagName(builtin.cpu.arch)) catch "unknown";
}

fn osLabel(io: std.Io, a: std.mem.Allocator) []const u8 {
    switch (builtin.os.tag) {
        .linux => {
            var name: []const u8 = "Linux";
            if (std.Io.Dir.cwd().readFileAlloc(io, "/etc/os-release", a, .limited(64 * 1024))) |body| {
                var lines = std.mem.splitScalar(u8, body, '\n');
                while (lines.next()) |l| {
                    if (std.mem.startsWith(u8, l, "PRETTY_NAME=")) {
                        name = std.mem.trim(u8, l["PRETTY_NAME=".len..], " \t\"");
                        break;
                    }
                }
            } else |_| {}
            const rel = env.line(a, io, "/proc/sys/kernel/osrelease");
            return std.fmt.allocPrint(a, "Linux {s} (kernel {s})", .{ name, if (rel.len > 0) rel else "?" }) catch "Linux";
        },
        .windows => return "Windows",
        else => {
            if (builtin.os.tag.isDarwin()) {
                var buf: [256]u8 = undefined;
                const v = @import("../sys/os.zig").sysctlStr("kern.osversion", &buf) orelse "";
                return std.fmt.allocPrint(a, "macOS {s}", .{v}) catch "macOS";
            }
            return std.fmt.allocPrint(a, "{s}", .{@tagName(builtin.os.tag)}) catch "unknown OS";
        },
    }
}

/// GPU line: the live HAL when `gpu_up` (the run's own device), else the CUDA probe.
fn gpuLabel(io: std.Io, a: std.mem.Allocator, gpu_up: bool, pf: *const @import("../preflight.zig").Result) []const u8 {
    const gib: f64 = 1024.0 * 1024.0 * 1024.0;
    if (gpu_up) {
        if (hal.Backend.info()) |d| {
            const name = a.dupe(u8, d.nameSlice()) catch d.nameSlice();
            const vram = @as(f64, @floatFromInt(d.vram_total)) / gib;
            // comptime: a Debug Mac build keeps the call, and vulkan_hal.c is empty there
            if (comptime !hal.metal) {
                if (hal.vulkan()) {
                    var buf: [512]u8 = undefined;
                    const desc = @import("../gpu/vulkan.zig").Backend.describe(&buf);
                    return std.fmt.allocPrint(a, "{s}, {d:.1} GiB VRAM, Vulkan ({s})", .{ name, vram, desc }) catch name;
                }
            }
            if (comptime hal.metal) { // Metal's Backend has no HIP or CUDA fields
                return std.fmt.allocPrint(a, "{s}, {d:.1} GiB unified memory, Metal", .{ name, vram }) catch name;
            } else if (hal.hip) {
                const arch = hal.Backend.hipArch();
                return std.fmt.allocPrint(a, "{s}, {d:.1} GiB VRAM, HIP/ROCm {s}", .{ name, vram, arch }) catch name;
            }
            if (pf.cuda.gpu_available and pf.cuda.driver_version > 0) {
                var vb: [16]u8 = undefined;
                return std.fmt.allocPrint(a, "{s}, {d:.1} GiB VRAM, CUDA driver {s} (sm_{d}{d})", .{ name, vram, dcheck.cudaVersion(&vb, pf.cuda.driver_version), d.cc_major, d.cc_minor }) catch name;
            }
            return std.fmt.allocPrint(a, "{s}, {d:.1} GiB VRAM, CUDA (sm_{d}{d})", .{ name, vram, d.cc_major, d.cc_minor }) catch name;
        }
        return "GPU present but unidentified";
    }
    if (pf.cuda.gpu_available) {
        var vb: [16]u8 = undefined;
        return std.fmt.allocPrint(a, "{s}, {d:.2} GiB VRAM, CUDA driver {s}", .{ pf.gpuName(), @as(f64, @floatFromInt(pf.cuda.vram_total_bytes)) / gib, dcheck.cudaVersion(&vb, pf.cuda.driver_version) }) catch "CUDA GPU";
    }
    _ = io;
    return "none (CPU only)";
}

/// This machine's facts, soft-read like `zn bench model`'s. Fields are never empty
/// strings where the OS can provide them; unknown stays "unknown"/"none (CPU only)".
pub fn probeSystem(io: std.Io, a: std.mem.Allocator, gpu_up: bool) System {
    var pf = @import("../preflight.zig").Result{};
    @import("../preflight.zig").probeBasic(io, &pf);
    const m = env.mem(io);
    const gpus: u32 = @intCast(@min(std.Thread.getCpuCount() catch 0, std.math.maxInt(u32)));
    return .{
        .gpu = gpuLabel(io, a, gpu_up, &pf),
        .cpu = blk: {
            const c = env.cpuName(a, io);
            break :blk if (c.len > 0) c else a.dupe(u8, pf.cpuModel()) catch "unknown";
        },
        .isa = isaOf(io, a),
        .os = osLabel(io, a),
        .ram_gib = @as(f64, @floatFromInt(m[0])) / (1024.0 * 1024.0 * 1024.0),
        .cores_phys = if (pf.physical_cores > 0) pf.physical_cores else @intCast(@max(1, gpus / 2)),
        .cores_log = if (pf.logical_cpus > 0) pf.logical_cpus else @intCast(@max(1, gpus)),
    };
}

const Opts = struct {
    model: ?[]const u8 = null,
    experts: ?[]const u8 = null,
    gpu: gpu_opt.Spec = .{},
    threads: usize = 0,
    spec: ?usize = null, // null: the engine default (lookup); 0: plain greedy decode
    mtp: ?[]const u8 = null,
    dry: bool = false,
};

fn parse(args: []const []const u8) ?Opts {
    var o: Opts = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--dry")) {
            o.dry = true;
            continue;
        }
        if (i + 1 >= args.len) return null;
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, arg, "--model")) o.model = v else if (std.mem.eql(u8, arg, "--experts")) o.experts = v else if (std.mem.eql(u8, arg, "--mtp")) o.mtp = v else if (std.mem.eql(u8, arg, "--gpu")) o.gpu = gpu_opt.Spec.parse(v) orelse return null else {
            const n = std.fmt.parseInt(usize, v, 10) catch return null;
            if (std.mem.eql(u8, arg, "--threads")) o.threads = n else if (std.mem.eql(u8, arg, "--spec")) o.spec = n else return null;
        }
    }
    if (o.dry) {
        o.gpu = .{ .mode = .off };
        if (o.experts == null) o.experts = "none";
        o.spec = 0;
    }
    if (o.threads == 0 and o.spec == null and !o.dry) {} // defaults resolved in run
    return o;
}

fn modelDirOf(io: std.Io, a: std.mem.Allocator, home: []const u8, o: *const Opts) ![]const u8 {
    if (o.model) |m| return m;
    if (o.dry) return "src/testdata/qwen4_tiny";
    return load.defaultModelDir(io, a, home);
}

fn dirExists(io: std.Io, dir: []const u8) bool {
    if (mount.isPackage(io, dir)) return true;
    std.Io.Dir.cwd().access(io, dir, .{}) catch return false;
    return true;
}

/// Experts line: format, size and residency (how the numbers were produced).
fn expertsDesc(a: std.mem.Allocator, xb: []const u8, ckpt: *const engine.Checkpoint) []const u8 {
    const gib: f64 = 1024.0 * 1024.0 * 1024.0;
    const bytes: []const u8 = if (xb.len > 0) xb else if (ckpt.experts) |e| e.bytes else &.{};
    const mode = load.experts_mode;
    if (bytes.len == 0) return "BF16 (no quantized experts file)";
    const size = @as(f64, @floatFromInt(bytes.len)) / gib;
    if (bytes.len >= 8 and std.mem.eql(u8, bytes[0..4], "Q4ZB")) {
        const ver = std.mem.readInt(u32, bytes[4..8], .little);
        return std.fmt.allocPrint(a, "bitplane v{d} experts, {d:.1} GiB, {s}", .{ ver, size, mode }) catch "bitplane experts";
    }
    if (bytes.len >= @sizeOf(engine.xfile.Header) and std.mem.eql(u8, bytes[0..4], "Q4ZX")) {
        const h: *const engine.xfile.Header = @ptrCast(@alignCast(bytes.ptr));
        return std.fmt.allocPrint(a, "Q4ZX gate_up {s}/g{d}, down {s}/g{d}, {d:.1} GiB, {s}", .{
            load.name(.{ .bits = h.gate_up.bits, .levels = h.gate_up.levels, .group = h.gate_up.group }),
            h.gate_up.group,
            load.name(.{ .bits = h.down.bits, .levels = h.down.levels, .group = h.down.group }),
            h.down.group,
            size,
            mode,
        }) catch "Q4ZX experts";
    }
    return std.fmt.allocPrint(a, "experts {d:.1} GiB, {s}", .{ size, mode }) catch "experts";
}

fn median3(v: [3]f64) f64 {
    var w = v;
    std.mem.sort(f64, &w, {}, struct {
        fn lt(_: void, x: f64, y: f64) bool {
            return x < y;
        }
    }.lt);
    return w[1];
}

const Nop = struct {
    fn on(_: *u8, _: u32) anyerror!void {}
};

const Once = struct { prefill_tps: f64, decode_tps: f64, ttft_s: f64, tokens: usize };

fn once(session: *engine.Session, a: std.mem.Allocator, ids: []const u32, max_tokens: usize) !Once {
    session.forget(); // every repeat prefills from scratch: no prefix reuse
    var u: engine.Session.GenerationUsage = .{ .begin_ns = engine.Session.monoNs() };
    session.generation_usage = &u;
    defer session.generation_usage = null;
    session.spec_stats = .{};
    var ctx: u8 = 0;
    const got = try session.generateStream(a, ids, max_tokens, null, .{}, &ctx, Nop.on);
    if (u.tokens == 0) return error.NoTokens;
    const pre_s = @as(f64, @floatFromInt(u.prompt_ns)) / 1e9;
    const dec_s = @as(f64, @floatFromInt(u.decodeNs())) / 1e9;
    return .{
        .prefill_tps = @as(f64, @floatFromInt(ids.len)) / @max(pre_s, 1e-9),
        .decode_tps = if (u.tokens > 1) @as(f64, @floatFromInt(u.tokens - 1)) / @max(dec_s, 1e-9) else 0,
        .ttft_s = @as(f64, @floatFromInt(u.ttftNs() orelse (u.first_ns -| u.begin_ns))) / 1e9,
        .tokens = got,
    };
}

fn speculate(session: *engine.Session, lookup: *?engine.spec.Lookup, spec_opts: ?engine.spec.Options, on: bool) void {
    if (on) {
        if (spec_opts) |so| {
            session.speculative = so;
        } else if (lookup.*) |*l| {
            session.lookup = l.*;
            lookup.* = null;
        }
    } else {
        session.speculative = null;
        if (session.lookup) |l| {
            lookup.* = l;
            session.lookup = null;
        }
    }
}

fn prog(err: *std.Io.Writer, comptime fmt: []const u8, args: anytype) !void {
    try err.print(fmt, args);
    try err.flush();
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer, err_in: *std.Io.Writer) !u8 {
    // model paths (relative ones too, which the scrubber keeps) and the load lines are the
    // user's: they go out unmirrored, never into a telemetry ring (main passes its Tee)
    var ub: [512]u8 = undefined;
    var un = @import("telemetry.zig").Unmirrored.init(err_in, &ub);
    defer un.w.flush() catch {};
    const err = &un.w;
    const saved_current = engine.placement.current;
    const saved_mtp = engine.placement.mtp_pending;
    const saved_cap = @import("../engine/attn_dev.zig").max_cap;
    defer {
        engine.placement.current = saved_current;
        engine.placement.mtp_pending = saved_mtp;
        @import("../engine/attn_dev.zig").max_cap = saved_cap;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const o = parse(args) orelse return @import("cli_io.zig").badFlagFromArgsKnown(err, "bench --share", args, usage, &.{ "--dry", "--model", "--experts", "--mtp", "--gpu", "--threads", "--spec" });
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const model_dir = try modelDirOf(io, a, home, &o);
    if (!dirExists(io, model_dir)) {
        try err.print("zn bench --share: no model found at '{s}'\n", .{model_dir});
        try err.writeAll("zn bench --share: install one with `zn pull` (or `zn setup` for the raw checkpoint), or pass --model DIR\n");
        try err.flush();
        return 4;
    }
    const threads = if (o.threads > 0) o.threads else @import("../sys/os.zig").defaultThreads();

    // Load exactly as `zn gen` / `zn bench model` do; its messages go to stderr.
    var log: std.Io.Writer.Allocating = .init(a);
    engine.placement.want.mtp = o.mtp != null;
    try prog(err, "zn bench --share: loading {s}...\n", .{model_dir});
    var ckpt: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, a, model_dir, &ckpt, &log.writer) catch {
        try err.writeAll(log.written());
        try err.flush();
        return 4;
    };
    defer ckpt.deinit();
    defer model.deinit();
    defer @import("../engine/xtier.zig").stop();
    const xb = (load.useExperts(io, a, &ckpt, &model, o.experts, &log.writer) catch {
        try err.writeAll(log.written());
        try err.flush();
        return 4;
    }) orelse "";
    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();
    var session = try engine.Session.init(gpa, &model, pool);
    defer session.deinit();
    session.max_context = 1 << 20;
    const gpu = gpu_opt.setup(gpa, &model, o.gpu, &log.writer) catch {
        try err.writeAll(log.written());
        try err.flush();
        return 4;
    };
    defer if (gpu) |g| g.deinit();
    session.st.gpu = gpu;
    model.preload(gpu);
    const dev = gpu_opt.devstep(gpa, gpu, &model, &log.writer);
    defer if (dev) |d| d.deinit();
    session.st.dev = dev;
    session.st.trunk = dev;
    try err.writeAll(log.written());
    try err.flush();
    // locked experts load as touched: fault them in now, not inside a measured run
    if (xb.len > 0 and std.mem.eql(u8, load.experts_mode, "locked")) env.populate(load.experts_bytes);

    // Fixed prompts (the frozen bench-model text cut to size) and the placement plan.
    const ids = suite.prompts(io, a, &model, model_dir, &ckpt, o.dry, prefill_tokens_big) catch |e| {
        try err.print("zn bench --share: cannot build the fixed prompts ({s})\n", .{@errorName(e)});
        try err.flush();
        return 4;
    };
    const p_small = ids.long[0..prefill_tokens_small];
    const p_big = ids.long[0..prefill_tokens_big];
    var cache_mb: u64 = 0;
    var slots: usize = 0;
    var resident: usize = 0;
    if (engine.placement.current) |p| {
        cache_mb = p.xcache_mb;
        slots = p.xcache_slots;
        resident = p.xres_layers;
    }

    // Default speculation: the engine's lookup drafter (or an --mtp head); --spec 0: plain.
    var mtp: gen.Mtp = .{};
    defer mtp.deinit(gpa);
    var spec_opts: ?engine.spec.Options = null;
    if (o.mtp) |path| {
        spec_opts = mtp.load(io, gpa, &model, pool, gpu, path, o.spec orelse 0, null) catch |e| {
            try err.print("zn bench --share: cannot load MTP head '{s}': {s}\n", .{ path, @errorName(e) });
            try err.flush();
            return 4;
        };
    }
    var lookup: ?engine.spec.Lookup = null;
    defer if (lookup) |*l| l.deinit();
    const default_depth: usize = o.spec orelse engine.spec.default_lookup_depth;
    const want_default_spec = o.spec == null or (o.spec orelse 0) > 0 or o.mtp != null;
    if (want_default_spec and spec_opts == null) lookup = try engine.spec.Lookup.init(gpa, default_depth, .{});

    // Warm-up (discarded), then the measured stages; medians of 3 each.
    speculate(&session, &lookup, spec_opts, false);
    _ = once(&session, a, p_small, 8) catch {};
    try prog(err, "zn bench --share: prefill {d} tok x{d}...\n", .{ p_small.len, repeats });
    var pre_small: [repeats]f64 = undefined;
    var ttfts: [repeats]f64 = undefined;
    for (0..repeats) |i| {
        const r = try once(&session, a, p_small, 8);
        pre_small[i] = r.prefill_tps;
        ttfts[i] = r.ttft_s;
    }
    try prog(err, "zn bench --share: prefill {d} tok x{d}...\n", .{ p_big.len, repeats });
    var pre_big: [repeats]f64 = undefined;
    for (0..repeats) |i| pre_big[i] = (try once(&session, a, p_big, 8)).prefill_tps;
    try prog(err, "zn bench --share: decode {d} tok, greedy, --spec 0, x{d}...\n", .{ decode_tokens, repeats });
    var dec_plain: [repeats]f64 = undefined;
    for (0..repeats) |i| dec_plain[i] = (try once(&session, a, p_small, decode_tokens)).decode_tps;
    try prog(err, "zn bench --share: decode {d} tok, greedy, default spec, x{d}...\n", .{ decode_tokens, repeats });
    speculate(&session, &lookup, spec_opts, true);
    var dec_default: [repeats]f64 = undefined;
    for (0..repeats) |i| dec_default[i] = (try once(&session, a, p_small, decode_tokens)).decode_tps;
    speculate(&session, &lookup, spec_opts, false);
    if (lookup == null and session.lookup != null) {
        // left in the session on purpose: Session.deinit owns it from here
        lookup = session.lookup;
        session.lookup = null;
        defer if (lookup) |*l| l.deinit();
    }

    const sys = probeSystem(io, a, gpu != null);
    const r: Result = .{
        .gpu = sys.gpu,
        .cpu = sys.cpu,
        .isa = sys.isa,
        .os = sys.os,
        .ram_gib = sys.ram_gib,
        .cores_phys = sys.cores_phys,
        .cores_log = sys.cores_log,
        .commit = @import("build_info").commit,
        .model = try std.fmt.allocPrint(a, "{s} ({d} layers)", .{ load.modelName(model_dir), model.cfg.numLayers() }),
        .experts = expertsDesc(a, xb, &ckpt),
        .cache_mb = cache_mb,
        .slots_per_layer = slots,
        .resident_layers = resident,
        .prefill_small_tps = median3(pre_small),
        .prefill_small_tokens = p_small.len,
        .prefill_big_tps = median3(pre_big),
        .prefill_big_tokens = p_big.len,
        .decode_plain_tps = median3(dec_plain),
        .decode_default_tps = median3(dec_default),
        .decode_tokens = decode_tokens,
        .ttft_s = median3(ttfts),
    };
    var md: std.Io.Writer.Allocating = .init(a);
    try render(a, &r, &md.writer);
    try out.writeAll(md.written());
    try out.flush();
    return 0;
}

test "share table golden output" {
    const testing = std.testing;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r: Result = .{
        .gpu = "NVIDIA GeForce RTX 3070 Ti, 8.0 GiB VRAM, CUDA driver 12.8 (sm_86)",
        .cpu = "AMD Ryzen 7 7700K",
        .isa = "AVX2",
        .os = "Linux ExampleOS 24 (kernel 6.9.1)",
        .ram_gib = 31.9,
        .cores_phys = 8,
        .cores_log = 16,
        .commit = "0123abcdef4567",
        .model = "Qwen4-35B-A3B (40 layers)",
        .experts = "bitplane v3 experts, 13.1 GiB, locked",
        .cache_mb = 3072,
        .slots_per_layer = 40,
        .resident_layers = 2,
        .prefill_small_tps = 1234.5,
        .prefill_small_tokens = 512,
        .prefill_big_tps = 2345.6,
        .prefill_big_tokens = 4096,
        .decode_plain_tps = 67.8,
        .decode_default_tps = 89.1,
        .decode_tokens = 256,
        .ttft_s = 0.412,
    };
    var w: std.Io.Writer.Allocating = .init(a);
    try render(a, &r, &w.writer);
    const want =
        \\### Zinc bench --share
        \\
        \\| | |
        \\|---|---|
        \\| GPU | NVIDIA GeForce RTX 3070 Ti, 8.0 GiB VRAM, CUDA driver 12.8 (sm_86) |
        \\| CPU | AMD Ryzen 7 7700K (8 physical / 16 logical cores), AVX2 |
        \\| RAM | 31.9 GiB |
        \\| OS | Linux ExampleOS 24 (kernel 6.9.1) |
        \\| zn | 0123abcdef4567 |
        \\| Model | Qwen4-35B-A3B (40 layers) |
        \\| Experts | bitplane v3 experts, 13.1 GiB, locked |
        \\| Placement | expert cache 3072 MB, 40 slots/layer, 2 resident layers |
        \\
        \\| metric | median of 3 |
        \\|---|---:|
        \\| Prefill 512 tok | 1234.5 tok/s |
        \\| Prefill 4096 tok | 2345.6 tok/s |
        \\| Decode 256 tok, greedy, --spec 0 | 67.8 tok/s |
        \\| Decode 256 tok, greedy, default spec | 89.1 tok/s |
        \\| First token (512 tok prompt) | 0.412 s |
        \\
    ;
    try testing.expectEqualStrings(want, w.written());
}

test "system probe fills its fields on this machine" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: CPU name and RAM come from /proc (not probed yet)
    const testing = std.testing;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const s = probeSystem(testing.io, arena.allocator(), false);
    try testing.expect(s.gpu.len > 0);
    try testing.expect(s.cpu.len > 0 and !std.mem.eql(u8, s.cpu, "unknown"));
    try testing.expect(s.isa.len > 0);
    try testing.expect(s.os.len > 0);
    try testing.expect(s.ram_gib > 0);
    try testing.expect(s.cores_phys > 0 and s.cores_log >= s.cores_phys);
}

test "share without a model is a clear error, nothing on stdout" {
    const testing = std.testing;
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    var err: std.Io.Writer.Allocating = .init(testing.allocator);
    defer err.deinit();
    const rc = try run(testing.io, testing.allocator, &.{ "--model", "/nonexistent-zn-share-dir-xyz" }, &out.writer, &err.writer);
    try testing.expect(rc != 0);
    try testing.expectEqual(@as(usize, 0), out.written().len);
    try testing.expect(std.mem.indexOf(u8, err.written(), "no model") != null);
    try testing.expect(std.mem.indexOf(u8, err.written(), "zn pull") != null);
}

test "share: a model path given to bench --share stays out of the telemetry ring" {
    const testing = std.testing;
    const tel = @import("telemetry.zig");
    var sink: std.Io.Writer.Allocating = .init(testing.allocator);
    defer sink.deinit();
    var teeb: [256]u8 = undefined;
    var tee = tel.Tee.init(&sink.writer, &teeb); // main's stderr
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    const rc = try run(testing.io, testing.allocator, &.{ "--model", "my-models/zn-share-secret-xyz" }, &out.writer, &tee.w);
    try testing.expect(rc != 0);
    try tee.w.flush();
    const ring = try tel.ringText(testing.allocator);
    defer testing.allocator.free(ring);
    try testing.expect(std.mem.indexOf(u8, ring, "zn-share-secret-xyz") == null);
    try testing.expect(std.mem.indexOf(u8, sink.written(), "zn-share-secret-xyz") != null); // still printed
}

test "share --dry runs the tiny model end to end, markdown only on stdout" {
    const testing = std.testing;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const rc = try run(testing.io, testing.allocator, &.{"--dry"}, &out.writer, &err.writer);
    try testing.expectEqual(@as(u8, 0), rc);
    try testing.expect(err.written().len > 0); // progress went to stderr
    try testing.expect(std.mem.startsWith(u8, out.written(), "### Zinc bench --share\n"));
    for ([_][]const u8{ "| GPU |", "| CPU |", "| RAM |", "| OS |", "| zn |", "| Model |", "| Experts |", "| Placement |", "| Prefill 512 tok |", "| Prefill 4096 tok |", "| Decode 256 tok, greedy, --spec 0 |", "| Decode 256 tok, greedy, default spec |", "| First token (512 tok prompt) |" }) |row| {
        try testing.expect(std.mem.indexOf(u8, out.written(), row) != null);
    }
    // tiny-model decode stops early (EOS): tok/s denominators fall back safely, never NaN/inf
    try testing.expect(std.mem.indexOf(u8, out.written(), "nan") == null and std.mem.indexOf(u8, out.written(), "inf") == null);
}

test "share median and isa labels" {
    const testing = std.testing;
    try testing.expectEqual(@as(f64, 2), median3(.{ 1, 2, 3 }));
    try testing.expectEqual(@as(f64, 20), median3(.{ 30, 10, 20 }));
    try testing.expectEqualStrings("AVX-512 (F/BW/VNNI/GFNI/F16C)", isaLabel(.{ .avx512 = true, .avx2 = true }));
    try testing.expectEqualStrings("AVX2", isaLabel(.{ .avx512 = false, .avx2 = true }));
    try testing.expectEqualStrings("scalar/other", isaLabel(.{ .avx512 = false, .avx2 = false }));
    try testing.expect(parse(&.{"--bogus"}) == null);
    try testing.expect(parse(&.{ "--model", "/x", "--spec", "0" }).?.spec.? == 0);
}

test "bench --share: an unknown flag names the flag, shows usage, exits nonzero" {
    const testing = std.testing;
    var err: std.Io.Writer.Allocating = .init(testing.allocator);
    defer err.deinit();
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    const code = try run(testing.io, testing.allocator, &.{"--bogus"}, &out.writer, &err.writer);
    try testing.expectEqual(@as(u8, 1), code);
    try testing.expect(std.mem.indexOf(u8, err.written(), "zn bench --share: unknown flag '--bogus'\n") != null);
    try testing.expect(std.mem.indexOf(u8, err.written(), "usage: zn bench --share ") != null);
}
