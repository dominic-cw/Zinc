//! `zn bench model` (`zn perf`): the fixed real-model suite, its record and history (docs/22).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const builtin = @import("builtin");
const config = @import("../config.zig");
const engine = @import("../engine/model.zig");
const hal = @import("../gpu/hal.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const gen = @import("gen.zig");
const env = @import("perf_env.zig");
const hist = @import("perf_hist.zig");
const suite = @import("perf_suite.zig");

const usage =
    \\usage: zn bench model [--model DIR] [--experts FILE|none] [--gpu auto|off|N] [--threads N]
    \\         [--mtp FILE] [--spec N] [--ref FILE|none] [--repeats 3] [--long 8192] [--decode 128]
    \\         [--history FILE] [--json FILE] [--compare] [--no-save] [--force]
    \\         [--max-load X] [--max-majflt N] [--max-swap PAGES] [--dry]
    \\  Decode tok/s after a short and an 8K-token prompt, prefill tok/s at 8K, speculative
    \\  rounds (--mtp / --spec), KL vs --ref (default ~/.zinc/ref.logits), machine facts.
    \\  Appends to ~/.zinc/perf/history.jsonl; --compare prints the change vs the last valid
    \\  record of this machine and config. --dry: the tiny model (src/testdata/qwen4_tiny),
    \\  byte tokens, short counts, ~/.zinc/perf/dry.jsonl.
    \\  Invalid when anonymous pages fault back from swap (--max-majflt) or pages are swapped
    \\  out (--max-swap) while measuring, the run's cgroup's where the kernel counts them;
    \\  file faults (the PLE rows) are by design.
    \\  Exit: 0 ok, 2 invalid (machine too loaded), 3 regression, 4 load failure.
    \\
;

pub const Opts = struct {
    model: ?[]const u8 = null,
    experts: ?[]const u8 = null,
    gpu: gpu_opt.Spec = .{},
    threads: usize = 0,
    mtp: ?[]const u8 = null,
    spec: usize = 0,
    ref: ?[]const u8 = null,
    repeats: usize = 3,
    long: usize = 8192,
    decode: usize = 128,
    history: ?[]const u8 = null,
    json: ?[]const u8 = null,
    compare: bool = false,
    save: bool = true,
    force: bool = false,
    dry: bool = false,
    limits: hist.Limits = .{},
};

fn parse(args: []const []const u8) ?Opts {
    var o: Opts = .{};
    o.limits.max_load = @floatFromInt(@max(4, (std.Thread.getCpuCount() catch 16) * 3 / 4));
    var long: ?usize = null;
    var decode: ?usize = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--compare")) o.compare = true else if (std.mem.eql(u8, a, "--no-save")) o.save = false else if (std.mem.eql(u8, a, "--force")) o.force = true else if (std.mem.eql(u8, a, "--dry")) o.dry = true else {
            if (i + 1 >= args.len) return null;
            i += 1;
            const v = args[i];
            const n = std.fmt.parseInt(usize, v, 10) catch 0;
            if (std.mem.eql(u8, a, "--model")) o.model = v else if (std.mem.eql(u8, a, "--experts")) o.experts = v else if (std.mem.eql(u8, a, "--mtp")) o.mtp = v else if (std.mem.eql(u8, a, "--ref")) o.ref = v else if (std.mem.eql(u8, a, "--history")) o.history = v else if (std.mem.eql(u8, a, "--json")) o.json = v else if (std.mem.eql(u8, a, "--gpu")) {
                o.gpu = gpu_opt.Spec.parse(v) orelse return null;
            } else if (std.mem.eql(u8, a, "--max-load")) {
                o.limits.max_load = std.fmt.parseFloat(f64, v) catch return null;
            } else if (n == 0 and !std.mem.eql(u8, v, "0")) {
                return null;
            } else if (std.mem.eql(u8, a, "--threads")) o.threads = n else if (std.mem.eql(u8, a, "--spec")) o.spec = n else if (std.mem.eql(u8, a, "--repeats")) o.repeats = n else if (std.mem.eql(u8, a, "--long")) long = n else if (std.mem.eql(u8, a, "--decode")) decode = n else if (std.mem.eql(u8, a, "--max-majflt")) o.limits.max_majflt = n else if (std.mem.eql(u8, a, "--max-swap")) o.limits.max_swap_pages = n else return null;
        }
    }
    if (o.dry) {
        o.gpu = .{ .mode = .off };
        if (o.experts == null) o.experts = "none";
    }
    o.long = long orelse if (o.dry) 256 else 8192;
    o.decode = decode orelse if (o.dry) 16 else 128;
    if (o.repeats == 0 or o.long < 2 or o.decode < 2) return null;
    return o;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    const sc = engine.placement.current;
    const sm = engine.placement.mtp_pending;
    const sa = @import("../engine/attn_dev.zig").max_cap;
    defer {
        engine.placement.current = sc;
        engine.placement.mtp_pending = sm;
        @import("../engine/attn_dev.zig").max_cap = sa;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const o = parse(args) orelse return @import("cli_io.zig").badFlagFromArgsKnown(out, "bench model", args, usage, &.{ "--compare", "--no-save", "--force", "--dry", "--model", "--experts", "--mtp", "--ref", "--history", "--json", "--gpu", "--max-load", "--threads", "--spec", "--repeats", "--long", "--decode", "--max-majflt", "--max-swap" });
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const data = try std.fmt.allocPrint(a, "{s}/{s}", .{ home, config.dataDirName(io, home) });
    const hpath = o.history orelse try std.fmt.allocPrint(a, "{s}/perf/{s}.jsonl", .{ data, if (o.dry) "dry" else "history" });
    const model_dir = o.model orelse if (o.dry) "src/testdata/qwen4_tiny" else try std.fmt.allocPrint(a, "{s}/models/raw", .{data});
    const ref_path: ?[]const u8 = if (o.ref) |r| (if (std.mem.eql(u8, r, "none")) null else r) else if (o.dry) null else blk: {
        const p = try std.fmt.allocPrint(a, "{s}/ref.logits", .{data});
        std.Io.Dir.cwd().access(io, p, .{}) catch break :blk null;
        break :blk p;
    };

    // the machine before anything loads
    var r: hist.Record = .{ .suite = if (o.dry) "dry" else "real", .commit = @import("build_info").commit };
    r.time = std.Io.Timestamp.now(io, .real).toSeconds();
    r.build = try std.fmt.allocPrint(a, "{s} {s}", .{ @tagName(builtin.mode), builtin.cpu.model.name });
    r.host = env.hostName(a, io);
    r.cpu = env.cpuName(a, io);
    r.cpus = std.Thread.getCpuCount() catch 0;
    r.governor = env.line(a, io, "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    const m = env.mem(io);
    r.ram_total = m[0];
    r.ram_avail = m[1];
    r.swap_used = m[2] -| m[3];
    r.load_start = env.load1(io);
    r.top_rss = env.topRss(a, io, 5);
    r.env = env.zincEnv(a);
    r.threads = if (o.threads > 0) o.threads else @import("../sys/os.zig").defaultThreads();
    r.long_tokens = o.long;
    r.decode_tokens = o.decode;
    r.repeats = o.repeats;

    // load as zn gen does; its messages go to `log`
    var log: std.Io.Writer.Allocating = .init(a);
    const c0 = env.Counters.now(io);
    engine.placement.want.mtp = o.mtp != null;
    var ckpt: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, a, model_dir, &ckpt, &log.writer) catch return failLoad(out, &log);
    defer ckpt.deinit();
    defer model.deinit();
    defer @import("../engine/xtier.zig").stop(); // --ram's tier driver ends before the model and the unmap
    // useExperts returns the experts' bytes, not their path: never print it.
    const xb = (load.useExperts(io, a, &ckpt, &model, o.experts, &log.writer) catch return failLoad(out, &log)) orelse "";
    // a package's own experts (no --experts) are "package", not the experts.q4x that may also exist
    r.experts_path = if (xb.len == 0) "" else if (o.experts == null and ckpt.experts != null) "package" else load.expertsPath(io, a, o.experts) orelse "experts";
    r.experts = if (r.experts_path.len == 0) "none" else load.experts_mode;
    if (std.mem.eql(u8, r.experts, "mapped") and !o.force and engine.ram_budget.current == null) {
        try out.print("{s}zn bench model: refused: the experts stayed file-mapped (not enough free RAM); free some RAM or pass --force\n", .{log.written()});
        try out.flush();
        return 2;
    }
    const pool = try engine.Pool.create(gpa, io, r.threads);
    defer pool.destroy();
    var session = try engine.Session.init(gpa, &model, pool);
    defer session.deinit();
    session.max_context = 1 << 20;
    const gpu = gpu_opt.setup(gpa, &model, o.gpu, &log.writer) catch return failLoad(out, &log);
    defer if (gpu) |g| g.deinit();
    session.st.gpu = gpu;
    model.preload(gpu);
    const dev = gpu_opt.devstep(gpa, gpu, &model, &log.writer);
    defer if (dev) |d| d.deinit();
    session.st.dev = dev;
    session.st.trunk = dev;
    if (gpu != null) if (hal.Backend.info()) |*d| {
        r.gpu = try a.dupe(u8, d.nameSlice());
        r.vram_total = d.vram_total;
    };
    if (gpu != null) if (hal.Backend.memInfo()) |mi| {
        if (r.vram_total == null) r.vram_total = mi.total;
    };
    if (engine.placement.current) |p| {
        r.vram_free = p.vram; // free VRAM the startup plan saw (the run's start figure)
        r.placed_trunk_bytes = p.trunk_bytes;
        r.placed_trunk_fits = p.trunk_fits;
        r.trunk_off = gpu_opt.pending.missing; // part of the trunk stayed on the CPU at start
        r.placed_mirror_cap = p.attn_cap;
        r.placed_mtp_bytes = p.mtp_bytes + p.dflash_bytes;
        r.placed_experts_bytes = p.xres_bytes + p.xcache_mb * (1 << 20);
        if (r.vram_total) |tot| if (p.vram) |free| {
            // others at start: total less free-at-plan, less our kernels (charged after
            // that reading, at Gpu.init) -- the xadapt poll's outside figure
            const kern = @import("../mem/mem.zig").kernels.load(.monotonic);
            r.vram_other = (tot -| kern) -| free;
            // the same placement rules at the card's total VRAM (the planner's headroom
            // reserve inside): a shortfall vs the achieved plan came from others
            var w = engine.placement.want;
            w.mtp = o.mtp != null;
            if (p.keep > 0) w.keep = p.keep;
            w = w.fromEnv();
            const full = engine.placement.plan(@import("plan.zig").sizesOf(&model, engine.placement.experts_file), tot -| kern, p.ram, w);
            r.full_trunk_bytes = full.trunk_bytes;
            r.full_trunk_fits = full.trunk_fits;
            r.full_mirror_cap = full.attn_cap;
            r.full_mtp_bytes = full.mtp_bytes + full.dflash_bytes;
        };
        var pw: std.Io.Writer.Allocating = .init(a);
        try engine.placement.format(p, &pw.writer);
        const t = std.mem.trim(u8, pw.written(), " \n");
        r.plan = if (std.mem.startsWith(u8, t, "zn: plan: ")) t[10..] else t;
    }
    var mtp: gen.Mtp = .{};
    defer mtp.deinit(gpa);
    var spec: ?engine.spec.Options = null;
    if (o.mtp) |path| spec = mtp.load(io, gpa, &model, pool, gpu, path, o.spec, null) catch |e| {
        try log.writer.print("zn bench model: cannot load MTP head '{s}': {s}\n", .{ path, @errorName(e) });
        return failLoad(out, &log);
    };
    var lookup: ?engine.spec.Lookup = if (o.mtp == null and o.spec > 0) try engine.spec.Lookup.init(gpa, o.spec, .{}) else null;
    defer if (lookup) |*l| l.deinit();
    // locked experts load as touched: read them all now, not inside the measured window
    if (std.mem.eql(u8, r.experts, "locked")) env.populate(load.experts_bytes);
    r.majflt_load = env.Counters.now(io).majflt - c0.majflt;
    try out.writeAll(log.written());
    try out.flush();

    // the prompts
    const ids = suite.prompts(io, a, &model, model_dir, &ckpt, o.dry, o.long) catch |e| {
        try out.print("zn bench model: prompts: {s}\n", .{@errorName(e)});
        try out.flush();
        return 4;
    };
    r.short_tokens = ids.short.len;

    // KL reference for --dry: the tiny model's own logits (KL 0), so the path runs
    var ref: ?[]const u8 = null;
    if (ref_path) |p| ref = ckpt.mapFile(io, p) catch null else if (o.dry) ref = try suite.selfRef(a, gpa, &model, ids.long[0..@min(64, ids.long.len)]);

    var s: suite.Suite = .{ .session = &session, .arena = a, .decode = o.decode, .spec = spec, .lookup = &lookup, .out = out };
    try s.measure(io, &r, ids, o.repeats);
    if (ref) |rb| r.kl = suite.kl(gpa, &model, pool, gpu, dev, rb, out) catch |e| blk: {
        try out.print("zn bench model: KL skipped: {s}\n", .{@errorName(e)});
        break :blk null;
    };

    const prev_all = try hist.load(io, a, hpath);
    r.key = try std.fmt.allocPrint(a, "{s}|{s}|{s}|{s}|{s}|{s}|{d}|{s}|{d}|{d}|{d}|{d}", .{
        r.suite, r.host, r.cpu, r.gpu, r.build, std.fs.path.basename(r.experts_path), if (r.experts_path.len > 0) engine.placement.experts_file else 0, o.mtp orelse "-", o.spec, r.threads, o.long, o.decode,
    });
    try hist.judge(a, &r, o.limits, s.problems.items);
    try suite.summary(r, hpath, out);
    if (o.save) try hist.append(io, a, hpath, r);
    if (o.json) |p| try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = try hist.line(a, r) });
    var regressed = false;
    if (o.compare) regressed = try hist.compare(r, try hist.sameKey(a, prev_all, r.key), out);
    try out.flush();
    if (!r.valid) return 2;
    return if (regressed) 3 else 0;
}

fn failLoad(out: *std.Io.Writer, log: *std.Io.Writer.Allocating) !u8 {
    try out.writeAll(log.written());
    try out.flush();
    return 4;
}

test {
    _ = env;
    _ = hist;
    _ = suite;
    _ = @import("perf_test.zig");
}

test "arguments" {
    try std.testing.expect(parse(&.{"--bogus"}) == null);
    try std.testing.expect(parse(&.{ "--repeats", "x" }) == null);
    try std.testing.expect(parse(&.{ "--repeats", "0" }) == null);
    const o = parse(&.{ "--dry", "--compare", "--spec", "4" }).?;
    try std.testing.expect(o.dry and o.compare and o.gpu.mode == .off and o.long == 256 and o.spec == 4);
    try std.testing.expectEqual(@as(usize, 8192), parse(&.{}).?.long);
}

test "bench model: an unknown flag names the flag, shows usage, exits nonzero" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const code = try run(std.testing.io, std.testing.allocator, &.{"--bogus"}, &out.writer);
    try std.testing.expectEqual(@as(u8, 1), code);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "zn bench model: unknown flag '--bogus'\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn bench model ") != null);
}
