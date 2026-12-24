const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const Vocab = @import("../tok/grammar_vocab.zig").Vocab;
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const http = @import("../server/http.zig");
const ui_embed = @import("../server/ui_embed.zig");
const sampler = @import("../tok/sampler.zig");
const config = @import("../config.zig");
const wizard = @import("wizard.zig");
const gpu_opt = @import("gpu_opt.zig");
const ui = @import("../sys/ui.zig");
const startup_ui = @import("startup_ui.zig");
const load = @import("load.zig");
const slots = @import("../server/slots.zig");
const Scheduler = @import("../server/scheduler.zig").Scheduler;
const tools = @import("../tools/tools.zig");
const PrefixCache = @import("../engine/prefix_cache.zig").Cache;
const gov = @import("../gov/governor.zig");
const hal = @import("../gpu/hal.zig");
const ple = @import("../engine/ple.zig");
const shutdown = @import("../sys/shutdown.zig");
const conv_setup = @import("conv_setup.zig");
const vram_knobs = @import("vram_knobs.zig");

/// Where scripts/get-ui.sh installs the chat UI.
fn defaultUiDir(io: std.Io, arena: std.mem.Allocator, home: []const u8) ![]const u8 {
    return std.fmt.allocPrint(arena, "{s}/{s}/ui", .{ home, config.dataDirName(io, home) });
}

/// Sampling defaults from the checkpoint's generation_config.json.
pub fn sampleDefaults(alloc: std.mem.Allocator, json: ?[]const u8) sampler.SampleParams {
    // Fields the checkpoint sets are marked given, so effectiveOver keeps them over
    // the mode defaults; a temperature of 0 is greedy decoding, which Qwen warns
    // degrades and loops, so it is not honoured as a chat default.
    var p: sampler.SampleParams = .{};
    const parsed = std.json.parseFromSlice(std.json.Value, alloc, json orelse return p, .{}) catch return p;
    if (parsed.value != .object) return p;
    const o = parsed.value.object;
    // the same ranges a request may ask for (server/http.zig)
    if (o.get("temperature")) |v| switch (v) {
        .float => |f| {
            const t = std.math.clamp(@as(f32, @floatCast(f)), 0, 2);
            if (t > 0) {
                p.temperature = t;
                p.given |= sampler.SampleParams.given_temperature;
            }
        },
        .integer => |i| {
            const t = std.math.clamp(i, 0, 2);
            if (t > 0) {
                p.temperature = @floatFromInt(t);
                p.given |= sampler.SampleParams.given_temperature;
            }
        },
        else => {},
    };
    if (o.get("top_p")) |v| if (v == .float) {
        p.top_p = std.math.clamp(@as(f32, @floatCast(v.float)), 0.05, 1);
        p.given |= sampler.SampleParams.given_top_p;
    };
    if (o.get("top_k")) |v| if (v == .integer and v.integer >= 0) {
        p.top_k = @intCast(@min(v.integer, 1 << 20));
        p.given |= sampler.SampleParams.given_top_k;
    };
    if (o.get("min_p")) |v| if (v == .float) {
        p.min_p = std.math.clamp(@as(f32, @floatCast(v.float)), 0, 1);
        p.given |= sampler.SampleParams.given_min_p;
    };
    if (o.get("presence_penalty")) |v| switch (v) {
        .float => |f| {
            p.presence_penalty = std.math.clamp(@as(f32, @floatCast(f)), -2, 2);
            p.given |= sampler.SampleParams.given_presence;
        },
        .integer => |i| {
            p.presence_penalty = @floatFromInt(std.math.clamp(i, -2, 2));
            p.given |= sampler.SampleParams.given_presence;
        },
        else => {},
    };
    if (o.get("frequency_penalty")) |v| switch (v) {
        .float => |f| {
            p.frequency_penalty = std.math.clamp(@as(f32, @floatCast(f)), -2, 2);
            p.given |= sampler.SampleParams.given_frequency;
        },
        .integer => |i| {
            p.frequency_penalty = @floatFromInt(std.math.clamp(i, -2, 2));
            p.given |= sampler.SampleParams.given_frequency;
        },
        else => {},
    };
    if (o.get("repetition_penalty")) |v| switch (v) {
        .float => |f| {
            p.repetition_penalty = std.math.clamp(@as(f32, @floatCast(f)), 0, 2);
            p.given |= sampler.SampleParams.given_repetition;
        },
        .integer => |i| {
            p.repetition_penalty = @floatFromInt(std.math.clamp(i, 0, 2));
            p.given |= sampler.SampleParams.given_repetition;
        },
        else => {},
    };
    return p;
}

/// `zn serve --model <hf snapshot dir | ZIR package> [--host IP] [--port N] [--threads N] [--ctx N] [--kv-nvfp4-after N|never] [--spec N] [--mtp FILE] [--image-max-pixels N] [--ascii-only | --no-ascii-only] [--ascii-output] [--verbose] [--read-timeout SECS] [--queue-timeout SECS] [--api-key KEY] [--sessions N] [--ui DIR] [--no-grammar] [--no-tools] [--long-reserve] [--no-search-prefetch] [--vram-keep MIB] [--expert-cache-max MIB] [--gen-timeout SECS] [--gen-idle SECS]`
/// --vram-keep / --expert-cache-max: VRAM left free for other programs, and the most the
/// experts hold in VRAM, for a card shared with another server (vram_knobs.zig, docs/26 §11.1).
/// The API key may come from ZINC_API_KEY instead (kept out of the process list).
/// --gen-timeout / --gen-idle (else ZINC_GEN_TIMEOUT / ZINC_GEN_IDLE, else config.json
/// "gen_timeout" / "gen_idle"; default 3600 / 300, 0 off): a reply ends (finish length)
/// past that long in all, or that long with no progress (engine/gen_limit.zig).
/// --host IP: the bind address (config "host", default 127.0.0.1); config "tailscale": also
/// the Tailscale address. Tailscale peers need the key for anything but chat, other peers
/// for everything (access.zig).
/// --ctx N: the context cap (default 1M, or under --ram/--lite what the RAM budget's KV share
/// holds: kv_room.budgetFit); nothing is reserved for it, KV grows in pages.
/// --long-reserve: VRAM for a long context's index keys and gathered K/V at startup (else
/// taken from the expert cache when a conversation passes 32K, given back after).
/// --kv-nvfp4-after N: a request past N tokens (default 128K) whose BF16 KV would not
/// fit in free RAM encodes KV as NVFP4 from its first token (engine/kv_room.zig); BF16
/// that fits stays BF16 at any length; never: refuse instead.
/// A request that fits in neither codec is refused up front with the token count
/// that fits (free RAM net of the 1 GiB margin, capped by --ram/--lite's KV share).
/// --sessions N: conversations kept at once (default 3), each with its own state, within
/// half the RAM free after loading (server/slots.zig).
/// Their requests decode together in one batch (server/scheduler.zig), drafts included.
/// --conv-budget GB (default 10% of the disk's free space, 2-20 GB; 0: off): conversations idle --conv-idle MIN (default 5),
/// evicted or open at shutdown (SIGINT/SIGTERM) are saved to <data dir>/cache/conv and
/// restored when a prompt extends one (engine/conv_store.zig).
/// The context a RAM budget gives: what its KV share holds, or a --ctx past it (refused or
/// cut there for memory). Sets friendly_err's advice: more RAM, not a larger --ctx.
fn fitLine(out: *std.Io.Writer, ctx: usize, fit: usize, given: bool) !void {
    @import("../server/friendly_err.zig").ctx_from_ram = !given and ctx == fit;
    if (!given and ctx == fit) return out.print("zn serve: context: {d} tokens fit in the RAM budget (--ctx N sets another cap)\n", .{fit});
    if (ctx > fit) try out.print("zn serve: --ctx {d} is past the {d} tokens the RAM budget holds: longer conversations are refused for memory, and replies are cut there\n", .{ ctx, fit });
}

/// The time caps on each reply: the flags, else the environment, else config.json.
fn genLimit(io: std.Io, arena: std.mem.Allocator, home: []const u8, max_s: ?u64, idle_s: ?u64) engine.gen_limit.Limit {
    const gl = engine.gen_limit;
    const run_ = @import("running.zig");
    const env = struct {
        fn get(n: [*:0]const u8) ?[]const u8 {
            return if (libc.getenv(n)) |v| std.mem.span(v) else null;
        }
    }.get;
    return .secs(
        gl.pick(max_s, env("ZINC_GEN_TIMEOUT"), run_.configSecs(io, arena, home, "gen_timeout"), gl.default_timeout_s),
        gl.pick(idle_s, env("ZINC_GEN_IDLE"), run_.configSecs(io, arena, home, "gen_idle"), gl.default_idle_s),
    );
}

/// A flag zn serve does not know, or one without its value or with a bad one: say which.
fn badFlag(err: *std.Io.Writer, flag: []const u8, code: u8) u8 {
    const r = @import("cli_io.zig").badFlag(err, "serve", flag, "usage: zn serve [--model DIR] [--port 8080] [--spec N] [--mtp FILE] [--ram N | --lite]\n") catch return code;
    return if (r == 0) 0 else code;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, stdout: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    const usage = @backingInt(config.ExitCode.usage);
    var dir: ?[]const u8 = null;
    var ui_path: ?[]const u8 = null;
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    var port: u16 = @import("running.zig").servePort(io, arena, home); // ZINC_PORT, config.json
    var threads: usize = @import("../sys/os.zig").defaultThreads();
    var ctx: usize = 1 << 20;
    var ctx_given = false; // --ctx: kept as given, even past what a RAM budget holds
    const saved = wizard.loadDeviceConfig(io, home);
    var ascii_only = saved.ascii_only;
    if (saved.ctx > 0) ctx = @min(saved.ctx, config.Model.max_ctx); // chosen in the wizard (or the admin page); --ctx overrides
    var experts: ?[]const u8 = if (saved.experts().len > 0) try arena.dupe(u8, saved.experts()) else null;
    var spec_n: ?usize = null;
    var mtp_path: ?[]const u8 = if (saved.mtp == .on) try std.fmt.allocPrint(arena, "{s}/{s}/models/mtp.safetensors", .{ home, config.dataDirName(io, home) }) else null;
    var host = saved.host;
    var gpu_spec: gpu_opt.Spec = if (saved.cpu_only) .{ .mode = .off } else if (saved.n_ordinals > 0) .{ .mode = .on, .ordinal = saved.gpu_ordinal } else .{};
    var ascii_output = false;
    var grammar = true;
    var tools_on = true; // zn's own tools (docs/29); --no-tools: none anywhere
    var search_prefetch_on = false; // off by default; --search-prefetch: on
    var read_timeout_s: u32 = 60;
    var queue_timeout_s: u32 = 600;
    var n_sessions: usize = 3;
    var image_px: ?usize = null; // unset: vision_input.budget
    var conv_gb: ?u64 = null; // unset: a tenth of the disk's free space (conv_store.autoBudget)
    var conv_idle_min: u64 = conv_setup.default_idle_min;
    var compact_at: ?usize = null; // --compact-at: tokens; 0 off
    var gen_timeout_s: ?u64 = null; // --gen-timeout
    var gen_idle_s: ?u64 = null; // --gen-idle
    var api_key: ?[]const u8 = if (libc.getenv("ZINC_API_KEY")) |k| std.mem.span(k) else null;
    var knob_flags: vram_knobs.Knobs = .{}; // --vram-keep, --expert-cache-max
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--verbose")) {
            ui.verbose_flag = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--ascii-output")) {
            ascii_output = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--no-grammar")) {
            grammar = false;
            continue;
        }
        if (std.mem.eql(u8, a, "--tool-grammar")) { // constrain tool calls under tool_choice auto too
            @import("../tok/grammar_req.zig").auto_tools = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--no-tools")) {
            tools_on = false;
            continue;
        }
        if (std.mem.eql(u8, a, "--long-reserve")) { // long context's VRAM at startup (docs/35)
            engine.placement.want.long_reserve = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--search-prefetch")) {
            search_prefetch_on = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--no-search-prefetch")) {
            search_prefetch_on = false;
            continue;
        }
        if (std.mem.eql(u8, a, "--ascii-only")) {
            ascii_only = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--no-ascii-only")) {
            ascii_only = false;
            continue;
        }
        if (i + 1 >= args.len) return badFlag(err, a, usage);
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, a, "--host")) host = @import("../server/access.zig").parse4(v) orelse return badFlag(err, a, usage) else if (std.mem.eql(u8, a, "--model")) dir = v else if (std.mem.eql(u8, a, "--ui")) ui_path = v else if (std.mem.eql(u8, a, "--port")) port = std.fmt.parseInt(u16, v, 10) catch return badFlag(err, a, usage) else if (std.mem.eql(u8, a, "--threads")) threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return badFlag(err, a, usage)) else if (std.mem.eql(u8, a, "--ctx")) {
            ctx = std.fmt.parseInt(usize, v, 10) catch return badFlag(err, a, usage);
            if (ctx > (1 << 24)) return badFlag(err, a, usage);
            ctx_given = true;
        } else if (std.mem.eql(u8, a, "--kv-nvfp4-after")) engine.kv_room.nvfp4_after = engine.kv_room.parseAfter(v) orelse return badFlag(err, a, usage) else if (std.mem.eql(u8, a, "--gpu")) gpu_spec = gpu_opt.Spec.parse(v) orelse return badFlag(err, a, usage) else if (std.mem.eql(u8, a, "--experts")) experts = v else if (std.mem.eql(u8, a, "--spec")) spec_n = std.fmt.parseInt(usize, v, 10) catch return badFlag(err, a, usage) else if (std.mem.eql(u8, a, "--mtp")) mtp_path = v else if (std.mem.eql(u8, a, "--api-key")) api_key = v else if (std.mem.eql(u8, a, "--sessions")) n_sessions = std.math.clamp(std.fmt.parseInt(usize, v, 10) catch return badFlag(err, a, usage), 1, @import("../engine/batch_dev.zig").max_streams) else if (std.mem.eql(u8, a, "--queue-timeout")) queue_timeout_s = std.math.clamp(std.fmt.parseInt(u32, v, 10) catch return badFlag(err, a, usage), 1, 86400) else if (std.mem.eql(u8, a, "--read-timeout")) read_timeout_s = std.math.clamp(std.fmt.parseInt(u32, v, 10) catch return badFlag(err, a, usage), 1, 3600) else if (std.mem.eql(u8, a, "--image-max-pixels")) image_px = std.math.clamp(std.fmt.parseInt(usize, v, 10) catch return badFlag(err, a, usage), engine.image.min_pixels, engine.image.max_pixels) else if (std.mem.eql(u8, a, "--conv-budget")) conv_gb = std.fmt.parseInt(u64, v, 10) catch return badFlag(err, a, usage) else if (std.mem.eql(u8, a, "--conv-idle")) conv_idle_min = @max(1, std.fmt.parseInt(u64, v, 10) catch return badFlag(err, a, usage)) else if (std.mem.eql(u8, a, "--kv")) engine.kv_room.start_codec = engine.kv_room.codecOf(v) orelse return badFlag(err, a, usage) else if (std.mem.eql(u8, a, "--compact-at")) compact_at = std.fmt.parseInt(usize, v, 10) catch return badFlag(err, a, usage) else if (std.mem.eql(u8, a, "--vram-keep")) knob_flags.keep = vram_knobs.parse(v) orelse return badFlag(err, a, usage) else if (std.mem.eql(u8, a, "--expert-cache-max")) knob_flags.cache_max = vram_knobs.parse(v) orelse return badFlag(err, a, usage) else if (std.mem.eql(u8, a, "--gen-timeout")) gen_timeout_s = std.fmt.parseInt(u64, v, 10) catch return badFlag(err, a, usage) else if (std.mem.eql(u8, a, "--gen-idle")) gen_idle_s = std.fmt.parseInt(u64, v, 10) catch return badFlag(err, a, usage) else return badFlag(err, a, usage);
    }
    // the startup log: header, one row a stage, the ready line (--verbose: every line)
    ui.force_ascii = ascii_only or ascii_output;
    var filt: startup_ui.Filter = undefined;
    var filt_buf: [1024]u8 = undefined;
    filt.init(stdout, 1, &filt_buf);
    const out = filt.writer();
    filt.facts.cpu = @import("perf_env.zig").cpuName(arena, io);
    if (spec_n == 0 or saved.mtp == .off) mtp_path = null;
    const lookup_depth = spec_n orelse if (mtp_path == null) engine.spec.default_lookup_depth else 0;
    // the startup plan's knobs (placement.zig); ZINC_PLAN_DRY=1 only prints the plan
    engine.placement.want.ctx = ctx;
    if (engine.kv_room.start_codec) |sc| engine.placement.want.kv = switch (sc) {
        .bf16 => .bf16,
        .nvfp4 => .nvfp4,
        .int8 => .int8,
    };
    engine.placement.want.sessions = n_sessions;
    engine.placement.want.mtp = mtp_path != null;
    engine.placement.ram_free = slots.knownRam(io);
    if (saved.ram_mib > 0) engine.placement.ram_free = @min(engine.placement.ram_free orelse std.math.maxInt(u64), saved.ram_mib << 20);
    vram_cap = saved.vram_mib << 20;
    // a shared card: flag, else ZINC_*, else config.json (the plan below reads them)
    vram_knobs.started = vram_knobs.resolveFrom(knob_flags, saved);
    const knobs = vram_knobs.started.knobs;
    vram_knobs.apply(knobs);
    filt.facts.keep = knobs.keep;
    filt.facts.cache_max = knobs.cache_max;
    if (libc.getenv("ZINC_PLAN_DRY") != null) {
        try @import("plan.zig").dry(io, gpa, engine.placement.want, null, null, gpu_spec.mode != .off, stdout);
        return 0;
    }
    if (saved.mode == .multi_gpu and gpu_spec.mode != .off) try out.print("zn: the config asks for several GPUs; serve runs on one (GPU {d})\n", .{gpu_spec.ordinal});
    // default: where `zn pull` puts the checkpoint
    const model_dir = dir orelse try load.defaultModelDir(io, arena, home);

    // UI: --ui DIR, else the bundle compiled in, else <data dir>/ui (older installs), else the built-in page
    const bundle: ?*const ui_embed.Bundle = if (ui_embed.embedded.entries.len > 0) &ui_embed.embedded else null;
    const default_ui = try defaultUiDir(io, arena, home);
    const ui_dir: ?std.Io.Dir = if (ui_path == null and bundle != null) null else std.Io.Dir.cwd().openDir(io, ui_path orelse default_ui, .{}) catch |e| blk: {
        if (ui_path == null and e == error.FileNotFound) break :blk null;
        try err.print("zn serve: cannot open UI directory '{s}' ({s})\n", .{ ui_path orelse default_ui, @errorName(e) });
        try err.flush();
        return usage;
    };
    defer if (ui_dir) |d| d.close(io);
    try ui_embed.announce(out, if (bundle) |b| b.entries.len else 0, if (ui_dir != null) (ui_path orelse default_ui) else null, @import("build_info").commit);

    const sp = engine.startup;
    sp.begin();
    var ckpt = load.open(io, gpa, model_dir) catch |e| {
        try err.print("zn serve: cannot open checkpoint in '{s}' ({s}) {s}\n", .{ model_dir, @errorName(e), engine.diag.last });
        if (!@import("../zir/mount.zig").isPackage(io, model_dir)) try err.writeAll("zn serve: no model there: `zn pull` downloads the ready-made package (no 104 GiB checkpoint or quant run needed), or `zn setup` for the raw checkpoint\n");
        try @import("friendly.zig").explain(err, e, engine.diag.last, model_dir);
        try err.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    defer ckpt.deinit();
    filt.facts.model = load.modelName(model_dir);
    filt.facts.model_bytes = ckpt.file_bytes;
    engine.trunk_cache.source = &ckpt;
    sp.mark("open");
    const cfg_json = load.modelFile(io, arena, model_dir, &ckpt, &.{"config.json"}) orelse {
        try err.print("zn serve: no config.json in the model at '{s}'\n", .{model_dir});
        try err.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    var model = engine.Model.init(gpa, &ckpt, cfg_json) catch |e| {
        try err.print("zn serve: cannot load model: {s} ({s})\n", .{ @errorName(e), engine.diag.last });
        try err.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    defer model.deinit();
    // before the model (the tiers read its layers) and the mappings go: the idle refill, then
    // the tiers' driver and moves end (warm.stop cuts them short), as in chat
    defer idle_state.deinit();
    defer @import("../engine/xtier.zig").stop();
    defer engine.warm.stop();
    sp.mark("model");
    load.background = true;
    const xbytes = (load.useExperts(io, arena, &ckpt, &model, experts, out) catch |e| {
        // the loader's own line sits in the startup filter's buffer: out with it, and a reason
        out.flush() catch {};
        try err.print("zn serve: cannot use the experts file '{s}' ({s}); fix or clear \"experts\" in config.json or pass --experts\n", .{ experts orelse "(the default)", @errorName(e) });
        try err.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    }) orelse &.{};
    sp.mark("experts");
    // the RAM budget is split now: without --ctx the context is what its KV share holds, so
    // replies, compaction and /v1/models follow it (before the GPU plan reads want.ctx)
    const fit = engine.kv_room.budgetFit(&model);
    ctx = engine.kv_room.contextCap(ctx, ctx_given, fit);
    engine.placement.want.ctx = ctx;
    if (fit) |f| try fitLine(out, ctx, f, ctx_given);
    // after the experts: the row cache's size goes by the RAM they leave
    load.pleSetup(io, arena, &ckpt, &model, out) catch return @backingInt(config.ExitCode.usage);
    sp.mark("ple");
    const gpu = gpu_opt.setup(gpa, &model, gpu_spec, out) catch return @backingInt(config.ExitCode.usage);
    defer if (gpu) |g| g.deinit();
    // the trunk upload freed its host bytes (gpu_opt re-splits): the context follows
    if (!ctx_given) if (engine.kv_room.budgetFit(&model)) |f2| {
        ctx = engine.kv_room.contextCap(ctx, false, f2);
        engine.placement.want.ctx = ctx;
    };
    engine.warm.start(); // the experts into RAM while the rest loads and requests come
    model.preload(gpu);

    const tok_json = load.modelFile(io, arena, model_dir, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse {
        try err.print("zn serve: no tokenizer.json in '{s}'\n", .{model_dir});
        try err.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    sp.mark("tokenizer");

    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();
    var settings: slots.Settings = .{ .pool = pool, .max_context = ctx };
    // --spec N: draft up to N tokens a step by prompt lookup, verified in one batched pass
    // (ZINC_SPEC_TREE=1 with --mtp: lookup as a second branch beside MTP's, when greedy)
    if (mtp_path == null or libc.getenv("ZINC_SPEC_TREE") != null) settings.lookup_depth = lookup_depth;
    // --mtp FILE: the MTP head drafts instead, --spec N tokens a round (default 2)
    var mtp: @import("gen.zig").Mtp = .{};
    defer mtp.deinit(gpa);
    if (mtp_path) |path| {
        settings.speculative = mtp.load(io, gpa, &model, pool, gpu, path, spec_n orelse 0, &tok) catch |e| {
            try err.print("zn serve: cannot load MTP head '{s}': {s} ({s})\n", .{ path, @errorName(e), engine.diag.last });
            try err.flush();
            return @backingInt(config.ExitCode.pack_invalid);
        };
    }
    sp.mark("mtp");
    // long prompts' states go to ~/.zinc/cache, conversations to cache/conv, keyed to
    // these weights and experts file
    const variant = conv_setup.variant(&ckpt, &model, xbytes);
    settings.disk = .{ .io = io, .dir = try std.fmt.allocPrint(arena, "{s}/{s}/cache", .{ home, config.dataDirName(io, home) }), .variant = variant };
    settings.conv = try conv_setup.store(io, arena, gpa, home, variant, conv_gb);
    if (settings.conv) |cv| try out.print("zn serve: saved conversations and spilled prefixes: {d} GB budget ({s}, {s})\n", .{ cv.budget >> 30, cv.dir, if (cv.auto) "10% of the disk's free space, 2-20 GB" else "--conv-budget" });
    settings.gpu = gpu;
    // adaptive VRAM (docs/26 §11): a cache with no slots yet still made, to grow later
    const adapt_on = gpu != null and !(if (libc.getenv("ZINC_VRAM_ADAPT")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false);
    engine.xcache.keep_empty = adapt_on;
    @import("../engine/xfreq.zig").variant = variant; // the last session's counts seed the cache
    const dev = gpu_opt.devstep(gpa, gpu, &model, out);
    var ple_moved = try load.pleVram(gpa, io, pool, &model, gpu, out);
    defer ple_moved.deinit();
    if (mtp.head) |*h| h.decoder.embed = model.embed; // (loaded before the rows moved)
    // Windows keeps what the load touched (the mapped files' pages read for the VRAM copies,
    // the load's own buffers) in this process's working set, where it does not count as
    // available memory: ~16-20 GB with Qwen4-35B-A3B's experts all resident, so kv_room cut
    // replies to one token on a 32 GB machine. Give it back once, now.
    if (@import("builtin").os.tag == .windows) @import("../sys/win_mem.zig").trimWorkingSet();
    defer if (dev) |d| d.deinit();
    settings.dev = dev;
    // name big other VRAM users when the BUILT cache starts at 0 slots (not the plan's
    // number: devstep may have shrunk it, or kept it empty for the adapter to grow)
    const built_empty = if (dev) |d| (if (d.xc) |x| x.quota == 0 else true) else false;
    if (gpu != null and built_empty) {
        const vu = @import("vram_users.zig");
        const users = vu.topUsers(io, arena, 3);
        for (users) |u| {
            const nm = if (u.name.len > 0) u.name else "?";
            try out.print("zn serve: {s} (pid {d}) holds {d} MiB of VRAM; the expert cache starts at 0 slots and grows as VRAM frees\n", .{ nm, u.pid, u.mib });
        }
        if (vu.tip(users)) |t| try out.print("zn serve: tip: {s}\n", .{t});
        try out.flush();
    }
    const adapt = if (adapt_on) startAdapt(gpa, dev, &model) else null;
    defer if (adapt) |a| {
        hal.oom_hook = null;
        @import("../engine/xpf.zig").planner = null;
        @import("../engine/attn_dev.zig").grant = null;
        a.destroy();
    };
    sp.mark("devstep");
    if (ascii_output) {
        const allowed = try tok.asciiOutputIds(arena, model.cfg.vocab_size, model.cfg.eos_token_id);
        settings.output = try engine.RestrictedOutput.init(arena, allowed);
        try out.print("ascii-output: {d} of {d} tokens\n", .{ allowed.len, model.cfg.vocab_size });
        try out.flush();
    }

    // the vision encoder, if the model has one: loaded on the first image (ZINC_LAZY=0: now)
    var vis: ?engine.vision.Vision = null;
    var vis_lazy: ?engine.vision_lazy.Lazy = null;
    defer if (vis_lazy) |*l| l.deinit();
    if (std.json.parseFromSliceLeaky(std.json.Value, arena, cfg_json, .{}) catch null) |root| {
        if (engine.vision.VConfig.parse(root)) |vc| {
            if (engine.vision_lazy.eager()) vis = engine.vision.Vision.init(arena, &ckpt, vc) catch blk: {
                try out.print("zn serve: no vision encoder ({s}); images will be refused\n", .{engine.diag.last});
                break :blk null;
            } else vis_lazy = .{ .ckpt = &ckpt, .c = vc };
        }
    }
    // the tower's weights stay in VRAM when a full image and 1 GiB fit besides
    var vis_res: ?engine.vision_gpu.Resident = if (vis) |*v| (if (gpu) |g| engine.vision_gpu.Resident.init(gpa, g, v, (1 << 30) + engine.placement.keepBytes()) catch null else null) else null;
    defer if (vis_res) |*r| r.deinit(gpa);
    if (vis_res != null) try out.print("zn serve: the vision tower's weights stay in VRAM\n", .{});
    var image_cache: engine.vision_input.Cache = .{ .a = gpa };
    defer image_cache.deinit();
    sp.mark("vision");
    // the plan's share, else after the vision encoder: what is free now
    const planned = if (engine.ram_budget.current) |b| b.kv + b.sessions else if (engine.placement.current) |p| (if (p.ram != null) p.session_bytes else null) else null;
    const free_ram = if (saved.ram_mib > 0) @min(slots.availableRam(io), saved.ram_mib << 20) else slots.availableRam(io);
    const budget = planned orelse slots.defaultBudget(&model, ctx, n_sessions, free_ram);
    // shared prompt prefixes: a quarter of that, at least an agent's system prompt and tools
    const prefix_budget = @max(budget / 4, slots.perConversation(&model, @min(ctx, 32768)));
    const serial = libc.getenv("ZINC_SERIAL") != null;
    var prefixes = PrefixCache.init(gpa, prefix_budget); // ZINC_SERIAL's (the scheduler has one)
    defer prefixes.deinit();
    settings.turn = tok.special_to_id.get("<|im_start|>");
    prefixes.spill = settings.conv;
    const prefix_every: ?usize = if (std.c.getenv("ZINC_PREFIX_EVERY")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch null else null;
    if (prefix_every) |n| prefixes.every = n;
    if (serial) settings.prefixes = &prefixes;
    var sessions = try slots.Slots.init(gpa, &model, settings, n_sessions, budget);
    defer sessions.deinit();
    // the memory governor (docs/26 §5.1); ZINC_GOV=0: off
    var g = governor(arena, io, &model, &sessions, gpu != null, adapt);
    defer g.deinit();
    if (dev) |d| idle_state.unpin = .{ .ctx = d, .f = struct {
        fn f(p: *anyopaque) void {
            @as(*engine.devstep.Dev, @ptrCast(@alignCast(p))).dropXpf();
        }
    }.f };
    // continuous batching (drafts too: each slot its own MTP head, rounds batched);
    // ZINC_SERIAL=1 serves one request at a time instead
    const sched: ?*Scheduler = if (!serial)
        try Scheduler.create(gpa, io, &sessions, .{ .prefix_budget = prefix_budget, .prefix_every = prefix_every, .mtp = if (mtp.head) |*h| h else null, .conv_idle_ns = conv_idle_min * 60 * std.time.ns_per_s, .mem_wait_ms = @as(u64, queue_timeout_s) * 1000 })
    else
        null;
    defer if (sched) |s| s.destroy();
    sp.mark("slots");
    if (model.cfg.max_pos > 0 and ctx > model.cfg.max_pos) try out.print("zn serve: --ctx {d} is past the model's {d} positions (max_position_embeddings): beyond them it is untrained\n", .{ ctx, model.cfg.max_pos });
    try out.print("zn serve: {d} layers from {s}, {d} threads, context {d}, {d} sessions in {d} MiB{s}{s}{s}\n", .{ model.cfg.numLayers(), model_dir, threads, ctx, n_sessions, budget >> 20, if (ascii_only) ", ASCII-only input" else "", if (vis != null or vis_lazy != null) ", images on" else "", if (sched != null) ", batched" else "" });
    if (vis != null or vis_lazy != null) {
        if (image_px) |px| try out.print("zn serve: images resized to at most {d} pixels (--image-max-pixels), encoded on the GPU when its VRAM allows\n", .{px}) else try out.print("zn serve: images up to {d} pixels on the GPU ({d} on the CPU, less if the context is short; --image-max-pixels sets it)\n", .{ engine.image.max_pixels, engine.image.cpu_max_pixels });
    }
    // the vocab trie for constrained output (response_format, tool calls): built once
    var gv: ?Vocab = if (grammar) try Vocab.init(gpa, &tok, model.cfg.vocab_size) else null;
    defer if (gv) |*v| v.deinit();
    sp.mark("grammar");
    sp.report(out);
    filt.facts.ctx = ctx;
    filt.facts.sessions = n_sessions;
    filt.facts.mtp = mtp_path != null;
    filt.facts.batched = sched != null;
    filt.finish();
    // for `zn status` / `zn stop` (a stale file is noticed and removed there)
    const data = try std.fmt.allocPrint(arena, "{s}/{s}", .{ home, config.dataDirName(io, home) });
    std.Io.Dir.cwd().createDirPath(io, data) catch {};
    // written once the port is ours (a second server that fails to bind leaves it alone)
    const pid_file = try std.fmt.allocPrintSentinel(arena, "{s}/serve.pid", .{data}, 0);
    // zn's own tools (docs/29): the built-ins, files and workspaces under the data dir
    var store: tools.files.Store = .{ .root = data, .io = io };
    // web_search's backend: <data>/search.json (SearXNG, Brave, Tavily) first, then the keyless chain
    var search = tools.engines.load(arena, io, try std.fmt.allocPrint(arena, "{s}/search.json", .{data}));
    search.cache = try std.fmt.allocPrint(arena, "{s}/cache/searx-public.json", .{data});
    if (tools_on and search.backend != .ddg) try out.print("zn serve: web search through {s} (search.json)\n", .{tools.engines.name(search.backend)});
    var favicons_cache: tools.favicons.Cache = .{ .dir = try std.fmt.allocPrint(arena, "{s}/favicons", .{data}), .io = io };
    var prefetch_wire: ?tools.prefetch.Prefetch = if (search_prefetch_on) .{} else null;
    defer if (prefetch_wire) |*p| p.join();
    var warm_pool: tools.warm.Pool = .init(gpa, io);
    defer warm_pool.deinit();
    var rt: tools.Runtime = .{ .reg = .{ .gpa = gpa }, .env = .{ .io = io, .store = &store, .search = search, .favicons = &favicons_cache, .search_off = !search_prefetch_on, .prefetch = if (prefetch_wire) |*p| p else null, .warm = if (tools_on) &warm_pool else null } };
    defer rt.reg.deinit();
    try tools.builtins.addAll(&rt.reg);
    // the user's MCP servers (<data>/mcp.json, PUT /zinc/mcp): init starts none;
    // startMcp's catalog scan (addMcp) starts every enabled one now
    var mcps: ?tools.builtins.mcp.Manager = null;
    defer if (mcps) |*m| m.deinit();
    if (tools_on) try startMcp(arena, gpa, io, data, &rt.reg, &mcps, out);
    // Ctrl+C / SIGTERM from here on stop the server gracefully (sys/shutdown.zig)
    try shutdown.install();
    // the governor after the self-pipe exists: its poll only wakes on a Ctrl+C through it
    const gov_off = if (libc.getenv("ZINC_GOV")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
    if (!gov_off) g.start();
    if (g.thread != null) sessions.hook = g.hook();
    // the scheduler after the hook: its thread may take a slot the moment it runs
    if (sched) |s| try s.start();
    try @import("rss_check.zig").serveLine(out); // planned vs measured RSS (--ram)
    // the tools switch and mode for ZInC's clients come from /zinc/settings (settings.json)
    @import("../server/settings_api.zig").loadTools(io, home);
    @import("../tools/settings.zig").source = @import("../server/settings_api.zig").toolSettings;
    const cstore = try arena.create(@import("../server/conv_store.zig").Store);
    cstore.* = .{ .io = io, .dir = try @import("../server/conv_store.zig").Store.defaultDir(arena, io, home) };
    // stateless /v1 run_code workspaces: swept at start and hourly (docs/29)
    const Refs = struct {
        fn ids(c: *anyopaque, a: std.mem.Allocator) anyerror![]const []const u8 {
            const st: *@import("../server/conv_store.zig").Store = @ptrCast(@alignCast(c));
            const entries = try st.list(a, "");
            const names = try a.alloc([]const u8, entries.len);
            for (entries, names) |e, *o| o.* = e.id;
            return names;
        }
    };
    var gc: tools.workspace_gc.Job = .{ .gpa = gpa, .io = io, .data = data, .ctx = cstore, .referenced = Refs.ids };
    var gc_thread: ?std.Thread = if (tools_on) std.Thread.spawn(.{}, tools.workspace_gc.Job.run, .{&gc}) catch null else null;
    defer if (gc_thread) |t| {
        gc.done.store(true, .release);
        shutdown.wake();
        t.join();
    };
    const scfg: http.ServerConfig = .{
        .tools = if (tools_on) &rt else null,
        .io = io,
        .ui_dir = ui_dir,
        .ui_bundle = bundle,
        .max_tokens = 131072, // agents often send no limit; replies run long (thinking included)
        .host = host,
        .extra_host = if (saved.tailscale) @import("../server/access.zig").tailscaleAddr() else null,
        .port = port,
        .pid_file = pid_file,
        .read_timeout_ms = read_timeout_s * 1000,
        .queue_timeout_ms = queue_timeout_s * 1000,
        .api_key = if (api_key) |k| (if (k.len > 0) k else null) else @import("running.zig").storedKey(io, arena, try std.fmt.allocPrint(arena, "{s}/{s}", .{ home, config.dataDirName(io, home) })),
        .capture_dir = @import("../server/capture.zig").dirFromEnv(),
        .model_path = model_dir,
        .tensors_loaded = ckpt.map.count(),
        .model_file_bytes = ckpt.file_bytes,
        .slots = &sessions,
        .scheduler = sched,
        .governor = if (g.thread != null) &g else null,
        .tokenizer = &tok,
        .chat = .{ .ascii_only = ascii_only, .stable_effort = true },
        .vision = if (vis) |*v| v else null,
        .image_max_pixels = image_px,
        .image_cache = &image_cache,
        .vision_lazy = if (vis_lazy) |*l| l else null,
        .vision_resident = if (vis_res) |*r| r else null,
        .grammar = grammar,
        .grammar_vocab = if (gv) |*v| v else null,
        .experts_mode = load.experts_mode,
        .conv_store = cstore,
        .compact = .{ .at = compact_at orelse @import("../server/compact.zig").defaultAt(fit), .provisional = compact_at == null },
        .gen_limit = genLimit(io, arena, home, gen_timeout_s, gen_idle_s),
        .home = home,
        .restart = if (@import("../sys/os.zig").windows) null else restart,
        .default_sample = sampleDefaults(arena, load.modelFile(io, arena, model_dir, &ckpt, &.{"generation_config.json"})),
        .machine = @import("../server/runtime_info.zig").machine(arena, io, if (gpu != null) gpuFacts(arena) else null) catch "",
    };
    // the prefix new chats start with (system prompt, tools): prefilled or read from disk
    // while serve takes requests (the scheduler runs it when idle); ZINC_WARM=0: off
    if (sched != null) @import("../server/warm_prompt.zig").kick(scfg) else @import("../server/warm_prompt.zig").now(scfg);
    const clean = try http.serve(gpa, scfg, out);
    // stopped (sys/shutdown.zig): streams ended at their next token, the queue got 503s;
    // the scheduler and the governor stop, then conversations are saved until a second
    // before the watchdog's forced exit (5 s after the signal)
    if (sched) |s| s.stop();
    g.halt();
    if (gc_thread) |t| { // the GC thread joined now, not in a defer after the saves
        gc_thread = null;
        gc.done.store(true, .release);
        shutdown.wake();
        t.join();
    }
    const open = sessions.unsaved();
    if (open > 0) {
        try out.print("zn serve: saving {d} conversation(s)\n", .{open});
        try out.flush();
        const left = sessions.saveAll();
        if (left > 0) try out.print("zn serve: {d} conversation(s) not saved (out of time)\n", .{left});
    }
    // the warmed system prompt to disk, after the conversations (saving one that extends it
    // would supersede the file): a restart reads it back instead of prefilling. The
    // scheduler was stopped above, so its saver's queue is drained and closed: this
    // spill runs synchronously (or the serial cache's helper is never started).
    if (sched) |s| s.cache.spillPinned() else prefixes.spillPinned();
    _ = libc.unlink(pid_file); // ours: only reached after a successful bind
    if (restart_pending.load(.acquire)) { // POST /zinc/admin/restart: the same stop, then exec
        try out.writeAll("zn serve: restarting\n");
        try out.flush();
        warm_pool.stopScopes(); // scopes must not survive the exec into the new image
        reexec();
        try out.writeAll("zn serve: restart failed (exec)\n");
    }
    // a reply still holds the model, or the watchdog is near: skip the frees (the OS takes
    // it all back)
    if (!clean or shutdown.overdue()) {
        try out.writeAll(if (clean) "zn serve: out of time; exiting without cleanup\n" else "zn serve: a request did not stop in time; exiting without cleanup\n");
        try out.flush();
        shutdown.exit(0);
    }
    return 0;
}

/// POST /zinc/admin/restart: the graceful stop a signal starts (turns end at their next
/// token and are stored, conversations saved), then run() execs this binary again with
/// the same arguments minus the flags the admin page owns (config.json supplies them).
fn restart() void {
    restart_pending.store(true, .release);
    shutdown.request(); // the accept loop sees it within its 1 s poll
}

var restart_pending: std.atomic.Value(bool) = .init(false);

fn reexec() void {
    const os = @import("../sys/os.zig");
    var buf: [64 << 10]u8 = undefined;
    const cmd = os.cmdline(&buf) orelse return;
    var mem: [64 << 10]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&mem);
    const argv = restartArgv(fba.allocator(), cmd) catch return;
    var eb: [std.fs.max_path_bytes]u8 = undefined;
    if (os.windows) return; // serve --restart re-execs itself (not on Windows: no exec)
    _ = libc.execve(if (os.darwin) (os.selfExe(&eb) orelse return).ptr else "/proc/self/exe", argv.ptr, @ptrCast(libc.environ));
}

/// NUL-separated argv without --host, --ctx, --experts and --mtp (and their values).
pub fn restartArgv(a: std.mem.Allocator, cmdline: []const u8) ![:null]?[*:0]const u8 {
    var out: std.ArrayList(?[*:0]const u8) = .empty;
    var it = std.mem.splitScalar(u8, std.mem.trimEnd(u8, cmdline, "\x00"), 0);
    while (it.next()) |arg| {
        const flags = [_][]const u8{ "--host", "--ctx", "--experts", "--mtp" };
        const owned = for (flags) |f| (if (std.mem.eql(u8, arg, f)) break true) else false;
        if (owned) {
            _ = it.next();
            continue;
        }
        const joined = for (flags) |f| (if (std.mem.startsWith(u8, arg, f) and arg.len > f.len and arg[f.len] == '=') break true) else false;
        if (joined) continue; // --host=x
        try out.append(a, (try a.dupeSentinel(u8, arg, 0)).ptr);
    }
    return out.toOwnedSliceSentinel(a, null);
}

test "restart drops the flags the admin page owns" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const argv = try restartArgv(arena.allocator(), "zn\x00serve\x00--ctx\x0032768\x00--port\x009000\x00--host\x000.0.0.0\x00--mtp\x00x\x00--host=1.2.3.4\x00--ctx=9\x00");
    try std.testing.expectEqual(@as(usize, 4), argv.len);
    try std.testing.expectEqualStrings("--port", std.mem.span(argv[2].?));
    try std.testing.expectEqualStrings("9000", std.mem.span(argv[3].?));
}

/// The GPU serve runs on, for the system prompt's runtime block.
fn gpuFacts(arena: std.mem.Allocator) ?@import("../server/runtime_info.zig").Gpu {
    const d = hal.Backend.info() orelse return null;
    return .{ .name = arena.dupe(u8, d.nameSlice()) catch return null, .vram = d.vram_total };
}

/// Config "vram_mib": the governor sees at most this much VRAM free (0: no cap).
var vram_cap: u64 = 0;

/// Starts the servers in `<data>/mcp.json` (read once: a PUT applies on restart) and
/// registers their tools; one that fails to start is reported and has no tools.
fn startMcp(arena: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, data: []const u8, reg: *tools.tool.Registry, slot: *?tools.builtins.mcp.Manager, out: *std.Io.Writer) !void {
    const mcp = tools.builtins.mcp;
    const user = try mcp.config.load(arena, io, try std.fmt.allocPrint(arena, "{s}/mcp.json", .{data}));
    const cfgs = try mcp.config.withProject(arena, io, user);
    if (cfgs.len == 0) return;
    slot.* = try mcp.Manager.init(gpa, io, cfgs);
    const m = &slot.*.?;
    try tools.builtins.addMcp(reg, arena, m);
    for (cfgs) |c| if (c.enabled) if (m.status(c.name)) |e| try out.print("zn serve: MCP server {s} did not start: {s}\n", .{ c.name, @errorName(e) });
    try out.print("zn serve: {d} MCP server(s), {d} tools\n", .{ cfgs.len, countMcp(reg) });
}

fn countMcp(reg: *const tools.tool.Registry) usize {
    var n: usize = 0;
    for (reg.list.items) |t| n += @intFromBool(std.mem.startsWith(u8, t.name, "mcp__"));
    return n;
}

/// The memory governor over the PLE row caches, the slots and the experts if locked or floored.
/// The adapter over the device step's expert cache (null: no cache, or it failed).
/// Borrowing is opt-in (placement.fromEnv: any ZINC_MIRROR_BORROW but "0").
fn mirrorBorrow() bool {
    return engine.placement.want.fromEnv().borrow;
}

fn startAdapt(gpa: std.mem.Allocator, dev: ?*engine.devstep.Dev, model: *const engine.Model) ?*engine.xadapt.Adapt {
    const x = (dev orelse return null).xc orelse return null;
    var nres: usize = 0;
    while (nres < x.layers and x.resident(nres)) nres += 1;
    const keep = engine.xadapt.keepFor();
    const a = engine.xadapt.Adapt.create(gpa, x, model, nres, .{ .headroom = keep }) catch return null;
    a.setCap(vram_cap);
    std.debug.print("zn: VRAM keep {d} MiB free for other programs ({s})\n", .{ keep >> 20, if (engine.placement.keepSet() != null) "set: vram keep" else if (hal.displayOn()) |d| (if (d) "a display runs on this GPU" else "no display") else "display unknown" });
    if (engine.placement.cacheMax()) |c| std.debug.print("zn: VRAM experts at most {d} MiB (set: expert cache max)\n", .{c >> 20});
    engine.xadapt.active = a;
    hal.oom_hook = engine.xadapt.oomHook;
    @import("../engine/xpf.zig").planner = engine.xadapt.xpfGrant;
    // borrowing is opt-in: ZINC_MIRROR_BORROW=1 only (=0 is off, placement.fromEnv)
    if (mirrorBorrow()) {
        engine.xadapt.borrow = true;
        @import("../engine/attn_dev.zig").grant = engine.xadapt.mirrorGrant;
    }
    return a;
}

fn governor(arena: std.mem.Allocator, io: std.Io, model: *engine.Model, sessions: *slots.Slots, has_gpu: bool, adapt: ?*engine.xadapt.Adapt) gov.Governor {
    var caches: std.ArrayList(*ple.RowCache) = .empty;
    for (model.layers) |*l| if (l.ple) |*p| if (ple.cacheOf(p)) |c| {
        if (std.mem.indexOfScalar(*ple.RowCache, caches.items, c) == null) caches.append(arena, c) catch {};
    };
    const S = struct {
        fn setBudget(p: *anyopaque, b: usize) void {
            const sl: *slots.Slots = @ptrCast(@alignCast(p));
            sl.setBudget(b);
        }
        fn setTier(_: *anyopaque, b: u64) void {
            if (engine.xtier.current) |t| t.setBudget(b);
        }
        fn vram() ?u64 {
            const free = (hal.Backend.memInfo() orelse return null).free;
            return if (vram_cap > 0) @min(free, vram_cap) else free;
        }
    };
    return gov.Governor.init(io, .{
        .caches = caches.items,
        .slots_ctx = sessions,
        .set_budget = S.setBudget,
        .budget = sessions.budget,
        .tier_ctx = sessions,
        .set_tier = if (engine.xtier.current != null) S.setTier else null,
        .tier_budget = if (engine.xtier.current) |t| t.budget.load(.acquire) else 0,
        .experts = if (std.mem.eql(u8, load.experts_mode, "locked") or load.floor_cg != null) load.experts_bytes else null,
        .floor_cg = load.floor_cg,
        .floor = load.floor_bytes,
        .vram_free = if (has_gpu) S.vram else null,
        .vram_keep = gov.Governor.headroom_bytes, // 512 MiB: matches the shrink watermark (gov/vram)
        .vram_adapt = if (adapt) |a| a.hook() else null,
        .trunk_retry = if (gpu_opt.pending.missing > 0) gpu_opt.retryPending else null,
        .idle = blk: {
            idle_state = .{ .caches = caches.items };
            break :blk &idle_state;
        },
        .idle_release_ms = @import("../gov/idle.zig").releaseMs(),
    });
}

var idle_state: @import("../gov/idle.zig").Idle = .{};

test {
    _ = vram_knobs;
    _ = @import("serve_stop_test.zig");
    _ = @import("serve_conv_test.zig");
    _ = @import("serve_prefix_test.zig");
}

test "mirror borrowing is opt-in: =0 off, =1 on, unset off" {
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const prev = std.c.getenv("ZINC_MIRROR_BORROW");
    var prev_buf: [9]u8 = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const prev_s: ?[]const u8 = if (prev) |p| std.mem.span(p)[0..@min(8, std.mem.span(p).len)] else null;
    if (prev_s) |s| @memcpy(prev_buf[0..s.len], s);
    defer _ = blk: {
        if (prev_s != null) break :blk c_env.setenv("ZINC_MIRROR_BORROW", @as([*:0]const u8, @ptrCast(&prev_buf)), 1) else break :blk c_env.unsetenv("ZINC_MIRROR_BORROW");
    };
    _ = c_env.setenv("ZINC_MIRROR_BORROW", "0", 1);
    try std.testing.expect(!mirrorBorrow());
    _ = c_env.setenv("ZINC_MIRROR_BORROW", "1", 1);
    try std.testing.expect(mirrorBorrow());
    _ = c_env.unsetenv("ZINC_MIRROR_BORROW");
    try std.testing.expect(!mirrorBorrow());
}

test "serve takes the shared-card VRAM flags (a bad value is named)" {
    var ar = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer ar.deinit();
    var out: std.Io.Writer.Allocating = .init(ar.allocator());
    defer out.deinit();
    var err: std.Io.Writer.Allocating = .init(ar.allocator());
    defer err.deinit();
    // known flags with good values: the next one is the unknown
    try std.testing.expectEqual(@as(u8, 1), try run(std.testing.io, std.testing.allocator, ar.allocator(), &.{ "--vram-keep", "3G", "--expert-cache-max", "1024", "--bogus" }, &out.writer, &err.writer));
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "unknown flag '--bogus'") != null);
    err.clearRetainingCapacity();
    _ = try run(std.testing.io, std.testing.allocator, ar.allocator(), &.{ "--vram-keep", "lots" }, &out.writer, &err.writer);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "--vram-keep") != null);
}

test "a bad flag is named, not a silent exit" {
    var buf: [256]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expectEqual(@as(u8, 2), badFlag(&w, "--prot", 2));
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "--prot") != null);
}

test "the default UI directory follows the data directory" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    // Windows: always %LOCALAPPDATA%/zinc (config.dataDirName), no dot and no legacy .q4z
    if (@import("builtin").os.tag == .windows) return std.testing.expect(std.mem.endsWith(u8, try defaultUiDir(io, a, home), "/zinc/ui"));
    try std.testing.expect(std.mem.endsWith(u8, try defaultUiDir(io, a, home), "/.zinc/ui"));
    try tmp.dir.createDirPath(io, ".q4z");
    try std.testing.expect(std.mem.endsWith(u8, try defaultUiDir(io, a, home), "/.q4z/ui"));
    try tmp.dir.createDirPath(io, ".zinc");
    try std.testing.expect(std.mem.endsWith(u8, try defaultUiDir(io, a, home), "/.zinc/ui"));
}

test "serve: an unknown flag names the flag, shows usage, exits nonzero" {
    var ar = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer ar.deinit();
    var out: std.Io.Writer.Allocating = .init(ar.allocator());
    defer out.deinit();
    var err: std.Io.Writer.Allocating = .init(ar.allocator());
    defer err.deinit();
    const code = try run(std.testing.io, std.testing.allocator, ar.allocator(), &.{"--bogus"}, &out.writer, &err.writer);
    try std.testing.expectEqual(@as(u8, 1), code);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "zn serve: unknown flag '--bogus'\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "usage: zn serve ") != null);
}
