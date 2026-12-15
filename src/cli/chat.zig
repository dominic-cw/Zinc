//! `zn chat`: an interactive chat REPL on one engine session (each turn prefills only what
//! is new), or one reply with --prompt or piped stdin.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const config = @import("../config.zig");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const wizard = @import("wizard.zig");
const gpu_opt = @import("gpu_opt.zig");
const load = @import("load.zig");
const ui = @import("../sys/ui.zig");
const startup_ui = @import("startup_ui.zig");
const serve = @import("serve.zig");
const Mtp = @import("gen.zig").Mtp;
const turn = @import("chat/turn.zig");
const repl = @import("chat/repl.zig");
const term = @import("chat/term.zig");
const loop = @import("chat/loop.zig");
const cmds = @import("chat/commands.zig");
const Remote = @import("chat/remote.zig").Remote;
const running = @import("running.zig");
const autostart = @import("autostart.zig");
const friendly = @import("friendly.zig");
const conv_setup = @import("conv_setup.zig");
const Store = @import("../server/conv_store.zig").Store;
const instructions_zig = @import("chat/instructions.zig");
const headless_zig = @import("chat/headless.zig");
const hc = @import("hclient.zig");
const tools_mod = @import("../tools/tools.zig");

pub const usage_text =
    \\usage: zn chat [--local] [--model DIR] [--experts FILE|none] [--gpu auto|off|N] [--threads N]
    \\               [--ctx N] [--kv-nvfp4-after N|never]
    \\               [--mtp FILE [--spec N]] [--system TEXT] [--think auto|off|low|medium|high|xhigh|N]
    \\               [--temp T] [--top-p P] [--top-k K] [--presence P] [--frequency P] [--repetition R] [--seed N] [--max-tokens N]
    \\               [--prompt TEXT [--image FILE]] [--show-thinking] [--no-color] [--ascii-only] [--verbose]
    \\               [--resume [ID]]
    \\  Headless (harness-only, never on /v1 turns): -p TEXT runs one task and exits
    \\  (exit 0 on a final answer, non-zero on error/timeout); -p - reads the prompt
    \\  from stdin. With a `zn serve` running, -p uses it as a harness turn (one model
    \\  in RAM, not two); with none it loads the model locally.
    \\  --output-format text|json|stream-json, --max-turns N, --allowed-tools a,b, --cwd DIR,
    \\  --timeout SEC (0: no timeout). Headless runs zn's built-in tools and MCP servers
    \\  (docs/29); --allowed-tools restricts them. JSON is one object; stream-json one event per line.
    \\  --prompt TEXT (not -p) is a plain one-shot with no tools; with stdin piped, it is
    \\  appended to --prompt. Otherwise an interactive session: /help lists the commands.
    \\  A running `zn serve` answers if there is one (its port: ZINC_PORT or the config);
    \\  --local, or any engine flag (--model ... --spec), loads the model here instead.
    \\  Conversations are saved with the server's (~/.zinc/conversations); --resume continues
    \\  the latest or ID, /history lists them. /instructions lists the AGENTS.md/CLAUDE.md
    \\  files loaded at start, which join the system prompt after Zinc's own (docs/16).
    \\
;

const Opts = struct {
    dir: ?[]const u8 = null,
    experts: ?[]const u8 = null,
    gpu: gpu_opt.Spec = .{},
    threads: usize = 1,
    ctx: usize = 1 << 20, // a cap: KV grows as used
    ctx_given: bool = false, // --ctx: kept as given, even past what a RAM budget holds
    mtp: ?[]const u8 = null,
    spec: usize = 0,
    prompt: ?[]const u8 = null,
    image: ?[]const u8 = null,
    system: ?[]const u8 = null,
    think: ?[]const u8 = null,
    temp: ?[]const u8 = null,
    top_p: ?[]const u8 = null,
    top_k: ?[]const u8 = null,
    presence: ?[]const u8 = null,
    frequency: ?[]const u8 = null,
    repetition: ?[]const u8 = null,
    seed: ?[]const u8 = null,
    max: ?[]const u8 = null,
    show_thinking: bool = false,
    no_color: bool = false,
    ascii_only: bool = false,
    /// --local or an engine flag: load the model in this process
    local: bool = false,
    /// --resume [ID]: continue a saved conversation ("": the latest)
    resume_id: ?[]const u8 = null,
    /// Headless (harness-only): --output-format text|json|stream-json.
    out_format: headless_zig.Format = .text,
    /// --max-turns N (0: the loop default, 8 steps)
    max_turns: usize = 0,
    /// --allowed-tools a,b (null: every registered tool; "" the empty list: none)
    allowed_tools: ?[]const u8 = null,
    /// --cwd DIR: the directory instructions load from (absolute path); null: the cwd
    cwd: ?[]const u8 = null,
    /// --timeout SEC (fraction allowed; 0: no timeout)
    timeout_s: f64 = 0,
    /// --no-tools: offer no built-ins (headless only)
    no_tools: bool = false,
    /// `-p` (not `--prompt`): the headless tool-loop task; `--prompt` stays a
    /// plain one-shot. Never auto-starts a server (route() below).
    via_dash_p: bool = false,
};

/// -p never auto-starts a server; --prompt may (item 8, friendly-errors).
fn shouldAutostart(o: Opts) bool {
    return !o.local and !o.via_dash_p;
}

fn parseArgs(io: std.Io, home: []const u8, args: []const []const u8) ?Opts {
    const saved = wizard.loadDeviceConfig(io, home);
    var o: Opts = .{ .threads = @import("../sys/os.zig").defaultThreads(), .ascii_only = saved.ascii_only };
    if (saved.ctx > 0) o.ctx = saved.ctx;
    if (saved.cpu_only) o.gpu = .{ .mode = .off } else if (saved.n_ordinals > 0) o.gpu = .{ .mode = .on, .ordinal = saved.gpu_ordinal };
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const flags = .{ .{ "--show-thinking", "show_thinking" }, .{ "--no-color", "no_color" }, .{ "--ascii-only", "ascii_only" }, .{ "--local", "local" }, .{ "--no-tools", "no_tools" } };
        var hit = false;
        inline for (flags) |f| if (std.mem.eql(u8, a, f[0])) {
            @field(o, f[1]) = true;
            hit = true;
        };
        if (std.mem.eql(u8, a, "--verbose")) {
            ui.verbose_flag = true;
            hit = true;
        }
        if (std.mem.eql(u8, a, "--no-ascii-only")) {
            o.ascii_only = false;
            hit = true;
        }
        if (hit) continue;
        if (std.mem.eql(u8, a, "--resume")) { // its ID is optional
            const has_id = i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "--");
            o.resume_id = if (has_id) args[i + 1] else "";
            i += @intFromBool(has_id);
            continue;
        }
        if (std.mem.eql(u8, a, "-p")) { // -p TEXT: one task and exit; -p - reads stdin
            if (i + 1 >= args.len) return null;
            i += 1;
            o.prompt = args[i];
            o.via_dash_p = true;
            continue;
        }
        if (i + 1 >= args.len) return null;
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, a, "--output-format")) {
            o.out_format = headless_zig.parseFormat(v) orelse return null;
            continue;
        }
        if (std.mem.eql(u8, a, "--max-turns")) {
            o.max_turns = std.fmt.parseInt(usize, v, 10) catch return null;
            continue;
        }
        if (std.mem.eql(u8, a, "--allowed-tools")) {
            o.allowed_tools = v;
            continue;
        }
        if (std.mem.eql(u8, a, "--cwd")) {
            o.cwd = v;
            continue;
        }
        if (std.mem.eql(u8, a, "--timeout")) {
            o.timeout_s = std.fmt.parseFloat(f64, v) catch return null;
            continue;
        }
        const strs = .{
            .{ "--model", "dir" },             .{ "--experts", "experts" }, .{ "--mtp", "mtp" },           .{ "--prompt", "prompt" },
            .{ "--image", "image" },           .{ "--system", "system" },   .{ "--think", "think" },       .{ "--temp", "temp" },
            .{ "--top-p", "top_p" },           .{ "--top-k", "top_k" },     .{ "--presence", "presence" }, .{ "--frequency", "frequency" },
            .{ "--repetition", "repetition" }, .{ "--seed", "seed" },       .{ "--max-tokens", "max" },
        };
        inline for (strs) |f| if (std.mem.eql(u8, a, f[0])) {
            @field(o, f[1]) = v;
            hit = true;
        };
        if (hit) {
            if (std.mem.eql(u8, a, "--model") or std.mem.eql(u8, a, "--experts") or std.mem.eql(u8, a, "--mtp")) o.local = true;
            continue;
        }
        o.local = true; // the rest configure the engine
        if (std.mem.eql(u8, a, "--gpu")) o.gpu = gpu_opt.Spec.parse(v) orelse return null else if (std.mem.eql(u8, a, "--threads")) o.threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return null) else if (std.mem.eql(u8, a, "--ctx")) {
            o.ctx = std.fmt.parseInt(usize, v, 10) catch return null;
            o.ctx_given = true;
        } else if (std.mem.eql(u8, a, "--kv-nvfp4-after")) engine.kv_room.nvfp4_after = engine.kv_room.parseAfter(v) orelse return null else if (std.mem.eql(u8, a, "--kv")) engine.kv_room.start_codec = engine.kv_room.codecOf(v) orelse return null else if (std.mem.eql(u8, a, "--spec")) o.spec = std.fmt.parseInt(usize, v, 10) catch return null else return null;
    }
    return o;
}

/// Where a `zn chat` invocation goes. `-p` is the headless task: with a server
/// running it uses the server as a harness turn (one model in RAM, not two;
/// the conversations API is harness-mode, see server/turn_mode.zig), without
/// one it loads the model locally. `--prompt` and piped stdin are plain
/// one-shots the server may answer; anything else is interactive (or the
/// server's REPL). run() acts on this: no dead decision function.
pub const Route = enum { headless_remote, headless_local, one_shot_remote_or_local, interactive };
pub fn route(o: Opts, in_tty: bool, server_running: bool) Route {
    if (o.via_dash_p) return if (server_running and !o.local) .headless_remote else .headless_local;
    if (o.prompt != null or !in_tty) return .one_shot_remote_or_local;
    return .interactive;
}

test "audit2: -p uses a running server as a harness turn, else loads locally" {
    var o: Opts = .{};
    try std.testing.expectEqual(Route.interactive, route(o, true, false));
    try std.testing.expectEqual(Route.one_shot_remote_or_local, route(o, false, true));
    o.prompt = "hi";
    try std.testing.expectEqual(Route.one_shot_remote_or_local, route(o, true, true)); // --prompt: server OK, plain
    try std.testing.expectEqual(Route.one_shot_remote_or_local, route(o, true, false));
    o.via_dash_p = true;
    try std.testing.expectEqual(Route.headless_remote, route(o, true, true)); // -p with a server: harness turn on it
    try std.testing.expectEqual(Route.headless_local, route(o, false, false)); // -p alone: load locally
    try std.testing.expectEqual(Route.headless_remote, route(o, false, true));
    o.prompt = "-";
    try std.testing.expectEqual(Route.headless_remote, route(o, false, true));
    o.local = true;
    try std.testing.expectEqual(Route.headless_local, route(o, false, true)); // --local wins over the server
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, stdout: *std.Io.Writer, stderr: *std.Io.Writer) !u8 {
    // Ctrl+C during load/generation: clean stop (exit 130), no stack trace; a second
    // Ctrl+C exits at once (sys/shutdown.zig's watchdog). Installed early so the
    // model load below is covered too; the REPL's raw-mode editor handles its own.
    @import("../sys/shutdown.zig").install() catch {};
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const o = parseArgs(io, home, args) orelse return @import("cli_io.zig").badFlagFromArgsKnown(stderr, "chat", args, usage_text, &.{ "--show-thinking", "--no-color", "--ascii-only", "--local", "--no-tools", "--verbose", "--no-ascii-only", "--resume", "-p", "--output-format", "--max-turns", "--allowed-tools", "--cwd", "--timeout", "--model", "--experts", "--mtp", "--prompt", "--image", "--system", "--think", "--temp", "--top-p", "--top-k", "--presence", "--frequency", "--repetition", "--seed", "--max-tokens", "--gpu", "--threads", "--ctx", "--kv-nvfp4-after", "--kv", "--spec" });
    const in_tty = term.isTty(0);
    const out_tty = term.isTty(1);
    const headless = o.via_dash_p; // -p only: --prompt stays a plain one-shot
    const one_shot = o.prompt != null or !in_tty;
    if (!one_shot and !out_tty) {
        try stderr.writeAll("zn chat: stdout is not a terminal; give --prompt or pipe the message in\n");
        try stderr.flush();
        return @backingInt(config.ExitCode.usage);
    }
    // one-shot: only the reply on stdout; loading chatter and the status line on stderr
    ui.force_ascii = o.ascii_only;
    ui.no_color = o.no_color;
    var filt: startup_ui.Filter = undefined;
    var filt_buf: [1024]u8 = undefined;
    filt.init(if (one_shot) stderr else stdout, if (one_shot) 2 else 1, &filt_buf);
    const log = filt.writer();
    var message: []const u8 = o.prompt orelse "";
    if (!in_tty and !std.mem.eql(u8, message, "-")) { // -p -: stdin is the prompt (headless reads it)
        var buf: [4096]u8 = undefined;
        var r = std.Io.File.stdin().reader(io, &buf);
        const piped = try r.interface.allocRemaining(arena, .limited(64 << 20));
        const p = std.mem.trim(u8, piped, " \t\r\n");
        if (p.len > 0) message = if (message.len > 0) try std.fmt.allocPrint(arena, "{s}\n\n{s}", .{ message, p }) else p;
    }
    if (one_shot and std.mem.trim(u8, message, " \t\r\n").len == 0 and !std.mem.eql(u8, message, "-")) {
        try stderr.writeAll("zn chat: empty message\n");
        try stderr.flush();
        return @backingInt(config.ExitCode.usage);
    }
    const ctx: Ctx = .{ .io = io, .gpa = gpa, .arena = arena, .home = home, .o = o, .one_shot = one_shot, .out_tty = out_tty, .message = message, .stdout = stdout, .stderr = stderr };
    // the route decides (route() above): -p never auto-starts a server (uses a
    // running one as a harness turn, else loads locally); --prompt may.
    const target = running.target(io, arena, home);
    const server_up = !o.local and running.probe(arena, target.port) != null;
    switch (route(o, in_tty, server_up)) {
        .headless_remote => {
            try log.writeAll("zn chat: -p runs on the running server (harness turn)\n");
            try log.flush();
            return remoteHeadless(ctx, target);
        },
        .headless_local => {
            try log.writeAll("zn chat: -p runs on the local engine (no server running)\n");
            try log.flush();
        },
        .one_shot_remote_or_local, .interactive => {
            if (!o.local) {
                if (server_up) return remote(ctx, target);
                // no server: start one (progress below), unless -p (handled above)
                const model_dir_auto = o.dir orelse (load.defaultModelDir(io, arena, home) catch null);
                if (model_dir_auto) |md| {
                    if (try autostart.ensureServer(io, arena, home, target, md, log, stderr, .{})) {
                        if (running.probe(arena, target.port) != null) return remote(ctx, target);
                    } else {
                        try stderr.writeAll("zn chat: run `zn doctor` to see what to fix, then try again\n");
                        try stderr.flush();
                        return @backingInt(config.ExitCode.refused_resource);
                    }
                }
                try log.writeAll("zn chat: no server running; loading the model in this process\n");
                try log.flush();
            }
        },
    }

    const model_dir = o.dir orelse try load.defaultModelDir(io, arena, home);
    engine.placement.want.ctx = o.ctx;
    if (engine.kv_room.start_codec) |sc| engine.placement.want.kv = switch (sc) {
        .bf16 => .bf16,
        .nvfp4 => .nvfp4,
        .int8 => .int8,
    };
    engine.startup.begin();
    var ckpt: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, arena, model_dir, &ckpt, log) catch |e| {
        try log.flush();
        _ = friendly.explain(stderr, e, engine.diag.last, model_dir) catch {};
        try stderr.writeAll("zn chat: run `zn doctor` to see what to fix\n");
        try stderr.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    defer ckpt.deinit();
    filt.facts.model = load.modelName(model_dir);
    filt.facts.model_bytes = ckpt.file_bytes;
    filt.facts.cpu = @import("perf_env.zig").cpuName(arena, io);
    defer model.deinit();
    defer @import("../engine/xtier.zig").stop(); // its driver ends before the unmap (after warm.stop)
    defer engine.warm.stop(); // before the mappings go
    engine.startup.mark("model");
    load.background = true;
    engine.warm.quiet = true; // a line would land in the middle of the display
    const xbytes = load.useExperts(io, arena, &ckpt, &model, o.experts, log) catch |e| {
        try log.flush();
        _ = friendly.explain(stderr, e, engine.diag.last, model_dir) catch {};
        try stderr.writeAll("zn chat: run `zn doctor` to see what to fix\n");
        try stderr.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    engine.startup.mark("experts");
    // under a RAM budget (zn chat runs local then) the context is what its KV share holds
    const fit = engine.kv_room.budgetFit(&model);
    const ctx_cap = engine.kv_room.contextCap(o.ctx, o.ctx_given, fit);
    engine.placement.want.ctx = ctx_cap; // before the GPU plan
    @import("../server/friendly_err.zig").ctx_from_ram = fit != null and !o.ctx_given and ctx_cap == fit.?;
    const pool = try engine.Pool.create(gpa, io, o.threads);
    defer pool.destroy();
    var session = try engine.Session.init(gpa, &model, pool);
    defer session.deinit();
    session.max_context = ctx_cap;
    // a /load-ed or repeated long conversation comes back from disk; this one goes there at exit
    session.conv = try conv_setup.store(io, arena, gpa, home, conv_setup.variant(&ckpt, &model, xbytes orelse &.{}), null);
    defer session.saveConv();
    var seed_bytes: [8]u8 = undefined;
    io.random(&seed_bytes);
    session.prng = .init(@bitCast(seed_bytes));
    const gpu = gpu_opt.setup(gpa, &model, o.gpu, log) catch return @backingInt(config.ExitCode.usage);
    defer if (gpu) |g| g.deinit();
    if (!o.ctx_given) if (engine.kv_room.budgetFit(&model)) |f2| {
        session.max_context = engine.kv_room.contextCap(o.ctx, false, f2);
    };
    engine.warm.start();
    session.st.gpu = gpu;
    model.preload(gpu);
    const dev = gpu_opt.devstep(gpa, gpu, &model, log);
    defer if (dev) |d| d.deinit();
    filt.finish();
    session.st.dev = dev;
    session.st.trunk = dev;
    const tok_json = load.modelFile(io, arena, model_dir, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse {
        try log.print("zn chat: no tokenizer.json in '{s}': the checkpoint is incomplete; re-download it with `zn pull --run` (or `zn setup`), then `zn doctor`\n", .{model_dir});
        try log.flush();
        _ = friendly.explain(stderr, error.FileNotFound, engine.diag.last, model_dir) catch {};
        try stderr.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    var mtp: Mtp = .{};
    defer mtp.deinit(gpa);
    if (o.mtp) |path| {
        session.speculative = mtp.load(io, gpa, &model, pool, gpu, path, o.spec, &tok) catch |e| {
            try log.print("zn chat: cannot load MTP head '{s}': {s} ({s})\n", .{ path, @errorName(e), engine.diag.last });
            try log.flush();
            _ = friendly.explain(stderr, e, engine.diag.last, path) catch {};
            try stderr.writeAll("zn chat: run `zn doctor` to see what to fix\n");
            try stderr.flush();
            return @backingInt(config.ExitCode.pack_invalid);
        };
    } else if (o.spec > 0) session.lookup = try engine.spec.Lookup.init(gpa, o.spec, .{});
    engine.startup.mark("mtp");

    var vis: ?engine.vision.Vision = null;
    const cfg_json = load.modelFile(io, arena, model_dir, &ckpt, &.{"config.json"}) orelse "{}";
    if (std.json.parseFromSliceLeaky(std.json.Value, arena, cfg_json, .{}) catch null) |root| {
        if (engine.vision.VConfig.parse(root)) |vc| vis = engine.vision.Vision.init(arena, &ckpt, vc) catch null;
    }
    engine.startup.mark("vision");
    engine.startup.report(log);

    var eng: turn.Engine = .{
        .gpa = gpa,
        .session = &session,
        .tok = &tok,
        .vision = if (vis) |*v| v else null,
        .pool = pool,
        .params = serve.sampleDefaults(arena, load.modelFile(io, arena, model_dir, &ckpt, &.{"generation_config.json"})),
        .ascii_only = o.ascii_only,
    };
    if (libc.getenv("ZINC_CHAT_MARKS")) |v| eng.keep = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 3;
    defer eng.deinit();
    var c = ctx.chat(.{ .local = &eng });
    defer c.deinit();
    c.info = .{
        .model = model_dir,
        .experts = if (load.isPackage(&ckpt)) "from the package" else if (xbytes != null) load.expertsPath(io, arena, o.experts) orelse "?" else "none (BF16)",
        .trunk = if (gpu == null) "CPU" else if (dev != null) "GPU (resident decode)" else "GPU (per-matvec)",
        .mtp = o.mtp != null,
    };
    if (headless) {
        // -p with no server: one task on the local engine with zn's tools
        // (agent_turn.zig); --output-format honored. With a server, run()
        // routed to remoteHeadless above and never loads a model here.
        return ctx.driveHeadless(&c, &eng, &tok, &model);
    }
    return ctx.drive(&c);
}

/// What the local and the remote chat share.
const Ctx = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    home: []const u8,
    o: Opts,
    one_shot: bool,
    out_tty: bool,
    message: []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,

    fn chat(x: Ctx, b: repl.Backend) repl.Chat {
        var c = repl.Chat.init(x.gpa, x.io, b, x.stdout, !x.o.no_color and term.fancy(1));
        if (x.one_shot) { // only the reply on stdout
            c.log = x.stderr;
            c.log_color = false;
        }
        c.disp.show_thinking = x.o.show_thinking;
        c.disp.width = if (x.out_tty) term.width(1) else 80;
        c.disp.tty = x.out_tty;
        c.notify = true;
        // saved with the server's conversations (not plain one-shot replies)
        if (!x.one_shot or x.o.resume_id != null) if (x.arena.create(Store)) |st| {
            st.* = .{ .io = x.io, .dir = Store.defaultDir(x.arena, x.io, x.home) catch return c };
            c.store = st;
        } else |_| {};
        return c;
    }

    /// Load the project instructions (AGENTS.md/CLAUDE.md, instructions.zig) for this
    /// session: --cwd or the process cwd, from the git root to it, plus the user's own.
    fn loadInstructions(x: Ctx, c: *repl.Chat) !void {
        const cwd = x.o.cwd orelse blk: {
            var buf: [4096]u8 = undefined;
            _ = libc.getcwd(&buf, buf.len) orelse return;
            break :blk try x.arena.dupe(u8, std.mem.sliceTo(&buf, 0));
        };
        const got = try instructions_zig.load(x.arena, x.io, x.home, cwd);
        c.instructions = .{ .labels = got.labels, .text = got.text };
        // a server cannot tell repo files from the user's own system text: say so
        if (c.eng == .remote) c.eng.remote.project_instructions = instructions_zig.fromProject(got.labels);
        try c.setSystemText(c.system_user);
    }

    /// Headless (harness-only): one task on the local engine with zn's tools, in the
    /// --output-format shape. Exit 0 on a final answer, non-zero on error/timeout.
    fn driveHeadless(x: Ctx, c: *repl.Chat, eng: *turn.Engine, tok: *bpe.Tokenizer, model: *engine.Model) !u8 {
        _ = model;
        _ = tok;
        // flags' settings (and a --resume), then the instructions on top
        if (try x.applyFlagSettings(c)) |code| return code;
        try x.loadInstructions(c);
        if (x.o.image) |path| {
            try c.attach(path);
            if (c.image == null) return @backingInt(config.ExitCode.usage);
        }
        return headless_zig.run(x, c, eng);
    }

    /// The --system/--think/... settings, as drive does (shared by both paths).
    fn applyFlagSettings(x: Ctx, c: *repl.Chat) !?u8 {
        // settings from flags go through the same parser as the slash commands
        const pairs = .{ .{ "system", x.o.system }, .{ "think", x.o.think }, .{ "temp", x.o.temp }, .{ "top_p", x.o.top_p }, .{ "top_k", x.o.top_k }, .{ "presence", x.o.presence }, .{ "frequency", x.o.frequency }, .{ "repetition", x.o.repetition }, .{ "seed", x.o.seed }, .{ "max", x.o.max } };
        c.quiet = true;
        inline for (pairs) |p| if (p[1]) |v| {
            const cmd = cmds.parse(try std.fmt.allocPrint(x.arena, "/{s} {s}", .{ p[0], v })).?;
            if (cmd == .bad) {
                try x.stderr.print("zn chat: --{s}: {s}\n", .{ p[0], cmd.bad });
                try x.stderr.flush();
                return @backingInt(config.ExitCode.usage);
            }
            _ = try c.run(cmd);
        };
        c.quiet = false;
        if (x.o.resume_id) |id| try @import("chat/saved.zig").resumeFrom(c, id);
        return null;
    }

    /// Flags' settings, then one reply or the interactive session.
    fn drive(x: Ctx, c: *repl.Chat) !u8 {
        if (try x.applyFlagSettings(c)) |code| return code;
        try x.loadInstructions(c);
        if (x.one_shot) {
            if (x.o.image) |path| {
                try c.attach(path);
                if (c.image == null) return @backingInt(config.ExitCode.usage);
            }
            return loop.oneShot(c, x.message);
        }
        try c.banner();
        const hist_path = try std.fmt.allocPrint(x.arena, "{s}/{s}/chat_history", .{ x.home, config.dataDirName(x.io, x.home) });
        try loop.interactive(c, hist_path);
        return 0;
    }
};

/// A client of the running server: its model, slots and prefix cache.
fn remote(x: Ctx, t: running.Target) !u8 {
    var r = Remote.init(x.gpa, x.arena, t.port, t.key) catch |e| {
        try x.stderr.print("zn chat: the server at port {d} refused: {s}{s}; run `zn doctor` to see what to fix\n", .{ t.port, @errorName(e), if (e == error.Unauthorized) " (set ZINC_API_KEY)" else "" });
        try x.stderr.flush();
        return 1;
    };
    var c = x.chat(.{ .remote = &r });
    defer c.deinit();
    c.info = .{ .model = if (r.model_path.len > 0) r.model_path else "(server)" };
    return x.drive(&c);
}

/// `zn chat -p` against a running server: one harness turn (the conversations
/// API classifies as harness in server/turn_mode.zig, so the server adds its
/// prompt, tools and guard exactly as for a local -p) in the chosen
/// --output-format. The local project instructions fold into the turn's
/// settings.instructions (same harness-only place the web UI puts them). The
/// server's own tool approval mode decides; --allowed-tools cannot name tools
/// the server does not offer, and the names it does are only ever offered.
fn remoteHeadless(x: Ctx, t: running.Target) !u8 {
    const a = x.arena;
    const io = x.io;
    const deadline = headless_zig.Deadline.init(io, x.o.timeout_s);
    // the local instructions, loaded exactly as a local -p loads them;
    // --system prepends to them below
    var instructions: []const u8 = "";
    var from_project = false; // the repo's files (not only the user's own): the turn starts tainted
    {
        const cwd = x.o.cwd orelse blk: {
            var buf: [4096]u8 = undefined;
            _ = libc.getcwd(&buf, buf.len) orelse break :blk x.home;
            break :blk try a.dupe(u8, std.mem.sliceTo(&buf, 0));
        };
        const got = try instructions_zig.load(a, io, x.home, cwd);
        instructions = got.text;
        from_project = instructions_zig.fromProject(got.labels);
    }
    // the message: -p - already resolved to stdin text in run(); only a bare
    // "-" reaching here means stdin was never read
    var message: []const u8 = x.message;
    if (std.mem.eql(u8, message, "-")) {
        var buf: [4096]u8 = undefined;
        var r = std.Io.File.stdin().reader(io, &buf);
        message = try r.interface.allocRemaining(a, .limited(64 << 20));
    }
    const msg = std.mem.trim(u8, message, " \t\r\n");
    if (msg.len == 0) {
        try x.stderr.writeAll("zn chat: empty message\n");
        try x.stderr.flush();
        return @backingInt(config.ExitCode.usage);
    }
    // a fresh conversation just for this task (stored server-side, as chat does)
    const created = hc.fetch(a, "POST", t.port, "/zinc/conversations", t.key, "{}", 10) catch |e| {
        try x.stderr.print("zn chat: the server refused a new conversation: {s}\n", .{@errorName(e)});
        return 1;
    };
    if (created.status == 401) {
        try x.stderr.writeAll("zn chat: the server refused: Unauthorized (set ZINC_API_KEY)\n");
        return 1;
    }
    if (created.status != 200) {
        try x.stderr.print("zn chat: the server refused a new conversation (status {d})\n", .{created.status});
        return 1;
    }
    const cid = blk: {
        const v = std.json.parseFromSliceLeaky(std.json.Value, a, created.body, .{}) catch break :blk null;
        if (v != .object) break :blk null;
        const idv = v.object.get("id") orelse break :blk null;
        break :blk if (idv == .string) idv.string else null;
    } orelse {
        try x.stderr.writeAll("zn chat: the server's reply named no conversation\n");
        return 1;
    };
    // the turn's settings: the user's flags, the local instructions folded in,
    // tools gated by --no-tools (the server's saved settings still apply)
    var settings: std.json.ObjectMap = .empty;
    if (instructions.len > 0) try settings.put(a, "instructions", .{ .string = instructions });
    if (from_project) try settings.put(a, "project_instructions", .{ .bool = true });
    if (x.o.no_tools) try settings.put(a, "tools", .{ .bool = false });
    if (x.o.system) |s| try settings.put(a, "instructions", .{ .string = try std.fmt.allocPrint(a, "{s}\n\n{s}", .{ s, instructions }) });
    if (x.o.think) |th| {
        // --think maps to the server's thinking names (auto/off/low/medium/high/xhigh)
        const lv = @import("../tok/think_level.zig").parse(th) orelse {
            try x.stderr.print("zn chat: --think: {s}\n", .{th});
            return @backingInt(config.ExitCode.usage);
        };
        const name: []const u8 = switch (lv) {
            .auto => "auto",
            .off => "off",
            .tokens => |n| if (n <= 255) "low" else if (n <= 1024) "medium" else if (n <= 8192) "high" else "xhigh",
        };
        try settings.put(a, "thinking", .{ .string = name });
    }
    // stream the turn, rendering in the chosen format; the deadline stops the
    // request by hanging up (the server ends the turn, keeps the partial reply)
    var hl: headless_zig.Headless = .{ .fmt = x.o.out_format, .out = x.stdout, .gpa = x.gpa };
    defer hl.refused.deinit(x.gpa);
    var acc: RemoteAcc = .{ .hl = &hl, .deadline = deadline, .io = io, .port = t.port, .key = t.key };
    acc.a = acc.arena_state.allocator();
    const body = blk: {
        var outer: std.json.ObjectMap = .empty;
        try outer.put(a, "content", .{ .string = msg });
        try outer.put(a, "settings", .{ .object = settings });
        break :blk try std.json.Stringify.valueAlloc(a, std.json.Value{ .object = outer }, .{});
    };
    const path = try std.fmt.allocPrint(a, "/zinc/conversations/{s}/messages", .{cid});
    const fd = hc.connect(t.port, 600) orelse {
        try x.stderr.writeAll("zn chat: the server stopped answering\n");
        return 1;
    };
    defer _ = libc.close(fd);
    try hc.send(a, fd, "POST", t.port, path, t.key, body);
    acc.run(fd) catch |e| {
        if (deadline.expired(io)) {
            const usage = headless_zig.Usage{ .prompt = acc.prompt, .reused = acc.reused, .tokens = acc.tokens };
            if (hl.refused.items.len > 0) try hl.noteRefused(x.stderr);
            if (x.o.out_format != .text) try hl.finish(acc.text.items, acc.reasoning.items, usage, .timeout);
            try x.stderr.writeAll("zn chat: timeout\n");
            return 1;
        }
        try x.stderr.print("zn chat: {s}\n", .{@errorName(e)});
        return 1;
    };
    defer acc.deinit();
    const oc: headless_zig.Outcome = if (deadline.expired(io)) .timeout else if (acc.truncated) .truncated else if (acc.failed) .error_reply else .ok;
    const usage = headless_zig.Usage{ .prompt = acc.prompt, .reused = acc.reused, .tokens = acc.tokens, .prefill_ns = acc.prefill_ns, .decode_ns = acc.decode_ns, .truncated = oc == .truncated };
    if (hl.refused.items.len > 0) try hl.noteRefused(x.stderr);
    if (x.o.out_format != .text) try hl.finish(acc.text.items, acc.reasoning.items, usage, oc);
    return if (oc == .ok) 0 else 1;
}

/// Reading a conversations turn's SSE reply for remoteHeadless: deltas to the
/// headless sink, timings/zinc events to the usage and outcome. Hanging up on
/// the deadline ends the turn server-side (its /stop semantics: the partial
/// reply is kept); the client just stops reading.
const RemoteAcc = struct {
    hl: *headless_zig.Headless,
    deadline: headless_zig.Deadline,
    io: std.Io,
    arena_state: std.heap.ArenaAllocator = .init(std.heap.page_allocator),
    a: std.mem.Allocator = undefined,
    text: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    prompt: usize = 0,
    reused: usize = 0,
    tokens: usize = 0,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    truncated: bool = false,
    failed: bool = false,
    err_msg: []const u8 = "",
    /// The server, for answering a tool_approval (deny: nobody here can ask).
    port: u16 = 0,
    key: ?[]const u8 = null,
    deny: *const fn (r: *RemoteAcc, id: []const u8, conv: []const u8) void = postDeny,

    /// POST /zinc/tools/approve with "deny": the server refuses the call now (the
    /// model sees why) instead of waiting out its approval timeout (10 min). A 404
    /// is a wait not registered yet (the event goes out first): try again shortly.
    fn postDeny(r: *RemoteAcc, id: []const u8, conv: []const u8) void {
        const body = std.json.Stringify.valueAlloc(r.a, .{ .conversation = conv, .id = id, .decision = "deny" }, .{}) catch return;
        for (0..40) |_| {
            const resp = hc.fetch(r.a, "POST", r.port, "/zinc/tools/approve", r.key, body, 10) catch return;
            if (resp.status != 404) return;
            @import("../tools/approvals.zig").sleepMs(50);
        }
    }

    fn deinit(r: *RemoteAcc) void {
        r.text.deinit(r.a);
        r.reasoning.deinit(r.a);
        r.arena_state.deinit();
    }

    fn run(r: *RemoteAcc, fd: libc.fd_t) !void {
        var pending: std.ArrayList(u8) = .empty;
        defer pending.deinit(r.a);
        var buf: [8192]u8 = undefined;
        var head = false;
        var status: u16 = 0;
        while (true) {
            if (r.deadline.expired(r.io)) return error.Timeout;
            var pfd = [1]libc.pollfd{.{ .fd = fd, .events = libc.POLL.IN, .revents = 0 }};
            if (libc.poll(&pfd, 1, 100) == 0) continue;
            const n = libc.read(fd, &buf, buf.len);
            if (n <= 0) break;
            try pending.appendSlice(r.a, buf[0..@intCast(n)]);
            if (!head) {
                const at = std.mem.indexOf(u8, pending.items, "\r\n\r\n") orelse continue;
                status = hc.status(pending.items);
                if (status == 401) return error.Unauthorized;
                if (status != 200) return error.ServerRefused;
                head = true;
                pending.replaceRangeAssumeCapacity(0, at + 4, &.{});
            }
            while (std.mem.indexOf(u8, pending.items, "\n\n")) |end| {
                const done = try r.event(pending.items[0..end]);
                pending.replaceRangeAssumeCapacity(0, end + 2, &.{});
                if (done) return;
            }
        }
        if (!head) return error.ServerRefused;
        return error.StreamEnded;
    }

    fn event(r: *RemoteAcc, ev: []const u8) !bool {
        var lines = std.mem.splitScalar(u8, ev, '\n');
        var is_zinc = false;
        while (lines.next()) |l| {
            if (std.mem.startsWith(u8, l, "event: zinc")) is_zinc = true;
            if (std.mem.startsWith(u8, l, "data: ")) {
                const d = l[6..];
                if (std.mem.eql(u8, d, "[DONE]")) return true;
                const v = std.json.parseFromSliceLeaky(std.json.Value, r.a, d, .{}) catch continue;
                if (v != .object) continue;
                if (is_zinc) {
                    // tool_start/tool_end ride as zinc events: forward them in
                    // stream-json (the headless sink writes the line). A
                    // tool_approval (the server's manual mode, or the injection
                    // gate in any mode) nobody here can answer: deny it at once,
                    // as a local headless run refuses such a call, and go on
                    const typ = v.object.get("type") orelse .null;
                    if (typ == .string and std.mem.eql(u8, typ.string, "tool_approval")) {
                        const id = v.object.get("id") orelse .null;
                        const conv = v.object.get("conversation") orelse .null;
                        if (id == .string) r.deny(r, id.string, if (conv == .string) conv.string else "");
                        // named in `refused` and the stderr note, as a local -p does (B6)
                        const name = v.object.get("name") orelse .null;
                        if (name == .string) try r.hl.refused.append(r.hl.gpa, try r.a.dupe(u8, name.string));
                        continue;
                    }
                    if (r.hl.fmt == .stream_json) try r.hl.sink().send(.{ .zinc = d });
                    continue;
                }
                if (v.object.get("error")) |e| {
                    r.failed = true;
                    if (e == .object) if (e.object.get("message")) |m| if (m == .string) {
                        r.err_msg = m.string;
                    };
                    continue;
                }
                if (v.object.get("timings")) |t| if (t == .object) r.timings(t.object);
                const ch = v.object.get("choices") orelse continue;
                if (ch != .array or ch.array.items.len == 0 or ch.array.items[0] != .object) continue;
                const c = ch.array.items[0].object;
                if (c.get("finish_reason")) |f| if (f == .string and std.mem.eql(u8, f.string, "length")) {
                    r.truncated = true;
                };
                const delta = c.get("delta") orelse continue;
                if (delta != .object) continue;
                if (delta.object.get("reasoning_content")) |t| if (t == .string) {
                    try r.reasoning.appendSlice(r.a, t.string);
                    try r.hl.sink().send(.{ .reasoning = t.string });
                };
                if (delta.object.get("content")) |t| if (t == .string) {
                    try r.text.appendSlice(r.a, t.string);
                    if (r.hl.fmt == .stream_json) try r.hl.sink().send(.{ .content = t.string });
                };
            }
        }
        return false;
    }

    fn timings(r: *RemoteAcc, t: std.json.ObjectMap) void {
        const num = struct {
            fn f(v: ?std.json.Value) ?f64 {
                const x = v orelse return null;
                return switch (x) {
                    .float => |fl| fl,
                    .integer => |iv| @floatFromInt(iv),
                    else => null,
                };
            }
            fn asUsize(v: ?std.json.Value) usize {
                const x = f(v) orelse return 0;
                return @intFromFloat(@max(0, x));
            }
        };
        const new: usize = num.asUsize(t.get("prompt_n"));
        r.reused = num.asUsize(t.get("cache_n"));
        r.prompt = new + r.reused;
        r.tokens = num.asUsize(t.get("predicted_n"));
        const pms = num.f(t.get("prompt_ms")) orelse 0;
        const dms = num.f(t.get("predicted_ms")) orelse 0;
        r.prefill_ns = @intFromFloat(@max(0, pms * 1e6));
        r.decode_ns = @intFromFloat(@max(0, dms * 1e6));
    }
};

test "remote -p: a tool_approval is denied at once, not left to the server's timeout" {
    const Rec = struct {
        var calls: usize = 0;
        var id_ok = false;
        var conv_ok = false;
        fn deny(_: *RemoteAcc, id: []const u8, conv: []const u8) void {
            calls += 1;
            id_ok = std.mem.eql(u8, id, "t1");
            conv_ok = std.mem.eql(u8, conv, "c9");
        }
    };
    Rec.calls = 0;
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var hl: headless_zig.Headless = .{ .fmt = .text, .out = &w, .gpa = std.testing.allocator };
    defer hl.refused.deinit(std.testing.allocator);
    var acc: RemoteAcc = .{ .hl = &hl, .deadline = .{}, .io = std.testing.io, .deny = Rec.deny };
    acc.a = acc.arena_state.allocator();
    defer acc.deinit();
    // the conversations SSE carries zinc events as plain JSON
    try std.testing.expect(!try acc.event("event: zinc\ndata: {\"type\":\"tool_approval\",\"id\":\"t1\",\"name\":\"mcp__x__y\",\"args\":{},\"conversation\":\"c9\"}"));
    try std.testing.expectEqual(@as(usize, 1), Rec.calls);
    try std.testing.expect(Rec.id_ok and Rec.conv_ok);
    // and it is named, so the json `refused` and the stderr note are not empty (B6)
    try std.testing.expectEqual(@as(usize, 1), hl.refused.items.len);
    try std.testing.expectEqualStrings("mcp__x__y", hl.refused.items[0]);
    try std.testing.expect(!acc.failed); // the model sees the refusal; the run goes on
    _ = try acc.event("event: zinc\ndata: {\"type\":\"tool_start\",\"id\":\"t2\"}");
    try std.testing.expectEqual(@as(usize, 1), Rec.calls); // only approvals are answered
}

test "item 8: -p never auto-starts; --prompt may" {
    var o: Opts = .{};
    try std.testing.expect(shouldAutostart(o));
    try std.testing.expectEqual(Route.interactive, route(o, true, false));
    o.prompt = "hi";
    try std.testing.expect(shouldAutostart(o)); // --prompt: a server may be started
    try std.testing.expectEqual(Route.one_shot_remote_or_local, route(o, true, true));
    o.via_dash_p = true;
    try std.testing.expect(!shouldAutostart(o)); // -p: running server or local load, never autostart
    try std.testing.expectEqual(Route.headless_remote, route(o, true, true));
    try std.testing.expectEqual(Route.headless_local, route(o, true, false));
    o.local = true;
    try std.testing.expect(!shouldAutostart(o));
}
test {
    _ = @import("chat/text.zig");
    _ = @import("chat/keys.zig");
    _ = @import("chat/term.zig");
    _ = @import("chat/editor.zig");
    _ = @import("chat/history.zig");
    _ = @import("chat/view.zig");
    _ = @import("chat/render.zig");
    _ = @import("chat/wrap.zig");
    _ = @import("chat/stats.zig");
    _ = @import("chat/live.zig");
    _ = @import("chat/diag.zig");
    _ = @import("chat/display.zig");
    _ = @import("chat/commands.zig");
    _ = @import("chat/convo.zig");
    _ = @import("chat/saved.zig");
    _ = @import("chat/chat_test.zig");
    _ = @import("chat/ctl_chat_test.zig");
    _ = @import("chat/remote.zig");
    _ = @import("running.zig");
    _ = @import("hclient.zig");
    _ = @import("chat/notify.zig");
    _ = @import("chat/instructions.zig");
    _ = @import("chat/headless.zig");
    _ = @import("chat/agent_turn.zig");
    _ = @import("chat/tools.zig");
    _ = @import("chat/files.zig");
    _ = @import("chat/pty.zig");
}

test "chat: an unknown flag names the flag, shows usage, exits nonzero" {
    var err: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer err.deinit();
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const code = try run(std.testing.io, std.testing.allocator, &.{"--bogus"}, &out.writer, &err.writer);
    try std.testing.expectEqual(@as(u8, 1), code);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "zn chat: unknown flag '--bogus'\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "usage: zn chat ") != null);
}
