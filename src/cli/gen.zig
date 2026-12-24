const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const config = @import("../config.zig");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const sampler = @import("../tok/sampler.zig");
const chat = @import("../tok/chat.zig");
const ascii = @import("../tok/ascii.zig");
const wizard = @import("wizard.zig");
const pyjson = @import("../tok/pyjson.zig");
const gpu_opt = @import("gpu_opt.zig");
const load = @import("load.zig");
const shutdown = @import("../sys/shutdown.zig");
const think_level = @import("../tok/think_level.zig");
const think_budget = @import("../engine/think_budget.zig");

pub const usage = "usage: zn gen [--model DIR] [--prompt TEXT | --user TEXT] [--prompt-file FILE] [--max-tokens N] [--threads N] [--ctx N] [--spec N] [--mtp FILE | --dflash DIR | --drafter FILE] [--gpu auto|off|N] [--experts FILE] [--think LEVEL] [--kv CODEC] [--kv-nvfp4-after N|never] [--ascii-only | --no-ascii-only] [--ascii-output] [--ram N | --lite]\n";

test "gen: --help prints usage and returns 0" {
    const testing = std.testing;
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try testing.expectEqual(@as(u8, 0), try run(testing.io, testing.allocator, &.{"--help"}, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn gen ") != null);
}

fn seconds(io: std.Io, since: std.Io.Timestamp) f64 {
    const ns = since.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    return @as(f64, @floatFromInt(ns)) / 1e9;
}

/// `zn gen --model <dir> (--prompt <raw text> | --user <chat message>) [--max-tokens N] [--think auto|off|low|medium|high|xhigh|N] [--spec N] [--mtp FILE | --dflash DIR | --drafter FILE] [--ascii-only | --no-ascii-only] [--ascii-output]`
/// ZINC_DFLASH_MIX=1 with --dflash: lookup, the DFlash2 drafter and (with --mtp) the MTP
/// head as sources mixed each round (spec_mix.zig).
/// Greedy completion from the original safetensors weights or a ZIR package.
/// With --user, --think caps the thinking (think_level.zig; default auto) within --max-tokens.
pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    return runWith(io, gpa, args, out, null);
}

fn runWith(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer, lookup_adapt: ?bool) !u8 {
    const saved_current = engine.placement.current;
    const saved_mtp = engine.placement.mtp_pending;
    const saved_cap = @import("../engine/attn_dev.zig").max_cap;
    const saved_ram = engine.placement.ram_free;
    const saved_ttft = engine.ttft.enabled;
    defer {
        engine.placement.current = saved_current;
        engine.placement.mtp_pending = saved_mtp;
        @import("../engine/attn_dev.zig").max_cap = saved_cap;
        engine.placement.ram_free = saved_ram;
        engine.ttft.enabled = saved_ttft;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var dir: ?[]const u8 = null;
    var prompt: []const u8 = "The capital of France is";
    var max_tokens: usize = 32;
    var user: ?[]const u8 = null;
    var threads: usize = @import("../sys/os.zig").defaultThreads();
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    var ascii_only = wizard.loadDeviceConfig(io, home).ascii_only;
    var gpu_spec: gpu_opt.Spec = .{};
    var experts: ?[]const u8 = null;
    var ascii_output = false;
    var spec_n: ?usize = null;
    var mtp_path: ?[]const u8 = null;
    var dflash_dir: ?[]const u8 = null;
    var drafter_path: ?[]const u8 = null;
    var ctx: usize = 1 << 20;
    var think: think_level.Level = .auto;
    var i: usize = 0;
    while (i < args.len) {
        if (std.mem.eql(u8, args[i], "--ascii-output")) {
            ascii_output = true;
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--ascii-only")) {
            ascii_only = true;
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--no-ascii-only")) {
            ascii_only = false;
            i += 1;
            continue;
        }
        if (i + 1 >= args.len) return @import("cli_io.zig").badFlag(out, "gen", args[i], usage);
        if (std.mem.eql(u8, args[i], "--model")) dir = args[i + 1] else if (std.mem.eql(u8, args[i], "--user")) user = args[i + 1] else if (std.mem.eql(u8, args[i], "--prompt")) prompt = args[i + 1] else if (std.mem.eql(u8, args[i], "--prompt-file")) {
            prompt = std.Io.Dir.cwd().readFileAlloc(io, args[i + 1], arena, .limited(16 * 1024 * 1024)) catch |e| {
                try out.print("zn gen: cannot read --prompt-file '{s}': {s}\n", .{ args[i + 1], @errorName(e) });
                try out.flush();
                return @backingInt(config.ExitCode.usage);
            };
        } else if (std.mem.eql(u8, args[i], "--max-tokens")) max_tokens = std.fmt.parseInt(usize, args[i + 1], 10) catch return @import("cli_io.zig").badFlag(out, "gen", args[i], usage) else if (std.mem.eql(u8, args[i], "--threads")) threads = @max(1, std.fmt.parseInt(usize, args[i + 1], 10) catch return @import("cli_io.zig").badFlag(out, "gen", args[i], usage)) else if (std.mem.eql(u8, args[i], "--gpu")) gpu_spec = gpu_opt.Spec.parse(args[i + 1]) orelse return @import("cli_io.zig").badFlag(out, "gen", args[i], usage) else if (std.mem.eql(u8, args[i], "--experts")) experts = args[i + 1] else if (std.mem.eql(u8, args[i], "--spec")) spec_n = std.fmt.parseInt(usize, args[i + 1], 10) catch return @import("cli_io.zig").badFlag(out, "gen", args[i], usage) else if (std.mem.eql(u8, args[i], "--mtp")) mtp_path = args[i + 1] else if (std.mem.eql(u8, args[i], "--dflash")) dflash_dir = args[i + 1] else if (std.mem.eql(u8, args[i], "--drafter")) drafter_path = args[i + 1] else if (std.mem.eql(u8, args[i], "--think")) think = think_level.parse(args[i + 1]) orelse return @import("cli_io.zig").badFlag(out, "gen", args[i], usage) else if (std.mem.eql(u8, args[i], "--ctx")) {
            ctx = std.fmt.parseInt(usize, args[i + 1], 10) catch return @import("cli_io.zig").badFlag(out, "gen", args[i], usage);
            if (ctx > (1 << 24)) return @import("cli_io.zig").badFlag(out, "gen", args[i], usage);
        } else if (std.mem.eql(u8, args[i], "--kv-nvfp4-after")) engine.kv_room.nvfp4_after = engine.kv_room.parseAfter(args[i + 1]) orelse return @import("cli_io.zig").badFlag(out, "gen", args[i], usage) else if (std.mem.eql(u8, args[i], "--kv")) engine.kv_room.start_codec = engine.kv_room.codecOf(args[i + 1]) orelse return @import("cli_io.zig").badFlag(out, "gen", args[i], usage) else return @import("cli_io.zig").badFlag(out, "gen", args[i], usage);
        i += 2;
    }
    if (spec_n == 0) {
        mtp_path = null;
        dflash_dir = null;
        drafter_path = null;
    }
    const mix_on = dflash_dir != null and std.c.getenv("ZINC_DFLASH_MIX") != null;
    if (mtp_path != null and dflash_dir != null and !mix_on) return @import("cli_io.zig").badFlag(out, "gen", "--mtp", usage);
    if (drafter_path != null and (mtp_path != null or dflash_dir != null)) return @import("cli_io.zig").badFlag(out, "gen", "--drafter", usage);
    const lookup_depth = spec_n orelse if (mix_on or (mtp_path == null and dflash_dir == null and drafter_path == null)) engine.spec.default_lookup_depth else 0;
    // default: where `zn pull` puts the checkpoint
    const model_dir = dir orelse try load.defaultModelDir(io, arena, home);

    engine.placement.want.mtp = mtp_path != null;
    if (dflash_dir) |d| engine.placement.want.dflash = DFlash.vramFor(io, arena, d) catch |e| {
        try out.print("zn gen: cannot read the DFlash2 drafter's config in '{s}': {s}\n", .{ d, @errorName(e) });
        try out.flush();
        return 4;
    };
    engine.placement.want.ctx = ctx;
    if (engine.kv_room.start_codec) |sc| engine.placement.want.kv = switch (sc) {
        .bf16 => .bf16,
        .nvfp4 => .nvfp4,
        .int8 => .int8,
    };
    // one prompt and its reply (a token is at least a byte): the mirror's room goes to experts
    engine.placement.want.need = prompt.len + (if (user) |u| u.len else 0) + max_tokens + 1024;
    if (libc.getenv("ZINC_PLAN_DRY") != null) {
        try @import("plan.zig").dry(io, gpa, engine.placement.want, null, null, gpu_spec.mode != .off, out);
        return 0;
    }
    engine.startup.begin();
    var ckpt: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, arena, model_dir, &ckpt, out) catch {
        try out.flush();
        return 4;
    };
    defer ckpt.deinit();
    defer model.deinit();
    defer @import("../engine/xtier.zig").stop(); // --ram's tier driver ends before the model and the unmap
    engine.startup.mark("model");
    _ = load.useExperts(io, arena, &ckpt, &model, experts, out) catch return 4;
    engine.startup.mark("experts");
    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();
    var session = try engine.Session.init(gpa, &model, pool);
    defer session.deinit();
    session.max_context = ctx;
    const st = &session.st;
    const gpu = gpu_opt.setup(gpa, &model, gpu_spec, out) catch return 4;
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu;
    model.preload(gpu);
    const dev = gpu_opt.devstep(gpa, gpu, &model, out);
    var ple_moved = try load.pleVram(gpa, io, pool, &model, gpu, out);
    defer ple_moved.deinit();
    // as serve does: what the load touched counts as used RAM on Windows until given back,
    // and kv_room then refuses even a short reply on a 32 GB machine
    if (@import("builtin").os.tag == .windows) @import("../sys/win_mem.zig").trimWorkingSet();
    defer if (dev) |d| d.deinit();
    st.dev = dev;
    st.trunk = dev;
    const tok_json = load.modelFile(io, arena, model_dir, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse {
        try out.print("zn gen: no tokenizer.json in {s}\n", .{model_dir});
        try out.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    var mtp: Mtp = .{};
    defer mtp.deinit(gpa);
    if (mtp_path) |path| {
        session.speculative = mtp.load(io, gpa, &model, pool, gpu, path, spec_n orelse 0, &tok) catch |e| {
            try out.print("zn gen: cannot load MTP head '{s}': {s} ({s})\n", .{ path, @errorName(e), engine.diag.last });
            try out.flush();
            return 4;
        };
        try mtp.head.?.where(out);
        // ZINC_SPEC_SIBLING=n: the first draft's runner-up and n - 1 head drafts after it as
        // the second branch (cost-aware: spec_pick prices its experts); off by default
        if (std.c.getenv("ZINC_SPEC_SIBLING")) |v| {
            mtp.drafter.?.sib_len = std.math.clamp(std.fmt.parseInt(usize, std.mem.span(v), 10) catch 1, 1, 8);
            session.speculative.?.alt = mtp.drafter.?.sibling();
        }
    }
    var dflash: DFlash = .{};
    defer dflash.deinit();
    if (dflash_dir) |path| {
        session.speculative = dflash.load(io, gpa, &model, pool, gpu, path, spec_n orelse 0) catch |e| {
            try out.print("zn gen: cannot load the DFlash2 drafter '{s}': {s} ({s})\n", .{ path, @errorName(e), engine.diag.last });
            try out.flush();
            return 4;
        };
        st.taps = &dflash.df.?.taps;
    }
    var drafter: Drafter = .{};
    defer drafter.deinit();
    if (drafter_path) |path| {
        session.speculative = drafter.load(io, gpa, &model, pool, gpu, path, spec_n orelse 0) catch |e| {
            try out.print("zn gen: cannot load the dense drafter '{s}': {s} ({s})\n", .{ path, @errorName(e), engine.diag.last });
            try out.flush();
            return 4;
        };
    }
    // the mix: lookup, MTP (if loaded) and DFlash2, a source or a two-branch tree a round
    var mix: engine.spec_mix.Mix = .{};
    var mix_look: ?engine.spec.Lookup = null;
    defer if (mix_look) |*l| l.deinit();
    if (mix_on) {
        const dfo = session.speculative.?;
        mix_look = try engine.spec.Lookup.init(gpa, @max(1, lookup_depth), .{});
        mix.add(.lookup, mix_look.?.specOptions().drafter);
        if (mtp.drafter) |*m| mix.add(.mtp, m.drafter());
        mix.add(.dflash, dfo.drafter);
        session.speculative = .{ .drafter = mix.primary(), .alt = mix.second(), .mix = &mix, .max_draft = if (spec_n) |n| @min(n, engine.spec.Depth.max) else engine.spec.Depth.max, .adapt = true };
    }
    // prompt lookup alone, or (ZINC_SPEC_TREE=1, greedy) as a second branch beside MTP's
    if (lookup_depth > 0 and dflash_dir == null and drafter_path == null and (mtp_path == null or libc.getenv("ZINC_SPEC_TREE") != null)) {
        session.lookup = try engine.spec.Lookup.init(gpa, lookup_depth, .{});
        session.lookup.?.adapt = lookup_adapt;
    }

    engine.startup.mark("mtp+tokenizer");
    engine.startup.report(out);
    const output = if (ascii_output) blk: {
        const allowed = try tok.asciiOutputIds(arena, model.cfg.vocab_size, model.cfg.eos_token_id);
        break :blk try engine.RestrictedOutput.init(arena, allowed);
    } else null;
    var budget: ?think_budget.Budget = null;
    const ids = if (user) |text| blk: {
        var body: std.ArrayList(u8) = .empty;
        try body.appendSlice(arena, if (think == .off) "{\"reasoning_effort\":\"none\"," else "{");
        try body.appendSlice(arena, "\"messages\":[{\"role\":\"user\",\"content\":");
        // Filter before JSON parsing so malformed UTF-8 in CLI input is safe.
        try pyjson.string(arena, &body, if (ascii_only) try ascii.filter(arena, text) else text);
        try body.appendSlice(arena, "}]}");
        const p = try chat.encode(arena, .openai, body.items, .{ .stable_effort = true });
        prompt = try p.text(arena);
        if (p.effort != .off) if (think_level.budget(think, text)) |cap| {
            budget = try think_budget.init(arena, &tok, cap, std.math.maxInt(usize));
        };
        break :blk try tok.encodeSegments(arena, p.segments);
    } else if (ascii_only) try tok.encodeAscii(arena, prompt) else try tok.encode(arena, prompt);
    if (ids.len == 0) return 1;
    const im_end = tok.special_to_id.get("<|im_end|>");

    try out.print("{d} layers, {d} prompt tokens", .{ model.cfg.numLayers(), ids.len });
    if (ids.len <= 64) for (ids) |id| try out.print(" {d}", .{id});
    try out.writeAll("\n");
    if (prompt.len <= 400) try out.writeAll(prompt);
    try out.flush();

    session.output = output;
    var decode: engine.DecodeProfile = .{};
    session.decode_profile = &decode;
    // the session prefills, then decodes (speculatively with --spec); the first token
    // arriving marks the end of prefill
    const Printer = struct {
        io: std.Io,
        out: *std.Io.Writer,
        tok: *bpe.Tokenizer,
        arena: std.mem.Allocator,
        st: *const engine.State,
        text: std.ArrayList(u8) = .empty,
        start: std.Io.Timestamp,
        first: ?std.Io.Timestamp = null,
        gpu_prefill: u64 = 0,
        exp_prefill: u64 = 0,
        fn onToken(self: *@This(), id: u32) !void {
            if (shutdown.requested()) return error.StopSequence; // Ctrl+C: the text so far stays
            if (self.first == null) {
                self.first = std.Io.Timestamp.now(self.io, .awake);
                self.gpu_prefill = if (self.st.gpu) |g| g.busy_ns else 0;
                self.exp_prefill = self.st.expert_ns;
            }
            self.text.clearRetainingCapacity();
            try self.tok.appendDecodedToken(self.arena, &self.text, id);
            try self.out.writeAll(self.text.items);
            try self.out.flush();
        }
    };
    var pr: Printer = .{ .io = io, .out = out, .tok = &tok, .arena = arena, .st = st, .start = std.Io.Timestamp.now(io, .awake) };
    // Ctrl+C: a prefill stops between chunks (exit 130), a reply at the next token (exit 0)
    try shutdown.install();
    defer shutdown.uninstall();
    session.st.chunk_hook = .{ .ctx = @ptrCast(&pr), .f = shutdown.chunkCheck };
    defer session.st.chunk_hook = null;
    if (budget) |*b| session.think = b;
    const produced = session.generateStream(arena, ids, max_tokens, im_end, .{}, &pr, Printer.onToken) catch |e| {
        if (e == error.ContextTooLargeForMemory) {
            try out.print("zn gen: {s}\n", .{@import("../server/friendly_err.zig").kvRefusedText(session.last_fit, .harness, &engine.kv_room.refusal_buf)});
            try out.flush(); // (main does not)
            return 1;
        }
        return e;
    };
    session.think = null;
    if (budget) |b| if (b.cut) try out.print("\n[thinking capped at {d} tokens]", .{b.limit});
    const end = std.Io.Timestamp.now(io, .awake);
    const first = pr.first orelse end;
    const prefill_s = @as(f64, @floatFromInt(pr.start.durationTo(first).nanoseconds)) / 1e9;
    const gen_s = @as(f64, @floatFromInt(first.durationTo(end).nanoseconds)) / 1e9;
    const gpu_prefill = pr.gpu_prefill;
    const exp_prefill = pr.exp_prefill;
    const s9 = 1e9;
    try out.print("\nprefill breakdown: MoE {d:.1}s (routed experts {d:.1}s), hyper-connections {d:.1}s, attention {d:.1}s, GDN {d:.1}s, PLE {d:.1}s\n", .{
        @as(f64, @floatFromInt(st.prof.moe)) / s9,   @as(f64, @floatFromInt(exp_prefill)) / s9,
        @as(f64, @floatFromInt(st.prof.hyper)) / s9, @as(f64, @floatFromInt(st.prof.attn)) / s9,
        @as(f64, @floatFromInt(st.prof.gdn)) / s9,   @as(f64, @floatFromInt(st.prof.ple)) / s9,
    });
    if (session.specOptions() != null) {
        const ss = session.spec_stats;
        try out.print("speculative: {d} rounds, {d} drafted, {d} accepted, {d:.2} tokens a round; drafter {d:.2}s, {d} GPU trips\n", .{ ss.rounds, ss.drafted, ss.accepted, ss.tokensPerRound(), @as(f64, @floatFromInt(ss.head_ns)) / 1e9, ss.head_trips });
        if (ss.tree_rounds > 0) try out.print("  two-branch rounds {d}, won by the second branch {d}\n", .{ ss.tree_rounds, ss.alt_wins });
        if (ss.sel_trimmed > 0) try out.print("  expert-priced rounds: {d} trimmed\n", .{ss.sel_trimmed});
        if (session.specOptions().?.adapt) {
            const dp = &session.spec_depth;
            try out.print("  depth: draft 1..4 accepted {d:.2} / {d:.2} / {d:.2} / {d:.2} (running), {d:.2} ms a draft; a round of 1..5 rows {d:.1} / {d:.1} / {d:.1} / {d:.1} / {d:.1} ms\n", .{ dp.p[0], dp.p[1], dp.p[2], dp.p[3], dp.draft_ms, dp.roundMs(1), dp.roundMs(2), dp.roundMs(3), dp.roundMs(4), dp.roundMs(5) });
            try dp.table(out);
        }
        try out.print("  breakdown (ns, cumulative): draft {d} rounds, total {d}, propose {d}, sample {d}; no draft {d} rounds, total {d}, propose {d}, step + output copies {d}, sample {d}\n", .{
            ss.draft.rounds,       ss.draft.total_ns,    ss.draft.propose_ns,    ss.draft.sample_ns,
            ss.no_draft.rounds,    ss.no_draft.total_ns, ss.no_draft.propose_ns, ss.plain_ns,
            ss.no_draft.sample_ns,
        });
        if (ss.save_bytes > 0) try out.print("  host drafts: save {d} ns ({d} buffer bytes), verify {d} ns, restore {d} ns ({d} buffer bytes), replay {d} ns\n", .{
            ss.save_ns, ss.save_bytes, ss.verify_ns, ss.restore_ns, ss.restore_bytes, ss.replay_ns,
        });
        if (ss.device_verify_ns > 0) try out.print("  device drafts: save + verify (combined) {d} ns ({d} snapshot bytes saved), cutback (host elapsed) {d} ns ({d} snapshot bytes restored)\n", .{
            ss.device_verify_ns, decode.device_save_bytes, ss.device_cutback_ns, decode.device_restore_bytes,
        });
        if (st.dev) |d| if (d.vf) |v| {
            const p = v.prof;
            const r: f64 = @floatFromInt(@max(p.rounds, 1));
            try out.print("  rounds (ms a round, {d} rounds, {d:.2} tokens each): wall {d:.2}, routed experts {d:.2}, in GPU calls {d:.2}, rest {d:.2}; {d:.1} trips; CPU experts read {d:.0}, VRAM uses {d:.0}, of {d:.0} slots a round\n", .{
                p.rounds,                                     @as(f64, @floatFromInt(p.tokens)) / r, ms(p.wall_ns) / r,                       ms(p.expert_ns) / r,                     ms(p.gpu_ns) / r,
                ms(p.wall_ns -| p.expert_ns -| p.gpu_ns) / r, @as(f64, @floatFromInt(p.trips)) / r,  @as(f64, @floatFromInt(p.distinct)) / r, @as(f64, @floatFromInt(p.gpu_uses)) / r, @as(f64, @floatFromInt(p.slots)) / r,
            });
        };
        for (mix.srcs[0..mix.n]) |s| try out.print("  {t}: picked {d}, drafted {d}, accepted {d}; draft 1..4 held {d:.2} / {d:.2} / {d:.2} / {d:.2}; {d:.2} ms a proposal + {d:.2} a draft\n", .{ s.kind, s.picked, s.drafted, s.accepted, s.p[0], s.p[1], s.p[2], s.p[3], s.fixed_ms, s.per_ms });
        if (dflash.df) |df| try out.print("  DFlash2 drafter: {d} blocks, {d:.2} ms a block; commits {d:.2}s ({s})\n", .{
            df.drafts, ms(df.draft_ns) / @as(f64, @floatFromInt(@max(df.drafts, 1))), @as(f64, @floatFromInt(df.commit_ns)) / 1e9, if (df.dev != null) "GPU" else "CPU",
        });
        try mtp.report(out, ss.rounds);
    }
    try out.print("\n\nprefill {d} tok in {d:.1}s ({d:.2} tok/s), generated {d} tok in {d:.1}s ({d:.2} tok/s)\n", .{
        ids.len,  prefill_s, @as(f64, @floatFromInt(ids.len)) / prefill_s,
        produced, gen_s,     @as(f64, @floatFromInt(produced)) / @max(gen_s, 1e-9),
    });
    if (st.gpu) |g| try out.print("time in GPU calls: prefill {d:.1}s, generation {d:.1}s ({d} launches in {d} round trips, {d} graph replays, {d} re-recorded)\n", .{
        @as(f64, @floatFromInt(gpu_prefill)) / 1e9, @as(f64, @floatFromInt(g.busy_ns - gpu_prefill)) / 1e9, g.launches, g.trips, g.replays, g.rerecords,
    });
    if (st.dev) |d| if (d.xc) |x| if (x.uses > 0) {
        var nres: usize = 0;
        for (x.res) |p| nres += @intFromBool(p != 0);
        try out.print("expert cache: {d:.1}% of routed experts served from VRAM ({d} resident layers, {d} slots a layer, {d:.1}% of slot lookups hit, {d:.2} fills a token)\n", .{ 100 * x.hitRate(), nres, x.quota, 100 * @as(f64, @floatFromInt(x.s.hits)) / @as(f64, @floatFromInt(@max(1, x.s.lookups))), @as(f64, @floatFromInt(x.s.fills)) / @as(f64, @floatFromInt(@max(1, produced))) });
    };
    if (@import("builtin").os.tag == .linux) {
        const ru = std.posix.getrusage(std.posix.rusage.SELF);
        try out.print("page faults: {d} from disk, {d} in memory (expert pages evicted under memory pressure show up as the first)\n", .{ ru.majflt, ru.minflt });
    }
    const sp = st.step_prof;
    if (sp.wait > 0) try out.print("device step: {d:.1}s waiting for the GPU at the routers, {d:.1}s filling the expert cache\n", .{ @as(f64, @floatFromInt(sp.wait)) / s9, @as(f64, @floatFromInt(sp.fill)) / s9 });
    try out.print("generation breakdown: MoE {d:.1}s (routed experts {d:.1}s), attention/GDN (CPU part) {d:.1}s, hyper-connections {d:.1}s, PLE {d:.1}s\n", .{
        @as(f64, @floatFromInt(sp.moe)) / s9,   @as(f64, @floatFromInt(st.expert_ns - exp_prefill)) / s9,
        @as(f64, @floatFromInt(sp.mixer)) / s9, @as(f64, @floatFromInt(sp.hyper)) / s9,
        @as(f64, @floatFromInt(sp.ple)) / s9,
    });
    try out.writeAll("decode breakdown (ms per token): ");
    if (decode.samples == 0) {
        try out.writeAll("no decode samples\n");
    } else {
        if (decode.device_calls > 0) try out.print("device decode (combined) {d:.3}, ", .{decode.msPerToken(decode.device)});
        if (session.spec_stats.device_cutback_ns > 0) try out.print("device cutback (host elapsed) {d:.3}, ", .{decode.msPerToken(session.spec_stats.device_cutback_ns)});
        if (decode.host_calls > 0) try out.print("GDN {d:.3}, sparse attention {d:.3}, MoE routed experts {d:.3}, MoE shared expert + router {d:.3}, hyper-connections {d:.3}, PLE {d:.3}, final norm {d:.3}, lm_head {d:.3}, ", .{
            decode.msPerToken(decode.gdn),           decode.msPerToken(decode.attn),  decode.msPerToken(decode.routed),
            decode.msPerToken(decode.shared_router), decode.msPerToken(decode.hyper), decode.msPerToken(decode.ple),
            decode.msPerToken(decode.final_norm),    decode.msPerToken(decode.head),
        });
        try out.print("sampling {d:.3}\n", .{decode.msPerToken(decode.sample)});
    }
    try out.flush();
    return 0;
}

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

/// `--mtp FILE`: the MTP head drafts `--spec N` tokens a round (default 2), greedily.
pub const Mtp = struct {
    ckpt: ?engine.Checkpoint = null,
    head: ?engine.Mtp = null,
    drafter: ?engine.spec.MtpDrafter = null,
    vocab: ?[]u32 = null,

    /// With a GPU the head's dense matrices and the shared lm_head run there; its routed
    /// experts go to 4 bits (drafts only: output is still verified). Drafts come from the
    /// draft vocabulary (vocabFor).
    pub fn load(self: *Mtp, io: std.Io, gpa: std.mem.Allocator, model: *const engine.Model, pool: *engine.Pool, gpu: ?*engine.Gpu, path: []const u8, depth: usize, tok: ?*const bpe.Tokenizer) !engine.spec.Options {
        // a package (its mtp component and draft vocabulary), else a safetensors head
        const mount = @import("../zir/mount.zig");
        const pkg = mount.isPackage(io, path);
        if (pkg) {
            self.ckpt = try mount.openOnly(io, gpa, path, "mtp");
            if (!mount.present(&self.ckpt.?, "mtp")) return error.NoMtpComponent;
        } else {
            self.ckpt = engine.Checkpoint.init(gpa);
            try self.ckpt.?.addFile(io, path);
        }
        self.head = try engine.Mtp.init(gpa, model, &self.ckpt.?);
        self.head.?.setPool(pool);
        const V = model.cfg.vocab_size;
        const side = if (pkg) try std.fmt.allocPrint(gpa, "{s}/mtp", .{path}) else try gpa.dupe(u8, path);
        defer gpa.free(side);
        self.vocab = if (pkg and engine.draft_vocab.wanted() != 0) try mount.draftVocab(gpa, &self.ckpt.?, V) else null;
        if (self.vocab == null) self.vocab = try vocabFor(io, gpa, side, V, tok);
        if (self.vocab) |v| try self.head.?.setVocab(v);
        // 4-bit routed experts in RAM, and as bitplane rows for VRAM while drafting
        // (mtp_x.zig; ZINC_MTP_BF16=1: the mapped BF16 ones)
        // (made once: later starts read them from ~/.zinc/cache/gpu)
        if (libc.getenv("ZINC_MTP_BF16") == null) {
            const ck = &self.ckpt.?;
            const cache = engine.trunk_cache.openDefault(gpa, ck, std.hash.Wyhash.hash(ck.ident, "mtp 4-bit experts"));
            defer if (cache) |c| {
                c.finish();
                c.deinit();
            };
            try self.head.?.quantizeExpertsCached(cache);
            if (gpu != null and engine.Mtp.xPlanned()) self.head.?.bitplaneExperts(cache) catch {};
        }
        if (gpu) |g| self.head.?.useGpu(g);
        if (self.head.?.dev == null) try lowRank(&self.head.?);
        self.drafter = try engine.spec.MtpDrafter.init(gpa, &self.head.?);
        // ZINC_SPEC_MIN_ACCEPT=0.5: plain steps while fewer drafts are accepted (default off)
        const min: f32 = if (libc.getenv("ZINC_SPEC_MIN_ACCEPT")) |v| std.fmt.parseFloat(f32, std.mem.span(v)) catch 0 else 0;
        // the depth adapts (spec.Depth) up to --spec N, else 4 (ZINC_SPEC_FIXED=1: N, else 2)
        const adapt = engine.spec.adaptDefault();
        const prior = engine.spec.priorDefault();
        return .{ .drafter = self.drafter.?.drafter(), .max_draft = if (depth > 0) depth else if (adapt) 4 else 2, .min_accept = min, .adapt = adapt, .prior = if (prior) &engine.spec.mtp_prior else null };
    }

    /// Where the head ran and, on its device step, where an entry's time went (and a
    /// round's, for `rounds` > 0: drafts and the accepted tokens' feeds).
    pub fn report(self: *const Mtp, out: *std.Io.Writer, rounds: u64) !void {
        const h = &(self.head orelse return);
        try h.where(out);
        if (h.host_drafts > 0) {
            try out.print("  host head: {d:.3} ms a draft ({d} drafts), ", .{ ms(h.head_ns) / @as(f64, @floatFromInt(h.host_drafts)), h.host_drafts });
            if (h.lr) |l| try out.print("low-rank rank {d}, {d} x {d} candidates", .{ l.r, h.lr_k, h.lr_shards }) else try out.print("exact over {d} rows", .{h.decoder.lm_head.rows});
            if (h.lr_seen > 0) try out.print("; top-1 = the exact head's {d}/{d} ({d:.2}%)", .{ h.lr_agree, h.lr_seen, 100 * @as(f64, @floatFromInt(h.lr_agree)) / @as(f64, @floatFromInt(h.lr_seen)) });
            try out.writeAll("\n");
        }
        if (h.dev == null) return;
        const p = h.prof;
        const e: f64 = @floatFromInt(@max(p.entries, 1));
        try out.print("  MTP head (ms an entry, {d} entries, {d} drafts): wall {d:.2}, host norms {d:.2}, routed experts {d:.2}, in GPU calls {d:.2}, rest {d:.2}; {d:.1} trips", .{
            p.entries,        p.drafts,                                                  ms(p.wall_ns) / e,                    ms(p.host_ns) / e, ms(p.expert_ns) / e,
            ms(p.gpu_ns) / e, ms(p.wall_ns -| p.host_ns -| p.expert_ns -| p.gpu_ns) / e, @as(f64, @floatFromInt(p.trips)) / e,
        });
        if (rounds > 0) try out.print("; {d:.2} ms a round", .{ms(p.wall_ns) / @as(f64, @floatFromInt(rounds))});
        try out.writeAll("\n");
    }

    pub fn deinit(self: *Mtp, gpa: std.mem.Allocator) void {
        if (self.drafter) |*d| d.deinit(gpa);
        if (self.head) |*h| h.deinit();
        if (self.ckpt) |*c| c.deinit();
        if (self.vocab) |v| gpa.free(v);
    }
};

/// `--drafter FILE`: the tiny dense drafter (drafter.zig, ZDR1) drafts `--spec N`
/// tokens a round (default 4, adaptive) from the target's final streams. CPU only.
pub const Drafter = struct {
    df: ?*engine.drafter.Drafter = null,

    pub fn load(self: *Drafter, io: std.Io, gpa: std.mem.Allocator, model: *const engine.Model, pool: *engine.Pool, gpu: ?*engine.Gpu, path: []const u8, depth: usize) !engine.spec.Options {
        _ = gpu;
        const c = &model.cfg;
        const df = try engine.drafter.loadFile(io, gpa, path, model.embed, model.lm_head, c.vocab_size, c.hidden_size, c.hidden_size * c.hc_count);
        self.df = df;
        df.pool = pool;
        const adapt = engine.spec.adaptDefault();
        return .{ .drafter = df.drafter(), .max_draft = if (depth > 0) depth else 4, .adapt = adapt };
    }

    pub fn deinit(self: *Drafter) void {
        if (self.df) |df| df.deinit();
    }
};

/// `--dflash DIR`: the DFlash2 block drafter (dflash.zig) drafts up to its block size - 1
/// tokens a round (`--spec N` caps it) from the target's taps.
pub const DFlash = struct {
    df: ?*engine.dflash.DFlash = null,

    /// The VRAM the drafter takes, from DIR/config.json (the plan reserves it).
    pub fn vramFor(io: std.Io, arena: std.mem.Allocator, dir: []const u8) !u64 {
        const path = try std.fs.path.join(arena, &.{ dir, "config.json" });
        const json = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1 << 20));
        const c = try engine.dflash.parseConfig(arena, json);
        return engine.dflash.DFlash.gpuBytes(c, std.c.getenv("ZINC_DFLASH_BF16") != null);
    }

    pub fn load(self: *DFlash, io: std.Io, gpa: std.mem.Allocator, model: *const engine.Model, pool: *engine.Pool, gpu: ?*engine.Gpu, dir: []const u8, depth: usize) !engine.spec.Options {
        const df = try engine.dflash.DFlash.load(io, gpa, dir, model.embed, model.lm_head, model.layers.len);
        self.df = df;
        df.pool = pool;
        df.bf16 = std.c.getenv("ZINC_DFLASH_BF16") != null;
        if (gpu) |g| {
            if (engine.placement.current) |p| if (p.vram != null and p.dflash_bytes == 0) return error.NoVramForDrafter;
            defer engine.placement.mtp_pending = 0; // its room is taken now
            try df.useGpu(g);
        }
        const most = df.cfg.block - 1;
        const adapt = engine.spec.adaptDefault();
        return .{ .drafter = df.drafter(), .max_draft = if (depth > 0) @min(depth, most) else most, .adapt = adapt };
    }

    pub fn deinit(self: *DFlash) void {
        if (self.df) |df| df.deinit();
    }
};
/// ZINC_MTP_LOWRANK=r[,k[,shards]] (default k 8, shards 16): host drafts take the low-rank
/// candidate head (lowrank_head.zig); ZINC_MTP_LOWRANK_CHECK=1 counts its agreement with the
/// exact head. Off by default.
fn lowRank(h: *engine.Mtp) !void {
    const v = std.mem.span(std.c.getenv("ZINC_MTP_LOWRANK") orelse return);
    var it = std.mem.splitScalar(u8, v, ',');
    var n: [3]usize = .{ 0, h.lr_k, h.lr_shards };
    for (&n) |*x| x.* = std.fmt.parseInt(usize, it.next() orelse break, 10) catch return error.InvalidLowRank;
    if (n[0] == 0) return;
    h.lr_k = @min(n[1], engine.lowrank_head.max_k);
    h.lr_shards = @max(1, @min(n[2], engine.lowrank_head.max_shards));
    h.lr_check = std.c.getenv("ZINC_MTP_LOWRANK_CHECK") != null;
    const t0 = engine.Gpu.now();
    try h.useLowRank(n[0], 2);
    std.debug.print("zn: MTP low-rank head: rank {d}, {d} x {d} candidates, built in {d:.1}s\n", .{ n[0], h.lr_k, h.lr_shards, @as(f64, @floatFromInt(engine.Gpu.now() - t0)) / 1e9 });
}

/// The head's draft vocabulary (null: all of it, ZINC_DRAFT_VOCAB=0): its side file, else
/// made from the built-in calibration text's counts and the added tokens, and saved there.
pub fn vocabFor(io: std.Io, gpa: std.mem.Allocator, head: []const u8, V: usize, tok: ?*const bpe.Tokenizer) !?[]u32 {
    const dv = engine.draft_vocab;
    const n = dv.wanted();
    if (n == 0 or n >= V) return null;
    const side = try dv.sidePath(gpa, head);
    defer gpa.free(side);
    if (dv.load(io, gpa, side, V) catch null) |v| return v;
    const t = tok orelse return try dv.build(gpa, V, n, null, &.{}); // by id alone
    const ids = try t.encode(gpa, @import("setup_steps.zig").calib_text);
    defer gpa.free(ids);
    const counts = try dv.count(gpa, V, ids);
    defer gpa.free(counts);
    var always: std.ArrayList(u32) = .empty;
    defer always.deinit(gpa);
    var it = t.special_to_id.valueIterator();
    while (it.next()) |id| try always.append(gpa, id.*);
    const v = try dv.build(gpa, V, n, counts, always.items);
    dv.save(io, side, v) catch {}; // (a read-only place: made again next time)
    return v;
}

const c_env = struct { // namespaced: another test in this file declares its own setenv
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};

test "gen: bad --max-tokens, missing --prompt-file and huge --ctx name the flag/path" {
    const testing = std.testing;
    {
        var out: std.Io.Writer.Allocating = .init(testing.allocator);
        defer out.deinit();
        try testing.expectEqual(@as(u8, 1), try run(testing.io, testing.allocator, &.{ "--max-tokens", "abc" }, &out.writer));
        try testing.expect(std.mem.indexOf(u8, out.written(), "--max-tokens") != null);
    }
    {
        var out: std.Io.Writer.Allocating = .init(testing.allocator);
        defer out.deinit();
        try testing.expectEqual(@as(u8, 1), try run(testing.io, testing.allocator, &.{ "--prompt-file", "/nonexistent/p" }, &out.writer));
        try testing.expect(std.mem.indexOf(u8, out.written(), "/nonexistent/p") != null);
    }
    {
        var out: std.Io.Writer.Allocating = .init(testing.allocator);
        defer out.deinit();
        try testing.expectEqual(@as(u8, 1), try run(testing.io, testing.allocator, &.{ "--ctx", "99999999999" }, &out.writer));
    }
}

test "gen: an unknown flag names the flag, shows usage, exits nonzero" {
    const testing = std.testing;
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    const code = try run(testing.io, testing.allocator, &.{ "--model", "x", "--prompt", "hi", "-n", "160" }, &out.writer);
    try testing.expectEqual(@as(u8, 1), code);
    try testing.expect(std.mem.indexOf(u8, out.written(), "zn gen: unknown flag '-n'\n") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn gen ") != null);
}

test "gen: the tiny fixture dir generates tokens (tokenizer.json ships with it)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const td = @import("../engine/testdata.zig");
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(gpa, td.tokenizer);
    defer tok.deinit();
    const ids = try tok.encode(gpa, "hi");
    defer gpa.free(ids);
    try testing.expectEqualSlices(u32, &.{ 104, 105 }, ids); // 'h','i' keep their byte ids

    // Like the other gen tests: write the embedded fixture to a tmp dir (no cwd-relative path).
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = td.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = td.model });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = td.tokenizer });
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    const args = [_][]const u8{ "--model", path, "--prompt", "hi", "--gpu", "off", "--experts", "none", "--threads", "1", "--no-ascii-only", "--max-tokens", "4", "--spec", "0" };
    try testing.expectEqual(@as(u8, 0), try run(io, gpa, &args, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "prompt tokens") != null);
}

test "gen defaults to lookup drafts and --spec 0 preserves plain greedy output" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const testdata = @import("../engine/testdata.zig");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = testdata.model });

    // The checkpoint has no tokenizer. Give each token a distinct spelling.
    var tokenizer: std.Io.Writer.Allocating = .init(gpa);
    defer tokenizer.deinit();
    try tokenizer.writer.writeAll("{\"model\":{\"vocab\":{\"g\":103");
    for (0..320) |id| {
        if (id != 103) try tokenizer.writer.print(",\"\\u{x:0>4}\":{d}", .{ 0x4e00 + id, id });
    }
    try tokenizer.writer.writeAll("},\"merges\":[]}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tokenizer.written() });
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const prompt = "gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg";
    const args = [_][]const u8{ "--model", path, "--prompt", prompt, "--gpu", "off", "--experts", "none", "--threads", "1", "--no-ascii-only", "--max-tokens", "48" };
    var plain: std.Io.Writer.Allocating = .init(gpa);
    defer plain.deinit();
    var speculative: std.Io.Writer.Allocating = .init(gpa);
    defer speculative.deinit();
    try testing.expectEqual(@as(u8, 0), try run(io, gpa, &(args ++ .{ "--spec", "0" }), &plain.writer));
    // Fixed depth: acceptance, not the wall-clock Depth/spec_pick gates (spec_sel_test).
    _ = c_env.setenv("ZINC_SPEC_FIXED", "1", 1);
    defer _ = c_env.unsetenv("ZINC_SPEC_FIXED");
    try testing.expectEqual(@as(u8, 0), try runWith(io, gpa, &args, &speculative.writer, false));

    const profile = "\nprefill breakdown: ";
    const plain_end = std.mem.indexOf(u8, plain.written(), profile) orelse return error.MissingTiming;
    const spec_end = std.mem.indexOf(u8, speculative.written(), profile) orelse return error.MissingTiming;
    try testing.expectEqualSlices(u8, plain.written()[0..plain_end], speculative.written()[0..spec_end]);

    try testing.expect(std.mem.indexOf(u8, plain.written(), "\nspeculative: ") == null);

    const drafted_key = " rounds, ";
    const stats = std.mem.indexOf(u8, speculative.written()[spec_end..], drafted_key) orelse return error.MissingSpecStats;
    const drafted = speculative.written()[spec_end + stats + drafted_key.len ..];
    const end = std.mem.indexOfScalar(u8, drafted, ' ') orelse return error.MissingSpecStats;
    try testing.expect(try std.fmt.parseInt(u64, drafted[0..end], 10) > 0);
    const accepted_key = " drafted, ";
    const acc_at = std.mem.indexOf(u8, speculative.written()[spec_end..], accepted_key) orelse return error.MissingSpecStats;
    const accepted = speculative.written()[spec_end + acc_at + accepted_key.len ..];
    const acc_end = std.mem.indexOfScalar(u8, accepted, ' ') orelse return error.MissingSpecStats;
    try testing.expect(try std.fmt.parseInt(u64, accepted[0..acc_end], 10) > 0);
}

test "ZINC_TRACE_DUMP records a tiny trace gen can score (predict lab)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const testdata = @import("../engine/testdata.zig");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = testdata.model });
    var tokenizer: std.Io.Writer.Allocating = .init(gpa);
    defer tokenizer.deinit();
    try tokenizer.writer.writeAll("{\"model\":{\"vocab\":{\"g\":103");
    for (0..320) |id| {
        if (id != 103) try tokenizer.writer.print(",\"\\u{x:0>4}\":{d}", .{ 0x4e00 + id, id });
    }
    try tokenizer.writer.writeAll("},\"merges\":[]}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tokenizer.written() });
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const dump = try std.fmt.allocPrint(gpa, "{s}/traces\x00", .{path});
    defer gpa.free(dump);
    const trace_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const dumpz: [*:0]const u8 = @ptrCast(dump.ptr);
    _ = trace_env.setenv("ZINC_TRACE_DUMP", dumpz, 1);
    // unset before the next test: left set, every later test in this process recorded traces into a
    // deleted dir and took the tracing path (it failed six device-trunk speculative tests in test-all)
    defer {
        _ = trace_env.unsetenv("ZINC_TRACE_DUMP");
        @import("../engine/predict_trace.zig").resetEnabledForTest();
    }
    @import("../engine/predict_trace.zig").resetEnabledForTest();
    const prompt = "gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg";
    var w: std.Io.Writer.Allocating = .init(gpa);
    defer w.deinit();
    try testing.expectEqual(@as(u8, 0), try run(io, gpa, &.{ "--model", path, "--prompt", prompt, "--gpu", "off", "--experts", "none", "--threads", "1", "--no-ascii-only", "--max-tokens", "16", "--spec", "0" }, &w.writer));
    const clean = dump[0 .. dump.len - 1];
    const read_path = try std.fmt.allocPrint(gpa, "{s}/trace-0.zpt", .{clean});
    defer gpa.free(read_path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, read_path, gpa, .limited(1 << 20));
    defer gpa.free(bytes);
    try testing.expect(bytes.len > 36 and std.mem.eql(u8, bytes[0..4], "ZPT1"));
    // header: L=5 E=8 K=3 H=48 hc=4 (tiny config)
    try testing.expectEqual(@as(u16, 5), std.mem.readInt(u16, bytes[4..][0..2], .little));
    try testing.expectEqual(@as(u16, 3), std.mem.readInt(u16, bytes[8..][0..2], .little));
    // walk the records after the router block: per-token T records must exist
    // (indexOf "T" would pass on the magic alone). T payload is interleaved per
    // layer: [x H f16][K ids u16][K w f16].
    const L: usize = 5;
    const E: usize = 8;
    const K: usize = 3;
    const H: usize = 48;
    const hc: usize = 4;
    var off: usize = 36 + L * E * H * 2;
    var tokens: usize = 0;
    var heads: usize = 0;
    while (off < bytes.len) {
        try testing.expect(off + 5 <= bytes.len);
        const kind = bytes[off];
        const n = std.mem.readInt(u32, bytes[off + 1 ..][0..4], .little);
        off += 5;
        switch (kind) {
            'T' => {
                try testing.expectEqual(@as(u32, L), n);
                try testing.expect(off + n * (2 * H + 4 * K) <= bytes.len);
                off += @as(usize, n) * (2 * H + 4 * K);
                tokens += 1;
            },
            'H' => {
                try testing.expect(off + @as(usize, n) * hc * H * 2 <= bytes.len);
                off += @as(usize, n) * hc * H * 2;
                heads += n;
            },
            else => try testing.expect(false),
        }
    }
    try testing.expectEqual(off, bytes.len);
    try testing.expect(tokens >= 8);
    try testing.expect(heads >= 1);
    // host flag (2): tracing runs the host step, never the device trunk, so a
    // trace must not be mistaken for device-path routing. Reserved stays 0.
    try testing.expectEqual(@as(u16, 2), std.mem.readInt(u16, bytes[14..][0..2], .little));
    try testing.expectEqual(@as(u64, 0), std.mem.readInt(u64, bytes[28..][0..8], .little));
}
