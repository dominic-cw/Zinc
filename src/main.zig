const std = @import("std");
const libc = @import("zinc").libc;
const zinc = @import("zinc");

/// The terminal goes back to normal even on a panic.
pub const panic = std.debug.FullPanic(onPanic);

fn onPanic(msg: []const u8, addr: ?usize) noreturn {
    zinc.shutdown.restoreTerm();
    zinc.telemetry.onCrash(msg, addr); // when on: report to the outbox, synchronously
    std.debug.defaultPanic(msg, addr);
}

pub fn main(init: std.process.Init) !u8 {
    // a job stopped by Ctrl+C at a safe point (sys/shutdown.zig)
    return run(init) catch |e| {
        if (e == error.Interrupted) return zinc.shutdown.forced_code;
        // fatal error exit: leave an opt-in report (never blocks, never when off)
        const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
        const cmd = blk: {
            const args = init.minimal.args.toSlice(init.arena.allocator()) catch break :blk "zn";
            break :blk if (args.len > 1) args[1] else "zn";
        };
        zinc.telemetry.captureError(init.io, init.arena.allocator(), home, zinc.telemetry.safeCommand(cmd), e);
        return e;
    };
}

fn run(init: std.process.Init) !u8 {
    // Before any AVX2/AVX-512 code can run: name a missing CPU feature
    // instead of dying with a bare SIGILL (sys/guard.zig). First thing.
    if (zinc.guard.checkCpu() != 0) return zinc.guard.cpu_exit;
    zinc.guard.install();
    zinc.child.dieWithParent(); // started by another zn (sys/child.zig)
    zinc.sys_pc.initConsole();
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const io = init.io;
    // zn doctor's GPU probe (cli/doctor_gpu.zig): a child that only asks one driver
    if (args.len == 3 and std.mem.eql(u8, args[1], "__gpu-probe")) return zinc.doctor_gpu.child(args[2]);

    var out_buf: [4096]u8 = undefined;
    var out_w = zinc.cli_io.streaming_stdout(io, &out_buf);
    const stdout = &out_w.interface;

    var err_buf: [1024]u8 = undefined;
    var err_w = zinc.cli_io.streaming_stderr(io, &err_buf);
    // telemetry: stderr also feeds the report log ring (ring only; sent only when on)
    var tee_buf: [512]u8 = undefined;
    var tee = zinc.telemetry.Tee.init(&err_w.interface, &tee_buf);
    const stderr = &tee.w;
    // output that can carry user text (a rejected flag/command, a model path, a
    // server's error text) goes through this instead: same fd, never ring-fed
    var unmirrored_buf: [512]u8 = undefined;
    var unmirrored = zinc.telemetry.Unmirrored.init(&err_w.interface, &unmirrored_buf);
    const raw_stderr = &unmirrored.w;

    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    // telemetry: remember home + command for the panic handler; start the sender when on
    zinc.telemetry.initFor(io, arena, home, zinc.telemetry.safeCommand(if (args.len > 1) args[1] else "zn"));
    // `zn telemetry ...` (on/off/status/preview; never sends except via the outbox drain)
    if (args.len > 1 and std.mem.eql(u8, args[1], "telemetry")) return zinc.telemetry.run(io, init.gpa, home, args[2..], stdout);
    if (args.len < 2) {
        try zinc.ctl.commands(io, arena, home, stdout);
        return 0;
    }
    if (std.mem.eql(u8, args[1], "--version") or std.mem.eql(u8, args[1], "-V") or std.mem.eql(u8, args[1], "version")) {
        try stdout.print("zn {s} ({s})\n", .{ zinc.build_info.version, zinc.build_info.commit });
        try stdout.flush();
        return 0;
    }
    if (std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "help")) {
        try stdout.writeAll(zinc.cli_io.help_text);
        try stdout.flush();
        return @backingInt(zinc.config.ExitCode.ok);
    }

    const cmd = args[1];
    // --ram N / --lite (docs/36): one RAM budget for the engine; no scope floor then
    const rb = zinc.engine.ram_budget;
    const takes_ram = for ([_][]const u8{ "serve", "chat", "gen", "bench", "perf", "plan" }) |c| {
        if (std.mem.eql(u8, cmd, c)) break true;
    } else false;
    const rest: []const []const u8 = if (takes_ram) (try rb.strip(arena, @ptrCast(args[2..]), stderr)) orelse {
        try stderr.flush();
        return @backingInt(zinc.config.ExitCode.usage);
    } else @ptrCast(args[2..]);
    // automatic lite: on a machine whose RAM cannot hold the experts beside the working set,
    // take the lite budget unless the user already chose one (ZINC_NO_LITE=1 opts out)
    if (takes_ram and rb.request == null) {
        const total_gib = zinc.preflight.probeTotalRamGib(io);
        const total: u64 = @intFromFloat(total_gib * (1 << 30));
        if (rb.autoLite(total)) |n| {
            rb.request = n;
            try stderr.print("zn: {d:.0} GiB RAM total: the experts (13 GiB) do not fit beside the working set, so --lite is on automatically (budget {d:.0} GiB; ZINC_NO_LITE=1 or --ram N overrides)\n", .{ total_gib, @as(f64, @floatFromInt(n)) / (1 << 30) });
            try stderr.flush();
        }
    }
    if (rb.effective()) |n| {
        const z = zinc.engine.placement.qwen4;
        if (rb.split(z, n, 1 << 20, .{})) |_| {} else |_| {
            try rb.refusal(z, n, .{}, stderr);
            try stderr.flush();
            return @backingInt(zinc.config.ExitCode.usage);
        }
    }
    // serve/chat: re-run in a memory-floored user scope when that keeps the experts best
    if (rb.effective() == null) zinc.scope.maybe(io, arena, init.environ_map, args, zinc.engine.placement.qwen4.experts_file);
    if (std.mem.eql(u8, cmd, "serve")) return zinc.serve_cmd.run(io, init.gpa, arena, rest, stdout, raw_stderr);
    if (std.mem.eql(u8, cmd, "chat")) return zinc.chat_cmd.run(io, init.gpa, if (rb.effective() != null) try withLocal(arena, rest) else rest, stdout, raw_stderr);

    if (std.mem.eql(u8, cmd, "setup") or std.mem.eql(u8, cmd, "wizard") or std.mem.eql(u8, cmd, "devices")) {
        if (try zinc.wizard.badSetupArg(cmd, args[2..], stdout)) |c| return c;
        var list_only = std.mem.eql(u8, cmd, "devices");
        var auto = false;
        for (args[2..]) |a| {
            if (std.mem.eql(u8, a, "--list")) list_only = true else if (std.mem.eql(u8, a, "--yes")) auto = true;
            // setup in the browser: a server in setup mode (src/cli/setup_web.zig)
            if (std.mem.eql(u8, a, "--web")) return zinc.setup_web_cmd.run(io, init.gpa, arena, args[2..], stdout);
        }
        try zinc.wizard.runWizard(io, arena, list_only, auto, stdout);
        return 0;
    }

    if (std.mem.eql(u8, cmd, "service")) return zinc.service.run(io, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "metal-check")) return zinc.metal_check.run(io, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "doctor")) return zinc.doctor.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "status")) return zinc.ctl.runStatus(io, arena, zinc.running.target(io, arena, home), args[2..], stdout);
    if (std.mem.eql(u8, cmd, "stop")) return zinc.ctl.runStop(io, arena, zinc.running.target(io, arena, home), args[2..], stdout);
    if (std.mem.eql(u8, cmd, "pause") or std.mem.eql(u8, cmd, "resume")) return zinc.ctl.runPower(arena, zinc.running.target(io, arena, home), cmd[0] == 'p', args[2..], stdout);

    if (std.mem.eql(u8, cmd, "claude")) return zinc.launch.runAgent(io, arena, .claude, zinc.running.target(io, arena, home).port, false, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "codex")) return zinc.launch.runAgent(io, arena, .codex, zinc.running.target(io, arena, home).port, false, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "hermes")) return zinc.launch.runAgent(io, arena, .hermes, zinc.running.target(io, arena, home).port, false, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "opencode")) return zinc.launch.runAgent(io, arena, .opencode, zinc.running.target(io, arena, home).port, false, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "pi")) {
        var persist = false;
        for (args[2..]) |a| {
            if (std.mem.eql(u8, a, "--persist")) persist = true;
        }
        return zinc.launch.runAgent(io, arena, .pi, zinc.running.target(io, arena, home).port, persist, args[2..], stdout);
    }

    if (std.mem.eql(u8, cmd, "preflight")) {
        var json = false;
        var bench = true;
        for (args[2..]) |a| {
            if (std.mem.eql(u8, a, "--json")) json = true else if (std.mem.eql(u8, a, "--no-bench")) bench = false else {
                try raw_stderr.print("zn preflight: unknown flag '{s}'\n", .{a});
                try raw_stderr.print("usage: zn preflight [--json] [--no-bench]\n", .{});
                try raw_stderr.flush();
                return @backingInt(zinc.config.ExitCode.usage);
            }
        }
        return @backingInt(try zinc.preflight.run(io, stdout, bench, json));
    }

    if (std.mem.eql(u8, cmd, "pull") and args.len > 2 and std.mem.eql(u8, args[2], "--mtp")) {
        // the base model's MTP head only (zn mtp-accept --mtp)
        const dest = if (args.len > 3) args[3] else try std.fmt.allocPrint(arena, "{s}/{s}/models/mtp.safetensors", .{ home, zinc.config.dataDirName(io, home) });
        zinc.pull_mtp.pull(io, arena, dest, stdout) catch |e| {
            try stderr.print("zn pull --mtp: {s}\n", .{@errorName(e)});
            try stderr.flush();
            return @backingInt(zinc.config.ExitCode.refused_resource);
        };
        try stdout.flush();
        return 0;
    }
    if (std.mem.eql(u8, cmd, "pull") and zinc.zir_pull.wanted(args[2..])) return zinc.zir_pull.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "pull")) {
        var repo: []const u8 = zinc.pull.default_repo;
        var out_dir: []const u8 = try std.fmt.allocPrint(arena, "{s}/{s}/models/raw", .{ home, zinc.config.dataDirName(io, home) });
        var run_now = false;
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--repo") and i + 1 < args.len) {
                i += 1;
                repo = args[i];
            } else if (std.mem.eql(u8, args[i], "--out") and i + 1 < args.len) {
                i += 1;
                out_dir = args[i];
            } else if (std.mem.eql(u8, args[i], "--run")) {
                run_now = true;
            } else if (std.mem.startsWith(u8, args[i], "-")) {
                if (std.mem.eql(u8, args[i], "--help") or std.mem.eql(u8, args[i], "-h")) {
                    try stdout.writeAll("usage: zn pull [--repo ID] [--out DIR] [--run]\n");
                    try stdout.flush();
                    return @backingInt(zinc.config.ExitCode.ok);
                }
                try raw_stderr.print("zn pull: unknown flag '{s}'\nusage: zn pull [--repo ID] [--out DIR] [--run]\n", .{args[i]});
                try raw_stderr.flush();
                return @backingInt(zinc.config.ExitCode.usage);
            } else {
                try raw_stderr.print("zn pull: unexpected '{s}' (with --run the repository is --repo ID)\n", .{args[i]});
                try raw_stderr.flush();
                return @backingInt(zinc.config.ExitCode.usage);
            }
        }
        if (run_now) {
            zinc.pull.executePull(io, arena, repo, out_dir, stdout) catch |err| {
                try stderr.print("zn pull: {s}\n", .{@errorName(err)});
                try stderr.flush();
                return @backingInt(zinc.config.ExitCode.refused_resource);
            };
        } else try zinc.pull.printPullPlan(repo, out_dir, stdout);
        return 0;
    }

    if (std.mem.eql(u8, cmd, "pack")) {
        if (try zinc.packer.packBadFlag(args[2..], stderr)) |c| return c;
        if (args.len < 4) {
            try stderr.writeAll(zinc.packer.pack_usage);
            try stderr.flush();
            return @backingInt(zinc.config.ExitCode.usage);
        }
        const out_qpk = args[2];
        const delete_shards = false;
        var shards: std.ArrayList([]const u8) = .empty;
        for (args[3..]) |a| {
            // never delete inputs: the engine reads the original shards, not the .qpk
            if (!std.mem.eql(u8, a, "--delete-shards")) try shards.append(arena, a);
        }
        const ram_gib = zinc.preflight.probeTotalRamGib(io);
        const profile = zinc.packer.planBudget(ram_gib);
        const st = try zinc.packer.packShards(io, arena, shards.items, out_qpk, profile, delete_shards);
        try stdout.print("zn pack ({s}, {d:.1} GiB RAM): {d} shards -> {d} tensors (BP2:{d} BP3:{d} Q4:{d} PLE:{d} FP16:{d}), {d} bytes -> {s}\n", .{
            profile.label, ram_gib, st.shards_processed, st.tensors_packed, st.bp2_tensors, st.bp3_tensors, st.q4_tensors, st.ple_tensors, st.fp16_tensors, st.output_bytes, out_qpk,
        });
        try stdout.flush();
        return 0;
    }

    if (std.mem.eql(u8, cmd, "plan")) return zinc.plan_cmd.run(io, init.gpa, rest, stdout);
    if (std.mem.eql(u8, cmd, "gen")) return zinc.gen.run(io, init.gpa, rest, stdout);
    if (std.mem.eql(u8, cmd, "quant")) return zinc.quant_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "zir")) return zinc.zir_cmd.run(io, init.gpa, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "kld")) return zinc.kld_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "alloc")) return zinc.alloc_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "sensitivity")) return zinc.sensitivity_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "expert-ladder")) return zinc.xladder_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "gate")) return zinc.gate_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "calib")) return zinc.calib_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "calib-gen")) return zinc.calib_gen.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "compile")) return zinc.compile_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "tokenize")) return zinc.tokenize_cmd.run(io, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "ple-extract")) return zinc.ple_extract_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "mtp-accept")) return zinc.mtp_accept_cmd.run(io, init.gpa, arena, args[2..], stdout, raw_stderr);
    if (std.mem.eql(u8, cmd, "draft-dump")) return zinc.draft_dump_cmd.run(io, init.gpa, arena, args[2..], stdout, raw_stderr);
    if (std.mem.eql(u8, cmd, "mtp-tune")) return zinc.mtp_tune_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "tune")) return zinc.ktune_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "qch-train")) return zinc.qch_train_cmd.run(io, init.gpa, arena, args[2..], stdout);

    if (std.mem.eql(u8, cmd, "inspect")) {
        if (args.len < 3) {
            try stderr.print("zn inspect: usage: zn inspect <pack.qpk>\n", .{});
            try stderr.flush();
            return @backingInt(zinc.config.ExitCode.usage);
        }
        if (std.mem.startsWith(u8, args[2], "-")) {
            try raw_stderr.print("zn inspect: unknown flag '{s}'\nusage: zn inspect <pack.qpk>\n", .{args[2]});
            try raw_stderr.flush();
            return @backingInt(zinc.config.ExitCode.usage);
        }
        zinc.qpk.inspect(io, arena, stdout, args[2]) catch |err| {
            try raw_stderr.print("zn: invalid pack '{s}' ({s})\n", .{ args[2], @errorName(err) });
            try raw_stderr.flush();
            return @backingInt(zinc.config.ExitCode.pack_invalid);
        };
        return 0;
    }

    if (std.mem.eql(u8, cmd, "vision-check")) return zinc.vision_check.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "perf")) return zinc.perf.run(io, init.gpa, rest, stdout);
    if (std.mem.eql(u8, cmd, "eval")) return zinc.eval_cmd.run(io, init.gpa, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "bench")) {
        // zn bench --share: one Markdown block on stdout, progress on stderr.
        // (`rest` had `--ram` stripped; `--share` keeps its place there.)
        if (rest.len > 0 and std.mem.eql(u8, rest[0], "--share")) return zinc.share_bench.run(io, init.gpa, rest[1..], stdout, stderr);
        if (rest.len > 0 and std.mem.eql(u8, rest[0], "model")) return zinc.perf.run(io, init.gpa, rest[1..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "gpu")) {
            if (try zinc.cli_io.badBenchNoArgs("gpu", args[3..], stdout)) |c| return c;
            return zinc.gpu_bench.run(arena, stdout);
        }
        if (args.len > 2 and std.mem.eql(u8, args[2], "step")) return zinc.step_bench.run(io, init.gpa, args[3..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "round")) {
            if (try zinc.cli_io.badBenchNoArgs("round", args[3..], stdout)) |c| return c;
            return zinc.round_bench.run(io, init.gpa, stdout);
        }
        if (args.len > 2 and std.mem.eql(u8, args[2], "rows")) {
            if (try zinc.cli_io.badBenchNoArgs("rows", args[3..], stdout)) |c| return c;
            return zinc.rows_bench.run(init.gpa, stdout);
        }
        if (args.len > 2 and std.mem.eql(u8, args[2], "mix")) {
            if (try zinc.cli_io.badBenchNoArgs("mix", args[3..], stdout)) |c| return c;
            return zinc.mix_bench.run(stdout);
        }
        if (args.len > 2 and std.mem.eql(u8, args[2], "prefill")) {
            if (try zinc.cli_io.badBenchNoArgs("prefill", args[3..], stdout)) |c| return c;
            return zinc.pf_bench.run(io, arena, stdout);
        }
        if (args.len > 2 and std.mem.eql(u8, args[2], "long")) {
            if (try zinc.cli_io.badBenchNoArgs("long", args[3..], stdout)) |c| return c;
            return zinc.long_bench.run(io, arena, stdout);
        }
        if (args.len > 2 and std.mem.eql(u8, args[2], "experts")) {
            const o = zinc.cli_io.parseBenchExperts(args[3..]) orelse return zinc.cli_io.badBenchExperts(args[3..], stdout);
            if (o.prefill_gpu) return zinc.xpf_bench.run(io, arena, o.threads, stdout);
            return zinc.expert_bench.run(io, arena, o.threads, stdout);
        }
        if (args.len > 2 and std.mem.eql(u8, args[2], "defer")) return zinc.defer_bench.run(io, arena, args[3..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "prefetch")) return zinc.prefetch_bench.main(io, arena, args[3..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "pick")) return zinc.pick_bench.main(arena, args[3..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "recycle")) return zinc.recycle_bench.run(io, arena, args[3..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "xcache")) return zinc.xcache_bench.run(io, init.gpa, args[3..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "xtier")) return zinc.xtier_bench.run(io, init.gpa, args[3..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "xtier-kl")) {
            if (try zinc.cli_io.badBenchNoArgs("xtier-kl", args[3..], stdout)) |c| return c;
            return zinc.xtier_kl.run(init.gpa, stdout);
        }
        if (args.len > 2 and std.mem.eql(u8, args[2], "dma")) return zinc.dma_bench.run(io, init.gpa, args[3..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "xhot")) return zinc.xhot_bench.run(io, init.gpa, args[3..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "coldread")) return zinc.coldread_bench.run(io, init.gpa, args[3..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "rss")) return zinc.rss_check.runBenchRss(io, init.gpa, rest[1..], stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "mtp")) {
            if (try zinc.cli_io.badBenchNoArgs("mtp", args[3..], stdout)) |c| return c;
            return zinc.mtp_bench.run(io, init.gpa, stdout);
        }
        if (args.len > 2 and std.mem.eql(u8, args[2], "vram")) {
            if (try zinc.cli_io.badBenchNoArgs("vram", args[3..], stdout)) |c| return c;
            return zinc.vram_bench.run(init.gpa, stdout);
        }
        if (try zinc.cli_io.badBenchNoArgs("", args[2..], stdout)) |c| return c;
        if (@import("builtin").cpu.arch == .aarch64 or std.c.getenv("ZINC_ISA") != null) try zinc.kern_bench.run(arena, stdout) else { // the x86 kernels' benches
            try zinc.bp2.runBench(arena, stdout);
            try zinc.bp3.runBench(arena, stdout);
            try zinc.q4.runBench(arena, stdout);
        }
        try zinc.barrier.runBench(stdout, 8);
        return 0;
    }

    try raw_stderr.print("zn: unknown command '{s}'\n", .{cmd});
    try raw_stderr.flush();
    return @backingInt(zinc.config.ExitCode.usage);
}

/// `zn chat --ram N` loads the model here (a running server has its own budget).
fn withLocal(a: std.mem.Allocator, rest: []const []const u8) ![]const []const u8 {
    const v = try a.alloc([]const u8, rest.len + 1);
    @memcpy(v[0..rest.len], rest);
    v[rest.len] = "--local";
    return v;
}
