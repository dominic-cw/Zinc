const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{
        .default_target = .{ .cpu_model = .native },
    });
    const optimize = b.standardOptimizeOption(.{
        .preferred_optimize_mode = .ReleaseFast,
    });
    const strip = b.option(bool, "strip", "Strip debug symbols and skip debug compression for faster local builds") orelse false;

    const oracle_flags: []const []const u8 = &.{
        "-std=c23", "-O2", "-Wall", "-Wextra", "-Werror", "-fno-fast-math", "-ffp-contract=off",
    };
    const native_flags: []const []const u8 = &.{
        "-std=c23", "-O3", "-Wall", "-Wextra", "-Werror", "-fno-fast-math", "-ffp-contract=off",
    };

    const lib = b.addModule("zinc", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    // the commit, for `zn bench model` records; "unknown" outside a git checkout
    const opts = b.addOptions();
    const commit = switch (b.runFallible(&.{ "git", "-C", b.root.toString(b.allocator) catch ".", "describe", "--always", "--dirty", "--abbrev=12" }, .{ .stderr_behavior = .ignore })) {
        .success => |s| std.mem.trim(u8, s, " \n"),
        else => "unknown",
    };
    opts.addOption([]const u8, "commit", commit);
    opts.addOption([]const u8, "version", @import("build.zig.zon").version); // `zn --version`
    lib.addOptions("build_info", opts);
    lib.addIncludePath(b.path("src"));
    if (target.result.os.tag == .windows) {
        for ([_][]const u8{ "ws2_32", "kernel32", "advapi32", "userenv" }) |l| lib.linkSystemLibrary(l, .{});
    } else {
        lib.linkSystemLibrary("dl", .{});
        lib.linkSystemLibrary("m", .{});
        lib.linkSystemLibrary("pthread", .{});
    }

    lib.addCSourceFile(.{ .file = b.path("src/oracle/gemv_bp2_oracle.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/oracle/gemv_bp3_oracle.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/oracle/gemv_q4_oracle.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/oracle/gemv_q8_oracle.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/oracle/gemv_tcq_oracle.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/quant/quant_bp2.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/quant/quant_bp3.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/quant/quant_q4.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/cpu/gemv_bp2_avx512.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/cpu/gemv_bp3_avx512.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/cpu/gemv_q4_avx512.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/cpu/gemm_bpx_avx512.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/cpu/gemv_q8_avx512.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/cpu/gemv_tcq_avx512.c"), .flags = native_flags });
    // AVX2 expert kernels (x86-64 v3): only functions that still run without AVX-512
    lib.addCSourceFile(.{ .file = b.path("src/cpu/gemv_avx2.c"), .flags = native_flags });
    // aarch64 kernels (empty elsewhere); kern.zig picks one at run time
    for ([_][]const u8{ "gemv_neon.c", "gemv_neon_dot.c", "gemv_neon_i8mm.c" }) |f|
        lib.addCSourceFile(.{ .file = b.path(b.fmt("src/cpu/{s}", .{f})), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/sys/mac_mem.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/gpu/cuda_hal.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/gpu/hip_hal.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/gpu/intel_hal.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/gpu/metal_hal.c"), .flags = native_flags }); // empty off Apple
    lib.addCSourceFile(.{ .file = b.path("src/gpu/vulkan_hal.c"), .flags = native_flags }); // empty on Apple
    // Wuffs PNG/JPEG decoder (vendored): its own flags, not -Werror
    lib.addCSourceFile(.{ .file = b.path("src/third_party/wuffs_image.c"), .flags = &.{ "-std=c99", "-O2" } });
    if (target.result.cpu.arch == .x86_64 and target.result.os.tag != .windows) { // SysV asm
        lib.addAssemblyFile(b.path("src/cpu/gemv_bp2_zen5.S"));
        lib.addAssemblyFile(b.path("src/cpu/gemv_bp3_zen5.S"));
        lib.addAssemblyFile(b.path("src/cpu/gemv_q4_zen5.S"));
        lib.addAssemblyFile(b.path("src/cpu/gemm_zen5.S"));
    }
    const uipack_tests = addUi(b, lib);

    const exe = b.addExecutable(.{
        .name = "zn",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = &.{.{ .name = "zinc", .module = lib }},
        }),
    });
    // ELF: zlib-compress the debug sections (51 of 89 MB uncompressed); stack traces keep file:line
    if (target.result.os.tag == .linux and !strip) exe.compress_debug_sections = .zlib;
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    b.step("run", "Run zn").dependOn(&run_cmd.step);

    const preflight_cmd = b.addRunArtifact(exe);
    preflight_cmd.step.dependOn(b.getInstallStep());
    preflight_cmd.addArg("preflight");
    b.step("preflight", "Run M0 hardware preflight").dependOn(&preflight_cmd.step);

    const bench_cmd = b.addRunArtifact(exe);
    bench_cmd.step.dependOn(b.getInstallStep());
    bench_cmd.addArg("bench");
    b.step("bench", "Run M2 kernel benchmarks").dependOn(&bench_cmd.step);

    const lm_head_bench = b.addExecutable(.{
        .name = "bench-lm-head",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_lm_head.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    b.step("bench-lm-head", "Time full and restricted BF16 output projections").dependOn(&b.addRunArtifact(lm_head_bench).step);

    const indexer_bench = b.addExecutable(.{
        .name = "bench-indexer",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_indexer.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    indexer_bench.root_module.addIncludePath(b.path("src"));
    indexer_bench.root_module.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags }); // the pool pins threads
    const indexer_run = b.addRunArtifact(indexer_bench);
    indexer_run.addPassthruArgs();
    b.step("bench-indexer", "Time a prefill chunk's indexer selection, token by token and tiled").dependOn(&indexer_run.step);

    const ple_bench = b.addExecutable(.{
        .name = "bench-ple",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_ple.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    ple_bench.root_module.addIncludePath(b.path("src"));
    ple_bench.root_module.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags });
    const ple_run = b.addRunArtifact(ple_bench);
    ple_run.addPassthruArgs();
    b.step("bench-ple", "Time a prefill chunk's PLE row gather on the real n-gram table, cold and read ahead").dependOn(&ple_run.step);

    const ple_stream = b.addExecutable(.{
        .name = "bench-ple-stream",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_ple_stream.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    ple_stream.root_module.addIncludePath(b.path("src"));
    ple_stream.root_module.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags });
    const ple_stream_run = b.addRunArtifact(ple_stream);
    ple_stream_run.addPassthruArgs();
    b.step("bench-ple-stream", "PLE row cache hit rate and gather times on a calibration token stream; extract vs checkpoint").dependOn(&ple_stream_run.step);

    const lowram = b.addExecutable(.{
        .name = "bench-lowram",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_lowram.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const lowram_run = b.addRunArtifact(lowram);
    lowram_run.addPassthruArgs();
    b.step("bench-lowram", "Synthetic low-RAM benches: PLE direct reads, expert tiers, resume, KV spill").dependOn(&lowram_run.step);

    const vram_hold = b.addExecutable(.{
        .name = "vram-hold",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/vram_hold.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "zinc", .module = lib }},
        }),
    });
    const vram_hold_run = b.addRunArtifact(vram_hold);
    vram_hold_run.addPassthruArgs();
    b.step("vram-hold", "Hold all but N MB of VRAM (deterministic pressure): zig build vram-hold -- <free_mb> [secs]").dependOn(&vram_hold_run.step);

    const vram_frag = b.addExecutable(.{
        .name = "vram-frag",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/vram_frag.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "zinc", .module = lib }},
        }),
    });
    const vram_frag_run = b.addRunArtifact(vram_frag);
    vram_frag_run.addPassthruArgs();
    b.step("vram-frag", "Fragment VRAM into holes, then try a grow: zig build vram-frag -- [hole_mb] [grow_mb] [count]").dependOn(&vram_frag_run.step);
    b.step("bench-vram-frag", "bench-vram-frag: run vram-frag (the GPU-visible alias)").dependOn(&vram_frag_run.step);

    const grammar_bench = b.addExecutable(.{
        .name = "bench-grammar",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_grammar.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "zinc", .module = lib }},
        }),
    });
    const grammar_run = b.addRunArtifact(grammar_bench);
    grammar_run.addPassthruArgs();
    b.step("bench-grammar", "Time constraint masks on a real vocabulary and forced runs on the tiny model").dependOn(&grammar_run.step);

    const vision_bench = b.addExecutable(.{
        .name = "bench-vision",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_vision.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "zinc", .module = lib }},
        }),
    });
    const vision_run = b.addRunArtifact(vision_bench);
    vision_run.addPassthruArgs();
    b.step("bench-vision", "Time the vision tower at real shapes on random weights (CPU, or --gpu)").dependOn(&vision_run.step);

    const pages_bench = b.addExecutable(.{
        .name = "bench-kv-pages",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_kv_pages.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    pages_bench.root_module.addIncludePath(b.path("src"));
    pages_bench.root_module.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags });
    const pages_run = b.addRunArtifact(pages_bench);
    pages_run.addPassthruArgs();
    b.step("bench-kv-pages", "Time attention over paged against contiguous KV").dependOn(&pages_run.step);

    const conv_bench = b.addExecutable(.{
        .name = "bench-conv",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_conv.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    conv_bench.root_module.addIncludePath(b.path("src"));
    const conv_run = b.addRunArtifact(conv_bench);
    conv_run.addPassthruArgs();
    b.step("bench-conv", "Restore time of saved conversations at 8K/32K/128K tokens (synthetic files)").dependOn(&conv_run.step);

    const gptq_bench = b.addExecutable(.{
        .name = "bench-gptq",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_gptq.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    gptq_bench.root_module.addIncludePath(b.path("src"));
    gptq_bench.root_module.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags });
    b.step("bench-gptq", "Time GPTQ of synthetic experts at the real shapes").dependOn(&b.addRunArtifact(gptq_bench).step);

    const xq_bench = b.addExecutable(.{
        .name = "bench-xq",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_xq.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    xq_bench.root_module.addIncludePath(b.path("src"));
    xq_bench.root_module.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags });
    b.step("bench-xq", "Format prototypes (LUT, zero points, g64, trellis) on synthetic experts").dependOn(&b.addRunArtifact(xq_bench).step);

    const weight_error_bench = b.addExecutable(.{
        .name = "bench-weight-error",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_weight_error.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const weight_error_run = b.addRunArtifact(weight_error_bench);
    if (b.option([]const u8, "weight-error-args", "Arguments for bench-weight-error, split on spaces")) |raw| {
        var it = std.mem.tokenizeScalar(u8, raw, ' ');
        while (it.next()) |arg| weight_error_run.addArg(arg);
    }
    b.step("bench-weight-error", "Relative weight error of int8, int4, NVFP4 and SQ4 on checkpoint matrices").dependOn(&weight_error_run.step);

    const filters = b.option([]const []const u8, "test-filter", "Run only tests whose names contain this") orelse &.{};
    // tiers (tools/test_runner/tiers.zig, docs/TESTING.md): one binary, the runner picks the tests
    const runner: std.Build.Step.Compile.TestRunner = .{ .path = b.path("tools/test_runner/runner.zig"), .mode = .server };
    const tests = b.addTest(.{ .root_module = lib, .filters = filters, .test_runner = runner });
    // some tests keep MiBs on the stack (as Linux's main thread allows); Windows reserves 1 MiB
    if (target.result.os.tag == .windows) tests.stack_size = 64 << 20;
    // the CLI against a spawned `zn serve` of the tiny model (needs the binary's path)
    const exe_path = b.addOptions();
    exe_path.addOptionPath("zn_exe", exe.getEmittedBin());
    const e2e = b.addTest(.{ .name = "e2e", .filters = filters, .test_runner = runner, .root_module = b.createModule(.{
        .root_source_file = b.path("src/e2e_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "zinc", .module = lib }, .{ .name = "zn_exe", .module = exe_path.createModule() } },
    }) });
    const T = Tests{ .b = b, .lib = tests, .e2e = e2e, .ui = uipack_tests, .report = b.addExecutable(.{
        .name = "test-report",
        .root_module = b.createModule(.{ .root_source_file = b.path("tools/test_runner/report.zig"), .target = b.graph.host, .link_libc = true }),
    }) };
    T.tier("test", "Fast unit tier: no GPU, no spawned servers (docs/TESTING.md)", &.{"unit"}, false);
    T.tier("test-gpu", "GPU tier (ZINC_REQUIRE_GPU=1 turns its skips into failures)", &.{"gpu"}, false);
    T.tier("test-e2e", "End-to-end tier: forked serve, eval, shutdown", &.{"e2e"}, true);
    T.tier("test-all", "Every test: the push gate", &.{"all"}, true);

    // The matvec instances are generated from the descriptors (mv_gen.zig); the PTX steps
    // take the generated list as an input, and check-mvspec fails when it is stale.
    const mvspec = b.addExecutable(.{
        .name = "gen-mvspec",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/gen_mv_spec.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseFast,
            .link_libc = true,
            .imports = &.{
                .{ .name = "mvspec", .module = b.createModule(.{ .root_source_file = b.path("src/gen_mv_spec.zig") }) },
            },
        }),
    });
    const mvspec_run = b.addRunArtifact(mvspec);
    b.step("gen-mvspec", "Generate src/gpu/mv_spec_instances.inc from the model descriptors").dependOn(&mvspec_run.step);
    const mvspec_check = b.addRunArtifact(mvspec);
    mvspec_check.addArg("--check");
    b.step("check-mvspec", "Fail if src/gpu/mv_spec_instances.inc is stale").dependOn(&mvspec_check.step);

    // The PTX is committed so building needs no CUDA toolkit; this regenerates it.
    const nvcc = b.addSystemCommand(&.{ b.graph.environ_map.get("NVCC") orelse "nvcc", "-ptx", "-arch=compute_75", "-O3" });
    nvcc.addFileArg(b.path("src/gpu/matvec.cu"));
    nvcc.addFileInput(b.path("src/gpu/mv_spec.cuh"));
    nvcc.addFileInput(b.path("src/gpu/mv_spec_instances.inc"));
    nvcc.addFileInput(b.path("src/gpu/mm_skinny.cuh"));
    nvcc.addFileInput(b.path("src/gpu/gdn_tree.cuh"));
    nvcc.addFileInput(b.path("src/gpu/vision.cu"));
    nvcc.addFileInput(b.path("src/gpu/xexact.cuh"));
    nvcc.addArgs(&.{ "-o", "src/gpu/matvec.ptx" });
    // compute_80 (Ampere+): int8 mma m16n8k32, cp.async; loaded beside matvec.ptx on cc >= 8.0
    const nvcc80 = b.addSystemCommand(&.{ b.graph.environ_map.get("NVCC") orelse "nvcc", "-ptx", "-arch=compute_80", "-O3" });
    nvcc80.addFileArg(b.path("src/gpu/matvec_sm80.cu"));
    nvcc80.addArgs(&.{ "-o", "src/gpu/matvec_sm80.ptx" });
    // compute_120 (Blackwell+): 256-bit streaming loads/stores, wider dynamic-smem TC/GDN/expert tiles; loaded on cc >= 12.0
    const nvcc120 = b.addSystemCommand(&.{ b.graph.environ_map.get("NVCC") orelse "nvcc", "-ptx", "-arch=compute_120", "-O3" });
    nvcc120.addFileArg(b.path("src/gpu/matvec_sm120.cu"));
    nvcc120.addArgs(&.{ "-o", "src/gpu/matvec_sm120.ptx" });
    // compute_61 (Pascal) and PTX ISA 6.4 for old drivers: CUDA 13 nvcc dropped sm_61, clang has it
    const env = b.graph.environ_map;
    const clang = b.addSystemCommand(&.{ env.get("CLANG") orelse "clang++", "-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_61", "--cuda-feature=+ptx64", "-O3", "-S", "-Wno-unknown-cuda-version" });
    clang.addArg(b.fmt("--cuda-path={s}", .{env.get("CUDA_PATH") orelse "/opt/cuda"}));
    clang.addFileArg(b.path("src/gpu/matvec.cu"));
    clang.addFileInput(b.path("src/gpu/mv_spec.cuh"));
    clang.addFileInput(b.path("src/gpu/mv_spec_instances.inc"));
    clang.addFileInput(b.path("src/gpu/mm_skinny.cuh"));
    clang.addFileInput(b.path("src/gpu/gdn_tree.cuh"));
    clang.addFileInput(b.path("src/gpu/vision.cu"));
    clang.addFileInput(b.path("src/gpu/xexact.cuh"));
    clang.addArgs(&.{ "-o", "src/gpu/matvec_sm61.ptx" });
    const ptx = b.step("ptx", "Rebuild src/gpu/matvec.ptx, matvec_sm80.ptx, matvec_sm120.ptx (nvcc; NVCC=path) and matvec_sm61.ptx (clang++; CLANG, CUDA_PATH)");
    ptx.dependOn(&nvcc.step);
    ptx.dependOn(&nvcc80.step);
    ptx.dependOn(&nvcc120.step);
    ptx.dependOn(&clang.step);

    // The SPIR-V is committed too; this rebuilds it with glslc (shaderc; GLSLC=path).
    const spirv = b.step("spirv", "Rebuild src/gpu/vk/spv/*.spv from src/gpu/vk/*.comp (glslc)");
    for (@import("src/gpu/vk/kernels.zig").list) |k| {
        for ([_]bool{ false, true }) |dot| {
            if (dot and !k.dot) continue;
            const c = b.addSystemCommand(&.{ env.get("GLSLC") orelse "glslc", "-fshader-stage=compute", "--target-env=vulkan1.2", "-O", "-Isrc/gpu/vk" });
            c.addArg(b.fmt("-DK_{s}", .{k.name}));
            if (dot) c.addArg("-DDOT=1");
            c.addArgs(k.defs);
            c.addFileArg(b.path(b.fmt("src/gpu/vk/{s}.comp", .{k.src})));
            for ([_][]const u8{ "common", "exact", "topk", "skinny", "quant", "packed", "f16codes" }) |h| c.addFileInput(b.path(b.fmt("src/gpu/vk/{s}.glsl", .{h})));
            c.addArgs(&.{ "-o", b.fmt("src/gpu/vk/spv/{s}{s}.spv", .{ k.name, if (dot) ".dot" else "" }) });
            spirv.dependOn(&c.step);
        }
    }

    @import("tools/tune/build.zig").add(b);

    const check = b.step("check", "Compile the tests and the binary without running anything");
    check.dependOn(&tests.step);
    check.dependOn(&exe.step);
}

/// The test steps: each runs its tiers one after another (one heavy run at a time), then
/// prints the skips and the slowest tests (tools/test_runner/report.zig).
const Tests = struct {
    b: *std.Build,
    lib: *std.Build.Step.Compile,
    e2e: *std.Build.Step.Compile,
    ui: *std.Build.Step,
    report: *std.Build.Step.Compile,

    fn tier(t: Tests, name: []const u8, desc: []const u8, tiers: []const []const u8, with_e2e: bool) void {
        const b = t.b;
        const rep = b.addRunArtifact(t.report);
        var prev: *std.Build.Step = t.ui;
        for (tiers) |x| prev = t.run(t.lib, x, prev, rep);
        if (with_e2e) prev = t.run(t.e2e, "all", prev, rep);
        rep.step.dependOn(prev);
        b.step(name, desc).dependOn(&rep.step);
    }

    /// `c` for one tier after `after`. ZINC_PTX, ZINC_REQUIRE_GPU, ZINC_METAL, ZINC_ISA,
    /// ZINC_KERN_LIST, ZINC_GPU and the ZINC_VK_* switches pass through (and key the cache);
    /// temp files go under the zig cache (on disk: /tmp may be a ramdisk).
    fn run(t: Tests, c: *std.Build.Step.Compile, x: []const u8, after: *std.Build.Step, rep: *std.Build.Step.Run) *std.Build.Step {
        const b = t.b;
        const r = b.addRunArtifact(c);
        r.setName(b.fmt("test {s} ({s})", .{ c.name, x }));
        r.step.dependOn(after);
        r.setEnvironmentVariable("ZINC_TEST_TIER", x);
        for ([_][]const u8{ "ZINC_PTX", "ZINC_REQUIRE_GPU", "ZINC_TEST_VRAM_MIB", "ZINC_TEST_RUN", "ZINC_METAL", "ZINC_ISA", "ZINC_KERN_LIST", "ZINC_GPU", "ZINC_VK_DEVICE", "ZINC_VK_VALIDATE", "ZINC_VK_NO_DOT", "ZINC_VK_NO_COOP", "ZINC_VK_NO_IMPORT", "ZINC_VK_EAGER", "ZINC_VK_TRACE", "ZINC_VK_PROF", "ZINC_VK_PROF_SKIP", "ZINC_VK_ISA" }) |k|
            if (b.graph.environ_map.get(k)) |v| r.setEnvironmentVariable(k, v);
        const root = b.root.toString(b.allocator) catch @panic("oom");
        const tmp = b.fmt("{s}/.zig-cache/tmp", .{if (root.len == 0) "." else root});
        std.Io.Dir.cwd().createDirPath(b.graph.io, tmp) catch {};
        r.setEnvironmentVariable("TMPDIR", tmp);
        const tsv = b.fmt("{s}/test-{s}-{s}.tsv", .{ tmp, c.name, x });
        r.setEnvironmentVariable("ZINC_TEST_REPORT", tsv);
        rep.addArg(tsv);
        return &r.step;
    }
};

const UiMode = enum { auto, on, off };

/// Embeds the chat UI bundle in build/ui (scripts/get-ui.sh) as the module "ui_bundle";
/// returns the packer's tests.
fn addUi(b: *std.Build, lib: *std.Build.Module) *std.Build.Step {
    const mode = b.option(UiMode, "ui", "Embed the chat UI from build/ui: auto (if built), on (build it; needs bun), off") orelse .auto;
    const pack = b.addExecutable(.{
        .name = "uipack",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/uipack.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseSafe,
            .imports = &.{.{ .name = "static_ui", .module = b.createModule(.{ .root_source_file = b.path("src/server/static_ui.zig") }) }},
        }),
    });
    lib.addImport("ui_test_bundle", b.createModule(.{ .root_source_file = packUi(b, pack, b.path("src/testdata/ui"), null) }));

    // probed from the cwd (zig build runs at the repo root); removing the bundle reconfigures,
    // and without one every build reconfigures until it appears
    const built = if (std.Io.Dir.cwd().access(b.graph.io, "build/ui/index.html", .{})) |_| true else |_| false;
    if (built) b.dependOnFileMetadata(b.path("build/ui/index.html")) else b.graph.poisonCache();
    const bundle = switch (mode) {
        .off => null,
        .auto => if (built) packUi(b, pack, b.path("build/ui"), null) else null,
        .on => blk: {
            const get = b.addSystemCommand(&.{ "bash", "scripts/get-ui.sh", "build/ui" });
            get.has_side_effects = true; // it returns at once when build/ui matches its pinned commit
            break :blk packUi(b, pack, b.path("build/ui"), &get.step);
        },
    };
    if (bundle == null and mode != .off and b.graph.release_mode != .off)
        std.debug.print("warning: no web UI embedded: zn serve will show its fallback page; build with -Dui=on (needs bun)\n", .{});
    const stub = b.addWriteFiles().add("bundle.zig", "pub const files = .{};\n");
    lib.addImport("ui_bundle", b.createModule(.{ .root_source_file = bundle orelse stub }));

    return &b.addRunArtifact(b.addTest(.{ .root_module = pack.root_module })).step;
}

fn packUi(b: *std.Build, pack: *std.Build.Step.Compile, dir: std.Build.LazyPath, after: ?*std.Build.Step) std.Build.LazyPath {
    const run = b.addRunArtifact(pack);
    if (after) |s| run.step.dependOn(s);
    run.addDirectoryArg2(dir, .{ .make_absolute = true });
    const out = run.addOutputDirectoryArg("ui");
    _ = run.addDepFileOutputArg("ui.d");
    return out.path(b, "bundle.zig");
}
