//! Which tier each test belongs to, by its full name ("engine.gpu_test.test.…"): a prefix
//! (a file) or a substring (one test). unit: `zig build test`; all: every test.
//! The gpu list is what a full run on a GPU machine saw touch the GPU (the report flags
//! a unit-tier test that tries, and the unit tier hides the GPU from it).
const std = @import("std");

pub const Tier = enum { unit, gpu, e2e, all };

/// Processes: forked servers, signals, sandboxes (bwrap; "in the sandbox": the eval
/// judges), MCP servers over stdio.
const e2e = [_][]const u8{
    "cli.serve_stop_test.", "cli.serve_conv_test.",          "cli.serve_prefix_test.", "sys.shutdown_test.",
    "sys.resid_test.",      "sys.child.",                    "tools.sandbox_test.",    "eval.sandbox.",
    "eval.coding.",         "tools.mcp_test.test.mcp stdio", "run_code",               "in the sandbox",
};

const gpu = [_][]const u8{
    // every test in these files
    "engine.batch_dev_test.",
    "engine.batch_pp_test.",
    "engine.defer_round_test.",
    "engine.defer_test.",
    "engine.handoff_test.",
    "engine.ple_gpu_test.",
    "engine.ple_vram_test.",
    "engine.pf_attn_test.",
    "engine.prefill_vram_test.",
    "engine.pf_xcache_test.",
    "engine.prefill_dev.",
    "engine.ttft_test.",
    "engine.verify_test.",
    "engine.vision_gpu_test.",
    "engine.xadapt_test.",
    "engine.xrot_test.",
    "engine.xslab_test.",
    "gpu.kernels.",
    "server.defer_sched_test.",
    "server.vram_own_test.",
    "engine.vram_share_test.",
    "engine.gpu_test.",
    "engine.attn_dev_test.",
    "engine.determinism_test.",
    "engine.xcache_test.",
    "engine.xpf_test.",
    "engine.q8g_test.",
    "gpu.hal.test.",
    "gpu.hip_test.",
    "engine.skinny_test.",
    "engine.round_x_test.",
    "engine.chain_test.",
    "engine.xroute_test.",
    "engine.split_test.",
    "engine.tlsplit_test.",
    "engine.needle_test.",
    "engine.pf_sel_test.",
    "engine.route_test.",
    "mem.mem_gpu_test.",
    // and these tests in mixed files
    "ZINC_PTX=61 loads",
    "on the GPU",
    "an injected GPU fault",
    "VRAM pressure at admission",
    "ZINC_KV_VRAM_ONLY refuses",
    "concurrent streams under VRAM pressure",
    "GPU trunk",
    "device",
    "drafts kept and cut per request",
    "VRAM slot",
    "specialized matvecs match",
    "prefill matches step-by-step",
    "q8r64 entries give the logits",
    "bitplane head experts",
    "unplanned plan (no room)",
    "PTX twin",
    "engine.fused_q_test.",
    "engine.parity_gpu_test.",
    "engine.q6_kernel_test.",
    "engine.q6_dispatch_test.",
    "gpu.vulkan.",
    "cli.gpu_opt.test.item 3",
    "cli.gpu_opt.test.gpu auto: a failed weight upload",
    "cli.gpu_opt.test.offload group: a failed group upload",
    "gate --prefill sets st.trunk",
};

pub fn of(name: []const u8) Tier {
    for (e2e) |p| if (std.mem.find(u8, name, p) != null) return .e2e;
    for (gpu) |p| if (std.mem.find(u8, name, p) != null) return .gpu;
    return .unit;
}
