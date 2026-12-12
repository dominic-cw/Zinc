//! The Vulkan kernels: name (as in matvec.cu), source file in this directory, extra glslc
//! defines; dot: also built with the int8 dot-product instructions (name.dot.spv). Each is
//! compiled with -DK_<name> to spv/<name>.spv by `zig build spirv` (glslc), and committed.
pub const Kernel = struct { name: []const u8, src: []const u8, defs: []const []const u8 = &.{}, dot: bool = false };

pub const list = [_]Kernel{
    .{ .name = "mv_warp_bf16", .src = "matvec", .defs = &.{ "-DWARP", "-DE=0" } },
    .{ .name = "mv_block_bf16", .src = "matvec", .defs = &.{ "-DBLOCK", "-DE=0" } },
    .{ .name = "mm_bf16", .src = "matvec", .defs = &.{ "-DMM", "-DE=0" } },
    .{ .name = "mv_warp_f16", .src = "matvec", .defs = &.{ "-DWARP", "-DE=1" } },
    .{ .name = "mv_block_f16", .src = "matvec", .defs = &.{ "-DBLOCK", "-DE=1" } },
    .{ .name = "mm_f16", .src = "matvec", .defs = &.{ "-DMM", "-DE=1" } },
    .{ .name = "mv_warp_f32", .src = "matvec", .defs = &.{ "-DWARP", "-DE=2" } },
    .{ .name = "mv_block_f32", .src = "matvec", .defs = &.{ "-DBLOCK", "-DE=2" } },
    .{ .name = "mm_f32", .src = "matvec", .defs = &.{ "-DMM", "-DE=2" } },
    .{ .name = "mv_warp_q8", .src = "matvec", .defs = &.{ "-DWARP", "-DQ8" } },
    .{ .name = "mv_block_q8", .src = "matvec", .defs = &.{ "-DBLOCK", "-DQ8" } },
    .{ .name = "mm_q8", .src = "matvec", .defs = &.{ "-DMM", "-DQ8" } },
    .{ .name = "mv_warp_q8g", .src = "matvec", .defs = &.{ "-DWARP", "-DQ8G" } },
    .{ .name = "mv_block_q8g", .src = "matvec", .defs = &.{ "-DBLOCK", "-DQ8G" } },
    .{ .name = "mm_q8g", .src = "matvec", .defs = &.{ "-DMM", "-DQ8G" } },
    .{ .name = "k_quant_x", .src = "matvec" },
    .{ .name = "mv_warp_q8q8", .src = "matvec", .dot = true },
    .{ .name = "mv_block_q8q8", .src = "matvec", .dot = true },
    .{ .name = "mmw_bf16", .src = "matvec", .defs = &.{ "-DSKINNY", "-DT=32", "-DE=0" } },
    .{ .name = "mmb_bf16", .src = "matvec", .defs = &.{ "-DSKINNY", "-DT=256", "-DE=0" } },
    .{ .name = "mmw_f16", .src = "matvec", .defs = &.{ "-DSKINNY", "-DT=32", "-DE=1" } },
    .{ .name = "mmb_f16", .src = "matvec", .defs = &.{ "-DSKINNY", "-DT=256", "-DE=1" } },
    .{ .name = "mmw_f32", .src = "matvec", .defs = &.{ "-DSKINNY", "-DT=32", "-DE=2" } },
    .{ .name = "mmb_f32", .src = "matvec", .defs = &.{ "-DSKINNY", "-DT=256", "-DE=2" } },
    .{ .name = "mmw_q8", .src = "matvec", .defs = &.{ "-DSKINNY", "-DT=32", "-DQ8" } },
    .{ .name = "mmb_q8", .src = "matvec", .defs = &.{ "-DSKINNY", "-DT=256", "-DQ8" } },
    .{ .name = "mmw_q8q8", .src = "matvec", .defs = &.{ "-DSKINNY", "-DT=32", "-DQQ" }, .dot = true },
    .{ .name = "mmb_q8q8", .src = "matvec", .defs = &.{ "-DSKINNY", "-DT=256", "-DQQ" }, .dot = true },
} ++ each("trunk", &.{
    "k_group_rms",   "k_rank_act",  "k_mix",        "k_inject_act", "k_inject",     "k_inject_raw",
    "k_moe_out",     "k_gdn_conv",  "k_l2norm",     "k_gdn_head",   "k_silu_mul",   "k_add_scaled_sig",
    "k_add",         "k_argmax",    "k_argmax_fin", "k_spin",       "k_handoff",    "k_fetch",
    "k_group_rms_q", "k_add_rms_q", "k_rank_act_q", "k_mix_q",      "k_silu_mul_q", "k_ple_core", "k_ple_gather", "k_ple_norm_n", "k_ple_conv_n", "k_ple_ring_n", "k_add_rms_qn", "k_add_bc",
}) ++ each("gdn", &.{
    "k_gdn_head1", "k_gdn_head1n", "k_gdn_conv_head1n", "k_gdn_conv_n", "k_gdn_conv_nh", "k_l2norm_n", "k_gdn_head_n", "k_gdn_head_n128",
}) ++ each("moe", &.{
    "k_xc_act", "k_route", "k_route_rows", "k_route_n",     "k_xc_act_rot", "k_rot_quant_xn", "k_xe_quant",
    "k_xe_act", "k_xe_sum", "k_xe_sum_rows", "k_xe_rot_x",   "k_xe_act_rot",
}) ++ each("attn", &.{
    "k_attn_prep",   "k_attn_prepq",   "k_attn_key8",    "k_nv4_rows",       "k_attn_score", "k_attn_score8", "k_attn_topk",
    "k_attn_attend", "k_attn_attend4", "k_attn_combine", "k_attn_combine_q", "k_pf_topk",    "k_pf_qprep",    "k_pf_score",
    "k_pf_attend",
}) ++ each("gdn_tree", &.{ "k_gdn_conv_t", "k_gdn_head_t", "k_gdn_head_t128" }) ++ each("dflash", &.{ "k_df_conv", "k_df_rope", "k_df_ring", "k_df_attn", "k_df_topk" }) ++ each("prefill", &.{"k_xpf_sum"}) ++ each("gdnc", &.{ "k_gdn_prep", "k_gdn_state", "k_gdn_out" }) ++ [_]Kernel{
    .{ .name = "mm_q8q8", .src = "prefill", .dot = true },
    .{ .name = "k_xpf_gu", .src = "prefill", .dot = true },
    .{ .name = "k_xpf_dn", .src = "prefill", .dot = true },
    // prefill's experts read where decode keeps them resident (xcache's slots)
    .{ .name = "k_xpf_gu_r", .src = "prefill", .defs = &.{ "-DK_k_xpf_gu", "-DRES" }, .dot = true },
    .{ .name = "k_xpf_gu4_r", .src = "prefill", .defs = &.{ "-DK_k_xpf_gu", "-DRES", "-DGU4" }, .dot = true },
    .{ .name = "k_xpf_dn_r", .src = "prefill", .defs = &.{ "-DK_k_xpf_dn", "-DRES" }, .dot = true },
    .{ .name = "k_xe_mv", .src = "moe", .dot = true },
    // a round's rows at once (xcache.runRoutedRows)
    .{ .name = "k_xe_mvr", .src = "moe", .defs = &.{ "-DK_k_xe_mv", "-DROWS" }, .dot = true },
    .{ .name = "k_xe_rot_xn", .src = "moe", .defs = &.{ "-DK_k_xe_rot_x", "-DROWS" } },
    .{ .name = "k_xe_sum_n", .src = "moe" },
    // cooperative matrices: loaded where the device has them
    .{ .name = "mm_q8q8_tc", .src = "coop" },
    .{ .name = "k_pf_attend_h", .src = "attn" }, // prefill attention, f16 cooperative matrices
    .{ .name = "k_pf_attend_h2", .src = "attn" },
    .{ .name = "mm_q8q8_h", .src = "coop" }, // prefill: f16 operands, F32 sums (Vulkan)
    .{ .name = "mm_bf16_h", .src = "coop" },
    // the q4g trunk (ZINC_TRUNK_Q4)
    .{ .name = "mvn_q4q8", .src = "q4", .dot = true },
    .{ .name = "mm_q4_h", .src = "q4" },
    .{ .name = "k_hc_up_mix_q4", .src = "q4" },
    .{ .name = "k_xpf_gu_tc", .src = "prefill", .defs = &.{ "-DK_k_xpf_gu", "-DCOOP" } },
    .{ .name = "k_xpf_dn_tc", .src = "prefill", .defs = &.{ "-DK_k_xpf_dn", "-DCOOP" } },
    .{ .name = "k_xpf_gu_r_tc", .src = "prefill", .defs = &.{ "-DK_k_xpf_gu", "-DRES", "-DCOOP" } },
    .{ .name = "k_xpf_gu4_r_tc", .src = "prefill", .defs = &.{ "-DK_k_xpf_gu", "-DRES", "-DGU4", "-DCOOP" } },
    .{ .name = "k_xpf_dn_r_tc", .src = "prefill", .defs = &.{ "-DK_k_xpf_dn", "-DRES", "-DCOOP" } },
    // resident Q4 experts on f16 cooperative matrices (xpf_res.zig)
    .{ .name = "k_xpf_gu_h", .src = "prefill" },
    .{ .name = "k_xpf_dn_h", .src = "prefill" },
    .{ .name = "k_xpf_gu_h2", .src = "prefill" },
    .{ .name = "k_xpf_dn_h2", .src = "prefill" },
};

/// Kernels of one source with no extra defines.
fn each(comptime src: []const u8, comptime names: []const []const u8) [names.len]Kernel {
    var out: [names.len]Kernel = undefined;
    for (names, &out) |n, *k| k.* = .{ .name = n, .src = src };
    return out;
}
