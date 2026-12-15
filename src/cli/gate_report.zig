//! The gate's report: text for people, JSON for keeping.
const std = @import("std");
const check = @import("gate_check.zig");
const kld = @import("kld.zig");

/// What was measured, so a run can be repeated and compared.
pub const Meta = struct {
    commit: []const u8,
    model: []const u8,
    model_fingerprint: u64,
    experts: []const u8, // "none": the BF16 experts (the reference itself)
    experts_fingerprint: ?u64,
    kv: []const u8, // ZINC_KV as the state applied it
    ple: []const u8, // PLE n-gram rows: bf16 or a table codec
    act8: []const u8, // int8 activations on the GPU: on, off or n/a
    gpu_weights: []const u8, // trunk weights in VRAM: bf16, int8, tiered or n/a
    prefill: usize = 0, // --prefill N this run measured after (0: decode from token 0)
    trunk_cpu_bytes: u64 = 0, // trunk bytes upload left on the CPU (gpu_opt.pending.missing)
    gpu: []const u8,
    threads: usize,
    route_bias: f32 = 0, // ZINC_ROUTE_BIAS eps this run measured (0: off)
    thresholds_file: []const u8, // "built-in" for the defaults
};

pub fn writeText(w: *std.Io.Writer, m: *const Meta, r: *const check.Report) !void {
    try w.print("zn gate  commit {s}\n", .{m.commit});
    try w.print("  model {s} ({x:0>16})\n  experts {s}", .{ m.model, m.model_fingerprint, m.experts });
    if (m.experts_fingerprint) |f| try w.print(" ({x:0>16})", .{f});
    try w.print("\n  kv {s}, ple {s}, int8 activations {s}, gpu {s} (weights {s}), {d} threads", .{ m.kv, m.ple, m.act8, m.gpu, m.gpu_weights, m.threads });
    if (m.prefill > 0) try w.print(", prefill {d}", .{m.prefill});
    if (m.trunk_cpu_bytes > 0) try w.print(" ({d:.2} GiB of the trunk on the CPU: not what serve runs)", .{@as(f64, @floatFromInt(m.trunk_cpu_bytes)) / (1024.0 * 1024.0 * 1024.0)});
    try w.writeAll("\n");
    try w.print("  thresholds: {s}\n", .{m.thresholds_file});
    if (m.route_bias > 0) try w.print("  route bias eps {d}\n", .{m.route_bias});
    for (r.sets) |*s| try writeSet(w, s);
    try writeSet(w, &r.overall);
    for (r.missing) |n| try w.print("missing set '{s}': FAIL\n", .{n});
    if (r.sets.len == 0) try w.writeAll("no reference sets: FAIL\n");
    try w.print("gate {s}\n", .{switch (r.verdict) {
        .pass => "PASSED",
        .miss => "PASSED (targets missed)",
        .fail => "FAILED",
    }});
}

fn writeSet(w: *std.Io.Writer, s: *const check.Set) !void {
    const x = s.s;
    try w.print("{s} ({s}, {d} positions): KL mean {d:.5}, median {d:.5}, p99 {d:.5}, max {d:.5}; top-1 {d:.1}%, top-5 {d:.2}%, top-5 overlap {d:.1}%; ppl {d:.3} -> {d:.3}, delta {d:.3}\n", .{
        s.name,       @tagName(s.kind), x.positions,          x.kl_mean, x.kl_median, x.kl_p99,              x.kl_max,
        100 * x.top1, 100 * x.top5,     100 * x.top5_overlap, x.ppl_ref, x.ppl_got,   x.ppl_got - x.ppl_ref,
    });
    for (s.checks) |c| {
        const tag: []const u8 = switch (c.verdict) {
            .pass => "PASS",
            .miss => "MISS",
            .fail => "FAIL",
        };
        const op: []const u8 = if (c.higher) ">=" else "<=";
        try w.print("    {s:<20} {d:>9.5}  target {s}{d:.4}  fail past {d:.4}  {s}\n", .{ c.metric, c.value, op, c.limit.target, c.limit.fail, tag });
    }
    for (s.buckets, s.bucket_checks, kld.buckets) |b, bc, bk| {
        if (b.positions == 0) continue;
        try w.print("    [{s}] {d} positions: KL mean {d:.5}, p99 {d:.5}; top-1 {d:.1}%, ppl {d:.3} -> {d:.3}\n", .{ bk.name, b.positions, b.kl_mean, b.kl_p99, 100 * b.top1, b.ppl_ref, b.ppl_got });
        for (bc) |c| {
            try w.print("      {s:<18} {d:>9.5}  target <={d:.4}  fail past {d:.4}  {s}\n", .{ c.metric, c.value, c.limit.target, c.limit.fail, switch (c.verdict) {
                .pass => "PASS",
                .miss => "MISS",
                .fail => "FAIL",
            } });
        }
    }
}

/// null for NaN or infinity (JSON has neither)
fn fin(x: f64) ?f64 {
    return if (std.math.isFinite(x)) x else null;
}

fn hex(a: std.mem.Allocator, f: ?u64) !?[]const u8 {
    return if (f) |v| try std.fmt.allocPrint(a, "{x:0>16}", .{v}) else null;
}

const JCheck = struct { metric: []const u8, value: ?f64, target: f64, fail: f64, higher_is_better: bool, verdict: []const u8 };
const JBucket = struct {
    name: []const u8,
    positions: usize,
    kl_mean: ?f64,
    kl_p99: ?f64,
    kl_max: ?f64,
    top1: ?f64,
    ppl_ref: ?f64,
    ppl_got: ?f64,
};

const JSet = struct {
    name: []const u8,
    kind: []const u8,
    ref: []const u8,
    positions: usize,
    kl_mean: ?f64,
    kl_median: ?f64,
    kl_p99: ?f64,
    kl_max: ?f64,
    top1: ?f64,
    top5: ?f64,
    top5_overlap: ?f64,
    ppl_ref: ?f64,
    ppl_got: ?f64,
    ppl_delta: ?f64,
    ppl_ref_own: ?f64,
    nonfinite_positions: usize,
    checks: []JCheck,
    buckets: []JBucket,
    verdict: []const u8,
};

fn jset(a: std.mem.Allocator, s: *const check.Set) !JSet {
    const cs = try a.alloc(JCheck, s.checks.len);
    for (s.checks, cs) |c, *j| j.* = .{ .metric = c.metric, .value = fin(c.value), .target = c.limit.target, .fail = c.limit.fail, .higher_is_better = c.higher, .verdict = @tagName(c.verdict) };
    var bs: std.ArrayList(JBucket) = .empty;
    for (s.buckets, kld.buckets) |b, bk| {
        if (b.positions == 0) continue;
        try bs.append(a, .{ .name = bk.name, .positions = b.positions, .kl_mean = fin(b.kl_mean), .kl_p99 = fin(b.kl_p99), .kl_max = fin(b.kl_max), .top1 = fin(b.top1), .ppl_ref = fin(b.ppl_ref), .ppl_got = fin(b.ppl_got) });
    }
    const x = s.s;
    return .{
        .name = s.name,
        .kind = @tagName(s.kind),
        .ref = s.path,
        .positions = x.positions,
        .kl_mean = fin(x.kl_mean),
        .kl_median = fin(x.kl_median),
        .kl_p99 = fin(x.kl_p99),
        .kl_max = fin(x.kl_max),
        .top1 = fin(x.top1),
        .top5 = fin(x.top5),
        .top5_overlap = fin(x.top5_overlap),
        .ppl_ref = fin(x.ppl_ref),
        .ppl_got = fin(x.ppl_got),
        .ppl_delta = fin(x.ppl_got - x.ppl_ref),
        .ppl_ref_own = fin(s.ref_ppl),
        .nonfinite_positions = x.nonfinite,
        .checks = cs,
        .buckets = bs.items,
        .verdict = @tagName(s.verdict),
    };
}

pub fn writeJson(a: std.mem.Allocator, w: *std.Io.Writer, m: *const Meta, th: *const check.Thresholds, r: *const check.Report) !void {
    const sets = try a.alloc(JSet, r.sets.len);
    for (r.sets, sets) |*s, *j| j.* = try jset(a, s);
    const doc = .{
        .schema = "zinc-gate/1",
        .commit = m.commit,
        .model = .{ .path = m.model, .fingerprint = try hex(a, m.model_fingerprint) },
        .experts = .{ .path = m.experts, .fingerprint = try hex(a, m.experts_fingerprint) },
        .codecs = .{ .kv = m.kv, .ple = m.ple, .int8_activations = m.act8, .gpu_weights = m.gpu_weights },
        .prefill = m.prefill,
        .trunk_cpu_bytes = m.trunk_cpu_bytes,
        .gpu = m.gpu,
        .threads = m.threads,
        .route_bias = m.route_bias,
        .thresholds = .{ .file = m.thresholds_file, .values = th.* },
        .sets = sets,
        .overall = try jset(a, &r.overall),
        .missing_sets = r.missing,
        .verdict = @tagName(r.verdict),
    };
    try std.json.Stringify.value(doc, .{ .whitespace = .indent_1 }, w);
    try w.writeAll("\n");
}
