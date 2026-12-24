//! The startup plan (placement.zig's rules over this model and machine) and `zn plan`, which
//! prints it for the real model's sizes without loading anything.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const engine = @import("../engine/model.zig");
const attn_dev = @import("../engine/attn_dev.zig");
const xcache = @import("../engine/xcache.zig");
const slots = @import("../server/slots.zig");
const load = @import("load.zig");
const placement = engine.placement;
const prec = engine.gpu_prec;
const os = @import("../sys/os.zig");
const vram_knobs = @import("vram_knobs.zig");

/// The model's sizes as the allocators count them.
pub fn sizesOf(model: *const engine.Model, experts_file: u64) placement.Sizes {
    const c = &model.cfg;
    const z = engine.offload.classSizes(model);
    const m = attn_dev.Dims.of(c);
    var n_attn: usize = 0;
    for (model.layers) |l| n_attn += @intFromBool(l.kind == .indexed_attention);
    const int8 = tier(z, prec.default_exact, prec.default_fine);
    const conv = slots.perConversation(model, 0);
    return .{
        .trunk = .{ int8, tier(z, prec.roomy_exact, prec.default_fine), tier(z, "all", "") },
        .mirror_tok = if (m.ok()) n_attn * m.tokBytes() else 0,
        .mirror_tok_i8 = if (m.ok() and c.head_dim % @import("../kv/int8kv.zig").blk == 0) n_attn * (2 * m.nkv * @import("../kv/int8kv.zig").rowBytes(m.hd) + 4 * m.D / m.gsz) else 0,
        .mirror_tok_nv4 = if (m.ok() and c.head_dim % @import("../kv/nvfp4.zig").blk == 0) n_attn * (2 * m.nkv * @import("../kv/nvfp4.zig").rowBytes(m.hd) + 4 * m.D / m.gsz) else 0,
        .mirror_align = 8 * m.gsz,
        .mtp_dense = int8 / @max(1, model.layers.len) + 2 * c.hidden_size * c.hidden_size + draftRows(c),
        .mtp_experts = engine.mtp_x.gpuBytes(c), // placement reserves them only when the head is asked for
        .mtp_tok = m.tokBytes(),
        .mtp_tok_i8 = if (c.head_dim % @import("../kv/int8kv.zig").blk == 0) 2 * m.nkv * @import("../kv/int8kv.zig").rowBytes(m.hd) + 4 * m.D / m.gsz else 0,
        .mtp_tok_nv4 = if (c.head_dim % @import("../kv/nvfp4.zig").blk == 0) 2 * m.nkv * @import("../kv/nvfp4.zig").rowBytes(m.hd) + 4 * m.D / m.gsz else 0,
        // only bitplane experts can be cached or resident
        .slot = if (model.layers.len > 0 and model.layers[0].moe.bp != null) xcache.XCache.slotBytesBits(c.hidden_size, c.moe_inter, @import("../engine/bpx.zig").widest(model)) else 0,
        .layers = model.layers.len,
        .experts = c.num_experts,
        .experts_file = experts_file,
        .conv_tok = slots.perConversation(model, 1) - conv,
        .conv_fixed = conv,
        .keys_tok = n_attn * c.idx_head_dim * 4 / @max(1, c.idx_group) + 1,
        .gather = @import("../engine/pf_attn.zig").PfAttn.gatherBytes(c),
    };
}

/// The MTP head's own lm_head rows (its draft vocabulary as int8; none: it shares the model's).
fn draftRows(c: anytype) u64 {
    const n = engine.draft_vocab.wanted();
    return if (n == 0 or n >= c.vocab_size) 0 else n * @import("../engine/mat.zig").q8RowBytes(c.hidden_size);
}

/// VRAM of the trunk with `exact` classes bf16 and `fine` ones int8 per 32 (as gpu_prec.of).
fn tier(z: anytype, exact: []const u8, fine: []const u8) u64 {
    var n: u64 = 0;
    for (z, 0..) |s, i| {
        const cls: prec.Class = @fromBackingInt(@intCast(i));
        n += if (cls == .router or std.mem.eql(u8, exact, "all") or prec.inList(exact, cls)) s.bf16 else if (prec.inList(fine, cls)) s.fine else s.q8;
    }
    return n;
}

/// Plan this run (free VRAM now, RAM before loading), set the hooks, print the line.
pub fn startup(model: *const engine.Model, free_vram: ?u64, out: *std.Io.Writer) !placement.Plan {
    const p = placement.plan(sizesOf(model, placement.experts_file), free_vram, placement.ram_free, placement.want.fromEnv());
    placement.current = p;
    placement.mtp_pending = p.mtp_bytes + p.dflash_bytes;
    // With no GPU these stay untouched: there is no mirror to size, and a later CPU run in
    // the same process (tests) must not inherit a plan's caps.
    if (p.vram != null) {
        attn_dev.max_cap = p.attn_cap;
        attn_dev.plan_grant = @intCast(p.attn_bytes);
        // the lazy long grant only when asked for (ZINC_LONG_KEYS=1; off by default, unmeasured).
        // --long-reserve needs none: its keys are in plan_grant, so needLong stays false.
        const lk = std.c.getenv("ZINC_LONG_KEYS");
        attn_dev.long_on = lk != null and !std.mem.eql(u8, std.mem.span(lk.?), "0");
        attn_dev.long_keys = @intCast(placement.keysGrant(sizesOf(model, placement.experts_file), p.ctx));
        if (@import("../gpu/hal.zig").vulkan()) attn_dev.idx_fp8 = true;
        @import("../engine/pf_attn.zig").PfAttn.gather_vram = if (p.gather_bytes > 0) p.gather_bytes else null;
    }
    try placement.format(p, out);
    try out.flush();
    return p;
}

/// The plan for the real model's sizes: free figures as given, else this machine's.
pub fn dry(io: std.Io, gpa: std.mem.Allocator, w: placement.Want, vram: ?u64, ram: ?u64, gpu: bool, out: *std.Io.Writer) !void {
    _ = try dryPlan(io, gpa, w, vram, ram, gpu, out);
}

/// dry, and the plan it printed (null on a Mac: one pool, placement_mac.zig).
fn dryPlan(io: std.Io, gpa: std.mem.Allocator, w: placement.Want, vram: ?u64, ram: ?u64, gpu: bool, out: *std.Io.Writer) !?placement.Plan {
    if (os.darwin) {
        try macDry(w.ctx, gpu, out);
        return null;
    }
    const v = vram orelse if (gpu) probeVram(gpa) else null;
    const r = ram orelse nonZero(load.availableRam(io));
    const p = placement.plan(placement.qwen4, v, r, w.fromEnv());
    try placement.format(p, out);
    try longLine(p, out);
    try @import("../engine/xtier_plan.zig").table(out);
    if (engine.ram_budget.effective()) |n| {
        const pp: engine.ram_budget.Params = .{ .trunk_on_gpu = gpu };
        if (engine.ram_budget.split(placement.qwen4, n, w.ctx, pp)) |b| try engine.ram_budget.format(b, engine.ram_budget.fitAt(b, placement.qwen4.conv_tok + placement.qwen4.keys_tok), out) else |_| try engine.ram_budget.refusal(placement.qwen4, n, pp, out);
    }
    try out.flush();
    return p;
}

/// The ledger's table as serve's /zinc/stats shows it, with the plan's figures only.
fn ledger(p: placement.Plan, out: *std.Io.Writer) !void {
    const mem = @import("../mem/mem.zig");
    var buf: [mem.max_rows]mem.Row = undefined;
    try out.writeAll("\nmemory by account (serve's /zinc/stats shows what each holds):\n");
    try mem.table(mem.plannedRows(&buf, placement.planned(p)), .{}, out);
    try out.flush();
}

/// One pool on a Mac (placement_mac.zig): its RAM and, with gpu, Metal's working set.
fn macDry(ctx: usize, gpu: bool, out: *std.Io.Writer) !void {
    const hal = @import("../gpu/hal.zig");
    const pm = @import("../engine/placement_mac.zig");
    const ram = if (os.macMem()) |m| m.total else 0;
    const ws = if (gpu and hal.metal and hal.Backend.init(0)) hal.Backend.info().?.vram_total else 0;
    const m: pm.Mac = .{ .ram = ram, .working_set = ws };
    try pm.format(pm.plan(placement.qwen4, pm.qwen4_weights, m, ctx), m, ctx, out);
    try out.flush();
}

/// What the --ctx cap needs past the mirror (docs/35): every layer's index keys on the GPU,
/// and the KV in RAM, NVFP4 past --kv-nvfp4-after.
fn longLine(p: placement.Plan, out: *std.Io.Writer) !void {
    if (p.ctx <= placement.working) return;
    const m = @import("../engine/long_cost.zig").mem(.{}, p.ctx);
    const f = struct {
        fn g(x: u64) f64 {
            return @as(f64, @floatFromInt(x)) / (1 << 30);
        }
    }.g;
    try out.print("at {d}K tokens: index keys {d:.2} GiB of VRAM when a conversation gets there (FP8 {d:.2}; mirror now {d:.2}), KV {d:.2} GiB of RAM in NVFP4 ({d:.2} BF16) + keys {d:.2}\n", .{ p.ctx >> 10, f(m.keys_f32), f(m.keys_f8), f(p.attn_bytes), f(m.kv_nv4), f(m.kv_bf16), f(m.keys_f32) });
}

fn probeVram(gpa: std.mem.Allocator) ?u64 {
    const g = engine.Gpu.init(gpa, 0) catch return null;
    defer g.deinit();
    return nonZero(g.freeVram());
}

fn nonZero(x: u64) ?u64 {
    return if (x == 0) null else x;
}

/// `zn plan [--vram-free 12G] [--ram-free 50G] [--ctx N] [--sessions N] [--mtp] [--ple 19G] [--cpu] [--kv bf16|int8|nvfp4] [--borrow] [--vram-keep MIB] [--expert-cache-max MIB]`
/// The last two as serve takes them (flag, ZINC_*, config.json: vram_knobs.zig).
pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var w: placement.Want = .{ .sessions = 3 };
    var knobs: vram_knobs.Knobs = .{};
    var vram: ?u64 = null;
    var ram: ?u64 = null;
    var gpu = true;
    var ctx_set = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--mtp")) {
            w.mtp = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--cpu")) {
            gpu = false;
            continue;
        }
        if (std.mem.eql(u8, a, "--borrow")) {
            w.borrow = true;
            continue;
        }
        if (i + 1 >= args.len) return badFlag(out, a);
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, a, "--kv")) {
            w.kv = if (std.mem.eql(u8, v, "int8")) .int8 else if (std.mem.eql(u8, v, "nvfp4")) .nvfp4 else if (std.mem.eql(u8, v, "bf16")) .bf16 else return badFlag(out, a);
        } else if (std.mem.eql(u8, a, "--vram-free")) vram = placement.parseSize(v) orelse return badFlag(out, a) else if (std.mem.eql(u8, a, "--ram-free")) ram = placement.parseSize(v) orelse return badFlag(out, a) else if (std.mem.eql(u8, a, "--ple")) w.ple = placement.parseSize(v) orelse return badFlag(out, a) else if (std.mem.eql(u8, a, "--ctx")) {
            w.ctx = std.fmt.parseInt(usize, v, 10) catch return badFlag(out, a);
            ctx_set = true;
        } else if (std.mem.eql(u8, a, "--sessions")) w.sessions = std.fmt.parseInt(usize, v, 10) catch return badFlag(out, a) else if (std.mem.eql(u8, a, "--vram-keep")) {
            knobs.keep = vram_knobs.parse(v) orelse return usage(out);
        } else if (std.mem.eql(u8, a, "--expert-cache-max")) knobs.cache_max = vram_knobs.parse(v) orelse return usage(out) else return badFlag(out, a);
    }
    const home = if (libc.getenv("HOME")) |h| std.mem.span(h) else "/tmp";
    const k = vram_knobs.resolve(knobs, @import("wizard.zig").loadDeviceConfig(io, home));
    w.keep = k.keep;
    w.xcache_max = k.cache_max;
    if (os.darwin and !ctx_set) w.ctx = 8192; // 1M tokens of KV do not fit beside the model in 16-24 GB
    if (try dryPlan(io, gpa, w, vram, ram, gpu, out)) |p| try ledger(p, out);
    return 0;
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn plan [--vram-free 12G] [--ram-free 50G] [--ctx N] [--sessions N] [--mtp] [--ple 19G] [--cpu] [--kv bf16|int8|nvfp4] [--borrow] [--vram-keep MIB] [--expert-cache-max MIB] [--ram N | --lite]\n");
    try out.flush();
    return @backingInt(@import("../config.zig").ExitCode.usage);
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    if (std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h")) {
        try out.writeAll("usage: zn plan [--vram-free 12G] [--ram-free 50G] [--ctx N] [--sessions N] [--mtp] [--ple 19G] [--cpu] [--kv bf16|int8|nvfp4] [--borrow] [--ram N | --lite]\n");
        try out.flush();
        return @backingInt(@import("../config.zig").ExitCode.ok);
    }
    // the flag name is user text: never let it into a telemetry ring
    try @import("telemetry.zig").unmirroredPrint(out, "zn plan: unknown flag '{s}'\n", .{flag});
    try out.writeAll("usage: zn plan [--vram-free 12G] [--ram-free 50G] [--ctx N] [--sessions N] [--mtp] [--ple 19G] [--cpu] [--kv bf16|int8|nvfp4] [--borrow] [--vram-keep MIB] [--expert-cache-max MIB] [--ram N | --lite]\n");
    try out.flush();
    return @backingInt(@import("../config.zig").ExitCode.usage);
}

test "the tiny model's sizes follow the allocators" {
    const gpa = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    const z = sizesOf(&model, 1000);
    const c = &model.cfg;
    try std.testing.expect(z.trunk[0] <= z.trunk[1] and z.trunk[1] <= z.trunk[2]);
    try std.testing.expectEqual(engine.offload.needed(&model), z.trunk[2]);
    // 2 attention layers x (K and V of 2 heads x 32 dims, BF16, + 16-dim keys a 4-token group)
    try std.testing.expectEqual(@as(u64, 2 * (4 * 2 * 32 + 4 * 16 / 4)), z.mirror_tok);
    try std.testing.expectEqual(slots.perConversation(&model, 100), 100 * z.conv_tok + z.conv_fixed);
    try std.testing.expectEqual(@as(usize, c.num_experts), z.experts);
    try std.testing.expectEqual(engine.mtp_x.gpuBytes(c), z.mtp_experts); // else the head's experts stay on the host
}

test "plan: --help returns 0 and a bad --kv names the flag" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try std.testing.expectEqual(@as(u8, 0), try run(std.testing.io, std.testing.allocator, &.{"--help"}, &out.writer));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn plan ") != null);
    var out2: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out2.deinit();
    try std.testing.expectEqual(@as(u8, 1), try run(std.testing.io, std.testing.allocator, &.{ "--kv", "x" }, &out2.writer));
    try std.testing.expect(std.mem.indexOf(u8, out2.written(), "zn plan: unknown flag '--kv'") != null);
}

test "plan arguments" {
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try std.testing.expectEqual(@as(u8, 1), try run(std.testing.io, std.testing.allocator, &.{"--vram-free"}, &w));
    try std.testing.expectEqual(@as(u8, 1), try run(std.testing.io, std.testing.allocator, &.{ "--vram-free", "x" }, &w));
}

test "plan: an unknown flag names the flag, shows usage, exits nonzero" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const code = try run(std.testing.io, std.testing.allocator, &.{"--bogus"}, &out.writer);
    try std.testing.expectEqual(@as(u8, 1), code);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "zn plan: unknown flag '--bogus'\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn plan ") != null);
}

test "zn plan prints the plan by ledger account" {
    if (os.darwin) return error.SkipZigTest; // one pool there: placement_mac.zig
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try std.testing.expectEqual(@as(u8, 0), try run(std.testing.io, std.testing.allocator, &.{ "--vram-free", "8G", "--ram-free", "12G" }, &out.writer));
    const w = out.written();
    try std.testing.expect(std.mem.indexOf(u8, w, "\nmemory by account (serve's /zinc/stats shows what each holds):\npool  account   held      plan      note\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, w, "\nvram  trunk     -         2.") != null); // the int8 trunk, ~2.2 GiB
    try std.testing.expect(std.mem.indexOf(u8, w, "\nram   kv        -         ") != null);
}

test "the MTP head's draft vocabulary rows count in its VRAM (66 MiB for Qwen4's 32K)" {
    try std.testing.expectEqual(@as(u64, 32768 * 2112), draftRows(.{ .vocab_size = 248320, .hidden_size = 2048 }));
    try std.testing.expectEqual(@as(u64, 0), draftRows(.{ .vocab_size = 320, .hidden_size = 64 }));
}

test "startup with no GPU sets no mirror globals" {
    const gpa = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    const before = .{ attn_dev.max_cap, attn_dev.plan_grant, attn_dev.long_keys, attn_dev.long_on, attn_dev.idx_fp8 };
    defer {
        attn_dev.max_cap = before[0];
        attn_dev.plan_grant = before[1];
        attn_dev.long_keys = before[2];
        attn_dev.long_on = before[3];
        attn_dev.idx_fp8 = before[4];
    }
    const before_g = @import("../engine/pf_attn.zig").PfAttn.gather_vram;
    defer @import("../engine/pf_attn.zig").PfAttn.gather_vram = before_g;
    // startup installs its plan as placement.current; it must not outlive this model
    const before_p = engine.placement.current;
    defer engine.placement.current = before_p;
    _ = try startup(&model, null, &w); // no VRAM figure: the CPU plan
    try std.testing.expectEqual(before[0], attn_dev.max_cap);
    try std.testing.expectEqual(before[1], attn_dev.plan_grant);
    try std.testing.expectEqual(before[2], attn_dev.long_keys);
    try std.testing.expectEqual(before[3], attn_dev.long_on);
    try std.testing.expectEqual(before_g, @import("../engine/pf_attn.zig").PfAttn.gather_vram);
}
