const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const engine = @import("../engine/model.zig");
const hal = @import("../gpu/hal.zig");
const plan = @import("plan.zig");
const tc = engine.trunk_cache;

/// `--gpu auto|off|N`. auto: GPU 0 if there is one, else the CPU (and it says so).
pub const Spec = struct {
    mode: enum { auto, off, on } = .auto,
    ordinal: c_int = 0,

    pub fn parse(s: []const u8) ?Spec {
        if (std.mem.eql(u8, s, "auto")) return .{};
        if (std.mem.eql(u8, s, "off")) return .{ .mode = .off };
        return .{ .mode = .on, .ordinal = std.fmt.parseInt(c_int, s, 10) catch return null };
    }
};

/// Copy the per-token weights to VRAM. Null means everything runs on the CPU.
pub fn setup(gpa: std.mem.Allocator, model: *const engine.Model, spec: Spec, out: *std.Io.Writer) !?*engine.Gpu {
    defer tc.source = null; // a pointer to the caller's checkpoint: used once
    if (spec.mode == .off) {
        _ = try plan.startup(model, null, out);
        return null;
    }
    const gpu = engine.Gpu.init(gpa, spec.ordinal) catch |e| {
        try out.print("zn: no GPU ({s}{s}): {s}\n", .{ engine.diag.last, if (spec.mode == .auto) "" else "; --gpu asked for one, so this is fatal", @import("../server/friendly_err.zig").gpu_fallback });
        try out.flush();
        if (spec.mode == .auto) _ = try plan.startup(model, null, out);
        if (spec.mode == .auto) return null;
        return e;
    };
    errdefer gpu.deinit();
    engine.startup.mark("cuda");
    // ZINC_TRUNK_Q6=1: q6 trunk matrices, before the plan sizes them; the device step sets spec.model only
    // after the upload, and q6 matvecs need it from the first multiply
    engine.gpu_prec.trunk_q6 = engine.Gpu.trunkQ6Usable();
    if (engine.gpu_prec.trunk_q6) {
        gpu.spec.model = engine.descr.match(&model.cfg);
        if (gpu.spec.model == null) {
            std.debug.print("zn: ZINC_TRUNK_Q6=1 ignored: this checkpoint has no specialized kernels (descr.zig)\n", .{});
            engine.gpu_prec.trunk_q6 = false;
        }
    }
    // ZINC_TRUNK_Q4=1|2 (Vulkan): the trunk as q4g, the lm_head too at 2
    engine.gpu_prec.trunk_q4 = engine.Gpu.trunkQ4Usable();
    // the trunk's tier (ZINC_GPU_WEIGHTS=bf16|q8 overrides): tiered puts hyper and GDN bf16
    const p = try plan.startup(model, gpu.freeVram(), out);
    const reserve: u64 = 512 << 20;
    const q8 = p.tier != .bf16;
    if (p.tier == .tiered) engine.gpu_prec.auto_exact = engine.gpu_prec.roomy_exact;
    try out.print("zn: copying weights to GPU {d}...\n", .{spec.ordinal});
    try out.flush();
    engine.startup.mark("plan");
    gpu.cache = openCache(gpa, model);
    const s = engine.offload.upload(gpu, model, .{ .release_host = true, .q8 = q8, .reserve = reserve, .q6 = engine.gpu_prec.trunk_q6, .q4 = engine.gpu_prec.trunk_q4 > 0 }) catch |e| {
        closeCache(gpu, out);
        try out.print("zn: copying weights to the GPU failed ({s}); use --gpu off to run on the CPU\n", .{@errorName(e)});
        try out.flush();
        return e;
    };
    closeCache(gpu, out);
    engine.startup.mark("trunk");
    const gib = 1024.0 * 1024.0 * 1024.0;
    const info = hal.Backend.info();
    const name = if (info) |*d| d.nameSlice() else "?";
    try out.print("zn: {s}: {d} matrices, {d:.2} GiB in VRAM{s}", .{ name, s.matrices, @as(f64, @floatFromInt(s.bytes)) / gib, if (s.q8) " as int8" else "" });
    if (s.q8) try out.print(" ({d:.2} GiB int8 per {d}, {d:.2} GiB float)", .{ @as(f64, @floatFromInt(s.fine_bytes)) / gib, @as(u32, 1) << @intCast(engine.gpu_prec.fineGl()), @as(f64, @floatFromInt(s.raw_bytes)) / gib });
    if (s.q6_bytes > 0) try out.print(" ({d:.2} GiB of the int8 as q6)", .{@as(f64, @floatFromInt(s.q6_bytes)) / gib});
    if (s.skipped_bytes > 0) try out.print(", {d:.2} GiB did not fit and stays on the CPU", .{@as(f64, @floatFromInt(s.skipped_bytes)) / gib});
    try out.writeAll("\n");
    if (libc.getenv("ZINC_GPU_SIZES") != null) for (engine.offload.classSizes(model), 0..) |z, i| {
        try out.print("  {s:<10} int8 {d:.3}  int8/{d} {d:.3}  bf16 {d:.3} GiB\n", .{ @tagName(@as(engine.gpu_prec.Class, @fromBackingInt(@intCast(i)))), @as(f64, @floatFromInt(z.q8)) / gib, @as(u32, 1) << @intCast(engine.gpu_prec.fineGl()), @as(f64, @floatFromInt(z.fine)) / gib, @as(f64, @floatFromInt(z.bf16)) / gib });
    };
    try out.flush();
    return gpu;
}

/// The converted trunk on disk (trunk_cache.zig) for the checkpoint load.model opened:
fn openCache(gpa: std.mem.Allocator, model: *const engine.Model) ?*tc.Cache {
    const ck = tc.source orelse return null;
    var h = std.hash.Wyhash.init(ck.ident);
    h.update(std.mem.asBytes(&engine.xfile.fingerprint(model)));
    return tc.openDefault(gpa, ck, h.final());
}

fn closeCache(gpu: *engine.Gpu, out: *std.Io.Writer) void {
    const c = gpu.cache orelse return;
    gpu.cache = null;
    c.finish();
    const z = c.stats;
    const gib = 1024.0 * 1024.0 * 1024.0;
    if (z.hits > 0) out.print("zn: trunk read from the cache ({d:.2} GiB, {d} matrices)\n", .{ @as(f64, @floatFromInt(z.read)) / gib, z.hits }) catch {};
    if (z.written > 0 and !c.broken) out.print("zn: trunk cached for the next start ({d:.2} GiB in {s})\n", .{ @as(f64, @floatFromInt(z.written)) / gib, std.fs.path.dirname(c.path) orelse "." }) catch {};
    c.deinit();
}

/// The GPU-resident decode step, when every per-token weight is in VRAM
/// (ZINC_NO_DEVSTEP=1 keeps decode on the per-matvec path).
pub fn devstep(gpa: std.mem.Allocator, gpu: ?*engine.Gpu, model: *const engine.Model, out: *std.Io.Writer) ?*engine.devstep.Dev {
    const g = gpu orelse return null;
    if (libc.getenv("ZINC_NO_DEVSTEP") != null or !engine.devstep.allResident(g, model)) return null;
    const d = engine.devstep.Dev.init(gpa, g, model) catch |e| {
        out.print("zn: GPU-resident decode unavailable ({s}); using per-matvec GPU calls\n", .{@errorName(e)}) catch {};
        return null;
    };
    out.writeAll("zn: decode runs the trunk on the GPU\n") catch {};
    out.flush() catch {};
    return d;
}

test "item 3: gpu_fallback text is printed when the GPU is unavailable" {
    // asks the hal for a GPU that does not exist on purpose; under ZINC_REQUIRE_GPU=1 the runner counts any
    // refused GPU as a failure (testkit.gpuRefused), so it runs in the steps without that flag
    if (@import("../testkit.zig").requireGpu()) return error.SkipZigTest;
    // setup() installs a plan in placement.current (plan.startup); restore it
    // (the test-runner guard fails a test that leaks it, like plan.zig's test).
    const before_p = engine.placement.current;
    defer engine.placement.current = before_p;
    const before_mtp = engine.placement.mtp_pending;
    defer engine.placement.mtp_pending = before_mtp;
    const gpa = std.testing.allocator;
    const tiny = @import("../engine/testdata.zig");
    const bytes = try gpa.alignedAlloc(u8, .@"64", tiny.model.len);
    defer gpa.free(bytes);
    @memcpy(bytes, tiny.model);
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(bytes);
    var model = try engine.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    // ordinal 999: no such GPU; auto mode falls back to CPU (null) and prints
    const gpu = setup(gpa, &model, .{ .mode = .auto, .ordinal = 999 }, &aw.writer) catch null;
    if (gpu) |g| g.deinit();
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), @import("../server/friendly_err.zig").gpu_fallback) != null);
}
