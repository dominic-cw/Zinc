//! The operator's VRAM knobs in the startup plan (issue 74), through the environment as any
//! command reads them: keep is planned as if another program held it; the cap bounds the
//! experts' VRAM (slots and resident layers together).
const std = @import("std");
const t = std.testing;
const placement = @import("placement.zig");
const MiB = 1 << 20;

const c_env = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};

fn planEnv(free: u64) placement.Plan {
    return placement.plan(placement.qwen4, free, null, placement.Want.fromEnv(.{ .ctx = 32768 }));
}

fn line(p: placement.Plan, buf: []u8) ![]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    try placement.format(p, &w);
    return w.buffered();
}

test "vram keep: the startup plan leaves it as if another program held it" {
    if (std.c.getenv("ZINC_VRAM_KEEP_MB") != null or std.c.getenv("ZINC_XCACHE_MAX_MB") != null) return error.SkipZigTest;
    defer _ = c_env.unsetenv("ZINC_VRAM_KEEP_MB");
    const free = 7680 * MiB; // a headless 8 GB card, zn alone
    const alone = planEnv(free);
    _ = c_env.setenv("ZINC_VRAM_KEEP_MB", "3072", 1);
    const kept = planEnv(free);
    // what zn plans when another program already holds those 3 GiB (zn started second)
    const second = placement.plan(placement.qwen4, free - 3072 * MiB, null, .{ .ctx = 32768 });
    try t.expect(kept.tier == second.tier and kept.trunk_fits == second.trunk_fits and kept.attn_cap == second.attn_cap);
    try t.expect(kept.xcache_mb == second.xcache_mb and kept.xres_layers == second.xres_layers and kept.mtp_bytes == second.mtp_bytes);
    try t.expect(kept.xcache_mb < alone.xcache_mb);
    var buf: [512]u8 = undefined;
    try t.expect(std.mem.indexOf(u8, try line(kept, &buf), "VRAM 7.5 GiB free (3072 MiB of it kept for other programs): trunk") != null);
    // more than the trunk leaves room for: it does not all fit, and the line says why
    _ = c_env.setenv("ZINC_VRAM_KEEP_MB", "6G", 1);
    const tight = planEnv(free);
    try t.expect(!tight.trunk_fits and tight.attn_cap == 0 and tight.xcache_mb == 0);
    try t.expect(std.mem.indexOf(u8, try line(tight, &buf), "(does not all fit beside what is kept free)") != null);
    // unset: today's plan to the byte
    _ = c_env.unsetenv("ZINC_VRAM_KEEP_MB");
    try t.expectEqual(alone, planEnv(free));
}

test "expert cache max: the plan's slots and resident layers stay under it" {
    if (std.c.getenv("ZINC_VRAM_KEEP_MB") != null or std.c.getenv("ZINC_XCACHE_MAX_MB") != null) return error.SkipZigTest;
    defer _ = c_env.unsetenv("ZINC_XCACHE_MAX_MB");
    const cases = [_]struct { free: u64, cap: [:0]const u8, mb: u64 }{
        .{ .free = 7680 * MiB, .cap = "1000", .mb = 1000 }, // 8 GB: the cache alone
        .{ .free = 14848 * MiB, .cap = "6G", .mb = 6144 }, // 16 GB: past cache_first, layers too
        .{ .free = 14848 * MiB, .cap = "0", .mb = 0 }, // none at all
    };
    for (cases) |c| {
        const free_plan = planEnv(c.free);
        try t.expect(free_plan.xres_bytes + free_plan.xcache_mb * MiB > c.mb * MiB); // it binds
        _ = c_env.setenv("ZINC_XCACHE_MAX_MB", c.cap.ptr, 1);
        const p = planEnv(c.free);
        _ = c_env.unsetenv("ZINC_XCACHE_MAX_MB");
        try t.expect(p.xres_bytes + p.xcache_mb * MiB <= c.mb * MiB);
        try t.expect(p.tier == free_plan.tier and p.attn_cap == free_plan.attn_cap); // the rest as planned
        if (c.mb > 0) try t.expect(p.xcache_mb > 0);
        var buf: [512]u8 = undefined;
        var want: [64]u8 = undefined;
        try t.expect(std.mem.indexOf(u8, try line(p, &buf), try std.fmt.bufPrint(&want, "(experts at most {d} MiB of VRAM)", .{c.mb})) != null);
    }
}
