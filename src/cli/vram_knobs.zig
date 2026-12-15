//! The two VRAM knobs for a shared card (issue 74, docs/26 §11.1), each from its flag, else
//! its environment variable, else config.json (MiB; a flag also takes "3G"):
//! --expert-cache-max / ZINC_XCACHE_MAX_MB / expert_cache_max_mib: the most VRAM the routed
//! experts hold, cache slots and resident layers together; --vram-keep / ZINC_VRAM_KEEP_MB /
//! vram_keep_mib: VRAM left free for other programs. Unset: no cap, zn's own margin.
const std = @import("std");
const placement = @import("../engine/placement.zig");
const SavedConfig = @import("wizard.zig").SavedConfig;

const MiB = 1 << 20;

/// Bytes; null: unset.
pub const Knobs = struct {
    keep: ?u64 = null,
    cache_max: ?u64 = null,

    pub fn any(k: Knobs) bool {
        return k.keep != null or k.cache_max != null;
    }
};

/// A flag's value: MiB, or a size ("3G", "512M").
pub fn parse(v: []const u8) ?u64 {
    return placement.parseSize(v);
}

/// The flag, else the environment, else config.json.
pub fn resolve(flags: Knobs, cfg: SavedConfig) Knobs {
    const env = placement.Want.fromEnv(.{});
    return .{
        .keep = flags.keep orelse env.keep orelse mib(cfg.vram_keep_mib),
        .cache_max = flags.cache_max orelse env.xcache_max orelse mib(cfg.expert_cache_max_mib),
    };
}

/// Where a knob in force came from: its flag, its variable (the shell, zn service's
/// serve.env), config.json. A restart keeps the first two, and they win over the file.
pub const From = enum { flag, env, file };

/// What serve started with, and from where (the admin view shows it beside config.json).
pub const Started = struct { knobs: Knobs = .{}, keep: ?From = null, cache_max: ?From = null };
pub var started: Started = .{};

/// resolve, and which of the three gave each knob.
pub fn resolveFrom(flags: Knobs, cfg: SavedConfig) Started {
    const env = placement.Want.fromEnv(.{});
    return .{
        .knobs = resolve(flags, cfg),
        .keep = from(flags.keep, env.keep, cfg.vram_keep_mib),
        .cache_max = from(flags.cache_max, env.xcache_max, cfg.expert_cache_max_mib),
    };
}

fn from(flag: ?u64, env: ?u64, file: ?u64) ?From {
    return if (flag != null) .flag else if (env != null) .env else if (file != null) .file else null;
}

fn mib(v: ?u64) ?u64 {
    return if (v) |x| x *| MiB else null;
}

/// What the engine reads (placement.keepSet, placement.cacheMax).
pub fn apply(k: Knobs) void {
    placement.want.keep = k.keep;
    placement.want.xcache_max = k.cache_max;
}

/// "experts at most 1024 MiB of VRAM, 3072 MiB of VRAM kept free for other programs".
pub fn describe(k: Knobs, w: *std.Io.Writer) !void {
    if (k.cache_max) |c| try w.print("experts at most {d} MiB of VRAM", .{c / MiB});
    if (k.cache_max != null and k.keep != null) try w.writeAll(", ");
    if (k.keep) |c| try w.print("{d} MiB of VRAM kept free for other programs", .{c / MiB});
}

/// The two variables in a systemd EnvironmentFile (zn service's ~/.zinc/serve.env).
pub fn fromEnvFile(text: []const u8) Knobs {
    var k: Knobs = .{};
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line0| {
        const line = std.mem.trim(u8, line0, " \t\r");
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
        const v = std.mem.trim(u8, line[eq + 1 ..], "\"'");
        if (std.mem.eql(u8, line[0..eq], "ZINC_VRAM_KEEP_MB")) k.keep = parse(v);
        if (std.mem.eql(u8, line[0..eq], "ZINC_XCACHE_MAX_MB")) k.cache_max = parse(v);
    }
    return k;
}

const t = std.testing;

test "vram knobs: flag over environment over config.json; unset stays unset" {
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    if (std.c.getenv("ZINC_VRAM_KEEP_MB") != null or std.c.getenv("ZINC_XCACHE_MAX_MB") != null) return error.SkipZigTest;
    defer _ = c_env.unsetenv("ZINC_VRAM_KEEP_MB");
    var cfg: SavedConfig = .{};
    try t.expect(!resolve(.{}, cfg).any());
    cfg.vram_keep_mib = 2048;
    cfg.expert_cache_max_mib = 0;
    try t.expectEqual(Knobs{ .keep = 2048 * MiB, .cache_max = 0 }, resolve(.{}, cfg));
    _ = c_env.setenv("ZINC_VRAM_KEEP_MB", "3072", 1);
    try t.expectEqual(@as(?u64, 3072 * MiB), resolve(.{}, cfg).keep);
    try t.expectEqual(@as(?u64, 1024 * MiB), resolve(.{ .keep = parse("1G") }, cfg).keep);
    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try describe(.{ .keep = 3072 * MiB, .cache_max = 1024 * MiB }, &w);
    try t.expectEqualStrings("experts at most 1024 MiB of VRAM, 3072 MiB of VRAM kept free for other programs", w.buffered());
    try t.expectEqual(Started{ .knobs = .{ .keep = 1024 * MiB, .cache_max = 0 }, .keep = .flag, .cache_max = .file }, resolveFrom(.{ .keep = parse("1G") }, cfg));
    try t.expectEqual(From.env, resolveFrom(.{}, cfg).keep.?);
    const f = fromEnvFile("ZINC_API_KEY=x\nZINC_XCACHE_MAX_MB=\"512\"\n# ZINC_VRAM_KEEP_MB=9\n");
    try t.expectEqual(Knobs{ .cache_max = 512 * MiB }, f);
}
