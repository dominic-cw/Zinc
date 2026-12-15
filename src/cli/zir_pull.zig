//! `zn pull [REPO|URL]` of a ZIR package (docs/23 stage 3). `zn pull --run` (the raw
//! checkpoint) and `zn pull --mtp` stay as they were.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const zir = @import("../zir/zir.zig");
const config = @import("../config.zig");
const diag = @import("../engine/diag.zig");
const preflight = @import("../preflight.zig");

/// The official package repository. TODO(owner): set it once the package is published
/// (and the release key is in zir/sign.zig); until then `zn pull` with no repository and
/// `zn setup` keep to the raw checkpoint. The staging name waits for the owner's rename
/// decision: bybrooklyn/<name>-Qwen4-35B-A3B, published --private first (docs/23).
/// (D3) lite (q4g32 PLE) is opt-in only until a real-model KL measurement clears it:
/// automatic picks (zn pull / setup / doctor advice) always take default (q8g32 PLE).
pub const official_repo = "Zinc-Inference-Runtime/Zinc-Qwen4-35B-A3B";

/// A package variant offered for publication (docs/23, "Published variants"). `bytes`
/// and `min_ram_gib` are modelled from the checkpoint headers and the measured macpkg
/// (lite without its optional MTP slot: 27.12 GiB); the build's own manifest is exact.
pub const PublishedVariant = struct {
    name: []const u8,
    path: []const u8,
    ple_codec: []const u8,
    vision: bool,
    mtp: bool,
    bytes: u64,
    min_ram_gib: f64,
};

const experts_bytes: u64 = 13_925_093_376; // experts-mix128k.q4x, the shared trunk file
const ple_default_bytes: u64 = 21_986_780_764; // 160,003,584 rows q8g32 (136 B) + hot rows
const ple_lite_bytes: u64 = 11_746_551_388; // q4g32 rows (72 B) + hot rows; measured shard sum

pub const published_variants = [_]PublishedVariant{
    .{ .name = "default", .path = "default", .ple_codec = "q8g32", .vision = true, .mtp = true, .bytes = 41_969_395_588, .min_ram_gib = zir.pull.minRamGib(experts_bytes, ple_default_bytes) },
    .{ .name = "lite", .path = "lite", .ple_codec = "q4g32", .vision = false, .mtp = true, .bytes = 30_836_023_716, .min_ram_gib = zir.pull.minRamGib(experts_bytes, ple_lite_bytes) },
};

test "published variants: lite is opt-in only, never the automatic pick (D3)" {
    // the automatic choice (zir.pull.choose) skips lite at any RAM/disk; only an
    // explicit --variant lite reaches it. Default is first and always the offer.
    const vs = [_]zir.pull.Variant{
        .{ .name = "default", .path = "default", .bytes = published_variants[0].bytes, .min_ram_gib = published_variants[0].min_ram_gib },
        .{ .name = "lite", .path = "lite", .bytes = published_variants[1].bytes, .min_ram_gib = published_variants[1].min_ram_gib },
    };
    for ([_]f64{ 8, 16, 24, 64 }) |ram| {
        for ([_]u64{ 1 << 30, 35 << 30, 1 << 40 }) |free| {
            try std.testing.expectEqualStrings("default", zir.pull.choose(&vs, ram, free, 0).?.name);
        }
    }
}

test "published variants: default first, lite smaller and lighter" {
    try std.testing.expectEqualStrings("default", published_variants[0].name);
    try std.testing.expectEqualStrings("lite", published_variants[1].name);
    try std.testing.expect(published_variants[0].vision and !published_variants[1].vision);
    try std.testing.expect(published_variants[0].bytes > published_variants[1].bytes);
    try std.testing.expect(published_variants[0].min_ram_gib > published_variants[1].min_ram_gib);
    try std.testing.expect(published_variants[1].min_ram_gib < 23);
}

const usage =
    \\usage: zn pull [REPO|URL] [--revision REV] [--from DIR] [--out DIR] [--variant NAME]
    \\               [--no-vision] [--no-mtp] [--jobs N] [--allow-unsigned]
    \\  a ZIR package from Hugging Face (owner/name), a URL or a mirror directory; resumable,
    \\  every shard checked against the signed manifest. Default --out ~/.zinc/models/zir.
    \\  With several variants: --variant NAME (default|lite), else the best the RAM and disk allow
    \\    (lite, the q4g32 PLE package, is opt-in only until a real-model KL measurement clears
    \\    it: never picked automatically, so boxes under ~24 GiB get default with q8g32 PLE).
    \\  zn pull --run: the raw BF16 checkpoint instead; zn pull --mtp: the MTP head only.
    \\
;

/// Whether these `zn pull` arguments ask for a package rather than the raw checkpoint.
pub fn wanted(args: []const []const u8) bool {
    if (args.len == 0) return official_repo.len > 0;
    for (args) |a| {
        if (std.mem.eql(u8, a, "--run") or std.mem.eql(u8, a, "--repo") or std.mem.eql(u8, a, "--mtp")) return false;
    }
    return true;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    var repo: []const u8 = official_repo;
    var rev: []const u8 = "main";
    var from: ?[]const u8 = null;
    var o: zir.pull.Options = .{ .dest = try std.fmt.allocPrint(arena, "{s}/{s}/models/zir", .{ home, config.dataDirName(io, home) }), .source = undefined, .log = out };
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--no-vision")) o.no_vision = true else if (std.mem.eql(u8, a, "--no-mtp")) o.no_mtp = true else if (std.mem.eql(u8, a, "--allow-unsigned")) o.allow_unsigned = true else if (!std.mem.startsWith(u8, a, "--")) repo = a else {
            if (i + 1 >= args.len) return badFlag(out, a);
            i += 1;
            const v = args[i];
            if (std.mem.eql(u8, a, "--revision")) rev = v else if (std.mem.eql(u8, a, "--from")) from = v else if (std.mem.eql(u8, a, "--out")) o.dest = v else if (std.mem.eql(u8, a, "--variant")) o.variant = v else if (std.mem.eql(u8, a, "--jobs")) {
                o.jobs = std.math.clamp(std.fmt.parseInt(usize, v, 10) catch return bad(out), 1, 16);
            } else return badFlag(out, a);
        }
    }
    if (from) |d| o.source = .{ .dir = d } else {
        if (repo.len == 0) {
            try out.writeAll("zn pull: no package repository is published yet; name one (owner/name or a URL), or `zn pull --run` for the raw checkpoint\n");
            return @backingInt(config.ExitCode.usage);
        }
        o.source = .{ .url = zir.pull.baseUrl(arena, repo, rev) catch return bad(out) };
        if (std.c.getenv("HF_TOKEN")) |t| o.fetch.token = std.mem.span(t);
    }
    o.ram_gib = preflight.probeTotalRamGib(io);
    try out.print("zn pull: {s} -> {s}\n", .{ if (from) |d| d else o.source.url, o.dest });
    try out.flush();
    const r = zir.pull.run(io, gpa, &o) catch |e| {
        try out.print("\nzn pull: {s}: {s}\n", .{ @errorName(e), diag.last });
        if (e == error.Unsigned) try out.writeAll("  (a local or test package: --allow-unsigned)\n");
        try out.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    try out.print("zn pull: done: {d} shards{s} in {s}{s}. Next: zn chat (or zn serve --model {s})\n", .{ r.shards, if (r.variant()) |v| try std.fmt.allocPrint(arena, " (variant {s})", .{v}) else "", o.dest, if (r.absent > 0) " (optional parts left out)" else "", o.dest });
    try out.flush();
    return 0;
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return @backingInt(config.ExitCode.usage);
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "pull", flag, usage);
}

test "zir_pull: --help prints usage and returns 0" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectEqual(@as(u8, 0), try run(std.testing.io, std.testing.allocator, arena.allocator(), &.{"--help"}, &out.writer));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn pull ") != null);
}

test "pull arguments: package or raw checkpoint" {
    try std.testing.expect(wanted(&.{"owner/name"}));
    try std.testing.expect(wanted(&.{ "--from", "/mnt/mirror" }));
    try std.testing.expect(!wanted(&.{"--run"}));
    try std.testing.expect(!wanted(&.{ "--repo", "a/b", "--run" }));
    try std.testing.expectEqual(official_repo.len > 0, wanted(&.{}));
}
