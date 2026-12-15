//! Saved expert frequencies (~/.zinc/cache/xfreq-VARIANT.bin): the cache's lfu counts at exit,
//! read at start to fill the slots with what the last session used most, so cold requests hit
//! like warm ones (replay of a 600-token cold trace: 41 -> 61% at 3.1 GB, 39 -> 46% at 1.5 GB;
//! the gain is gone once the cache warms). Serve only (it sets `variant`): cached experts' sums
//! differ from the CPU's in the last bits, so gen, kld and the benches start cold and their
//! numbers do not depend on the last session. ZINC_XCACHE_SEED=0: off; =1: on everywhere.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const XCache = @import("xcache.zig").XCache;
const bpx = @import("bpx.zig");

const magic = "ZXF1";

/// The weights and experts file's id (serve: conv_setup.variant), so counts stay with them.
pub var variant: ?u64 = null;

fn path(buf: []u8) ?[]const u8 {
    if (@import("builtin").is_test) return null;
    if (std.c.getenv("ZINC_XCACHE_SEED")) |v| {
        if (v[0] == '0') return null;
    } else if (variant == null) return null;
    const io = std.Io.Threaded.global_single_threaded.io();
    const home = std.mem.span(libc.getenv("HOME") orelse return null);
    return std.fmt.bufPrint(buf, "{s}/{s}/cache/xfreq-{x}.bin", .{ home, @import("../config.zig").dataDirName(io, home), variant orelse 0 }) catch null;
}

/// The model's cache (load ran for it, in makeCache). Only it saves: an MTP head's cache is
/// one resident layer, and its [1][E] would overwrite the model's counts with a shape they
/// never load. (Not quota > 0: idle release shrinks the model's cache to no slots.)
var model_cache: ?*const XCache = null;

fn keeps(x: *const XCache) bool {
    return x.uses > 0 and x == model_cache;
}

/// Header (magic, u16 layers, u16 experts), then [L][E] f32 counts.
pub fn encode(gpa: std.mem.Allocator, x: *const XCache) ![]u8 {
    const n = x.layers * x.experts;
    const b = try gpa.alloc(u8, 8 + 4 * n);
    @memcpy(b[0..4], magic);
    std.mem.writeInt(u16, b[4..6], @intCast(x.layers), .little);
    std.mem.writeInt(u16, b[6..8], @intCast(x.experts), .little);
    for (0..n) |i| {
        const v = x.s.score(i);
        std.mem.writeInt(u32, b[8 + 4 * i ..][0..4], @bitCast(if (std.math.isFinite(v)) v else 0), .little); // a NaN count must not outlive the session
    }
    return b;
}

/// The counts in b if they fit x's shape.
pub fn decode(b: []const u8, x: *const XCache, out: []f32) bool {
    const n = x.layers * x.experts;
    if (b.len != 8 + 4 * n or !std.mem.eql(u8, b[0..4], magic)) return false;
    if (std.mem.readInt(u16, b[4..6], .little) != x.layers or std.mem.readInt(u16, b[6..8], .little) != x.experts) return false;
    for (0..n) |i| { // every value sane first: a bad file writes none of them
        const v: f32 = @bitCast(std.mem.readInt(u32, b[8 + 4 * i ..][0..4], .little));
        if (!std.math.isFinite(v) or v < 0) return false;
    }
    for (out[0..n], 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, b[8 + 4 * i ..][0..4], .little));
    return true;
}

/// At exit (after the last step).
pub fn save(x: *const XCache) void {
    if (!keeps(x)) return;
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const p = path(&buf) orelse return;
    const io = std.Io.Threaded.global_single_threaded.io();
    const b = encode(x.gpa, x) catch return;
    defer x.gpa.free(b);
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = b }) catch {};
}

/// At start, before any step: counts from the file, each layer's slots filled with its top,
/// and the RAM tier's scores from the rest (memory audit 12-11: it started empty).
pub fn load(x: *XCache, layers: []const ?bpx.Layer) void {
    model_cache = x;
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const p = path(&buf) orelse return;
    const io = std.Io.Threaded.global_single_threaded.io();
    const b = std.Io.Dir.cwd().readFileAlloc(io, p, x.gpa, .limited(64 << 20)) catch return;
    defer x.gpa.free(b);
    if (!decode(b, x, x.s.cnt)) return;
    @memset(x.s.at, x.s.token);
    seed(x, layers) catch {};
    const t = @import("xtier.zig").current orelse return;
    const prior = x.gpa.alloc(f32, x.layers * x.experts) catch return;
    defer x.gpa.free(prior);
    tierSeed(x, prior);
    t.seed(prior);
}

/// The saved counts of the experts the CPU will run: 0 for a seeded slot or a resident
/// layer (the tier would only hold a second copy of what VRAM serves).
fn tierSeed(x: *const XCache, out: []f32) void {
    for (out, 0..) |*v, i| v.* = if (x.resident(i / x.experts) or x.s.slot_of[i] >= 0) 0 else x.s.cnt[i];
}

fn seed(x: *XCache, layers: []const ?bpx.Layer) !void {
    const s = &x.s;
    const E = x.experts;
    var n: usize = 0;
    for (0..x.layers) |l| {
        const bp = layers[l] orelse continue;
        if (!bpx.cacheable(bp)) continue;
        for (s.base[l]..s.base[l + 1]) |sl| {
            var best: ?usize = null;
            for (0..E) |e| {
                const i = l * E + e;
                if (s.slot_of[i] >= 0 or s.cnt[i] <= 0) continue;
                if (best == null or s.cnt[i] > s.cnt[best.?]) best = i;
            }
            const i = best orelse break;
            const e = i - l * E;
            const rb = x.rowbuf[0..x.slot_bytes];
            x.stage(&bp.gu[e], &bp.dn[e], rb);
            try hal.Backend.upload(x.pool + x.phys[sl] * x.stride, rb, x.gpu.stream);
            try hal.Backend.syncStream(x.gpu.stream); // before rowbuf is written again
            s.owner[sl] = @intCast(e);
            s.slot_of[i] = @intCast(sl);
            n += 1;
        }
    }
    std.debug.print("expert cache: {d} slots filled from the last session's counts\n", .{n});
}

test "counts round-trip; another shape is refused" {
    const t = std.testing;
    var x: XCache = undefined;
    x.layers = 2;
    x.experts = 4;
    x.s = try @import("xslots.zig").Slots.init(t.allocator, 4, &.{ 1, 1 }, .{ .half = 1e9 });
    defer x.s.deinit(t.allocator);
    x.s.beginToken();
    for (0..3) |_| _ = x.s.lookup(1, 2);
    const b = try encode(t.allocator, &x);
    defer t.allocator.free(b);
    var got: [8]f32 = undefined;
    try t.expect(decode(b, &x, &got) and got[6] == 3 and got[0] == 0);
    x.experts = 8;
    try t.expect(!decode(b, &x, &got));
}

test "decode refuses a NaN, an inf and a -1, leaving out untouched; encode of a NaN writes 0" {
    const t = std.testing;
    var x: XCache = undefined;
    x.layers = 2;
    x.experts = 4;
    x.s = try @import("xslots.zig").Slots.init(t.allocator, 4, &.{ 1, 1 }, .{ .half = 1e9 });
    defer x.s.deinit(t.allocator);
    x.s.beginToken();
    for (0..3) |_| _ = x.s.lookup(1, 2);
    const b = try encode(t.allocator, &x);
    defer t.allocator.free(b);
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -1 }) |bad| {
        const bb = try t.allocator.dupe(u8, b);
        defer t.allocator.free(bb);
        std.mem.writeInt(u32, bb[8 + 4 * 6 ..][0..4], @bitCast(bad), .little);
        var got: [8]f32 = @splat(7);
        try t.expect(!decode(bb, &x, &got));
        try t.expectEqualSlices(f32, &.{ 7, 7, 7, 7, 7, 7, 7, 7 }, &got);
    }
    x.s.cnt[6] = std.math.nan(f32);
    x.s.at[6] = x.s.token;
    const nb = try encode(t.allocator, &x);
    defer t.allocator.free(nb);
    var got: [8]f32 = undefined;
    try t.expect(decode(nb, &x, &got) and got[6] == 0);
}

test "the tier is seeded with what VRAM does not hold" {
    const t = std.testing;
    var x: XCache = undefined;
    x.layers = 2;
    x.experts = 4;
    x.s = try @import("xslots.zig").Slots.init(t.allocator, 4, &.{ 1, 1 }, .{ .half = 1e9 });
    defer x.s.deinit(t.allocator);
    var res = [_]hal.DevPtr{ 1, 0 }; // layer 0 resident
    x.res = &res;
    for (x.s.cnt, 0..) |*c, i| c.* = @floatFromInt(i + 1);
    x.s.slot_of[5] = 0; // layer 1, expert 1 has a slot
    var got: [8]f32 = undefined;
    tierSeed(&x, &got);
    try t.expectEqualSlices(f32, &.{ 0, 0, 0, 0, 5, 0, 7, 8 }, &got);
}

test "only the model's cache saves (an MTP head's would overwrite its counts)" {
    defer model_cache = null;
    var head: XCache = undefined;
    var x: XCache = undefined;
    head.uses = 10;
    x.uses = 10;
    x.quota = 0; // shrunk to no slots by an idle release: still the model's
    load(&x, &.{});
    try std.testing.expect(keeps(&x) and !keeps(&head));
    x.uses = 0;
    try std.testing.expect(!keeps(&x));
}
