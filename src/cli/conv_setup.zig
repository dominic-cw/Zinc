//! What serve and chat share for saved states: the weights' variant and the conversation
//! store under <data dir>/cache/conv.
const std = @import("std");
const engine = @import("../engine/model.zig");
const config = @import("../config.zig");
const load = @import("load.zig");
const Store = @import("../engine/conv_store.zig").Store;

pub const default_idle_min = 5;

fn isExpert(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".mlp.experts.gate_up_proj") or std.mem.endsWith(u8, name, ".mlp.experts.down_proj");
}

/// States are keyed to the experts, the dense weights, the experts file and the PLE codec/hot rows.
pub fn variant(ckpt: *const engine.Checkpoint, model: *const engine.Model, xbytes: []const u8) u64 {
    var vh = std.hash.Wyhash.init(engine.xfile.fingerprint(model));
    vh.update(xbytes[0..@min(xbytes.len, 4096)]);
    // Every non-expert tensor, in name order: name, byte length, 8 samples of 64 bytes (xfile.fingerprint's scheme).
    var it = ckpt.map.keyIterator();
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(std.heap.page_allocator);
    while (it.next()) |k| {
        if (isExpert(k.*)) continue;
        names.append(std.heap.page_allocator, k.*) catch continue;
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    for (names.items, 0..) |name, i| {
        if (i != 0) vh.update("\x00");
        const t = ckpt.map.get(name) orelse continue;
        vh.update(name);
        var len_bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_bytes, @intCast(t.data.len), .little);
        vh.update(&len_bytes);
        if (t.data.len == 0) continue;
        const n: usize = @min(t.data.len, 64);
        for (0..8) |s| {
            const at = (t.data.len - n) / 7 * s;
            vh.update(t.data[at..][0..n]);
        }
    }
    // ZINC_PLE_CODEC, or an extract in a codec (the same rows)
    for (model.layers) |*l| if (l.ple) |p| {
        const ext = if (p.tables.len != 0 and !load.isPackage(ckpt)) p.tables[0].codec else null;
        if (p.recode orelse ext) |c| vh.update(@tagName(c));
        if (ext != null) vh.update(std.mem.asBytes(&p.tables[0].hot_id)); // which rows are hot
    };
    return vh.final();
}

/// The store with a budget of `gb` GiB (0: none; null: a tenth of the disk's free space,
/// 2 to 20 GiB, kept up to date). The prefix cache spills into the same store and budget.
pub fn store(io: std.Io, arena: std.mem.Allocator, gpa: std.mem.Allocator, home: []const u8, v: u64, gb: ?u64) !?*Store {
    if (gb != null and gb.? == 0) return null;
    const dir = try std.fmt.allocPrint(arena, "{s}/{s}/cache/conv", .{ home, config.dataDirName(io, home) });
    const s = try arena.create(Store);
    s.* = if (gb) |g| Store.init(io, gpa, dir, v, g << 30) else Store.initAuto(io, gpa, dir, v);
    return s;
}

test "conv variant keys to dense weights" {
    const a = std.testing.allocator;
    var ck1 = engine.Checkpoint.init(a);
    defer ck1.deinit();
    try ck1.addSafetensors(engine.testdata.model);
    var m1 = try engine.Model.init(a, &ck1, engine.testdata.config);
    defer m1.deinit();
    const v1 = variant(&ck1, &m1, &.{});
    try std.testing.expectEqual(v1, variant(&ck1, &m1, &.{}));

    // Flip sample 0 of one attention weight; experts and xbytes stay untouched.
    const name = "model.language_model.layers.2.self_attn.o_proj.weight";
    const t = ck1.get(name).?;
    const copy = try a.dupe(u8, engine.testdata.model);
    defer a.free(copy);
    copy[@intFromPtr(t.data.ptr) - @intFromPtr(engine.testdata.model.ptr)] ^= 0xff;
    var ck2 = engine.Checkpoint.init(a);
    defer ck2.deinit();
    try ck2.addSafetensors(copy);
    var m2 = try engine.Model.init(a, &ck2, engine.testdata.config);
    defer m2.deinit();
    try std.testing.expect(variant(&ck2, &m2, &.{}) != v1);
}
