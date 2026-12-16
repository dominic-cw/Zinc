//! Every Vulkan kernel's declared shared memory must fit AMD's 32 KB compute limit:
//! the static Workgroup variables in the checked-in SPIR-V, plus the dynamic part
//! (a SpecId-3 array, in 4-byte words) at the largest SMEM its launcher passes.
//! The launcher maxima are the real model's shapes (head_dim/getter dims at their
//! config maxima that the host guards allow), hardcoded here so a kernel growing
//! past 32 KB fails this test on any machine, GPU or not.
//! Based on dominiccw's Strix Halo fork (705afde0, Apache-2.0).

const std = @import("std");
const manifest = @import("kernels.zig");

pub const limit: usize = 32768;

/// Largest dynamic `SMEM` (bytes) any launch site passes, per kernel name.
/// A kernel whose SPIR-V declares a SpecId-3 array but is absent here FAILS
/// the test (absent used to mean 0, silently excusing a new dynamic kernel).
/// Sources: attn_dev.zig scoreSmemVk=4*ih*(D+64), worst shape ok() admits
/// (ih<=16, D<=1024, scoreSmem<=48KB): max 13056 B at ih=16, D=140 (the
/// real model ih=4, D=128 passes 3072 B). devstep.zig/gdn_tree.zig
/// `2*dk*4` (dk=128 on the real model;
/// chunkwise/register paths only run at 128, the fallback head at dk from
/// config with no explicit cap -- the real-model maxima are what AMD must
/// launch). k_df_attn: fixed tile, no dynamic array.
const dyn_max = std.StaticStringMap(usize).initComptime(.{
    .{ "k_attn_score", 13056 },
    .{ "k_attn_score8", 13056 },
    .{ "k_attn_score_n", 13056 },
    .{ "k_gdn_head", 2 * 128 * 4 },
    .{ "k_gdn_head_n", 2 * 128 * 4 },
    .{ "k_gdn_head_t", 2 * 128 * 4 },
});

fn word(w: []const u32, i: usize) u32 {
    return w[i];
}

const Type = union(enum) {
    scalar: u32, // bytes
    vec: struct { elem: u32, n: u32 },
    arr: struct { elem: u32, len_id: u32 },
    struct_: []align(1) const u32,
    ptr: u32, // element type id
};

/// Bytes of Workgroup storage in one SPIR-V module: the static part, and the
/// per-word size of any SpecId-3-sized array (dynamic), if present.
fn smemOf(spv_in: []const u8) struct { static_bytes: usize, dyn_elem: ?usize, unknown: bool = false } {
    const w: []align(1) const u32 = std.mem.bytesAsSlice(u32, spv_in); // unaligned words, read by index
    std.debug.assert(w.len >= 5 and w[0] == 0x07230203);
    var consts = std.AutoHashMap(u32, u64).init(std.heap.page_allocator);
    defer consts.deinit();
    var spec_ids = std.AutoHashMap(u32, u32).init(std.heap.page_allocator);
    defer spec_ids.deinit();
    var types = std.AutoHashMap(u32, Type).init(std.heap.page_allocator);
    defer types.deinit();
    var vars: std.ArrayList(u32) = .empty;
    defer vars.deinit(std.heap.page_allocator);

    var i: usize = 5;
    while (i < w.len) {
        const op: u32 = w[i] & 0xffff;
        const len: usize = w[i] >> 16;
        if (len == 0 or i + len > w.len) break;
        const a = w[i + 1 .. i + len];
        switch (op) {
            43 => if (a.len >= 3) consts.put(a[1], a[2]) catch unreachable, // OpConstant
            50 => {}, // OpSpecConstant: SpecId recorded by result id in the re-scan below
            21, 22 => if (a.len >= 2) types.put(a[0], .{ .scalar = a[1] / 8 }) catch unreachable,
            23 => if (a.len >= 3) types.put(a[0], .{ .vec = .{ .elem = a[1], .n = a[2] } }) catch unreachable,
            28 => if (a.len >= 3) types.put(a[0], .{ .arr = .{ .elem = a[1], .len_id = a[2] } }) catch unreachable,
            29 => if (a.len >= 2) types.put(a[0], .{ .arr = .{ .elem = a[1], .len_id = 0 } }) catch unreachable, // OpTypeRuntimeArray: dynamic; len_id 0 never resolves, handled below via is_dyn when elem known
            30 => if (a.len >= 2) types.put(a[0], .{ .struct_ = a[1..] }) catch unreachable,
            32 => if (a.len >= 3) types.put(a[0], .{ .ptr = a[2] }) catch unreachable, // OpTypePointer: storage, elem
            59 => if (a.len >= 3 and a[2] == 4) vars.append(std.heap.page_allocator, a[0]) catch unreachable, // OpVariable ... Workgroup
            else => {},
        }
        i += len;
    }
    // SpecId of a spec constant id: OpSpecConstant operands are (type, result, specid, value).
    // Re-scan to record them (the map above keyed by type id is wrong; fix by result id).
    spec_ids.clearRetainingCapacity();
    // Length expression of a spec-op result: how many SMEM words it scales by
    // (IMul/IAdd with a constant) and how many constant words it adds. glslc emits
    // OpSpecConstantOp for `float sh[SMEM * 2]` / `[SMEM + 64]` array lengths.
    var spec_scale = std.AutoHashMap(u32, u64).init(std.heap.page_allocator);
    defer spec_scale.deinit();
    var spec_add = std.AutoHashMap(u32, u64).init(std.heap.page_allocator);
    defer spec_add.deinit();
    i = 5;
    while (i < w.len) {
        const op: u32 = w[i] & 0xffff;
        const len: usize = w[i] >> 16;
        if (len == 0 or i + len > w.len) break;
        const a = w[i + 1 .. i + len];
        // OpSpecConstant: its SpecId comes from OpDecorate (Decoration 1 = SpecId);
        // globals here declare SpecId 3 only via that decoration, never via the
        // OpSpecConstant default operand's position (a[3] is the default value 1).
        if (op == 71 and a.len >= 3 and a[1] == 1) spec_ids.put(a[0], a[2]) catch unreachable; // OpDecorate target SpecId(lit) value
        // OpSpecConstantOp 52: (type id, result id, opcode, operands...). IMul=132, IAdd=128.
        if (op == 52 and a.len >= 5) {
            const opc = a[2];
            const res = a[1];
            const x = a[3];
            const y = a[4];
            if (opc == 132) { // IMul
                if (spec_ids.get(x) == 3) spec_scale.put(res, consts.get(y) orelse 1) catch unreachable;
                if (spec_ids.get(y) == 3) spec_scale.put(res, consts.get(x) orelse 1) catch unreachable;
                if (spec_scale.get(x)) |sx| if (consts.get(y)) |cy| spec_scale.put(res, sx * cy) catch unreachable;
                if (spec_scale.get(y)) |sy| if (consts.get(x)) |cx| spec_scale.put(res, sy * cx) catch unreachable;
            } else if (opc == 128) { // IAdd
                if (spec_ids.get(x) == 3) {
                    spec_scale.put(res, 1) catch unreachable;
                    spec_add.put(res, consts.get(y) orelse 0) catch unreachable;
                }
                if (spec_ids.get(y) == 3) {
                    spec_scale.put(res, 1) catch unreachable;
                    spec_add.put(res, consts.get(x) orelse 0) catch unreachable;
                }
                if (spec_scale.get(x)) |sx| {
                    spec_scale.put(res, sx) catch unreachable;
                    spec_add.put(res, (spec_add.get(x) orelse 0) + (consts.get(y) orelse 0)) catch unreachable;
                }
                if (spec_scale.get(y)) |sy| {
                    spec_scale.put(res, sy) catch unreachable;
                    spec_add.put(res, (spec_add.get(y) orelse 0) + (consts.get(x) orelse 0)) catch unreachable;
                }
            }
        }
        i += len;
    }

    const Size = struct {
        bytes: usize, // per-SMEM-word bytes when is_dyn, else total static (+tail) bytes
        is_dyn: bool,
        tail: usize = 0, // constant bytes beside the dynamic part (IAdd tail)
        unknown: bool = false, // an array length this parser cannot resolve to bytes
    };
    const sizeOf = struct {
        fn go(types_map: *std.AutoHashMap(u32, Type), consts_map: *std.AutoHashMap(u32, u64), spec_map: *std.AutoHashMap(u32, u32), scale_map: *std.AutoHashMap(u32, u64), add_map: *std.AutoHashMap(u32, u64), id: u32, depth: usize) Size {
            if (depth > 32) return .{ .bytes = 0, .is_dyn = false, .unknown = true };
            const t = types_map.get(id) orelse return .{ .bytes = 0, .is_dyn = false, .unknown = true };
            return switch (t) {
                .scalar => |b| .{ .bytes = b, .is_dyn = false },
                .vec => |v| blk: {
                    const e = go(types_map, consts_map, spec_map, scale_map, add_map, v.elem, depth + 1);
                    break :blk .{ .bytes = e.bytes * v.n, .is_dyn = e.is_dyn, .tail = e.tail * v.n, .unknown = e.unknown };
                },
                .arr => |v| blk: {
                    const e = go(types_map, consts_map, spec_map, scale_map, add_map, v.elem, depth + 1);
                    if (e.unknown) break :blk .{ .bytes = 0, .is_dyn = false, .unknown = true };
                    if (consts_map.get(v.len_id)) |n| break :blk .{ .bytes = e.bytes * @as(usize, @intCast(n)), .is_dyn = e.is_dyn, .tail = e.tail * @as(usize, @intCast(n)) };
                    if (v.len_id == 0) break :blk .{ .bytes = e.bytes, .is_dyn = true }; // runtime array
                    if (spec_map.get(v.len_id)) |sid| {
                        if (sid == 3) break :blk .{ .bytes = e.bytes, .is_dyn = true };
                    }
                    if (scale_map.get(v.len_id)) |sc| {
                        // length = sc*SMEM + add words: the SMEM part is dynamic
                        // (per-word bytes x sc), the constant tail counts as static
                        break :blk .{ .bytes = e.bytes * @as(usize, @intCast(sc)), .is_dyn = true, .tail = (add_map.get(v.len_id) orelse 0) * e.bytes + e.tail };
                    }
                    // A length that is neither a constant, SpecId 3, nor a spec-op over
                    // SpecId 3 (e.g. another specialization constant): flag it, never
                    // guess one element. The caller fails the budget test on it.
                    break :blk .{ .bytes = e.bytes, .is_dyn = false, .unknown = true };
                },
                .struct_ => |ms| blk: {
                    var s: usize = 0;
                    var tl: usize = 0;
                    var d = false;
                    var u = false;
                    for (ms) |m| {
                        const e = go(types_map, consts_map, spec_map, scale_map, add_map, m, depth + 1);
                        s += e.bytes;
                        tl += e.tail;
                        d = d or e.is_dyn;
                        u = u or e.unknown;
                    }
                    break :blk .{ .bytes = s, .is_dyn = d, .tail = tl, .unknown = u };
                },
                .ptr => |e| go(types_map, consts_map, spec_map, scale_map, add_map, e, depth + 1),
            };
        }
    }.go;

    var static_bytes: usize = 0;
    var dyn_elem: ?usize = null;
    var unknown = false;
    for (vars.items) |ptr_id| {
        const s = sizeOf(&types, &consts, &spec_ids, &spec_scale, &spec_add, ptr_id, 0);
        unknown = unknown or s.unknown;
        static_bytes += s.tail;
        if (s.is_dyn) {
            dyn_elem = (dyn_elem orelse 0) + s.bytes; // coexisting dynamic vars add up
        } else {
            static_bytes += s.bytes;
        }
    }
    return .{ .static_bytes = static_bytes, .dyn_elem = dyn_elem, .unknown = unknown };
}

/// The manifest's kernel `name` plus its `.dot` twin, as (spv bytes) pairs.
const Entry = struct { name: []const u8, spv: []const u8 };
const table = blk: {
    var n: usize = 0;
    for (manifest.list) |k| n += if (k.dot) 2 else 1;
    var t: [n]Entry = undefined;
    var i: usize = 0;
    for (manifest.list) |k| {
        for (if (k.dot) &[_][]const u8{ "", ".dot" } else &[_][]const u8{""}) |sfx| {
            const b = @embedFile("spv/" ++ k.name ++ sfx ++ ".spv");
            t[i] = .{ .name = k.name ++ sfx, .spv = b[0..] };
            i += 1;
        }
    }
    const final = t;
    break :blk final;
};
fn entries() []const Entry {
    return &table;
}

test "Vulkan kernels fit AMD's 32 KB shared-memory limit" {
    const a = std.testing.allocator;
    var bad: std.ArrayList(u8) = .empty;
    defer bad.deinit(a);
    for (entries()) |e| {
        const s = smemOf(e.spv);
        const base = std.mem.indexOfScalar(u8, e.name, '.') orelse e.name.len;
        const unlisted = s.dyn_elem != null and dyn_max.get(e.name[0..base]) == null;
        // vulkan_kern.c smemWords rounds the launcher's bytes up to a power-of-two
        // word count (min 64), so the pipeline's real SpecId-3 size is the rounded
        // one: 8192 B already is a power of two, but e.g. 5000 B would launch as
        // 8192 B. Model the rounding instead of the raw launcher bytes.
        const dyn_raw = dyn_max.get(e.name[0..base]) orelse 0;
        const dyn_words: usize = blk: {
            const w: usize = @max(64, @divFloor(dyn_raw + 3, 4));
            var p: usize = 64;
            while (p < w) p <<= 1;
            break :blk p;
        };
        const dyn_bytes = if (s.dyn_elem) |eb| eb * dyn_words else 0;
        const total = s.static_bytes + dyn_bytes;
        if (unlisted or s.unknown or total > limit) {
            const suffix: []const u8 = if (s.unknown) " (Workgroup array length not resolvable: parser must count it)" else if (unlisted) " (dynamic array with no dyn_max entry: add its launcher maximum)" else "";
            const line = try std.fmt.allocPrint(a, "{s}: {d} bytes (static {d}, dyn {d}) over {d}{s}\n", .{ e.name, total, s.static_bytes, dyn_bytes, limit, suffix });
            defer a.free(line);
            try bad.appendSlice(a, line);
        }
    }
    if (bad.items.len != 0) {
        std.debug.print("Vulkan shared memory over 32 KB:\n{s}", .{bad.items});
        return error.TestUnexpectedResult;
    }
}

test "smemOf sees a SpecId-3 array sized by OpSpecConstantOp (SMEM*2)" {
    // header + OpTypeInt(1), OpSpecConstant(2, SpecId 3), OpConstant(3)=2,
    // OpSpecConstantOp(4)=IMul(2,3), OpTypeArray(5, float, 4), ptr(6), var(7):
    // glslc emits this for `shared float sh[SMEM * 2]`; the length is a spec-op
    // result, not the spec constant itself, and must still count as dynamic (x2).
    const words = [_]u32{ 0x07230203, 0x00010000, 0, 99, 0, 262165, 1, 32, 0, 327730, 1, 2, 3, 1, 262215, 2, 1, 3, 262187, 1, 3, 2, 393268, 1, 4, 132, 2, 3, 262172, 5, 1, 4, 262176, 6, 4, 5, 262203, 6, 7, 4 };
    const s = smemOf(std.mem.sliceAsBytes(&words));
    try std.testing.expectEqual(@as(usize, 0), s.static_bytes);
    try std.testing.expectEqual(@as(?usize, 8), s.dyn_elem);
}

test "smemOf flags a Workgroup array with an unresolvable length" {
    // header + OpTypeInt(1), OpTypeArray(2, float, 3) where id 3 is never defined:
    // an unknown length must not silently count as one element of static storage.
    const words = [_]u32{ 0x07230203, 0x00010000, 0, 10, 0, 262165, 1, 32, 0, 262172, 2, 1, 3, 262176, 4, 4, 2, 262203, 4, 5, 4 };
    const s = smemOf(std.mem.sliceAsBytes(&words));
    try std.testing.expect(s.unknown);
}

test "smemOf sees a SpecId-3 workgroup array (synthetic module)" {
    // header + OpTypeInt(1), OpSpecConstant(2, SpecId 3), OpDecorate, OpTypeArray(3),
    // OpTypePointer(4, Workgroup), OpVariable(5, Workgroup): one dynamic float array
    const words = [_]u32{ 0x07230203, 0x00010000, 0, 10, 0, 262165, 1, 32, 0, 327730, 1, 2, 3, 1, 262215, 2, 1, 3, 262172, 3, 1, 2, 262176, 4, 4, 3, 262203, 4, 5, 4 };
    const s = smemOf(std.mem.sliceAsBytes(&words));
    try std.testing.expectEqual(@as(usize, 0), s.static_bytes);
    try std.testing.expectEqual(@as(?usize, 4), s.dyn_elem);
}
