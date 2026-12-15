//! The expert projections used by the server, grouped by layer and expert.
const std = @import("std");
const engine = @import("../engine/model.zig");
const Mat = @import("../engine/mat.zig").Mat;
const QMat = engine.qmat.QMat;

const Location = enum { cpu, gpu_vram };

const Tensor = struct {
    proj: []const u8,
    layout: []const u8,
    bits: u8,
    rows: usize,
    cols: usize,
    bytes: usize,
    placement: Location = .cpu,

    fn dense(proj: []const u8, mat: Mat, gpu: ?*const engine.Gpu) Tensor {
        const resident_q8 = if (gpu) |g| g.residentQ8(mat) else null;
        const enc: Mat.Enc = if (resident_q8 == true) .q8r64 else mat.enc;
        return .{
            .proj = proj,
            .layout = @tagName(enc),
            .bits = switch (enc) {
                .bf16, .f16 => 16,
                .f32 => 32,
                .q8r64 => 8,
            },
            .rows = mat.rows,
            .cols = mat.cols,
            .bytes = if (resident_q8 == true) mat.rows * (if (gpu.?.residentQ4(mat)) @import("../engine/gpu.zig").q4gRowBytes(mat.cols, 64) else if (gpu.?.residentQ6(mat)) @import("../engine/gpu.zig").q6gRowBytes(mat.cols, 64) else engine.Gpu.q8RowBytes(mat.cols)) else mat.data.len,
            .placement = if (resident_q8 != null) .gpu_vram else .cpu,
        };
    }

    fn quantized(proj: []const u8, mat: QMat, rows: usize) Tensor {
        return .{
            .proj = proj,
            .layout = if (mat.fmt.levels == 3) "ternary" else "qmat",
            .bits = mat.fmt.bits,
            .rows = rows,
            .cols = mat.cols,
            .bytes = rows * mat.fmt.rowBytes(mat.cols),
        };
    }
};

fn writeExpert(json: *std.json.Stringify, layer: usize, expert: ?usize, tensors: [3]Tensor) !void {
    var bytes: usize = 0;
    var device_count: usize = 0;
    for (tensors) |tensor| {
        bytes += tensor.bytes;
        if (tensor.placement == .gpu_vram) device_count += 1;
    }
    try json.write(.{
        .layer = layer,
        .expert = expert,
        .shared = expert == null,
        .placement = switch (device_count) {
            0 => "cpu",
            3 => "gpu_vram",
            else => "mixed",
        },
        .bytes = bytes,
        .tensors = tensors,
    });
}

pub fn format(alloc: std.mem.Allocator, model: *const engine.Model, gpu: ?*const engine.Gpu, file_bytes: u64, bf16_experts: bool, bf16_down: bool) ![]u8 {
    var out = std.Io.Writer.Allocating.init(alloc);
    defer out.deinit();
    var json: std.json.Stringify = .{ .writer = &out.writer };
    try json.beginObject();
    try json.objectField("file_bytes");
    try json.write(file_bytes);
    try json.objectField("experts");
    try json.beginArray();
    const layout = engine.bpx.Layout.forModel(model);
    const H = model.cfg.hidden_size;
    const I = model.cfg.moe_inter;
    for (model.layers, 0..) |*layer, li| {
        const m = &layer.moe;
        const q_gate_up = if (bf16_experts) null else m.q_gate_up;
        const q_down = if (q_gate_up != null and !bf16_down) m.q_down else null;
        const routed: [3]Tensor = if (!bf16_experts and m.bp != null) blk: {
            // The gate and up each own half of the bitplane tiles and scales. (Per-expert
            // files: expert 0's formats name the row; bytes average the layer's kinds.)
            var lay = layout;
            const gk = m.bp.?.gu[0].kind;
            const dk = m.bp.?.dn[0].kind;
            lay.plan.gu[li] = gk;
            lay.plan.dn[li] = dk;
            var gu_sum: usize = 0;
            var dn_sum: usize = 0;
            for (m.bp.?.gu) |g| gu_sum += lay.guTiles() * (H / 128) * g.kind.tileBytes();
            for (m.bp.?.dn) |d| dn_sum += lay.dnTiles() * (I / 128) * d.kind.tileBytes();
            const gu_bytes = (gu_sum / @max(1, m.bp.?.gu.len)) / 2 + lay.guScales();
            break :blk .{
                .{ .proj = "gate", .layout = @tagName(gk), .bits = gk.bits(), .rows = I, .cols = H, .bytes = gu_bytes },
                .{ .proj = "up", .layout = @tagName(gk), .bits = gk.bits(), .rows = I, .cols = H, .bytes = gu_bytes },
                .{ .proj = "down", .layout = @tagName(dk), .bits = dk.bits(), .rows = H, .cols = I, .bytes = (dn_sum / @max(1, m.bp.?.dn.len)) + 2 * lay.dnScales() },
            };
        } else .{
            if (q_gate_up) |q| .quantized("gate", q, I) else .dense("gate", m.gate_up.rowsView(0, I), null),
            if (q_gate_up) |q| .quantized("up", q, I) else .dense("up", m.gate_up.rowsView(I, I), null),
            if (q_down) |q| .quantized("down", q, H) else .dense("down", m.down.rowsView(0, H), null),
        };
        // Serve offloads the trunk, including shared projections. Routed experts use CPU kernels.
        for (0..model.cfg.num_experts) |expert| try writeExpert(&json, li, expert, routed);
        try writeExpert(&json, li, null, .{
            .dense("gate", m.sh_gate, gpu),
            .dense("up", m.sh_up, gpu),
            .dense("down", m.sh_down, gpu),
        });
    }
    try json.endArray();
    try json.endObject();
    return out.toOwnedSlice();
}

test "placement reports partial GPU offload and the active qmat down fallback" {
    const alloc = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();

    const fmt: engine.qmat.Format = .{ .bits = 2, .levels = 3 };
    const layout = engine.xfile.Layout.forModel(&model, fmt, fmt);
    const file = try alloc.alloc(u8, layout.fileBytes());
    defer alloc.free(file);
    @memset(file, 0);
    const header = layout.header(engine.xfile.fingerprint(&model));
    @memcpy(file[0..@sizeOf(engine.xfile.Header)], std.mem.asBytes(&header));
    _ = try engine.xfile.attach(&model, file);

    // Supply one uploaded projection without a GPU driver.
    var gpu: engine.Gpu = undefined;
    gpu.regions = .empty;
    defer gpu.regions.deinit(alloc);
    const gate = model.layers[0].moe.sh_gate;
    try gpu.regions.append(alloc, .{ .host = @intFromPtr(gate.data.ptr), .len = gate.data.len, .dev = 1 });

    for ([_]bool{ false, true }) |fallback| {
        const body = try format(alloc, &model, &gpu, file.len, false, fallback);
        defer alloc.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, body, .{});
        defer parsed.deinit();
        const experts = parsed.value.object.get("experts").?.array.items;
        const shared = experts[model.cfg.num_experts].object;
        try std.testing.expectEqualStrings("mixed", shared.get("placement").?.string);
        const shared_projections = shared.get("tensors").?.array.items;
        try std.testing.expectEqualStrings("gpu_vram", shared_projections[0].object.get("placement").?.string);
        try std.testing.expectEqualStrings("cpu", shared_projections[1].object.get("placement").?.string);
        const routed = experts[0].object;
        try std.testing.expectEqualStrings("cpu", routed.get("placement").?.string);
        const routed_projections = routed.get("tensors").?.array.items;
        try std.testing.expectEqualStrings("ternary", routed_projections[0].object.get("layout").?.string);
        try std.testing.expectEqualStrings(if (fallback) "bf16" else "ternary", routed_projections[2].object.get("layout").?.string);
    }
}

test "placement: a q4g resident tensor reports q4g bytes, not int8 rows" {
    const alloc = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var gpu: engine.Gpu = undefined;
    gpu.regions = .empty;
    defer gpu.regions.deinit(alloc);
    const gate = model.layers[0].moe.sh_gate;
    const gz = @import("../engine/gpu.zig");
    try gpu.regions.append(alloc, .{ .host = @intFromPtr(gate.data.ptr), .len = gate.data.len, .dev = 1, .q8 = true, .q4 = true, .gl = 6, .host_row = gate.rowBytes(), .dev_row = gz.q4gRowBytes(gate.cols, 64) });
    const t = Tensor.dense("gate", gate, &gpu);
    try std.testing.expectEqual(@as(usize, gate.rows) * gz.q4gRowBytes(gate.cols, 64), t.bytes);
}
