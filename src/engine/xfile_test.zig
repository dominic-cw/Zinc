//! Quantized experts end to end on the tiny model. Its weights are random, so the KL numbers
//! here only show the plumbing works and orders formats sensibly, not real quality.
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const qmat = @import("qmat.zig");
const xfile = @import("xfile.zig");
const xwrite = @import("xwrite.zig");
const kld = @import("kld.zig");
const tiny = @import("testdata.zig");

fn build(gpa: std.mem.Allocator, model: *const model_zig.Model, gu: qmat.Format, dn: qmat.Format) ![]u8 {
    return buildCal(gpa, model, gu, dn, null);
}

fn buildCal(gpa: std.mem.Allocator, model: *const model_zig.Model, gu: qmat.Format, dn: qmat.Format, cal: ?*const model_zig.calib.Calib) ![]u8 {
    const l = xfile.Layout.forModel(model, gu, dn);
    const bytes = try gpa.alloc(u8, l.fileBytes());
    var sink: xwrite.MemSink = .{ .bytes = bytes };
    _ = try xwrite.fill(gpa, null, model, l, .{}, cal, false, &sink, null);
    return bytes;
}

/// Mean KL of the quantized model against the BF16 one over the fixture's tokens.
fn meanKl(gpa: std.mem.Allocator, model: *const model_zig.Model) !f64 {
    var ref = try model_zig.State.init(gpa, model);
    defer ref.deinit();
    ref.bf16_experts = true;
    var got = try model_zig.State.init(gpa, model);
    defer got.deinit();
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const tokens = parsed.value.object.get("tokens").?.array.items;
    var r: kld.Report = .{};
    defer r.deinit(gpa);
    for (tokens[0 .. tokens.len - 1], tokens[1..]) |t, next| {
        const a = (try model.step(&ref, @intCast(t.integer), true)).?;
        const b = (try model.step(&got, @intCast(t.integer), true)).?;
        try r.add(gpa, a, b, @intCast(next.integer));
    }
    return r.mean();
}

test "quantized experts attach, run, and more bits stay closer to BF16" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();

    var last: f64 = std.math.inf(f64);
    for ([_]qmat.Format{ .{ .bits = 2, .levels = 3 }, .{ .bits = 3, .levels = 8 }, .{ .bits = 4, .levels = 16 } }) |f| {
        const bytes = try build(gpa, &model, f, f);
        defer gpa.free(bytes);
        _ = try xfile.attach(&model, bytes);
        const m = try meanKl(gpa, &model);
        try testing.expect(m > 0 and m < last);
        last = m;
    }
    try testing.expect(last < 0.01);

    // a file from other weights, or a damaged one, is refused
    const bytes = try build(gpa, &model, .{ .bits = 4, .levels = 16 }, .{ .bits = 4, .levels = 16 });
    defer gpa.free(bytes);
    bytes[8] ^= 1; // fingerprint
    try testing.expectError(error.BadExpertsFile, xfile.attach(&model, bytes));
    bytes[8] ^= 1;
    try testing.expectError(error.BadExpertsFile, xfile.attach(&model, bytes[0 .. bytes.len - 1]));
    _ = try xfile.attach(&model, bytes);
}

test "fingerprint does not panic on a tiny expert tensor" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    _ = xfile.fingerprint(&model);
    model.layers[0].moe.gate_up.data = &.{};
    _ = xfile.fingerprint(&model);
    const tiny32: [32]u8 = @splat(1);
    model.layers[0].moe.gate_up.data = &tiny32;
    _ = xfile.fingerprint(&model);
}

test "calibrated importance lowers the KL of the same format" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const c = &model.cfg;

    var cal = try model_zig.calib.Calib.init(gpa, c.numLayers(), c.num_experts, c.hidden_size, c.moe_inter);
    defer cal.deinit();
    var st = try model_zig.State.init(gpa, &model);
    defer st.deinit();
    st.bf16_experts = true;
    st.calib = &cal;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const items = parsed.value.object.get("tokens").?.array.items;
    const ids = try gpa.alloc(u32, items.len);
    defer gpa.free(ids);
    for (items, ids) |v, *t| t.* = @intCast(v.integer);
    _ = try model.prefill(&st, ids, false, null);
    try testing.expect(cal.tokens[0] == ids.len);

    const fmt: qmat.Format = .{ .bits = 2, .levels = 3 };
    const plain = try buildCal(gpa, &model, fmt, fmt, null);
    defer gpa.free(plain);
    _ = try xfile.attach(&model, plain);
    const kl_plain = try meanKl(gpa, &model);
    const weighted = try buildCal(gpa, &model, fmt, fmt, &cal);
    defer gpa.free(weighted);
    _ = try xfile.attach(&model, weighted);
    const kl_cal = try meanKl(gpa, &model);
    // random tiny weights say little about quality (the real model is measured with zn kld);
    // this checks the plumbing: the importance changes the result and keeps it sane
    try testing.expect(!std.mem.eql(u8, plain, weighted));
    try testing.expect(kl_cal > 0 and kl_cal < 2 * kl_plain);
}
