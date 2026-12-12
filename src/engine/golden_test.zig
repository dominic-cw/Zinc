const std = @import("std");
const testing = std.testing;
const diag = @import("diag.zig");
const checkpoint = @import("checkpoint.zig");
const Checkpoint = checkpoint.Checkpoint;
const model_zig = @import("model.zig");
const Model = model_zig.Model;
const State = model_zig.State;
const Trace = model_zig.Trace;

const tiny = @import("testdata.zig");

fn runGolden(gpa: std.mem.Allocator, bytes: []const u8) !void {
    var ckpt = Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(bytes);
    var model = try Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    var st = try State.init(gpa, &model);
    defer st.deinit();
    try expectGolden(gpa, &model, &st);
}

fn goldenF32(bytes: []const u8, i: usize) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
}

/// Run the fixture's tokens through `st` and compare every layer and logit with the reference.
pub fn expectGolden(gpa: std.mem.Allocator, model: *const Model, st: *State) !void {
    st.kv_f32 = true; // the reference keeps its cache in f32
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const g = parsed.value.object;
    const tokens = g.get("tokens").?.array.items;
    const want_router = g.get("router_topk").?.array.items; // [L][T][k]
    const want_groups = g.get("indexer_groups").?.object; // "layer" -> [T][budget]
    const want_ple = g.get("ple_ids").?.array.items; // [T][heads]
    const want_argmax = g.get("argmax").?.array.items;

    const c = &model.cfg;
    const n_layers = c.numLayers();
    const H4 = c.hidden_size * c.hc_count;
    const V = c.vocab_size;
    const T = tokens.len;
    const budget_groups = c.idx_budget / c.idx_group;
    try testing.expectEqual(T * V * 4, tiny.logits.len);
    try testing.expectEqual(n_layers * T * H4 * 4, tiny.hidden.len);
    // the fixture must actually exercise sparse selection
    try testing.expect(T / c.idx_group > budget_groups);

    const hidden = try gpa.alloc(f32, n_layers * H4);
    defer gpa.free(hidden);
    const router = try gpa.alloc(u32, n_layers * c.top_k);
    defer gpa.free(router);
    const groups = try gpa.alloc(i32, n_layers * budget_groups);
    defer gpa.free(groups);
    var ple_ids: [64]u64 = undefined;
    const n_ple_heads = (c.ngram_size - 1) * c.heads_per_ngram;
    const trace: Trace = .{ .hidden = hidden, .router = router, .groups = groups, .ple_ids = ple_ids[0..n_ple_heads] };
    st.trace = &trace;
    defer st.trace = null;

    var worst_hidden: f32 = 0.0;
    var worst_logit: f32 = 0.0;
    for (tokens, 0..) |tok, t| {
        const logits = (try model.step(st, @intCast(tok.integer), true)).?;

        // discrete decisions first: they localise a failure much better than a float diff
        for (want_ple[t].array.items, 0..) |want, h| {
            try testing.expectEqual(@as(u64, @intCast(want.integer)), ple_ids[h]);
        }
        for (0..n_layers) |li| {
            for (want_router[li].array.items[t].array.items, 0..) |want, k| {
                try testing.expectEqual(@as(u32, @intCast(want.integer)), router[li * c.top_k + k]);
            }
            var key: [8]u8 = undefined;
            if (want_groups.get(try std.fmt.bufPrint(&key, "{d}", .{li}))) |layer_groups| {
                for (layer_groups.array.items[t].array.items, 0..) |want, k| {
                    try testing.expectEqual(@as(i32, @intCast(want.integer)), groups[li * budget_groups + k]);
                }
            }
            for (0..H4) |j| {
                const want = goldenF32(tiny.hidden, (li * T + t) * H4 + j);
                const got = hidden[li * H4 + j];
                const err = @abs(got - want) / @max(1.0, @abs(want));
                if (err > worst_hidden) worst_hidden = err;
                if (err > 2e-4) {
                    std.debug.print("hidden mismatch: token {d} layer {d} elem {d}: got {d} want {d}\n", .{ t, li, j, got, want });
                    return error.TestExpectedEqual;
                }
            }
        }
        var best: usize = 0;
        for (logits, 0..) |got, v| {
            const want = goldenF32(tiny.logits, t * V + v);
            const err = @abs(got - want);
            if (err > worst_logit) worst_logit = err;
            try testing.expectApproxEqAbs(want, got, 5e-4);
            if (got > logits[best]) best = v;
        }
        try testing.expectEqual(@as(usize, @intCast(want_argmax[t].integer)), best);
    }
    try testing.expectEqual(T, st.pos);
}

test "tiny Qwen4 matches the reference on every layer, every token" {
    const gpa = testing.allocator;
    var ckpt = Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    var st = try State.init(gpa, &model);
    defer st.deinit();
    try expectGolden(gpa, &model, &st);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const tokens = parsed.value.object.get("tokens").?.array.items;
    const T = tokens.len;

    // reset must return to a truly empty sequence: replaying gives identical logits
    const last = try gpa.dupe(f32, st.logits);
    defer gpa.free(last);
    st.reset(&model);
    for (tokens, 0..) |tok, t| _ = try model.step(&st, @intCast(tok.integer), t + 1 == T);
    try testing.expectEqualSlices(f32, last, st.logits);

    // threads change nothing: rows are independent
    const pool = try model_zig.Pool.create(gpa, testing.io, 3);
    defer pool.destroy();
    st.reset(&model);
    st.pool = pool;
    st.prefetch = true;
    for (tokens, 0..) |tok, t| _ = try model.step(&st, @intCast(tok.integer), t + 1 == T);
    try testing.expectEqualSlices(f32, last, st.logits);
}

/// Flip one BF16 exponent bit in every lane of `row` of tensor `name` in a copy of the
/// fixture's safetensors (row = last-dim slice; experts are [E, ..] so rows run over E*rows1).
fn corrupted(gpa: std.mem.Allocator, name: []const u8, row: usize) ![]u8 {
    var ckpt = Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    const t = ckpt.get(name) orelse return error.TestUnexpectedResult;
    const elem = 2; // BF16 in this fixture
    const lanes = t.shape[t.shape.len - 1]; // one last-dim row, also of a 3-D expert tensor
    const off = (row * lanes) * elem;
    const out = try gpa.dupe(u8, tiny.model);
    const base = @intFromPtr(t.data.ptr) - @intFromPtr(tiny.model.ptr);
    std.debug.assert(t.dtype == .bf16 and off + lanes * elem <= t.data.len); // inside this tensor
    for (0..lanes) |i| out[base + off + i * elem + 1] ^= 0x10; // exponent bit: finite, but wrong
    return out;
}

// One corrupted row per distinct tensor kind must make the golden comparison fail: the
// oracle would be blind to that whole path if any of these slipped through.
test "negative control: the golden comparison fails when one row of each tensor kind is corrupted" {
    const gpa = testing.allocator;
    const P = "model.language_model.layers.";
    const cases = [_]struct { name: []const u8, row: usize, label: []const u8 }{
        .{ .name = "lm_head.weight", .row = 42, .label = "lm_head" },
        .{ .name = P ++ "2.self_attn.q_proj.weight", .row = 0, .label = "attn q (fused gate+query)" },
        .{ .name = P ++ "0.linear_attn.in_proj_qkv.weight", .row = 0, .label = "ssm/gdn qkv" },
        .{ .name = P ++ "0.linear_attn.in_proj_a.weight", .row = 0, .label = "ssm/gdn alpha" },
        .{ .name = P ++ "0.linear_attn.in_proj_b.weight", .row = 0, .label = "ssm/gdn beta" },
        .{ .name = P ++ "0.mlp.gate.weight", .row = 0, .label = "router" },
        // expert weight-row 0, dim1 row 0 = gate row 0 of expert 0; row 20 = its up row 0
        .{ .name = P ++ "0.mlp.experts.gate_up_proj", .row = 0, .label = "expert gate" },
        .{ .name = P ++ "0.mlp.experts.gate_up_proj", .row = 20, .label = "expert up" },
        // down is [E,H,I]: flat last-dim row 0 is expert 0's down row 0 (all of I)
        .{ .name = P ++ "0.mlp.experts.down_proj", .row = 0, .label = "expert down" },
        .{ .name = P ++ "0.attn_hyper_connection.block_inject_weight.weight", .row = 0, .label = "hc attn inject" },
        .{ .name = P ++ "0.mlp_hyper_connection.block_inject_weight.weight", .row = 0, .label = "hc ffn inject" },
    };
    for (cases) |c| {
        const bytes = try corrupted(gpa, c.name, c.row);
        defer gpa.free(bytes);
        // only the comparison's own failures count as caught; any other error is a bug
        runGolden(gpa, bytes) catch |e| switch (e) {
            error.TestExpectedEqual, error.TestExpectedApproxEqAbs => continue,
            else => return e,
        };
        std.debug.print("negative control {s} ({s} row {d}): golden comparison did not fail\n", .{ c.label, c.name, c.row });
        return error.TestUnexpectedResult;
    }
}

test "loading rejects a checkpoint with a missing or mis-shaped tensor" {
    const gpa = testing.allocator;
    {
        var ckpt = Checkpoint.init(gpa);
        defer ckpt.deinit();
        try ckpt.addSafetensors(tiny.model);
        try testing.expect(ckpt.map.remove("model.language_model.layers.3.linear_attn.in_proj_z.weight"));
        try testing.expectError(checkpoint.Error.MissingTensor, Model.init(gpa, &ckpt, tiny.config));
        try testing.expect(std.mem.indexOf(u8, diag.last, "layers.3.linear_attn.in_proj_z.weight") != null);
    }
    {
        var ckpt = Checkpoint.init(gpa);
        defer ckpt.deinit();
        try ckpt.addSafetensors(tiny.model);
        const name = "model.language_model.layers.2.self_attn.q_norm.weight";
        var t = ckpt.get(name).?;
        t.shape = &.{t.shape[0] - 1};
        t.data = t.data[0 .. t.data.len - 2];
        try ckpt.map.put(ckpt.arena.allocator(), name, t);
        try testing.expectError(checkpoint.Error.ShapeMismatch, Model.init(gpa, &ckpt, tiny.config));
    }
}
