//! NVFP4 KV against BF16 KV on the tiny model.
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const Model = model_zig.Model;
const State = model_zig.State;
const Snapshot = @import("snapshot.zig").Snapshot;
const attn = @import("attn.zig");
const kld = @import("kld.zig");
const tiny = @import("testdata.zig");

fn argmax(x: []const f32) usize {
    var best: usize = 0;
    for (x, 0..) |v, i| if (v > x[best]) {
        best = i;
    };
    return best;
}

/// Teacher-forces `tokens` through a BF16 and an NVFP4 state; returns the worst per-position
/// KL and checks the mean and greedy agreement.
const Mode = enum { f32, bf16, nvfp4, int8 };

fn initMode(gpa: std.mem.Allocator, model: *const Model, m: Mode) !State {
    var st = try State.init(gpa, model);
    st.kv_f32 = m == .f32;
    st.kv_codec = switch (m) {
        .nvfp4 => .nvfp4,
        .int8 => .int8,
        else => .bf16,
    };
    return st;
}

const Stats = struct { max: f64, mean: f64, same: usize, gap: f32 };

fn compare(gpa: std.mem.Allocator, model: *const Model, tokens: []const u32, label: []const u8, rm: Mode, gm: Mode) !Stats {
    var ref = try initMode(gpa, model, rm);
    defer ref.deinit();
    var got = try initMode(gpa, model, gm);
    defer got.deinit();
    var worst: f64 = 0;
    var sum: f64 = 0;
    var same: usize = 0;
    var gap: f32 = 0; // widest reference logit gap a greedy flip crossed
    for (tokens) |tok| {
        const a = (try model.step(&ref, tok, true)).?;
        const b = (try model.step(&got, tok, true)).?;
        const d = kld.kl(a, b);
        worst = @max(worst, d);
        sum += d;
        if (argmax(a) == argmax(b)) same += 1 else gap = @max(gap, a[argmax(a)] - a[argmax(b)]);
    }
    const mean = sum / @as(f64, @floatFromInt(tokens.len));
    std.debug.print("kv {s} vs {s} ({s}, {d} tokens): KL max {e:.3} mean {e:.3}, greedy same {d}/{d} (flip gap <= {d:.3})\n", .{ @tagName(gm), @tagName(rm), label, tokens.len, worst, mean, same, tokens.len, gap });
    return .{ .max = worst, .mean = mean, .same = same, .gap = gap };
}

fn loadTiny(gpa: std.mem.Allocator, ckpt: *model_zig.Checkpoint) !Model {
    try ckpt.addSafetensors(tiny.model);
    return Model.init(gpa, ckpt, tiny.config);
}

test "nvfp4 kv: logits stay close to bf16 kv" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    var model = try loadTiny(gpa, &ckpt);
    defer model.deinit();

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const items = parsed.value.object.get("tokens").?.array.items;
    const golden = try gpa.alloc(u32, items.len);
    defer gpa.free(golden);
    for (golden, items) |*t, v| t.* = @intCast(v.integer);
    try check(try compare(gpa, &model, golden, "golden", .bf16, .nvfp4), golden.len);
    _ = try compare(gpa, &model, golden, "golden", .f32, .bf16); // scale: BF16's own rounding

    var long: [300]u32 = undefined;
    for ([_]u64{ 4, 6 }) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        for (&long) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
        try check(try compare(gpa, &model, &long, "random", .bf16, .nvfp4), long.len);
        _ = try compare(gpa, &model, &long, "random", .f32, .bf16);
    }

    // past 256 tokens attend() splits heads over the pool: the same logits
    var plain = try initMode(gpa, &model, .nvfp4);
    defer plain.deinit();
    var pooled = try initMode(gpa, &model, .nvfp4);
    defer pooled.deinit();
    const pool = try model_zig.Pool.create(gpa, testing.io, 3);
    defer pool.destroy();
    pooled.pool = pool;
    for (long) |t| try testing.expectEqualSlices(f32, (try model.step(&plain, t, true)).?, (try model.step(&pooled, t, true)).?);
}

/// Bounds, about twice the measured worst (see the commit): K/V rows carry ~9.5% RMS error
/// (vs ~0.1% for BF16), so mean KL is ~1e-3 nats, some 5000x BF16's; single positions reach
/// ~4e-2 where the error flips an indexer group choice (BF16 alone reaches 2e-2 there). The
/// tiny model's random weights put its top two logits a median 0.2 apart, so greedy flips
/// happen, but only across gaps under 0.3.
fn check(z: Stats, n: usize) !void {
    try testing.expect(z.mean < 2.5e-3);
    try testing.expect(z.max < 0.1);
    try testing.expect(z.same * 10 >= n * 9);
    try testing.expect(z.gap < 0.5);
}

test "int8 kv: logits stay close to bf16 kv (tolerance, not exact)" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    var model = try loadTiny(gpa, &ckpt);
    defer model.deinit();
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const items = parsed.value.object.get("tokens").?.array.items;
    const golden = try gpa.alloc(u32, items.len);
    defer gpa.free(golden);
    for (golden, items) |*t, v| t.* = @intCast(v.integer);
    const z = try compare(gpa, &model, golden, "golden", .bf16, .int8);
    // int8 rows carry ~0.5% RMS error (vs ~9.5% NVFP4, ~0.1% BF16): mean KL far below
    // NVFP4's ~1e-3, no greedy flip across a wide gap. Bounds are loose: the tiny
    // model's random weights make single positions swing by indexer ties.
    try testing.expect(z.mean < 1e-3);
    try testing.expect(z.max < 0.15);
    try testing.expect(z.same * 10 >= golden.len * 9);
    try testing.expect(z.gap < 0.5);
    var long: [300]u32 = undefined;
    for ([_]u64{4}) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        for (&long) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
        const r = try compare(gpa, &model, &long, "random", .bf16, .int8);
        try testing.expect(r.mean < 1e-3 and r.max < 0.15);
    }
    // bytes a token at the real shapes, and the tiny model's
    try testing.expectEqual(@as(usize, 1152), attn.kvBytesPerToken(.int8, 256, 2));
    try testing.expectEqual(@as(usize, 2048), attn.kvBytesPerToken(.bf16, 256, 2));
    try testing.expectEqual(@as(usize, 144), attn.kvBytesPerToken(.int8, 32, 2));
    // a pooled run matches the plain one bit for bit (same stored bytes)
    var plain = try initMode(gpa, &model, .int8);
    defer plain.deinit();
    var pooled = try initMode(gpa, &model, .int8);
    defer pooled.deinit();
    const pool = try model_zig.Pool.create(gpa, testing.io, 3);
    defer pool.destroy();
    pooled.pool = pool;
    for (long) |tok| try testing.expectEqualSlices(f32, (try model.step(&plain, tok, true)).?, (try model.step(&pooled, tok, true)).?);
}

test "nvfp4 kv: snapshot restore continues identically; bytes per token" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    var model = try loadTiny(gpa, &ckpt);
    defer model.deinit();
    const c = &model.cfg;
    var st = try State.init(gpa, &model);
    defer st.deinit();
    st.kv_codec = .nvfp4;

    var toks: [40]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % c.vocab_size);
    const n0 = 13; // mid group
    _ = try model.prefill(&st, toks[0..n0], true, null);
    var snap = try Snapshot.init(gpa, &st);
    defer snap.deinit();
    try snap.save(&st);

    const rest = toks[n0..];
    const want = try gpa.alloc(f32, rest.len * c.vocab_size);
    defer gpa.free(want);
    for (rest, 0..) |t, i| @memcpy(want[i * c.vocab_size ..][0..c.vocab_size], (try model.step(&st, t, true)).?);

    // bytes per token: the 592 of the real model's dims, and what the tiny lists hold
    try testing.expectEqual(@as(usize, 592), attn.kvBytesPerToken(.nvfp4, 256, 2));
    try testing.expectEqual(@as(usize, 2048), attn.kvBytesPerToken(.bf16, 256, 2));
    const per = attn.kvBytesPerToken(.nvfp4, c.head_dim, c.num_kv_heads);
    try testing.expectEqual(@as(usize, 88), per); // 2 * 2 * (16 + 2 + 4)
    for (st.layers) |ls| if (ls.attn) |as| {
        try testing.expectEqual(toks.len * per, as.k4.len * as.k4.row_bytes + as.v4.len * as.v4.row_bytes);
        try testing.expectEqual(@as(usize, 0), as.k.len);
    };

    try snap.restore(&st);
    for (st.layers) |ls| if (ls.attn) |as| try testing.expectEqual(n0 * per, as.k4.len * as.k4.row_bytes + as.v4.len * as.v4.row_bytes);
    for (rest, 0..) |t, i| try testing.expectEqualSlices(f32, want[i * c.vocab_size ..][0..c.vocab_size], (try model.step(&st, t, true)).?);

    // a rewind that leaves rows past pos (as one that only moves st.pos) is safe: the
    // row at pos is written in place and the rows after it dropped
    try snap.restore(&st);
    for (st.layers) |*ls| if (ls.attn) |*as| for (n0..n0 + 5) |t| {
        @memset(try as.k4.put(gpa, t), 0x5a);
        @memset(try as.v4.put(gpa, t), 0xa5);
    };
    for (rest, 0..) |t, i| try testing.expectEqualSlices(f32, want[i * c.vocab_size ..][0..c.vocab_size], (try model.step(&st, t, true)).?);
}

const pages = @import("../kv/pages.zig");

/// Logits of `toks` through a fresh state: one step at a time, or prefilled in chunks
/// of 37 (then only the last), pooled when given, into `out` ([n][vocab]).
fn run(gpa: std.mem.Allocator, model: *const Model, m: Mode, toks: []const u32, chunked: bool, pool: ?*model_zig.Pool, out: []f32) !void {
    var st = try initMode(gpa, model, m);
    defer st.deinit();
    st.pool = pool;
    st.prefill_chunk = 37;
    const V = model.cfg.vocab_size;
    if (chunked) {
        @memcpy(out[0..V], (try model.prefill(&st, toks, true, null)).?);
    } else for (toks, 0..) |t, i| @memcpy(out[i * V ..][0..V], (try model.step(&st, t, true)).?);
}

test "snapshot: spans past pos are not recorded" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    var model = try loadTiny(gpa, &ckpt);
    defer model.deinit();
    const H = model.cfg.hidden_size;
    var st = try State.init(gpa, &model);
    defer st.deinit();
    const emb = try gpa.alloc(f32, 2 * H);
    defer gpa.free(emb);
    for (emb, 0..) |*e, i| e.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    try st.addImage(10, 1, 2, emb);
    _ = try model.prefill(&st, &.{ 11, 22, 33, 44 }, false, null);
    try testing.expectEqual(@as(usize, 4), st.pos);
    var snap = try Snapshot.init(gpa, &st);
    defer snap.deinit();
    try snap.save(&st);
    try testing.expectEqual(@as(usize, 0), snap.spans_len);
    // at pos 11 the image at 10 has been reached, so it counts
    _ = try model.prefill(&st, &.{ 7, 7, 7, 7, 7, 7, 7 }, false, null);
    try snap.save(&st);
    try testing.expectEqual(@as(usize, 1), snap.spans_len);
}

test "paged kv: 4-token pages give the logits of 256-token pages" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    var model = try loadTiny(gpa, &ckpt);
    defer model.deinit();
    const V = model.cfg.vocab_size;
    defer pages.default_shift = 8;
    var toks: [300]u32 = undefined; // past 256: attention runs on the pool, big pages split
    var prng = std.Random.DefaultPrng.init(3);
    for (&toks) |*t| t.* = prng.random().uintLessThan(u32, @intCast(V));
    const pool = try model_zig.Pool.create(gpa, testing.io, 3);
    defer pool.destroy();
    const want = try gpa.alloc(f32, toks.len * V);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, toks.len * V);
    defer gpa.free(got);
    for ([_]Mode{ .f32, .bf16, .nvfp4, .int8 }) |m| for ([_]bool{ false, true }) |chunked| for ([_]?*model_zig.Pool{ null, pool }) |pl| {
        pages.default_shift = 8;
        try run(gpa, &model, m, &toks, chunked, pl, want);
        pages.default_shift = 2;
        try run(gpa, &model, m, &toks, chunked, pl, got);
        const n = if (chunked) V else toks.len * V; // a prefill gives its last logits
        try testing.expectEqualSlices(f32, want[0..n], got[0..n]);
    };

    // and the reference still matches on every layer
    var st = try State.init(gpa, &model);
    defer st.deinit();
    try @import("golden_test.zig").expectGolden(gpa, &model, &st);
}

fn live() usize {
    return pages.live_bytes.load(.monotonic);
}

fn held(st: *State) usize {
    var n: usize = 0;
    for (st.layers) |*ls| if (ls.attn) |*as| {
        n += as.heldBytes();
    };
    return n;
}

/// The table `m` writes.
fn active(as: *attn.AttnState, m: Mode) *pages.Rows {
    return switch (m) {
        .f32 => &as.kf,
        .bf16 => &as.k,
        .nvfp4 => &as.k4,
        .int8 => &as.k8,
    };
}

test "paged kv: snapshots and forks share pages, copy tails on write, reset frees" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    var model = try loadTiny(gpa, &ckpt);
    defer model.deinit();
    const V = model.cfg.vocab_size;
    pages.default_shift = 2; // 4 tokens a page
    defer pages.default_shift = 8;
    var toks: [31]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast((i * 53 + 7) % V);
    const n0 = 21; // mid page
    const want = try gpa.alloc(f32, (toks.len - n0) * V);
    defer gpa.free(want);

    for ([_]Mode{ .f32, .bf16, .nvfp4, .int8 }) |m| {
        const base = live();
        var st = try initMode(gpa, &model, m);
        defer st.deinit();
        _ = try model.prefill(&st, toks[0..n0], false, null);
        try testing.expectEqual(base + held(&st), live());
        var snap = try Snapshot.init(gpa, &st);
        defer snap.deinit();
        try snap.save(&st);
        try testing.expectEqual(base + held(&st), live()); // shared, not copied
        for (st.layers) |*ls| if (ls.attn) |*as| {
            try testing.expect(as.groups.pages.items.len > 1); // 5 groups, 4 a page
            for (active(as, m).pages.items) |p| try testing.expectEqual(@as(u32, 2), pages.refs(p));
            for (as.groups.pages.items) |p| try testing.expectEqual(@as(u32, 2), pages.refs(p));
        };

        for (toks[n0..], 0..) |t, i| @memcpy(want[i * V ..][0..V], (try model.step(&st, t, true)).?);
        try testing.expectEqual(base + held(&st), live()); // the shared tail grew in place

        // restore: the same continuation, and still no page copied
        for (0..2) |_| {
            try snap.restore(&st);
            for (toks[n0..], 0..) |t, i| try testing.expectEqualSlices(f32, want[i * V ..][0..V], (try model.step(&st, t, true)).?);
            try testing.expectEqual(base + held(&st), live());
        }

        // a second sequence forked from the snapshot: full pages shared three ways, its
        // tail copied on its first write, the same continuation
        var other = try initMode(gpa, &model, m);
        defer other.deinit();
        try snap.restore(&other);
        _ = try model.step(&other, toks[n0], false);
        for (st.layers, other.layers) |*ls, *lo| if (ls.attn) |*as| {
            const a = active(as, m).pages.items;
            const b = active(&lo.attn.?, m).pages.items;
            for (0..n0 / 4) |i| {
                try testing.expectEqual(a[i], b[i]);
                try testing.expectEqual(@as(u32, 3), pages.refs(a[i]));
            }
            try testing.expect(a[n0 / 4] != b[n0 / 4]);
            // index keys alike: the full page shared three ways, the same keys so far
            const ga = as.groups.pages.items;
            const gb = lo.attn.?.groups.pages.items;
            try testing.expectEqual(ga[0], gb[0]);
            try testing.expectEqual(@as(u32, 3), pages.refs(ga[0]));
            try testing.expectEqual(@as(usize, (n0 + 1) / 4), lo.attn.?.groups.len);
            for (0..lo.attn.?.groups.len) |g| try testing.expectEqualSlices(u8, as.groups.row(g), lo.attn.?.groups.row(g));
        };
        for (toks[n0 + 1 ..], 1..) |t, i| try testing.expectEqualSlices(f32, want[i * V ..][0..V], (try model.step(&other, t, true)).?);

        // reset frees what only the state held; the snapshot's go with it
        st.reset(&model);
        other.reset(&model);
        try testing.expectEqual(@as(usize, 0), held(&st) + held(&other));
        try testing.expect(live() > base);
        snap.release();
        try testing.expectEqual(base, live());
    }
}
