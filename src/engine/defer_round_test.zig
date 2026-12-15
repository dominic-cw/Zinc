//! Expert deferral in rounds (defer_rows.zig) on the widened tiny model: verify rounds and
//! batched streams defer each row as Dev.step does, within rounds' usual rounding.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model = @import("model.zig");
const Pool = @import("pool.zig").Pool;
const Defer = @import("defer.zig").Defer;
const verify_dev = @import("verify_dev.zig");
const BatchDev = @import("batch_dev.zig").BatchDev;
const argmax = @import("../tok/sampler.zig").argmax;
const dt = @import("determinism_test.zig");

test "Stage.ensure after a failed one makes every buffer again" {
    var fa: std.testing.FailingAllocator = .init(testing.allocator, .{ .fail_index = 1 });
    var s: @import("defer_rows.zig").Stage = .{};
    defer s.deinit(testing.allocator);
    try testing.expectError(error.OutOfMemory, s.ensure(fa.allocator(), 8));
    try s.ensure(testing.allocator, 8);
    try testing.expect(s.sel.len >= 8 and s.row.len >= 8 and s.w.len >= 8);
}

/// cache: 0 none, 1 the first half of the layers resident, 2 two slots a layer.
const Opt = struct { k: usize = 0, same: bool = false, cache: u8 = 0 };
const Got = struct { logits: []f32, kicked: u64 = 0, landed: u64 = 0, wrong: u64 = 0, deferred: u64 = 0 };

/// dt.run's tokens, chunk at a time: Dev.step (1) or verify rounds kept whole.
fn run(w: *dt.Wide, gpu: *Gpu, pool: *Pool, chunk: usize, o: Opt) !Got {
    const gpa = testing.allocator;
    const m = &w.model;
    const V = m.cfg.vocab_size;
    var st = try model.State.init(gpa, m);
    defer st.deinit();
    st.pool = pool;
    st.gpu = gpu;
    const d = try model.devstep.Dev.init(gpa, gpu, m);
    defer d.deinit();
    if (d.xc) |x| x.deinit();
    d.xc = null;
    if (o.cache > 0) {
        const c = &m.cfg;
        const xcache = @import("xcache.zig");
        const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
        d.xc = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, if (o.cache == 2) 2 * m.layers.len * sb else 0, c.top_k, .{})).?;
        if (o.cache == 1) for (m.layers[0 .. m.layers.len / 2], 0..) |*l, li| try d.xc.?.makeResident(li, l.moe.bp.?, .experts);
    }
    if (o.k > 0) {
        d.dfr = try Defer.create(gpa, o.k, 0, 0);
        d.dfr.?.same_layer = o.same;
    }
    try d.push(&st);
    st.dev = d;
    const toks = dt.tokens();
    const out = try gpa.alloc(f32, toks.len * V);
    errdefer gpa.free(out);
    var i: usize = 0;
    while (i < toks.len) {
        const n = @min(chunk, toks.len - i);
        const t = toks[i..][0..n];
        if (chunk == 1) @memcpy(out[i * V ..][0..V], (try m.step(&st, t[0], true)).?) else {
            try verify_dev.run(m, &st, d, t, &.{n}, out[i * V ..][0 .. n * V], null);
            try verify_dev.keep(m, &st, d, 0, t, n);
        }
        i += n;
    }
    var g: Got = .{ .logits = out };
    if (d.dfr) |f| g = .{ .logits = out, .kicked = f.kicked, .landed = f.landed, .wrong = f.wrong, .deferred = f.deferred };
    return g;
}

test "verify rounds defer each row as Dev.step does" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    const s_off = try run(&w, gpu, pool, 1, .{});
    defer gpa.free(s_off.logits);
    const s_on = try run(&w, gpu, pool, 1, .{ .k = 1 });
    defer gpa.free(s_on.logits);
    const r_off = try run(&w, gpu, pool, 4, .{});
    defer gpa.free(r_off.logits);
    const r_on = try run(&w, gpu, pool, 4, .{ .k = 1 });
    defer gpa.free(r_on.logits);
    const r_same = try run(&w, gpu, pool, 4, .{ .k = 1, .same = true });
    defer gpa.free(r_same.logits);
    const effect = dt.gap(s_off.logits, s_on.logits)[0];
    const rounding = dt.gap(s_off.logits, r_off.logits)[0];
    const on = dt.gap(s_on.logits, r_on.logits)[0];
    const same = dt.gap(r_off.logits, r_same.logits)[0];
    std.debug.print("deferral in rounds: its effect {e:.3}; round vs step off {e:.3}, on {e:.3}; landed in its own layer {e:.3}\n", .{ effect, rounding, on, same });
    try testing.expect(on < effect / 20 and same < effect / 20);
    try testing.expect(dt.gap(r_off.logits, r_on.logits)[0] > effect / 4); // really on
    try testing.expect(r_on.kicked > 0 and r_on.kicked == r_on.landed and r_on.wrong == 0);
    try testing.expectEqual(s_on.kicked, 4 * r_on.kicked); // a kick a layer for 4 rows
    try testing.expectEqual(s_on.deferred, r_on.deferred);
    try testing.expect(!gpu.failed);
}

test "verify rounds defer each row with resident layers and cached experts, as Dev.step" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    for ([_]u8{ 1, 2 }) |cache| {
        const s_off = try run(&w, gpu, pool, 1, .{ .cache = cache });
        defer gpa.free(s_off.logits);
        const s_on = try run(&w, gpu, pool, 1, .{ .k = 1, .cache = cache });
        defer gpa.free(s_on.logits);
        const r_on = try run(&w, gpu, pool, 4, .{ .k = 1, .cache = cache });
        defer gpa.free(r_on.logits);
        const effect = dt.gap(s_off.logits, s_on.logits)[0];
        const on = dt.gap(s_on.logits, r_on.logits)[0];
        std.debug.print("deferral in rounds, cache {d}: its effect {e:.3}; round vs step {e:.3}\n", .{ cache, effect, on });
        try testing.expect(on < effect / 20);
        try testing.expect(r_on.kicked > 0 and r_on.kicked == r_on.landed and r_on.wrong == 0);
        try testing.expectEqual(s_on.deferred, r_on.deferred);
    }
    try testing.expect(!gpu.failed);
}

fn alone(gpa: std.mem.Allocator, m: *const model.Model, gpu: *Gpu, dev: *model.devstep.Dev, p: []const u32, out: []u32) !void {
    var st = try model.State.init(gpa, m);
    defer st.deinit();
    st.gpu = gpu;
    var tok = argmax((try m.prefill(&st, p, true, null)).?);
    try dev.push(&st);
    for (out) |*o| {
        o.* = tok;
        tok = argmax((try dev.step(m, &st, tok, true, null)).?);
    }
    try dev.pull(&st);
}

test "batched streams, one drafting, defer each row as each stream alone does" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try model.devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    dev.dfr = try Defer.create(gpa, 1, 0, 0);
    const prompts = [_][]const u32{ &.{ 11, 22, 33, 44, 55 }, &.{ 3, 141, 59, 26, 5 }, &.{200} };
    const T = 16;
    var want: [prompts.len][T]u32 = undefined;
    for (prompts, &want) |p, *o| try alone(gpa, m, gpu, dev, p, o);
    const k0 = dev.dfr.?.kicked;
    var bd = BatchDev.init(gpa, dev, m);
    bd.margin = 0;
    defer bd.deinit();
    var sts: [prompts.len]model.State = undefined;
    var next: [prompts.len]u32 = undefined;
    for (&sts, prompts, &next) |*st, p, *nx| {
        st.* = try model.State.init(gpa, m);
        st.gpu = gpu;
        nx.* = argmax((try m.prefill(st, p, true, null)).?);
        try bd.attach(st);
    }
    defer for (&sts) |*st| st.deinit();
    const V = m.cfg.vocab_size;
    const logits = try gpa.alloc(f32, 5 * V);
    defer gpa.free(logits);
    // stream 0 drafts two a round (the second wrong: one kept), the others none
    const Item = @import("batch_dev.zig").Item;
    var d: [prompts.len]usize = @splat(0);
    for (next, want) |nx, w0| try testing.expectEqual(w0[0], nx);
    while (true) {
        var items: [prompts.len]Item = undefined;
        var toks: [prompts.len][3]u32 = undefined;
        var which: [prompts.len]usize = undefined;
        var ni: usize = 0;
        for (0..prompts.len) |i| {
            if (d[i] + 1 >= T) continue;
            var len: usize = 1;
            toks[i][0] = want[i][d[i]];
            if (i == 0 and d[i] + 2 < T and bd.canDraft(m, &sts[0], 3)) {
                toks[i][1] = want[i][d[i] + 1];
                toks[i][2] = @intCast((want[i][d[i] + 2] + 1) % V);
                len = 3;
            }
            items[ni] = .{ .st = &sts[i], .tokens = toks[i][0..len] };
            which[ni] = i;
            ni += 1;
        }
        if (ni == 0) break;
        try bd.round(m, items[0..ni], logits, null);
        var o: usize = 0;
        for (items[0..ni], which[0..ni]) |it, i| {
            try testing.expectEqual(want[i][d[i] + 1], argmax(logits[o * V ..][0..V]));
            if (it.tokens.len > 1) {
                try testing.expectEqual(want[i][d[i] + 2], argmax(logits[(o + 1) * V ..][0..V]));
                try bd.keep(m, &sts[i], it.tokens, 2);
            }
            d[i] += @min(it.tokens.len, 2);
            o += it.tokens.len;
        }
    }
    const f = dev.dfr.?;
    try testing.expect(bd.steps > 0 and f.kicked > k0 and f.kicked == f.landed and f.wrong == 0);
    for (&sts) |*st| try bd.detach(st);
    try testing.expect(!gpu.failed);
}
