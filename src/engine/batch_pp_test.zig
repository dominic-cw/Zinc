//! Ping-pong rounds (batch_pp.zig) on the widened tiny model: two and three streams in
//! halves decode as each stream alone does, its PLE layer included, with no expert cache
//! (its fills would differ by path) and with resident layers (no fills); with the cache
//! filling, it runs (its tokens may differ by the fills).
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model = @import("model.zig");
const xcache = @import("xcache.zig");
const BatchDev = @import("batch_dev.zig").BatchDev;
const argmax = @import("../tok/sampler.zig").argmax;
const dt = @import("determinism_test.zig");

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

test "ping-pong rounds decode as each stream alone does" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    const c = &m.cfg;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const prompts = [_][]const u32{ &.{ 11, 22, 33, 44, 55 }, &.{ 3, 141, 59, 26, 5 }, &.{200} };
    const T = 16;
    const V = c.vocab_size;
    for ([_]u64{ 0, 0b01001, 1 << 63 }) |mask| {
        const dev = try model.devstep.Dev.init(gpa, gpu, m);
        defer dev.deinit();
        const cached = mask == 1 << 63;
        if (!cached) if (dev.xc) |x| x.deinit();
        if (!cached) dev.xc = null;
        if (mask != 0 and !cached) {
            dev.xc = try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{});
            for (m.layers, 0..) |*l, li| if (mask >> @intCast(li) & 1 != 0) try dev.xc.?.makeResident(li, l.moe.bp.?, .experts);
            if (m.layers[0].moe.bp.?.rot != null) dev.xc.?.rot = try @import("xrot.zig").XRot.init(gpa, gpu, c.hidden_size, c.moe_inter) orelse return error.SkipZigTest;
        }
        var want: [prompts.len][T]u32 = undefined;
        for (prompts, &want) |p, *o| try alone(gpa, m, gpu, dev, p, o);
        for ([_]usize{ 2, 3 }) |ns| {
            var bd = BatchDev.init(gpa, dev, m);
            defer bd.deinit();
            bd.margin = 0;
            bd.pingpong = true;
            var sts: [prompts.len]model.State = undefined;
            var next: [prompts.len]u32 = undefined;
            for (sts[0..ns], prompts[0..ns], next[0..ns]) |*st, p, *nx| {
                st.* = try model.State.init(gpa, m);
                st.gpu = gpu;
                nx.* = argmax((try m.prefill(st, p, true, null)).?);
                try bd.attach(st);
            }
            defer for (sts[0..ns]) |*st| st.deinit();
            const logits = try gpa.alloc(f32, ns * V);
            defer gpa.free(logits);
            var got: [prompts.len][T]u32 = undefined;
            var list: [prompts.len]*model.State = undefined;
            for (&list, &sts) |*l, *st| l.* = st;
            for (0..T) |t| {
                for (got[0..ns], next[0..ns]) |*g, nx| g[t] = nx;
                if (t + 1 == T) break;
                try bd.step(m, list[0..ns], next[0..ns], logits);
                for (next[0..ns], 0..) |*nx, i| nx.* = argmax(logits[i * V ..][0..V]);
            }
            if (!cached) for (want[0..ns], got[0..ns]) |a, b| try testing.expectEqualSlices(u32, &a, &b);
            if (cached) if (dev.xc) |x| try testing.expect(x.s.hits > 0); // (none when VRAM is short)
            try testing.expectEqual(@as(u64, T - 1), bd.pp_rounds);
            for (sts[0..ns]) |*st| try bd.detach(st);
        }
    }
    try testing.expect(!gpu.failed);
}
