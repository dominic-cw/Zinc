//! round_x.zig on the wide tiny model: a round's rows get the logits steps get, with the
//! CPU's experts, resident layers and a cache of two slots; rotated bitplane experts, then
//! a mixed-format file (unrotated; Q8 layers stay on the CPU).
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const devstep = @import("devstep.zig");
const verify_dev = @import("verify_dev.zig");
const xcache = @import("xcache.zig");
const bpx = @import("bpx.zig");
const kld = @import("kld.zig");
const Wide = @import("determinism_test.zig").Wide;
const hal = @import("../gpu/hal.zig");

const prompt = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79 };
const toks = [_]u32{ 17, 250, 99, 4, 61 };

test "a round serves resident and cached experts from VRAM for every row, as steps do" {
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    try check(&w.model, "rotated");
}

test "a round on a mixed-format file: unrotated experts, Q8 layers on the CPU" {
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    var l = bpx.Layout.forModel(m);
    const gk = [_]bpx.Kind{ .bp2, .q4, .q8, .bp3, .bp2 };
    const dk = [_]bpx.Kind{ .bp3, .q8, .q4, .bp2, .q4 };
    for (0..l.layers) |li| {
        l.plan.gu[li] = gk[li % 5];
        l.plan.dn[li] = dk[li % 5];
    }
    const bytes = try w.arena.allocator().alignedAlloc(u8, .@"64", l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try bpx.fillPlan(testing.allocator, null, m, null, null, &l.plan, false, &sink, null);
    try bpx.attach(m, bytes);
    try check(m, "mixed");
}

test "a round's rows route the same batched or a row a launch" {
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const m = &w.model;
    const c = &m.cfg;
    const V = c.vocab_size;
    const L = m.layers.len;
    const k = c.top_k;
    const n = toks.len;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    defer devstep.cpu_route = false;
    defer xcache.route_rows_on = null;
    const y = try gpa.alloc(f32, 2 * n * V);
    defer gpa.free(y);
    const tab = try gpa.alloc(f32, 2 * n * (1 + k));
    defer gpa.free(tab);
    const wt = try gpa.alloc(f32, 2 * n * k);
    defer gpa.free(wt);
    // A round moves its state on (the attention mirror's open group), so each setting
    // gets its own device state, both from the same prefill.
    for (0..2) |mode| {
        const dev = try devstep.Dev.init(gpa, gpu, m);
        defer dev.deinit();
        if (dev.xc) |x| x.deinit();
        dev.xc = (try xcache.XCache.init(gpa, gpu, L, c.num_experts, c.hidden_size, c.moe_inter, 0, k, .{})).?;
        for (m.layers, 0..) |*l, li| if (bpx.cacheable(l.moe.bp.?)) try dev.xc.?.makeResident(li, l.moe.bp.?, .experts);
        var st = try model_zig.State.init(gpa, m);
        defer st.deinit();
        st.gpu = gpu;
        _ = try m.prefill(&st, &prompt, false, null);
        try dev.push(&st);
        st.dev = dev;
        xcache.route_rows_on = mode == 1;
        try verify_dev.run(m, &st, dev, &toks, &.{n}, y[mode * n * V ..][0 .. n * V], null);
        try gpu.get(tab[mode * n * (1 + k) ..][0 .. n * (1 + k)], dev.xc.?.table);
        try gpu.get(wt[mode * n * k ..][0 .. n * k], dev.xc.?.wts);
        try verify_dev.keep(m, &st, dev, 0, &toks, n);
        try testing.expect(dev.xc.?.route_rows >= n); // the batched launch, not the fallback
    }
    // each row's y sums its experts with their weights: the same bit for bit
    const a = y[0 .. n * V];
    const b = y[n * V ..][0 .. n * V];
    for (0..n) |r| try testing.expectEqualSlices(u32, @ptrCast(a[r * V ..][0..V]), @ptrCast(b[r * V ..][0..V]));
    // and the launch's own bytes for the last row: the old loop's table holds only it
    const r = n - 1;
    try testing.expectEqualSlices(u32, @ptrCast(tab[0 .. 1 + k]), @ptrCast(tab[n * (1 + k) + r * (1 + k) ..][0 .. 1 + k]));
    try testing.expectEqualSlices(u32, @ptrCast(wt[0..k]), @ptrCast(wt[n * k + r * k ..][0..k]));
    try testing.expect(!gpu.failed);
}

test "mixed with a row-copy R (batch serving): batched hits equal the per-row hits" {
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const m = &w.model;
    const c = &m.cfg;
    const H = c.hidden_size;
    const E = c.num_experts;
    const kk = c.top_k;
    const L = m.layers.len;
    const n = toks.len;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    if (dev.xc) |x| x.deinit();
    dev.xc = (try xcache.XCache.init(gpa, gpu, L, E, H, c.moe_inter, 0, kk, .{})).?;
    for (m.layers, 0..) |*l, li| if (bpx.cacheable(l.moe.bp.?)) try dev.xc.?.makeResident(li, l.moe.bp.?, .experts);
    if (dev.xc.?.rot == null and m.layers[0].moe.bp.?.rot != null) dev.xc.?.rot = try @import("xrot.zig").XRot.init(gpa, gpu, H, c.moe_inter) orelse return error.SkipZigTest;
    try testing.expect(dev.xc.?.canBatchRows(m.layers[0].moe.bp.?.rot != null));
    var st = try model_zig.State.init(gpa, m);
    defer st.deinit();
    st.gpu = gpu;
    _ = try m.prefill(&st, &prompt, false, null);
    try dev.push(&st);
    st.dev = dev;
    try dev.pf.ensure(dev, c, n);
    var rx = try @import("round_x.zig").Scratch.make(struct {
        pub fn alloc(_: @This(), d: *devstep.Dev, floats: usize) !hal.DevPtr {
            return d.gpu.allocFor(.scratch, floats * 4);
        }
    }{}, dev, gpa, H, n);
    defer {
        gpu.freeDev(rx.xq);
        gpu.freeDev(rx.xs);
        gpu.freeDev(rx.tw);
        gpu.freeDev(rx.yk);
        gpu.freeDev(rx.yc);
        if (rx.b_gu != 0) gpu.freeDev(rx.b_gu);
        if (rx.b_aq != 0) gpu.freeDev(rx.b_aq);
        if (rx.b_as != 0) gpu.freeDev(rx.b_as);
        if (rx.b_grp != 0) gpu.freeDev(rx.b_grp);
        gpa.free(rx.host);
    }
    const xr = try gpu.allocFor(.scratch, H * 4);
    defer gpu.freeDev(xr);
    const R = struct {
        b: *devstep.Dev,
        x: *xcache.XCache,
        mo: *const @import("model.zig").Layer,
        H: usize,
        r0: usize,
        xr: hal.DevPtr,
        pub fn row(r: @This(), i: usize) ![2]hal.DevPtr {
            const xrb = r.xr;
            try r.b.gpu.copy(xrb, @import("devstep.zig").Dev.off(r.b.pf.x, (r.r0 + i) * r.H), r.H);
            if (r.mo.moe.bp.?.rot) |rt| {
                try r.x.rot.?.x(xrb, rt.gu_seed);
                r.x.rot_seed = rt.dn_seed;
                return .{ r.x.rot.?.xq, r.x.rot.?.xs };
            }
            return r.x.quantIn(xrb);
        }
        pub fn xIn(r: @This()) hal.DevPtr {
            return @import("devstep.zig").Dev.off(r.b.pf.x, r.r0 * r.H);
        }
    };
    const y = try gpa.alloc(f32, 2 * n * H);
    defer gpa.free(y);
    for (0..2) |mode| {
        // mode 0: batched (what mixed must do), mode 1: reference per-row via hitsRow
        const xs_h = try gpa.alloc(f32, n * H);
        defer gpa.free(xs_h);
        try gpu.get(xs_h, dev.pf.x);
        const mo = &m.layers[0].moe;
        const bp = mo.bp.?;
        var mb = try @import("moe.zig").Batch.init(gpa, c, n);
        defer {
            gpa.free(mb.sgu);
            gpa.free(mb.saq);
            gpa.free(mb.ssum);
            gpa.free(mb.ssc);
            gpa.free(mb.aqx);
            gpa.free(mb.sumx);
            gpa.free(mb.scx);
            gpa.free(mb.slot_y);
            gpa.free(mb.logits);
            gpa.free(mb.sg);
            gpa.free(mb.su);
            gpa.free(mb.scale);
            gpa.free(mb.sel);
            gpa.free(mb.wts);
            gpa.free(mb.order);
            gpa.free(mb.start);
            gpa.free(mb.xs);
            gpa.free(mb.gu);
            gpa.free(mb.act);
            gpa.free(mb.ys);
        }
        try gpu.get(mb.logits[0 .. n * E], dev.pf.logits);
        @import("moe.zig").routeBatch(c, 0, &mb, n);
        dev.xc.?.setLayer(bp);
        const nq = toks.len;
        _ = nq;
        if (mode == 0) {
            _ = try @import("round_x.zig").mixed(dev, dev.xc.?, &rx, c, &st, mo, 0, &mb, n, xs_h, true, false, R{ .b = dev, .x = dev.xc.?, .mo = &m.layers[0], .H = H, .r0 = 0, .xr = xr }, dev.pf.y);
            try gpu.get(y[0 .. n * H], dev.pf.y);
        } else {
            try gpu.segEnd();
            @import("moe.zig").routeBatch(c, 0, &mb, n); // mixed zeroed the hit weights
            for (0..n) |r| {
                const q = try R.row(.{ .b = dev, .x = dev.xc.?, .mo = &m.layers[0], .H = H, .r0 = 0, .xr = xr }, r);
                var es: [xcache.max_hits]u32 = undefined;
                for (mb.sel[r * kk ..][0..kk], 0..) |e, j| es[j] = @intCast(e);
                try dev.xc.?.runLayer(0, es[0..kk], mb.wts[r * kk ..][0..kk], q[0], q[1], devstep.Dev.off(dev.pf.y, r * H));
            }
            try gpu.get(y[n * H ..][0 .. n * H], dev.pf.y);
        }
    }
    try testing.expectEqualSlices(u32, @ptrCast(y[0 .. n * H]), @ptrCast(y[n * H ..][0 .. n * H]));
    try testing.expect(!gpu.failed);
}

fn check(m: *model_zig.Model, name: []const u8) !void {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const c = &m.cfg;
    const V = c.vocab_size;
    const L = m.layers.len;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    defer devstep.cpu_route = false;
    const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
    const want = try gpa.alloc(f32, 3 * toks.len * V);
    defer gpa.free(want);
    const got = want[toks.len * V ..][0 .. toks.len * V];
    const cpu = want[2 * toks.len * V ..]; // the round with the CPU's experts
    // CPU experts; resident layers (routed on the GPU, then on the CPU); two slots
    for (0..4) |pass| {
        if (dev.xc) |x| x.deinit();
        dev.xc = null;
        if (pass > 0) dev.xc = (try xcache.XCache.init(gpa, gpu, L, c.num_experts, c.hidden_size, c.moe_inter, if (pass == 3) 2 * L * sb else 0, c.top_k, .{})).?;
        if (pass == 1 or pass == 2) for (m.layers, 0..) |*l, li| if (bpx.cacheable(l.moe.bp.?)) try dev.xc.?.makeResident(li, l.moe.bp.?, .experts);
        devstep.cpu_route = pass == 2;
        for (0..2) |k| {
            var st = try model_zig.State.init(gpa, m);
            defer st.deinit();
            st.gpu = gpu;
            _ = try m.prefill(&st, &prompt, false, null);
            try dev.push(&st);
            st.dev = dev;
            if (k == 0) {
                for (toks, 0..) |t, i| @memcpy(want[i * V ..][0..V], (try m.step(&st, t, true)).?);
            } else {
                const used0 = if (dev.vf) |v| v.prof.gpu_uses else 0;
                try verify_dev.run(m, &st, dev, &toks, &.{toks.len}, got, null);
                try verify_dev.keep(m, &st, dev, 0, &toks, toks.len);
                const used = dev.vf.?.prof.gpu_uses - used0;
                if (pass == 0) try testing.expectEqual(0, used) else try testing.expect(used > 0);
            }
            try testing.expectEqual(prompt.len + toks.len, st.pos);
            try dev.pull(&st);
        }
        var kl: f64 = 0;
        for (0..toks.len) |i| kl += kld.kl(want[i * V ..][0..V], got[i * V ..][0..V]);
        kl /= toks.len;
        std.debug.print("round vs steps, {s}, pass {d}: mean KL {e:.2}\n", .{ name, pass, kl });
        try testing.expect(kl < 1e-6); // a dropped GPU sum is off by far more
        // the GPU's experts sum as the CPU's: the round is the CPU's bit for bit
        if (pass == 0) @memcpy(cpu, got) else try testing.expectEqualSlices(u32, @ptrCast(cpu), @ptrCast(got));
    }
    try testing.expect(!gpu.failed);
}
