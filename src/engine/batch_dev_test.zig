//! batch_dev.zig on the tiny model: batched streams match each stream decoded alone.
const std = @import("std");
const testing = std.testing;
const gdn_round = @import("gdn_round.zig");
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const devstep = @import("devstep.zig");
const BatchDev = @import("batch_dev.zig").BatchDev;
const State = model_zig.State;
const argmax = @import("../tok/sampler.zig").argmax;
const tiny = @import("testdata.zig");

const prompts = [_][]const u32{ &.{ 11, 22, 33, 44, 55 }, &.{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 }, &.{200}, &.{ 7, 7, 7 } };

/// Each prompt's greedy continuation, decoded alone on Dev.step.
fn alone(gpa: std.mem.Allocator, m: *const model_zig.Model, gpu: *Gpu, dev: *devstep.Dev, p: []const u32, out: []u32) !void {
    var st = try State.init(gpa, m);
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

test "batched device streams decode as each would alone, through joins and solo steps" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var m = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer m.deinit();
    _ = try offload.upload(gpu, &m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, &m);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    const V = m.cfg.vocab_size;
    const T = 12;
    for ([_]bool{ false, true }) |ga| {
        devstep.gpu_attn = ga;
        var want: [prompts.len][T]u32 = undefined;
        for (prompts, &want) |p, *w| try alone(gpa, &m, gpu, dev, p, w);

        var bd = BatchDev.init(gpa, dev, &m);
        bd.margin = 0;
        defer bd.deinit();
        var sts: [prompts.len]State = undefined;
        var next: [prompts.len]u32 = undefined;
        var got: [prompts.len][T]u32 = undefined;
        var done: [prompts.len]usize = @splat(0);
        for (&sts, prompts, &next) |*st, p, *nx| {
            st.* = try State.init(gpa, &m);
            st.gpu = gpu;
            nx.* = argmax((try m.prefill(st, p, true, null)).?);
            try bd.attach(st);
        }
        defer for (&sts) |*st| st.deinit();
        const logits = try gpa.alloc(f32, prompts.len * V);
        defer gpa.free(logits);
        // which streams step together, tick by tick: joins, solos, a pair, all
        const plan = [_][]const usize{ &.{ 0, 1 }, &.{ 0, 1 }, &.{0}, &.{0}, &.{ 0, 1, 2 }, &.{1}, &.{ 2, 3 }, &.{ 0, 1, 2, 3 }, &.{ 0, 1, 2, 3 }, &.{3}, &.{ 1, 3 }, &.{ 0, 2 } };
        var rounds: usize = 0;
        while (rounds < 64) : (rounds += 1) {
            var any = false;
            for (plan) |ids| {
                var list: [prompts.len]*State = undefined;
                var toks: [prompts.len]u32 = undefined;
                var which: [prompts.len]usize = undefined;
                var n: usize = 0;
                for (ids) |i| if (done[i] < T) {
                    got[i][done[i]] = next[i];
                    done[i] += 1;
                    if (done[i] == T) continue;
                    list[n] = &sts[i];
                    toks[n] = next[i];
                    which[n] = i;
                    n += 1;
                };
                if (n == 0) continue;
                any = true;
                if (n == 1) {
                    next[which[0]] = argmax(try bd.single(&m, list[0], toks[0], false));
                } else {
                    try bd.step(&m, list[0..n], toks[0..n], logits);
                    for (which[0..n], 0..) |i, t| next[i] = argmax(logits[t * V ..][0..V]);
                }
            }
            if (!any) break;
        }
        for (&want, &got) |w, g| try testing.expectEqualSlices(u32, &w, &g);
        for (&sts) |*st| try bd.detach(st);
        try testing.expect(bd.steps > 0);
        for (&sts, prompts) |st, p| try testing.expectEqual(p.len + T - 1, st.pos);
    }
    try testing.expect(!gpu.failed);
}

test "batched speculative rounds: drafts kept or cut per stream give each stream's greedy run" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var m = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer m.deinit();
    _ = try offload.upload(gpu, &m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, &m);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    const V = m.cfg.vocab_size;
    const T = 40;
    const P = prompts.len;
    defer gdn_round.snap = null;
    for ([_]bool{ false, true }) |old| for ([_]bool{ false, true }) |ga| {
        gdn_round.snap = old;
        devstep.gpu_attn = ga;
        var want: [P][T + 8]u32 = undefined;
        for (prompts, &want) |p, *w| try alone(gpa, &m, gpu, dev, p, w);
        var bd = BatchDev.init(gpa, dev, &m);
        bd.margin = 0;
        defer bd.deinit();
        var sts: [P]State = undefined;
        var got: [P]std.ArrayList(u32) = @splat(.empty);
        defer for (&got) |*g| g.deinit(gpa);
        for (&sts, prompts, &got) |*st, p, *g| {
            st.* = try State.init(gpa, &m);
            st.gpu = gpu;
            try g.append(gpa, argmax((try m.prefill(st, p, true, null)).?));
            try bd.attach(st);
        }
        defer for (&sts) |*st| st.deinit();
        const logits = try gpa.alloc(f32, 4 * P * V);
        defer gpa.free(logits);
        var tick: usize = 0;
        while (tick < 200) : (tick += 1) {
            // who joins (all, or one alone now and then), with 0..3 drafts, one maybe wrong
            var items: [P]@import("batch_dev.zig").Item = undefined;
            var bufs: [P][4]u32 = undefined;
            var which: [P]usize = undefined;
            var n: usize = 0;
            for (0..P) |i| {
                if (got[i].items.len >= T or (tick % 5 == 4 and i != tick % P)) continue;
                const g = got[i].items.len;
                const k = (tick + i) % 4;
                bufs[i][0] = got[i].items[g - 1];
                for (0..k) |j| bufs[i][1 + j] = if (j == (tick + 2 * i) % 5) (want[i][g + j] + 1) % @as(u32, @intCast(V)) else want[i][g + j];
                const len = if (k > 0 and bd.canDraft(&m, &sts[i], k + 1)) k + 1 else 1;
                items[n] = .{ .st = &sts[i], .tokens = bufs[i][0..len] };
                which[n] = i;
                n += 1;
            }
            if (n == 0) {
                var all = true;
                for (&got) |g| all = all and g.items.len >= T;
                if (all) break else continue;
            }
            var rows: usize = 0;
            if (n == 1 and items[0].tokens.len > 1) {
                const len = items[0].tokens.len;
                try testing.expect(bd.soloReady(&m, items[0].st, len, len));
                try bd.soloRound(&m, items[0].st, items[0].tokens, &.{len}, logits, null);
            } else if (n == 1) {
                @memcpy(logits[0..V], try bd.single(&m, items[0].st, items[0].tokens[0], false));
            } else try bd.round(&m, items[0..n], logits, null);
            for (items[0..n], which[0..n]) |it, i| {
                const len = it.tokens.len;
                var pos: usize = 0;
                const next = while (true) : (pos += 1) {
                    const chosen = argmax(logits[(rows + pos) * V ..][0..V]);
                    if (pos + 1 >= len or chosen != it.tokens[pos + 1]) break chosen;
                };
                rows += len;
                try got[i].appendSlice(gpa, it.tokens[1 .. pos + 1]);
                try got[i].append(gpa, next);
                if (len > 1) {
                    if (n == 1) try bd.soloKeep(&m, it.st, 0, it.tokens, pos + 1) else try bd.keep(&m, it.st, it.tokens, pos + 1);
                }
                try testing.expectEqual(prompts[i].len + got[i].items.len - 1, it.st.pos);
            }
        }
        for (&want, &got) |w, g| try testing.expectEqualSlices(u32, w[0..g.items.len], g.items);
        for (&got) |g| try testing.expect(g.items.len >= T);
        for (&sts) |*st| try bd.detach(st);
        try testing.expect(bd.steps > 0);
    };
    try testing.expect(!gpu.failed);
}

const N = 24;

/// Each stream's logits for a fixed run of tokens (teacher-forced): alone on Dev.step, or
/// all together through batch_dev. out: [stream][N][vocab].
fn forced(gpa: std.mem.Allocator, m: *const model_zig.Model, gpu: *Gpu, dev: *devstep.Dev, bd: ?*BatchDev, toks: []const [N]u32, out: []f32) !void {
    const V = m.cfg.vocab_size;
    const P = prompts.len;
    var sts: [P]State = undefined;
    for (&sts, prompts) |*st, p| {
        st.* = try State.init(gpa, m);
        st.gpu = gpu;
        _ = try m.prefill(st, p, false, null);
        if (bd) |b| try b.attach(st);
    }
    defer for (&sts) |*st| {
        if (bd) |b| b.detach(st) catch {};
        st.deinit();
    };
    var lg: [P * 320]f32 = undefined;
    var list: [P]*State = undefined;
    for (&list, &sts) |*l, *st| l.* = st;
    for (0..N) |t| {
        var next: [P]u32 = undefined;
        for (&next, toks) |*x, r| x.* = r[t];
        if (bd) |b| {
            try b.step(m, &list, &next, &lg);
        } else for (&sts, 0..) |*st, i| {
            try dev.push(st);
            @memcpy(lg[i * V ..][0..V], (try dev.step(m, st, next[i], true, null)).?);
            try dev.pull(st);
        }
        for (0..P) |i| @memcpy(out[(i * N + t) * V ..][0..V], lg[i * V ..][0..V]);
    }
}

/// Mean KL of b against a over every position.
fn meanKl(a: []const f32, b: []const f32, V: usize) f64 {
    const kld = @import("kld.zig");
    var s: f64 = 0;
    for (0..a.len / V) |i| s += kld.kl(a[i * V ..][0..V], b[i * V ..][0..V]);
    return s / @as(f64, @floatFromInt(a.len / V));
}

test "batched streams run resident layers and cached experts on the GPU, as one stream does" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: @import("determinism_test.zig").Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    const xcache = @import("xcache.zig");
    const c = &m.cfg;
    const V = c.vocab_size;
    var toks: [prompts.len][N]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(7);
    for (&toks) |*r| for (r) |*x| {
        x.* = prng.random().uintLessThan(u32, @intCast(V));
    };
    const a = try gpa.alloc(f32, 3 * prompts.len * N * V);
    defer gpa.free(a);
    const one = a[0 .. prompts.len * N * V];
    const all = a[prompts.len * N * V ..][0 .. prompts.len * N * V];
    const cpu = a[2 * prompts.len * N * V ..]; // batched with the CPU's experts
    // with the CPU's experts, then every layer resident (routed on the GPU, then the CPU)
    if (dev.xc) |x| x.deinit();
    dev.xc = null;
    var kls: [3]f64 = undefined;
    defer devstep.cpu_route = false;
    for (0..3) |pass| {
        if (pass == 1) {
            dev.xc = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{})).?;
            for (m.layers, 0..) |*l, li| try dev.xc.?.makeResident(li, l.moe.bp.?, .experts);
        }
        devstep.cpu_route = pass == 2;
        try forced(gpa, m, gpu, dev, null, &toks, one);
        var bd = BatchDev.init(gpa, dev, m);
        bd.margin = 0;
        defer bd.deinit();
        try forced(gpa, m, gpu, dev, &bd, &toks, all);
        kls[pass] = meanKl(one, all, V);
        // the GPU's experts sum as the CPU's: no bit moves
        if (pass == 0) @memcpy(cpu, all) else try testing.expectEqualSlices(u32, @ptrCast(cpu), @ptrCast(all));
    }
    // the batched GEMMs round unlike the int8 matvecs (as speculative rounds do): close,
    // not bit for bit; the experts add no gap of their own
    std.debug.print("batched vs alone, mean KL: CPU experts {e:.2}, resident {e:.2}, resident routed on the CPU {e:.2}\n", .{ kls[0], kls[1], kls[2] });
    for (kls) |k| try testing.expect(k < 1e-4);
    // a cache of two slots a layer: hits served on the GPU, misses filling it
    dev.xc.?.deinit();
    const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
    dev.xc = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 2 * m.layers.len * sb, c.top_k, .{})).?;
    var bd = BatchDev.init(gpa, dev, m);
    bd.margin = 0;
    defer bd.deinit();
    try forced(gpa, m, gpu, dev, &bd, &toks, all);
    try testing.expect(dev.xc.?.s.hits > 0 and dev.xc.?.s.fills > 0);
    try testing.expectEqualSlices(u32, @ptrCast(cpu), @ptrCast(all));
    try testing.expect(!gpu.failed);
}

test "batched streams on a mixed-format file: each layer's zero point, Q8 layers not cached" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: @import("determinism_test.zig").Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    const bpx = @import("bpx.zig");
    var l = bpx.Layout.forModel(m);
    const gk = [_]bpx.Kind{ .bp2, .q4, .q8, .bp3, .bp2 };
    const dk = [_]bpx.Kind{ .bp3, .q8, .q4, .bp2, .q4 };
    for (0..l.layers) |li| {
        l.plan.gu[li] = gk[li % 5];
        l.plan.dn[li] = dk[li % 5];
    }
    const bytes = try w.arena.allocator().alignedAlloc(u8, .@"64", l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try bpx.fillPlan(gpa, null, m, null, null, &l.plan, false, &sink, null);
    try bpx.attach(m, bytes);
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    const xcache = @import("xcache.zig");
    const c = &m.cfg;
    const V = c.vocab_size;
    var toks: [prompts.len][N]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(7);
    for (&toks) |*r| for (r) |*x| {
        x.* = prng.random().uintLessThan(u32, @intCast(V));
    };
    const a = try gpa.alloc(f32, 2 * prompts.len * N * V);
    defer gpa.free(a);
    const one = a[0 .. prompts.len * N * V];
    const all = a[prompts.len * N * V ..];
    if (dev.xc) |x| x.deinit();
    dev.xc = null;
    try forced(gpa, m, gpu, dev, null, &toks, one); // the CPU's experts, alone
    // every expert cached, then the cacheable layers resident; a step alone first leaves
    // the last layer's zero points behind
    const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
    for (0..2) |pass| {
        dev.xc = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, if (pass == 0) 8 * m.layers.len * sb else 0, c.top_k, .{})).?;
        defer {
            dev.xc.?.deinit();
            dev.xc = null;
        }
        if (pass == 1) for (m.layers, 0..) |*ly, li| if (bpx.cacheable(ly.moe.bp.?)) try dev.xc.?.makeResident(li, ly.moe.bp.?, .experts);
        for (0..2) |_| try forced(gpa, m, gpu, dev, null, &toks, all); // warm the cache
        var bd = BatchDev.init(gpa, dev, m);
        bd.margin = 0;
        defer bd.deinit();
        try forced(gpa, m, gpu, dev, &bd, &toks, all);
        const kl = meanKl(one, all, V);
        std.debug.print("mixed formats batched, {s}: mean KL vs the CPU's experts alone {e:.2}\n", .{ if (pass == 0) "cached" else "resident", kl });
        try testing.expect(kl < 1e-3); // a wrong zero point is off by far more
        if (pass == 0) try testing.expect(dev.xc.?.s.hits > 0);
    }
    try testing.expect(!gpu.failed);
}

test "per-stream mirrors share the plan's budget; a stream without room takes the CPU core" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var m = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer m.deinit();
    _ = try offload.upload(gpu, &m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, &m);
    defer dev.deinit();
    const attn_dev = @import("attn_dev.zig");
    defer {
        devstep.gpu_attn = false;
        attn_dev.min_room = 1024;
        attn_dev.max_cap = std.math.maxInt(usize);
    }
    devstep.gpu_attn = true;
    attn_dev.min_room = 64;
    attn_dev.max_cap = 160; // about one stream's mirror
    var want: [prompts.len][24]u32 = undefined;
    for (prompts, &want) |p, *o| try alone(gpa, &m, gpu, dev, p, o);
    var bd = BatchDev.init(gpa, dev, &m);
    bd.margin = 0;
    defer bd.deinit();
    var sts: [prompts.len]State = undefined;
    var next: [prompts.len]u32 = undefined;
    for (&sts, prompts, &next) |*st, p, *nx| {
        st.* = try State.init(gpa, &m);
        st.gpu = gpu;
        nx.* = argmax((try m.prefill(st, p, true, null)).?);
        try bd.attach(st);
    }
    defer for (&sts) |*st| st.deinit();
    var list: [prompts.len]*State = undefined;
    for (&list, &sts) |*l, *st| l.* = st;
    const V = m.cfg.vocab_size;
    var logits: [prompts.len * 320]f32 = undefined;
    var got: [prompts.len][24]u32 = undefined;
    var total: usize = 0;
    for (0..24) |t| {
        for (&got, next) |*g, nx| g[t] = nx;
        try bd.step(&m, &list, &next, &logits);
        for (&next, 0..) |*nx, i| nx.* = argmax(logits[i * V ..][0..V]);
        var held: usize = 0;
        for (bd.slots.items) |s| if (s.ad) |a| {
            held += a.bytes();
            if (total == 0) total = 160 * a.m.tokBytes() * 2; // two attention layers
        };
        try testing.expect(held <= total);
    }
    for (&want, &got) |a, b| try testing.expectEqualSlices(u32, &a, &b);
    try testing.expect(bd.mirror_rows > 0 and bd.cpu_rows > 0);
    for (&sts) |*st| try bd.detach(st);
}

test "vram pressure: an injected GPU fault retires the device path and the host continues correctly" {
    const gpa = testing.allocator;
    const hal = @import("../gpu/hal.zig");
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var m = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer m.deinit();
    _ = try offload.upload(gpu, &m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, &m);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = false;
    const V = m.cfg.vocab_size;
    const T = 16;
    // solo reference (host path: st.gpu set but no dev, greedy)
    var want: [2][T]u32 = undefined;
    for (prompts[0..2], &want) |p, *o| {
        var st = try State.init(gpa, &m);
        defer st.deinit();
        st.gpu = gpu;
        var tok = argmax((try m.prefill(&st, p, true, null)).?);
        for (o) |*x| {
            x.* = tok;
            tok = argmax((try m.step(&st, tok, true)).?);
        }
    }
    var bd = BatchDev.init(gpa, dev, &m);
    bd.margin = 0;
    defer bd.deinit();
    var sts: [2]State = undefined;
    var next: [2]u32 = undefined;
    for (&sts, prompts[0..2], &next) |*st, p, *nx| {
        st.* = try State.init(gpa, &m);
        st.gpu = gpu;
        nx.* = argmax((try m.prefill(st, p, true, null)).?);
        try bd.attach(st);
    }
    defer for (&sts) |*st| st.deinit();
    var list: [2]*State = .{ &sts[0], &sts[1] };
    var logits: [2 * 320]f32 = undefined;
    var got: [2][T]u32 = undefined;
    // a few clean batched steps, then the fault
    for (0..4) |t| {
        for (&got, next) |*g, nx| g[t] = nx;
        try bd.step(&m, &list, &next, &logits);
        for (&next, 0..) |*nx, i| nx.* = argmax(logits[i * V ..][0..V]);
    }
    hal.fail_ops = 0;
    for (0..T - 4) |j| {
        const t = j + 4;
        for (&got, next) |*g, nx| g[t] = nx;
        const snap_mod = @import("snapshot.zig");
        // serve's round-start snapshot: the host retry rewinds here. Land the
        // slot GDN first (serve's saveHost does), or the snapshot is stale.
        var snaps: [2]snap_mod.Snapshot = undefined;
        for (&sts, &snaps) |*st, *sn| {
            try bd.landGdn(st);
            sn.* = try snap_mod.Snapshot.init(gpa, st);
            try sn.save(st);
        }
        hal.fail_ops = 1; // armed only for the round (the snapshot's copies are clean)
        bd.step(&m, &list, &next, &logits) catch |e| {
            // recover exactly as serve does: latch, retire, rewind, host step.
            // serve detaches before the snapshot's restore would read stale host
            // GDN: detach pulls the slot state to the host, then restore rewinds KV.
            try testing.expect(e == error.GpuSyncFailed or e == error.GpuTransferFailed);
            gpu.fail(e);
            // pull each slot's GDN back to the host (the round may have advanced it
            // halfway: the snapshot then rewinds to the round start)
            for (&sts) |*st| bd.detach(st) catch {};
            bd.retireAll();
            for (&sts, &snaps) |*st, *sn| try sn.restore(st);
            for (&snaps) |*sn| sn.deinit();
            // host continuation from the rewound states via m.step (st.dev is set:
            // m.step would take the device path, so step the host trunk directly)
            for (&sts, &got) |*st, *g| {
                var tok = g[t];
                const saved_dev = st.dev;
                st.dev = null;
                defer st.dev = saved_dev;
                for (t..T) |k| {
                    g[k] = tok;
                    tok = argmax((try m.step(st, tok, true)).?);
                }
            }
            break;
        };
        for (&snaps) |*sn| sn.deinit();
        for (&next, 0..) |*nx, i| nx.* = argmax(logits[i * V ..][0..V]);
    }
    hal.fail_ops = 0;
    defer hal.resetForTest();
    for (&want, &got) |w, g| try testing.expectEqualSlices(u32, &w, &g);
    try testing.expect(gpu.failed);
}
