//! Speculative rounds on the GPU-resident trunk (verify_dev.zig), on the tiny model.
const std = @import("std");
const KvCodec = @import("state.zig").KvCodec;
const testing = std.testing;
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const devstep = @import("devstep.zig");
const verify_dev = @import("verify_dev.zig");
const gdn_round = @import("gdn_round.zig");
const session_zig = @import("session.zig");
const Session = session_zig.Session;
const tiny = @import("testdata.zig");
const pc = @import("../sys/pc.zig");
const env_unset = struct {
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
}.unsetenv;
fn saveEvict() ?[*:0]const u8 {
    return std.c.getenv("ZINC_SPEC_EVICT");
}
fn restoreEvict(saved: ?[*:0]const u8) void {
    if (saved) |v| _ = pc.setenv("ZINC_SPEC_EVICT", v, 1) else _ = env_unset("ZINC_SPEC_EVICT");
}

const Rig = struct {
    gpu: *Gpu,
    ckpt: model_zig.Checkpoint,
    model: model_zig.Model,

    fn init(r: *Rig, gpa: std.mem.Allocator) !void {
        r.gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
        errdefer r.gpu.deinit();
        r.ckpt = model_zig.Checkpoint.init(gpa);
        errdefer r.ckpt.deinit();
        try r.ckpt.addSafetensors(tiny.model);
        r.model = try model_zig.Model.init(gpa, &r.ckpt, tiny.config);
        errdefer r.model.deinit();
        // (a failed test that leaks hangs the test runner printing the leaks)
        _ = offload.upload(r.gpu, &r.model, .{ .reserve = 0 }) catch return error.SkipZigTest;
    }

    fn deinit(r: *Rig) void {
        r.model.deinit();
        r.ckpt.deinit();
        r.gpu.deinit();
    }

    fn session(r: *Rig, gpa: std.mem.Allocator, dev: *devstep.Dev) !Session {
        var s = try Session.init(gpa, &r.model, null);
        s.st.gpu = r.gpu;
        s.st.dev = dev;
        s.st.trunk = dev;
        return s;
    }
};

test "speculative rounds on the device trunk give plain device decoding's tokens" {
    const saved = saveEvict();
    defer restoreEvict(saved);
    _ = pc.setenv("ZINC_SPEC_EVICT", "0", 1); // these pin fixed depths' shapes; pricing is covered in spec_sel_test
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    var mtp: session_zig.TinyMtp = undefined;
    try mtp.init(gpa, &rig.model);
    defer mtp.deinit(gpa);

    const prompts = [_][]const u32{ &.{ 11, 22, 33, 44, 55 }, &.{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 }, &.{200} };
    defer gdn_round.snap = null;
    for ([_]bool{ false, true }) |old| for ([_]bool{ false, true }) |ga| {
        gdn_round.snap = old;
        devstep.gpu_attn = ga;
        for (prompts) |prompt| {
            var plain = try rig.session(gpa, dev);
            defer plain.deinit();
            const free_run = try plain.generate(gpa, prompt, 20, null, .{});
            defer gpa.free(free_run);
            try testing.expect(free_run.len >= 4);
            for ([_]?u32{ null, free_run[2] }) |stop| {
                for ([_]usize{ 2, 3, 20 }) |max_tokens| {
                    const want = try plain.generate(gpa, prompt, max_tokens, stop, .{});
                    defer gpa.free(want);
                    for (1..5) |depth| {
                        for ([_]bool{ false, true }) |oracle| {
                            var o: session_zig.OracleMtp = .{ .inner = mtp.drafter.drafter(), .continuation = free_run, .prompt_len = prompt.len, .vocab = @intCast(rig.model.cfg.vocab_size) };
                            var s = try rig.session(gpa, dev);
                            defer s.deinit();
                            s.st.prefill_chunk = 5;
                            var profile: model_zig.DecodeProfile = .{};
                            s.decode_profile = &profile;
                            s.speculative = .{ .drafter = if (oracle) o.drafter() else mtp.drafter.drafter(), .max_draft = depth };
                            const got = try s.generate(gpa, prompt, max_tokens, stop, .{});
                            defer gpa.free(got);
                            try testing.expectEqualSlices(u32, want, got);
                            try testing.expectEqualSlices(u32, plain.history.items, s.history.items);
                            try testing.expectEqual(plain.st.pos, s.st.pos);
                            try testing.expectEqual(plain.truncated, s.truncated);
                            try testing.expectEqual(s.history.items.len - 1, mtp.head.state.pos);
                            const stats = s.spec_stats;
                            try testing.expectEqual(stats.rounds, stats.draft.rounds + stats.no_draft.rounds);
                            try testing.expectEqual(stats.rounds, profile.device_calls);
                            try testing.expectEqual(0, profile.host_calls);
                            try testing.expectEqual(0, stats.save_bytes);
                            if (oracle and max_tokens == 20 and stop == null) {
                                try testing.expect(stats.accepted > 0 and stats.accepted < stats.drafted);
                                try testing.expect(profile.device_save_bytes > 0);
                                try testing.expectEqual(old, profile.device_restore_bytes > 0); // no copies without ZINC_GDN_SNAP
                            }
                        }
                    }
                }
            }
        }
    };
    try testing.expect(dev.vf != null); // rounds ran on the device
    try testing.expect(!rig.gpu.failed);
}

test "a cut-back round, or a tree's kept branch, leaves the state of a round of only the kept tokens" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    const m = &rig.model;
    const gsz = m.cfg.idx_group;
    const toks = [_]u32{ 17, 250, 99, 4 };
    const alt = [_]u32{ 17, 201, 202 }; // a second branch from the same root
    // start positions on every offset in an index group, so cuts straddle a group's close;
    // a chain, and a two-branch tree keeping either branch (modes 1, 2). A tree's PLE step
    // runs on the host, a chain's on the device where it can: the last bits differ, so the
    // trees are held to a chain with the host step, and mode 3 is that chain cut back
    const round_dev = @import("round_dev.zig");
    const ple_was = round_dev.ple_gpu;
    defer round_dev.ple_gpu = ple_was;
    defer gdn_round.snap = null;
    for ([_]bool{ false, true }) |old| for (0..gsz) |o| for (0..4) |mode| for ([_]KvCodec{ .bf16, .nvfp4 }) |codec| {
        gdn_round.snap = old;
        round_dev.ple_gpu = if (mode == 0) ple_was else false;
        for ([_]usize{ 1, 2, 3 }) |kept| {
            var devs: [2]*devstep.Dev = undefined;
            var sts: [2]model_zig.State = undefined;
            for (&devs, &sts) |*d, *st| {
                d.* = try devstep.Dev.init(gpa, rig.gpu, m);
                st.* = try model_zig.State.init(gpa, m);
                st.kv_codec = codec;
                st.gpu = rig.gpu;
                st.trunk = d.*;
                st.prefill_chunk = 4;
                var prompt: [12]u32 = undefined;
                for (&prompt, 0..) |*t, i| t.* = @intCast(31 + 7 * i);
                _ = try m.prefill(st, prompt[0 .. 8 + o], false, null);
                try d.*.push(st);
                st.dev = d.*;
                _ = try m.step(st, 5, false); // builds the attention mirror
            }
            defer for (&devs, &sts) |d, *st| {
                st.deinit();
                d.deinit();
            };
            const V = m.cfg.vocab_size;
            const W = sts[0].streams.len;
            var logits: [6 * 320]f32 = undefined;
            const rows = try gpa.alloc(f32, 6 * W);
            defer gpa.free(rows);
            // a: three tokens (or two branches of three), cut to `kept`; b: only the kept ones
            const nodes = toks[0..3].* ++ alt;
            const path: []const u32 = if (mode == 2) &alt else toks[0..3];
            if (mode == 0 or mode == 3) {
                try verify_dev.run(m, &sts[0], devs[0], toks[0..3], &.{3}, logits[0 .. 3 * V], rows);
            } else try verify_dev.run(m, &sts[0], devs[0], &nodes, &.{ 3, 3 }, logits[0 .. 6 * V], rows);
            try verify_dev.keep(m, &sts[0], devs[0], if (mode == 2) 1 else 0, path, kept);
            if (mode == 2) @memcpy(rows[0 .. 3 * W], rows[3 * W ..][0 .. 3 * W]);
            try verify_dev.run(m, &sts[1], devs[1], path[0..kept], &.{kept}, logits[0 .. kept * V], null);
            try verify_dev.keep(m, &sts[1], devs[1], 0, path[0..kept], kept);
            const exact = kept > 1; // one token takes the matvec, not the batched multiply
            try expectSameState(&sts[0], &sts[1], devs, exact);
            try expectMirror(&sts[0], devs[0]);
            // and both step on alike
            devs[0].want_streams = true;
            const la = try gpa.dupe(f32, (try m.step(&sts[0], 9, true)).?);
            defer gpa.free(la);
            const lb = (try m.step(&sts[1], 9, true)).?;
            for (la, lb) |x, y| try testing.expectApproxEqAbs(x, y, if (exact) 0 else 1e-4 * (1 + @abs(x)));
            // the streams an MTP head reads are a host step's: each round row, then the step's
            var cpu: [2]model_zig.State = undefined;
            for (&cpu) |*c| {
                c.* = try model_zig.State.init(gpa, m);
                c.kv_codec = codec;
                for (0..8 + o) |t| _ = try m.step(c, @intCast(31 + 7 * t), false);
                _ = try m.step(c, 5, false);
            }
            defer for (&cpu) |*c| c.deinit();
            for (path, 0..) |t, i| {
                _ = try m.step(&cpu[0], t, false);
                try near(cpu[0].streams, rows[i * W ..][0..W], false);
            }
            for (path[0..kept]) |t| _ = try m.step(&cpu[1], t, false);
            _ = try m.step(&cpu[1], 9, false);
            try near(cpu[1].streams, sts[0].streams, false);
        }
    };
    try testing.expect(!rig.gpu.failed);
}

/// Host KV, index groups, PLE and the device GDN state of a and b agree.
fn expectSameState(a: *model_zig.State, b: *model_zig.State, devs: [2]*devstep.Dev, exact: bool) !void {
    try testing.expectEqual(a.pos, b.pos);
    for (a.layers, b.layers, devs[0].gdn, devs[1].gdn) |*la, *lb, ga, gb| {
        if (la.attn) |*x| {
            const y = &lb.attn.?;
            for ([_]*const @TypeOf(x.k){ &x.k, &x.v, &x.k4, &x.v4, &x.groups }, [_]*const @TypeOf(x.k){ &y.k, &y.v, &y.k4, &y.v4, &y.groups }) |r, s| {
                try testing.expectEqual(r.len, s.len);
                for (0..r.len) |t| if (exact) try testing.expectEqualSlices(u8, r.row(t), s.row(t));
            }
            try testing.expectEqual(x.tail_n, y.tail_n);
            if (x.tail_n > 0) try testing.expectEqualSlices(i64, &x.tail_pos3, &y.tail_pos3);
            try near(x.tail, y.tail, exact);
        }
        if (la.ple) |*x| {
            const y = &lb.ple.?;
            try testing.expectEqualSlices(u32, x.hist, y.hist);
            try testing.expectEqual(x.next, y.next);
            try near(x.ring, y.ring, exact);
        }
        if (ga) |x| {
            const g = la.gdn.?;
            const sa = try testing.allocator.alloc(f32, 2 * (g.s.len + g.hist.len));
            defer testing.allocator.free(sa);
            const n = g.s.len + g.hist.len;
            try devs[0].gpu.get(sa[0..g.s.len], x.s);
            try devs[0].gpu.get(sa[g.s.len..n], x.hist);
            try devs[1].gpu.get(sa[n..][0..g.s.len], gb.?.s);
            try devs[1].gpu.get(sa[n + g.s.len ..], gb.?.hist);
            try near(sa[0..n], sa[n..], exact);
        }
    }
}

fn near(x: []const f32, y: []const f32, exact: bool) !void {
    if (exact) return testing.expectEqualSlices(u32, @ptrCast(x), @ptrCast(y));
    for (x, y) |p, q| try testing.expectApproxEqAbs(p, q, 2e-3 * (1 + @abs(p)));
}

/// The attention mirror holds the host's rows, groups and open group.
fn expectMirror(st: *const model_zig.State, d: *devstep.Dev) !void {
    const a = d.ad.?;
    try testing.expect(!a.stale and a.pos == st.pos);
    var buf: [4096]u8 align(4) = undefined;
    for (st.layers, a.layers) |*ls, l| if (l) |x| {
        const as = &ls.attn.?;
        const nv4 = st.kv_codec == .nvfp4;
        for ([_]*const @TypeOf(as.k){ if (nv4) &as.k4 else &as.k, if (nv4) &as.v4 else &as.v, &as.groups }, [_]hal.DevPtr{ x.k, x.v, x.g }) |r, p| {
            for (0..r.len) |t| {
                const got = buf[0..r.row_bytes];
                try hal.Backend.download(got, p + t * r.row_bytes, d.gpu.stream);
                try hal.Backend.syncStream(d.gpu.stream);
                try testing.expectEqualSlices(u8, r.row(t), got);
            }
        }
        const tail = std.mem.bytesAsSlice(f32, buf[0 .. as.tail.len * 4]);
        try hal.Backend.download(buf[0 .. as.tail.len * 4], x.tail, d.gpu.stream);
        try hal.Backend.syncStream(d.gpu.stream);
        for (as.tail, tail) |p, q| try testing.expectEqual(p, q);
    };
}

test "the MTP head's runner-up as a second branch: two-branch rounds, plain decoding's tokens" {
    const saved = saveEvict();
    defer restoreEvict(saved);
    _ = pc.setenv("ZINC_SPEC_EVICT", "0", 1);
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    var mtp: session_zig.TinyMtp = undefined;
    try mtp.init(gpa, &rig.model);
    defer mtp.deinit(gpa);
    mtp.head.useGpu(rig.gpu);
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var plain = try rig.session(gpa, dev);
    defer plain.deinit();
    const cont = try plain.generate(gpa, &prompt, 24, null, .{});
    defer gpa.free(cont);
    for ([_]usize{ 1, 3 }) |len| for ([_]bool{ false, true }) |adapt| {
        mtp.drafter.sib_len = len;
        var s = try rig.session(gpa, dev);
        defer s.deinit();
        s.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = 3, .alt = mtp.drafter.sibling(), .adapt = adapt };
        const got = try s.generate(gpa, &prompt, 24, null, .{});
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, cont, got);
        if (!adapt) {
            if (dev.ad == null or dev.ad_failed) return error.SkipZigTest; // no mirror: chains only
            try testing.expect(s.spec_stats.tree_rounds > 0);
        }
    };
    mtp.drafter.sib_len = 0;
}

test "speculative turns replay the device step's graphs rather than record them again" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    var mtp: session_zig.TinyMtp = undefined;
    try mtp.init(gpa, &rig.model);
    defer mtp.deinit(gpa);
    mtp.head.useGpu(rig.gpu); // as gen and serve run it
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var plain = try rig.session(gpa, dev);
    defer plain.deinit();
    const cont = try plain.generate(gpa, &prompt, 24, null, .{});
    defer gpa.free(cont);
    var o: session_zig.OracleMtp = .{ .inner = mtp.drafter.drafter(), .continuation = cont, .prompt_len = prompt.len, .vocab = @intCast(rig.model.cfg.vocab_size) };
    var growth: [3]u64 = undefined;
    for (&growth) |*g| { // the same turn again
        const rr = rig.gpu.rerecords;
        o.round = 0;
        var s = try rig.session(gpa, dev);
        defer s.deinit();
        s.speculative = .{ .drafter = o.drafter(), .max_draft = 2 };
        gpa.free(try s.generate(gpa, &prompt, 24, null, .{}));
        g.* = rig.gpu.rerecords - rr;
    }
    // a gate that pauses drafting (the prose fallback): device steps between batched
    // rounds, the same tokens, and the steps' graphs replay
    var gated: [3]u64 = undefined;
    for (&gated) |*gr| {
        const rr = rig.gpu.rerecords;
        const rp = rig.gpu.replays;
        var g = try rig.session(gpa, dev);
        defer g.deinit();
        g.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = 2, .min_accept = 0.99, .pause = 3 };
        const got = try g.generate(gpa, &prompt, 24, null, .{});
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, cont, got);
        try testing.expect(g.spec_stats.drafted > 0 and g.spec_stats.drafted < g.spec_stats.rounds); // paused rounds draft nothing
        if (rig.gpu.graphs_on) try testing.expect(rig.gpu.replays > rp);
        gr.* = rig.gpu.rerecords - rr;
    }
    // an adaptive depth (spec.Depth): the same tokens whatever depths it picks
    for ([_]bool{ true, false }) |oracle| {
        o.round = 0;
        var a = try rig.session(gpa, dev);
        defer a.deinit();
        a.speculative = .{ .drafter = if (oracle) o.drafter() else mtp.drafter.drafter(), .max_draft = 4, .adapt = true };
        const got = try a.generate(gpa, &prompt, 24, null, .{});
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, cont, got);
        try testing.expect(a.spec_stats.drafted > 0 and a.spec_depth.rounds > 0);
    }
    std.debug.print("gated turns, graph re-records: {any}\n", .{gated});
    if (rig.gpu.graphs_on) try testing.expect(gated[2] <= 2);
    std.debug.print("speculative turns, graph re-records: {any}\n", .{growth});
    if (rig.gpu.graphs_on) try testing.expect(growth[2] <= 2);
    try testing.expect(!rig.gpu.failed);
}

test "launches and round trips: a round against a device step" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var plain = try rig.session(gpa, dev);
    defer plain.deinit();
    const cont = try plain.generate(gpa, &prompt, 40, null, .{});
    defer gpa.free(cont);
    const g = rig.gpu;
    var l0 = g.launches;
    var t0 = g.trips;
    gpa.free(try plain.generate(gpa, &prompt, 40, null, .{}));
    const sl = (g.launches - l0) / 40;
    const strips = (g.trips - t0) / 40;
    var mtp: session_zig.TinyMtp = undefined;
    try mtp.init(gpa, &rig.model);
    defer mtp.deinit(gpa);
    mtp.head.useGpu(rig.gpu);
    var o: session_zig.OracleMtp = .{ .inner = mtp.drafter.drafter(), .continuation = cont, .prompt_len = prompt.len, .vocab = @intCast(rig.model.cfg.vocab_size) };
    for (0..2) |_| { // the second turn replays what the first recorded
        var s = try rig.session(gpa, dev);
        defer s.deinit();
        s.speculative = .{ .drafter = o.drafter(), .max_draft = 2 };
        o.round = 0;
        l0 = g.launches;
        t0 = g.trips;
        const r0 = g.replays;
        const rr = g.rerecords;
        const got = try s.generate(gpa, &prompt, 40, null, .{});
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, cont, got);
        const r = s.spec_stats.rounds;
        const hd = s.spec_stats.head_trips;
        std.debug.print("tiny, a round of up to 3 tokens: {d} launches, {d} trips ({d} the MTP head's; {d} replays, {d} re-records over {d} rounds); a device step: {d} launches, {d} trips\n", .{ (g.launches - l0) / r, (g.trips - t0) / r, hd / r, g.replays - r0, g.rerecords - rr, r, sl, strips });
    }
}

test "the MTP head on its own device step: after truncations, a straight-fed head's drafts" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    defer devstep.gpu_attn = false;
    for ([_]bool{ false, true }) |ga| {
        devstep.gpu_attn = ga;
        var heads: [2]session_zig.TinyMtp = undefined;
        try heads[0].init(gpa, &rig.model);
        defer heads[0].deinit(gpa);
        try heads[1].init(gpa, &rig.model);
        defer heads[1].deinit(gpa);
        for (&heads) |*h| {
            h.head.useGpu(rig.gpu);
            // another process holding the VRAM leaves the head on the host: nothing to test
            if (h.head.dev == null) return error.SkipZigTest;
        }
        const ds = [2]@import("spec.zig").Drafter{ heads[0].drafter.drafter(), heads[1].drafter.drafter() };
        var st = try model_zig.State.init(gpa, &rig.model);
        defer st.deinit();
        const W = st.streams.len;
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(gpa);
        var rows: std.ArrayList(f32) = .empty; // every consumed position's streams
        defer rows.deinit(gpa);
        for (ds) |d| d.prompt.?(d.ctx, &.{}, false);
        // head 0: rounds of 1..3 tokens, each after a proposal of 3 (chained, then cut)
        var last: u32 = 3;
        for (0..24) |i| {
            try history.append(gpa, last);
            var out: [3]u32 = undefined;
            const want: usize = if (i == 0) 0 else 3; // nothing seen yet in round 0
            try testing.expectEqual(want, ds[0].propose(ds[0].ctx, history.items, &out));
            _ = history.pop();
            const n = 1 + i % 3;
            var toks: [3]u32 = undefined;
            toks[0] = last;
            for (1..n) |j| toks[j] = @intCast((i * 13 + 5 * j) % 320);
            for (toks[0..n]) |x| {
                _ = try rig.model.step(&st, x, false);
                try rows.appendSlice(gpa, st.streams);
            }
            ds[0].accept.?(ds[0].ctx, toks[0..n], rows.items[rows.items.len - n * W ..]);
            try history.appendSlice(gpa, toks[0..n]);
            last = @intCast((i * 29 + 7) % 320);
        }
        // head 1: the same positions one at a time, never drafting
        for (history.items, 0..) |x, t| ds[1].accept.?(ds[1].ctx, &.{x}, rows.items[t * W ..][0..W]);
        try history.append(gpa, last);
        var out: [2][3]u32 = undefined;
        for (ds, &out) |d, *o| try testing.expectEqual(@as(usize, 3), d.propose(d.ctx, history.items, o));
        try testing.expectEqualSlices(u32, &out[1], &out[0]);
        try testing.expectEqualSlices(f32, heads[1].head.state.logits, heads[0].head.state.logits);
    }
    try testing.expect(!rig.gpu.failed);
}

test "indexed lookup gives plain greedy tokens on the device trunk" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    defer devstep.gpu_attn = false;

    // The tiny checkpoint continues this run with token 305, giving lookup
    // a matching suffix and a correct draft from the first round.
    const prompt: [60]u32 = @splat(305);
    for ([_]bool{ false, true }) |gpu_attn| {
        devstep.gpu_attn = gpu_attn;
        const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
        defer dev.deinit();
        var plain = try rig.session(gpa, dev);
        defer plain.deinit();
        const want = try plain.generate(gpa, &prompt, 24, null, .{});
        defer gpa.free(want);

        var s = try rig.session(gpa, dev);
        defer s.deinit();
        s.lookup = try @import("spec.zig").Lookup.init(gpa, 4, .{});
        const got = try s.generate(gpa, &prompt, 24, null, .{});
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, want, got);
        try testing.expectEqualSlices(u32, plain.history.items, s.history.items);
        try testing.expect(s.spec_stats.drafted > 0);
        try testing.expect(s.spec_stats.accepted > 0);
        try testing.expect(dev.vf != null);
    }
    try testing.expect(!rig.gpu.failed);
}

/// Proposes the known greedy continuation: wrong from its second token every third round,
/// from its first every fourth (then the other branch must win); with `prefix`, only its
/// first token (a prefix of a right draft: the branches fold into one chain).
const Oracle = struct {
    continuation: []const u32,
    prompt_len: usize,
    prefix: bool = false,
    round: usize = 0,

    fn drafter(self: *Oracle) @import("spec.zig").Drafter {
        return .{ .ctx = self, .propose = propose };
    }
    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *Oracle = @ptrCast(@alignCast(ctx));
        defer self.round += 1;
        const offset = history.len - self.prompt_len;
        const n = @min(if (self.prefix) 1 else out.len, self.continuation.len -| offset);
        for (out[0..n], self.continuation[offset..][0..n], 0..) |*id, want, i| {
            const wrong = !self.prefix and ((self.round % 3 == 2 and i >= 1) or self.round % 4 == 3);
            id.* = if (wrong) (want + 7) % 320 else want;
        }
        return n;
    }
};

test "two-branch rounds (MTP and a second drafter) give plain device decoding's tokens" {
    const saved = saveEvict();
    defer restoreEvict(saved);
    _ = pc.setenv("ZINC_SPEC_EVICT", "0", 1);
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    var mtp: session_zig.TinyMtp = undefined;
    try mtp.init(gpa, &rig.model);
    defer mtp.deinit(gpa);
    const prompts = [_][]const u32{ &.{ 11, 22, 33, 44, 55 }, &.{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 } };
    var printed = false;
    // GPU attention off: no tree (the round needs the mirror), chains only, same tokens
    defer gdn_round.snap = null;
    for ([_]bool{ false, true }) |old| for ([_]bool{ true, false }) |ga| {
        gdn_round.snap = old;
        devstep.gpu_attn = ga;
        for (prompts) |prompt| {
            var plain = try rig.session(gpa, dev);
            defer plain.deinit();
            const free_run = try plain.generate(gpa, prompt, 24, null, .{});
            defer gpa.free(free_run);
            for ([_]?u32{ null, free_run[2] }) |stop| for ([_]usize{ 2, 3, 24 }) |max_tokens| {
                const want = try plain.generate(gpa, prompt, max_tokens, stop, .{});
                defer gpa.free(want);
                for (1..4) |depth| for ([_]bool{ false, true }) |prefix| for (0..2) |turn| {
                    const rr = rig.gpu.rerecords;
                    var o: Oracle = .{ .continuation = free_run, .prompt_len = prompt.len, .prefix = prefix };
                    var om: session_zig.OracleMtp = .{ .inner = mtp.drafter.drafter(), .continuation = free_run, .prompt_len = prompt.len, .vocab = 320 };
                    var s = try rig.session(gpa, dev);
                    defer s.deinit();
                    s.st.prefill_chunk = 5;
                    // first branch: the random head, or (prefix case) the head's oracle
                    const first = if (prefix) om.drafter() else mtp.drafter.drafter();
                    s.speculative = .{ .drafter = first, .max_draft = depth, .alt = o.drafter() };
                    const got = try s.generate(gpa, prompt, max_tokens, stop, .{});
                    defer gpa.free(got);
                    try testing.expectEqualSlices(u32, want, got);
                    try testing.expectEqualSlices(u32, plain.history.items, s.history.items);
                    try testing.expectEqual(plain.truncated, s.truncated);
                    try testing.expectEqual(s.history.items.len - 1, mtp.head.state.pos);
                    const ss = s.spec_stats;
                    try testing.expect(ss.accepted <= ss.drafted and ss.alt_wins <= ss.tree_rounds);
                    if (!ga) try testing.expectEqual(@as(u64, 0), ss.tree_rounds);
                    if (ga and max_tokens == 24 and stop == null and !prefix) {
                        // (a mirror that cannot be built, e.g. no VRAM, leaves chains only)
                        if (dev.ad == null or dev.ad_failed) return error.SkipZigTest;
                        try testing.expect(ss.tree_rounds > 0 and ss.alt_wins > 0 and ss.alt_wins < ss.tree_rounds);
                        // the same turn again replays the round shapes the first recorded
                        if (turn == 1 and rig.gpu.graphs_on) try testing.expect(rig.gpu.rerecords - rr <= 2);
                        if (turn == 1 and depth == 3 and !printed) {
                            printed = true;
                            std.debug.print("tiny, two branches of up to 4 tokens: {d} rounds, {d} with two branches ({d} won by the second), {d:.2} tokens a round\n", .{ ss.rounds, ss.tree_rounds, ss.alt_wins, ss.tokensPerRound() });
                        }
                    }
                };
            };
            // the real pair: MTP first, the session's prompt lookup the second branch
            var s = try rig.session(gpa, dev);
            defer s.deinit();
            s.lookup = try @import("spec.zig").Lookup.init(gpa, 3, .{ .min_match = 1 });
            s.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = 3 };
            var rep: [40]u32 = undefined; // the prompt and its continuation twice: lookup has matches
            for (&rep, 0..) |*t, i| t.* = if (i < 20) prompt[i % prompt.len] else free_run[(i - 20) % free_run.len];
            const got = try s.generate(gpa, &rep, 16, null, .{});
            defer gpa.free(got);
            var ref = try rig.session(gpa, dev);
            defer ref.deinit();
            const ref_out = try ref.generate(gpa, &rep, 16, null, .{});
            defer gpa.free(ref_out);
            try testing.expectEqualSlices(u32, ref_out, got);
        }
    };
    try testing.expect(!rig.gpu.failed);
}

test "two-branch rounds cut or swapped by spec_sel (its pick or random) give plain decoding's tokens" {
    const gpa = testing.allocator;
    const spec_sel = @import("spec_sel.zig");
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    var mtp: session_zig.TinyMtp = undefined;
    try mtp.init(gpa, &rig.model);
    defer mtp.deinit(gpa);
    const prompt = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 };
    var plain = try rig.session(gpa, dev);
    defer plain.deinit();
    const want = try plain.generate(gpa, &prompt, 32, null, .{});
    defer gpa.free(want);
    var prng = std.Random.DefaultPrng.init(31);
    defer spec_sel.chaos = null;
    for ([_]bool{ false, true }) |random_pick| {
        spec_sel.chaos = if (random_pick) prng.random() else null;
        var o: Oracle = .{ .continuation = want, .prompt_len = prompt.len };
        var s = try rig.session(gpa, dev);
        defer s.deinit();
        s.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = 4, .alt = o.drafter(), .adapt = true };
        for (&s.spec_depth.ms, 0..) |*m, n| m.* = 10 + 0.01 * @as(f64, @floatFromInt(n)); // drafts pay
        @memset(&s.spec_depth.seen, 2);
        const got = try s.generate(gpa, &prompt, 32, null, .{});
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, want, got);
        try testing.expectEqualSlices(u32, plain.history.items, s.history.items);
        try testing.expectEqual(s.history.items.len - 1, mtp.head.state.pos);
        try testing.expect(s.spec_sel.?.rounds > 0);
        if (random_pick) try testing.expect(s.spec_sel.?.trimmed > 0);
    }
    try testing.expect(!rig.gpu.failed);
}

test "k_argmax picks what sampler.argmax picks: ties, NaN, infinities, empty rows" {
    const sampler = @import("../tok/sampler.zig");
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const V = 5000;
    const rows = 6;
    var x: [rows * V]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xa9a);
    for (&x) |*v| v.* = prng.random().floatNorm(f32);
    x[3] = 9; // a tie: the first wins
    x[4000] = 9;
    for (x[V..][0..V], 0..) |*v, i| v.* = if (i % 3 == 0) std.math.nan(f32) else -std.math.inf(f32);
    @memset(x[2 * V ..][0..V], -std.math.inf(f32));
    x[3 * V + 77] = std.math.inf(f32);
    x[3 * V + 900] = std.math.inf(f32);
    x[4 * V + 10] = std.math.nan(f32);
    @memset(x[5 * V ..][0..V], 0);
    x[5 * V + 4999] = -0.0;
    const dx = try gpu.allocF32(x.len);
    defer gpu.freeDev(dx);
    const di = try gpu.allocF32(rows);
    defer gpu.freeDev(di);
    try gpu.put(dx, &x);
    const part = try gpu.allocF32(rows * 64);
    defer gpu.freeDev(part);
    var d: devstep.Dev = undefined;
    d.gpu = gpu;
    d.k_argmax = null;
    try @import("round_dev.zig").argmax(&d, dx, V, rows, part, di);
    var got: [rows]f32 = undefined;
    try gpu.get(&got, di);
    for (0..rows) |r| try testing.expectEqual(sampler.argmax(x[r * V ..][0..V]), @as(u32, @bitCast(got[r])));
}

test "long greedy runs: speculative rounds give plain decoding's tokens, on the CPU and the device" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    var mtp: session_zig.TinyMtp = undefined;
    try mtp.init(gpa, &rig.model);
    defer mtp.deinit(gpa);
    const prompt = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79 };
    for ([_]bool{ false, true }) |on_dev| for ([_]bool{ false, true }) |ga| {
        devstep.gpu_attn = ga;
        var plain = if (on_dev) try rig.session(gpa, dev) else try Session.init(gpa, &rig.model, null);
        defer plain.deinit();
        const want = try plain.generate(gpa, &prompt, 300, null, .{});
        defer gpa.free(want);
        for (1..5) |depth| for ([_]bool{ false, true }) |oracle| {
            var o: session_zig.OracleMtp = .{ .inner = mtp.drafter.drafter(), .continuation = want, .prompt_len = prompt.len, .vocab = @intCast(rig.model.cfg.vocab_size) };
            var s = if (on_dev) try rig.session(gpa, dev) else try Session.init(gpa, &rig.model, null);
            defer s.deinit();
            s.speculative = .{ .drafter = if (oracle) o.drafter() else mtp.drafter.drafter(), .max_draft = depth };
            const got = try s.generate(gpa, &prompt, 300, null, .{});
            defer gpa.free(got);
            try testing.expectEqualSlices(u32, want, got);
            if (oracle and depth > 1) try testing.expect(s.spec_stats.accepted > 100 and s.spec_stats.accepted < s.spec_stats.drafted);
        };
    };
}

// A lookup round with no draft runs exactly plain greedy's path: the device
// argmax step, no logits row copied down (st.logits stays the stale prefill
// row, as under plain stepArgmax), no host sampling (sample_ns 0 with a
// profile clock), and the same round trips a token as plain.
test "lookup with no draft: plain greedy's device step, nothing copied down" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var plain = try rig.session(gpa, dev);
    defer plain.deinit();
    var pprof: model_zig.DecodeProfile = .{};
    plain.decode_profile = &pprof;
    const want = try plain.generate(gpa, &prompt, 40, null, .{});
    defer gpa.free(want);
    const g = rig.gpu;
    gpa.free(try plain.generate(gpa, &prompt, 40, null, .{})); // graphs recorded
    var t0 = g.trips;
    gpa.free(try plain.generate(gpa, &prompt, 40, null, .{}));
    const pt = g.trips - t0;
    const plain_logits = try gpa.dupe(f32, plain.st.logits);
    defer gpa.free(plain_logits);

    var s = try rig.session(gpa, dev);
    defer s.deinit();
    var sprof: model_zig.DecodeProfile = .{};
    s.decode_profile = &sprof;
    s.lookup = try @import("spec.zig").Lookup.init(gpa, 4, .{}); // no match on this prompt
    gpa.free(try s.generate(gpa, &prompt, 40, null, .{})); // warm the graphs
    t0 = g.trips;
    const got = try s.generate(gpa, &prompt, 40, null, .{});
    defer gpa.free(got);
    try testing.expectEqualSlices(u32, want, got);
    std.debug.print("no-draft lookup turn: {d} trips (plain {d}); drafted {d}; no_draft sample_ns {d}; st.logits == plain's: {}\n", .{ g.trips - t0, pt, s.spec_stats.drafted, s.spec_stats.no_draft.sample_ns, std.mem.eql(f32, plain_logits, s.st.logits) });
    // lookup drafted nothing (probes are cost-gated off, spec.zig Depth)
    try testing.expectEqual(@as(u64, 0), s.spec_stats.drafted);
    try testing.expectEqual(@as(u64, 0), s.spec_stats.no_draft.sample_ns);
    try testing.expectEqualSlices(f32, plain_logits, s.st.logits); // no row copied down
    try testing.expectEqual(pt, g.trips - t0); // same trips a token as plain
    try testing.expect(!g.failed);
}

// A draft round does not force the plain step's graphs to re-record afterwards:
// after a drafted turn, plain steps replay what they recorded (rerecords ~0).
test "a draft round leaves plain steps' graphs replaying" {
    // CUDA graphs: Vulkan and Metal record no graphs, so there is nothing to keep replaying
    if (@import("../gpu/hal.zig").vulkan() or @import("../gpu/hal.zig").metal) return error.SkipZigTest;
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    const prompt: [60]u32 = @splat(305);
    var plain = try rig.session(gpa, dev);
    defer plain.deinit();
    gpa.free(try plain.generate(gpa, &prompt, 24, null, .{})); // plain graphs recorded
    var s = try rig.session(gpa, dev);
    defer s.deinit();
    s.lookup = try @import("spec.zig").Lookup.init(gpa, 4, .{});
    gpa.free(try s.generate(gpa, &prompt, 24, null, .{}));
    try testing.expect(s.spec_stats.drafted > 0 and s.spec_stats.accepted > 0);
    const g = rig.gpu;
    const rr = g.rerecords;
    const rp = g.replays;
    gpa.free(try plain.generate(gpa, &prompt, 24, null, .{}));
    std.debug.print("plain after a draft round: {d} replays, {d} re-records\n", .{ g.replays - rp, g.rerecords - rr });
    if (g.graphs_on) {
        try testing.expect(g.rerecords - rr <= 2);
        try testing.expect(g.replays > rp);
    }
    try testing.expect(!g.failed);
}

// Where the output copies the prompt (a repeat), lookup still drafts and
// accepts, at the measured costs: the repeat prompt is the draft source.
test "lookup on a repeat prompt still drafts and accepts at measured costs" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    // the known repeat: the tiny checkpoint continues a run of 305s with 305
    // (verify_test's indexed-lookup test), so the output copies the prompt
    const prompt: [60]u32 = @splat(305);
    var plain = try rig.session(gpa, dev);
    defer plain.deinit();
    const want = try plain.generate(gpa, &prompt, 40, null, .{});
    defer gpa.free(want);
    var s = try rig.session(gpa, dev);
    defer s.deinit();
    s.lookup = try @import("spec.zig").Lookup.init(gpa, 8, .{ .min_match = 1 });
    const got = try s.generate(gpa, &prompt, 40, null, .{});
    defer gpa.free(got);
    try testing.expectEqualSlices(u32, want, got);
    std.debug.print("repeat prompt: drafted {d}, accepted {d}, rounds {d}\n", .{ s.spec_stats.drafted, s.spec_stats.accepted, s.spec_stats.rounds });
    try testing.expect(s.spec_stats.drafted > 0 and s.spec_stats.accepted > 0);
    try testing.expect(s.spec_stats.tokensPerRound() > 1.0);
    try testing.expect(!rig.gpu.failed);
}

// A round no drafter consumes streams from (lookup: no accept hook) must not pay the
// final-streams download: st.streams stays as it was (main overwrote it with the last
// row, one full sync per round for data nobody reads). Tokens stay plain's.
test "rounds without a streams consumer do not publish st.streams" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    const prompt: [60]u32 = @splat(305); // lookup drafts and accepts here
    var plain = try rig.session(gpa, dev);
    defer plain.deinit();
    const want = try plain.generate(gpa, &prompt, 24, null, .{});
    defer gpa.free(want);
    var s = try rig.session(gpa, dev);
    defer s.deinit();
    s.lookup = try @import("spec.zig").Lookup.init(gpa, 8, .{ .min_match = 1 });
    gpa.free(try s.generate(gpa, &prompt, 4, null, .{})); // warm the round graphs
    // one round by hand, st.streams sentinel-marked
    const m = &rig.model;
    const V = m.cfg.vocab_size;
    var logits: [9 * 320]f32 = undefined;
    const toks = [_]u32{ 305, 305, 305, 305, 305 };
    for (s.st.streams) |*x| x.* = 777;
    try verify_dev.run(m, &s.st, dev, &toks, &.{5}, logits[0 .. 5 * V], null);
    try verify_dev.keep(m, &s.st, dev, 0, &toks, 5);
    for (s.st.streams) |x| try testing.expectEqual(@as(f32, 777), x);
    // and the session path still gives plain's tokens
    const got = try s.generate(gpa, &prompt, 24, null, .{});
    defer gpa.free(got);
    try testing.expectEqualSlices(u32, want, got);
    try testing.expect(s.spec_stats.drafted > 0);
    try testing.expect(!rig.gpu.failed);
}

// The round's host downloads (streams, router x + logits) ride the handoff kernels:
// their buffers are page-locked (Verify.pinned). Main downloaded into pageable memory
// (two stream syncs a get, plus an unwatched async copy of x): hand.gets stayed 0 here.
test "round downloads ride the handoff kernels" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa);
    defer rig.deinit();
    const dev = try devstep.Dev.init(gpa, rig.gpu, &rig.model);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    const m = &rig.model;
    const V = m.cfg.vocab_size;
    var s = try rig.session(gpa, dev);
    defer s.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    _ = try m.prefill(&s.st, &prompt, false, null);
    try dev.push(&s.st);
    s.st.dev = dev;
    var logits: [5 * 320]f32 = undefined;
    var rows: [5 * 192]f32 = undefined;
    const toks = [_]u32{ 17, 250, 99, 4, 201 };
    try verify_dev.run(m, &s.st, dev, &toks, &.{5}, logits[0 .. 5 * V], rows[0..]); // warm-up (graphs, pins)
    try verify_dev.keep(m, &s.st, dev, 0, &toks, 5);
    if (!rig.gpu.hand.mapped(dev.vf.?.ch.xs) or dev.vf.?.pinned[1].host_ptr == null) return error.SkipZigTest; // no slot free: copies, as main
    const g0 = rig.gpu.hand.gets;
    try verify_dev.run(m, &s.st, dev, &toks, &.{5}, logits[0 .. 5 * V], rows[0..]);
    try verify_dev.keep(m, &s.st, dev, 0, &toks, 5);
    try testing.expect(rig.gpu.hand.gets > g0);
    try testing.expect(!rig.gpu.failed);
}
