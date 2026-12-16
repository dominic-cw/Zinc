//! The DFlash2 drafter (dflash.zig) on the tiny model: greedy output unchanged, its context
//! the one teacher-forced taps give, and the GPU forward against the CPU one.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const devstep = @import("devstep.zig");
const Session = @import("session.zig").Session;
const dflash = @import("dflash.zig");
const Taps = @import("taps.zig").Taps;
const spec = @import("spec.zig");
const Mix = @import("spec_mix.zig").Mix;
const tiny = @import("testdata.zig");
const pc = @import("../sys/pc.zig");
const env_unset = struct {
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
}.unsetenv;
const mem = @import("../mem/mem.zig");

const targets = [_]usize{ 1, 3 };

/// A tiny random drafter over the tiny model (its taps: the inputs of layers 2 and 4).
fn tinyDrafter(arena: std.mem.Allocator, model: *const model_zig.Model) !*dflash.DFlash {
    const json = try dflash.tinyConfig(arena, model.cfg.hidden_size, model.cfg.vocab_size, &targets);
    const cfg = try dflash.parseConfig(arena, json);
    var ck = model_zig.Checkpoint.init(testing.allocator);
    errdefer ck.deinit();
    try ck.addSafetensors(try dflash.tinyFile(arena, cfg));
    return dflash.DFlash.fromCheckpoint(testing.allocator, json, ck, model.embed, model.lm_head, model.layers.len);
}

/// toks into df's context from given taps rows (as a pass that fed them leaves its taps).
fn feed(df: *dflash.DFlash, toks: []const u32, rows: []const f32) !void {
    try df.taps.ensure(toks.len);
    @memcpy(df.taps.rows[0..rows.len], rows);
    const d = df.drafter();
    d.accept.?(d.ctx, toks, &.{});
}

/// The block's heads after `anchor` at position p, copied.
const Heads = struct {
    cand: []u32,
    unary: []f32,
    gate: []f32,

    fn of(a: std.mem.Allocator, df: *dflash.DFlash, anchor: u32, p: usize) !Heads {
        try df.block(anchor, p);
        return .{ .cand = try a.dupe(u32, df.heads.cand), .unary = try a.dupe(f32, df.heads.unary), .gate = try a.dupe(f32, df.heads.gate) };
    }

    fn expectNear(want: Heads, got: Heads, tol: f32) !void {
        for (want.unary, got.unary) |x, y| try testing.expectApproxEqAbs(x, y, tol * (1 + @abs(x)));
        for (want.gate, got.gate) |x, y| try testing.expectApproxEqAbs(x, y, tol * (1 + @abs(x)));
        // the same candidates, unless two of them tie within the tolerance
        for (want.cand, got.cand, want.unary) |x, y, u| if (x != y) {
            var near = false;
            for (want.cand, want.unary) |c, v| near = near or (c == y and @abs(v - u) <= 2 * tol * (1 + @abs(u)));
            try testing.expect(near);
        };
    }
};

/// A fresh drafter's heads from `anchor` after teacher-forced taps of history (CPU steps).
fn teacherForced(a: std.mem.Allocator, model: *const model_zig.Model, df: *dflash.DFlash, history: []const u32, anchor: u32) !Heads {
    const n = history.len;
    var st = try model_zig.State.init(testing.allocator, model);
    defer st.deinit();
    var taps = Taps.init(testing.allocator, &targets, model.cfg.hidden_size);
    defer taps.deinit(null);
    st.taps = &taps;
    const rows = try a.alloc(f32, n * taps.width());
    for (history[0..n], 0..) |t, i| {
        _ = try model.step(&st, t, false);
        @memcpy(rows[i * taps.width() ..][0..taps.width()], taps.rows[0..taps.width()]);
    }
    const d = df.drafter();
    d.prompt.?(d.ctx, &.{}, false);
    try feed(df, history[0..n], rows);
    return Heads.of(a, df, anchor, n);
}

test "DFlash2 drafts leave greedy output unchanged; the drafter's context is the teacher-forced one" {
    const gpa = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const df = try tinyDrafter(a, &model);
    defer df.deinit();
    const ref = try tinyDrafter(a, &model);
    defer ref.deinit();

    const prompts = [_][]const u32{ &.{ 11, 22, 33, 44, 55 }, &.{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 }, &.{200} };
    var drafted: u64 = 0;
    for (prompts) |prompt| {
        var plain = try Session.init(gpa, &model, null);
        defer plain.deinit();
        const free_run = try plain.generate(gpa, prompt, 20, null, .{});
        defer gpa.free(free_run);
        for ([_]?u32{ null, free_run[@min(2, free_run.len - 1)] }) |stop| {
            for ([_]usize{ 2, 3, 20 }) |max_tokens| {
                const want = try plain.generate(gpa, prompt, max_tokens, stop, .{});
                defer gpa.free(want);
                for (1..5) |depth| {
                    var s = try Session.init(gpa, &model, null);
                    defer s.deinit();
                    s.st.taps = &df.taps;
                    s.st.prefill_chunk = 5; // the 12-token prompt reaches the drafter in 3 chunks
                    s.speculative = .{ .drafter = df.drafter(), .max_draft = depth, .adapt = depth == 4 };
                    const got = try s.generate(gpa, prompt, max_tokens, stop, .{});
                    defer gpa.free(got);
                    try testing.expectEqualSlices(u32, want, got);
                    try testing.expectEqualSlices(u32, plain.history.items, s.history.items);
                    try testing.expectEqual(plain.st.pos, s.st.pos);
                    // every consumed position committed
                    try testing.expectEqualSlices(u32, s.history.items, df.seen.items);
                    drafted += s.spec_stats.drafted;
                    if (max_tokens == 20 and stop == null and depth == 3) {
                        const got_heads = try Heads.of(a, df, 42, df.seen.items.len);
                        try Heads.expectNear(try teacherForced(a, &model, ref, s.history.items, 42), got_heads, 1e-3);
                    }
                }
            }
        }
    }
    try testing.expect(drafted > 0);
}

test "the DFlash2 drafter on the GPU (BF16 weights) matches the CPU one, across the ring's wrap" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    try gpu.upload(model.lm_head);
    const cpu = try tinyDrafter(a, &model);
    defer cpu.deinit();
    const dev = try tinyDrafter(a, &model);
    defer dev.deinit();
    dev.bf16 = true; // the drafter's matrices as stored: only the float order differs
    const un0 = mem.vram.getPtrConst(.untagged).taken.load(.monotonic);
    const tr0 = mem.vram.getPtrConst(.trunk).taken.load(.monotonic);
    const mtp0 = mem.vram.getPtrConst(.mtp).get();
    try dev.useGpu(gpu);
    // the ledger: the drafter's matrices and buffers are `mtp` (where the plan has them)
    try testing.expectEqual(un0, mem.vram.getPtrConst(.untagged).taken.load(.monotonic));
    try testing.expectEqual(tr0, mem.vram.getPtrConst(.trunk).taken.load(.monotonic));
    try testing.expect(mem.vram.getPtrConst(.mtp).get() > mtp0);

    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    const W = cpu.taps.width();
    const toks = [_]u32{ 5, 9, 33, 100, 4, 18, 250, 61, 77, 12, 300, 2, 45, 8 };
    const rows = try a.alloc(f32, toks.len * W);
    for (rows) |*v| v.* = (rng.float(f32) - 0.5) * 4;
    for ([_]*dflash.DFlash{ cpu, dev }) |df| {
        const d = df.drafter();
        d.prompt.?(d.ctx, toks[0..2], false); // positions 0, 1 without taps (lo = 2)
    }
    // commits of 4, then 1, then 6 positions: the window of 6 wraps the ring
    var at: usize = 2;
    for ([_]usize{ 4, 1, 6 }) |n| {
        for ([_]*dflash.DFlash{ cpu, dev }) |df| try feed(df, toks[at..][0..n], rows[at * W ..][0 .. n * W]);
        at += n;
        const anchor = toks[at];
        try Heads.expectNear(try Heads.of(a, cpu, anchor, at), try Heads.of(a, dev, anchor, at), 2e-3);
        var w1: [8]u32 = undefined;
        var w2: [8]u32 = undefined;
        const hist = toks[0 .. at + 1];
        const d1 = cpu.drafter();
        const d2 = dev.drafter();
        const n1 = d1.propose(d1.ctx, hist, &w1);
        try testing.expectEqual(@as(usize, 4), n1);
        try testing.expectEqual(n1, d2.propose(d2.ctx, hist, &w2));
        try testing.expectEqualSlices(u32, w1[0..n1], w2[0..n1]);
    }
    try testing.expect(!gpu.failed);
}

test "DFlash2 on the device trunk: greedy output unchanged, taps from device steps and rounds" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    _ = offload.upload(gpu, &model, .{ .reserve = 0 }) catch return error.SkipZigTest;
    const dev = try devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();
    const df = try tinyDrafter(a, &model);
    defer df.deinit();
    df.bf16 = true;
    try df.useGpu(gpu);
    const ref = try tinyDrafter(a, &model);
    defer ref.deinit();

    const prompts = [_][]const u32{ &.{ 11, 22, 33, 44, 55 }, &.{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 } };
    var drafted: u64 = 0;
    for (prompts) |prompt| {
        var plain = try Session.init(gpa, &model, null);
        defer plain.deinit();
        plain.st.gpu = gpu;
        plain.st.dev = dev;
        plain.st.trunk = dev;
        const want = try plain.generate(gpa, prompt, 20, null, .{});
        defer gpa.free(want);
        for ([_]usize{ 1, 4 }) |depth| {
            var s = try Session.init(gpa, &model, null);
            defer s.deinit();
            s.st.gpu = gpu;
            s.st.dev = dev;
            s.st.trunk = dev;
            s.st.taps = &df.taps;
            s.st.prefill_chunk = 5;
            s.speculative = .{ .drafter = df.drafter(), .max_draft = depth };
            const got = try s.generate(gpa, prompt, 20, null, .{});
            defer gpa.free(got);
            try testing.expectEqualSlices(u32, want, got);
            try testing.expectEqualSlices(u32, s.history.items, df.seen.items);
            drafted += s.spec_stats.drafted;
            // the device's taps against CPU steps' (the trunk's own rounding apart)
            const got_heads = try Heads.of(a, df, 42, df.seen.items.len);
            try Heads.expectNear(try teacherForced(a, &model, ref, s.history.items, 42), got_heads, 2e-2);
        }
    }
    try testing.expect(drafted > 0);
    try testing.expect(dev.vf != null); // rounds ran on the device
    try testing.expect(!gpu.failed);
}

/// Proposes the known greedy continuation (its last draft wrong every other round) while
/// the drafter it wraps runs on the same hooks, so rounds accept 0..k drafts.
const Oracle = struct {
    inner: spec.Drafter,
    continuation: []const u32,
    prompt_len: usize,
    round: usize = 0,

    fn drafter(self: *Oracle) spec.Drafter {
        var d = self.inner;
        d.ctx = self;
        d.propose = propose;
        d.prompt = prompt;
        d.accept = accept;
        return d;
    }
    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *Oracle = @ptrCast(@alignCast(ctx));
        _ = self.inner.propose(self.inner.ctx, history, out);
        const at = history.len - self.prompt_len;
        const n = @min(out.len, self.continuation.len -| at);
        for (out[0..n], self.continuation[at..][0..n], 0..) |*id, want, i| {
            id.* = if (self.round % 2 == 1 and i + 1 == n) (want + 1) % 320 else want;
        }
        self.round += 1;
        return n;
    }
    fn prompt(ctx: *anyopaque, prefix: []const u32, kept: bool) void {
        const self: *Oracle = @ptrCast(@alignCast(ctx));
        self.inner.prompt.?(self.inner.ctx, prefix, kept);
    }
    fn accept(ctx: *anyopaque, tokens: []const u32, streams: []const f32) void {
        const self: *Oracle = @ptrCast(@alignCast(ctx));
        self.inner.accept.?(self.inner.ctx, tokens, streams);
    }
};

/// Drafts token 1, which the tiny model does not emit after these prompts (a branch that
/// never holds, so it never merges with the other); an MTP-kind source (streams kept).
const Junk = struct {
    fn propose(_: *anyopaque, _: []const u32, out: []u32) usize {
        @memset(out, 1);
        return out.len;
    }
};

test "DFlash2 in a mix with lookup: greedy output unchanged, its context the teacher-forced one" {
    const gpa = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const df = try tinyDrafter(a, &model);
    defer df.deinit();
    const ref = try tinyDrafter(a, &model);
    defer ref.deinit();
    const prompt = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264, 3, 141, 59, 26 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    const want = try plain.generate(gpa, &prompt, 40, null, .{});
    defer gpa.free(want);
    var o: Oracle = .{ .inner = df.drafter(), .continuation = want, .prompt_len = prompt.len };
    var look = try spec.Lookup.init(gpa, 4, .{ .min_match = 1 });
    defer look.deinit();
    var mix: Mix = .{};
    mix.add(.lookup, look.specOptions().drafter);
    mix.add(.dflash, o.drafter());
    try testing.expect(mix.primary().taps); // (no source reads the streams)
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    s.st.taps = &df.taps;
    s.st.prefill_chunk = 5;
    s.speculative = .{ .drafter = mix.primary(), .alt = mix.second(), .mix = &mix, .max_draft = 7, .adapt = true };
    const got = try s.generate(gpa, &prompt, 40, null, .{});
    defer gpa.free(got);
    try testing.expectEqualSlices(u32, want, got);
    try testing.expect(mix.srcs[1].picked > 0 and mix.srcs[1].accepted > 0);
    try testing.expectEqualSlices(u32, s.history.items, df.seen.items);
    const got_heads = try Heads.of(a, df, 42, df.seen.items.len);
    try Heads.expectNear(try teacherForced(a, &model, ref, s.history.items, 42), got_heads, 1e-3);
}

test "DFlash2 beside an MTP head in a mix: the head gets streams, the drafter taps" {
    const gpa = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const df = try tinyDrafter(a, &model);
    defer df.deinit();
    const ref = try tinyDrafter(a, &model);
    defer ref.deinit();
    var mtp: @import("session.zig").TinyMtp = undefined;
    try mtp.init(gpa, &model);
    defer mtp.deinit(gpa);
    const prompt = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264, 9, 10, 11, 12 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    const want = try plain.generate(gpa, &prompt, 30, null, .{});
    defer gpa.free(want);
    var o: Oracle = .{ .inner = df.drafter(), .continuation = want, .prompt_len = prompt.len };
    var mix: Mix = .{};
    mix.add(.mtp, mtp.drafter.drafter());
    mix.add(.dflash, o.drafter());
    try testing.expect(!mix.primary().taps); // (the head reads the streams)
    // each source in turn, so both draft and both are fed every round
    for ([_]usize{ 0, 1 }) |first| {
        mix.fixed = .{ .a = .{ .src = first, .k = 3 } };
        var s = try Session.init(gpa, &model, null);
        defer s.deinit();
        s.st.taps = &df.taps;
        s.st.prefill_chunk = 5; // the prompt reaches both in 4 chunks
        s.speculative = .{ .drafter = mix.primary(), .mix = &mix, .max_draft = 3, .adapt = true };
        const got = try s.generate(gpa, &prompt, 30, null, .{});
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, want, got);
        try testing.expectEqual(s.history.items.len - 1, mtp.head.state.pos);
        try testing.expectEqualSlices(u32, s.history.items, df.seen.items);
        try testing.expect(mix.srcs[first].picked > 0);
        const got_heads = try Heads.of(a, df, 42, df.seen.items.len);
        try Heads.expectNear(try teacherForced(a, &model, ref, s.history.items, 42), got_heads, 1e-3);
    }
}

test "DFlash2 in a two-branch mix on the device trunk: the kept branch's taps feed it" {
    const saved = std.c.getenv("ZINC_SPEC_EVICT");
    defer {
        if (saved) |v| _ = pc.setenv("ZINC_SPEC_EVICT", v, 1) else _ = env_unset("ZINC_SPEC_EVICT");
    }
    _ = pc.setenv("ZINC_SPEC_EVICT", "0", 1); // pins the fixed tree; pricing covered in spec_sel_test
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    _ = offload.upload(gpu, &model, .{ .reserve = 0 }) catch return error.SkipZigTest;
    const dev = try devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();
    devstep.gpu_attn = true; // (a tree round needs the attention mirror)
    defer devstep.gpu_attn = false;
    const ref = try tinyDrafter(a, &model);
    defer ref.deinit();
    const prompt = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264, 3, 141, 59, 26 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    plain.st.gpu = gpu;
    plain.st.dev = dev;
    plain.st.trunk = dev;
    const want = try plain.generate(gpa, &prompt, 40, null, .{});
    defer gpa.free(want);
    // the drafter's branch first, then second (it wins the tree: its rows start at `o`)
    for ([_]bool{ true, false }) |dflash_first| {
        const df = try tinyDrafter(a, &model);
        defer df.deinit();
        df.bf16 = true;
        try df.useGpu(gpu);
        var o: Oracle = .{ .inner = df.drafter(), .continuation = want, .prompt_len = prompt.len };
        var mix: Mix = .{};
        mix.add(.mtp, .{ .ctx = undefined, .propose = Junk.propose });
        mix.add(.dflash, o.drafter());
        mix.fixed = if (dflash_first) .{ .a = .{ .src = 1, .k = 4 }, .b = .{ .src = 0, .k = 4 } } else .{ .a = .{ .src = 0, .k = 4 }, .b = .{ .src = 1, .k = 4 } };
        var s = try Session.init(gpa, &model, null);
        defer s.deinit();
        s.st.gpu = gpu;
        s.st.dev = dev;
        s.st.trunk = dev;
        s.st.taps = &df.taps;
        s.st.prefill_chunk = 5;
        s.speculative = .{ .drafter = mix.primary(), .alt = mix.second(), .mix = &mix, .max_draft = 7, .adapt = true };
        const got = try s.generate(gpa, &prompt, 40, null, .{});
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, want, got);
        if (dev.ad == null or dev.ad_failed) return error.SkipZigTest; // no mirror: chains only
        try testing.expect(s.spec_stats.tree_rounds > 0);
        if (!dflash_first) try testing.expect(s.spec_stats.alt_wins > 0);
        try testing.expect(mix.srcs[1].accepted > 0);
        try testing.expectEqualSlices(u32, s.history.items, df.seen.items);
        const got_heads = try Heads.of(a, df, 42, df.seen.items.len);
        try Heads.expectNear(try teacherForced(a, &model, ref, s.history.items, 42), got_heads, 2e-2);
    }
    try testing.expect(!gpu.failed);
}
