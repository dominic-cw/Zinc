//! Drafts chosen by expert cost (spec_sel) change only which drafts a round verifies:
//! greedy output stays plain decoding's bit for bit, sampled output keeps its distribution.
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const testdata = @import("testdata.zig");
const Session = @import("session.zig").Session;
const spec_sel = @import("spec_sel.zig");
const sampler = @import("../tok/sampler.zig");
const prefill_dev = @import("prefill_dev.zig");
const pc = @import("../sys/pc.zig");
const env_set = pc.setenv;
const env_unset = struct {
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
}.unsetenv;

/// Drafts a known continuation: right, off by one after two, or random.
const Drafter = struct {
    cont: []const u32,
    plen: usize,
    vocab: u32,
    mode: enum { right, partial, random },
    rng: std.Random.DefaultPrng = .init(5),

    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const d: *Drafter = @ptrCast(@alignCast(ctx));
        const at = @min(history.len - d.plen, d.cont.len);
        const n = @min(out.len, d.cont.len - at);
        for (out[0..n], d.cont[at..][0..n], 0..) |*o, want, i| o.* = switch (d.mode) {
            .right => want,
            .partial => if (i < 2) want else (want + 1) % d.vocab,
            .random => d.rng.random().uintLessThan(u32, d.vocab),
        };
        return n;
    }
};

/// Rows cheap and drafts likely, so rounds draft deep from the start.
fn eager(s: *Session) void {
    for (&s.spec_depth.ms, 0..) |*m, n| m.* = 10 + 0.01 * @as(f64, @floatFromInt(n));
    @memset(&s.spec_depth.p, 0.9);
    @memset(&s.spec_depth.seen, 2);
}

test "drafts chosen by expert cost, or at random, leave greedy output unchanged" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    const want = try plain.generate(gpa, &prompt, 40, null, .{});
    defer gpa.free(want);
    var prng = std.Random.DefaultPrng.init(77);
    defer spec_sel.chaos = null;
    for ([_]bool{ false, true }) |random_pick| {
        spec_sel.chaos = if (random_pick) prng.random() else null;
        for ([_]@FieldType(Drafter, "mode"){ .right, .partial, .random }) |mode| {
            var s = try Session.init(gpa, &model, null);
            defer s.deinit();
            var d: Drafter = .{ .cont = want, .plen = prompt.len, .vocab = @intCast(model.cfg.vocab_size), .mode = mode };
            s.speculative = .{ .drafter = .{ .ctx = &d, .propose = Drafter.propose }, .max_draft = 4, .adapt = true };
            eager(&s);
            const got = try s.generate(gpa, &prompt, 40, null, .{});
            defer gpa.free(got);
            try testing.expectEqualSlices(u32, want, got);
            try testing.expectEqualSlices(u32, plain.history.items, s.history.items);
            try testing.expectEqual(plain.st.pos, s.st.pos);
            const sel = s.spec_sel.?;
            try testing.expect(sel.rounds > 0 and s.spec_stats.drafted > 0);
            if (random_pick) try testing.expect(sel.trimmed > 0);
            // the rows' routing was learned: the prompt's last token has a guess
            try testing.expect(sel.table.get(prompt[prompt.len - 1]) != null or sel.table.get(want[0]) != null);
            if (mode == .right) try testing.expect(s.spec_stats.accepted > 0);
        }
    }
}

test "fixed-depth rounds: expert pricing opt-in trims, EVICT=0 leaves them whole" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    const want = try plain.generate(gpa, &prompt, 40, null, .{});
    defer gpa.free(want);
    var prng = std.Random.DefaultPrng.init(99);
    defer spec_sel.chaos = null;
    const saved = std.c.getenv("ZINC_SPEC_EVICT");
    defer {
        if (saved) |v| _ = env_set("ZINC_SPEC_EVICT", v, 1) else _ = env_unset("ZINC_SPEC_EVICT");
    }
    for ([_]bool{ true, false }) |on| {
        if (on) _ = env_unset("ZINC_SPEC_EVICT") else _ = env_set("ZINC_SPEC_EVICT", "0", 1);
        spec_sel.chaos = prng.random(); // price drafts at random: counts must follow
        var s = try Session.init(gpa, &model, null);
        defer s.deinit();
        var d: Drafter = .{ .cont = want, .plen = prompt.len, .vocab = @intCast(model.cfg.vocab_size), .mode = .partial };
        // adapt=false: Depth.pick never governs; the opt-in Sel must still engage
        s.speculative = .{ .drafter = .{ .ctx = &d, .propose = Drafter.propose }, .max_draft = 4, .adapt = false };
        const got = try s.generate(gpa, &prompt, 40, null, .{});
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, want, got); // exact vs plain, whatever was trimmed
        try testing.expectEqualSlices(u32, plain.history.items, s.history.items);
        if (on) {
            const sel = s.sel_fixed.?;
            try testing.expect(sel.rounds > 0 and sel.trimmed > 0);
            try testing.expect(s.spec_stats.sel_trimmed > 0);
            try testing.expect(s.spec_sel == null); // the adaptive Sel stayed unused
        } else {
            try testing.expect(s.sel_fixed == null);
            try testing.expectEqual(@as(u64, 0), s.spec_stats.sel_trimmed);
        }
    }
}

const Mix = @import("spec_mix.zig").Mix;
const MixFake = struct {
    tok: u32,
    fn drafter(f: *MixFake) @import("spec.zig").Drafter {
        return .{ .ctx = f, .propose = propose };
    }
    fn propose(ctx: *anyopaque, _: []const u32, out: []u32) usize {
        const f: *MixFake = @ptrCast(@alignCast(ctx));
        @memset(out, f.tok);
        return out.len;
    }
};

test "mix rounds: expert pricing opt-in trims, EVICT=0 leaves them whole; output exact" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    const want = try plain.generate(gpa, &prompt, 40, null, .{});
    defer gpa.free(want);
    var prng = std.Random.DefaultPrng.init(7);
    defer spec_sel.chaos = null;
    const saved = std.c.getenv("ZINC_SPEC_EVICT");
    defer {
        if (saved) |v| _ = env_set("ZINC_SPEC_EVICT", v, 1) else _ = env_unset("ZINC_SPEC_EVICT");
    }
    for ([_]bool{ true, false }) |on| {
        if (on) _ = env_unset("ZINC_SPEC_EVICT") else _ = env_set("ZINC_SPEC_EVICT", "0", 1);
        spec_sel.chaos = prng.random();
        var x: MixFake = .{ .tok = 1 };
        var y: MixFake = .{ .tok = 2 };
        var mix: Mix = .{};
        mix.add(.mtp, x.drafter());
        mix.add(.dflash, y.drafter());
        mix.fixed = .{ .a = .{ .src = 0, .k = 3 }, .b = .{ .src = 1, .k = 3 } };
        var s = try Session.init(gpa, &model, null);
        defer s.deinit();
        // mix sessions run adapt=true (gen.zig); pricing must still engage when opted in
        s.speculative = .{ .drafter = mix.primary(), .alt = mix.second(), .mix = &mix, .max_draft = 3, .adapt = true };
        const got = try s.generate(gpa, &prompt, 40, null, .{});
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, want, got);
        try testing.expectEqualSlices(u32, plain.history.items, s.history.items);
        if (on) {
            try testing.expect(s.sel_fixed != null and s.sel_fixed.?.rounds > 0);
            try testing.expect(s.spec_stats.sel_trimmed > 0);
            try testing.expect(mix.trimmed > 0);
        } else {
            try testing.expect(s.sel_fixed == null);
            try testing.expectEqual(@as(u64, 0), s.spec_stats.sel_trimmed);
        }
    }
}

test "drafts chosen at random keep the sampled distribution" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    const params: sampler.SampleParams = .{ .temperature = 1.0, .top_k = 3 };
    var greedy = try Session.init(gpa, &model, null);
    defer greedy.deinit();
    const cont = try greedy.generate(gpa, &prompt, 8, null, .{});
    defer gpa.free(cont);
    var prng = std.Random.DefaultPrng.init(78);
    defer spec_sel.chaos = null;
    const V = model.cfg.vocab_size;
    const trials = 1500;
    // counts of (second, third) token pairs, plain against speculative
    var counts = try gpa.alloc(u32, 2 * V * V);
    defer gpa.free(counts);
    @memset(counts, 0);
    var drafted: u64 = 0;
    var accepted: u64 = 0;
    for (0..2) |side| for (0..trials) |i| {
        var s = try Session.init(gpa, &model, null);
        defer s.deinit();
        s.prng = .init(1000 + i + side * trials);
        var d: Drafter = .{ .cont = cont, .plen = prompt.len, .vocab = @intCast(V), .mode = .right };
        if (side == 1) {
            spec_sel.chaos = prng.random();
            s.speculative = .{ .drafter = .{ .ctx = &d, .propose = Drafter.propose }, .max_draft = 3, .adapt = true };
            eager(&s);
        }
        const got = try s.generate(gpa, &prompt, 6, null, params);
        defer gpa.free(got);
        drafted += s.spec_stats.drafted;
        accepted += s.spec_stats.accepted;
        if (got.len >= 3) counts[side * V * V + got[1] * V + got[2]] += 1;
    };
    var seen: u32 = 0;
    for (counts[0 .. V * V], counts[V * V ..]) |a, b| {
        seen += a;
        try testing.expect(@max(a, b) - @min(a, b) <= trials / 20);
    }
    try testing.expect(seen > trials * 9 / 10);
    try testing.expect(drafted > trials and accepted > 0); // rounds did verify drafts
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "token recycling: greedy output unchanged; acceptance against lookup alone (tiny)" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    _ = setenv("ZINC_SPEC_FIXED", "1", 1); // a fixed depth: acceptance, not timing
    defer _ = unsetenv("ZINC_SPEC_FIXED");
    const Lookup = @import("spec.zig").Lookup;
    const prompts = [_][]const u32{ &.{ 11, 22, 33, 44, 55 }, &.{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38 }, &.{ 200, 7, 19, 250, 64 } };
    var tok: [2]u64 = .{ 0, 0 };
    var rounds: [2]u64 = .{ 0, 0 };
    var recycled: u64 = 0;
    for (prompts) |prompt| {
        var plain = try Session.init(gpa, &model, null);
        defer plain.deinit();
        const want = try plain.generate(gpa, prompt, 120, null, .{});
        defer gpa.free(want);
        for (0..2) |on| {
            var s = try Session.init(gpa, &model, null);
            defer s.deinit();
            s.lookup = try Lookup.init(gpa, 4, .{});
            s.lookup.?.recycle = on == 1;
            const got = try s.generate(gpa, prompt, 120, null, .{});
            defer gpa.free(got);
            try testing.expectEqualSlices(u32, want, got);
            tok[on] += s.spec_stats.tokens;
            rounds[on] += s.spec_stats.rounds;
            if (on == 1) recycled += s.lookup.?.recycled;
        }
    }
    const f = struct {
        fn r(t: u64, n: u64) f64 {
            return @as(f64, @floatFromInt(t)) / @as(f64, @floatFromInt(@max(n, 1)));
        }
    }.r;
    std.debug.print("tiny, tokens a round: lookup {d:.2}, lookup + recycling {d:.2} ({d} recycled proposals)\n", .{ f(tok[0], rounds[0]), f(tok[1], rounds[1]), recycled });
    try testing.expect(recycled > 0);
}

test "ZINC_INJ_RMS4 is opt-in: only =1 enables k_inject_rms_q4 (preAdd's gates agree)" {
    const saved = std.c.getenv("ZINC_INJ_RMS4");
    defer {
        if (saved) |v| _ = env_set("ZINC_INJ_RMS4", v, 1) else _ = env_unset("ZINC_INJ_RMS4");
    }
    _ = env_unset("ZINC_INJ_RMS4");
    try testing.expect(!prefill_dev.injRms4Enabled()); // unset: opt-in, off (differs from loop path)
    _ = env_set("ZINC_INJ_RMS4", "0", 1);
    try testing.expect(!prefill_dev.injRms4Enabled());
    _ = env_set("ZINC_INJ_RMS4", "1", 1);
    try testing.expect(prefill_dev.injRms4Enabled());
}
