//! kv_room on the tiny model: the policy, the mid-conversation switch, the edge error, and
//! a 1M cap that allocates nothing for itself.
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const kv_room = @import("kv_room.zig");
const kld = @import("kld.zig");
const tiny = @import("testdata.zig");
const pages = @import("../kv/pages.zig");
const Snapshot = @import("snapshot.zig").Snapshot;
const KvCodec = @import("state.zig").KvCodec;

var fake: ?u64 = null;
fn fakeAvail() ?u64 {
    return fake;
}

/// Swaps in a fake free-RAM figure, no margin and a threshold; undone by `restore`.
const Fake = struct {
    avail: @TypeOf(kv_room.avail),
    margin: u64,
    after: usize,
    fn set(after: usize) Fake {
        const f: Fake = .{ .avail = kv_room.avail, .margin = kv_room.margin, .after = kv_room.nvfp4_after };
        kv_room.avail = fakeAvail;
        kv_room.margin = 0;
        kv_room.nvfp4_after = after;
        fake = null;
        return f;
    }
    fn restore(f: Fake) void {
        kv_room.avail = f.avail;
        kv_room.margin = f.margin;
        kv_room.nvfp4_after = f.after;
    }
};

const Tiny = struct {
    ckpt: model_zig.Checkpoint,
    model: model_zig.Model,
    fn init(t: *Tiny) !void {
        t.ckpt = model_zig.Checkpoint.init(testing.allocator);
        try t.ckpt.addSafetensors(tiny.model);
        t.model = try model_zig.Model.init(testing.allocator, &t.ckpt, tiny.config);
    }
    fn deinit(t: *Tiny) void {
        t.model.deinit();
        t.ckpt.deinit();
    }
};

test "kv room: keep, switch past the threshold, or refuse" {
    const b: kv_room.Need = .{ .held = 0, .total = 1000, .codec = .bf16, .bf16_tok = 20, .nv_tok = 6, .key_tok = 1, .avail = null, .after = 500, .margin = 100 };
    try testing.expectEqual(kv_room.Choice.keep, try kv_room.decide(b)); // BF16 fits (RAM unknown): no switch, past threshold or not
    var n = b;
    n.after = 2000; // below the threshold, RAM unknown: no check at all
    try testing.expectEqual(kv_room.Choice.keep, try kv_room.decide(n));
    n.after = 500;
    n.avail = 1000 * 21 + 100; // BF16 fits exactly (21*1000 + margin 100): keep, not NVFP4
    try testing.expectEqual(kv_room.Choice.keep, try kv_room.decide(n));
    n.avail = 1000 * 21; // BF16 misses by the margin; past `after`: NVFP4 from token zero
    try testing.expectEqual(kv_room.Choice.nvfp4, try kv_room.decide(n));
    n.after = 1000; // at the threshold: no NVFP4 permission, BF16 misses -> refuse
    try testing.expectError(error.ContextTooLargeForMemory, kv_room.decide(n));
    n.avail = 1000 * 21 + 100;
    try testing.expectEqual(kv_room.Choice.keep, try kv_room.decide(n)); // BF16 fits exactly
    n.after = 500;
    n.avail = 7000; // not even NVFP4
    try testing.expectError(error.ContextTooLargeForMemory, kv_room.decide(n));
    try testing.expectEqual(@as(?usize, 985), kv_room.last_fit); // (7000-100)/7
    n.held = 500; // re-encoding the 500 held frees 7000
    n.avail = 3000;
    try testing.expectEqual(kv_room.Choice.nvfp4, try kv_room.decide(n));
    n.codec = .nvfp4;
    try testing.expectError(error.ContextTooLargeForMemory, kv_room.decide(n));
    try testing.expectEqual(@as(?usize, 914), kv_room.last_fit); // held 500 + (3000-100)/7 growth
    try testing.expectEqual(@as(?usize, std.math.maxInt(usize)), kv_room.parseAfter("never"));
    try testing.expectEqual(@as(?usize, 131072), kv_room.parseAfter("131072"));
    try testing.expectEqual(@as(?usize, null), kv_room.parseAfter("x"));
}

test "kv room: an int8 state is costed at int8 bytes, not NVFP4" {
    // int8 a token (hd 256) is 1152 vs NVFP4 592 and BF16 2048 (kv_test); faking
    // NVFP4 cost for an int8 state admits a request that does not fit.
    var n: kv_room.Need = .{ .held = 0, .total = 1000, .codec = .int8, .bf16_tok = 2048, .nv_tok = 592, .i8_tok = 1152, .key_tok = 0, .avail = 1000 * 1152, .after = 500, .margin = 0 };
    try testing.expectEqual(kv_room.Choice.keep, try kv_room.decide(n));
    n.avail = 1000 * 1152 - 1; // fits only at the (wrong, smaller) NVFP4 cost
    try testing.expectError(error.ContextTooLargeForMemory, kv_room.decide(n));
    // untracked (i8_tok = 0) keeps the old NVFP4 fallback for old callers
    n.i8_tok = 0;
    n.avail = 1000 * 592;
    try testing.expectEqual(kv_room.Choice.keep, try kv_room.decide(n));
    // --kv f32 is refused, not silently BF16
    try testing.expectEqual(@as(?KvCodec, null), kv_room.codecOf("f32"));
    try testing.expectEqual(@as(?KvCodec, .int8), kv_room.codecOf("int8"));
}

test "kv room: BF16 KV re-encoded mid-conversation keeps logits close" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const m = &t.model;
    var ref = try model_zig.State.init(gpa, m);
    defer ref.deinit();
    var got = try model_zig.State.init(gpa, m);
    defer got.deinit();
    var prng = std.Random.DefaultPrng.init(9);
    var toks: [300]u32 = undefined;
    for (&toks) |*x| x.* = prng.random().uintLessThan(u32, @intCast(m.cfg.vocab_size));
    const half = 150;
    for (toks[0..half]) |x| {
        _ = try m.step(&ref, x, false);
        _ = try m.step(&got, x, false);
    }
    var snap = try Snapshot.init(gpa, &got);
    defer snap.deinit();
    try snap.save(&got);
    try kv_room.toNvfp4(&got, m);
    try testing.expectEqual(KvCodec.nvfp4, got.kv_codec);
    for (got.layers) |ls| if (ls.attn) |as| {
        try testing.expect(as.k.len == 0 and as.k4.len == half and as.v4.len == half);
    };
    var sum: f64 = 0;
    var worst: f64 = 0;
    var same: usize = 0;
    for (toks[half..]) |x| {
        const a = (try m.step(&ref, x, true)).?;
        const b = (try m.step(&got, x, true)).?;
        const d = kld.kl(a, b);
        sum += d;
        worst = @max(worst, d);
        same += @intFromBool(std.mem.indexOfMax(f32, a) == std.mem.indexOfMax(f32, b));
    }
    const n = toks.len - half;
    const mean = sum / @as(f64, @floatFromInt(n));
    std.debug.print("kv switch at {d}: KL mean {e:.3} max {e:.3}, greedy same {d}/{d}\n", .{ half, mean, worst, same, n });
    // kv_test.zig's bounds for NVFP4 from the start
    try testing.expect(mean < 2.5e-3 and worst < 0.1 and same * 10 >= n * 9);
    // a snapshot from before the switch puts BF16 back
    try snap.restore(&got);
    try testing.expectEqual(KvCodec.bf16, got.kv_codec);
}

test "kv room: a session switches at the edge, refuses past it, and starts over in BF16" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const m = &t.model;
    const f = Fake.set(20);
    defer f.restore();
    var s = try model_zig.Session.init(gpa, m, null);
    defer s.deinit();
    var p: [60]u32 = undefined;
    for (&p, 0..) |*x, i| x.* = @intCast((i * 37 + 5) % 250);
    gpa.free(try s.generate(gpa, p[0..10], 2, null, .{})); // total 12 <= after: BF16
    try testing.expectEqual(KvCodec.bf16, s.st.kv_codec);
    // the next turn crosses the threshold (total 52 > 20) and BF16 would not fit: NVFP4
    // re-encoded at the boundary. (It also fits BF16-only when the threshold is never.)
    const bf = kv_room.tokenBytes(m, .bf16);
    const nv = kv_room.tokenBytes(m, .nvfp4);
    const key = kv_room.groupBytes(m) / m.cfg.idx_group;
    const grow = 52 - s.st.pos;
    fake = grow * (nv + key);
    try testing.expect(fake.? < grow * (bf + key));
    const prompt = try std.mem.concat(gpa, u32, &.{ s.history.items, p[s.history.items.len..] });
    defer gpa.free(prompt);
    gpa.free(try s.generate(gpa, prompt, 2, null, .{}));
    try testing.expectEqual(KvCodec.nvfp4, s.st.kv_codec);
    try testing.expect(s.reused_tokens > 0); // the conversation went on, re-encoded
    try testing.expectEqual(KvCodec.nvfp4, s.snap.?.codec);
    // a new conversation starts in BF16; one that does not fit even in NVFP4 is refused
    s.forget();
    try testing.expectEqual(KvCodec.bf16, s.st.kv_codec);
    fake = 1000;
    try testing.expectError(error.ContextTooLargeForMemory, s.generate(gpa, p[0..50], 2, null, .{}));
    // refused up front, with the prompt that fits in its codec (BF16 here) and a 2-token reply
    try testing.expectEqual(@as(?usize, (1000 / (bf + key)) -| 2), kv_room.last_fit);
    // never: still refused when nothing fits, and BF16-only requests that miss refuse
    // even when NVFP4 would fit (never means never)
    kv_room.nvfp4_after = std.math.maxInt(usize);
    fake = 62 * (nv + key);
    try testing.expectError(error.ContextTooLargeForMemory, s.generate(gpa, &p, 2, null, .{}));
    s.forget();
    fake = 62 * (bf + key);
    gpa.free(try s.generate(gpa, &p, 2, null, .{}));
    try testing.expectEqual(KvCodec.bf16, s.st.kv_codec);
    fake = 1000;
    try testing.expectError(error.ContextTooLargeForMemory, s.generate(gpa, &p, 2, null, .{}));
}

test "kv room: a new conversation does not start from a switched (NVFP4) shared prefix" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var p: [40]u32 = undefined;
    for (&p, 0..) |*x, i| x.* = @intCast((i * 37 + 5) % 250);
    var cache = @import("prefix_cache.zig").Cache.init(gpa, std.math.maxInt(usize));
    defer cache.deinit();
    cache.min_len = 8;
    var a = try model_zig.Session.init(gpa, &t.model, null);
    defer a.deinit();
    _ = try t.model.prefill(&a.st, p[0..16], false, null);
    try kv_room.toNvfp4(&a.st, &t.model); // a long conversation that switched
    try cache.put(&a.st, p[0..16]);
    var b = try model_zig.Session.init(gpa, &t.model, null);
    defer b.deinit();
    b.prefixes = &cache;
    const r = try b.reuse(p[0..30]);
    try testing.expectEqual(KvCodec.bf16, b.st.kv_codec); // below the threshold: exact
    try testing.expectEqual(@as(usize, 0), r.start);
}

test "kv room: RAM the warm start's experts copy will take is not free" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const f = Fake.set(std.math.maxInt(usize));
    defer f.restore();
    var st = try @import("state.zig").State.init(testing.allocator, &t.model);
    defer st.deinit();
    const need = 100 * (kv_room.tokenBytes(&t.model, .bf16) + kv_room.groupBytes(&t.model) / t.model.cfg.idx_group);
    fake = need + (64 << 20);
    try testing.expectEqual(kv_room.Choice.keep, try kv_room.check(&t.model, &st, 100));
    // a planned copy of 1 GiB (never run: the bytes are not touched)
    const warm = @import("warm.zig");
    defer warm.reset();
    warm.plan(@as([*]const u8, @ptrFromInt(1 << 30))[0 .. 1 << 30], .copy);
    try testing.expectError(error.ContextTooLargeForMemory, kv_room.check(&t.model, &st, 100));
}

test "kv room: --ram's cap leaves room for a held conversation's NVFP4 rescue" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const m = &t.model;
    const rb = @import("ram_budget.zig");
    const saved = rb.current;
    defer rb.current = saved;
    const f = Fake.set(20); // past the threshold, the cap must leave the held prefix's rescue reachable
    defer f.restore();
    var st = try @import("state.zig").State.init(gpa, m);
    defer st.deinit();
    var p: [12]u32 = undefined;
    for (&p, 0..) |*x, i| x.* = @intCast(i * 7 % 250);
    _ = try m.prefill(&st, &p, false, null);
    const bf = kv_room.tokenBytes(m, .bf16) + kv_room.groupBytes(m) / m.cfg.idx_group;
    const nv = kv_room.tokenBytes(m, .nvfp4) + kv_room.groupBytes(m) / m.cfg.idx_group;
    // the share holds the NVFP4 total but not the BF16 total: the held BF16 prefix
    // must not eat the whole share and refuse a rescue the share can hold
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = 24 * nv, .sessions = 0 };
    fake = std.math.maxInt(u64) - 1;
    try testing.expectEqual(kv_room.Choice.nvfp4, try kv_room.check(m, &st, 24));
    try testing.expectError(error.ContextTooLargeForMemory, kv_room.check(m, &st, 24 * bf));
}

fn rss() usize {
    var buf: [128]u8 = undefined;
    const raw = std.Io.Dir.cwd().readFile(testing.io, "/proc/self/statm", &buf) catch return 0;
    var it = std.mem.tokenizeScalar(u8, raw, ' ');
    _ = it.next();
    return (std.fmt.parseInt(usize, it.next() orelse return 0, 10) catch 0) * 4096;
}

test "kv room: a 1M cap allocates nothing for it" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    var held: [2]usize = undefined;
    const r0 = rss();
    for ([_]usize{ 4096, 1 << 20 }, &held) |ctx, *h| {
        var s = try model_zig.Session.init(gpa, &t.model, null);
        defer s.deinit();
        s.max_context = ctx;
        const before = pages.live_bytes.load(.monotonic);
        var p: [40]u32 = undefined;
        for (&p, 0..) |*x, i| x.* = @intCast(i * 7 % 250);
        gpa.free(try s.generate(gpa, &p, 8, null, .{}));
        h.* = pages.live_bytes.load(.monotonic) - before;
    }
    try testing.expectEqual(held[0], held[1]);
    try testing.expect(rss() -| r0 < 64 << 20); // loose: RSS also counts the test allocator
}

test "kv room: past the working context prefill's gather staging is not free RAM (GPU path only)" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const c = &t.model.cfg;
    var st = try model_zig.State.init(testing.allocator, &t.model);
    defer st.deinit();
    // no device trunk: the CPU prefill stages nothing
    try testing.expectEqual(@as(u64, 0), kv_room.gatherRam(&t.model, &st, 100_000));
    // with one (a stand-in Dev, never run): the staging counts
    var dev: @import("devstep.zig").Dev = undefined;
    st.trunk = &dev;
    try testing.expectEqual(@as(u64, 0), kv_room.gatherRam(&t.model, &st, 32768));
    try testing.expectEqual(@as(u64, 100_000 * 4 * c.num_kv_heads * c.head_dim), kv_room.gatherRam(&t.model, &st, 100_000));
    // capped at the largest gathered K/V
    const pf = @import("pf_attn.zig").PfAttn;
    try testing.expectEqual(pf.gatherBytes(c), kv_room.gatherRam(&t.model, &st, 1 << 22));
}

test "kv room: a switch that runs out of memory starts the conversation over" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const m = &t.model;
    const f = Fake.set(20);
    defer f.restore();
    var fa = testing.FailingAllocator.init(gpa, .{ .fail_index = 3 }); // outlives its pages
    var s = try model_zig.Session.init(gpa, m, null);
    defer s.deinit();
    var p: [30]u32 = undefined;
    for (&p, 0..) |*x, i| x.* = @intCast((i * 37 + 5) % 250);
    gpa.free(try s.generate(gpa, p[0..10], 2, null, .{})); // below the threshold: BF16 held
    try testing.expectEqual(KvCodec.bf16, s.st.kv_codec);
    const nv = kv_room.tokenBytes(m, .nvfp4);
    const key = kv_room.groupBytes(m) / m.cfg.idx_group;
    fake = (60 - s.st.pos) * (nv + key); // the next tokens fit as NVFP4 only
    const keep = s.st.allocator;
    s.st.allocator = fa.allocator();
    const r = s.room(60, 0);
    s.st.allocator = keep;
    try testing.expectError(error.OutOfMemory, r);
    // half-converted KV under a BF16 codec would be read as empty: none is left
    try testing.expect(s.st.kv_codec == .nvfp4 or (s.st.pos == 0 and s.history.items.len == 0));
}

test "kv room: a past-threshold request whose BF16 fits stays BF16; one BF16 cannot hold starts NVFP4" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const m = &t.model;
    const f = Fake.set(20);
    defer f.restore();
    var p: [60]u32 = undefined;
    for (&p, 0..) |*x, i| x.* = @intCast((i * 37 + 5) % 250);
    const bf = kv_room.tokenBytes(m, .bf16) + kv_room.groupBytes(m) / m.cfg.idx_group;
    const nv = kv_room.tokenBytes(m, .nvfp4) + kv_room.groupBytes(m) / m.cfg.idx_group;
    fake = std.math.maxInt(u64) - 1; // plenty of RAM: BF16 fits, so the crossing alone must not choose NVFP4
    var s = try model_zig.Session.init(gpa, m, null);
    defer s.deinit();
    gpa.free(try s.generate(gpa, p[0..50], 2, null, .{})); // total 52 > 20
    try testing.expectEqual(KvCodec.bf16, s.st.kv_codec);
    for (s.st.layers) |ls| {
        if (ls.attn) |as| try testing.expect(as.k.len == s.st.pos and as.k4.len == 0);
    }
    // now BF16 would not fit but NVFP4 would: NVFP4 from token zero on an empty state
    s.forget();
    fake = 52 * nv;
    try testing.expect(52 * bf > fake.?);
    gpa.free(try s.generate(gpa, p[0..50], 2, null, .{}));
    try testing.expectEqual(KvCodec.nvfp4, s.st.kv_codec);
    for (s.st.layers) |ls| {
        if (ls.attn) |as| try testing.expect(as.k.len == 0 and as.k4.len == s.st.pos);
    }
    var plain = try model_zig.Session.init(gpa, m, null);
    defer plain.deinit();
    const want = try plain.generate(gpa, p[0..8], 4, null, .{ .temperature = 0 });
    defer gpa.free(want);
    var short = try model_zig.Session.init(gpa, m, null);
    defer short.deinit();
    const got = try short.generate(gpa, p[0..8], 4, null, .{ .temperature = 0 });
    defer gpa.free(got);
    try testing.expectEqual(KvCodec.bf16, short.st.kv_codec); // total 12 <= 20: unchanged
    try testing.expectEqualSlices(u32, want, got); // bit-identical to a plain BF16 run
}

test "kv room: --ram's KV share caps a request, with the fit count" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const m = &t.model;
    const rb = @import("ram_budget.zig");
    const saved = rb.current;
    defer rb.current = saved;
    const f = Fake.set(5); // past the threshold: NVFP4 only when the cap cannot hold BF16
    defer f.restore();
    var st = try @import("state.zig").State.init(testing.allocator, m);
    defer st.deinit();
    const nv = kv_room.tokenBytes(m, .nvfp4) + kv_room.groupBytes(m) / m.cfg.idx_group;
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = 10 * nv, .sessions = 0 };
    fake = std.math.maxInt(u64) - 1; // free RAM is ample; the budget is not
    try testing.expectEqual(kv_room.Choice.keep, try kv_room.check(m, &st, 3)); // BF16 fits the cap
    try testing.expectEqual(kv_room.Choice.nvfp4, try kv_room.check(m, &st, 10)); // cap holds NVFP4 exactly
    try testing.expectError(error.ContextTooLargeForMemory, kv_room.check(m, &st, 100));
    try testing.expectEqual(@as(?usize, 10), kv_room.last_fit);
}

test "kv room: --lite's real margin does not eat its KV share" {
    // Regression: check() capped by kv+sessions (768 MiB under --lite) and decide()
    // subtracted the 1 GiB margin again, refusing EVERY request (at most 0 tokens).
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const m = &t.model;
    const rb = @import("ram_budget.zig");
    const saved_budget = rb.current;
    defer rb.current = saved_budget;
    const f = Fake.set(5); // past the threshold for the NVFP4 cases; margin restored below
    defer f.restore();
    kv_room.margin = 1 << 30; // the real margin (Fake.set zeroes it)
    var st = try @import("state.zig").State.init(testing.allocator, m);
    defer st.deinit();
    const nv = kv_room.tokenBytes(m, .nvfp4) + kv_room.groupBytes(m) / m.cfg.idx_group;
    const bf = kv_room.tokenBytes(m, .bf16) + kv_room.groupBytes(m) / m.cfg.idx_group;
    // a share smaller than the margin, holding a few tokens in either codec
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = @max(3 * bf, 10 * nv), .sessions = 0 };
    fake = std.math.maxInt(u64) - 1; // free RAM ample: only the share (and now not the margin) binds
    try testing.expectEqual(kv_room.Choice.keep, try kv_room.check(m, &st, 3)); // BF16 fits the share
    try testing.expectEqual(kv_room.Choice.nvfp4, try kv_room.check(m, &st, 10)); // NVFP4 fits the share
    try testing.expectError(error.ContextTooLargeForMemory, kv_room.check(m, &st, 100));
    try testing.expectEqual(@as(?usize, @intCast(rb.current.?.kv / nv)), kv_room.last_fit); // a real count, not 0
    // and the margin still guards free RAM when no budget is set
    rb.current = null;
    fake = 100 * bf; // less than the 1 GiB margin over this request's need
    try testing.expectError(error.ContextTooLargeForMemory, kv_room.check(m, &st, 100));
    try testing.expectEqual(@as(?usize, 0), kv_room.last_fit); // nothing fits once the margin is taken
}

test "kv room: a charge (others' KV) comes off the share, never off free RAM" {
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    const m = &t.model;
    const rb = @import("ram_budget.zig");
    const saved = rb.current;
    defer rb.current = saved;
    const f = Fake.set(131072);
    defer f.restore();
    var st = try @import("state.zig").State.init(testing.allocator, m);
    defer st.deinit();
    const per = kv_room.tokenCost(m, .bf16);
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = 30 * per, .sessions = 0 };
    fake = std.math.maxInt(u64) - 1;
    try testing.expectEqual(kv_room.Choice.keep, try kv_room.check(m, &st, 25));
    try testing.expect(kv_room.shareFits(m, &st, 30) and !kv_room.shareFits(m, &st, 31));
    st.charge = 20 * per; // others hold 20 tokens' worth: 10 are left
    try testing.expectError(error.ContextTooLargeForMemory, kv_room.check(m, &st, 25));
    try testing.expectEqual(@as(?usize, 10), kv_room.last_fit);
    try testing.expectEqual(@as(usize, 10), kv_room.reach(m, &st, 25, .keep));
    try testing.expect(kv_room.shareFits(m, &st, 10) and !kv_room.shareFits(m, &st, 11));
    // no budget: free RAM alone, the charge ignored (it is the share's)
    rb.current = null;
    fake = 25 * per;
    try testing.expectEqual(kv_room.Choice.keep, try kv_room.check(m, &st, 25));
    try testing.expect(kv_room.shareFits(m, &st, 1000));
}

test "kv room: refusal text carries the fit count" {
    var buf: [512]u8 = undefined;
    const s = kv_room.refusalText(650000, &buf);
    try testing.expect(std.mem.indexOf(u8, s, "650000") != null);
    try testing.expect(std.mem.indexOf(u8, s, "at most") != null);
}
