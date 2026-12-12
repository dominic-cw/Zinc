//! The RAM budget's context cliff on the tiny model, scaled down 1000x: a 55-token KV share
//! (55K at --ram 12), a 32-token reply horizon (32768), a 131-token default max_tokens
//! (131072), so a 25-token prompt (25K) sits where the 16 GB box refused it.
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const kv_room = @import("kv_room.zig");
const rb = @import("ram_budget.zig");
const tiny = @import("testdata.zig");

var ample: ?u64 = std.math.maxInt(u64) - 1;
fn fakeAvail() ?u64 {
    return ample;
}

const Cliff = struct {
    ckpt: model_zig.Checkpoint,
    model: model_zig.Model,
    saved: struct { avail: @TypeOf(kv_room.avail), horizon: usize, after: usize, budget: ?rb.Budget },
    /// Tokens the share holds in BF16 (KV plus index keys, as kv_room counts them).
    const fit = 55;
    const horizon = 32;
    const default_max = 131;

    fn init(c: *Cliff) !void {
        c.ckpt = model_zig.Checkpoint.init(testing.allocator);
        try c.ckpt.addSafetensors(tiny.model);
        c.model = try model_zig.Model.init(testing.allocator, &c.ckpt, tiny.config);
        c.saved = .{ .avail = kv_room.avail, .horizon = kv_room.reply_horizon, .after = kv_room.nvfp4_after, .budget = rb.current };
        kv_room.avail = fakeAvail; // free RAM is ample: only the share binds
        kv_room.reply_horizon = horizon;
        kv_room.nvfp4_after = 131072; // the default: BF16 or refuse here, never NVFP4
        const per = kv_room.tokenBytes(&c.model, .bf16) + kv_room.groupBytes(&c.model) / c.model.cfg.idx_group;
        rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = 40 * per, .sessions = (fit - 40) * per };
    }
    fn deinit(c: *Cliff) void {
        kv_room.avail = c.saved.avail;
        kv_room.reply_horizon = c.saved.horizon;
        kv_room.nvfp4_after = c.saved.after;
        rb.current = c.saved.budget;
        c.model.deinit();
        c.ckpt.deinit();
    }
    fn prompt(comptime n: usize) [n]u32 {
        var p: [n]u32 = undefined;
        for (&p, 0..) |*x, i| x.* = @intCast((i * 37 + 11) % 250 + 20);
        return p;
    }
};

test "kv fit: a prompt past the fit less the reply horizon is answered, the reply cut to the fit" {
    var c: Cliff = undefined;
    try c.init();
    defer c.deinit();
    var s = try model_zig.Session.init(testing.allocator, &c.model, null);
    defer s.deinit();
    const p = Cliff.prompt(25);
    // 25 + 32 > 55: refused before; now admitted with the 30 tokens that fit
    const out = try s.generate(testing.allocator, &p, Cliff.default_max, null, .{ .temperature = 0 });
    defer testing.allocator.free(out);
    try testing.expectEqual(Cliff.fit - p.len, out.len);
    try testing.expect(s.truncated); // finish "length"
    try testing.expect(s.st.pos <= Cliff.fit);
}

test "kv fit: a reply that outgrows its checked horizon stops at the fit" {
    var c: Cliff = undefined;
    try c.init();
    defer c.deinit();
    var s = try model_zig.Session.init(testing.allocator, &c.model, null);
    defer s.deinit();
    const p = Cliff.prompt(10);
    // 10 + 32 fits, so it was admitted, and then grew to 131 tokens past the share
    const out = try s.generate(testing.allocator, &p, Cliff.default_max, null, .{ .temperature = 0 });
    defer testing.allocator.free(out);
    try testing.expectEqual(Cliff.fit - p.len, out.len);
    try testing.expect(s.truncated);
    try testing.expect(s.st.pos <= Cliff.fit);
}

test "kv fit: refused only when not even a short reply fits; the count is the prompt's" {
    var c: Cliff = undefined;
    try c.init();
    defer c.deinit();
    var s = try model_zig.Session.init(testing.allocator, &c.model, null);
    defer s.deinit();
    const p = Cliff.prompt(53);
    // the least reply worth admitting is an eighth of the horizon (4096 of 32768): 53 + 4 > 55
    try testing.expectError(error.ContextTooLargeForMemory, s.generate(testing.allocator, &p, Cliff.default_max, null, .{ .temperature = 0 }));
    try testing.expectEqual(@as(?usize, Cliff.fit - Cliff.horizon / 8), s.last_fit);
    // a client asking for less than that needs only its own reply's room
    const out = try s.generate(testing.allocator, &p, 2, null, .{ .temperature = 0 });
    defer testing.allocator.free(out);
    try testing.expect(out.len <= 2);
}

test "kv fit: the default context under a budget is what it holds; --ctx still wins" {
    var c: Cliff = undefined;
    try c.init();
    defer c.deinit();
    const fit = kv_room.budgetFit(&c.model);
    try testing.expectEqual(@as(?usize, Cliff.fit), fit);
    try testing.expectEqual(@as(usize, Cliff.fit), kv_room.contextCap(1 << 20, false, fit)); // the 1M default
    try testing.expectEqual(@as(usize, Cliff.fit), kv_room.contextCap(131072, false, fit)); // a saved cap past it
    try testing.expectEqual(@as(usize, 40), kv_room.contextCap(40, false, fit)); // a saved cap under it stays
    try testing.expectEqual(@as(usize, 1 << 20), kv_room.contextCap(1 << 20, true, fit)); // --ctx wins
    // a share past nvfp4_after in BF16 goes on in NVFP4 there: it reaches the NVFP4 count
    kv_room.nvfp4_after = 40;
    try testing.expect(kv_room.budgetFit(&c.model).? > Cliff.fit);
    kv_room.nvfp4_after = 131072;
    // no budget: no fit, the context as asked
    rb.current = null;
    try testing.expectEqual(@as(?usize, null), kv_room.budgetFit(&c.model));
    try testing.expectEqual(@as(usize, 1 << 20), kv_room.contextCap(1 << 20, false, null));
}

test "kv fit: at the default context (the fit), a prompt leaving no reply room is refused" {
    var c: Cliff = undefined;
    try c.init();
    defer c.deinit();
    var s = try model_zig.Session.init(testing.allocator, &c.model, null);
    defer s.deinit();
    s.max_context = kv_room.contextCap(1 << 20, false, kv_room.budgetFit(&c.model)); // what serve ships
    try testing.expectEqual(@as(usize, Cliff.fit), s.max_context);
    const p = Cliff.prompt(25);
    const out = try s.generate(testing.allocator, &p, Cliff.default_max, null, .{ .temperature = 0 });
    defer testing.allocator.free(out);
    try testing.expectEqual(Cliff.fit - p.len, out.len); // the context clamps it, finish "length"
    try testing.expect(s.truncated);
    s.forget();
    // the context clamps prompt + horizon to the fit, so the check alone would pass with 2 tokens
    const q = Cliff.prompt(53);
    try testing.expectError(error.ContextTooLargeForMemory, s.generate(testing.allocator, &q, Cliff.default_max, null, .{ .temperature = 0 }));
    try testing.expectEqual(@as(?usize, Cliff.fit - Cliff.horizon / 8), s.last_fit);
}
