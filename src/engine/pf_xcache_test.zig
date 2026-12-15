//! A short chunk's prefill through the VRAM expert cache (B4): with every expert
//! resident (and then two slots a layer), the logits are the device prefill's with the
//! cache off, bit for bit, and hits > 0 proves the path ran. (The GPU trunk's own
//! rounding vs the CPU prefill is ~7e-3 here, so pass 0's oracle is the trunk itself.)
const std = @import("std");
const testing = std.testing;
const mz = @import("model.zig");
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const xcache = @import("xcache.zig");
const bpx = @import("bpx.zig");
const Wide = @import("determinism_test.zig").Wide;
const pfx = @import("pf_xcache.zig");
const sampler = @import("../tok/sampler.zig");

const toks = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79, 17, 250, 99, 4, 61, 7 };

test "short prefill on the VRAM expert cache: same logits bit for bit, hits counted" {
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
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try mz.devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
    const want = try gpa.alloc(f32, 2 * toks.len * V);
    defer gpa.free(want);
    const got = want[toks.len * V ..];
    const hits0 = pfx.hits;
    for (0..4) |pass| {
        if (dev.xc) |x| x.deinit();
        dev.xc = null;
        pfx.override = pass != 3;
        if (pass > 0) dev.xc = (try xcache.XCache.init(gpa, gpu, L, c.num_experts, c.hidden_size, c.moe_inter, if (pass == 2) 2 * L * sb else 0, c.top_k, .{})).?;
        if (pass == 1) for (m.layers, 0..) |*l, li| if (bpx.cacheable(l.moe.bp.?)) try dev.xc.?.makeResident(li, l.moe.bp.?, .experts);
        if (pass == 2) { // fill two slots a layer through the decode path
            var st = try mz.State.init(gpa, m);
            defer st.deinit();
            st.gpu = gpu;
            st.trunk = dev;
            _ = try m.prefill(&st, &toks, false, null);
            try dev.push(&st);
            st.dev = dev;
            _ = try dev.step(m, &st, 42, true, null);
            try dev.pull(&st);
        }
        for (0..2) |k| {
            var st = try mz.State.init(gpa, m);
            defer st.deinit();
            st.gpu = gpu;
            st.trunk = dev;
            st.prefill_chunk = 4096;
            if (k == 0) {
                if (pass == 0) st.trunk = null;
                pfx.override = false;
                const r = (try m.prefill(&st, &toks, true, null)).?;
                @memcpy(want[toks.len * V - V ..][0..V], r[0..V]);
                pfx.override = pass != 3;
            } else {
                const h0 = pfx.hits;
                const r = (try m.prefill(&st, &toks, true, null)).?;
                @memcpy(got[toks.len * V - V ..][0..V], r[0..V]);
                const served = pfx.hits - h0;
                if (pass == 1 or pass == 2) try testing.expect(served > 0) else try testing.expectEqual(@as(u64, 0), served);
            }
        }
        const wa: []const u32 = @ptrCast(want[toks.len * V - V ..][0..V]);
        const ga: []const u32 = @ptrCast(got[toks.len * V - V ..][0..V]);
        if (pass > 0) try testing.expectEqualSlices(u32, wa, ga);
    }
    try testing.expect(pfx.hits > hits0);
    try testing.expect(!gpu.failed);
}

test "prefill lookups do not count as decode cache uses (B4 finding 3)" {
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
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try mz.devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    defer pfx.override = null;
    const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
    const logits = try gpa.alloc(f32, 2 * V); // prefill's last row, as above
    defer gpa.free(logits);
    var gen: [2][8]u32 = undefined;
    // The decode cache's whole bookkeeping after the prompt: LFU counts, LRU recency
    // (used/clock, read by the lru2 policy next fills pick), hit/miss counters, slots.
    const Snap = struct {
        cnt: []f32,
        at: []u32,
        misses: []u8,
        slot_of: []i32,
        owner: []i32,
        used: []u64,
        clock: u64,
        n_cand: usize,
        token: u32,
        hits: u64,
        lookups: u64,
        fills: u64,
        uses: u64,
        res_uses: u64,
        fn take(a: std.mem.Allocator, x: *xcache.XCache) !@This() {
            return .{ .cnt = try a.dupe(f32, x.s.cnt), .at = try a.dupe(u32, x.s.at), .misses = try a.dupe(u8, x.s.misses), .slot_of = try a.dupe(i32, x.s.slot_of), .owner = try a.dupe(i32, x.s.owner), .used = try a.dupe(u64, x.s.used), .clock = x.s.clock, .n_cand = x.s.n_cand, .token = x.s.token, .hits = x.s.hits, .lookups = x.s.lookups, .fills = x.s.fills, .uses = x.uses, .res_uses = x.res_uses };
        }
        fn eq(t: *const @This(), o: *const @This()) !void {
            try testing.expectEqualSlices(f32, t.cnt, o.cnt);
            try testing.expectEqualSlices(u32, t.at, o.at);
            try testing.expectEqualSlices(u8, t.misses, o.misses);
            try testing.expectEqualSlices(i32, t.slot_of, o.slot_of);
            try testing.expectEqualSlices(i32, t.owner, o.owner);
            try testing.expectEqualSlices(u64, t.used, o.used);
            try testing.expectEqual(o.clock, t.clock);
            try testing.expectEqual(o.n_cand, t.n_cand);
            try testing.expectEqual(o.token, t.token);
            try testing.expectEqual(o.hits, t.hits);
            try testing.expectEqual(o.lookups, t.lookups);
            try testing.expectEqual(o.fills, t.fills);
            try testing.expectEqual(o.uses, t.uses);
            try testing.expectEqual(o.res_uses, t.res_uses);
        }
        fn deinit(t: *const @This(), a: std.mem.Allocator) void {
            a.free(t.cnt);
            a.free(t.at);
            a.free(t.misses);
            a.free(t.slot_of);
            a.free(t.owner);
            a.free(t.used);
        }
    };
    var snaps: [2]Snap = undefined;
    for (0..2) |arm| {
        if (dev.xc) |x| x.deinit();
        dev.xc = (try xcache.XCache.init(gpa, gpu, L, c.num_experts, c.hidden_size, c.moe_inter, 2 * L * sb, c.top_k, .{})).?;
        pfx.override = false; // seed the slots through decode, identically in both arms
        {
            var st0 = try mz.State.init(gpa, m);
            defer st0.deinit();
            st0.gpu = gpu;
            st0.trunk = dev;
            _ = try m.prefill(&st0, &toks, false, null);
            try dev.push(&st0);
            st0.dev = dev;
            _ = try dev.step(m, &st0, 42, true, null);
            try dev.pull(&st0);
        }
        // both arms start the prompt from this same seeded cache state
        const seeded = try Snap.take(gpa, dev.xc.?);
        defer seeded.deinit(gpa);
        pfx.override = arm == 1; // B4 on, then off, on the same trunk
        const h0 = pfx.hits;
        var st = try mz.State.init(gpa, m);
        defer st.deinit();
        st.gpu = gpu;
        st.trunk = dev;
        st.prefill_chunk = 4096;
        const r = (try m.prefill(&st, &toks, true, null)).?;
        if (arm == 1) try testing.expect(pfx.hits - h0 > 0); // peek hits ran, not just misses
        @memcpy(logits[arm * V ..][0..V], r[0..V]);
        snaps[arm] = try Snap.take(gpa, dev.xc.?);
        try dev.push(&st);
        st.dev = dev;
        var tok = sampler.argmax(r);
        gen[arm][0] = tok;
        for (1..8) |i| {
            tok = try dev.stepArgmax(m, &st, tok);
            gen[arm][i] = tok;
        }
        st.dev = null;
        try dev.pull(&st);
    }
    defer snaps[0].deinit(gpa);
    defer snaps[1].deinit(gpa);
    try snaps[0].eq(&snaps[1]); // on == off: prefill fed nothing decode counts
    const wa: []const u32 = @ptrCast(logits[0..V]);
    const ga: []const u32 = @ptrCast(logits[V..]);
    try testing.expectEqualSlices(u32, wa, ga);
    try testing.expectEqualSlices(u32, &gen[0], &gen[1]);
    try testing.expect(!gpu.failed);
}
