//! The RAM ledger against the kernel: what the accounts take shows in RssAnon (+ VmSwap), so
//! `runtime` (RssAnon less the accounts) holds still while they grow.
const std = @import("std");
const testing = std.testing;
const mem = @import("mem.zig");
const pages = @import("../kv/pages.zig");
const engine = @import("../engine/model.zig");
const RowCache = @import("../engine/ple_cache.zig").RowCache;

extern "c" fn malloc_trim(pad: usize) c_int;

fn anonSum() u64 {
    var n: u64 = 0;
    for (std.enums.values(mem.Ram)) |a| {
        const h = mem.ramHeld(a);
        if (h.anon) n += h.bytes;
    }
    return n;
}

fn resident() u64 {
    const p = mem.procAnon();
    return p.rss_anon.? + (p.swap orelse 0);
}

test "RAM ledger: KV pages, PLE rows and states the accounts count show in RssAnon" {
    const builtin = @import("builtin");
    if (builtin.os.tag != .linux or builtin.abi.isMusl()) return @import("../testkit.zig").skip("RssAnon and malloc_trim: glibc Linux", .{});
    const a = std.heap.c_allocator; // serve's allocator in a release build
    var ckpt = engine.Checkpoint.init(a);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var m = try engine.Model.init(a, &ckpt, engine.testdata.config);
    defer m.deinit();
    _ = malloc_trim(0); // freed heap goes back first, so new bytes must come from the kernel
    const r0 = resident();
    const l0 = anonSum();

    var rows = pages.Rows.init(4096); // 1 MiB pages: 64 MiB of KV
    defer rows.deinit(a);
    for (0..16384) |t| @memset(try rows.put(a, t), 1);
    const c = (try RowCache.create(32 << 20, 4096, 0)).?; // PLE rows a page each, half filled
    defer c.destroy();
    var row: [4096]u8 = @splat(7);
    for (0..4096) |r| c.put(r, &row);
    var sts: [8]engine.State = undefined;
    for (&sts) |*st| st.* = try engine.State.init(a, &m);
    defer for (&sts) |*st| st.deinit();

    const r1 = resident();
    const l1 = anonSum();
    const took = l1 - l0;
    const grew = r1 -| r0;
    // what the accounts do not see: page headers, the cache's tag sets, allocator slack
    const tol = (2 << 20) + took / 50;
    std.debug.print("ledger: accounts took {d} B, RssAnon+swap grew {d} B (tolerance {d})\n", .{ took, grew, tol });
    try testing.expect(took > 64 << 20);
    try testing.expect(@max(took, grew) - @min(took, grew) <= tol);
}
