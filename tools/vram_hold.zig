//! Hold all but N MB of VRAM so serve tests run under deterministic pressure:
//! `zig build vram-hold -- <free_mb> [<seconds>]` allocates through the HAL until
//! free VRAM is at most free_mb, prints its pid and held MiB, then sleeps. Kill
//! the exact pid to release. 0 seconds: hold until killed.
const std = @import("std");
const hal = @import("zinc").gpu;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next(); // program name
    const free_mb = if (args.next()) |s| try std.fmt.parseInt(u64, s, 10) else 600;
    const secs = if (args.next()) |s| try std.fmt.parseInt(u64, s, 10) else 0;
    if (!hal.Backend.init(0)) {
        std.debug.print("vram-hold: no GPU\n", .{});
        return error.NoGpu;
    }
    defer hal.Backend.shutdown();
    const fallback = hal.Backend.info() orelse return error.NoGpu;
    var held: std.ArrayList(hal.DevPtr) = .empty;
    defer {
        for (held.items) |p| hal.Backend.free(p);
        held.deinit(a);
    }
    const want_free = free_mb << 20;
    // Allocate in 64 MiB chunks until the remainder is at most the target (or an
    // allocation refuses, which is exactly the pressure we want).
    while (true) {
        const cur = hal.Backend.memInfo() orelse break;
        if (cur.free <= want_free) break;
        const chunk = @min(@as(u64, 64) << 20, cur.free - want_free);
        if (chunk == 0) break;
        if (hal.Backend.alloc(@intCast(chunk))) |p| {
            try held.append(a, p);
        } else |_| break;
    }
    const after_free = if (hal.Backend.memInfo()) |mi| mi.free else fallback.vram_free;
    const after_total = if (hal.Backend.memInfo()) |mi| mi.total else fallback.vram_total;
    var bytes: u64 = 0;
    for (held.items) |_| bytes += 64 << 20; // (last chunk may be smaller; report free)
    std.debug.print("vram-hold: pid {d} holding ~{d} MiB, free {d} MiB of {d} MiB (target free {d} MiB)\n", .{
        std.c.getpid(), bytes >> 20, after_free >> 20, after_total >> 20, free_mb,
    });
    if (secs == 0) {
        while (true) init.io.sleep(.fromSeconds(3600), .awake) catch {};
    }
    init.io.sleep(.fromSeconds(@intCast(secs)), .awake) catch {};
}
