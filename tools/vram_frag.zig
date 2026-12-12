//! Fragmentation probe: allocate `count` blocks of `hole_mb`, free every other
//! one (isolated holes: kept neighbours pin them apart), then try the grow the
//! way free-then-realloc does, and the alloc-before-free way.
//! `zig build bench-vram-frag -- [hole_mb] [grow_mb] [count]`
//! Exit 0: the grow fit. Exit 1: refused while total free covered it.
const std = @import("std");
const hal = @import("zinc").gpu;

fn freeMb() u64 {
    return if (hal.Backend.memInfo()) |m| m.free >> 20 else 0;
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();
    const hole_mb: u64 = if (args.next()) |s| try std.fmt.parseInt(u64, s, 10) else 32;
    const grow_mb: u64 = if (args.next()) |s| try std.fmt.parseInt(u64, s, 10) else 96;
    const count: usize = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else 48;
    if (!hal.Backend.init(0)) {
        std.debug.print("vram-frag: no GPU\n", .{});
        return error.NoGpu;
    }
    defer hal.Backend.shutdown();
    const base = freeMb();
    var ptrs: std.ArrayList(hal.DevPtr) = .empty;
    defer ptrs.deinit(a);
    const hole = hole_mb << 20;
    for (0..count) |i| {
        const p = hal.Backend.alloc(hole) catch |e| {
            // ran out of free VRAM mid-churn: that itself bounds the probe
            std.debug.print("vram-frag: churn alloc {d} refused ({s}); free {d} MiB\n", .{ i, @errorName(e), freeMb() });
            return std.process.exit(2);
        };
        try ptrs.append(a, p);
    }
    // isolated holes: free even blocks, kept odd blocks pin them apart
    for (ptrs.items, 0..) |p, i| {
        if (i % 2 == 0) hal.Backend.free(p);
    }
    const grow = grow_mb << 20;
    const before = freeMb();
    var held: hal.DevPtr = 0;
    if (before > grow_mb + 2 * hole_mb) {
        // squeeze the slack away: hold the rest so only the holes remain free
        held = hal.Backend.alloc((before - grow_mb - hole_mb) << 20) catch 0;
        const held_mb: u64 = if (held != 0) before - grow_mb - hole_mb else 0;
        std.debug.print("vram-frag: squeezed slack, held {d} MiB, free {d} MiB\n", .{ held_mb, freeMb() });
    }
    // free-then-realloc, as the old reserve did for a kept block freed just before
    hal.Backend.free(ptrs.items[1]);
    const after = freeMb();
    if (hal.Backend.alloc(grow)) |p| {
        hal.Backend.free(p);
        if (held != 0) hal.Backend.free(held);
        std.debug.print("vram-frag: grow {d} MiB fit; free {d} MiB before, {d} MiB after freeing one block (base free {d} MiB)\n", .{ grow_mb, before, after, base });
        return;
    } else |e| {
        if (held != 0) hal.Backend.free(held);
        hal.noteGrowFail("vram_frag.grow", grow);
        std.debug.print("vram-frag: grow {d} MiB refused ({s}); free {d} MiB before, {d} MiB after; holes {d} MiB, kept blocks pin them\n", .{ grow_mb, @errorName(e), before, after, hole_mb });
        return std.process.exit(1);
    }
}
