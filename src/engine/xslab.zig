//! A VRAM region that grows and shrinks by whole slabs without moving: one reserved address
//! range, slabs of device memory mapped into it back to back (CUDA virtual memory). The base
//! never changes, so kernels and recorded graphs keep their pointers; shrinking unmaps the
//! top slabs (their VRAM goes back at once), growing maps new ones. Without virtual memory
//! support the region is one fixed allocation (`fixed`).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;

pub const Region = struct {
    gpa: std.mem.Allocator,
    base: hal.DevPtr = 0,
    reserved: usize = 0, // bytes of address range
    slab: usize, // bytes a slab (a multiple of the granularity)
    handles: []u64 = &.{}, // [slabs] mapped handle, 0: unmapped
    mapped: usize = 0, // slabs mapped: [0, mapped)
    fixed: bool = false, // one plain allocation: no resizing
    acct: @import("../mem/mem.zig").Vram = .untagged, // the ledger's account

    /// Room for `max` bytes in slabs of about `slab` bytes; `start` bytes mapped now.
    pub fn init(gpa: std.mem.Allocator, max: usize, slab: usize, start: usize) !Region {
        return initFor(.untagged, gpa, max, slab, start);
    }

    /// init, its VRAM counted in ledger account `acct`.
    pub fn initFor(acct: @import("../mem/mem.zig").Vram, gpa: std.mem.Allocator, max: usize, slab: usize, start: usize) !Region {
        const g = B.vmmGranularity();
        if (g == 0 or libc.getenv("ZINC_NO_VMM") != null) {
            var r: Region = .{ .gpa = gpa, .slab = @max(1, start), .fixed = true, .acct = acct };
            if (start > 0) {
                r.base = try B.allocFor(acct, start);
                r.mapped = 1;
            }
            return r;
        }
        const sb = std.mem.alignForward(usize, @max(slab, 1), g);
        const n = std.math.divCeil(usize, @max(max, 1), sb) catch unreachable;
        var r: Region = .{ .gpa = gpa, .slab = sb, .reserved = n * sb, .acct = acct };
        r.handles = try gpa.alloc(u64, n);
        errdefer gpa.free(r.handles);
        @memset(r.handles, 0);
        r.base = try B.vaReserve(r.reserved);
        errdefer B.vaFree(r.base, r.reserved);
        errdefer r.resize(0) catch unreachable; // a refused map keeps the slabs before it
        try r.resize(@min(n, std.math.divCeil(usize, start, sb) catch unreachable));
        return r;
    }

    pub fn deinit(r: *Region) void {
        if (r.fixed) {
            if (r.base != 0) B.free(r.base);
        } else {
            r.resize(0) catch unreachable;
            if (r.base != 0) B.vaFree(r.base, r.reserved);
            r.gpa.free(r.handles);
        }
        r.* = undefined;
    }

    pub fn maxSlabs(r: *const Region) usize {
        return if (r.fixed) r.mapped else r.handles.len;
    }

    /// Bytes usable from base now.
    pub fn bytes(r: *const Region) usize {
        return r.mapped * r.slab;
    }

    /// Map or unmap top slabs to have `n` (at most maxSlabs). The caller makes sure nothing
    /// on the GPU still reads a slab it drops. A refused map leaves the slabs mapped so far.
    pub fn resize(r: *Region, n: usize) !void {
        if (r.fixed) return if (n == r.mapped) {} else error.Fixed;
        const want = @min(n, r.handles.len);
        while (r.mapped > want) {
            r.mapped -= 1;
            B.vmmUnmap(r.base + r.mapped * r.slab, r.slab, r.handles[r.mapped]);
            r.handles[r.mapped] = 0;
        }
        while (r.mapped < want) {
            r.handles[r.mapped] = try B.vmmMapFor(r.acct, r.base + r.mapped * r.slab, r.slab);
            r.mapped += 1;
        }
    }
};

test {
    _ = @import("xslab_test.zig");
}
