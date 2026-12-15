//! The decode handoff without copy calls: a get into mapped host memory is a kernel at the
//! end of the segment that writes the floats and then a flag the host spins on; a put from
//! it is a kernel that reads them, launched in the next segment. ZINC_HANDOFF=sync: the
//! copies and stream waits instead (A/B).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;

/// Copies and stream waits, not kernels and a flag.
pub var sync = false;
/// Above this many floats a get takes the copy engine.
pub const max_n = 1 << 14;

pub const Handoff = struct {
    maps: [7]hal.HostRing = @splat(.{}),
    flag: hal.HostRing = .{},
    k: ?[2]hal.Func = null, // k_handoff, k_fetch
    armed: bool = false, // a flag kernel queued and not waited for
    gets: u64 = 0, // gets by flag

    pub fn init() void {
        sync = if (libc.getenv("ZINC_HANDOFF")) |v| std.mem.eql(u8, std.mem.span(v), "sync") else false;
    }

    /// Gets into and puts from `r` (page-locked, mapped) take the kernels.
    pub fn map(h: *Handoff, r: hal.HostRing) void {
        if (r.host_ptr == null) return;
        for (&h.maps) |*m| if (m.host_ptr == null) {
            m.* = r;
            return;
        };
    }

    pub fn unmap(h: *Handoff, r: hal.HostRing) void {
        for (&h.maps) |*m| if (m.host_ptr != null and m.host_ptr == r.host_ptr) {
            m.* = .{};
        };
    }

    pub fn deinit(h: *Handoff) void {
        if (h.flag.host_ptr != null) B.freeHostRing(&h.flag);
    }

    /// The device address of host floats `p` if a mapped ring holds them.
    fn dev(h: *const Handoff, p: []const f32) ?hal.DevPtr {
        if (sync or hal.metal or p.len == 0 or p.len > max_n) return null;
        const a = @intFromPtr(p.ptr);
        for (h.maps) |m| {
            const b = @intFromPtr(m.host_ptr orelse continue);
            if (a >= b and a + p.len * 4 <= b + m.bytes) return m.dev_ptr + (a - b);
        }
        return null;
    }

    fn funcs(h: *Handoff, g: *Gpu) !?[2]hal.Func {
        if (h.k == null) {
            if (h.flag.host_ptr == null) h.flag = B.allocHostRing(64) catch return null;
            h.k = .{ try g.func("k_handoff"), try g.func("k_fetch") };
        }
        return h.k;
    }

    /// get by kernel and flag; false: not mapped, the caller copies.
    pub fn get(h: *Handoff, g: *Gpu, data: []f32, d: hal.DevPtr) !bool {
        const dst = h.dev(data) orelse return false;
        const k = try h.funcs(g) orelse return false;
        const f: *volatile u32 = @ptrCast(@alignCast(h.flag.host_ptr.?));
        if (h.armed) try B.syncStream(g.stream); // an unwaited flag kernel may still write
        f.* = 0;
        var src = d;
        var out = dst;
        var n: u32 = @intCast(data.len);
        var fp = h.flag.dev_ptr;
        var p = [_]?*anyopaque{ &src, &out, &n, &fp };
        try g.launch(k[0], .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, &p);
        h.armed = true;
        try g.segEnd();
        try B.waitFlag(f, g.stream);
        h.armed = false;
        h.gets += 1;
        return true;
    }

    /// Whether gets into (puts from) p take the kernels.
    pub fn mapped(h: *const Handoff, p: []const f32) bool {
        return h.dev(p) != null;
    }

    /// A get in two halves (batch_pp.zig): post queues the kernel that writes data, then
    /// flag `slot` (1..15; get's is 0), and sends the segment; wait spins on that flag.
    /// Other work may be queued between. false: not mapped.
    pub fn post(h: *Handoff, g: *Gpu, data: []f32, d: hal.DevPtr, slot: usize) !bool {
        std.debug.assert(slot > 0 and slot < 16);
        const dst = h.dev(data) orelse return false;
        const k = try h.funcs(g) orelse return false;
        h.flagAt(slot).* = 0;
        var src = d;
        var out = dst;
        var n: u32 = @intCast(data.len);
        var fp = h.flag.dev_ptr + 4 * slot;
        var p = [_]?*anyopaque{ &src, &out, &n, &fp };
        try g.launch(k[0], .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, &p);
        try g.segEnd();
        return true;
    }

    pub fn wait(h: *Handoff, g: *Gpu, slot: usize) !void {
        try B.waitFlag(h.flagAt(slot), g.stream);
        g.trips += 1;
        h.gets += 1;
    }

    fn flagAt(h: *const Handoff, i: usize) *volatile u32 {
        const f: [*]volatile u32 = @ptrCast(@alignCast(h.flag.host_ptr.?));
        return &f[i];
    }

    /// put by kernel (queued in the segment, no copy call); false: not mapped.
    pub fn put(h: *Handoff, g: *Gpu, d: hal.DevPtr, data: []const f32) !bool {
        const src0 = h.dev(data) orelse return false;
        const k = try h.funcs(g) orelse return false;
        var src = src0;
        var dst = d;
        var n: u32 = @intCast(data.len);
        var p = [_]?*anyopaque{ &src, &dst, &n };
        try g.launch(k[1], .{ (n + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
        return true;
    }
};
