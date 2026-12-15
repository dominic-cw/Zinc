//! When the experts' RAM cannot be page-locked, pieces go up through two pinned buffers that
//! a thread fills, so the main thread never copies (memcpy ~10 GB/s against PCIe's ~24).
//! A non-resident piece is read with N pread helpers (B1: 1 fault thread 0.1-2.2 GB/s,
//! 8 pread helpers 5.6-6.5 GB/s); resident pieces keep the mapped memcpy.
const std = @import("std");
const builtin = @import("builtin");
const prio = @import("../gov/prio.zig");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;

const chunk = 8 << 20;
const ring = 64; // jobs in flight at most (xpf.max_ring)
const max_tasks = 256;

/// A piece: wait for `free` on the copy stream, copy each src to its dst, record `done`.
pub const Seg = struct { src: []const u8, dst: hal.DevPtr };
pub const Job = struct { segs: []const Seg, free: hal.Event, done: hal.Event };

/// Helpers a fill: IO is the queue depth, so threads ~ CPUs (128 MB ahead on an NVMe
/// reaches device rate at ~8), clamped 1..8; ZINC_STAGE_HELPERS overrides (0: mapped).
pub fn helperCount(cpus: usize) usize {
    if (std.c.getenv("ZINC_STAGE_HELPERS")) |v| {
        const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return 8;
        return @min(8, n); // same clamp as the default: helpers spawn into an 8-slot table
    }
    return @min(8, @max(1, cpus));
}

const Task = struct { fd: c_int, off: usize, dst: usize, len: usize };
const Piece = struct { fd: c_int, off: usize, hi: usize };

/// Fill each seg's host dst (dst is a host pointer here) from its src. mincore splits each
/// seg into resident runs (mapped memcpy) and cold runs (pread helpers, page-sized units
/// so one thread reads 8 MB pieces scattered over the seg). Bytes identical either way.
pub fn stagePieces(s: *Stager, segs: []const Seg) !void {
    if (s.stop.load(.acquire)) return error.Cancelled;
    if (builtin.os.tag != .linux or s.nhelp == 0) {
        for (segs) |sg| {
            const dst: [*]u8 = @ptrFromInt(@as(usize, @intCast(sg.dst)));
            @memcpy(dst[0..sg.src.len], sg.src);
            _ = s.map_bytes.fetchAdd(sg.src.len, .monotonic);
        }
        return;
    }
    const linux = std.os.linux;
    const filemap = @import("filemap.zig");
    const pg = std.heap.pageSize();
    var tasks: [max_tasks]Task = undefined;
    var nt: usize = 0;
    var vec: [256]u8 = undefined;
    for (segs) |sg| {
        const lo = @intFromPtr(sg.src.ptr);
        const hi = lo + sg.src.len;
        const dst0: usize = @as(usize, @intCast(sg.dst));
        var pa = std.mem.alignBackward(usize, lo, pg);
        const pend = std.mem.alignForward(usize, hi, pg);
        var run_lo: ?usize = null;
        var run_pc: ?Piece = null;
        var run_hi: usize = 0;
        const flush = struct {
            fn f(ts: []Task, ntp: *usize, rlo: *?usize, rpc: *?Piece, rhi: *usize, d0: usize, lo2: usize, hi2: usize) void {
                const a0 = rlo.* orelse return;
                const pc = rpc.*.?;
                const a = @max(a0, lo2);
                const b = @min(rhi.*, hi2);
                if (b > a and ntp.* < max_tasks) {
                    ts[ntp.*] = .{ .fd = pc.fd, .off = pc.off + (a - a0), .dst = d0 + (a - lo2), .len = b - a };
                    ntp.* += 1;
                }
                rlo.* = null;
                rpc.* = null;
            }
        };
        while (pa < pend) {
            const np = @min(vec.len, (pend - pa) / pg);
            if (linux.errno(linux.mincore(@ptrFromInt(pa), np * pg, &vec)) != .SUCCESS) @memset(vec[0..np], 1);
            for (vec[0..np]) |v| {
                const p = pa;
                pa += pg;
                if (v & 1 != 0) {
                    flush.f(&tasks, &nt, &run_lo, &run_pc, &run_hi, dst0, lo, hi);
                    continue;
                }
                const pc = filemap.piece(p) orelse {
                    flush.f(&tasks, &nt, &run_lo, &run_pc, &run_hi, dst0, lo, hi);
                    continue;
                };
                if (run_lo != null and run_pc.?.fd == pc.fd and p == run_hi and pc.off == run_pc.?.off + (p - run_lo.?)) {
                    // same file, contiguous: keep coalescing
                } else {
                    // resident page, or a new piece (mapping boundary): flush first
                    flush.f(&tasks, &nt, &run_lo, &run_pc, &run_hi, dst0, lo, hi);
                    run_lo = p;
                    run_pc = .{ .fd = pc.fd, .off = pc.off, .hi = pc.hi };
                }
                run_hi = p + pg;
                // split long runs so helpers share the load (8 MB units)
                if (run_hi - run_lo.? >= (8 << 20)) flush.f(&tasks, &nt, &run_lo, &run_pc, &run_hi, dst0, lo, hi);
            }
            flush.f(&tasks, &nt, &run_lo, &run_pc, &run_hi, dst0, lo, hi);
        }
        flush.f(&tasks, &nt, &run_lo, &run_pc, &run_hi, dst0, lo, hi);
    }
    if (nt == 0) {
        for (segs) |sg| {
            const dst: [*]u8 = @ptrFromInt(@as(usize, @intCast(sg.dst)));
            @memcpy(dst[0..sg.src.len], sg.src);
            _ = s.map_bytes.fetchAdd(sg.src.len, .monotonic);
        }
        return;
    }
    var failed = std.atomic.Value(bool).init(false);
    var next = std.atomic.Value(usize).init(0);
    const work = struct {
        fn run(s2: *Stager, ts: []const Task, nx: *std.atomic.Value(usize), nn: usize, fail: *std.atomic.Value(bool)) void {
            _ = prio.set(.helper);
            const linux2 = std.os.linux;
            while (true) {
                const k = nx.fetchAdd(1, .monotonic);
                if (k >= nn) return;
                const t = ts[k];
                var off = t.off;
                var left = t.len;
                var at = t.dst;
                while (left > 0) {
                    if (s2.stop.load(.acquire)) return;
                    const buf: [*]u8 = @ptrFromInt(at);
                    const got = linux2.pread(t.fd, buf, @min(left, 1 << 20), @intCast(off));
                    if (linux2.errno(got) == .INTR) continue; // a signal: retry, not a read failure
                    if (linux2.errno(got) != .SUCCESS or got == 0) {
                        fail.store(true, .release);
                        return;
                    }
                    off += @intCast(got);
                    at += @intCast(got);
                    left -= @intCast(got);
                }
                _ = s2.pread_bytes.fetchAdd(t.len, .monotonic);
            }
        }
    };
    const nh = @max(1, @min(8, s.nhelp, nt)); // the table holds 8: a larger nhelp must not index past it
    var threads: [16]?std.Thread = @splat(null);
    var spawned: usize = 0;
    for (0..nh) |i| {
        threads[i] = std.Thread.spawn(.{}, work.run, .{ s, tasks[0..nt], &next, nt, &failed }) catch null;
        if (threads[i] != null) spawned += 1;
    }
    if (spawned == 0) work.run(s, tasks[0..nt], &next, nt, &failed);
    _ = s.helpers.fetchAdd(spawned, .monotonic);
    for (threads) |t| if (t) |th| th.join();
    if (s.stop.load(.acquire)) return error.Cancelled;
    if (failed.load(.acquire)) return error.ReadFail;
    for (segs) |sg| {
        const dst: [*]u8 = @ptrFromInt(@as(usize, @intCast(sg.dst)));
        var covered: [max_tasks][2]usize = undefined;
        var nc: usize = 0;
        for (tasks[0..nt]) |t| {
            const base = @intFromPtr(dst);
            if (t.dst >= base and t.dst < base + sg.src.len and nc < covered.len) {
                covered[nc] = .{ t.dst - base, @min(sg.src.len, t.dst - base + t.len) };
                nc += 1;
            }
        }
        var cur: usize = 0;
        for (covered[0..nc]) |c| {
            if (cur < c[0]) {
                @memcpy(dst[cur..c[0]], sg.src[cur..c[0]]);
                _ = s.map_bytes.fetchAdd(c[0] - cur, .monotonic);
            }
            cur = @max(cur, c[1]);
        }
        if (cur < sg.src.len) {
            @memcpy(dst[cur..], sg.src[cur..]);
            _ = s.map_bytes.fetchAdd(sg.src.len - cur, .monotonic);
        }
    }
}

pub const Stager = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    copy: hal.Stream,
    bufs: [2]hal.HostRing = .{ .{}, .{} },
    ev: [2]hal.Event = .{ null, null },
    jobs: [ring]Job = undefined,
    segs: []Seg = &.{}, // [ring][max_seg]: each job's own copy
    max_seg: usize = 0,
    pushed: std.atomic.Value(u32) = .init(0),
    recorded: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    step: usize = chunk, // bytes a buffer fill (tests make it small)
    nhelp: usize = 0, // pread helpers a fill (init sets it; tests set it directly)
    pread_bytes: std.atomic.Value(usize) = .init(0),
    map_bytes: std.atomic.Value(usize) = .init(0),
    helpers: std.atomic.Value(usize) = .init(0),
    scratch: []u8 = &.{}, // helpers' coalescing buffer (unused: tasks pread into dst)

    pub fn init(gpa: std.mem.Allocator, io: std.Io, copy: hal.Stream, max_seg: usize) !*Stager {
        const s = try gpa.create(Stager);
        s.* = .{ .gpa = gpa, .io = io, .copy = copy, .max_seg = max_seg };
        errdefer s.deinit();
        s.segs = try gpa.alloc(Seg, ring * max_seg);
        for (&s.bufs, &s.ev) |*b, *e| {
            b.* = try B.allocHostRing(chunk);
            e.* = B.createEvent() orelse return error.GpuEventFailed;
        }
        s.nhelp = helperCount(std.Thread.getCpuCount() catch 8);
        s.thread = try std.Thread.spawn(.{}, run, .{s});
        return s;
    }

    pub fn deinit(s: *Stager) void {
        if (s.thread) |t| {
            s.stop.store(true, .release);
            _ = s.pushed.fetchAdd(1, .release); // wakes a wait on the old count
            s.io.futexWake(u32, &s.pushed.raw, 1);
            t.join();
        }
        B.syncStream(s.copy) catch {};
        for (&s.bufs, s.ev) |*b, e| {
            if (b.host_ptr != null) B.freeHostRing(b);
            if (e != null) B.destroyEvent(e);
        }
        s.gpa.free(s.segs);
        s.gpa.destroy(s);
    }

    /// Queue a job (its free event already recorded); returns its number.
    pub fn push(s: *Stager, j: Job) u32 {
        const n = s.pushed.load(.monotonic);
        const own = s.segs[n % ring * s.max_seg ..][0..j.segs.len];
        @memcpy(own, j.segs);
        s.jobs[n % ring] = .{ .segs = own, .free = j.free, .done = j.done };
        s.pushed.store(n + 1, .release);
        s.io.futexWake(u32, &s.pushed.raw, 1);
        return n;
    }

    /// Until job `n`'s done event is recorded.
    pub fn wait(s: *Stager, n: u32) !void {
        while (true) {
            const r = s.recorded.load(.acquire);
            if (r > n) break;
            s.io.futexWaitUncancelable(u32, &s.recorded.raw, r);
        }
        if (s.failed.load(.acquire)) return error.GpuTransferFailed;
    }

    fn run(s: *Stager) void {
        _ = prio.set(.helper);
        var done: u32 = 0;
        var hb: usize = 0;
        while (true) {
            while (s.pushed.load(.acquire) == done) s.io.futexWaitUncancelable(u32, &s.pushed.raw, done);
            if (s.stop.load(.acquire)) return;
            s.one(s.jobs[done % ring], &hb) catch s.failed.store(true, .release);
            done += 1;
            s.recorded.store(done, .release);
            s.io.futexWake(u32, &s.recorded.raw, std.math.maxInt(u32));
        }
    }

    fn one(s: *Stager, j: Job, hb: *usize) !void {
        try B.waitEvent(s.copy, j.free);
        for (j.segs) |sg| {
            const src = sg.src;
            const dst = sg.dst;
            var off: usize = 0;
            while (off < src.len) {
                const n = @min(s.step, chunk, src.len - off);
                try B.syncEvent(s.ev[hb.*]); // that buffer's last upload is done
                const buf: [*]u8 = @ptrCast(s.bufs[hb.*].host_ptr.?);
                try stageFill(s, src[off..][0..n], buf[0..n]);
                try B.upload(dst + off, buf[0..n], s.copy);
                try B.recordEvent(s.ev[hb.*], s.copy);
                hb.* ^= 1;
                off += n;
            }
        }
        try B.recordEvent(j.done, s.copy);
    }

    /// One step of src into a pinned buffer: cold pages by pread helpers, resident
    /// pages by the mapped memcpy (the two staging buffers stay the upload path).
    fn stageFill(s: *Stager, src: []const u8, dst: []u8) !void {
        const sg = [_]Seg{.{ .src = src, .dst = @as(hal.DevPtr, @intCast(@intFromPtr(dst.ptr))) }};
        try stagePieces(s, &sg);
    }
};
