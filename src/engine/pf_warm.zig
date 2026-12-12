//! A short prefill's routed experts, read ahead as soon as each layer is routed. A chunk
//! under 256 tokens runs every routed expert on the CPU (moe.batchRouted); on a 16 GB box
//! most of a short prompt's ~90 experts a layer are on the SSD, and the workers waited on
//! page faults one read-around at a time (1211 pipeline audit B4: 2.9 of a 3.1 s TTFT).
//! Helpers ask for every routed expert's pages not yet resident, in the order the workers
//! take them (WILLNEED, 128 KiB a call; tier-moved and cached pages skipped). Reads only:
//! no bit changes. ZINC_PF_WARM=0: off. (pread helpers measured slower on both a plain
//! and a compressed file: zn bench coldread, 233 and 345 ms against 170 and 176.)
const std = @import("std");
const builtin = @import("builtin");
const bpx = @import("bpx.zig");
const math = @import("math.zig");
const filemap = @import("filemap.zig");
const prefetch = @import("prefetch.zig");
const xtier = @import("xtier.zig");

pub const n_threads = 8;
const max_e = 1024;

/// Tests: on or off whatever ZINC_PF_WARM says.
pub var override: ?bool = null;
/// Experts posted to helpers since start (all Warms).
pub var posted: std.atomic.Value(u64) = .init(0);

pub fn onFromEnv() bool {
    if (override) |o| return o;
    const v = std.c.getenv("ZINC_PF_WARM") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// One range's pages [lo, hi) to read (page-aligned, in a registered mapping).
pub const Issue = *const fn (lo: usize, hi: usize) void;

pub const Warm = struct {
    io: std.Io = undefined,
    on: ?bool = null, // null: ZINC_PF_WARM
    started: bool = false,
    issue: Issue = issueFile,
    mu: std.atomic.Mutex = .unlocked,
    seq: std.atomic.Value(u32) = .init(0),
    stopping: std.atomic.Value(bool) = .init(false),
    // the job (under mu): layer li's experts items[head..tail], ascending
    l: bpx.Layer = undefined,
    li: usize = 0,
    items: [max_e]u16 = undefined,
    head: usize = 0,
    tail: usize = 0,
    threads: [n_threads]std.Thread = undefined,
    n: usize = 0,

    /// Layer li (experts l) was routed: its routed experts (the top k of each of n tokens'
    /// logits, [n][E]) are read from now on. Pending experts of an earlier layer are dropped.
    /// Starts the helpers on the first call; nothing if off or the experts are not file-mapped.
    pub fn layer(w: *Warm, io: std.Io, li: usize, l: bpx.Layer, logits: []const f32, n: usize, k: usize) void {
        if (!w.start(io, l)) return;
        var mask: Mask = @splat(0);
        routed(logits, n, k, l.gu.len, &mask);
        w.post(io, li, l, &mask);
    }

    /// layer() for a chosen set of experts (bits of mask).
    pub fn post(w: *Warm, io: std.Io, li: usize, l: bpx.Layer, mask: *const Mask) void {
        if (!w.start(io, l)) return;
        const E = l.gu.len;
        while (!w.mu.tryLock()) std.atomic.spinLoopHint();
        w.l = l;
        w.li = li;
        w.head = 0;
        w.tail = 0;
        for (0..E) |e| if (mask[e / 64] >> @intCast(e % 64) & 1 != 0) {
            w.items[w.tail] = @intCast(e);
            w.tail += 1;
        };
        const n = w.tail;
        w.mu.unlock();
        _ = posted.fetchAdd(n, .monotonic);
        _ = w.seq.fetchAdd(1, .release);
        w.io.futexWake(u32, &w.seq.raw, std.math.maxInt(u32));
    }

    fn start(w: *Warm, io: std.Io, l: bpx.Layer) bool {
        if (w.started) return w.n > 0;
        w.started = true;
        if (builtin.os.tag != .linux or l.gu.len == 0 or l.gu.len > max_e) return false;
        if (filemap.lookup(@intFromPtr(l.gu[0].data)) == null) return false; // in RAM: nothing to read
        if (xtier.current) |t| if (t.resident.load(.acquire) >= t.total) return false; // all moved in
        if (!(w.on orelse onFromEnv())) return false;
        w.io = io;
        for (&w.threads) |*t| {
            t.* = std.Thread.spawn(.{}, worker, .{w}) catch break;
            w.n += 1;
        }
        return w.n > 0;
    }

    /// Joins the helpers (pending experts dropped); safe if never started.
    pub fn stop(w: *Warm) void {
        if (w.n == 0) return;
        w.stopping.store(true, .release);
        _ = w.seq.fetchAdd(1, .release);
        w.io.futexWake(u32, &w.seq.raw, std.math.maxInt(u32));
        for (w.threads[0..w.n]) |t| t.join();
        w.n = 0;
    }

    fn take(w: *Warm) ?struct { l: bpx.Layer, li: usize, e: u32 } {
        while (!w.mu.tryLock()) std.atomic.spinLoopHint();
        defer w.mu.unlock();
        if (w.head == w.tail) return null;
        w.head += 1;
        return .{ .l = w.l, .li = w.li, .e = w.items[w.head - 1] };
    }

    // Default priority, not prio.helper: the workers wait on these reads.
    fn worker(w: *Warm) void {
        while (!w.stopping.load(.acquire)) {
            const s = w.seq.load(.acquire);
            if (w.take()) |j| {
                expert(w.issue, j.l, j.li, j.e);
                continue;
            }
            w.io.futexWaitUncancelable(u32, &w.seq.raw, s);
        }
    }
};

pub const Mask = [max_e / 64]u64;

/// The experts the top k of n tokens' logits choose, as bits (moe.route's choice).
pub fn routed(logits: []const f32, n: usize, k: usize, E: usize, mask: *Mask) void {
    if (n * k >= 8 * E) { // every expert, all but surely: skip the selection
        for (0..E) |e| mask[e / 64] |= @as(u64, 1) << @intCast(e % 64);
        return;
    }
    var sel: [64]u32 = undefined;
    for (0..n) |t| {
        math.selectTopK(logits[t * E ..][0..E], sel[0..k]);
        for (sel[0..k]) |e| mask[e / 64] |= @as(u64, 1) << @intCast(e % 64);
    }
}

/// Expert e of layer li: its pages not resident, through issue. A tier-hot expert's
/// pages are anonymous: a read of the file would fetch them from the disk for nothing.
pub fn expert(issue: Issue, l: bpx.Layer, li: usize, e: u32) void {
    if (xtier.current) |t| {
        const ne = t.layers[0].gu.len;
        if (li < t.layers.len and t.layers[li].gu.ptr == l.gu.ptr and @atomicLoad(bool, &t.hot[li * ne + e], .monotonic)) return;
    }
    var rs: [4][]const u8 = undefined;
    _ = prefetch.ranges(l, &.{e}, &rs);
    for (rs) |r| cold(issue, r);
}

/// issue() each run of r's pages that mincore says are not resident.
fn cold(issue: Issue, r: []const u8) void {
    if (builtin.os.tag != .linux or r.len == 0) return;
    const pg = std.heap.pageSize();
    const lo = std.mem.alignBackward(usize, @intFromPtr(r.ptr), pg);
    const hi = std.mem.alignForward(usize, @intFromPtr(r.ptr) + r.len, pg);
    var vec: [256]u8 = undefined;
    var run: ?usize = null; // start of the current non-resident run
    var p = lo;
    while (p < hi) {
        const np = @min(vec.len, (hi - p) / pg);
        if (std.os.linux.errno(std.os.linux.mincore(@ptrFromInt(p), np * pg, &vec)) != .SUCCESS) @memset(vec[0..np], 0);
        for (vec[0..np], 0..) |v, i| {
            const a = p + i * pg;
            if (v & 1 == 0) {
                if (run == null) run = a;
            } else if (run) |s| {
                issue(s, a);
                run = null;
            }
        }
        p += np * pg;
    }
    if (run) |s| issue(s, hi);
}

fn issueFile(lo: usize, hi: usize) void {
    if (builtin.os.tag == .linux) filemap.eachChunk(lo, hi, {}, adviseChunk);
}

fn adviseChunk(_: void, fd: c_int, off: usize, len: usize) void {
    _ = std.os.linux.fadvise(fd, @intCast(off), @intCast(len), std.os.linux.POSIX_FADV.WILLNEED);
}

test {
    _ = @import("pf_warm_test.zig");
}
