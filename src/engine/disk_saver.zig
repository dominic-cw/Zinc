//! disk_cache saves off the scheduler's thread (server/scheduler.zig owns one). `offer`
//! forks the end-of-prompt state there (KV pages shared, the recurrent state copied) and
//! one helper thread writes the file. One save at a time, at most one a `gap_ns`: a turn
//! that comes while one is in flight or too soon is skipped. disk_cache.load takes any
//! saved prefix, so an older file still resumes; conv_store files idle, evicted and
//! stopped conversations whole. While a save is in flight its fork holds that state's KV
//! pages and a copy of its recurrent state (outside the slots' budget).
//!
//! `offerSpill` is the conv_store twin for prefix-cache evictions: it clones the entry's
//! snapshot (KV forked, copies copied) on the caller's thread and queues it for the same
//! helper, bounded at 16 pending: past that the spill is dropped (a later hit re-writes
//! it). `stop` drains the queue (a save overruns a stop only for as long as its tmpfile
//! write checks shutdown), so crash safety is the same tmp+rename as a synchronous save.
const std = @import("std");
const disk_cache = @import("disk_cache.zig");
const conv_store = @import("conv_store.zig");
const shutdown = @import("../sys/shutdown.zig");

/// Where a finished spill's figures go (prefix_cache.zig's Cost): a one-figure mailbox,
/// filled on the helper only while empty, emptied by the scheduler's take, so a figure's
/// bytes and time are always one spill's (two stores could pair one's bytes with another's).
pub const CostSink = struct {
    bytes: std.atomic.Value(u64) = .init(0),
    ns: std.atomic.Value(u64) = .init(0), // 0: empty
    pub fn note(s: *CostSink, bytes: u64, ns: u64) void {
        if (ns == 0 or s.ns.load(.acquire) != 0) return;
        s.bytes.store(bytes, .monotonic);
        s.ns.store(ns, .release);
    }
    /// The figure noted (bytes, ns), if any; empties the sink.
    pub fn take(s: *CostSink) ?[2]u64 {
        const ns = s.ns.load(.acquire);
        if (ns == 0) return null;
        const b = s.bytes.load(.monotonic);
        s.ns.store(0, .release);
        return .{ b, ns };
    }
};
const Snapshot = @import("snapshot.zig").Snapshot;
const State = @import("state.zig").State;

pub const Saver = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    /// Fewest ns between two saves' starts: a crash loses at most this much of a conversation.
    gap_ns: u64 = 5 * 60 * std.time.ns_per_s,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    thread: ?std.Thread = null,
    // under mutex: offer puts a job, the helper takes it; busy until it is written
    job: ?Job = null,
    busy: bool = false,
    stopped: bool = false,
    // under mutex: offerSpill appends, the helper drains FIFO; pending counts both
    // queued and in-flight spills (bounded at spill_max)
    spills: std.ArrayList(Spill) = .empty,
    pending: usize = 0,
    /// Most spills queued at once (a queued one holds a forked snapshot).
    spill_max: usize = 16,
    /// and their entries' bytes (copies + KV), under mutex: a queued clone keeps its
    /// recurrent-state copy and the KV pages eviction meant to free. One always fits.
    spill_bytes: u64 = 0,
    spill_max_bytes: u64 = 1 << 30,
    /// The spill store the helper writes to (set by the scheduler/serve).
    store: ?*conv_store.Store = null,
    /// Called after a finished spill, on the helper, with its bytes and wall time.
    on_spill: ?SpillHook = null,
    last_ns: std.atomic.Value(u64) = .init(0), // when the last save was taken
    saves: std.atomic.Value(u64) = .init(0),
    skipped: std.atomic.Value(u64) = .init(0),
    failed: std.atomic.Value(u64) = .init(0),
    fork_ns: std.atomic.Value(u64) = .init(0), // the last fork, on offer's thread

    const Job = struct { snap: Snapshot, tokens: []u32, dir: []u8, variant: u64 };
    const Spill = struct { snap: Snapshot, tokens: []u32, bytes: u64, prune_shorter: bool = false };

    pub const SpillHook = struct { ctx: *anyopaque, f: *const fn (*anyopaque, u64, u64) void };

    pub fn init(gpa: std.mem.Allocator, io: std.Io) Saver {
        return .{ .gpa = gpa, .io = io };
    }

    /// Save `st`, which consumed exactly `tokens`, into `dir` on the helper, unless a save
    /// is in flight or the last began under gap_ns ago. Never waits for a write.
    pub fn offer(s: *Saver, st: *State, tokens: []const u32, dir: []const u8, variant: u64) void {
        if (!disk_cache.eligible(st, tokens)) return;
        const t0 = now(s.io);
        const last = s.last_ns.load(.acquire);
        if (last != 0 and t0 -% last < s.gap_ns) return s.skip();
        s.mutex.lockUncancelable(s.io);
        const ok = !s.busy and !s.stopped;
        if (ok) s.busy = true;
        s.mutex.unlock(s.io);
        if (!ok) return s.skip();
        var job = s.fork(st, tokens, dir, variant) catch return s.idle();
        s.fork_ns.store(now(s.io) - t0, .monotonic);
        s.mutex.lockUncancelable(s.io);
        if (s.thread == null and !s.stopped) s.thread = std.Thread.spawn(.{}, run, .{s}) catch null;
        if (s.thread == null) {
            s.mutex.unlock(s.io);
            s.free(&job);
            return s.idle();
        }
        s.job = job;
        s.last_ns.store(t0, .release);
        s.cond.signal(s.io);
        s.mutex.unlock(s.io);
    }

    fn fork(s: *Saver, st: *State, tokens: []const u32, dir: []const u8, variant: u64) !Job {
        var snap = try Snapshot.init(s.gpa, st);
        errdefer snap.deinit();
        try snap.save(st);
        const t = try s.gpa.dupe(u32, tokens);
        errdefer s.gpa.free(t);
        return .{ .snap = snap, .tokens = t, .dir = try s.gpa.dupe(u8, dir), .variant = variant };
    }

    /// Queue a prefix-cache eviction's spill for the helper: `snap` is cloned (KV pages
    /// forked, recurrent state copied) on this thread, never written here. false when
    /// the queue is full or stopped (the caller drops the spill and frees its entry).
    /// `bytes` is the entry's size in bytes (Cost learns from finished spills).
    pub fn offerSpill(s: *Saver, snap: *const Snapshot, tokens: []const u32, bytes: u64, prune_shorter: bool) bool {
        s.mutex.lockUncancelable(s.io);
        const ok = s.roomFor(bytes);
        s.mutex.unlock(s.io);
        if (!ok) return false;
        var job = s.cloneSpill(snap, tokens, bytes, prune_shorter) catch return false;
        s.mutex.lockUncancelable(s.io);
        if (!s.roomFor(bytes)) {
            s.mutex.unlock(s.io);
            s.freeSpill(&job);
            return false;
        }
        s.spills.append(s.gpa, job) catch {
            s.mutex.unlock(s.io);
            s.freeSpill(&job);
            return false;
        };
        s.pending += 1;
        s.spill_bytes += bytes;
        if (s.thread == null) s.thread = std.Thread.spawn(.{}, run, .{s}) catch null;
        if (s.thread == null) {
            s.pending -= 1;
            s.spill_bytes -= bytes;
            _ = s.spills.orderedRemove(s.spills.items.len - 1);
            s.mutex.unlock(s.io);
            s.freeSpill(&job);
            return false;
        }
        s.cond.signal(s.io);
        s.mutex.unlock(s.io);
        return true;
    }

    /// Under mutex: a spill of `bytes` may queue now.
    fn roomFor(s: *Saver, bytes: u64) bool {
        return !s.stopped and s.pending < s.spill_max and (s.pending == 0 or s.spill_bytes + bytes <= s.spill_max_bytes);
    }

    /// The queue takes no more spills now (prefix_cache.zig's idle release waits for room).
    pub fn full(s: *Saver) bool {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        return s.stopped or s.pending >= s.spill_max or (s.pending > 0 and s.spill_bytes >= s.spill_max_bytes);
    }

    fn cloneSpill(s: *Saver, snap: *const Snapshot, tokens: []const u32, bytes: u64, prune_shorter: bool) !Spill {
        var c = try snap.clone(s.gpa);
        errdefer c.deinit();
        const t = try s.gpa.dupe(u32, tokens);
        errdefer s.gpa.free(t);
        return .{ .snap = c, .tokens = t, .bytes = bytes, .prune_shorter = prune_shorter };
    }

    fn freeSpill(s: *Saver, j: *Spill) void {
        j.snap.deinit();
        s.gpa.free(j.tokens);
    }

    fn free(s: *Saver, j: *Job) void {
        j.snap.deinit();
        s.gpa.free(j.tokens);
        s.gpa.free(j.dir);
    }

    fn skip(s: *Saver) void {
        _ = s.skipped.fetchAdd(1, .monotonic);
    }

    fn idle(s: *Saver) void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        s.busy = false;
        s.cond.broadcast(s.io);
    }

    fn run(s: *Saver) void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        while (true) {
            while (s.job == null and s.spills.items.len == 0 and !s.stopped) s.cond.waitUncancelable(s.io, &s.mutex);
            if (s.job) |j0| {
                s.job = null;
                var j = j0;
                s.mutex.unlock(s.io);
                if (disk_cache.write(s.io, s.gpa, j.dir, &j.snap, j.tokens, j.variant)) |_| {
                    _ = s.saves.fetchAdd(1, .monotonic);
                } else |_| _ = s.failed.fetchAdd(1, .monotonic);
                s.free(&j);
                s.mutex.lockUncancelable(s.io);
                s.busy = false;
                s.cond.broadcast(s.io);
                continue;
            }
            if (s.spills.items.len > 0) {
                var sp = s.spills.orderedRemove(0);
                s.mutex.unlock(s.io);
                const t0 = now(s.io);
                // written, or a file already there touched (no disk figure: a touch is not
                // a write, and its microseconds would read as TB/s); an error is a failure
                const wrote: ?bool = if (s.store) |st| (if (sp.prune_shorter) st.saveSpillWrote(&sp.snap, sp.tokens) else st.saveKeepWrote(&sp.snap, sp.tokens)) catch null else null;
                if (wrote) |w| {
                    _ = s.saves.fetchAdd(1, .monotonic);
                    if (w) if (s.on_spill) |h| h.f(h.ctx, sp.bytes, now(s.io) -% t0);
                } else _ = s.failed.fetchAdd(1, .monotonic);
                s.freeSpill(&sp);
                s.mutex.lockUncancelable(s.io);
                s.pending -= 1;
                s.spill_bytes -= sp.bytes;
                s.cond.broadcast(s.io);
                continue;
            }
            if (s.stopped) return;
        }
    }

    /// Wait for the save in flight, if any.
    pub fn wait(s: *Saver) void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        while (s.busy or s.pending > 0) s.cond.waitUncancelable(s.io, &s.mutex);
    }

    /// Free the queue's backing store (after stop; any spill left is freed unfetched).
    pub fn deinit(s: *Saver) void {
        for (s.spills.items) |*sp| s.freeSpill(sp);
        s.spills.deinit(s.gpa);
    }

    /// True once a stop has closed the queue (spills then offer false and the caller
    /// saves synchronously; see prefix_cache.zig's spillOut).
    pub fn isStopped(s: *Saver) bool {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        return s.stopped;
    }

    /// Refuse new saves, let the one in flight end (a stop cuts it short: disk_cache
    /// checks), join the helper. Idempotent.
    /// A signal stop (serve: the watchdog exits 5 s after it) drops the queued spills
    /// unwritten (a cache: their prefixes prefill again) so the conversations' saves get
    /// the time; any other stop (a quiet restart, tests) drains them.
    pub fn stop(s: *Saver) void {
        var dropped: std.ArrayList(Spill) = .empty;
        s.mutex.lockUncancelable(s.io);
        s.stopped = true;
        if (shutdown.timed()) {
            dropped = s.spills;
            s.spills = .empty;
            s.pending -= dropped.items.len;
            for (dropped.items) |sp| s.spill_bytes -= sp.bytes;
        }
        const t = s.thread;
        s.thread = null;
        s.cond.broadcast(s.io);
        s.mutex.unlock(s.io);
        if (t) |th| th.join();
        for (dropped.items) |*sp| s.freeSpill(sp);
        dropped.deinit(s.gpa);
    }
};

fn now(io: std.Io) u64 {
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}

const testing = std.testing;
const model_zig = @import("model.zig");

var hook_tid: std.atomic.Value(std.Thread.Id) = .init(0);
fn hookTid(_: u64, _: u64) void {
    hook_tid.store(std.Thread.getCurrentId(), .release);
}

test "disk saver: one save at a time, one a gap, written on its own thread" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(model_zig.testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, model_zig.testdata.config);
    defer model.deinit();
    var st = try State.init(gpa, &model);
    defer st.deinit();
    var toks: [601]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast((i * 11 + 3) % 300);
    _ = try model.prefill(&st, toks[0..600], false, null);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir);
    disk_cache.on_save = hookTid;
    defer disk_cache.on_save = null;

    var s = Saver.init(gpa, testing.io);
    defer s.stop();
    s.busy = true; // a save in flight: skipped
    s.offer(&st, toks[0..600], dir, 5);
    s.busy = false;
    s.last_ns.store(now(s.io), .release); // one began just now: skipped
    s.offer(&st, toks[0..600], dir, 5);
    try testing.expectEqual(@as(u64, 2), s.skipped.load(.acquire));
    try testing.expect(s.thread == null); // nothing forked, nothing started
    s.gap_ns = 0;
    s.offer(&st, toks[0..600], dir, 5);
    s.wait();
    try testing.expectEqual(@as(u64, 1), s.saves.load(.acquire));
    try testing.expect(hook_tid.load(.acquire) != std.Thread.getCurrentId());

    // the file is the state: a fresh one loads it and goes on as the original does
    var dst = try State.init(gpa, &model);
    defer dst.deinit();
    try testing.expectEqual(@as(?usize, 600), try disk_cache.load(testing.io, gpa, dir, &dst, &toks, 5));
    const want = try gpa.dupe(f32, (try model.prefill(&st, toks[600..], true, null)).?);
    defer gpa.free(want);
    const got = (try model.prefill(&dst, toks[600..], true, null)).?;
    try testing.expectEqualSlices(f32, want, got);
}

test "disk saver: the cost sink keeps one spill's figure whole" {
    var c: CostSink = .{};
    c.note(5 << 20, 100);
    c.note(7 << 20, 200); // full: dropped, never paired with the first one's time
    try testing.expectEqual([2]u64{ 5 << 20, 100 }, c.take().?);
    try testing.expect(c.take() == null);
    c.note(7 << 20, 200);
    try testing.expectEqual([2]u64{ 7 << 20, 200 }, c.take().?);
}

const Gate = struct {
    var hold: std.atomic.Value(bool) = .init(true);
    var entered: std.atomic.Value(u32) = .init(0);
    fn f(_: *anyopaque, _: u64, _: u64) void {
        _ = entered.fetchAdd(1, .acq_rel);
        while (hold.load(.acquire)) std.Thread.yield() catch {};
    }
};

test "disk saver: spills queue by bytes; a signal stop drops the queued, the one in flight lands; a touch is no disk figure" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(model_zig.testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, model_zig.testdata.config);
    defer model.deinit();
    var st = try State.init(gpa, &model);
    defer st.deinit();
    var toks: [4][300]u32 = undefined;
    for (&toks[0], 0..) |*t, i| t.* = @intCast((i * 7 + 1) % 250);
    for (1..4) |k| {
        toks[k] = toks[0];
        toks[k][299] = @intCast(250 + k); // another key, same length (the file holds 300)
    }
    _ = try model.prefill(&st, &toks[0], false, null);
    var snap = try Snapshot.init(gpa, &st);
    defer snap.deinit();
    try snap.save(&st);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir);
    var store = conv_store.Store.init(testing.io, gpa, dir, 5, 1 << 40);

    var s = Saver.init(gpa, testing.io);
    defer s.deinit();
    s.store = &store;
    s.spill_max_bytes = 250;
    var ctx: u8 = 0;
    s.on_spill = .{ .ctx = &ctx, .f = Gate.f };
    Gate.hold.store(true, .release);
    Gate.entered.store(0, .release);
    defer { // a failed check leaves no helper parked in the hook, no stop asked
        Gate.hold.store(false, .release);
        s.stop();
        shutdown.reset();
    }
    try testing.expect(s.offerSpill(&snap, &toks[0], 100, false)); // in flight: held in the hook
    while (Gate.entered.load(.acquire) == 0) std.Thread.yield() catch {};
    try testing.expect(s.offerSpill(&snap, &toks[1], 100, false)); // queued: 200 <= 250
    try testing.expect(!s.offerSpill(&snap, &toks[2], 100, false)); // 300 > 250: refused
    shutdown.onSignalForTest(); // a signal stop (no watchdog runs in tests)
    const Stopper = struct {
        fn run(sv: *Saver) void {
            sv.stop();
        }
    };
    const th = try std.Thread.spawn(.{}, Stopper.run, .{&s});
    while (!s.isStopped()) std.Thread.yield() catch {};
    Gate.hold.store(false, .release);
    th.join();
    shutdown.reset();
    try testing.expectEqual(@as(u64, 1), store.saves.load(.acquire)); // the queued one was dropped
    try testing.expectEqual(@as(u64, 1), s.saves.load(.acquire));
    try testing.expectEqual(@as(usize, 0), s.pending);
    try testing.expectEqual(@as(u64, 0), s.spill_bytes);

    // the same key again: the file is there, touched; saved, but no disk figure
    var s2 = Saver.init(gpa, testing.io);
    defer s2.deinit();
    s2.store = &store;
    var sink: CostSink = .{};
    s2.on_spill = .{ .ctx = &sink, .f = struct {
        fn f(c: *anyopaque, b: u64, ns: u64) void {
            const k: *CostSink = @ptrCast(@alignCast(c));
            k.note(b, ns);
        }
    }.f };
    try testing.expect(s2.offerSpill(&snap, &toks[0], 64 << 20, false));
    s2.wait();
    s2.stop();
    try testing.expectEqual(@as(u64, 1), s2.saves.load(.acquire));
    try testing.expect(sink.take() == null);
}
