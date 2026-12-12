//! disk_cache saves off the scheduler's thread (server/scheduler.zig owns one). `offer`
//! forks the end-of-prompt state there (KV pages shared, the recurrent state copied) and
//! one helper thread writes the file. One save at a time, at most one a `gap_ns`: a turn
//! that comes while one is in flight or too soon is skipped. disk_cache.load takes any
//! saved prefix, so an older file still resumes; conv_store files idle, evicted and
//! stopped conversations whole. While a save is in flight its fork holds that state's KV
//! pages and a copy of its recurrent state (outside the slots' budget).
const std = @import("std");
const disk_cache = @import("disk_cache.zig");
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
    last_ns: std.atomic.Value(u64) = .init(0), // when the last save was taken
    saves: std.atomic.Value(u64) = .init(0),
    skipped: std.atomic.Value(u64) = .init(0),
    failed: std.atomic.Value(u64) = .init(0),
    fork_ns: std.atomic.Value(u64) = .init(0), // the last fork, on offer's thread

    const Job = struct { snap: Snapshot, tokens: []u32, dir: []u8, variant: u64 };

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
            while (s.job == null and !s.stopped) s.cond.waitUncancelable(s.io, &s.mutex);
            var j = s.job orelse return;
            s.job = null;
            s.mutex.unlock(s.io);
            if (disk_cache.write(s.io, s.gpa, j.dir, &j.snap, j.tokens, j.variant)) |_| {
                _ = s.saves.fetchAdd(1, .monotonic);
            } else |_| _ = s.failed.fetchAdd(1, .monotonic);
            s.free(&j);
            s.mutex.lockUncancelable(s.io);
            s.busy = false;
            s.cond.broadcast(s.io);
        }
    }

    /// Wait for the save in flight, if any.
    pub fn wait(s: *Saver) void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        while (s.busy) s.cond.waitUncancelable(s.io, &s.mutex);
    }

    /// Refuse new saves, let the one in flight end (a stop cuts it short: disk_cache
    /// checks), join the helper. Idempotent.
    pub fn stop(s: *Saver) void {
        s.mutex.lockUncancelable(s.io);
        s.stopped = true;
        const t = s.thread;
        s.thread = null;
        s.cond.broadcast(s.io);
        s.mutex.unlock(s.io);
        if (t) |th| th.join();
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
