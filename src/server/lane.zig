//! A request's side of the scheduler: the connection thread hands its prompt over as a
//! Ticket, then streams the tokens the scheduler thread leaves in it (callbacks, socket
//! writes, keep-alives and disconnect checks stay on the connection thread). A callback's
//! error cancels the ticket; StopSequence ends it as generateStream would (the scheduler
//! has already stopped there when Session.stops names the strings).
const std = @import("std");
const engine = @import("../engine/model.zig");
const sampler = @import("../tok/sampler.zig");
const Session = engine.Session;
const Image = @import("../engine/session.zig").Image;
const Constraint = @import("../tok/grammar_constraint.zig").Constraint;
const http = @import("http.zig");

pub const Ticket = struct {
    // set before submitting, read by the scheduler
    prompt: []const u32,
    images: []const Image,
    max_tokens: usize,
    stop_id: ?u32,
    params: sampler.SampleParams,
    prng: std.Random.DefaultPrng,
    /// Token counts of this reply (sampler penalties), the scheduler's until done.
    counts: sampler.Counts = .{},
    /// Session.guard_repeat at submit (never with a constraint): the scheduler installs
    /// the repeat guard itself, since the handoff to lane.run never reaches Session's.
    guard_repeat: bool = false,
    /// Session.guard_skip: the tool-call span the guard does not watch.
    guard_skip: ?@import("../tok/repeat_guard.zig").Skip = null,
    /// Reply was cut for repetition; read back by lane.run.
    looping: bool = false,
    guard: ?@import("../tok/repeat_guard.zig").Guard = null,
    /// The request's grammar (Session.constraint): only the scheduler touches it until done.
    constraint: ?*Constraint = null,
    /// Its stop strings (Session.stops): the scheduler's until done, freed at retire.
    watch: @import("stops.zig").Watch = .{},
    /// A draft (docs/29, read-ahead): prefill only, in the free time of an idle server. It
    /// ends at the next chunk once `preempt` is set (a real request came in).
    spec: bool = false,
    preempt: ?*const std.atomic.Value(bool) = null,
    /// Its conversation (a hash of the id): its prefix-cache checkpoints are kept per it.
    conv: u64 = 0,
    // shared, under lock
    lock: std.atomic.Mutex = .unlocked,
    out: std.ArrayList(u32) = .empty, // tokens not yet taken (the scheduler's gpa)
    pings: u32 = 0, // prefill chunks done since last taken
    done: bool = false,
    err: ?anyerror = null,
    fit: ?usize = null, // tokens that fit when err is ContextTooLargeForMemory
    truncated: bool = false,
    reused: usize = 0,
    restored: usize = 0, // of them, from a saved conversation
    src: ?@import("../engine/prefix_cache.zig").Source = null, // where the reused prefix came from
    restore_ns: u64 = 0,
    prompt_ns: u64 = 0,
    cancel: std.atomic.Value(bool) = .init(false),
    // the scheduler's own
    slot: usize = 0,
    start: usize = 0, // prompt tokens reused
    fed: usize = 0, // prompt tokens in the state
    ended: bool = false, // the prompt is in the history (Session.endPrompt)
    exact: bool = false, // an exact retry: the prompt is already in the state, nothing to feed
    produced: usize = 0,
    budget: usize = 0,
    checked: usize = 0, // reply tokens RAM was last checked for (Scheduler.recheck)
    grant: usize = 0, // the admitted budget: set before `admitted`, read by run()
    cap: usize = 0, // the reply's ceiling before free RAM: max_tokens, the context, VRAM-only's mirror
    next: u32 = 0, // the pending token (handed over, not yet fed)
    rd: ?*@import("decode.zig").Round = null, // its decode buffers
    t0: u64 = 0,
    // streaming prefill (tools/loop.zig): the prompt grows while it prefills; the
    // connection thread appends token chunks to `grow` (under lock) and sets
    // `grow_done` with the last; `owned` is the scheduler's copy of the prompt.
    grow_mode: bool = false,
    grow_done: bool = false,
    grow: std.ArrayList(u32) = .empty,
    owned: std.ArrayList(u32) = .empty,
    admitted: std.atomic.Value(bool) = .init(false), // begin() ran (the grower may feed)
    rollback: bool = false, // finish(): restore the stash, keep no fed tokens
    stash: ?*@import("../engine/snapshot.zig").Snapshot = null,
    stash_img_n: usize = 0, // img_hashes length at begin (rollback restores it)
    // item 6: while the tool runs the grow ticket parks: its slot is released
    // and it leaves `active`, so other turns use the slot. The streamer feeds
    // into `grow`; reacquireGrow re-admits it (possibly another slot, since
    // the parked fed prefix is preserved in `owned`/`prompt` and `fed`).
    parked: bool = false, // under lock
    want_back: bool = false, // under lock: reacquire was asked for
    slot_released: bool = false, // under lock: the slot is free (parked)
    // waiting for the KV share (Scheduler.memWait), the scheduler's own
    mem_since: u64 = 0, // when it first waited (0: never)
    mem_epoch: u64 = 0, // Scheduler.ended at its last try
    mem_tried: u64 = 0, // when it last tried
    mem_ping: u64 = 0, // when its client last got a keep-alive
    mem_paused: bool = false, // mid-reply, its next window held by younger requests: no rounds
    mem_pause_since: u64 = 0, // when this pause began (0: not paused): --queue-timeout bounds the pause (e-pause-3)
    mem_alone: usize = 0, // the reply's budget counted alone (today's); a cut beside others is `budget`'s only
    mem_over: usize = 0, // reply tokens already granted past the share (e-pause-2: one window max)

    pub fn parkedGrow(t: *Ticket) bool {
        t.take();
        defer t.lock.unlock();
        return t.parked;
    }

    /// Tokens waiting in `grow` (streaming prefill).
    pub fn growPending(t: *Ticket) bool {
        t.take();
        defer t.lock.unlock();
        return t.grow.items.len > 0;
    }

    pub fn take(t: *Ticket) void {
        while (!t.lock.tryLock()) std.atomic.spinLoopHint();
    }
};

/// What a ticket needs from the scheduler.
pub const Queue = struct {
    ctx: *anyopaque,
    submit: *const fn (ctx: *anyopaque, t: *Ticket) void,
    gpa: std.mem.Allocator,
    io: std.Io,
    /// Bumped by the model thread after each prefill chunk and decode round, anyone's: a
    /// request waiting its turn behind another is not idle (Session.limit).
    beat: ?*const std.atomic.Value(u64) = null,
};

/// Session.Runner.f for front sessions: submit, then stream until done.
pub fn run(ctx: *anyopaque, s: *Session, alloc: std.mem.Allocator, prompt: []const u32, max_tokens: usize, stop_id: ?u32, params: sampler.SampleParams, cb_ctx: *anyopaque, cb: *const fn (*anyopaque, u32) anyerror!void) anyerror!usize {
    _ = alloc;
    const q: *const Queue = @ptrCast(@alignCast(ctx));
    if (prompt.len == 0) return error.EmptyPrompt;
    if (prompt.len >= s.max_context) return error.ContextTooLong;
    const hook = s.st.chunk_hook;
    var t: Ticket = .{ .prompt = prompt, .images = s.images, .max_tokens = max_tokens, .stop_id = stop_id, .params = params, .prng = s.prng, .constraint = s.constraint, .watch = .{ .tok = s.stops.tok, .filt = .{ .stops = s.stops.list } }, .guard_repeat = s.guard_repeat and s.constraint == null, .guard_skip = s.guard_skip };
    defer t.out.deinit(q.gpa);
    q.submit(q.ctx, &t);
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(q.gpa);
    var produced: usize = 0;
    var failure: ?anyerror = null;
    var last = now(q.io);
    var prompt_seen = false;
    var beat = if (q.beat) |b| b.load(.monotonic) else 0;
    while (true) {
        t.take();
        std.mem.swap(std.ArrayList(u32), &got, &t.out);
        const pings = t.pings;
        t.pings = 0;
        const done = t.done;
        if (t.prompt_ns != 0 and !prompt_seen) { // decode work starts here
            prompt_seen = true;
            last = now(q.io);
            if (s.generation_usage) |u| u.prompt_ns = t.prompt_ns;
        }
        t.lock.unlock();
        // bufferedHook early-200s only once admitted: before that this ticket
        // may still be refused for memory (503/529 + Retry-After must stay real)
        http.noteAdmitted(t.admitted.load(.acquire));
        // think_budget's cap: the ceiling, not a grant cut by a dip in free RAM at admission
        // (the reply may grow past that grant once room comes back: Scheduler.setWindow)
        if (s.granted == null and t.admitted.load(.acquire)) s.granted = t.cap;
        if (failure == null) {
            for (0..pings) |_| if (hook) |h| h.f(h.ctx) catch |e| {
                failure = e;
                break;
            };
            for (got.items) |id| {
                if (failure != null) break;
                if (s.generation_usage) |u| {
                    const n = now(q.io);
                    u.work_ns += n - last;
                    last = n;
                    if (u.tokens == 0) u.first_ns = n;
                    u.last_ns = n;
                    u.tokens += 1;
                }
                cb(cb_ctx, id) catch |e| {
                    failure = e;
                    break;
                };
                produced += 1;
            }
            if (failure != null) t.cancel.store(true, .release);
        }
        // the time caps (Session.limit): a cut cancels, and the reply ends as at max_tokens.
        // A token touches; a prefill chunk before any output touches; the scheduler's beat
        // (any request's chunk or round) touches. Keep-alive pings alone never touch:
        // a paused reply is kept alive by another's progress, not by its own pings
        // (e-pause-3); with no progress anywhere it still cuts past --gen-idle.
        const b = if (q.beat) |x| x.load(.monotonic) else beat;
        if (got.items.len > 0) s.limit.token() else if (b != beat or pings > 0 and produced == 0) s.limit.touch();
        beat = b;
        if (!done and failure == null and s.limit.over()) t.cancel.store(true, .release);
        got.clearRetainingCapacity();
        if (done) break;
        std.Io.sleep(q.io, .fromMicroseconds(500), .awake) catch {};
    }
    s.reused_tokens = t.reused;
    s.restored_tokens = t.restored;
    s.reuse_src = t.src;
    s.last_fit = t.fit;
    @import("reqlog.zig").source(t.src);
    s.restore_ns = t.restore_ns;
    s.tokens_generated += produced;
    if (failure) |e| {
        if (e != error.StopSequence) return e;
        s.truncated = false;
        return produced;
    }
    if (t.err) |e| return e;
    s.looping = t.looping;
    s.truncated = t.truncated or s.limit.cut != null;
    if (s.limit.cut != null) s.limit.note(produced);
    return produced;
}

fn now(io: std.Io) u64 {
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}
