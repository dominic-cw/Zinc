//! Continuous batching: one thread owns the model and serves every slot's request at once.
//! Each tick either prefills one chunk of a new prompt or takes every decoding request one
//! round further (decode.zig: drafts verified per request, the rounds batched). Prefill
//! and decode share time evenly while both have work, so a long prompt does not stall the
//! streams. Prompts restore shared prefixes from the prefix cache, and leave them there at
//! the end of their system turns or where they part from another conversation.
const std = @import("std");
const engine = @import("../engine/model.zig");
const batch = @import("../engine/batch.zig");
const BatchDev = @import("../engine/batch_dev.zig").BatchDev;
const PrefixCache = @import("../engine/prefix_cache.zig").Cache;
const sampler = @import("../tok/sampler.zig");
const repeat_guard = @import("../tok/repeat_guard.zig");
const ttft = @import("../engine/ttft.zig");
const Slots = @import("slots.zig").Slots;
const lane = @import("lane.zig");
const Snapshot = @import("../engine/snapshot.zig").Snapshot;
const Saver = @import("../engine/disk_saver.zig").Saver;
const decode = @import("decode.zig");
const Drafts = @import("drafts.zig").Drafts;
const Ticket = lane.Ticket;
const Session = engine.Session;
const shutdown = @import("../sys/shutdown.zig");
const attn_dev = @import("../engine/attn_dev.zig");

pub const Options = struct {
    chunk: usize = 256, // prefill tokens a tick
    prefix_budget: usize = 256 << 20,
    /// Prefill leaves a prefix-cache entry every this many tokens (null: the cache's 1024; 0: off).
    prefix_every: ?usize = null,
    /// The MTP head: each slot drafts with a copy of its own (settings.speculative's depth).
    mtp: ?*engine.Mtp = null,
    /// Conversations idle this long are saved (slots' conv store), checked when idle.
    conv_idle_ns: u64 = 5 * 60 * std.time.ns_per_s,
};

pub const ParkHook = struct { ctx: *anyopaque, f: *const fn (*anyopaque) void };

pub const Scheduler = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const engine.Model,
    slots: *Slots,
    opts: Options,
    bd: ?BatchDev = null,
    sc: batch.Scratch,
    cache: PrefixCache,
    queue: lane.Queue,
    lock: std.atomic.Mutex = .unlocked,
    incoming: std.ArrayList(*Ticket) = .empty,
    active: std.ArrayList(*Ticket) = .empty,
    marks: std.AutoHashMapUnmanaged(*Ticket, [3]usize) = .empty, // Session.marks
    drafts: Drafts,
    saver: Saver, // the disk cache's writes, off this thread (Session.disk)
    logits: []f32, // a batched round's [rows][vocab]
    rows: []f32, // and final streams
    seats: std.atomic.Value(usize) = .init(0),
    quit: std.atomic.Value(bool) = .init(false),
    hold: std.atomic.Value(bool) = .init(false), // tests: no ticks while set
    park_hook: ?ParkHook = null, // tests: parkGrows pauses after slot_released is set, before it frees rd/slot
    work: std.atomic.Mutex = .unlocked, // held for each tick, or by `pause`
    swept: u64 = 0, // when idle conversations were last looked at
    busy_at: u64 = 0, // when a tick last did work
    thread: ?std.Thread = null,
    tid: std.atomic.Value(std.Thread.Id) = .init(0), // the loop's thread (tests)
    owed: i64 = 0, // decode time owed to the streams after prefill chunks (ns)
    // figures for /health
    steps: u64 = 0,
    tokens: u64 = 0,
    max_batch: usize = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    trees: u64 = 0, // rounds with a second branch
    undrafted: u64 = 0, // rounds whose drafts had no room to be verified
    // read-ahead (drafts, docs/29): set by a real request's submit, ends the drafts running
    preempt: std.atomic.Value(bool) = .init(false),
    spec_runs: u64 = 0, // drafts that ran to the end
    spec_cut: u64 = 0, // drafts cut short (a real request, a newer draft, a leaving client)
    spec_tokens: u64 = 0, // tokens drafts prefilled
    spec_skipped: u64 = 0, // drafts refused (busy, no room, memory)
    // serve's system prompt prefix (warm): pending (under `lock`), then the last result
    warm_ids: ?[]u32 = null,
    warmed: Warmed = .{},

    pub fn create(gpa: std.mem.Allocator, io: std.Io, slots: *Slots, opts: Options) !*Scheduler {
        const m = slots.model;
        const n = slots.sessions.len;
        const s = try gpa.create(Scheduler);
        errdefer gpa.destroy(s);
        const set = slots.settings;
        const depth = @max(if (set.speculative) |o| o.max_draft else 0, set.lookup_depth);
        const per = n * (depth + 1); // rows of a round
        var sc = try batch.Scratch.init(gpa, m, per);
        errdefer sc.deinit();
        const logits = try gpa.alloc(f32, per * m.cfg.vocab_size);
        errdefer gpa.free(logits);
        const rows = try gpa.alloc(f32, per * m.cfg.hidden_size * m.cfg.hc_count);
        errdefer gpa.free(rows);
        var drafts = try Drafts.init(gpa, n, opts.mtp, set.speculative);
        errdefer drafts.deinit();
        s.* = .{ .gpa = gpa, .io = io, .model = m, .slots = slots, .opts = opts, .sc = sc, .cache = .init(gpa, opts.prefix_budget), .drafts = drafts, .saver = .init(gpa, io), .logits = logits, .rows = rows, .queue = .{ .ctx = s, .submit = submit, .gpa = gpa, .io = io } };
        if (slots.settings.dev) |d| s.bd = BatchDev.init(gpa, d, m);
        s.cache.spill = slots.settings.conv; // evicted prefixes worth reading back go to disk
        if (opts.prefix_every) |ev| s.cache.every = ev;
        s.busy_at = now(io);
        return s;
    }

    pub fn destroy(s: *Scheduler) void {
        s.stop();
        if (s.warm_ids) |w| s.gpa.free(w);
        if (s.bd) |*b| b.deinit();
        s.cache.deinit();
        s.sc.deinit();
        s.gpa.free(s.logits);
        s.gpa.free(s.rows);
        s.drafts.deinit();
        s.incoming.deinit(s.gpa);
        s.active.deinit(s.gpa);
        s.marks.deinit(s.gpa);
        s.gpa.destroy(s);
    }

    pub fn start(s: *Scheduler) !void {
        s.thread = try std.Thread.spawn(.{}, loop, .{s});
    }

    pub fn stop(s: *Scheduler) void {
        if (s.thread) |t| {
            s.quit.store(true, .release);
            t.join();
            s.thread = null;
        }
        s.saver.stop(); // a save in flight ends (a stop cuts it short), its thread joins
    }

    /// For front sessions (Session.front).
    pub fn runner(s: *Scheduler) Session.Runner {
        return .{ .ctx = &s.queue, .f = lane.run };
    }

    /// A seat for one more request (as many as slots), or false.
    pub fn seat(s: *Scheduler) bool {
        var n = s.seats.load(.acquire);
        while (n < s.slots.sessions.len) {
            n = s.seats.cmpxchgWeak(n, n + 1, .acq_rel, .acquire) orelse return true;
        }
        return false;
    }

    pub fn unseat(s: *Scheduler) void {
        _ = s.seats.fetchSub(1, .acq_rel);
    }

    /// Wait out the current tick and hold off the next (unpause after): the pool, the GPU
    /// and the image cache are another thread's meanwhile (a connection's image encode).
    pub fn pause(s: *Scheduler) void {
        while (!s.work.tryLock()) std.Io.sleep(s.io, .fromMicroseconds(200), .awake) catch {};
    }

    pub fn unpause(s: *Scheduler) void {
        s.work.unlock();
    }

    pub const Warmed = struct { tokens: usize = 0, how: ?Session.Warmed = null, ms: u64 = 0, err: ?anyerror = null };

    /// Have the state at the end of `prefix` in the prefix cache, pinned (Session.warm): done
    /// in the scheduler's thread when it has nothing else to run. A newer prefix replaces
    /// one still waiting.
    pub fn warm(s: *Scheduler, prefix: []const u32) !void {
        const copy = try s.gpa.dupe(u32, prefix);
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        defer s.lock.unlock();
        if (s.warm_ids) |w| s.gpa.free(w);
        s.warm_ids = copy;
    }

    /// The last warm's result (tests, /health).
    pub fn lastWarm(s: *Scheduler) Warmed {
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        defer s.lock.unlock();
        return s.warmed;
    }

    /// The pending warm, on a free slot (false: none pending, or every slot busy).
    fn runWarm(s: *Scheduler) bool {
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        const ids = s.warm_ids orelse {
            s.lock.unlock();
            return false;
        };
        s.warm_ids = null; // ours now; a newer one may come meanwhile
        s.lock.unlock();
        defer s.gpa.free(ids);
        var r: Warmed = .{ .tokens = ids.len };
        if (ids.len < s.cache.min_len) { // too short to keep (Session.warm): leave the slots be
            r.err = error.PrefixTooShort;
            s.setWarmed(r);
            return true;
        }
        if (s.cache.pin(ids)) { // held already: no slot needed
            r.how = .held;
            s.setWarmed(r);
            return true;
        }
        const slot = s.slots.pickIndex(ids, &.{}) catch |e| {
            if (e == error.AllBusy) return s.putBack(ids);
            r.err = e;
            s.setWarmed(r);
            return true;
        };
        const ss = s.sessionOf(slot);
        ss.st.dev = null; // as begin()
        ss.prefixes = &s.cache;
        const t0 = now(s.io);
        if (s.bd) |*b| b.quiesce() catch |e| {
            r.err = e;
        };
        if (r.err == null) {
            if (ss.warm(ids)) |how| {
                r.how = how;
            } else |e| {
                r.err = e;
                ss.forget();
            }
        }
        r.ms = (now(s.io) - t0) / std.time.ns_per_ms;
        s.slots.release(slot);
        s.setWarmed(r);
        return true;
    }

    /// Back in the queue unless a newer one is there (a copy: the caller frees `ids`).
    fn putBack(s: *Scheduler, ids: []const u32) bool {
        const copy = s.gpa.dupe(u32, ids) catch return false;
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        defer s.lock.unlock();
        if (s.warm_ids == null) s.warm_ids = copy else s.gpa.free(copy);
        return false;
    }

    fn setWarmed(s: *Scheduler, r: Warmed) void {
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        defer s.lock.unlock();
        s.warmed = r;
    }

    /// Requests handed over and not yet admitted.
    pub fn waiting(s: *Scheduler) usize {
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        defer s.lock.unlock();
        return s.incoming.items.len;
    }

    fn submit(ctx: *anyopaque, t: *Ticket) void {
        const s: *Scheduler = @ptrCast(@alignCast(ctx));
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        defer s.lock.unlock();
        s.incoming.append(s.gpa, t) catch {
            t.err = error.OutOfMemory;
            t.done = true;
        };
        if (!t.spec) s.preempt.store(true, .release); // after the append: a draft's chunk sees it
    }

    fn loop(s: *Scheduler) void {
        s.tid.store(std.Thread.getCurrentId(), .release);
        var idle: u6 = 0;
        while (!s.quit.load(.acquire) or s.active.items.len > 0) {
            if (!s.hold.load(.acquire) and s.work.tryLock()) {
                // nothing to run: serve's system prompt prefix, if one waits
                const did = s.tick() or (s.active.items.len == 0 and s.waiting() == 0 and !shutdown.requested() and s.runWarm());
                s.work.unlock();
                if (did) {
                    idle = 0;
                    s.busy_at = now(s.io);
                    continue;
                }
            }
            if (s.active.items.len == 0 and !shutdown.requested() and now(s.io) -% s.swept > std.time.ns_per_s) {
                s.slots.saveIdle(s.opts.conv_idle_ns);
                s.swept = now(s.io);
                // idle release: the shared prefixes go to disk too, when there is room there
                if (s.cache.spill != null and s.cache.entries.items.len > 0 and s.swept -% s.busy_at > s.opts.conv_idle_ns) {
                    const b = s.cache.budget;
                    s.cache.shrinkTo(0);
                    s.cache.budget = b;
                }
            }
            std.Io.sleep(s.io, .fromMicroseconds(@min(5000, @as(u64, 100) << idle)), .awake) catch {};
            idle = @min(idle + 1, 6);
        }
    }

    /// One unit of work; false when there was none.
    pub fn tick(s: *Scheduler) bool {
        // a stop (sys/shutdown.zig): every request ends here, its state consistent
        if (shutdown.requested()) for (s.active.items) |t| t.cancel.store(true, .release);
        if (s.preempt.swap(false, .acq_rel)) s.cancelSpecs();
        s.parkGrows();
        s.unparkGrows();
        s.admit();
        if (s.realActive()) s.cancelSpecs(); // a real request got in during the draft's chunk
        var i: usize = 0;
        while (i < s.active.items.len) {
            const t = s.active.items[i];
            if (t.cancel.load(.acquire)) s.finish(t) else i += 1;
        }
        var pre: ?*Ticket = null;
        var decoding: usize = 0;
        for (s.active.items) |t| {
            if (t.parkedGrow()) continue; // slot released for the tool run (item 6)
            if (t.fed < t.prompt.len or (t.grow_mode and t.growPending())) {
                if (pre == null) pre = t;
            } else if (!t.grow_mode or t.ended) decoding += 1;
        }
        const t0 = now(s.io);
        if (pre != null and (decoding == 0 or s.owed <= 0)) {
            s.prefillChunk(pre.?, decoding == 0);
            if (decoding > 0) s.owed += @intCast(now(s.io) - t0);
            return true;
        }
        if (decoding == 0) return false;
        decode.tick(s);
        s.owed = @max(0, s.owed - @as(i64, @intCast(now(s.io) - t0)));
        return true;
    }

    fn realActive(s: *Scheduler) bool {
        for (s.active.items) |t| if (!t.spec) return true;
        return false;
    }

    /// ZINC_KV_VRAM_ONLY: the reply tokens granted once ss's attention mirror, every layer
    /// whole, holds the prompt and the reply in VRAM: `grant` as asked; cut (finish
    /// "length") to what fits once the expert cache gave back what it could, while a
    /// short reply (kv_room.replyFloor) still fits; else error.ContextTooLargeForVram,
    /// attn_dev.last_vram_fit the tokens that fit. Never the CPU attention core instead.
    fn vramRoom(s: *Scheduler, ss: *Session, prompt_len: usize, grant: usize) !usize {
        const b = if (s.bd) |*x| x else return grant; // no device trunk: nothing to mirror
        var layers: usize = 0;
        for (s.model.layers) |l| layers += @intFromBool(l.kind == .indexed_attention);
        const nv4 = ss.st.kv_codec == .nvfp4;
        const held = if (b.find(&ss.st)) |sl| (if (sl.ad) |a| a.bytes() else 0) else 0;
        const total = prompt_len +| grant;
        var short = attn_dev.vramShort(&s.model.cfg, layers, nv4, total, b.d.gpu.freeVram(), held);
        if (short > 0) if (@import("../gpu/hal.zig").oom_hook) |h| {
            _ = h(short); // the expert cache and idle mirrors give VRAM back
            short = attn_dev.vramShort(&s.model.cfg, layers, nv4, total, b.d.gpu.freeVram(), held);
        };
        if (short == 0) return grant;
        const fit = attn_dev.last_vram_fit orelse 0;
        const floor = @min(grant, engine.kv_room.replyFloor());
        if (fit >= prompt_len +| floor and grant > 0) return fit - prompt_len;
        return error.ContextTooLargeForVram;
    }

    /// Windows: drop the read-only file views (weights already in VRAM, the PLE table) from
    /// the working set, so free RAM counts them; false elsewhere (nothing to take back).
    fn trimMapped() bool {
        if (@import("builtin").os.tag != .windows) return false;
        return @import("../sys/win_mem.zig").trimViews() > 0;
    }

    /// A request on `slot` refused for RAM: free what idle work holds before refusing it —
    /// drafts end, the shared prefixes spill to disk (the pinned one stays), idle
    /// conversations are saved and evicted. Free RAM counts all of it as used, so without
    /// this a long conversation was refused while its own server's caches held the room.
    /// True when anything was freed (the caller checks again).
    fn reclaim(s: *Scheduler, slot: usize) bool {
        var specs: usize = 0;
        for (s.active.items) |x| specs += @intFromBool(x.spec);
        s.cancelSpecs();
        const held = s.cache.held;
        const b = s.cache.budget;
        s.cache.shrinkTo(0);
        s.cache.budget = b;
        const evicted = s.slots.evictIdle(slot);
        return specs > 0 or evicted > 0 or s.cache.held < held;
    }

    /// End every draft now (its state stays consistent, what it prefilled kept).
    fn cancelSpecs(s: *Scheduler) void {
        var i: usize = 0;
        while (i < s.active.items.len) {
            if (s.active.items[i].spec) s.finish(s.active.items[i]) else i += 1;
        }
    }

    /// A draft's admission: only on an idle scheduler, on its conversation's slot or a free
    /// one, with room (slots.pickSpec). The newest draft wins.
    fn admitSpec(s: *Scheduler, t: *Ticket, list: []const *Ticket) void {
        s.cancelSpecs();
        if (t.cancel.load(.acquire)) return s.done(t, error.ClientDisconnected);
        var real = s.realActive();
        for (list) |x| real = real or !x.spec;
        const slot = (if (real) error.Busy else s.slots.pickSpecImages(t.prompt, t.images)) catch |e| {
            s.spec_skipped += 1;
            return s.done(t, e);
        };
        s.begin(t, slot) catch |e| { // nothing forgotten: the state is what its history says
            s.slots.release(slot);
            s.spec_skipped += 1;
            s.done(t, e);
        };
    }

    fn admit(s: *Scheduler) void {
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        var list = s.incoming; // taken out: reuse may read the disk
        s.incoming = .empty;
        s.lock.unlock();
        defer list.deinit(s.gpa);
        var n: usize = 0; // those that wait stay at the front
        for (list.items) |t| {
            if (shutdown.requested()) {
                s.done(t, error.ShuttingDown);
                continue;
            }
            if (t.spec) {
                s.admitSpec(t, list.items);
                continue;
            }
            const slot = s.slots.pickIndex(t.prompt, t.images) catch |e| {
                if (e == error.AllBusy) { // a seat frees one soon
                    list.items[n] = t;
                    n += 1;
                } else s.done(t, e);
                continue;
            };
            s.begin(t, slot) catch |e| {
                s.sessionOf(slot).forget();
                s.slots.release(slot);
                s.done(t, e);
            };
        }
        if (n == 0) return;
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        defer s.lock.unlock();
        s.incoming.insertSlice(s.gpa, 0, list.items[0..n]) catch for (list.items[0..n]) |t| s.done(t, error.OutOfMemory);
    }

    /// After each prefill chunk: a keep-alive for the client, or stop if it left.
    fn chunkDone(ctx: *anyopaque) anyerror!void {
        const t: *Ticket = @ptrCast(@alignCast(ctx));
        if (t.cancel.load(.acquire)) return error.ClientDisconnected;
        if (t.preempt) |p| if (p.load(.acquire)) return error.ClientDisconnected;
        t.take();
        t.pings += 1;
        t.lock.unlock();
    }

    pub fn sessionOf(s: *Scheduler, slot: usize) *Session {
        return &s.slots.sessions[slot].?;
    }

    pub fn begin(s: *Scheduler, t: *Ticket, slot: usize) !void {
        const ss = s.sessionOf(slot);
        if (ss.disk) |*d| d.saver = &s.saver;
        ss.st.dev = null; // decode steps go through batch_dev
        ss.prefixes = &s.cache;
        ss.images = t.images;
        defer ss.images = &.{};
        ttft.ensure();
        const t_look = ttft.now();
        const part = s.near(t.prompt); // before reuse replaces this slot's state
        const r = try ss.reuse(t.prompt);
        ttft.add(.lookup, t_look);
        ttft.note(t.prompt.len - r.start, r.start, 0, "");
        var grant = @min(t.max_tokens, ss.max_context - t.prompt.len);
        if (t.spec) { // no switch to NVFP4, no refusal that forgets: a draft that does not fit is skipped
            // a draft BF16 cannot hold may start NVFP4 on an empty state (nothing to re-encode)
            const total = @min(ss.max_context, t.prompt.len);
            const dec = engine.kv_room.check(s.model, &ss.st, total) catch return error.NoRoom;
            if (dec != .keep and !ss.startNvfp4()) return error.NoRoom;
            t.preempt = &s.preempt;
            if (r.kept and r.start > 0 and r.start == ss.st.pos) ss.share(t.prompt, .marked); // the end of the history: the way back
        } else grant = ss.room(t.prompt.len, t.max_tokens) catch |e| blk: {
            if (e != error.ContextTooLargeForMemory) return e;
            // first what the OS can take back without losing anything: mapped weights
            if (trimMapped()) {
                if (ss.room(t.prompt.len, t.max_tokens)) |g| break :blk g else |e2| if (e2 != error.ContextTooLargeForMemory) return e2;
            }
            if (!s.reclaim(slot)) return e;
            break :blk try ss.room(t.prompt.len, t.max_tokens); // with what the idle ones held
        };
        if (attn_dev.vram_only) grant = s.vramRoom(ss, t.prompt.len, if (t.spec) 0 else grant) catch |e| return if (t.spec) error.NoRoom else e;
        const opts = s.drafts.options(slot, ss);
        const stream_fed = if (opts) |o| o.drafter.accept != null else false;
        t.rd = try decode.Round.init(s.gpa, s.model, opts, stream_fed);
        errdefer {
            t.rd.?.deinit(s.gpa);
            t.rd = null;
        }
        if (opts) |o| { // the drafters see the reused prefix
            const saved = s.drafts.enter(slot);
            defer s.drafts.leave(slot, saved);
            if (o.drafter.prompt) |p| p(o.drafter.ctx, t.prompt[0..r.start], r.kept);
            if (o.alt) |a| if (a.prompt) |p| p(a.ctx, t.prompt[0..r.start], r.kept);
        }
        t.slot = slot;
        t.start = r.start;
        t.fed = r.start;
        t.reused = r.start;
        t.restored = ss.restored_tokens;
        t.src = ss.reuse_src;
        t.restore_ns = ss.restore_ns;
        t.budget = grant;
        t.grant = grant;
        t.checked = @min(grant, engine.kv_room.replyFloor());
        t.t0 = now(s.io);
        if (t.grow_mode) { // streaming prefill: own the prompt, stash the reused end state
            try t.owned.appendSlice(s.gpa, t.prompt);
            errdefer t.owned.deinit(s.gpa);
            t.prompt = t.owned.items;
            const sn = try s.gpa.create(Snapshot);
            var inited = false;
            errdefer {
                if (inited) sn.deinit();
                s.gpa.destroy(sn);
            }
            sn.* = try Snapshot.init(s.gpa, &ss.st);
            inited = true;
            try sn.save(&ss.st);
            t.stash = sn;
            t.stash_img_n = @min(ss.img_hashes.items.len, sn.spans_len);
        }
        try s.active.append(s.gpa, t);
        const mk = ss.marks(t.prompt, t.fed, part);
        if (mk[2] > 0) s.marks.put(s.gpa, t, mk) catch {};
        t.admitted.store(true, .release);
    }

    /// Where prompt parts from every slot's conversation (its own included).
    fn near(s: *Scheduler, prompt: []const u32) usize {
        var best: usize = 0;
        for (s.slots.sessions) |*x| if (x.*) |*o| {
            best = @max(best, o.near(prompt));
        };
        return best;
    }

    /// t's next prefix-cache mark past what it has fed (0: none).
    fn nextMark(s: *Scheduler, t: *Ticket) usize {
        const fixed = s.marks.get(t) orelse [3]usize{ 0, 0, 0 };
        return s.sessionOf(t.slot).nextMark(t.prompt, t.fed, fixed, if (t.images.len > 0) t.images[0].start else null);
    }

    /// Prefill t's next slice: opts.chunk tokens beside decoding streams, else a few of
    /// prefill's own chunks (pings and cancel checks after each).
    fn prefillChunk(s: *Scheduler, t: *Ticket, alone: bool) void {
        const ss = s.sessionOf(t.slot);
        // streaming prefill: take whatever grew, under the ticket's lock
        var grow_done = false;
        if (t.grow_mode) {
            t.take();
            if (t.grow.items.len > 0) {
                t.owned.appendSlice(s.gpa, t.grow.items) catch |e| {
                    t.lock.unlock();
                    return s.fail(t, e);
                };
                t.grow.clearRetainingCapacity();
                t.prompt = t.owned.items;
            }
            grow_done = t.grow_done;
            t.lock.unlock();
        }
        // alone: 4096-token chunks fit; a draft's are small, so a real request cuts in soon
        const per = if (alone and !t.spec) 8 * @max(1, ss.st.prefill_chunk) else @max(1, s.opts.chunk);
        var end = @min(t.prompt.len, t.fed + per);
        const mk = s.nextMark(t);
        if (mk > t.fed and mk < end) end = mk;
        const last = end == t.prompt.len and (!t.grow_mode or grow_done);
        if (s.bd) |*b| b.quiesce() catch |e| return s.fail(t, e);
        const pos0 = ss.st.pos;
        ss.st.chunk_hook = .{ .ctx = t, .f = chunkDone };
        defer ss.st.chunk_hook = null;
        const opts = t.rd.?.opts;
        var sink: ?@import("../engine/prefill.zig").Sink = null;
        if (opts) |o| if (o.drafter.accept) |f| {
            sink = .{ .ctx = o.drafter.ctx, .f = f };
        };
        const saved = s.drafts.enter(t.slot);
        ss.st.pf_ahead = t.prompt.len - end;
        const t_pf = now(s.io);
        const fed = s.model.prefillFed(&ss.st, t.prompt[t.fed..end], last, null, sink);
        if (alone) s.cache.cost.noteTps(end - t.fed, now(s.io) -% t_pf);
        ss.st.pf_ahead = 0;
        s.drafts.leave(t.slot, saved);
        const out = fed catch |e| {
            if (e == error.ClientDisconnected) {
                t.fed += ss.st.pos - pos0; // every finished chunk left a consistent state
                return s.finish(t);
            }
            if ((e == error.GpuSyncFailed or e == error.GpuTransferFailed or e == error.GpuLaunchFailed or e == error.GpuGraphFailed or e == error.GpuEventFailed or e == error.GpuDead or e == error.GpuOom) and s.gpuRecover(t, &ss.st)) {
                // host path from here: the state was rewound to 0 (t.fed/t.start reset),
                // so re-feed the whole prompt prefix [0, end) on the CPU.
                const retry = s.model.prefillFed(&ss.st, t.prompt[0..end], last, null, sink);
                const out2 = retry catch |e2| return s.fail(t, e2);
                t.fed = end;
                if (end == mk) ss.share(t.prompt, .marked);
                t.take();
                t.pings += 1;
                t.lock.unlock();
                if (!last) return;
                if (t.spec) ss.share(t.prompt, .marked);
                ss.endPrompt(t.prompt, t.start) catch |e2| return s.fail(t, e2);
                t.ended = true;
                t.take();
                t.prompt_ns = @max(1, now(s.io) - t.t0);
                t.lock.unlock();
                if (t.budget == 0) return s.finish(t);
                const tok = s.verify(t, @constCast(out2.?), null) catch |e2| return s.fail(t, e2);
                ttft.report();
                if (!s.emitWatched(t, tok)) return;
                t.next = tok;
                return;
            }
            return s.fail(t, e);
        };
        t.fed = end;
        if (end == mk) ss.share(t.prompt, if (std.mem.indexOfScalar(usize, &(s.marks.get(t) orelse [3]usize{ 0, 0, 0 }), mk) == null) .periodic else .marked);
        t.take();
        t.pings += 1;
        t.lock.unlock();
        if (!last) return;
        if (t.spec) ss.share(t.prompt, .marked); // the cut point: a real send restores it from any slot
        const t_snap = ttft.now();
        ss.endPrompt(t.prompt, t.start) catch |e| return s.fail(t, e);
        ttft.add(.snapshot, t_snap);
        if (opts) |o| if (o.drafter.mark) |mk_| {
            const sv = s.drafts.enter(t.slot);
            defer s.drafts.leave(t.slot, sv);
            mk_(o.drafter.ctx);
        };
        t.ended = true;
        t.take();
        t.prompt_ns = @max(1, now(s.io) - t.t0);
        t.lock.unlock();
        if (t.budget == 0) return s.finish(t);
        // the first token, from the prompt's logits; it stays pending (decode.zig feeds it)
        const tok = s.verify(t, @constCast(out.?), null) catch |e| return s.fail(t, e); // st's own logits
        ttft.report();
        if (!s.emitWatched(t, tok)) return;
        t.next = tok;
        if (s.bd) |*b| {
            // Plan before allocating: when the slot and round buffers do not fit
            // alongside the headroom, shrink the cache/mirrors first. attach() is
            // always called (it creates the slot record and decides slot-vs-host:
            // no room, it stays host-resident and decode runs it on the host path).
            const need = b.planBytes(s.model, 1);
            const free = b.d.gpu.freeVram();
            if (free < need) {
                if (@import("../gpu/hal.zig").oom_hook) |h| _ = h(@intCast(need - free));
            }
            b.attach(&ss.st) catch {
                b.on_host += 1; // no slot could be made: the host path serves it
            };
        }
    }

    /// Hand tok over to t's client; false when t ended there (a stop, or its budget).
    pub fn emit(s: *Scheduler, t: *Ticket, tok: u32) bool {
        if (tok == s.model.cfg.eos_token_id or tok == t.stop_id) {
            s.finish(t);
            return false;
        }
        t.take();
        const ok = t.out.append(s.gpa, tok);
        t.lock.unlock();
        ok catch |e| {
            s.fail(t, e);
            return false;
        };
        t.produced += 1;
        s.sessionOf(t.slot).tokens_generated += 1;
        s.tokens += 1;
        if (t.produced >= t.checked and t.produced < t.budget) s.recheck(t);
        if (t.produced < t.budget) return true;
        t.truncated = true;
        s.finish(t);
        return false;
    }

    /// The reply passed what was last checked: free RAM moves while it grows, so check
    /// again and cut it where its KV no longer fits (finish "length"), never past RAM or
    /// the --ram share. Every replyFloor() tokens; budget never drops below produced.
    fn recheck(s: *Scheduler, t: *Ticket) void {
        const ss = s.sessionOf(t.slot);
        const fits = engine.kv_room.reach(s.model, &ss.st, t.prompt.len +| t.budget, .keep) -| t.prompt.len;
        t.budget = @max(t.produced, @min(t.budget, fits));
        t.checked = t.produced +| @max(1, engine.kv_room.replyFloor());
    }

    /// emit, then end t if tok's text completes a stop string: tok is never fed, so the
    /// history is what the client was given and its next turn reuses it.
    /// With t.guard_repeat (harness and /v1 turns) the repeat guard is installed here, since
    /// the scheduler path hands off before Session installs its own (lane.zig).
    pub fn emitWatched(s: *Scheduler, t: *Ticket, tok: u32) bool {
        if (tok == s.model.cfg.eos_token_id or tok == t.stop_id) return s.emit(t, tok);
        if (t.guard_repeat) {
            if (t.guard == null) {
                t.guard = repeat_guard.Guard.init(s.gpa, 0) catch null;
                if (t.guard) |*g| g.skip = t.guard_skip;
            }
            if (t.guard) |*g| if (g.feed(s.gpa, tok) catch false) {
                t.looping = true;
                s.finish(t);
                return false; // the looping token is not handed over
            };
        }
        if (!s.emit(t, tok)) return false;
        const hit = t.watch.hit(s.gpa, tok) catch |e| {
            s.fail(t, e);
            return false;
        };
        if (hit) s.finish(t);
        return !hit;
    }

    /// sampler.verify on t's row of logits (the allowed ids only, with an output set),
    /// masked and advanced by t's grammar if any (as Session.walk; the row is overwritten).
    pub fn verify(s: *Scheduler, t: *Ticket, row: []f32, draft: ?u32) !u32 {
        const c = t.constraint orelse {
            const id = try s.sample(t, row, draft);
            try t.counts.add(s.gpa, id);
            return id;
        };
        if (c.apply(row, null) == 0) return t.stop_id orelse s.model.cfg.eos_token_id;
        const id = try s.sample(t, row, draft);
        try t.counts.add(s.gpa, id);
        c.advance(id);
        return id;
    }

    fn sample(s: *Scheduler, t: *Ticket, row: []const f32, draft: ?u32) !u32 {
        if (s.slots.settings.output) |o| {
            for (o.ids, o.logits) |id, *l| l.* = row[id];
            const at = if (draft) |id| std.sort.binarySearch(u32, o.ids, id, struct {
                fn order(key: u32, v: u32) std.math.Order {
                    return std.math.order(key, v);
                }
            }.order) else null;
            const compact: ?u32 = if (at) |j| @intCast(j) else null;
            return o.ids[try sampler.verifyIds(s.gpa, o.logits, o.ids, t.params, &t.counts, compact, t.prng.random())];
        }
        // penalties in place (touched ids saved/restored): no full-row copy per token
        const mut: []f32 = @constCast(row);
        const saved = try sampler.penaliseRow(s.gpa, mut, t.params, &t.counts);
        defer {
            sampler.restoreRow(mut, saved);
            if (saved.len > 0) s.gpa.free(saved);
        }
        return sampler.verifyPenalised(s.gpa, row, t.params, draft, t.prng.random());
    }

    // item 6: park a grow ticket while its tool runs. The scheduler thread
    // keeps fed prompt state consistent (history to t.fed) before releasing
    // the slot; the streamer keeps appending to t.grow meanwhile.
    // Non-blocking: callers include the streamer worker (mid-tool) and the
    // prefiller's begin, neither of which may stall the tool; the flag is
    // picked up on the scheduler's next tick (and prefillChunk skips a
    // parked ticket as soon as the flag is set).
    pub fn releaseGrow(s: *Scheduler, t: *Ticket) void {
        _ = s;
        t.take();
        defer t.lock.unlock();
        t.parked = true;
    }

    /// Re-admit a parked grow ticket (its fed prefix is preserved); blocks
    /// until a slot is free, as admission normally would. Under one lock:
    /// never parked -> already back; parked but the slot was never released
    /// (parkGrows has not run) -> cancel the park, already back; released ->
    /// want_back and wait for unparkGrows/beginParked to clear both flags.
    pub fn reacquireGrow(s: *Scheduler, t: *Ticket) !void {
        t.take();
        if (!t.parked) {
            t.lock.unlock();
            return; // never parked, or beginParked already brought it back
        }
        if (!t.slot_released) {
            // the park never landed: cancel it here, so parkGrows (which
            // skips want_back) cannot strand the ticket mid-wait below
            t.parked = false;
            t.want_back = false;
            t.lock.unlock();
            return;
        }
        t.want_back = true;
        t.lock.unlock();
        const io = s.io;
        while (true) {
            t.take();
            const is_done = t.done;
            const back = !t.parked and !t.slot_released;
            const err = t.err;
            t.lock.unlock();
            if (is_done) return err orelse error.StreamRefused;
            if (back) return;
            std.Io.sleep(io, .fromMicroseconds(500), .awake) catch return error.StreamRefused;
        }
    }

    /// Scheduler thread: park every grow ticket the tool is about to run
    /// (want_back false, parked true) and release its slot (item 6).
    fn parkGrows(s: *Scheduler) void {
        for (s.active.items) |t| {
            if (!t.grow_mode) continue;
            t.take();
            const want = t.parked and !t.want_back and !t.slot_released;
            // claim the release here, under the lock: reacquireGrow/cancelGrow
            // in the gap below must see a truly parked ticket, not cancel a
            // park parkGrows is already carrying out (it would strand t with
            // rd == null on a freed slot)
            if (want) t.slot_released = true;
            t.lock.unlock();
            if (!want) continue;
            if (s.park_hook) |h| h.f(h.ctx);
            const ss = s.sessionOf(t.slot);
            if (!t.ended and t.fed > t.start) {
                // keep the fed prefix: history to t.fed, spans trimmed (as finish)
                var n: usize = 0;
                while (n < ss.st.spans.items.len and ss.st.spans.items[n].start < ss.st.pos) n += 1;
                ss.st.truncateSpans(n);
                ss.img_hashes.shrinkRetainingCapacity(@min(n, ss.img_hashes.items.len));
                ss.history.appendSlice(s.gpa, t.prompt[t.start..t.fed]) catch ss.forget();
            }
            const pd = @import("../engine/prefill_dev.zig");
            pd.dropKept(&ss.st); // as finish's retire: the slot's next owner must not inherit these
            pd.dropSel(&ss.st);
            pd.releaseLong(&ss.st);
            if (t.rd) |r| r.deinit(s.gpa);
            t.rd = null;
            if (s.marks.fetchRemove(t) != null) {}
            const slot = t.slot;
            s.slots.release(slot);
        }
    }

    /// Scheduler thread: re-admit parked grow tickets that want back, on a
    /// slot holding their fed prefix if one is free (else any free slot:
    /// the fed prefix travels in `owned`, so begin redoes reuse + redrives
    /// `fed` from t.start over the new slot's state via the stash).
    fn unparkGrows(s: *Scheduler) void {
        var i: usize = 0;
        while (i < s.active.items.len) {
            const t = s.active.items[i];
            t.take();
            const want = t.parked and t.want_back and t.slot_released;
            t.lock.unlock();
            if (!want) {
                i += 1;
                continue;
            }
            // cancelled (cancelGrow, a stop): retire it here, never re-admit it
            // onto a free slot (reuse would evict that slot's conversation) just
            // to finish it on the next line of tick
            if (t.cancel.load(.acquire)) {
                s.retireReleased(t); // its slot is free: finish() would touch another request's session
                s.done(t, error.ClientDisconnected);
                continue; // active shrank
            }
            const slot = s.slots.pickIndex(t.prompt, t.images) catch |e| {
                if (e != error.AllBusy) { // only AllBusy retries: any other error ends it
                    s.retireReleased(t); // its slot is free: finish() would touch another request's session
                    s.done(t, e);
                    continue; // active shrank
                }
                i += 1;
                continue;
            };
            _ = s.active.orderedRemove(i);
            s.beginParked(t, slot) catch |e| {
                s.sessionOf(slot).forget();
                s.slots.release(slot); // pickIndex marked it busy: retireReleased never frees it
                s.retireReleased(t);
                s.done(t, e);
            };
        }
    }

    fn beginParked(s: *Scheduler, t: *Ticket, slot: usize) !void {
        const ss = s.sessionOf(slot);
        if (ss.disk) |*d| d.saver = &s.saver;
        ss.st.dev = null;
        ss.prefixes = &s.cache;
        ss.images = t.images;
        defer ss.images = &.{};
        const part = s.near(t.prompt);
        const r = try ss.reuse(t.prompt);
        if (t.fed > r.start) {
            // the parked prefix was fed on the old slot: on this slot, refed
            // from the reused end is handled by prefillChunk (t.fed reset)
            t.fed = r.start;
        }
        _ = try ss.room(t.prompt.len, t.max_tokens);
        // the stash belongs to the old slot: a rollback must restore THIS
        // slot's reused end, not the old slot's state (finish() restores it)
        if (t.stash) |sn| {
            sn.deinit();
            s.gpa.destroy(sn);
            t.stash = null;
        }
        if (t.grow_mode) {
            const sn = try s.gpa.create(Snapshot);
            var inited = false;
            errdefer {
                if (inited) sn.deinit();
                s.gpa.destroy(sn);
            }
            sn.* = try Snapshot.init(s.gpa, &ss.st);
            inited = true;
            try sn.save(&ss.st);
            t.stash = sn;
            t.stash_img_n = @min(ss.img_hashes.items.len, sn.spans_len);
        }
        const opts = s.drafts.options(slot, ss);
        const stream_fed = if (opts) |o| o.drafter.accept != null else false;
        t.rd = try decode.Round.init(s.gpa, s.model, opts, stream_fed);
        if (opts) |o| { // as begin: the drafters see the reused prefix (the slot's may hold another conversation)
            const saved = s.drafts.enter(slot);
            defer s.drafts.leave(slot, saved);
            if (o.drafter.prompt) |p| p(o.drafter.ctx, t.prompt[0..r.start], r.kept);
            if (o.alt) |a| if (a.prompt) |p| p(a.ctx, t.prompt[0..r.start], r.kept);
        }
        t.slot = slot;
        t.start = r.start;
        t.reused = r.start;
        t.take();
        t.parked = false;
        t.want_back = false;
        t.slot_released = false;
        t.lock.unlock();
        try s.active.append(s.gpa, t);
        const mk = ss.marks(t.prompt, t.fed, part);
        if (mk[2] > 0) s.marks.put(s.gpa, t, mk) catch {};
    }

    /// End t's request (normally or cancelled): its state stays consistent for the next turn.
    pub fn finish(s: *Scheduler, t: *Ticket) void {
        if (t.slot_released) { // parked: the slot is another request's now, never touch it
            s.retireReleased(t);
            return s.done(t, error.ClientDisconnected);
        }
        const ss = s.sessionOf(t.slot);
        if (s.bd) |*b| b.detach(&ss.st) catch {
            ss.forget();
        };
        // a prompt cut short keeps the chunks done, so a retry resumes; images not reached
        // go in again with it (as Session)
        if (!t.ended) {
            if (t.rollback) { // a streamed prefill the text did not extend: undo it whole
                if (t.stash) |sn| sn.restore(&ss.st) catch ss.forget();
                ss.history.shrinkRetainingCapacity(@min(t.start, ss.history.items.len));
                ss.img_hashes.shrinkRetainingCapacity(@min(t.stash_img_n, ss.img_hashes.items.len));
            } else {
                var n: usize = 0;
                while (n < ss.st.spans.items.len and ss.st.spans.items[n].start < ss.st.pos) n += 1;
                ss.st.truncateSpans(n);
                ss.img_hashes.shrinkRetainingCapacity(@min(n, ss.img_hashes.items.len));
                if (t.fed > t.start) ss.history.appendSlice(s.gpa, t.prompt[t.start..t.fed]) catch ss.forget();
            }
        }
        if (t.spec) {
            if (t.ended) s.spec_runs += 1 else s.spec_cut += 1;
            s.spec_tokens += t.fed - t.start;
        }
        s.retire(t);
        s.done(t, null);
    }

    pub fn fail(s: *Scheduler, t: *Ticket, e: anyerror) void {
        if (t.slot_released) { // parked: as finish, never touch the released slot
            s.retireReleased(t);
            return s.done(t, e);
        }
        const ss = s.sessionOf(t.slot);
        if (s.bd) |*b| b.detach(&ss.st) catch {};
        ss.forget();
        s.retire(t);
        s.done(t, e);
    }

    /// The device path failed: retire it (host from now on) and rewind t to its
    /// chunk start so prefillChunk re-feeds the chunk on the host. The ticket's
    /// `fed` is the chunk start (it only advances on success), and `forget()`
    /// clears the half-advanced state (including any reused prefix, which the
    /// prompt slice re-feeds from t.start). Returns false without a device path.
    pub fn gpuRecover(s: *Scheduler, t: *Ticket, st: *engine.State) bool {
        _ = st;
        const bd = s.bd orelse return false;
        bd.d.gpu.fail(error.GpuSyncFailed);
        var b = bd;
        b.retireAll();
        s.bd = null;
        s.retireDevices();
        const ss = s.sessionOf(t.slot);
        ss.forget();
        t.fed = 0;
        t.start = 0;
        return true;
    }

    /// Detach the retired device trunk from every slot: host steps and the host
    /// prefill must not take the device path (st.dev/st.trunk) or the per-matvec
    /// GPU (st.gpu) again. The slots' states go back to the host (forgetting the
    /// in-flight ones is the caller's job; here just the wiring).
    pub fn retireDevices(s: *Scheduler) void {
        @import("../gpu/hal.zig").noteRetired(error.GpuSyncFailed); // /health says retired after the pointers go
        for (s.slots.sessions) |*x| if (x.*) |*ss| {
            ss.st.dev = null;
            ss.st.trunk = null;
            ss.st.gpu = null;
        };
    }

    /// Retire a ticket whose slot was already released (parked): free its
    /// own state only, never the (possibly re-owned) old slot's session.
    fn retireReleased(s: *Scheduler, t: *Ticket) void {
        t.counts.deinit(s.gpa);
        if (t.guard) |*g| g.deinit(s.gpa);
        for (s.active.items, 0..) |x, i| if (x == t) {
            _ = s.active.orderedRemove(i);
            break;
        };
        _ = s.marks.remove(t);
        if (t.rd) |r| r.deinit(s.gpa);
        t.rd = null;
        t.watch.deinit(s.gpa);
        if (t.grow_mode) {
            if (t.stash) |sn| {
                sn.deinit();
                s.gpa.destroy(sn);
                t.stash = null;
            }
            t.grow.deinit(s.gpa);
            t.owned.deinit(s.gpa);
        }
    }

    fn retire(s: *Scheduler, t: *Ticket) void {
        if (t.slot_released) return s.retireReleased(t); // parked: the slot is not ours to touch
        const pd = @import("../engine/prefill_dev.zig");
        pd.dropKept(&s.sessionOf(t.slot).st); // a prompt cut short
        pd.dropSel(&s.sessionOf(t.slot).st);
        pd.releaseLong(&s.sessionOf(t.slot).st);
        t.counts.deinit(s.gpa);
        if (t.guard) |*g| g.deinit(s.gpa);
        for (s.active.items, 0..) |x, i| if (x == t) {
            _ = s.active.orderedRemove(i);
            break;
        };
        _ = s.marks.remove(t);
        if (t.rd) |r| r.deinit(s.gpa);
        t.rd = null;
        t.watch.deinit(s.gpa);
        if (t.grow_mode) {
            if (t.stash) |sn| {
                sn.deinit();
                s.gpa.destroy(sn);
                t.stash = null;
            }
            t.grow.deinit(s.gpa);
            t.owned.deinit(s.gpa);
        }
        if (!t.slot_released) s.slots.release(t.slot); // parked: already free (item 6)
        t.slot_released = false;
    }

    /// The last touch of t: its connection may free it once done is set. A refusal keeps
    /// kv_room's fit count for the client's message.
    fn done(_: *Scheduler, t: *Ticket, e: ?anyerror) void {
        t.take();
        t.err = e;
        if (e) |x| if (x == error.ContextTooLargeForMemory) {
            t.fit = engine.kv_room.last_fit;
        };
        t.done = true;
        t.lock.unlock();
    }

    /// Figures as JSON fields (no braces), for /health. Read without the scheduler's lock.
    pub fn report(s: *Scheduler, alloc: std.mem.Allocator) ![]u8 {
        const pc = try s.cache.json(alloc);
        defer alloc.free(pc);
        const w = s.lastWarm();
        const how = if (w.err) |e| @errorName(e) else if (w.how) |h| @tagName(h) else "none";
        return std.fmt.allocPrint(alloc, "\"read_ahead\":{{\"runs\":{d},\"cut\":{d},\"tokens\":{d},\"skipped\":{d}}},\"batch\":{{\"steps\":{d},\"tokens\":{d},\"max_streams\":{d},\"device_batches\":{d},\"streams_without_vram\":{d},\"drafted\":{d},\"accepted\":{d},\"two_branch_rounds\":{d},\"drafts_without_room\":{d},\"mirror_rows\":{d},\"cpu_attention_rows\":{d}}},\"warm_prompt\":{{\"tokens\":{d},\"how\":\"{s}\",\"ms\":{d}}},{s}", .{ s.spec_runs, s.spec_cut, s.spec_tokens, s.spec_skipped, s.steps, s.tokens, s.max_batch, if (s.bd) |b| b.steps else 0, if (s.bd) |b| b.on_host else 0, s.drafted, s.accepted, s.trees, s.undrafted, if (s.bd) |b| b.mirror_rows else 0, if (s.bd) |b| b.cpu_rows else 0, w.tokens, how, w.ms, pc });
    }
};

fn now(io: std.Io) u64 {
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}

test {
    _ = @import("scheduler_test.zig");
    _ = @import("defer_sched_test.zig");
    _ = @import("stop_sched_test.zig");
    _ = @import("disk_sched_test.zig");
    _ = @import("draft_test.zig");
}
