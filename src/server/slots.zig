//! Conversation slots: up to N Sessions over one Model, Pool and GPU, so two agents taking
//! turns each keep their own prefix instead of evicting the other's. A prompt goes to the
//! slot whose history (or last prompt) is its longest exact token prefix, else to a free
//! slot, else to the least recently used one, reset. Slots serving a request are busy:
//! never matched, reset or evicted (server/scheduler.zig runs several at once).
//!
//! Device step: Dev keeps one set of GDN buffers, not one per state. A Session pushes its
//! GDN state up before decode and pulls it back after (resident prefill does the same around
//! its chunks), so between requests every slot's state is on the host and the next slot's
//! push overwrites the buffers. The MTP drafter is shared too: its cache follows whichever
//! slot ran last and resets when the prefix differs (drafts are verified either way).
const std = @import("std");
const engine = @import("../engine/model.zig");
const Session = engine.Session;
const Image = @import("../engine/session.zig").Image;
const shutdown = @import("../sys/shutdown.zig");
const max_streams = @import("../engine/batch_dev.zig").max_streams;

/// What every slot's Session gets (serve's settings).
pub const Settings = struct {
    pool: ?*engine.Pool = null,
    max_context: usize = 1 << 20,
    speculative: ?engine.spec.Options = null,
    lookup_depth: usize = 0,
    disk: @FieldType(Session, "disk") = null,
    output: ?engine.RestrictedOutput = null,
    gpu: @FieldType(engine.State, "gpu") = null,
    dev: @FieldType(engine.State, "dev") = null,
    prefill_chunk: usize = 512,
    /// Saved conversations: idle, evicted and shut-down slots go there (Session.saveConv).
    conv: @FieldType(Session, "conv") = null,
    /// The shared prefix cache (serial serving; the scheduler has its own) and <|im_start|>.
    prefixes: @FieldType(Session, "prefixes") = null,
    turn: ?u32 = null,
};

/// A slot's figures as of its last request (read by /health without the model lock).
pub const Stat = struct {
    live: bool = false,
    tokens: usize = 0, // history length
    kv_bytes: usize = 0, // KV pages of its state and snapshot, shared ones once
    state_bytes: usize = 0, // recurrent state, its snapshot copy included
    reused: usize = 0, // prompt tokens the last request skipped
    requests: u64 = 0,
    used: u64 = 0, // LRU tick
    used_ns: u64 = 0, // wall clock at the last release (idle saves)
    gen: u64 = 0, // the session's counters, summed into the totals
    reuses: u64 = 0,
    loads: u64 = 0,
};

pub const Slots = struct {
    gpa: std.mem.Allocator,
    model: *const engine.Model,
    settings: Settings,
    sessions: []?Session,
    stats: []Stat,
    busy: []bool,
    /// Bytes all slots may hold (KV plus recurrent state); the serving slot always stays.
    budget: usize,
    clock: u64 = 0,
    active: ?usize = null,
    evictions: u64 = 0,
    retired: Stat = .{}, // counters of evicted sessions
    lock: std.atomic.Mutex = .unlocked, // guards stats, retired, evictions
    /// Told when a request starts and ends (the memory governor, gov/governor.zig).
    hook: ?Hook = null,

    pub const Hook = struct {
        ctx: *anyopaque,
        enter: *const fn (*anyopaque) void,
        leave: *const fn (*anyopaque) void,
        /// Whether speculative work may start now (null: always).
        spare: ?*const fn (*anyopaque) bool = null,
    };

    pub fn init(gpa: std.mem.Allocator, model: *const engine.Model, settings: Settings, n: usize, budget: usize) !Slots {
        if (n > max_streams) return error.TooManySessions; // the rounds' stack arrays hold max_streams
        const sessions = try gpa.alloc(?Session, @max(1, n));
        errdefer gpa.free(sessions);
        @memset(sessions, null);
        const stats = try gpa.alloc(Stat, sessions.len);
        errdefer gpa.free(stats);
        @memset(stats, .{});
        const busy = try gpa.alloc(bool, sessions.len);
        @memset(busy, false);
        return .{ .gpa = gpa, .model = model, .settings = settings, .sessions = sessions, .stats = stats, .busy = busy, .budget = budget };
    }

    pub fn deinit(self: *Slots) void {
        for (self.sessions) |*s| if (s.*) |*x| x.deinit();
        self.gpa.free(self.sessions);
        self.gpa.free(self.stats);
        self.gpa.free(self.busy);
    }

    /// The session for `prompt` (with `images`, set on it), made or reset as needed; call
    /// finish after generating.
    /// A prompt the session would refuse evicts nothing.
    pub fn pick(self: *Slots, prompt: []const u32, images: []const Image) !*Session {
        const i = try self.pickIndex(prompt, images);
        self.active = i;
        return &self.sessions[i].?;
    }

    /// pick's slot index, marked busy until release (error.AllBusy: none free).
    pub fn pickIndex(self: *Slots, prompt: []const u32, images: []const Image) !usize {
        return self.pickWith(prompt, images, false);
    }

    /// A free slot's index for streaming prefill: longest-prefix free slot, or a
    /// never-used one; error.AllBusy when every slot is busy. Never evicts,
    /// never waits: the caller refuses the stream instead (item 2's release
    /// pairs with this take in agent.zig's doneHeld).
    pub fn pickFreeIndex(self: *Slots, prompt: []const u32, images: []const Image) !usize {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (prompt.len >= self.settings.max_context) return error.ContextTooLong;
        if (self.hook) |h| h.enter(h.ctx);
        errdefer if (self.hook) |h| h.leave(h.ctx);
        var best: ?usize = null;
        var best_len: usize = 0;
        var free: ?usize = null;
        for (self.sessions, 0..) |*s, i| {
            if (self.busy[i]) continue;
            const x = &(s.* orelse {
                if (free == null) free = i;
                continue;
            });
            const h = prefixLen(x.history.items, prompt);
            const p = prefixLen(x.snap_tokens.items, prompt);
            const spans = x.st.spans.items.len;
            const snap_spans = if (x.snap) |sn| @min(sn.spans_len, spans) else 0;
            const n = @max(
                if (h > 0 and imagesMatch(x, images, h, spans)) h else 0,
                if (p > 0 and imagesMatch(x, images, p, snap_spans)) p else 0,
            );
            if (n > best_len) {
                best_len = n;
                best = i;
            }
        }
        const i = best orelse free orelse return error.AllBusy;
        if (self.sessions[i] == null) self.sessions[i] = try self.make();
        self.clock += 1;
        self.take();
        self.busy[i] = true;
        self.stats[i].used = self.clock;
        self.lock.unlock();
        const s = &self.sessions[i].?;
        const per_token = perConversation(self.model, 1) - perConversation(self.model, 0);
        const snap_state = if (s.snap == null) stateBytes(s) else 0;
        self.enforce(i, (prompt.len - best_len) * per_token + snap_state, prompt.len);
        s.images = images;
        return i;
    }

    /// pickIndex for a draft (speculative prefill): never evicts, never goes over the
    /// budget or the RAM free, never wakes a paused server (error.NoRoom: skip it).
    pub fn pickSpec(self: *Slots, prompt: []const u32) !usize {
        return self.pickWith(prompt, &.{}, true);
    }

    /// pickIndex for a draft with images: never evicts, never over budget/RAM.
    pub fn pickSpecImages(self: *Slots, prompt: []const u32, images: []const Image) !usize {
        return self.pickWith(prompt, images, true);
    }

    fn pickWith(self: *Slots, prompt: []const u32, images: []const Image, spec: bool) !usize {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (prompt.len >= self.settings.max_context) return error.ContextTooLong;
        if (spec) if (self.hook) |h| if (h.spare) |f| if (!f(h.ctx)) return error.NoRoom;
        if (self.hook) |h| h.enter(h.ctx);
        errdefer if (self.hook) |h| h.leave(h.ctx);
        var best: ?usize = null;
        var best_len: usize = 0;
        var free: ?usize = null;
        var lru: ?usize = null;
        for (self.sessions, 0..) |*s, i| {
            if (self.busy[i]) continue;
            const x = &(s.* orelse {
                if (free == null) free = i;
                continue;
            });
            const h = prefixLen(x.history.items, prompt);
            const p = prefixLen(x.snap_tokens.items, prompt);
            const spans = x.st.spans.items.len;
            const snap_spans = if (x.snap) |sn| @min(sn.spans_len, spans) else 0;
            var n = @max(
                if (h > 0 and imagesMatch(x, images, h, spans)) h else 0,
                if (p > 0 and imagesMatch(x, images, p, snap_spans)) p else 0,
            );
            if (n == 0 and !spec) { // no exact extension: the slot sharing the longest common
                // prefix (a rewritten early turn) still wins over a free one, so the
                // periodic prefix cache can restore that shared part instead of
                // re-prefilling it; drafts keep their home-slot rule below
                const l = @max(Session.lcp(x.history.items, prompt), Session.lcp(x.snap_tokens.items, prompt));
                if (l > 0 and imagesMatch(x, images, l, spans) and (x.snap == null or imagesMatch(x, images, l, snap_spans)))
                    n = l;
            } else if (spec and n == 0) { // a draft's home slot: the one sharing the longest history prefix
                const l = @max(Session.lcp(x.history.items, prompt), Session.lcp(x.snap_tokens.items, prompt));
                if (l > 0) n = l;
            }
            if (n > best_len) {
                best_len = n;
                best = i;
            }
            if (lru == null or self.stats[i].used < self.stats[lru.?].used) lru = i;
        }
        if (spec and best == null and free == null) return error.NoRoom; // no one's slot to take
        // a diverged prompt's LCP pick only stands as best when this request would
        // otherwise evict: with a free slot to take, the free slot wins and the
        // shared part comes from the prefix cache either way
        const lcp_only = !spec and best != null and best_len < prompt.len and
            !extendsExact(self.sessions[best.?].?.history.items, prompt) and
            !extendsExact(self.sessions[best.?].?.snap_tokens.items, prompt);
        // Under a tight budget the LCP slot must not stand either: enforce() would
        // evict a second (LRU) conversation to make this one's room, so the LRU
        // victim is taken instead, exactly as before this pick existed.
        const per0 = if (lcp_only) perConversation(self.model, 1) - perConversation(self.model, 0) else 0;
        const snap0 = if (lcp_only) (if (self.sessions[best.?]) |*x| (if (x.snap == null) stateBytes(x) else 0) else 0) else 0;
        const tight = lcp_only and free == null and self.usedBytes() +| (prompt.len - best_len) * per0 +| snap0 > self.budget;
        const i = if (lcp_only and free != null)
            free.?
        else if (tight and lru != null)
            lru.?
        else
            best orelse free orelse lru orelse return error.AllBusy;
        if (spec) { // room for the prefill without evicting anyone, in budget and in RAM
            const per = perConversation(self.model, 1) - perConversation(self.model, 0);
            const snap = if (self.sessions[i]) |*x| (if (x.snap == null) stateBytes(x) else 0) else 2 * recurrentBytes(self.model);
            const extra = (prompt.len - best_len) * per + snap;
            if (self.usedBytes() +| extra > self.budget) return error.NoRoom;
            if (engine.kv_room.avail()) |a| if (a < 2 * extra + engine.kv_room.margin) return error.NoRoom;
        }
        if (best == null and self.sessions[i] != null) self.evict(i);
        if (self.sessions[i] == null) self.sessions[i] = try self.make();
        self.clock += 1;
        self.take();
        self.busy[i] = true;
        self.stats[i].used = self.clock;
        self.lock.unlock();
        const s = &self.sessions[i].?;
        // room for the prefill: KV of the tokens to feed, the snapshot's state copy if new
        const per_token = perConversation(self.model, 1) - perConversation(self.model, 0);
        const snap_state = if (s.snap == null) stateBytes(s) else 0;
        self.enforce(i, (prompt.len - best_len) * per_token + snap_state, prompt.len);
        s.images = images;
        return i;
    }

    /// After a request on the active slot (errors too): record its figures, keep the budget.
    pub fn finish(self: *Slots) void {
        self.release(self.active orelse return);
        self.active = null;
    }

    /// After a request on slot i (errors too): record its figures, keep the budget.
    pub fn release(self: *Slots, i: usize) void {
        self.record(i);
        self.take();
        self.busy[i] = false;
        self.lock.unlock();
        self.enforce(i, 0, self.stats[i].tokens);
        if (self.hook) |h| h.leave(h.ctx);
    }

    /// A new budget, enforced now: between requests only (the governor holds its gate).
    /// The most recently used slot always stays.
    pub fn setBudget(self: *Slots, b: usize) void {
        self.take();
        self.budget = b;
        self.lock.unlock();
        var mru: ?usize = null;
        for (self.sessions, 0..) |s, i| {
            if (s != null and (mru == null or self.stats[i].used > self.stats[mru.?].used)) mru = i;
        }
        self.enforce(self.active orelse mru orelse return, 0, null); // a lowered budget: no exception
    }

    fn make(self: *Slots) !Session {
        const c = self.settings;
        var s = try Session.init(self.gpa, self.model, c.pool);
        errdefer s.deinit();
        if (c.lookup_depth > 0) s.lookup = try engine.spec.Lookup.init(self.gpa, c.lookup_depth, .{});
        s.max_context = c.max_context;
        s.speculative = c.speculative;
        s.disk = c.disk;
        s.conv = c.conv;
        s.prefixes = c.prefixes;
        s.turn = c.turn;
        s.output = c.output;
        s.st.gpu = c.gpu;
        s.st.dev = c.dev;
        s.st.trunk = c.dev;
        s.st.prefill_chunk = c.prefill_chunk;
        return s;
    }

    fn record(self: *Slots, i: usize) void {
        const s = &self.sessions[i].?;
        const kv = kvBytes(s);
        const fixed = stateBytes(s);
        self.take();
        defer self.lock.unlock();
        const st = &self.stats[i];
        st.* = .{ .live = true, .tokens = s.history.items.len, .kv_bytes = kv, .state_bytes = fixed, .reused = s.reused_tokens, .requests = st.requests + 1, .used = st.used, .used_ns = nowNs(), .gen = s.tokens_generated, .reuses = s.prefix_reuses, .loads = s.disk_loads };
    }

    /// Evict slot i, not being served (saved first, as every eviction): the scheduler's
    /// room for a request (kv_share.zig). false: busy or empty.
    pub fn dropIdle(self: *Slots, i: usize) bool {
        if (self.sessions[i] == null or self.processing(i)) return false;
        self.evict(i);
        return true;
    }

    fn evict(self: *Slots, i: usize) void {
        self.sessions[i].?.saveConv();
        self.sessions[i].?.deinit();
        self.sessions[i] = null;
        self.take();
        if (self.active == i) self.active = null;
        defer self.lock.unlock();
        const st = self.stats[i];
        self.retired.gen += st.gen;
        self.retired.reuses += st.reuses;
        self.retired.loads += st.loads;
        self.evictions += 1;
        self.stats[i] = .{};
    }

    /// Save the conversations idle for `idle_ns` (none busy is touched; the caller owns
    /// the sessions, as the scheduler thread does; the governor's gate keeps its evictions
    /// out). Near a stop's forced exit none is started (sys/shutdown.zig).
    pub fn saveIdle(self: *Slots, idle_ns: u64) void {
        if (self.settings.conv == null or self.due(idle_ns) == null) return;
        // the gate only when one is due: entering marks the server busy for the governor
        if (self.hook) |h| h.enter(h.ctx);
        defer if (self.hook) |h| h.leave(h.ctx);
        while (self.due(idle_ns)) |i| {
            if (shutdown.overdue()) return;
            const x = &self.sessions[i].?;
            x.saveConv();
            if (x.convPending()) return; // failed or cut short: not again this sweep
        }
    }

    /// A slot not being served, idle `idle_ns`, whose conversation is not on disk yet.
    fn due(self: *Slots, idle_ns: u64) ?usize {
        const now = nowNs();
        for (self.sessions, 0..) |*s, i| if (s.*) |*x| {
            self.take();
            const ok = !self.busy[i] and self.stats[i].used_ns + idle_ns <= now;
            self.lock.unlock();
            if (ok and x.convPending()) return i;
        };
        return null;
    }

    /// Save every conversation not being served (a stop); how many of them are left.
    pub fn saveAll(self: *Slots) usize {
        self.saveIdle(0);
        return self.unsaved();
    }

    /// Conversations not being served whose state is not on disk yet.
    pub fn unsaved(self: *Slots) usize {
        var n: usize = 0;
        for (self.sessions, 0..) |*s, i| if (s.*) |*x| {
            self.take();
            const busy = self.busy[i];
            self.lock.unlock();
            n += @intFromBool(!busy and x.convPending());
        };
        return n;
    }

    /// Bytes the live slots hold now (walks the states: under the model lock only).
    pub fn usedBytes(self: *Slots) usize {
        var n: usize = 0;
        for (self.sessions) |*s| if (s.*) |*x| {
            n += kvBytes(x) + stateBytes(x);
        };
        return n;
    }

    /// Room for `extra` more bytes on slot `keep` (a reply growing): idle conversations go
    /// first, as for a prompt (pick), with enforce's side-request exception (`keep_tokens`:
    /// the slot's history now, as release() judges it). The bytes left under the budget after.
    pub fn makeRoom(self: *Slots, keep: usize, extra: usize, keep_tokens: ?usize) usize {
        self.enforce(keep, extra, keep_tokens);
        return self.budget -| self.usedBytes();
    }

    /// Evict least recently used slots other than `keep` while they and `extra` bytes to
    /// come are over budget. One exception, for side requests (title, summary, classifier
    /// between an agent's turns): while the serving slot is short, short idle slots go
    /// first, and when the only idle slot left is one long conversation the newcomer's
    /// small overage stands instead of evicting it. The budget is re-enforced on every
    /// later release; a long newcomer, and a lowered budget, evict least recently used.
    /// `keep_tokens`: the serving slot's whole history once this request is in (the
    /// prompt at pick, the recorded history at release); null: no exception.
    fn enforce(self: *Slots, keep: usize, extra: usize, keep_tokens: ?usize) void {
        const side = if (keep_tokens) |kt| kt < side_keep_min_tokens else false;
        while (self.usedBytes() +| extra > self.budget) {
            var victim: ?usize = null;
            var short: ?usize = null;
            var idle: usize = 0;
            for (self.sessions, 0..) |s, i| {
                if (s == null or i == keep or self.busy[i]) continue;
                idle += 1;
                if (victim == null or self.stats[i].used < self.stats[victim.?].used) victim = i;
                if (self.stats[i].tokens < side_keep_min_tokens and (short == null or self.stats[i].used < self.stats[short.?].used)) short = i;
            }
            const v = victim orelse return;
            if (side) {
                if (short) |sv| {
                    self.evict(sv);
                    continue;
                }
                if (idle == 1) return; // only one long conversation left idle: it stays
            }
            self.evict(v);
        }
    }

    /// Tokens at or above which a conversation counts as long (a side request's
    /// whole prompt is far below this; a real conversation passes it quickly).
    const side_keep_min_tokens: usize = 256;

    fn take(self: *Slots) void {
        while (!self.lock.tryLock()) std.atomic.spinLoopHint();
    }

    pub fn processing(self: *Slots, i: usize) bool {
        self.take();
        defer self.lock.unlock();
        return self.busy[i];
    }

    /// The slots and totals as JSON fields (no braces), for /health.
    pub fn report(self: *Slots, alloc: std.mem.Allocator) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        self.take();
        defer self.lock.unlock();
        var t = self.retired;
        var held: usize = 0;
        try out.appendSlice(alloc, "\"sessions\":[");
        for (self.stats, 0..) |st, i| {
            t.gen += st.gen;
            t.reuses += st.reuses;
            t.loads += st.loads;
            held += st.kv_bytes + st.state_bytes;
            try out.print(alloc, "{s}{{\"slot\":{d},\"live\":{},\"tokens\":{d},\"kv_bytes\":{d},\"state_bytes\":{d},\"reused_tokens\":{d},\"requests\":{d},\"last_used\":{d}}}", .{ if (i > 0) "," else "", i, st.live, st.tokens, st.kv_bytes, st.state_bytes, st.reused, st.requests, st.used });
        }
        try out.print(alloc, "],\"session_bytes\":{d},\"session_budget\":{d},\"session_evictions\":{d},\"prefix_reuses\":{d},\"disk_cache_loads\":{d},\"tokens_generated\":{d}", .{ held, self.budget, self.evictions, t.reuses, t.loads, t.gen });
        if (self.settings.conv) |c| try out.print(alloc, ",\"conv_saves\":{d},\"conv_loads\":{d}", .{ c.saves.load(.monotonic), c.loads.load(.monotonic) });
        return out.toOwnedSlice(alloc);
    }
};

fn nowNs() u64 {
    return @intCast(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake).nanoseconds);
}

/// Whether the first `spans` images in s's state are the prompt's images before `upto`, as
/// Session checks before reusing (pad tokens are the same for every image).
fn imagesMatch(s: *const Session, images: []const Image, upto: usize, spans: usize) bool {
    var n: usize = 0;
    for (images) |img| {
        if (img.start >= upto) break;
        if (n >= spans or n >= s.img_hashes.items.len or s.img_hashes.items[n] != img.hash or s.st.spans.items[n].start != img.start) return false;
        n += 1;
    }
    return n == spans or s.st.spans.items[n].start >= upto;
}

/// prefix.len if it starts prompt (an exact retry included), else 0.
/// Whether saved `prefix` is a prefix of `prompt` (an exact extension or retry).
fn extendsExact(prefix: []const u32, prompt: []const u32) bool {
    return prefix.len > 0 and prefix.len <= prompt.len and std.mem.eql(u32, prefix, prompt[0..prefix.len]);
}

fn prefixLen(prefix: []const u32, prompt: []const u32) usize {
    if (prefix.len == 0 or prefix.len > prompt.len) return 0;
    return if (std.mem.eql(u32, prefix, prompt[0..prefix.len])) prefix.len else 0;
}

/// KV page bytes of a session's state and snapshot; a page both hold counts once.
pub fn kvBytes(s: *Session) usize {
    var n: usize = 0;
    for (s.st.layers, 0..) |*ls, li| {
        const as = if (ls.attn) |*a| a else continue;
        const snap = if (s.snap) |*sn| sn.layers[li].kv else null;
        for (as.rows(), 0..) |r, j| {
            n += r.heldBytes();
            const sr = (snap orelse continue)[j];
            for (sr.pages.items, 0..) |p, k| {
                if (k >= r.pages.items.len or r.pages.items[k] != p) n += sr.pageBytes();
            }
        }
    }
    return n;
}

/// Recurrent (GDN) state bytes, doubled for the snapshot's copy once there is one.
fn stateBytes(s: *const Session) usize {
    var n: usize = 0;
    for (s.st.layers) |ls| if (ls.gdn) |g| {
        n += (g.s.len + g.hist.len) * @sizeOf(f32);
    };
    return if (s.snap != null) 2 * n else n;
}

/// Bytes one conversation of `ctx` tokens holds: BF16 K and V and the index keys of every
/// attention layer, plus the recurrent state twice (the snapshot's copy).
pub fn perConversation(model: *const engine.Model, ctx: usize) usize {
    return ctx * engine.kv_room.tokenBytes(model, .bf16) + ctx * engine.kv_room.groupBytes(model) / @max(1, model.cfg.idx_group) + 2 * recurrentBytes(model);
}

fn recurrentBytes(model: *const engine.Model) usize {
    const c = &model.cfg;
    const cd = 2 * c.num_k_heads * c.k_head_dim + c.num_v_heads * c.v_head_dim;
    var rec: usize = 0;
    for (model.layers) |l| if (l.kind == .linear_attention) {
        rec += (c.num_v_heads * c.k_head_dim * c.v_head_dim + (c.conv_kernel - 1) * cd) * @sizeOf(f32);
    };
    return rec;
}

/// The default budget: half the RAM free after loading, at least one working-size
/// conversation (placement.working), at most `n` of `ctx` (a cap, not a reservation).
pub fn defaultBudget(model: *const engine.Model, ctx: usize, n: usize, avail: usize) usize {
    const one = perConversation(model, @min(ctx, engine.placement.working));
    return std.math.clamp(avail / 2, one, @max(one, perConversation(model, ctx) *| @max(1, n)));
}

/// availableRam, null when unknown.
pub fn knownRam(io: std.Io) ?u64 {
    const r = availableRam(io);
    return if (r == std.math.maxInt(usize)) null else r;
}

/// Available RAM in bytes (Windows/macOS via os.macMem, Linux via /proc/meminfo; unknown: maxInt).
pub fn availableRam(io: std.Io) usize {
    if (@import("../sys/os.zig").macMem()) |m| {
        return @as(usize, @intCast(@min(m.avail, std.math.maxInt(usize)))) -| @import("../engine/warm.zig").pendingBytes();
    }
    var buf: [4096]u8 = undefined;
    const raw = std.Io.Dir.cwd().readFile(io, "/proc/meminfo", &buf) catch return std.math.maxInt(usize);
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        var it = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
        const kb = std.fmt.parseInt(usize, it.next() orelse break, 10) catch break;
        return (kb * 1024) -| @import("../engine/warm.zig").pendingBytes(); // the experts copy to come
    }
    return std.math.maxInt(usize);
}

test {
    _ = @import("slots_test.zig");
    _ = @import("conv_slots_test.zig");
}
