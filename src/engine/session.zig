const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const model_zig = @import("model.zig");
const spec = @import("spec.zig");
const sampler = @import("../tok/sampler.zig");
const Snapshot = @import("snapshot.zig").Snapshot;
const gdn_round = @import("gdn_round.zig");
const ttft = @import("ttft.zig");
const disk_cache = @import("disk_cache.zig");
const disk_saver = @import("disk_saver.zig");
const prefill = @import("prefill.zig");
const verify_dev = @import("verify_dev.zig");
const Gpu = @import("gpu.zig").Gpu;
const Constraint = @import("../tok/grammar_constraint.zig").Constraint;
const Tokenizer = @import("../tok/bpe.zig").Tokenizer;
const constrained = @import("constrained.zig");
const prefix_cache = @import("prefix_cache.zig");
const PrefixCache = prefix_cache.Cache;
const kv_room = @import("kv_room.zig");
const ConvStore = @import("conv_store.zig").Store;
const spec_sel = @import("spec_sel.zig");
const think_budget = @import("think_budget.zig");
const predict_trace = @import("predict_trace.zig");
const repeat_guard = @import("../tok/repeat_guard.zig");
const gen_limit = @import("gen_limit.zig");

/// One conversation's worth of model state, plus the generation loop.
/// An image in a prompt: its pad tokens start at `start`, h x w merged patches, the vision
/// encoder's output [h * w][hidden], a hash of the image's bytes.
pub const Image = struct { start: usize, h: usize, w: usize, emb: []const f32, hash: u64 };

pub const Session = struct {
    pub const GenerationUsage = struct {
        tokens: usize = 0,
        first_ns: u64 = 0,
        last_ns: u64 = 0,
        prompt_ns: u64 = 0,
        work_ns: u64 = 0,
        /// When the request came (the caller's clock, Session.monoNs): total time.
        begin_ns: u64 = 0,

        /// Time to the first token, or null before it (or without a begin).
        pub fn ttftNs(self: GenerationUsage) ?u64 {
            return if (self.begin_ns == 0 or self.tokens == 0) null else self.first_ns -| self.begin_ns;
        }

        fn record(self: *GenerationUsage, now: u64) void {
            if (self.tokens == 0) self.first_ns = now;
            self.last_ns = now;
            self.tokens += 1;
        }

        pub fn decodeNs(self: GenerationUsage) u64 {
            return self.last_ns - self.first_ns;
        }
    };

    /// Optional request-local usage. Records output IDs before text filtering and streaming.
    generation_usage: ?*GenerationUsage = null,

    model: *const model_zig.Model,
    st: model_zig.State,
    gpa: std.mem.Allocator,
    /// Every token the state has consumed, so a follow-up prompt that extends it skips them.
    history: std.ArrayList(u32) = .empty,
    /// Sampling randomness. serve reseeds it for every request (its `seed`, else fresh
    /// entropy: server/http.zig reseed), so one client's reply never depends on another's.
    prng: std.Random.DefaultPrng = .init(0x9042_CAFE),
    output: ?model_zig.RestrictedOutput = null,
    /// The request's grammar (JSON, schema, tool calls), set and cleared by the caller.
    constraint: ?*Constraint = null,
    /// The request's stop strings, set and cleared by the caller: the scheduler ends a
    /// stream at a match before feeding past it (on_token still cuts the text).
    stops: struct { tok: ?*const Tokenizer = null, list: []const []const u8 = &.{} } = .{},
    max_context: usize = 1 << 20,
    /// The KV codec a new conversation starts in (kv_room may switch one to NVFP4).
    kv_base: @import("state.zig").KvCodec = .bf16,
    tokens_generated: u64 = 0,
    /// The last reply stopped because it reached max_tokens (or the context), not on its own.
    truncated: bool = false,
    /// Optional verifier. Tracing and calibration use ordinary decoding. With a device step
    /// rounds verify on the GPU trunk (verify_dev.zig), else on the host. Sampling verifies
    /// any drafter's tokens, MTP's included, as point masses (sampler.verify); greedy output
    /// equals plain decoding.
    speculative: ?spec.Options = null,
    lookup: ?spec.Lookup = null,
    spec_stats: spec.Stats = .{},
    spec_depth: spec.Depth = .{}, // the conversation's (Options.adapt)
    spec_sel: ?*spec_sel.Sel = null, // drafts chosen by expert cost (with adapt, or opt-in)
    spec_sel_tried: bool = false,
    sel_fixed: ?*spec_sel.Sel = null, // expert pricing where Depth does not govern depth
    sel_fixed_tried: bool = false,
    /// CLI-only timing, enabled after the initial sample.
    decode_profile: ?*model_zig.DecodeProfile = null,
    prefix_reuses: u64 = 0,
    reused_tokens: usize = 0,
    /// The prompt tokens that fit when the last generateStream refused for memory
    /// (kv_room.last_fit on this thread; the scheduler's lane sets it from its ticket).
    /// HTTP reads this, never the global: another thread's decide() may have reset it.
    last_fit: ?usize = null,
    /// The reply tokens the last admission granted (room: max_tokens cut to the context and
    /// to RAM), known before the first token; think_budget sizes thinking by it.
    granted: ?usize = null,
    /// The state at the end of the last prompt, and that prompt: the next request usually
    /// repeats it and adds a reply and a tool result, re-rendered a little differently.
    snap: ?Snapshot = null,
    /// Host rounds through the GDN layers (gdn_round), made on the first.
    gdn_rd: ?gdn_round.Round = null,
    /// Long prompts' end states are also kept on disk here (serve sets it), so a restart
    /// or a new agent launch with the same system prompt skips that prefill. With a saver
    /// (the scheduler's) the file is written on its thread, rate-limited; else here.
    disk: ?struct { io: std.Io, dir: []const u8, variant: u64, saver: ?*disk_saver.Saver = null } = null,
    disk_loads: u64 = 0,
    /// Saved conversations (serve and chat set it): saveConv files the end-of-prompt state,
    /// reuse restores the longest one a prompt extends when memory has less.
    conv: ?*ConvStore = null,
    conv_saved: usize = 0, // snap_tokens.len when last saved (0: not saved)
    conv_loads: u64 = 0,
    /// The last restore from `conv`: its tokens and time (0 when there was none).
    restored_tokens: usize = 0,
    restore_ns: u64 = 0,
    /// Where the last reuse came from (null: nothing reused).
    reuse_src: ?prefix_cache.Source = null,
    snap_tokens: std.ArrayList(u32) = .empty,
    /// The next prompt's images (set before generate, cleared by it): where each starts in
    /// the prompt, its merged-patch grid, its encoder output and a hash of its bytes.
    images: []const Image = &.{},
    /// Prompt prefixes' states shared by every slot (server/scheduler.zig).
    prefixes: ?*PrefixCache = null,
    /// <|im_start|>: chat prompts leave entries there at their system turns' ends.
    turn: ?u32 = null,
    runner: ?Runner = null,
    /// A cap on thinking tokens (think_budget.zig), set and cleared by the caller.
    think: ?*think_budget.Budget = null,
    /// Token counts of the reply being generated (sampler penalties), set by streamPlain.
    counts: ?*sampler.Counts = null,
    /// Set by the caller (zn chat, the agent loop, /v1 turns): the repeat guard ends a
    /// looping reply. Never altered: harness callers add a note, /v1 says length. A reply
    /// under `constraint` is never guarded (the grammar's output stays whole).
    guard_repeat: bool = false,
    /// With guard_repeat: the tool-call span the guard skips (repeat_guard.toolSpan); it
    /// does nothing without guard_repeat, so callers leave it set.
    guard_skip: ?repeat_guard.Skip = null,
    /// Repetition guard (tok/repeat_guard.zig): a looping reply ends cleanly with
    /// `looping` set. Owned by the session while generating.
    guard: ?*repeat_guard.Guard = null,
    guard_owned: ?repeat_guard.Guard = null,
    looping: bool = false,
    /// Time caps on each generation (serve's --gen-timeout / --gen-idle), set by the caller;
    /// off by default. A cut ends the reply as at max_tokens, `limit.cut` saying why.
    limit: gen_limit.Limit = .{},
    /// The prompt continues a reply (think_budget): the end-of-prompt snapshot stays put.
    mid_reply: bool = false,
    /// Hashes of the images in the state, in order (st.spans): pad tokens are the same for
    /// every image, so reuse also needs the images to match.
    img_hashes: std.ArrayList(u64) = .empty,
    /// Streaming-prefill bookkeeping (beginStream/feedStream/endStream/rollbackStream).
    stream: StreamState = .{},

    /// A monotonic clock usable without a session (GenerationUsage.begin_ns).
    pub fn monoNs() u64 {
        return @intCast(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake).nanoseconds);
    }

    fn generationNow(self: *const Session) u64 {
        const io = if (self.st.pool) |pool| pool.io else std.Io.Threaded.global_single_threaded.io();
        return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
    }

    pub fn init(gpa: std.mem.Allocator, model: *const model_zig.Model, pool: ?*model_zig.Pool) !Session {
        var st = try model_zig.State.init(gpa, model);
        st.pool = pool;
        st.prefetch = pool != null;
        return .{ .model = model, .st = st, .gpa = gpa, .kv_base = st.kv_codec };
    }

    pub fn deinit(self: *Session) void {
        if (self.snap) |*sn| sn.deinit();
        if (self.gdn_rd) |*r| r.deinit();
        self.snap_tokens.deinit(self.gpa);
        if (self.lookup) |*lookup| lookup.deinit();
        if (self.spec_sel) |s| s.destroy();
        if (self.sel_fixed) |s| s.destroy();
        self.history.deinit(self.gpa);
        self.img_hashes.deinit(self.gpa);
        self.st.routes = null;
        self.st.deinit();
    }

    pub fn forget(self: *Session) void {
        self.st.reset(self.model);
        self.st.kv_codec = self.kv_base;
        self.history.clearRetainingCapacity();
        self.snap_tokens.clearRetainingCapacity(); // the caches it pointed into are gone
        if (self.snap) |*sn| sn.release(); // and its KV pages with them
        self.img_hashes.clearRetainingCapacity();
        self.reused_tokens = 0;
        self.conv_saved = 0;
    }

    /// File the end-of-prompt state in `conv` unless it is there already (an idle,
    /// evicted or shut-down conversation; the state must be on the host).
    pub fn saveConv(self: *Session) void {
        if (!self.convPending()) return;
        const n = self.snap_tokens.items.len;
        // failed: not tried again for this state (cut short by a stop: still pending)
        self.conv.?.save(&self.snap.?, self.snap_tokens.items) catch |e| if (e == error.Interrupted) return;
        self.conv_saved = n;
    }

    /// Whether saveConv has a state to file.
    pub fn convPending(self: *const Session) bool {
        const cs = self.conv orelse return false;
        const sn = if (self.snap) |*x| x else return false;
        const n = self.snap_tokens.items.len;
        return n >= cs.min_tokens and n != self.conv_saved and n == sn.pos and sn.spans_len == 0 and !sn.kv_f32;
    }

    /// Restore from `conv` (or the prefix cache's spill store) if it holds more of `prompt`
    /// than `have` tokens and reading it beats prefilling the difference.
    /// wiped: a load failed after the state was forgotten (nothing in memory is left).
    fn convRestore(self: *Session, prompt: []const u32, have: usize) enum { no, yes, wiped } {
        const cost: prefix_cache.Cost = if (self.prefixes) |pc| pc.cost else .{};
        const spill = if (self.prefixes) |pc| pc.spill else null;
        var cs: *ConvStore = undefined;
        var codec = self.kv_base;
        var best: ?@import("conv_store.zig").Entry = null;
        // either codec: kv_room may have switched the saved conversation to NVFP4
        for ([_]?*ConvStore{ self.conv, if (spill != null and spill != self.conv) spill else null }) |c| {
            const store = c orelse continue;
            for ([_]@TypeOf(codec){ self.kv_base, if (self.kv_base == .bf16) .nvfp4 else .bf16 }) |k| {
                const x = store.match(prompt, k) orelse continue;
                if (best == null or x.n > best.?.n) {
                    best = x;
                    codec = k;
                    cs = store;
                }
            }
        }
        const e = best orelse return .no;
        if (e.n <= have or !cost.reloadWins(e.n - have, e.size) or (self.images.len > 0 and self.images[0].start < e.n)) return .no;
        const t0 = self.generationNow();
        self.forget();
        self.st.kv_codec = codec; // the file's (forget went back to kv_base)
        const n = cs.load(&self.st, prompt, e) orelse {
            self.forget(); // a file that failed halfway may have touched the state
            return .wiped;
        };
        self.history.appendSlice(self.gpa, prompt[0..n]) catch {
            self.forget();
            return .wiped;
        };
        self.restore_ns = self.generationNow() - t0;
        self.restored_tokens = n;
        self.conv_loads += 1;
        return .yes;
    }

    /// Whether the state's images match the prompt's images that start before `upto`.
    fn imagesMatch(self: *const Session, upto: usize) bool {
        var n: usize = 0;
        for (self.images) |img| {
            if (img.start >= upto) break;
            if (n >= self.img_hashes.items.len or self.img_hashes.items[n] != img.hash or self.st.spans.items[n].start != img.start) return false;
            n += 1;
        }
        return n == self.st.spans.items.len or (n < self.st.spans.items.len and self.st.spans.items[n].start >= upto);
    }

    pub fn lcp(a: []const u32, b: []const u32) usize {
        const n = @min(a.len, b.len);
        for (0..n) |i| if (a[i] != b[i]) return i;
        return n;
    }

    fn extends(prefix: []const u32, prompt: []const u32) bool {
        return prefix.len > 0 and prefix.len < prompt.len and std.mem.eql(u32, prefix, prompt[0..prefix.len]);
    }

    /// Where `prompt` starts after reusing this state, its snapshot, the shared prefix
    /// cache or the disk cache (the rest is to prefill); the prompt's new images go into
    /// the state. kept: the state is the last one, or the snapshot's (not rebuilt).
    pub fn reuse(self: *Session, prompt: []const u32) !struct { start: usize, kept: bool, hit: bool = false } {
        const images = self.images;
        var start: usize = 0;
        var kept = true;
        var src: prefix_cache.Source = .slot;
        var own = if ((extends(self.history.items, prompt) or (prompt.len > 0 and std.mem.eql(u32, self.history.items, prompt))) and self.imagesMatch(self.history.items.len)) self.history.items.len else 0;
        // not one a switched conversation left (kv_room): this one starts in its own codec
        const shared = if (self.prefixes) |pc| (if (pc.match(prompt, images)) |e| (if (e.snap.codec == self.kv_base) e else null) else null) else null;
        var snap_len = if (self.snap != null and self.snap.?.intact() and (extends(self.snap_tokens.items, prompt) or (prompt.len > 0 and std.mem.eql(u32, self.snap_tokens.items, prompt)))) self.snap_tokens.items.len else 0;
        self.restored_tokens = 0;
        self.restore_ns = 0;
        self.reuse_src = null;
        const conv = self.convRestore(prompt, @max(own, snap_len, if (shared) |x| x.len else 0));
        if (conv == .wiped) { // only the shared prefixes and the disk cache are left
            own = 0;
            snap_len = 0;
        }
        if (conv == .yes) {
            start = self.history.items.len;
            kept = false;
            src = .disk;
        } else if (own > 0 and (shared == null or shared.?.len <= own)) {
            start = own;
        } else if (shared != null and shared.?.len > snap_len) {
            try shared.?.snap.restore(&self.st);
            self.img_hashes.clearRetainingCapacity();
            self.history.clearRetainingCapacity();
            try self.history.appendSlice(self.gpa, prompt[0..shared.?.len]);
            start = shared.?.len;
            kept = false;
            src = .shared;
            self.prefixes.?.hit(shared.?);
        } else if (snap_len > 0 and blk: {
            try self.snap.?.restore(&self.st);
            self.img_hashes.shrinkRetainingCapacity(self.st.spans.items.len);
            break :blk self.imagesMatch(self.snap_tokens.items.len);
        }) {
            start = self.snap_tokens.items.len;
            self.history.clearRetainingCapacity();
            try self.history.appendSlice(self.gpa, self.snap_tokens.items);
        } else {
            self.forget();
            kept = false;
            if (self.disk) |d| {
                const hit = disk_cache.load(d.io, self.gpa, d.dir, &self.st, prompt, d.variant) catch null;
                // a cached state has no images: no use if the prompt has one inside it
                if (hit != null and (images.len == 0 or images[0].start >= hit.?)) {
                    start = hit.?;
                    try self.history.appendSlice(self.gpa, prompt[0..start]);
                    self.disk_loads += 1;
                    src = .disk;
                } else self.forget(); // a file that failed halfway may have touched the state
            }
        }
        if (start > 0) self.prefix_reuses += 1;
        self.reused_tokens = start;
        self.reuse_src = if (start == 0) null else src;
        if (self.prefixes) |pc| pc.noteReuse(src, start);
        // the new images go into the state at their places in the prompt
        for (images) |img| {
            if (img.start < start) continue;
            try self.st.addImage(img.start, img.h, img.w, img.emb);
            try self.img_hashes.append(self.gpa, img.hash);
        }
        // an exact retry: the state already holds every token, so the first token
        // comes from the head over its last hidden state (nothing new to feed).
        // hit is set by the callers that prefill; the serial path reads it here.
        return .{ .start = start, .kept = kept, .hit = start == prompt.len and prompt.len > 0 };
    }

    /// Prefill prompt[start..], leaving prefix-cache entries at its marks and every
    /// `every` tokens on the way.
    fn prefillMarked(self: *Session, prompt: []const u32, start: usize, part: usize, sink: ?prefill.Sink) !?[]const f32 {
        var at = start;
        const fixed = self.marks(prompt, start, part);
        const img: ?usize = if (self.images.len > 0) self.images[0].start else null;
        while (true) {
            const mk = self.nextMark(prompt, at, fixed, img);
            if (mk == 0) break;
            const t0 = self.generationNow();
            _ = try self.model.prefillFed(&self.st, prompt[at..mk], false, self.output, sink);
            if (self.prefixes) |pc| pc.cost.noteTps(mk - at, self.generationNow() - t0);
            self.share(prompt, if (isFixed(fixed, mk)) .marked else .periodic);
            at = mk;
        }
        return self.model.prefillFed(&self.st, prompt[at..], true, self.output, sink);
    }

    fn isFixed(fixed: [3]usize, at: usize) bool {
        return std.mem.indexOfScalar(usize, &fixed, at) != null;
    }

    /// The next place past `from` where prefill leaves a prefix-cache entry (0: none): the
    /// first of `fixed` (marks) and the cache's periodic ones; `img`: the first image's start.
    pub fn nextMark(self: *const Session, prompt: []const u32, from: usize, fixed: [3]usize, img: ?usize) usize {
        var best: usize = 0;
        for (fixed) |m| if (m > from and (best == 0 or m < best)) {
            best = m;
        };
        if (self.prefixes) |pc| {
            const p = pc.nextPeriodic(from, prompt.len, img);
            if (p > 0 and (best == 0 or p < best)) best = p;
        }
        return best;
    }

    /// How much of `prompt` this state's last prompt or history shares (before reuse).
    pub fn near(self: *const Session, prompt: []const u32) usize {
        return @max(lcp(self.history.items, prompt), lcp(self.snap_tokens.items, prompt));
    }

    /// Where prompt[from..] leaves prefix-cache entries, ascending (0: unused): the system
    /// turns' ends (turn) and `part`, where it parts from another conversation.
    pub fn marks(self: *const Session, prompt: []const u32, from: usize, part: usize) [3]usize {
        const pc = self.prefixes orelse return @splat(0);
        const tm = if (self.turn) |t| prefix_cache.turnMarks(prompt, t) else [2]usize{ 0, 0 };
        var m = [3]usize{ part, tm[0], tm[1] };
        for (&m) |*x| {
            const img = self.images.len > 0 and self.images[0].start < x.*;
            if (x.* <= from or x.* < pc.min_len or x.* >= prompt.len or img) x.* = 0;
        }
        std.mem.sort(usize, &m, {}, std.sort.asc(usize));
        return m;
    }

    /// File the state as the end of prompt[0..pos] (not one kv_room switched to NVFP4).
    pub fn share(self: *Session, prompt: []const u32, kind: prefix_cache.Kind) void {
        if (self.st.kv_codec == self.kv_base) self.prefixes.?.putKind(&self.st, prompt[0..self.st.pos], kind) catch {};
    }

    pub const Warmed = enum { held, disk, prefilled };

    /// Prefill `prefix[start..]` for warm(), switching to NVFP4 first if BF16 would
    /// not fit and the prefix is past nvfp4_after (kv_room's check): warm prefills
    /// long system prefixes that must not grow BF16 either.
    fn roomForWarm(self: *Session, prefix_len: usize, start: usize) !void {
        _ = start;
        const total = @min(self.max_context, prefix_len);
        if (try kv_room.check(self.model, &self.st, total) == .keep) return;
        if (self.startNvfp4()) return;
        if (self.snap) |*sn| sn.release();
        self.snap_tokens.clearRetainingCapacity();
        kv_room.toNvfp4(&self.st, self.model) catch |e| {
            self.forget();
            return e;
        };
    }

    /// The state at the end of `prefix` as the shared prefix cache's pinned entry, for the
    /// chats that start with it (serve's system prompt and tools): held there already, read
    /// back from the spill store (a restart), or prefilled once; this session is left at its
    /// end. A stop (SIGINT/SIGTERM) ends the prefill at its next chunk.
    pub fn warm(self: *Session, prefix: []const u32) !Warmed {
        const pc = self.prefixes orelse return error.NoPrefixCache;
        if (prefix.len < pc.min_len) return error.PrefixTooShort; // the cache would not keep it
        if (pc.pin(prefix)) return .held;
        self.images = &.{};
        self.forget();
        // a saved state that ends at `prefix` matches a prompt one token longer: the next turn
        const probe = if (self.turn) |t| try std.mem.concat(self.gpa, u32, &.{ prefix, &.{t} }) else try self.gpa.dupe(u32, prefix);
        defer self.gpa.free(probe);
        const start = (try self.reuse(probe)).start; // the spill store, or the template's turn shared
        const how: Warmed = if (start == prefix.len and self.reuse_src == .disk) .disk else .prefilled;
        if (start < prefix.len) {
            try self.roomForWarm(prefix.len, start);
            const hook = self.st.chunk_hook;
            defer self.st.chunk_hook = hook;
            self.st.chunk_hook = .{ .ctx = self, .f = stopped };
            _ = try self.model.prefillFed(&self.st, prefix[start..], false, self.output, null);
        }
        self.history.shrinkRetainingCapacity(start);
        try self.history.appendSlice(self.gpa, prefix[start..]);
        self.share(prefix, .pinned);
        if (!pc.pin(prefix)) return error.NotKept; // larger than the whole budget
        return how;
    }

    fn stopped(_: *anyopaque) anyerror!void {
        if (@import("../sys/shutdown.zig").requested()) return error.ShuttingDown;
    }

    /// Start in NVFP4 before the first token (kv_room chose it: BF16 would not fit
    /// and the request is past nvfp4_after). kv_base (a new conversation) is untouched.
    pub fn startNvfp4(self: *Session) bool {
        if (self.st.pos != 0 or self.st.kv_codec != .bf16 or self.st.kv_f32) return false;
        if (self.model.cfg.head_dim % @import("../kv/nvfp4.zig").blk != 0) return false;
        self.st.kv_codec = .nvfp4;
        return true;
    }

    /// Room in RAM for the prompt's and the reply's KV (after reuse, before prefill): keep
    /// the codec, re-encode or start NVFP4 (decided from this request's length), or
    /// error.ContextTooLargeForMemory with kv_room.last_fit the prompt that would fit.
    /// Returns the reply tokens granted: max_tokens, cut to the context and to what fits in
    /// RAM now (the reply then ends with finish "length"). Refused for the reply's horizon
    /// alone, a request is admitted with that cut while min(max_tokens, replyFloor()) fits,
    /// in its codec as it is: the cut never switches it to NVFP4.
    pub fn room(self: *Session, prompt_len: usize, max_tokens: usize) !usize {
        const total = @min(self.max_context, prompt_len +| @min(max_tokens, kv_room.reply_horizon));
        const floor = @min(max_tokens, kv_room.replyFloor());
        var reach: usize = undefined;
        if (kv_room.check(self.model, &self.st, total)) |c| {
            // counted before a switch, as check() counted it (the BF16 rows it frees)
            reach = kv_room.reach(self.model, &self.st, total, c);
            // a context set to the RAM budget's fit clamps `total` to it, so the check
            // passes whatever the reply's room: the same floor applies (RAM binds, not --ctx)
            if (reach < prompt_len +| floor) return refuseFor(reach, floor);
            if (c != .keep) try self.toNvfp4Now();
        } else |e| {
            if (e != error.ContextTooLargeForMemory) return e;
            reach = kv_room.reach(self.model, &self.st, total, .keep);
            if (reach < prompt_len +| floor) return refuseFor(reach, floor);
            if (try kv_room.check(self.model, &self.st, reach) != .keep) return e;
        }
        self.granted = @min(max_tokens, self.max_context -| prompt_len, reach - prompt_len);
        return self.granted.?;
    }

    /// Refused for memory: kv_room.last_fit is the prompt that fits with a short reply.
    fn refuseFor(fit: usize, floor: usize) error{ContextTooLargeForMemory} {
        kv_room.last_fit = fit -| floor;
        return error.ContextTooLargeForMemory;
    }

    /// max_tokens as the last admission granted it (room's cut to the context and to RAM).
    pub fn replyCap(self: *const Session, max_tokens: usize) usize {
        return @min(max_tokens, self.granted orelse max_tokens);
    }

    /// kv_room chose NVFP4: start in it, or re-encode the held BF16 KV.
    fn toNvfp4Now(self: *Session) !void {
        if (self.startNvfp4()) return; // empty state: nothing to re-encode
        // the snapshot shares the BF16 pages: drop it so they go back
        if (self.snap) |*sn| sn.release();
        self.snap_tokens.clearRetainingCapacity();
        // it converts layer by layer: failed half way, the KV is neither codec's
        kv_room.toNvfp4(&self.st, self.model) catch |e| {
            self.forget();
            return e;
        };
    }

    /// After prefilling prompt[start..]: the history, the end-of-prompt snapshot and, after
    /// real work, the disk cache.
    pub fn endPrompt(self: *Session, prompt: []const u32, start: usize) !void {
        try self.history.appendSlice(self.gpa, prompt[start..]);
        if (self.mid_reply) return;
        if (self.snap == null) self.snap = try Snapshot.init(self.gpa, &self.st);
        try self.snap.?.save(&self.st);
        self.snap_tokens.clearRetainingCapacity();
        try self.snap_tokens.appendSlice(self.gpa, prompt);
        self.conv_saved = 0;
        // only after real work: a routine turn that added a little should not rewrite 300 MB
        if (self.disk) |d| if (prompt.len - start >= 1024) {
            if (d.saver) |sv| sv.offer(&self.st, prompt, d.dir, d.variant) else disk_cache.save(d.io, self.gpa, d.dir, &self.st, prompt, d.variant) catch {};
        };
    }

    /// Streaming prefill (tools/loop.zig): begin fixes `prompt`'s prefix (reuse +
    /// room, a rollback stash at the reused end, host state), feedStream prefills
    /// stable chunks of the growing prompt, endStream files the prompt as done.
    /// rollbackStream puts the state back at the stash; the next generateStream
    /// then reuses exactly what a one-shot prefill would have left.
    pub const StreamState = struct {
        active: bool = false,
        start: usize = 0, // reuse end (the stash's position)
        part: usize = 0,
        stash: ?Snapshot = null,
        img_hashes: []u64 = &.{}, // the hashes at begin (rollback restores them)
        saved_dev: @FieldType(model_zig.State, "dev") = null,
    };

    /// Fix `prompt` (history + header): reuse it, room for it, stash its end state.
    /// Returns `part` (where it parts from another conversation, for marks).
    pub fn beginStream(self: *Session, prompt: []const u32) !usize {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (prompt.len >= self.max_context) return error.ContextTooLong;
        if (self.stream.active) self.rollbackStream(); // a refused begin left one open unfed
        const saved_dev = self.st.dev;
        self.st.dev = null; // streamed prefill runs on the host state, as in streamPlain
        errdefer self.st.dev = saved_dev;
        const part = if (self.prefixes != null) self.near(prompt) else 0;
        const r = try self.reuse(prompt);
        _ = try self.room(prompt.len, 0);
        var stash = try Snapshot.init(self.gpa, &self.st);
        errdefer stash.deinit();
        try stash.save(&self.st);
        const hashes = try self.gpa.dupe(u64, self.img_hashes.items);
        errdefer self.gpa.free(hashes);
        self.stream = .{ .active = true, .start = r.start, .part = part, .stash = stash, .img_hashes = hashes, .saved_dev = saved_dev };
        return part;
    }

    /// Prefill the next stable chunk (`ids` extends the prompt fed so far).
    pub fn feedStream(self: *Session, ids: []const u32) !void {
        if (!self.stream.active) return error.NotStreaming;
        _ = try self.model.prefillFed(&self.st, ids, false, self.output, null);
    }

    /// The streamed prompt is complete: file it like a finished prefill.
    pub fn endStream(self: *Session, prompt: []const u32) !void {
        if (!self.stream.active) return error.NotStreaming;
        try self.endPrompt(prompt, self.stream.start);
        self.clearStream();
    }

    /// Undo a stream: the state goes back to the stash, history and image hashes to
    /// what beginStream found, as if nothing was fed.
    pub fn rollbackStream(self: *Session) void {
        if (!self.stream.active) return;
        if (self.stream.stash) |*sn| {
            sn.restore(&self.st) catch self.forget();
        } else self.forget();
        self.history.shrinkRetainingCapacity(@min(self.stream.start, self.history.items.len));
        self.img_hashes.clearRetainingCapacity();
        self.img_hashes.appendSlice(self.gpa, self.stream.img_hashes) catch self.forget();
        self.clearStream();
    }

    fn clearStream(self: *Session) void {
        if (self.stream.stash) |*sn| sn.deinit();
        self.gpa.free(self.stream.img_hashes);
        self.st.dev = self.stream.saved_dev;
        self.stream = .{};
    }

    /// A Session whose generateStream runs elsewhere (server/scheduler.zig): it carries a
    /// request's settings and results; its state is never made (only st.chunk_hook is set).
    pub fn front(gpa: std.mem.Allocator, model: *const model_zig.Model, runner: Runner, max_context: usize) Session {
        var s: Session = .{ .model = model, .st = undefined, .gpa = gpa, .runner = runner, .max_context = max_context };
        s.st.chunk_hook = null;
        return s;
    }

    pub const Runner = struct {
        ctx: *anyopaque,
        f: *const fn (ctx: *anyopaque, s: *Session, alloc: std.mem.Allocator, prompt: []const u32, max_tokens: usize, stop_id: ?u32, params: sampler.SampleParams, cb_ctx: *anyopaque, cb: *const fn (*anyopaque, u32) anyerror!void) anyerror!usize,
    };

    /// Feed `prompt`, then sample up to `max_tokens`, calling `on_token` for each.
    /// Stops at `stop_id` or the model's EOS; neither is reported.
    pub fn generateStream(
        self: *Session,
        alloc: std.mem.Allocator,
        prompt: []const u32,
        max_tokens: usize,
        stop_id: ?u32,
        params: sampler.SampleParams,
        ctx: anytype,
        comptime on_token: fn (@TypeOf(ctx), u32) anyerror!void,
    ) !usize {
        self.limit.begin(); // one clock for both of think_budget's legs
        if (self.think) |b| return think_budget.run(self, b, alloc, prompt, max_tokens, stop_id, params, ctx, on_token);
        return self.streamPlain(alloc, prompt, max_tokens, stop_id, params, ctx, on_token);
    }

    /// generateStream without the thinking budget (what think_budget.run calls: a call back
    /// into generateStream would instantiate run again with each wrapper, without end).
    pub fn streamPlain(
        self: *Session,
        alloc: std.mem.Allocator,
        prompt: []const u32,
        max_tokens: usize,
        stop_id: ?u32,
        params: sampler.SampleParams,
        ctx: anytype,
        comptime on_token: fn (@TypeOf(ctx), u32) anyerror!void,
    ) !usize {
        self.granted = null;
        self.looping = false; // the runner sets it only on a clean end: never a stale one
        if (self.runner) |r| {
            const Erased = struct {
                fn cb(p: *anyopaque, id: u32) anyerror!void {
                    return on_token(@ptrCast(@alignCast(p)), id);
                }
            };
            return r.f(r.ctx, self, alloc, prompt, max_tokens, stop_id, params, @ptrCast(@constCast(ctx)), Erased.cb);
        }
        self.last_fit = null;
        if (prompt.len == 0) return error.EmptyPrompt;
        if (prompt.len >= self.max_context) return error.ContextTooLong;
        if (self.guard_repeat and self.guard == null and self.constraint == null) {
            self.guard_owned = repeat_guard.Guard.init(self.gpa, 0) catch null;
            if (self.guard_owned) |*gg| {
                gg.skip = self.guard_skip;
                self.guard = gg;
                const n = self.streamPlain(alloc, prompt, max_tokens, stop_id, params, ctx, on_token) catch |e| {
                    self.guard = null;
                    gg.deinit(self.gpa);
                    self.guard_owned = null;
                    return e;
                };
                self.guard = null;
                gg.deinit(self.gpa);
                self.guard_owned = null;
                return n;
            }
        }
        // Outer call: counts carry across think_budget's two legs by pointer: if a
        // previous map is held (the first leg), keep using it; else install a fresh
        // one for this reply and restore the previous value (null) on the way out.
        // The guard-owned nested call re-enters with self.counts still null.
        var fresh: sampler.Counts = .{};
        const install = self.counts == null;
        if (install) self.counts = &fresh;
        defer if (install) {
            self.counts = null;
            fresh.deinit(self.gpa);
        };
        // the time caps, checked before each token (one instantiation: always wrapped)
        const W = struct {
            s: *Session,
            inner: @TypeOf(ctx),
            fn on(w: *@This(), id: u32) anyerror!void {
                if (w.s.limit.over()) return error.StopSequence; // a clean end, marked below
                try on_token(w.inner, id);
                w.s.limit.token();
            }
        };
        var w: W = .{ .s = self, .inner = ctx };
        const n = try self.streamGenerate(alloc, prompt, max_tokens, stop_id, params, &w, W.on);
        if (self.limit.cut != null) {
            self.truncated = true;
            self.limit.note(n);
        }
        return n;
    }

    fn streamGenerate(
        self: *Session,
        alloc: std.mem.Allocator,
        prompt: []const u32,
        max_tokens: usize,
        stop_id: ?u32,
        params: sampler.SampleParams,
        ctx: anytype,
        comptime on_token: fn (@TypeOf(ctx), u32) anyerror!void,
    ) !usize {
        const ptrace = predict_trace.enabled() and self.st.ptrace;
        // Function scope, NOT inside this block: a defer inside the if runs at
        // the block's end, closing the file before any decode lands in it.
        defer if (ptrace) predict_trace.endGen(self.gpa);
        if (ptrace) {
            var routers: [256]@import("mat.zig").Mat = undefined;
            const L = @min(self.model.layers.len, routers.len);
            for (self.model.layers[0..L], 0..) |*layer, i| routers[i] = layer.moe.router;
            const c = &self.model.cfg;
            // beginGen claims the single global sink for this thread; if
            // another generation (a second serve session) holds it, this one
            // traces nothing rather than interleaving records into its file.
            try predict_trace.beginGen(self.gpa, routers[0..L], c.top_k, c.hc_count, c.vocab_size, c.moe_inter, c.shared_inter, self.speculative != null);
        }
        const lookup_start = ttft.lookupStart();
        // prefill runs on the CPU state; the device step is for decode only (set below)
        const saved_dev = self.st.dev;
        self.st.dev = null;
        defer self.st.dev = saved_dev;
        var keep = false; // a client that left mid-prefill keeps the chunks already done
        errdefer if (!keep) self.forget();

        defer self.images = &.{};
        const part = if (self.prefixes != null) self.near(prompt) else 0;
        const r = try self.reuse(prompt);
        const start = r.start;
        const kept = r.kept;
        const granted = self.room(prompt.len, max_tokens) catch |e| {
            self.last_fit = kv_room.last_fit;
            return e;
        };

        const options = self.specOptions();
        const drafter = if (options) |o| o.drafter else null;
        // Stream-fed drafters see each finished prefill chunk.
        var sink: ?prefill.Sink = null;
        if (drafter) |d| {
            if (d.prompt) |begin| begin(d.ctx, prompt[0..start], kept);
            if (d.accept) |accept| sink = .{ .ctx = d.ctx, .f = accept };
        }
        if (options) |o| if (o.alt) |a| if (a.prompt) |begin| begin(a.ctx, prompt[0..start], kept);
        const pos0 = self.st.pos;
        ttft.add(.lookup, lookup_start);
        ttft.note(prompt.len - start, start, 0, "");
        const prompt_start = self.usageNow();
        // exact retry: nothing to feed, the head over the restored state samples
        var logits: []const f32 = if (r.hit) self.model.headLogits(&self.st, self.output) else (self.prefillMarked(prompt, start, part, sink) catch |e| {
            if (e == error.ClientDisconnected or e == error.SocketWriteFailed) {
                // every finished chunk left a consistent state: keep it, so the client's retry
                // (agents retry long requests) resumes instead of starting over
                if (self.history.appendSlice(self.gpa, prompt[start..][0 .. self.st.pos - pos0])) {
                    keep = true;
                    // images not reached yet go in again with the retry
                    var n: usize = 0;
                    while (n < self.st.spans.items.len and self.st.spans.items[n].start < self.st.pos) n += 1;
                    self.st.truncateSpans(n);
                    self.img_hashes.shrinkRetainingCapacity(@min(n, self.img_hashes.items.len));
                } else |_| {}
            }
            return e;
        }).?;
        if (self.generation_usage) |usage| usage.prompt_ns = self.generationNow() - prompt_start;
        self.limit.touch(); // a long prefill is progress: the idle cap counts from its end
        if (std.c.getenv("ZINC_LOGITS_OUT")) |p| dumpLogits(p, logits);
        const snap_start = ttft.now();
        try self.endPrompt(prompt, start);
        if (drafter) |d| if (d.mark) |m| m(d.ctx);

        ttft.add(.snapshot, snap_start);
        // decode on the GPU-resident trunk: its GDN state goes over now and comes back after.
        // Speculation verifies there too (verify_dev.zig), unless traced, calibrating or
        // ZINC_HOST_VERIFY=1 (the host batch, for A/B).
        // Traced generations therefore record host (not device-trunk) routing:
        // the device step never calls the host MoE hooks the trace listens to.
        // The file's flag_host marks this; do not read a trace as device data.
        const host_verify = self.st.trace != null or self.st.calib != null or ptrace or libc.getenv("ZINC_HOST_VERIFY") != null;
        const dev = if (options == null or !host_verify) saved_dev else null;
        self.st.dev = dev;
        const push_start = ttft.now();
        if (dev) |d| try d.push(&self.st);
        ttft.add(.push, push_start);
        defer if (dev) |d| d.pull(&self.st) catch {};
        defer self.st.decode_profile = null;
        const budget = granted;
        if (self.constraint) |c| if (options == null or self.st.trace != null or self.st.calib != null or budget <= 1) {
            return constrained.run(self, alloc, logits, budget, stop_id, params, c, ctx, on_token);
        };
        if (options) |o| {
            if (self.st.trace == null and self.st.calib == null and budget > 1) {
                const n = try self.generateSpeculative(alloc, @constCast(logits), budget, stop_id, params, o, ctx, on_token);
                self.truncated = n >= budget and !self.looping;
                return n;
            }
        }
        var produced: usize = 0;
        self.truncated = false;
        defer self.truncated = budget != 0 and produced >= budget;
        var work_start = self.usageNow();
        // Greedy on the device trunk: each step's token arrives as an id (stepArgmax)
        // instead of a row to argmax here (greedyStep: nothing else reads the row).
        var argmax_step = dev != null and self.greedyStep(params);
        var next_id: ?u32 = null; // already chosen by the previous stepArgmax
        while (produced < budget) {
            const sample_start = self.st.decodeNow();
            const index = if (next_id) |id| id else blk: {
                // compact (restricted-output) row: penalties by token id, in place;
                // head() refills o.logits next step, so no restore (as verifyIds)
                if (self.output) |o| {
                    if (self.counts) |c| sampler.applyPenaltyIds(@constCast(logits), o.ids, params, c);
                    break :blk if (params.temperature <= 0) sampler.argmax(logits) else try sampler.samplePenalised(alloc, logits, params, self.prng.random());
                }
                // greedy with penalties: argmaxPenalised over the row (never the
                // raw argmax, and never a device argmax that ignores penalties)
                if (params.temperature <= 0 and params.hasPenalties()) break :blk sampler.argmaxPenalised(logits, params, self.counts);
                // save only the touched ids: no full-row copy per token
                const mut: []f32 = @constCast(logits);
                const saved = try sampler.penaliseRow(alloc, mut, params, self.counts);
                const picked = try sampler.samplePenalised(alloc, logits, params, self.prng.random());
                sampler.restoreRow(mut, saved);
                if (saved.len > 0) alloc.free(saved);
                break :blk picked;
            };
            self.st.timeDecode(.sample, sample_start);
            if (self.st.decode_profile) |profile| profile.samples += 1;
            const next = if (self.output) |o| o.ids[index] else index;
            if (next == self.model.cfg.eos_token_id) break;
            if (stop_id) |s| {
                if (next == s) break;
            }
            if (self.counts) |c| try c.add(self.gpa, next);
            if (self.guard) |g| {
                if (try g.feed(self.gpa, next)) {
                    self.looping = true;
                    break; // the looping token is not handed over
                }
            }
            self.recordWork(work_start);
            ttft.report();
            on_token(ctx, next) catch |e| {
                if (e == error.StopSequence) break; // the client's stop string: a normal end
                return e;
            };
            produced += 1;
            self.tokens_generated += 1;
            if (produced == budget) break;
            work_start = self.usageNow();
            self.st.decode_profile = self.decode_profile;
            if (argmax_step) {
                if (try self.model.stepArgmax(&self.st, next)) |id| {
                    next_id = id;
                } else {
                    argmax_step = false; // no trunk after all: full rows from here
                    next_id = null; // the fresh row decides the next token, not the stale id
                    logits = (try self.model.stepWithOutput(&self.st, next, true, self.output)).?;
                }
            } else {
                logits = (try self.model.stepWithOutput(&self.st, next, true, self.output)).?;
            }
            if (ptrace and !argmax_step) predict_trace.headRows(self.gpa, self.st.streams, 1); // (an argmax step has no row)
            try self.history.append(self.gpa, next);
            if (drafter) |d| if (d.accept) |accept| accept(d.ctx, &.{next}, self.st.streams);
        }
        return produced;
    }

    /// ZINC_LOGITS_OUT=FILE: the logits after each prompt, raw F32 (two prefill paths' A/B).
    fn dumpLogits(path: [*:0]const u8, lg: []const f32) void {
        const f = std.c.fopen(path, "wb") orelse return;
        defer _ = std.c.fclose(f);
        _ = std.c.fwrite(std.mem.sliceAsBytes(lg).ptr, 1, 4 * lg.len, f);
    }

    pub fn specOptions(self: *Session) ?spec.Options {
        if (self.speculative) |o| { // with a lookup drafter too, it is the second branch
            var x = o;
            if (x.alt == null) if (self.lookup) |*lookup| {
                x.alt = lookup.specOptions().drafter;
            };
            return x;
        }
        return if (self.lookup) |*lookup| lookup.specOptions() else null;
    }

    fn isStop(self: *const Session, token: u32, stop_id: ?u32) bool {
        return token == self.model.cfg.eos_token_id or token == stop_id;
    }

    /// The first sample after the prompt, masked by the constraint if any. Takes a
    /// mutable row: penalties apply in place and are restored by sampleC; without
    /// penalties nothing is written (sampleC is a pass-through).
    fn sampleFirst(self: *Session, alloc: std.mem.Allocator, logits: []f32, params: sampler.SampleParams, stop_id: ?u32) !u32 {
        const c = self.constraint orelse {
            // compact row: penalise by id in place (head() refills it; no restore)
            const index = if (self.output) |o| blk: {
                if (self.counts) |cnt| sampler.applyPenaltyIds(logits, o.ids, params, cnt);
                break :blk if (params.temperature <= 0) sampler.argmax(logits) else try sampler.samplePenalised(alloc, logits, params, self.prng.random());
            } else try sampler.sampleC(alloc, logits, params, self.counts, self.prng.random());
            const id = if (self.output) |o| o.ids[index] else index;
            if (self.counts) |ct| try ct.add(self.gpa, id);
            return id;
        };
        const row = try alloc.dupe(f32, logits);
        defer alloc.free(row);
        const ids = if (self.output) |o| o.ids else null;
        if (c.apply(row, ids) == 0) return stop_id orelse self.model.cfg.eos_token_id;
        // compact row: penalise by id (row is a scratch copy, no restore needed)
        const index = if (ids) |l| blk: {
            if (self.counts) |cnt| sampler.applyPenaltyIds(row, l, params, cnt);
            break :blk try sampler.samplePenalised(alloc, row, params, self.prng.random());
        } else try sampler.sampleC(alloc, row, params, self.counts, self.prng.random());
        const id = if (ids) |l| l[index] else index;
        if (self.counts) |ct| try ct.add(self.gpa, id);
        c.advance(id);
        return id;
    }

    fn sampleVerified(self: *Session, alloc: std.mem.Allocator, full: []f32, params: sampler.SampleParams, draft: ?u32) !u32 {
        if (self.output) |o| {
            for (o.ids, o.logits) |id, *logit| logit.* = full[id];
            const index = if (draft) |id| std.sort.binarySearch(u32, o.ids, id, struct {
                fn order(key: u32, value: u32) std.math.Order {
                    return std.math.order(key, value);
                }
            }.order) else null;
            const compact_draft: ?u32 = if (index) |j| @intCast(j) else null;
            return o.ids[try sampler.verifyIds(alloc, o.logits, o.ids, params, self.counts, compact_draft, self.prng.random())];
        }
        // speculative rows live in a scratch buffer the caller owns: penalise in place
        return sampler.verifyC(alloc, full, params, self.counts, draft, self.prng.random());
    }

    fn generateSpeculative(
        self: *Session,
        alloc: std.mem.Allocator,
        first_logits: []f32,
        budget: usize,
        stop_id: ?u32,
        params: sampler.SampleParams,
        options: spec.Options,
        ctx: anytype,
        comptime on_token: fn (@TypeOf(ctx), u32) anyerror!void,
    ) !usize {
        const first_start = self.usageNow();
        var last = try self.sampleFirst(alloc, first_logits, params, stop_id);
        if (self.isStop(last, stop_id)) return 0;
        self.recordWork(first_start);
        // forced runs may go deeper than the drafter's own depth
        const depth = if (self.constraint != null) @max(options.max_draft, constrained.max_run / 2) else options.max_draft;
        var cap = @min(depth, budget - 2);
        if (self.st.dev != null) cap = @min(cap, verify_dev.Verify.maxTokens(&self.st) - 1);
        const V = self.model.cfg.vocab_size;
        // a second drafter's branch (on the device trunk): room for two paths
        // a grammar constraint advances while walking, so one path only
        // (a block drafter's taps: the kept branch's rows move first, verifyTree)
        const tree = options.alt != null and self.st.dev != null and self.constraint == null and spec.treeAt(params.temperature);
        self.spec_depth.fixed_draft = options.drafter.taps;
        const paths: usize = if (tree) 2 else 1;
        const tokens = try alloc.alloc(u32, cap + 2);
        defer alloc.free(tokens);
        const alt_out = try alloc.alloc(u32, if (tree) cap else 0);
        defer alloc.free(alt_out);
        const own_buf = try alloc.alloc(u32, cap);
        defer alloc.free(own_buf);
        const nodes = try alloc.alloc(u32, if (tree) 2 * (cap + 1) else 0);
        defer alloc.free(nodes);
        const chain = try alloc.alloc(u32, cap + 1); // a chain round's nodes, for recycling
        defer alloc.free(chain);
        const logits = try alloc.alloc(f32, try std.math.mul(usize, paths * (cap + 1), V));
        defer alloc.free(logits);
        // the main model's final streams of each verified position, for an MTP drafter
        const d = options.drafter;
        const rows = try alloc.alloc(f32, if (d.accept != null and !d.taps) paths * (cap + 1) * self.st.streams.len else 0);
        defer alloc.free(rows);
        var snapshot: ?Snapshot = null;
        defer if (snapshot) |*snap| snap.deinit();

        ttft.report();
        on_token(ctx, last) catch |e| {
            if (e == error.StopSequence) return 0; // the caller's stop: a normal end
            return e;
        };
        self.tokens_generated += 1;
        var produced: usize = 1;
        self.st.decode_profile = self.decode_profile;
        var gate: Gate = .{};
        while (produced < budget) {
            const work_start = self.usageNow();
            const round_start = self.st.decodeNow();
            const out = tokens[1..][0..@min(cap, budget - produced - 1)];
            const history_len = self.history.items.len;
            try self.history.ensureUnusedCapacity(self.gpa, out.len + 1);
            self.history.appendAssumeCapacity(last);
            var propose_ns: u64 = 0;
            var draft_ns: u64 = 0; // (always timed: Depth reads it)
            if (options.mix) |mx| mx.skip(); // (plan sets it when the mix drafts)
            const forced = if (self.constraint) |c| c.forced() else &.{};
            const proposed = if (forced.len > 0 and out.len > 0) blk: {
                const n = @min(forced.len, out.len); // the grammar's forced run: drafts that hold
                @memcpy(out[0..n], forced[0..n]);
                break :blk n;
            } else if (out.len > 0 and gate.paused == 0) blk: {
                const most = @min(out.len, options.max_draft);
                if (options.adapt) self.spec_depth.atContext(self.st.pos);
                if (options.prior) |pr| self.spec_depth.seed(pr);
                const want = if (options.mix) |mx| (if (mx.plan(&self.spec_depth, most, tree, self.history.items).a) |a| a.k else 0) else if (options.adapt) self.spec_depth.pick(most) else most;
                if (want == 0) break :blk 0;
                const clock = HeadClock.start(self);
                const t0 = Gpu.now();
                const count = options.drafter.propose(options.drafter.ctx, self.history.items, out[0..want]);
                draft_ns = Gpu.now() - t0;
                propose_ns = clock.stop(self);
                break :blk count;
            } else 0;
            var conf_buf: [32]f32 = undefined; // the drafts' confidences, if the drafter has them
            const conf: []const f32 = if (proposed > 0 and forced.len == 0 and d.confidence != null) conf_buf[0..d.confidence.?(d.ctx, conf_buf[0..@min(conf_buf.len, proposed)])] else &.{};
            gate.paused -|= 1;
            var alt_n: usize = 0;
            if (tree and out.len > 0) {
                const a = options.alt.?;
                const got = @min(a.propose(a.ctx, self.history.items, alt_out[0..out.len]), out.len);
                while (alt_n < got and alt_out[alt_n] < V) alt_n += 1; // up to an invalid ID
            }
            self.history.shrinkRetainingCapacity(history_len);
            if (proposed > out.len) return error.InvalidDraftCount;

            // An invalid ID cannot go through the embedding. Verify its valid
            // prefix and sample the next token from the corresponding row.
            var k: usize = 0;
            while (k < proposed and out[k] < V) : (k += 1) {}
            var own = own_buf[0..k]; // the first drafter's drafts, for its own score
            @memcpy(own, out[0..k]);
            // a branch that is a prefix of the other adds nothing; one alone is a chain
            var alt: []const u32 = alt_out[0..alt_n];
            if (alt.len <= k and std.mem.eql(u32, alt, out[0..alt.len])) alt = &.{};
            if (alt.len > k and std.mem.eql(u32, alt[0..k], out[0..k])) {
                @memcpy(out[0..alt.len], alt);
                k = alt.len;
                alt = &.{};
            }
            // drafts priced by the experts they add (spec_pick): fewer, or the second alone.
            // Adaptive rounds already ran it; fixed-depth and mix rounds opt in through
            // ZINC_SPEC_EVICT (on by default, =0 off) on a second Sel that also learns
            // routing for Depth's calibration (its rows end below).
            var drafted = proposed; // the first drafter's drafts verified (its score's count)
            const sel = if (forced.len == 0 and self.constraint == null) blk: {
                if (options.adapt and options.mix == null) break :blk self.specSel();
                if (spec_sel.Sel.onSetup()) break :blk self.selFixed(); // fixed-depth and mix rounds
                break :blk null;
            } else null;
            const prev = if (history_len > 0) self.history.items[history_len - 1] else last;
            if (sel) |s| {
                const was_k = k;
                const was_kb = alt.len;
                const a = s.apply(&self.spec_depth, &self.st, prev, last, out, k, alt, own, conf);
                const cut = a.k < was_k or a.kb < was_kb;
                if (cut) self.spec_stats.sel_trimmed += 1;
                k = a.k;
                alt = alt[0..a.kb];
                if (a.own < own.len) {
                    own = own[0..a.own];
                    drafted = a.own;
                }
                if (options.mix) |mx| {
                    if (cut) mx.trimmed += 1;
                    mx.syncPlan(a.k, a.kb, a.swapped);
                }
                s.begin(&self.st, prev, last, out[0..k], alt, a.guess);
            }
            const alt_v = spec_sel.altVerified(alt_out[0..alt_n], alt.len, out[0..k]);
            tokens[0] = last;
            @memcpy(chain[0 .. k + 1], tokens[0 .. k + 1]);
            const verify_start = Gpu.now();
            const round = self.verifyRound(alloc, params, stop_id, tokens, k, logits, rows, &snapshot, alt, nodes) catch |e| {
                if (sel) |s| s.abort(&self.st);
                return e;
            };
            const verify_ns = Gpu.now() - verify_start;
            // two branches that went as one (no mirror, no room): the mix stops planning trees
            if (options.mix) |mx| if (k > 0 and alt.len > 0 and !round.tree) mx.treeFailed();
            const distinct = if (sel) |s| s.end(&self.spec_depth, &self.st) else null;
            // a round's rows as verified (drafts dropped for want of room: a plain step)
            const rows_n = if (!round.verified_draft) 1 else if (round.tree) k + alt.len + 2 else k + 1;
            self.recycle(options, params, round, if (round.tree) nodes[0..rows_n] else chain[0..rows_n], logits);
            // each drafter scored by how many of its own drafts lead what came out
            const emitted = tokens[1 .. round.consumed + 1];
            const own_accepted = leading(own, emitted);
            // a plain argmax round's streams go to the drafter as one step's would;
            // Depth times it as a plain (1-row) round in `timed` below
            if (alt_v > 0) {
                const alt_accepted = leading(alt_out[0..alt_v], emitted);
                if (options.alt.?.observe) |observe| observe(options.alt.?.ctx, alt_accepted, alt_v);
                if (options.adapt and round.verified_draft) self.spec_depth.observeAlt(alt_accepted, alt_v);
            }
            // All output IDs from one verification round become available together.
            const generated_at = if (self.generation_usage != null) self.generationNow() else 0;
            self.history.appendSliceAssumeCapacity(tokens[0..round.consumed]);
            if (self.st.ptrace and rows.len > 0) predict_trace.headRows(self.gpa, rows[0 .. round.consumed * self.st.streams.len], round.consumed);
            const feed_start = Gpu.now();
            if (d.accept) |accept| {
                const clock = HeadClock.start(self);
                accept(d.ctx, tokens[0..round.consumed], if (rows.len > 0) rows[0 .. round.consumed * self.st.streams.len] else &.{});
                _ = clock.stop(self);
            }
            // the head's feed is part of a round's time (plain rounds feed it too)
            if (options.adapt) self.spec_depth.timed(rows_n, verify_ns + (Gpu.now() - feed_start), draft_ns, proposed, distinct);
            if (self.st.decode_profile) |profile| {
                const timing = if (round.verified_draft) &self.spec_stats.draft else &self.spec_stats.no_draft;
                timing.total_ns += self.decodeElapsed(round_start);
                timing.rounds += 1;
                timing.propose_ns += propose_ns;
                timing.sample_ns += round.sample_ns;
                profile.sample += round.sample_ns;
                profile.samples += round.consumed;
            }
            self.spec_stats.rounds += 1;
            self.spec_stats.drafted += proposed;
            self.spec_stats.accepted += own_accepted;
            if (drafted > 0) {
                if (d.observe) |observe| observe(d.ctx, own_accepted, drafted);
                // a grammar's forced run holds by construction: not the drafter's to score
                if (!options.adapt) gate.score(options, own_accepted, drafted) else if (round.verified_draft and forced.len == 0) {
                    self.spec_depth.observe(own_accepted, drafted);
                    self.spec_depth.observeConf(conf[0..@min(conf.len, drafted)], own_accepted);
                }
            }
            if (self.generation_usage) |usage| usage.work_ns += self.generationNow() - work_start;
            for (tokens[1 .. round.consumed + 1]) |token| {
                if (self.isStop(token, stop_id)) return produced;
                if (self.guard) |g| {
                    if (try g.feed(self.gpa, token)) {
                        self.looping = true;
                        return produced;
                    }
                }
                if (self.generation_usage) |usage| usage.record(generated_at);
                on_token(ctx, token) catch |e| {
                    if (e == error.StopSequence) return produced;
                    return e;
                };
                produced += 1;
                self.tokens_generated += 1;
                self.spec_stats.tokens += 1;
                last = token;
            }
        }
        return produced;
    }

    /// Drafters that recycle (Drafter.rows) get each verified node and the top token after it.
    fn recycle(self: *Session, options: spec.Options, params: sampler.SampleParams, round: Round, toks: []const u32, logits: []const f32) void {
        const a = options.drafter.rows;
        const b = if (options.alt) |x| x.rows else null;
        var top: [64]u32 = undefined;
        if (a == null and b == null or toks.len > top.len) return;
        const V = self.model.cfg.vocab_size;
        const ids = if (self.st.dev != null and round.verified_draft and self.greedyRounds(params)) verify_dev.ids(self.st.dev.?) else null;
        if (round.plain_id) |pid| { // a plain argmax round: only the last node's top is the id
            for (top[0..toks.len], 0..) |*t, r| t.* = if (r == toks.len - 1) pid else sampler.argmax(logits[r * V ..][0..V]);
        } else for (top[0..toks.len], 0..) |*t, r| t.* = if (ids) |g| g[r] else sampler.argmax(logits[r * V ..][0..V]);
        if (a) |f| f(options.drafter.ctx, toks, top[0..toks.len]);
        if (b) |f| f(options.alt.?.ctx, toks, top[0..toks.len]);
    }

    pub fn specSel(self: *Session) ?*spec_sel.Sel {
        if (!self.spec_sel_tried) self.spec_sel = spec_sel.Sel.create(self.gpa, self.model);
        self.spec_sel_tried = true;
        return self.spec_sel;
    }

    /// Expert pricing for fixed-depth and mix rounds, where Depth.pick does not govern.
    pub fn selFixed(self: *Session) ?*spec_sel.Sel {
        if (!self.sel_fixed_tried) self.sel_fixed = spec_sel.Sel.create(self.gpa, self.model);
        self.sel_fixed_tried = true;
        return self.sel_fixed;
    }

    /// How many of drafts lead `emitted` (the round's tokens after its root).
    fn leading(drafts: []const u32, emitted: []const u32) usize {
        var i: usize = 0;
        while (i < drafts.len and i < emitted.len and drafts[i] == emitted[i]) i += 1;
        return i;
    }

    pub fn usageNow(self: *const Session) u64 {
        return if (self.generation_usage != null) self.generationNow() else 0;
    }

    pub fn recordWork(self: *Session, start: u64) void {
        if (self.generation_usage) |usage| {
            const now = self.generationNow();
            usage.work_ns += now - start;
            usage.record(now);
        }
    }

    fn decodeElapsed(self: *const Session, start: u64) u64 {
        return self.st.decodeNow() - start;
    }

    const Round = struct { consumed: usize, accepted: usize, sample_ns: u64, verified_draft: bool, tree: bool = false, alt_won: bool = false, plain_id: ?u32 = null };

    /// A path's verification: the drafts after its root accepted while they match the
    /// samples (or up to a stop); position is the row of the next sample.
    const Walk = struct { position: usize, accepted: usize, next: u32, ns: u64 };

    /// Greedy rounds on the device can bring back each row's argmax instead of the rows
    /// (nothing else reads them then); ZINC_ROUND_ROWS=1 keeps the rows (A/B).
    fn greedyRounds(self: *const Session, params: sampler.SampleParams) bool {
        // no penalty active: argmax fast paths ignore penalties and skip counts
        return params.temperature <= 0 and !params.hasPenalties() and self.constraint == null and self.output == null and libc.getenv("ZINC_ROUND_ROWS") == null;
    }

    /// Plain greedy decode here can likewise bring back only the argmax: at
    /// temperature <= 0 sampling is exactly argmax (top_p/min_p/top_k never apply,
    /// and there are no penalties or logit bias to apply), so the full row is read
    /// by nobody once the conditions below hold. ZINC_HOST_ARGMAX=1, and a logit
    /// dump, keep the full row. Read once per generation, as ZINC_HOST_VERIFY is.
    fn greedyStep(self: *const Session, params: sampler.SampleParams) bool {
        return params.temperature <= 0 and !params.hasPenalties() and self.constraint == null and self.output == null and self.st.trace == null and self.st.calib == null and std.c.getenv("ZINC_HOST_ARGMAX") == null and std.c.getenv("ZINC_LOGITS_OUT") == null;
    }

    /// walk, where ids (if set) are the rows' argmaxes (what greedy sampling picks).
    fn walk(self: *Session, alloc: std.mem.Allocator, params: sampler.SampleParams, stop_id: ?u32, path: []const u32, lg: []f32, ids: ?[]const u32) !Walk {
        const V = self.model.cfg.vocab_size;
        var w: Walk = .{ .position = 0, .accepted = 0, .next = 0, .ns = 0 };
        w.next = while (true) : (w.position += 1) {
            const draft = if (w.position + 1 < path.len) path[w.position + 1] else null;
            const start = self.st.decodeNow();
            const row = lg[w.position * V ..][0..V];
            if (self.constraint) |c| if (c.apply(row, null) == 0) break stop_id orelse self.model.cfg.eos_token_id;
            const chosen = if (ids) |g| g[w.position] else try self.sampleVerified(alloc, row, params, draft);
            if (self.counts) |ct| try ct.add(self.gpa, chosen);
            if (self.constraint) |c| c.advance(chosen);
            w.ns += self.decodeElapsed(start);
            if (chosen != draft) break chosen;
            w.accepted += 1;
            if (self.isStop(chosen, stop_id)) break chosen;
        };
        return w;
    }

    /// walk over a two-branch tree (nodes[0..la], then the second branch): one sample a
    /// position from a live branch's row (both share the prefix), each branch whose draft it
    /// is followed on. Exact at any temperature: the drafts are point masses. b: the second
    /// branch is the one kept (the first on a tie).
    fn walkTree(self: *Session, alloc: std.mem.Allocator, params: sampler.SampleParams, stop_id: ?u32, nodes: []const u32, la: usize, lg: []f32, ids: ?[]const u32) !struct { w: Walk, b: bool } {
        const V = self.model.cfg.vocab_size;
        const lb = nodes.len - la;
        var w: Walk = .{ .position = 0, .accepted = 0, .next = 0, .ns = 0 };
        var on = [2]bool{ true, true };
        w.next = while (true) : (w.position += 1) {
            const p = w.position;
            const da: ?u32 = if (on[0] and p + 1 < la) nodes[p + 1] else null;
            const db: ?u32 = if (on[1] and p + 1 < lb) nodes[la + p + 1] else null;
            const r = if (on[0]) p else la + p;
            const start = self.st.decodeNow();
            const chosen = if (ids) |g| g[r] else try self.sampleVerified(alloc, lg[r * V ..][0..V], params, da orelse db);
            if (self.counts) |ct| try ct.add(self.gpa, chosen);
            w.ns += self.decodeElapsed(start);
            const next = [2]bool{ da != null and da.? == chosen, db != null and db.? == chosen };
            if (!next[0] and !next[1]) break chosen;
            on = next;
            w.accepted += 1;
            if (self.isStop(chosen, stop_id)) break chosen;
        };
        return .{ .w = w, .b = !on[0] };
    }

    /// Time and GPU round trips spent in the drafter (spec_stats.head_*).
    const HeadClock = struct {
        t: u64,
        trips: u64,
        fn start(self: *const Session) HeadClock {
            return .{ .t = self.st.decodeNow(), .trips = if (self.st.gpu) |g| g.trips else 0 };
        }
        fn stop(c: HeadClock, self: *Session) u64 {
            const ns = self.decodeElapsed(c.t);
            self.spec_stats.head_ns += ns;
            if (self.st.gpu) |g| self.spec_stats.head_trips += g.trips - c.trips;
            return ns;
        }
    };

    /// Drafting pauses while the running share of drafts accepted is under min_accept.
    const Gate = struct {
        rate: f32 = 1,
        paused: u32 = 0,
        fn score(g: *Gate, o: spec.Options, accepted: usize, proposed: usize) void {
            const r = @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(proposed));
            g.rate = 0.7 * g.rate + 0.3 * r;
            if (g.rate >= o.min_accept) return;
            g.paused = o.pause;
            g.rate = o.min_accept; // a clean slate after the pause
        }
    };

    fn verifyRound(
        self: *Session,
        alloc: std.mem.Allocator,
        params: sampler.SampleParams,
        stop_id: ?u32,
        tokens: []u32,
        k_in: usize,
        logits: []f32,
        rows: []f32,
        snapshot: *?Snapshot,
        alt: []const u32,
        nodes: []u32,
    ) !Round {
        const V = self.model.cfg.vocab_size;
        const W = self.st.streams.len;
        const dev = self.st.dev;
        // a second drafter's branch: both verified in one round (a tree)
        if (dev != null and k_in > 0 and alt.len > 0 and spec.treeAt(params.temperature)) {
            if (try self.verifyTree(alloc, params, stop_id, tokens, k_in, logits, rows, alt, nodes)) |r| return r;
        }
        // no VRAM for a round's buffers: the drafts go unverified, a plain step instead
        const k = if (dev != null and k_in > 0 and !verify_dev.ready(self.model, &self.st, dev.?, k_in + 1)) 0 else k_in;
        const streams = if (rows.len > 0) rows[0 .. (k + 1) * W] else null;
        // No draft, greedy, device trunk: plain greedy's own path (stepArgmax) -
        // the id only comes down, no logits row, no host sample; the caller keeps
        // the carried id in step with plain decode (next_id). A stream drafter
        // (MTP head) still gets the step's streams, as one plain step feeds it.
        if (dev != null and k == 0 and self.greedyStep(params) and alt.len == 0) {
            const d = dev.?;
            const start = self.st.decodeNow();
            if (d.ad) |a| if (a.pos != self.st.pos) try a.sync(&self.st); // rows from rounds
            d.want_streams = streams != null;
            defer d.want_streams = false;
            const id = try self.model.stepArgmax(&self.st, tokens[0]);
            if (id) |x| {
                if (streams) |out| @memcpy(out, self.st.streams);
                self.spec_stats.plain_ns += self.decodeElapsed(start);
                tokens[1] = x;
                return .{ .consumed = 1, .accepted = 0, .sample_ns = 0, .verified_draft = false, .plain_id = x };
            }
            // no trunk after all: fall through to the full-logits step below
        }
        if (dev) |d| { // on the GPU trunk: one device step, or a batched round
            if (k == 0) {
                const start = self.st.decodeNow();
                if (d.ad) |a| if (a.pos != self.st.pos) try a.sync(&self.st); // rows from rounds
                d.want_streams = streams != null;
                defer d.want_streams = false;
                @memcpy(logits[0..V], (try self.model.step(&self.st, tokens[0], true)).?);
                if (streams) |out| @memcpy(out, self.st.streams);
                self.spec_stats.plain_ns += self.decodeElapsed(start);
            } else {
                const start = self.st.decodeNow();
                d.greedy_rounds = self.greedyRounds(params);
                defer d.greedy_rounds = false;
                try verify_dev.run(self.model, &self.st, d, tokens[0 .. k + 1], &.{k + 1}, logits[0 .. (k + 1) * V], streams);
                const ns = self.decodeElapsed(start);
                self.spec_stats.device_verify_ns += ns;
                if (self.st.decode_profile) |profile| {
                    profile.device += ns;
                    profile.device_calls += 1;
                }
            }
        } else {
            // Save one copy of the recurrent buffers per batch. On rejection,
            // restore them and truncate the append-only caches, then run one
            // headless replay.
            // Without ZINC_GDN_SNAP the GDN state is not copied: the round leaves it as it
            // was (gdn_round), and keeping every row commits them; a cut back's replay
            // starts from it.
            if (k > 0) {
                if (snapshot.* == null) snapshot.* = try Snapshot.initGdn(self.gpa, &self.st, gdn_round.old());
                if (self.st.ptrace) predict_trace.checkpoint();
                const start = self.st.decodeNow();
                try snapshot.*.?.save(&self.st);
                self.spec_stats.save_ns += self.decodeElapsed(start);
                if (self.st.decode_profile != null) self.spec_stats.save_bytes += snapshot.*.?.copy_bytes;
                if (!snapshot.*.?.gdn) try gdn_round.beginChain(&self.gdn_rd, self.gpa, self.model, &self.st, k + 1);
            }
            defer self.st.gdn_round = null;
            const start = self.st.decodeNow();
            try self.model.decodeBatchStreams(&self.st, tokens[0 .. k + 1], logits[0 .. (k + 1) * V], streams);
            const ns = self.decodeElapsed(start);
            if (k > 0) self.spec_stats.verify_ns += ns else self.spec_stats.plain_ns += ns;
        }

        const gids = if (dev != null and k > 0 and self.greedyRounds(params)) verify_dev.ids(dev.?) else null;
        const w = try self.walk(alloc, params, stop_id, tokens[0 .. k + 1], logits, gids);
        const accepted = w.accepted;
        const position = w.position;
        const sample_ns = w.ns;
        const next = w.next;

        // Keep the last sample pending, as in generateStream. Replay the old
        // pending token and the accepted non-stop prefix. The replacement or
        // bonus token enters the model at the start of the next round.
        const consumed = position + 1;
        if (dev) |d| {
            if (k > 0) { // the kept rows go into the host state (and a cut back if short)
                const start = self.st.decodeNow();
                try verify_dev.keep(self.model, &self.st, d, 0, tokens[0 .. k + 1], consumed);
                self.spec_stats.device_cutback_ns += self.decodeElapsed(start);
            }
        } else if (consumed < k + 1) {
            const restore_start = self.st.decodeNow();
            try snapshot.*.?.restore(&self.st);
            if (self.st.decode_profile != null) {
                self.spec_stats.restore_ns += self.decodeElapsed(restore_start);
                self.spec_stats.restore_bytes += snapshot.*.?.copy_bytes;
            }
            const replay_start = self.st.decodeNow();
            if (self.st.ptrace) predict_trace.rollback();
            try self.model.decodeBatch(&self.st, tokens[0..consumed], null);
            if (self.st.decode_profile != null) self.spec_stats.replay_ns += self.decodeElapsed(replay_start);
        } else if (k > 0 and !snapshot.*.?.gdn) {
            const start = self.st.decodeNow();
            gdn_round.commitChain(&self.gdn_rd.?, self.model, &self.st, consumed);
            if (self.st.decode_profile != null) self.spec_stats.replay_ns += self.decodeElapsed(start);
        }
        if (gids != null) try verify_dev.rowTo(dev.?, position, self.st.logits) else if (self.output == null) @memcpy(self.st.logits, logits[position * V ..][0..V]);
        tokens[consumed] = next;
        return .{ .consumed = consumed, .accepted = accepted, .sample_ns = sample_ns, .verified_draft = k > 0 };
    }

    /// Two branches from the pending token, tokens[0..k+1] and [tokens[0], alt...], in one
    /// device round, walked together (walkTree); the kept one is written back into tokens
    /// and rows. Null: no room for it (the caller verifies the first branch alone).
    fn verifyTree(self: *Session, alloc: std.mem.Allocator, params: sampler.SampleParams, stop_id: ?u32, tokens: []u32, k: usize, logits: []f32, rows: []f32, alt: []const u32, nodes: []u32) !?Round {
        const V = self.model.cfg.vocab_size;
        const W = self.st.streams.len;
        const d = self.st.dev.?;
        const la = k + 1;
        const lb = alt.len + 1;
        const n = la + lb;
        if (nodes.len < n or logits.len < n * V or (rows.len > 0 and rows.len < n * W)) return null;
        if (!verify_dev.readyTree(self.model, &self.st, d, n, @max(la, lb))) return null;
        @memcpy(nodes[0..la], tokens[0..la]);
        nodes[la] = tokens[0];
        @memcpy(nodes[la + 1 ..][0..alt.len], alt);
        const start = self.st.decodeNow();
        const greedy = self.greedyRounds(params);
        d.greedy_rounds = greedy;
        defer d.greedy_rounds = false;
        verify_dev.run(self.model, &self.st, d, nodes[0..n], &.{ la, lb }, logits[0 .. n * V], if (rows.len > 0) rows[0 .. n * W] else null) catch |e| {
            if (e == error.TreeUnsupported) return null;
            return e;
        };
        self.spec_stats.device_verify_ns += self.decodeElapsed(start);
        const gids = if (greedy) verify_dev.ids(d) else null;
        const tw = try self.walkTree(alloc, params, stop_id, nodes[0..n], la, logits, if (gids) |g| g[0..n] else null);
        const b_wins = tw.b;
        const w = tw.w;
        const consumed = w.position + 1;
        const o: usize = if (b_wins) la else 0;
        const cut = self.st.decodeNow();
        try verify_dev.keep(self.model, &self.st, d, @intFromBool(b_wins), nodes[o..][0..consumed], consumed);
        self.spec_stats.device_cutback_ns += self.decodeElapsed(cut);
        // the kept path in the places the caller reads
        @memcpy(tokens[0..consumed], nodes[o..][0..consumed]);
        if (rows.len > 0 and b_wins) std.mem.copyForwards(f32, rows[0 .. consumed * W], rows[o * W ..][0 .. consumed * W]);
        if (b_wins) if (self.st.taps) |tp| tp.keep(o, consumed);
        if (greedy) try verify_dev.rowTo(d, o + w.position, self.st.logits) else if (self.output == null) @memcpy(self.st.logits, logits[(o + w.position) * V ..][0..V]);
        tokens[consumed] = w.next;
        self.spec_stats.tree_rounds += 1;
        self.spec_stats.alt_wins += @intFromBool(b_wins);
        return .{ .consumed = consumed, .accepted = w.accepted, .sample_ns = w.ns, .verified_draft = true, .tree = true, .alt_won = b_wins };
    }

    pub fn generate(self: *Session, alloc: std.mem.Allocator, prompt: []const u32, max_tokens: usize, stop_id: ?u32, params: sampler.SampleParams) ![]u32 {
        const Ctx = struct {
            alloc: std.mem.Allocator,
            list: std.ArrayList(u32) = .empty,
            fn cb(c: *@This(), id: u32) !void {
                try c.list.append(c.alloc, id);
            }
        };
        var ctx: Ctx = .{ .alloc = alloc };
        errdefer ctx.list.deinit(alloc);
        _ = try self.generateStream(alloc, prompt, max_tokens, stop_id, params, &ctx, Ctx.cb);
        return ctx.list.toOwnedSlice(alloc);
    }
};

const testing = std.testing;
const testdata = @import("testdata.zig");

fn tinySession(gpa: std.mem.Allocator, model: *const model_zig.Model) !Session {
    return Session.init(gpa, model, null);
}

test "streamed prefill matches one-shot: tokens, next logits, rollback" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var plain = try tinySession(gpa, &model);
    defer plain.deinit();
    var streamed = try tinySession(gpa, &model);
    defer streamed.deinit();

    const base = [_]u32{ 11, 22, 33, 44, 55 };
    const words = try plain.generate(gpa, &base, 8, null, .{});
    defer gpa.free(words);
    // plain's history is now base + words; give streamed the same history
    const got0 = try streamed.generate(gpa, &base, 8, null, .{});
    defer gpa.free(got0);
    try testing.expectEqualSlices(u32, words, got0);

    // stream a long extension in stable chunks, end it, and generate on
    var ext: std.ArrayList(u32) = .empty;
    defer ext.deinit(gpa);
    for (0..600) |i| try ext.append(gpa, @intCast(3 + (i * 37) % 300));
    const full = try std.mem.concat(gpa, u32, &.{ plain.history.items, ext.items });
    defer gpa.free(full);
    _ = try streamed.beginStream(full[0..plain.history.items.len]);
    var at = streamed.stream.start;
    while (at < full.len) {
        const n = @min(full.len, at + 97);
        try streamed.feedStream(full[at..n]);
        at = n;
    }
    try streamed.endStream(full);
    const a = try plain.generate(gpa, full, 12, null, .{});
    defer gpa.free(a);
    const b = try streamed.generate(gpa, full, 12, null, .{});
    defer gpa.free(b);
    try testing.expectEqualSlices(u32, a, b);
    try testing.expectEqualSlices(u32, plain.history.items, streamed.history.items);

    // next-token logits after the streamed prompt equal the one-shot ones, bit for bit
    var s1 = try tinySession(gpa, &model);
    defer s1.deinit();
    var s2 = try tinySession(gpa, &model);
    defer s2.deinit();
    _ = try s1.model.prefillFed(&s1.st, full, true, null, null);
    _ = try s2.beginStream(&.{1});
    s2.rollbackStream();
    _ = try s2.beginStream(full[0..10]);
    var j: usize = s2.stream.start;
    while (j < full.len) {
        const n = @min(full.len, j + 131);
        try s2.feedStream(full[j..n]);
        j = n;
    }
    try s2.endStream(full);
    const l1 = (try s1.model.step(&s1.st, 42, true)).?;
    const l2 = (try s2.model.step(&s2.st, 42, true)).?;
    try testing.expectEqualSlices(u32, @ptrCast(l1), @ptrCast(l2));

    // rollback mid-stream leaves the state the one-shot path left at begin
    var s3 = try tinySession(gpa, &model);
    defer s3.deinit();
    const warm3 = try s3.generate(gpa, &base, 5, null, .{});
    defer gpa.free(warm3);
    const hist = try gpa.dupe(u32, s3.history.items);
    defer gpa.free(hist);
    const grown = try std.mem.concat(gpa, u32, &.{ hist, ext.items[0..10] });
    defer gpa.free(grown);
    _ = try s3.beginStream(grown); // extends history strictly, so reuse keeps all of it
    try s3.feedStream(ext.items[0..200]);
    try testing.expect(s3.st.pos > hist.len);
    s3.rollbackStream();
    try testing.expectEqualSlices(u32, hist, s3.history.items);
    try testing.expectEqual(hist.len, s3.st.pos);
    const c = try s3.generate(gpa, hist, 6, null, .{});
    defer gpa.free(c);
    var s4 = try tinySession(gpa, &model);
    defer s4.deinit();
    const warm4 = try s4.generate(gpa, &base, 5, null, .{}); // same history as s3's hist
    defer gpa.free(warm4);
    const e = try s4.generate(gpa, hist, 6, null, .{});
    defer gpa.free(e);
    try testing.expectEqualSlices(u32, e, c);
}

test "Session: streamPlain leaves counts null and restores a previous map" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    const a = try s.generate(gpa, &prompt, 4, null, .{});
    defer gpa.free(a);
    try testing.expect(a.len > 0);
    // no dangling pointer to the freed stack local; second generation works too
    try testing.expect(s.counts == null);
    const b = try s.generate(gpa, &prompt, 4, null, .{});
    defer gpa.free(b);
    try testing.expectEqualSlices(u32, a, b);
    try testing.expect(s.counts == null);
    // a previous counts map (think_budget's bridge) survives by pointer, untouched
    var prev: sampler.Counts = .{};
    defer prev.deinit(gpa);
    try prev.add(gpa, 7);
    s.counts = &prev;
    const c = try s.generate(gpa, &prompt, 3, null, .{});
    defer gpa.free(c);
    try testing.expect(s.counts == &prev);
    try testing.expectEqual(@as(u32, 1), prev.map.get(7).?);
}

test "Session: a strong presence penalty changes greedy output; off matches argmax" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    const off = try plain.generate(gpa, &prompt, 24, null, .{});
    defer gpa.free(off);
    var penalised = try Session.init(gpa, &model, null);
    defer penalised.deinit();
    const on = try penalised.generate(gpa, &prompt, 24, null, .{ .temperature = 0, .presence_penalty = 100 });
    defer gpa.free(on);
    try testing.expect(!std.mem.eql(u32, off, on));
    // first token identical (no counts yet); penalised tokens never repeat that one
    try testing.expectEqual(off[0], on[0]);
    try std.testing.expect(std.mem.indexOfScalar(u32, on[1..], off[0]) == null);
}

test "Session: greedy output is the argmax chain, and an extended prompt reuses state" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    const a = try s.generate(gpa, &prompt, 6, null, .{});
    defer gpa.free(a);
    try testing.expectEqual(@as(usize, 0), s.reused_tokens);

    {
        var profiled = try Session.init(gpa, &model, null);
        defer profiled.deinit();
        var profile: model_zig.DecodeProfile = .{};
        profiled.decode_profile = &profile;
        const timed = try profiled.generate(gpa, &prompt, 6, null, .{});
        defer gpa.free(timed);
        try testing.expectEqualSlices(u32, a, timed);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(s.st.logits), std.mem.sliceAsBytes(profiled.st.logits));
        try testing.expectEqual(@as(usize, 5), profile.samples);
        try testing.expect(profiled.st.decode_profile == null);
    }

    // reference: feed prompt + a[0..n] from scratch; the argmax after each must be a[n]
    var st = try model_zig.State.init(gpa, &model);
    defer st.deinit();
    var logits: []const f32 = &.{};
    for (prompt) |t| logits = (try model.step(&st, t, true)).?;
    for (a) |want| {
        try testing.expectEqual(want, sampler.argmax(logits));
        logits = (try model.step(&st, want, true)).?;
    }

    // same conversation continued: only the new tokens are fed, and the result is unchanged
    var longer: [5 + 5 + 2]u32 = undefined;
    @memcpy(longer[0..5], &prompt);
    @memcpy(longer[5..10], a[0..5]);
    longer[10] = 7;
    longer[11] = 99;
    const b = try s.generate(gpa, &longer, 4, null, .{});
    defer gpa.free(b);
    try testing.expectEqual(@as(usize, 10), s.reused_tokens);

    var fresh = try Session.init(gpa, &model, null);
    defer fresh.deinit();
    const c = try fresh.generate(gpa, &longer, 4, null, .{});
    defer gpa.free(c);
    try testing.expectEqualSlices(u32, c, b);

    // the next turn repeats the last prompt but renders the reply differently: the state
    // comes back from the snapshot at the end of that prompt, and the answer is unchanged
    var next: [12 + 3]u32 = undefined;
    @memcpy(next[0..12], &longer);
    next[12] = 5;
    next[13] = 6;
    next[14] = 8;
    const d = try s.generate(gpa, &next, 4, null, .{});
    defer gpa.free(d);
    try testing.expectEqual(@as(usize, 12), s.reused_tokens);
    var fresh2 = try Session.init(gpa, &model, null);
    defer fresh2.deinit();
    const e = try fresh2.generate(gpa, &next, 4, null, .{});
    defer gpa.free(e);
    try testing.expectEqualSlices(u32, e, d);

    try testing.expectError(error.ContextTooLong, blk: {
        s.max_context = 8;
        break :blk s.generate(gpa, &longer, 4, null, .{});
    });
    s.max_context = 1 << 20;
    // an exact retry of the last prompt (an agent resending after a timeout or a
    // dropped connection) reuses the snapshot whole instead of re-prefilling it;
    // the reply is the one a fresh session gives
    const r = try s.generate(gpa, &next, 4, null, .{});
    defer gpa.free(r);
    try testing.expectEqual(@as(usize, next.len), s.reused_tokens);
    try testing.expectEqualSlices(u32, e, r);
}

test "Session: an exact retry with a qch head does not apply the correction twice" {
    // headLogits applies qch in place on st.x; the snapshot saved at endPrompt holds the
    // raw x, so a retry that restores it and samples the head must give the fresh reply.
    // Without the guard the restored x is corrected again and the reply can drift.
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const H = model.cfg.hidden_size;
    const r = 4;
    const ab = try gpa.alloc(f32, 2 * r * H);
    defer gpa.free(ab);
    for (ab, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.03 - 0.09;
    model.qch = .{ .H = H, .r = r, .act = false, .a = ab[0 .. r * H], .b = ab[r * H ..] };
    defer model.qch = null;
    const prompt = [_]u32{ 11, 22, 33, 44, 55, 7, 99, 3, 141, 59, 26, 5, 35, 89, 79, 250, 17 };
    var s = try tinySession(gpa, &model);
    defer s.deinit();
    const want = try s.generate(gpa, &prompt, 6, null, .{});
    defer gpa.free(want);
    // exact retry: the state is restored from the snapshot (it holds the raw x)
    const got = try s.generate(gpa, &prompt, 6, null, .{});
    defer gpa.free(got);
    try testing.expectEqual(@as(usize, prompt.len), s.reused_tokens);
    try testing.expectEqualSlices(u32, want, got);
    // and a third retry: each head call must still see the raw x
    const got2 = try s.generate(gpa, &prompt, 6, null, .{});
    defer gpa.free(got2);
    try testing.expectEqualSlices(u32, want, got2);
    // logits level: the head over the snapshot-restored x equals the fresh prefill's
    var fresh = try model_zig.State.init(gpa, &model);
    defer fresh.deinit();
    const want_logits = (try model.prefill(&fresh, &prompt, true, null)).?;
    const saved = try gpa.alloc(f32, want_logits.len);
    defer gpa.free(saved);
    @memcpy(saved, want_logits);
    var st2 = try model_zig.State.init(gpa, &model);
    defer st2.deinit();
    // as in a real turn: the head runs (correcting st.x in place), then endPrompt saves
    _ = try model.prefill(&st2, &prompt, true, null);
    var snap = try Snapshot.init(gpa, &st2);
    defer snap.deinit();
    try snap.save(&st2);
    try snap.restore(&st2);
    try testing.expectEqualSlices(f32, saved, model.headLogits(&st2, null));
    // restoring again must still give the same row (no compounding correction)
    try snap.restore(&st2);
    try testing.expectEqualSlices(f32, saved, model.headLogits(&st2, null));
}

test "Session: a released snapshot is not reused whole" {
    // toNvfp4Now/forget release the snapshot's KV pages but keep snap_tokens;
    // an exact retry must not trust that husk (its x no longer matches pos).
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var s = try tinySession(gpa, &model);
    defer s.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55, 7, 99, 3 };
    const want = try s.generate(gpa, &prompt, 6, null, .{});
    defer gpa.free(want);
    try testing.expect(s.snap != null);
    s.snap.?.release(); // as toNvfp4Now does, leaving snap_tokens behind
    const got = try s.generate(gpa, &prompt, 6, null, .{});
    defer gpa.free(got);
    try testing.expectEqualSlices(u32, want, got);
}

test "Session: forgetting a conversation frees its KV pages, the snapshot's too" {
    const gpa = testing.allocator;
    const pages = @import("../kv/pages.zig");
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const base = pages.live_bytes.load(.monotonic);
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    const a = try s.generate(gpa, &prompt, 6, null, .{});
    defer gpa.free(a);
    try testing.expect(pages.live_bytes.load(.monotonic) > base);
    s.forget();
    try testing.expectEqual(base, pages.live_bytes.load(.monotonic));
}

test "restricted tiny model matches full logits and masked greedy generation" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();

    const pool = try model_zig.Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    var session = try Session.init(gpa, &model, pool);
    defer session.deinit();
    var full = try model_zig.State.init(gpa, &model);
    defer full.deinit();

    var ids: [107]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i * 3);
    var compact: [ids.len]f32 = undefined;
    const output: model_zig.RestrictedOutput = .{ .ids = &ids, .logits = &compact };
    session.output = output;

    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var logits: []const f32 = undefined;
    for (prompt) |id| {
        logits = (try model.step(&full, id, true)).?;
        _ = try model.stepWithOutput(&session.st, id, true, output);
        for (ids, compact) |row, value| {
            try testing.expectEqual(@as(u32, @bitCast(logits[row])), @as(u32, @bitCast(value)));
        }
    }

    var expected: [6]u32 = undefined;
    for (&expected) |*id| {
        var masked: [320]f32 = @splat(-std.math.inf(f32));
        for (ids) |row| masked[row] = logits[row];
        id.* = sampler.argmax(&masked);
        try testing.expect(id.* != model.cfg.eos_token_id);
        logits = (try model.step(&full, id.*, true)).?;
    }
    const generated = try session.generate(gpa, &prompt, expected.len, null, .{});
    defer gpa.free(generated);
    try testing.expectEqualSlices(u32, &expected, generated);

    const stopped = try session.generate(gpa, &prompt, expected.len, expected[0], .{});
    defer gpa.free(stopped);
    try testing.expectEqual(@as(usize, 0), stopped.len);

    const eos = [_]u32{model.cfg.eos_token_id};
    session.output = .{ .ids = &eos, .logits = compact[0..1] };
    const eos_stopped = try session.generate(gpa, &prompt, expected.len, null, .{});
    defer gpa.free(eos_stopped);
    try testing.expectEqual(@as(usize, 0), eos_stopped.len);

    // A regular step still fills the entire state.logits array.
    session.st.reset(&model);
    full.reset(&model);
    for (prompt) |id| {
        _ = try model.step(&session.st, id, true);
        _ = try model.step(&full, id, true);
    }
    try testing.expectEqualSlices(f32, full.logits, session.st.logits);
}

test "restricted output: penalties hit tokens by id (plain decode and sampleFirst)" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();

    // restricted to every tiny-vocab id except EOS (7), ascending
    var ids: [319]u32 = undefined;
    var n: usize = 0;
    for (0..320) |i| {
        if (i == model.cfg.eos_token_id) continue;
        ids[n] = @intCast(i);
        n += 1;
    }
    var compact: [319]f32 = undefined;
    const output: model_zig.RestrictedOutput = .{ .ids = ids[0..n], .logits = compact[0..n] };

    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    const gen = struct {
        fn run(g: std.mem.Allocator, m: *const model_zig.Model, out: model_zig.RestrictedOutput, params: sampler.SampleParams) ![]u32 {
            var s = try Session.init(g, m, null);
            defer s.deinit();
            s.output = out;
            return s.generate(g, &prompt, 24, null, params);
        }
    };
    const off = try gen.run(gpa, &model, output, .{ .temperature = 0 });
    defer gpa.free(off);
    try testing.expectEqual(@as(usize, 24), off.len);
    const on = try gen.run(gpa, &model, output, .{ .temperature = 0, .presence_penalty = 100 });
    defer gpa.free(on);
    try testing.expectEqual(@as(usize, 24), on.len);
    // penalties by id: the first pick is context-free, later picks never repeat a seen token
    try testing.expectEqual(off[0], on[0]);
    for (on, 0..) |tok, i| for (on[0..i]) |prev| try testing.expect(tok != prev);
    try testing.expect(!std.mem.eql(u32, off, on));

    // sampleFirst (the speculative entry) with a pre-filled counts map:
    // greedy presence 10 on {1,5,4} over ids {3,7,9} picks token 9, restored row
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    var cids = [_]u32{ 3, 7, 9 };
    var clogits = [_]f32{ 1.0, 5.0, 4.0 };
    s.output = .{ .ids = &cids, .logits = &clogits };
    var counts: sampler.Counts = .{};
    defer counts.deinit(gpa);
    try counts.add(gpa, 7);
    s.counts = &counts;
    const picked = try s.sampleFirst(gpa, &clogits, .{ .temperature = 0, .presence_penalty = 10 }, null);
    try testing.expectEqual(@as(u32, 9), picked);
    try testing.expectEqual(@as(u32, 1), counts.map.get(9).?);
    // counts now {7:1, 9:1}; presence 100 leaves only token 3 unpenalised
    var clog2 = [_]f32{ 1.0, 5.0, 4.0 };
    const picked_hot = try s.sampleFirst(gpa, &clog2, .{ .temperature = 1, .top_p = 1, .presence_penalty = 100 }, null);
    try testing.expectEqual(@as(u32, 3), picked_hot);
}

const TestDrafter = struct {
    continuation: []const u32,
    prompt: []const u32,
    vocab: u32,
    mode: enum { right, wrong, random, partial },
    rng: std.Random.DefaultPrng = .init(9431),

    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *TestDrafter = @ptrCast(@alignCast(ctx));
        const offset = history.len - self.prompt.len;
        testing.expectEqualSlices(u32, self.prompt, history[0..self.prompt.len]) catch unreachable;
        testing.expectEqualSlices(u32, self.continuation[0..offset], history[self.prompt.len..]) catch unreachable;
        const n = @min(out.len, self.continuation.len - offset);
        for (out[0..n], self.continuation[offset..][0..n], 0..) |*id, want, i| {
            id.* = switch (self.mode) {
                .right => want,
                .wrong => (want + 1) % self.vocab,
                .random => self.rng.random().uintLessThan(u32, self.vocab),
                .partial => if (i < 2) want else (want + 1) % self.vocab,
            };
        }
        return n;
    }
};

test "speculative greedy matches plain output and next logits across drafter quality and stops" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();

    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    const continuation = try plain.generate(gpa, &prompt, 20, null, .{});
    defer gpa.free(continuation);
    try testing.expect(continuation.len >= 9);

    defer gdn_round.snap = null;
    for ([_]bool{ false, true }) |old| for ([_]?u32{ null, continuation[3] }) |stop| {
        gdn_round.snap = old;
        const expected = try plain.generate(gpa, &prompt, 20, stop, .{});
        defer gpa.free(expected);
        try testing.expect(expected.len > 0);
        const next_input = expected[expected.len - 1];
        for ([_]@FieldType(TestDrafter, "mode"){ .right, .wrong, .random, .partial }) |mode| {
            var session = try Session.init(gpa, &model, null);
            defer session.deinit();
            session.st.prefill_chunk = 5;
            var profile: model_zig.DecodeProfile = .{};
            session.decode_profile = &profile;
            var draft: TestDrafter = .{ .continuation = continuation, .prompt = &prompt, .vocab = @intCast(model.cfg.vocab_size), .mode = mode };
            session.speculative = .{ .drafter = .{ .ctx = &draft, .propose = TestDrafter.propose } };

            var usage: Session.GenerationUsage = .{};
            session.generation_usage = &usage;
            const got = try session.generate(gpa, &prompt, 20, stop, .{});
            defer gpa.free(got);
            try testing.expectEqual(got.len, usage.tokens);
            try testing.expect(usage.decodeNs() > 0);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(got));
            try testing.expectEqualSlices(u32, plain.history.items, session.history.items);
            try testing.expectEqual(plain.st.pos, session.st.pos);
            for (plain.st.layers, session.st.layers) |reference, verified| {
                if (reference.attn) |cache| {
                    const actual = verified.attn.?;
                    try testing.expectEqual(cache.k.len, actual.k.len);
                    try testing.expectEqual(cache.v.len, actual.v.len);
                    try testing.expectEqual(cache.groups.len, actual.groups.len);
                    try testing.expectEqual(cache.tail_n, actual.tail_n);
                }
            }

            const stats = session.spec_stats;
            try testing.expectEqual(expected.len - 1, stats.tokens);
            const terminal: usize = @intFromBool(stop != null);
            try testing.expectEqual(got.len - 1 + terminal, profile.samples);
            try testing.expect(stats.rounds > 0);
            try testing.expect(stats.drafted > 0);
            try testing.expectEqual(stats.rounds, stats.draft.rounds + stats.no_draft.rounds);
            try testing.expect(stats.save_bytes > 0);
            switch (mode) {
                .right => try testing.expect(stats.tokensPerRound() > 1),
                .wrong => {
                    try testing.expectEqual(@as(u64, 0), stats.accepted);
                    try testing.expectEqual(stats.save_bytes, stats.restore_bytes);
                },
                .partial => try testing.expect(stats.accepted > 0 and stats.accepted < stats.drafted),
                .random => {},
            }

            var snapshot = try Snapshot.init(gpa, &plain.st);
            defer snapshot.deinit();
            try snapshot.save(&plain.st);
            const want = (try model.step(&plain.st, next_input, true)).?;
            const actual = (try model.step(&session.st, next_input, true)).?;
            for (want, actual) |x, y| try testing.expectApproxEqAbs(x, y, 2e-4);
            try snapshot.restore(&plain.st);
        }
    };
}

test "point-mass verification samples the filtered distribution of a tiny model step" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var session = try Session.init(gpa, &model, null);
    defer session.deinit();

    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    const first = sampler.argmax((try model.prefill(&session.st, &prompt, true, null)).?);
    var snap = try Snapshot.init(gpa, &session.st);
    defer snap.deinit();
    try snap.save(&session.st);
    const logits = try gpa.dupe(f32, (try model.step(&session.st, first, true)).?);
    defer gpa.free(logits);
    const best = sampler.argmax(logits);
    var second: u32 = if (best == 0) 1 else 0;
    for (logits, 0..) |value, id| {
        if (id != best and value > logits[second]) second = @intCast(id);
    }

    try snap.restore(&session.st);
    var batch_logits: [2 * 320]f32 = undefined;
    try model.decodeBatch(&session.st, &.{ first, second }, &batch_logits);

    const params: sampler.SampleParams = .{ .temperature = 1.3, .top_k = 6, .top_p = 0.85, .min_p = 0.04 };
    var baseline: [320]usize = @splat(0);
    var verified: [320]usize = @splat(0);
    const trials = 20_000;
    var rng = std.Random.DefaultPrng.init(147);
    for (0..trials) |_| {
        baseline[try sampler.sample(gpa, logits, params, rng.random())] += 1;
        verified[try session.sampleVerified(gpa, batch_logits[0..320], params, second)] += 1;
    }
    try testing.expect(verified[second] > trials / 20 and verified[second] < trials / 2);
    for (baseline, verified) |want, got| {
        if (want == 0) try testing.expectEqual(want, got);
        try testing.expect(@max(want, got) - @min(want, got) <= trials / 50);
    }
}

test "the prompt-lookup drafter leaves greedy output unchanged" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();

    // every token id once (7 is coprime with the 320-token vocabulary), so each step's
    // last token has an earlier occurrence and the drafter always proposes something
    var prompt: [320]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 7) % 320);
    try testing.expectEqual(@as(usize, 320), model.cfg.vocab_size);
    const rows = prefill.Sink.rows_out;
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    plain.st.prefill_chunk = 64;
    const expected = try plain.generate(gpa, &prompt, 24, null, .{});
    defer gpa.free(expected);

    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    s.lookup = try spec.Lookup.init(gpa, 4, .{ .min_match = 1 });
    const got = try s.generate(gpa, &prompt, 24, null, .{});
    defer gpa.free(got);
    try testing.expectEqualSlices(u32, expected, got);
    try testing.expect(s.spec_stats.drafted > 0);
    // without an MTP drafter no prefill hands out its streams
    try testing.expectEqual(rows, prefill.Sink.rows_out);
}

test "a client stop string ends speculative generation normally, as it does plain generation" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const Stop = struct {
        seen: usize = 0,
        at: usize,
        fn on(self: *@This(), _: u32) !void {
            self.seen += 1;
            if (self.seen == self.at) return error.StopSequence;
        }
    };
    var prompt: [320]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 7) % 320);
    // the 1st token goes out before any round, the 3rd from a verified round
    for ([_]usize{ 1, 3 }) |at| {
        var plain = try Session.init(gpa, &model, null);
        defer plain.deinit();
        var plain_stop: Stop = .{ .at = at };
        const want = try plain.generateStream(gpa, &prompt, 12, null, .{}, &plain_stop, Stop.on);
        try testing.expectEqual(at - 1, want);

        var s = try Session.init(gpa, &model, null);
        defer s.deinit();
        s.lookup = try spec.Lookup.init(gpa, 4, .{ .min_match = 1 });
        var stop: Stop = .{ .at = at };
        try testing.expectEqual(want, try s.generateStream(gpa, &prompt, 12, null, .{}, &stop, Stop.on));
        try testing.expectEqual(at, stop.seen);
    }
}

/// The tiny model's random MTP head; the checkpoint reads the file bytes in `arena`.
pub const TinyMtp = struct {
    arena: std.heap.ArenaAllocator,
    ckpt: model_zig.Checkpoint,
    head: model_zig.Mtp,
    drafter: spec.MtpDrafter,

    pub fn init(self: *TinyMtp, gpa: std.mem.Allocator, model: *const model_zig.Model) !void {
        self.arena = .init(gpa);
        self.ckpt = model_zig.Checkpoint.init(gpa);
        try self.ckpt.addSafetensors(try @import("mtp.zig").tinyMtpFile(self.arena.allocator(), model.cfg));
        self.head = try model_zig.Mtp.init(gpa, model, &self.ckpt);
        self.drafter = try spec.MtpDrafter.init(gpa, &self.head);
    }

    pub fn deinit(self: *TinyMtp, gpa: std.mem.Allocator) void {
        self.drafter.deinit(gpa);
        self.head.deinit();
        self.ckpt.deinit();
        self.arena.deinit();
    }
};

test "MTP sibling branch: the first draft's runner-up and its chain, once, for its history" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var mtp: TinyMtp = undefined;
    try mtp.init(gpa, &model);
    defer mtp.deinit(gpa);
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    s.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = 3 };
    gpa.free(try s.generate(gpa, &.{ 11, 22, 33, 44, 55 }, 12, null, .{}));
    const d = &mtp.drafter;
    const hist = try std.mem.concat(gpa, u32, &.{ d.seen.items, &.{7} });
    defer gpa.free(hist);
    var out: [3]u32 = undefined;
    var alt: [3]u32 = undefined;
    const main = d.drafter();
    try testing.expectEqual(@as(usize, 3), main.propose(main.ctx, hist, &out));
    const pos = mtp.head.state.pos;
    const sib = d.sibling();
    try testing.expectEqual(@as(usize, 0), sib.propose(sib.ctx, hist, &alt)); // off
    d.sib_len = 3;
    try testing.expectEqual(@as(usize, 3), main.propose(main.ctx, hist, &out));
    try testing.expectEqual(pos, mtp.head.state.pos); // only the teacher-forced entry stays
    try testing.expectEqual(@as(usize, 0), sib.propose(sib.ctx, hist[0 .. hist.len - 1], &alt)); // not its history
    try testing.expectEqual(@as(usize, 3), sib.propose(sib.ctx, hist, &alt));
    try testing.expect(alt[0] != out[0] and alt[0] < model.cfg.vocab_size);
    try testing.expectEqual(@as(usize, 0), sib.propose(sib.ctx, hist, &alt)); // once
}

test "MTP drafts leave greedy output, stops and max_tokens unchanged at depths 1..4" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var mtp: TinyMtp = undefined;
    try mtp.init(gpa, &model);
    defer mtp.deinit(gpa);

    const prompts = [_][]const u32{ &.{ 11, 22, 33, 44, 55 }, &.{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 }, &.{200} };
    for (prompts) |prompt| {
        var plain = try Session.init(gpa, &model, null);
        defer plain.deinit();
        const free_run = try plain.generate(gpa, prompt, 20, null, .{});
        defer gpa.free(free_run);
        try testing.expect(free_run.len >= 4);
        for ([_]?u32{ null, free_run[2] }) |stop| {
            for ([_]usize{ 2, 3, 20 }) |max_tokens| {
                const expected = try plain.generate(gpa, prompt, max_tokens, stop, .{});
                defer gpa.free(expected);
                for (1..5) |depth| {
                    var s = try Session.init(gpa, &model, null);
                    defer s.deinit();
                    s.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = depth };
                    s.st.prefill_chunk = 5; // the 12-token prompt reaches the head in 3 chunks
                    const got = try s.generate(gpa, prompt, max_tokens, stop, .{});
                    defer gpa.free(got);
                    try testing.expectEqualSlices(u32, expected, got);
                    try testing.expectEqualSlices(u32, plain.history.items, s.history.items);
                    try testing.expectEqual(plain.st.pos, s.st.pos);
                    try testing.expectEqual(plain.truncated, s.truncated);
                    const stats = s.spec_stats;
                    try testing.expectEqual(expected.len -| 1, stats.tokens);
                    try testing.expect(stats.accepted <= stats.drafted and stats.drafted <= stats.rounds * depth);
                    if (expected.len >= 2) try testing.expect(stats.rounds > 0);
                    // one teacher-forced MTP entry per consumed position but the last, prompt included
                    try testing.expectEqual(s.history.items.len - 1, mtp.head.state.pos);
                    if (max_tokens > 2 and expected.len > 2) try testing.expect(stats.drafted > 0);
                }
            }
        }
    }
}

test "MTP over a draft vocabulary without the likely tokens: greedy output unchanged, Depth drops to plain steps" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var mtp: TinyMtp = undefined;
    try mtp.init(gpa, &model);
    defer mtp.deinit(gpa);
    const prompt = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    const expected = try plain.generate(gpa, &prompt, 160, null, .{});
    defer gpa.free(expected);
    // every id but those greedy decoding emits: no draft can be accepted
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    for (0..model.cfg.vocab_size) |t| if (std.mem.indexOfScalar(u32, expected, @intCast(t)) == null) try ids.append(gpa, @intCast(t));
    try mtp.head.setVocab(ids.items);
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    s.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = 4, .adapt = true };
    const got = try s.generate(gpa, &prompt, 160, null, .{});
    defer gpa.free(got);
    try testing.expectEqualSlices(u32, expected, got);
    try testing.expectEqual(@as(u64, 0), s.spec_stats.accepted);
    try testing.expect(s.spec_depth.p[0] < 0.1);
    // after the first ones, rounds draft only as Depth's probes (1 in 4 to 64)
    try testing.expect(s.spec_stats.drafted < 40);
}

/// Proposes the known greedy continuation (wrong at the end every other round) while the
/// MTP drafter runs alongside on the same hooks, so rounds accept 0..k tokens.
pub const OracleMtp = struct {
    inner: spec.Drafter,
    continuation: []const u32,
    prompt_len: usize,
    vocab: u32,
    round: usize = 0,

    pub fn drafter(self: *OracleMtp) spec.Drafter {
        return .{ .ctx = self, .propose = propose, .prompt = prompt, .accept = accept, .mark = mark };
    }
    fn mark(ctx: *anyopaque) void {
        const self: *OracleMtp = @ptrCast(@alignCast(ctx));
        self.inner.mark.?(self.inner.ctx);
    }
    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *OracleMtp = @ptrCast(@alignCast(ctx));
        _ = self.inner.propose(self.inner.ctx, history, out);
        const offset = history.len - self.prompt_len;
        const n = @min(out.len, self.continuation.len -| offset);
        for (out[0..n], self.continuation[offset..][0..n], 0..) |*id, want, i| {
            id.* = if (self.round % 2 == 1 and i + 1 == n) (want + 1) % self.vocab else want;
        }
        self.round += 1;
        return n;
    }
    fn prompt(ctx: *anyopaque, prefix: []const u32, kept: bool) void {
        const self: *OracleMtp = @ptrCast(@alignCast(ctx));
        self.inner.prompt.?(self.inner.ctx, prefix, kept);
    }
    fn accept(ctx: *anyopaque, tokens: []const u32, streams: []const f32) void {
        const self: *OracleMtp = @ptrCast(@alignCast(ctx));
        self.inner.accept.?(self.inner.ctx, tokens, streams);
    }
};

test "after accepted and rejected rounds the MTP cache matches a fresh teacher-forced head" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var mtp: TinyMtp = undefined;
    try mtp.init(gpa, &model);
    defer mtp.deinit(gpa);

    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();
    const continuation = try plain.generate(gpa, &prompt, 24, null, .{});
    defer gpa.free(continuation);
    try testing.expect(continuation.len >= 12);

    var oracle: OracleMtp = .{ .inner = mtp.drafter.drafter(), .continuation = continuation, .prompt_len = prompt.len, .vocab = @intCast(model.cfg.vocab_size) };
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    s.speculative = .{ .drafter = oracle.drafter(), .max_draft = 4 };
    const got = try s.generate(gpa, &prompt, 24, null, .{});
    defer gpa.free(got);
    try testing.expectEqualSlices(u32, continuation, got);
    const stats = s.spec_stats;
    try testing.expect(stats.accepted > 0 and stats.accepted < stats.drafted);

    try expectStepwiseHead(gpa, &model, &mtp, s.history.items, got[got.len - 1]);
}

test "the MTP head sees the prompt: its first drafts are a stepwise-fed head's" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var mtp: TinyMtp = undefined;
    try mtp.init(gpa, &model);
    defer mtp.deinit(gpa);

    const prompts = [_][]const u32{ &.{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 }, &.{ 11, 22 }, &.{200} };
    for (prompts) |prompt| {
        for ([_]usize{ 1, 3, 64 }) |chunk| {
            var s = try Session.init(gpa, &model, null);
            defer s.deinit();
            s.st.prefill_chunk = chunk;
            s.speculative = .{ .drafter = mtp.drafter.drafter() };
            const rows = prefill.Sink.rows_out;
            // one token: the reply is the first sample, nothing decoded after the prompt
            const got = try s.generate(gpa, prompt, 1, null, .{});
            defer gpa.free(got);
            try testing.expectEqual(prompt.len, prefill.Sink.rows_out - rows);
            try testing.expectEqual(@as(usize, 1), got.len);
            try expectStepwiseHead(gpa, &model, &mtp, prompt, got[0]);
        }
    }
}

test "MTP over reused prompts: the cache matches a fresh head after extends and restores" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var mtp: TinyMtp = undefined;
    try mtp.init(gpa, &model);
    defer mtp.deinit(gpa);

    const pool = try model_zig.Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    mtp.head.setPool(pool); // as gen and serve run it
    var s = try Session.init(gpa, &model, pool);
    defer s.deinit();
    s.st.prefill_chunk = 5; // 4 head entries a chunk: attention's batched path
    s.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = 3 };
    var plain = try Session.init(gpa, &model, null);
    defer plain.deinit();

    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    try prompt.appendSlice(gpa, &.{ 11, 22, 33, 44, 55, 66, 77 });
    var reuse: usize = 0;
    // 0: fresh; 1: extends the history (reply included); 2: repeats prompt 1 with another
    // rendering of the reply (snapshot restore); 3: traced, so stepped and not speculated;
    // 4: max_tokens 1; 5 extends it
    var trace: model_zig.Trace = .{};
    for (0..6) |turn| {
        const max_tokens: usize = if (turn == 4) 1 else 9;
        s.st.trace = if (turn == 3) &trace else null;
        const got = try s.generate(gpa, prompt.items, max_tokens, null, .{});
        defer gpa.free(got);
        const want = try plain.generate(gpa, prompt.items, max_tokens, null, .{});
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, got);
        try testing.expect(got.len >= @min(max_tokens, 2)); // a reply consumed, so restores cut back
        try testing.expectEqual(reuse, s.reused_tokens);
        try testing.expectEqual(@as(usize, 0), mtp.drafter.base);
        try expectStepwiseHead(gpa, &model, &mtp, s.history.items, got[got.len - 1]);
        if (turn == 1) {
            reuse = prompt.items.len;
            try prompt.appendSlice(gpa, &.{ 5, 6, 8 }); // not the reply: the snapshot's prefix
        } else {
            reuse = s.history.items.len;
            try prompt.resize(gpa, s.history.items.len);
            @memcpy(prompt.items, s.history.items);
            try prompt.appendSlice(gpa, &.{ got[got.len - 1], 99, 7 });
        }
    }
}

/// `mtp`'s cache and its next 4 drafts equal those of a fresh head fed `consumed` one
/// main-model step at a time; `pending` is the sample not yet consumed.
fn expectStepwiseHead(gpa: std.mem.Allocator, model: *const model_zig.Model, mtp: *TinyMtp, consumed: []const u32, pending: u32) !void {
    var fresh: TinyMtp = undefined;
    try fresh.init(gpa, model);
    defer fresh.deinit(gpa);
    var st = try model_zig.State.init(gpa, model);
    defer st.deinit();
    const ref = fresh.drafter.drafter();
    ref.prompt.?(ref.ctx, &.{}, false);
    for (consumed) |t| {
        _ = try model.step(&st, t, false);
        ref.accept.?(ref.ctx, &.{t}, st.streams);
    }
    try testing.expectEqual(consumed.len - 1, fresh.head.state.pos);
    try testing.expectEqual(fresh.head.state.pos, mtp.head.state.pos);
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.appendSlice(gpa, consumed);
    try history.append(gpa, pending);
    var want: [4]u32 = undefined;
    var have: [4]u32 = undefined;
    const d = mtp.drafter.drafter();
    try testing.expectEqual(@as(usize, 4), ref.propose(ref.ctx, history.items, &want));
    try testing.expectEqual(@as(usize, 4), d.propose(d.ctx, history.items, &have));
    try testing.expectEqualSlices(u32, &want, &have);
    for (fresh.head.state.logits, mtp.head.state.logits) |x, y| try testing.expectApproxEqAbs(x, y, 1e-3);
}

test "a prefill cut off by a departed client resumes on the retry" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88, 99, 100 };
    var mtp: TinyMtp = undefined;
    try mtp.init(gpa, &model);
    defer mtp.deinit(gpa);

    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    s.st.prefill_chunk = 3;
    s.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = 2 };
    const Gone = struct {
        fn f(_: *anyopaque) anyerror!void {
            return error.ClientDisconnected;
        }
    };
    var dummy: u8 = 0;
    s.st.chunk_hook = .{ .ctx = &dummy, .f = Gone.f };
    try testing.expectError(error.ClientDisconnected, s.generate(gpa, &prompt, 4, null, .{}));
    try testing.expectEqual(@as(usize, 3), s.history.items.len); // the first chunk stayed
    s.st.chunk_hook = null;

    const got = try s.generate(gpa, &prompt, 4, null, .{});
    defer gpa.free(got);
    try testing.expectEqual(@as(usize, 3), s.reused_tokens);
    var fresh = try Session.init(gpa, &model, null);
    defer fresh.deinit();
    const want = try fresh.generate(gpa, &prompt, 4, null, .{});
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, got);
    // the head took the kept chunk before the hook failed, so the retry extended it
    try testing.expectEqual(@as(usize, 0), mtp.drafter.base);
    try expectStepwiseHead(gpa, &model, &mtp, s.history.items, got[got.len - 1]);
}

test "a cut-off prefill with an image still ahead resumes on the retry" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const H = model.cfg.hidden_size;
    const prompt = [_]u32{ 11, 22, 33, 44, 7, 7, 55, 66 }; // the image at 4, past the first chunk
    const emb = try gpa.alloc(f32, 2 * H);
    defer gpa.free(emb);
    for (emb, 0..) |*e, i| e.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    const img = [_]Image{.{ .start = 4, .h = 1, .w = 2, .emb = emb, .hash = 1 }};

    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    s.st.prefill_chunk = 3;
    const Gone = struct {
        fn f(_: *anyopaque) anyerror!void {
            return error.ClientDisconnected;
        }
    };
    var dummy: u8 = 0;
    s.st.chunk_hook = .{ .ctx = &dummy, .f = Gone.f };
    s.images = &img;
    try testing.expectError(error.ClientDisconnected, s.generate(gpa, &prompt, 3, null, .{}));
    try testing.expectEqual(@as(usize, 3), s.history.items.len);
    s.st.chunk_hook = null;

    s.images = &img;
    const got = try s.generate(gpa, &prompt, 3, null, .{});
    defer gpa.free(got);
    try testing.expectEqual(@as(usize, 3), s.reused_tokens);
    var fresh = try Session.init(gpa, &model, null);
    defer fresh.deinit();
    fresh.images = &img;
    const want = try fresh.generate(gpa, &prompt, 3, null, .{});
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, got);
}

test "a long prompt's state comes back from disk in a fresh session" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir);

    var prompt: [1102]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % 320);
    const head = prompt[0..1100];

    var a = try Session.init(gpa, &model, null);
    defer a.deinit();
    a.disk = .{ .io = testing.io, .dir = dir, .variant = 42 };
    gpa.free(try a.generate(gpa, head, 2, null, .{}));

    var b = try Session.init(gpa, &model, null);
    defer b.deinit();
    b.disk = .{ .io = testing.io, .dir = dir, .variant = 42 };
    const got = try b.generate(gpa, &prompt, 4, null, .{});
    defer gpa.free(got);
    try testing.expectEqual(@as(u64, 1), b.disk_loads);
    try testing.expectEqual(@as(usize, 1100), b.reused_tokens);

    var fresh = try Session.init(gpa, &model, null);
    defer fresh.deinit();
    const want = try fresh.generate(gpa, &prompt, 4, null, .{});
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, got);

    // with MTP: the loaded prefix has no streams, so the head starts at its end
    var mtp: TinyMtp = undefined;
    try mtp.init(gpa, &model);
    defer mtp.deinit(gpa);
    var m = try Session.init(gpa, &model, null);
    defer m.deinit();
    m.disk = .{ .io = testing.io, .dir = dir, .variant = 42 };
    m.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = 3 };
    const got_mtp = try m.generate(gpa, &prompt, 4, null, .{});
    defer gpa.free(got_mtp);
    try testing.expectEqualSlices(u32, want, got_mtp);
    try testing.expectEqual(@as(usize, 1100), mtp.drafter.base);
    try testing.expectEqual(m.history.items.len - 1 - 1100, mtp.head.state.pos);

    // other weights (another variant) never load it
    var c = try Session.init(gpa, &model, null);
    defer c.deinit();
    c.disk = .{ .io = testing.io, .dir = dir, .variant = 7 };
    gpa.free(try c.generate(gpa, &prompt, 1, null, .{}));
    try testing.expectEqual(@as(u64, 0), c.disk_loads);
}

test "images: the same image reuses the state, a different one with the same tokens does not" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const H = model.cfg.hidden_size;
    // a 1 x 2 image (two pad tokens at indices 2 and 3) between text tokens
    const prompt = [_]u32{ 11, 22, 7, 7, 33 };
    const emb_a = try gpa.alloc(f32, 2 * H);
    defer gpa.free(emb_a);
    const emb_b = try gpa.alloc(f32, 2 * H);
    defer gpa.free(emb_b);
    for (emb_a, 0..) |*e, i| e.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    for (emb_b, 0..) |*e, i| e.* = @cos(@as(f32, @floatFromInt(i)) * 0.91);
    const img_a = [_]Image{.{ .start = 2, .h = 1, .w = 2, .emb = emb_a, .hash = 1 }};
    const img_b = [_]Image{.{ .start = 2, .h = 1, .w = 2, .emb = emb_b, .hash = 2 }};

    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    s.images = &img_a;
    const a = try s.generate(gpa, &prompt, 3, null, .{});
    defer gpa.free(a);
    var longer: [prompt.len + 3 + 1]u32 = undefined;
    @memcpy(longer[0..prompt.len], &prompt);
    @memcpy(longer[prompt.len..][0..3], a);
    longer[longer.len - 1] = 44;
    // same image: the state carries on
    s.images = &img_a;
    const a2 = try s.generate(gpa, &longer, 2, null, .{});
    defer gpa.free(a2);
    try testing.expect(s.reused_tokens > 0);
    // a different image with the same tokens: no reuse, and the answer of a fresh session
    s.images = &img_b;
    const b = try s.generate(gpa, &longer, 2, null, .{});
    defer gpa.free(b);
    try testing.expectEqual(@as(usize, 0), s.reused_tokens);
    var fresh = try Session.init(gpa, &model, null);
    defer fresh.deinit();
    fresh.images = &img_b;
    const want = try fresh.generate(gpa, &longer, 2, null, .{});
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, b);
    // and the image matters at all: without it the logits differ
    var st_img = try model_zig.State.init(gpa, &model);
    defer st_img.deinit();
    var st_txt = try model_zig.State.init(gpa, &model);
    defer st_txt.deinit();
    try st_img.addImage(2, 1, 2, emb_a);
    var la: []const f32 = &.{};
    var lt: []const f32 = &.{};
    for (prompt) |t| {
        la = (try model.step(&st_img, t, true)).?;
        lt = (try model.step(&st_txt, t, true)).?;
    }
    var differ = false;
    for (la, lt) |x, y| differ = differ or @abs(x - y) > 1e-4;
    try testing.expect(differ);
}

test "images: a prefix entry filed before the image does not lend it to the next prompt" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const H = model.cfg.hidden_size;
    const emb = try gpa.alloc(f32, 2 * H);
    defer gpa.free(emb);
    for (emb, 0..) |*e, i| e.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    // mark at 4 (every 4, min_len 4); A's image at 6 sits past it
    const img = [_]Image{.{ .start = 6, .h = 1, .w = 2, .emb = emb, .hash = 1 }};
    const prompt_a = [_]u32{ 11, 22, 33, 44, 55, 66, 7, 7, 77, 88, 99 };
    // B: A's tokens up to the mark, then plain text running past the image's place
    const prompt_b = [_]u32{ 11, 22, 33, 44, 101, 102, 103, 104, 105, 106, 107 };

    var cache = PrefixCache.init(gpa, std.math.maxInt(usize));
    defer cache.deinit();
    cache.min_len = 4;
    cache.every = 4;
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    s.prefixes = &cache;
    s.images = &img;
    const a = try s.generate(gpa, &prompt_a, 2, null, .{});
    defer gpa.free(a);
    try testing.expect(cache.match(&prompt_b, &.{}).?.len >= 4);
    try testing.expect(cache.match(&prompt_b, &.{}).?.len < 6);

    s.images = &.{};
    const got = try s.generate(gpa, &prompt_b, 10, null, .{});
    defer gpa.free(got);
    try testing.expectEqual(@as(usize, 4), s.reused_tokens);
    try testing.expectEqual(@as(?prefix_cache.Source, .shared), s.reuse_src);
    const got_logits = try gpa.dupe(f32, s.st.logits);
    defer gpa.free(got_logits);

    var fresh = try Session.init(gpa, &model, null);
    defer fresh.deinit();
    const want = try fresh.generate(gpa, &prompt_b, 10, null, .{});
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, got);
    try testing.expectEqualSlices(f32, fresh.st.logits, got_logits);
}

test "session ngram proposals match a fresh search across history reuse and replacement" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var session = try Session.init(gpa, &model, null);
    defer session.deinit();
    session.lookup = try spec.Lookup.init(gpa, 4, .{});

    const Check = struct {
        fn proposal(ctx: *anyopaque, history: []const u32, out: []u32) usize {
            const lookup: *spec.Lookup = @ptrCast(@alignCast(ctx));
            const drafter = lookup.specOptions().drafter;
            const count = drafter.propose(drafter.ctx, history, out);
            var expected: [4]u32 = undefined;
            const limit = @min(out.len, lookup.depth.suggest());
            const expected_count = @import("spec_ngram.zig").bruteForce(history, expected[0..limit], .{});
            testing.expectEqualSlices(u32, history, lookup.index.tokens.items) catch unreachable;
            testing.expectEqualSlices(u32, expected[0..expected_count], out[0..count]) catch unreachable;
            return count;
        }

        fn run(s: *Session, prompt: []const u32, reused: usize) !void {
            const got = try s.generate(s.gpa, prompt, 12, null, .{});
            defer s.gpa.free(got);
            try testing.expectEqual(reused, s.reused_tokens);
            var out: [4]u32 = undefined;
            _ = proposal(&s.lookup.?, s.history.items, &out);
        }
    };

    var options = session.lookup.?.specOptions();
    options.drafter.propose = Check.proposal;
    session.speculative = options;

    const prompt: [60]u32 = @splat(120);
    try Check.run(&session, &prompt, 0);
    try testing.expect(session.spec_stats.drafted > session.spec_stats.accepted);
    const reused = session.history.items.len;
    const extended = try std.mem.concat(gpa, u32, &.{ session.history.items, &.{ 11, 22, 33, 11, 22 } });
    defer gpa.free(extended);
    try Check.run(&session, extended, reused);
    try testing.expect(session.history.items.len > extended.len);

    const replacement = try std.mem.concat(gpa, u32, &.{ extended, &.{ 33, 11, 22, 33, 11, 22 } });
    defer gpa.free(replacement);
    try testing.expect(!Session.extends(session.history.items, replacement));
    try Check.run(&session, replacement, extended.len);
    try Check.run(&session, &.{ 44, 55, 44, 55, 44, 55 }, 0);
}

test {
    _ = @import("constrained_test.zig");
    _ = @import("think_budget.zig");
    _ = @import("think_budget_test.zig");
}

test "walkTree: one sample a position, from the target at temperature > 0" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();
    const V = model.cfg.vocab_size;
    // root row: 101 and 103 likely; after either, its branch's next draft certain
    const nodes = [_]u32{ 100, 101, 102, 100, 103, 104 };
    const lg = try gpa.alloc(f32, nodes.len * V);
    defer gpa.free(lg);
    @memset(lg, 0);
    for ([_]usize{ 0, 3 }) |r| { // ~45% each: walking each branch alone gives the second ~25%
        lg[r * V + 101] = 7.3;
        lg[r * V + 103] = 7.2;
    }
    lg[1 * V + 102] = 60;
    lg[4 * V + 104] = 60;
    const p: sampler.SampleParams = .{ .temperature = 1, .top_p = 1 };
    var seen: [3]f64 = @splat(0);
    const trials = 4000;
    for (0..trials) |_| {
        const t = try s.walkTree(gpa, p, null, &nodes, 3, lg, null);
        const i: usize = if (t.w.accepted == 0) 2 else @intFromBool(t.b);
        if (t.w.accepted > 0) try testing.expectEqual(2, t.w.accepted); // the sure draft too
        seen[i] += 1;
    }
    const z = @exp(7.3) + @exp(7.2) + @as(f64, @floatFromInt(V - 2));
    try testing.expectApproxEqAbs(@exp(7.3) / z, seen[0] / trials, 0.03);
    try testing.expectApproxEqAbs(@exp(7.2) / z, seen[1] / trials, 0.03);
}
