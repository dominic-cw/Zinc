//! One reply from the engine: render the conversation, put back the best saved state, prefill
//! what is new, stream the reply (thinking and text apart) until done or stopped.
const std = @import("std");
const engine = @import("../../engine/model.zig");
const Snapshot = @import("../../engine/snapshot.zig").Snapshot;
const Image = @import("../../engine/session.zig").Image;
const bpe = @import("../../tok/bpe.zig");
const chat = @import("../../tok/chat.zig");
const sampler = @import("../../tok/sampler.zig");
const sd = @import("../../tok/stream_decoder.zig");
const Convo = @import("convo.zig").Convo;
const text = @import("text.zig");
const shutdown = @import("../../sys/shutdown.zig");
const think_level = @import("../../tok/think_level.zig");
const think_budget = @import("../../engine/think_budget.zig");
const repeat_guard = @import("../../tok/repeat_guard.zig");

/// Where the reply goes as it arrives.
pub const Sink = struct {
    ctx: *anyopaque,
    thinking: *const fn (*anyopaque, []const u8) anyerror!void,
    text: *const fn (*anyopaque, []const u8) anyerror!void,
    /// true: stop at this token (Ctrl+C)
    stop: *const fn (*anyopaque) bool,
    /// true once when "answer now" is pressed (Ctrl+A, or /now typed during the reply):
    /// close the thinking at the next token (the thinking budget's bridge).
    answer_now: ?*const fn (*anyopaque) bool = null,
    /// prompt tokens read so far, of the total
    progress: ?*const fn (*anyopaque, usize, usize) void = null,
    /// a tool call started (remote `tool_start`): display shows it in the live line.
    tool_start: ?*const fn (*anyopaque, []const u8) anyerror!void = null,
    /// a finished remote tool call (`tool_end`): display prints the one-line summary
    /// and keeps the full text for Ctrl+O. A local reply has no tools to run, so its
    /// <tool_call> text goes through `text` only (never here, never ok/0ms).
    tool: ?*const fn (*anyopaque, []const u8, []const u8, []const u8, bool, i64) anyerror!void = null,
    /// a remote call needs approval: the answer (allow/deny/always) is POSTed back.
    approve: ?*const fn (*anyopaque, []const u8, []const u8, []const u8) anyerror![]const u8 = null,
};

pub const Stats = struct {
    prompt: usize = 0,
    reused: usize = 0,
    tokens: usize = 0,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    context: usize = 0,
    limit: usize = 0,
    interrupted: bool = false,
    /// the server's tool loop stopped: its next step did not fit the context
    context_full: bool = false,
    truncated: bool = false,
    ttft_ns: u64 = 0, // request in to first token (0: unknown)
    drafted: u64 = 0, // MTP / lookup drafts proposed and accepted this reply
    accepted: u64 = 0,
    /// thinking tokens, and whether the budget ended the thinking
    thought: usize = 0,
    think_cut: bool = false,
    /// "answer now" closed the thinking
    answered_now: bool = false,
    /// the answer budget in force (0: unknown)
    max: usize = 0,

    pub fn tokPerS(s: Stats) f64 {
        if (s.tokens < 2 or s.decode_ns == 0) return 0;
        return @as(f64, @floatFromInt(s.tokens - 1)) * 1e9 / @as(f64, @floatFromInt(s.decode_ns));
    }
};

pub const Reply = struct {
    text: []u8,
    reasoning: []u8,
    stats: Stats,

    pub fn deinit(r: *Reply, gpa: std.mem.Allocator) void {
        gpa.free(r.text);
        gpa.free(r.reasoning);
    }
};

/// A saved state at the end of an earlier prompt: /retry and /undo come back to it.
const Mark = struct {
    snap: Snapshot,
    tokens: []u32,
    hashes: []u64,

    fn deinit(m: *Mark, gpa: std.mem.Allocator) void {
        m.snap.deinit();
        gpa.free(m.tokens);
        gpa.free(m.hashes);
    }
};

/// An encoded image, kept so later turns do not run the vision encoder again.
const Enc = struct { h: usize, w: usize, emb: []f32 };

pub const Engine = struct {
    gpa: std.mem.Allocator,
    session: *engine.Session,
    tok: *const bpe.Tokenizer,
    vision: ?*const engine.vision.Vision = null,
    pool: ?*engine.Pool = null,
    params: sampler.SampleParams = .{},
    /// the answer budget (/max); 0: answerCap's default
    max_tokens: usize = 0,
    seed: ?u64 = null,
    ascii_only: bool = false,
    /// saved states kept (ZINC_CHAT_MARKS, default 3)
    keep: usize = 3,
    marks: std.ArrayList(Mark) = .empty,
    encoded: std.AutoHashMapUnmanaged(u64, Enc) = .empty,
    last: Stats = .{},
    /// the last reply, if cut: its prompt and tokens, for `cont`
    last_ids: std.ArrayList(u32) = .empty,
    last_images: []const Image = &.{},
    last_thinking: bool = false,
    /// the thinking cap of that reply and what it had used (0: none)
    last_cap: usize = 0,
    last_thought: usize = 0,

    pub fn deinit(e: *Engine) void {
        e.last_ids.deinit(e.gpa);
        e.gpa.free(e.last_images);
        e.dropMarks();
        e.marks.deinit(e.gpa);
        var it = e.encoded.valueIterator();
        while (it.next()) |v| e.gpa.free(v.emb);
        e.encoded.deinit(e.gpa);
    }

    pub fn dropMarks(e: *Engine) void {
        for (e.marks.items) |*m| m.deinit(e.gpa);
        e.marks.clearRetainingCapacity();
    }

    pub fn limit(e: *const Engine) usize {
        return e.session.max_context;
    }

    pub fn hasVision(e: *const Engine) bool {
        return e.vision != null;
    }

    /// Bytes the saved states copy (recurrent state; KV pages are shared).
    pub fn markBytes(e: *const Engine) usize {
        var n: usize = 0;
        for (e.marks.items) |m| n += m.snap.copy_bytes;
        return n;
    }

    pub fn reply(e: *Engine, convo: *const Convo, sink: Sink) !Reply {
        var arena_state = std.heap.ArenaAllocator.init(e.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        engine.ttft.begin();
        const t_tok = engine.ttft.now();
        const body = try convo.toJson(arena);
        const p = try chat.encode(arena, .openai, body, .{ .ascii_only = e.ascii_only, .stable_effort = true });
        var ids = try e.tok.encodeSegments(arena, p.segments);
        engine.ttft.add(.tokenize, t_tok);
        const images = try e.expandImages(arena, &ids, p.images);
        const last = convo.last();
        const cap = if (p.effort == .off) null else think_level.budget(convo.think, if (last) |m| m.content else "");
        // Per-turn params in a local copy: mode defaults fill only fields never given
        // (given bits set by /temp etc.), so client values survive and never leak.
        const params = sampler.effectiveOver(e.params, sampler.modelDefaults(p.effort != .off, false));
        return e.run(arena, ids, images, cap, p.effort != .off, sink, params);
    }

    /// Carry on with the last reply from where it was cut (its tokens are in the state).
    pub fn cont(e: *Engine, sink: Sink) !Reply {
        if (e.last_ids.items.len == 0) return error.NothingToContinue;
        var arena_state = std.heap.ArenaAllocator.init(e.gpa);
        defer arena_state.deinit();
        const ids = try arena_state.allocator().dupe(u32, e.last_ids.items);
        const imgs = try arena_state.allocator().dupe(Image, e.last_images);
        return e.run(arena_state.allocator(), ids, imgs, contCap(e.last_thinking, e.last_cap, e.last_thought), e.last_thinking, sink, sampler.effectiveOver(e.params, sampler.modelDefaults(e.last_thinking, false)));
    }

    /// A reply cut while still thinking goes on with what is left of its thinking cap (a
    /// little at least), so 'continue' cannot think for minutes more. Null: not thinking.
    pub fn contCap(thinking: bool, cap: usize, thought: usize) ?usize {
        if (!thinking or cap == 0) return null;
        return @max(cap -| thought, 256);
    }

    /// The answer budget: /max, else 128K (Qwen advises 32K; the thinking has its own cap) within
    /// the context.
    pub fn answerCap(e: *const Engine, used: usize) usize {
        const left = e.session.max_context -| used;
        if (e.max_tokens > 0) return @min(e.max_tokens, left);
        return @min(left, 131072);
    }

    fn run(e: *Engine, arena: std.mem.Allocator, ids: []u32, images: []const Image, cap: ?usize, thinking: bool, sink: Sink, params: sampler.SampleParams) !Reply {
        const s = e.session;
        if (ids.len >= s.max_context) return error.ContextTooLong;
        try e.rewind(ids);
        s.images = images;
        if (e.seed) |seed| s.prng = .init(seed);

        var g: Gen = .{ .e = e, .sink = sink, .dec = sd.StreamDecoder.initWithThinking(e.gpa, thinking), .thinking = thinking };
        defer g.dec.deinit();
        defer g.buf.deinit(e.gpa);
        defer g.ids.deinit(e.gpa);
        errdefer g.out.deinit(e.gpa);
        errdefer g.think.deinit(e.gpa);
        var usage: engine.Session.GenerationUsage = .{};
        const spec0 = s.spec_stats;
        s.generation_usage = &usage;
        defer s.generation_usage = null;
        const im_end = e.tok.special_to_id.get("<|im_end|>");
        // the thinking budget: past it a bridge and </think>; the answer has its own
        const answer = e.answerCap(ids.len + (cap orelse 0));
        var budget = if (cap) |c| try think_budget.init(arena, e.tok, c, answer) else null;
        if (budget) |*b| {
            b.answer_now = &g.asked;
            s.think = b;
        }
        defer s.think = null;
        const max = if (budget) |b| b.limit + b.bridge.len + 1 + answer else answer;
        // SIGINT / SIGTERM stop the reply too (a prefill between chunks)
        const was = shutdown.active();
        shutdown.install() catch {};
        defer if (!was) shutdown.uninstall();
        if (sink.progress) |f| f(sink.ctx, 0, ids.len);
        g.total = ids.len;
        s.st.chunk_hook = .{ .ctx = &g, .f = Gen.onChunk };
        defer s.st.chunk_hook = null;
        // harness turn (zn chat): the repeat guard may end a looping reply
        s.guard_repeat = true;
        s.guard_skip = repeat_guard.toolSpan(e.tok); // a tool call's body is never cut
        defer s.guard_repeat = false;
        const n = s.generateStream(arena, ids, max, im_end, params, &g, Gen.onToken) catch |err|
            if (err == error.ClientDisconnected and g.stopped) 0 else return err; // Ctrl+C in the prefill
        try g.dec.flush(&g, Gen.onEvent);
        e.takeMark();
        const cut = s.truncated and !g.stopped;
        e.keepLast(if (cut) ids else &.{}, g.ids.items, images, g.thinking);
        e.last_cap = cap orelse 0;
        e.last_thought = if (budget) |b| b.thought else 0;
        e.last = .{
            .prompt = ids.len,
            .reused = s.reused_tokens,
            .tokens = n,
            .prefill_ns = usage.prompt_ns,
            .decode_ns = usage.decodeNs(),
            .context = ids.len + n,
            .limit = s.max_context,
            .interrupted = g.stopped,
            .ttft_ns = usage.ttftNs() orelse 0,
            .drafted = s.spec_stats.drafted -| spec0.drafted,
            .accepted = s.spec_stats.accepted -| spec0.accepted,
            .truncated = cut,
            .thought = if (budget) |b| b.thought else 0,
            .think_cut = if (budget) |b| b.cut else false,
            .answered_now = if (budget) |b| b.asked else false,
            .max = answer,
        };
        g.out.shrinkRetainingCapacity(text.completePrefix(g.out.items).len);
        g.think.shrinkRetainingCapacity(text.completePrefix(g.think.items).len);
        if (s.looping) try g.out.appendSlice(e.gpa, repeat_guard.loop_note);
        return .{ .text = try g.out.toOwnedSlice(e.gpa), .reasoning = try g.think.toOwnedSlice(e.gpa), .stats = e.last };
    }

    /// A cut reply's prompt and tokens, for `cont` (empty `ids`: nothing to continue).
    /// `images` may alias `last_images` (a generation step passes its own): copy first.
    pub fn keepLast(e: *Engine, ids: []const u32, out: []const u32, images: []const Image, thinking: bool) void {
        var saved: []Image = &.{};
        if (images.len > 0) saved = e.gpa.dupe(Image, images) catch &.{};
        e.last_ids.clearRetainingCapacity();
        e.gpa.free(e.last_images);
        e.last_images = &.{};
        if (ids.len == 0) {
            e.gpa.free(saved);
            return;
        }
        e.last_ids.appendSlice(e.gpa, ids) catch {
            e.gpa.free(saved);
            return;
        };
        e.last_ids.appendSlice(e.gpa, out) catch {
            e.last_ids.clearRetainingCapacity();
            e.gpa.free(saved);
            return;
        };
        e.last_images = saved;
        e.last_thinking = thinking;
    }

    const Gen = struct {
        e: *Engine,
        sink: Sink,
        dec: sd.StreamDecoder,
        out: std.ArrayList(u8) = .empty,
        think: std.ArrayList(u8) = .empty,
        buf: std.ArrayList(u8) = .empty,
        stopped: bool = false,
        /// "answer now" was pressed: the budget closes the thinking at the next token
        asked: std.atomic.Value(bool) = .init(false),
        total: usize = 0,
        ids: std.ArrayList(u32) = .empty,
        /// still inside <think>
        thinking: bool,

        /// After each prefill chunk: progress, and with more to read Ctrl+C stops (the
        /// chunks done are kept).
        fn onChunk(ctx: *anyopaque) anyerror!void {
            const g: *Gen = @ptrCast(@alignCast(ctx));
            const pos = g.e.session.st.pos;
            if (g.sink.progress) |f| f(g.sink.ctx, pos, g.total);
            if (pos < g.total and (shutdown.requested() or g.sink.stop(g.sink.ctx))) {
                g.stopped = true;
                return error.ClientDisconnected;
            }
        }

        fn onToken(g: *Gen, id: u32) !void {
            g.e.session.st.chunk_hook = null; // the prefill is over
            if (g.sink.answer_now) |f| if (f(g.sink.ctx)) g.asked.store(true, .release);
            if (shutdown.requested() or g.sink.stop(g.sink.ctx)) {
                g.stopped = true;
                return error.StopSequence; // a normal end: the reply so far stays
            }
            try g.ids.append(g.e.gpa, id);
            if (g.e.tok.special_to_id.get("</think>") == id) g.thinking = false;
            g.buf.clearRetainingCapacity();
            try g.e.tok.appendDecodedTokenMarked(g.e.gpa, &g.buf, id);
            try g.dec.feed(g.buf.items, g, onEvent);
        }

        fn onEvent(g: *Gen, ev: sd.Event) !void {
            switch (ev.kind) {
                .thinking => {
                    try g.think.appendSlice(g.e.gpa, ev.data);
                    try g.sink.thinking(g.sink.ctx, ev.data);
                },
                .tool_call => { // local chat runs no tools: text as written, no ok/0ms line
                    try g.out.appendSlice(g.e.gpa, ev.data);
                    try g.sink.text(g.sink.ctx, ev.data);
                },
                .text => {
                    try g.out.appendSlice(g.e.gpa, ev.data);
                    try g.sink.text(g.sink.ctx, ev.data);
                },
                .stop => {},
            }
        }
    };

    /// Each <|image_pad|> becomes the image's patch grid; images encode once per conversation.
    pub fn expandImages(e: *Engine, arena: std.mem.Allocator, ids: *[]u32, b64s: []const []const u8) ![]Image {
        if (b64s.len == 0) return &.{};
        const v = e.vision orelse return error.NoVision;
        const pad = e.tok.special_to_id.get("<|image_pad|>") orelse return error.NoVision;
        var out: std.ArrayList(u32) = .empty;
        var imgs: std.ArrayList(Image) = .empty;
        var k: usize = 0;
        for (ids.*) |t| {
            if (t != pad or k >= b64s.len) {
                try out.append(arena, t);
                continue;
            }
            const hash = std.hash.Wyhash.hash(0x1a6e, b64s[k]);
            const enc = e.encoded.get(hash) orelse blk: {
                const o = try engine.vision_input.prepare(e.gpa, v, e.pool, &.{pad}, pad, &.{b64s[k]});
                const got: Enc = .{ .h = o.images[0].h, .w = o.images[0].w, .emb = o.store[0] };
                e.gpa.free(o.store);
                e.gpa.free(o.images);
                e.gpa.free(o.ids);
                errdefer e.gpa.free(got.emb);
                try e.encoded.put(e.gpa, hash, got);
                break :blk got;
            };
            try imgs.append(arena, .{ .start = out.items.len, .h = enc.h, .w = enc.w, .emb = enc.emb, .hash = hash });
            try out.appendNTimes(arena, pad, enc.h * enc.w);
            k += 1;
        }
        if (k != b64s.len) return error.InvalidImage;
        ids.* = out.items;
        return imgs.items;
    }

    fn extends(prefix: []const u32, prompt: []const u32) bool {
        return prefix.len > 0 and prefix.len < prompt.len and std.mem.eql(u32, prefix, prompt[0..prefix.len]);
    }

    /// Unless the session's state already leads into `ids`, put back the longest saved
    /// state that does; the session then prefills only the rest.
    pub fn rewind(e: *Engine, ids: []const u32) !void {
        const s = e.session;
        if (extends(s.history.items, ids)) return;
        var best: ?*Mark = null;
        for (e.marks.items) |*m| {
            if (extends(m.tokens, ids) and (best == null or m.tokens.len > best.?.tokens.len)) best = m;
        }
        const m = best orelse return;
        try m.snap.restore(&s.st);
        s.history.clearRetainingCapacity();
        try s.history.appendSlice(s.gpa, m.tokens);
        s.img_hashes.clearRetainingCapacity();
        try s.img_hashes.appendSlice(s.gpa, m.hashes);
    }

    /// Keep the session's end-of-prompt snapshot as a mark (the session makes a new one).
    pub fn takeMark(e: *Engine) void {
        const s = e.session;
        if (e.keep == 0) return;
        const sn = s.snap orelse return;
        const tokens = e.gpa.dupe(u32, s.snap_tokens.items) catch return;
        const hashes = e.gpa.dupe(u64, s.img_hashes.items[0..@min(sn.spans_len, s.img_hashes.items.len)]) catch {
            e.gpa.free(tokens);
            return;
        };
        var m: Mark = .{ .snap = sn, .tokens = tokens, .hashes = hashes };
        s.snap = null;
        s.snap_tokens.clearRetainingCapacity();
        for (e.marks.items, 0..) |*old, i| if (std.mem.eql(u32, old.tokens, tokens)) {
            old.deinit(e.gpa);
            _ = e.marks.orderedRemove(i);
            break;
        };
        if (e.marks.items.len >= e.keep) {
            e.marks.items[0].deinit(e.gpa);
            _ = e.marks.orderedRemove(0);
        }
        e.marks.append(e.gpa, m) catch m.deinit(e.gpa);
    }
};

test "per-turn params: /presence kept, mode defaults do not overwrite or leak" {
    const e: sampler.SampleParams = .{ .presence_penalty = 0.25, .given = sampler.SampleParams.given_presence };
    const off = sampler.effectiveOver(e, sampler.modelDefaults(false, false));
    try std.testing.expectEqual(@as(f32, 0.25), off.presence_penalty);
    try std.testing.expectEqual(@as(f32, 0.7), off.temperature);
    try std.testing.expectEqual(@as(f32, 0.25), e.presence_penalty);
    try std.testing.expectEqual(@as(f32, 0), e.temperature);
    const on = sampler.effectiveOver(e, sampler.modelDefaults(true, false));
    try std.testing.expectEqual(@as(f32, 1.0), on.temperature);
    try std.testing.expectEqual(@as(f32, 0.25), on.presence_penalty);
}
