//! The agent loop (docs/29): generate; run the built-in calls; append the results in the
//! chat template's tool format; generate again, up to a step limit. Each step's prompt is
//! the last prompt + its reply + the tool turns, token for token, so the session's history
//! is a prefix and nothing is prefilled twice. Calls to the client's own tools end the
//! turn and go back to it.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const bpe = @import("../tok/bpe.zig");
const tool_call = @import("../server/tool_call.zig");
const tool = @import("tool.zig");
const approvals = @import("approvals.zig");
const settings = @import("settings.zig");
const prefetch = @import("prefetch.zig");
const repeat_guard = @import("../tok/repeat_guard.zig");
const Value = std.json.Value;

pub const Event = union(enum) {
    reasoning: []const u8,
    content: []const u8,
    /// A model reply of the turn starts (round k): its reasoning/content deltas follow.
    round_start: usize,
    /// Reply k ended (a tool batch may follow); the next round_start is k+1.
    round_end: usize,
    zinc: []const u8, // one `event: zinc` payload (JSON)
    /// A progress line while a call runs ("fetching example.com…"), with that call's
    /// id: the harness sink forwards it as a tool_progress record; /v1 sinks ignore it.
    zinc_progress: struct { id: []const u8, line: []const u8 },
    client_call: struct { name: []const u8, arguments: []const u8 },
    step: Step, // a built-in call ran (after its tool_end): for API-shaped results
    /// "Answer now": stop thinking/tool use at the next safe point and answer with what
    /// there is. The loop consumes it; sinks need not forward it.
    answer_now,
};

pub const Sink = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, ev: Event) anyerror!void,
    /// Runs while a call waits for approval: keep-alives, and an error when the client left.
    tick: ?*const fn (ctx: *anyopaque) anyerror!void = null,
    /// The server's "answer now" flag for this turn (null: no such button).
    answer_now: ?*const std.atomic.Value(bool) = null,
    /// The client sees tool_approval events (a stream): else calls that need one are denied.
    can_ask: bool = true,
    /// The user stopped the turn (on `ctx`): the generation ends at the next token, calls
    /// not run yet are cancelled, an approval wait ends, and nothing more is generated.
    stopped: ?*const fn (ctx: *anyopaque) bool = null,

    pub fn send(s: Sink, ev: Event) !void {
        return s.f(s.ctx, ev);
    }

    pub fn isStopped(s: Sink) bool {
        const f = s.stopped orelse return false;
        return f(s.ctx);
    }
};

/// Serialises a sink (and its JSON payloads) for parallel rounds: workers only emit
/// progress lines, the main thread everything else. The lock is atomic, not Io, so
/// a worker never needs an Io to hold it. One shared guard (the lock) plus a
/// per-call Prog (the call id a progress line belongs to).
const SinkGuard = struct {
    mu: std.atomic.Mutex = .unlocked,
    sink: Sink,

    fn lock(g: *SinkGuard) void {
        while (!g.mu.tryLock()) std.atomic.spinLoopHint();
    }
    fn send(g: *SinkGuard, ev: Event) anyerror!void {
        g.lock();
        defer g.mu.unlock();
        try g.sink.send(ev);
    }
};

const Prog = struct {
    g: *SinkGuard,
    id: []const u8,

    fn progress(ctx: *anyopaque, line: []const u8) void {
        const p: *Prog = @ptrCast(@alignCast(ctx));
        p.g.lock();
        defer p.g.mu.unlock();
        p.g.sink.send(.{ .zinc_progress = .{ .id = p.id, .line = line } }) catch {};
    }
};

/// tool_choice of one step: the request's (first step), auto, or none (the last).
pub const Choice = enum { request, auto, none };

pub const StepOut = struct {
    ids: []const u32, // the reply's tokens (no stop token)
    reasoning: usize = 0, // reply tokens generated before </think>
    calls: []const []const u8, // raw <tool_call> bodies
    truncated: bool = false,
    /// "Answer now" closed the thinking (the bridge went in): this reply already answers,
    /// so its calls (none can follow </think> in that reply) are not run.
    answered_now: bool = false,
    stop: ?[]const u8 = null, // the request stop string that ended the reply
    /// A call the decoder dropped this step ("truncated"/"in_thinking", stream_decoder);
    /// the harness loop feeds it back as a tool error instead of ending silently.
    dropped_call: []const u8 = "",
    reused: usize = 0, // prompt tokens the session already had
    prompt_ns: u64 = 0,
    work_ns: u64 = 0,
    ttft_ns: ?u64 = null,
};

/// One generation: stream reasoning/content to the sink, return the reply. Allocate from
/// `arena`.
pub const Generator = struct {
    ctx: *anyopaque,
    step: *const fn (ctx: *anyopaque, arena: std.mem.Allocator, prompt: []const u32, choice: Choice, sink: Sink) anyerror!StepOut,
};

/// The model side of streaming tool-result prefill (harness turns only): the
/// loop hands the driver the reply's tokens and the tool result's header, the
/// driver prefills every stable token the tool emits (see `Streamer`), and the
/// next generation reuses all of it. `begin` runs lazily, on the streamer's
/// worker thread, at the first emitted byte; `try_begin` refuses (no free
/// slot) instead of blocking the tool. `a` is scratch: copy what you keep.
pub const Prefiller = struct {
    ctx: *anyopaque,
    /// Fix the reply: history + header are prefilled (and rolled back on error).
    begin: *const fn (ctx: *anyopaque, a: std.mem.Allocator, history: []const u32, header: []const Seg) anyerror!void,
    try_begin: ?*const fn (ctx: *anyopaque, a: std.mem.Allocator, history: []const u32, header: []const Seg) anyerror!void = null,
    /// Prefill `ids` (a stable prefix of the emitted text, in order).
    feed: *const fn (ctx: *anyopaque, a: std.mem.Allocator, ids: []const u32) anyerror!void,
    /// The tool ended: prefill `trailer` (special segments) and keep the state.
    finish: *const fn (ctx: *anyopaque, a: std.mem.Allocator, trailer: []const Seg) anyerror!void,
    /// Let the scheduler slot go while the tool runs (scheduler mode only).
    release_for_tool: ?*const fn (ctx: *anyopaque) void = null,
    /// Undo the stream, back to where `begin` found it.
    rollback: *const fn (ctx: *anyopaque) void,

    pub fn beginNb(p: Prefiller, a: std.mem.Allocator, history: []const u32, header: []const Seg) anyerror!void {
        if (p.try_begin) |t| return t(p.ctx, a, history, header);
        return p.begin(p.ctx, a, history, header);
    }
};

pub const Env = struct {
    tok: *const bpe.Tokenizer,
    gen: Generator,
    reg: *const tool.Registry,
    tenv: *const tool.Env,
    mode: settings.Mode = .auto,
    max_steps: usize = 8,
    approval_timeout_ms: u64 = 10 * 60 * 1000,
    /// Zn's own chat/web-UI path: run a step's independent calls together (bounded).
    /// Off: /v1 turns keep their serial behaviour and event order untouched.
    parallel: bool = false,
    /// How many calls run at once in a parallel round; streamed prefill
    /// (serial path only) is in `prefill` below.
    parallel_max: usize = 4,
    /// Prefill tool results as they stream (null: one-shot, as before).
    prefill: ?Prefiller = null,
    /// Harness callers only (zn chat / agent loop): stop a doom-looping turn.
    /// A plain /v1 caller never gets its reply cut or altered for repetition.
    doom_guard: bool = false,
    /// Harness turn: an unknown/out-of-schema call is fed back as a tool error
    /// (counted + logged) instead of ending the turn as a client call. Set from
    /// turn_mode.features().harness; API turns keep routing to the client.
    harness: bool = false,
};

pub const Turn = struct {
    prompt: []const u32,
    /// The prompt ends inside <think> (else "<think></think>" was written for the model).
    thinking: bool,
    /// Every tool the prompt shows (client's and built-ins), OpenAI shape: types arguments.
    tools: ?Value = null,
    conversation: []const u8 = "",
    /// The user's last message (obvious look-ups fire the speculative search before
    /// generation starts); empty: only the thinking stream can fire it.
    user: []const u8 = "",
    /// AGENTS.md/CLAUDE.md project instructions rode in the prompt: untrusted
    /// (repo files), so the turn starts tainted (the injection gate).
    project_instructions: bool = false,
};

pub const Step = struct {
    id: []const u8,
    name: []const u8,
    args: Value,
    ok: bool,
    summary: []const u8,
    ms: u64,
    preview: []const u8,
    /// The whole result the model saw (for storing the turn; not in tool_end).
    text: []const u8 = "",
    sources: []const tool.Source = &.{},
    files: []const tool.FileOut = &.{},
    /// The model-written `description` arg (a label for the UI; "" when none was given).
    /// Also inside `args`; repeated here so tool_end and stored steps carry it directly.
    description: []const u8 = "",
    /// The reply round that made the call (0 = first generation).
    round: usize = 0,
};

/// One round's timings (docs/29), each phase summed over the round (the first step's
/// prefill and last step's next-token are 0). Accumulates into Outcome.round.
/// decode = parsing the reply's calls; execute = the built-ins ran; prefill = the
/// ENCODING of the tool results (the session's prompt processing of them is the next
/// step's prompt_ns, NOT counted here); next-token = the next step's ttft_ns (its
/// prefill + first token), measured inside the session, not wall time in the loop.
/// The step's own prompt_ns/work_ns are carried in gens[] for the reqlog totals.
pub const Round = struct {
    decode_ms: f64 = 0,
    execute_ms: f64 = 0,
    prefill_ms: f64 = 0,
    next_token_ms: f64 = 0,
    decode_ns: u64 = 0,
    execute_ns: u64 = 0,
    prefill_ns: u64 = 0,
    next_token_ns: u64 = 0,
};

/// A generation's figures: the reuse test checks `reused` covers all of the last history.
pub const Gen = struct { prompt: usize, reused: usize, produced: usize, reasoning: usize = 0, prompt_ns: u64 = 0, work_ns: u64 = 0, ttft_ns: ?u64 = null };

pub const Call = struct { name: []const u8, arguments: []const u8 };

/// What a turn cut short by the context says (the context_full event's message).
pub const context_full_text = "stopped: the next tool step does not fit the context (compact or start a new conversation)";

pub const Outcome = struct {
    arena: std.heap.ArenaAllocator,
    content: []const u8 = "",
    reasoning: []const u8 = "",
    /// Visible text per reply (index k = reply k, "" where none); the last is the final
    /// answer. `content` is their concatenation, as before.
    content_parts: []const []const u8 = &.{},
    /// Reasoning per reply, aligned with content_parts.
    reasoning_parts: []const []const u8 = &.{},
    steps: []const Step = &.{},
    gens: []const Gen = &.{},
    client_calls: []const Call = &.{},
    /// The last prompt + reply: the conversation's tokens so far.
    ids: []const u32 = &.{},
    /// The first prompt ended inside <think> (else after "<think></think>").
    thinking: bool = true,
    truncated: bool = false,
    /// The request stop string that ended the last reply.
    stop: ?[]const u8 = null,
    /// "Answer now" ended the thinking or the tool rounds: this reply is the answer.
    answered_now: bool = false,
    /// Untrusted content (web pages, files, MCP results) entered the context this turn.
    tainted: bool = false,
    /// The tool round's phase timings (see Round).
    round: Round = .{},
    /// Harness turn (turn_mode .harness): the warm run_code pool may serve this
    /// turn. Set by the caller (agent.chatTurn keys it on turn_mode.features);
    /// false: API turns stay faithful (one-shot runs only).
    harness_warm: bool = false,
    /// The turn stopped because its next step did not fit the context (finish "length").
    context_full: bool = false,
    /// `ids` past the first prompt hold tool turns (a stored reply's ids_span "steps").
    ids_steps: bool = false,
    /// `ids` leave out tokens the session processed (a call the last reply left open, or one
    /// the generator dropped): its state is no prefix of the next prompt (conv_turn primes).
    kv_ahead: bool = false,
    /// The user stopped the turn (Sink.stopped): what ran is kept, the rest cancelled.
    stopped: bool = false,
    /// The next source number ([n]), counted over the turn.
    next_source: usize = 1,
    /// The turn's sources: one number per page (n, title, url, domain, date).
    cites: tool.Cites = .{},
    /// URLs fetch_url may get after untrusted content without asking: the user's message's
    /// and this turn's web_search results' (exact match; never links from pages or MCP).
    allowed_urls: std.ArrayList([]const u8) = .empty,

    pub fn allowUrl(o: *Outcome, url: []const u8) !void {
        if (!o.urlAllowed(url)) try o.allowed_urls.append(o.arena.allocator(), try o.arena.allocator().dupe(u8, url));
    }

    pub fn urlAllowed(o: *const Outcome, url: []const u8) bool {
        for (o.allowed_urls.items) |u| if (std.mem.eql(u8, u, url)) return true;
        return false;
    }

    pub fn deinit(o: *Outcome) void {
        o.arena.deinit();
    }

    pub fn finish(o: *const Outcome) []const u8 {
        return if (o.client_calls.len > 0) "tool_calls" else if (o.truncated) "length" else "stop";
    }
};

/// Collects the text the generator streams, and passes it on. Reasoning also feeds
/// the speculative-search detector (prefetch.zig): one background search per turn.
const Tee = struct {
    a: std.mem.Allocator,
    out: Sink,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    content_parts: std.ArrayList(std.ArrayList(u8)) = .empty,
    reasoning_parts: std.ArrayList(std.ArrayList(u8)) = .empty,
    round: usize = 0,

    /// Detector state: the reasoning tail (a cue and its quote can straddle chunks)
    /// and the env it needs to fire. Null: nothing armed.
    watch: ?*Watch = null,

    fn ensure(t: *Tee) !void {
        while (t.content_parts.items.len <= t.round) {
            try t.content_parts.append(t.a, .empty);
            try t.reasoning_parts.append(t.a, .empty);
        }
    }

    fn parts(t: *Tee, lists: std.ArrayList(std.ArrayList(u8))) ![]const []const u8 {
        const out = try t.a.alloc([]const u8, lists.items.len);
        for (lists.items, out) |l, *o| o.* = l.items;
        return out;
    }

    const Watch = struct {
        p: *prefetch.Prefetch,
        io: std.Io,
        cfg: @import("engines.zig").Config = .{},
        o: @import("web.zig").Options = .{},
        recent: std.ArrayList(u8) = .empty,
        fn feed(w: *Watch, a: std.mem.Allocator, s: []const u8) void {
            w.recent.appendSlice(a, s) catch return;
            if (w.recent.items.len > 4096) w.recent.replaceRange(a, 0, w.recent.items.len - 1024, &.{}) catch {};
            var buf: [prefetch.max_query]u8 = undefined;
            if (prefetch.detect(&buf, w.recent.items)) |q| _ = w.p.fire(w.io, w.cfg, w.o, q);
        }
    };

    fn f(ctx: *anyopaque, ev: Event) anyerror!void {
        const t: *Tee = @ptrCast(@alignCast(ctx));
        switch (ev) {
            .content => |s| {
                try t.ensure();
                try t.content.appendSlice(t.a, s);
                try t.content_parts.items[t.round].appendSlice(t.a, s);
            },
            .reasoning => |s| {
                try t.ensure();
                try t.reasoning.appendSlice(t.a, s);
                try t.reasoning_parts.items[t.round].appendSlice(t.a, s);
                if (t.watch) |w| w.feed(t.a, s);
            },
            .round_start => |k| {
                t.round = k;
                try t.ensure();
            },
            .round_end => |k| {
                t.round = k;
                try t.ensure();
            },
            else => {},
        }
        try t.out.send(ev);
    }

    fn tick(ctx: *anyopaque) anyerror!void {
        const t: *Tee = @ptrCast(@alignCast(ctx));
        if (t.out.tick) |k| try k(t.out.ctx);
    }

    fn stopped(ctx: *anyopaque) bool {
        const t: *Tee = @ptrCast(@alignCast(ctx));
        return t.out.isStopped();
    }

    fn sink(t: *Tee) Sink {
        return .{ .ctx = t, .f = f, .tick = tick, .can_ask = t.out.can_ask, .answer_now = t.out.answer_now, .stopped = if (t.out.stopped != null) &stopped else null };
    }
};

pub fn run(gpa: std.mem.Allocator, env: Env, turn: Turn, out: Sink) !Outcome {
    var o: Outcome = .{ .arena = .init(gpa) };
    errdefer o.deinit();
    try runInto(&o, env, turn, out);
    return o;
}

/// run, into an outcome that may hold steps already (pasted URLs fetched before).
pub fn runInto(o: *Outcome, env: Env, turn: Turn, out: Sink) !void {
    const a = o.arena.allocator();
    if (turn.project_instructions) o.tainted = true; // never reset: or-ed in like req.tainted (agent.zig)
    o.thinking = turn.thinking;
    // Search while thinking: arm the one speculative search when web_search is
    // offered, search is on, and there is an io. An obvious look-up in the user's
    // message fires now; the thinking stream fires it later (Tee.watch).
    var watch: ?Tee.Watch = null;
    // Inert unless wired: Env.prefetch set by serve when the owner setting asks.
    if (env.tenv.prefetch) |p| {
        if (!env.tenv.search_off and env.tenv.io != null and env.reg.find("web_search") != null and offered(turn.tools, "web_search")) {
            p.reset();
            p.gpa = o.arena.child_allocator;
            p.enabled = true;
            p.io = env.tenv.io;
            watch = .{ .p = p, .io = env.tenv.io.?, .cfg = env.tenv.search, .o = env.tenv.web };
            if (turn.user.len > 0) {
                var buf: [prefetch.max_query]u8 = undefined;
                if (prefetch.fromUser(&buf, turn.user)) |q| _ = p.fire(env.tenv.io.?, env.tenv.search, env.tenv.web, q);
            }
        }
    }
    var tee: Tee = .{ .a = a, .out = out, .watch = if (watch) |*w| w else null };
    const sink = tee.sink();
    var steps: std.ArrayList(Step) = .empty;
    try steps.appendSlice(a, o.steps);
    // doom-loop guard: the same failing call (name + arguments) three steps in a row
    var doom_name: []const u8 = "";
    var doom_args: []const u8 = "";
    var doom_streak: usize = 0;
    var doom_warned: bool = false;
    var gens: std.ArrayList(Gen) = .empty;
    var ids: []const u32 = turn.prompt;
    var n: usize = 0;
    var finishing = false; // answer now: one last `none` step, then the turn ends
    // stopped already (while pasted URLs were fetched): nothing is generated
    o.stopped = sink.isStopped();
    while (!o.stopped) : (n += 1) {
        try sink.send(.{ .round_start = n });
        const last = finishing or n + 1 >= env.max_steps;
        const choice: Choice = if (last) .none else if (n == 0) .request else .auto;
        const r = env.gen.step(env.gen.ctx, a, ids, choice, sink) catch |e| {
            // a later step past the context ends the turn with what it has, and says so:
            // finish "length", an event for the UI and CLI, a line in the server's log
            if (n > 0 and (e == error.ContextTooLong or e == error.ContextTooLargeForMemory)) {
                o.truncated = true;
                o.context_full = true;
                std.debug.print("zn: tool loop stopped at step {d}: the next step does not fit ({s}, {d} tokens)\n", .{ n, @errorName(e), ids.len });
                try sink.send(.{ .zinc = try std.fmt.allocPrint(a, "{{\"type\":\"context_full\",\"step\":{d},\"tokens\":{d},\"error\":\"{s}\",\"message\":\"{s}\"}}", .{ n, ids.len, @errorName(e), context_full_text }) });
                try sink.send(.{ .round_end = n });
                o.ids = try closeThink(a, env.tok, turn.thinking, ids); // the last results stay answered
                break;
            }
            return e;
        };
        try sink.send(.{ .round_end = n });
        if (n > 0) {
            // next-token is the next step's ttft (its prefill + first token), inside
            // the session — not loop wall time since the last tool result.
            const nt = r.ttft_ns orelse 0;
            o.round.next_token_ns += nt;
            o.round.next_token_ms += @as(f64, @floatFromInt(nt)) / std.time.ns_per_ms;
        }
        try gens.append(a, .{ .prompt = ids.len, .reused = r.reused, .produced = r.ids.len, .reasoning = r.reasoning, .prompt_ns = r.prompt_ns, .work_ns = r.work_ns, .ttft_ns = r.ttft_ns });
        const ids_before = ids;
        const history = try std.mem.concat(a, u32, &.{ ids, r.ids });
        o.ids = history;
        o.truncated = r.truncated;
        o.stop = r.stop;
        if (r.answered_now) o.answered_now = true; // its thinking was closed: an answer, not a tool round
        // a stop in the generation ended it at a token: its calls are cancelled below
        if (sink.isStopped()) o.stopped = true;
        const dropped = if (env.harness and !o.stopped) r.dropped_call else ""; // API turns: counted+logged in the decoder, reply ends as before
        if (r.calls.len == 0 and dropped.len == 0) {
            // the turn ends on this reply with no call to run: one it left open (a cut) or that
            // the generator dropped (a stop string, a server stop) is not in its ids, which end
            // before it, so no call is replayed without a result
            const keep = beforeCalls(env.tok, r);
            o.ids = try std.mem.concat(a, u32, &.{ ids, r.ids[0..keep] });
            o.kv_ahead = keep < r.ids.len;
            // cut in its thinking (a stop, a cap, max_tokens): closed, so the ids are what the
            // stored reasoning renders as
            if (r.reasoning >= r.ids.len) o.ids = try closeThink(a, env.tok, turn.thinking, o.ids);
            break;
        }

        // a truncated generation that already completed calls still runs them (below),
        // then ends: dropping completed calls would lose their tool_start/tool_end.
        // "Answer now" while this step generated: its calls are cancelled (pairing kept
        // below), never run; the answer follows with no tools.
        const now_flag = out.answer_now != null and out.answer_now.?.load(.acquire);
        if (now_flag) finishing = true;
        // calls not run: a stop's (the turn ends here), the last step's (never dropped
        // silently: each says it did not run, and the turn ends with a note, finish "length"),
        // or answer now's (an answer follows)
        var cut: ?Cut = if (o.stopped) .stop else if (last) .limit else if (finishing) .answer_now else null;
        const t_decode = nowNs();
        var builtin: std.ArrayList(tool_call.Parsed) = .empty;
        // per built-in call: a repeat of an earlier one in a cut reply (run once; each
        // repeat still gets a tool turn, so the ids answer every call they hold)
        var repeat: std.ArrayList(bool) = .empty;
        var client: std.ArrayList(Call) = .empty;
        // Argument typing sees the registry's current tail too (a deferred tool
        // loaded by tool_search in an earlier step has its real schema there).
        var offered_tools = turn.tools;
        if (env.reg.tail(a)) |tail| {
            if (tail.len > 0) {
                var merged: std.ArrayList(Value) = .empty;
                if (turn.tools) |tt| if (tt == .array) try merged.appendSlice(a, tt.array.items);
                try merged.appendSlice(a, tail);
                offered_tools = .{ .array = std.json.Array.fromOwnedSlice(a, merged.items) };
            }
        } else |_| {}
        for (r.calls) |raw| {
            // (the last step was not asked for calls: one it wrote anyway may not parse;
            // check() never rejects a body, only on allocation, as parse did)
            const chk: tool_call.Check = tool_call.check(a, raw, offered_tools) catch |e| if (cut == .limit or cut == .stop) .{ .call = .{ .name = "unknown_tool", .arguments = try a.dupe(u8, "{}") } } else return e;
            const p = chk.call;
            // truncated: a looping generation repeats one call; run each distinct (name+args) once
            if (r.truncated) {
                var dup = false;
                for (builtin.items) |q| if (std.mem.eql(u8, q.name, p.name) and std.mem.eql(u8, q.arguments, p.arguments)) {
                    dup = true;
                    break;
                };
                if (dup) {
                    try builtin.append(a, p);
                    try repeat.append(a, true);
                    continue;
                }
                for (client.items) |q| if (std.mem.eql(u8, q.name, p.name) and std.mem.eql(u8, q.arguments, p.arguments)) {
                    dup = true;
                    break;
                };
                if (dup) continue;
            }
            // only built-ins this turn offered: without the grammar a page could name any
            const is_builtin = env.reg.find(p.name) != null and offered(offered_tools, p.name);
            if (env.harness and chk.fault != null and cut == null) {
                // An unparseable body (dropped parameter) or an unknown name is a
                // failure the model can fix in a harness turn, not a run/client
                // call: one counted line (tool_call.check) + tool error fed back.
                const names = try availableNames(a, env, offered_tools);
                try client.append(a, .{ .name = "__tool_error__", .arguments = try @import("../server/tool_fail.zig").message(a, .unparseable, p.name, chk.fault.?.detail, names) });
                continue;
            }
            if (!is_builtin and env.harness and !listed(offered_tools, p.name) and (cut == null or cut == .limit)) {
                // on a harness turn a limit-cut unknown call keeps its failure
                // text (counted once) in the closing ids instead of a NoSuchTool step
                @import("../server/tool_fail.zig").note(.unknown_tool, p.name);
                const names = try availableNames(a, env, offered_tools);
                try client.append(a, .{ .name = "__tool_error__", .arguments = try @import("../server/tool_fail.zig").message(a, .unknown_tool, p.name, "", names) });
                continue;
            }
            // (the step limit's/stop's calls all stay here, as steps that did not run)
            if (cut == .limit or cut == .stop or is_builtin) {
                try builtin.append(a, p);
                try repeat.append(a, false);
            } else try client.append(a, .{ .name = p.name, .arguments = p.arguments });
        }
        const any_repeat = std.mem.indexOfScalar(bool, repeat.items, true) != null;
        {
            const d = nowNs() - t_decode;
            o.round.decode_ns += d;
            o.round.decode_ms += @as(f64, @floatFromInt(d)) / std.time.ns_per_ms;
        }
        // A completed call beside a dropped one still runs; the error rides
        // along as a client entry and is fed back with the tool results below.
        if (dropped.len > 0 and builtin.items.len == 0 and client.items.len == 0) {
            const kind: @import("../server/tool_fail.zig").Kind = if (std.mem.eql(u8, dropped, "in_thinking")) .in_thinking else .truncated;
            const names = try availableNames(a, env, offered_tools);
            try client.append(a, .{ .name = "__tool_error__", .arguments = try @import("../server/tool_fail.zig").message(a, kind, "", "", names) });
        }
        // A dropped call beside completed builtins: its error is appended
        // after their results (below) so the model sees every failure.
        var dropped_text: ?[]const u8 = null;
        if (dropped.len > 0 and builtin.items.len > 0) {
            const kind: @import("../server/tool_fail.zig").Kind = if (std.mem.eql(u8, dropped, "in_thinking")) .in_thinking else .truncated;
            const names = try availableNames(a, env, offered_tools);
            dropped_text = try @import("../server/tool_fail.zig").message(a, kind, "", "", names);
        }
        if (client.items.len > 0) { // the client's tools: back to it (built-ins beside them wait)
            // Harness tool errors (__tool_error__) are fed back in this turn's history
            // as tool results and the loop continues; a real client call ends it.
            // The pseudo-call never reaches the client: beside a real call it is
            // answered (with its dropped sibling) in the stored ids instead.
            var real_client = false;
            for (client.items) |c| if (!std.mem.eql(u8, c.name, "__tool_error__")) {
                real_client = true;
            };
            if (!real_client) {
                var segs0: std.ArrayList(Seg) = .empty;
                try segs0.append(a, .{ .text = "<|im_end|>\n", .special = true });
                for (client.items) |c| {
                    try segs0.append(a, .{ .text = "<|im_start|>tool\n", .special = true });
                    try segs0.append(a, .{ .text = c.arguments, .special = false });
                    try segs0.append(a, .{ .text = "\n<|im_end|>\n", .special = true });
                }
                try segs0.append(a, .{ .text = if (turn.thinking) "<|im_start|>assistant\n<think>" else "<|im_start|>assistant\n<think></think>", .special = true });
                // Nothing can answer them after this step (the limit, a truncated
                // reply, answer-now): close the turn with the errors in the ids,
                // as the below path does for calls that ran. No client call goes out.
                if (cut != null or r.truncated) {
                    o.ids_steps = true;
                    const keep = beforeOpenCall(env.tok, r);
                    o.kv_ahead = true; // the stored ids end in the error tail, not the session's: prime back next turn
                    const tail0 = try env.tok.encodeSegments(a, segs0.items);
                    o.ids = try closeThink(a, env.tok, turn.thinking, try std.mem.concat(a, u32, &.{ ids_before, r.ids[0..keep], tail0 }));
                    if (cut == .limit) o.truncated = true;
                    break;
                }
                const tail0 = try env.tok.encodeSegments(a, segs0.items);
                o.ids_steps = true;
                ids = try std.mem.concat(a, u32, &.{ history, tail0 });
                continue;
            }
            if (dropped_text == null and std.mem.indexOf(u8, dropped, "__none__") == null) {
                for (client.items) |c| if (std.mem.eql(u8, c.name, "__tool_error__")) {
                    dropped_text = c.arguments;
                };
            }
            var real: std.ArrayList(Call) = .empty;
            for (client.items) |c| if (!std.mem.eql(u8, c.name, "__tool_error__")) try real.append(a, c);
            for (real.items) |c| try out.send(.{ .client_call = .{ .name = c.name, .arguments = c.arguments } });
            o.client_calls = real.items;
            // The ids answer every call they hold plus any dropped error; a real
            // client call beside built-ins waits (as before), but its error text
            // and a dropped sibling ride the stored ids, never a pseudo-call event.
            if (dropped_text != null or builtin.items.len > 0) {
                var segs0: std.ArrayList(Seg) = .empty;
                try segs0.append(a, .{ .text = "<|im_end|>\n", .special = true });
                for (builtin.items) |p| {
                    try segs0.append(a, .{ .text = "<|im_start|>tool\n", .special = true });
                    try segs0.append(a, .{ .text = Cut.limit.text(), .special = false });
                    try segs0.append(a, .{ .text = "\n<|im_end|>\n", .special = true });
                    _ = p;
                }
                if (dropped_text) |dt| {
                    try segs0.append(a, .{ .text = "<|im_start|>tool\n", .special = true });
                    try segs0.append(a, .{ .text = dt, .special = false });
                    try segs0.append(a, .{ .text = "\n<|im_end|>\n", .special = true });
                }
                try segs0.append(a, .{ .text = if (turn.thinking) "<|im_start|>assistant\n<think>" else "<|im_start|>assistant\n<think></think>", .special = true });
                o.ids_steps = true;
                const keep = beforeOpenCall(env.tok, r);
                o.kv_ahead = keep < r.ids.len;
                const tail0 = try env.tok.encodeSegments(a, segs0.items);
                o.ids = try closeThink(a, env.tok, turn.thinking, try std.mem.concat(a, u32, &.{ ids_before, r.ids[0..keep], tail0 }));
            }
            break;
        }
        const t_execute = nowNs();
        var segs: std.ArrayList(Seg) = .empty;
        try segs.append(a, .{ .text = "<|im_end|>\n", .special = true });
        // Streaming assumes calls run one after another: a round is serial when
        // parallel is off OR it has at most one call (a single harness call
        // still streams while its tool runs). Serial rounds run through
        // callOneFlag with the stream context, and each call's .step event
        // and doom check fire right after that call (API event order).
        const serial = !env.parallel or builtin.items.len <= 1 or any_repeat;
        var pending: ?*Streamer = null;
        defer freeStreamers(&pending);
        // Once one call in a step does not stream, stop streaming for the
        // step: later calls would re-base on [] and evict the session cache.
        var streamable = env.prefill != null and serial and cut == null and !any_repeat;
        const called = if (serial) try a.alloc(Called, builtin.items.len) else try runRound(o, env, turn.conversation, builtin.items, sink, cut);
        // a stop inside a parallel round cancelled its calls there: the round ends the turn
        if (!serial and cut == null and sink.isStopped()) cut = .stop;
        var doomed = false;
        for (builtin.items, 0..) |p, ci| {
            if (serial and cut == null and sink.isStopped()) cut = .stop; // this call and the rest are not run
            if (repeat.items[ci]) {
                // a repeat of an earlier call in this cut reply: not run and no card, but a
                // tool turn, so the ids answer every call they hold
                try segs.append(a, .{ .text = "<|im_start|>tool\n", .special = true });
                try segs.append(a, .{ .text = Cut.repeat.text(), .special = false });
                try segs.append(a, .{ .text = "\n<|im_end|>\n", .special = true });
                continue;
            }
            const s = if (serial) blk: {
                const c = try callOneFlag(o, env, turn.conversation, p.name, p.arguments, true, sink, cut, if (streamable) .{ .history = history, .pending = &pending } else null);
                if (pending) |cur| {
                    if (!cur.began()) streamable = false;
                }
                break :blk c;
            } else called[ci];
            var step = s.step;
            step.round = n;
            try steps.append(a, step);
            // A sink failure here must roll back the stream this step fed
            // (the worker is already joined by callOneFlag; freeStreamers
            // below joins again, harmlessly).
            sink.send(.{ .step = step }) catch |e| {
                if (pending) |_| if (env.prefill) |pf| pf.rollback(pf.ctx);
                freeStreamers(&pending);
                return e;
            };
            try segs.append(a, .{ .text = "<|im_start|>tool\n", .special = true });
            // answer-now cancels must not count toward the doom streak (they never ran)
            const doom = cut == null and !s.step.ok and std.mem.eql(u8, p.name, doom_name) and std.mem.eql(u8, p.arguments, doom_args);
            if (cut != null) {
                doom_name = p.name;
                doom_args = p.arguments;
                doom_streak = 0;
            } else if (doom) doom_streak += 1 else {
                doom_name = p.name;
                doom_args = p.arguments;
                doom_streak = @intFromBool(!s.step.ok);
            }
            if (env.doom_guard and doom_streak >= 3 and !doom_warned) {
                doom_warned = true;
                // roll back any half-fed stream (sampling+stream): the turn ends here
                if (pending) |_| if (env.prefill) |pf| pf.rollback(pf.ctx);
                freeStreamers(&pending);
                try sink.send(.{ .zinc = try std.fmt.allocPrint(a, "{{\"type\":\"doom_loop\",\"name\":\"{s}\"}}", .{p.name}) });
                doomed = true;
            }
            try segs.append(a, .{ .text = s.text, .special = false });
            try segs.append(a, .{ .text = "\n<|im_end|>\n", .special = true });
            if (doomed) {
                // the rest of the round keeps its tool turns too: a parallel round's calls ran,
                // a serial round's are not run
                for (builtin.items[ci + 1 ..], repeat.items[ci + 1 ..], ci + 1..) |q, rep, cj| {
                    if (rep) {
                        try segs.append(a, .{ .text = "<|im_start|>tool\n", .special = true });
                        try segs.append(a, .{ .text = Cut.repeat.text(), .special = false });
                        try segs.append(a, .{ .text = "\n<|im_end|>\n", .special = true });
                        continue;
                    }
                    const c = if (serial) try cancelledStep(o, sink, null, q.name, q.arguments, .doom) else called[cj];
                    var st = c.step;
                    st.round = n;
                    try steps.append(a, st);
                    try sink.send(.{ .step = st });
                    try segs.append(a, .{ .text = "<|im_start|>tool\n", .special = true });
                    try segs.append(a, .{ .text = c.text, .special = false });
                    try segs.append(a, .{ .text = "\n<|im_end|>\n", .special = true });
                }
                break;
            }
        }
        if (doomed) {
            // the same clean end as a stop: every call answered, an empty answer, then the note
            try segs.append(a, .{ .text = if (turn.thinking) "<|im_start|>assistant\n<think>" else "<|im_start|>assistant\n<think></think>", .special = true });
            const tail = try env.tok.encodeSegments(a, segs.items);
            o.ids_steps = true;
            const keep = beforeOpenCall(env.tok, r);
            o.kv_ahead = keep < r.ids.len;
            o.ids = try closeThink(a, env.tok, turn.thinking, try std.mem.concat(a, u32, &.{ ids_before, r.ids[0..keep], tail }));
            // through the tee: content, this round's part (what a stored conversation keeps) and out
            try sink.send(.{ .content = repeat_guard.doom_note });
            o.ids = try std.mem.concat(a, u32, &.{ o.ids, try env.tok.encode(a, repeat_guard.doom_note) });
            break;
        }
        {
            const d = nowNs() - t_execute;
            o.round.execute_ns += d;
            o.round.execute_ms += @as(f64, @floatFromInt(d)) / std.time.ns_per_ms;
        }
        if (dropped_text) |dt| {
            try segs.append(a, .{ .text = "<|im_start|>tool\n", .special = true });
            try segs.append(a, .{ .text = dt, .special = false });
            try segs.append(a, .{ .text = "\n<|im_end|>\n", .special = true });
        }
        const t_prefill = nowNs();
        try segs.append(a, .{ .text = if (turn.thinking) "<|im_start|>assistant\n<think>" else "<|im_start|>assistant\n<think></think>", .special = true });
        const tail = try env.tok.encodeSegments(a, segs.items);
        ids = try std.mem.concat(a, u32, &.{ history, tail });
        o.ids_steps = true;
        if (sink.isStopped()) o.stopped = true;
        if (o.stopped or r.truncated or cut == .limit) {
            // the calls ran (or did not: a stop, the step limit) and nothing answers them: the
            // ids get their tool turns and an empty answer; a call the cut left open is not in them
            const keep = beforeOpenCall(env.tok, r);
            o.kv_ahead = keep < r.ids.len;
            o.ids = try closeThink(a, env.tok, turn.thinking, try std.mem.concat(a, u32, &.{ ids_before, r.ids[0..keep], tail }));
            if (cut == .limit) {
                o.truncated = true;
                // through the tee: content, this round's part (what a stored conversation keeps) and out
                try sink.send(.{ .content = limit_note });
                o.ids = try std.mem.concat(a, u32, &.{ o.ids, try env.tok.encode(a, limit_note) });
            }
            break;
        }
        {
            const d = nowNs() - t_prefill;
            o.round.prefill_ns += d;
            o.round.prefill_ms += @as(f64, @floatFromInt(d)) / std.time.ns_per_ms;
        }
    }
    o.content = tee.content.items;
    o.reasoning = tee.reasoning.items;
    o.content_parts = try tee.parts(tee.content_parts);
    o.reasoning_parts = try tee.parts(tee.reasoning_parts);
    o.steps = steps.items;
    o.gens = gens.items;
    if (env.tenv.prefetch) |p| p.join();
}

/// One call's streaming prefill: buffers emitted bytes, tokenizes the stable
/// prefix, hands it to the driver. Begun lazily on a worker thread at the
/// first byte; the tool thread only buffers. All buffers are c_allocator
/// (the worker uses them once the tool thread returns) and freed in `deinit`.
/// `ids` is everything committed (worker only); `bytes`/`at` track emitted /
/// committed bytes. On any doubt `bad` is set and the caller rolls back.
const Streamer = struct {
    ca: std.mem.Allocator = std.heap.c_allocator,
    env: Env,
    pf: Prefiller,
    ids: std.ArrayList(u32) = .empty,
    history: []const u32,
    header: []const Seg,
    prev: ?*Streamer,
    lock: std.atomic.Mutex = .unlocked,
    bytes: std.ArrayList(u8) = .empty,
    at: usize = 0,
    err: ?anyerror = null,
    bad: bool = false,
    done: bool = false,
    started: bool = false,
    refused: bool = false,
    th: ?std.Thread = null,
    trailer: []const Seg = &.{.{ .text = "\n<|im_end|>\n", .special = true }},

    fn init(env: Env, history: []const u32, header: []const Seg, prev: ?*Streamer, scratch: std.mem.Allocator) !*Streamer {
        const s = try scratch.create(Streamer);
        s.* = .{ .env = env, .pf = env.prefill.?, .history = history, .header = header, .prev = prev };
        return s;
    }

    /// Free every c_allocator buffer (never the struct: it lives in the arena).
    fn deinit(s: *Streamer) void {
        s.ids.deinit(s.ca);
        s.bytes.deinit(s.ca);
    }

    fn take(s: *Streamer) void {
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
    }

    fn put(ctx: *anyopaque, bytes: []const u8) void {
        const s: *Streamer = @ptrCast(@alignCast(ctx));
        s.take();
        defer s.lock.unlock();
        if (s.bad or s.done or s.refused or s.err != null) return;
        s.bytes.appendSlice(s.ca, bytes) catch {
            s.bad = true;
            return;
        };
        if (s.th == null) {
            s.th = std.Thread.spawn(.{}, work, .{s}) catch null;
            if (s.th == null) s.bad = true;
        }
    }

    fn work(s: *Streamer) void {
        while (true) {
            s.take();
            const bad = s.bad;
            const done = s.done;
            const failed = s.err != null;
            const started = s.started;
            const has = s.bytes.items.len > 0;
            s.lock.unlock();
            if (bad or failed) return;
            if (!started) {
                if (has or done) {
                    s.begin() catch |e| {
                        s.take();
                        s.refused = true;
                        s.err = e;
                        s.lock.unlock();
                        return;
                    };
                } else {
                    approvals.sleepMs(1);
                    continue;
                }
            }
            s.drain() catch |e| {
                s.take();
                if (s.err == null) s.err = e;
                s.lock.unlock();
                return;
            };
            if (done) return;
            s.take();
            const more = s.bytes.items.len > s.at;
            const done2 = s.done;
            s.lock.unlock();
            if (!more and !done2) approvals.sleepMs(1);
        }
    }

    fn begin(s: *Streamer) !void {
        const a = s.ca;
        // chaining: a finished prev already committed its tokens; begin from
        // those. A rolled-back prev is null (item 4): base is the history.
        const base: []const u32 = if (s.prev) |p| p.ids.items else s.history;
        try s.pf.beginNb(a, base, s.header);
        s.ids.clearRetainingCapacity();
        try s.ids.appendSlice(a, base);
        const h = try s.env.tok.encodeSegments(a, s.header);
        defer a.free(h);
        try s.ids.appendSlice(a, h);
        s.take();
        s.started = true;
        s.lock.unlock();
    }

    /// Stable prefix of what has arrived, capped at max_result bytes of the
    /// text committed so far (never the uncommitted tail: item 3).
    fn drain(s: *Streamer) !void {
        while (true) {
            s.take();
            if (s.bad or s.err != null) {
                s.lock.unlock();
                return;
            }
            const snap = try s.ca.dupe(u8, s.bytes.items[s.at..]);
            const at0 = s.at;
            s.lock.unlock();
            defer s.ca.free(snap);
            const room = s.env.tenv.max_result -| at0;
            const cap = @min(tool.capBytes(snap, room), snap.len);
            if (cap == 0) return;
            const r = try s.env.tok.encodeStable(s.ca, 0, snap[0..cap]);
            defer s.ca.free(r.ids);
            if (r.ids.len == 0) return;
            try s.pf.feed(s.pf.ctx, s.ca, r.ids);
            try s.ids.appendSlice(s.ca, r.ids);
            s.take();
            s.at += r.end;
            s.lock.unlock();
        }
    }

    /// Join the worker (every path). True when a refused begin fed nothing.
    fn join(s: *Streamer) bool {
        s.take();
        s.done = true;
        s.lock.unlock();
        if (s.th) |t| t.join();
        s.th = null;
        s.take();
        defer s.lock.unlock();
        return s.refused and !s.started;
    }

    fn finish(s: *Streamer, text: []const u8, max_result: usize) void {
        if (s.join()) return;
        s.take();
        const was_begun = s.started;
        const failed = s.bad or s.err != null;
        const emitted = s.bytes.items;
        s.lock.unlock();
        if (!was_begun) return;
        if (failed) {
            s.fail();
            return;
        }
        const cap = tool.capBytes(text, max_result);
        const shown = text[0..cap];
        if (!std.mem.startsWith(u8, shown, emitted) or emitted.len > shown.len) {
            s.fail();
            return;
        }
        s.drain() catch {
            s.fail();
            return;
        };
        // one feed: the tail and the clip note tokenize as one segment, as
        // the next step encodes them, so the session state can be reused
        if (s.at < text.len) {
            s.feedTail(text[s.at..]) catch {
                s.fail();
                return;
            };
        }
        s.pf.finish(s.pf.ctx, s.ca, s.trailer) catch {
            s.fail();
            return;
        };
        const tr = s.env.tok.encodeSegments(s.ca, s.trailer) catch {
            s.fail();
            return;
        };
        defer s.ca.free(tr);
        s.ids.appendSlice(s.ca, tr) catch {};
    }

    fn isBad(s: *Streamer) bool {
        s.take();
        defer s.lock.unlock();
        return s.bad or (s.err != null and s.started);
    }

    fn began(s: *Streamer) bool {
        s.take();
        defer s.lock.unlock();
        return s.started;
    }

    fn fail(s: *Streamer) void {
        s.take();
        s.bad = true;
        s.lock.unlock();
    }

    fn feedTail(s: *Streamer, chunk: []const u8) !void {
        const tail = try s.env.tok.encodeOrdinary(s.ca, chunk);
        defer s.ca.free(tail);
        try s.pf.feed(s.pf.ctx, s.ca, tail);
        try s.ids.appendSlice(s.ca, tail);
        s.take();
        s.at += chunk.len;
        s.lock.unlock();
    }
};

fn freeStreamers(pending: *?*Streamer) void {
    var cur = pending.*;
    while (cur) |s| {
        const prev = s.prev;
        _ = s.join(); // never free buffers under a running worker thread
        s.deinit();
        cur = prev;
    }
    pending.* = null;
}

const StreamCtx = struct { history: []const u32, pending: *?*Streamer };

pub const Seg = struct { text: []const u8, special: bool };

/// `name` is among the turn's tools (OpenAI {function:{name}}, or Anthropic/Responses
/// with a top-level name); no list: every built-in.
/// A schema mismatch for `name`: required property missing, a declared
/// property of the wrong JSON type, or (closed schema) an undeclared key.
/// Returns an owned detail string the model can act on, or null when it fits.
/// The schema comes from the registry tool (its real schema), so deferred
/// stubs (additionalProperties) never mismatch.
fn schemaProblem(a: std.mem.Allocator, env: Env, name: []const u8, args: Value) !?[]u8 {
    const t = env.reg.find(name) orelse return null;
    if (t.deferred and !t.loaded) return null; // unloaded stubs are open schemas
    var schema = std.json.parseFromSlice(Value, a, if (t.loaded and t.full_schema.len > 0) t.full_schema else t.schema, .{}) catch return null;
    defer schema.deinit();
    const root = schema.value;
    const props = if (root == .object) root.object.get("properties") orelse return null else return null;
    if (props != .object or args != .object) return null;
    if (root.object.get("required")) |req| {
        if (req == .array) {
            for (req.array.items) |r| {
                if (r != .string) continue;
                if (!args.object.contains(r.string)) return try std.fmt.allocPrint(a, "missing required argument '{s}'", .{r.string});
            }
        }
    }
    var it = args.object.iterator();
    while (it.next()) |kv| {
        const spec = props.object.get(kv.key_ptr.*);
        if (spec == null) {
            const closed = if (root.object.get("additionalProperties")) |ap| ap == .bool and !ap.bool else false;
            if (closed) return try std.fmt.allocPrint(a, "unknown argument '{s}' for {s}", .{ kv.key_ptr.*, name });
            continue;
        }
        if (typeMismatch(spec.?, kv.value_ptr.*)) return try std.fmt.allocPrint(a, "argument '{s}' has the wrong type (expected {s})", .{ kv.key_ptr.*, typeName(spec.?) });
    }
    return null;
}

/// The declared types of a property ("null" allowed, unions split), empty
/// when it declares none (any value fits).
fn typeNames(spec: Value, out: *[2][]const u8) []const []const u8 {
    if (spec != .object) return &.{};
    const ty = spec.object.get("type") orelse return &.{};
    if (ty == .string) {
        out[0] = ty.string;
        return out[0..1];
    }
    if (ty == .array) {
        var n: usize = 0;
        for (ty.array.items) |alt| {
            if (alt != .string) continue;
            if (n < 2) {
                out[n] = alt.string;
                n += 1;
            } else return &.{}; // 3+ alternatives: any mismatched reading is ours to get wrong; let it run
        }
        return out[0..n];
    }
    return &.{};
}

fn typeMismatch(spec: Value, v: Value) bool {
    var buf: [2][]const u8 = undefined;
    const wants = typeNames(spec, &buf);
    if (wants.len == 0) return false;
    for (wants) |want| {
        const ok = switch (v) {
            .null => std.mem.eql(u8, want, "null"),
            .string => std.mem.eql(u8, want, "string"),
            .integer => std.mem.eql(u8, want, "integer") or std.mem.eql(u8, want, "number"),
            .float => std.mem.eql(u8, want, "number"),
            .bool => std.mem.eql(u8, want, "boolean"),
            .array => std.mem.eql(u8, want, "array"),
            .object => std.mem.eql(u8, want, "object"),
            else => false,
        };
        if (ok) return false;
    }
    return true;
}

fn typeName(spec: Value) []const u8 {
    var buf: [2][]const u8 = undefined;
    for (typeNames(spec, &buf)) |t| if (!std.mem.eql(u8, t, "null")) return t;
    return "string";
}

/// The error text + Step for a call that never ran (schema mismatch): the
/// model sees it as a tool result and the turn continues.
fn schemaStep(o: *Outcome, sink: Sink, name: []const u8, arguments: []const u8, problem: []const u8, available: []const []const u8) !Called {
    const a = o.arena.allocator();
    @import("../server/tool_fail.zig").note(.schema_mismatch, name);
    const text = try @import("../server/tool_fail.zig").message(a, .schema_mismatch, name, problem, available);
    var idb: [approvals.id_len]u8 = undefined;
    const id = try a.dupe(u8, approvals.nextId(&idb));
    const args: Value = std.json.parseFromSliceLeaky(Value, a, arguments, .{}) catch .{ .object = .empty };
    const step: Step = .{ .id = id, .name = name, .args = args, .ok = false, .summary = "Arguments do not match the schema", .ms = 0, .preview = try tool.clip(a, text, 300), .text = text };
    try sendEnd(a, sink, step);
    return .{ .step = step, .text = text };
}

/// Strictly listed in the turn's tools (a null list lists nothing, unlike
/// `offered` where null means unrestricted).
fn listed(tools: ?Value, name: []const u8) bool {
    const t = tools orelse return false;
    if (t != .array) return false;
    return offered(tools, name);
}

fn availableNames(a: std.mem.Allocator, env: Env, tools: ?Value) ![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    const seen = tools orelse .null;
    if (seen == .array) {
        for (seen.array.items) |x| {
            if (x != .object) continue;
            const holder = if (x.object.get("function")) |f| f else x;
            const n = if (holder == .object) holder.object.get("name") orelse continue else continue;
            if (n == .string) try names.append(a, n.string);
        }
    }
    for (env.reg.list.items) |t| {
        var dup = false;
        for (names.items) |n| if (std.mem.eql(u8, n, t.name)) {
            dup = true;
            break;
        };
        if (!dup) try names.append(a, t.name);
    }
    return names.items;
}

fn offered(tools: ?Value, name: []const u8) bool {
    const t = tools orelse return true;
    if (t != .array) return true;
    for (t.array.items) |x| {
        if (x != .object) continue;
        const holder = if (x.object.get("function")) |f| f else x;
        const n = if (holder == .object) holder.object.get("name") orelse continue else continue;
        if (n == .string and std.mem.eql(u8, n.string, name)) return true;
    }
    return false;
}

fn nowMs() u64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1000 + @as(u64, @intCast(ts.nsec)) / 1_000_000;
}

fn nowNs() u64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Approve when asked to, run, report one built-in call; its text for the model. Manual
/// mode asks for every call except the free ones (web_search, fetch_url) and "always" ones
/// in this conversation; auto mode never asks. Every call is logged.
/// `ask` false: the user's own request in auto mode (pasted URLs). `cancelled` (answer
/// now): the call is not run and gets a short cancelled result, so call/result pairing
/// stays intact for the final answer.
pub const Called = struct { step: Step, text: []const u8 };

/// One call's execution, off the main thread: its own arena (today's calls may write
/// concurrently; the turn arena is only touched on the main thread when merging), the
/// tool pointer, and what came back.
const Exec = struct {
    arena: std.heap.ArenaAllocator,
    t: *const tool.Tool,
    res: tool.Result = .{ .ok = false, .text = "" },
    errname: ?[]const u8 = null,
    ms: u64 = 0,
    id: []const u8 = "",
    args: Value = .{ .object = .empty },
    obj: std.json.ObjectMap = .empty,
    /// Normalized web_search query (phase 1, turn arena); dup_of: earlier call in this round.
    search_norm: ?[]const u8 = null,
    dup_of: ?usize = null,
    prog: Prog = undefined,
    // the call's own numbering snapshot: read-only turn searches, local table filled by the call
    ctx: tool.Ctx = undefined,

    fn run(e: *Exec) void {
        const t0 = nowMs();
        e.res = e.t.call(e.t, &e.ctx, e.ctxObj()) catch |err| blk: {
            e.errname = @errorName(err);
            break :blk .{ .ok = false, .text = "", .summary = e.errname.? };
        };
        e.ms = nowMs() - t0;
    }
    fn ctxObj(e: *Exec) std.json.ObjectMap {
        return e.obj;
    }
};

fn hostOf(url: []const u8) []const u8 {
    const after = if (std.mem.indexOf(u8, url, "://")) |i| url[i + 3 ..] else url;
    return after[0 .. std.mem.indexOfAny(u8, after, "/:?#") orelse after.len];
}

/// The injection gate (owner: ENFORCE): once the turn read untrusted content, a
/// fetch_url to a URL not yet allowed, and any mcp__* call, need approval in every
/// mode (auto/manual alike). "always" never covers a gated call, and one prompt
/// covers one call. Untainted: never gated. Returns the refusal reason when gated.
fn gateReason(a: std.mem.Allocator, o: *const Outcome, name: []const u8, obj: std.json.ObjectMap) !?[]u8 {
    if (!o.tainted) return null;
    if (std.mem.eql(u8, name, "fetch_url")) {
        const url = tool.str(obj, "url") orelse "";
        if (o.urlAllowed(url)) return null;
        const host = hostOf(url);
        return try std.fmt.allocPrint(a, "blocked: this turn read untrusted content; fetch_url to {s} needs approval", .{if (host.len > 0) host else url});
    }
    if (std.mem.startsWith(u8, name, "mcp__")) return try std.fmt.allocPrint(a, "blocked: this turn read untrusted content; {s} needs approval", .{name});
    return null;
}

/// The approval round trip (`tool_approval` out, wait, deny/always back), shared by
/// the manual ask and the injection gate. `gated_reason` (non-null: gate) or null
/// (manual): decides the no-ask refusal text and whether "always" is remembered.
/// Returns .allow to run, or the finished blocked/denied call (step returned).
fn askApproval(o: *Outcome, env: Env, conversation: []const u8, sink: Sink, id: []const u8, name: []const u8, args: Value, obj: std.json.ObjectMap, gated_reason: ?[]u8) !union(enum) { allow, blocked: Step } {
    const a = o.arena.allocator();
    var step: Step = .{ .id = id, .name = name, .args = args, .ok = false, .summary = "", .ms = 0, .preview = "", .description = tool.str(obj, "description") orelse "" };
    if (!sink.can_ask) {
        if (gated_reason) |r| {
            step.summary = "Blocked (tainted turn)";
            step.text = r;
        } else {
            step.summary = "Needs approval (stream the request to approve)";
            step.text = "This call needs the user's approval, which this client cannot give.";
        }
        try sendEnd(a, sink, step);
        return .{ .blocked = step };
    }
    const ev = try std.json.Stringify.valueAlloc(a, .{ .type = "tool_approval", .id = id, .name = name, .args = args, .description = step.description, .conversation = conversation }, .{});
    // registered before it is announced: a decision sent the instant it arrives finds it
    const pend = try approvals.register(id, conversation, name);
    sink.send(.{ .zinc = ev }) catch |e| {
        approvals.drop(id, pend);
        return e;
    };
    const d = try approvals.waitOn(pend, id, env.approval_timeout_ms, .{ .ctx = sink.ctx, .tick = sink.tick, .cancel = sink.answer_now, .stop = sink.stopped });
    if (d == .deny) {
        const why: ?Cut = if (sink.isStopped()) .stop else if (sink.answer_now != null and sink.answer_now.?.load(.acquire)) .answer_now else null;
        step.summary = if (why) |w| w.summary() else if (gated_reason != null) "Blocked (tainted turn)" else "Denied";
        try sendEnd(a, sink, step);
        step.text = if (why) |w| w.text() else if (gated_reason) |r| r else "The user denied this tool call.";
        return .{ .blocked = step };
    }
    if (d == .always and gated_reason == null) try approvals.allowAlways(conversation, name);
    return .allow;
}

/// Run one step's calls. Serial (today's path) unless env.parallel and more than one call:
/// approvals are still asked one by one on this thread, in call order; the approved calls
/// then run together, at most parallel_max at a time, except the serial ones (run_code,
/// MCP) which run alone in order. Results are merged into the turn in call order, so
/// source numbers and the model-facing text are exactly as if run one by one.
fn runRound(o: *Outcome, env: Env, conversation: []const u8, calls: []const tool_call.Parsed, sink: Sink, cut_in: ?Cut) ![]Called {
    const a = o.arena.allocator();
    var cut = cut_in;
    // Fast path: serial, exactly as before (also /v1, which never sets parallel).
    if (!env.parallel or calls.len <= 1) {
        const out = try a.alloc(Called, calls.len);
        for (calls, out) |p, *c| {
            if (cut == null and sink.isStopped()) cut = .stop;
            c.* = try callOneFlag(o, env, conversation, p.name, p.arguments, true, sink, cut, null);
        }
        return out;
    }
    // Phase 1 (this thread): ids, args, approvals one by one, tool_start each.
    const exs = try a.alloc(Exec, calls.len);
    for (exs) |*e| e.* = .{ .arena = .init(o.arena.child_allocator), .t = undefined }; // defined before any path reads it
    const skip = try a.alloc(?Called, calls.len);
    @memset(skip, null);
    const approved = try a.alloc(bool, calls.len);
    @memset(approved, false);
    const guard: *SinkGuard = try a.create(SinkGuard);
    guard.* = .{ .sink = sink };
    for (calls, exs, skip, approved, 0..) |p, *e, *sk, *ap, i| {
        if (cut == null and sink.isStopped()) cut = .stop;
        if (cut) |why| {
            sk.* = try cancelledStep(o, sink, null, p.name, p.arguments, why);
            continue;
        }
        const t = env.reg.find(p.name) orelse return error.NoSuchTool;
        const args0: Value = std.json.parseFromSliceLeaky(Value, a, p.arguments, .{}) catch .{ .object = .empty };
        if (env.harness) if (try schemaProblem(a, env, p.name, args0)) |problem| {
            const names = try availableNames(a, env, null);
            sk.* = try schemaStep(o, sink, p.name, p.arguments, problem, names);
            continue;
        };
        var idb: [approvals.id_len]u8 = undefined;
        const id = try a.dupe(u8, approvals.nextId(&idb));
        const args: Value = args0;
        const obj = if (args == .object) args.object else std.json.ObjectMap.empty;
        e.t = t;
        e.obj = obj;
        // Same round, same search twice: the later call is answered from the earlier one's
        // merged results (phase 3), never run twice. Near-duplicates count (cites.normQuery).
        if (std.mem.eql(u8, t.name, "web_search")) {
            if (tool.str(obj, "query")) |q| {
                var b: [512]u8 = undefined;
                const nq = tool.normQuery(&b, q);
                e.search_norm = try a.dupe(u8, nq);
                for (exs[0..i], skip[0..i], 0..) |prev, pskip, k| if (pskip == null and prev.dup_of == null) if (prev.search_norm) |pn| if (std.mem.eql(u8, pn, e.search_norm.?)) {
                    e.dup_of = k;
                    break;
                };
                if (e.dup_of != null) e.search_norm = e.search_norm; // (kept for phase 3's text)
            }
        }
        const gated = try gateReason(a, o, t.name, obj);
        const manual = gated == null and env.mode == .manual and !t.free and !approvals.alwaysAllowed(conversation, t.name);
        if (gated != null or manual) {
            switch (try askApproval(o, env, conversation, sink, id, t.name, args, obj, gated)) {
                .allow => {},
                .blocked => |b| {
                    sk.* = .{ .step = b, .text = b.text };
                    continue;
                },
            }
        }
        const subject = tool.str(obj, t.subject) orelse "";
        const start = if (subject.len > 0) try std.fmt.allocPrint(a, "{s} \u{201c}{s}\u{201d}", .{ t.verb, subject }) else t.verb;
        try sink.send(.{ .zinc = try std.json.Stringify.valueAlloc(a, .{ .type = "tool_start", .id = id, .name = t.name, .args = args, .description = tool.str(obj, "description") orelse "", .summary = start }, .{}) });
        std.debug.print("zn: tool {s} (conversation {s})\n", .{ t.name, conversation });
        e.arena = .init(o.arena.child_allocator);
        const ea = e.arena.allocator();
        e.id = id;
        e.args = args;
        e.ctx = .{ .arena = ea, .env = env.tenv, .conversation = conversation, .first_source = o.cites.next(), .turn = &o.cites, .reg = env.reg, .harness_warm = o.harness_warm, .prefetch = if (std.mem.eql(u8, t.name, "web_search")) env.tenv.prefetch else null };
        if (env.parallel) {
            e.prog = .{ .g = guard, .id = id };
            e.ctx.progress = Prog.progress;
            e.ctx.progress_ctx = &e.prog;
        }
        ap.* = true;
    }
    // Phase 2: run the approved calls, bounded; serial-flagged tools alone, in order.
    const cap = @max(1, @min(env.parallel_max, 4));
    var i: usize = 0;
    while (i < exs.len) {
        if (sink.isStopped()) {
            // a stop: what has not run yet is cancelled (its tool_start went out: same id)
            for (exs[i..], skip[i..], approved[i..], calls[i..]) |*e, *sk, ap, p| if (sk.* == null and ap) {
                sk.* = try cancelledStep(o, sink, e.id, p.name, p.arguments, .stop);
                e.arena.deinit();
            };
            break;
        }
        if (skip[i] != null or exs[i].dup_of != null) {
            i += 1;
            continue;
        }
        if (exs[i].t.serial) {
            exs[i].run();
            i += 1;
            continue;
        }
        // a batch of non-serial calls up to the bound (serial calls and skips break it)
        var j = i;
        while (j < exs.len and j - i < cap and skip[j] == null and exs[j].dup_of == null and !exs[j].t.serial) j += 1;
        if (j - i <= 1) {
            exs[i].run();
        } else {
            var threads: [8]?std.Thread = @splat(null);
            // only the threads we spawn; the rest run here if spawning fails
            for (exs[i..j], 0..) |*e, k| {
                threads[k] = std.Thread.spawn(.{}, Exec.run, .{e}) catch null;
                if (threads[k] == null) e.run();
            }
            for (threads[0 .. j - i]) |t| if (t) |th| th.join();
        }
        i = j;
    }
    // Phase 3 (this thread, call order): merge into the turn, report each end, free arenas.
    const out = try a.alloc(Called, calls.len);
    for (calls, exs, skip, out, approved, 0..) |p, *e, sk, *c, ap, ii| {
        _ = p;
        _ = ii;
        if (sk) |s| {
            c.* = s;
            continue;
        }
        if (e.dup_of) |d| {
            // answered from the earlier call in this round, already merged above
            var out2: std.ArrayList(u8) = .empty;
            try out2.appendSlice(a, "Already searched this turn; its results were");
            for (out[d].step.sources) |src| try out2.print(a, " [{d}]", .{src.n});
            try out2.appendSlice(a, ". Open one with fetch_url, or search with different words.");
            const step: Step = .{ .id = e.id, .name = e.t.name, .args = e.args, .ok = true, .summary = "Same search again", .ms = e.ms, .preview = try tool.clip(a, out2.items, 300), .text = out2.items, .description = tool.str(e.obj, "description") orelse "" };
            try sendEnd(a, sink, step);
            c.* = .{ .step = step, .text = out2.items };
            if (ap) e.arena.deinit();
            continue;
        }
        var raw = e.res;
        if (e.errname) |en| {
            raw = .{ .ok = false, .text = try std.fmt.allocPrint(a, "error: {s}", .{en}), .summary = en };
        }
        const res = try tool.intoTurn(&o.cites, a, raw);
        // intoTurn may hand back slices into the worker's arena (no renumbering): copy
        // everything the turn keeps into the turn arena before freeing that arena.
        const text = try a.dupe(u8, try tool.clip(a, res.text, env.tenv.max_result));
        const srcs = try a.alloc(tool.Source, res.sources.len);
        for (res.sources, srcs) |s, *d| {
            d.* = .{ .n = s.n, .title = try a.dupe(u8, s.title), .url = try a.dupe(u8, s.url), .domain = try a.dupe(u8, s.domain), .date = try a.dupe(u8, s.date), .icon = if (s.icon) |ic| try a.dupe(u8, ic) else null };
        }
        const files = try a.alloc(tool.FileOut, res.files.len);
        for (res.files, files) |s, *d| d.* = .{ .name = try a.dupe(u8, s.name), .url = try a.dupe(u8, s.url) };
        var step: Step = .{ .id = e.id, .name = e.t.name, .args = e.args, .ok = res.ok, .summary = try a.dupe(u8, res.summary), .ms = e.ms, .preview = try a.dupe(u8, try tool.clip(a, if (res.preview.len > 0) res.preview else text, 300)), .description = tool.str(e.obj, "description") orelse "" };
        step.text = text;
        step.sources = srcs;
        step.files = files;
        o.next_source = o.cites.next();
        if (std.mem.eql(u8, e.t.name, "web_search")) for (srcs) |src| try o.allowUrl(src.url);
        if (e.t.untrusted) o.tainted = true;
        try sendEnd(a, sink, step);
        c.* = .{ .step = step, .text = text };
        e.arena.deinit();
    }
    return out;
}

/// What the last step says when it still called a tool (finish "length").
const limit_note = "\n\n[Stopped: the step limit was reached before this tool call ran. Say continue to go on.]";

/// The ids end in an open <think> (an empty answer after the last tool turns, or a reply
/// cut in its thinking): </think> closes it, as the chat template writes a stored reply
/// (thinking off: the prompt has "<think></think>" already).
fn closeThink(a: std.mem.Allocator, tok: *const bpe.Tokenizer, thinking: bool, ids: []const u32) ![]const u32 {
    if (!thinking) return ids;
    const e = tok.special_to_id.get("</think>") orelse return ids;
    return std.mem.concat(a, u32, &.{ ids, &.{e} });
}

/// Where a reply's ids stop when none of its calls run: before its first <tool_call>
/// after the reasoning (none: all of them).
fn beforeCalls(tok: *const bpe.Tokenizer, r: StepOut) usize {
    const open = tok.special_to_id.get("<tool_call>") orelse return r.ids.len;
    return std.mem.indexOfScalarPos(u32, r.ids, @min(r.reasoning, r.ids.len), open) orelse r.ids.len;
}

/// Where they stop when its calls ran: before a <tool_call> the cut left unclosed.
fn beforeOpenCall(tok: *const bpe.Tokenizer, r: StepOut) usize {
    const open = tok.special_to_id.get("<tool_call>") orelse return r.ids.len;
    const close = tok.special_to_id.get("</tool_call>") orelse return r.ids.len;
    const from = @min(r.reasoning, r.ids.len);
    var at: ?usize = null;
    for (r.ids[from..], from..) |id, k| {
        if (id == open) at = k else if (id == close) at = null;
    }
    return at orelse r.ids.len;
}

/// Why a call is not run: answer now (an answer follows), the step limit or a stop (the
/// turn ends).
const Cut = enum {
    answer_now,
    limit,
    stop,
    repeat,
    doom,
    fn summary(c: Cut) []const u8 {
        return switch (c) {
            .answer_now => "Cancelled by the user",
            .limit => "Not run (step limit)",
            .stop => "Stopped by the user",
            .repeat => "Not run (repeated call)",
            .doom => "Not run (repeated failure)",
        };
    }
    fn text(c: Cut) []const u8 {
        return switch (c) {
            .answer_now => "Cancelled by the user (answer now): the call was not run. Answer with what you have.",
            .limit => "Not run: the step limit was reached before this call ran.",
            .stop => "Stopped by the user: the call was not run.",
            .repeat => "Not run: the same call came earlier in this reply; its result is above.",
            .doom => "Not run: the same call failed three times in a row, so the turn stopped.",
        };
    }
};

/// A call that is not run, as a step (its tool turn tells the model so). `id_in`: the id
/// its tool_start already carried, else a new one.
fn cancelledStep(o: *Outcome, sink: Sink, id_in: ?[]const u8, name: []const u8, arguments: []const u8, why: Cut) !Called {
    const a = o.arena.allocator();
    var idb: [approvals.id_len]u8 = undefined;
    const id = id_in orelse try a.dupe(u8, approvals.nextId(&idb));
    const args: Value = std.json.parseFromSliceLeaky(Value, a, arguments, .{}) catch .{ .object = .empty };
    const step: Step = .{ .id = id, .name = name, .args = args, .ok = false, .summary = why.summary(), .ms = 0, .preview = "", .text = why.text() };
    try sendEnd(a, sink, step);
    return .{ .step = step, .text = step.text };
}

pub fn callOne(o: *Outcome, env: Env, conversation: []const u8, name: []const u8, arguments: []const u8, ask: bool, sink: Sink) !Called {
    return callOneFlag(o, env, conversation, name, arguments, ask, sink, null, null);
}

fn callOneFlag(o: *Outcome, env: Env, conversation: []const u8, name: []const u8, arguments: []const u8, ask: bool, sink: Sink, cut: ?Cut, stream: ?StreamCtx) !Called {
    if (cut) |why| return cancelledStep(o, sink, null, name, arguments, why);
    const a = o.arena.allocator();
    const t = env.reg.find(name) orelse return error.NoSuchTool;
    const args0: Value = std.json.parseFromSliceLeaky(Value, a, arguments, .{}) catch .{ .object = .empty };
    if (env.harness) if (try schemaProblem(a, env, name, args0)) |problem| {
        const names = try availableNames(a, env, null);
        return schemaStep(o, sink, name, arguments, problem, names);
    };
    var idb: [approvals.id_len]u8 = undefined;
    const id = try a.dupe(u8, approvals.nextId(&idb));
    const args: Value = args0;
    const obj = if (args == .object) args.object else std.json.ObjectMap.empty;
    var step: Step = .{ .id = id, .name = t.name, .args = args, .ok = false, .summary = "", .ms = 0, .preview = "", .description = tool.str(obj, "description") orelse "" };

    const gated = try gateReason(a, o, t.name, obj);
    const manual = gated == null and env.mode == .manual and !t.free and !approvals.alwaysAllowed(conversation, t.name);
    if (ask and (gated != null or manual)) {
        switch (try askApproval(o, env, conversation, sink, id, t.name, args, obj, gated)) {
            .allow => {},
            .blocked => |b| return .{ .step = b, .text = b.text },
        }
    }
    const subject = tool.str(obj, t.subject) orelse "";
    const start = if (subject.len > 0) try std.fmt.allocPrint(a, "{s} \u{201c}{s}\u{201d}", .{ t.verb, subject }) else t.verb;
    try sink.send(.{ .zinc = try std.json.Stringify.valueAlloc(a, .{ .type = "tool_start", .id = id, .name = t.name, .args = args, .description = step.description, .summary = start }, .{}) });
    std.debug.print("zn: tool {s} (conversation {s})\n", .{ t.name, conversation });
    const t0 = nowMs();
    var ctx: tool.Ctx = .{ .arena = a, .env = env.tenv, .conversation = conversation, .first_source = o.next_source, .turn = &o.cites, .reg = env.reg, .harness_warm = o.harness_warm, .prefetch = if (std.mem.eql(u8, t.name, "web_search")) env.tenv.prefetch else null };
    // Function scope: ctx.progress_ctx points at prog for the whole call
    // (a block-local would dangle once the tool runs).
    var g: SinkGuard = .{ .sink = sink };
    var prog: Prog = .{ .g = &g, .id = id };
    if (env.parallel) { // harness only (agent sets parallel from turn mode): progress lines + first-byte retry in the tool
        ctx.progress = Prog.progress;
        ctx.progress_ctx = &prog;
    }
    // Streaming (serial path only, caller-gated): created here, begun lazily
    // on the worker at the first emitted byte. run_code emits its result's
    // prefix live on both paths (one-shot and warm shells).
    var streamer: ?*Streamer = null;
    if (env.prefill != null and stream != null) {
        const sc = stream.?;
        const pp: *?*Streamer = sc.pending;
        const first = pp.* == null;
        const header2 = [_]Seg{ .{ .text = "<|im_end|>\n", .special = true }, .{ .text = "<|im_start|>tool\n", .special = true } };
        const header1 = [_]Seg{.{ .text = "<|im_start|>tool\n", .special = true }};
        const header: []const Seg = if (first) &header2 else &header1;
        // after a rollback pp.* is null again: base is the step history (item 4)
        const base = if (pp.*) |p| p.ids.items else sc.history;
        if (Streamer.init(env, base, header, pp.*, a) catch null) |s| {
            streamer = s;
            ctx.emit = .{ .ctx = s, .f = Streamer.put };
            pp.* = s;
        }
    }
    // the grow ticket's slot is free while the tool runs (item 6)
    if (env.prefill) |pf| if (pf.release_for_tool) |rel| rel(pf.ctx);
    // Worker started: failure to merge/clip must join it and roll back, never
    // free its buffers under a running thread (freeStreamers also joins).
    errdefer if (streamer) |s| {
        _ = s.join();
        if (s.began()) env.prefill.?.rollback(env.prefill.?.ctx);
    };
    const raw: tool.Result = t.call(t, &ctx, obj) catch |e| .{ .ok = false, .text = try std.fmt.allocPrint(a, "error: {s}", .{@errorName(e)}), .summary = @errorName(e) };
    const res = try tool.intoTurn(&o.cites, a, raw); // one number per page across the turn
    const text = try tool.clip(a, res.text, env.tenv.max_result);
    if (streamer) |s| {
        s.finish(text, env.tenv.max_result);
        if (s.isBad()) {
            env.prefill.?.rollback(env.prefill.?.ctx);
            if (stream) |sc| sc.pending.* = null; // next call re-bases on history
        }
    }
    step.ok = res.ok;
    step.summary = res.summary;
    step.ms = nowMs() - t0;
    step.preview = try tool.clip(a, if (res.preview.len > 0) res.preview else text, 300);
    step.text = text;
    step.sources = res.sources;
    step.files = res.files;
    o.next_source = o.cites.next();
    if (std.mem.eql(u8, t.name, "web_search")) for (res.sources) |src| try o.allowUrl(src.url);
    if (t.untrusted) o.tainted = true;
    try sendEnd(a, sink, step);
    return .{ .step = step, .text = text };
}

fn sendEnd(a: std.mem.Allocator, sink: Sink, s: Step) !void {
    try sink.send(.{ .zinc = try std.json.Stringify.valueAlloc(a, .{ .type = "tool_end", .id = s.id, .ok = s.ok, .summary = s.summary, .ms = s.ms, .preview = s.preview, .sources = s.sources, .files = s.files, .description = s.description }, .{}) });
}

test {
    _ = @import("loop_test.zig");
    _ = @import("loop_limit_test.zig");
}
