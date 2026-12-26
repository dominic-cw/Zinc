//! zn's tool loop behind /v1/chat/completions and the conversations API (docs/29).
//! chatTurn is the one entry: request in, events out through a Sink, the turn back.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const http = @import("http.zig");
const reqlog = @import("reqlog.zig");
const ctx_limit = @import("ctx_limit.zig");
const grammar_req = @import("../tok/grammar_req.zig");
const stream_decoder = @import("../tok/stream_decoder.zig");
const bpe = @import("../tok/bpe.zig");
const tools = @import("../tools/tools.zig");
const prefetch = @import("agent_input.zig");
const Image = @import("../engine/session.zig").Image;
const engine = @import("../engine/model.zig");
const zstats = @import("stats.zig");
const stops = @import("stops.zig");
const shutdown = @import("../sys/shutdown.zig");
const conv_ids = @import("conv_ids.zig");
const chat = @import("../tok/chat.zig");
const agent_api = @import("agent_api.zig");
const turn_mode = @import("turn_mode.zig");
const think_req = @import("think_req.zig");
const repeat_guard = @import("../tok/repeat_guard.zig");
const think_level = @import("../tok/think_level.zig");
const sampler = @import("../tok/sampler.zig");
const loop = tools.loop;
const Value = std.json.Value;

pub const Request = struct {
    /// A chat request body in `api`'s shape: messages, tools?, tool_choice?, sampling.
    body: []const u8,
    /// Anthropic and Responses: their server-tool entries pick the tools (agent_api.zig).
    api: chat.Api = .openai,
    /// Names the workspace and the approvals; "" makes a fresh one for this turn.
    conversation: []const u8 = "",
    /// File ids from POST /zinc/files, for the last user message.
    attachments: []const []const u8 = &.{},
    /// The client's socket: the turn stops when it leaves (keep-alives go through sink.tick).
    fd: ?libc.fd_t = null,
    /// Untrusted content is already in the conversation (earlier turns' pages and files).
    tainted: bool = false,
    /// The stored history `body` came from: its replies' own ids go in (conv_ids.zig).
    msgs: []const Value = &.{},
    /// Put tools.guard first; false: the body's system prompt has it (ZInC's chats).
    guard: bool = true,
    /// Turn kind (turn_mode.zig): harness turns prefetch pasted URLs; API turns never do.
    mode: turn_mode.Mode = .api,
    /// API opt-in to built-ins: none (client tools only, no guard), search_only, all.
    /// A harness turn ignores this (the conversation's tools switch decides).
    tools_opt: turn_mode.ApiTools = .none,
    /// API opt-in to Zinc Auto thinking (X-Zinc-Think: auto); harness turns always may.
    think_auto: bool = false,
    /// AGENTS.md/CLAUDE.md project instructions are in the prompt: the turn
    /// starts tainted (the injection gate in loop.zig).
    project_instructions: bool = false,
};

/// Whether this /v1/chat/completions request runs zn's tools: only on an explicit opt-in
/// (turn_mode.classify: "zinc_tools": true, X-Zinc-Tools, or a web_search server-tool entry).
pub fn wants(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8) bool {
    if (cfg.tools == null) return false;
    // an arena: classify parses leaky; alloc is the request arena and dies with it
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    return wantsTurn(cfg, turn_mode.classify(arena.allocator(), req));
}

/// wants, for a request classified already.
pub fn wantsTurn(cfg: http.ServerConfig, t: turn_mode.Turn) bool {
    return cfg.tools != null and t.tools != .none;
}

/// This API request's opt-in (above), for chatTurn's gating.
pub fn optIn(alloc: std.mem.Allocator, req: []const u8) turn_mode.ApiTools {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    return turn_mode.classify(arena.allocator(), req).tools;
}

/// This API request's Auto-thinking opt-in (X-Zinc-Think: auto), for chatTurn.
pub fn thinkOptIn(alloc: std.mem.Allocator, req: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    return turn_mode.classify(arena.allocator(), req).think_auto;
}

/// This request's turn mode (turn_mode.zig), for chatTurn's gating.
pub fn modeOf(alloc: std.mem.Allocator, req: []const u8) turn_mode.Mode {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    return turn_mode.classify(arena.allocator(), req).mode;
}

/// Built-ins a `search_only` opt-in may add: web search and fetch only.
fn webOnlyTool(name: []const u8) bool {
    return std.mem.eql(u8, name, "web_search") or std.mem.eql(u8, name, "fetch_url");
}

/// The body opts in to web search only (a server-tool entry, no "zinc_tools": true).
fn webSearchOnly(root: std.json.ObjectMap) bool {
    if (root.get("zinc_tools")) |v| if (v == .bool and v.bool) return false;
    const list = root.get("tools") orelse return false;
    if (list != .array) return false;
    for (list.array.items) |t| if (turn_mode.isServerToolEntry(t)) return true;
    return false;
}

/// withTools' opt-in from the body alone (zn's own tools / tests, no HTTP head).
fn bodyOptIn(root: std.json.ObjectMap) turn_mode.ApiTools {
    if (root.get("zinc_tools")) |v| if (v == .bool and v.bool) return .all;
    return if (webSearchOnly(root)) .search_only else .none;
}

/// One turn with zn's tools: pasted URLs and attachments into the last user message, the
/// built-ins beside the request's tools, then the loop. The caller holds the model
/// (http.lockModel, or the seat /v1 routes take) and deinits the outcome.
pub fn chatTurn(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: Request, sink: loop.Sink) !loop.Outcome {
    const rt = cfg.tools orelse return error.ToolsOff;
    const tok = cfg.tokenizer orelse return error.NoTokenizer;
    var o: loop.Outcome = .{ .arena = .init(alloc) };
    errdefer o.deinit();
    const a = o.arena.allocator();
    o.tainted = req.tainted;
    const root_v = std.json.parseFromSliceLeaky(Value, a, req.body, .{}) catch return error.InvalidRequest;
    if (root_v != .object) return error.InvalidRequest;
    var root = root_v.object;
    const conv = if (req.conversation.len > 0) req.conversation else try freshId(a, cfg.io);
    var env: loop.Env = .{ .tok = tok, .gen = undefined, .reg = &rt.reg, .tenv = &rt.env, .mode = tools.settings.get().mode, .max_steps = rt.max_steps, .parallel = req.mode == .harness, .doom_guard = turn_mode.features(.{ .mode = req.mode }).doom_guard, .harness = turn_mode.features(.{ .mode = req.mode }).harness };
    var list: []Value = undefined;
    if (req.api == .openai) {
        // harness only: an API turn renders exactly what the client sent (no prefetch)
        if (req.mode == .harness) try prefetch.input(a, env, &o, &root, conv, req.attachments, sink);
        const sub = try a.create(tools.tool.Registry);
        sub.* = .{ .gpa = a };
        const opt: turn_mode.ApiTools = if (req.mode == .harness) .all else blk: {
            if (req.tools_opt != .none) break :blk req.tools_opt;
            break :blk bodyOptIn(root);
        };
        const add_guard = req.guard and (req.mode == .harness or opt != .none);
        list = try withToolsOpt(a, rt, &root, sub, add_guard, opt);
        env.reg = sub; // a client tool named like a built-in goes back to the client
    } else { // the entry binds only the free web tools (prepare refuses .all): consent
        // rides the entry and free tools skip approval anyway; settings mode stays.
        const p = try agent_api.prepare(a, req.api, rt, &root, if (req.tools_opt != .none) req.tools_opt else bodyOptIn(root));
        env.reg = p.reg;
        list = p.list;
    }
    const merged: Value = .{ .array = std.json.Array.fromOwnedSlice(a, list) };
    // warm run_code shell ahead of generation (warm.zig): harness turns only —
    // keyed on the turn mode (turn_mode.features), never on the conversation id:
    // /v1 turns each took one of the 4 shells for 10 min while harness turns fell
    // back to one-shot. API turns stay faithful to the client (one-shot runs).
    if (turn_mode.features(.{ .mode = req.mode }).builtin_tools and req.mode == .harness and hasTool(list, "run_code") and env.reg.find("run_code") != null) {
        if (rt.env.warm) |pool| if (rt.env.store) |store| if (store.workspace(a, conv)) |work| pool.prepare(conv, work, .{}) else |_| {};
    }
    o.harness_warm = turn_mode.features(.{ .mode = req.mode }).builtin_tools and req.mode == .harness;
    const body = try std.json.Stringify.valueAlloc(a, Value{ .object = root }, .{});

    var prompt = try http.promptIds(alloc, tok, req.api, body, cfg.chat);
    defer prompt.deinit(alloc);
    if (req.msgs.len > 0) {
        const ids = try alloc.dupe(u32, try conv_ids.spliceTok(a, tok, prompt.ids, req.msgs));
        alloc.free(prompt.ids);
        prompt.ids = ids;
    }
    var vis = try http.withImages(alloc, cfg, tok, &prompt);
    defer if (vis) |*v| v.deinit(alloc);
    var gp = http.parseGenParams(alloc, body, cfg.max_tokens, cfg.default_sample);
    // sampling by turn mode: harness fills unset fields from generation_config over
    // the Qwen defaults (presence 0 with tools); an API turn keeps the client's own.
    const feats = turn_mode.features(.{ .mode = req.mode, .tools = req.tools_opt });
    gp.sample = think_req.withPresence(http.applySample(gp.sample, cfg.default_sample, prompt.thinking, true, feats), gp.sample.given, tok, root, prompt.thinking, feats.zinc_defaults, think_req.envPresence());
    var stop_buf: [stops.max_stops][]const u8 = undefined;
    gp.stops = try stops.parse(root, &stop_buf);
    if (try ctx_limit.budget(root, prompt.ids.len, http.contextSize(cfg))) |b| gp.max_tokens = @min(gp.max_tokens, b);
    var gen: Gen = .{ .gpa = alloc, .cfg = cfg, .tok = tok, .root = root, .api = req.api, .tools = list, .head_tools = list.len, .images = if (vis) |v| v.images else &.{}, .gp = gp, .fd = req.fd, .thinking = prompt.thinking, .seed = gp.seed orelse cfg.fresh_seed(cfg.io), .reg = env.reg, .turn = .{ .mode = req.mode, .api = req.api, .think_auto = req.think_auto }, .guard_repeat = feats.repeat_guard };
    defer gen.releaseHeld();
    var e = env;
    e.gen = .{ .ctx = &gen, .step = Gen.step };
    // streamed prefill is harness-only (item 7): /v1 opt-in turns stay faithful
    const harness_turn = turn_mode.features(.{ .mode = req.mode }).zinc_prompt or req.mode == .harness;
    if (harness_turn) e.prefill = .{ .ctx = &gen, .begin = Gen.pfBegin, .try_begin = Gen.pfTryBegin, .feed = Gen.pfFeed, .finish = Gen.pfFinish, .release_for_tool = Gen.pfReleaseForTool, .rollback = Gen.pfRollback };
    // zn chat against a server says when its prompt carries AGENTS.md/CLAUDE.md
    // (the server cannot tell them from a user's own system text); it can only
    // add taint, so the client's word is safe to take
    const zpi = root.get("zinc_project_instructions");
    const project = req.project_instructions or (zpi != null and zpi.? == .bool and zpi.?.bool);
    try loop.runInto(&o, e, .{ .prompt = prompt.ids, .thinking = prompt.thinking, .tools = merged, .conversation = conv, .user = try think_level.typedUser(a, root), .project_instructions = project }, sink);
    return o;
}

/// The guard first (if `guard`), the built-ins after the request's own tools (a client tool
/// of the same name wins); a server-tool entry ({"type":"web_search"}) brings web_search and
/// fetch_url only. Returns the merged list, also put in `root`; `added` gets the built-ins in it.
fn withTools(a: std.mem.Allocator, rt: *const tools.Runtime, root: *std.json.ObjectMap, added: ?*tools.tool.Registry, guard: bool) ![]Value {
    return withToolsOpt(a, rt, root, added, guard, bodyOptIn(root.*));
}

fn withToolsOpt(a: std.mem.Allocator, rt: *const tools.Runtime, root: *std.json.ObjectMap, added: ?*tools.tool.Registry, guard: bool, opt: turn_mode.ApiTools) ![]Value {
    const do_guard = guard and opt != .none;
    if (do_guard) try tools.guard.inject(a, root);
    var list: std.ArrayList(Value) = .empty;
    if (root.get("tools")) |t| if (t == .array) for (t.array.items) |x| if (!turn_mode.isServerToolEntry(x)) try list.append(a, x);
    if (opt != .none) for (try rt.reg.values(a), rt.reg.list.items) |b, t| {
        const name = t.name;
        if (opt == .search_only and !webOnlyTool(name)) continue;
        if (hasTool(list.items, name)) continue;
        try list.append(a, b);
        if (added) |r| try r.add(t);
    };
    try root.put(a, "tools", .{ .array = std.json.Array.fromOwnedSlice(a, list.items) });
    return list.items;
}

/// A chat's `body` as chatTurn renders it (tools; its system prompt has the guard; no pasted
/// URLs or attachments), for a prefix that matches its prompts.
pub fn toolBody(a: std.mem.Allocator, cfg: http.ServerConfig, body: []const u8) ![]const u8 {
    const rt = cfg.tools orelse return body;
    const v = try std.json.parseFromSliceLeaky(Value, a, body, .{});
    if (v != .object) return error.InvalidRequest;
    var root = v.object;
    _ = try withToolsOpt(a, rt, &root, null, false, .all);
    return std.json.Stringify.valueAlloc(a, Value{ .object = root }, .{});
}

pub fn hasTool(list: []const Value, name: []const u8) bool {
    for (list) |t| {
        if (t != .object) continue;
        const f = t.object.get("function") orelse t;
        const n = if (f == .object) f.object.get("name") orelse continue else continue;
        if (n == .string and std.mem.eql(u8, n.string, name)) return true;
    }
    return false;
}

fn freshId(a: std.mem.Allocator, io: ?std.Io) ![]const u8 {
    return std.fmt.allocPrint(a, "chat-{x:0>16}", .{http.freshSeed(io)});
}

/// One generation on the server's sessions (slots, scheduler or the single session).
const Gen = struct {
    gpa: std.mem.Allocator,
    cfg: http.ServerConfig,
    tok: *const bpe.Tokenizer,
    root: std.json.ObjectMap,
    api: chat.Api = .openai,
    tools: []const Value,
    images: []const Image,
    gp: http.ReqGenParams,
    fd: ?libc.fd_t,
    reg: ?*const tools.tool.Registry = null,
    turn: turn_mode.Turn = .{},
    /// How many of `tools` are the head; the rest is the loaded tail, rebuilt
    /// (not re-appended) each step so steps never duplicate it.
    head_tools: usize = 0,
    thinking: bool,
    seed: u64,
    /// The repeat guard (turn_mode.features): a looping reply ends (an API turn: length).
    guard_repeat: bool = false,
    n: u64 = 0,
    fit: ?usize = null, // the fit count of a refused step (Session.last_fit)
    // streaming prefill (loop.Prefiller, harness turns only): serial mode
    // holds its session across the tool run; scheduler mode holds a grow
    // ticket whose slot is released while the tool runs (item 6).
    held_ss: ?*engine.Session = null,
    held_slot: ?usize = null, // slots index when held_ss came from pickFreeIndex
    stream_full: std.ArrayList(u32) = .empty,
    stream_at: usize = 0,
    stream_fixed: [3]usize = .{ 0, 0, 0 },
    stream_fed: usize = 0,
    grow_t: ?*@import("lane.zig").Ticket = null,
    grow_released: bool = false, // parked while the tool runs; pfFinish/step take it back
    grow_park_pending: bool = false, // release_for_tool fired before any ticket existed

    fn releaseHeld(g: *Gen) void {
        if (g.grow_t != null) {
            if (g.grow_released) g.reacquire() catch {}; // slot back, then cancel
            g.cancelGrow();
        }
        g.doneHeld();
        if (g.stream_full.capacity > 0) {
            g.stream_full.deinit(g.gpa);
            g.stream_full = .empty;
        }
    }

    fn doneHeld(g: *Gen) void {
        const ss = g.held_ss orelse return;
        if (ss.stream.active) ss.rollbackStream();
        if (g.held_slot) |i| {
            if (g.cfg.slots) |sl| sl.release(i);
        } else http.doneWith(g.cfg);
        g.held_ss = null;
        g.held_slot = null;
    }

    fn cancelGrow(g: *Gen) void {
        const t = g.grow_t orelse return;
        g.grow_t = null;
        const ga = if (g.cfg.scheduler) |s| s.gpa else g.gpa;
        if (g.grow_released) {
            t.take();
            if (t.parked and !t.slot_released) {
                // the park never landed (parkGrows has not run): cancel it
                // here and take the normal rollback path below
                t.parked = false;
                t.want_back = false;
                t.lock.unlock();
            } else if (t.parked and t.slot_released) {
                // truly parked: retire without touching any slot, and set
                // cancel too, so a tick that re-admits it finishes it at
                // once instead of leaving it live (unparkGrows' error path
                // made the same retire; finish() on a released slot would
                // touch another request's session)
                t.want_back = true;
                t.cancel.store(true, .release);
                t.lock.unlock();
                g.waitGrow(t);
                ga.destroy(t);
                g.grow_released = false;
                return;
            } else {
                t.lock.unlock(); // already back on a slot: normal rollback
            }
        }
        t.take();
        t.rollback = true;
        t.lock.unlock();
        t.cancel.store(true, .release);
        g.waitGrow(t);
        ga.destroy(t);
        g.grow_released = false;
    }

    fn waitGrow(g: *Gen, t: *@import("lane.zig").Ticket) void {
        const io = if (g.cfg.scheduler) |s| s.io else if (g.cfg.io) |i| i else return;
        while (true) {
            t.take();
            const done = t.done;
            t.lock.unlock();
            if (done) return;
            std.Io.sleep(io, .fromMicroseconds(200), .awake) catch return;
        }
    }

    fn schedGpa(g: *Gen) std.mem.Allocator {
        return if (g.cfg.scheduler) |s| s.gpa else g.gpa;
    }

    /// loop.Prefiller.try_begin: begin without blocking the tool thread.
    fn pfTryBegin(ctx: *anyopaque, a: std.mem.Allocator, history: []const u32, header: []const loop.Seg) anyerror!void {
        const g: *Gen = @ptrCast(@alignCast(ctx));
        const h = try g.tok.encodeSegments(a, header);
        defer a.free(h);
        const prompt = try std.mem.concat(a, u32, &.{ history, h });
        defer a.free(prompt);
        if (g.cfg.scheduler) |s| {
            const ga = s.gpa;
            const t = try ga.create(@import("lane.zig").Ticket);
            // One owner per allocation: errdefers own t and owned0 until a
            // path below hands them over (the scheduler's retire, or
            // cancelGrow destroying t). On the timeout path cancelGrow has
            // destroyed t, so disarm the t errdefer before returning.
            var t_owned = true;
            errdefer if (t_owned) ga.destroy(t);
            const owned0 = try ga.dupe(u32, prompt);
            var owned0_owned = true;
            errdefer if (owned0_owned) ga.free(owned0);
            t.* = .{ .prompt = owned0, .images = g.images, .max_tokens = 0, .stop_id = null, .params = .{}, .prng = .init(0), .grow_mode = true };
            g.grow_t = t;
            s.queue.submit(s.queue.ctx, t);
            var spins: u32 = 0;
            while (!t.admitted.load(.acquire)) {
                t.take();
                const done = t.done;
                const err = t.err;
                t.lock.unlock();
                if (done or err != null) break;
                if (spins >= 200) {
                    // cancelGrow owns t now (it destroys it); the scheduler
                    // owns nothing yet, so owned0 is still ours to free.
                    g.cancelGrow();
                    t_owned = false;
                    return error.StreamRefused;
                }
                spins += 1;
                std.Io.sleep(s.io, .fromMicroseconds(100), .awake) catch {};
            }
            t.take();
            const err = t.err;
            const started = t.start;
            const admitted = t.admitted.load(.acquire);
            t.lock.unlock();
            if (err) |e| {
                // Never admitted: errdefers free t and owned0; clear grow_t
                // so no later cancelGrow touches the freed ticket.
                g.grow_t = null;
                return e;
            }
            if (!admitted) {
                g.grow_t = null;
                return error.StreamRefused;
            }
            // Admitted: begin() already copied owned0 into t.owned (the
            // scheduler's retire frees t.owned, never owned0), so free
            // owned0 here; the scheduler owns t from here on.
            owned0_owned = false;
            ga.free(owned0);
            t_owned = false;
            // the tool is already running (release_for_tool fired before this
            // ticket existed): park at once, so the slot is not held for the run
            if (g.grow_park_pending) {
                g.grow_park_pending = false;
                s.releaseGrow(t);
                g.grow_released = true;
            }
            g.stream_fed += prompt.len -| started;
            return;
        }
        if (g.held_ss == null and g.cfg.slots == null and g.cfg.loaded_model == null) return error.StreamRefused;
        const picked = g.held_ss == null;
        const ss = if (picked) try g.pickFree(prompt) else g.held_ss.?;
        if (picked) g.held_ss = ss;
        ss.images = g.images;
        errdefer {
            if (ss.stream.active) ss.rollbackStream();
            if (picked) g.doneHeld(); // release on EVERY failure path (item 2)
        }
        g.stream_full.clearRetainingCapacity();
        g.stream_at = 0;
        const part = try ss.beginStream(prompt);
        g.stream_fed += prompt.len - ss.stream.start;
        g.stream_fixed = ss.marks(prompt, ss.stream.start, part);
        try g.stream_full.appendSlice(g.gpa, prompt);
        g.stream_at = ss.stream.start;
    }

    fn pickFree(g: *Gen, prompt: []const u32) !*engine.Session {
        if (g.cfg.loaded_model) |lm| {
            lm.images = g.images;
            return lm;
        }
        const sl = g.cfg.slots orelse return error.StreamRefused;
        const idx = sl.pickFreeIndex(prompt, g.images) catch return error.StreamRefused;
        g.held_slot = idx;
        sl.active = idx;
        return &sl.sessions[idx].?;
    }

    fn pfBegin(ctx: *anyopaque, a: std.mem.Allocator, history: []const u32, header: []const loop.Seg) anyerror!void {
        return pfTryBegin(ctx, a, history, header);
    }

    fn pfFeed(ctx: *anyopaque, a: std.mem.Allocator, ids: []const u32) anyerror!void {
        const g: *Gen = @ptrCast(@alignCast(ctx));
        g.stream_fed += ids.len;
        if (g.grow_t) |t| {
            // main's model: the slot comes back at the first output (and on
            // each feed), so prefilling overlaps the rest of the tool run;
            // park only while the tool is silent (release_for_tool, above)
            const ga = g.schedGpa();
            if (g.grow_released) try g.reacquire();
            t.take();
            defer t.lock.unlock();
            try t.grow.appendSlice(ga, ids);
            return;
        }
        const ss = g.held_ss orelse return error.NotStreaming;
        try g.stream_full.appendSlice(g.gpa, ids);
        _ = a;
        var at = g.stream_at;
        while (at < g.stream_full.items.len) {
            const img: ?usize = if (ss.images.len > 0) ss.images[0].start else null;
            const mk = ss.nextMark(g.stream_full.items, at, g.stream_fixed, img);
            if (mk == 0 or mk > g.stream_full.items.len) {
                try ss.feedStream(g.stream_full.items[at..]);
                at = g.stream_full.items.len;
                break;
            }
            try ss.feedStream(g.stream_full.items[at..mk]);
            ss.share(g.stream_full.items, if (std.mem.indexOfScalar(usize, &g.stream_fixed, mk) == null) .periodic else .marked);
            at = mk;
        }
        g.stream_at = at;
    }

    fn pfReleaseForTool(ctx: *anyopaque) void {
        const g: *Gen = @ptrCast(@alignCast(ctx));
        const s = g.cfg.scheduler orelse return;
        // No ticket yet (the streamer begins lazily at the first emitted byte,
        // after this fires): arm the park for pfTryBegin, which creates the
        // ticket and parks it before feeding anything.
        const t = g.grow_t orelse {
            g.grow_park_pending = true;
            return;
        };
        if (g.grow_released) return;
        s.releaseGrow(t);
        g.grow_released = true;
    }

    fn reacquire(g: *Gen) !void {
        const t = g.grow_t orelse return;
        const s = g.cfg.scheduler orelse return;
        try s.reacquireGrow(t);
        g.grow_released = false;
    }

    fn pfFinish(ctx: *anyopaque, a: std.mem.Allocator, trailer: []const loop.Seg) anyerror!void {
        const g: *Gen = @ptrCast(@alignCast(ctx));
        const ids = try g.tok.encodeSegments(a, trailer);
        defer a.free(ids);
        if (g.grow_t) |t| {
            g.stream_fed += ids.len;
            if (g.grow_released) try g.reacquire();
            const ga = g.schedGpa();
            t.take();
            try t.grow.appendSlice(ga, ids);
            t.grow_done = true;
            t.lock.unlock();
            g.waitGrow(t);
            t.take();
            const err = t.err;
            t.lock.unlock();
            g.grow_t = null;
            ga.destroy(t);
            g.grow_released = false;
            if (err) |e| return e;
            return;
        }
        const ss = g.held_ss orelse return error.NotStreaming;
        try pfFeed(@ptrCast(g), a, ids);
        try ss.endStream(g.stream_full.items);
    }

    fn pfRollback(ctx: *anyopaque) void {
        const g: *Gen = @ptrCast(@alignCast(ctx));
        g.stream_fed = 0;
        g.grow_park_pending = false;
        if (g.grow_t != null) {
            g.cancelGrow();
            return;
        }
        g.doneHeld();
        g.stream_full.clearRetainingCapacity();
        g.stream_at = 0;
    }

    fn step(ctx: *anyopaque, a: std.mem.Allocator, prompt: []const u32, choice: loop.Choice, sink: loop.Sink) anyerror!loop.StepOut {
        const g: *Gen = @ptrCast(@alignCast(ctx));
        // Refresh the offered tools from their registry: loading a deferred
        // tool appends its full schema after the head (the head itself is
        // unchanged), so the grammar and the parser see the real schema.
        if (g.reg) |reg| g.tools = refreshTools(a, g.tools, g.head_tools, reg);
        const fresh = g.held_ss == null and g.grow_t == null;
        const lm = if (fresh) try http.sessionFor(g.cfg, prompt, g.images) else b: {
            if (g.grow_t) |t| {
                g.reacquire() catch {};
                _ = t;
            }
            g.held_ss.?.images = g.images;
            break :b g.held_ss.?;
        };
        defer if (fresh) http.doneWith(g.cfg);
        defer lm.images = &.{};
        lm.limit = g.cfg.gen_limit; // a held session too (sessionFor sets a fresh one's)
        lm.prng = .init(g.seed +% g.n);
        g.n += 1;
        var root = try g.root.clone(a);
        switch (choice) {
            .request => {},
            .auto => try root.put(a, "tool_choice", .{ .string = "auto" }),
            .none => try root.put(a, "tool_choice", .{ .string = "none" }),
        }
        const eos = lm.model.cfg.eos_token_id;
        const im_end = g.tok.special_to_id.get("<|im_end|>");
        const active = if (g.cfg.grammar) try grammar_req.start(g.gpa, g.tok, g.cfg.grammar_vocab, lm.model.cfg.vocab_size, g.api, root, g.tools, g.thinking, .{ im_end orelse eos, eos }) else null;
        lm.constraint = if (active) |x| &x.c else null;
        defer {
            lm.constraint = null;
            if (active) |x| x.deinit(g.gpa);
        }
        // keep-alives between prefill chunks: the sink's tick (it also sees a client that left)
        var hook_sink = sink;
        if (g.fd) |f| http.armWire(f); // not reset after: sent early headers commit the status
        if (sink.tick != null) lm.st.chunk_hook = .{ .ctx = @ptrCast(&hook_sink), .f = Live.ping };
        defer lm.st.chunk_hook = null;
        var usage: engine.Session.GenerationUsage = .{ .begin_ns = engine.Session.monoNs() }; // (ttft: from the step's start)
        lm.generation_usage = &usage;
        defer lm.generation_usage = null;
        var think = try think_req.budgetFor(a, g.tok, root, g.thinking, g.turn, http.thinkClock());
        if (sink.answer_now != null and think != null) think.?.answer_now = sink.answer_now;
        lm.think = if (think) |*b| b else null;
        defer lm.think = null;
        var live: Live = .{ .a = a, .tok = g.tok, .dec = .initWithThinking(a, g.thinking), .sink = sink, .fd = g.fd, .filt = .{ .stops = g.gp.stops }, .end_think = if (g.thinking) g.tok.special_to_id.get("</think>") else null };
        // the repeat guard may end a looping reply (harness and API turns, turn_mode)
        lm.guard_repeat = g.guard_repeat;
        lm.guard_skip = repeat_guard.toolSpan(g.tok); // a tool call's body is never cut
        defer lm.guard_repeat = false;
        _ = lm.generateStream(a, prompt, g.gp.max_tokens, im_end, g.gp.sample, &live, Live.onToken) catch |e| {
            g.fit = lm.last_fit;
            http.noteFrontFit(lm.last_fit);
            if (e != error.StopSequence) return e;
        };
        http.noteRate(usage);
        try live.dec.feed(live.filt.rest(), &live, Live.onEvent);
        try live.dec.flush(&live, Live.onEvent);
        if (live.filt.hit != null or live.stopped) live.calls.clearRetainingCapacity(); // a stop string ends the turn
        const asked = if (think) |b| b.asked else false;
        if (asked) live.calls.clearRetainingCapacity(); // the bridge closed the thinking: this reply is the answer
        const reused_out = lm.reused_tokens -| g.stream_fed;
        g.stream_fed = 0;
        return .{ .ids = live.ids.items, .reasoning = live.reasoning, .calls = live.calls.items, .truncated = lm.truncated or live.dec.cut_tool or (lm.looping and g.turn.mode == .api), .dropped_call = live.dec.tool_in_think, .answered_now = asked, .stop = live.filt.hit, .reused = reused_out, .prompt_ns = usage.prompt_ns, .work_ns = usage.work_ns, .ttft_ns = usage.ttftNs() };
    }
};

const Live = struct {
    a: std.mem.Allocator,
    tok: *const bpe.Tokenizer,
    dec: stream_decoder.StreamDecoder,
    sink: loop.Sink,
    fd: ?libc.fd_t,
    ids: std.ArrayList(u32) = .empty,
    calls: std.ArrayList([]const u8) = .empty,
    text: std.ArrayList(u8) = .empty,
    filt: stops.StopFilter,
    safe: std.ArrayList(u8) = .empty,
    end_think: ?u32 = null,
    reasoning: usize = 0,
    stopped: bool = false, // the server is shutting down

    fn ping(ctx: *anyopaque) anyerror!void {
        const s: *loop.Sink = @ptrCast(@alignCast(ctx));
        try s.tick.?(s.ctx);
    }

    fn onToken(l: *Live, id: u32) !void {
        if (l.end_think) |e| {
            if (id == e) l.end_think = null else l.reasoning += 1;
        }
        // a silent stretch (a tool-call body is held until it ends): the sink's own tick,
        // at most once an interval -- a comment or ping on a stream, early headers then
        // whitespace for a buffered reply (Out.tick); never http.tickJson on a stream
        if (l.fd) |f| if (l.sink.tick != null and http.wireDue(f)) try ping(@ptrCast(&l.sink));
        try l.ids.append(l.a, id);
        l.text.clearRetainingCapacity();
        try l.tok.appendDecodedTokenMarked(l.a, &l.text, id);
        try l.filt.push(l.a, l.text.items, &l.safe);
        try l.dec.feed(l.safe.items, l, onEvent);
        if (l.filt.hit != null) return error.StopSequence;
        if (shutdown.requested()) { // a clean, short reply; no further steps
            l.calls.clearRetainingCapacity();
            l.stopped = true;
            return error.StopSequence;
        }
        if (l.sink.isStopped()) return error.StopSequence; // /stop: the loop cancels what follows
        if (l.fd) |f| try http.checkConnection(f);
    }

    fn onEvent(l: *Live, ev: stream_decoder.Event) !void {
        switch (ev.kind) {
            .thinking => try l.sink.send(.{ .reasoning = ev.data }),
            .text => try l.sink.send(.{ .content = ev.data }),
            .tool_call => try l.calls.append(l.a, try l.a.dupe(u8, ev.data)),
            .stop => {},
        }
    }
};

/// /v1/chat/completions with zn's tools: SSE (deltas + `event: zinc`) or one JSON reply.
pub fn serve(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8, fd: libc.fd_t) void {
    const body = if (std.mem.indexOf(u8, req, "\r\n\r\n")) |o| req[o + 4 ..] else "";
    const stream = http.wantsStream(alloc, req);
    var conv: []const u8 = "";
    var parsed = std.json.parseFromSlice(Value, alloc, body, .{}) catch return http.reportChatFailure(fd, .openai, error.InvalidRequest, false, null);
    defer parsed.deinit();
    if (parsed.value == .object) if (parsed.value.object.get("zinc_conversation")) |c| if (c == .string) {
        conv = c.string;
    };
    const gp = http.parseGenParams(alloc, body, cfg.max_tokens, cfg.default_sample);
    http.startChunks();
    // zinc events follow the opt-in (body or X-Zinc-Tools header alike, via `opt`): a
    // streamed turn must show tool_approval events, else a manual-mode call can never
    // be approved (Out.sink can_ask checks the same flag).
    const opt = optIn(alloc, req);
    const mode = modeOf(alloc, req);
    var out: Out = .{ .zinc_events = opt == .all, .alloc = alloc, .fd = fd, .stream = stream, .usage = gp.include_usage, .timings = gp.include_usage or gp.timings_per_token, .raw = gp.raw_reasoning };
    // headers go out with the first event: a request refused before that gets its 4xx
    var o = chatTurn(alloc, cfg, .{ .body = body, .conversation = conv, .fd = fd, .tools_opt = opt, .mode = mode, .think_auto = thinkOptIn(alloc, req) }, out.sink()) catch |e| return http.reportChatFailure(fd, .openai, e, out.headers, http.frontFit());
    defer o.deinit();
    (if (stream) out.end(&o) else out.reply(&o)) catch {};
}

const Timings = struct { prompt_n: usize = 0, cache_n: usize = 0, prompt_ms: f64 = 0, predicted_n: usize = 0, predicted_ms: f64 = 0, ttft_ms: ?f64 = null };

/// The turn's figures in llama.cpp's shape: prefill and decode over all steps; cache_n is
/// what the first step reused (later steps reuse everything by construction).
fn timingsOf(r: *const loop.Outcome) Timings {
    var t: Timings = .{};
    for (r.gens, 0..) |g, i| {
        if (i == 0) t.cache_n = g.reused;
        if (i == 0) if (g.ttft_ns) |ns| {
            t.ttft_ms = @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
        };
        t.prompt_n += g.prompt -| g.reused;
        t.predicted_n += g.produced;
        t.prompt_ms += @as(f64, @floatFromInt(g.prompt_ns)) / std.time.ns_per_ms;
        t.predicted_ms += @as(f64, @floatFromInt(g.work_ns)) / std.time.ns_per_ms;
    }
    zstats.record(t.prompt_n, t.cache_n, t.prompt_ms, t.predicted_n, t.predicted_ms, t.ttft_ms);
    reqlog.timings(t.prompt_n, t.cache_n, t.prompt_ms, t.predicted_n, t.predicted_ms);
    reqlog.round(r.round.decode_ms, r.round.execute_ms, r.round.prefill_ms, r.round.next_token_ms);
    zstats.recordRound(.{ .decode_ms = r.round.decode_ms, .execute_ms = r.round.execute_ms, .prefill_ms = r.round.prefill_ms, .next_token_ms = r.round.next_token_ms });
    return t;
}

const choice_open = "\"choices\":[{\"index\":0,\"delta\":";

/// The HTTP side of the sink.
const Out = struct {
    alloc: std.mem.Allocator,
    fd: libc.fd_t,
    stream: bool,
    calls: usize = 0,
    usage: bool = false, // stream_options.include_usage
    timings: bool = false, // and llama.cpp's timings chunk
    raw: bool = false, // reasoning_format "none": reasoning inline as <think>...</think>
    think_open: bool = false,
    headers: bool = false,
    zinc_events: bool = false,

    fn head(o: *Out) !void {
        if (o.headers or !o.stream) return;
        o.headers = true;
        try http.writeAll(o.fd, http.sse_headers);
        const role = try http.roleChunk(o.alloc, "}\n\n");
        defer o.alloc.free(role);
        try http.writeAll(o.fd, role);
    }

    fn text(o: *Out, field: []const u8, s: []const u8) !void {
        var b: std.ArrayList(u8) = .empty;
        defer b.deinit(o.alloc);
        try b.appendSlice(o.alloc, http.chunkHead());
        try b.appendSlice(o.alloc, choice_open);
        try b.print(o.alloc, "{{\"{s}\":\"", .{field});
        try http.appendJsonEscaped(o.alloc, &b, s);
        try b.appendSlice(o.alloc, "\"},\"finish_reason\":null}]}\n\n");
        try http.writeAll(o.fd, b.items);
    }

    fn closeThink(o: *Out) !void {
        if (!o.think_open) return;
        o.think_open = false;
        try o.text("content", "</think>");
    }

    fn sink(o: *Out) loop.Sink {
        // approval asks ride the zinc events: a streamed opt-in turn can ask.
        return .{ .ctx = o, .f = f, .tick = tick, .can_ask = o.stream and o.zinc_events };
    }

    fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const o: *Out = @ptrCast(@alignCast(ctx));
        if (!o.stream) return;
        try o.head();
        var b: std.ArrayList(u8) = .empty;
        defer b.deinit(o.alloc);
        switch (ev) {
            .reasoning => |s| {
                if (!o.raw) return o.text("reasoning_content", s);
                if (!o.think_open) try o.text("content", "<think>");
                o.think_open = true;
                return o.text("content", s);
            },
            .content => |s| {
                try o.closeThink();
                return o.text("content", s);
            },
            .round_start, .round_end => {},
            // zinc's extension: only for a client that opted in to every built-in
            .zinc => |z| if (o.zinc_events) try b.print(o.alloc, "event: zinc\ndata: {s}\n\n", .{z}) else return,
            .step, .answer_now, .zinc_progress => return,
            .client_call => |c| {
                try o.closeThink();
                try b.appendSlice(o.alloc, http.chunkHead());
                try b.appendSlice(o.alloc, choice_open);
                try b.print(o.alloc, "{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_zinc_{x}_{d}\",\"type\":\"function\",\"function\":{{\"name\":\"", .{ o.calls, http.freshSeed(null), o.calls });
                try http.appendJsonEscaped(o.alloc, &b, c.name);
                try b.appendSlice(o.alloc, "\",\"arguments\":\"");
                try http.appendJsonEscaped(o.alloc, &b, c.arguments);
                try b.appendSlice(o.alloc, "\"}}]},\"finish_reason\":null}]}\n\n");
                o.calls += 1;
                reqlog.tool();
            },
        }
        try http.writeAll(o.fd, b.items);
    }

    fn tick(ctx: *anyopaque) anyerror!void {
        const o: *Out = @ptrCast(@alignCast(ctx));
        try http.checkConnection(o.fd);
        if (!o.stream) {
            try http.tickJson(o.fd);
            return;
        }
        try o.head();
        try http.writeAll(o.fd, ": keep-alive\n\n");
    }

    fn end(o: *Out, r: *const loop.Outcome) !void {
        var b: [512]u8 = undefined;
        try o.head();
        try o.closeThink();
        const t = timingsOf(r);
        if (o.timings) {
            const rid = try std.fmt.allocPrint(o.alloc, "chatcmpl-zinc-{x}", .{http.reply_id});
            defer o.alloc.free(rid);
            const rec = try std.json.Stringify.valueAlloc(o.alloc, .{ .id = rid, .object = "chat.completion.chunk", .created = http.created_at, .model = http.model_id, .choices = [0]u32{}, .timings = t }, .{});
            defer o.alloc.free(rec);
            try http.writeAll(o.fd, "data: ");
            try http.writeAll(o.fd, rec);
            try http.writeAll(o.fd, "\n\n");
        }
        try http.writeAll(o.fd, http.chunkHead());
        try http.writeAll(o.fd, choice_open);
        try http.writeAll(o.fd, try std.fmt.bufPrint(&b, "{{}},\"finish_reason\":\"{s}\"}}]}}\n\n", .{r.finish()}));
        if (o.usage) {
            const prompt = if (r.gens.len > 0) r.gens[0].prompt else 0;
            try http.writeAll(o.fd, try std.fmt.bufPrint(&b, "{s}\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\n", .{ http.chunkHead(), prompt, t.predicted_n, prompt + t.predicted_n }));
        }
        try http.writeAll(o.fd, "data: [DONE]\n\n");
    }

    fn reply(o: *Out, r: *const loop.Outcome) !void {
        const a = o.alloc;
        var calls: std.ArrayList(struct { id: []const u8, type: []const u8 = "function", function: loop.Call }) = .empty;
        defer calls.deinit(a);
        var ids: std.ArrayList([]u8) = .empty;
        defer {
            for (ids.items) |x| a.free(x);
            ids.deinit(a);
        }
        for (r.client_calls, 0..) |c, i| {
            try ids.append(a, try std.fmt.allocPrint(a, "call_zinc_{x}_{d}", .{ http.freshSeed(null), i }));
            try calls.append(a, .{ .id = ids.items[i], .function = c });
        }
        const prompt = if (r.gens.len > 0) r.gens[0].prompt else 0;
        const content = if (o.raw and r.reasoning.len > 0) try std.mem.concat(a, u8, &.{ "<think>", r.reasoning, "</think>", r.content }) else r.content;
        defer if (content.ptr != r.content.ptr) a.free(content);
        const msg: struct { role: []const u8 = "assistant", content: []const u8, reasoning_content: ?[]const u8 = null, tool_calls: ?@TypeOf(calls.items) = null } = .{
            .content = content,
            .reasoning_content = if (r.reasoning.len > 0 and !o.raw) r.reasoning else null,
            .tool_calls = if (calls.items.len > 0) calls.items else null,
        };
        const rid2 = try std.fmt.allocPrint(a, "chatcmpl-zinc-{x}", .{http.reply_id});
        defer a.free(rid2);
        const doc = try std.json.Stringify.valueAlloc(a, .{
            .id = rid2,
            .object = "chat.completion",
            .created = http.created_at,
            .model = http.model_id,
            .choices = .{.{ .index = 0, .message = msg, .finish_reason = r.finish() }},
            .usage = .{ .prompt_tokens = prompt, .completion_tokens = r.ids.len -| prompt, .total_tokens = r.ids.len },
            .timings = timingsOf(r),
            .content_parts = r.content_parts,
            .zinc_tools = r.steps,
        }, .{ .emit_null_optional_fields = false });
        defer a.free(doc);
        http.sendHttp(o.fd, "200 OK", "application/json", doc);
    }
};

test {
    _ = @import("agent_test.zig");
}

test "a client tool named like a built-in is not run as the built-in" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const T = struct {
        fn call(_: *const tools.tool.Tool, _: *tools.tool.Ctx, _: std.json.ObjectMap) anyerror!tools.tool.Result {
            unreachable;
        }
    };
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a } };
    for ([_][]const u8{ "web_search", "fetch_url", "run_code", "read_file" }) |n| try rt.reg.add(.{ .name = n, .description = "", .schema = "{}", .call = T.call });
    var root = (try std.json.parseFromSliceLeaky(Value, a, "{\"tools\":[{\"type\":\"web_search\"},{\"type\":\"function\",\"function\":{\"name\":\"run_code\"}}]}", .{})).object;
    var sub: tools.tool.Registry = .{ .gpa = a };
    _ = try withTools(a, &rt, &root, &sub, true);
    try std.testing.expect(sub.find("web_search") != null and sub.find("fetch_url") != null);
    try std.testing.expect(sub.find("run_code") == null and sub.find("read_file") == null);
}

test "search_only opt-in (web_fetch entry) adds web_search + fetch_url only; raw entry dropped" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const T = struct {
        fn call(_: *const tools.tool.Tool, _: *tools.tool.Ctx, _: std.json.ObjectMap) anyerror!tools.tool.Result {
            unreachable;
        }
    };
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a } };
    for ([_][]const u8{ "web_search", "fetch_url", "run_code", "read_file" }) |n| try rt.reg.add(.{ .name = n, .description = "", .schema = "{}", .call = T.call });
    for ([_][]const u8{ "{\"type\":\"web_fetch\"}", "{\"type\":\"web_search\"}", "{\"type\":\"web_fetch_20260318\",\"name\":\"web_fetch\"}" }) |entry| {
        const body = try std.fmt.allocPrint(a, "{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"tools\":[{s}]}}", .{entry});
        var root = (try std.json.parseFromSliceLeaky(Value, a, body, .{})).object;
        var sub: tools.tool.Registry = .{ .gpa = a };
        const list = try withToolsOpt(a, &rt, &root, &sub, true, .search_only);
        const ser = try std.json.Stringify.valueAlloc(a, Value{ .object = root }, .{});
        try std.testing.expect(std.mem.indexOf(u8, ser, "\"web_fetch\":\"") == null and std.mem.indexOf(u8, ser, "\"type\":\"web_fetch\"") == null);
        try std.testing.expect(sub.find("web_search") != null and sub.find("fetch_url") != null);
        try std.testing.expect(sub.find("run_code") == null and sub.find("read_file") == null);
        var seen_search = false;
        for (list) |t| if (t == .object) if (t.object.get("function")) |f| if (f == .object) if (f.object.get("name")) |n| if (n == .string and std.mem.eql(u8, n.string, "web_search")) {
            seen_search = true;
        };
        try std.testing.expect(seen_search);
    }
    // .all still adds everything (bodyOptIn path, existing test above covers web_search entry)
}

fn refreshTools(a: std.mem.Allocator, offered_in: []const Value, head_n: usize, reg: *const tools.tool.Registry) []const Value {
    const tail = reg.tail(a) catch return offered_in;
    var offered: std.ArrayList(Value) = .empty;
    offered.appendSlice(a, offered_in[0..@min(head_n, offered_in.len)]) catch return offered_in;
    for (tail) |tv| offered.append(a, tv) catch {};
    return offered.items;
}

test "Gen.step: the loaded tail is rebuilt, not re-appended each step" {
    // the refresh alone: head + tail, applied any number of times, never grows
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var r: tools.tool.Registry = .{ .gpa = a };
    defer r.deinit();
    const Echo2 = struct {
        fn call(_: *const tools.tool.Tool, _: *tools.tool.Ctx, _: std.json.ObjectMap) anyerror!tools.tool.Result {
            return .{ .text = "x" };
        }
    };
    try r.add(.{ .name = "mcp__s__t", .description = "d", .schema = tools.tool.stub_schema, .full_schema = "{}", .deferred = true, .loaded = true, .call = Echo2.call });
    const head = try r.values(a);
    var offered: []const Value = head;
    for (0..3) |_| offered = refreshTools(a, offered, head.len, &r);
    try std.testing.expectEqual(head.len + 1, offered.len);
}
