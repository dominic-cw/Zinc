const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const stream_decoder = @import("../tok/stream_decoder.zig");
const chat = @import("../tok/chat.zig");
const tool_call = @import("tool_call.zig");
const responses = @import("responses.zig");
const think_req = @import("think_req.zig");
const repeat_guard = @import("../tok/repeat_guard.zig");
const placement = @import("placement.zig");
const moe = @import("../engine/moe.zig");
const stops = @import("stops.zig");
const zstats = @import("stats.zig");
const ledger = @import("../mem/mem.zig");
const ctx_limit = @import("ctx_limit.zig");
const setup_web = @import("setup_web.zig");
const chat_resp = @import("../tok/chat_resp.zig");
const grammar_req = @import("../tok/grammar_req.zig");
const bpe = @import("../tok/bpe.zig");
const ctl = @import("../tok/ctl.zig");
const engine = @import("../engine/model.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const Governor = @import("../gov/governor.zig").Governor;
const Image = @import("../engine/session.zig").Image;
const shutdown = @import("../sys/shutdown.zig");
const tools_mod = @import("../tools/tools.zig");
const beneath = @import("../tools/beneath.zig");
const agent = @import("agent.zig");
const agent_api = @import("agent_api.zig");
const tools_http = @import("tools_http.zig");
const access = @import("access.zig");
const conv_store = @import("conv_store.zig");
const conv_api = @import("conv_api.zig");
const conv_turn = @import("conv_turn.zig");
const settings_api = @import("settings_api.zig");
const prompt_srv = @import("prompt_srv.zig");
const warm_prompt = @import("warm_prompt.zig");
const turn_mode = @import("turn_mode.zig");
const capture_mod = @import("capture.zig");

pub const model_id = "qwen4-35b-a3b";

/// Every model name a client may send is answered by the one served model:
/// generic OpenAI clients, `zn pi --model x`, hermes, Claude Code's tiers
/// (`claude-*` and `[1m]` variants) all map to it. A foreign name is logged
/// once, never rejected (main accepted any name before the launcher branch).
pub fn modelServed(name: []const u8) bool {
    _ = name;
    return true;
}

var foreign_model_logged: std.atomic.Value(bool) = .init(false);

fn noteForeignModel(root: ?std.json.ObjectMap) void {
    const obj = root orelse return;
    const m = obj.get("model") orelse return;
    if (m != .string) return;
    if (!std.mem.eql(u8, m.string, model_id) and !std.mem.startsWith(u8, m.string, "claude-") and
        !foreign_model_logged.swap(true, .acq_rel))
    {
        std.debug.print("zn serve: model '{s}' mapped to {s} (only model served)\n", .{ m.string, model_id });
    }
}
const static_ui = @import("static_ui.zig");
const ui_embed = @import("ui_embed.zig");
const ui_html = @embedFile("ui.html");

/// The reply being formatted hit its token limit (set from the session after generation;
/// per connection thread).
threadlocal var reply_truncated: bool = false;
/// The stop string a buffered reply ended at (Anthropic stop_sequence).
threadlocal var reply_stop: ?[]const u8 = null;
/// The token counts of the buffered reply being formatted (Anthropic SSE usage).
threadlocal var reply_usage: responses.Usage = .{};
/// `created` of the reply in progress (unix seconds; one value for all its chunks).
pub threadlocal var created_at: i64 = 0;
/// This reply's id suffix (minted with `created_at`; 0 = not minted).
pub threadlocal var reply_id: u64 = 0;

pub fn startChunks() void {
    created_at = time(null);
    reply_id = responses.newId();
}
threadlocal var head_buf: [160]u8 = undefined;

/// An OpenAI chunk up to its `"model"` and a comma: data: {"id":..,"object":..,"created":..,"model":..,
pub fn chunkHead() []const u8 {
    if (created_at == 0) startChunks();
    return std.fmt.bufPrint(&head_buf, "data: {{\"id\":\"chatcmpl-zinc-{x}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"" ++ model_id ++ "\",", .{ reply_id, created_at }) catch unreachable;
}

/// The first chunk of a stream: the assistant role (`tail`: "}\n\n" or ",\"usage\":null}\n\n").
pub fn roleChunk(alloc: std.mem.Allocator, tail: []const u8) ![]u8 {
    return std.fmt.allocPrint(alloc, "{s}\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]{s}", .{ chunkHead(), tail });
}

pub const ServerConfig = struct {
    host: [4]u8 = .{ 127, 0, 0, 1 },
    /// A second address to listen on (the Tailscale one, from `zn setup`).
    extra_host: ?[4]u8 = null,
    /// The peer class every request gets (tests); null: from the socket.
    test_peer: ?access.Peer = null,
    port: u16 = 8080,
    /// Chat UI files: a directory (`--ui`) wins over a bundle compiled in; neither, the built-in page.
    ui_dir: ?std.Io.Dir = null,
    ui_bundle: ?*const ui_embed.Bundle = null,
    /// Written with our pid once listening (`zn status` / `zn stop`); the caller removes it.
    pid_file: ?[:0]const u8 = null,
    model_path: ?[]const u8 = null,
    tensors_loaded: usize = 0,
    model_file_bytes: u64 = 0,
    /// One session for every request (tests), unless `slots` is set.
    loaded_model: ?*engine.Session = null,
    /// A session per conversation (serve): each request goes to the one it continues.
    slots: ?*Slots = null,
    /// Serves the slots' requests together (continuous batching) instead of one at a time.
    scheduler: ?*Scheduler = null,
    /// The memory governor (serve): its state goes in /health as "memory".
    governor: ?*Governor = null,
    tokenizer: ?*const bpe.Tokenizer = null,
    max_tokens: usize = 256,
    default_sample: sampler.SampleParams = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 20, .presence_penalty = 1.5, .given = sampler.SampleParams.given_temperature | sampler.SampleParams.given_top_p | sampler.SampleParams.given_top_k | sampler.SampleParams.given_presence },
    chat: chat.Options = .{},
    /// The vision encoder, when the model has one and it loaded (images are refused without).
    vision: ?*const engine.vision.Vision = null,
    /// Images are resized to at most this many pixels (--image-max-pixels).
    image_max_pixels: ?usize = null, // null: vision_input.budget decides
    /// The last few encoded images (chats resend theirs every turn).
    image_cache: ?*engine.vision_input.Cache = null,
    /// Or loaded on the first image (serve's default): images are announced from the config.
    vision_lazy: ?*engine.vision_lazy.Lazy = null,
    /// The vision tower's weights kept in VRAM (when serve found room).
    vision_resident: ?*const engine.vision_gpu.Resident = null,
    /// With io, connections get their own threads and generation takes `model_lock`,
    /// so health checks and model lists answer while a long prompt is prefilled.
    io: ?std.Io = null,
    /// The whole request (headers and body) must arrive within this, or it gets 408.
    read_timeout_ms: u32 = 60_000,
    /// A chat request waits this long for the model before 503 (Anthropic: 529) + Retry-After.
    queue_timeout_ms: u32 = 600_000,
    /// Peers other than loopback and Tailscale need it (`Authorization: Bearer` or `x-api-key`).
    api_key: ?[]const u8 = null,
    /// The seed of a request that gives none (tests fix it).
    fresh_seed: *const fn (?std.Io) u64 = freshSeed,
    /// Enforce response_format, tool schemas and tool_choice (off: --no-grammar).
    grammar: bool = true,
    /// The vocab trie for that (serve builds it); null: each constrained request builds one.
    grammar_vocab: ?*const grammar_req.Vocab = null,
    /// Where the experts live (load.experts_mode), for /zinc/stats; "" unknown.
    experts_mode: []const u8 = "",
    /// zn's own tools (docs/29); null: none, every request as before.
    tools: ?*const tools_mod.Runtime = null,
    /// Stored conversations (/zinc/conversations); null: those routes are 404.
    conv_store: ?*conv_store.Store = null,
    /// $HOME, for config.json, settings.json and mcp.json (/zinc/settings, admin, mcp).
    home: ?[]const u8 = null,
    /// POST /zinc/admin/restart (serve re-execs itself); null: 501.
    restart: settings_api.Restart = null,
    /// Seeded from the environment when serving (ZINC_CAPTURE_DIR, capture.zig); null in tests
    /// that do not set it. Empty: no capture.
    capture_dir: ?[]const u8 = null,
    /// This computer for the system prompt's runtime block (runtime_info.machine); "" none.
    machine: []const u8 = "",
    /// Conversation compaction (compact.zig); `at` 0 turns it off.
    compact: @import("compact.zig").Opts = .{},
    /// Each generation's time caps (--gen-timeout, --gen-idle): sessionFor sets them.
    gen_limit: engine.gen_limit.Limit = .secs(engine.gen_limit.default_timeout_s, engine.gen_limit.default_idle_s),
};

/// Set the request's constraint on `lm`, if it asks for one; `unconstrain` after.
pub fn constrain(alloc: std.mem.Allocator, cfg: ServerConfig, lm: *engine.Session, tok: *const bpe.Tokenizer, api: chat.Api, root: ?std.json.ObjectMap, thinking: bool) !?*grammar_req.Active {
    if (!cfg.grammar) return null;
    const eos = lm.model.cfg.eos_token_id;
    const tools = if (request_tools) |t| t.array.items else &.{};
    const a = try grammar_req.start(alloc, tok, cfg.grammar_vocab, lm.model.cfg.vocab_size, api, root, tools, thinking, .{ tok.special_to_id.get("<|im_end|>") orelse eos, eos }) orelse return null;
    lm.constraint = &a.c;
    return a;
}

pub fn unconstrain(alloc: std.mem.Allocator, lm: *engine.Session, a: ?*grammar_req.Active) void {
    lm.constraint = null;
    if (a) |x| x.deinit(alloc);
}

/// Sampling is per request: every chat request reseeds the session's PRNG, from its `seed`
/// (the same seed, prompt and settings give the same reply) or else from fresh entropy, so
/// a reply never depends on what other clients asked before. Sampling settings are read
/// from each request over the server defaults; nothing carries over.
pub fn reseed(cfg: ServerConfig, lm: *engine.Session, seed: ?u64) void {
    lm.prng = .init(seed orelse cfg.fresh_seed(cfg.io));
}

var seed_counter: std.atomic.Value(u64) = .init(0);

/// For /health (zn status): when serve started; the last reply's decode tok/s x 10 (also
/// the API thinking time cap's rate, thinkClock).
var started_s: std.atomic.Value(i64) = .init(0);
var last_rate: std.atomic.Value(u32) = .init(0);
extern "c" fn time(t: ?*i64) i64;

pub fn noteRate(u: engine.Session.GenerationUsage) void {
    const ns = u.decodeNs();
    if (u.tokens < 2 or ns == 0) return;
    last_rate.store(@intFromFloat(@as(f64, @floatFromInt(u.tokens - 1)) * 1e10 / @as(f64, @floatFromInt(ns))), .monotonic);
}

/// An API turn's thinking time cap (think_req.TimeCap) at the last measured rate.
pub fn thinkClock() think_req.TimeCap {
    return .{ .seconds = think_req.seconds(), .rate_x10 = last_rate.load(.monotonic) };
}

/// A reply cut at max_tokens or by the repeat guard: the API's length / max_tokens.
fn cutShort(lm: *const engine.Session) bool {
    return lm.truncated or lm.looping;
}

pub fn freshSeed(io: ?std.Io) u64 {
    var b: [8]u8 = undefined;
    if (io) |i| {
        i.random(&b);
        return @bitCast(b);
    }
    // no io (tests): distinct per request, still not the previous request's state
    return std.hash.Wyhash.hash(@bitCast(nowMs()), std.mem.asBytes(&seed_counter.fetchAdd(1, .monotonic)));
}

fn nowMs() i64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1000 + @divTrunc(@as(i64, ts.nsec), 1_000_000);
}

var model_lock: std.Io.Mutex = .init;

/// Requests queued for the model right now: background work (compaction) gives way to them.
pub var model_waiters: std.atomic.Value(u32) = .init(0);
/// Generation requests that ever arrived: background work stops when this moves (with a scheduler a
/// request gets a seat at once and never shows in `model_waiters`).
pub var model_arrivals: std.atomic.Value(u64) = .init(0);

fn hasModel(cfg: ServerConfig) bool {
    return cfg.slots != null or cfg.loaded_model != null;
}

/// The session for `prompt` (its images and the time caps set on it); call doneWith after.
pub fn sessionFor(cfg: ServerConfig, prompt: []const u32, images: []const Image) !*engine.Session {
    const lm = try pickSession(cfg, prompt, images);
    lm.limit = cfg.gen_limit;
    return lm;
}

fn pickSession(cfg: ServerConfig, prompt: []const u32, images: []const Image) !*engine.Session {
    if (cfg.scheduler) |s| { // the scheduler picks the slot
        front = engine.Session.front(s.gpa, s.model, s.runner(), s.slots.settings.max_context);
        front.images = images;
        return &front;
    }
    if (cfg.slots) |sl| return sl.pick(prompt, images);
    const lm = cfg.loaded_model.?;
    lm.images = images;
    return lm;
}

/// The request handle of this connection thread, with a scheduler.
threadlocal var front: engine.Session = undefined;

/// This thread's last refusal's fit count (the tool loop's session may be a slot,
/// whose count Gen.step copies here before the error reaches reportChatFailure).
pub fn frontFit() ?usize {
    return front.last_fit;
}

pub fn noteFrontFit(fit: ?usize) void {
    front.last_fit = fit;
}

pub fn doneWith(cfg: ServerConfig) void {
    if (cfg.scheduler != null) return;
    if (cfg.slots) |sl| sl.finish();
}

fn cpuPool(cfg: ServerConfig) ?*engine.Pool {
    if (cfg.slots) |sl| return sl.settings.pool;
    return if (cfg.loaded_model) |lm| lm.st.pool else null;
}

fn maxContext(cfg: ServerConfig) usize {
    if (cfg.slots) |sl| return sl.settings.max_context;
    return if (cfg.loaded_model) |lm| lm.max_context else 0;
}

fn gpuOf(cfg: ServerConfig) ?*engine.Gpu {
    if (cfg.slots) |sl| return sl.settings.gpu;
    return if (cfg.loaded_model) |lm| lm.st.gpu else null;
}

/// Streams send a keep-alive between prefill chunks: agents drop a stream that sends no
/// event for minutes (comments do not count for all of them), and a write that fails means
/// the client left, so the work stops.
/// resp_id and seq: the Responses stream's id and sequence_number counter.
pub const KeepAlive = struct { fd: libc.fd_t, api: chat.Api, resp_id: u64 = 0, seq: ?*usize = null, out_started: ?*const std.atomic.Value(bool) = null };

fn keepAlive(ctx: *anyopaque) anyerror!void {
    const k: *const KeepAlive = @ptrCast(@alignCast(ctx));
    if (shutdown.requested()) return error.ShuttingDown;
    try checkConnection(k.fd);
    // F5 (review-b12): once output has started, an in_progress with "output":[] would
    // reset a rebuilding client; a comment is safe on every shape then.
    if (k.out_started != null and k.out_started.?.load(.acquire)) return writeAll(k.fd, ": keep-alive\n\n");
    if (k.api == .responses and k.resp_id != 0) {
        var buf: [320]u8 = undefined;
        const n = if (k.seq) |p| p.* else 0;
        if (k.seq) |p| p.* += 1;
        return writeAll(k.fd, std.fmt.bufPrint(&buf, "event: response.in_progress\ndata: {{\"type\":\"response.in_progress\",\"sequence_number\":{d},\"response\":{{\"id\":\"resp_{x}\",\"object\":\"response\",\"created_at\":{d},\"status\":\"in_progress\",\"model\":\"" ++ model_id ++ "\",\"output\":[]}}}}\n\n", .{ n, k.resp_id, k.resp_id >> 32 }) catch unreachable);
    }
    try writeAll(k.fd, switch (k.api) {
        .anthropic => "event: ping\ndata: {\"type\":\"ping\"}\n\n",
        else => ": keep-alive\n\n",
    });
}

pub fn setHook(lm: *engine.Session, k: *const KeepAlive) void {
    armWire(k.fd);
    lm.st.chunk_hook = .{ .ctx = @ptrCast(@constCast(k)), .f = keepAlive };
}

pub const ParsedToolCall = tool_call.Parsed;

/// Tool schemas of the request being answered (per connection thread).
threadlocal var request_tools: ?std.json.Value = null;

pub fn parseToolCallAlloc(alloc: std.mem.Allocator, raw: []const u8) !ParsedToolCall {
    return tool_call.parse(alloc, raw, request_tools);
}

fn isValidJsonObject(alloc: std.mem.Allocator, raw: []const u8) bool {
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, raw, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object;
}

/// Access for `req` from the socket's peer (docs/29): see access.zig.
fn verdict(cfg: ServerConfig, req: []const u8, fd: ?libc.fd_t) access.Verdict {
    return access.check(cfg.api_key, peerOf(cfg, fd), req);
}

fn peerOf(cfg: ServerConfig, fd: ?libc.fd_t) access.Peer {
    return cfg.test_peer orelse if (fd) |f| access.ofFd(f) else .loopback;
}

const no_key_body = "{\"error\":{\"type\":\"no_api_key\",\"message\":\"this needs an API key (MCP edits, restarts, and from a Tailscale device anything but chat), and none is set: add ZINC_API_KEY=... to ~/.zinc/serve.env (zn setup makes one) and restart zn serve\"}}";

/// The status and body for a refused request (`v` is not .ok).
fn refusal(v: access.Verdict, req: []const u8) struct { status: []const u8, body: []const u8 } {
    return switch (v) {
        .ok, .forbidden => .{ .status = "403 Forbidden", .body = "{\"error\":{\"type\":\"forbidden\",\"message\":\"Host or Origin rejected, or a remote peer while no API key is set\"}}" },
        .no_key => .{ .status = "403 Forbidden", .body = no_key_body },
        .unauthorized => blk: {
            const f = ChatFailure.init(chatApi(req) orelse .openai, "401 Unauthorized", "authentication_error", "authentication_error", "missing or wrong API key");
            break :blk .{ .status = f.status, .body = f.body };
        },
    };
}

/// Answer a refused request and close. Its body is read and dropped for up to a second
/// (never kept or parsed): closing with it unread would reset the connection, and the
/// client would see that instead of the reply.
fn refuse(fd: libc.fd_t, v: access.Verdict, req: []const u8) void {
    const r = refusal(v, req);
    sendHttp(fd, r.status, "application/json", r.body);
    _ = libc.shutdown(fd, libc.SHUT.WR);
    var buf: [8192]u8 = undefined;
    const end = nowMs() + 1000;
    var got: usize = 0;
    while (got < 16 << 20) {
        const left = end - nowMs();
        var pfd = [_]libc.pollfd{.{ .fd = fd, .events = libc.POLL.IN, .revents = 0 }};
        if (left <= 0 or libc.poll(&pfd, pfd.len, @intCast(left)) <= 0) return;
        const n = libc.read(fd, &buf, buf.len);
        if (n <= 0) return;
        got += @intCast(n);
    }
}

/// Whether the header block has a header called `name` (any case).
fn hasHeader(req_hdrs: []const u8, name: []const u8) bool {
    var lines = std.mem.splitSequence(u8, req_hdrs, "\r\n");
    _ = lines.next(); // request line
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, line[0..colon], " \t"), name)) return true;
    }
    return false;
}

/// Whether header `name` carries `value` (any case, trimmed).
fn headerValueIs(req_hdrs: []const u8, name: []const u8, value: []const u8) bool {
    var lines = std.mem.splitSequence(u8, req_hdrs, "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, line[0..colon], " \t"), name)) continue;
        if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, line[colon + 1 ..], " \t"), value)) return true;
    }
    return false;
}

/// Content-Length (0 when absent). Digits only; repeats must agree; too big for usize
/// is TooLarge.
fn parseContentLength(req_hdrs: []const u8) error{ BadLength, TooLarge }!usize {
    var found: ?usize = null;
    var lines = std.mem.splitSequence(u8, req_hdrs, "\r\n");
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, line[0..colon], " \t"), "Content-Length")) continue;
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (val.len == 0) return error.BadLength;
        for (val) |ch| if (!std.ascii.isDigit(ch)) return error.BadLength;
        const n = std.fmt.parseInt(usize, val, 10) catch return error.TooLarge;
        if (found != null and found.? != n) return error.BadLength;
        found = n;
    }
    return found orelse 0;
}

/// JSON string contents; bytes that are not valid UTF-8 (a reply cut inside a character)
/// become U+FFFD.
pub fn appendJsonEscaped(alloc: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c >= 0x80) {
            const n = std.unicode.utf8ByteSequenceLength(c) catch 0;
            if (n > 0 and i + n <= s.len and std.unicode.utf8ValidateSlice(s[i..][0..n])) {
                try out.appendSlice(alloc, s[i..][0..n]);
                i += n;
            } else {
                try out.appendSlice(alloc, "\\ufffd");
                i += 1;
            }
            continue;
        }
        i += 1;
        switch (c) {
            '"' => try out.appendSlice(alloc, "\\\""),
            '\\' => try out.appendSlice(alloc, "\\\\"),
            '\n' => try out.appendSlice(alloc, "\\n"),
            '\r' => try out.appendSlice(alloc, "\\r"),
            '\t' => try out.appendSlice(alloc, "\\t"),
            else => {
                if (c < 0x20) {
                    var buf: [6]u8 = undefined;
                    const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}) catch continue;
                    try out.appendSlice(alloc, esc);
                } else {
                    try out.append(alloc, c);
                }
            },
        }
    }
}

/// Format decoded Qwen4 output stream into an OpenAI /v1/chat/completions JSON response.
pub fn formatOpenAiResponse(alloc: std.mem.Allocator, raw_model_output: []const u8) ![]u8 {
    return formatOpenAiResponseWithThinking(alloc, raw_model_output, false);
}

fn formatOpenAiResponseWithThinking(alloc: std.mem.Allocator, raw_model_output: []const u8, thinking: bool) ![]u8 {
    return formatOpenAiContent(alloc, raw_model_output, thinking, false);
}

fn formatOpenAiContent(alloc: std.mem.Allocator, raw_model_output: []const u8, thinking: bool, raw_reasoning: bool) ![]u8 {
    return formatOpenAiContentPol(alloc, raw_model_output, thinking, raw_reasoning, .{});
}

fn formatOpenAiContentPol(alloc: std.mem.Allocator, raw_model_output: []const u8, thinking: bool, raw_reasoning: bool, pol: grammar_req.ToolPolicy) ![]u8 {
    const Ctx = struct {
        alloc: std.mem.Allocator,
        pol: grammar_req.ToolPolicy,
        text: std.ArrayList(u8) = .empty,
        think: std.ArrayList(u8) = .empty,
        tools: std.ArrayList([]u8) = .empty,
        fn cb(self: *@This(), ev: stream_decoder.Event) !void {
            switch (ev.kind) {
                .text => try self.text.appendSlice(self.alloc, ev.data),
                .thinking => try self.think.appendSlice(self.alloc, ev.data),
                .tool_call => {
                    if (self.pol.no_tools) return;
                    if (self.pol.single_call and self.tools.items.len > 0) return;
                    try self.tools.append(self.alloc, try self.alloc.dupe(u8, ev.data));
                },
                .stop => {},
            }
        }
        fn deinit(self: *@This()) void {
            self.text.deinit(self.alloc);
            self.think.deinit(self.alloc);
            for (self.tools.items) |t| self.alloc.free(t);
            self.tools.deinit(self.alloc);
        }
    };

    var dec = stream_decoder.StreamDecoder.initWithThinking(alloc, thinking);
    defer dec.deinit();
    var ctx = Ctx{ .alloc = alloc, .pol = pol };
    defer ctx.deinit();
    try dec.feed(raw_model_output, &ctx, Ctx.cb);
    try dec.flush(&ctx, Ctx.cb);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);

    const finish = if (ctx.tools.items.len > 0) "tool_calls" else if (reply_truncated or dec.cut_tool) "length" else "stop";
    startChunks();
    try out.print(alloc, "{{\"id\":\"chatcmpl-zinc-{x}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":\"" ++ model_id ++ "\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"", .{ reply_id, created_at });
    if (raw_reasoning and ctx.think.items.len > 0) {
        try out.appendSlice(alloc, "<think>");
        try appendJsonEscaped(alloc, &out, ctx.think.items);
        try out.appendSlice(alloc, "</think>");
    }
    try appendJsonEscaped(alloc, &out, ctx.text.items);
    try out.appendSlice(alloc, "\"");

    if (!raw_reasoning and ctx.think.items.len > 0) {
        try out.appendSlice(alloc, ",\"reasoning_content\":\"");
        try appendJsonEscaped(alloc, &out, ctx.think.items);
        try out.appendSlice(alloc, "\"");
    }

    if (ctx.tools.items.len > 0) {
        try out.appendSlice(alloc, ",\"tool_calls\":[");
        for (ctx.tools.items, 0..) |raw_tc, idx| {
            if (idx > 0) try out.append(alloc, ',');
            const tc = try parseToolCallAlloc(alloc, raw_tc);
            defer tc.deinit(alloc);
            var id_buf: [48]u8 = undefined;
            const call_id = std.fmt.bufPrint(&id_buf, "call_zinc_{x}_{d}", .{ responses.newId(), idx }) catch "call_zinc";
            try out.appendSlice(alloc, "{\"id\":\"");
            try out.appendSlice(alloc, call_id);
            try out.appendSlice(alloc, "\",\"type\":\"function\",\"function\":{\"name\":\"");
            try appendJsonEscaped(alloc, &out, tc.name);
            try out.appendSlice(alloc, "\",\"arguments\":\"");
            try appendJsonEscaped(alloc, &out, tc.arguments);
            try out.appendSlice(alloc, "\"}}");
        }
        try out.append(alloc, ']');
    }

    try out.appendSlice(alloc, "},\"finish_reason\":\"");
    try out.appendSlice(alloc, finish);
    try out.appendSlice(alloc, "\"}]}");
    return out.toOwnedSlice(alloc);
}

/// Format decoded Qwen4 output stream into an Anthropic /v1/messages JSON response.
pub fn formatAnthropicResponse(alloc: std.mem.Allocator, raw_model_output: []const u8) ![]u8 {
    return formatAnthropicResponseWithThinking(alloc, raw_model_output, false);
}

fn formatAnthropicResponseWithThinking(alloc: std.mem.Allocator, raw_model_output: []const u8, thinking: bool) ![]u8 {
    return formatAnthropicResponsePol(alloc, raw_model_output, thinking, .{});
}

fn formatAnthropicResponsePol(alloc: std.mem.Allocator, raw_model_output: []const u8, thinking: bool, pol: grammar_req.ToolPolicy) ![]u8 {
    const Ctx = struct {
        alloc: std.mem.Allocator,
        pol: grammar_req.ToolPolicy,
        text: std.ArrayList(u8) = .empty,
        think: std.ArrayList(u8) = .empty,
        tools: std.ArrayList([]u8) = .empty,
        fn cb(self: *@This(), ev: stream_decoder.Event) !void {
            switch (ev.kind) {
                .text => try self.text.appendSlice(self.alloc, ev.data),
                .thinking => try self.think.appendSlice(self.alloc, ev.data),
                .tool_call => {
                    if (self.pol.no_tools) return;
                    if (self.pol.single_call and self.tools.items.len > 0) return;
                    try self.tools.append(self.alloc, try self.alloc.dupe(u8, ev.data));
                },
                .stop => {},
            }
        }
        fn deinit(self: *@This()) void {
            self.text.deinit(self.alloc);
            self.think.deinit(self.alloc);
            for (self.tools.items) |t| self.alloc.free(t);
            self.tools.deinit(self.alloc);
        }
    };

    var dec = stream_decoder.StreamDecoder.initWithThinking(alloc, thinking);
    defer dec.deinit();
    var ctx = Ctx{ .alloc = alloc, .pol = pol };
    defer ctx.deinit();
    try dec.feed(raw_model_output, &ctx, Ctx.cb);
    try dec.flush(&ctx, Ctx.cb);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);

    const stop_reason = if (ctx.tools.items.len > 0) "tool_use" else if (reply_truncated or dec.cut_tool) "max_tokens" else if (reply_stop != null) "stop_sequence" else "end_turn";
    startChunks();
    try out.print(alloc, "{{\"id\":\"msg_zinc_{x}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" ++ model_id ++ "\",\"content\":[", .{reply_id});

    var first = true;
    if (ctx.think.items.len > 0) {
        try out.appendSlice(alloc, "{\"type\":\"thinking\",\"thinking\":\"");
        try appendJsonEscaped(alloc, &out, ctx.think.items);
        try out.appendSlice(alloc, "\",\"signature\":\"zinc\"}");
        first = false;
    }
    if (ctx.text.items.len > 0 or (ctx.think.items.len == 0 and ctx.tools.items.len == 0)) {
        if (!first) try out.append(alloc, ',');
        try out.appendSlice(alloc, "{\"type\":\"text\",\"text\":\"");
        try appendJsonEscaped(alloc, &out, ctx.text.items);
        try out.appendSlice(alloc, "\"}");
        first = false;
    }
    for (ctx.tools.items, 0..) |raw_tc, idx| {
        if (!first) try out.append(alloc, ',');
        first = false;
        const tc = try parseToolCallAlloc(alloc, raw_tc);
        defer tc.deinit(alloc);
        var id_buf: [48]u8 = undefined;
        const call_id = std.fmt.bufPrint(&id_buf, "toolu_zinc_{x}_{d}", .{ responses.newId(), idx }) catch "toolu_zinc";
        try out.appendSlice(alloc, "{\"type\":\"tool_use\",\"id\":\"");
        try out.appendSlice(alloc, call_id);
        try out.appendSlice(alloc, "\",\"name\":\"");
        try appendJsonEscaped(alloc, &out, tc.name);
        try out.appendSlice(alloc, "\",\"input\":");
        try out.appendSlice(alloc, if (isValidJsonObject(alloc, tc.arguments)) tc.arguments else "{}");
        try out.append(alloc, '}');
    }

    try out.appendSlice(alloc, "],\"stop_reason\":\"");
    try out.appendSlice(alloc, stop_reason);
    try out.appendSlice(alloc, "\",\"stop_sequence\":");
    if (std.mem.eql(u8, stop_reason, "stop_sequence")) {
        try out.append(alloc, '"');
        try appendJsonEscaped(alloc, &out, reply_stop.?);
        try out.append(alloc, '"');
    } else try out.appendSlice(alloc, "null");
    try out.appendSlice(alloc, ",\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}");
    return out.toOwnedSlice(alloc);
}

pub fn ignoreSigpipe(previous: ?*libc.Sigaction) !void {
    if (@import("builtin").os.tag == .windows) return; // no SIGPIPE: send() fails instead
    const action: libc.Sigaction = .{
        .handler = .{ .handler = libc.SIG.IGN },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    if (libc.sigaction(.PIPE, &action, previous) != 0) return error.SigpipeSetupFailed;
}

pub fn writeAll(fd: libc.fd_t, data: []const u8) error{SocketWriteFailed}!void {
    var off: usize = 0;
    while (off < data.len) {
        const n = libc.write(fd, data.ptr + off, data.len - off);
        if (n < 0 and libc.errno(n) == .INTR) continue;
        if (n <= 0) return error.SocketWriteFailed;
        off += @intCast(n);
    }
    noteWire(fd);
}

/// Wire keep-alive state for the reply on this connection thread: after 15 s
/// without a byte, a buffered (non-stream) JSON reply sends its 200 headers
/// early (no Content-Length) and then whitespace bytes (legal leading JSON
/// whitespace) until the body; an SSE reply sends a comment/ping line. Fast
/// replies never tick, so their bytes are unchanged. Once the early headers
/// are out the status is committed: a later failure is reported as a 200
/// with the API's own error JSON as the body (a client that checks only the
/// status sees a 200), never a second status line. `sendHttp` is the single
/// choke point that enforces this. One request per connection thread, so the
/// state is this reply's; serveRequest clears it.
///
/// The early 200 commits the status, so it is off unless ZINC_EARLY_200=1:
/// a failure past the interval then arrives as a 200 with an error body and
/// SDKs like openai-python return an empty reply instead of raising/retrying
/// (owner decision 12-12). Unset or 0: no early headers, no whitespace, the
/// real status codes as before. SSE comments/pings are unaffected (they are
/// not headers), and neither runs until a scheduled request is admitted:
/// before admission it may still be refused for memory (503/529,
/// Retry-After), which must keep its real status; lane.zig reports admission
/// here, and direct (unscheduled) generation counts as admitted.
pub const keepalive_interval_ms: i64 = 15_000;
threadlocal var ka_fd: ?libc.fd_t = null;
threadlocal var ka_sent: bool = false;
threadlocal var ka_armed_ms: i64 = 0;
threadlocal var ka_last_ms: i64 = 0;
threadlocal var ka_interval_override: ?i64 = null;
threadlocal var ka_admitted: bool = true; // until lane.run says a ticket is queued

/// Tests only: the interval for every thread (a connection thread's own override cannot be
/// set from the test). null: the real interval.
pub var test_interval_ms: ?i64 = null;
/// Tests only: the ZINC_EARLY_200 flag for every thread. null: the real flag.
pub var test_early200: ?bool = null;

fn kaInterval() i64 {
    return ka_interval_override orelse test_interval_ms orelse keepalive_interval_ms;
}

fn early200On() bool {
    if (test_early200) |v| return v;
    const v = libc.getenv("ZINC_EARLY_200") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

pub fn armWire(fd: libc.fd_t) void {
    // early headers out on fd: the status is committed for the rest of the reply (a tool
    // loop's next step arms again; re-arming here would let a second status line out)
    if (ka_sent and ka_fd != null and ka_fd.? == fd) return;
    ka_fd = fd;
    ka_sent = false;
    ka_armed_ms = nowMs();
    ka_last_ms = ka_armed_ms;
}

pub fn resetEarlyHeaders() void {
    ka_fd = null;
    ka_sent = false;
    ka_armed_ms = 0;
    ka_last_ms = 0;
    ka_interval_override = null;
    ka_admitted = true;
}

/// lane.zig: this thread's scheduled ticket was admitted (or not yet). Until
/// then tickJson/tickSse only check the connection and send nothing.
pub fn noteAdmitted(admitted: bool) void {
    ka_admitted = admitted;
}

pub fn earlyHeadersSent() bool {
    return ka_sent;
}

fn noteWire(fd: libc.fd_t) void {
    if (ka_fd != null and ka_fd.? == fd) ka_last_ms = nowMs();
}

/// Whether no byte went out on `fd` for at least the keep-alive interval.
pub fn wireDue(fd: libc.fd_t) bool {
    return ka_fd != null and ka_fd.? == fd and nowMs() - ka_last_ms >= kaInterval();
}

/// Send the early 200 JSON headers once `min_elapsed_ms` passed since arming
/// (0 in tests). Headers only: no Content-Length, Connection: close.
pub fn maybeEarlyHeaders(fd: libc.fd_t, min_elapsed_ms: i64) !void {
    if (ka_sent or !early200On() or !ka_admitted) return;
    if (ka_fd == null or ka_fd.? != fd) armWire(fd);
    if (min_elapsed_ms == 0) ka_interval_override = 0; // tests: due now
    if (nowMs() - ka_armed_ms < min_elapsed_ms) return;
    try checkConnection(fd);
    try writeAll(fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n");
    ka_sent = true;
}

/// One whitespace keep-alive byte for a buffered JSON reply whose early
/// headers are out and which has been silent for the interval.
pub fn maybeKeepAlive(fd: libc.fd_t) !void {
    if (!ka_sent or ka_fd == null or ka_fd.? != fd) return;
    if (!wireDue(fd)) return;
    try checkConnection(fd);
    try writeAll(fd, " ");
}

/// Buffered-reply tick (per token / prefill chunk): early headers after the
/// interval, then whitespace keep-alives. Sends nothing before the interval,
/// with ZINC_EARLY_200 off, or until the request is admitted -- but always
/// checks the connection first, as the pre-gate hooks did (a client that left
/// during a long prefill or a queued wait must still stop the work).
pub fn tickJson(fd: libc.fd_t) !void {
    try checkConnection(fd);
    if (!early200On() or !ka_admitted) return;
    if (ka_fd == null or ka_fd.? != fd) armWire(fd);
    if (!ka_sent) {
        if (nowMs() - ka_armed_ms >= kaInterval() or nowMs() - ka_last_ms >= kaInterval()) try maybeEarlyHeaders(fd, kaInterval());
        return;
    }
    try maybeKeepAlive(fd);
}

/// SSE tick during a silent stretch (tool-call body buffering, decode): a
/// comment line (OpenAI/Responses) or Anthropic's ping event. Throttled to
/// the interval since the last byte on the wire.
pub fn tickSse(fd: libc.fd_t, api: chat.Api) !void {
    if (shutdown.requested() or !ka_admitted) return; // callers end cleanly via shutdown checks
    if (!wireDue(fd)) return;
    try checkConnection(fd);
    try writeAll(fd, switch (api) {
        .anthropic => "event: ping\ndata: {\"type\":\"ping\"}\n\n",
        else => ": keep-alive\n\n",
    });
}

/// Format decoded Qwen4 output stream into OpenAI SSE chunks (data: {...}\n\n ... data: [DONE]\n\n).
pub fn formatOpenAiSse(alloc: std.mem.Allocator, raw_model_output: []const u8) ![]u8 {
    return formatOpenAiSseWithThinking(alloc, raw_model_output, false);
}

fn formatOpenAiSseWithThinking(alloc: std.mem.Allocator, raw_model_output: []const u8, thinking: bool) ![]u8 {
    return formatOpenAiSsePol(alloc, raw_model_output, thinking, .{});
}

fn formatOpenAiSsePol(alloc: std.mem.Allocator, raw_model_output: []const u8, thinking: bool, pol: grammar_req.ToolPolicy) ![]u8 {
    const Ctx = struct {
        alloc: std.mem.Allocator,
        pol: grammar_req.ToolPolicy,
        out: std.ArrayList(u8) = .empty,
        tool_idx: usize = 0,
        fn cb(self: *@This(), ev: stream_decoder.Event) !void {
            switch (ev.kind) {
                .thinking => {
                    try self.out.appendSlice(self.alloc, chunkHead());
                    try self.out.appendSlice(self.alloc, "\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"");
                    try appendJsonEscaped(self.alloc, &self.out, ev.data);
                    try self.out.appendSlice(self.alloc, "\"},\"finish_reason\":null}]}\n\n");
                },
                .text => {
                    try self.out.appendSlice(self.alloc, chunkHead());
                    try self.out.appendSlice(self.alloc, "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"");
                    try appendJsonEscaped(self.alloc, &self.out, ev.data);
                    try self.out.appendSlice(self.alloc, "\"},\"finish_reason\":null}]}\n\n");
                },
                .tool_call => {
                    if (self.pol.no_tools) return;
                    if (self.pol.single_call and self.tool_idx > 0) return;
                    const tc = try parseToolCallAlloc(self.alloc, ev.data);
                    defer tc.deinit(self.alloc);
                    var buf: [384]u8 = undefined;
                    const head = std.fmt.bufPrint(&buf, "{s}\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_zinc_{x}_{d}\",\"type\":\"function\",\"function\":{{\"name\":\"", .{ chunkHead(), self.tool_idx, responses.newId(), self.tool_idx }) catch return;
                    self.tool_idx += 1;
                    reqlog.tool();
                    try self.out.appendSlice(self.alloc, head);
                    try appendJsonEscaped(self.alloc, &self.out, tc.name);
                    try self.out.appendSlice(self.alloc, "\",\"arguments\":\"");
                    try appendJsonEscaped(self.alloc, &self.out, tc.arguments);
                    try self.out.appendSlice(self.alloc, "\"}}]},\"finish_reason\":null}]}\n\n");
                },
                .stop => {},
            }
        }
    };

    var dec = stream_decoder.StreamDecoder.initWithThinking(alloc, thinking);
    defer dec.deinit();
    var ctx = Ctx{ .alloc = alloc, .pol = pol };
    errdefer ctx.out.deinit(alloc);
    startChunks();
    const role = try roleChunk(alloc, "}\n\n");
    defer alloc.free(role);
    try ctx.out.appendSlice(alloc, role);
    try dec.feed(raw_model_output, &ctx, Ctx.cb);
    try dec.flush(&ctx, Ctx.cb);

    const finish = if (ctx.tool_idx > 0) "tool_calls" else if (reply_truncated or dec.cut_tool) "length" else "stop";
    try ctx.out.appendSlice(alloc, chunkHead());
    try ctx.out.appendSlice(alloc, "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
    try ctx.out.appendSlice(alloc, finish);
    try ctx.out.appendSlice(alloc, "\"}]}\n\ndata: [DONE]\n\n");
    return ctx.out.toOwnedSlice(alloc);
}

/// Format decoded Qwen4 output stream into Anthropic Messages SSE events.
pub fn formatAnthropicSse(alloc: std.mem.Allocator, raw_model_output: []const u8) ![]u8 {
    return formatAnthropicSseWithThinking(alloc, raw_model_output, false);
}

fn formatAnthropicSseWithThinking(alloc: std.mem.Allocator, raw_model_output: []const u8, thinking: bool) ![]u8 {
    return formatAnthropicSsePol(alloc, raw_model_output, thinking, .{});
}

fn formatAnthropicSsePol(alloc: std.mem.Allocator, raw_model_output: []const u8, thinking: bool, pol: grammar_req.ToolPolicy) ![]u8 {
    const Ctx = struct {
        alloc: std.mem.Allocator,
        pol: grammar_req.ToolPolicy,
        out: std.ArrayList(u8) = .empty,
        block_idx: usize = 0,
        saw_tool: bool = false,
        fn cb(self: *@This(), ev: stream_decoder.Event) !void {
            var idx_buf: [16]u8 = undefined;
            const idx_s = std.fmt.bufPrint(&idx_buf, "{d}", .{self.block_idx}) catch "0";
            switch (ev.kind) {
                .thinking => {
                    try self.out.appendSlice(self.alloc, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":");
                    try self.out.appendSlice(self.alloc, idx_s);
                    try self.out.appendSlice(self.alloc, ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":");
                    try self.out.appendSlice(self.alloc, idx_s);
                    try self.out.appendSlice(self.alloc, ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"");
                    try appendJsonEscaped(self.alloc, &self.out, ev.data);
                    try self.out.appendSlice(self.alloc, "\"}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":");
                    try self.out.appendSlice(self.alloc, idx_s);
                    try self.out.appendSlice(self.alloc, ",\"delta\":{\"type\":\"signature_delta\",\"signature\":\"zinc\"}}\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":");
                    try self.out.appendSlice(self.alloc, idx_s);
                    try self.out.appendSlice(self.alloc, "}\n\n");
                    self.block_idx += 1;
                },
                .text => {
                    try self.out.appendSlice(self.alloc, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":");
                    try self.out.appendSlice(self.alloc, idx_s);
                    try self.out.appendSlice(self.alloc, ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":");
                    try self.out.appendSlice(self.alloc, idx_s);
                    try self.out.appendSlice(self.alloc, ",\"delta\":{\"type\":\"text_delta\",\"text\":\"");
                    try appendJsonEscaped(self.alloc, &self.out, ev.data);
                    try self.out.appendSlice(self.alloc, "\"}}\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":");
                    try self.out.appendSlice(self.alloc, idx_s);
                    try self.out.appendSlice(self.alloc, "}\n\n");
                    self.block_idx += 1;
                },
                .tool_call => {
                    if (self.pol.no_tools) return;
                    if (self.pol.single_call and self.saw_tool) return;
                    if (!self.saw_tool) reqlog.tool();
                    self.saw_tool = true;
                    const tc = try parseToolCallAlloc(self.alloc, ev.data);
                    defer tc.deinit(self.alloc);
                    try self.out.appendSlice(self.alloc, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":");
                    try self.out.appendSlice(self.alloc, idx_s);
                    try self.out.appendSlice(self.alloc, ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_zinc_");
                    try self.out.print(self.alloc, "{x}_{s}", .{ responses.newId(), idx_s });
                    try self.out.appendSlice(self.alloc, "\",\"name\":\"");
                    try appendJsonEscaped(self.alloc, &self.out, tc.name);
                    try self.out.appendSlice(self.alloc, "\",\"input\":{}}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":");
                    try self.out.appendSlice(self.alloc, idx_s);
                    try self.out.appendSlice(self.alloc, ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"");
                    try appendJsonEscaped(self.alloc, &self.out, tc.arguments);
                    try self.out.appendSlice(self.alloc, "\"}}\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":");
                    try self.out.appendSlice(self.alloc, idx_s);
                    try self.out.appendSlice(self.alloc, "}\n\n");
                    self.block_idx += 1;
                },
                .stop => {},
            }
        }
    };

    var dec = stream_decoder.StreamDecoder.initWithThinking(alloc, thinking);
    defer dec.deinit();
    var ctx = Ctx{ .alloc = alloc, .pol = pol };
    errdefer ctx.out.deinit(alloc);
    startChunks();
    try ctx.out.print(alloc, "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_zinc_{x}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" ++ model_id ++ "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":0,\"output_tokens\":0}}}}}}\n\n", .{reply_id});
    try dec.feed(raw_model_output, &ctx, Ctx.cb);
    try dec.flush(&ctx, Ctx.cb);

    const stop_reason = if (ctx.saw_tool) "tool_use" else if (reply_truncated or dec.cut_tool) "max_tokens" else if (reply_stop != null) "stop_sequence" else "end_turn";
    try ctx.out.print(alloc, "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\",\"stop_sequence\":{f}}},\"usage\":{f}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n", .{
        stop_reason, std.json.fmt(if (std.mem.eql(u8, stop_reason, "stop_sequence")) reply_stop else null, .{}), AntUsage{ .u = reply_usage },
    });
    return ctx.out.toOwnedSlice(alloc);
}

pub fn sendHttp(fd: libc.fd_t, status: []const u8, content_type: []const u8, body: []const u8) void {
    sendHttpWith(fd, status, content_type, "", body);
}

/// sendHttp with `extra` header lines, each ending in \r\n.
fn sendHttpWith(fd: libc.fd_t, status: []const u8, content_type: []const u8, extra: []const u8, body: []const u8) void {
    // Early 200 headers already committed the status (see tickJson): only the
    // body follows, whatever it is (success JSON or an error JSON). Writing a
    // second status line would corrupt the response.
    if (ka_sent and ka_fd != null and ka_fd.? == fd) {
        writeAll(fd, body) catch {};
        return;
    }
    var hdr_buf: [384]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n{s}Connection: close\r\n\r\n",
        .{ status, content_type, body.len, extra },
    ) catch return;
    writeAll(fd, hdr) catch return;
    writeAll(fd, body) catch {};
}

/// The body's top-level "stream" is true (not a "stream" key inside messages or tools).
pub fn wantsStream(alloc: std.mem.Allocator, req: []const u8) bool {
    const at = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return false;
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, req[at + 4 ..], .{}) catch return false;
    defer parsed.deinit();
    return streamOf(parsed.value);
}

/// wantsStream of a body parsed already.
fn streamOf(root: ?std.json.Value) bool {
    const r = root orelse return false;
    if (r != .object) return false;
    const v = r.object.get("stream") orelse return false;
    return v == .bool and v.bool;
}

/// Tokens generated before `</think>`: 0 when thinking is off.
pub fn reasoningTokens(tok: *const bpe.Tokenizer, ids: []const u32, thinking: bool) usize {
    if (!thinking) return 0;
    const end = tok.special_to_id.get("</think>") orelse return 0;
    var n: usize = 0;
    for (ids) |id| {
        if (id == end) break;
        n += 1;
    }
    return n;
}

test "wantsStream reads the top-level stream field only" {
    const a = std.testing.allocator;
    const head = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n";
    try std.testing.expect(wantsStream(a, head ++ "{\"stream\" : true,\"messages\":[]}"));
    try std.testing.expect(!wantsStream(a, head ++ "{\"stream\":false,\"messages\":[{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"x\",\"input\":{\"stream\":true}}]}]}"));
    try std.testing.expect(!wantsStream(a, head ++ "{\"messages\":[]}"));
    try std.testing.expect(!wantsStream(a, head ++ "not json \"stream\":true"));
}

const sampler = @import("../tok/sampler.zig");
const reqlog = @import("reqlog.zig");

pub const ReqGenParams = struct {
    max_tokens: usize,
    sample: sampler.SampleParams,
    stops: []const []const u8 = &.{}, // request stop strings (point into the request JSON)
    seed: ?u64 = null,
    include_usage: bool = false,
    timings_per_token: bool = false,
    raw_reasoning: bool = false,
    no_tools: bool = false, // tool_choice none: no call reaches the client
    single_call: bool = false, // parallel_tool_calls:false / disable_parallel_tool_use:true
};

/// Chat options this server cannot honor: n above 1, max_tokens of 0 or less
/// (-1 is llama.cpp's "no limit"), and non-number temperature / top_p.
fn paramError(root: ?std.json.ObjectMap) ?anyerror {
    const obj = root orelse return null;
    if (obj.get("n")) |n| if (n != .null and !(n == .integer and n.integer == 1)) return error.UnsupportedN;
    for ([_][]const u8{ "max_tokens", "max_completion_tokens", "max_output_tokens" }) |k| {
        if (obj.get(k)) |v| if (v != .null) {
            if (v != .integer or !(v.integer == -1 or v.integer >= 1)) return error.InvalidMaxTokens;
        };
    }
    for ([_][]const u8{ "temperature", "top_p" }) |k| {
        if (obj.get(k)) |v| if (v != .null and v != .integer and v != .float) {
            sampling_top_p = std.mem.eql(u8, k, "top_p");
            return error.InvalidSampling;
        };
    }
    // the rest of the sampling fields are silently ignored when mistyped, then
    // served with defaults: reject instead (a client that meant to set them
    // would never know its value was dropped)
    for ([_][]const u8{ "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", think_req.presence_field }) |k| {
        if (obj.get(k)) |v| if (v != .null and v != .integer and v != .float) return error.InvalidSampling;
    }
    if (obj.get("top_k")) |v| if (v != .null and !(v == .integer and v.integer >= 0)) return error.InvalidSampling;
    if (obj.get("seed")) |v| if (v != .null and v != .integer) return error.InvalidSampling;
    return null;
}

/// Which field the last InvalidSampling named (set by paramError, read by ChatFailure on
/// the same request thread).
threadlocal var sampling_top_p: bool = false;

/// Sampling for one request by turn mode (turn_mode.zig): harness turns fill
/// unset fields from generation_config over the Qwen mode defaults; API turns
/// keep the client's fields over the neutral base (effectiveClient), and only a
/// client that sent nothing gets default_sample over the mode defaults.
pub fn applySample(p: sampler.SampleParams, default_sample: sampler.SampleParams, thinking: bool, tools_present: bool, feats: turn_mode.Features) sampler.SampleParams {
    const mode_defaults = sampler.modelDefaults(thinking, tools_present);
    return if (feats.zinc_defaults) sampler.effectiveOver(p, sampler.effectiveOver(default_sample, mode_defaults)) else sampler.effectiveClient(p, sampler.effectiveOver(default_sample, mode_defaults));
}

pub fn parseGenParams(alloc: std.mem.Allocator, body: []const u8, default_max: usize, default_sample: sampler.SampleParams) ReqGenParams {
    // fields a client sends win verbatim; the rest start from the server defaults.
    // Given-tracking (SamplerParams.given) records only what THIS client sent (the
    // seeded default_sample's bits are cleared), so effectiveClient can apply the
    // /v1 rule afterwards.
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch return genParams(null, default_max, default_sample);
    defer parsed.deinit();
    return genParams(if (parsed.value == .object) parsed.value.object else null, default_max, default_sample);
}

/// parseGenParams over a body parsed already (null: not an object).
pub fn genParams(root: ?std.json.ObjectMap, default_max: usize, default_sample: sampler.SampleParams) ReqGenParams {
    var out = ReqGenParams{ .max_tokens = default_max, .sample = default_sample };
    out.sample.given = 0;
    const obj = root orelse return out;
    const pol = grammar_req.toolPolicy(obj);
    out.no_tools = pol.no_tools;
    out.single_call = pol.single_call;
    if (obj.get("stream_options")) |options| {
        if (options == .object) {
            if (options.object.get("include_usage")) |usage| out.include_usage = usage == .bool and usage.bool;
        }
    }
    if (obj.get("timings_per_token")) |v| out.timings_per_token = v == .bool and v.bool;
    if (obj.get("reasoning_format")) |v| out.raw_reasoning = v == .string and std.mem.eql(u8, v.string, "none");
    // the first one given as a number (null skips); the context bounds any size
    for ([_][]const u8{ "max_tokens", "max_completion_tokens", "max_output_tokens", "n_predict" }) |k| {
        const mt = obj.get(k) orelse continue;
        if (mt != .integer) continue;
        if (mt.integer == -1) out.max_tokens = std.math.maxInt(usize);
        if (mt.integer > 0) out.max_tokens = @intCast(mt.integer);
        break;
    }
    if (obj.get("n_predict")) |v| {
        if (v == .integer and v.integer == 0) out.max_tokens = 0;
    }
    if (obj.get("temperature")) |t| if (t != .null) {
        const tf: f32 = switch (t) {
            .float => @floatCast(t.float),
            .integer => @floatFromInt(t.integer),
            else => 0.0,
        };
        out.sample.temperature = std.math.clamp(tf, 0.0, 2.0);
        out.sample.given |= sampler.SampleParams.given_temperature;
    };
    if (obj.get("top_p")) |tp| if (tp != .null) {
        const pf: f32 = switch (tp) {
            .float => @floatCast(tp.float),
            .integer => @floatFromInt(tp.integer),
            else => 0.95,
        };
        out.sample.top_p = std.math.clamp(pf, 0.05, 1.0);
        out.sample.given |= sampler.SampleParams.given_top_p;
    };
    if (obj.get("min_p")) |mp| if (mp != .null) {
        const f: f32 = switch (mp) {
            .float => @floatCast(mp.float),
            .integer => @floatFromInt(mp.integer),
            else => 0,
        };
        out.sample.min_p = std.math.clamp(f, 0.0, 1.0);
        out.sample.given |= sampler.SampleParams.given_min_p;
    };
    // repetition guards (OpenAI's presence/frequency, HF's multiplicative repetition):
    // accepted on every API (OpenAI, Anthropic, Responses) as extension fields; signals
    // other than temperature/top_p/top_k (Anthropic's own sampling) stay off here.
    if (obj.get("presence_penalty")) |v| if (v != .null) {
        const f: f32 = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => 0,
        };
        out.sample.presence_penalty = std.math.clamp(f, -2.0, 2.0);
        out.sample.given |= sampler.SampleParams.given_presence;
    };
    if (obj.get("frequency_penalty")) |v| if (v != .null) {
        const f: f32 = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => 0,
        };
        out.sample.frequency_penalty = std.math.clamp(f, -2.0, 2.0);
        out.sample.given |= sampler.SampleParams.given_frequency;
    };
    if (obj.get("repetition_penalty")) |v| if (v != .null) {
        const f: f32 = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => 1,
        };
        out.sample.repetition_penalty = std.math.clamp(f, 0.0, 2.0);
        out.sample.given |= sampler.SampleParams.given_repetition;
    };
    if (obj.get("seed")) |sd| {
        if (sd == .integer) out.seed = @bitCast(sd.integer);
    }
    if (obj.get("top_k")) |tk| {
        if (tk == .integer and tk.integer >= 0) {
            out.sample.top_k = @intCast(@min(tk.integer, 1 << 20));
            out.sample.given |= sampler.SampleParams.given_top_k;
        }
    }
    return out;
}

pub const Prompt = struct {
    ids: []u32,
    thinking: bool,
    images: [][]u8 = &.{}, // base64, one per <|image_pad|> in ids
    rendered: []u8 = &.{}, // chat.encode text for these ids (capture; freed in deinit)
    headers_sent: bool = false, // a stream's headers went out before the image encode

    pub fn deinit(p: Prompt, alloc: std.mem.Allocator) void {
        alloc.free(p.ids);
        alloc.free(p.rendered);
        for (p.images) |im| alloc.free(im);
        alloc.free(p.images);
    }
};

fn imageOpts(cfg: ServerConfig, hook: ?engine.Hook) engine.vision_input.Opts {
    return .{ .pool = cpuPool(cfg), .gpu = gpuOf(cfg), .hook = hook, .max_pixels = cfg.image_max_pixels, .resident = cfg.vision_resident, .cache = cfg.image_cache, .log = cfg.io != null };
}

/// Decode and resize the prompt's images: a bad one is refused here, before any encoding.
fn planImages(alloc: std.mem.Allocator, cfg: ServerConfig, tok: *const bpe.Tokenizer, prompt: *const Prompt) !?engine.vision_input.Plan {
    if (prompt.images.len == 0) return null;
    // with the scheduler, decode runs meanwhile: the image cache, pool and GPU are shared
    if (cfg.scheduler) |s| s.pause();
    defer if (cfg.scheduler) |s| s.unpause();
    const v = visionOf(cfg) orelse return error.NoVision;
    const pad = tok.special_to_id.get("<|image_pad|>") orelse return error.NoVision;
    var o = imageOpts(cfg, null);
    // an unset budget leaves the reply 1024 tokens of the context
    const text = prompt.ids.len - prompt.images.len + 1024;
    o.room = if (maxContext(cfg) > text) maxContext(cfg) - text else 0;
    return try engine.vision_input.plan(alloc, v, prompt.ids, pad, prompt.images, o);
}

/// Encode the prompt's images (under the model lock) and expand each pad to its patch count.
/// Null when there are none; deinit the result after the request (the session's images
/// point into it). `abort` (a draft's preempt flag) ends it between encoder layers.
pub fn withImages(alloc: std.mem.Allocator, cfg: ServerConfig, tok: *const bpe.Tokenizer, prompt: *Prompt) !?engine.vision_input.Out {
    return withImagesHook(alloc, cfg, tok, prompt, null);
}

/// withImages with an extra per-layer abort check (read-ahead: the scheduler's preempt).
pub fn withImagesHook(alloc: std.mem.Allocator, cfg: ServerConfig, tok: *const bpe.Tokenizer, prompt: *Prompt, abort: ?*const std.atomic.Value(bool)) !?engine.vision_input.Out {
    var p = try planImages(alloc, cfg, tok, prompt) orelse return null;
    defer p.deinit(alloc);
    const hook: ?engine.Hook = if (abort) |flag| .{ .ctx = @constCast(flag), .f = abortCheck } else null;
    return try encodeImages(alloc, cfg, tok, prompt, &p, hook);
}

fn abortCheck(ctx: *anyopaque) anyerror!void {
    const flag: *const std.atomic.Value(bool) = @ptrCast(@alignCast(ctx));
    if (flag.load(.acquire)) return error.ClientDisconnected;
    try shutdown.chunkCheck(ctx);
}

/// withImages after planImages; `hook` runs after each encoder layer.
fn encodeImages(alloc: std.mem.Allocator, cfg: ServerConfig, tok: *const bpe.Tokenizer, prompt: *Prompt, p: *engine.vision_input.Plan, hook: ?engine.Hook) !engine.vision_input.Out {
    const pad = tok.special_to_id.get("<|image_pad|>").?;
    if (cfg.scheduler) |s| s.pause();
    defer if (cfg.scheduler) |s| s.unpause();
    // a stop ends it between encoder layers, so the scheduler's pause lifts (sys/shutdown.zig)
    var none: u8 = 0;
    const h = hook orelse engine.Hook{ .ctx = &none, .f = shutdown.chunkCheck };
    var vis = try engine.vision_input.run(alloc, visionOf(cfg) orelse return error.NoVision, p, prompt.ids, pad, imageOpts(cfg, h));
    errdefer vis.deinit(alloc);
    const expanded = try alloc.dupe(u32, vis.ids);
    alloc.free(prompt.ids);
    prompt.ids = expanded;
    return vis;
}

/// A stream's progress while its images are encoded: llama.cpp's prompt_progress for clients
/// that ask (return_progress; its UI shows a percentage), else the usual keep-alive.
const ImageProgress = struct {
    ka: KeepAlive,
    progress: bool,
    done: usize = 0,
    total: usize = 0,
    t0: i64,

    fn f(ctx: *anyopaque) anyerror!void {
        const p: *ImageProgress = @ptrCast(@alignCast(ctx));
        if (shutdown.requested()) return error.ShuttingDown;
        if (!p.progress) return keepAlive(@ptrCast(&p.ka));
        try checkConnection(p.ka.fd);
        var buf: [160]u8 = undefined;
        try writeAll(p.ka.fd, try std.fmt.bufPrint(&buf, "data: {{\"choices\":[],\"prompt_progress\":{{\"total\":{d},\"cache\":0,\"processed\":{d},\"time_ms\":{d}}}}}\n\n", .{ p.total, p.done, nowMs() - p.t0 }));
    }

    fn layer(ctx: *anyopaque) anyerror!void {
        const p: *ImageProgress = @ptrCast(@alignCast(ctx));
        p.done += 1;
        return f(ctx);
    }
};

fn wantsProgress(root: ?std.json.ObjectMap) bool {
    const v = (root orelse return false).get("return_progress") orelse return false;
    return v == .bool and v.bool;
}

pub const sse_headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";

/// Request body -> prompt token ids. `thinking` says the prompt ends inside an open <think>.
/// Tokenize `body` up to `max_ids` prompt tokens; past that, error.ContextTooLong
/// (the loopback callers that only count ids then over-count by at most one
/// segment — bounded work, which is the point: a 2 MiB tool result must not
/// tokenize whole). maxInt: no cap.
pub fn promptIdsCapped(alloc: std.mem.Allocator, tok: *const bpe.Tokenizer, api: chat.Api, body: []const u8, opts: chat.Options, max_ids: usize) !Prompt {
    engine.ttft.begin();
    const t0 = engine.ttft.now();
    defer engine.ttft.add(.tokenize, t0);
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const prompt = try chat.encode(arena.allocator(), api, body, opts);
    if (opts.ascii_only) {
        std.debug.print("zn serve: ASCII-only input: {d} dropped, {d} replaced\n", .{
            prompt.ascii_stats.dropped, prompt.ascii_stats.replaced,
        });
    }
    const images = try alloc.alloc([]u8, prompt.images.len);
    var n: usize = 0;
    errdefer {
        for (images[0..n]) |im| alloc.free(im);
        alloc.free(images);
    }
    for (images, prompt.images) |*d, s| {
        d.* = try alloc.dupe(u8, s);
        n += 1;
    }
    const rendered = try prompt.text(alloc);
    errdefer alloc.free(rendered);
    // Tokenize segment by segment, stopping the moment the prompt passes the
    // cap: a multi-MB tool result must cost ~cap tokens of work, not its whole
    // length (serve-fuzz: a 2 MiB result once asked for 80 MiB at once).
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    for (prompt.segments) |seg| {
        if (seg.special) {
            const part = try tok.encode(alloc, seg.text);
            defer alloc.free(part);
            if (ids.items.len + part.len > max_ids) return error.ContextTooLong;
            try ids.appendSlice(alloc, part);
        } else {
            const part = try tok.encodeOrdinaryFrom(alloc, seg.text, ids.items.len, max_ids);
            defer alloc.free(part.ids);
            if (part.over) return error.ContextTooLong;
            try ids.appendSlice(alloc, part.ids);
        }
    }
    return .{ .ids = try ids.toOwnedSlice(alloc), .thinking = prompt.effort != .off, .images = images, .rendered = rendered };
}

pub fn promptIds(alloc: std.mem.Allocator, tok: *const bpe.Tokenizer, api: chat.Api, body: []const u8, opts: chat.Options) !Prompt {
    return promptIdsCapped(alloc, tok, api, body, opts, std.math.maxInt(usize));
}

/// Whether an EOF from this thread's client means it left (connection() sets it once the
/// request is read). One that had already shut its write side then (a half-close) may still
/// be reading: for it only an error or a hangup counts.
threadlocal var eof_means_gone: bool = false;

/// Whether the client left. A proxy that gives up closes its socket: over TCP a FIN, which
/// is no hangup until a write fails, and a buffered reply writes nothing until it is done
/// (issue #71: each LiteLLM attempt that timed out ran on to the context limit). So the
/// EOF is read.
pub fn checkConnection(fd: libc.fd_t) !void {
    var fds = [_]libc.pollfd{.{ .fd = fd, .events = if (eof_means_gone) libc.POLL.IN else 0, .revents = 0 }};
    if (libc.poll(&fds, fds.len, 0) <= 0) return;
    if (fds[0].revents & ~@as(i16, libc.POLL.IN) != 0 or atEof(fd)) return error.ClientDisconnected;
}

/// After POLLIN: the client's EOF, or bytes past its request (read and dropped: one request
/// a connection).
fn atEof(fd: libc.fd_t) bool {
    var buf: [512]u8 = undefined;
    const n = libc.read(fd, &buf, buf.len);
    return n == 0 or (n < 0 and libc.errno(n) != .INTR);
}

/// The client has shut its write side already (its EOF is waiting); surplus bytes are dropped.
fn halfClosed(fd: libc.fd_t) bool {
    for (0..64) |_| {
        var fds = [_]libc.pollfd{.{ .fd = fd, .events = libc.POLL.IN, .revents = 0 }};
        if (libc.poll(&fds, fds.len, 0) <= 0 or fds[0].revents & @as(i16, libc.POLL.IN) == 0) return false;
        var buf: [512]u8 = undefined;
        if (libc.read(fd, &buf, buf.len) <= 0) return true;
    }
    return false;
}

fn clientGone(ctx: *anyopaque) anyerror!void {
    if (shutdown.requested()) return error.ShuttingDown;
    try checkConnection(@as(*const libc.fd_t, @ptrCast(@alignCast(ctx))).*);
}

fn bufferedHook(ctx: *anyopaque) anyerror!void {
    // prefill chunks of a buffered reply: early headers + whitespace keep-alives
    const f: *const libc.fd_t = @ptrCast(@alignCast(ctx));
    try tickJson(f.*);
}

fn generateBuffered(fd: ?libc.fd_t, lm: *engine.Session, alloc: std.mem.Allocator, prompt: []const u32, max_tokens: usize, stop_id: ?u32, sample: sampler.SampleParams, tok: ?*const bpe.Tokenizer, stop_list: []const []const u8) ![]u32 {
    const Buffer = struct {
        fd: ?libc.fd_t,
        alloc: std.mem.Allocator,
        tok: ?*const bpe.Tokenizer,
        filt: stops.StopFilter,
        safe: std.ArrayList(u8) = .empty,
        tmp: std.ArrayList(u8) = .empty,
        ids: std.ArrayList(u32) = .empty,

        fn onToken(self: *@This(), id: u32) !void {
            if (shutdown.requested()) return error.StopSequence; // a clean, short reply
            if (self.fd) |f| {
                try tickJson(f);
                try checkConnection(f);
            }
            try self.ids.append(self.alloc, id);
            // with stop strings, watch the text and end at the first one
            if (self.tok == null or self.filt.stops.len == 0) return;
            self.tmp.clearRetainingCapacity();
            try self.tok.?.appendDecodedToken(self.alloc, &self.tmp, id);
            try self.filt.push(self.alloc, self.tmp.items, &self.safe);
            if (self.filt.hit != null) return error.StopSequence;
        }
    };
    if (fd) |f| {
        armWire(f); // kept after return: the reply's sendHttp sees early headers
        try checkConnection(f);
    }
    // a long prefill notices a client that left between chunks, not only at the first token,
    // and sends early headers + whitespace keep-alives (tickJson) while it runs
    var hook_fd = fd orelse -1;
    if (fd != null) lm.st.chunk_hook = .{ .ctx = @ptrCast(&hook_fd), .f = bufferedHook };
    defer if (fd != null) {
        lm.st.chunk_hook = null;
    };
    var buffer = Buffer{ .fd = fd, .alloc = alloc, .tok = tok, .filt = .{ .stops = stop_list } };
    defer buffer.ids.deinit(alloc);
    defer buffer.filt.deinit(alloc);
    defer buffer.safe.deinit(alloc);
    defer buffer.tmp.deinit(alloc);
    _ = try lm.generateStream(alloc, prompt, max_tokens, stop_id, sample, &buffer, Buffer.onToken);
    if (fd) |f| {
        try tickJson(f);
        try checkConnection(f);
    }
    return buffer.ids.toOwnedSlice(alloc);
}

/// `text` up to the earliest stop string (the stop string is not part of the reply);
/// a marked decode's marks are skipped, as the live StopFilter skips them.
fn cutAtStop(alloc: std.mem.Allocator, text: []const u8, stop_list: []const []const u8) ![]const u8 {
    const c = try stops.cut(alloc, stop_list, text);
    reply_stop = c.hit;
    return text[0..c.end];
}

pub const Response = struct { status: []const u8, content_type: []const u8, body: []u8, extra: []const u8 = "" }; // extra: header lines, each ending in \r\n

fn requestTarget(req: []const u8) []const u8 {
    const line = std.mem.sliceTo(req, '\r');
    const method = std.mem.cutScalar(u8, line, ' ') orelse return "";
    return std.mem.sliceTo(method[1], ' ');
}

fn requestPath(req: []const u8) []const u8 {
    return std.mem.sliceTo(requestTarget(req), '?');
}

fn getRoute(req: []const u8, path: []const u8) bool {
    return std.mem.startsWith(u8, req, "GET ") and std.mem.eql(u8, requestPath(req), path);
}

fn jsonResponse(alloc: std.mem.Allocator, value: anytype) !Response {
    return .{
        .status = "200 OK",
        .content_type = "application/json",
        .body = try std.json.Stringify.valueAlloc(alloc, value, .{}),
    };
}

pub fn contextSize(cfg: ServerConfig) usize {
    if (cfg.slots) |sl| return sl.settings.max_context;
    if (cfg.loaded_model) |lm| return lm.max_context;
    return 0;
}

/// The engine's side of /zinc/stats (slot figures as of their last request).
const hal = @import("../gpu/hal.zig");

/// /health's and /zinc/stats' gpu state: none (no Gpu wired), ok (live), retired
/// (the device path failed and the host serves now; `gpu_error` names it).
fn gpuState(cfg: ServerConfig) hal.GpuState {
    // a retired device loses its pointers (scheduler retireDevices nulls st.gpu),
    // so the latch answers even with no live Gpu: retired, not none.
    if (hal.isRetired()) return .{ .state = "retired", .error_name = hal.retiredError() orelse "GpuDead" };
    if (gpuOf(cfg)) |x| return if (x.dead()) .{ .state = "retired", .error_name = hal.retiredError() orelse "GpuDead" } else .{ .state = "ok" };
    return .{};
}

fn engineStats(cfg: ServerConfig) zstats.Engine {
    const gs = gpuState(cfg);
    var e: zstats.Engine = .{ .model = model_id, .loaded = hasModel(cfg), .context_limit = contextSize(cfg), .experts = cfg.experts_mode, .gpu_error = gs.error_name, .gpu_state = gs.state };
    var dev: ?*engine.devstep.Dev = null;
    if (cfg.slots) |sl| {
        while (!sl.lock.tryLock()) std.atomic.spinLoopHint();
        defer sl.lock.unlock();
        e.generating = if (cfg.scheduler) |s| s.real_active.load(.monotonic) > 0 else sl.active != null;
        var newest: u64 = 0;
        for (sl.stats) |st| if (st.live and st.used >= newest) {
            newest = st.used;
            e.context_used = st.tokens;
        };
        dev = sl.settings.dev;
    } else if (cfg.loaded_model) |lm| {
        e.context_used = lm.history.items.len;
        dev = lm.st.dev;
    }
    if (dev) |d| if (d.xc) |xc| {
        e.expert_cache = .{
            .hits = @atomicLoad(u64, &xc.s.hits, .monotonic),
            .lookups = @atomicLoad(u64, &xc.s.lookups, .monotonic),
            .fills = @atomicLoad(u64, &xc.s.fills, .monotonic),
            .uses = @atomicLoad(u64, &xc.uses, .monotonic),
            .served = @atomicLoad(u64, &xc.s.hits, .monotonic) + @atomicLoad(u64, &xc.res_uses, .monotonic),
        };
    };
    if (engine.xadapt.active) |a| e.vram_plan = a.report();
    if (engine.placement.current) |p| e.planned = engine.placement.planned(p);
    if (cfg.tools) |rt| {
        if (rt.env.warm) |p| e.warm_shells = p.stats();
    }
    return e;
}

/// The vision tower, loading it now if lazy (null: none, or it failed to load).
fn visionOf(cfg: ServerConfig) ?*const engine.vision.Vision {
    return cfg.vision orelse if (cfg.vision_lazy) |l| l.get() else null;
}

fn hasVision(cfg: ServerConfig) bool {
    return cfg.vision != null or cfg.vision_lazy != null;
}

fn props(alloc: std.mem.Allocator, cfg: ServerConfig, full_path: bool) !Response {
    const ready = hasModel(cfg) and cfg.tokenizer != null;
    // report the sampling a request that sends none would get: default_sample over
    // the thinking-on, no-tools mode defaults (generation_config already folded in)
    const real = sampler.effective(cfg.default_sample, true, false);
    return jsonResponse(alloc, .{
        .role = "model",
        .model_path = if (full_path) cfg.model_path orelse "" else std.fs.path.basename(cfg.model_path orelse ""),
        .commit = @import("build_info").commit, // zn eval keys its history on these two
        .grammar = cfg.grammar,
        .total_slots = if (cfg.slots) |sl| sl.sessions.len else @as(usize, @intFromBool(cfg.loaded_model != null)),
        .default_generation_settings = .{
            .n_ctx = contextSize(cfg),
            .params = .{
                .n_predict = cfg.max_tokens,
                .temperature = real.temperature,
                .top_k = real.top_k,
                .top_p = real.top_p,
                .min_p = real.min_p,
                .presence_penalty = real.presence_penalty,
                .frequency_penalty = real.frequency_penalty,
                .repetition_penalty = real.repetition_penalty,
            },
        },
        // The encoder is native Zig. Expose its reasoning delimiters for the UI's template check.
        .chat_template = if (ready) "{# ZInC native chat encoder: <think>...</think> #}" else "",
        .chat_template_caps = .{ .reasoning_effort_levels = if (ready)
            @as([]const []const u8, &.{ "low", "high", "xhigh" })
        else
            @as([]const []const u8, &.{}) },
        .modalities = .{ .vision = ready and hasVision(cfg), .audio = false, .video = false },
        .cors_proxy_enabled = false,
        .ui_agent = false,
        .warming = engine.warm.status(),
    });
}

fn slotsResponse(alloc: std.mem.Allocator, cfg: ServerConfig) !Response {
    const Slot = struct { id: usize, n_ctx: usize, is_processing: bool };
    const n = if (cfg.slots) |sl| sl.sessions.len else @as(usize, @intFromBool(cfg.loaded_model != null));
    const sl = cfg.slots;
    const result = try alloc.alloc(Slot, n);
    defer alloc.free(result);
    for (result, 0..) |*slot, id| slot.* = .{ .id = id, .n_ctx = contextSize(cfg), .is_processing = if (sl) |x| x.processing(id) else false };
    return jsonResponse(alloc, result);
}

fn tokenize(alloc: std.mem.Allocator, cfg: ServerConfig, req: []const u8) !Response {
    if (cfg.tokenizer) |tok| valid: {
        const body = std.mem.indexOf(u8, req, "\r\n\r\n") orelse break :valid;
        const parsed = std.json.parseFromSlice(std.json.Value, alloc, req[body + 4 ..], .{}) catch break :valid;
        defer parsed.deinit();
        if (parsed.value != .object) break :valid;
        const content = parsed.value.object.get("content") orelse break :valid;
        if (content != .string or !std.unicode.utf8ValidateSlice(content.string)) break :valid;
        const ids = try tok.encode(alloc, content.string);
        defer alloc.free(ids);
        return jsonResponse(alloc, .{ .tokens = ids });
    } else return .{
        .status = "503 Service Unavailable",
        .content_type = "application/json",
        .body = try alloc.dupe(u8, "{\"error\":{\"message\":\"No tokenizer loaded\"}}"),
    };
    return .{
        .status = "400 Bad Request",
        .content_type = "application/json",
        .body = try alloc.dupe(u8, "{\"error\":{\"message\":\"Expected a content string\"}}"),
    };
}

fn chatApi(req: []const u8) ?chat.Api {
    const routes = [_]struct { []const u8, chat.Api }{
        .{ "POST /v1/chat/completions", .openai },
        .{ "POST /v1/messages", .anthropic },
        .{ "POST /v1/responses", .responses },
    };
    for (routes) |r| {
        // a query string may follow (Claude Code sends /v1/messages?beta=true)
        if (std.mem.startsWith(u8, req, r[0]) and req.len > r[0].len and (req[r[0].len] == ' ' or req[r[0].len] == '?')) return r[1];
    }
    return null;
}

test "routes accept a query string" {
    try std.testing.expectEqual(chat.Api.anthropic, chatApi("POST /v1/messages?beta=true HTTP/1.1").?);
    try std.testing.expectEqual(chat.Api.openai, chatApi("POST /v1/chat/completions HTTP/1.1").?);
    try std.testing.expectEqual(@as(?chat.Api, null), chatApi("POST /v1/messagesx HTTP/1.1"));
}

threadlocal var refusal_body_buf: [1024]u8 = undefined;

const ChatFailure = struct {
    status: []const u8,
    body: []const u8,

    fn init(api: chat.Api, comptime status: []const u8, comptime openai_type: []const u8, comptime anthropic_type: []const u8, comptime message: []const u8) ChatFailure {
        return .{
            .status = status,
            .body = switch (api) {
                // OpenAI: type invalid_request_error, the specific reason in code
                .openai => if (comptime std.mem.eql(u8, openai_type, "context_length_exceeded"))
                    "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"" ++ openai_type ++ "\",\"param\":\"messages\",\"message\":\"" ++ message ++ "\"}}"
                else
                    "{\"error\":{\"type\":\"" ++ openai_type ++ "\",\"message\":\"" ++ message ++ "\"}}",
                .responses => "{\"error\":{\"type\":\"" ++ openai_type ++ "\",\"message\":\"" ++ message ++ "\"}}",
                .anthropic => "{\"type\":\"error\",\"error\":{\"type\":\"" ++ anthropic_type ++ "\",\"message\":\"" ++ message ++ "\"}}",
            },
        };
    }

    /// init with a runtime message (the fit count in a refusal); the caller owns the bytes.
    fn initRt(api: chat.Api, comptime status: []const u8, msg: []const u8, buf: []u8) ChatFailure {
        const fb = struct {
            fn f(b: []u8, comptime fmt: []const u8, m: []const u8) ?[]const u8 {
                return std.fmt.bufPrint(b, fmt, .{m}) catch null;
            }
        }.f;
        const body = switch (api) {
            .openai => fb(buf, "{{\"error\":{{\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\",\"param\":\"messages\",\"message\":\"{s}\"}}}}", msg),
            .responses => fb(buf, "{{\"error\":{{\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\",\"param\":\"messages\",\"message\":\"{s}\"}}}}", msg),
            .anthropic => fb(buf, "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\",\"message\":\"{s}\"}}}}", msg),
        } orelse return init(api, status, "invalid_request_error", "context_length_exceeded", "context too large for available memory");
        return .{ .status = status, .body = body };
    }

    fn shuttingDown(api: chat.Api) ChatFailure {
        return init(api, "503 Service Unavailable", "server_shutting_down", "overloaded_error", "the server is shutting down (Ctrl+C): retry in a moment, or start it again with `zn serve`");
    }

    fn fromError(api: chat.Api, err: anyerror, fit: ?usize) ChatFailure {
        return fromErrorMode(api, err, fit, .api);
    }

    fn fromErrorMode(api: chat.Api, err: anyerror, fit: ?usize, mode: @import("turn_mode.zig").Mode) ChatFailure {
        return switch (err) {
            error.InvalidRequest => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "could not read messages (text content only)"),
            error.InvalidChatTemplateKwargs => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "expected an object or null for chat_template_kwargs"),
            error.InvalidEnableThinking => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "expected true, false or null for enable_thinking"),
            error.InvalidPreserveThinking => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "expected true, false or null for preserve_thinking"),
            error.InvalidReasoningEffort => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "invalid reasoning_effort"),
            error.ConflictingThinkingSettings => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "conflicting thinking settings"),
            error.UnsupportedContent => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "unsupported content: images must be base64 data (no remote URLs); no audio or files"),
            error.PreviousResponseUnsupported => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "previous_response_id is not supported: Zinc keeps no response state; send the whole conversation in input"),
            error.NoVision => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "this server was started without the vision encoder"),
            error.InvalidImage, error.BadImage => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "the image could not be decoded (PNG or JPEG, base64)"),
            error.ImageTooLarge => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "the image is too large (at most 8192 pixels a side, 16.7 million in all)"),
            error.InvalidToolArguments => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "tool call arguments must be a JSON object"),
            error.UnsupportedRole => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "unsupported message role"),
            error.EmptyPrompt => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "prompt contains no tokens"),
            error.ContextTooLong => blk: {
                const msg = @import("friendly_err.zig").tooLongText(mode);
                break :blk initRt(api, "400 Bad Request", msg, &refusal_body_buf);
            },
            error.InvalidContextLimit => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "max_context must be a whole number from 1 to the server's context (n_ctx in /props)"),
            error.ContextTooLargeForVram, error.AttentionNotInVram => initRt(api, "400 Bad Request", @import("friendly_err.zig").vramRefusedText(err, mode), &refusal_body_buf),
            error.ContextTooLargeForMemory => blk: {
                // static buffers: ChatFailure.body and its message outlive this frame;
                // `fit` is this request's own (Session.last_fit), never a global another
                // thread's decide() may have reset since — generic text when null.
                const msg = @import("friendly_err.zig").kvRefusedText(fit, mode, &engine.kv_room.refusal_buf);
                break :blk initRt(api, "400 Bad Request", msg, &refusal_body_buf);
            },
            error.OutOfMemory => init(api, "500 Internal Server Error", "server_error", "api_error", "not enough memory for this request: free some RAM (close other apps), or start the server with --lite (a smaller footprint); `zn doctor` shows what this machine can hold"),
            error.InvalidResponseFormat => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "unsupported response_format, tool_choice or tool schema"),
            error.UnsupportedServerTool => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "zinc runs only the web_search and web_fetch server tools"),
            error.ZincToolsUnsupportedHere => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "zinc_tools (all built-ins) is not available on /v1/messages or /v1/responses: use /v1/chat/completions, or a web_search/web_fetch server-tool entry"),
            error.BadDomains => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "allowed_domains or blocked_domains (not both): bare domains, * only in a path"),
            error.UnsupportedN => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "n above 1 is not supported: one choice per request"),
            error.InvalidMaxTokens => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "max_tokens must be a positive integer"),
            error.TooManyStops => init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "at most 8 stop strings"),
            // a plain invalid_request_error: not initRt, whose body says context_length_exceeded
            error.InvalidSampling => if (sampling_top_p)
                init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "top_p must be a number")
            else
                init(api, "400 Bad Request", "invalid_request_error", "invalid_request_error", "temperature must be a number"),
            error.ShuttingDown => shuttingDown(api),
            // waited past the queue timeout for KV room other requests held (kv_share.zig)
            error.MemoryBusy => if (api == .anthropic)
                init(api, "529 Overloaded", "", "overloaded_error", "the model's memory is held by other requests; retry in a moment")
            else
                init(api, "503 Service Unavailable", "overloaded", "", "the model's memory is held by other requests; retry in a moment"),
            else => init(api, "500 Internal Server Error", "server_error", "api_error", "chat generation failed: retry next moment; if it keeps failing, `zn doctor` names the problem and its fix"),
        };
    }
};

pub fn reportChatFailure(fd: libc.fd_t, api: chat.Api, err: anyerror, streaming: bool, fit: ?usize) void {
    reportChatFailureMode(fd, api, err, streaming, fit, .api);
}

pub fn reportChatFailureMode(fd: libc.fd_t, api: chat.Api, err: anyerror, streaming: bool, fit: ?usize, mode: @import("turn_mode.zig").Mode) void {
    std.debug.print("{s}: {s}\n", .{ switch (api) {
        .openai => "/v1/chat/completions",
        .anthropic => "/v1/messages",
        .responses => "/v1/responses",
    }, @errorName(err) });
    if (err == error.ClientDisconnected or err == error.SocketWriteFailed) return;

    const failure = ChatFailure.fromErrorMode(api, err, fit, mode);
    if (!streaming) {
        if (err == error.MemoryBusy) return sendHttpWith(fd, failure.status, "application/json", "Retry-After: 10\r\n", failure.body);
        sendHttp(fd, failure.status, "application/json", failure.body);
        return;
    }
    var buf: [512]u8 = undefined;
    if (api == .responses) { // response.error is {code, message}: unwrap {"error":{"type":..}}
        const inner = failure.body["{\"error\":{\"type\"".len .. failure.body.len - 1];
        const ev = std.fmt.bufPrint(&buf, "event: response.failed\ndata: {{\"type\":\"response.failed\",\"response\":{{\"status\":\"failed\",\"error\":{{\"code\"{s}}}}}\n\n", .{inner}) catch unreachable;
        writeAll(fd, ev) catch {};
        return;
    }
    const event = std.fmt.bufPrint(&buf, "{s}data: {s}\n\n{s}", .{
        if (api == .anthropic) "event: error\n" else "",
        failure.body,
        if (api == .openai) "data: [DONE]\n\n" else "",
    }) catch unreachable;
    writeAll(fd, event) catch {};
}

test "a failed Responses stream: response.error is {code, message}" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no AF_UNIX socketpair
    var fds: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(0, std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
    defer _ = std.c.close(fds[1]);
    reportChatFailure(fds[0], .responses, error.InvalidRequest, true, null);
    _ = std.c.close(fds[0]);
    var buf: [1024]u8 = undefined;
    const n: usize = @intCast(std.c.read(fds[1], &buf, buf.len));
    const line = buf[std.mem.indexOf(u8, buf[0..n], "data: ").? + 6 .. std.mem.lastIndexOf(u8, buf[0..n], "\n\n").?];
    const v = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, line, .{});
    defer v.deinit();
    const e = v.value.object.get("response").?.object.get("error").?.object;
    try std.testing.expectEqualStrings("invalid_request_error", e.get("code").?.string);
    try std.testing.expect(e.get("message") != null and e.get("error") == null);
}

test "a request that waited past the bound for memory: 503, 529 to Anthropic, Retry-After" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no AF_UNIX socketpair
    for ([_]chat.Api{ .openai, .anthropic }) |api| {
        var fds: [2]std.c.fd_t = undefined;
        try std.testing.expectEqual(0, std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
        defer _ = std.c.close(fds[1]);
        reportChatFailure(fds[0], api, error.MemoryBusy, false, null);
        _ = std.c.close(fds[0]);
        var buf: [1024]u8 = undefined;
        const got = buf[0..@intCast(std.c.read(fds[1], &buf, buf.len))];
        try std.testing.expectStringStartsWith(got, if (api == .anthropic) "HTTP/1.1 529" else "HTTP/1.1 503");
        try std.testing.expect(std.mem.indexOf(u8, got, "Retry-After: 10\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, got, "overloaded") != null);
    }
}

test "item 4: suggestPort is never the same port, even for odd ports" {
    try std.testing.expectEqual(@as(u16, 8081), suggestPort(8080));
    try std.testing.expectEqual(@as(u16, 8082), suggestPort(8081));
    try std.testing.expectEqual(@as(u16, 1024), suggestPort(65535));
    try std.testing.expect(suggestPort(8081) != 8081);
}

test "item 6: API error bodies never mention zn chat or /undo; harness text may" {
    const api_ctx = ChatFailure.fromErrorMode(.openai, error.ContextTooLong, null, .api);
    try std.testing.expect(std.mem.indexOf(u8, api_ctx.body, "zn chat") == null and std.mem.indexOf(u8, api_ctx.body, "/undo") == null);
    const api_kv = ChatFailure.fromErrorMode(.openai, error.ContextTooLargeForMemory, 4096, .api);
    try std.testing.expect(std.mem.indexOf(u8, api_kv.body, "4096") != null);
    try std.testing.expect(std.mem.indexOf(u8, api_kv.body, "zn chat") == null and std.mem.indexOf(u8, api_kv.body, "/undo") == null and std.mem.indexOf(u8, api_kv.body, "/clear") == null);
    const har = ChatFailure.fromErrorMode(.openai, error.ContextTooLong, null, .harness);
    try std.testing.expect(std.mem.indexOf(u8, har.body, "/undo") != null);
    const nm = try @import("friendly_err.zig").noModelBody(std.testing.allocator);
    defer std.testing.allocator.free(nm);
    try std.testing.expect(std.mem.indexOf(u8, nm, "zn serve --model") != null);
}

pub fn handleRequest(alloc: std.mem.Allocator, cfg: ServerConfig, req: []const u8) !Response {
    return handleRequestWithSocket(alloc, cfg, req, null, null) catch |err| {
        const failure = ChatFailure.fromError(chatApi(req) orelse return err, err, frontFit());
        return .{ .status = failure.status, .content_type = "application/json", .body = try alloc.dupe(u8, failure.body) };
    };
}

/// A /v1 chat body as serveRequestInner parsed it (root: the object, else null).
const Body = struct { root: ?std.json.Value };

fn objectOf(root: ?std.json.Value) ?std.json.ObjectMap {
    const r = root orelse return null;
    return if (r == .object) r.object else null;
}

/// `parsed`: the chat body already parsed (null: parsed here, when the route needs it).
fn handleRequestWithSocket(alloc: std.mem.Allocator, cfg: ServerConfig, req: []const u8, fd: ?libc.fd_t, parsed: ?Body) !Response {
    const v = verdict(cfg, req, fd);
    if (v != .ok) {
        const r = refusal(v, req);
        return .{ .status = r.status, .content_type = "application/json", .body = try alloc.dupe(u8, r.body) };
    }
    var t_arena = std.heap.ArenaAllocator.init(alloc);
    defer t_arena.deinit();
    const doc: ?std.json.Value = if (parsed) |b| b.root else if (chatApi(req) != null) turn_mode.bodyJson(t_arena.allocator(), req) else null;
    const turn = turn_mode.classifyWith(req, doc);
    const feats = turn_mode.features(turn);
    const line_end = std.mem.indexOf(u8, req, "\r\n") orelse req.len;
    const req_line = req[0..line_end];

    if (try idleRoute(alloc, cfg, req_line)) |r| return r;
    const who = access.caller(cfg.api_key, peerOf(cfg, fd), req);
    if (try zincRoutes(alloc, cfg, req, who)) |r| return r;
    // a keyless remote caller (a tailnet browser) gets the model folder's name, not the host path
    if (getRoute(req_line, "/props")) return props(alloc, cfg, who.peer == .loopback or who.keyed);
    if (getRoute(req_line, "/slots")) return slotsResponse(alloc, cfg);
    if (getRoute(req_line, "/zinc/stats")) return .{ .status = "200 OK", .content_type = "application/json", .body = try zstats.json(alloc, engineStats(cfg)) };
    if (getRoute(req_line, "/zinc/setup/status")) return .{ .status = "200 OK", .content_type = "application/json", .body = try setup_web.status(alloc, hasModel(cfg)) };
    if (std.mem.startsWith(u8, req_line, "POST ") and std.mem.startsWith(u8, requestPath(req_line), "/zinc/setup/")) {
        const body = if (std.mem.indexOf(u8, req, "\r\n\r\n")) |o| req[o + 4 ..] else "";
        const route = requestPath(req_line)["/zinc/setup/".len..];
        const r: ?setup_web.Reply = if (std.mem.eql(u8, route, "start")) setup_web.start(body, hasModel(cfg)) else if (std.mem.eql(u8, route, "finish")) setup_web.finish(body, hasModel(cfg)) else null;
        if (r) |x| return .{ .status = x.status, .content_type = "application/json", .body = try alloc.dupe(u8, x.body) };
    }
    if (std.mem.startsWith(u8, req_line, "POST ") and std.mem.eql(u8, requestPath(req_line), "/tokenize")) return tokenize(alloc, cfg, req);
    if (try tools_http.route(alloc, cfg, req)) |r| return r;

    if (getRoute(req_line, "/health")) {
        var pre_buf: [512]u8 = undefined;
        const st = started_s.load(.monotonic);
        const r = last_rate.load(.monotonic);
        const mapped = std.mem.eql(u8, cfg.experts_mode, "mapped");
        var mode_buf: [48]u8 = undefined;
        // how the experts stay in RAM: locked, cgroup, ram or mapped
        const mode = if (cfg.experts_mode.len == 0) "" else try std.fmt.bufPrint(&mode_buf, "\"experts\":\"{s}\",", .{cfg.experts_mode});
        const pre = try std.fmt.bufPrint(&pre_buf, "\"pid\":{d},\"uptime_s\":{d},\"last_tok_s\":{d}.{d},{s}{s}{s}{s}", .{ libc.getpid(), if (st > 0) time(null) - st else 0, r / 10, r % 10, mode, if (mapped) "\"experts_warning\":\"" else "", if (mapped) engine.placement.not_resident else "", if (mapped) "\"," else "" });
        const ctx_json = try @import("compact.zig").json(alloc, cfg.compact, contextSize(cfg));
        defer alloc.free(ctx_json);
        const gs = gpuState(cfg);
        var gpu_buf: [256]u8 = undefined;
        const gpu_json = if (gs.error_name) |en| try std.fmt.bufPrint(&gpu_buf, ",\"gpu\":\"{s}\",\"gpu_error\":\"{s}\",\"degraded\":true", .{ gs.state, en }) else try std.fmt.bufPrint(&gpu_buf, ",\"gpu\":\"{s}\"", .{gs.state});
        const pre2 = try std.fmt.allocPrint(alloc, "{s}{s}{s},", .{ pre, ctx_json, gpu_json });
        defer alloc.free(pre2);
        // while the experts move into RAM: "warming" (requests are served, slower) and progress
        const warm = try engine.warm.json(alloc);
        defer alloc.free(warm);
        const state: []const u8 = if (gs.degraded()) "degraded" else if (warm.len > 0) "warming" else "ok";
        const head = "{{\"status\":\"{s}\",\"engine\":\"zinc\",\"model\":\"{s}\",\"model_loaded\":{},\"tensors\":{d},{s}{s}";
        // the slots' figures as of their last request: read without the model lock
        if (cfg.slots) |sl| {
            const fields = try sl.report(alloc);
            defer alloc.free(fields);
            const more = if (cfg.scheduler) |s| try s.report(alloc) else if (sl.settings.prefixes) |pc| try pc.json(alloc) else try alloc.dupe(u8, "");
            defer alloc.free(more);
            const mem = if (cfg.governor) |g| try g.json(alloc) else null;
            defer if (mem) |m| alloc.free(m);
            const mem_pre = if (mem != null) "\"memory\":" else "";
            const body = try std.fmt.allocPrint(alloc, head ++ "{s}{s}{s}{s}{s}{s}}}", .{ state, model_id, cfg.model_path != null, cfg.tensors_loaded, pre2, warm, mem_pre, mem orelse "", if (mem != null) "," else "", fields, if (more.len > 0) "," else "", more });
            return .{ .status = "200 OK", .content_type = "application/json", .body = body };
        }
        const reuses = if (cfg.loaded_model) |lm| lm.prefix_reuses else 0;
        const toks = if (cfg.loaded_model) |lm| lm.tokens_generated else 0;
        const loads = if (cfg.loaded_model) |lm| lm.disk_loads else 0;
        const body = try std.fmt.allocPrint(alloc, head ++ "\"prefix_reuses\":{d},\"disk_cache_loads\":{d},\"tokens_generated\":{d}}}", .{
            state, model_id, cfg.model_path != null, cfg.tensors_loaded, pre2, warm, reuses, loads, toks,
        });
        return .{ .status = "200 OK", .content_type = "application/json", .body = body };
    }
    if (cfg.ui_dir == null and cfg.ui_bundle == null and (getRoute(req_line, "/") or getRoute(req_line, "/index.html"))) {
        return .{ .status = "200 OK", .content_type = "text/html; charset=utf-8", .body = try alloc.dupe(u8, ui_html) };
    }
    if (getRoute(req_line, "/v1/models/" ++ model_id)) {
        const item = .{ .id = model_id, .object = "model", .owned_by = "zinc", .created = started_s.load(.monotonic) };
        return jsonResponse(alloc, item);
    }
    if (std.mem.startsWith(u8, req_line, "GET /v1/models/")) {
        // any name maps to the one served model (see modelServed)
        const item = .{ .id = model_id, .object = "model", .owned_by = "zinc", .created = started_s.load(.monotonic) };
        return jsonResponse(alloc, item);
    }
    if (getRoute(req_line, "/v1/models")) {
        const loaded = hasModel(cfg);
        const item = .{
            .id = model_id,
            .object = "model",
            .owned_by = "zinc",
            .created = started_s.load(.monotonic),
            .status = .{ .value = "loaded" },
            .path = cfg.model_path orelse "",
            .context_length = contextSize(cfg),
            .architecture = .{ .input_modalities = if (hasVision(cfg))
                @as([]const []const u8, &.{ "text", "image" })
            else
                @as([]const []const u8, &.{"text"}) },
        };
        const items = [_]@TypeOf(item){item};
        return jsonResponse(alloc, .{ .object = "list", .data = items[0..@intFromBool(loaded)], .models = [0]u32{} });
    }
    const path = std.mem.cutScalar(u8, req_line, ' ');
    if (path) |method| {
        const target = std.mem.sliceTo(method[1], ' ');
        if (std.mem.eql(u8, method[0], "GET") and std.mem.eql(u8, std.mem.sliceTo(target, '?'), "/v1/model/placement")) {
            const body = if (cfg.slots) |sl|
                try placement.format(alloc, sl.model, sl.settings.gpu, cfg.model_file_bytes, false, moe.bf16Down())
            else if (cfg.loaded_model) |lm|
                try placement.format(alloc, lm.model, lm.st.gpu, cfg.model_file_bytes, lm.st.bf16_experts, moe.bf16Down())
            else
                return .{
                    .status = "503 Service Unavailable",
                    .content_type = "application/json",
                    .body = try @import("friendly_err.zig").noModelBody(alloc),
                };
            return .{ .status = "200 OK", .content_type = "application/json", .body = body };
        }
    }
    if (chatApi(req_line)) |api| {
        const api_now = api;
        const body_off = std.mem.indexOf(u8, req, "\r\n\r\n");
        const req_body = if (body_off) |o| req[o + 4 ..] else "";
        const req_root = objectOf(doc);
        var gp = genParams(req_root, cfg.max_tokens, cfg.default_sample);
        var tools_arena = std.heap.ArenaAllocator.init(alloc);
        defer tools_arena.deinit();
        startChunks();
        noteForeignModel(req_root);
        if (paramError(req_root)) |e| return e;
        if (cfg.tokenizer == null or !hasModel(cfg)) {
            if (req_root) |root| _ = try chat.thinkingControls(api, root);
        }
        if (!hasModel(cfg)) return .{
            .status = "503 Service Unavailable",
            .content_type = "application/json",
            .body = try @import("friendly_err.zig").noModelBody(alloc),
        };
        request_tools = toolsValue(tools_arena.allocator(), api_now, req_root);
        defer request_tools = null;
        var stop_buf: [stops.max_stops][]const u8 = undefined;
        if (req_root) |r| gp.stops = stops.parse(r, &stop_buf) catch |e| {
            const f = ChatFailure.fromError(api, e, null);
            return .{ .status = f.status, .content_type = "application/json", .body = try alloc.dupe(u8, f.body) };
        };
        reply_stop = null;
        defer reply_stop = null;
        reply_usage = .{};

        var usage: responses.Usage = .{};
        var measurements: engine.Session.GenerationUsage = .{ .begin_ns = engine.Session.monoNs() };
        var cached: ChatTimings.Cached = .{};
        var thinking = false;
        const raw_out = if (cfg.tokenizer) |tok| blk: {
            var prompt = try promptIdsCapped(alloc, tok, api, req_body, cfg.chat, @max(contextSize(cfg), 1));
            defer prompt.deinit(alloc);
            if (cfg.capture_dir) |cd| if (cfg.io) |cio| blk2: {
                var ca = std.heap.ArenaAllocator.init(alloc);
                defer ca.deinit();
                capture_mod.capture(cio, ca.allocator(), cd, req, prompt.rendered);
                break :blk2 {};
            };
            thinking = prompt.thinking;
            // /v1: a client sending any sampling field gets no injected defaults;
            // one sending none gets default_sample over the mode defaults
            gp.sample = think_req.withPresence(applySample(gp.sample, cfg.default_sample, prompt.thinking, request_tools != null, feats), gp.sample.given, tok, req_root, prompt.thinking, feats.zinc_defaults, think_req.envPresence());
            var vis = try withImages(alloc, cfg, tok, &prompt);
            defer if (vis) |*o| o.deinit(alloc);
            if (try ctx_limit.budget(req_root, prompt.ids.len, contextSize(cfg))) |b| gp.max_tokens = @min(gp.max_tokens, b);
            const lm = try sessionFor(cfg, prompt.ids, if (vis) |o| o.images else &.{});
            defer doneWith(cfg);
            defer lm.images = &.{};
            reseed(cfg, lm, gp.seed);
            lm.stops = .{ .tok = tok, .list = gp.stops };
            defer lm.stops = .{};
            const active = try constrain(alloc, cfg, lm, tok, api, req_root, prompt.thinking);
            defer unconstrain(alloc, lm, active);
            var think = try think_req.budgetFor(tools_arena.allocator(), tok, req_root, prompt.thinking, turn, thinkClock());
            lm.think = if (think) |*b| b else null;
            defer lm.think = null;
            const stop_id = tok.special_to_id.get("<|im_end|>");
            lm.generation_usage = &measurements;
            defer lm.generation_usage = null;
            lm.guard_repeat = feats.repeat_guard;
            lm.guard_skip = repeat_guard.toolSpan(tok);
            defer lm.guard_repeat = false;
            const gen_ids = try generateBuffered(fd, lm, alloc, prompt.ids, gp.max_tokens, stop_id, gp.sample, tok, gp.stops);
            defer alloc.free(gen_ids);
            usage = .{ .input = prompt.ids.len, .cached = lm.reused_tokens, .output = gen_ids.len, .reasoning = reasoningTokens(tok, gen_ids, prompt.thinking), .truncated = cutShort(lm) };
            reply_usage = usage;
            cached = ChatTimings.cachedOf(lm);
            logUsage(measurements, prompt.ids.len, lm);
            reply_truncated = cutShort(lm);
            const text = try tok.decodeMarked(alloc, gen_ids);
            errdefer alloc.free(text);
            const cut = try cutAtStop(alloc, text, gp.stops);
            // a looping reply ends as at max_tokens (finish length); no loop note on an API turn
            if (cut.len == text.len) break :blk text;
            const result = try alloc.dupe(u8, cut);
            alloc.free(text);
            break :blk result;
        } else blk: {
            const lm = try sessionFor(cfg, &.{1}, &.{});
            defer doneWith(cfg);
            reseed(cfg, lm, gp.seed);
            const gen_ids = try generateBuffered(fd, lm, alloc, &.{1}, @min(gp.max_tokens, 16), null, gp.sample, null, &.{});
            defer alloc.free(gen_ids);
            break :blk try std.fmt.allocPrint(alloc, "generated {d} tokens (pass --tokenizer tokenizer.json to decode text)" ++ ctl.mark ++ "<|im_end|>", .{gen_ids.len});
        };
        defer alloc.free(raw_out);

        if (api == .responses) {
            const ns = chat_resp.namespaces(tools_arena.allocator(), req_root orelse .empty) catch &.{};
            return .{ .status = "200 OK", .content_type = "application/json", .body = try responses.formatPol(alloc, raw_out, thinking, request_tools, ns, usage, .{ .no_tools = gp.no_tools, .single_call = gp.single_call }) };
        }
        if (api == .openai) {
            if (streamOf(doc)) return .{ .status = "200 OK", .content_type = "text/event-stream", .body = try formatOpenAiSsePol(alloc, raw_out, thinking, .{ .no_tools = gp.no_tools, .single_call = gp.single_call }) };
            const base = try formatOpenAiContentPol(alloc, raw_out, thinking, gp.raw_reasoning, .{ .no_tools = gp.no_tools, .single_call = gp.single_call });
            defer alloc.free(base);
            const stats = ChatTimings.measure(measurements, usage.input, cached);
            const data = try std.json.Stringify.valueAlloc(alloc, .{
                .timings = stats,
                .usage = .{
                    .prompt_tokens = usage.input,
                    .completion_tokens = measurements.tokens,
                    .total_tokens = usage.input + measurements.tokens,
                },
            }, .{});
            defer alloc.free(data);
            return .{
                .status = "200 OK",
                .content_type = "application/json",
                .body = try std.mem.concat(alloc, u8, &.{ base[0 .. base.len - 1], ",", data[1..] }),
            };
        }
        if (streamOf(doc)) return .{ .status = "200 OK", .content_type = "text/event-stream", .body = try formatAnthropicSsePol(alloc, raw_out, thinking, .{ .no_tools = gp.no_tools, .single_call = gp.single_call }) };
        const ant = try formatAnthropicResponsePol(alloc, raw_out, thinking, .{ .no_tools = gp.no_tools, .single_call = gp.single_call });
        defer alloc.free(ant);
        const zero = "{\"input_tokens\":0,\"output_tokens\":0}}";
        std.debug.assert(std.mem.endsWith(u8, ant, zero));
        return .{ .status = "200 OK", .content_type = "application/json", .body = try std.fmt.allocPrint(alloc, "{s}{f}}}", .{ ant[0 .. ant.len - zero.len], AntUsage{ .u = usage } }) };
    }
    return .{
        .status = "404 Not Found",
        .content_type = "application/json",
        .body = try alloc.dupe(u8, "{\"error\":{\"message\":\"not found\"}}"),
    };
}

/// /zinc/pause, /zinc/resume, /zinc/power (idle_api.zig).
fn idleRoute(alloc: std.mem.Allocator, cfg: ServerConfig, line: []const u8) !?Response {
    const method = std.mem.sliceTo(line, ' ');
    const target = std.mem.sliceTo(line[@min(line.len, method.len + 1)..], ' ');
    const r = try @import("idle_api.zig").handle(alloc, cfg.governor, method, std.mem.sliceTo(target, '?')) orelse return null;
    return .{ .status = r.status, .content_type = "application/json", .body = r.body };
}

/// /zinc/conversations (all but generating), /zinc/settings, /zinc/admin, /zinc/mcp.
fn zincRoutes(alloc: std.mem.Allocator, cfg: ServerConfig, req: []const u8, who: access.Caller) !?Response {
    const io = cfg.io orelse return null;
    const line = req[0 .. std.mem.indexOf(u8, req, "\r\n") orelse req.len];
    const method = std.mem.sliceTo(line, ' ');
    const target = std.mem.sliceTo(line[@min(line.len, method.len + 1)..], ' ');
    if (!std.mem.startsWith(u8, target, "/zinc/")) return null;
    const body = if (std.mem.indexOf(u8, req, "\r\n\r\n")) |o| req[o + 4 ..] else "";
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    if (cfg.conv_store) |st| {
        if (std.mem.eql(u8, method, "POST")) if (conv_api.split(std.mem.sliceTo(target, '?'))) |sp| if (std.mem.eql(u8, sp.rest, "/stop"))
            return try jsonResponse(alloc, .{ .stopped = conv_turn.stop(sp.id) });
        if (std.mem.eql(u8, method, "POST")) if (conv_api.split(std.mem.sliceTo(target, '?'))) |sp| if (std.mem.eql(u8, sp.rest, "/answer-now"))
            return try jsonResponse(alloc, .{ .answer_now = conv_turn.answerNow(sp.id) });
        if (try conv_api.handle(a, st, method, target, body)) |r| return .{ .status = r.status, .content_type = r.content_type, .body = try alloc.dupe(u8, r.body) };
    }
    const path = std.mem.sliceTo(target, '?');
    if (cfg.home) |h| if (try settings_api.handle(a, io, h, method, path, body, cfg.restart, who)) |r| {
        // a new prompt, tools switch or thinking level: warm the prefix new chats start with
        if (std.mem.eql(u8, method, "PUT") and std.mem.eql(u8, path, "/zinc/settings") and r.status[0] == '2') warm_prompt.kick(cfg);
        return .{ .status = r.status, .content_type = "application/json", .body = try alloc.dupe(u8, r.body) };
    };
    if (try prompt_srv.handle(a, cfg, method, path)) |r| return .{ .status = r.status, .content_type = "application/json", .body = try alloc.dupe(u8, r.body) };
    return null;
}

/// The request's tools as one JSON array (Responses tools flattened), for typing call arguments.
/// Every entry the prompt renders (chat.encode) is here too: prompt and grammar agree.
/// (The tool-loop path strips/replaces server entries in agent_api.prepare instead.)
fn toolsValue(arena: std.mem.Allocator, api: chat.Api, root: ?std.json.ObjectMap) ?std.json.Value {
    const r = root orelse return null;
    const list = chat.requestTools(arena, api, r) catch return null;
    return .{ .array = std.json.Array.fromOwnedSlice(arena, arena.dupe(std.json.Value, list) catch return null) };
}

fn streamLiveResponses(fd: libc.fd_t, alloc: std.mem.Allocator, lm: *engine.Session, tok: *const bpe.Tokenizer, prompt: Prompt, gp: ReqGenParams, namespaces: []const []const u8) !void {
    if (!prompt.headers_sent) try writeAll(fd, sse_headers);
    const Sink = struct {
        fd: libc.fd_t,
        pub fn write(self: @This(), data: []const u8) !void {
            try writeAll(self.fd, data);
        }
    };
    const Em = responses.Emitter(Sink);
    const Live = struct {
        em: Em,
        tok: *const bpe.Tokenizer,
        dec: stream_decoder.StreamDecoder,
        filt: stops.StopFilter = .{ .stops = &.{} },
        safe: std.ArrayList(u8) = .empty,
        end_think: ?u32 = null,
        reasoning: usize = 0,
        ended: bool = false, // single_call: a second call arrived; end there
        out_started: std.atomic.Value(bool) = .init(false), // an output item has begun (F5)
        fn onEvent(self: *@This(), ev: stream_decoder.Event) !void {
            self.out_started.store(true, .release);
            if (ev.kind == .tool_call) {
                if (self.em.pol.no_tools) return;
                if (self.em.pol.single_call and self.em.calls > 0) {
                    self.ended = true;
                    return;
                }
            }
            try self.em.onEvent(ev);
        }
        fn onToken(self: *@This(), id: u32) !void {
            if (self.end_think) |e| {
                if (id == e) self.end_think = null else self.reasoning += 1;
            }
            if (shutdown.requested()) return error.StopSequence;
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(self.em.alloc);
            try self.tok.appendDecodedTokenMarked(self.em.alloc, &tmp, id);
            try self.filt.push(self.em.alloc, tmp.items, &self.safe);
            try self.dec.feed(self.safe.items, self, onEvent);
            if (self.filt.hit != null or self.ended) return error.StopSequence;
            try tickSse(self.em.sink.?.fd, .responses);
            try checkConnection(self.em.sink.?.fd);
        }
    };
    var live: Live = .{
        .em = .{ .alloc = alloc, .sink = .{ .fd = fd }, .tools = request_tools, .namespaces = namespaces, .id = responses.newId(), .model = model_id, .pol = .{ .no_tools = gp.no_tools, .single_call = gp.single_call } },
        .tok = tok,
        .dec = stream_decoder.StreamDecoder.initWithThinking(alloc, prompt.thinking),
        .filt = .{ .stops = gp.stops },
        .end_think = if (prompt.thinking) tok.special_to_id.get("</think>") else null,
    };
    defer live.em.deinit();
    defer live.dec.deinit();
    defer live.filt.deinit(alloc);
    defer live.safe.deinit(alloc);
    const ka: KeepAlive = .{ .fd = fd, .api = .responses, .resp_id = live.em.id, .seq = &live.em.seq, .out_started = &live.out_started };
    setHook(lm, &ka);
    defer lm.st.chunk_hook = null;
    try live.em.begin();
    var meas: engine.Session.GenerationUsage = .{ .begin_ns = engine.Session.monoNs() };
    lm.generation_usage = &meas;
    defer lm.generation_usage = null;
    defer logUsage(meas, prompt.ids.len, lm);
    const produced = try lm.generateStream(alloc, prompt.ids, gp.max_tokens, tok.special_to_id.get("<|im_end|>"), gp.sample, &live, Live.onToken);
    live.em.truncated = cutShort(lm) and !live.ended;
    // a trailing second call (in the held-back tail) still ends it; the flag is moot now
    try live.dec.feed(live.filt.rest(), &live, Live.onEvent);
    try live.dec.flush(&live, Live.onEvent);
    const final = try live.em.finish(.{ .input = prompt.ids.len, .cached = lm.reused_tokens, .output = produced, .reasoning = live.reasoning });
    alloc.free(final);
}

/// The request line's figures from a reply's usage (reqlog.zig).
fn logUsage(u: engine.Session.GenerationUsage, total: usize, lm: *const engine.Session) void {
    noteRate(u); // every API path: the thinking time cap reads it
    const c = ChatTimings.cachedOf(lm);
    if (lm.runner == null) reqlog.source(lm.reuse_src); // serial serving; the scheduler's lane sets it
    const ms = std.time.ns_per_ms;
    reqlog.timings(total -| c.reused, c.reused, @as(f64, @floatFromInt(u.prompt_ns)) / ms, u.tokens, @as(f64, @floatFromInt(u.work_ns)) / ms);
}

/// llama.cpp's timings, plus restored_n/restore_ms (of cache_n, tokens read back from a
/// saved conversation) and total_ms (request in to reply done: a UI notifies on it).
const ChatTimings = struct {
    prompt_n: usize,
    cache_n: usize,
    prompt_ms: f64,
    predicted_n: usize,
    predicted_ms: f64,
    restored_n: usize,
    restore_ms: f64,
    total_ms: f64,
    ttft_ms: ?f64,

    const Cached = struct { reused: usize = 0, restored: usize = 0, restore_ns: u64 = 0 };

    fn cachedOf(lm: *const engine.Session) Cached {
        return .{ .reused = lm.reused_tokens, .restored = lm.restored_tokens, .restore_ns = lm.restore_ns };
    }

    fn measure(usage: engine.Session.GenerationUsage, total: usize, c: Cached) ChatTimings {
        const ms = std.time.ns_per_ms;
        const t: ChatTimings = .{
            .prompt_n = total -| c.reused,
            .cache_n = c.reused,
            .prompt_ms = @as(f64, @floatFromInt(usage.prompt_ns)) / ms,
            .predicted_n = usage.tokens,
            .predicted_ms = @as(f64, @floatFromInt(usage.work_ns)) / ms,
            .restored_n = c.restored,
            .restore_ms = @as(f64, @floatFromInt(c.restore_ns)) / ms,
            .total_ms = if (usage.begin_ns == 0) 0 else @as(f64, @floatFromInt(engine.Session.monoNs() -| usage.begin_ns)) / ms,
            .ttft_ms = if (usage.ttftNs()) |ns| @as(f64, @floatFromInt(ns)) / ms else null,
        };
        zstats.record(t.prompt_n, t.cache_n, t.prompt_ms, t.predicted_n, t.predicted_ms, t.ttft_ms);
        return t;
    }
};

fn streamLiveOpenAi(fd: libc.fd_t, alloc: std.mem.Allocator, lm: *engine.Session, tok: *const bpe.Tokenizer, prompt: Prompt, gp: ReqGenParams) !void {
    startChunks();
    if (!prompt.headers_sent) try writeAll(fd, sse_headers);
    const ka: KeepAlive = .{ .fd = fd, .api = .openai };
    setHook(lm, &ka);
    defer lm.st.chunk_hook = null;
    const prompt_ids = prompt.ids;
    const stop_id = tok.special_to_id.get("<|im_end|>");

    const LiveCtx = struct {
        fd: libc.fd_t,
        alloc: std.mem.Allocator,
        tok: *const bpe.Tokenizer,
        dec: stream_decoder.StreamDecoder,
        filt: stops.StopFilter = .{ .stops = &.{} },
        safe: std.ArrayList(u8) = .empty,
        tool_idx: usize = 0,
        pol: grammar_req.ToolPolicy = .{},
        ended: bool = false, // single_call: a second call arrived; end there
        chunk_end: []const u8,
        lm: *engine.Session,
        prompt_len: usize,
        timings_per_token: bool,
        raw_reasoning: bool,
        reasoning_open: bool = false,

        fn emitTiming(self: *@This()) !void {
            const stats = ChatTimings.measure(self.lm.generation_usage.?.*, self.prompt_len, ChatTimings.cachedOf(self.lm));
            const id_buf = try std.fmt.allocPrint(self.alloc, "chatcmpl-zinc-{x}", .{reply_id});
            defer self.alloc.free(id_buf);
            const record = try std.json.Stringify.valueAlloc(self.alloc, .{ .id = id_buf, .object = "chat.completion.chunk", .created = created_at, .model = model_id, .choices = [0]u32{}, .timings = stats }, .{});
            defer self.alloc.free(record);
            try writeAll(self.fd, "data: ");
            try writeAll(self.fd, record);
            try writeAll(self.fd, "\n\n");
        }

        fn emitText(self: *@This(), field: []const u8, text: []const u8) !void {
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(self.alloc);
            try buf.appendSlice(self.alloc, chunkHead());
            try buf.appendSlice(self.alloc, "\"choices\":[{\"index\":0,\"delta\":{\"");
            try buf.appendSlice(self.alloc, field);
            try buf.appendSlice(self.alloc, "\":\"");
            try appendJsonEscaped(self.alloc, &buf, text);
            try buf.appendSlice(self.alloc, "\"},\"finish_reason\":null}]");
            try buf.appendSlice(self.alloc, self.chunk_end);
            try writeAll(self.fd, buf.items);
        }

        fn closeReasoning(self: *@This()) !void {
            if (!self.reasoning_open) return;
            self.reasoning_open = false;
            try self.emitText("content", "</think>");
        }
        fn onEvent(self: *@This(), ev: stream_decoder.Event) !void {
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(self.alloc);
            switch (ev.kind) {
                .thinking => {
                    if (!self.raw_reasoning) return self.emitText("reasoning_content", ev.data);
                    if (!self.reasoning_open) {
                        try self.emitText("content", "<think>");
                        self.reasoning_open = true;
                    }
                    try self.emitText("content", ev.data);
                },
                .text => {
                    try self.closeReasoning();
                    try self.emitText("content", ev.data);
                },
                .tool_call => {
                    if (self.pol.no_tools) return;
                    if (self.pol.single_call and self.tool_idx > 0) {
                        self.ended = true;
                        return;
                    }
                    try self.closeReasoning();
                    const tc = try parseToolCallAlloc(self.alloc, ev.data);
                    defer tc.deinit(self.alloc);
                    var hbuf: [384]u8 = undefined;
                    const head = std.fmt.bufPrint(&hbuf, "{s}\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_zinc_{x}_{d}\",\"type\":\"function\",\"function\":{{\"name\":\"", .{ chunkHead(), self.tool_idx, responses.newId(), self.tool_idx }) catch return;
                    self.tool_idx += 1;
                    reqlog.tool();
                    try buf.appendSlice(self.alloc, head);
                    try appendJsonEscaped(self.alloc, &buf, tc.name);
                    try buf.appendSlice(self.alloc, "\",\"arguments\":\"");
                    try appendJsonEscaped(self.alloc, &buf, tc.arguments);
                    try buf.appendSlice(self.alloc, "\"}}]},\"finish_reason\":null}]");
                    try buf.appendSlice(self.alloc, self.chunk_end);
                    try writeAll(self.fd, buf.items);
                },
                .stop => {},
            }
        }
        fn onToken(self: *@This(), id: u32) !void {
            if (shutdown.requested()) return error.StopSequence;
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(self.alloc);
            try self.tok.appendDecodedTokenMarked(self.alloc, &tmp, id);
            try self.filt.push(self.alloc, tmp.items, &self.safe);
            try self.dec.feed(self.safe.items, self, onEvent);
            if (self.filt.hit != null or self.ended) return error.StopSequence;
            if (self.timings_per_token) try self.emitTiming();
            try tickSse(self.fd, .openai);
            try checkConnection(self.fd);
        }
    };

    const chunk_end = if (gp.include_usage) ",\"usage\":null}\n\n" else "}\n\n";
    const role = try roleChunk(alloc, chunk_end);
    defer alloc.free(role);
    try writeAll(fd, role);
    var ctx = LiveCtx{
        .fd = fd,
        .alloc = alloc,
        .tok = tok,
        .dec = stream_decoder.StreamDecoder.initWithThinking(alloc, prompt.thinking),
        .filt = .{ .stops = gp.stops },
        .chunk_end = chunk_end,
        .lm = lm,
        .prompt_len = prompt_ids.len,
        .timings_per_token = gp.timings_per_token,
        .raw_reasoning = gp.raw_reasoning,
        .pol = .{ .no_tools = gp.no_tools, .single_call = gp.single_call },
    };
    defer ctx.filt.deinit(alloc);
    defer ctx.safe.deinit(alloc);
    defer ctx.dec.deinit();
    var usage: engine.Session.GenerationUsage = .{ .begin_ns = engine.Session.monoNs() };
    lm.generation_usage = &usage;
    defer lm.generation_usage = null;
    defer logUsage(usage, prompt_ids.len, lm);
    if (lm.generateStream(alloc, prompt_ids, gp.max_tokens, stop_id, gp.sample, &ctx, LiveCtx.onToken)) |_| {
        reply_truncated = cutShort(lm);
    } else |err| {
        if (err != error.StopSequence) return err;
        reply_truncated = false;
    }
    try ctx.dec.feed(ctx.filt.rest(), &ctx, LiveCtx.onEvent);
    try ctx.dec.flush(&ctx, LiveCtx.onEvent);
    try ctx.closeReasoning();
    // a choices-less chunk only for clients that asked for one (llama.cpp's web UI sends
    // timings_per_token for its tokens/s)
    if (gp.include_usage or gp.timings_per_token) try ctx.emitTiming();

    const finish = if (ctx.tool_idx > 0) "tool_calls" else if (reply_truncated or ctx.dec.cut_tool) "length" else "stop";
    const chunk_head = chunkHead();
    var end_buf: [512]u8 = undefined;
    const end_msg = try std.fmt.bufPrint(&end_buf, "{s}\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]{s}", .{ chunk_head, finish, chunk_end });
    try writeAll(fd, end_msg);
    if (gp.include_usage) {
        const usage_msg = try std.fmt.bufPrint(&end_buf, "{s}\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"decode_time_ns\":{d}}}\n\n", .{
            chunk_head, prompt_ids.len, usage.tokens, prompt_ids.len + usage.tokens, usage.decodeNs(),
        });
        try writeAll(fd, usage_msg);
    }
    try writeAll(fd, "data: [DONE]\n\n");
}

fn streamLiveAnthropic(fd: libc.fd_t, alloc: std.mem.Allocator, lm: *engine.Session, tok: *const bpe.Tokenizer, prompt: Prompt, gp: ReqGenParams) !void {
    startChunks();
    if (!prompt.headers_sent) try writeAll(fd, sse_headers);
    const ka: KeepAlive = .{ .fd = fd, .api = .anthropic };
    setHook(lm, &ka);
    defer lm.st.chunk_hook = null;
    // SDK stream helpers read usage from message_start, then message_delta's (which has the
    // input figures too: what the cache served is known only after the prefill)
    var ms_buf: [512]u8 = undefined;
    try writeAll(fd, std.fmt.bufPrint(&ms_buf, "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_zinc_{x}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" ++ model_id ++ "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":0,\"output_tokens\":0}}}}}}\n\n", .{reply_id}) catch unreachable);

    const prompt_ids = prompt.ids;
    const stop_id = tok.special_to_id.get("<|im_end|>");

    const LiveAnt = struct {
        fd: libc.fd_t,
        alloc: std.mem.Allocator,
        tok: *const bpe.Tokenizer,
        dec: stream_decoder.StreamDecoder,
        filt: stops.StopFilter = .{ .stops = &.{} },
        safe: std.ArrayList(u8) = .empty,
        block_idx: usize = 0,
        open: enum { none, thinking, text } = .none,
        saw_tool: bool = false,
        pol: grammar_req.ToolPolicy = .{},
        ended: bool = false, // single_call: a second call arrived; end there

        /// End the open thinking or text block, if any.
        fn close(self: *@This()) !void {
            if (self.open == .none) return;
            var b: [160]u8 = undefined;
            if (self.open == .thinking) { // clients expect a signature to hand back on later turns
                try writeAll(self.fd, std.fmt.bufPrint(&b, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"zinc\"}}}}\n\n", .{self.block_idx}) catch unreachable);
            }
            try writeAll(self.fd, std.fmt.bufPrint(&b, "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{self.block_idx}) catch unreachable);
            self.block_idx += 1;
            self.open = .none;
        }

        fn onEvent(self: *@This(), ev: stream_decoder.Event) !void {
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(self.alloc);
            switch (ev.kind) {
                .thinking, .text => {
                    const want: @TypeOf(self.open) = if (ev.kind == .thinking) .thinking else .text;
                    if (want == .text and self.open != .text and std.mem.trim(u8, ev.data, " \t\r\n").len == 0) return;
                    if (self.open != want) {
                        try self.close();
                        try buf.print(self.alloc, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":", .{self.block_idx});
                        try buf.appendSlice(self.alloc, if (want == .thinking) "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n" else "{\"type\":\"text\",\"text\":\"\"}}\n\n");
                        self.open = want;
                    }
                    try buf.print(self.alloc, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":", .{self.block_idx});
                    try buf.appendSlice(self.alloc, if (want == .thinking) "{\"type\":\"thinking_delta\",\"thinking\":\"" else "{\"type\":\"text_delta\",\"text\":\"");
                    try appendJsonEscaped(self.alloc, &buf, ev.data);
                    try buf.appendSlice(self.alloc, "\"}}\n\n");
                    try writeAll(self.fd, buf.items);
                },
                .tool_call => {
                    if (self.pol.no_tools) return;
                    if (self.pol.single_call and self.saw_tool) {
                        self.ended = true;
                        return;
                    }
                    try self.close();
                    if (!self.saw_tool) reqlog.tool();
                    self.saw_tool = true;
                    const tc = try parseToolCallAlloc(self.alloc, ev.data);
                    defer tc.deinit(self.alloc);
                    const safe_args = if (isValidJsonObject(self.alloc, tc.arguments)) tc.arguments else "{}";
                    var ib: [16]u8 = undefined;
                    const is = std.fmt.bufPrint(&ib, "{d}", .{self.block_idx}) catch "0";
                    try buf.appendSlice(self.alloc, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":");
                    try buf.appendSlice(self.alloc, is);
                    try buf.appendSlice(self.alloc, ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_zinc_");
                    try buf.print(self.alloc, "{x}_{s}", .{ responses.newId(), is });
                    try buf.appendSlice(self.alloc, "\",\"name\":\"");
                    try appendJsonEscaped(self.alloc, &buf, tc.name);
                    try buf.appendSlice(self.alloc, "\",\"input\":{}}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":");
                    try buf.appendSlice(self.alloc, is);
                    try buf.appendSlice(self.alloc, ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"");
                    try appendJsonEscaped(self.alloc, &buf, safe_args);
                    try buf.appendSlice(self.alloc, "\"}}\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":");
                    try buf.appendSlice(self.alloc, is);
                    try buf.appendSlice(self.alloc, "}\n\n");
                    try writeAll(self.fd, buf.items);
                    self.block_idx += 1;
                },
                .stop => {},
            }
        }
        fn onToken(self: *@This(), id: u32) !void {
            if (shutdown.requested()) return error.StopSequence;
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(self.alloc);
            try self.tok.appendDecodedTokenMarked(self.alloc, &tmp, id);
            try self.filt.push(self.alloc, tmp.items, &self.safe);
            try self.dec.feed(self.safe.items, self, onEvent);
            if (self.filt.hit != null or self.ended) return error.StopSequence;
            try tickSse(self.fd, .anthropic);
            try checkConnection(self.fd);
        }
    };

    var ctx = LiveAnt{ .fd = fd, .alloc = alloc, .tok = tok, .dec = stream_decoder.StreamDecoder.initWithThinking(alloc, prompt.thinking), .filt = .{ .stops = gp.stops }, .pol = .{ .no_tools = gp.no_tools, .single_call = gp.single_call } };
    defer ctx.filt.deinit(alloc);
    defer ctx.safe.deinit(alloc);
    defer ctx.dec.deinit();
    var meas: engine.Session.GenerationUsage = .{ .begin_ns = engine.Session.monoNs() };
    lm.generation_usage = &meas;
    defer lm.generation_usage = null;
    defer logUsage(meas, prompt_ids.len, lm);
    const produced = try lm.generateStream(alloc, prompt_ids, gp.max_tokens, stop_id, gp.sample, &ctx, LiveAnt.onToken);
    reply_truncated = cutShort(lm) and !ctx.ended;
    try ctx.dec.feed(ctx.filt.rest(), &ctx, LiveAnt.onEvent);
    try ctx.dec.flush(&ctx, LiveAnt.onEvent);
    try ctx.close();

    const stop_reason = if (ctx.saw_tool) "tool_use" else if (reply_truncated or ctx.dec.cut_tool) "max_tokens" else if (ctx.filt.hit != null) "stop_sequence" else "end_turn";
    var end: std.ArrayList(u8) = .empty;
    defer end.deinit(alloc);
    const u: AntUsage = .{ .u = .{ .input = prompt_ids.len, .cached = lm.reused_tokens, .output = produced } };
    try end.print(alloc, "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\",\"stop_sequence\":", .{stop_reason});
    if (ctx.filt.hit != null and std.mem.eql(u8, stop_reason, "stop_sequence")) {
        try end.append(alloc, '"');
        try appendJsonEscaped(alloc, &end, ctx.filt.hit.?);
        try end.append(alloc, '"');
    } else try end.appendSlice(alloc, "null");
    try end.print(alloc, "}},\"usage\":{f}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n", .{u});
    try writeAll(fd, end.items);
}

/// Anthropic usage: input_tokens are the ones not read from a cache.
const AntUsage = struct {
    u: responses.Usage,
    pub fn format(a: AntUsage, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("{{\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"output_tokens\":{d}}}", .{ a.u.input -| a.u.cached, a.u.cached, a.u.output });
    }
};

/// Until Ctrl+C / SIGTERM; then new connections stop, replies end at their next token, and
/// it returns whether every connection finished in time (false: the model is still in use).
pub fn serve(alloc: std.mem.Allocator, cfg: ServerConfig, out: *std.Io.Writer) !bool {
    // Cache the expert fallback setting before any request threads read it.
    _ = moe.bf16Down();
    access.learnName(); // the Host check's MagicDNS name, before any connection
    try ignoreSigpipe(null);
    const sock = listenOn(cfg.host, cfg.port) catch |e| {
        // Item 4: only AddressInUse says "port in use"; anything else names
        // itself. The suggested port is always a different one (never | 1).
        if (e == error.AddressInUse) {
            try out.print("zn serve: port {d} is already in use: another `zn serve` (or another program) has it; `zn stop` stops ours, or serve on --port {d}\n", .{ cfg.port, suggestPort(cfg.port) });
        } else {
            try out.print("zn serve: cannot listen on port {d} ({s})\n", .{ cfg.port, @errorName(e) });
        }
        try out.flush();
        return e;
    };
    var sock_open = true;
    defer if (sock_open) {
        _ = libc.close(sock);
    };
    // the Tailscale address too, when it is not covered already (a failure only warns)
    const extra: ?libc.fd_t = if (cfg.extra_host) |h| (if (std.mem.eql(u8, &h, &cfg.host) or cfg.host[0] == 0) null else listenOn(h, cfg.port) catch blk: {
        try out.print("zn serve: cannot listen on {d}.{d}.{d}.{d}:{d}; local only\n", .{ h[0], h[1], h[2], h[3], cfg.port });
        break :blk null;
    }) else null;
    defer if (extra) |e| {
        _ = libc.close(e);
    };

    started_s.store(time(null), .monotonic);
    if (cfg.pid_file) |p| writePid(p);
    try out.print("zn serve: listening on http://{d}.{d}.{d}.{d}:{d} (OpenAI /v1 + Anthropic /v1/messages)\n", .{
        cfg.host[0], cfg.host[1], cfg.host[2], cfg.host[3], cfg.port,
    });
    if (extra != null) try out.print("zn serve: and on http://{d}.{d}.{d}.{d}:{d} (Tailscale)\n", .{ cfg.extra_host.?[0], cfg.extra_host.?[1], cfg.extra_host.?[2], cfg.extra_host.?[3], cfg.port });
    // the memory ledger once at ready: who holds what (/zinc/stats has it live)
    zstats.readyTable(if (engine.placement.current) |p| engine.placement.planned(p) else .{}, out) catch {};
    try out.flush();

    // Ctrl+C wakes the poll through the self-pipe (sys/shutdown.zig)
    var fds = [_]libc.pollfd{ .{ .fd = sock, .events = libc.POLL.IN, .revents = 0 }, .{ .fd = shutdown.fd(), .events = libc.POLL.IN, .revents = 0 }, .{ .fd = extra orelse -1, .events = libc.POLL.IN, .revents = 0 } };
    while (!shutdown.requested()) {
        if (libc.poll(&fds, fds.len, 1000) <= 0) continue;
        for ([_]usize{ 0, 2 }) |k| {
            if (fds[k].revents == 0) continue;
            // CLOEXEC: a restart (exec) must not inherit the sockets
            const cfd = acceptCloexec(fds[k].fd);
            if (cfd < 0) continue;
            if (cfg.io != null) dispatch(alloc, cfg, cfd) else connection(alloc, cfg, cfd);
        }
    }
    _ = libc.close(sock);
    sock_open = false;
    return drained(cfg.io, 1500);
}

fn writePid(path: [:0]const u8) void {
    const f = libc.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(libc.mode_t, 0o644));
    if (f < 0) return;
    defer _ = libc.close(f);
    var b: [24]u8 = undefined;
    const s = std.fmt.bufPrint(&b, "{d}\n", .{libc.getpid()}) catch return;
    _ = libc.write(f, s.ptr, s.len);
}

/// After a stop: whether every connection ended within `ms` (else the model is still in use).
fn drained(io: ?std.Io, ms: i64) bool {
    const deadline = nowMs() + ms;
    while (open_connections.load(.acquire) > 0) {
        if (nowMs() >= deadline) return false;
        if (io) |i| std.Io.sleep(i, .fromMilliseconds(10), .awake) catch {};
    }
    return true;
}

/// A different port to suggest when `port` is taken: port+1, wrapping at
/// 65535 to 1024 (never the same port, even when `port` is odd).
pub fn suggestPort(port: u16) u16 {
    return if (port >= 65535) 1024 else port + 1;
}

fn listenOn(host: [4]u8, port: u16) !libc.fd_t {
    const sock = @import("../sys/os.zig").tcpSocket();
    if (sock < 0) return error.SocketFailed;
    errdefer _ = libc.close(sock);
    var one: c_int = 1;
    _ = libc.setsockopt(sock, libc.SOL.SOCKET, libc.SO.REUSEADDR, &one, @sizeOf(c_int));
    var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = std.mem.nativeToBig(u16, port), .addr = @bitCast(host) };
    if (libc.bind(sock, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) < 0) {
        return if (libc._errno().* == @backingInt(libc.E.ADDRINUSE)) error.AddressInUse else error.BindFailed;
    }
    if (libc.listen(sock, 32) < 0) return error.ListenFailed;
    return sock;
}

/// Connection threads; chat requests queue on model_lock while holding one.
const max_connections = 64;
var open_connections: std.atomic.Value(usize) = .init(0);

/// Of those, the last 16 only loopback may take: idle remote connections cannot keep this
/// machine's own clients (zn status, the UI on localhost) out.
const loopback_reserve = 16;

/// Answer `cfd` on its own thread, or 503 and close it when max_connections are open
/// (for a peer other than loopback, max_connections - loopback_reserve).
fn dispatch(alloc: std.mem.Allocator, cfg: ServerConfig, cfd: libc.fd_t) void {
    const cap: usize = if (peerOf(cfg, cfd) == .loopback) max_connections else max_connections - loopback_reserve;
    if (open_connections.fetchAdd(1, .acq_rel) >= cap) {
        _ = open_connections.fetchSub(1, .acq_rel);
        sendHttp(cfd, "503 Service Unavailable", "application/json", "{\"error\":{\"type\":\"overloaded\",\"message\":\"too many connections\"}}");
        _ = libc.close(cfd);
        return;
    }
    if (std.Thread.spawn(.{}, connectionThread, .{ alloc, cfg, cfd })) |t| {
        t.detach();
    } else |err| {
        // never answered here: a chat request would wait for the model on the accept loop,
        // and nothing else, not even /v1/models, would be accepted meanwhile
        _ = open_connections.fetchSub(1, .acq_rel);
        const n = no_thread.fetchAdd(1, .monotonic) + 1;
        if (n & (n - 1) == 0) std.debug.print("zn serve: cannot start a connection thread ({s}): 503 ({d} so far)\n", .{ @errorName(err), n });
        sendHttpWith(cfd, "503 Service Unavailable", "application/json", "Retry-After: 1\r\n", "{\"error\":{\"type\":\"overloaded\",\"message\":\"no thread for this connection (out of memory or threads); retry\"}}");
        _ = libc.close(cfd);
    }
}

/// Connections refused because no thread could be started (logged at 1, 2, 4, 8, ...).
var no_thread: std.atomic.Value(u64) = .init(0);

fn connectionThread(alloc: std.mem.Allocator, cfg: ServerConfig, cfd: libc.fd_t) void {
    defer _ = open_connections.fetchSub(1, .acq_rel);
    connection(alloc, cfg, cfd);
}

/// Read one request from `cfd`, answer it, close it.
pub fn connection(alloc: std.mem.Allocator, cfg: ServerConfig, cfd: libc.fd_t) void {
    defer _ = libc.close(cfd);
    const max_req_bytes: usize = 16 * 1024 * 1024;
    const max_header_bytes: usize = 64 * 1024;
    var tmp: [8192]u8 = undefined;

    // 30s socket read/write timeout to block slowloris stalls
    var tv: libc.timeval = .{ .sec = 30, .usec = 0 };
    _ = libc.setsockopt(cfd, libc.SOL.SOCKET, libc.SO.RCVTIMEO, &tv, @sizeOf(libc.timeval));
    _ = libc.setsockopt(cfd, libc.SOL.SOCKET, libc.SO.SNDTIMEO, &tv, @sizeOf(libc.timeval));

    var req_buf: std.ArrayList(u8) = .empty;
    defer req_buf.deinit(alloc);
    var ledgered: usize = 0; // req_buf's capacity in the ledger's `requests` (mem.zig)
    defer ledger.ram.getPtr(.requests).resize(ledgered, 0);
    var hdr_end: ?usize = null;
    var expected_total: usize = 0;
    var cl_given = false; // a Content-Length header framed the body (B9 cuts the surplus only then)
    var saw_eof = false;
    // a client that drips bytes passes the per-read timeout; this bounds the whole read
    const deadline = nowMs() + cfg.read_timeout_ms;

    while (req_buf.items.len < max_req_bytes) {
        const left = deadline - nowMs();
        var pfd = [_]libc.pollfd{ .{ .fd = cfd, .events = libc.POLL.IN, .revents = 0 }, .{ .fd = shutdown.fd(), .events = libc.POLL.IN, .revents = 0 } };
        const ready = if (left > 0) libc.poll(&pfd, pfd.len, @intCast(@min(left, 30_000))) else 0;
        if (ready < 0 and libc.errno(ready) == .INTR) continue;
        if (shutdown.requested()) return sendShuttingDown(cfd, chatApi(req_buf.items) orelse .openai);
        if (ready == 0) {
            sendHttp(cfd, "408 Request Timeout", "application/json", "{\"error\":{\"message\":\"request not received in time\"}}");
            return;
        }
        const n = libc.read(cfd, &tmp, tmp.len);
        saw_eof = n == 0;
        if (n <= 0) break;
        req_buf.appendSlice(alloc, tmp[0..@intCast(n)]) catch break;
        ledger.ram.getPtr(.requests).resize(ledgered, req_buf.capacity);
        ledgered = req_buf.capacity;
        if (hdr_end == null) {
            // only the new bytes (and 3 before them) can complete the blank line
            const from = req_buf.items.len - @min(req_buf.items.len, @as(usize, @intCast(n)) + 3);
            if (std.mem.indexOfPos(u8, req_buf.items, from, "\r\n\r\n")) |p| {
                hdr_end = p + 4;
                if (p > max_header_bytes) return sendHttp(cfd, "431 Request Header Fields Too Large", "application/json", "{\"error\":{\"message\":\"headers exceed 64 KiB\"}}");
                // who may ask is decided on the request line and headers alone: a refused
                // peer's body is never read, let alone parsed (JSON costs ~350x its size)
                const v = verdict(cfg, req_buf.items[0..hdr_end.?], cfd);
                if (v != .ok) return refuse(cfd, v, req_buf.items[0..hdr_end.?]);
                // bodies are read by Content-Length only: a chunked one would be cut wrong
                if (hasHeader(req_buf.items[0..p], "Transfer-Encoding")) {
                    sendHttp(cfd, "411 Length Required", "application/json", "{\"error\":{\"message\":\"Transfer-Encoding is not supported; send Content-Length\"}}");
                    return;
                }
                const cl = parseContentLength(req_buf.items[0..p]) catch |err| switch (err) {
                    error.BadLength => {
                        sendHttp(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"invalid Content-Length\"}}");
                        return;
                    },
                    error.TooLarge => max_req_bytes,
                };
                cl_given = hasHeader(req_buf.items[0..p], "Content-Length");
                expected_total = std.math.add(usize, hdr_end.?, cl) catch max_req_bytes + 1;
                if (expected_total > max_req_bytes) {
                    sendHttp(cfd, "413 Payload Too Large", "application/json", "{\"error\":{\"message\":\"request exceeds 16 MiB limit\"}}");
                    return;
                }
                // B10: a client waiting on Expect: 100-continue must not stall; refusals
                // above have already returned, so they never get this interim reply
                if (std.mem.endsWith(u8, std.mem.sliceTo(req_buf.items[0..p], '\r'), "HTTP/1.1") and
                    headerValueIs(req_buf.items[0..p], "Expect", "100-continue") and
                    req_buf.items.len < expected_total)
                {
                    writeAll(cfd, "HTTP/1.1 100 Continue\r\n\r\n") catch {};
                }
            } else if (req_buf.items.len > max_header_bytes) {
                return sendHttp(cfd, "431 Request Header Fields Too Large", "application/json", "{\"error\":{\"message\":\"headers exceed 64 KiB\"}}");
            }
        }
        if (hdr_end != null and req_buf.items.len >= expected_total) break;
    }
    if (req_buf.items.len == 0) return;
    // B9: the read loop may have overshot Content-Length into a pipelined request;
    // handlers must see exactly the declared bytes. With no Content-Length there is no
    // body by the spec, but a body sent in the same write as the headers was served as
    // one before B9 (many tests send requests so): that stays as it was
    if (cl_given and hdr_end != null and req_buf.items.len >= expected_total) req_buf.shrinkRetainingCapacity(expected_total);
    if (hdr_end == null or req_buf.items.len < expected_total) {
        sendHttp(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"the request ended before its headers or Content-Length\"}}");
        return;
    }
    if (!std.mem.startsWith(u8, requestPath(req_buf.items), "/zinc/files")) switch (jsonShape(req_buf.items[hdr_end.?..], maxValues(req_buf.items))) {
        .ok => {},
        .deep => return sendHttp(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"JSON nested deeper than 256 levels\"}}"),
        .many => return sendHttp(cfd, "413 Payload Too Large", "application/json", "{\"error\":{\"message\":\"the JSON body holds too many values (262144 at most; 2097152 for an import)\"}}"),
    };
    // from here an EOF is a client that left, unless it had half-closed by now
    eof_means_gone = !(saw_eof or halfClosed(cfd));
    defer eof_means_gone = false;
    // generation is one at a time; everything else answers at once
    const api = chatApi(req_buf.items);
    const locked = cfg.io != null and (api != null or conv_turn.route(req_buf.items) != null);
    if (locked) switch (waitForModel(cfg, cfd)) {
        .locked => {},
        .gone => return,
        .shutdown => return sendShuttingDown(cfd, api.?),
        .timeout => {
            const route = api orelse { // a conversation turn
                sendHttpWith(cfd, "503 Service Unavailable", "application/json", "Retry-After: 10\r\n", "{\"error\":{\"type\":\"overloaded\",\"message\":\"the model is busy; retry later\"}}");
                return;
            };
            const f = if (route == .anthropic)
                ChatFailure.init(.anthropic, "529 Overloaded", "", "overloaded_error", "the model is busy; retry later")
            else
                ChatFailure.init(route, "503 Service Unavailable", "overloaded", "", "the model is busy; retry later");
            sendHttpWith(cfd, f.status, "application/json", "Retry-After: 10\r\n", f.body);
            return;
        },
    };
    defer if (locked) {
        if (cfg.scheduler) |s| s.unseat() else model_lock.unlock(cfg.io.?);
    };
    if (api != null and shutdown.requested()) return sendShuttingDown(cfd, api.?);
    serveRequest(alloc, cfg, req_buf.items, cfd);
}

/// The most JSON values a body may hold: a parse costs ~50 B a value in a release build
/// (~185 B in Debug), however small the value. Long chats hold a few thousand; an export
/// keeps its token ids, so an import may hold more.
fn maxValues(req: []const u8) usize {
    return if (std.mem.eql(u8, requestPath(req), "/zinc/conversations/import")) 1 << 21 else 1 << 18;
}

/// What a body would cost parsed, by one scan: nested past 256 (parsing is iterative, but
/// writing a Value out or copying one recurses: 4M levels of "[" overflowed a thread's
/// stack in Stringify), or more than `max` values (counted as `[`, `{` and `,` outside
/// strings).
fn jsonShape(body: []const u8, max: usize) enum { ok, deep, many } {
    var depth: usize = 0;
    var values: usize = 0;
    var in_str = false;
    var esc = false;
    for (body) |c| {
        if (in_str) {
            if (esc) esc = false else if (c == '\\') esc = true else if (c == '"') in_str = false;
            continue;
        }
        switch (c) {
            '"' => in_str = true,
            '[', '{' => {
                depth += 1;
                values += 1;
                if (depth > 256) return .deep;
            },
            ',' => values += 1,
            ']', '}' => depth -|= 1,
            else => {},
        }
        if (values > max) return .many;
    }
    return .ok;
}

fn tooDeep(body: []const u8) bool {
    return jsonShape(body, std.math.maxInt(usize)) == .deep;
}

fn sendShuttingDown(fd: libc.fd_t, api: chat.Api) void {
    const f = ChatFailure.shuttingDown(api);
    sendHttp(fd, f.status, "application/json", f.body);
}

/// The model for a turn outside the /v1 chat routes (agent.chatTurn); unlockModel after.
pub fn lockModel(cfg: ServerConfig, fd: libc.fd_t) !void {
    if (cfg.io == null) return;
    switch (waitForModel(cfg, fd)) {
        .locked => {},
        .gone => return error.ClientDisconnected,
        .timeout => return error.Busy,
        .shutdown => return error.ShuttingDown,
    }
}

pub fn unlockModel(cfg: ServerConfig) void {
    if (cfg.io == null) return;
    if (cfg.scheduler) |s| s.unseat() else model_lock.unlock(cfg.io.?);
}

/// Take model_lock (with a scheduler: a seat, one per slot) within the queue timeout; a
/// client that leaves while queued gives up its turn, a stop 503s it.
pub fn waitForModel(cfg: ServerConfig, fd: libc.fd_t) enum { locked, timeout, gone, shutdown } {
    const io = cfg.io.?;
    _ = model_arrivals.fetchAdd(1, .monotonic);
    const deadline = nowMs() + cfg.queue_timeout_ms;
    var waiting = false;
    defer if (waiting) {
        _ = model_waiters.fetchSub(1, .monotonic);
    };
    while (!(if (cfg.scheduler) |s| s.seat() else model_lock.tryLock())) {
        if (!waiting) {
            waiting = true;
            _ = model_waiters.fetchAdd(1, .monotonic);
        }
        if (shutdown.requested()) return .shutdown;
        checkConnection(fd) catch return .gone;
        if (nowMs() >= deadline) return .timeout;
        std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
    }
    return .locked;
}

fn serveStatic(alloc: std.mem.Allocator, cfg: ServerConfig, req: []const u8, fd: libc.fd_t) bool {
    if (cfg.ui_dir == null and cfg.ui_bundle == null) return false;
    const head = std.mem.startsWith(u8, req, "HEAD ");
    if ((!head and !std.mem.startsWith(u8, req, "GET ")) or verdict(cfg, req, fd) != .ok) return false;
    const route = requestPath(req);
    const first = std.mem.sliceTo(std.mem.trimStart(u8, route, "/"), '/');
    if (std.mem.startsWith(u8, route, "/models/") and !std.mem.eql(u8, route, "/models/")) return false;
    if (static_api_names.has(first)) return false;

    var path_buf: [4096]u8 = undefined;
    const relative = static_ui.path(requestTarget(req), &path_buf) catch {
        sendHttp(fd, "400 Bad Request", "text/plain", "");
        return true;
    };
    // Encoded aliases cannot resolve to a file or fallback on an API route.
    if (static_api_names.has(std.mem.sliceTo(relative, '/'))) {
        sendHttp(fd, "404 Not Found", "text/plain", "");
        return true;
    }
    if (cfg.ui_dir) |root| {
        const io = cfg.io orelse return false;
        serveDisk(alloc, io, root, relative, head, fd);
    } else serveEmbedded(alloc, cfg.ui_bundle.?, req, relative, head, fd);
    return true;
}

fn serveDisk(alloc: std.mem.Allocator, io: std.Io, root: std.Io.Dir, relative: []const u8, head: bool, fd: libc.fd_t) void {
    const asset = static_ui.resolve(io, root, relative) catch {
        sendHttp(fd, "404 Not Found", "text/plain", "");
        return;
    };
    defer asset.file.close(io);

    var rewritten: ?[]u8 = null;
    defer if (rewritten) |html| alloc.free(html);
    if (asset.index and asset.size <= 128 * 1024) {
        rewritten = rootSpaIndex(alloc, io, asset) catch return;
    }

    var header_buf: [1024]u8 = undefined;
    const size = if (rewritten) |html| html.len else asset.size;
    const header = std.fmt.bufPrint(&header_buf, "HTTP/1.1 200 OK\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n{s}{s}Connection: close\r\n\r\n", .{
        asset.mime, size, static_ui.headers, static_ui.cacheControl(if (asset.index) "index.html" else relative),
    }) catch return;
    writeAll(fd, header) catch return;
    if (head) return;
    if (rewritten) |html| {
        writeAll(fd, html) catch {};
        return;
    }
    var buffer: [64 * 1024]u8 = undefined;
    var offset: u64 = 0;
    while (offset < size) {
        const n = asset.file.readPositionalAll(io, buffer[0..@min(buffer.len, size - offset)], offset) catch break;
        if (n == 0) break;
        writeAll(fd, buffer[0..n]) catch break;
        offset += n;
    }
}

/// Sends the stored gzip as is when the client takes it, else inflates on the way out.
fn serveEmbedded(alloc: std.mem.Allocator, bundle: *const ui_embed.Bundle, req: []const u8, relative: []const u8, head: bool, fd: libc.fd_t) void {
    const e = bundle.resolve(relative) orelse {
        sendHttp(fd, "404 Not Found", "text/plain", "");
        return;
    };
    const gz = e.gzipped and ui_embed.acceptsGzip(req);
    var header_buf: [1024]u8 = undefined;
    const header = std.fmt.bufPrint(&header_buf, "HTTP/1.1 200 OK\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n{s}{s}{s}{s}Connection: close\r\n\r\n", .{
        e.mime,                                       if (gz) e.bytes.len else e.size,
        if (gz) "Content-Encoding: gzip\r\n" else "", if (e.gzipped) "Vary: Accept-Encoding\r\n" else "",
        static_ui.headers,                            static_ui.cacheControl(e.path),
    }) catch return;
    writeAll(fd, header) catch return;
    if (head) return;
    if (gz or !e.gzipped) return writeAll(fd, e.bytes) catch {};
    const z = alloc.create(ui_embed.Inflater) catch return;
    defer alloc.destroy(z);
    z.init(e.bytes);
    var buf: [16 * 1024]u8 = undefined;
    while (true) {
        const n = z.read(&buf) catch return;
        if (n == 0) return;
        writeAll(fd, buf[0..n]) catch return;
    }
}

/// Stream a `GET /zinc/files/...` download (B7/C9): a workspace file or an upload's
/// `data`, sent in 64 KiB pieces like serveDisk. Returns false when `req` is not one
/// (the buffered route in tools_http.zig handles the rest). Gate: the access verdict.
fn serveFileDownload(alloc: std.mem.Allocator, cfg: ServerConfig, req: []const u8, fd: libc.fd_t) bool {
    if (!std.mem.startsWith(u8, req, "GET ")) return false;
    const target = requestPath(req);
    if (!std.mem.startsWith(u8, target, "/zinc/files")) return false;
    const io = cfg.io orelse return false;
    const store = (cfg.tools orelse return false).env.store orelse return false;
    if (verdict(cfg, req, fd) != .ok) {
        const r = refusal(verdict(cfg, req, fd), req);
        sendHttp(fd, r.status, "application/json", r.body);
        return true;
    }
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const rest = target["/zinc/files".len..];
    var file: std.Io.File = undefined;
    var dir: std.Io.Dir = undefined;
    var mime_name: []const u8 = "file";
    if (std.mem.startsWith(u8, rest, "/w/")) {
        const p = rest[3..];
        const slash = std.mem.indexOfScalar(u8, p, '/') orelse {
            sendHttp(fd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
            return true;
        };
        const decoded = tools_http.percentDecode(a, p[slash + 1 ..]) catch {
            sendHttp(fd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
            return true;
        };
        const clean = tools_mod.files.cleanPath(a, decoded) catch {
            sendHttp(fd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
            return true;
        };
        mime_name = clean;
        const ws_path = store.workspace(a, p[0..slash]) catch {
            sendHttp(fd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
            return true;
        };
        dir = std.Io.Dir.cwd().openDir(io, ws_path, .{}) catch {
            sendHttp(fd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
            return true;
        };
        defer dir.close(io);
        file = beneath.openRead(io, dir, clean) catch {
            sendHttp(fd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
            return true;
        };
    } else {
        if (rest.len < 2 or rest[0] != '/') return false;
        const id = rest[1..];
        tools_mod.files.checkId(id) catch {
            sendHttp(fd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
            return true;
        };
        const info = store.info(a, id) catch {
            sendHttp(fd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
            return true;
        };
        mime_name = info.name;
        const data_path = std.fmt.allocPrint(a, "{s}/files/{s}/data", .{ store.root, id }) catch return true;
        file = std.Io.Dir.cwd().openFile(io, data_path, .{}) catch {
            sendHttp(fd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
            return true;
        };
    }
    defer file.close(io);
    const st = file.stat(io) catch {
        sendHttp(fd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
        return true;
    };
    if (st.kind != .file) {
        sendHttp(fd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
        return true;
    }
    var header_buf: [512]u8 = undefined;
    const header = std.fmt.bufPrint(&header_buf, "HTTP/1.1 200 OK\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ tools_http.mimeType(mime_name), st.size }) catch return true;
    writeAll(fd, header) catch return true;
    var buffer: [64 * 1024]u8 = undefined;
    var offset: u64 = 0;
    while (offset < st.size) {
        const n = file.readPositionalAll(io, buffer[0..@min(buffer.len, st.size - offset)], offset) catch break;
        if (n == 0) break;
        writeAll(fd, buffer[0..n]) catch break;
        offset += n;
    }
    return true;
}

const static_api_names = access.api_roots;

fn rootSpaIndex(alloc: std.mem.Allocator, io: std.Io, asset: static_ui.Asset) !?[]u8 {
    const data = try alloc.alloc(u8, @intCast(asset.size));
    defer alloc.free(data);
    const n = try asset.file.readPositionalAll(io, data, 0);
    return static_ui.rootIndex(alloc, data[0..n]);
}

fn serveRequest(alloc: std.mem.Allocator, cfg: ServerConfig, req: []const u8, fd: libc.fd_t) void {
    resetEarlyHeaders();
    reqlog.begin(req);
    reply_truncated = false;
    defer reqlog.end(reply_truncated);
    serveRequestInner(alloc, cfg, req, fd);
}

fn serveRequestInner(alloc: std.mem.Allocator, cfg: ServerConfig, req_in: []const u8, fd: libc.fd_t) void {
    // API turn (/v1/*): classify once (turn_mode.zig); harness features gate on it below.
    // The plain /v1 path renders the client's body as sent: no Zinc prompt, no runtime block.
    const api = chatApi(req_in);
    const req = req_in;
    var t_arena = std.heap.ArenaAllocator.init(alloc);
    defer t_arena.deinit();
    // a /v1 chat body is parsed once here, read-only, for the checks and the routing below
    // (connection() bounded its size and values; a refused peer never got this far)
    const doc: ?std.json.Value = if (api != null) turn_mode.bodyJson(t_arena.allocator(), req) else null;
    const turn = turn_mode.classifyWith(req, doc);
    const feats = turn_mode.features(turn);
    // a Tailscale device without the key chats; Zinc's tools and harness mode need it
    if (api != null and (turn.mode == .harness or turn.tools == .all)) switch (access.toolsVerdict(cfg.api_key, peerOf(cfg, fd), req)) {
        .ok => {},
        .no_key => return sendHttp(fd, "403 Forbidden", "application/json", no_key_body),
        else => {
            const f = ChatFailure.init(api.?, "401 Unauthorized", "authentication_error", "authentication_error", "from a Tailscale device, Zinc's tools and harness mode need the API key");
            return sendHttp(fd, f.status, "application/json", f.body);
        },
    };
    if (api) |a| if (paramError(objectOf(doc))) |e| return reportChatFailure(fd, a, e, false, null);
    if (api == .openai and hasModel(cfg) and cfg.tokenizer != null and verdict(cfg, req, fd) == .ok and agent.wantsTurn(cfg, turn)) return agent.serve(alloc, cfg, req, fd);
    if (api != null and hasModel(cfg) and cfg.tokenizer != null and verdict(cfg, req, fd) == .ok and agent_api.wantsWith(t_arena.allocator(), cfg, turn, doc, api.?)) return agent_api.serve(alloc, cfg, req, fd, api.?);
    if (api != null and hasModel(cfg) and cfg.tokenizer != null and
        verdict(cfg, req, fd) == .ok and streamOf(doc))
    {
        const tok = cfg.tokenizer.?;
        const api_now = api.?;
        const body_off = std.mem.indexOf(u8, req, "\r\n\r\n");
        const req_body = if (body_off) |o| req[o + 4 ..] else "";
        var tools_arena = std.heap.ArenaAllocator.init(alloc);
        defer tools_arena.deinit();
        const req_root = objectOf(doc);
        request_tools = toolsValue(tools_arena.allocator(), api_now, req_root);
        defer request_tools = null;
        var prompt = promptIdsCapped(alloc, tok, api.?, req_body, cfg.chat, @max(contextSize(cfg), 1)) catch |err| {
            reportChatFailure(fd, api.?, err, false, null);
            return;
        };
        defer prompt.deinit(alloc);
        if (cfg.capture_dir) |cd| if (cfg.io) |cio| blk2: {
            var ca = std.heap.ArenaAllocator.init(alloc);
            defer ca.deinit();
            capture_mod.capture(cio, ca.allocator(), cd, req, prompt.rendered);
            break :blk2 {};
        };
        var plan = planImages(alloc, cfg, tok, &prompt) catch |err| {
            reportChatFailure(fd, api.?, err, false, null);
            return;
        };
        defer if (plan) |*p| p.deinit(alloc);
        // too long is a 400 before the stream starts (the UI shows no error chunk)
        if (plan) |p| if (prompt.ids.len - p.ones.len + engine.vision_input.tokens(p, visionOf(cfg).?) >= maxContext(cfg)) {
            reportChatFailure(fd, api_now, error.ContextTooLong, false, null);
            return;
        };
        // an encode takes seconds (minutes on the CPU): headers first, then progress
        var prog: ImageProgress = .{ .ka = .{ .fd = fd, .api = api_now }, .progress = api_now == .openai and wantsProgress(req_root), .t0 = nowMs() };
        if (plan) |p| if (p.work() > 0) {
            writeAll(fd, sse_headers) catch return;
            prompt.headers_sent = true;
            prog.total = visionOf(cfg).?.c.depth * p.ones.len;
            ImageProgress.f(&prog) catch return; // at once: the client sees the stream start
        };
        const hs = prompt.headers_sent;
        const hook: ?engine.Hook = if (hs) .{ .ctx = &prog, .f = ImageProgress.layer } else null;
        var vis: ?engine.vision_input.Out = if (plan) |*p| encodeImages(alloc, cfg, tok, &prompt, p, hook) catch |err| {
            reportChatFailure(fd, api.?, err, hs, null);
            return;
        } else null;
        defer if (vis) |*o| o.deinit(alloc);
        const room = ctx_limit.budget(req_root, prompt.ids.len, contextSize(cfg)) catch |err| {
            reportChatFailure(fd, api.?, err, false, null);
            return;
        };
        const lm = sessionFor(cfg, prompt.ids, if (vis) |o| o.images else &.{}) catch |err| {
            reportChatFailure(fd, api.?, err, hs, null);
            return;
        };
        defer doneWith(cfg);
        defer lm.images = &.{};
        if (prompt.ids.len == 0 or prompt.ids.len >= lm.max_context) {
            reportChatFailure(fd, api.?, if (prompt.ids.len == 0) error.EmptyPrompt else error.ContextTooLong, hs, null);
            return;
        }
        var gp = genParams(req_root, cfg.max_tokens, cfg.default_sample);
        gp.sample = think_req.withPresence(applySample(gp.sample, cfg.default_sample, prompt.thinking, request_tools != null, feats), gp.sample.given, tok, req_root, prompt.thinking, feats.zinc_defaults, think_req.envPresence());
        if (room) |b| gp.max_tokens = @min(gp.max_tokens, b);
        var stop_buf: [stops.max_stops][]const u8 = undefined;
        if (req_root) |r| gp.stops = stops.parse(r, &stop_buf) catch |err| {
            reportChatFailure(fd, api.?, err, hs, null);
            return;
        };
        reseed(cfg, lm, gp.seed);
        lm.stops = .{ .tok = tok, .list = gp.stops };
        defer lm.stops = .{};
        const active = constrain(alloc, cfg, lm, tok, api_now, req_root, prompt.thinking) catch |err| {
            reportChatFailure(fd, api_now, err, hs, lm.last_fit);
            return;
        };
        defer unconstrain(alloc, lm, active);
        var think = think_req.budgetFor(tools_arena.allocator(), tok, req_root, prompt.thinking, turn, thinkClock()) catch |err| {
            reportChatFailure(fd, api_now, err, hs, lm.last_fit);
            return;
        };
        lm.think = if (think) |*b| b else null;
        defer lm.think = null;
        lm.guard_repeat = feats.repeat_guard; // a looping reply ends with finish length
        lm.guard_skip = repeat_guard.toolSpan(tok); // a tool call's body is never cut
        defer lm.guard_repeat = false;
        // Both stream handlers write headers before any fallible generation work.
        (switch (api.?) {
            .openai => streamLiveOpenAi(fd, alloc, lm, tok, prompt, gp),
            .anthropic => streamLiveAnthropic(fd, alloc, lm, tok, prompt, gp),
            .responses => streamLiveResponses(fd, alloc, lm, tok, prompt, gp, chat_resp.namespaces(tools_arena.allocator(), req_root orelse .empty) catch &.{}),
        }) catch |err| reportChatFailure(fd, api.?, err, true, lm.last_fit);
        return;
    }
    if (conv_turn.route(req)) |r| if (verdict(cfg, req, fd) == .ok) return conv_turn.serve(alloc, cfg, req, fd, r.kind, r.id);
    if (@import("draft.zig").route(req)) |id| if (verdict(cfg, req, fd) == .ok) return @import("draft.zig").serve(alloc, cfg, req, fd, id);
    if (std.mem.startsWith(u8, req, "GET ")) if (conv_api.split(std.mem.sliceTo(requestPath(req), '?'))) |sp| if (std.mem.eql(u8, sp.rest, "/stream") and verdict(cfg, req, fd) == .ok)
        return conv_turn.follow(fd, sp.id);
    if (serveStatic(alloc, cfg, req, fd)) return;
    // B7 (C9): stream /zinc/files downloads instead of holding the file in RAM
    if (serveFileDownload(alloc, cfg, req, fd)) return;
    const resp = handleRequestWithSocket(alloc, cfg, req, fd, .{ .root = doc }) catch |err| {
        if (api) |route| reportChatFailure(fd, route, err, false, frontFit());
        return;
    };
    defer alloc.free(resp.body);
    if (resp.extra.len > 0) sendHttpWith(fd, resp.status, resp.content_type, resp.extra, resp.body) else sendHttp(fd, resp.status, resp.content_type, resp.body);
}

pub fn isServerAlive(port: u16) bool {
    const sock = libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
    if (sock < 0) return false;
    defer _ = libc.close(sock);

    var addr: libc.sockaddr.in = .{
        .family = libc.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    return libc.connect(sock, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) == 0;
}

test "HTTP API: OpenAI & Anthropic formatting with <think> and <tool_call>" {
    const alloc = std.testing.allocator;
    const raw = ctl.marked("<think>Check main.zig</think>" ++
        "Opening café/日本語.zig 🙂." ++
        "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.zig\n</parameter>\n</function>\n</tool_call><|im_end|>");

    const oai = try formatOpenAiResponse(alloc, raw);
    defer alloc.free(oai);
    try std.testing.expect(std.mem.indexOf(u8, oai, "Opening café/日本語.zig 🙂.") != null);
    try std.testing.expect(std.mem.indexOf(u8, oai, "\"reasoning_content\":\"Check main.zig\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, oai, "\"finish_reason\":\"tool_calls\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, oai, "\"name\":\"read_file\"") != null);

    const ant = try formatAnthropicResponse(alloc, raw);
    defer alloc.free(ant);
    try std.testing.expect(std.mem.indexOf(u8, ant, "Opening café/日本語.zig 🙂.") != null);
    try std.testing.expect(std.mem.indexOf(u8, ant, "\"type\":\"thinking\",\"thinking\":\"Check main.zig\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ant, "\"signature\":\"zinc\"") != null); // handed back next round, still rendered
    try std.testing.expect(std.mem.indexOf(u8, ant, "\"type\":\"tool_use\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ant, "\"stop_reason\":\"tool_use\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ant, "\"input\":{\"path\": \"src/main.zig\"}") != null);
}

test "any model name is answered by the served model (never a model 404)" {
    const alloc = std.testing.allocator;
    try std.testing.expect(modelServed(model_id));
    try std.testing.expect(modelServed("claude-sonnet-4-5"));
    try std.testing.expect(modelServed("claude-opus-4-1[1m]"));
    try std.testing.expect(modelServed("gpt-4o"));
    try std.testing.expect(modelServed("llama.cpp"));
    try std.testing.expect(modelServed("zinc/anything"));
    try std.testing.expect(modelServed(""));
    // no model loaded: 503 (not 404) for every name a generic client may send
    for ([_][]const u8{ "claude-sonnet-4-5", "gpt-4o", "llama-3", "x" }) |name| {
        const req = try std.fmt.allocPrint(alloc, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n{{\"model\":\"{s}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}", .{name});
        defer alloc.free(req);
        const r = try handleRequest(alloc, .{}, req);
        defer alloc.free(r.body);
        try std.testing.expectEqualStrings("503 Service Unavailable", r.status);
    }
    const one = try handleRequest(alloc, .{}, "GET /v1/models/llama-3 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(one.body);
    try std.testing.expectEqualStrings("200 OK", one.status);
    try std.testing.expect(std.mem.indexOf(u8, one.body, model_id) != null);
}

test "health says warming, with progress, while the experts move into RAM" {
    const alloc = std.testing.allocator;
    const warm = engine.warm;
    defer warm.reset();
    const fake: [4096]u8 = @splat(0);
    warm.plan(&fake, .copy);
    warm.done_bytes.store(1024, .release);
    const h = try handleRequest(alloc, .{}, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(h.body);
    const v = try std.json.parseFromSlice(std.json.Value, alloc, h.body, .{});
    defer v.deinit();
    try std.testing.expectEqualStrings("warming", v.value.object.get("status").?.string);
    try std.testing.expectEqual(@as(i64, 4096), v.value.object.get("warming").?.object.get("total_bytes").?.integer);
    const p = try handleRequest(alloc, .{}, "GET /props HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(p.body);
    try std.testing.expect(std.mem.indexOf(u8, p.body, "\"warming\":{\"active\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, p.body, "\"grammar\":true") != null);
    warm.phase.store(.done, .release);
    const d = try handleRequest(alloc, .{}, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(d.body);
    try std.testing.expect(std.mem.startsWith(u8, d.body, "{\"status\":\"ok\""));
    try std.testing.expect(std.mem.indexOf(u8, d.body, "\"experts\"") == null); // unknown
    const c = try handleRequest(alloc, .{ .experts_mode = "cgroup" }, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(c.body);
    const cv = try std.json.parseFromSlice(std.json.Value, alloc, c.body, .{});
    defer cv.deinit();
    try std.testing.expectEqualStrings("cgroup", cv.value.object.get("experts").?.string);
}

test "health and stats say gpu none, ok, and retired with the error" {
    const alloc = std.testing.allocator;
    const stats = @import("stats.zig");
    const gpu = engine.Gpu;
    var g: gpu = undefined;
    @memset(std.mem.asBytes(&g), 0);
    g.regions = .empty;
    g.segs = .empty;
    g.pend = .empty;
    defer hal.resetForTest();
    hal.resetForTest();
    hal.retired.store(false, .release);
    hal.retired_err.store(0, .release);
    const none = try handleRequest(alloc, .{}, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(none.body);
    try std.testing.expectEqualStrings("200 OK", none.status);
    try std.testing.expect(std.mem.indexOf(u8, none.body, "\"engine\":\"zinc\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, none.body, "\"gpu\":\"none\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, none.body, "\"status\":\"ok\"") != null);
    // a live Gpu with no failure: ok. (loaded_model's st.gpu is the read path.)
    var session: engine.Session = undefined;
    @memset(std.mem.asBytes(&session), 0);
    session.st.gpu = &g;
    const ok = try handleRequest(alloc, .{ .loaded_model = &session }, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(ok.body);
    try std.testing.expectEqualStrings("200 OK", ok.status);
    try std.testing.expect(std.mem.indexOf(u8, ok.body, "\"gpu\":\"ok\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ok.body, "\"status\":\"ok\"") != null);
    g.fail(error.GpuSyncFailed);
    const dead = try handleRequest(alloc, .{ .loaded_model = &session }, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(dead.body);
    try std.testing.expectEqualStrings("200 OK", dead.status);
    try std.testing.expect(std.mem.indexOf(u8, dead.body, "\"engine\":\"zinc\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, dead.body, "\"gpu\":\"retired\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, dead.body, "\"gpu_error\":\"GpuSyncFailed\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, dead.body, "\"degraded\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, dead.body, "\"status\":\"degraded\"") != null);
    const st = try stats.json(alloc, .{ .gpu_error = "GpuSyncFailed", .gpu_state = "retired", .loaded = true });
    defer alloc.free(st);
    try std.testing.expect(std.mem.indexOf(u8, st, "\"gpu\":\"retired\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, st, "\"gpu_error\":\"GpuSyncFailed\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, st, "\"degraded\":true") != null);
    const ok_st = try stats.json(alloc, .{ .gpu_state = "ok", .loaded = true });
    defer alloc.free(ok_st);
    try std.testing.expect(std.mem.indexOf(u8, ok_st, "\"gpu\":\"ok\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ok_st, "degraded") == null);
}

test "health is valid JSON with slots, the governor (before and after a reading) and warming" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var sl = try Slots.init(alloc, &model, .{}, 2, std.math.maxInt(usize));
    defer sl.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try @import("../gov/sample.zig").fakeRoot(io, tmp.dir);
    var rb: [128]u8 = undefined;
    const S = struct {
        fn vram() ?u64 {
            return 5 << 30;
        }
    };
    var g = Governor.init(io, .{ .root = try std.fmt.bufPrint(&rb, ".zig-cache/tmp/{s}", .{tmp.sub_path}), .vram_free = S.vram });
    defer g.deinit();
    const warm = engine.warm;
    defer warm.reset();
    const fake: [4096]u8 = @splat(0);
    for (0..4) |i| {
        if (i == 1) g.tick(false, 10_000);
        if (i == 2) warm.plan(&fake, .copy);
        const cfg: ServerConfig = .{ .slots = &sl, .governor = if (i < 3) &g else null };
        const h = try handleRequest(alloc, cfg, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        defer alloc.free(h.body);
        const v = try std.json.parseFromSlice(std.json.Value, alloc, h.body, .{});
        defer v.deinit();
        try std.testing.expect(v.value.object.get("sessions") != null);
        try std.testing.expectEqual(i < 3, v.value.object.get("memory") != null);
    }
}

test "HTTP router: health, models, 503 without model, and SSE streaming" {
    const alloc = std.testing.allocator;
    const h = try handleRequest(alloc, .{}, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(h.body);
    try std.testing.expectEqualStrings("200 OK", h.status);
    try std.testing.expect(std.mem.indexOf(u8, h.body, "\"engine\":\"zinc\"") != null);

    const no_model = try handleRequest(alloc, .{}, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(no_model.body);
    try std.testing.expectEqualStrings("503 Service Unavailable", no_model.status);

    // Security: DNS rebinding and cross-origin browser requests must be blocked with 403
    const rebind = try handleRequest(alloc, .{}, "GET /health HTTP/1.1\r\nHost: evil.attacker.com\r\n\r\n");
    defer alloc.free(rebind.body);
    try std.testing.expectEqualStrings("403 Forbidden", rebind.status);

    const cors = try handleRequest(alloc, .{}, "GET /health HTTP/1.1\r\nHost: localhost:8080\r\nOrigin: https://evil.com\r\n\r\n");
    defer alloc.free(cors.body);
    try std.testing.expectEqualStrings("403 Forbidden", cors.status);

    // Security: malformed tool_call JSON must safely sanitize to {}
    const bad_tool = try formatAnthropicResponse(alloc, ctl.marked("<tool_call>{\"name\":\"x\",\"arguments\":{BROKEN}}</tool_call>"));
    defer alloc.free(bad_tool);
    try std.testing.expect(std.mem.indexOf(u8, bad_tool, "\"input\":{}") != null);

    const m = try handleRequest(alloc, .{}, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(m.body);
    try std.testing.expect(std.mem.indexOf(u8, m.body, "\"data\":[]") != null);

    const oai_sse = try formatOpenAiSse(alloc, ctl.marked("<think>Plan</think>café 日本語 🙂<tool_call>{\"name\":\"ls\",\"arguments\":{}}</tool_call><|im_end|>"));
    defer alloc.free(oai_sse);
    try std.testing.expect(std.mem.indexOf(u8, oai_sse, "café 日本語 🙂") != null);
    try std.testing.expect(std.mem.indexOf(u8, oai_sse, "\"reasoning_content\":\"Plan\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, oai_sse, "\"tool_calls\":[{\"index\":0") != null); // was dropped
    try std.testing.expect(std.mem.indexOf(u8, oai_sse, "\"type\":\"function\",\"function\":{\"name\":") != null);
    try std.testing.expect(std.mem.indexOf(u8, oai_sse, "data: [DONE]") != null);

    const ant_sse = try formatAnthropicSse(alloc, ctl.marked("<think>Plan</think>café 日本語 🙂<tool_call>{\"name\":\"ls\",\"arguments\":{}}</tool_call><|im_end|>"));
    defer alloc.free(ant_sse);
    try std.testing.expect(std.mem.indexOf(u8, ant_sse, "café 日本語 🙂") != null);
    try std.testing.expect(std.mem.indexOf(u8, ant_sse, "event: message_start") != null);
    try std.testing.expect(std.mem.indexOf(u8, ant_sse, "\"type\":\"input_json_delta\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ant_sse, "event: message_stop") != null);
}

test "tool_choice none drops the call; single-call caps at one (buffered)" {
    const alloc = std.testing.allocator;
    const one = ctl.marked("<tool_call>{\"name\":\"ls\",\"arguments\":{}}</tool_call><|im_end|>");
    const two = ctl.marked("<tool_call>{\"name\":\"ls\",\"arguments\":{}}</tool_call><tool_call>{\"name\":\"pwd\",\"arguments\":{}}</tool_call><|im_end|>");
    const none: grammar_req.ToolPolicy = .{ .no_tools = true };
    const single: grammar_req.ToolPolicy = .{ .single_call = true };
    defer reply_stop = null;
    const OaContent = struct {
        fn f(a: std.mem.Allocator, raw: []const u8, thinking: bool, pol: grammar_req.ToolPolicy) ![]u8 {
            return formatOpenAiContentPol(a, raw, thinking, false, pol);
        }
    };
    const cases = [_]struct { format: *const fn (std.mem.Allocator, []const u8, bool, grammar_req.ToolPolicy) anyerror![]u8, call: []const u8, two: usize, finish: []const u8, single_finish: []const u8 }{
        .{ .format = OaContent.f, .call = "\"tool_calls\":[", .two = 1, .finish = "\"finish_reason\":\"stop\"", .single_finish = "\"finish_reason\":\"tool_calls\"" },
        .{ .format = formatAnthropicResponsePol, .call = "\"tool_use\"", .two = 3, .finish = "\"stop_reason\":\"end_turn\"", .single_finish = "\"stop_reason\":\"tool_use\"" },
        .{ .format = formatOpenAiSsePol, .call = "\"tool_calls\":[", .two = 2, .finish = "\"finish_reason\":\"stop\"", .single_finish = "\"finish_reason\":\"tool_calls\"" },
        .{ .format = formatAnthropicSsePol, .call = "\"tool_use\"", .two = 3, .finish = "\"stop_reason\":\"end_turn\"", .single_finish = "\"stop_reason\":\"tool_use\"" },
    };
    for (cases) |case| {
        const dropped = try case.format(alloc, one, false, none);
        defer alloc.free(dropped);
        try std.testing.expect(std.mem.indexOf(u8, dropped, case.call) == null);
        try std.testing.expect(std.mem.indexOf(u8, dropped, case.finish) != null);
        const both = try case.format(alloc, two, false, .{});
        defer alloc.free(both);
        try std.testing.expectEqual(@as(usize, case.two), std.mem.count(u8, both, case.call));
        try std.testing.expect(std.mem.indexOf(u8, both, "pwd") != null);
        const capped = try case.format(alloc, two, false, single);
        defer alloc.free(capped);
        try std.testing.expectEqual(@as(usize, if (std.mem.eql(u8, case.call, "\"tool_use\"")) 2 else 1), std.mem.count(u8, capped, case.call));
        try std.testing.expect(std.mem.indexOf(u8, capped, case.single_finish) != null);
        try std.testing.expect(std.mem.indexOf(u8, capped, "pwd") == null);
    }
    const resp_none = try responses.formatPol(alloc, one, false, null, &.{}, .{}, none);
    defer alloc.free(resp_none);
    try std.testing.expect(std.mem.indexOf(u8, resp_none, "function_call") == null);
    try std.testing.expect(std.mem.indexOf(u8, resp_none, "\"status\":\"completed\"") != null);
    const resp_two = try responses.formatPol(alloc, two, false, null, &.{}, .{}, .{});
    defer alloc.free(resp_two);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, resp_two, "\"type\":\"function_call\""));
    const resp_one = try responses.formatPol(alloc, two, false, null, &.{}, .{}, single);
    defer alloc.free(resp_one);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, resp_one, "\"type\":\"function_call\""));
    try std.testing.expect(std.mem.indexOf(u8, resp_one, "pwd") == null);
}

test "Anthropic reply cut at a stop string: stop_sequence names it" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqualStrings("ab", try cutAtStop(std.testing.allocator, "abENDcd", &.{ "zz", "END" }));
    defer reply_stop = null;
    const r = try formatAnthropicResponseWithThinking(alloc, "ab", false);
    defer alloc.free(r);
    try std.testing.expect(std.mem.indexOf(u8, r, "\"stop_reason\":\"stop_sequence\",\"stop_sequence\":\"END\"") != null);
    _ = try cutAtStop(std.testing.allocator, "abcd", &.{"END"});
    const r2 = try formatAnthropicResponseWithThinking(alloc, "ab", false);
    defer alloc.free(r2);
    try std.testing.expect(std.mem.indexOf(u8, r2, "\"stop_reason\":\"end_turn\",\"stop_sequence\":null") != null);
}

test "generated Anthropic blocks round-trip: prompt2 extends prompt1 by the generated bytes" {
    const alloc = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    // a streamed round: thinking block (with signature), text, tool_use
    const sse = try formatAnthropicSseWithThinking(alloc, ctl.marked("\n auditing\n</think>Got it - full audit. Let me first get oriented.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.zig\n</parameter>\n</function>\n</tool_call><|im_end|>"), true);
    defer alloc.free(sse);
    try std.testing.expect(std.mem.indexOf(u8, sse, "\"signature\":\"\"") != null);
    // buffered SSE emits signature_delta before content_block_stop (like srv_anthropic)
    const sd = std.mem.indexOf(u8, sse, "\"type\":\"signature_delta\",\"signature\":\"zinc\"") orelse return error.MissingSignatureDelta;
    const sto = std.mem.indexOfPos(u8, sse, sd, "event: content_block_stop") orelse return error.MissingStop;
    try std.testing.expect(sd < sto);
    // the non-streamed round carries signature "zinc"; the client hands both back
    const json = try formatAnthropicResponseWithThinking(alloc, ctl.marked("\n auditing\n</think>Got it - full audit. Let me first get oriented.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.zig\n</parameter>\n</function>\n</tool_call><|im_end|>"), true);
    defer alloc.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"signature\":\"zinc\"") != null);
    // rebuild the assistant turn as a client would (blocks as sent), render round 2
    const head = "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16000},\"tools\":[{\"name\":\"read_file\",\"description\":\"Read\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}],\"system\":\"Be brief.\",\"messages\":[{\"role\":\"user\",\"content\":\"audit\"}";
    const p1 = try chat.encode(a, .anthropic, head ++ "]}", .{});
    const t1 = try p1.text(a);
    const turn = "{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"\\n auditing\\n\",\"signature\":\"zinc\"},{\"type\":\"text\",\"text\":\"Got it - full audit. Let me first get oriented.\\n\"},{\"type\":\"tool_use\",\"id\":\"toolu_zinc_1_0\",\"name\":\"read_file\",\"input\":{\"path\":\"src/main.zig\"}}]}";
    const p2 = try chat.encode(a, .anthropic, head ++ "," ++ turn ++ ",{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_zinc_1_0\",\"content\":\"file body\"}]}]}", .{});
    const t2 = try p2.text(a);
    const want = try std.fmt.allocPrint(a, "{s}\n auditing\n</think>Got it - full audit. Let me first get oriented.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.zig\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nfile body\n<|im_end|>\n<|im_start|>assistant\n<think>", .{t1});
    try std.testing.expectEqualStrings(want, t2);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, t2, "Got it - full audit"));
}

test "serve pipeline on the reference fixture: OpenAI, Anthropic, health, context limit" {
    const alloc = std.testing.allocator;
    const hf_tok =
        \\{"added_tokens":[{"id":4,"content":"<|im_end|>","special":true}],
        \\ "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"hi":3},"merges":[]}}
    ;
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(alloc, hf_tok);
    defer tok.deinit();

    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();

    const cfg = ServerConfig{ .model_path = "fixture", .tensors_loaded = ckpt.map.count(), .loaded_model = &session, .tokenizer = &tok, .max_tokens = 3 };

    try expectSocketResponse(alloc, cfg, "GET /props HTTP/1.1\r\nHost: localhost\r\n\r\n", "200", "\"role\":\"model\"");
    try expectSocketResponse(alloc, cfg, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n", "200", "\"value\":\"loaded\"");
    try expectSocketResponse(alloc, cfg, "GET /slots HTTP/1.1\r\nHost: localhost\r\n\r\n", "200", "\"is_processing\":false");
    try expectSocketResponse(alloc, cfg, "POST /tokenize HTTP/1.1\r\nHost: localhost\r\n\r\n{\"content\":\"abc\"}", "200", "\"tokens\":[0,1,2]");
    try expectSocketResponse(alloc, cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"n_predict\":0,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}", "200", "\"predicted_n\":0");

    const req_oai = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}";
    const r1 = try handleRequest(alloc, cfg, req_oai);
    defer alloc.free(r1.body);
    try std.testing.expectEqualStrings("200 OK", r1.status);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"object\":\"chat.completion\"") != null);
    // a reply cut off by max_tokens says so
    if (session.truncated) try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"finish_reason\":\"length\"") != null);
    const img = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"x\"}}]}]}";
    const ri = try handleRequest(alloc, cfg, img);
    defer alloc.free(ri.body);
    try std.testing.expectEqualStrings("400 Bad Request", ri.status);
    try std.testing.expect(std.mem.indexOf(u8, ri.body, "no remote URLs") != null);
    // a real data URL, but this server has no vision encoder
    const img2 = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,QUJD\"}}]}]}";
    const ri2 = try handleRequest(alloc, cfg, img2);
    defer alloc.free(ri2.body);
    try std.testing.expectEqualStrings("400 Bad Request", ri2.status);
    try std.testing.expect(std.mem.indexOf(u8, ri2.body, "without the vision encoder") != null);

    const req_ant = "POST /v1/messages HTTP/1.1\r\nHost: localhost:8080\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}";
    const r2 = try handleRequest(alloc, cfg, req_ant);
    defer alloc.free(r2.body);
    try std.testing.expectEqualStrings("200 OK", r2.status);
    try std.testing.expect(std.mem.indexOf(u8, r2.body, "\"type\":\"message\"") != null);

    const req_resp = "POST /v1/responses HTTP/1.1\r\nHost: localhost:8080\r\n\r\n{\"instructions\":\"x\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"abc\"}]}]}";
    const r4 = try handleRequest(alloc, cfg, req_resp);
    defer alloc.free(r4.body);
    try std.testing.expectEqualStrings("200 OK", r4.status);
    try std.testing.expect(std.mem.indexOf(u8, r4.body, "\"object\":\"response\"") != null);
    if (session.truncated) {
        try std.testing.expect(std.mem.indexOf(u8, r4.body, "\"status\":\"incomplete\",") != null);
        try std.testing.expect(std.mem.indexOf(u8, r4.body, "\"reason\":\"max_output_tokens\"") != null);
    } else try std.testing.expect(std.mem.indexOf(u8, r4.body, "\"status\":\"completed\"") != null);
    const resp_stream = "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n\r\n{\"stream\":true,\"input\":\"abc\"}";
    try expectSocketResponse(alloc, cfg, resp_stream, "200 OK", "event: response.created");
    try expectSocketResponse(alloc, cfg, resp_stream, "200 OK", if (session.truncated) "event: response.incomplete" else "event: response.completed");

    const openai_stream = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n" ++
        "{\"stream\":true,\"max_tokens\":1,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]";
    try expectSocketResponse(alloc, cfg, openai_stream ++ ",\"timings_per_token\":true,\"chat_template_kwargs\":{\"enable_thinking\":false}}", "200 OK", "\"predicted_n\":1");
    try expectSocketResponse(alloc, cfg, openai_stream ++ ",\"stream_options\":{\"include_usage\":true}}", "200 OK", "\"completion_tokens\":1,");
    try expectSocketResponse(alloc, cfg, openai_stream ++ ",\"stream_options\":{\"include_usage\":true}}", "200 OK", "\"timings\":{");
    try expectSocketResponse(alloc, cfg, openai_stream ++ ",\"stream_options\":{\"include_usage\":true}}", "200 OK", "\"restored_n\":0,\"restore_ms\":0,\"total_ms\":");
    try expectSocketResponse(alloc, cfg, openai_stream ++ ",\"timings_per_token\":true}", "200 OK", "\"ttft_ms\":");
    // a client that asked for neither gets no choices-less timing chunk
    try expectSocketResponseWithout(alloc, cfg, openai_stream ++ ",\"stream_options\":{\"include_usage\":false}}", "200 OK", "\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n", "\"choices\":[]");
    try expectSocketResponseWithout(alloc, cfg, openai_stream ++ "}", "200 OK", "data: [DONE]\n\n", "\"timings\"");

    const h = try handleRequest(alloc, cfg, "GET /health HTTP/1.1\r\nHost: localhost:8080\r\n\r\n");
    defer alloc.free(h.body);
    try std.testing.expect(std.mem.indexOf(u8, h.body, "\"model_loaded\":true") != null);
    try std.testing.expect(session.tokens_generated > 0);

    // more than 8 stop strings is a 400, on either key and both paths; 8 generate
    const stops8 = "[\"q0\",\"q1\",\"q2\",\"q3\",\"q4\",\"q5\",\"q6\",\"q7\"]";
    const stops9 = "[\"q0\",\"q1\",\"q2\",\"q3\",\"q4\",\"q5\",\"q6\",\"q7\",\"q8\"]";
    const msg8 = "{\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}],\"stop\":" ++ stops8 ++ "}";
    const msg9 = "{\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}],\"stop\":" ++ stops9 ++ "}";
    const ant8 = "{\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}],\"stop_sequences\":" ++ stops8 ++ "}";
    const ant9 = "{\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}],\"stop_sequences\":" ++ stops9 ++ "}";
    const head_oai_s = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const head_ant_s = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n";
    try expectSocketResponse(alloc, cfg, head_oai_s ++ msg8, "200 OK", "\"object\":\"chat.completion\"");
    try expectSocketResponse(alloc, cfg, head_ant_s ++ ant8, "200 OK", "\"type\":\"message\"");
    try expectSocketResponse(alloc, cfg, head_oai_s ++ msg9, "400 Bad Request", "\"error\":{\"type\":\"invalid_request_error\",\"message\":\"at most 8 stop strings\"}");
    try expectSocketResponse(alloc, cfg, head_ant_s ++ ant9, "400 Bad Request", "\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"at most 8 stop strings\"}");
    // ... and on the streamed path too (400 before any SSE header, so it is not an error chunk)
    const msg9s = "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}],\"stop\":" ++ stops9 ++ "}";
    try expectSocketResponse(alloc, cfg, head_oai_s ++ msg9s, "400 Bad Request", "\"message\":\"at most 8 stop strings\"");
    const msg8s = "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}],\"stop\":" ++ stops8 ++ "}";
    try expectSocketResponse(alloc, cfg, head_oai_s ++ msg8s, "200 OK", "data: [DONE]");

    const bad_vocab = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"x\":320},\"merges\":[]}}";
    var bad_tok = try bpe.Tokenizer.loadHuggingFaceJson(alloc, bad_vocab);
    defer bad_tok.deinit();
    const bad_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]";
    const prompt = try promptIds(alloc, &bad_tok, .openai, bad_body ++ "}", .{});
    defer prompt.deinit(alloc);
    try std.testing.expectEqualSlices(u32, &.{320}, prompt.ids);
    try std.testing.expectError(error.TokenOutOfRange, session.generate(alloc, prompt.ids, 1, null, .{}));

    var bad_cfg = cfg;
    bad_cfg.tokenizer = &bad_tok;
    const oai = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const ant = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const oai_error = "{\"error\":{\"type\":\"server_error\",\"message\":\"chat generation failed: retry next moment; if it keeps failing, `zn doctor` names the problem and its fix\"}}";
    const ant_error = "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"chat generation failed: retry next moment; if it keeps failing, `zn doctor` names the problem and its fix\"}}";
    try expectSocketResponse(alloc, bad_cfg, oai ++ bad_body ++ "}", "500 Internal Server Error", "\r\n\r\n" ++ oai_error);
    try expectSocketResponse(alloc, bad_cfg, ant ++ bad_body ++ "}", "500 Internal Server Error", "\r\n\r\n" ++ ant_error);
    try expectSocketResponse(alloc, bad_cfg, oai ++ bad_body ++ ",\"stream\":true}", "200 OK", "data: " ++ oai_error ++ "\n\ndata: [DONE]\n\n");
    try expectSocketResponse(alloc, bad_cfg, ant ++ bad_body ++ ",\"stream\":true}", "200 OK", "event: error\ndata: " ++ ant_error ++ "\n\n");
    try expectSocketResponse(alloc, cfg, oai ++ "{", "400 Bad Request", "\r\n\r\n{\"error\":{\"type\":\"invalid_request_error\"");
    try expectSocketResponse(alloc, cfg, ant ++ "{\"stream\":true,", "400 Bad Request", "\r\n\r\n{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\"");

    session.max_context = 2;
    const r3 = try handleRequest(alloc, cfg, req_oai);
    defer alloc.free(r3.body);
    try std.testing.expectEqualStrings("400 Bad Request", r3.status);
    try std.testing.expect(std.mem.indexOf(u8, r3.body, "\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"") != null);
}

test "Host and Origin must name localhost exactly, once" {
    const alloc = std.testing.allocator;
    const ok = [_][]const u8{
        "Host: localhost\r\n",
        "Host: LocalHost:8080\r\n",
        "Host: 127.0.0.1\r\n",
        "Host: 127.0.0.1:65535\r\n",
        "Host: [::1]:1\r\nOrigin: http://localhost:8080\r\n",
        "Host: [::1]\r\nOrigin: https://127.0.0.1\r\n",
    };
    const bad = [_][]const u8{
        "",
        "Host: localhost.evil.com\r\n",
        "Host: 127.0.0.1.evil.com\r\n",
        "Host: [::1]evil\r\n",
        "Host: localhost:\r\n",
        "Host: localhost:65536\r\n",
        "Host: localhost:+80\r\n",
        "Host: localhost:8_0\r\n",
        "Host: localhost@evil.com\r\n",
        "Host: localhost\r\nHost: evil.com\r\n",
        "Host: localhost\r\nHost: localhost\r\n",
        "Host: localhost\r\nOrigin: http://localhost.evil.com\r\n",
        "Host: localhost\r\nOrigin: http://localhost/x\r\n",
        "Host: localhost\r\nOrigin: http://localhost\r\nOrigin: http://localhost\r\n",
        "Host: localhost\r\nOrigin: null\r\n",
    };
    for (ok ++ bad, 0..) |hdrs, i| {
        const req = try std.mem.concat(alloc, u8, &.{ "GET /health HTTP/1.1\r\n", hdrs, "\r\n" });
        defer alloc.free(req);
        const r = try handleRequest(alloc, .{}, req);
        defer alloc.free(r.body);
        try std.testing.expectEqualStrings(if (i < ok.len) "200 OK" else "403 Forbidden", r.status);
    }
}

/// Send `req` to connection() over a socketpair; the reply must start with `status`.
fn expectConnection(cfg: ServerConfig, req: []const u8, status: []const u8) !void {
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    try writeAll(fds[1], req);
    _ = libc.shutdown(fds[1], libc.SHUT.WR);
    connection(std.testing.allocator, cfg, fds[0]); // closes fds[0]
    var buf: [256]u8 = undefined;
    const n = libc.read(fds[1], &buf, buf.len);
    try std.testing.expect(n > 0);
    try std.testing.expectStringStartsWith(buf[0..@intCast(n)], "HTTP/1.1 ");
    try std.testing.expectStringStartsWith(buf["HTTP/1.1 ".len..@intCast(n)], status);
}

test "ledger: a request's body is in `requests` while it is served, and given back" {
    const body = "{\"content\":\"" ++ @as([20000]u8, @splat('a')) ++ "\"}";
    const c = ledger.ram.getPtrConst(.requests);
    const held0 = c.get();
    const taken0 = c.taken.load(.monotonic);
    try expectConnection(.{}, std.fmt.comptimePrint("POST /tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n", .{body.len}) ++ body, "");
    try std.testing.expect(c.taken.load(.monotonic) - taken0 >= body.len);
    try std.testing.expectEqual(held0, c.get());
}

test "a JSON body nested past 256 levels is a 400, not a stack overflow" {
    const open: [300]u8 = @splat('[');
    const close: [300]u8 = @splat(']');
    const deep = open ++ close;
    try expectConnection(.{}, std.fmt.comptimePrint("POST /tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n", .{deep.len}) ++ deep, "400");
    try std.testing.expect(!tooDeep("{\"a\":\"" ++ open ++ "\\\"\"}"));
    try std.testing.expect(!tooDeep(open[0..256] ++ close[0..256]));
}

test "Content-Length: overflow is 413, garbage or conflicting values are 400" {
    const get = "GET /health HTTP/1.1\r\nHost: localhost\r\n";
    try expectConnection(.{}, get ++ "Content-Length: 0\r\n\r\n", "200 OK");
    try expectConnection(.{}, get ++ "Content-Length: 18446744073709551615\r\n\r\n", "413");
    try expectConnection(.{}, get ++ "Content-Length: 99999999999999999999999\r\n\r\n", "413");
    try expectConnection(.{}, get ++ "Content-Length: abc\r\n\r\n", "400");
    try expectConnection(.{}, get ++ "Content-Length: +0\r\n\r\n", "400");
    try expectConnection(.{}, get ++ "Content-Length: 0\r\nContent-Length: 5\r\n\r\n", "400");
}

test "a request that drips in past the read deadline gets 408" {
    // Windows: the pair is loopback TCP; closing with the unread drip resets it and the 408 is lost
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const Drip = struct {
        fn run(fd: libc.fd_t) void {
            const t0 = nowMs();
            const line = "GET /health HTTP/1.1\r\nHost: localhost\r\n";
            var i: usize = 0;
            while (nowMs() - t0 < 3000) : (i += 1) { // headers never end
                writeAll(fd, line[i % line.len ..][0..1]) catch return;
                std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake) catch return;
            }
            _ = libc.shutdown(fd, libc.SHUT.WR);
        }
    };
    var previous: libc.Sigaction = undefined;
    try ignoreSigpipe(&previous);
    defer _ = libc.sigaction(.PIPE, &previous, null);
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    const drip = try std.Thread.spawn(.{}, Drip.run, .{fds[1]});
    connection(std.testing.allocator, .{ .read_timeout_ms = 200 }, fds[0]); // closes fds[0]
    var buf: [64]u8 = undefined;
    const n = libc.read(fds[1], &buf, buf.len);
    drip.join();
    try std.testing.expect(n > 0);
    try std.testing.expectStringStartsWith(buf[0..@intCast(n)], "HTTP/1.1 408");
}

test "a body cut before Content-Length gets 400, a chunked one 411" {
    var previous: libc.Sigaction = undefined;
    try ignoreSigpipe(&previous);
    defer _ = libc.sigaction(.PIPE, &previous, null);
    for ([_][2][]const u8{
        .{ "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Length: 40\r\n\r\n{\"content\":\"ab", "400" },
        .{ "GET /health HTTP/1.1\r\nHost: localhost\r\n", "400" }, // headers never end
        .{ "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"a\":\r\n0\r\n\r\n", "411" },
        .{ "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", "200" },
    }) |c| {
        var fds: [2]libc.fd_t = undefined;
        try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
        defer _ = libc.close(fds[1]);
        try writeAll(fds[1], c[0]);
        _ = libc.shutdown(fds[1], libc.SHUT.WR); // the client sends nothing more
        connection(std.testing.allocator, .{}, fds[0]); // closes fds[0]
        var buf: [256]u8 = undefined;
        const n = libc.read(fds[1], &buf, buf.len);
        try std.testing.expect(n > 0);
        try std.testing.expectStringStartsWith(buf["HTTP/1.1 ".len..@intCast(n)], c[1]);
    }
}

test "a chat request queued past queue_timeout gets 503/529 with Retry-After" {
    try std.testing.expect(model_lock.tryLock()); // a long generation holds the model
    defer model_lock.unlock(std.testing.io);
    const cfg: ServerConfig = .{ .io = std.testing.io, .queue_timeout_ms = 100 };
    const body = "\r\nContent-Length: 2\r\n\r\n{}";
    for ([_][2][]const u8{
        .{ "POST /v1/messages HTTP/1.1\r\nHost: localhost" ++ body, "529" },
        .{ "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost" ++ body, "503" },
        .{ "POST /zinc/conversations/c1/messages HTTP/1.1\r\nHost: localhost" ++ body, "503" },
    }) |c| {
        var fds: [2]libc.fd_t = undefined;
        try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
        defer _ = libc.close(fds[1]);
        try writeAll(fds[1], c[0]);
        connection(std.testing.allocator, cfg, fds[0]); // closes fds[0]
        var buf: [512]u8 = undefined;
        const n = libc.read(fds[1], &buf, buf.len);
        try std.testing.expect(n > 0);
        try std.testing.expectStringStartsWith(buf[0..@intCast(n)], "HTTP/1.1 ");
        try std.testing.expectStringStartsWith(buf["HTTP/1.1 ".len..@intCast(n)], c[1]);
        try std.testing.expect(std.mem.indexOf(u8, buf[0..@intCast(n)], "Retry-After: 10\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, buf[0..@intCast(n)], "overloaded") != null);
    }
    { // Ctrl+C while queued: 503 at once
        var fds: [2]libc.fd_t = undefined;
        try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
        defer _ = libc.close(fds[1]);
        try writeAll(fds[1], "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost" ++ body);
        const later = try std.Thread.spawn(.{}, struct {
            fn f() void {
                std.Io.sleep(std.testing.io, .fromMilliseconds(100), .awake) catch {};
                shutdown.request();
            }
        }.f, .{});
        defer later.join();
        defer shutdown.reset();
        const t0 = nowMs();
        connection(std.testing.allocator, .{ .io = std.testing.io, .queue_timeout_ms = 60_000 }, fds[0]);
        try std.testing.expect(nowMs() - t0 < 5_000);
        var buf: [512]u8 = undefined;
        const n = libc.read(fds[1], &buf, buf.len);
        try std.testing.expect(n > 0);
        try std.testing.expectStringStartsWith(buf[0..@intCast(n)], "HTTP/1.1 503");
        try std.testing.expect(std.mem.indexOf(u8, buf[0..@intCast(n)], "shutting down") != null);
    }
    // a queued client that hangs up is dropped without waiting out the timeout
    // (Windows: the pair is loopback TCP, where a close is a FIN like a half-close: no hangup)
    if (@import("builtin").os.tag == .windows) return;
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    try writeAll(fds[1], "POST /v1/messages HTTP/1.1\r\nHost: localhost" ++ body);
    _ = libc.close(fds[1]);
    const t0 = nowMs();
    connection(std.testing.allocator, .{ .io = std.testing.io, .queue_timeout_ms = 60_000 }, fds[0]);
    try std.testing.expect(nowMs() - t0 < 30_000);
}

test "connections past max_connections get 503, not a thread" {
    open_connections.store(max_connections, .monotonic);
    defer open_connections.store(0, .monotonic);
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    dispatch(std.testing.allocator, .{}, fds[0]); // closes fds[0]
    var buf: [64]u8 = undefined;
    const n = libc.read(fds[1], &buf, buf.len);
    try std.testing.expect(n > 0);
    try std.testing.expectStringStartsWith(buf[0..@intCast(n)], "HTTP/1.1 503");
    try std.testing.expectEqual(max_connections, open_connections.load(.monotonic));

    // under the cap: a thread answers and frees its slot
    open_connections.store(0, .monotonic);
    var fds2: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds2));
    defer _ = libc.close(fds2[1]);
    try writeAll(fds2[1], "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    dispatch(std.testing.allocator, .{}, fds2[0]);
    var reply: [16]u8 = undefined;
    while (true) { // until the thread closes the socket
        const m = libc.read(fds2[1], &reply, reply.len);
        if (m <= 0) break;
    }
    while (open_connections.load(.acquire) != 0) std.Thread.yield() catch {};
}

test "idle remote connections leave loopback 16 slots (its /health still answers)" {
    open_connections.store(max_connections - 16, .monotonic);
    defer open_connections.store(0, .monotonic);
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    dispatch(std.testing.allocator, .{ .test_peer = .other }, fds[0]); // closes fds[0]
    var buf: [64]u8 = undefined;
    const n = libc.read(fds[1], &buf, buf.len);
    try std.testing.expect(n > 0);
    try std.testing.expectStringStartsWith(buf[0..@intCast(n)], "HTTP/1.1 503");
    // loopback gets a thread
    var fds2: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds2));
    defer _ = libc.close(fds2[1]);
    try writeAll(fds2[1], "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    dispatch(std.testing.allocator, .{}, fds2[0]);
    var reply: [16]u8 = undefined;
    const m = libc.read(fds2[1], &reply, reply.len);
    try std.testing.expect(m > 0);
    try std.testing.expectStringStartsWith(reply[0..@intCast(m)], "HTTP/1.1 200");
    while (libc.read(fds2[1], &reply, reply.len) > 0) {}
    while (open_connections.load(.acquire) != max_connections - 16) std.Thread.yield() catch {};
}

fn fixtureTokenizer(alloc: std.mem.Allocator) !bpe.Tokenizer {
    return bpe.Tokenizer.loadHuggingFaceJson(alloc,
        \\{"added_tokens":[{"id":4,"content":"<|im_end|>","special":true}],
        \\ "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"hi":3},"merges":[]}}
    );
}

test "a client that leaves mid-stream ends generation and frees the model" {
    var previous: libc.Sigaction = undefined;
    try ignoreSigpipe(&previous);
    defer _ = libc.sigaction(.PIPE, &previous, null);
    const alloc = std.testing.allocator;
    var tok = try fixtureTokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    const cfg: ServerConfig = .{ .io = std.testing.io, .loaded_model = &session, .tokenizer = &tok, .max_tokens = 4000, .default_sample = .{ .temperature = 0, .given = 1 } };
    const Peer = struct { // reads `limit` bytes of the reply, then hangs up
        fn run(fd: libc.fd_t, limit: usize) void {
            var buf: [256]u8 = undefined;
            var got: usize = 0;
            while (got < limit) {
                const n = libc.read(fd, &buf, buf.len);
                if (n <= 0) break;
                got += @intCast(n);
            }
            _ = libc.close(fd);
        }
    };
    const msgs = "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]";
    for ([_][]const u8{
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"stream\":true," ++ msgs ++ "}",
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n{\"stream\":true," ++ msgs ++ "}",
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n\r\n{\"stream\":true,\"input\":\"abc\"}",
    }) |req| {
        var produced: [2]u64 = undefined; // whole reply, then cut short
        for ([_]usize{ std.math.maxInt(usize), 1500 }, &produced) |limit, *p| {
            var fds: [2]libc.fd_t = undefined;
            try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
            // a small send buffer: the reply cannot run ahead of the peer
            var small: c_int = 1;
            _ = libc.setsockopt(fds[0], libc.SOL.SOCKET, libc.SO.SNDBUF, &small, @sizeOf(c_int));
            // Windows: the pair is loopback TCP, whose autotuned receive window holds the whole reply
            if (@import("builtin").os.tag == .windows) _ = libc.setsockopt(fds[1], libc.SOL.SOCKET, libc.SO.RCVBUF, &small, @sizeOf(c_int));
            try writeAll(fds[1], req);
            _ = libc.shutdown(fds[1], libc.SHUT.WR);
            const peer = try std.Thread.spawn(.{}, Peer.run, .{ fds[1], limit });
            const before = session.tokens_generated;
            connection(alloc, cfg, fds[0]); // closes fds[0]
            peer.join();
            p.* = session.tokens_generated - before;
            try std.testing.expect(model_lock.tryLock()); // released
            model_lock.unlock(std.testing.io);
        }
        try std.testing.expect(produced[1] > 0 and produced[1] < produced[0]);
    }
    // and the next client is answered
    try expectConnection(cfg, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", "200 OK");
}

test "a reply without a seed does not depend on earlier requests' sampling" {
    const alloc = std.testing.allocator;
    var tok = try fixtureTokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    const Fixed = struct {
        var seed: u64 = 1;
        fn f(_: ?std.Io) u64 {
            return seed;
        }
    };
    const cfg: ServerConfig = .{ .loaded_model = &session, .tokenizer = &tok, .fresh_seed = Fixed.f };
    const req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"temperature\":1.5,\"max_tokens\":24,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}";
    // the tokens sampled (history: the prompt, then all but the last reply token)
    var replies: [3][]u32 = undefined;
    for (&replies, [_]u64{ 1, 0xdead, 1 }, [_]u64{ 7, 7, 99 }) |*out, before, fresh| {
        session.prng = .init(before); // what other clients' requests left behind
        Fixed.seed = fresh;
        const r = try handleRequest(alloc, cfg, req);
        alloc.free(r.body);
        try std.testing.expectEqualStrings("200 OK", r.status);
        out.* = try alloc.dupe(u32, session.history.items);
    }
    defer for (replies) |r| alloc.free(r);
    try std.testing.expectEqualSlices(u32, replies[0], replies[1]);
    try std.testing.expect(!std.mem.eql(u32, replies[0], replies[2])); // the seed matters
    // a request's `seed` decides it
    const seeded = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"seed\":99,\"temperature\":1.5,\"max_tokens\":24,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}";
    Fixed.seed = 1;
    const r = try handleRequest(alloc, cfg, seeded);
    alloc.free(r.body);
    try std.testing.expectEqualSlices(u32, replies[2], session.history.items);
}

test "malformed UTF-8 in a request body is 400, never a panic" {
    const alloc = std.testing.allocator;
    var tok = try fixtureTokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    const bad = [_][]const u8{ "\xff", "a\xc3", "\xc0\x80", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\x80", "\\ud800", "\\udc00", "\\ud800x" };
    const heads = [_][]const u8{
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{",
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n{",
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n\r\n{",
    };
    for ([_]bool{ false, true }) |ascii_only| {
        const cfg: ServerConfig = .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = 2, .chat = .{ .ascii_only = ascii_only } };
        for (heads, 0..) |head, api| for (bad) |b| for ([_][]const u8{ "", "\"stream\":true," }) |stream| {
            const body = if (api == 2)
                try std.mem.concat(alloc, u8, &.{ head, stream, "\"input\":\"x", b, "\"}" })
            else
                try std.mem.concat(alloc, u8, &.{ head, stream, "\"messages\":[{\"role\":\"user\",\"content\":\"x", b, "\"}]}" });
            defer alloc.free(body);
            try expectSocketResponse(alloc, cfg, body, "400 Bad Request", "invalid_request_error");
        };
    }
}

test "a character split across tokens streams whole; a reply cut inside one stays valid UTF-8" {
    const alloc = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    var ids = [_]u32{ 11, 22, 33, 44, 55 };
    const gen = try session.generate(alloc, &ids, 4, null, .{}); // greedy: the same each time
    defer alloc.free(gen);
    // the four reply tokens are the four bytes of one emoji
    const vocab = try alloc.alloc([]const u8, model.cfg.vocab_size);
    defer alloc.free(vocab);
    @memset(vocab, "Z");
    const emoji = "🙂";
    for (gen, 0..) |id, i| {
        try std.testing.expectEqualStrings("Z", vocab[id]); // distinct ids
        vocab[id] = emoji[i..][0..1];
    }
    var tok = try bpe.Tokenizer.init(alloc, vocab, &.{}, &.{});
    defer tok.deinit();
    const Run = struct {
        fn responses(fd: libc.fd_t, a: std.mem.Allocator, lm: *engine.Session, t: *const bpe.Tokenizer, p: Prompt, gp: ReqGenParams) !void {
            return streamLiveResponses(fd, a, lm, t, p, gp, &.{});
        }
    };
    inline for (.{ streamLiveOpenAi, streamLiveAnthropic, Run.responses }) |stream| {
        for ([_]usize{ 4, 2 }) |max| {
            var fds: [2]libc.fd_t = undefined;
            try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
            defer _ = libc.close(fds[1]);
            try stream(fds[0], alloc, &session, &tok, .{ .ids = &ids, .thinking = false }, .{ .max_tokens = max, .sample = .{} });
            _ = libc.close(fds[0]);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(alloc);
            var buf: [4096]u8 = undefined;
            while (true) {
                const n = libc.read(fds[1], &buf, buf.len);
                if (n <= 0) break;
                try out.appendSlice(alloc, buf[0..@intCast(n)]);
            }
            try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));
            var events = std.mem.splitSequence(u8, out.items, "\n\n");
            var whole = false;
            while (events.next()) |ev| {
                if (std.mem.indexOf(u8, ev, emoji) != null) whole = true;
                if (std.mem.indexOf(u8, ev, "data: ")) |d| if (!std.mem.eql(u8, ev[d + 6 ..], "[DONE]")) {
                    try std.testing.expect(std.json.validate(alloc, ev[d + 6 ..]) catch false);
                };
            }
            // whole in one event; cut after two bytes, the partial character becomes U+FFFD
            if (max == 4) try std.testing.expect(whole) else try std.testing.expect(std.mem.indexOf(u8, out.items, "\\ufffd") != null or std.mem.indexOf(u8, out.items, "\u{fffd}") != null);
        }
    }
}

test "sampling settings do not carry over between requests" {
    const alloc = std.testing.allocator;
    const defaults: sampler.SampleParams = .{ .temperature = 0.7, .top_p = 0.8, .top_k = 20, .given = sampler.SampleParams.given_temperature | sampler.SampleParams.given_top_p | sampler.SampleParams.given_top_k };
    const a = parseGenParams(alloc, "{\"temperature\":0.1,\"top_p\":0.5,\"top_k\":3,\"min_p\":0.2,\"seed\":5,\"max_tokens\":9}", 256, defaults);
    try std.testing.expectEqual(@as(?u64, 5), a.seed);
    try std.testing.expectEqual(@as(u32, 3), a.sample.top_k);
    const b = parseGenParams(alloc, "{}", 256, defaults);
    try std.testing.expectEqual(@as(f32, 0.7), b.sample.temperature);
    try std.testing.expectEqual(@as(f32, 0.8), b.sample.top_p);
    try std.testing.expectEqual(@as(u32, 20), b.sample.top_k);
    try std.testing.expectEqual(@as(u32, 0), b.sample.given);
    try std.testing.expectEqual(@as(?u64, null), b.seed);
    try std.testing.expectEqual(@as(usize, 256), b.max_tokens);
    try std.testing.expectEqual(@as(usize, 0), b.stops.len);
    // no silent 16K cap; null means unset, not 0 (greedy) or a hidden fallback
    const c = parseGenParams(alloc, "{\"max_tokens\":null,\"max_completion_tokens\":32000,\"temperature\":null,\"top_p\":null}", 256, defaults);
    try std.testing.expectEqual(@as(usize, 32000), c.max_tokens);
    try std.testing.expectEqual(@as(f32, 0.7), c.sample.temperature);
    try std.testing.expectEqual(@as(u32, 0), c.sample.given);
    // /v1 rule through the real call site (applySample): any sampling field sent
    // -> no injected penalties/mode defaults; none sent -> default_sample over modes
    const d0 = parseGenParams(alloc, "{\"temperature\":0.3}", 256, defaults);
    const d = applySample(d0.sample, defaults, true, false, turn_mode.features(.{ .mode = .api }));
    try std.testing.expectEqual(@as(f32, 0.3), d.temperature);
    try std.testing.expectEqual(@as(f32, 1.0), d.top_p); // neutral base, not injected 0.95
    try std.testing.expectEqual(@as(f32, 0), d.presence_penalty);
    const e0 = parseGenParams(alloc, "{}", 256, defaults);
    const e = applySample(e0.sample, defaults, true, false, turn_mode.features(.{ .mode = .api }));
    try std.testing.expectEqual(@as(f32, 0.7), e.temperature); // default_sample wins
    try std.testing.expectEqual(@as(f32, 1.5), e.presence_penalty); // mode default
    // harness turn through the same call site: unset fields fill from generation_config
    // over the mode defaults, presence 0 with tools — even though the client sent a field
    const h0 = parseGenParams(alloc, "{\"temperature\":0.3}", 256, defaults);
    const h = applySample(h0.sample, defaults, false, true, turn_mode.features(.{ .mode = .harness }));
    try std.testing.expectEqual(@as(f32, 0.3), h.temperature);
    try std.testing.expectEqual(@as(f32, 0), h.presence_penalty);
    try std.testing.expectEqual(@as(u32, 20), h.top_k);
}

test "--api-key: a remote peer needs the key as Bearer or x-api-key, on every route" {
    const alloc = std.testing.allocator;
    const cfg: ServerConfig = .{ .api_key = "s3cret", .test_peer = .other };
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n", "401 Unauthorized" },
        .{ "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer s3cret\r\n\r\n", "200 OK" },
        .{ "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nauthorization: bearer s3cret\r\n\r\n", "200 OK" },
        .{ "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: s3cret\r\n\r\n", "200 OK" },
        .{ "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: s3cre\r\n\r\n", "401 Unauthorized" },
        .{ "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: s3cret\r\n\r\n", "401 Unauthorized" },
        .{ "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer s3cretX\r\n\r\n", "401 Unauthorized" },
        .{ "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n{}", "401 Unauthorized" },
        .{ "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", "401 Unauthorized" },
        .{ "GET /health HTTP/1.1\r\nHost: 10.0.0.2\r\nx-api-key: s3cret\r\n\r\n", "200 OK" },
    };
    for (cases) |c| {
        const r = try handleRequest(alloc, cfg, c[0]);
        defer alloc.free(r.body);
        try std.testing.expectEqualStrings(c[1], r.status);
    }
    // loopback and Tailscale need no key; a remote peer with no key set is refused
    for ([_]ServerConfig{ .{ .api_key = "s3cret" }, .{ .api_key = "s3cret", .test_peer = .tailscale }, .{ .test_peer = .other } }, [_][]const u8{ "200 OK", "200 OK", "403 Forbidden" }) |c, want| {
        const r = try handleRequest(alloc, c, cases[0][0]);
        defer alloc.free(r.body);
        try std.testing.expectEqualStrings(want, r.status);
    }
    // a streaming request is refused before it reaches the model
    try expectSocketResponse(alloc, cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"stream\":true}", "401", "authentication_error");
}

test "GET / serves the web UI" {
    const alloc = std.testing.allocator;
    const r = try handleRequest(alloc, .{}, "GET / HTTP/1.1\r\nHost: localhost:8080\r\n\r\n");
    defer alloc.free(r.body);
    try std.testing.expectEqualStrings("200 OK", r.status);
    try std.testing.expect(std.mem.startsWith(u8, r.content_type, "text/html"));
    try std.testing.expect(std.mem.indexOf(u8, r.body, "/v1/chat/completions") != null);
}

fn expectSocketResponse(alloc: std.mem.Allocator, cfg: ServerConfig, req: []const u8, status: []const u8, body_fragment: []const u8) !void {
    return expectSocketResponseWithout(alloc, cfg, req, status, body_fragment, null);
}

fn expectSocketResponseWithout(alloc: std.mem.Allocator, cfg: ServerConfig, req: []const u8, status: []const u8, body_fragment: []const u8, absent: ?[]const u8) !void {
    const response = try socketResponse(alloc, cfg, req);
    defer alloc.free(response);
    try std.testing.expectStringStartsWith(response, "HTTP/1.1 ");
    try std.testing.expectStringStartsWith(response["HTTP/1.1 ".len..], status);
    try std.testing.expect(std.mem.indexOf(u8, response, body_fragment) != null);
    if (absent) |fragment| try std.testing.expect(std.mem.indexOf(u8, response, fragment) == null);
}

fn socketResponse(alloc: std.mem.Allocator, cfg: ServerConfig, req: []const u8) ![]u8 {
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    // read while the server writes: a reply larger than the socket buffer (~208 KB) used to
    // block serveRequest forever, since nothing read until it returned (gates hung 12-12)
    const Drain = struct {
        fd: libc.fd_t,
        out: std.ArrayList(u8) = .empty,
        failed: bool = false,
        fn run(d: *@This()) void {
            var buf: [4096]u8 = undefined;
            while (true) {
                const n = libc.read(d.fd, &buf, buf.len);
                if (n == 0) return;
                if (n < 0) {
                    d.failed = true;
                    return;
                }
                d.out.appendSlice(std.heap.page_allocator, buf[0..@intCast(n)]) catch {
                    d.failed = true;
                    return;
                };
            }
        }
    };
    var d: Drain = .{ .fd = fds[1] };
    defer d.out.deinit(std.heap.page_allocator);
    const th = try std.Thread.spawn(.{}, Drain.run, .{&d});
    serveRequest(alloc, cfg, req, fds[0]);
    _ = libc.close(fds[0]);
    th.join();
    if (d.failed) return error.SocketReadFailed;
    return alloc.dupe(u8, d.out.items);
}

/// The slot the last request ran on (`active` is null again once it has finished).
fn lastSlot(sl: anytype) usize {
    for (sl.stats, 0..) |st, i| if (st.used == sl.clock) return i;
    unreachable;
}

test "two clients taking turns each keep their own session, as /health shows" {
    const alloc = std.testing.allocator;
    var tok = try fixtureTokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var sl = try Slots.init(alloc, &model, .{}, 3, std.math.maxInt(usize));
    defer sl.deinit();
    const cfg: ServerConfig = .{ .slots = &sl, .tokenizer = &tok, .max_tokens = 2 };
    const head = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n{\"messages\":[";
    const turns = [_][]const u8{
        "{\"role\":\"user\",\"content\":\"abc\"}]}",
        "{\"role\":\"user\",\"content\":\"hi hi\"}]}",
        "{\"role\":\"user\",\"content\":\"abc\"},{\"role\":\"assistant\",\"content\":\"a\"},{\"role\":\"user\",\"content\":\"b\"}]}",
        "{\"role\":\"user\",\"content\":\"hi hi\"},{\"role\":\"assistant\",\"content\":\"c\"},{\"role\":\"user\",\"content\":\"a\"}]}",
    };
    for (turns, 0..) |t, i| {
        const req = try std.mem.concat(alloc, u8, &.{ head, t });
        defer alloc.free(req);
        const r = try handleRequest(alloc, cfg, req);
        defer alloc.free(r.body);
        try std.testing.expectEqualStrings("200 OK", r.status);
        // the second turn of each conversation starts from its first turn's prompt
        if (i >= 2) try std.testing.expect(sl.sessions[lastSlot(&sl)].?.reused_tokens > 0);
    }
    try std.testing.expectEqual(@as(u64, 0), sl.evictions);
    const h = try handleRequest(alloc, cfg, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(h.body);
    try std.testing.expect(std.mem.indexOf(u8, h.body, "\"slot\":1,\"live\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, h.body, "\"slot\":2,\"live\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, h.body, "\"prefix_reuses\":2,") != null);
    (try std.json.parseFromSlice(std.json.Value, alloc, h.body, .{})).deinit();
}

test "streamed turns of one conversation come back to its slot" {
    const alloc = std.testing.allocator;
    var tok = try fixtureTokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var sl = try Slots.init(alloc, &model, .{}, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const cfg: ServerConfig = .{ .slots = &sl, .tokenizer = &tok, .max_tokens = 2 };
    const head = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n{\"stream\":true,\"messages\":[";
    const turns = [_][]const u8{
        "{\"role\":\"user\",\"content\":\"abc\"}]}",
        "{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"role\":\"user\",\"content\":\"abc\"},{\"role\":\"assistant\",\"content\":\"a\"},{\"role\":\"user\",\"content\":\"b\"}]}",
    };
    for (turns) |t| {
        const req = try std.mem.concat(alloc, u8, &.{ head, t });
        defer alloc.free(req);
        try expectSocketResponse(alloc, cfg, req, "200 OK", "event: message_stop");
    }
    const i = lastSlot(&sl);
    try std.testing.expect(sl.sessions[i].?.reused_tokens > 0);
    try std.testing.expectEqual(@as(u64, 2), sl.stats[i].requests);
    try std.testing.expectEqual(@as(u64, 0), sl.evictions);
}

test "Ctrl+C mid-stream: each API's stream gets its normal end" {
    var previous: libc.Sigaction = undefined;
    try ignoreSigpipe(&previous);
    defer _ = libc.sigaction(.PIPE, &previous, null);
    const alloc = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    const vocab = try alloc.alloc([]const u8, model.cfg.vocab_size);
    defer alloc.free(vocab);
    @memset(vocab, "Z");
    var tok = try bpe.Tokenizer.init(alloc, vocab, &.{}, &.{});
    defer tok.deinit();
    const Peer = struct { // asks for the stop at the first token, then reads to the end
        fn run(fd: libc.fd_t, got: *std.ArrayList(u8)) void {
            var buf: [4096]u8 = undefined;
            while (true) {
                const n = libc.read(fd, &buf, buf.len);
                if (n <= 0) return;
                got.appendSlice(std.testing.allocator, buf[0..@intCast(n)]) catch return;
                if (std.mem.indexOfScalar(u8, buf[0..@intCast(n)], 'Z') != null) shutdown.request();
            }
        }
    };
    var ids = [_]u32{ 11, 22, 33, 44, 55 };
    const gp: ReqGenParams = .{ .max_tokens = 4000, .sample = .{} };
    const ends = [_][]const u8{ "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n", "\"status\":\"completed\"" };
    inline for (.{ streamLiveAnthropic, streamLiveResponsesNoNs }, ends) |stream, end| {
        defer shutdown.reset();
        var fds: [2]libc.fd_t = undefined;
        try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(alloc);
        const peer = try std.Thread.spawn(.{}, Peer.run, .{ fds[1], &got });
        const before = session.tokens_generated;
        const result = stream(fds[0], alloc, &session, &tok, .{ .ids = &ids, .thinking = false }, gp);
        _ = libc.close(fds[0]);
        peer.join();
        _ = libc.close(fds[1]);
        try result;
        try std.testing.expect(session.tokens_generated - before < gp.max_tokens);
        try std.testing.expect(std.mem.indexOf(u8, got.items, end) != null);
    }
}

test "one live OpenAI stream carries one id, timings and usage chunks too" {
    const alloc = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    const vocab = try alloc.alloc([]const u8, model.cfg.vocab_size);
    defer alloc.free(vocab);
    @memset(vocab, "Z");
    var tok = try bpe.Tokenizer.init(alloc, vocab, &.{}, &.{});
    defer tok.deinit();
    var outs: [2][]u8 = undefined;
    for (&outs) |*o| {
        var fds: [2]libc.fd_t = undefined;
        try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
        defer _ = libc.close(fds[1]);
        var ids = [_]u32{ 11, 22, 33, 44, 55 };
        const gp: ReqGenParams = .{ .max_tokens = 6, .sample = .{}, .include_usage = true, .timings_per_token = true };
        try streamLiveOpenAi(fds[0], alloc, &session, &tok, .{ .ids = &ids, .thinking = false }, gp);
        _ = libc.close(fds[0]);
        var got: std.ArrayList(u8) = .empty;
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = libc.read(fds[1], &buf, buf.len);
            if (n <= 0) break;
            try got.appendSlice(alloc, buf[0..@intCast(n)]);
        }
        o.* = try got.toOwnedSlice(alloc);
    }
    defer for (outs) |o| alloc.free(o);
    var first: [2][]const u8 = undefined;
    for (outs, 0..) |o, k| {
        var n: usize = 0;
        var at: usize = 0;
        while (std.mem.indexOfPos(u8, o, at, "\"id\":\"")) |i| {
            const st = i + 6;
            const end = std.mem.indexOfScalarPos(u8, o, st, '"').?;
            if (n == 0) first[k] = o[st..end] else try std.testing.expectEqualStrings(first[k], o[st..end]);
            n += 1;
            at = end;
        }
        try std.testing.expect(n >= 4); // role, deltas, finish, usage
        try std.testing.expect(std.mem.startsWith(u8, first[k], "chatcmpl-zinc-"));
    }
    try std.testing.expect(!std.mem.eql(u8, first[0], first[1]));
}

test "Anthropic live stream: usage in message_start, the matched stop_sequence at the end" {
    const alloc = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    const vocab = try alloc.alloc([]const u8, model.cfg.vocab_size);
    defer alloc.free(vocab);
    @memset(vocab, "Z");
    var tok = try bpe.Tokenizer.init(alloc, vocab, &.{}, &.{});
    defer tok.deinit();
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    var ids = [_]u32{ 11, 22, 33, 44, 55 };
    const gp: ReqGenParams = .{ .max_tokens = 8, .sample = .{}, .stops = &.{"ZZ"} };
    try streamLiveAnthropic(fds[0], alloc, &session, &tok, .{ .ids = &ids, .thinking = false }, gp);
    _ = libc.close(fds[0]);
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(alloc);
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = libc.read(fds[1], &buf, buf.len);
        if (n <= 0) break;
        try got.appendSlice(alloc, buf[0..@intCast(n)]);
    }
    try std.testing.expect(std.mem.indexOf(u8, got.items, "\"stop_sequence\":null,\"usage\":{\"input_tokens\":0,\"output_tokens\":0}") != null);
    try std.testing.expect(std.mem.indexOf(u8, got.items, "\"stop_reason\":\"stop_sequence\",\"stop_sequence\":\"ZZ\"") != null);
}

fn streamLiveResponsesNoNs(fd: libc.fd_t, alloc: std.mem.Allocator, lm: *engine.Session, tok: *const bpe.Tokenizer, prompt: Prompt, gp: ReqGenParams) !void {
    return streamLiveResponses(fd, alloc, lm, tok, prompt, gp, &.{});
}

test "live streams stop on peer close and the fixture session can generate again" {
    var previous: libc.Sigaction = undefined;
    try ignoreSigpipe(&previous);
    defer _ = libc.sigaction(.PIPE, &previous, null);

    const alloc = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();

    var ids = [_]u32{ 11, 22, 33, 44, 55 };
    const gp: ReqGenParams = .{ .max_tokens = 6, .sample = .{} };
    const expected = try session.generate(alloc, &ids, gp.max_tokens, null, gp.sample);
    defer alloc.free(expected);
    try std.testing.expectEqual(gp.max_tokens, expected.len);

    // Make the first token larger than the default socket send buffer.
    const vocab = try alloc.alloc([]const u8, model.cfg.vocab_size);
    defer alloc.free(vocab);
    @memset(vocab, "Z");
    const chunk: [512 * 1024]u8 = @splat('Z');
    vocab[expected[0]] = &chunk;
    var tok = try bpe.Tokenizer.init(alloc, vocab, &.{}, &.{});
    defer tok.deinit();

    const Peer = struct {
        fn closeOnContent(fd: libc.fd_t, saw_content: *bool) void {
            defer _ = libc.close(fd);
            var buf: [1024]u8 = undefined;
            while (true) {
                const n = libc.read(fd, &buf, buf.len);
                if (n <= 0) return;
                if (std.mem.indexOfScalar(u8, buf[0..@intCast(n)], 'Z') != null) {
                    saw_content.* = true;
                    return;
                }
            }
        }
    };

    inline for (.{ streamLiveOpenAi, streamLiveAnthropic }) |stream| {
        // Seed a prefix so the aborted request has cached state to drop.
        const seed = try session.generate(alloc, ids[0..2], 0, null, gp.sample);
        alloc.free(seed);
        const before = session.tokens_generated;
        var fds: [2]libc.fd_t = undefined;
        try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
        var saw_content = false;
        const peer = std.Thread.spawn(.{}, Peer.closeOnContent, .{ fds[1], &saw_content }) catch |err| {
            _ = libc.close(fds[0]);
            _ = libc.close(fds[1]);
            return err;
        };
        const result = stream(fds[0], alloc, &session, &tok, .{ .ids = &ids, .thinking = false }, gp);
        _ = libc.close(fds[0]);
        peer.join();

        try std.testing.expect(saw_content);
        if (@import("builtin").os.tag == .windows) {
            // loopback TCP: the close resets the pair, and the poll may see that before a write fails
            if (result) |_| return error.TestUnexpectedResult else |e| try std.testing.expect(e == error.SocketWriteFailed or e == error.ClientDisconnected);
        } else try std.testing.expectError(error.SocketWriteFailed, result);
        try std.testing.expect(session.tokens_generated - before < gp.max_tokens);
        try std.testing.expectEqual(0, session.history.items.len);
        try std.testing.expectEqual(0, session.reused_tokens);
        const actual = try session.generate(alloc, &ids, gp.max_tokens, null, gp.sample);
        defer alloc.free(actual);
        try std.testing.expectEqualSlices(u32, expected, actual);
    }
}

/// For http_sched_test.zig.
pub const testConnection = connection;
pub const testDispatch = dispatch;

test {
    _ = @import("slots.zig");
    _ = @import("scheduler.zig");
    _ = @import("http_sched_test.zig");
    _ = @import("kv_fit_sched_test.zig");
    _ = @import("prefix_http_test.zig");
    _ = @import("sys_prompt.zig");
    _ = @import("prompt_srv.zig");
    _ = @import("turn_mode.zig");
    _ = @import("turn_mode_test.zig");
    _ = @import("runtime_info.zig");
    _ = @import("warm_prompt.zig");
    _ = @import("stats.zig");
    _ = @import("ctx_limit.zig");
    _ = @import("setup_web.zig");
    _ = @import("zinc_api_test.zig");
    _ = @import("access.zig");
    _ = @import("conv_store.zig");
    _ = @import("conv_io.zig");
    _ = @import("settings_api.zig");
    _ = @import("mcp_secrets.zig");
    _ = @import("idle_api_test.zig");
    _ = @import("conv_api.zig");
    _ = @import("conv_turn.zig");
    _ = @import("draft.zig");
    _ = @import("compact.zig");
    _ = @import("compact_ledger.zig");
    _ = @import("compact_run.zig");
    _ = @import("compact_test.zig");
    _ = @import("compact_eval_test.zig");
    _ = @import("compact_sched_test.zig");
    _ = @import("../eval/compaction.zig");
    _ = @import("conv_live.zig");
    _ = @import("conv_ids.zig");
    _ = @import("conv_tools.zig");
    _ = @import("conv_tools_test.zig");
    _ = @import("conv_http_test.zig");
    _ = @import("spec_test.zig");
    _ = @import("warm_prompt_test.zig");
    _ = @import("ctl_test.zig");
    _ = @import("ctl_http_test.zig");
    _ = @import("../tok/ctl_cases.zig");
}

test "Prefilled thinking separates reasoning from answers in both JSON and SSE formats" {
    const alloc = std.testing.allocator;
    const cases = [_]struct {
        format: *const fn (std.mem.Allocator, []const u8, bool) anyerror![]u8,
        reasoning_field: []const u8,
        answer_field: []const u8,
    }{
        .{ .format = formatOpenAiResponseWithThinking, .reasoning_field = "reasoning_content", .answer_field = "content" },
        .{ .format = formatOpenAiSseWithThinking, .reasoning_field = "reasoning_content", .answer_field = "content" },
        .{ .format = formatAnthropicResponseWithThinking, .reasoning_field = "thinking", .answer_field = "text" },
        .{ .format = formatAnthropicSseWithThinking, .reasoning_field = "thinking", .answer_field = "text" },
    };
    for (cases) |case| {
        const reasoning = try std.fmt.allocPrint(alloc, "\"{s}\":\"private\"", .{case.reasoning_field});
        defer alloc.free(reasoning);
        const answer = try std.fmt.allocPrint(alloc, "\"{s}\":\"answer\"", .{case.answer_field});
        defer alloc.free(answer);

        const output = try case.format(alloc, ctl.marked("private</think>answer<|im_end|>"), true);
        defer alloc.free(output);
        try std.testing.expect(std.mem.indexOf(u8, output, reasoning) != null);
        try std.testing.expect(std.mem.indexOf(u8, output, answer) != null);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, output, "private"));

        const interrupted = try case.format(alloc, ctl.marked("private<|im_end|>ignored</think>answer"), true);
        defer alloc.free(interrupted);
        try std.testing.expect(std.mem.indexOf(u8, interrupted, reasoning) != null);
        try std.testing.expect(std.mem.indexOf(u8, interrupted, "ignored") == null);
        try std.testing.expect(std.mem.indexOf(u8, interrupted, answer) == null);

        const off = try case.format(alloc, "answer", false);
        defer alloc.free(off);
        try std.testing.expect(std.mem.indexOf(u8, off, answer) != null);
    }
}

test "chat returns structured 400 errors for invalid thinking controls" {
    const alloc = std.testing.allocator;
    const cases = [_]struct { body: []const u8, message: []const u8 }{
        .{ .body = "{\"chat_template_kwargs\":false}", .message = "chat_template_kwargs" },
        .{ .body = "{\"reasoning_effort\":\"unknown\"}", .message = "reasoning_effort" },
        .{ .body = "{\"enable_thinking\":0}", .message = "enable_thinking" },
        .{ .body = "{\"chat_template_kwargs\":{\"preserve_thinking\":\"true\"}}", .message = "preserve_thinking" },
        .{ .body = "{\"enable_thinking\":true,\"reasoning_effort\":\"off\"}", .message = "conflicting thinking settings" },
        .{ .body = "{\"enable_thinking\":false,\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}}", .message = "conflicting thinking settings" },
        .{ .body = "{\"reasoning_effort\":\"high\",\"chat_template_kwargs\":{\"reasoning_effort\":\"xhigh\"}}", .message = "conflicting thinking settings" },
    };
    for (cases) |case| {
        const req = try std.mem.concat(alloc, u8, &.{ "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n", case.body });
        defer alloc.free(req);
        const result = try handleRequest(alloc, .{}, req);
        defer alloc.free(result.body);
        try std.testing.expectEqualStrings("400 Bad Request", result.status);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, result.body, .{});
        defer parsed.deinit();
        const failure = parsed.value.object.get("error").?.object;
        try std.testing.expectEqualStrings("invalid_request_error", failure.get("type").?.string);
        try std.testing.expect(std.mem.indexOf(u8, failure.get("message").?.string, case.message) != null);
    }

    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    var tok = try fixtureTokenizer(alloc);
    defer tok.deinit();
    try expectSocketResponse(alloc, .{ .loaded_model = &session, .tokenizer = &tok }, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n" ++
        "{\"stream\":true,\"thinking\":{\"type\":\"disabled\"},\"enable_thinking\":true}", "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"conflicting thinking settings\"}}");
}

test "model placement reports expert projections and requires local authorized access" {
    const alloc = std.testing.allocator;
    const request = "GET /v1/model/placement HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const unavailable = try handleRequest(alloc, .{}, request);
    defer alloc.free(unavailable.body);
    try std.testing.expectEqualStrings("503 Service Unavailable", unavailable.status);
    const forbidden = try handleRequest(alloc, .{}, "GET /v1/model/placement HTTP/1.1\r\nHost: localhost\r\nOrigin: https://example.com\r\n\r\n");
    defer alloc.free(forbidden.body);
    try std.testing.expectEqualStrings("403 Forbidden", forbidden.status);
    const unauthorized = try handleRequest(alloc, .{ .api_key = "key", .test_peer = .other }, request);
    defer alloc.free(unauthorized.body);
    try std.testing.expectEqualStrings("401 Unauthorized", unauthorized.status);

    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var slots = try Slots.init(alloc, &model, .{}, 1, 0);
    defer slots.deinit();
    const result = try handleRequest(alloc, .{ .slots = &slots, .model_file_bytes = engine.testdata.model.len }, request);
    defer alloc.free(result.body);
    try std.testing.expectEqualStrings("200 OK", result.status);
    try std.testing.expectEqualStrings("application/json", result.content_type);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, result.body, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqual(@as(i64, engine.testdata.model.len), root.get("file_bytes").?.integer);
    const experts = root.get("experts").?.array.items;
    try std.testing.expectEqual(model.layers.len * (model.cfg.num_experts + 1), experts.len);
    const shared = experts[model.cfg.num_experts].object;
    try std.testing.expect(shared.get("shared").?.bool);
    try std.testing.expect(shared.get("expert").? == .null);
    const first = experts[0].object;
    try std.testing.expectEqual(@as(i64, 0), first.get("expert").?.integer);
    try std.testing.expectEqualStrings("cpu", first.get("placement").?.string);
    const tensors = first.get("tensors").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), tensors.len);
    var bytes: i64 = 0;
    for (tensors, [_][]const u8{ "gate", "up", "down" }) |tensor, proj| {
        try std.testing.expectEqualStrings(proj, tensor.object.get("proj").?.string);
        try std.testing.expectEqualStrings("bf16", tensor.object.get("layout").?.string);
        try std.testing.expectEqual(@as(i64, 16), tensor.object.get("bits").?.integer);
        bytes += tensor.object.get("bytes").?.integer;
    }
    try std.testing.expectEqual(bytes, first.get("bytes").?.integer);
}

test "live OpenAI and Anthropic streams start inside prefilled thinking" {
    const alloc = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    var ids = [_]u32{ 11, 22, 33, 44, 55 };
    const gen = try session.generate(alloc, &ids, 4, null, .{});
    defer alloc.free(gen);
    const vocab = try alloc.alloc([]const u8, model.cfg.vocab_size);
    defer alloc.free(vocab);
    @memset(vocab, "Z");
    for (gen, [_][]const u8{ "private", "</think>", "answer", "<|endoftext|>" }) |id, piece| {
        try std.testing.expectEqualStrings("Z", vocab[id]);
        vocab[id] = piece;
    }
    var tok = try bpe.Tokenizer.init(alloc, vocab, &.{}, &.{ .{ "</think>", gen[1] }, .{ "<|endoftext|>", gen[3] } });
    defer tok.deinit();

    for ([_]struct {
        stream: *const fn (libc.fd_t, std.mem.Allocator, *engine.Session, *const bpe.Tokenizer, Prompt, ReqGenParams) anyerror!void,
        reasoning: []const u8,
        answer: []const u8,
    }{
        .{ .stream = streamLiveOpenAi, .reasoning = "\"reasoning_content\":\"private\"", .answer = "\"content\":\"answer\"" },
        .{ .stream = streamLiveAnthropic, .reasoning = "\"thinking\":\"private\"", .answer = "\"text\":\"answer\"" },
    }) |case| {
        var fds: [2]libc.fd_t = undefined;
        try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
        defer _ = libc.close(fds[1]);
        {
            defer _ = libc.close(fds[0]);
            try case.stream(fds[0], alloc, &session, &tok, .{ .ids = &ids, .thinking = true }, .{ .max_tokens = 4, .sample = .{}, .include_usage = true });
        }
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(alloc);
        var buf: [1024]u8 = undefined;
        while (true) {
            const n = libc.read(fds[1], &buf, buf.len);
            if (n <= 0) break;
            try out.appendSlice(alloc, buf[0..@intCast(n)]);
        }
        try std.testing.expect(std.mem.indexOf(u8, out.items, case.reasoning) != null);
        try std.testing.expect(std.mem.indexOf(u8, out.items, case.answer) != null);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, out.items, "private"));
        if (case.stream == streamLiveOpenAi) {
            const head = "\"choices\":[],\"usage\":";
            const at = std.mem.indexOf(u8, out.items, head) orelse return error.MissingUsage;
            const start = std.mem.lastIndexOf(u8, out.items[0..at], "data: ").? + "data: ".len;
            const end = std.mem.indexOfScalarPos(u8, out.items, at, '\n').?;
            const chunk = try std.json.parseFromSlice(struct {
                usage: struct { prompt_tokens: usize, completion_tokens: usize, total_tokens: usize },
                decode_time_ns: u64,
            }, alloc, out.items[start..end], .{ .ignore_unknown_fields = true });
            defer chunk.deinit();
            try std.testing.expectEqual(ids.len, chunk.value.usage.prompt_tokens);
            try std.testing.expectEqual(gen.len, chunk.value.usage.completion_tokens);
            try std.testing.expectEqual(ids.len + gen.len, chunk.value.usage.total_tokens);
            try std.testing.expect(chunk.value.decode_time_ns > 0);
            try std.testing.expectEqualStrings("\n\ndata: [DONE]\n\n", out.items[end..]);
        }
    }
}

test "external UI serves assets and SPA fallback without exposing paths or bypassing API auth" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: symlinks need privilege
    const io = std.testing.io;
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "ui", .default_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "outside.js", .data = "private" });
    var root = try tmp.dir.openDir(io, "ui", .{});
    defer root.close(io);
    try root.writeFile(io, .{
        .sub_path = "index.html",
        .data = "<head></head><script>base: new URL('.', location).pathname.slice(0, -1); import(\"./_app/start.js\")</script>",
    });
    try root.writeFile(io, .{ .sub_path = "app.js", .data = "console.log(1);" });

    const cfg: ServerConfig = .{ .io = io, .ui_dir = root, .api_key = "test-key" };
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "GET /chat/saved?x=1", "200", "import(\"/_app/start.js\")" },
        .{ "GET /chat/saved/", "200", "<base href=\"/\">" },
        .{ "GET /app.js?v=1", "200", "Content-Type: text/javascript" },
        .{ "GET /%61pp.js", "200", "console.log(1);" },
        .{ "HEAD /app.js", "200", "Content-Length: 15\r\n" },
        .{ "GET /", "200", "Cross-Origin-Embedder-Policy: require-corp" },
        .{ "GET /", "200", "Content-Security-Policy: default-src 'self'" },
        .{ "GET /", "200", "img-src 'self' data: blob:" },
        .{ "GET /missing.js", "404", "" },
        .{ "GET /../outside.js", "400", "" },
        .{ "GET /%2e%2e/outside.js", "400", "" },
        .{ "GET /%2e%2e%2foutside.js", "400", "" },
        .{ "GET /%252e%252e/outside.js", "400", "" },
        .{ "GET /..%5coutside.js", "400", "" },
        .{ "GET /app.js%00", "400", "" },
        .{ "GET //outside.js", "400", "" },
        .{ "GET /%+1.js", "400", "" },
        .{ "GET /%76%31/models", "404", "" },
    };
    for (cases) |case| {
        const req = try std.fmt.allocPrint(alloc, "{s} HTTP/1.1\r\nHost: localhost\r\n\r\n", .{case[0]});
        defer alloc.free(req);
        try expectSocketResponse(alloc, cfg, req, case[1], case[2]);
    }
    try expectSocketResponse(alloc, cfg, "GET /app.js HTTP/1.1\r\nHost: localhost\r\nOrigin: https://example.com\r\n\r\n", "403", "forbidden");
    // a remote peer needs the key for the API and the UI alike
    var remote = cfg;
    remote.test_peer = .other;
    for ([_][]const u8{ "/props?model=x", "/slots", "/v1/streams/lookup", "/app.js", "/" }) |path| {
        const req = try std.fmt.allocPrint(alloc, "GET {s} HTTP/1.1\r\nHost: 10.1.2.3\r\n\r\n", .{path});
        defer alloc.free(req);
        try expectSocketResponse(alloc, remote, req, "401", "authentication_error");
    }
    try expectSocketResponse(alloc, remote, "GET /app.js HTTP/1.1\r\nHost: 10.1.2.3\r\nAuthorization: Bearer test-key\r\n\r\n", "200", "console.log(1);");

    try std.testing.expectEqual(0, libc.symlinkat("../outside.js", root.handle, "link.js"));
    try std.testing.expectEqual(0, libc.symlinkat("..", root.handle, "parent"));
    try expectSocketResponse(alloc, cfg, "GET /link.js HTTP/1.1\r\nHost: localhost\r\n\r\n", "404", "");
    try expectSocketResponse(alloc, cfg, "GET /parent/outside.js HTTP/1.1\r\nHost: localhost\r\n\r\n", "404", "");
}

test "external UI sends an asset larger than the socket and file buffers" {
    const io = std.testing.io;
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data = try alloc.alloc(u8, 384 * 1024);
    defer alloc.free(data);
    for (data, 0..) |*byte, i| byte.* = @truncate(i % 251);
    try tmp.dir.writeFile(io, .{ .sub_path = "large.wasm", .data = data });

    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    const thread = try std.Thread.spawn(.{}, struct {
        fn send(dir: std.Io.Dir, fd: libc.fd_t) void {
            defer _ = libc.close(fd);
            serveRequest(std.heap.page_allocator, .{ .io = std.testing.io, .ui_dir = dir }, "GET /large.wasm HTTP/1.1\r\nHost: localhost\r\n\r\n", fd);
        }
    }.send, .{ tmp.dir, fds[0] });
    defer thread.join();

    var response: std.ArrayList(u8) = .empty;
    defer response.deinit(alloc);
    var chunk: [8192]u8 = undefined;
    while (true) {
        const n = libc.read(fds[1], &chunk, chunk.len);
        if (n == 0) break;
        if (n < 0) return error.SocketReadFailed;
        try response.appendSlice(alloc, chunk[0..@intCast(n)]);
    }
    const boundary = std.mem.indexOf(u8, response.items, "\r\n\r\n") orelse return error.MissingHeaders;
    try std.testing.expect(std.mem.indexOf(u8, response.items[0..boundary], "Content-Type: application/wasm") != null);
    try std.testing.expectEqualSlices(u8, data, response.items[boundary + 4 ..]);
}

test "embedded UI: gzip when accepted, inflated otherwise, SPA fallback, caching, --ui override" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cfg: ServerConfig = .{ .io = io, .ui_bundle = &ui_embed.test_bundle, .api_key = "k" };
    const js = @embedFile("../testdata/ui/_app/immutable/app.abc123.js");
    const app = ui_embed.test_bundle.get("_app/immutable/app.abc123.js").?;
    const get = "GET /_app/immutable/app.abc123.js HTTP/1.1\r\nHost: localhost\r\n";

    const gz = try socketResponse(alloc, cfg, get ++ "Accept-Encoding: gzip, br\r\n\r\n");
    defer alloc.free(gz);
    const gz_body = gz[(std.mem.indexOf(u8, gz, "\r\n\r\n") orelse return error.MissingHeaders) + 4 ..];
    try std.testing.expect(std.mem.indexOf(u8, gz, "Content-Encoding: gzip\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, gz, "Vary: Accept-Encoding\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, gz, "Content-Type: text/javascript") != null);
    try std.testing.expect(std.mem.indexOf(u8, gz, "immutable") != null);
    try std.testing.expectEqualSlices(u8, app.bytes, gz_body);

    const plain = try socketResponse(alloc, cfg, get ++ "\r\n");
    defer alloc.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Content-Encoding") == null);
    try std.testing.expectStringEndsWith(plain, js);
    var len_buf: [64]u8 = undefined;
    try std.testing.expect(std.mem.indexOf(u8, plain, try std.fmt.bufPrint(&len_buf, "Content-Length: {d}\r\n", .{js.len})) != null);

    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "GET /", "200", "<base href=\"/\">" },
        .{ "GET /", "200", "Content-Security-Policy: default-src 'self'" },
        .{ "GET /", "200", "img-src 'self' data: blob:" },
        .{ "GET /chat/abc?x=1", "200", "Cache-Control: no-cache" },
        .{ "GET /licenses/llama-ui.txt", "200", "MIT License" },
        .{ "HEAD /licenses/llama-ui.txt", "200", "Content-Length: 24\r\n" },
        .{ "GET /_app/immutable/missing.js", "404", "" },
        .{ "GET /../x", "400", "" },
        .{ "GET /props", "200", "" },
    };
    for (cases) |case| {
        const req = try std.fmt.allocPrint(alloc, "{s} HTTP/1.1\r\nHost: localhost\r\n\r\n", .{case[0]});
        defer alloc.free(req);
        try expectSocketResponse(alloc, cfg, req, case[1], case[2]);
    }

    // a directory (--ui) wins over the bundle
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "index.html", .data = "<p>from disk</p>" });
    var with_dir = cfg;
    with_dir.ui_dir = tmp.dir;
    try expectSocketResponse(alloc, with_dir, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n", "200", "from disk");
    try expectSocketResponse(alloc, with_dir, "GET /licenses/llama-ui.txt HTTP/1.1\r\nHost: localhost\r\n\r\n", "404", "");
}

test "responses usage reports reasoning tokens; thinking off reports 0" {
    const alloc = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    var ids = [_]u32{ 11, 22, 33, 44, 55 };
    const gen = try session.generate(alloc, &ids, 4, null, .{});
    defer alloc.free(gen);
    const vocab = try alloc.alloc([]const u8, model.cfg.vocab_size);
    defer alloc.free(vocab);
    @memset(vocab, "Z");
    for (gen, [_][]const u8{ "private", "ENDTHINK_TOKEN", "answer", "<|endoftext|>" }) |id, piece| vocab[id] = piece;
    var tok2 = try bpe.Tokenizer.init(alloc, vocab, &.{}, &.{.{ "</think>", gen[1] }});
    defer tok2.deinit();
    // buffered: the helper counts tokens before </think>
    try std.testing.expectEqual(@as(usize, 1), reasoningTokens(&tok2, gen, true));
    try std.testing.expectEqual(@as(usize, 0), reasoningTokens(&tok2, gen, false));
    // live + buffered end to end: streamLiveResponses with thinking on
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    {
        defer _ = libc.close(fds[0]);
        try streamLiveResponses(fds[0], alloc, &session, &tok2, .{ .ids = &ids, .thinking = true }, .{ .max_tokens = 4, .sample = .{} }, &.{});
    }
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(alloc);
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = libc.read(fds[1], &buf, buf.len);
        if (n <= 0) break;
        try out.appendSlice(alloc, buf[0..@intCast(n)]);
    }
    // the final response carries usage; read its numbers directly
    const rat = std.mem.lastIndexOf(u8, out.items, "\"reasoning_tokens\":") orelse return error.NoFinal;
    const rstart = rat + "\"reasoning_tokens\":".len;
    const reasoning_tok = std.fmt.parseInt(i64, out.items[rstart..][0 .. std.mem.indexOfScalar(u8, out.items[rstart..], '}') orelse return error.NoFinal], 10) catch return error.NoFinal;
    const oat = std.mem.lastIndexOf(u8, out.items[0..rat], "\"output_tokens\":") orelse return error.NoFinal;
    const ostart = oat + "\"output_tokens\":".len;
    const output_tok = std.fmt.parseInt(i64, out.items[ostart..][0 .. std.mem.indexOfScalar(u8, out.items[ostart..], ',') orelse return error.NoFinal], 10) catch return error.NoFinal;
    try std.testing.expect(reasoning_tok > 0);
    try std.testing.expect(reasoning_tok <= output_tok);
    try std.testing.expectEqual(@as(i64, 1), reasoning_tok);
    // thinking off: 0
    var fds2: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds2));
    defer _ = libc.close(fds2[1]);
    {
        defer _ = libc.close(fds2[0]);
        try streamLiveResponses(fds2[0], alloc, &session, &tok2, .{ .ids = &ids, .thinking = false }, .{ .max_tokens = 4, .sample = .{} }, &.{});
    }
    var out2: std.ArrayList(u8) = .empty;
    defer out2.deinit(alloc);
    while (true) {
        const n = libc.read(fds2[1], &buf, buf.len);
        if (n <= 0) break;
        try out2.appendSlice(alloc, buf[0..@intCast(n)]);
    }
    try std.testing.expect(std.mem.indexOf(u8, out2.items, "\"reasoning_tokens\":0}") != null);
}

test "promptIds frees what it made when an allocation fails" {
    const hf_tok =
        \\{"added_tokens":[{"id":4,"content":"<|im_end|>","special":true}],
        \\ "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"hi":3},"merges":[]}}
    ;
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(std.testing.allocator, hf_tok);
    defer tok.deinit();
    const body =
        \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,QUJD"}},
        \\{"type":"image_url","image_url":{"url":"data:image/png;base64,REVG"}},{"type":"text","text":"abc"}]}]}
    ;
    // count the allocations, then fail each of the last few (the images' copies, the ids)
    var count: std.testing.FailingAllocator = .init(std.testing.allocator, .{});
    (try promptIds(count.allocator(), &tok, .openai, body, .{})).deinit(count.allocator());
    const n = count.alloc_index;
    for (n - @min(n, 6)..n) |i| {
        var fa: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .fail_index = i });
        if (promptIds(fa.allocator(), &tok, .openai, body, .{})) |p| p.deinit(fa.allocator()) else |_| {}
    }
}

test "prompt and grammar agree on every entry: toolsValue passes all, prompt renders all" {
    const alloc = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"name\":\"lookup\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"k\":{\"type\":\"string\"}},\"required\":[\"k\"]}},{\"type\":\"memory_20250818\",\"name\":\"memory\"},{\"type\":\"web_search_20250305\",\"name\":\"web_search\"}]}";
    const root = (try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{})).object;
    const tv = toolsValue(a, .anthropic, root).?;
    const names = blk: {
        var ns: std.ArrayList([]const u8) = .empty;
        for (tv.array.items) |t| {
            const n = t.object.get("name").?.string;
            try ns.append(a, n);
        }
        break :blk ns.items;
    };
    try std.testing.expectEqualStrings("lookup", names[0]);
    try std.testing.expectEqualStrings("memory", names[1]);
    try std.testing.expectEqual(@as(usize, 3), names.len); // web_search entry passes through too
    const p = try chat.encode(a, .anthropic, body, .{});
    const t = try p.text(a);
    try std.testing.expect(std.mem.indexOf(u8, t, "\"name\": \"lookup\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "\"name\": \"memory\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "\"name\": \"web_search\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "\"required\": [\"command\", \"path\"]") != null);
}

test "streamed requests with a forced tool are constrained too" {
    const alloc = std.testing.allocator;
    var tok = try @import("../tok/grammar_fixture.zig").tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    const cfg: ServerConfig = .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = 150 };
    const body = ",\"stream\":true,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]," ++
        "\"tools\":[{\"name\":\"read_file\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"path\":{\"enum\":[\"a\"]}},\"required\":[\"path\"]}}]}";
    try expectSocketResponse(alloc, cfg, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n{\"tool_choice\":{\"type\":\"tool\",\"name\":\"read_file\"}" ++ body, "200 OK", "\"name\":\"read_file\",\"input\":{}}");
    try expectSocketResponse(alloc, cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"tool_choice\":\"required\"" ++ body, "200 OK", "\"arguments\":\"{\\\"path\\\": \\\"a\\\"}\"");
}

test "every reply gets its own id; one stream shares it" {
    const alloc = std.testing.allocator;
    const raw = ctl.marked("hello<|im_end|>");
    const a = try formatOpenAiSse(alloc, raw);
    defer alloc.free(a);
    const b = try formatOpenAiSse(alloc, raw);
    defer alloc.free(b);
    const ida = try idOf(alloc, a);
    defer alloc.free(ida);
    const idb = try idOf(alloc, b);
    defer alloc.free(idb);
    try std.testing.expect(!std.mem.eql(u8, ida, idb));
    try std.testing.expectEqual(@as(usize, std.mem.count(u8, a, ida)), countOpenAiIds(a, ida));
    const ant1 = try formatAnthropicSse(alloc, raw);
    defer alloc.free(ant1);
    const ant2 = try formatAnthropicSse(alloc, raw);
    defer alloc.free(ant2);
    const ma = try idOf(alloc, ant1);
    defer alloc.free(ma);
    const mb = try idOf(alloc, ant2);
    defer alloc.free(mb);
    try std.testing.expect(!std.mem.eql(u8, ma, mb));
    const o1 = try formatOpenAiResponse(alloc, raw);
    defer alloc.free(o1);
    const o2 = try formatOpenAiResponse(alloc, raw);
    defer alloc.free(o2);
    const oa = try idOf(alloc, o1);
    defer alloc.free(oa);
    const ob = try idOf(alloc, o2);
    defer alloc.free(ob);
    try std.testing.expect(!std.mem.eql(u8, oa, ob));
    const an1 = try formatAnthropicResponse(alloc, raw);
    defer alloc.free(an1);
    const an2 = try formatAnthropicResponse(alloc, raw);
    defer alloc.free(an2);
    const aa = try idOf(alloc, an1);
    defer alloc.free(aa);
    const ab = try idOf(alloc, an2);
    defer alloc.free(ab);
    try std.testing.expect(!std.mem.eql(u8, aa, ab));
}

fn idOf(a: std.mem.Allocator, s: []const u8) ![]const u8 {
    const at = std.mem.indexOf(u8, s, "\"id\":\"") orelse return error.NoId;
    const start = at + "\"id\":\"".len;
    const end = std.mem.indexOfScalarPos(u8, s, start, '"') orelse return error.NoId;
    return a.dupe(u8, s[start..end]);
}

fn countOpenAiIds(s: []const u8, id: []const u8) usize {
    _ = id;
    var n: usize = 0;
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, s, i, "\"id\":\"chatcmpl-zinc-")) |at| {
        n += 1;
        i = at + 1;
    }
    return n;
}

test "model list carries created" {
    const alloc = std.testing.allocator;
    started_s.store(1700000000, .monotonic);
    defer started_s.store(0, .monotonic);
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    const r = try handleRequest(alloc, .{ .loaded_model = &session }, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(r.body);
    const v = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
    defer v.deinit();
    const item = v.value.object.get("data").?.array.items[0];
    try std.testing.expectEqual(@as(i64, 1700000000), item.object.get("created").?.integer);
    const one = try handleRequest(alloc, .{ .loaded_model = &session }, "GET /v1/models/" ++ model_id ++ " HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer alloc.free(one.body);
    const v2 = try std.json.parseFromSlice(std.json.Value, alloc, one.body, .{});
    defer v2.deinit();
    try std.testing.expectEqual(@as(i64, 1700000000), v2.value.object.get("created").?.integer);
}

test "keepalive: early headers + whitespace keep-alive, then valid JSON; fast sendHttp unchanged" {
    const alloc = std.testing.allocator;
    test_early200 = true; // ZINC_EARLY_200=1
    defer test_early200 = null;
    defer resetEarlyHeaders();
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    defer _ = libc.close(fds[0]);
    // arm early headers (200 JSON, no Content-Length), then a due keep-alive
    try maybeEarlyHeaders(fds[0], 0);
    try maybeKeepAlive(fds[0]);
    try std.testing.expect(earlyHeadersSent());
    sendHttp(fds[0], "200 OK", "application/json", "{\"x\":1}");
    var buf: [1024]u8 = undefined;
    const n: usize = @intCast(libc.read(fds[1], &buf, buf.len));
    const wire = buf[0..n];
    try std.testing.expect(std.mem.startsWith(u8, wire, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"));
    const body = wire[(std.mem.indexOf(u8, wire, "\r\n\r\n") orelse return error.MissingHeaders) + 4 ..];
    try std.testing.expect(std.mem.startsWith(u8, body, " "));
    var v = try std.json.parseFromSlice(std.json.Value, alloc, std.mem.trim(u8, body, " \r\n\t"), .{});
    defer v.deinit();
    try std.testing.expectEqual(@as(i64, 1), v.value.object.get("x").?.integer);
    // after headers, sendHttp writes the body only (no second status line)
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, wire, "HTTP/1.1"));
    // fast path: fresh state, sendHttp is byte-identical to before (status+CL+body)
    resetEarlyHeaders();
    sendHttp(fds[0], "200 OK", "application/json", "{\"y\":2}");
    const n2: usize = @intCast(libc.read(fds[1], &buf, buf.len));
    try std.testing.expectEqualSlices(u8, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 7\r\nConnection: close\r\n\r\n{\"y\":2}", buf[0..n2]);
}

test "keepalive: after early headers an error is a 200 error JSON body, no second status line" {
    const alloc = std.testing.allocator;
    test_early200 = true;
    defer test_early200 = null;
    defer resetEarlyHeaders();
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    defer _ = libc.close(fds[0]);
    try maybeEarlyHeaders(fds[0], 0);
    try std.testing.expect(earlyHeadersSent());
    reportChatFailure(fds[0], .openai, error.InvalidRequest, false, null);
    resetEarlyHeaders();
    var buf: [1024]u8 = undefined;
    const n: usize = @intCast(libc.read(fds[1], &buf, buf.len));
    const wire = buf[0..n];
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, wire, "HTTP/1.1"));
    try std.testing.expect(std.mem.startsWith(u8, wire, "HTTP/1.1 200 OK"));
    const body = wire[(std.mem.indexOf(u8, wire, "\r\n\r\n") orelse return error.MissingHeaders) + 4 ..];
    var v = try std.json.parseFromSlice(std.json.Value, alloc, std.mem.trim(u8, body, " \r\n\t"), .{});
    defer v.deinit();
    try std.testing.expect(std.mem.indexOf(u8, body, "invalid_request_error") != null);
}

test "keepalive: ZINC_EARLY_200 off (unset or 0): no early headers, no whitespace, byte-identical to main" {
    test_early200 = false; // unset and 0 both read as off (early200On)
    defer test_early200 = null;
    defer resetEarlyHeaders();
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    defer _ = libc.close(fds[0]);
    // ticks due and early headers asked for: nothing goes out, sendHttp stays main's bytes
    try maybeEarlyHeaders(fds[0], 0);
    try tickJson(fds[0]);
    try std.testing.expect(!earlyHeadersSent());
    sendHttp(fds[0], "200 OK", "application/json", "{\"x\":1}");
    var buf: [1024]u8 = undefined;
    const n: usize = @intCast(libc.read(fds[1], &buf, buf.len));
    try std.testing.expectEqualSlices(u8, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 7\r\nConnection: close\r\n\r\n{\"x\":1}", buf[0..n]);
}

/// Close fd so the other end sees a dead connection: an AF_UNIX pair's close does; Windows'
/// pair is loopback TCP, where a plain close is a FIN, as a half-close's, so it resets.
fn hangUp(fd: libc.fd_t) void {
    if (@import("builtin").os.tag == .windows) {
        const now_rst = [2]u16{ 1, 0 }; // LINGER { l_onoff, l_linger }
        _ = libc.setsockopt(fd, libc.SOL.SOCKET, libc.SO.LINGER, &now_rst, @sizeOf(@TypeOf(now_rst)));
    }
    _ = libc.close(fd);
}

test "keepalive review: a prefill chunk before admission still notices a client that left" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: the socketpair is loopback TCP, where a close is a FIN, as a half-close is
    // lane's ping hook ran before admission: the buffered hook must still check
    // the connection (main's behaviour) even though it sends no bytes pre-admission.
    defer resetEarlyHeaders();
    noteAdmitted(false);
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[0]);
    hangUp(fds[1]); // peer gone: the next chunk check must fail
    try std.testing.expectError(error.ClientDisconnected, bufferedHook(@ptrCast(&fds[0])));
}

test "keepalive review: a tool-loop step tick still notices a client that left" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: the socketpair is loopback TCP, where a close is a FIN, as a half-close is
    // Out.tick runs pre-admission on the ping path: checkConnection must not be
    // skipped just because tickJson sends nothing yet.
    defer resetEarlyHeaders();
    noteAdmitted(false);
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[0]);
    hangUp(fds[1]); // peer gone
    const Ctx = struct {
        fd: libc.fd_t,
        stream: bool = false,
        fn tick(ctx: *anyopaque) anyerror!void {
            try tickJson(@as(*const @This(), @ptrCast(@alignCast(ctx))).fd);
        }
    };
    var c: Ctx = .{ .fd = fds[0] };
    try std.testing.expectError(error.ClientDisconnected, Ctx.tick(@ptrCast(&c)));
}

test "keepalive: not admitted yet: no early 200, so a memory refusal keeps 503/529 + Retry-After" {
    // flag on, interval due, but lane.run has not seen admission (queued for memory)
    test_early200 = true;
    defer test_early200 = null;
    defer resetEarlyHeaders();
    noteAdmitted(false);
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    defer _ = libc.close(fds[0]);
    try tickJson(fds[0]); // the queued request's ping hook: only checks the connection
    try std.testing.expect(!earlyHeadersSent());
    reportChatFailure(fds[0], .anthropic, error.MemoryBusy, false, null);
    var buf: [1024]u8 = undefined;
    const got = buf[0..@intCast(libc.read(fds[1], &buf, buf.len))];
    try std.testing.expectStringStartsWith(got, "HTTP/1.1 529");
    try std.testing.expect(std.mem.indexOf(u8, got, "Retry-After: 10\r\n") != null);
}

test {
    _ = @import("agent.zig");
    _ = @import("capture.zig");
    _ = @import("harness_test.zig");
    _ = @import("agent_input.zig");
    _ = @import("agent_api.zig");
    _ = @import("tools_http.zig");
    _ = @import("agent_http_test.zig");
    _ = @import("grammar_http_test.zig");
    _ = @import("api_guard_test.zig");
    _ = @import("guard_skip_test.zig");
    _ = @import("vision_http_test.zig");
    _ = @import("http_proxy_test.zig");
}

/// accept with CLOEXEC set (accept4 is Linux-only; elsewhere accept + fcntl).
fn acceptCloexec(fd: libc.fd_t) libc.fd_t {
    if (@import("builtin").os.tag == .linux) return libc.accept4(fd, null, null, libc.SOCK.CLOEXEC);
    const c = libc.accept(fd, null, null);
    if (c >= 0) _ = libc.fcntl(c, libc.F.SETFD, @as(c_int, libc.FD_CLOEXEC));
    return c;
}

test "live emitters: tool_choice none drops the call, single_call ends at the second" {
    const alloc = std.testing.allocator;
    var tok = try @import("../tok/grammar_fixture.zig").tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(alloc, &model, null);
    defer session.deinit();
    const Run = struct {
        fn responses(fd: libc.fd_t, a: std.mem.Allocator, lm: *engine.Session, t: *const bpe.Tokenizer, p: Prompt, gp: ReqGenParams) !void {
            return streamLiveResponses(fd, a, lm, t, p, gp, &.{});
        }
    };
    const head = "{\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],";
    const tools = "\"tools\":[{\"name\":\"read_file\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"path\":{\"enum\":[\"a\"]}},\"required\":[\"path\"]}}]}";
    const forced = "\"stream\":true,\"tool_choice\":\"required\",\"max_tokens\":400," ++ tools;
    const none_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ head ++ "\"tool_choice\":\"none\",\"stream\":true,\"max_tokens\":400," ++ tools;
    const single_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ head ++ "\"parallel_tool_calls\":false,\"stream\":true,\"max_tokens\":400," ++ tools;
    const ant_single = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ head ++ "\"tool_choice\":{\"type\":\"auto\",\"disable_parallel_tool_use\":true},\"stream\":true,\"max_tokens\":400," ++ tools;
    const resp_tools = "\"tools\":[{\"type\":\"function\",\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"enum\":[\"a\"]}},\"required\":[\"path\"]}}]";
    const resp_single = "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n\r\n{\"input\":\"hi\",\"parallel_tool_calls\":false,\"stream\":true,\"max_output_tokens\":400," ++ resp_tools ++ "}";
    const Cfg = ServerConfig;
    const cfg: Cfg = .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = 400 };
    _ = Run.responses;
    { // the forced reply really carries a call on this path (control)
        const body = try socketResponse(alloc, cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ head ++ forced);
        defer alloc.free(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"tool_calls\":") != null);
    }
    { // none: no call anywhere; grammar is off for none, so the reply is plain text
        const body = try socketResponse(alloc, cfg, none_req);
        defer alloc.free(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"tool_calls\":") == null);
        // plain text to the token cap or EOS: never a tool finish
        try std.testing.expect(std.mem.indexOf(u8, body, "\"finish_reason\":\"tool_calls\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"finish_reason\":\"stop\"") != null or std.mem.indexOf(u8, body, "\"finish_reason\":\"length\"") != null);
    }
    { // each live emitter with single_call: at most one call (the grammar-forced reply
        // carries one; an unconstrained parallel call is capped/stopped at the second)
        const openai_forced_single = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ head ++ "\"stream\":true,\"tool_choice\":\"required\",\"parallel_tool_calls\":false,\"max_tokens\":400," ++ tools;
        const body = try socketResponse(alloc, cfg, openai_forced_single);
        defer alloc.free(body);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, body, "\"tool_calls\":["));
        try std.testing.expect(std.mem.indexOf(u8, body, "\"finish_reason\":\"tool_calls\"") != null);
        const plain = try socketResponse(alloc, cfg, single_req); // only a guarantee: <= 1 call
        defer alloc.free(plain);
        try std.testing.expect(std.mem.count(u8, plain, "\"tool_calls\":[") <= 1);
        const ant_forced = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ head ++ "\"stream\":true,\"tool_choice\":{\"type\":\"any\",\"disable_parallel_tool_use\":true},\"max_tokens\":400," ++ tools;
        const ant = try socketResponse(alloc, cfg, ant_forced);
        defer alloc.free(ant);
        try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, ant, "\"tool_use\"")); // the call + stop_reason
        try std.testing.expect(std.mem.indexOf(u8, ant, "\"stop_reason\":\"tool_use\"") != null);
        const ant_auto = try socketResponse(alloc, cfg, ant_single);
        defer alloc.free(ant_auto);
        try std.testing.expect(std.mem.count(u8, ant_auto, "\"tool_use\"") <= 2);
        const resp_forced = "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n\r\n{\"input\":\"hi\",\"tool_choice\":\"required\",\"parallel_tool_calls\":false,\"stream\":true,\"max_output_tokens\":400," ++ resp_tools ++ "}";
        const resp = try socketResponse(alloc, cfg, resp_forced);
        defer alloc.free(resp);
        // one event per done line (the SSE frame repeats the type name)
        try std.testing.expect(std.mem.count(u8, resp, "\"type\":\"response.function_call_arguments.done\"") <= 1);
        try std.testing.expect(std.mem.indexOf(u8, resp, "function_call") != null or std.mem.indexOf(u8, resp, "\"status\":\"completed\"") != null);
        const resp_auto = try socketResponse(alloc, cfg, resp_single);
        defer alloc.free(resp_auto);
        try std.testing.expect(std.mem.count(u8, resp_auto, "\"type\":\"response.function_call_arguments.done\"") <= 1);
    }
}

// (e-pause-3, F5) A paused Responses stream: before output it may say in_progress;
// after output started that would carry an empty output list, so it gets a comment.
test "keep-alive: Responses is in_progress before output, a comment after (F5)" {
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(0, libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[0]);
    defer _ = libc.close(fds[1]);
    const testing = std.testing;
    var started = std.atomic.Value(bool).init(false);
    var seq: usize = 0;
    const ka: KeepAlive = .{ .fd = fds[0], .api = .responses, .resp_id = 0x1234, .seq = &seq, .out_started = &started };
    // Read one frame, bounded by poll: never block forever on a length guess.
    const drain = struct {
        fn read(fd: libc.fd_t) ![]u8 {
            const buf = try testing.allocator.alloc(u8, 512);
            var got: usize = 0;
            while (!std.mem.endsWith(u8, buf[0..got], "\n\n")) {
                var pfd = [_]libc.pollfd{.{ .fd = fd, .events = libc.POLL.IN, .revents = 0 }};
                if (libc.poll(&pfd, 1, 2000) <= 0) return error.Timeout;
                const r = libc.read(fd, buf.ptr + got, buf.len - got);
                if (r <= 0) return error.Closed;
                got += @intCast(r);
            }
            return buf[0..got];
        }
    }.read;
    try keepAlive(@ptrCast(@constCast(&ka)));
    const a = try drain(fds[1]);
    defer testing.allocator.free(a.ptr[0..512]);
    try testing.expect(std.mem.indexOf(u8, a, "response.in_progress") != null);
    try testing.expect(std.mem.endsWith(u8, a, "\"output\":[]}}\n\n"));
    started.store(true, .release);
    try keepAlive(@ptrCast(@constCast(&ka)));
    const b = try drain(fds[1]);
    defer testing.allocator.free(b.ptr[0..512]);
    try testing.expectEqualStrings(": keep-alive\n\n", b);
}
