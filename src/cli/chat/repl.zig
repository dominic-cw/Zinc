//! The chat session: messages go to the engine, slash commands change settings or the
//! conversation. No terminal handling here (chat.zig and the editor do that).
const std = @import("std");
const cmds = @import("commands.zig");
const convo_zig = @import("convo.zig");
const turn = @import("turn.zig");
const sampler = @import("../../tok/sampler.zig");
const Remote = @import("remote.zig").Remote;
const info = @import("remote_info.zig");
const notify = @import("notify.zig");
const Display = @import("display.zig").Display;
const stats_line = @import("stats.zig");
const Renderer = @import("render.zig").Renderer;
const Convo = convo_zig.Convo;
const saved = @import("saved.zig");
const diag = @import("diag.zig");
const Store = @import("../../server/conv_store.zig").Store;
const think_level = @import("../../tok/think_level.zig");

pub const Info = struct {
    model: []const u8 = "",
    experts: []const u8 = "none",
    trunk: []const u8 = "CPU",
    mtp: bool = false,
};

/// What the project instructions loaded (instructions.zig): one line per file when
/// /instructions lists them; empty when none was found.
pub const InstructionsInfo = struct {
    labels: []@import("instructions.zig").Loaded = &.{},
    text: []const u8 = "",
};

/// Where replies come from: this process's engine or a running server.
pub const Backend = union(enum) {
    local: *turn.Engine,
    remote: *Remote,

    fn reply(b: Backend, convo: *const Convo, sink: turn.Sink) !turn.Reply {
        return switch (b) {
            inline else => |e| e.reply(convo, sink),
        };
    }
    fn limit(b: Backend) usize {
        return switch (b) {
            inline else => |e| e.limit(),
        };
    }
    fn vision(b: Backend) bool {
        return switch (b) {
            inline else => |e| e.hasVision(),
        };
    }
    fn fit(b: Backend) ?usize {
        return switch (b) {
            .local => |e| e.session.last_fit,
            .remote => null, // the server's message already carries its count
        };
    }
    fn last(b: Backend) turn.Stats {
        return switch (b) {
            inline else => |e| e.last,
        };
    }
    /// The settings both keep under the same names.
    fn knobs(b: Backend) Knobs {
        return switch (b) {
            inline else => |e| .{ .params = &e.params, .seed = &e.seed, .max = &e.max_tokens },
        };
    }
};

const Knobs = struct { params: *sampler.SampleParams, seed: *?u64, max: *usize };

pub const Chat = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: Backend,
    convo: Convo,
    disp: Display,
    info: Info = .{},
    /// The project instructions loaded at session start (instructions.zig); their text
    /// sits in the system prompt after Zinc's own, and /instructions lists the files.
    instructions: InstructionsInfo = .{},
    /// The user-set part of the system prompt (--system / /system); the instructions
    /// are appended to it by setSystemText, so /clear keeps both without doubling.
    system_user: []const u8 = "",
    image: ?struct { b64: []u8, mime: []const u8 } = null,
    /// notes, errors and the status line (stderr for one-shot replies)
    log: *std.Io.Writer,
    log_color: bool,
    /// no "ok" after settings (applying command-line flags)
    quiet: bool = false,
    /// a desktop notification after replies over notify.min_ns
    notify: bool = false,
    /// The conversation store (saved.zig); null: nothing is saved.
    store: ?*Store = null,
    conv_id: ?[]u8 = null,
    conv_title: []const u8 = "",
    /// What the store holds of convo.msgs (by position) and of the system prompt.
    saved: std.ArrayList(saved.Saved) = .empty,
    saved_system: ?saved.Saved = null,
    /// the last reply was cut at its budget: 'continue' carries on
    cut: bool = false,
    /// engine diagnostics from stderr (diag.zig), shown above the prompt; off until started
    diag: diag.Capture = .{},
    /// headless -p: the Headless collector textSink records refused steps into (null off -p)
    headless_refused: ?*@import("headless.zig").Headless = null,

    /// The system prompt as sent: the user's part, then the project instructions.
    pub fn setSystemText(c: *Chat, user: []const u8) !void {
        const duped = try c.gpa.dupe(u8, user);
        c.gpa.free(c.system_user);
        c.system_user = duped;
        const u = std.mem.trim(u8, c.system_user, " \t\r\n");
        const p = std.mem.trim(u8, c.instructions.text, " \t\r\n");
        const joined = if (u.len == 0) p else if (p.len == 0) u else try std.mem.concat(c.gpa, u8, &.{ u, "\n\n", p });
        defer if (joined.ptr != u.ptr and joined.ptr != p.ptr) c.gpa.free(joined);
        try c.convo.setSystem(joined);
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, eng: Backend, out: *std.Io.Writer, color: bool) Chat {
        return .{ .gpa = gpa, .io = io, .eng = eng, .convo = .init(gpa), .disp = .{ .out = out, .io = io, .color = color, .gpa = gpa }, .log = out, .log_color = color };
    }

    pub fn deinit(c: *Chat) void {
        c.gpa.free(c.system_user);
        if (c.image) |img| c.gpa.free(img.b64);
        c.disp.deinit();
        c.convo.deinit();
        c.newConversation();
    }

    /// The next save starts a new stored conversation.
    pub fn newConversation(c: *Chat) void {
        if (c.conv_id) |id| c.gpa.free(id);
        if (c.conv_title.len > 0) c.gpa.free(c.conv_title);
        c.conv_id = null;
        c.conv_title = "";
        for (c.saved.items) |x| c.gpa.free(x.id);
        c.saved.clearAndFree(c.gpa);
        if (c.saved_system) |x| c.gpa.free(x.id);
        c.saved_system = null;
        c.cut = false;
    }

    fn save(c: *Chat) !void {
        saved.persist(c) catch |e| try c.fail("not saved: {s}", .{@errorName(e)});
    }

    /// Persist the conversation as it stands (headless runs use this after the reply).
    pub fn persist(c: *Chat) !void {
        try c.save();
    }

    pub fn note(c: *Chat, comptime fmt: []const u8, args: anytype) !void {
        const w = c.log;
        if (c.log_color) { // dim, word-wrapped to the terminal
            const s = try std.fmt.allocPrint(c.gpa, fmt, args);
            defer c.gpa.free(s);
            var r: Renderer = .{ .out = w, .width = c.disp.width, .markdown = false, .base = "\x1b[2m" };
            try r.feed(s);
            try r.finish();
        } else {
            try w.print(fmt, args);
            try w.writeAll("\n");
        }
        try w.flush();
    }

    pub fn fail(c: *Chat, comptime fmt: []const u8, args: anytype) !void {
        const w = c.log;
        try w.writeAll(if (c.log_color) "\x1b[31merror:\x1b[0m " else "error: ");
        try w.print(fmt, args);
        try w.writeAll("\n");
        try w.flush();
    }

    pub fn banner(c: *Chat) !void {
        const w = c.log;
        try w.print("{s}ZInC chat{s} · {s}\n", .{ if (c.disp.color) "\x1b[1;36m" else "", if (c.disp.color) "\x1b[0m" else "", c.info.model });
        if (c.eng == .remote) try info.banner(c.eng.remote, c) else try c.note("experts {s} · trunk {s} · context {d} · images {s}{s}", .{
            c.info.experts, c.info.trunk, c.eng.limit(), if (c.eng.vision()) "on" else "off",
            if (c.info.mtp) " · MTP drafts" else "",
        });
        try c.note("/help for commands, Ctrl+D to quit", .{});
    }

    /// A user message: send it with any attached image, stream the reply.
    pub fn send(c: *Chat, msg: []const u8) !void {
        var m: convo_zig.Msg = .{ .role = .user, .content = msg };
        if (c.image) |img| {
            m.image = img.b64;
            m.mime = img.mime;
        }
        try c.convo.add(m);
        if (c.image) |img| c.gpa.free(img.b64);
        c.image = null;
        c.generate() catch |e| {
            _ = c.convo.pop();
            return e;
        };
    }

    /// Reply to the conversation as it stands (it ends with a user message), or with
    /// `more` carry on with the last reply, cut at its budget.
    fn generate(c: *Chat) !void {
        return c.reply(false);
    }

    fn reply(c: *Chat, more: bool) !void {
        if (c.eng == .remote) c.eng.remote.resumed_conv_id = c.conv_id;
        c.cut = false;
        // seed the status-line context meter from the last reply's usage
        c.disp.seedMeters(c.eng.last().context, c.eng.limit());
        c.disp.begin();
        var r = (if (more) c.eng.local.cont(c.disp.sink()) else c.eng.reply(&c.convo, c.disp.sink())) catch |e| {
            c.disp.end() catch {};
            switch (e) {
                error.ContextTooLong => try c.fail("this conversation is longer than the context ({d} tokens): /undo or /clear, or restart with {s}", .{ c.eng.limit(), if (@import("../../server/friendly_err.zig").ctx_from_ram) "more RAM (--ram N; the context is what the RAM budget holds)" else "a larger --ctx" }),
                error.Server => try c.fail("{s}", .{c.eng.remote.err_msg}),
                error.ContextTooLargeForMemory => {
                    var buf: [512]u8 = undefined;
                    try c.fail("{s}", .{@import("../../server/friendly_err.zig").kvRefusedText(c.eng.fit(), .harness, &buf)});
                },
                error.OutOfMemory => try c.fail("not enough memory: free some RAM (close other apps), or try `zn chat --lite`; `zn doctor` shows what this machine can hold", .{}),
                error.NoVision => try c.fail("this model has no vision encoder; images are refused", .{}),
                else => try c.fail("{s}", .{@errorName(e)}),
                error.InvalidImage => try c.fail("the image could not be read (PNG or JPEG only)", .{}),
                error.Interrupted => try c.note("interrupted; type a new message to continue", .{}),
            }
            return error.ReplyFailed;
        };
        defer r.deinit(c.gpa);
        try c.disp.end();
        defer c.diag.flush(c.gpa, c.log, c.log_color);
        if (more) { // onto the reply it continues
            const was = c.convo.pop().?;
            const t = try std.mem.concat(c.gpa, u8, &.{ was.content, r.text });
            defer c.gpa.free(t);
            const rs = try std.mem.concat(c.gpa, u8, &.{ was.reasoning, r.reasoning });
            defer c.gpa.free(rs);
            try c.convo.add(.{ .role = .assistant, .content = t, .reasoning = rs });
        } else try c.convo.add(.{ .role = .assistant, .content = r.text, .reasoning = r.reasoning });
        try c.save();
        try c.status(r.stats);
        if (r.stats.truncated) {
            c.cut = true;
            try c.note("reply cut at {d} tokens — /max to raise, or type 'continue'", .{r.stats.max});
        }
        const took = r.stats.prefill_ns + r.stats.decode_ns;
        if (c.notify and took > notify.min_ns) {
            var b: [96]u8 = undefined;
            const body = std.fmt.bufPrint(&b, "reply ready: {d} tokens in {d:.0} s (prefill {d:.0} s)", .{ r.stats.tokens, @as(f64, @floatFromInt(took)) / 1e9, @as(f64, @floatFromInt(r.stats.prefill_ns)) / 1e9 }) catch "reply ready";
            notify.send(c.io, c.gpa, "zn chat", body);
        }
    }

    pub fn status(c: *Chat, s: turn.Stats) !void {
        var buf: [256]u8 = undefined;
        try c.note("{s}", .{stats_line.line(&buf, s, c.disp.width -| 1)});
    }

    /// A line typed at the prompt. False: quit.
    pub fn line(c: *Chat, text: []const u8) !bool {
        if (cmds.parse(text)) |cmd| return c.run(cmd);
        const t = std.mem.trim(u8, text, " \t\r\n");
        if (t.len == 0) return true;
        if (c.cut and std.ascii.eqlIgnoreCase(t, "continue")) return c.run(.cont);
        c.send(if (std.mem.startsWith(u8, t, "//")) t[1..] else t) catch |e| if (e != error.ReplyFailed) return e;
        return true;
    }

    pub fn run(c: *Chat, cmd: cmds.Cmd) !bool {
        const k = c.eng.knobs();
        switch (cmd) {
            .help => try c.log.writeAll(cmds.help),
            .exit => return false,
            .bad => |msg| try c.fail("{s}", .{msg}),
            .clear => {
                try c.convo.clear();
                c.newConversation();
                try c.note("new conversation", .{});
            },
            .system => |s| {
                if (s.len == 0) {
                    try c.note("system: {s}", .{if (c.convo.system.len > 0) c.convo.system else "(none)"});
                } else {
                    try c.setSystemText(if (std.mem.eql(u8, s, "-")) "" else s);
                    if (!c.quiet) try c.note("system prompt {s}", .{if (c.convo.system.len > 0) "set" else "dropped"});
                }
            },
            .think => |t| switch (t orelse {
                var b: [24]u8 = undefined;
                try c.note("thinking {s}{s}, {s}", .{ think_level.name(&b, c.convo.think), if (c.convo.think == .tokens) " tokens at most" else if (c.convo.think == .auto) " (a budget by the message)" else "", if (c.disp.show_thinking) "shown" else "collapsed" });
                return true;
            }) {
                .show, .hide => c.disp.show_thinking = t.? == .show,
                .level => |l| c.convo.think = l,
            },
            .cont => {
                if (!c.cut) {
                    try c.fail("nothing to continue (only a reply cut at /max)", .{});
                    return true;
                }
                // a server has the reply as text only: ask it to go on
                const r = if (c.eng == .remote) c.send("go on from exactly where you stopped") else c.reply(true);
                r catch |err| if (err != error.ReplyFailed) return err;
            },
            .now => try c.fail("nothing is running (during a reply: Ctrl+A, or type /now and Enter)", .{}),
            .temp => |v| {
                k.params.temperature = v;
                k.params.given |= sampler.SampleParams.given_temperature;
            },
            .top_p => |v| {
                k.params.top_p = v;
                k.params.given |= sampler.SampleParams.given_top_p;
            },
            .top_k => |v| {
                k.params.top_k = v;
                k.params.given |= sampler.SampleParams.given_top_k;
            },
            .presence => |v| {
                k.params.presence_penalty = v;
                k.params.given |= sampler.SampleParams.given_presence;
            },
            .frequency => |v| {
                k.params.frequency_penalty = v;
                k.params.given |= sampler.SampleParams.given_frequency;
            },
            .repetition => |v| {
                k.params.repetition_penalty = v;
                k.params.given |= sampler.SampleParams.given_repetition;
            },
            .seed => |v| {
                k.seed.* = v;
                if (v == null and c.eng == .local) {
                    var b: [8]u8 = undefined;
                    c.io.random(&b);
                    c.eng.local.session.prng = .init(@bitCast(b));
                }
            },
            .max => |v| if (v) |n| {
                k.max.* = n;
            } else {
                var mb: [24]u8 = undefined;
                try c.note("max {s} tokens for the answer (the thinking has its own budget: /think)", .{if (k.max.* == 0) "auto (131072, within the context left)" else std.fmt.bufPrint(&mb, "{d}", .{k.max.*}) catch "?"});
                return true;
            },
            .image => |path| try c.attach(path),
            .save => |path| {
                const json = try c.convo.toJson(c.gpa);
                defer c.gpa.free(json);
                std.Io.Dir.cwd().writeFile(c.io, .{ .sub_path = path, .data = json }) catch |err| {
                    try c.fail("cannot write {s} ({s})", .{ path, @errorName(err) });
                    return true;
                };
                try c.note("saved {d} messages to {s}", .{ c.convo.msgs.items.len, path });
            },
            .load => |path| {
                const json = std.Io.Dir.cwd().readFileAlloc(c.io, path, c.gpa, .limited(256 << 20)) catch |err| {
                    try c.fail("cannot read {s} ({s})", .{ path, @errorName(err) });
                    return true;
                };
                defer c.gpa.free(json);
                c.convo.load(json) catch {
                    try c.fail("{s} is not a saved conversation", .{path});
                    return true;
                };
                c.newConversation();
                try c.note("loaded {d} messages", .{c.convo.msgs.items.len});
            },
            .stats => try c.stats(),
            .retry => {
                const last = c.convo.last() orelse {
                    try c.fail("nothing to retry", .{});
                    return true;
                };
                if (last.role == .assistant) _ = c.convo.pop();
                c.generate() catch |err| if (err != error.ReplyFailed) return err;
            },
            .undo => {
                var dropped: usize = 0;
                while (c.convo.pop()) |m| {
                    dropped += 1;
                    if (m.role == .user) break;
                }
                c.cut = false;
                if (dropped > 0 and c.conv_id != null) try c.save();
                try c.note("{s}", .{if (dropped > 0) "dropped the last exchange" else "nothing to undo"});
            },
            .model => try c.model(),
            .history => |arg| try saved.history(c, arg),
            .instructions => {
                try c.note("project instructions ({d} file(s)):", .{c.instructions.labels.len});
                for (c.instructions.labels) |l| try c.note("  {s}  ({d} bytes{s})", .{ l.path, l.bytes, if (l.truncated) ", cut at the cap" else "" });
                if (c.instructions.labels.len == 0) try c.note("  (none found: AGENTS.md or CLAUDE.md from the git root to the cwd, plus ~/.config/zinc/AGENTS.md and ~/.claude/CLAUDE.md)", .{});
            },
        }
        const setting = cmd == .temp or cmd == .top_p or cmd == .top_k or cmd == .presence or cmd == .frequency or cmd == .repetition or cmd == .seed or (cmd == .max and cmd.max != null) or (cmd == .think and cmd.think != null);
        if (setting and !c.quiet)
            try c.note("ok", .{});
        return true;
    }

    pub fn attach(c: *Chat, path: []const u8) !void {
        if (!c.eng.vision()) return c.fail("this model has no vision encoder; images are refused", .{});
        const raw = std.Io.Dir.cwd().readFileAlloc(c.io, path, c.gpa, .limited(64 << 20)) catch |err|
            return c.fail("cannot read {s} ({s})", .{ path, @errorName(err) });
        defer c.gpa.free(raw);
        const mime = convo_zig.imageMime(raw) orelse return c.fail("{s} is not a PNG or JPEG", .{path});
        const enc = std.base64.standard.Encoder;
        const b64 = try c.gpa.alloc(u8, enc.calcSize(raw.len));
        _ = enc.encode(b64, raw);
        if (c.image) |img| c.gpa.free(img.b64);
        c.image = .{ .b64 = b64, .mime = mime };
        try c.note("attached {s} ({d} KiB); it goes with the next message", .{ path, raw.len >> 10 });
    }

    fn stats(c: *Chat) !void {
        try c.status(c.eng.last());
        switch (c.eng) {
            .local => |e| try c.note("session: {d} messages, {d} tokens generated, {d} prefix reuses, {d} saved states ({d:.1} MiB)", .{
                c.convo.msgs.items.len, e.session.tokens_generated, e.session.prefix_reuses, e.marks.items.len, @as(f64, @floatFromInt(e.markBytes())) / (1 << 20),
            }),
            .remote => |r| try info.stats(r, c),
        }
        const k = c.eng.knobs();
        const p = k.params.*;
        var sb: [24]u8 = undefined;
        const seed = if (k.seed.*) |v| std.fmt.bufPrint(&sb, "{d}", .{v}) catch "?" else "random";
        var mb: [24]u8 = undefined;
        var tb: [24]u8 = undefined;
        const max = if (k.max.* == 0) "auto" else std.fmt.bufPrint(&mb, "{d}", .{k.max.*}) catch "?";
        try c.note("sampling: temp {d:.2}, top_p {d:.2}, top_k {d}, presence {d:.2}, frequency {d:.2}, repetition {d:.2}, seed {s}, max {s}, thinking {s}", .{
            p.temperature, p.top_p, p.top_k, p.presence_penalty, p.frequency_penalty, p.repetition_penalty, seed, max, think_level.name(&tb, c.convo.think),
        });
    }

    fn model(c: *Chat) !void {
        if (c.eng == .remote) return info.model(c.eng.remote, c);
        const m = c.eng.local.session.model;
        try c.note("model {s}: {d} layers, {d} experts ({d} a token), vocab {d}", .{ c.info.model, m.cfg.numLayers(), m.cfg.num_experts, m.cfg.top_k, m.cfg.vocab_size });
        try c.note("experts {s} · trunk {s} · context {d} · images {s} · MTP {s}", .{
            c.info.experts, c.info.trunk, c.eng.limit(), if (c.eng.vision()) "on" else "off", if (c.info.mtp) "on" else "off",
        });
    }
};
