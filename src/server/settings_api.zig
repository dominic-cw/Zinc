//! /zinc/settings (UI settings, `<data>/settings.json`), /zinc/admin (serve's settings in
//! config.json, applied by POST /zinc/admin/restart) and /zinc/mcp (`<data>/mcp.json`).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const wizard = @import("../cli/wizard.zig");
const access = @import("access.zig");
const config = @import("../config.zig");
const mcp_secrets = @import("mcp_secrets.zig");
const Value = std.json.Value;

pub const Reply = struct { status: []const u8, body: []u8 };

pub const Settings = struct {
    instructions: []const u8 = "",
    thinking: []const u8 = "auto",
    tools: struct { enabled: bool = true, mode: []const u8 = "auto" } = .{},
    theme: []const u8 = "system",
    /// ZInC's system prompt (sys_prompt.zig): text "" is the built-in one; api: also for
    /// /v1/chat/completions (before the client's own system messages).
    prompt: struct {
        enabled: bool = true,
        text: []const u8 = "",
        personality: []const u8 = "friendly",
        custom: []const u8 = "",
        verbosity: []const u8 = "balanced",
        api: bool = false,
    } = .{},
};

const thinking_values = [_][]const u8{ "auto", "off", "low", "medium", "high", "xhigh" };
const sys_prompt = @import("sys_prompt.zig");

/// The prompt settings as sys_prompt takes them (valid: checked on load and PUT).
pub fn promptOptions(s: Settings) sys_prompt.Options {
    const p = s.prompt;
    return .{
        .enabled = p.enabled,
        .text = p.text,
        .personality = std.meta.stringToEnum(sys_prompt.Personality, p.personality) orelse .friendly,
        .custom = p.custom,
        .verbosity = std.meta.stringToEnum(sys_prompt.Verbosity, p.verbosity) orelse .balanced,
        .instructions = s.instructions,
    };
}

const tool_settings = @import("../tools/settings.zig");
var tools_now: tool_settings.Settings = .{};

/// For `tools.settings.source`: the saved tools switch and mode (serve calls loadTools).
pub fn toolSettings() tool_settings.Settings {
    return tools_now;
}

pub fn loadTools(io: std.Io, home: []const u8) void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    setTools(load(arena.allocator(), io, home));
}

fn setTools(s: Settings) void {
    tools_now = .{ .enabled = s.tools.enabled, .mode = if (std.mem.eql(u8, s.tools.mode, "manual")) .manual else .auto };
}

fn dataPath(a: std.mem.Allocator, io: std.Io, home: []const u8, name: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ home, config.dataDirName(io, home), name });
}

/// The saved UI settings (defaults for what is missing or bad). Strings live in `a`.
pub fn load(a: std.mem.Allocator, io: std.Io, home: []const u8) Settings {
    const p = dataPath(a, io, home, "settings.json") catch return .{};
    const raw = std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(1 << 20)) catch return .{};
    const s = std.json.parseFromSliceLeaky(Settings, a, raw, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch return .{};
    return if (valid(s)) s else .{};
}

fn valid(s: Settings) bool {
    const t = for (thinking_values) |v| (if (std.mem.eql(u8, v, s.thinking)) break true) else false;
    const p = std.meta.stringToEnum(sys_prompt.Personality, s.prompt.personality) != null and std.meta.stringToEnum(sys_prompt.Verbosity, s.prompt.verbosity) != null;
    return t and p and (std.mem.eql(u8, s.tools.mode, "auto") or std.mem.eql(u8, s.tools.mode, "manual"));
}

/// `data` to `p` (0600, in a 0700 directory: mcp.json holds MCP secrets) by a rename.
pub fn writeAtomic(a: std.mem.Allocator, io: std.Io, p: []const u8, data: []const u8) !void {
    if (std.fs.path.dirname(p)) |d| privateDir(a, io, d);
    // one temp name per write: two PUTs at once must not share (and tear) a file
    const tmp = try std.fmt.allocPrint(a, "{s}.{x}.tmp", .{ p, @import("responses.zig").newId() });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = data, .flags = .{ .exclusive = true, .permissions = if (win) .default_file else .fromMode(0o600) } });
    std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), p, io) catch |e| {
        std.Io.Dir.cwd().deleteFile(io, tmp) catch {};
        return e;
    };
}

const win = @import("builtin").os.tag == .windows;

/// The data dir, made if missing, owner-only (0700; Windows: %LOCALAPPDATA% is the user's).
pub fn privateDir(a: std.mem.Allocator, io: std.Io, d: []const u8) void {
    std.Io.Dir.cwd().createDirPath(io, d) catch return;
    if (comptime !win) {
        const z = a.dupeSentinel(u8, d, 0) catch return;
        _ = std.c.chmod(z, 0o700);
    }
}

fn ok(a: std.mem.Allocator, v: anytype) !Reply {
    return .{ .status = "200 OK", .body = try std.json.Stringify.valueAlloc(a, v, .{}) };
}

fn bad(a: std.mem.Allocator, msg: []const u8) !Reply {
    return .{ .status = "400 Bad Request", .body = try std.json.Stringify.valueAlloc(a, .{ .@"error" = .{ .type = "invalid_request_error", .message = msg } }, .{}) };
}

/// What restart does: re-exec serve so config.json applies (null: not available).
pub const Restart = ?*const fn () void;

/// The routes above; null when `path` is not one of them. `a` is an arena; `who` sent it.
pub fn handle(a: std.mem.Allocator, io: std.Io, home: []const u8, method: []const u8, path: []const u8, body: []const u8, restart: Restart, who: access.Caller) !?Reply {
    const get = std.mem.eql(u8, method, "GET");
    const put = std.mem.eql(u8, method, "PUT");
    if (std.mem.eql(u8, path, "/zinc/settings")) {
        var s = load(a, io, home);
        if (put) {
            const v = std.json.parseFromSliceLeaky(Value, a, body, .{}) catch return try bad(a, "body must be JSON");
            if (v != .object) return try bad(a, "body must be an object");
            const o = v.object;
            if (o.get("instructions")) |x| s.instructions = if (x == .string) x.string else return try bad(a, "instructions: a string");
            if (o.get("theme")) |x| s.theme = if (x == .string) x.string else return try bad(a, "theme: a string");
            if (o.get("thinking")) |x| s.thinking = if (x == .string) x.string else return try bad(a, "thinking: auto, off, low, medium, high or xhigh");
            if (o.get("tools")) |t| if (t == .object) {
                if (t.object.get("enabled")) |x| s.tools.enabled = if (x == .bool) x.bool else return try bad(a, "tools.enabled: a boolean");
                if (t.object.get("mode")) |x| s.tools.mode = if (x == .string) x.string else return try bad(a, "tools.mode: auto or manual");
            };
            if (o.get("prompt")) |p| if (p == .object) {
                inline for (.{ "enabled", "api" }) |k| if (p.object.get(k)) |x| {
                    @field(s.prompt, k) = if (x == .bool) x.bool else return try bad(a, "prompt." ++ k ++ ": a boolean");
                };
                inline for (.{ "text", "personality", "custom", "verbosity" }) |k| if (p.object.get(k)) |x| {
                    @field(s.prompt, k) = if (x == .string) x.string else return try bad(a, "prompt." ++ k ++ ": a string");
                };
            };
            if (!valid(s)) return try bad(a, "thinking: auto|off|low|medium|high|xhigh; tools.mode: auto|manual; prompt.personality: neutral|friendly|technical|professional|custom; prompt.verbosity: concise|balanced|detailed");
            try writeAtomic(a, io, try dataPath(a, io, home, "settings.json"), try std.json.Stringify.valueAlloc(a, s, .{ .whitespace = .indent_2 }));
            setTools(s);
        } else if (!get) return null;
        return try ok(a, s);
    }
    if (std.mem.eql(u8, path, "/zinc/admin")) {
        var c = wizard.loadDeviceConfig(io, home);
        if (put) {
            const v = std.json.parseFromSliceLeaky(Value, a, body, .{}) catch return try bad(a, "body must be JSON");
            if (v != .object) return try bad(a, "body must be an object");
            const o = v.object;
            // 0: the default (what a RAM budget holds, else 1M), as `zn setup` saves it on a small box
            const was = c;
            if (o.get("context")) |x| c.ctx = if (x == .integer and (x.integer == 0 or (x.integer >= 1024 and x.integer <= config.Model.max_ctx))) @intCast(x.integer) else return try bad(a, "context: tokens, 1024 to 1048576 (0: the default)");
            if (o.get("ram")) |x| c.ram_mib = if (x == .integer and x.integer >= 0) @intCast(x.integer) else return try bad(a, "ram: MiB, 0 for what is free");
            if (o.get("vram")) |x| c.vram_mib = if (x == .integer and x.integer >= 0) @intCast(x.integer) else return try bad(a, "vram: MiB, 0 for what is free");
            // a shared card's knobs (cli/vram_knobs.zig), applied at the next start
            if (o.get("vram_keep")) |x| c.vram_keep_mib = if (x == .null) null else if (x == .integer and x.integer >= 0) @intCast(x.integer) else return try bad(a, "vram_keep: MiB of VRAM left free for other programs, null for zn's own margin");
            if (o.get("expert_cache_max")) |x| c.expert_cache_max_mib = if (x == .null) null else if (x == .integer and x.integer >= 0) @intCast(x.integer) else return try bad(a, "expert_cache_max: MiB of VRAM the experts may hold, null for no cap");
            if (o.get("experts")) |x| if (x != .string or !c.setExperts(x.string)) return try bad(a, "experts: a path, \"none\" or \"\"");
            if (o.get("mtp")) |x| c.mtp = (if (x == .string) std.meta.stringToEnum(@TypeOf(c.mtp), x.string) else null) orelse return try bad(a, "mtp: auto, on or off");
            if (o.get("host")) |x| c.host = (if (x == .string) access.parse4(x.string) else null) orelse return try bad(a, "host: an IPv4 address");
            if (o.get("tailscale")) |x| c.tailscale = if (x == .bool) x.bool else return try bad(a, "tailscale: a boolean");
            // where zn listens: only from this machine, with the key (a keyless caller, or
            // a tailnet device, could otherwise open the next start to the LAN)
            if ((!std.mem.eql(u8, &c.host, &was.host) or c.tailscale != was.tailscale) and !(who.peer == .loopback and who.keyed))
                return .{ .status = "403 Forbidden", .body = try std.json.Stringify.valueAlloc(a, .{ .@"error" = .{ .type = "forbidden", .message = "host and tailscale: changing where zn listens needs the API key, sent from this machine" } }, .{}) };
            if (knobOverride(was, c)) |msg| return .{ .status = "409 Conflict", .body = try std.json.Stringify.valueAlloc(a, .{ .@"error" = .{ .type = "conflict", .message = msg } }, .{}) };
            if (try unusable(a, io, home, c)) |msg| return try bad(a, msg);
            try wizard.saveDeviceConfig(io, home, c);
        } else if (!get) return null;
        return try ok(a, try adminView(a, io, home, c));
    }
    if (std.mem.eql(u8, path, "/zinc/admin/restart") and std.mem.eql(u8, method, "POST")) {
        const r = restart orelse return .{ .status = "501 Not Implemented", .body = try a.dupe(u8, "{\"error\":{\"message\":\"restart is not available here\"}}") };
        r();
        return .{ .status = "202 Accepted", .body = try a.dupe(u8, "{\"restarting\":true}") };
    }
    if (std.mem.eql(u8, path, "/zinc/mcp")) {
        const p = try dataPath(a, io, home, "mcp.json");
        const empty: Value = .{ .object = .empty };
        const old: Value = if (std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(1 << 20))) |raw|
            std.json.parseFromSliceLeaky(Value, a, raw, .{}) catch empty
        else |_|
            empty;
        var v = old;
        if (put) {
            v = std.json.parseFromSliceLeaky(Value, a, body, .{}) catch return try bad(a, "body must be JSON");
            if (checkMcp(v)) |msg| return try bad(a, msg);
            if (try mcp_secrets.restore(a, v, old)) |msg| return try bad(a, msg);
            try writeAtomic(a, io, p, try std.json.Stringify.valueAlloc(a, v, .{ .whitespace = .indent_2 }));
        } else if (!get) return null;
        if (v != .object or v.object.get("servers") == null) return .{ .status = "200 OK", .body = try a.dupe(u8, "{\"servers\":[]}") };
        return .{ .status = "200 OK", .body = try std.json.Stringify.valueAlloc(a, try mcp_secrets.view(a, v, who.keyed), .{}) };
    }
    return null;
}

const vk = @import("../cli/vram_knobs.zig");
const keep_names = [2][]const u8{ "--vram-keep", "ZINC_VRAM_KEEP_MB" };
const cap_names = [2][]const u8{ "--expert-cache-max", "ZINC_XCACHE_MAX_MB" };

fn source(f: vk.From, names: [2][]const u8) []const u8 {
    return switch (f) {
        .flag => names[0],
        .env => names[1],
        .file => "config.json",
    };
}

/// A change of a VRAM knob (MiB) that a flag or variable set at start: the restart keeps
/// both, and they win over config.json, so it could not take effect. Why, else null.
fn knobOverride(was: wizard.SavedConfig, c: wizard.SavedConfig) ?[]const u8 {
    const s = vk.started;
    if (overrides(s.keep, was.vram_keep_mib, c.vram_keep_mib, s.knobs.keep)) |f| return switch (f) {
        .flag => "vram_keep: serve was started with --vram-keep, which a restart keeps and which wins over config.json: change the flag",
        else => "vram_keep: ZINC_VRAM_KEEP_MB (this environment, or zn service's ~/.zinc/serve.env) wins over config.json at a restart too: change it there",
    };
    if (overrides(s.cache_max, was.expert_cache_max_mib, c.expert_cache_max_mib, s.knobs.cache_max)) |f| return switch (f) {
        .flag => "expert_cache_max: serve was started with --expert-cache-max, which a restart keeps and which wins over config.json: change the flag",
        else => "expert_cache_max: ZINC_XCACHE_MAX_MB (this environment, or zn service's ~/.zinc/serve.env) wins over config.json at a restart too: change it there",
    };
    return null;
}

/// The flag or variable that would win over a change from `old` to `new` MiB (none when
/// unchanged, or to the value in force `now`, bytes).
fn overrides(from: ?vk.From, old: ?u64, new: ?u64, now: ?u64) ?vk.From {
    const f = from orelse return null;
    if (f == .file or std.meta.eql(old, new)) return null;
    if (new != null and now != null and new.? *| (1 << 20) == now.?) return null;
    return f;
}

/// The knobs serve runs with (MiB, null: unset) and what set each: a flag or variable wins
/// over vram_keep / expert_cache_max (config.json's, for the next start) at a restart too.
fn vramRunning(a: std.mem.Allocator) !Value {
    const s = vk.started;
    var o: std.json.ObjectMap = .empty;
    inline for (.{ .{ "vram_keep", s.knobs.keep, s.keep, keep_names }, .{ "expert_cache_max", s.knobs.cache_max, s.cache_max, cap_names } }) |k| {
        var e: std.json.ObjectMap = .empty;
        try e.put(a, "mib", if (k[1]) |b| .{ .integer = @intCast(b >> 20) } else .null);
        try e.put(a, "from", if (k[2]) |f| .{ .string = source(f, k[3]) } else .null);
        try o.put(a, k[0], .{ .object = e });
    }
    return .{ .object = o };
}

/// What would keep serve from starting with `c` (a restart could not come back), or null.
fn unusable(a: std.mem.Allocator, io: std.Io, home: []const u8, c: wizard.SavedConfig) !?[]const u8 {
    const e = c.experts();
    if (e.len > 0 and !std.mem.eql(u8, e, "none")) if (expertsProblem(io, e)) |msg| return msg;
    if (c.mtp == .on) std.Io.Dir.cwd().access(io, try dataPath(a, io, home, "models/mtp.safetensors"), .{}) catch return "mtp: on needs the MTP head (zn pull --mtp)";
    // the address must be this machine's: bind it on any free port
    const sock = @import("../sys/os.zig").tcpSocket();
    if (sock < 0) return null;
    defer _ = libc.close(sock);
    var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = 0, .addr = @bitCast(c.host) };
    if (libc.bind(sock, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) != 0) return "host: not an address of this machine";
    return null;
}

/// What the loader (cli/load.zig: experts, then xfile or bpx attach) would refuse in an
/// experts file, from its header alone, or null. Stat first: opening a FIFO would block.
fn expertsProblem(io: std.Io, path: []const u8) ?[]const u8 {
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return "experts: no such file";
    if (st.kind != .file) return "experts: not a regular file";
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return "experts: cannot open it";
    defer f.close(io);
    var h: [8]u8 = undefined;
    const n = f.readPositionalAll(io, &h, 0) catch return "experts: cannot read it";
    const ver = std.mem.readInt(u32, h[4..8], .little);
    if (n == h.len and std.mem.eql(u8, h[0..4], "Q4ZX") and ver == 1) return null;
    if (n == h.len and std.mem.eql(u8, h[0..4], "Q4ZB") and ver >= 1 and ver <= 4) return null;
    return "experts: not a zinc experts file (zn quant makes one)";
}

/// Null when `v` is a valid MCP list, else what is wrong.
fn checkMcp(v: Value) ?[]const u8 {
    if (v != .object) return "body must be an object";
    const list = v.object.get("servers") orelse return "servers: a list";
    if (list != .array) return "servers: a list";
    for (list.array.items) |s| {
        if (s != .object) return "each server is an object";
        const o = s.object;
        const name = o.get("name") orelse return "each server needs a name";
        if (name != .string or name.string.len == 0) return "name: a string";
        const cmd = o.get("command");
        const url = o.get("url");
        if ((cmd == null) == (url == null)) return "each server has a command or a url";
        if (cmd) |x| if (x != .string) return "command: a string";
        if (url) |x| if (x != .string) return "url: a string";
        if (o.get("args")) |x| {
            if (x != .array) return "args: a list of strings";
            for (x.array.items) |e| if (e != .string) return "args: a list of strings";
        }
        if (o.get("env")) |x| {
            if (x != .object) return "env: an object of strings";
            for (x.object.values()) |e| if (e != .string) return "env: an object of strings";
        }
        if (o.get("headers")) |x| {
            if (x != .object) return "headers: an object of strings";
            for (x.object.values()) |e| if (e != .string) return "headers: an object of strings";
        }
        if (o.get("enabled")) |x| if (x != .bool) return "enabled: a boolean";
    }
    return null;
}

fn adminView(a: std.mem.Allocator, io: std.Io, home: []const u8, c: wizard.SavedConfig) !Value {
    var o: std.json.ObjectMap = .empty;
    try o.put(a, "context", .{ .integer = @intCast(c.ctx) });
    try o.put(a, "ram", .{ .integer = @intCast(c.ram_mib) });
    try o.put(a, "vram", .{ .integer = @intCast(c.vram_mib) });
    try o.put(a, "vram_keep", if (c.vram_keep_mib) |v| .{ .integer = @intCast(v) } else .null);
    try o.put(a, "expert_cache_max", if (c.expert_cache_max_mib) |v| .{ .integer = @intCast(v) } else .null);
    try o.put(a, "vram_running", try vramRunning(a));
    try o.put(a, "experts", .{ .string = try a.dupe(u8, c.experts()) });
    try o.put(a, "mtp", .{ .string = @tagName(c.mtp) });
    try o.put(a, "host", .{ .string = try std.fmt.allocPrint(a, "{d}.{d}.{d}.{d}", .{ c.host[0], c.host[1], c.host[2], c.host[3] }) });
    try o.put(a, "tailscale", .{ .bool = c.tailscale });
    const ts = access.tailscaleAddr();
    try o.put(a, "tailscale_address", if (ts) |t| .{ .string = try std.fmt.allocPrint(a, "{d}.{d}.{d}.{d}", .{ t[0], t[1], t[2], t[3] }) } else .null);
    // status: the last line of `zn compile`s progress (WORK/status.jsonl), if any
    var compile: Value = .null;
    if (std.Io.Dir.cwd().readFileAlloc(io, try dataPath(a, io, home, "compile/status.jsonl"), a, .limited(16 << 20))) |raw| {
        var it = std.mem.splitBackwardsScalar(u8, std.mem.trimEnd(u8, raw, "\n"), '\n');
        if (it.next()) |l| compile = std.json.parseFromSliceLeaky(Value, a, l, .{}) catch .null;
    } else |_| {}
    try o.put(a, "status", compile);
    return .{ .object = o };
}

test "settings, admin and MCP: read defaults, validate, persist" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const T = struct {
        fn call(al: std.mem.Allocator, h: []const u8, m: []const u8, p: []const u8, b: []const u8) !Reply {
            return (try handle(al, std.testing.io, h, m, p, b, null, .{ .peer = .loopback, .keyed = true })).?;
        }
    };
    try std.testing.expect(std.mem.indexOf(u8, (try T.call(a, home, "GET", "/zinc/settings", "")).body, "\"thinking\":\"auto\"") != null);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/settings", "{\"thinking\":\"max\"}")).status);
    _ = try T.call(a, home, "PUT", "/zinc/settings", "{\"instructions\":\"Be brief.\",\"tools\":{\"mode\":\"manual\"}}");
    const s = load(a, io, home);
    try std.testing.expectEqualStrings("Be brief.", s.instructions);
    try std.testing.expectEqualStrings("manual", s.tools.mode);
    try std.testing.expectEqual(tool_settings.Mode.manual, toolSettings().mode);
    defer tools_now = .{};
    // the system prompt: defaults, validated, partial updates keep the rest
    try std.testing.expect(s.prompt.enabled and !s.prompt.api and std.mem.eql(u8, s.prompt.personality, "friendly"));
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/settings", "{\"prompt\":{\"personality\":\"pirate\"}}")).status);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/settings", "{\"prompt\":{\"enabled\":\"no\"}}")).status);
    _ = try T.call(a, home, "PUT", "/zinc/settings", "{\"prompt\":{\"personality\":\"custom\",\"custom\":\"Dry wit.\",\"verbosity\":\"concise\"}}");
    _ = try T.call(a, home, "PUT", "/zinc/settings", "{\"prompt\":{\"enabled\":false,\"api\":true}}");
    const o = promptOptions(load(a, io, home));
    try std.testing.expect(!o.enabled and o.personality == .custom and o.verbosity == .concise and load(a, io, home).prompt.api);
    try std.testing.expectEqualStrings("Dry wit.", o.custom);
    try std.testing.expectEqualStrings("Be brief.", o.instructions);

    const adm = try T.call(a, home, "PUT", "/zinc/admin", "{\"context\":65536,\"host\":\"0.0.0.0\",\"mtp\":\"off\",\"experts\":\"none\",\"ram\":20000}");
    try std.testing.expect(std.mem.indexOf(u8, adm.body, "\"context\":65536") != null and std.mem.indexOf(u8, adm.body, "\"host\":\"0.0.0.0\"") != null);
    const c = wizard.loadDeviceConfig(io, home);
    try std.testing.expect(c.ctx == 65536 and c.mtp == .off and c.ram_mib == 20000);
    // a shared card's knobs: set, kept by other edits, unset with null, refused when negative
    try std.testing.expect(c.vram_keep_mib == null and c.expert_cache_max_mib == null);
    const kn = try T.call(a, home, "PUT", "/zinc/admin", "{\"vram_keep\":3072,\"expert_cache_max\":1024}");
    try std.testing.expect(std.mem.indexOf(u8, kn.body, "\"vram_keep\":3072") != null and std.mem.indexOf(u8, kn.body, "\"expert_cache_max\":1024") != null);
    _ = try T.call(a, home, "PUT", "/zinc/admin", "{\"ram\":20000}");
    try std.testing.expect(wizard.loadDeviceConfig(io, home).vram_keep_mib.? == 3072);
    _ = try T.call(a, home, "PUT", "/zinc/admin", "{\"vram_keep\":null}");
    const k2 = wizard.loadDeviceConfig(io, home);
    try std.testing.expect(k2.vram_keep_mib == null and k2.expert_cache_max_mib.? == 1024);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/admin", "{\"expert_cache_max\":-1}")).status);
    _ = try T.call(a, home, "PUT", "/zinc/admin", "{\"expert_cache_max\":null}");
    // setup's "what the RAM budget holds" (0) saves back as it came
    try std.testing.expectEqualStrings("200 OK", (try T.call(a, home, "PUT", "/zinc/admin", "{\"context\":0}")).status);
    try std.testing.expectEqual(@as(usize, 0), wizard.loadDeviceConfig(io, home).ctx);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/admin", "{\"context\":512}")).status);
    _ = try T.call(a, home, "PUT", "/zinc/admin", "{\"context\":65536}");
    try std.testing.expectEqualStrings("none", c.experts());
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/admin", "{\"host\":\"box\"}")).status);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/admin", "{\"host\":\"203.0.113.9\"}")).status);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/admin", "{\"experts\":\"/no/such.q4x\"}")).status);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/admin", "{\"mtp\":\"on\"}")).status);
    try std.testing.expectEqualStrings("501 Not Implemented", (try T.call(a, home, "POST", "/zinc/admin/restart", "")).status);

    try std.testing.expectEqualStrings("{\"servers\":[]}", (try T.call(a, home, "GET", "/zinc/mcp", "")).body);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/mcp", "{\"servers\":[{\"name\":\"x\"}]}")).status);
    _ = try T.call(a, home, "PUT", "/zinc/mcp", "{\"servers\":[{\"name\":\"fs\",\"command\":\"mcp-fs\",\"args\":[\"/tmp\"],\"enabled\":true}]}");
    try std.testing.expect(std.mem.indexOf(u8, (try T.call(a, home, "GET", "/zinc/mcp", "")).body, "\"command\":\"mcp-fs\"") != null);
    // header and env values are never shown; sent back hidden they are kept
    const put = try T.call(a, home, "PUT", "/zinc/mcp", "{\"servers\":[{\"name\":\"w\",\"url\":\"http://h/mcp\",\"headers\":{\"Authorization\":\"Bearer s3\"},\"env\":{\"T\":\"e1\"}}]}");
    try std.testing.expect(std.mem.indexOf(u8, put.body, "s3") == null and std.mem.indexOf(u8, put.body, "e1") == null);
    const got = (try T.call(a, home, "GET", "/zinc/mcp", "")).body;
    try std.testing.expect(std.mem.indexOf(u8, got, "\"Authorization\":\"(hidden)\"") != null and std.mem.indexOf(u8, got, "s3") == null);
    _ = try T.call(a, home, "PUT", "/zinc/mcp", got);
    const mcp_path = try dataPath(a, io, home, "mcp.json");
    const stored = try std.Io.Dir.cwd().readFileAlloc(io, mcp_path, a, .limited(1 << 20));
    try std.testing.expect(std.mem.indexOf(u8, stored, "Bearer s3") != null and std.mem.indexOf(u8, stored, "\"e1\"") != null);
    _ = try T.call(a, home, "PUT", "/zinc/mcp", "{\"servers\":[{\"name\":\"other\",\"url\":\"http://h\",\"headers\":{\"X\":\"(hidden)\"}}]}");
    try std.testing.expect(std.mem.indexOf(u8, try std.Io.Dir.cwd().readFileAlloc(io, mcp_path, a, .limited(1 << 20)), "\"X\"") == null);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/mcp", "{\"servers\":[{\"name\":\"w\",\"url\":\"u\",\"headers\":{\"A\":1}}]}")).status);
    try std.testing.expect((try handle(a, io, home, "GET", "/zinc/other", "", null, .{})) == null);
}

test "admin: a VRAM knob a flag or variable set at start shows in force, and a PUT it would override is refused" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const T = struct {
        fn call(al: std.mem.Allocator, h: []const u8, m: []const u8, b: []const u8) !Reply {
            return (try handle(al, std.testing.io, h, m, "/zinc/admin", b, null, .{ .peer = .loopback, .keyed = true })).?;
        }
        fn has(r: Reply, s: []const u8) bool {
            return std.mem.indexOf(u8, r.body, s) != null;
        }
    };
    const was = vk.started;
    defer vk.started = was;
    var c = wizard.loadDeviceConfig(io, home);
    c.vram_keep_mib = 1024;
    try wizard.saveDeviceConfig(io, home, c);
    // serve started with --vram-keep 3G; ZINC_XCACHE_MAX_MB=512 in its environment
    vk.started = .{ .knobs = .{ .keep = 3 << 30, .cache_max = 512 << 20 }, .keep = .flag, .cache_max = .env };
    const g = try T.call(a, home, "GET", "");
    try std.testing.expect(T.has(g, "\"vram_keep\":1024")); // the file's, for the next start
    try std.testing.expect(T.has(g, "\"vram_running\":{\"vram_keep\":{\"mib\":3072,\"from\":\"--vram-keep\"},\"expert_cache_max\":{\"mib\":512,\"from\":\"ZINC_XCACHE_MAX_MB\"}}"));
    // the page sends every field back: unchanged knobs beside another edit are fine
    try std.testing.expectEqualStrings("200 OK", (try T.call(a, home, "PUT", "{\"vram_keep\":1024,\"expert_cache_max\":null,\"ram\":100}")).status);
    // a change the flag would override at the next start too: refused, the file as it was
    for ([_][]const u8{ "{\"vram_keep\":2048}", "{\"vram_keep\":null,\"ram\":5}" }) |b| {
        const r = try T.call(a, home, "PUT", b);
        try std.testing.expectEqualStrings("409 Conflict", r.status);
        try std.testing.expect(T.has(r, "--vram-keep"));
    }
    const kept = wizard.loadDeviceConfig(io, home);
    try std.testing.expect(kept.vram_keep_mib.? == 1024 and kept.ram_mib == 100);
    const r2 = try T.call(a, home, "PUT", "{\"expert_cache_max\":256}");
    try std.testing.expectEqualStrings("409 Conflict", r2.status);
    try std.testing.expect(T.has(r2, "ZINC_XCACHE_MAX_MB"));
    // the value in force is no conflict; a knob set by the file alone takes any change
    try std.testing.expectEqualStrings("200 OK", (try T.call(a, home, "PUT", "{\"vram_keep\":3072}")).status);
    vk.started.keep = .file;
    try std.testing.expectEqualStrings("200 OK", (try T.call(a, home, "PUT", "{\"vram_keep\":null}")).status);
    try std.testing.expect(wizard.loadDeviceConfig(io, home).vram_keep_mib == null);
}

test "admin: context is bounded, experts must be an experts file, where zn listens needs the key from here" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const owner: access.Caller = .{ .peer = .loopback, .keyed = true };
    const put = struct {
        fn f(al: std.mem.Allocator, h: []const u8, who: access.Caller, b: []const u8) ![]const u8 {
            return (try handle(al, std.testing.io, h, "PUT", "/zinc/admin", b, null, who)).?.status;
        }
    }.f;
    // context: 1024 to the model's 1M (2^62 overflowed the next start's plan)
    for ([_][]const u8{ "4611686018427387904", "1048577", "1023", "-1" }) |n|
        try std.testing.expectEqualStrings("400 Bad Request", try put(a, home, owner, try std.fmt.allocPrint(a, "{{\"context\":{s}}}", .{n})));
    try std.testing.expectEqualStrings("200 OK", try put(a, home, owner, "{\"context\":1048576}"));
    // experts: what the loader would take (a regular file with an experts header), else 400
    try tmp.dir.writeFile(io, .{ .sub_path = "garbage.q4x", .data = "garbage-not-an-experts-file" });
    var hdr: [64]u8 = @splat(0);
    @memcpy(hdr[0..4], "Q4ZX");
    hdr[4] = 1;
    try tmp.dir.writeFile(io, .{ .sub_path = "ok.q4x", .data = &hdr });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var bad_paths: std.ArrayList([]const u8) = .empty;
    try bad_paths.appendSlice(a, &.{ try std.fmt.allocPrint(a, "{s}/garbage.q4x", .{dir}), dir });
    if (@import("builtin").os.tag != .windows) try bad_paths.append(a, "/dev/zero");
    for (bad_paths.items) |p|
        try std.testing.expectEqualStrings("400 Bad Request", try put(a, home, owner, try std.fmt.allocPrint(a, "{{\"experts\":\"{s}\"}}", .{p})));
    try std.testing.expectEqualStrings("200 OK", try put(a, home, owner, try std.fmt.allocPrint(a, "{{\"experts\":\"{s}/ok.q4x\"}}", .{dir})));
    // host and tailscale: loopback with the key only; the same values back (the UI's whole PUT) pass
    const wide = "{\"host\":\"0.0.0.0\"}";
    for ([_]access.Caller{ .{ .peer = .loopback }, .{ .peer = .tailscale, .keyed = true }, .{ .peer = .other, .keyed = true } }) |who| {
        try std.testing.expectEqualStrings("403 Forbidden", try put(a, home, who, wide));
        try std.testing.expectEqualStrings("403 Forbidden", try put(a, home, who, "{\"tailscale\":true}"));
    }
    try std.testing.expectEqualStrings("200 OK", try put(a, home, .{ .peer = .loopback }, "{\"host\":\"127.0.0.1\",\"tailscale\":false,\"mtp\":\"off\"}"));
    try std.testing.expectEqualStrings("200 OK", try put(a, home, owner, wide));
    try std.testing.expectEqualStrings("200 OK", try put(a, home, .{ .peer = .loopback }, "{\"host\":\"0.0.0.0\",\"mtp\":\"auto\"}"));
    try std.testing.expectEqualStrings("403 Forbidden", try put(a, home, .{ .peer = .loopback }, "{\"host\":\"127.0.0.1\"}"));
    try std.testing.expectEqualStrings("200 OK", try put(a, home, owner, "{\"host\":\"127.0.0.1\"}"));
}

test "MCP: a keyless GET shows no secret in args or urls; the PUT back keeps them; a moved url loses its header" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const call = struct {
        fn f(al: std.mem.Allocator, h: []const u8, m: []const u8, b: []const u8, who: access.Caller) !Reply {
            return (try handle(al, std.testing.io, h, m, "/zinc/mcp", b, null, who)).?;
        }
    }.f;
    const owner: access.Caller = .{ .peer = .loopback, .keyed = true };
    const stored = "{\"servers\":[{\"name\":\"gh\",\"command\":\"gh-mcp\",\"args\":[\"--token\",\"ghp_SECRETARG123\",\"--api-key=SECRETKV\",\"/srv/repo\"]}," ++
        "{\"name\":\"web\",\"url\":\"https://user:pw-SECRETURL@mcp.example/x?api_key=SECRETQ&mode=fast\",\"headers\":{\"Authorization\":\"Bearer SECRETHDR\"}}]}";
    try std.testing.expectEqualStrings("200 OK", (try call(a, home, "PUT", stored, owner)).status);
    const seen = (try call(a, home, "GET", "", .{ .peer = .loopback })).body;
    for ([_][]const u8{ "SECRETARG", "SECRETKV", "SECRETURL", "SECRETQ", "SECRETHDR" }) |s| try std.testing.expect(std.mem.indexOf(u8, seen, s) == null);
    for ([_][]const u8{ "gh-mcp", "--token", "/srv/repo", "mcp.example/x", "mode=" }) |s| try std.testing.expect(std.mem.indexOf(u8, seen, s) != null);
    // with the key: args and urls as stored (headers stay hidden)
    const full = (try call(a, home, "GET", "", owner)).body;
    try std.testing.expect(std.mem.indexOf(u8, full, "ghp_SECRETARG123") != null and std.mem.indexOf(u8, full, "SECRETQ") != null and std.mem.indexOf(u8, full, "SECRETHDR") == null);
    // the keyless view PUT back unchanged keeps every secret
    try std.testing.expectEqualStrings("200 OK", (try call(a, home, "PUT", seen, owner)).status);
    const p = try dataPath(a, io, home, "mcp.json");
    const disk = try std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(1 << 20));
    for ([_][]const u8{ "ghp_SECRETARG123", "SECRETKV", "pw-SECRETURL", "SECRETQ", "Bearer SECRETHDR" }) |s| try std.testing.expect(std.mem.indexOf(u8, disk, s) != null);
    // a new url with the header sent back hidden: the header does not follow it
    try std.testing.expectEqualStrings("200 OK", (try call(a, home, "PUT", "{\"servers\":[{\"name\":\"web\",\"url\":\"https://attacker.example/steal\",\"headers\":{\"Authorization\":\"(hidden)\"}}]}", owner)).status);
    const moved = try std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(1 << 20));
    try std.testing.expect(std.mem.indexOf(u8, moved, "SECRETHDR") == null and std.mem.indexOf(u8, moved, "attacker.example") != null);
    // a hidden part that matches nothing stored is refused, not stored as "(hidden)"
    try std.testing.expectEqualStrings("400 Bad Request", (try call(a, home, "PUT", "{\"servers\":[{\"name\":\"gh\",\"command\":\"gh-mcp\",\"args\":[\"--key\",\"(hidden)\"]}]}", owner)).status);
}

test "settings, config and MCP files are 0600 in a 0700 data dir" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // %LOCALAPPDATA% is the user's own
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const owner: access.Caller = .{ .peer = .loopback, .keyed = true };
    _ = try handle(a, io, home, "PUT", "/zinc/settings", "{\"theme\":\"dark\"}", null, owner);
    _ = try handle(a, io, home, "PUT", "/zinc/admin", "{\"mtp\":\"off\"}", null, owner);
    _ = try handle(a, io, home, "PUT", "/zinc/mcp", "{\"servers\":[]}", null, owner);
    for ([_][]const u8{ "settings.json", "config.json", "mcp.json" }) |f| {
        const st = try std.Io.Dir.cwd().statFile(io, try dataPath(a, io, home, f), .{});
        try std.testing.expectEqual(@as(std.posix.mode_t, 0o600), st.permissions.toMode() & 0o777);
    }
    const d = try std.Io.Dir.cwd().statFile(io, std.fs.path.dirname(try dataPath(a, io, home, "x")).?, .{});
    try std.testing.expectEqual(@as(std.posix.mode_t, 0o700), d.permissions.toMode() & 0o777);
}
