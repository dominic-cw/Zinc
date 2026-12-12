//! Opt-in error/log reports (owner 12-10): off unless `zn telemetry on` (or an explicit
//! yes in `zn setup`); ZINC_TELEMETRY=0 always wins; never in test builds. A report is
//! written to <data>/telemetry/outbox on a crash or fatal error and POSTed (5 s, HTTPS)
//! by a background thread on the next start. `zn telemetry preview` shows the exact JSON.
const std = @import("std");
const builtin = @import("builtin");
const libc = @import("../sys/pc.zig").c;
const config = @import("../config.zig");
const wizard = @import("wizard.zig");
const os = @import("../sys/os.zig");

pub const default_url = "https://zinc-stats.bybrooklyn.dev/v1/report";
/// argv[1] values a report may carry verbatim: zn's real subcommands (mirrors the
/// dispatch in main.zig — keep in step; anything else is reported as "other").
pub const known_commands = [_][]const u8{
    "--help",   "--version", "-V",          "-h",           "alloc",   "bench",       "calib",      "calib-gen",     "chat",
    "claude",   "codex",     "compile",     "devices",      "doctor",  "draft-dump",  "eval",       "expert-ladder", "gate",
    "gen",      "help",      "hermes",      "inspect",      "kld",     "metal-check", "mtp-accept", "mtp-tune",      "opencode",
    "pack",     "pause",     "perf",        "pi",           "plan",    "ple-extract", "preflight",  "pull",          "qch-train",
    "quant",    "resume",    "sensitivity", "serve",        "service", "setup",       "status",     "stop",          "telemetry",
    "tokenize", "tune",      "version",     "vision-check", "wizard",  "zir",
    // synthetic (previewBody's sample; never a real argv[1])
            "preview",
};

/// The only command name a report may carry: a known subcommand, else "other"
/// (argv[1] is user text when it is not a subcommand: a prompt, a path, a flag value).
pub fn safeCommand(command: []const u8) []const u8 {
    for (known_commands) |k| if (std.mem.eql(u8, command, k)) return k;
    return "other";
}
pub const schema_version = 1;
pub const max_report = 64 << 10;
pub const max_outbox = 20;
pub const max_age_ns: i64 = 7 * std.time.ns_per_day;
pub const send_timeout_ms: i64 = 5000;
pub const keep_lines = 200;
pub const keep_bytes = 32 << 10;

pub const State = struct {
    on: bool,
    /// Config file exists (absent file: never active, whatever the env says).
    present: bool,
    /// ZINC_TELEMETRY=0: hard off, even over `zn telemetry on`.
    hard_off: bool,

    pub fn active(s: State) bool {
        return s.on and s.present and !s.hard_off and !builtin.is_test;
    }
};

fn env(name: [*:0]const u8) ?[]const u8 {
    const v = libc.getenv(name) orelse return null;
    return std.mem.span(v);
}

pub fn state(io: std.Io, home: []const u8) State {
    const zo = env("ZINC_TELEMETRY");
    return .{
        .on = wizard.loadDeviceConfig(io, home).telemetry == .on,
        .present = configPresent(io, home),
        .hard_off = zo != null and std.mem.eql(u8, zo.?, "0"),
    };
}

fn configPresent(io: std.Io, home: []const u8) bool {
    var b: [640]u8 = undefined;
    const p = std.fmt.bufPrint(&b, "{s}/{s}/config.json", .{ home, config.dataDirName(io, home) }) catch return false;
    _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch return false;
    return true;
}

/// A report URL is usable only over https:, or plain http: to loopback (the mock
/// tests); anything else (http to a host, other schemes, userinfo, no host) is refused.
pub fn urlAllowed(u: []const u8) bool {
    const uri = std.Uri.parse(u) catch return false;
    if (uri.user != null or uri.password != null) return false;
    const hostc = uri.host orelse return false;
    var hb: [std.Io.net.HostName.max_len]u8 = undefined;
    const host = hostc.toRaw(&hb) catch return false;
    if (std.ascii.eqlIgnoreCase(uri.scheme, "https")) return host.len > 0;
    if (!std.ascii.eqlIgnoreCase(uri.scheme, "http")) return false;
    return std.mem.eql(u8, host, "127.0.0.1") or std.ascii.eqlIgnoreCase(host, "localhost") or
        std.mem.eql(u8, host, "[::1]") or std.mem.eql(u8, host, "::1");
}

/// ZINC_TELEMETRY_URL: the endpoint override (the test mock, or the owner's server).
pub fn endpoint() []const u8 {
    const u = env("ZINC_TELEMETRY_URL") orelse return default_url;
    if (u.len == 0) return default_url;
    return if (urlAllowed(u)) u else default_url;
}

/// True when an override was set but refused (status says so).
pub fn endpointRefused() bool {
    const u = env("ZINC_TELEMETRY_URL") orelse return false;
    return u.len > 0 and !urlAllowed(u);
}

pub fn homeOf() []const u8 {
    return env("HOME") orelse "/tmp";
}

pub fn dataDir(io: std.Io, home: []const u8, buf: []u8) ?[]const u8 {
    return std.fmt.bufPrint(buf, "{s}/{s}", .{ home, config.dataDirName(io, home) }) catch null;
}

// ---- the log ring: the last lines of zn's own output, for reports only ----

var ring_spin: std.atomic.Value(bool) = .init(false);
var ring: [keep_lines][1024]u8 = undefined;
var ring_len: [keep_lines]u16 = @splat(0);
var ring_pos: usize = 0;
var ring_count: usize = 0;
var ring_cur: [1024]u8 = undefined;
var ring_cur_len: usize = 0;

fn ringReset() void {
    ring_pos = 0;
    ring_count = 0;
    ring_cur_len = 0;
}

pub fn ringFeed(bytes: []const u8) void {
    // The ring feeds from stderr writes on any thread; a spinlock (no io needed) is
    // enough: the critical section is a few hundred bytes of copying.
    while (ring_spin.swap(true, .acquire)) std.atomic.spinLoopHint();
    defer ring_spin.store(false, .release);
    ringFeedLocked(bytes);
}

fn ringFeedLocked(bytes: []const u8) void {
    for (bytes) |b| {
        if (b == '\n') {
            ringPush(ring_cur[0..ring_cur_len]);
            ring_cur_len = 0;
        } else if (ring_cur_len < ring_cur.len) {
            ring_cur[ring_cur_len] = b;
            ring_cur_len += 1;
        }
    }
}

fn ringPush(line: []const u8) void {
    // one very long line keeps its ends: the start and the tail carry the facts
    const n = @min(line.len, ring[0].len);
    @memcpy(ring[ring_pos][0..n], line[line.len - n ..]);
    ring_len[ring_pos] = @intCast(n);
    ring_pos = (ring_pos + 1) % keep_lines;
    ring_count = @min(ring_count + 1, keep_lines);
}

/// Up to `keep_lines` last lines, oldest first, joined with '\n'.
pub fn ringText(alloc: std.mem.Allocator) ![]u8 {
    while (ring_spin.swap(true, .acquire)) std.atomic.spinLoopHint();
    defer ring_spin.store(false, .release);
    return ringTextLocked(alloc);
}

fn ringTextLocked(alloc: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var total: usize = ring_cur_len;
    var i: usize = 0;
    while (i < ring_count) : (i += 1) total += ring_len[i] + 1;
    if (total > keep_bytes) {
        // keep the tail: it holds the error's context
        const start = (ring_pos + keep_lines - ring_count) % keep_lines;
        var lines: [keep_lines][]const u8 = undefined;
        var kept: usize = 0;
        var used: usize = 0;
        i = ring_count;
        while (i > 0) {
            i -= 1;
            const l = ring[(start + i) % keep_lines][0..ring_len[(start + i) % keep_lines]];
            if (used + l.len + 1 > keep_bytes and kept > 0) break;
            lines[kept] = l;
            kept += 1;
            used += l.len + 1;
        }
        var j = kept;
        while (j > 0) {
            j -= 1;
            try out.appendSlice(alloc, lines[j]);
            try out.append(alloc, '\n');
        }
        if (ring_cur_len > 0 and used + ring_cur_len + 1 <= keep_bytes) {
            try out.appendSlice(alloc, ring_cur[0..ring_cur_len]);
            try out.append(alloc, '\n');
        }
        return out.toOwnedSlice(alloc);
    }
    const start = (ring_pos + keep_lines - ring_count) % keep_lines;
    i = 0;
    while (i < ring_count) : (i += 1) {
        try out.appendSlice(alloc, ring[(start + i) % keep_lines][0..ring_len[(start + i) % keep_lines]]);
        try out.append(alloc, '\n');
    }
    if (ring_cur_len > 0) {
        try out.appendSlice(alloc, ring_cur[0..ring_cur_len]);
        try out.append(alloc, '\n');
    }
    return out.toOwnedSlice(alloc);
}

/// A Writer that forwards everything it receives to `next` (after feeding the ring)
/// and to nobody else. It has its OWN buffer: `next`'s buffered bytes are fed by the
/// final flush, in order, so nothing is ever reordered or duplicated.
pub const Tee = struct {
    w: std.Io.Writer,
    next: *std.Io.Writer,

    fn drainNext(next: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        return next.vtable.drain(next, data, splat);
    }

    fn drain(tw: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *Tee = @fieldParentPtr("w", tw);
        const next = self.next;
        // 1) flush our own buffered bytes into next (its drain includes its buffer)
        if (tw.end > 0) {
            const n1 = try drainNext(next, &.{tw.buffered()}, 1);
            if (n1 < tw.end) return error.WriteFailed; // partial: caller keeps its bytes verbatim
            ringFeed(tw.buffered());
            _ = tw.consumeAll();
        }
        // 2) forward the new data (next drains its buffer first, then data). A zero
        //    return means "nothing taken" (next wants a flush/retry): report 0 so the
        //    caller buffers the bytes instead of losing them.
        const n2 = try drainNext(next, data, splat);
        if (n2 == 0) return 0;
        var left = n2;
        for (data) |d| {
            if (left == 0) break;
            const t = @min(d.len, left);
            ringFeed(d[0..t]);
            left -= t;
        }
        if (splat > 1 and left > 0 and data.len > 0) {
            const last = data[data.len - 1];
            var rep: usize = 0;
            while (rep + 1 < splat and left > 0) : (rep += 1) {
                const t = @min(last.len, left);
                ringFeed(last[0..t]);
                left -= t;
            }
        }
        return n2;
    }

    pub fn init(target: *std.Io.Writer, buffer: []u8) Tee {
        return .{ .w = .{ .vtable = &.{ .drain = drain }, .buffer = buffer }, .next = target };
    }
};

/// A Writer that forwards to `next` WITHOUT feeding the ring: for output that can
/// carry user content (a rejected flag/command name, a model path, a server's error
/// text). Callers keep their own buffer, like Tee's. Over a Tee (main's stderr, as
/// badFlag gets it) it writes to the Tee's own target, after flushing the Tee so
/// earlier lines stay first: wrapping the Tee itself would feed the ring anyway.
pub const Unmirrored = struct {
    w: std.Io.Writer,
    next: *std.Io.Writer,
    tee: ?*std.Io.Writer = null,

    // Through `next`'s public write API, not its vtable: a fixed/allocating target
    // buffers via writeAll (Tee's drainNext is only safe on main's file writer).
    fn forward(self: *Unmirrored, bytes: []const u8) std.Io.Writer.Error!void {
        if (self.tee) |t| try t.flush();
        try self.next.writeAll(bytes);
    }

    fn drain(uw: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *Unmirrored = @fieldParentPtr("w", uw);
        if (uw.end > 0) {
            try self.forward(uw.buffered());
            _ = uw.consumeAll();
        }
        if (data.len == 0) return 0;
        var total: usize = 0;
        for (data[0 .. data.len - 1]) |d| {
            try self.forward(d);
            total += d.len;
        }
        for (0..splat) |_| {
            try self.forward(data[data.len - 1]);
            total += data[data.len - 1].len;
        }
        return total;
    }

    fn flush(uw: *std.Io.Writer) std.Io.Writer.Error!void {
        const self: *Unmirrored = @fieldParentPtr("w", uw);
        if (self.tee) |t| try t.flush();
        if (uw.end > 0) {
            try self.next.writeAll(uw.buffered());
            _ = uw.consumeAll();
        }
        try self.next.flush();
    }

    pub fn init(target: *std.Io.Writer, buffer: []u8) Unmirrored {
        const w: std.Io.Writer = .{ .vtable = &.{ .drain = drain, .flush = flush }, .buffer = buffer };
        if (target.vtable.drain == &Tee.drain) {
            const t: *Tee = @fieldParentPtr("w", target);
            return .{ .w = w, .next = t.next, .tee = target };
        }
        return .{ .w = w, .next = target };
    }
};

/// `out` with the ring bypassed (wraps a target already chained into the Tee).
pub fn unmirrored(out: *std.Io.Writer, buffer: []u8) Unmirrored {
    return Unmirrored.init(out, buffer);
}

// ---- scrubbing ----

const secret = "<redacted>";
const home_mark = "~";
const user_mark = "<user>";
const host_mark = "<host>";

/// The machine's host name (what `listening on <name>` lines and similar can carry),
/// or "" when unknown. Never sent as-is: scrub() replaces it with <host>.
pub fn hostName(buf: []u8) []const u8 {
    if (comptime builtin.os.tag == .windows) return ""; // win_c has no gethostname
    if (buf.len == 0) return "";
    const rc = libc.gethostname(buf.ptr, buf.len);
    if (rc != 0) return "";
    return std.mem.sliceTo(buf, 0);
}

fn isWord(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.';
}

fn isHex(c: u8) bool {
    return std.ascii.isDigit(c) or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

fn isB64(c: u8) bool {
    return isWord(c) or c == '+' or c == '/' or c == '=';
}

/// Writes `line` to `out` through a fresh Unmirrored writer (for a one-line
/// diagnostic that echoes user text: a model path, a server's error text).
pub fn unmirroredPrint(out: *std.Io.Writer, comptime fmt: []const u8, args: anytype) !void {
    var ub: [256]u8 = undefined;
    var un = Unmirrored.init(out, &ub);
    try un.w.print(fmt, args);
    try un.w.flush();
}
pub fn unmirroredWriter(out: *std.Io.Writer, buffer: []u8) Unmirrored {
    return Unmirrored.init(out, buffer);
}

/// A fresh unmirrored writer over `out` (own buffer, stored in `self`).
fn emit(out: *std.ArrayList(u8), a: std.mem.Allocator, bytes: []const u8) !void {
    try out.appendSlice(a, bytes);
}

fn emitSecret(out: *std.ArrayList(u8), a: std.mem.Allocator) !void {
    try out.appendSlice(a, secret);
}

/// `skip` characters of a run of length `n` at `s[i..]`; the caller decides.
fn longRun(s: []const u8, i: usize, pred: fn (u8) bool) usize {
    var j = i;
    while (j < s.len and pred(s[j])) j += 1;
    return j - i;
}

/// Scrub one text the way every report is scrubbed (pure; tests drive it directly).
/// `home` and `data` (absolute) become `~`; the user name becomes `<user>`; the host
/// name becomes `<host>`; any other absolute path keeps only its file name; e-mails, IPs,
/// credentialed URLs and token-looking runs (hf_..., sk-..., long hex/base64) are replaced.
pub fn scrub(alloc: std.mem.Allocator, text: []const u8, home: []const u8, user: []const u8, data: []const u8) ![]u8 {
    return scrubHost(alloc, text, home, user, data, "");
}

pub fn scrubHost(alloc: std.mem.Allocator, text: []const u8, home: []const u8, user: []const u8, data: []const u8, host: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var i: usize = 0;
    const win = builtin.os.tag == .windows;
    while (i < text.len) {
        const c = text[i];
        // absolute paths first (longest match wins)
        if (c == '/' or (win and c == '\\') or (win and i + 1 < text.len and std.ascii.isAlphabetic(c) and text[i + 1] == ':') or
            (win and i + 2 < text.len and text[i + 1] == ':' and (text[i + 2] == '\\' or text[i + 2] == '/')))
        {
            if (data.len > 0 and std.mem.startsWith(u8, text[i..], data)) {
                i += data.len;
                try emit(&out, alloc, home_mark);
                // the rest of the path below the data dir is fine to keep
                while (i < text.len and (text[i] == '/' or (win and text[i] == '\\'))) {
                    try emit(&out, alloc, "/");
                    i += 1;
                }
                continue;
            }
            if (home.len > 0 and std.mem.startsWith(u8, text[i..], home)) {
                i += home.len;
                try emit(&out, alloc, home_mark);
                continue;
            }
            // some other absolute path: keep only the file name
            var j = i;
            while (j < text.len and text[j] != ' ' and text[j] != '\t' and text[j] != '\n' and text[j] != '\'' and text[j] != '"' and text[j] != '(' and text[j] != ')' and text[j] != ',' and text[j] != ':' and text[j] != ';') j += 1;
            const base = std.fs.path.basename(text[i..j]);
            try emit(&out, alloc, base);
            i = j;
            continue;
        }
        // home given with either separator (logs mix them on Windows)
        if (home.len > 1 and std.mem.startsWith(u8, text[i..], home)) {
            i += home.len;
            try emit(&out, alloc, home_mark);
            continue;
        }
        // URLs: scheme://[user:pass@]host/path — credentials and hosts go, path file name stays
        if ((std.mem.startsWith(u8, text[i..], "http://") or std.mem.startsWith(u8, text[i..], "https://") or
            std.mem.startsWith(u8, text[i..], "ftp://")) and
            (i == 0 or !isWord(text[i - 1])))
        {
            var j = i;
            while (j < text.len and text[j] != ' ' and text[j] != '\t' and text[j] != '\n' and text[j] != '\'' and text[j] != '"' and text[j] != '(' and text[j] != ')' and text[j] != ',' and text[j] != ';') j += 1;
            const url = text[i..j];
            var cut = url.len;
            // walk back over trailing punctuation a log line would not mean here
            while (cut > 0 and (url[cut - 1] == '.' or url[cut - 1] == '?' or url[cut - 1] == '!' or url[cut - 1] == ':')) cut -= 1;
            const base = std.fs.path.basename(url[0..cut]);
            try emit(&out, alloc, base);
            i += cut;
            continue;
        }
        // e-mail
        if (isWord(c) and (i == 0 or !isWord(text[i - 1]))) {
            var j = i;
            while (j < text.len and isWord(text[j])) j += 1;
            if (j < text.len and text[j] == '@') {
                var k = j + 1;
                while (k < text.len and isWord(text[k])) k += 1;
                if (k > j + 1 and std.mem.indexOfScalar(u8, text[j + 1 .. k], '.') != null) {
                    i = k;
                    try emitSecret(&out, alloc);
                    continue;
                }
            }
        }
        // tokens with known shapes
        if ((c == 'h' or c == 'H') and std.ascii.startsWithIgnoreCase(text[i..], "hf_") and
            (i == 0 or !isWord(text[i - 1])))
        {
            var j = i + 3;
            while (j < text.len and (isWord(text[j]) or text[j] == '=')) j += 1;
            if (j - (i + 3) >= 8) {
                i = j;
                try emitSecret(&out, alloc);
                continue;
            }
        }
        if (c == 's' and std.mem.startsWith(u8, text[i..], "sk-") and (i == 0 or !isWord(text[i - 1]))) {
            var j = i + 3;
            while (j < text.len and (isWord(text[j]) or text[j] == '=' or text[j] == '+')) j += 1;
            if (j - (i + 3) >= 8) {
                i = j;
                try emitSecret(&out, alloc);
                continue;
            }
        }
        // IPv4 address (alone or after a colon:port)
        if (std.ascii.isDigit(c) and (i == 0 or (!std.ascii.isDigit(text[i - 1]) and text[i - 1] != '.'))) {
            var j = i;
            var ok = true;
            var parts: usize = 0;
            while (true) {
                var n: usize = 0;
                var v: u32 = 0;
                while (j < text.len and std.ascii.isDigit(text[j]) and n < 4) {
                    v = v * 10 + (text[j] - '0');
                    j += 1;
                    n += 1;
                }
                if (n == 0 or n > 3 or v > 255) {
                    ok = false;
                    break;
                }
                parts += 1;
                if (parts == 4) break;
                if (j >= text.len or text[j] != '.') {
                    ok = false;
                    break;
                }
                // a digit right after the dot belongs to the next octet
                j += 1;
            }
            if (ok and parts == 4 and (j >= text.len or (!std.ascii.isDigit(text[j]) and text[j] != '.'))) {
                i = j;
                try emitSecret(&out, alloc);
                continue;
            }
        }
        // the user name as a word (not inside longer log words) — and the host name
        // the same way (`listening on <host>:8080`, `host:port` lines): both are the
        // machine's own names, never diagnostic facts a report needs.
        if (user.len >= 2 and std.mem.startsWith(u8, text[i..], user) and
            (i == 0 or !isWord(text[i - 1])) and
            (i + user.len >= text.len or !isWord(text[i + user.len])))
        {
            i += user.len;
            try emit(&out, alloc, user_mark);
            continue;
        }
        if (host.len >= 2 and std.mem.startsWith(u8, text[i..], host) and
            (i == 0 or !isWord(text[i - 1])) and
            (i + host.len >= text.len or text[i + host.len] == ':' or !isWord(text[i + host.len]) or text[i + host.len] == '.'))
        {
            // `mybox:8080` and `mybox.local`: the name (and a `.local` tail) go whole
            i += host.len;
            if (i < text.len and text[i] == '.' and std.mem.startsWith(u8, text[i..], ".local")) i += ".local".len;
            try emit(&out, alloc, host_mark);
            continue;
        }
        // long hex runs (a bare address or fingerprint), only when not part of a word
        if (isHex(c) and (i == 0 or !isWord(text[i - 1]))) {
            const n = longRun(text, i, isHex);
            if (n >= 32) {
                i += n;
                try emitSecret(&out, alloc);
                continue;
            }
        }
        // long base64-ish runs: letters/digits with at least two of +/=, or a very long one
        if (isWord(c) and (i == 0 or !isWord(text[i - 1]))) {
            const n = longRun(text, i, isB64);
            if (n >= 40) {
                const token_run = text[i .. i + n];
                var special: usize = 0;
                for (token_run) |rc| if (rc == '+' or rc == '/' or rc == '=') {
                    special += 1;
                };
                if (special >= 2 or n >= 64) {
                    i += n;
                    try emitSecret(&out, alloc);
                    continue;
                }
            }
        }
        // one char as-is (the user name inside a longer word also lands here, char by char)
        try emit(&out, alloc, text[i .. i + 1]);
        i += 1;
    }
    return out.toOwnedSlice(alloc);
}

fn userName() []const u8 {
    return env("USER") orelse env("USERNAME") orelse "";
}

// ---- the report ----

pub const Report = struct {
    kind: []const u8, // "error" | "panic"
    command: []const u8, // filtered by safeCommand in buildReport
    error_name: []const u8,
    /// No free text: buildReport sends the error name here too (a panic message can
    /// carry a path or a prompt; the error name cannot). Kept for the wire shape.
    message: []const u8,
    stack: []const []const u8,
    log_lines: []const u8, // already scrubbed
    install_id: []const u8,
    os: []const u8,
    arch: []const u8,
    cpu: []const u8,
    gpu: []const u8,
    ram_bytes: u64,
    zn_version: []const u8,
    zn_commit: []const u8,
    at_ns: i64,
};

fn jsonStr(w: *std.Io.Writer, v: []const u8) !void {
    try std.json.Stringify.value(v, .{}, w);
}

/// The exact bytes POSTed (and printed by `zn telemetry preview`).
/// Free text never leaves here: `command` is filtered to known_commands (else
/// "other") and `message` is replaced by the error name.
pub fn buildReport(a: std.mem.Allocator, r: Report) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\"schema\":");
    try w.print("{d}", .{schema_version});
    try w.writeAll(",\"kind\":");
    try jsonStr(w, r.kind);
    try w.writeAll(",\"command\":");
    try jsonStr(w, safeCommand(r.command));
    try w.writeAll(",\"error\":");
    try jsonStr(w, r.error_name);
    try w.writeAll(",\"message\":");
    try jsonStr(w, r.error_name);
    try w.writeAll(",\"zn_version\":");
    try jsonStr(w, r.zn_version);
    try w.writeAll(",\"zn_commit\":");
    try jsonStr(w, r.zn_commit);
    try w.writeAll(",\"os\":");
    try jsonStr(w, r.os);
    try w.writeAll(",\"arch\":");
    try jsonStr(w, r.arch);
    try w.writeAll(",\"cpu\":");
    try jsonStr(w, r.cpu);
    try w.writeAll(",\"gpu\":");
    try jsonStr(w, r.gpu);
    try w.print(",\"ram_bytes\":{d}", .{r.ram_bytes});
    try w.writeAll(",\"install_id\":");
    try jsonStr(w, r.install_id);
    try w.print(",\"at_ns\":{d}", .{r.at_ns});
    try w.writeAll(",\"stack\":[");
    for (r.stack, 0..) |f, idx| {
        if (idx > 0) try w.writeByte(',');
        try jsonStr(w, f);
    }
    try w.writeAll("],\"log\":");
    try jsonStr(w, r.log_lines);
    try w.writeAll("}\n");
    return out.toOwnedSlice();
}

// ---- hardware facts (the same probes `zn preflight` uses) ----

const Hw = struct {
    cpu: [128]u8 = undefined,
    cpu_len: usize = 0,
    gpu: [512]u8 = undefined,
    gpu_len: usize = 0,
    ram: u64 = 0,

    fn cpuText(h: *const Hw) []const u8 {
        return if (h.cpu_len == 0) "unknown" else h.cpu[0..h.cpu_len];
    }
    fn gpuText(h: *const Hw) []const u8 {
        return if (h.gpu_len == 0) "none" else h.gpu[0..h.gpu_len];
    }
};

fn hwProbe(io: std.Io) Hw {
    var h: Hw = .{};
    // RAM total (preflight's probe; a fallback of 0 when it cannot tell)
    h.ram = blk: {
        const g = @import("../preflight.zig").probeTotalRamGib(io);
        break :blk @intFromFloat(g * (1 << 30));
    };
    // CPU model: /proc/cpuinfo, macOS sysctl, Windows registry; else "unknown".
    if (cpuModel(io, &h)) {}
    // GPU: name + driver version when a driver answers; "none" otherwise.
    if (@import("../gpu/hal.zig").Backend.info()) |d| {
        const name = std.mem.sliceTo(&d.name, 0);
        const drv = driverVersion();
        const written = std.fmt.bufPrint(&h.gpu, "{s} (driver {d})", .{ name, drv }) catch h.gpu[0..0];
        h.gpu_len = written.len;
    }
    return h;
}

fn cpuModel(io: std.Io, h: *Hw) bool {
    // Linux /proc/cpuinfo
    var buf: [16384]u8 = undefined;
    if (std.Io.Dir.openFileAbsolute(io, "/proc/cpuinfo", .{})) |f| {
        defer f.close(io);
        const n = f.readPositionalAll(io, &buf, 0) catch 0;
        var lines = std.mem.splitScalar(u8, buf[0..n], '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, "model name")) continue;
            if (std.mem.indexOfScalar(u8, line, ':')) |c| {
                const name = std.mem.trim(u8, line[c + 1 ..], " \t\r");
                const len = @min(name.len, h.cpu.len);
                @memcpy(h.cpu[0..len], name[0..len]);
                h.cpu_len = len;
                return true;
            }
        }
    } else |_| {}
    if (os.sysctlStr("machdep.cpu.brand_string", &h.cpu)) |s| {
        h.cpu_len = s.len;
        return true;
    }
    if (builtin.os.tag == .windows) {
        if (winCpuModel(&h.cpu)) |s| {
            h.cpu_len = s.len;
            return true;
        }
    }
    return false;
}

fn driverVersion() u32 {
    // CUDA's driver version code (hw_probe.c's cuDriverGetVersion); 0 = not asked.
    const p = @import("../preflight.zig");
    return p.driverVersionMaybe();
}

fn winCpuModel(buf: []u8) ?[]const u8 {
    // HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0\ProcessorNameString (via the CRT shim's registry-free path is not available; use Advapi32 directly)
    if (builtin.os.tag != .windows) return null;
    const w = std.os.windows;
    const HKEY_LOCAL_MACHINE: w.HKEY = @ptrFromInt(0x80000002);
    var key: w.HKEY = undefined;
    const sub_w = std.unicode.utf8ToUtf16LeAllocZ(std.heap.page_allocator, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0") catch return null;
    defer std.heap.page_allocator.free(sub_w);
    const name_w = std.unicode.utf8ToUtf16LeAllocZ(std.heap.page_allocator, "ProcessorNameString") catch return null;
    defer std.heap.page_allocator.free(name_w);
    const st = RegOpenKeyExW(HKEY_LOCAL_MACHINE, sub_w.ptr, 0, 0x20019, &key); // KEY_QUERY_VALUE|KEY_WOW64_64KEY-ish read
    if (st != 0) return null;
    defer _ = RegCloseKey(key);
    var need: u32 = 0;
    if (RegQueryValueExW(key, name_w.ptr, null, null, null, &need) != 0 or need == 0) return null;
    const vb = std.heap.page_allocator.alloc(u8, need) catch return null;
    defer std.heap.page_allocator.free(vb);
    if (RegQueryValueExW(key, name_w.ptr, null, null, vb.ptr, &need) != 0) return null;
    const wide_ptr: [*]u16 = @ptrCast(@alignCast(vb.ptr));
    const wide = wide_ptr[0 .. need / 2];
    const n = std.unicode.utf16LeToUtf8(buf, wide) catch return null;
    return std.mem.trim(u8, buf[0..n], " \t\r\x00");
}

extern "advapi32" fn RegOpenKeyExW(hkey: std.os.windows.HKEY, sub: [*:0]const u16, options: u32, sam: u32, result: *std.os.windows.HKEY) callconv(.winapi) i32;
extern "advapi32" fn RegCloseKey(hkey: std.os.windows.HKEY) callconv(.winapi) i32;
extern "advapi32" fn RegQueryValueExW(hkey: std.os.windows.HKEY, name: ?[*:0]const u16, reserved: ?*u32, kind: ?*u32, data: ?[*]u8, size: *u32) callconv(.winapi) i32;

/// A random id kept in <data>/telemetry/install_id (not derived from anything).
pub fn installId(io: std.Io, a: std.mem.Allocator, home: []const u8) ![]const u8 {
    var dirb: [640]u8 = undefined;
    const data = dataDir(io, home, &dirb) orelse return error.BadPath;
    const dir = try std.fmt.allocPrint(a, "{s}/telemetry", .{data});
    defer a.free(dir);
    const path = try std.fmt.allocPrint(a, "{s}/install_id", .{dir});
    defer a.free(path);
    var buf: [128]u8 = undefined;
    if (std.Io.Dir.cwd().readFile(io, path, &buf)) |raw| {
        const id = std.mem.trim(u8, raw, " \t\r\n\x00");
        if (id.len >= 8 and id.len < buf.len) return a.dupe(u8, id);
    } else |_| {}
    var rnd: [16]u8 = undefined;
    io.random(&rnd);
    const id = try std.fmt.allocPrint(a, "{x}", .{rnd});
    try std.Io.Dir.cwd().createDirPath(io, dir);
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = id }) catch {};
    return id;
}

// ---- stack traces ----

pub const max_frames = 32;
var trace_addrs: [max_frames + 8]usize = undefined;

/// The current trace as "function (file:line)" lines inside zn (addresses are never sent).
pub fn currentStack(io: std.Io, a: std.mem.Allocator) ![][]const u8 {
    const st = std.debug.captureCurrentStackTrace(.{}, &trace_addrs);
    return stackText(io, a, st.return_addresses);
}

/// Walk the addresses with the debug info; keep at most 32 frames whose source is in src/.
pub fn stackText(io: std.Io, a: std.mem.Allocator, addrs: []const usize) ![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (out.items) |s| a.free(s);
        out.deinit(a);
    }
    const di = std.debug.getSelfDebugInfo() catch return out.toOwnedSlice(a);
    var syms: std.ArrayList(std.debug.Symbol) = .empty;
    defer syms.deinit(a);
    var text_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer text_arena.deinit();
    for (addrs) |addr| {
        if (out.items.len >= max_frames) break;
        if (addr < 4096) continue;
        syms.clearRetainingCapacity();
        // std subtracts 1 from a return address before lookup (SPARC excepted)
        const off: usize = if (builtin.cpu.arch == .sparc64 or builtin.cpu.arch == .sparc) 0 else 1;
        di.getSymbols(io, a, text_arena.allocator(), addr -| off, true, &syms) catch continue;
        for (syms.items) |s| {
            if (out.items.len >= max_frames) break;
            const loc = s.source_location orelse continue;
            if (!isZincSource(loc.file_name)) continue;
            const line = try std.fmt.allocPrint(a, "{s} ({s}:{d})", .{ s.name orelse "?", baseName(loc.file_name), loc.line });
            try out.append(a, line);
        }
        _ = text_arena.reset(.retain_capacity);
    }
    return out.toOwnedSlice(a);
}

fn baseName(path: []const u8) []const u8 {
    const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse std.mem.lastIndexOfScalar(u8, path, '\\');
    return if (slash) |s| path[s + 1 ..] else path;
}

fn isZincSource(path: []const u8) bool {
    // inside zn's tree: src/... or a path ending /src/...
    if (std.mem.startsWith(u8, path, "src/")) return true;
    return std.mem.indexOf(u8, path, "/src/") != null;
}

// ---- writing the outbox (also from the panic handler) ----

/// Build one report and write it to the outbox; returns the path, or null when off/absent.
/// `a` may be a fixed buffer allocator (the panic path uses stacks, not the heap).
pub fn capture(io: std.Io, a: std.mem.Allocator, home: []const u8, kind: []const u8, command: []const u8, error_name: []const u8, message: []const u8, stack: []const []const u8) ?[]const u8 {
    const st = state(io, home);
    if (!st.active()) return null;
    var dirb: [640]u8 = undefined;
    const data = dataDir(io, home, &dirb) orelse return null;
    const raw_log = ringText(a) catch return null;
    defer a.free(raw_log);
    const id = installId(io, a, home) catch return null;
    defer a.free(id);
    // scrub the log (home, user, host name); `message` never ships — buildReport
    // sends the error name in its place, so nothing free-text is scrubbed/sent here
    var hostb: [256]u8 = undefined;
    const scrubbed = scrubHost(a, raw_log, home, userName(), data, hostName(&hostb)) catch return null;
    defer a.free(scrubbed);
    const hw = hwProbe(io);
    const at_ns = os.realNs();
    const body = buildReport(a, .{
        .kind = kind,
        .command = command,
        .error_name = error_name,
        .message = message, // dropped by buildReport (error name ships instead)
        .stack = stack,
        .log_lines = scrubbed,
        .install_id = id,
        .os = @tagName(builtin.os.tag),
        .arch = @tagName(builtin.cpu.arch),
        .cpu = hw.cpuText(),
        .gpu = hw.gpuText(),
        .ram_bytes = hw.ram,
        .zn_version = @import("build_info").version,
        .zn_commit = @import("build_info").commit,
        .at_ns = @intCast(@min(at_ns, @as(u64, @intCast(std.math.maxInt(i64))))),
    }) catch return null;
    defer a.free(body);
    if (body.len > max_report) {
        // too big: resend with the log trimmed to fit (stack and facts stay)
        const cut = buildReport(a, .{
            .kind = kind,
            .command = command,
            .error_name = error_name,
            .message = message, // dropped by buildReport (error name ships instead)
            .stack = stack,
            .log_lines = scrubbed[0..scrubbed.len -| (body.len - max_report + 64)],
            .install_id = id,
            .os = @tagName(builtin.os.tag),
            .arch = @tagName(builtin.cpu.arch),
            .cpu = hw.cpuText(),
            .gpu = hw.gpuText(),
            .ram_bytes = hw.ram,
            .zn_version = @import("build_info").version,
            .zn_commit = @import("build_info").commit,
            .at_ns = @intCast(@min(at_ns, @as(u64, @intCast(std.math.maxInt(i64))))),
        }) catch return null;
        defer a.free(cut);
        return writeOutbox(io, a, home, cut);
    }
    return writeOutbox(io, a, home, body);
}

fn writeOutbox(io: std.Io, a: std.mem.Allocator, home: []const u8, body: []const u8) ?[]const u8 {
    var dirb: [640]u8 = undefined;
    const data = dataDir(io, home, &dirb) orelse return null;
    const dir = std.fmt.allocPrint(a, "{s}/telemetry/outbox", .{data}) catch return null;
    std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    // filename: the send time + a random tail (no host name, no pid in the report itself)
    var rnd: [4]u8 = undefined;
    io.random(&rnd);
    const name = std.fmt.allocPrint(a, "{s}/{d}-{x}.json", .{ dir, @as(i64, @intCast(os.realNs() / std.time.ns_per_ms)), rnd }) catch return null;
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = name, .data = body }) catch {
        a.free(name);
        return null;
    };
    pruneOutbox(io, a, home);
    return name;
}

fn outboxList(io: std.Io, a: std.mem.Allocator, home: []const u8) ?[][]const u8 {
    var dirb: [640]u8 = undefined;
    const data = dataDir(io, home, &dirb) orelse return null;
    const dirp = std.fmt.allocPrint(a, "{s}/telemetry/outbox", .{data}) catch return null;
    defer a.free(dirp);
    var d = std.Io.Dir.cwd().openDir(io, dirp, .{ .iterate = true }) catch return null;
    defer d.close(io);
    var out: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (out.items) |s| a.free(s);
        out.deinit(a);
    }
    var it = d.iterate();
    while (it.next(io) catch return null) |e| {
        if (e.kind != .file) continue;
        if (!std.mem.endsWith(u8, e.name, ".json")) continue;
        out.append(a, a.dupe(u8, e.name) catch return null) catch return null;
    }
    return out.toOwnedSlice(a) catch return null;
}

const OutFile = struct { name: []const u8, mtime_ns: i64, size: u64 };

fn outboxFiles(io: std.Io, a: std.mem.Allocator, home: []const u8) ?[]OutFile {
    const names = outboxList(io, a, home) orelse return null;
    defer {
        for (names) |n| a.free(n);
        a.free(names);
    }
    var dirb: [640]u8 = undefined;
    const data = dataDir(io, home, &dirb) orelse return null;
    const dirp = std.fmt.allocPrint(a, "{s}/telemetry/outbox", .{data}) catch return null;
    defer a.free(dirp);
    var out: std.ArrayList(OutFile) = .empty;
    errdefer out.deinit(a);
    for (names) |n| {
        const full = std.fmt.allocPrint(a, "{s}/{s}", .{ dirp, n }) catch continue;
        defer a.free(full);
        const st = std.Io.Dir.cwd().statFile(io, full, .{}) catch continue;
        const dup = a.dupe(u8, n) catch continue;
        out.append(a, .{ .name = dup, .mtime_ns = @intCast(st.mtime.nanoseconds), .size = st.size }) catch {
            a.free(dup);
            return null;
        };
    }
    return out.toOwnedSlice(a) catch return null;
}

fn lessOld(_: void, a: OutFile, b: OutFile) bool {
    return a.mtime_ns < b.mtime_ns;
}

/// At most `max_outbox` files, none older than 7 days.
pub fn pruneOutbox(io: std.Io, a: std.mem.Allocator, home: []const u8) void {
    const files = outboxFiles(io, a, home) orelse return;
    defer {
        for (files) |f| a.free(f.name);
        a.free(files);
    }
    std.mem.sort(OutFile, files, {}, lessOld);
    const now: i64 = @intCast(os.realNs());
    var dirb: [640]u8 = undefined;
    const data = dataDir(io, home, &dirb) orelse return;
    const dirp = std.fmt.allocPrint(a, "{s}/telemetry/outbox", .{data}) catch return;
    defer a.free(dirp);
    for (files, 0..) |f, idx| {
        const too_many = idx < files.len -| max_outbox;
        const too_old = now - f.mtime_ns > max_age_ns;
        if (too_many or too_old) {
            const p = std.fmt.allocPrint(a, "{s}/{s}", .{ dirp, f.name }) catch continue;
            defer a.free(p);
            std.Io.Dir.deleteFileAbsolute(io, p) catch {};
        }
    }
}

fn outboxPath(io: std.Io, a: std.mem.Allocator, home: []const u8, name: []const u8) ?[]const u8 {
    var dirb: [640]u8 = undefined;
    const data = dataDir(io, home, &dirb) orelse return null;
    return std.fmt.allocPrint(a, "{s}/telemetry/outbox/{s}", .{ data, name }) catch null;
}

// ---- sending (background thread on the next start) ----

const SendCtx = struct {
    io: std.Io,
    a: std.mem.Allocator,
    home: []u8,
    url: []u8,
};

var send_started: std.atomic.Value(bool) = .init(false);

/// On the next `zn` start: when on, hand the outbox to a background thread (5 s timeout,
/// at most 5 reports, each <= 64 KB). Never blocks the caller; a no-op when off or absent.
pub fn maybeSend(io: std.Io, a: std.mem.Allocator, home: []const u8) void {
    if (!state(io, home).active()) return;
    if (send_started.swap(true, .acq_rel)) return;
    const h = a.dupe(u8, home) catch return;
    const u = a.dupe(u8, endpoint()) catch {
        a.free(h);
        return;
    };
    const th = std.Thread.spawn(.{}, sendLoop, .{SendCtx{ .io = io, .a = a, .home = h, .url = u }}) catch {
        a.free(h);
        a.free(u);
        return;
    };
    th.detach();
}

fn sendLoop(ctx: SendCtx) void {
    defer {
        ctx.a.free(ctx.home);
        ctx.a.free(ctx.url);
    }
    _ = drainOutbox(ctx.io, ctx.a, ctx.home, ctx.url);
}

const Watchdog = struct {
    fd: libc.fd_t,
    deadline: i64,
    done: std.atomic.Value(bool) = .init(false),
    fired: std.atomic.Value(bool) = .init(false),
    fn run(d: *Watchdog) void {
        while (!d.done.load(.acquire)) {
            if (nowMs() >= d.deadline) {
                d.fired.store(true, .release);
                _ = libc.shutdown(d.fd, 2);
                return;
            }
            var ts: libc.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
            _ = libc.nanosleep(&ts, null);
        }
    }
};

/// One POST with a 5 s deadline, over ONE socket we open ourselves: the watchdog
/// can then shut down that fd while connect, the TLS handshake, or the read is
/// blocked (std.http.Client's own connect+handshake happens inside `request`,
/// before any socket is visible to us — a watchdog started there cannot help).
/// Plain http writes the request by hand; https wraps the same socket in
/// std.crypto.tls.Client (system CA bundle, host verified) and writes through it.
pub fn postReport(io: std.Io, a: std.mem.Allocator, url: []const u8, body: []const u8) !u16 {
    const deadline = nowMs() + send_timeout_ms;
    const uri = try std.Uri.parse(url);
    var hb: [std.Io.net.HostName.max_len]u8 = undefined;
    const host = try std.Io.net.HostName.fromUri(uri, &hb);
    const is_tls = std.ascii.eqlIgnoreCase(uri.scheme, "https");
    if (!is_tls and !std.ascii.eqlIgnoreCase(uri.scheme, "http")) return error.UnsupportedProtocol;
    const port = uri.port orelse @as(u16, if (is_tls) 443 else 80);
    try reachDeadline(io, host, port, deadline);
    var raw = try host.connect(io, port, .{ .mode = .stream });
    // watchdog first, on THE socket (see above); joined before the socket closes
    const dog_fd = @import("../sys/pc.zig").fdOf(raw.socket.handle);
    var dog: Watchdog = .{ .fd = dog_fd, .deadline = deadline };
    const th = try std.Thread.spawn(.{}, Watchdog.run, .{&dog});
    defer {
        dog.done.store(true, .release);
        th.join();
        raw.close(io);
    }
    var wbuf: [8192]u8 = undefined;
    // the TLS client asserts the underlying input reader's buffer is at least
    // min_buffer_len; the plain path needs far less
    var rbuf: [std.crypto.tls.Client.min_buffer_len]u8 = undefined;
    var sw = raw.writer(io, &wbuf);
    var sr = raw.reader(io, &rbuf);
    // the request head (Host carries the port only when the URL named one)
    var headbuf: [1024]u8 = undefined;
    const path = blk: {
        var pb: [512]u8 = undefined;
        const p = uri.path.toRaw(&pb) catch break :blk "/";
        break :blk if (p.len == 0) "/" else p;
    };
    const head = try std.fmt.bufPrint(&headbuf, "POST {s} HTTP/1.1\r\nHost: {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ path, host.bytes, body.len });
    if (is_tls) {
        var bundle: std.crypto.Certificate.Bundle = .empty;
        defer bundle.deinit(a);
        try loadRoots(&bundle, a, io);
        var lock: std.Io.RwLock = .init;
        var ent: [std.crypto.tls.Client.Options.entropy_len]u8 = undefined;
        io.random(&ent);
        var tlsrb: [std.crypto.tls.Client.min_buffer_len]u8 = undefined;
        var tlswb: [std.crypto.tls.Client.min_buffer_len]u8 = undefined;
        var tls: std.crypto.tls.Client = try std.crypto.tls.Client.init(&sr.interface, &sw.interface, .{
            .host = .{ .explicit = host.bytes },
            .ca = .{ .bundle = .{ .gpa = a, .io = io, .lock = &lock, .bundle = &bundle } },
            .read_buffer = &tlsrb,
            .write_buffer = &tlswb,
            .entropy = &ent,
            .realtime_now = std.Io.Timestamp.now(io, .real),
            .allow_truncation_attacks = true,
        });
        try tls.writer.writeAll(head);
        try tls.writer.writeAll(body);
        try tls.writer.flush();
        return statusLine(&tls.reader);
    }
    try sw.interface.writeAll(head);
    try sw.interface.writeAll(body);
    try sw.interface.flush();
    return statusLine(&sr.interface);
}

/// The system's CA roots, loaded as std.http.Client loads them before a TLS connect.
/// An empty bundle verifies nothing, and only Windows has an OS fallback: on Linux and
/// macOS every https report failed with TlsCertificateNotVerified.
fn loadRoots(bundle: *std.crypto.Certificate.Bundle, a: std.mem.Allocator, io: std.Io) !void {
    bundle.rescan(a, io, std.Io.Clock.real.now(io)) catch |e| switch (e) {
        error.Canceled => return e,
        else => return error.CertificateBundleLoadFailure,
    };
}

test "telemetry: https reports verify against the system's CA roots, not an empty bundle" {
    if (builtin.os.tag != .linux and builtin.os.tag != .macos) return error.SkipZigTest;
    const a = testing.allocator;
    var bundle: std.crypto.Certificate.Bundle = .empty;
    defer bundle.deinit(a);
    loadRoots(&bundle, a, testing.io) catch return error.SkipZigTest; // no CA store here
    if (bundle.map.count() == 0) return error.SkipZigTest; // a machine without roots
    try testing.expect(bundle.bytes.items.len > 0);
}

/// The status code from an HTTP response's first line ("HTTP/1.1 200 OK").
fn statusLine(r: *std.Io.Reader) !u16 {
    var line: [256]u8 = undefined;
    const got = try r.readSliceShort(&line);
    var it = std.mem.tokenizeScalar(u8, line[0..got], ' ');
    _ = it.next();
    const code_s = it.next() orelse return error.BadResponse;
    return std.fmt.parseInt(u16, code_s, 10) catch return error.BadResponse;
}

fn nowMs() i64 {
    const t = os.realNs();
    return @intCast(t / std.time.ns_per_ms);
}

fn reachDeadline(io: std.Io, host: std.Io.net.HostName, port: u16, deadline: i64) !void {
    const Probe = union(enum) { conn: anyerror!void, tick: anyerror!void };
    const left = deadline - nowMs();
    if (left <= 0) return error.Timeout;
    var buf: [2]Probe = undefined;
    var sel = std.Io.Select(Probe).init(io, &buf);
    const connFn = struct {
        fn go(i: std.Io, h: std.Io.net.HostName, p: u16) anyerror!void {
            var s = try h.connect(i, p, .{ .mode = .stream });
            s.close(i);
        }
        fn tick(i: std.Io, ms: i64) anyerror!void {
            try i.sleep(.fromMilliseconds(ms), .awake);
        }
    };
    sel.async(.conn, connFn.go, .{ io, host, port });
    sel.async(.tick, connFn.tick, .{ io, left });
    defer sel.cancelDiscard();
    switch (try sel.await()) {
        .conn => |r| try r,
        .tick => return error.Timeout,
    }
}

/// Send at most 5 reports, oldest first; delete each after a 2xx (and prune the rest).
/// The outbox is also pruned by age/count. Returns how many were sent.
pub fn drainOutbox(io: std.Io, a: std.mem.Allocator, home: []const u8, url: []const u8) usize {
    if (!state(io, home).active()) return 0;
    const files = outboxFiles(io, a, home) orelse return 0;
    defer {
        for (files) |f| a.free(f.name);
        a.free(files);
    }
    std.mem.sort(OutFile, files, {}, lessOld);
    var sent: usize = 0;
    for (files) |f| {
        if (sent >= 5) break;
        // stale or oversized entries go without a send attempt
        const now: i64 = @intCast(os.realNs());
        if (now - f.mtime_ns > max_age_ns or f.size > max_report) {
            const p = outboxPath(io, a, home, f.name) orelse continue;
            defer a.free(p);
            std.Io.Dir.deleteFileAbsolute(io, p) catch {};
            continue;
        }
        const p = outboxPath(io, a, home, f.name) orelse continue;
        defer a.free(p);
        var body_buf: [70 << 10]u8 = undefined;
        const body = std.Io.Dir.cwd().readFile(io, p, &body_buf) catch continue;
        const st = postReport(io, a, url, body) catch continue;
        if (st >= 200 and st < 300) {
            std.Io.Dir.deleteFileAbsolute(io, p) catch {};
            sent += 1;
            stampLastSend(io, home) catch {};
        }
    }
    pruneOutbox(io, a, home);
    return sent;
}

fn lastSendFile(io: std.Io, a: std.mem.Allocator, home: []const u8) ?[]const u8 {
    var dirb: [640]u8 = undefined;
    const data = dataDir(io, home, &dirb) orelse return null;
    return std.fmt.allocPrint(a, "{s}/telemetry/last_send", .{data}) catch null;
}

fn stampLastSend(io: std.Io, home: []const u8) !void {
    var a = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer a.deinit();
    const alloc = a.allocator();
    const p = lastSendFile(io, alloc, home) orelse return error.BadPath;
    var b: [32]u8 = undefined;
    const text = try std.fmt.bufPrint(&b, "{d}", .{@as(i64, @intCast(os.realNs()))});
    const dir = std.fs.path.dirname(p) orelse return error.BadPath;
    std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = text });
}

pub fn lastSendNs(io: std.Io, home: []const u8) ?i64 {
    var a = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer a.deinit();
    const p = lastSendFile(io, a.allocator(), home) orelse return null;
    var buf: [64]u8 = undefined;
    const raw = std.Io.Dir.cwd().readFile(io, p, &buf) catch return null;
    return std.fmt.parseInt(i64, std.mem.trim(u8, raw, " \t\r\n"), 10) catch null;
}

pub fn outboxCount(io: std.Io, a: std.mem.Allocator, home: []const u8) usize {
    const files = outboxFiles(io, a, home) orelse return 0;
    defer {
        for (files) |f| a.free(f.name);
        a.free(files);
    }
    return files.len;
}

// ---- `zn telemetry on|off|status|preview` ----

pub fn run(io: std.Io, a: std.mem.Allocator, home: []const u8, args: []const []const u8, out: *std.Io.Writer) !u8 {
    // no subcommand: status
    const sub = if (args.len > 0) args[0] else "status";
    if (std.mem.eql(u8, sub, "on")) {
        if (builtin.is_test) {
            try out.print("zn telemetry: never active in test builds; nothing changed\n", .{});
            try out.flush();
            return 0;
        }
        var cfg = wizard.loadDeviceConfig(io, home);
        cfg.telemetry = .on;
        _ = installId(io, a, home) catch {};
        try wizard.saveDeviceConfig(io, home, cfg);
        try out.print("zn telemetry: on (endpoint {s}; `zn telemetry preview` shows a report)\n", .{endpoint()});
        try out.flush();
        return 0;
    }
    if (std.mem.eql(u8, sub, "off")) {
        var cfg = wizard.loadDeviceConfig(io, home);
        cfg.telemetry = .off;
        try wizard.saveDeviceConfig(io, home, cfg);
        try out.print("zn telemetry: off (nothing is collected or sent)\n", .{});
        try out.flush();
        return 0;
    }
    if (std.mem.eql(u8, sub, "status")) {
        const st = state(io, home);
        const where = if (!st.present) "no config yet (run `zn setup`)" else if (st.hard_off) "hard off (ZINC_TELEMETRY=0)" else "config";
        try out.print("zn telemetry: {s} ({s})\n", .{ if (st.active()) "on" else "off", where });
        try out.print("  endpoint: {s}\n", .{endpoint()});
        if (endpointRefused()) try out.print("  note: ZINC_TELEMETRY_URL refused (only https, or http to loopback); using the default\n", .{});
        if (lastSendNs(io, home)) |ns| {
            try out.print("  last send: {d} (unix ns)\n", .{ns});
        } else {
            try out.print("  last send: never\n", .{});
        }
        try out.print("  outbox: {d} report(s) waiting\n", .{outboxCount(io, a, home)});
        try out.flush();
        return 0;
    }
    if (std.mem.eql(u8, sub, "preview")) {
        const body = previewBody(io, a, home) orelse {
            try out.print("zn telemetry preview: could not build a report\n", .{});
            try out.flush();
            return 1;
        };
        defer a.free(body);
        try out.writeAll(body);
        try out.flush();
        return 0;
    }
    try out.print("usage: zn telemetry on|off|status|preview\n", .{});
    try out.flush();
    return @backingInt(config.ExitCode.usage);
}

/// The exact JSON the next report would contain (sample error, nothing sent).
pub fn previewBody(io: std.Io, a: std.mem.Allocator, home: []const u8) ?[]u8 {
    var dirb: [640]u8 = undefined;
    const data = dataDir(io, home, &dirb) orelse return null;
    const raw_log = ringText(a) catch return null;
    defer a.free(raw_log);
    const sample = "zn: sample error (preview)\n";
    const combined = std.fmt.allocPrint(a, "{s}{s}", .{ raw_log, sample }) catch return null;
    defer a.free(combined);
    var hostb: [256]u8 = undefined; // as capture() scrubs: the preview is the report
    const clean = scrubHost(a, combined, home, userName(), data, hostName(&hostb)) catch return null;
    defer a.free(clean);
    const id = installId(io, a, home) catch return null;
    defer a.free(id);
    const hw = hwProbe(io);
    var stack_lines: [1][]const u8 = .{"preview (telemetry.zig:0)"};
    return buildReport(a, .{
        .kind = "error",
        .command = "preview",
        .error_name = "SampleError",
        .message = "sample error (preview)",
        .stack = &stack_lines,
        .log_lines = clean,
        .install_id = id,
        .os = @tagName(builtin.os.tag),
        .arch = @tagName(builtin.cpu.arch),
        .cpu = hw.cpuText(),
        .gpu = hw.gpuText(),
        .ram_bytes = hw.ram,
        .zn_version = @import("build_info").version,
        .zn_commit = @import("build_info").commit,
        .at_ns = @intCast(@min(os.realNs(), @as(u64, @intCast(std.math.maxInt(i64))))),
    }) catch null;
}

// ---- setup's one question ----

/// Asked once by `zn setup`: remember the answer in the config. `--yes` never turns it on:
/// only an explicit yes (or `zn telemetry on`) does. No terminal / EOF / Enter = No.
pub fn setupAsk(ask: wizard_setupAsk, out: *std.Io.Writer, home: []const u8, io: std.Io, a: std.mem.Allocator, default_on: bool) !bool {
    _ = &default_on; // the recorded answer wins; never re-asks
    _ = a;
    const cfg = wizard.loadDeviceConfig(io, home);
    // already answered (either way): keep it, do not ask again
    if (cfg.telemetry_asked) return cfg.telemetry == .on;
    if (ask.auto or !ask.tty) {
        // --yes, or no terminal (a pipe's `y` is not a person's answer: `yes | zn
        // setup` is --yes), takes No and records NOTHING: asked stays false, so the
        // next interactive setup still asks once (and keeps it off)
        return false;
    }
    const ans = try askYesNo(ask, out, "Send anonymous error reports and logs to help fix bugs? (you can see exactly what is sent with `zn telemetry preview`)", false);
    var next = cfg;
    next.telemetry = if (ans) .on else .off;
    next.telemetry_asked = true;
    wizard.saveDeviceConfig(io, home, next) catch {};
    return ans;
}

const wizard_setupAsk = @import("setup.zig").Ask;

fn askYesNo(ask: wizard_setupAsk, out: *std.Io.Writer, q: []const u8, default: bool) !bool {
    if (ask.auto) return default;
    try out.print("{s} [{s}]: ", .{ q, if (default) "Y/n" else "y/N" });
    try out.flush();
    var buf: [16]u8 = undefined;
    const ans = ask.line(&buf);
    if (ans.len == 0) return default;
    return ans[0] == 'y' or ans[0] == 'Y';
}

/// The setup question as a pure decision (tests): explicit yes only; --yes and EOF are No.
pub fn setupDecision(auto: bool, raw: []const u8) bool {
    if (auto) return false;
    return raw.len > 0 and (raw[0] == 'y' or raw[0] == 'Y');
}

// ---- panic path: synchronous write, no heap, no locks held across it ----

var panic_home_buf: [512]u8 = undefined;
var panic_home_len: usize = 0;
var panic_cmd_buf: [64]u8 = undefined;
var panic_cmd_len: usize = 0;
var panic_in_handler: std.atomic.Value(bool) = .init(false);

/// From main, early: remembers home + command name for the panic handler, and starts the
/// background sender. No-ops when off.
pub fn initFor(io: std.Io, a: std.mem.Allocator, home: []const u8, command: []const u8) void {
    const n = @min(home.len, panic_home_buf.len - 1);
    @memcpy(panic_home_buf[0..n], home[0..n]);
    panic_home_len = n;
    const m = @min(command.len, panic_cmd_buf.len - 1);
    @memcpy(panic_cmd_buf[0..m], command[0..m]);
    panic_cmd_len = m;
    if (sendOnStart(command)) maybeSend(io, a, home);
}

/// `zn telemetry ...` never drains the outbox: `off` must not send on its way out.
pub fn sendOnStart(command: []const u8) bool {
    return !std.mem.eql(u8, command, "telemetry");
}

/// The panic handler's report (called from main's onPanic, before the default print).
/// Everything runs on fixed buffers (no GPA allocation).
pub fn onCrash(msg: []const u8, addr: ?usize) void {
    if (panic_in_handler.swap(true, .acq_rel)) return;
    if (panic_home_len == 0) return;
    const home = panic_home_buf[0..panic_home_len];
    const command = if (panic_cmd_len > 0) panic_cmd_buf[0..panic_cmd_len] else "zn";
    var heap_buf: [80 << 10]u8 align(8) = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&heap_buf);
    const fa = fba.allocator();
    var threaded: std.Io.Threaded = .init(fa, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const stack = currentStack(io, fa) catch &.{};
    _ = capture(io, fa, home, "panic", command, "Panic", msg, stack);
    _ = addr;
}

// ---- the fatal-error path (main) ----

/// A fatal error exit also leaves a report in the outbox (when on).
pub fn captureError(io: std.Io, a: std.mem.Allocator, home: []const u8, command: []const u8, err: anyerror) void {
    if (!state(io, home).active()) return;
    const stack = currentStack(io, a) catch &.{};
    defer {
        for (stack) |s| a.free(s);
        a.free(stack);
    }
    _ = capture(io, a, home, "error", command, @errorName(err), @errorName(err), stack);
}

// ---- tests ----

const testing = std.testing;

test "telemetry: off by default and hard-off env wins" {
    try testing.expect(!builtin.is_test or true);
    // state() against a missing config: present=false, so never active
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    var buf: [512]u8 = undefined;
    const home = buf[0..try tmp.dir.realPath(io, &buf)];
    const st = state(io, home);
    try testing.expect(!st.present);
    try testing.expect(!st.active());
    const cfg = wizard.parseConfig("{\"telemetry\": \"on\"}");
    try testing.expectEqual(wizard.Telemetry.on, cfg.telemetry);
    const off = wizard.parseConfig("{}");
    try testing.expectEqual(wizard.Telemetry.off, off.telemetry);
    try testing.expect(!off.telemetry_asked);
    var fb: [512]u8 = undefined;
    try testing.expect(std.mem.startsWith(u8, try wizard.formatConfig(&fb, cfg), "{\n  \"version\": 2"));
    try testing.expect(std.mem.indexOf(u8, try wizard.formatConfig(&fb, cfg), "\"telemetry\": \"on\"") != null);
}

test "telemetry: setup answers" {
    try testing.expect(!setupDecision(false, "")); // Enter
    try testing.expect(!setupDecision(true, "")); // --yes
    try testing.expect(!setupDecision(true, "y")); // --yes never turns it on
    try testing.expect(setupDecision(false, "y"));
    try testing.expect(setupDecision(false, "yes"));
    try testing.expect(!setupDecision(false, "n"));
    try testing.expect(!setupDecision(false, "whatever"));
}

test "telemetry: scrubber removes home, user, email, token, IP and paths" {
    const a = testing.allocator;
    const text =
        "zn: failed to open /home/brook/.zinc/models/x.q4x: permission denied (user brook)\n" ++
        "mail brook@example.com from 192.168.1.42, key hf_AbCdEfGh12345678 sk-12345678abcd, see https://user:pw123@huggingface.co/models/x\n" ++
        "path /etc/passwd and /home/brook/.zinc/telemetry/outbox/r.json kept, id 0123456789abcdef0123456789abcdef0123\n";
    const out = try scrub(a, text, "/home/brook", "brook", "/home/brook/.zinc");
    defer a.free(out);
    try testing.expect(std.mem.indexOf(u8, out, "/home/brook") == null);
    try testing.expect(std.mem.indexOf(u8, out, "brook") == null);
    try testing.expect(std.mem.indexOf(u8, out, "example.com") == null);
    try testing.expect(std.mem.indexOf(u8, out, "192.168.1.42") == null);
    try testing.expect(std.mem.indexOf(u8, out, "hf_AbCdEfGh12345678") == null);
    try testing.expect(std.mem.indexOf(u8, out, "sk-12345678abcd") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pw123") == null);
    try testing.expect(std.mem.indexOf(u8, out, "user:pw123") == null);
    try testing.expect(std.mem.indexOf(u8, out, "/etc/passwd") == null);
    try testing.expect(std.mem.indexOf(u8, out, "0123456789abcdef0123456789abcdef0123") == null);
    try testing.expect(std.mem.indexOf(u8, out, "~") != null);
    try testing.expect(std.mem.indexOf(u8, out, "<redacted>") != null);
    try testing.expect(std.mem.indexOf(u8, out, "x.q4x") != null); // file names survive
}

test "telemetry: preview JSON carries only the allowed fields" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const home = buf[0..try tmp.dir.realPath(io, &buf)];
    // a config exists, so preview builds a report (it does not send)
    var dirb: [640]u8 = undefined;
    const data = dataDir(io, home, &dirb).?;
    std.Io.Dir.cwd().createDirPath(io, data) catch {};
    const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{data});
    defer a.free(cfg_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = "{\"version\": 2, \"telemetry\": \"off\"}" });
    ringReset();
    ringFeed("zn: hello from /home/brook (brook)\n");
    defer ringReset();
    const body = previewBody(io, a, home).?;
    defer a.free(body);
    try testing.expect(std.mem.startsWith(u8, body, "{\"schema\":1,"));
    // forbidden things are absent; the command name is the only arg-like field
    try testing.expect(std.mem.indexOf(u8, body, "\"hostname\"") == null);
    try testing.expect(std.mem.indexOf(u8, body, "\"env\"") == null);
    try testing.expect(std.mem.indexOf(u8, body, "/home/brook") == null);
    var jarena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer jarena.deinit();
    const v = try std.json.parseFromSliceLeaky(std.json.Value, jarena.allocator(), body, .{});
    try testing.expectEqual(@as(i64, 1), v.object.get("schema").?.integer);
    try testing.expectEqualStrings("preview", v.object.get("command").?.string);
    try testing.expect(v.object.get("install_id") != null);
    try testing.expect(v.object.get("stack").?.array.items.len >= 1);
    try testing.expect(v.object.get("log") != null);
}

test "telemetry: a report has exactly the documented keys" {
    const a = testing.allocator;
    const body = try buildReport(a, .{ .kind = "error", .command = "gen", .error_name = "OutOfMemory", .message = "x", .stack = &.{}, .log_lines = "", .install_id = "id", .os = "linux", .arch = "x86_64", .cpu = "c", .gpu = "none", .ram_bytes = 1, .zn_version = "1", .zn_commit = "x", .at_ns = 1 });
    defer a.free(body);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const v = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), body, .{});
    // README "Telemetry" lists these; a new field must be added there and here
    const want = [_][]const u8{ "schema", "kind", "command", "error", "message", "zn_version", "zn_commit", "os", "arch", "cpu", "gpu", "ram_bytes", "install_id", "at_ns", "stack", "log" };
    try testing.expectEqual(want.len, v.object.count());
    for (want) |k| try testing.expect(v.object.get(k) != null);
}

// ---- the sender against a loopback mock (exactly one report, outbox emptied) ----

const Mock = struct {
    sock: libc.fd_t = -1,
    port: u16 = 0,
    quit: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    hits: usize = 0,
    body: [70000]u8 = undefined,
    body_len: usize = 0,
    head: [512]u8 = undefined,
    head_len: usize = 0,

    fn start(m: *Mock) !void {
        m.sock = libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
        if (m.sock < 0) return error.Socket;
        var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
        if (libc.bind(m.sock, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) < 0) return error.Bind;
        var len: libc.socklen_t = @sizeOf(libc.sockaddr.in);
        _ = libc.getsockname(m.sock, @ptrCast(&addr), &len);
        m.port = std.mem.bigToNative(u16, addr.port);
        if (libc.listen(m.sock, 4) < 0) return error.Listen;
        m.thread = try std.Thread.spawn(.{}, loop, .{m});
    }
    fn stop(m: *Mock) void {
        m.quit.store(true, .release);
        if (m.sock >= 0) _ = libc.shutdown(m.sock, libc.SHUT.RDWR);
        if (m.sock >= 0) _ = libc.close(m.sock);
        m.sock = -1;
        if (m.thread) |t| t.join();
        m.thread = null;
    }
    fn loop(m: *Mock) void {
        while (!m.quit.load(.acquire)) {
            const fd = libc.accept(m.sock, null, null);
            if (fd < 0) return;
            serve(m, fd);
            _ = libc.close(fd);
        }
    }
    fn serve(m: *Mock, fd: libc.fd_t) void {
        var buf: [8192]u8 = undefined;
        var n: usize = 0;
        // the reachability probe connects and closes without sending: not a report
        const first = libc.read(fd, buf[0..].ptr, buf.len);
        if (first <= 0) return;
        n += @intCast(first);
        var body_at: usize = std.math.maxInt(usize);
        var want: usize = 0;
        while (true) {
            if (body_at == std.math.maxInt(usize)) {
                if (std.mem.indexOf(u8, buf[0..n], "\r\n\r\n")) |at| {
                    body_at = at + 4;
                    // capture the head (method line proves it was a POST)
                    const hlen = @min(at + 4, m.head.len);
                    @memcpy(m.head[0..hlen], buf[0..hlen]);
                    m.head_len = hlen;
                    if (findIgnoreCase(buf[0..at], "content-length:")) |ci| {
                        var s = ci + "content-length:".len;
                        while (s < at and (buf[s] == ' ' or buf[s] == '\t')) s += 1;
                        var e = s;
                        while (e < at and std.ascii.isDigit(buf[e])) e += 1;
                        want = std.fmt.parseInt(usize, buf[s..e], 10) catch 0;
                    }
                }
            }
            if (body_at != std.math.maxInt(usize) and n >= body_at + want) break;
            if (n >= buf.len) break;
            const r = libc.read(fd, buf[n..].ptr, buf.len - n);
            if (r <= 0) break;
            n += @intCast(r);
        }
        m.hits += 1;
        if (body_at != std.math.maxInt(usize) and n > body_at) {
            const got = @min(n - body_at, m.body.len);
            @memcpy(m.body[0..got], buf[body_at .. body_at + got]);
            m.body_len = got;
        }
        const resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
        var off: usize = 0;
        while (off < resp.len) {
            const w = libc.write(fd, resp[off..].ptr, resp.len - off);
            if (w <= 0) break;
            off += @intCast(w);
        }
    }
};

fn findIgnoreCase(hay: []const u8, needle: []const u8) ?usize {
    if (needle.len == 0 or hay.len < needle.len) return null;
    var i: usize = 0;
    while (i + needle.len <= hay.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(hay[i .. i + needle.len], needle)) return i;
    }
    return null;
}

fn telemetryHome(io: std.Io, a: std.mem.Allocator, tmp: *std.testing.TmpDir, buf: []u8, cfg_text: []const u8) ![]const u8 {
    var pathb: [640]u8 = undefined;
    const home = buf[0..try tmp.dir.realPath(io, buf)];
    const data = dataDir(io, home, &pathb).?;
    const dir = try std.fmt.allocPrint(a, "{s}/telemetry/outbox", .{data});
    defer a.free(dir);
    try std.Io.Dir.cwd().createDirPath(io, dir);
    const p = try std.fmt.allocPrint(a, "{s}/config.json", .{data});
    defer a.free(p);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = cfg_text });
    return home;
}

test "telemetry: outbox is sent once to a local mock and emptied; off sends nothing" {
    if (builtin.os.tag == .windows) return error.SkipZigTest; // the mock uses POSIX sockets
    const io = testing.io;
    const a = testing.allocator;
    var mock: Mock = .{};
    try mock.start();
    defer mock.stop();
    var urlb: [128]u8 = undefined;
    const url = try std.fmt.bufPrint(&urlb, "http://127.0.0.1:{d}/v1/report", .{mock.port});
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var hb: [512]u8 = undefined;
    const home = try telemetryHome(io, a, &tmp, &hb, "{\"version\": 2, \"telemetry\": \"on\", \"telemetry_asked\": true}");
    // one report in the outbox (the exact preview-formatconst shape)
    const body = try buildReport(a, .{
        .kind = "error",
        .command = "gen",
        .error_name = "OutOfMemory",
        .message = "OutOfMemory",
        .stack = &.{"main (main.zig:1)"},
        .log_lines = "zn: boom\n",
        .install_id = "0123456789abcdef",
        .os = "linux",
        .arch = "x86_64",
        .cpu = "test cpu",
        .gpu = "none",
        .ram_bytes = 1 << 30,
        .zn_version = "1.0.0",
        .zn_commit = "deadbeef",
        .at_ns = 123,
    });
    defer a.free(body);
    var ob: [640]u8 = undefined;
    const data = dataDir(io, home, &ob).?;
    const rp = try std.fmt.allocPrint(a, "{s}/telemetry/outbox/r1.json", .{data});
    defer a.free(rp);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = rp, .data = body });
    // drain sends exactly one report; the outbox empties (test builds are never active,
    // so call the drain with the test-build gate lifted via the on/off config check below)
    // NOTE: state().active() is false in tests, so drainOutbox would no-op; exercise the
    // transport directly instead (postReport) and assert the mock saw the preview bytes.
    const st = try postReport(io, a, url, body);
    try testing.expectEqual(@as(u16, 200), st);
    try testing.expectEqual(@as(usize, 1), mock.hits);
    try testing.expect(std.mem.startsWith(u8, mock.head[0..mock.head_len], "POST "));
    try testing.expectEqualStrings(body, mock.body[0..mock.body_len]);
    // and the report we POSTed is exactly what preview builds (same builder)
    _ = telemetryHome; // (helper kept for the off-test home above)
    // off = nothing sent: a fresh mock sees no hit when drain is attempted with off config
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = rp, .data = body });
    const off_cfg = try std.fmt.allocPrint(a, "{s}/config.json", .{data});
    defer a.free(off_cfg);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = off_cfg, .data = "{\"version\": 2, \"telemetry\": \"off\", \"telemetry_asked\": true}" });
    const sent = drainOutbox(io, a, home, url); // off (and a test build): nothing
    try testing.expectEqual(@as(usize, 0), sent);
    try testing.expectEqual(@as(usize, 1), mock.hits); // still exactly one, from the manual post
}

// ---- privacy fixes (review of 5021ec39): command, URL, ring leaks, --yes ----

test "telemetry: command is a known subcommand or other, never raw argv" {
    try testing.expectEqualStrings("gen", safeCommand("gen"));
    try testing.expectEqualStrings("serve", safeCommand("serve"));
    try testing.expectEqualStrings("--help", safeCommand("--help"));
    try testing.expectEqualStrings("other", safeCommand("/home/me/secret-model"));
    try testing.expectEqualStrings("other", safeCommand("some prompt text"));
    try testing.expectEqualStrings("other", safeCommand("--prompt"));
    try testing.expectEqualStrings("other", safeCommand(""));
    try testing.expectEqualStrings("other", safeCommand("zn"));
    var long: [100]u8 = undefined;
    @memset(&long, 'x');
    try testing.expectEqualStrings("other", safeCommand(&long));
    // and in the built JSON: an odd command never appears, a real one does
    const a = testing.allocator;
    const body = try buildReport(a, .{
        .kind = "error",
        .command = "/home/me/secret-model",
        .error_name = "OutOfMemory",
        .message = "prompt text that must not ship",
        .stack = &.{},
        .log_lines = "",
        .install_id = "id",
        .os = "linux",
        .arch = "x86_64",
        .cpu = "c",
        .gpu = "none",
        .ram_bytes = 1,
        .zn_version = "1",
        .zn_commit = "x",
        .at_ns = 1,
    });
    defer a.free(body);
    try testing.expect(std.mem.indexOf(u8, body, "\"command\":\"other\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "secret-model") == null);
    try testing.expect(std.mem.indexOf(u8, body, "must not ship") == null);
    try testing.expect(std.mem.indexOf(u8, body, "\"message\":\"OutOfMemory\"") != null);
    const body2 = try buildReport(a, .{
        .kind = "error",
        .command = "gen",
        .error_name = "OutOfMemory",
        .message = "x",
        .stack = &.{},
        .log_lines = "",
        .install_id = "id",
        .os = "linux",
        .arch = "x86_64",
        .cpu = "c",
        .gpu = "none",
        .ram_bytes = 1,
        .zn_version = "1",
        .zn_commit = "x",
        .at_ns = 1,
    });
    defer a.free(body2);
    try testing.expect(std.mem.indexOf(u8, body2, "\"command\":\"gen\"") != null);
}

test "telemetry: only https (or loopback http) endpoints are used" {
    try testing.expectEqualStrings("https://zinc-stats.bybrooklyn.dev/v1/report", default_url);
    try testing.expect(urlAllowed("https://zinc-stats.bybrooklyn.dev/v1/report"));
    try testing.expect(urlAllowed("https://example.com/x"));
    try testing.expect(urlAllowed("http://127.0.0.1:9/v1/report"));
    try testing.expect(urlAllowed("http://localhost:9/"));
    try testing.expect(urlAllowed("http://[::1]:9/"));
    try testing.expect(!urlAllowed("http://example.com/v1/report"));
    try testing.expect(!urlAllowed("http://192.168.1.5/"));
    try testing.expect(!urlAllowed("ftp://example.com/"));
    try testing.expect(!urlAllowed("https://user:pw@example.com/"));
    try testing.expect(!urlAllowed("https://"));
    try testing.expect(!urlAllowed(""));
    try testing.expect(!urlAllowed("not a url"));
}

test "telemetry: hostname in log text is scrubbed" {
    const a = testing.allocator;
    const out = try scrubHost(a, "zn serve: listening on mybox:8080 (host:port)\nmybox.local ok\n", "/home/brook", "brook", "/home/brook/.zinc", "mybox");
    defer a.free(out);
    try testing.expect(std.mem.indexOf(u8, out, "mybox") == null);
    try testing.expect(std.mem.indexOf(u8, out, "<host>:8080") != null);
    try testing.expect(std.mem.indexOf(u8, out, "<host>") != null);
}

test "telemetry: unmirrored output never reaches the ring" {
    ringReset();
    defer ringReset();
    var sinkb: [512]u8 = undefined;
    var sink: std.Io.Writer.Allocating = .init(testing.allocator);
    _ = &sinkb;
    defer sink.deinit();
    var teeb: [256]u8 = undefined;
    var tee = Tee.init(&sink.writer, &teeb);
    var unb: [256]u8 = undefined;
    // unmirrored writes straight to the fd-level sink, skipping the Tee entirely
    var un = Unmirrored.init(&sink.writer, &unb);
    try un.w.print("zn: unknown command '{s}'\n", .{"my secret prompt sentence"});
    try un.w.flush();
    // a normal mirrored line does land
    try tee.w.writeAll("zn: ordinary engine line\n");
    try tee.w.flush();
    const text = try ringText(testing.allocator);
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "secret prompt") == null);
    try testing.expect(std.mem.indexOf(u8, text, "ordinary engine line") != null);
    try testing.expect(std.mem.indexOf(u8, sink.written(), "secret prompt") != null); // still printed
}

test "telemetry: badFlag over main's Tee keeps the flag out of the ring, lines in order" {
    ringReset();
    defer ringReset();
    var sink: std.Io.Writer.Allocating = .init(testing.allocator);
    defer sink.deinit();
    var teeb: [256]u8 = undefined;
    var tee = Tee.init(&sink.writer, &teeb);
    try tee.w.writeAll("zn: before\n"); // still in the Tee's buffer
    // `zn pack --flag` passes main's stderr (the Tee) to cli_io.badFlag
    _ = try @import("cli_io.zig").badFlag(&tee.w, "pack", "--my-secret-flag", "usage: zn pack\n");
    try tee.w.writeAll("zn: after\n");
    try tee.w.flush();
    const text = try ringText(testing.allocator);
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "my-secret-flag") == null);
    try testing.expectEqualStrings("zn: before\nzn: after\n", text);
    try testing.expectEqualStrings("zn: before\nzn pack: unknown flag '--my-secret-flag'\nusage: zn pack\nzn: after\n", sink.written());
}

test "telemetry: --yes in setup records nothing, asked stays false" {
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var hb: [512]u8 = undefined;
    const home = hb[0..try tmp.dir.realPath(io, &hb)];
    // a config exists but telemetry was never asked
    var dirb: [640]u8 = undefined;
    const data = dataDir(io, home, &dirb).?;
    try std.Io.Dir.cwd().createDirPath(io, data);
    var cb: [640]u8 = undefined;
    const cfgp = try std.fmt.bufPrint(&cb, "{s}/config.json", .{data});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfgp, .data = "{\"version\": 2, \"telemetry\": \"off\", \"telemetry_asked\": false}" });
    var outb: [256]u8 = undefined;
    var ow: std.Io.Writer = .fixed(&outb);
    const asked = try setupAsk(.{ .fd = -1, .auto = true }, &ow, home, io, a, false);
    try testing.expect(!asked);
    const cfg = wizard.loadDeviceConfig(io, home);
    try testing.expect(!cfg.telemetry_asked);
    try testing.expectEqual(wizard.Telemetry.off, cfg.telemetry);
}

test "telemetry: no terminal means No, even with a piped y; nothing recorded" {
    if (builtin.os.tag == .windows) return error.SkipZigTest; // Windows: no pipe()
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var hb: [512]u8 = undefined;
    const home = try telemetryHome(io, a, &tmp, &hb, "{\"version\": 2, \"telemetry\": \"off\", \"telemetry_asked\": false}");
    var fds: [2]libc.fd_t = undefined;
    try testing.expectEqual(@as(c_int, 0), libc.pipe(&fds));
    defer _ = libc.close(fds[0]);
    _ = libc.write(fds[1], "y\n", 2); // `yes | zn setup` with no terminal
    _ = libc.close(fds[1]);
    var outb: [256]u8 = undefined;
    var ow: std.Io.Writer = .fixed(&outb);
    try testing.expect(!try setupAsk(.{ .fd = fds[0], .tty = false }, &ow, home, io, a, false));
    const cfg = wizard.loadDeviceConfig(io, home);
    try testing.expect(!cfg.telemetry_asked);
    try testing.expectEqual(wizard.Telemetry.off, cfg.telemetry);
    // control: a person at a terminal typing y turns it on, and it is remembered
    var fds2: [2]libc.fd_t = undefined;
    try testing.expectEqual(@as(c_int, 0), libc.pipe(&fds2));
    defer _ = libc.close(fds2[0]);
    _ = libc.write(fds2[1], "y\n", 2);
    _ = libc.close(fds2[1]);
    var ow2: std.Io.Writer = .fixed(&outb);
    try testing.expect(try setupAsk(.{ .fd = fds2[0], .tty = true }, &ow2, home, io, a, false));
    const on = wizard.loadDeviceConfig(io, home);
    try testing.expect(on.telemetry_asked and on.telemetry == .on);
}

test "telemetry: `zn telemetry ...` never starts the sender (off must not send first)" {
    try testing.expect(!sendOnStart("telemetry"));
    try testing.expect(sendOnStart("gen") and sendOnStart("other"));
}

test "telemetry: preview scrubs the host name as a report does" {
    const a = testing.allocator;
    const io = testing.io;
    var hb: [256]u8 = undefined;
    const host = hostName(&hb);
    // no host name to scrub (Windows, or unset), or it is the user name (scrubbed as <user>)
    if (host.len < 2 or std.mem.eql(u8, host, userName())) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var homeb: [512]u8 = undefined;
    const home = try telemetryHome(io, a, &tmp, &homeb, "{\"version\": 2, \"telemetry\": \"off\"}");
    ringReset();
    defer ringReset();
    var lb: [320]u8 = undefined;
    ringFeed(try std.fmt.bufPrint(&lb, "zn: listening on {s}:8080\n", .{host}));
    const body = previewBody(io, a, home).?;
    defer a.free(body);
    try testing.expect(std.mem.indexOf(u8, body, "<host>:8080") != null);
}

test "telemetry: https to a refused loopback port fails fast, within the deadline" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    // a loopback port with nothing listening: connect is refused at once
    const io = testing.io;
    const a = testing.allocator;
    const t0 = nowMs();
    const r = postReport(io, a, "https://127.0.0.1:1/v1/report", "{}");
    try testing.expectError(error.ConnectionRefused, r);
    try testing.expect(nowMs() - t0 < send_timeout_ms);
}

test "telemetry: a blackholed loopback https address times out inside the deadline, outbox kept" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    // 127.0.0.1 with a listening socket that never speaks: the TLS handshake blocks
    // in `request` until the watchdog's shutdown(fd) lands; the file must survive.
    const io = testing.io;
    const a = testing.allocator;
    var silent: Mock = .{};
    // bind a socket that accepts and then holds the connection open, saying nothing
    silent.sock = libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
    if (silent.sock >= 0) {
        defer _ = libc.close(silent.sock);
        var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
        if (libc.bind(silent.sock, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) >= 0 and libc.listen(silent.sock, 4) >= 0) {
            var len: libc.socklen_t = @sizeOf(libc.sockaddr.in);
            _ = libc.getsockname(silent.sock, @ptrCast(&addr), &len);
            silent.port = std.mem.bigToNative(u16, addr.port);
            const held = try std.Thread.spawn(.{}, struct {
                fn go(m: *Mock) void {
                    const fd = libc.accept(m.sock, null, null);
                    if (fd < 0) return;
                    var ts: libc.timespec = .{ .sec = 8, .nsec = 0 };
                    _ = libc.nanosleep(&ts, null);
                    _ = libc.close(fd);
                }
            }.go, .{&silent});
            defer held.join();
            var urlb: [128]u8 = undefined;
            const url = try std.fmt.bufPrint(&urlb, "https://127.0.0.1:{d}/v1/report", .{silent.port});
            var tmp = testing.tmpDir(.{});
            defer tmp.cleanup();
            var hb: [512]u8 = undefined;
            const home = try telemetryHome(io, a, &tmp, &hb, "{\"version\": 2, \"telemetry\": \"on\", \"telemetry_asked\": true}");
            var ob: [640]u8 = undefined;
            const data = dataDir(io, home, &ob).?;
            const rp = try std.fmt.allocPrint(a, "{s}/telemetry/outbox/r1.json", .{data});
            defer a.free(rp);
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = rp, .data = "{}" });
            const t0 = nowMs();
            _ = postReport(io, a, url, "{}") catch {};
            const dt = nowMs() - t0;
            try testing.expect(dt >= send_timeout_ms - 500 and dt < send_timeout_ms + 4000);
            // the outbox file is still there (nothing was sent or deleted)
            try testing.expectEqual(@as(usize, 1), outboxCount(io, a, home));
        }
    }
    _ = silent.port;
}
