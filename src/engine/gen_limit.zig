//! A generation's time caps (zn serve --gen-timeout / --gen-idle): past `max_ns` from its first
//! generated token (prefill does not count: owner 12-12), or `idle_ns` without progress (a token, a prefill chunk, or the model working for a request
//! this one waits behind), a reply ends as at max_tokens (finish "length"). 0: off.
//! Checked between tokens and chunks, never inside one: a step that hangs ends after it.
const std = @import("std");

pub const Why = enum { wall, idle };

/// serve's defaults, per generation (a tool loop's every step; the wall from its first token). Wall: an
/// hour is 36K tokens at 10 tok/s, past Qwen's advised 32K reply; at 85 tok/s max_tokens
/// (131072) ends a reply first. Idle: five minutes in which the model finishes no step
/// for anyone is a stall, not a slow box.
pub const default_timeout_s: u64 = 3600;
pub const default_idle_s: u64 = 300;

/// The monotonic clock in ns; tests replace it.
pub var now: *const fn () u64 = mono;

fn mono() u64 {
    return @intCast(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake).nanoseconds);
}

pub const Limit = struct {
    max_ns: u64 = 0,
    idle_ns: u64 = 0,
    t0: ?u64 = null, // null: not begun, never over
    t1: ?u64 = null, // the first generated token: the wall cap counts from here
    last: u64 = 0,
    cut: ?Why = null,

    /// Caps in seconds (0: off).
    pub fn secs(max_s: u64, idle_s: u64) Limit {
        return .{ .max_ns = max_s *| std.time.ns_per_s, .idle_ns = idle_s *| std.time.ns_per_s };
    }

    pub fn on(l: *const Limit) bool {
        return l.max_ns > 0 or l.idle_ns > 0;
    }

    /// A generation starts (Session.generateStream): the idle clock from now; the wall
    /// clock waits for the first token.
    pub fn begin(l: *Limit) void {
        const t = now();
        l.* = .{ .max_ns = l.max_ns, .idle_ns = l.idle_ns, .t0 = t, .last = t };
    }

    /// A generated token: progress, and the first one starts the wall clock.
    pub fn token(l: *Limit) void {
        if (!l.on()) return;
        const t = now();
        if (l.t1 == null) l.t1 = t;
        l.last = t;
    }

    /// Progress: the idle clock starts over.
    pub fn touch(l: *Limit) void {
        if (l.on()) l.last = now();
    }

    /// Past a cap now; the first reason stays in `cut`.
    pub fn over(l: *Limit) bool {
        if (l.cut != null) return true;
        const t0 = l.t0 orelse return false;
        if (!l.on()) return false;
        const t = now();
        _ = t0;
        if (l.max_ns > 0 and l.t1 != null and t -| l.t1.? >= l.max_ns) {
            l.cut = .wall;
        } else if (l.idle_ns > 0 and t -| l.last >= l.idle_ns) l.cut = .idle;
        return l.cut != null;
    }

    /// The server log's line for a cut (stderr; none in tests).
    pub fn note(l: *const Limit, produced: usize) void {
        if (@import("builtin").is_test) return;
        var buf: [160]u8 = undefined;
        std.debug.print("{s}", .{l.line(&buf, produced)});
    }

    pub fn line(l: *const Limit, buf: []u8, produced: usize) []const u8 {
        const s = (if (l.cut == .idle) l.idle_ns else l.max_ns) / std.time.ns_per_s;
        const what = if (l.cut == .idle) "made no progress for" else "ran for";
        const flag = if (l.cut == .idle) "--gen-idle" else "--gen-timeout";
        return std.fmt.bufPrint(buf, "zn serve: a reply {s} {d} s ({s}): ended at {d} tokens, finish length\n", .{ what, s, flag, produced }) catch "zn serve: a reply hit its time cap\n";
    }
};

/// Seconds from the flag, else the environment's value, else config.json's, else `default`.
pub fn pick(flag: ?u64, env: ?[]const u8, saved: ?u64, default: u64) u64 {
    if (flag) |f| return f;
    if (env) |e| if (std.fmt.parseInt(u64, std.mem.trim(u8, e, " "), 10)) |v| return v else |_| {};
    return saved orelse default;
}

var fake: u64 = 0;
fn fakeNow() u64 {
    return fake;
}

test "the wall cap counts from the first token, the idle cap from the last progress; 0 is off" {
    const saved = now;
    defer now = saved;
    now = fakeNow;
    fake = 100;
    var l: Limit = .{ .max_ns = 50, .idle_ns = 10 };
    try std.testing.expect(!l.over()); // not begun
    l.begin();
    fake = 109;
    try std.testing.expect(!l.over());
    l.touch(); // progress at 109
    fake = 118;
    try std.testing.expect(!l.over());
    fake = 119;
    try std.testing.expect(l.over() and l.cut == .idle);
    l.begin(); // a new generation forgets the cut
    try std.testing.expect(!l.over());
    for (0..10) |_| { // prefill progress only: the wall clock has not started
        fake += 9;
        l.touch();
    }
    try std.testing.expect(!l.over());
    for (0..10) |_| {
        fake += 9;
        l.token();
    }
    try std.testing.expect(l.over() and l.cut == .wall); // 81 ns of tokens after the first, past 50
    var off: Limit = .{};
    off.begin();
    fake += 1 << 40;
    try std.testing.expect(!off.over());
}

test "the log line names the cap and its flag" {
    var buf: [160]u8 = undefined;
    const l: Limit = .{ .max_ns = 3600 * std.time.ns_per_s, .idle_ns = 300 * std.time.ns_per_s, .cut = .idle };
    try std.testing.expectEqualStrings("zn serve: a reply made no progress for 300 s (--gen-idle): ended at 42 tokens, finish length\n", l.line(&buf, 42));
    const w: Limit = .{ .max_ns = 3600 * std.time.ns_per_s, .cut = .wall };
    try std.testing.expectEqualStrings("zn serve: a reply ran for 3600 s (--gen-timeout): ended at 7 tokens, finish length\n", w.line(&buf, 7));
}

test "pick: flag, then environment, then config, then the default" {
    try std.testing.expectEqual(@as(u64, 5), pick(5, "7", 9, 1));
    try std.testing.expectEqual(@as(u64, 7), pick(null, "7", 9, 1));
    try std.testing.expectEqual(@as(u64, 0), pick(null, "0", 9, 1)); // 0: off
    try std.testing.expectEqual(@as(u64, 9), pick(null, "x", 9, 1)); // a bad value is ignored
    try std.testing.expectEqual(@as(u64, 9), pick(null, null, 9, 1));
    try std.testing.expectEqual(@as(u64, 1), pick(null, null, null, 1));
}
