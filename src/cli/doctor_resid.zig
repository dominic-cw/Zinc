//! `zn doctor`: how serve and chat will keep the experts in RAM (sys/resid.zig), and the
//! optional root-only changes that would do better than a copy.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const resid = @import("../sys/resid.zig");
const cgroup = @import("../sys/cgroup.zig");
const psi = @import("../gov/psi.zig");
const placement = @import("../engine/placement.zig");

/// `r` is doctor's Report; `meminfo` the text of /proc/meminfo; `avail_fallback`
/// the probed available RAM (bytes) when there is no meminfo (Windows).
pub fn check(r: anytype, meminfo: []const u8, user: []const u8, avail_fallback: ?u64) !void {
    const file = placement.qwen4.experts_file;
    const need = resid.need(file);
    var f: resid.Facts = .{ .need = need, .lock = resid.lockFits(file), .scope_ok = onPath("systemd-run") };
    const g = cgroup.Cg.self("");
    if (g) |*c| {
        resid.here(c, &f);
        f.scope_floor = resid.scopeFloor(c, libc.getuid());
    }
    f.copy = copyFits(file, meminfo, avail_fallback);
    const gb = @as(f64, @floatFromInt(need)) / (1 << 30);
    switch (resid.route(f)) {
        .lock => return r.line(.ok, "residency", "experts locked in RAM (the memlock limit allows it)", .{}),
        .floor_here => return r.line(.ok, "residency", "a cgroup floor of {d:.0} GiB keeps the experts in RAM ({s})", .{ gb, g.?.path() }),
        .rescope => return r.line(.ok, "residency", "serve and chat re-run in a systemd user scope with a {d:.0} GiB floor (no root needed)", .{gb}),
        .copy => try r.line(.ok, "residency", "serve and chat copy the experts into RAM (no root needed; the copy can be swapped under extreme pressure)", .{}),
        .mapped => {
            try r.line(.warn, "residency", "too little free RAM to copy the experts: they stay file-mapped, and the first token after idle takes seconds", .{});
            try r.fix("close heavy apps (the copy needs the experts + 2 GiB free, counting some swap)", .{});
        },
    }
    if (@import("builtin").os.tag == .windows) return r.fix("ZINC_MLOCK=1 locks them instead (VirtualLock; needs the RAM free)", .{});
    try r.line(.info, "optional", "with root, either of these keeps the experts without a copy:", .{});
    try r.fix("{s} - memlock 16777216   in /etc/security/limits.conf, then log in again (mlock)", .{user});
    if (g) |*c| {
        var b: [256]u8 = undefined;
        const short = resid.shortLevels(c, libc.getuid(), need, &b);
        if (short.len > 0) try r.fix("systemctl set-property <unit> MemoryMin={d:.0}G for: {s} (app.slice with systemctl --user); zn then uses a cgroup floor", .{ gb, short });
    }
}

const Fake = struct {
    buf: [1024]u8 = undefined,
    len: usize = 0,
    pub fn line(f: *Fake, lv: anytype, what: []const u8, comptime fmt: []const u8, args: anytype) !void {
        _ = lv;
        _ = what;
        var w: std.Io.Writer = .fixed(f.buf[f.len..]);
        try w.print(fmt, args);
        try w.writeAll("\n");
        f.len += w.end;
    }
    pub fn fix(f: *Fake, comptime fmt: []const u8, args: anytype) !void {
        var w: std.Io.Writer = .fixed(f.buf[f.len..]);
        try w.print(fmt, args);
        f.len += w.end;
    }
    fn text(f: *const Fake) []const u8 {
        return f.buf[0..f.len];
    }
};

/// Whether the experts copy fits: meminfo's available (+ some swap), else the
/// probed fallback (Windows: no /proc/meminfo, preflight's ram_avail).
pub fn copyFits(file: u64, meminfo: []const u8, avail_fallback: ?u64) bool {
    if (psi.meminfo(meminfo)) |m| return file + placement.copy_margin <= m.avail + @min(m.swap_free, m.total / 8);
    const fb = avail_fallback orelse return false;
    return file + placement.copy_margin <= fb;
}

test "doctor residency: copyFits falls back when meminfo is absent" {
    const file = placement.qwen4.experts_file;
    try std.testing.expect(copyFits(file, "", 64 << 30));
    try std.testing.expect(!copyFits(file, "", null));
    try std.testing.expect(!copyFits(file, "", 1 << 30));
    try std.testing.expect(copyFits(file, "MemTotal: 65536000 kB\nMemAvailable: 67108864 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n", null));
}

test "doctor residency: no meminfo falls back to the probed available RAM" {
    var f: Fake = .{};
    try check(&f, "", "you", 64 << 30);
    if (std.mem.indexOf(u8, f.text(), "locked in RAM") != null or std.mem.indexOf(u8, f.text(), "cgroup floor") != null or std.mem.indexOf(u8, f.text(), "user scope") != null) return error.SkipZigTest; // this host locks/floors first
    try std.testing.expect(std.mem.indexOf(u8, f.text(), "copy the experts into RAM") != null);
    var f2: Fake = .{};
    try check(&f2, "", "you", null);
    try std.testing.expect(std.mem.indexOf(u8, f2.text(), "too little free RAM to copy the experts") != null);
}

fn onPath(name: []const u8) bool {
    const path = std.mem.span(libc.getenv("PATH") orelse return false);
    var it = std.mem.tokenizeScalar(u8, path, ':');
    var b: [std.fs.max_path_bytes]u8 = undefined;
    while (it.next()) |d| {
        const p = std.fmt.bufPrintSentinel(&b, "{s}/{s}", .{ d, name }, 0) catch continue;
        if (libc.access(p, 1) == 0) return true; // X_OK
    }
    return false;
}
