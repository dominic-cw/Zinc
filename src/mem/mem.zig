//! The memory ledger (docs: audits 1211-design-memory §2.5, step M1): which named account
//! holds how many bytes of VRAM and RAM. Read-only: it counts and shows, it decides nothing.
//! VRAM: the HAL tags each allocation (hal `allocFor`); a plain `alloc` lands in `untagged`.
//! RAM: anonymous bytes zn holds, each counted once; `runtime` is RssAnon less their sum.
const std = @import("std");
const builtin = @import("builtin");

pub const Pool = enum { vram, ram };

/// VRAM accounts (the HAL's tags). mtp: the drafters (the MTP head, its experts, DFlash2).
pub const Vram = enum(u8) { trunk, mtp, vision, mirror, experts, step, streams, prefill, scratch, ple, untagged };

/// RAM accounts. experts and ple are read from their owners (probes); the rest are counters.
/// trunk and staging are not anonymous: file pages, pinned pages.
pub const Ram = enum(u8) { experts, ple, trunk, kv, states, drafts, gather, requests, staging };

/// Live bytes and allocations of one account; `taken`: every byte ever taken (tests: a
/// buffer freed before a snapshot still shows).
pub const Counter = struct {
    bytes: std.atomic.Value(u64) = .init(0),
    n: std.atomic.Value(u64) = .init(0),
    taken: std.atomic.Value(u64) = .init(0),

    pub fn take(c: *Counter, b: u64) void {
        _ = c.bytes.fetchAdd(b, .monotonic);
        _ = c.n.fetchAdd(1, .monotonic);
        _ = c.taken.fetchAdd(b, .monotonic);
    }
    pub fn give(c: *Counter, b: u64) void {
        _ = c.bytes.fetchSub(b, .monotonic);
        _ = c.n.fetchSub(1, .monotonic);
    }
    /// One buffer that grows or shrinks: from `old` bytes (0: none yet) to `new` (0: freed).
    pub fn resize(c: *Counter, old: u64, new: u64) void {
        if (old == new) return;
        if (old == 0) return c.take(new);
        if (new == 0) return c.give(old);
        if (new > old) {
            _ = c.bytes.fetchAdd(new - old, .monotonic);
            _ = c.taken.fetchAdd(new - old, .monotonic);
        } else _ = c.bytes.fetchSub(old - new, .monotonic);
    }
    /// A figure its owner states whole (one allocation, or none at 0).
    pub fn set(c: *Counter, b: u64) void {
        const was = c.bytes.swap(b, .monotonic);
        c.n.store(@intFromBool(b > 0), .monotonic);
        if (b > was) _ = c.taken.fetchAdd(b - was, .monotonic);
    }
    pub fn get(c: *const Counter) u64 {
        return c.bytes.load(.monotonic);
    }
};

pub var vram: std.EnumArray(Vram, Counter) = .initFill(.{});
pub var ram: std.EnumArray(Ram, Counter) = .initFill(.{});
/// VRAM the kernel modules took at Gpu.init (free before and after loading them).
pub var kernels: std.atomic.Value(u64) = .init(0);

/// The prefix cache's share of kv (its KV pages, each once) and of states (its copies): a
/// note on those rows, not a row (prefix_cache.zig keeps them).
pub var prefix_kv: Counter = .{};
pub var prefix_states: Counter = .{};

/// What a probe reads: bytes held, and whether they are anonymous (in RssAnon).
pub const Held = struct { bytes: u64, anon: bool = true, note: []const u8 = "" };
/// RAM accounts whose owner reads its own figure (set by the owner; atomics only).
pub var probe: std.EnumArray(Ram, ?*const fn () Held) = .initFill(null);

/// Sum of the VRAM accounts.
pub fn vramHeld() u64 {
    var n: u64 = 0;
    for (&vram.values) |*c| n += c.get();
    return n;
}

/// The device is gone (HAL shutdown): every VRAM account is empty.
pub fn vramReset() void {
    for (&vram.values) |*c| c.* = .{};
    kernels.store(0, .monotonic);
}

/// RAM account a, as its owner or its counter has it.
pub fn ramHeld(a: Ram) Held {
    if (probe.get(a)) |f| return f();
    return switch (a) {
        .kv => .{ .bytes = @import("../kv/pages.zig").live_bytes.load(.monotonic), .note = "conversations, snapshots, prefix entries: a shared page once" },
        .states => .{ .bytes = ram.getPtrConst(a).get(), .note = "recurrent state, tails, rings; snapshot and prefix copies" },
        .trunk => .{ .bytes = ram.getPtrConst(a).get(), .anon = false, .note = "the trunk the CPU runs: file pages (RssFile)" },
        .drafts => .{ .bytes = ram.getPtrConst(a).get(), .note = "slots' MTP heads: tails, drafter buffers (states: above)" },
        .gather => .{ .bytes = ram.getPtrConst(a).get(), .note = "prefill's gathered K/V, staged" },
        .requests => .{ .bytes = ram.getPtrConst(a).get(), .note = "request bodies held" },
        .staging => .{ .bytes = ram.getPtrConst(a).get(), .anon = false, .note = "pinned by the driver" },
        else => .{ .bytes = ram.getPtrConst(a).get() },
    };
}

/// Planned figures for the table (engine/placement.zig fills them from its plan).
pub const Planned = struct {
    trunk: ?u64 = null,
    mtp: ?u64 = null,
    mirror: ?u64 = null,
    experts_vram: ?u64 = null,
    experts_ram: ?u64 = null,
    ple: ?u64 = null,
    conversations: ?u64 = null,
};

/// held null: nothing loaded (`zn plan`). prefix: the prefix cache's share of held.
pub const Row = struct { pool: Pool, name: []const u8, held: ?u64, plan: ?u64 = null, note: []const u8 = "", prefix: ?u64 = null };

/// Pool lines. vram: null without a GPU; ram: null without /proc (RssAnon). proc_vram:
/// the driver's figure for this process (NVML), null where it gives none.
pub const Totals = struct {
    vram: ?struct { total: u64, free: u64 } = null,
    rss_anon: ?u64 = null,
    swap: ?u64 = null,
    proc_vram: ?u64 = null,
};

pub const max_rows = std.enums.values(Vram).len + std.enums.values(Ram).len + 3;

/// Every account's row now (kernels and the context first, runtime last when RssAnon is
/// known). The context is derived, never an account: the VRAM controller reads the accounts.
pub fn rows(buf: *[max_rows]Row, p: Planned, t: Totals) []Row {
    var n: usize = 0;
    buf[n] = .{ .pool = .vram, .name = "kernels", .held = kernels.load(.monotonic), .note = "measured at init" };
    n += 1;
    if (t.proc_vram) |pv| {
        buf[n] = .{ .pool = .vram, .name = "context", .held = pv -| (vramHeld() + kernels.load(.monotonic)), .note = "the driver's figure for zn less its accounts" };
        n += 1;
    }
    for (std.enums.values(Vram)) |a| {
        buf[n] = .{ .pool = .vram, .name = @tagName(a), .held = vram.getPtrConst(a).get(), .plan = switch (a) {
            .trunk => p.trunk,
            .mtp => p.mtp,
            .mirror => p.mirror,
            .experts => p.experts_vram,
            else => null,
        } };
        n += 1;
    }
    var anon: u64 = 0;
    for (std.enums.values(Ram)) |a| {
        const h = ramHeld(a);
        if (h.anon) anon += h.bytes;
        buf[n] = .{ .pool = .ram, .name = @tagName(a), .held = h.bytes, .note = h.note, .plan = switch (a) {
            .experts => p.experts_ram,
            .ple => p.ple,
            .kv => p.conversations,
            else => null,
        }, .prefix = switch (a) {
            .kv => prefix_kv.get(),
            .states => prefix_states.get(),
            else => null,
        } };
        n += 1;
    }
    if (t.rss_anon) |r| {
        buf[n] = .{ .pool = .ram, .name = "runtime", .held = r -| anon, .note = "RssAnon less the anonymous accounts" };
        n += 1;
    }
    return buf[0..n];
}

/// The accounts the plan sizes, nothing held (`zn plan`).
pub fn plannedRows(buf: *[max_rows]Row, p: Planned) []Row {
    const all = [_]Row{
        .{ .pool = .vram, .name = "trunk", .held = null, .plan = p.trunk },
        .{ .pool = .vram, .name = "mtp", .held = null, .plan = p.mtp },
        .{ .pool = .vram, .name = "mirror", .held = null, .plan = p.mirror },
        .{ .pool = .vram, .name = "experts", .held = null, .plan = p.experts_vram },
        .{ .pool = .ram, .name = "experts", .held = null, .plan = p.experts_ram },
        .{ .pool = .ram, .name = "ple", .held = null, .plan = p.ple },
        .{ .pool = .ram, .name = "kv", .held = null, .plan = p.conversations, .note = "the conversations' share (KV and states)" },
    };
    var n: usize = 0;
    for (all) |r| if (r.plan != null) {
        buf[n] = r;
        n += 1;
    };
    return buf[0..n];
}

/// Sizes as the table prints them: B, K, M (one decimal), G (two).
pub fn fmtSize(b: u64, out: *std.Io.Writer) !void {
    const f: f64 = @floatFromInt(b);
    if (b < 1 << 10) return out.print("{d}B", .{b});
    if (b < 1 << 20) return out.print("{d}K", .{b >> 10});
    if (b < 1 << 30) return out.print("{d:.1}M", .{f / (1 << 20)});
    return out.print("{d:.2}G", .{f / (1 << 30)});
}

fn cell(b: ?u64, out: *std.Io.Writer) !void {
    var buf: [16]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    if (b) |x| try fmtSize(x, &w) else try w.writeAll("-");
    try out.print("{s:<10}", .{w.buffered()});
}

/// The table: one line an account, then a line a pool.
pub fn table(rs: []const Row, t: Totals, out: *std.Io.Writer) !void {
    try out.writeAll("pool  account   held      plan      note\n");
    var held: std.EnumArray(Pool, u64) = .initFill(0);
    for (rs) |r| {
        var buf: [200]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        w.print("{s:<6}{s:<10}", .{ @tagName(r.pool), r.name }) catch {};
        cell(r.held, &w) catch {};
        cell(r.plan, &w) catch {};
        w.writeAll(r.note) catch {};
        if (r.prefix) |x| if (x > 0) {
            w.writeAll(if (r.note.len > 0) "; prefix cache " else "prefix cache ") catch {};
            fmtSize(x, &w) catch {};
            w.writeAll(" of it") catch {};
        };
        try out.print("{s}\n", .{std.mem.trimEnd(u8, w.buffered(), " ")});
        if (!std.mem.eql(u8, r.name, "runtime")) held.getPtr(r.pool).* += r.held orelse 0;
    }
    if (t.vram) |v| {
        try out.writeAll("vram  total ");
        try fmtSize(v.total, out);
        try out.writeAll(", free ");
        try fmtSize(v.free, out);
        try out.writeAll(", zn's accounts ");
        try fmtSize(held.get(.vram), out);
        try out.writeAll(", the rest ");
        try fmtSize(v.total -| v.free -| held.get(.vram), out);
        // with a context row the driver's own share is above already
        try out.writeAll(if (t.proc_vram != null) " (other programs, the driver's reserve)\n" else " (the CUDA context, driver rounding, other programs)\n");
    }
    if (t.rss_anon) |r| {
        try out.writeAll("ram   RssAnon ");
        try fmtSize(r, out);
        if (t.swap) |s| {
            try out.writeAll(", swapped ");
            try fmtSize(s, out);
        }
        try out.writeAll("\n");
    }
}

/// RssAnon and VmSwap of this process (Linux; null elsewhere or unreadable).
pub fn procAnon() struct { rss_anon: ?u64, swap: ?u64 } {
    if (builtin.os.tag != .linux) return .{ .rss_anon = null, .swap = null };
    var buf: [8 * 1024]u8 = undefined;
    const text = selfStatus(&buf);
    return .{ .rss_anon = field(text, "RssAnon"), .swap = field(text, "VmSwap") };
}

/// /proc/self/status into buf (Linux; "" when unreadable).
pub fn selfStatus(buf: []u8) []const u8 {
    if (builtin.os.tag != .linux) return "";
    const linux = std.os.linux;
    const fd: i32 = @intCast(@as(isize, @bitCast(linux.open("/proc/self/status", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0))));
    if (fd < 0) return "";
    defer _ = linux.close(fd);
    var n: usize = 0;
    while (n < buf.len) {
        const got: isize = @bitCast(linux.read(fd, buf[n..].ptr, buf.len - n));
        if (got <= 0) break;
        n += @intCast(got);
    }
    return buf[0..n];
}

/// A `Name:   123 kB` line's value in bytes.
pub fn field(text: []const u8, name: []const u8) ?u64 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, name) or line.len <= name.len or line[name.len] != ':') continue;
        var f = std.mem.tokenizeAny(u8, line[name.len + 1 ..], " \t");
        const v = std.fmt.parseInt(u64, f.next() orelse return null, 10) catch return null;
        return v * 1024;
    }
    return null;
}

test "the ledger's table, line by line" {
    const rs = [_]Row{
        .{ .pool = .vram, .name = "kernels", .held = 90 << 20, .note = "measured at init" },
        .{ .pool = .vram, .name = "trunk", .held = 2373 << 20, .plan = 2373 << 20 },
        .{ .pool = .vram, .name = "experts", .held = 3 << 30, .plan = 7 << 29 },
        .{ .pool = .vram, .name = "untagged", .held = 1500 },
        .{ .pool = .ram, .name = "kv", .held = 300 << 10 },
        .{ .pool = .ram, .name = "staging", .held = 0, .note = "pinned by the driver" },
        .{ .pool = .ram, .name = "runtime", .held = 940 << 20, .note = "RssAnon less the anonymous accounts" },
    };
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try table(&rs, .{ .vram = .{ .total = 8 << 30, .free = 1 << 30 }, .rss_anon = 1240 << 20, .swap = 0 }, &aw.writer);
    try std.testing.expectEqualStrings(
        \\pool  account   held      plan      note
        \\vram  kernels   90.0M     -         measured at init
        \\vram  trunk     2.32G     2.32G
        \\vram  experts   3.00G     3.50G
        \\vram  untagged  1K        -
        \\ram   kv        300K      -
        \\ram   staging   0B        -         pinned by the driver
        \\ram   runtime   940.0M    -         RssAnon less the anonymous accounts
        \\vram  total 8.00G, free 1.00G, zn's accounts 5.41G, the rest 1.59G (the CUDA context, driver rounding, other programs)
        \\ram   RssAnon 1.21G, swapped 0B
        \\
    , aw.written());
}

test "rows: counters and probes, runtime is RssAnon less the anonymous ones" {
    const saved = .{ vram, ram, probe, kernels.load(.monotonic) };
    defer {
        vram = saved[0];
        ram = saved[1];
        probe = saved[2];
        kernels.store(saved[3], .monotonic);
    }
    vramReset();
    ram = .initFill(.{});
    vram.getPtr(.trunk).take(1000);
    vram.getPtr(.trunk).take(24);
    vram.getPtr(.trunk).give(24);
    ram.getPtr(.states).take(4096);
    ram.getPtr(.staging).take(1 << 20); // pinned: not in RssAnon
    const P = struct {
        fn experts() Held {
            return .{ .bytes = 8 << 20, .anon = false, .note = "locked file pages" };
        }
        fn ple() Held {
            return .{ .bytes = 64 << 10 };
        }
    };
    probe.set(.experts, P.experts);
    probe.set(.ple, P.ple);
    var buf: [max_rows]Row = undefined;
    const rs = rows(&buf, .{ .trunk = 2048 }, .{ .rss_anon = 100 << 20 });
    try std.testing.expectEqual(@as(usize, 1 + 10 + 9 + 1), rs.len);
    try std.testing.expectEqualStrings("trunk", rs[1].name);
    try std.testing.expectEqual(@as(?u64, 1000), rs[1].held);
    try std.testing.expectEqual(@as(?u64, 2048), rs[1].plan);
    try std.testing.expectEqual(@as(u64, 1), vram.getPtrConst(.trunk).n.load(.monotonic));
    const run = rs[rs.len - 1];
    try std.testing.expectEqualStrings("runtime", run.name);
    // anonymous: ple 64K, kv (whatever pages live now), states 4K; not experts, not staging
    const kv = @import("../kv/pages.zig").live_bytes.load(.monotonic);
    try std.testing.expectEqual(@as(?u64, (100 << 20) - (64 << 10) - kv - 4096), run.held);
}

test "ledger counters: a buffer that grows, and a figure set whole" {
    var c: Counter = .{};
    c.resize(0, 100);
    c.resize(100, 300);
    c.resize(300, 200);
    try std.testing.expectEqual(@as(u64, 200), c.get());
    try std.testing.expectEqual(@as(u64, 1), c.n.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 300), c.taken.load(.monotonic));
    c.resize(200, 0);
    try std.testing.expectEqual(@as(u64, 0), c.get());
    try std.testing.expectEqual(@as(u64, 0), c.n.load(.monotonic));
    c.set(50);
    c.set(20);
    try std.testing.expectEqual(@as(u64, 20), c.get());
    try std.testing.expectEqual(@as(u64, 1), c.n.load(.monotonic));
    c.set(0);
    try std.testing.expectEqual(@as(u64, 0), c.n.load(.monotonic));
}

test "ledger rows: the prefix cache's share is a note on kv and states, not a row" {
    const saved = .{ ram, probe, prefix_kv, prefix_states };
    defer {
        ram = saved[0];
        probe = saved[1];
        prefix_kv = saved[2];
        prefix_states = saved[3];
    }
    ram = .initFill(.{});
    probe = .initFill(null);
    ram.getPtr(.states).take(8 << 20);
    prefix_kv.take(3 << 20);
    prefix_states.take(1 << 20);
    var buf: [max_rows]Row = undefined;
    const rs = rows(&buf, .{}, .{});
    for (rs) |r| try std.testing.expect(!std.mem.startsWith(u8, r.name, "prefix"));
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try table(rs, .{}, &aw.writer);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "a shared page once; prefix cache 3.0M of it\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "ram   states    8.0M      -         recurrent state, tails, rings; snapshot and prefix copies; prefix cache 1.0M of it\n") != null);
}

test "ledger rows: the context is the driver's figure for zn (NVML) less its accounts" {
    const saved = .{ vram, ram, probe, kernels.load(.monotonic) };
    defer {
        vram = saved[0];
        ram = saved[1];
        probe = saved[2];
        kernels.store(saved[3], .monotonic);
    }
    vramReset();
    ram = .initFill(.{});
    probe = .initFill(null);
    kernels.store(100 << 20, .monotonic);
    vram.getPtr(.trunk).take(2 << 30);
    vram.getPtr(.experts).take(1 << 30);
    var buf: [max_rows]Row = undefined;
    // no NVML: no context row, the pool line names the context among the rest
    const t0: Totals = .{ .vram = .{ .total = 8 << 30, .free = 4 << 30 } };
    for (rows(&buf, .{}, t0)) |r| try std.testing.expect(!std.mem.eql(u8, r.name, "context"));
    var a0: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer a0.deinit();
    try table(rows(&buf, .{}, t0), t0, &a0.writer);
    try std.testing.expect(std.mem.indexOf(u8, a0.written(), "(the CUDA context, driver rounding, other programs)\n") != null);
    // NVML's 3.5 GiB for zn: 3.1 GiB accounts and kernels, the context the rest
    const t: Totals = .{ .vram = t0.vram, .proc_vram = (7 << 29) };
    const rs = rows(&buf, .{}, t);
    try std.testing.expectEqualStrings("context", rs[1].name);
    try std.testing.expectEqual(@as(?u64, (7 << 29) - (3 << 30) - (100 << 20)), rs[1].held);
    try std.testing.expectEqual(@as(u64, 3 << 30), vramHeld()); // derived, never an account
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try table(rs, t, &aw.writer);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "vram  context   412.0M    -         the driver's figure for zn less its accounts\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "zn's accounts 3.50G, the rest 512.0M (other programs, the driver's reserve)\n") != null);
}

test "status fields in bytes" {
    const s = "Name:\tzn\nRssAnon:\t  123 kB\nVmSwap:\t       0 kB\n";
    try std.testing.expectEqual(@as(?u64, 123 * 1024), field(s, "RssAnon"));
    try std.testing.expectEqual(@as(?u64, 0), field(s, "VmSwap"));
    try std.testing.expectEqual(@as(?u64, null), field(s, "RssFile"));
}

test {
    _ = @import("mem_ram_test.zig");
    _ = @import("mem_gpu_test.zig");
}
