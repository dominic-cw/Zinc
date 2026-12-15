//! When to give VRAM back and when to take more (pure: tests feed it free-memory sequences).
//! The budget is the VRAM the adaptive part holds: expert cache slabs and resident expert
//! layers (engine/xadapt.zig turns a budget into slabs and layers by the placement rules).
//! Free below `headroom`: shrink at once by the deficit plus `margin`. Free above headroom +
//! margin for `calm_ms` since the last decision: grow into it, leaving headroom + margin.
//! The gap between the two (margin) is the hysteresis. Growth is quantized to `quantum`
//! steps so a small freeing still grows something (the owner's 8 GB card at ~1 GiB free
//! grew nothing under a 700 MiB headroom + 256 MiB margin + 64 MiB minimum).
const std = @import("std");

const MiB = 1 << 20;

pub const Config = struct {
    headroom: u64 = 512 * MiB, // shrink below this much free VRAM (not placement.headroom: the cache can shrink in one poll, the trunk cannot)
    margin: u64 = 128 * MiB, // hysteresis band; growth leaves headroom + margin free
    grow_min: u64 = 64 * MiB, // less spare than this: not worth a grow
    quantum: u64 = 64 * MiB, // budgets move in these steps
    calm_ms: u64 = 5_000,
};

pub const Input = struct {
    now_ms: u64,
    free: u64, // free VRAM now
    held: u64, // bytes the adaptive part holds now
    reserve: u64 = 0, // VRAM ours still to come (mirror growth, MTP head)
    ceiling: u64 = std.math.maxInt(u64), // most it may hold (the admin `vram` cap)
    busy: bool = false, // still working toward the last budget
};

pub const Ctl = struct {
    cfg: Config = .{},
    calm_since: u64,
    want: u64 = 0, // the last budget granted
    shrinks: u64 = 0,
    grows: u64 = 0,

    pub fn init(cfg: Config, now_ms: u64) Ctl {
        return .{ .cfg = cfg, .calm_since = now_ms };
    }

    /// A new budget for the adaptive part, or null to leave it.
    pub fn step(c: *Ctl, in: Input) ?u64 {
        const k = c.cfg;
        const q = @max(1, k.quantum);
        if (in.free < k.headroom or in.held > in.ceiling) {
            c.calm_since = in.now_ms;
            const need0 = if (in.free < k.headroom) k.headroom - in.free + k.margin else 0;
            const need = std.mem.alignForward(u64, need0, q);
            const b = @min(in.held -| need, in.ceiling);
            if (b >= in.held) return null; // nothing of ours to give
            c.shrinks += 1;
            c.want = b;
            return b;
        }
        if (in.busy) return null; // the last grow is still being filled
        if (in.now_ms -| c.calm_since < k.calm_ms) return null;
        const room0 = @min(in.free -| (k.headroom + k.margin + in.reserve), in.ceiling -| in.held);
        const room = room0 - room0 % q;
        if (room < k.grow_min) return null;
        c.calm_since = in.now_ms; // one grow per calm window: no flapping
        c.grows += 1;
        c.want = in.held + room;
        return c.want;
    }

    /// Our own allocation was refused: what we hold is too much, calm starts over.
    pub fn refused(c: *Ctl, now_ms: u64, held: u64) void {
        c.calm_since = now_ms;
        c.want = held;
    }
};

/// The pool as the ledger sees it (mem.zig): `outside` is what the HAL never handed out
/// (other programs, the driver), `other` zn's VRAM besides the cache, `plans` what zn's
/// accounts are still to take (a mirror's room, the MTP head), `held` the cache's, `cap` the
/// most the cache may hold (the operator's --expert-cache-max).
pub const Pool = struct { total: u64, outside: u64, other: u64, plans: u64 = 0, held: u64, keep: u64, cap: u64 = std.math.maxInt(u64) };

/// The cache's budget (null: leave it). Ctl moves the grant `g` (all of zn) on outside
/// pressure only; the cache grows into the grant less `other` and `plans`. Our own
/// allocations take the band (and plans' room) first, then the cache byte for byte:
/// free never under `keep`. A grant Ctl cut (`shrank`) applies whole: its margin is for
/// the other program. Never past `cap`; a cache above it goes down to it.
pub fn cacheBudget(p: Pool, g: u64, shrank: bool) ?u64 {
    const most = @min(p.cap, p.total -| p.outside -| p.keep -| p.other); // free stays at keep
    const share = @min(p.cap, g -| p.other -| p.plans); // of the grant
    if (shrank) return @min(most, share);
    if (p.held > most) return most;
    if (share > p.held) return @min(most, share);
    return null;
}

const t = std.testing;

/// Drive a controller with a held-bytes model that applies each budget at once.
fn drive(c: *Ctl, held: *u64, frees: []const u64, dt: u64, t0: *u64) ?u64 {
    var last: ?u64 = null;
    for (frees) |f| {
        t0.* += dt;
        // free VRAM moves with what we hold
        if (c.step(.{ .now_ms = t0.*, .free = f, .held = held.* })) |b| {
            last = b;
            held.* = b;
        }
    }
    return last;
}

test "pressure shrinks at once by the deficit plus margin" {
    var c = Ctl.init(.{}, 0);
    // 2 GiB held, a game takes free to 300 MiB: deficit 212 + margin 128 = 340, quantized to 384
    const b = c.step(.{ .now_ms = 250, .free = 300 * MiB, .held = 2048 * MiB }).?;
    try t.expectEqual(@as(u64, 2048 - 384) * MiB, b);
    try t.expectEqual(@as(u64, 1), c.shrinks);
    // nothing held: nothing to give
    var d = Ctl.init(.{}, 0);
    try t.expectEqual(@as(?u64, null), d.step(.{ .now_ms = 1, .free = 0, .held = 0 }));
}

test "growth waits for calm_ms, then fills to the grow watermark in quantum steps" {
    var c = Ctl.init(.{}, 0);
    var held: u64 = 1024 * MiB;
    var now: u64 = 0;
    // a dip: shrink
    try t.expect(drive(&c, &held, &.{400 * MiB}, 250, &now) != null);
    const after = held;
    // the app closes: 3 GiB free, but only ~2.5 s pass (calm is 5 s)
    try t.expectEqual(@as(?u64, null), drive(&c, &held, &@as([10]u64, @splat(3072 * MiB)), 250, &now));
    try t.expectEqual(after, held);
    // past the calm: one grow to 3072 - 640 more (quantized to 64 MiB)
    const g = drive(&c, &held, &@as([12]u64, @splat(3072 * MiB)), 250, &now).?;
    try t.expectEqual(after + (3072 - 640) * MiB, g);
    try t.expectEqual(@as(u64, 1), c.grows);
    // no second grow until another calm window passes
    try t.expectEqual(@as(?u64, null), c.step(.{ .now_ms = now + 250, .free = 3072 * MiB, .held = held }));
}

test "owner incident: ~1 GiB free after a 0-slot start grows the cache within seconds" {
    var c = Ctl.init(.{}, 0);
    var held: u64 = 0; // started with 0 slots while other processes held VRAM
    var now: u64 = 0;
    // transiently low free VRAM at startup: nothing to grow, nothing held to shrink
    try t.expectEqual(@as(?u64, null), drive(&c, &held, &@as([4]u64, @splat(400 * MiB)), 250, &now));
    // ~1 GiB frees up (another app exits): within a few seconds the cache grows
    // (free 1004 - 640 watermark = 364, quantized to 320 MiB)
    const g = drive(&c, &held, &@as([24]u64, @splat(1004 * MiB)), 250, &now).?;
    try t.expectEqual(@as(u64, 320 * MiB), g);
    try t.expectEqual(@as(u64, 1), c.grows);
    // another process then takes VRAM: free falls below headroom, shrink at once
    held = g;
    const s = c.step(.{ .now_ms = now + 250, .free = 300 * MiB, .held = held }).?;
    try t.expect(s < held);
    try t.expectEqual(@as(u64, 1), c.shrinks);
    // and it does not flap back: free hovering in the band changes nothing
    var h2 = s;
    var n2 = now + 500;
    try t.expectEqual(@as(?u64, null), drive(&c, &h2, &@as([80]u64, @splat(560 * MiB)), 250, &n2));
}

test "a free figure between headroom and headroom + margin holds still (hysteresis)" {
    var c = Ctl.init(.{}, 0);
    var held: u64 = 512 * MiB;
    var now: u64 = 0;
    var f: [400]u64 = undefined;
    for (&f, 0..) |*v, i| v.* = ([_]u64{ 520, 600, 550, 630 })[i % 4] * MiB;
    try t.expectEqual(@as(?u64, null), drive(&c, &held, &f, 500, &now));
}

test "the cap bounds growth and takes back what is above it; reserve is left free" {
    var c = Ctl.init(.{ .calm_ms = 0 }, 0);
    try t.expectEqual(@as(?u64, 960 * MiB), c.step(.{ .now_ms = 1, .free = 8000 * MiB, .held = 0, .ceiling = 1000 * MiB }));
    try t.expectEqual(@as(?u64, 600 * MiB), c.step(.{ .now_ms = 2, .free = 8000 * MiB, .held = 1000 * MiB, .ceiling = 600 * MiB }));
    var d = Ctl.init(.{ .calm_ms = 0 }, 0);
    try t.expectEqual(@as(?u64, 2304 * MiB), d.step(.{ .now_ms = 1, .free = 4000 * MiB, .held = 0, .reserve = 1000 * MiB }));
}

test "no second grow until the first is filled; a refusal restarts the calm" {
    var c = Ctl.init(.{ .calm_ms = 100 }, 0);
    const g = c.step(.{ .now_ms = 200, .free = 4000 * MiB, .held = 0 }).?;
    try t.expectEqual(@as(?u64, null), c.step(.{ .now_ms = 300, .free = 4000 * MiB, .held = g / 2, .busy = true }));
    c.refused(400, g / 2);
    try t.expectEqual(@as(?u64, null), c.step(.{ .now_ms = 450, .free = 4000 * MiB, .held = g / 2 }));
    try t.expect(c.step(.{ .now_ms = 600, .free = 4000 * MiB, .held = g / 2 }) != null);
}

test "a game taking 3 GiB in steps gets >= 1 GiB back within 1 s (250 ms polls)" {
    var c = Ctl.init(.{}, 0);
    var held: u64 = 3 * 1024 * MiB;
    var now: u64 = 0;
    var others: u64 = 0; // what the game holds
    const base: u64 = 1200 * MiB; // free at the start, 3 GiB of ours held
    var given: u64 = 0;
    for (0..4) |_| { // the game allocates 768 MiB every 250 ms
        others += 768 * MiB;
        now += 250;
        const free = (base + 3 * 1024 * MiB) -| others -| held;
        if (c.step(.{ .now_ms = now, .free = free, .held = held })) |b| {
            given += held - b;
            held = b;
        }
    }
    try t.expect(given >= 1024 * MiB);
}

test "own allocations take the band, then the cache byte for byte; outside goes through Ctl" {
    const G: u64 = 1024 * MiB;
    // 8 GiB, 1 GiB outside, zn's other accounts 4 GiB, keep 512: the cache may hold 2.5 GiB;
    // the grant (Ctl's, outside only) leaves the 128 MiB band: the cache fills 2432 MiB
    var p: Pool = .{ .total = 8 * G, .outside = G, .other = 4 * G, .held = 0, .keep = 512 * MiB };
    const g: u64 = 8 * G - G - 512 * MiB - 128 * MiB;
    try t.expectEqual(@as(?u64, 2432 * MiB), cacheBudget(p, g, false));
    p.held = 2432 * MiB;
    try t.expectEqual(@as(?u64, null), cacheBudget(p, g, false));
    // four streams take 100 MiB: inside the band, the cache holds
    p.other += 100 * MiB;
    try t.expectEqual(@as(?u64, null), cacheBudget(p, g, false));
    // 300 MiB more: 272 MiB past keep, the cache gives exactly that (no margin)
    p.other += 300 * MiB;
    try t.expectEqual(@as(?u64, 2160 * MiB), cacheBudget(p, g, false));
    p.held = 2160 * MiB;
    // they end: the cache takes it back at once (no calm: it was ours)
    p.other -= 400 * MiB;
    try t.expectEqual(@as(?u64, 2432 * MiB), cacheBudget(p, g, false));
    p.held = 2432 * MiB;
    // another program takes 64 MiB: in the band, nothing (Ctl would not cut either)
    p.outside += 64 * MiB;
    try t.expectEqual(@as(?u64, null), cacheBudget(p, g, false));
    // Ctl cuts the grant on outside pressure: applied whole, with its margin
    try t.expectEqual(@as(?u64, 2432 * MiB - 384 * MiB), cacheBudget(p, g - 384 * MiB, true));
}

test "the cache stays put when a ring takes the band down to keep, and in the band after" {
    const G: u64 = 1024 * MiB;
    var p: Pool = .{ .total = 8 * G, .outside = G, .other = 4 * G, .held = 2432 * MiB, .keep = 512 * MiB };
    const g: u64 = 4 * G + 2432 * MiB;
    p.other += 128 * MiB; // a prefill ring sized to leave keep free
    try t.expectEqual(@as(?u64, null), cacheBudget(p, g, false));
    p.other -= 128 * MiB;
    try t.expectEqual(@as(?u64, null), cacheBudget(p, g, false));
    // a small outside rise once our own took the band: exact, and no regrowth when it goes
    p.other += 128 * MiB;
    p.outside += 32 * MiB;
    try t.expectEqual(@as(?u64, 2400 * MiB), cacheBudget(p, g, false));
    p.held = 2400 * MiB;
    p.outside -= 32 * MiB;
    try t.expectEqual(@as(?u64, null), cacheBudget(p, g, false));
}

test "plans hold growth back; our own taking their room meanwhile costs the cache nothing" {
    const G: u64 = 1024 * MiB;
    // a mirror plan of 300 MiB not built yet: growth leaves it
    var p: Pool = .{ .total = 8 * G, .outside = G, .other = 4 * G, .plans = 300 * MiB, .held = 0, .keep = 512 * MiB };
    const g: u64 = 8 * G - G - 512 * MiB - 128 * MiB;
    try t.expectEqual(@as(?u64, 2132 * MiB), cacheBudget(p, g, false));
    p.held = 2132 * MiB;
    // a prefill ring borrows the plan's room and the band, down to keep: nothing moves
    p.other += 428 * MiB;
    try t.expectEqual(@as(?u64, null), cacheBudget(p, g, false));
    p.other -= 428 * MiB;
    // the mirror is built into its plan: nothing moves either
    p.other += 300 * MiB;
    p.plans = 0;
    try t.expectEqual(@as(?u64, null), cacheBudget(p, g, false));
}

test "the operator's cap: growth stops at it, a cache above it goes down to it, cuts still apply" {
    const G: u64 = 1024 * MiB;
    // the first test's card: 2432 MiB of room, capped at 1000
    var p: Pool = .{ .total = 8 * G, .outside = G, .other = 4 * G, .held = 0, .keep = 512 * MiB, .cap = 1000 * MiB };
    const g: u64 = 8 * G - G - 512 * MiB - 128 * MiB;
    try t.expectEqual(@as(?u64, 1000 * MiB), cacheBudget(p, g, false));
    p.held = 1000 * MiB;
    try t.expectEqual(@as(?u64, null), cacheBudget(p, g, false));
    // our own come and go: back at once, but only to the cap
    p.other += 1600 * MiB;
    try t.expectEqual(@as(?u64, 960 * MiB), cacheBudget(p, g, false));
    p.held = 960 * MiB;
    p.other -= 1600 * MiB;
    try t.expectEqual(@as(?u64, 1000 * MiB), cacheBudget(p, g, false));
    // built above the cap (a start before it was set): down to it
    p.held = 2000 * MiB;
    try t.expectEqual(@as(?u64, 1000 * MiB), cacheBudget(p, g, false));
    // a Ctl cut under the cap applies whole
    p.held = 1000 * MiB;
    try t.expectEqual(@as(?u64, 2432 * MiB - 2048 * MiB), cacheBudget(p, g - 2048 * MiB, true));
    // 0: no cache at all
    p.cap = 0;
    try t.expectEqual(@as(?u64, 0), cacheBudget(p, g, false));
}
