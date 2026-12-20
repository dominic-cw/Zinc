//! The --ram KV share across the scheduler's requests (design M2, review b8): every KV page
//! counted once (pages.live_bytes) and every other request's KV still to come before its
//! next check reserved, so N requests cannot each pass against the same share. Short of
//! room, what costs least to lose goes first (design 2.4): idle conversations already on
//! disk, prefix entries holding pages no one else does, then idle conversations no longer
//! than the request's prompt (a longer one costs more prefill than the request brings).
//! A request that fits alone but not beside the others waits (Scheduler.admit).
const std = @import("std");
const builtin = @import("builtin");
const engine = @import("../engine/model.zig");
const pages = @import("../kv/pages.zig");
const Snapshot = @import("../engine/snapshot.zig").Snapshot;
const Scheduler = @import("scheduler.zig").Scheduler;
const Ticket = @import("lane.zig").Ticket;
const Session = engine.Session;
const kv_room = engine.kv_room;

/// KV bytes of the share others hold or have reserved, seen from `slot` (`own`: its ticket,
/// whose stash is its own). Every page once, less this slot's (state, snapshot, stash:
/// kv_room counts its tokens) and the MTP heads' (never charged), plus each other request's
/// KV to come before its next check (`checked`: Scheduler.recheck; at least one window).
pub fn charge(s: *Scheduler, slot: usize, own: ?*const Ticket) u64 {
    var held: u64 = pages.live_bytes.load(.monotonic);
    if (s.slots.sessions[slot]) |*ss| held -|= ownPages(ss, if (own) |t| t.stash else null);
    if (s.drafts.base) |b| held -|= statePages(&b.state);
    for (s.drafts.slots) |d| if (d) |x| {
        held -|= statePages(&x.head.state);
    };
    var res: u64 = 0;
    for (s.active.items) |t| {
        if (t.spec or t.slot_released or t.slot == slot or t.mem_paused) continue; // own, or paused: it holds no forward window
        const ss = &(s.slots.sessions[t.slot] orelse continue);
        // to its next check, at least the first window (it was admitted with; checked is 1
        // until its first token's recheck)
        const end = t.prompt.len +| @min(t.budget, @max(t.checked, kv_room.replyFloor()));
        res +|= @as(u64, end -| ss.st.pos) * kv_room.tokenCost(s.model, ss.st.kv_codec);
    }
    return held +| res;
}

/// Whether another request holds a slot (decoding or prefilling): its end frees room.
pub fn othersActive(s: *Scheduler, slot: usize) bool {
    for (s.active.items) |t| if (!t.spec and !t.slot_released and t.slot != slot) return true;
    return false;
}

/// Whether any other slot still holds KV pages in the share (a peer decoding, paused,
/// or finished but not yet dropped): live_bytes counts it, so a `.reach` shrink can
/// still be a peer's doing, not today's alone count (e-pause-1).
pub fn peersLive(s: *Scheduler, slot: usize) bool {
    for (s.slots.sessions, 0..) |*x, i| {
        if (i == slot) continue;
        const ss = if (x.*) |*v| v else continue;
        if (ownPages(ss, null) > 0) return true;
    }
    return false;
}

/// Whether some other request is progressing (decoding or prefilling, not paused): its
/// end or its growth coming due frees room, so t pauses rather than being cut (e-pause-1).
/// Excluding t itself keeps the sole request (every peer paused) running rather than all
/// paused forever: its own growth drives the freeing check it faces.
pub fn peerProgressing(s: *Scheduler, t: *const Ticket) bool {
    for (s.active.items) |x| {
        if (x == t or x.spec or x.slot_released or x.mem_paused or x.cancel.load(.acquire)) continue;
        if (x.fed < x.prompt.len or x.grow_mode and x.growPending()) return true;
        if (!x.grow_mode or x.ended) return true;
    }
    return false;
}

/// Whether an older request (admitted before t) still holds its slot: t may pause for it
/// even while it is itself paused, so the oldest is never cut beside a paused younger one.
pub fn older(s: *Scheduler, t: *const Ticket) bool {
    for (s.active.items) |x| {
        if (x == t) return false;
        if (!x.spec and !x.slot_released) return true;
    }
    return false;
}

/// Set `slot`'s st.charge for its request growing to `total` tokens, freeing idle holders
/// (reclaim) while the share is short. true: it fits beside the others. Still short with
/// no other request in flight (nothing would free room): charge 0, today's count. The
/// caller resets st.charge after its check.
pub fn settle(s: *Scheduler, slot: usize, own: ?*const Ticket, total: usize) bool {
    if (engine.ram_budget.current == null) return true;
    const st = &s.sessionOf(slot).st;
    var tally: Tally = .{ .before = pages.live_bytes.load(.monotonic) };
    defer tally.log();
    while (true) {
        st.charge = charge(s, slot, own);
        if (kv_room.shareFits(s.model, st, total)) return true;
        tally.add(reclaim(s, slot, if (own) |t| t.prompt.len else total) orelse break);
        s.reclaimed += 1;
    }
    if (!othersActive(s, slot)) st.charge = 0;
    return false;
}

/// After room() admitted t on `slot`: whether its prompt and first reply window fit beside
/// the others (go), or it waits for them (wait), as it does while a reply is paused for
/// room (no one passes it). Alone it always goes, as today.
pub fn admit(s: *Scheduler, t: *Ticket, slot: usize, grant: usize) enum { go, wait } {
    const st = &s.sessionOf(slot).st;
    defer st.charge = 0;
    const total = t.prompt.len +| @min(grant, kv_room.replyFloor());
    const fits = settle(s, slot, t, total);
    if (!othersActive(s, slot) or (fits and !anyPaused(s))) return .go;
    if (t.mem_since == 0 and !t.grow_mode and !builtin.is_test) {
        const b = engine.ram_budget.current.?;
        std.debug.print("zn serve: a request of {d} tokens waits for memory: other requests hold or reserve {d} MiB of the {d} MiB KV share; it starts when one ends\n", .{ total, st.charge >> 20, (b.kv +| b.sessions) >> 20 });
    }
    return .wait;
}

pub const Next = union(enum) {
    /// the window is had: the most tokens the state may reach, today's count (alone)
    reach: usize,
    /// requests in flight hold it: the most it may reach beside them
    held: usize,
};

/// t's next reply window (`want` tokens in all) beside the others, idle holders freed first
/// (Scheduler.recheck). A reply is only ever short for others that hold its next window,
/// never for its own prefix entries or what idle holders could free.
pub fn next(s: *Scheduler, t: *const Ticket, want: usize) Next {
    const st = &s.sessionOf(t.slot).st;
    defer st.charge = 0;
    const total = t.prompt.len +| t.mem_alone;
    if (settle(s, t.slot, t, want)) st.charge = 0;
    const r = kv_room.reachDecode(s.model, st, total); // mid-reply: no prefill staging
    return if (st.charge == 0) .{ .reach = r } else .{ .held = r };
}

/// A request admitted after t still holds its slot (decodes, prefills, or is paused
/// itself): t may pause for it. A paused younger one counts too: t stays paused, and
/// the youngest goes on or is cut first.
pub fn younger(s: *Scheduler, t: *const Ticket) bool {
    var after = false;
    for (s.active.items) |x| {
        if (x == t) after = true else if (after and !x.spec and !x.slot_released) return true;
    }
    return false;
}

fn anyPaused(s: *Scheduler) bool {
    for (s.active.items) |t| if (t.mem_paused) return true;
    return false;
}

/// Whether every running (slot-holding, non-cancelled) request is paused for want of
/// room: nothing can free it except progress, so the oldest must run past the share
/// by at most one window (Scheduler.resumeOne, e-pause-2). A progressing peer frees
/// room by ending instead, so this is false then; cancelled tickets are tick's to finish.
pub fn allPaused(s: *Scheduler) bool {
    var any = false;
    for (s.active.items) |t| {
        if (t.spec or t.slot_released or t.cancel.load(.acquire)) continue;
        any = true;
        if (!t.mem_paused) return false;
    }
    return any;
}

/// The youngest paused, slot-holding, non-cancelled request after `t` (or null): when
/// the oldest's one overrun window is spent and every peer is paused, cutting the
/// youngest frees its pages so the oldest can run on whole, as before e-pause-1/2
/// the youngest was the one cut (review r-pause-12: GPU oldest cut at 25/40).
pub fn youngestPausedAfter(s: *Scheduler, t: *const Ticket) ?*Ticket {
    var after = false;
    var best: ?*Ticket = null;
    for (s.active.items) |x| {
        if (x == t) {
            after = true;
        } else if (after and !x.spec and !x.slot_released and !x.cancel.load(.acquire) and x.mem_paused) {
            best = x;
        }
    }
    return best;
}

pub const Freed = enum { saved, entry, idle };

/// Free one holder for `keep`'s request, least valuable first (design 2.4): an idle
/// conversation already on disk, a prefix entry holding pages no one else does, then an
/// idle conversation of at most `upto` tokens (the request's prompt: a longer one costs
/// more to prefill again than the request brings; the shortest first, a parked tool run's
/// last, saved on the way out). null: nothing left.
pub fn reclaim(s: *Scheduler, keep: usize, upto: usize) ?Freed {
    if (idleSlot(s, keep, true, std.math.maxInt(usize))) |i| if (s.slots.dropIdle(i)) return .saved;
    if (s.cache.evictFreeing()) return .entry;
    if (idleSlot(s, keep, false, upto)) |i| if (s.slots.dropIdle(i)) return .idle;
    return null;
}

/// The idle slot holding KV to drop: on disk (by LRU), or not (shortest history first,
/// at most `upto` tokens).
fn idleSlot(s: *Scheduler, keep: usize, on_disk: bool, upto: usize) ?usize {
    var best: ?usize = null;
    var best_key: u64 = 0;
    for (s.slots.sessions, 0..) |*x, i| {
        if (i == keep) continue;
        const ss = if (x.*) |*v| v else continue;
        if (s.slots.processing(i) or ownPages(ss, null) == 0) continue;
        const saved = ss.conv != null and ss.conv_saved > 0 and ss.conv_saved == ss.snap_tokens.items.len;
        if (saved != on_disk or ss.history.items.len > upto) continue;
        const key: u64 = if (on_disk) s.slots.stats[i].used else (@as(u64, @intFromBool(parkedHome(s, i))) << 48) | ss.history.items.len;
        if (best == null or key < best_key) {
            best = i;
            best_key = key;
        }
    }
    return best;
}

/// A parked tool run's slot: it comes back to it soon.
fn parkedHome(s: *Scheduler, i: usize) bool {
    for (s.active.items) |t| if (t.slot_released and t.slot == i) return true;
    return false;
}

/// KV page bytes of a session's state, snapshot and `stash`, each page once (forks share
/// pages by place).
pub fn ownPages(ss: *Session, stash: ?*const Snapshot) u64 {
    var n: u64 = 0;
    for (ss.st.layers, 0..) |*ls, li| {
        const as = if (ls.attn) |*a| a else continue;
        const sn: ?*const [9]pages.Rows = if (ss.snap) |*x| (if (x.layers[li].kv) |*k| k else null) else null;
        const sh: ?*const [9]pages.Rows = if (stash) |x| (if (x.layers[li].kv) |*k| k else null) else null;
        for (as.tables(), 0..) |r, j| {
            n += r.heldBytes();
            if (sn) |k| n += apart(&k[j], r, null);
            if (sh) |k| n += apart(&k[j], r, if (sn) |o| &o[j] else null);
        }
    }
    return n;
}

/// Bytes of x's pages that neither `a` nor `b` holds at the same place.
fn apart(x: *const pages.Rows, a: *const pages.Rows, b: ?*const pages.Rows) u64 {
    var n: u64 = 0;
    for (x.pages.items, 0..) |p, k| {
        if (k < a.pages.items.len and a.pages.items[k] == p) continue;
        if (b) |y| if (k < y.pages.items.len and y.pages.items[k] == p) continue;
        n += x.pageBytes();
    }
    return n;
}

fn statePages(st: *engine.State) u64 {
    var n: u64 = 0;
    for (st.layers) |*ls| if (ls.attn) |*a| for (a.tables()) |r| {
        n += r.heldBytes();
    };
    return n;
}

/// What one settle freed, for its log line.
const Tally = struct {
    before: usize,
    entries: usize = 0,
    convs: usize = 0,

    fn add(t: *Tally, f: Freed) void {
        if (f == .entry) t.entries += 1 else t.convs += 1;
    }

    fn log(t: Tally) void {
        if (t.entries + t.convs == 0 or builtin.is_test) return;
        const mib = (t.before -| pages.live_bytes.load(.monotonic)) >> 20;
        std.debug.print("zn serve: room for a request: dropped {d} prefix entries and {d} idle conversations ({d} MiB of KV)\n", .{ t.entries, t.convs, mib });
    }
};

test {
    _ = @import("kv_share_test.zig");
}
