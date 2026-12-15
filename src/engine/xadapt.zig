//! Adaptive VRAM (docs/26 §5.2): the expert cache's slabs and the resident expert layers
//! follow free VRAM. The governor thread decides a budget (gov/vram.zig) every 250 ms;
//! placement.split turns it into layers and slots a layer. The step thread works toward it
//! after each step's fills (XCache.after_step), the governor while no request runs (its
//! gate). Shrinking happens at once: cache slabs unmapped, layers freed. Growing is spread:
//! a few slabs a step, a new resident layer filled a few experts a step and published whole.
//! A refused allocation of ours (hal.oom_hook) shrinks on the step thread and retries.
//! Pressure is what the ledger (mem.zig) does not account for: zn's own allocations move
//! the cache byte for byte, never the grant (gov/vram.zig cacheBudget).
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const mem = @import("../mem/mem.zig");
const B = hal.Backend;
const XCache = @import("xcache.zig").XCache;
const Gpu = @import("gpu.zig").Gpu;
const placement = @import("placement.zig");
const bpx = @import("bpx.zig");
const Model = @import("model.zig").Model;
const vram = @import("../gov/vram.zig");
const gov = @import("../gov/governor.zig");

/// Experts filled into a layer being made resident a step, and a chunk between requests.
pub var fill_step: usize = 4;
pub var fill_idle: usize = 32;
/// Cache growth a step (between requests: all of it).
pub var grow_step: usize = 256 << 20;
/// Layers and slots a layer for a budget: placement's rule (tests and other policies swap it).
pub var policy: *const fn (placement.Sizes, u64, placement.Want) placement.Split = placement.split;
const nbuf = 8; // pinned staging slots
pub const none = std.math.maxInt(u64);
/// Free and total VRAM, as hal.Backend.memInfo reads them.
pub const Vram = struct { free: u64, total: u64 };
const MiB = 1 << 20;

/// The adapter the OOM hook shrinks (serve has one).
pub var active: ?*Adapt = null;
/// ZINC_MIRROR_BORROW=1: the cache holds the attention mirror's unbuilt room (the mirror takes
/// it back as the context grows, mirrorGrant) rather than leaving it free from the start.
pub var borrow = false;
/// What the cache leaves free of the unbuilt mirror while borrowing (its next growth).
pub const borrow_keep: u64 = 64 << 20;

pub const Report = struct { budget_mb: ?u64, held_mb: u64, free_mb: u64, outside_mb: u64, others_mb: u64, plans_mb: u64, grant_mb: u64, keep_mb: u64, keep_set: bool, cache_max_mb: ?u64, cache_mb: u64, slab_mb: u64, slots_a_layer: usize, resident_layers: usize, filling_layer: ?usize, grows: u64, shrinks: u64, oom_retries: u64, layers_published: u64, layers_dropped: u64, last_shrink_ms: f64, max_shrink_ms: f64, last_freed_mb: u64, last_grow_mb: u64, decided: struct { grows: u64, shrinks: u64 } };

pub const Stats = struct { grows: u64 = 0, shrinks: u64 = 0, oom: u64 = 0, last_shrink_us: u64 = 0, max_shrink_us: u64 = 0, last_freed: u64 = 0, last_grow: u64 = 0, published: u64 = 0, dropped: u64 = 0, last_quota: usize = 0, last_res: usize = 0 };

pub const Adapt = struct {
    gpa: std.mem.Allocator,
    x: *XCache,
    model: *const Model,
    z: placement.Sizes,
    w: placement.Want,
    nres: usize, // layers [0, nres) resident
    max_layers: usize, // the leading layers that can be (up to 4-bit formats)
    ctl: vram.Ctl,
    budget: std.atomic.Value(u64) = .init(none),
    held: std.atomic.Value(u64) = .init(0),
    free: std.atomic.Value(u64) = .init(0),
    ceiling: std.atomic.Value(u64) = .init(none), // what the controller sees: `cap`, or 0 while released
    cap: std.atomic.Value(u64) = .init(none), // the admin cap's room (setCap)
    released: std.atomic.Value(bool) = .init(false), // idle or paused (gov/idle.zig)
    busy: std.atomic.Value(bool) = .init(false),
    refused: std.atomic.Value(bool) = .init(false),
    mu: std.atomic.Mutex = .unlocked,
    step_tid: std.atomic.Value(std.Thread.Id) = .init(0),
    stage: ?struct { li: usize, p: hal.DevPtr, next: usize = 0 } = null,
    sbuf: []u8,
    pin: hal.HostRing = .{},
    ev: hal.Event = null,
    st: Stats = .{},
    outside: std.atomic.Value(u64) = .init(0), // the last poll's ledger, for the report
    other: std.atomic.Value(u64) = .init(0),
    plans: std.atomic.Value(u64) = .init(0),
    seeded: bool = false, // the grant (ctl.want) is set from the ledger at the first poll
    cache_max: u64 = none, // the operator's cap on the experts' VRAM (placement.cacheMax)
    mtp_failed: u64 = none, // held when mtpGrant's shrink last fell short (not asked again)

    pub fn create(gpa: std.mem.Allocator, x: *XCache, model: *const Model, nres: usize, cfg: vram.Config) !*Adapt {
        const a = try gpa.create(Adapt);
        errdefer gpa.destroy(a);
        var ml: usize = 0;
        while (ml < model.layers.len and bpx.cacheable(model.layers[ml].moe.bp.?)) ml += 1;
        a.* = .{ .gpa = gpa, .x = x, .model = model, .nres = nres, .max_layers = ml, .ctl = vram.Ctl.init(cfg, gov.nowMs()), .sbuf = &.{}, .cache_max = placement.cacheMax() orelse none, .w = placement.want.fromEnv(), .z = .{ .trunk = .{ 0, 0, 0 }, .mirror_tok = 0, .mtp_dense = 0, .mtp_tok = 0, .slot = x.slot_bytes, .layers = x.layers, .experts = x.experts, .experts_file = 0, .conv_tok = 0, .conv_fixed = 0 } };
        const n = nbuf * x.slot_bytes;
        a.sbuf = if (B.allocHostRing(n)) |r| blk: {
            a.pin = r;
            break :blk @as([*]u8, @ptrCast(r.host_ptr.?))[0..n];
        } else |_| try gpa.alloc(u8, n);
        a.ev = B.createEvent();
        a.held.store(x.heldBytes(), .monotonic);
        a.st.last_quota = x.quota;
        a.st.last_res = nres;
        // No VRAM-dependent seed: the first poll sets the grant to what zn holds and plans,
        // then may grow at once (calm_since in the past), through Ctl.step.
        a.ctl.calm_since = gov.nowMs() -| cfg.calm_ms;
        x.after_step = .{ .ctx = a, .f = afterStep };
        return a;
    }

    /// After the governor has stopped; before the cache goes.
    pub fn destroy(a: *Adapt) void {
        if (active == a) active = null;
        a.x.after_step = null;
        B.syncStream(a.x.gpu.stream) catch {};
        if (a.stage) |s| B.free(s.p);
        if (a.ev != null) B.destroyEvent(a.ev);
        if (a.pin.host_ptr != null) B.freeHostRing(&a.pin) else a.gpa.free(a.sbuf);
        a.gpa.destroy(a);
    }

    pub fn hook(a: *Adapt) gov.VramHook {
        return .{ .ctx = a, .decide = decideHook, .apply = applyHook, .json = jsonHook };
    }

    /// The admin `vram` cap (bytes of VRAM for all of zn, 0: none) bounds the grant.
    pub fn setCap(a: *Adapt, cap: u64) void {
        const room = if (cap == 0) none else cap;
        a.cap.store(room, .monotonic);
        if (!a.released.load(.acquire)) a.ceiling.store(room, .monotonic);
    }

    /// Idle release: the controller sees no room, so it gives the VRAM back.
    pub fn release(a: *Adapt) void {
        a.released.store(true, .release);
        a.ceiling.store(0, .monotonic);
    }

    /// Wake: the cap as it is now (an admin setCap while released counts).
    pub fn restore(a: *Adapt) void {
        a.released.store(false, .release);
        a.ceiling.store(a.cap.load(.monotonic), .monotonic);
    }

    /// Ask for a budget directly (tests, bench).
    pub fn setBudget(a: *Adapt, b: u64) void {
        a.budget.store(b, .release);
    }

    /// The governor thread, every poll (tests feed a mocked `v`). Outside = what the
    /// ledger does not hold; Ctl keeps zn's grant under total - outside - keep (shrink at
    /// once, grow after a calm); the cache gets the grant less zn's other VRAM.
    pub fn decide(a: *Adapt, now: u64, v: Vram) void {
        if (!a.mu.tryLock()) return; // mid-resize: the ledger and `held` disagree for now
        defer a.mu.unlock();
        const h = a.held.load(.monotonic);
        const out = v.total -| v.free -| (mem.vramHeld() + mem.kernels.load(.monotonic));
        const o = others(h);
        a.free.store(v.free, .monotonic);
        a.outside.store(out, .monotonic);
        a.other.store(o.held, .monotonic);
        a.plans.store(o.plans, .monotonic);
        if (!a.seeded) a.ctl.want = o.held + o.plans + h;
        a.seeded = true;
        if (a.refused.swap(false, .acq_rel)) a.ctl.refused(now, o.held + o.plans + h);
        // under the cap zn holds at most its other VRAM, plans and the cap: a grant past
        // that would read a program arriving in the room the cap leaves as pressure (at
        // the top no growth is asked; one past it comes back down)
        const top = if (a.cache_max == none) none else o.held +| o.plans +| a.cache_max;
        a.ctl.want = @min(a.ctl.want, top);
        const n = a.ctl.shrinks;
        _ = a.ctl.step(.{ .now_ms = now, .free = v.total -| out -| a.ctl.want, .held = a.ctl.want, .ceiling = a.ceiling.load(.monotonic), .busy = a.busy.load(.monotonic) or a.ctl.want >= top });
        a.ctl.want = @min(a.ctl.want, top);
        const p: vram.Pool = .{ .total = v.total, .outside = out, .other = o.held, .plans = o.plans, .held = h, .keep = a.ctl.cfg.headroom, .cap = a.cache_max };
        if (vram.cacheBudget(p, a.ctl.want, a.ctl.shrinks != n)) |b| a.budget.store(b, .release);
    }

    /// zn's VRAM besides this cache (`h`): every other account and the kernels (untagged
    /// ones too: they are ours); and what is still to come: the mirror's planned room (or
    /// the long grants) past what the mirrors hold, the prefill gather's, the MTP head's.
    pub fn others(h: u64) struct { held: u64, plans: u64 } {
        const V = struct {
            fn of(x: mem.Vram) u64 {
                return mem.vram.getPtrConst(x).get();
            }
        };
        const p = placement.current;
        const plan = @max(@import("attn_dev.zig").AttnDev.long_total.load(.monotonic), if (p) |q| q.attn_bytes else 0);
        const room = if (borrow) @min(plan -| V.of(.mirror), borrow_keep) else plan -| V.of(.mirror);
        const gather = (if (p) |q| q.gather_bytes else 0) -| V.of(.prefill);
        var n = mem.kernels.load(.monotonic) + (V.of(.experts) -| h);
        for (std.enums.values(mem.Vram)) |x| if (x != .experts) {
            n += V.of(x); // every account: a new one is zn's too
        };
        return .{ .held = n, .plans = room + gather + placement.mtp_pending + placement.mtp_want.load(.monotonic) };
    }

    const Target = struct { layers: usize, slots: usize };

    fn target(a: *const Adapt, b0: u64) Target {
        const b = @min(b0, a.cache_max); // a budget set directly (setBudget) too
        var w = a.w;
        w.adaptive = true; // runtime budgets only: 1-7 slots in 64 MB grains (placement.Want)
        const s = policy(a.z, b, w);
        const layers = if (a.w.xres_layers != null) a.nres else @min(s.layers, a.max_layers);
        var slots = if (a.w.xcache_mb != null or a.x.region.fixed) a.x.quota else s.slots;
        // under a cap, a layer being filled sits beside the slots of every layer not yet
        // resident (its own until it is published): fewer slots meanwhile, whole slabs
        if (a.cache_max != none and layers > a.nres and a.nres < a.max_layers and !a.x.region.fixed) {
            const x = a.x;
            const left = a.cache_max -| (a.nres + 1) * x.experts * x.slot_bytes;
            const sb = @max(1, x.region.slab);
            slots = @min(slots, left / sb * sb / @max(1, (x.layers - a.nres) * x.stride));
        }
        return .{ .layers = layers, .slots = slots };
    }

    /// Work toward the budget: shrinks whole, grows a step's worth (all of it when idle).
    /// Under mu. True if work is left.
    pub fn work(a: *Adapt, idle: bool) bool {
        const b = a.budget.load(.acquire);
        if (b == none) return false;
        const x = a.x;
        const t = a.target(b);
        const t0 = Gpu.now();
        const before = x.heldBytes() + a.stageBytes();
        var shrank = false;
        if (a.stage != null and t.layers <= a.nres) {
            B.syncStream(x.gpu.stream) catch {};
            B.free(a.stage.?.p);
            a.stage = null;
            shrank = true;
        }
        const qn = a.nres;
        while (a.nres > t.layers) {
            const li = a.nres - 1;
            const p = x.res[li];
            x.setResident(li, 0) catch unreachable; // (res exists: li was resident)
            B.syncStream(x.gpu.stream) catch {};
            B.free(p);
            a.nres -= 1;
            a.st.dropped += 1;
            shrank = true;
        }
        var q = x.quota;
        if (t.slots < q) q = t.slots else if (t.slots > q) {
            const per = @max(1, (x.layers - a.nres) * x.stride);
            q = if (idle) t.slots else @min(t.slots, q + @max(1, grow_step / per));
        }
        shrank = shrank or q < x.quota;
        if (q != x.quota or qn != a.nres) a.setQuota(q);
        if (t.layers > a.nres and a.nres < a.max_layers) a.growLayer(if (idle) fill_idle else fill_step);
        const after = x.heldBytes() + a.stageBytes();
        a.held.store(after, .monotonic);
        if (shrank and after < before) {
            const us = (Gpu.now() - t0) / 1000;
            a.st.shrinks += 1;
            a.st.last_shrink_us = us;
            a.st.max_shrink_us = @max(a.st.max_shrink_us, us);
            a.st.last_freed = before - after;
        } else if (after > before) {
            a.st.grows += 1;
            a.st.last_grow = after - before;
        }
        // log a grow/shrink once, when the target actually changes shape
        if (x.quota != a.st.last_quota or a.nres != a.st.last_res) {
            const dir: []const u8 = if (after >= before and (x.quota > a.st.last_quota or a.nres > a.st.last_res)) "grows" else "shrinks";
            std.debug.print("zn: VRAM expert cache {s}: {d} slots a layer, {d} resident layers, held {d} MB\n", .{ dir, x.quota, a.nres, after / MiB });
            a.st.last_quota = x.quota;
            a.st.last_res = a.nres;
        }
        // against the target now: a layer just published changes it under a cap (target)
        const tn = if (a.cache_max == none) t else a.target(b);
        const left = (tn.slots != x.quota or (tn.layers > a.nres and a.nres < a.max_layers)) and !a.refused.load(.monotonic);
        a.busy.store(left, .monotonic);
        return left;
    }

    /// A grow was refused: no retry until the governor decides again (its calm restarts).
    fn refuse(a: *Adapt) void {
        a.refused.store(true, .release);
        a.budget.store(none, .release);
    }

    /// What a shrink could give back: the slots unless pinned (ZINC_XCACHE_MB, a fixed
    /// region), the resident layers unless pinned (ZINC_XRES_LAYERS), a layer being filled.
    fn movable(a: *const Adapt) u64 {
        const x = a.x;
        const slots = x.region.bytes();
        const res = x.heldBytes() -| slots;
        return (if (a.w.xcache_mb != null or x.region.fixed) 0 else slots) + (if (a.w.xres_layers != null) 0 else res) + a.stageBytes();
    }

    fn stageBytes(a: *const Adapt) u64 {
        return if (a.stage != null) a.x.experts * a.x.slot_bytes else 0;
    }

    fn setQuota(a: *Adapt, q: usize) void {
        a.x.setQuota(a.nres, q) catch |e| {
            if (e != error.Fixed) a.refuse();
            // the old quota for the new set of layers, else none (frees, never maps)
            a.x.setQuota(a.nres, a.x.quota) catch a.x.setQuota(a.nres, 0) catch {};
        };
    }

    /// Fill the next layer `n` experts further; publish it when whole.
    fn growLayer(a: *Adapt, n: usize) void {
        const x = a.x;
        if (a.stage == null) {
            const p = B.allocFor(.experts, x.experts * x.slot_bytes) catch {
                a.refuse();
                return;
            };
            a.stage = .{ .li = a.nres, .p = p };
        }
        const s = &a.stage.?;
        const bp = a.model.layers[s.li].moe.bp.?;
        var left = n;
        while (left > 0 and s.next < x.experts) {
            B.syncEvent(a.ev) catch {}; // the last uploads have read sbuf
            const k = @min(left, nbuf, x.experts - s.next);
            for (0..k) |i| {
                const e = s.next + i;
                const buf = a.sbuf[i * x.slot_bytes ..][0..x.slot_bytes];
                x.stage(&bp.gu[e], &bp.dn[e], buf);
                B.upload(s.p + e * x.slot_bytes, buf, x.gpu.stream) catch {
                    a.refuse();
                    return;
                };
            }
            B.recordEvent(a.ev, x.gpu.stream) catch {};
            s.next += k;
            left -= k;
        }
        if (s.next < x.experts) return;
        B.syncEvent(a.ev) catch {};
        x.setResident(s.li, s.p) catch return;
        a.stage = null;
        a.nres += 1;
        a.st.published += 1;
        a.setQuota(x.quota); // its slots go
    }

    fn afterStep(ctx: *anyopaque) void {
        const a: *Adapt = @ptrCast(@alignCast(ctx));
        a.step_tid.store(std.Thread.getCurrentId(), .monotonic);
        const b = a.budget.load(.acquire);
        if (b == none) return;
        const t = a.target(b);
        if (t.slots == a.x.quota and t.layers == a.nres and a.stage == null) return;
        if (!a.mu.tryLock()) return;
        defer a.mu.unlock();
        _ = a.work(false);
    }

    fn decideHook(ctx: *anyopaque, now: u64) void {
        const a: *Adapt = @ptrCast(@alignCast(ctx));
        const m = B.memInfo() orelse return;
        a.decide(now, .{ .free = m.free, .total = m.total });
    }

    fn applyHook(ctx: *anyopaque) bool {
        const a: *Adapt = @ptrCast(@alignCast(ctx));
        if (!a.mu.tryLock()) return true; // the step thread has it
        defer a.mu.unlock();
        return a.work(true);
    }

    /// The current VRAM plan and counts, for /health and /zinc/stats (racy reads: a report).
    pub fn report(a: *const Adapt) Report {
        const b = a.budget.load(.monotonic);
        const x = a.x;
        const s = a.st;
        return .{
            .budget_mb = if (b == none) null else b / MiB,
            .held_mb = a.held.load(.monotonic) / MiB,
            .free_mb = a.free.load(.monotonic) / MiB,
            .outside_mb = a.outside.load(.monotonic) / MiB,
            .others_mb = a.other.load(.monotonic) / MiB,
            .plans_mb = a.plans.load(.monotonic) / MiB,
            .grant_mb = if (a.seeded) a.ctl.want / MiB else 0,
            .keep_mb = a.ctl.cfg.headroom / MiB,
            .keep_set = placement.keepSet() != null,
            .cache_max_mb = if (a.cache_max == none) null else a.cache_max / MiB,
            .cache_mb = x.region.bytes() / MiB,
            .slab_mb = x.region.slab / MiB,
            .slots_a_layer = x.quota,
            .resident_layers = a.nres,
            .filling_layer = if (a.stage) |st| st.li else null,
            .grows = s.grows,
            .shrinks = s.shrinks,
            .oom_retries = s.oom,
            .layers_published = s.published,
            .layers_dropped = s.dropped,
            .last_shrink_ms = @as(f64, @floatFromInt(s.last_shrink_us)) / 1000,
            .max_shrink_ms = @as(f64, @floatFromInt(s.max_shrink_us)) / 1000,
            .last_freed_mb = s.last_freed / MiB,
            .last_grow_mb = s.last_grow / MiB,
            .decided = .{ .grows = a.ctl.grows, .shrinks = a.ctl.shrinks },
        };
    }

    pub fn json(a: *const Adapt, alloc: std.mem.Allocator) ![]u8 {
        return std.json.Stringify.valueAlloc(alloc, a.report(), .{});
    }

    fn jsonHook(ctx: *anyopaque, alloc: std.mem.Allocator) anyerror![]u8 {
        const a: *Adapt = @ptrCast(@alignCast(ctx));
        return a.json(alloc);
    }
};

/// hal.oom_hook: an allocation of ours was refused. On the step thread, outside a graph
/// capture: give back its size plus 64 MB from the budget at once, so the caller can retry.
/// Allocations that get no oomHook retry (listed so nobody assumes cover):
/// - off the step thread (step_tid check): attn_dev's mirror pages, pf_attn's prefill
///   buffers, xpf's ring, the xcache slabs themselves, vision's tower - a refusal there
///   fails the request/call; the next governor poll shrinks the cache anyway.
/// - during graph capture (gpu.mode != .direct): allocations inside a captured step.
/// - on a thread that never ran a step (step_tid still 0): everything before decode.
/// The hook itself only ever runs on the step thread, outside a capture, holding mu.
pub fn oomHook(bytes: usize) bool {
    const a = active orelse return false;
    if (std.Thread.getCurrentId() != a.step_tid.load(.monotonic)) return false;
    if (a.x.gpu.mode != .direct or !a.mu.tryLock()) return false;
    defer a.mu.unlock();
    const h = a.x.heldBytes() + a.stageBytes();
    if (h == 0) return false;
    a.st.oom += 1;
    a.budget.store(h -| (bytes +| 64 * MiB), .release);
    a.refused.store(true, .release);
    B.syncStream(a.x.gpu.stream) catch return false;
    _ = a.work(false);
    return a.x.heldBytes() + a.stageBytes() < h;
}

/// attn_dev.grant: the mirror wants `bytes` free past `keep`; the cache gives back the rest.
pub fn mirrorGrant(bytes: u64, keep: u64) void {
    const avail = (if (B.memInfo()) |m| m.free else 0) -| keep;
    if (avail < bytes) _ = oomHook(bytes - avail);
}

/// xpf.planner: prefill's expert ring gets free VRAM less `keep` (the controller's: the
/// ring borrows the band, the cache stays); if that is short of its least, the cache gives
/// the rest back first. The governor regrows the cache after the calm.
pub fn xpfGrant(min: u64, want: u64) u64 {
    const keep = if (active) |a| a.ctl.cfg.headroom else 512 * MiB;
    const avail = (if (B.memInfo()) |m| m.free else 0) -| keep;
    if (avail >= min) return @min(want, avail);
    if (oomHook(min - avail)) return (if (B.memInfo()) |m| m.free else 0) -| keep;
    return avail;
}

/// mtp_x.room: the MTP head's experts want `bytes` free past keep; the cache gives back the
/// rest at once when it could (all or none: part of the room loads nothing), not again
/// while it holds what it held when that failed. On the step thread (oomHook; Mtp.roundDone
/// runs there, after the round: scheduler.zig loop, decode.zig accept). True: room now.
pub fn mtpGrant(bytes: u64) bool {
    const a = active orelse return false;
    const keep = a.ctl.cfg.headroom;
    const avail = (if (B.memInfo()) |m| m.free else 0) -| keep;
    if (avail >= bytes) return true;
    const h = a.held.load(.monotonic);
    if (a.movable() < bytes - avail or h == a.mtp_failed) return false;
    const oom = a.st.oom;
    if (oomHook(bytes - avail) and (if (B.memInfo()) |m| m.free else 0) -| keep >= bytes) return true;
    // (only a shrink that ran and fell short: a hook that could not run, the governor's
    // poll holding the lock, asks again next round)
    if (a.st.oom != oom) a.mtp_failed = a.held.load(.monotonic);
    return false;
}

/// VRAM left free for the desktop and other programs (the owner's one margin a pool):
/// the operator's (placement.keepSet: --vram-keep, ZINC_VRAM_KEEP_MB, config), else
/// 0.25 GiB on a card with no display, 0.5 GiB with one or when it cannot be told.
pub fn keepFor() u64 {
    if (placement.keepSet()) |k| return k;
    return if (hal.displayOn() == false) 256 * MiB else 512 * MiB;
}

test {
    _ = @import("xadapt_test.zig");
    _ = @import("vram_share_test.zig");
}

test "keepFor: the operator's keep when set" {
    const saved = placement.want.keep;
    defer placement.want.keep = saved;
    placement.want.keep = 3 << 30;
    try std.testing.expectEqual(@as(u64, 3 << 30), keepFor());
}

test "ledger tags: zn's other VRAM is the same sum whichever account holds the bytes" {
    const saved = mem.vram;
    defer mem.vram = saved;
    const At = struct {
        fn others(untagged: u64, vision: u64, experts: u64, mtp: u64, h: u64) u64 {
            mem.vram = .initFill(.{});
            for ([_]struct { mem.Vram, u64 }{ .{ .untagged, untagged }, .{ .vision, vision }, .{ .experts, experts }, .{ .mtp, mtp }, .{ .trunk, 7 << 20 } }) |x| mem.vram.getPtr(x[0]).take(x[1]);
            return Adapt.others(h).held;
        }
    };
    const h = 96 << 20; // the cache's own: slots and resident layers
    // the vision tower untagged, then in its own account
    try std.testing.expectEqual(At.others(5 << 20, 0, h, 0, h), At.others(0, 5 << 20, h, 0, h));
    // the MTP head's experts (one resident layer) in experts beside the cache, then in mtp
    try std.testing.expectEqual(At.others(0, 0, h + (24 << 20), 0, h), At.others(0, 0, h, 24 << 20, h));
}
