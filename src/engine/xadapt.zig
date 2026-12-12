//! Adaptive VRAM (docs/26 §5.2): the expert cache's slabs and the resident expert layers
//! follow free VRAM. The governor thread decides a budget (gov/vram.zig) every 250 ms;
//! placement.split turns it into layers and slots a layer. The step thread works toward it
//! after each step's fills (XCache.after_step), the governor while no request runs (its
//! gate). Shrinking happens at once: cache slabs unmapped, layers freed. Growing is spread:
//! a few slabs a step, a new resident layer filled a few experts a step and published whole.
//! A refused allocation of ours (hal.oom_hook) shrinks on the step thread and retries.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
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
const MiB = 1 << 20;

/// The adapter the OOM hook shrinks (serve has one).
pub var active: ?*Adapt = null;
/// ZINC_MIRROR_BORROW=1: the cache holds the attention mirror's unbuilt room (the mirror takes
/// it back as the context grows, mirrorGrant) rather than leaving it free from the start.
pub var borrow = false;
/// What the cache leaves free of the unbuilt mirror while borrowing (its next growth).
pub const borrow_keep: u64 = 64 << 20;

pub const Report = struct { budget_mb: ?u64, held_mb: u64, free_mb: u64, reserve_mb: u64, cache_mb: u64, slab_mb: u64, slots_a_layer: usize, resident_layers: usize, filling_layer: ?usize, grows: u64, shrinks: u64, oom_retries: u64, layers_published: u64, layers_dropped: u64, last_shrink_ms: f64, max_shrink_ms: f64, last_freed_mb: u64, last_grow_mb: u64, decided: struct { grows: u64, shrinks: u64 } };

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
    dev: ?*const @import("devstep.zig").Dev = null, // its attention mirror (reserve)
    st: Stats = .{},
    /// Prefill ring bytes we granted (xpfGrant): our own allocation, not pressure - the
    /// controller adds it back to free (see decide) while the ring is held.
    xpf_held: std.atomic.Value(u64) = .init(0),

    pub fn create(gpa: std.mem.Allocator, x: *XCache, model: *const Model, nres: usize, cfg: vram.Config) !*Adapt {
        const a = try gpa.create(Adapt);
        errdefer gpa.destroy(a);
        var ml: usize = 0;
        while (ml < model.layers.len and bpx.cacheable(model.layers[ml].moe.bp.?)) ml += 1;
        a.* = .{ .gpa = gpa, .x = x, .model = model, .nres = nres, .max_layers = ml, .ctl = vram.Ctl.init(cfg, gov.nowMs()), .sbuf = &.{}, .w = placement.want.fromEnv(), .z = .{ .trunk = .{ 0, 0, 0 }, .mirror_tok = 0, .mtp_dense = 0, .mtp_tok = 0, .slot = x.slot_bytes, .layers = x.layers, .experts = x.experts, .experts_file = 0, .conv_tok = 0, .conv_fixed = 0 } };
        const n = nbuf * x.slot_bytes;
        a.sbuf = if (B.allocHostRing(n)) |r| blk: {
            a.pin = r;
            break :blk @as([*]u8, @ptrCast(r.host_ptr.?))[0..n];
        } else |_| try gpa.alloc(u8, n);
        a.ev = B.createEvent();
        a.held.store(x.heldBytes(), .monotonic);
        a.st.last_quota = x.quota;
        a.st.last_res = nres;
        // No VRAM-dependent seed: the controller grows from what is held on the first
        // calm poll (serve's setCap has run by then, so ceiling/reserve/busy all apply).
        // calm_since in the past: that first poll may grow at once, through Ctl.step.
        a.ctl.want = x.heldBytes();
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

    /// The admin `vram` cap (bytes of VRAM for all of zn, 0: none) bounds what this holds.
    pub fn setCap(a: *Adapt, cap: u64) void {
        const room = if (cap == 0) none else if (placement.current) |p| placement.adaptRoom(p, cap) else cap;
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

    /// The governor thread, every poll: free VRAM in, a budget out. (free = the caller's
    /// free-VRAM source; tests feed a mocked one.) Our own prefill ring (xpf_held) is added
    /// back: it is already-granted VRAM, not another process's pressure, so it must not
    /// shrink the cache it was granted beside.
    pub fn decide(a: *Adapt, now: u64, free: u64) void {
        const eff = free +| a.xpf_held.load(.monotonic);
        a.free.store(eff, .monotonic);
        if (a.refused.swap(false, .acq_rel)) a.ctl.refused(now, a.held.load(.monotonic));
        const b = a.ctl.step(.{ .now_ms = now, .free = eff, .held = a.held.load(.monotonic), .reserve = a.reserve(), .ceiling = a.ceiling.load(.monotonic), .busy = a.busy.load(.monotonic) }) orelse return;
        a.budget.store(b, .release);
    }

    /// VRAM of ours still to come: the MTP head, and the attention mirror's planned room
    /// (it sizes itself from free VRAM, so growth must not take it).
    pub fn reserve(a: *const Adapt) u64 {
        const long = @import("attn_dev.zig").AttnDev.long_total.load(.monotonic); // taken on demand, every mirror
        const planned = @max(long, if (placement.current) |p| p.attn_bytes else 0) + (if (placement.current) |p| p.gather_bytes else 0);
        const made = if (a.dev) |d| (if (d.ad) |ad| ad.bytes() else 0) else 0;
        const room = if (borrow) @min(planned -| made, borrow_keep) else planned -| made;
        return placement.mtp_pending + placement.mtp_want.load(.monotonic) + room;
    }

    const Target = struct { layers: usize, slots: usize };

    fn target(a: *const Adapt, b: u64) Target {
        var w = a.w;
        w.adaptive = true; // runtime budgets only: 1-7 slots in 64 MB grains (placement.Want)
        const s = policy(a.z, b, w);
        const layers = if (a.w.xres_layers != null) a.nres else @min(s.layers, a.max_layers);
        const slots = if (a.w.xcache_mb != null or a.x.region.fixed) a.x.quota else s.slots;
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
        const left = (t.slots != x.quota or (t.layers > a.nres and a.nres < a.max_layers)) and !a.refused.load(.monotonic);
        a.busy.store(left, .monotonic);
        return left;
    }

    /// A grow was refused: no retry until the governor decides again (its calm restarts).
    fn refuse(a: *Adapt) void {
        a.refused.store(true, .release);
        a.budget.store(none, .release);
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
        a.decide(now, m.free);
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
            .reserve_mb = a.reserve() / MiB,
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
    a.budget.store(h -| (bytes + 64 * MiB), .release);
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

/// xpf.planner: prefill's expert ring gets free VRAM less 300 MB; if that is short of its
/// least, the cache gives the rest back first. The granted ring is recorded in xpf_held so
/// the governor's next poll adds it back to free (our own grant is not pressure); the
/// caller clears it when the ring is released (xpfSyncHeld after release/deinit, and on
/// a grant that shrinks). The governor regrows the cache after the calm.
pub fn xpfGrant(min: u64, want: u64) u64 {
    const a = active;
    const avail = (if (B.memInfo()) |m| m.free else 0) -| (300 * MiB);
    var got: u64 = undefined;
    if (avail >= min) {
        got = @min(want, avail);
    } else if (oomHook(min - avail)) {
        got = (if (B.memInfo()) |m| m.free else 0) -| (300 * MiB);
    } else got = avail;
    if (a) |ad| ad.xpf_held.store(got, .release);
    return got;
}

/// Clear the prefill ring's held-bytes credit (xpf.release calls it; tests call it too).
pub fn xpfRelease() void {
    if (active) |a| a.xpf_held.store(0, .release);
}

test {
    _ = @import("xadapt_test.zig");
}
