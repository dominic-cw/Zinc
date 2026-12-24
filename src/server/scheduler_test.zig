//! The scheduler on the tiny model: concurrent requests give each one's sequential reply.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const engine = @import("../engine/model.zig");
const Session = engine.Session;
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const sampler = @import("../tok/sampler.zig");
const Gpu = @import("../engine/gpu.zig").Gpu;
const offload = @import("../engine/offload.zig");
const devstep = @import("../engine/devstep.zig");
const Image = @import("../engine/session.zig").Image;

pub const Rig = struct {
    ckpt: engine.Checkpoint,
    model: engine.Model,
    gpu: ?*Gpu = null,
    dev: ?*devstep.Dev = null,

    pub fn init(r: *Rig, gpa: std.mem.Allocator, on_gpu: bool) !void {
        r.* = .{ .ckpt = engine.Checkpoint.init(gpa), .model = undefined };
        errdefer r.ckpt.deinit();
        try r.ckpt.addSafetensors(engine.testdata.model);
        r.model = try engine.Model.init(gpa, &r.ckpt, engine.testdata.config);
        errdefer r.model.deinit();
        if (!on_gpu) return;
        r.gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest; // no GPU: nothing leaks
        errdefer r.gpu.?.deinit();
        _ = try offload.upload(r.gpu.?, &r.model, .{ .reserve = 0 });
        r.dev = try devstep.Dev.init(gpa, r.gpu.?, &r.model);
    }

    pub fn deinit(r: *Rig) void {
        if (r.dev) |d| d.deinit();
        r.model.deinit();
        r.ckpt.deinit();
        if (r.gpu) |g| g.deinit();
    }

    pub fn settings(r: *Rig) @import("slots.zig").Settings {
        return .{ .max_context = 4096, .gpu = r.gpu, .dev = r.dev, .prefill_chunk = 4 };
    }
};

pub const Client = struct {
    prompt: []const u32,
    max: usize = 12,
    params: sampler.SampleParams = .{},
    seed: u64 = 1,
    cancel_after: ?usize = null,
    fail_ping: bool = false, // its keep-alive fails: it left during prefill
    leave: std.atomic.Value(bool) = .init(false), // set later: its next keep-alive fails (left while paused)
    limit: engine.gen_limit.Limit = .{},
    images: []const Image = &.{},
    stops: @FieldType(Session, "stops") = .{}, // its stop strings, as serve's filter sees them
    watch: @import("stops.zig").Watch = .{},
    guard_repeat: bool = false,
    // results
    got: std.ArrayList(u32) = .empty,
    err: ?anyerror = null,
    truncated: bool = false,
    reused: usize = 0,
    looping: bool = false,
    pings: std.atomic.Value(u64) = .init(0), // keep-alives lane.run handed its hook
    cut: ?engine.gen_limit.Why = null,

    fn onToken(c: *Client, id: u32) !void {
        if (c.cancel_after) |k| if (c.got.items.len == k) return error.ClientDisconnected;
        if (try c.watch.hit(testing.allocator, id)) {
            std.Io.sleep(testing.io, .fromMilliseconds(20), .awake) catch {}; // a slow client
            return error.StopSequence;
        }
        try c.got.append(testing.allocator, id);
    }

    pub fn run(c: *Client, s: *Scheduler, m: *const engine.Model) void {
        var f = Session.front(testing.allocator, m, s.runner(), 4096);
        f.prng = .init(c.seed);
        f.images = c.images;
        f.stops = c.stops;
        f.guard_repeat = c.guard_repeat;
        c.watch = .{ .tok = c.stops.tok, .filt = .{ .stops = c.stops.list } };
        defer c.watch.deinit(testing.allocator);
        f.limit = c.limit;
        const Gone = struct {
            fn hook(ctx: *anyopaque) anyerror!void {
                const x: *Client = @ptrCast(@alignCast(ctx));
                _ = x.pings.fetchAdd(1, .monotonic);
                if (x.fail_ping or x.leave.load(.acquire)) return error.SocketWriteFailed;
            }
        };
        f.st.chunk_hook = .{ .ctx = c, .f = Gone.hook };
        _ = f.generateStream(testing.allocator, c.prompt, c.max, null, c.params, c, onToken) catch |e| {
            c.err = e;
        };
        c.truncated = f.truncated;
        c.looping = f.looping;
        c.cut = f.limit.cut;
        c.reused = f.reused_tokens;
    }
};

/// Each client's reply from a fresh session of its own. After a GPU retirement
/// the shared Gpu/Dev are dead: the reference runs on the host path (null, null).
fn alone(gpa: std.mem.Allocator, rig: *Rig, c: *const Client) ![]u32 {
    const dead = @import("../gpu/hal.zig").ctxDead();
    return aloneOn(gpa, &rig.model, if (dead) null else rig.gpu, if (dead) null else rig.dev, c);
}

pub fn aloneOn(gpa: std.mem.Allocator, m: *const engine.Model, gpu: ?*Gpu, dev: ?*devstep.Dev, c: *const Client) ![]u32 {
    var s = try Session.init(gpa, m, null);
    defer s.deinit();
    s.st.gpu = gpu;
    s.st.dev = dev;
    s.st.trunk = dev;
    s.st.prefill_chunk = 4;
    s.prng = .init(c.seed);
    s.images = c.images;
    return s.generate(gpa, c.prompt, c.max, null, c.params);
}

/// The clients at once: none starts before all are queued, admitted in order (the first
/// prefills alone, so the next joins it: batches that do not hang on thread timing).
pub fn runAll(s: *Scheduler, m: *const engine.Model, cs: []Client) !void {
    var ts: [16]std.Thread = undefined;
    s.hold.store(true, .release);
    s.pause(); // waits out a tick already running
    s.unpause();
    for (cs, 0..) |*c, i| {
        ts[i] = try std.Thread.spawn(.{}, Client.run, .{ c, s, m });
        while (s.waiting() < i + 1) std.Thread.yield() catch {};
    }
    s.hold.store(false, .release);
    for (ts[0..cs.len]) |t| t.join();
}

pub const long = blk: {
    var p: [40]u32 = undefined;
    for (&p, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % 250);
    break :blk p;
};

/// Admit one grow ticket on a held (no-tick) scheduler: begin() runs, its
/// prompt is owned, and admission is signalled like pfTryBegin waits for.
fn admitGrow(s: *Scheduler, prompt: []const u32) !*@import("lane.zig").Ticket {
    const Ticket = @import("lane.zig").Ticket;
    const t = try testing.allocator.create(Ticket);
    errdefer testing.allocator.destroy(t);
    const owned0 = try testing.allocator.dupe(u32, prompt);
    errdefer testing.allocator.free(owned0);
    t.* = .{ .prompt = owned0, .images = &.{}, .max_tokens = 0, .stop_id = null, .params = .{}, .prng = .init(0), .grow_mode = true };
    try s.begin(t, try s.slots.pickIndex(prompt, &.{}));
    testing.allocator.free(owned0); // begin() copied owned0 into t.owned
    return t;
}

fn boundedWait(done: *std.atomic.Value(bool), timeout_ms: u64) bool {
    var waited: u64 = 0;
    while (!done.load(.acquire)) {
        if (waited >= timeout_ms) return false;
        std.Io.sleep(testing.io, .fromMilliseconds(5), .awake) catch {};
        waited += 5;
    }
    return true;
}

test "grow park: reacquire before parkGrows cancels the park (no hang)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{});
    defer s.destroy();
    s.hold.store(true, .release); // no scheduler thread: parkGrows never runs
    try s.start();
    defer s.hold.store(false, .release);
    const t = try admitGrow(s, long[0..6]);
    s.releaseGrow(t); // arms parked; the slot is NOT released yet
    // reacquire now: the old code returned with want_back set and waited forever
    const reacq: *std.atomic.Value(bool) = try gpa.create(std.atomic.Value(bool));
    defer gpa.destroy(reacq);
    reacq.store(false, .release);
    var slot_taken = false; // readable only after reacq fires (thread join orders it)
    const Th = struct {
        fn go(s2: *Scheduler, t2: *@import("lane.zig").Ticket, done: *std.atomic.Value(bool), taken: *bool) void {
            s2.reacquireGrow(t2) catch {};
            taken.* = slots_busy(s2.slots);
            done.store(true, .release);
        }
        fn slots_busy(sl: *Slots) bool {
            for (sl.busy) |b| if (b) return true;
            return false;
        }
    };
    const th = try std.Thread.spawn(.{}, Th.go, .{ s, t, reacq, &slot_taken });
    try testing.expect(boundedWait(reacq, 5000));
    th.join();
    try testing.expect(slot_taken); // the park was cancelled, the slot never left
    t.take();
    const flags = .{ t.parked, t.want_back, t.slot_released };
    t.lock.unlock();
    try testing.expectEqual([3]bool{ false, false, false }, flags);
    // hold stays set: ticks below are called directly, never racing the loop
    _ = s.tick(); // parkGrows must skip the cancelled park (slot_released stays false)
    t.take();
    const still = .{ t.parked, t.slot_released };
    t.lock.unlock();
    try testing.expectEqual([2]bool{ false, false }, still);
    // retire cleanly: cancel, then tick (directly, hold still set) to done
    t.cancel.store(true, .release);
    var spins: usize = 0;
    while (spins < 20000) : (spins += 1) {
        _ = s.tick();
        t.take();
        const d = t.done;
        t.lock.unlock();
        if (d) break;
        std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    t.take();
    const finished = t.done;
    t.lock.unlock();
    try testing.expect(finished);
    gpa.destroy(t);
    try testing.expect(!slots.busy[0]);
}

test "grow park: reacquire in the parkGrows gap sees the release, no strand" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{});
    defer s.destroy();
    try s.start();
    s.hold.store(true, .release); // ticks run directly, never racing the loop
    defer s.hold.store(false, .release);
    const t = try admitGrow(s, long[0..6]);
    // park_hook parks parkGrows (a tick on its own thread) after the want
    // check: deterministic, no sleeps decide the interleaving
    const Gate = struct {
        reached: std.atomic.Value(bool) = .init(false),
        proceed: std.atomic.Value(bool) = .init(false),
        fn hook(ctx: *anyopaque) void {
            const g: *@This() = @ptrCast(@alignCast(ctx));
            g.reached.store(true, .release);
            while (!g.proceed.load(.acquire)) std.atomic.spinLoopHint();
        }
    };
    var gate: Gate = .{};
    s.park_hook = .{ .ctx = &gate, .f = Gate.hook };
    s.releaseGrow(t);
    const tick_th = try std.Thread.spawn(.{}, struct {
        fn go(s2: *Scheduler) void {
            _ = s2.tick();
        }
    }.go, .{s});
    var tick_joined = false;
    defer if (!tick_joined) {
        gate.proceed.store(true, .release);
        tick_th.join();
    };
    const gate_deadline = @import("../sys/os.zig").monoNs() + 600 * std.time.ns_per_s;
    while (!gate.reached.load(.acquire)) {
        if (@import("../sys/os.zig").monoNs() > gate_deadline) {
            gate.proceed.store(true, .release);
            return error.Timeout;
        }
        std.Io.sleep(testing.io, .fromMicroseconds(100), .awake) catch {};
    }
    const reacq_done = try gpa.create(std.atomic.Value(bool));
    defer gpa.destroy(reacq_done);
    reacq_done.store(false, .release);
    var reacq_err: ?anyerror = null; // written before reacq_done, read after join
    const reacq_th = try std.Thread.spawn(.{}, struct {
        fn go(s2: *Scheduler, t2: *@import("lane.zig").Ticket, done: *std.atomic.Value(bool), err: *?anyerror) void {
            if (s2.reacquireGrow(t2)) {} else |e| err.* = e;
            done.store(true, .release);
        }
    }.go, .{ s, t, reacq_done, &reacq_err });
    var reacq_joined = false;
    defer if (!reacq_joined) {
        gate.proceed.store(true, .release);
        tick_th.join();
        tick_joined = true;
        reacq_th.join();
    };
    // reacquire must take slot_released (want_back = true) and wait: it must
    // NOT return by cancelling the park. Give it a bounded chance to misbehave.
    try testing.expect(!boundedWait(reacq_done, 50));
    t.take();
    const mid = .{ t.parked, t.want_back, t.slot_released };
    t.lock.unlock();
    try testing.expectEqual([3]bool{ true, true, true }, mid);
    gate.proceed.store(true, .release);
    s.park_hook = null;
    tick_th.join();
    tick_joined = true;
    var spins2: usize = 0;
    while (spins2 < 20000) : (spins2 += 1) {
        _ = s.tick();
        if (reacq_done.load(.acquire)) break;
        std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    try testing.expect(boundedWait(reacq_done, 5000));
    reacq_th.join();
    reacq_joined = true;
    try testing.expectEqual(@as(?anyerror, null), reacq_err);
    t.take();
    const back = .{ t.parked, t.want_back, t.slot_released, t.rd != null };
    t.lock.unlock();
    try testing.expectEqual([4]bool{ false, false, false, true }, back);
    try testing.expect(slots.busy[0]);
    t.cancel.store(true, .release);
    var spins3: usize = 0;
    while (spins3 < 20000) : (spins3 += 1) {
        _ = s.tick();
        t.take();
        const d = t.done;
        t.lock.unlock();
        if (d) break;
        std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    t.take();
    const finished = t.done;
    t.lock.unlock();
    try testing.expect(finished);
    gpa.destroy(t);
    try testing.expect(!slots.busy[0]);
}

test "grow unpark: beginParked failure releases the picked slot (no leak)" {
    const gpa = testing.allocator;
    const kv_room = engine.kv_room;
    const saved = .{ kv_room.avail, kv_room.margin, kv_room.nvfp4_after };
    defer {
        kv_room.avail = saved[0];
        kv_room.margin = saved[1];
        kv_room.nvfp4_after = saved[2];
    }
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{});
    defer s.destroy();
    // first admission fits; ss.room in beginParked then fails: room short.
    // BF16 is refused, and total <= nvfp4_after so no NVFP4 rescue.
    kv_room.avail = roomAvail;
    kv_room.margin = 0;
    kv_room.nvfp4_after = std.math.maxInt(usize);
    room_fake = std.math.maxInt(u64);
    const t = try admitGrow(s, long[0..6]);
    s.releaseGrow(t);
    _ = s.tick(); // parkGrows releases the only slot
    t.take();
    const parked = .{ t.parked, t.slot_released, t.rd == null };
    t.lock.unlock();
    try testing.expectEqual([3]bool{ true, true, true }, parked);
    try testing.expect(!slots.busy[0]);
    // reacquire asks back on its own thread; a tick (here) unparks it, its
    // room fails, and reacquire returns that error
    room_fake = 0;
    const reacq_done = try gpa.create(std.atomic.Value(bool));
    defer gpa.destroy(reacq_done);
    reacq_done.store(false, .release);
    var reacq_err: ?anyerror = null; // written before reacq_done, read after join
    const reacq_th = try std.Thread.spawn(.{}, struct {
        fn go(s2: *Scheduler, t2: *@import("lane.zig").Ticket, done: *std.atomic.Value(bool), err: *?anyerror) void {
            if (s2.reacquireGrow(t2)) {} else |e| err.* = e;
            done.store(true, .release);
        }
    }.go, .{ s, t, reacq_done, &reacq_err });
    var reacq_joined = false;
    defer if (!reacq_joined) reacq_th.join();
    var ticks: usize = 0;
    while (!reacq_done.load(.acquire) and ticks < 20000) : (ticks += 1) {
        _ = s.tick(); // unparkGrows: pickIndex, beginParked fails, release + retire
        std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    try testing.expect(boundedWait(reacq_done, 5000));
    reacq_th.join();
    reacq_joined = true;
    try testing.expectEqual(@as(?anyerror, error.ContextTooLargeForMemory), reacq_err);
    t.take();
    const done1 = .{ t.done, t.err };
    t.lock.unlock();
    try testing.expect(done1[0]);
    try testing.expectEqual(@as(?anyerror, error.ContextTooLargeForMemory), done1[1]);
    try testing.expect(!slots.busy[0]); // the leak: busy forever, later requests hang
    gpa.destroy(t);
    // a second request on the one slot must complete
    room_fake = std.math.maxInt(u64);
    var one = [_]Client{.{ .prompt = long[0..9], .max = 4 }};
    defer one[0].got.deinit(gpa);
    try s.start();
    try runAll(s, &rig.model, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
    const want = try alone(gpa, &rig, &one[0]);
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, one[0].got.items);
    for (slots.busy) |b| try testing.expect(!b);
}

test "grow park: a cancelled parked ticket finishes without touching the released slot (H2)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{});
    defer s.destroy();
    const t = try admitGrow(s, long[0..6]);
    s.releaseGrow(t);
    _ = s.tick(); // parkGrows releases the only slot
    t.take();
    const parked = .{ t.parked, t.slot_released, t.rd == null };
    t.lock.unlock();
    try testing.expectEqual([3]bool{ true, true, true }, parked);
    try testing.expect(!slots.busy[0]);
    // another request takes the released slot and runs to completion
    const slot = try slots.pickIndex(long[0..9], &.{});
    try testing.expectEqual(@as(usize, 0), slot);
    // cancel the parked ticket: tick finishes it. Before the fix finish()
    // ran on the released slot (now the other request's): it appended the
    // parked fed slice, retired the slot and released it under the owner.
    t.cancel.store(true, .release);
    _ = s.tick();
    t.take();
    const done1 = .{ t.done, t.err };
    t.lock.unlock();
    try testing.expect(done1[0]);
    try testing.expectEqual(@as(?anyerror, error.ClientDisconnected), done1[1]);
    try testing.expect(slots.busy[0]); // still owned by the second request
    gpa.destroy(t);
    try testing.expectEqual(@as(usize, 0), slots.sessions[0].?.history.items.len);
    slots.release(slot);
    // the slot serves a fresh request correctly
    const s2 = s;
    try s2.start();
    var one = [_]Client{.{ .prompt = long[0..9], .max = 4 }};
    defer one[0].got.deinit(gpa);
    try runAll(s2, &rig.model, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
    const want = try alone(gpa, &rig, &one[0]);
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, one[0].got.items);
    for (slots.busy) |b| try testing.expect(!b);
}

test "grow park: a stop with a parked ticket whose tool still runs leaves the slot's new owner untouched (H2)" {
    const shutdown = @import("../sys/shutdown.zig");
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{});
    defer s.destroy();
    defer shutdown.reset();
    const t = try admitGrow(s, long[0..6]);
    _ = s.tick(); // prefill what arrived: fed > start, so a stray finish would append it
    try testing.expect(t.fed > t.start);
    s.releaseGrow(t); // the tool runs on (no want_back)
    _ = s.tick(); // parkGrows keeps the fed prefix in the slot's history, releases it
    try testing.expect(!slots.busy[0]);
    const slot = try slots.pickIndex(long[0..9], &.{}); // another request owns it now
    const hist = slots.sessions[slot].?.history.items.len;
    shutdown.request();
    _ = s.tick(); // a stop cancels every active ticket: the parked one only retires
    t.take();
    const after = .{ t.done, t.err };
    t.lock.unlock();
    try testing.expect(after[0]);
    try testing.expectEqual(@as(?anyerror, error.ClientDisconnected), after[1]);
    try testing.expect(slots.busy[slot]); // still the owner's
    try testing.expectEqual(hist, slots.sessions[slot].?.history.items.len); // no fed slice appended
    gpa.destroy(t);
    slots.release(slot);
}

test "grow unpark: a non-AllBusy pickIndex error ends the ticket, no spin (M1)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{});
    defer s.destroy();
    const t = try admitGrow(s, long[0..6]);
    s.releaseGrow(t);
    _ = s.tick(); // parkGrows releases the only slot
    t.take();
    const parked = .{ t.parked, t.slot_released };
    t.lock.unlock();
    try testing.expectEqual([2]bool{ true, true }, parked);
    // want back, with an empty prompt: pickIndex returns EmptyPrompt (not AllBusy)
    t.take();
    t.want_back = true;
    // empty prompt: pickIndex returns EmptyPrompt (not AllBusy). The tick's
    // retire frees owned/grow, so there is no restore to do afterwards.
    t.prompt = &.{};
    t.lock.unlock();
    _ = s.tick();
    // the tick above already ran unparkGrows: before the fix it looped back
    // (i += 1) and the ticket stayed parked forever; after the fix it is done
    t.take();
    const after = .{ t.done, t.err };
    t.lock.unlock();
    try testing.expect(after[0]);
    try testing.expectEqual(@as(?anyerror, error.EmptyPrompt), after[1]);
    try testing.expect(!slots.busy[0]);
    gpa.destroy(t);
    // a later request completes on the slot
    try s.start();
    var one = [_]Client{.{ .prompt = long[0..9], .max = 4 }};
    defer one[0].got.deinit(gpa);
    try runAll(s, &rig.model, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
    const want = try alone(gpa, &rig, &one[0]);
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, one[0].got.items);
    for (slots.busy) |b| try testing.expect(!b);
}

test "grow unpark: a cancelled ticket that asked back retires, never re-admitted onto a free slot" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{});
    defer s.destroy();
    const t = try admitGrow(s, long[0..6]);
    s.releaseGrow(t);
    _ = s.tick(); // parkGrows releases the only slot
    try testing.expect(!slots.busy[0]);
    // another conversation runs on the free slot and stays cached there
    try s.start();
    var one = [_]Client{.{ .prompt = long[20..29], .max = 4 }};
    defer one[0].got.deinit(gpa);
    try runAll(s, &rig.model, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
    s.hold.store(true, .release); // ticks below are direct
    defer s.hold.store(false, .release); // (before destroy: the loop retires leftovers)
    s.pause(); // wait out a tick already running
    s.unpause();
    const kept = slots.sessions[0].?.history.items.len;
    try testing.expect(kept > 0);
    // cancelGrow on a truly parked ticket: want_back and cancel
    t.take();
    t.want_back = true;
    t.lock.unlock();
    t.cancel.store(true, .release);
    _ = s.tick();
    t.take();
    const after = .{ t.done, t.err };
    t.lock.unlock();
    try testing.expect(after[0]);
    try testing.expectEqual(@as(?anyerror, error.ClientDisconnected), after[1]);
    try testing.expect(!slots.busy[0]);
    // before: unparkGrows re-admitted it (reuse cut the cached history) to finish it
    try testing.expectEqual(kept, slots.sessions[0].?.history.items.len);
    gpa.destroy(t);
}

/// A drafter that only counts the prefixes it is told (spec.Drafter.prompt).
const PromptProbe = struct {
    calls: usize = 0,
    last_len: usize = 0,
    fn drafter(p: *PromptProbe) @import("../engine/spec.zig").Drafter {
        return .{ .ctx = p, .propose = propose, .prompt = prompt };
    }
    fn propose(_: *anyopaque, _: []const u32, _: []u32) usize {
        return 0;
    }
    fn prompt(ctx: *anyopaque, prefix: []const u32, _: bool) void {
        const p: *PromptProbe = @ptrCast(@alignCast(ctx));
        p.calls += 1;
        p.last_len = prefix.len;
    }
};

test "grow unpark: the slot's drafters see the reused prefix, as at admission" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var probe: PromptProbe = .{};
    var set = rig.settings();
    set.speculative = .{ .drafter = probe.drafter(), .max_draft = 3 };
    var slots = try Slots.init(gpa, &rig.model, set, 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{});
    defer s.destroy();
    const t = try admitGrow(s, long[0..6]);
    try testing.expectEqual(@as(usize, 1), probe.calls); // begin told them
    _ = s.tick(); // prefill what arrived
    s.releaseGrow(t);
    _ = s.tick(); // parkGrows releases the slot
    t.take();
    t.want_back = true; // reacquireGrow's ask, without its wait
    t.lock.unlock();
    _ = s.tick(); // unparkGrows: beginParked on the free slot
    t.take();
    const back = !t.parked and !t.slot_released;
    t.lock.unlock();
    try testing.expect(back);
    try testing.expectEqual(@as(usize, 2), probe.calls); // before: 1, beginParked skipped them
    try testing.expectEqual(t.start, probe.last_len);
    t.cancel.store(true, .release);
    _ = s.tick();
    t.take();
    const finished = t.done;
    t.lock.unlock();
    try testing.expect(finished);
    gpa.destroy(t);
    try testing.expect(!slots.busy[0]);
}

test "grow park: device kept sel long state is dropped on park (Low)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, true);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{});
    defer s.destroy();
    const t = try admitGrow(s, long[0..6]);
    const dev = rig.dev.?;
    const st = &s.sessionOf(t.slot).st;
    // Seed the dev's kept prefill state owned by this slot's State, plus a
    // long grant on its mirror, as a cut-short GPU prefill would leave them.
    const PfAttn = @import("../engine/pf_attn.zig").PfAttn;
    const PfSel = @import("../engine/pf_sel.zig").PfSel;
    const attn_dev = @import("../engine/attn_dev.zig");
    const pfa = try gpa.create(PfAttn);
    pfa.* = .{ .gpa = gpa, .gpu = rig.gpu.?, .lix = &.{}, .kv = &.{}, .have = &.{}, .held = &.{}, .slots = 0, .cap = 0, .n_cap = 0, .nh = 0, .nkv = 0, .hd = 0, .gsz = 0, .rot = 0, .eps = 0, .kb = 0, .owner = st };
    dev.pfa = pfa;
    const pfs = try gpa.create(PfSel);
    pfs.* = .{ .gpa = gpa, .gpu = rig.gpu.?, .lix = &.{}, .keys = &.{}, .have = &.{}, .last = &.{}, .cap = 0, .n_cap = 0, .tb = 0, .ih = 0, .D = 0, .gsz = 0, .kb = 0, .owner = st };
    dev.pfs = pfs;
    const ad = try attn_dev.AttnDev.forModel(gpa, rig.gpu.?, &rig.model.cfg, rig.model.layers);
    dev.ad = ad;
    ad.st = st;
    // direct seed (setLong is private): the global total too, as setLong would,
    // or releaseLong's subtraction wraps long_total for every later test
    const total0 = attn_dev.AttnDev.long_total.load(.monotonic);
    _ = attn_dev.AttnDev.long_total.fetchAdd(12345, .monotonic);
    ad.long_held = 12345;
    // park: the cleanups finish() does on a normal release must happen here too
    s.releaseGrow(t);
    _ = s.tick();
    try testing.expect(dev.pfa == null);
    try testing.expect(dev.pfs == null);
    try testing.expectEqual(@as(usize, 0), ad.long_held);
    try testing.expectEqual(total0, attn_dev.AttnDev.long_total.load(.monotonic)); // balanced
    try testing.expect(!slots.busy[0]);
    // a new request on the slot is correct
    try s.start();
    var one = [_]Client{.{ .prompt = long[0..9], .max = 4 }};
    defer one[0].got.deinit(gpa);
    try runAll(s, &rig.model, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
    const want = try alone(gpa, &rig, &one[0]);
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, one[0].got.items);
    for (slots.busy) |bb| try testing.expect(!bb);
    // cancel the parked ticket so destroy frees it cleanly (it is done now)
    t.take();
    t.lock.unlock();
    // t is still parked in active; a final tick with cancel retires it (H2 path)
    t.cancel.store(true, .release);
    _ = s.tick();
    gpa.destroy(t);
}

fn check(on_gpu: bool) !void {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, on_gpu);
    defer rig.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = on_gpu;
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 4, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    s.cache.min_len = 8;
    if (s.bd) |*b| b.margin = 0; // other users of the GPU leave little free
    try s.start();

    // four at once, prompts of every length (prefill interleaves with decode), one sampled
    var cs = [_]Client{
        .{ .prompt = long[0..30] },
        .{ .prompt = &.{ 11, 22, 33, 44, 55 }, .max = 20 },
        .{ .prompt = &.{200}, .params = .{ .temperature = 0.8, .top_k = 20 }, .seed = 77 },
        .{ .prompt = &.{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 }, .max = 3 },
    };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try runAll(s, &rig.model, &cs);
    for (&cs) |*c| {
        try testing.expectEqual(@as(?anyerror, null), c.err);
        const want = try alone(gpa, &rig, c);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
    try testing.expect(s.max_batch >= 2);
    if (on_gpu) try testing.expect(s.bd.?.steps > 0);

    // a client that leaves mid-stream; the others go on unchanged
    var cs2 = [_]Client{
        .{ .prompt = &.{ 9, 8, 7 }, .max = 30, .cancel_after = 4 },
        .{ .prompt = &.{ 1, 2, 3, 4 }, .max = 16 },
        .{ .prompt = long[0..25], .max = 30, .cancel_after = 0 },
    };
    defer for (&cs2) |*c| c.got.deinit(gpa);
    try runAll(s, &rig.model, &cs2);
    try testing.expectEqual(@as(?anyerror, error.ClientDisconnected), cs2[0].err);
    try testing.expectEqual(@as(usize, 4), cs2[0].got.items.len);
    try testing.expectEqual(@as(?anyerror, error.ClientDisconnected), cs2[2].err);
    try testing.expectEqual(@as(?anyerror, null), cs2[1].err);
    const want1 = try alone(gpa, &rig, &cs2[1]);
    defer gpa.free(want1);
    try testing.expectEqualSlices(u32, want1, cs2[1].got.items);
    // the slots are free again
    for (slots.busy) |b| try testing.expect(!b);

    // shared prefixes: the second conversation marks where it parts from the first, the
    // third restores that state instead of prefilling it
    var shared: [3][36]u32 = undefined;
    for (&shared, 0..) |*p, i| {
        @memcpy(p[0..30], long[0..30]);
        for (p[30..], 0..) |*t, j| t.* = @intCast(100 + i * 10 + j);
    }
    const hits = s.cache.hits;
    for (&shared) |*p| {
        var one = [_]Client{.{ .prompt = p, .max = 6 }};
        defer one[0].got.deinit(gpa);
        try runAll(s, &rig.model, &one);
        const want = try alone(gpa, &rig, &one[0]);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, one[0].got.items);
    }
    try testing.expect(s.cache.hits > hits);
    try testing.expect(s.cache.held <= s.cache.budget);

    // a rewound state fed one token, then alone (on the device: the mirror must rebuild)
    var p1: [21]u32 = long[0..21].*;
    p1[20] = 77;
    var two = [_]Client{ .{ .prompt = p1[0..20], .max = 6 }, .{ .prompt = &p1, .max = 6 } };
    defer for (&two) |*c| c.got.deinit(gpa);
    for (&two) |*c| try runAll(s, &rig.model, c[0..1]); // back to back: no other state between
    for (&two) |*c| {
        const want = try alone(gpa, &rig, c);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
    // a client gone during prefill, then its retry; no tokens asked for
    var gone = [_]Client{.{ .prompt = &long, .fail_ping = true }};
    defer gone[0].got.deinit(gpa);
    try runAll(s, &rig.model, &gone);
    try testing.expectEqual(@as(?anyerror, error.SocketWriteFailed), gone[0].err);
    try testing.expectEqual(@as(usize, 0), gone[0].got.items.len);
    try expectAlone(s, &rig, .{ .prompt = &long });
    try expectAlone(s, &rig, .{ .prompt = long[0..9], .max = 0 });
    for (slots.busy) |b| try testing.expect(!b);
}

/// One client through the scheduler gets its reply alone.
fn expectAlone(s: *Scheduler, rig: *Rig, c: Client) !void {
    var one = [_]Client{c};
    defer one[0].got.deinit(testing.allocator);
    try runAll(s, &rig.model, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
    const want = try alone(testing.allocator, rig, &one[0]);
    defer testing.allocator.free(want);
    try testing.expectEqualSlices(u32, want, one[0].got.items);
    try testing.expectEqual(c.max > 0 and want.len == c.max, one[0].truncated);
}

test "scheduler: a client gone before its image is reached retries cleanly" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{});
    defer s.destroy();
    try s.start();
    const H = rig.model.cfg.hidden_size;
    const emb = try gpa.alloc(f32, 4 * H);
    defer gpa.free(emb);
    for (emb, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)));
    const img = [_]Image{.{ .start = 20, .h = 2, .w = 2, .emb = emb, .hash = 9 }};
    // it leaves after the first chunk: the image (at 20) is not in the state yet
    var gone = [_]Client{.{ .prompt = &long, .fail_ping = true, .images = &img }};
    defer gone[0].got.deinit(gpa);
    try runAll(s, &rig.model, &gone);
    try testing.expectEqual(@as(?anyerror, error.SocketWriteFailed), gone[0].err);
    try expectAlone(s, &rig, .{ .prompt = &long, .images = &img });
}

test "scheduler: streams without a VRAM slot step alone, with the same replies" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, true);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    s.bd.?.margin = std.math.maxInt(u64);
    try s.start();
    var cs = [_]Client{ .{ .prompt = long[0..12] }, .{ .prompt = &.{ 1, 2, 3 }, .max = 20 }, .{ .prompt = long[5..9], .max = 16 } };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try runAll(s, &rig.model, &cs);
    for (&cs) |*c| {
        try testing.expectEqual(@as(?anyerror, null), c.err);
        const want = try alone(gpa, &rig, c);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
    try testing.expectEqual(@as(u64, 3), s.bd.?.on_host);
    try testing.expectEqual(@as(u64, 0), s.bd.?.steps);
}

test "scheduler: streams with and without VRAM slots decode together" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, true);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    s.bd.?.margin = 0;
    s.bd.?.max_slots = 2; // the third steps alone, then sits in Dev's buffers
    try s.start();
    var cs = [_]Client{ .{ .prompt = long[0..12], .max = 20 }, .{ .prompt = &.{ 1, 2, 3 }, .max = 20 }, .{ .prompt = long[5..9], .max = 20 } };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try runAll(s, &rig.model, &cs);
    for (&cs) |*c| {
        try testing.expectEqual(@as(?anyerror, null), c.err);
        const want = try alone(gpa, &rig, c);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
    try testing.expectEqual(@as(u64, 1), s.bd.?.on_host);
    try testing.expect(s.bd.?.steps > 0);
}

test "scheduler: concurrent streams match sequential runs, cancel alone, share prefixes (host)" {
    try check(false);
}

test "scheduler: the same on the GPU trunk (batch_dev)" {
    try check(true);
}

test "scheduler: an exact retry reuses the whole prompt instead of re-prefilling it" {
    // A client that resends the identical request (timeout, dropped stream) must
    // reuse every token: the first token then comes only from the head over the
    // restored snapshot, and the reply matches a fresh session's.
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 64, .prefix_every = 0 });
    defer s.destroy();
    try s.start();
    defer s.hold.store(false, .release);
    defer s.stop();
    var retry = [_]Client{.{ .prompt = &long, .max = 6 }};
    defer retry[0].got.deinit(gpa);
    try runAll(s, &rig.model, &retry);
    const want = try alone(gpa, &rig, &retry[0]);
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, retry[0].got.items);
    var again = [_]Client{.{ .prompt = &long, .max = 6 }};
    defer again[0].got.deinit(gpa);
    try runAll(s, &rig.model, &again);
    try testing.expectEqual(@as(usize, long.len), again[0].reused);
    try testing.expectEqualSlices(u32, want, again[0].got.items);
}

test "scheduler: a small prefix budget evicts and stays bounded" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var set = rig.settings();
    set.turn = 231;
    var slots = try Slots.init(gpa, &rig.model, set, 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
    defer s.destroy();
    s.cache.min_len = 8;
    if (s.bd) |*b| b.margin = 0; // other users of the GPU leave little free
    try s.start();
    // each prompt's "system turn" ends where the next turn (231) starts: a cache entry each
    var ps: [4][24]u32 = undefined;
    for (&ps, 0..) |*p, i| {
        for (p, 0..) |*t, j| t.* = @intCast((i * 31 + j * 7) % 250);
        p[0] = 231;
        p[12] = 231;
    }
    for (&ps, 0..) |*p, i| {
        var one = [_]Client{.{ .prompt = p, .max = 2 }};
        defer one[0].got.deinit(gpa);
        try runAll(s, &rig.model, &one);
        try testing.expectEqual(@as(?anyerror, null), one[0].err);
        if (i == 0) s.cache.budget = s.cache.held * 3 / 2; // room for one
    }
    try testing.expect(s.cache.puts >= 3);
    try testing.expect(s.cache.evictions >= 2);
    try testing.expect(s.cache.held <= s.cache.budget);
    try testing.expectEqual(@as(usize, 1), s.cache.entries.items.len);
}

/// Greedy replies with drafts in the batch (MTP heads per slot, lookup as a second branch,
/// or lookup alone): each request's reply is plain greedy decoding's.
fn checkSpec(on_gpu: bool, mtp_on: bool, lookup: usize) !void {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, on_gpu);
    defer rig.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = on_gpu;
    var mtp: @import("../engine/session.zig").TinyMtp = undefined;
    try mtp.init(gpa, &rig.model);
    defer mtp.deinit(gpa);
    if (on_gpu and mtp_on) mtp.head.useGpu(rig.gpu.?); // its own device step, shared by the slots
    var set = rig.settings();
    if (mtp_on) set.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = 3 };
    set.lookup_depth = lookup;
    var slots = try Slots.init(gpa, &rig.model, set, 4, std.math.maxInt(usize));
    defer slots.deinit();
    const drafts = @import("../mem/mem.zig").ram.getPtrConst(.drafts);
    const d0 = drafts.get();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5, .mtp = if (mtp_on) &mtp.head else null });
    defer s.destroy();
    if (s.bd) |*b| b.margin = 0; // other users of the GPU leave little free
    try s.start();
    // repetitive prompts, so lookup finds drafts; long replies, so rounds batch
    var rep: [24]u32 = undefined;
    for (&rep, 0..) |*t, i| t.* = @intCast(10 + i % 6);
    var cs = [_]Client{
        .{ .prompt = &rep, .max = 40 },
        .{ .prompt = long[0..14], .max = 36 },
        .{ .prompt = &.{ 11, 22, 33, 11, 22, 33, 11, 22 }, .max = 30 },
        .{ .prompt = &.{200}, .max = 24 },
    };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try runAll(s, &rig.model, &cs);
    for (&cs) |*c| {
        try testing.expectEqual(@as(?anyerror, null), c.err);
        const want = try alone(gpa, &rig, c);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
    // and one alone (Session's rounds: two branches on the device)
    var one = [_]Client{.{ .prompt = &rep, .max = 30 }};
    defer one[0].got.deinit(gpa);
    try runAll(s, &rig.model, &one);
    const want = try alone(gpa, &rig, &one[0]);
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, one[0].got.items);
    try testing.expect(s.drafted > 0);
    try testing.expect(s.max_batch >= 2);
    if (on_gpu) try testing.expect(s.bd.?.steps > 0);
    // the ledger: the slots' heads' drafter buffers and, past them, their tails are `drafts`
    var bufs: u64 = 0;
    for (s.drafts.slots) |x| if (x) |sl| {
        bufs += 3 * sl.md.hidden.len * @sizeOf(f32);
    };
    if (mtp_on) try testing.expect(bufs > 0 and drafts.get() - d0 > bufs) else try testing.expectEqual(d0, drafts.get());
}

test "scheduler: drafts inside the batch keep greedy replies (host; MTP, MTP + lookup, lookup)" {
    try checkSpec(false, true, 0);
    try checkSpec(false, true, 3);
    try checkSpec(false, false, 3);
}

test "scheduler: drafts inside the batch on the GPU trunk keep greedy replies" {
    try checkSpec(true, true, 0);
    try checkSpec(true, true, 3);
    try checkSpec(true, false, 3);
}

/// Drafts from the known replies (some right, some wrong): keeps no state, so every slot
/// can share it.
pub const Oracle = struct {
    prompts: []const []const u32,
    replies: []const []const u32,
    wrong: usize, // a draft at this index is spoiled every few rounds

    pub fn drafter(o: *Oracle) @import("../engine/spec.zig").Drafter {
        return .{ .ctx = o, .propose = propose };
    }

    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const o: *Oracle = @ptrCast(@alignCast(ctx));
        for (o.prompts, o.replies) |p, r| {
            if (history.len <= p.len or !std.mem.eql(u32, p, history[0..p.len])) continue;
            const at = history.len - p.len; // replies so far, the pending one included
            if (at > r.len or !std.mem.eql(u32, r[0..at], history[p.len..])) continue;
            const n = @min(out.len, r.len - at);
            @memcpy(out[0..n], r[at..][0..n]);
            if (at % 3 == 1 and o.wrong < n) out[o.wrong] = (out[o.wrong] + 1) % 320;
            return n;
        }
        return 0;
    }
};

test "scheduler: drafts kept and cut per request in the batch, two branches alone, as plain greedy" {
    const gpa = testing.allocator;
    for ([_]bool{ false, true }) |on_gpu| {
        var rig: Rig = undefined;
        rig.init(gpa, on_gpu) catch |e| {
            if (e == error.SkipZigTest) continue;
            return e;
        };
        defer rig.deinit();
        defer devstep.gpu_attn = false;
        devstep.gpu_attn = on_gpu;
        var cs = [_]Client{
            .{ .prompt = long[0..14], .max = 40 },
            .{ .prompt = &.{ 11, 22, 33, 44, 55 }, .max = 36 },
            .{ .prompt = &.{200}, .max = 30 },
            .{ .prompt = &.{ 3, 141, 59, 26, 5, 35 }, .max = 33 },
        };
        defer for (&cs) |*c| c.got.deinit(gpa);
        var ps: [cs.len][]const u32 = undefined;
        var rs: [cs.len][]u32 = undefined;
        for (&cs, &ps, &rs) |*c, *p, *r| {
            p.* = c.prompt;
            r.* = try alone(gpa, &rig, c);
        }
        defer for (rs) |r| gpa.free(r);
        var first: Oracle = .{ .prompts = &ps, .replies = &rs, .wrong = 1 };
        var second: Oracle = .{ .prompts = &ps, .replies = &rs, .wrong = 0 };
        var set = rig.settings();
        set.speculative = .{ .drafter = first.drafter(), .max_draft = 3, .alt = second.drafter() };
        var slots = try Slots.init(gpa, &rig.model, set, 4, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
        defer s.destroy();
        if (s.bd) |*b| b.margin = 0; // other users of the GPU leave little free
        try s.start();
        try runAll(s, &rig.model, &cs);
        for (&cs, rs) |*c, r| {
            try testing.expectEqual(@as(?anyerror, null), c.err);
            try testing.expectEqualSlices(u32, r, c.got.items);
        }
        try testing.expect(s.accepted > 0 and s.accepted < s.drafted); // kept and cut
        try testing.expect(s.max_batch >= 2);
        // alone: on the device, the two drafters' branches in one round
        for (&cs, rs) |*c, r| {
            var one = [_]Client{.{ .prompt = c.prompt, .max = c.max }};
            defer one[0].got.deinit(gpa);
            try runAll(s, &rig.model, &one);
            try testing.expectEqualSlices(u32, r, one[0].got.items);
        }
        if (on_gpu) try testing.expect(s.trees > 0 and s.bd.?.steps > 0);
        if (!on_gpu) continue;
        // streams without a VRAM slot beside one with: each round alone, kept in turn
        var slots2 = try Slots.init(gpa, &rig.model, set, 4, std.math.maxInt(usize));
        defer slots2.deinit();
        const s2 = try Scheduler.create(gpa, testing.io, &slots2, .{ .chunk = 5 });
        defer s2.destroy();
        s2.bd.?.margin = 0;
        try s2.start();
        var first_one = [_]Client{.{ .prompt = cs[0].prompt, .max = 4 }};
        defer first_one[0].got.deinit(gpa);
        try runAll(s2, &rig.model, &first_one);
        s2.bd.?.margin = std.math.maxInt(u64);
        var again: [cs.len]Client = undefined;
        for (&again, &cs) |*a, c| a.* = .{ .prompt = c.prompt, .max = c.max };
        defer for (&again) |*c| c.got.deinit(gpa);
        try runAll(s2, &rig.model, &again);
        for (&again, rs) |*c, r| try testing.expectEqualSlices(u32, r, c.got.items);
        try testing.expect(s2.bd.?.on_host > 0 and s2.accepted > 0);
    }
}

test "scheduler: adaptive rounds alone pick drafts by expert cost (spec_sel), as plain greedy" {
    const gpa = testing.allocator;
    for ([_]bool{ false, true }) |on_gpu| {
        var rig: Rig = undefined;
        rig.init(gpa, on_gpu) catch |e| {
            if (e == error.SkipZigTest) continue;
            return e;
        };
        defer rig.deinit();
        defer devstep.gpu_attn = false;
        devstep.gpu_attn = on_gpu;
        var c: Client = .{ .prompt = long[0..14], .max = 40 };
        defer c.got.deinit(gpa);
        const want = try alone(gpa, &rig, &c);
        defer gpa.free(want);
        var ps = [_][]const u32{c.prompt};
        var rs = [_][]u32{want};
        var first: Oracle = .{ .prompts = &ps, .replies = &rs, .wrong = 1 };
        var second: Oracle = .{ .prompts = &ps, .replies = &rs, .wrong = 0 };
        var set = rig.settings();
        set.speculative = .{ .drafter = first.drafter(), .max_draft = 3, .alt = second.drafter(), .adapt = true };
        var slots = try Slots.init(gpa, &rig.model, set, 2, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
        defer s.destroy();
        if (s.bd) |*b| b.margin = 0;
        try s.start();
        var one = [_]Client{c};
        one[0].got = .empty;
        defer one[0].got.deinit(gpa);
        try runAll(s, &rig.model, &one);
        try testing.expectEqualSlices(u32, want, one[0].got.items);
        var logged: u64 = 0; // solo rounds logged their rows' routing
        for (slots.sessions) |*o| if (o.*) |*ss| if (ss.spec_sel) |sl| {
            logged += sl.recall.rows;
        };
        try testing.expect(logged > 0);
    }
}

test "scheduler: drafts copied from text already seen, as plain greedy" {
    const gpa = testing.allocator;
    for ([_]bool{ false, true }) |on_gpu| {
        var rig: Rig = undefined;
        rig.init(gpa, on_gpu) catch |e| {
            if (e == error.SkipZigTest) continue;
            return e;
        };
        defer rig.deinit();
        defer devstep.gpu_attn = false;
        devstep.gpu_attn = on_gpu;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        var set = rig.settings();
        set.output = try engine.RestrictedOutput.init(arena.allocator(), &.{ 11, 12 }); // two words: it repeats itself
        const max = 160;
        var x = try Session.init(gpa, &rig.model, null);
        defer x.deinit();
        x.st.gpu = rig.gpu;
        x.st.dev = rig.dev;
        x.st.trunk = rig.dev;
        x.output = set.output;
        const want = try x.generate(gpa, long[0..14], max, null, .{});
        defer gpa.free(want);
        var none: PromptProbe = .{};
        set.speculative = .{ .drafter = none.drafter(), .max_draft = 3, .adapt = true };
        var slots = try Slots.init(gpa, &rig.model, set, 2, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
        defer s.destroy();
        if (s.bd) |*b| b.margin = 0;
        try s.start();
        var one = [_]Client{.{ .prompt = long[0..14], .max = max }};
        defer one[0].got.deinit(gpa);
        try runAll(s, &rig.model, &one);
        try testing.expectEqualSlices(u32, want, one[0].got.items);
        try testing.expect(s.copies > 0);
    }
}

test "scheduler: tokens a second for 1, 2, 4 streams (ZINC_BENCH_BATCH=1)" {
    if (libc.getenv("ZINC_BENCH_BATCH") == null) return error.SkipZigTest;
    const gpa = testing.allocator;
    const names = [_][]const u8{ "host", "gpu", "gpu+mirrors" };
    defer devstep.gpu_attn = false;
    for ([_]u8{ 0, 1, 2 }) |mode| { // host, GPU, GPU with attention mirrors
        const on_gpu = mode > 0;
        devstep.gpu_attn = mode == 2;
        var rig: Rig = undefined;
        rig.init(gpa, on_gpu) catch continue;
        defer rig.deinit();
        // every token but EOS: each stream runs its 400
        var ids: [319]u32 = undefined;
        for (&ids, 0..) |*x, i| x.* = @intCast(if (i < 7) i else i + 1);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        var set = rig.settings();
        set.output = try engine.RestrictedOutput.init(arena.allocator(), &ids);
        var slots = try Slots.init(gpa, &rig.model, set, 4, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(gpa, testing.io, &slots, .{});
        defer s.destroy();
        if (s.bd) |*b| b.margin = 0; // other users of the GPU leave little free
        try s.start();
        for (0..2) |rep| { // the session alone, without the scheduler (once to warm up)
            var x = try Session.init(gpa, &rig.model, null);
            defer x.deinit();
            x.st.gpu = rig.gpu;
            x.st.dev = rig.dev;
            x.st.trunk = rig.dev;
            x.output = set.output;
            const t0 = std.Io.Timestamp.now(testing.io, .awake).nanoseconds;
            const out = try x.generate(gpa, long[0..8], 400, null, .{});
            defer gpa.free(out);
            const ns: f64 = @floatFromInt(std.Io.Timestamp.now(testing.io, .awake).nanoseconds - t0);
            if (rep == 1) std.debug.print("{s} session alone: {d} tokens, {d:.0} tok/s\n", .{ names[mode], out.len, @as(f64, @floatFromInt(out.len)) / ns * 1e9 });
        }
        for ([_]usize{ 1, 2, 4 }) |n| {
            var cs: [4]Client = undefined;
            for (cs[0..n], 0..) |*c, i| c.* = .{ .prompt = long[i .. i + 8], .max = 400 };
            defer for (cs[0..n]) |*c| c.got.deinit(gpa);
            const t0 = std.Io.Timestamp.now(testing.io, .awake).nanoseconds;
            try runAll(s, &rig.model, cs[0..n]);
            const ns: f64 = @floatFromInt(std.Io.Timestamp.now(testing.io, .awake).nanoseconds - t0);
            var toks: usize = 0;
            for (cs[0..n]) |*c| toks += c.got.items.len;
            std.debug.print("{s} {d} streams: {d} tokens, {d:.0} tok/s\n", .{ names[mode], n, toks, @as(f64, @floatFromInt(toks)) / ns * 1e9 });
        }
    }
}

var room_fake: ?u64 = null;
fn roomAvail() ?u64 {
    return room_fake;
}

test "scheduler: a BF16 and an NVFP4 conversation in one batch, each as alone" {
    const gpa = testing.allocator;
    const kv_room = engine.kv_room;
    const saved = .{ kv_room.avail, kv_room.margin, kv_room.nvfp4_after };
    defer {
        kv_room.avail = saved[0];
        kv_room.margin = saved[1];
        kv_room.nvfp4_after = saved[2];
    }
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    // the long one's BF16 KV does not fit, its NVFP4 does; the short one's BF16 fits
    const m = &rig.model;
    const key = kv_room.groupBytes(m) / m.cfg.idx_group;
    const nv = kv_room.tokenBytes(m, .nvfp4) + key;
    const bf = kv_room.tokenBytes(m, .bf16) + key;
    var cs = [_]Client{ .{ .prompt = long[0..30], .max = 12 }, .{ .prompt = &.{ 1, 2, 3 }, .max = 5 } };
    defer for (&cs) |*c| c.got.deinit(gpa);
    room_fake = 42 * nv;
    try testing.expect(8 * bf <= room_fake.? and room_fake.? < 42 * bf);
    kv_room.avail = roomAvail;
    kv_room.margin = 0;
    kv_room.nvfp4_after = 20;
    var slots = try Slots.init(gpa, m, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    try s.start();
    try runAll(s, m, &cs);
    var codecs: [2]@import("../engine/state.zig").KvCodec = undefined;
    for (slots.sessions, &codecs) |x, *k| k.* = x.?.st.kv_codec;
    try testing.expect(codecs[0] != codecs[1]); // one of each
    for (&cs) |*c| {
        try testing.expectEqual(@as(?anyerror, null), c.err);
        const want = try alone(gpa, &rig, c);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
}

test "scheduler: overlapping requests through the governor's gate (serve's wiring)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const gov = @import("../gov/governor.zig");
    var g = gov.Governor.init(testing.io, .{ .psi_trigger = false });
    defer g.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    slots.hook = g.hook();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    try s.start();
    var cs = [_]Client{ .{ .prompt = long[0..30] }, .{ .prompt = &.{ 11, 22, 33 }, .max = 20 } };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try runAll(s, &rig.model, &cs);
    for (&cs) |*c| try testing.expectEqual(@as(?anyerror, null), c.err);
    try testing.expect(s.max_batch >= 2);
    try testing.expectEqual(@as(u32, 0), g.gate.load(.acquire));
    g.leave(); // unpaired: stays open
    try testing.expectEqual(@as(u32, 0), g.gate.load(.acquire));
}

// A short side request (title/summary/classifier) between a long conversation's
// turns must not evict it: with the slots budget scaled to one conversation,
// B goes to a free slot, and A's next turn reuses its cached prefix instead
// of re-prefilling the whole long prompt.
test "scheduler: a side request does not evict a long conversation under a tight budget" {
    const gpa = testing.allocator;
    const kv_room = engine.kv_room;
    const saved_avail = kv_room.avail;
    const saved_margin = kv_room.margin;
    defer kv_room.avail = saved_avail;
    defer kv_room.margin = saved_margin;
    kv_room.avail = roomAvail;
    kv_room.margin = 0;
    room_fake = std.math.maxInt(u64);
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    // A's long prompt (several K tokens on the tiny model) and its next turn.
    const n_long = 512;
    var longA: [n_long]u32 = undefined;
    for (&longA, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % 250);
    var a_first = [_]Client{.{ .prompt = &longA, .max = 6 }};
    defer a_first[0].got.deinit(gpa);
    // budget: exactly one conversation's footprint (A after its first turn) --
    // scaled down from a 16 GB box's default slots budget.
    var probe = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer probe.deinit();
    const s_probe = try Scheduler.create(gpa, testing.io, &probe, .{ .prefix_every = 0 });
    defer s_probe.destroy();
    try s_probe.start();
    try runAll(s_probe, &rig.model, &a_first);
    try testing.expectEqual(@as(?anyerror, null), a_first[0].err);
    const one = probe.usedBytes();
    try testing.expect(one > 0);
    // A's next prompt: the first prompt plus its reply plus a new token.
    var a_next_buf: [n_long + 8]u32 = undefined;
    @memcpy(a_next_buf[0..n_long], &longA);
    @memcpy(a_next_buf[n_long .. n_long + a_first[0].got.items.len], a_first[0].got.items);
    a_next_buf[n_long + a_first[0].got.items.len] = 99;
    const a_next = a_next_buf[0 .. n_long + a_first[0].got.items.len + 1];
    var a_second = [_]Client{.{ .prompt = a_next, .max = 6, .seed = 1 }};
    defer a_second[0].got.deinit(gpa);
    // the real rig: 3 slots (the default), budget = one conversation.
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, one);
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 256 });
    defer s.destroy();
    try s.start();
    var a1 = [_]Client{.{ .prompt = &longA, .max = 6 }};
    defer a1[0].got.deinit(gpa);
    try runAll(s, &rig.model, &a1);
    try testing.expectEqual(@as(?anyerror, null), a1[0].err);
    try testing.expectEqualSlices(u32, a_first[0].got.items, a1[0].got.items);
    // B: a short unrelated side request.
    var b = [_]Client{.{ .prompt = &.{ 201, 202, 203, 204 }, .max = 4 }};
    defer b[0].got.deinit(gpa);
    try runAll(s, &rig.model, &b);
    try testing.expectEqual(@as(?anyerror, null), b[0].err);
    // A's next turn must reuse its cached prefix, not re-prefill it all.
    var a2 = [_]Client{.{ .prompt = a_next, .max = 6 }};
    defer a2[0].got.deinit(gpa);
    try runAll(s, &rig.model, &a2);
    try testing.expectEqual(@as(?anyerror, null), a2[0].err);
    try testing.expect(a2[0].reused + 2 >= a_next.len); // only the tail is prefilled, not the whole long prompt
    // A kept its slot through B (a later turn may evict the side slot itself)
    var a_live = false;
    for (slots.sessions) |x0| if (x0) |*x| if (x.history.items.len >= a_next.len - 1) {
        a_live = true;
    };
    try testing.expect(a_live);
}

/// Free RAM on a fake machine of `machine_ram` bytes: what the slots and the shared
/// prefixes hold is in use (as the OS counts it), nothing else is.
var machine_ram: u64 = 0;
var machine_slots: ?*Slots = null;
var machine_sched: ?*Scheduler = null;
fn machineAvail() ?u64 {
    const used = (if (machine_slots) |sl| sl.usedBytes() else 0) + (if (machine_sched) |s| s.cache.held else 0);
    return machine_ram -| used;
}

fn ampleRam() ?u64 {
    return std.math.maxInt(u64) - 1;
}

test "scheduler: a conversation refused for RAM gets what idle conversations held" {
    const gpa = testing.allocator;
    const kv_room = engine.kv_room;
    const saved = .{ kv_room.avail, kv_room.margin, kv_room.nvfp4_after };
    defer kv_room.avail, kv_room.margin, kv_room.nvfp4_after = saved;
    defer machine_slots, machine_sched = .{ null, null };
    kv_room.margin = 0;
    kv_room.nvfp4_after = std.math.maxInt(usize); // BF16 or refuse: no 4-bit rescue
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const n_long = 512;
    var long_a: [n_long]u32 = undefined;
    var long_b: [n_long]u32 = undefined;
    for (&long_a, &long_b, 0..) |*a, *b, i| {
        a.* = @intCast((i * 37 + 5) % 250);
        b.* = @intCast((i * 53 + 11) % 250);
    }
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .prefix_every = 0 });
    defer s.destroy();
    try s.start();
    kv_room.avail = ampleRam;
    var a = [_]Client{.{ .prompt = &long_a, .max = 6 }};
    defer a[0].got.deinit(gpa);
    try runAll(s, &rig.model, &a);
    try testing.expectEqual(@as(?anyerror, null), a[0].err);
    // A stays idle in its slot. The machine has room for B's KV only once A's is gone.
    const sl_mod = @import("slots.zig");
    const per = sl_mod.perConversation(&rig.model, 1) - sl_mod.perConversation(&rig.model, 0);
    const held_a = slots.usedBytes() + s.cache.held;
    try testing.expect(held_a > 400 * per);
    machine_ram = held_a + 300 * per;
    machine_slots = &slots;
    machine_sched = s;
    kv_room.avail = machineAvail;
    var b = [_]Client{.{ .prompt = &long_b, .max = 6 }};
    defer b[0].got.deinit(gpa);
    try runAll(s, &rig.model, &b);
    try testing.expectEqual(@as(?anyerror, null), b[0].err);
    try testing.expect(b[0].got.items.len > 0);
    try testing.expect(slots.evictions >= 1); // A went (saved first when a store is set)
    // the reply is the one B gets alone
    kv_room.avail = ampleRam;
    const want = try alone(gpa, &rig, &b[0]);
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, b[0].got.items);
}

test "scheduler: a stop ends decoding and prefilling streams at the next tick, refuses new ones" {
    const shutdown = @import("../sys/shutdown.zig");
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    try s.start();
    defer shutdown.reset();
    var big: [3000]u32 = undefined; // thousands of ticks to prefill in 5-token chunks
    for (&big, 0..) |*t, i| t.* = @intCast((i * 31 + 7) % 250);
    var cs = [_]Client{
        .{ .prompt = &.{ 1, 2, 3 }, .max = 4000 },
        .{ .prompt = &big, .max = 10 },
        .{ .prompt = big[1..], .max = 10 },
    };
    defer for (&cs) |*c| c.got.deinit(gpa);
    var ts: [3]std.Thread = undefined;
    s.hold.store(true, .release); // the short one admitted first: it decodes, the others prefill
    for (&cs, 0..) |*c, i| {
        ts[i] = try std.Thread.spawn(.{}, Client.run, .{ c, s, &rig.model });
        while (s.waiting() < i + 1) std.Thread.yield() catch {};
    }
    s.hold.store(false, .release);
    while (@atomicLoad(usize, &cs[0].got.items.len, .acquire) < 3) std.Thread.yield() catch {};
    shutdown.request();
    for (ts) |t| t.join();
    try testing.expect(cs[0].got.items.len < 4000);
    for (&cs) |*c| try testing.expectEqual(@as(?anyerror, null), c.err);
    try testing.expectEqual(@as(usize, 0), cs[1].got.items.len + cs[2].got.items.len);
    for (slots.busy) |b| try testing.expect(!b);
    // one that comes after the stop is refused
    var late = [_]Client{.{ .prompt = &.{ 4, 5 } }};
    defer late[0].got.deinit(gpa);
    late[0].run(s, &rig.model);
    try testing.expectEqual(@as(?anyerror, error.ShuttingDown), late[0].err);
}

test "scheduler: an injected GPU fault mid-decode recovers on the host, later requests still work" {
    const gpa = testing.allocator;
    const hal = @import("../gpu/hal.zig");
    var rig: Rig = undefined;
    try rig.init(gpa, true);
    defer rig.deinit();
    defer devstep.gpu_attn = false;
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 4, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    if (s.bd) |*b| b.margin = 0;
    try s.start();
    defer s.stop();
    // arm one failure: the next device sync/transfer fails (a batched round)
    hal.fail_ops = 1;
    defer hal.resetForTest();
    var cs = [_]Client{
        .{ .prompt = long[0..30], .max = 20 },
        .{ .prompt = &.{ 11, 22, 33, 44, 55 }, .max = 20 },
        .{ .prompt = long[0..9], .max = 16 },
        .{ .prompt = &.{ 3, 141, 59, 26, 5 }, .max = 16 },
    };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try runAll(s, &rig.model, &cs);
    hal.fail_ops = 0;
    for (&cs) |*c| {
        try testing.expectEqual(@as(?anyerror, null), c.err);
        const want = try alone(gpa, &rig, c);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
    // the device path retired: the scheduler is on the host now, and a fresh
    // request still completes correctly (it is not poisoned)
    try testing.expect(s.bd == null);
    try expectAlone(s, &rig, .{ .prompt = long[0..12], .max = 20 });
    try expectAlone(s, &rig, .{ .prompt = &.{ 9, 8, 7, 6 }, .max = 20 });
}

test "scheduler: ZINC_KV_VRAM_ONLY refuses a mirror VRAM cannot hold, never the CPU core" {
    const gpa = testing.allocator;
    const hal = @import("../gpu/hal.zig");
    const attn_dev = @import("../engine/attn_dev.zig");
    var rig: Rig = undefined;
    try rig.init(gpa, true);
    defer rig.deinit();
    if (!attn_dev.Dims.of(&rig.model.cfg).ok()) return error.SkipZigTest;
    const saved = .{ devstep.gpu_attn, attn_dev.vram_only, hal.fake_free, hal.oom_hook };
    defer devstep.gpu_attn, attn_dev.vram_only, hal.fake_free, hal.oom_hook = saved;
    devstep.gpu_attn = true;
    attn_dev.vram_only = true;
    hal.oom_hook = null;
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    if (s.bd) |*b| b.margin = 0;
    try s.start();
    defer s.stop();
    // VRAM short of the mirror: refused up front with the fit, not run on the CPU
    hal.fake_free = attn_dev.vram_keep + 1024;
    var refused = [_]Client{.{ .prompt = long[0..40], .max = 8 }};
    defer refused[0].got.deinit(gpa);
    try runAll(s, &rig.model, &refused);
    try testing.expectEqual(@as(?anyerror, error.ContextTooLargeForVram), refused[0].err);
    try testing.expectEqual(@as(usize, 0), refused[0].got.items.len);
    try testing.expect(attn_dev.last_vram_fit.? < 40);
    try testing.expectEqual(@as(u64, 0), s.bd.?.cpu_rows);
    // room again: answered on the mirror, as alone, though the plan's working context is
    // shorter than the prompt (it was admitted, then failed AttentionNotInVram)
    hal.fake_free = null;
    const saved_plan = .{ attn_dev.max_cap, attn_dev.plan_grant };
    defer attn_dev.max_cap, attn_dev.plan_grant = saved_plan;
    attn_dev.max_cap = 8;
    attn_dev.plan_grant = 0;
    var ok = [_]Client{.{ .prompt = long[0..40], .max = 8 }};
    defer ok[0].got.deinit(gpa);
    try runAll(s, &rig.model, &ok);
    try testing.expectEqual(@as(?anyerror, null), ok[0].err);
    try testing.expectEqual(@as(u64, 0), s.bd.?.cpu_rows);
    attn_dev.vram_only = false;
    const want = try alone(gpa, &rig, &ok[0]);
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, ok[0].got.items);
}

test "scheduler: VRAM pressure at admission runs 4 streams on the host path, no NotAttached" {
    const gpa = testing.allocator;
    const hal = @import("../gpu/hal.zig");
    var rig: Rig = undefined;
    try rig.init(gpa, true);
    defer rig.deinit();
    defer devstep.gpu_attn = false;

    // no pressure: 4 streams take VRAM slots and decode through the device path
    {
        var slots = try Slots.init(gpa, &rig.model, rig.settings(), 4, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
        defer s.destroy();
        if (s.bd) |*b| b.margin = 0;
        try s.start();
        defer s.stop();
        var cs: [4]Client = undefined;
        for (cs[0..4], 0..) |*c, i| c.* = .{ .prompt = long[0 .. 6 + i * 3], .max = 32 };
        defer for (&cs) |*c| c.got.deinit(gpa);
        try runAll(s, &rig.model, &cs);
        for (&cs) |*c| {
            try testing.expectEqual(@as(?anyerror, null), c.err);
            const want = try alone(gpa, &rig, c);
            defer gpa.free(want);
            try testing.expectEqualSlices(u32, want, c.got.items);
        }
        try testing.expect(s.bd.?.steps > 0); // the batched device path ran
        try testing.expectEqual(@as(u64, 0), s.bd.?.on_host);
        try testing.expect(s.max_batch >= 2);
    }

    // pressure at admission: no room for a slot, so none is attached; the
    // decode tick must run those streams on the host path, not the device path
    // (the branch bug: NotAttached from batch_dev.makeResident / batch_round.run)
    const saved = hal.refuse_above;
    defer hal.refuse_above = saved;
    hal.refuse_above = 1; // every device allocation refused
    const saved_free = hal.fake_free;
    defer hal.fake_free = saved_free;
    hal.fake_free = 0; // planning sees no VRAM: nothing fits
    {
        var slots = try Slots.init(gpa, &rig.model, rig.settings(), 4, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
        defer s.destroy();
        if (s.bd) |*b| b.margin = 0;
        try s.start();
        defer s.stop();
        var cs: [4]Client = undefined;
        for (cs[0..4], 0..) |*c, i| c.* = .{ .prompt = long[0 .. 6 + i * 3], .max = 32 };
        defer for (&cs) |*c| c.got.deinit(gpa);
        try runAll(s, &rig.model, &cs);
        hal.fake_free = saved_free;
        hal.refuse_above = saved;
        for (&cs) |*c| {
            try testing.expectEqual(@as(?anyerror, null), c.err);
            const want = try alone(gpa, &rig, c);
            defer gpa.free(want);
            try testing.expectEqualSlices(u32, want, c.got.items);
        }
        try testing.expect(s.bd.?.on_host > 0); // planned away from VRAM slots
    }
}

test "scheduler: 4/8/16 concurrent streams under VRAM pressure all complete (greedy)" {
    const gpa = testing.allocator;
    const hal = @import("../gpu/hal.zig");
    var rig: Rig = undefined;
    try rig.init(gpa, true);
    defer rig.deinit();
    defer devstep.gpu_attn = false;
    // pressure: allocations above 1 MiB refused -> slots/buffers stay small, the
    // host path serves the overflow; every stream must still complete correctly
    const saved = hal.refuse_above;
    defer hal.refuse_above = saved;
    hal.refuse_above = 1 << 20;
    for ([_]usize{ 4, 8, 16 }) |n| {
        var slots = try Slots.init(gpa, &rig.model, rig.settings(), n, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
        defer s.destroy();
        if (s.bd) |*b| b.margin = 0;
        try s.start();
        defer s.stop();
        var cs: [16]Client = undefined;
        for (cs[0..n], 0..n) |*c, i| {
            c.* = .{ .prompt = long[0 .. 5 + (i % 20)], .max = 16 };
        }
        try runAll(s, &rig.model, cs[0..n]);
        for (cs[0..n]) |*c| {
            try testing.expectEqual(@as(?anyerror, null), c.err);
            const want = try alone(gpa, &rig, c);
            defer gpa.free(want);
            try testing.expectEqualSlices(u32, want, c.got.items);
        }
        for (cs[0..n]) |*c| c.got.deinit(gpa);
    }
}

test "kv budget: one conversation's own prefix-cache entries do not count twice" {
    // One client, two turns. The cache's periodic entries hold the conversation's own
    // pages (shared, refcounted). The share holds the whole second turn plus every
    // entry's copied state, so counting each KV page once, it fits.
    const gpa = testing.allocator;
    const pages = @import("../kv/pages.zig");
    pages.default_shift = 2; // 4 rows a page: page bytes track tokens
    defer pages.default_shift = 8;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const kv_room = engine.kv_room;
    const rb = engine.ram_budget;
    const saved = .{ kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current };
    defer kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current = saved;
    kv_room.reply_horizon = 64;
    kv_room.nvfp4_after = std.math.maxInt(usize);
    kv_room.avail = struct {
        fn f() ?u64 {
            return std.math.maxInt(u64) - 1;
        }
    }.f;
    const per = kv_room.tokenBytes(&rig.model, .bf16) + kv_room.groupBytes(&rig.model) / rig.model.cfg.idx_group;
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = 1000 * per, .sessions = 0 };
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .prefix_every = 16 });
    defer s.destroy();
    s.cache.min_len = 8;
    try s.start();
    var p1: [48]u32 = undefined;
    for (&p1, 0..) |*x, i| x.* = @intCast((i * 37 + 5) % 250);
    var one = [_]Client{.{ .prompt = &p1, .max = 8, .params = .{ .temperature = 0, .given = 1 } }};
    defer one[0].got.deinit(gpa);
    try runAll(s, &rig.model, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
    try testing.expect(s.cache.entries.items.len > 0); // its own periodic entries
    var copies: usize = 0;
    for (s.cache.entries.items) |e| copies += e.snap.copy_bytes;
    // turn 2: the history plus 24 new tokens, 8 reply: 88 tokens of a 100-token share
    var p2: std.ArrayList(u32) = .empty;
    defer p2.deinit(gpa);
    try p2.appendSlice(gpa, &p1);
    try p2.appendSlice(gpa, one[0].got.items);
    for (0..24) |i| try p2.append(gpa, @intCast((i * 13 + 70) % 250));
    rb.current.?.kv = 100 * per + copies;
    var two = [_]Client{.{ .prompt = p2.items, .max = 8, .params = .{ .temperature = 0, .given = 1 } }};
    defer two[0].got.deinit(gpa);
    try runAll(s, &rig.model, &two);
    try testing.expectEqual(@as(?anyerror, null), two[0].err);
    try testing.expectEqual(@as(usize, 8), two[0].got.items.len);
}
