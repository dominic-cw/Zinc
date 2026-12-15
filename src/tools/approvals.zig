//! Manual mode: a call waits here until POST /zinc/tools/approve decides it. Tool ids are
//! random (128 bits, unguessable), so a decision finds its call by id alone.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

pub const Decision = enum { pending, allow, deny, always };

pub const Pending = struct { conversation: []const u8, name: []const u8, decision: Decision = .pending };

var lock: std.atomic.Mutex = .unlocked;
var pending: std.StringHashMapUnmanaged(*Pending) = .empty;
var always: std.StringHashMapUnmanaged(void) = .empty; // "conversation\x00tool", owned
const max_always = 4096; // past it the set starts over (a /v1 turn adds one per id)
const gpa = std.heap.c_allocator;

fn take() void {
    while (!lock.tryLock()) std.atomic.spinLoopHint();
}

pub const id_len = 33; // "t" + 32 hex digits

const getentropy = @import("../sys/pc.zig").getentropy; // glibc 2.25+, macOS, RtlGenRandom

/// A new tool id: "t" + 128 random bits in hex (the OS's CSPRNG).
pub fn nextId(buf: *[id_len]u8) []const u8 {
    var r: [16]u8 = undefined;
    if (getentropy(&r, r.len) != 0) @panic("getentropy failed");
    buf[0] = 't';
    _ = std.fmt.bufPrint(buf[1..], "{x}", .{r}) catch unreachable;
    return buf;
}

fn alwaysKey(buf: []u8, conversation: []const u8, name: []const u8) ?[]const u8 {
    return std.fmt.bufPrint(buf, "{s}\x00{s}", .{ conversation, name }) catch null;
}

/// The user chose "always" for this tool in this conversation (or /v1 turn), until restart.
/// It never skips the untrusted-content gate (loop.callOne).
pub fn alwaysAllowed(conversation: []const u8, name: []const u8) bool {
    if (conversation.len == 0) return false;
    var buf: [512]u8 = undefined;
    const k = alwaysKey(&buf, conversation, name) orelse return false;
    take();
    defer lock.unlock();
    return always.contains(k);
}

pub fn allowAlways(conversation: []const u8, name: []const u8) !void {
    if (conversation.len == 0) return;
    var buf: [512]u8 = undefined;
    const k = alwaysKey(&buf, conversation, name) orelse return;
    take();
    defer lock.unlock();
    if (always.contains(k)) return;
    if (always.count() >= max_always) {
        var it = always.keyIterator();
        while (it.next()) |x| gpa.free(x.*);
        always.clearRetainingCapacity();
    }
    try always.put(gpa, try gpa.dupe(u8, k), {});
}

/// What a wait polls besides the decision: `tick` about every 250 ms (an error ends the
/// wait: the client left); `cancel` (answer now) and `stop` (the user stopped the turn,
/// on `ctx`) end it as a deny.
pub const Checks = struct {
    ctx: *anyopaque = undefined,
    tick: ?*const fn (*anyopaque) anyerror!void = null,
    cancel: ?*const std.atomic.Value(bool) = null,
    stop: ?*const fn (*anyopaque) bool = null,
};

/// Put `id` up for a decision before it is announced, so a decision posted the instant
/// the announcement arrives finds it. Then `waitOn` (or `drop`, if the announcement failed).
pub fn register(id: []const u8, conversation: []const u8, name: []const u8) !*Pending {
    const p = try gpa.create(Pending);
    errdefer gpa.destroy(p);
    p.* = .{ .conversation = conversation, .name = name };
    take();
    defer lock.unlock();
    try pending.put(gpa, id, p);
    return p;
}

/// Take a registered call back without waiting.
pub fn drop(id: []const u8, p: *Pending) void {
    take();
    _ = pending.remove(id);
    lock.unlock();
    gpa.destroy(p);
}

/// Wait for a registered call's decision; past `timeout_ms` it is denied. Frees `p`.
pub fn waitOn(p: *Pending, id: []const u8, timeout_ms: u64, c: Checks) !Decision {
    defer drop(id, p);
    var waited: u64 = 0;
    while (true) : (waited += 50) {
        if (c.cancel) |f| if (f.load(.acquire)) return .deny;
        if (c.stop) |f| if (f(c.ctx)) return .deny;
        take();
        const d = p.decision;
        lock.unlock();
        if (d != .pending) {
            if (d == .always) try allowAlways(p.conversation, p.name);
            return d;
        }
        if (waited >= timeout_ms) return .deny;
        if (waited % 250 == 0) if (c.tick) |t| try t(c.ctx);
        sleepMs(50);
    }
}

/// register + waitOn.
pub fn wait(id: []const u8, conversation: []const u8, name: []const u8, timeout_ms: u64, c: Checks) !Decision {
    return waitOn(try register(id, conversation, name), id, timeout_ms, c);
}

/// Decide `id` (from the approve endpoint). False: no such call is waiting (or it belongs
/// to another conversation).
pub fn decide(id: []const u8, conversation: ?[]const u8, d: Decision) bool {
    take();
    defer lock.unlock();
    const p = pending.get(id) orelse return false;
    if (conversation) |c| if (c.len > 0 and !std.mem.eql(u8, c, p.conversation)) return false;
    p.decision = d;
    return true;
}

pub fn sleepMs(ms: u64) void {
    const ts: libc.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast((ms % 1000) * 1_000_000) };
    _ = libc.nanosleep(&ts, null);
}

test "a waiting call gets its decision; always is remembered" {
    const T = struct {
        fn run(id: []const u8, out: *Decision) void {
            out.* = wait(id, "c1", "web_search", 5000, .{}) catch .deny;
        }
    };
    var buf: [id_len]u8 = undefined;
    const id = try std.testing.allocator.dupe(u8, nextId(&buf));
    var buf2: [id_len]u8 = undefined;
    try std.testing.expect(id.len == 33 and !std.mem.eql(u8, id, nextId(&buf2)));
    defer std.testing.allocator.free(id);
    var got: Decision = .pending;
    const t = try std.Thread.spawn(.{}, T.run, .{ id, &got });
    while (!decide(id, "c1", .always)) sleepMs(5);
    t.join();
    try std.testing.expectEqual(Decision.always, got);
    try std.testing.expect(alwaysAllowed("c1", "web_search"));
    try std.testing.expect(!alwaysAllowed("c2", "web_search") and !alwaysAllowed("", "web_search")); // not global
    try std.testing.expect(!decide(id, null, .allow)); // gone once decided
    try std.testing.expectEqual(Decision.deny, try wait("tx", "c", "n", 0, .{}));
    // answer now ends a wait as a deny at the next tick
    var flag = std.atomic.Value(bool).init(true);
    try std.testing.expectEqual(Decision.deny, try wait("ty", "c", "n", 5000, .{ .cancel = &flag }));
    // so does a stop
    const S = struct {
        fn yes(_: *anyopaque) bool {
            return true;
        }
    };
    try std.testing.expectEqual(Decision.deny, try wait("tz", "c", "n", 5000, .{ .stop = S.yes }));
    // a call registered first takes a decision before its wait
    const p = try register("tw", "c", "n");
    try std.testing.expect(decide("tw", "c", .allow));
    try std.testing.expectEqual(Decision.allow, try waitOn(p, "tw", 0, .{}));
    try std.testing.expect(!decide("tw", "c", .allow)); // gone after
}
