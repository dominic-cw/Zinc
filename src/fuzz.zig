//! Seeded mutation fuzzing as plain tests. Input i of a target is a pure function of
//! (target, seed, i), so a crash replays with ZN_FUZZ_FROM=i ZN_FUZZ_ITERS=1.
//! ZN_FUZZ_ITERS scales runs (default: a few hundred, CI time); ZN_FUZZ_SEED changes them.
//! Each input runs under an allocation cap and a per-input leak check.
const std = @import("std");
const libc = @import("sys/pc.zig").c;
const Value = std.json.Value;

pub const Options = struct {
    iters: usize = 200,
    /// One allocation larger than this is a bug (a declared length trusted).
    cap: usize = 64 << 20,
    /// Most mutations applied to a seed.
    depth: u8 = 8,
    json: bool = false, // mutate the parsed tree, not only bytes
};

fn env(name: [*:0]const u8) ?u64 {
    const s = libc.getenv(name) orelse return null;
    return std.fmt.parseInt(u64, std.mem.span(s), 10) catch null;
}

pub fn itersFor(default: usize) usize {
    return @intCast(env("ZN_FUZZ_ITERS") orelse default);
}

/// Allocation cap and live-byte count around a backing allocator.
pub const Capped = struct {
    back: std.mem.Allocator,
    cap: usize,
    live: usize = 0,
    peak: usize = 0, // the most live at once
    breach: usize = 0, // the first over-cap request

    pub fn allocator(c: *Capped) std.mem.Allocator {
        return .{ .ptr = c, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn over(c: *Capped, n: usize) bool {
        if (n <= c.cap) return false;
        if (c.breach == 0) c.breach = n;
        return true;
    }
    fn alloc(p: *anyopaque, n: usize, a: std.mem.Alignment, ra: usize) ?[*]u8 {
        const c: *Capped = @ptrCast(@alignCast(p));
        if (c.over(n)) return null;
        const r = c.back.rawAlloc(n, a, ra) orelse return null;
        c.live += n;
        c.peak = @max(c.peak, c.live);
        return r;
    }
    fn resize(p: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) bool {
        const c: *Capped = @ptrCast(@alignCast(p));
        if (c.over(n) or !c.back.rawResize(m, a, n, ra)) return false;
        c.live = c.live - m.len + n;
        c.peak = @max(c.peak, c.live);
        return true;
    }
    fn remap(p: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        const c: *Capped = @ptrCast(@alignCast(p));
        if (c.over(n)) return null;
        const r = c.back.rawRemap(m, a, n, ra) orelse return null;
        c.live = c.live - m.len + n;
        c.peak = @max(c.peak, c.live);
        return r;
    }
    fn free(p: *anyopaque, m: []u8, a: std.mem.Alignment, ra: usize) void {
        const c: *Capped = @ptrCast(@alignCast(p));
        c.live -= m.len;
        c.back.rawFree(m, a, ra);
    }
};

/// Run `f(ctx, alloc, input)` over mutations of `seeds`. Errors from `f` are fine (a
/// clear rejection) except error.Invariant; a panic is a crash.
pub fn run(
    comptime name: []const u8,
    seeds: []const []const u8,
    o: Options,
    ctx: anytype,
    comptime f: fn (@TypeOf(ctx), std.mem.Allocator, []const u8) anyerror!void,
) !void {
    const gpa = std.testing.allocator;
    const n = itersFor(o.iters);
    const from: usize = @intCast(env("ZN_FUZZ_FROM") orelse 0);
    const base = (env("ZN_FUZZ_SEED") orelse 0) ^ std.hash.Wyhash.hash(0, name);
    const t0 = std.Io.Clock.awake.now(std.testing.io);
    var slowest: i96 = 0;
    for (from..from + n) |i| {
        var rng = std.Random.DefaultPrng.init(base +% i *% 0x9E3779B97F4A7C15);
        const input = try mutate(gpa, rng.random(), seeds, o);
        defer gpa.free(input);
        if (libc.getenv("ZN_FUZZ_SAVE")) |dir| save(std.mem.span(dir), name, input);
        var c: Capped = .{ .back = gpa, .cap = o.cap };
        const s = std.Io.Clock.awake.now(std.testing.io);
        f(ctx, c.allocator(), input) catch |err| if (err == error.Invariant) {
            std.debug.print("fuzz {s}: invariant broken at input {d}\n", .{ name, i });
            return err;
        };
        slowest = @max(slowest, s.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds);
        if (c.breach != 0) {
            std.debug.print("fuzz {s}: input {d} asked for {d} bytes at once\n", .{ name, i, c.breach });
            return error.OverAllocation;
        }
        if (c.live != 0) {
            std.debug.print("fuzz {s}: input {d} leaked {d} bytes\n", .{ name, i, c.live });
            return error.Leak;
        }
    }
    if (n > 1000) std.debug.print("fuzz {s}: {d} inputs, {d} ms, slowest {d} us\n", .{
        name, n, @divTrunc(t0.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds, 1_000_000), @divTrunc(slowest, 1000),
    });
}

/// The input about to run, for replay after a crash (ZN_FUZZ_SAVE=DIR: DIR/NAME.bin).
fn save(dir: []const u8, comptime name: []const u8, input: []const u8) void {
    var buf: [4096]u8 = undefined;
    const p = std.fmt.bufPrint(&buf, "{s}/" ++ name ++ ".bin", .{dir}) catch return;
    const f = std.Io.Dir.cwd().createFile(std.testing.io, p, .{}) catch return;
    defer f.close(std.testing.io);
    f.writePositionalAll(std.testing.io, input, 0) catch {};
}

const dict = [_][]const u8{
    "\r\n",                   "\r\n\r\n",             ":",                   " ",                "%2e%2e",                     "%00",
    "/../",                   "\x00",                 "\xff",                "\xc3",             "\xf0\x9f",                   "{",
    "}",                      "[",                    "]",                   "\"",               "\\u0000",                    "\\ud800",
    "null",                   "true",                 "-1",                  "0",                "1e999",                      "18446744073709551616",
    "4294967295",             "-9223372036854775808", "9223372036854775807", "Content-Length: ", "Transfer-Encoding: chunked", "<|im_end|>",
    "<think>",                "</think>",             "<tool_call>",         "</tool_call>",     "<function=",                 "<parameter=",
    "data:image/png;base64,", "Host: localhost",
};

pub fn mutate(gpa: std.mem.Allocator, r: std.Random, seeds: []const []const u8, o: Options) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    const seed = seeds[r.uintLessThan(usize, seeds.len)];
    if (o.json and r.uintLessThan(u8, 4) != 0) {
        if (try mutateJson(gpa, r, seed, seeds)) |j| {
            buf = .fromOwnedSlice(j);
            if (r.uintLessThan(u8, 4) != 0) return buf.toOwnedSlice(gpa);
        }
    }
    if (buf.items.len == 0) try buf.appendSlice(gpa, seed);
    const k = 1 + r.uintLessThan(u8, o.depth);
    for (0..k) |_| try mutateBytes(gpa, r, &buf, seeds);
    return buf.toOwnedSlice(gpa);
}

fn mutateBytes(gpa: std.mem.Allocator, r: std.Random, b: *std.ArrayList(u8), seeds: []const []const u8) !void {
    const len = b.items.len;
    const at = if (len == 0) 0 else r.uintLessThan(usize, len);
    switch (r.uintLessThan(u8, 10)) {
        0 => if (len > 0) {
            b.items[at] ^= @as(u8, 1) << r.int(u3);
        },
        1 => if (len > 0) {
            b.items[at] = r.int(u8);
        },
        2 => if (len > 0) { // delete a run
            const n = @min(len - at, 1 + r.uintLessThan(usize, 16));
            b.replaceRangeAssumeCapacity(at, n, &.{});
        },
        3 => try b.insertSlice(gpa, at, dict[r.uintLessThan(usize, dict.len)]),
        4 => if (len > 0) { // repeat a run
            const n = @min(len - at, 1 + r.uintLessThan(usize, 64));
            const times = 1 + r.uintLessThan(usize, 8);
            const run_ = try gpa.dupe(u8, b.items[at..][0..n]);
            defer gpa.free(run_);
            for (0..times) |_| try b.insertSlice(gpa, at, run_);
        },
        5 => { // splice another seed's tail
            const s = seeds[r.uintLessThan(usize, seeds.len)];
            if (s.len == 0) return;
            const from = r.uintLessThan(usize, s.len);
            b.shrinkRetainingCapacity(at);
            try b.appendSlice(gpa, s[from..]);
        },
        6 => b.shrinkRetainingCapacity(at), // truncate
        7 => if (len >= 8) { // an interesting little-endian integer
            const p = r.uintLessThan(usize, len - 7);
            const vals = [_]u64{ 0, 1, 0x7fff_ffff, 0xffff_ffff, 1 << 32, std.math.maxInt(u63), std.math.maxInt(u64), len, len + 1 };
            std.mem.writeInt(u64, b.items[p..][0..8], vals[r.uintLessThan(usize, vals.len)], .little);
        },
        8 => if (len > 0) { // swap two bytes
            const j = r.uintLessThan(usize, len);
            std.mem.swap(u8, &b.items[at], &b.items[j]);
        },
        else => if (len > 0) { // arithmetic on a digit run
            if (std.ascii.isDigit(b.items[at])) b.items[at] = '0' + r.uintLessThan(u8, 10);
        },
    }
}

/// Parse, change one node, re-serialize; null when the seed is not JSON.
fn mutateJson(gpa: std.mem.Allocator, r: std.Random, seed: []const u8, seeds: []const []const u8) !?[]u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var root = std.json.parseFromSliceLeaky(Value, a, seed, .{}) catch return null;
    const other = std.json.parseFromSliceLeaky(Value, a, seeds[r.uintLessThan(usize, seeds.len)], .{}) catch Value.null;
    const k = 1 + r.uintLessThan(u8, 4);
    for (0..k) |_| {
        const target = pick(r, &root, 0);
        try change(a, r, target, other);
    }
    if (nesting(root, 0) > 200) return null; // Stringify asserts at 256
    return try std.json.Stringify.valueAlloc(gpa, root, .{});
}

fn nesting(v: Value, d: usize) usize {
    if (d > 200) return d;
    var m = d;
    switch (v) {
        .array => |arr| for (arr.items) |x| {
            m = @max(m, nesting(x, d + 1));
        },
        .object => |obj| for (obj.values()) |x| {
            m = @max(m, nesting(x, d + 1));
        },
        else => {},
    }
    return m;
}

/// A random node, preferring deeper ones.
fn pick(r: std.Random, v: *Value, depth: usize) *Value {
    if (depth > 64 or r.uintLessThan(u8, 3) == 0) return v;
    switch (v.*) {
        .array => |*arr| if (arr.items.len > 0) return pick(r, &arr.items[r.uintLessThan(usize, arr.items.len)], depth + 1),
        .object => |*obj| if (obj.count() > 0) return pick(r, &obj.values()[r.uintLessThan(usize, obj.count())], depth + 1),
        else => {},
    }
    return v;
}

fn change(a: std.mem.Allocator, r: std.Random, v: *Value, other: Value) !void {
    const strs = [_][]const u8{ "", "x", "\x00", "../../etc/passwd", "user", "assistant", "tool", "system", "image_url", "text", "data:image/png;base64,AAAA", "<|im_end|>", "\xff\xfe", "\u{1F600}" };
    switch (r.uintLessThan(u8, 12)) {
        0 => v.* = .null,
        1 => v.* = .{ .bool = r.boolean() },
        2 => v.* = .{ .integer = ([_]i64{ -1, 0, 1, std.math.maxInt(i64), std.math.minInt(i64), 1 << 32, 65536 })[r.uintLessThan(usize, 7)] },
        3 => v.* = .{ .float = ([_]f64{ 1e308, -0.0, 0.5, std.math.nan(f64) })[r.uintLessThan(usize, 4)] },
        4 => v.* = .{ .string = strs[r.uintLessThan(usize, strs.len)] },
        5 => v.* = .{ .array = std.json.Array.init(a) },
        6 => v.* = .{ .object = .empty },
        7 => v.* = try clone(a, other),
        8 => switch (v.*) { // duplicate an element or wrap it
            .array => |*arr| if (arr.items.len > 0) try arr.append(try clone(a, arr.items[r.uintLessThan(usize, arr.items.len)])),
            else => {
                var arr = std.json.Array.init(a);
                try arr.append(v.*);
                v.* = .{ .array = arr };
            },
        },
        9 => switch (v.*) { // drop a key or element
            .object => |*obj| if (obj.count() > 0) obj.orderedRemoveAt(r.uintLessThan(usize, obj.count())),
            .array => |*arr| if (arr.items.len > 0) {
                _ = arr.orderedRemove(r.uintLessThan(usize, arr.items.len));
            },
            else => {},
        },
        10 => if (v.* == .object and other == .object) { // graft keys from another seed
            // copies first: `other` may be `v` itself
            const keys = try a.dupe([]const u8, other.object.keys());
            const vals = try a.dupe(Value, other.object.values());
            for (keys, vals) |k, x| if (r.boolean()) try v.object.put(a, k, try clone(a, x));
        },
        else => if (v.* == .string) { // stretch a string
            const s = try a.alloc(u8, v.string.len * 4 + 1);
            for (s, 0..) |*c, i| c.* = if (v.string.len == 0) 'a' else v.string[i % v.string.len];
            v.string = s;
        },
    }
}

/// A deep copy, so later edits do not reach shared nodes.
fn clone(a: std.mem.Allocator, v: Value) !Value {
    switch (v) {
        .array => |arr| {
            var out = try std.json.Array.initCapacity(a, arr.items.len);
            for (arr.items) |x| out.appendAssumeCapacity(try clone(a, x));
            return .{ .array = out };
        },
        .object => |obj| {
            var out: std.json.ObjectMap = .empty;
            for (obj.keys(), obj.values()) |k, x| try out.put(a, k, try clone(a, x));
            return .{ .object = out };
        },
        else => return v,
    }
}

/// Valid JSON (and so valid UTF-8), else error.Invariant.
pub fn expectJson(gpa: std.mem.Allocator, s: []const u8) !void {
    if (!std.unicode.utf8ValidateSlice(s)) return error.Invariant;
    // duplicate keys are legal JSON (a model may repeat a parameter)
    var p = std.json.parseFromSlice(Value, gpa, s, .{ .duplicate_field_behavior = .use_last }) catch |e| {
        if (e == error.OutOfMemory) return e;
        std.debug.print("not JSON: {s}\n", .{s[0..@min(s.len, 400)]});
        return error.Invariant;
    };
    p.deinit();
}

test "fuzz harness: replays an input and catches an over-allocation" {
    var r1 = std.Random.DefaultPrng.init(7);
    var r2 = std.Random.DefaultPrng.init(7);
    const a = try mutate(std.testing.allocator, r1.random(), &.{"{\"a\":[1]}"}, .{ .json = true });
    defer std.testing.allocator.free(a);
    const b = try mutate(std.testing.allocator, r2.random(), &.{"{\"a\":[1]}"}, .{ .json = true });
    defer std.testing.allocator.free(b);
    try std.testing.expectEqualStrings(a, b);
    var c: Capped = .{ .back = std.testing.allocator, .cap = 16 };
    try std.testing.expectError(error.OutOfMemory, c.allocator().alloc(u8, 17));
    try std.testing.expectEqual(@as(usize, 17), c.breach);
}
