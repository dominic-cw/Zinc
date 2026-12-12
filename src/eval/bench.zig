//! `zn eval --suite quick|full`: the public benchmarks of evals/manifest.json against a
//! server (or a scripted client in tests). Each suite becomes one record.Cat.
const std = @import("std");
const client = @import("client.zig");
const man = @import("manifest.zig");
const math = @import("math.zig");
const gsm8k = @import("gsm8k.zig");
const heplus = @import("heplus.zig");
const lcb = @import("lcb.zig");
const bfcl = @import("bfcl.zig");
const ruler = @import("ruler.zig");
const judge = @import("judge.zig");
const stats = @import("stats.zig");
const Tally = @import("run.zig").Tally;
const Cat = @import("record.zig").Cat;

pub const Opts = struct {
    quick: bool = true,
    only: []const u8 = "", // comma list of suite name prefixes
    limit: usize = 0, // items a suite at most (0: the manifest's count); --dry
    think_math: bool = false,
    think_tools: bool = false, // BFCL with thinking on and no budget (the server's own cap)
    math_tokens: usize = 1024,
    code_tokens: usize = 1536,
    lcb_tokens: usize = 2048,
    tool_tokens: usize = 512,
    ruler_lengths: []const usize = &.{}, // empty: the manifest's

    pub fn fullOpts() Opts {
        return .{ .quick = false, .think_math = true, .math_tokens = 4096, .code_tokens = 2048, .lcb_tokens = 4096 };
    }

    pub fn wants(o: Opts, name: []const u8) bool {
        if (o.only.len == 0) return true;
        var it = std.mem.tokenizeScalar(u8, o.only, ',');
        while (it.next()) |x| if (std.mem.startsWith(u8, name, x)) return true;
        return false;
    }
};

/// `C`: client.Client, or a test double with chat, count and last_error.
pub fn Ctx(comptime C: type) type {
    return struct {
        io: std.Io,
        a: std.mem.Allocator,
        c: *C,
        m: man.Manifest,
        dir: []const u8, // ~/.zinc/evals: data/ and work/ under it
        o: Opts,
        out: *std.Io.Writer,
        n_ctx: usize,
        trace: std.ArrayList(u8) = .empty,

        const Self = @This();

        fn ids(x: *Self, suite: []const u8) ![]const []const u8 {
            const s = x.m.suite(suite) orelse return error.BadManifest;
            const q: usize = if (s.quick == .integer) @intCast(s.quick.integer) else 0;
            const n = if (x.o.quick) q else 0;
            const all = man.prefix(s.ids, n);
            return man.prefix(all, x.o.limit);
        }

        fn file(x: *Self, name: []const u8) ![]const u8 {
            const d = x.m.dataset(name) orelse return error.BadManifest;
            return std.Io.Dir.cwd().readFileAlloc(x.io, try man.path(x.a, x.dir, d), x.a, .limited(1 << 30));
        }

        fn work(x: *Self) ![]const u8 {
            return std.fs.path.join(x.a, &.{ x.dir, "work" });
        }

        fn ask(x: *Self, text: []const u8, o: client.Opts) !client.Reply {
            return x.c.chat(x.a, &.{.{ .role = "user", .content = text }}, o);
        }

        pub fn gsm(x: *Self) !Cat {
            var t = Tally.init(x, "gsm8k");
            for (try gsm8k.load(x.a, try x.file("gsm8k_test"), try x.ids("gsm8k"))) |it| {
                const r = x.ask(try math.prompt(x.a, it), .{ .think = x.o.think_math, .max_tokens = x.o.math_tokens }) catch |e| {
                    try t.failed(x, it.id, e);
                    continue;
                };
                try t.item(x, it.id, math.score(r.content, it.a), r, r.content);
            }
            return t.done(x);
        }

        pub fn humanevalplus(x: *Self) !Cat {
            var t = Tally.init(x, "humanevalplus");
            if (judge.unavailable(x.a, x.io)) |why| {
                t.cat.skipped = why;
                return t.done(x);
            }
            for (try heplus.load(x.a, try x.file("humanevalplus"), try x.ids("humanevalplus"))) |it| {
                const r = x.ask(try heplus.prompt(x.a, it), .{ .max_tokens = x.o.code_tokens }) catch |e| {
                    try t.failed(x, it.task_id, e);
                    continue;
                };
                const v = heplus.score(x.io, x.a, try x.work(), it, try heplus.program(x.a, it, r.content)) catch |e| {
                    try t.failed(x, it.task_id, e);
                    continue;
                };
                try t.item(x, it.task_id, v.ok, r, r.content);
            }
            return t.done(x);
        }

        pub fn livecodebench(x: *Self) !Cat {
            var t = Tally.init(x, "livecodebench");
            if (judge.unavailable(x.a, x.io)) |why| {
                t.cat.skipped = why;
                return t.done(x);
            }
            const items = try std.fs.path.join(x.a, &.{ x.dir, "data", "lcb", "items" });
            for (try x.ids("livecodebench")) |id| {
                // a problem's tests reach 32 MB: freed after each
                var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                defer arena.deinit();
                const pa = arena.allocator();
                const p = try lcb.load(x.io, pa, items, id);
                const r = x.ask(try lcb.prompt(pa, p), .{ .max_tokens = x.o.lcb_tokens }) catch |e| {
                    try t.failed(x, id, e);
                    continue;
                };
                const v = lcb.score(x.io, pa, try x.work(), p, r.content) catch |e| {
                    try t.failed(x, id, e);
                    continue;
                };
                try t.item(x, id, v.ok, r, r.content);
            }
            return t.done(x);
        }

        pub fn bfclCat(x: *Self, kind: bfcl.Kind) !Cat {
            const name = try std.fmt.allocPrint(x.a, "bfcl_{s}", .{@tagName(kind)});
            var t = Tally.init(x, name);
            const items = try loadJsonl(bfcl.Item, x.a, try x.file(name));
            const answers = try loadJsonl(bfcl.Answer, x.a, try x.file(try std.fmt.allocPrint(x.a, "{s}_answers", .{name})));
            for (try x.ids(name)) |id| {
                const it = byId(bfcl.Item, items, id) orelse return error.BadId;
                const ans = byId(bfcl.Answer, answers, id) orelse return error.BadId;
                var msgs: std.ArrayList(client.Msg) = .empty;
                if (it.question.len > 0) for (it.question[0]) |m| try msgs.append(x.a, .{ .role = m.role, .content = m.content });
                const r = x.c.chat(x.a, msgs.items, .{ .think = x.o.think_tools, .max_tokens = x.o.tool_tokens, .tools = try bfcl.tools(x.a, it.function) }) catch |e| {
                    try t.failed(x, id, e);
                    continue;
                };
                const names = try x.a.alloc([]const u8, r.calls.len);
                const args = try x.a.alloc([]const u8, r.calls.len);
                for (r.calls, names, args) |cl, *n, *g| {
                    n.* = cl.name;
                    g.* = cl.arguments;
                }
                const what = try std.json.Stringify.valueAlloc(x.a, r.calls, .{});
                try t.item(x, id, bfcl.score(x.a, kind, it, ans, names, args), r, what);
            }
            return t.done(x);
        }

        /// One Cat a length: every task's samples at it (sub: passes per task).
        pub fn rulerCat(x: *Self, len: usize, per_task: usize) !Cat {
            var t = Tally.init(x, try std.fmt.allocPrint(x.a, "ruler_{d}k", .{len / 1024}));
            if (len > x.n_ctx) { // the prompt is sized to len - 300 tokens, the reply to 128
                t.cat.skipped = try std.fmt.allocPrint(x.a, "needs {d} tokens of context, the server has {d} (zn serve --ctx)", .{ len, x.n_ctx });
                return t.done(x);
            }
            const tasks = [_]ruler.Task{ .niah_single, .niah_multikey, .vt };
            var sub: [3]usize = @splat(0);
            for (tasks, 0..) |k, ti| {
                // bytes per token for this task's text, from one sample
                const probe = try ruler.generate(x.a, x.m.seed, k, len, 999, 8000);
                const per = @as(f64, @floatFromInt(probe.prompt.len)) / @as(f64, @floatFromInt(@max(1, try x.c.count(x.a, probe.prompt))));
                const chars: usize = @intFromFloat(@as(f64, @floatFromInt(len -| 300)) * per);
                for (0..per_task) |i| {
                    const s = try ruler.generate(x.a, x.m.seed, k, len, i, chars);
                    const r = x.ask(s.prompt, .{ .max_tokens = 128 }) catch |e| {
                        try t.failed(x, s.id, e);
                        continue;
                    };
                    const ok = ruler.score(r.content, s.answers);
                    sub[ti] += @intFromBool(ok);
                    try t.item(x, s.id, ok, r, r.content);
                }
            }
            var c = t.done(x);
            c.sub = try x.a.dupe(@import("record.zig").Sub, &.{ .{ .name = "niah", .pass = sub[0] }, .{ .name = "multikey", .pass = sub[1] }, .{ .name = "vt", .pass = sub[2] } });
            return c;
        }

        /// Every wanted suite, then "overall": all items pooled.
        pub fn every(x: *Self) ![]const Cat {
            var l: std.ArrayList(Cat) = .empty;
            if (x.o.wants("gsm8k")) try l.append(x.a, try x.gsm());
            if (x.o.wants("humanevalplus")) try l.append(x.a, try x.humanevalplus());
            if (x.o.wants("livecodebench")) try l.append(x.a, try x.livecodebench());
            for ([_]bfcl.Kind{ .simple, .multiple, .parallel }) |k| if (x.o.wants(try std.fmt.allocPrint(x.a, "bfcl_{s}", .{@tagName(k)}))) try l.append(x.a, try x.bfclCat(k));
            if (x.o.wants("ruler")) {
                const s = x.m.suite("ruler") orelse return error.BadManifest;
                for (s.lengths, 0..) |len, i| {
                    if (x.o.ruler_lengths.len > 0 and std.mem.indexOfScalar(usize, x.o.ruler_lengths, len) == null) continue;
                    var n = if (x.o.quick) quickCount(s.quick, i) else if (i < s.full.len) s.full[i] else 0;
                    if (x.o.limit > 0) n = @min(n, x.o.limit);
                    if (n > 0) try l.append(x.a, try x.rulerCat(len, n));
                }
            }
            try l.append(x.a, overall(l.items));
            return l.items;
        }
    };
}

fn quickCount(q: std.json.Value, i: usize) usize {
    if (q != .array or i >= q.array.items.len) return 0;
    const v = q.array.items[i];
    return if (v == .integer and v.integer > 0) @intCast(v.integer) else 0;
}

pub fn overall(cats: []const Cat) Cat {
    var o: Cat = .{ .name = "overall" };
    for (cats) |c| {
        o.n += c.n;
        o.pass += c.pass;
        o.errors += c.errors;
        o.truncated += c.truncated;
        o.tokens += c.tokens;
        o.secs += c.secs;
    }
    const w = stats.wilson(o.pass, o.n);
    o.lo = w[0];
    o.hi = w[1];
    return o;
}

/// JSON lines, or one JSON array.
pub fn loadJsonl(comptime T: type, a: std.mem.Allocator, body: []const u8) ![]T {
    var out: std.ArrayList(T) = .empty;
    var it = std.mem.tokenizeScalar(u8, body, '\n');
    while (it.next()) |l| try out.append(a, try std.json.parseFromSliceLeaky(T, a, l, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }));
    return out.items;
}

fn byId(comptime T: type, xs: []const T, id: []const u8) ?T {
    for (xs) |x| if (std.mem.eql(u8, x.id, id)) return x;
    return null;
}
