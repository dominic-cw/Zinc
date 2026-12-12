//! `zn eval --suite quick|full|dry`: the public benchmarks (src/eval/bench.zig) as a quality
//! gate. Results go to ~/.zinc/evals/results/TIME-SUITE.json; --baseline compares.
const std = @import("std");
const builtin = @import("builtin");
const ev = @import("eval.zig");
const env = @import("perf_env.zig");
const client = @import("../eval/client.zig");
const man = @import("../eval/manifest.zig");
const bench = @import("../eval/bench.zig");
const rec = @import("../eval/record.zig");
const gate = @import("../eval/gate.zig");

pub const usage =
    \\usage: zn eval --suite quick|full|dry [--port 8080] [--key KEY] [--local MODEL_DIR [--serve "ARGS"]]
    \\         [--only gsm8k,humanevalplus,livecodebench,bfcl,ruler] [--limit N] [--think | --no-think] [--think-tools]
    \\         [--ruler 4096,16384] [--baseline FILE] [--save-baseline FILE] [--json FILE] [--data DIR]
    \\  GSM8K, HumanEval+, LiveCodeBench, BFCL and RULER from evals/manifest.json (`zn eval fetch`
    \\  first). quick: a prefix of every suite (~20 min on the real model); full: all (overnight);
    \\  dry: two items a suite, short replies, for the tiny model. Accuracy with 95% Wilson
    \\  intervals per suite and pooled. --baseline: exit 3 when a suite falls below the
    \\  baseline's lower bound. --think-tools: BFCL thinks (no budget, 16K tokens a reply).
    \\  Exit: 0 ok, 2 invalid, 3 regression, 4 no server or data.
    \\
;

/// Bump when a prompt or scorer changes: results before and after do not compare.
const scorer_version = 1;

const Opts = struct {
    suite: []const u8 = "quick",
    port: u16 = 8080,
    key: ?[]const u8 = null,
    local: ?[]const u8 = null,
    serve: []const u8 = "",
    data: []const u8 = "evals",
    baseline: ?[]const u8 = null,
    save_baseline: ?[]const u8 = null,
    json: ?[]const u8 = null,
    b: bench.Opts = .{},
};

fn parse(a: std.mem.Allocator, args: []const []const u8) ?Opts {
    var o: Opts = .{};
    var think: ?bool = null;
    var think_tools = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const x = args[i];
        if (std.mem.eql(u8, x, "--think")) think = true else if (std.mem.eql(u8, x, "--no-think")) think = false else if (std.mem.eql(u8, x, "--think-tools")) think_tools = true else {
            if (i + 1 >= args.len) return null;
            i += 1;
            const v = args[i];
            const eq = std.mem.eql;
            if (eq(u8, x, "--suite")) o.suite = v else if (eq(u8, x, "--key")) o.key = v else if (eq(u8, x, "--local")) o.local = v else if (eq(u8, x, "--serve")) o.serve = v else if (eq(u8, x, "--only")) o.b.only = v else if (eq(u8, x, "--data")) o.data = v else if (eq(u8, x, "--baseline")) o.baseline = v else if (eq(u8, x, "--save-baseline")) o.save_baseline = v else if (eq(u8, x, "--json")) o.json = v else if (eq(u8, x, "--port")) {
                o.port = std.fmt.parseInt(u16, v, 10) catch return null;
            } else if (eq(u8, x, "--limit")) {
                o.b.limit = std.fmt.parseInt(usize, v, 10) catch return null;
            } else if (eq(u8, x, "--ruler")) {
                var l: std.ArrayList(usize) = .empty;
                var it = std.mem.tokenizeScalar(u8, v, ',');
                while (it.next()) |s| l.append(a, std.fmt.parseInt(usize, s, 10) catch return null) catch return null;
                o.b.ruler_lengths = l.items;
            } else return null;
        }
    }
    const only = o.b.only;
    const limit = o.b.limit;
    const lens = o.b.ruler_lengths;
    if (std.mem.eql(u8, o.suite, "full")) o.b = bench.Opts.fullOpts() else if (std.mem.eql(u8, o.suite, "dry")) {
        o.b = .{ .limit = 2, .math_tokens = 32, .code_tokens = 48, .lcb_tokens = 48, .tool_tokens = 24 };
        if (lens.len == 0) o.b.ruler_lengths = &.{4096};
    } else if (!std.mem.eql(u8, o.suite, "quick")) return null;
    o.b.only = only;
    if (limit > 0) o.b.limit = limit;
    if (lens.len > 0) o.b.ruler_lengths = lens;
    if (think) |th| o.b.think_math = th;
    // room for 8K of thinking: under max_tokens a quarter stays for the answer (think_budget)
    if (think_tools) {
        o.b.think_tools = true;
        if (!std.mem.eql(u8, o.suite, "dry")) o.b.tool_tokens = 16384;
    }
    return o;
}

pub fn run(io: std.Io, a: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    const o = parse(a, args) orelse return @import("cli_io.zig").badFlagFromArgsKnown(out, "eval", args, usage, &.{ "--suite", "--key", "--local", "--serve", "--only", "--data", "--baseline", "--save-baseline", "--json", "--port", "--limit", "--ruler", "--think", "--no-think", "--think-tools" });
    const dir = try ev.evalsDir(io, a);
    const src = ev.findData(io, a, o.data);
    const m = man.load(io, a, try std.fs.path.join(a, &.{ src, "manifest.json" })) catch |e| {
        try out.print("zn eval: no manifest in {s}: {s}\n", .{ src, @errorName(e) });
        try out.flush();
        return 4;
    };
    for (m.datasets) |d| if (man.check(io, try man.path(a, dir, d), d) != .ok) {
        try out.print("zn eval: {s} is missing or changed in {s}/data: run `zn eval fetch`\n", .{ d.file, dir });
        try out.flush();
        return 4;
    };

    var srv: ?ev.Local = null;
    defer if (srv) |*s| s.stop(io);
    var port = o.port;
    if (o.local) |md| {
        srv = ev.Local.start(io, a, md, o.serve, dir, out) catch |e| {
            try out.print("zn eval: could not start zn serve: {s} (log: {s}/serve.log)\n", .{ @errorName(e), dir });
            try out.flush();
            return 4;
        };
        port = srv.?.port;
    }
    var c: client.Client = .{ .port = port, .key = o.key };
    const props = c.get(a, "/props") catch {
        try out.print("zn eval: no server answering on port {d} (start `zn serve`, or pass --local MODEL_DIR)\n", .{port});
        try out.flush();
        return 4;
    };
    var r: rec.Record = .{ .suite = o.suite, .harness = @import("build_info").commit };
    r.time = std.Io.Timestamp.now(io, .real).toSeconds();
    r.build = try std.fmt.allocPrint(a, "{s} {s}", .{ @tagName(builtin.mode), builtin.cpu.model.name });
    r.host = env.line(a, io, "/proc/sys/kernel/hostname");
    r.cpu = env.cpuName(a, io);
    r.env = env.zincEnv(a);
    r.commit = ev.str(client.field(props, "commit"));
    r.model = ev.str(client.field(props, "model_path"));
    if (client.field(props, "default_generation_settings")) |d| if (client.field(d, "n_ctx")) |n| if (n == .integer) {
        r.n_ctx = @intCast(n.integer);
    };
    try out.print("zn eval --suite {s}: server {s} on port {d}, model {s}, n_ctx {d}\n", .{ o.suite, r.commit, port, r.model, r.n_ctx });
    try out.flush();
    try ev.waitWarm(io, a, &c, out);

    const t0 = std.Io.Timestamp.now(io, .awake);
    var x: bench.Ctx(client.Client) = .{ .io = io, .a = a, .c = &c, .m = m, .dir = dir, .o = o.b, .out = out, .n_ctx = r.n_ctx };
    r.cats = try x.every();
    r.secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
    r.data = try std.fmt.allocPrint(a, "manifest {x:0>16} v{d}", .{ m.hash, scorer_version });
    r.config = try std.fmt.allocPrint(a, "think{d}{s} m{d} c{d} l{d} t{d} limit{d} only[{s}] ruler{any}", .{ @intFromBool(o.b.think_math), if (o.b.think_tools) "+tools" else "", o.b.math_tokens, o.b.code_tokens, o.b.lcb_tokens, o.b.tool_tokens, o.b.limit, o.b.only, o.b.ruler_lengths });
    r.key = try std.fmt.allocPrint(a, "{s}|{s}|{s}|{s}", .{ r.suite, std.fs.path.basename(r.model), r.config, r.data });
    const stamp = try std.fmt.allocPrint(a, "{d}-{s}", .{ r.time, o.suite });
    r.trace = try std.fmt.allocPrint(a, "{s}/trace/{s}.jsonl", .{ dir, stamp });
    var why: std.ArrayList([]const u8) = .empty;
    for (r.cats) |k| {
        if (k.errors > 0) try why.append(a, try std.fmt.allocPrint(a, "{s}: {d} items failed to run", .{ k.name, k.errors }));
        if (k.skipped.len > 0) try why.append(a, try std.fmt.allocPrint(a, "{s} skipped: {s}", .{ k.name, k.skipped }));
    }
    r.invalid = why.items;
    r.valid = why.items.len == 0;

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, try std.fmt.allocPrint(a, "{s}/trace", .{dir}));
    try cwd.writeFile(io, .{ .sub_path = r.trace, .data = x.trace.items });
    const body = try rec.line(a, r);
    const results = try std.fmt.allocPrint(a, "{s}/results/{s}.json", .{ dir, stamp });
    try cwd.createDirPath(io, std.fs.path.dirname(results).?);
    try cwd.writeFile(io, .{ .sub_path = results, .data = body });
    if (o.json) |p| try cwd.writeFile(io, .{ .sub_path = p, .data = body });
    if (o.save_baseline) |p| if (r.valid) try cwd.writeFile(io, .{ .sub_path = p, .data = body }) else try out.print("gate: an invalid run is not saved as the baseline\n", .{});
    try rec.append(io, a, try std.fmt.allocPrint(a, "{s}/bench-history.jsonl", .{dir}), r);

    try rec.summary(r, out);
    var res: gate.Outcome = .ok;
    if (o.baseline) |p| {
        if (cwd.readFileAlloc(io, p, a, .limited(64 << 20))) |b| {
            const base = try std.json.parseFromSliceLeaky(rec.Record, a, b, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
            res = try gate.compare(a, r, base, out);
        } else |_| try out.print("gate: no baseline at {s} (--save-baseline FILE writes one)\n", .{p});
    }
    try out.print("results in {s}, replies in {s}\n", .{ results, r.trace });
    try gate.line(r, out);
    try out.flush();
    return if (!r.valid or res == .incomparable) 2 else if (res == .regressed) 3 else 0;
}

test "eval bench: options" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const q = parse(a, &.{ "--suite", "quick", "--only", "gsm8k" }).?;
    try std.testing.expect(q.b.quick and !q.b.think_math);
    try std.testing.expectEqualStrings("gsm8k", q.b.only);
    const f = parse(a, &.{ "--suite", "full", "--no-think", "--ruler", "4096,16384", "--baseline", "b.json" }).?;
    try std.testing.expect(!f.b.quick and !f.b.think_math);
    try std.testing.expectEqualSlices(usize, &.{ 4096, 16384 }, f.b.ruler_lengths);
    try std.testing.expectEqualStrings("b.json", f.baseline.?);
    try std.testing.expectEqual(@as(usize, 2), parse(a, &.{ "--suite", "dry" }).?.b.limit);
    const tt = parse(a, &.{ "--suite", "quick", "--only", "bfcl", "--think-tools" }).?;
    try std.testing.expect(tt.b.think_tools and !q.b.think_tools);
    try std.testing.expectEqual(@as(usize, 16384), tt.b.tool_tokens);
    try std.testing.expect(parse(a, &.{ "--suite", "huge" }) == null);
    try std.testing.expect(parse(a, &.{"--port"}) == null);
}

test "eval --suite: an unknown flag names the flag, shows usage, exits nonzero" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const code = try run(std.testing.io, std.testing.allocator, &.{ "--suite", "dry", "--bogus" }, &out.writer);
    try std.testing.expectEqual(@as(u8, 1), code);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "zn eval: unknown flag '--bogus'\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn eval --suite ") != null);
}
