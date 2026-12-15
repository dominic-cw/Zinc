//! `zn eval`: task-level quality (coding, tool calls, long-context recall, math) through
//! a running `zn serve`'s OpenAI API, or one it starts (--local). See src/eval.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const builtin = @import("builtin");
const config = @import("../config.zig");
const env = @import("perf_env.zig");
const running = @import("running.zig");
const client = @import("../eval/client.zig");
const data = @import("../eval/data.zig");
const rec = @import("../eval/record.zig");
const run_ = @import("../eval/run.zig");
const manifest = @import("../eval/manifest.zig");
const fetch = @import("../eval/fetch.zig");

const usage =
    \\usage: zn eval [--quick | --full] [--long] [--port 8080] [--key KEY]
    \\         [--local MODEL_DIR [--serve "ARGS"]] [--only coding,tasks,tools,recall,math]
    \\         [--coding N] [--tasks N] [--tools N] [--math N] [--recall 8192,32768] [--math-tokens N]
    \\         [--compaction N]   (N scripted sessions: is the conversation summary good? docs/28)
    \\         [--no-think] [--temp T] [--seed N] [--data DIR] [--history FILE] [--json FILE]
    \\         [--compare] [--no-save] [--dry]
    \\       zn eval fetch [--data DIR]   download the benchmark datasets (evals/manifest.json)
    \\       zn eval check [--data DIR]   score reference answers through the scorers (no model)
    \\       zn eval --suite quick|full|dry ...   the public benchmarks (`zn eval --suite x`: help)
    \\  Greedy, scored: coding (Python in bwrap, hidden tests), tasks (the small curated set:
    \\  math, code-with-a-test, multi-hop retrieval), tool calls (stubbed tools),
    \\  recall (generated haystacks), math (thinking on, exact answers). --quick: a subset
    \\  (~5-10 min on the real model); default full; --long adds a 128K haystack.
    \\  --local starts `zn serve --model DIR ARGS` on a free port and stops it after
    \\  (`zn stop` a running server first: two models rarely fit). Every reply goes to
    \\  ~/.zinc/evals/trace/TIME-MODE.jsonl, to check the scoring.
    \\  --dry: tiny counts and caps for the tiny model; history ~/.zinc/evals/dry.jsonl.
    \\  Appends to ~/.zinc/evals/history.jsonl; --compare: paired test against the last
    \\  run with the same key. Exit: 0 ok, 2 invalid, 3 regression, 4 no server.
    \\
;

const Mode = enum { quick, full, long, dry };

/// Bump when a prompt or scorer changes: runs before and after do not compare.
const scorer_version = 2;

const Opts = struct {
    mode: Mode = .full,
    port: u16 = 8080,
    key: ?[]const u8 = null,
    local: ?[]const u8 = null,
    serve: []const u8 = "",
    seed: u64 = 1,
    temp: f32 = 0,
    history: ?[]const u8 = null,
    json: ?[]const u8 = null,
    compare: bool = false,
    save: bool = true,
    run: run_.Opts = .{},
};

fn sizes(a: std.mem.Allocator, s: []const u8) ?[]const usize {
    var l: std.ArrayList(usize) = .empty;
    var it = std.mem.tokenizeScalar(u8, s, ',');
    while (it.next()) |x| l.append(a, std.fmt.parseInt(usize, x, 10) catch return null) catch return null;
    return l.items;
}

fn parse(a: std.mem.Allocator, args: []const []const u8) ?Opts {
    var o: Opts = .{};
    for (args) |x| {
        if (std.mem.eql(u8, x, "--quick")) o.mode = .quick else if (std.mem.eql(u8, x, "--long")) o.mode = .long else if (std.mem.eql(u8, x, "--dry")) o.mode = .dry;
    }
    o.run = switch (o.mode) {
        .quick => .{ .coding = 16, .tools = 10, .math = 12, .recall = &.{8192}, .singles = 8, .hops = 4, .math_tokens = 4096 },
        .full => .{},
        .long => .{ .recall = &.{ 8192, 32768, 131072 } },
        .dry => .{ .coding = 3, .tasks = 3, .tools = 3, .math = 3, .recall = &.{1024}, .singles = 2, .hops = 1, .code_tokens = 48, .tool_tokens = 24, .math_tokens = 48 },
    };
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const x = args[i];
        if (std.mem.eql(u8, x, "--quick") or std.mem.eql(u8, x, "--full") or std.mem.eql(u8, x, "--long") or std.mem.eql(u8, x, "--dry")) continue;
        if (std.mem.eql(u8, x, "--compare")) o.compare = true else if (std.mem.eql(u8, x, "--no-save")) o.save = false else if (std.mem.eql(u8, x, "--no-think")) o.run.think_math = false else {
            if (i + 1 >= args.len) return null;
            i += 1;
            const v = args[i];
            const n = std.fmt.parseInt(usize, v, 10) catch std.math.maxInt(usize);
            if (std.mem.eql(u8, x, "--temp")) {
                o.temp = std.fmt.parseFloat(f32, v) catch return null;
            } else if (std.mem.eql(u8, x, "--key")) o.key = v else if (std.mem.eql(u8, x, "--local")) o.local = v else if (std.mem.eql(u8, x, "--serve")) o.serve = v else if (std.mem.eql(u8, x, "--data")) o.run.data = v else if (std.mem.eql(u8, x, "--history")) o.history = v else if (std.mem.eql(u8, x, "--json")) o.json = v else if (std.mem.eql(u8, x, "--only")) o.run.only = v else if (std.mem.eql(u8, x, "--recall")) {
                o.run.recall = sizes(a, v) orelse return null;
            } else if (n == std.math.maxInt(usize)) {
                return null;
            } else if (std.mem.eql(u8, x, "--port")) o.port = std.math.cast(u16, n) orelse return null else if (std.mem.eql(u8, x, "--seed")) o.seed = n else if (std.mem.eql(u8, x, "--coding")) o.run.coding = n else if (std.mem.eql(u8, x, "--tasks")) o.run.tasks = n else if (std.mem.eql(u8, x, "--tools")) o.run.tools = n else if (std.mem.eql(u8, x, "--math")) o.run.math = n else if (std.mem.eql(u8, x, "--compaction")) o.run.compaction = n else if (std.mem.eql(u8, x, "--math-tokens")) o.run.math_tokens = n else return null;
        }
    }
    return o;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    if (args.len > 0 and std.mem.eql(u8, args[0], "fetch")) return fetchCmd(io, a, args[1..], out);
    if (args.len > 0 and std.mem.eql(u8, args[0], "check")) return @import("eval_check.zig").run(io, a, args[1..], out);
    for (args) |x| if (std.mem.eql(u8, x, "--suite")) return @import("eval_bench.zig").run(io, a, args, out);
    const o = parse(a, args) orelse return @import("cli_io.zig").badFlagFromArgsKnown(out, "eval", args, usage, &.{ "--quick", "--full", "--long", "--dry", "--compare", "--no-save", "--no-think", "--temp", "--key", "--local", "--serve", "--data", "--history", "--json", "--only", "--recall", "--port", "--seed", "--coding", "--tools", "--math", "--compaction", "--math-tokens", "--suite", "--model" });
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const dir = try std.fmt.allocPrint(a, "{s}/{s}/evals", .{ home, config.dataDirName(io, home) });
    const hpath = o.history orelse try std.fmt.allocPrint(a, "{s}/{s}.jsonl", .{ dir, if (o.mode == .dry) "dry" else "history" });
    var ro = o.run;
    ro.data = findData(io, a, ro.data);

    var srv: ?Local = null;
    defer if (srv) |*s| s.stop(io);
    var port = o.port;
    if (o.local) |m| {
        srv = Local.start(io, a, m, o.serve, dir, out) catch |e| {
            try out.print("zn eval: could not start zn serve: {s} (log: {s}/serve.log)\n", .{ @errorName(e), dir });
            try out.flush();
            return 4;
        };
        port = srv.?.port;
    }
    var c: client.Client = .{ .port = port, .key = o.key, .seed = o.seed, .temperature = o.temp };
    const props = c.get(a, "/props") catch {
        try out.print("zn eval: no server answering on port {d} (start `zn serve`, or pass --local MODEL_DIR)\n", .{port});
        try out.flush();
        return 4;
    };

    var r: rec.Record = .{ .suite = @tagName(o.mode), .harness = @import("build_info").commit };
    r.time = std.Io.Timestamp.now(io, .real).toSeconds();
    r.build = try std.fmt.allocPrint(a, "{s} {s}", .{ @tagName(builtin.mode), builtin.cpu.model.name });
    r.host = env.line(a, io, "/proc/sys/kernel/hostname");
    r.cpu = env.cpuName(a, io);
    r.env = env.zincEnv(a);
    r.commit = str(client.field(props, "commit"));
    r.model = str(client.field(props, "model_path"));
    if (client.field(props, "grammar")) |g| r.grammar = g != .bool or g.bool;
    if (client.field(props, "default_generation_settings")) |d| if (client.field(d, "n_ctx")) |n| if (n == .integer) {
        r.n_ctx = @intCast(n.integer);
    };
    try out.print("zn eval ({s}): server {s} on port {d}, model {s}, n_ctx {d}, data {s}\n", .{ r.suite, r.commit, port, r.model, r.n_ctx, ro.data });
    try out.flush();
    try waitWarm(io, a, &c, out);

    const t0 = std.Io.Timestamp.now(io, .awake);
    var x: run_.Ctx = .{ .io = io, .a = a, .c = &c, .o = ro, .out = out, .n_ctx = r.n_ctx };
    r.cats = run_.every(&x) catch |e| {
        try out.print("zn eval: {s} (data in '{s}'?)\n", .{ @errorName(e), ro.data });
        try out.flush();
        return 4;
    };
    r.secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
    r.data = try std.fmt.allocPrint(a, "{x:0>16}", .{data.hash.final()});
    r.config = try std.fmt.allocPrint(a, "v{d} c{d} t{d} k{d} m{d}/{d} think{d} r{any} q{d}+{d} temp{d} seed{d} only[{s}]", .{ scorer_version, ro.coding, ro.tools, ro.tasks, ro.math, ro.math_tokens, @intFromBool(ro.think_math), ro.recall, ro.singles, ro.hops, o.temp, o.seed, ro.only });
    r.trace = try std.fmt.allocPrint(a, "{s}/trace/{d}-{s}.jsonl", .{ dir, r.time, r.suite });
    try std.Io.Dir.cwd().createDirPath(io, std.fs.path.dirname(r.trace).?);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = r.trace, .data = x.trace.items });
    r.key = try std.fmt.allocPrint(a, "{s}|{s}|{s}|g{d}|{s}|{s}", .{ r.suite, r.host, std.fs.path.basename(r.model), @intFromBool(r.grammar), r.config, r.data });
    var why: std.ArrayList([]const u8) = .empty;
    for (r.cats) |k| {
        if (k.errors > 0) try why.append(a, try std.fmt.allocPrint(a, "{s}: {d} items failed to run", .{ k.name, k.errors }));
        if (std.mem.eql(u8, k.name, "coding") and k.skipped.len > 0) try why.append(a, try std.fmt.allocPrint(a, "coding: {s}", .{k.skipped}));
        if (std.mem.eql(u8, k.name, "tasks") and k.skipped.len > 0) try why.append(a, try std.fmt.allocPrint(a, "tasks: {s}", .{k.skipped}));
    }
    r.invalid = why.items;
    r.valid = why.items.len == 0;

    try rec.summary(r, out);
    const prev = try rec.load(io, a, hpath, r.key);
    if (o.save) try rec.append(io, a, hpath, r);
    if (o.json) |p| try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = try rec.line(a, r) });
    var regressed = false;
    if (o.compare) regressed = try rec.compare(a, r, prev, out);
    if (o.save) try out.print("saved to {s}\n", .{hpath});
    try out.print("replies in {s}\n", .{r.trace});
    try out.flush();
    return if (!r.valid) 2 else if (regressed) 3 else 0;
}

pub fn evalsDir(io: std.Io, a: std.mem.Allocator) ![]const u8 {
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    return std.fmt.allocPrint(a, "{s}/{s}/evals", .{ home, config.dataDirName(io, home) });
}

/// `zn eval fetch`: the datasets into ~/.zinc/evals/data, checked; the KL texts after.
fn fetchCmd(io: std.Io, a: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    const src = findData(io, a, if (args.len == 2 and std.mem.eql(u8, args[0], "--data")) args[1] else "evals");
    const m = manifest.load(io, a, try std.fs.path.join(a, &.{ src, "manifest.json" })) catch |e| {
        try out.print("zn eval fetch: no manifest in {s}: {s}\n", .{ src, @errorName(e) });
        try out.flush();
        return 2;
    };
    const dir = try evalsDir(io, a);
    try out.print("zn eval fetch: {s}/manifest.json -> {s}/data\n", .{ src, dir });
    const ok = try fetch.all(io, a, m, dir, out);
    try out.writeAll(if (ok) "zn eval fetch: done\n" else "zn eval fetch: FAILED (see above)\n");
    try out.flush();
    return if (ok) 0 else 2;
}

pub fn str(v: ?std.json.Value) []const u8 {
    const x = v orelse return "";
    return if (x == .string) x.string else "";
}

/// DIR as given if it exists, else evals/ next to the binary's repo (zig-out/bin/zn).
pub fn findData(io: std.Io, a: std.mem.Allocator, d: []const u8) []const u8 {
    std.Io.Dir.cwd().access(io, d, .{}) catch {
        const exe = std.process.executablePathAlloc(io, a) catch return d;
        const p = std.fs.path.join(a, &.{ std.fs.path.dirname(exe) orelse ".", "..", "..", "evals" }) catch return d;
        std.Io.Dir.cwd().access(io, p, .{}) catch return d;
        return p;
    };
    return d;
}

/// While the experts load into RAM the server answers slowly: wait (up to 15 min).
pub fn waitWarm(io: std.Io, a: std.mem.Allocator, c: *client.Client, out: *std.Io.Writer) !void {
    var said = false;
    for (0..15 * 60) |_| {
        const h = c.get(a, "/health") catch return;
        if (!std.mem.eql(u8, str(client.field(h, "status")), "warming")) return;
        if (!said) try out.writeAll("zn eval: the server is warming (experts loading); waiting\n");
        try out.flush();
        said = true;
        try std.Io.sleep(io, .fromSeconds(1), .awake);
    }
}

/// The end of DIR/serve.log, when the server died.
fn tail(io: std.Io, a: std.mem.Allocator, dir: []const u8, out: *std.Io.Writer) !void {
    const log = std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/serve.log", .{dir}), a, .limited(16 << 20)) catch return;
    try out.print("zn serve exited:\n{s}\n", .{log[log.len -| 1500..]});
}

/// `zn serve` started for the run: a free port, its log in DIR/serve.log.
pub const Local = struct {
    child: std.process.Child,
    port: u16,

    pub fn start(io: std.Io, a: std.mem.Allocator, model: []const u8, extra: []const u8, dir: []const u8, out: *std.Io.Writer) !Local {
        const port = try freePort();
        var argv: std.ArrayList([]const u8) = .empty;
        try argv.appendSlice(a, &.{ try std.process.executablePathAlloc(io, a), "serve", "--model", model, "--port", try std.fmt.allocPrint(a, "{d}", .{port}) });
        var it = std.mem.tokenizeScalar(u8, extra, ' ');
        while (it.next()) |x| try argv.append(a, x);
        try std.Io.Dir.cwd().createDirPath(io, dir);
        const log = try std.Io.Dir.cwd().createFile(io, try std.fmt.allocPrint(a, "{s}/serve.log", .{dir}), .{});
        defer log.close(io);
        try out.print("zn eval: starting zn serve on port {d} (log {s}/serve.log)\n", .{ port, dir });
        try out.flush();
        // Windows: pc.c.environ is empty there, so no environ_map (the child
        // inherits ours); ZINC_PARENT_PID is unused (dieWithParent is Linux).
        var cenv: ?std.process.Environ.Map = if (builtin.os.tag == .windows) null else try @import("../sys/child.zig").environ(a); // it dies with us, even on a SIGKILL
        var s: Local = .{ .child = try std.process.spawn(io, .{ .argv = argv.items, .environ_map = if (cenv) |*e| e else null, .stdin = .ignore, .stdout = .{ .file = log }, .stderr = .{ .file = log } }), .port = port };
        // the real model takes minutes to load
        var i: usize = 0;
        while (running.probe(a, port) == null) : (i += 1) {
            if (i > 30 * 60 * 5) {
                s.stop(io);
                return error.ServerDidNotStart;
            }
            if (!running.alive(@import("../sys/win_proc.zig").pidOf(s.child.id.?))) {
                _ = s.child.wait(io) catch {};
                try tail(io, a, dir, out);
                return error.ServerExited;
            }
            try std.Io.sleep(io, .fromMilliseconds(200), .awake);
        }
        return s;
    }

    pub fn stop(s: *Local, io: std.Io) void {
        _ = libc.kill(s.child.id.?, .TERM);
        _ = s.child.wait(io) catch {};
    }
};

fn freePort() !u16 {
    const fd = libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
    defer _ = libc.close(fd);
    var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    if (libc.bind(fd, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) != 0) return error.BindFailed;
    var len: libc.socklen_t = @sizeOf(libc.sockaddr.in);
    _ = libc.getsockname(fd, @ptrCast(&addr), &len);
    return std.mem.bigToNative(u16, addr.port);
}

test "eval: options" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const q = parse(a, &.{ "--quick", "--port", "9000", "--math", "5", "--recall", "4096,8192" }).?;
    try std.testing.expectEqual(Mode.quick, q.mode);
    try std.testing.expectEqual(@as(usize, 16), q.run.coding);
    try std.testing.expectEqual(@as(usize, 5), q.run.math);
    try std.testing.expectEqual(@as(u16, 9000), q.port);
    try std.testing.expectEqualSlices(usize, &.{ 4096, 8192 }, q.run.recall);
    try std.testing.expectEqual(@as(usize, 3), parse(a, &.{"--long"}).?.run.recall.len);
    try std.testing.expect(parse(a, &.{ "--port", "x" }) == null);
    try std.testing.expect(parse(a, &.{"--bogus"}) == null);
    try std.testing.expectEqual(@as(f32, 0.6), parse(a, &.{ "--temp", "0.6" }).?.temp);
}

test "eval: an unknown flag names the flag, shows usage, exits nonzero" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const code = try run(std.testing.io, std.testing.allocator, &.{"--bogus"}, &out.writer);
    try std.testing.expectEqual(@as(u8, 1), code);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "zn eval: unknown flag '--bogus'\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn eval ") != null);
}
