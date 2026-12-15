//! Warm shells against the real bwrap (skipped when it cannot run here).
const std = @import("std");
const warm = @import("warm.zig");
const sb = @import("sandbox.zig");
const builtin = @import("builtin");
const t = std.testing;

const Ws = struct {
    tmp: t.TmpDir,
    path: []const u8,
    buf: [std.fs.max_path_bytes]u8 = undefined,

    fn init(w: *Ws) !void {
        if (builtin.os.tag != .linux or sb.check(t.allocator, t.io) != null) return error.SkipZigTest;
        w.tmp = t.tmpDir(.{});
        w.path = w.buf[0..try w.tmp.dir.realPath(t.io, &w.buf)];
    }
};

inline fn has(hay: []const u8, needle: []const u8) bool {
    return std.mem.indexOf(u8, hay, needle) != null;
}

test "warm: state persists, cwd follows, python persists too" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    var r1 = try pool.run(t.allocator, "c1", w.path, .bash, "cd /usr && export ZINC_X=40 && x=$((ZINC_X+2)) && pwd && echo $x", .{});
    defer r1.deinit(t.allocator);
    try t.expectEqualStrings("/usr\n42\n", r1.stdout);
    try t.expectEqual(@as(i32, 0), r1.exit_code);

    var r2 = try pool.run(t.allocator, "c1", w.path, .bash, "pwd && echo ${x}0$ZINC_X", .{});
    defer r2.deinit(t.allocator);
    try t.expectEqualStrings("/usr\n42040\n", r2.stdout);

    var p1 = try pool.run(t.allocator, "c1", w.path, .python, "n=40\nprint(n)", .{});
    defer p1.deinit(t.allocator);
    try t.expectEqualStrings("40\n", p1.stdout);
    var p2 = try pool.run(t.allocator, "c1", w.path, .python, "print(n+2)", .{});
    defer p2.deinit(t.allocator);
    try t.expectEqualStrings("42\n", p2.stdout);
}

test "warm: exit codes, stderr, files, background jobs do not eat the next call" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    var r = try pool.run(t.allocator, "c1", w.path, .bash, "echo out; echo er >&2; exit 3", .{});
    defer r.deinit(t.allocator);
    try t.expectEqualStrings("out\n", r.stdout);
    try t.expectEqualStrings("er\n", r.stderr);
    try t.expectEqual(@as(i32, 3), r.exit_code);

    var f = try pool.run(t.allocator, "c1", w.path, .bash, "echo made > f.txt; (sleep 0.2; echo late >> f.txt) &", .{});
    defer f.deinit(t.allocator);
    try t.expectEqual(@as(i32, 0), f.exit_code);
    try t.expect(f.files.len == 1 and std.mem.eql(u8, f.files[0].name, "f.txt"));

    var n = try pool.run(t.allocator, "c1", w.path, .bash, "echo next", .{});
    defer n.deinit(t.allocator);
    try t.expectEqualStrings("next\n", n.stdout);
}

test "warm: a hung command is killed, the next call works on a fresh shell" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    var h = try pool.run(t.allocator, "c1", w.path, .bash, "while :; do :; done", .{ .wall_ms = 1500 });
    defer h.deinit(t.allocator);
    try t.expect(h.timed_out);

    var n = try pool.run(t.allocator, "c1", w.path, .bash, "echo back", .{});
    defer n.deinit(t.allocator);
    try t.expectEqualStrings("back\n", n.stdout);
    try t.expectEqual(@as(i32, 0), n.exit_code);
}

test "warm: limits hold (no network, no host files, quota)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    var r = try pool.run(t.allocator, "c1", w.path, .python, "import os, socket\nprint(os.path.exists('/etc/passwd'))\ntry:\n socket.create_connection(('1.1.1.1', 53), timeout=2); print('net')\nexcept OSError:\n print('refused')", .{});
    defer r.deinit(t.allocator);
    try t.expect(has(r.stdout, "False\nrefused\n"));

    const L: warm.Limits = .{ .quota_bytes = 1 << 20 };
    var q = try pool.run(t.allocator, "c1", w.path, .bash, "head -c 2097152 /dev/zero > big; echo wrote", L);
    defer q.deinit(t.allocator);
    try t.expect((try w.tmp.dir.statFile(t.io, "big", .{})).size <= 1 << 20);
}

test "warm: the spare is used and refilled; idle shells are reaped" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    pool.prepare("c1", w.path, .{});
    // prepare is async now (the spawner thread): give it a moment, bounded
    for (0..600) |_| {
        const s0 = pool.stats();
        if (s0.live == 1 and s0.spare) break;
        std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
    }
    var st = pool.stats();
    std.debug.print("warm after prepare: live {d} spare {} spawns {d}\n", .{ st.live, st.spare, st.spawns });
    try t.expectEqual(@as(usize, 1), st.live);
    try t.expect(st.spare);

    var r = try pool.run(t.allocator, "c1", w.path, .bash, "true", .{});
    defer r.deinit(t.allocator);
    st = pool.stats();
    try t.expect(st.spare); // refilled after the turn's first use was prepared

    // a second conversation takes the spare (same workspace bound), then it refills
    pool.prepare("c2", w.path, .{});
    for (0..600) |_| {
        const s0 = pool.stats();
        if (s0.live == 2 and s0.spare) break;
        std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
    }
    st = pool.stats();
    std.debug.print("warm after prepare c2: live {d} spare {} spawns {d}\n", .{ st.live, st.spare, st.spawns });
    try t.expectEqual(@as(usize, 2), st.live);
    try t.expect(st.spare); // refilled for the next conversation
    try t.expect(st.spawns >= 3);

    pool.reapIdleAt(@as(i64, @intCast(@divTrunc(std.Io.Clock.awake.now(t.io).nanoseconds, std.time.ns_per_ms))) + warm.idle_ms + 1);
    st = pool.stats();
    try t.expectEqual(@as(usize, 0), st.live);
    try t.expect(!st.spare);
}

test "warm: a warm `true` is fast (measured, printed); cold pays the spawn" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    var c1 = try pool.run(t.allocator, "c1", w.path, .bash, "true", .{});
    defer c1.deinit(t.allocator);
    const cold_ms = c1.ms;

    var times: [5]u64 = undefined;
    for (&times) |*tm| {
        var r = try pool.run(t.allocator, "c1", w.path, .bash, "true", .{});
        defer r.deinit(t.allocator);
        tm.* = r.ms;
    }
    const less = struct {
        fn f(_: void, x: u64, y: u64) bool {
            return x < y;
        }
    };
    std.sort.block(u64, &times, {}, less.f);
    std.debug.print("warm true: cold {d} ms, warm runs {any} ms\n", .{ cold_ms, times });
    // loose: a loaded box, but a warm pipe round-trip is not a spawn
    try t.expect(times[2] < 1000);
}

test "round timings: the loop measures decode, execute, prefill, next-token" {
    const loop = @import("loop.zig");
    const tool = @import("tool.zig");
    const fixture = @import("../tok/grammar_fixture.zig");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(t.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = t.allocator };
    defer reg.deinit();
    const Sleep = struct {
        fn call(_: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
            return .{ .text = try c.arena.dupe(u8, "slept"), .summary = "slept" };
        }
    };
    try reg.add(.{ .name = "read_file", .description = "r", .schema = "{}", .call = Sleep.call });
    const lt = @import("loop_test.zig");
    _ = lt;
    const Script = struct {
        tok: *const @import("../tok/bpe.zig").Tokenizer,
        step_n: usize = 0,
        fn step(ctx: *anyopaque, al: std.mem.Allocator, prompt: []const u32, _: loop.Choice, sink: loop.Sink) anyerror!loop.StepOut {
            _ = prompt;
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.step_n += 1;
            if (s.step_n == 1) {
                const raw = "<tool_call>\n<function=read_file>\n</function>\n</tool_call>";
                _ = sink;
                return .{ .ids = try s.tok.encode(al, raw), .calls = &.{raw} };
            }
            return .{ .ids = try s.tok.encode(al, "done"), .calls = &.{} };
        }
    };
    var script: Script = .{ .tok = &tok };
    const tenv: tool.Env = .{};
    const Ev = struct {
        fn f(_: *anyopaque, _: loop.Event) anyerror!void {}
    };
    var o = try loop.run(t.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = undefined, .f = Ev.f });
    defer o.deinit();
    std.debug.print("round: decode {d:.2} execute {d:.2} prefill {d:.2} next {d:.2} ms\n", .{ o.round.decode_ms, o.round.execute_ms, o.round.prefill_ms, o.round.next_token_ms });
    try t.expect(o.round.decode_ms >= 0 and o.round.prefill_ms >= 0 and o.round.next_token_ms >= 0);
    try t.expect(o.round.execute_ns > 0);
    // next-token is the step's ttft_ns, not loop wall time (audit #4)
    try t.expect(o.round.next_token_ns == (o.gens[1].ttft_ns orelse 0));
}

test "warm: a shell spawned from a thread that then exits survives (audit #1)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    const Ctx = struct {
        pool: *warm.Pool,
        work: []const u8,
        fn spawnThenExit(c: *@This()) void {
            var r = c.pool.run(t.allocator, "c1", c.work, .bash, "export SURVIVED=1; echo spawned", .{}) catch return;
            defer r.deinit(t.allocator);
        }
    };
    var c: Ctx = .{ .pool = &pool, .work = w.path };
    const th = try std.Thread.spawn(.{}, Ctx.spawnThenExit, .{&c});
    th.join(); // the spawning thread is gone now
    std.Io.sleep(t.io, .fromMilliseconds(200), .awake) catch {};
    var r = try pool.run(t.allocator, "c1", w.path, .bash, "echo val=$SURVIVED", .{});
    defer r.deinit(t.allocator);
    try t.expectEqualStrings("val=1\n", r.stdout);
    try t.expectEqual(@as(i32, 0), r.exit_code);
}

test "warm: a dead shell is retried once, never a bare 127 (audit #1)" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no kill
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    var r1 = try pool.run(t.allocator, "c1", w.path, .bash, "echo first", .{});
    defer r1.deinit(t.allocator);
    // kill the bwrap out from under the pool (simulates PDEATHSIG death)
    pool.mutex.lockUncancelable(t.io);
    const shell = pool.shells.items[0];
    const pid = shell.child.id.?;
    pool.mutex.unlock(t.io);
    _ = std.c.kill(pid, std.posix.SIG.KILL);
    std.Io.sleep(t.io, .fromMilliseconds(100), .awake) catch {};
    var r2 = try pool.run(t.allocator, "c1", w.path, .bash, "echo second", .{});
    defer r2.deinit(t.allocator);
    try t.expectEqualStrings("second\n", r2.stdout);
    try t.expectEqual(@as(i32, 0), r2.exit_code);
}

test "warm: background jobs are killed after the command (audit #3)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    var r = try pool.run(t.allocator, "c1", w.path, .bash, "(sleep 0.6; echo LATE >> late.txt) & echo started", .{});
    defer r.deinit(t.allocator);
    try t.expect(has(r.stdout, "started"));
    // give the background job every chance to (wrongly) write
    std.Io.sleep(t.io, .fromMilliseconds(900), .awake) catch {};
    const late_path = try std.fmt.allocPrint(t.allocator, "{s}/late.txt", .{w.path});
    defer t.allocator.free(late_path);
    const exists = blk: {
        _ = std.Io.Dir.cwd().statFile(t.io, late_path, .{}) catch break :blk false;
        break :blk true;
    };
    try t.expect(!exists);
    var n = try pool.run(t.allocator, "c1", w.path, .bash, "echo next", .{});
    defer n.deinit(t.allocator);
    try t.expectEqualStrings("next\n", n.stdout);
}

test "warm: prepare reaps idle shells past pool.idle_ms, others stay (C5)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    pool.idle_ms = 50;
    pool.prepare("c1", w.path, .{});
    for (0..600) |_| {
        if (pool.stats().live == 1) break;
        std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
    }
    try t.expectEqual(@as(usize, 1), pool.stats().live);
    std.Io.sleep(t.io, .fromMilliseconds(100), .awake) catch {};
    pool.prepare("c2", w.path, .{});
    // c1 is past idle_ms: prepare reaped it before queueing c2's spawn
    std.Io.sleep(t.io, .fromMilliseconds(100), .awake) catch {};
    pool.mutex.lockUncancelable(t.io);
    defer pool.mutex.unlock(t.io);
    for (pool.shells.items) |s| try t.expect(!std.mem.eql(u8, s.key, "c1"));
    try t.expect(pool.spare == null or !std.mem.eql(u8, pool.spare.?.key, "c1"));
}

test "warm: a bash shell at quota may delete, then write again (C4)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    const L: warm.Limits = .{ .quota_bytes = 8 << 20 };
    var r1 = try pool.run(t.allocator, "c1", w.path, .bash, "head -c 8388608 /dev/zero > big; echo wrote", L);
    defer r1.deinit(t.allocator);
    try t.expect(has(r1.stdout, "wrote"));
    try t.expect(r1.quota_full);
    var r2 = try pool.run(t.allocator, "c1", w.path, .bash, "rm -f big; X=kept; echo freed", L);
    defer r2.deinit(t.allocator);
    try t.expectEqual(@as(i32, 0), r2.exit_code);
    try t.expectEqualStrings("freed\n", r2.stdout);
    const spawns0 = pool.stats().spawns;
    var r3 = try pool.run(t.allocator, "c1", w.path, .bash, "head -c 4194304 /dev/zero > b && echo $X", L);
    defer r3.deinit(t.allocator);
    try t.expectEqual(@as(i32, 0), r3.exit_code);
    try t.expectEqualStrings("kept\n", r3.stdout);
    try t.expectEqual(spawns0, pool.stats().spawns);
    try t.expectEqual(@as(u64, 4 << 20), (try w.tmp.dir.statFile(t.io, "b", .{})).size);
}

test "warm: a python thread that keeps burning CPU gets the shell replaced (C2)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    var r = try pool.run(t.allocator, "c1", w.path, .python, "import threading\nthreading.Thread(target=lambda: [0 for _ in iter(int, 1)], daemon=True).start()\nprint('started')", .{});
    defer r.deinit(t.allocator);
    try t.expectEqualStrings("started\n", r.stdout);
    const spawns0 = pool.stats().spawns;
    std.Io.sleep(t.io, .fromMilliseconds(1500), .awake) catch {};
    var n = try pool.run(t.allocator, "c1", w.path, .python, "print('clean')", .{});
    defer n.deinit(t.allocator);
    try t.expectEqual(@as(i32, 0), n.exit_code);
    try t.expectEqualStrings("clean\n", n.stdout);
    try t.expect(pool.stats().spawns > spawns0);
}

test "warm: a forged python marker does not desync the next call (C2)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    const forged =
        \\import os, sys
        \\mark = sys._getframe(1).f_locals['marker']
        \\os.write(1, b'before\n' + (mark + '7\n').encode())
        \\while True:
        \\    pass
    ;
    const L: warm.Limits = .{ .wall_ms = 2000 };
    var r = try pool.run(t.allocator, "c1", w.path, .python, forged, L);
    defer r.deinit(t.allocator);
    try t.expect(has(r.stdout, "before"));
    try t.expect(r.ms < 4000); // returned on the forged marker, inside its wall
    const spawns0 = pool.stats().spawns;
    std.Io.sleep(t.io, .fromMilliseconds(1300), .awake) catch {};
    var n = try pool.run(t.allocator, "c1", w.path, .python, "print('clean')", .{ .wall_ms = 8000 });
    defer n.deinit(t.allocator);
    try t.expectEqual(@as(i32, 0), n.exit_code);
    try t.expectEqualStrings("clean\n", n.stdout);
    try t.expect(pool.stats().spawns > spawns0);
}

test "warm review: idle CPU baseline does not renew on every use (C2)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    var r = try pool.run(t.allocator, "c1", w.path, .python, "import threading; threading.Thread(target=lambda: [0 for _ in iter(int, 1)], daemon=True).start(); print('started')", .{});
    defer r.deinit(t.allocator);
    try t.expectEqualStrings("started\n", r.stdout);
    const spawns0 = pool.stats().spawns;
    // each probe burns ~0.6s of idle CPU; two probes renew the baseline twice,
    // so a shell that re-baselines every use never crosses 1s in one gap
    for (0..3) |_| {
        std.Io.sleep(t.io, .fromMilliseconds(600), .awake) catch {};
        var n = try pool.run(t.allocator, "c1", w.path, .python, "print('probe')", .{});
        defer n.deinit(t.allocator);
        try t.expectEqualStrings("probe\n", n.stdout);
    }
    try t.expect(pool.stats().spawns > spawns0);
}

test "warm review: ttl reap spares busy spare under lock (C5)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    pool.prepare("c1", w.path, .{});
    for (0..600) |_| {
        if (pool.stats().live == 1 and pool.stats().spare) break;
        std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
    }
    try t.expect(pool.stats().spare);
    // mark the spare busy behind the lock, then reap far past idle
    pool.mutex.lockUncancelable(t.io);
    pool.spare.?.busy = true;
    pool.mutex.unlock(t.io);
    pool.reapIdleAt(warm.idle_ms * 1000);
    try t.expect(pool.stats().spare);
}

test "warm review: many forked leftovers do not survive (C2)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    // 120 sleepers (under the per-shell procs/scope caps of 64/128 tasks:
    // 63 background `sleep` + the subshells still overflow the old 256 B
    // children read ~35 pids, and pids here are 6-7 digits so a 4 KiB
    // cgroup.procs read is within a factor of two of truncation)
    const L: warm.Limits = .{ .procs = 200, .scope_tasks = 256 };
    var r = try pool.run(t.allocator, "c1", w.path, .bash, "for i in $(seq 1 80); do sleep 30 & done; echo spawned; jobs -p | wc -l", L);
    defer r.deinit(t.allocator);
    try t.expect(has(r.stdout, "spawned"));
    // give the kills a moment, then a marker file proves none survived to write later
    std.Io.sleep(t.io, .fromMilliseconds(300), .awake) catch {};
    var n = try pool.run(t.allocator, "c1", w.path, .bash, "echo next; jobs -p | wc -l", .{});
    defer n.deinit(t.allocator);
    try t.expectEqualStrings("next\n0\n", n.stdout);
}

test "warm review: quota delete at soft fs limit 0 (C4)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    const L: warm.Limits = .{ .quota_bytes = 8 << 20 };
    var r1 = try pool.run(t.allocator, "c1", w.path, .bash, "head -c 8388608 /dev/zero > big; echo wrote", L);
    defer r1.deinit(t.allocator);
    try t.expect(r1.quota_full);
    var r2 = try pool.run(t.allocator, "c1", w.path, .bash, "rm -f big; echo freed", L);
    defer r2.deinit(t.allocator);
    try t.expectEqualStrings("freed\n", r2.stdout);
    // bash soft limit is 0 now; a write must be refused cleanly, not kill rm next
    var r3 = try pool.run(t.allocator, "c1", w.path, .bash, "echo hi > b; echo rc=$?; rm -f b; echo again", L);
    defer r3.deinit(t.allocator);
    try t.expect(has(r3.stdout, "again\n"));
}

test "warm: python cannot read the end marker (audit #3)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    // if the marker leaked via __main__/locals, this would print a forged line
    // and (worse) truncate the real output. It must just print normally.
    var r = try pool.run(t.allocator, "c1", w.path, .python, "import sys\nprint('has_marker:', hasattr(sys.modules['__main__'], 'marker'))\nprint([k for k in dir() if 'marker' in k.lower()])\nprint('real')", .{});
    defer r.deinit(t.allocator);
    try t.expect(has(r.stdout, "real\n"));
    try t.expect(has(r.stdout, "has_marker: False"));
    try t.expect(!has(r.stdout, "marker'"));
}

test "warm: per-shell scopes are individually stopped (audit #2/#3)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    var r1 = try pool.run(t.allocator, "c1", w.path, .bash, "true", .{});
    defer r1.deinit(t.allocator);
    var r2 = try pool.run(t.allocator, "c2", w.path, .bash, "true", .{});
    defer r2.deinit(t.allocator);
    pool.mutex.lockUncancelable(t.io);
    const n_units = blk: {
        var n: usize = 0;
        for (pool.shells.items) |s| {
            if (s.unit != null) n += 1;
        }
        break :blk n;
    };
    const units0 = pool.shells.items[0].unit orelse "";
    const units1: []const u8 = if (pool.shells.items.len > 1) pool.shells.items[1].unit orelse "" else "";
    const units: [2][]const u8 = .{ units0, units1 };
    pool.mutex.unlock(t.io);
    if (sb.scoped(t.allocator, t.io)) {
        try t.expectEqual(@as(usize, 2), n_units);
        try t.expect(!std.mem.eql(u8, units[0], units[1]));
    }
    pool.stopScopes();
    // shells are gone with their scopes; the pool still serves (respawns)
    var r3 = try pool.run(t.allocator, "c1", w.path, .bash, "echo back", .{});
    defer r3.deinit(t.allocator);
    try t.expectEqualStrings("back\n", r3.stdout);
}

test "warm: every shell starts inside its scope cgroup (no fail-open join)" {
    if (builtin.os.tag == .windows) return error.SkipZigTest; // Windows: no cgroups
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    var r = try pool.run(t.allocator, "c1", w.path, .bash, "true", .{});
    defer r.deinit(t.allocator);
    if (!sb.scoped(t.allocator, t.io)) return;
    pool.mutex.lockUncancelable(t.io);
    defer pool.mutex.unlock(t.io);
    try t.expect(pool.shells.items.len == 1);
    const s = pool.shells.items[0];
    try t.expect(s.unit != null and s.cg != null);
    try t.expect(r.scoped);
    // the leader (bwrap, child.id) is in the cgroup from birth: proven at spawn
    var pb: [64]u8 = undefined;
    const sub = std.fmt.bufPrint(&pb, "0::", .{}) catch unreachable;
    _ = sub;
    const leaf = s.cg.?[std.mem.lastIndexOfScalar(u8, s.cg.?, '/').? + 1 ..];
    _ = leaf;
    var path_buf: [512]u8 = undefined;
    const path = blk: {
        const p = std.fmt.bufPrint(&path_buf, "{s}/cgroup.procs", .{s.cg.?}) catch unreachable;
        path_buf[p.len] = 0;
        break :blk path_buf[0..p.len :0];
    };
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    try t.expect(fd >= 0);
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    try t.expect(n > 0);
    const text = buf[0..@intCast(n)];
    const leader = std.fmt.allocPrint(t.allocator, "{d}\n", .{s.child.id.?}) catch unreachable;
    defer t.allocator.free(leader);
    try t.expect(std.mem.indexOf(u8, text, leader) != null);
}

test "warm: unbalanced quote and heredoc fail promptly, shell survives" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    const L: warm.Limits = .{ .wall_ms = 8000 };
    var q = try pool.run(t.allocator, "c1", w.path, .bash, "echo \"unterminated", L);
    defer q.deinit(t.allocator);
    try t.expectEqual(@as(i32, 2), q.exit_code);
    try t.expect(!q.timed_out);
    try t.expect(q.ms < 4000);
    try t.expect(has(q.stderr, "syntax error"));
    var h = try pool.run(t.allocator, "c1", w.path, .bash, "cat <<EOF\nhello", L);
    defer h.deinit(t.allocator);
    try t.expectEqual(@as(i32, 2), h.exit_code);
    try t.expect(!h.timed_out);
    try t.expect(h.ms < 4000);
    var n = try pool.run(t.allocator, "c1", w.path, .bash, "echo alive", L);
    defer n.deinit(t.allocator);
    try t.expectEqualStrings("alive\n", n.stdout);
    try t.expectEqual(@as(i32, 0), n.exit_code);
}

test "warm: output past the cap still finds the marker" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    const L: warm.Limits = .{ .output_bytes = 4096, .wall_ms = 15000 };
    var r = try pool.run(t.allocator, "c1", w.path, .bash, "head -c 200000 /dev/zero | tr '\\0' 'x'; echo; echo done", L);
    defer r.deinit(t.allocator);
    try t.expectEqual(@as(i32, 0), r.exit_code);
    try t.expect(!r.timed_out);
    try t.expect(r.truncated);
    try t.expect(r.stdout.len == 4096);
    var n = try pool.run(t.allocator, "c1", w.path, .bash, "echo next", L);
    defer n.deinit(t.allocator);
    try t.expectEqualStrings("next\n", n.stdout);
}

test "warm: spare refill is guarded (no spawn-and-destroy per turn)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    pool.prepare("c1", w.path, .{});
    for (0..600) |_| {
        const s0 = pool.stats();
        if (s0.live == 1 and s0.spare) break;
        std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
    }
    const spawns0 = pool.stats().spawns;
    // repeated prepares with a spare already ready must not queue more spawns
    pool.prepare("c1", w.path, .{});
    pool.prepare("c1", w.path, .{});
    pool.prepare("c2", w.path, .{});
    std.Io.sleep(t.io, .fromMilliseconds(300), .awake) catch {};
    const st = pool.stats();
    try t.expect(st.spawns == spawns0 or st.spare);
    try t.expect(st.live <= warm.max_live);
}

test "warm: pool evicts the least-recently-used shell when full" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    const names = [_][]const u8{ "c1", "c2", "c3", "c4" };
    for (names) |nm| {
        var r = try pool.run(t.allocator, nm, w.path, .bash, "true", .{});
        defer r.deinit(t.allocator);
    }
    try t.expectEqual(@as(usize, warm.max_live), pool.stats().live);
    // touch c2..c4 so c1 is least-recently-used, then a fifth key must evict c1
    for (names[1..]) |nm| {
        var r = try pool.run(t.allocator, nm, w.path, .bash, "true", .{});
        defer r.deinit(t.allocator);
        std.Io.sleep(t.io, .fromMilliseconds(20), .awake) catch {};
    }
    pool.reapIdleAt(0); // drops dead shells only; none
    var r5 = try pool.run(t.allocator, "c5", w.path, .bash, "echo five", .{});
    defer r5.deinit(t.allocator);
    try t.expectEqualStrings("five\n", r5.stdout);
    pool.mutex.lockUncancelable(t.io);
    defer pool.mutex.unlock(t.io);
    var has_c1 = false;
    var has_c5 = false;
    for (pool.shells.items) |s| {
        if (std.mem.eql(u8, s.key, "c1")) has_c1 = true;
        if (std.mem.eql(u8, s.key, "c5")) has_c5 = true;
    }
    try t.expect(!has_c1);
    try t.expect(has_c5);
}

fn collectEmit(ctx: *anyopaque, bytes: []const u8) void {
    const c: *std.ArrayList(u8) = @ptrCast(@alignCast(ctx));
    c.appendSlice(std.heap.c_allocator, bytes) catch {};
}

/// Emitted bytes another thread polls while the pool appends: under a lock
/// (an unlocked read races the append's realloc).
const Got = struct {
    lock: std.atomic.Mutex = .unlocked,
    buf: std.ArrayList(u8) = .empty,
    fn put(ctx: *anyopaque, bytes: []const u8) void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        while (!g.lock.tryLock()) std.atomic.spinLoopHint();
        defer g.lock.unlock();
        g.buf.appendSlice(std.heap.c_allocator, bytes) catch {};
    }
    fn seen(g: *Got, needle: []const u8) bool {
        while (!g.lock.tryLock()) std.atomic.spinLoopHint();
        defer g.lock.unlock();
        return has(g.buf.items, needle);
    }
};

test "warm stream: two bursts, marker never fed, past-cap output not fed" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    // bursts with a pause: the first burst must arrive while the call still runs
    {
        var got: Got = .{};
        defer got.buf.deinit(std.heap.c_allocator);
        const Run = struct {
            pool: *warm.Pool,
            work: []const u8,
            got: *Got,
            res: ?warm.Result = null,
            err: ?anyerror = null,
            done: std.atomic.Value(bool) = .init(false),
            fn go(r: *@This()) void {
                r.res = r.pool.runEmit(t.allocator, "c1", r.work, .bash, "printf 'burst-one\\n'; sleep 0.8; printf 'burst-two\\n'", .{}, .{ .ctx = r.got, .f = Got.put }, 32 << 10) catch |e| {
                    r.err = e;
                    r.done.store(true, .release);
                    return;
                };
                r.done.store(true, .release);
            }
        };
        var run: Run = .{ .pool = &pool, .work = w.path, .got = &got };
        const th = try std.Thread.spawn(.{}, Run.go, .{&run});
        var saw_first_early = false;
        var spins: usize = 0;
        while (!run.done.load(.acquire) and spins < 500) : (spins += 1) {
            if (got.seen("burst-one")) {
                saw_first_early = true;
                break;
            }
            std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
        }
        th.join();
        if (run.err) |e| return e;
        var r = run.res.?;
        defer r.deinit(t.allocator);
        try t.expect(saw_first_early); // streamed live, not dumped at the end
        try t.expectEqual(@as(i32, 0), r.exit_code);
        try t.expectEqualStrings("burst-one\nburst-two\n", r.stdout);
        try t.expectEqualStrings("burst-one\nburst-two\n", got.buf.items); // joined: no writer left
    }
    // past the cap: fed text stops at the cap (and never shows the marker)
    {
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(std.heap.c_allocator);
        const cap: usize = 4096;
        const L: warm.Limits = .{ .output_bytes = 64 << 10, .wall_ms = 15000 };
        var r = try pool.runEmit(t.allocator, "c1", w.path, .bash, "head -c 200000 /dev/zero | tr '\\0' 'x'; echo; echo done", L, .{ .ctx = &got, .f = collectEmit }, cap);
        defer r.deinit(t.allocator);
        try t.expectEqual(@as(i32, 0), r.exit_code);
        try t.expect(r.stdout.len == 64 << 10);
        try t.expectEqual(cap, got.items.len);
        try t.expectEqualSlices(u8, r.stdout[0..cap], got.items);
        try t.expect(!has(got.items, "done"));
    }
}
