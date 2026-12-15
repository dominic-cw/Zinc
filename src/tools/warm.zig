//! Warm run_code shells (docs/29): per conversation one persistent bash (and lazily one
//! python) inside a single bwrap, so cwd/env/vars survive between calls and a call costs
//! a pipe round-trip, not a fresh scope+bwrap+interpreter. Each command ends with a
//! random sentinel line carrying its exit code. One spare bash is kept ready (bound to a
//! workspace at launch, so prepare() during a turn's generation is what hides the spawn).
//! Every shell gets its own scope (`systemd-run --user --scope` with the one-shot limits:
//! bwrap is the scope leader, so the shell starts INSIDE the cgroup — no post-spawn join
//! can fail open. A shell whose scope cannot be proven fails to the one-shot run.)
//! Per-shell prlimit rlimits, seccomp, no network and a workspace bind. CPU is
//! charged per command from the cgroup's cpu.stat; leftover children are killed after each
//! command. A command that times out, blows its charge or kills its shell: the shell dies
//! whole (its namespace goes with bwrap) and is replaced. Shells idle 10 min, and shells
//! past the cap (4 live + 1 spare), are closed.
//!
//! bwrap's --die-with-parent fires when the spawning THREAD dies, and turns run on
//! detached connection threads, so every shell is spawned by one long-lived pool thread:
//! requesters queue a spawn there instead of holding the pool lock across it.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const builtin = @import("builtin");
const sb = @import("sandbox.zig");
const ws = @import("sandbox_files.zig");
const seccomp = @import("seccomp.zig");
const tool = @import("tool.zig");
const Emit = tool.Ctx.Emit;

pub const Limits = sb.Limits;
pub const Result = sb.Result;
pub const max_live = 4;
pub const idle_ms: i64 = 10 * 60 * 1000; // Pool.idle_ms default (kept for callers/tests)
pub const Stats = struct {
    live: usize = 0,
    spare: bool = false,
    spawns: u64 = 0,
    runs: u64 = 0,
    hits: u64 = 0, // runs a running shell served (no spawn inside the call)
};

const Kind = enum { bash, python };

const Shell = struct {
    key: []u8,
    work: []u8,
    kind: Kind,
    child: std.process.Child,
    /// Waste-pipe: prlimit pid (between bwrap and the interpreter), kept so leftover
    /// killing never mistakes the chain bwrap→prlimit→interpreter for leftovers.
    mid_pid: i32 = -1,
    inner_pid: i32 = -1,
    driver: ?[]u8 = null,
    /// This shell's own scope: unit name (for `systemctl stop`), cgroup path. The scope
    /// leader is bwrap itself (s.child).
    unit: ?[]u8 = null,
    cg: ?[]u8 = null,
    busy: bool = false,
    reaped: bool = false,
    last_used_ms: i64 = 0,
    /// CPU (cgroup usec, else inner-pid ticks) sampled at the end of a command
    /// that left the shell clean, paired with `idle_since_ms`: growth since then
    /// means something worked while idle (C2). Not refreshed by a use that
    /// found the shell already over budget, nor by a shell with no sample yet
    /// (spare / just-spawned): see execShell and idleCpuGrew.
    idle_cpu0: ?u64 = null,
    /// `nowMs` when `idle_cpu0` was sampled (end of last command, or last
    /// idle observation). Gap CPU is accumulated in `idle_cpu_accum` across
    /// uses, so probing a zombie every 0.6 s cannot renew it past 1 s.
    idle_since_ms: i64 = 0,
    /// Idle-gap CPU (usec) since the last conclusively clean gap (C2 review).
    idle_cpu_accum: u64 = 0,
};

/// One spawn queued on the pool's spawner thread. `key`/`work` are the pool's dupes;
/// ownership: a sync waiter frees the whole request after `done`, the spawner frees
/// everything for an async one.
const Mode = enum { sync_live, async_live, async_spare };
const SpawnReq = struct {
    mode: Mode,
    key: []u8,
    work: []u8,
    kind: Kind,
    limits: Limits,
    done: bool = false,
};

pub const Pool = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    shells: std.ArrayList(*Shell) = .empty,
    spare: ?*Shell = null,
    spare_queued: bool = false,
    spawns: u64 = 0,
    runs: u64 = 0,
    hits: u64 = 0,
    idle_ms: i64 = 10 * 60 * 1000,
    // the spawner thread (spawns every shell; see the header)
    spawn_thread: ?std.Thread = null,
    spawn_queue: std.ArrayList(*SpawnReq) = .empty,
    spawner_stop: bool = false,

    pub fn init(gpa: std.mem.Allocator, io: std.Io) Pool {
        return .{ .gpa = gpa, .io = io };
    }

    fn ensureSpawner(p: *Pool) bool {
        if (builtin.os.tag != .linux) return false;
        if (p.spawn_thread != null) return true;
        p.spawn_thread = std.Thread.spawn(.{}, spawnerMain, .{p}) catch return false;
        return true;
    }

    fn spawnerMain(p: *Pool) void {
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        while (true) {
            while (p.spawn_queue.items.len == 0 and !p.spawner_stop) {
                // timed wake every 60 s so idle shells close on time (C5);
                // reap only on a genuine timeout, not on a queue wake
                p.cond.waitTimeout(p.io, &p.mutex, .{ .duration = .{ .raw = std.Io.Duration.fromMilliseconds(60_000), .clock = .awake } }) catch |err| switch (err) {
                    error.Timeout => if (!p.spawner_stop) p.reapIdleLocked(p.nowMs()),
                    error.Canceled => {},
                };
            }
            if (p.spawn_queue.items.len == 0) break; // stop requested
            const req = p.spawn_queue.swapRemove(0);
            p.mutex.unlock(p.io);
            if (p.doSpawn(req)) |s| {
                p.mutex.lockUncancelable(p.io);
                if (req.mode == .async_spare) {
                    p.spare_queued = false;
                    if (p.spare == null) p.spare = s else destroyShell(p, s);
                } else p.shells.append(p.gpa, s) catch destroyShell(p, s);
                req.done = true;
                p.cond.broadcast(p.io);
            } else |_| {
                p.mutex.lockUncancelable(p.io);
                if (req.mode == .async_spare) p.spare_queued = false;
                req.done = true;
                p.cond.broadcast(p.io);
            }
            if (req.mode != .sync_live) freeSpawnReq(p, req);
        }
        // stop: fail anything still queued without spawning it
        for (p.spawn_queue.items) |req| {
            if (req.mode == .async_spare) p.spare_queued = false;
            req.done = true;
            if (req.mode != .sync_live) freeSpawnReq(p, req);
        }
        p.spawn_queue.clearRetainingCapacity();
        p.cond.broadcast(p.io);
    }

    fn freeSpawnReq(p: *Pool, req: *SpawnReq) void {
        p.gpa.free(req.key);
        p.gpa.free(req.work);
        p.gpa.destroy(req);
    }

    /// Queue a spawn on the spawner thread. Sync: waits for it (still queueing our own
    /// run_code). Async (the spare): returns at once.
    fn requestSpawn(p: *Pool, mode: Mode, key: []const u8, work: []const u8, kind: Kind, limits: Limits) ?*SpawnReq {
        if (!p.ensureSpawner()) return null;
        const req = p.gpa.create(SpawnReq) catch return null;
        req.* = .{ .mode = mode, .key = p.gpa.dupe(u8, key) catch {
            p.gpa.destroy(req);
            return null;
        }, .work = p.gpa.dupe(u8, work) catch {
            p.gpa.free(req.key);
            p.gpa.destroy(req);
            return null;
        }, .kind = kind, .limits = limits };
        p.spawn_queue.append(p.gpa, req) catch {
            freeSpawnReq(p, req);
            return null;
        };
        p.cond.signal(p.io);
        if (mode != .sync_live) return req;
        while (!req.done) p.cond.waitUncancelable(p.io, &p.mutex);
        return req;
    }

    pub fn deinit(p: *Pool) void {
        p.mutex.lockUncancelable(p.io);
        p.spawner_stop = true;
        p.cond.broadcast(p.io);
        p.mutex.unlock(p.io);
        if (p.spawn_thread) |t| t.join();
        p.spawn_thread = null;
        p.mutex.lockUncancelable(p.io);
        for (p.shells.items) |s| destroyShell(p, s);
        p.shells.deinit(p.gpa);
        if (p.spare) |s| destroyShell(p, s);
        p.spawn_queue.deinit(p.gpa);
        p.mutex.unlock(p.io);
    }

    /// Stop every live scope (before reexec, and in deinit): each shell's cgroup goes
    /// with its unit. Takes the pool lock and spawns systemctl — call only from a
    /// normal thread, never from shutdown.exit()/force(). (destroyShell also stops
    /// a shell's own scope; this is the pool-wide pre-reexec sweep.)
    pub fn stopScopes(p: *Pool) void {
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        for (p.shells.items) |s| stopShellScope(p, s);
        if (p.spare) |s| stopShellScope(p, s);
    }

    pub fn stats(p: *Pool) Stats {
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        return .{ .live = p.shells.items.len, .spare = p.spare != null, .spawns = p.spawns, .runs = p.runs, .hits = p.hits };
    }

    fn nowMs(p: *Pool) i64 {
        return @intCast(@divTrunc(std.Io.Clock.awake.now(p.io).nanoseconds, std.time.ns_per_ms));
    }

    fn find(p: *Pool, key: []const u8, kind: Kind) ?*Shell {
        for (p.shells.items) |s| if (s.kind == kind and std.mem.eql(u8, s.key, key)) return s;
        return null;
    }

    /// A shell whose bwrap is dead (pidfd readable): the connection thread that spawned
    /// it died, it was killed, or it exited. Such a shell must never be written to.
    fn shellAlive(p: *Pool, s: *Shell) bool {
        if (s.reaped) return false;
        const pid = s.child.id orelse return false;
        return !childExited(p.io, pid);
    }

    /// Drop dead shells from the live list (lock held). Returns count dropped.
    fn dropDeadLocked(p: *Pool) usize {
        var dropped: usize = 0;
        var i: usize = 0;
        while (i < p.shells.items.len) {
            const s = p.shells.items[i];
            if (!s.busy and !p.shellAlive(s)) {
                _ = p.shells.swapRemove(i);
                destroyShell(p, s);
                dropped += 1;
                continue;
            }
            i += 1;
        }
        if (p.spare) |s| if (!p.shellAlive(s)) {
            destroyShell(p, s);
            p.spare = null;
            dropped += 1;
        };
        return dropped;
    }

    /// Whether a shell for `key`+`kind` exists at all, live or dead-but-listed.
    fn shellListedOld(p: *Pool, key: []const u8, kind: Kind) bool {
        return p.find(key, kind) != null;
    }

    /// Sync spawn through the spawner thread (lock held; cond waits release it).
    /// Returns the new shell already appended to `shells`, or null.
    fn spawnSyncLocked(p: *Pool, key: []const u8, work: []const u8, kind: Kind, limits: Limits) ?*Shell {
        const req = p.requestSpawn(.sync_live, key, work, kind, limits) orelse return null;
        defer freeSpawnReq(p, req);
        for (p.shells.items) |s| if (std.mem.eql(u8, s.key, key) and s.kind == kind) return s;
        return null;
    }

    /// Async spare (lock held): queue it; the spawner fills `spare` when done. Guarded:
    /// at most one spare, and only under the live cap. (Unguarded, every harness tool
    /// turn spawned and destroyed a spare.)
    fn refillSpareLocked(p: *Pool, key: []const u8, work: []const u8, limits: Limits) void {
        if (p.spare != null or p.liveCount() >= max_live + 1 or p.spare_queued) return;
        p.spare_queued = true;
        _ = p.requestSpawn(.async_spare, key, work, .bash, limits);
    }

    /// The shell's stored workspace is its realpath (bound at launch); compare likewise.
    fn sameWork(p: *Pool, work: []const u8, stored: []const u8) bool {
        if (std.mem.eql(u8, work, stored)) return true;
        var arena = std.heap.ArenaAllocator.init(p.gpa);
        defer arena.deinit();
        const real = std.Io.Dir.cwd().realPathFileAlloc(p.io, work, arena.allocator()) catch return false;
        return std.mem.eql(u8, real, stored);
    }

    fn liveCount(p: *Pool) usize {
        return p.shells.items.len + @intFromBool(p.spare != null);
    }

    /// Evict the least-recently-used idle shell (lock held); false: none idle.
    fn evictLruLocked(p: *Pool) bool {
        var best: ?usize = null;
        for (p.shells.items, 0..) |s, i| {
            if (s.busy) continue;
            if (best == null or s.last_used_ms < p.shells.items[best.?].last_used_ms) best = i;
        }
        const i = best orelse return false;
        const s = p.shells.items[i];
        _ = p.shells.swapRemove(i);
        destroyShell(p, s);
        return true;
    }

    fn touch(p: *Pool, s: *Shell) void {
        s.last_used_ms = p.nowMs();
    }

    /// Close shells idle past `p.idle_ms` as of `now` (the spare too) and dead shells.
    /// Lock held.
    fn reapIdleLocked(p: *Pool, now: i64) void {
        _ = p.dropDeadLocked();
        var i: usize = 0;
        while (i < p.shells.items.len) {
            const s = p.shells.items[i];
            if (!s.busy and (now - s.last_used_ms > p.idle_ms or p.idleCpuGrew(s))) {
                destroyShell(p, s);
                _ = p.shells.swapRemove(i);
                continue;
            }
            i += 1;
        }
        if (p.spare) |s| if (!s.busy and (now - s.last_used_ms > p.idle_ms or p.idleCpuGrew(s))) {
            destroyShell(p, s);
            p.spare = null;
        };
    }

    pub fn reapIdleAt(p: *Pool, now: i64) void {
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        p.reapIdleLocked(now);
    }

    /// Make a bash shell for `key` at `work` ready ahead of its first run_code (a
    /// tool-capable turn calls this at its start). Best effort.
    pub fn prepare(p: *Pool, key: []const u8, work: []const u8, limits: Limits) void {
        if (builtin.os.tag != .linux) return;
        p.reapIdleAt(p.nowMs()); // locks itself; before taking the mutex below
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        _ = p.dropDeadLocked();
        if (p.find(key, .bash) != null) {
            p.refillSpareLocked(key, work, limits);
            return;
        }
        var promoted = false;
        if (p.shells.items.len < max_live) {
            if (p.spare) |sp| if (!sp.busy and p.shellAlive(sp) and !p.idleCpuGrew(sp) and p.sameWork(work, sp.work)) {
                p.spare = null;
                p.shells.append(p.gpa, sp) catch {
                    p.spare = sp;
                    return;
                };
                promoted = true;
            };
            if (!promoted) _ = p.requestSpawn(.async_live, key, work, .bash, limits);
        } else {
            // pool full: evict the least-recently-used idle shell for this key's
            _ = p.evictLruLocked();
            if (p.shells.items.len < max_live) _ = p.requestSpawn(.async_live, key, work, .bash, limits);
        }
        p.refillSpareLocked(key, work, limits);
    }

    /// Run `code` in `key`'s warm shell at `work`; falls back to a one-shot sandbox run
    /// when the pool is full or every matching shell is busy. A shell found dead at
    /// entry is dropped, and a command that dies with its shell before producing any
    /// output is retried once on a fresh shell (never a bare 127 from a dead pipe).
    pub fn run(p: *Pool, a: std.mem.Allocator, key: []const u8, work: []const u8, lang: sb.Language, code: []const u8, limits: Limits) !Result {
        return p.runEmit(a, key, work, lang, code, limits, null, 0);
    }

    /// `run` plus live stdout: `emit` receives stdout as it arrives, capped at
    /// `emit_cap` bytes (the end marker never reaches it; see Emitter). The
    /// one-shot fallback streams the same way.
    pub fn runEmit(p: *Pool, a: std.mem.Allocator, key: []const u8, work: []const u8, lang: sb.Language, code: []const u8, limits: Limits, emit: ?Emit, emit_cap: usize) !Result {
        if (builtin.os.tag != .linux) return error.BwrapMissing;
        const kind: Kind = if (lang == .python) .python else .bash;
        var attempt: usize = 0;
        while (attempt < 2) : (attempt += 1) {
            const out = p.runOnce(a, key, work, kind, code, limits, emit, emit_cap) orelse break;
            if (out.died_before_output and attempt == 0 and out.emitted == 0) {
                var r = out.result;
                r.deinit(a);
                continue;
            }
            return out.result;
        }
        return sb.run(a, p.io, .{ .workspace = work, .language = lang, .code = code, .limits = limits, .emit = tool.capEmit(a, emit, emit_cap) });
    }

    /// One warm attempt. Null: no shell could serve (pool full, matching shell busy).
    fn runOnce(p: *Pool, a: std.mem.Allocator, key: []const u8, work: []const u8, kind: Kind, code: []const u8, limits: Limits, emit: ?Emit, emit_cap: usize) ?ExecOut {
        p.reapIdleAt(p.nowMs());
        var sh: ?*Shell = null;
        var promoted = false;
        p.mutex.lockUncancelable(p.io);
        _ = p.dropDeadLocked();
        if (p.find(key, kind)) |s| if (!s.busy and p.idleCpuGrew(s)) {
            _ = p.removeShellLocked(s);
            destroyShell(p, s);
            _ = p.dropDeadLocked();
        };
        const listed = p.find(key, kind) != null;
        if (p.find(key, kind)) |s| if (!s.busy) {
            sh = s;
        };
        if (sh == null and listed) {
            p.mutex.unlock(p.io);
            return null;
        }
        if (sh == null and kind == .bash and p.spare != null and !p.spare.?.busy and p.shells.items.len < max_live) {
            const sp = p.spare.?;
            if (p.shellAlive(sp) and !p.idleCpuGrew(sp) and p.sameWork(work, sp.work)) {
                p.spare = null;
                p.shells.append(p.gpa, sp) catch {
                    p.spare = sp;
                };
                if (p.spare == null) {
                    sh = sp;
                    promoted = true;
                }
            }
        }
        if (sh == null and p.shells.items.len >= max_live) _ = p.evictLruLocked();
        if (sh == null and p.shells.items.len < max_live) {
            sh = p.spawnSyncLocked(key, work, kind, limits);
            if (sh == null) {
                p.mutex.unlock(p.io);
                return null;
            }
        }
        const shell = sh orelse {
            p.mutex.unlock(p.io);
            return null;
        };
        shell.busy = true;
        p.touch(shell);
        p.runs += 1;
        p.hits += 1;
        if (promoted) p.refillSpareLocked(key, work, limits);
        p.mutex.unlock(p.io);
        const alive = p.shellAlive(shell);
        const out = if (alive) execShell(p, shell, a, code, limits, emit, emit_cap) else failed(a);
        p.mutex.lockUncancelable(p.io);
        shell.busy = false;
        shell.last_used_ms = p.nowMs();
        if (out.died and removeShellLocked(p, shell)) {
            const key_c = p.gpa.dupe(u8, shell.key) catch {
                p.mutex.unlock(p.io);
                return out;
            };
            defer p.gpa.free(key_c);
            const work_c = p.gpa.dupe(u8, shell.work) catch {
                p.mutex.unlock(p.io);
                return out;
            };
            defer p.gpa.free(work_c);
            destroyShell(p, shell);
            _ = p.requestSpawn(.async_live, key_c, work_c, kind, limits);
        }
        p.mutex.unlock(p.io);
        return out;
    }

    fn removeShellLocked(p: *Pool, s: *Shell) bool {
        for (p.shells.items, 0..) |x, i| if (x == s) {
            _ = p.shells.swapRemove(i);
            return true;
        };
        return false;
    }

    fn destroyShell(p: *Pool, s: *Shell) void {
        var ch = s.child;
        if (ch.stdin) |f| {
            f.close(p.io);
            ch.stdin = null;
            s.child.stdin = null;
        }
        // reap (kill/wait close stdout/stderr themselves). Closing stdin first is the
        // old shutdown order for a live shell; the reaped flag avoids a double close.
        if (!s.reaped and ch.id != null) {
            if (!childExited(p.io, ch.id.?)) ch.kill(p.io) else _ = ch.wait(p.io) catch {};
        }
        stopShellScope(p, s);
        if (s.driver) |d| {
            std.Io.Dir.cwd().deleteFile(p.io, d) catch {};
            p.gpa.free(d);
        }
        if (s.unit) |u| p.gpa.free(u);
        if (s.cg) |cg| p.gpa.free(cg);
        p.gpa.free(s.key);
        p.gpa.free(s.work);
        p.gpa.destroy(s);
    }

    /// The cgroup path of `unit`'s scope (systemctl show), or null. Spawner-thread only.
    fn scopeCgOf(p: *Pool, unit: []const u8) ?[]u8 {
        const ctl = sb.which(p.gpa, p.io, "systemctl") orelse return null;
        defer p.gpa.free(ctl);
        var arena = std.heap.ArenaAllocator.init(p.gpa);
        defer arena.deinit();
        const ar = arena.allocator();
        const scoped_unit = std.fmt.allocPrint(ar, "{s}.scope", .{unit}) catch return null;
        for (0..40) |_| {
            const r = std.process.run(ar, p.io, .{ .argv = &.{ ctl, "--user", "show", "-p", "ControlGroup", "--value", scoped_unit } }) catch null;
            if (r) |rr| if (rr.term == .exited and rr.term.exited == 0) {
                const c = std.mem.trim(u8, rr.stdout, " \t\r\n");
                if (c.len > 0 and c[0] == '/') return std.fmt.allocPrint(p.gpa, "/sys/fs/cgroup{s}", .{c}) catch null;
            };
            std.Io.sleep(p.io, .fromMilliseconds(10), .awake) catch {};
        }
        return null;
    }

    /// True when `pid` is listed in the cgroup's cgroup.procs.
    fn pidInCgroup(cg: []const u8, pid_anything: anytype) bool {
        const pid: i32 = if (@TypeOf(pid_anything) == i32) @as(i32, pid_anything) else @as(i32, @intCast(@intFromPtr(pid_anything)));
        var path_buf: [512]u8 = undefined;
        const path = bufPrintZ(&path_buf, "{s}/cgroup.procs", .{cg}) orelse return false;
        const fd = libc.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return false;
        defer _ = libc.close(fd);
        var buf: [4096]u8 = undefined;
        const n = libc.read(fd, &buf, buf.len);
        if (n <= 0) return false;
        var it = std.mem.tokenizeScalar(u8, buf[0..@intCast(n)], '\n');
        while (it.next()) |t| {
            const c = std.fmt.parseInt(i32, std.mem.trim(u8, t, " \t\r"), 10) catch continue;
            if (c == pid) return true;
        }
        return false;
    }

    /// Stop one shell's scope unit (its whole cgroup goes). The leader IS the shell
    /// (bwrap, s.child, already killed/reaped by destroyShell), so no leader to reap.
    fn stopShellScope(p: *Pool, s: *Shell) void {
        if (s.unit) |u| {
            const scoped_unit = std.fmt.allocPrint(p.gpa, "{s}.scope", .{u}) catch u;
            defer if (scoped_unit.ptr != u.ptr) p.gpa.free(scoped_unit);
            if (sb.which(p.gpa, p.io, "systemctl")) |ctl| {
                if (std.process.run(p.gpa, p.io, .{ .argv = &.{ ctl, "--user", "stop", scoped_unit } })) |r| {
                    p.gpa.free(r.stdout);
                    p.gpa.free(r.stderr);
                } else |_| {}
                p.gpa.free(ctl);
            }
        }
    }

    /// Kill leftover children of a command (everything in the shell cgroup except
    /// bwrap and its interpreter): background jobs must not survive their command
    /// and escape its wall/CPU limits. NEVER cgroup.kill: the shell lives in the
    ///_same cgroup and would die with them. No cgroup: inner pid's children.
    /// Known escape: a job that double-forks AND leaves the cgroup (setsid alone
    /// does not leave it; only writing its own pid to another cgroup's
    /// cgroup.procs does, and the seccomp filter denies the namespaces such a
    /// move needs on this path) is not reaped by killChildrenOf once reparented
    /// to pid 1 — it is bounded by MemoryMax/TasksMax only while it stays in the
    /// cgroup. Documented in docs/29; the cgroup path above is the containment.
    fn killLeftovers(p: *Pool, s: *Shell) void {
        _ = p;
        if (s.cg) |cg| {
            var path_buf: [512]u8 = undefined;
            const path = bufPrintZ(&path_buf, "{s}/cgroup.procs", .{cg}) orelse return;
            // repeat: a job that forks and exits between passes must not survive;
            // read to EOF (4 KiB holds ~570 pids) and loop again if it filled,
            // so a stranger past the buffer is still seen (C2 review)
            for (0..10) |_| {
                const fd = libc.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
                if (fd < 0) break;
                var buf: [4096]u8 = undefined;
                var len: usize = 0;
                while (len < buf.len) {
                    const n = libc.read(fd, buf[len..].ptr, buf.len - len);
                    if (n <= 0) break;
                    len += @intCast(n);
                }
                _ = libc.close(fd);
                if (len == 0) break;
                var found = len == buf.len; // truncated: re-read next pass
                var it = std.mem.tokenizeScalar(u8, buf[0..len], '\n');
                while (it.next()) |t| {
                    const c = std.fmt.parseInt(i32, std.mem.trim(u8, t, " \t\r"), 10) catch continue;
                    if (c == s.child.id orelse -1) continue;
                    if (c == s.mid_pid) continue;
                    if (c == s.inner_pid) continue;
                    found = true;
                    _ = libc.kill(c, std.posix.SIG.KILL);
                }
                if (!found) break;
            }
        }
        // always also reap the interpreter's own children: a job whose cgroup join
        // failed (or which reparented) still dies with its command
        if (s.inner_pid > 0) killChildrenOf(s.inner_pid);
    }

    fn killChildrenOf(pid: i32) void {
        if (pid <= 0 or builtin.os.tag != .linux) return;
        var path_buf: [64]u8 = undefined;
        const path = bufPrintZ(&path_buf, "/proc/{d}/task/{d}/children", .{ pid, pid }) orelse return;
        const fd = libc.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return;
        defer _ = libc.close(fd);
        var buf: [4096]u8 = undefined;
        var len: usize = 0;
        while (len < buf.len) {
            const n = libc.read(fd, buf[len..].ptr, buf.len - len);
            if (n <= 0) break;
            len += @intCast(n);
        }
        if (len == 0) return;
        var it = std.mem.tokenizeScalar(u8, buf[0..len], ' ');
        while (it.next()) |t| {
            const c = std.fmt.parseInt(i32, t, 10) catch continue;
            killChildrenOf(c);
            _ = libc.kill(c, std.posix.SIG.KILL);
        }
    }

    /// The shell's CPU in usec (cgroup, else inner-pid ticks normalised), so
    /// a baseline taken from one source compares against the other. (C2 review)
    fn shellCpu0(s: *Shell) ?u64 {
        if (s.cg) |cg| if (Pool.cgCpuUsec(cg)) |u| return u;
        const tk = cpuTicks(s.inner_pid) orelse return null;
        return @intFromFloat(@as(f64, @floatFromInt(tk)) * 1e6 / ticksPerSec());
    }

    /// Observe the idle gap since the last sample and report the shell
    /// suspect. Consumes the gap: advances the baseline to now and folds the
    /// gap CPU into `idle_cpu_accum`, resetting the accumulator only on a
    /// conclusively clean gap (>=250 ms wall, CPU < wall/10: a busy-loop
    /// zombie burns ~all of any gap, a clean shell ~none). A zombie probed
    /// every 0.6 s therefore crosses 1 s accumulated idle CPU instead of
    /// renewing its baseline on every use. No baseline (never sampled, or
    /// the probe sample failed) is suspect, not clean. (C2 review)
    fn idleCpuGrew(p: *Pool, s: *Shell) bool {
        const base = s.idle_cpu0 orelse return true;
        const now_cpu = Pool.shellCpu0(s) orelse return false;
        const now = p.nowMs();
        const wall_ms: u64 = @intCast(@max(0, now - s.idle_since_ms));
        const delta = now_cpu -| base;
        s.idle_cpu0 = now_cpu;
        s.idle_since_ms = now;
        if (delta > 1_000_000) return true;
        if (wall_ms >= 250 and delta * 10 < wall_ms * 1000) {
            s.idle_cpu_accum = 0;
        } else {
            s.idle_cpu_accum +|= delta;
        }
        return s.idle_cpu_accum > 1_000_000;
    }

    /// Baseline at the end of a healthy command. Preserves the accumulator:
    /// the claim-time observation already judged the preceding gap. (C2 review)
    fn noteIdleCpu(p: *Pool, s: *Shell) void {
        if (s.idle_cpu0 == null) s.idle_cpu_accum = 0; // first sample: no prior gap to judge
        s.idle_cpu0 = Pool.shellCpu0(s);
        s.idle_since_ms = p.nowMs();
    }

    /// CPU charge (usec) of the shell's cgroup from cpu.stat; null without one.
    fn cgCpuUsec(cg: []const u8) ?u64 {
        var path_buf: [512]u8 = undefined;
        const path = bufPrintZ(&path_buf, "{s}/cpu.stat", .{cg}) orelse return null;
        const fd = libc.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return null;
        defer _ = libc.close(fd);
        var buf: [512]u8 = undefined;
        const n = libc.read(fd, &buf, buf.len);
        if (n <= 0) return null;
        var it = std.mem.tokenizeAny(u8, buf[0..@intCast(n)], " \n");
        while (it.next()) |tok| {
            if (!std.mem.eql(u8, tok, "usage_usec")) continue;
            const v = it.next() orelse return null;
            return std.fmt.parseInt(u64, v, 10) catch null;
        }
        return null;
    }

    /// Spawn one shell. Runs ONLY on the spawner thread (bwrap's PDEATHSIG parent is
    /// that thread, which outlives every connection thread).
    fn doSpawn(p: *Pool, req: *SpawnReq) !*Shell {
        const io = p.io;
        const kind = req.kind;
        const limits = req.limits;
        var handed = false;
        var arena = std.heap.ArenaAllocator.init(p.gpa);
        defer arena.deinit();
        const ar = arena.allocator();
        const bwrap = sb.which(ar, io, "bwrap") orelse return error.BwrapMissing;
        const prlimit = sb.which(ar, io, "prlimit") orelse return error.BwrapMissing;
        const work_real = try std.Io.Dir.cwd().realPathFileAlloc(io, req.work, ar);
        var driver: ?[]u8 = null;
        errdefer if (!handed) if (driver) |d| {
            std.Io.Dir.cwd().deleteFile(io, d) catch {};
            p.gpa.free(d);
        };
        var script: ?sb.ScriptBind = null;
        if (kind == .python) {
            var rnd: [8]u8 = undefined;
            io.random(&rnd);
            const tmpdir = std.mem.span(libc.getenv("TMPDIR") orelse "/tmp");
            const dp = try std.fmt.allocPrint(ar, "{s}/zinc-driver-{x}.py", .{ tmpdir, rnd });
            const f = try std.Io.Dir.cwd().createFile(io, dp, .{ .exclusive = true, .permissions = .fromMode(0o600) });
            try f.writeStreamingAll(io, py_driver);
            f.close(io);
            driver = try p.gpa.dupe(u8, dp);
            script = .{ .host = dp, .guest = "/code/driver.py" };
        }
        const filter = try seccomp.memfd(ar);
        defer if (filter >= 0) {
            _ = libc.close(filter);
        };
        var argv: std.ArrayList([]const u8) = .empty;
        try argv.appendSlice(ar, try sb.bwrapArgv(ar, bwrap, work_real, if (filter >= 0) filter else -1, limits, script));
        // no --cpu: it would charge the shell's whole lifetime. execShell charges
        // each command instead (from the shell cgroup's cpu.stat).
        try argv.appendSlice(ar, &.{
            prlimit, try std.fmt.allocPrint(ar, "--as={d}", .{limits.mem_bytes}), try std.fmt.allocPrint(ar, "--fsize={d}", .{limits.file_bytes}), try std.fmt.allocPrint(ar, "--nproc={d}", .{limits.procs}), "--core=0", "--nofile=1024", "--",
        });
        if (kind == .bash) try argv.appendSlice(ar, &.{ "bash", "--noprofile", "--norc" }) else try argv.appendSlice(ar, &.{ "python3", "-u", "/code/driver.py" });
        var env = std.process.Environ.Map.init(ar);
        try env.put("PATH", "/usr/bin:/bin");
        const want_scope = sb.scoped(p.gpa, io);
        if (want_scope) for ([_][]const u8{ "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS" }) |k|
            if (libc.getenv(try ar.dupeSentinel(u8, k, 0))) |v| try env.put(k, std.mem.span(v));
        const pass: []const std.Io.File = if (filter >= 0) &.{.{ .handle = filter, .flags = .{ .nonblocking = false } }} else &.{};
        var unit_buf: [40]u8 = undefined;
        const unit_name: ?[]const u8 = blk: {
            if (!want_scope) break :blk null;
            var rnd: [8]u8 = undefined;
            io.random(&rnd);
            break :blk std.fmt.bufPrint(&unit_buf, "zinc-warm-{x}", .{rnd}) catch null;
        };
        var child = blk: {
            if (unit_name) |u| {
                var scoped_argv: std.ArrayList([]const u8) = .empty;
                try scoped_argv.appendSlice(ar, try sb.scopeBase(ar, io, limits));
                try scoped_argv.appendSlice(ar, &.{ "--unit", u, "--" });
                try scoped_argv.appendSlice(ar, argv.items);
                break :blk try std.process.spawn(io, .{ .argv = scoped_argv.items, .environ_map = &env, .stdin = .pipe, .stdout = .pipe, .stderr = .pipe, .inherit_files = pass });
            }
            break :blk try std.process.spawn(io, .{ .argv = argv.items, .environ_map = &env, .stdin = .pipe, .stdout = .pipe, .stderr = .pipe, .inherit_files = pass });
        };
        errdefer if (!handed) {
            child.kill(io);
            _ = child.wait(io) catch {};
        };
        const key_c = try p.gpa.dupe(u8, req.key);
        errdefer if (!handed) p.gpa.free(key_c);
        const work_c = try p.gpa.dupe(u8, work_real);
        errdefer if (!handed) p.gpa.free(work_c);
        const s = try p.gpa.create(Shell);
        errdefer if (!handed) p.gpa.destroy(s);
        s.* = .{ .key = key_c, .work = work_c, .kind = kind, .child = child, .driver = driver, .last_used_ms = p.nowMs() };
        handed = true;
        // systemd-run execs bwrap in place, so child is the scope leader; prove the
        // cgroup holds it before the shell is ever used (no join, no fail-open).
        if (unit_name) |u| {
            s.unit = p.gpa.dupe(u8, u) catch null;
            const cg = scopeCgOf(p, u);
            s.cg = cg;
            if (cg == null or !pidInCgroup(cg.?, child.id.?)) {
                destroyShell(p, s);
                return error.ScopeUnproven;
            }
        }
        s.inner_pid = innerPidRetry(child.id.?, io, &s.mid_pid);
        p.mutex.lockUncancelable(io);
        p.spawns += 1;
        p.mutex.unlock(io);
        var pl = limits;
        pl.wall_ms = 10_000;
        pl.cpu_s = 10;
        pl.quota_bytes = 0;
        const probe = execShell(p, s, p.gpa, if (kind == .bash) "true" else "pass", pl, null, 0);
        if (probe.died or probe.result.exit_code != 0) {
            if (probe.result.stdout.len > 0) p.gpa.free(probe.result.stdout);
            if (probe.result.stderr.len > 0) p.gpa.free(probe.result.stderr);
            ws.freeFiles(p.gpa, probe.result.files);
            destroyShell(p, s);
            return error.ShellDied;
        }
        if (probe.result.stdout.len > 0) p.gpa.free(probe.result.stdout);
        if (probe.result.stderr.len > 0) p.gpa.free(probe.result.stderr);
        ws.freeFiles(p.gpa, probe.result.files);
        return s;
    }
};

fn childExited(io: std.Io, pid: anytype) bool {
    _ = io;
    if (builtin.os.tag != .linux) return false;
    const pid_i: i32 = if (@TypeOf(pid) == i32) @as(i32, pid) else @as(i32, @intCast(@intFromPtr(pid)));
    const rc = std.os.linux.pidfd_open(pid_i, 0);
    if (std.os.linux.errno(rc) != .SUCCESS) return false;
    const fd: i32 = @intCast(rc);
    defer _ = libc.close(fd);
    var pf = [1]libc.pollfd{.{ .fd = fd, .events = libc.POLL.IN, .revents = 0 }};
    return libc.poll(&pf, 1, 0) > 0;
}

/// childExited with a grace period: a shell that just exited (EOF on its pipes)
/// needs a moment before pidfd reports it; without the grace we SIGKILL a corpse
/// and report 137 instead of its real exit code.
fn childExitedWait(io: std.Io, pid: anytype, grace_ms: i32) bool {
    _ = io;
    if (builtin.os.tag != .linux) return false;
    const pid_i: i32 = if (@TypeOf(pid) == i32) @as(i32, pid) else @as(i32, @intCast(@intFromPtr(pid)));
    const rc = std.os.linux.pidfd_open(pid_i, 0);
    if (std.os.linux.errno(rc) != .SUCCESS) return false;
    const fd: i32 = @intCast(rc);
    defer _ = libc.close(fd);
    var pf = [1]libc.pollfd{.{ .fd = fd, .events = libc.POLL.IN, .revents = 0 }};
    return libc.poll(&pf, 1, grace_ms) > 0;
}

fn bufPrintZ(buf: []u8, comptime fmt: []const u8, args: anytype) ?[:0]const u8 {
    const s = std.fmt.bufPrint(buf, fmt, args) catch return null;
    if (s.len >= buf.len) return null;
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

/// Host pid of the interpreter inside bwrap, or -1. bwrap runs prlimit, prlimit runs
/// the interpreter, so walk two levels (the leaf's children are the command's jobs).
/// bwrap forks right after exec; retry briefly so a slow fork does not lose it.
fn innerPidRetry(bwrap_pid_anything: anytype, io: std.Io, mid_out: *i32) i32 {
    const bwrap_pid: i32 = if (@TypeOf(bwrap_pid_anything) == i32) @as(i32, bwrap_pid_anything) else @as(i32, @intCast(@intFromPtr(bwrap_pid_anything)));
    var tries: usize = 0;
    while (tries < 100) : (tries += 1) {
        const mid = innerPid(bwrap_pid);
        if (mid > 0) {
            mid_out.* = mid;
            const leaf = innerPid(mid);
            if (leaf > 0) return leaf;
        }
        std.Io.sleep(io, .fromMilliseconds(2), .awake) catch {};
    }
    return -1;
}

/// Host pid of the interpreter inside bwrap (bwrap's direct child), or -1.
fn innerPid(bwrap_pid: i32) i32 {
    if (builtin.os.tag != .linux) return -1;
    var path_buf: [64]u8 = undefined;
    const path = bufPrintZ(&path_buf, "/proc/{d}/task/{d}/children", .{ bwrap_pid, bwrap_pid }) orelse return -1;
    const fd = libc.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return -1;
    defer _ = libc.close(fd);
    var buf: [64]u8 = undefined;
    const n = libc.read(fd, &buf, buf.len);
    if (n <= 0) return -1;
    var it = std.mem.tokenizeScalar(u8, buf[0..@intCast(n)], ' ');
    const first = it.next() orelse return -1;
    return std.fmt.parseInt(i32, first, 10) catch -1;
}

/// utime+stime+cutime+cstime (clock ticks) of `pid`, or null.
fn cpuTicks(pid: i32) ?u64 {
    if (pid <= 0 or builtin.os.tag != .linux) return null;
    var path_buf: [64]u8 = undefined;
    const path = bufPrintZ(&path_buf, "/proc/{d}/stat", .{pid}) orelse return null;
    const fd = libc.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return null;
    defer _ = libc.close(fd);
    var buf: [1024]u8 = undefined;
    const n = libc.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    const text = buf[0..@intCast(n)];
    const close = std.mem.lastIndexOfScalar(u8, text, ')') orelse return null;
    var it = std.mem.tokenizeScalar(u8, text[close + 2 ..], ' ');
    var fields: [16]u64 = undefined;
    var i: usize = 0;
    while (i < fields.len) {
        const f = it.next() orelse break;
        fields[i] = std.fmt.parseInt(u64, f, 10) catch 0;
        i += 1;
    }
    if (i < 15) return null;
    // fields[0] is field 3 (state): utime 14, stime 15, cutime 16, cstime 17
    return fields[11] +% fields[12] +% fields[13] +% fields[14];
}

fn ticksPerSec() f64 {
    const n = libc.sysconf(2); // _SC_CLK_TCK
    return if (n > 0) @floatFromInt(n) else 100;
}

const ExecOut = struct {
    result: Result,
    died: bool,
    /// Died before a single byte of output: a dead pipe, not the command's fault.
    /// run() retries once on a fresh shell.
    died_before_output: bool = false,
    /// Stdout bytes already handed to `emit` by this attempt.
    emitted: usize = 0,
};

/// Live stdout for streamed prefill: forwards chunks under `cap`, holding back
/// a tail that could be the start of the end marker (a marker straddling
/// reads) plus the marker's leading separator newline. `finish` drops the
/// marker line itself. Past the cap nothing is emitted, but scanning goes on.
const Emitter = struct {
    emit: ?Emit,
    cap: usize,
    marker: []const u8,
    fed: usize = 0, // bytes handed to emit
    buf: std.ArrayList(u8) = .empty, // held back, not yet emitted
    marked: bool = false, // the end marker was seen (and dropped)
    dead: bool = false, // a push failed: stop emitting (never a partial chunk)
    full: bool = false, // the cap was reached: nothing more is emitted or held

    fn deinit(e: *Emitter, a: std.mem.Allocator) void {
        e.buf.deinit(a);
    }

    fn take(e: *Emitter, n: usize) void {
        if (n == 0) return;
        const k = @min(n, e.buf.items.len);
        std.mem.copyForwards(u8, e.buf.items[0 .. e.buf.items.len - k], e.buf.items[k..]);
        e.buf.shrinkRetainingCapacity(e.buf.items.len - k);
    }

    /// `chunk` is fresh stdout (already counted in `out`); emit what is safe:
    /// everything but a tail that could be a marker straddling reads, and
    /// nothing from the marker on.
    fn push(e: *Emitter, a: std.mem.Allocator, chunk: []const u8) void {
        if (e.emit == null or e.cap == 0 or e.marked or e.dead or e.full or e.fed >= e.cap) return;
        // a dropped chunk would make the emitted text a hole in the result:
        // latch emission off instead (finish()'s prefix check then refuses)
        e.buf.appendSlice(a, chunk) catch {
            e.dead = true;
            e.buf.clearRetainingCapacity();
            return;
        };
        // hold back only a tail that is itself a prefix of the marker (it may
        // straddle reads); a short burst smaller than the marker still streams
        var hold: usize = 0;
        var h: usize = @min(e.buf.items.len, e.marker.len - 1);
        while (h > 0) : (h -= 1) {
            if (std.mem.eql(u8, e.buf.items[e.buf.items.len - h ..], e.marker[0..h])) {
                hold = h;
                break;
            }
        }
        // the separator newline before the marker is ours, not the command's:
        // hold one trailing newline too, so it never streams; finish puts it
        // back when no marker follows (the usual case). With a marker prefix
        // held, the newline before that prefix is the separator candidate:
        // hold it as well, or it streams before the marker completes.
        if (e.buf.items.len > hold and e.buf.items[e.buf.items.len - hold - 1] == '\n') hold += 1;
        var safe = e.buf.items.len - hold;
        if (std.mem.indexOf(u8, e.buf.items, e.marker)) |at| {
            // the marker line is preceded by our separator newline: only drop
            // it when it sits right before the marker (the held prefix check
            // above already kept a straddling marker's start out)
            safe = at;
            if (safe > 0 and e.buf.items[safe - 1] == '\n') safe -= 1; // our separator
            e.marked = true;
        }
        // cut like tool.capBytes: never inside a UTF-8 sequence, so the
        // streamed text stays a prefix of the shown (clipped) text
        const room = e.cap - e.fed;
        var cand = @min(safe, room);
        while (cand > 0 and cand < e.buf.items.len and (e.buf.items[cand] & 0xC0) == 0x80) cand -= 1;
        const n = cand;
        if (n > 0) e.emit.?.put(e.buf.items[0..n]);
        e.fed += n;
        // the cap binds (room <= safe): nothing past it can stream, even when a
        // sequence straddling it cut n short; stop, or buf keeps (and rescans)
        // every later chunk for the rest of the run
        if (room <= safe) e.full = true;
        if (e.marked or e.full or e.fed >= e.cap) {
            e.buf.clearRetainingCapacity();
        } else {
            e.take(n);
        }
    }

    /// End of stream: `final` is the result's stdout. Emits the held tail
    /// (nothing when the marker was seen: push stopped before it, and the
    /// separator is ours), so emit sees exactly the stdout, capped.
    fn finish(e: *Emitter, final: []const u8) void {
        if (e.emit == null or e.cap == 0 or e.marked or e.dead) return;
        const room = e.cap -| e.fed;
        if (room == 0) return;
        // cap on a UTF-8 boundary, as in push (never inside a sequence)
        var held_n = @min(e.buf.items.len, room);
        while (held_n > 0 and held_n < e.buf.items.len and (e.buf.items[held_n] & 0xC0) == 0x80) held_n -= 1;
        const held = e.buf.items[0..held_n];
        if (held.len == 0) return;
        if (final.len >= held.len and std.mem.eql(u8, final[final.len - held.len ..], held)) {
            e.emit.?.put(held);
            e.fed += held.len;
        }
    }
};

fn owned(a: std.mem.Allocator, items: []const u8) []u8 {
    return a.dupe(u8, items) catch @constCast(&[_]u8{});
}

/// A bash syntax error from the parse check: prompt, shell alive (died=false).
fn syntaxErrorExec(a: std.mem.Allocator, s: *Shell) ExecOut {
    const msg = "bash: syntax error (unbalanced quote, heredoc or bracket); the command was not run\n";
    return .{ .died = false, .result = .{
        .stdout = owned(a, ""),
        .stderr = owned(a, msg),
        .exit_code = 2,
        .files = &.{},
        .ms = 0,
        .timed_out = false,
        .killed_oom = false,
        .truncated = false,
        .quota_full = false,
        .scoped = s.cg != null,
    } };
}

/// Parse check for a bash command: true when it parses cleanly. `bash -n` on the
/// command (rc 0 plus no "here-document" warning) and a heredoc scan: `bash -n`
/// passes `cat <<EOF` with no terminator (warning only, rc 0), yet inside the
/// warm shell that swallows the marker line. Runs host-side (the command text
/// only; nothing executes). No bash found: true (the warm shell will judge).
fn bashSyntaxOk(a: std.mem.Allocator, io: std.Io, code: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    if (heredocsClosed(code)) {
        // still let bash -n judge quotes/brackets below
    } else return false;
    const bash = sb.which(ar, io, "bash") orelse return true;
    var rnd: [8]u8 = undefined;
    io.random(&rnd);
    const path = std.fmt.allocPrint(ar, "/tmp/zinc-parse-{x}.sh", .{rnd}) catch return true;
    {
        const f = std.Io.Dir.cwd().createFile(io, path, .{ .exclusive = true, .permissions = .fromMode(0o600) }) catch return true;
        defer f.close(io);
        f.writeStreamingAll(io, code) catch return true;
    }
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};
    const r = std.process.run(ar, io, .{ .argv = &.{ bash, "-n", path } }) catch return true;
    if (r.term != .exited or r.term.exited != 0) return false;
    if (std.mem.indexOf(u8, r.stderr, "here-document") != null) return false;
    return true;
}

/// True when every `<<DELIM`/`<<-DELIM` heredoc in `code` (outside quotes and
/// comments, approximately) has its terminator line. A `<<<` here-string is not
/// a heredoc. False negatives only cost the parse check above.
fn heredocsClosed(code: []const u8) bool {
    var open: std.ArrayList([]const u8) = .empty;
    defer open.deinit(std.heap.page_allocator);
    var i: usize = 0;
    var line_start = true;
    var word: [256]u8 = undefined;
    while (i < code.len) {
        const c = code[i];
        // a terminator line closes the oldest open heredoc
        if (line_start) {
            var j = i;
            while (j < code.len and (code[j] == ' ' or code[j] == '\t')) j += 1;
            var k = j;
            while (k < code.len and code[k] != '\n') k += 1;
            const line = std.mem.trim(u8, code[j..k], " \t\r");
            if (open.items.len > 0 and std.mem.eql(u8, line, open.items[0])) {
                _ = open.orderedRemove(0);
                i = if (k < code.len) k + 1 else k;
                line_start = true;
                continue;
            }
        }
        if (c == '#' and (i == 0 or code[i - 1] == '\n' or code[i - 1] == ' ' or code[i - 1] == '\t' or code[i - 1] == ';')) {
            while (i < code.len and code[i] != '\n') i += 1;
            continue;
        }
        if (c == '\'' or c == '"') {
            const q = c;
            i += 1;
            while (i < code.len and code[i] != q) {
                if (q == '"' and code[i] == '\\' and i + 1 < code.len) i += 1;
                i += 1;
            }
            if (i < code.len) i += 1;
            line_start = false;
            continue;
        }
        if (c == '<' and i + 1 < code.len and code[i + 1] == '<') {
            if (i + 2 < code.len and code[i + 2] == '<') {
                i += 3; // here-string
                line_start = false;
                continue;
            }
            var j = i + 2;
            if (j < code.len and code[j] == '-') j += 1;
            while (j < code.len and (code[j] == ' ' or code[j] == '\t')) j += 1;
            var n: usize = 0;
            if (j < code.len and (code[j] == '\'' or code[j] == '"')) {
                const q = code[j];
                j += 1;
                while (j < code.len and code[j] != q and n < word.len) : (j += 1) {
                    word[n] = code[j];
                    n += 1;
                }
                if (j < code.len) j += 1;
            } else {
                while (j < code.len and code[j] != '\n' and code[j] != ' ' and code[j] != '\t' and code[j] != ';' and code[j] != '|' and code[j] != '&' and code[j] != '<' and code[j] != '>' and n < word.len) : (j += 1) {
                    word[n] = code[j];
                    n += 1;
                }
            }
            if (n > 0) {
                const delim = std.heap.page_allocator.dupe(u8, word[0..n]) catch return true;
                open.append(std.heap.page_allocator, delim) catch {
                    std.heap.page_allocator.free(delim);
                    return true;
                };
            }
            i = j;
            line_start = false;
            continue;
        }
        line_start = c == '\n';
        i += 1;
    }
    for (open.items) |d| std.heap.page_allocator.free(d);
    return open.items.len == 0;
}

fn failed(a: std.mem.Allocator) ExecOut {
    return .{ .died = true, .died_before_output = true, .result = .{
        .stdout = owned(a, ""),
        .stderr = owned(a, ""),
        .exit_code = 127,
        .files = &.{},
        .ms = 0,
        .timed_out = false,
        .killed_oom = false,
        .truncated = false,
    } };
}

/// One command in a warm shell. `a` receives the result (like sandbox.run).
fn execShell(p: *Pool, s: *Shell, a: std.mem.Allocator, code: []const u8, limits: Limits, emit: ?Emit, emit_cap: usize) ExecOut {
    const io = p.io;
    const t0 = p.nowMs();
    const deadline = t0 + @as(i64, limits.wall_ms);
    var snap_arena = std.heap.ArenaAllocator.init(a);
    defer snap_arena.deinit();
    const sa = snap_arena.allocator();
    var cut = false;
    const before = ws.snapshotCut(sa, io, s.work, &cut) catch ws.Snapshot.empty;
    const used = ws.usage(before, cut);
    const fsize: u64 = if (limits.quota_bytes == 0) limits.file_bytes else @min(limits.file_bytes, limits.quota_bytes -| used);

    var marker_buf: [33]u8 = undefined;
    var rnd: [16]u8 = undefined;
    io.random(&rnd);
    const hex = "0123456789abcdef";
    for (rnd, 0..) |b, i| {
        marker_buf[i * 2] = hex[b >> 4];
        marker_buf[i * 2 + 1] = hex[b & 0xf];
    }
    marker_buf[32] = ':';
    const marker = marker_buf[0..33];

    var framed: std.ArrayList(u8) = .empty;
    defer framed.deinit(a);
    if (s.kind == .bash) {
        // Parse-check first: an unbalanced quote/heredoc/brace swallows the marker
        // line (bash keeps reading), so the call would wait out the wall clock.
        // `bash -n` alone passes a heredoc without its terminator (a warning, rc 0),
        // so scan heredocs here too. A syntax error returns promptly, shell alive.
        if (!bashSyntaxOk(a, io, code)) {
            return syntaxErrorExec(a, s);
        }
        // a brace group with stdin from /dev/null: cwd, env and functions persist,
        // but nothing inside can eat the command stream; $? is the group's code.
        framed.print(a, "ulimit -S -f {d} 2>/dev/null; {{\n{s}\n}} </dev/null\n__zinc_rc=$?\nprintf '\\n%s%d\\n' '{s}' \"$__zinc_rc\"\n", .{
            (fsize + 1023) / 1024, code, marker,
        }) catch return failed(a);
    } else {
        framed.print(a, "#@ {d} {d} {s}\n{s}\n", .{ code.len, fsize, marker, code }) catch return failed(a);
    }
    var live = Emitter{ .emit = emit, .cap = emit_cap, .marker = marker };
    defer live.deinit(a);

    // charge CPU from the shell cgroup's cpu.stat (all processes incl. children),
    // falling back to the inner pid's /proc ticks when there is no cgroup
    const cg_cpu0: ?u64 = if (s.cg) |cg| Pool.cgCpuUsec(cg) else null;
    const cpu0 = cpuTicks(s.inner_pid);
    const sent = sendAll(p, &s.child, framed.items, deadline);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var err: std.ArrayList(u8) = .empty;
    defer err.deinit(a);
    var truncated = false;
    var timed_out = false;
    var quota_hit = false;
    var cpu_hit = false;
    var died = !sent;
    var exit_code: i32 = 128 + 9;
    var have_rc = false;

    if (sent) pump: {
        var fds = [2]libc.pollfd{
            .{ .fd = s.child.stdout.?.handle, .events = libc.POLL.IN, .revents = 0 },
            .{ .fd = s.child.stderr.?.handle, .events = libc.POLL.IN, .revents = 0 },
        };
        var out_eof = false;
        var err_eof = false;
        var search_from: usize = 0;
        // stdout past the cap is discarded but still scanned: the marker search
        // must not stop at the cap (a big-output command would wait out the wall).
        var tail: [128]u8 = undefined; // last-bytes tail for cross-chunk marker search
        var tail_len: usize = 0;
        var chunk: [65536]u8 = undefined;
        var next_check: i64 = p.nowMs();
        while (true) {
            if (have_rc) break :pump; // found in a discarded (past-cap) chunk
            if (std.mem.indexOf(u8, out.items[search_from..], marker)) |at0| {
                const at = search_from + at0;
                const rest = out.items[at + marker.len ..];
                if (std.mem.indexOfScalar(u8, rest, '\n')) |nl| {
                    exit_code = std.fmt.parseInt(i32, rest[0..nl], 10) catch 0;
                    have_rc = true;
                    var end = at;
                    if (end > 0 and out.items[end - 1] == '\n') end -= 1; // our separator
                    if (end > limits.output_bytes) truncated = true;
                    out.shrinkRetainingCapacity(end);
                    break :pump;
                }
                // the rc digits are still in flight: fall through and read more
            }
            if (!have_rc and out.items.len > limits.output_bytes) {
                // past the cap: keep the first output_bytes (the returned stdout)
                // and scan the rest in a tail; the marker search continues past
                // the cap in the discard path below
                truncated = true;
                const keep = @min(out.items.len, marker.len + 64);
                std.mem.copyForwards(u8, &tail, out.items[out.items.len - keep ..]);
                tail_len = keep;
                search_from = 0;
            } else {
                search_from = out.items.len -| (marker.len + 64);
            }
            if (out_eof and err_eof) {
                died = true;
                break :pump;
            }
            const now = p.nowMs();
            if (now >= deadline) {
                timed_out = true;
                break :pump;
            }
            if (now >= next_check) {
                next_check = now + 50;
                if (cpu_hit) break :pump;
                if (cg_cpu0) |c0| {
                    if (s.cg) |cg| if (Pool.cgCpuUsec(cg)) |c1| {
                        const used_s = @as(f64, @floatFromInt(c1 -| c0)) / 1e6;
                        if (used_s >= @as(f64, @floatFromInt(limits.cpu_s))) cpu_hit = true;
                    };
                } else if (cpu0) |c0| if (cpuTicks(s.inner_pid)) |c1| {
                    const used_s = @as(f64, @floatFromInt(c1 -| c0)) / ticksPerSec();
                    if (used_s >= @as(f64, @floatFromInt(limits.cpu_s))) cpu_hit = true;
                };
                if (cpu_hit) break :pump;
                if (limits.quota_bytes > 0) {
                    var qa = std.heap.ArenaAllocator.init(a);
                    defer qa.deinit();
                    var c2 = false;
                    if (ws.snapshotCut(qa.allocator(), io, s.work, &c2) catch null) |snap| {
                        const u = ws.usage(snap, c2);
                        if (u >= limits.quota_bytes and u > used) {
                            quota_hit = true;
                            break :pump;
                        }
                    }
                }
            }
            if (libc.poll(&fds, fds.len, 50) < 0) continue;
            for (fds[0..2], [2]*std.ArrayList(u8){ &out, &err }) |*pf, list| {
                if (pf.fd < 0 or pf.revents == 0) continue;
                const n = libc.read(pf.fd, &chunk, chunk.len);
                if (n <= 0) {
                    pf.fd = -1;
                    if (list == &out) out_eof = true else err_eof = true;
                    continue;
                }
                if (list == &out and list.items.len >= limits.output_bytes) {
                    // past the cap: discard, but keep scanning for the marker in
                    // the kept tail plus this chunk (marker can straddle reads)
                    truncated = true;
                    var probe_buf: [65536 + 128]u8 = undefined;
                    @memcpy(probe_buf[0..tail_len], tail[0..tail_len]);
                    @memcpy(probe_buf[tail_len..][0..@intCast(n)], chunk[0..@intCast(n)]);
                    const probe = probe_buf[0 .. tail_len + @as(usize, @intCast(n))];
                    live.push(a, chunk[0..@intCast(n)]); // scanned below; emit stops at its cap
                    if (std.mem.indexOf(u8, probe, marker)) |at0| {
                        const after = probe[at0 + marker.len ..];
                        if (std.mem.indexOfScalar(u8, after, '\n')) |nl| {
                            exit_code = std.fmt.parseInt(i32, after[0..nl], 10) catch 0;
                            have_rc = true;
                            out.shrinkRetainingCapacity(@min(out.items.len, limits.output_bytes));
                        }
                    } else {
                        const keep = @min(probe.len, marker.len + 64);
                        std.mem.copyForwards(u8, &tail, probe[probe.len - keep ..]);
                        tail_len = keep;
                    }
                    continue;
                }
                const room = limits.output_bytes + (64 << 20) -| list.items.len;
                const k = @min(room, @as(usize, @intCast(n)));
                list.appendSlice(a, chunk[0..k]) catch {};
                if (k < n) truncated = true;
                if (list == &out) live.push(a, chunk[0..k]);
            }
        }
    }
    if (timed_out or quota_hit or cpu_hit or died) {
        // the shell is suspect (or gone): kill it whole; run() replaces it. Give a
        // just-exited shell a grace first so its real exit code survives (137 otherwise).
        var ch = s.child;
        if (ch.id != null and !childExitedWait(io, ch.id.?, 200)) ch.kill(io);
        s.child = ch;
        if (ch.id == null) s.reaped = true;
        died = true;
    }
    if (have_rc and !died) {
        // healthy shell, but background jobs belong to this command: kill leftovers
        // now so they cannot eat the next call or escape the charge (see Pool.killLeftovers).
        Pool.killLeftovers(p, s);
        p.noteIdleCpu(s);
        // a healthy shell: give stderr a brief grace to land, then we are done
        var grace = p.nowMs() + 2;
        while (p.nowMs() < grace) {
            const before_len = err.items.len;
            drainStderr(p, s, a, &err, limits.output_bytes + (64 << 20));
            if (err.items.len > before_len) grace = p.nowMs() + 2;
        }
    }
    if (!have_rc and !s.reaped) {
        const term: std.process.Child.Term = blk: {
            if (s.child.id == null) break :blk std.process.Child.Term{ .exited = @intCast(@min(@max(exit_code, 0), 255)) };
            break :blk s.child.wait(io) catch .{ .exited = 0 };
        };
        switch (term) {
            .exited => |c| exit_code = c,
            .signal => |sg| exit_code = 128 + @as(i32, @intCast(@backingInt(sg))),
            else => {},
        }
        s.reaped = true;
    }
    if (out.items.len > limits.output_bytes) {
        truncated = true;
        out.shrinkRetainingCapacity(limits.output_bytes);
    }
    if (err.items.len > limits.output_bytes) {
        truncated = true;
        err.shrinkRetainingCapacity(limits.output_bytes);
    }
    const sig: i32 = if (exit_code > 128) exit_code - 128 else 0;
    const xcpu = sig == @backingInt(std.posix.SIG.XCPU);
    const oom = !timed_out and !cpu_hit and !xcpu and (sig == 9 or sig == 11 or sig == 6 or sig == 7 or
        (exit_code != 0 and (std.mem.indexOf(u8, err.items, "MemoryError") != null or
            std.mem.indexOf(u8, err.items, "Cannot allocate memory") != null or
            std.mem.indexOf(u8, err.items, "out of memory") != null)));
    const files = ws.changed(a, io, s.work, before, limits.files_bytes) catch &.{};
    var after_arena = std.heap.ArenaAllocator.init(a);
    defer after_arena.deinit();
    var cut2 = cut;
    const after = ws.snapshotCut(after_arena.allocator(), io, s.work, &cut2) catch before;
    const full = quota_hit or (limits.quota_bytes > 0 and (used >= limits.quota_bytes or ws.usage(after, cut2) >= limits.quota_bytes));
    live.finish(out.items);
    return .{
        .died = died,
        .emitted = live.fed,
        .died_before_output = died and !have_rc and out.items.len == 0 and err.items.len == 0 and !timed_out and !cpu_hit and !quota_hit,
        .result = .{
            .stdout = owned(a, out.items),
            .stderr = owned(a, err.items),
            .exit_code = exit_code,
            .files = @constCast(files),
            .ms = @intCast(@max(0, p.nowMs() - t0)),
            .timed_out = timed_out or cpu_hit or xcpu,
            .killed_oom = oom,
            .truncated = truncated,
            .quota_full = full,
            .scoped = s.cg != null,
        },
    };
}

/// After the marker: stderr written just before it may still sit in the pipe.
fn drainStderr(p: *Pool, s: *Shell, a: std.mem.Allocator, err: *std.ArrayList(u8), cap: usize) void {
    _ = p;
    const fd = s.child.stderr.?.handle;
    var chunk: [65536]u8 = undefined;
    var pf = [1]libc.pollfd{.{ .fd = fd, .events = libc.POLL.IN, .revents = 0 }};
    if (libc.poll(&pf, 1, 0) <= 0) return;
    const n = libc.read(fd, &chunk, chunk.len);
    if (n <= 0) return;
    const k = @min(cap -| err.items.len, @as(usize, @intCast(n)));
    err.appendSlice(a, chunk[0..k]) catch return;
}

/// Nonblocking write of `bytes` to the shell's stdin by `deadline` (ms, pool clock).
fn sendAll(p: *Pool, child: *std.process.Child, bytes: []const u8, deadline: i64) bool {
    const fd = child.stdin.?.handle;
    const fl = libc.fcntl(fd, libc.F.GETFL, @as(c_int, 0));
    if (fl >= 0) _ = libc.fcntl(fd, libc.F.SETFL, fl | @as(c_int, @bitCast(libc.O{ .NONBLOCK = true })));
    var off: usize = 0;
    while (off < bytes.len) {
        const n = libc.write(fd, bytes[off..].ptr, bytes.len - off);
        if (n < 0 and libc.errno(n) == .AGAIN) {
            const left = deadline - p.nowMs();
            if (left <= 0) return false;
            var pf = [1]libc.pollfd{.{ .fd = fd, .events = libc.POLL.OUT, .revents = 0 }};
            _ = libc.poll(&pf, 1, @intCast(@min(left, 1000)));
            continue;
        }
        if (n < 0 and libc.errno(n) == .INTR) continue;
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

/// The python driver (guest /code/driver.py): length-framed code off fd 0 (unbuffered,
/// so no read-ahead), cwd/env/globals persist, each run's fd 0 is /dev/null and its
/// stdout/stderr are captured, then the marker line. A SystemExit is the run's code,
/// not the driver's. Code that writes fd 1 itself lands before the captured print
/// output (both still reach the caller).
const py_driver =
    \\import io, os, resource, sys, traceback
    \\g = {"__name__": "__main__", "__file__": "<run_code>"}
    \\null_in = os.open("/dev/null", os.O_RDONLY)
    \\saved_in = os.dup(0)
    \\def readn(n):
    \\    data = b""
    \\    while len(data) < n:
    \\        chunk = os.read(0, n - len(data))
    \\        if not chunk:
    \\            return None
    \\        data += chunk
    \\    return data
    \\def _one(marker, data, gg, null_in, saved_in, fsize):
    \\    # the whole run; marker is a parameter, so __main__ has no marker attribute
    \\    try:
    \\        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
    \\    except (ValueError, OSError):
    \\        pass
    \\    os.dup2(null_in, 0)
    \\    out_buf, err_buf = io.StringIO(), io.StringIO()
    \\    real_out, real_err = sys.stdout, sys.stderr
    \\    sys.stdin = io.StringIO("")
    \\    sys.stdout, sys.stderr = out_buf, err_buf
    \\    rc = 0
    \\    try:
    \\        exec(compile(data.decode(), "<run_code>", "exec"), gg, gg)
    \\    except SystemExit as e:
    \\        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    \\    except BaseException:
    \\        rc = 1
    \\        traceback.print_exc(file=err_buf)
    \\    finally:
    \\        try:
    \\            sys.stdout.flush(); sys.stderr.flush()
    \\        except Exception:
    \\            pass
    \\        sys.stdout, sys.stderr = real_out, real_err
    \\        os.dup2(saved_in, 0)
    \\    os.write(1, out_buf.getvalue().encode())
    \\    os.write(2, err_buf.getvalue().encode())
    \\    os.write(1, ("\n" + marker + str(rc) + "\n").encode())
    \\def main():
    \\    while True:
    \\        hdr = b""
    \\        while not hdr.endswith(b"\n"):
    \\            chunk = os.read(0, 1)
    \\            if not chunk:
    \\                sys.exit(0)
    \\            hdr += chunk
    \\        parts = hdr.split()
    \\        if len(parts) != 4 or parts[0] != b"#@":
    \\            continue
    \\        n = int(parts[1])
    \\        marker = parts[3].decode()
    \\        data = readn(n)
    \\        if data is None:
    \\            sys.exit(0)
    \\        _one(marker, data, g, null_in, saved_in, int(parts[2]))
    \\main()
;

test {
    _ = @import("warm_test.zig");
}

test "emitter: byte at a time, marker split across writes, cap on a utf-8 boundary" {
    const Sink = struct {
        fn f(ctx: *anyopaque, bytes: []const u8) void {
            const buf: *std.ArrayList(u8) = @ptrCast(@alignCast(ctx));
            buf.appendSlice(std.heap.c_allocator, bytes) catch {};
        }
    };
    const a = std.testing.allocator;
    // marker (33 bytes) fed one byte at a time: never reaches the sink;
    // the separator newline before it is ours and is dropped too
    {
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(std.heap.c_allocator);
        var e = Emitter{ .emit = .{ .ctx = &got, .f = Sink.f }, .cap = 1 << 20, .marker = "0123456789abcdef0123456789abcdef:" };
        defer e.deinit(a);
        for ("hello\n\n0123456789abcdef0123456789abcdef:42\n") |b| e.push(a, &.{b});
        // the command's newline streams; our separator before the marker is
        // dropped and the marker line itself never reaches the sink
        try std.testing.expectEqualStrings("hello\n", got.items);
    }
    // no marker: finish hands back the held tail (the newline push held)
    {
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(std.heap.c_allocator);
        var e = Emitter{ .emit = .{ .ctx = &got, .f = Sink.f }, .cap = 1 << 20, .marker = "0123456789abcdef0123456789abcdef:" };
        defer e.deinit(a);
        for ("ab\nc") |b| e.push(a, &.{b});
        e.finish("ab\nc");
        try std.testing.expectEqualStrings("ab\nc", got.items);
    }
    // multibyte over the cap: cut before the sequence, never inside it
    {
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(std.heap.c_allocator);
        var e = Emitter{ .emit = .{ .ctx = &got, .f = Sink.f }, .cap = 3, .marker = "0123456789abcdef0123456789abcdef:" };
        defer e.deinit(a);
        e.push(a, "ab\xc3\xa9cd\xc3\xa9"); // cap 3 lands on the continuation byte
        try std.testing.expectEqualStrings("ab", got.items);
        e.finish("ab\xc3\xa9cd\xc3\xa9");
        try std.testing.expectEqualStrings("ab", got.items);
    }
    // the cap cut short by a straddling sequence still ends emission: later
    // output is neither streamed (a hole) nor kept in buf (it grew unbounded)
    {
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(std.heap.c_allocator);
        var e = Emitter{ .emit = .{ .ctx = &got, .f = Sink.f }, .cap = 3, .marker = "0123456789abcdef0123456789abcdef:" };
        defer e.deinit(a);
        e.push(a, "ab\xc3\xa9");
        const xs: [1024]u8 = @splat('x');
        for (0..64) |_| e.push(a, &xs);
        try std.testing.expectEqualStrings("ab", got.items);
        try std.testing.expectEqual(@as(usize, 0), e.buf.items.len);
    }
}
