//! The sandbox against the real bwrap (skipped when it cannot run here).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const sb = @import("sandbox.zig");
const sf = @import("sandbox_files.zig");
const t = std.testing;

const Ws = struct {
    tmp: t.TmpDir,
    path: []const u8,
    buf: [std.fs.max_path_bytes]u8 = undefined,

    fn init(w: *Ws) !void {
        if (sb.check(t.allocator, t.io)) |why| {
            std.debug.print("sandbox tests skipped: {s}\n", .{why});
            return error.SkipZigTest;
        }
        w.tmp = t.tmpDir(.{});
        w.path = w.buf[0..try w.tmp.dir.realPath(t.io, &w.buf)];
    }

    fn run(w: *Ws, lang: sb.Language, code: []const u8, limits: sb.Limits) !sb.Result {
        return sb.run(t.allocator, t.io, .{ .workspace = w.path, .language = lang, .code = code, .limits = limits });
    }
};

fn has(hay: []const u8, needle: []const u8) bool {
    return std.mem.indexOf(u8, hay, needle) != null;
}

test "sandbox_files: the walk never follows a symlink, even swapped in after snapshot" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest; // renameat2 (RENAME_EXCHANGE) is Linux's
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "outside");
    try tmp.dir.createDirPath(t.io, "root/sub");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "outside/f", .data = "outside secret" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "root/sub/keep", .data = "keep" });

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = root_buf[0..try tmp.dir.realPath(t.io, &root_buf)];
    const root = try std.fmt.allocPrint(t.allocator, "{s}/root", .{base});
    defer t.allocator.free(root);
    const outside = try std.fmt.allocPrint(t.allocator, "{s}/outside", .{base});
    defer t.allocator.free(outside);
    var root_dir = try std.Io.Dir.cwd().openDir(t.io, root, .{ .iterate = true });
    defer root_dir.close(t.io);
    try root_dir.symLink(t.io, outside, "sub_link", .{});
    // sub is a symlink to the outside dir from the start: snapshot must not see sub/f
    try root_dir.deleteTree(t.io, "sub");
    try root_dir.symLink(t.io, outside, "sub", .{});
    var sarena = std.heap.ArenaAllocator.init(t.allocator);
    defer sarena.deinit();
    const snap = try sf.snapshot(sarena.allocator(), t.io, root);
    if (snap.contains("sub/f")) return error.OutsideLeak;

    // sub is a real dir at snapshot, then swapped for the symlink before changed()
    try root_dir.deleteTree(t.io, "sub");
    try root_dir.createDirPath(t.io, "sub");
    try root_dir.writeFile(t.io, .{ .sub_path = "sub/keep", .data = "keep" });
    const before = try sf.snapshot(sarena.allocator(), t.io, root);
    // swap the real dir for the symlink atomically, between snapshot and changed
    {
        var nb: [256:0]u8 = undefined;
        @memcpy(nb[0.."sub".len], "sub");
        nb["sub".len] = 0;
        var lb: [256:0]u8 = undefined;
        @memcpy(lb[0.."sub_link".len], "sub_link");
        lb["sub_link".len] = 0;
        const rc = std.os.linux.renameat2(root_dir.handle, &nb, root_dir.handle, &lb, .{ .EXCHANGE = true });
        try t.expect(std.os.linux.errno(rc) == .SUCCESS);
    }
    const ch = try sf.changed(t.allocator, t.io, root, before, 1 << 20);
    defer sf.freeFiles(t.allocator, ch);
    for (ch) |f| {
        if (std.mem.eql(u8, f.name, "sub/f") or has(f.bytes, "outside secret")) return error.OutsideLeak;
    }

    // race: a thread flips sub <-> sub_link (symlink -> outside) while we snapshot;
    // following the link at enter time would put sub/f (14 B, the outside size) in the map
    try root_dir.writeFile(t.io, .{ .sub_path = "sub_link/f", .data = "inside!" });
    // many entries first, so a walk lasts long enough for the flip to land mid-walk
    try root_dir.createDirPath(t.io, "pad");
    for (0..4000) |i| try root_dir.writeFile(t.io, .{ .sub_path = try std.fmt.allocPrint(sarena.allocator(), "pad/f{d}", .{i}), .data = "x" });
    const Flip = struct {
        stop: *std.atomic.Value(bool),
        fd: std.c.fd_t,
        fn run(self: @This()) void {
            var nb: [256:0]u8 = undefined;
            @memcpy(nb[0.."sub".len], "sub");
            nb["sub".len] = 0;
            var lb: [256:0]u8 = undefined;
            @memcpy(lb[0.."sub_link".len], "sub_link");
            lb["sub_link".len] = 0;
            while (!self.stop.load(.acquire)) {
                _ = std.os.linux.renameat2(self.fd, &nb, self.fd, &lb, .{ .EXCHANGE = true });
            }
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const th = try std.Thread.spawn(.{}, Flip.run, .{Flip{ .stop = &stop, .fd = root_dir.handle }});
    defer th.join();
    defer stop.store(true, .release);
    for (0..60) |_| {
        var s2 = try sf.snapshot(sarena.allocator(), t.io, root);
        defer s2.deinit(sarena.allocator());
        var it2 = s2.iterator();
        while (it2.next()) |kv| {
            if ((std.mem.eql(u8, kv.key_ptr.*, "sub/f") or std.mem.eql(u8, kv.key_ptr.*, "sub_link/f")) and kv.value_ptr.size == "outside secret".len) return error.OutsideLeak;
        }
    }
}

test "sandbox_files: a same-size rewrite with its mtime restored still shows in changed" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a.txt", .data = "old!" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    var sarena = std.heap.ArenaAllocator.init(t.allocator);
    defer sarena.deinit();
    const before = try sf.snapshot(sarena.allocator(), t.io, root);
    const st0 = try tmp.dir.statFile(t.io, "a.txt", .{});
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a.txt", .data = "new!" });
    const apath = try std.fs.path.join(t.allocator, &.{ root, "a.txt" });
    defer t.allocator.free(apath);
    var f = try std.Io.Dir.openFileAbsolute(t.io, apath, .{});
    defer f.close(t.io);
    try f.setTimestamps(t.io, .{ .access_timestamp = if (st0.atime) |at| .{ .new = at } else .unchanged, .modify_timestamp = .{ .new = st0.mtime } });
    const ch = try sf.changed(t.allocator, t.io, root, before, 1 << 20);
    defer sf.freeFiles(t.allocator, ch);
    try t.expectEqual(@as(usize, 1), ch.len);
    try t.expectEqualStrings("a.txt", ch[0].name);
    try t.expectEqualStrings("new!", ch[0].bytes);
}

fn fdCount() !usize {
    var d = try std.Io.Dir.cwd().openDir(t.io, "/proc/self/fd", .{ .iterate = true });
    defer d.close(t.io);
    var n: usize = 0;
    var it = d.iterate();
    while (try it.next(t.io)) |_| n += 1;
    return n - 1; // not counting `d` itself
}

test "sandbox_files: a cut walk leaks no directory fds" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // many small subdirs (empty files are cheap, hardlinks hit btrfs's 64k cap):
    // >max_walk entries, so the walk breaks at the limit with dirs still open
    try tmp.dir.createDirPath(t.io, "a");
    var nb: [32]u8 = undefined;
    var fb: [32]u8 = undefined;
    for (0..200) |d| {
        const dn = try std.fmt.bufPrint(&nb, "a/d{d}", .{d});
        try tmp.dir.createDirPath(t.io, dn);
        for (0..600) |i| {
            const fnm = try std.fmt.bufPrint(&fb, "{s}/f{d}", .{ dn, i });
            try tmp.dir.writeFile(t.io, .{ .sub_path = fnm, .data = "x" });
        }
    }
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    var sarena = std.heap.ArenaAllocator.init(t.allocator);
    defer sarena.deinit();
    const before_fds = try fdCount();
    var cut = false;
    _ = try sf.snapshotCut(sarena.allocator(), t.io, root, &cut);
    try t.expect(cut);
    try t.expectEqual(before_fds, try fdCount());
}

test "sandbox: hello in python and bash" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var p = try w.run(.python, "print('hello', 6*7)", .{});
    defer p.deinit(t.allocator);
    try t.expectEqualStrings("hello 42\n", p.stdout);
    try t.expectEqual(@as(i32, 0), p.exit_code);
    var b = try w.run(.bash, "echo hi; echo oops >&2; exit 3", .{});
    defer b.deinit(t.allocator);
    try t.expectEqualStrings("hi\n", b.stdout);
    try t.expectEqualStrings("oops\n", b.stderr);
    try t.expectEqual(@as(i32, 3), b.exit_code);
    try t.expect(!b.timed_out and !b.killed_oom and b.files.len == 0);
}

test "sandbox: no network, not even the host's loopback" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    // a listener on the host's 127.0.0.1
    const fd = libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
    defer _ = libc.close(fd);
    var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    try t.expect(libc.bind(fd, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) == 0);
    try t.expect(libc.listen(fd, 1) == 0);
    var len: libc.socklen_t = @sizeOf(libc.sockaddr.in);
    _ = libc.getsockname(fd, @ptrCast(&addr), &len);
    const code = try std.fmt.allocPrint(t.allocator,
        \\import socket
        \\for host, port in (("1.1.1.1", 53), ("127.0.0.1", {d})):
        \\    s = socket.socket(); s.settimeout(2)
        \\    try: s.connect((host, port)); print("connected", host)
        \\    except OSError as e: print("refused", host)
    , .{std.mem.bigToNative(u16, addr.port)});
    defer t.allocator.free(code);
    var r = try w.run(.python, code, .{});
    defer r.deinit(t.allocator);
    try t.expectEqualStrings("refused 1.1.1.1\nrefused 127.0.0.1\n", r.stdout);
}

test "sandbox: no $HOME, ~/.zinc or other files; the workspace is writable and reported" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    const home = std.mem.span(libc.getenv("HOME") orelse "/root");
    const code = try std.fmt.allocPrint(t.allocator,
        \\import os
        \\print("env", "HOME=" in open("/proc/1/environ").read())
        \\for p in ("{s}", "{s}/.zinc", "/etc/passwd", "/home", "/root", "/var", "/run"):
        \\    print(p, os.path.exists(p))
        \\open("out.txt", "w").write("made here")
        \\os.makedirs("sub", exist_ok=True); open("sub/b.bin", "wb").write(b"\x00\x01")
        \\os.symlink("{s}/.bashrc", "link")
        \\try: open("/usr/evil", "w")
        \\except OSError: print("usr read-only")
    , .{ home, home, home });
    defer t.allocator.free(code);
    try w.tmp.dir.writeFile(t.io, .{ .sub_path = "old.txt", .data = "untouched" });
    var r = try w.run(.python, code, .{});
    defer r.deinit(t.allocator);
    try t.expectEqualStrings("", r.stderr);
    var lines = std.mem.splitScalar(u8, r.stdout, '\n');
    try t.expectEqualStrings("env False", lines.next().?); // bwrap (pid 1) got none of our env
    for (0..7) |_| try t.expect(std.mem.endsWith(u8, lines.next().?, " False"));
    try t.expectEqualStrings("usr read-only", lines.next().?);
    try t.expectEqual(@as(usize, 2), r.files.len); // not old.txt, not the symlink
    for (r.files) |f| {
        if (std.mem.eql(u8, f.name, "out.txt")) try t.expectEqualStrings("made here", f.bytes) else {
            try t.expectEqualStrings("sub/b.bin", f.name);
            try t.expectEqualSlices(u8, "\x00\x01", f.bytes);
        }
    }
}

test "sandbox: an endless loop times out and the whole namespace dies" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var r = try w.run(.bash, "(while :; do echo x >> tick; sleep 0.05; done) & while :; do :; done", .{ .wall_ms = 1500 });
    defer r.deinit(t.allocator);
    try t.expect(r.timed_out and !r.killed_oom);
    try t.expect(r.ms >= 1500 and r.ms < 15_000); // the kill is prompt; a loaded box is slow to reap
    const s1 = (try w.tmp.dir.statFile(t.io, "tick", .{})).size;
    try std.Io.sleep(t.io, .fromMilliseconds(400), .awake);
    try t.expectEqual(s1, (try w.tmp.dir.statFile(t.io, "tick", .{})).size);
    // the CPU limit also ends it: well before the wall clock (1 s of CPU can take many
    // seconds of wall time on a busy machine at nice 19)
    var c = try w.run(.python, "while True: pass", .{ .cpu_s = 1, .wall_ms = 120_000 });
    defer c.deinit(t.allocator);
    try t.expect(c.timed_out and c.ms < 60_000);
}

test "sandbox: a fork bomb is contained" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var r = try w.run(.bash, "f(){ f|f& }; f; sleep 1; echo survived", .{ .procs = 32, .wall_ms = 10_000 });
    defer r.deinit(t.allocator);
    try t.expect(!r.timed_out);
    try t.expect(has(r.stderr, "fork") or has(r.stderr, "Resource temporarily unavailable"));
    var h = try w.run(.bash, "echo fine", .{});
    defer h.deinit(t.allocator);
    try t.expectEqualStrings("fine\n", h.stdout);
}

test "sandbox: a memory hog is stopped; large output is cut" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var m = try w.run(.python, "x = bytearray(3 << 30)", .{ .mem_bytes = 512 << 20 });
    defer m.deinit(t.allocator);
    try t.expect(m.killed_oom and !m.timed_out and m.exit_code != 0);
    var o = try w.run(.python, "import sys\nsys.stdout.write('x' * 1000000)\nprint('done', file=sys.stderr)", .{ .output_bytes = 1000 });
    defer o.deinit(t.allocator);
    try t.expect(o.truncated and o.exit_code == 0);
    try t.expectEqual(@as(usize, 1000), o.stdout.len);
    try t.expectEqualStrings("done\n", o.stderr);
}

test "sandbox: workspace ids cannot escape" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const p = try sb.workspaceDir(t.allocator, t.io, base, "conv-1_a");
    defer t.allocator.free(p);
    try t.expectEqualStrings("conv-1_a", std.fs.path.basename(p));
    try t.expectEqualStrings("workspaces", std.fs.path.basename(std.fs.path.dirname(p).?));
    try tmp.dir.access(t.io, "workspaces/conv-1_a", .{});
    for ([_][]const u8{ "", "..", "../x", "a/b", "a b" }) |bad|
        try t.expectError(error.BadConversationId, sb.workspaceDir(t.allocator, t.io, base, bad));
}

test "sandbox: an unreadable dir in the workspace does not break this or later runs" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var r = try w.run(.bash, "mkdir d && echo x > d/f && chmod 000 d && echo ok > top", .{});
    defer r.deinit(t.allocator);
    try t.expectEqual(@as(i32, 0), r.exit_code);
    try t.expectEqual(@as(usize, 1), r.files.len);
    try t.expectEqualStrings("top", r.files[0].name);
    var again = try w.run(.bash, "chmod 700 d; cat d/f", .{});
    defer again.deinit(t.allocator);
    try t.expectEqualStrings("x\n", again.stdout);
}

test "sandbox: the quota is enforced during a run, not only after" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    const L: sb.Limits = .{ .quota_bytes = 4 << 20, .wall_ms = 60_000 };
    var r = try w.run(.bash, "for i in $(seq 1 200); do head -c 1048576 /dev/urandom > f$i; sleep 0.01; done", L);
    defer r.deinit(t.allocator);
    // measure the workspace on the host (a fresh handle: the TmpDir's may be spent)
    var total: u64 = 0;
    var n: usize = 0;
    {
        var d = try std.Io.Dir.cwd().openDir(t.io, w.path, .{ .iterate = true });
        defer d.close(t.io);
        var it = d.iterate();
        while (try it.next(t.io)) |e| {
            if (e.kind != .file) continue;
            total += (try d.statFile(t.io, e.name, .{})).size;
            n += 1;
        }
    }
    std.debug.print("quota test: {d} files, {d} bytes on disk, exit {d}\n", .{ n, total, r.exit_code });
    try t.expect(r.quota_full);
    try t.expect(total < 16 << 20);
    try t.expect(r.exit_code != 0 or n < 200);
}

test "sandbox: fallocate is refused (EOPNOTSUPP)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var r = try w.run(.bash, "command -v fallocate >/dev/null || { echo missing; exit 42; }; fallocate -l 4M g1 && echo ok", .{});
    defer r.deinit(t.allocator);
    if (r.exit_code == 42) return error.SkipZigTest;
    try t.expect(r.exit_code != 0);
    try t.expect(!has(r.stdout, "ok"));
}

test "sandbox: seccomp refuses namespaces, io_uring, keyrings, bpf, perf, ptrace, mount" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var r = try w.run(.python,
        \\import ctypes, os, platform
        \\libc = ctypes.CDLL(None, use_errno=True)
        \\x86 = platform.machine() == "x86_64"
        \\calls = {"unshare": (272 if x86 else 97, 0x10000000), "io_uring_setup": (425, 1, 0),
        \\  "keyctl": (250 if x86 else 219, 0, 0), "bpf": (321 if x86 else 280, 0, 0, 0),
        \\  "perf_event_open": (298 if x86 else 241, 0, 0, -1, -1, 0), "ptrace": (101 if x86 else 117, 0),
        \\  "mount": (165 if x86 else 40, 0, 0, 0, 0, 0), "clone": (56 if x86 else 220, 0x10000000 | 17, 0, 0, 0, 0)}
        \\for name, (nr, *args) in calls.items():
        \\    ret = libc.syscall(nr, *[ctypes.c_long(a) for a in args])
        \\    if ret == 0 and name == "clone": os._exit(0)
        \\    print(name, ret, ctypes.get_errno())
        \\pid = os.fork()
        \\if pid == 0: os._exit(7)
        \\print("fork", os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
    , .{});
    defer r.deinit(t.allocator);
    try t.expectEqualStrings("", r.stderr);
    var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, r.stdout, "\n"), '\n');
    for (0..8) |_| try t.expect(std.mem.endsWith(u8, lines.next().?, " -1 1")); // EPERM
    try t.expectEqualStrings("fork 7", lines.next().?);
}

test "sandbox: the user scope caps memory across many processes" {
    if (libc.getenv("ZINC_OOM_TESTS") == null) return error.SkipZigTest; // a real OOM kill: final gate only
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    if (!sb.scoped(t.allocator, t.io)) {
        std.debug.print("scope test skipped: no systemd user manager\n", .{});
        return error.SkipZigTest;
    }
    // 4 x 40 MiB, each under its own 1 GiB RLIMIT_AS; the scope allows 96 MiB in all
    // (kept small: the kernel logs a memory cgroup OOM kill each run)
    var r = try w.run(.bash, "for i in 1 2 3 4; do python3 -c 'import time; b = b\"x\" * (40 << 20); print(\"held\", flush=True); time.sleep(1)' & done; wait", .{ .mem_bytes = 1 << 30, .scope_mem_bytes = 96 << 20, .wall_ms = 20_000 });
    defer r.deinit(t.allocator);
    try t.expect(r.scoped);
    try t.expect(std.mem.count(u8, r.stdout, "held") <= 2);
}

test "sandbox: the workspace quota stops writes until files are removed" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    const L: sb.Limits = .{ .quota_bytes = 1 << 20 };
    var big = try w.run(.python, "open('big', 'wb').write(b'x' * (2 << 20))", L);
    defer big.deinit(t.allocator);
    try t.expect(big.exit_code != 0);
    try t.expect((try w.tmp.dir.statFile(t.io, "big", .{})).size <= 1 << 20);
    try w.tmp.dir.deleteFile(t.io, "big");
    // a pause after each file: the quota is re-measured every 50 ms, and three quick writes could finish
    // (exit 0) before the first measurement, so the test raced the clock under load (2026-12-09)
    var three = try w.run(.python, "import time\nfor i in range(3):\n    open(f'f{i}', 'wb').write(b'x' * 600_000)\n    time.sleep(0.5)", L);
    defer three.deinit(t.allocator);
    try t.expect(three.exit_code != 0 and three.quota_full); // killed mid-run, past the quota
    var more = try w.run(.bash, "echo x > g", L);
    defer more.deinit(t.allocator);
    try t.expect(more.exit_code != 0 and more.quota_full);
    var rm = try w.run(.bash, "rm -f f0 f1 f2 g", L); // still allowed: deleting (-f: the kill may come before f2)
    defer rm.deinit(t.allocator);
    try t.expect(rm.exit_code == 0 and rm.quota_full);
    var ok = try w.run(.bash, "echo x > g && echo ok", L);
    defer ok.deinit(t.allocator);
    try t.expectEqualStrings("ok\n", ok.stdout);
    try t.expect(!ok.quota_full);
}
