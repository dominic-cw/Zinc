//! The guided part of `zn wizard` (install.sh runs it): what is set up, what is missing, and
//! the command for each missing piece, run on request. Answers come from /dev/tty, so it
//! works under `curl ... | bash` too.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const pull = @import("pull.zig");
const steps = @import("setup_steps.zig");

const bold = "\x1b[1m";
const dim = "\x1b[2m";
const green = "\x1b[32m";
const yellow = "\x1b[33m";
const cyan = "\x1b[1;36m";
const reset = "\x1b[0m";

/// Prompt answers: the terminal even when stdin is a pipe.
pub const Ask = struct {
    fd: c_int,
    /// A terminal answers (else stdin: EOF means every default).
    tty: bool = false,
    /// --yes: every question takes its default, downloads included.
    auto: bool = false,

    pub fn open() Ask {
        const fd = libc.open("/dev/tty", .{ .ACCMODE = .RDONLY });
        return .{ .fd = if (fd >= 0) fd else 0, .tty = fd >= 0 };
    }

    /// One line (pasted or piped answers arrive together: read up to the newline only).
    pub fn line(self: Ask, buf: []u8) []const u8 {
        if (self.auto) return "";
        var n: usize = 0;
        while (n < buf.len) {
            var ch: u8 = 0;
            if (libc.read(self.fd, @ptrCast(&ch), 1) != 1 or ch == '\n') break;
            buf[n] = ch;
            n += 1;
        }
        return std.mem.trim(u8, buf[0..n], " \t\r");
    }

    /// y/n with a default for Enter.
    pub fn yes(self: Ask, out: *std.Io.Writer, q: []const u8, default: bool) !bool {
        if (self.auto) {
            try out.print("{s} yes (--yes)\n", .{q});
            return true;
        }
        try out.print("{s} [{s}]: ", .{ q, if (default) "Y/n" else "y/N" });
        try out.flush();
        var buf: [16]u8 = undefined;
        return decide(self.auto, self.line(&buf), default);
    }

    /// A download/compile gate: only a typed `y` (or --yes) proceeds. Enter, EOF
    /// and a --yes-less non-terminal never start a large download or a long compile.
    pub fn download(self: Ask, out: *std.Io.Writer, q: []const u8) !bool {
        if (self.auto) {
            try out.print("{s} yes (--yes)\n", .{q});
            return true;
        }
        try out.print("{s} [y/N]: ", .{q});
        try out.flush();
        var buf: [16]u8 = undefined;
        return setupDecision(self.auto, self.line(&buf));
    }
};

/// Pure answer for a plain y/n question: --yes always yes, else the typed
/// answer, else (Enter/EOF) `default`.
pub fn decide(auto: bool, answer: []const u8, default: bool) bool {
    if (auto) return true;
    if (answer.len == 0) return default;
    return answer[0] == 'y' or answer[0] == 'Y';
}

/// Pure answer for a download/compile gate: --yes, or a typed `y` only.
/// Enter and EOF (including a --yes-less non-terminal at EOF) mean No.
pub fn setupDecision(auto: bool, answer: []const u8) bool {
    if (auto) return true;
    return answer.len > 0 and (answer[0] == 'y' or answer[0] == 'Y');
}

test "setupDecision: download gates need --yes or a typed y" {
    // --yes downloads without asking (even on an empty/EOF answer)
    try std.testing.expect(setupDecision(true, ""));
    try std.testing.expect(setupDecision(true, "n"));
    // typed yes proceeds, on a terminal or a pipe alike
    try std.testing.expect(setupDecision(false, "y"));
    try std.testing.expect(setupDecision(false, "Y"));
    try std.testing.expect(setupDecision(false, "yes"));
    // Enter, EOF and an explicit no never download/compile
    try std.testing.expect(!setupDecision(false, ""));
    try std.testing.expect(!setupDecision(false, "n"));
    try std.testing.expect(!setupDecision(false, "no"));
    // the plain-question default still honours Enter/EOF when the default is yes
    try std.testing.expect(decide(false, "", true));
    try std.testing.expect(!decide(false, "", false));
    try std.testing.expect(decide(true, "", false));
    try std.testing.expect(!decide(false, "n", true));
}

pub const Paths = struct {
    home: []const u8,
    model: []const u8,
    experts: []const u8,
    imatrix: []const u8,
    mtp: []const u8,

    pub fn init(a: std.mem.Allocator, home: []const u8) !Paths {
        return .{
            .home = home,
            .model = try std.fmt.allocPrint(a, "{s}/models/raw", .{home}),
            .experts = try std.fmt.allocPrint(a, "{s}/models/experts.q4x", .{home}),
            .imatrix = try std.fmt.allocPrint(a, "{s}/imatrix.cal", .{home}),
            .mtp = try std.fmt.allocPrint(a, "{s}/models/mtp.safetensors", .{home}),
        };
    }
};

fn exists(io: std.Io, path: []const u8) bool {
    _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return true;
}

fn freeDiskGib(path: []const u8) f64 {
    var buf: [512]u8 = undefined;
    if (path.len >= buf.len) return 0;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    const z: [*:0]const u8 = buf[0..path.len :0];
    if (!@import("../sys/os.zig").linux) return @as(f64, @floatFromInt(@import("../sys/os.zig").freeBytes(z))) / (1 << 30);
    // struct statfs on 64-bit Linux: f_bsize is word 1, f_bavail word 4
    var st: [16]u64 = @splat(0);
    if (std.os.linux.errno(std.os.linux.syscall2(.statfs, @intFromPtr(z), @intFromPtr(&st))) != .SUCCESS) return 0;
    return @as(f64, @floatFromInt(st[4])) * @as(f64, @floatFromInt(st[1])) / (1 << 30);
}

/// Pure PATH lookup: split on `delim`, join with `sep`, try `name` (and on Windows-style
/// `;`/`\\` paths also `name.exe` / `name.cmd`) through `exists`.
fn pathHas(path_env: []const u8, delim: u8, sep: u8, name: []const u8, exists_fn: *const fn ([]const u8) bool) bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var it = std.mem.tokenizeScalar(u8, path_env, delim);
    while (it.next()) |d| {
        const p = std.fmt.bufPrint(&buf, "{s}{c}{s}", .{ d, sep, name }) catch continue;
        if (exists_fn(p)) return true;
        if (delim != ';') continue;
        const p2 = std.fmt.bufPrint(&buf, "{s}{c}{s}.exe", .{ d, sep, name }) catch continue;
        if (exists_fn(p2)) return true;
        const p3 = std.fmt.bufPrint(&buf, "{s}{c}{s}.cmd", .{ d, sep, name }) catch continue;
        if (exists_fn(p3)) return true;
    }
    return false;
}

fn onPath(a: std.mem.Allocator, name: []const u8) bool {
    _ = a;
    const path = std.mem.span(libc.getenv("PATH") orelse return false);
    const Exe = struct {
        fn exe(p: []const u8) bool {
            var b: [std.fs.max_path_bytes]u8 = undefined;
            const z = std.fmt.bufPrintSentinel(&b, "{s}", .{p}, 0) catch return false;
            return libc.access(z, libc.X_OK) == 0;
        }
    };
    return pathHas(path, std.fs.path.delimiter, std.fs.path.sep, name, &Exe.exe);
}

/// The Memory-section lines for an OS/RAM size, as one text block (no trailing newline).
fn memoryText(os: std.Target.Os.Tag, total_ram: u64, memlock: u64) []const u8 {
    if (os == .windows) return "ZINC_MLOCK=1 locks the experts with VirtualLock instead (needs the RAM free)";
    if (os == .macos) return "no mlock on macOS: the experts stay file-mapped";
    if (@import("../engine/ram_budget.zig").autoLite(total_ram) != null) return "experts tiered: the hottest part in RAM, the rest read from the file";
    if (memlock >= 16 << 30) return "the memlock limit is high enough to lock the experts";
    return "under 16 GiB memlock: experts are copied into RAM at start (6 s) instead of locked; optional: raise it in /etc/security/limits.conf and log in again (`zn doctor`: residency)";
}

fn memlockBytes() u64 {
    var r: libc.rlimit = undefined;
    if (libc.getrlimit(.MEMLOCK, &r) != 0) return 0;
    return r.cur;
}

/// Run `argv` (no shell) and wait; Ctrl-C stops the child, not the wizard (as system() did).
fn runArgv(io: std.Io, argv: []const []const u8) !std.process.Child.Term {
    var child = try std.process.spawn(io, .{ .argv = argv });
    if (@import("builtin").os.tag == .windows) return child.wait(io); // Ctrl+C reaches the child's console group
    const ign: std.posix.Sigaction = .{ .handler = .{ .handler = std.posix.SIG.IGN }, .mask = std.posix.sigemptyset(), .flags = 0 };
    var old: std.posix.Sigaction = undefined;
    std.posix.sigaction(.INT, &ign, &old);
    defer std.posix.sigaction(.INT, &old, null);
    return child.wait(io);
}

/// Run this zn binary with `args`; true on success, else says how it ended.
pub fn runSelf(io: std.Io, a: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) bool {
    // in a test build "self" is the test binary: running it would run the whole suite again
    if (@import("builtin").is_test) {
        out.print("zn: (test build) not running zn {s}\n", .{args[0]}) catch {};
        return false;
    }
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const argv = a.alloc([]const u8, args.len + 1) catch return false;
    argv[0] = @import("../sys/os.zig").selfExe(&buf) orelse "zn";
    @memcpy(argv[1..], args);
    const term = runArgv(io, argv) catch |e| {
        out.print("zn: cannot run zn {s}: {s}\n", .{ args[0], @errorName(e) }) catch {};
        return false;
    };
    if (term.success()) return true;
    out.print("zn {s}: {f}\n", .{ args[0], term }) catch {};
    return false;
}

fn mark(ok: bool) []const u8 {
    return if (ok) green ++ "ok " ++ reset else yellow ++ "-- " ++ reset;
}

/// KV cache RAM a token: 10 attention layers x K and V x 2 KV heads x 256 dims x 2 bytes (BF16).
/// The 30 GDN layers keep a fixed-size state instead, whatever the context.
const kv_bytes_per_token = 10 * 2 * 2 * 256 * 2;

/// Walk the setup; returns the chosen context length.
pub fn run(io: std.Io, a: std.mem.Allocator, ask: Ask, home: []const u8, data_dir: []const u8, ram_gib: f64, out: *std.Io.Writer) !usize {
    const p = try Paths.init(a, data_dir);
    const free = freeDiskGib(home);

    try out.print("\n{s}Model files{s} {s}(in {s}, {d:.0} GiB free on disk){s}\n", .{ cyan, reset, dim, data_dir, free, reset });
    const models = std.fs.path.dirname(p.model) orelse p.model;
    try steps.noCompress(io, a, models, out);
    try steps.noCompress(io, a, p.model, out); // an existing raw/ does not inherit +m
    const bad = steps.badShards(io, a, p.model);
    const have_model = bad != null and bad.? == 0 and exists(io, try std.fmt.allocPrint(a, "{s}/config.json", .{p.model}));
    const have_experts = steps.expertsOk(io, a, p.model, p.experts);
    try out.print("  {s}checkpoint      {s}\n", .{ mark(have_model), if (have_model) "downloaded" else if (bad) |m| try std.fmt.allocPrint(a, "{d} shards missing or incomplete", .{m}) else "not downloaded (~104 GiB, BF16)" });
    try out.print("  {s}experts file    {s}\n", .{ mark(have_experts), if (have_experts) "experts.q4x (GPTQ bitplane)" else if (exists(io, p.experts)) "does not fit the checkpoint: rebuild" else "not built (15 GB; needed for speed)" });
    try out.print("  {s}MTP head        {s}\n", .{ mark(exists(io, p.mtp)), if (exists(io, p.mtp)) "mtp.safetensors" else "not downloaded (1.7 GB, for speculative decoding)" });
    try out.flush();

    // the ready-made package (zn pull) replaces the checkpoint, experts and MTP head; like the
    // checkpoint below, only a typed yes or --yes downloads it (Enter and EOF do not)
    const pkg_dir = try std.fmt.allocPrint(a, "{s}/zir", .{models});
    var have_pkg = @import("../zir/mount.zig").isPackage(io, pkg_dir);
    const official = @import("zir_pull.zig").official_repo;
    if (!have_pkg and !have_model and official.len > 0 and try ask.yes(out, "Download the ready-made package (signed, ~29-42 GiB: no checkpoint or experts build needed)?", false)) {
        if (!runSelf(io, a, &.{ "pull", official }, out)) try out.writeAll("zn: the download stopped; run `zn setup` again to resume\n");
        have_pkg = @import("../zir/mount.zig").isPackage(io, pkg_dir);
    }
    if (have_pkg) try out.print("  {s}package         {s} (zn chat and zn serve use it)\n", .{ mark(true), pkg_dir });
    if (!have_pkg and !have_model) {
        try out.writeAll("  no package and no checkpoint: `zn pull` downloads the ready-made ZIR package (~29-42 GiB, no quant run)\n");
        if (free < 125) try out.print("  {s}only {d:.0} GiB free: the checkpoint and experts need ~120 GiB (or ~42 GiB for the default package; lite only with --variant lite){s}\n", .{ yellow, free, reset });
        // only a typed yes or --yes downloads; Enter and EOF do not
        if (try ask.yes(out, "Download the checkpoint now (resumable; ~104 GiB)?", false)) {
            if (!runSelf(io, a, &.{ "pull", "--run", "--out", p.model }, out)) try out.writeAll("zn: the download stopped; run `zn setup` again to resume\n");
        } else if (!ask.tty) try out.writeAll("  no terminal to ask on: `zn setup --yes` downloads without asking\n");
    }
    const model_ok = (steps.badShards(io, a, p.model) orelse 1) == 0;
    if (model_ok and !steps.expertsOk(io, a, p.model, p.experts)) {
        const cores = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
        const q = try std.fmt.allocPrint(a, "Compile the experts file (GPTQ, rotation, mixed precision; reads ~60 GB, writes 15 GB, about {d} min here)?", .{steps.gptqMinutes(@intCast(cores))});
        // only a typed yes or --yes compiles; Enter/EOF do not start the long run
        if (try ask.download(out, q)) {
            const work = try std.fmt.allocPrint(a, "{s}/compile", .{data_dir});
            const args = [_][]const u8{ "compile", "--model", p.model, "--experts", p.experts, "--work", work };
            if (!runSelf(io, a, &args, out)) try out.writeAll("zn: compiling the experts file failed; `zn setup` resumes it\n");
        }
    }
    if (model_ok and !exists(io, p.mtp) and try ask.download(out, "Download the MTP head (1.7 GB, only its tensors)?")) {
        if (!runSelf(io, a, &.{ "pull", "--mtp" }, out)) try out.writeAll("zn: the MTP download failed; `zn setup` retries it\n");
    }

    // memory: the experts stay in RAM; locking them keeps a busy desktop from evicting them
    try out.print("\n{s}Memory{s}\n", .{ cyan, reset });
    const lock = memlockBytes();
    const total_ram: u64 = @intFromFloat(@max(0, ram_gib) * (1 << 30));
    const mem_ok = lock >= 16 << 30 or @import("builtin").os.tag != .linux;
    try out.print("  {s}memlock limit   {s}\n", .{ mark(mem_ok), memoryText(@import("builtin").os.tag, total_ram, lock) });
    if (@import("builtin").os.tag == .linux and lock < 16 << 30 and @import("../engine/ram_budget.zig").autoLite(total_ram) == null) try out.print("  {s}fine without root; optional: add `{s} - memlock 16777216`" ++ " to /etc/security/limits.conf and log in again (`zn doctor`: residency){s}\n", .{ dim, std.mem.span(libc.getenv("USER") orelse "you"), reset });

    // context: the model handles 1M tokens natively; the limit is a cap, KV grows as used
    try out.print("\n{s}Context limit{s} {s}(native 1M; a cap, nothing reserved: KV takes 20 KiB of RAM a token, ~6 KiB as NVFP4 past 128K when RAM runs short){s}\n", .{ cyan, reset, dim, reset });
    const ctx = ctxChoice(ram_gib);
    const fixed = [_]usize{ 32768, 131072, 262144, 1048576 };
    var opts: [5]usize = undefined;
    var n_opts: usize = 0;
    if (ctx.fit) |f| { // a small box: the RAM budget's fit first, saved as 0 (it follows --ram)
        try out.print("    [1] {d:>7} tokens  what the {d:.0} GB RAM budget holds (follows --ram; recommended)\n", .{ f, ctx.budget_gib });
        opts[0] = 0;
        n_opts = 1;
    }
    for (fixed) |n| {
        const gib = @as(f64, @floatFromInt(n * kv_bytes_per_token)) / (1 << 30);
        const over = if (ctx.fit) |f| n > f else gib > ctx.spare;
        try out.print("    [{d}] {d:>7} tokens  {d:>5.1} GiB at full length{s}\n", .{ n_opts + 1, n, gib, if (!over) "" else if (ctx.fit != null) "  (more than the RAM budget holds: refused or cut past it)" else "  (more than this machine can spare in BF16)" });
        opts[n_opts] = n;
        n_opts += 1;
    }
    // the default: the budget's fit on a small box (a 1M cap there refused agents' prompts
    // at ~22K tokens), else the cap (a long conversation fails cleanly, never swaps)
    const best: usize = if (ctx.fit != null) 0 else n_opts - 1;
    try out.print("Choose [1-{d}] (Enter = {d}): ", .{ n_opts, best + 1 });
    try out.flush();
    var cb: [8]u8 = undefined;
    const c = ask.line(&cb);
    const pick = if (c.len == 1 and c[0] >= '1' and c[0] < '1' + n_opts) c[0] - '1' else best;

    // coding agents
    try out.print("\n{s}Coding agents{s} {s}(each runs against `zn serve` on localhost:8080){s}\n", .{ cyan, reset, dim, reset });
    for ([_][2][]const u8{ .{ "claude", "Claude Code" }, .{ "codex", "Codex" }, .{ "opencode", "opencode" }, .{ "pi", "pi" }, .{ "hermes", "hermes" } }) |ag| {
        const found = onPath(a, ag[0]);
        try out.print("  {s}{s: <12}{s}\n", .{ mark(found), ag[1], if (found) try std.fmt.allocPrint(a, "zn {s}", .{ag[0]}) else "not installed" });
    }
    try out.flush();
    return opts[pick];
}

/// What setup offers for the context: on a box that takes automatic lite, the RAM budget's
/// fit (serve's default there: kv_room.budgetFit); else the RAM spare beside the experts.
const CtxChoice = struct { fit: ?usize = null, budget_gib: f64 = 0, spare: f64 = 0 };

fn ctxChoice(ram_gib: f64) CtxChoice {
    const rb = @import("../engine/ram_budget.zig");
    const z = @import("../engine/placement.zig").qwen4;
    const spare = @max(0, ram_gib - 13 - 6); // experts in RAM and the rest of the system
    const n = rb.autoLite(@intFromFloat(@max(0, ram_gib) * (1 << 30))) orelse return .{ .spare = spare };
    const b = rb.split(z, n, 1 << 20, .{}) catch return .{ .spare = spare };
    return .{ .fit = rb.fitAt(b, z.conv_tok + z.keys_tok), .budget_gib = @as(f64, @floatFromInt(n)) / (1 << 30) };
}

fn fakeWinExists(p: []const u8) bool {
    return std.mem.eql(u8, p, "C:\\b\\claude.exe");
}

test "pathHas: Windows PATH finds claude.exe" {
    try std.testing.expect(pathHas("C:\\a;C:\\b", ';', '\\', "claude", &fakeWinExists));
    try std.testing.expect(!pathHas("C:\\a;C:\\b", ';', '\\', "codex", &fakeWinExists));
}

test "memoryText per OS and RAM size" {
    const tiered = memoryText(.linux, 16 << 30, 0);
    try std.testing.expect(std.mem.indexOf(u8, tiered, "tiered") != null);
    try std.testing.expect(std.mem.indexOf(u8, tiered, "copied") == null);
    const big = memoryText(.linux, 64 << 30, 0);
    try std.testing.expect(std.mem.indexOf(u8, big, "limits.conf") != null);
    const win = memoryText(.windows, 64 << 30, 0);
    try std.testing.expect(std.mem.indexOf(u8, win, "ZINC_MLOCK") != null);
    const mac = memoryText(.macos, 64 << 30, 0);
    try std.testing.expect(std.mem.indexOf(u8, mac, "no mlock on macOS") != null);
}

test "setup's context: a 16 GB box offers the RAM budget's fit; a big one the spare" {
    const small = ctxChoice(15.5);
    try std.testing.expect(small.fit != null and small.fit.? > 32768 and small.fit.? < 131072);
    const big = ctxChoice(64);
    try std.testing.expect(big.fit == null and big.spare == 45);
}

test "runArgv passes arguments as-is and reports the exit status" {
    const io = std.testing.io;
    try std.testing.expect((try runArgv(io, &.{ "test", "a'b; x", "=", "a'b; x" })).success());
    const t = try runArgv(io, &.{ "sh", "-c", "exit 3" });
    try std.testing.expectEqual(@as(u8, 3), t.exited);
}

/// A 10-token reply through the whole stack; skipped when it passed with this experts file.
pub fn smokeTest(io: std.Io, a: std.mem.Allocator, data_dir: []const u8, out: *std.Io.Writer) !bool {
    const p = try Paths.init(a, data_dir);
    const pkg_dir = try std.fmt.allocPrint(a, "{s}/zir", .{std.fs.path.dirname(p.model) orelse p.model});
    if ((steps.badShards(io, a, p.model) orelse 1) != 0 and !@import("../zir/mount.zig").isPackage(io, pkg_dir)) {
        try out.writeAll("\nNot ready yet: no ZIR package and no complete checkpoint. `zn pull` downloads the ready-made package; `zn setup` fetches the raw checkpoint.\n");
        try out.flush();
        return false;
    }
    const stamp = try std.fmt.allocPrint(a, "{s}/smoke.ok", .{data_dir});
    var want_buf: [96]u8 = undefined;
    const want = steps.stampFor(io, &want_buf, if (@import("../zir/mount.zig").isPackage(io, pkg_dir)) pkg_dir else p.experts);
    var have_buf: [96]u8 = undefined;
    if (std.Io.Dir.cwd().readFile(io, stamp, &have_buf)) |have| {
        if (std.mem.eql(u8, have, want)) return true;
    } else |_| {}
    try out.print("\n{s}Smoke test{s} {s}(loads the model and writes 10 tokens){s}\n", .{ cyan, reset, dim, reset });
    try out.flush();
    if (!runSelf(io, a, &.{ "gen", "--model", if (@import("../zir/mount.zig").isPackage(io, pkg_dir)) pkg_dir else p.model, "--user", "Say hello in five words.", "--max-tokens", "10" }, out)) {
        try out.writeAll("zn: the smoke test failed; `zn doctor` explains what is missing\n");
        return false;
    }
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = stamp, .data = want }) catch {};
    return true;
}

/// The first question: set up here or in the browser.
/// True: the browser was picked (the caller hands over to `zn setup --web`).
pub fn whereAsk(ask: Ask, out: *std.Io.Writer) !bool {
    if (ask.auto or !ask.tty) return false;
    try out.writeAll("Set up here in the terminal or in the browser? [T/b]: ");
    try out.flush();
    var buf: [16]u8 = undefined;
    const ans = ask.line(&buf);
    return ans.len > 0 and (ans[0] == 'b' or ans[0] == 'B');
}

/// Replace this process with `zn setup --web` (the browser wizard); returns only on failure.
pub fn execWeb(out: *std.Io.Writer) !void {
    try out.writeAll("  starting the browser setup...\n");
    try out.flush();
    const argv = [_:null]?[*:0]const u8{ "zn", "setup", "--web", null };
    const envp: [*:null]const ?[*:0]const u8 = @ptrCast(libc.environ);
    const os = @import("../sys/os.zig");
    var eb: [std.fs.max_path_bytes]u8 = undefined;
    if (@import("builtin").os.tag == .windows) {
        try out.writeAll("  could not start it; continuing here\n\n");
        try out.flush();
        return;
    }
    if (os.selfExe(&eb)) |exe| _ = libc.execve(if (os.darwin) exe.ptr else "/proc/self/exe", &argv, envp);
    try out.writeAll("  could not start it; continuing here\n\n");
    try out.flush();
}

/// After a working model: offer Claude Code on it, once.
pub fn claudeStep(a: std.mem.Allocator, ask: Ask, out: *std.Io.Writer) !void {
    if (ask.auto or !try ask.yes(out, "\nUse your local model with Claude Code?", false)) return;
    if (!onPath(a, "claude")) {
        try out.print("  {s}Claude Code is not installed:{s} curl -fsSL https://claude.ai/install.sh | bash\n", .{ yellow, reset });
    }
    try out.print("  with `zn serve` running, one command:  {s}zn claude{s}\n  a quick check:                          zn claude -p \"say hi\"\n", .{ bold, reset });
    try out.flush();
}

pub fn nextSteps(out: *std.Io.Writer) !void {
    try out.print("\n{s}Ready.{s} Run `zn chat` or `zn serve`.\n", .{ bold, reset });
    try out.print("\n{s}Start{s}\n  zn serve            {s}# the server (OpenAI, Anthropic and Responses APIs) on :8080{s}\n  zn claude | codex | opencode | pi    {s}# a coding agent against it{s}\n  zn gen --user \"hi\"  {s}# one reply in the terminal{s}\n", .{ bold, reset, dim, reset, dim, reset, dim, reset });
    try out.flush();
}

test "browser or terminal, then Claude Code: answers from a pipe" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no pipe()
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), libc.pipe(&fds));
    defer _ = libc.close(fds[0]);
    _ = libc.write(fds[1], "b\ny\n", 4);
    _ = libc.close(fds[1]);
    var log: std.Io.Writer.Allocating = .init(arena.allocator());
    const ask: Ask = .{ .fd = fds[0], .tty = true };
    try std.testing.expect(try whereAsk(ask, &log.writer));
    try claudeStep(arena.allocator(), ask, &log.writer);
    const t = log.written();
    try std.testing.expect(std.mem.indexOf(u8, t, "zn claude -p \"say hi\"") != null);
}

test "setup with no terminal and no model: no downloads, not ready" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    const fd = libc.open("/dev/null", .{ .ACCMODE = .RDONLY });
    defer _ = libc.close(fd);
    var log: std.Io.Writer.Allocating = .init(a);
    const ctx = try run(io, a, .{ .fd = fd }, dir, dir, 32, &log.writer);
    try std.testing.expectEqual(@as(usize, 1 << 20), ctx); // the default: 1M
    try std.testing.expect(!try smokeTest(io, a, dir, &log.writer));
    const t = log.written();
    try std.testing.expect(std.mem.indexOf(u8, t, "no terminal to ask on") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "Not ready yet") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "MTP head (1.7 GB") == null);
}
