//! First-run setup from the web UI (`zn setup --web`): /zinc/setup/status reports what is
//! there, /zinc/setup/start runs the steps `zn setup` runs (the same `zn pull` and `zn quant`
//! commands, on a background thread) and /zinc/setup/finish restarts as `zn serve`.
//! Progress is the step's last output line and its last percentage, polled as JSON.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const steps = @import("../cli/setup_steps.zig");
const zir_pull = @import("../cli/zir_pull.zig");
const zir = @import("../zir/zir.zig");
const mount = @import("../zir/mount.zig");
const preflight = @import("../preflight.zig");
const os = @import("../sys/os.zig");
const fsinfo = @import("../cli/fsinfo.zig");
const stats = @import("stats.zig");

pub const Step = enum { package, download, experts, mtp };

/// What the browser asked for. The package (default) and the raw path are distinct:
/// only the explicitly chosen one runs, and nothing runs without the click.
pub const Options = struct {
    package: bool = false,
    download: bool = true,
    experts: bool = true,
    mtp: bool = false,
    ctx: usize = 32768,
    gpu: bool = true,
};

const Paths = struct { model: []const u8, package: []const u8, experts: []const u8, mtp: []const u8, calib: []const u8 };

/// Set by `zn setup --web`; null: these routes only report (a server with a model).
pub var config: ?struct { io: std.Io, data_dir: []const u8, port: u16, paths: Paths } = null;

var lock: std.atomic.Mutex = .unlocked;
var running = false;
var finished = false;
var current: ?Step = null;
var line_buf: [240]u8 = undefined;
var line_len: usize = 0;
var percent: ?f32 = null;
var failure: ?[]const u8 = null;

fn take() void {
    while (!lock.tryLock()) std.atomic.spinLoopHint();
}

pub fn configure(a: std.mem.Allocator, io: std.Io, data_dir: []const u8, port: u16) !void {
    config = .{ .io = io, .data_dir = data_dir, .port = port, .paths = .{
        .model = try std.fmt.allocPrint(a, "{s}/models/raw", .{data_dir}),
        .package = try std.fmt.allocPrint(a, "{s}/models/zir", .{data_dir}),
        .experts = try std.fmt.allocPrint(a, "{s}/models/experts.q4x", .{data_dir}),
        .mtp = try std.fmt.allocPrint(a, "{s}/models/mtp.safetensors", .{data_dir}),
        .calib = try std.fmt.allocPrint(a, "{s}/calib.txt", .{data_dir}),
    } };
}

/// The last line of `chunk` (lines end at \r or \n) and the last "NN%" or "NN.N%" in it.
pub fn progress(chunk: []const u8, line: *[]const u8, pct: *?f32) void {
    var it = std.mem.tokenizeAny(u8, chunk, "\r\n");
    while (it.next()) |l| {
        const t = std.mem.trim(u8, l, " \t");
        if (t.len > 0) line.* = t;
    }
    var i: usize = chunk.len;
    while (i > 0) : (i -= 1) {
        if (chunk[i - 1] != '%') continue;
        var s = i - 1;
        while (s > 0 and (std.ascii.isDigit(chunk[s - 1]) or chunk[s - 1] == '.')) s -= 1;
        if (std.fmt.parseFloat(f32, chunk[s .. i - 1])) |v| {
            pct.* = v;
            return;
        } else |_| {}
    }
}

fn note(chunk: []const u8) void {
    var l: []const u8 = "";
    var p: ?f32 = null;
    progress(chunk, &l, &p);
    take();
    defer lock.unlock();
    if (l.len > 0) {
        line_len = @min(l.len, line_buf.len);
        @memcpy(line_buf[0..line_len], l[l.len - line_len ..]);
    }
    if (p) |v| percent = v;
}

/// Run argv with output merged and noted; true on success.
pub fn runNoted(io: std.Io, argv: []const []const u8) bool {
    // in a test build "self" is the test binary: running it would run the whole suite again (setup.zig's runSelf)
    if (@import("builtin").is_test) {
        note("zn: (test build) not running zn");
        return false;
    }
    var all: [32][]const u8 = undefined;
    const pre = [_][]const u8{ "sh", "-c", "exec \"$0\" \"$@\" 2>&1" };
    if (argv.len + pre.len > all.len) return false;
    @memcpy(all[0..pre.len], &pre);
    @memcpy(all[pre.len..][0..argv.len], argv);
    var child = std.process.spawn(io, .{ .argv = all[0 .. pre.len + argv.len], .stdin = .ignore, .stdout = .pipe }) catch return false;
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = libc.read(child.stdout.?.handle, &buf, buf.len);
        if (n <= 0) break;
        note(buf[0..@intCast(n)]);
    }
    const term = child.wait(io) catch return false;
    return term.success();
}

fn selfExe(buf: []u8) []const u8 {
    return os.selfExe(buf) orelse "zn";
}

/// The published variants as `zir.pull` variants, for `choose`.
fn published() [zir_pull.published_variants.len]zir.pull.Variant {
    var vs: [zir_pull.published_variants.len]zir.pull.Variant = undefined;
    for (zir_pull.published_variants, &vs) |p, *v| v.* = .{ .name = p.name, .path = p.path, .bytes = p.bytes, .min_ram_gib = p.min_ram_gib };
    return vs;
}

/// Test-only overrides for the RAM/free-disk probe in `status` (null in production).
var ram_gib_override: ?f64 = null;
var free_override: ?u64 = null;

/// Free bytes on the file system that will hold `path`. `zn pull` creates the destination
/// before measuring it (zir/pull.zig `run`), but here the package dir does not exist yet and
/// statvfs on a missing path reports 0, so probe the nearest existing ancestor instead
/// (fsinfo, as `zn doctor` does).
fn freeBytesAt(_: std.mem.Allocator, path: []const u8) u64 {
    const at = fsinfo.existing(path);
    return (fsinfo.stat(at) orelse return 0).free;
}

/// The variant `zn pull` would pick here: the one an interrupted pull recorded (it resumes
/// that one), else `zir.pull.choose` over the published variants with this machine's RAM
/// and the free disk at the package dir. Like `zn pull`, lite (q4g32 PLE) is never offered
/// automatically (owner D3, opt-in pending a real-model KL measurement); the web UI shows
/// only this one offered variant, so on a small box it shows default (~42 GiB) or nothing
/// fits and the raw path is the advice. An explicit lite choice is not offered in the web
/// setup UI; CLI users pass --variant lite.
fn chosenVariant(io: std.Io, a: std.mem.Allocator, pkg_dir: []const u8, ram_gib: f64, free: u64) ?zir.pull.Variant {
    const vs = published();
    if (zir.pull.storedVariant(io, a, pkg_dir)) |name| for (vs) |v| if (std.mem.eql(u8, v.name, name)) return v;
    return if (zir.pull.choose(&vs, ram_gib, free, zir.pull.haveBytes(io, a, pkg_dir))) |v| v.* else null;
}

/// `--model` for the restart: the package if there is one, else the raw checkpoint.
fn modelDir(io: std.Io, p: Paths) []const u8 {
    return if (mount.isPackage(io, p.package)) p.package else p.model;
}

fn begin(step: Step) void {
    take();
    defer lock.unlock();
    current = step;
    line_len = 0;
    percent = null;
}

fn fail(msg: []const u8) void {
    take();
    defer lock.unlock();
    failure = msg;
}

fn job(o: Options) void {
    // a test build must not write calib.txt or spawn zn (runNoted is guarded, the writes are not)
    defer {
        take();
        running = false;
        finished = true;
        current = null;
        lock.unlock();
    }
    if (@import("builtin").is_test) {
        note("zn: (test build) not running zn");
        return fail("not running zn (test build)");
    }
    const c = config.?;
    const io = c.io;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    var exe_buf: [std.fs.max_path_bytes]u8 = undefined;
    const zn = selfExe(&exe_buf);
    const p = c.paths;
    // the package replaces the checkpoint, experts build and MTP head (as in setup.zig);
    // only the explicitly chosen path runs, and `zn pull` itself picks the variant (choose)
    if (o.package and zir_pull.official_repo.len > 0 and !mount.isPackage(io, p.package)) {
        begin(.package);
        if (!runNoted(io, &.{ zn, "pull", zir_pull.official_repo, "--out", p.package })) return fail("the package download stopped; start again to resume");
        if (!mount.isPackage(io, p.package)) return fail("the package is not complete");
        return;
    }
    if (mount.isPackage(io, p.package)) return;
    if ((steps.badShards(io, a, p.model) orelse 1) != 0 and o.download) {
        begin(.download);
        if (!runNoted(io, &.{ zn, "pull", "--run", "--out", p.model })) return fail("the download stopped; start again to resume");
    }
    if ((steps.badShards(io, a, p.model) orelse 1) != 0) return fail("the checkpoint is not complete");
    if (!steps.expertsOk(io, a, p.model, p.experts) and o.experts) {
        begin(.experts);
        steps.calibText(io, p.calib) catch return fail("cannot write the calibration text");
        if (!runNoted(io, &.{ zn, "quant", "--gptq", "--bitplane", "--model", p.model, "--out", p.experts, "--text", p.calib, "--tokens", steps.calib_tokens }))
            return fail("building the experts file failed; start again to retry");
    }
    if (o.mtp and !exists(io, p.mtp)) {
        begin(.mtp);
        if (!runNoted(io, &.{ zn, "pull", "--mtp" })) return fail("the MTP download failed");
    }
}

fn exists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

fn ramGib() f64 {
    var buf: [8192]u8 = undefined;
    const total = stats.field(stats.readFile("/proc/meminfo", &buf), "MemTotal") orelse 0;
    return @as(f64, @floatFromInt(total)) / (1 << 30);
}

/// KV cache bytes a token (setup.zig's figure: 10 attention layers, K and V, BF16).
const kv_per_token = 10 * 2 * 2 * 256 * 2;
const contexts = [_]usize{ 32768, 131072, 262144, 1048576 };

/// The status JSON. `serving`: a model is loaded, so setup is done.
pub fn status(alloc: std.mem.Allocator, serving: bool) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const Ctx = struct { tokens: usize, gib: f64 };
    var ctx: [contexts.len]Ctx = undefined;
    const spare = @max(0, ramGib() - 13 - 6); // the experts, the rest of the system
    var best: usize = contexts[0];
    for (contexts, &ctx) |n, *o| {
        o.* = .{ .tokens = n, .gib = @as(f64, @floatFromInt(n * kv_per_token)) / (1 << 30) };
        if (o.gib <= spare / 2) best = n;
    }
    var missing: ?usize = null;
    var experts = false;
    var mtp = false;
    var pkg = false;
    var pkg_offer: ?struct { name: []const u8, bytes: u64, gib: f64, repo: []const u8 } = null;
    if (config) |c| {
        missing = steps.badShards(c.io, a, c.paths.model);
        experts = missing == 0 and steps.expertsOk(c.io, a, c.paths.model, c.paths.experts);
        mtp = exists(c.io, c.paths.mtp);
        pkg = mount.isPackage(c.io, c.paths.package);
        // offered first when there is no package and no complete checkpoint (setup.zig's order)
        if (!pkg and missing != 0 and zir_pull.official_repo.len > 0) {
            if (chosenVariant(c.io, a, c.paths.package, ram_gib_override orelse preflight.probeTotalRamGib(c.io), free_override orelse freeBytesAt(a, c.paths.package))) |v|
                pkg_offer = .{ .name = v.name, .bytes = v.bytes, .gib = @as(f64, @floatFromInt(v.bytes)) / (1 << 30), .repo = zir_pull.official_repo };
        }
    }
    take();
    defer lock.unlock();
    return std.json.Stringify.valueAlloc(alloc, .{
        .set_up = serving or pkg or (missing == 0 and experts),
        .serving = serving,
        .can_set_up = config != null,
        .data_dir = if (config) |c| c.data_dir else null,
        .package = .{ .ok = serving or pkg, .offered = pkg_offer },
        .checkpoint = .{ .ok = serving or missing == 0, .missing_shards = missing },
        .experts = serving or pkg or experts,
        .mtp = serving or pkg or mtp,
        .contexts = ctx,
        .recommended_ctx = best,
        .job = .{
            .running = running,
            .done = finished,
            .step = current,
            .line = line_buf[0..line_len],
            .percent = percent,
            .@"error" = failure,
        },
    }, .{});
}

pub const Reply = struct { status: []const u8, body: []const u8 };

fn parseOptions(body: []const u8) Options {
    const p = std.json.parseFromSlice(Options, std.heap.page_allocator, body, .{ .ignore_unknown_fields = true }) catch return .{};
    defer p.deinit();
    return p.value;
}

/// POST /zinc/setup/start.
pub fn start(body: []const u8, serving: bool) Reply {
    if (serving or config == null) return .{ .status = "409 Conflict", .body = "{\"error\":{\"message\":\"this server is not in setup mode (zn setup --web)\"}}" };
    take();
    defer lock.unlock();
    if (running) return .{ .status = "409 Conflict", .body = "{\"error\":{\"message\":\"setup is already running\"}}" };
    const t = std.Thread.spawn(.{}, job, .{parseOptions(body)}) catch return .{ .status = "500 Internal Server Error", .body = "{\"error\":{\"message\":\"cannot start\"}}" };
    t.detach();
    running = true;
    finished = false;
    failure = null;
    return .{ .status = "202 Accepted", .body = "{\"started\":true}" };
}

/// POST /zinc/setup/finish: reply, then become `zn serve --ctx N` on the same port.
pub fn finish(body: []const u8, serving: bool) Reply {
    if (serving or config == null) return .{ .status = "409 Conflict", .body = "{\"error\":{\"message\":\"this server is not in setup mode\"}}" };
    take();
    const busy = running;
    lock.unlock();
    if (busy) return .{ .status = "409 Conflict", .body = "{\"error\":{\"message\":\"setup is still running\"}}" };
    if (!ready()) return .{ .status = "409 Conflict", .body = "{\"error\":{\"message\":\"the model is not ready yet\"}}" };
    const t = std.Thread.spawn(.{}, restart, .{parseOptions(body)}) catch return .{ .status = "500 Internal Server Error", .body = "{\"error\":{\"message\":\"cannot restart\"}}" };
    t.detach();
    return .{ .status = "200 OK", .body = "{\"restarting\":true}" };
}

fn ready() bool {
    const c = config orelse return false;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    if (mount.isPackage(c.io, c.paths.package)) return true;
    return steps.badShards(c.io, a, c.paths.model) == 0 and steps.expertsOk(c.io, a, c.paths.model, c.paths.experts);
}

fn zstr(buf: []u8, n: anytype) ?[:0]const u8 {
    const t = std.fmt.bufPrint(buf[0 .. buf.len - 1], "{d}", .{n}) catch return null;
    buf[t.len] = 0;
    return buf[0..t.len :0];
}

fn restart(o: Options) void {
    // execve of "self" in a test build would replace the test process
    if (@import("builtin").is_test) {
        note("zn: (test build) not running zn");
        return;
    }
    const c = config.?;
    var ts: libc.timespec = .{ .sec = 0, .nsec = 300 * std.time.ns_per_ms }; // the reply goes out first
    _ = libc.nanosleep(&ts, null);
    var exe_buf: [std.fs.max_path_bytes:0]u8 = undefined;
    const exe = selfExe(&exe_buf);
    exe_buf[exe.len] = 0;
    var ctx_buf: [24]u8 = undefined;
    var port_buf: [8]u8 = undefined;
    var model_buf: [std.fs.max_path_bytes]u8 = undefined;
    const model = modelDir(c.io, c.paths);
    if (model.len >= model_buf.len) return;
    @memcpy(model_buf[0..model.len], model);
    model_buf[model.len] = 0;
    const ctx = zstr(&ctx_buf, o.ctx) orelse return;
    const port = zstr(&port_buf, c.port) orelse return;
    const argv = [_:null]?[*:0]const u8{ "zn", "serve", "--model", model_buf[0..model.len :0], "--ctx", ctx, "--port", port, "--gpu", if (o.gpu) "auto" else "off" };
    // the listening socket and connections must not outlive the exec: the new server binds the port
    var fd: c_int = 3;
    while (fd < 1024) : (fd += 1) _ = libc.close(fd);
    _ = libc.execve(exe_buf[0..exe.len :0], &argv, libc.environ);
    std.process.exit(1);
}

test "progress: last line and last percentage" {
    var l: []const u8 = "";
    var p: ?f32 = null;
    progress("shard 1  10%\rshard 1  42.5% (3 GiB)\r\n", &l, &p);
    try std.testing.expectEqualStrings("shard 1  42.5% (3 GiB)", l);
    try std.testing.expectEqual(@as(?f32, 42.5), p);
    p = null;
    progress("no number\n", &l, &p);
    try std.testing.expectEqual(@as(?f32, null), p);
}

test "a step's output is noted as it runs" {
    // runNoted refuses in a test build, so only the noting pipeline is exercised here
    note("a 10%\rb 77%\n");
    try std.testing.expectEqualStrings("b 77%", line_buf[0..line_len]);
    try std.testing.expectEqual(@as(?f32, 77), percent);
}

test "runNoted refuses in a test build (never spawns zn)" {
    // setup.zig's runSelf refuses here too: "self" is the test binary, so a spawn would recurse the suite
    if (!@import("builtin").is_test) return error.SkipZigTest;
    try std.testing.expect(!runNoted(std.testing.io, &.{ "sh", "-c", "printf 'RAN 99%\\n'" }));
    try std.testing.expect(std.mem.indexOf(u8, line_buf[0..line_len], "not running zn") != null);
}

test "status without setup mode, start refused" {
    const a = std.testing.allocator;
    const s = try status(a, false);
    defer a.free(s);
    try std.testing.expect(std.mem.indexOf(u8, s, "\"set_up\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "\"can_set_up\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "\"tokens\":32768") != null);
    const t = try status(a, true);
    defer a.free(t);
    try std.testing.expect(std.mem.indexOf(u8, t, "\"set_up\":true") != null);
    try std.testing.expectEqualStrings("409 Conflict", start("{}", false).status);
    try std.testing.expectEqualStrings("409 Conflict", finish("{}", true).status);
    // setup mode in an empty data directory: nothing to finish, a start fails fast
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const dir = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try configure(arena.allocator(), std.testing.io, dir, 1);
    defer config = null;
    try std.testing.expectEqualStrings("409 Conflict", finish("{}", false).status);
    try std.testing.expectEqualStrings("202 Accepted", start("{\"download\":false,\"experts\":false}", false).status);
    var i: usize = 0;
    while (i < 200) : (i += 1) {
        take();
        const done = finished;
        lock.unlock();
        if (done) break;
        var ts: libc.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
        _ = libc.nanosleep(&ts, null);
    }
    const s2 = try status(a, false);
    defer a.free(s2);
    try std.testing.expect(std.mem.indexOf(u8, s2, "\"error\":\"not running zn (test build)\"") != null); // job's test-build guard
    // nothing starts without the click: package false by default, the raw path explicit
    try std.testing.expect(!parseOptions("{}").package);
    try std.testing.expect(parseOptions("{\"package\":true}").package);
    try std.testing.expect(!parseOptions("not json").package);
}

test "the variant shown matches choose() for given RAM and disk" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const plenty: u64 = 1 << 40;
    // owner D3: lite is opt-in only, never offered automatically here either
    const small_ram = chosenVariant(std.testing.io, a, ".", 16, plenty).?;
    try std.testing.expectEqualStrings("default", small_ram.name);
    const big_ram = chosenVariant(std.testing.io, a, ".", 64, plenty).?;
    try std.testing.expectEqualStrings("default", big_ram.name);
    try std.testing.expectEqual(@as(u64, zir_pull.published_variants[0].bytes), big_ram.bytes);
    // little disk: default does not fit; lite is not offered, so default stays
    // the shown variant (the pull's need check refuses it) -- not lite
    try std.testing.expectEqualStrings("default", chosenVariant(std.testing.io, a, ".", 64, 35 << 30).?.name);
    try std.testing.expectEqualStrings("default", chosenVariant(std.testing.io, a, ".", 64, 1 << 30).?.name);
    // and it is choose() itself over the published variants
    const vs = published();
    try std.testing.expectEqualStrings(zir.pull.choose(&vs, 16, plenty, 0).?.name, small_ram.name);
}

test "a resumed pull shows the variant it recorded, as zn pull resumes it" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pkg = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    // 16 GiB RAM alone no longer picks lite (owner D3): the shown variant is default
    try std.testing.expectEqualStrings("default", chosenVariant(std.testing.io, a, pkg, 16, 1 << 40).?.name);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = zir.pull.marker_name, .data = "default\n" });
    try std.testing.expectEqualStrings("default", chosenVariant(std.testing.io, a, pkg, 16, 1 << 40).?.name);
}

test "package offered first when none exists, not when one does" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const dir = try std.fmt.allocPrint(aa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try configure(aa, std.testing.io, dir, 1);
    defer config = null;
    // empty dir: no package, no checkpoint -> the package choice is offered with its size
    const s = try status(a, false);
    defer a.free(s);
    try std.testing.expect(std.mem.indexOf(u8, s, "\"package\":{\"ok\":false,\"offered\":{") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, zir_pull.official_repo) != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "\"name\":\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "\"bytes\":") != null);
    // a package (manifest.json) there: offered gone, set_up true
    try std.Io.Dir.cwd().createDirPath(std.testing.io, try std.fmt.allocPrint(aa, "{s}/models/zir", .{dir}));
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = try std.fmt.allocPrint(aa, "{s}/models/zir/manifest.json", .{dir}), .data = "{}" });
    const s2 = try status(a, false);
    defer a.free(s2);
    try std.testing.expect(std.mem.indexOf(u8, s2, "\"package\":{\"ok\":true,\"offered\":null}") != null);
    try std.testing.expect(std.mem.indexOf(u8, s2, "\"set_up\":true") != null);
    try std.testing.expect(ready());
}

test "status on an empty data dir picks the variant for the real free space" {
    // <data>/models/zir does not exist yet: statvfs there would report 0 and always show
    // the smallest variant; the probe must use the nearest existing ancestor
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const dir = try std.fmt.allocPrint(aa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const pkg = try std.fmt.allocPrint(aa, "{s}/models/zir", .{dir});
    try configure(aa, std.testing.io, dir, 1);
    defer config = null;
    const free = freeBytesAt(aa, pkg);
    try std.testing.expect(free > 0);
    try std.testing.expectEqual(free, freeBytesAt(aa, dir)); // same filesystem (ancestor)
    // large RAM in, real free space: status must show what choose() gives for that pair
    ram_gib_override = 1 << 20;
    defer ram_gib_override = null;
    const want = chosenVariant(std.testing.io, aa, pkg, 1 << 20, free).?;
    const s = try status(a, false);
    defer a.free(s);
    try std.testing.expect(std.mem.indexOf(u8, s, try std.fmt.allocPrint(aa, "\"name\":\"{s}\"", .{want.name})) != null);
    // the same probe with an injected tiny free space: lite is never the offer (owner D3)
    free_override = 1;
    defer free_override = null;
    const s2 = try status(a, false);
    defer a.free(s2);
    try std.testing.expect(std.mem.indexOf(u8, s2, "\"name\":\"lite\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, s2, "\"name\":\"default\"") != null);
}

test "job and restart are no-ops in a test build" {
    if (!@import("builtin").is_test) return error.SkipZigTest;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const dir = try std.fmt.allocPrint(aa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try configure(aa, std.testing.io, dir, 1);
    defer config = null;
    job(.{ .package = true, .download = true }); // must not write calib.txt or exec
    restart(.{}); // must not execve the test binary
    take();
    const st = .{ .fin = finished, .err = failure, .ln = line_buf[0..line_len] };
    lock.unlock();
    try std.testing.expect(st.fin);
    try std.testing.expect(st.err != null and std.mem.indexOf(u8, st.err.?, "not running zn") != null);
    try std.testing.expect(std.mem.indexOf(u8, st.ln, "not running zn") != null);
    try std.testing.expect(!exists(std.testing.io, config.?.paths.calib));
    var it = tmp.dir.iterate();
    try std.testing.expect((try it.next(std.testing.io)) == null); // nothing on disk
}
