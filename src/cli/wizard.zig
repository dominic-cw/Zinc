const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const config = @import("../config.zig");
const pool = @import("../gpu/pool.zig");
const preflight = @import("../preflight.zig");
const setup = @import("setup.zig");
const plan = @import("plan.zig");

/// Probe common nvcc install locations (even when nvcc is not on $PATH).
pub fn findNvcc(io: std.Io) ?[]const u8 {
    const candidates = [_][]const u8{
        "/opt/cuda/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "/usr/bin/nvcc",
    };
    for (candidates) |p| {
        if (std.Io.Dir.cwd().statFile(io, p, .{})) |_| return p else |_| {}
    }
    return null;
}

pub const Telemetry = enum { off, on };

pub const DeviceMode = enum { auto, cpu, single_gpu, multi_gpu };

pub const max_gpus = 16;

/// Config file format; files without "version" are the old all-strings format.
pub const schema_version = 2;

pub const SavedConfig = struct {
    /// Of the file read; 0: old format or none.
    version: u8 = 0,
    /// .auto: nothing saved.
    mode: DeviceMode = .auto,
    /// Chosen GPUs; none means all of them.
    ordinals: [max_gpus]c_int = @splat(0),
    n_ordinals: u8 = 0,
    cpu_only: bool = false,
    /// The GPU a one-device run uses: the first chosen, else 0.
    gpu_ordinal: c_int = 0,
    /// Filter prompt text before tokenizing (off by default).
    ascii_only: bool = false,
    /// Context length chosen in the wizard (0: none saved).
    ctx: usize = 0,
    /// serve's bind address (--host) and whether it also listens on the Tailscale address.
    host: [4]u8 = .{ 127, 0, 0, 1 },
    tailscale: bool = false,
    /// serve's --experts default ("": the usual file).
    experts_buf: [256]u8 = undefined,
    experts_len: u16 = 0,
    /// MTP drafts: auto (only with --mtp), on (the pulled head), off.
    mtp: enum { auto, on, off } = .auto,
    /// Caps on the RAM and VRAM serve plans with, MiB (0: what is free).
    ram_mib: u64 = 0,
    vram_mib: u64 = 0,
    /// serve's VRAM knobs for a shared card, MiB (vram_knobs.zig; null: unset).
    vram_keep_mib: ?u64 = null,
    expert_cache_max_mib: ?u64 = null,
    /// Opt-in error reports (cli/telemetry.zig): off unless explicitly turned on.
    telemetry: Telemetry = .off,
    /// `zn setup` asked the telemetry question once and remembers the answer.
    telemetry_asked: bool = false,

    pub fn experts(self: *const SavedConfig) []const u8 {
        return self.experts_buf[0..self.experts_len];
    }
    pub fn setExperts(self: *SavedConfig, v: []const u8) bool {
        if (v.len > self.experts_buf.len) return false;
        @memcpy(self.experts_buf[0..v.len], v);
        self.experts_len = @intCast(v.len);
        return true;
    }

    pub fn gpus(self: *const SavedConfig) []const c_int {
        return self.ordinals[0..self.n_ordinals];
    }
};

fn addOrdinal(cfg: *SavedConfig, v: i64) bool {
    const o = std.math.cast(c_int, v) orelse return false;
    if (o < 0 or cfg.n_ordinals == max_gpus) return false;
    for (cfg.gpus()) |g| if (g == o) return false;
    cfg.ordinals[cfg.n_ordinals] = o;
    cfg.n_ordinals += 1;
    return true;
}

/// "all", "" or a comma list ("1", "0,1"); false (and no ordinals) on anything else.
pub fn parseOrdinals(cfg: *SavedConfig, s: []const u8) bool {
    cfg.n_ordinals = 0;
    if (s.len == 0 or std.mem.eql(u8, s, "all")) return true;
    var it = std.mem.splitScalar(u8, s, ',');
    while (it.next()) |part| {
        const v = std.fmt.parseInt(i64, std.mem.trim(u8, part, " "), 10) catch null;
        if (v == null or !addOrdinal(cfg, v.?)) {
            cfg.n_ordinals = 0;
            return false;
        }
    }
    return true;
}

/// config.json, current or old format; missing or bad fields keep their defaults.
pub fn parseConfig(raw: []const u8) SavedConfig {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), raw, .{}) catch return .{};
    if (v != .object) return .{};
    const o = v.object;
    var cfg: SavedConfig = .{};
    if (o.get("version")) |x| {
        // a newer zinc wrote it: its layout is unknown here
        if (x != .integer or x.integer < 1 or x.integer > schema_version) return .{};
        cfg.version = @intCast(x.integer);
    }
    if (o.get("ascii_only")) |x| if (x == .bool) {
        cfg.ascii_only = x.bool;
    };
    if (o.get("ctx")) |x| if (x == .integer) {
        cfg.ctx = std.math.cast(usize, x.integer) orelse 0;
    };
    if (o.get("device_mode")) |x| if (x == .string) {
        cfg.mode = std.meta.stringToEnum(DeviceMode, x.string) orelse .auto;
    };
    if (o.get("gpu_ordinals")) |x| switch (x) {
        .string => |s| _ = parseOrdinals(&cfg, s), // old format
        .array => |arr| for (arr.items) |e| {
            if (e != .integer or !addOrdinal(&cfg, e.integer)) {
                cfg.n_ordinals = 0;
                break;
            }
        },
        else => {},
    };
    if (o.get("host")) |x| if (x == .string) {
        if (@import("../server/access.zig").parse4(x.string)) |h| cfg.host = h;
    };
    if (o.get("tailscale")) |x| if (x == .bool) {
        cfg.tailscale = x.bool;
    };
    if (o.get("experts")) |x| if (x == .string) {
        _ = cfg.setExperts(x.string);
    };
    if (o.get("mtp")) |x| if (x == .string) {
        cfg.mtp = std.meta.stringToEnum(@TypeOf(cfg.mtp), x.string) orelse .auto;
    };
    if (o.get("telemetry")) |x| if (x == .string) {
        cfg.telemetry = std.meta.stringToEnum(Telemetry, x.string) orelse .off;
    };
    if (o.get("telemetry_asked")) |x| if (x == .bool) {
        cfg.telemetry_asked = x.bool;
    };
    inline for (.{ "ram_mib", "vram_mib" }) |k| if (o.get(k)) |x| if (x == .integer) {
        @field(cfg, k) = std.math.cast(u64, x.integer) orelse 0;
    };
    inline for (.{ "vram_keep_mib", "expert_cache_max_mib" }) |k| if (o.get(k)) |x| if (x == .integer) {
        @field(cfg, k) = std.math.cast(u64, x.integer);
    };
    cfg.cpu_only = cfg.mode == .cpu;
    if (cfg.n_ordinals > 0) cfg.gpu_ordinal = cfg.ordinals[0];
    return cfg;
}

/// The file for `cfg`: "gpu_ordinals" is "all" or a list of numbers.
pub fn formatConfig(buf: []u8, cfg: SavedConfig) ![]u8 {
    var w: std.Io.Writer = .fixed(buf);
    try w.print("{{\n  \"version\": {d},\n  \"device_mode\": \"{t}\",\n  \"gpu_ordinals\": ", .{ schema_version, cfg.mode });
    if (cfg.n_ordinals == 0) try w.writeAll("\"all\"") else {
        try w.writeByte('[');
        for (cfg.gpus(), 0..) |g, i| try w.print("{s}{d}", .{ if (i > 0) ", " else "", g });
        try w.writeByte(']');
    }
    try w.print(",\n  \"ascii_only\": {},\n  \"ctx\": {d},\n  \"host\": \"{d}.{d}.{d}.{d}\",\n  \"tailscale\": {},\n  \"experts\": ", .{ cfg.ascii_only, cfg.ctx, cfg.host[0], cfg.host[1], cfg.host[2], cfg.host[3], cfg.tailscale });
    try std.json.Stringify.value(cfg.experts(), .{}, &w);
    try w.print(",\n  \"mtp\": \"{t}\",\n  \"ram_mib\": {d},\n  \"vram_mib\": {d},\n", .{ cfg.mtp, cfg.ram_mib, cfg.vram_mib });
    // null when unset, so a merge drops an old value (mergeJson keeps keys not written)
    inline for (.{ "vram_keep_mib", "expert_cache_max_mib" }) |k| if (@field(cfg, k)) |v| try w.print("  \"" ++ k ++ "\": {d},\n", .{v}) else try w.writeAll("  \"" ++ k ++ "\": null,\n");
    try w.print("  \"telemetry\": \"{t}\",\n  \"telemetry_asked\": {}\n}}\n", .{ cfg.telemetry, cfg.telemetry_asked });
    return w.buffered();
}

/// Read ~/.zinc/config.json if saved by `zn wizard`.
pub fn loadDeviceConfig(io: std.Io, home: []const u8) SavedConfig {
    var path_buf: [512]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "{s}/{s}/config.json", .{ home, config.dataDirName(io, home) }) catch return .{};
    var buf: [64 << 10]u8 = undefined;
    const raw = std.Io.Dir.cwd().readFile(io, path, &buf) catch return .{};
    return parseConfig(raw);
}

pub fn saveDeviceConfig(io: std.Io, home: []const u8, cfg: SavedConfig) !void {
    var dir_buf: [512]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{ home, config.dataDirName(io, home) });
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    @import("../server/settings_api.zig").privateDir(arena.allocator(), io, dir_path);

    var file_buf: [512]u8 = undefined;
    const file_path = try std.fmt.bufPrint(&file_buf, "{s}/config.json", .{dir_path});

    var json_buf: [2048]u8 = undefined;
    const content = try formatConfig(&json_buf, cfg);
    // keys this version does not know (another tool's) are kept
    var old_buf: [64 << 10]u8 = undefined;
    const old = std.Io.Dir.cwd().readFile(io, file_path, &old_buf) catch "";
    const merged = mergeJson(arena.allocator(), old, content) catch content;
    const tmp = try std.fmt.allocPrint(arena.allocator(), "{s}.tmp", .{file_path});
    // 0600: it may hold the API key (api_key)
    const win = @import("builtin").os.tag == .windows;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = merged, .flags = .{ .permissions = if (win) .default_file else .fromMode(0o600) } });
    if (comptime !win) {
        const z = try arena.allocator().dupeSentinel(u8, tmp, 0);
        _ = std.c.chmod(z, 0o600); // an old .tmp left behind keeps its mode otherwise
    }
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), file_path, io);
}

/// `new`'s keys over `old`'s (both JSON objects), indented.
fn mergeJson(a: std.mem.Allocator, old: []const u8, new: []const u8) ![]const u8 {
    var o = std.json.parseFromSliceLeaky(std.json.Value, a, old, .{}) catch return error.Bad;
    const n = try std.json.parseFromSliceLeaky(std.json.Value, a, new, .{});
    if (o != .object or n != .object) return error.Bad;
    var it = n.object.iterator();
    while (it.next()) |e| try o.object.put(a, e.key_ptr.*, e.value_ptr.*);
    return std.fmt.allocPrint(a, "{f}\n", .{std.json.fmt(o, .{ .whitespace = .indent_2 })});
}

/// The wizard's answer: "c", "a" or Enter (all), or GPU numbers ("1", "0,1") below `n_gpus`.
pub fn parseChoice(raw: []const u8, n_gpus: usize) ?SavedConfig {
    var cfg: SavedConfig = .{};
    if (std.mem.eql(u8, raw, "c")) {
        cfg.mode = .cpu;
        cfg.cpu_only = true;
        return cfg;
    }
    if (raw.len == 0 or std.mem.eql(u8, raw, "a")) {
        cfg.mode = if (n_gpus > 1) .multi_gpu else if (n_gpus == 1) .single_gpu else .cpu;
        cfg.cpu_only = n_gpus == 0;
        return cfg;
    }
    if (!parseOrdinals(&cfg, raw) or cfg.n_ordinals == 0) return null;
    for (cfg.gpus()) |g| if (@as(usize, @intCast(g)) >= n_gpus) return null;
    cfg.mode = if (cfg.n_ordinals > 1) .multi_gpu else .single_gpu;
    cfg.gpu_ordinal = cfg.ordinals[0];
    return cfg;
}

/// `zn setup|wizard|devices`: only --yes/--list/--web/--port N; the first other arg errors.
pub fn badSetupArg(cmd: []const u8, args: []const []const u8, out: *std.Io.Writer) !?u8 {
    var u: [128]u8 = undefined;
    const usage = try std.fmt.bufPrint(&u, "usage: zn {s} [--yes] [--list] [--web [--port N]]\n", .{cmd});
    var web = false;
    for (args) |a| if (std.mem.eql(u8, a, "--web")) {
        web = true;
    };
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--port")) {
            if (!web or i + 1 >= args.len or std.fmt.parseInt(u16, args[i + 1], 10) catch null == null)
                return @as(?u8, try @import("cli_io.zig").badFlag(out, cmd, a, usage));
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, a, "--yes") or std.mem.eql(u8, a, "--list") or std.mem.eql(u8, a, "--web")) continue;
        return @as(?u8, try @import("cli_io.zig").badFlag(out, cmd, a, usage));
    }
    return null;
}

/// Interactive (or --list non-interactive) device wizard for choosing single GPU,
/// multi-GPU pool (e.g. GTX 1080 + 1070), or CPU-only mode.
/// `auto` (--yes): every default, downloads and the experts build included.
pub fn runWizard(io: std.Io, alloc: std.mem.Allocator, list_only: bool, auto: bool, out: *std.Io.Writer) !void {
    const gpus = try pool.discoverAll(alloc);
    defer alloc.free(gpus);
    const ram_gib = preflight.probeTotalRamGib(io);
    const nvcc = findNvcc(io);

    try out.print("\x1b[1;36mzinc setup\x1b[0m\n", .{});
    var ask = setup.Ask.open();
    ask.auto = auto;
    if (!list_only and try setup.whereAsk(ask, out)) try setup.execWeb(out);
    try out.print("\x1b[1mHardware\x1b[0m\n", .{});
    try out.print("  RAM:  {d:.1} GiB\n", .{ram_gib});
    try out.print("  nvcc: {s}\n", .{nvcc orelse "not found (using built-in per-gen CUDA PTX via libcuda.so.1)"});
    try out.print("  GPUs: {d} detected\n", .{gpus.len});

    var total_vram: u64 = 0;
    for (gpus, 0..) |*g, i| {
        total_vram += g.vram_free;
        const tot_gib = @as(f64, @floatFromInt(g.vram_total)) / (1024.0 * 1024.0 * 1024.0);
        const free_gib = @as(f64, @floatFromInt(g.vram_free)) / (1024.0 * 1024.0 * 1024.0);
        const tag = switch (g.vendor) {
            .nvidia_cuda => g.nv_gen.label(),
            .amd_rocm => "AMD ROCm HIP",
            .intel_ze => "Intel Level Zero",
        };
        try out.print("    [{d}] {s} — {s} ({d:.1}/{d:.1} GiB free)\n", .{ i, g.nameSlice(), tag, free_gib, tot_gib });
    }

    if (gpus.len > 1) {
        const split = try pool.planMultiGpuSplit(alloc, gpus, 40);
        defer alloc.free(split);
        const sum_gib = @as(f64, @floatFromInt(total_vram)) / (1024.0 * 1024.0 * 1024.0);
        try out.print("    [a] All {d} GPUs ({d:.1} GiB free combined; decode uses the first one until multi-GPU is built). Planned split:\n", .{ gpus.len, sum_gib });
        for (split) |s| {
            try out.print("        GPU {d} -> layers {d}..{d}{s}\n", .{
                s.gpu_index, s.layer_start, s.layer_end - 1, if (s.holds_lm_head) " + lm_head" else "",
            });
        }
    }
    try out.print("    [c] CPU-only mode\n", .{});
    try out.flush();

    if (list_only) return;

    try out.print("\nChoose target [a / 0..{d} / c] (Enter = auto): ", .{if (gpus.len > 0) gpus.len - 1 else 0});
    try out.flush();

    var in_buf: [64]u8 = undefined;
    const raw = ask.line(&in_buf);
    var cfg = parseChoice(raw, gpus.len) orelse {
        try out.print("zn: '{s}' is not a choice (a, c, or GPU numbers like 0 or 0,1 below {d}); nothing saved\n", .{ raw, gpus.len });
        try out.flush();
        return;
    };

    try out.print("Filter prompt text to ASCII (replace accents and punctuation, drop other scripts)? [y/N]: ", .{});
    try out.flush();
    var yn_buf: [16]u8 = undefined;
    const yn = ask.line(&yn_buf);
    cfg.ascii_only = yn.len > 0 and (yn[0] == 'y' or yn[0] == 'Y');

    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    // model files, memory, context and agents
    const data_dir = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ home, config.dataDirName(io, home) });
    defer alloc.free(data_dir);
    cfg.ctx = try setup.run(io, alloc, ask, home, data_dir, ram_gib, out);
    keepServeChoices(&cfg, loadDeviceConfig(io, home));
    cfg.tailscale = try tailscaleAsk(ask, out, cfg.tailscale);
    try showPlan(io, alloc, cfg, gpus, data_dir, out);
    try saveDeviceConfig(io, home, cfg);
    // telemetry: asked once, after the main setup (cli/telemetry.zig); --yes never turns it on
    _ = @import("telemetry.zig").setupAsk(ask, out, home, io, alloc, cfg.telemetry == .on) catch {};
    // the answer is already in the file; re-read so the saved line below stays true
    cfg = loadDeviceConfig(io, home);
    if (cfg.n_ordinals == 0) {
        try out.print("zn: saved {t}{s} -> {s}/config.json\n", .{ cfg.mode, if (cfg.cpu_only) "" else " (all GPUs)", data_dir });
    } else {
        try out.print("zn: saved {t} {any} -> {s}/config.json\n", .{ cfg.mode, cfg.gpus(), data_dir });
    }
    if (try @import("running.zig").ensureKey(io, alloc, data_dir)) |p| {
        try out.print("zn: made an API key (needed for MCP edits, restarts, remote clients, and Tailscale devices beyond chat) -> {s}\n", .{p});
        alloc.free(p);
    }
    if (try setup.smokeTest(io, alloc, data_dir, out)) {
        try setup.claudeStep(alloc, ask, out);
        try setup.nextSteps(out);
    }
}

/// The serve settings (admin page) survive a new device choice.
fn keepServeChoices(cfg: *SavedConfig, old: SavedConfig) void {
    cfg.host = old.host;
    cfg.tailscale = old.tailscale;
    cfg.experts_buf = old.experts_buf;
    cfg.experts_len = old.experts_len;
    cfg.mtp = old.mtp;
    cfg.ram_mib = old.ram_mib;
    cfg.vram_mib = old.vram_mib;
    cfg.vram_keep_mib = old.vram_keep_mib;
    cfg.expert_cache_max_mib = old.expert_cache_max_mib;
    cfg.telemetry = old.telemetry;
    cfg.telemetry_asked = old.telemetry_asked;
}

/// "Also reachable over Tailscale?" when this machine has a Tailscale address.
fn tailscaleAsk(ask: setup.Ask, out: *std.Io.Writer, current: bool) !bool {
    const a = @import("../server/access.zig").tailscaleAddr() orelse return current;
    if (ask.auto) return current;
    var q: [160]u8 = undefined;
    const text = try std.fmt.bufPrint(&q, "\nAlso reachable over Tailscale (http://{d}.{d}.{d}.{d}:8080; tailnet devices chat without the key, the rest needs it)?", .{ a[0], a[1], a[2], a[3] });
    return ask.yes(out, text, current);
}

/// Where the model's parts would go with these choices (serve's defaults: 3 sessions).
fn showPlan(io: std.Io, alloc: std.mem.Allocator, cfg: SavedConfig, gpus: []const pool.GpuDevice, data_dir: []const u8, out: *std.Io.Writer) !void {
    const i: usize = @intCast(@max(0, cfg.gpu_ordinal));
    const vram: ?u64 = if (cfg.cpu_only or i >= gpus.len) null else gpus[i].vram_free;
    const mtp_path = try std.fmt.allocPrint(alloc, "{s}/models/mtp.safetensors", .{data_dir});
    const mtp = if (std.Io.Dir.cwd().statFile(io, mtp_path, .{})) |_| true else |_| false;
    try out.writeAll("\n\x1b[36mPlan\x1b[0m \x1b[2m(VRAM and RAM free now; `zn plan` shows it again)\x1b[0m\n  ");
    // ctx 0: what the RAM budget holds (serve's default on a small box), at most 1M
    try plan.dry(io, alloc, .{ .ctx = if (cfg.ctx > 0) cfg.ctx else 1 << 20, .sessions = 3, .mtp = mtp }, vram, null, false, out);
}

test {
    // tests of CLI files root.zig does not export
    _ = setup;
    _ = @import("setup_steps.zig");
    _ = @import("load.zig");
}

test "config: current format round trip" {
    var cfg = parseChoice("2,0", 3).?;
    cfg.ascii_only = true;
    cfg.ctx = 131072;
    var buf: [512]u8 = undefined;
    const back = parseConfig(try formatConfig(&buf, cfg));
    try std.testing.expectEqual(@as(u8, schema_version), back.version);
    try std.testing.expectEqual(DeviceMode.multi_gpu, back.mode);
    try std.testing.expectEqualSlices(c_int, &.{ 2, 0 }, back.gpus());
    try std.testing.expectEqual(@as(c_int, 2), back.gpu_ordinal);
    try std.testing.expect(back.ascii_only and !back.cpu_only);
    try std.testing.expectEqual(@as(usize, 131072), back.ctx);
    cfg.host = .{ 0, 0, 0, 0 };
    cfg.tailscale = true;
    cfg.telemetry = .on;
    cfg.telemetry_asked = true;
    try std.testing.expect(cfg.setExperts("/x/\"e\".q4x"));
    cfg.mtp = .off;
    cfg.ram_mib = 24576;
    const more = parseConfig(try formatConfig(&buf, cfg));
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 0 }, more.host);
    try std.testing.expect(more.tailscale and more.mtp == .off and more.ram_mib == 24576 and more.vram_mib == 0);
    try std.testing.expect(more.vram_keep_mib == null and more.expert_cache_max_mib == null);
    cfg.vram_keep_mib = 3072;
    cfg.expert_cache_max_mib = 0; // no VRAM expert cache at all: a value, not unset
    const knobs = parseConfig(try formatConfig(&buf, cfg));
    try std.testing.expect(knobs.vram_keep_mib.? == 3072 and knobs.expert_cache_max_mib.? == 0);
    try std.testing.expectEqualStrings("/x/\"e\".q4x", more.experts());
    try std.testing.expectEqual(Telemetry.on, more.telemetry);
    try std.testing.expect(more.telemetry_asked);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const m = try mergeJson(arena.allocator(), "{\"other\": 1, \"ctx\": 5}", "{\"ctx\": 7}");
    try std.testing.expect(std.mem.indexOf(u8, m, "\"other\": 1") != null and std.mem.indexOf(u8, m, "\"ctx\": 7") != null);
    const all = parseConfig(try formatConfig(&buf, parseChoice("a", 2).?));
    try std.testing.expectEqual(DeviceMode.multi_gpu, all.mode);
    try std.testing.expectEqual(@as(usize, 0), all.gpus().len);
    try std.testing.expect(parseConfig(try formatConfig(&buf, parseChoice("c", 2).?)).cpu_only);
}

test "config: old string format still reads" {
    const one = parseConfig("{\n  \"device_mode\": \"single_gpu\",\n  \"gpu_ordinals\": \"1\",\n  \"ascii_only\": true,\n  \"ctx\": 32768\n}\n");
    try std.testing.expectEqual(@as(u8, 0), one.version);
    try std.testing.expectEqual(@as(c_int, 1), one.gpu_ordinal);
    try std.testing.expect(one.ascii_only);
    try std.testing.expectEqual(@as(usize, 32768), one.ctx);
    const all = parseConfig("{\"device_mode\": \"multi_gpu\", \"gpu_ordinals\": \"all\", \"ascii_only\": false, \"ctx\": 0}");
    try std.testing.expectEqual(DeviceMode.multi_gpu, all.mode);
    try std.testing.expectEqual(@as(usize, 0), all.gpus().len);
    const cpu = parseConfig("{\"device_mode\": \"cpu\", \"gpu_ordinals\": \"\", \"ascii_only\": false, \"ctx\": 0}");
    try std.testing.expect(cpu.cpu_only);
    // stray text the old wizard saved as-is: ignored, not device 0 by accident of parsing
    const junk = parseConfig("{\"device_mode\": \"single_gpu\", \"gpu_ordinals\": \"x\", \"ctx\": -5}");
    try std.testing.expectEqual(@as(usize, 0), junk.gpus().len);
    try std.testing.expectEqual(@as(usize, 0), junk.ctx);
}

test "config: bad files and answers" {
    try std.testing.expectEqual(DeviceMode.auto, parseConfig("not json").mode);
    try std.testing.expectEqual(DeviceMode.auto, parseConfig("[1,2]").mode);
    try std.testing.expect(!parseConfig("{\"version\": 3, \"device_mode\": \"cpu\"}").cpu_only);
    try std.testing.expect(!parseConfig("{\"version\": -1, \"device_mode\": \"cpu\"}").cpu_only);
    // a "cpu" string elsewhere no longer means CPU-only
    try std.testing.expect(!parseConfig("{\"device_mode\": \"single_gpu\", \"note\": \"cpu\"}").cpu_only);
    try std.testing.expectEqual(@as(usize, 0), parseConfig("{\"gpu_ordinals\": [0, -1]}").gpus().len);
    try std.testing.expectEqual(@as(usize, 0), parseConfig("{\"gpu_ordinals\": [99999999999]}").gpus().len);
    try std.testing.expect(parseChoice("2", 2) == null);
    try std.testing.expect(parseChoice("x", 2) == null);
    try std.testing.expect(parseChoice("0,0", 2) == null);
    try std.testing.expect(parseChoice("1\"}", 2) == null);
    try std.testing.expectEqual(@as(c_int, 1), parseChoice("1", 2).?.gpu_ordinal);
}

test "setup/wizard/devices: an unknown flag names the flag, shows usage, exits nonzero" {
    const testing = std.testing;
    for ([_][]const u8{ "setup", "wizard", "devices" }) |cmd| {
        var out: std.Io.Writer.Allocating = .init(testing.allocator);
        defer out.deinit();
        const code = try badSetupArg(cmd, &.{"--bogus"}, &out.writer);
        try testing.expectEqual(@as(usize, @backingInt(@import("../config.zig").ExitCode.usage)), code.?);
        var mb: [64]u8 = undefined;
        const want = try std.fmt.bufPrint(&mb, "zn {s}: unknown flag '--bogus'\n", .{cmd});
        try testing.expect(std.mem.indexOf(u8, out.written(), want) != null);
        try testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn ") != null);
    }
    // known flags still pass (including the internal --web handover)
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try testing.expect(try badSetupArg("setup", &.{ "--yes", "--web", "--port", "9090" }, &out.writer) == null);
    // --port without --web is a usage error
    var out2: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out2.deinit();
    const c2 = try badSetupArg("setup", &.{ "--port", "9000" }, &out2.writer);
    try testing.expectEqual(@as(usize, @backingInt(@import("../config.zig").ExitCode.usage)), c2.?);
}
