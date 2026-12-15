//! GET /zinc/stats: the machine (CPU, RAM, swap, GPU) and the engine (throughput, context,
//! experts) as JSON for the chat UI's stats panel. Cheap: a few /proc reads, cuMemGetInfo, NVML.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const nvml = @import("nvml.zig");
const os = @import("../sys/os.zig");
const ledger = @import("../mem/mem.zig");

/// What the server knows (http.zig fills it in).
pub const Engine = struct {
    model: []const u8 = "",
    loaded: bool = false,
    generating: bool = false,
    context_used: usize = 0, // the last request's conversation, tokens
    context_limit: usize = 0,
    experts: []const u8 = "", // locked, cgroup (a floor), ram (copied), mapped, none; "" unknown
    expert_cache: ?Cache = null,
    vram_plan: ?@import("../engine/xadapt.zig").Report = null, // adaptive VRAM
    /// The last tool round's phases (ms) and the warm shells (tools/warm.zig).
    round: ?Round = null,
    warm_shells: ?@import("../tools/warm.zig").Stats = null,
    /// The startup plan's figures, beside what the ledger's accounts hold (memory.ledger).
    planned: ledger.Planned = .{},
    /// The retired GPU's failure (@errorName); null: GPU ok or none.
    gpu_error: ?[]const u8 = null,
    /// GPU path state: none | ok | retired (derived from gpu_error when unset).
    gpu_state: []const u8 = "none",
};

/// The last tool round: decode a call, execute it, prefill its result, next token.
pub const Round = struct {
    decode_ms: f64,
    execute_ms: f64,
    prefill_ms: f64,
    next_token_ms: f64,
};

/// hits/lookups: the cached layers' slots; uses/served: every routed decode entry and those
/// from VRAM (resident layers too), Strata's per-entry hit rate.
pub const Cache = struct { hits: u64, lookups: u64, fills: u64, uses: u64 = 0, served: u64 = 0 };

const Last = struct {
    prompt_tokens: usize,
    cached_tokens: usize,
    prefill_tok_s: ?f64,
    decode_tokens: usize,
    decode_tok_s: ?f64,
    ttft_ms: ?f64,
};

const max_cores = 512;
const Cpu = struct { busy: u64 = 0, total: u64 = 0 };

var lock: std.atomic.Mutex = .unlocked;
var last: ?Last = null;
var last_round: ?Round = null;
var prev: [max_cores + 1]Cpu = @splat(.{}); // [0]: all cores
var prev_n: usize = 0;

fn take() void {
    while (!lock.tryLock()) std.atomic.spinLoopHint();
}

/// The latest request's timings (each streamed timing chunk updates it).
pub fn record(prompt_n: usize, cache_n: usize, prompt_ms: f64, predicted_n: usize, predicted_ms: f64, ttft_ms: ?f64) void {
    take();
    defer lock.unlock();
    last = .{
        .prompt_tokens = prompt_n,
        .cached_tokens = cache_n,
        .prefill_tok_s = rate(prompt_n, prompt_ms),
        .decode_tokens = predicted_n,
        .decode_tok_s = rate(predicted_n, predicted_ms),
        .ttft_ms = ttft_ms,
    };
}

/// The last tool round's phases (loop.zig's Outcome.round).
pub fn recordRound(r: Round) void {
    take();
    defer lock.unlock();
    last_round = r;
}

fn rate(n: usize, ms: f64) ?f64 {
    return if (n == 0 or ms <= 0) null else @as(f64, @floatFromInt(n)) * 1000 / ms;
}

/// Lines `cpu`, `cpu0`... of /proc/stat into cpus ([0] the total); returns how many.
pub fn parseCpu(text: []const u8, cpus: []Cpu) usize {
    var n: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "cpu") or n == cpus.len) continue;
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        _ = f.next();
        var c: Cpu = .{};
        var i: usize = 0;
        while (f.next()) |v| : (i += 1) {
            if (i >= 8) break; // guest time is already in user
            const x = std.fmt.parseInt(u64, v, 10) catch 0;
            c.total += x;
            if (i != 3 and i != 4) c.busy += x; // idle, iowait
        }
        cpus[n] = c;
        n += 1;
    }
    return n;
}

/// A `Name:   123 kB` field of /proc/meminfo or /proc/self/status, in bytes.
pub fn field(text: []const u8, name: []const u8) ?u64 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, name) or line.len <= name.len or line[name.len] != ':') continue;
        var f = std.mem.tokenizeAny(u8, line[name.len + 1 ..], " \t");
        const v = std.fmt.parseInt(u64, f.next() orelse return null, 10) catch return null;
        return if (f.next()) |unit| (if (std.mem.eql(u8, unit, "kB")) v * 1024 else v) else v;
    }
    return null;
}

pub fn readFile(path: [*:0]const u8, buf: []u8) []const u8 {
    const fd = libc.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return "";
    defer _ = libc.close(fd);
    var n: usize = 0;
    while (n < buf.len) {
        const got = libc.read(fd, buf[n..].ptr, buf.len - n);
        if (got <= 0) break;
        n += @intCast(got);
    }
    return buf[0..n];
}

/// macOS: host_processor_info's ticks in parseCpu's layout.
fn macCpu(cpus: []Cpu) usize {
    var busy: [max_cores + 1]u64 = undefined;
    var total: [max_cores + 1]u64 = undefined;
    const n = os.macCpuTicks(busy[0..cpus.len], total[0..cpus.len]);
    for (cpus[0..n], busy[0..n], total[0..n]) |*c, b, t| c.* = .{ .busy = b, .total = t };
    return n;
}

fn share(now: Cpu, before: Cpu) ?f32 {
    if (now.total <= before.total) return null;
    const busy: f64 = @floatFromInt(now.busy -| before.busy);
    return @floatCast(busy / @as(f64, @floatFromInt(now.total - before.total)));
}

/// The stats as JSON. CPU utilization is since the previous call (null on the first).
pub fn json(alloc: std.mem.Allocator, eng: Engine) ![]u8 {
    var buf: [64 * 1024]u8 = undefined;
    var cpus: [max_cores + 1]Cpu = undefined;
    const n = if (os.darwin) macCpu(&cpus) else parseCpu(readFile("/proc/stat", &buf), &cpus);
    var per_core: [max_cores]f32 = undefined;
    var overall: ?f32 = null;
    var cores: usize = 0;

    take();
    const timing = last;
    const round = last_round;
    if (n == prev_n and n > 1) {
        overall = share(cpus[0], prev[0]);
        for (1..n) |i| per_core[i - 1] = share(cpus[i], prev[i]) orelse 0;
        cores = n - 1;
    }
    @memcpy(prev[0..n], cpus[0..n]);
    prev_n = n;
    lock.unlock();

    const mem = readFile("/proc/meminfo", &buf);
    const mm = os.macMem();
    const total = if (mm) |m| m.total else field(mem, "MemTotal") orelse 0;
    const avail = if (mm) |m| m.avail else field(mem, "MemAvailable") orelse 0;
    const swap_total = if (mm) |m| m.swap_total else field(mem, "SwapTotal") orelse 0;
    const swap_free = if (mm) |m| m.swap_total -| m.swap_used else field(mem, "SwapFree") orelse 0;
    var sbuf: [8 * 1024]u8 = undefined;
    const self = readFile("/proc/self/status", &sbuf);

    const vram = hal.Backend.memInfo();
    var lrows: [ledger.max_rows]ledger.Row = undefined;
    var lout: [ledger.max_rows]LedgerRow = undefined;
    const tot = ledgerTotals(vram);
    const rs = ledger.rows(&lrows, eng.planned, tot);
    for (rs, lout[0..rs.len]) |r, *o| o.* = .{ .pool = @tagName(r.pool), .account = r.name, .held = r.held, .plan = r.plan, .note = if (r.note.len > 0) r.note else null, .prefix = r.prefix };
    var ltext: std.Io.Writer.Allocating = .init(alloc);
    defer ltext.deinit();
    try ledger.table(rs, tot, &ltext.writer);
    const g = nvml.read();
    const has_gpu = vram != null or g != null;
    const r: nvml.Reading = g orelse .{};
    const cache = eng.expert_cache;
    return std.json.Stringify.valueAlloc(alloc, .{
        .cpu = .{
            .cores = if (n > 1) n - 1 else 0,
            .utilization = overall,
            .per_core = per_core[0..cores],
        },
        .memory = .{
            .total = total,
            .used = total -| avail,
            .available = avail,
            .swap_total = swap_total,
            .swap_used = swap_total -| swap_free,
            .process_rss = os.macRss() orelse field(self, "VmRSS"),
            .process_swap = field(self, "VmSwap"),
            .ledger = .{ .accounts = lout[0..rs.len], .table = ltext.written() },
        },
        .gpu = if (has_gpu) @as(?Gpu, .{
            .vram_total = if (vram) |v| v.total else null,
            .vram_used = if (vram) |v| v.total -| v.free else null,
            .vram_free = if (vram) |v| v.free else null,
            .utilization = r.utilization,
            .memory_utilization = r.memory_utilization,
            .temperature_c = r.temperature_c,
            .power_w = r.power_w,
            .power_limit_w = r.power_limit_w,
        }) else null,
        .engine = .{
            .model = eng.model,
            .loaded = eng.loaded,
            .generating = eng.generating,
            .context = .{ .used = eng.context_used, .limit = eng.context_limit },
            .experts = if (eng.experts.len > 0) eng.experts else null,
            .experts_warning = if (std.mem.eql(u8, eng.experts, "mapped")) @as(?[]const u8, @import("../engine/placement.zig").not_resident) else null,
            .expert_cache = if (cache) |c| @as(?CacheOut, .{
                .hits = c.hits,
                .lookups = c.lookups,
                .fills = c.fills,
                .hit_rate = if (c.lookups > 0) @as(f64, @floatFromInt(c.hits)) / @as(f64, @floatFromInt(c.lookups)) else null,
                .uses = c.uses,
                .served = c.served,
                .served_rate = if (c.uses > 0) @as(f64, @floatFromInt(c.served)) / @as(f64, @floatFromInt(c.uses)) else null,
            }) else null,
            .vram_plan = eng.vram_plan,
            .vram_limits = vramLimits(),
            .gpu = eng.gpu_state,
            .gpu_error = eng.gpu_error,
            .degraded = if (eng.gpu_error != null) @as(?bool, true) else null,
            .last = timing,
            .round = round,
            .warm_shells = eng.warm_shells,
            .tool_failures = toolFailures(),
        },
    }, .{ .emit_null_optional_fields = false });
}

/// The operator's VRAM knobs for a shared card when set (cli/vram_knobs.zig), MiB.
pub fn vramLimits() ?struct { keep_mb: ?u64, expert_cache_max_mb: ?u64 } {
    const pl = @import("../engine/placement.zig");
    const k = pl.keepSet();
    const c = pl.cacheMax();
    if (k == null and c == null) return null;
    return .{ .keep_mb = if (k) |v| v >> 20 else null, .expert_cache_max_mb = if (c) |v| v >> 20 else null };
}

const Gpu = struct {
    vram_total: ?u64,
    vram_used: ?u64,
    vram_free: ?u64,
    utilization: ?f32,
    memory_utilization: ?f32,
    temperature_c: ?u32,
    power_w: ?f32,
    power_limit_w: ?f32,
};

const LedgerRow = struct { pool: []const u8, account: []const u8, held: ?u64, plan: ?u64, note: ?[]const u8, prefix: ?u64 };

/// The ledger's pool lines now: the driver's VRAM, this process's share of it (NVML: the
/// context row), RssAnon and swap.
fn ledgerTotals(vram: anytype) ledger.Totals {
    const pa = ledger.procAnon();
    return .{ .vram = if (vram) |v| .{ .total = v.total, .free = v.free } else null, .rss_anon = pa.rss_anon, .swap = pa.swap, .proc_vram = if (vram != null) nvml.procVram() else null };
}

/// zn serve's table once at ready: the accounts holding or planning some bytes, then the
/// pools (one block; no "zn:" prefix, so the startup log passes it on as it is).
pub fn readyTable(planned: ledger.Planned, out: *std.Io.Writer) !void {
    var buf: [ledger.max_rows]ledger.Row = undefined;
    const tot = ledgerTotals(hal.Backend.memInfo());
    var keep: [ledger.max_rows]ledger.Row = undefined;
    var n: usize = 0;
    for (ledger.rows(&buf, planned, tot)) |r| if ((r.held orelse 0) > 0 or (r.plan orelse 0) > 0) {
        keep[n] = r;
        n += 1;
    };
    try ledger.table(keep[0..n], tot, out);
}

const CacheOut = struct { hits: u64, lookups: u64, fills: u64, hit_rate: ?f64, uses: u64, served: u64, served_rate: ?f64 };

/// Dropped/failed tool calls by kind (tool_fail.zig counters), for /zinc/stats.
const ToolFailures = struct { unparseable: u64, unknown_tool: u64, schema_mismatch: u64, truncated: u64, in_thinking: u64 };

fn toolFailures() ToolFailures {
    const c = @import("tool_fail.zig").counts();
    return .{ .unparseable = c[0], .unknown_tool = c[1], .schema_mismatch = c[2], .truncated = c[3], .in_thinking = c[4] };
}

test "parse /proc/stat and meminfo fields" {
    var cpus: [4]Cpu = undefined;
    const text = "cpu  10 0 10 70 10 0 0 0 5 0\ncpu0 5 0 5 35 5 0 0 0 0 0\ncpu1 5 0 5 35 5 0 0 0 0 0\nintr 1\n";
    try std.testing.expectEqual(@as(usize, 3), parseCpu(text, &cpus));
    try std.testing.expectEqual(Cpu{ .busy = 20, .total = 100 }, cpus[0]);
    try std.testing.expectEqual(@as(?f32, 0.5), share(.{ .busy = 30, .total = 120 }, cpus[0]));
    const mem = "MemTotal:       65536 kB\nVmRSS:\t  8 kB\nMemAvailable:   1024 kB\nHugePages_Total:       0\n";
    try std.testing.expectEqual(@as(?u64, 65536 * 1024), field(mem, "MemTotal"));
    try std.testing.expectEqual(@as(?u64, 0), field(mem, "HugePages_Total"));
    try std.testing.expectEqual(@as(?u64, 8192), field(mem, "VmRSS"));
    try std.testing.expectEqual(@as(?u64, null), field(mem, "Mem"));
}

test "ledger: the table at ready is one block of the accounts holding or planning something" {
    const a = std.testing.allocator;
    const req = ledger.ram.getPtr(.requests);
    req.take(5 << 20);
    defer req.give(5 << 20);
    var aw: std.Io.Writer.Allocating = .init(a);
    defer aw.deinit();
    try readyTable(.{ .trunk = 2 << 30, .ple = 0 }, &aw.writer);
    const t = aw.written();
    try std.testing.expect(std.mem.startsWith(u8, t, "pool  account   held      plan      note\n"));
    try std.testing.expect(std.mem.indexOf(u8, t, "\nvram  trunk     ") != null); // planned, even with nothing held
    try std.testing.expect(std.mem.indexOf(u8, t, "\nram   requests  ") != null); // held
    var lines = std.mem.splitScalar(u8, t, '\n');
    _ = lines.next(); // the header
    while (lines.next()) |l| { // no account with nothing held and nothing planned (ple: 0)
        if (l.len < 36 or std.mem.indexOf(u8, l, "total ") != null or std.mem.indexOf(u8, l, "RssAnon ") != null) continue;
        const plan = std.mem.trim(u8, l[26..36], " ");
        try std.testing.expect(!(std.mem.eql(u8, std.mem.trim(u8, l[16..26], " "), "0B") and (std.mem.eql(u8, plan, "-") or std.mem.eql(u8, plan, "0B"))));
    }
    try std.testing.expect(std.mem.indexOf(u8, t, "zn:") == null); // the startup log passes it on
}

fn num(v: std.json.Value) f64 {
    return if (v == .integer) @floatFromInt(v.integer) else v.float;
}

test "stats JSON: cpu on the second call, last timings, nulls left out" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: cpu and memory come from /proc (not probed yet)
    const a = std.testing.allocator;
    record(100, 20, 50, 10, 200, 61.5);
    const first = try json(a, .{ .model = "m", .loaded = true, .context_used = 5, .context_limit = 64, .experts = "locked" });
    defer a.free(first);
    const second = try json(a, .{ .expert_cache = .{ .hits = 3, .lookups = 4, .fills = 1 } });
    defer a.free(second);
    var p = try std.json.parseFromSlice(std.json.Value, a, second, .{});
    defer p.deinit();
    const o = p.value.object;
    try std.testing.expect(o.get("cpu").?.object.get("cores").?.integer > 0);
    try std.testing.expect(o.get("memory").?.object.get("total").?.integer > 0);
    try std.testing.expect(o.get("memory").?.object.get("process_rss").?.integer > 0);
    const led = o.get("memory").?.object.get("ledger").?.object;
    try std.testing.expect(std.mem.startsWith(u8, led.get("table").?.string, "pool  account   held      plan      note\n"));
    try std.testing.expectEqualStrings("trunk", led.get("accounts").?.array.items[1].object.get("account").?.string);
    const e = o.get("engine").?.object;
    try std.testing.expectEqual(@as(f64, 0.75), num(e.get("expert_cache").?.object.get("hit_rate").?));
    try std.testing.expectEqual(@as(f64, 2000), num(e.get("last").?.object.get("prefill_tok_s").?));
    try std.testing.expectEqual(@as(f64, 50), num(e.get("last").?.object.get("decode_tok_s").?));
    try std.testing.expectEqual(@as(f64, 61.5), num(e.get("last").?.object.get("ttft_ms").?));
    const tf = e.get("tool_failures").?.object;
    try std.testing.expect(tf.get("unparseable") != null and tf.get("unknown_tool") != null and tf.get("schema_mismatch") != null and tf.get("truncated") != null and tf.get("in_thinking") != null);
    try std.testing.expect(e.get("experts") == null);
    try std.testing.expect(std.mem.indexOf(u8, first, "\"experts\":\"locked\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, first, "\"context\":{\"used\":5,\"limit\":64}") != null);
    try std.testing.expect(std.mem.indexOf(u8, second, "null") == null);
}

test "stats JSON: mapped experts carry the warning, resident ones none" {
    const a = std.testing.allocator;
    const m = try json(a, .{ .experts = "mapped" });
    defer a.free(m);
    try std.testing.expect(std.mem.indexOf(u8, m, "\"experts_warning\":\"zn: WARNING: experts not resident") != null);
    const l = try json(a, .{ .experts = "locked" });
    defer a.free(l);
    try std.testing.expect(std.mem.indexOf(u8, l, "experts_warning") == null);
}

test "stats JSON: the shared-card VRAM knobs show when set, and are absent when not" {
    const a = std.testing.allocator;
    const pl = @import("../engine/placement.zig");
    if (std.c.getenv("ZINC_VRAM_KEEP_MB") != null or std.c.getenv("ZINC_XCACHE_MAX_MB") != null) return error.SkipZigTest;
    const saved = pl.want;
    defer pl.want = saved;
    const none = try json(a, .{});
    defer a.free(none);
    try std.testing.expect(std.mem.indexOf(u8, none, "vram_limits") == null);
    pl.want.keep = 3072 << 20;
    pl.want.xcache_max = 1024 << 20;
    const set = try json(a, .{});
    defer a.free(set);
    try std.testing.expect(std.mem.indexOf(u8, set, "\"vram_limits\":{\"keep_mb\":3072,\"expert_cache_max_mb\":1024}") != null);
}
