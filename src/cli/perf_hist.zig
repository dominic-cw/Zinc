//! `zn bench model` records: the JSON line, validity, history and compare.
const std = @import("std");
const Proc = @import("perf_env.zig").Proc;

/// Repeats of one measurement: median and spread ((max - min) / median).
pub const Stat = struct {
    median: f64 = 0,
    spread: f64 = 0,
    runs: []const f64 = &.{},

    pub fn of(a: std.mem.Allocator, runs: []const f64) !Stat {
        if (runs.len == 0) return .{};
        const s = try a.dupe(f64, runs);
        std.mem.sort(f64, s, {}, std.sort.asc(f64));
        const n = s.len;
        const med = if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2;
        return .{ .median = med, .spread = if (med > 0) (s[n - 1] - s[0]) / med else 0, .runs = try a.dupe(f64, runs) };
    }
};

pub const Kl = struct { positions: usize = 0, mean: f64 = 0, p99: f64 = 0, top1: f64 = 0, ppl: f64 = 0, ppl_ref: f64 = 0 };
pub const Spec = struct { decode: Stat = .{}, tokens_per_round: f64 = 0, accepted: f64 = 0 };

pub const Record = struct {
    v: u32 = 1,
    time: i64 = 0,
    suite: []const u8 = "real", // "real" or "dry": never compared with each other
    key: []const u8 = "", // machine + config: compare only within one key
    valid: bool = true,
    invalid: []const []const u8 = &.{},
    commit: []const u8 = "",
    build: []const u8 = "", // optimize mode + target CPU
    host: []const u8 = "",
    cpu: []const u8 = "",
    gpu: []const u8 = "",
    cpus: usize = 0,
    governor: []const u8 = "",
    ram_total: u64 = 0,
    ram_avail: u64 = 0,
    swap_used: u64 = 0,
    vram_free: ?u64 = null, // free at start, before the trunk upload
    vram_total: ?u64 = null,
    vram_other: u64 = 0, // total less free at start, less our kernels: other processes (and the context)
    placed_trunk_bytes: u64 = 0, // the startup plan actually achieved (placement.current)
    placed_trunk_fits: bool = true,
    trunk_off: u64 = 0, // trunk bytes left on the CPU at start (gpu_opt.pending.missing)
    placed_mirror_cap: usize = 0,
    placed_mtp_bytes: u64 = 0,
    placed_experts_bytes: u64 = 0, // resident layers plus cache, VRAM
    full_trunk_bytes: u64 = 0, // what the same plan puts on this card at its total VRAM
    full_trunk_fits: bool = true,
    full_mirror_cap: usize = 0,
    full_mtp_bytes: u64 = 0,
    plan: []const u8 = "",
    experts: []const u8 = "", // ram (copied), locked, mapped, none
    experts_path: []const u8 = "",
    load_start: f64 = 0,
    load_end: f64 = 0,
    majflt_load: u64 = 0,
    majflt_run: u64 = 0,
    swap_pages_run: u64 = 0,
    swap_out_run: u64 = 0,
    anon_refaults_run: u64 = 0,
    top_rss: []const Proc = &.{},
    env: []const []const u8 = &.{},
    threads: usize = 0,
    short_tokens: usize = 0,
    long_tokens: usize = 0,
    decode_tokens: usize = 0,
    repeats: usize = 0,
    decode_short: Stat = .{},
    decode_long: Stat = .{},
    prefill_long: Stat = .{},
    spec: ?Spec = null,
    kl: ?Kl = null,
};

/// When a run says nothing about the code: thresholds (flags; defaults uncalibrated).
pub const Limits = struct {
    max_load: f64 = 12,
    max_majflt: u64 = 1000, // anonymous refaults (not file faults: the PLE rows come from disk)
    max_swap_pages: u64 = 256, // swapped out
};

/// The reasons `r` is invalid under `l` (appended to `extra`, e.g. short reps).
pub fn judge(a: std.mem.Allocator, r: *Record, l: Limits, extra: []const []const u8) !void {
    var why: std.ArrayList([]const u8) = .empty;
    try why.appendSlice(a, extra);
    if (std.mem.eql(u8, r.experts, "mapped")) try why.append(a, "experts file-mapped, not in RAM");
    // VRAM shortage from other processes, two cases only. A normal desktop (compositor,
    // Discord, browser) holds ~1-2.7 GiB on an 8 GiB card and shrinks the mirror/MTP --
    // that stays VALID; the header prints the figures so a reader can see it. INVALID:
    // (a) the trunk did not fit, or part of it stayed off the GPU, while it fits at the
    // card's total (a card too small on both plans is not this), or (b) other processes
    // held more than 45% of the card: well past a desktop (2.5-2.7 of 8 GiB here, ~34%), a game-like
    // footprint (4.4 GiB held, 3.3 GiB free, case 12-13) that contends for the card.
    if (r.vram_total) |tot| if (tot > 0) {
        const trunk_short = r.vram_other > 0 and (!r.placed_trunk_fits or r.trunk_off > 0) and r.full_trunk_fits;
        const heavy = @as(f64, @floatFromInt(r.vram_other)) > 0.45 * @as(f64, @floatFromInt(tot));
        if (trunk_short) try why.append(a, try std.fmt.allocPrint(a, "VRAM held by other processes ({d} MiB): trunk did not fit whole on the GPU though it fits at this card's total", .{r.vram_other >> 20}));
        if (heavy) try why.append(a, try std.fmt.allocPrint(a, "VRAM held by other processes ({d} MiB) over 45% of this card's total", .{r.vram_other >> 20}));
    };
    if (r.load_start > l.max_load) try why.append(a, try std.fmt.allocPrint(a, "load average {d:.1} > {d:.1}", .{ r.load_start, l.max_load }));
    if (r.anon_refaults_run > l.max_majflt) try why.append(a, try std.fmt.allocPrint(a, "{d} anonymous pages faulted back from swap while measuring > {d}", .{ r.anon_refaults_run, l.max_majflt }));
    if (r.swap_out_run > l.max_swap_pages) try why.append(a, try std.fmt.allocPrint(a, "{d} pages swapped out while measuring > {d}", .{ r.swap_out_run, l.max_swap_pages }));
    r.invalid = why.items;
    r.valid = why.items.len == 0;
}

pub fn line(a: std.mem.Allocator, r: Record) ![]u8 {
    return std.json.Stringify.valueAlloc(a, r, .{ .emit_null_optional_fields = false });
}

/// Append `r` to the history file (made with its directory when missing).
pub fn append(io: std.Io, a: std.mem.Allocator, path: []const u8, r: Record) !void {
    if (std.fs.path.dirname(path)) |d| try std.Io.Dir.cwd().createDirPath(io, d);
    const old = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256 << 20)) catch |e| switch (e) {
        error.FileNotFound => "",
        else => return e,
    };
    const body = try std.mem.concat(a, u8, &.{ old, try line(a, r), "\n" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = body });
}

/// Every record in the history file, oldest first; unreadable lines are skipped.
pub fn load(io: std.Io, a: std.mem.Allocator, path: []const u8) ![]Record {
    const body = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256 << 20)) catch |e| switch (e) {
        error.FileNotFound => return &.{},
        else => return e,
    };
    var l: std.ArrayList(Record) = .empty;
    var it = std.mem.tokenizeScalar(u8, body, '\n');
    while (it.next()) |s| {
        const r = std.json.parseFromSliceLeaky(Record, a, s, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch continue;
        try l.append(a, r);
    }
    return l.items;
}

/// The valid records with `key`, oldest first.
pub fn sameKey(a: std.mem.Allocator, hist: []const Record, key: []const u8) ![]const Record {
    var l: std.ArrayList(Record) = .empty;
    for (hist) |r| if (r.valid and std.mem.eql(u8, r.key, key)) try l.append(a, r);
    return l.items;
}

const Metric = struct { name: []const u8, get: *const fn (Record) ?Stat };
const metrics = [_]Metric{
    .{ .name = "decode short (tok/s)", .get = struct {
        fn f(r: Record) ?Stat {
            return r.decode_short;
        }
    }.f },
    .{ .name = "decode long (tok/s)", .get = struct {
        fn f(r: Record) ?Stat {
            return r.decode_long;
        }
    }.f },
    .{ .name = "prefill long (tok/s)", .get = struct {
        fn f(r: Record) ?Stat {
            return r.prefill_long;
        }
    }.f },
    .{ .name = "speculative (tok/s)", .get = struct {
        fn f(r: Record) ?Stat {
            return if (r.spec) |s| s.decode else null;
        }
    }.f },
};

/// Relative noise floor; KL's absolute tolerance (run-to-run ~0.015 with the expert cache).
pub const floor = 0.03;
pub const kl_tol = 0.02;

/// (max - min) / median of the last 5 records' medians: the between-run spread.
fn histSpread(prev: []const Record, m: Metric) f64 {
    var buf: [5]f64 = undefined;
    var n: usize = 0;
    var i = prev.len;
    while (i > 0 and n < 5) {
        i -= 1;
        if (m.get(prev[i])) |s| if (s.median > 0) {
            buf[n] = s.median;
            n += 1;
        };
    }
    if (n < 2) return 0;
    std.mem.sort(f64, buf[0..n], {}, std.sort.asc(f64));
    return (buf[n - 1] - buf[0]) / buf[n / 2];
}

/// Print `cur` against the last of `prev` (valid, same key); true when something regressed
/// beyond noise.
pub fn compare(cur: Record, prev: []const Record, out: *std.Io.Writer) !bool {
    if (prev.len == 0) {
        try out.writeAll("compare: no earlier valid record for this machine and config\n");
        return false;
    }
    const last = prev[prev.len - 1];
    try out.print("compare: against {s} ({d} s earlier; {d} valid records)\n", .{ last.commit, cur.time - last.time, prev.len });
    var bad = false;
    for (metrics) |m| {
        const n = m.get(cur) orelse continue;
        const o = m.get(last) orelse continue;
        if (o.median <= 0 or n.median <= 0) continue;
        const noise = @max(@max(floor, histSpread(prev, m)), @max(o.spread, n.spread));
        const d = (n.median - o.median) / o.median;
        const verdict = if (d < -noise) "REGRESSION" else if (d > noise) "better" else "within noise";
        bad = bad or d < -noise;
        try out.print("  {s:<22} {d:>8.2} -> {d:>8.2}  {s}{d:.1}%  (noise {d:.1}%)  {s}\n", .{ m.name, o.median, n.median, sign(d), 100 * d, 100 * noise, verdict });
    }
    if (cur.kl != null and last.kl != null) {
        const d = cur.kl.?.mean - last.kl.?.mean;
        const verdict = if (d > kl_tol) "REGRESSION" else if (d < -kl_tol) "better" else "within noise";
        bad = bad or d > kl_tol;
        try out.print("  {s:<22} {d:>8.4} -> {d:>8.4}  {s}{d:.4}  (tol {d})  {s}\n", .{ "KL mean", last.kl.?.mean, cur.kl.?.mean, sign(d), d, kl_tol, verdict });
    }
    return bad;
}

fn sign(d: f64) []const u8 {
    return if (d >= 0) "+" else "";
}

test "median and spread" {
    var a = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer a.deinit();
    const s = try Stat.of(a.allocator(), &.{ 50, 54, 52 });
    try std.testing.expectEqual(@as(f64, 52), s.median);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 / 52.0), s.spread, 1e-12);
    try std.testing.expectEqual(@as(f64, 50), s.runs[0]);
    try std.testing.expectEqual(@as(f64, 2.5), (try Stat.of(a.allocator(), &.{ 3, 2 })).median);
}

test "validity rules" {
    var a = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer a.deinit();
    var r: Record = .{ .experts = "ram", .load_start = 1 };
    try judge(a.allocator(), &r, .{}, &.{});
    try std.testing.expect(r.valid);
    // file-backed faults and swap-ins alone (the PLE rows read from disk): still valid
    r = .{ .experts = "ram", .load_start = 1, .majflt_run = 100_000, .swap_pages_run = 9000 };
    try judge(a.allocator(), &r, .{}, &.{});
    try std.testing.expect(r.valid);
    r = .{ .experts = "mapped", .load_start = 20, .anon_refaults_run = 350_000, .swap_out_run = 9000 };
    try judge(a.allocator(), &r, .{}, &.{"short rep"});
    try std.testing.expect(!r.valid);
    try std.testing.expectEqual(@as(usize, 5), r.invalid.len);
}

test "VRAM held by other processes: a desktop stays valid, a game or a trunk shortfall does not" {
    const hal = @import("../gpu/hal.zig");
    const placement = @import("../engine/placement.zig");
    const mem = @import("../mem/mem.zig");
    // zero the ledger for the duration: FakeCard.free() subtracts vramHeld(), so an exact
    // 8 GiB card's figures below are the card's, not whatever this process already holds
    const saved_vram = mem.vram;
    const saved_kern = mem.kernels.load(.monotonic);
    defer {
        mem.vram = saved_vram;
        mem.kernels.store(saved_kern, .monotonic);
    }
    mem.vramReset();
    try std.testing.expectEqual(@as(u64, 0), mem.vramHeld());
    var a = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer a.deinit();
    const A = a.allocator();
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1024 * MiB;
    const record = struct {
        fn f(card: hal.FakeCard, w: placement.Want) Record {
            const free = card.free();
            const act = placement.plan(placement.qwen4, free, null, w);
            const full = placement.plan(placement.qwen4, card.total, null, w);
            return .{
                .experts = "ram",
                .load_start = 1,
                .vram_total = card.total,
                .vram_free = free,
                .vram_other = card.outside,
                .placed_trunk_bytes = act.trunk_bytes,
                .placed_trunk_fits = act.trunk_fits,
                .placed_mirror_cap = act.attn_cap,
                .placed_mtp_bytes = act.mtp_bytes,
                .placed_experts_bytes = act.xres_bytes + act.xcache_mb * MiB,
                .full_trunk_bytes = full.trunk_bytes,
                .full_trunk_fits = full.trunk_fits,
                .full_mirror_cap = full.attn_cap,
                .full_mtp_bytes = full.mtp_bytes,
            };
        }
    }.f;
    // a normal desktop: 1.2 GiB and 2.7 GiB held on an 8 GiB card shrink the placement
    // (the expert cache the plan can hold, r.placed_experts_bytes) but stay VALID --
    // 2.7 GiB is under the 45% line (3.6 GiB). (The mirror cap itself stays full at
    // these figures on this card: placement caps it at the 32K working context.)
    const w_mtp: placement.Want = .{ .mtp = true };
    const full_experts = blk: {
        const f = placement.plan(placement.qwen4, 8 * GiB, null, w_mtp);
        break :blk f.xres_bytes + f.xcache_mb * MiB;
    };
    inline for (.{ @as(u64, 1229), @as(u64, 2765) }) |held_mib| {
        const card: hal.FakeCard = .{ .total = 8 * GiB, .outside = held_mib * MiB };
        var r = record(card, w_mtp);
        try std.testing.expect(r.placed_experts_bytes < full_experts);
        try std.testing.expect(r.placed_trunk_fits and r.full_trunk_fits);
        try judge(A, &r, .{}, &.{});
        try std.testing.expect(r.valid);
    }
    // a game: 4.7 GiB held (the 12-13 shape: 4.4 GiB held, 3.3 GiB free) is over 45%
    {
        const card: hal.FakeCard = .{ .total = 8 * GiB, .outside = 4700 * MiB };
        var r = record(card, w_mtp);
        try std.testing.expect(r.vram_other > 8 * GiB * 35 / 100);
        try judge(A, &r, .{}, &.{});
        try std.testing.expect(!r.valid);
        try std.testing.expect(r.invalid.len == 1 and std.mem.indexOf(u8, r.invalid[0], "over 45% of this card's total") != null);
    }
    // clause (a) alone, under 45%: part of the trunk stayed off the GPU though it fits
    // at the card's total (the plan's own sizes need no other process' bytes simulated)
    {
        const card: hal.FakeCard = .{ .total = 8 * GiB, .outside = 1200 * MiB };
        var r = record(card, .{});
        try std.testing.expect(r.placed_trunk_fits and r.full_trunk_fits);
        r.trunk_off = 512 * MiB;
        try judge(A, &r, .{}, &.{});
        try std.testing.expect(!r.valid);
        try std.testing.expect(r.invalid.len == 1 and std.mem.indexOf(u8, r.invalid[0], "trunk did not fit whole") != null);
        // the same shortfall with nothing held by others is not this rule's business
        r.vram_other = 0;
        try judge(A, &r, .{}, &.{});
        try std.testing.expect(r.valid);
    }
    // small card: 2 GiB total, nothing held by others, trunk fits on neither plan: valid
    {
        const card: hal.FakeCard = .{ .total = 2 * GiB, .outside = 0 };
        var r = record(card, .{});
        try std.testing.expect(!r.placed_trunk_fits and !r.full_trunk_fits);
        try judge(A, &r, .{}, &.{});
        try std.testing.expect(r.valid);
    }
}

test "compare flags a drop beyond noise, not within it" {
    var a = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer a.deinit();
    const A = a.allocator();
    const old: Record = .{ .commit = "x", .decode_short = try Stat.of(A, &.{ 53, 53.5, 54 }), .kl = .{ .mean = 0.07 } };
    var w: std.Io.Writer.Allocating = .init(A);
    var cur: Record = .{ .decode_short = try Stat.of(A, &.{ 52.5, 53, 53.2 }), .kl = .{ .mean = 0.075 } };
    try std.testing.expect(!try compare(cur, &.{old}, &w.writer));
    cur.decode_short = try Stat.of(A, &.{ 16, 16.2, 16.1 });
    try std.testing.expect(try compare(cur, &.{old}, &w.writer));
    try std.testing.expect(std.mem.indexOf(u8, w.written(), "REGRESSION") != null);
    cur = .{ .decode_short = old.decode_short, .kl = .{ .mean = 0.2 } };
    try std.testing.expect(try compare(cur, &.{old}, &w.writer));
}
