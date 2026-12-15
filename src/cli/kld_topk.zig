//! KL at scale: per-domain texts in windows (a fresh state each), the reference kept as
//! top-k logits per position (Q4ZT window files, ~0.5 KB a position at k 64 instead of
//! 1 MB), one file a window so a dump resumes. KL(P||Q) is over the reference's top k
//! plus one tail bucket: a lower bound on the full KL (log-sum inequality).
const std = @import("std");
const engine = @import("../engine/model.zig");
const kld = @import("kld.zig");
const shutdown = @import("../sys/shutdown.zig");

pub const Header = extern struct {
    magic: [4]u8 = "Q4ZT".*,
    version: u32 = 1,
    k: u32,
    vocab: u32,
    fingerprint: u64,
    tokens: u32, // in this window; positions = tokens - 1
    window: u32,
    domain: [16]u8 = @splat(0),
};

/// Per position: logsumexp, the next token's logit, then k ids and k logits, largest first.
pub fn recBytes(k: usize) usize {
    return 8 + 8 * k;
}

/// The `k` largest of `x` (ids and values, largest first).
pub fn topk(x: []const f32, ids: []u32, vals: []f32) void {
    const k = ids.len;
    var n: usize = 0;
    for (x, 0..) |v, i| {
        if (n == k and !(v > vals[k - 1])) continue;
        var j: usize = @min(n, k - 1);
        while (j > 0 and v > vals[j - 1]) : (j -= 1) {
            vals[j] = vals[j - 1];
            ids[j] = ids[j - 1];
        }
        vals[j] = v;
        ids[j] = @intCast(i);
        n = @min(n + 1, k);
    }
}

fn lse(x: []const f32) f64 {
    var m: f32 = -std.math.inf(f32);
    for (x) |v| m = @max(m, v);
    var s: f64 = 0;
    for (x) |v| s += @exp(@as(f64, v) - m);
    return @as(f64, m) + @log(s);
}

/// Run the model over one window and write its reference file to `w`.
pub fn saveWindow(model: *const engine.Model, st: *engine.State, ids: []const u32, fp: u64, k: usize, domain: []const u8, window: u32, batch: usize, w: *std.Io.Writer) !void {
    const V = model.cfg.vocab_size;
    var h: Header = .{ .k = @intCast(k), .vocab = @intCast(V), .fingerprint = fp, .tokens = @intCast(ids.len), .window = window };
    @memcpy(h.domain[0..@min(16, domain.len)], domain[0..@min(16, domain.len)]);
    try w.writeAll(std.mem.asBytes(&h));
    try w.writeAll(std.mem.sliceAsBytes(ids));
    const gpa = st.allocator;
    const tid = try gpa.alloc(u32, k);
    defer gpa.free(tid);
    const tv = try gpa.alloc(f32, k);
    defer gpa.free(tv);
    var ch = try kld.Chunks.init(gpa, ids, batch, V);
    defer gpa.free(ch.logits);
    while (try ch.next(model, st)) |rows| {
        try shutdown.check();
        for (0..rows.len / V) |i| {
            const t = ch.pos - rows.len / V + i;
            const row = rows[i * V ..][0..V];
            topk(row, tid, tv);
            const head = [2]f32{ @floatCast(lse(row)), row[ids[t + 1]] };
            try w.writeAll(std.mem.sliceAsBytes(&head));
            try w.writeAll(std.mem.sliceAsBytes(tid));
            try w.writeAll(std.mem.sliceAsBytes(tv));
        }
    }
    try w.flush();
}

/// One window's figures, kept for the per-domain summary and its intervals.
pub const Acc = struct {
    kls: std.ArrayList(f64) = .empty, // per position
    win_kl: std.ArrayList(f64) = .empty, // per window means
    win_top1: std.ArrayList(f64) = .empty,
    win_nll_ref: std.ArrayList(f64) = .empty,
    win_nll: std.ArrayList(f64) = .empty,
    top1: usize = 0,
    nll_ref: f64 = 0,
    nll: f64 = 0,
    mass: f64 = 0, // reference probability inside its top k

    pub fn deinit(a: *Acc, gpa: std.mem.Allocator) void {
        inline for (.{ &a.kls, &a.win_kl, &a.win_top1, &a.win_nll_ref, &a.win_nll }) |l| l.deinit(gpa);
    }
};

/// Per-row KL and top-1 for one candidate, with the window sums the block
/// bootstrap resamples. Paired mode keeps both candidates' rows aligned.
pub const Rows = struct {
    kl: std.ArrayList(f64) = .empty,
    top1: std.ArrayList(f64) = .empty, // 1 where the candidate's top token is the reference's
    win_sum: std.ArrayList(f64) = .empty, // per window: summed KL
    win_top1_sum: std.ArrayList(f64) = .empty,
    win_n: std.ArrayList(usize) = .empty,
    mass: f64 = 0, // summed reference probability inside the top k

    pub fn deinit(r: *Rows, gpa: std.mem.Allocator) void {
        inline for (.{ &r.kl, &r.top1, &r.win_sum, &r.win_top1_sum, &r.win_n }) |l| l.deinit(gpa);
    }
};

pub fn header(ref: []const u8) ?Header {
    if (ref.len < @sizeOf(Header)) return null;
    const h = std.mem.bytesToValue(Header, ref[0..@sizeOf(Header)]);
    if (!std.mem.eql(u8, &h.magic, "Q4ZT") or h.version != 1 or h.tokens < 2 or h.k == 0) return null;
    const want = @sizeOf(Header) + @as(usize, h.tokens) * 4 + (@as(usize, h.tokens) - 1) * recBytes(h.k);
    return if (ref.len == want) h else null;
}

/// Compare the model with one window file; add to `acc`.
pub fn compareWindow(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, ref: []const u8, fp: u64, batch: usize, acc: *Acc) !void {
    return fillRows(gpa, model, st, ref, fp, batch, acc, null);
}

fn fillRows(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, ref: []const u8, fp: u64, batch: usize, acc: *Acc, rows: ?*Rows) !void {
    const V = model.cfg.vocab_size;
    const h = header(ref) orelse return error.BadRef;
    if (h.vocab != V or h.fingerprint != fp) return error.BadRef;
    const n: usize = h.tokens;
    const k: usize = h.k;
    const ids = std.mem.bytesAsSlice(u32, ref[@sizeOf(Header)..][0 .. n * 4]);
    for (ids) |id| if (id >= V) return error.BadRef;
    const base = @sizeOf(Header) + n * 4;
    var ch = try kld.Chunks.init(st.allocator, ids, batch, V); // not the caller's arena: 32 MB a window
    defer st.allocator.free(ch.logits);
    var w_kl: f64 = 0;
    var w_top1: usize = 0;
    var w_ref: f64 = 0;
    var w_got: f64 = 0;
    while (try ch.next(model, st)) |rows_f| {
        try shutdown.check();
        for (0..rows_f.len / V) |i| {
            const t = ch.pos - rows_f.len / V + i;
            const r = ref[base + t * recBytes(k) ..][0..recBytes(k)];
            const p = position(r, k, rows_f[i * V ..][0..V], ids[t + 1]);
            try acc.kls.append(gpa, p.kl);
            if (rows) |rw| {
                try rw.kl.append(gpa, p.kl);
                try rw.top1.append(gpa, if (p.top1) 1 else 0);
                rw.mass += p.mass;
            }
            w_kl += p.kl;
            w_top1 += @intFromBool(p.top1);
            w_ref += p.nll_ref;
            w_got += p.nll;
            acc.mass += p.mass;
        }
    }
    const m: f64 = @floatFromInt(n - 1);
    if (rows) |rw| {
        try rw.win_sum.append(gpa, w_kl);
        try rw.win_top1_sum.append(gpa, @floatFromInt(w_top1));
        try rw.win_n.append(gpa, n - 1);
    }
    acc.top1 += w_top1;
    acc.nll_ref += w_ref;
    acc.nll += w_got;
    try acc.win_kl.append(gpa, w_kl / m);
    try acc.win_top1.append(gpa, @as(f64, @floatFromInt(w_top1)) / m);
    try acc.win_nll_ref.append(gpa, w_ref / m);
    try acc.win_nll.append(gpa, w_got / m);
}

/// Compare the model with one window file, keeping the per-row figures.
pub fn compareWindowRows(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, ref: []const u8, fp: u64, batch: usize, rows: *Rows) !void {
    var acc: Acc = .{};
    defer acc.deinit(gpa);
    try fillRows(gpa, model, st, ref, fp, batch, &acc, rows);
}

pub const Pos = struct { kl: f64, top1: bool, nll_ref: f64, nll: f64, mass: f64 };

/// One position: `r` its reference record, `got` this model's full logits.
pub fn position(r: []const u8, k: usize, got: []const f32, next: u32) Pos {
    const head = std.mem.bytesAsSlice(f32, r[0..8]);
    const ids = std.mem.bytesAsSlice(u32, r[8..][0 .. 4 * k]);
    const vals = std.mem.bytesAsSlice(f32, r[8 + 4 * k ..][0 .. 4 * k]);
    const lp_all: f64 = head[0];
    const lq = lse(got);
    var kl: f64 = 0;
    var pm: f64 = 0;
    var qm: f64 = 0;
    var best: usize = 0;
    for (got, 0..) |v, i| {
        if (v > got[best]) best = i;
    }
    for (ids, vals) |id, v| {
        const lp = @as(f64, v) - lp_all;
        const q = @as(f64, got[id]) - lq;
        kl += @exp(lp) * (lp - q);
        pm += @exp(lp);
        qm += @exp(q);
    }
    const pt = @max(0, 1 - pm);
    const qt = @max(1e-30, 1 - qm);
    if (pt > 1e-12) kl += pt * @log(pt / qt);
    return .{ .kl = @max(kl, 0), .top1 = ids[0] == best, .nll_ref = lp_all - head[1], .nll = lq - got[next], .mass = pm };
}

pub const Summary = struct {
    name: []const u8 = "",
    windows: usize = 0,
    positions: usize = 0,
    kl_mean: f64 = 0,
    kl_lo: f64 = 0, // 95% interval of the mean, from the window means
    kl_hi: f64 = 0,
    kl_median: f64 = 0,
    kl_p99: f64 = 0,
    top1: f64 = 0,
    top1_lo: f64 = 0,
    top1_hi: f64 = 0,
    ppl_ref: f64 = 0,
    ppl: f64 = 0,
    ppl_lo: f64 = 0,
    ppl_hi: f64 = 0,
    mass: f64 = 0, // mean reference probability the top k hold
};

/// Mean and the half-width of its 95% interval (normal, over independent windows).
pub fn meanCi(xs: []const f64) [2]f64 {
    if (xs.len == 0) return .{ 0, 0 };
    const n: f64 = @floatFromInt(xs.len);
    var s: f64 = 0;
    for (xs) |x| s += x;
    const m = s / n;
    if (xs.len < 2) return .{ m, 0 };
    var v: f64 = 0;
    for (xs) |x| v += (x - m) * (x - m);
    return .{ m, 1.959964 * @sqrt(v / (n - 1) / n) };
}

pub fn summary(gpa: std.mem.Allocator, name: []const u8, acc: *Acc) !Summary {
    const k = acc.kls.items;
    if (k.len == 0) return .{ .name = name };
    const sorted = try gpa.dupe(f64, k);
    defer gpa.free(sorted);
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    const n: f64 = @floatFromInt(k.len);
    var sum: f64 = 0;
    for (k) |x| sum += x;
    const kc = meanCi(acc.win_kl.items);
    const tc = meanCi(acc.win_top1.items);
    const nc = meanCi(acc.win_nll.items);
    const nll = acc.nll / n;
    return .{
        .name = name,
        .windows = acc.win_kl.items.len,
        .positions = k.len,
        .kl_mean = sum / n,
        .kl_lo = @max(0, sum / n - kc[1]),
        .kl_hi = sum / n + kc[1],
        .kl_median = sorted[k.len / 2],
        .kl_p99 = sorted[(k.len * 99) / 100],
        .top1 = @as(f64, @floatFromInt(acc.top1)) / n,
        .top1_lo = @max(0, @as(f64, @floatFromInt(acc.top1)) / n - tc[1]),
        .top1_hi = @min(1, @as(f64, @floatFromInt(acc.top1)) / n + tc[1]),
        .ppl_ref = @exp(acc.nll_ref / n),
        .ppl = @exp(nll),
        .ppl_lo = @exp(nll - nc[1]),
        .ppl_hi = @exp(nll + nc[1]),
        .mass = acc.mass / n,
    };
}

pub fn merge(gpa: std.mem.Allocator, into: *Acc, o: *const Acc) !void {
    try into.kls.appendSlice(gpa, o.kls.items);
    try into.win_kl.appendSlice(gpa, o.win_kl.items);
    try into.win_top1.appendSlice(gpa, o.win_top1.items);
    try into.win_nll_ref.appendSlice(gpa, o.win_nll_ref.items);
    try into.win_nll.appendSlice(gpa, o.win_nll.items);
    into.top1 += o.top1;
    into.nll_ref += o.nll_ref;
    into.nll += o.nll;
    into.mass += o.mass;
}

pub fn print(s: Summary, out: *std.Io.Writer) !void {
    try out.print("  {s:<8} {d:>6} pos {d:>3} win  KL {d:.4} [{d:.4}, {d:.4}] median {d:.4} p99 {d:.4}  top-1 {d:.1}% [{d:.1}, {d:.1}]  ppl {d:.3} -> {d:.3} [{d:.3}, {d:.3}]  top-k mass {d:.4}\n", .{ s.name, s.positions, s.windows, s.kl_mean, s.kl_lo, s.kl_hi, s.kl_median, s.kl_p99, 100 * s.top1, 100 * s.top1_lo, 100 * s.top1_hi, s.ppl_ref, s.ppl, s.ppl_lo, s.ppl_hi, s.mass });
}

/// The gate for KL: a domain (or all) whose mean KL is above the baseline's upper bound,
/// or whose top-1 is below its lower bound, regressed.
pub fn regressed(cur: []const Summary, base: []const Summary, out: *std.Io.Writer) !bool {
    var bad = false;
    for (cur) |c| {
        const b = for (base) |x| {
            if (std.mem.eql(u8, x.name, c.name)) break x;
        } else continue;
        const r = c.kl_mean > b.kl_hi or c.top1 < b.top1_lo;
        bad = bad or r;
        try out.print("  {s:<8} KL {d:.4} (baseline {d:.4}, upper {d:.4})  top-1 {d:.1}% (baseline lower {d:.1}%)  {s}\n", .{ c.name, c.kl_mean, b.kl_mean, b.kl_hi, 100 * c.top1, 100 * b.top1_lo, if (r) "REGRESSION" else "ok" });
    }
    return bad;
}

test {
    _ = @import("kld_topk_test.zig");
}
