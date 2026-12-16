const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const shutdown = @import("../sys/shutdown.zig");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const bpe = @import("../tok/bpe.zig");

const usage =
    \\usage: zn kld --model DIR --text FILE --save REF [--experts FILE] [--tokens N] [--batch N] [--threads N] [--gpu auto|off|N]
    \\       zn kld --model DIR --experts FILE --ref REF [--json OUT] [--batch N] [--threads N] [--gpu auto|off|N] [--prefill N]
    \\       zn kld --model PACKAGE --ref REF [--batch N] [--threads N] [--gpu auto|off|N]
    \\       zn kld --model DIR --experts FILE.q4zb --ref REF --xsens OUT [--xsens-layers A-B] [--batch N] [--threads N]
    \\  Default batch: 32. Batch 1 uses per-token decode. Device-resident decode uses batch 1.
    \\  The first runs the original weights (or --experts) over the text and saves their logits (1 MB a token);
    \\  the others run with the experts file (or the ZIR package) and report KL, top-token
    \\  agreement and perplexity.
    \\  --skip N (save and compare alike): the first N tokens are prefilled, not measured, so a
    \\  long context costs a prefill and 1 MB a measured token (KL at 128K: --tokens 131328 --skip 131072).
    \\  --xsens: KL with each layer's gate_up or down one format lower (kld_xsens.zig), for zn
    \\  alloc. The file must be the GPTQ base the error table was measured beside (same rotation).
    \\       zn kld --model DIR --texts DIR --save-topk OUT [--tokens 12800] [--window 2048] [--topk 64]
    \\       zn kld --model DIR --experts FILE --ref-topk OUT [--json OUT] [--baseline JSON]
    \\  At scale (docs/34): each DIR/*.txt is a domain (`zn eval fetch` writes ~/.zinc/evals/kl);
    \\  its first --tokens tokens in windows, the reference as top-k logits (~0.5 KB a token),
    \\  one resumable file a window. Reports KL (a lower bound), top-1 and perplexity per domain
    \\  with 95% intervals; --baseline: exit 3 when KL rises above the baseline's upper bound.
    \\  --prefill N: the first N tokens go in as a prompt (the GPU-resident prefill), the rest are
    \\  scored step by step from the last of them: the KL the prefill path leaves.
    \\  --route-bias EPS (compare only): ZINC_ROUTE_BIAS for this run (0: off, the default):
    \\  KL against eps>0 measures the mild cache-aware routing trade. Reports the swaps made;
    \\  decode with --batch 1 to see the decode effect (ZINC_XROUTE=1 / GPU_LOOP for VRAM hits).
    \\
    \\       zn kld --model DIR --experts-a A --experts-b B --ref-topk OUT [--json OUT] [--rows N] [--resamples N] [--seed N]
    \\       zn kld --model DIR --experts A --env-a KV=V --env-b KV=W --ref-topk OUT [--rows N]
    \\  Paired mode (docs/04): A and B on the SAME cached rows; per-row delta B-A with a
    \\  paired bootstrap 95% interval (rows; a window-block interval rides along), plus
    \\  the top-1-agreement delta. --rows N caps the rows a domain (default 65536, sized
    \\  for a 0.005 delta; 0 = every row in the reference). Env candidates share one
    \\  experts file (--experts, or the package's) and differ only in the named switch.
    \\  --env-a is also accepted as --kv-a (ZINC_KV); the switches honoured between
    \\  candidates are ZINC_KV, ZINC_PLE_CODEC (bf16|q8|q8g128|q4, on BF16 rows)
    \\  and ZINC_QCH (0|1: the correction head beside the experts, off|on).
    \\  Any other NAME is refused -- it is read at load, so it would score one model twice.
    \\  --experts-a/b also take `none`: the BF16 experts (raw checkpoint only).
    \\  --bf16-layer L,... (paired only): those layers' routed experts run BF16 in
    \\  both candidates -- packages lose that layer's quantized share of KL.
    \\
;

/// Tokens prefilled before the measured positions (--skip).
pub var skip: usize = 0;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;
extern "c" fn _putenv_s(name: [*:0]const u8, value: [*:0]const u8) c_int;

/// NAME=value: set NAME for this process (an empty value or `<unset>` removes it). Both
/// halves are copied out NUL-terminated: inside "NAME=value" the name is not, and setenv
/// refuses a name with '=' (so env mode once compared a switch with itself).
pub fn setEnvPair(spec: ?[]const u8) void {
    const s = spec orelse return;
    const eq = std.mem.indexOfScalar(u8, s, '=') orelse return;
    var nb: [128:0]u8 = undefined;
    var vb: [512:0]u8 = undefined;
    if (eq == 0 or eq >= nb.len or s.len - eq - 1 >= vb.len) return;
    @memcpy(nb[0..eq], s[0..eq]);
    nb[eq] = 0;
    const val = s[eq + 1 ..];
    @memcpy(vb[0..val.len], val);
    vb[val.len] = 0;
    const unset = val.len == 0 or std.mem.eql(u8, val, "<unset>");
    if (@import("builtin").os.tag == .windows) {
        _ = _putenv_s(nb[0..eq :0], if (unset) "" else vb[0..val.len :0]);
    } else if (unset) {
        _ = unsetenv(nb[0..eq :0]);
    } else {
        _ = setenv(nb[0..eq :0], vb[0..val.len :0], 1);
    }
}

test "setEnvPair sets NAME (not NAME=value) and removes it" {
    setEnvPair("ZINC_KLD_PAIR_TEST=nvfp4");
    try std.testing.expectEqualStrings("nvfp4", std.mem.span(std.c.getenv("ZINC_KLD_PAIR_TEST").?));
    setEnvPair("ZINC_KLD_PAIR_TEST=<unset>");
    try std.testing.expect(std.c.getenv("ZINC_KLD_PAIR_TEST") == null);
}

fn kvFromEnv() @import("../engine/state.zig").KvCodec {
    const v = std.c.getenv("ZINC_KV") orelse return .bf16;
    return if (std.mem.eql(u8, std.mem.span(v), "nvfp4")) .nvfp4 else .bf16;
}

const PairedCtx = struct {
    model: *engine.Model,
    st: *engine.State,
    bytes: [2]?[]const u8,
    env: [2]?[]const u8,
    files: bool,
    qchs: [2]?engine.qch_mod.Qch = .{ null, null },

    fn attach(self: *@This(), which: usize) anyerror!void {
        if (self.files) {
            self.model.qch = self.qchs[which]; // each file's own head; none: no head
            if (self.bytes[which]) |b| {
                self.st.bf16_experts = false;
                if (b.len >= 4 and std.mem.eql(u8, b[0..4], "Q4ZB")) {
                    try engine.bpx.attach(self.model, b);
                } else {
                    _ = try engine.xfile.attach(self.model, b);
                }
            } else {
                self.st.bf16_experts = true; // --experts-a/b none: the BF16 experts
            }
            return;
        }
        setEnvPair(self.env[which]);
        self.st.kv_codec = kvFromEnv();
        try self.applyPle(which);
    }

    /// ZINC_PLE_CODEC between candidates: toggle `recode` on every PLE layer
    /// (BF16 shards only; a package's tables refuse via setRecode).
    fn applyPle(self: *PairedCtx, which: usize) !void {
        const spec = self.env[which] orelse return;
        const eq = std.mem.indexOfScalar(u8, spec, '=') orelse return;
        if (!std.mem.eql(u8, spec[0..eq], "ZINC_PLE_CODEC")) return;
        const rowq = @import("../quant/rowq.zig");
        const val = spec[eq + 1 ..];
        const codec: ?rowq.Codec = if (val.len == 0 or std.mem.eql(u8, val, "bf16") or std.mem.eql(u8, val, "<unset>"))
            null
        else
            rowq.Codec.parse(val) orelse return error.BadPleCodec;
        for (self.model.layers) |*l| if (l.ple) |*p| {
            @import("../engine/ple.zig").setRecode(p, codec) catch return error.BadPleCodec;
        };
    }
    fn attachFn(ptr: *anyopaque, which: usize) anyerror!void {
        const self: *PairedCtx = @ptrCast(@alignCast(ptr));
        try self.attach(which);
    }
};

pub const Header = extern struct {
    magic: [4]u8 = "Q4ZL".*,
    version: u32 = 1,
    tokens: u32,
    vocab: u32,
    fingerprint: u64,
};

/// The token ids of `ref` if it is reference logits for this vocab and fingerprint.
pub fn refIds(ref: []const u8, vocab: usize, fp: u64) ?[]align(1) const u32 {
    if (ref.len < @sizeOf(Header)) return null;
    const h = std.mem.bytesToValue(Header, ref[0..@sizeOf(Header)]);
    if (h.tokens < 2 or h.version != 1) return null;
    const n: usize = h.tokens;
    if (!std.mem.eql(u8, &h.magic, "Q4ZL") or h.vocab != vocab or h.fingerprint != fp) return null;
    const id_bytes = n * @sizeOf(u32);
    const pos_bytes = std.math.mul(usize, vocab, @sizeOf(f32)) catch return null;
    const base = @sizeOf(Header) + id_bytes;
    if (n < skip + 2 or base > ref.len or (std.math.mul(usize, n - 1 - skip, pos_bytes) catch return null) != ref.len - base) return null;
    return std.mem.bytesAsSlice(u32, ref[@sizeOf(Header)..base]);
}

/// Indices of the 5 largest of `x`, largest first.
fn top5(x: []const f32) [5]usize {
    var t: [5]usize = @splat(0);
    var n: usize = 0;
    for (x, 0..) |v, i| {
        if (n == 5 and !(v > x[t[4]])) continue;
        var j: usize = @min(n, 4);
        while (j > 0 and v > x[t[j - 1]]) : (j -= 1) t[j] = t[j - 1];
        t[j] = i;
        n = @min(n + 1, 5);
    }
    return t;
}

fn argmaxTop(x: []const f32) usize {
    var best: usize = 0;
    for (x, 0..) |v, i| {
        if (v > x[best]) best = i;
    }
    return best;
}

pub const buckets = [_]struct { lo: usize, hi: usize, name: []const u8 }{
    .{ .lo = 0, .hi = 1024, .name = "0-1k" },
    .{ .lo = 1024, .hi = 4096, .name = "1-4k" },
    .{ .lo = 4096, .hi = 16384, .name = "4-16k" },
    .{ .lo = 16384, .hi = std.math.maxInt(usize), .name = "16k+" },
};

pub fn bucketOf(pos: usize) ?usize {
    for (buckets, 0..) |b, i| {
        if (pos >= b.lo and pos < b.hi) return i;
    }
    return null;
}

/// One comparison: the Report zn kld prints, plus top-5 agreement and non-finite logits.
pub const Result = struct {
    rep: engine.kld.Report = .{},
    top5_has: usize = 0, // the reference's top token is in this model's top 5
    top5_shared: usize = 0, // sum of |top5(ref) & top5(got)|
    nonfinite: usize = 0, // positions with a NaN or infinite logit (kl() reads those as 0)
    first_pos: usize = 0, // position of rep.kls[0] in the token stream (0 unless --skip/prefill)
    bk: [buckets.len]std.ArrayList(f64) = @splat(.empty),
    b_top1: [buckets.len]usize = @splat(0),
    b_nll_ref: [buckets.len]f64 = @splat(0),
    b_nll_got: [buckets.len]f64 = @splat(0),

    pub fn deinit(r: *Result, gpa: std.mem.Allocator) void {
        r.rep.deinit(gpa);
        for (&r.bk) |*b| b.deinit(gpa);
    }

    pub fn addAt(r: *Result, gpa: std.mem.Allocator, want: []const f32, got: []const f32, next: u32, pos: usize) !void {
        for (got) |v| if (!std.math.isFinite(v)) {
            r.nonfinite += 1;
            break;
        };
        const kl_v = try r.rep.addKl(gpa, want, got, next);
        const a = top5(want);
        const b = top5(got);
        if (std.mem.indexOfScalar(usize, &b, a[0]) != null) r.top5_has += 1;
        for (a) |x| {
            if (std.mem.indexOfScalar(usize, &b, x) != null) r.top5_shared += 1;
        }
        if (bucketOf(pos)) |bi| {
            try r.bk[bi].append(gpa, kl_v);
            if (argmaxTop(want) == argmaxTop(got)) r.b_top1[bi] += 1;
            r.b_nll_ref[bi] += engine.kld.nll(want, next);
            r.b_nll_got[bi] += engine.kld.nll(got, next);
        }
    }

    /// Per-bucket summaries (sorts each bucket's KLs; the pooled reply stays usable).
    pub fn bucketSummaries(r: *Result) [buckets.len]Summary {
        var out: [buckets.len]Summary = @splat(.{});
        for (&r.bk, &out, 0..) |*b, *s, bi| {
            const k = b.items;
            if (k.len == 0) continue;
            std.mem.sort(f64, k, {}, std.sort.asc(f64));
            var sum: f64 = 0;
            for (k) |v| sum += v;
            const n = k.len;
            const nf: f64 = @floatFromInt(n);
            s.* = .{
                .positions = n,
                .kl_mean = sum / nf,
                .kl_median = k[n / 2],
                .kl_p99 = k[(n * 99) / 100],
                .kl_max = k[n - 1],
                .top1 = @as(f64, @floatFromInt(r.b_top1[bi])) / nf,
                .ppl_ref = @exp(r.b_nll_ref[bi] / nf),
                .ppl_got = @exp(r.b_nll_got[bi] / nf),
            };
        }
        return out;
    }

    /// Perplexity of the reference on its own text (its kls order does not matter).
    pub fn refPpl(r: *const Result) f64 {
        const n = r.rep.kls.items.len;
        if (n == 0) return 0;
        return @exp(r.rep.nll_ref / @as(f64, @floatFromInt(n)));
    }

    pub fn add(r: *Result, gpa: std.mem.Allocator, want: []const f32, got: []const f32, next: u32) !void {
        try r.addAt(gpa, want, got, next, r.first_pos + r.rep.kls.items.len);
    }

    /// Pool `o` into `r`, for a figure over every position.
    pub fn merge(r: *Result, gpa: std.mem.Allocator, o: *const Result) !void {
        try r.rep.kls.appendSlice(gpa, o.rep.kls.items);
        r.rep.top1_same += o.rep.top1_same;
        r.rep.nll_ref += o.rep.nll_ref;
        r.rep.nll_got += o.rep.nll_got;
        r.top5_has += o.top5_has;
        r.top5_shared += o.top5_shared;
        r.nonfinite += o.nonfinite;
        for (&r.bk, &o.bk, 0..) |*d, *s, bi| {
            try d.appendSlice(gpa, s.items);
            r.b_top1[bi] += o.b_top1[bi];
            r.b_nll_ref[bi] += o.b_nll_ref[bi];
            r.b_nll_got[bi] += o.b_nll_got[bi];
        }
    }

    /// Report.print's figures (same percentiles) plus top-5. Sorts the KLs.
    pub fn summary(r: *Result) Summary {
        const k = r.rep.kls.items;
        const n = k.len;
        if (n == 0) return .{};
        std.mem.sort(f64, k, {}, std.sort.asc(f64));
        const nf: f64 = @floatFromInt(n);
        return .{
            .positions = n,
            .kl_mean = r.rep.mean(),
            .kl_median = k[n / 2],
            .kl_p99 = k[(n * 99) / 100],
            .kl_max = k[n - 1],
            .top1 = @as(f64, @floatFromInt(r.rep.top1_same)) / nf,
            .top5 = @as(f64, @floatFromInt(r.top5_has)) / nf,
            .top5_overlap = @as(f64, @floatFromInt(r.top5_shared)) / (5 * nf),
            .ppl_ref = @exp(r.rep.nll_ref / nf),
            .ppl_got = @exp(r.rep.nll_got / nf),
            .nonfinite = r.nonfinite,
        };
    }
};

/// Perplexity of the reference on its own tokens, read off the mapped file: positions
/// are the saved logits rows measured (all but last, or after `skip`). No model run.
pub fn refPplOf(ref: []const u8, vocab: usize, fp: u64) ?f64 {
    const ids = refIds(ref, vocab, fp) orelse return null;
    const base = @sizeOf(Header) + ids.len * @sizeOf(u32);
    const rows = ids.len - 1 - skip;
    var nll: f64 = 0;
    for (0..rows) |i| {
        const t = skip + i;
        const logits: []align(1) const f32 = std.mem.bytesAsSlice(f32, ref[base + i * vocab * @sizeOf(f32) ..][0 .. vocab * @sizeOf(f32)]);
        nll += refNll(logits, ids[t + 1]);
    }
    return @exp(nll / @as(f64, @floatFromInt(rows)));
}

fn refNll(logits: []align(1) const f32, token: u32) f64 {
    var m: f32 = -std.math.inf(f32);
    for (logits) |v| m = @max(m, v);
    var s: f64 = 0;
    for (logits) |v| s += @exp(@as(f64, v) - @as(f64, m));
    return @as(f64, m) + @log(s) - @as(f64, logits[token]);
}

pub const Summary = struct {
    positions: usize = 0,
    kl_mean: f64 = 0,
    kl_median: f64 = 0,
    kl_p99: f64 = 0,
    kl_max: f64 = 0,
    top1: f64 = 0,
    top5: f64 = 0,
    top5_overlap: f64 = 0,
    ppl_ref: f64 = 0,
    ppl_got: f64 = 0,
    nonfinite: usize = 0,
};

/// Where save and compare report positions done, elapsed time and rate.
pub const Progress = struct {
    io: std.Io,
    out: *std.Io.Writer,
};

/// Run the model over `ids`; write the reference (header, ids, logits of each position but
/// the last) to `w`. Returns the perplexity.
pub fn save(model: *const engine.Model, st: *engine.State, ids: []const u32, fp: u64, w: *std.Io.Writer, progress: ?Progress) !f64 {
    return saveBatched(model, st, ids, fp, w, progress, 1);
}

pub fn saveBatched(model: *const engine.Model, st: *engine.State, ids: []const u32, fp: u64, w: *std.Io.Writer, progress: ?Progress, batch: usize) !f64 {
    var chunks = try Chunks.init(st.allocator, ids, batch, model.cfg.vocab_size);
    defer st.allocator.free(chunks.logits);
    for (ids) |id| if (id >= model.cfg.vocab_size) return error.BadRef;
    const h: Header = .{ .tokens = @intCast(ids.len), .vocab = @intCast(model.cfg.vocab_size), .fingerprint = fp };
    try w.writeAll(std.mem.asBytes(&h));
    try w.writeAll(std.mem.sliceAsBytes(ids));
    var nll: f64 = 0;
    const started = startTime(progress);
    while (try chunks.next(model, st)) |rows| {
        try shutdown.check();
        try w.writeAll(std.mem.sliceAsBytes(rows));
        for (0..rows.len / h.vocab) |i| {
            const t = chunks.pos - rows.len / h.vocab + i;
            nll += engine.kld.nll(rows[i * h.vocab ..][0..h.vocab], ids[t + 1]);
        }
        try tick(progress, started, chunks.pos, ids.len - 1);
    }
    try w.flush();
    return @exp(nll / @as(f64, @floatFromInt(ids.len - 1 - chunks.first)));
}

/// Run the model over a reference's tokens and compare with its logits.
pub fn compare(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, ref: []const u8, fp: u64, progress: ?Progress) !Result {
    return compareBatched(gpa, model, st, ref, fp, progress, 1);
}

/// --prefill N (0: off).
pub var prefill_n: usize = 0;

pub fn compareBatched(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, ref: []const u8, fp: u64, progress: ?Progress, batch: usize) !Result {
    const V = model.cfg.vocab_size;
    const ids = refIds(ref, V, fp) orelse return error.BadRef;
    for (ids) |id| if (id >= V) return error.BadRef;
    const base = @sizeOf(Header) + ids.len * 4;
    var r: Result = .{};
    errdefer r.deinit(gpa);
    const want = try gpa.alloc(f32, V);
    defer gpa.free(want);
    var chunks = try Chunks.init(gpa, ids, batch, V);
    defer gpa.free(chunks.logits);
    if (prefill_n > 0 and prefill_n < ids.len) { // as a session: prefill on the host state, then push
        const pre = try gpa.alloc(u32, prefill_n);
        defer gpa.free(pre);
        for (pre, ids[0..prefill_n]) |*d, id| d.* = id;
        const dev = st.dev;
        st.dev = null;
        const lg = (try model.prefill(st, pre, true, null)).?;
        st.dev = dev;
        if (dev) |d| try d.push(st);
        const t = prefill_n - 1;
        r.first_pos = t;
        @memcpy(std.mem.sliceAsBytes(want), ref[base + t * V * 4 ..][0 .. V * 4]);
        try r.addAt(gpa, want, lg, ids[t + 1], t);
        chunks.pos = prefill_n;
    }
    const started = startTime(progress);
    while (try chunks.next(model, st)) |rows| {
        try shutdown.check();
        for (0..rows.len / V) |i| {
            const t = chunks.pos - rows.len / V + i;
            @memcpy(std.mem.sliceAsBytes(want), ref[base + (t - chunks.first) * V * 4 ..][0 .. V * 4]);
            try r.addAt(gpa, want, rows[i * V ..][0..V], ids[t + 1], t);
        }
        try tick(progress, started, chunks.pos, ids.len - 1);
    }
    return r;
}

pub const Chunks = struct {
    tokens: []align(1) const u32,
    logits: []f32,
    pos: usize = 0,
    first: usize = 0, // the first measured position (skip)

    pub fn init(gpa: std.mem.Allocator, ids: []align(1) const u32, batch: usize, vocab: usize) !Chunks {
        if (ids.len < 2 + skip or batch == 0) return error.InvalidBatch;
        const capacity = @min(256, batch, ids.len - 1);
        return .{
            .tokens = ids[0 .. ids.len - 1],
            .logits = try gpa.alloc(f32, try std.math.mul(usize, capacity, vocab)),
            .first = skip,
        };
    }

    pub fn next(c: *Chunks, model: *const engine.Model, st: *engine.State) !?[]const f32 {
        if (c.pos < c.first) { // the skipped context: one prefill
            const pre = try st.allocator.alloc(u32, c.first);
            defer st.allocator.free(pre);
            @memcpy(pre, c.tokens[0..c.first]);
            _ = try model.prefill(st, pre, false, null);
            c.pos = c.first;
        }
        if (c.pos == c.tokens.len) return null;
        const vocab = model.cfg.vocab_size;
        const count = if (st.dev != null or st.route_hist != null or st.min_expert_w > 0)
            1
        else
            @min(c.logits.len / vocab, c.tokens.len - c.pos);
        var ids: [256]u32 = undefined;
        @memcpy(ids[0..count], c.tokens[c.pos..][0..count]);
        const rows = c.logits[0 .. count * vocab];
        try model.decodeBatch(st, ids[0..count], rows);
        c.pos += count;
        return rows;
    }
};

fn startTime(progress: ?Progress) std.Io.Timestamp {
    const p = progress orelse return .zero;
    return .now(p.io, .awake);
}

fn tick(progress: ?Progress, started: std.Io.Timestamp, i: usize, n: usize) !void {
    const p = progress orelse return;
    const ns = started.durationTo(.now(p.io, .awake)).nanoseconds;
    const secs = @as(f64, @floatFromInt(ns)) / 1e9;
    const rate = @as(f64, @floatFromInt(i)) * 60 / @max(secs, 1e-9);
    // trailing spaces cover a longer previous line
    try p.out.print("\r{d}/{d} positions, {d:.1} s, {d:.1} tokens/min   ", .{ i, n, secs, rate });
    try p.out.flush();
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    const sc = engine.placement.current;
    const sm = engine.placement.mtp_pending;
    const sa = @import("../engine/attn_dev.zig").max_cap;
    defer {
        engine.placement.current = sc;
        engine.placement.mtp_pending = sm;
        @import("../engine/attn_dev.zig").max_cap = sa;
    }
    var res: Result = .{};
    defer res.deinit(gpa);
    return runWithResult(io, gpa, arena, args, out, &res);
}

/// The comparison's headline figures as JSON (for `zn compile`).
fn writeJson(io: std.Io, path: []const u8, r: *const engine.kld.Report) !void {
    const n: f64 = @floatFromInt(@max(1, r.kls.items.len));
    const v = .{ .positions = r.kls.items.len, .kl = r.mean(), .top1 = @as(f64, @floatFromInt(r.top1_same)) / n, .ppl_ref = @exp(r.nll_ref / n), .ppl = @exp(r.nll_got / n) };
    var f = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
    defer f.deinit(io);
    var buf: [512]u8 = undefined;
    var w = f.file.writer(io, &buf);
    try std.json.Stringify.value(v, .{}, &w.interface);
    try w.interface.writeByte('\n');
    try w.interface.flush();
    try f.replace(io);
}

/// `run`, leaving a comparison's figures in `res`.
fn runWithResult(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer, res: *Result) !u8 {
    defer skip = 0; // a later in-process run (tests) starts clean
    defer prefill_n = 0;
    const sc = engine.placement.current;
    const sm = engine.placement.mtp_pending;
    const sa = @import("../engine/attn_dev.zig").max_cap;
    defer {
        engine.placement.current = sc;
        engine.placement.mtp_pending = sm;
        @import("../engine/attn_dev.zig").max_cap = sa;
    }
    var o: struct { model: ?[]const u8 = null, text: ?[]const u8 = null, save: ?[]const u8 = null, experts: ?[]const u8 = null, ref: ?[]const u8 = null, xsens: ?[]const u8 = null, json: ?[]const u8 = null, texts: ?[]const u8 = null, save_topk: ?[]const u8 = null, ref_topk: ?[]const u8 = null, baseline: ?[]const u8 = null, route_bias: ?f32 = null, experts_a: ?[]const u8 = null, experts_b: ?[]const u8 = null, env_a: ?[]const u8 = null, env_b: ?[]const u8 = null, bf16_layer: ?[]const u8 = null } = .{};
    var rows_cap: usize = @import("kld_paired.zig").default_rows;
    var pairs_resamples: usize = @import("kld_paired.zig").default_resamples;
    var pairs_seed: u64 = @import("kld_paired.zig").default_seed;
    var dom: @import("kld_domains.zig").Opts = .{};
    var tokens_given = false;
    var xlayers: [2]usize = .{ 0, std.math.maxInt(usize) };
    var tokens: usize = 256;
    var batch: usize = 32;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    var gpu_spec: gpu_opt.Spec = .{};
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const a = args[i];
        const v = args[i + 1];
        if (std.mem.eql(u8, a, "--model")) o.model = v else if (std.mem.eql(u8, a, "--text")) o.text = v else if (std.mem.eql(u8, a, "--save")) o.save = v else if (std.mem.eql(u8, a, "--experts")) o.experts = v else if (std.mem.eql(u8, a, "--ref")) o.ref = v else if (std.mem.eql(u8, a, "--tokens")) {
            tokens = std.fmt.parseInt(usize, v, 10) catch return bad(out);
            tokens_given = true;
        } else if (std.mem.eql(u8, a, "--batch")) {
            batch = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--skip")) {
            skip = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--threads")) {
            threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return bad(out));
        } else if (std.mem.eql(u8, a, "--gpu")) {
            gpu_spec = gpu_opt.Spec.parse(v) orelse return bad(out);
        } else if (std.mem.eql(u8, a, "--json")) {
            o.json = v;
        } else if (std.mem.eql(u8, a, "--texts")) {
            o.texts = v;
        } else if (std.mem.eql(u8, a, "--save-topk")) {
            o.save_topk = v;
        } else if (std.mem.eql(u8, a, "--ref-topk")) {
            o.ref_topk = v;
        } else if (std.mem.eql(u8, a, "--baseline")) {
            o.baseline = v;
        } else if (std.mem.eql(u8, a, "--experts-a")) {
            o.experts_a = v;
        } else if (std.mem.eql(u8, a, "--experts-b")) {
            o.experts_b = v;
        } else if (std.mem.eql(u8, a, "--bf16-layer")) {
            o.bf16_layer = v;
        } else if (std.mem.eql(u8, a, "--env-a") or std.mem.eql(u8, a, "--kv-a")) {
            o.env_a = v;
        } else if (std.mem.eql(u8, a, "--env-b") or std.mem.eql(u8, a, "--kv-b")) {
            o.env_b = v;
        } else if (std.mem.eql(u8, a, "--rows")) {
            rows_cap = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--resamples")) {
            pairs_resamples = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--seed")) {
            pairs_seed = std.fmt.parseInt(u64, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--topk")) {
            dom.k = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--window")) {
            dom.window = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--prefill")) {
            prefill_n = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--route-bias")) {
            o.route_bias = engine.moe_mod.clampRouteBias(std.fmt.parseFloat(f32, v) catch return bad(out));
        } else if (std.mem.eql(u8, a, "--xsens")) {
            o.xsens = v;
        } else if (std.mem.eql(u8, a, "--xsens-layers")) {
            var it = std.mem.splitScalar(u8, v, '-');
            xlayers[0] = std.fmt.parseInt(usize, it.first(), 10) catch return bad(out);
            xlayers[1] = 1 + (std.fmt.parseInt(usize, it.next() orelse return bad(out), 10) catch return bad(out));
        } else return badFlag(out, a);
    }
    const topk_save = o.texts != null and o.save_topk != null;
    const topk_cmp = o.ref_topk != null;
    const paired_mode = o.experts_a != null or o.experts_b != null or o.env_a != null or o.env_b != null;
    const plain = o.text != null or o.save != null or o.ref != null;
    const saving = (o.text != null and o.save != null and o.ref == null and !topk_save and !topk_cmp) or (topk_save and !plain and !topk_cmp);
    const comparing = (o.ref != null and o.text == null and o.save == null and !topk_save and !topk_cmp) or (topk_cmp and !plain and !topk_save and !paired_mode);
    if (o.route_bias != null and !comparing) return bad(out); // a reference must stay unbiased
    if (tokens_given) dom.tokens = tokens;
    dom.batch = batch;
    if (i != args.len) return badFlagFromArgs(out, args);
    if (dom.k == 0 or dom.window < 2) return bad(out);
    if (o.model == null or (saving == comparing and !paired_mode) or tokens < 2 + skip or batch == 0 or batch > 256) return bad(out);

    var ckpt: engine.Checkpoint = undefined;
    load.ple_exact = saving; // a reference reads the exact PLE rows
    var model = load.model(io, gpa, arena, o.model.?, &ckpt, out) catch return fail(out);
    defer ckpt.deinit();
    defer model.deinit();
    const fp = engine.xfile.fingerprint(&model);
    // Paired mode never combines with --baseline/--xsens, and pairs one kind of switch.
    if (paired_mode and (o.baseline != null or o.xsens != null or o.text != null or o.save != null)) return bad(out);
    if (o.bf16_layer != null and (!paired_mode or !parseLayerList(o.bf16_layer.?))) return bad(out);
    // env pairs honour only switches re-read between candidates; others are read
    // at load (trunk tier, PLE extract, ...) and would score one model twice
    for ([_]?[]const u8{ o.env_a, o.env_b }) |spec| {
        const s = spec orelse continue;
        const eq = std.mem.indexOfScalar(u8, s, '=') orelse return bad(out);
        const name = s[0..eq];
        if (!std.mem.eql(u8, name, "ZINC_KV") and !std.mem.eql(u8, name, "ZINC_PLE_CODEC") and !std.mem.eql(u8, name, "ZINC_QCH")) {
            try out.print("zn kld: --env-a/--env-b '{s}' is read at load, not between candidates (it would score one model twice); honoured: ZINC_KV, ZINC_PLE_CODEC, ZINC_QCH. For the trunk tier use two --gpu runs with ZINC_GPU_WEIGHTS=bf16|q8 (docs/04 attribution)\n", .{name});
            return bad(out);
        }
        if (std.mem.eql(u8, name, "ZINC_PLE_CODEC")) {
            const v = s[eq + 1 ..];
            if (!(v.len == 0 or std.mem.eql(u8, v, "bf16") or std.mem.eql(u8, v, "<unset>") or @import("../quant/rowq.zig").Codec.parse(v) != null)) return bad(out);
        }
    }
    if ((o.experts_a != null) != (o.experts_b != null)) return bad(out);
    if ((o.env_a != null) != (o.env_b != null)) return bad(out);
    if (paired_mode and o.experts_a != null and o.env_a != null) return bad(out);
    if (paired_mode and o.ref_topk == null) return bad(out);
    if (paired_mode and o.experts_a == null and o.env_a == null) return bad(out);
    // a package brings its experts; reference logits need the original trunk weights
    if (comparing and o.experts == null and !load.isPackage(&ckpt)) return bad(out);
    if (o.xsens != null and (!comparing or load.isPackage(&ckpt))) return bad(out); // needs the BF16 experts
    if (saving) load.needRaw(&ckpt, "kld --save", out) catch return fail(out);
    if (saving and !std.mem.eql(u8, @import("gate.zig").pleCodec(&model), "bf16")) {
        try out.print("zn kld: the reference needs BF16 PLE rows (unset ZINC_PLE_CODEC)\n", .{});
        return fail(out);
    }
    // and the BF16 trunk, however little VRAM is free (the tier would pick int8)
    const want = engine.placement.want;
    defer engine.placement.want = want;
    if (saving) {
        if (std.c.getenv("ZINC_GPU_WEIGHTS")) |v| if (!std.mem.eql(u8, std.mem.span(v), "bf16")) {
            try out.print("zn kld: the reference needs the BF16 trunk (unset ZINC_GPU_WEIGHTS)\n", .{});
            return fail(out);
        };
        engine.placement.want.trunk = .bf16;
    }

    var ref: []const u8 = &.{};
    var positions: usize = 0;
    // saving takes experts only when named: never the default experts file
    var xbytes: ?[]const u8 = null;
    if (comparing or o.experts != null or (paired_mode and o.env_a != null)) xbytes = load.useExperts(io, arena, &ckpt, &model, o.experts, out) catch return fail(out);
    // Paired mode attaches both candidates up front (mapped, not copied/locked/tiered:
    // swapping tiers between passes is what attach() below cannot do safely).
    var paired_qchs: [2]?engine.qch_mod.Qch = .{ null, null };
    const paired_bytes: [2]?[]const u8 = blk: {
        if (!paired_mode) break :blk .{ null, null };
        if (o.env_a != null) {
            // --bf16-layer needs BF16 routed experts; a package has none (its
            // experts are the file's), so it would score one model twice
            if (o.bf16_layer != null and load.isPackage(&ckpt)) {
                try out.print("zn kld: --bf16-layer needs the raw checkpoint's BF16 experts; a package's experts are fixed (use --env-a/b alone on the package)\n", .{});
                return bad(out);
            }
            // a package's PLE rows are table-encoded: recode cannot toggle them
            for ([_]?[]const u8{ o.env_a, o.env_b }) |spec| {
                const s = spec orelse continue;
                if (std.mem.startsWith(u8, s, "ZINC_PLE_CODEC=") and load.isPackage(&ckpt)) {
                    try out.print("zn kld: ZINC_PLE_CODEC between candidates needs BF16 PLE rows (raw checkpoint); a package's tables are fixed\n", .{});
                    return bad(out);
                }
            }
            // env pair: one shared experts file (already attached above, a package's if any)
            break :blk .{ xbytes, xbytes };
        }
        // files pair: refuse the package (its experts are not swappable in place)
        if (load.isPackage(&ckpt)) {
            try out.print("zn kld: paired --experts-a/b needs the raw checkpoint, not a ZIR package (use --env-a/b on the package)\n", .{});
            return fail(out);
        }
        const a_none = std.mem.eql(u8, o.experts_a.?, "none");
        const b_none = std.mem.eql(u8, o.experts_b.?, "none");
        if (a_none and b_none) {
            try out.print("zn kld: --experts-a and --experts-b cannot both be none\n", .{});
            return bad(out);
        }
        const ba: ?[]const u8 = if (a_none) null else load.experts(io, &ckpt, &model, o.experts_a.?, out) catch return fail(out);
        const qa = if (a_none) null else model.qch;
        const bb: ?[]const u8 = if (b_none) null else load.experts(io, &ckpt, &model, o.experts_b.?, out) catch return fail(out);
        const qb = if (b_none) null else model.qch;
        paired_qchs = .{ qa, qb };
        break :blk .{ ba, bb };
    };
    if (comparing and !topk_cmp) {
        ref = ckpt.mapFile(io, o.ref.?) catch {
            try out.print("zn kld: cannot open '{s}'\n", .{o.ref.?});
            return fail(out);
        };
        if (ref.len < @sizeOf(Header)) {
            try out.print("zn kld: '{s}' is too short\n", .{o.ref.?});
            return fail(out);
        }
        const ids = refIds(ref, model.cfg.vocab_size, fp) orelse {
            try out.print("zn kld: '{s}' is not reference logits for this model\n", .{o.ref.?});
            return fail(out);
        };
        positions = ids.len - 1;
    }

    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    if (saving and st.kv_codec != .bf16) {
        try out.print("zn kld: the reference needs the BF16 KV cache (unset ZINC_KV)\n", .{});
        return fail(out);
    }
    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();
    st.pool = pool;
    st.prefetch = true;
    const gpu = gpu_opt.setup(gpa, &model, gpu_spec, out) catch return fail(out);
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu;
    if (saving) {
        const w = if (gpu == null) "bf16 (CPU)" else @import("gate.zig").gpuWeights(&model, gpu);
        try out.print("zn kld: reference: trunk {s}, experts {s}, PLE rows bf16, KV bf16\n", .{ w, o.experts orelse "bf16" });
        if (std.mem.eql(u8, w, "int8")) {
            try out.print("zn kld: an int8 trunk is not a reference (free the GPU or use --gpu off)\n", .{});
            return fail(out);
        }
    }
    if (o.xsens) |p| return @import("kld_xsens.zig").run(io, gpa, arena, &model, &st, ref, xbytes orelse return bad(out), fp, batch, p, xlayers, out);
    // measure what decode runs: the GPU-resident trunk when it is available
    const dev = gpu_opt.devstep(gpa, gpu, &model, out);
    defer if (dev) |d| d.deinit();
    st.dev = dev;
    if (skip > 0 or prefill_n > 0) st.trunk = dev; // the skipped context and the prompt prefill on the GPU, as a session's
    if (libc.getenv("ZINC_MIN_EXPERT_W")) |v| st.min_expert_w = std.fmt.parseFloat(f32, std.mem.span(v)) catch 0;
    if (o.route_bias) |e| engine.moe_mod.route_bias_override = e;
    defer engine.moe_mod.route_bias_override = null;
    if (libc.getenv("ZINC_ROUTE_HIST") != null) {
        const h = try arena.alloc(u32, model.cfg.numLayers() * model.cfg.num_experts);
        @memset(h, 0);
        st.route_hist = h;
    }

    const bf16_layers: []const usize = if (o.bf16_layer) |spec| blk: {
        const ls = try layerList(arena, spec);
        for (ls) |l| if (l >= model.cfg.numLayers()) return bad(out);
        break :blk ls;
    } else &.{};
    const doms = @import("kld_domains.zig");
    if (paired_mode) {
        try shutdown.install();
        defer shutdown.uninstall();
        return pairedRun(io, gpa, arena, &ckpt, &model, &st, dev, gpu, .{ .experts = o.experts, .ref_topk = o.ref_topk, .json = o.json, .experts_a = o.experts_a, .experts_b = o.experts_b, .env_a = o.env_a, .env_b = o.env_b, .bf16_layers = bf16_layers, .qchs = paired_qchs }, pairs_seed, pairs_resamples, rows_cap, xbytes, paired_bytes, out);
    }
    if (topk_cmp) {
        try shutdown.install();
        defer shutdown.uninstall();
        return doms.compare(io, arena, &model, &st, o.ref_topk.?, fp, batch, o.json, o.baseline, out);
    }
    if (topk_save) {
        const tok_json = load.modelFile(io, arena, o.model.?, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return fail(out);
        var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
        try shutdown.install();
        defer shutdown.uninstall();
        return doms.save(io, arena, &model, &st, &tok, o.texts.?, o.save_topk.?, fp, dom, out);
    }
    if (saving) {
        const tok_json = load.modelFile(io, arena, o.model.?, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return fail(out);
        var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, o.text.?, arena, .limited(64 << 20));
        const all = try tok.encode(arena, text);
        if (all.len < tokens) {
            try out.print("zn kld: the text is only {d} tokens\n", .{all.len});
            return fail(out);
        }
        // Ctrl+C stops between chunks; no reference file is left half-written
        const cwd = std.Io.Dir.cwd();
        const tmp = try std.fmt.allocPrint(arena, "{s}.new", .{o.save.?});
        const f = try cwd.createFile(io, tmp, .{ .truncate = true });
        var closed = false;
        defer if (!closed) {
            f.close(io);
            cwd.deleteFile(io, tmp) catch {};
        };
        try shutdown.install();
        defer shutdown.uninstall();
        shutdown.temp(tmp);
        defer shutdown.temp(null);
        var buf: [1 << 16]u8 = undefined;
        var fw: std.Io.File.Writer = .init(f, io, &buf);
        const ppl = try saveBatched(&model, &st, all[0..tokens], fp, &fw.interface, .{ .io = io, .out = out }, batch);
        f.close(io);
        closed = true;
        try cwd.rename(tmp, cwd, o.save.?, io);
        try out.print("\nsaved {s}; perplexity {d:.3}\n", .{ o.save.?, ppl });
        try out.flush();
        return 0;
    }

    try shutdown.install();
    defer shutdown.uninstall();
    res.* = try compareBatched(gpa, &model, &st, ref, fp, .{ .io = io, .out = out }, batch);
    if (o.json) |p| try writeJson(io, p, &res.rep);
    try out.writeAll("\n");
    try res.rep.print(out);
    if (engine.moe_mod.routeBiasEps() > 0) {
        const tot = @as(f64, @floatFromInt(res.rep.kls.items.len * model.cfg.numLayers() * model.cfg.top_k));
        const gs = if (st.dev) |d| (if (d.xr) |r| r.swaps else 0) else 0;
        const cpu = st.bias_swaps + (if (st.dev) |d| d.bias_swaps else 0);
        try out.print("route bias eps {d}: {d} swaps ({d:.2}% of {d:.0} routed entries, CPU {d}, GPU {d})\n", .{ engine.moe_mod.routeBiasEps(), cpu + gs, 100 * @as(f64, @floatFromInt(cpu + gs)) / @max(tot, 1), tot, cpu, gs });
    }
    if (st.route_hist) |h| try printHist(out, h, model.cfg.numLayers(), model.cfg.num_experts);
    if (st.min_expert_w > 0) try out.print("experts skipped below weight {d}: {d} of {d} ({d:.1}%)\n", .{ st.min_expert_w, st.experts_skipped, positions * model.cfg.numLayers() * model.cfg.top_k, 100.0 * @as(f64, @floatFromInt(st.experts_skipped)) / @as(f64, @floatFromInt(positions * model.cfg.numLayers() * model.cfg.top_k)) });
    try out.flush();
    return 0;
}

/// Paired mode: score A, then B, on the same cached windows; table + JSON.
const PairedOpts = struct { experts: ?[]const u8 = null, ref_topk: ?[]const u8 = null, json: ?[]const u8 = null, experts_a: ?[]const u8 = null, experts_b: ?[]const u8 = null, env_a: ?[]const u8 = null, env_b: ?[]const u8 = null, bf16_layers: []const usize = &.{}, qchs: [2]?engine.qch_mod.Qch = .{ null, null } };

/// `0,2,5` is a layer list (syntax only; `run` bounds them against the model).
fn parseLayerList(spec: []const u8) bool {
    if (spec.len == 0) return false;
    var it = std.mem.splitScalar(u8, spec, ',');
    while (it.next()) |p| {
        if (p.len == 0) return false;
        _ = std.fmt.parseInt(usize, p, 10) catch return false;
    }
    return true;
}

fn layerList(a: std.mem.Allocator, spec: []const u8) ![]usize {
    var it = std.mem.splitScalar(u8, spec, ',');
    const n = std.mem.count(u8, spec, ",") + 1;
    const out = try a.alloc(usize, n);
    for (out) |*l| l.* = std.fmt.parseInt(usize, it.next().?, 10) catch unreachable;
    return out;
}

test parseLayerList {
    try std.testing.expect(parseLayerList("0,2,5"));
    try std.testing.expect(parseLayerList("7"));
    try std.testing.expect(!parseLayerList(""));
    try std.testing.expect(!parseLayerList("a"));
    try std.testing.expect(!parseLayerList("1,,2"));
    try std.testing.expect(!parseLayerList("1,"));
    const ls = try layerList(std.testing.allocator, "0,2,5");
    defer std.testing.allocator.free(ls);
}

fn pairedRun(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, ckpt: *engine.Checkpoint, model: *engine.Model, st: *engine.State, dev: ?*engine.devstep.Dev, gpu: ?*engine.Gpu, o: PairedOpts, seed: u64, resamples: usize, rows_cap: usize, shared: ?[]const u8, bytes: [2]?[]const u8, out: *std.Io.Writer) !u8 {
    const pairs = @import("kld_paired.zig");
    const doms = @import("kld_domains.zig");
    if (st.route_hist != null or st.min_expert_w > 0) {
        try out.writeAll("zn kld: paired mode does not combine with ZINC_ROUTE_HIST/ZINC_MIN_EXPERT_W\n");
        return fail(out);
    }
    if (dev != null or gpu != null) {
        try out.print("zn kld: paired mode refuses the GPU ({s}): VRAM expert state would go stale when candidates swap; rerun with --gpu off\n", .{if (dev != null) "device-resident decode" else "GPU weights"});
        return fail(out);
    }
    if (engine.xtier.current) |t| {
        t.destroy(std.heap.page_allocator);
        engine.xtier.current = null;
    }
    const Ctx = PairedCtx;
    var c: Ctx = .{ .model = model, .st = st, .bytes = bytes, .env = .{ o.env_a, o.env_b }, .files = o.experts_a != null, .qchs = o.qchs };
    engine.moe_mod.bf16_layers = o.bf16_layers;
    defer engine.moe_mod.bf16_layers = &.{};
    if (c.files) try c.attach(0);
    const got = try doms.comparePaired(io, arena, gpa, model, st, o.ref_topk.?, engine.xfile.fingerprint(model), 32, rows_cap, &c, &PairedCtx.attachFn, out);
    const cand_a: pairs.Candidate = .{ .experts = o.experts_a orelse o.experts orelse "the package's", .env = o.env_a };
    const cand_b: pairs.Candidate = .{ .experts = o.experts_b orelse o.experts orelse "the package's", .env = o.env_b };
    const rep = try pairs.build(arena, got.names, got.a_rows, got.b_rows, cand_a, cand_b, rows_cap, seed, resamples);
    defer pairs.freeRows(gpa, got.a_rows);
    defer pairs.freeRows(gpa, got.b_rows);
    try pairs.printReport(&rep, out);
    if (o.json) |p| {
        const body = try std.json.Stringify.valueAlloc(arena, rep, .{});
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = body });
        try out.print("report: {s}\n", .{p});
    }
    _ = ckpt;
    _ = shared;
    try out.flush();
    return 0;
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "kld", flag, usage);
}

fn badFlagFromArgs(out: *std.Io.Writer, args: []const []const u8) !u8 {
    return @import("cli_io.zig").badFlagFromArgs(out, "kld", args, usage);
}

fn fail(out: *std.Io.Writer) !u8 {
    try out.flush();
    return 4;
}

/// How concentrated routing is: per layer, the share of choices the busiest 10% / 25% of
/// experts take, and how many experts were never chosen (decides caching and precision).
fn printHist(out: *std.Io.Writer, h: []u32, layers: usize, experts: usize) !void {
    var tot10: f64 = 0;
    var tot25: f64 = 0;
    var unused: usize = 0;
    var buf: [1024]u32 = undefined;
    try out.writeAll("routing: layer: busiest 10% / 25% of experts take ...% of choices, unused experts\n");
    for (0..layers) |li| {
        const row = buf[0..experts];
        @memcpy(row, h[li * experts ..][0..experts]);
        std.mem.sort(u32, row, {}, std.sort.desc(u32));
        var all: f64 = 0;
        for (row) |v| all += @floatFromInt(v);
        var s10: f64 = 0;
        var s25: f64 = 0;
        var u: usize = 0;
        for (row, 0..) |v, i| {
            if (i < experts / 10) s10 += @floatFromInt(v);
            if (i < experts / 4) s25 += @floatFromInt(v);
            if (v == 0) u += 1;
        }
        tot10 += s10 / all;
        tot25 += s25 / all;
        unused += u;
        if (li % 8 == 0 or li == layers - 1) try out.print("  {d:>2}: {d:.0}% / {d:.0}%, {d} unused\n", .{ li, 100 * s10 / all, 100 * s25 / all, u });
    }
    const L: f64 = @floatFromInt(layers);
    try out.print("  mean: {d:.0}% / {d:.0}%, {d:.1} unused a layer (uniform would be 10% / 25%)\n", .{ 100 * tot10 / L, 100 * tot25 / L, @as(f64, @floatFromInt(unused)) / L });
}

test "save accepts an experts file" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const args = [_][]const u8{ "--model", "/nonexistent", "--text", "t", "--save", "r", "--experts", "e" };
    // 4: the arguments pass and the model fails to load (1 would be the usage error)
    try std.testing.expectEqual(4, try run(std.testing.io, std.testing.allocator, arena.allocator(), &args, &out.writer));
}

test "top5 and the comparison's top-5 counts" {
    const x = [_]f32{ 0.1, 5, -1, 3, 9, 2, 7, 4 };
    try std.testing.expectEqual([5]usize{ 4, 6, 1, 7, 3 }, top5(&x));
    const y = [_]f32{ 9, 5, -1, 3, 0, 2, 7, 4 }; // the reference's top (4) drops out
    var r: Result = .{};
    defer r.deinit(std.testing.allocator);
    try r.add(std.testing.allocator, &x, &y, 1);
    try std.testing.expectEqual(@as(usize, 0), r.top5_has);
    try std.testing.expectEqual(@as(usize, 4), r.top5_shared);
    const s = r.summary();
    try std.testing.expectEqual(@as(usize, 1), s.positions);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8), s.top5_overlap, 1e-12);
}

test "tiny model batched KL and perplexity match token decode" {
    const a = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(a);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(a, &ckpt, engine.testdata.config);
    defer model.deinit();
    var st = try engine.State.init(a, &model);
    defer st.deinit();
    var ids: [263]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(9);
    for (&ids) |*id| id.* = rng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    var one: std.Io.Writer.Allocating = .init(a);
    defer one.deinit();
    var seven: std.Io.Writer.Allocating = .init(a);
    defer seven.deinit();
    const p1 = try saveBatched(&model, &st, &ids, 0, &one.writer, null, 1);
    st.reset(&model);
    const p7 = try saveBatched(&model, &st, &ids, 0, &seven.writer, null, 7);
    try std.testing.expectApproxEqRel(p1, p7, 1e-5);
    for ([_][]const u8{ one.written(), seven.written() }) |ref| {
        for ([_]usize{ 1, 7 }) |batch| {
            st.reset(&model);
            var got = try compareBatched(a, &model, &st, ref, 0, null, batch);
            defer got.deinit(a);
            const report = got.summary();
            try std.testing.expectEqual(ids.len - 1, report.positions);
            try std.testing.expectEqual(0, report.nonfinite);
            try std.testing.expectApproxEqAbs(@as(f64, 0), report.kl_max, 1e-7);
            try std.testing.expectApproxEqRel(p1, report.ppl_got, 1e-5);
        }
    }
    const offset = @sizeOf(Header) + ids.len * @sizeOf(u32);
    const x = std.mem.bytesAsSlice(f32, one.written()[offset..]);
    const y = std.mem.bytesAsSlice(f32, seven.written()[offset..]);
    for (x, y) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-3);
    // refPplOf reads the same perplexity off the file, no model run
    try std.testing.expectApproxEqRel(p1, refPplOf(one.written(), model.cfg.vocab_size, 0).?, 1e-9);
    try std.testing.expect(refPplOf(one.written(), model.cfg.vocab_size, 1) == null);
}

test "--skip: the context is prefilled, only the rest measured; its rows are the full run's" {
    const a = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(a);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(a, &ckpt, engine.testdata.config);
    defer model.deinit();
    var st = try engine.State.init(a, &model);
    defer st.deinit();
    var ids: [300]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(4);
    for (&ids) |*id| id.* = rng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    var full: std.Io.Writer.Allocating = .init(a);
    defer full.deinit();
    _ = try saveBatched(&model, &st, &ids, 0, &full.writer, null, 1);
    defer skip = 0;
    skip = 280;
    st.reset(&model);
    var part: std.Io.Writer.Allocating = .init(a);
    defer part.deinit();
    _ = try saveBatched(&model, &st, &ids, 0, &part.writer, null, 1);
    const V = model.cfg.vocab_size;
    const base = @sizeOf(Header) + ids.len * 4;
    try std.testing.expectEqual(base + 19 * V * 4, part.written().len);
    const x = std.mem.bytesAsSlice(f32, full.written()[base + 280 * V * 4 ..]);
    const y = std.mem.bytesAsSlice(f32, part.written()[base..]);
    for (x, y) |want, got| try std.testing.expectApproxEqAbs(want, got, 2e-3 * (1 + @abs(want)));
    st.reset(&model);
    var got = try compareBatched(a, &model, &st, part.written(), 0, null, 1);
    defer got.deinit(a);
    try std.testing.expectEqual(@as(usize, 19), got.summary().positions);
    try std.testing.expectApproxEqAbs(@as(f64, 0), got.summary().kl_max, 1e-7);
}

test "kld batch sizes 1 and 7 agree and can read each other's reference files" {
    const testing = std.testing;
    const io = testing.io;
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = engine.testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = engine.testdata.model });
    try tmp.dir.writeFile(io, .{
        .sub_path = "tokenizer.json",
        .data =
        \\{"model":{"type":"BPE","vocab":{"a":231,"b":101,"c":88,"d":175,"e":303,"f":257,"g":283,"h":173},"merges":[]}}
        ,
    });
    var input: [264]u8 = undefined;
    for (0..input.len / 8) |i| @memcpy(input[i * 8 ..][0..8], "abcdefgh");
    try tmp.dir.writeFile(io, .{ .sub_path = "text.txt", .data = &input });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    const text_file = try std.fs.path.join(a, &.{ dir, "text.txt" });
    const experts = try std.fs.path.join(a, &.{ dir, "experts.q4x" });
    const refs = [_][]const u8{
        try std.fs.path.join(a, &.{ dir, "one.ref" }),
        try std.fs.path.join(a, &.{ dir, "seven.ref" }),
    };
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try testing.expectEqual(0, try @import("quant.zig").run(io, gpa, a, &.{
        "--model", dir, "--out", experts, "--threads", "1",
    }, &out.writer));

    const sizes = [_][]const u8{ "1", "7" };
    for (sizes, refs) |size, path| {
        out.writer.end = 0;
        try testing.expectEqual(0, try run(io, gpa, a, &.{
            "--model", dir,  "--text",    text_file, "--save", path,  "--tokens", "261",
            "--batch", size, "--threads", "1",       "--gpu",  "off",
        }, &out.writer));
        try testing.expect(std.mem.indexOf(u8, out.written(), "260/260 positions, ") != null);
    }

    var baseline: Result = .{};
    defer baseline.deinit(gpa);
    for (refs, 0..) |path, ref_index| {
        for (sizes, 0..) |size, batch_index| {
            out.writer.end = 0;
            var result: Result = .{};
            defer result.deinit(gpa);
            const json = try std.fs.path.join(a, &.{ dir, "kl.json" });
            try testing.expectEqual(0, try runWithResult(io, gpa, a, &.{
                "--model", dir,  "--experts", experts, "--ref", path,
                "--batch", size, "--threads", "1",     "--gpu", "off",
                "--json",  json,
            }, &out.writer, &result));
            const jr = try std.Io.Dir.cwd().readFileAlloc(io, json, a, .limited(4096));
            const jv = try std.json.parseFromSliceLeaky(struct { positions: usize, kl: f64, top1: f64 }, a, jr, .{ .ignore_unknown_fields = true });
            try testing.expectEqual(@as(usize, 260), jv.positions);
            try testing.expectApproxEqRel(result.rep.mean(), jv.kl, 1e-9);
            try testing.expect(std.mem.indexOf(u8, out.written(), "260/260 positions, ") != null);
            try testing.expectEqual(260, result.rep.kls.items.len);
            if (ref_index == 0 and batch_index == 0) {
                std.mem.swap(Result, &baseline, &result);
                continue;
            }
            try testing.expectEqual(0, result.nonfinite);
            // Report.print sorts the KL values. Comparing all of them covers the reported percentiles.
            for (baseline.rep.kls.items, result.rep.kls.items) |want, got| {
                try testing.expectApproxEqAbs(want, got, 1e-4);
            }
            try testing.expectApproxEqAbs(baseline.rep.mean(), result.rep.mean(), 1e-4);
            try testing.expectEqual(baseline.rep.top1_same, result.rep.top1_same);
            // Perplexity exponentiates the mean NLL, so compare its relative error.
            try testing.expectApproxEqRel(@exp(baseline.rep.nll_ref / 260), @exp(result.rep.nll_ref / 260), 1e-4);
            try testing.expectApproxEqRel(@exp(baseline.rep.nll_got / 260), @exp(result.rep.nll_got / 260), 1e-4);
        }
    }
}

test {
    _ = @import("kld_xsens.zig");
    _ = @import("kld_topk.zig");
    _ = @import("kld_paired.zig");
}

test "Ctrl+C stops kld at the next chunk" {
    const a = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(a);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(a, &ckpt, engine.testdata.config);
    defer model.deinit();
    var st = try engine.State.init(a, &model);
    defer st.deinit();
    var ids: [40]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i * 7 % model.cfg.vocab_size);
    var w: std.Io.Writer.Allocating = .init(a);
    defer w.deinit();
    shutdown.request();
    defer shutdown.reset();
    try std.testing.expectError(error.Interrupted, saveBatched(&model, &st, &ids, 0, &w.writer, null, 4));
    // the header and tokens only: no chunk of logits went out after the stop
    try std.testing.expectEqual(@sizeOf(Header) + ids.len * 4, w.written().len);
}
