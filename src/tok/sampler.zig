const std = @import("std");
const scan = @import("scan.zig");

pub const SampleParams = struct {
    temperature: f32 = 0.0, // 0.0 -> structural greedy argmax fast path (zero FP ops on logits); callers that want chat use modelDefaults/effective
    top_p: f32 = 0.95,
    min_p: f32 = 0.0,
    top_k: u32 = 0, // 0 = off
    // OpenAI semantics, over the tokens generated so far in this reply (thinking included):
    // presence subtracts once per seen token, frequency subtracts per occurrence.
    presence_penalty: f32 = 0.0,
    frequency_penalty: f32 = 0.0,
    // HF semantics (multiplicative): 1.0 = off; positive seen logits divide, negative multiply.
    repetition_penalty: f32 = 1.0,
    /// A presence penalty for the thinking only (server/think_req.zig); null: the same all through.
    think: ?Think = null,
    /// Which fields a request set explicitly (given_* bits); the rest take model defaults.
    given: u32 = 0,

    pub const given_temperature: u32 = 1 << 0;
    pub const given_top_p: u32 = 1 << 1;
    pub const given_top_k: u32 = 1 << 2;
    pub const given_min_p: u32 = 1 << 3;
    pub const given_presence: u32 = 1 << 4;
    pub const given_frequency: u32 = 1 << 5;
    pub const given_repetition: u32 = 1 << 6;

    /// `presence` replaces presence_penalty until the reply has the token `end` (</think>).
    pub const Think = struct { presence: f32, end: u32 };

    /// The params for the next token after `counts`: `think` resolved. Asked per token, so
    /// a drafted round that closes the thinking half way switches right after </think>.
    pub fn at(p: SampleParams, counts: *const Counts) SampleParams {
        const t = p.think orelse return p;
        var out = p;
        out.think = null;
        if (!counts.map.contains(t.end)) out.presence_penalty = t.presence;
        return out;
    }

    /// Whether any token of the reply may be penalised (the thinking's counted).
    pub fn hasPenalties(p: SampleParams) bool {
        if (p.think) |t| if (t.presence != 0) return true;
        return p.presence_penalty != 0 or p.frequency_penalty != 0 or p.repetition_penalty != 1.0;
    }
};

/// Qwen's recommended defaults for this family: thinking on wants temperature 1.0 / top_p
/// 0.95 / top_k 20, thinking off 0.7 / 0.8 / 20; presence_penalty 1.5 against repetition,
/// except 0.0 when tools are present (coding/agent turns restate code legitimately).
/// Never temperature 0: greedy sampling degrades and loops (Qwen's guidance).
pub fn modelDefaults(thinking: bool, tools_present: bool) SampleParams {
    const presence: f32 = if (tools_present) 0.0 else 1.5;
    return if (thinking)
        .{ .temperature = 1.0, .top_p = 0.95, .min_p = 0.0, .top_k = 20, .presence_penalty = presence }
    else
        .{ .temperature = 0.7, .top_p = 0.8, .min_p = 0.0, .top_k = 20, .presence_penalty = presence };
}

/// generation_config.json / server defaults, under the request's mode defaults:
/// fields the checkpoint set keep their values, the rest follow thinking/tools.
/// A client that sent ANY sampling field (given != 0) gets none of this injected,
/// only its own fields over the neutral base — API callers set given bits in parseGenParams.
pub fn effective(p: SampleParams, thinking: bool, tools_present: bool) SampleParams {
    return effectiveOver(p, modelDefaults(thinking, tools_present));
}

/// effective with an explicit base (the checkpoint's generation_config.json):
/// given fields win, then base, then that base's own defaults for unset fields.
pub fn effectiveOver(p: SampleParams, base: SampleParams) SampleParams {
    var out = p;
    const d = base;
    if (p.given & SampleParams.given_temperature == 0) out.temperature = d.temperature;
    if (p.given & SampleParams.given_top_p == 0) out.top_p = d.top_p;
    if (p.given & SampleParams.given_top_k == 0) out.top_k = d.top_k;
    if (p.given & SampleParams.given_min_p == 0) out.min_p = d.min_p;
    if (p.given & SampleParams.given_presence == 0) out.presence_penalty = d.presence_penalty;
    if (p.given & SampleParams.given_frequency == 0) out.frequency_penalty = d.frequency_penalty;
    if (p.given & SampleParams.given_repetition == 0) out.repetition_penalty = d.repetition_penalty;
    return out;
}

/// /v1 rule: a client that sent ANY sampling field gets NO injected penalties or mode
/// defaults for the rest; only a client that sent none gets the model defaults.
/// `base` is the server's default_sample (generation_config.json over mode defaults
/// is composed by the caller into `defaults`); sent-none keeps `base` values as-is.
pub fn clientGivenAny(p: SampleParams) bool {
    return p.given != 0;
}

pub fn effectiveClient(p: SampleParams, defaults: SampleParams) SampleParams {
    if (p.given != 0) {
        // neutral base for the fields the client did not send
        var out = p;
        if (p.given & SampleParams.given_temperature == 0) out.temperature = 1.0;
        if (p.given & SampleParams.given_top_p == 0) out.top_p = 1.0;
        if (p.given & SampleParams.given_top_k == 0) out.top_k = 0;
        if (p.given & SampleParams.given_min_p == 0) out.min_p = 0;
        if (p.given & SampleParams.given_presence == 0) out.presence_penalty = 0;
        if (p.given & SampleParams.given_frequency == 0) out.frequency_penalty = 0;
        if (p.given & SampleParams.given_repetition == 0) out.repetition_penalty = 1.0;
        return out;
    }
    return defaults;
}

/// Per-request sparse counts of the tokens generated so far (one entry per distinct token).
pub const Counts = struct {
    map: std.AutoHashMapUnmanaged(u32, u32) = .empty,

    pub fn add(c: *Counts, alloc: std.mem.Allocator, id: u32) !void {
        const g = try c.map.getOrPut(alloc, id);
        if (!g.found_existing) g.value_ptr.* = 0;
        g.value_ptr.* += 1;
    }

    pub fn deinit(c: *Counts, alloc: std.mem.Allocator) void {
        c.map.deinit(alloc);
    }
};

fn penalise(logit: f32, count: u32, p: SampleParams) f32 {
    if (!std.math.isFinite(logit)) return logit;
    var v = logit;
    if (p.presence_penalty != 0) v -= p.presence_penalty;
    if (p.frequency_penalty != 0) v -= p.frequency_penalty * @as(f32, @floatFromInt(count));
    const rp = p.repetition_penalty;
    if (rp != 1.0 and rp > 0) v = if (v >= 0) v / rp else v * rp;
    return v;
}

/// Apply the penalties in place, only to the seen tokens (no full-vocabulary pass).
pub fn applyPenalty(logits: []f32, params: SampleParams, counts: *const Counts) void {
    const p = params.at(counts);
    if (!p.hasPenalties()) return;
    var it = counts.map.iterator();
    while (it.next()) |e| {
        const id = e.key_ptr.*;
        if (id < logits.len) logits[id] = penalise(logits[id], e.value_ptr.*, p);
    }
}

/// One touched id and its pre-penalty logit, for save/restore in place.
pub const Saved = struct { id: u32, logit: f32 };

/// Penalise `logits` in place, returning the touched logits to restore. No full-row
/// copy: the caller saves, samples, then restoreRow. `logits` must be mutable
/// (the session's own row) and writable only until restoreRow runs.
pub fn penaliseRow(alloc: std.mem.Allocator, logits: []f32, params: SampleParams, counts: ?*const Counts) ![]Saved {
    const c = counts orelse return &.{};
    const p = params.at(c);
    if (!p.hasPenalties()) return &.{};
    const saved = try alloc.alloc(Saved, c.map.count());
    var n: usize = 0;
    var it = c.map.iterator();
    while (it.next()) |e| {
        const id = e.key_ptr.*;
        if (id >= logits.len) continue;
        saved[n] = .{ .id = id, .logit = logits[id] };
        logits[id] = penalise(logits[id], e.value_ptr.*, p);
        n += 1;
    }
    return saved[0..n];
}

pub fn restoreRow(logits: []f32, saved: []const Saved) void {
    for (saved) |s| logits[s.id] = s.logit;
}

/// applyPenalty for a compact (restricted-output) logit row: ids[i] is row i's token id.
pub fn applyPenaltyIds(logits: []f32, ids: []const u32, params: SampleParams, counts: *const Counts) void {
    const p = params.at(counts);
    if (!p.hasPenalties()) return;
    var it = counts.map.iterator();
    while (it.next()) |e| {
        const j = std.sort.binarySearch(u32, ids, e.key_ptr.*, struct {
            fn order(key: u32, value: u32) std.math.Order {
                return std.math.order(key, value);
            }
        }.order);
        if (j) |jj| {
            if (ids[jj] == e.key_ptr.*) logits[jj] = penalise(logits[jj], e.value_ptr.*, p);
        }
    }
}

/// Argmax over a penalised/masked row.
pub fn argmaxPenalised(logits: []const f32, p: SampleParams, counts: ?*const Counts) u32 {
    const c = counts orelse return argmax(logits);
    const params = p.at(c);
    if (!params.hasPenalties()) return argmax(logits);
    var best: u32 = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        const id: u32 = @intCast(i);
        var x = v;
        if (c.map.get(id)) |n| x = penalise(v, n, params);
        if (x > best_v) {
            best_v = x;
            best = id;
        }
    }
    return best;
}

/// Structural greedy argmax (zero expf/softmax/sort overhead). NaN never wins; the first
/// of equal maxima does; all -inf/NaN gives 0.
pub fn argmax(logits: []const f32) u32 {
    const m = scan.max(logits);
    if (m == -std.math.inf(f32)) return 0;
    return @intCast(scan.first(logits, m).?);
}

pub fn sample(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, rnd: std.Random) !u32 {
    return sampleInnerAlloc(alloc, logits, params, rnd);
}

/// sample with the reply's token counts: penalties applied to a copy, only when set.
pub fn sampleC(alloc: std.mem.Allocator, logits: []f32, params: SampleParams, counts: ?*const Counts, rnd: std.Random) !u32 {
    const saved = try penaliseRow(alloc, logits, params, counts);
    defer {
        restoreRow(logits, saved);
        if (saved.len > 0) alloc.free(saved);
    }
    return sampleInnerAlloc(alloc, logits, params, rnd);
}

/// Sample from an already-penalised row (see penaliseRow); caller passes its allocator.
pub fn samplePenalised(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, rnd: std.Random) !u32 {
    return sampleInnerAlloc(alloc, logits, params, rnd);
}

fn sampleInnerAlloc(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, rnd: std.Random) !u32 {
    if (logits.len == 0) return error.EmptyLogits;
    if (params.temperature <= 0.0) return argmax(logits);

    var cands: std.ArrayList(Candidate) = .empty;
    defer cands.deinit(alloc);
    const mass = try weights(alloc, logits, params, &cands);
    if (cands.items.len == 0) return argmax(logits);

    var r = rnd.float(f32) * mass;
    for (cands.items) |c| {
        r -= c.p;
        if (r <= 0.0) return c.id;
    }
    return cands.items[0].id;
}

const Candidate = struct { id: u32, p: f32 };

/// Retain the same unnormalized weights and order used by sample. NaN counts as masked.
/// No candidates (callers then take argmax) when all are masked, a logit is +inf, or
/// 1/temperature is not finite.
fn weights(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, cands: *std.ArrayList(Candidate)) !f32 {
    const inv_t = 1.0 / params.temperature;
    const max_v = scan.max(logits);
    if (std.math.isInf(max_v) or !std.math.isFinite(inv_t)) return 0;

    // min_p filter before sorting (fast O(V) pass)
    const min_logit = if (params.min_p > 0.0) max_v + @log(params.min_p) / inv_t else -std.math.inf(f32);
    var sum: f32 = 0.0;
    const k = params.top_k;
    if (k > 0 and k <= 1024) {
        // keep only the k best while scanning (descending): no sort of the whole vocabulary,
        // which cost several ms a token at 248K entries
        try selectTop(alloc, logits, k, min_logit, cands);
        if (cands.items.len == 0) return 0;
        for (cands.items) |*c| {
            c.p = @exp((c.p - max_v) * inv_t);
            sum += c.p;
        }
    } else nucleus: {
        // top_k off: the nucleus almost always lies in the best 1024, so find those without
        // sorting the vocabulary and stop where their mass reaches top_p of the total
        // (the total summed as the full path does); otherwise sort everything below
        if (k == 0 and params.top_p < 1.0) {
            var total: f32 = 0.0;
            for (logits) |v| {
                if (v != -std.math.inf(f32) and v >= min_logit) total += @exp((v - max_v) * inv_t);
            }
            const want = params.top_p * total;
            // first the tokens within 6/t, then 16/t of the best (each one below weighs < e^-6,
            // e^-16 of it): when the nucleus lies there it is the same prefix of the best 1024
            for ([_]f32{ 6, 16, 0 }) |w| {
                if (w == 0) {
                    try selectTop(alloc, logits, 1024, min_logit, cands);
                } else if (!try band(alloc, logits, @max(min_logit, max_v - w / inv_t), 1024, cands)) continue;
                var cum: f32 = 0.0;
                for (cands.items, 0..) |*c, i| {
                    c.p = @exp((c.p - max_v) * inv_t);
                    cum += c.p;
                    if (cum >= want) {
                        cands.shrinkRetainingCapacity(i + 1);
                        return cum;
                    }
                }
                cands.clearRetainingCapacity();
            }
        }
        for (logits, 0..) |v, i| {
            // Masked tokens do not count toward top_k, even with min_p off.
            if (v != -std.math.inf(f32) and v >= min_logit) {
                const p = @exp((v - max_v) * inv_t);
                sum += p;
                try cands.append(alloc, .{ .id = @intCast(i), .p = p });
            }
        }
        if (cands.items.len == 0) return 0;

        std.mem.sort(Candidate, cands.items, {}, struct {
            fn gt(_: void, a: Candidate, b: Candidate) bool {
                return a.p > b.p;
            }
        }.gt);

        if (k > 0 and cands.items.len > k) {
            cands.shrinkRetainingCapacity(k);
            sum = 0.0;
            for (cands.items) |c| sum += c.p;
        }
        break :nucleus;
    }
    const thresh = params.top_p * sum;
    var cum: f32 = 0.0;
    var keep: usize = 0;
    for (cands.items, 0..) |c, i| {
        cum += c.p;
        keep = i + 1;
        if (cum >= thresh) break;
    }

    cands.shrinkRetainingCapacity(keep);
    return cum;
}

/// The k largest logits at or above min_logit into cands, in descending order (raw logits in .p).
fn selectTop(alloc: std.mem.Allocator, logits: []const f32, k: u32, min_logit: f32, cands: *std.ArrayList(Candidate)) !void {
    try cands.ensureTotalCapacity(alloc, k);
    var i: usize = 0;
    while (i < logits.len) : (i += scan.L) {
        // skip 16 at a time while none can enter (the bar only rises)
        const full = cands.items.len == k;
        if (i + scan.L <= logits.len and !scan.any(logits, i, if (full) cands.items[k - 1].p else -std.math.inf(f32), min_logit)) continue;
        for (logits[i..@min(i + scan.L, logits.len)], i..) |v, id| insert(cands, k, min_logit, v, id);
    }
}

/// Every logit at or above lo (finite) into cands (raw logits in .p), best first, ties by
/// id; false, with cands empty, if there are more than max.
fn band(alloc: std.mem.Allocator, logits: []const f32, lo: f32, max: usize, cands: *std.ArrayList(Candidate)) !bool {
    try cands.ensureTotalCapacity(alloc, max);
    var i: usize = 0;
    while (i < logits.len) : (i += scan.L) {
        if (i + scan.L <= logits.len and !scan.any(logits, i, -std.math.inf(f32), lo)) continue;
        for (logits[i..@min(i + scan.L, logits.len)], i..) |v, id| {
            if (!(v >= lo)) continue;
            if (cands.items.len == max) {
                cands.clearRetainingCapacity();
                return false;
            }
            cands.appendAssumeCapacity(.{ .id = @intCast(id), .p = v });
        }
    }
    std.mem.sort(Candidate, cands.items, {}, struct {
        fn better(_: void, a: Candidate, b: Candidate) bool {
            return a.p > b.p or (a.p == b.p and a.id < b.id);
        }
    }.better);
    return true;
}

fn insert(cands: *std.ArrayList(Candidate), k: u32, min_logit: f32, v: f32, i: usize) void {
    if (v == -std.math.inf(f32) or !(v >= min_logit)) return; // NaN too
    const n = cands.items.len;
    if (n == k and v <= cands.items[n - 1].p) return;
    if (n < k) cands.appendAssumeCapacity(undefined);
    var j = cands.items.len - 1;
    while (j > 0 and cands.items[j - 1].p < v) : (j -= 1) cands.items[j] = cands.items[j - 1];
    cands.items[j] = .{ .id = @intCast(i), .p = v };
}

/// Verify a point-mass proposal. Partition the target distribution into the
/// proposed token and its complement, using a single uniform draw.
pub fn verify(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, proposal: ?u32, rnd: std.Random) !u32 {
    return verifyInner(alloc, logits, params, proposal, rnd);
}

/// verify with the reply's token counts: penalties in place (touched ids saved/restored).
pub fn verifyC(alloc: std.mem.Allocator, logits: []f32, params: SampleParams, counts: ?*const Counts, proposal: ?u32, rnd: std.Random) !u32 {
    const saved = try penaliseRow(alloc, logits, params, counts);
    defer {
        restoreRow(logits, saved);
        if (saved.len > 0) alloc.free(saved);
    }
    return verifyInner(alloc, logits, params, proposal, rnd);
}

/// verify with counts and a compact (restricted-output) row: ids[i] maps row i to a token id.
pub fn verifyIds(alloc: std.mem.Allocator, logits: []f32, ids: []const u32, params: SampleParams, counts: ?*const Counts, proposal: ?u32, rnd: std.Random) !u32 {
    if (counts != null and params.hasPenalties()) applyPenaltyIds(logits, ids, params, counts.?);
    return verifyInner(alloc, logits, params, proposal, rnd);
}

/// VerifyPenalised from an already-penalised row (see penaliseRow).
pub fn verifyPenalised(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, proposal: ?u32, rnd: std.Random) !u32 {
    return verifyInner(alloc, logits, params, proposal, rnd);
}

fn verifyInner(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, proposal: ?u32, rnd: std.Random) !u32 {
    if (logits.len == 0) return error.EmptyLogits;
    if (proposal == null or params.temperature <= 0.0) return sample(alloc, logits, params, rnd);
    return verifyAt(alloc, logits, params, proposal, rnd.float(f64));
}

fn verifyAt(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, proposal: ?u32, u: f64) !u32 {
    if (logits.len == 0) return error.EmptyLogits;
    std.debug.assert(proposal != null and params.temperature > 0.0); // verifyInner guards both

    var cands: std.ArrayList(Candidate) = .empty;
    defer cands.deinit(alloc);
    _ = try weights(alloc, logits, params, &cands);
    var proposed_mass: f64 = 0;
    var residual_mass: f64 = 0;
    var fallback = argmax(logits);
    for (cands.items) |c| {
        if (c.id == proposal.?) {
            proposed_mass = c.p;
        } else if (c.p > 0) {
            residual_mass += c.p;
            fallback = c.id;
        }
    }
    var r = u * (proposed_mass + residual_mass);
    if (r < proposed_mass or (proposed_mass > 0 and residual_mass == 0)) return proposal.?;
    r -= proposed_mass;
    for (cands.items) |c| {
        if (c.id == proposal.?) continue;
        r -= c.p;
        if (r < 0) return c.id;
    }
    return fallback;
}

test "point-mass verification distribution is exact under a uniform sweep" {
    const a = std.testing.allocator;
    const logits = [_]f32{ 5.0, 4.2, 3.6, 3.0, 2.4, 1.8, 1.2, 0.6, 0, -0.6, -1.2, -2, -3, -4, -6, -10 };
    const params: SampleParams = .{ .temperature = 1.3, .top_k = 6, .top_p = 0.85, .min_p = 0.04 };
    var cands: std.ArrayList(Candidate) = .empty;
    defer cands.deinit(a);
    const mass = try weights(a, &logits, params, &cands);
    try std.testing.expect(cands.items.len >= 3);
    var outside: u32 = 6;
    for (cands.items) |c| if (c.id == outside) {
        outside = @intCast(logits.len - 1);
    };
    try std.testing.expect(outside < logits.len);
    for (cands.items) |c| try std.testing.expect(c.id != outside);
    const n = 100_000;
    const proposals = [_]?u32{ cands.items[0].id, cands.items[1].id, cands.items[2].id, outside };
    for (proposals) |proposal| {
        var hist: [logits.len]usize = @splat(0);
        for (0..n) |i| {
            const u = (@as(f64, @floatFromInt(i)) + 0.5) / @as(f64, n);
            hist[try verifyAt(a, &logits, params, proposal, u)] += 1;
        }
        for (cands.items) |c| {
            const want = @as(f64, c.p) / @as(f64, mass);
            const got = @as(f64, @floatFromInt(hist[c.id])) / @as(f64, n);
            try std.testing.expect(@abs(got - want) <= 2e-5);
        }
        for (logits, 0..) |_, id| {
            var kept = false;
            for (cands.items) |c| kept = kept or c.id == id;
            if (!kept) try std.testing.expectEqual(@as(usize, 0), hist[id]);
        }
        // the outside proposal never appears; its histogram is sample's
        // distribution (weights() is the distribution sample() draws from)
        try std.testing.expectEqual(@as(usize, 0), hist[outside]);
        var total: usize = 0;
        for (hist) |h| total += h;
        try std.testing.expectEqual(@as(usize, n), total);
    }
}

test "a thinking penalty holds up to </think> and not past it" {
    const a = std.testing.allocator;
    var c: Counts = .{};
    defer c.deinit(a);
    try c.add(a, 0);
    const p: SampleParams = .{ .think = .{ .presence = 1.5, .end = 3 } };
    try std.testing.expect(p.hasPenalties());
    try std.testing.expect(!(SampleParams{ .think = .{ .presence = 0, .end = 3 } }).hasPenalties());

    // thinking: the seen token loses 1.5 on every path
    const raw = [_]f32{ 5, 4, 0, 0 };
    var row = raw;
    try std.testing.expectEqual(@as(u32, 1), argmaxPenalised(&row, p, &c));
    const saved = try penaliseRow(a, &row, p, &c);
    try std.testing.expectEqual(@as(f32, 3.5), row[0]);
    restoreRow(&row, saved);
    a.free(saved);
    applyPenalty(&row, p, &c);
    try std.testing.expectEqual(@as(f32, 3.5), row[0]);
    row = raw;
    applyPenaltyIds(&row, &.{ 0, 1, 2, 3 }, p, &c);
    try std.testing.expectEqual(@as(f32, 3.5), row[0]);

    // past </think>: untouched, though the thinking's tokens are still counted
    try c.add(a, 3);
    row = raw;
    try std.testing.expectEqual(@as(u32, 0), argmaxPenalised(&row, p, &c));
    try std.testing.expectEqual(@as(usize, 0), (try penaliseRow(a, &row, p, &c)).len);
    applyPenalty(&row, p, &c);
    applyPenaltyIds(&row, &.{ 0, 1, 2, 3 }, p, &c);
    try std.testing.expectEqualSlices(f32, &raw, &row);

    // the reply's own penalty: replaced while thinking (0 turns it off), back for the answer
    var q = p;
    q.presence_penalty = 1;
    applyPenalty(&row, q, &c);
    try std.testing.expectEqual(@as(f32, 4), row[0]);
    q.think.?.presence = 0;
    _ = c.map.remove(3);
    row = raw;
    applyPenalty(&row, q, &c);
    try std.testing.expectEqualSlices(f32, &raw, &row);
}

test "penalties: presence once, frequency per count, repetition multiplicative" {
    const a = std.testing.allocator;
    var c: Counts = .{};
    defer c.deinit(a);
    try c.add(a, 0);
    try c.add(a, 0);
    try c.add(a, 1);
    var lg = [_]f32{ 4, -2, 10 };
    applyPenalty(&lg, .{ .presence_penalty = 1.5, .frequency_penalty = 0.25 }, &c);
    try std.testing.expectEqual(@as(f32, 4 - 1.5 - 0.5), lg[0]);
    try std.testing.expectEqual(@as(f32, -2 - 1.5 - 0.25), lg[1]);
    try std.testing.expectEqual(@as(f32, 10), lg[2]);
    var lg2 = [_]f32{ 4, -2, 10 };
    applyPenalty(&lg2, .{ .repetition_penalty = 2.0, .presence_penalty = 0 }, &c);
    try std.testing.expectEqual(@as(f32, 2), lg2[0]);
    try std.testing.expectEqual(@as(f32, -4), lg2[1]);
    // greedy: a strong presence penalty dethrones the seen token
    var prng = std.Random.DefaultPrng.init(7);
    var counts: Counts = .{};
    defer counts.deinit(a);
    try counts.add(a, 0);
    var lg3 = [_]f32{ 5, 1 };
    try std.testing.expectEqual(@as(u32, 1), try sampleC(a, &lg3, .{ .presence_penalty = 10 }, &counts, prng.random()));
    try std.testing.expectEqualSlices(f32, &.{ 5, 1 }, &lg3); // restored
    try std.testing.expectEqual(@as(u32, 1), argmaxPenalised(&.{ 5, 1 }, .{ .presence_penalty = 10 }, &counts));
    // compact rows: ids map to full token ids
    var compact = [_]f32{ 5, 1 };
    applyPenaltyIds(&compact, &.{ 7, 9 }, .{ .presence_penalty = 2 }, &counts);
    try std.testing.expectEqual(@as(f32, 5), compact[0]);
    try counts.add(a, 7);
    applyPenaltyIds(&compact, &.{ 7, 9 }, .{ .presence_penalty = 2 }, &counts);
    try std.testing.expectEqual(@as(f32, 3), compact[0]);
}

test "model defaults follow Qwen guidance; explicit fields win" {
    const on = modelDefaults(true, false);
    try std.testing.expectEqual(@as(f32, 1.0), on.temperature);
    try std.testing.expectEqual(@as(f32, 0.95), on.top_p);
    try std.testing.expectEqual(@as(u32, 20), on.top_k);
    try std.testing.expectEqual(@as(f32, 1.5), on.presence_penalty);
    try std.testing.expectEqual(@as(f32, 0), modelDefaults(true, true).presence_penalty);
    const off = modelDefaults(false, false);
    try std.testing.expectEqual(@as(f32, 0.7), off.temperature);
    try std.testing.expectEqual(@as(f32, 0.8), off.top_p);
    try std.testing.expectEqual(@as(f32, 1.5), off.presence_penalty);
    // thinking off with tools: presence 0 in both branches (never penalise tool args)
    try std.testing.expectEqual(@as(f32, 0), modelDefaults(false, true).presence_penalty);
    try std.testing.expectEqual(@as(f32, 0.7), modelDefaults(false, true).temperature);
    const req: SampleParams = .{ .temperature = 0, .given = SampleParams.given_temperature };
    try std.testing.expectEqual(@as(f32, 0), effective(req, true, false).temperature);
    try std.testing.expectEqual(@as(f32, 0.95), effective(req, true, false).top_p);
}

test "generation_config under mode defaults; any client field disables injection" {
    // a checkpoint field (given in default_sample) survives every mode
    const gen: SampleParams = .{ .temperature = 0.6, .given = SampleParams.given_temperature };
    const over = effectiveOver(gen, modelDefaults(false, true));
    try std.testing.expectEqual(@as(f32, 0.6), over.temperature);
    try std.testing.expectEqual(@as(f32, 0.8), over.top_p); // not set: mode default
    try std.testing.expectEqual(@as(f32, 0), over.presence_penalty); // tools present
    // /v1 rule: sending ANY field -> no injected penalties or mode defaults for the rest
    const sent: SampleParams = .{ .temperature = 0.3, .given = SampleParams.given_temperature };
    const got = effectiveClient(sent, modelDefaults(true, false));
    try std.testing.expectEqual(@as(f32, 0.3), got.temperature);
    try std.testing.expectEqual(@as(f32, 1.0), got.top_p); // neutral, not injected 0.95
    try std.testing.expectEqual(@as(f32, 0), got.presence_penalty);
    try std.testing.expectEqual(@as(f32, 1.0), got.repetition_penalty);
    // sending none -> the defaults verbatim
    const none: SampleParams = .{};
    try std.testing.expectEqual(modelDefaults(true, false), effectiveClient(none, modelDefaults(true, false)));
}

test "penaliseRow/restoreRow round-trips touched ids only" {
    const a = std.testing.allocator;
    var counts: Counts = .{};
    defer counts.deinit(a);
    try counts.add(a, 0);
    try counts.add(a, 2);
    var lg = [_]f32{ 5, 1, 3 };
    const saved = try penaliseRow(a, &lg, .{ .presence_penalty = 2 }, &counts);
    defer if (saved.len > 0) a.free(saved);
    try std.testing.expectEqual(@as(f32, 3), lg[0]);
    try std.testing.expectEqual(@as(f32, 1), lg[1]); // untouched
    try std.testing.expectEqual(@as(f32, 1), lg[2]);
    restoreRow(&lg, saved);
    try std.testing.expectEqualSlices(f32, &.{ 5, 1, 3 }, &lg);
    // no penalties / no counts: empty save, row untouched
    const none = try penaliseRow(a, &lg, .{}, &counts);
    try std.testing.expectEqual(@as(usize, 0), none.len);
    try std.testing.expectEqualSlices(f32, &.{ 5, 1, 3 }, &lg);
}

test "Sampler: greedy argmax and top-p/min-p sampling" {
    const logits = [_]f32{ -1.0, 0.2, 4.5, 1.1, -3.0 };
    try std.testing.expectEqual(@as(u32, 2), argmax(&logits));

    var prng = std.Random.DefaultPrng.init(0x5A39_1E01);
    const id = try sample(std.testing.allocator, &logits, .{ .temperature = 0.7, .top_p = 0.9, .min_p = 0.05 }, prng.random());
    try std.testing.expect(id < logits.len);

    // top_k = 2 can only ever return the two largest logits
    for (0..200) |_| {
        const k = try sample(std.testing.allocator, &logits, .{ .temperature = 5.0, .top_p = 1.0, .top_k = 2 }, prng.random());
        try std.testing.expect(k == 2 or k == 3);
    }
}

test "NaN is masked, +inf wins, all-masked and tiny temperatures stay in range" {
    const a = std.testing.allocator;
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    try std.testing.expectEqual(@as(u32, 2), argmax(&.{ nan, 1, 5 }));
    try std.testing.expectEqual(@as(u32, 0), argmax(&.{ -inf, nan }));
    var prng = std.Random.DefaultPrng.init(1);
    // NaN never drawn, and does not freeze the draw on one token
    for ([_]SampleParams{
        .{ .temperature = 1, .top_p = 1, .top_k = 3 },
        .{ .temperature = 1, .top_p = 1 },
        .{ .temperature = 1, .top_p = 0.99 },
    }) |p| {
        var seen = [_]bool{ false, false, false };
        for (0..200) |_| {
            const id = try sample(a, &.{ 0, nan, 0 }, p, prng.random());
            try std.testing.expect(id != 1);
            seen[id] = true;
        }
        try std.testing.expect(seen[0] and seen[2]);
        try std.testing.expect(try verify(a, &.{ 0, nan, 0 }, p, 1, prng.random()) != 1);
    }
    for ([_]SampleParams{ .{ .temperature = 1, .top_p = 1 }, .{ .temperature = 1, .top_p = 0.9 }, .{ .temperature = 1, .top_k = 2 } }) |p| {
        try std.testing.expectEqual(@as(u32, 1), try sample(a, &.{ 3, inf, inf }, p, prng.random()));
        try std.testing.expectEqual(@as(u32, 0), try sample(a, &.{ -inf, nan, -inf }, p, prng.random()));
        try std.testing.expectEqual(@as(u32, 1), try verify(a, &.{ 3, inf, 0 }, p, 0, prng.random()));
    }
    try std.testing.expectError(error.EmptyLogits, sample(a, &.{}, .{}, prng.random()));
    try std.testing.expectError(error.EmptyLogits, verify(a, &.{}, .{ .temperature = 1 }, 0, prng.random()));
    // a denormal temperature makes 1/t infinite: greedy
    try std.testing.expectEqual(@as(u32, 1), try sample(a, &.{ 0, 5, 1 }, .{ .temperature = 1e-45, .top_p = 0.9 }, prng.random()));
}

test "compact sampling matches full masked sampling with the same seed" {
    const ids = [_]u32{ 1, 3, 4, 7, 10 };
    const compact = [_]f32{ 0.7, 1.5, 1.5, 0.6, -8 };
    var masked: [13]f32 = @splat(-std.math.inf(f32));
    for (ids, compact) |id, logit| masked[id] = logit;
    for ([_]SampleParams{
        .{ .temperature = 0 },
        .{ .temperature = 0.7, .top_p = 1 },
        .{ .temperature = 0.7, .top_p = 0.8 },
        .{ .temperature = 0.7, .top_p = 1, .min_p = 0.35 },
        .{ .temperature = 2.0, .top_p = 1, .top_k = 2 },
        .{ .temperature = 2.0, .top_p = 0.9, .top_k = 8 },
        .{ .temperature = 1.5, .top_p = 0.85, .min_p = 0.3, .top_k = 3 },
    }) |params| {
        var compact_prng = std.Random.DefaultPrng.init(123);
        var masked_prng = std.Random.DefaultPrng.init(123);
        for (0..200) |_| {
            const index = try sample(std.testing.allocator, &compact, params, compact_prng.random());
            const expected = try sample(std.testing.allocator, &masked, params, masked_prng.random());
            try std.testing.expectEqual(expected, ids[index]);
        }
    }
}

test "compact row penalties hit by token id, not by slot index" {
    const a = std.testing.allocator;
    var counts: Counts = .{};
    defer counts.deinit(a);
    try counts.add(a, 7);
    const p: SampleParams = .{ .presence_penalty = 10 };
    const ids = [_]u32{ 3, 7, 9 };
    // by id: token 7 (slot 1) drops to -5, so argmax picks slot 2 (token 9)
    var lg = [_]f32{ 1.0, 5.0, 4.0 };
    applyPenaltyIds(&lg, &ids, p, &counts);
    try std.testing.expectEqual(@as(u32, 2), argmax(&lg));
    // by slot index (the old compact path): slot 1 is checked against counts{1},
    // so token 7 keeps its logit and wins
    try std.testing.expectEqual(@as(u32, 1), argmaxPenalised(&.{ 1.0, 5.0, 4.0 }, p, &counts));
}

test "top-k selection without a full sort keeps the same candidates and weights" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(9);
    const logits = try a.alloc(f32, 5000);
    defer a.free(logits);
    for (logits) |*v| v.* = prng.random().floatNorm(f32) * 3;
    for ([_]u32{ 1, 20, 300 }) |k| {
        var fast: std.ArrayList(Candidate) = .empty;
        defer fast.deinit(a);
        const pa = SampleParams{ .temperature = 0.8, .top_p = 0.9, .top_k = k, .presence_penalty = 0 };
        const sa = try weights(a, logits, pa, &fast);
        var slow_k: std.ArrayList(Candidate) = .empty;
        defer slow_k.deinit(a);
        const sc = try weightsSorted(a, logits, pa, &slow_k);
        try std.testing.expectEqual(slow_k.items.len, fast.items.len);
        for (slow_k.items, fast.items) |x, y| try std.testing.expectEqual(x.id, y.id);
        try std.testing.expectApproxEqRel(sc, sa, 1e-5);
    }
}

/// The original full-sort selection, for the test above.
fn weightsSorted(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, cands: *std.ArrayList(Candidate)) !f32 {
    const k = params.top_k;
    // top_k above 1024 takes the sorting branch; then cut to k and apply top_p by hand
    _ = try weights(alloc, logits, .{ .temperature = params.temperature, .top_p = 1.0, .min_p = params.min_p, .top_k = 4096 }, cands);
    if (cands.items.len > k) cands.shrinkRetainingCapacity(k);
    var sum: f32 = 0;
    for (cands.items) |c| sum += c.p;
    const thresh = params.top_p * sum;
    var cum: f32 = 0;
    var keep: usize = 0;
    for (cands.items, 0..) |c, i| {
        cum += c.p;
        keep = i + 1;
        if (cum >= thresh) break;
    }
    cands.shrinkRetainingCapacity(keep);
    return cum;
}

test "top_p without top_k keeps the same tokens and mass as sorting the whole vocabulary" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    const logits = try alloc.alloc(f32, 6000);
    defer alloc.free(logits);
    for (0..20) |round| {
        for (logits) |*v| v.* = prng.random().floatNorm(f32) * @as(f32, @floatFromInt(1 + round % 5));
        const p: SampleParams = .{ .temperature = 0.8, .top_p = if (round % 2 == 0) 0.9 else 0.995, .top_k = 0, .presence_penalty = 0 };
        var fast: std.ArrayList(Candidate) = .empty;
        defer fast.deinit(alloc);
        var full: std.ArrayList(Candidate) = .empty;
        defer full.deinit(alloc);
        const mf = try weights(alloc, logits, p, &fast);
        var pf = p;
        pf.top_k = 100000; // forces the sort of everything
        const ms = try weights(alloc, logits, pf, &full);
        try std.testing.expectEqual(full.items.len, fast.items.len);
        for (fast.items, full.items) |a, b| try std.testing.expectEqual(b.id, a.id);
        try std.testing.expectApproxEqRel(ms, mf, 1e-5);
    }
}

test "vector top-k scan keeps the scalar scan's candidates and order" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(17);
    const r = prng.random();
    var xs: [700]f32 = undefined;
    for (0..300) |round| {
        const n = 1 + r.uintLessThan(usize, xs.len);
        for (xs[0..n]) |*v| v.* = switch (r.uintLessThan(u8, 10)) {
            0 => std.math.nan(f32),
            1 => -std.math.inf(f32),
            2, 3 => @floatFromInt(r.uintLessThan(u8, 4)), // ties
            else => r.floatNorm(f32) * 2,
        };
        const k: u32 = 1 + r.uintLessThan(u32, 40);
        const lo: f32 = if (round % 3 == 0) 0.5 else -std.math.inf(f32);
        var got: std.ArrayList(Candidate) = .empty;
        defer got.deinit(a);
        try selectTop(a, xs[0..n], k, lo, &got);
        var want: std.ArrayList(Candidate) = .empty;
        defer want.deinit(a);
        try want.ensureTotalCapacity(a, k);
        for (xs[0..n], 0..) |v, i| insert(&want, k, lo, v, i);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.items), std.mem.sliceAsBytes(got.items));
    }
}

test {
    _ = scan;
}

test "the nucleus from the band is the one from the best 1024, weights and all" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(23);
    const r = prng.random();
    const xs = try a.alloc(f32, 3000);
    defer a.free(xs);
    var compared: usize = 0;
    for (0..200) |round| {
        for (xs) |*v| v.* = if (r.uintLessThan(u8, 9) == 0) @floatFromInt(r.uintLessThan(u8, 3)) else r.floatNorm(f32) * 2;
        for (0..1 + round % 20) |_| xs[r.uintLessThan(usize, xs.len)] = 6 + r.float(f32) * 10 * @as(f32, @floatFromInt(round % 3));
        const p: SampleParams = .{ .temperature = 0.3 + r.float(f32) * 1.2, .top_p = 0.5 + r.float(f32) * 0.49, .min_p = if (round % 4 == 0) 0.01 else 0, .top_k = 0, .presence_penalty = 0 };
        var got: std.ArrayList(Candidate) = .empty;
        defer got.deinit(a);
        const mg = try weights(a, xs, p, &got);
        // the selection before the band: the best 1024, cut where the mass reaches top_p
        const inv_t = 1 / p.temperature;
        const mx = scan.max(xs);
        const lo = if (p.min_p > 0) mx + @log(p.min_p) / inv_t else -std.math.inf(f32);
        var want: std.ArrayList(Candidate) = .empty;
        defer want.deinit(a);
        try selectTop(a, xs, 1024, lo, &want);
        var total: f32 = 0;
        for (xs) |v| if (v >= lo) {
            total += @exp((v - mx) * inv_t);
        };
        var cum: f32 = 0;
        const n = for (want.items, 0..) |*c, i| {
            c.p = @exp((c.p - mx) * inv_t);
            cum += c.p;
            if (cum >= p.top_p * total) break i + 1;
        } else continue; // past 1024: the full sort, as before
        try std.testing.expectEqual(cum, mg);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.items[0..n]), std.mem.sliceAsBytes(got.items));
        compared += 1;
    }
    try std.testing.expect(compared >= 150);
}
