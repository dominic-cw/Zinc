//! Constrained decoding without a drafter: each step's row is masked by the request's
//! grammar; tokens it forces are taken without sampling and fed together with the sampled
//! token before them, in one batch (a device round on the GPU trunk, prefill on the host).
const std = @import("std");
const model_zig = @import("model.zig");
const sampler = @import("../tok/sampler.zig");
const Constraint = @import("../tok/grammar_constraint.zig").Constraint;
const verify_dev = @import("verify_dev.zig");
const prefill = @import("prefill.zig");
const Session = @import("session.zig").Session;

/// Most tokens fed in one batch.
pub const max_run = 16;

pub fn run(
    s: *Session,
    alloc: std.mem.Allocator,
    first: []const f32,
    budget: usize,
    stop_id: ?u32,
    params: sampler.SampleParams,
    c: *Constraint,
    ctx: anytype,
    comptime on_token: fn (@TypeOf(ctx), u32) anyerror!void,
) !usize {
    const row = try alloc.alloc(f32, first.len);
    defer alloc.free(row);
    var feeder: Feeder = .{ .s = s, .alloc = alloc };
    defer feeder.deinit();
    const ids = if (s.output) |o| o.ids else null;
    var logits = first;
    var produced: usize = 0;
    s.truncated = false;
    defer s.truncated = budget != 0 and produced >= budget;
    var toks: [max_run]u32 = undefined;
    // a device round takes at most maxTokens; make its buffers once at that size
    var cap: usize = max_run;
    if (s.st.dev) |dev| {
        cap = @min(cap, verify_dev.Verify.maxTokens(&s.st));
        if (cap > 1 and !verify_dev.ready(s.model, &s.st, dev, cap)) cap = 1;
    }
    var work_start = s.usageNow();
    outer: while (produced < budget) {
        var n: usize = 0;
        while (n < cap and produced < budget) {
            const q = c.forced();
            var next: u32 = undefined;
            if (q.len > 0) {
                next = q[0];
            } else if (n > 0) {
                break; // a choice: it needs the logits after the run
            } else {
                if (c.finished()) break :outer;
                @memcpy(row, logits);
                if (c.apply(row, ids) == 0) break :outer;
                // compact row: penalise by id (row is a scratch copy, no restore needed)
                const index = if (ids) |l| blk: {
                    if (s.counts) |cnt| sampler.applyPenaltyIds(row, l, params, cnt);
                    break :blk try sampler.samplePenalised(alloc, row, params, s.prng.random());
                } else try sampler.sampleC(alloc, row, params, s.counts, s.prng.random());
                next = if (ids) |l| l[index] else index;
            }
            if (next == s.model.cfg.eos_token_id or next == stop_id) break :outer;
            c.advance(next);
            s.recordWork(work_start);
            work_start = s.usageNow();
            if (s.counts) |ct| try ct.add(s.gpa, next);
            on_token(ctx, next) catch |e| {
                if (e == error.StopSequence) break :outer;
                return e;
            };
            produced += 1;
            s.tokens_generated += 1;
            toks[n] = next;
            n += 1;
            if (!c.batch) break;
        }
        // the last tokens produced are not fed, as in plain decoding
        if (produced >= budget or c.finished()) break;
        logits = try feeder.feed(toks[0..n]);
        try s.history.appendSlice(s.gpa, toks[0..n]);
    }
    return produced;
}

/// Feeds a run of tokens and returns the logits after its last.
const Feeder = struct {
    s: *Session,
    alloc: std.mem.Allocator,
    rows: []f32 = &.{},
    streams: []f32 = &.{},

    fn deinit(f: *Feeder) void {
        f.alloc.free(f.rows);
        f.alloc.free(f.streams);
    }

    fn feed(f: *Feeder, toks: []const u32) ![]const f32 {
        const s = f.s;
        const m = s.model;
        const d = if (s.specOptions()) |o| o.drafter else null;
        const accept = if (d) |x| x.accept else null;
        if (toks.len > 1) {
            if (s.st.dev) |dev| {
                if (verify_dev.ready(m, &s.st, dev, toks.len)) {
                    const V = m.cfg.vocab_size;
                    const W = s.st.streams.len;
                    if (f.rows.len < toks.len * V) f.rows = try f.alloc.realloc(f.rows, max_run * V);
                    if (accept != null and f.streams.len < toks.len * W) f.streams = try f.alloc.realloc(f.streams, max_run * W);
                    const streams = if (accept != null) f.streams[0 .. toks.len * W] else null;
                    try verify_dev.run(m, &s.st, dev, toks, &.{toks.len}, f.rows[0 .. toks.len * V], streams);
                    if (accept) |a| a(d.?.ctx, toks, streams.?);
                    const last = f.rows[(toks.len - 1) * V ..][0..V];
                    if (s.output) |o| {
                        for (o.ids, o.logits) |id, *x| x.* = last[id];
                        return o.logits;
                    }
                    return last;
                }
            } else {
                const sink: ?prefill.Sink = if (accept) |a| .{ .ctx = d.?.ctx, .f = a } else null;
                // a chunk hook writes stream keep-alives: not mid-reply
                const hook = s.st.chunk_hook;
                s.st.chunk_hook = null;
                defer s.st.chunk_hook = hook;
                return (try m.prefillFed(&s.st, toks, true, s.output, sink)).?;
            }
        }
        var out: []const f32 = &.{};
        for (toks, 0..) |t, i| {
            if (s.st.dev) |dev| {
                if (dev.ad) |a| if (a.pos != s.st.pos) try a.sync(&s.st); // after a round
                dev.want_streams = accept != null;
            }
            defer if (s.st.dev) |dev| {
                dev.want_streams = false;
            };
            s.st.decode_profile = s.decode_profile;
            const r = try m.stepWithOutput(&s.st, t, i + 1 == toks.len, s.output);
            if (r) |x| out = x;
            if (accept) |a| a(d.?.ctx, &.{t}, s.st.streams);
        }
        return out;
    }
};
