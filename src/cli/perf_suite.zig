//! The measurements of `zn bench model`: prompts, repeated runs, KL, the summary.
const std = @import("std");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const load = @import("load.zig");
const kld = @import("kld.zig");
const gate = @import("gate.zig");
const env = @import("perf_env.zig");
const hist = @import("perf_hist.zig");

/// Frozen prompts (never the KL, gate or calibration texts): a raw continuation and
/// ~50 KB of docs and source, cut to exactly --long tokens.
const short_text = @embedFile("perf_short.txt");
const long_text = @embedFile("perf_long.txt");

pub const Ids = struct { short: []const u32, long: []const u32 };

/// The model's tokenizer, or (dry) bytes as token ids.
pub fn prompts(io: std.Io, a: std.mem.Allocator, model: *const engine.Model, dir: []const u8, ckpt: *const engine.Checkpoint, dry: bool, long: usize) !Ids {
    var ids: Ids = undefined;
    if (dry) {
        const v: u32 = @intCast(model.cfg.vocab_size);
        ids = .{ .short = try bytes(a, short_text, v), .long = try bytes(a, long_text, v) };
    } else {
        const tj = load.modelFile(io, a, dir, ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return error.NoTokenizer;
        var tok = try bpe.Tokenizer.loadHuggingFaceJson(a, tj);
        ids = .{ .short = try tok.encode(a, short_text), .long = try tok.encode(a, long_text) };
    }
    if (ids.long.len < long) return error.LongPromptTooShort;
    ids.long = ids.long[0..long];
    return ids;
}

fn bytes(a: std.mem.Allocator, text: []const u8, vocab: u32) ![]u32 {
    const ids = try a.alloc(u32, text.len);
    for (ids, text) |*d, c| d.* = c % vocab;
    return ids;
}

const Rep = struct { prefill: f64, decode: f64 };

pub const Suite = struct {
    session: *engine.Session,
    arena: std.mem.Allocator,
    decode: usize,
    spec: ?engine.spec.Options,
    lookup: *?engine.spec.Lookup,
    out: *std.Io.Writer,
    problems: std.ArrayList([]const u8) = .empty,

    /// Speculation on or off; the lookup drafter moves between the session and `lookup`.
    fn speculate(s: *Suite, on: bool) void {
        s.session.speculative = if (on) s.spec else null;
        if (on and s.lookup.* != null) {
            s.session.lookup = s.lookup.*;
            s.lookup.* = null;
        } else if (!on) if (s.session.lookup) |l| {
            s.lookup.* = l;
            s.session.lookup = null;
        };
    }

    fn hasSpec(s: *const Suite) bool {
        return s.spec != null or s.lookup.* != null;
    }

    /// One generation from scratch: prefill tok/s and decode tok/s (first token to last).
    fn once(s: *Suite, ids: []const u32, n: usize) !Rep {
        var u: engine.Session.GenerationUsage = .{};
        s.session.generation_usage = &u;
        defer s.session.generation_usage = null;
        s.session.spec_stats = .{};
        const Nop = struct {
            fn on(_: *u8, _: u32) anyerror!void {}
        };
        var nop_ctx: u8 = 0; // a pointer context: the batching runner type-erases it
        // cold: each repeat measures a true prefill, never an exact-retry reuse of
        // the previous repeat's prompt (Session reuses an identical prompt whole)
        s.session.forget();
        s.session.reused_tokens = 0;
        const got = try s.session.generateStream(s.arena, ids, n, null, .{}, &nop_ctx, Nop.on);
        if (s.session.reused_tokens != 0) try s.problems.append(s.arena, "a repeat reused the previous prefill");
        if (got < n) try s.problems.append(s.arena, try std.fmt.allocPrint(s.arena, "a run stopped at {d} of {d} tokens", .{ got, n }));
        const pre = @as(f64, @floatFromInt(u.prompt_ns)) / 1e9;
        const dec = @as(f64, @floatFromInt(u.decodeNs())) / 1e9;
        return .{
            .prefill = @as(f64, @floatFromInt(ids.len)) / @max(pre, 1e-9),
            .decode = @as(f64, @floatFromInt(u.tokens -| 1)) / @max(dec, 1e-9),
        };
    }

    /// A warm-up, then `repeats` x (short, long, speculative short); faults, swap and load
    /// are counted over these runs only.
    pub fn measure(s: *Suite, io: std.Io, r: *hist.Record, ids: Ids, repeats: usize) !void {
        const a = s.arena;
        s.speculate(false);
        _ = try s.once(ids.short, @min(8, s.decode));
        s.problems.clearRetainingCapacity();
        const c1 = env.Counters.now(io);
        const short = try a.alloc(f64, repeats);
        const long = try a.alloc(f64, repeats);
        const pre = try a.alloc(f64, repeats);
        const spec = try a.alloc(f64, repeats);
        var rounds: u64 = 0;
        var tokens: u64 = 0;
        var drafted: u64 = 0;
        var accepted: u64 = 0;
        for (0..repeats) |i| {
            short[i] = (try s.once(ids.short, s.decode)).decode;
            const l = try s.once(ids.long, s.decode);
            long[i] = l.decode;
            pre[i] = l.prefill;
            try s.out.print("repeat {d}/{d}: decode short {d:.2}, long {d:.2}, prefill {d:.1} tok/s", .{ i + 1, repeats, short[i], long[i], pre[i] });
            if (s.hasSpec()) {
                s.speculate(true);
                defer s.speculate(false);
                spec[i] = (try s.once(ids.short, s.decode)).decode;
                const st = s.session.spec_stats;
                rounds += st.rounds;
                tokens += st.tokens;
                drafted += st.drafted;
                accepted += st.accepted;
                try s.out.print(", speculative {d:.2}", .{spec[i]});
            }
            try s.out.writeAll("\n");
            try s.out.flush();
        }
        const c2 = env.Counters.now(io);
        r.majflt_run = c2.majflt -| c1.majflt;
        r.swap_pages_run = c2.swap_pages -| c1.swap_pages;
        r.swap_out_run = c2.swap_out -| c1.swap_out;
        r.anon_refaults_run = c2.anon_refault -| c1.anon_refault;
        r.load_end = env.load1(io);
        r.decode_short = try .of(a, short);
        r.decode_long = try .of(a, long);
        r.prefill_long = try .of(a, pre);
        if (s.hasSpec()) r.spec = .{
            .decode = try .of(a, spec),
            .tokens_per_round = ratio(tokens, rounds),
            .accepted = ratio(accepted, drafted),
        };
    }
};

fn ratio(x: u64, y: u64) f64 {
    return if (y == 0) 0 else @as(f64, @floatFromInt(x)) / @as(f64, @floatFromInt(y));
}

/// The model's own logits over `ids`, as `zn kld --save` writes them.
pub fn selfRef(a: std.mem.Allocator, gpa: std.mem.Allocator, model: *const engine.Model, ids: []const u32) ![]const u8 {
    var st = try engine.State.init(gpa, model);
    defer st.deinit();
    var w: std.Io.Writer.Allocating = .init(a);
    _ = try kld.saveBatched(model, &st, ids, engine.xfile.fingerprint(model), &w.writer, null, 8);
    return w.written();
}

/// `zn kld --ref` on a fresh state, as zn gate runs it.
pub fn kl(gpa: std.mem.Allocator, model: *const engine.Model, pool: *engine.Pool, gpu: ?*engine.Gpu, dev: ?*engine.devstep.Dev, ref: []const u8, out: *std.Io.Writer) !hist.Kl {
    try out.writeAll("KL vs the reference...\n");
    try out.flush();
    var st = try engine.State.init(gpa, model);
    defer st.deinit();
    st.pool = pool;
    st.prefetch = true;
    st.gpu = gpu;
    st.dev = dev;
    const rs = try gate.measure(gpa, model, &st, engine.xfile.fingerprint(model), &.{ref}, null);
    defer gate.freeResults(gpa, rs);
    const m = rs[0].summary();
    return .{ .positions = m.positions, .mean = m.kl_mean, .p99 = m.kl_p99, .top1 = m.top1, .ppl = m.ppl_got, .ppl_ref = m.ppl_ref };
}

const gib = 1024.0 * 1024.0 * 1024.0;

fn g(x: u64) f64 {
    return @as(f64, @floatFromInt(x)) / gib;
}

fn stat(out: *std.Io.Writer, name: []const u8, s: hist.Stat) !void {
    try out.print("  {s:<14} {d:>8.2} tok/s  (spread {d:.1}%:", .{ name, s.median, 100 * s.spread });
    for (s.runs) |x| try out.print(" {d:.2}", .{x});
    try out.writeAll(")\n");
}

pub fn summary(r: hist.Record, path: []const u8, out: *std.Io.Writer) !void {
    try out.print("\nzn bench model ({s}): commit {s}, {s}\n", .{ r.suite, r.commit, r.build });
    try out.print("machine: {s}, {s} ({d} threads), GPU {s}, governor {s}\n", .{ r.host, r.cpu, r.cpus, if (r.gpu.len > 0) r.gpu else "none", r.governor });
    try out.print("start: RAM {d:.1} of {d:.1} GiB available, swap used {d:.1} GiB, load {d:.1}", .{ g(r.ram_avail), g(r.ram_total), g(r.swap_used), r.load_start });
    if (r.vram_free) |v| try out.print(", VRAM free {d:.2} GiB", .{g(v)});
    if (r.vram_total) |t| if (r.vram_free != null) try out.print(" of {d:.2} GiB total ({d:.2} GiB held by other processes)", .{ g(t), g(r.vram_other) });
    try out.print("\nexperts: {s} {s}\nplan: {s}\n", .{ r.experts, r.experts_path, r.plan });
    if (r.vram_total != null) try out.print("placement achieved: trunk {d:.2} GiB fits={} mirror {d}K tokens, MTP {d:.2} GiB, expert cache {d:.2} GiB (at total: trunk {d:.2} GiB fits={} mirror {d}K, MTP {d:.2} GiB)\n", .{ g(r.placed_trunk_bytes), r.placed_trunk_fits, r.placed_mirror_cap / 1024, g(r.placed_mtp_bytes), g(r.placed_experts_bytes), g(r.full_trunk_bytes), r.full_trunk_fits, r.full_mirror_cap / 1024, g(r.full_mtp_bytes) });
    for (r.env) |e| try out.print("env: {s}\n", .{e});
    try out.print("suite: {d}-token short prompt, {d}-token long prompt, {d} tokens decoded, {d} repeats, {d} threads\n", .{ r.short_tokens, r.long_tokens, r.decode_tokens, r.repeats, r.threads });
    try stat(out, "decode short", r.decode_short);
    try stat(out, "decode long", r.decode_long);
    try stat(out, "prefill long", r.prefill_long);
    if (r.spec) |s| {
        try stat(out, "speculative", s.decode);
        try out.print("  {d:.2} tokens a round, {d:.1}% of drafts accepted\n", .{ s.tokens_per_round, 100 * s.accepted });
    }
    if (r.kl) |k| try out.print("  KL {d:.4} (p99 {d:.3}), top-1 {d:.1}%, ppl {d:.3} (reference {d:.3}), {d} positions\n", .{ k.mean, k.p99, 100 * k.top1, k.ppl, k.ppl_ref, k.positions });
    try out.print("while measuring: {d} major page faults ({d} while loading; file faults such as the PLE rows are by design), {d} anonymous refaults, {d} pages swapped out ({d} in and out), load {d:.1} -> {d:.1}\n", .{ r.majflt_run, r.majflt_load, r.anon_refaults_run, r.swap_out_run, r.swap_pages_run, r.load_start, r.load_end });
    try out.writeAll("biggest other processes:");
    for (r.top_rss, 0..) |p, i| try out.print("{s} {s} {d:.1} GiB", .{ if (i > 0) "," else "", p.name, @as(f64, @floatFromInt(p.rss_mib)) / 1024 });
    try out.writeAll("\n");
    if (r.valid) try out.writeAll("VALID\n") else {
        try out.writeAll("INVALID:");
        for (r.invalid) |w| try out.print(" {s};", .{w});
        try out.writeAll("\n");
    }
    try out.print("history: {s}\n", .{path});
}
