//! `zn compile`: the experts file in one resumable command (compile_steps.zig runs it):
//! calibration text, held-out error tables (GPTQ + rotation), optional KL sensitivities,
//! a mixed-precision plan under the budget, the final file, KL against BF16 (prose and
//! code) for it and for the current file, a JSON report beside it, and experts.q4x
//! pointed at it only under the pooled switch rule (compile_report.better; the old
//! file is kept).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const steps = @import("compile_steps.zig");
const setup = @import("setup.zig");
const setup_steps = @import("setup_steps.zig");
const config = @import("../config.zig");
pub const report = @import("compile_report.zig");

const usage =
    \\usage: zn compile [--model DIR] [--experts FILE] [--work DIR] [--budget-gib X (15)]
    \\                  [--tokens N (131072)] [--text FILE[:W]]... [--gen-tokens N] [--seeds FILE]
    \\                  [--kl-text FILE] [--kl-code-text FILE] [--sens] [--refine] [--scale-tune] [--gptaq] [--balance M]
    \\                  [--no-switch] [--status FILE] [--dry-run]
    \\  Builds a mixed-precision GPTQ experts file under the budget, resumably (finished
    \\  steps are skipped; changed inputs redo what depends on them). Without --text it
    \\  calibrates on calib/mix (tools/calib, fetched on demand; --tokens default 131072)
    \\  plus --gen-tokens of self-generated chat (default 4096 when the seeds file
    \\  exists), falling back to the built-in text when the mix is absent. Then KL
    \\  against BF16 on --kl-text (default tools/gate/prose.txt) and --kl-code-text
    \\  (default tools/gate/code.txt) for the new and the current file; experts.q4x is
    \\  pointed at the new one only if the pooled mean KL improves by more than 0.002
    \\  and neither set regresses by more than 0.005 (code KL missing: prose-only rule)
    \\  (--no-switch: never), the old file kept.
    \\  --sens adds a base file and per-layer KL sensitivities for the plan (~25 min more).
    \\  Progress as JSON lines in --status (default WORK/status.jsonl); report FILE.json.
    \\
;

pub const Options = struct {
    model: []const u8,
    experts: []const u8,
    work: []const u8,
    budget: []const u8 = "15",
    tokens: []const u8 = setup_steps.calib_tokens,
    texts: []const []const u8 = &.{},
    gen_tokens: usize = 4096,
    seeds: []const u8 = "calib/seeds.jsonl",
    kl_text: []const u8 = "tools/gate/prose.txt",
    kl_code_text: []const u8 = "tools/gate/code.txt",
    sens: bool = false,
    refine: bool = false,
    scale_tune: bool = false,
    gptaq: bool = false,
    balance: []const u8 = "1",
    switch_: bool = true,
};

/// Paths the steps share.
pub const Paths = struct {
    errors: []const u8,
    base: []const u8,
    ref: []const u8,
    sens: []const u8,
    plan: []const u8,
    final: []const u8,
    kl_new: []const u8,
    kl_cur: []const u8,
    ref_code: []const u8,
    kl_new_code: []const u8,
    kl_cur_code: []const u8,
    calib: []const u8,
    gen: []const u8,

    pub fn init(a: std.mem.Allocator, o: Options) !Paths {
        const w = o.work;
        // the final name follows what decides its content, so a new build never
        // overwrites the file experts.q4x may point at
        var h = std.hash.Wyhash.init(7);
        for ([_][]const u8{ o.budget, o.tokens, o.balance, if (o.refine) "r" else "", if (o.scale_tune) "s" else "", if (o.gptaq) "g" else "", if (o.sens) "k" else "" }) |s| {
            h.update(s);
            h.update("\x00");
        }
        for (o.texts) |t| h.update(t);
        const dir = std.fs.path.dirname(o.experts) orelse ".";
        return .{
            .errors = try std.fmt.allocPrint(a, "{s}/errors.json", .{w}),
            .base = try std.fmt.allocPrint(a, "{s}/base.q4x", .{w}),
            .ref = try std.fmt.allocPrint(a, "{s}/ref.logits", .{w}),
            .sens = try std.fmt.allocPrint(a, "{s}/sens.json", .{w}),
            .plan = try std.fmt.allocPrint(a, "{s}/plan.json", .{w}),
            .final = try std.fmt.allocPrint(a, "{s}/experts-{x:0>8}.q4x", .{ dir, @as(u32, @truncate(h.final())) }),
            .kl_new = try std.fmt.allocPrint(a, "{s}/kl-new.json", .{w}),
            .kl_cur = try std.fmt.allocPrint(a, "{s}/kl-current.json", .{w}),
            .ref_code = try std.fmt.allocPrint(a, "{s}/ref-code.logits", .{w}),
            .kl_new_code = try std.fmt.allocPrint(a, "{s}/kl-new-code.json", .{w}),
            .kl_cur_code = try std.fmt.allocPrint(a, "{s}/kl-current-code.json", .{w}),
            .calib = try std.fmt.allocPrint(a, "{s}/calib.txt", .{w}),
            .gen = try std.fmt.allocPrint(a, "{s}/calib-gen.txt", .{w}),
        };
    }
};

/// calib/mix file names when the mix is fetched (present in the repo at 40K tokens,
/// replaceable by a larger fetch); null when absent, so compile falls back to calib.txt.
pub fn mixTexts(io: std.Io, a: std.mem.Allocator) !?[]const []const u8 {
    return mixTextsIn(io, a, "calib/mix");
}

/// The mix under `dir` ([file:W] shares), null when any file is absent.
pub fn mixTextsIn(io: std.Io, a: std.mem.Allocator, dir: []const u8) !?[]const []const u8 {
    const cwd = std.Io.Dir.cwd();
    const names = [_][]const u8{ "prose.txt", "chat.txt", "code.txt", "math.txt", "tools.txt", "multi.txt" };
    var out: std.ArrayList([]const u8) = .empty;
    for (names, setup_steps.mix_weights) |n, w| {
        const p = try std.fmt.allocPrint(a, "{s}/{s}:{s}", .{ dir, n, w[w.len - 1 ..] });
        if (cwd.statFile(io, p[0 .. p.len - 2], .{}) catch null == null) return null;
        try out.append(a, p);
    }
    return out.items;
}

fn cat(a: std.mem.Allocator, parts: []const []const []const u8) ![]const []const u8 {
    var l: std.ArrayList([]const u8) = .empty;
    for (parts) |p| try l.appendSlice(a, p);
    return l.items;
}

/// The steps for these options. `gen`: generate calibration chat; `cur`: the current
/// experts file to compare with (resolved), if any.
pub fn plan(a: std.mem.Allocator, o: Options, p: Paths, gen: bool, kl: bool, kl_code: bool, cur: ?[]const u8) ![]const steps.Step {
    var l: std.ArrayList(steps.Step) = .empty;
    var texts: std.ArrayList([]const u8) = .empty;
    var text_files: std.ArrayList([]const u8) = .empty;
    if (o.texts.len > 0) {
        for (o.texts) |t| {
            try texts.appendSlice(a, &.{ "--text", t });
            try text_files.append(a, (@import("texts.zig").parse(t)).path);
        }
    } else if (try mixTexts(std.Io.Threaded.global_single_threaded.io(), a)) |mt| {
        for (mt) |t| {
            try texts.appendSlice(a, &.{ "--text", t });
            try text_files.append(a, (@import("texts.zig").parse(t)).path);
        }
    } else {
        try texts.appendSlice(a, &.{ "--text", p.calib });
        try text_files.append(a, p.calib);
        if (gen) {
            const n = try std.fmt.allocPrint(a, "{d}", .{o.gen_tokens});
            try l.append(a, .{ .name = "calib-gen", .argv = try a.dupe([]const u8, &.{ "calib-gen", "--model", o.model, "--out", p.gen, "--tokens", n, "--seeds", o.seeds }), .inputs = try a.dupe([]const u8, &.{o.seeds}), .outputs = try a.dupe([]const u8, &.{p.gen}), .minutes = @as(f64, @floatFromInt(o.gen_tokens)) / 1500 });
            try texts.appendSlice(a, &.{ "--text", p.gen });
            try text_files.append(a, p.gen);
        }
    }
    var q: std.ArrayList([]const u8) = .empty;
    try q.appendSlice(a, &.{ "quant", "--gptq", "--bitplane", "--rotate", "--stream", try std.fmt.allocPrint(a, "{s}/stream", .{o.work}), "--model", o.model, "--tokens", o.tokens });
    try q.appendSlice(a, texts.items);
    if (o.refine) try q.append(a, "--refine");
    if (o.scale_tune) try q.append(a, "--scale-tune");
    if (o.gptaq) try q.append(a, "--gptaq");
    if (!std.mem.eql(u8, o.balance, "1")) try q.appendSlice(a, &.{ "--balance", o.balance });
    const extra: f64 = (if (o.refine) @as(f64, 9) else 0) + (if (o.gptaq) @as(f64, 2) else 0) + (if (o.scale_tune) @as(f64, 2) else 0);
    const walk_x = std.fmt.parseFloat(f64, o.balance) catch 1;
    if (o.sens) {
        try l.append(a, .{ .name = "base", .argv = try cat(a, &.{ q.items, &.{ "--errors", p.errors, "--out", p.base } }), .inputs = text_files.items, .outputs = try a.dupe([]const u8, &.{ p.errors, p.base }), .minutes = 3 * walk_x + 4 + extra });
    } else {
        try l.append(a, .{ .name = "errors", .argv = try cat(a, &.{ q.items, &.{ "--errors", p.errors } }), .inputs = text_files.items, .outputs = try a.dupe([]const u8, &.{p.errors}), .minutes = 3 * walk_x + 1 });
    }
    if (kl) try l.append(a, .{ .name = "reference", .argv = try a.dupe([]const u8, &.{ "kld", "--model", o.model, "--text", o.kl_text, "--save", p.ref, "--tokens", "512" }), .inputs = try a.dupe([]const u8, &.{o.kl_text}), .outputs = try a.dupe([]const u8, &.{p.ref}), .minutes = 4 });
    if (kl_code) try l.append(a, .{ .name = "reference-code", .argv = try a.dupe([]const u8, &.{ "kld", "--model", o.model, "--text", o.kl_code_text, "--save", p.ref_code, "--tokens", "512" }), .inputs = try a.dupe([]const u8, &.{o.kl_code_text}), .outputs = try a.dupe([]const u8, &.{p.ref_code}), .minutes = 4 });
    var al: std.ArrayList([]const u8) = .empty;
    try al.appendSlice(a, &.{ "alloc", "--errors", p.errors, "--budget-gib", o.budget, "--out", p.plan });
    if (o.sens) {
        try l.append(a, .{ .name = "sensitivity", .argv = try a.dupe([]const u8, &.{ "kld", "--model", o.model, "--experts", p.base, "--ref", p.ref, "--xsens", p.sens }), .inputs = try a.dupe([]const u8, &.{ p.base, p.ref }), .outputs = try a.dupe([]const u8, &.{p.sens}), .minutes = 25 });
        try al.appendSlice(a, &.{ "--sens", p.sens });
    }
    try l.append(a, .{ .name = "plan", .argv = al.items, .inputs = if (o.sens) try a.dupe([]const u8, &.{ p.errors, p.sens }) else try a.dupe([]const u8, &.{p.errors}), .outputs = try a.dupe([]const u8, &.{p.plan}), .minutes = 0.1 });
    try l.append(a, .{ .name = "final", .argv = try cat(a, &.{ q.items, &.{ "--alloc", p.plan, "--out", p.final } }), .inputs = try cat(a, &.{ text_files.items, &.{p.plan} }), .outputs = try a.dupe([]const u8, &.{p.final}), .minutes = 3 * walk_x + 4 + extra });
    if (!kl) return l.items;
    try l.append(a, .{ .name = "kl-new", .argv = try a.dupe([]const u8, &.{ "kld", "--model", o.model, "--experts", p.final, "--ref", p.ref, "--json", p.kl_new }), .inputs = try a.dupe([]const u8, &.{ p.final, p.ref }), .outputs = try a.dupe([]const u8, &.{p.kl_new}), .minutes = 1.5 });
    if (cur) |c| try l.append(a, .{ .name = "kl-current", .argv = try a.dupe([]const u8, &.{ "kld", "--model", o.model, "--experts", c, "--ref", p.ref, "--json", p.kl_cur }), .inputs = try a.dupe([]const u8, &.{ c, p.ref }), .outputs = try a.dupe([]const u8, &.{p.kl_cur}), .minutes = 1.5, .optional = true });
    if (kl_code) {
        try l.append(a, .{ .name = "kl-new-code", .argv = try a.dupe([]const u8, &.{ "kld", "--model", o.model, "--experts", p.final, "--ref", p.ref_code, "--json", p.kl_new_code }), .inputs = try a.dupe([]const u8, &.{ p.final, p.ref_code }), .outputs = try a.dupe([]const u8, &.{p.kl_new_code}), .minutes = 1.5 });
        if (cur) |c| try l.append(a, .{ .name = "kl-current-code", .argv = try a.dupe([]const u8, &.{ "kld", "--model", o.model, "--experts", c, "--ref", p.ref_code, "--json", p.kl_cur_code }), .inputs = try a.dupe([]const u8, &.{ c, p.ref_code }), .outputs = try a.dupe([]const u8, &.{p.kl_cur_code}), .minutes = 1.5, .optional = true });
    }
    return l.items;
}

fn exists(io: std.Io, path: []const u8) bool {
    _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return true;
}

fn runZn(ctx: *anyopaque, argv: []const []const u8) bool {
    const c: *struct { io: std.Io, a: std.mem.Allocator, out: *std.Io.Writer } = @ptrCast(@alignCast(ctx));
    return setup.runSelf(c.io, c.a, argv, c.out);
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    _ = gpa;
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const data = try std.fmt.allocPrint(arena, "{s}/{s}", .{ home, config.dataDirName(io, home) });
    var o: Options = .{ .model = try std.fmt.allocPrint(arena, "{s}/models/raw", .{data}), .experts = try std.fmt.allocPrint(arena, "{s}/models/experts.q4x", .{data}), .work = try std.fmt.allocPrint(arena, "{s}/compile", .{data}) };
    var status_path: ?[]const u8 = null;
    var dry = false;
    var gen_set = false;
    var texts: std.ArrayList([]const u8) = .empty;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const flags = [_]struct { []const u8, *bool }{ .{ "--sens", &o.sens }, .{ "--refine", &o.refine }, .{ "--scale-tune", &o.scale_tune }, .{ "--gptaq", &o.gptaq }, .{ "--dry-run", &dry } };
        const is_flag = for (flags) |f| {
            if (std.mem.eql(u8, a, f[0])) {
                f[1].* = true;
                break true;
            }
        } else false;
        if (is_flag) continue;
        if (std.mem.eql(u8, a, "--no-switch")) {
            o.switch_ = false;
            continue;
        }
        if (i + 1 >= args.len) return badFlag(out, a);
        const v = args[i + 1];
        i += 1;
        if (std.mem.eql(u8, a, "--model")) o.model = v else if (std.mem.eql(u8, a, "--experts")) o.experts = v else if (std.mem.eql(u8, a, "--work")) o.work = v else if (std.mem.eql(u8, a, "--budget-gib")) {
            _ = std.fmt.parseFloat(f64, v) catch return bad(out);
            o.budget = v;
        } else if (std.mem.eql(u8, a, "--tokens")) {
            _ = std.fmt.parseInt(usize, v, 10) catch return bad(out);
            o.tokens = v;
        } else if (std.mem.eql(u8, a, "--balance")) {
            _ = std.fmt.parseInt(usize, v, 10) catch return bad(out);
            o.balance = v;
        } else if (std.mem.eql(u8, a, "--gen-tokens")) {
            o.gen_tokens = std.fmt.parseInt(usize, v, 10) catch return bad(out);
            gen_set = true;
        } else if (std.mem.eql(u8, a, "--text")) try texts.append(arena, v) else if (std.mem.eql(u8, a, "--seeds")) o.seeds = v else if (std.mem.eql(u8, a, "--kl-text")) o.kl_text = v else if (std.mem.eql(u8, a, "--kl-code-text")) o.kl_code_text = v else if (std.mem.eql(u8, a, "--status")) status_path = v else return badFlag(out, a);
    }
    o.texts = texts.items;
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, o.work);
    const p0 = try Paths.init(arena, o);
    const mix = if (o.texts.len == 0) try mixTexts(io, arena) else null;
    if (o.texts.len == 0 and mix == null) try setup_steps.calibText(io, p0.calib);
    // calibration never sees the benchmark KL texts (docs/34)
    const held = try @import("../eval/kltext.zig").heldOut(io, arena);
    for (if (o.texts.len > 0) o.texts else if (mix) |mt| mt else &.{p0.calib}) |tf| {
        const body = cwd.readFileAlloc(io, std.mem.sliceTo(tf, ':'), arena, .limited(256 << 20)) catch continue;
        const n = try @import("../eval/kltext.zig").shared(arena, body, held);
        if (n > 0) {
            try out.print("zn compile: calibration text {s} shares {d} 13-grams with ~/.zinc/evals/kl: pick another text\n", .{ tf, n });
            return 4;
        }
    }
    // the current file, if it loads with this checkpoint (else it is only moved aside)
    const cur: ?[]const u8 = if (setup_steps.expertsOk(io, arena, o.model, o.experts)) report.resolve(io, arena, o.experts) else null;
    // never rebuild the file experts.q4x points at: alternate with a second name
    var p = p0;
    if (cur) |c| if (report.sameFile(io, c, p.final)) {
        p.final = try std.fmt.allocPrint(arena, "{s}-b.q4x", .{p.final[0 .. p.final.len - 4]});
    };
    // generating with BF16 experts (no experts file yet) would take hours;
    // by default only with the built-in text (the mix already carries chat)
    const gen = o.texts.len == 0 and mix == null and o.gen_tokens > 0 and exists(io, o.seeds) and cur != null;
    if (o.texts.len == 0 and o.gen_tokens > 0 and !gen and gen_set) try out.print("zn compile: no seeds file or no experts file to generate with: calibrating on the built-in text only\n", .{});

    const kl = exists(io, o.kl_text);
    if (!kl) try out.print("zn compile: no KL text '{s}' (--kl-text FILE: any text not used for calibration): no KL check{s}\n", .{ o.kl_text, if (cur != null) ", so the current file stays" else "" });
    const kl_code = kl and exists(io, o.kl_code_text);
    if (kl and !kl_code) try out.print("zn compile: no code KL text '{s}' (--kl-code-text FILE): the switch rule falls back to prose KL only\n", .{o.kl_code_text});
    const list = try plan(arena, o, p, gen, kl, kl_code, cur);
    if (dry) {
        for (list, 1..) |s, n| {
            try out.print("[{d}/{d}] {s} (~{d:.1} min{s}): zn", .{ n, list.len, s.name, s.minutes, if (steps.done(io, arena, o.work, s)) ", done" else "" });
            for (s.argv) |x| try out.print(" {s}", .{x});
            try out.writeAll("\n");
        }
        try out.flush();
        return 0;
    }
    const sp = status_path orelse try std.fmt.allocPrint(arena, "{s}/status.jsonl", .{o.work});
    const sf = try cwd.createFile(io, sp, .{ .truncate = true });
    defer sf.close(io);
    var st: steps.Status = .{ .io = io, .out = out, .file = sf, .t0 = std.Io.Timestamp.now(io, .awake) };
    var ctx: struct { io: std.Io, a: std.mem.Allocator, out: *std.Io.Writer } = .{ .io = io, .a = arena, .out = out };
    if (!try steps.runAll(io, arena, o.work, list, .{ .ctx = &ctx, .run = runZn }, &st)) {
        try out.writeAll("zn compile: a step failed; run the same command again to resume\n");
        return fail(out);
    }
    const r = try report.finish(io, arena, o, p, cur, kl, st.elapsed());
    st.event("report", list.len, list.len, r.verdict, 0, r.note);
    try out.print("report: {s}.json\n", .{p.final});
    try out.flush();
    return 0;
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "compile", flag, usage);
}

fn fail(out: *std.Io.Writer) !u8 {
    try out.flush();
    return 4;
}

test {
    _ = steps;
}
