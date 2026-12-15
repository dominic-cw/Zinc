//! zn gate: KL against saved BF16 references over several sets, judged by docs/04's gates.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const kld = @import("kld.zig");
const config = @import("../config.zig");
pub const check = @import("gate_check.zig");
pub const report = @import("gate_report.zig");

const usage =
    \\usage: zn gate --model DIR|PACKAGE [--experts FILE|none] --refs DIR [--json OUT]
    \\                [--thresholds FILE] [--threads N] [--gpu auto|off|N] [--long] [--prefill N]
    \\  Compares the model with each REFS/<set>.logits (from zn kld --save) and judges
    \\  KL, top-1 and top-5 against the thresholds (docs/04's gates by default).
    \\  --long: like the flag says, long references (0-16K positions): wanted sets default to
    \\  longprose/longneedle and every set is also judged per position bucket (0-1k, 1-4k,
    \\  4-16k, 16k+) so loss that grows with context fails visibly. --long also reports
    \\  buckets on short sets when combined with --thresholds naming them.
    \\  A reference whose own perplexity on its text exceeds 100 (max_ref_ppl) is refused:
    \\  it is stale or was not saved from the BF16 model over that text. Regenerate (docs/04).
    \\  Exit 0: passed (targets may be missed), 3: a hard fail, 1: usage, 4: cannot run (incl. a refused reference).
    \\  --route-bias EPS: ZINC_ROUTE_BIAS for this run (compare eps against the gates).
    \\  --prefill N: the first N tokens go in as a prompt (the GPU-resident prefill, as serving
    \\  runs it: st.trunk is set), the rest are scored step by step from the last of them.
    \\
;

pub const long_sets = [_][]const u8{ "longprose", "longneedle" };

fn textName(set: []const u8) []const u8 {
    if (std.mem.eql(u8, set, "longprose")) return "long";
    if (std.mem.eql(u8, set, "longneedle")) return "longneedle";
    return set;
}

/// Compare the model with each reference, from a fresh state each. Caller frees the results.
pub fn measure(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, fp: u64, refs: []const []const u8, progress: ?kld.Progress) ![]kld.Result {
    const rs = try gpa.alloc(kld.Result, refs.len);
    var n: usize = 0;
    errdefer {
        for (rs[0..n]) |*r| r.deinit(gpa);
        gpa.free(rs);
    }
    for (refs) |ref| {
        st.reset(model);
        // the device keeps its own GDN state and KV mirror: send the fresh state over
        if (st.dev) |d| try d.push(st);
        rs[n] = try kld.compare(gpa, model, st, ref, fp, progress);
        n += 1;
        if (progress) |p| try p.out.writeAll("\n");
    }
    return rs;
}

pub fn freeResults(gpa: std.mem.Allocator, rs: []kld.Result) void {
    for (rs) |*r| r.deinit(gpa);
    gpa.free(rs);
}

/// The PLE rows' codec: a table's or ZINC_PLE_CODEC's, else bf16.
pub fn pleCodec(model: *const engine.Model) []const u8 {
    for (model.layers) |*l| if (l.ple) |p| {
        if (p.tables.len > 0) return @tagName(p.tables[0].codec);
        if (p.recode) |c| return @tagName(c);
    };
    return "bf16";
}

/// The trunk weights in VRAM: bf16, int8, or tiered (hyper and GDN bf16 beside int8
/// elsewhere; picks by free VRAM; changes KL). Only matrices resident on the GPU count:
/// what upload left on the CPU is Meta.trunk_cpu_bytes.
pub fn gpuWeights(model: *const engine.Model, gpu: ?*engine.Gpu) []const u8 {
    const g = gpu orelse return "n/a (cpu)";
    var list: std.ArrayList(@import("../engine/mat.zig").Mat) = .empty;
    defer list.deinit(g.gpa);
    engine.offload.collect(g.gpa, &list, model, false) catch {
        for (g.regions.items) |r| if (r.q8) return "int8";
        return "bf16";
    };
    var saw_q8 = false;
    var other_q8 = false;
    var hg_bf16 = false;
    for (list.items) |m| {
        const q8 = g.residentQ8(m) orelse continue;
        const c = engine.gpu_prec.classOf(model, m);
        const hg = if (c) |cl| engine.gpu_prec.inList("hyper,gdn", cl) else false;
        if (q8) {
            saw_q8 = true;
            if (!hg and c != .router) other_q8 = true;
        } else if (hg) {
            hg_bf16 = true;
        }
    }
    if (!saw_q8) return "bf16";
    if (other_q8 and hg_bf16) return "tiered";
    return "int8";
}

/// --prefill N > 0 scores after the GPU prefill path, as serving does: st.trunk is set
/// (kld.zig does the same). Without it the prefill runs on the host.
pub fn setTrunkForPrefill(st: *engine.State, dev: ?*engine.devstep.Dev, prefill: usize) void {
    if (prefill > 0) st.trunk = dev;
}

/// Size, header and samples across the file: cheap, and changes with any rebuild.
pub fn expertsFingerprint(bytes: []const u8) u64 {
    var h = std.hash.Fnv1a_64.init();
    h.update(std.mem.asBytes(&@as(u64, bytes.len)));
    h.update(bytes[0..@min(bytes.len, 4096)]);
    if (bytes.len >= 64) for (0..16) |i| h.update(bytes[(bytes.len - 64) / 15 * i ..][0..64]);
    return h.final();
}

fn commit(io: std.Io, arena: std.mem.Allocator) []const u8 {
    if (libc.getenv("ZINC_COMMIT")) |v| return std.mem.span(v);
    const r = std.process.run(arena, io, .{ .argv = &.{ "git", "describe", "--always", "--dirty", "--abbrev=40" } }) catch return "unknown";
    const s = std.mem.trim(u8, r.stdout, " \n");
    return if (r.term == .exited and r.term.exited == 0 and s.len > 0) s else "unknown";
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
    var o: struct { model: ?[]const u8 = null, experts: ?[]const u8 = null, refs: ?[]const u8 = null, json: ?[]const u8 = null, th: ?[]const u8 = null, gpu: []const u8 = "auto", route_bias: ?f32 = null, long: bool = false, prefill: usize = 0 } = .{};
    // --long is a bare flag among pairs: pull it out first
    var filtered: std.ArrayList([]const u8) = .empty;
    defer filtered.deinit(gpa);
    for (args) |a| {
        if (std.mem.eql(u8, a, "--long")) o.long = true else try filtered.append(gpa, a);
    }
    const fargs = filtered.items;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    var gpu_spec: gpu_opt.Spec = .{};
    var i: usize = 0;
    while (i + 1 < fargs.len) : (i += 2) {
        const a = fargs[i];
        const v = fargs[i + 1];
        if (std.mem.eql(u8, a, "--model")) o.model = v else if (std.mem.eql(u8, a, "--experts")) o.experts = v else if (std.mem.eql(u8, a, "--refs")) o.refs = v else if (std.mem.eql(u8, a, "--json")) o.json = v else if (std.mem.eql(u8, a, "--thresholds")) o.th = v else if (std.mem.eql(u8, a, "--threads")) {
            threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return bad(out));
        } else if (std.mem.eql(u8, a, "--gpu")) {
            gpu_spec = gpu_opt.Spec.parse(v) orelse return bad(out);
            o.gpu = v;
        } else if (std.mem.eql(u8, a, "--route-bias")) {
            o.route_bias = engine.moe_mod.clampRouteBias(std.fmt.parseFloat(f32, v) catch return bad(out));
        } else if (std.mem.eql(u8, a, "--prefill")) {
            o.prefill = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else return badFlag(out, a);
    }
    if (i != fargs.len or o.model == null or o.refs == null) return bad(out);
    const saved_prefill = kld.prefill_n;
    kld.prefill_n = o.prefill;
    defer kld.prefill_n = saved_prefill;

    const th: check.Thresholds = blk: {
        var t: check.Thresholds = if (o.th) |p| blk2: {
            const txt = std.Io.Dir.cwd().readFileAlloc(io, p, arena, .limited(1 << 20)) catch return failMsg(out, "cannot read '{s}'", p);
            break :blk2 check.parseThresholds(arena, txt) catch return failMsg(out, "'{s}' is not a thresholds file", p);
        } else .{};
        if (o.long and o.th == null) t.sets = &long_sets;
        break :blk t;
    };

    if (o.route_bias) |e| engine.moe_mod.route_bias_override = e;
    defer engine.moe_mod.route_bias_override = null;
    var ckpt: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, arena, o.model.?, &ckpt, out) catch return fail(out);
    defer ckpt.deinit();
    defer model.deinit();
    const fp = engine.xfile.fingerprint(&model);
    // like kld: name the experts (or "none") unless a package brings its own
    if (o.experts == null and !load.isPackage(&ckpt)) return bad(out);
    const xb = load.useExperts(io, arena, &ckpt, &model, o.experts, out) catch return fail(out);

    // the sets: REFS/*.logits, by name
    var names: std.ArrayList([]const u8) = .empty;
    {
        var d = std.Io.Dir.cwd().openDir(io, o.refs.?, .{ .iterate = true }) catch return failMsg(out, "cannot open '{s}'", o.refs.?);
        defer d.close(io);
        var it = d.iterate();
        while (try it.next(io)) |e| {
            if (e.kind == .file and std.mem.endsWith(u8, e.name, ".logits")) try names.append(arena, try arena.dupe(u8, e.name[0 .. e.name.len - 7]));
        }
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    const paths = try arena.alloc([]const u8, names.items.len);
    const refs = try arena.alloc([]const u8, names.items.len);
    for (names.items, paths, refs) |n, *p, *r| {
        p.* = try std.fmt.allocPrint(arena, "{s}/{s}.logits", .{ o.refs.?, n });
        r.* = ckpt.mapFile(io, p.*) catch return failMsg(out, "cannot open '{s}'", p.*);
        if (kld.refIds(r.*, model.cfg.vocab_size, fp) == null) return failMsg(out, "'{s}' is not reference logits for this model", p.*);
    }

    // Refuse absurd references from the mapped files, before the model run.
    for (names.items, paths, refs) |n, p, r| {
        const rp = kld.refPplOf(r, model.cfg.vocab_size, fp) orelse return failMsg(out, "'{s}' is not reference logits for this model", p);
        if (rp > th.max_ref_ppl or !std.math.isFinite(rp)) {
            try out.print("zn gate: '{s}' (set '{s}') refused: the reference's own perplexity on its text is {d:.1} (limit {d:.0}) -- stale or wrong reference; regenerate with `zn kld --save` on the raw BF16 model over tools/gate/{s}.txt (see docs/04)\n", .{ p, n, rp, th.max_ref_ppl, textName(n) });
            try out.flush();
            return fail(out);
        }
    }

    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();
    st.pool = pool;
    st.prefetch = true;
    const gpu = gpu_opt.setup(gpa, &model, gpu_spec, out) catch return fail(out);
    defer if (gpu) |g| g.deinit();
    const trunk_cpu_bytes = gpu_opt.pending.missing;
    st.gpu = gpu;
    const dev = gpu_opt.devstep(gpa, gpu, &model, out);
    defer if (dev) |d| d.deinit();
    st.dev = dev;
    setTrunkForPrefill(&st, dev, o.prefill);

    const rs = try measure(gpa, &model, &st, fp, refs, .{ .io = io, .out = out });
    defer freeResults(gpa, rs);
    for (rs, names.items, paths) |r, n, p| {
        const rp = r.refPpl();
        if (rp > th.max_ref_ppl or !std.math.isFinite(rp)) {
            try out.print("zn gate: '{s}' (set '{s}') refused: the reference's own perplexity on its text is {d:.1} (limit {d:.0}) -- stale or wrong reference; regenerate with `zn kld --save` on the raw BF16 model over tools/gate/{s}.txt (see docs/04)\n", .{ p, n, rp, th.max_ref_ppl, textName(n) });
            try out.flush();
            return 4;
        }
    }
    const rep = try check.build(arena, gpa, names.items, paths, rs, &th);
    const meta: report.Meta = .{
        .commit = commit(io, arena),
        .model = o.model.?,
        .model_fingerprint = fp,
        .experts = o.experts orelse "the package's",
        .experts_fingerprint = if (xb) |b| expertsFingerprint(b) else null,
        .kv = @tagName(st.kv_codec),
        .ple = pleCodec(&model),
        .act8 = if (gpu) |g| (if (g.act8) "on" else "off") else "n/a (cpu)",
        .gpu_weights = gpuWeights(&model, gpu),
        .prefill = o.prefill,
        .trunk_cpu_bytes = trunk_cpu_bytes,
        .gpu = if (gpu != null) o.gpu else "off",
        .threads = threads,
        .route_bias = engine.moe_mod.routeBiasEps(),
        .thresholds_file = o.th orelse "built-in",
    };
    try report.writeText(out, &meta, &rep);
    if (o.json) |p| {
        const f = std.Io.Dir.cwd().createFile(io, p, .{ .truncate = true }) catch return failMsg(out, "cannot write '{s}'", p);
        defer f.close(io);
        var buf: [4096]u8 = undefined;
        var fw: std.Io.File.Writer = .init(f, io, &buf);
        try report.writeJson(arena, &fw.interface, &meta, &th, &rep);
        try fw.interface.flush();
        try out.print("report: {s}\n", .{p});
    }
    try out.flush();
    return if (rep.verdict == .fail) @backingInt(config.ExitCode.gate_failed) else 0;
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "gate", flag, usage);
}

fn fail(out: *std.Io.Writer) !u8 {
    try out.flush();
    return 4;
}

fn failMsg(out: *std.Io.Writer, comptime f: []const u8, arg: []const u8) !u8 {
    try out.print("zn gate: " ++ f ++ "\n", .{arg});
    return fail(out);
}

test {
    _ = check;
    _ = @import("gate_test.zig");
}
