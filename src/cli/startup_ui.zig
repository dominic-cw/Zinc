//! The startup log of `zn serve` and `zn chat --local`: a writer that reads the "zn: ..."
//! lines the loaders print and shows a header, one aligned row per stage, warnings, and a
//! ready line. --verbose / ZINC_VERBOSE=1 passes every line through unchanged.
const std = @import("std");
const ui = @import("../sys/ui.zig");

const gib: f64 = 1 << 30;
const max_rows = 8;

pub const Row = struct { name: []const u8 = "", size_gib: f64 = 0, where: [160]u8 = undefined, where_len: usize = 0, secs: f64 = 0, warn: bool = false };

pub const Facts = struct {
    model: []const u8 = "",
    model_bytes: u64 = 0,
    gpu: []const u8 = "", // set from the weights line
    vram_gib: f64 = 0,
    cpu: []const u8 = "",
    ctx: usize = 0,
    sessions: usize = 0,
    mtp: bool = false,
    batched: bool = false,
    keep: ?u64 = null, // VRAM kept free for other programs, when set (vram_knobs)
    cache_max: ?u64 = null, // the experts' VRAM cap, when set
};

pub const Filter = struct {
    w: std.Io.Writer,
    down: *std.Io.Writer,
    style: ui.Style,
    verbose: bool,
    facts: Facts = .{},
    line: [2048]u8 = undefined,
    len: usize = 0,
    t0: u64,
    t_prev: u64,
    t_copy: u64 = 0,
    residency: [16]u8 = undefined,
    res_len: usize = 0,
    cached: bool = false,
    rows: [max_rows]Row = undefined,
    nrows: usize = 0,
    shown: bool = false,
    printed: bool = false, // a row went out (the ready line then wants a gap)
    gpu_buf: [96]u8 = undefined,
    vclock: u64 = 0,
    vstep: u64 = 0,

    /// `down` is stdout or stderr (`fd` says which: color is decided by it).
    pub fn init(f: *Filter, down: *std.Io.Writer, fd: c_int, buffer: []u8) void {
        const t = @import("../sys/os.zig").monoNs();
        f.* = .{
            .w = .{ .vtable = &.{ .drain = drain, .flush = flush }, .buffer = buffer },
            .down = down,
            .style = ui.Style.detect(fd),
            .verbose = ui.verbose(),
            .t0 = t,
            .t_prev = t,
        };
    }

    pub fn writer(f: *Filter) *std.Io.Writer {
        return &f.w;
    }

    /// The clock; a test sets vstep for a virtual one that moves by it on every read.
    fn clock(f: *Filter) u64 {
        if (f.vstep == 0) return @import("../sys/os.zig").monoNs();
        f.vclock += f.vstep;
        return f.vclock;
    }

    fn since(f: *Filter, t: u64) f64 {
        return @as(f64, @floatFromInt(f.clock() -| t)) / 1e9;
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const f: *Filter = @fieldParentPtr("w", w);
        f.feed(w.buffered());
        _ = w.consumeAll();
        var n: usize = 0;
        for (data, 0..) |d, i| {
            const times = if (i == data.len - 1) splat else 1;
            for (0..times) |_| f.feed(d);
            n += d.len * times;
        }
        return n;
    }

    fn flush(w: *std.Io.Writer) std.Io.Writer.Error!void {
        const f: *Filter = @fieldParentPtr("w", w);
        f.feed(w.buffered());
        _ = w.consumeAll();
        try f.down.flush();
    }

    fn feed(f: *Filter, bytes: []const u8) void {
        for (bytes) |b| {
            if (b == '\n') {
                f.handle(f.line[0..f.len]);
                f.len = 0;
            } else if (f.len < f.line.len) {
                f.line[f.len] = b;
                f.len += 1;
            }
        }
    }

    fn put(f: *Filter, comptime fmt: []const u8, args: anytype) void {
        f.down.print(fmt, args) catch {};
    }

    fn handle(f: *Filter, line: []const u8) void {
        defer f.down.flush() catch {};
        const loader = "zn: ";
        const serve = "zn serve: ";
        if (f.verbose or !(std.mem.startsWith(u8, line, loader) or std.mem.startsWith(u8, line, serve))) {
            f.put("{s}\n", .{line});
            return;
        }
        if (std.mem.startsWith(u8, line, serve)) return f.serveLine(line[serve.len..]);
        const body = line[loader.len..];
        const gpu_line = std.mem.indexOf(u8, body, " matrices, ") != null and std.mem.indexOf(u8, body, " in VRAM") != null;
        if (std.mem.startsWith(u8, body, "RSS vs plan")) return f.put("{s}\n", .{line}); // planned vs measured, always shown
        if (isWarning(body) and !gpu_line) return f.warn(body);
        f.stage(body);
    }

    fn isWarning(s: []const u8) bool {
        for ([_][]const u8{ "WARNING", "cannot", "failed", "unavailable", "not locked", "no GPU", "slow", "refused", "does not fit", "not a number", "fallback page", "stay file-mapped", "did not fit" }) |k|
            if (std.mem.indexOf(u8, s, k) != null) return true;
        return false;
    }

    fn warn(f: *Filter, body: []const u8) void {
        var text = body;
        if (std.mem.startsWith(u8, text, "WARNING: ")) text = text["WARNING: ".len..];
        var row: Row = .{ .warn = true };
        setWhere(&row, text);
        f.addRow(row);
        // a failure ends the run: show it (and what came before) now
        if (std.mem.indexOf(u8, text, "cannot") != null or std.mem.indexOf(u8, text, "failed") != null) f.header();
    }

    fn serveLine(f: *Filter, body: []const u8) void {
        if (std.mem.startsWith(u8, body, "listening on ")) {
            const rest = body["listening on ".len..];
            return f.ready(rest[0 .. std.mem.indexOf(u8, rest, " (") orelse rest.len]);
        }
        if (std.mem.startsWith(u8, body, "and on ")) {
            const rest = body["and on ".len..];
            f.put("{s: >16}also {s}\n", .{ "", rest });
            return;
        }
        if (isWarning(body)) return f.warn(body);
        const quiet = [_][]const u8{ "web UI: built in", "web UI from", "images", "the vision tower", "ASCII-only", " layers from " };
        for (quiet) |q| if (std.mem.indexOf(u8, body, q) != null) return;
        f.put("zn serve: {s}\n", .{body}); // saving, restarting, ...: as they were
    }

    fn stage(f: *Filter, body: []const u8) void {
        if (std.mem.startsWith(u8, body, "copying weights to GPU")) {
            f.t_copy = f.clock();
        } else if (std.mem.startsWith(u8, body, "plan:")) {
            // printed right after the GPU came up (or with none): the header can name it
            if (f.facts.gpu.len == 0) f.probeGpu();
            f.header();
        } else if (std.mem.startsWith(u8, body, "trunk read from the cache")) {
            f.cached = true;
        } else if (std.mem.startsWith(u8, body, "experts residency: ")) {
            const r = body["experts residency: ".len..];
            f.res_len = @min(r.len, f.residency.len);
            @memcpy(f.residency[0..f.res_len], r[0..f.res_len]);
        } else if (std.mem.startsWith(u8, body, "experts from ")) {
            const size = trailingGib(body) orelse return;
            var row: Row = .{ .name = "experts", .size_gib = size, .secs = f.since(f.t_prev) };
            const res = f.residency[0..f.res_len];
            const where: []const u8 = if (std.mem.eql(u8, res, "ram")) "RAM" else if (std.mem.eql(u8, res, "mapped")) "file-mapped" else if (std.mem.eql(u8, res, "locked")) "RAM, locked" else if (std.mem.eql(u8, res, "cgroup")) "RAM, cgroup floor" else "file";
            setWhere(&row, where);
            f.addRow(row);
        } else if (std.mem.indexOf(u8, body, " matrices, ") != null and std.mem.indexOf(u8, body, " in VRAM") != null) {
            const colon = std.mem.indexOf(u8, body, ": ") orelse return;
            if (f.facts.gpu.len == 0) f.setGpu(body[0..colon]);
            const size = std.fmt.parseFloat(f64, tokenBefore(body, " GiB in VRAM")) catch 0;
            var row: Row = .{ .name = "weights", .size_gib = size, .secs = f.since(if (f.t_copy != 0) f.t_copy else f.t_prev) };
            var tmp: [48]u8 = undefined;
            const where = std.fmt.bufPrint(&tmp, "VRAM{s}{s}", .{ if (std.mem.indexOf(u8, body, " as int8") != null) ", int8" else "", if (f.cached) ", cached" else "" }) catch "VRAM";
            setWhere(&row, where);
            f.addRow(row);
            if (std.mem.indexOf(u8, body, "did not fit")) |_| if (std.mem.lastIndexOf(u8, body, ", ")) |c| f.warn(body[c + 2 ..]);
            f.header(); // the GPU is known now
        }
        // anything else: --verbose only
    }

    fn setGpu(f: *Filter, name: []const u8) void {
        const n = @min(name.len, f.gpu_buf.len);
        @memcpy(f.gpu_buf[0..n], name[0..n]);
        f.facts.gpu = f.gpu_buf[0..n];
    }

    fn probeGpu(f: *Filter) void {
        const d = @import("../gpu/hal.zig").Backend.info() orelse return;
        f.setGpu(d.nameSlice());
        f.facts.vram_gib = @as(f64, @floatFromInt(d.vram_total)) / gib;
    }

    fn setWhere(row: *Row, s: []const u8) void {
        row.where_len = @min(s.len, row.where.len);
        @memcpy(row.where[0..row.where_len], s[0..row.where_len]);
    }

    fn addRow(f: *Filter, row: Row) void {
        f.t_prev = f.clock();
        if (f.shown) return f.printRow(row);
        if (f.nrows < max_rows) {
            f.rows[f.nrows] = row;
            f.nrows += 1;
        }
    }

    /// The header (once), then the rows held back for it.
    fn header(f: *Filter) void {
        if (f.shown) return;
        f.shown = true;
        const w = f.down;
        const fx = f.facts;
        w.writeAll("\n") catch {};
        f.style.on(w, ui.bold) catch {};
        w.writeAll("Zinc") catch {};
        f.style.off(w) catch {};
        const model = if (fx.model.len > 0) fx.model else "model";
        w.print("  {s}", .{model}) catch {};
        const mb: f64 = @floatFromInt(fx.model_bytes);
        if (fx.model_bytes >= 1 << 30) w.print(", {d:.1} GiB of weights", .{mb / gib}) catch {} else if (fx.model_bytes > 0) w.print(", {d:.0} MiB of weights", .{mb / (1 << 20)}) catch {};
        if (f.facts.gpu.len > 0 and fx.vram_gib > 0) w.print(" on {d:.0} GiB of VRAM", .{fx.vram_gib}) catch {};
        w.writeAll("\n") catch {};
        f.style.on(w, ui.dim) catch {};
        w.writeAll("      ") catch {};
        if (f.facts.gpu.len > 0) w.print("{s}, ", .{f.facts.gpu}) catch {};
        w.print("{s}", .{if (fx.cpu.len > 0) fx.cpu else "CPU"}) catch {};
        f.style.off(w) catch {};
        w.writeAll("\n\n") catch {};
        for (f.rows[0..f.nrows]) |r| f.printRow(r);
        f.nrows = 0;
    }

    fn printRow(f: *Filter, r: Row) void {
        const w = f.down;
        f.printed = true;
        w.writeAll("  ") catch {};
        if (r.warn) {
            f.style.mark(w, .warn) catch {};
            f.style.on(w, ui.yellow) catch {};
            w.print(" {s}", .{r.where[0..r.where_len]}) catch {};
            f.style.off(w) catch {};
            w.writeAll("\n") catch {};
            return;
        }
        f.style.mark(w, .ok) catch {};
        w.print(" {s: <9} {d: >7.2} GiB  ", .{ r.name, r.size_gib }) catch {};
        w.print("{s: <20}", .{r.where[0..r.where_len]}) catch {};
        f.style.on(w, ui.dim) catch {};
        w.print("{d: >6.1} s", .{r.secs}) catch {};
        f.style.off(w) catch {};
        w.writeAll("\n") catch {};
    }

    /// Show the header and rows now (CPU-only runs never see a weights line).
    pub fn finish(f: *Filter) void {
        if (f.verbose) return;
        f.header();
        f.down.flush() catch {};
    }

    fn ready(f: *Filter, url: []const u8) void {
        f.header();
        const w = f.down;
        const fx = f.facts;
        if (f.printed) w.writeAll("\n") catch {};
        w.writeAll("  ") catch {};
        f.style.mark(w, .ok) catch {};
        f.style.on(w, ui.bold) catch {};
        w.print(" ready     {s}", .{url}) catch {};
        f.style.off(w) catch {};
        f.style.on(w, ui.dim) catch {};
        w.print("  in {d:.1} s", .{f.since(f.t0)}) catch {};
        f.style.off(w) catch {};
        var cb: [16]u8 = undefined;
        f.style.on(w, ui.dim) catch {};
        w.print("\n{s: >16}context {s}, {d} session{s}, MTP {s}{s}; OpenAI and Anthropic APIs", .{ "", ui.count(&cb, fx.ctx), fx.sessions, if (fx.sessions == 1) "" else "s", if (fx.mtp) "on" else "off", if (fx.batched) ", batched" else "" }) catch {};
        if (fx.keep != null or fx.cache_max != null) {
            w.print("\n{s: >16}", .{""}) catch {};
            @import("vram_knobs.zig").describe(.{ .keep = fx.keep, .cache_max = fx.cache_max }, w) catch {};
        }
        f.style.off(w) catch {};
        w.writeAll("\n") catch {};
    }
};

/// The number before the last " GiB" ("..., 30.12 GiB").
fn trailingGib(s: []const u8) ?f64 {
    const i = std.mem.lastIndexOf(u8, s, " GiB") orelse return null;
    return std.fmt.parseFloat(f64, tokenBefore(s[0 .. i + 4], " GiB")) catch null;
}

/// The space-delimited token just before `marker` (the last one).
fn tokenBefore(s: []const u8, marker: []const u8) []const u8 {
    const i = std.mem.lastIndexOf(u8, s, marker) orelse return "";
    var j = i;
    while (j > 0 and s[j - 1] != ' ') j -= 1;
    return s[j..i];
}

fn run(input: []const u8, out: *std.Io.Writer, verbose: bool) void {
    var f: Filter = undefined;
    var buf: [256]u8 = undefined;
    f.init(out, -1, &buf);
    f.verbose = verbose;
    f.facts = .{ .model = "Qwen3.6-35B-A3B", .model_bytes = 66 << 30, .ctx = 32768, .sessions = 3, .mtp = true, .batched = true, .cpu = "AMD Ryzen 7 7800X3D" };
    f.facts.vram_gib = 8;
    f.setGpu("NVIDIA GeForce RTX 3070 Ti");
    f.w.writeAll(input) catch {};
    f.w.flush() catch {};
}

const sample =
    "zn: plan: VRAM 5.7 GiB free: trunk bf16 4.31 GiB\n" ++
    "zn: experts residency: ram\n" ++
    "zn: experts from /m/experts: bitplane (gate_up 3-bit, down 4-bit, AVX-512 kernels), 30.12 GiB\n" ++
    "zn: experts copied to RAM on 2 MB pages in 9.0s\n" ++
    "zn: experts not locked (NOMEM: memlock limit; raising it is optional, see `zn doctor`)\n" ++
    "zn: copying weights to GPU 0...\n" ++
    "zn: trunk read from the cache (3.46 GiB, 470 matrices)\n" ++
    "zn: NVIDIA GeForce RTX 3070 Ti: 645 matrices, 3.46 GiB in VRAM as int8 (1 GiB int8 per 64, 2 GiB float)\n" ++
    "zn: decode runs the trunk on the GPU\n" ++
    "zn serve: listening on http://127.0.0.1:8080 (OpenAI /v1 + Anthropic /v1/messages)\n";

test "quiet startup: header, rows, warning, ready; plain ASCII on a pipe" {
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    run(sample, &aw.writer, false);
    const s = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, s, "Zinc  Qwen3.6-35B-A3B, 66.0 GiB of weights on 8 GiB of VRAM") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "NVIDIA GeForce RTX 3070 Ti, AMD Ryzen 7 7800X3D") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "ok experts     30.12 GiB  RAM") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "ok weights      3.46 GiB  VRAM, int8, cached") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "!  experts not locked") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "ready     http://127.0.0.1:8080") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "context 32K, 3 sessions, MTP on, batched") != null);
    try std.testing.expect(std.mem.indexOf(u8, s, "web UI") == null);
    try std.testing.expect(std.mem.indexOf(u8, s, "\x1b") == null);
    try std.testing.expect(std.mem.indexOf(u8, s, "matrices") == null);
}

test "the ready line names a shared card's VRAM knobs when they are set, and only then" {
    for ([_]bool{ false, true }) |set| {
        var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer aw.deinit();
        var f: Filter = undefined;
        var buf: [256]u8 = undefined;
        f.init(&aw.writer, -1, &buf);
        f.verbose = false;
        f.style = .{};
        f.facts = .{ .model = "qwen4", .ctx = 32768, .sessions = 3 };
        if (set) f.facts.keep = 3072 << 20;
        if (set) f.facts.cache_max = 0;
        f.w.writeAll("zn serve: listening on http://127.0.0.1:8080 (x)\n") catch {};
        f.w.flush() catch {};
        const line = std.mem.indexOf(u8, aw.written(), "experts at most 0 MiB of VRAM, 3072 MiB of VRAM kept free for other programs") != null;
        try std.testing.expectEqual(set, line);
        try std.testing.expectEqual(set, std.mem.indexOf(u8, aw.written(), "VRAM") != null);
    }
}

test "verbose passes every line through unchanged" {
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    run(sample, &aw.writer, true);
    try std.testing.expectEqualStrings(sample, aw.written());
}

const real_serve =
    "zn serve: web UI: built in (commit abc, 285 files)\n" ++
    "zn: experts residency: ram\n" ++
    "zn: experts from /home/brook/.zinc/models/experts.q4x: bitplane (gate_up 3-bit, down 4-bit, AVX-512 kernels), 12.97 GiB\n" ++
    "zn: experts copied to RAM on 2 MB pages in 4.9s\n" ++
    "zn: experts not locked (NOMEM: memlock limit; raising it is optional, see `zn doctor`)\n" ++
    "zn: plan: VRAM 5.7 GiB free: trunk bf16 4.31 GiB, attention mirror 33K tokens 0.69 GiB (short of the working context) (longer: fewer layers on the GPU, then the CPU, up to 1024K), no expert cache; RAM 16.8 GiB free: experts in RAM, sessions 0.79 GiB\n" ++
    "zn: copying weights to GPU 0...\n" ++
    "zn: trunk read from the cache (2.55 GiB, 470 matrices)\n" ++
    "zn: NVIDIA GeForce RTX 3070 Ti: 645 matrices, 3.46 GiB in VRAM as int8 (0.00 GiB int8 per 32, 2.55 GiB float)\n" ++
    "zn: decode runs the trunk on the GPU\n" ++
    "zn serve: 40 layers from /home/brook/.zinc/models/qwen4, 8 threads, context 1048576, 3 sessions in 1310 MiB, batched\n" ++
    "zn serve: listening on http://127.0.0.1:8080 (OpenAI /v1 + Anthropic /v1/messages)\n";

// ZINC_UI_DEMO=1: the real model's startup, as logged on the 3070 Ti, in all three looks
// (stderr, between markers; the times are the test's, not the model's).
test "demo: the real model's startup lines through the filter" {
    if (std.c.getenv("ZINC_UI_DEMO") == null) return;
    const looks = [_]struct { tag: []const u8, style: ui.Style, verbose: bool }{
        .{ .tag = "BEFORE", .style = .{}, .verbose = true },
        .{ .tag = "AFTER", .style = .{}, .verbose = false },
        .{ .tag = "AFTER-ANSI", .style = .{ .color = true, .uni = true }, .verbose = false },
    };
    for (looks) |l| {
        var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer aw.deinit();
        var f: Filter = undefined;
        var buf: [256]u8 = undefined;
        f.init(&aw.writer, -1, &buf);
        f.style = l.style;
        f.verbose = l.verbose;
        f.vstep = 1_700_000_000;
        f.t0 = 0;
        f.t_prev = 0;
        f.facts = .{ .model = "qwen4", .model_bytes = 66 << 30, .ctx = 1 << 20, .sessions = 3, .mtp = false, .cpu = "AMD Ryzen 7 7800X3D 8-Core Processor", .vram_gib = 8 };
        f.setGpu("NVIDIA GeForce RTX 3070 Ti");
        f.w.writeAll(real_serve) catch {};
        f.w.flush() catch {};
        ui.demo(l.tag, aw.written());
    }
}

test "the fallback web UI is a warning, a built-in one is quiet" {
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    run("zn serve: web UI: built in (commit abc, 3 files)\nzn serve: web UI: fallback page, rebuild with -Dui=on\nzn serve: listening on http://127.0.0.1:1 (x)\n", &aw.writer, false);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "built in") == null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "fallback page") != null);
}
