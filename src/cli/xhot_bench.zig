//! `zn bench xhot`: expert hotness for prefill's streamed experts (engine/xhot.zig). No
//! model, no GPU; traces from ZINC_ROUTE_TRACE or `zn bench xcache --gen`.
//!   --out P.zxh TRACE...   a profile (prefill records; every record if a trace has none)
//!   --check A B            does A's hotness hold on B? the CPU's share of B's choices
//!   --gain B [--from A | --profile P]   modelled ms a chunk, id order vs hottest first vs
//!     skip (ZINC_XPF_SKIP: late pieces copy only routed experts)
//! [--window N] chunk for --check (512); ZINC_XPF_COST sets the rates (xpf_cost.zig).
const std = @import("std");
const rt = @import("../engine/route_trace.zig");
const xhot = @import("../engine/xhot.zig");
const xc = @import("../engine/xpf_cost.zig");

const shape = xc.Shape.of(256, 8, 2048, 512, 1359872); // the real expert (E, k set per trace)

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var window: usize = 512;
    var mode: enum { none, out, check, gain } = .none;
    var dest: []const u8 = "";
    var prof: ?[]const u8 = null;
    var from: ?[]const u8 = null;
    var files: std.ArrayList([]const u8) = .empty;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const s = args[i];
        const more = i + 1 < args.len;
        if (std.mem.eql(u8, s, "--out") and more) {
            mode = .out;
            i += 1;
            dest = args[i];
        } else if (std.mem.eql(u8, s, "--check")) mode = .check else if (std.mem.eql(u8, s, "--gain")) mode = .gain else if (std.mem.eql(u8, s, "--window") and more) {
            i += 1;
            window = std.fmt.parseInt(usize, args[i], 10) catch return usage(out);
        } else if (std.mem.eql(u8, s, "--profile") and more) {
            i += 1;
            prof = args[i];
        } else if (std.mem.eql(u8, s, "--from") and more) {
            i += 1;
            from = args[i];
        } else if (std.mem.startsWith(u8, s, "--")) return badFlag(out, s) else try files.append(a, s);
    }
    switch (mode) {
        .none => return usage(out),
        .out => {
            if (files.items.len == 0) return usage(out);
            var h: ?xhot.Hot = null;
            for (files.items) |f| {
                const t = try load(io, a, f);
                if (h == null) h = try xhot.Hot.init(a, t.layers, t.experts);
                const pf = for (t.recs) |rc| (if (rc.prefill) break true) else false;
                try h.?.add(&t, pf);
                try out.print("{s}: {d} layers x {d} experts, {s} records\n", .{ f, t.layers, t.experts, if (pf) "prefill" else "all (no prefill)" });
            }
            const file = try std.Io.Dir.cwd().createFile(io, dest, .{ .truncate = true });
            defer file.close(io);
            var buf: [1 << 14]u8 = undefined;
            var w = file.writer(io, &buf);
            try h.?.write(&w.interface);
            try w.interface.flush();
            try out.print("wrote {s}; use it with ZINC_XPF_HOT={s}\n", .{ dest, dest });
        },
        .check => {
            if (files.items.len != 2) return usage(out);
            const ta = try load(io, a, files.items[0]);
            const tb = try load(io, a, files.items[1]);
            try check(a, &ta, &tb, window, out);
        },
        .gain => {
            if (files.items.len != 1) return usage(out);
            const tb = try load(io, a, files.items[0]);
            var h = try xhot.Hot.init(a, tb.layers, tb.experts);
            if (prof) |p| {
                const b = try std.Io.Dir.cwd().readFileAlloc(io, p, a, .unlimited);
                h = try xhot.Hot.parse(a, b);
            } else if (from) |f| {
                try h.add(&try load(io, a, f), false);
            } else return usage(out);
            if (h.layers != tb.layers or h.experts != tb.experts) return error.ShapeMismatch;
            try gain(a, &h, &tb, out);
        },
    }
    return 0;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "bench xhot", flag, "usage: zn bench xhot --out P.zxh TRACE... | --check A B [--window N] | --gain B (--from A | --profile P)\n");
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn bench xhot --out P.zxh TRACE... | --check A B [--window N] | --gain B (--from A | --profile P)\n");
    return 2;
}

fn load(io: std.Io, a: std.mem.Allocator, path: []const u8) !rt.Trace {
    const b = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .unlimited);
    return rt.Trace.parse(a, b);
}

/// Each layer's choices in token order (k a token).
fn streams(a: std.mem.Allocator, t: *const rt.Trace) ![][]u16 {
    var ls = try a.alloc(std.ArrayList(u16), t.layers);
    for (ls) |*l| l.* = .empty;
    for (t.recs) |rc| if (rc.li < t.layers) {
        try ls[rc.li].appendSlice(a, t.ex[rc.at..][0 .. @as(usize, rc.rows) * t.k]);
    };
    const o = try a.alloc([]u16, t.layers);
    for (o, ls) |*s, *l| s.* = l.items;
    return o;
}

fn countWin(s: []const u16, E: usize, cnt: []u32) void {
    @memset(cnt, 0);
    for (s) |e| if (e < E) {
        cnt[e] += 1;
    };
}

/// The CPU's share of B's choices when A's coldest f of experts go to it.
fn check(a: std.mem.Allocator, ta: *const rt.Trace, tb: *const rt.Trace, window: usize, out: *std.Io.Writer) !void {
    if (ta.layers != tb.layers or ta.experts != tb.experts) return error.ShapeMismatch;
    const L = ta.layers;
    const E = ta.experts;
    var ha = try xhot.Hot.init(a, L, E);
    try ha.add(ta, false);
    var hb = try xhot.Hot.init(a, L, E);
    try hb.add(tb, false);
    const sb = try streams(a, tb);
    const fr = [_]usize{ 8, 4, 2 }; // E/8, E/4, E/2 on the CPU
    var glob: [3][3]f64 = @splat(@splat(0)); // [f][A on B, B on B, win: A, oracle]
    var win: [3][2]f64 = @splat(@splat(0));
    var nwin: f64 = 0;
    var overlap: f64 = 0;
    const ra = try a.alloc(u16, E);
    const rb = try a.alloc(u16, E);
    const rw = try a.alloc(u16, E);
    const cw = try a.alloc(u32, E);
    for (0..L) |l| {
        ha.rank(l, ra);
        hb.rank(l, rb);
        for (ra[0 .. E / 4]) |e| overlap += @floatFromInt(@intFromBool(std.mem.indexOfScalar(u16, rb[0 .. E / 4], e) != null));
        for (fr, 0..) |d, fi| {
            glob[fi][0] += xhot.tail(hb.row(l), ra, E - E / d);
            glob[fi][1] += xhot.tail(hb.row(l), rb, E - E / d);
        }
        const step = window * tb.k;
        var w: usize = 0;
        while (w + step <= sb[l].len) : (w += step) {
            countWin(sb[l][w..][0..step], E, cw);
            xhot.rankOf(cw, rw);
            for (fr, 0..) |d, fi| {
                win[fi][0] += xhot.tail(cw, ra, E - E / d);
                win[fi][1] += xhot.tail(cw, rw, E - E / d);
            }
            nwin += 1;
        }
    }
    const fl: f64 = @floatFromInt(L);
    try out.print("A's top quarter of experts holds {d:.0}% of B's top quarter (a layer, mean)\n", .{100 * overlap / fl / @as(f64, @floatFromInt(E / 4))});
    try out.print("the CPU's share of B's choices (%), its experts the coldest by:\n  experts  uniform  A on B   B on B   A, {d}-token chunks  each chunk's own\n", .{window});
    for (fr, 0..) |d, fi| {
        const nw = @max(nwin, 1);
        try out.print("  1/{d}   {d:>7.1}  {d:>7.1}  {d:>7.1}  {d:>12.1}  {d:>15.1}\n", .{ d, 100 / @as(f64, @floatFromInt(d)), 100 * glob[fi][0] / fl, 100 * glob[fi][1] / fl, 100 * win[fi][0] / nw, 100 * win[fi][1] / nw });
    }
    try out.writeAll("(A on B near B on B: hotness holds across the texts; near uniform: it does not)\n");
}

/// Modelled ms of a chunk's streamed-expert layers on B's chunks: id order with eg from
/// uniform shares (today); hottest first by the profile alone; as xpf runs it (profile and
/// the chunk before, each layer in its faster order); that with skip (early pieces by the
/// modelled trunk, late ones only their routed experts).
fn gain(a: std.mem.Allocator, h: *const xhot.Hot, tb: *const rt.Trace, out: *std.Io.Writer) !void {
    const L = tb.layers;
    const E = tb.experts;
    var s = shape;
    s.E = E;
    s.k = tb.k;
    const sb = try streams(a, tb);
    const base = xc.Cost.fromEnv();
    const id = try a.alloc(u16, E);
    for (id, 0..) |*v, e| v.* = @intCast(e);
    const uni = try a.alloc(f32, L * E);
    @memset(uni, 1 / @as(f32, @floatFromInt(E)));
    const idl = try a.alloc(u16, L * E);
    const psc = try a.alloc(f32, L * E); // the profile's shares by id
    const prk = try a.alloc(u16, L * E);
    for (0..L) |l| {
        @memcpy(idl[l * E ..][0..E], id);
        h.rank(l, prk[l * E ..][0..E]);
        xc.shares(h.row(l), id, base.trust, psc[l * E ..][0..E]);
    }
    const profiled = std.mem.indexOfNone(u32, h.counts, &.{0}) != null;
    const cw = try a.alloc(u32, E);
    const m = try a.alloc(f32, E);
    const mr = try a.alloc(f32, E);
    const prev = try a.alloc(u32, L * E); // the last chunk's counts
    const asc = try a.alloc(f32, L * E); // as xpf: shares by id and rank
    const ark = try a.alloc(u16, L * E);
    const sc = try a.alloc(u32, E);
    const pl = try a.alloc(u16, E); // skip: places
    const mp = try a.alloc(f32, E);
    const pp = try a.alloc(f32, E); // this chunk's routing by place
    const od = try a.alloc(f32, E); // odds from the chunk before
    for ([_]f64{ base.trunk_us, 3.8 }, 0..) |tu, pass| {
        if (pass == 1 and tu == base.trunk_us) break;
        var c = base;
        c.trunk_us = tu;
        try out.print("modelled, {d} layers, trunk {d:.1} us a token; eg and ms a chunk: id order (today), hottest first by the profile, as xpf runs (profile, chunk before, faster order a layer), that with skip; experts routed in a chunk\n", .{ L, tu });
        for ([_]usize{ 256, 512, 1024, 2048, 4096 }) |n| {
            const eu = xc.pick(c, s, uni, idl, n, 32, .id, 0);
            const ep = xc.pick(c, s, psc, prk, n, 32, .hot, 0);
            var t = [4]f64{ 0, 0, 0, 0 };
            var routed: f64 = 0;
            var hot: usize = 0;
            var hot_s: usize = 0;
            var nw: usize = 0;
            const step = n * tb.k;
            var w: usize = 0;
            while (w + step <= sb[0].len) : (w += step) {
                for (0..L) |l| { // xpf's rerank: half profile, half the chunk before (all without one)
                    const pr = prev[l * E ..][0..E];
                    var tot: f64 = 0;
                    for (pr) |v| tot += @floatFromInt(v);
                    const wl: f64 = if (nw == 0 or tot == 0) 0 else if (profiled) 0.5 else c.trust;
                    for (sc, pr, psc[l * E ..][0..E]) |*o, v, p| o.* = @intFromFloat(@round(1e8 * ((1 - wl) * p + wl * @as(f64, @floatFromInt(v)) / @max(tot, 1))));
                    xhot.rankOf(sc, ark[l * E ..][0..E]);
                    xc.shares(sc, id, 1, asc[l * E ..][0..E]);
                }
                const ea = xc.pick(c, s, asc, ark, n, 32, .auto, 0);
                for (0..L) |l| {
                    if (w + step > sb[l].len) continue;
                    countWin(sb[l][w..][0..step], E, cw);
                    xc.shares(cw, id, 1, m);
                    t[0] += xc.layerMs(c, s, m, n, eu, (eu + 31) / 32, 0);
                    const pr = prk[l * E ..][0..E];
                    for (mr, pr) |*v, e| v.* = m[e];
                    t[1] += xc.layerMs(c, s, mr, n, ep, xc.runsOf(pr, ep, 32), 0);
                    const ar = ark[l * E ..][0..E];
                    const lb = xc.layerBest(c, s, asc[l * E ..][0..E], ar, n, ea, 32, .auto, 0);
                    const lh = lb.hot;
                    var ahead: f64 = 0;
                    if (lh) {
                        for (mr, ar) |*v, e| v.* = m[e];
                        ahead = xc.layerMs(c, s, mr, n, ea, xc.runsOf(ar, ea, 32), 0);
                        hot += 1;
                    } else ahead = xc.layerMs(c, s, m, n, ea, (ea + 31) / 32, 0);
                    t[2] += ahead;
                    // skip: the order from the chunk before's odds, scored on this chunk's routing
                    const je = xc.earlyPieces(c, s, n, ea, 32, null);
                    const early = @min(ea, 32 * je);
                    xc.odds(prev[l * E ..][0..E], asc[l * E ..][0..E], n, tb.k, od);
                    const sk = xc.skipBest(c, s, asc[l * E ..][0..E], od, ar, n, ea, 32, je, .auto, null, 0);
                    const sh = sk.hot;
                    if (sh) xhot.split(ar, early, ea, pl) else for (pl, 0..) |*v, e| v.* = @intCast(e);
                    for (mp, pp, pl) |*v, *q, e| {
                        v.* = m[e];
                        q.* = if (m[e] > 0) 1 else 0;
                    }
                    const rs = xc.runsSkip(pl, pp, early, ea, 32);
                    // skip where the model has it faster, as xpf decides
                    t[3] += if (sk.ms < lb.ms) xc.layerSkipMs(c, s, mp, pp, n, ea, early, 32, rs[0], rs[1], null, 0) else ahead;
                    hot_s += @intFromBool(sk.ms < lb.ms);
                    for (cw) |v| routed += @floatFromInt(@intFromBool(v > 0));
                    @memcpy(prev[l * E ..][0..E], cw);
                }
                nw += 1;
            }
            if (nw == 0) {
                try out.print("  {d:>5}: trace too short\n", .{n});
                continue;
            }
            const f: f64 = @floatFromInt(nw);
            const fl = f * @as(f64, @floatFromInt(L));
            try out.print("  {d:>5}  {d:>3} {d:>7.1}   {d:>3} {d:>7.1} ({d:>5.1}%)   {d:>7.1} ({d:>5.1}%, {d:.0}% of layers hottest first)   {d:>7.1} ({d:>5.1}%, {d:.0}% of layers skip)   {d:.0}%\n", .{ n, eu, t[0] / f, ep, t[1] / f, 100 * (t[0] - t[1]) / t[0], t[2] / f, 100 * (t[0] - t[2]) / t[0], 100 * @as(f64, @floatFromInt(hot)) / fl, t[3] / f, 100 * (t[0] - t[3]) / t[0], 100 * @as(f64, @floatFromInt(hot_s)) / fl, 100 * routed / fl / @as(f64, @floatFromInt(E)) });
        }
    }
    try out.writeAll("(every layer as a GDN layer; attention layers hide more of the copy)\n");
}
