//! Prompt state on disk: the state at the end of a long prompt, filed under its first
//! tokens, so a restarted server (or a new agent launch with the same system prompt)
//! skips the prefill it already did. About 20 KiB a token plus ~60 MB of recurrent state.
const std = @import("std");
const State = @import("state.zig").State;
const Snapshot = @import("snapshot.zig").Snapshot;
const Rows = @import("../kv/pages.zig").Rows;
const shutdown = @import("../sys/shutdown.zig");

const key_tokens = 512;

const Header = extern struct {
    magic: [4]u8 = "Q4ZS".*,
    version: u32 = 1,
    variant: u64, // model and experts file: a state from other weights is never loaded
    n_tokens: u64,
    pos: u64,
    layers: u64,
};

/// File name for a prompt: its first tokens and the variant.
fn path(a: std.mem.Allocator, dir: []const u8, tokens: []const u32, variant: u64) ![]u8 {
    var h = std.hash.Wyhash.init(variant);
    h.update(std.mem.sliceAsBytes(tokens[0..@min(tokens.len, key_tokens)]));
    return std.fmt.allocPrint(a, "{s}/{x:0>16}.state", .{ dir, h.final() });
}

const Out = struct {
    f: std.Io.File,
    io: std.Io,
    at: usize = 0,
    fn put(o: *Out, bytes: []const u8) !void {
        try shutdown.check(); // Ctrl+C: drop the half-written file
        try o.f.writePositionalAll(o.io, bytes, o.at);
        o.at += bytes.len;
    }
    fn int(o: *Out, v: u64) !void {
        try o.put(std.mem.asBytes(&v));
    }
    fn rows(o: *Out, r: *const Rows) !void {
        for (0..r.pages.items.len) |i| try o.put(r.used(i));
    }
};

/// Tests and measurements: called after each finished save, on the thread that wrote it,
/// with the file's bytes and the save's wall time.
pub var on_save: ?*const fn (bytes: u64, ns: u64) void = null;

fn nowNs(io: std.Io) u64 {
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}

/// Whether `st`, after exactly `tokens`, is kept: not states with images or NVFP4 KV (the
/// file has neither), nor ones shorter than the key.
pub fn eligible(st: *const State, tokens: []const u32) bool {
    return !st.kv_f32 and st.kv_codec == .bf16 and tokens.len >= key_tokens and st.spans.items.len == 0;
}

/// Save `st`, which has consumed exactly `tokens`, here and now (disk_saver.zig: off the
/// serving thread).
pub fn save(io: std.Io, a: std.mem.Allocator, dir: []const u8, st: *const State, tokens: []const u32, variant: u64) !void {
    if (!eligible(st, tokens)) return;
    var snap = try Snapshot.init(a, st);
    defer snap.deinit();
    try snap.save(@constCast(st)); // a GPU PLE step may hold the rings in VRAM: pulled
    _ = try write(io, a, dir, &snap, tokens, variant);
}

/// Write `snap`, the state after exactly `tokens`, to a temporary name, then rename it.
/// Reads only the snapshot (its KV pages are forks), so any thread may run it. Its bytes.
pub fn write(io: std.Io, a: std.mem.Allocator, dir: []const u8, snap: *const Snapshot, tokens: []const u32, variant: u64) !u64 {
    if (snap.kv_f32 or snap.codec != .bf16 or snap.spans_len > 0 or snap.pos != tokens.len or tokens.len < key_tokens) return error.Unsupported;
    const t0 = nowNs(io);
    std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    const final = try path(a, dir, tokens, variant);
    defer a.free(final);
    var r: [8]u8 = undefined;
    io.random(&r);
    // a name of its own (two writers of one key never share it); prune clears a crash's
    const tmp = try std.fmt.allocPrint(a, "{s}.{x}.new", .{ final, std.mem.readInt(u64, &r, .little) });
    defer a.free(tmp);
    const cwd = std.Io.Dir.cwd();
    errdefer cwd.deleteFile(io, tmp) catch {};
    var o: Out = undefined;
    {
        const f = try cwd.createFile(io, tmp, .{ .truncate = true });
        defer f.close(io);
        o = .{ .f = f, .io = io };
        const h: Header = .{ .variant = variant, .n_tokens = tokens.len, .pos = snap.pos, .layers = snap.layers.len };
        try o.put(std.mem.asBytes(&h));
        try o.put(std.mem.sliceAsBytes(tokens));
        for (snap.layers) |*l| {
            try o.put(std.mem.sliceAsBytes(l.gdn_s));
            try o.put(std.mem.sliceAsBytes(l.gdn_hist));
            if (l.kv) |*kv| { // AttnState.tables(): k, v, ..., groups
                try o.int(kv[0].len * kv[0].row_bytes / 2); // BF16 values
                try o.rows(&kv[0]);
                try o.rows(&kv[1]);
                try o.int(kv[8].len * l.tail.len); // floats
                try o.rows(&kv[8]);
                try o.put(std.mem.sliceAsBytes(l.tail));
                try o.int(l.tail_n);
            }
            if (l.ple_ring.len > 0) {
                try o.put(std.mem.sliceAsBytes(l.ple_hist));
                try o.put(std.mem.sliceAsBytes(l.ple_ring));
                try o.int(l.ple_next);
            }
        }
    }
    try cwd.rename(tmp, cwd, final, io);
    prune(io, a, dir) catch {};
    if (on_save) |f| f(o.at, nowNs(io) - t0);
    return o.at;
}

/// Keep the newest `keep` states; each is a few hundred MB.
const keep = 8;

fn prune(io: std.Io, a: std.mem.Allocator, dir: []const u8) !void {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    const F = struct { name: []u8, t: i96 };
    var files: std.ArrayList(F) = .empty;
    defer {
        for (files.items) |f| a.free(f.name);
        files.deinit(a);
    }
    const now = std.Io.Timestamp.now(io, .real).nanoseconds;
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file) continue;
        const st = d.statFile(io, e.name, .{}) catch continue;
        // a save a crash cut short (write's temporary name): gone after an hour
        const tmp = std.mem.indexOf(u8, e.name, ".state.") != null and std.mem.endsWith(u8, e.name, ".new");
        if (tmp and now - st.mtime.nanoseconds > std.time.ns_per_hour) d.deleteFile(io, e.name) catch {};
        if (!std.mem.endsWith(u8, e.name, ".state")) continue;
        try files.append(a, .{ .name = try a.dupe(u8, e.name), .t = st.mtime.nanoseconds });
    }
    if (files.items.len <= keep) return;
    std.mem.sort(F, files.items, {}, struct {
        fn newer(_: void, x: F, y: F) bool {
            return x.t > y.t;
        }
    }.newer);
    for (files.items[keep..]) |f| d.deleteFile(io, f.name) catch {};
}

/// Reads straight into the state's buffers: from the file, or from `b` in tests.
const In = struct {
    f: ?std.Io.File = null,
    io: std.Io = undefined,
    b: []const u8 = &.{},
    size: u64,
    at: u64 = 0,
    fn get(i: *In, dst: []u8) !void {
        if (dst.len > i.size - i.at) return error.BadState;
        if (i.f) |f| {
            if (try f.readPositionalAll(i.io, dst, i.at) != dst.len) return error.BadState;
        } else @memcpy(dst, i.b[@intCast(i.at)..][0..dst.len]);
        i.at += dst.len;
    }
    fn int(i: *In) !u64 {
        var v: u64 = undefined;
        try i.get(std.mem.asBytes(&v));
        return v;
    }
};

/// If a saved state's tokens start `prompt`, load it into `st` (freshly reset) and return
/// how many tokens it covers; null if there is none. A damaged file is ignored.
pub fn load(io: std.Io, a: std.mem.Allocator, dir: []const u8, st: *State, prompt: []const u32, variant: u64) !?usize {
    if (st.kv_f32 or st.kv_codec != .bf16 or prompt.len <= key_tokens) return null;
    const p = try path(a, dir, prompt, variant);
    defer a.free(p);
    // no size ceiling: every length is checked against the model before it is read
    const f = std.Io.Dir.cwd().openFile(io, p, .{}) catch return null;
    defer f.close(io);
    const size = (f.stat(io) catch return null).size;
    var in: In = .{ .f = f, .io = io, .size = size };
    return fill(a, st, &in, prompt, variant) catch null;
}

fn fill(a: std.mem.Allocator, st: *State, in: *In, prompt: []const u32, variant: u64) !?usize {
    var h: Header = undefined;
    try in.get(std.mem.asBytes(&h));
    if (!std.mem.eql(u8, &h.magic, "Q4ZS") or h.version != 1 or h.variant != variant or h.layers != st.layers.len) return error.BadState;
    st.spans.clearRetainingCapacity();
    if (h.pos != h.n_tokens) return error.BadState; // one position per token
    if (h.n_tokens >= prompt.len) return null; // the prompt must add something to sample from
    const n: usize = @intCast(h.n_tokens);
    const toks = try a.alloc(u32, n);
    defer a.free(toks);
    try in.get(std.mem.sliceAsBytes(toks));
    if (!std.mem.eql(u32, toks, prompt[0..n])) return null;
    const kv_dim = st.attn_k.len;
    var idx: ?[2]u64 = null; // (index groups, tail_n): every attention layer saw the same tokens
    for (st.layers) |*ls| {
        if (ls.gdn) |*g| {
            try in.get(std.mem.sliceAsBytes(g.s));
            try in.get(std.mem.sliceAsBytes(g.hist));
        }
        if (ls.attn) |*as| {
            if (try in.int() != n * kv_dim) return error.BadState;
            for ([_]*Rows{ &as.k, &as.v }) |r| {
                try r.resetTo(st.allocator, n);
                for (0..r.pages.items.len) |i| try in.get(r.fresh(i));
            }
            const gl = try in.int();
            const D = as.tail.len;
            if (gl % D != 0 or gl / D > n) return error.BadState;
            try as.groups.resetTo(st.allocator, @intCast(gl / D));
            for (0..as.groups.pages.items.len) |i| try in.get(as.groups.fresh(i));
            try in.get(std.mem.sliceAsBytes(as.tail));
            const tn = try in.int();
            if (idx) |x| {
                if (x[0] != gl / D or x[1] != tn) return error.BadState;
            } else {
                try checkGroups(st, n, gl / D, tn);
                idx = .{ gl / D, tn };
            }
            as.tail_n = @intCast(tn);
            as.tail_pos3 = st.pos3(n - as.tail_n); // text only: no spans
        }
        if (ls.ple) |*pl| {
            try in.get(std.mem.sliceAsBytes(pl.hist));
            try in.get(std.mem.sliceAsBytes(pl.ring));
            const next = try in.int();
            if (next >= pl.ring.len / st.streams.len) return error.BadState; // frames, as ple.zig
            pl.next = @intCast(next);
        }
    }
    if (in.at != in.size) return error.BadState;
    st.pos = n;
    // the host rings just changed: any resident device copies are stale now
    if (st.dev orelse st.trunk) |d| d.pleInvalidate(st);
    return n;
}

/// `groups` whole index groups and `tail_n` more tokens must make `n` tokens for one group
/// size, and that size must divide the state's per-head group scratch (heads * group).
pub fn checkGroups(st: *const State, n: usize, groups: u64, tail_n: u64) !void {
    const heads_x_group = st.attn_w.len / (st.idx_sel.len + 1);
    if (tail_n > n) return error.BadState;
    if (groups == 0) {
        if (tail_n != n or n >= heads_x_group) return error.BadState;
        return;
    }
    if ((n - tail_n) % groups != 0) return error.BadState;
    const gsz = (n - tail_n) / groups;
    if (tail_n >= gsz or heads_x_group % gsz != 0) return error.BadState;
}

/// What `save` writes, in memory, with the first attention layer's lengths and the first
/// PLE ring position replaced when given (to forge damaged files).
const Forge = struct { kl: ?u64 = null, gl: ?u64 = null, tail_n: ?u64 = null, next: ?u64 = null, pos: ?u64 = null };

fn testBytes(a: std.mem.Allocator, st: *const State, tokens: []const u32, f: Forge) ![]u8 {
    var b: std.ArrayList(u8) = .empty;
    errdefer b.deinit(a);
    const h: Header = .{ .variant = 1, .n_tokens = tokens.len, .pos = f.pos orelse st.pos, .layers = st.layers.len };
    try b.appendSlice(a, std.mem.asBytes(&h));
    try b.appendSlice(a, std.mem.sliceAsBytes(tokens));
    var first = true;
    for (st.layers) |*ls| {
        if (ls.gdn) |g| {
            try b.appendSlice(a, std.mem.sliceAsBytes(g.s));
            try b.appendSlice(a, std.mem.sliceAsBytes(g.hist));
        }
        if (ls.attn) |*as| {
            const k_vals = as.k.len * as.k.row_bytes / 2;
            const kl: u64 = if (first) f.kl orelse k_vals else k_vals;
            const g_vals = as.groups.len * as.tail.len;
            const gl: u64 = if (first) f.gl orelse g_vals else g_vals;
            const tn: u64 = if (first) f.tail_n orelse as.tail_n else as.tail_n;
            try b.appendSlice(a, std.mem.asBytes(&kl));
            for (0..as.k.pages.items.len) |i| try b.appendSlice(a, as.k.used(i));
            for (0..as.v.pages.items.len) |i| try b.appendSlice(a, as.v.used(i));
            try b.appendSlice(a, std.mem.asBytes(&gl));
            for (0..as.groups.pages.items.len) |i| try b.appendSlice(a, as.groups.used(i));
            try b.appendSlice(a, std.mem.sliceAsBytes(as.tail));
            try b.appendSlice(a, std.mem.asBytes(&tn));
            first = false;
        }
        if (ls.ple) |p| {
            const nx: u64 = f.next orelse p.next;
            try b.appendSlice(a, std.mem.sliceAsBytes(p.hist));
            try b.appendSlice(a, std.mem.sliceAsBytes(p.ring));
            try b.appendSlice(a, std.mem.asBytes(&nx));
        }
    }
    return b.toOwnedSlice(a);
}

fn testFill(a: std.mem.Allocator, st: *State, bytes: []const u8, prompt: []const u32) !?usize {
    var in: In = .{ .b = bytes, .size = bytes.len };
    return fill(a, st, &in, prompt, 1);
}

/// Give `st` the shapes of a state that has consumed `n` tokens.
fn testShape(st: *State, c: anytype, n: usize) !void {
    st.pos = n;
    for (st.layers) |*ls| if (ls.attn) |*as| {
        try as.k.resetTo(st.allocator, n);
        try as.v.resetTo(st.allocator, n);
        try as.groups.resetTo(st.allocator, n / c.idx_group);
        for (0..as.k.pages.items.len) |i| @memset(std.mem.bytesAsSlice(u16, as.k.fresh(i)), 1);
        for (0..as.v.pages.items.len) |i| @memset(std.mem.bytesAsSlice(u16, as.v.fresh(i)), 2);
        for (0..as.groups.pages.items.len) |i| @memset(std.mem.bytesAsSlice(f32, as.groups.fresh(i)), 3);
        as.tail_n = n % c.idx_group;
    };
}

test "disk cache: save then load through the file" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const model_zig = @import("model.zig");
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(model_zig.testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, model_zig.testdata.config);
    defer model.deinit();
    var st = try State.init(gpa, &model);
    defer st.deinit();
    const n = key_tokens + 30;
    try testShape(&st, &model.cfg, n);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir);
    var prompt: [n + 1]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i % 300);
    try save(io, gpa, dir, &st, prompt[0..n], 7);
    { // Ctrl+C mid-save leaves no file behind
        shutdown.request();
        defer shutdown.reset();
        try std.testing.expectError(error.Interrupted, save(io, gpa, dir, &st, prompt[0..n], 99));
        var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer d.close(io);
        var it = d.iterate();
        var files: usize = 0;
        while (try it.next(io)) |e| : (files += 1) try std.testing.expect(!std.mem.endsWith(u8, e.name, ".new"));
        try std.testing.expectEqual(@as(usize, 1), files);
    }
    { // written from a fork, the file is version 1 as testBytes writes it from the state
        try save(io, gpa, dir, &st, prompt[0..n], 1);
        const want = try testBytes(gpa, &st, prompt[0..n], .{});
        defer gpa.free(want);
        const p = try path(gpa, dir, prompt[0..n], 1);
        defer gpa.free(p);
        const got = try std.Io.Dir.cwd().readFileAlloc(io, p, gpa, .limited(1 << 30));
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u8, want, got);
    }
    { // a save prunes a crash's temporary file once it is an hour old, no other .new
        var d = try std.Io.Dir.cwd().openDir(io, dir, .{});
        defer d.close(io);
        const old: std.Io.Timestamp = .{ .nanoseconds = std.Io.Timestamp.now(io, .real).nanoseconds - 2 * std.time.ns_per_hour };
        for ([_][]const u8{ "a.state.1f.new", "b.qpk.new" }) |name| {
            const f = try d.createFile(io, name, .{});
            defer f.close(io);
            try f.setTimestamps(io, .{ .modify_timestamp = .{ .new = old } });
        }
        try save(io, gpa, dir, &st, prompt[0..n], 2);
        try std.testing.expectError(error.FileNotFound, d.access(io, "a.state.1f.new", .{}));
        try d.access(io, "b.qpk.new", .{});
        try d.deleteFile(io, "b.qpk.new");
    }

    var dst = try State.init(gpa, &model);
    defer dst.deinit();
    try std.testing.expectEqual(@as(?usize, n), try load(io, gpa, dir, &dst, &prompt, 7));
    try std.testing.expectEqual(@as(usize, n), dst.pos);
    for (st.layers, dst.layers) |x, y| if (x.attn) |xa| {
        try std.testing.expectEqual(xa.k.len, y.attn.?.k.len);
        for (0..xa.k.len) |t| try std.testing.expectEqualSlices(u8, xa.k.row(t), y.attn.?.k.row(t));
        for (0..xa.v.len) |t| try std.testing.expectEqualSlices(u8, xa.v.row(t), y.attn.?.v.row(t));
        try std.testing.expectEqual(xa.groups.len, y.attn.?.groups.len);
        for (0..xa.groups.len) |g| try std.testing.expectEqualSlices(u8, xa.groups.row(g), y.attn.?.groups.row(g));
    };
    dst.reset(&model);
    try std.testing.expectEqual(@as(?usize, null), try load(io, gpa, dir, &dst, &prompt, 8)); // other weights

    // NVFP4 KV is neither loaded nor saved
    dst.kv_codec = .nvfp4;
    try std.testing.expectEqual(@as(?usize, null), try load(io, gpa, dir, &dst, &prompt, 7));
    st.kv_codec = .nvfp4;
    try save(io, gpa, dir, &st, prompt[0..n], 9);
    dst.kv_codec = .bf16;
    try std.testing.expectEqual(@as(?usize, null), try load(io, gpa, dir, &dst, &prompt, 9));
}

test "disk cache: lengths and positions from the file are checked against the model" {
    const gpa = std.testing.allocator;
    const model_zig = @import("model.zig");
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(model_zig.testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, model_zig.testdata.config);
    defer model.deinit();
    const c = &model.cfg;
    var st = try State.init(gpa, &model);
    defer st.deinit();

    // a state that has consumed n tokens, by its shapes
    const n = 10;
    try testShape(&st, c, n);
    const prompt: [n + 1]u32 = @splat(3);
    var dst = try State.init(gpa, &model);
    defer dst.deinit();

    const good = try testBytes(gpa, &st, prompt[0..n], .{});
    defer gpa.free(good);
    try std.testing.expectEqual(@as(?usize, n), try testFill(gpa, &dst, good, &prompt));

    const kv_dim = c.num_kv_heads * c.head_dim;
    for ([_]Forge{
        .{ .kl = 1 << 62 }, // would ask the allocator for 2^63 bytes
        .{ .kl = (n + 1) * kv_dim }, // more keys than tokens
        .{ .gl = 1 << 62 },
        .{ .gl = (n / c.idx_group + 1) * c.idx_head_dim },
        .{ .tail_n = 1000 },
        .{ .next = 1 << 40 }, // a PLE ring slot far outside the ring
        .{ .pos = 1 << 40 },
    }) |f| {
        const bad = try testBytes(gpa, &st, prompt[0..n], f);
        defer gpa.free(bad);
        dst.reset(&model);
        try std.testing.expectError(error.BadState, testFill(gpa, &dst, bad, &prompt));
    }
}

const FuzzCtx = struct { model: *const @import("model.zig").Model, dst: *State, prompt: []const u32 };

fn fuzzOne(c: FuzzCtx, a: std.mem.Allocator, in: []const u8) !void {
    c.dst.reset(c.model);
    _ = testFill(a, c.dst, in, c.prompt) catch return;
}

test "fuzz: disk cache state files" {
    const gpa = std.testing.allocator;
    const model_zig = @import("model.zig");
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(model_zig.testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, model_zig.testdata.config);
    defer model.deinit();
    var st = try State.init(gpa, &model);
    defer st.deinit();
    const n = 10;
    try testShape(&st, &model.cfg, n);
    const prompt: [n + 1]u32 = @splat(3);
    var dst = try State.init(gpa, &model);
    defer dst.deinit();
    const good = try testBytes(gpa, &st, prompt[0..n], .{});
    defer gpa.free(good);
    try @import("../fuzz.zig").run("disk_cache", &.{ good, good[0..@sizeOf(Header)] }, .{}, FuzzCtx{ .model = &model, .dst = &dst, .prompt = &prompt }, fuzzOne);
}

test {
    _ = @import("disk_saver.zig");
}
