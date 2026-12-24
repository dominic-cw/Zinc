//! The PLE n-gram table (row-encoded) in VRAM the CPU can address: `ple.zig` reads its rows
//! there exactly as it read them from the mapped file, so a token never waits on the drive.
//! On unified memory with VRAM to spare that costs the GPU nothing. The mapped file's tables
//! come back on deinit.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const rowq = @import("../quant/rowq.zig");
const ple = @import("ple.zig");
const Config = @import("config.zig").Config;
const Pool = @import("pool.zig").Pool;
const B = hal.Backend;

const block_max: usize = 1 << 30; // a buffer holds whole shards up to this
const chunk: usize = 8 << 20; // a copy task

/// ZINC_PLE_VRAM=1 (or this): the table goes to VRAM where it fits with `spare` left over.
pub var on: ?bool = null;
pub const spare: u64 = 24 << 30;

pub fn wanted() bool {
    if (on == null) on = if (std.c.getenv("ZINC_PLE_VRAM")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    return on.?;
}

pub const Held = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    cfg: *const Config,
    p: *ple.Ple,
    rings: std.ArrayList(hal.HostRing) = .empty,
    tables: []rowq.Table,
    was: []const rowq.Table,
    file: ?[*:0]const u8,
    budget: usize, // the row cache's
    bytes: u64 = 0,

    /// p's rows from the file again; its cache and threads anew. Before the GPU goes.
    pub fn deinit(h: *Held) void {
        ple.release(h.p); // its threads read the mapped VRAM
        h.p.tables = h.was;
        h.p.file = h.file;
        ple.attachCache(h.io, h.cfg, h.p, h.budget) catch {};
        h.free();
    }

    fn free(h: *Held) void {
        for (h.rings.items) |*r| B.freeBar(r);
        h.rings.deinit(h.gpa);
        h.gpa.free(h.tables);
    }
};

/// Move p's table (final, its cache attached, nothing decoding). Null: not a row-encoded
/// table, or no room for it; p is as it was.
pub fn move(gpa: std.mem.Allocator, io: std.Io, pool: ?*Pool, c: *const Config, p: *ple.Ple, free_vram: u64) !?Held {
    if (p.tables.len == 0 or p.tables[0].uncached) return null;
    const hot = p.tables[0].hot;
    var need: u64 = hot.len;
    for (p.tables) |t| need += t.data.len;
    if (free_vram < need + spare) return null;
    const budget = if (p.cache) |cc| cc.bytes() else return null; // (rows are read through it)
    var h: Held = .{ .gpa = gpa, .io = io, .cfg = c, .p = p, .tables = try gpa.dupe(rowq.Table, p.tables), .was = p.tables, .file = p.file, .budget = budget };
    errdefer h.free();
    var i: usize = 0;
    while (i < h.tables.len) {
        var j = i;
        var n: usize = 0;
        while (j < h.tables.len and (j == i or n + p.tables[j].data.len <= block_max)) : (j += 1) n += p.tables[j].data.len;
        const to = try block(&h, n);
        var at: usize = 0;
        for (h.tables[i..j], p.tables[i..j]) |*t, src| {
            copy(pool, to[at..][0..src.data.len], src.data);
            t.data = to[at..][0..src.data.len];
            t.uncached = true;
            at += src.data.len;
        }
        i = j;
    }
    if (hot.len > 0) {
        const to = try block(&h, hot.len);
        copy(pool, to, hot);
        for (h.tables) |*t| t.hot = to;
    }
    ple.release(p);
    p.tables = h.tables;
    p.file = null; // (no direct reads of the file)
    ple.attachCache(io, c, p, budget) catch |e| {
        p.tables = h.was;
        p.file = h.file;
        ple.attachCache(io, c, p, budget) catch {};
        return e;
    };
    return h;
}

/// A model's token embedding table in the same mapped VRAM, until deinit: from the file, a
/// token not lately read waits on the drive, in the round and again in the draft head.
pub const Embed = struct {
    m: *@import("model.zig").Model,
    was: @import("mat.zig").Mat,
    ring: hal.HostRing,

    /// Every copy of m.embed (a draft head's) must be gone.
    pub fn deinit(e: *Embed) void {
        e.m.embed = e.was;
        B.freeBar(&e.ring);
    }
};

/// Null: no room, or rows too wide to copy out; m is as it was. ZINC_EMBED_VRAM=0: never.
pub fn moveEmbed(pool: ?*Pool, m: *@import("model.zig").Model, free_vram: u64) !?Embed {
    if (std.c.getenv("ZINC_EMBED_VRAM")) |v| if (std.mem.eql(u8, std.mem.span(v), "0")) return null;
    const was = m.embed;
    const n = was.rows * was.rowBytes();
    if (was.uncached or was.data.ptr == m.lm_head.data.ptr or was.rowBytes() > 4096 or n > block_max or free_vram < n + spare) return null;
    const r = try B.allocBar(.ple, n);
    const to = @as([*]u8, @ptrCast(r.host_ptr.?))[0..n];
    copy(pool, to, was.data[0..n]);
    m.embed.data = to;
    m.embed.uncached = true;
    return .{ .m = m, .was = was, .ring = r };
}

fn block(h: *Held, n: usize) ![]u8 {
    var r = try B.allocBar(.ple, n);
    errdefer B.freeBar(&r);
    try h.rings.append(h.gpa, r);
    h.bytes += n;
    return @as([*]u8, @ptrCast(r.host_ptr.?))[0..n];
}

/// Copy a mapped file's bytes, a chunk a task, each chunk's pages read in one go and given
/// back at once: the whole table would push everything else out of a small RAM.
fn copy(pool: ?*Pool, dst: []u8, src: []const u8) void {
    const J = struct {
        dst: []u8,
        src: []const u8,
        fn one(ctx: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(ctx));
            const lo = i * chunk;
            const n = @min(chunk, j.src.len - lo);
            const s = j.src[lo..][0..n];
            const win = @import("builtin").os.tag == .windows;
            const W = @import("../sys/win_mem.zig");
            if (win) W.prefetch(@constCast(s.ptr), n);
            @memcpy(j.dst[lo..][0..n], s);
            if (win) W.dropView(s);
        }
    };
    var j: J = .{ .dst = dst, .src = src };
    const n = std.math.divCeil(usize, src.len, chunk) catch unreachable;
    if (pool) |pl| pl.run(n, &j, J.one) else for (0..n) |i| J.one(&j, i);
}
