const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const Config = @import("config.zig").Config;
const mat = @import("mat.zig");
const Mat = mat.Mat;
const matvec = mat.matvec;
const State = @import("state.zig").State;
const math = @import("math.zig");
const Pool = @import("pool.zig").Pool;
const sigmoid = math.sigmoid;
const silu = math.silu;
const dot = math.dot;
const groupRms = math.groupRms;
const rowq = @import("../quant/rowq.zig");
pub const RowCache = @import("ple_cache.zig").RowCache;
pub const Ahead = @import("ple_ahead.zig").Ahead;
pub const Direct = @import("ple_direct.zig").Direct;

pub const Ple = struct {
    shards: []const Mat, // each [rows_per_shard, row_dim]; global row r lives in shard r / rows_per_shard
    tables: []const rowq.Table = &.{}, // the same shards row-encoded (q8/q4); used instead when set (shards may then be empty)
    rows_per_shard: usize,
    row_dim: usize,
    n_heads: usize,
    mult: []const u64, // [ngram_size]
    sizes: []const u64, // [n_heads]
    offs: []const u64, // [n_heads]
    key: Mat, // [hc*H, embed]
    value: Mat, // [H, embed]
    key1p: []const f32, // [hc*H]
    query1p: []const f32,
    conv1p: []const f32,
    conv: []const f32, // [hc*H * K]
    kernel: usize,
    dilation: usize,
    recode: ?rowq.Codec = null, // BF16 rows go through this codec as read (setRecode)
    cache: ?*RowCache = null, // rows as stored, when attachCache made one for these tables
    ahead: ?*Ahead = null, // decode's read-ahead threads (prefetch)
    file: ?[*:0]const u8 = null, // the extract the tables map (load.zig)
    direct: ?*Direct = null, // direct reads of `file` into the cache (attachCache)
};

const max_recode_bytes = 4096;
pub const max_row_bytes = 4096;

/// What a cache's rows were read from: the first shard's or table's address.
pub fn cacheSrc(p: *const Ple) usize {
    if (p.tables.len != 0) return @intFromPtr(p.tables[0].data.ptr);
    return if (p.shards.len != 0) @intFromPtr(p.shards[0].data.ptr) else 0;
}

fn storedBytes(p: *const Ple) usize {
    if (p.tables.len != 0) return p.tables[0].codec.rowBytes(p.row_dim);
    return p.shards[0].rowBytes();
}

/// A row cache of up to `budget` bytes and decode's read-ahead threads for p, after its
/// tables are final (the cache is tied to them). Undo with release.
pub fn attachCache(io: std.Io, c: *const Config, p: *Ple, budget: usize) !void {
    release(p);
    if (storedBytes(p) > max_row_bytes) return;
    p.cache = try RowCache.create(budget, storedBytes(p), cacheSrc(p));
    if (p.cache != null and p.file != null and @import("ple_direct.zig").wanted())
        p.direct = Direct.open(p.file.?) catch null;
    p.ahead = try Ahead.create(io, c, p);
}

pub fn release(p: *Ple) void {
    if (p.ahead) |a| a.destroy();
    if (p.cache) |cc| cc.destroy();
    if (p.direct) |d| d.close();
    p.ahead = null;
    p.cache = null;
    p.direct = null;
}

/// Row r's stored bytes into out (a cache row): read directly when p reads its own
/// tables that way, else copied from the mapping (whose pages then drop).
pub fn fetchRaw(p: *const Ple, r: usize, out: []u8) void {
    if (p.direct) |d| if (cacheOf(p) != null and d.fetch(r, out)) return;
    @memcpy(out, rowBytes(p, r));
    dropRow(p, r);
}

/// p's cache if it holds p's tables' rows (a copy of a Ple given other tables keeps it).
pub fn cacheOf(p: *const Ple) ?*RowCache {
    const cc = p.cache orelse return null;
    return if (cc.src == cacheSrc(p)) cc else null;
}

/// BF16 rows are encoded with `codec` and decoded again as read: the values a package with
/// that codec's tables gives, without building one (ZINC_PLE_CODEC). Null turns it off.
pub fn setRecode(p: *Ple, codec: ?rowq.Codec) error{ HasTables, RowTooWide }!void {
    const cd = codec orelse {
        p.recode = null;
        return;
    };
    if (p.tables.len != 0) return error.HasTables;
    if (cd.rowBytes(p.row_dim) > max_recode_bytes) return error.RowTooWide;
    p.recode = cd;
}

pub const PleState = struct {
    hist: []u32, // [ngram_size - 1] previous tokens, most recent first
    ring: []f32, // [(K-1)*dilation frames * hc*H] previous conv inputs
    next: usize = 0,
};

pub fn step(c: *const Config, st: *State, p: *const Ple, ps: *PleState, token: u32) void {
    // a GPU PLE step may hold this state's rings in VRAM (devstep.zig): bring them back
    // first (a no-op unless they are resident for this state)
    if (st.dev orelse st.trunk) |d| d.plePull(st) catch {};
    const H = c.hidden_size;
    gather(c, st, p, ps, token, st.ple_emb);
    // one GPU round trip for both (same input)
    st.matvecs(&.{ p.key, p.value }, st.ple_emb, &.{ st.ple_a, st.y[0..H] });
    core(c, p, ps, st.streams, st.ple_a, st.y[0..H], st.ple_b);
}

/// The token's n-gram embedding rows into emb; then the token joins the history.
pub fn gather(c: *const Config, st: *const State, p: *const Ple, ps: *PleState, token: u32, emb: []f32) void {
    const one = [1]u32{token};
    if (dev_rows) |f| if (st.weight_probe == null and f(c, st, p, ps.hist, &one, emb)) {
        push(ps.hist, token);
        return;
    };
    gatherWith(c, st, p, ps.hist, token, emb);
    push(ps.hist, token);
}

/// The rows from a VRAM copy of the table (prefill_dev, once it is loaded there): emb for
/// tokens given the history before them; false: the host reads them (ZINC_PLE_HOST_ROWS=1).
pub var dev_rows: ?*const fn (c: *const Config, st: *const State, p: *const Ple, before: []const u32, tokens: []const u32, emb: []f32) bool = null;

pub fn push(hist: []u32, token: u32) void {
    var i = hist.len;
    while (i > 1) : (i -= 1) hist[i - 1] = hist[i - 2];
    hist[0] = token;
}

/// The global table rows of `token` given its history (previous tokens, most recent first),
/// one a head in order: each n-gram's hash, modulo each of its heads' sizes.
pub const RowIds = struct {
    c: *const Config,
    p: *const Ple,
    hist: []const u32,
    mixed: u64,
    eos_seen: bool = false,
    col: usize = 0,

    pub fn init(c: *const Config, p: *const Ple, hist: []const u32, token: u32) RowIds {
        return .{ .c = c, .p = p, .hist = hist, .mixed = @as(u64, token) * p.mult[0] };
    }

    pub fn next(it: *RowIds) ?usize {
        const hp = it.c.heads_per_ngram;
        if (it.col == (it.c.ngram_size - 1) * hp) return null;
        if (it.col % hp == 0) { // the next n-gram: mix in one more previous token
            const ngram = it.col / hp + 2;
            const prev = it.hist[ngram - 2];
            const tok: u32 = if (it.eos_seen) it.c.eos_token_id else prev;
            if (prev == it.c.eos_token_id) it.eos_seen = true;
            it.mixed ^= @as(u64, tok) * it.p.mult[ngram - 1];
        }
        defer it.col += 1;
        return it.mixed % it.p.sizes[it.col] + it.p.offs[it.col];
    }
};

/// Rows for `token` given its history (previous tokens, most recent first).
fn gatherWith(c: *const Config, st: *const State, p: *const Ple, hist: []const u32, token: u32, emb: []f32) void {
    var it = RowIds.init(c, p, hist, token);
    while (it.next()) |r| {
        const col = it.col - 1;
        readRow(st, p, r, emb[col * p.row_dim ..][0..p.row_dim]);
        if (st.trace) |tr| {
            if (tr.ple_ids) |ids| ids[col] = r;
        }
    }
}

/// ZINC_PLE_DROP=0 (or this, false): rows copied into the row cache keep their file pages.
pub var drop: ?bool = null;

/// Row r is in the row cache now: its file pages go back (filemap.drop), so a table far
/// larger than RAM does not fill the page cache and push a mapped experts file out (a cold
/// expert layer costs a short prompt ~40+ ms, zn bench prefill ZINC_BENCH_COLD).
pub fn dropRow(p: *const Ple, r: usize) void {
    if (drop == null) drop = if (libc.getenv("ZINC_PLE_DROP")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    if (drop.?) @import("filemap.zig").drop(rowBytes(p, r));
}

/// Global row r's stored bytes (a table's encoded row, else the BF16 row).
pub fn rowBytes(p: *const Ple, r: usize) []const u8 {
    const s = r / p.rows_per_shard;
    if (p.tables.len != 0) return p.tables[s].rowRaw(r % p.rows_per_shard);
    return p.shards[s].rowsView(r % p.rows_per_shard, 1).data;
}

/// Global row r of the n-gram table, decoded; through the row cache if there is one (not
/// with a weight probe, which must see every row).
fn readRow(st: *const State, p: *const Ple, r: usize, out: []f32) void {
    const s = r / p.rows_per_shard;
    if (st.weight_probe == null) if (cacheOf(p)) |cc| {
        var buf: [max_row_bytes]u8 align(16) = undefined;
        const raw = buf[0..cc.row_bytes];
        if (!cc.get(r, raw)) {
            fetchRaw(p, r, raw);
            cc.put(r, raw);
        }
        if (p.tables.len != 0) return p.tables[0].decode(raw, out);
        const one: Mat = .{ .enc = p.shards[s].enc, .rows = 1, .cols = p.row_dim, .data = raw };
        one.row(0, out);
        return recodeRow(p, out);
    };
    if (p.tables.len != 0) return p.tables[s].row(r % p.rows_per_shard, out);
    st.weightRow(p.shards[s], r % p.rows_per_shard, out);
    recodeRow(p, out);
}

fn recodeRow(p: *const Ple, out: []f32) void {
    const cd = p.recode orelse return;
    var buf: [max_recode_bytes]u8 = undefined;
    const raw = buf[0..cd.rowBytes(out.len)];
    rowq.encodeRow(cd, out, raw);
    rowq.decodeRow(cd, raw, out);
}

/// The shards row-encoded with `codec`, for `Ple.tables`. Free with freeTables.
pub fn encodeTables(gpa: std.mem.Allocator, p: *const Ple, codec: rowq.Codec) ![]rowq.Table {
    const ts = try gpa.alloc(rowq.Table, p.shards.len);
    var done: usize = 0;
    errdefer {
        for (ts[0..done]) |t| gpa.free(t.data);
        gpa.free(ts);
    }
    const x = try gpa.alloc(f32, p.row_dim);
    defer gpa.free(x);
    const rb = codec.rowBytes(p.row_dim);
    for (p.shards, ts) |sh, *t| {
        const data = try gpa.alloc(u8, sh.rows * rb);
        for (0..sh.rows) |r| {
            sh.row(r, x);
            rowq.encodeRow(codec, x, data[r * rb ..][0..rb]);
        }
        t.* = try rowq.Table.init(codec, sh.rows, p.row_dim, data);
        done += 1;
    }
    return ts;
}

/// Where a package keeps a PLE table in a row codec, rows `cols` wide: `Checkpoint.files`
/// under this name (zir/mount.zig). File entry names never hold '/'.
pub fn tableName(buf: []u8, codec: rowq.Codec, cols: usize, name: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "rowq.{s}.{d}/{s}", .{ @tagName(codec), cols, name });
}

/// The table stored for tensor `name`, rows `cols` wide; null if there is none.
/// One of another width is a ShapeMismatch.
pub fn findTable(files: *const std.StringHashMapUnmanaged([]const u8), name: []const u8, cols: usize) !?rowq.Table {
    var buf: [256]u8 = undefined;
    for (std.enums.values(rowq.Codec)) |c| {
        const data = files.get(try tableName(&buf, c, cols, name)) orelse continue;
        const rb = c.rowBytes(cols);
        if (data.len % rb != 0) return error.ShapeMismatch;
        return rowq.Table.init(c, data.len / rb, cols, data) catch error.ShapeMismatch;
    }
    var it = files.keyIterator();
    while (it.next()) |k| {
        const slash = std.mem.indexOfScalar(u8, k.*, '/') orelse continue;
        if (std.mem.startsWith(u8, k.*, "rowq.") and std.mem.eql(u8, k.*[slash + 1 ..], name)) return error.ShapeMismatch;
    }
    return null;
}

pub fn freeTables(gpa: std.mem.Allocator, ts: []const rowq.Table) void {
    for (ts) |t| gpa.free(t.data);
    gpa.free(ts);
}

/// Start reading `token`'s rows (it has not joined the history yet). Called before the
/// first layers run, so the disk reads overlap them instead of stalling the PLE layer:
/// on p's read-ahead threads, else by madvise(WILLNEED).
pub fn prefetch(c: *const Config, p: *const Ple, ps: *const PleState, token: u32) void {
    if (p.ahead) |a| if (a.p == p and cacheOf(p) != null) return a.post(ps.hist, token);
    var it = RowIds.init(c, p, ps.hist, token);
    while (it.next()) |r| {
        if (p.tables.len != 0) {
            p.tables[r / p.rows_per_shard].willNeed(r % p.rows_per_shard);
        } else p.shards[r / p.rows_per_shard].rowsView(r % p.rows_per_shard, 1).willNeed();
    }
}

/// ZINC_PLE_ROUND_AHEAD=1 (or this, true): verify rounds read their rows ahead (docs/36 §8).
pub var round_ahead: ?bool = null;

/// Start reading a verify round's rows on p's read-ahead threads, before its first layer:
/// tokens are laid out segment after segment, each a path from the round's start (ps).
/// Without the switch or the threads, the PLE layer reads them as before. The rows past
/// ple_ahead.max_rows are left to it too.
pub fn prefetchRound(c: *const Config, p: *const Ple, ps: *const PleState, tokens: []const u32, segs: []const usize) void {
    if (round_ahead == null) round_ahead = if (std.c.getenv("ZINC_PLE_ROUND_AHEAD")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    if (!round_ahead.?) return;
    const a = p.ahead orelse return;
    if (a.p != p or cacheOf(p) == null) return;
    var rows: [@import("ple_ahead.zig").max_rows]u64 = undefined;
    var n: usize = 0;
    var t: usize = 0;
    for (segs) |len| {
        var h: [max_hist]u32 = undefined;
        const hist = h[0..ps.hist.len];
        @memcpy(hist, ps.hist);
        for (tokens[t..][0..len]) |tok| {
            var it = RowIds.init(c, p, hist, tok);
            while (it.next()) |r| : (n += 1) {
                if (n < rows.len) rows[n] = r;
            }
            push(hist, tok);
        }
        t += len;
    }
    a.postRows(rows[0..@min(n, rows.len)]);
}

pub const max_hist = 16;

/// The history of tokens[t]: the tokens before it, most recent first, then `before`.
pub fn histAt(before: []const u32, tokens: []const u32, t: usize, out: *[max_hist]u32) []const u32 {
    const hist = out[0..before.len];
    for (hist, 0..) |*v, i| v.* = if (i < t) tokens[t - 1 - i] else before[i - t];
    return hist;
}

/// `gather` for a chunk of tokens (emb is [n][embed]). The rows come from a table far
/// larger than RAM, so the tokens fault their rows in in parallel across the pool.
pub fn gatherChunk(c: *const Config, st: *const State, p: *const Ple, ps: *PleState, tokens: []const u32, emb: []f32) void {
    if (dev_rows) |f| if (st.weight_probe == null and f(c, st, p, ps.hist, tokens, emb)) {
        for (tokens) |t| push(ps.hist, t);
        return;
    };
    const Ctx = struct {
        c: *const Config,
        st: *const State,
        p: *const Ple,
        before: []const u32,
        tokens: []const u32,
        emb: []f32,
        fn work(x: *anyopaque, t: usize) void {
            const j: *@This() = @ptrCast(@alignCast(x));
            var h: [max_hist]u32 = undefined;
            const hist = histAt(j.before, j.tokens, t, &h);
            const E = j.c.ple_embed_dim;
            gatherWith(j.c, j.st, j.p, hist, j.tokens[t], j.emb[t * E ..][0..E]);
        }
    };
    var ctx: Ctx = .{ .c = c, .st = st, .p = p, .before = ps.hist, .tokens = tokens, .emb = emb };
    if (st.weight_probe == null) {
        if (st.pool) |pl| {
            pl.run(tokens.len, &ctx, Ctx.work);
        } else for (0..tokens.len) |t| Ctx.work(&ctx, t);
    } else for (0..tokens.len) |t| Ctx.work(&ctx, t);
    for (tokens) |t| push(ps.hist, t);
}

/// Add one token's PLE output to its streams, from key = key·emb [hc*H] (overwritten) and
/// value = value·emb [H]. scratch is [hc*H].
pub fn core(c: *const Config, p: *const Ple, ps: *PleState, streams: []f32, key: []f32, value: []const f32, scratch: []f32) void {
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    groupRms(key, p.key1p, H, c.rms_norm_eps, key);
    groupRms(streams, p.query1p, H, c.rms_norm_eps, scratch);

    const inv_sqrt_h = 1.0 / @sqrt(@as(f32, @floatFromInt(H)));
    for (0..c.hc_count) |s| {
        var gate = dot(key[s * H ..][0..H], scratch[s * H ..][0..H]) * inv_sqrt_h;
        const mag = @sqrt(@max(@abs(gate), 1e-6));
        gate = if (gate > 0) mag else if (gate < 0) -mag else 0.0;
        const sg = sigmoid(gate);
        for (key[s * H ..][0..H], value) |*g, v| g.* = sg * v;
    }
    groupRms(key, p.conv1p, H, c.rms_norm_eps, scratch);

    const K = p.kernel;
    const frames = ps.ring.len / H4;
    for (0..H4) |ch| {
        var acc = p.conv[ch * K + K - 1] * scratch[ch];
        for (0..K - 1) |k| {
            const age = (K - 1 - k) * p.dilation;
            const slot = (ps.next + frames - age) % frames;
            acc += p.conv[ch * K + k] * ps.ring[slot * H4 + ch];
        }
        streams[ch] += key[ch] + silu(acc);
    }
    @memcpy(ps.ring[ps.next * H4 ..][0..H4], scratch);
    ps.next = (ps.next + 1) % frames;
}

const max_taps = 16;

/// `core` for n tokens in order (streams and key [n][hc*H], value [n][H], cin [n][hc*H]
/// scratch), the same floats as n calls of core (ple_test.zig checks): a token's norms, gate
/// and conv input depend on nothing before it, and its conv reads earlier tokens' inputs
/// (cin) or the ring from before the chunk, so both steps run across the pool a token each.
pub fn coreChunk(c: *const Config, p: *const Ple, ps: *PleState, pool: ?*Pool, streams: []f32, key: []f32, value: []const f32, n: usize, cin: []f32) void {
    const H4 = c.hidden_size * c.hc_count;
    const frames = ps.ring.len / H4;
    std.debug.assert(p.kernel <= max_taps and (p.kernel - 1) * p.dilation <= frames);
    const Ctx = struct {
        c: *const Config,
        p: *const Ple,
        ps: *PleState,
        streams: []f32,
        key: []f32,
        value: []const f32,
        cin: []f32,
        next0: usize,
        frames: usize,
        fn norms(x: *anyopaque, t: usize) void {
            const j: *@This() = @ptrCast(@alignCast(x));
            const H = j.c.hidden_size;
            const H4_ = H * j.c.hc_count;
            const k = j.key[t * H4_ ..][0..H4_];
            const sc = j.cin[t * H4_ ..][0..H4_];
            groupRms(k, j.p.key1p, H, j.c.rms_norm_eps, k);
            groupRms(j.streams[t * H4_ ..][0..H4_], j.p.query1p, H, j.c.rms_norm_eps, sc);
            const inv_sqrt_h = 1.0 / @sqrt(@as(f32, @floatFromInt(H)));
            for (0..j.c.hc_count) |s| {
                var gate = dot(k[s * H ..][0..H], sc[s * H ..][0..H]) * inv_sqrt_h;
                const mag = @sqrt(@max(@abs(gate), 1e-6));
                gate = if (gate > 0) mag else if (gate < 0) -mag else 0.0;
                const sg = sigmoid(gate);
                for (k[s * H ..][0..H], j.value[t * H ..][0..H]) |*g, v| g.* = sg * v;
            }
            groupRms(k, j.p.conv1p, H, j.c.rms_norm_eps, sc);
        }
        fn conv(x: *anyopaque, t: usize) void {
            const j: *@This() = @ptrCast(@alignCast(x));
            const H4_ = j.c.hidden_size * j.c.hc_count;
            const K = j.p.kernel;
            var src: [max_taps][*]const f32 = undefined; // tap k's input row
            for (0..K - 1) |k| {
                const age = (K - 1 - k) * j.p.dilation;
                src[k] = if (age <= t) j.cin[(t - age) * H4_ ..].ptr else j.ps.ring[(((j.next0 + t) % j.frames + j.frames - age) % j.frames) * H4_ ..].ptr;
            }
            const last = j.cin[t * H4_ ..][0..H4_];
            const kk = j.key[t * H4_ ..][0..H4_];
            const st = j.streams[t * H4_ ..][0..H4_];
            for (0..H4_) |ch| {
                var acc = j.p.conv[ch * K + K - 1] * last[ch];
                for (0..K - 1) |k| acc += j.p.conv[ch * K + k] * src[k][ch];
                st[ch] += kk[ch] + silu(acc);
            }
        }
    };
    var ctx: Ctx = .{ .c = c, .p = p, .ps = ps, .streams = streams, .key = key, .value = value, .cin = cin, .next0 = ps.next, .frames = frames };
    for ([_]*const fn (*anyopaque, usize) void{ Ctx.norms, Ctx.conv }) |f| {
        if (pool) |pl| pl.run(n, &ctx, f) else for (0..n) |t| f(&ctx, t);
    }
    // the ring keeps the last `frames` inputs, each in the slot core would give it
    for (n -| frames..n) |t| @memcpy(ps.ring[((ps.next + t) % frames) * H4 ..][0..H4], cin[t * H4 ..][0..H4]);
    ps.next = (ps.next + n) % frames;
}

test {
    _ = @import("ple_test.zig");
    _ = @import("ple_cache.zig");
    _ = @import("ple_cache_test.zig");
    _ = @import("ple_extract_test.zig");
    _ = @import("ple_direct_test.zig");
    _ = @import("../sys/dio.zig");
}
