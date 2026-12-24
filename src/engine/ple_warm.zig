//! Prefill reads its PLE rows ahead on threads outside the pool. The table is far larger
//! than RAM, so nearly every row misses the page cache, and madvise(WILLNEED) reads
//! synchronously on a btrfs-compressed file. These threads touch the rows of the chunk
//! being computed and the next one while the pool runs the layers before PLE, and the
//! embedding rows the next chunk starts with.
const std = @import("std");
const prio = @import("../gov/prio.zig");
const ple = @import("ple.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;

const n_threads = 32; // blocking direct reads: threads are the queue depth
const min_tokens = 64; // fewer (decode batches, spec rounds): not worth the threads

pub const Warm = struct {
    m: *const Model,
    io: std.Io,
    tokens: []const u32,
    before: [ple.max_hist]u32 = undefined,
    n_before: usize = 0,
    per: u32,
    ahead: u32,
    n_ple: u32 = 0,
    ple_layers: [128]u16 = undefined,
    total_items: u64 = 0,
    next: std.atomic.Value(u64) = .init(0),
    limit: std.atomic.Value(u32),
    stopping: std.atomic.Value(bool) = .init(false),
    threads: [n_threads]std.Thread = undefined,
    n: usize = 0,

    /// Start reading `tokens`' rows (prefill's, `per` a chunk); false if not worth it.
    /// Rows within two chunks of the last `advance` are read, chunk-by-chunk and layer-by-layer
    /// so embed and early PLE layers are warmed before the GPU reaches them.
    pub fn begin(w: *Warm, m: *const Model, st: *const State, tokens: []const u32, per: usize) bool {
        if (tokens.len < min_tokens or tokens.len >= std.math.maxInt(u32) / 2) return false;
        if (st.weight_probe != null) return false;
        const pool = st.pool orelse return false;
        const hist = for (m.layers, st.layers) |*l, *ls| {
            if (l.ple != null) break ls.ple.?.hist;
        } else return false;
        const per_u: u32 = @intCast(@max(1, @min(per, tokens.len)));
        const ahead: u32 = @intCast(@min(tokens.len, 2 * @as(usize, per_u)));
        w.* = .{ .m = m, .io = pool.io, .tokens = tokens, .per = per_u, .ahead = ahead, .limit = .init(ahead) };
        @memcpy(w.before[0..hist.len], hist);
        w.n_before = hist.len;
        for (m.layers, 0..) |*l, li| if (l.ple != null and w.n_ple < w.ple_layers.len) {
            w.ple_layers[w.n_ple] = @intCast(li);
            w.n_ple += 1;
        };
        w.total_items = @as(u64, 1 + w.n_ple) * tokens.len;
        for (&w.threads) |*t| {
            t.* = std.Thread.spawn(.{}, worker, .{w}) catch break;
            w.n += 1;
        }
        return w.n > 0;
    }

    /// Tokens before `done` are gathered: read up to two chunks past it.
    pub fn advance(w: *Warm, done: usize) void {
        w.limit.store(@intCast(@min(w.tokens.len, done + w.ahead)), .release);
        w.io.futexWake(u32, &w.limit.raw, std.math.maxInt(u32));
    }

    pub fn stop(w: *Warm) void {
        w.stopping.store(true, .release);
        w.limit.store(std.math.maxInt(u32), .release);
        w.io.futexWake(u32, &w.limit.raw, std.math.maxInt(u32));
        for (w.threads[0..w.n]) |t| t.join();
    }

    fn worker(w: *Warm) void {
        _ = prio.set(.helper);
        const c = &w.m.cfg;
        const stages: u64 = 1 + w.n_ple;
        const per: u64 = w.per;
        const full_chunks: u64 = w.tokens.len / w.per;
        const full_stride: u64 = stages * per;
        const full_items: u64 = full_chunks * full_stride;
        const rem_toks: u64 = w.tokens.len - full_chunks * per;
        while (true) {
            const idx = w.next.fetchAdd(1, .monotonic);
            if (idx >= w.total_items) return;
            const chunk: u64 = if (idx < full_items) idx / full_stride else full_chunks;
            const chunk_base: usize = @intCast(chunk * per);
            const chunk_len: u64 = if (chunk < full_chunks) per else rem_toks;
            const local: u64 = if (idx < full_items) idx - chunk * full_stride else idx - full_items;
            const stage: u32 = @intCast(local / chunk_len);
            const i: usize = chunk_base + @as(usize, @intCast(local % chunk_len));
            while (true) {
                const lim = w.limit.load(.acquire);
                if (i < lim) break;
                w.io.futexWaitUncancelable(u32, &w.limit.raw, lim);
            }
            if (w.stopping.load(.acquire)) return;
            if (stage == 0) {
                if (chunk == 0) continue; // embedToGpu already reads chunk 0 immediately
                const e = w.m.embed;
                if (!e.uncached and w.tokens[i] < e.rows) {
                    const rb = e.rowBytes();
                    const row = e.data[w.tokens[i] * rb ..][0..rb];
                    std.mem.doNotOptimizeAway(row[0] ^ row[rb - 1]);
                }
                continue;
            }
            var h: [ple.max_hist]u32 = undefined;
            const hist = ple.histAt(w.before[0..w.n_before], w.tokens, i, &h);
            const p = &w.m.layers[w.ple_layers[stage - 1]].ple.?;
            const cache = ple.cacheOf(p);
            var it = ple.RowIds.init(c, p, hist, w.tokens[i]);
            while (it.next()) |r| {
                if (cache) |cc| {
                    if (cc.has(r)) continue;
                    var buf: [ple.max_row_bytes]u8 = undefined;
                    ple.fetchRaw(p, r, buf[0..cc.row_bytes]); // not under the set's lock
                    cc.put(r, buf[0..cc.row_bytes]);
                } else {
                    const b = ple.rowBytes(p, r);
                    std.mem.doNotOptimizeAway(b[0] ^ b[b.len - 1]); // the row's pages
                }
            }
        }
    }
};
