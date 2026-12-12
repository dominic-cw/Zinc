//! A State saved at one position and put back later, so a prompt that extends an earlier
//! prompt (an agent's next turn) skips the shared part. Recurrent state is copied; the KV
//! and index key pages are shared (kv/pages.zig: a fork of the page tables).
const std = @import("std");
const mem = @import("../mem/mem.zig");
const State = @import("state.zig").State;
const KvCodec = @import("state.zig").KvCodec;
const Rows = @import("../kv/pages.zig").Rows;

const LayerSnap = struct {
    gdn_s: []f32 = &.{},
    gdn_hist: []f32 = &.{},
    kv: ?[9]Rows = null, // AttnState.tables(), forked
    tail: []f32 = &.{},
    tail_n: usize = 0,
    ple_hist: []u32 = &.{},
    ple_ring: []f32 = &.{},
    ple_next: usize = 0,
};

pub const Snapshot = struct {
    arena: std.heap.ArenaAllocator,
    gpa: std.mem.Allocator,
    ledgered: usize = 0, // the arena's bytes in the ledger's `states` (mem.zig)
    pos: usize = 0,
    spans_len: usize = 0, // images so far (they only grow)
    codec: KvCodec = .bf16, // the state's at save (kv_room may switch it later)
    kv_f32: bool = false,
    layers: []LayerSnap,
    /// Payload bytes copied in either direction. KV pages are shared.
    copy_bytes: usize,
    /// The GDN state too (a round without it leaves that to gdn_round).
    gdn: bool = true,

    /// Buffers shaped like `st`'s; `save` fills them.
    pub fn init(gpa: std.mem.Allocator, st: *const State) !Snapshot {
        return initGdn(gpa, st, true);
    }

    /// init, the GDN state left out unless gdn.
    pub fn initGdn(gpa: std.mem.Allocator, st: *const State, gdn: bool) !Snapshot {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const layers = try a.alloc(LayerSnap, st.layers.len);
        var copy_bytes: usize = 0;
        for (layers, st.layers) |*l, *ls| {
            l.* = .{};
            if (ls.gdn) |g| if (gdn) {
                l.gdn_s = try a.alloc(f32, g.s.len);
                l.gdn_hist = try a.alloc(f32, g.hist.len);
            };
            if (ls.attn) |as| {
                l.tail = try a.alloc(f32, as.tail.len);
                l.kv = @splat(.init(0)); // assign takes the shapes
            }
            if (ls.ple) |p| {
                l.ple_hist = try a.alloc(u32, p.hist.len);
                l.ple_ring = try a.alloc(f32, p.ring.len);
            }
            copy_bytes += std.mem.sliceAsBytes(l.gdn_s).len + std.mem.sliceAsBytes(l.gdn_hist).len +
                std.mem.sliceAsBytes(l.tail).len + std.mem.sliceAsBytes(l.ple_hist).len +
                std.mem.sliceAsBytes(l.ple_ring).len;
        }
        const held = arena.queryCapacity();
        mem.ram.getPtr(.states).take(held);
        return .{ .arena = arena, .gpa = gpa, .layers = layers, .copy_bytes = copy_bytes, .gdn = gdn, .ledgered = held };
    }

    pub fn deinit(self: *Snapshot) void {
        for (self.layers) |*l| if (l.kv) |*kv| for (kv) |*r| r.deinit(self.gpa);
        mem.ram.getPtr(.states).give(self.ledgered);
        self.arena.deinit();
        self.* = undefined;
    }

    /// Drop the pages held (the snapshot can no longer be restored).
    pub fn release(self: *Snapshot) void {
        for (self.layers) |*l| if (l.kv) |*kv| for (kv) |*r| {
            r.truncate(0);
            r.trim();
        };
    }

    pub fn save(self: *Snapshot, st: *State) !void {
        // a GPU PLE step may hold this state's rings in VRAM (devstep.zig)
        if (st.dev orelse st.trunk) |d| try d.plePull(st);
        for (self.layers, st.layers) |*l, *ls| if (ls.attn) |*as| {
            for (&l.kv.?, as.tables()) |*r, src| try r.reserve(self.gpa, src.pages.items.len);
        };
        self.pos = st.pos;
        // only images this position has reached: a span past it must not survive a restore
        self.spans_len = 0;
        while (self.spans_len < st.spans.items.len and st.spans.items[self.spans_len].start < st.pos) self.spans_len += 1;
        self.codec = st.kv_codec;
        self.kv_f32 = st.kv_f32;
        for (self.layers, st.layers) |*l, *ls| {
            if (ls.gdn) |g| if (self.gdn) {
                @memcpy(l.gdn_s, g.s);
                @memcpy(l.gdn_hist, g.hist);
            };
            if (ls.attn) |*as| {
                for (&l.kv.?, as.tables()) |*r, src| r.assign(src);
                @memcpy(l.tail, as.tail);
                l.tail_n = as.tail_n;
            }
            if (ls.ple) |p| {
                @memcpy(l.ple_hist, p.hist);
                @memcpy(l.ple_ring, p.ring);
                l.ple_next = p.next;
            }
        }
    }

    /// Put `st` back where it was at `save`: its KV and index key tables become forks of
    /// the saved ones (pages past the saved length dropped, shared ones kept).
    pub fn restore(self: *const Snapshot, st: *State) !void {
        for (self.layers, st.layers) |*l, *ls| if (ls.attn) |*as| {
            for (&l.kv.?, as.tables()) |*r, dst| try dst.reserve(st.allocator, r.pages.items.len);
        };
        st.pos = self.pos;
        st.kv_codec = self.codec;
        st.truncateSpans(self.spans_len);
        for (self.layers, st.layers) |*l, *ls| {
            if (ls.gdn) |*g| if (self.gdn) {
                @memcpy(g.s, l.gdn_s);
                @memcpy(g.hist, l.gdn_hist);
            };
            if (ls.attn) |*as| {
                for (&l.kv.?, as.tables()) |*r, dst| dst.assign(r);
                @memcpy(as.tail, l.tail);
                as.tail_n = l.tail_n;
                as.tail_pos3 = st.pos3(st.pos - as.tail_n); // the open group's first token
            }
            if (ls.ple) |*p| {
                @memcpy(p.hist, l.ple_hist);
                @memcpy(p.ring, l.ple_ring);
                p.next = l.ple_next;
            }
        }
        // the host rings just changed: any resident device copies are stale now
        if (st.dev orelse st.trunk) |d| d.pleInvalidate(st);
    }
};

test {
    _ = @import("kv_test.zig");
}
