//! The MTP head's teacher-forced entries on its device step (Mtp.feedBatch): the fusion as
//! two batched multiplies, then the head's one layer through the GPU prefill. A prompt's
//! entries ran on the CPU, one chunk of the head for each chunk of the trunk.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Mtp = @import("mtp.zig").Mtp;
const Dev = @import("devstep.zig").Dev;
const prefill_dev = @import("prefill_dev.zig");
const math = @import("math.zig");
const mtp_x = @import("mtp_x.zig");
const placement = @import("placement.zig");
const Ptr = hal.DevPtr;

/// Fewer entries than this do not move the head's experts to VRAM.
const experts_min = 256;

/// Fewer entries than this stay where they were.
pub const min_tokens = 64;

pub var off: ?bool = null; // ZINC_MTP_FEED_GPU=0 (tests set it)

pub fn enabled() bool {
    if (off == null) off = if (std.c.getenv("ZINC_MTP_FEED_GPU")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
    return !off.?;
}

/// The fusion's VRAM for up to `cap` entries, on the head's Dev (every slot's copy of the
/// head shares it): kept between a prompt's chunks, freed before the next draft (drop).
pub const Bufs = struct {
    cap: usize = 0,
    x: Ptr = 0, // embeddings [n][H]
    y: Ptr = 0, // fc_embedding's [n][H]
    h: Ptr = 0, // the main model's streams [n][hc H]
    s: Ptr = 0, // the head's input streams [n][hc H]
    one: Ptr = 0, // [n][hc] ones: k_inject's gates
    en: Ptr = 0, // the two norms' weights
    hn: Ptr = 0,

    fn all(b: *Bufs) [7]*Ptr {
        return .{ &b.x, &b.y, &b.h, &b.s, &b.one, &b.en, &b.hn };
    }

    fn free(b: *Bufs, d: *Dev) void {
        for (b.all()) |p| if (p.* != 0) d.gpu.freeDev(p.*);
        b.* = .{};
    }

    fn ensure(b: *Bufs, d: *Dev, m: *const Mtp, n: usize) !void {
        if (n <= b.cap) return;
        b.free(d);
        errdefer b.free(d);
        const c = &m.decoder.cfg;
        const H = c.hidden_size;
        const W = H * c.hc_count;
        for (b.all(), [_]usize{ n * H, n * H, n * W, n * W, n * c.hc_count, H, W }) |p, sz| p.* = try d.gpu.allocFor(.prefill, sz);
        const ones = try d.gpa.alloc(f32, n * c.hc_count);
        defer d.gpa.free(ones);
        @memset(ones, 1);
        try d.gpu.put(b.one, ones);
        try d.gpu.put(b.en, m.embedding_norm);
        try d.gpu.put(b.hn, m.hidden_norm);
        b.cap = n;
    }
};

/// A prompt's buffers back (the next draft, or the head going away).
pub fn drop(d: *Dev) void {
    if (d.feed.cap == 0) return;
    d.feed.free(d);
    d.gpu.dropSlots(); // (int8 slots may point into them)
    if (d.pfa) |x| x.deinit(); // (kept for a slice that never came)
    d.pfa = null;
    if (d.pfs) |x| x.deinit();
    d.pfs = null;
    prefill_dev.dropChunk(d);
    d.pf.free(d);
    d.dropScratch();
}

/// Mtp.feedBatch on d: the state and m.tails afterwards as if the CPU had run it (the
/// floats within the GPU prefill's rounding). error.Unsupported: nothing ran, the CPU may.
pub fn run(m: *Mtp, d: *Dev, hiddens: []const f32, tokens: []const u32) !void {
    const st = &m.state;
    const c = &m.decoder.cfg;
    const gpu = d.gpu;
    const n = tokens.len;
    const H = c.hidden_size;
    const hc = c.hc_count;
    const W = H * hc;
    if (hal.metal or st.trace != null or st.ptrace or gpu.find(m.fc_embedding) == null or gpu.find(m.fc_hidden) == null) return error.Unsupported;
    const D = c.idx_head_dim;
    const id = (c.idx_heads + 1) * D;
    const iq = try st.allocator.alloc(f32, n * id);
    defer st.allocator.free(iq);
    const sum = try st.allocator.dupe(f32, st.layers[0].attn.?.tail);
    defer st.allocator.free(sum);
    const p0 = st.pos;

    const b = &d.feed;
    b.ensure(d, m, n) catch |e| return if (e == error.GpuOom) error.Unsupported else e;
    {
        const xe = try st.allocator.alloc(f32, n * H);
        defer st.allocator.free(xe);
        for (tokens, 0..) |t, i| m.decoder.embed.row(t, xe[i * H ..][0..H]);
        try gpu.put(b.x, xe);
    }
    try gpu.put(b.h, hiddens);
    // the norms in place, a row a group
    for ([_]Ptr{ b.x, b.h }, [_]Ptr{ b.en, b.hn }, [_]usize{ H, W }) |x0, w0, group| {
        var x = x0;
        var w = w0;
        var g: u32 = @intCast(group);
        var eps: f32 = c.rms_norm_eps;
        var one: u32 = 1;
        var pa = [_]?*anyopaque{ &x, &w, &x, &g, &eps, &one };
        try gpu.launch(d.k.rms, .{ @intCast(n), 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
    }
    try gpu.mmDev(m.fc_embedding, n, b.x, b.y);
    try gpu.mmDev(m.fc_hidden, n * hc, b.h, b.s);
    {
        var s = b.s;
        var y = b.y;
        var one = b.one;
        var Hu: u32 = @intCast(H);
        var hcu: u32 = @intCast(hc);
        var nu: u32 = @intCast(n);
        var pa = [_]?*anyopaque{ &s, &y, &one, &Hu, &hcu, &nu };
        try gpu.launch(d.k.inject, .{ @intCast((W * n + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
    }
    // the experts in VRAM for the prompt, where they fit beside everything else: no cache
    // gives way here (the trunk's prefill, whose sink this is, reads its slots)
    if (!m.expertsHeld() and n >= experts_min and placement.avail(gpu) >= mtp_x.gpuBytes(c) + placement.headroom) {
        if (m.bp == null) m.bitplaneExperts(null) catch {};
        m.takeExperts();
        m.feed_hold = m.expertsHeld() and !m.x_planned;
    }
    st.pf_ahead = prefill_dev.sink_ahead; // (its K/V and buffers stay for the next chunk's)
    defer st.pf_ahead = 0;
    prefill_dev.runFrom(&m.decoder, st, d, tokens, n, null, .{ .streams = b.s, .iq = iq }) catch |e|
        return if (e == error.NoVramForPrefill and st.pos == p0) error.Unsupported else e;
    // each entry's open-group sum, as attention's prep adds the index keys (rewind's)
    for (0..n) |i| {
        math.axpy(1, iq[i * id + c.idx_heads * D ..][0..D], sum);
        if ((p0 + i + 1) % c.idx_group == 0) @memset(sum, 0);
        m.tails.appendSliceAssumeCapacity(sum);
    }
}
