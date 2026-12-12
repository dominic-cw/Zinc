//! Ping-pong (BatchDev.pingpong): a round's streams as two halves in turn, so the CPU runs
//! one half's routed experts for layer L while the GPU runs the other half's trunk; two
//! dependency chains fill each other's waits. Each half's router logits and x come down by
//! a flag of its own (Handoff.post), queued before the other half's trunk. A PLE layer (and
//! the CPU attention core) waits for the queue. Not with expert deferral, copies for
//! handoffs or more rows than a flag kernel takes: those rounds run batched.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Model = @import("model.zig").Model;
const devstep = @import("devstep.zig");
const handoff = @import("handoff.zig");
const br = @import("batch_round.zig");
const bd_zig = @import("batch_dev.zig");
const BatchDev = bd_zig.BatchDev;
const Item = bd_zig.Item;
const Part = br.Part;

/// Graph banks: bank + rows (batch_round's are 200 + rows).
pub const bank = 240;

/// The halves' landing buffers: [rows][E] logits, then [rows][H] x; page-locked, mapped.
pub const Bufs = struct {
    ring: [2]hal.HostRing = @splat(.{}),
    host: [2][]f32 = @splat(&.{}),
    rows: usize = 0,

    pub fn deinit(p: *Bufs, gpu: anytype) void {
        for (&p.ring) |*r| if (r.host_ptr != null) {
            gpu.hand.unmap(r.*);
            hal.Backend.freeHostRing(r);
        };
        p.* = .{};
    }
};

/// Where items split into halves (the first h items), or null: run batched.
pub fn split(b: *BatchDev, m: *const Model, items: []const Item) ?usize {
    if (!b.pingpong or items.len < 2 or b.d.dfr != null or handoff.sync) return null;
    const h = items.len / 2;
    const c = &m.cfg;
    // every layer's experts resident (routed on the GPU): no CPU half to overlap, only the
    // handoffs' waits (3 streams measured 71 tok/s with ping-pong, 87 without)
    if (b.d.xc) |x| {
        var all = true;
        for (m.layers, 0..) |*l, li| if (l.moe.bp != null and !x.resident(li)) {
            all = false;
            break;
        };
        if (all) return null;
    }
    var rows: [2]usize = .{ 0, 0 };
    for (items, 0..) |it, i| rows[@intFromBool(i >= h)] += it.tokens.len;
    const most = @max(rows[0], rows[1]);
    if (most * @max(c.num_experts, c.hidden_size) > handoff.max_n) return null;
    ensure(b, c, most) catch return null;
    const r = b.pp.rows;
    for (b.pp.host) |x| if (!b.d.gpu.hand.mapped(x[0 .. most * c.num_experts]) or !b.d.gpu.hand.mapped(x[r * c.num_experts ..][0 .. most * c.hidden_size])) return null;
    return h;
}

fn ensure(b: *BatchDev, c: anytype, rows: usize) !void {
    const p = &b.pp;
    if (p.rows >= rows) return;
    p.deinit(b.d.gpu);
    const n = rows * (c.num_experts + c.hidden_size);
    for (&p.ring, &p.host) |*r, *x| {
        r.* = try hal.Backend.allocHostRing(n * 4);
        b.d.gpu.hand.map(r.*);
        x.* = @as([*]f32, @ptrCast(@alignCast(r.host_ptr.?)))[0..n];
    }
    p.rows = rows;
}

/// Every layer of the round, the halves in turn.
pub fn layers(b: *BatchDev, m: *const Model, parts: [2]Part, swap: anytype, saved: anytype) !void {
    try trunk(b, m, parts, 0, 0, swap, saved);
    for (0..m.layers.len) |li| {
        try trunk(b, m, parts, 1, li, swap, saved);
        try half(b, m, parts, 0, li);
        if (li + 1 < m.layers.len) try trunk(b, m, parts, 0, li + 1, swap, saved);
        try half(b, m, parts, 1, li);
    }
    b.pp_rounds += 1;
}

/// Half h's trunk for layer li, its inputs posted down, its shared expert queued.
fn trunk(b: *BatchDev, m: *const Model, parts: [2]Part, h: usize, li: usize, swap: anytype, saved: anytype) !void {
    const d = b.d;
    const c = &m.cfg;
    const p = parts[h];
    try br.trunk(b, m, p, li, swap, saved);
    const v = br.view(&d.pf, c, p.r0);
    const host = landing(b, c, p, h);
    switch (br.needs(b, m, p, li)) {
        .none => {},
        .logits => try post(d, host.logits, v.logits, 1 + 2 * h),
        .both => {
            try post(d, host.logits, v.logits, 1 + 2 * h);
            try post(d, host.x, v.x, 2 + 2 * h);
        },
    }
    try br.shared(d, &v, c, &m.layers[li].moe, p.n, true);
    try d.gpu.segEnd();
}

fn post(d: anytype, data: []f32, src: hal.DevPtr, slot: usize) !void {
    if (!try d.gpu.hand.post(d.gpu, data, src, slot)) return error.NotMapped;
}

fn landing(b: *BatchDev, c: anytype, p: Part, h: usize) br.Host {
    const x = b.pp.host[h];
    const r = b.pp.rows;
    return .{ .logits = x[0 .. p.n * c.num_experts], .x = x[r * c.num_experts ..][0 .. p.n * c.hidden_size] };
}

/// Half h's routed experts for layer li once its inputs are up, then the layer's end.
fn half(b: *BatchDev, m: *const Model, parts: [2]Part, h: usize, li: usize) !void {
    const c = &m.cfg;
    const p = parts[h];
    try b.d.gpu.segEnd(); // (the last layer: nothing sent half 0's end yet)
    switch (br.needs(b, m, p, li)) {
        .none => {},
        .logits => try b.d.gpu.hand.wait(b.d.gpu, 1 + 2 * h),
        .both => try b.d.gpu.hand.wait(b.d.gpu, 2 + 2 * h),
    }
    try br.experts(b, m, p, li, landing(b, c, p, h));
    try br.finish(b, m, p, li);
}
