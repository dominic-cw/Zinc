//! Prefill's indexer selection on the GPU (matvec.cu k_pf_score, k_pf_topk): each
//! attention layer's f32 index keys stay in VRAM across a prompt's chunks (and slices, as
//! pf_attn's K/V do); a chunk's normed, roped index queries go up and its groups [n][kb] stay
//! on the device for pf_attn, or come down for the CPU's attend. Same sums and order as
//! indexer.selectChunk, so the CPU's groups to the bit. ZINC_PF_GSEL=0: the CPU selects.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const Config = @import("config.zig").Config;
const AttnState = @import("attn.zig").AttnState;
const State = @import("state.zig").State;
const math = @import("math.zig");
const Rows = @import("../kv/pages.zig").Rows;
const Ptr = hal.DevPtr;

const reserve: u64 = 300 << 20; // VRAM left free
/// Bytes of a sub-batch's scores (tests shrink it).
pub var s_bytes: usize = 64 << 20;

pub const PfSel = struct {
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    lix: []i32, // model layer -> attention layer, or -1
    keys: []Ptr, // each attention layer's [cap/gsz][D] f32
    have: []usize, // groups up, each layer
    last: []f32, // each layer's last key up (a rewind changes it)
    cap: usize,
    n_cap: usize,
    tb: usize, // tokens a sub-batch
    iq: Ptr = 0, // [n_cap][(ih+1) D]
    s: Ptr = 0, // [tb][cap/gsz]
    sel: Ptr = 0, // [n_cap][kb]
    f: [2]hal.Func = @splat(null),
    f_idx: hal.Func = null, // k_pf_idxprep
    f_grp: hal.Func = null, // k_pf_grp
    ih: usize,
    D: usize,
    gsz: usize,
    kb: usize,
    owner: ?*const anyopaque = null,

    /// Whether the GPU picks prefill's groups (ZINC_PF_GSEL=0: the CPU does).
    pub fn on() bool {
        return if (std.c.getenv("ZINC_PF_GSEL")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    }

    /// Chunk-layers selected here (tests check the path ran).
    pub var calls: usize = 0;

    fn groupsCap(c: *const Config, cap: usize) usize {
        return std.mem.alignForward(usize, cap / c.idx_group + 1, 64);
    }

    fn subBatch(c: *const Config, cap: usize, n: usize) usize {
        return std.math.clamp(s_bytes / (4 * groupsCap(c, cap)) / 64 * 64, 64, std.mem.alignForward(usize, n, 64));
    }

    /// VRAM for `cap` tokens of context in chunks of n.
    pub fn bytes(c: *const Config, n_attn: usize, cap: usize, n: usize) u64 {
        const G = groupsCap(c, cap);
        const tb = subBatch(c, cap, n);
        const kb = c.idx_budget / c.idx_group;
        return n_attn * G * c.idx_head_dim * 4 + n * (c.idx_heads + 1) * c.idx_head_dim * 4 + tb * G * 4 + n * kb * 4;
    }

    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, cap: usize, n: usize) !?*PfSel {
        if (!on()) return null;
        var n_attn: usize = 0;
        for (c.layer_kinds) |k| n_attn += @intFromBool(k == .indexed_attention);
        if (n_attn == 0 or c.idx_budget / c.idx_group > 1 << 16) return null;
        const need = bytes(c, n_attn, cap, n);
        if (need + reserve > @import("placement.zig").avail(gpu)) {
            // the adaptive VRAM planner may give cache VRAM back (as for prefill's expert ring)
            const p = @import("xpf.zig").planner orelse return null;
            if (p(need, need) < need) return null;
        }
        var f: [2]hal.Func = undefined;
        for (&f, [_][*:0]const u8{ "k_pf_score", "k_pf_topk" }) |*p, name| p.* = gpu.func(name) catch return null;
        const x = try gpa.create(PfSel);
        x.* = .{ .gpa = gpa, .gpu = gpu, .lix = &.{}, .keys = &.{}, .have = &.{}, .last = &.{}, .cap = cap, .n_cap = n, .tb = subBatch(c, cap, n), .f = f, .f_idx = gpu.func("k_pf_idxprep") catch null, .f_grp = gpu.func("k_pf_grp") catch null, .ih = c.idx_heads, .D = c.idx_head_dim, .gsz = c.idx_group, .kb = c.idx_budget / c.idx_group };
        errdefer x.deinit();
        x.lix = try gpa.alloc(i32, c.layer_kinds.len);
        var i: i32 = 0;
        for (c.layer_kinds, x.lix) |k, *l| {
            l.* = if (k == .indexed_attention) i else -1;
            i += @intFromBool(k == .indexed_attention);
        }
        x.keys = try gpa.alloc(Ptr, n_attn);
        @memset(x.keys, 0);
        x.have = try gpa.alloc(usize, n_attn);
        @memset(x.have, 0);
        x.last = try gpa.alloc(f32, n_attn * x.D);
        const G = groupsCap(c, cap);
        for (x.keys) |*p| p.* = try B.allocFor(.prefill, G * x.D * 4);
        x.iq = try B.allocFor(.prefill, n * (x.ih + 1) * x.D * 4);
        x.s = try B.allocFor(.prefill, x.tb * G * 4);
        x.sel = try B.allocFor(.prefill, n * x.kb * 4);
        return x;
    }

    pub fn deinit(x: *PfSel) void {
        B.syncStream(x.gpu.stream) catch {};
        for (x.keys) |p| if (p != 0) B.free(p);
        for ([_]Ptr{ x.iq, x.s, x.sel }) |p| if (p != 0) B.free(p);
        x.gpa.free(x.lix);
        x.gpa.free(x.keys);
        x.gpa.free(x.have);
        x.gpa.free(x.last);
        x.gpa.destroy(x);
    }

    /// slot's copy if it is st's and big enough (its keys checked), else a new one or null.
    pub fn take(slot: *?*PfSel, gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, st: *const anyopaque, cap: usize, n: usize) !?*PfSel {
        if (slot.*) |x| {
            if (x.serves(st, gpu, cap, n)) return x;
            x.deinit();
            slot.* = null;
        }
        const x = try init(gpa, gpu, c, cap, n) orelse return null;
        x.owner = st;
        slot.* = x;
        return x;
    }

    fn serves(x: *const PfSel, st: *const anyopaque, gpu: *const Gpu, cap: usize, n: usize) bool {
        return x.owner == st and x.cap >= cap and x.n_cap >= n and x.gpu == gpu;
    }

    /// VRAM take() has yet to get: null when off or slot's copy serves (nothing made),
    /// else a new one less the old it frees first (0 when the old was larger).
    pub fn takeBytes(slot: ?*const PfSel, st: *const anyopaque, gpu: *const Gpu, c: *const Config, n_attn: usize, cap: usize, n: usize) ?u64 {
        if (!on() or n_attn == 0 or c.idx_budget / c.idx_group > 1 << 16) return null;
        const new = bytes(c, n_attn, cap, n);
        const x = slot orelse return new;
        return if (x.serves(st, gpu, cap, n)) null else new -| bytes(c, n_attn, x.cap, x.n_cap);
    }

    pub fn has(x: *const PfSel, li: usize) bool {
        return li < x.lix.len and x.lix[li] >= 0;
    }

    /// Layer li's keys on the device up to the host's: those past the last still standing.
    fn keysUp(x: *PfSel, ix: usize, g: *const Rows) !void {
        const D = x.D;
        var h = @min(x.have[ix], g.len);
        if (h > 0 and !std.mem.eql(u8, g.row(h - 1), std.mem.sliceAsBytes(x.last[ix * D ..][0..D]))) h = 0;
        var t = h;
        while (t < g.len) {
            const end = @min(g.len, ((t >> g.shift) + 1) << g.shift);
            try B.upload(x.keys[ix] + t * D * 4, g.row(t).ptr[0 .. (end - t) * D * 4], x.gpu.stream);
            t = end;
        }
        x.have[ix] = g.len;
        if (g.len > 0) @memcpy(std.mem.sliceAsBytes(x.last[ix * D ..][0..D]), g.row(g.len - 1));
    }

    /// Groups of tokens [from, from + cnt) of a prepared chunk (attn.chunkPrep) of n at p0
    /// into the device's sel rows from..; iq the chunk's rows ((ih+1) D floats each).
    pub fn select(x: *PfSel, li: usize, groups: *const Rows, p0: usize, n: usize, iq: []const f32, from: usize, cnt: usize) !void {
        const ix: usize = @intCast(x.lix[li]);
        std.debug.assert(n <= x.n_cap and p0 + n <= x.cap and from + cnt <= n);
        calls += 1;
        const gpu = x.gpu;
        try gpu.segEnd();
        try x.keysUp(ix, groups);
        const id = (x.ih + 1) * x.D;
        try B.upload(x.iq + from * id * 4, std.mem.sliceAsBytes(iq[from * id ..][0 .. cnt * id]), gpu.stream);
        try x.launchSelect(ix, p0, from, cnt);
    }

    fn launchSelect(x: *PfSel, ix: usize, p0: usize, from: usize, cnt: usize) !void {
        const gpu = x.gpu;
        const id = (x.ih + 1) * x.D;
        const G = groupsCap0(x);
        var t0: usize = 0;
        while (t0 < cnt) : (t0 += x.tb) {
            const nt = @min(x.tb, cnt - t0);
            const pos0 = p0 + from + t0;
            const gt: u32 = @intCast((pos0 + nt) / x.gsz); // groups the last token sees
            var q = x.iq + (from + t0) * id * 4;
            var stride: u32 = @intCast(id);
            var keys = x.keys[ix];
            var s = x.s;
            var ld: u32 = @intCast(G);
            var first: u32 = @intCast(pos0);
            var nn: u32 = @intCast(nt);
            var gs: u32 = @intCast(x.gsz);
            var kb: u32 = @intCast(x.kb);
            var ih: u32 = @intCast(x.ih);
            var D: u32 = @intCast(x.D);
            var inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(x.D)));
            if (gt > kb) {
                var p1 = [_]?*anyopaque{ &q, &stride, &keys, &s, &ld, &first, &nn, &gs, &kb, &ih, &D, &inv };
                try gpu.launch(x.f[0], .{ (gt + 63) / 64, (nn + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, &p1);
            }
            var se = x.sel + (from + t0) * x.kb * 4;
            var p2 = [_]?*anyopaque{ &s, &ld, &se, &first, &gs, &kb };
            try gpu.launch(x.f[1], .{ nn, 1, 1 }, .{ 1024, 1, 1 }, 0, &p2);
        }
    }

    pub fn canGpuPrep(x: *const PfSel, rot: usize) bool {
        return x.f_idx != null and x.f_grp != null and !hal.metal and x.D <= 256 and rot <= x.D;
    }

    pub const GpuPrepInfo = struct { t_cur: usize, n_full: usize, g_base: usize, completed_tail: bool };

    /// GPU indexer prep + selection directly from device b.pi (no iq host round-trip).
    /// Leaves host AttnState untouched until fetchGroupsHost commits the chunk.
    pub fn prepAndSelectDev(
        x: *PfSel,
        li: usize,
        as: *const AttnState,
        p0: usize,
        n: usize,
        pi: Ptr,
        tab_dev: Ptr,
        iq_nrm_dev: Ptr,
        ik_nrm_dev: Ptr,
        iq_norm: []const f32,
        ik_norm: []const f32,
        rot_in: u32,
        eps_in: f32,
        st: *State,
        tmp_pi: []f32,
    ) !GpuPrepInfo {
        const ix: usize = @intCast(x.lix[li]);
        std.debug.assert(n <= x.n_cap and p0 + n <= x.cap);
        calls += 1;
        const gpu = x.gpu;
        try gpu.segEnd();
        try B.upload(iq_nrm_dev, std.mem.sliceAsBytes(iq_norm[0..x.D]), gpu.stream);
        try B.upload(ik_nrm_dev, std.mem.sliceAsBytes(ik_norm[0..x.D]), gpu.stream);
        {
            var p_pi = pi;
            var p_tb = tab_dev;
            var p_iqn = iq_nrm_dev;
            var p_iq = x.iq;
            var ih: u32 = @intCast(x.ih);
            var D: u32 = @intCast(x.D);
            var rot = rot_in;
            var eps = eps_in;
            var pa = [_]?*anyopaque{ &p_pi, &p_tb, &p_iqn, &p_iq, &ih, &D, &rot, &eps };
            try gpu.launch(x.f_idx.?, .{ @intCast(n), ih, 1 }, .{ @intCast(@min(256, x.D)), 1, 1 }, 0, &pa);
        }
        try x.keysUp(ix, &as.groups);
        var t_cur: usize = 0;
        var g_base = as.groups.len;
        var completed_tail = false;
        if (as.tail_n > 0 and as.tail_n + n >= x.gsz) {
            const take_n = x.gsz - as.tail_n;
            const id = (x.ih + 1) * x.D;
            var tail_buf: [256]f32 = undefined;
            const tb = tail_buf[0..x.D];
            @memcpy(tb, as.tail[0..x.D]);
            try gpu.get(tmp_pi[0 .. take_n * id], pi);
            for (0..take_n) |dt| {
                for (tb, tmp_pi[dt * id + x.ih * x.D ..][0..x.D]) |*dst, kv| dst.* += kv;
            }
            const inv_g = 1.0 / @as(f32, @floatFromInt(x.gsz));
            for (tb) |*v| v.* *= inv_g;
            math.rmsNorm(tb, ik_norm, eps_in);
            st.ropeAt(as.tail_pos3, st.cos2, st.sin2);
            math.rotate(tb[0..rot_in], st.cos2, st.sin2);
            try B.upload(x.keys[ix] + g_base * x.D * 4, std.mem.sliceAsBytes(tb), gpu.stream);
            g_base += 1;
            x.have[ix] = g_base;
            t_cur = take_n;
            completed_tail = true;
        }
        const n_full = if (as.tail_n > 0 and !completed_tail) 0 else (n - t_cur) / x.gsz;
        if (n_full > 0) {
            var p_pi = pi;
            var p_tb = tab_dev;
            var p_ikn = ik_nrm_dev;
            var p_keys = x.keys[ix] + g_base * x.D * 4;
            var tc: u32 = @intCast(t_cur);
            var ih: u32 = @intCast(x.ih);
            var D: u32 = @intCast(x.D);
            var rot = rot_in;
            var gsz: u32 = @intCast(x.gsz);
            var eps = eps_in;
            var pa = [_]?*anyopaque{ &p_pi, &p_tb, &p_ikn, &p_keys, &tc, &ih, &D, &rot, &gsz, &eps };
            try gpu.launch(x.f_grp.?, .{ @intCast(n_full), 1, 1 }, .{ @intCast(@min(256, x.D)), 1, 1 }, 0, &pa);
            x.have[ix] = g_base + n_full;
        }
        try x.launchSelect(ix, p0, 0, n);
        return .{ .t_cur = t_cur, .n_full = n_full, .g_base = g_base, .completed_tail = completed_tail };
    }

    /// Download compact new group keys (~32 KB for 4K tok) and any trailing tail (<gsz tokens) into host AttnState.
    /// What fetchGroupsHost brings down, copied to `to` instead (no wait): the new groups'
    /// keys, then the open group's rows of pi. groupsLand stores them.
    pub fn sendBytes(x: *const PfSel, n: usize, info: GpuPrepInfo) usize {
        const start = info.t_cur + info.n_full * x.gsz;
        return ((info.n_full + @intFromBool(info.completed_tail)) + (n -| start) * (x.ih + 1)) * x.D * 4;
    }
    pub fn groupsSend(x: *PfSel, li: usize, n: usize, pi: Ptr, info: GpuPrepInfo, to: Ptr) !void {
        const ix: usize = @intCast(x.lix[li]);
        const rb = x.D * 4;
        const keys = (info.n_full + @intFromBool(info.completed_tail)) * rb;
        try x.gpu.segEnd();
        if (keys > 0) try B.copy(to, x.keys[ix] + (info.g_base - @intFromBool(info.completed_tail)) * rb, keys, x.gpu.stream);
        const start = info.t_cur + info.n_full * x.gsz;
        if (start < n) try B.copy(to + keys, pi + start * (x.ih + 1) * rb, (n - start) * (x.ih + 1) * rb, x.gpu.stream);
    }
    /// The host's half of fetchGroupsHost, from groupsSend's bytes.
    pub fn groupsLand(x: *PfSel, li: usize, as: *AttnState, alloc: std.mem.Allocator, p0: usize, n: usize, st: *const State, info: GpuPrepInfo, from: [*]const u8) !void {
        const ix: usize = @intCast(x.lix[li]);
        const rb = x.D * 4;
        const n_new = info.n_full + @intFromBool(info.completed_tail);
        if (n_new > 0) {
            const base = info.g_base - @intFromBool(info.completed_tail);
            try as.groups.reserve(alloc, (base + n_new + as.groups.pageRows() - 1) >> as.groups.shift);
            errdefer as.groups.truncate(base);
            for (0..n_new) |_| _ = try as.groups.put(alloc, as.groups.len);
            for (0..n_new) |g| @memcpy(as.groups.rowMut(base + g).ptr[0..rb], from[g * rb ..][0..rb]);
            @memcpy(std.mem.sliceAsBytes(x.last[ix * x.D ..][0..x.D]), as.groups.row(as.groups.len - 1));
        }
        if (info.completed_tail) {
            @memset(as.tail, 0.0);
            as.tail_n = 0;
        }
        const start = info.t_cur + info.n_full * x.gsz;
        if (start < n) {
            const open: [*]align(1) const f32 = @ptrCast(from + n_new * rb);
            if (as.tail_n == 0) as.tail_pos3 = st.pos3(p0 + start);
            for (0..n - start) |t| {
                for (as.tail, open[(t * (x.ih + 1) + x.ih) * x.D ..][0..x.D]) |*dst, v| dst.* += v;
                as.tail_n += 1;
            }
        }
    }

    pub fn fetchGroupsHost(
        x: *PfSel,
        li: usize,
        as: *AttnState,
        alloc: std.mem.Allocator,
        p0: usize,
        n: usize,
        pi: Ptr,
        st: *const State,
        info: GpuPrepInfo,
        tmp_pi: []f32,
    ) !void {
        const ix: usize = @intCast(x.lix[li]);
        const n_new = info.n_full + @intFromBool(info.completed_tail);
        if (n_new > 0) {
            try x.gpu.segEnd();
            try B.syncStream(x.gpu.stream);
            const dl_base = info.g_base - @intFromBool(info.completed_tail);
            // claim room first; a failure leaves the host groups and tail untouched
            try as.groups.reserve(alloc, (dl_base + n_new + as.groups.pageRows() - 1) >> as.groups.shift);
            errdefer as.groups.truncate(dl_base);
            for (0..n_new) |_| _ = try as.groups.put(alloc, as.groups.len);
            const rb = x.D * 4;
            var g: usize = 0;
            while (g < n_new) {
                const row_i = dl_base + g;
                const end = @min(dl_base + n_new, ((row_i >> as.groups.shift) + 1) << as.groups.shift);
                const cnt = end - row_i;
                try B.download(as.groups.rowMut(row_i).ptr[0 .. cnt * rb], x.keys[ix] + row_i * rb, x.gpu.stream);
                g += cnt;
            }
            try B.syncStream(x.gpu.stream);
            @memcpy(std.mem.sliceAsBytes(x.last[ix * x.D ..][0..x.D]), as.groups.row(as.groups.len - 1));
        }
        if (info.completed_tail) {
            @memset(as.tail, 0.0);
            as.tail_n = 0;
        }
        const rem_start = info.t_cur + info.n_full * x.gsz;
        if (rem_start < n) {
            const rem = n - rem_start;
            const id = (x.ih + 1) * x.D;
            try x.gpu.get(tmp_pi[0 .. rem * id], pi + rem_start * id * 4);
            if (as.tail_n == 0) as.tail_pos3 = st.pos3(p0 + rem_start);
            for (0..rem) |dt| {
                for (as.tail, tmp_pi[dt * id + x.ih * x.D ..][0..x.D]) |*dst, kv| dst.* += kv;
                as.tail_n += 1;
            }
        }
    }

    fn groupsCap0(x: *const PfSel) usize {
        return std.mem.alignForward(usize, x.cap / x.gsz + 1, 64);
    }

    /// The device's sel rows [from, from + cnt) as a pointer (pf_attn reads them there).
    pub fn rows(x: *const PfSel, from: usize) Ptr {
        return x.sel + from * x.kb * 4;
    }

    /// sel rows [from, from + cnt) down into out (waits for the GPU).
    pub fn get(x: *PfSel, out: []u32, from: usize, cnt: usize) !void {
        try x.gpu.get(@ptrCast(out[from * x.kb ..][0 .. cnt * x.kb]), x.rows(from));
    }

    /// attn.chunkBy's picker: the whole chunk here, its groups down.
    pub fn chunkSel(x: *PfSel, li: usize, groups: *const Rows, p0: usize, n: usize, iq: []const f32, sel: []u32) !void {
        try x.select(li, groups, p0, n, iq, 0, n);
        try x.get(sel, 0, n);
    }
};
