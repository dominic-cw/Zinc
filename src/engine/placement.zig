//! Where the weights and caches go, decided once from free VRAM, free RAM and the model's
//! sizes. VRAM, in order: the int8 trunk, the MTP head's matrices and mirror (asked for:
//! they take mirror tokens), the GPU attention mirror for 16K tokens, the head's routed
//! experts when asked for (one resident layer, ~0.4 GiB, before the mirror's rest, but
//! only after a minimum expert cache is reserved beside the 16K: below that they stay
//! on the host), the mirror for the rest of the working context, the trunk's upgrade (bf16 > tiered > int8; real-model
//! KL vs bf16 ~0.001 / 0.0167 / 0.027), then the experts: the cache up to cache_first slots
//! a layer, past that whole layers resident. RAM: the experts' copy, the session slots, the PLE cache.
//! The adaptive runtime (xadapt: a budget as VRAM frees) may grow 1-7 slots a layer in
//! 64 MB grains (Want.adaptive); the startup plan and every other caller keep min_slots
//! in 256 MB steps. That exception is unmeasured on the real model (`zn bench xcache`).
//! --ctx is a cap, not a reservation: everything is sized for min(ctx, working).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

pub const Tier = enum { int8, tiered, bf16 };
const MiB = 1 << 20;
const GiB = 1 << 30;

/// VRAM kept free for the desktop and scratch (above offload's 512 MB upload reserve).
pub const headroom: u64 = 700 * MiB;
/// RAM kept free for the rest of the system.
pub const ram_margin: u64 = 4 * GiB;
/// Free RAM the experts' copy leaves. Smaller than ram_margin: file-mapped experts in use
/// take the same RAM as page cache, and the copy drops the file's cached pages as it goes.
pub const copy_margin: u64 = 2 * GiB;
/// Fewer expert-cache slots a layer than this serve too little to pay (3-4 measured no
/// speedup with the old LRU, docs/21; `zn bench xcache` puts 8 at ~20% of expert uses).
/// The adaptive runtime alone (Want.adaptive) may use 1-7: it grows from 0 as VRAM frees
/// and shrinks again in one poll, so a few slots beat none while VRAM is transiently low.
/// Unmeasured on the real model: `zn bench xcache` should price 1-7 slots before any default changes.
pub const min_slots = 8;
/// Slots a layer the cache fills before whole layers go resident: a layer's last experts
/// serve little (docs/09: the busiest 25% take 81% of a document's choices), while a
/// resident layer also skips its CPU handoff.
pub const cache_first = 96;

/// Whole resident layers for `slots` expert slots of VRAM (the rest is the cache).
pub fn residentFor(slots: u64, layers: usize, experts: usize, first: usize) usize {
    if (slots >= layers * experts) return layers;
    const cf = @min(first, experts - 1);
    if (slots <= cf * layers) return 0;
    return @intCast(@min(layers, (slots - cf * layers) / (experts - cf)));
}
/// Context the attention mirror gets before the trunk goes above int8.
pub const mirror_first = 16384;
/// Context the plan sizes for when --ctx is larger: longer conversations put mirror layers
/// on the CPU (attn_fit) and their KV grows in pages as it goes. The mirror itself is
/// sized for `need` (gen) or the working context, and grown on demand in attn_dev.
pub const working = 32768;

pub const Sizes = struct {
    trunk: [3]u64, // VRAM by Tier
    mirror_tok: u64, // attention mirror bytes a token, all attention layers
    mirror_tok_i8: u64 = 0, // the same in int8 KV (0: sizes as bf16)
    mirror_tok_nv4: u64 = 0, // the same in nvfp4 KV (0: sizes as bf16)
    mirror_align: usize = 8, // the mirror's capacity rounds up to this many tokens
    mtp_dense: u64, // the MTP head's int8 matrices
    mtp_tok: u64, // its one-layer mirror a token
    mtp_tok_i8: u64 = 0, // the same in int8 KV (0: the head's mirror stays bf16)
    mtp_tok_nv4: u64 = 0, // the same in nvfp4 KV (0: the head's mirror stays bf16)
    mtp_experts: u64 = 0, // its routed experts as one resident layer (mtp_x.zig)
    slot: u64, // an expert in the VRAM cache
    layers: usize,
    experts: usize,
    experts_file: u64,
    conv_tok: u64, // a conversation's RAM a token (KV)
    conv_fixed: u64, // and its recurrent state (twice)
    keys_tok: u64 = 0, // every attention layer's f32 index keys (and scores) a token
    gather: u64 = 0, // prefill's gathered K/V, VRAM (and as much pageable RAM staging)
};

/// Past the working context the mirror wants every layer's index keys at --ctx (docs/35:
/// keys-only layers): taken from the experts' share when a conversation gets there
/// (attn_dev's lazy grant), or at startup with --long-reserve.
pub fn keysGrant(z: Sizes, ctx: usize) u64 {
    return (@as(u64, ctx) +| 2048) *| z.keys_tok; // saturates: a config's ctx may be anything
}

/// Qwen4-35B-A3B from real-model runs: trunk 4.31 GiB bf16 / 3.46 tiered / 2.21 int8;
/// 10 attention layers of 2 KV heads x 256 (BF16) plus index keys (128 dims a 4-token
/// group, assumed); 40 layers x 256 experts of 1,359,872 B in VRAM (BP3/Q4 tiles); 12.97 GiB of
/// bitplane experts; ~60 MiB of GDN state.
pub const qwen4: Sizes = .{
    .trunk = .{ 2263 * MiB, 3543 * MiB, 4413 * MiB },
    .mirror_tok = 10 * (2048 + 128),
    .mirror_tok_i8 = 10 * (1152 + 128),
    .mirror_tok_nv4 = 10 * (640 + 128),
    .mirror_align = 32,
    .mtp_dense = 70 * MiB + 66 * MiB, // + the 32K draft vocabulary's lm_head rows
    .mtp_tok = 2048 + 128,
    .mtp_tok_i8 = 1152 + 128,
    .mtp_tok_nv4 = 640 + 128,
    .mtp_experts = 256 * 1_622_016,
    .slot = 1_359_872,
    .layers = 40,
    .experts = 256,
    .experts_file = 13281 * MiB,
    .conv_tok = 10 * 2048,
    .conv_fixed = 120 * MiB,
    .keys_tok = 10 * 128 + 1,
    .gather = 512 * MiB,
};

pub const Want = struct {
    ctx: usize = 1 << 20,
    sessions: usize = 1,
    mtp: bool = false,
    dflash: u64 = 0, // the DFlash2 drafter's VRAM (gen --dflash; 0: none)
    gpu_attn: bool = true,
    trunk: enum { auto, bf16, q8 } = .auto, // ZINC_GPU_WEIGHTS
    xcache_mb: ?u64 = null, // ZINC_XCACHE_MB pins it
    xres_layers: ?usize = null, // ZINC_XRES_LAYERS pins it
    experts_ram: ?bool = null, // ZINC_EXPERTS_RAM
    ple: u64 = 0, // what the PLE cache would hold (0: none)
    need: ?usize = null, // the context this run can reach (gen): the mirror past it goes to experts
    long_reserve: bool = false, // --long-reserve / ZINC_LONG_RESERVE=1: keys and gather at startup
    kv: enum { bf16, nvfp4, int8 } = .bf16, // the KV codec the mirror is sized for (--kv)
    borrow: bool = false, // the cache may hold the mirror's unbuilt room (xadapt.borrow)
    adaptive: bool = false, // xadapt's runtime budgets: 1-7 slots a layer, 64 MB grains (never the startup plan)
    keep: ?u64 = null, // VRAM left free for other programs (keepSet): planned as if taken
    xcache_max: ?u64 = null, // most VRAM the routed experts hold, slots and resident layers (cacheMax)

    pub fn fromEnv(w: Want) Want {
        var o = w;
        if (o.keep == null) o.keep = envMiB("ZINC_VRAM_KEEP_MB");
        if (o.xcache_max == null) o.xcache_max = envMiB("ZINC_XCACHE_MAX_MB");
        if (env("ZINC_GPU_WEIGHTS")) |v| o.trunk = if (std.mem.eql(u8, v, "bf16")) .bf16 else if (std.mem.eql(u8, v, "q8")) .q8 else .auto;
        if (env("ZINC_XCACHE_MB")) |v| o.xcache_mb = std.fmt.parseInt(u64, v, 10) catch 0;
        if (env("ZINC_XRES_LAYERS")) |v| o.xres_layers = std.fmt.parseInt(usize, v, 10) catch 0;
        if (env("ZINC_EXPERTS_RAM")) |v| o.experts_ram = !std.mem.eql(u8, v, "0");
        if (env("ZINC_GPU_ATTN")) |v| o.gpu_attn = !std.mem.eql(u8, v, "0");
        if (env("ZINC_LONG_RESERVE")) |v| o.long_reserve = !std.mem.eql(u8, v, "0");
        if (env("ZINC_MIRROR_BORROW")) |v| o.borrow = !std.mem.eql(u8, v, "0");
        if (env("ZINC_KV")) |s| {
            if (std.mem.eql(u8, s, "int8")) o.kv = .int8 else if (std.mem.eql(u8, s, "nvfp4")) o.kv = .nvfp4;
        }
        return o;
    }
};

fn env(name: [*:0]const u8) ?[]const u8 {
    return if (libc.getenv(name)) |v| std.mem.span(v) else null;
}

/// A size in MiB ("3072"; "3G" too), bytes; null if unset or unreadable.
fn envMiB(name: [*:0]const u8) ?u64 {
    return parseSize(env(name) orelse return null);
}

/// VRAM the operator keeps free for other programs (issue 74), null: unset. serve resolves
/// --vram-keep, ZINC_VRAM_KEEP_MB and config.json's vram_keep_mib into want.keep; other
/// commands read the environment. Set, it is the runtime margin (xadapt.keepFor) and
/// everything sized at start plans around it as if another program held it.
pub fn keepSet() ?u64 {
    return want.keep orelse envMiB("ZINC_VRAM_KEEP_MB");
}

/// keepSet, 0 when unset: what start-time sizing takes off free VRAM.
pub fn keepBytes() u64 {
    return keepSet() orelse 0;
}

/// Free VRAM past keepBytes, used by prefill and decode planners alike.
pub fn avail(gpu: *const @import("gpu.zig").Gpu) u64 {
    return gpu.freeVram() -| keepBytes();
}

/// Most VRAM the routed experts may hold, the cache's slots and resident layers together
/// (--expert-cache-max, ZINC_XCACHE_MAX_MB, config's expert_cache_max_mib), null: no cap.
pub fn cacheMax() ?u64 {
    return want.xcache_max orelse envMiB("ZINC_XCACHE_MAX_MB");
}

pub const Plan = struct {
    vram: ?u64 = null, // free at planning; null: no GPU
    keep: u64 = 0, // of it, left for other programs (Want.keep)
    xcache_max: ?u64 = null, // the experts' VRAM cap (Want.xcache_max)
    ram: ?u64 = null, // null: unknown
    tier: Tier = .int8,
    trunk_bytes: u64 = 0,
    trunk_fits: bool = true,
    attn_cap: usize = 0, // tokens the mirror may hold
    attn_bytes: u64 = 0,
    attn_full: bool = false, // covers the working context
    gather_bytes: u64 = 0, // prefill's gathered K/V past the working context
    ctx: usize = 0, // the cap (--ctx)
    mtp_bytes: u64 = 0, // the head's matrices and mirror, and its experts if mtp_x
    mtp_x: bool = false, // the head's experts in VRAM (drafts never wait on the CPU)
    dflash_bytes: u64 = 0, // the DFlash2 drafter's (0: none, or no room)
    mtp_cap: usize = 0, // tokens the head's mirror holds (its own, not attn_cap)
    xres_layers: usize = 0, // layers with every expert in VRAM (no CPU experts)
    xres_bytes: u64 = 0,
    xcache_mb: u64 = 0,
    xcache_slots: usize = 0, // a layer
    xcache_total: usize = 0, // every layer's slots (xcache_slots x rest)
    xcache_pinned: bool = false,
    experts_ram: bool = false,
    session_bytes: u64 = 0,
    ple_bytes: u64 = 0,
    experts_tier: u64 = 0, // not all in RAM: bytes of the hottest experts kept (xtier.zig)
    experts_bytes: u64 = 0, // the experts file
};

/// The mirror's capacity once it holds `n` tokens (attn_dev's growth rule).
pub fn mirrorCap(n: usize, al: usize) usize {
    return std.mem.alignForward(usize, n + @max(1024, n / 4), al);
}

pub fn plan(z: Sizes, free_vram: ?u64, free_ram: ?u64, w: Want) Plan {
    var p: Plan = .{ .vram = free_vram, .ram = free_ram, .ctx = w.ctx };
    if (free_vram) |v| vram(&p, z, v, w);
    if (free_ram) |r| ram(&p, z, r, w);
    return p;
}

fn vram(p: *Plan, z: Sizes, free_vram: u64, w: Want) void {
    // the operator's keep is planned as if another program held it (zn started second)
    p.keep = w.keep orelse 0;
    p.xcache_max = w.xcache_max;
    const v = free_vram -| p.keep;
    // the mirror for the first 16K tokens comes before the trunk's upgrade (CPU attention
    // at 8K measured 37 tok/s against 50 on the GPU), the rest of the context after it.
    // The mirror is sized in the session's KV codec (--kv int8: fewer bytes a token).
    const mtok: u64 = switch (w.kv) {
        .int8 => if (z.mirror_tok_i8 > 0) z.mirror_tok_i8 else z.mirror_tok,
        .nvfp4 => if (z.mirror_tok_nv4 > 0) z.mirror_tok_nv4 else z.mirror_tok,
        .bf16 => z.mirror_tok,
    };
    const mirror = w.gpu_attn and mtok > 0;
    const ctx = @min(w.ctx, working);
    const first: u64 = if (mirror) mirrorCap(@min(ctx, mirror_first), z.mirror_align) * mtok else 0;
    const fits = struct {
        fn f(trunk: u64, more: u64, free: u64) bool {
            return trunk + headroom + more <= free;
        }
    }.f;
    p.tier = switch (w.trunk) {
        .bf16 => .bf16,
        .q8 => if (fits(z.trunk[1], first, v)) .tiered else .int8,
        .auto => .int8,
    };
    p.trunk_bytes = z.trunk[@backingInt(p.tier)];
    p.trunk_fits = p.trunk_bytes + headroom <= v;
    var left = v -| (p.trunk_bytes + headroom);
    // the MTP head's matrices and mirror before the main mirror, even short of 16K tokens:
    // drafting on the host measured 9.12 ms a draft on 8 GB (half a plain step)
    const mtp_tok: u64 = switch (w.kv) {
        .int8 => if (z.mtp_tok_i8 > 0) z.mtp_tok_i8 else z.mtp_tok,
        .nvfp4 => if (z.mtp_tok_nv4 > 0) z.mtp_tok_nv4 else z.mtp_tok,
        .bf16 => z.mtp_tok,
    };
    const mtp_m: u64 = z.mtp_dense + mirrorCap(ctx, z.mirror_align) * mtp_tok;
    if (w.mtp and mtp_m <= left) {
        p.mtp_bytes = mtp_m;
        p.mtp_cap = mirrorCap(ctx, z.mirror_align);
        left -= mtp_m;
    }
    if (mirror) {
        // The head's experts (when the MTP head is asked for) come before the mirror's
        // rest, but never at the cost of the expert cache's floor: on 8 GB that floor
        // is most of what main left the cache, so the experts stay on host there until
        // a real-model measurement says the draft saving beats the cache. They fit
        // when, beside the mirror's first 16K, `floor` bytes remain for the cache
        // (min_slots a layer, rounded up to split's 256 MB step; 0 when pinned smaller).
        // The mirror's rest likewise stops at the floor (past the first 16K): with the
        // head asked for, split still gets its minimum cache on 8 GB; the mirror cap
        // then falls short of mirrorCap(working) but stays past the working tokens.
        const first_m = first;
        const step: u64 = 256 * MiB; // split's cache step
        const floor: u64 = if (w.xcache_mb) |mb| @min(mb * MiB, step) else blk: {
            const need = @as(u64, min_slots) * z.slot * z.layers;
            break :blk if (need == 0) 0 else (std.math.divCeil(u64, need, step) catch 1) * step;
        };
        if (w.mtp and p.mtp_bytes > 0 and z.mtp_experts > 0 and z.mtp_experts <= left -| first_m -| floor) {
            p.mtp_bytes += z.mtp_experts;
            p.mtp_x = true;
            left -= z.mtp_experts;
        }
        const full = mirrorCap(@min(ctx, w.need orelse ctx), z.mirror_align);
        const mroom = if (w.mtp and p.mtp_bytes > 0 and !w.borrow and w.need == null) @max(left -| floor, @min(left, first_m)) else left;
        p.attn_cap = @min(full, std.mem.alignBackward(usize, @intCast(mroom / mtok), z.mirror_align));
        p.attn_full = p.attn_cap == full;
        p.attn_bytes = p.attn_cap * mtok;
        // borrowing (xadapt): the cache may hold the mirror's unbuilt room, so only
        // `need` tokens are reserved; past them the mirror takes its room back.
        // Its first 16K of mirror comes first: if the head's experts fit beside
        // that alone (and the cache floor), they were taken above.
        if (w.borrow and w.need == null) {
            const keep = mirrorCap(@min(ctx, mirror_first), z.mirror_align) * mtok;
            const room = @min(p.attn_bytes, keep);
            left -= room;
            p.attn_bytes = room;
        } else {
            left -= p.attn_bytes;
        }
    } else if (p.mtp_bytes > 0 and z.mtp_experts > 0 and z.mtp_experts <= left) {
        p.mtp_bytes += z.mtp_experts;
        p.mtp_x = true;
        left -= z.mtp_experts;
    }
    if (w.dflash > 0 and w.dflash <= left) {
        p.dflash_bytes = w.dflash;
        left -= w.dflash;
    }
    // with --long-reserve, a longer cap's index keys and gathered K/V before the experts
    // (else taken when a conversation passes the working context: attn_dev, pf_attn)
    if (mirror and w.ctx > working and w.long_reserve) {
        const k = @min(left + p.attn_bytes, keysGrant(z, w.ctx)) -| p.attn_bytes;
        p.attn_bytes += k;
        p.gather_bytes = @min(left - k, z.gather);
        left -= k + p.gather_bytes;
    }
    var wc = w; // the cap bounds pinned layers and a pinned cache too (as devstep builds them)
    if (w.xcache_max) |c| {
        const per = z.slot * z.experts;
        if (w.xres_layers) |n| wc.xres_layers = if (per == 0) n else @min(n, c / per);
        if (w.xcache_mb) |mb| wc.xcache_mb = @min(mb, (c -| (wc.xres_layers orelse 0) * per) / MiB);
    }
    const e = split(z, @min(left, w.xcache_max orelse left), wc);
    p.xres_layers = e.layers;
    p.xres_bytes = e.layers * z.slot * z.experts;
    p.xcache_mb = e.cache_mb;
    p.xcache_slots = e.slots;
    p.xcache_pinned = w.xcache_mb != null;
    p.xcache_total = e.slots * (z.layers -| e.layers);
}

pub const Split = struct { layers: usize = 0, cache_mb: u64 = 0, slots: usize = 0 };

/// `left` bytes between resident layers and the cache's slots (the startup plan, and
/// xadapt.zig as VRAM comes and goes): the cache first (the busiest experts of every
/// layer), whole layers past cache_first.
pub fn split(z: Sizes, left_: u64, w: Want) Split {
    var left = left_;
    var r: Split = .{};
    const per = z.slot * z.experts;
    var auto_res = if (per == 0 or w.xcache_mb != null) 0 else @min(left / per, residentFor(left / @max(1, z.slot), z.layers, z.experts, cache_first));
    // (cache-first is residentFor's job: layers only past cache_first slots a layer;
    // a second guard here was a no-op for >96-expert models, so it is gone.)
    // the cache goes in 256 MB steps: a layer back to it while that leaves it under cache_first a layer
    while (auto_res > 0 and auto_res < z.layers) : (auto_res -= 1) {
        const rest = z.layers - auto_res;
        const mb = @min(left - auto_res * per, z.slot * rest * z.experts) / MiB / 256 * 256;
        if (mb * MiB / z.slot / rest >= @min(cache_first, z.experts - 1)) break;
    }
    r.layers = @min(z.layers, w.xres_layers orelse auto_res);
    left -|= r.layers * per;
    if (w.xcache_mb) |mb| {
        r.cache_mb = mb;
    } else {
        const rest = z.layers - r.layers;
        // adaptive only: fine grains first (64 MB steps, down to a single slot a layer, so a
        // freeing of a few hundred MB grows some slots), then 256 MB steps past cache_first.
        // every other path: 256 MB steps and min_slots (main's measurement above).
        var mb: u64 = @min(left, z.slot * rest * z.experts) / MiB;
        const grain: u64 = if (w.adaptive and mb * MiB / @max(1, z.slot) / @max(1, rest) <= cache_first) 64 else 256;
        mb = mb / grain * grain;
        const slots = if (z.slot == 0 or rest == 0) 0 else mb * MiB / z.slot / rest;
        r.cache_mb = if (slots >= min_slots) mb else if (w.adaptive and slots >= 1 and r.layers == 0) mb else 0;
        // too little for a cache: whole layers, if one fits
        if (r.cache_mb == 0 and r.layers == 0 and w.xres_layers == null and per > 0) r.layers = @min(z.layers, left / per);
    }
    if (z.slot > 0 and z.layers > r.layers) r.slots = @intCast(@min(z.experts, r.cache_mb * MiB / z.slot / (z.layers - r.layers)));
    return r;
}

fn ram(p: *Plan, z: Sizes, r: u64, w: Want) void {
    p.experts_ram = w.experts_ram orelse (z.experts_file > 0 and z.experts_file + copy_margin <= r + ram_slack);
    const one = @min(w.ctx, working) * z.conv_tok + z.conv_fixed;
    p.experts_bytes = z.experts_file;
    if (!p.experts_ram and w.experts_ram == null) p.experts_tier = @import("xtier_plan.zig").tierBytes(z.experts_file, r, one);
    const left = r -| ram_margin -| (if (p.experts_ram) z.experts_file else p.experts_tier);
    // half the spare RAM, at least one working conversation, at most n of --ctx
    const most = (@as(u64, w.ctx) *| z.conv_tok +| z.conv_fixed) *| @max(1, w.sessions); // saturates (huge ctx)
    p.session_bytes = std.math.clamp(left / 2, one, @max(one, most));
    p.ple_bytes = @min(w.ple, left -| p.session_bytes);
}

/// The one startup line.
pub fn format(p: Plan, out: *std.Io.Writer) !void {
    try out.writeAll("zn: plan:");
    if (p.vram) |v| {
        try out.print(" VRAM {d:.1} GiB free", .{gib(v)});
        if (p.keep > 0) try out.print(" ({d} MiB of it kept for other programs)", .{p.keep / MiB});
        try out.print(": trunk {t} {d:.2} GiB{s}", .{ p.tier, gib(p.trunk_bytes), if (p.trunk_fits) "" else if (p.keep > 0) " (does not all fit beside what is kept free)" else " (does not all fit)" });
        if (p.attn_cap == 0) try out.writeAll(", attention on the CPU") else try out.print(", attention mirror {d}K tokens {d:.2} GiB{s}", .{ p.attn_cap / 1024, gib(p.attn_bytes), if (p.attn_full) "" else " (short of the working context)" });
        if (p.attn_cap > 0 and p.ctx > p.attn_cap) try out.print(" (longer: index keys alone for more layers, up to {d}K; {d:.2} GiB reserved)", .{ p.ctx / 1024, gib(p.attn_bytes + p.gather_bytes) });
        if (p.mtp_bytes > 0) try out.print(", MTP {d:.2} GiB{s}", .{ gib(p.mtp_bytes), if (p.mtp_x) " (its experts too)" else " (its experts on the host)" });
        if (p.dflash_bytes > 0) try out.print(", DFlash2 drafter {d:.2} GiB", .{gib(p.dflash_bytes)});
        if (p.xres_layers > 0) try out.print(", experts of {d} layer{s} resident {d:.2} GiB", .{ p.xres_layers, if (p.xres_layers == 1) "" else "s", gib(p.xres_bytes) });
        if (p.xcache_mb == 0) try out.writeAll(", no expert cache (0 slots/layer)") else try out.print(", expert cache {d} MB ({d} slots/layer, {d} total){s}", .{ p.xcache_mb, p.xcache_slots, p.xcache_total, if (p.xcache_pinned) " pinned" else "" });
        if (p.xcache_max) |m| try out.print(" (experts at most {d} MiB of VRAM)", .{m / MiB});
        try out.writeAll(";");
    }
    if (p.ram) |r| {
        try out.print(" RAM {d:.1} GiB free: experts {s}", .{ gib(r), if (p.experts_ram) "in RAM" else "file-mapped" });
        if (p.experts_tier > 0) try @import("xtier_plan.zig").formatTier(p.experts_tier, p.experts_bytes, out);
        try out.print(", sessions {d:.2} GiB", .{gib(p.session_bytes)});
        if (p.ple_bytes > 0) try out.print(", PLE cache {d:.2} GiB", .{gib(p.ple_bytes)});
    }
    try out.writeAll("\n");
}

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / GiB;
}

/// The plan's figures beside what is held, in the ledger's table (mem.zig).
pub fn planned(p: Plan) @import("../mem/mem.zig").Planned {
    const v = p.vram != null;
    const r = p.ram != null;
    return .{
        .trunk = if (v) p.trunk_bytes else null,
        .mtp = if (v and p.mtp_bytes + p.dflash_bytes > 0) p.mtp_bytes + p.dflash_bytes else null,
        .mirror = if (v) p.attn_bytes else null,
        .experts_vram = if (v) p.xcache_mb * MiB + p.xres_bytes else null,
        .experts_ram = if (!r) null else if (p.experts_ram) p.experts_bytes else p.experts_tier,
        .ple = if (r) p.ple_bytes else null,
        .conversations = if (r) p.session_bytes else null,
    };
}

// Live state: the startup plan and what the engine's hooks read.
pub var current: ?Plan = null;
/// Startup knobs set by serve/gen before loading.
pub var want: Want = .{};
/// Free RAM before the experts were attached (load.zig records it).
pub var ram_free: ?u64 = null;
/// Swap the experts' copy may push cold pages of other programs to: min(SwapFree,
/// MemTotal/8) (load.zig). The copy itself can be swapped under extreme pressure.
pub var ram_slack: u64 = 0;
/// Bytes of the attached experts file (load.zig).
pub var experts_file: u64 = 0;
/// The MTP head's (or DFlash2 drafter's) VRAM until it is uploaded (the cache must leave it room).
pub var mtp_pending: u64 = 0;
/// VRAM the MTP head waits for to take its experts back (xadapt's plans: the cache does not
/// grow into it; mtp_x.room has it give back what it can cover at once).
pub var mtp_want: std.atomic.Value(u64) = .init(0);

/// "12G", "512M", "4096" (MiB) to bytes.
pub fn parseSize(s: []const u8) ?u64 {
    if (s.len == 0) return null;
    const unit: f64 = switch (s[s.len - 1]) {
        'G', 'g' => GiB,
        'M', 'm' => MiB,
        else => 0,
    };
    const num = if (unit == 0) s else s[0 .. s.len - 1];
    const f = std.fmt.parseFloat(f64, num) catch return null;
    const bytes = f * (if (unit == 0) MiB else unit);
    // (written so that NaN fails too; the whole range of u64 fits, not just 2^50 of the unit)
    if (!(f >= 0 and bytes < 0x1p64)) return null;
    return @intFromFloat(bytes);
}

const t = std.testing;

// The two machines' free figures are assumptions: the owner's 8 GB 3070 Ti less ~3.5 GB of
// desktop and the CUDA context; the collaborator's 16 GB 4070 Ti Super less ~1.2 GiB.
const owner_vram = 4400 * MiB;
const collab_vram = 14848 * MiB;

test "owner: int8 trunk, the whole mirror, a small expert cache; experts copied" {
    const p = plan(qwen4, owner_vram, 20 * GiB, .{ .sessions = 3, .ctx = 32768 });
    // tiered (3.46 GiB) leaves no room for 16K tokens of mirror: int8 keeps attention on the GPU
    try t.expectEqual(Tier.int8, p.tier);
    try t.expect(p.attn_full);
    // asked for q8, with a context of 4K: tiered fits beside its mirror
    const s = plan(qwen4, owner_vram, null, .{ .ctx = 4096, .trunk = .q8 });
    try t.expect(s.tier == .tiered and s.attn_full);
    try t.expect(p.xcache_mb == 512 and p.xcache_slots == 9 and p.xres_layers == 0);
    try t.expect(p.experts_ram);
    const one = 32768 * qwen4.conv_tok + qwen4.conv_fixed;
    try t.expect(p.session_bytes > one and p.session_bytes < 3 * one); // half the spare RAM
    // a busy day: 12 GiB free and no swap, the experts stay file-mapped
    try t.expect(!plan(qwen4, owner_vram, 12 * GiB, .{}).experts_ram);
    // the 1M cap with --long-reserve: every layer's index keys (1.25 GiB) take the cache's room
    const l = plan(qwen4, owner_vram, 20 * GiB, .{ .sessions = 3, .long_reserve = true });
    try t.expect(l.tier == .int8 and l.attn_cap == p.attn_cap and l.attn_bytes >= keysGrant(qwen4, 1 << 20));
    try t.expect(l.xcache_mb == 0 and l.xres_layers == 0);
}

test "experts copy: 12 GiB free on a 30 GiB box with swap still copies" {
    defer ram_slack = 0;
    ram_slack = @min(30 * GiB, 30 * GiB / 8); // SwapFree, MemTotal/8
    try t.expect(plan(qwen4, owner_vram, 12 * GiB, .{}).experts_ram);
    try t.expect(!plan(qwen4, owner_vram, 10 * GiB, .{}).experts_ram);
    ram_slack = 0;
    try t.expect(plan(qwen4, owner_vram, 15 * GiB, .{}).experts_ram); // 12.97 + 2 GiB
}

test "collaborator: int8 trunk, full mirror, MTP, ~25 layers resident and a cache" {
    const p = plan(qwen4, collab_vram, 55 * GiB, .{ .ctx = 32768, .sessions = 3, .mtp = true, .ple = 19 * GiB });
    try t.expectEqual(Tier.int8, p.tier);
    try t.expect(p.attn_full and p.mtp_bytes > 0 and p.mtp_x); // the head's experts too
    // 8 GB (owner): the head's experts do NOT fit beside the mirror's first 16K once
    // the cache floor (min_slots a layer, 8 x 40 x 1.36 MB ~ 415 MB -> 512 MB) is kept:
    // is most of what main left the cache (512 MB without --mtp), so the experts stay
    // on the host there and the mirror's rest stops at the cache floor: main's cache
    // stands (512 MB, 9 slots), the mirror cap falls short of its full size but stays
    // past the 32K working tokens. Only past that floor do they preempt the rest.
    const o = plan(qwen4, owner_vram, null, .{ .ctx = 32768, .mtp = true });
    try t.expect(!o.mtp_x);
    try t.expect(o.mtp_bytes > 0 and o.attn_cap >= 32768 and !o.attn_full);
    try t.expect(o.xcache_mb == 512 and o.xcache_slots == 9 and o.xres_layers == 0);
    // with room past the floor they are taken (collaborator above; and the runner card)
    try t.expect(plan(qwen4, 5700 * MiB, null, .{ .ctx = 32768, .mtp = true }).mtp_x);
    // ... and with no 16K of mirror beside them, they stay on the host (said in the line)
    const s0 = plan(qwen4, 3400 * MiB, null, .{ .ctx = 32768, .mtp = true });
    try t.expect(!s0.mtp_x and s0.mtp_bytes > 0 and s0.attn_cap > 8192 and s0.attn_cap < mirror_first);
    // the runner's 8 GB card (5.7 GiB free, the bf16 trunk): the head first, the mirror
    // after it (here still past 16K tokens), the trunk stays bf16
    const r = plan(qwen4, 5700 * MiB, null, .{ .ctx = 32768, .mtp = true });
    try t.expect(r.mtp_bytes > 0 and r.attn_cap >= mirror_first); // (main's int8 default: the trunk is int8 here)
    // less: the head before the mirror's 16K, the trunk not lowered for it
    const s = s0; // (int8 trunk on main: a smaller card)
    try t.expect(s.tier == .int8 and s.mtp_bytes > 0 and s.attn_cap > 8192 and s.attn_cap < mirror_first);
    try t.expect(s.mtp_cap == mirrorCap(32768, qwen4.mirror_align)); // its mirror: the working context
    try t.expectEqual(s.tier, plan(qwen4, 3400 * MiB, null, .{ .ctx = 32768 }).tier);
    // past cache_first slots a layer, whole layers (332 MiB of BP3/Q4 tiles) go resident
    try t.expect(p.xres_layers >= 23 and p.xres_layers <= 27 and p.xcache_slots + 8 >= cache_first); // (256 MB steps)
    const used = p.trunk_bytes + headroom + p.attn_bytes + p.mtp_bytes + p.xres_bytes + p.xcache_mb * MiB;
    try t.expect(used <= collab_vram);
    // with resident layers off, the cache takes it: several GB (the old 3072 MB cap gave 49)
    const q = plan(qwen4, collab_vram, null, .{ .ctx = 32768, .mtp = true, .xres_layers = 0 });
    try t.expect(q.xcache_mb >= 8 * 1024 and q.xcache_mb % 256 == 0);
    try t.expect(q.xcache_slots > 128 and q.xcache_slots < 256);
    try t.expect(p.experts_ram and p.session_bytes == 3 * (32768 * qwen4.conv_tok + qwen4.conv_fixed));
    try t.expectEqual(@as(u64, 19 * GiB), p.ple_bytes);
    // at 1M: the keys and the gathered K/V first, fewer resident layers
    const l = plan(qwen4, collab_vram, 55 * GiB, .{ .sessions = 3, .mtp = true, .long_reserve = true });
    try t.expect(l.attn_bytes == keysGrant(qwen4, 1 << 20) and l.gather_bytes == qwen4.gather);
    try t.expect(l.xres_layers < p.xres_layers and l.attn_bytes + l.gather_bytes + l.trunk_bytes + headroom + l.mtp_bytes + l.xres_bytes + l.xcache_mb * MiB <= collab_vram);
}

test "overrides: forced trunk, pinned cache, CPU attention, no GPU" {
    const f = plan(qwen4, owner_vram, null, .{ .trunk = .bf16, .xcache_mb = 512, .gpu_attn = false });
    try t.expect(f.tier == .bf16 and !f.trunk_fits and f.attn_cap == 0 and f.xcache_mb == 512 and f.xcache_pinned);
    try t.expectEqual(Tier.tiered, plan(qwen4, collab_vram, null, .{ .trunk = .q8 }).tier);
    try t.expectEqual(Tier.int8, plan(qwen4, 3 * GiB, null, .{}).tier);
    const c = plan(qwen4, null, 50 * GiB, .{});
    try t.expect(c.vram == null and c.experts_ram);
    // resident layers and the cache never take the trunk's or the mirror's room
    const big = plan(qwen4, 24 * GiB, null, .{ .ctx = 1 << 18 });
    try t.expect(big.tier == .int8 and big.attn_full and big.xres_layers == 40);
    const mid = plan(qwen4, 16 * GiB, null, .{});
    try t.expect(mid.xres_layers > 20 and mid.xres_layers < 40 and mid.xcache_slots >= cache_first);
    try t.expectEqual(@as(usize, 40), plan(qwen4, 48 * GiB, null, .{}).xres_layers);
    try t.expectEqual(@as(usize, 0), plan(qwen4, owner_vram, null, .{}).xres_layers); // the cache first
    try t.expectEqual(@as(usize, 0), f.xres_layers); // a pinned cache: none unless asked
}

test "a 1M cap plans what a 32K one does; --long-reserve takes keys and gathered K/V from the experts" {
    for ([_]?u64{ owner_vram, collab_vram, null }) |v| for ([_]u64{ 20 * GiB, 55 * GiB }) |r| {
        const a = plan(qwen4, v, r, .{ .ctx = 32768, .sessions = 3, .mtp = true });
        var b = plan(qwen4, v, r, .{ .sessions = 3, .mtp = true });
        try t.expectEqual(@as(usize, 1 << 20), b.ctx);
        try t.expect(b.session_bytes >= a.session_bytes and b.session_bytes <= r);
        b.ctx = a.ctx;
        b.session_bytes = a.session_bytes;
        try t.expectEqual(a, b); // the VRAM plan to the byte
        const c = plan(qwen4, v, r, .{ .sessions = 3, .mtp = true, .long_reserve = true });
        try t.expect(c.tier == a.tier and c.attn_cap == a.attn_cap and c.mtp_bytes == a.mtp_bytes);
        try t.expect(c.xres_bytes + c.xcache_mb * MiB <= a.xres_bytes + a.xcache_mb * MiB);
        if (v != null) try t.expect(c.attn_bytes > a.attn_bytes);
    };
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try format(plan(qwen4, owner_vram, null, .{}), &w);
    try t.expect(std.mem.indexOf(u8, w.buffered(), "up to 1024K") != null);
}

test "a run that needs 4K tokens: the same int8 trunk, the mirror's room to the cache" {
    const a = plan(qwen4, owner_vram, null, .{});
    const b = plan(qwen4, owner_vram, null, .{ .need = 4096 });
    try t.expect(b.tier == a.tier and b.attn_full and b.attn_cap < a.attn_cap);
    try t.expect(a.xcache_mb == 512 and b.xcache_mb == 1280);
}

test "too little VRAM for 8 slots a layer: a resident layer instead, as before" {
    const p = plan(qwen4, 4250 * MiB, null, .{ .ctx = 32768 });
    try t.expect(p.xcache_mb == 0 and p.xres_layers == 1);
}

test "adaptive only: a few hundred MB freed grows a few slots, not nothing (owner incident)" {
    // the adaptive want (xadapt's runtime budgets) may use 1-7 slots a layer in 64 MB
    // grains; every other path keeps min_slots above (measured: 3-4 gave no speedup)
    const p = plan(qwen4, 4250 * MiB, null, .{ .ctx = 32768, .adaptive = true });
    try t.expect(p.xcache_mb == 384 and p.xcache_slots == 7 and p.xres_layers == 0);
    const s = split(qwen4, 320 * MiB, .{ .adaptive = true });
    try t.expect(s.cache_mb >= 256 and s.cache_mb <= 320 and s.slots >= 1);
    try t.expectEqual(@as(usize, 0), split(qwen4, 320 * MiB, .{}).slots);
    try t.expectEqual(@as(usize, 0), split(qwen4, 32 * MiB, .{ .adaptive = true }).slots);
    // past cache_first the 256 MB steps return
    const big = split(qwen4, 8192 * MiB, .{ .adaptive = true });
    try t.expect(big.cache_mb % 256 == 0 or big.layers > 0);
    // cache first at tiny budgets: no resident layer starves the cache (xadapt on the
    // tiny model: 320 MiB of budget must give slots, not whole layers)
    const tiny: Sizes = .{ .trunk = .{ 0, 0, 0 }, .mirror_tok = 0, .mtp_dense = 0, .mtp_tok = 0, .slot = 1359872, .layers = 40, .experts = 256, .experts_file = 0, .conv_tok = 0, .conv_fixed = 0 };
    const ts = split(tiny, 320 * MiB, .{ .adaptive = true });
    try t.expect(ts.slots > 0 and ts.layers == 0);
}

test "resident layers only past cache_first slots a layer" {
    try t.expectEqual(@as(usize, 0), residentFor(40 * 96, 40, 256, 96));
    try t.expectEqual(@as(usize, 1), residentFor(40 * 96 + 160, 40, 256, 96));
    try t.expectEqual(@as(usize, 40), residentFor(40 * 256, 40, 256, 96));
    try t.expectEqual(@as(usize, 39), residentFor(40 * 256 - 1, 40, 256, 96));
}

test "mirror capacity follows attn_dev's growth; sizes parse" {
    try t.expectEqual(@as(usize, 32768 + 8192), mirrorCap(32768, 32));
    try t.expectEqual(@as(usize, 1032), mirrorCap(1, 8));
    try t.expectEqual(@as(?u64, 12 * GiB), parseSize("12G"));
    try t.expectEqual(@as(?u64, 512 * MiB), parseSize("512M"));
    try t.expectEqual(@as(?u64, 4096 * MiB), parseSize("4096"));
    try t.expectEqual(@as(?u64, null), parseSize("x"));
}

test "parseSize refuses what does not fit in u64 bytes (and NaN) instead of converting it" {
    try t.expectEqual(@as(?u64, null), parseSize("nan"));
    try t.expectEqual(@as(?u64, null), parseSize("-1G"));
    try t.expectEqual(@as(?u64, null), parseSize("inf"));
    try t.expectEqual(@as(?u64, null), parseSize("20000000000G")); // 2e10 GiB = 2.1e19 bytes
    try t.expectEqual(@as(?u64, null), parseSize("20000000000000")); // 2e13 MiB
    try t.expectEqual(@as(?u64, null), parseSize("17179869184G")); // 2^34 GiB = 2^64 bytes
    try t.expectEqual(@as(?u64, ((1 << 34) - 1) * GiB), parseSize("17179869183G"));
}

test "int8 kv mirror: the freed VRAM goes to xcache slots" {
    // owner card quantities, worked in the test's own numbers below
    const a = plan(qwen4, owner_vram, null, .{});
    const b = plan(qwen4, owner_vram, null, .{ .kv = .int8 });
    try t.expect(b.attn_cap == a.attn_cap and b.attn_full);
    try t.expect(b.attn_bytes < a.attn_bytes);
    try t.expect(b.xcache_mb >= a.xcache_mb and b.xcache_slots > a.xcache_slots);
    try t.expect(b.xcache_total > a.xcache_total);
    const freed = a.attn_bytes - b.attn_bytes;
    // about 0.30 GiB at the 40K-token working mirror, ~180 slots of 1.36 MB
    try t.expect(freed > 250 * MiB and freed < 400 * MiB);
    std.debug.print("8GB plan: bf16 mirror {d} MiB slots/layer {d} ({d} total), int8 mirror {d} MiB slots/layer {d} ({d} total), freed {d} MiB\n", .{ a.attn_bytes / MiB, a.xcache_slots, a.xcache_total, b.attn_bytes / MiB, b.xcache_slots, b.xcache_total, freed / MiB });
    // borrowing: only the first 16K of mirror is reserved; the rest goes to the cache
    const c = plan(qwen4, owner_vram, null, .{ .borrow = true });
    try t.expect(c.xcache_slots > a.xcache_slots and c.attn_cap == a.attn_cap);
    const d = plan(qwen4, owner_vram, null, .{ .kv = .int8, .borrow = true });
    try t.expect(d.xcache_slots >= c.xcache_slots and d.xcache_total > c.xcache_total);
    // need (gen): only what the run can reach is reserved, as before
    const e = plan(qwen4, owner_vram, null, .{ .need = 4096 });
    try t.expect(e.xcache_mb == 1280 and e.xcache_slots > a.xcache_slots);
    // nvfp4 kv mirror frees even more VRAM for expert cache slots
    const f = plan(qwen4, owner_vram, null, .{ .kv = .nvfp4 });
    try t.expect(f.attn_cap == a.attn_cap and f.attn_full);
    try t.expect(f.attn_bytes < b.attn_bytes);
    try t.expect(f.xcache_slots > b.xcache_slots);
}

test "the line names every decision" {
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try format(plan(qwen4, collab_vram, 55 * GiB, .{ .mtp = true }), &w);
    const s = w.buffered();
    for ([_][]const u8{ "trunk int8", "attention mirror 40K", "MTP", "layers resident", "expert cache", "experts in RAM", "sessions" }) |k| try t.expect(std.mem.indexOf(u8, s, k) != null);
}

/// Said at startup, in /health and /zinc/stats when the experts are only file-mapped.
pub const not_resident = "zn: WARNING: experts not resident (not locked, no cgroup floor, no RAM copy): the first token after idle will be slow (seconds); `zn doctor` shows the options";

test {
    _ = @import("placement_keep_test.zig");
}

test "a context near 2^64 plans without overflow (a hand-edited config.json)" {
    for ([_]usize{ 1 << 44, 1 << 62, std.math.maxInt(usize) }) |ctx| {
        const p = plan(qwen4, owner_vram, 20 * GiB, .{ .ctx = ctx, .sessions = 3, .long_reserve = true });
        try t.expect(p.session_bytes <= 20 * GiB);
    }
}
