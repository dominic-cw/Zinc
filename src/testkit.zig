//! Test helpers that talk to the test runner (tools/test_runner): skip reasons, the GPU
//! tier, ZINC_REQUIRE_GPU. Outside that runner the hooks are absent and these just skip.
const std = @import("std");

const Note = fn (kind: u8, ptr: [*]const u8, len: usize) callconv(.c) void;
const Allowed = fn () callconv(.c) bool;

fn note(kind: u8, s: []const u8) void {
    const f = @extern(?*const Note, .{ .name = "zinc_test_note", .linkage = .weak }) orelse return;
    f(kind, s.ptr, s.len);
}

/// Skips the running test; the runner's summary prints the reason.
pub fn skip(comptime fmt: []const u8, args: anytype) error{SkipZigTest} {
    var buf: [256]u8 = undefined;
    note(0, std.fmt.bufPrint(&buf, fmt, args) catch buf[0..]);
    return error.SkipZigTest;
}

/// dir.symLink, or a skip where the OS refuses (Windows without Developer Mode or admin).
pub fn symLink(dir: std.Io.Dir, target: []const u8, path: []const u8) !void {
    dir.symLink(std.testing.io, target, path, .{}) catch |e| {
        if (@import("builtin").os.tag == .windows and e == error.PermissionDenied)
            return skip("windows: symlinks need Developer Mode or admin", .{});
        return e;
    };
}

pub fn requireGpu() bool {
    const v = std.c.getenv("ZINC_REQUIRE_GPU") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// A GPU test cannot run (no device, VRAM short): skip, or fail under ZINC_REQUIRE_GPU=1.
pub fn noGpu(comptime fmt: []const u8, args: anytype) error{ SkipZigTest, GpuRequired } {
    if (requireGpu()) {
        std.debug.print("ZINC_REQUIRE_GPU=1: " ++ fmt ++ "\n", args);
        return error.GpuRequired;
    }
    return skip("gpu: " ++ fmt, args);
}

/// The hal asks before initialising CUDA in a test: false in the unit tier.
pub fn gpuAllowed() bool {
    _ = zinc_test_global; // keep the export emitted for the runner's weak hook
    const f = @extern(?*const Allowed, .{ .name = "zinc_test_gpu_allowed", .linkage = .weak }) orelse return true;
    return f();
}

/// The hal could not give a test the GPU (no device, VRAM short): under ZINC_REQUIRE_GPU=1
/// the runner fails that test, even one that carried on without it.
pub fn gpuRefused() void {
    note(2, "");
}

/// Free VRAM on the current device is at least `mib` MiB, else noGpu (other processes hold it).
pub fn needVram(mib: u64) !void {
    const m = @import("gpu/hal.zig").Backend.memInfo() orelse return noGpu("no memory info", .{});
    if (m.free < mib << 20) return noGpu("VRAM short: {d} MiB free, the test needs {d}", .{ m.free >> 20, mib });
}

/// The budget every GPU test may use (ZINC_TEST_VRAM_MIB, default 1024): with less free the
/// hal's init fails, so the test skips with the reason instead of failing mid-way.
pub fn vramOk() bool {
    const v = std.c.getenv("ZINC_TEST_VRAM_MIB");
    const mib = if (v) |x| std.fmt.parseInt(u64, std.mem.span(x), 10) catch 1024 else 1024;
    needVram(mib) catch return false;
    return true;
}

/// Process-wide state the runner's env snapshot cannot see (tools/test_runner/runner.zig).
/// `zinc_test_globals(i)` (weak, like `zinc_test_note`) yields {name, hash} for i < count,
/// null past the end. A test that leaves one changed fails; set it, defer-restore it.
pub const Global = struct { name: [:0]const u8, hash: u64 };

fn h64(h: *std.hash.Wyhash, v: u64) void {
    h.update(std.mem.asBytes(&v));
}
fn hBool(h: *std.hash.Wyhash, v: bool) void {
    h64(h, @intFromBool(v));
}
fn hPlan(h: *std.hash.Wyhash, p: anytype) void {
    hOptU(h, p.vram);
    hOptU(h, p.ram);
    h64(h, @backingInt(p.tier));
    h64(h, p.trunk_bytes);
    hBool(h, p.trunk_fits);
    h64(h, p.attn_cap);
    h64(h, p.attn_bytes);
    hBool(h, p.attn_full);
    h64(h, p.ctx);
    h64(h, p.mtp_bytes);
    hBool(h, p.mtp_x);
    h64(h, p.dflash_bytes);
    h64(h, p.mtp_cap);
    h64(h, p.xres_layers);
    h64(h, p.xres_bytes);
    h64(h, p.xcache_mb);
    h64(h, p.xcache_slots);
    hBool(h, p.xcache_pinned);
    hBool(h, p.experts_ram);
    h64(h, p.session_bytes);
    h64(h, p.ple_bytes);
    h64(h, p.experts_tier);
    h64(h, p.experts_bytes);
}
fn hOptU(h: *std.hash.Wyhash, v: ?u64) void {
    if (v) |x| {
        h64(h, 1);
        h64(h, x);
    } else h64(h, 0);
}
fn hOptUsize(h: *std.hash.Wyhash, v: ?usize) void {
    if (v) |x| {
        h64(h, 1);
        h64(h, x);
    } else h64(h, 0);
}
fn hPtr(h: *std.hash.Wyhash, v: anytype) void {
    h64(h, if (v) |p| @intFromPtr(p) else 0);
}

pub fn zincTestGlobal(i: usize) ?Global {
    const engine = @import("engine/model.zig");
    const placement = engine.placement;
    const attn_dev = @import("engine/attn_dev.zig");
    const devstep = engine.devstep;
    const hal = @import("gpu/hal.zig");
    const kv_room = engine.kv_room;
    const warm = engine.warm;
    const xcache = engine.xcache;
    const xroute = @import("engine/xroute.zig");
    const ttft = engine.ttft;
    const shutdown = @import("sys/shutdown.zig");
    const load = @import("cli/load.zig");
    const compact_run = @import("server/compact_run.zig");
    var h = std.hash.Wyhash.init(0);
    return switch (i) {
        0 => blk: {
            if (placement.current) |p| {
                h64(&h, 1);
                hPlan(&h, p);
            } else h64(&h, 0);
            break :blk .{ .name = "placement.current", .hash = h.final() };
        },
        1 => blk: {
            hOptU(&h, placement.ram_free);
            break :blk .{ .name = "placement.ram_free", .hash = h.final() };
        },
        2 => blk: {
            h64(&h, placement.mtp_pending);
            break :blk .{ .name = "placement.mtp_pending", .hash = h.final() };
        },
        3 => blk: {
            h64(&h, attn_dev.max_cap);
            break :blk .{ .name = "attn_dev.max_cap", .hash = h.final() };
        },
        4 => blk: {
            h64(&h, attn_dev.min_room);
            break :blk .{ .name = "attn_dev.min_room", .hash = h.final() };
        },
        5 => blk: {
            hBool(&h, devstep.cpu_route);
            break :blk .{ .name = "devstep.cpu_route", .hash = h.final() };
        },
        6 => blk: {
            hBool(&h, devstep.gpu_attn);
            break :blk .{ .name = "devstep.gpu_attn", .hash = h.final() };
        },
        7 => blk: {
            hOptUsize(&h, hal.refuse_above);
            break :blk .{ .name = "hal.refuse_above", .hash = h.final() };
        },
        8 => blk: {
            hPtr(&h, hal.oom_hook);
            break :blk .{ .name = "hal.oom_hook", .hash = h.final() };
        },
        23 => blk: {
            hBool(&h, hal.ctx_dead);
            h64(&h, hal.fail_ops);
            break :blk .{ .name = "hal.ctx_dead", .hash = h.final() };
        },
        24 => blk: {
            hOptU(&h, hal.fake_free);
            break :blk .{ .name = "hal.fake_free", .hash = h.final() };
        },
        29 => blk: {
            if (hal.fake_card) |k| {
                h64(&h, 1);
                h64(&h, k.total);
                h64(&h, k.outside);
                h64(&h, @intCast(k.refused));
            } else h64(&h, 0);
            break :blk .{ .name = "hal.fake_card", .hash = h.final() };
        },
        9 => blk: {
            hBool(&h, load.qch_off);
            break :blk .{ .name = "load.qch_off", .hash = h.final() };
        },
        10 => blk: {
            if (ttft.enabled) |e| {
                h64(&h, 1);
                hBool(&h, e);
            } else h64(&h, 0);
            break :blk .{ .name = "ttft.enabled", .hash = h.final() };
        },
        11 => blk: {
            hBool(&h, shutdown.requested());
            break :blk .{ .name = "shutdown.requested", .hash = h.final() };
        },
        12 => blk: {
            h64(&h, kv_room.nvfp4_after);
            break :blk .{ .name = "kv_room.nvfp4_after", .hash = h.final() };
        },
        13 => blk: {
            h64(&h, kv_room.reply_horizon);
            break :blk .{ .name = "kv_room.reply_horizon", .hash = h.final() };
        },
        14 => blk: {
            h64(&h, kv_room.margin);
            break :blk .{ .name = "kv_room.margin", .hash = h.final() };
        },
        15 => blk: {
            h64(&h, @intFromPtr(kv_room.avail));
            break :blk .{ .name = "kv_room.avail", .hash = h.final() };
        },
        16 => blk: {
            h64(&h, warm.chunk);
            break :blk .{ .name = "warm.chunk", .hash = h.final() };
        },
        17 => blk: {
            h64(&h, warm.threads);
            break :blk .{ .name = "warm.threads", .hash = h.final() };
        },
        18 => blk: {
            hOptUsize(&h, xcache.slot_stride);
            break :blk .{ .name = "xcache.slot_stride", .hash = h.final() };
        },
        19 => blk: {
            hBool(&h, xcache.keep_empty);
            break :blk .{ .name = "xcache.keep_empty", .hash = h.final() };
        },
        20 => blk: {
            hBool(&h, xroute.on);
            break :blk .{ .name = "xroute.on", .hash = h.final() };
        },
        21 => blk: {
            hBool(&h, xroute.pipe);
            break :blk .{ .name = "xroute.pipe", .hash = h.final() };
        },
        22 => blk: {
            hBool(&h, xroute.loop);
            break :blk .{ .name = "xroute.loop", .hash = h.final() };
        },
        25 => blk: {
            hBool(&h, compact_run.test_writer != null);
            break :blk .{ .name = "compact_run.test_writer", .hash = h.final() };
        },
        26 => blk: {
            hOptUsize(&h, compact_run.test_max_tokens);
            break :blk .{ .name = "compact_run.test_max_tokens", .hash = h.final() };
        },
        27 => blk: {
            hOptU(&h, placement.want.keep);
            hOptU(&h, placement.want.xcache_max);
            break :blk .{ .name = "placement.want (vram knobs)", .hash = h.final() };
        },
        28 => blk: {
            // only the test-injected probe: a real measurement is process state the
            // cost model keeps for good (measured once at startup), never a leak
            const xr = @import("engine/xpf.zig");
            hBool(&h, xr.copy_probe != null);
            break :blk .{ .name = "xpf.copy_probe", .hash = h.final() };
        },
        30 => blk: {
            hBool(&h, attn_dev.idx_fp8);
            break :blk .{ .name = "attn_dev.idx_fp8", .hash = h.final() };
        },
        31 => blk: {
            hBool(&h, attn_dev.long_on);
            h64(&h, attn_dev.long_keys);
            break :blk .{ .name = "attn_dev.long_on/long_keys", .hash = h.final() };
        },
        32 => blk: {
            hOptU(&h, @import("engine/pf_attn.zig").PfAttn.gather_vram);
            break :blk .{ .name = "PfAttn.gather_vram", .hash = h.final() };
        },
        else => null,
    };
}

export fn zinc_test_global(i: usize, name_out: *[*:0]const u8, hash_out: *u64) bool {
    const g = zincTestGlobal(i) orelse return false;
    name_out.* = g.name.ptr;
    hash_out.* = g.hash;
    return true;
}
