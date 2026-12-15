//! Quantized experts beside a checkpoint: a 4 KiB header, then per layer every expert's
//! gate_up rows, then every expert's down rows (the order of the safetensors tensors).
const std = @import("std");
const qmat = @import("qmat.zig");
const Format = qmat.Format;
const QMat = qmat.QMat;
const Model = @import("model.zig").Model;
const diag = @import("diag.zig");

pub const header_size = 4096;

const Fmt = extern struct {
    bits: u8,
    levels: u8,
    group: u16,

    fn of(f: Format) Fmt {
        return .{ .bits = f.bits, .levels = f.levels, .group = f.group };
    }
    fn format(f: Fmt) Format {
        return .{ .bits = f.bits, .levels = f.levels, .group = f.group };
    }
};

pub const Header = extern struct {
    magic: [4]u8 = "Q4ZX".*,
    version: u32 = 1,
    fingerprint: u64,
    layers: u32,
    experts: u32,
    hidden: u32,
    inter: u32,
    gate_up: Fmt,
    down: Fmt,
};

pub const Layout = struct {
    gate_up: Format,
    down: Format,
    layers: usize,
    experts: usize,
    hidden: usize,
    inter: usize,

    pub fn forModel(model: *const Model, gate_up: Format, down: Format) Layout {
        const c = &model.cfg;
        return .{ .gate_up = gate_up, .down = down, .layers = c.numLayers(), .experts = c.num_experts, .hidden = c.hidden_size, .inter = c.moe_inter };
    }
    pub fn gateUpBytes(l: Layout) usize {
        return l.experts * 2 * l.inter * l.gate_up.rowBytes(l.hidden);
    }
    pub fn downBytes(l: Layout) usize {
        return l.experts * l.hidden * l.down.rowBytes(l.inter);
    }
    pub fn layerOffset(l: Layout, li: usize) usize {
        return header_size + li * (l.gateUpBytes() + l.downBytes());
    }
    pub fn fileBytes(l: Layout) usize {
        return l.layerOffset(l.layers);
    }
    pub fn header(l: Layout, fp: u64) Header {
        return .{
            .fingerprint = fp,
            .layers = @intCast(l.layers),
            .experts = @intCast(l.experts),
            .hidden = @intCast(l.hidden),
            .inter = @intCast(l.inter),
            .gate_up = .of(l.gate_up),
            .down = .of(l.down),
        };
    }
};

/// Changes when the config or the expert weights change: samples every expert tensor.
pub fn fingerprint(model: *const Model) u64 {
    if (model.experts_fp) |f| return f; // a package: no BF16 experts, its verified manifest says
    var h = std.hash.Fnv1a_64.init();
    const c = &model.cfg;
    for ([_]usize{ c.numLayers(), c.num_experts, c.hidden_size, c.moe_inter }) |v| h.update(std.mem.asBytes(&@as(u64, v)));
    for (model.layers) |*l| {
        for ([_][]const u8{ l.moe.gate_up.data, l.moe.down.data }) |d| {
            if (d.len < 64) {
                h.update(std.mem.asBytes(&d.len));
                continue;
            }
            for (0..8) |i| {
                const at = (d.len - 64) / 7 * i;
                h.update(d[at..][0..64]);
            }
        }
    }
    return h.final();
}

/// Point every layer's experts at `bytes` (the mapped sidecar), after checking it fits the model.
pub fn attach(model: *Model, bytes: []const u8) !Layout {
    const bad = error.BadExpertsFile;
    if (bytes.len < header_size) return bad;
    const h = std.mem.bytesToValue(Header, bytes[0..@sizeOf(Header)]);
    if (!std.mem.eql(u8, &h.magic, "Q4ZX") or h.version != 1) {
        diag.set("not a zinc experts file (or a newer version)", .{});
        return bad;
    }
    const l = Layout.forModel(model, h.gate_up.format(), h.down.format());
    if (h.layers != l.layers or h.experts != l.experts or h.hidden != l.hidden or h.inter != l.inter or
        !l.gate_up.valid() or !l.down.valid() or bytes.len != l.fileBytes() or
        @max(l.hidden, l.inter) > qmat.max_cols) // qmatvec's stack buffer
    {
        diag.set("experts file does not match this model's shape", .{});
        return bad;
    }
    if (h.fingerprint != fingerprint(model)) {
        diag.set("experts file was made from different weights", .{});
        return bad;
    }
    for (model.layers, 0..) |*layer, li| {
        const at = l.layerOffset(li);
        layer.moe.q_gate_up = .{ .fmt = l.gate_up, .rows = l.experts * 2 * l.inter, .cols = l.hidden, .data = bytes[at..][0..l.gateUpBytes()] };
        layer.moe.q_down = .{ .fmt = l.down, .rows = l.experts * l.hidden, .cols = l.inter, .data = bytes[at + l.gateUpBytes() ..][0..l.downBytes()] };
    }
    return l;
}
