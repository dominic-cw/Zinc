const std = @import("std");
const diag = @import("diag.zig");
const xl = @import("xlayout.zig");

pub const Error = error{
    InvalidConfig,
    UnsupportedConfig,
    TokenOutOfRange,
};

pub const LayerKind = enum { linear_attention, indexed_attention };
pub const GateAct = enum { sigmoid, silu };

pub const Config = struct {
    vocab_size: usize,
    hidden_size: usize,
    layer_kinds: []const LayerKind,
    rms_norm_eps: f32,
    eos_token_id: u32,
    hc_count: usize,
    hc_lowrank: usize,
    conv_kernel: usize,
    num_k_heads: usize,
    k_head_dim: usize,
    num_v_heads: usize,
    v_head_dim: usize,
    gate_act: GateAct,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    rotary_dim: usize,
    idx_heads: usize,
    idx_head_dim: usize,
    idx_budget: usize,
    idx_group: usize,
    num_experts: usize,
    top_k: usize,
    moe_inter: usize,
    shared_inter: usize,
    norm_topk_prob: bool,
    ple_layer_ids: []const usize, // one-indexed, as in the config
    ple_embed_dim: usize,
    ple_conv_kernel: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    max_pos: usize = 0, // max_position_embeddings (0: not given): positions past it are untrained

    pub fn numLayers(self: *const Config) usize {
        return self.layer_kinds.len;
    }

    fn obj(v: std.json.Value) Error!std.json.ObjectMap {
        return if (v == .object) v.object else Error.InvalidConfig;
    }

    /// Every size field is at most this, so products of three never overflow.
    const max_int = 1 << 20;

    fn int(o: std.json.ObjectMap, key: []const u8) Error!usize {
        const v = o.get(key) orelse {
            diag.set("config.json: missing '{s}'", .{key});
            return Error.InvalidConfig;
        };
        if (v != .integer or v.integer < 0 or v.integer > max_int) {
            diag.set("config.json: '{s}' must be an integer in 0..{d}", .{ key, max_int });
            return Error.InvalidConfig;
        }
        return @intCast(v.integer);
    }

    fn float(o: std.json.ObjectMap, key: []const u8) Error!f64 {
        const v = o.get(key) orelse {
            diag.set("config.json: missing '{s}'", .{key});
            return Error.InvalidConfig;
        };
        return switch (v) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => Error.InvalidConfig,
        };
    }

    fn str(o: std.json.ObjectMap, key: []const u8) Error!?[]const u8 {
        const v = o.get(key) orelse return null;
        return switch (v) {
            .string => |s| s,
            .null => null,
            else => Error.InvalidConfig,
        };
    }

    pub fn parse(alloc: std.mem.Allocator, json_bytes: []const u8) !Config {
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_bytes, .{});
        defer parsed.deinit();
        var o = try obj(parsed.value);
        if (o.get("text_config")) |tc| o = try obj(tc);

        if (try str(o, "hidden_act")) |act| {
            if (!std.mem.eql(u8, act, "silu")) return Error.UnsupportedConfig;
        }

        const lt = o.get("layer_types") orelse return Error.InvalidConfig;
        if (lt != .array) return Error.InvalidConfig;
        const n_layers = try int(o, "num_hidden_layers");
        if (lt.array.items.len < n_layers) return Error.InvalidConfig;
        const kinds = try alloc.alloc(LayerKind, n_layers);
        errdefer alloc.free(kinds);
        for (kinds, lt.array.items[0..n_layers]) |*k, v| {
            if (v != .string) return Error.InvalidConfig;
            // transformers reads "full_attention" as an indexed layer (the released checkpoints
            // name their indexed layers that way)
            const name = if (std.mem.eql(u8, v.string, "full_attention")) "indexed_attention" else v.string;
            k.* = std.meta.stringToEnum(LayerKind, name) orelse {
                diag.set("config.json: unsupported layer type '{s}'", .{v.string});
                return Error.UnsupportedConfig;
            };
        }

        const eos: u32 = blk: {
            const v = o.get("eos_token_id") orelse return Error.InvalidConfig;
            const first = switch (v) {
                .integer => v,
                .array => |a| if (a.items.len > 0) a.items[0] else return Error.InvalidConfig,
                else => return Error.InvalidConfig,
            };
            if (first != .integer or first.integer < 0 or first.integer > std.math.maxInt(u32)) return Error.InvalidConfig;
            break :blk @intCast(first.integer);
        };

        var ple_ids: []usize = &.{};
        errdefer alloc.free(ple_ids);
        if (o.get("ple_layer_ids")) |v| {
            if (v == .array) {
                ple_ids = try alloc.alloc(usize, v.array.items.len);
                for (ple_ids, v.array.items) |*d, item| {
                    if (item != .integer or item.integer < 1 or item.integer > n_layers) return Error.InvalidConfig;
                    d.* = @intCast(item.integer);
                }
            } else if (v != .null) return Error.InvalidConfig;
        }

        const rope = try obj(o.get("rope_parameters") orelse return Error.InvalidConfig);
        // plain RoPE only: a scaled variant (yarn, linear, ...) or attention biases would be
        // computed wrong without a word, so refuse them
        if (try str(rope, "rope_type")) |rt| {
            if (!std.mem.eql(u8, rt, "default")) {
                diag.set("rope_type '{s}' is not supported (plain RoPE only)", .{rt});
                return Error.UnsupportedConfig;
            }
        }
        if (o.get("attention_bias")) |b| {
            if (b == .bool and b.bool) {
                diag.set("attention_bias = true is not supported", .{});
                return Error.UnsupportedConfig;
            }
        }
        const partial: f64 = if (rope.get("partial_rotary_factor") != null) try float(rope, "partial_rotary_factor") else 1.0;
        if (!(partial > 0 and partial <= 1)) return Error.InvalidConfig;
        const head_dim = try int(o, "head_dim");

        const gate_act: GateAct = blk: {
            const s = (try str(o, "output_gate_type")) orelse break :blk .silu; // falls back to hidden_act
            break :blk std.meta.stringToEnum(GateAct, s) orelse return Error.UnsupportedConfig;
        };

        var cfg: Config = .{
            .vocab_size = try int(o, "vocab_size"),
            .hidden_size = try int(o, "hidden_size"),
            .layer_kinds = kinds,
            .rms_norm_eps = @floatCast(try float(o, "rms_norm_eps")),
            .eos_token_id = eos,
            .hc_count = try int(o, "hc_count"),
            .hc_lowrank = try int(o, "hc_lowrank"),
            .conv_kernel = try int(o, "linear_conv_kernel_dim"),
            .num_k_heads = try int(o, "linear_num_key_heads"),
            .k_head_dim = try int(o, "linear_key_head_dim"),
            .num_v_heads = try int(o, "linear_num_value_heads"),
            .v_head_dim = try int(o, "linear_value_head_dim"),
            .gate_act = gate_act,
            .num_heads = try int(o, "num_attention_heads"),
            .num_kv_heads = try int(o, "num_key_value_heads"),
            .head_dim = head_dim,
            .rope_theta = try float(rope, "rope_theta"),
            .rotary_dim = @intFromFloat(@as(f64, @floatFromInt(head_dim)) * partial),
            .idx_heads = try int(o, "indexer_n_heads"),
            .idx_head_dim = try int(o, "indexer_head_dim"),
            .idx_budget = try int(o, "indexer_budget"),
            .idx_group = try int(o, "indexer_compress_ratio"),
            .num_experts = try int(o, "num_experts"),
            .top_k = try int(o, "num_experts_per_tok"),
            .moe_inter = try int(o, "moe_intermediate_size"),
            .shared_inter = try int(o, "shared_expert_intermediate_size"),
            .norm_topk_prob = blk: {
                // transformers' default for qwen4_moe when the field is absent
                const v = o.get("norm_topk_prob") orelse break :blk true;
                break :blk v == .bool and v.bool;
            },
            .ple_layer_ids = ple_ids,
            .ple_embed_dim = 0,
            .ple_conv_kernel = 0,
            .ngram_size = 0,
            .heads_per_ngram = 0,
        };
        if (ple_ids.len > 0) {
            cfg.ple_embed_dim = try int(o, "ple_embed_dim");
            cfg.ple_conv_kernel = try int(o, "ple_conv_kernel_size");
            cfg.ngram_size = try int(o, "ngram_size");
            cfg.heads_per_ngram = try int(o, "heads_per_ngram");
        }
        if (o.get("max_position_embeddings")) |v| if (v == .integer and v.integer > 0) {
            cfg.max_pos = @intCast(v.integer);
        };
        try cfg.validate(o);
        return cfg;
    }

    fn validate(c: *const Config, o: std.json.ObjectMap) Error!void {
        const bad = Error.InvalidConfig;
        if (c.numLayers() == 0 or c.numLayers() > xl.max_layers) return bad;
        if (c.num_experts > xl.max_experts) return bad;
        // CPU kernels hold fixed buffers indexed by these widths: moe.zig/bpx.zig [8192]
        // activation rows (hidden and moe_inter), attn.zig attendGroup [16] head rows.
        if (c.hidden_size > 8192 or c.moe_inter > 8192) return bad;
        if (c.num_heads > 16 or c.num_kv_heads > 16 or c.head_dim > 256) return bad;
        if (c.moe_inter == 0) {
            diag.set("config.json: 'moe_intermediate_size' must be > 0", .{});
            return bad;
        }
        if (c.shared_inter == 0) {
            diag.set("config.json: 'shared_expert_intermediate_size' must be > 0", .{});
            return bad;
        }
        if (!std.math.isFinite(c.rms_norm_eps) or !(c.rms_norm_eps > 0)) {
            diag.set("config.json: 'rms_norm_eps' must be positive and finite", .{});
            return bad;
        }
        if (!std.math.isFinite(c.rope_theta) or !(c.rope_theta > 0)) {
            diag.set("config.json: 'rope_theta' must be positive and finite", .{});
            return bad;
        }
        if (c.hidden_size == 0 or c.vocab_size == 0 or c.hc_count == 0 or c.hc_lowrank == 0) return bad;
        if (c.conv_kernel == 0 or c.num_k_heads == 0 or c.num_v_heads % c.num_k_heads != 0) return bad;
        if (c.k_head_dim == 0 or c.v_head_dim == 0) return bad;
        if (c.num_kv_heads == 0 or c.num_heads % c.num_kv_heads != 0 or c.head_dim == 0) return bad;
        if (c.rotary_dim == 0 or c.rotary_dim % 2 != 0 or c.rotary_dim > c.head_dim) return bad;
        if (c.idx_group == 0 or c.idx_budget == 0 or c.idx_budget % c.idx_group != 0) return bad;
        if (c.idx_heads == 0 or c.rotary_dim > c.idx_head_dim) return bad;
        // indexer.zig's per-block query tile holds 1024 floats (max_qd)
        const idx_qd = std.math.mul(usize, c.idx_heads, c.idx_head_dim) catch return bad;
        if (idx_qd > 1024) return bad;
        if ((try int(o, "indexer_kv_heads")) != 1) return Error.UnsupportedConfig;
        // moe.zig's sortSlots and batchChosen hold one cursor per expert in a [1024] array
        if (c.top_k == 0 or c.top_k > c.num_experts or c.num_experts > 1024 or c.top_k > 64 or c.v_head_dim > 512 or c.ngram_size > 17) return bad;
        for (c.ple_layer_ids) |id| {
            if (c.layer_kinds[id - 1] != .linear_attention) return bad;
        }
        if (c.ple_layer_ids.len > 0) {
            if (c.ngram_size < 2 or c.heads_per_ngram == 0 or c.ple_conv_kernel == 0 or c.ple_conv_kernel > 16) return bad; // ple.zig max_taps
            const heads = (c.ngram_size - 1) * c.heads_per_ngram;
            if (c.ple_embed_dim == 0 or c.ple_embed_dim % heads != 0) return bad;
        }
    }

    pub fn pleIndex(self: *const Config, layer: usize) ?usize {
        for (self.ple_layer_ids, 0..) |id, i| {
            if (id == layer + 1) return i;
        }
        return null;
    }
};

test "limits past the stack buffers are refused; the limits themselves parse" {
    const a = std.testing.allocator;
    const tiny = @embedFile("../testdata/qwen4_tiny/config.json");
    const five = "\"linear_attention\",\n      \"linear_attention\",\n      \"indexed_attention\",\n      \"linear_attention\",\n      \"indexed_attention\"";
    // 257 list entries, the rest of the tiny config reused (PLE id 2 stays valid)
    const lt257 = blk: {
        var s = std.ArrayList(u8).empty;
        for (0..257) |i| {
            if (i > 0) try s.appendSlice(a, ",");
            try s.appendSlice(a, if (i == 1) "\"linear_attention\"" else "\"indexed_attention\"");
        }
        break :blk try s.toOwnedSlice(a);
    };
    defer a.free(lt257);
    var bad257 = try std.mem.replaceOwned(u8, a, tiny, "\"num_hidden_layers\": 5", "\"num_hidden_layers\": 257");
    defer a.free(bad257);
    bad257 = blk: {
        const joined = try std.mem.replaceOwned(u8, a, bad257, five, lt257);
        a.free(bad257);
        break :blk joined;
    };
    try std.testing.expectError(Error.InvalidConfig, Config.parse(a, bad257));
    // 256 parses
    const lt256 = try a.alloc(u8, lt257.len - "\"indexed_attention\"".len - 1);
    defer a.free(lt256);
    @memcpy(lt256, lt257[0..lt256.len]);
    var ok256 = try std.mem.replaceOwned(u8, a, tiny, "\"num_hidden_layers\": 5", "\"num_hidden_layers\": 256");
    defer a.free(ok256);
    ok256 = blk: {
        const joined = try std.mem.replaceOwned(u8, a, ok256, five, lt256);
        a.free(ok256);
        break :blk joined;
    };
    const c256 = try Config.parse(a, ok256);
    a.free(c256.layer_kinds);
    a.free(c256.ple_layer_ids);
    // 1025 experts refused; 1024 parses
    const bad_e = try std.mem.replaceOwned(u8, a, tiny, "\"num_experts\": 8", "\"num_experts\": 1025");
    defer a.free(bad_e);
    try std.testing.expectError(Error.InvalidConfig, Config.parse(a, bad_e));
    const ok_e = try std.mem.replaceOwned(u8, a, tiny, "\"num_experts\": 8", "\"num_experts\": 1024");
    defer a.free(ok_e);
    const ce = try Config.parse(a, ok_e);
    a.free(ce.layer_kinds);
    a.free(ce.ple_layer_ids);
}

test "a config refused after its layer list frees what it allocated" {
    const a = std.testing.allocator;
    const tiny = @embedFile("../testdata/qwen4_tiny/config.json");
    const ok = try Config.parse(a, tiny);
    a.free(ok.layer_kinds);
    a.free(ok.ple_layer_ids);
    for ([2][2][]const u8{
        .{ "\"hidden_size\"", "\"hidden_sizes\"" }, // missing after the layer kinds
        .{ "\"ple_layer_ids\": [", "\"ple_layer_ids\": [9999, " }, // a bad PLE id
    }) |r| {
        const bad = try std.mem.replaceOwned(u8, a, tiny, r[0], r[1]);
        defer a.free(bad);
        var fa: std.testing.FailingAllocator = .init(a, .{});
        try std.testing.expectError(Error.InvalidConfig, Config.parse(fa.allocator(), bad));
        try std.testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
    }
}

test "rope as the real config.json gives it: plain (no YaRN), theta 1e7, a quarter rotated, 1M positions" {
    const a = std.testing.allocator;
    // the tiny config carries the real model's rope_parameters and max_position_embeddings
    const tiny = @embedFile("../testdata/qwen4_tiny/config.json");
    const real_rope = "\"mrope_interleaved\": true,\n      \"mrope_section\": [\n        11,\n        11,\n        10\n      ],\n      \"partial_rotary_factor\": 0.25,\n      \"rope_theta\": 10000000,\n      \"rope_type\": \"default\"";
    try std.testing.expect(std.mem.indexOf(u8, tiny, real_rope) != null);
    const c = try Config.parse(a, tiny);
    defer a.free(c.layer_kinds);
    defer a.free(c.ple_layer_ids);
    try std.testing.expectEqual(@as(f64, 1e7), c.rope_theta);
    try std.testing.expectEqual(c.head_dim / 4, c.rotary_dim);
    try std.testing.expectEqual(@as(usize, 1 << 20), c.max_pos);
    // a scaled rope would be computed wrong: refused
    const yarn = try std.mem.replaceOwned(u8, a, tiny, "\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"");
    defer a.free(yarn);
    try std.testing.expectError(Error.UnsupportedConfig, Config.parse(a, yarn));
}

test "config: an indexer wider than the CPU kernel's block is refused" {
    const a = std.testing.allocator;
    const tiny = @embedFile("../testdata/qwen4_tiny/config.json");
    const ok = try Config.parse(a, tiny);
    a.free(ok.layer_kinds);
    a.free(ok.ple_layer_ids);
    // 3 heads * 512 = 1536 > 1024, the indexer's per-block query tile (indexer.zig max_qd)
    const bad = try std.mem.replaceOwned(u8, a, tiny, "\"indexer_head_dim\": 16", "\"indexer_head_dim\": 512");
    defer a.free(bad);
    try std.testing.expectError(Error.InvalidConfig, Config.parse(a, bad));
}

test "config: more experts than the CPU router's tables hold are refused" {
    const a = std.testing.allocator;
    const tiny = @embedFile("../testdata/qwen4_tiny/config.json");
    const ok = try Config.parse(a, tiny);
    a.free(ok.layer_kinds);
    a.free(ok.ple_layer_ids);
    // moe.zig sortSlots and batchChosen hold one u32 cursor per expert in a [1024] array
    const bad = try std.mem.replaceOwned(u8, a, tiny, "\"num_experts\": 8", "\"num_experts\": 1025");
    defer a.free(bad);
    try std.testing.expectError(Error.InvalidConfig, Config.parse(a, bad));
}

fn expectBadConfig(a: std.mem.Allocator, tiny: []const u8, from: []const u8, to: []const u8) !void {
    const bad = try std.mem.replaceOwned(u8, a, tiny, from, to);
    defer a.free(bad);
    try std.testing.expectError(Error.InvalidConfig, Config.parse(a, bad));
}

test "config: widths past the CPU kernels' fixed buffers are refused" {
    const a = std.testing.allocator;
    const tiny = @embedFile("../testdata/qwen4_tiny/config.json");
    const ok = try Config.parse(a, tiny);
    a.free(ok.layer_kinds);
    a.free(ok.ple_layer_ids);
    // moe.zig/bpx.zig hold [8192] activation rows in hidden / moe_inter
    try expectBadConfig(a, tiny, "\"hidden_size\": 48", "\"hidden_size\": 8193");
    try expectBadConfig(a, tiny, "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 8193");
    // attn.zig attendGroup: max_s/row/inv are [16], widened blocks are [16]V16 (head_dim/16)
    try expectBadConfig(a, tiny, "\"num_attention_heads\": 4", "\"num_attention_heads\": 17");
    try expectBadConfig(a, tiny, "\"num_key_value_heads\": 2", "\"num_key_value_heads\": 17");
    try expectBadConfig(a, tiny, "\"head_dim\": 32", "\"head_dim\": 257");
}

test "config: zero moe/shared widths and bad eps/theta are refused by name" {
    const a = std.testing.allocator;
    const tiny = @embedFile("../testdata/qwen4_tiny/config.json");
    const cases = [_][2][]const u8{
        .{ "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 0" },
        .{ "\"shared_expert_intermediate_size\": 24", "\"shared_expert_intermediate_size\": 0" },
        .{ "\"rope_theta\": 10000000", "\"rope_theta\": 0" },
        .{ "\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": -1" },
    };
    const names = [_][]const u8{ "moe_intermediate_size", "shared_expert_intermediate_size", "rope_theta", "rms_norm_eps" };
    for (cases, names) |cs, name| {
        const bad = try std.mem.replaceOwned(u8, a, tiny, cs[0], cs[1]);
        defer a.free(bad);
        try std.testing.expectError(Error.InvalidConfig, Config.parse(a, bad));
        try std.testing.expect(std.mem.indexOf(u8, diag.last, name) != null);
    }
}

test "config: the real model's widths fit the CPU kernels' fixed buffers" {
    // descr.zig qwen4_35b_a3b, the only real checkpoint's shapes (40 layers: xl.max_layers is 256)
    const d = @import("descr.zig").qwen4_35b_a3b;
    try std.testing.expect(d.hidden <= 8192);
    try std.testing.expect(d.moe_inter <= 8192);
    try std.testing.expect(d.q_heads <= 16 and d.kv_heads <= 16 and d.head_dim <= 256);
    try std.testing.expect(@as(usize, 40) <= xl.max_layers);
    // and a text_config carrying exactly those widths (tiny's layout) is accepted end to end
    const a = std.testing.allocator;
    const tiny = @embedFile("../testdata/qwen4_tiny/config.json");
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const swaps = [_][2][]const u8{
        .{ "\"hidden_size\": 48", "\"hidden_size\": 2048" },
        .{ "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 512" },
        .{ "\"num_attention_heads\": 4", "\"num_attention_heads\": 16" },
        .{ "\"num_key_value_heads\": 2", "\"num_key_value_heads\": 2" },
        .{ "\"head_dim\": 32", "\"head_dim\": 256" },
        .{ "\"indexer_head_dim\": 16", "\"indexer_head_dim\": 128" }, // real width; rotary_dim must fit it
    };
    var txt = try aa.dupe(u8, tiny);
    for (swaps) |s| txt = try std.mem.replaceOwned(u8, aa, txt, s[0], s[1]);
    const cfg = try Config.parse(aa, txt);
    try std.testing.expectEqual(@as(usize, d.hidden), cfg.hidden_size);
}
