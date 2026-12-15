//! A byte-level pushdown automaton over grammar_schema tables: JSON values (schema
//! keys in declared order, ", " and ": " separators, no other whitespace) and the
//! checkpoint's tool-call format. A frame stack; `step` feeds one byte.
const std = @import("std");
const schema = @import("grammar_schema.zig");
const Grammar = schema.Grammar;
const L = schema.L;

pub const max_depth = 32;
pub const Kind = enum(u8) { root, calls, call, value, obj, arr, str, num, lits, raw, name };

pub const Frame = struct {
    kind: Kind,
    phase: u8 = 0,
    /// str/raw: UTF-8 state (utf8Next); num: 1 for integers
    u: u8 = 0,
    /// str: 1 after '\', 10+k with k hex digits left; raw: terminator bytes matched
    e: u8 = 0,
    node: u16 = 0,
    /// lits: bytes matched so far (a literal may be longer than 65535 bytes)
    pos: u32 = 0,
    /// counters: chars, items, whitespace, digits
    n: u32 = 0,
    /// lits: candidates; call: parameters seen
    mask: u64 = 0,
    /// lits: first literal; obj: next property; call: the tool
    base: u32 = 0,
};

pub const State = struct {
    len: u8 = 0,
    f: [max_depth]Frame = undefined,

    pub fn top(s: *State) *Frame {
        return &s.f[s.len - 1];
    }
    pub fn copy(s: *const State, d: *State) void {
        d.len = s.len;
        @memcpy(d.f[0..s.len], s.f[0..s.len]);
    }
    fn push(s: *State, f: Frame) bool {
        if (s.len == max_depth) return false;
        s.f[s.len] = f;
        s.len += 1;
        return true;
    }
};

/// JSON value with optional leading whitespace (up to 4 of ' ' and '\n').
pub fn jsonRoot() State {
    var s: State = .{};
    _ = s.push(.{ .kind = .root });
    return s;
}
/// One or more tool calls, the first starting at `<tool_call>`.
pub fn callsRoot() State {
    var s: State = .{};
    _ = s.push(.{ .kind = .calls });
    return s;
}
/// One call's body, after its `<tool_call>`.
pub fn callBody() State {
    var s: State = .{};
    _ = s.push(.{ .kind = .call });
    return s;
}

/// UTF-8 validation: high nibble = continuation bytes owed, low = the next byte's range.
pub fn utf8Next(u: u8, b: u8) ?u8 {
    if (u >> 4 == 0) return switch (b) {
        0...0x7f => 0,
        0xc2...0xdf => 0x10,
        0xe0 => 0x21,
        0xed => 0x22,
        0xe1...0xec, 0xee, 0xef => 0x20,
        0xf0 => 0x33,
        0xf1...0xf3 => 0x30,
        0xf4 => 0x34,
        else => null,
    };
    const lo: u8, const hi: u8 = switch (u & 0xf) {
        1 => .{ 0xa0, 0xbf },
        2 => .{ 0x80, 0x9f },
        3 => .{ 0x90, 0xbf },
        4 => .{ 0x80, 0x8f },
        else => .{ 0x80, 0xbf },
    };
    if (b < lo or b > hi) return null;
    return ((u >> 4) - 1) << 4;
}

const Res = enum { consumed, refeed, done_consumed, done_pass, reject };

fn lits(base: u32, mask: u64) Frame {
    return .{ .kind = .lits, .base = base, .mask = mask };
}
fn one(i: u32) Frame {
    return lits(i, 1);
}
fn all(n: u32) u64 {
    return if (n >= 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(n)) - 1;
}

/// Feed one byte; false (state undefined) if the grammar rejects it.
pub fn step(g: *const Grammar, s: *State, b: u8) bool {
    while (s.len > 0) {
        switch (feed(g, s, b)) {
            .consumed => return settle(g, s),
            .refeed => continue,
            .done_consumed => {
                const r = result(g, s.top());
                return pop(g, s, r) and settle(g, s);
            },
            .done_pass => {
                const r = result(g, s.top());
                if (!pop(g, s, r) or !settle(g, s)) return false;
            },
            .reject => return false,
        }
    }
    return false;
}

/// Pop frames that can take nothing more.
fn settle(g: *const Grammar, s: *State) bool {
    while (s.len > 0 and terminal(g, s.top())) {
        if (!pop(g, s, result(g, s.top()))) return false;
    }
    return true;
}

fn pop(g: *const Grammar, s: *State, r: u32) bool {
    s.len -= 1;
    if (s.len == 0) return true;
    return notify(g, s, r);
}

/// Whether the input so far can end here (the stack completes without more bytes).
pub fn canEnd(g: *const Grammar, s0: *const State) bool {
    var s: State = undefined;
    s0.copy(&s);
    while (s.len > 0) {
        if (!completable(g, s.top())) return false;
        if (!pop(g, &s, result(g, s.top())) or !settle(g, &s)) return false;
    }
    return true;
}

/// The bytes the grammar accepts next.
pub fn nextBytes(g: *const Grammar, s: *const State) std.StaticBitSet(256) {
    var set: std.StaticBitSet(256) = .empty;
    var t: State = undefined;
    for (0..256) |b| {
        s.copy(&t);
        if (step(g, &t, @intCast(b))) set.set(b);
    }
    return set;
}

fn litMatch(g: *const Grammar, f: *const Frame, want_len_eq: bool) ?u32 {
    var m = f.mask;
    while (m != 0) : (m &= m - 1) {
        const i: u32 = @ctz(m);
        const l = g.lit(f.base + i);
        if (want_len_eq and l.len == f.pos) return i;
        if (!want_len_eq and l.len > f.pos) return i;
    }
    return null;
}

fn result(g: *const Grammar, f: *const Frame) u32 {
    return if (f.kind == .lits) litMatch(g, f, true) orelse 0 else 0;
}

fn terminal(g: *const Grammar, f: *const Frame) bool {
    return switch (f.kind) {
        .lits => litMatch(g, f, false) == null,
        .root => f.phase == 1,
        .call => f.phase == 9,
        else => false,
    };
}

fn completable(g: *const Grammar, f: *const Frame) bool {
    return switch (f.kind) {
        .lits => litMatch(g, f, true) != null,
        .num => f.phase == 2 or f.phase == 3 or f.phase == 5 or f.phase == 8,
        .root => f.phase == 1,
        .calls => f.phase == 3,
        .call => f.phase == 9,
        else => false,
    };
}

fn isWs(b: u8) bool {
    return b == ' ' or b == '\n';
}
fn isDigit(b: u8) bool {
    return b >= '0' and b <= '9';
}

/// A call's first byte: its control token's mark (grammar_schema.fixed).
const call_start = schema.fixed[L.call_open][0];

fn feed(g: *const Grammar, s: *State, b: u8) Res {
    const f = s.top();
    switch (f.kind) {
        .root => {
            if (isWs(b) and f.n < 4) {
                f.n += 1;
                return .consumed;
            }
            if (b == call_start and g.tools.items.len > 0) {
                f.* = .{ .kind = .calls, .n = f.n }; // tool calls instead of the value
                return .refeed;
            }
            f.phase = 2;
            return if (s.push(.{ .kind = .value, .node = g.root })) .refeed else .reject;
        },
        .calls => {
            if (f.phase == 1 or f.phase == 2) return .reject;
            if (isWs(b) and f.n < 4) {
                f.n += 1;
                return .consumed;
            }
            if (b != call_start) return .reject;
            f.phase = 1;
            return if (s.push(one(L.call_open))) .refeed else .reject;
        },
        .call => {
            if (f.phase == 0) {
                f.phase = 1;
                return if (s.push(one(L.fn_open))) .refeed else .reject;
            }
            if (f.phase != 3) return .reject;
            const t = g.tools.items[f.base];
            const n: u32 = t.b - t.a;
            var m: u64 = 0;
            if (t.any_params or f.mask != all(n)) m |= 1;
            if (requiredSeen(g, t, f.mask)) m |= 2;
            f.phase = 4;
            return if (s.push(lits(L.p_open, m))) .refeed else .reject;
        },
        .value => return value(g, s, b),
        .obj => return obj(g, s, b),
        .arr => return arr(g, s, b),
        .str => return str(g, f, b),
        .num => return num(f, b),
        .lits => {
            var nm: u64 = 0;
            var m = f.mask;
            while (m != 0) : (m &= m - 1) {
                const i: u32 = @ctz(m);
                const l = g.lit(f.base + i);
                if (l.len > f.pos and l[f.pos] == b) nm |= @as(u64, 1) << @intCast(i);
            }
            if (nm != 0) {
                f.mask = nm;
                f.pos += 1;
                return .consumed; // settle pops it once nothing longer remains
            }
            return if (litMatch(g, f, true) != null) .done_pass else .reject;
        },
        .raw => return raw(f, b),
        .name => {
            if (f.phase == 1) return if (b == '\n') .done_consumed else .reject;
            if (b == '>' and f.n > 0) {
                f.phase = 1;
                return .consumed;
            }
            if (b < 0x20 or b == '<' or b == '>') return .reject;
            f.n = 1;
            return .consumed;
        },
    }
}

fn requiredSeen(g: *const Grammar, t: schema.Tool, seen: u64) bool {
    for (g.props.items[t.a..t.b], 0..) |p, j| {
        if (p.required and seen & (@as(u64, 1) << @intCast(j)) == 0) return false;
    }
    return true;
}

/// A child finished with result r (a literal's index); the parent moves on.
fn notify(g: *const Grammar, s: *State, r: u32) bool {
    const f = s.top();
    switch (f.kind) {
        .root => f.phase = 1,
        .calls => switch (f.phase) {
            1 => {
                f.phase = 2;
                return s.push(.{ .kind = .call });
            },
            else => {
                f.phase = 3;
                f.n = 0;
            },
        },
        .call => switch (f.phase) {
            1 => {
                f.phase = 2;
                return s.push(lits(g.names, all(@intCast(g.tools.items.len))));
            },
            2 => {
                f.base = r;
                f.phase = 3;
            },
            4 => {
                if (r == 1) {
                    f.phase = 9;
                    return true;
                }
                f.phase = 6;
                const t = g.tools.items[f.base];
                if (t.any_params) return s.push(.{ .kind = .name });
                return s.push(lits(t.c, all(t.b - t.a) & ~f.mask));
            },
            6 => {
                const t = g.tools.items[f.base];
                if (t.any_params) {
                    f.phase = 8;
                    return s.push(.{ .kind = .value, .node = schema.raw_node });
                }
                f.mask |= @as(u64, 1) << @intCast(r);
                const p = g.props.items[t.a + r];
                if (p.raw) {
                    f.phase = 8;
                    return s.push(.{ .kind = .value, .node = p.node });
                }
                f.phase = 7;
                return s.push(one(L.p_close)) and s.push(.{ .kind = .value, .node = p.node });
            },
            7, 8 => f.phase = 3,
            else => return false,
        },
        .obj => switch (f.phase) {
            2 => {
                // key done: ": " then the value
                const n = g.nodes.items[f.node];
                const child: u16 = if (n.kind == .object) blk: {
                    f.mask |= @as(u64, 1) << @intCast(r);
                    break :blk g.props.items[n.a + r].node;
                } else schema.any_node;
                f.phase = 3; // the value's notify reaches us, the colon's stops at the value
                return s.push(.{ .kind = .value, .node = child }) and s.push(one(L.colon));
            },
            3 => f.phase = 5,
            6 => f.phase = 7,
            else => return false,
        },
        .arr => switch (f.phase) {
            2 => {
                f.n +|= 1;
                f.phase = 3;
            },
            4 => f.phase = 5,
            else => return false,
        },
        // a frame pushed under the one that finished, still to come
        .value, .lits => {},
        else => return false,
    }
    return true;
}

fn value(g: *const Grammar, s: *State, b: u8) Res {
    const f = s.top();
    const n = g.nodes.items[f.node];
    const id = f.node;
    f.* = switch (n.kind) {
        .any => switch (b) {
            '{' => .{ .kind = .obj, .node = schema.any_obj_node },
            '[' => .{ .kind = .arr, .node = schema.any_node },
            '"' => .{ .kind = .str, .node = schema.str_node },
            '-', '0'...'9' => .{ .kind = .num },
            't', 'f', 'n' => lits(L.t, 7),
            else => return .reject,
        },
        .any_obj, .object => .{ .kind = .obj, .node = id },
        .array => .{ .kind = .arr, .node = id },
        .string => .{ .kind = .str, .node = id },
        .integer => .{ .kind = .num, .u = 1 },
        .number => .{ .kind = .num },
        .boolean, .null_, .lits => lits(n.a, all(n.b - n.a)),
        .raw => .{ .kind = .raw },
        .union_ => {
            // the first alternative that takes this byte
            for (g.kids.items[n.a..n.b]) |kid| {
                var t: State = undefined;
                s.copy(&t);
                t.top().* = .{ .kind = .value, .node = kid };
                if (step(g, &t, b)) {
                    t.copy(s);
                    return .consumed;
                }
            }
            return .reject;
        },
    };
    return .refeed;
}

/// Object keys: any property not yet written (JSON Schema does not order keys,
/// so a valid call in any order must survive the mask).
fn keyMask(g: *const Grammar, n: schema.Node, seen: u64) u64 {
    var m: u64 = 0;
    for (g.props.items[n.a..n.b], 0..) |_, j| {
        if (seen & (@as(u64, 1) << @intCast(j)) == 0) m |= @as(u64, 1) << @intCast(j);
    }
    return m;
}

fn canClose(g: *const Grammar, n: schema.Node, seen: u64) bool {
    if (n.kind != .object) return true;
    for (g.props.items[n.a..n.b], 0..) |p, j| if (p.required and seen & (@as(u64, 1) << @intCast(j)) == 0) return false;
    return true;
}

fn obj(g: *const Grammar, s: *State, b: u8) Res {
    const f = s.top();
    const n = g.nodes.items[f.node];
    switch (f.phase) {
        0 => {
            if (b != '{') return .reject;
            f.phase = 1;
            return .consumed;
        },
        1, 7 => {
            if (b == '}' and f.phase == 1 and canClose(g, n, f.mask)) return .done_consumed;
            if (b != '"') return .reject;
            f.phase = 2;
            if (n.kind != .object) return if (s.push(.{ .kind = .str, .node = schema.str_node })) .refeed else .reject;
            const m = keyMask(g, n, f.mask);
            if (m == 0) return .reject;
            return if (s.push(lits(n.c, m))) .refeed else .reject;
        },
        5 => {
            if (b == '}' and canClose(g, n, f.mask)) return .done_consumed;
            if (b != ',' or (n.kind == .object and keyMask(g, n, f.mask) == 0)) return .reject;
            f.phase = 6;
            return if (s.push(one(L.comma))) .refeed else .reject;
        },
        else => return .reject,
    }
}

fn arr(g: *const Grammar, s: *State, b: u8) Res {
    const f = s.top();
    const n = g.nodes.items[f.node];
    const min, const max, const items: u16 = if (n.kind == .array) .{ n.min, n.max, @intCast(n.c) } else .{ 0, schema.none, schema.any_node };
    switch (f.phase) {
        0 => {
            if (b != '[') return .reject;
            f.phase = 1;
            return .consumed;
        },
        1, 3 => {
            if (b == ']' and f.n >= min) return .done_consumed;
            if (f.n >= max) return .reject;
            if (f.phase == 3) {
                if (b != ',') return .reject;
                f.phase = 4;
                return if (s.push(one(L.comma))) .refeed else .reject;
            }
            f.phase = 2;
            return if (s.push(.{ .kind = .value, .node = items })) .refeed else .reject;
        },
        5 => {
            f.phase = 2;
            return if (s.push(.{ .kind = .value, .node = items })) .refeed else .reject;
        },
        else => return .reject,
    }
}

fn str(g: *const Grammar, f: *Frame, b: u8) Res {
    const n = g.nodes.items[f.node];
    if (f.phase == 0) {
        if (b != '"') return .reject;
        f.phase = 1;
        return .consumed;
    }
    if (f.e == 1) {
        switch (b) {
            '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => f.e = 0,
            'u' => f.e = 14,
            else => return .reject,
        }
        return .consumed;
    }
    if (f.e > 10) {
        if (!std.ascii.isHex(b)) return .reject;
        f.e = if (f.e == 11) 0 else f.e - 1;
        return .consumed;
    }
    if (f.u != 0) {
        f.u = utf8Next(f.u, b) orelse return .reject;
        return .consumed;
    }
    if (b == '"') return if (f.n >= n.min) .done_consumed else .reject;
    if (b < 0x20) return .reject;
    if (f.n >= n.max) return .reject;
    // count characters only while a bound needs it, so the state stops changing
    const cap = if (n.max != schema.none) n.max else n.min;
    if (f.n < cap) f.n += 1;
    if (b == '\\') {
        f.e = 1;
        return .consumed;
    }
    f.u = utf8Next(0, b) orelse return .reject;
    return .consumed;
}

fn num(f: *Frame, b: u8) Res {
    const int = f.u == 1;
    const d = isDigit(b);
    const dot = b == '.' and !int;
    const exp = (b == 'e' or b == 'E') and !int;
    switch (f.phase) {
        0, 1 => {
            if (b == '-' and f.phase == 0) {
                f.phase = 1;
            } else if (b == '0') {
                f.phase = 2;
            } else if (d) {
                f.phase = 3;
                f.n = 1;
            } else return .reject;
        },
        2, 3 => {
            if (d and f.phase == 3 and f.n < 16) {
                f.n += 1;
            } else if (dot) {
                f.phase = 4;
            } else if (exp) {
                f.phase = 6;
            } else return .done_pass;
        },
        4 => {
            if (!d) return .reject;
            f.phase = 5;
            f.n = 1;
        },
        5 => {
            if (d and f.n < 16) {
                f.n += 1;
            } else if (exp) {
                f.phase = 6;
            } else return .done_pass;
        },
        6, 7 => {
            if ((b == '+' or b == '-') and f.phase == 6) {
                f.phase = 7;
            } else if (d) {
                f.phase = 8;
                f.n = 1;
            } else return .reject;
        },
        else => {
            if (d and f.n < 3) {
                f.n += 1;
            } else return .done_pass;
        },
    }
    return .consumed;
}

const term = schema.fixed[L.p_close];

fn raw(f: *Frame, b: u8) Res {
    if (f.u != 0) {
        f.u = utf8Next(f.u, b) orelse return .reject;
        return .consumed;
    }
    if (f.e > 0 and b == term[f.e]) {
        f.e += 1;
        return if (f.e == term.len) .done_consumed else .consumed;
    }
    // only "\n" starts the terminator again (no other byte of it is a newline)
    if (b == '\n') {
        f.e = 1;
        return .consumed;
    }
    f.e = 0;
    f.u = utf8Next(0, b) orelse return .reject;
    return .consumed;
}

/// Inside JSON string text with nothing pending: room for `tail` more characters.
pub fn inPlainString(g: *const Grammar, s: *const State, tail: u32) bool {
    if (s.len == 0) return false;
    const f = s.f[s.len - 1];
    if (f.kind != .str or f.phase != 1 or f.e != 0 or f.u != 0) return false;
    const max = g.nodes.items[f.node].max;
    return max == schema.none or max - f.n >= tail;
}

/// Inside a raw tool value with nothing pending.
pub fn inPlainRaw(s: *const State) bool {
    if (s.len == 0) return false;
    const f = s.f[s.len - 1];
    return f.kind == .raw and f.e == 0 and f.u == 0;
}

test {
    _ = @import("grammar_test.zig");
    _ = @import("grammar_fixture.zig");
    _ = @import("grammar_real_test.zig");
}
