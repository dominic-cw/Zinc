//! JSON Schema and tool lists -> the node tables the byte automaton (grammar.zig) walks.
//! Supported: type (and type lists), properties/required (keys in declared order),
//! items/minItems/maxItems, minLength/maxLength, enum, const, anyOf/oneOf (picked by the
//! first byte), $ref into $defs/definitions. Other keywords are ignored.
const std = @import("std");
const ctl = @import("ctl.zig");
const pyjson = @import("pyjson.zig");
const Value = std.json.Value;

pub const Id = u16;
pub const Kind = enum(u8) { any, any_obj, object, array, string, integer, number, boolean, null_, lits, union_, raw };
pub const none = std.math.maxInt(u32);

pub const Node = struct {
    kind: Kind,
    /// object: props[a..b]; lits: lits[a..b]; union: kids[a..b]
    a: u32 = 0,
    b: u32 = 0,
    /// array items; object key lits start at lits[c]
    c: u32 = 0,
    min: u32 = 0,
    max: u32 = none,
};

/// raw: a tool value that ends with its own "\n</parameter>\n"
pub const Prop = struct { node: Id, required: bool, raw: bool = false };

pub const Tool = struct {
    /// params props[a..b], their key lits ("KEY>\n") at lits[c..]
    a: u32,
    b: u32,
    c: u32,
    any_params: bool,
};

/// Literals the call frames use, at lits[0..fixed.len].
/// The call tags carry ctl.mark, as their control tokens' text does in the Vocab: the
/// same characters as ordinary tokens never open or close a call.
pub const fixed = [_][]const u8{ "\n<function=", "<parameter=", "</function>\n" ++ ctl.mark ++ "</tool_call>", "\n</parameter>\n", ctl.mark ++ "<tool_call>", "true", "false", "null", ": ", ", " };
pub const L = struct {
    pub const fn_open = 0;
    pub const p_open = 1;
    pub const fn_close = 2;
    pub const p_close = 3;
    pub const call_open = 4;
    pub const t = 5;
    pub const colon = 8;
    pub const comma = 9;
};

pub const Grammar = struct {
    nodes: std.ArrayList(Node) = .empty,
    props: std.ArrayList(Prop) = .empty,
    lits: std.ArrayList([]const u8) = .empty,
    kids: std.ArrayList(Id) = .empty,
    tools: std.ArrayList(Tool) = .empty,
    /// tool names ("NAME>\n") at lits[names..][0..tools.len]
    names: u32 = 0,
    root: Id = 0,

    pub fn lit(g: *const Grammar, i: u32) []const u8 {
        return g.lits.items[i];
    }
};

const Compiler = struct {
    a: std.mem.Allocator,
    g: *Grammar,
    root: Value,
    refs: std.StringHashMapUnmanaged(Id) = .empty,
    depth: u32 = 0,

    fn add(c: *Compiler, n: Node) !Id {
        if (c.g.nodes.items.len >= std.math.maxInt(Id)) return error.SchemaTooLarge;
        try c.g.nodes.append(c.a, n);
        return @intCast(c.g.nodes.items.len - 1);
    }

    fn node(c: *Compiler, v: Value) anyerror!Id {
        c.depth += 1;
        defer c.depth -= 1;
        if (c.depth > 64) return c.add(.{ .kind = .any }); // deeper than this: any value
        if (v != .object) return c.add(.{ .kind = .any });
        const o = v.object;
        if (o.get("$ref")) |r| if (r == .string) return c.ref(r.string);
        if (o.get("const")) |k| return c.enumOf(&.{k});
        if (o.get("enum")) |e| if (e == .array and e.array.items.len > 0) return c.enumOf(e.array.items);
        if (o.get("anyOf") orelse o.get("oneOf")) |alts| if (alts == .array and alts.array.items.len > 0) {
            var ids: std.ArrayList(Id) = .empty;
            for (alts.array.items) |alt| try ids.append(c.a, try c.node(alt));
            if (c.ambiguous(ids.items)) return c.add(.{ .kind = .any }); // overlapping first bytes: raw value
            return c.union_(ids.items);
        };
        if (o.get("type")) |t| switch (t) {
            .string => |s| return c.typed(o, s),
            .array => |list| return c.unionFromTypes(o, list),
            else => {},
        };
        if (o.get("properties") != null) return c.typed(o, "object");
        return c.add(.{ .kind = .any });
    }

    fn union_(c: *Compiler, ids: []const Id) !Id {
        if (ids.len == 1) return ids[0];
        const a: u32 = @intCast(c.g.kids.items.len);
        try c.g.kids.appendSlice(c.a, ids);
        return c.add(.{ .kind = .union_, .a = a, .b = @intCast(c.g.kids.items.len) });
    }

    fn unionFromTypes(c: *Compiler, o: std.json.ObjectMap, list: std.json.Array) !Id {
        var ids: std.ArrayList(Id) = .empty;
        for (list.items) |x| if (x == .string) try ids.append(c.a, try c.typed(o, x.string));
        if (ids.items.len == 0) return c.add(.{ .kind = .any });
        if (c.ambiguous(ids.items)) return c.add(.{ .kind = .any });
        return c.union_(ids.items);
    }

    /// A $ref under construction is a placeholder `.any` node whose real kind
    /// is not known yet; a union holding one cannot be judged ambiguous by
    /// first bytes (its real first byte is narrower), so keep the union.
    fn ambiguous(c: *Compiler, ids: []const Id) bool {
        for (ids) |id| {
            var it = c.refs.valueIterator();
            while (it.next()) |v| if (v.* == id and c.g.nodes.items[id].kind == .any) return false;
        }
        return ambiguousUnion(c.g, ids);
    }

    fn int(o: std.json.ObjectMap, key: []const u8, default: u32) u32 {
        const v = o.get(key) orelse return default;
        return if (v == .integer and v.integer >= 0) @intCast(@min(v.integer, none - 1)) else default;
    }

    fn typed(c: *Compiler, o: std.json.ObjectMap, t: []const u8) !Id {
        const eq = std.mem.eql;
        if (eq(u8, t, "string")) return c.add(.{ .kind = .string, .min = int(o, "minLength", 0), .max = int(o, "maxLength", none) });
        if (eq(u8, t, "integer")) return c.add(.{ .kind = .integer });
        if (eq(u8, t, "number")) return c.add(.{ .kind = .number });
        if (eq(u8, t, "boolean")) return c.add(.{ .kind = .boolean, .a = L.t, .b = L.t + 2 });
        if (eq(u8, t, "null")) return c.add(.{ .kind = .null_, .a = L.t + 2, .b = L.t + 3 });
        if (eq(u8, t, "array")) {
            const items = if (o.get("items")) |i| try c.node(i) else try c.add(.{ .kind = .any });
            return c.add(.{ .kind = .array, .c = items, .min = int(o, "minItems", 0), .max = int(o, "maxItems", none) });
        }
        if (eq(u8, t, "object")) {
            const ps = o.get("properties") orelse return c.add(.{ .kind = .any_obj });
            if (ps != .object or ps.object.count() == 0) return c.add(.{ .kind = .any_obj });
            if (ps.object.count() > 64) return c.add(.{ .kind = .any_obj }); // too many to track: any keys
            // additionalProperties (and friends) that admit undeclared keys: track
            // declared keys but also allow any key, by degrading to any object
            if (admitsExtraKeys(o)) return c.add(.{ .kind = .any_obj });
            const r = try c.props(ps.object, o.get("required"), false);
            return c.add(.{ .kind = .object, .a = r.a, .b = r.b, .c = r.c });
        }
        return c.add(.{ .kind = .any });
    }

    /// Properties into props, their key literals (JSON `"key"` or tool `KEY>\n`) into lits.
    fn props(c: *Compiler, ps: std.json.ObjectMap, req: ?Value, tool: bool) !struct { a: u32, b: u32, c: u32 } {
        var nodes: std.ArrayList(Prop) = .empty;
        var keys: std.ArrayList([]const u8) = .empty;
        var it = ps.iterator();
        while (it.next()) |kv| {
            var key: std.ArrayList(u8) = .empty;
            if (tool) {
                try key.print(c.a, "{s}>\n", .{kv.key_ptr.*});
            } else try pyjson.string(c.a, &key, kv.key_ptr.*);
            try keys.append(c.a, key.items);
            const raw = tool and isRaw(kv.value_ptr.*);
            const n = if (raw) try c.rawNode(kv.value_ptr.*) else try c.node(kv.value_ptr.*);
            try nodes.append(c.a, .{ .node = n, .required = required(req, kv.key_ptr.*), .raw = raw });
        }
        const a: u32 = @intCast(c.g.props.items.len);
        try c.g.props.appendSlice(c.a, nodes.items);
        const l: u32 = @intCast(c.g.lits.items.len);
        try c.g.lits.appendSlice(c.a, keys.items);
        return .{ .a = a, .b = @intCast(c.g.props.items.len), .c = l };
    }

    fn enumOf(c: *Compiler, vals: []const Value) !Id {
        if (vals.len > 64) return c.add(.{ .kind = .any });
        const a: u32 = @intCast(c.g.lits.items.len);
        for (vals) |v| {
            var out: std.ArrayList(u8) = .empty;
            try pyjson.dumps(c.a, &out, v);
            try c.g.lits.append(c.a, out.items);
        }
        return c.add(.{ .kind = .lits, .a = a, .b = @intCast(c.g.lits.items.len) });
    }

    /// A tool's string parameter: raw text, or one of its enum strings written bare.
    fn rawNode(c: *Compiler, v: Value) !Id {
        if (v == .object) if (v.object.get("enum")) |e| if (e == .array and e.array.items.len > 0 and e.array.items.len <= 64) {
            const a: u32 = @intCast(c.g.lits.items.len);
            for (e.array.items) |x| {
                if (x != .string) break;
                try c.g.lits.append(c.a, try std.mem.concat(c.a, u8, &.{ x.string, "\n</parameter>\n" }));
            } else return c.add(.{ .kind = .lits, .a = a, .b = @intCast(c.g.lits.items.len) });
            c.g.lits.shrinkRetainingCapacity(a);
        };
        return c.add(.{ .kind = .raw });
    }

    fn ref(c: *Compiler, r: []const u8) !Id {
        if (c.refs.get(r)) |id| return id;
        const name = if (std.mem.startsWith(u8, r, "#/$defs/")) r[8..] else if (std.mem.startsWith(u8, r, "#/definitions/")) r[14..] else return c.add(.{ .kind = .any });
        if (std.mem.eql(u8, r, "#")) return c.add(.{ .kind = .any });
        const defs = c.root.object.get(if (r[2] == '$') "$defs" else "definitions") orelse return c.add(.{ .kind = .any });
        const target = if (defs == .object) defs.object.get(name) else null;
        // a placeholder first, so a recursive reference finds it
        const id = try c.add(.{ .kind = .any });
        try c.refs.put(c.a, r, id);
        const real = try c.node(target orelse return id);
        c.g.nodes.items[id] = c.g.nodes.items[real];
        return id;
    }
};

/// True when the schema explicitly admits undeclared keys through a schema of
/// their own (additionalProperties as a schema, patternProperties): forcing
/// only the declared keys would reject valid values, so degrade to any object.
/// A merely absent additionalProperties keeps the strict declared-key grammar
/// (existing behaviour; a stray key drops the constraint instead of failing).
fn admitsExtraKeys(o: std.json.ObjectMap) bool {
    if (o.get("patternProperties") != null or o.get("propertyNames") != null) return true;
    const ap = o.get("additionalProperties") orelse return false;
    return ap != .bool;
}

/// First byte(s) a node kind can start with, for union ambiguity.
fn firstBytes(g: *const Grammar, id: Id, out: *[256]bool) void {
    const n = g.nodes.items[id];
    switch (n.kind) {
        .any => for ("{\"[-0123456789tfn") |b| {
            out[b] = true;
        },
        .any_obj, .object => out['{'] = true,
        .array => out['['] = true,
        .string => out['"'] = true,
        .integer, .number => {
            out['-'] = true;
            for ('0'..'9') |b| out[@intCast(b)] = true;
        },
        .boolean, .null_, .lits => {
            for (g.lits.items[n.a..n.b]) |l| if (l.len > 0) {
                out[l[0]] = true;
            };
        },
        .union_ => for (g.kids.items[n.a..n.b]) |kid| firstBytes(g, kid, out),
        .raw => {},
    }
}

/// Two alternatives sharing a first byte cannot both be reached (the automaton
/// commits to the first that takes the byte), so the union degrades to any.
fn ambiguousUnion(g: *const Grammar, ids: []const Id) bool {
    var seen: [256]bool = @splat(false);
    for (ids) |id| {
        var mine: [256]bool = @splat(false);
        firstBytes(g, id, &mine);
        for (0..256) |b| if (mine[b]) {
            if (seen[b]) return true;
            seen[b] = true;
        };
    }
    return false;
}

fn required(req: ?Value, key: []const u8) bool {
    const r = req orelse return false;
    if (r != .array) return false;
    for (r.array.items) |x| if (x == .string and std.mem.eql(u8, x.string, key)) return true;
    return false;
}

/// tool_call.zig's rule: a declared string (also in a type list) or no type is raw text.
fn isRaw(v: Value) bool {
    if (v != .object) return true;
    const t = v.object.get("type") orelse return v.object.get("enum") == null or isStringEnum(v);
    switch (t) {
        .string => |s| return std.mem.eql(u8, s, "string"),
        .array => |list| {
            for (list.items) |x| if (x == .string and std.mem.eql(u8, x.string, "string")) return true;
            return false;
        },
        else => return true,
    }
}

fn isStringEnum(v: Value) bool {
    const e = v.object.get("enum").?;
    if (e != .array) return true;
    for (e.array.items) |x| if (x != .string) return false;
    return true;
}

/// Nodes every grammar has.
pub const any_node: Id = 0;
pub const any_obj_node: Id = 1;
pub const str_node: Id = 2;
pub const raw_node: Id = 3;

fn init(a: std.mem.Allocator, g: *Grammar) !void {
    try g.lits.appendSlice(a, &fixed);
    try g.nodes.appendSlice(a, &.{ .{ .kind = .any }, .{ .kind = .any_obj }, .{ .kind = .string }, .{ .kind = .raw } });
}

/// A grammar for one JSON value; `schema` null means any JSON value.
pub fn fromSchema(a: std.mem.Allocator, schema: ?Value) !Grammar {
    var g: Grammar = .{};
    try init(a, &g);
    var c: Compiler = .{ .a = a, .g = &g, .root = schema orelse .null };
    g.root = if (schema) |s| try c.node(s) else try c.add(.{ .kind = .any });
    return g;
}

/// A JSON value, or (if `tools` is not empty) tool calls instead; tools it cannot hold
/// are left out.
pub fn fromSchemaAndTools(a: std.mem.Allocator, sch: ?Value, tools: []const Value) !Grammar {
    var g = if (tools.len > 0) fromTools(a, tools, null) catch |e| switch (e) {
        error.OutOfMemory => return e,
        else => return fromSchema(a, sch),
    } else return fromSchema(a, sch);
    var c: Compiler = .{ .a = a, .g = &g, .root = sch orelse .null };
    g.root = if (sch) |s| try c.node(s) else try c.add(.{ .kind = .any });
    return g;
}

pub fn field(v: ?Value, key: []const u8) ?Value {
    const val = v orelse return null;
    return if (val == .object) val.object.get(key) else null;
}

/// A grammar for tool calls; `only` limits the names to one tool.
pub fn fromTools(a: std.mem.Allocator, tools: []const Value, only: ?[]const u8) !Grammar {
    var g: Grammar = .{};
    try init(a, &g);
    var names: std.ArrayList([]const u8) = .empty;
    for (tools) |t| {
        const f = field(t, "function") orelse t;
        const n = field(f, "name") orelse continue;
        if (n != .string) continue;
        if (only) |o| if (!std.mem.eql(u8, o, n.string)) continue;
        // Over the 64-tool cap: an error, so `auto` goes unconstrained and
        // `required` (a caller that demanded a call) fails its 400, instead of
        // silently dropping tools 65+ (uncallable) from a forced call.
        if (g.tools.items.len == 64) return error.TooManyTools;
        const schema = field(f, "parameters") orelse field(f, "input_schema");
        var c: Compiler = .{ .a = a, .g = &g, .root = schema orelse .null };
        const ps = field(schema, "properties");
        if (ps != null and ps.? == .object and ps.?.object.count() > 64) return error.TooManyProperties;
        if (ps != null and ps.? == .object and ps.?.object.count() > 0) {
            const r = try c.props(ps.?.object, field(schema, "required"), true);
            try g.tools.append(a, .{ .a = r.a, .b = r.b, .c = r.c, .any_params = false });
        } else try g.tools.append(a, .{ .a = 0, .b = 0, .c = 0, .any_params = ps == null });
        try names.append(a, try std.fmt.allocPrint(a, "{s}>\n", .{n.string}));
    }
    if (g.tools.items.len == 0) return error.NoSuchTool;
    g.names = @intCast(g.lits.items.len);
    try g.lits.appendSlice(a, names.items);
    return g;
}
