//! The vocabulary as a byte trie, for allowed-token masks: walk the trie with the automaton,
//! dropping a subtree at its first rejected byte and taking it whole when every token
//! under it is plain string (or raw tool) text in a state that accepts all such text.
const std = @import("std");
const bpe = @import("bpe.zig");
const ctl = @import("ctl.zig");
const grammar = @import("grammar.zig");
const Grammar = @import("grammar_schema.zig").Grammar;

const f_str: u8 = 1; // every tail is JSON string text: no '"', '\', control bytes; valid UTF-8
const f_raw: u8 = 2; // every tail is raw tool text: no '\n'; valid UTF-8

/// Added tokens that are text inside a grammar; the others never are.
const text_specials = [_][]const u8{ "<tool_call>", "</tool_call>" };

pub const Vocab = struct {
    gpa: std.mem.Allocator,
    rows: usize,
    /// decoded bytes of every id (specials too), for advancing
    text: [][]const u8,
    buf: []u8,
    /// ids in the trie, sorted by bytes
    order: []u32,
    // trie nodes in DFS order; node i's subtree is nodes (i, skip[i]),
    // its tokens order[lo[i]..hi[i]], those ending at it order[lo[i]..own[i]]
    byte: []u8,
    skip: []u32,
    lo: []u32,
    own: []u32,
    hi: []u32,
    flags: []u8,
    /// most characters any token below adds (maxLength bulk check)
    tail: []u8,

    pub fn init(gpa: std.mem.Allocator, tok: *const bpe.Tokenizer, rows: usize) !Vocab {
        const n = @min(rows, tok.id_to_bytes.len);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        const offs = try gpa.alloc(u32, rows + 1);
        defer gpa.free(offs);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        for (0..rows) |i| {
            offs[i] = @intCast(buf.items.len);
            if (i >= n) continue;
            const id: u32 = @intCast(i);
            // a call tag's control token carries ctl.mark (grammar_schema.fixed has it too)
            if (tok.isCtl(id)) try buf.appendSlice(gpa, ctl.mark);
            try tok.appendDecodedToken(gpa, &buf, id);
            const raw = tok.tokenBytes(id);
            if (buf.items.len == offs[i]) continue;
            if (tok.special_to_id.contains(raw) and !isTextSpecial(raw)) continue;
            // a raw 0xFF byte no grammar text accepts could only start a forged mark
            if (!tok.isCtl(id) and std.mem.indexOfScalar(u8, buf.items[offs[i]..], 0xff) != null) continue;
            try ids.append(gpa, id);
        }
        offs[rows] = @intCast(buf.items.len);
        return fromParts(gpa, try buf.toOwnedSlice(gpa), offs, try ids.toOwnedSlice(gpa));
    }

    /// Every non-empty text in the trie (tests).
    pub fn fromTexts(gpa: std.mem.Allocator, texts: []const []const u8) !Vocab {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        const offs = try gpa.alloc(u32, texts.len + 1);
        defer gpa.free(offs);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        for (texts, 0..) |t, i| {
            offs[i] = @intCast(buf.items.len);
            try buf.appendSlice(gpa, t);
            if (t.len > 0) try ids.append(gpa, @intCast(i));
        }
        offs[texts.len] = @intCast(buf.items.len);
        return fromParts(gpa, try buf.toOwnedSlice(gpa), offs, try ids.toOwnedSlice(gpa));
    }

    fn fromParts(gpa: std.mem.Allocator, buf: []u8, offs: []const u32, ids: []u32) !Vocab {
        var v: Vocab = undefined;
        v.gpa = gpa;
        v.rows = offs.len - 1;
        v.buf = buf;
        v.text = try gpa.alloc([]const u8, v.rows);
        for (v.text, 0..) |*t, i| t.* = v.buf[offs[i]..offs[i + 1]];
        std.sort.pdq(u32, ids, v.text, struct {
            fn lt(text: [][]const u8, a: u32, b: u32) bool {
                return switch (std.mem.order(u8, text[a], text[b])) {
                    .lt => true,
                    .gt => false,
                    .eq => a < b,
                };
            }
        }.lt);
        v.order = ids;
        try v.build();
        return v;
    }

    pub fn deinit(v: *Vocab) void {
        const g = v.gpa;
        g.free(v.buf);
        g.free(v.text);
        g.free(v.order);
        inline for (.{ "byte", "skip", "lo", "own", "hi", "flags", "tail" }) |f| g.free(@field(v, f));
    }

    fn build(v: *Vocab) !void {
        const a = v.gpa;
        var byte: std.ArrayList(u8) = .empty;
        var skip: std.ArrayList(u32) = .empty;
        var lo: std.ArrayList(u32) = .empty;
        var own: std.ArrayList(u32) = .empty;
        var hi: std.ArrayList(u32) = .empty;
        var flags: std.ArrayList(u8) = .empty;
        var tail: std.ArrayList(u8) = .empty;
        var path: std.ArrayList(u32) = .empty;
        defer path.deinit(a);
        const lists = .{ &byte, &skip, &lo, &own, &hi, &flags, &tail };
        errdefer inline for (lists) |l| l.deinit(a);

        try addNode(lists, a, 0, 0);
        try path.append(a, 0);
        var prev: []const u8 = "";
        for (v.order, 0..) |id, p| {
            const t = v.text[id];
            const pos: u32 = @intCast(p);
            var l: usize = 0;
            while (l < prev.len and l < t.len and prev[l] == t[l]) l += 1;
            while (path.items.len > l + 1) {
                const nd = path.pop().?;
                skip.items[nd] = @intCast(byte.items.len);
                hi.items[nd] = pos;
            }
            if (l == t.len) {
                own.items[path.items[path.items.len - 1]] += 1; // the same bytes again
            } else {
                for (t[l..]) |b| {
                    try path.append(a, @intCast(byte.items.len));
                    try addNode(lists, a, b, pos);
                }
                own.items[path.items[path.items.len - 1]] = pos + 1;
            }
            for (path.items[1..], 1..) |nd, d| {
                flags.items[nd] &= tailFlags(t[d..]);
                tail.items[nd] = @max(tail.items[nd], chars(t[d..]));
            }
            prev = t;
        }
        const end: u32 = @intCast(v.order.len);
        while (path.pop()) |nd| {
            skip.items[nd] = @intCast(byte.items.len);
            hi.items[nd] = end;
        }
        own.items[0] = 0;
        inline for (.{ "byte", "skip", "lo", "own", "hi", "flags", "tail" }, lists) |f, l| @field(v, f) = try l.toOwnedSlice(a);
    }

    fn addNode(lists: anytype, a: std.mem.Allocator, b: u8, pos: u32) !void {
        try lists[0].append(a, b);
        try lists[1].append(a, 0);
        try lists[2].append(a, pos);
        try lists[3].append(a, pos);
        try lists[4].append(a, pos);
        try lists[5].append(a, f_str | f_raw);
        try lists[6].append(a, 0);
    }

    pub fn nodes(v: *const Vocab) usize {
        return v.byte.len;
    }

    /// Set the bit of every id whose bytes `s` accepts (stops are the caller's).
    pub fn mask(v: *const Vocab, g: *const Grammar, s: *const grammar.State, out: []u64) void {
        @memset(out, 0);
        v.walk(g, 0, s, out);
    }

    fn walk(v: *const Vocab, g: *const Grammar, node: u32, s: *const grammar.State, out: []u64) void {
        var t: grammar.State = undefined;
        var c = node + 1;
        while (c < v.skip[node]) : (c = v.skip[c]) {
            s.copy(&t);
            if (!grammar.step(g, &t, v.byte[c])) continue;
            setAll(out, v.order[v.lo[c]..v.own[c]]);
            if (v.own[c] == v.hi[c]) continue;
            const f = v.flags[c];
            if ((f & f_str != 0 and grammar.inPlainString(g, &t, v.tail[c])) or (f & f_raw != 0 and grammar.inPlainRaw(&t))) {
                setAll(out, v.order[v.own[c]..v.hi[c]]);
            } else v.walk(g, c, &t, out);
        }
    }

    /// The only token the grammar allows next, if there is exactly one (else null).
    /// Forcing a token the model did not choose is only semantics-preserving then:
    /// a merely byte-forced prefix ("=") would split the token the model wants
    /// ("=Bash") and distort every choice after it.
    pub fn single(v: *const Vocab, g: *const Grammar, s: *const grammar.State) ?u32 {
        var out: Single = .{};
        v.walk1(g, 0, s, &out);
        return if (out.n == 1) out.id else null;
    }

    fn walk1(v: *const Vocab, g: *const Grammar, node: u32, s: *const grammar.State, out: *Single) void {
        if (out.n > 1) return;
        var t: grammar.State = undefined;
        var c = node + 1;
        while (c < v.skip[node]) : (c = v.skip[c]) {
            s.copy(&t);
            if (!grammar.step(g, &t, v.byte[c])) continue;
            for (v.order[v.lo[c]..v.own[c]]) |id| {
                out.n += 1;
                out.id = id;
                if (out.n > 1) return;
            }
            if (v.own[c] == v.hi[c]) continue;
            const f = v.flags[c];
            if ((f & f_str != 0 and grammar.inPlainString(g, &t, v.tail[c])) or (f & f_raw != 0 and grammar.inPlainRaw(&t))) {
                for (v.order[v.own[c]..v.hi[c]]) |id| {
                    out.n += 1;
                    out.id = id;
                    if (out.n > 1) return;
                }
            } else v.walk1(g, c, &t, out);
            if (out.n > 1) return;
        }
    }
};

fn setAll(out: []u64, ids: []const u32) void {
    for (ids) |id| out[id >> 6] |= @as(u64, 1) << @intCast(id & 63);
}

const Single = struct { n: u32 = 0, id: u32 = 0 };

fn isTextSpecial(raw: []const u8) bool {
    for (text_specials) |t| if (std.mem.eql(u8, t, raw)) return true;
    return false;
}

/// Characters a tail adds to a string: bytes that start one (255 at most).
fn chars(t: []const u8) u8 {
    var n: usize = 0;
    for (t) |b| n += @intFromBool(b & 0xc0 != 0x80);
    return @intCast(@min(255, n));
}

fn tailFlags(t: []const u8) u8 {
    var f: u8 = f_str | f_raw;
    var u: u8 = 0;
    for (t) |b| {
        u = grammar.utf8Next(u, b) orelse return 0;
        if (b < 0x20 or b == '"' or b == '\\') f &= ~f_str;
        if (b == '\n') f &= ~f_raw;
    }
    return f;
}
