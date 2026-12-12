//! serve with the scheduler: concurrent streams over sockets, each the reply it gets alone.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const http = @import("http.zig");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;

/// Every id of the tiny model decodes to its own text ("t12 "); the specials are 300, 301.
pub fn tokenizer(alloc: std.mem.Allocator) !bpe.Tokenizer {
    var j: std.ArrayList(u8) = .empty;
    defer j.deinit(alloc);
    try j.appendSlice(alloc, "{\"added_tokens\":[{\"id\":300,\"content\":\"<|im_end|>\",\"special\":true},{\"id\":301,\"content\":\"<|im_start|>\",\"special\":true}],\"model\":{\"type\":\"BPE\",\"merges\":[],\"vocab\":{");
    for (0..300) |i| {
        if (i < 26) try j.print(alloc, "\"{c}\":{d},", .{ @as(u8, @intCast('a' + i)), i }) else try j.print(alloc, "\"t{d} \":{d},", .{ i, i });
    }
    j.items.len -= 1;
    try j.appendSlice(alloc, "}}}");
    return bpe.Tokenizer.loadHuggingFaceJson(alloc, j.items);
}

pub const Peer = struct {
    req: []const u8,
    limit: usize = std.math.maxInt(usize), // hang up after this many bytes
    body: std.ArrayList(u8) = .empty,

    pub fn run(p: *Peer, cfg: http.ServerConfig) void {
        var fds: [2]libc.fd_t = undefined;
        _ = libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds);
        var small: c_int = 1; // the reply cannot run ahead of the peer
        _ = libc.setsockopt(fds[0], libc.SOL.SOCKET, libc.SO.SNDBUF, &small, @sizeOf(c_int));
        _ = libc.write(fds[1], p.req.ptr, p.req.len);
        _ = libc.shutdown(fds[1], libc.SHUT.WR);
        const t = std.Thread.spawn(.{}, http.testConnection, .{ testing.allocator, cfg, fds[0] }) catch return;
        var buf: [512]u8 = undefined;
        while (p.body.items.len < p.limit) {
            const n = libc.read(fds[1], &buf, buf.len);
            if (n <= 0) break;
            p.body.appendSlice(testing.allocator, buf[0..@intCast(n)]) catch break;
        }
        _ = libc.close(fds[1]);
        t.join();
    }

    /// The reply without its timings and keep-alives.
    fn text(p: *const Peer, out: *std.ArrayList(u8)) !void {
        var it = std.mem.splitSequence(u8, p.body.items, "\n\n");
        while (it.next()) |ev| {
            const k = ": keep-alive";
            const line = if (std.mem.lastIndexOf(u8, ev, k)) |at| ev[at + k.len ..] else ev;
            if (std.mem.indexOf(u8, line, "timings") != null) continue;
            const c = "\"created\":"; // a clock reading: differs between two runs
            if (std.mem.indexOf(u8, line, c)) |at| {
                var end = at + c.len;
                while (end < line.len and std.ascii.isDigit(line[end])) end += 1;
                try out.appendSlice(testing.allocator, line[0 .. at + c.len]);
                try out.appendSlice(testing.allocator, line[end..]);
            } else try out.appendSlice(testing.allocator, line);
        }
    }
};

fn chat(comptime content: []const u8, comptime max: []const u8) []const u8 {
    return "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"stream\":true,\"max_tokens\":" ++ max ++ ",\"messages\":[{\"role\":\"user\",\"content\":\"" ++ content ++ "\"}]}";
}

test "serve batches concurrent streams: each gets its own reply; one leaving stops alone" {
    var previous: libc.Sigaction = undefined;
    _ = libc.sigaction(.PIPE, &.{ .handler = .{ .handler = libc.SIG.IGN }, .mask = std.mem.zeroes(libc.sigset_t), .flags = 0 }, &previous);
    defer _ = libc.sigaction(.PIPE, &previous, null);
    const alloc = testing.allocator;
    var tok = try tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var slots = try Slots.init(alloc, &model, .{ .max_context = 4096 }, 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(alloc, testing.io, &slots, .{ .chunk = 64 });
    defer s.destroy();
    try s.start();
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &slots, .scheduler = s, .tokenizer = &tok, .max_tokens = 64, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };
    const reqs = [_][]const u8{ chat("abc", "40"), chat("cabbage", "48"), chat("zz", "30") };
    // alone, one after another
    var solo: [reqs.len]Peer = undefined;
    for (&solo, reqs) |*p, r| {
        p.* = .{ .req = r };
        p.run(cfg);
    }
    defer for (&solo) |*p| p.body.deinit(alloc);
    // together, a fourth client hanging up early (it waits for a seat: three slots)
    var many: [reqs.len + 1]Peer = undefined;
    for (many[0..reqs.len], reqs) |*p, r| p.* = .{ .req = r };
    many[reqs.len] = .{ .req = chat("hello", "60"), .limit = 300 };
    defer for (&many) |*p| p.body.deinit(alloc);
    var ts: [many.len]std.Thread = undefined;
    s.hold.store(true, .release); // all three in before the first tick
    for (&many, &ts) |*p, *t| t.* = try std.Thread.spawn(.{}, Peer.run, .{ p, cfg });
    while (s.waiting() < reqs.len) std.Thread.yield() catch {};
    s.hold.store(false, .release);
    for (ts) |t| t.join();
    for (&solo, many[0..reqs.len]) |*a, *b| {
        var x: std.ArrayList(u8) = .empty;
        defer x.deinit(alloc);
        var y: std.ArrayList(u8) = .empty;
        defer y.deinit(alloc);
        try a.text(&x);
        try b.text(&y);
        try testing.expect(std.mem.indexOf(u8, x.items, "[DONE]") != null);
        try testing.expect(std.mem.indexOf(u8, x.items, "_content\":\"t") != null);
        try testing.expectEqualStrings(x.items, y.items);
    }
    try testing.expect(s.max_batch >= 2);
    while (s.seats.load(.acquire) != 0) std.Thread.yield() catch {};
    for (slots.busy) |b| try testing.expect(!b);

    // API-03: every seat taken past the queue timeout is 503 / 529 with Retry-After
    s.seats.store(slots.sessions.len, .release);
    defer s.seats.store(0, .release);
    var q = cfg;
    q.queue_timeout_ms = 100;
    for ([_][2][]const u8{ .{ chat("abc", "4"), "503" }, .{ "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}", "529" } }) |c| {
        var p: Peer = .{ .req = c[0] };
        defer p.body.deinit(alloc);
        p.run(q);
        try testing.expectStringStartsWith(p.body.items, "HTTP/1.1 ");
        try testing.expectStringStartsWith(p.body.items["HTTP/1.1 ".len..], c[1]);
        try testing.expect(std.mem.indexOf(u8, p.body.items, "Retry-After: 10\r\n") != null);
    }
}
