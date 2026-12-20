//! Images through `zn serve` as the llama.cpp web UI sends them: a large PNG screenshot as a
//! data URL in an OpenAI stream with return_progress, on the tiny model and a tiny encoder.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const http = @import("http.zig");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");

/// An RGB PNG (stored deflate: no compression).
fn png(a: std.mem.Allocator, w: usize, h: usize, rgb: []const u8) ![]u8 {
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(a);
    for (0..h) |y| {
        try raw.append(a, 0);
        try raw.appendSlice(a, rgb[y * w * 3 ..][0 .. w * 3]);
    }
    var z: std.ArrayList(u8) = .empty;
    defer z.deinit(a);
    try z.appendSlice(a, &.{ 0x78, 0x01 });
    var off: usize = 0;
    while (off < raw.items.len) {
        const n = @min(65535, raw.items.len - off);
        const last = off + n == raw.items.len;
        try z.append(a, @intFromBool(last));
        const len: u16 = @intCast(n);
        try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u16, len)));
        try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u16, ~len)));
        try z.appendSlice(a, raw.items[off..][0..n]);
        off += n;
    }
    try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToBig(u32, std.hash.Adler32.hash(raw.items))));
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "\x89PNG\r\n\x1a\n");
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], @intCast(w), .big);
    std.mem.writeInt(u32, ihdr[4..8], @intCast(h), .big);
    ihdr[8..13].* = .{ 8, 2, 0, 0, 0 };
    for ([_]struct { t: []const u8, d: []const u8 }{ .{ .t = "IHDR", .d = &ihdr }, .{ .t = "IDAT", .d = z.items }, .{ .t = "IEND", .d = "" } }) |ch| {
        try out.appendSlice(a, &std.mem.toBytes(std.mem.nativeToBig(u32, @intCast(ch.d.len))));
        try out.appendSlice(a, ch.t);
        try out.appendSlice(a, ch.d);
        var crc = std.hash.Crc32.init();
        crc.update(ch.t);
        crc.update(ch.d);
        try out.appendSlice(a, &std.mem.toBytes(std.mem.nativeToBig(u32, crc.final())));
    }
    return out.toOwnedSlice(a);
}

/// A w x h "screenshot" (bands and a gradient) as a base64 PNG.
fn screenshot(a: std.mem.Allocator, w: usize, h: usize) ![]u8 {
    const rgb = try a.alloc(u8, w * h * 3);
    defer a.free(rgb);
    for (0..h) |y| for (0..w) |x| {
        const p = rgb[(y * w + x) * 3 ..][0..3];
        p.* = .{ @truncate(x), @truncate(y), if ((y / 40) % 2 == 0) 230 else 40 };
    };
    const bytes = try png(a, w, h, rgb);
    defer a.free(bytes);
    const out = try a.alloc(u8, std.base64.standard.Encoder.calcSize(bytes.len));
    _ = std.base64.standard.Encoder.encode(out, bytes);
    return out;
}

/// The UI's request: OpenAI messages with a text part and an image_url part, streamed.
fn uiRequest(a: std.mem.Allocator, b64: []const u8) ![]u8 {
    const body = try std.fmt.allocPrint(a,
        \\{{"messages":[{{"role":"user","content":[{{"type":"text","text":"is vision working"}},{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{s}"}}}}]}}],"stream":true,"return_progress":true,"sse_ping_interval":1,"timings_per_token":true,"reasoning_format":"auto","max_tokens":3}}
    , .{b64});
    defer a.free(body);
    return std.fmt.allocPrint(a, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:8080\r\nOrigin: http://localhost:8080\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
}

const tok_json =
    \\{"added_tokens":[{"id":4,"content":"<|im_end|>","special":true},{"id":5,"content":"<|im_start|>","special":true},
    \\ {"id":8,"content":"<|vision_start|>","special":true},{"id":9,"content":"<|image_pad|>","special":true},
    \\ {"id":10,"content":"<|vision_end|>","special":true}],
    \\ "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"hi":3},"merges":[]}}
;

/// One connection: the request written from a thread (it is larger than the socket buffer),
/// which then reads the reply. One thread for both: on Windows (the loopback socketpair
/// shim) a blocking recv beside a blocking send on the same socket can stall the send, and
/// the server's poll then sees nothing for its 30 s (408) with the request half sent.
fn exchange(a: std.mem.Allocator, cfg: http.ServerConfig, in: []const u8) ![]u8 {
    var fds: [2]libc.fd_t = undefined;
    if (libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds) != 0) return error.Socket;
    defer _ = libc.close(fds[1]);
    var reply: std.ArrayList(u8) = .empty;
    errdefer reply.deinit(a);
    const C = struct {
        fn run(fd: libc.fd_t, bytes: []const u8, out: *std.ArrayList(u8), al: std.mem.Allocator) void {
            var off: usize = 0;
            while (off < bytes.len) {
                const n = libc.write(fd, bytes[off..].ptr, bytes.len - off);
                if (n <= 0) break;
                off += @intCast(n);
            }
            var buf: [4096]u8 = undefined;
            while (true) {
                const n = libc.read(fd, &buf, buf.len);
                if (n <= 0) return;
                out.appendSlice(al, buf[0..@intCast(n)]) catch return;
            }
        }
    };
    const t = try std.Thread.spawn(.{}, C.run, .{ fds[1], in, &reply, a });
    http.connection(a, cfg, fds[0]); // closes fds[0]
    t.join();
    return reply.toOwnedSlice(a);
}

fn count(hay: []const u8, needle: []const u8) usize {
    return std.mem.count(u8, hay, needle);
}

test "a UI-shaped screenshot request streams progress, then a reply; a cached resend skips the encode" {
    const gpa = std.testing.allocator;
    try http.ignoreSigpipe(null);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(gpa, tok_json);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    const vc: engine.vision.VConfig = .{ .depth = 2, .hidden = 16, .heads = 2, .inter = 24, .out = model.cfg.hidden_size, .pos_side = 4 };
    const v = try engine.vision_rand.make(arena.allocator(), 4, vc, .f32, false);
    var cache: engine.vision_input.Cache = .{ .a = gpa };
    defer cache.deinit();
    // the smallest budget keeps the debug-build encode short; the budget test covers the default
    const cfg: http.ServerConfig = .{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = 3, .vision = &v, .image_max_pixels = engine.image.min_pixels, .image_cache = &cache };

    const b64 = try screenshot(gpa, 1700, 1100);
    defer gpa.free(b64);
    const req = try uiRequest(gpa, b64);
    defer gpa.free(req);
    const r1 = try exchange(gpa, cfg, req);
    defer gpa.free(r1);
    try std.testing.expectStringStartsWith(r1, "HTTP/1.1 200 OK");
    try std.testing.expectEqual(1, count(r1, "HTTP/1.1"));
    // a progress record at once, then one per layer, then the reply
    try std.testing.expectEqual(1 + vc.depth, count(r1, "\"prompt_progress\""));
    try std.testing.expect(std.mem.indexOf(u8, r1, "\"processed\":2,") != null);
    const first_delta = std.mem.indexOf(u8, r1, "\"delta\"") orelse return error.NoReply;
    try std.testing.expect(std.mem.lastIndexOf(u8, r1, "prompt_progress").? < first_delta);
    try std.testing.expect(std.mem.endsWith(u8, r1, "data: [DONE]\n\n"));
    try std.testing.expect(std.mem.indexOf(u8, r1, "\"error\"") == null);

    // the UI resends the image next turn: from the cache, no encode and no progress
    const r2 = try exchange(gpa, cfg, req);
    defer gpa.free(r2);
    try std.testing.expectStringStartsWith(r2, "HTTP/1.1 200 OK");
    try std.testing.expectEqual(0, count(r2, "\"prompt_progress\""));
    try std.testing.expect(std.mem.endsWith(u8, r2, "data: [DONE]\n\n"));

    // an image that does not decode is a 400 before any stream starts
    const bad = try uiRequest(gpa, "iVBORw0KGgoAAAAA");
    defer gpa.free(bad);
    const r3 = try exchange(gpa, cfg, bad);
    defer gpa.free(r3);
    try std.testing.expectStringStartsWith(r3, "HTTP/1.1 400");
    try std.testing.expect(std.mem.indexOf(u8, r3, "could not be decoded") != null);

    // image tokens past the context: a 400 too, not an error inside a started stream
    session.max_context = 64;
    const r4 = try exchange(gpa, cfg, req);
    defer gpa.free(r4);
    try std.testing.expectStringStartsWith(r4, "HTTP/1.1 400");
    try std.testing.expect(std.mem.indexOf(u8, r4, "context limit") != null);
}

test "budgets: unset is the CPU's 1024 tokens without a GPU, shrinks to the room; larger set budgets give more" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const vc: engine.vision.VConfig = .{ .depth = 1, .hidden = 8, .heads = 2, .inter = 8, .out = 8, .pos_side = 2 };
    const v = try engine.vision_rand.make(arena.allocator(), 1, vc, .f32, false);
    const b64 = try screenshot(gpa, 1700, 1100);
    defer gpa.free(b64);
    const pad = 9;
    const vi = engine.vision_input;
    try std.testing.expectEqual(engine.image.cpu_max_pixels, vi.budget(&v, .{}, 1));
    try std.testing.expectEqual(300 * 1024, vi.budget(&v, .{ .room = 600 }, 2));
    try std.testing.expectEqual(engine.image.min_pixels, vi.budget(&v, .{ .room = 0 }, 1));
    try std.testing.expectEqual(5000, vi.budget(&v, .{ .max_pixels = 5000, .room = 0 }, 1));
    var last: usize = 0;
    for ([_]?usize{ engine.image.cpu_max_pixels / 2, null, engine.image.max_pixels }) |px| {
        var p = try vi.plan(gpa, &v, &.{pad}, pad, &.{b64}, .{ .max_pixels = px });
        defer p.deinit(gpa);
        const n = vi.tokens(p, &v);
        try std.testing.expect(n * 4 * 16 * 16 <= px orelse engine.image.cpu_max_pixels);
        try std.testing.expect(n > last);
        if (px == null) try std.testing.expect(n > 900);
        last = n;
    }
    // the native limit keeps a 1700 x 1100 screenshot whole (1696 x 1088: 1802 tokens)
    try std.testing.expectEqual(1802, last);
}

test "with the scheduler an image encode waits for its pause (pool, GPU, image cache)" {
    const gpa = std.testing.allocator;
    try http.ignoreSigpipe(null);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(gpa, tok_json);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    const Slots = @import("slots.zig").Slots;
    var slots = try Slots.init(gpa, &model, .{ .max_context = 4096 }, 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try @import("scheduler.zig").Scheduler.create(gpa, std.testing.io, &slots, .{});
    defer s.destroy();
    try s.start();
    const vc: engine.vision.VConfig = .{ .depth = 2, .hidden = 16, .heads = 2, .inter = 24, .out = model.cfg.hidden_size, .pos_side = 4 };
    const v = try engine.vision_rand.make(arena.allocator(), 4, vc, .f32, false);
    var cache: engine.vision_input.Cache = .{ .a = gpa };
    defer cache.deinit();
    const cfg: http.ServerConfig = .{ .slots = &slots, .scheduler = s, .tokenizer = &tok, .max_tokens = 3, .vision = &v, .image_max_pixels = engine.image.min_pixels, .image_cache = &cache };
    const b64 = try screenshot(gpa, 300, 200);
    defer gpa.free(b64);
    const req = try uiRequest(gpa, b64);
    defer gpa.free(req);
    s.pause(); // as a decode tick would hold it
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[1]);
    const t = try std.Thread.spawn(.{}, http.connection, .{ gpa, cfg, fds[0] });
    var off: usize = 0;
    while (off < req.len) off += @intCast(libc.write(fds[1], req[off..].ptr, req.len - off));
    var pfd = [_]libc.pollfd{.{ .fd = fds[1], .events = libc.POLL.IN, .revents = 0 }};
    const early = libc.poll(&pfd, 1, 300); // nothing while paused, not even the headers
    s.unpause();
    var reply: std.ArrayList(u8) = .empty;
    defer reply.deinit(gpa);
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = libc.read(fds[1], &buf, buf.len);
        if (n <= 0) break;
        try reply.appendSlice(gpa, buf[0..@intCast(n)]);
    }
    t.join();
    try std.testing.expectEqual(@as(c_int, 0), early);
    try std.testing.expectStringStartsWith(reply.items, "HTTP/1.1 200 OK");
    try std.testing.expect(std.mem.endsWith(u8, reply.items, "data: [DONE]\n\n"));
}
