//! serve under a RAM budget, through the scheduler: a client that sends no max_tokens and a
//! prompt past (fit - reply horizon) gets an answer cut to the fit, not a 400. Scaled 1000x
//! (engine/kv_fit_test.zig): a 32-token horizon, a 131-token default max_tokens.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const http = @import("http.zig");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const Slots = @import("slots.zig").Slots;
const scheduler = @import("scheduler.zig");
const Scheduler = scheduler.Scheduler;
const kv_room = engine.kv_room;
const rb = engine.ram_budget;

/// Every id of the tiny model decodes to its own text ("t12 "); the specials are 300, 301.
fn tokenizer(alloc: std.mem.Allocator) !bpe.Tokenizer {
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

fn ample() ?u64 {
    return std.math.maxInt(u64) - 1;
}

/// Free RAM that is ample for the admission (its first two reads: check, then the
/// grant) and then drops to `tight` bytes past the margin while the reply decodes.
var reads: usize = 0;
var tight: u64 = 0;
fn dropping() ?u64 {
    reads += 1;
    return if (reads <= 2) std.math.maxInt(u64) - 1 else kv_room.margin + left();
}

/// Free RAM that holds the KV up to `fit_pos` tokens of context (`per` bytes a token) once
/// the reply decodes: as a machine reports it, the reply's own KV taking from it. 0: `tight`.
var fit_pos: usize = 0;
var fit_per: u64 = 0;
var fit_slots: ?*Slots = null;
fn left() u64 {
    if (fit_pos == 0) return tight;
    const pos = if (fit_slots.?.sessions[0]) |*x| x.st.pos else 0;
    return (fit_pos -| pos) * fit_per;
}

/// The reply to `req` over a socket, as the client reads it.
fn ask(cfg: http.ServerConfig, req: []const u8, body: *std.ArrayList(u8)) !void {
    var fds: [2]libc.fd_t = undefined;
    _ = libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds);
    _ = libc.write(fds[1], req.ptr, req.len);
    _ = libc.shutdown(fds[1], libc.SHUT.WR);
    const t = try std.Thread.spawn(.{}, http.testConnection, .{ testing.allocator, cfg, fds[0] });
    var buf: [512]u8 = undefined;
    while (true) {
        const n = libc.read(fds[1], &buf, buf.len);
        if (n <= 0) break;
        try body.appendSlice(testing.allocator, buf[0..@intCast(n)]);
    }
    _ = libc.close(fds[1]);
    t.join();
}

test "kv fit: no max_tokens, a prompt past the fit less the horizon: answered, finish length" {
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
    const saved = .{ kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current };
    defer kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current = saved;
    kv_room.avail = ample;
    kv_room.reply_horizon = 32;
    kv_room.nvfp4_after = 131072;

    const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"abcdefghijklmnopqrstuvwxy\"}]}";
    const p = try http.promptIds(alloc, &tok, .openai, body, .{});
    defer p.deinit(alloc);
    // the share holds the prompt and 24 more: under the 32 a request was checked for
    const reply = 24;
    const per = kv_room.tokenBytes(&model, .bf16) + kv_room.groupBytes(&model) / model.cfg.idx_group;
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = (p.ids.len + reply) * per, .sessions = 0 };

    var slots = try Slots.init(alloc, &model, .{}, 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(alloc, testing.io, &slots, .{ .chunk = 64 });
    defer s.destroy();
    try s.start();
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &slots, .scheduler = s, .tokenizer = &tok, .max_tokens = 131, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(alloc);
    try ask(cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ body, &got);
    try testing.expectStringStartsWith(got.items, "HTTP/1.1 200");
    const at = std.mem.indexOf(u8, got.items, "\"completion_tokens\":") orelse return error.NoUsage;
    var it = std.mem.tokenizeAny(u8, got.items[at + "\"completion_tokens\":".len ..], ",}");
    const n = try std.fmt.parseInt(usize, it.next().?, 10);
    try testing.expectEqual(@as(usize, reply), n);
    try testing.expect(std.mem.indexOf(u8, got.items, "\"finish_reason\":\"length\"") != null);
}

test "kv fit: free RAM that drops while a reply decodes and stays short cuts it there (finish length)" {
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
    const saved = .{ kv_room.avail, kv_room.reply_horizon, rb.current };
    defer kv_room.avail, kv_room.reply_horizon, rb.current = saved;
    rb.current = null; // no budget: free RAM alone
    kv_room.reply_horizon = 32; // re-checked every 4 reply tokens
    reads = 0;
    const per = kv_room.tokenBytes(&model, .bf16) + kv_room.groupBytes(&model) / model.cfg.idx_group;
    tight = 8 * per; // past the first re-check, 8 more tokens of KV fit
    kv_room.avail = dropping;
    const trim = scheduler.trim_views;
    defer scheduler.trim_views = trim;
    scheduler.trim_views = null; // no mapped weights to take back

    var slots = try Slots.init(alloc, &model, .{}, 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(alloc, testing.io, &slots, .{ .chunk = 64, .mem_wait_ms = 300 }); // it waits for room this long, then ends
    defer fit_pos = 0;
    fit_slots = &slots;
    fit_per = per;
    const p = try http.promptIds(alloc, &tok, .openai, "{\"messages\":[{\"role\":\"user\",\"content\":\"abcdefghijklmnopqrstuvwxy\"}]}", .{});
    defer p.deinit(alloc);
    fit_pos = p.ids.len + 12; // free RAM holds 12 reply tokens

    defer s.destroy();
    try s.start();
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &slots, .scheduler = s, .tokenizer = &tok, .max_tokens = 131, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(alloc);
    try ask(cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":\"abcdefghijklmnopqrstuvwxy\"}]}", &got);
    try testing.expectStringStartsWith(got.items, "HTTP/1.1 200");
    try testing.expect(reads > 2); // re-checked as it grew
    try testing.expectEqual(@as(u64, 1), s.ram_waits); // paused for room first, not cut at once
    try testing.expectEqual(@as(u64, 1), s.mem_timeouts);
    const at = std.mem.indexOf(u8, got.items, "\"completion_tokens\":") orelse return error.NoUsage;
    var it = std.mem.tokenizeAny(u8, got.items[at + "\"completion_tokens\":".len ..], ",}");
    const n = try std.fmt.parseInt(usize, it.next().?, 10);
    try testing.expect(n >= 4 and n <= 12 + 1); // cut where the KV stops fitting, not at 131
    try testing.expect(std.mem.indexOf(u8, got.items, "\"finish_reason\":\"length\"") != null);
}

/// Free RAM that is ample for the admission, short for the next `dip_reads` reads (the
/// reply's re-checks), then ample again: another program's spike, a browser's screenshots.
var dip_reads: usize = 0;
fn dipAvail() ?u64 {
    reads += 1;
    return if (reads <= 2 or reads > 2 + dip_reads) std.math.maxInt(u64) - 1 else kv_room.margin + left();
}

test "kv fit: a reply cut short by a dip in free RAM runs on once room is back (issue: long agent turns ended with finish length)" {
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
    const saved = .{ kv_room.avail, kv_room.reply_horizon, rb.current, scheduler.trim_views };
    defer kv_room.avail, kv_room.reply_horizon, rb.current, scheduler.trim_views = saved;
    rb.current = null; // no budget: free RAM alone
    kv_room.reply_horizon = 32; // re-checked every 4 reply tokens
    scheduler.trim_views = null;
    const per = kv_room.tokenBytes(&model, .bf16) + kv_room.groupBytes(&model) / model.cfg.idx_group;
    const p = try http.promptIds(alloc, &tok, .openai, "{\"messages\":[{\"role\":\"user\",\"content\":\"abcdefghijklmnopqrstuvwxy\"}]}", .{});
    defer p.deinit(alloc);
    fit_per = per;
    fit_pos = p.ids.len + 3; // during the dip, 3 reply tokens of KV fit
    defer fit_pos = 0;
    var whole: usize = 0; // the reply with ample RAM throughout
    for ([_]usize{ 0, 3 }) |dip| {
        dip_reads = dip;
        reads = 0;
        kv_room.avail = dipAvail;
        var slots = try Slots.init(alloc, &model, .{}, 1, std.math.maxInt(usize));
        defer slots.deinit();
        fit_slots = &slots;
        const s = try Scheduler.create(alloc, testing.io, &slots, .{ .chunk = 64, .mem_wait_ms = 30_000 });
        defer s.destroy();
        try s.start();
        const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &slots, .scheduler = s, .tokenizer = &tok, .max_tokens = 40, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(alloc);
        try ask(cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":\"abcdefghijklmnopqrstuvwxy\"}]}", &got);
        try testing.expectStringStartsWith(got.items, "HTTP/1.1 200");
        const at = std.mem.indexOf(u8, got.items, "\"completion_tokens\":") orelse return error.NoUsage;
        var it = std.mem.tokenizeAny(u8, got.items[at + "\"completion_tokens\":".len ..], ",}");
        const n = try std.fmt.parseInt(usize, it.next().?, 10);
        if (dip == 0) {
            try testing.expectEqual(@as(u64, 0), s.ram_waits);
            try testing.expect(n > 4 + 2 + 1); // longer than the dip's room
            whole = n;
        } else {
            try testing.expectEqual(@as(u64, 1), s.ram_waits); // it waited out the dip
            try testing.expectEqual(@as(u64, 0), s.mem_timeouts);
            try testing.expectEqual(whole, n); // and ended where it would have without it
        }
    }
}

/// A machine whose free RAM the mapped weights hold until they are trimmed: tight from the
/// `mapped_after`th read on, ample again once trimmed.
var mapped_after: usize = 0;
var trims: usize = 0;
fn mappedAvail() ?u64 {
    reads += 1;
    return if (reads <= mapped_after or trims > 0) std.math.maxInt(u64) - 1 else kv_room.margin + tight;
}
fn countTrim() void {
    trims += 1;
}

test "kv fit: mapped weights are trimmed before a reply is cut for RAM, at admission and as it decodes" {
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
    const saved = .{ kv_room.avail, kv_room.reply_horizon, rb.current, scheduler.trim_views };
    defer kv_room.avail, kv_room.reply_horizon, rb.current, scheduler.trim_views = saved;
    rb.current = null;
    kv_room.reply_horizon = 32;
    scheduler.trim_views = countTrim;
    const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"abcdefghijklmnopqrstuvwxy\"}]}";
    const p = try http.promptIds(alloc, &tok, .openai, body, .{});
    defer p.deinit(alloc);
    const per = kv_room.tokenBytes(&model, .bf16) + kv_room.groupBytes(&model) / model.cfg.idx_group;
    var whole: usize = 0; // the reply with ample RAM
    // ample throughout; 0: tight from the admission on; 3: its reads (trimFor, check, grant) ample, a re-check's not
    for ([_]usize{ std.math.maxInt(usize), 0, 3 }) |after| {
        mapped_after = after;
        // 8 reply tokens fit untrimmed (at a re-check the prompt is in RAM already): not refused, but cut
        tight = (if (after == 0) p.ids.len + 8 else 8) * per;
        reads = 0;
        trims = 0;
        kv_room.avail = mappedAvail;
        var slots = try Slots.init(alloc, &model, .{}, 1, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(alloc, testing.io, &slots, .{ .chunk = 64 });
        defer s.destroy();
        try s.start();
        const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &slots, .scheduler = s, .tokenizer = &tok, .max_tokens = 40, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(alloc);
        try ask(cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ body, &got);
        try testing.expectStringStartsWith(got.items, "HTTP/1.1 200");
        const at = std.mem.indexOf(u8, got.items, "\"completion_tokens\":") orelse return error.NoUsage;
        var it = std.mem.tokenizeAny(u8, got.items[at + "\"completion_tokens\":".len ..], ",}");
        const n = try std.fmt.parseInt(usize, it.next().?, 10);
        if (after == std.math.maxInt(usize)) {
            try testing.expectEqual(@as(usize, 0), trims);
            try testing.expect(n > 8 + 1); // longer than the untrimmed room
            whole = n;
        } else {
            try testing.expect(trims >= 1);
            try testing.expectEqual(whole, n);
        }
    }
}

var reclaim_base_live: u64 = 0;
var reclaim_need: u64 = 0;
fn reclaimAvail() ?u64 {
    const pages = @import("../kv/pages.zig");
    const live = pages.live_bytes.load(.monotonic);
    const held = live -| reclaim_base_live;
    // tight while the idle conversation holds KV; plenty once it is evicted
    return kv_room.margin + (reclaim_need -| held);
}

test "kv fit: a request refused for RAM reclaims an idle conversation and succeeds" {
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
    const pages = @import("../kv/pages.zig");
    const saved = .{ kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current, pages.default_shift };
    defer kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current, pages.default_shift = saved;
    pages.default_shift = 2;
    rb.current = null;
    kv_room.reply_horizon = 32;
    kv_room.nvfp4_after = std.math.maxInt(usize);
    kv_room.avail = ample;

    var slots = try Slots.init(alloc, &model, .{}, 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(alloc, testing.io, &slots, .{ .chunk = 64 });
    defer s.destroy();
    try s.start();
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &slots, .scheduler = s, .tokenizer = &tok, .max_tokens = 16, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };

    reclaim_base_live = pages.live_bytes.load(.monotonic);
    var got1: std.ArrayList(u8) = .empty;
    defer got1.deinit(alloc);
    try ask(cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":\"abcdefghijklmnopqrstuvwxy\"}]}", &got1);
    try testing.expectStringStartsWith(got1.items, "HTTP/1.1 200");
    const held1 = pages.live_bytes.load(.monotonic) -| reclaim_base_live;
    try testing.expect(held1 > 0);

    // second request on a fresh slot: free RAM only covers it once slot 0 is evicted
    const body2 = "{\"messages\":[{\"role\":\"user\",\"content\":\"zyxwvutsrqponmlkjihgfedcb\"}]}";
    const p2 = try http.promptIds(alloc, &tok, .openai, body2, .{});
    defer p2.deinit(alloc);
    const per = kv_room.tokenBytes(&model, .bf16) + kv_room.groupBytes(&model) / model.cfg.idx_group;
    reclaim_need = (p2.ids.len + 16) * per + held1 / 2;
    kv_room.avail = reclaimAvail;

    var got2: std.ArrayList(u8) = .empty;
    defer got2.deinit(alloc);
    try ask(cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ body2, &got2);
    try testing.expectStringStartsWith(got2.items, "HTTP/1.1 200");
    try testing.expect(s.reclaimed >= 1);
    try testing.expect(slots.evictions >= 1);
}

test "kv fit: a request the RAM share cannot hold is refused without evicting an idle conversation" {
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
    const pages = @import("../kv/pages.zig");
    const saved = .{ kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current, pages.default_shift };
    defer kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current, pages.default_shift = saved;
    pages.default_shift = 2;
    rb.current = null;
    kv_room.reply_horizon = 32;
    kv_room.nvfp4_after = std.math.maxInt(usize);
    kv_room.avail = ample;
    var slots = try Slots.init(alloc, &model, .{}, 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(alloc, testing.io, &slots, .{ .chunk = 64 });
    defer s.destroy();
    try s.start();
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &slots, .scheduler = s, .tokenizer = &tok, .max_tokens = 16, .default_sample = .{ .temperature = 0, .given = 1 }, .queue_timeout_ms = 30_000 };
    const body1 = "{\"messages\":[{\"role\":\"user\",\"content\":\"abcdefghijklmnopqrstuvwxy\"}]}";
    var got1: std.ArrayList(u8) = .empty;
    defer got1.deinit(alloc);
    try ask(cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ body1, &got1);
    try testing.expectStringStartsWith(got1.items, "HTTP/1.1 200");
    try testing.expect(slots.evictions == 0);
    // the --ram share itself cannot hold this request beside a minimal reply:
    // freeing other slots cannot raise the share (charge is 0 in this path),
    // so reclaim must not evict the idle conversation and then refuse anyway
    const body2 = "{\"messages\":[{\"role\":\"user\",\"content\":\"zyxwvutsrqponmlkjihgfedcb\"}]}";
    const p2 = try http.promptIds(alloc, &tok, .openai, body2, .{});
    defer p2.deinit(alloc);
    const per = kv_room.tokenBytes(&model, .bf16) + kv_room.groupBytes(&model) / model.cfg.idx_group;
    const floor = @min(@as(usize, 16), kv_room.replyFloor());
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = (p2.ids.len + floor - 1) * per, .sessions = 0 };
    var got2: std.ArrayList(u8) = .empty;
    defer got2.deinit(alloc);
    try ask(cfg, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n" ++ body2, &got2);
    try testing.expectStringStartsWith(got2.items, "HTTP/1.1 400");
    try testing.expectEqual(@as(usize, 0), slots.evictions); // the idle conversation survived
}
