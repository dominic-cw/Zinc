//! Friendly message text for known failures (the caller keeps the OpenAI/Anthropic
//! envelope, status and code). One line, with the fix. ctx budgets are filled by
//! the helpers that know prompt/limit; the plain ones need no numbers.
//! Harness-only wording (/clear, /undo, zn chat) lives in the `.harness` arms;
//! API turns (.api) never mention zn chat (item 6).
const std = @import("std");
const turn_mode = @import("turn_mode.zig");

pub const no_model = "no model loaded yet: start one with `zn serve --model <checkpoint dir>` (or `zn setup` to download the model)";

/// The no-model 503 body (handleRequest): the friendly text, envelope kept.
pub fn noModelBody(alloc: std.mem.Allocator) ![]u8 {
    return std.fmt.allocPrint(alloc, "{{\"error\":{{\"type\":\"model_not_loaded\",\"message\":\"{s}\"}}}}", .{no_model});
}

pub const oom = "not enough memory for this request: free some RAM (close other apps), or start the server with --lite (a smaller footprint)";

/// KV did not fit: the prompt that would (Session.room's count, a short reply's room
/// kept), and what to do about it.
pub fn kvRefused(out: *std.Io.Writer, fits: ?usize, mode: turn_mode.Mode) !void {
    const fix = if (mode == .harness) "/undo or /clear" else "lower max_tokens or shorten the prompt (a new conversation)";
    try out.writeAll("the KV cache for this conversation does not fit in free RAM");
    if (fits) |n| try out.print(": a prompt of about {d} tokens fits, with room for a reply", .{n});
    try out.print("; {s}, free some RAM, or restart the server with --kv-nvfp4-after to allow 4-bit KV sooner\n", .{fix});
}

/// ZINC_KV_VRAM_ONLY refusals: the attention mirror would not fit in VRAM (at admission),
/// or was lost mid-reply; never the CPU attention core instead.
threadlocal var vram_buf: [512]u8 = undefined;
pub fn vramRefusedText(e: anyerror, mode: turn_mode.Mode) []const u8 {
    const fix = if (mode == .harness) "/undo or /clear" else "shorten the prompt (a new conversation) or lower max_tokens";
    if (e == error.AttentionNotInVram)
        return std.fmt.bufPrint(&vram_buf, "this conversation's attention no longer fits in GPU memory and ZINC_KV_VRAM_ONLY is set, so it was stopped rather than run on the CPU; {s}, or free VRAM", .{fix}) catch "attention does not fit in GPU memory (ZINC_KV_VRAM_ONLY)";
    const fit = @import("../engine/attn_dev.zig").last_vram_fit;
    if (fit) |n| return std.fmt.bufPrint(&vram_buf, "the KV cache for this conversation does not fit in GPU memory (ZINC_KV_VRAM_ONLY is set, so it will not run on the CPU): about {d} tokens fit; {s}, or free VRAM", .{ n, fix }) catch "context too large for GPU memory (ZINC_KV_VRAM_ONLY)";
    return std.fmt.bufPrint(&vram_buf, "the KV cache for this conversation does not fit in GPU memory (ZINC_KV_VRAM_ONLY is set, so it will not run on the CPU); {s}, or free VRAM", .{fix}) catch "context too large for GPU memory (ZINC_KV_VRAM_ONLY)";
}

/// serve set the context to what its RAM budget holds (kv_room.budgetFit): past it, a
/// larger --ctx only trades this error for a memory refusal, so the fix is RAM.
pub var ctx_from_ram: bool = false;

/// The context the conversation needs vs the limit.
pub fn tooLong(out: *std.Io.Writer, need: usize, limit: usize, mode: turn_mode.Mode) !void {
    if (mode == .harness) {
        try out.print("this conversation needs about {d} tokens but the limit is {d}: shorten it (/undo or /clear in zn chat) or {s}\n", .{ need, limit, more() });
    } else {
        try out.print("this conversation is longer than the context limit: shorten it (a new conversation) or {s}\n", .{more()});
    }
}

fn more() []const u8 {
    return if (ctx_from_ram) "give the server more RAM (--ram N; the context is what its RAM budget holds)" else "restart the server with a larger --ctx";
}

/// Static too-long text for callers that know only the mode (no token counts).
pub fn tooLongText(mode: turn_mode.Mode) []const u8 {
    if (ctx_from_ram) return if (mode == .harness)
        "this conversation is longer than the context the RAM budget holds: shorten it (/undo or /clear in zn chat) or give the server more RAM (--ram N)"
    else
        "this conversation is longer than the context the RAM budget holds: shorten it (a new conversation) or give the server more RAM (--ram N)";
    return if (mode == .harness)
        "this conversation is longer than the context limit: shorten it (/undo or /clear in zn chat) or restart the server with a larger --ctx"
    else
        "this conversation is longer than the context limit: shorten it (a new conversation) or restart the server with a larger --ctx";
}

/// Static KV-refusal text for `buf` (fit count when known; mode-aware wording).
pub fn kvRefusedText(fit: ?usize, mode: turn_mode.Mode, buf: []u8) []const u8 {
    var w = std.Io.Writer.fixed(buf);
    kvRefused(&w, fit, mode) catch return "context too large for available memory";
    return std.mem.trimEnd(u8, w.buffered(), "\n");
}

pub const gpu_fallback = "the GPU is unavailable, so this runs on the CPU (much slower): run `zn doctor` to see the driver/VRAM problem and its fix";

test "each friendly message names its fix; API wording never mentions zn chat" {
    try std.testing.expect(std.mem.indexOf(u8, no_model, "zn serve --model") != null);
    try std.testing.expect(std.mem.indexOf(u8, oom, "--lite") != null);
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try kvRefused(&aw.writer, 4096, .api);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "a prompt of about 4096 tokens fits") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "lower max_tokens or shorten the prompt") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "zn chat") == null and std.mem.indexOf(u8, aw.written(), "/undo") == null);
    aw.clearRetainingCapacity();
    try kvRefused(&aw.writer, 4096, .harness);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "/undo") != null);
    aw.clearRetainingCapacity();
    try tooLong(&aw.writer, 9000, 8192, .api);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "zn chat") == null and std.mem.indexOf(u8, aw.written(), "/undo") == null);
    aw.clearRetainingCapacity();
    try tooLong(&aw.writer, 9000, 8192, .harness);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "9000") != null and std.mem.indexOf(u8, aw.written(), "--ctx") != null and std.mem.indexOf(u8, aw.written(), "/undo") != null);
    try std.testing.expect(std.mem.indexOf(u8, gpu_fallback, "zn doctor") != null);
    // a context set by the RAM budget: more RAM, not a larger --ctx
    ctx_from_ram = true;
    defer ctx_from_ram = false;
    try std.testing.expect(std.mem.indexOf(u8, tooLongText(.api), "--ram") != null and std.mem.indexOf(u8, tooLongText(.api), "--ctx") == null);
    aw.clearRetainingCapacity();
    try tooLong(&aw.writer, 9000, 8192, .harness);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "--ram") != null);
}
