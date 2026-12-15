//! Capture pairs for harness fixtures (docs/29 §Capture): with ZINC_CAPTURE_DIR set, each
//! incoming chat request's body (auth headers / api keys redacted) and the prompt Zinc
//! rendered from it land in DIR as NNNN.request.json + NNNN.prompt.txt, numbered by arrival.
//! Best-effort only: a failed capture never fails the request.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

/// Header names (any case) whose values are secrets.
const secret_headers = [_][]const u8{ "authorization:", "x-api-key:" };
/// Keys whose string values are secrets wherever they appear in the body.
const secret_keys = [_][]const u8{ "api_key", "api-key", "apikey", "x-api-key", "key", "token", "secret", "password" };

/// `req` with secret header values replaced by `REDACTED` (the rest kept).
pub fn redactHeaders(a: std.mem.Allocator, req: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < req.len) {
        const eol = std.mem.indexOfScalarPos(u8, req, i, '\n') orelse req.len - 1;
        const line = req[i .. eol + 1];
        for (secret_headers) |h| {
            if (line.len >= h.len and std.ascii.eqlIgnoreCase(line[0..h.len], h)) {
                try out.appendSlice(a, line[0..h.len]);
                try out.appendSlice(a, " REDACTED\r\n");
                if (!std.mem.endsWith(u8, line, "\r\n")) out.items[out.items.len - 2] = '\n';
                break;
            }
        } else {
            try out.appendSlice(a, line);
        }
        i = eol + 1;
    }
    return out.toOwnedSlice(a);
}

/// `body` (a JSON object) with every secret-keyed string value blanked; non-JSON passes through.
pub fn redactBody(a: std.mem.Allocator, body: []const u8) ![]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return a.dupe(u8, body);
    defer parsed.deinit();
    if (parsed.value != .object) return a.dupe(u8, body);
    redactValue(&parsed.value);
    return std.json.Stringify.valueAlloc(a, parsed.value, .{});
}

fn redactValue(v: *std.json.Value) void {
    switch (v.*) {
        .object => |*o| {
            var it = o.iterator();
            while (it.next()) |kv| {
                const k = kv.key_ptr.*;
                var secret = false;
                for (secret_keys) |s| if (std.ascii.eqlIgnoreCase(k, s)) {
                    secret = true;
                    break;
                };
                if (secret and kv.value_ptr.* == .string) kv.value_ptr.* = .{ .string = "REDACTED" } else redactValue(kv.value_ptr);
            }
        },
        .array => |arr| for (arr.items) |*x| redactValue(x),
        else => {},
    }
}

// One counter per capture dir, so numbering is O(1) per request after the first
// (a rescan from 0 per request is O(n^2) dials). Keyed on the dir string.
var counters_lock: std.Io.Mutex = .init;
var counters: std.StringHashMapUnmanaged(u64) = .empty;

fn nextIdx(io: std.Io, dir: []const u8) u64 {
    counters_lock.lock(io) catch {};
    defer counters_lock.unlock(io);
    // The map outlives every caller: it allocates from the process allocator,
    // never a per-request arena (whose backing would dangle under later keys).
    const gop = counters.getOrPut(std.heap.c_allocator, dir) catch return 0;
    if (!gop.found_existing) {
        // the key too: `dir` is often a request arena's bytes, freed after the call
        gop.key_ptr.* = std.heap.c_allocator.dupe(u8, dir) catch {
            counters.removeByPtr(gop.key_ptr);
            return 0;
        };
        gop.value_ptr.* = 0;
    }
    const cur = gop.value_ptr.*;
    gop.value_ptr.* = cur + 1;
    return cur;
}

/// One numbered pair into `dir` (created if needed). Returns the index written.
/// The pair is claimed with exclusive create: two concurrent captures can never
/// overwrite each other (the loser retries at the next index).
pub fn write(io: std.Io, a: std.mem.Allocator, dir: []const u8, headers: []const u8, rendered: []const u8) !u64 {
    std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    var idx = nextIdx(io, dir);
    while (true) : (idx = nextIdx(io, dir)) {
        const req_name = try std.fmt.allocPrint(a, "{s}/{d:0>4}.request.json", .{ dir, idx });
        const txt_name = try std.fmt.allocPrint(a, "{s}/{d:0>4}.prompt.txt", .{ dir, idx });
        const req_data = try redactHeaders(a, headers);
        writeFileExclusive(io, req_name, req_data) catch |err| switch (err) {
            error.PathAlreadyExists => continue,
            else => return err,
        };
        writeFileExclusive(io, txt_name, rendered) catch {
            std.Io.Dir.cwd().deleteFile(io, req_name) catch {};
            continue;
        };
        return idx;
    }
}

fn writeFileExclusive(io: std.Io, name: []const u8, data: []const u8) !void {
    var f = try std.Io.Dir.cwd().createFile(io, name, .{ .exclusive = true });
    defer f.close(io);
    try f.writeStreamingAll(io, data);
}

/// The env's capture dir, or null (unset/empty), via the Windows libc shim.
pub fn dirFromEnv() ?[]const u8 {
    const v = libc.getenv("ZINC_CAPTURE_DIR") orelse return null;
    const s = std.mem.span(v);
    return if (s.len == 0) null else s;
}

/// Capture one rendered prompt: `headers` is the full request (headers + body); the stored
/// request is its body with secret headers redacted and secret keys blanked. `dir` comes
/// from the caller (ServerConfig.capture_dir, seeded by serve from the env), so a test can
/// set it without touching the process env.
pub fn capture(io: std.Io, a: std.mem.Allocator, dir: []const u8, req: []const u8, rendered: []const u8) void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const off = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return;
    const head = redactHeaders(aa, req[0 .. off + 2]) catch return;
    const body = redactBody(aa, req[off + 4 ..]) catch return;
    const parked = std.mem.concat(aa, u8, &.{ head, "\r\n", body }) catch return;
    _ = write(io, aa, dir, parked, rendered) catch return;
}

test "redaction blanks authorization and x-api-key headers and secret keys, keeps the rest" {
    const a = std.testing.allocator;
    const req = "POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer sk-live-123\r\nx-api-key: sk-live-456\r\nContent-Type: application/json\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const got = try redactHeaders(a, req);
    defer a.free(got);
    try std.testing.expect(std.mem.indexOf(u8, got, "sk-live-123") == null);
    try std.testing.expect(std.mem.indexOf(u8, got, "sk-live-456") == null);
    try std.testing.expect(std.mem.indexOf(u8, got, "POST /v1/chat/completions") != null);
    try std.testing.expect(std.mem.indexOf(u8, got, "Content-Type: application/json") != null);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    for ([_][]const u8{ "sk-token", "sk-secret", "sk-pass", "sk-apikey", "sk-key" }) |secret| {
        const body = try redactBody(aa, try std.fmt.allocPrint(aa, "{{\"token\":\"{s}\",\"secret\":\"{s}\",\"password\":\"{s}\",\"api_key\":\"{s}\",\"key\":\"{s}\",\"nested\":{{\"X-API-Key\":\"{s}\"}},\"messages\":[{{\"role\":\"user\",\"content\":\"{s} stays: text, not a key\"}}]}}", .{ secret, secret, secret, secret, secret, secret, secret }));
        try std.testing.expect(std.mem.indexOf(u8, body, try std.fmt.allocPrint(aa, "\"{s}\"", .{secret})) == null);
        try std.testing.expect(std.mem.indexOf(u8, body, "REDACTED") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "stays: text") != null);
    }
}

test "capture writes a numbered pair and never fails a request" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/cap", .{tmp.sub_path});
    defer a.free(dir);
    const req = "POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer sk-x\r\nx-api-key: sk-y\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const rendered = "<|im_start|>user\nhi";
    const first_idx = try write(io, arena.allocator(), dir, req, rendered);
    const second_idx = try write(io, arena.allocator(), dir, req, rendered);
    try std.testing.expect(second_idx > first_idx);
    const p_req = try std.fmt.allocPrint(a, "{s}/{d:0>4}.request.json", .{ dir, first_idx });
    defer a.free(p_req);
    const first = try std.Io.Dir.cwd().readFileAlloc(io, p_req, a, .unlimited);
    defer a.free(first);
    try std.testing.expect(std.mem.indexOf(u8, first, "sk-x") == null);
    try std.testing.expect(std.mem.indexOf(u8, first, "sk-y") == null);
    const p_txt = try std.fmt.allocPrint(a, "{s}/{d:0>4}.prompt.txt", .{ dir, second_idx });
    defer a.free(p_txt);
    const txt = try std.Io.Dir.cwd().readFileAlloc(io, p_txt, a, .unlimited);
    defer a.free(txt);
    try std.testing.expectEqualStrings(rendered, txt);
}

test "capture never overwrites an existing pair" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/cap", .{tmp.sub_path});
    defer a.free(dir);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    try std.Io.Dir.cwd().createDirPath(io, dir);
    const existing = try std.fmt.allocPrint(aa, "{s}/0000.request.json", .{dir});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = existing, .data = "ORIGINAL" });
    const idx = try write(io, aa, dir, "Authorization: Bearer k\r\n\r\n{}", "PROMPT");
    try std.testing.expect(idx != 0);
    const kept = try std.Io.Dir.cwd().readFileAlloc(io, existing, aa, .unlimited);
    try std.testing.expectEqualStrings("ORIGINAL", kept);
}
