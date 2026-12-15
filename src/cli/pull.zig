const std = @import("std");
const safetensors = @import("../pack/safetensors.zig");

pub const default_repo = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED";

/// Letters, digits, '.', '_', '-': the name goes inside a single-quoted shell word (curl).
pub fn isSafeShardName(name: []const u8) bool {
    if (name.len == 0 or name.len > 255) return false;
    if (std.mem.indexOf(u8, name, "..") != null) return false;
    for (name) |c| if (!std.ascii.isAlphanumeric(c) and std.mem.indexOfScalar(u8, "._-", c) == null) return false;
    return true;
}

/// Parse Hugging Face `model.safetensors.index.json` and return sorted unique shard filenames.
/// Rejects path traversal and absolute paths.
pub fn parseShardIndex(alloc: std.mem.Allocator, index_json: []const u8) ![][]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, index_json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidIndexJson;
    const wm = parsed.value.object.get("weight_map") orelse return error.InvalidIndexJson;
    if (wm != .object) return error.InvalidIndexJson;

    var seen = std.StringHashMap(void).init(alloc);
    defer seen.deinit();
    var list: std.ArrayList([]u8) = .empty;
    errdefer {
        for (list.items) |s| alloc.free(s);
        list.deinit(alloc);
    }

    var it = wm.object.iterator();
    while (it.next()) |entry| {
        const v = entry.value_ptr;
        if (v.* != .string) continue;
        if (!isSafeShardName(v.string)) return error.UnsafeShardPath;
        if (!seen.contains(v.string)) {
            const dup = try alloc.dupe(u8, v.string);
            try seen.put(dup, {});
            try list.append(alloc, dup);
        }
    }

    std.mem.sort([]u8, list.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    return list.toOwnedSlice(alloc);
}

extern "c" fn system(cmd: [*:0]const u8) c_int;

/// Repo ids and directories end up inside a single-quoted shell word.
fn isSafeRepo(repo: []const u8) bool {
    if (repo.len == 0 or std.mem.indexOf(u8, repo, "..") != null) return false;
    for (repo) |c| {
        if (!std.ascii.isAlphanumeric(c) and std.mem.indexOfScalar(u8, "._-/", c) == null) return false;
    }
    return true;
}

fn curlCmd(alloc: std.mem.Allocator, repo: []const u8, file: []const u8, dest: []const u8, flags: []const u8) ![:0]const u8 {
    return try std.fmt.allocPrintSentinel(alloc, "curl -fL --connect-timeout 30 --speed-limit 1024 --speed-time 120 {s} 'https://huggingface.co/{s}/resolve/main/{s}' -o '{s}'", .{ flags, repo, file, dest }, 0);
}

fn curl(alloc: std.mem.Allocator, repo: []const u8, file: []const u8, dest: []const u8, flags: []const u8) !bool {
    const cmd = try curlCmd(alloc, repo, file, dest, flags);
    defer alloc.free(cmd);
    return system(cmd.ptr) == 0;
}

/// A shard is complete when its header parses and every tensor it lists fits in the file.
pub fn shardComplete(io: std.Io, alloc: std.mem.Allocator, path: []const u8) bool {
    var idx = safetensors.openIndex(io, alloc, path) catch return false;
    idx.deinit();
    return true;
}

/// Download the checkpoint into `dir`. Resumable; never deletes or overwrites a complete shard.
pub fn executePull(io: std.Io, alloc: std.mem.Allocator, repo: []const u8, dir: []const u8, out: *std.Io.Writer) !void {
    if (!isSafeRepo(repo) or std.mem.indexOfScalar(u8, dir, '\'') != null) return error.UnsafeArgument;
    try std.Io.Dir.cwd().createDirPath(io, dir);

    try out.print("zn pull: {s} -> {s}\n", .{ repo, dir });
    try out.flush();
    for ([_][]const u8{ "config.json", "generation_config.json", "model.safetensors.index.json" }) |f| {
        const dest = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ dir, f });
        defer alloc.free(dest);
        if (!try curl(alloc, repo, f, dest, "-s")) return error.DownloadFailed;
    }
    const tok_dest = try std.fmt.allocPrint(alloc, "{s}/tokenizer.json", .{dir});
    defer alloc.free(tok_dest);
    if (!try curl(alloc, repo, "tokenizer.json", tok_dest, "-s") and
        !try curl(alloc, repo, "tokenizer-compat/tokenizer.json", tok_dest, "-s")) return error.DownloadFailed;

    const idx_path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors.index.json", .{dir});
    defer alloc.free(idx_path);
    const idx_raw = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, alloc, .limited(32 * 1024 * 1024));
    defer alloc.free(idx_raw);
    const shards = try parseShardIndex(alloc, idx_raw);
    defer {
        for (shards) |s| alloc.free(s);
        alloc.free(shards);
    }

    for (shards, 0..) |sh, i| {
        const local = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ dir, sh });
        defer alloc.free(local);
        if (shardComplete(io, alloc, local)) {
            try out.print("  [{d}/{d}] {s}: already complete\n", .{ i + 1, shards.len, sh });
            try out.flush();
            continue;
        }
        try out.print("  [{d}/{d}] {s}\n", .{ i + 1, shards.len, sh });
        try out.flush();
        _ = try curl(alloc, repo, sh, local, "-C - --progress-bar");
        if (!shardComplete(io, alloc, local)) return error.DownloadFailed;
    }
    try out.print("zn pull: done. Next: zn serve --model {s}\n", .{dir});
    try out.flush();
}

pub fn printPullPlan(repo: []const u8, dir: []const u8, out: *std.Io.Writer) !void {
    try out.print(
        \\zn pull: would download https://huggingface.co/{s}
        \\  into {s}  (about 112 GB for the default model; resumable, nothing is deleted)
        \\
        \\Run it with:  zn pull --run
        \\
    , .{ repo, dir });
    try out.flush();
}

test "parseShardIndex extracts sorted unique safetensors shards" {
    const alloc = std.testing.allocator;
    const idx =
        \\{"weight_map":{
        \\  "model.layers.1.norm.weight":"model-00002-of-00002.safetensors",
        \\  "model.embed_tokens.weight":"model-00001-of-00002.safetensors",
        \\  "model.layers.0.norm.weight":"model-00001-of-00002.safetensors"
        \\}}
    ;
    const shards = try parseShardIndex(alloc, idx);
    defer {
        for (shards) |s| alloc.free(s);
        alloc.free(shards);
    }
    try std.testing.expectEqual(@as(usize, 2), shards.len);
    try std.testing.expectEqualStrings("model-00001-of-00002.safetensors", shards[0]);
    try std.testing.expectEqualStrings("model-00002-of-00002.safetensors", shards[1]);

    // Security: path traversal & absolute shard names must be rejected
    try std.testing.expectError(error.UnsafeShardPath, parseShardIndex(alloc, "{\"weight_map\":{\"a\":\"../../etc/passwd\"}}"));
    try std.testing.expectError(error.UnsafeShardPath, parseShardIndex(alloc, "{\"weight_map\":{\"a\":\"/tmp/evil.safetensors\"}}"));
    // a quote would end the shell word curl's URL is in
    try std.testing.expectError(error.UnsafeShardPath, parseShardIndex(alloc, "{\"weight_map\":{\"a\":\"a'$(id)'.safetensors\"}}"));
}

test "curl command carries stall bounds" {
    const alloc = std.testing.allocator;
    const c = try curlCmd(alloc, "a/b", "f", "d", "-s");
    defer alloc.free(c);
    try std.testing.expect(std.mem.indexOf(u8, c, "--connect-timeout 30") != null);
    try std.testing.expect(std.mem.indexOf(u8, c, "--speed-time") != null);
}

test "repo ids that could break out of the shell quoting are rejected" {
    try std.testing.expect(isSafeRepo(default_repo));
    try std.testing.expect(!isSafeRepo("a/b'; rm -rf ~; '"));
    try std.testing.expect(!isSafeRepo("a/../b"));
    try std.testing.expect(!isSafeRepo(""));
}
