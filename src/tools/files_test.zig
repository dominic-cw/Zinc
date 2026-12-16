//! The files store on a temporary root: save, attach whole or as a note, unpack archives.
const std = @import("std");
const testing = std.testing;
const files = @import("files.zig");

pub fn tmpStore(a: std.mem.Allocator, tmp: *std.testing.TmpDir) !files.Store {
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    return .{ .root = root, .io = testing.io };
}

test "save, read back, attach whole or as a note, unpack a zip" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var s = try tmpStore(a, &tmp);
    const doc = try s.save(a, "notes.md", "# Notes\nhello there");
    try testing.expectEqual(files.Kind.document, doc.kind);
    try testing.expectEqualStrings("notes.md", (try s.info(a, doc.id)).name);
    const block = try s.attachBlock(a, null, "c1", doc.id);
    try testing.expect(std.mem.endsWith(u8, block, "[Attached file notes.md]\n# Notes\nhello there"));
    try testing.expectEqualStrings("# Notes\nhello there", try s.readWorkspace(a, "c1", "notes.md", 1000));
    try testing.expectEqual(@as(usize, 1), (try s.attached(a, "c1")).len);

    s.max_doc_tokens = 2;
    const big = try s.save(a, "big.txt", "a long long document");
    try testing.expect(std.mem.indexOf(u8, try s.attachBlock(a, null, "c1", big.id), "search_files") != null);
    try testing.expectEqual(@as(usize, 2), (try s.attached(a, "c1")).len);

    const pdf = try s.save(a, "s.pdf", @embedFile("testdata/sample.pdf"));
    try testing.expect(std.mem.indexOf(u8, try s.text(a, pdf.id), "Hello PDF world") != null);

    const z = try s.save(a, "pack.zip", @embedFile("testdata/two.zip"));
    const zb = try s.attachBlock(a, null, "c1", z.id);
    try testing.expect(std.mem.indexOf(u8, zb, "pack/dir/b.txt") != null);
    try testing.expectEqualStrings("hello\n", try s.readWorkspace(a, "c1", "pack/a.txt", 100));
    try testing.expectError(error.BadPath, s.readWorkspace(a, "c1", "../x", 100));
}

test "a symlink run_code left in the workspace does not lead out" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const s = try tmpStore(a, &tmp);
    var w = try std.Io.Dir.cwd().openDir(testing.io, try s.workspace(a, "c1"), .{});
    defer w.close(testing.io);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "secret", .data = "key" });
    w.symLink(testing.io, "../../secret", "out", .{}) catch |e| {
        // Windows without Developer Mode: a plain user may not make links (nor may run_code)
        if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
        return e;
    };
    try w.symLink(testing.io, "../..", "up", .{ .is_directory = true });
    try testing.expectError(error.AccessDenied, s.readWorkspace(a, "c1", "out", 100));
    try testing.expectError(error.AccessDenied, s.writeWorkspace(a, "c1", "out", "x"));
    try testing.expectError(error.AccessDenied, s.writeWorkspace(a, "c1", "up/made/f", "x"));
    try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, "made", .{}));
    try testing.expectEqualStrings("key", try tmp.dir.readFileAlloc(testing.io, "secret", a, .limited(10)));
}

test "Sig: a recorded ctime of 0 is never trusted as unedited" {
    // a filesystem that reports no ctime: size+mtime+inode alone would match a
    // same-size rewrite with its mtime set back, so a zero ctime must not match
    const rec: files.Store.Sig = .{ .size = 44, .mtime = 123, .ctime = 0, .inode = 7 };
    try testing.expect(!files.Store.sigMatches(rec, rec));
    try testing.expect(files.Store.sigMatches(.{ .size = 44, .mtime = 123, .ctime = 9, .inode = 7 }, .{ .size = 44, .mtime = 123, .ctime = 9, .inode = 7 }));
    try testing.expect(!files.Store.sigMatches(.{ .size = 44, .mtime = 123, .ctime = 9, .inode = 7 }, .{ .size = 44, .mtime = 123, .ctime = 10, .inode = 7 }));
}

/// A ustar header block: name, octal size, type flag, magic, and a valid checksum.
fn tarHeader(buf: *[512]u8, name: []const u8, size: u64, typeflag: u8) void {
    @memset(buf, 0);
    @memcpy(buf[0..name.len], name);
    @memcpy(buf[100..107], "0000644");
    _ = std.fmt.bufPrint(buf[124..136], "{o:0>11}\x00", .{size}) catch unreachable;
    buf[156] = typeflag;
    @memcpy(buf[257..263], "ustar\x00");
    @memcpy(buf[263..265], "00");
    @memset(buf[148..156], ' ');
    var sum: u32 = 0;
    for (buf) |b| sum += b;
    _ = std.fmt.bufPrint(buf[148..154], "{o:0>6}", .{sum}) catch unreachable;
    buf[154] = 0;
    buf[155] = ' ';
}

test "files: a tar entry that claims 2^64-512 bytes is TooLarge, not an overflow" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const s = try tmpStore(a, &tmp);

    // a.txt (512 bytes, so total is 512), a PAX header whose size record is 2^64-512 (std.tar overflows on anything larger), b.txt (size 0 in its header), two zero blocks
    var tar = std.mem.zeroes([3584]u8);
    tarHeader(tar[0..512], "a.txt", 512, '0');
    tar[512] = 'x';
    tarHeader(tar[1024..1536], "pax", 29, 'x');
    const rec = "29 size=18446744073709551104\n";
    comptime std.debug.assert(rec.len == 29);
    @memcpy(tar[1536 .. 1536 + rec.len], rec);
    tarHeader(tar[2048..2560], "b.txt", 0, '0');

    const saved = try s.save(a, "x.tar", &tar);
    try testing.expectError(error.TooLarge, s.attachBlock(a, null, "c1", saved.id));
}
