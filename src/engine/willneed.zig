//! Whether xtier's WILLNEED-on-route is safe for the experts file. It was gated on btrfs's
//! no-compress flag (chattr +m), so it was off on ext4 and xfs, and on btrfs files without
//! the flag even where no extent was compressed. Now: ask FIEMAP. Any compressed
//! (ENCODED) extent in the span: off (btrfs reads those inside the call). None: on (ext4,
//! xfs, uncompressed btrfs). No FIEMAP (nfs, zfs, fuse, tmpfs): on only for a btrfs file
//! flagged +m, as before; unmeasured elsewhere, so unchanged.
const std = @import("std");
const builtin = @import("builtin");
const filemap = @import("filemap.zig");

pub const btrfs_magic: u64 = 0x9123683E;

/// What a file's filesystem told us. encoded: FIEMAP's answer, null when unsupported.
pub const Fs = struct { magic: u64, nocomp: bool, encoded: ?bool };

pub fn decide(f: Fs) bool {
    if (f.encoded) |e| return !e;
    return f.magic == btrfs_magic and f.nocomp;
}

/// decide() for every piece of span (each shard its own file); false if any says no.
pub fn spanOk(span: []const u8) bool {
    if (builtin.os.tag != .linux or span.len == 0) return false;
    const lo = @intFromPtr(span.ptr);
    const hi = lo + span.len;
    var p = lo;
    while (p < hi) {
        const x = filemap.piece(p) orelse return false;
        const end = @min(hi, x.hi);
        if (!decide(probe(x.fd, x.off, end - p))) return false;
        p = end;
    }
    return true;
}

/// The filesystem facts for [off, off+len) of fd.
pub fn probe(fd: c_int, off: usize, len: usize) Fs {
    const linux = std.os.linux;
    var sb: [15]u64 = undefined; // struct statfs (x86_64/aarch64): f_type first
    const magic: u64 = if (linux.errno(linux.syscall2(.fstatfs, @intCast(fd), @intFromPtr(&sb))) == .SUCCESS) sb[0] else 0;
    var fl: c_long = 0;
    const nocomp = linux.errno(linux.ioctl(fd, 0x80086601, @intFromPtr(&fl))) == .SUCCESS and fl & 0x400 != 0; // FS_IOC_GETFLAGS, FS_NOCOMP_FL
    return .{ .magic = magic, .nocomp = nocomp, .encoded = encoded(fd, off, len) };
}

const Extent = extern struct { logical: u64, physical: u64, length: u64, r64: [2]u64, flags: u32, r32: [3]u32 };
const Fiemap = extern struct { start: u64, length: u64, flags: u32, mapped: u32, count: u32, r: u32, x: [32]Extent };

/// Whether any extent of [off, off+len) is compressed (FIEMAP_EXTENT_ENCODED); null if
/// the filesystem has no FIEMAP. Stops at the first.
pub fn encoded(fd: c_int, off: usize, len: usize) ?bool {
    const linux = std.os.linux;
    var m: Fiemap = undefined;
    var pos: u64 = off;
    const end: u64 = off + len;
    while (pos < end) {
        m.start = pos;
        m.length = end - pos;
        m.flags = 0;
        m.mapped = 0;
        m.count = m.x.len;
        m.r = 0;
        if (linux.errno(linux.ioctl(fd, 0xC020660B, @intFromPtr(&m))) != .SUCCESS) return null; // FS_IOC_FIEMAP
        if (m.mapped == 0) return false;
        for (m.x[0..m.mapped]) |e| if (e.flags & 0x8 != 0) return true;
        const last = m.x[m.mapped - 1];
        if (last.flags & 0x1 != 0 or last.logical + last.length <= pos) return false; // LAST, or no progress
        pos = last.logical + last.length;
    }
    return false;
}

test "WILLNEED at route, per filesystem" {
    const t = std.testing;
    const ext4: u64 = 0xEF53;
    const xfs: u64 = 0x58465342;
    const nfs: u64 = 0x6969;
    const zfs: u64 = 0x2FC12FC1;
    try t.expect(decide(.{ .magic = ext4, .nocomp = false, .encoded = false })); // Debian: on (was off)
    try t.expect(decide(.{ .magic = xfs, .nocomp = false, .encoded = false })); // on (was off)
    try t.expect(decide(.{ .magic = btrfs_magic, .nocomp = false, .encoded = false })); // no extent compressed: on (was off)
    try t.expect(decide(.{ .magic = btrfs_magic, .nocomp = true, .encoded = false })); // chattr +m: on, as before
    try t.expect(!decide(.{ .magic = btrfs_magic, .nocomp = false, .encoded = true })); // compressed: off, as before
    try t.expect(!decide(.{ .magic = btrfs_magic, .nocomp = true, .encoded = true })); // +m set after a compressed write: off
    try t.expect(decide(.{ .magic = btrfs_magic, .nocomp = true, .encoded = null })); // no FIEMAP answer: the flag, as before
    try t.expect(!decide(.{ .magic = btrfs_magic, .nocomp = false, .encoded = null }));
    try t.expect(!decide(.{ .magic = nfs, .nocomp = false, .encoded = null })); // unmeasured: unchanged (off)
    try t.expect(!decide(.{ .magic = zfs, .nocomp = false, .encoded = null }));
}

test "probe real files: random bytes are never compressed; the span's verdict follows probe" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [1 << 18]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(3);
    for ([_]bool{ false, true }) |zeros| {
        // zeros: on a btrfs mounted compress=..., compressed extents (this box); raw elsewhere
        if (zeros) @memset(&buf, 0) else prng.random().bytes(&buf);
        const name = if (zeros) "z.bin" else "r.bin";
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = &buf });
        const f = try tmp.dir.openFile(io, name, .{});
        defer f.close(io);
        _ = std.os.linux.fsync(f.handle); // real extents, not delayed allocation
        const fs = probe(f.handle, 0, buf.len);
        // FIEMAP must answer where the gate depends on it (a null would leave it off on ext4)
        if (fs.magic == btrfs_magic or fs.magic == 0xEF53 or fs.magic == 0x58465342) try std.testing.expect(fs.encoded != null);
        if (!zeros) if (fs.encoded) |e| try std.testing.expect(!e); // btrfs stores random bytes raw
        const m = try std.posix.mmap(null, buf.len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
        defer std.posix.munmap(m);
        filemap.add(m, f.handle, 0);
        defer filemap.remove(m);
        try std.testing.expectEqual(decide(fs), spanOk(m));
        if (fs.encoded == true) try std.testing.expect(!spanOk(m));
    }
}
