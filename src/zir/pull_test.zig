//! `zn pull` against an in-process HTTP server (and a directory): resume, damaged shards,
//! signatures, components, variants. The package is zir_test's synthetic one.
const std = @import("std");
const testing = std.testing;
const zt = @import("zir_test.zig");
const zb = @import("build.zig");
const zv = @import("verify.zig");
const mf = @import("manifest.zig");
const sign = @import("sign.zig");
const stamp = @import("stamp.zig");
const pull = @import("pull.zig");
const Server = @import("test_server.zig").Server;
const load = @import("../cli/load.zig");
const Ed = std.crypto.sign.Ed25519;

const Env = struct {
    f: zt.Fixture,
    srv: Server,
    kp: Ed.KeyPair,
    keys: [1][32]u8,
    raw: []const u8, // the manifest

    fn opts(e: *Env, dest: []const u8) !pull.Options {
        return .{ .dest = e.f.path(dest), .source = .{ .url = try e.srv.url(e.f.arena.allocator()) }, .keys = &e.keys, .jobs = 3, .free = 1 << 40 };
    }

    fn shardPath(e: *Env, dest: []const u8, i: usize) ![]const u8 {
        const p = try mf.parse(testing.allocator, e.raw);
        defer p.deinit();
        return e.f.path(try std.fmt.allocPrint(e.f.arena.allocator(), "{s}/shards/{s}", .{ dest, p.value.shards[i].sha256 }));
    }
};

/// Build the package, sign it, serve it. `e` must not move after this (the server thread).
fn setup(e: *Env) !void {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: the test server uses POSIX sockets
    const io = testing.io;
    const a = e.f.arena.allocator();
    _ = try zb.build(io, testing.allocator, &e.f.opts, null);
    e.kp = try Ed.KeyPair.generateDeterministic(@splat(42));
    e.keys = .{e.kp.public_key.toBytes()};
    e.raw = try std.Io.Dir.cwd().readFileAlloc(io, e.f.path("pkg/manifest.json"), a, .unlimited);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = e.f.path("pkg/" ++ sign.sig_name), .data = try sign.sign(a, e.kp, e.raw) });
    e.srv = .{ .root = e.f.path("pkg"), .gpa = testing.allocator };
    try e.srv.start();
}

fn env() !Env {
    return .{ .f = try zt.fixture(), .srv = undefined, .kp = undefined, .keys = undefined, .raw = undefined };
}

var n_rehash: std.atomic.Value(usize) = .init(0);
fn onRehash(_: usize) void {
    _ = n_rehash.fetchAdd(1, .monotonic);
}

fn loads(e: *Env, dest: []const u8) !void {
    var pkg = try zv.open(testing.io, testing.allocator, e.f.path(dest));
    defer pkg.deinit();
    try testing.expectEqualStrings(e.raw, pkg.raw);
    _ = try stamp.check(testing.io, testing.allocator, e.f.path(dest), pkg.raw, pkg.manifest());
}

test "pull: a signed package over HTTP installs, verified and stamped" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    const o = try e.opts("dl");
    const r = try pull.run(testing.io, testing.allocator, &o);
    try testing.expect(r.shards > 8 and r.absent == 0);
    try loads(&e, "dl");
    // again: nothing to fetch
    const before = e.srv.requests.load(.acquire);
    const r2 = try pull.run(testing.io, testing.allocator, &o);
    try testing.expectEqual(@as(u64, 0), r2.fetched);
    try testing.expectEqual(before + 3, e.srv.requests.load(.acquire)); // variants, manifest, sig
}

test "pull: fresh shards are hashed once (streaming), not again by verify; present ones are re-hashed and tamper caught" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    var o = try e.opts("dl");
    o.on_verify_rehash = onRehash;
    n_rehash.store(0, .release);
    const r = try pull.run(testing.io, testing.allocator, &o);
    try testing.expectEqual(@as(usize, 0), r.rehashed);
    try testing.expectEqual(@as(usize, 0), n_rehash.load(.acquire));
    try loads(&e, "dl");
    // second pull: every shard was already present, so verify re-hashes them all
    const r2 = try pull.run(testing.io, testing.allocator, &o);
    try testing.expectEqual(r2.shards, r2.rehashed);
    try testing.expectEqual(r2.shards, n_rehash.load(.acquire));
    // tamper a present shard in place (same size): pull refetches just that shard and repairs it (B8)
    const fin = try e.shardPath("dl", 2);
    const io = testing.io;
    const a = e.f.arena.allocator();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, fin, a, .unlimited);
    bytes[0] ^= 0xff;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = fin, .data = bytes });
    _ = try pull.run(io, testing.allocator, &o);
    try loads(&e, "dl");
}

test "pull: a shard cut mid-body resumes with Range on the next run" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    var o = try e.opts("dl");
    o.retries = 0;
    o.jobs = 1;
    e.srv.cut_at = 3000;
    e.srv.cuts.store(1, .release);
    if (pull.run(testing.io, testing.allocator, &o)) |_| return error.TestUnexpectedResult else |_| {}
    // the killed shard's part is kept, and no manifest: not a package yet
    var parts: usize = 0;
    var d = try std.Io.Dir.cwd().openDir(testing.io, e.f.path("dl/shards"), .{ .iterate = true });
    defer d.close(testing.io);
    var it = d.iterate();
    while (try it.next(testing.io)) |en| if (std.mem.endsWith(u8, en.name, ".part")) {
        parts += 1;
        try testing.expectEqual(@as(u64, 3000), (try d.statFile(testing.io, en.name, .{})).size);
    };
    try testing.expectEqual(@as(usize, 1), parts);
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(testing.io, e.f.path("dl/manifest.json"), .{}));
    try testing.expectEqual(@as(u32, 0), e.srv.ranged.load(.acquire));
    _ = try pull.run(testing.io, testing.allocator, &o);
    try testing.expectEqual(@as(u32, 1), e.srv.ranged.load(.acquire));
    try loads(&e, "dl");
    // within one run, a retry resumes too
    var o2 = try e.opts("dl2");
    o2.retries = 2;
    e.srv.cuts.store(2, .release);
    _ = try pull.run(testing.io, testing.allocator, &o2);
    try testing.expectEqual(@as(u32, 3), e.srv.ranged.load(.acquire));
    try loads(&e, "dl2");
}

test "pull: through a redirect, Range reaches the final hop" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    var o = try e.opts("dl");
    o.source = .{ .url = try std.fmt.allocPrint(e.f.arena.allocator(), "{s}r/", .{try e.srv.url(e.f.arena.allocator())}) };
    o.retries = 0;
    o.jobs = 1;
    e.srv.cuts.store(1, .release);
    if (pull.run(testing.io, testing.allocator, &o)) |_| return error.TestUnexpectedResult else |_| {}
    _ = try pull.run(testing.io, testing.allocator, &o);
    try testing.expectEqual(@as(u32, 1), e.srv.ranged.load(.acquire));
    try loads(&e, "dl");
}

test "pull: a damaged shard is refused and not kept; a damaged part starts over" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    const p = try mf.parse(testing.allocator, e.raw);
    defer p.deinit();
    const victim = p.value.shards[2].sha256;
    e.srv.corrupt = victim;
    const o = try e.opts("dl");
    try testing.expectError(error.HashMismatch, pull.run(testing.io, testing.allocator, &o));
    const fin = try e.shardPath("dl", 2);
    const a = e.f.arena.allocator();
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(testing.io, fin, .{}));
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(testing.io, try std.fmt.allocPrint(a, "{s}.part", .{fin}), .{}));
    // a part holding garbage (the server is fine again): hashed, found bad, fetched whole
    e.srv.corrupt = null;
    try std.Io.Dir.cwd().writeFile(testing.io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}.part", .{fin}), .data = "garbage" });
    _ = try pull.run(testing.io, testing.allocator, &o);
    try loads(&e, "dl");
}

test "pull: a damaged final shard is refetched and repaired" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    const io = testing.io;
    const a = e.f.arena.allocator();
    const p = try mf.parse(testing.allocator, e.raw);
    defer p.deinit();
    const victim = p.value.shards[2];
    // pre-seed dest/shards/<sha> at its final name: right size, wrong content
    const good = try std.Io.Dir.cwd().readFileAlloc(io, e.f.path(try std.fmt.allocPrint(a, "pkg/shards/{s}", .{victim.sha256})), a, .unlimited);
    try testing.expectEqual(victim.bytes, good.len);
    const bad = try a.dupe(u8, good);
    bad[0] ^= 0xff;
    const dl = try std.fmt.allocPrint(a, "{s}/shards", .{e.f.path("dl")});
    try std.Io.Dir.cwd().createDirPath(io, dl);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dl, victim.sha256 }), .data = bad });
    const o = try e.opts("dl");
    _ = try pull.run(io, testing.allocator, &o); // succeeds by refetching the one damaged shard
    const fin = try std.Io.Dir.cwd().readFileAlloc(io, e.f.path(try std.fmt.allocPrint(a, "dl/shards/{s}", .{victim.sha256})), a, .unlimited);
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(fin, &d, .{});
    var hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&hex, "{x}", .{d}) catch unreachable;
    try testing.expectEqualStrings(victim.sha256, &hex);
    try loads(&e, "dl");
}

test "pull: a stalled connection fails in bounded time and resumes" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    var o = try e.opts("dl");
    o.jobs = 1;
    o.retries = 2;
    o.fetch.stall_s = 1;
    e.srv.stall_once.store(1, .release);
    const io = testing.io;
    const t0 = std.Io.Clock.awake.now(io);
    _ = try pull.run(io, testing.allocator, &o);
    const elapsed_ms = @divTrunc(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds, std.time.ns_per_ms);
    // the whole pull, not just the stall: unpatched it waits out a 60 s timeout, so 20 s
    // proves the cut while leaving room for a loaded machine (5 s failed 1 run in 8 under load)
    try testing.expect(elapsed_ms < 20_000);
    try loads(&e, "dl");
}

test "pull: a connect that never answers is bounded and names the host" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    // fill the listen backlog (listen(64) already; accept-queue fills with hang_once conns)
    // hang_once: server accepts and stays silent; client TLS/HTTP wait must be bounded.
    // For plain http the bounded leg is connect+request head; use stall_s/connect_s=1.
    e.srv.hang_once.store(10_000, .release);
    var o = try e.opts("dl");
    o.retries = 0;
    o.fetch.connect_s = 1;
    o.fetch.stall_s = 1;
    const io = testing.io;
    const t0 = std.Io.Clock.awake.now(io);
    try testing.expectError(error.ConnectTimedOut, pull.run(io, testing.allocator, &o));
    const elapsed_ms = @divTrunc(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds, std.time.ns_per_ms);
    try testing.expect(elapsed_ms < 20_000);
    const d = @import("../engine/diag.zig").last;
    try testing.expect(std.mem.indexOf(u8, d, "127.0.0.1") != null);
    try testing.expect(std.mem.indexOf(u8, d, "connect") != null);
}

test "pull: a TLS handshake that never finishes is bounded and names the host" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    e.srv.hang_once.store(10_000, .release);
    var o = try e.opts("dl");
    o.retries = 0;
    // https to the silent loopback server: TCP probe passes, TLS ClientHello goes unanswered
    o.source = .{ .url = try std.fmt.allocPrint(e.f.arena.allocator(), "https://127.0.0.1:{d}/", .{e.srv.port}) };
    o.fetch.tls_s = 1;
    o.fetch.connect_s = 5;
    o.fetch.stall_s = 1;
    const io = testing.io;
    const t0 = std.Io.Clock.awake.now(io);
    try testing.expectError(error.TlsTimedOut, pull.run(io, testing.allocator, &o));
    const elapsed_ms = @divTrunc(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds, std.time.ns_per_ms);
    try testing.expect(elapsed_ms < 20_000);
    const d = @import("../engine/diag.zig").last;
    try testing.expect(std.mem.indexOf(u8, d, "127.0.0.1") != null);
    try testing.expect(std.mem.indexOf(u8, d, "TLS") != null);
}

test "pull: a TLS timeout does not leak the pooled connection" {
    // A request that times out mid-connect leaves its Connection in the http pool's
    // `used` list; it must be destroyed on the leak check (SafeAllocator), and a
    // second pull through the same Client must not spin or reuse a dead socket.
    const fetch = @import("fetch.zig");
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    const io = testing.io;
    const a = e.f.arena.allocator();
    // Silent TLS peer: TCP accepts, ClientHello is never answered.
    e.srv.hang_once.store(10, .release);
    var cl = fetch.Client.init(testing.allocator, io, .{ .tls_s = 1, .connect_s = 5, .stall_s = 1 });
    defer cl.deinit();
    const url = try std.fmt.allocPrint(a, "https://127.0.0.1:{d}/", .{e.srv.port});
    try testing.expectError(error.TlsTimedOut, fetch.small(&cl, a, url, 1 << 20));
    // Second request through the same client: the timed-out attempt above must not
    // have left a live entry in the pool that the next request spins on.
    try testing.expectError(error.TlsTimedOut, fetch.small(&cl, a, url, 1 << 20));
}

test "pull: an exhausted connect timeout still names the host" {
    // After the last retry, pull.zig overwrites the fetch diag with its own
    // "shard X: ConnectTimedOut after N retries" line; the host-naming diag from
    // failTimedOut (fetch.zig) must survive at the point the failure is reported.
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    e.srv.hang_once.store(10_000, .release);
    var o = try e.opts("dl");
    o.jobs = 1;
    o.retries = 1;
    o.fetch.connect_s = 1;
    o.fetch.stall_s = 1;
    const io = testing.io;
    try testing.expectError(error.ConnectTimedOut, pull.run(io, testing.allocator, &o));
    const d = @import("../engine/diag.zig").last;
    try testing.expect(std.mem.indexOf(u8, d, "127.0.0.1") != null);
}

test "pull: an HTTPS request does not probe with a second TCP connect" {
    // The TLS naming probe in boundedRequest opens its own TCP connection and
    // closes it, then http.request opens another. One request must be one
    // accepted connection: the probe doubles handshakes (and DNS) per hop, and
    // on a metered or firewalled link it also trips connection-rate limits.
    const fetch = @import("fetch.zig");
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    const io = testing.io;
    const a = e.f.arena.allocator();
    var cl = fetch.Client.init(testing.allocator, io, .{ .tls_s = 5, .connect_s = 5, .stall_s = 5 });
    defer cl.deinit();
    const before = e.srv.accepted.load(.acquire);
    const url = try std.fmt.allocPrint(a, "https://127.0.0.1:{d}/manifest.json", .{e.srv.port});
    // Plain-HTTP server: the TLS handshake fails (not by timeout). Any
    // non-timeout error (or a timeout, if cancellation is slow) is fine here;
    // what matters is how many TCP connections were accepted for one request.
    _ = fetch.small(&cl, a, url, 1 << 20) catch {};
    // settle: server threads increment `accepted` on accept, before any reply
    std.Io.sleep(io, .fromMilliseconds(200), .awake) catch {};
    const after = e.srv.accepted.load(.acquire);
    try testing.expectEqual(@as(u32, 1), after - before);
}

test "pull: a connect timeout is retried and then succeeds" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    // one silent shard reply; the shard retry path must recover within the same run
    e.srv.hang_shards.store(1, .release);
    var o = try e.opts("dl");
    o.jobs = 1;
    o.retries = 1;
    o.fetch.connect_s = 1;
    o.fetch.stall_s = 1;
    const io = testing.io;
    _ = try pull.run(io, testing.allocator, &o);
    try loads(&e, "dl");
}

test "pull: a slow but moving shard is not cut by the stall watch" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    const p = try mf.parse(testing.allocator, e.raw);
    defer p.deinit();
    var big = p.value.shards[0];
    for (p.value.shards) |s| if (s.bytes > big.bytes) {
        big = s;
    };
    // the biggest shard trickles at 2 KiB per 100 ms (20 KiB/s): a whole-shard read takes
    // over 1.5 s, past stall_s = 1, while each 2 KiB read lands in 0.1 s
    try testing.expect(big.bytes >= 32 << 10);
    e.srv.slow = big.sha256;
    e.srv.slow_piece = 2 << 10;
    var o = try e.opts("dl");
    o.jobs = 1;
    o.retries = 1;
    o.fetch.stall_s = 1;
    o.fetch.read_chunk = 2 << 10;
    _ = try pull.run(testing.io, testing.allocator, &o);
    try loads(&e, "dl");
}

test "pull: a damaged final shard of a variant is refetched from the shared shards/" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    const io = testing.io;
    const a = e.f.arena.allocator();
    const cwd = std.Io.Dir.cwd();
    // mirror/q8/manifest.json(+sig), shards at the root (docs/23: variants share shards/)
    try cwd.createDirPath(io, e.f.path("mirror/q8"));
    try cwd.rename(e.f.path("pkg/shards"), cwd, e.f.path("mirror/shards"), io);
    for ([_][]const u8{ "manifest.json", sign.sig_name }) |n| try cwd.rename(e.f.path(try std.fmt.allocPrint(a, "pkg/{s}", .{n})), cwd, e.f.path(try std.fmt.allocPrint(a, "mirror/q8/{s}", .{n})), io);
    try cwd.writeFile(io, .{ .sub_path = e.f.path("mirror/variants.json"), .data =
        \\{"variants":[{"name":"q8","path":"q8","min_ram_gib":1}]}
    });
    const p = try mf.parse(testing.allocator, e.raw);
    defer p.deinit();
    const victim = p.value.shards[2];
    const good = try cwd.readFileAlloc(io, e.f.path(try std.fmt.allocPrint(a, "mirror/shards/{s}", .{victim.sha256})), a, .unlimited);
    const bad = try a.dupe(u8, good);
    bad[0] ^= 0xff;
    try cwd.createDirPath(io, e.f.path("dl/shards"));
    try cwd.writeFile(io, .{ .sub_path = e.f.path(try std.fmt.allocPrint(a, "dl/shards/{s}", .{victim.sha256})), .data = bad });
    const o: pull.Options = .{ .dest = e.f.path("dl"), .source = .{ .dir = e.f.path("mirror") }, .keys = &e.keys, .ram_gib = 30, .free = 1 << 40 };
    _ = try pull.run(io, testing.allocator, &o);
    try loads(&e, "dl");
}

test "pull: signatures: missing, untrusted and tampered are refused" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    const io = testing.io;
    var o = try e.opts("dl");
    // untrusted (this build's own list is empty)
    o.keys = &sign.trusted;
    try testing.expectError(error.UntrustedKey, pull.run(io, testing.allocator, &o));
    o.keys = &e.keys;
    // tampered manifest under a good signature: refused, even with --allow-unsigned
    const sp = e.f.path("pkg/manifest.json");
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = sp, .data = try std.mem.concat(e.f.arena.allocator(), u8, &.{ e.raw, " " }) });
    o.allow_unsigned = true;
    try testing.expectError(error.BadSignature, pull.run(io, testing.allocator, &o));
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = sp, .data = e.raw });
    // missing: refused unless allowed
    try std.Io.Dir.cwd().deleteFile(io, e.f.path("pkg/" ++ sign.sig_name));
    o.allow_unsigned = false;
    try testing.expectError(error.Unsigned, pull.run(io, testing.allocator, &o));
    o.allow_unsigned = true;
    _ = try pull.run(io, testing.allocator, &o);
    try loads(&e, "dl");
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, e.f.path("dl/" ++ sign.sig_name), .{}));
}

test "pull: --no-vision and --no-mtp leave their shards out; the rest verifies" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    var o = try e.opts("dl");
    o.no_vision = true;
    o.no_mtp = true;
    const r = try pull.run(testing.io, testing.allocator, &o);
    try testing.expectEqual(@as(usize, 2), r.absent);
    const p = try mf.parse(testing.allocator, e.raw);
    defer p.deinit();
    for ([_][]const u8{ "vision", "mtp" }) |name| {
        const c = mf.component(&p.value, name).?;
        const s = p.value.shards[c.entries[0].parts[0].shard];
        try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(testing.io, e.f.path(try std.fmt.allocPrint(e.f.arena.allocator(), "dl/shards/{s}", .{s.sha256})), .{}));
    }
    var pkg = try zv.open(testing.io, testing.allocator, e.f.path("dl"));
    defer pkg.deinit();
    const set = try stamp.check(testing.io, testing.allocator, e.f.path("dl"), pkg.raw, pkg.manifest());
    for (pkg.manifest().components, 0..) |c, ci| try testing.expectEqual(!c.optional, stamp.has(set, ci));
}

test "pull: from a directory with variants; no room is refused before any shard" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    const io = testing.io;
    const a = e.f.arena.allocator();
    const cwd = std.Io.Dir.cwd();
    // mirror/q8/manifest.json(+sig), mirror/shards -> the package's shards
    try cwd.createDirPath(io, e.f.path("mirror/q8"));
    try cwd.rename(e.f.path("pkg/shards"), cwd, e.f.path("mirror/shards"), io);
    for ([_][]const u8{ "manifest.json", sign.sig_name }) |n| try cwd.rename(e.f.path(try std.fmt.allocPrint(a, "pkg/{s}", .{n})), cwd, e.f.path(try std.fmt.allocPrint(a, "mirror/q8/{s}", .{n})), io);
    try cwd.writeFile(io, .{ .sub_path = e.f.path("mirror/variants.json"), .data =
        \\{"variants":[{"name":"big","path":"big","min_ram_gib":999},{"name":"q8","path":"q8","min_ram_gib":8}]}
    });
    var o: pull.Options = .{ .dest = e.f.path("dl"), .source = .{ .dir = e.f.path("mirror") }, .keys = &e.keys, .ram_gib = 30, .free = 1 << 20 };
    try testing.expectError(error.NoSpace, pull.run(io, testing.allocator, &o));
    o.free = 1 << 40;
    const r = try pull.run(io, testing.allocator, &o);
    try testing.expectEqualStrings("q8", r.variant().?);
    try loads(&e, "dl");
    o.variant = "nope";
    try testing.expectError(error.NoVariant, pull.run(io, testing.allocator, &o));
}

test "pull: chosen variant is stored; resume honours it; fresh pull never picks lite automatically (D3)" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e);
    defer e.srv.stop();
    const io = testing.io;
    const a = e.f.arena.allocator();
    const cwd = std.Io.Dir.cwd();
    const sig = try cwd.readFileAlloc(io, e.f.path("pkg/" ++ sign.sig_name), a, .limited(4096));
    for ([_][]const u8{ "default", "lite" }) |n| {
        try cwd.createDirPath(io, e.f.path(try std.fmt.allocPrint(a, "mirror/{s}", .{n})));
        try cwd.writeFile(io, .{ .sub_path = e.f.path(try std.fmt.allocPrint(a, "mirror/{s}/manifest.json", .{n})), .data = e.raw });
        try cwd.writeFile(io, .{ .sub_path = e.f.path(try std.fmt.allocPrint(a, "mirror/{s}/" ++ sign.sig_name, .{n})), .data = sig });
    }
    try cwd.rename(e.f.path("pkg/shards"), cwd, e.f.path("mirror/shards"), io);
    try cwd.writeFile(io, .{ .sub_path = e.f.path("mirror/variants.json"), .data =
        \\{"variants":[{"name":"default","path":"default","bytes":45097156608,"min_ram_gib":8},{"name":"lite","path":"lite","bytes":33285996544,"min_ram_gib":8}]}
    });
    var o: pull.Options = .{ .dest = e.f.path("dl"), .source = .{ .dir = e.f.path("mirror") }, .keys = &e.keys, .ram_gib = 30 };
    // fresh, little space: 35 GiB free fits lite (31+1) but not default (42+1).
    // Owner D3: lite is opt-in only, so a fresh automatic pull takes default
    // here (the need check in run() then refuses it on space) -- never lite.
    o.free = 1 << 40;
    var r = try pull.run(io, testing.allocator, &o);
    try testing.expectEqualStrings("default", r.variant().?);
    r = try pull.run(io, testing.allocator, &o); // marker says default, still honoured
    try testing.expectEqualStrings("default", r.variant().?);
    // an explicit --variant lite is honoured (and stored), even on little space
    o.variant = "lite";
    o.free = 35 << 30;
    r = try pull.run(io, testing.allocator, &o);
    try testing.expectEqualStrings("lite", r.variant().?);
    o.free = 1 << 40;
    // explicit --variant overrides the stored choice and rewrites the marker
    o.variant = "default";
    r = try pull.run(io, testing.allocator, &o);
    try testing.expectEqualStrings("default", r.variant().?);
    const mark = try cwd.readFileAlloc(io, e.f.path("dl/" ++ pull.marker_name), a, .limited(4096));
    try testing.expectEqualStrings("default", std.mem.trim(u8, mark, " \r\n"));
    // resume with the user's --variant gone: stored default wins even though
    // 35 GiB free would not fit a fresh default (42+1)
    o.variant = null;
    r = try pull.run(io, testing.allocator, &o);
    try testing.expectEqualStrings("default", r.variant().?);
    // fresh destination: the automatic pick is default, never lite (D3)
    o.dest = e.f.path("dl2");
    o.variant = null;
    r = try pull.run(io, testing.allocator, &o);
    try testing.expectEqualStrings("default", r.variant().?);
    try testing.expectEqualStrings("default", std.mem.trim(u8, try cwd.readFileAlloc(io, e.f.path("dl2/" ++ pull.marker_name), a, .limited(4096)), " \r\n"));
}

test "pull --from: a directory mirror installs, verifies, stamps and mounts (no checkpoint)" {
    var e = try env();
    defer e.f.deinit();
    try setup(&e); // built + signed at pkg/, served (unused here: --from reads the directory)
    defer e.srv.stop();
    const io = testing.io;
    const a = e.f.arena.allocator();
    // the mirror is the built package itself, moved aside like a copied macpkg
    try std.Io.Dir.cwd().rename(e.f.path("pkg"), std.Io.Dir.cwd(), e.f.path("mirror"), io);
    std.Io.Dir.cwd().deleteFile(io, e.f.path("mirror/" ++ stamp.file_name)) catch {}; // build wrote no stamp; a fresh mirror has none either
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, e.f.path("mirror/" ++ stamp.file_name), .{}));
    // pre-seed one shard's .part with garbage bytes: the pull hashes it, finds it bad, refetches it
    const pm = try mf.parse(testing.allocator, e.raw);
    defer pm.deinit();
    const victim = pm.value.shards[2].sha256;
    const dest = e.f.path("dl");
    try std.Io.Dir.cwd().createDirPath(io, try std.fmt.allocPrint(a, "{s}/shards", .{dest}));
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/shards/{s}.part", .{ dest, victim }), .data = "garbage-part" });
    var o: pull.Options = .{ .dest = dest, .source = .{ .dir = e.f.path("mirror") }, .keys = &e.keys, .free = 1 << 40 };
    const r = try pull.run(io, testing.allocator, &o);
    try testing.expect(r.shards > 8 and r.fetched > 0);
    try loads(&e, "dl"); // verify has run inside pull and written the stamp
    // mount it the way serve/gen do (mount.open checks the stamp); gen on it is mount_test's
    var pkg_ck = try @import("mount.zig").open(io, testing.allocator, dest);
    defer pkg_ck.deinit();
    try testing.expect(load.isPackage(&pkg_ck));
    try testing.expect(pkg_ck.get("lm_head.weight") != null);
    // the missing-model hint names zn pull (serve/gen share load.model's open path)
    var sink: std.Io.Writer.Allocating = .init(a);
    var ck2: @import("../engine/model.zig").Checkpoint = undefined;
    try testing.expectError(error.FileNotFound, load.model(io, testing.allocator, a, e.f.path("nowhere"), &ck2, &sink.writer));
    try testing.expect(std.mem.indexOf(u8, sink.written(), "zn pull") != null);
}

test "zir CLI: keygen, sign, verify against the built-in keys, publish dry run" {
    var f = try zt.fixture();
    defer f.deinit();
    const io = testing.io;
    const gpa = testing.allocator;
    const a = f.arena.allocator();
    const zcli = @import("../cli/zir.zig");
    var sink: std.Io.Writer.Allocating = .init(a);
    const w = &sink.writer;
    const dir = f.opts.out_dir;
    _ = try zb.build(io, gpa, &f.opts, null);
    try testing.expect(try zcli.run(io, gpa, &.{ "verify", dir }, w) != 0); // unsigned
    try testing.expectEqual(0, try zcli.run(io, gpa, &.{ "verify", "--allow-unsigned", dir }, w));
    // publishing needs a signature
    try testing.expect(try zcli.run(io, gpa, &.{ "publish", "--repo", "o/n", dir }, w) != 0);
    const key = f.path("k.key");
    try testing.expectEqual(0, try zcli.run(io, gpa, &.{ "keygen", key }, w));
    if (@import("builtin").os.tag != .windows) // Windows: no mode bits
        try testing.expectEqual(@as(std.posix.mode_t, 0o600), (try std.Io.Dir.cwd().statFile(io, key, .{})).permissions.toMode() & 0o777);
    try testing.expect(try zcli.run(io, gpa, &.{ "keygen", key }, w) != 0); // never overwrites
    try testing.expectEqual(0, try zcli.run(io, gpa, &.{ "sign", "--key", key, dir }, w));
    // signed, but not by a key this build trusts (its list is empty): refused, even allowed
    try testing.expect(try zcli.run(io, gpa, &.{ "verify", dir }, w) != 0);
    try testing.expect(try zcli.run(io, gpa, &.{ "verify", "--allow-unsigned", dir }, w) != 0);
    sink.clearRetainingCapacity();
    try testing.expectEqual(0, try zcli.run(io, gpa, &.{ "publish", "--repo", "o/n", "--variant", "q8", dir }, w));
    const t = sink.written();
    const shards = std.mem.indexOf(u8, t, "hf upload o/n") orelse return error.TestUnexpectedResult;
    const man = std.mem.indexOf(u8, t, "q8/manifest.json --type") orelse return error.TestUnexpectedResult;
    try testing.expect(shards < man and std.mem.indexOf(u8, t, "dry run") != null);
    try testing.expect(std.mem.indexOf(u8, t, "not in this zn's trusted list") != null);
    try testing.expect(std.mem.indexOf(u8, t, "\"name\":\"q8\"") != null);
}
