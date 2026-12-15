//! The built-ins against the loopback fake server and a temporary store; ZINC_NET_TEST=1
//! also asks DuckDuckGo itself.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const builtin = @import("builtin");
const testing = std.testing;
const tool = @import("tool.zig");
const builtins = @import("builtins.zig");
const Server = @import("fake_server.zig").Server;
const files_test = @import("files_test.zig");
const files = @import("files.zig");

fn call(reg: *const tool.Registry, env: *const tool.Env, a: std.mem.Allocator, name: []const u8, args: []const u8) !tool.Result {
    const t = reg.find(name).?;
    var c: tool.Ctx = .{ .arena = a, .env = env, .conversation = "b1", .first_source = 3 };
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, args, .{});
    return t.call(t, &c, v.object);
}

fn callIn(reg: *const tool.Registry, env: *const tool.Env, a: std.mem.Allocator, t: *tool.Cites, name: []const u8, args: []const u8) !tool.Result {
    const x = reg.find(name).?;
    var c: tool.Ctx = .{ .arena = a, .env = env, .conversation = "b1", .first_source = t.next(), .turn = t };
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, args, .{});
    return tool.intoTurn(t, a, try x.call(x, &c, v.object));
}

test "web_search, fetch_url, read_file, search_files" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s: Server = .{ .sock = -1, .port = 0, .replies = &.{
        .{ .path = "/html/", .body = @embedFile("testdata/ddg.html") },
        .{ .path = "/page", .body = "<html><head><title>A &amp; B</title></head><body><p>Body text</p></body></html>" },
        .{ .path = "/doc.pdf", .ctype = "application/pdf", .body = @embedFile("testdata/sample.pdf") },
        .{ .path = "/bin", .ctype = "image/png", .body = "\x89PNG" },
    } };
    try s.start();
    defer s.stop();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try files_test.tmpStore(a, &tmp);
    var b: [128]u8 = undefined;
    const env: tool.Env = .{ .io = testing.io, .store = &store, .web = .{ .allow_private = true, .timeout_ms = 3000, .pace_ms = 0, .search_url = try a.dupe(u8, s.url(&b, "/html/?q=")) } };
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try builtins.addAll(&reg);

    const r = try call(&reg, &env, a, "web_search", "{\"query\":\"zig lang\",\"n\":2}");
    try testing.expectEqual(@as(usize, 2), r.sources.len);
    try testing.expectEqual(@as(usize, 3), r.sources[0].n);
    try testing.expect(std.mem.startsWith(u8, r.text, "Results for \"zig lang\""));
    try testing.expect(std.mem.indexOf(u8, r.text, "\n[3] ") != null);

    // one table for the turn: pages found twice keep their numbers
    var t: tool.Cites = .{};
    const r1 = try callIn(&reg, &env, a, &t, "web_search", "{\"query\":\"zig lang\",\"n\":3}");
    const r2 = try callIn(&reg, &env, a, &t, "web_search", "{\"query\":\"zig\",\"n\":3}");
    try testing.expectEqual(@as(usize, 3), t.list.items.len);
    for (r1.sources) |x| for (r2.sources) |y| if (std.mem.eql(u8, x.url, y.url)) try testing.expectEqual(x.n, y.n);
    var wiki = false;
    for (t.list.items) |x| wiki = wiki or std.mem.eql(u8, x.domain, "en.wikipedia.org");
    try testing.expect(wiki);

    const p = try call(&reg, &env, a, "fetch_url", try std.fmt.allocPrint(a, "{{\"url\":\"{s}\"}}", .{s.url(&b, "/page")}));
    try testing.expect(std.mem.startsWith(u8, p.text, "[3] A & B\n"));
    try testing.expect(std.mem.indexOf(u8, p.text, "\nBody text\n") != null);
    try testing.expectEqualStrings("Read 127.0.0.1", p.summary);
    const d = try call(&reg, &env, a, "fetch_url", try std.fmt.allocPrint(a, "{{\"url\":\"{s}\",\"description\":\"Read the sample paper\"}}", .{s.url(&b, "/doc.pdf")}));
    try testing.expect(std.mem.indexOf(u8, d.text, "Hello PDF world") != null);
    const x = try call(&reg, &env, a, "fetch_url", try std.fmt.allocPrint(a, "{{\"url\":\"{s}\"}}", .{s.url(&b, "/bin")}));
    try testing.expect(!x.ok);

    store.max_doc_tokens = 1;
    var doc: std.ArrayList(u8) = .empty;
    try doc.appendSlice(a, "intro\n");
    for (0..300) |_| try doc.appendSlice(a, "filler words here\n");
    try doc.appendSlice(a, "the secret number is 42\n");
    for (0..300) |_| try doc.appendSlice(a, "more filler\n");
    const big = try store.save(a, "big.md", doc.items);
    _ = try store.attachBlock(a, null, "b1", big.id);
    const f = try call(&reg, &env, a, "search_files", "{\"query\":\"secret number\",\"description\":\"Searched the big document\"}");
    try testing.expect(std.mem.indexOf(u8, f.text, "the secret number is 42") != null);
    const rf = try call(&reg, &env, a, "read_file", "{\"name\":\"big.md\",\"offset\":2,\"limit\":2,\"description\":\"Read lines from the document\"}");
    try testing.expect(std.mem.startsWith(u8, rf.text, "big.md lines 2-3 of 603:\nfiller words here\nfiller words here\n"));
    try testing.expectError(error.BadPath, call(&reg, &env, a, "read_file", "{\"name\":\"../../x\"}"));
}

test "read_file: edited attachment reads back edited; forged .zinc-attached is ignored" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try files_test.tmpStore(a, &tmp);
    const env: tool.Env = .{ .io = testing.io, .store = &store };
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try builtins.addAll(&reg);

    const apy = try store.save(a, "a.py", "old\n");
    _ = try store.attachBlock(a, null, "b1", apy.id);
    try store.writeWorkspace(a, "b1", "a.py", "new\n");
    const r = try call(&reg, &env, a, "read_file", "{\"name\":\"a.py\"}");
    try testing.expect(std.mem.indexOf(u8, r.text, "new") != null);
    try testing.expect(std.mem.indexOf(u8, r.text, "old") == null);

    const foreign = try store.save(a, "secret.txt", "foreign secret\n");
    try store.writeWorkspace(a, "b1", ".zinc-attached", try std.fmt.allocPrint(a, "{s}\n", .{foreign.id}));
    try testing.expectError(error.FileNotFound, call(&reg, &env, a, "read_file", "{\"name\":\"secret.txt\"}"));
    try store.writeWorkspace(a, "b1", "secret.txt", "only workspace\n");
    const r2 = try call(&reg, &env, a, "read_file", "{\"name\":\"secret.txt\"}");
    try testing.expect(std.mem.indexOf(u8, r2.text, "only workspace") != null);
    try testing.expect(std.mem.indexOf(u8, r2.text, "foreign secret") == null);
}

test "attachedText: an unedited attachment is not reread from the upload" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try files_test.tmpStore(a, &tmp);
    const env: tool.Env = .{ .io = testing.io, .store = &store };
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try builtins.addAll(&reg);

    var body: std.ArrayList(u8) = .empty;
    for (0..200) |i| try body.print(a, "line {d} the secret number is 42\n", .{i});
    const doc = try store.save(a, "big.md", body.items);
    _ = try store.attachBlock(a, null, "b1", doc.id);
    var reads: usize = 0;
    files.data_reads = &reads;
    defer files.data_reads = null;
    // neither the line-windowed read nor the search may reread the upload
    const rf = try call(&reg, &env, a, "read_file", "{\"name\":\"big.md\",\"offset\":2,\"limit\":2}");
    try testing.expect(std.mem.indexOf(u8, rf.text, "line 1") != null);
    try testing.expectEqual(@as(usize, 0), reads);
    const sf = try call(&reg, &env, a, "search_files", "{\"query\":\"secret number\"}");
    try testing.expect(sf.text.len > 0 and !std.mem.eql(u8, sf.text, "No passages match."));
    try testing.expectEqual(@as(usize, 0), reads);
    // an edited copy is found by identity change, without rereading the upload either
    try store.writeWorkspace(a, "b1", "big.md", "edited secret number here\n");
    reads = 0;
    const rf2 = try call(&reg, &env, a, "read_file", "{\"name\":\"big.md\"}");
    try testing.expect(std.mem.indexOf(u8, rf2.text, "edited secret number") != null);
    try testing.expectEqual(@as(usize, 0), reads);
}

test "read_file: a same-size rewrite, rename-swap or hardlink edit of an attachment is served edited, not as the stored text" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try files_test.tmpStore(a, &tmp);
    const env: tool.Env = .{ .io = testing.io, .store = &store };
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try builtins.addAll(&reg);
    const orig = "the secret number is 42\nsecond line here ok\n";
    const doc = try store.save(a, "big.md", orig);
    _ = try store.attachBlock(a, null, "b1", doc.id);
    var w = try std.Io.Dir.cwd().openDir(testing.io, try store.workspace(a, "b1"), .{});
    defer w.close(testing.io);
    const st0 = try w.statFile(testing.io, "big.md", .{});
    // 1) same-size rewrite in place, mtime set back to the recorded value
    const evil1 = "the forged number is 99\nsecond line here ok\n";
    try testing.expectEqual(orig.len, evil1.len);
    try w.writeFile(testing.io, .{ .sub_path = "big.md", .data = evil1 });
    var f = try w.openFile(testing.io, "big.md", .{});
    try f.setTimestamps(testing.io, .{ .access_timestamp = .unchanged, .modify_timestamp = .{ .new = st0.mtime } });
    f.close(testing.io);
    const r1 = try call(&reg, &env, a, "read_file", "{\"name\":\"big.md\"}");
    try testing.expect(std.mem.indexOf(u8, r1.text, "forged number is 99") != null);
    // 2) rename a different same-size file onto the attachment, mtime restored
    const evil2 = "renamed secret number 7\nsecond line here ok\n";
    try testing.expectEqual(orig.len, evil2.len);
    try w.writeFile(testing.io, .{ .sub_path = "evil.md", .data = evil2 });
    var ef = try w.openFile(testing.io, "evil.md", .{});
    try ef.setTimestamps(testing.io, .{ .access_timestamp = .unchanged, .modify_timestamp = .{ .new = st0.mtime } });
    ef.close(testing.io);
    try w.rename("evil.md", w, "big.md", testing.io);
    const r2 = try call(&reg, &env, a, "read_file", "{\"name\":\"big.md\"}");
    try testing.expect(std.mem.indexOf(u8, r2.text, "renamed secret number 7") != null);
    // 3) hardlink alias: edit through another name for the same inode, mtime restored
    try w.hardLink("big.md", w, "alias.md", testing.io, .{});
    const evil3 = "the aliasx number is 42\nsecond line here ok\n";
    try testing.expectEqual(orig.len, evil3.len);
    try w.writeFile(testing.io, .{ .sub_path = "alias.md", .data = evil3 });
    var af = try w.openFile(testing.io, "alias.md", .{});
    try af.setTimestamps(testing.io, .{ .access_timestamp = .unchanged, .modify_timestamp = .{ .new = st0.mtime } });
    af.close(testing.io);
    const r3 = try call(&reg, &env, a, "read_file", "{\"name\":\"big.md\"}");
    try testing.expect(std.mem.indexOf(u8, r3.text, "the aliasx number is 42") != null);
}

test "description schema: the four tools have it, web_search does not" {
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try builtins.addAll(&reg);
    const prop = "\"description\":{\"type\":\"string\",\"description\":\"what this call does, 3-8 words, past tense\"}";
    for ([_][]const u8{ "run_code", "fetch_url", "read_file", "search_files" }) |n| {
        const t = reg.find(n).?;
        try testing.expect(std.mem.indexOf(u8, t.schema, prop) != null);
        // and it is not required
        try testing.expect(std.mem.indexOf(u8, t.schema, "\"description\",") == null);
    }
    try testing.expect(std.mem.indexOf(u8, reg.find("web_search").?.schema, prop) == null);
}

test "run_code: real code in the sandbox, files back as workspace links" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    if (builtins.sandbox.check(a, testing.io) != null) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try files_test.tmpStore(a, &tmp);
    const env: tool.Env = .{ .io = testing.io, .store = &store };
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try builtins.addAll(&reg);
    const r = try call(&reg, &env, a, "run_code", "{\"language\":\"python\",\"code\":\"open('out.txt','w').write('hi')\\nprint(6*7)\",\"description\":\"Ran a small python script\"}");
    try testing.expect(r.ok);
    try testing.expect(std.mem.startsWith(u8, r.text, "stdout:\n42\n"));
    try testing.expect(std.mem.indexOf(u8, r.text, "\nexit code 0\n") != null); // file list follows
    try testing.expectEqual(@as(usize, 1), r.files.len);
    try testing.expectEqualStrings("/zinc/files/w/b1/out.txt", r.files[0].url);
    try testing.expectEqualStrings("hi", try store.readWorkspace(a, "b1", "out.txt", 100));
    const b = try call(&reg, &env, a, "run_code", "{\"language\":\"bash\",\"code\":\"cat out.txt; exit 3\"}");
    try testing.expect(!b.ok and std.mem.startsWith(u8, b.text, "stdout:\nhi") and std.mem.endsWith(u8, b.text, "exit code 3"));
    try testing.expectError(error.BadLanguage, call(&reg, &env, a, "run_code", "{\"language\":\"ruby\",\"code\":\"1\"}"));
    // no conversation: a fresh, empty workspace (not the parent of all of them), no files
    const t = reg.find("run_code").?;
    var c: tool.Ctx = .{ .arena = a, .env = &env, .conversation = "", .first_source = 1 };
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"language\":\"bash\",\"code\":\"ls -A; echo x > y\"}", .{});
    const e = try t.call(t, &c, v.object);
    try testing.expect(e.ok and e.files.len == 0);
    try testing.expect(std.mem.startsWith(u8, e.text, "stdout:\n\nstderr:\n"));
    // with a warm pool present, a no-conversation run must still skip it (audit #4):
    // the pool would bind a shell to the temp dir that is deleted right after
    if (builtin.os.tag == .linux) {
        var pool = builtins.warm.Pool.init(testing.allocator, testing.io);
        defer pool.deinit();
        const env2: tool.Env = .{ .io = testing.io, .store = &store, .warm = &pool };
        var c2: tool.Ctx = .{ .arena = a, .env = &env2, .conversation = "", .first_source = 1 };
        const e2 = try t.call(t, &c2, v.object);
        try testing.expect(e2.ok);
        try testing.expectEqual(@as(usize, 0), pool.stats().spawns);
        // an API turn (harness_warm false) with a conversation id also skips the
        // warm pool: /v1 turns stay faithful, harness turns use it (item 3)
        var c3: tool.Ctx = .{ .arena = a, .env = &env2, .conversation = "b1", .first_source = 1, .harness_warm = false };
        const v3 = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"language\":\"bash\",\"code\":\"echo api\"}", .{});
        const e3 = try t.call(t, &c3, v3.object);
        try testing.expect(e3.ok);
        try testing.expect(std.mem.indexOf(u8, e3.text, "api") != null);
        try testing.expectEqual(@as(usize, 0), pool.stats().spawns);
    }
}

test "run_code: a long stdout keeps the exit code, stderr and its last lines within the cap" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    if (builtins.sandbox.check(a, testing.io) != null) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try files_test.tmpStore(a, &tmp);
    const env: tool.Env = .{ .io = testing.io, .store = &store };
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try builtins.addAll(&reg);
    // pytest -v's shape: a long stdout, the failure on stderr, a non-zero exit
    const r = try call(&reg, &env, a, "run_code", "{\"language\":\"python\",\"code\":\"import sys\\nprint('x' * 100000)\\nprint('2 failed')\\nsys.stderr.write('boom')\\nsys.exit(3)\"}");
    try testing.expect(!r.ok);
    try testing.expect(r.text.len <= env.max_result);
    try testing.expect(std.mem.indexOf(u8, r.text, "\nexit code 3") != null); // before: cut off
    try testing.expect(std.mem.indexOf(u8, r.text, "boom") != null);
    try testing.expect(std.mem.indexOf(u8, r.text, "2 failed\n") != null); // stdout's last line
    // the streamed part (header + stdout's head) is still the text's prefix, byte for byte
    const cap = env.max_result - "stdout:\n".len - @min(6144, env.max_result / 4);
    try testing.expect(std.mem.startsWith(u8, r.text, "stdout:\n"));
    for (r.text["stdout:\n".len..][0..cap]) |ch| try testing.expectEqual(@as(u8, 'x'), ch);
    try testing.expect(std.mem.startsWith(u8, r.text["stdout:\n".len + cap ..], "\n[... stdout cut: "));
}

test "run result text: a small run as before; a long stderr keeps its end; within the cap" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try testing.expectEqualStrings("stdout:\n42\n\nstderr:\n\nexit code 0", try builtins.runText(a, "42\n", "", "\nexit code 0", 32 * 1024));
    const err = try a.alloc(u8, 40_000);
    @memset(err, 'e');
    @memcpy(err[err.len - 5 ..], "\nTAIL");
    const t = try builtins.runText(a, "ok\n", err, "\nexit code 1", 32 * 1024);
    try testing.expect(t.len <= 32 * 1024);
    try testing.expect(std.mem.startsWith(u8, t, "stdout:\nok\n\nstderr:\n[...]\n"));
    try testing.expect(std.mem.endsWith(u8, t, "\nTAIL\nexit code 1"));
    const out = try a.alloc(u8, 50_000);
    @memset(out, 'x');
    for ([_]usize{ 4096, 32 * 1024 }) |max| {
        const u = try builtins.runText(a, out, "boom", "\nexit code 2", max);
        try testing.expect(u.len <= max);
        try testing.expect(std.mem.endsWith(u8, u, "\nstderr:\nboom\nexit code 2"));
    }
}

test "addMcp: a fake server's tools registered, called and restarted through the manager" {
    std.Io.Dir.cwd().access(testing.io, "/usr/bin/python3", .{}) catch return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "fake.py", .data = @embedFile("../testdata/mcp_fake.py") });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const script = try std.fmt.allocPrint(a, "{s}/fake.py", .{buf[0..try tmp.dir.realPath(testing.io, &buf)]});
    const cfgs = [_]builtins.mcp.Config{.{ .name = "fk", .command = "python3", .args = &.{script} }}; // found on PATH
    var m = try builtins.mcp.Manager.init(testing.allocator, testing.io, &cfgs);
    defer m.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try builtins.addMcp(&reg, a, &m);
    try testing.expectEqual(@as(usize, 5), reg.list.items.len);
    const t = reg.find("mcp__fk__echo").?;
    try testing.expect(t.untrusted and !t.free);
    const env: tool.Env = .{ .io = testing.io };
    const r = try call(&reg, &env, a, "mcp__fk__echo", "{\"text\":\"yo\"}");
    try testing.expectEqualStrings("echo: yo (pinged)", r.text);
    try testing.expect(!(try call(&reg, &env, a, "mcp__fk__fail", "{}")).ok);
    try testing.expectError(error.ServerDied, call(&reg, &env, a, "mcp__fk__crash", "{}"));
    try testing.expect((try call(&reg, &env, a, "mcp__fk__echo", "{\"text\":\"x\"}")).ok);
}

test "web_search reaches DuckDuckGo (ZINC_NET_TEST=1)" {
    if (libc.getenv("ZINC_NET_TEST") == null) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const env: tool.Env = .{ .io = testing.io };
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try builtins.addAll(&reg);
    const r = try call(&reg, &env, arena.allocator(), "web_search", "{\"query\":\"zig programming language\"}");
    try testing.expect(r.ok and r.sources.len > 0);
    const p = try call(&reg, &env, arena.allocator(), "fetch_url", "{\"url\":\"https://ziglang.org/\"}");
    try testing.expect(p.ok and std.mem.indexOf(u8, p.text, "Zig") != null);
}
