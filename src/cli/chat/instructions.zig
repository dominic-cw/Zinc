//! Project instructions for `zn chat` (harness-only, never on /v1 turns): AGENTS.md and
//! CLAUDE.md from the cwd up to the git root, plus the user's own files, farthest first so
//! the nearest wins on conflict, each with its path header. @file imports expand one level
//! deep; everything is size-capped. Loaded once at session start (chat.zig) and listed by
//! /instructions (commands.zig); the text becomes part of the system prompt after Zinc's own.
const std = @import("std");

/// Per file, with its imports, and for the whole block.
pub const max_file: usize = 32 << 10;
pub const max_total: usize = 128 << 10;
const max_imports: usize = 8;
const read_cap: usize = 256 << 10;

pub const Loaded = struct {
    path: []const u8,
    bytes: usize,
    truncated: bool = false,
    /// The user's own file (or its import), not the project's.
    home: bool = false,
};

/// Any file came from the project (the repo, not the user's home): untrusted
/// text, so the turn starts tainted (the injection gate, tools/loop.zig).
pub fn fromProject(labels: []const Loaded) bool {
    for (labels) |l| if (!l.home) return true;
    return false;
}

pub const Instructions = struct {
    labels: []Loaded = &.{},
    /// The block that goes in the system prompt ("" when nothing was found).
    text: []const u8 = "",
};

const State = struct {
    a: std.mem.Allocator,
    io: std.Io,
    labels: std.ArrayList(Loaded) = .empty,
    blocks: std.ArrayList([]const u8) = .empty,
    seen: std.ArrayList([]const u8) = .empty,
    total: usize = 0,
    imports: usize = 0,
    /// The one root this session's files live under: the project (the git root,
    /// or the cwd without one), as a real path. Imports of a project file stay
    /// under it; the two home files are allowed only by exact real path, and
    /// their own imports stay under home. Nothing else is ever read.
    root: ?[]const u8 = null,
    home: ?[]const u8 = null,

    /// Read (once per real path) and sanitize a file; null when missing, outside
    /// the caller's root (by the opened file's real path, so a symlink or a
    /// swapped file counts), or unreadable. The file is opened once and read
    /// from that handle: no check-then-reopen.
    fn readFile(st: *State, path: []const u8, allowed_root: ?[]const u8, exact: ?[]const u8) !?[]u8 {
        const f = std.Io.Dir.cwd().openFile(st.io, path, .{}) catch return null;
        defer f.close(st.io);
        if ((f.stat(st.io) catch return null).kind != .file) return null; // no FIFOs/dirs
        var pb: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const n = f.realPath(st.io, &pb) catch return null;
        const real = pb[0..n];
        for (st.seen.items) |s| if (samePath(s, real)) return null;
        if (exact) |e| {
            if (!samePath(e, real)) return null;
        } else if (allowed_root) |r| {
            if (!beneath(r, real)) return null;
        } else return null;
        try st.seen.append(st.a, try st.a.dupe(u8, real));
        var buf: [8192]u8 = undefined;
        var rdr = f.readerStreaming(st.io, &buf);
        const data = rdr.interface.allocRemaining(st.a, .limited(read_cap)) catch return null;
        return try sanitize(st.a, data);
    }
};

fn isSep(c: u8) bool {
    // '\' separates paths only on Windows; elsewhere it is a filename byte, so
    // treating it as a separator there would widen the containment roots below.
    return c == '/' or (@import("builtin").os.tag == .windows and c == '\\');
}

fn samePath(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ca, cb| {
        if (ca == cb) continue;
        if (isSep(ca) and isSep(cb)) continue;
        return false;
    }
    return true;
}

fn beneath(root: []const u8, path: []const u8) bool {
    if (samePath(root, path)) return true;
    if (path.len <= root.len or !samePath(path[0..root.len], root)) return false;
    return (root.len > 0 and isSep(root[root.len - 1])) or isSep(path[root.len]);
}

/// The instruction files for a session in `cwd` (absolute), oldest (farthest) first:
/// ~/.config/zinc/AGENTS.md, ~/.claude/CLAUDE.md, then AGENTS.md and CLAUDE.md in each
/// directory from the git root down to `cwd`. Missing files are skipped.
pub fn load(a: std.mem.Allocator, io: std.Io, home: []const u8, cwd: []const u8) !Instructions {
    var st: State = .{ .a = a, .io = io };
    const dirs = try chain(a, io, cwd);
    // each file's own root: project files (and their imports) under the project
    // root alone; home is never an allowed root for them. The two home files
    // are allowed by exact path; only their own imports may use home.
    if (dirs.len > 0) st.root = realDir(a, io, dirs[0]);
    st.home = realDir(a, io, home);
    // the exact expected real paths: home's real path joined to each name, so
    // a symlink at that path resolves elsewhere and is refused when opened
    try fileHome(&st, try std.fmt.allocPrint(a, "{s}/.config/zinc/AGENTS.md", .{home}), try join(a, st.home orelse home, ".config/zinc/AGENTS.md"), 1);
    try fileHome(&st, try std.fmt.allocPrint(a, "{s}/.claude/CLAUDE.md", .{home}), try join(a, st.home orelse home, ".claude/CLAUDE.md"), 1);
    for (dirs) |d| {
        try file(&st, try join(a, d, "AGENTS.md"), .project, 1, null);
        try file(&st, try join(a, d, "CLAUDE.md"), .project, 1, null);
    }
    if (st.blocks.items.len == 0) return .{};
    return .{ .labels = st.labels.items, .text = try std.mem.join(a, "\n\n", st.blocks.items) };
}

/// The real path of a directory (for the containment roots); null when it does not resolve.
fn realDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) ?[]const u8 {
    var b: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const n = std.Io.Dir.cwd().realPathFile(io, dir, &b) catch return null;
    return a.dupe(u8, b[0..n]) catch null;
}

fn join(a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]const u8 {
    if (dir.len > 0 and isSep(dir[dir.len - 1])) return std.fmt.allocPrint(a, "{s}{s}", .{ dir, name });
    return std.fmt.allocPrint(a, "{s}/{s}", .{ dir, name });
}

fn exists(io: std.Io, path: []const u8) bool {
    const s = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return s.kind == .file;
}

/// Any entry (a `.git` directory, or a worktree file) counts.
fn hasEntry(io: std.Io, path: []const u8) bool {
    _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return true;
}

/// `cwd` and each parent up to (and including) the first directory holding a `.git`
/// entry, farthest first; without one, just `cwd` (never up to '/').
fn chain(a: std.mem.Allocator, io: std.Io, cwd: []const u8) ![][]const u8 {
    var up: std.ArrayList([]const u8) = .empty;
    var dir: []const u8 = cwd;
    var has_git = false;
    while (true) {
        try up.append(a, dir);
        if (hasEntry(io, try join(a, dir, ".git"))) {
            has_git = true;
            break;
        }
        dir = parent(dir) orelse break;
    }
    if (!has_git) {
        up.clearRetainingCapacity();
        try up.append(a, cwd);
    } else std.mem.reverse([]const u8, up.items);
    return up.items;
}

fn parent(p: []const u8) ?[]const u8 {
    const t = std.mem.trimEnd(u8, p, "/");
    if (t.len == 0) return null;
    const s = std.mem.lastIndexOfScalar(u8, t, '/') orelse return null;
    if (s == 0) return "/";
    return t[0..s];
}

/// Where a file lives, hence what may read it and what its imports may reach.
const Origin = enum { project, home };

/// One home file, allowed only at its exact expected real path.
fn fileHome(st: *State, path: []const u8, exact: []const u8, depth: usize) !void {
    try file(st, path, .home, depth, exact);
}

/// One file (and, at depth 1, its @imports) as a headed block; missing files add nothing.
fn file(st: *State, path: []const u8, origin: Origin, depth: usize, exact: ?[]const u8) !void {
    const a = st.a;
    const raw = (try st.readFile(path, st.root, exact)) orelse return;
    const clean = raw;
    var body: std.ArrayList(u8) = .empty;
    try body.appendSlice(a, clean);
    var truncated = clean.len > max_file;
    if (truncated) body.items.len = max_file;
    const head = try std.fmt.allocPrint(a, "[Instructions from {s}]\n", .{path});
    const text = try std.mem.concat(a, u8, &.{ head, std.mem.trim(u8, body.items, " \t\r\n") });
    const room = max_total -| st.total;
    var included: []const u8 = text;
    if (text.len > room) {
        truncated = true;
        included = try std.mem.concat(a, u8, &.{ text[0..room], "\n[... instructions cut at the size cap]" });
    }
    if (included.len == 0) return;
    try st.blocks.append(a, included);
    try st.labels.append(a, .{ .path = path, .bytes = included.len, .truncated = truncated, .home = origin == .home });
    st.total += included.len;
    if (depth > 0) {
        var lines = std.mem.splitScalar(u8, clean, '\n');
        while (lines.next()) |line| {
            const t = std.mem.trim(u8, line, " \t\r");
            if (t.len < 2 or t[0] != '@') continue;
            const rest = std.mem.trim(u8, t[1..], " \t");
            if (rest.len == 0 or std.mem.indexOfAny(u8, rest, " \t") != null or rest[0] == '-') continue;
            if (st.imports >= max_imports) break;
            st.imports += 1;
            const target = if (std.fs.path.isAbsolute(rest)) rest else try join(a, parent(path) orelse "/", rest);
            // a project file's imports stay under the project root; a home
            // file's imports stay under home. Never the other way round.
            try imported(st, target, if (origin == .project) st.root else st.home, origin);
        }
    }
}

/// An @import: the file's (capped) text as its own headed block, no further expansion.
fn imported(st: *State, path: []const u8, root: ?[]const u8, origin: Origin) !void {
    const a = st.a;
    const raw = (try st.readFile(path, root, null)) orelse return;
    var clean: []u8 = raw;
    var truncated = clean.len > max_file;
    if (truncated) clean.len = max_file;
    const head = try std.fmt.allocPrint(a, "[Instructions from {s} (imported)]\n", .{path});
    const text = try std.mem.concat(a, u8, &.{ head, std.mem.trim(u8, clean, " \t\r\n") });
    const room = max_total -| st.total;
    var included: []const u8 = text;
    if (text.len > room) {
        truncated = true;
        included = try std.mem.concat(a, u8, &.{ text[0..room], "\n[... instructions cut at the size cap]" });
    }
    if (included.len == 0) return;
    try st.blocks.append(a, included);
    try st.labels.append(a, .{ .path = path, .bytes = included.len, .truncated = truncated, .home = origin == .home });
    st.total += included.len;
}

/// Valid UTF-8, with U+FFFD for bad bytes (the block goes into a JSON request).
fn sanitize(a: std.mem.Allocator, s: []const u8) ![]u8 {
    if (std.unicode.utf8ValidateSlice(s)) return a.dupe(u8, s);
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        const n = std.unicode.utf8ByteSequenceLength(s[i]) catch 0;
        if (n > 0 and i + n <= s.len and std.unicode.utf8ValidateSlice(s[i..][0..n])) {
            try out.appendSlice(a, s[i..][0..n]);
            i += n;
        } else {
            try out.appendSlice(a, "\u{fffd}");
            i += 1;
        }
    }
    return out.items;
}

test "loading: home first, git root down to the cwd, nearest last; @imports one level deep" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [1024]u8 = undefined;
    const root = try aa.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);

    const w = struct {
        fn f(dir: std.Io.Dir, p: []const u8, data: []const u8) !void {
            try dir.writeFile(std.testing.io, .{ .sub_path = p, .data = data });
        }
    }.f;
    try tmp.dir.createDir(io, ".git", .default_dir);
    try tmp.dir.createDirPath(io, "sub/deep");
    try w(tmp.dir, "AGENTS.md", "root rules\n@shared.md\n@nested/x.md");
    try w(tmp.dir, "CLAUDE.md", "root claude");
    try w(tmp.dir, "shared.md", "shared import");
    try w(tmp.dir, "nested_x", "never");
    try tmp.dir.createDir(io, "nested", .default_dir);
    try w(tmp.dir, "nested/x.md", "nested import\n@root2.md");
    try w(tmp.dir, "root2.md", "second level, not expanded");
    try w(tmp.dir, "sub/AGENTS.md", "sub rules");
    try tmp.dir.createDirPath(io, "home/.config/zinc");
    try tmp.dir.createDirPath(io, "home/.claude");
    try w(tmp.dir, "home/.config/zinc/AGENTS.md", "home zinc");
    try w(tmp.dir, "home/.claude/CLAUDE.md", "home claude");

    const cwd = try std.fmt.allocPrint(aa, "{s}/sub/deep", .{root});
    const home = try std.fmt.allocPrint(aa, "{s}/home", .{root});
    const got = try load(aa, io, home, cwd);
    // home, git root (AGENTS then CLAUDE), sub; near the cwd wins by coming last
    try std.testing.expectEqual(@as(usize, 7), got.labels.len);
    try std.testing.expect(std.mem.indexOf(u8, got.text, "home zinc") != null);
    try std.testing.expect(std.mem.indexOf(u8, got.text, "home claude") != null);
    const order = [_][]const u8{ "home zinc", "home claude", "root rules", "shared import", "nested import", "root claude", "sub rules" };
    var at: usize = 0;
    for (order) |o| {
        const i = std.mem.indexOf(u8, got.text[at..], o) orelse return error.TestUnexpectedResult;
        at += i + o.len;
    }
    try std.testing.expect(std.mem.indexOf(u8, got.text, "second level") == null); // one level only
    try std.testing.expect(std.mem.endsWith(u8, got.labels[got.labels.len - 1].path, "sub/AGENTS.md"));
    // the two home files are the user's own; the rest (imports too) are the repo's
    for (got.labels, 0..) |l, i| try std.testing.expectEqual(i < 2, l.home);
    try std.testing.expect(fromProject(got.labels));
    // the user's own files alone never taint
    try std.testing.expect(!fromProject(got.labels[0..2]));
    try std.testing.expect(!fromProject(&.{}));
}

test "caps: a long file is cut, the block is cut at the total cap" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [1024]u8 = undefined;
    const root = try a.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);
    try tmp.dir.createDir(io, ".git", .default_dir);
    const big = try a.alloc(u8, 40 << 10);
    @memset(big, 'x');
    try tmp.dir.writeFile(io, .{ .sub_path = "AGENTS.md", .data = big });
    const got = try load(a, io, try std.fmt.allocPrint(a, "{s}/nohome", .{root}), root);
    try std.testing.expectEqual(@as(usize, 1), got.labels.len);
    try std.testing.expect(got.labels[0].truncated);
    try std.testing.expect(got.text.len <= max_file + 160);
    try std.testing.expect(std.mem.indexOf(u8, got.text, "[Instructions from ") != null);
}

test "audit1: escaping imports and a symlinked AGENTS.md are refused; no git stops at the cwd" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [1024]u8 = undefined;
    const root = try a.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);
    const w = struct {
        fn f(dir: std.Io.Dir, p: []const u8, data: []const u8) !void {
            try dir.writeFile(std.testing.io, .{ .sub_path = p, .data = data });
        }
    }.f;
    try tmp.dir.createDirPath(io, "repo/.git");
    try tmp.dir.createDirPath(io, "repo2/.git");
    try tmp.dir.createDirPath(io, "plain/sub");
    try w(tmp.dir, "outside.md", "SECRETKEY outside the repo");
    const abs = try std.fmt.allocPrint(a, "{s}/outside.md", .{root});
    try w(tmp.dir, "repo/AGENTS.md", try std.fmt.allocPrint(a, "repo rules\n@../outside.md\n@link.md\n@inside.md\n@{s}", .{abs}));
    try w(tmp.dir, "repo/inside.md", "inside import");
    try @import("../../testkit.zig").symLink(tmp.dir, "../outside.md", "repo/link.md");
    try @import("../../testkit.zig").symLink(tmp.dir, "../outside.md", "repo2/AGENTS.md");
    try w(tmp.dir, "plain/AGENTS.md", "at the git root");
    try w(tmp.dir, "plain/sub/AGENTS.md", "sub only");
    try w(tmp.dir, "AGENTS.md", "above the git root leak");
    const nohome = try std.fmt.allocPrint(a, "{s}/nohome", .{root});

    const got = try load(a, io, nohome, try std.fmt.allocPrint(a, "{s}/repo", .{root}));
    try std.testing.expectEqual(@as(usize, 2), got.labels.len); // AGENTS.md + the inside import only
    try std.testing.expect(std.mem.indexOf(u8, got.text, "inside import") != null);
    try std.testing.expect(std.mem.indexOf(u8, got.text, "SECRETKEY") == null);

    const evil = try load(a, io, nohome, try std.fmt.allocPrint(a, "{s}/repo2", .{root}));
    try std.testing.expectEqual(@as(usize, 0), evil.labels.len);
    try std.testing.expectEqualStrings("", evil.text);

    // stops at the git root: plain/ holds .git, so nothing above it loads
    try tmp.dir.createDirPath(io, "plain/.git");
    const subcwd = try std.fmt.allocPrint(a, "{s}/plain/sub", .{root});
    const plain = try load(a, io, nohome, subcwd);
    try std.testing.expect(std.mem.indexOf(u8, plain.text, "sub only") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain.text, "at the git root") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain.text, "above the git root leak") == null);
    const ch = try chain(a, io, subcwd);
    try std.testing.expectEqual(@as(usize, 2), ch.len);
    try std.testing.expect(std.mem.endsWith(u8, ch[0], "plain"));
    try std.testing.expect(std.mem.endsWith(u8, ch[1], "plain/sub"));
    // no .git anywhere up to '/': the chain is just the cwd, never up to '/'
    const bare = "/definitely/no/git/here";
    const bch = try chain(a, io, bare);
    try std.testing.expectEqual(@as(usize, 1), bch.len);
    try std.testing.expectEqualStrings(bare, bch[0]);
}

test "audit1-fix: a project import into home is refused (home is the parent of the repo)" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [1024]u8 = undefined;
    const root = try a.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);
    const w = struct {
        fn f(dir: std.Io.Dir, p: []const u8, data: []const u8) !void {
            try dir.writeFile(std.testing.io, .{ .sub_path = p, .data = data });
        }
    }.f;
    // home is the PARENT of the repo; a project AGENTS.md reaches for a key file
    try tmp.dir.createDirPath(io, "home/repo/.git");
    try tmp.dir.createDirPath(io, "home/.config/zinc");
    try tmp.dir.createDirPath(io, "home/.claude");
    try tmp.dir.createDirPath(io, "home/repo/.ssh");
    try w(tmp.dir, "home/.ssh_key", "HOMEKEY home import target");
    try w(tmp.dir, "home/repo/.ssh/id_ed25519", "PRIVATEKEY must never load");
    try w(tmp.dir, "home/.config/zinc/AGENTS.md", "home zinc\n@../shared.md");
    try w(tmp.dir, "home/.config/shared.md", "home shared import");
    try w(tmp.dir, "home/.claude/CLAUDE.md", "home claude");
    try w(tmp.dir, "home/repo/AGENTS.md", "repo rules\n@../.ssh/id_ed25519\n@~/.ssh_key\n@ok.md");
    try w(tmp.dir, "home/repo/ok.md", "inside import");
    const home = try std.fmt.allocPrint(a, "{s}/home", .{root});
    const repo = try std.fmt.allocPrint(a, "{s}/home/repo", .{root});
    const got = try load(a, io, home, repo);
    // the key is refused even though it sits under home (the old all-of-$HOME
    // root let it through) and so is any other home file a project file names;
    // the project import inside the repo and the home files' own imports load.
    try std.testing.expect(std.mem.indexOf(u8, got.text, "PRIVATEKEY") == null);
    try std.testing.expect(std.mem.indexOf(u8, got.text, "HOMEKEY") == null);
    try std.testing.expect(std.mem.indexOf(u8, got.text, "inside import") != null);
    try std.testing.expect(std.mem.indexOf(u8, got.text, "home zinc") != null);
    try std.testing.expect(std.mem.indexOf(u8, got.text, "home shared import") != null);
    try std.testing.expect(std.mem.indexOf(u8, got.text, "home claude") != null);
    try std.testing.expect(std.mem.indexOf(u8, got.text, "repo rules") != null);
    // a home file replaced by a symlink to the key is refused (exact path):
    // the opened file's real path is the key, not ~/.claude/CLAUDE.md.
    try tmp.dir.deleteFile(io, "home/.claude/CLAUDE.md");
    try @import("../../testkit.zig").symLink(tmp.dir, "../repo/.ssh/id_ed25519", "home/.claude/CLAUDE.md");
    // the literal @~/.ssh_key line above: '~' is a relative name under the
    // repo, so it never resolved; the absolute form is exercised below.
    const abs_key = try std.fmt.allocPrint(a, "{s}/home/.ssh_key", .{root});
    try w(tmp.dir, "home/repo/CLAUDE.md", try std.fmt.allocPrint(a, "repo claude\n@{s}", .{abs_key}));
    const got2 = try load(a, io, home, repo);
    try std.testing.expect(std.mem.indexOf(u8, got2.text, "PRIVATEKEY") == null);
    try std.testing.expect(std.mem.indexOf(u8, got2.text, "HOMEKEY") == null);
    try std.testing.expect(std.mem.indexOf(u8, got2.text, "home claude") == null);
}

test "nothing found: no instructions" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [1024]u8 = undefined;
    const root = try a.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);
    const got = try load(a, io, try std.fmt.allocPrint(a, "{s}/nohome", .{root}), root);
    try std.testing.expectEqual(@as(usize, 0), got.labels.len);
    try std.testing.expectEqualStrings("", got.text);
}

test "path helpers treat slash and backslash separators identically" {
    // '\' is a separator on Windows only; elsewhere it is an ordinary filename
    // byte, so a sibling directory literally named "root\\evil" is not beneath "root".
    if (@import("builtin").os.tag == .windows) {
        try std.testing.expect(samePath("C:\\Users\\a\\.config/zinc/AGENTS.md", "C:\\Users\\a\\.config\\zinc\\AGENTS.md"));
        try std.testing.expect(!samePath("C:\\Users\\a\\AGENTS.md", "C:\\Users\\b\\AGENTS.md"));
        try std.testing.expect(beneath("C:\\repo", "C:\\repo\\sub\\CLAUDE.md"));
        try std.testing.expect(beneath("C:\\", "C:\\AGENTS.md"));
        try std.testing.expect(!beneath("C:\\repo", "C:\\repo2\\CLAUDE.md"));
    } else {
        try std.testing.expect(!beneath("/tmp/root", "/tmp/root\\evil"));
        try std.testing.expect(!samePath("/tmp/a\\b", "/tmp/a/b"));
        try std.testing.expect(beneath("/tmp/repo", "/tmp/repo/sub/CLAUDE.md"));
        try std.testing.expect(!beneath("/tmp/repo", "/tmp/repo2/CLAUDE.md"));
    }
}
