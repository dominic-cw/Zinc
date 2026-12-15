//! The built-in tools (docs/29) and the wrappers for run_code and MCP servers.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const tool = @import("tool.zig");
const extract = @import("extract.zig");
const bm25 = @import("bm25.zig");
const files = @import("files.zig");
const webtools = @import("webtools.zig");
pub const sandbox = @import("sandbox.zig");
pub const warm = @import("warm.zig");
pub const mcp = @import("mcp.zig");
const Tool = tool.Tool;
const Ctx = tool.Ctx;
const Obj = std.json.ObjectMap;

/// web_search, fetch_url, read_file, search_files, run_code.
pub fn addAll(reg: *tool.Registry) !void {
    try reg.add(.{ .name = "web_search", .description = webtools.search_description, .schema = webtools.search_schema, .verb = "Searching", .subject = "query", .untrusted = true, .free = true, .call = webtools.webSearch });
    try reg.add(.{ .name = "fetch_url", .description = webtools.fetch_description, .schema = webtools.fetch_schema, .verb = "Reading", .subject = "url", .untrusted = true, .free = true, .call = webtools.fetchUrl });
    try reg.add(.{ .name = "read_file", .description = "Read an attached or workspace file by name, by lines.", .schema =
        \\{"type":"object","properties":{"name":{"type":"string"},"offset":{"type":"integer","minimum":1},"limit":{"type":"integer","minimum":1},"description":{"type":"string","description":"what this call does, 3-8 words, past tense"}},"required":["name"]}
    , .verb = "Reading", .subject = "name", .untrusted = true, .call = readFile });
    try reg.add(.{ .name = "search_files", .description = "Search the attached documents that were too large to show whole.", .schema =
        \\{"type":"object","properties":{"query":{"type":"string"},"description":{"type":"string","description":"what this call does, 3-8 words, past tense"}},"required":["query"]}
    , .verb = "Searching files for", .subject = "query", .untrusted = true, .call = searchFiles });
    try reg.add(.{ .name = "run_code", .description = "Run Python or bash in a sandbox: no network, the conversation's workspace as the current directory. Returns stdout, stderr, the exit code and new files.", .schema =
        \\{"type":"object","properties":{"language":{"type":"string","enum":["python","bash"]},"code":{"type":"string"},"description":{"type":"string","description":"what this call does, 3-8 words, past tense"}},"required":["language","code"]}
    , .verb = "Running code", .serial = true, .call = runCode });
}

fn need(args: Obj, key: []const u8) ![]const u8 {
    const v = tool.str(args, key) orelse return error.MissingArgument;
    if (std.mem.trim(u8, v, " \t\r\n").len == 0) return error.MissingArgument;
    return std.mem.trim(u8, v, " \t\r\n");
}

/// Attached text for `f`: the edited workspace copy when it differs from the upload,
/// else the stored extraction (keeps the cached PDF/DOCX text).
fn attachedText(c: *Ctx, store: *files.Store, f: files.Info) ![]const u8 {
    // unedited (identity matches the attach-time signature): the stored extraction,
    // with no reread of the upload; edited: extract from the workspace copy.
    if (store.isUnedited(c.arena, c.conversation, f.id, f.name)) return store.text(c.arena, f.id);
    const raw = store.readWorkspace(c.arena, c.conversation, f.name, 64 << 20) catch return store.text(c.arena, f.id);
    if (store.recordedSig(c.arena, c.conversation, f.id) == null) {
        // pre-signature attachment: fall back to the content comparison
        const orig = try store.read(c.arena, f.id);
        if (std.mem.eql(u8, raw, orig)) return store.text(c.arena, f.id);
    }
    return extract.text(c.arena, c.env.io, f.name, raw, null);
}

/// An attached document's text by name (edited copy wins), else the workspace file.
fn fileText(c: *Ctx, store: *files.Store, name: []const u8) ![]const u8 {
    for (try store.attached(c.arena, c.conversation)) |f| if (std.mem.eql(u8, f.name, name)) return attachedText(c, store, f);
    const raw = try store.readWorkspace(c.arena, c.conversation, name, 64 << 20);
    return extract.text(c.arena, c.env.io, name, raw, null);
}

fn readFile(_: *const Tool, c: *Ctx, args: Obj) anyerror!tool.Result {
    const a = c.arena;
    const store = c.env.store orelse return error.NoFileStore;
    const name = try need(args, "name");
    const text = try fileText(c, store, name);
    const total = std.mem.count(u8, text, "\n") + 1;
    const first: usize = @intCast(@max(1, tool.int(args, "offset") orelse 1));
    const limit: usize = @intCast(@max(1, tool.int(args, "limit") orelse 400));
    var it = std.mem.splitScalar(u8, text, '\n');
    var out: std.ArrayList(u8) = .empty;
    var line: usize = 1;
    while (it.next()) |l| : (line += 1) {
        if (line < first) continue;
        if (line >= first + limit) break;
        try out.appendSlice(a, l);
        try out.append(a, '\n');
    }
    const last = @min(total, first + limit - 1);
    return .{ .text = try std.fmt.allocPrint(a, "{s} lines {d}-{d} of {d}:\n{s}", .{ name, first, last, total, out.items }), .summary = try std.fmt.allocPrint(a, "Read {s}", .{name}) };
}

fn searchFiles(_: *const Tool, c: *Ctx, args: Obj) anyerror!tool.Result {
    const a = c.arena;
    const store = c.env.store orelse return error.NoFileStore;
    const q = try need(args, "query");
    var list: std.ArrayList(bm25.Chunk) = .empty;
    for (try store.attached(a, c.conversation)) |f| try bm25.chunks(a, f.name, try attachedText(c, store, f), 1500, &list);
    const top = try bm25.search(a, list.items, q, 5);
    if (top.len == 0) return .{ .text = "No passages match.", .summary = "No matches" };
    var out: std.ArrayList(u8) = .empty;
    for (top) |h| try out.print(a, "[{s}, from line {d}]\n{s}\n\n", .{ h.doc, h.line, h.text });
    return .{ .text = out.items, .summary = try std.fmt.allocPrint(a, "{d} passages", .{top.len}) };
}

fn runCode(_: *const Tool, c: *Ctx, args: Obj) anyerror!tool.Result {
    const a = c.arena;
    const store = c.env.store orelse return error.NoFileStore;
    const io = c.env.io orelse return error.NoIo;
    const lang = std.meta.stringToEnum(sandbox.Language, try need(args, "language")) orelse return error.BadLanguage;
    // no conversation (a plain API call): a throwaway workspace, never another's
    const temp = c.conversation.len == 0;
    const work = if (temp) try tempDir(a, io) else try store.workspace(a, c.conversation);
    defer if (temp) std.Io.Dir.cwd().deleteTree(io, work) catch {};
    // temp runs (no conversation) and API turns (harness_warm false) skip the warm
    // pool: a shell bound to a temp dir deleted after the call would be useless,
    // and /v1 turns stay faithful to the client (one-shot runs, no shared state).
    // Both paths stream stdout live through c.emit, under the same cap the
    // result text gets (emitted bytes must prefix the final text).
    const use_warm = !temp and c.harness_warm and c.env.warm != null;
    const header = "stdout:\n";
    // a tail is kept back for the end of a long stdout, stderr and the exit line
    const emit_cap = c.env.max_result -| header.len -| runTail(c.env.max_result);
    c.send(header);
    var r = (if (use_warm) blk: {
        break :blk c.env.warm.?.runEmit(a, c.conversation, work, lang, try need(args, "code"), .{}, c.emit, emit_cap);
    } else sandbox.run(a, io, .{ .workspace = work, .language = lang, .code = try need(args, "code"), .emit = tool.capEmit(a, c.emit, emit_cap) })) catch |e| switch (e) {
        error.BwrapMissing => return .{ .ok = false, .text = sandbox.missing_hint, .summary = "No sandbox" },
        else => return e,
    };
    if (temp) r.files = r.files[0..0];
    const out = try a.alloc(tool.FileOut, r.files.len);
    for (r.files, out) |f, *o| o.* = .{ .name = f.name, .url = try std.fmt.allocPrint(a, "/zinc/files/w/{s}/{s}", .{ c.conversation, f.name }) };
    var end: std.Io.Writer.Allocating = .init(a);
    try end.writer.print("\nexit code {d}", .{r.exit_code});
    if (r.timed_out) try end.writer.writeAll(" (time limit)");
    if (r.killed_oom) try end.writer.writeAll(" (likely out of memory)");
    if (r.truncated) try end.writer.writeAll("\n[output cut]");
    if (r.quota_full) try end.writer.writeAll("\n[the workspace is at its 1 GiB quota: runs cannot write until files are deleted]");
    if (r.files.len > 0) try end.writer.writeAll("\nnew or changed workspace files (shown to the user):");
    for (r.files) |f| try end.writer.print(" {s}", .{f.name});
    const text = try runText(a, r.stdout, r.stderr, end.written(), c.env.max_result);
    return .{ .ok = r.exit_code == 0, .text = text, .summary = try std.fmt.allocPrint(a, "Exit {d} in {d} ms", .{ r.exit_code, r.ms }), .files = out };
}

/// What run_code keeps back from the streamed stdout for the result's end.
fn runTail(max: usize) usize {
    return @min(6144, max / 4);
}

/// run_code's result within `max`: stdout first (it streamed in as the command ran; the
/// streamed bytes are this text's prefix), then, when stdout was longer, its last lines,
/// then stderr (its end when cut), then `end` (exit code, notes, files). A failing run's
/// summary, its stderr and its exit code stay in view whatever stdout's length.
pub fn runText(a: std.mem.Allocator, stdout: []const u8, stderr: []const u8, end: []const u8, max: usize) ![]const u8 {
    const head = "stdout:\n";
    var w: std.Io.Writer.Allocating = .init(a);
    try w.writer.writeAll(head);
    const shown = tool.capBytes(stdout, max -| head.len -| runTail(max));
    try w.writer.writeAll(stdout[0..shown]);
    if (shown < stdout.len) {
        const last = lastLines(stdout[shown..], @min(2048, runTail(max) / 2));
        try w.writer.print("\n[... stdout cut: {d} of {d} bytes; its last lines:]\n{s}", .{ shown, stdout.len, last });
    }
    try w.writer.writeAll("\nstderr:\n");
    // stderr gets the room left (its end, when cut)
    const room = max -| w.written().len -| end.len;
    if (stderr.len <= room) {
        try w.writer.writeAll(stderr);
    } else {
        const mark = "[...]\n";
        try w.writer.writeAll(mark);
        try w.writer.writeAll(lastLines(stderr, room -| mark.len));
    }
    try w.writer.writeAll(end);
    return tool.clip(a, w.written(), max); // only a long file list can still overflow
}

/// At most `n` bytes from `s`'s end; when cut, from a line start near the cut (else a
/// UTF-8 boundary).
fn lastLines(s: []const u8, n: usize) []const u8 {
    if (s.len <= n) return s;
    var at = s.len - n;
    while (at < s.len and (s[at] & 0xC0) == 0x80) at += 1;
    const near = s[at..@min(s.len, at + @min(n / 4, 512))];
    if (std.mem.indexOfScalar(u8, near, '\n')) |nl| at += nl + 1;
    return s[at..];
}

fn tempDir(a: std.mem.Allocator, io: std.Io) ![]const u8 {
    var rnd: [8]u8 = undefined;
    io.random(&rnd);
    const p = try std.fmt.allocPrint(a, "{s}/zinc-ws-{x}", .{ std.mem.span(libc.getenv("TMPDIR") orelse "/tmp"), rnd });
    try std.Io.Dir.cwd().createDir(io, p, if (@import("builtin").os.tag == .windows) .default_dir else .fromMode(0o700));
    return p;
}

/// Register the manager's tools, already named mcp__<server>__<tool> (manual mode asks). Names and schemas live in `arena`.
/// When it defers any tool (a catalog over the lazy threshold, per server
/// exposure) it also registers the fixed `tool_search` tool, so the model
/// always has a way to load a stub's full schema; small catalogs register
/// direct, as before, with no search tool. This resolves the catalog, so
/// it starts every enabled server (see `Manager.init` on lazy start).
pub fn addMcp(reg: *tool.Registry, arena: std.mem.Allocator, m: *mcp.Manager) !void {
    const defs = try m.listTools();
    const defer_all = mcp.manager.shouldDefer(defs);
    var any_deferred = false;
    for (defs) |d| {
        const def = m.exposureOf(d.name) == .deferred and defer_all;
        any_deferred = any_deferred or def;
        const full = if (d.schema_json.len > 2) d.schema_json else "{\"type\":\"object\"}";
        try reg.add(.{ .name = try arena.dupe(u8, d.name), .description = try arena.dupe(u8, if (def) try mcp.manager.oneLine(arena, d.description) else d.description), .schema = try arena.dupe(u8, if (def) tool.stub_schema else full), .full_schema = try arena.dupe(u8, full), .verb = "Calling", .untrusted = true, .serial = true, .deferred = def, .ctx = m, .call = mcpCall });
    }
    if (any_deferred) try addToolSearch(reg, arena, m);
}

fn mcpCall(t: *const Tool, c: *Ctx, args: Obj) anyerror!tool.Result {
    const m: *mcp.Manager = @ptrCast(@alignCast(t.ctx.?));
    const r = try m.call(t.name, try std.json.Stringify.valueAlloc(c.arena, std.json.Value{ .object = args }, .{}));
    defer r.deinit(m.a);
    return .{ .ok = !r.is_error, .text = try capText(c, r.text), .summary = if (r.is_error) "Error" else "Done" };
}

/// Cap an MCP result at the environment's limit, keeping the full text in the
/// conversation workspace (readable back with `read_file`) when it was cut.
fn capText(c: *Ctx, full: []const u8) ![]const u8 {
    const max = c.env.max_result;
    if (full.len <= max) return c.arena.dupe(u8, full);
    const name = "mcp-output.txt";
    if (c.env.store) |store| store.writeWorkspace(c.arena, c.conversation, name, full) catch {};
    const note = try std.fmt.allocPrint(c.arena, "\n[... truncated: {d} of {d} bytes shown; full output saved to {s} - read it with read_file]\n", .{ max, full.len, name });
    const budget = max -| note.len;
    const head_n = budget * 3 / 4;
    var h = head_n;
    while (h > 0 and (full[h] & 0xC0) == 0x80) h -= 1;
    const tail_n = budget - h;
    var t0 = full.len - tail_n;
    while (t0 < full.len and (full[t0] & 0xC0) == 0x80) t0 += 1;
    if (t0 < h) t0 = h; // a tiny cap: head already covers the tail window
    return std.fmt.allocPrint(c.arena, "{s}{s}{s}", .{ full[0..h], note, full[t0..] });
}

/// Ports of `capText` for tests (mcp_lazy_test.zig): same path the call takes.
pub fn capTextForTest(c: *Ctx, full: []const u8) ![]const u8 {
    return capText(c, full);
}

/// `tool_search {query, limit}`: load deferred tools. Fixed name, description
/// and schema, so the head's bytes never change as servers connect.
/// `addMcp` calls this when it deferred anything; kept public for tests.
pub fn addToolSearch(reg: *tool.Registry, arena: std.mem.Allocator, m: *mcp.Manager) !void {
    try reg.add(.{ .name = mcp.manager.search_tool, .description = mcp.manager.search_description, .schema = mcp.manager.search_schema, .verb = "Searching tools for", .subject = "query", .ctx = m, .call = toolSearch });
    _ = arena;
}

fn toolSearch(t: *const Tool, c: *Ctx, args: Obj) anyerror!tool.Result {
    const m: *mcp.Manager = @ptrCast(@alignCast(t.ctx.?));
    const q = need(args, "query") catch return .{ .ok = false, .text = "error: tool_search needs a query", .summary = "No query" };
    const lim64 = tool.int(args, "limit") orelse 5;
    const lim: usize = @intCast(@max(1, @min(lim64, 8)));
    const hits = try m.search(q, lim);
    defer m.a.free(hits);
    if (c.reg) |r| {
        const rg: *tool.Registry = @constCast(r);
        for (hits) |h| _ = rg.markLoadedInto(c.arena, h.name) catch {};
    }
    var w: std.Io.Writer.Allocating = .init(c.arena);
    try w.writer.print("Loaded {d} tool(s). You may now call them:\n", .{hits.len});
    for (hits) |h| try w.writer.print("\n{s} - {s}\n{s}", .{ h.name, h.description, h.schema_json });
    if (hits.len == 0) {
        try w.writer.writeAll("No matching tools found. Try a broader query.");
        const loaded = m.loadedNames(c.arena) catch &.{};
        if (loaded.len > 0) {
            try w.writer.writeAll(" Tools already loaded:");
            for (loaded) |n| try w.writer.print(" {s}", .{n});
        }
        try w.writer.writeAll("\n");
    }
    return .{ .text = w.written(), .summary = try std.fmt.allocPrint(c.arena, "{d} tool(s) loaded", .{hits.len}) };
}

test {
    _ = @import("builtins_test.zig");
}
