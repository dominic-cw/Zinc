//! diagnose tests: fake runners (no real toolchains), plus real-tool smoke tests that
//! skip when the tool is missing.
const std = @import("std");
const diagnose = @import("diagnose.zig");
const testing = std.testing;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn envRestore(name: [*:0]const u8, saved: ?[*:0]const u8) void {
    if (saved) |v| _ = setenv(name, v, 1) else _ = unsetenv(name);
}

test "plan: C checker runs inside bwrap with only /usr and the workspace visible" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: plans assume bwrap and POSIX tool paths
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "a.c", "int main(){}\n");
    var fake = Fake{ .outputs = &.{out(ar, "", "", 0)} };
    // fake runner = assumed bwrap; cc resolves on the real PATH to /usr/bin/cc
    const p = diagnose.plan(ar, testing.io, "a.c", t.dir, .{ .runner = fake.runner() }).?;
    try testing.expectEqual(bwrap_path_count(p.steps[0].argv), @as(usize, 1));
    var joined: std.ArrayList(u8) = .empty;
    for (p.steps[0].argv) |s| {
        try joined.appendSlice(ar, s);
        try joined.append(ar, ' ');
    }
    try testing.expect(std.mem.indexOf(u8, joined.items, "bwrap --unshare-all") != null);
    try testing.expect(std.mem.indexOf(u8, joined.items, "--ro-bind /usr /usr") != null);
    try testing.expect(std.mem.indexOf(u8, joined.items, "--remount-ro /") != null);
    try testing.expect(std.mem.indexOf(u8, joined.items, "--remount-ro /usr") == null); // /usr itself stays ro-bind
    try testing.expect(std.mem.indexOf(u8, joined.items, "-fsyntax-only") != null);
    try testing.expect(std.mem.indexOf(u8, joined.items, t.dir) != null); // workspace bound at its real path
    // the checked file arg is the absolute path inside the sandbox
    try testing.expect(std.fs.path.isAbsolute(p.steps[0].argv[p.steps[0].argv.len - 1]));
    try testing.expect(std.mem.endsWith(u8, p.steps[0].argv[p.steps[0].argv.len - 1], "/a.c"));
}

fn bwrap_path_count(argv: []const []const u8) usize {
    var n: usize = 0;
    for (argv) |s| {
        if (std.mem.eql(u8, s, "bwrap")) n += 1;
    }
    return n;
}

const Fake = struct {
    outputs: []const diagnose.RunOutput,
    calls: usize = 0,
    last_argv: ?[]const []const u8 = null,
    last_cwd: ?[]const u8 = null,
    last_timeout: u32 = 0,
    r: diagnose.Runner = undefined,

    fn run(ctx: ?*anyopaque, a: std.mem.Allocator, _: std.Io, argv: []const []const u8, cwd: ?[]const u8, timeout_ms: u32) anyerror!diagnose.RunOutput {
        const f: *Fake = @ptrCast(@alignCast(ctx.?));
        const idx = @min(f.calls, f.outputs.len - 1);
        f.calls += 1;
        f.last_argv = a.dupe([]const u8, argv) catch argv;
        f.last_cwd = cwd;
        f.last_timeout = timeout_ms;
        const o = f.outputs[idx];
        return .{
            .stdout = a.dupe(u8, o.stdout) catch unreachable,
            .stderr = a.dupe(u8, o.stderr) catch unreachable,
            .code = o.code,
            .timed_out = o.timed_out,
            .truncated = o.truncated,
        };
    }
    fn runner(f: *Fake) *const diagnose.Runner {
        f.r = .{ .ctx = f, .is_real = false, .run = Fake.run };
        return &f.r;
    }
};

fn out(_: std.mem.Allocator, stdout: []const u8, stderr: []const u8, code: i32) diagnose.RunOutput {
    return .{ .stdout = @constCast(stdout), .stderr = @constCast(stderr), .code = code };
}

const Tmp = struct {
    tmp: std.testing.TmpDir,
    dir: []const u8,
    fn init(a: std.mem.Allocator) !Tmp {
        const tmp = std.testing.tmpDir(.{});
        const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ std.testing.TmpDir.parent_dir_path, tmp.sub_path });
        return .{ .tmp = tmp, .dir = dir };
    }
    fn write(t: *Tmp, a: std.mem.Allocator, name: []const u8, data: []const u8) ![]const u8 {
        const p = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.dir, name });
        if (std.fs.path.dirname(name)) |d| if (d.len > 0) {
            var it = std.mem.splitScalar(u8, d, '/');
            var cur = try a.dupe(u8, t.dir);
            while (it.next()) |part| {
                cur = try std.fs.path.join(a, &.{ cur, part });
                std.Io.Dir.cwd().createDir(std.testing.io, cur, if (@import("builtin").os.tag == .windows) .default_dir else .fromMode(0o755)) catch {};
            }
        };
        try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = p, .data = data });
        return p;
    }
    fn deinit(t: *Tmp) void {
        t.tmp.cleanup();
    }
};

test "kindOf maps extensions" {
    try testing.expectEqual(.zig, diagnose.kindOf("a.zig"));
    try testing.expectEqual(.python, diagnose.kindOf("a.PY"));
    try testing.expectEqual(.js, diagnose.kindOf("a.mjs"));
    try testing.expectEqual(.ts, diagnose.kindOf("a.tsx"));
    try testing.expectEqual(.rust, diagnose.kindOf("a.rs"));
    try testing.expectEqual(.go, diagnose.kindOf("a.go"));
    try testing.expectEqual(.cc, diagnose.kindOf("a.h"));
    try testing.expectEqual(.cpp, diagnose.kindOf("a.hpp"));
    try testing.expectEqual(.json, diagnose.kindOf("a.json"));
    try testing.expectEqual(.yaml, diagnose.kindOf("a.yml"));
    try testing.expectEqual(.toml, diagnose.kindOf("a.toml"));
    try testing.expectEqual(.other, diagnose.kindOf("a.txt"));
    try testing.expectEqual(.other, diagnose.kindOf("Makefile"));
}

test "plan: zig uses ast-check, python adds ruff, others map to their tools" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: plans assume bwrap and POSIX tool paths
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "a.zig", "const x=1;\n");
    _ = try t.write(ar, "a.py", "x=1\n");
    _ = try t.write(ar, "a.js", "x=1\n");
    _ = try t.write(ar, "a.go", "package p\n");
    _ = try t.write(ar, "a.c", "int main(){}\n");
    _ = try t.write(ar, "a.cpp", "int main(){}\n");
    _ = try t.write(ar, "a.txt", "hi\n");
    var fake = Fake{ .outputs = &.{out(ar, "", "", 0)} };
    const opts: diagnose.Options = .{ .runner = fake.runner() };

    const pz = diagnose.plan(ar, testing.io, "a.zig", t.dir, opts).?;
    try testing.expectEqualStrings("ast-check", pz.steps[0].argv[1]);

    const pp = diagnose.plan(ar, testing.io, "a.py", t.dir, opts).?;
    try testing.expectEqual(@as(usize, 2), pp.steps.len);
    try testing.expect(std.mem.indexOf(u8, pp.steps[1].argv[3], "E9,F") != null);
    // isolated python: -I -S -B, cwd=/, absolute file path as argv[last]
    try testing.expectEqualStrings("-I", pp.steps[0].argv[1]);
    try testing.expectEqualStrings("-S", pp.steps[0].argv[2]);
    try testing.expectEqualStrings("-B", pp.steps[0].argv[3]);
    try testing.expectEqualStrings("/", pp.steps[0].cwd.?);
    try testing.expect(std.fs.path.isAbsolute(pp.steps[0].argv[pp.steps[0].argv.len - 1]));
    try testing.expectEqualStrings("/", pp.steps[1].cwd.?);
    try testing.expect(std.mem.indexOf(u8, pp.steps[1].argv[4], "--no-cache") != null);

    const pj = diagnose.plan(ar, testing.io, "a.js", t.dir, opts).?;
    try testing.expectEqualStrings("--check", pj.steps[0].argv[1]);

    // go vet is exec-capable (vet passes, go tooling): gated behind allow_exec
    try testing.expect(diagnose.plan(ar, testing.io, "a.go", t.dir, opts) == null);
    const pg = diagnose.plan(ar, testing.io, "a.go", t.dir, .{ .runner = fake.runner(), .allow_exec = true }).?;
    try testing.expectEqualStrings("vet", pg.steps[0].argv[1]);
    try testing.expect(pg.steps[0].slow);
    try testing.expectEqual(@as(u32, 20_000), pg.steps[0].timeout_ms);

    const pc = diagnose.plan(ar, testing.io, "a.c", t.dir, opts).?;
    // inside bwrap: argv[0]=bwrap, `-fsyntax-only` appears somewhere in argv
    {
        var found_cc = false;
        for (pc.steps[0].argv) |s| if (std.mem.indexOf(u8, s, "syntax-only") != null) {
            found_cc = true;
        };
        try testing.expect(found_cc);
    }

    try testing.expect(diagnose.plan(ar, testing.io, "a.txt", t.dir, opts) == null);
    try testing.expect(diagnose.plan(ar, testing.io, "a.json", t.dir, opts) == null);
}

test "plan: rust needs allow_exec and a Cargo.toml; ts needs a tsconfig" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: plans assume bwrap and POSIX tool paths
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "src/lib.rs", "fn main(){}\n");
    _ = try t.write(ar, "Cargo.toml", "[package]\nname=\"x\"\n");
    _ = try t.write(ar, "web/main.ts", "const x=1;\n");
    var fake = Fake{ .outputs = &.{out(ar, "", "", 0)} };

    const no_slow: diagnose.Options = .{ .runner = fake.runner() };
    try testing.expect(diagnose.plan(ar, testing.io, "src/lib.rs", t.dir, no_slow) == null);

    const slow: diagnose.Options = .{ .runner = fake.runner(), .allow_exec = true };
    const pr = diagnose.plan(ar, testing.io, "src/lib.rs", t.dir, slow).?;
    try testing.expectEqualStrings("check", pr.steps[0].argv[1]);
    try testing.expectEqual(@as(u32, 20_000), pr.steps[0].timeout_ms);
    try testing.expect(pr.steps[0].slow);

    // no tsconfig yet
    try testing.expect(diagnose.plan(ar, testing.io, "web/main.ts", t.dir, slow) == null);
    _ = try t.write(ar, "web/tsconfig.json", "{}\n");
    const pt = diagnose.plan(ar, testing.io, "web/main.ts", t.dir, slow).?;
    try testing.expectEqualStrings("--noEmit", pt.steps[0].argv[1]);
    try testing.expectEqual(@as(u32, 20_000), pt.steps[0].timeout_ms);
}

test "plan: exec-capable checkers (tsc/go/cargo) need allow_exec" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: plans assume bwrap and POSIX tool paths
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "web/main.ts", "const x=1;\n");
    _ = try t.write(ar, "web/tsconfig.json", "{}\n");
    _ = try t.write(ar, "a.go", "package p\n");
    _ = try t.write(ar, "src/lib.rs", "fn main(){}\n");
    _ = try t.write(ar, "Cargo.toml", "[package]\nname=\"x\"\n");
    var fake = Fake{ .outputs = &.{out(ar, "", "", 0)} };
    const no_slow: diagnose.Options = .{ .runner = fake.runner() };
    try testing.expect(diagnose.plan(ar, testing.io, "web/main.ts", t.dir, no_slow) == null);
    try testing.expect(diagnose.plan(ar, testing.io, "a.go", t.dir, no_slow) == null);
    try testing.expect(diagnose.plan(ar, testing.io, "src/lib.rs", t.dir, no_slow) == null);
    const slow: diagnose.Options = .{ .runner = fake.runner(), .allow_exec = true };
    try testing.expect(diagnose.plan(ar, testing.io, "web/main.ts", t.dir, slow) != null);
    try testing.expect(diagnose.plan(ar, testing.io, "a.go", t.dir, slow) != null);
    try testing.expect(diagnose.plan(ar, testing.io, "src/lib.rs", t.dir, slow) != null);
}

test "check: exec-capable checker does not run without allow_exec" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "a.go", "package p\n");
    var fake = Fake{ .outputs = &.{out(ar, "", "a.go:1:2: boom\n", 1)} };
    try testing.expectEqualStrings("", try diagnose.check(ar, testing.io, "a.go", t.dir, .{ .runner = fake.runner() }));
    try testing.expectEqual(@as(usize, 0), fake.calls);
}

test "hook: a second copy of a pre-existing error is still new (multiset diff)" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "a.zig", "const x = ;\n");
    const before = "a.zig:1:11: error: expected expression, found ';'\nconst x = ;\n          ^\n";
    // after: the same error twice (line-shifted) — one copy is old, one is new
    const after = "a.zig:5:11: error: expected expression, found ';'\nconst x = ;\n          ^\na.zig:9:11: error: expected expression, found ';'\nconst x = ;\n          ^\n";
    var fake = Fake{ .outputs = &.{ out(ar, "", before, 1), out(ar, "", after, 1) } };
    const opts: diagnose.Options = .{ .runner = fake.runner() };
    var hook: diagnose.Hook = .{};
    hook.snapshot(ar, testing.io, "a.zig", t.dir, opts);
    const text = try hook.finish(ar, testing.io, "a.zig", t.dir, opts);
    try testing.expect(std.mem.startsWith(u8, text, "[diagnostics after edit: 1 new error"));
}

test "parseRecords: python junk <string> frame is dropped, error counted once" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    const tb = "Traceback (most recent call last):\n  File \"<string>\", line 4, in <module>\n    compile(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1], 'exec')\n  File \"a.py\", line 1\n    x = (\n        ^\nSyntaxError: '(' was never closed\n";
    const recs = try diagnose.parseRecords(ar, .python, "", tb, 1, "a.py", ".", .{});
    try testing.expectEqual(@as(usize, 1), recs.len);
    for (recs[0].lines) |l| try testing.expect(std.mem.indexOf(u8, l, "<string>") == null);
    try testing.expect(std.mem.indexOf(u8, recs[0].lines[0], "File") != null);
}

test "check: a zig error is reported capped, clean output is empty" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "a.zig", "const x = ;\n");

    const bad = "a.zig:1:11: error: expected expression, found ';'\nconst x = ;\n          ^\n";
    var fake = Fake{ .outputs = &.{out(ar, "", bad, 1)} };
    const text = try diagnose.check(ar, testing.io, "a.zig", t.dir, .{ .runner = fake.runner() });
    try testing.expect(std.mem.indexOf(u8, text, "expected expression") != null);
    try testing.expect(std.mem.startsWith(u8, text, "[diagnostics after edit: 1 new error in a.zig]"));

    var clean = Fake{ .outputs = &.{out(ar, "", "", 0)} };
    const text2 = try diagnose.check(ar, testing.io, "a.zig", t.dir, .{ .runner = clean.runner() });
    try testing.expectEqualStrings("", text2);
}

test "hook: only errors new since the snapshot are shown (line shifts ignored)" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "a.zig", "const x = ;\n");

    // before: the same error on line 1; after: it shifted to line 5, plus a new one
    const before = "a.zig:1:11: error: expected expression, found ';'\nconst x = ;\n          ^\n";
    const after = "a.zig:5:11: error: expected expression, found ';'\nconst x = ;\n          ^\na.zig:9:3: error: unknown identifier 'y'\ny\n  ^\n";
    var fake = Fake{ .outputs = &.{ out(ar, "", before, 1), out(ar, "", after, 1) } };
    const opts: diagnose.Options = .{ .runner = fake.runner() };
    var hook: diagnose.Hook = .{};
    hook.snapshot(ar, testing.io, "a.zig", t.dir, opts);
    const text = try hook.finish(ar, testing.io, "a.zig", t.dir, opts);
    try testing.expect(std.mem.indexOf(u8, text, "unknown identifier") != null);
    try testing.expect(std.mem.indexOf(u8, text, "expected expression") == null);
    try testing.expect(std.mem.startsWith(u8, text, "[diagnostics after edit: 1 new error"));
}

test "check: gcc warnings are dropped by default, shown on request" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: plans assume bwrap and POSIX tool paths
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "a.c", "int main(){}\n");
    const gcc_out = "a.c:3:5: warning: unused variable 'q' [-Wunused-variable]\na.c:4:2: error: 'x' undeclared\n";
    var fake = Fake{ .outputs = &.{out(ar, "", gcc_out, 1)} };
    const text = try diagnose.check(ar, testing.io, "a.c", t.dir, .{ .runner = fake.runner() });
    try testing.expect(std.mem.indexOf(u8, text, "undeclared") != null);
    try testing.expect(std.mem.indexOf(u8, text, "unused variable") == null);

    var fake2 = Fake{ .outputs = &.{out(ar, "", gcc_out, 1)} };
    const text2 = try diagnose.check(ar, testing.io, "a.c", t.dir, .{ .runner = fake2.runner(), .include_warnings = true });
    try testing.expect(std.mem.indexOf(u8, text2, "unused variable") != null);
}

test "check: capped at max_lines with a cut note" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "a.go", "package p\n");
    var buf: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < 30) : (i += 1) try buf.print(ar, "a.go:{d}:2: undefined: x{d}\n", .{ i + 1, i });
    var fake = Fake{ .outputs = &.{out(ar, "", buf.items, 1)} };
    const text = try diagnose.check(ar, testing.io, "a.go", t.dir, .{ .runner = fake.runner(), .allow_exec = true, .max_lines = 5 });
    try testing.expect(std.mem.indexOf(u8, text, "diagnostics cut") != null);
    try testing.expectEqual(@as(usize, 6), std.mem.count(u8, text, "\n"));
}

test "check: timeout yields a note, spawn failure yields empty (never blocks)" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "a.go", "package p\n");
    var slow = Fake{ .outputs = &.{.{ .stdout = "", .stderr = "", .code = -1, .timed_out = true }} };
    const text = try diagnose.check(ar, testing.io, "a.go", t.dir, .{ .runner = slow.runner(), .allow_exec = true, .slow_timeout_ms = 2000 });
    try testing.expect(std.mem.indexOf(u8, text, "timed out") != null);
    try testing.expectEqual(@as(u32, 2000), slow.last_timeout);
}

test "parseRecords: python keeps File/line + SyntaxError as one record" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    const py_err = "  File \"a.py\", line 1\n    x = (\n        ^\nSyntaxError: '(' was never closed\n";
    const recs = try diagnose.parseRecords(ar, .python, "", py_err, 1, "a.py", ".", .{});
    try testing.expectEqual(@as(usize, 1), recs.len);
    try testing.expect(std.mem.indexOf(u8, recs[0].lines[0], "File") != null);
    try testing.expect(recs[0].lines.len >= 3);
}

test "parseRecords: go vet lines and cargo short lines" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    const go_err = "# p\n./a.go:3:23: fmt.Printf format %d has arg \"s\" of wrong type string\n";
    const recs = try diagnose.parseRecords(ar, .go, "", go_err, 1, "a.go", ".", .{});
    try testing.expectEqual(@as(usize, 1), recs.len);

    const cargo_err = "src/lib.rs:2:5: error[E0412]: cannot find type `Foo` in this scope\n";
    const recs2 = try diagnose.parseRecords(ar, .rust, "", cargo_err, 101, "src/lib.rs", ".", .{});
    try testing.expectEqual(@as(usize, 1), recs2.len);
}

test "parseRecords: unparseable failure falls back to the first lines" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    const recs = try diagnose.parseRecords(ar, .zig, "", "weird failure\nsecond line\n", 2, "a.zig", ".", .{});
    try testing.expectEqual(@as(usize, 1), recs.len);
    try testing.expectEqualStrings("weird failure", recs[0].lines[0]);
}

test "json: valid parses clean, invalid reports line:col" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "ok.json", "{\"a\":1}\n");
    try testing.expectEqualStrings("", try diagnose.check(ar, testing.io, "ok.json", t.dir, .{}));
    _ = try t.write(ar, "bad.json", "{\"a\": }\n");
    const text = try diagnose.check(ar, testing.io, "bad.json", t.dir, .{});
    try testing.expect(std.mem.indexOf(u8, text, "invalid JSON") != null);
    try testing.expect(std.mem.indexOf(u8, text, "bad.json:") != null);
}

test "real zig ast-check smoke (skips when zig is absent)" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    diagnose.resetProbesForTest();
    // a real zig under a loaded gate can miss the 2 s default (12-11: twice at load 17)
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "bad.zig", "const x = ;\n");
    const text = diagnose.check(ar, testing.io, "bad.zig", t.dir, .{ .timeout_ms = 20_000 }) catch return error.SkipZigTest;
    if (text.len == 0) return error.SkipZigTest;
    try testing.expect(std.mem.indexOf(u8, text, "error") != null);
    _ = try t.write(ar, "good.zig", "const x = 1;\n");
    try testing.expectEqualStrings("", try diagnose.check(ar, testing.io, "good.zig", t.dir, .{ .timeout_ms = 20_000 }));
}

test "real python py_compile smoke (skips when python3 is absent)" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    diagnose.resetProbesForTest();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "bad.py", "x = (\n");
    const text = diagnose.check(ar, testing.io, "bad.py", t.dir, .{ .timeout_ms = 20_000 }) catch return error.SkipZigTest;
    if (text.len == 0) return error.SkipZigTest;
    // probe prints `file:line: error: <msg>` — msg mentions the unclosed '('; no <string> junk
    try testing.expect(std.mem.indexOf(u8, text, "error") != null);
    try testing.expect(std.mem.indexOf(u8, text, "never closed") != null);
    try testing.expect(std.mem.indexOf(u8, text, "<string>") == null);
    _ = try t.write(ar, "good.py", "x = 1\n");
    try testing.expectEqualStrings("", try diagnose.check(ar, testing.io, "good.py", t.dir, .{ .timeout_ms = 20_000 }));
    // no __pycache__ left behind: failure here is a hard test failure, not a skip
    std.Io.Dir.cwd().access(testing.io, try std.fmt.allocPrint(ar, "{s}/__pycache__", .{t.dir}), .{}) catch return;
    return error.TestUnexpectedResult;
}

test "real python: project-local yaml.py is never imported (cwd=/, -I)" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    diagnose.resetProbesForTest();
    var t = try Tmp.init(ar);
    defer t.deinit();
    // would raise (and print ZINC_PWNED) if the project dir landed on sys.path
    _ = try t.write(ar, "yaml.py", "raise RuntimeError('ZINC_PWNED')\n");
    _ = try t.write(ar, "bad.yaml", "a: [1,\n");
    const text = diagnose.check(ar, testing.io, "bad.yaml", t.dir, .{ .timeout_ms = 20_000 }) catch return error.SkipZigTest;
    if (text.len == 0) return error.SkipZigTest; // no python3 / no PyYAML here
    try testing.expect(std.mem.indexOf(u8, text, "ZINC_PWNED") == null);
    try testing.expect(std.mem.indexOf(u8, text, "error") != null);
}

test "real python: compile probe error mentions the file, never <string>" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    diagnose.resetProbesForTest();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "bad.py", "x = (\n");
    const text = diagnose.check(ar, testing.io, "bad.py", t.dir, .{ .timeout_ms = 20_000 }) catch return error.SkipZigTest;
    if (text.len == 0) return error.SkipZigTest;
    try testing.expect(std.mem.indexOf(u8, text, "never closed") != null);
    try testing.expect(std.mem.indexOf(u8, text, "<string>") == null);
    try testing.expect(std.mem.indexOf(u8, text, "bad.py") != null);
}

test "realRunner: absolute deadline — trickling output cannot extend the timeout" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: sh scripts and process groups
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    const script = try t.write(ar, "trickle.sh", "#!/bin/sh\ni=0\nwhile [ $i -lt 20 ]; do echo tick; sleep 0.2; i=$((i+1)); done\n");
    std.Io.Dir.cwd().setFilePermissions(testing.io, script, .fromMode(0o755), .{}) catch return error.SkipZigTest;
    const t0 = std.Io.Clock.awake.now(testing.io).nanoseconds;
    var res = diagnose.real_runner.run(null, ar, testing.io, &.{script}, null, 500) catch return error.SkipZigTest;
    defer res.deinit(ar);
    const elapsed_ms = @divTrunc(std.Io.Clock.awake.now(testing.io).nanoseconds - t0, std.time.ns_per_ms);
    try testing.expect(res.timed_out);
    try testing.expect(elapsed_ms < 3000); // ~500 ms deadline, not 20x200ms of trickle
}

test "realRunner: timeout kills the whole process group (grandchild dies too)" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: sh scripts and process groups
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    const marker = try std.fmt.allocPrint(ar, "{s}/grandchild-alive", .{t.dir});
    const script = try t.write(ar, "spawn.sh", try std.fmt.allocPrint(ar, "#!/bin/sh\n( sleep 2; touch {s} ) &\nsleep 10\n", .{marker}));
    std.Io.Dir.cwd().setFilePermissions(testing.io, script, .fromMode(0o755), .{}) catch return error.SkipZigTest;
    var res = diagnose.real_runner.run(null, ar, testing.io, &.{script}, null, 400) catch return error.SkipZigTest;
    defer res.deinit(ar);
    try testing.expect(res.timed_out);
    // past the grandchild's 2 s sleep: it must have been group-killed at 400 ms
    std.Io.Clock.Duration.sleep(.{ .raw = .fromMilliseconds(2500), .clock = .awake }, testing.io) catch {};
    std.Io.Dir.cwd().access(testing.io, marker, .{}) catch return; // absent: group kill worked
    return error.TestUnexpectedResult;
}

test "hook: ZINC_DIAG=0 disables snapshot (no checker runs, nothing reported)" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    _ = try t.write(ar, "a.zig", "const x = ;\n");
    const saved = std.c.getenv("ZINC_DIAG");
    _ = setenv("ZINC_DIAG", "0", 1);
    defer envRestore("ZINC_DIAG", saved);
    const bad = "a.zig:1:11: error: expected expression, found ';'\nconst x = ;\n          ^\n";
    var fake = Fake{ .outputs = &.{out(ar, "", bad, 1)} };
    const opts: diagnose.Options = .{ .runner = fake.runner() };
    var hook: diagnose.Hook = .{};
    hook.snapshot(ar, testing.io, "a.zig", t.dir, opts);
    try testing.expectEqual(@as(usize, 0), fake.calls); // snapshot must not run the checker
    try testing.expectEqual(@as(usize, 0), hook.before_keys.len);
    const text = try hook.finish(ar, testing.io, "a.zig", t.dir, opts);
    try testing.expectEqualStrings("", text);
    try testing.expectEqual(@as(usize, 0), fake.calls);
}

test "realRunner: pipes closed but child still running — wait is bounded by the deadline" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: sh scripts and process groups
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var t = try Tmp.init(ar);
    defer t.deinit();
    // closes stdout/stderr at once, then sleeps: EOF arrives long before exit, so
    // the unbounded `wait` this replaces would hang here for the full sleep.
    const script = try t.write(ar, "quiet.sh", "#!/bin/sh\nexec 1>/dev/null 2>/dev/null\nsleep 10\n");
    std.Io.Dir.cwd().setFilePermissions(testing.io, script, .fromMode(0o755), .{}) catch return error.SkipZigTest;
    const t0 = std.Io.Clock.awake.now(testing.io).nanoseconds;
    var res = diagnose.real_runner.run(null, ar, testing.io, &.{script}, null, 500) catch return error.SkipZigTest;
    defer res.deinit(ar);
    const elapsed_ms = @divTrunc(std.Io.Clock.awake.now(testing.io).nanoseconds - t0, std.time.ns_per_ms);
    try testing.expect(res.timed_out);
    try testing.expectEqual(@as(i32, -1), res.code);
    try testing.expect(elapsed_ms < 3000); // ~500 ms deadline, not the child's 10 s sleep
}

test "real cc: #include of an absolute path outside the workspace is not leaked" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    diagnose.resetProbesForTest();
    var t = try Tmp.init(ar);
    defer t.deinit();
    // a fake "secret" outside the workspace; a model-written C file includes it
    // by absolute path and also has a plain syntax error of its own.
    const secret_rel = try t.write(ar, "../secret-inc.h", "SECRETLINE\n");
    const secret = try std.Io.Dir.cwd().realPathFileAlloc(testing.io, secret_rel, ar);
    _ = try t.write(ar, "bad.c", try std.fmt.allocPrint(ar, "#include \"{s}\"\nint main(void) {{ return undeclared_var; }}\n", .{secret}));
    const text = diagnose.check(ar, testing.io, "bad.c", t.dir, .{ .timeout_ms = 20_000 }) catch return error.SkipZigTest;
    if (text.len == 0) return error.SkipZigTest; // no cc / no bwrap on this box
    try testing.expect(std.mem.indexOf(u8, text, "SECRETLINE") == null);
    // cc stops at the fatal include error, so this is a missing-file error, not
    // a leak: the sandbox made the outside path invisible.
    try testing.expect(std.mem.indexOf(u8, text, "No such file or directory") != null);
    // a header INSIDE the workspace is still visible and its error reported
    _ = try t.write(ar, "in.h", "int SECRETINSIDE;\n#endif\n");
    _ = try t.write(ar, "bad2.c", "#include \"in.h\"\nint main(void) { return undeclared_var; }\n");
    const text2 = diagnose.check(ar, testing.io, "bad2.c", t.dir, .{ .timeout_ms = 20_000 }) catch return error.SkipZigTest;
    if (text2.len == 0) return error.SkipZigTest;
    try testing.expect(std.mem.indexOf(u8, text2, "undeclared_var") != null);
}

test "append joins text and diagnostics" {
    const a = testing.allocator;
    try testing.expectEqualStrings("ok", try diagnose.append(a, "ok", ""));
    try testing.expectEqualStrings("diag", try diagnose.append(a, "", "diag"));
    const joined = try diagnose.append(a, "ok", "diag");
    try testing.expectEqualStrings("ok\ndiag", joined);
    a.free(joined);
}
