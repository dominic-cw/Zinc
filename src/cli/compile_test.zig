const std = @import("std");
const testing = std.testing;
const steps = @import("compile_steps.zig");
const compile = @import("compile.zig");
const report = @import("compile_report.zig");

/// Writes the file after each output flag; counts runs by command; can fail one command.
const Fake = struct {
    io: std.Io,
    runs: std.StringHashMap(usize),
    fail: ?[]const u8 = null,
    fn run(ctx: *anyopaque, argv: []const []const u8) bool {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        const name = argv[0];
        const r = f.runs.getOrPut(name) catch return false;
        if (!r.found_existing) r.value_ptr.* = 0;
        r.value_ptr.* += 1;
        if (f.fail) |x| if (std.mem.eql(u8, x, name)) return false;
        for (argv[0 .. argv.len - 1], argv[1..]) |a, v| {
            for ([_][]const u8{ "--out", "--errors", "--save", "--json", "--xsens" }) |flag| {
                if (std.mem.eql(u8, a, flag)) std.Io.Dir.cwd().writeFile(f.io, .{ .sub_path = v, .data = name }) catch return false;
            }
        }
        return true;
    }
    fn count(f: *Fake, name: []const u8) usize {
        return f.runs.get(name) orelse 0;
    }
};

test "compile steps: stamps skip done work, changes redo what depends on them, failures resume" {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try a.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);
    const text = try std.fmt.allocPrint(a, "{s}/text", .{dir});
    const mid = try std.fmt.allocPrint(a, "{s}/mid", .{dir});
    const end = try std.fmt.allocPrint(a, "{s}/end", .{dir});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = text, .data = "abc" });
    var budget: []const u8 = "15";
    var fake: Fake = .{ .io = io, .runs = .init(a) };
    var log: std.Io.Writer.Allocating = .init(a);
    var st: steps.Status = .{ .io = io, .out = &log.writer, .t0 = std.Io.Timestamp.now(io, .awake) };
    const r: steps.Runner = .{ .ctx = &fake, .run = Fake.run };
    const list = struct {
        fn f(al: std.mem.Allocator, t: []const u8, m: []const u8, e: []const u8, b: []const u8) ![]const steps.Step {
            return al.dupe(steps.Step, &.{
                .{ .name = "one", .argv = try al.dupe([]const u8, &.{ "one", "--budget", b, "--out", m }), .inputs = try al.dupe([]const u8, &.{t}), .outputs = try al.dupe([]const u8, &.{m}) },
                .{ .name = "two", .argv = try al.dupe([]const u8, &.{ "two", "--out", e }), .inputs = try al.dupe([]const u8, &.{m}), .outputs = try al.dupe([]const u8, &.{e}) },
            });
        }
    }.f;
    try testing.expect(try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 1), fake.count("one"));
    try testing.expectEqual(@as(usize, 1), fake.count("two"));
    // again: nothing runs
    try testing.expect(try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 1), fake.count("one"));
    try testing.expectEqual(@as(usize, 1), fake.count("two"));
    // a changed argument redoes the step and what reads its output
    budget = "14";
    try testing.expect(try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 2), fake.count("one"));
    try testing.expectEqual(@as(usize, 2), fake.count("two"));
    // a changed input too; a failure stops there unstamped and the next run resumes
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = text, .data = "abcd" });
    fake.fail = "two";
    try testing.expect(!try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 3), fake.count("one"));
    fake.fail = null;
    try testing.expect(try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 3), fake.count("one"));
    try testing.expectEqual(@as(usize, 4), fake.count("two"));
    // a missing output redoes its step
    try std.Io.Dir.cwd().deleteFile(io, end);
    try testing.expect(try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 5), fake.count("two"));
    try testing.expect(std.mem.indexOf(u8, log.written(), "skip") != null);
}

test "compile plan: steps, the sensitivity branch, and the comparison" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var o: compile.Options = .{ .model = "/m", .experts = "/x/experts.q4x", .work = "/w" };
    const p = try compile.Paths.init(a, o);
    try testing.expect(std.mem.startsWith(u8, p.final, "/x/experts-"));
    const names = struct {
        fn f(al: std.mem.Allocator, l: []const steps.Step) ![]const u8 {
            var s: std.ArrayList(u8) = .empty;
            for (l) |x| {
                try s.appendSlice(al, x.name);
                try s.append(al, ' ');
            }
            return s.items;
        }
    }.f;
    try testing.expectEqualStrings("errors reference reference-code plan final kl-new kl-current kl-new-code kl-current-code ", try names(a, try compile.plan(a, o, p, true, true, true, "/x/old.q4x"))); // gen only with the built-in text now (mix default carries chat)
    try testing.expectEqualStrings("errors plan final ", try names(a, try compile.plan(a, o, p, false, false, false, "/x/old.q4x")));
    o.sens = true;
    o.refine = true;
    const p2 = try compile.Paths.init(a, o);
    try testing.expect(!std.mem.eql(u8, p.final, p2.final)); // other options: another file
    const l = try compile.plan(a, o, p2, false, true, false, null);
    try testing.expectEqualStrings("base reference sensitivity plan final kl-new ", try names(a, l));
    var has_refine = false;
    for (l[4].argv) |x| has_refine = has_refine or std.mem.eql(u8, x, "--refine");
    try testing.expect(has_refine);
}

test "compile defaults: gen_tokens matches its usage text (4096)" {
    const o: compile.Options = .{ .model = "/m", .experts = "/x/experts.q4x", .work = "/w" };
    try testing.expectEqual(@as(usize, 4096), o.gen_tokens);
}

test "plan() does not depend on the cwd's calib/mix" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try a.dupe(u8, buf[0..try tmp.dir.realPath(testing.io, &buf)]);
    // a fake mix in a temp dir is found when named; absent mix -> null
    try testing.expect(try compile.mixTextsIn(testing.io, a, try std.fmt.allocPrint(a, "{s}/nope", .{dir})) == null);
    const mixdir = try std.fmt.allocPrint(a, "{s}/mix", .{dir});
    try std.Io.Dir.cwd().createDirPath(testing.io, mixdir);
    for ([_][]const u8{ "prose.txt", "chat.txt", "code.txt", "math.txt", "tools.txt", "multi.txt" }) |n| {
        try std.Io.Dir.cwd().writeFile(testing.io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ mixdir, n }), .data = "x" });
    }
    const mt = (try compile.mixTextsIn(testing.io, a, mixdir)).?;
    try testing.expect(mt.len == 6);
    // plan() with explicit texts: steps are built from options only
    const o: compile.Options = .{ .model = "/m", .experts = "/x/experts.q4x", .work = "/w", .texts = &.{"/t.txt"} };
    const p = try compile.Paths.init(a, o);
    const l = try compile.plan(a, o, p, false, false, false, null);
    try testing.expect(l.len >= 1);
    var saw_stream = false;
    for (l[0].argv) |x| if (std.mem.eql(u8, x, "--stream")) {
        saw_stream = true;
    };
    try testing.expect(saw_stream);
}

test "compile status: every line of the status file is JSON" {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const f = try tmp.dir.createFile(io, "status.jsonl", .{});
    var log: std.Io.Writer.Allocating = .init(a);
    var st: steps.Status = .{ .io = io, .out = &log.writer, .file = f, .t0 = std.Io.Timestamp.now(io, .awake) };
    st.event("errors", 1, 3, "start", 300, "");
    st.event("errors", 1, 3, "done", 120, "with \"quotes\"");
    st.event("report", 3, 3, "switched", 0, "KL 0.04");
    f.close(io);
    var buf: [4096]u8 = undefined;
    const text = try tmp.dir.readFile(io, "status.jsonl", &buf);
    var it = std.mem.tokenizeScalar(u8, text, '\n');
    var n: usize = 0;
    while (it.next()) |line| : (n += 1) {
        const v = try std.json.parseFromSliceLeaky(struct { step: []const u8, i: usize, n: usize, state: []const u8, elapsed_s: f64, left_s: f64, note: []const u8 }, a, line, .{});
        try testing.expectEqual(@as(usize, 3), v.n);
    }
    try testing.expectEqual(@as(usize, 3), n);
}

test "compile report: no KL, better, worse and --no-switch" {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try a.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);
    const cwd = std.Io.Dir.cwd();
    var o: compile.Options = .{ .model = "/m", .experts = try std.fmt.allocPrint(a, "{s}/experts.q4x", .{dir}), .work = dir };
    const p = try compile.Paths.init(a, o);
    try cwd.writeFile(io, .{ .sub_path = p.final, .data = "new" });
    try cwd.writeFile(io, .{ .sub_path = p.plan, .data = "{\"gate_up\":[\"bp3\"],\"down\":[\"q4\"],\"bytes\":3}" });
    var rb: [16]u8 = undefined;
    // no KL text, no current file: switched without a crash
    var v = report.finish(io, a, o, p, null, false, 1) catch |e| {
        // Windows: the switch's symlink needs Developer Mode or admin
        if (@import("builtin").os.tag == .windows and e == error.PermissionDenied) return error.SkipZigTest;
        return e;
    };
    try testing.expectEqualStrings("switched", v.verdict);
    try testing.expectEqualStrings("new", try cwd.readFile(io, o.experts, &rb));
    const rep = try cwd.readFileAlloc(io, try std.fmt.allocPrint(a, "{s}.json", .{p.final}), a, .limited(1 << 16));
    _ = try std.json.parseFromSliceLeaky(std.json.Value, a, rep, .{});
    // a current file and measured KL: worse keeps it, better switches and keeps the old one
    try cwd.deleteFile(io, o.experts);
    try cwd.writeFile(io, .{ .sub_path = o.experts, .data = "old" });
    try cwd.writeFile(io, .{ .sub_path = p.kl_cur, .data = "{\"kl\":0.06}" });
    try cwd.writeFile(io, .{ .sub_path = p.kl_new, .data = "{\"kl\":0.07}" });
    v = try report.finish(io, a, o, p, o.experts, true, 1);
    try testing.expectEqualStrings("kept", v.verdict);
    try testing.expectEqualStrings("old", try cwd.readFile(io, o.experts, &rb));
    try testing.expect(std.mem.indexOf(u8, v.note, "prose-only") != null); // code KL missing: fallback said
    // both sets measured, prose better but code regresses past +0.005: kept (D4)
    try cwd.writeFile(io, .{ .sub_path = p.kl_new, .data = "{\"kl\":0.05}" });
    try cwd.writeFile(io, .{ .sub_path = p.kl_cur_code, .data = "{\"kl\":0.05}" });
    try cwd.writeFile(io, .{ .sub_path = p.kl_new_code, .data = "{\"kl\":0.062}" });
    v = try report.finish(io, a, o, p, o.experts, true, 1);
    try testing.expectEqualStrings("kept", v.verdict);
    try testing.expectEqualStrings("old", try cwd.readFile(io, o.experts, &rb));
    // code within +0.005 and the pooled mean improving: switched, report has both sets
    try cwd.writeFile(io, .{ .sub_path = p.kl_new_code, .data = "{\"kl\":0.052}" });
    v = try report.finish(io, a, o, p, o.experts, true, 1);
    try testing.expectEqualStrings("switched", v.verdict);
    try testing.expectEqualStrings("new", try cwd.readFile(io, o.experts, &rb));
    const rep2 = try cwd.readFileAlloc(io, try std.fmt.allocPrint(a, "{s}.json", .{p.final}), a, .limited(1 << 16));
    try testing.expect(std.mem.indexOf(u8, rep2, "\"kl_code\"") != null);
    try cwd.deleteFile(io, o.experts);
    try cwd.writeFile(io, .{ .sub_path = o.experts, .data = "old" });
    // no KL for the current file (its run failed): kept
    try cwd.deleteFile(io, p.kl_cur);
    v = try report.finish(io, a, o, p, o.experts, true, 1);
    try testing.expectEqualStrings("kept", v.verdict);
    try cwd.writeFile(io, .{ .sub_path = p.kl_cur, .data = "{\"kl\":0.06}" });
    try cwd.writeFile(io, .{ .sub_path = p.kl_new, .data = "{\"kl\":0.05}" });
    try cwd.deleteFile(io, p.kl_new_code);
    try cwd.deleteFile(io, p.kl_cur_code);
    o.switch_ = false;
    v = try report.finish(io, a, o, p, o.experts, true, 1);
    try testing.expectEqualStrings("better", v.verdict);
    try testing.expectEqualStrings("old", try cwd.readFile(io, o.experts, &rb));
    o.switch_ = true;
    v = try report.finish(io, a, o, p, o.experts, true, 1);
    try testing.expectEqualStrings("switched", v.verdict);
    try testing.expectEqualStrings("new", try cwd.readFile(io, o.experts, &rb));
}

test "compile switch: only a measured improvement, the old file kept, a link swapped in" {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // owner D4 pooled rule (prose, code pairs): switch only if the mean improves
    // by more than 0.002 and neither set regresses by more than 0.005
    const cp = struct {
        fn K(v: f64) report.Kl {
            return .{ .kl = v };
        }
    }.K;
    try testing.expect(!report.better(cp(0.09), cp(0.10), cp(0.06), cp(0.05), true)); // prose -0.010, code +0.010: kept
    try testing.expect(report.better(cp(0.09), cp(0.10), cp(0.051), cp(0.05), true)); // prose -0.010, code +0.001: switched
    try testing.expect(!report.better(cp(0.099), cp(0.10), cp(0.05), cp(0.05), true)); // prose -0.001, code 0: under the margin, kept
    try testing.expect(report.better(null, null, null, null, false)); // no current file: switched
    try testing.expect(report.better(cp(0.05), null, null, null, false));
    // missing code KL: today's prose-only rule (strict improvement, no margin)
    try testing.expect(report.better(cp(0.05), cp(0.06), null, null, true));
    try testing.expect(!report.better(cp(0.07), cp(0.06), null, null, true));
    try testing.expect(!report.better(cp(0.05), null, null, null, true)); // unmeasured current
    try testing.expect(!report.better(null, cp(0.06), null, null, true));
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try a.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);
    const experts = try std.fmt.allocPrint(a, "{s}/experts.q4x", .{dir});
    const final = try std.fmt.allocPrint(a, "{s}/experts-1234.q4x", .{dir});
    const cwd = std.Io.Dir.cwd();
    try cwd.writeFile(io, .{ .sub_path = experts, .data = "old" });
    try cwd.writeFile(io, .{ .sub_path = final, .data = "new" });
    const kept = (report.switchTo(io, a, experts, final) catch |e| {
        if (@import("builtin").os.tag == .windows and e == error.PermissionDenied) {
            var ob: [8]u8 = undefined; // refused: the old file is back in place
            try testing.expectEqualStrings("old", try cwd.readFile(io, experts, &ob));
            return error.SkipZigTest; // Windows: symlinks need Developer Mode or admin
        }
        return e;
    }).?;
    var rb: [8]u8 = undefined;
    try testing.expectEqualStrings("old", try cwd.readFile(io, kept, &rb));
    try testing.expectEqualStrings("new", try cwd.readFile(io, experts, &rb));
    try testing.expect(report.sameFile(io, experts, final));
    // a link already there is replaced, nothing renamed
    const next = try std.fmt.allocPrint(a, "{s}/experts-5678.q4x", .{dir});
    try cwd.writeFile(io, .{ .sub_path = next, .data = "next" });
    try testing.expect(try report.switchTo(io, a, experts, next) == null);
    try testing.expectEqualStrings("next", try cwd.readFile(io, experts, &rb));
}
