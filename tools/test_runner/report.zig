//! After the tests: every skip with its reason, GPU use in the unit tier, the slowest tests.
//! Reads the runner's report files (args); ZINC_TEST_SLOWEST sets how many (default 10).
const std = @import("std");

const Row = struct { ms: u64, name: []const u8 };

pub fn main(init: std.process.Init.Minimal) !void {
    const a = std.heap.page_allocator;
    var rows: std.ArrayList(Row) = .empty;
    var args = try init.args.iterateAllocator(a);
    _ = args.skip();
    while (args.next()) |path| {
        const text = slurp(a, path) orelse continue;
        var n: [3]usize = .{ 0, 0, 0 };
        var ms: u64 = 0;
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |l| {
            var f = std.mem.splitScalar(u8, l, '\t');
            const st = f.next() orelse continue;
            const t = std.fmt.parseUnsigned(u64, f.next() orelse continue, 10) catch continue;
            const gpu = std.mem.eql(u8, f.next() orelse continue, "1");
            const name = f.next() orelse continue;
            const why = f.rest();
            ms += t;
            try rows.append(a, .{ .ms = t, .name = name });
            if (std.mem.eql(u8, st, "skip")) {
                n[1] += 1;
                std.debug.print("  skip {s}: {s}\n", .{ name, if (why.len > 0) why else "(no reason given)" });
            } else if (std.mem.eql(u8, st, "fail")) n[2] += 1 else n[0] += 1;
            if (gpu and std.mem.indexOf(u8, path, "-unit.tsv") != null) {
                std.debug.print("  GPU used in the unit tier (add it to gpu in tools/test_runner/tiers.zig): {s}\n", .{name});
            }
        }
        std.debug.print("{s}: {d} passed, {d} skipped, {d} failed, {d:.1} s of tests\n", .{ std.fs.path.basename(path), n[0], n[1], n[2], @as(f64, @floatFromInt(ms)) / 1000 });
    }
    const k = std.fmt.parseUnsigned(usize, std.mem.span(std.c.getenv("ZINC_TEST_SLOWEST") orelse "10"), 10) catch 10;
    std.mem.sort(Row, rows.items, {}, struct {
        fn f(_: void, x: Row, y: Row) bool {
            return x.ms > y.ms;
        }
    }.f);
    if (k > 0 and rows.items.len > 0) std.debug.print("slowest:\n", .{});
    for (rows.items[0..@min(k, rows.items.len)]) |r| if (r.ms > 0) std.debug.print("  {d:>7} ms  {s}\n", .{ r.ms, r.name });
}

fn slurp(a: std.mem.Allocator, path: []const u8) ?[]u8 {
    const io = std.Io.Threaded.global_single_threaded.io();
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .unlimited) catch null;
}
