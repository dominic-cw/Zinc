//! POST /zinc/pause and /zinc/resume (`zn pause`, `zn resume`; a hook for a UI button):
//! free RAM and VRAM now, or bring them back. GET /zinc/power: the state. Behind the same
//! Host/Origin/api-key checks as every route.
const std = @import("std");
const Governor = @import("../gov/governor.zig").Governor;

pub const Reply = struct { status: []const u8, body: []u8 };

pub fn handle(a: std.mem.Allocator, g: ?*Governor, method: []const u8, path: []const u8) !?Reply {
    const post = std.mem.eql(u8, method, "POST");
    const which: enum { pause, @"resume", power } = if (std.mem.eql(u8, path, "/zinc/pause")) .pause else if (std.mem.eql(u8, path, "/zinc/resume")) .@"resume" else if (std.mem.eql(u8, path, "/zinc/power")) .power else return null;
    if ((which == .power) == post) return .{ .status = "405 Method Not Allowed", .body = try a.dupe(u8, "{\"error\":{\"message\":\"POST /zinc/pause or /zinc/resume, GET /zinc/power\"}}") };
    const gv = g orelse return unavailable(a);
    const i = gv.o.idle orelse return unavailable(a);
    const t0 = @import("../sys/os.zig").monoNs();
    if (which == .pause) switch (gv.pause(gv.o.pause_deadline_ms)) {
        .paused => {},
        .busy => return .{ .status = "409 Conflict", .body = try a.dupe(u8, "{\"error\":{\"message\":\"busy: a request is running; run `zn pause` again when it ends\"}}") },
        .failed => return .{ .status = "409 Conflict", .body = try a.dupe(u8, "{\"error\":{\"message\":\"not paused: the experts are still being copied into RAM; try again shortly\"}}") },
    } else if (which == .@"resume" and !gv.@"resume"()) return .{ .status = "409 Conflict", .body = try a.dupe(u8, "{\"error\":{\"message\":\"not paused: the experts are still being copied into RAM; try again shortly\"}}") };
    const ms = @as(f64, @floatFromInt(@import("../sys/os.zig").monoNs() - t0)) / 1e6;
    var buf: [640]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try i.json(&w);
    return .{ .status = "200 OK", .body = try std.fmt.allocPrint(a, "{{\"took_ms\":{d:.1},\"power\":{s}}}", .{ ms, w.buffered() }) };
}

fn unavailable(a: std.mem.Allocator) !?Reply {
    return .{ .status = "501 Not Implemented", .body = try a.dupe(u8, "{\"error\":{\"message\":\"no memory governor here\"}}") };
}
