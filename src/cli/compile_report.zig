//! The end of `zn compile`: the report beside the new file, and the switch of experts.q4x
//! to it only under the pooled rule (`better`: mean KL over prose+code improves by more
//! than 0.002 and neither set regresses by more than 0.005; code KL missing: prose-only
//! fallback, said in the note). The old file is kept, the link swapped atomically, so a
//! running server keeps its mapping.
const std = @import("std");
const compile = @import("compile.zig");

/// The real path of an existing file, or null.
pub fn resolve(io: std.Io, a: std.mem.Allocator, path: []const u8) ?[]const u8 {
    return std.Io.Dir.cwd().realPathFileAlloc(io, path, a) catch null;
}

pub fn sameFile(io: std.Io, x: []const u8, y: []const u8) bool {
    const cwd = std.Io.Dir.cwd();
    const s = cwd.statFile(io, x, .{}) catch return false;
    const t = cwd.statFile(io, y, .{}) catch return false;
    return s.inode == t.inode and s.size == t.size;
}

pub const Kl = struct { positions: usize = 0, kl: f64 = 0, top1: f64 = 0, ppl_ref: f64 = 0, ppl: f64 = 0 };

fn readJson(comptime T: type, io: std.Io, a: std.mem.Allocator, path: []const u8) ?T {
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return null;
    return std.json.parseFromSliceLeaky(T, a, raw, .{ .ignore_unknown_fields = true }) catch null;
}

/// The pooled switch rule (owner D4): switch only if the mean KL over the prose and
/// code sets improves by more than `margin` and neither set regresses by more than
/// `regress`. Any missing KL (or no code pair) falls back to the prose-only rule
/// (strict improvement, no margin); no current file always switches.
pub const margin = 0.002;
pub const regress = 0.005;

pub fn better(new: ?Kl, cur: ?Kl, new_code: ?Kl, cur_code: ?Kl, has_cur: bool) bool {
    if (!has_cur) return true;
    const n = new orelse return false;
    const c = cur orelse return false;
    const nc = new_code orelse return n.kl < c.kl;
    const cc = cur_code orelse return n.kl < c.kl;
    return (nc.kl + n.kl) / 2 < (cc.kl + c.kl) / 2 - margin and n.kl <= c.kl + regress and nc.kl <= cc.kl + regress;
}

/// Point `experts` at `final`: a regular file there is renamed aside (kept), then a
/// symlink replaces the path atomically. Returns the kept file's path, if any.
pub fn switchTo(io: std.Io, a: std.mem.Allocator, experts: []const u8, final: []const u8) !?[]const u8 {
    const cwd = std.Io.Dir.cwd();
    var kept: ?[]const u8 = null;
    if (cwd.statFile(io, experts, .{ .follow_symlinks = false })) |s| {
        if (s.kind == .file) {
            const t = std.Io.Timestamp.now(io, .real).toSeconds();
            const aside = try std.fmt.allocPrint(a, "{s}-kept-{d}.q4x", .{ experts[0 .. experts.len - (std.fs.path.extension(experts)).len], t });
            try cwd.rename(experts, cwd, aside, io);
            kept = aside;
        }
    } else |_| {}
    // restore the original file if symlink creation fails (e.g. Windows without symlink privilege)
    errdefer if (kept) |k| cwd.rename(k, cwd, experts, io) catch {};
    // relative target when both sit in one directory
    const same_dir = std.mem.eql(u8, std.fs.path.dirname(experts) orelse ".", std.fs.path.dirname(final) orelse ".");
    cwd.symLinkAtomic(io, if (same_dir) std.fs.path.basename(final) else final, experts, .{}) catch |e| {
        // no link (Windows without the symlink privilege): the old file goes back where it was
        if (kept) |k| cwd.rename(k, cwd, experts, io) catch {};
        return e;
    };
    return kept;
}

fn pairText(a: std.mem.Allocator, label: []const u8, new: ?Kl, old: ?Kl) ![]const u8 {
    const n = new orelse return try std.fmt.allocPrint(a, "{s}: no KL measured", .{label});
    const c = old orelse return std.fmt.allocPrint(a, "{s} KL {d:.4}, no current file", .{ label, n.kl });
    return std.fmt.allocPrint(a, "{s} KL {d:.4} (current {d:.4})", .{ label, n.kl, c.kl });
}

fn klText(a: std.mem.Allocator, new: ?Kl, old: ?Kl, new_code: ?Kl, old_code: ?Kl) ![]const u8 {
    const prose = try pairText(a, "prose", new, old);
    if (new_code == null and old_code == null) return prose;
    return std.fmt.allocPrint(a, "{s}; {s}", .{ prose, try pairText(a, "code", new_code, old_code) });
}

fn fallbackNote(new: ?Kl, old: ?Kl, new_code: ?Kl, old_code: ?Kl) []const u8 {
    // prose-only fallback: either code KL missing while prose KLs exist
    return if ((new_code == null or old_code == null) and new != null and old != null) " (code KL missing: prose-only rule)" else "";
}

pub const Verdict = struct { verdict: []const u8, note: []const u8 };

pub fn finish(io: std.Io, a: std.mem.Allocator, o: compile.Options, p: compile.Paths, cur: ?[]const u8, kl: bool, secs: f64) !Verdict {
    const new = if (kl) readJson(Kl, io, a, p.kl_new) else null;
    const old: ?Kl = if (cur != null and kl) readJson(Kl, io, a, p.kl_cur) else null;
    const new_code = if (kl) readJson(Kl, io, a, p.kl_new_code) else null;
    const old_code: ?Kl = if (cur != null and kl) readJson(Kl, io, a, p.kl_cur_code) else null;
    const plan = readJson(std.json.Value, io, a, p.plan);
    const size = if (std.Io.Dir.cwd().statFile(io, p.final, .{})) |s| s.size else |_| 0;
    var v: Verdict = .{ .verdict = "kept", .note = "" };
    var kept: ?[]const u8 = null;
    const fb = fallbackNote(new, old, new_code, old_code);
    if (!better(new, old, new_code, old_code, cur != null)) {
        v.note = if (new != null and old != null)
            try std.fmt.allocPrint(a, "{s}; {s} unchanged{s}", .{ try pairText(a, "prose", new, old), o.experts, fb })
        else
            try std.fmt.allocPrint(a, "no KL for both files to compare: {s} unchanged{s}", .{ o.experts, fb });
    } else if (!o.switch_) {
        v.verdict = "better";
        v.note = try std.fmt.allocPrint(a, "{s}{s}; run again without --no-switch to use it (finished steps are skipped)", .{ try klText(a, new, old, new_code, old_code), fb });
    } else {
        kept = try switchTo(io, a, o.experts, p.final);
        v.verdict = "switched";
        v.note = try std.fmt.allocPrint(a, "{s}{s}: {s} -> {s}{s}{s}", .{ try klText(a, new, old, new_code, old_code), fb, o.experts, p.final, if (kept != null) "; old file kept as " else "", kept orelse "" });
    }
    const rep = .{
        .file = p.final,
        .bytes = size,
        .budget_gib = o.budget,
        .tokens = o.tokens,
        .options = .{ .refine = o.refine, .scale_tune = o.scale_tune, .gptaq = o.gptaq, .balance = o.balance, .sens = o.sens, .texts = o.texts },
        .kl = new,
        .kl_code = new_code,
        .current = .{ .path = cur, .kl = old, .kl_code = old_code },
        .plan = plan,
        .verdict = v.verdict,
        .note = v.note,
        .kept = kept,
        .seconds = secs,
    };
    var f = try std.Io.Dir.cwd().createFileAtomic(io, try std.fmt.allocPrint(a, "{s}.json", .{p.final}), .{ .replace = true });
    defer f.deinit(io);
    var buf: [4096]u8 = undefined;
    var w = f.file.writer(io, &buf);
    try std.json.Stringify.value(rep, .{ .whitespace = .indent_2 }, &w.interface);
    try w.interface.writeByte('\n');
    try w.interface.flush();
    try f.replace(io);
    return v;
}
