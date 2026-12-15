//! Control-token marks. In a marked decode (Tokenizer.appendDecodedTokenMarked) a generated
//! control token's text comes after `mark`, so the stream decoder switches mode on the token,
//! never on the same characters written as ordinary text: the model spells a `</tool_call>`
//! inside a file's content as [510, 13766, 13042, 29], the control token is 248059.
const std = @import("std");

/// Never valid UTF-8, and a marked decode turns an ordinary token's 0xFF into U+FFFD, so
/// ordinary text cannot forge it.
pub const mark = "\xff\xfe";

/// The tags that are marked, when the vocabulary has them as added tokens.
pub const tags = [_][]const u8{ "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>", "<|endoftext|>" };

/// `s` with `mark` before every tag, at compile time: the marked decode of a reply whose
/// tags are all control tokens (tests, and text Zinc writes for the decoder itself).
pub inline fn marked(comptime s: []const u8) []const u8 {
    return comptime blk: {
        @setEvalBranchQuota(200_000);
        var out: []const u8 = "";
        var i = 0;
        outer: while (i < s.len) {
            for (tags) |t| if (std.mem.startsWith(u8, s[i..], t)) {
                out = out ++ mark ++ t;
                i += t.len;
                continue :outer;
            };
            out = out ++ s[i .. i + 1];
            i += 1;
        }
        const res = out[0..out.len].*;
        break :blk &res;
    };
}

/// marked() at run time (fuzz inputs): the caller frees the result.
pub fn markAlloc(a: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    outer: while (i < s.len) {
        for (tags) |t| if (std.mem.startsWith(u8, s[i..], t)) {
            try out.appendSlice(a, mark);
            try out.appendSlice(a, t);
            i += t.len;
            continue :outer;
        };
        try out.append(a, s[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

test "marked puts the mark before each tag only" {
    try std.testing.expectEqualStrings("a" ++ mark ++ "<think>b" ++ mark ++ "</think><x>", marked("a<think>b</think><x>"));
    try std.testing.expectEqualStrings("plain", marked("plain"));
    const m = try markAlloc(std.testing.allocator, "a<think>b</think><x>");
    defer std.testing.allocator.free(m);
    try std.testing.expectEqualStrings(marked("a<think>b</think><x>"), m);
}
