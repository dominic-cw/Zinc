//! Fuzz targets (fuzz.zig). `zig build test -Dtest-filter=fuzz` runs only these;
//! ZN_FUZZ_ITERS=N runs them long.
test {
    _ = @import("fuzz.zig");
    _ = @import("tok/bpe_fuzz.zig");
    _ = @import("tok/chat_fuzz.zig");
    _ = @import("engine/model_fuzz.zig");
    _ = @import("server/http_fuzz.zig");
    _ = @import("server/http_limits_test.zig");
    _ = @import("server/serve_fuzz_test.zig");
    _ = @import("zir/manifest_fuzz.zig");
    _ = @import("engine/disk_cache.zig"); // its tests were not reached from root
}
