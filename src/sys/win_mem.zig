//! Windows virtual memory for vmem.zig and os.zig: allocations, file views, locking, status.
const std = @import("std");
const page = std.heap.page_size_min;

const MBI = extern struct {
    BaseAddress: ?*anyopaque,
    AllocationBase: ?*anyopaque,
    AllocationProtect: u32,
    PartitionId: u16,
    RegionSize: usize,
    State: u32,
    Protect: u32,
    Type: u32,
};
const MEM_COMMIT = 0x1000;
const MEM_RESERVE = 0x2000;
const MEM_DECOMMIT = 0x4000;
const MEM_RELEASE = 0x8000;
const MEM_LARGE_PAGES = 0x20000000;
const MEM_MAPPED = 0x40000;
const PAGE_NOACCESS = 0x01;
const PAGE_READONLY = 0x02;
const PAGE_READWRITE = 0x04;
const PAGE_WRITECOPY = 0x08;
const FILE_MAP_WRITE = 0x2;
const FILE_MAP_READ = 0x4;
const FILE_MAP_COPY = 0x1;

const k = struct {
    extern "kernel32" fn VirtualAlloc(p: ?*anyopaque, n: usize, ty: u32, prot: u32) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn VirtualFree(p: *anyopaque, n: usize, ty: u32) callconv(.winapi) c_int;
    extern "kernel32" fn VirtualQuery(p: ?*const anyopaque, out: *MBI, n: usize) callconv(.winapi) usize;
    extern "kernel32" fn VirtualLock(p: *anyopaque, n: usize) callconv(.winapi) c_int;
    extern "kernel32" fn VirtualUnlock(p: *anyopaque, n: usize) callconv(.winapi) c_int;
    extern "kernel32" fn CreateFileMappingW(h: *anyopaque, sa: ?*anyopaque, prot: u32, hi: u32, lo: u32, name: ?[*:0]const u16) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn MapViewOfFile(m: *anyopaque, access: u32, hi: u32, lo: u32, n: usize) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn UnmapViewOfFile(p: *const anyopaque) callconv(.winapi) c_int;
    extern "kernel32" fn CloseHandle(h: *anyopaque) callconv(.winapi) c_int;
    extern "kernel32" fn GetCurrentProcess() callconv(.winapi) *anyopaque;
    extern "kernel32" fn PrefetchVirtualMemory(proc: *anyopaque, n: usize, ranges: *const [2]usize, flags: u32) callconv(.winapi) c_int;
    extern "kernel32" fn GetLargePageMinimum() callconv(.winapi) usize;
    extern "kernel32" fn SetProcessWorkingSetSizeEx(proc: *anyopaque, lo: usize, hi: usize, flags: u32) callconv(.winapi) c_int;
    extern "kernel32" fn GetProcessWorkingSetSizeEx(proc: *anyopaque, lo: *usize, hi: *usize, flags: *u32) callconv(.winapi) c_int;
    extern "kernel32" fn CreateMemoryResourceNotification(ty: u32) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn QueryMemoryResourceNotification(h: *anyopaque, out: *c_int) callconv(.winapi) c_int;
    extern "kernel32" fn WaitForSingleObject(h: *anyopaque, ms: u32) callconv(.winapi) u32;
    extern "kernel32" fn Sleep(ms: u32) callconv(.winapi) void;
    extern "ntdll" fn NtQuerySystemInformation(class: u32, buf: *anyopaque, len: u32, ret: ?*u32) callconv(.winapi) i32;
    extern "kernel32" fn GlobalMemoryStatusEx(m: *MemStatus) callconv(.winapi) c_int;
    extern "c" fn _get_osfhandle(fd: c_int) isize;
};

/// Give this process's working set back (its clean file-backed pages go to the standby
/// list, which counts as available): after weights went up to VRAM from mapped files.
pub fn trimWorkingSet() void {
    const max = std.math.maxInt(usize);
    _ = k.SetProcessWorkingSetSizeEx(k.GetCurrentProcess(), max, max, 0);
}

pub fn osHandle(fd: c_int) ?*anyopaque {
    const h = k._get_osfhandle(fd);
    return if (h == -1 or h == 0) null else @ptrFromInt(@as(usize, @bitCast(h)));
}

/// Committed private memory (zeroed); `rw` false reserves no-access pages.
pub fn alloc(len: usize, rw: bool) ?[]align(page) u8 {
    const p = k.VirtualAlloc(null, len, MEM_RESERVE | MEM_COMMIT, if (rw) PAGE_READWRITE else PAGE_NOACCESS) orelse return null;
    return @as([*]align(page) u8, @ptrCast(@alignCast(p)))[0..len];
}

/// Large-page memory (needs SeLockMemoryPrivilege; `len` a multiple of the large page).
pub fn allocLarge(len: usize) ?[]align(page) u8 {
    const lp = k.GetLargePageMinimum();
    if (lp == 0 or len % lp != 0) return null;
    const p = k.VirtualAlloc(null, len, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE) orelse return null;
    return @as([*]align(page) u8, @ptrCast(@alignCast(p)))[0..len];
}

/// A view of a file; the mapping handle closes at once (the view keeps it alive).
pub fn view(h: *anyopaque, len: usize, off: u64, write: bool, cow: bool) ?[]align(page) u8 {
    const prot: u32 = if (write) PAGE_READWRITE else if (cow) PAGE_WRITECOPY else PAGE_READONLY;
    const m = k.CreateFileMappingW(h, null, prot, 0, 0, null) orelse return null;
    defer _ = k.CloseHandle(m);
    const acc: u32 = if (write) FILE_MAP_WRITE | FILE_MAP_READ else if (cow) FILE_MAP_COPY else FILE_MAP_READ;
    const p = k.MapViewOfFile(m, acc, @truncate(off >> 32), @truncate(off), len) orelse return null;
    const v = @as([*]align(page) u8, @ptrCast(@alignCast(p)))[0..len];
    if (!write and !cow) note(v.ptr, len);
    return v;
}

/// Read-only file views (weights, the PLE table): their pages can always be read back
/// from the file, so trimViews may drop them from the working set.
var ro_views: [1024]?[]const u8 = @splat(null);
var ro_lock: std.atomic.Mutex = .unlocked;

fn note(p: [*]const u8, len: usize) void {
    while (!ro_lock.tryLock()) std.atomic.spinLoopHint();
    defer ro_lock.unlock();
    for (&ro_views) |*s| if (s.* == null) {
        s.* = p[0..len];
        return;
    };
}

fn forget(p: *const anyopaque) void {
    while (!ro_lock.tryLock()) std.atomic.spinLoopHint();
    defer ro_lock.unlock();
    for (&ro_views) |*s| if (s.*) |v| if (@as(*const anyopaque, v.ptr) == p) {
        s.* = null;
    };
}

/// Drop the read-only file views' pages from this process's working set (VirtualUnlock on
/// unlocked pages does that): weights already copied to VRAM stay resident in a mapped
/// file's pages on Windows and do not count as available memory; on the standby list they
/// do, and a later read takes them back from the file cache. Private memory (the KV) is
/// left alone, unlike trimWorkingSet. Returns the views trimmed.
pub fn trimViews() usize {
    while (!ro_lock.tryLock()) std.atomic.spinLoopHint();
    defer ro_lock.unlock();
    var n: usize = 0;
    for (ro_views) |s| if (s) |v| {
        _ = k.VirtualUnlock(@constCast(v.ptr), v.len); // ERROR_NOT_LOCKED is the expected result
        n += 1;
    };
    return n;
}

/// munmap: a whole view, a whole allocation, or (a head or tail trim) decommitted pages.
pub fn unmap(m: []align(page) const u8) void {
    var q: MBI = undefined;
    if (k.VirtualQuery(m.ptr, &q, @sizeOf(MBI)) == 0) return;
    if (q.Type == MEM_MAPPED) {
        if (q.AllocationBase == @as(*const anyopaque, m.ptr)) {
            forget(m.ptr);
            _ = k.UnmapViewOfFile(m.ptr);
        }
        return;
    }
    var e: MBI = undefined;
    const whole = q.AllocationBase == @as(*const anyopaque, m.ptr) and
        (k.VirtualQuery(m.ptr + m.len, &e, @sizeOf(MBI)) == 0 or e.AllocationBase != q.AllocationBase);
    _ = k.VirtualFree(@constCast(m.ptr), if (whole) 0 else m.len, if (whole) MEM_RELEASE else MEM_DECOMMIT);
}

pub fn prefetch(p: [*]u8, len: usize) void {
    const r = [2]usize{ @intFromPtr(p), len };
    _ = k.PrefetchVirtualMemory(k.GetCurrentProcess(), 1, &r, 0);
}

/// Private pages back to zero (decommit, recommit); file views are left alone.
pub fn zeroPrivate(p: [*]align(page) u8, len: usize) void {
    var q: MBI = undefined;
    if (k.VirtualQuery(p, &q, @sizeOf(MBI)) == 0 or q.Type == MEM_MAPPED) return;
    if (k.VirtualFree(p, len, MEM_DECOMMIT) != 0) _ = k.VirtualAlloc(p, len, MEM_COMMIT, PAGE_READWRITE);
}

/// VirtualLock, growing the working-set minimum first (Windows' memlock limit).
pub fn lock(p: [*]u8, len: usize) bool {
    const me = k.GetCurrentProcess();
    var lo: usize = 0;
    var hi: usize = 0;
    var fl: u32 = 0;
    if (k.GetProcessWorkingSetSizeEx(me, &lo, &hi, &fl) != 0)
        _ = k.SetProcessWorkingSetSizeEx(me, lo + len, @max(hi, lo + len) + (64 << 20), fl);
    return k.VirtualLock(p, len) != 0;
}

var low: ?*anyopaque = null;
var high: ?*anyopaque = null;
var made = std.atomic.Value(bool).init(false);
fn makeNotes() void {
    if (made.swap(true, .acq_rel)) return;
    low = k.CreateMemoryResourceNotification(0); // LowMemoryResourceNotification
    high = k.CreateMemoryResourceNotification(1);
}

/// The PSI trigger's stand-in: up to `ms` for the low-memory notification. It stays
/// signaled while memory is low, so a wait takes at least 500 ms.
pub fn waitLow(ms: u64) bool {
    makeNotes();
    const h = low orelse {
        k.Sleep(@intCast(ms));
        return false;
    };
    if (k.WaitForSingleObject(h, @intCast(ms)) != 0) return false;
    k.Sleep(@intCast(@min(ms, 500)));
    return true;
}

/// macOS-style pressure from the notifications: 4 low, 1 high (plenty), else 2.
pub fn pressure() c_int {
    makeNotes();
    var on: c_int = 0;
    if (low) |h| if (k.QueryMemoryResourceNotification(h, &on) != 0 and on != 0) return 4;
    if (high) |h| if (k.QueryMemoryResourceNotification(h, &on) != 0 and on != 0) return 1;
    return 2;
}

const MemStatus = extern struct {
    len: u32 = @sizeOf(MemStatus),
    load: u32 = 0,
    total_phys: u64 = 0,
    avail_phys: u64 = 0,
    total_page: u64 = 0,
    avail_page: u64 = 0,
    total_virt: u64 = 0,
    avail_virt: u64 = 0,
    avail_ext: u64 = 0,
};

/// RAM and the pagefiles (as swap) for os.macMem; no paging counters.
pub fn status(out: anytype) bool {
    var m: MemStatus = .{};
    if (k.GlobalMemoryStatusEx(&m) == 0) return false;
    const pf = pagefiles();
    out.* = .{
        .total = m.total_phys,
        .avail = m.avail_phys,
        .swap_total = pf[0],
        .swap_used = pf[1],
        .swapins = 0,
        .swapouts = 0,
        .pageins = 0,
        .page_size = 4096,
        .pressure = pressure(),
    };
    return true;
}

/// Pagefile size and use in bytes (SystemPageFileInformation; zeros if refused).
fn pagefiles() [2]u64 {
    var buf: [4096]u8 align(8) = undefined;
    if (k.NtQuerySystemInformation(18, &buf, buf.len, null) < 0) return .{ 0, 0 };
    var t: [2]u64 = .{ 0, 0 };
    var off: usize = 0;
    while (off + 16 <= buf.len) {
        const r = buf[off..];
        t[0] += @as(u64, std.mem.readInt(u32, r[4..8], .little)) * 4096; // TotalSize, pages
        t[1] += @as(u64, std.mem.readInt(u32, r[8..12], .little)) * 4096; // TotalInUse
        const next = std.mem.readInt(u32, r[0..4], .little);
        if (next == 0) break;
        off += next;
    }
    return t;
}
