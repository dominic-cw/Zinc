#define _GNU_SOURCE
#include "cuda_hal.h"

#include "sys/dl.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;

#define ZINC_MAX_CUDA_DEVS 16

static struct {
    void     *lib;
    CUdevice  devs[ZINC_MAX_CUDA_DEVS];
    CUcontext ctxs[ZINC_MAX_CUDA_DEVS];
    int       dev_count;
    int       cur_dev;
    CUdevice  dev;
    CUcontext ctx;
    bool      ready;

    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGetCount)(int *);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuCtxDestroy)(CUcontext);
    CUresult (*cuMemGetInfo)(size_t *, size_t *);
    CUresult (*cuMemAlloc)(uint64_t *, size_t);
    CUresult (*cuMemFree)(uint64_t);
    CUresult (*cuMemcpyHtoD)(uint64_t, const void *, size_t);
    CUresult (*cuMemcpyHtoDAsync)(uint64_t, const void *, size_t, void *);
    CUresult (*cuMemcpyDtoH)(void *, uint64_t, size_t);
    CUresult (*cuMemcpyDtoHAsync)(void *, uint64_t, size_t, void *);
    CUresult (*cuMemcpyDtoDAsync)(uint64_t, uint64_t, size_t, void *);
    CUresult (*cuStreamCreate)(void **, unsigned);
    CUresult (*cuStreamDestroy)(void *);
    CUresult (*cuStreamSynchronize)(void *);
    CUresult (*cuStreamQuery)(void *);
    CUresult (*cuEventQuery)(void *);
    CUresult (*cuEventCreate)(void **, unsigned);
    CUresult (*cuEventDestroy)(void *);
    CUresult (*cuEventRecord)(void *, void *);
    CUresult (*cuEventSynchronize)(void *);
    CUresult (*cuStreamWaitEvent)(void *, void *, unsigned);
    CUresult (*cuMemHostRegister)(void *, size_t, unsigned);
    CUresult (*cuMemHostUnregister)(void *);
    CUresult (*cuEventElapsedTime)(float *, void *, void *);
    CUresult (*cuMemHostAlloc)(void **, size_t, unsigned);
    CUresult (*cuMemFreeHost)(void *);
    CUresult (*cuMemHostGetDevicePointer)(uint64_t *, void *, unsigned);
    CUresult (*cuModuleLoadData)(void **, const void *);
    CUresult (*cuModuleUnload)(void *);
    CUresult (*cuModuleGetFunction)(void **, void *, const char *);
    CUresult (*cuFuncGetAttribute)(int *, int, void *);
    CUresult (*cuFuncSetAttribute)(void *, int, int);
    CUresult (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
    CUresult (*cuStreamBeginCapture)(void *, int);
    CUresult (*cuStreamEndCapture)(void *, void **);
    CUresult (*cuGraphInstantiate)(void **, void *, unsigned long long);
    CUresult (*cuGraphLaunch)(void *, void *);
    CUresult (*cuGraphExecDestroy)(void *);
    CUresult (*cuGraphDestroy)(void *);
    // virtual memory management (xslab.zig): a reserved range, slabs mapped into it
    CUresult (*cuMemGetAllocationGranularity)(size_t *, const void *, int);
    CUresult (*cuMemAddressReserve)(uint64_t *, size_t, size_t, uint64_t, unsigned long long);
    CUresult (*cuMemAddressFree)(uint64_t, size_t);
    CUresult (*cuMemCreate)(uint64_t *, size_t, const void *, unsigned long long);
    CUresult (*cuMemRelease)(uint64_t);
    CUresult (*cuMemMap)(uint64_t, size_t, size_t, uint64_t, unsigned long long);
    CUresult (*cuMemUnmap)(uint64_t, size_t);
    CUresult (*cuMemSetAccess)(uint64_t, size_t, const void *, size_t);
} G = {0};

// A context is current only on the thread that made it current; serve's connection
// threads call in too, so each entry point binds it once per thread.
static __thread CUcontext tl_ctx;
static __thread int tl_err;
/* Log a driver failure once per code (sticky under VRAM pressure was silent until
   every later call failed vaguely); remember the code for the Zig side. */
static void note_err(const char *site, CUresult r) {
    if (r == 0) return;
    tl_err = r;
    static __thread int logged[8192];
    if ((unsigned)r < sizeof(logged) / sizeof(logged[0]) && logged[r]) return;
    if ((unsigned)r < sizeof(logged) / sizeof(logged[0])) logged[r] = 1;
    fprintf(stderr, "zn: cuda: %s: CUresult %d\n", site, r);
}
int zinc_cuda_last_error(void) {
    return tl_err;
}
void zinc_cuda_clear_last_error(void) {
    tl_err = 0;
}
static void bind(void) {
    if (G.ctx && tl_ctx != G.ctx && G.cuCtxSetCurrent && G.cuCtxSetCurrent(G.ctx) == 0) tl_ctx = G.ctx;
}

bool zinc_cuda_init(int device_ordinal) {
    if (device_ordinal < 0 || device_ordinal >= ZINC_MAX_CUDA_DEVS) return false;
    if (!G.lib) {
        G.lib = dlopen("libcuda.so.1", RTLD_LAZY);
        if (!G.lib) G.lib = dlopen("libcuda.so", RTLD_LAZY);
        if (!G.lib) return false;

        G.cuInit                    = dlsym(G.lib, "cuInit");
        G.cuDeviceGetCount          = dlsym(G.lib, "cuDeviceGetCount");
        G.cuDeviceGet               = dlsym(G.lib, "cuDeviceGet");
        G.cuDeviceGetName           = dlsym(G.lib, "cuDeviceGetName");
        G.cuDeviceGetAttribute      = dlsym(G.lib, "cuDeviceGetAttribute");
        G.cuCtxCreate               = dlsym(G.lib, "cuCtxCreate_v2");
        G.cuCtxSetCurrent           = dlsym(G.lib, "cuCtxSetCurrent");
        G.cuCtxDestroy              = dlsym(G.lib, "cuCtxDestroy_v2");
        G.cuMemGetInfo              = dlsym(G.lib, "cuMemGetInfo_v2");
        G.cuMemAlloc                = dlsym(G.lib, "cuMemAlloc_v2");
        G.cuMemFree                 = dlsym(G.lib, "cuMemFree_v2");
        G.cuMemcpyHtoD              = dlsym(G.lib, "cuMemcpyHtoD_v2");
        G.cuMemcpyHtoDAsync         = dlsym(G.lib, "cuMemcpyHtoDAsync_v2");
        G.cuMemcpyDtoH              = dlsym(G.lib, "cuMemcpyDtoH_v2");
        G.cuMemcpyDtoHAsync         = dlsym(G.lib, "cuMemcpyDtoHAsync_v2");
        G.cuMemcpyDtoDAsync         = dlsym(G.lib, "cuMemcpyDtoDAsync_v2");
        G.cuStreamCreate            = dlsym(G.lib, "cuStreamCreate");
        G.cuStreamDestroy           = dlsym(G.lib, "cuStreamDestroy_v2");
        G.cuStreamSynchronize       = dlsym(G.lib, "cuStreamSynchronize");
        G.cuStreamQuery             = dlsym(G.lib, "cuStreamQuery");
        G.cuEventQuery              = dlsym(G.lib, "cuEventQuery");
        G.cuEventCreate             = dlsym(G.lib, "cuEventCreate");
        G.cuEventDestroy            = dlsym(G.lib, "cuEventDestroy_v2");
        G.cuEventRecord             = dlsym(G.lib, "cuEventRecord");
        G.cuEventSynchronize        = dlsym(G.lib, "cuEventSynchronize");
        G.cuStreamWaitEvent         = dlsym(G.lib, "cuStreamWaitEvent");
        G.cuMemHostRegister         = dlsym(G.lib, "cuMemHostRegister_v2");
        G.cuMemHostUnregister       = dlsym(G.lib, "cuMemHostUnregister");
        G.cuEventElapsedTime        = dlsym(G.lib, "cuEventElapsedTime");
        G.cuMemHostAlloc            = dlsym(G.lib, "cuMemHostAlloc");
        G.cuMemFreeHost             = dlsym(G.lib, "cuMemFreeHost");
        G.cuMemHostGetDevicePointer = dlsym(G.lib, "cuMemHostGetDevicePointer_v2");
        G.cuModuleLoadData          = dlsym(G.lib, "cuModuleLoadData");
        G.cuModuleUnload            = dlsym(G.lib, "cuModuleUnload");
        G.cuModuleGetFunction       = dlsym(G.lib, "cuModuleGetFunction");
        G.cuFuncGetAttribute        = dlsym(G.lib, "cuFuncGetAttribute");
        G.cuFuncSetAttribute        = dlsym(G.lib, "cuFuncSetAttribute");
        G.cuLaunchKernel            = dlsym(G.lib, "cuLaunchKernel");
        G.cuStreamBeginCapture      = dlsym(G.lib, "cuStreamBeginCapture_v2");
        G.cuStreamEndCapture        = dlsym(G.lib, "cuStreamEndCapture");
        G.cuGraphInstantiate        = dlsym(G.lib, "cuGraphInstantiateWithFlags");
        G.cuGraphLaunch             = dlsym(G.lib, "cuGraphLaunch");
        G.cuGraphExecDestroy        = dlsym(G.lib, "cuGraphExecDestroy");
        G.cuGraphDestroy            = dlsym(G.lib, "cuGraphDestroy");
        G.cuMemGetAllocationGranularity = dlsym(G.lib, "cuMemGetAllocationGranularity");
        G.cuMemAddressReserve       = dlsym(G.lib, "cuMemAddressReserve");
        G.cuMemAddressFree          = dlsym(G.lib, "cuMemAddressFree");
        G.cuMemCreate               = dlsym(G.lib, "cuMemCreate");
        G.cuMemRelease              = dlsym(G.lib, "cuMemRelease");
        G.cuMemMap                  = dlsym(G.lib, "cuMemMap");
        G.cuMemUnmap                = dlsym(G.lib, "cuMemUnmap");
        G.cuMemSetAccess            = dlsym(G.lib, "cuMemSetAccess");

        int count = 0;
        if (!G.cuInit || !G.cuDeviceGetCount || !G.cuDeviceGet || !G.cuCtxCreate ||
            G.cuInit(0) != 0 || G.cuDeviceGetCount(&count) != 0 || count <= 0) {
            dlclose(G.lib);
            memset(&G, 0, sizeof(G));
            return false;
        }
        G.dev_count = count < ZINC_MAX_CUDA_DEVS ? count : ZINC_MAX_CUDA_DEVS;
    }

    if (device_ordinal >= G.dev_count) return false;
    if (!G.ctxs[device_ordinal]) {
        if (G.cuDeviceGet(&G.devs[device_ordinal], device_ordinal) != 0 ||
            G.cuCtxCreate(&G.ctxs[device_ordinal], 0x08 /* CU_CTX_MAP_HOST */, G.devs[device_ordinal]) != 0) {
            return false;
        }
    } else if (G.cuCtxSetCurrent) {
        if (G.cuCtxSetCurrent(G.ctxs[device_ordinal]) != 0) return false;
    }
    G.cur_dev = device_ordinal;
    G.dev = G.devs[device_ordinal];
    G.ctx = G.ctxs[device_ordinal];
    tl_ctx = G.ctx;
    G.ready = true;
    return true;
}

int zinc_cuda_device_count(void) {
    if (!G.ready && !zinc_cuda_init(0)) return 0;
    return G.dev_count;
}

bool zinc_cuda_set_device(int device_ordinal) {
    return zinc_cuda_init(device_ordinal);
}

void zinc_cuda_shutdown(void) {
    bind();
    if (!G.ready) return;
    if (G.cuCtxDestroy) {
        for (int i = 0; i < ZINC_MAX_CUDA_DEVS; i++) {
            if (G.ctxs[i]) G.cuCtxDestroy(G.ctxs[i]);
        }
    }
    if (G.lib) dlclose(G.lib);
    memset(&G, 0, sizeof(G));
}

bool zinc_cuda_mem_info(uint64_t *out_free, uint64_t *out_total) {
    bind();
    if (!G.ready || !G.cuMemGetInfo) return false;
    size_t f = 0, t = 0;
    CUresult r = G.cuMemGetInfo(&f, &t);
    if (r != 0) {
        note_err("mem_info", r);
        return false;
    }
    if (out_free) *out_free = f;
    if (out_total) *out_total = t;
    return true;
}

bool zinc_cuda_dev_info(ZincDevInfo *out) {
    bind();
    if (!G.ready || !out) return false;
    memset(out, 0, sizeof(*out));
    if (G.cuDeviceGetName) G.cuDeviceGetName(out->name, (int)sizeof(out->name), G.dev);
    zinc_cuda_mem_info(&out->vram_free, &out->vram_total);
    if (G.cuDeviceGetAttribute) {
        G.cuDeviceGetAttribute(&out->warp_size, 10, G.dev); // CU_DEVICE_ATTRIBUTE_WARP_SIZE
        G.cuDeviceGetAttribute(&out->sm_count, 16, G.dev);  // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        G.cuDeviceGetAttribute(&out->cc_major, 75, G.dev);
        G.cuDeviceGetAttribute(&out->cc_minor, 76, G.dev);
        G.cuDeviceGetAttribute((int *)&out->mem_clock_khz, 36, G.dev); /* MEMORY_CLOCK_RATE kHz */
        G.cuDeviceGetAttribute((int *)&out->mem_bus_bits, 37, G.dev);  /* GLOBAL_MEMORY_BUS_WIDTH bits */
    }
    out->has_int8_dot = (out->cc_major > 6) || (out->cc_major == 6 && out->cc_minor >= 1);
    out->has_fp16_mma = (out->cc_major >= 7);
    return true;
}

/* The same for any ordinal: name, compute capability and VRAM, with a
 * throwaway context on that card (zn doctor + auto-pick, like the hw probe).
 * The cached context's current device is restored afterwards. */
bool zinc_cuda_dev_info_at(int ordinal, ZincDevInfo *out) {
    bind();
    if (!out || ordinal < 0) return false;
    if (!G.ready && !zinc_cuda_init(0)) return false;
    if (ordinal >= G.dev_count) return false;
    memset(out, 0, sizeof(*out));
    CUdevice dev = G.devs[ordinal];
    if (G.cuDeviceGetName) G.cuDeviceGetName(out->name, (int)sizeof(out->name), dev);
    if (G.cuDeviceGetAttribute) {
        G.cuDeviceGetAttribute(&out->warp_size, 10, dev);
        G.cuDeviceGetAttribute(&out->sm_count, 16, dev);
        G.cuDeviceGetAttribute(&out->cc_major, 75, dev);
        G.cuDeviceGetAttribute(&out->cc_minor, 76, dev);
    }
    out->has_int8_dot = (out->cc_major > 6) || (out->cc_major == 6 && out->cc_minor >= 1);
    out->has_fp16_mma = (out->cc_major >= 7);
    int cur = G.cur_dev;
    CUcontext ctx = G.ctxs[ordinal];
    bool mine = false;
    if (!ctx && G.cuCtxCreate) {
        if (G.cuCtxCreate(&ctx, 0x08 /* CU_CTX_MAP_HOST */, dev) != 0) return false;
        mine = true;
    }
    if (G.cuCtxSetCurrent && G.cuCtxSetCurrent(ctx) == 0) tl_ctx = ctx;
    zinc_cuda_mem_info(&out->vram_free, &out->vram_total);
    if (mine && G.cuCtxDestroy) G.cuCtxDestroy(ctx);
    if (G.ctx && G.cuCtxSetCurrent && G.cuCtxSetCurrent(G.ctxs[cur]) == 0) tl_ctx = G.ctxs[cur];
    return true;
}

int zinc_cuda_display(void) {
    bind();
    int v = -1; // CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT: a display's watchdog
    if (!G.ready || !G.cuDeviceGetAttribute || G.cuDeviceGetAttribute(&v, 17, G.dev) != 0) return -1;
    return v;
}

ZincDevPtr zinc_cuda_buf_alloc(size_t bytes) {
    bind();
    if (!G.ready || !G.cuMemAlloc || bytes == 0) return 0;
    uint64_t ptr = 0;
    CUresult r = G.cuMemAlloc(&ptr, bytes);
    if (r != 0) {
        /* OOM (2) is the expected pressure refusal: not worth a log line. */
        if (r != 2) note_err("buf_alloc", r);
        else tl_err = r;
        return 0;
    }
    return ptr;
}

void zinc_cuda_buf_free(ZincDevPtr ptr) {
    bind();
    if (G.ready && G.cuMemFree && ptr) G.cuMemFree(ptr);
}

bool zinc_cuda_buf_upload(ZincDevPtr dst, const void *src, size_t bytes, ZincStream stream) {
    bind();
    if (!G.ready) return false;
    CUresult r = (stream && G.cuMemcpyHtoDAsync) ? G.cuMemcpyHtoDAsync(dst, src, bytes, stream)
                                                   : (G.cuMemcpyHtoD ? G.cuMemcpyHtoD(dst, src, bytes) : 1);
    if (r != 0) note_err("buf_upload", r);
    return r == 0;
}

bool zinc_cuda_buf_download(void *dst, ZincDevPtr src, size_t bytes, ZincStream stream) {
    bind();
    if (!G.ready) return false;
    CUresult r = (stream && G.cuMemcpyDtoHAsync) ? G.cuMemcpyDtoHAsync(dst, src, bytes, stream)
                                                   : (G.cuMemcpyDtoH ? G.cuMemcpyDtoH(dst, src, bytes) : 1);
    if (r != 0) note_err("buf_download", r);
    return r == 0;
}

bool zinc_cuda_buf_copy(ZincDevPtr dst, ZincDevPtr src, size_t bytes, ZincStream stream) {
    bind();
    if (!G.ready || !G.cuMemcpyDtoDAsync) return false;
    CUresult r = G.cuMemcpyDtoDAsync(dst, src, bytes, stream);
    if (r != 0) note_err("buf_copy", r);
    return r == 0;
}

ZincStream zinc_cuda_stream_create(void) {
    bind();
    void *s = nullptr;
    if (!G.ready || !G.cuStreamCreate) return nullptr;
    return G.cuStreamCreate(&s, 1 /* CU_STREAM_NON_BLOCKING */) == 0 ? s : nullptr;
}

void zinc_cuda_stream_destroy(ZincStream s) {
    bind();
    if (G.ready && G.cuStreamDestroy && s) G.cuStreamDestroy(s);
}

static double mono_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* ZINC_GPU_TIMEOUT_S (default 30; 0: none): the longest wait for queued GPU work.
   Every sync waits on work queued since the last get/put, and those bound one
   segment: a decode step (80-120 launches, docs/11) ends in a get, and a
   prefill chunk's gets land per layer or per routing, so no live segment holds
   30 s of queued work; 120 s only priced a hung kernel. The expert streamer's
   layer copy is ~15 ms (docs/22). Set a larger value for a slower card. */
static double wait_limit_s(void) {
    static double limit = -1;
    if (limit < 0) {
        const char *v = getenv("ZINC_GPU_TIMEOUT_S");
        limit = v ? atof(v) : 30.0;
        if (limit <= 0) limit = 1e18;
    }
    return limit;
}

/* Wait until query says done: spin 2 ms (a query costs ~35 ns; decode's segments run
   0.1-1 ms, and a nap overshoots by up to the timer slack), then nap, and give up past the
   limit, so work that never finishes (a hung kernel, a GPU taken by another process) fails
   the call instead of blocking forever. 600 is CUDA_ERROR_NOT_READY. */
static bool wait_done(const char *site, CUresult (*query)(void *), void *h) {
    double t0 = mono_s();
    for (unsigned spins = 0;; spins++) {
        CUresult r = query(h);
        if (r == 0) return true;
        if (r == 600) {
            if ((spins % 64) == 0) {
                double t = mono_s() - t0;
                if (t < 2e-3) continue;
                struct timespec nap = {0, 20000};
                nanosleep(&nap, nullptr);
                if (t > wait_limit_s()) {
                    note_err(site, 719 /* launch failure/timeout: it never finished */);
                    return false;
                }
            }
            continue;
        }
        note_err(site, r);
        return false;
    }
}

bool zinc_cuda_stream_sync(ZincStream s) {
    bind();
    if (!G.ready) return false;
    if (G.cuStreamQuery) return wait_done("stream_sync", G.cuStreamQuery, s);
    return G.cuStreamSynchronize && G.cuStreamSynchronize(s) == 0;
}

/* Wait for a kernel to set *f (mapped host memory): spin ~2 ms, then nap; the stream is
   queried every 20 us for errors, and done-without-the-flag fails the call. */
bool zinc_cuda_wait_flag(const volatile uint32_t *f, ZincStream s) {
    bind();
    if (!G.ready || !G.cuStreamQuery) return false;
    double t0 = mono_s(), tq = -1;
    for (;;) {
        for (int i = 0; i < 64; i++) {
            if (*f) return true;
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        double t = mono_s() - t0;
        if (t > 2e-3) {
            struct timespec nap = {0, 20000};
            nanosleep(&nap, nullptr);
        } else if (t - tq < 20e-6) continue;
        tq = t;
        CUresult r = G.cuStreamQuery(s);
        if (r == 0) { /* done: the flag's write is visible by now */
            for (int i = 0; i < 1000 && !*f; i++) {}
            return *f != 0;
        }
        if (r != 600) {
            note_err("wait_flag", r);
            return false;
        }
        if (t > wait_limit_s()) {
            note_err("wait_flag", 719);
            return false;
        }
    }
}

ZincEvent zinc_cuda_event_create(void) {
    bind();
    void *e = nullptr;
    if (!G.ready || !G.cuEventCreate) return nullptr;
    return G.cuEventCreate(&e, 2 /* CU_EVENT_DISABLE_TIMING */) == 0 ? e : nullptr;
}

/* an event that records time (for the kernel profiler) */
ZincEvent zinc_cuda_event_create_timed(void) {
    bind();
    void *e = nullptr;
    if (!G.ready || !G.cuEventCreate) return nullptr;
    return G.cuEventCreate(&e, 0) == 0 ? e : nullptr;
}

bool zinc_cuda_event_elapsed(ZincEvent a, ZincEvent b, float *ms) {
    bind();
    return G.ready && G.cuEventElapsedTime && G.cuEventElapsedTime(ms, a, b) == 0;
}

void zinc_cuda_event_destroy(ZincEvent e) {
    bind();
    if (G.ready && G.cuEventDestroy && e) G.cuEventDestroy(e);
}

bool zinc_cuda_event_record(ZincEvent e, ZincStream s) {
    bind();
    return G.ready && G.cuEventRecord && G.cuEventRecord(e, s) == 0;
}

bool zinc_cuda_event_sync(ZincEvent e) {
    bind();
    if (!G.ready) return false;
    if (G.cuEventQuery) return wait_done("event_sync", G.cuEventQuery, e);
    return G.cuEventSynchronize && G.cuEventSynchronize(e) == 0;
}

/* later work on s waits for the last record of e (the host does not wait) */
bool zinc_cuda_stream_wait_event(ZincStream s, ZincEvent e) {
    bind();
    return G.ready && G.cuStreamWaitEvent && G.cuStreamWaitEvent(s, e, 0) == 0;
}

/* page-lock existing host memory for async copies; read-only first (file mappings) */
bool zinc_cuda_host_register(void *p, size_t bytes) {
    bind();
    if (!G.ready || !G.cuMemHostRegister) return false;
    if (G.cuMemHostRegister(p, bytes, 0x08 /* READ_ONLY */) == 0) return true;
    return G.cuMemHostRegister(p, bytes, 0) == 0;
}

void zinc_cuda_host_unregister(void *p) {
    bind();
    if (G.ready && G.cuMemHostUnregister && p) G.cuMemHostUnregister(p);
}

/* page-lock existing host memory and map it into the device address space: the pointer a
   kernel reads it at (0: failed). *owned: this call registered it (unregister it with
   zinc_cuda_host_unregister); else it lay in a range registered already (xpf's file). */
uint64_t zinc_cuda_host_map(void *p, size_t bytes, bool *owned) {
    bind();
    *owned = false;
    if (!G.ready || !G.cuMemHostRegister || !G.cuMemHostGetDevicePointer) return 0;
    uint64_t d = 0;
    /* CU_MEMHOSTREGISTER_DEVICEMAP (2) | CU_MEMHOSTREGISTER_READ_ONLY (8) */
    if (G.cuMemHostRegister(p, bytes, 0x0a) == 0 || G.cuMemHostRegister(p, bytes, 0x02) == 0) {
        *owned = true;
        if (G.cuMemHostGetDevicePointer(&d, p, 0) == 0) return d;
        G.cuMemHostUnregister(p);
        *owned = false;
        return 0;
    }
    /* registered already: its mapping, if the whole range lies in it */
    uint64_t e = 0;
    if (G.cuMemHostGetDevicePointer(&d, p, 0) != 0) return 0;
    if (G.cuMemHostGetDevicePointer(&e, (char *)p + bytes - 1, 0) != 0 || e != d + bytes - 1) return 0;
    return d;
}

bool zinc_cuda_host_ring_alloc(size_t bytes, ZincHostRing *out) {
    bind();
    if (!G.ready || !out || !G.cuMemHostAlloc || !G.cuMemHostGetDevicePointer) return false;
    memset(out, 0, sizeof(*out));
    void *hp = nullptr;
    uint64_t dp = 0;
    /* CU_MEMHOSTALLOC_PORTABLE (1) | CU_MEMHOSTALLOC_DEVICEMAP (2) */
    if (G.cuMemHostAlloc(&hp, bytes, 3) != 0) return false;
    if (G.cuMemHostGetDevicePointer(&dp, hp, 0) != 0) {
        G.cuMemFreeHost(hp);
        return false;
    }
    memset(hp, 0, bytes);
    out->host_ptr = hp;
    out->dev_ptr  = dp;
    out->bytes    = bytes;
    return true;
}

void zinc_cuda_host_ring_free(ZincHostRing *ring) {
    bind();
    if (G.ready && ring && ring->host_ptr && G.cuMemFreeHost) {
        G.cuMemFreeHost(ring->host_ptr);
        memset(ring, 0, sizeof(*ring));
    }
}

ZincModule zinc_cuda_load_ptx(const char *ptx_src) {
    bind();
    void *mod = nullptr;
    if (!G.ready || !G.cuModuleLoadData || !ptx_src) return nullptr;
    return G.cuModuleLoadData(&mod, ptx_src) == 0 ? mod : nullptr;
}

static struct { void *fn; uint32_t cap; } smem_caps[32];
static uint32_t smem_caps_n = 0;

void zinc_cuda_unload_module(ZincModule mod) {
    bind();
    if (G.ready && G.cuModuleUnload && mod) {
        G.cuModuleUnload(mod);
        smem_caps_n = 0;
    }
}

ZincFunc zinc_cuda_get_func(ZincModule mod, const char *name) {
    bind();
    void *fn = nullptr;
    if (!G.ready || !G.cuModuleGetFunction || !mod || !name) return nullptr;
    if (G.cuModuleGetFunction(&fn, mod, name) != 0) return nullptr;
    if (G.cuFuncGetAttribute && G.cuFuncSetAttribute) {
        int smem = 0;
        /* CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1, PREFERRED_SHARED_MEMORY_CARVEOUT = 9, MAX_SHARED = 100 */
        if (G.cuFuncGetAttribute(&smem, 1, fn) == 0 && smem > 49152) {
            (void)G.cuFuncSetAttribute(fn, 9, 100);
        }
    }
    return fn;
}

static void ensure_dynamic_smem(void *fn, uint32_t smem_bytes) {
    if (smem_bytes <= 49152 || !G.cuFuncSetAttribute) return;
    for (uint32_t i = 0; i < smem_caps_n; i++) {
        if (smem_caps[i].fn == fn) {
            if (smem_caps[i].cap >= smem_bytes) return;
            /* CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8, PREFERRED_SHARED_MEMORY_CARVEOUT = 9 */
            if (G.cuFuncSetAttribute(fn, 8, (int)smem_bytes) == 0) {
                (void)G.cuFuncSetAttribute(fn, 9, 100);
                smem_caps[i].cap = smem_bytes;
            }
            return;
        }
    }
    if (G.cuFuncSetAttribute(fn, 8, (int)smem_bytes) == 0) {
        (void)G.cuFuncSetAttribute(fn, 9, 100);
        if (smem_caps_n < 32) {
            smem_caps[smem_caps_n].fn = fn;
            smem_caps[smem_caps_n].cap = smem_bytes;
            smem_caps_n++;
        }
    }
}

bool zinc_cuda_launch(ZincFunc fn,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint32_t bx, uint32_t by, uint32_t bz,
                       uint32_t smem_bytes, ZincStream stream,
                       void **kernel_params) {
    bind();
    if (!G.ready || !G.cuLaunchKernel || !fn) return false;
    if (smem_bytes > 49152) ensure_dynamic_smem(fn, smem_bytes);
    CUresult r = G.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, smem_bytes, stream, kernel_params, nullptr);
    if (r != 0) note_err("launch", r);
    return r == 0;
}

// CUDA graphs: record a stream's launches once, replay them with one call.
bool zinc_cuda_graphs_available(void) {
    bind();
    return G.ready && G.cuStreamBeginCapture && G.cuStreamEndCapture && G.cuGraphInstantiate && G.cuGraphLaunch;
}

bool zinc_cuda_capture_begin(ZincStream stream) {
    bind();
    return zinc_cuda_graphs_available() && G.cuStreamBeginCapture(stream, 2 /* RELAXED */) == 0;
}

// Ends the capture and instantiates it; *exec is null on failure.
bool zinc_cuda_capture_end(ZincStream stream, void **exec) {
    bind();
    *exec = nullptr;
    void *graph = nullptr;
    if (G.cuStreamEndCapture(stream, &graph) != 0 || !graph) return false;
    bool ok = G.cuGraphInstantiate(exec, graph, 0) == 0;
    G.cuGraphDestroy(graph);
    return ok;
}

bool zinc_cuda_graph_launch(void *exec, ZincStream stream) {
    bind();
    CUresult r = G.cuGraphLaunch(exec, stream);
    if (r != 0) note_err("graph_launch", r);
    return r == 0;
}

void zinc_cuda_graph_destroy(void *exec) {
    bind();
    if (exec && G.cuGraphExecDestroy) G.cuGraphExecDestroy(exec);
}

// CUmemAllocationProp / CUmemAccessDesc for pinned device memory on the current device.
typedef struct { int type, handle_types, loc_type, loc_id; void *win32; unsigned char flags[8]; } VmmProp;
typedef struct { int loc_type, loc_id, flags; } VmmAccess;

static VmmProp vmm_prop(void) {
    VmmProp p = {1 /* PINNED */, 0, 1 /* DEVICE */, G.dev, 0, {0}};
    return p;
}

size_t zinc_cuda_vmm_granularity(void) {
    bind();
    if (!G.ready || !G.cuMemGetAllocationGranularity || !G.cuMemAddressReserve || !G.cuMemCreate ||
        !G.cuMemMap || !G.cuMemSetAccess || !G.cuMemUnmap || !G.cuMemRelease || !G.cuMemAddressFree) return 0;
    int ok = 0; // CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
    if (!G.cuDeviceGetAttribute || G.cuDeviceGetAttribute(&ok, 102, G.dev) != 0 || !ok) return 0;
    VmmProp p = vmm_prop();
    size_t g = 0;
    return G.cuMemGetAllocationGranularity(&g, &p, 0) == 0 ? g : 0;
}

ZincDevPtr zinc_cuda_va_reserve(size_t bytes) {
    bind();
    uint64_t p = 0;
    return G.ready && G.cuMemAddressReserve && G.cuMemAddressReserve(&p, bytes, 0, 0, 0) == 0 ? p : 0;
}

void zinc_cuda_va_free(ZincDevPtr p, size_t bytes) {
    bind();
    if (G.ready && G.cuMemAddressFree && p) G.cuMemAddressFree(p, bytes);
}

// Back [p, p + bytes) with new device memory; its handle, 0 if refused.
uint64_t zinc_cuda_vmm_map(ZincDevPtr p, size_t bytes) {
    bind();
    if (!G.ready || !G.cuMemCreate) return 0;
    VmmProp prop = vmm_prop();
    uint64_t h = 0;
    if (G.cuMemCreate(&h, bytes, &prop, 0) != 0) return 0;
    VmmAccess a = {1, G.dev, 3 /* READWRITE */};
    if (G.cuMemMap(p, bytes, 0, h, 0) != 0) {
        G.cuMemRelease(h);
        return 0;
    }
    if (G.cuMemSetAccess(p, bytes, &a, 1) != 0) {
        G.cuMemUnmap(p, bytes);
        G.cuMemRelease(h);
        return 0;
    }
    return h;
}

void zinc_cuda_vmm_unmap(ZincDevPtr p, size_t bytes, uint64_t h) {
    bind();
    if (!G.ready || !h) return;
    G.cuMemUnmap(p, bytes);
    G.cuMemRelease(h);
}
