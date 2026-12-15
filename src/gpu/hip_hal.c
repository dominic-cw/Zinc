#define _GNU_SOURCE
// AMD HIP HAL: the zinc_cuda_* calls over libamdhip64 / libhiprtc, loaded at run time (no ROCm
// at build time). Kernels are CUDA-dialect source compiled by hipRTC on first use and cached.
// RDNA (wave32) only. Not run on a real AMD GPU yet (docs/37).
#include "cuda_hal.h"

#include "sys/dl.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <direct.h>
#define mkdir(p, m) _mkdir(p)
#endif
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef int hipError_t;
#define MAXDEV 16
// hipDeviceProp_tR0600 field offsets (offsetof against ROCm 7.1's header; the layout is
// frozen for the R0600 symbol). gcnArchName is checked to start with "gfx".
enum { P_TOTAL = 288, P_WARP = 308, P_MAJOR = 360, P_MINOR = 364, P_MPS = 388, P_ARCH = 1160, P_BUF = 8192 };

static struct {
    void *lib, *rtc;
    int ndev, dev;
    bool ready;
    char arch[64], name[256], err[256];
    int warp;
    uint64_t total;
    int cus;
    hipError_t (*Init)(unsigned);
    hipError_t (*GetDeviceCount)(int *);
    hipError_t (*SetDevice)(int);
    hipError_t (*GetProps)(void *, int);
    hipError_t (*MemGetInfo)(size_t *, size_t *);
    hipError_t (*Malloc)(void **, size_t);
    hipError_t (*Free)(void *);
    hipError_t (*HtoD)(void *, const void *, size_t);
    hipError_t (*HtoDA)(void *, const void *, size_t, void *);
    hipError_t (*DtoH)(void *, void *, size_t);
    hipError_t (*DtoHA)(void *, void *, size_t, void *);
    hipError_t (*DtoDA)(void *, void *, size_t, void *);
    hipError_t (*StreamCreate)(void **, unsigned);
    hipError_t (*StreamDestroy)(void *);
    hipError_t (*StreamSync)(void *);
    hipError_t (*StreamQuery)(void *);
    hipError_t (*EventQuery)(void *);
    hipError_t (*EventCreate)(void **, unsigned);
    hipError_t (*EventDestroy)(void *);
    hipError_t (*EventRecord)(void *, void *);
    hipError_t (*EventSync)(void *);
    hipError_t (*EventElapsed)(float *, void *, void *);
    hipError_t (*StreamWaitEvent)(void *, void *, unsigned);
    hipError_t (*HostRegister)(void *, size_t, unsigned);
    hipError_t (*HostUnregister)(void *);
    hipError_t (*HostMalloc)(void **, size_t, unsigned);
    hipError_t (*HostFree)(void *);
    hipError_t (*HostDevPtr)(void **, void *, unsigned);
    hipError_t (*ModLoad)(void **, const void *);
    hipError_t (*ModUnload)(void *);
    hipError_t (*ModFunc)(void **, void *, const char *);
    hipError_t (*Launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
    hipError_t (*StreamBeginCapture)(void *, int);
    hipError_t (*StreamEndCapture)(void *, void **);
    hipError_t (*GraphInstantiate)(void **, void *, void **, char *, size_t);
    hipError_t (*GraphLaunch)(void *, void *);
    hipError_t (*GraphDestroy)(void *);
    hipError_t (*GraphExecDestroy)(void *);
    hipError_t (*RtcCreate)(void **, const char *, const char *, int, const char **, const char **);
    hipError_t (*RtcCompile)(void *, int, const char **);
    hipError_t (*RtcLogSize)(void *, size_t *);
    hipError_t (*RtcLog)(void *, char *);
    hipError_t (*RtcCodeSize)(void *, size_t *);
    hipError_t (*RtcCode)(void *, char *);
    hipError_t (*RtcDestroy)(void **);
} G;

static __thread int tl_dev = -1;
static __thread int tl_err;
static void note_err(const char *site, hipError_t r) {
    if (r == 0) return;
    tl_err = r;
    static __thread int logged[8192];
    if ((unsigned)r < sizeof(logged) / sizeof(logged[0]) && logged[r]) return;
    if ((unsigned)r < sizeof(logged) / sizeof(logged[0])) logged[r] = 1;
    fprintf(stderr, "zn: hip: %s: hipError_t %d\n", site, r);
}
static void bind(void) {
    if (G.ready && tl_dev != G.dev && G.SetDevice && G.SetDevice(G.dev) == 0) tl_dev = G.dev;
}
int zinc_hip_last_error(void) {
    bind();
    return tl_err;
}
void zinc_hip_clear_last_error(void) { tl_err = 0; }

static void *open_first(const char *env, const char *const *names) {
    const char *e = getenv(env);
    void *h = e && *e ? dlopen(e, RTLD_NOW | RTLD_GLOBAL) : NULL;
    for (int i = 0; !h && names[i]; i++) h = dlopen(names[i], RTLD_NOW | RTLD_GLOBAL);
    return h;
}

static bool load_libs(void) {
    if (G.lib) return true;
    static const char *const rt[] = {"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "/opt/rocm/lib/libamdhip64.so", NULL};
    static const char *const rc[] = {"libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6", "/opt/rocm/lib/libhiprtc.so", NULL};
    void *l = open_first("ZINC_HIP_LIB", rt);
    if (!l) return false;
#define S(f, n) G.f = dlsym(l, n)
    S(Init, "hipInit"); S(GetDeviceCount, "hipGetDeviceCount"); S(SetDevice, "hipSetDevice");
    S(GetProps, "hipGetDevicePropertiesR0600"); S(MemGetInfo, "hipMemGetInfo"); S(Malloc, "hipMalloc"); S(Free, "hipFree");
    S(HtoD, "hipMemcpyHtoD"); S(HtoDA, "hipMemcpyHtoDAsync"); S(DtoH, "hipMemcpyDtoH"); S(DtoHA, "hipMemcpyDtoHAsync");
    S(DtoDA, "hipMemcpyDtoDAsync"); S(StreamCreate, "hipStreamCreateWithFlags"); S(StreamDestroy, "hipStreamDestroy");
    S(StreamSync, "hipStreamSynchronize"); S(StreamQuery, "hipStreamQuery"); S(EventQuery, "hipEventQuery");
    S(EventCreate, "hipEventCreateWithFlags"); S(EventDestroy, "hipEventDestroy"); S(EventRecord, "hipEventRecord");
    S(EventSync, "hipEventSynchronize"); S(EventElapsed, "hipEventElapsedTime"); S(StreamWaitEvent, "hipStreamWaitEvent");
    S(HostRegister, "hipHostRegister"); S(HostUnregister, "hipHostUnregister"); S(HostMalloc, "hipHostMalloc");
    S(HostFree, "hipHostFree"); S(HostDevPtr, "hipHostGetDevicePointer"); S(ModLoad, "hipModuleLoadData");
    S(ModUnload, "hipModuleUnload"); S(ModFunc, "hipModuleGetFunction"); S(Launch, "hipModuleLaunchKernel");
    S(StreamBeginCapture, "hipStreamBeginCapture"); S(StreamEndCapture, "hipStreamEndCapture");
    S(GraphInstantiate, "hipGraphInstantiate"); S(GraphLaunch, "hipGraphLaunch");
    S(GraphDestroy, "hipGraphDestroy"); S(GraphExecDestroy, "hipGraphExecDestroy");
#undef S
    if (!G.Init || !G.GetDeviceCount || !G.SetDevice || !G.GetProps || !G.MemGetInfo || !G.Malloc || !G.Launch || !G.ModLoad) {
        dlclose(l);
        memset(&G, 0, sizeof G);
        return false;
    }
    G.lib = l;
    void *r = open_first("ZINC_HIPRTC_LIB", rc);
    if (r) {
#define S(f, n) G.f = dlsym(r, n)
        S(RtcCreate, "hiprtcCreateProgram"); S(RtcCompile, "hiprtcCompileProgram"); S(RtcLogSize, "hiprtcGetProgramLogSize");
        S(RtcLog, "hiprtcGetProgramLog"); S(RtcCodeSize, "hiprtcGetCodeSize"); S(RtcCode, "hiprtcGetCode");
        S(RtcDestroy, "hiprtcDestroyProgram");
#undef S
        G.rtc = r;
    }
    return true;
}

// Properties of device d (hipSetDevice first): false if not an RDNA-class wave32 gfx part.
static bool probe(int d) {
    char *b = calloc(1, P_BUF);
    if (!b) return false;
    bool ok = G.SetDevice(d) == 0 && G.GetProps(b, d) == 0;
    if (ok) {
        const char *a = b + P_ARCH;
        int warp = *(int *)(b + P_WARP);
        snprintf(G.name, sizeof G.name, "%s", b);
        snprintf(G.arch, sizeof G.arch, "%.*s", (int)strcspn(a, ":"), a);
        G.warp = warp;
        G.total = *(size_t *)(b + P_TOTAL);
        G.cus = *(int *)(b + P_MPS);
        if (strncmp(a, "gfx", 3) != 0) snprintf(G.err, sizeof G.err, "HIP device %d reports no gfx arch", d), ok = false;
        else if (warp != 32) snprintf(G.err, sizeof G.err, "%s is wave%d: only wave32 (RDNA2/3/4) is supported", G.arch, warp), ok = false;
    }
    free(b);
    return ok;
}

bool zinc_hip_init(int ordinal) {
    if (ordinal < 0 || ordinal >= MAXDEV) return false;
    G.err[0] = 0;
    if (!load_libs()) return snprintf(G.err, sizeof G.err, "libamdhip64 not found"), false;
    int n = 0;
    if (!G.ready && (G.Init(0) != 0 || G.GetDeviceCount(&n) != 0 || n <= 0)) return snprintf(G.err, sizeof G.err, "no HIP device"), false;
    if (!G.ready) G.ndev = n;
    if (ordinal >= G.ndev || !probe(ordinal)) return false;
    G.dev = ordinal;
    tl_dev = ordinal;
    G.ready = true;
    return true;
}

const char *zinc_hip_status(void) { return G.err; }
const char *zinc_hip_arch(void) { return G.arch; }
int zinc_hip_device_count(void) { return G.ready || zinc_hip_init(0) ? G.ndev : 0; }
bool zinc_hip_set_device(int o) { return zinc_hip_init(o); }
void zinc_hip_shutdown(void) { G.ready = false; tl_dev = -1; } // the runtime stays loaded

bool zinc_hip_mem_info(uint64_t *out_free, uint64_t *out_total) {
    bind();
    size_t f = 0, t = 0;
    if (!G.ready) return false;
    hipError_t r = G.MemGetInfo(&f, &t);
    if (r != 0) {
        note_err("mem_info", r);
        return false;
    }
    if (out_free) *out_free = f;
    if (out_total) *out_total = t;
    return true;
}

bool zinc_hip_dev_info(ZincDevInfo *out) {
    bind();
    if (!G.ready || !out) return false;
    memset(out, 0, sizeof *out);
    snprintf(out->name, sizeof out->name, "%s", G.name);
    zinc_hip_mem_info(&out->vram_free, &out->vram_total);
    out->warp_size = G.warp;
    out->sm_count = G.cus;
    out->cc_major = atoi(G.arch + 3) / 100; // gfx1100 -> 11 (gfx1030 -> 10)
    out->cc_minor = atoi(G.arch + 3) % 100;
    out->has_int8_dot = true;
    out->has_fp16_mma = out->cc_major >= 11;
    return true;
}

ZincDevPtr zinc_hip_buf_alloc(size_t bytes) {
    bind();
    void *p = NULL;
    if (!G.ready || !bytes) return 0;
    hipError_t r = G.Malloc(&p, bytes);
    if (r != 0) {
        if (r != 2) note_err("buf_alloc", r);
        else tl_err = r;
        return 0;
    }
    return (ZincDevPtr)p;
}
void zinc_hip_buf_free(ZincDevPtr p) { bind(); if (G.ready && p) G.Free((void *)p); }

bool zinc_hip_buf_upload(ZincDevPtr dst, const void *src, size_t n, ZincStream s) {
    bind();
    if (!G.ready) return false;
    hipError_t r = s ? G.HtoDA((void *)dst, src, n, s) : G.HtoD((void *)dst, src, n);
    if (r != 0) note_err("buf_upload", r);
    return r == 0;
}
bool zinc_hip_buf_download(void *dst, ZincDevPtr src, size_t n, ZincStream s) {
    bind();
    if (!G.ready) return false;
    hipError_t r = s ? G.DtoHA(dst, (void *)src, n, s) : G.DtoH(dst, (void *)src, n);
    if (r != 0) note_err("buf_download", r);
    return r == 0;
}
bool zinc_hip_buf_copy(ZincDevPtr dst, ZincDevPtr src, size_t n, ZincStream s) {
    bind();
    if (!G.ready) return false;
    hipError_t r = G.DtoDA((void *)dst, (void *)src, n, s);
    if (r != 0) note_err("buf_copy", r);
    return r == 0;
}

ZincStream zinc_hip_stream_create(void) {
    bind();
    void *s = NULL;
    return G.ready && G.StreamCreate(&s, 1 /* hipStreamNonBlocking */) == 0 ? s : NULL;
}
void zinc_hip_stream_destroy(ZincStream s) { bind(); if (G.ready && s) G.StreamDestroy(s); }

static double mono_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static double wait_limit_s(void) { // ZINC_GPU_TIMEOUT_S, as cuda_hal.c (default 30)
    static double limit = -1;
    if (limit < 0) {
        const char *v = getenv("ZINC_GPU_TIMEOUT_S");
        limit = v ? atof(v) : 30.0;
        if (limit <= 0) limit = 1e18;
    }
    return limit;
}
// Spin 2 ms, then nap; 600 is hipErrorNotReady.
static bool wait_done(const char *site, hipError_t (*query)(void *), void *h) {
    double t0 = mono_s();
    for (unsigned spins = 0;; spins++) {
        hipError_t r = query(h);
        if (r == 0) return true;
        if (r == 600) {
            if ((spins % 64) == 0) {
                double t = mono_s() - t0;
                if (t < 2e-3) continue;
                struct timespec nap = {0, 20000};
                nanosleep(&nap, NULL);
                if (t > wait_limit_s()) {
                    note_err(site, 719);
                    return false;
                }
            }
            continue;
        }
        note_err(site, r);
        return false;
    }
}
bool zinc_hip_stream_sync(ZincStream s) { bind(); return G.ready && wait_done("stream_sync", G.StreamQuery, s); }

bool zinc_hip_wait_flag(const volatile uint32_t *f, ZincStream s) {
    bind();
    if (!G.ready) return false;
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
            nanosleep(&nap, NULL);
        } else if (t - tq < 20e-6) continue;
        tq = t;
        hipError_t r = G.StreamQuery(s);
        if (r == 0) {
            for (int i = 0; i < 1000 && !*f; i++) {}
            return *f != 0;
        }
        if (r != 600 || t > wait_limit_s()) return false;
    }
}

ZincEvent zinc_hip_event_create(void) { bind(); void *e = NULL; return G.ready && G.EventCreate(&e, 2 /* DisableTiming */) == 0 ? e : NULL; }
ZincEvent zinc_hip_event_create_timed(void) { bind(); void *e = NULL; return G.ready && G.EventCreate(&e, 0) == 0 ? e : NULL; }
bool zinc_hip_event_elapsed(ZincEvent a, ZincEvent b, float *ms) { bind(); return G.ready && G.EventElapsed(ms, a, b) == 0; }
void zinc_hip_event_destroy(ZincEvent e) { bind(); if (G.ready && e) G.EventDestroy(e); }
bool zinc_hip_event_record(ZincEvent e, ZincStream s) { bind(); return G.ready && G.EventRecord(e, s) == 0; }
bool zinc_hip_event_sync(ZincEvent e) { bind(); return G.ready && wait_done("event_sync", G.EventQuery, e); }
bool zinc_hip_stream_wait_event(ZincStream s, ZincEvent e) { bind(); return G.ready && G.StreamWaitEvent(s, e, 0) == 0; }

bool zinc_hip_host_register(void *p, size_t n) {
    bind();
    return G.ready && (G.HostRegister(p, n, 0x08 /* ReadOnly */) == 0 || G.HostRegister(p, n, 0) == 0);
}
void zinc_hip_host_unregister(void *p) { bind(); if (G.ready && p) G.HostUnregister(p); }

bool zinc_hip_host_ring_alloc(size_t n, ZincHostRing *out) {
    bind();
    void *hp = NULL, *dp = NULL;
    if (!G.ready || !out || G.HostMalloc(&hp, n, 3 /* Portable | Mapped */) != 0) return false;
    if (G.HostDevPtr(&dp, hp, 0) != 0) return G.HostFree(hp), false;
    memset(hp, 0, n);
    out->host_ptr = hp;
    out->dev_ptr = (ZincDevPtr)dp;
    out->bytes = n;
    return true;
}
void zinc_hip_host_ring_free(ZincHostRing *r) {
    bind();
    if (G.ready && r && r->host_ptr) G.HostFree(r->host_ptr), memset(r, 0, sizeof *r);
}

// ---- kernels: hipRTC from source, cached as code objects ----
static uint64_t fnv(uint64_t h, const char *s) {
    for (; *s; s++) h = (h ^ (unsigned char)*s) * 0x100000001b3ull;
    return h;
}

// $ZINC_HIP_CACHE, else ~/.zinc/cache/hip, then /<arch>/<key>.co
static bool cache_path(char *out, size_t n, uint64_t key) {
    const char *c = getenv("ZINC_HIP_CACHE"), *h = getenv("HOME");
    char root[512];
    if (c && *c) snprintf(root, sizeof root, "%s", c);
    else if (h && *h) snprintf(root, sizeof root, "%s/.zinc/cache/hip", h);
    else return false;
    snprintf(out, n, "%s/%s/%016llx.co", root, G.arch, (unsigned long long)key);
    return true;
}
static void mkdirs(char *path) { // path's directories, not its last component
    for (char *p = path + 1; *p; p++)
        if (*p == '/') { *p = 0; mkdir(path, 0777); *p = '/'; }
}
static char *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long l = ftell(f);
    rewind(f);
    char *b = l > 0 ? malloc(l + 1) : NULL; // NUL-terminated: PTX text loads too
    if (b && fread(b, 1, l, f) != (size_t)l) free(b), b = NULL;
    if (b) b[l] = 0;
    fclose(f);
    *n = b ? l : 0;
    return b;
}

static char *compile(const char *src, int nh, const char **names, const char **texts, size_t *n) {
    if (!G.rtc || !G.RtcCreate) return snprintf(G.err, sizeof G.err, "libhiprtc not found"), NULL;
    void *p = NULL;
    if (G.RtcCreate(&p, src, "zinc.cu", nh, texts, names) != 0) return NULL;
    char arch[96];
    snprintf(arch, sizeof arch, "--offload-arch=%s", G.arch);
    const char *opts[] = {arch, "-O3", "-DZINC_HIP=1", "-DOCML_BASIC_ROUNDED_OPERATIONS=1"};
    char *code = NULL;
    if (G.RtcCompile(p, 4, opts) == 0 && G.RtcCodeSize(p, n) == 0 && (code = malloc(*n)) && G.RtcCode(p, code) != 0) free(code), code = NULL;
    if (!code && G.RtcLogSize) {
        size_t ls = 0;
        G.RtcLogSize(p, &ls);
        char *log = ls ? calloc(1, ls + 1) : NULL;
        if (log && G.RtcLog(p, log) == 0) fprintf(stderr, "zn: hipRTC failed:\n%.4000s\n", log);
        free(log);
    }
    G.RtcDestroy(&p);
    return code;
}

// Load the module for `src` (+ headers by name): from the cache if present, else compile it.
ZincModule zinc_hip_load_source(const char *src, int nh, const char **names, const char **texts) {
    bind();
    void *mod = NULL;
    if (!G.ready || !src) return NULL;
    uint64_t key = fnv(0xcbf29ce484222325ull, G.arch);
    key = fnv(key, "hipRTC-O3-3");
    key = fnv(key, src);
    for (int i = 0; i < nh; i++) key = fnv(fnv(key, names[i]), texts[i]);
    char path[1024];
    size_t n = 0;
    if (cache_path(path, sizeof path, key)) {
        char *co = slurp(path, &n);
        if (co && G.ModLoad(&mod, co) == 0) return free(co), mod;
        free(co);
    }
    char *co = compile(src, nh, names, texts, &n);
    if (!co) return NULL;
    if (G.ModLoad(&mod, co) != 0) mod = NULL;
    else if (cache_path(path, sizeof path, key)) {
        char tmp[1100];
        snprintf(tmp, sizeof tmp, "%s.%d", path, getpid());
        mkdirs(path);
        FILE *f = fopen(tmp, "wb");
        if (f) {
            bool ok = fwrite(co, 1, n, f) == n;
            ok = fclose(f) == 0 && ok;
            if (!ok || rename(tmp, path) != 0) unlink(tmp);
        }
    }
    free(co);
    return mod;
}

ZincModule zinc_hip_load_ptx(const char *src) { return zinc_hip_load_source(src, 0, NULL, NULL); }
void zinc_hip_unload_module(ZincModule m) { bind(); if (G.ready && m) G.ModUnload(m); }
ZincFunc zinc_hip_get_func(ZincModule m, const char *name) {
    bind();
    void *f = NULL;
    return G.ready && m && name && G.ModFunc(&f, m, name) == 0 ? f : NULL;
}
bool zinc_hip_launch(ZincFunc fn, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
                     uint32_t smem, ZincStream s, void **params) {
    bind();
    return G.ready && fn && G.Launch(fn, gx, gy, gz, bx, by, bz, smem, s, params, NULL) == 0;
}

// HIP graphs: record a stream's launches once, replay them with one call.
bool zinc_hip_graphs_available(void) {
    bind();
    const char *ng = getenv("ZINC_HIP_NO_GRAPHS");
    if (ng && *ng && strcmp(ng, "0") != 0) return false;
    return G.ready && G.StreamBeginCapture && G.StreamEndCapture && G.GraphInstantiate && G.GraphLaunch && G.GraphDestroy && G.GraphExecDestroy;
}
bool zinc_hip_capture_begin(ZincStream s) {
    bind();
    return zinc_hip_graphs_available() && G.StreamBeginCapture(s, 2 /* hipStreamCaptureModeRelaxed */) == 0;
}
bool zinc_hip_capture_end(ZincStream s, void **e) {
    bind();
    *e = NULL;
    void *graph = NULL;
    if (!zinc_hip_graphs_available() || G.StreamEndCapture(s, &graph) != 0 || !graph) return false;
    bool ok = G.GraphInstantiate(e, graph, NULL, NULL, 0) == 0;
    G.GraphDestroy(graph);
    return ok;
}
bool zinc_hip_graph_launch(void *e, ZincStream s) {
    bind();
    if (!G.ready || !e || !G.GraphLaunch) return false;
    hipError_t r = G.GraphLaunch(e, s);
    if (r != 0) note_err("graph_launch", r);
    return r == 0;
}
void zinc_hip_graph_destroy(void *e) {
    bind();
    if (G.ready && e && G.GraphExecDestroy) G.GraphExecDestroy(e);
}
// Not offered on HIP yet: virtual memory (the engine runs without it).
size_t zinc_hip_vmm_granularity(void) { return 0; }
ZincDevPtr zinc_hip_va_reserve(size_t n) { (void)n; return 0; }
void zinc_hip_va_free(ZincDevPtr p, size_t n) { (void)p; (void)n; }
uint64_t zinc_hip_vmm_map(ZincDevPtr p, size_t n) { (void)p; (void)n; return 0; }
void zinc_hip_vmm_unmap(ZincDevPtr p, size_t n, uint64_t h) { (void)p; (void)n; (void)h; }

// ---- device probe for pool.zig (any gfx part, wave32 or not) ----
typedef struct {
    char name[128];
    uint64_t vram_total, vram_free;
    int cc_major, cc_minor, cu_count, warp_size;
} ZincRocmDev;

int zinc_rocm_device_count(void) {
    int n = 0;
    return load_libs() && G.Init(0) == 0 && G.GetDeviceCount(&n) == 0 && n > 0 ? n : 0;
}

bool zinc_rocm_device_info(int ordinal, ZincRocmDev *out) {
    if (!out || !load_libs()) return false;
    memset(out, 0, sizeof *out);
    char *b = calloc(1, P_BUF);
    bool ok = b && G.SetDevice(ordinal) == 0 && G.GetProps(b, ordinal) == 0;
    if (ok) {
        size_t f = 0, t = *(size_t *)(b + P_TOTAL);
        G.MemGetInfo(&f, &t);
        snprintf(out->name, sizeof out->name, "%s", b);
        out->vram_total = t;
        out->vram_free = f;
        out->cc_major = *(int *)(b + P_MAJOR);
        out->cc_minor = *(int *)(b + P_MINOR);
        out->cu_count = *(int *)(b + P_MPS);
        out->warp_size = *(int *)(b + P_WARP);
    }
    free(b);
    return ok;
}
