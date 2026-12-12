/* Apple GPU backend: Metal through the Objective-C runtime (dlopen + objc_msgSend, each call
 * cast to its exact prototype), so no SDK headers or frameworks at link time and it builds
 * from Linux. Unified memory: a device pointer is the CPU address of a shared MTLBuffer (or
 * of host memory wrapped without a copy); a launch finds each pointer's buffer and offset.
 * A stream is a command queue with one open command buffer and compute encoder. */
#if defined(__APPLE__)
#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef void *id;
typedef void *SEL;
typedef unsigned long NSUInteger;
typedef struct { NSUInteger w, h, d; } MTLSize;
typedef uint64_t DevPtr;

static void *msg; /* objc_msgSend */
static SEL (*sel_)(const char *);
static id (*cls_)(const char *);
static void *(*pool_push)(void);
static void (*pool_pop)(void *);

#define S(n) sel_(n)
#define M0(R, o, n) ((R(*)(id, SEL))msg)((id)(o), S(n))
#define M1(R, o, n, T1, a) ((R(*)(id, SEL, T1))msg)((id)(o), S(n), a)
#define M2(R, o, n, T1, a, T2, b) ((R(*)(id, SEL, T1, T2))msg)((id)(o), S(n), a, b)
#define M3(R, o, n, T1, a, T2, b, T3, c) ((R(*)(id, SEL, T1, T2, T3))msg)((id)(o), S(n), a, b, c)
#define M4(R, o, n, T1, a, T2, b, T3, c, T4, d) ((R(*)(id, SEL, T1, T2, T3, T4))msg)((id)(o), S(n), a, b, c, d)
#define M5(R, o, n, T1, a, T2, b, T3, c, T4, d, T5, e) ((R(*)(id, SEL, T1, T2, T3, T4, T5))msg)((id)(o), S(n), a, b, c, d, e)

static id dev;
static NSUInteger max_buf;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

static id nsstr(const char *s) { return M1(id, cls_("NSString"), "stringWithUTF8String:", const char *, s); }
static const char *cstr(id s) { return s ? M0(const char *, s, "UTF8String") : ""; }
static void say_err(const char *what, id err) {
    fprintf(stderr, "zn: Metal %s: %s\n", what, err ? cstr(M0(id, err, "localizedDescription")) : "(no detail)");
}

/* ---- buffers: sorted by base; a pointer resolves to the last base at or below it ---- */
typedef struct { uintptr_t base; size_t len; id buf; uintptr_t tag; bool owned; } Buf;
static Buf *bufs;
static size_t nbufs, capbufs;

static void add_buf(uintptr_t base, size_t len, id buf, uintptr_t tag, bool owned) {
    if (nbufs == capbufs) {
        capbufs = capbufs ? 2 * capbufs : 64;
        bufs = realloc(bufs, capbufs * sizeof *bufs);
    }
    size_t i = nbufs;
    while (i > 0 && bufs[i - 1].base > base) bufs[i] = bufs[i - 1], i--;
    bufs[i] = (Buf){ base, len, buf, tag, owned };
    nbufs++;
}

static bool find(uintptr_t p, id *buf, size_t *off) {
    size_t lo = 0, hi = nbufs;
    while (lo < hi) { /* first base > p */
        size_t m = (lo + hi) / 2;
        if (bufs[m].base <= p) lo = m + 1; else hi = m;
    }
    for (size_t i = lo; i-- > 0;) /* overlapping wraps: the nearest base that contains p */
        if (p < bufs[i].base + bufs[i].len) {
            *buf = bufs[i].buf, *off = p - bufs[i].base;
            return true;
        }
    return false;
}

static void drop_where(uintptr_t key, bool by_tag) {
    size_t j = 0;
    for (size_t i = 0; i < nbufs; i++) {
        if ((by_tag ? bufs[i].tag : bufs[i].base) == key && (by_tag || bufs[i].owned)) M0(void, bufs[i].buf, "release");
        else bufs[j++] = bufs[i];
    }
    nbufs = j;
}

/* ---- streams ---- */
typedef struct { id q, cb, enc, last; int n; } Stream;
static Stream *def;

static Stream *st(void *s) { return s ? (Stream *)s : def; }

static void end_enc(Stream *s) {
    if (s->enc) {
        M0(void, s->enc, "endEncoding");
        M0(void, s->enc, "release");
        s->enc = 0;
    }
}

/* commit the open command buffer (no wait); it becomes s->last */
static void flush(Stream *s) {
    end_enc(s);
    if (!s->cb) return;
    M0(void, s->cb, "commit");
    if (s->last) M0(void, s->last, "release");
    s->last = s->cb, s->cb = 0, s->n = 0;
}

static id open_cb(Stream *s) {
    if (!s->cb) {
        void *p = pool_push();
        s->cb = M0(id, M0(id, s->q, "commandBuffer"), "retain");
        pool_pop(p);
    }
    return s->cb;
}

static id compute(Stream *s) {
    if (!s->enc) {
        void *p = pool_push();
        s->enc = M0(id, M0(id, open_cb(s), "computeCommandEncoder"), "retain");
        pool_pop(p);
    }
    return s->enc;
}

static bool wait_cb(id cb) {
    if (!cb) return true;
    M0(void, cb, "waitUntilCompleted");
    if (M0(NSUInteger, cb, "status") == 5) { /* MTLCommandBufferStatusError */
        say_err("command buffer failed", M0(id, cb, "error"));
        return false;
    }
    return true;
}

bool zinc_mtl_stream_sync(void *sp) {
    if (!dev) return false;
    Stream *s = st(sp);
    flush(s);
    return wait_cb(s->last);
}

void *zinc_mtl_stream_create(void) {
    if (!dev) return 0;
    Stream *s = calloc(1, sizeof *s);
    s->q = M0(id, dev, "newCommandQueue");
    return s;
}

void zinc_mtl_stream_destroy(void *sp) {
    Stream *s = sp;
    if (!s || s == def) return;
    zinc_mtl_stream_sync(s);
    if (s->last) M0(void, s->last, "release");
    M0(void, s->q, "release");
    free(s);
}

/* ---- device ---- */
bool zinc_mtl_init(int ordinal) {
    if (dev) return ordinal == 0;
    void *objc = dlopen("/usr/lib/libobjc.A.dylib", RTLD_NOW);
    void *mtl = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_NOW);
    dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", RTLD_NOW);
    dlopen("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", RTLD_NOW); /* CLI tools need it for a device */
    if (!objc || !mtl || ordinal != 0) return false;
    msg = dlsym(objc, "objc_msgSend");
    sel_ = (SEL(*)(const char *))dlsym(objc, "sel_registerName");
    cls_ = (id(*)(const char *))dlsym(objc, "objc_getClass");
    pool_push = (void *(*)(void))dlsym(objc, "objc_autoreleasePoolPush");
    pool_pop = (void (*)(void *))dlsym(objc, "objc_autoreleasePoolPop");
    id (*create)(void) = (id(*)(void))dlsym(mtl, "MTLCreateSystemDefaultDevice");
    if (!msg || !sel_ || !cls_ || !pool_push || !pool_pop || !create) return false;
    dev = create();
    if (!dev) return false;
    max_buf = M0(NSUInteger, dev, "maxBufferLength");
    def = zinc_mtl_stream_create();
    return true;
}

int zinc_mtl_device_count(void) { return zinc_mtl_init(0) ? 1 : 0; }
bool zinc_mtl_set_device(int ordinal) { return dev && ordinal == 0; }
void zinc_mtl_shutdown(void) {} /* the device lives as long as the process */

typedef struct {
    char name[128];
    uint64_t vram_total, vram_free;
    int cc_major, cc_minor, sm_count, warp_size;
    bool has_int8_dot, has_fp16_mma;
    uint32_t mem_clock_khz, mem_bus_bits; /* 0: unknown */
} DevInfo;

bool zinc_mtl_mem_info(uint64_t *free_, uint64_t *total) {
    if (!dev) return false;
    uint64_t t = M0(uint64_t, dev, "recommendedMaxWorkingSetSize"), used = M0(NSUInteger, dev, "currentAllocatedSize");
    *total = t, *free_ = t > used ? t - used : 0;
    return true;
}

bool zinc_mtl_dev_info(DevInfo *o) {
    if (!dev) return false;
    memset(o, 0, sizeof *o);
    void *p = pool_push();
    snprintf(o->name, sizeof o->name, "%s", cstr(M0(id, dev, "name")));
    pool_pop(p);
    zinc_mtl_mem_info(&o->vram_free, &o->vram_total);
    for (int f = 1012; f >= 1001; f--) /* MTLGPUFamilyApple1 + n */
        if (M1(bool, dev, "supportsFamily:", NSUInteger, (NSUInteger)f)) {
            o->cc_major = f - 1000;
            break;
        }
    o->warp_size = 32, o->has_int8_dot = true, o->has_fp16_mma = o->cc_major >= 7;
    return true;
}

/* largest buffer, unified memory (0/1) */
void zinc_mtl_limits(uint64_t *max_buffer, bool *unified) {
    *max_buffer = dev ? max_buf : 0;
    *unified = dev && M0(bool, dev, "hasUnifiedMemory");
}

DevPtr zinc_mtl_buf_alloc(size_t bytes) {
    if (!dev || bytes == 0) return 0;
    id b = M2(id, dev, "newBufferWithLength:options:", NSUInteger, bytes, NSUInteger, 0); /* shared */
    if (!b) return 0;
    uintptr_t p = (uintptr_t)M0(void *, b, "contents");
    pthread_mutex_lock(&mu);
    add_buf(p, bytes, b, p, true);
    pthread_mutex_unlock(&mu);
    return p;
}

void zinc_mtl_buf_free(DevPtr p) {
    if (!p) return;
    pthread_mutex_lock(&mu);
    drop_where(p, false);
    pthread_mutex_unlock(&mu);
}

/* host <-> "device": the same memory; wait for queued work first so order holds */
bool zinc_mtl_buf_upload(DevPtr dst, const void *src, size_t n, void *s) {
    if (!zinc_mtl_stream_sync(s)) return false;
    memcpy((void *)dst, src, n);
    return true;
}
bool zinc_mtl_buf_download(void *dst, DevPtr src, size_t n, void *s) {
    if (!zinc_mtl_stream_sync(s)) return false;
    memcpy(dst, (const void *)src, n);
    return true;
}

bool zinc_mtl_buf_copy(DevPtr dst, DevPtr src, size_t n, void *sp) {
    if (!dev) return false;
    id db, sb;
    size_t doff, soff;
    pthread_mutex_lock(&mu);
    bool ok = find(dst, &db, &doff) && find(src, &sb, &soff);
    pthread_mutex_unlock(&mu);
    if (!ok) return false;
    Stream *s = st(sp);
    end_enc(s);
    void *p = pool_push();
    id blit = M0(id, open_cb(s), "blitCommandEncoder");
    M5(void, blit, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", id, sb, NSUInteger, soff, id, db, NSUInteger, doff, NSUInteger, n);
    M0(void, blit, "endEncoding");
    pool_pop(p);
    return true;
}

/* Wrap host memory (page-rounded) in no-copy buffers, at most maxBufferLength each, cut
 * every max - 256 MiB so any access under 256 MiB from a start falls in one buffer. */
bool zinc_mtl_host_register(void *ptr, size_t bytes) {
    if (!dev || !bytes) return false;
    size_t pg = (size_t)getpagesize(), ov = (size_t)256 << 20;
    uintptr_t lo = (uintptr_t)ptr & ~(pg - 1), hi = ((uintptr_t)ptr + bytes + pg - 1) & ~(pg - 1);
    size_t step = max_buf > 2 * ov ? (max_buf - ov) & ~(pg - 1) : max_buf & ~(pg - 1);
    bool ok = true;
    pthread_mutex_lock(&mu);
    for (uintptr_t at = lo; at < hi && ok; at += step) {
        size_t len = hi - at < max_buf ? hi - at : max_buf & ~(pg - 1);
        id b = M4(id, dev, "newBufferWithBytesNoCopy:length:options:deallocator:", void *, (void *)at, NSUInteger, len, NSUInteger, 0, void *, 0);
        if (b) add_buf(at, len, b, (uintptr_t)ptr, false); else ok = false;
        if (at + len >= hi) break;
    }
    if (!ok) drop_where((uintptr_t)ptr, true);
    pthread_mutex_unlock(&mu);
    return ok;
}

void zinc_mtl_host_unregister(void *ptr) {
    pthread_mutex_lock(&mu);
    drop_where((uintptr_t)ptr, true);
    pthread_mutex_unlock(&mu);
}

typedef struct { void *host_ptr; DevPtr dev_ptr; size_t bytes; } Ring;
bool zinc_mtl_host_ring_alloc(size_t bytes, Ring *r) {
    DevPtr p = zinc_mtl_buf_alloc(bytes);
    if (!p) return false;
    r->host_ptr = (void *)p, r->dev_ptr = p, r->bytes = bytes;
    return true;
}
void zinc_mtl_host_ring_free(Ring *r) {
    zinc_mtl_buf_free(r->dev_ptr);
    memset(r, 0, sizeof *r);
}

/* ---- events: the command buffer that was open when recorded ---- */
typedef struct { id cb; } Event;
void *zinc_mtl_event_create(void) { return calloc(1, sizeof(Event)); }
void zinc_mtl_event_destroy(void *e) {
    Event *ev = e;
    if (!ev) return;
    if (ev->cb) M0(void, ev->cb, "release");
    free(ev);
}
bool zinc_mtl_event_record(void *e, void *sp) {
    if (!dev || !e) return false;
    Stream *s = st(sp);
    Event *ev = e;
    flush(s);
    if (ev->cb) M0(void, ev->cb, "release");
    ev->cb = s->last ? M0(id, s->last, "retain") : 0;
    return true;
}
bool zinc_mtl_event_sync(void *e) { return e && wait_cb(((Event *)e)->cb); }
bool zinc_mtl_stream_wait_event(void *s, void *e) { /* across queues: wait here */
    (void)s;
    return zinc_mtl_event_sync(e);
}
bool zinc_mtl_event_elapsed(void *a, void *b, float *ms) {
    Event *x = a, *y = b;
    if (!x || !y || !x->cb || !y->cb) return false;
    *ms = (float)((M0(double, y->cb, "GPUEndTime") - M0(double, x->cb, "GPUEndTime")) * 1e3);
    return true;
}

/* ---- kernels: a library from MSL source; parameters read from each kernel's signature ---- */
typedef struct { id lib; char *src; } Module;
enum { MAXP = 24 };
typedef struct { id pso; int n; unsigned char size[MAXP]; bool ptr[MAXP]; } Func;

void *zinc_mtl_load_source(const char *src) {
    if (!dev) return 0;
    void *p = pool_push();
    id opts = M0(id, M0(id, cls_("MTLCompileOptions"), "alloc"), "init");
    M1(void, opts, "setFastMathEnabled:", bool, false);
    id err = 0;
    id lib = M3(id, dev, "newLibraryWithSource:options:error:", id, nsstr(src), id, opts, id *, &err);
    if (!lib) say_err("kernels did not compile", err);
    M0(void, opts, "release");
    pool_pop(p);
    if (!lib) return 0;
    Module *m = malloc(sizeof *m);
    m->lib = lib, m->src = strdup(src);
    return m;
}

void zinc_mtl_unload_module(void *mp) {
    Module *m = mp;
    if (!m) return;
    M0(void, m->lib, "release");
    free(m->src);
    free(m);
}

/* "kernel void NAME(": each [[buffer(i)]] parameter in order; '*' a pointer, ulong 8, else 4 */
static bool parse_params(const char *src, const char *name, Func *f) {
    char key[160];
    snprintf(key, sizeof key, "kernel void %s(", name);
    const char *at = strstr(src, key);
    if (!at) return false;
    at += strlen(key);
    f->n = 0;
    while (*at) {
        const char *end = at;
        int depth = 0;
        while (*end && !(depth == 0 && (*end == ',' || *end == ')'))) {
            if (*end == '(' || *end == '[') depth++;
            if (*end == ')' || *end == ']') depth--;
            end++;
        }
        size_t len = (size_t)(end - at);
        char arg[256];
        if (len >= sizeof arg) return false;
        memcpy(arg, at, len), arg[len] = 0;
        if (strstr(arg, "[[buffer(")) {
            if (f->n == MAXP) return false;
            bool p = strchr(arg, '*') != 0;
            f->ptr[f->n] = p;
            f->size[f->n] = p || strstr(arg, "ulong") ? 8 : 4;
            f->n++;
        }
        if (*end != ',') break;
        at = end + 1;
    }
    return true;
}

void *zinc_mtl_get_func(void *mp, const char *name) {
    Module *m = mp;
    if (!m) return 0;
    Func f = { 0 };
    if (!parse_params(m->src, name, &f)) return 0;
    void *p = pool_push();
    id fn = M1(id, m->lib, "newFunctionWithName:", id, nsstr(name));
    id err = 0;
    if (fn) f.pso = M2(id, dev, "newComputePipelineStateWithFunction:error:", id, fn, id *, &err);
    if (fn && !f.pso) say_err(name, err);
    if (fn) M0(void, fn, "release");
    pool_pop(p);
    if (!f.pso) return 0;
    Func *out = malloc(sizeof *out);
    *out = f;
    return out;
}

/* parameter sizes (for the engine's launch records) */
int zinc_mtl_param_sizes(void *fp, unsigned char *sizes) {
    Func *f = fp;
    if (!f) return -1;
    memcpy(sizes, f->size, (size_t)f->n);
    return f->n;
}

bool zinc_mtl_launch(void *fp, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned smem, void *sp, void **params) {
    Func *f = fp;
    if (!dev || !f) return false;
    if ((NSUInteger)bx * by * bz > M0(NSUInteger, f->pso, "maxTotalThreadsPerThreadgroup")) return false;
    Stream *s = st(sp);
    id enc = compute(s);
    M1(void, enc, "setComputePipelineState:", id, f->pso);
    for (int i = 0; i < f->n; i++) {
        if (f->ptr[i]) {
            uintptr_t v = (uintptr_t) * (const DevPtr *)params[i];
            id b = 0;
            size_t off = 0;
            pthread_mutex_lock(&mu);
            bool ok = v == 0 || find(v, &b, &off);
            pthread_mutex_unlock(&mu);
            if (!ok) {
                fprintf(stderr, "zn: Metal launch: parameter %d (%#lx) is not in a GPU buffer\n", i, (unsigned long)v);
                return false;
            }
            M3(void, enc, "setBuffer:offset:atIndex:", id, b, NSUInteger, off, NSUInteger, (NSUInteger)i);
        } else {
            M3(void, enc, "setBytes:length:atIndex:", const void *, params[i], NSUInteger, f->size[i], NSUInteger, (NSUInteger)i);
        }
    }
    if (smem) M2(void, enc, "setThreadgroupMemoryLength:atIndex:", NSUInteger, (smem + 15) & ~15u, NSUInteger, 0);
    MTLSize g = { gx, gy, gz }, b = { bx, by, bz };
    M2(void, enc, "dispatchThreadgroups:threadsPerThreadgroup:", MTLSize, g, MTLSize, b);
    if (++s->n >= 128) flush(s); /* keep the GPU fed; order holds within the queue */
    return true;
}
#endif
