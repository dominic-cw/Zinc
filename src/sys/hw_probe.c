#define _GNU_SOURCE
#include "hw_probe.h"

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#include <immintrin.h>
#endif
#include "sys/dl.h"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef _WIN32
#include "sys/hw_probe_win.h"
#else
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/statvfs.h>
#endif

#if defined(__APPLE__)
/* no THP, no affinity, no posix_fadvise / O_DIRECT, no pthread barriers */
#include <pthread/qos.h>
#define madvise(p, n, a) ((void)(p), (void)(n), -1)
#define posix_fadvise(fd, o, n, a) fcntl(fd, F_NOCACHE, 1)
#define POSIX_FADV_DONTNEED 0
#define O_DIRECT 0
typedef struct { pthread_mutex_t m; pthread_cond_t c; unsigned n, k, gen; } pthread_barrier_t;
static void pthread_barrier_init(pthread_barrier_t *b, void *attr, unsigned n) {
    (void)attr;
    pthread_mutex_init(&b->m, 0);
    pthread_cond_init(&b->c, 0);
    b->n = n, b->k = 0, b->gen = 0;
}
static void pthread_barrier_wait(pthread_barrier_t *b) {
    pthread_mutex_lock(&b->m);
    unsigned g = b->gen;
    if (++b->k == b->n) {
        b->k = 0, b->gen++;
        pthread_cond_broadcast(&b->c);
    } else
        while (g == b->gen) pthread_cond_wait(&b->c, &b->m);
    pthread_mutex_unlock(&b->m);
}
static void pthread_barrier_destroy(pthread_barrier_t *b) {
    pthread_mutex_destroy(&b->m);
    pthread_cond_destroy(&b->c);
}
#endif
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

double zinc_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#ifndef _WIN32 /* hw_probe_win.c */
void zinc_pin_thread_cpu(int cpu_id) {
#if defined(__APPLE__)
    (void)cpu_id; /* no affinity on macOS: ask for the performance cores instead */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}

bool zinc_set_high_priority(int target_nice, int *out_actual_nice) {
    bool ok = (setpriority(PRIO_PROCESS, 0, target_nice) == 0);
    errno = 0;
    if (out_actual_nice) *out_actual_nice = getpriority(PRIO_PROCESS, 0);
    return ok;
}

#endif

void zinc_probe_cpu_flags(ZincCpuFlags *out) {
    memset(out, 0, sizeof(*out));
#if defined(__x86_64__) || defined(__i386__)
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid(1, &a, &b, &c, &d)) out->has_f16c = (c & (1u << 29)) != 0;
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        out->has_avx512f     = (b & (1u << 16)) != 0;
        out->has_avx512bw    = (b & (1u << 30)) != 0;
        out->has_avx512vbmi2 = (c & (1u << 6))  != 0;
        out->has_gfni        = (c & (1u << 8))  != 0;
        out->has_avx512vnni  = (c & (1u << 11)) != 0;
    }
    if (__get_cpuid_count(7, 1, &a, &b, &c, &d)) out->has_avx512bf16 = (a & (1u << 5)) != 0;
#endif
}

#ifndef _WIN32 /* hw_probe_win.c */
void zinc_probe_hugepages(ZincHugepageProbe *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
    if (f) {
        char buf[128] = {0};
        if (fgets(buf, sizeof(buf), f)) {
            out->hugepage_2m_available = strstr(buf, "[always]") || strstr(buf, "[madvise]");
        }
        fclose(f);
    }
    constexpr size_t sz = 4ULL << 20;
    void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
        memset(p, 0x5A, sz);
        (void)madvise(p, sz, MADV_HUGEPAGE);
        out->madv_collapse_ok = (madvise(p, sz, MADV_COLLAPSE) == 0);
        munmap(p, sz);
    }
}

uint64_t zinc_free_bytes(const char *path) {
    struct statvfs st;
    return statvfs(path, &st) == 0 ? (uint64_t)st.f_bavail * (uint64_t)st.f_frsize : 0;
}

void zinc_probe_storage(ZincStorageProbe *out, bool run_bench) {
    memset(out, 0, sizeof(*out));
    struct statvfs st;
    if (statvfs(".", &st) == 0) out->disk_free_bytes = (uint64_t)st.f_bavail * (uint64_t)st.f_frsize;
    if (!run_bench) return;

    const char *path = ".zinc_nvme_probe.tmp";
    constexpr size_t total = 128ULL << 20, blk = 4ULL << 20;
    void *buf = nullptr;
    if (posix_memalign(&buf, 4096, blk) != 0 || !buf) return;
    memset(buf, 0xA5, blk);

    int wfd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (wfd < 0) { free(buf); return; }
    for (size_t off = 0; off < total; off += blk) {
        if (write(wfd, buf, blk) != (ssize_t)blk) { close(wfd); unlink(path); free(buf); return; }
    }
    fsync(wfd);
    posix_fadvise(wfd, 0, (off_t)total, POSIX_FADV_DONTNEED);
    close(wfd);

    int rfd = open(path, O_RDONLY | O_DIRECT);
    bool odirect = true;
#if defined(__APPLE__)
    if (rfd >= 0) fcntl(rfd, F_NOCACHE, 1);
#endif
    if (rfd < 0) {
        odirect = false;
        rfd = open(path, O_RDONLY);
        if (rfd >= 0) posix_fadvise(rfd, 0, (off_t)total, POSIX_FADV_DONTNEED);
    }
    if (rfd >= 0) {
        double t0 = zinc_now_sec();
        size_t got = 0;
        while (got < total) {
            ssize_t nr = read(rfd, buf, blk);
            if (nr <= 0) break;
            got += (size_t)nr;
        }
        double dt = zinc_now_sec() - t0;
        close(rfd);
        if (got == total && dt > 0.0) {
            out->nvme_read_gbs = ((double)got / dt) / 1e9;
            out->used_odirect = odirect;
        }
    }
    unlink(path);
    free(buf);
}

#endif

typedef struct {
    double *a;
    const double *b, *c;
    size_t s, e;
    int cpu, iters;
    pthread_barrier_t *bar;
    double triad_sec, read_sec, sink;
} DdrWorker;

static void *ddr_worker(void *arg) {
    DdrWorker *w = arg;
    zinc_pin_thread_cpu(w->cpu);
    for (size_t i = w->s; i < w->e; i++) w->a[i] = 0.0;
    pthread_barrier_wait(w->bar);

#if defined(__AVX512F__)
    __m512d vs = _mm512_set1_pd(3.0);
    for (size_t i = w->s; i + 8 <= w->e; i += 8) {
        _mm512_stream_pd(w->a + i, _mm512_fmadd_pd(vs, _mm512_loadu_pd(w->c + i), _mm512_loadu_pd(w->b + i)));
    }
    _mm_sfence();
    pthread_barrier_wait(w->bar);

    double t0 = zinc_now_sec();
    for (int it = 0; it < w->iters; it++) {
        for (size_t i = w->s; i + 8 <= w->e; i += 8) {
            _mm512_stream_pd(w->a + i, _mm512_fmadd_pd(vs, _mm512_loadu_pd(w->c + i), _mm512_loadu_pd(w->b + i)));
        }
        _mm_sfence();
        pthread_barrier_wait(w->bar);
    }
    w->triad_sec = zinc_now_sec() - t0;

    __m512d r0 = _mm512_setzero_pd(), r1 = _mm512_setzero_pd(), r2 = _mm512_setzero_pd(), r3 = _mm512_setzero_pd();
    pthread_barrier_wait(w->bar);
    double rt0 = zinc_now_sec();
    for (int it = 0; it < w->iters; it++) {
        for (size_t i = w->s; i + 32 <= w->e; i += 32) {
            r0 = _mm512_add_pd(r0, _mm512_loadu_pd(w->b + i));
            r1 = _mm512_add_pd(r1, _mm512_loadu_pd(w->b + i + 8));
            r2 = _mm512_add_pd(r2, _mm512_loadu_pd(w->b + i + 16));
            r3 = _mm512_add_pd(r3, _mm512_loadu_pd(w->b + i + 24));
        }
        for (size_t i = w->s; i + 32 <= w->e; i += 32) {
            r0 = _mm512_add_pd(r0, _mm512_loadu_pd(w->c + i));
            r1 = _mm512_add_pd(r1, _mm512_loadu_pd(w->c + i + 8));
            r2 = _mm512_add_pd(r2, _mm512_loadu_pd(w->c + i + 16));
            r3 = _mm512_add_pd(r3, _mm512_loadu_pd(w->c + i + 24));
        }
        pthread_barrier_wait(w->bar);
    }
    w->read_sec = zinc_now_sec() - rt0;

    double tmp[8];
    _mm512_storeu_pd(tmp, _mm512_add_pd(_mm512_add_pd(r0, r1), _mm512_add_pd(r2, r3)));
    w->sink = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
#elif defined(__AVX2__)
    __m256d vs = _mm256_set1_pd(3.0);
    for (size_t i = w->s; i + 4 <= w->e; i += 4) {
        _mm256_stream_pd(w->a + i, _mm256_add_pd(_mm256_mul_pd(vs, _mm256_loadu_pd(w->c + i)), _mm256_loadu_pd(w->b + i)));
    }
    _mm_sfence();
    pthread_barrier_wait(w->bar);

    double t0 = zinc_now_sec();
    for (int it = 0; it < w->iters; it++) {
        for (size_t i = w->s; i + 4 <= w->e; i += 4) {
            _mm256_stream_pd(w->a + i, _mm256_add_pd(_mm256_mul_pd(vs, _mm256_loadu_pd(w->c + i)), _mm256_loadu_pd(w->b + i)));
        }
        _mm_sfence();
        pthread_barrier_wait(w->bar);
    }
    w->triad_sec = zinc_now_sec() - t0;

    __m256d r0 = _mm256_setzero_pd(), r1 = _mm256_setzero_pd();
    pthread_barrier_wait(w->bar);
    double rt0 = zinc_now_sec();
    for (int it = 0; it < w->iters; it++) {
        for (size_t i = w->s; i + 8 <= w->e; i += 8) {
            r0 = _mm256_add_pd(r0, _mm256_loadu_pd(w->b + i));
            r1 = _mm256_add_pd(r1, _mm256_loadu_pd(w->b + i + 4));
        }
        for (size_t i = w->s; i + 8 <= w->e; i += 8) {
            r0 = _mm256_add_pd(r0, _mm256_loadu_pd(w->c + i));
            r1 = _mm256_add_pd(r1, _mm256_loadu_pd(w->c + i + 4));
        }
        pthread_barrier_wait(w->bar);
    }
    w->read_sec = zinc_now_sec() - rt0;

    double tmp[4];
    _mm256_storeu_pd(tmp, _mm256_add_pd(r0, r1));
    w->sink = tmp[0] + tmp[1] + tmp[2] + tmp[3];
#else
    for (size_t i = w->s; i < w->e; i++) w->a[i] = w->b[i] + 3.0 * w->c[i];
    pthread_barrier_wait(w->bar);

    double t0 = zinc_now_sec();
    for (int it = 0; it < w->iters; it++) {
        for (size_t i = w->s; i < w->e; i++) w->a[i] = w->b[i] + 3.0 * w->c[i];
        pthread_barrier_wait(w->bar);
    }
    w->triad_sec = zinc_now_sec() - t0;

    double acc = 0.0;
    pthread_barrier_wait(w->bar);
    double rt0 = zinc_now_sec();
    for (int it = 0; it < w->iters; it++) {
        for (size_t i = w->s; i < w->e; i++) acc += w->b[i] + w->c[i];
        pthread_barrier_wait(w->bar);
    }
    w->read_sec = zinc_now_sec() - rt0;
    w->sink = acc;
#endif
    return nullptr;
}

void zinc_bench_ddr(uint32_t nt, const int *cpu_ids, double *out_triad, double *out_read) {
    *out_triad = *out_read = 0.0;
    if (nt < 1) nt = 1;
    if (nt > 16) nt = 16;

    constexpr size_t bytes = 128ULL << 20, n = bytes / sizeof(double);
    constexpr int iters = 6;
    double *a = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    double *b = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    double *c = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (a == MAP_FAILED || b == MAP_FAILED || c == MAP_FAILED) {
        if (a != MAP_FAILED) munmap(a, bytes);
        if (b != MAP_FAILED) munmap(b, bytes);
        if (c != MAP_FAILED) munmap(c, bytes);
        return;
    }
    madvise(a, bytes, MADV_HUGEPAGE);
    madvise(b, bytes, MADV_HUGEPAGE);
    madvise(c, bytes, MADV_HUGEPAGE);
    for (size_t i = 0; i < n; i++) { b[i] = 1.0; c[i] = 2.0; }

    pthread_t tids[16];
    DdrWorker ws[16];
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, nullptr, nt);

    size_t chunk = ((n / nt) / 32) * 32;
    for (uint32_t t = 0; t < nt; t++) {
        ws[t] = (DdrWorker){ a, b, c, t * chunk, (t == nt - 1) ? n : (t + 1) * chunk, cpu_ids ? cpu_ids[t] : (int)t, iters, &bar, 0, 0, 0 };
        pthread_create(&tids[t], nullptr, ddr_worker, &ws[t]);
    }
    double mt = 0, mr = 0;
    volatile double sink = 0;
    for (uint32_t t = 0; t < nt; t++) {
        pthread_join(tids[t], nullptr);
        if (ws[t].triad_sec > mt) mt = ws[t].triad_sec;
        if (ws[t].read_sec  > mr) mr = ws[t].read_sec;
        sink += ws[t].sink;
    }
    (void)sink;
    pthread_barrier_destroy(&bar);
    munmap(a, bytes); munmap(b, bytes); munmap(c, bytes);

    if (mt > 0) *out_triad = (3.0 * (double)bytes * iters / mt) / 1e9;
    if (mr > 0) *out_read  = (2.0 * (double)bytes * iters / mr) / 1e9;
}

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef uint64_t CUdeviceptr;

void zinc_probe_cuda(ZincCudaProbe *out, bool run_bench) {
    memset(out, 0, sizeof(*out));
    void *lib = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY);
    if (!lib) return;

    CUresult (*cuInit)(unsigned)                       = dlsym(lib, "cuInit");
    CUresult (*cuDriverVer)(int *)                     = dlsym(lib, "cuDriverGetVersion");
    CUresult (*cuDevCount)(int *)                      = dlsym(lib, "cuDeviceGetCount");
    CUresult (*cuDevGet)(CUdevice *, int)              = dlsym(lib, "cuDeviceGet");
    CUresult (*cuDevName)(char *, int, CUdevice)       = dlsym(lib, "cuDeviceGetName");
    CUresult (*cuDevAttr)(int *, int, CUdevice)        = dlsym(lib, "cuDeviceGetAttribute");
    CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice) = dlsym(lib, "cuCtxCreate_v2");
    CUresult (*cuCtxDestroy)(CUcontext)                = dlsym(lib, "cuCtxDestroy_v2");
    CUresult (*cuCtxSync)(void)                        = dlsym(lib, "cuCtxSynchronize");
    CUresult (*cuMemGetInfo)(size_t *, size_t *)       = dlsym(lib, "cuMemGetInfo_v2");
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t)      = dlsym(lib, "cuMemAlloc_v2");
    CUresult (*cuMemFree)(CUdeviceptr)                 = dlsym(lib, "cuMemFree_v2");
    CUresult (*cuMemHostAlloc)(void **, size_t, unsigned) = dlsym(lib, "cuMemHostAlloc");
    CUresult (*cuMemFreeHost)(void *)                  = dlsym(lib, "cuMemFreeHost");
    CUresult (*cuH2D)(CUdeviceptr, const void *, size_t)  = dlsym(lib, "cuMemcpyHtoD_v2");
    CUresult (*cuD2D)(CUdeviceptr, CUdeviceptr, size_t)   = dlsym(lib, "cuMemcpyDtoD_v2");

    int count = 0;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    if (!cuInit || !cuDevCount || !cuDevGet || !cuCtxCreate || !cuMemGetInfo ||
        cuInit(0) != 0 || cuDevCount(&count) != 0 || count < 1 || cuDevGet(&dev, 0) != 0) {
        dlclose(lib);
        return;
    }
    if (cuDriverVer) cuDriverVer(&out->driver_version);
    if (cuDevName) cuDevName(out->gpu_name, (int)sizeof(out->gpu_name), dev);
    if (cuDevAttr) { cuDevAttr(&out->cc_major, 75, dev); cuDevAttr(&out->cc_minor, 76, dev); }
    if (cuCtxCreate(&ctx, 0, dev) != 0) { dlclose(lib); return; }

    size_t vfree = 0, vtotal = 0;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    if (cuMemGetInfo(&vfree, &vtotal) == 0) {
        out->gpu_available = true;
        out->vram_total_bytes = vtotal;
        out->vram_free_bytes  = vfree;
        out->vram_used_bytes  = vtotal > vfree ? vtotal - vfree : 0;
        cuCtxSetCurrent = (CUresult (*)(CUcontext))dlsym(lib, "cuCtxSetCurrent");
    }
    /* every card, for zn doctor (a context each; destroyed below in passes) */
    {
        int n = count < 16 ? count : 16;
        out->dev_count = n;
        CUcontext *ctxs = (CUcontext *)calloc((size_t)n, sizeof(CUcontext));
        for (int i = 0; i < n; i++) {
            CUdevice d = 0;
            if (cuDevGet(&d, i) != 0) continue;
            auto *e = &out->devs[i];
            if (cuDevName) cuDevName(e->name, (int)sizeof(e->name), d);
            if (cuDevAttr) { cuDevAttr(&e->cc_major, 75, d); cuDevAttr(&e->cc_minor, 76, d); }
            if (i == 0 && ctx) { e->vram_total_bytes = vtotal; e->vram_free_bytes = vfree; continue; }
            if (ctxs && cuCtxCreate(&ctxs[i], 0, d) == 0) {
                size_t f = 0, t = 0;
                if (cuMemGetInfo(&f, &t) == 0) { e->vram_free_bytes = f; e->vram_total_bytes = t; }
            }
        }
        if (ctxs) {
            for (int i = 0; i < n; i++) if (ctxs[i] && cuCtxDestroy) cuCtxDestroy(ctxs[i]);
            free(ctxs);
        }
        if (cuCtxSetCurrent && ctx) cuCtxSetCurrent(ctx);
    }

    if (run_bench && out->gpu_available && cuMemAlloc && cuMemFree && cuMemHostAlloc && cuMemFreeHost && cuH2D && cuCtxSync) {
        constexpr size_t sz = 128ULL << 20;
        if (out->vram_free_bytes > sz * 3) {
            void *hbuf = nullptr;
            CUdeviceptr d1 = 0, d2 = 0;
            if (cuMemHostAlloc(&hbuf, sz, 1) == 0 && cuMemAlloc(&d1, sz) == 0) {
                memset(hbuf, 0x3C, sz);
                cuH2D(d1, hbuf, sz);
                cuCtxSync();
                double t0 = zinc_now_sec();
                for (int i = 0; i < 10; i++) cuH2D(d1, hbuf, sz);
                cuCtxSync();
                double dt = zinc_now_sec() - t0;
                if (dt > 0) out->pcie_h2d_gbs = (10.0 * (double)sz / dt) / 1e9;

                if (cuD2D && cuMemAlloc(&d2, sz) == 0) {
                    cuD2D(d2, d1, sz);
                    cuCtxSync();
                    double s0 = zinc_now_sec();
                    for (int i = 0; i < 20; i++) cuD2D(d2, d1, sz);
                    cuCtxSync();
                    double sdt = zinc_now_sec() - s0;
                    if (sdt > 0) out->vram_d2d_gbs = (40.0 * (double)sz / sdt) / 1e9;
                    cuMemFree(d2);
                }
                cuMemFree(d1);
                cuMemFreeHost(hbuf);
            }
        }
    }
    if (cuCtxDestroy && ctx) cuCtxDestroy(ctx);
    dlclose(lib);
}

#ifdef _WIN32
#include "sys/hw_probe_win.c"
#endif
