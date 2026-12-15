// A libamdhip64 / libhiprtc stand-in on an NVIDIA GPU, for testing hip_hal.c and the kernel
// source without AMD hardware (docs/37): the hip* calls hip_hal.c uses, over the CUDA driver
// API and nvrtc. Not shipped. cc -std=gnu17 -shared -fPIC -O1 nv_shim.c -o libhipnv.so -ldl
// Run: ZINC_HIP=1 ZINC_HIP_LIB=$PWD/libhipnv.so ZINC_HIPRTC_LIB=$PWD/libhipnv.so zig build test-gpu
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int R;
typedef void *H;
static void *cu, *nv;
static int ctx_dev = -1;
static __thread int tl_set;
static H ctx;

#define CU(name) static R (*p_##name)()
CU(cuInit); CU(cuDeviceGetCount); CU(cuDeviceGet); CU(cuDeviceGetName); CU(cuDeviceGetAttribute); CU(cuDevicePrimaryCtxRetain);
CU(cuCtxSetCurrent); CU(cuMemGetInfo_v2); CU(cuMemAlloc_v2); CU(cuMemFree_v2); CU(cuMemcpyHtoD_v2); CU(cuMemcpyHtoDAsync_v2);
CU(cuMemcpyDtoH_v2); CU(cuMemcpyDtoHAsync_v2); CU(cuMemcpyDtoDAsync_v2); CU(cuStreamCreate); CU(cuStreamDestroy_v2);
CU(cuStreamSynchronize); CU(cuStreamQuery); CU(cuEventQuery); CU(cuEventCreate); CU(cuEventDestroy_v2); CU(cuEventRecord);
CU(cuEventSynchronize); CU(cuEventElapsedTime); CU(cuStreamWaitEvent); CU(cuMemHostRegister_v2); CU(cuMemHostUnregister);
CU(cuMemHostAlloc); CU(cuMemFreeHost); CU(cuMemHostGetDevicePointer_v2); CU(cuModuleLoadData); CU(cuModuleUnload);
CU(cuModuleGetFunction); CU(cuLaunchKernel);
CU(cuStreamBeginCapture_v2); CU(cuStreamEndCapture); CU(cuGraphInstantiateWithFlags);
CU(cuGraphLaunch); CU(cuGraphExecDestroy); CU(cuGraphDestroy);
CU(nvrtcCreateProgram); CU(nvrtcCompileProgram); CU(nvrtcGetProgramLogSize); CU(nvrtcGetProgramLog); CU(nvrtcGetPTXSize);
CU(nvrtcGetPTX); CU(nvrtcDestroyProgram);

static int load(void) {
    if (cu) return 1;
    cu = dlopen("libcuda.so.1", RTLD_NOW);
    nv = dlopen("libnvrtc.so", RTLD_NOW);
    if (!nv) nv = dlopen("libnvrtc.so.13", RTLD_NOW);
    if (!cu) return 0;
#define L(n) p_##n = dlsym(strncmp(#n, "nvrtc", 5) ? cu : nv, #n)
    L(cuInit); L(cuDeviceGetCount); L(cuDeviceGet); L(cuDeviceGetName); L(cuDeviceGetAttribute); L(cuDevicePrimaryCtxRetain);
    L(cuCtxSetCurrent); L(cuMemGetInfo_v2); L(cuMemAlloc_v2); L(cuMemFree_v2); L(cuMemcpyHtoD_v2); L(cuMemcpyHtoDAsync_v2);
    L(cuMemcpyDtoH_v2); L(cuMemcpyDtoHAsync_v2); L(cuMemcpyDtoDAsync_v2); L(cuStreamCreate); L(cuStreamDestroy_v2);
    L(cuStreamSynchronize); L(cuStreamQuery); L(cuEventQuery); L(cuEventCreate); L(cuEventDestroy_v2); L(cuEventRecord);
    L(cuEventSynchronize); L(cuEventElapsedTime); L(cuStreamWaitEvent); L(cuMemHostRegister_v2); L(cuMemHostUnregister);
    L(cuMemHostAlloc); L(cuMemFreeHost); L(cuMemHostGetDevicePointer_v2); L(cuModuleLoadData); L(cuModuleUnload);
    L(cuModuleGetFunction); L(cuLaunchKernel);
    L(cuStreamBeginCapture_v2); L(cuStreamEndCapture); L(cuGraphInstantiateWithFlags);
    L(cuGraphLaunch); L(cuGraphExecDestroy); L(cuGraphDestroy);
    if (nv) { L(nvrtcCreateProgram); L(nvrtcCompileProgram); L(nvrtcGetProgramLogSize); L(nvrtcGetProgramLog); L(nvrtcGetPTXSize);
              L(nvrtcGetPTX); L(nvrtcDestroyProgram); }
    return 1;
}

// the current thread has the device's primary context
static R bindc(void) {
    if (tl_set) return 0;
    if (!ctx) { int d; p_cuDeviceGet(&d, 0); if (p_cuDevicePrimaryCtxRetain(&ctx, d)) return 1; ctx_dev = d; }
    tl_set = !p_cuCtxSetCurrent(ctx);
    return !tl_set;
}
#define B bindc();

R hipInit(unsigned f) { (void)f; return load() ? p_cuInit(0) : 1; }
R hipGetDeviceCount(int *n) { return load() ? p_cuDeviceGetCount(n) : 1; }
R hipSetDevice(int d) { (void)d; return load() ? bindc() : 1; }
R hipGetDevicePropertiesR0600(char *b, int d) { // the R0600 offsets hip_hal.c reads; reports a made-up gfx1100
    int w, mp, ma, mi, dev; size_t f, t;
    load(); B p_cuDeviceGet(&dev, d); p_cuDeviceGetName(b, 256, dev); p_cuMemGetInfo_v2(&f, &t);
    p_cuDeviceGetAttribute(&w, 10, dev); p_cuDeviceGetAttribute(&mp, 16, dev);
    p_cuDeviceGetAttribute(&ma, 75, dev); p_cuDeviceGetAttribute(&mi, 76, dev);
    *(size_t *)(b + 288) = t; *(int *)(b + 308) = w; *(int *)(b + 360) = ma; *(int *)(b + 364) = mi; *(int *)(b + 388) = mp;
    strcpy(b + 1160, "gfx1100");
    return 0;
}
R hipMemGetInfo(size_t *f, size_t *t) { B return p_cuMemGetInfo_v2(f, t); }
R hipMalloc(void **p, size_t n) { B uint64_t d; R r = p_cuMemAlloc_v2(&d, n); *p = (void *)d; return r; }
R hipFree(void *p) { B return p_cuMemFree_v2((uint64_t)p); }
R hipMemcpyHtoD(void *d, const void *s, size_t n) { B return p_cuMemcpyHtoD_v2((uint64_t)d, s, n); }
R hipMemcpyHtoDAsync(void *d, const void *s, size_t n, H st) { B return p_cuMemcpyHtoDAsync_v2((uint64_t)d, s, n, st); }
R hipMemcpyDtoH(void *d, void *s, size_t n) { B return p_cuMemcpyDtoH_v2(d, (uint64_t)s, n); }
R hipMemcpyDtoHAsync(void *d, void *s, size_t n, H st) { B return p_cuMemcpyDtoHAsync_v2(d, (uint64_t)s, n, st); }
R hipMemcpyDtoDAsync(void *d, void *s, size_t n, H st) { B return p_cuMemcpyDtoDAsync_v2((uint64_t)d, (uint64_t)s, n, st); }
R hipStreamCreateWithFlags(H *s, unsigned f) { B return p_cuStreamCreate(s, f); }
R hipStreamDestroy(H s) { B return p_cuStreamDestroy_v2(s); }
R hipStreamSynchronize(H s) { B return p_cuStreamSynchronize(s); }
R hipStreamQuery(H s) { B return p_cuStreamQuery(s); }
R hipEventQuery(H e) { B return p_cuEventQuery(e); }
R hipEventCreateWithFlags(H *e, unsigned f) { B return p_cuEventCreate(e, f); }
R hipEventDestroy(H e) { B return p_cuEventDestroy_v2(e); }
R hipEventRecord(H e, H s) { B return p_cuEventRecord(e, s); }
R hipEventSynchronize(H e) { B return p_cuEventSynchronize(e); }
R hipEventElapsedTime(float *ms, H a, H b) { B return p_cuEventElapsedTime(ms, a, b); }
R hipStreamWaitEvent(H s, H e, unsigned f) { B return p_cuStreamWaitEvent(s, e, f); }
R hipHostRegister(void *p, size_t n, unsigned f) { B return p_cuMemHostRegister_v2(p, n, f); }
R hipHostUnregister(void *p) { B return p_cuMemHostUnregister(p); }
R hipHostMalloc(void **p, size_t n, unsigned f) { B return p_cuMemHostAlloc(p, n, f); }
R hipHostFree(void *p) { B return p_cuMemFreeHost(p); }
R hipHostGetDevicePointer(void **d, void *h, unsigned f) { B uint64_t x; R r = p_cuMemHostGetDevicePointer_v2(&x, h, f); *d = (void *)x; return r; }
R hipModuleLoadData(H *m, const void *i) { B return p_cuModuleLoadData(m, i); }
R hipModuleUnload(H m) { B return p_cuModuleUnload(m); }
R hipModuleGetFunction(H *f, H m, const char *n) { B return p_cuModuleGetFunction(f, m, n); }
R hipModuleLaunchKernel(H f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sm, H s, void **pa, void **ex) {
    B return p_cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sm, s, pa, ex);
}
R hipStreamBeginCapture(H s, int mode) { B return p_cuStreamBeginCapture_v2 ? p_cuStreamBeginCapture_v2(s, mode) : 1; }
R hipStreamEndCapture(H s, H *g) { B return p_cuStreamEndCapture ? p_cuStreamEndCapture(s, g) : 1; }
R hipGraphInstantiate(H *e, H g, H *err, char *log, size_t n) {
    (void)err; (void)log; (void)n;
    B return p_cuGraphInstantiateWithFlags ? p_cuGraphInstantiateWithFlags(e, g, 0ull) : 1;
}
R hipGraphLaunch(H e, H s) { B return p_cuGraphLaunch ? p_cuGraphLaunch(e, s) : 1; }
R hipGraphExecDestroy(H e) { B return p_cuGraphExecDestroy ? p_cuGraphExecDestroy(e) : 1; }
R hipGraphDestroy(H g) { B return p_cuGraphDestroy ? p_cuGraphDestroy(g) : 1; }

R hiprtcCreateProgram(H *p, const char *src, const char *name, int nh, const char **hdr, const char **inc) {
    return load() && nv ? p_nvrtcCreateProgram(p, src, name, nh, hdr, inc) : 1;
}
R hiprtcCompileProgram(H p, int n, const char **o) {
    char arch[32], inc[512];
    int d, ma, mi;
    load(); p_cuInit(0); B p_cuDeviceGet(&d, 0); p_cuDeviceGetAttribute(&ma, 75, d); p_cuDeviceGetAttribute(&mi, 76, d);
    snprintf(arch, sizeof arch, "--gpu-architecture=compute_%d%d", ma, mi);
    const char *cp = getenv("CUDA_PATH");
    snprintf(inc, sizeof inc, "-I%s/include", cp ? cp : "/opt/cuda");
    const char *args[24] = {arch, inc, "--std=c++17"};
    int k = 3;
    for (int i = 0; i < n && k < 24; i++) if (strncmp(o[i], "--offload-arch", 14) && strncmp(o[i], "-O", 2)) args[k++] = o[i];
    return p_nvrtcCompileProgram(p, k, args);
}
R hiprtcGetProgramLogSize(H p, size_t *n) { return p_nvrtcGetProgramLogSize(p, n); }
R hiprtcGetProgramLog(H p, char *l) { return p_nvrtcGetProgramLog(p, l); }
R hiprtcGetCodeSize(H p, size_t *n) { return p_nvrtcGetPTXSize(p, n); }
R hiprtcGetCode(H p, char *c) { return p_nvrtcGetPTX(p, c); }
R hiprtcDestroyProgram(H *p) { return p_nvrtcDestroyProgram(p); }
