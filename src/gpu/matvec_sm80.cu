// Kernels for compute 8.0+ (Ampere, Ada): int8 mma m16n8k32, cp.async. Loaded beside
// matvec.ptx on cc >= 8.0 (gpu.zig); rebuild matvec_sm80.ptx with `zig build ptx`.
#include <cuda_fp16.h>

#define T8_S 80 // a 64-byte smem row + 16: ldmatrix's 8 rows hit distinct banks

__device__ __forceinline__ size_t q8RowBytes(unsigned cols) { return ((size_t)cols + cols / 32 + 15) & ~(size_t)15; }

// global -> shared, 16 or 4 bytes; zero-filled when !ok
__device__ __forceinline__ void cpa16(void *s, const void *g, bool ok) {
    unsigned a = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cpa4(void *s, const void *g, bool ok) {
    unsigned a = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(a), "l"(g), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cpaCommit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cpaWait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

__device__ __forceinline__ void ldsm4(unsigned *r, const void *p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void mma16832(int *d, const unsigned *a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// int -> float, exact for |i| < 2^22, without the quarter-rate convert
__device__ __forceinline__ float i2f(int i) { return __int_as_float(i + 0x4B400000) - 12582912.f; }

// mm_q8q8 (matvec.cu) on m16n8k32: BM rows x BN tokens a block, 8 warps of WMN x (8/WMN),
// ST stages of one 64-column group through cp.async. Same int32 sums, same scale order:
// the same floats. A 1-D grid; GR row tiles side by side walk the tokens (L2 reuse).
template <int BM, int BN, int ST, int WMN>
__device__ __forceinline__ void gemm80(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                       unsigned rows, unsigned cols, unsigned n) {
    constexpr int WM = BM / WMN, WN = BN / (8 / WMN), MI = WM / 16, NJ = WN / 8;
    constexpr unsigned GR = 8;
    __shared__ __align__(16) signed char sW[ST][BM * T8_S];
    __shared__ __align__(16) signed char sX[ST][BN * T8_S];
    __shared__ unsigned sws[ST][BM]; // the f16 scale pair holding group g's
    __shared__ float sxs[ST][BN];
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned nr = (rows + BM - 1) / BM, nt = (n + BN - 1) / BN, pid = blockIdx.x;
    unsigned grp = pid / (GR * nt), fr = grp * GR, gs = min(GR, nr - fr), in = pid - grp * GR * nt;
    unsigned r0 = (fr + in % gs) * BM, t0 = in / gs * BN;
    unsigned wr = (wp % WMN) * WM, wt = (wp / WMN) * WN;
    size_t rb = q8RowBytes(cols);
    unsigned ng = cols / 64;
    auto load = [&](unsigned g, int s) {
#pragma unroll
        for (int i = tid; i < BM * 4; i += 256) {
            unsigned r = i >> 2, c = (i & 3) * 16;
            bool ok = r0 + r < rows;
            cpa16(sW[s] + r * T8_S + c, w + (size_t)(ok ? r0 + r : 0) * rb + g * 64 + c, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += 256) {
            unsigned t = i >> 2, c = (i & 3) * 16;
            bool ok = t0 + t < n;
            cpa16(sX[s] + t * T8_S + c, xq + (size_t)(ok ? t0 + t : 0) * cols + g * 64 + c, ok);
        }
        if (tid < BM) {
            bool ok = r0 + tid < rows;
            cpa4(&sws[s][tid], w + (size_t)(ok ? r0 + tid : 0) * rb + cols + (g & ~1u) * 2, ok);
        } else if (tid - BM < BN) {
            unsigned t = tid - BM;
            bool ok = t0 + t < n;
            cpa4(&sxs[s][t], xs + (size_t)(ok ? t0 + t : 0) * ng + g, ok);
        }
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < ST - 1; s++) {
        if (s < ng) load(s, s);
        cpaCommit();
    }
    // ldmatrix lanes: A row l%8 + 8((l/8)&1), byte 16(l/16); B token l%8 + 8(l/16), byte 16((l/8)&1)
    unsigned la = ((lane & 7) + 8 * ((lane >> 3) & 1)) * T8_S + 16 * (lane >> 4);
    unsigned lb = ((lane & 7) + 8 * (lane >> 4)) * T8_S + 16 * ((lane >> 3) & 1);
    for (unsigned g = 0; g < ng; g++) {
        int s = g % ST;
        cpaWait<ST - 2>();
        __syncthreads();
        if (g + ST - 1 < ng) load(g + ST - 1, (g + ST - 1) % ST);
        cpaCommit();
        int ci[MI][NJ][4];
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) ci[i][j][e] = 0;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            unsigned fa[MI][4], fb[NJ / 2][4];
#pragma unroll
            for (int i = 0; i < MI; i++) ldsm4(fa[i], sW[s] + (wr + 16 * i) * T8_S + la + 32 * k);
#pragma unroll
            for (int j = 0; j < NJ / 2; j++) ldsm4(fb[j], sX[s] + (wt + 16 * j) * T8_S + lb + 32 * k);
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) mma16832(ci[i][j], fa[i], fb[j / 2][2 * (j & 1)], fb[j / 2][2 * (j & 1) + 1]);
        }
        // C fragment: rows lane/4 (+8), tokens 2(lane%4) (+1)
        unsigned sh = (g & 1) * 16;
#pragma unroll
        for (int i = 0; i < MI; i++) {
            float s0 = __half2float(__ushort_as_half((unsigned short)(sws[s][wr + 16 * i + (lane >> 2)] >> sh)));
            float s1 = __half2float(__ushort_as_half((unsigned short)(sws[s][wr + 16 * i + 8 + (lane >> 2)] >> sh)));
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                float x0 = sxs[s][wt + 8 * j + 2 * (lane & 3)], x1 = sxs[s][wt + 8 * j + 2 * (lane & 3) + 1];
                acc[i][j][0] += i2f(ci[i][j][0]) * s0 * x0;
                acc[i][j][1] += i2f(ci[i][j][1]) * s0 * x1;
                acc[i][j][2] += i2f(ci[i][j][2]) * s1 * x0;
                acc[i][j][3] += i2f(ci[i][j][3]) * s1 * x1;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                unsigned row = r0 + wr + 16 * i + (lane >> 2) + 8 * (e >> 1), t = t0 + wt + 8 * j + 2 * (lane & 3) + (e & 1);
                if (row < rows && t < n) y[(size_t)t * rows + row] = acc[i][j][e];
            }
}

// 128 x 128 tiles (1024+ rows); blocks: ceil(rows/128) * ceil(n/128)
extern "C" __global__ void __launch_bounds__(256) mm_q8q8_tc80(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                               unsigned rows, unsigned cols, unsigned n) {
    gemm80<128, 128, 2, 4>(w, xq, xs, y, rows, cols, n);
}

// 64 x 128 tiles (fewer rows: more blocks); blocks: ceil(rows/64) * ceil(n/128)
extern "C" __global__ void __launch_bounds__(256) mm_q8q8_tc80s(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                                unsigned rows, unsigned cols, unsigned n) {
    gemm80<64, 128, 3, 2>(w, xq, xs, y, rows, cols, n);
}

// ---- direct q4g weights on int8 mma m16n8k32 (skips k_q4_unpack, halves weight traffic) ----
#define T4_S 48 // 32 packed bytes + 16 pad: 16B-aligned for cp.async and bank-conflict-free for 8-row reads

__device__ __forceinline__ size_t q4RowBytes(unsigned cols) { return ((size_t)cols / 2 + cols / 32 + 15) & ~(size_t)15; }

__device__ __forceinline__ unsigned q4NibDecode(unsigned w, unsigned sh) {
    return (((w >> sh) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
}

template <int BM, int BN, int ST, int WMN>
__device__ __forceinline__ void gemm80_q4(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                          unsigned rows, unsigned cols, unsigned n) {
    constexpr int WM = BM / WMN, WN = BN / (8 / WMN), MI = WM / 16, NJ = WN / 8;
    constexpr unsigned GR = 8;
    __shared__ __align__(16) unsigned char sW4[ST][BM * T4_S];
    __shared__ __align__(16) signed char sX[ST][BN * T8_S];
    __shared__ unsigned sws[ST][BM];
    __shared__ float sxs[ST][BN];
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned nr = (rows + BM - 1) / BM, nt = (n + BN - 1) / BN, pid = blockIdx.x;
    unsigned grp = pid / (GR * nt), fr = grp * GR, gs = min(GR, nr - fr), in = pid - grp * GR * nt;
    unsigned r0 = (fr + in % gs) * BM, t0 = in / gs * BN;
    unsigned wr = (wp % WMN) * WM, wt = (wp / WMN) * WN;
    size_t rb4 = q4RowBytes(cols);
    unsigned ng = cols / 64;
    auto load = [&](unsigned g, int s) {
#pragma unroll
        for (int i = tid; i < BM * 2; i += 256) {
            unsigned r = i >> 1, c = (i & 1) * 16;
            bool ok = r0 + r < rows;
            cpa16(sW4[s] + r * T4_S + c, w + (size_t)(ok ? r0 + r : 0) * rb4 + g * 32 + c, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += 256) {
            unsigned t = i >> 2, c = (i & 3) * 16;
            bool ok = t0 + t < n;
            cpa16(sX[s] + t * T8_S + c, xq + (size_t)(ok ? t0 + t : 0) * cols + g * 64 + c, ok);
        }
        if (tid < BM) {
            bool ok = r0 + tid < rows;
            cpa4(&sws[s][tid], w + (size_t)(ok ? r0 + tid : 0) * rb4 + cols / 2 + (g & ~1u) * 2, ok);
        } else if (tid - BM < BN) {
            unsigned t = tid - BM;
            bool ok = t0 + t < n;
            cpa4(&sxs[s][t], xs + (size_t)(ok ? t0 + t : 0) * ng + g, ok);
        }
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < ST - 1; s++) {
        if (s < ng) load(s, s);
        cpaCommit();
    }
    unsigned lb = ((lane & 7) + 8 * (lane >> 4)) * T8_S + 16 * ((lane >> 3) & 1);
    unsigned ar = lane >> 2, ac = lane & 3, aw = ac >> 1, ash = (ac & 1) * 4;
    for (unsigned g = 0; g < ng; g++) {
        int s = g % ST;
        cpaWait<ST - 2>();
        __syncthreads();
        if (g + ST - 1 < ng) load(g + ST - 1, (g + ST - 1) % ST);
        cpaCommit();
        int ci[MI][NJ][4];
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) ci[i][j][e] = 0;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            unsigned fa[MI][4], fb[NJ / 2][4];
#pragma unroll
            for (int i = 0; i < MI; i++) {
                const unsigned *p0 = (const unsigned *)(sW4[s] + (wr + 16 * i + ar) * T4_S);
                const unsigned *p1 = (const unsigned *)(sW4[s] + (wr + 16 * i + 8 + ar) * T4_S);
                fa[i][0] = q4NibDecode(p0[4 * k + aw], ash);
                fa[i][1] = q4NibDecode(p1[4 * k + aw], ash);
                fa[i][2] = q4NibDecode(p0[4 * k + 2 + aw], ash);
                fa[i][3] = q4NibDecode(p1[4 * k + 2 + aw], ash);
            }
#pragma unroll
            for (int j = 0; j < NJ / 2; j++) ldsm4(fb[j], sX[s] + (wt + 16 * j) * T8_S + lb + 32 * k);
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) mma16832(ci[i][j], fa[i], fb[j / 2][2 * (j & 1)], fb[j / 2][2 * (j & 1) + 1]);
        }
        unsigned sh = (g & 1) * 16;
#pragma unroll
        for (int i = 0; i < MI; i++) {
            float s0 = __half2float(__ushort_as_half((unsigned short)(sws[s][wr + 16 * i + ar] >> sh)));
            float s1 = __half2float(__ushort_as_half((unsigned short)(sws[s][wr + 16 * i + 8 + ar] >> sh)));
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                float x0 = sxs[s][wt + 8 * j + 2 * ac], x1 = sxs[s][wt + 8 * j + 2 * ac + 1];
                acc[i][j][0] += i2f(ci[i][j][0]) * s0 * x0;
                acc[i][j][1] += i2f(ci[i][j][1]) * s0 * x1;
                acc[i][j][2] += i2f(ci[i][j][2]) * s1 * x0;
                acc[i][j][3] += i2f(ci[i][j][3]) * s1 * x1;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                unsigned row = r0 + wr + 16 * i + ar + 8 * (e >> 1), t = t0 + wt + 8 * j + 2 * ac + (e & 1);
                if (row < rows && t < n) y[(size_t)t * rows + row] = acc[i][j][e];
            }
}

extern "C" __global__ void __launch_bounds__(256) mm_q4q8_tc80(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                               unsigned rows, unsigned cols, unsigned n) {
    gemm80_q4<128, 128, 2, 4>(w, xq, xs, y, rows, cols, n);
}

extern "C" __global__ void __launch_bounds__(256) mm_q4q8_tc80s(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                                unsigned rows, unsigned cols, unsigned n) {
    gemm80_q4<64, 128, 3, 2>(w, xq, xs, y, rows, cols, n);
}

// ---- direct q6g weights on int8 mma m16n8k32 (skips k_q6_unpack, cuts weight traffic 25%) ----
#define T6_S 64 // 48 packed bytes + 16 pad: 16B-aligned and bank-conflict-free

__device__ __forceinline__ size_t q6RowBytes(unsigned cols) { return ((size_t)cols / 4 * 3 + cols / 32 + 15) & ~(size_t)15; }

__device__ __forceinline__ unsigned q6Extract4_80(const unsigned *p3, unsigned ac) {
    unsigned u;
    if (ac == 0) u = p3[0];
    else if (ac == 1) u = __funnelshift_r(p3[0], p3[1], 24);
    else if (ac == 2) u = __funnelshift_r(p3[1], p3[2], 16);
    else u = p3[2] >> 8;
    unsigned c0 = ((unsigned)(((int)(u << 26)) >> 26) & 0xffu);
    unsigned c1 = ((unsigned)(((int)(u << 20)) >> 26) & 0xffu) << 8;
    unsigned c2 = ((unsigned)(((int)(u << 14)) >> 26) & 0xffu) << 16;
    unsigned c3 = ((unsigned)(((int)(u << 8)) >> 26) & 0xffu) << 24;
    return c0 | c1 | c2 | c3;
}

template <int BM, int BN, int ST, int WMN>
__device__ __forceinline__ void gemm80_q6(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                          unsigned rows, unsigned cols, unsigned n) {
    constexpr int WM = BM / WMN, WN = BN / (8 / WMN), MI = WM / 16, NJ = WN / 8;
    constexpr unsigned GR = 8;
    __shared__ __align__(16) unsigned char sW6[ST][BM * T6_S];
    __shared__ __align__(16) signed char sX[ST][BN * T8_S];
    __shared__ unsigned sws[ST][BM];
    __shared__ float sxs[ST][BN];
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned nr = (rows + BM - 1) / BM, nt = (n + BN - 1) / BN, pid = blockIdx.x;
    unsigned grp = pid / (GR * nt), fr = grp * GR, gs = min(GR, nr - fr), in = pid - grp * GR * nt;
    unsigned r0 = (fr + in % gs) * BM, t0 = in / gs * BN;
    unsigned wr = (wp % WMN) * WM, wt = (wp / WMN) * WN;
    size_t rb6 = q6RowBytes(cols);
    unsigned ng = cols / 64;
    auto load = [&](unsigned g, int s) {
#pragma unroll
        for (int i = tid; i < BM * 3; i += 256) {
            unsigned r = i / 3u, c = (i % 3u) * 16u;
            bool ok = r0 + r < rows;
            cpa16(sW6[s] + r * T6_S + c, w + (size_t)(ok ? r0 + r : 0) * rb6 + g * 48 + c, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += 256) {
            unsigned t = i >> 2, c = (i & 3) * 16;
            bool ok = t0 + t < n;
            cpa16(sX[s] + t * T8_S + c, xq + (size_t)(ok ? t0 + t : 0) * cols + g * 64 + c, ok);
        }
        if (tid < BM) {
            bool ok = r0 + tid < rows;
            cpa4(&sws[s][tid], w + (size_t)(ok ? r0 + tid : 0) * rb6 + (size_t)cols / 4 * 3 + (g & ~1u) * 2, ok);
        } else if (tid - BM < BN) {
            unsigned t = tid - BM;
            bool ok = t0 + t < n;
            cpa4(&sxs[s][t], xs + (size_t)(ok ? t0 + t : 0) * ng + g, ok);
        }
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < ST - 1; s++) {
        if (s < ng) load(s, s);
        cpaCommit();
    }
    unsigned lb = ((lane & 7) + 8 * (lane >> 4)) * T8_S + 16 * ((lane >> 3) & 1);
    unsigned ar = lane >> 2, ac = lane & 3;
    for (unsigned g = 0; g < ng; g++) {
        int s = g % ST;
        cpaWait<ST - 2>();
        __syncthreads();
        if (g + ST - 1 < ng) load(g + ST - 1, (g + ST - 1) % ST);
        cpaCommit();
        int ci[MI][NJ][4];
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) ci[i][j][e] = 0;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            unsigned fa[MI][4], fb[NJ / 2][4];
#pragma unroll
            for (int i = 0; i < MI; i++) {
                const unsigned *p0 = (const unsigned *)(sW6[s] + (wr + 16 * i + ar) * T6_S);
                const unsigned *p1 = (const unsigned *)(sW6[s] + (wr + 16 * i + 8 + ar) * T6_S);
                fa[i][0] = q6Extract4_80(p0 + 6 * k, ac);
                fa[i][1] = q6Extract4_80(p1 + 6 * k, ac);
                fa[i][2] = q6Extract4_80(p0 + 6 * k + 3, ac);
                fa[i][3] = q6Extract4_80(p1 + 6 * k + 3, ac);
            }
#pragma unroll
            for (int j = 0; j < NJ / 2; j++) ldsm4(fb[j], sX[s] + (wt + 16 * j) * T8_S + lb + 32 * k);
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) mma16832(ci[i][j], fa[i], fb[j / 2][2 * (j & 1)], fb[j / 2][2 * (j & 1) + 1]);
        }
        unsigned sh = (g & 1) * 16;
#pragma unroll
        for (int i = 0; i < MI; i++) {
            float s0 = __half2float(__ushort_as_half((unsigned short)(sws[s][wr + 16 * i + ar] >> sh)));
            float s1 = __half2float(__ushort_as_half((unsigned short)(sws[s][wr + 16 * i + 8 + ar] >> sh)));
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                float x0 = sxs[s][wt + 8 * j + 2 * ac], x1 = sxs[s][wt + 8 * j + 2 * ac + 1];
                acc[i][j][0] += i2f(ci[i][j][0]) * s0 * x0;
                acc[i][j][1] += i2f(ci[i][j][1]) * s0 * x1;
                acc[i][j][2] += i2f(ci[i][j][2]) * s1 * x0;
                acc[i][j][3] += i2f(ci[i][j][3]) * s1 * x1;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                unsigned row = r0 + wr + 16 * i + ar + 8 * (e >> 1), t = t0 + wt + 8 * j + 2 * ac + (e & 1);
                if (row < rows && t < n) y[(size_t)t * rows + row] = acc[i][j][e];
            }
}

extern "C" __global__ void __launch_bounds__(256) mm_q6q8_tc80(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                               unsigned rows, unsigned cols, unsigned n) {
    gemm80_q6<128, 128, 2, 4>(w, xq, xs, y, rows, cols, n);
}

extern "C" __global__ void __launch_bounds__(256) mm_q6q8_tc80s(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                                unsigned rows, unsigned cols, unsigned n) {
    gemm80_q6<64, 128, 3, 2>(w, xq, xs, y, rows, cols, n);
}

// ---- fused prefill hyper-connection up GEMM + sigmoid mix + optional int8 quant ----
__device__ __forceinline__ float siluf80(float x) { return x * (1.f / (1.f + __expf(-x))); }

// 64-byte row XOR swizzle: 8 consecutive rows hit all 8 disjoint 4-bank slices in ldmatrix
__device__ __forceinline__ unsigned swz64(unsigned r, unsigned c16) {
    return (r << 6) + ((c16 ^ ((r >> 1) & 3u)) << 4);
}

// Block owns 64 output channels j0..j0+63 x 64 tokens t0..t0+63 across all 4 hyper streams
// (hc = 4, cols = 256): rank is activated+quantized once into sX and reused across 4 streams;
// normed is read directly via 32-byte-sector-aligned __ldg (zero sN smem -> 3 blocks/SM).
extern "C" __global__ void __launch_bounds__(256, 2) mm_hc_up_mix_tc80(const unsigned char *w, const float *rank, const float *normed,
                                                                       float *out, signed char *xq, float *xs, unsigned H, unsigned n, float inv_hc) {
    __shared__ __align__(16) union {
        struct {
            signed char sX[4][64 * 64];
            signed char sW[2][64 * 64];
            unsigned sws[2][64];
            float sxs[4][64];
        } p1;
        float sOut[64][65];
    } sm;
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned nj = H / 64, pid = blockIdx.x;
    unsigned j0 = (pid % nj) * 64, t0 = (pid / nj) * 64;
    // Phase 1: silu(rank * inv_hc) -> int8 per 64 into swizzled sm.p1.sX[g], reused across 4 streams
    for (unsigned idx = wp; idx < 256; idx += 8) {
        unsigned lt = idx >> 2, g = idx & 3;
        unsigned t = t0 + lt;
        unsigned sw = ((lt >> 1) & 3u) << 4;
        if (t < n) {
            const float *rp = rank + (size_t)t * 256 + g * 64;
            float a = siluf80(rp[lane] * inv_hc), b = siluf80(rp[32 + lane] * inv_hc);
            float m = fmaxf(fabsf(a), fabsf(b));
            for (int sh = 16; sh > 0; sh >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, sh));
            float iv = m > 0.f ? 127.f / m : 0.f;
            sm.p1.sX[g][lt * 64 + (lane ^ sw)] = (signed char)__float2int_rn(a * iv);
            sm.p1.sX[g][lt * 64 + ((32 + lane) ^ sw)] = (signed char)__float2int_rn(b * iv);
            if (lane == 0) sm.p1.sxs[g][lt] = m / 127.f;
        } else {
            sm.p1.sX[g][lt * 64 + (lane ^ sw)] = 0;
            sm.p1.sX[g][lt * 64 + ((32 + lane) ^ sw)] = 0;
            if (lane == 0) sm.p1.sxs[g][lt] = 0.f;
        }
    }
    __syncthreads();
    constexpr size_t RB = (256 + 256 / 32 + 15) & ~15u;
    unsigned wr = (wp & 3) * 16, wt = (wp >> 2) * 32;
    unsigned ar = wr + (lane & 7) + 8 * ((lane >> 3) & 1), ac0 = lane >> 4;
    unsigned br0 = wt + (lane & 7) + 8 * (lane >> 4), bc0 = (lane >> 3) & 1;
    unsigned br1 = br0 + 16;
    float mix[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) mix[j][e] = 0.f;
    auto loadW8 = [&](unsigned rbase, unsigned g, int s) {
        unsigned r = tid >> 2, c16 = tid & 3;
        cpa16(sm.p1.sW[s] + swz64(r, c16), w + (size_t)(rbase + r) * RB + g * 64 + c16 * 16, true);
        if (tid < 64) cpa4(&sm.p1.sws[s][tid], w + (size_t)(rbase + tid) * RB + 256 + (g & ~1u) * 2, true);
    };
    loadW8(j0, 0, 0);
    cpaCommit();
    unsigned lr0 = wr + (lane >> 2), lr1 = lr0 + 8;
#pragma unroll 1
    for (unsigned st = 0; st < 4; st++) {
        unsigned rbase = st * H + j0;
        float gacc[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) gacc[j][e] = 0.f;
#pragma unroll
        for (unsigned g = 0; g < 4; g++) {
            int s = g & 1;
            cpaWait<0>();
            __syncthreads();
            if (g + 1 < 4) {
                loadW8(rbase, g + 1, s ^ 1);
                cpaCommit();
            } else if (st + 1 < 4) {
                loadW8((st + 1) * H + j0, 0, 0);
                cpaCommit();
            }
            int ci[4][4] = {};
#pragma unroll
            for (int k = 0; k < 2; k++) {
                unsigned fa[4], fb[2][4];
                ldsm4(fa, sm.p1.sW[s] + swz64(ar, ac0 + 2 * k));
                ldsm4(fb[0], sm.p1.sX[g] + swz64(br0, bc0 + 2 * k));
                ldsm4(fb[1], sm.p1.sX[g] + swz64(br1, bc0 + 2 * k));
#pragma unroll
                for (int j = 0; j < 4; j++) mma16832(ci[j], fa, fb[j >> 1][2 * (j & 1)], fb[j >> 1][2 * (j & 1) + 1]);
            }
            unsigned sh = (g & 1) * 16;
            float s0 = __half2float(__ushort_as_half((unsigned short)(sm.p1.sws[s][wr + (lane >> 2)] >> sh)));
            float s1 = __half2float(__ushort_as_half((unsigned short)(sm.p1.sws[s][wr + 8 + (lane >> 2)] >> sh)));
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float x0 = sm.p1.sxs[g][wt + 8 * j + 2 * (lane & 3)];
                float x1 = sm.p1.sxs[g][wt + 8 * j + 2 * (lane & 3) + 1];
                gacc[j][0] += i2f(ci[j][0]) * s0 * x0;
                gacc[j][1] += i2f(ci[j][1]) * s0 * x1;
                gacc[j][2] += i2f(ci[j][2]) * s1 * x0;
                gacc[j][3] += i2f(ci[j][3]) * s1 * x1;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned ta = t0 + wt + 8 * j + 2 * (lane & 3);
            unsigned tb = ta + 1;
            size_t ba = ((size_t)ta * 4 + st) * H + j0;
            size_t bb = ((size_t)tb * 4 + st) * H + j0;
            float n00 = ta < n ? __ldg(normed + ba + lr0) : 0.f;
            float n01 = tb < n ? __ldg(normed + bb + lr0) : 0.f;
            float n10 = ta < n ? __ldg(normed + ba + lr1) : 0.f;
            float n11 = tb < n ? __ldg(normed + bb + lr1) : 0.f;
            mix[j][0] += (1.f / (1.f + __expf(-gacc[j][0]))) * n00;
            mix[j][1] += (1.f / (1.f + __expf(-gacc[j][1]))) * n01;
            mix[j][2] += (1.f / (1.f + __expf(-gacc[j][2]))) * n10;
            mix[j][3] += (1.f / (1.f + __expf(-gacc[j][3]))) * n11;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            unsigned lt = wt + 8 * j + 2 * (lane & 3) + (e & 1);
            unsigned lr = wr + (lane >> 2) + 8 * (e >> 1);
            sm.sOut[lt][lr] = mix[j][e] * 0.25f;
        }
    __syncthreads();
    unsigned sub = lane & 15, hlt = lane >> 4, c4 = sub * 4;
#pragma unroll
    for (unsigned dt = 0; dt < 64; dt += 16) {
        unsigned lt = dt + wp * 2 + hlt;
        unsigned t = t0 + lt;
        bool ok = t < n;
        float4 v = ok ? make_float4(sm.sOut[lt][c4], sm.sOut[lt][c4 + 1], sm.sOut[lt][c4 + 2], sm.sOut[lt][c4 + 3]) : make_float4(0.f, 0.f, 0.f, 0.f);
        size_t base = (size_t)t * H + j0;
        if (ok) *(float4 *)(out + base + c4) = v;
        if (xq) {
            float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, sh));
            if (ok) {
                float iv = m > 0.f ? 127.f / m : 0.f;
                unsigned q4 = ((unsigned)(signed char)__float2int_rn(v.x * iv) & 0xffu) |
                              (((unsigned)(signed char)__float2int_rn(v.y * iv) & 0xffu) << 8) |
                              (((unsigned)(signed char)__float2int_rn(v.z * iv) & 0xffu) << 16) |
                              (((unsigned)(signed char)__float2int_rn(v.w * iv) & 0xffu) << 24);
                *(unsigned *)(xq + base + c4) = q4;
                if (sub == 0) xs[(size_t)t * (H / 64) + (j0 / 64)] = m / 127.f;
            }
        }
    }
}

// ---- bf16 weights on f16 mma m16n8k16 (prefill GEMMs over a bf16 trunk) ----

// x [n][cols] to F16 times 2^(15-e), e the exponent of the row's largest |x| (which lands in
// [2^14, 2^15)); xs[t] = 2^(e-15). A block a row; cols a multiple of 4.
extern "C" __global__ void __launch_bounds__(256) k_f16_rows(const float *x, __half *xh, float *xs, unsigned cols) {
    __shared__ float red[8];
    const float4 *r = (const float4 *)(x + (size_t)blockIdx.x * cols);
    unsigned q = cols / 4, tid = threadIdx.x;
    float4 v[8]; // up to 8192 columns stay in registers
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        v[i] = tid + 256 * i < q ? r[tid + 256 * i] : make_float4(0.f, 0.f, 0.f, 0.f);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    for (unsigned j = tid + 2048; j < q; j += 256) {
        float4 u = r[j];
        m = fmaxf(m, fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w))));
    }
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    m = red[0];
    for (int i = 1; i < 8; i++) m = fmaxf(m, red[i]);
    int e = 0;
    if (m > 0.f && m <= 3.4e38f) frexpf(m, &e);
    e = max(e, -100);
    float up = ldexpf(1.f, 15 - e);
    if (tid == 0) xs[blockIdx.x] = ldexpf(1.f, e - 15);
    __half2 *o = (__half2 *)(xh + (size_t)blockIdx.x * cols);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        unsigned j = tid + 256 * i;
        if (j < q) o[2 * j] = __floats2half2_rn(v[i].x * up, v[i].y * up), o[2 * j + 1] = __floats2half2_rn(v[i].z * up, v[i].w * up);
    }
    for (unsigned j = tid + 2048; j < q; j += 256) {
        float4 u = r[j];
        o[2 * j] = __floats2half2_rn(u.x * up, u.y * up), o[2 * j + 1] = __floats2half2_rn(u.z * up, u.w * up);
    }
}

__device__ __forceinline__ void mmaH(float *d, const unsigned *a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// two BF16 to two F16, exact in F16's normal range
__device__ __forceinline__ unsigned bf2h(unsigned u) {
    __half2 h = __floats2half2_rn(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
    return *(unsigned *)&h;
}

// y = W x for BF16 W [rows][cols] and k_f16_rows' x: gemm80's tiles and pipeline, 32 columns a
// stage, the weights to F16 in registers, F32 sums; y[t] times xs[t]. cols a multiple of 32.
template <int BM, int BN, int ST, int WMN>
__device__ __forceinline__ void gemmBf(const unsigned short *w, const __half *xh, const float *xs, float *y,
                                       unsigned rows, unsigned cols, unsigned n) {
    constexpr int WM = BM / WMN, WN = BN / (8 / WMN), MI = WM / 16, NJ = WN / 8;
    constexpr unsigned GR = 8;
    __shared__ __align__(16) unsigned char sW[ST][BM * T8_S];
    __shared__ __align__(16) unsigned char sX[ST][BN * T8_S];
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned nr = (rows + BM - 1) / BM, nt = (n + BN - 1) / BN, pid = blockIdx.x;
    unsigned grp = pid / (GR * nt), fr = grp * GR, gs = min(GR, nr - fr), in = pid - grp * GR * nt;
    unsigned r0 = (fr + in % gs) * BM, t0 = in / gs * BN;
    unsigned wr = (wp % WMN) * WM, wt = (wp / WMN) * WN;
    unsigned ng = cols / 32;
    auto load = [&](unsigned g, int s) {
#pragma unroll
        for (int i = tid; i < BM * 4; i += 256) {
            unsigned r = i >> 2, c = (i & 3) * 8;
            bool ok = r0 + r < rows;
            cpa16(sW[s] + r * T8_S + 2 * c, w + (size_t)(ok ? r0 + r : 0) * cols + g * 32 + c, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += 256) {
            unsigned t = i >> 2, c = (i & 3) * 8;
            bool ok = t0 + t < n;
            cpa16(sX[s] + t * T8_S + 2 * c, xh + (size_t)(ok ? t0 + t : 0) * cols + g * 32 + c, ok);
        }
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < ST - 1; s++) {
        if (s < ng) load(s, s);
        cpaCommit();
    }
    unsigned la = ((lane & 7) + 8 * ((lane >> 3) & 1)) * T8_S + 16 * (lane >> 4);
    unsigned lb = ((lane & 7) + 8 * (lane >> 4)) * T8_S + 16 * ((lane >> 3) & 1);
    for (unsigned g = 0; g < ng; g++) {
        int s = g % ST;
        cpaWait<ST - 2>();
        __syncthreads();
        if (g + ST - 1 < ng) load(g + ST - 1, (g + ST - 1) % ST);
        cpaCommit();
#pragma unroll
        for (int k = 0; k < 2; k++) {
            unsigned fa[MI][4], fb[NJ / 2][4];
#pragma unroll
            for (int i = 0; i < MI; i++) {
                ldsm4(fa[i], sW[s] + (wr + 16 * i) * T8_S + la + 32 * k);
#pragma unroll
                for (int e = 0; e < 4; e++) fa[i][e] = bf2h(fa[i][e]);
            }
#pragma unroll
            for (int j = 0; j < NJ / 2; j++) ldsm4(fb[j], sX[s] + (wt + 16 * j) * T8_S + lb + 32 * k);
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) mmaH(acc[i][j], fa[i], fb[j / 2][2 * (j & 1)], fb[j / 2][2 * (j & 1) + 1]);
        }
    }
#pragma unroll
    for (int j = 0; j < NJ; j++) {
        unsigned tb = t0 + wt + 8 * j + 2 * (lane & 3);
        float x0 = tb < n ? xs[tb] : 0.f, x1 = tb + 1 < n ? xs[tb + 1] : 0.f;
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                unsigned row = r0 + wr + 16 * i + (lane >> 2) + 8 * (e >> 1), t = tb + (e & 1);
                if (row < rows && t < n) y[(size_t)t * rows + row] = acc[i][j][e] * (e & 1 ? x1 : x0);
            }
    }
}

// 128 x 128 tiles (1024+ rows); blocks: ceil(rows/128) * ceil(n/128)
extern "C" __global__ void __launch_bounds__(256) mm_bf16_tc80(const unsigned short *w, const __half *xh, const float *xs, float *y,
                                                               unsigned rows, unsigned cols, unsigned n) {
    gemmBf<128, 128, 2, 2>(w, xh, xs, y, rows, cols, n);
}

// 64 x 128 tiles; blocks: ceil(rows/64) * ceil(n/128)
extern "C" __global__ void __launch_bounds__(256) mm_bf16_tc80s(const unsigned short *w, const __half *xh, const float *xs, float *y,
                                                                unsigned rows, unsigned cols, unsigned n) {
    gemmBf<64, 128, 3, 2>(w, xh, xs, y, rows, cols, n);
}

// ---- prefill attention (pf_attn.zig) on f16 mma m16n8k16 ----

// BF16 to F16 in place (pf_attn's device K/V for k_pf_attend_tc), saturated
extern "C" __global__ void k_bf16_f16(unsigned short *p, unsigned long long n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    if ((((size_t)p & 15) == 0) && (n >= 8)) {
        uint4 *q = (uint4 *)p;
        size_t n4 = n >> 3;
        for (size_t j = i; j < n4; j += stride) {
            uint4 v = q[j];
            auto cvt2 = [](unsigned u) -> unsigned {
                float a = fminf(fmaxf(__uint_as_float(u << 16), -65504.f), 65504.f);
                float b = fminf(fmaxf(__uint_as_float(u & 0xffff0000u), -65504.f), 65504.f);
                __half2 h = __floats2half2_rn(a, b);
                return *(unsigned *)&h;
            };
            q[j] = make_uint4(cvt2(v.x), cvt2(v.y), cvt2(v.z), cvt2(v.w));
        }
        size_t tail = n4 << 3;
        if (tail + i < n) {
            size_t k = tail + i;
            p[k] = __half_as_ushort(__float2half_rn(fminf(fmaxf(__uint_as_float((unsigned)p[k] << 16), -65504.f), 65504.f)));
        }
        return;
    }
    if (i < n) p[i] = __half_as_ushort(__float2half_rn(fminf(fmaxf(__uint_as_float((unsigned)p[i] << 16), -65504.f), 65504.f)));
}

__device__ __forceinline__ void ldsm4t(unsigned *r, const void *p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
// rows 8-15 of A zero
__device__ __forceinline__ void mma16816(float *d, unsigned a0, unsigned a2, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned h2(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *(unsigned *)&v;
}

#define PA_K 16 // keys a tile
// a K or V row of 256 halves: 32 chunks of 16 bytes, chunk c of row r at c ^ (r & 7)
__device__ __forceinline__ unsigned paOff(unsigned r, unsigned c) { return r * 512 + ((c ^ (r & 7)) << 4); }

// k_pf_attend (matvec.cu) for 8 query heads a KV head and hd 256 on the tensor cores: block
// (token t, KV head g), 4 warps; the heads are rows 0-7 of an m16 tile. Warp w takes dims
// 64w..64w+63: its part of S = Q K^T over a 16-key tile, summed across warps in shared
// memory, the online softmax (each warp the same), its dims of O += P V. Q and P in F16, K
// and V F16 rows (k_bf16_f16), F32 sums. Tiles through cp.async, two stages. toff: as
// k_pf_attend's (gathered K/V).
extern "C" __global__ void __launch_bounds__(128) k_pf_attend_tc(const float *q, const float *gate,
    const unsigned short *K, const unsigned short *V, const unsigned *sel, float *out, unsigned p0,
    unsigned nh, unsigned nkv, unsigned hd, unsigned gsz, unsigned kb, float scale, unsigned toff) {
    __shared__ __align__(16) unsigned char sk[2][PA_K * 512], sv[2][PA_K * 512];
    __shared__ float ss[4][32][9];
    unsigned t = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    unsigned r = lane >> 2, c = lane & 3, kvd = nkv * 256;
    unsigned n_tok = p0 + t + 1, ng = n_tok / gsz, ns = min(ng, kb), ts = ng * gsz, nsg = ns * gsz;
    unsigned nvis = nsg + n_tok - ts, tiles = (nvis + PA_K - 1) / PA_K;
    const unsigned *st = sel + (size_t)t * kb;
    // Q row r (head 8g + r), this warp's dims, scale and log2(e) folded in (exp2 below)
    const float *qr = q + ((size_t)t * nh + g * 8 + r) * 256 + 64 * w;
    float qs = scale * 1.4426950408889634f;
    unsigned fq[4][2];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        fq[k][0] = h2(qr[16 * k + 2 * c] * qs, qr[16 * k + 2 * c + 1] * qs);
        fq[k][1] = h2(qr[16 * k + 8 + 2 * c] * qs, qr[16 * k + 9 + 2 * c] * qs);
    }
    auto load = [&](unsigned tile, int s) { // a warp a key row of 512 bytes
#pragma unroll
        for (int i = 0; i < PA_K * 32 / 128; i++) {
            unsigned e = tid + 128 * i, kr = e >> 5, ch = e & 31, j = tile * PA_K + kr;
            bool ok = j < nvis;
            unsigned row = ok ? (j < nsg ? st[j / gsz] * gsz + j % gsz : ts + j - nsg + toff) : 0;
            size_t o = (size_t)row * kvd + g * 256 + ch * 8;
            cpa16(sk[s] + paOff(kr, ch), K + o, ok);
            cpa16(sv[s] + paOff(kr, ch), V + o, ok);
        }
    };
    float o[8][4], m = -INFINITY, l = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    load(0, 0);
    cpaCommit();
    // ldmatrix lanes: K key l%8 + 8(l/16), chunk + (l/8)&1; V (trans) key l%8 + 8((l/8)&1), chunk + l/16
    unsigned kk = (lane & 7) + 8 * (lane >> 4), kc = (lane >> 3) & 1;
    unsigned vk = (lane & 7) + 8 * ((lane >> 3) & 1), vc = lane >> 4;
    for (unsigned i = 0; i < tiles; i++) {
        int s = i & 1;
        if (i + 1 < tiles) load(i + 1, s ^ 1);
        cpaCommit();
        cpaWait<1>();
        __syncthreads();
        float sp[2][4] = {};
#pragma unroll
        for (int k = 0; k < 4; k++) { // keys 0-7 and 8-15 over dims 64w + 16k
            unsigned b[4];
            ldsm4(b, sk[s] + paOff(kk, 8 * w + 2 * k + kc));
            mma16816(sp[0], fq[k][0], fq[k][1], b[0], b[1]);
            mma16816(sp[1], fq[k][0], fq[k][1], b[2], b[3]);
        }
#pragma unroll
        for (int e = 0; e < 4; e++) ss[w][lane][e] = sp[0][e], ss[w][lane][4 + e] = sp[1][e];
        __syncthreads();
        // row r's keys 2c, 2c+1, 8+2c, 9+2c: the P fragment's
        float sc[4], p[4], ps = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int x = (e >> 1) * 4 + (e & 1);
            float v = ss[0][lane][x] + ss[1][lane][x] + ss[2][lane][x] + ss[3][lane][x];
            sc[e] = i * PA_K + 8 * (e >> 1) + 2 * c + (e & 1) < nvis ? v : -INFINITY;
        }
        float mt = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
        float mn = fmaxf(m, mt), cr = exp2f(m - mn);
#pragma unroll
        for (int e = 0; e < 4; e++) ps += p[e] = exp2f(sc[e] - mn);
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        l = l * cr + ps;
        m = mn;
        unsigned pa0 = h2(p[0], p[1]), pa2 = h2(p[2], p[3]);
#pragma unroll
        for (int j = 0; j < 8; j += 2) { // dims 64w + 8j: two n-tiles a ldmatrix
            unsigned b[4];
            ldsm4t(b, sv[s] + paOff(vk, 8 * w + j + vc));
#pragma unroll
            for (int e = 0; e < 4; e++) o[j][e] *= cr, o[j + 1][e] *= cr;
            mma16816(o[j], pa0, pa2, b[0], b[1]);
            mma16816(o[j + 1], pa0, pa2, b[2], b[3]);
        }
        __syncthreads();
    }
    size_t ob = ((size_t)t * nh + g * 8 + r) * 256 + 64 * w + 2 * c; // O row r: dims 8j + 2c, +1
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            size_t i = ob + 8 * j + e;
            out[i] = o[j][e] / l * (1.f / (1.f + expf(-gate[i])));
        }
}

// Full m16n8k16 MMA: rows 0-7 = token t0, rows 8-15 = token t1
__device__ __forceinline__ void mma16816_full(float *d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Two-token packed prefill attention for dense prefix (p0 + n <= kb * gsz):
// block (token pair p, KV head g) computes tokens t0 = 2p (rows 0-7) and t1 = 2p+1 (rows 8-15)
// sharing the exact same K/V tiles, SMEM, MMA instructions, and accumulator registers.
extern "C" __global__ void __launch_bounds__(128) k_pf_attend_tc2(const float *q, const float *gate,
    const unsigned short *K, const unsigned short *V, float *out, unsigned p0, unsigned n,
    unsigned nh, unsigned nkv, unsigned hd, float scale, unsigned toff) {
    __shared__ __align__(16) unsigned char sk[2][PA_K * 512], sv[2][PA_K * 512];
    __shared__ float ss[4][32][9];
    unsigned t0 = blockIdx.x * 2, t1 = t0 + 1;
    bool has1 = t1 < n;
    unsigned g = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    unsigned r = lane >> 2, c = lane & 3, kvd = nkv * 256;
    unsigned nvis0 = p0 + t0 + 1, nvis1 = has1 ? (p0 + t1 + 1) : nvis0;
    unsigned tiles = (nvis1 + PA_K - 1) / PA_K;
    const float *qr0 = q + ((size_t)t0 * nh + g * 8 + r) * 256 + 64 * w;
    const float *qr1 = q + ((size_t)(has1 ? t1 : t0) * nh + g * 8 + r) * 256 + 64 * w;
    float qs = scale * 1.4426950408889634f;
    unsigned fq0[4][2], fq1[4][2];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        fq0[k][0] = h2(qr0[16 * k + 2 * c] * qs, qr0[16 * k + 2 * c + 1] * qs);
        fq0[k][1] = h2(qr0[16 * k + 8 + 2 * c] * qs, qr0[16 * k + 9 + 2 * c] * qs);
        fq1[k][0] = has1 ? h2(qr1[16 * k + 2 * c] * qs, qr1[16 * k + 2 * c + 1] * qs) : 0u;
        fq1[k][1] = has1 ? h2(qr1[16 * k + 8 + 2 * c] * qs, qr1[16 * k + 9 + 2 * c] * qs) : 0u;
    }
    auto load = [&](unsigned tile, int s) {
#pragma unroll
        for (int i = 0; i < PA_K * 32 / 128; i++) {
            unsigned e = tid + 128 * i, kr = e >> 5, ch = e & 31, j = tile * PA_K + kr;
            bool ok = j < nvis1;
            unsigned row = ok ? (j + toff) : 0;
            size_t o = (size_t)row * kvd + g * 256 + ch * 8;
            cpa16(sk[s] + paOff(kr, ch), K + o, ok);
            cpa16(sv[s] + paOff(kr, ch), V + o, ok);
        }
    };
    float o[8][4], m0 = -INFINITY, l0 = 0.f, m1 = -INFINITY, l1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    load(0, 0);
    cpaCommit();
    unsigned kk = (lane & 7) + 8 * (lane >> 4), kc = (lane >> 3) & 1;
    unsigned vk = (lane & 7) + 8 * ((lane >> 3) & 1), vc = lane >> 4;
    for (unsigned i = 0; i < tiles; i++) {
        int s = i & 1;
        if (i + 1 < tiles) load(i + 1, s ^ 1);
        cpaCommit();
        cpaWait<1>();
        __syncthreads();
        float sp[2][4] = {};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned b[4];
            ldsm4(b, sk[s] + paOff(kk, 8 * w + 2 * k + kc));
            mma16816_full(sp[0], fq0[k][0], fq1[k][0], fq0[k][1], fq1[k][1], b[0], b[1]);
            mma16816_full(sp[1], fq0[k][0], fq1[k][0], fq0[k][1], fq1[k][1], b[2], b[3]);
        }
#pragma unroll
        for (int e = 0; e < 4; e++) ss[w][lane][e] = sp[0][e], ss[w][lane][4 + e] = sp[1][e];
        __syncthreads();
        float sc0[4], sc1[4], p0v[4], p1v[4], ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int x0 = (e >> 1) * 4 + (e & 1);
            int x1 = x0 + 2;
            unsigned kidx = i * PA_K + 8 * (e >> 1) + 2 * c + (e & 1);
            float v0 = ss[0][lane][x0] + ss[1][lane][x0] + ss[2][lane][x0] + ss[3][lane][x0];
            float v1 = ss[0][lane][x1] + ss[1][lane][x1] + ss[2][lane][x1] + ss[3][lane][x1];
            sc0[e] = kidx < nvis0 ? v0 : -INFINITY;
            sc1[e] = kidx < nvis1 ? v1 : -INFINITY;
        }
        float mt0 = fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3]));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
        float mn0 = fmaxf(m0, mt0), cr0 = exp2f(m0 - mn0);
#pragma unroll
        for (int e = 0; e < 4; e++) ps0 += p0v[e] = exp2f(sc0[e] - mn0);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        l0 = l0 * cr0 + ps0;
        m0 = mn0;

        float mt1 = fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3]));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
        float mn1 = fmaxf(m1, mt1), cr1 = exp2f(m1 - mn1);
#pragma unroll
        for (int e = 0; e < 4; e++) ps1 += p1v[e] = exp2f(sc1[e] - mn1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l1 = l1 * cr1 + ps1;
        m1 = mn1;

        unsigned pa0 = h2(p0v[0], p0v[1]), pa2 = h2(p0v[2], p0v[3]);
        unsigned pa1 = h2(p1v[0], p1v[1]), pa3 = h2(p1v[2], p1v[3]);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            unsigned b[4];
            ldsm4t(b, sv[s] + paOff(vk, 8 * w + j + vc));
            o[j][0] *= cr0; o[j][1] *= cr0; o[j][2] *= cr1; o[j][3] *= cr1;
            o[j + 1][0] *= cr0; o[j + 1][1] *= cr0; o[j + 1][2] *= cr1; o[j + 1][3] *= cr1;
            mma16816_full(o[j], pa0, pa1, pa2, pa3, b[0], b[1]);
            mma16816_full(o[j + 1], pa0, pa1, pa2, pa3, b[2], b[3]);
        }
        __syncthreads();
    }
    size_t ob0 = ((size_t)t0 * nh + g * 8 + r) * 256 + 64 * w + 2 * c;
    size_t ob1 = ((size_t)t1 * nh + g * 8 + r) * 256 + 64 * w + 2 * c;
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            size_t i0 = ob0 + 8 * j + e;
            out[i0] = o[j][e] / l0 * (1.f / (1.f + expf(-gate[i0])));
            if (has1) {
                size_t i1 = ob1 + 8 * j + e;
                out[i1] = o[j][2 + e] / l1 * (1.f / (1.f + expf(-gate[i1])));
            }
        }
}

// 4-token packed prefill attention for dense prefix (p0 + n <= kb * gsz):
// 8 warps = 2 token-pairs sharing sk/sv in smem, halving L2 K/V bandwidth and doubling occupancy.
extern "C" __global__ void __launch_bounds__(256, 2) k_pf_attend_tc4(const float *q, const float *gate,
    const unsigned short *K, const unsigned short *V, float *out, unsigned p0, unsigned n,
    unsigned nh, unsigned nkv, unsigned hd, float scale, unsigned toff) {
    __shared__ __align__(16) unsigned char sk[2][PA_K * 512], sv[2][PA_K * 512];
    __shared__ float ss[2][4][32][9];
    unsigned tb = blockIdx.x * 4;
    unsigned g = blockIdx.y, tid = threadIdx.x, pair = tid >> 7, w = (tid >> 5) & 3u, lane = tid & 31u;
    unsigned r = lane >> 2, c = lane & 3u, kvd = nkv * 256;
    unsigned t_last = min(tb + 3u, n - 1u);
    unsigned nvis_max = p0 + t_last + 1u;
    unsigned tiles = (nvis_max + PA_K - 1u) / PA_K;
    unsigned t0 = tb + pair * 2u, t1 = t0 + 1u;
    bool has0 = t0 < n, has1 = t1 < n;
    unsigned nvis0 = has0 ? (p0 + t0 + 1u) : 0u, nvis1 = has1 ? (p0 + t1 + 1u) : 0u;
    const float *qr0 = q + ((size_t)(has0 ? t0 : tb) * nh + g * 8u + r) * 256u + 64u * w;
    const float *qr1 = q + ((size_t)(has1 ? t1 : tb) * nh + g * 8u + r) * 256u + 64u * w;
    float qs = scale * 1.4426950408889634f;
    unsigned fq0[4][2], fq1[4][2];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        fq0[k][0] = has0 ? h2(qr0[16 * k + 2 * c] * qs, qr0[16 * k + 2 * c + 1] * qs) : 0u;
        fq0[k][1] = has0 ? h2(qr0[16 * k + 8 + 2 * c] * qs, qr0[16 * k + 9 + 2 * c] * qs) : 0u;
        fq1[k][0] = has1 ? h2(qr1[16 * k + 2 * c] * qs, qr1[16 * k + 2 * c + 1] * qs) : 0u;
        fq1[k][1] = has1 ? h2(qr1[16 * k + 8 + 2 * c] * qs, qr1[16 * k + 9 + 2 * c] * qs) : 0u;
    }
    auto load = [&](unsigned tile, int s) {
#pragma unroll
        for (int i = 0; i < PA_K * 32 / 256; i++) {
            unsigned e = tid + 256u * i, kr = e >> 5, ch = e & 31u, j = tile * PA_K + kr;
            bool ok = j < nvis_max;
            unsigned row = ok ? (j + toff) : 0u;
            size_t o = (size_t)row * kvd + g * 256u + ch * 8u;
            cpa16(sk[s] + paOff(kr, ch), K + o, ok);
            cpa16(sv[s] + paOff(kr, ch), V + o, ok);
        }
    };
    float o[8][4], m0 = -INFINITY, l0 = 0.f, m1 = -INFINITY, l1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    load(0, 0);
    cpaCommit();
    unsigned kk = (lane & 7u) + 8u * (lane >> 4), kc = (lane >> 3) & 1u;
    unsigned vk = (lane & 7u) + 8u * ((lane >> 3) & 1u), vc = lane >> 4;
    for (unsigned i = 0; i < tiles; i++) {
        int s = i & 1;
        if (i + 1 < tiles) load(i + 1, s ^ 1);
        cpaCommit();
        cpaWait<1>();
        __syncthreads();
        float sp[2][4] = {};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned b[4];
            ldsm4(b, sk[s] + paOff(kk, 8u * w + 2u * k + kc));
            mma16816_full(sp[0], fq0[k][0], fq1[k][0], fq0[k][1], fq1[k][1], b[0], b[1]);
            mma16816_full(sp[1], fq0[k][0], fq1[k][0], fq0[k][1], fq1[k][1], b[2], b[3]);
        }
#pragma unroll
        for (int e = 0; e < 4; e++) ss[pair][w][lane][e] = sp[0][e], ss[pair][w][lane][4 + e] = sp[1][e];
        __syncthreads();
        float sc0[4], sc1[4], p0v[4], p1v[4], ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int x0 = (e >> 1) * 4 + (e & 1);
            int x1 = x0 + 2;
            unsigned kidx = i * PA_K + 8u * (e >> 1) + 2u * c + (e & 1);
            float v0 = ss[pair][0][lane][x0] + ss[pair][1][lane][x0] + ss[pair][2][lane][x0] + ss[pair][3][lane][x0];
            float v1 = ss[pair][0][lane][x1] + ss[pair][1][lane][x1] + ss[pair][2][lane][x1] + ss[pair][3][lane][x1];
            sc0[e] = kidx < nvis0 ? v0 : -INFINITY;
            sc1[e] = kidx < nvis1 ? v1 : -INFINITY;
        }
        float mt0 = fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3]));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
        float mn0 = fmaxf(m0, mt0);
        float cr0 = (m0 > -INFINITY) ? exp2f(m0 - mn0) : 1.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            p0v[e] = sc0[e] > -INFINITY ? exp2f(sc0[e] - mn0) : 0.f;
            ps0 += p0v[e];
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        l0 = l0 * cr0 + ps0;
        m0 = mn0;

        float mt1 = fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3]));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
        float mn1 = fmaxf(m1, mt1);
        float cr1 = (m1 > -INFINITY) ? exp2f(m1 - mn1) : 1.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            p1v[e] = sc1[e] > -INFINITY ? exp2f(sc1[e] - mn1) : 0.f;
            ps1 += p1v[e];
        }
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l1 = l1 * cr1 + ps1;
        m1 = mn1;

        unsigned pa0 = h2(p0v[0], p0v[1]), pa2 = h2(p0v[2], p0v[3]);
        unsigned pa1 = h2(p1v[0], p1v[1]), pa3 = h2(p1v[2], p1v[3]);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            unsigned b[4];
            ldsm4t(b, sv[s] + paOff(vk, 8u * w + j + vc));
            o[j][0] *= cr0; o[j][1] *= cr0; o[j][2] *= cr1; o[j][3] *= cr1;
            o[j + 1][0] *= cr0; o[j + 1][1] *= cr0; o[j + 1][2] *= cr1; o[j + 1][3] *= cr1;
            mma16816_full(o[j], pa0, pa1, pa2, pa3, b[0], b[1]);
            mma16816_full(o[j + 1], pa0, pa1, pa2, pa3, b[2], b[3]);
        }
        __syncthreads();
    }
    size_t ob0 = ((size_t)t0 * nh + g * 8u + r) * 256u + 64u * w + 2u * c;
    size_t ob1 = ((size_t)t1 * nh + g * 8u + r) * 256u + 64u * w + 2u * c;
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            if (has0) {
                size_t i0 = ob0 + 8 * j + e;
                out[i0] = o[j][e] / l0 * (1.f / (1.f + expf(-gate[i0])));
            }
            if (has1) {
                size_t i1 = ob1 + 8 * j + e;
                out[i1] = o[j][2 + e] / l1 * (1.f / (1.f + expf(-gate[i1])));
            }
        }
}

// 2-token packed m16n8k16 sparse attention (rep = 8, hd = 256, gsz dividing 16, kb <= 512,
// ng1 <= 65536): merges consecutive tokens' selected groups via a bitset in sk (before the
// main loop) so shared K/V groups load once and fill all 16 M-rows of each tensor-core MMA.
extern "C" __global__ void __launch_bounds__(128) k_pf_attend_tc2_sparse(const float *q, const float *gate,
    const unsigned short *K, const unsigned short *V, const unsigned *sel, float *out, unsigned p0, unsigned n,
    unsigned nh, unsigned nkv, unsigned hd, unsigned gsz, unsigned kb, float scale, unsigned toff) {
    __shared__ __align__(16) unsigned char sk[2][PA_K * 512], sv[2][PA_K * 512];
    __shared__ float ss[4][32][9];
    __shared__ unsigned su_grp[1024];
    __shared__ unsigned char su_msk[1024];
    __shared__ unsigned s_nu;
    unsigned t0 = blockIdx.x * 2, t1 = t0 + 1;
    bool has1 = t1 < n;
    unsigned g = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    unsigned r = lane >> 2, c = lane & 3, kvd = nkv * 256;
    unsigned n_tok0 = p0 + t0 + 1, n_tok1 = has1 ? (p0 + t1 + 1) : n_tok0;
    unsigned ng0 = n_tok0 / gsz, ns0 = min(ng0, kb), ts0 = ng0 * gsz;
    unsigned ng1 = n_tok1 / gsz, ns1 = min(ng1, kb), ts1 = ng1 * gsz;
    const unsigned *st0 = sel + (size_t)t0 * kb;
    const unsigned *st1 = sel + (size_t)(has1 ? t1 : t0) * kb;
    unsigned max_words = (ng1 + 31u) >> 5;
    unsigned *bits0 = (unsigned *)sk[0];
    unsigned *bits1 = (unsigned *)sk[1];
    for (unsigned i = tid; i < max_words; i += 128) bits0[i] = 0u, bits1[i] = 0u;
    if (tid == 0) s_nu = ns0;
    __syncthreads();
    for (unsigned i = tid; i < ns0; i += 128) {
        unsigned gr = st0[i];
        if (gr < ng0) atomicOr(bits0 + (gr >> 5), 1u << (gr & 31));
    }
    if (has1) {
        for (unsigned i = tid; i < ns1; i += 128) {
            unsigned gr = st1[i];
            if (gr < ng1) atomicOr(bits1 + (gr >> 5), 1u << (gr & 31));
        }
    }
    __syncthreads();
    for (unsigned i = tid; i < ns0; i += 128) {
        unsigned gr = st0[i];
        bool valid = gr < ng0;
        su_grp[i] = valid ? gr : 0u;
        unsigned m = valid ? 1u : 0u;
        if (valid && has1 && gr < ng1 && ((bits1[gr >> 5] >> (gr & 31)) & 1u)) m |= 2u;
        su_msk[i] = (unsigned char)m;
    }
    if (has1 && w == 0) {
        unsigned nu = ns0;
        for (unsigned base = 0; base < ns1; base += 32) {
            unsigned idx = base + lane;
            unsigned gr = idx < ns1 ? st1[idx] : 0u;
            bool only1 = idx < ns1 && gr < ng1 && (gr >= ng0 || (((bits0[gr >> 5] >> (gr & 31)) & 1u) == 0u));
            unsigned mask = __ballot_sync(0xffffffffu, only1);
            if (only1) {
                unsigned pos = nu + __popc(mask & ((1u << lane) - 1u));
                su_grp[pos] = gr;
                su_msk[pos] = 2u;
            }
            nu += __popc(mask);
        }
        if (lane == 0) s_nu = nu;
    }
    __syncthreads();
    unsigned nu = s_nu;
    unsigned gpt = PA_K / gsz; // groups packed into one PA_K=16 tile
    unsigned sel_tiles = (nu + gpt - 1) / gpt;
    unsigned tail_n = n_tok1 - ts0; // 0..gsz (always <= PA_K)
    unsigned tail_tiles = tail_n > 0 ? 1u : 0u;
    unsigned tiles = sel_tiles + tail_tiles;

    const float *qr0 = q + ((size_t)t0 * nh + g * 8 + r) * 256 + 64 * w;
    const float *qr1 = q + ((size_t)(has1 ? t1 : t0) * nh + g * 8 + r) * 256 + 64 * w;
    float qs = scale * 1.4426950408889634f;
    unsigned fq0[4][2], fq1[4][2];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        fq0[k][0] = h2(qr0[16 * k + 2 * c] * qs, qr0[16 * k + 2 * c + 1] * qs);
        fq0[k][1] = h2(qr0[16 * k + 8 + 2 * c] * qs, qr0[16 * k + 9 + 2 * c] * qs);
        fq1[k][0] = has1 ? h2(qr1[16 * k + 2 * c] * qs, qr1[16 * k + 2 * c + 1] * qs) : 0u;
        fq1[k][1] = has1 ? h2(qr1[16 * k + 8 + 2 * c] * qs, qr1[16 * k + 9 + 2 * c] * qs) : 0u;
    }
    auto load = [&](unsigned tile, int s) {
        bool is_tail = tile >= sel_tiles;
#pragma unroll
        for (int i = 0; i < PA_K * 32 / 128; i++) {
            unsigned e = tid + 128 * i, kr = e >> 5, ch = e & 31;
            bool ok;
            unsigned row = 0;
            if (!is_tail) {
                unsigned u = tile * gpt + (kr / gsz);
                ok = u < nu;
                if (ok) row = su_grp[u] * gsz + (kr % gsz);
            } else {
                ok = kr < tail_n;
                if (ok) row = ts0 + kr + toff;
            }
            size_t o = (size_t)row * kvd + g * 256 + ch * 8;
            cpa16(sk[s] + paOff(kr, ch), K + o, ok);
            cpa16(sv[s] + paOff(kr, ch), V + o, ok);
        }
    };
    float o[8][4], m0 = -INFINITY, l0 = 0.f, m1 = -INFINITY, l1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    load(0, 0);
    cpaCommit();
    unsigned kk = (lane & 7) + 8 * (lane >> 4), kc = (lane >> 3) & 1;
    unsigned vk = (lane & 7) + 8 * ((lane >> 3) & 1), vc = lane >> 4;
    for (unsigned i = 0; i < tiles; i++) {
        int s = i & 1;
        if (i + 1 < tiles) load(i + 1, s ^ 1);
        cpaCommit();
        cpaWait<1>();
        __syncthreads();
        float sp[2][4] = {};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned b[4];
            ldsm4(b, sk[s] + paOff(kk, 8 * w + 2 * k + kc));
            mma16816_full(sp[0], fq0[k][0], fq1[k][0], fq0[k][1], fq1[k][1], b[0], b[1]);
            mma16816_full(sp[1], fq0[k][0], fq1[k][0], fq0[k][1], fq1[k][1], b[2], b[3]);
        }
#pragma unroll
        for (int e = 0; e < 4; e++) ss[w][lane][e] = sp[0][e], ss[w][lane][4 + e] = sp[1][e];
        __syncthreads();
        bool is_tail = i >= sel_tiles;
        bool ok0[4], ok1[4];
        float sc0[4], sc1[4], p0v[4], p1v[4], ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int x0 = (e >> 1) * 4 + (e & 1);
            int x1 = x0 + 2;
            unsigned kr = 8 * (e >> 1) + 2 * c + (e & 1);
            float v0 = ss[0][lane][x0] + ss[1][lane][x0] + ss[2][lane][x0] + ss[3][lane][x0];
            float v1 = ss[0][lane][x1] + ss[1][lane][x1] + ss[2][lane][x1] + ss[3][lane][x1];
            if (!is_tail) {
                unsigned u = i * gpt + (kr / gsz);
                unsigned char msk = u < nu ? su_msk[u] : 0u;
                ok0[e] = (msk & 1u) != 0;
                ok1[e] = (msk & 2u) != 0;
            } else {
                unsigned pos = ts0 + kr;
                ok0[e] = pos >= ts0 && pos < n_tok0;
                ok1[e] = has1 && pos >= ts1 && pos < n_tok1;
            }
            sc0[e] = ok0[e] ? v0 : -INFINITY;
            sc1[e] = ok1[e] ? v1 : -INFINITY;
        }
        float mt0 = fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3]));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
        float mn0 = fmaxf(m0, mt0);
        float cr0 = (m0 > -INFINITY) ? exp2f(m0 - mn0) : 1.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            p0v[e] = ok0[e] ? exp2f(sc0[e] - mn0) : 0.f;
            ps0 += p0v[e];
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        l0 = l0 * cr0 + ps0;
        m0 = mn0;

        float mt1 = fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3]));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
        float mn1 = fmaxf(m1, mt1);
        float cr1 = (m1 > -INFINITY) ? exp2f(m1 - mn1) : 1.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            p1v[e] = ok1[e] ? exp2f(sc1[e] - mn1) : 0.f;
            ps1 += p1v[e];
        }
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l1 = l1 * cr1 + ps1;
        m1 = mn1;

        unsigned pa0 = h2(p0v[0], p0v[1]), pa2 = h2(p0v[2], p0v[3]);
        unsigned pa1 = h2(p1v[0], p1v[1]), pa3 = h2(p1v[2], p1v[3]);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            unsigned b[4];
            ldsm4t(b, sv[s] + paOff(vk, 8 * w + j + vc));
            o[j][0] *= cr0; o[j][1] *= cr0; o[j][2] *= cr1; o[j][3] *= cr1;
            o[j + 1][0] *= cr0; o[j + 1][1] *= cr0; o[j + 1][2] *= cr1; o[j + 1][3] *= cr1;
            mma16816_full(o[j], pa0, pa1, pa2, pa3, b[0], b[1]);
            mma16816_full(o[j + 1], pa0, pa1, pa2, pa3, b[2], b[3]);
        }
        __syncthreads();
    }
    size_t ob0 = ((size_t)t0 * nh + g * 8 + r) * 256 + 64 * w + 2 * c;
    size_t ob1 = ((size_t)t1 * nh + g * 8 + r) * 256 + 64 * w + 2 * c;
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            size_t i0 = ob0 + 8 * j + e;
            out[i0] = o[j][e] / l0 * (1.f / (1.f + expf(-gate[i0])));
            if (has1) {
                size_t i1 = ob1 + 8 * j + e;
                out[i1] = o[j][2 + e] / l1 * (1.f / (1.f + expf(-gate[i1])));
            }
        }
}

// 4-token packed m16n8k16 sparse attention (rep = 8, hd = 256, gsz dividing 16, kb <= 512,
// ng3 <= 32768): 8 warps = 2 token-pairs sharing sk/sv in smem, cutting L2 K/V bandwidth ~2x.
extern "C" __global__ void __launch_bounds__(256, 2) k_pf_attend_tc4_sparse(const float *q, const float *gate,
    const unsigned short *K, const unsigned short *V, const unsigned *sel, float *out, unsigned p0, unsigned n,
    unsigned nh, unsigned nkv, unsigned hd, unsigned gsz, unsigned kb, float scale, unsigned toff) {
    __shared__ __align__(16) unsigned char sk[2][PA_K * 512], sv[2][PA_K * 512];
    __shared__ float ss[2][4][32][9];
    __shared__ unsigned short su_grp[2048];
    __shared__ unsigned char su_msk[2048];
    __shared__ unsigned s_nu;
    unsigned tb = blockIdx.x * 4;
    unsigned g = blockIdx.y, tid = threadIdx.x, pair = tid >> 7, w = (tid >> 5) & 3u, lane = tid & 31u;
    unsigned r = lane >> 2, c = lane & 3u, kvd = nkv * 256;
    unsigned t_last = min(tb + 3u, n - 1u);
    unsigned n_tok_first = p0 + tb + 1u;
    unsigned n_tok_last = p0 + t_last + 1u;
    unsigned ng_first = n_tok_first / gsz, ns_first = min(ng_first, kb), ts_base = ng_first * gsz;
    unsigned ng_last = n_tok_last / gsz;
    unsigned max_words = (ng_last + 7u) >> 3;
    unsigned *gmask = (unsigned *)sk[0]; // 16 KB = 4096 u32s = 32768 groups (4 bits/group)
    for (unsigned i = tid; i < max_words; i += 256u) gmask[i] = 0u;
    if (tid == 0u) s_nu = ns_first;
    __syncthreads();
#pragma unroll
    for (unsigned ti = 0u; ti < 4u; ti++) {
        unsigned tk = tb + ti;
        if (tk < n) {
            unsigned ngk = (p0 + tk + 1u) / gsz, nsk = min(ngk, kb);
            const unsigned *stk = sel + (size_t)tk * kb;
            for (unsigned i = tid; i < nsk; i += 256u) {
                unsigned gr = stk[i];
                if (gr < ngk) atomicOr(gmask + (gr >> 3), (1u << ti) << ((gr & 7u) * 4u));
            }
        }
    }
    __syncthreads();
    const unsigned *st_first = sel + (size_t)tb * kb;
    for (unsigned i = tid; i < ns_first; i += 256u) {
        unsigned gr = st_first[i];
        bool valid = gr < ng_first;
        su_grp[i] = valid ? (unsigned short)gr : (unsigned short)0;
        unsigned m = valid ? ((gmask[gr >> 3] >> ((gr & 7u) * 4u)) & 0xFu) : 0u;
        su_msk[i] = (unsigned char)m;
    }
    if (tid < 32u) {
        unsigned nu = ns_first;
#pragma unroll
        for (unsigned ti = 1u; ti < 4u; ti++) {
            unsigned tk = tb + ti;
            if (tk < n) {
                unsigned ngk = (p0 + tk + 1u) / gsz, nsk = min(ngk, kb);
                const unsigned *stk = sel + (size_t)tk * kb;
                unsigned prev_bits = (1u << ti) - 1u;
                for (unsigned base = 0u; base < nsk; base += 32u) {
                    unsigned idx = base + lane;
                    unsigned gr = idx < nsk ? stk[idx] : 0u;
                    unsigned m = (idx < nsk && gr < ngk) ? ((gmask[gr >> 3] >> ((gr & 7u) * 4u)) & 0xFu) : 0u;
                    bool uniq = idx < nsk && gr < ngk && ((m & prev_bits) == 0u);
                    unsigned mask = __ballot_sync(0xffffffffu, uniq);
                    if (uniq) {
                        unsigned pos = nu + __popc(mask & ((1u << lane) - 1u));
                        su_grp[pos] = (unsigned short)gr;
                        su_msk[pos] = (unsigned char)m;
                    }
                    nu += __popc(mask);
                }
            }
        }
        if (lane == 0u) s_nu = nu;
    }
    __syncthreads();
    unsigned nu = s_nu;
    unsigned gpt = PA_K / gsz;
    unsigned sel_tiles = (nu + gpt - 1u) / gpt;
    unsigned tail_n = n_tok_last - ts_base;
    unsigned tail_tiles = (tail_n + PA_K - 1u) / PA_K;
    unsigned tiles = sel_tiles + tail_tiles;

    unsigned t0 = tb + pair * 2u, t1 = t0 + 1u;
    bool has0 = t0 < n, has1 = t1 < n;
    unsigned n_tok0 = has0 ? (p0 + t0 + 1u) : 0u, n_tok1 = has1 ? (p0 + t1 + 1u) : 0u;
    unsigned ts0 = (n_tok0 / gsz) * gsz, ts1 = (n_tok1 / gsz) * gsz;
    const float *qr0 = q + ((size_t)(has0 ? t0 : tb) * nh + g * 8u + r) * 256u + 64u * w;
    const float *qr1 = q + ((size_t)(has1 ? t1 : tb) * nh + g * 8u + r) * 256u + 64u * w;
    float qs = scale * 1.4426950408889634f;
    unsigned fq0[4][2], fq1[4][2];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        fq0[k][0] = has0 ? h2(qr0[16 * k + 2 * c] * qs, qr0[16 * k + 2 * c + 1] * qs) : 0u;
        fq0[k][1] = has0 ? h2(qr0[16 * k + 8 + 2 * c] * qs, qr0[16 * k + 9 + 2 * c] * qs) : 0u;
        fq1[k][0] = has1 ? h2(qr1[16 * k + 2 * c] * qs, qr1[16 * k + 2 * c + 1] * qs) : 0u;
        fq1[k][1] = has1 ? h2(qr1[16 * k + 8 + 2 * c] * qs, qr1[16 * k + 9 + 2 * c] * qs) : 0u;
    }
    auto load = [&](unsigned tile, int s) {
        bool is_tail = tile >= sel_tiles;
#pragma unroll
        for (int i = 0; i < PA_K * 32 / 256; i++) {
            unsigned e = tid + 256u * i, kr = e >> 5, ch = e & 31u;
            bool ok;
            unsigned row = 0u;
            if (!is_tail) {
                unsigned u = tile * gpt + (kr / gsz);
                ok = u < nu;
                if (ok) row = (unsigned)su_grp[u] * gsz + (kr % gsz);
            } else {
                unsigned pos_off = (tile - sel_tiles) * PA_K + kr;
                ok = pos_off < tail_n;
                if (ok) row = ts_base + pos_off + toff;
            }
            size_t o = (size_t)row * kvd + g * 256u + ch * 8u;
            cpa16(sk[s] + paOff(kr, ch), K + o, ok);
            cpa16(sv[s] + paOff(kr, ch), V + o, ok);
        }
    };
    float o[8][4], m0 = -INFINITY, l0 = 0.f, m1 = -INFINITY, l1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    load(0, 0);
    cpaCommit();
    unsigned kk = (lane & 7u) + 8u * (lane >> 4), kc = (lane >> 3) & 1u;
    unsigned vk = (lane & 7u) + 8u * ((lane >> 3) & 1u), vc = lane >> 4;
    unsigned pshift = pair * 2u;
    for (unsigned i = 0; i < tiles; i++) {
        int s = i & 1;
        if (i + 1 < tiles) load(i + 1, s ^ 1);
        cpaCommit();
        cpaWait<1>();
        __syncthreads();
        float sp[2][4] = {};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned b[4];
            ldsm4(b, sk[s] + paOff(kk, 8u * w + 2u * k + kc));
            mma16816_full(sp[0], fq0[k][0], fq1[k][0], fq0[k][1], fq1[k][1], b[0], b[1]);
            mma16816_full(sp[1], fq0[k][0], fq1[k][0], fq0[k][1], fq1[k][1], b[2], b[3]);
        }
#pragma unroll
        for (int e = 0; e < 4; e++) ss[pair][w][lane][e] = sp[0][e], ss[pair][w][lane][4 + e] = sp[1][e];
        __syncthreads();
        bool is_tail = i >= sel_tiles;
        bool ok0[4], ok1[4];
        float sc0[4], sc1[4], p0v[4], p1v[4], ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int x0 = (e >> 1) * 4 + (e & 1);
            int x1 = x0 + 2;
            unsigned kr = 8u * (e >> 1) + 2u * c + (e & 1);
            float v0 = ss[pair][0][lane][x0] + ss[pair][1][lane][x0] + ss[pair][2][lane][x0] + ss[pair][3][lane][x0];
            float v1 = ss[pair][0][lane][x1] + ss[pair][1][lane][x1] + ss[pair][2][lane][x1] + ss[pair][3][lane][x1];
            if (!is_tail) {
                unsigned u = i * gpt + (kr / gsz);
                unsigned msk = u < nu ? ((unsigned)su_msk[u] >> pshift) : 0u;
                ok0[e] = has0 && ((msk & 1u) != 0u);
                ok1[e] = has1 && ((msk & 2u) != 0u);
            } else {
                unsigned pos = ts_base + (i - sel_tiles) * PA_K + kr;
                ok0[e] = has0 && pos >= ts0 && pos < n_tok0;
                ok1[e] = has1 && pos >= ts1 && pos < n_tok1;
            }
            sc0[e] = ok0[e] ? v0 : -INFINITY;
            sc1[e] = ok1[e] ? v1 : -INFINITY;
        }
        float mt0 = fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3]));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
        float mn0 = fmaxf(m0, mt0);
        float cr0 = (m0 > -INFINITY) ? exp2f(m0 - mn0) : 1.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            p0v[e] = ok0[e] ? exp2f(sc0[e] - mn0) : 0.f;
            ps0 += p0v[e];
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        l0 = l0 * cr0 + ps0;
        m0 = mn0;

        float mt1 = fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3]));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
        float mn1 = fmaxf(m1, mt1);
        float cr1 = (m1 > -INFINITY) ? exp2f(m1 - mn1) : 1.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            p1v[e] = ok1[e] ? exp2f(sc1[e] - mn1) : 0.f;
            ps1 += p1v[e];
        }
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l1 = l1 * cr1 + ps1;
        m1 = mn1;

        unsigned pa0 = h2(p0v[0], p0v[1]), pa2 = h2(p0v[2], p0v[3]);
        unsigned pa1 = h2(p1v[0], p1v[1]), pa3 = h2(p1v[2], p1v[3]);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            unsigned b[4];
            ldsm4t(b, sv[s] + paOff(vk, 8u * w + j + vc));
            o[j][0] *= cr0; o[j][1] *= cr0; o[j][2] *= cr1; o[j][3] *= cr1;
            o[j + 1][0] *= cr0; o[j + 1][1] *= cr0; o[j + 1][2] *= cr1; o[j + 1][3] *= cr1;
            mma16816_full(o[j], pa0, pa1, pa2, pa3, b[0], b[1]);
            mma16816_full(o[j + 1], pa0, pa1, pa2, pa3, b[2], b[3]);
        }
        __syncthreads();
    }
    size_t ob0 = ((size_t)t0 * nh + g * 8u + r) * 256u + 64u * w + 2u * c;
    size_t ob1 = ((size_t)t1 * nh + g * 8u + r) * 256u + 64u * w + 2u * c;
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            if (has0) {
                size_t i0 = ob0 + 8 * j + e;
                out[i0] = o[j][e] / l0 * (1.f / (1.f + expf(-gate[i0])));
            }
            if (has1) {
                size_t i1 = ob1 + 8 * j + e;
                out[i1] = o[j][2 + e] / l1 * (1.f / (1.f + expf(-gate[i1])));
            }
        }
}

// ---- prefill routed experts on sm_80+ int8 mma m16n8k32 + cp.async double buffering ----

#define XP80_TN 32
#define XP80_S 144

template <int S> __device__ __forceinline__ unsigned nib4_80(unsigned b, int h) {
    return (((b >> (4 * h)) & 0xFu) * (0x00204081u << S)) & (0x01010101u << S);
}

template <bool BP3, bool STRIDED>
__device__ __forceinline__ void xpTile80(const unsigned char *w, const unsigned short *sc, const uint4 *work,
                                         const signed char *xq, const float *xs, const unsigned *order, unsigned k,
                                         float *out, unsigned rows, unsigned cols, size_t slot_stride) {
    const unsigned TB = BP3 ? 384 : 512;
    __shared__ __align__(16) unsigned char raw[2][8 * 512];
    __shared__ __align__(16) signed char sW[64 * XP80_S];
    __shared__ __align__(16) signed char sX[2][XP80_TN * XP80_S];
    __shared__ unsigned sws[2][64]; // f16 scale as u16 in low bits (via cp.async or load)
    __shared__ float sxs[2][2 * XP80_TN];
    __shared__ unsigned srow[XP80_TN];
    uint4 it = work[blockIdx.y];
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned ng = cols / 128, rt0 = blockIdx.x * 8;
    const unsigned char *m = w + (size_t)it.x * (STRIDED ? slot_stride : (size_t)(rows / 8) * ng * TB);
    const unsigned short *ms = STRIDED
        ? (const unsigned short *)((const unsigned char *)sc + (size_t)it.x * slot_stride)
        : sc + (size_t)it.x * rows * ng;
    if (tid < XP80_TN) srow[tid] = tid < it.z ? (order ? order[it.y + tid] / k : it.y + tid) : 0xffffffffu;
    __syncthreads();
    auto load = [&](unsigned g, int s) {
        if (tid < 8 * TB / 16) {
            const unsigned char *src = m + ((size_t)(rt0 + tid / (TB / 16)) * ng + g) * TB + (tid % (TB / 16)) * 16;
            cpa16(raw[s] + tid * 16, src, true);
        }
        unsigned t = tid >> 3;
        bool ok = srow[t] != 0xffffffffu;
        const signed char *xsrc = ok ? (xq + (size_t)srow[t] * cols + g * 128 + (tid & 7) * 16) : xq;
        cpa16(sX[s] + t * XP80_S + (tid & 7) * 16, xsrc, ok);
        if (tid < 64) {
            sws[s][tid] = ms[((size_t)(rt0 + (tid >> 3)) * ng + g) * 8 + (tid & 7)];
        } else if (tid < 64 + 2 * XP80_TN) {
            unsigned j = tid - 64;
            bool okx = srow[j >> 1] != 0xffffffffu;
            cpa4(&sxs[s][j], okx ? (xs + (size_t)srow[j >> 1] * (cols / 64) + g * 2 + (j & 1)) : xs, okx);
        }
    };
    float acc[2][4];
#pragma unroll
    for (int j = 0; j < 2; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    load(0, 0);
    cpaCommit();
    unsigned wr = (wp & 3) * 16, wt = (wp >> 2) * 16;
    unsigned la = ((lane & 7) + 8 * ((lane >> 3) & 1)) * XP80_S + 16 * (lane >> 4);
    unsigned lb = ((lane & 7) + 8 * (lane >> 4)) * XP80_S + 16 * ((lane >> 3) & 1);
    for (unsigned g = 0; g < ng; g++) {
        int s = g & 1;
        if (g + 1 < ng) load(g + 1, s ^ 1);
        cpaCommit();
        cpaWait<1>();
        __syncthreads();
#pragma unroll
        for (unsigned i = tid; i < 64 * 16; i += 256) {
            unsigned r = i >> 4, sc_i = i & 15, rt = r >> 3, rr = r & 7, lo, hi;
            if (BP3) {
                const unsigned char *p = raw[s] + rt * 384 + sc_i * 24 + (rr >> 2) * 12 + (rr & 3);
                unsigned b0 = p[0], b1 = p[4], b2 = p[8];
                lo = ((nib4_80<1>(b0, 0) | nib4_80<2>(b1, 0) | nib4_80<3>(b2, 0)) + 0x79797979u) ^ 0x80808080u;
                hi = ((nib4_80<1>(b0, 1) | nib4_80<2>(b1, 1) | nib4_80<3>(b2, 1)) + 0x79797979u) ^ 0x80808080u;
            } else {
                unsigned v = *(const unsigned *)(raw[s] + rt * 512 + sc_i * 32 + rr * 4);
                unsigned a = v & 0x0F0F0F0Fu, b = (v >> 4) & 0x0F0F0F0Fu;
                lo = ((__byte_perm(a, b, 0x5140) << 1) + 0x71717171u) ^ 0x80808080u;
                hi = ((__byte_perm(a, b, 0x7362) << 1) + 0x71717171u) ^ 0x80808080u;
            }
            *(uint2 *)(sW + r * XP80_S + sc_i * 8) = make_uint2(lo, hi);
        }
        __syncthreads();
        float ws0 = 0.5f * __half2float(__ushort_as_half((unsigned short)sws[s][wr + (lane >> 2)]));
        float ws1 = 0.5f * __half2float(__ushort_as_half((unsigned short)sws[s][wr + 8 + (lane >> 2)]));
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int ci[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                unsigned fa[4], fb[4];
                ldsm4(fa, sW + wr * XP80_S + h * 64 + kk * 32 + la);
                ldsm4(fb, sX[s] + wt * XP80_S + h * 64 + kk * 32 + lb);
                mma16832(ci[0], fa, fb[0], fb[1]);
                mma16832(ci[1], fa, fb[2], fb[3]);
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float x0 = sxs[s][(wt + 8 * j + 2 * (lane & 3)) * 2 + h];
                float x1 = sxs[s][(wt + 8 * j + 2 * (lane & 3) + 1) * 2 + h];
                acc[j][0] += i2f(ci[j][0]) * ws0 * x0;
                acc[j][1] += i2f(ci[j][1]) * ws0 * x1;
                acc[j][2] += i2f(ci[j][2]) * ws1 * x0;
                acc[j][3] += i2f(ci[j][3]) * ws1 * x1;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            unsigned t = wt + 8 * j + 2 * (lane & 3) + (e & 1);
            unsigned row = blockIdx.x * 64 + wr + (lane >> 2) + 8 * (e >> 1);
            if (t < it.z) out[(size_t)(it.y + t) * rows + row] = acc[j][e];
        }
}

extern "C" __global__ void __launch_bounds__(256) k_xpf_gu_tc80(const unsigned char *w, const unsigned short *sc, const uint4 *work,
                                                                const signed char *xq, const float *xs, const unsigned *order,
                                                                unsigned k, float *out, unsigned rows, unsigned cols) {
    xpTile80<true, false>(w, sc, work, xq, xs, order, k, out, rows, cols, 0);
}

extern "C" __global__ void __launch_bounds__(256) k_xpf_dn_tc80(const unsigned char *w, const unsigned short *sc, const uint4 *work,
                                                                const signed char *xq, const float *xs, float *out,
                                                                unsigned rows, unsigned cols) {
    xpTile80<false, false>(w, sc, work, xq, xs, nullptr, 1, out, rows, cols, 0);
}

extern "C" __global__ void __launch_bounds__(256) k_xpf_gu_res_tc80(const unsigned char *w, const unsigned short *sc, const uint4 *work,
                                                                    const signed char *xq, const float *xs, const unsigned *order,
                                                                    unsigned k, float *out, unsigned rows, unsigned cols,
                                                                    unsigned long long slot_stride) {
    xpTile80<true, true>(w, sc, work, xq, xs, order, k, out, rows, cols, (size_t)slot_stride);
}

extern "C" __global__ void __launch_bounds__(256) k_xpf_dn_res_tc80(const unsigned char *w, const unsigned short *sc, const uint4 *work,
                                                                    const signed char *xq, const float *xs, float *out,
                                                                    unsigned rows, unsigned cols, unsigned long long slot_stride) {
    xpTile80<false, true>(w, sc, work, xq, xs, nullptr, 1, out, rows, cols, (size_t)slot_stride);
}

// ---- TF32 Tensor Core chunkwise GDN (cc 8.0+): mma.sync.aligned.m16n8k8 ----
// Keeps full f32 exponent range across unbounded S/U/W states and ~21-22 bit mantissa via
// 2-term TF32 split, while reusing sD across W->K and swizzling sS to avoid bank conflicts.

__device__ __forceinline__ float gdnSigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float gdnSilu(float x) { return x / (1.f + expf(-x)); }

__device__ __forceinline__ unsigned toTf32(float x) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ unsigned toTf32Lo(float x, unsigned hi) {
    float rem = x - __uint_as_float(hi);
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(rem));
    return r;
}

__device__ __forceinline__ void mma1688Tf32(float *d, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                            unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool EXACT>
__device__ __forceinline__ void mma1688A(float *d, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned al0, unsigned al1, unsigned al2, unsigned al3,
                                         float bf0, float bf1) {
    unsigned b0 = toTf32(bf0), b1 = toTf32(bf1);
    mma1688Tf32(d, a0, a1, a2, a3, b0, b1);
    if (EXACT) {
        unsigned bl0 = toTf32Lo(bf0, b0), bl1 = toTf32Lo(bf1, b1);
        mma1688Tf32(d, a0, a1, a2, a3, bl0, bl1);
        mma1688Tf32(d, al0, al1, al2, al3, b0, b1);
    }
}

#define GC80 64

template <bool EXACT>
__device__ __forceinline__ void gdnPrepTc(const float *qkv, unsigned cd, unsigned key_dim, const float *a,
                                          const float *b, const float *a_exp, const float *dt_bias,
                                          float *scr, unsigned rep, unsigned nv, unsigned n) {
    __shared__ __align__(16) float sk[GC80][68];
    __shared__ __align__(16) float sA[GC80][GC80];
    __shared__ float sL[GC80], sB[GC80];
    unsigned h = blockIdx.x, t0 = blockIdx.y * GC80, tid = threadIdx.x, np = gridDim.y * GC80;
    const float *kg = qkv + key_dim + (h / rep) * 128;
    float *W = scr + (size_t)h * np * 128, *U = scr + ((size_t)nv + h) * np * 128;
    if (tid < GC80) {
        unsigned t = t0 + tid;
        float lg = 0.f, bt = 0.f;
        if (t < n) {
            float ax = a[(size_t)t * nv + h] + dt_bias[h];
            lg = -a_exp[h] * (ax > 20.f ? ax : log1pf(__expf(ax)));
            bt = gdnSigm(b[(size_t)t * nv + h]);
        }
        sL[tid] = lg;
        sB[tid] = bt;
    }
    __syncthreads();
    if (tid == 0)
        for (int i = 1; i < GC80; i++) sL[i] += sL[i - 1];
    // Gram K K^T: 8 warps cover 64x64 as 4 row-warps x 2 col-warps (16x32 each, 4 m16n8 tiles)
    unsigned w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    unsigned wr = w >> 1, wc = w & 1;
    float acc[4][4] = {};
    for (unsigned hf = 0; hf < 2; hf++) {
        __syncthreads();
        for (unsigned e = tid; e < GC80 * 16; e += 256) {
            unsigned t = e >> 4, d = (e & 15) * 4;
            *(float4 *)&sk[t][d] = t0 + t < n ? *(const float4 *)(kg + (size_t)(t0 + t) * cd + hf * 64 + d) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
        if (wc * 32 < (wr + 1) * 16) {
            for (int k = 0; k < 64; k += 8) {
                float af0 = sk[wr * 16 + g][k + c], af1 = sk[wr * 16 + g + 8][k + c];
                float af2 = sk[wr * 16 + g][k + c + 4], af3 = sk[wr * 16 + g + 8][k + c + 4];
                unsigned a0 = toTf32(af0), a1 = toTf32(af1), a2 = toTf32(af2), a3 = toTf32(af3);
                unsigned al0 = EXACT ? toTf32Lo(af0, a0) : 0, al1 = EXACT ? toTf32Lo(af1, a1) : 0;
                unsigned al2 = EXACT ? toTf32Lo(af2, a2) : 0, al3 = EXACT ? toTf32Lo(af3, a3) : 0;
#pragma unroll
                for (int tn = 0; tn < 4; tn++) {
                    unsigned c0 = wc * 32 + tn * 8;
                    if (c0 < (wr + 1) * 16) {
                        mma1688A<EXACT>(acc[tn], a0, a1, a2, a3, al0, al1, al2, al3,
                                        sk[c0 + g][k + c], sk[c0 + g][k + c + 4]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int tn = 0; tn < 4; tn++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            unsigned i = wr * 16 + g + 8 * (e >> 1);
            unsigned j = wc * 32 + tn * 8 + 2 * c + (e & 1);
            sA[i][j] = j < i ? sB[i] * expf(sL[i] - sL[j]) * acc[tn][e] : 0.f;
        }
    }
    __syncthreads();
    float x[GC80];
    const float *src = tid < 128 ? kg + tid : qkv + 2 * key_dim + h * 128 + (tid - 128);
#pragma unroll
    for (int i = 0; i < GC80; i++) x[i] = t0 + i < n ? src[(size_t)(t0 + i) * cd] * sB[i] : 0.f;
    if (tid < 128)
#pragma unroll
        for (int i = 0; i < GC80; i++) x[i] *= expf(sL[i]);
#pragma unroll
    for (int i = 1; i < GC80; i++) {
        float r0 = x[i], r1 = 0.f;
#pragma unroll
        for (int j = 0; j < i; j += 4) {
            float4 a4 = *(const float4 *)&sA[i][j];
            r0 -= a4.x * x[j];
            r1 -= a4.y * x[j + 1];
            r0 -= a4.z * x[j + 2];
            r1 -= a4.w * x[j + 3];
        }
        x[i] = r0 + r1;
    }
    float *dst = tid < 128 ? W + tid : U + (tid - 128);
#pragma unroll
    for (int i = 0; i < GC80; i++) dst[(size_t)(t0 + i) * 128] = x[i];
    if (tid < GC80) scr[(size_t)2 * nv * np * 128 + (size_t)h * np + t0 + tid] = sL[tid];
}

__device__ __forceinline__ void gdnLoad80(float4 *r, const float *src, size_t stride, int valid) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
        unsigned e = threadIdx.x + 256 * k, t = e >> 5, d = (e & 31) * 4;
        r[k] = (int)t < valid ? *(const float4 *)(src + t * stride + d) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

__device__ __forceinline__ void gdnPut80(float (*dst)[132], const float4 *r) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
        unsigned e = threadIdx.x + 256 * k;
        *(float4 *)&dst[e >> 5][(e & 31) * 4] = r[k];
    }
}

__device__ __forceinline__ unsigned gdnSsOff(unsigned r, unsigned j) {
    return (r << 5) + (j ^ ((r & 3u) << 3));
}

template <bool EXACT>
__device__ __forceinline__ void gdnStateTc(float *S_all, const float *qkv, unsigned cd, unsigned key_dim,
                                           float *scr, float *o_all, unsigned rep, unsigned nv, unsigned n) {
    __shared__ __align__(16) float sS[128 * 32];
    __shared__ __align__(16) float sX[32][132];
    __shared__ __align__(16) float sD[32][40];
    __shared__ float sL[GC80], sE[GC80];
    unsigned h = blockIdx.x, col = blockIdx.y * 32, tid = threadIdx.x;
    unsigned w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    unsigned wr = w >> 2, wc = w & 3; // 2x4 warps for 32x32 Q@S and W@S stages
    unsigned nch = (n + GC80 - 1) / GC80, np = nch * GC80;
    const float *W = scr + (size_t)h * np * 128, *Lg = scr + (size_t)2 * nv * np * 128 + (size_t)h * np;
    float *U = scr + ((size_t)nv + h) * np * 128, *S = S_all + (size_t)h * 128 * 128 + col;
    const float *qg = qkv + (h / rep) * 128, *kg = qg + key_dim;
    // Stage schedule per 64-token chunk: 0=Q[0..31], 1=Q[32..63], 2=W[0..31], 3=K[0..31], 4=W[32..63], 5=K[32..63]
    // Keeps U_new * sE in sD across W->K so U is never reloaded from global memory, and coalesces all U and o_all I/O.
    auto load = [&](float4 *r, unsigned st, unsigned t0) {
        unsigned tb = t0 + (st == 1 || st == 4 || st == 5 ? 32 : 0);
        if (st == 2 || st == 4) gdnLoad80(r, W + (size_t)tb * 128, 128, 32);
        else gdnLoad80(r, (st < 2 ? qg : kg) + (size_t)tb * cd, cd, (int)n - (int)tb);
    };
    unsigned dt = tid >> 3, dj4 = (tid & 7) * 4;
#pragma unroll
    for (unsigned r0 = 0; r0 < 128; r0 += 32) {
        unsigned r = r0 + dt;
        *(float4 *)&sS[gdnSsOff(r, dj4)] = *(const float4 *)(S + (size_t)r * 128 + dj4);
    }
    float4 pf[4];
    load(pf, 0, 0);
    float s[4][4];
    for (unsigned ch = 0; ch < nch; ch++) {
        unsigned t0 = ch * GC80;
        __syncthreads();
        if (tid < GC80) sL[tid] = Lg[t0 + tid];
        __syncthreads();
        if (tid < GC80) sE[tid] = expf(sL[GC80 - 1] - sL[tid]);
        for (unsigned st = 0; st < 6; st++) {
            __syncthreads();
            gdnPut80(sX, pf);
            if (st == 2 || st == 4) {
                unsigned tb = st == 4 ? 32u : 0u;
                *(float4 *)&sD[dt][dj4] = *(const float4 *)(U + (size_t)(t0 + tb + dt) * 128 + col + dj4);
            }
            __syncthreads();
            if (st < 5) load(pf, st + 1, t0);
            else if (ch + 1 < nch) load(pf, 0, t0 + GC80);
            if (st != 3 && st != 5) {
                float acc[4] = {};
                for (int k = 0; k < 128; k += 8) {
                    float af0 = sX[wr * 16 + g][k + c], af1 = sX[wr * 16 + g + 8][k + c];
                    float af2 = sX[wr * 16 + g][k + c + 4], af3 = sX[wr * 16 + g + 8][k + c + 4];
                    unsigned a0 = toTf32(af0), a1 = toTf32(af1), a2 = toTf32(af2), a3 = toTf32(af3);
                    unsigned al0 = EXACT ? toTf32Lo(af0, a0) : 0, al1 = EXACT ? toTf32Lo(af1, a1) : 0;
                    unsigned al2 = EXACT ? toTf32Lo(af2, a2) : 0, al3 = EXACT ? toTf32Lo(af3, a3) : 0;
                    mma1688A<EXACT>(acc, a0, a1, a2, a3, al0, al1, al2, al3,
                                    sS[gdnSsOff(k + c, wc * 8 + g)], sS[gdnSsOff(k + c + 4, wc * 8 + g)]);
                }
                unsigned tb = (st == 1 || st == 4) ? 32u : 0u;
                if (st < 2) {
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        unsigned lt = wr * 16 + g + 8 * (e >> 1);
                        unsigned j = wc * 8 + 2 * c + (e & 1);
                        sD[lt][j] = expf(sL[tb + lt]) * acc[e];
                    }
                    __syncthreads();
                    unsigned t = t0 + tb + dt;
                    if (t < n) *(float4 *)(o_all + (size_t)t * nv * 128 + h * 128 + col + dj4) = *(const float4 *)&sD[dt][dj4];
                } else {
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        unsigned lt = wr * 16 + g + 8 * (e >> 1);
                        unsigned j = wc * 8 + 2 * c + (e & 1);
                        sD[lt][j] -= acc[e];
                    }
                    __syncthreads();
                    float4 u4 = *(const float4 *)&sD[dt][dj4];
                    *(float4 *)(U + (size_t)(t0 + tb + dt) * 128 + col + dj4) = u4;
                    float se = sE[tb + dt];
                    *(float4 *)&sD[dt][dj4] = make_float4(u4.x * se, u4.y * se, u4.z * se, u4.w * se);
                }
            } else {
                if (st == 3) {
                    float ge = expf(sL[GC80 - 1]);
#pragma unroll
                    for (int tn = 0; tn < 4; tn++)
#pragma unroll
                        for (int e = 0; e < 4; e++) {
                            s[tn][e] = ge * sS[gdnSsOff(w * 16 + g + 8 * (e >> 1), tn * 8 + 2 * c + (e & 1))];
                        }
                }
                for (int k = 0; k < 32; k += 8) {
                    float af0 = sX[k + c][w * 16 + g], af1 = sX[k + c][w * 16 + g + 8];
                    float af2 = sX[k + c + 4][w * 16 + g], af3 = sX[k + c + 4][w * 16 + g + 8];
                    unsigned a0 = toTf32(af0), a1 = toTf32(af1), a2 = toTf32(af2), a3 = toTf32(af3);
                    unsigned al0 = EXACT ? toTf32Lo(af0, a0) : 0, al1 = EXACT ? toTf32Lo(af1, a1) : 0;
                    unsigned al2 = EXACT ? toTf32Lo(af2, a2) : 0, al3 = EXACT ? toTf32Lo(af3, a3) : 0;
#pragma unroll
                    for (int tn = 0; tn < 4; tn++) {
                        mma1688A<EXACT>(s[tn], a0, a1, a2, a3, al0, al1, al2, al3,
                                        sD[k + c][tn * 8 + g], sD[k + c + 4][tn * 8 + g]);
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int tn = 0; tn < 4; tn++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                sS[gdnSsOff(w * 16 + g + 8 * (e >> 1), tn * 8 + 2 * c + (e & 1))] = s[tn][e];
            }
    }
    __syncthreads();
#pragma unroll
    for (unsigned r0 = 0; r0 < 128; r0 += 32) {
        unsigned r = r0 + dt;
        *(float4 *)(S + (size_t)r * 128 + dj4) = *(const float4 *)&sS[gdnSsOff(r, dj4)];
    }
}

template <bool EXACT>
__device__ __forceinline__ void gdnOutTc(const float *qkv, unsigned cd, unsigned key_dim, const float *z,
                                         const float *normw, float *scr, float *o_all, unsigned rep,
                                         unsigned nv, float eps, unsigned gate_silu, unsigned n) {
    __shared__ __align__(16) union {
        struct {
            float sq[GC80][36];
            float sk[GC80][36];
            float sP[GC80][68];
        } p1;
        struct {
            float sD[GC80][72];
            float sP[GC80][68];
        } p2;
        float sO[GC80][132];
    } sm;
    __shared__ float sL[GC80];
    unsigned h = blockIdx.x, t0 = blockIdx.y * GC80, tid = threadIdx.x, np = gridDim.y * GC80;
    const float *U = scr + ((size_t)nv + h) * np * 128, *qg = qkv + (h / rep) * 128, *kg = qg + key_dim;
    if (tid < GC80) sL[tid] = scr[(size_t)2 * nv * np * 128 + (size_t)h * np + t0 + tid];
    unsigned w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    unsigned wr = w >> 1, wc = w & 1;
    // Phase 1: Q K^T ([64, 128] @ [128, 64]) -> causal decayed sP[64][68]
    float gacc[4][4] = {};
    for (unsigned qd = 0; qd < 4; qd++) {
        __syncthreads();
        for (unsigned e = tid; e < GC80 * 8; e += 256) {
            unsigned t = e >> 3, d = (e & 7) * 4;
            bool in = t0 + t < n;
            *(float4 *)&sm.p1.sq[t][d] = in ? *(const float4 *)(qg + (size_t)(t0 + t) * cd + qd * 32 + d) : make_float4(0.f, 0.f, 0.f, 0.f);
            *(float4 *)&sm.p1.sk[t][d] = in ? *(const float4 *)(kg + (size_t)(t0 + t) * cd + qd * 32 + d) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
        if (wc * 32 < (wr + 1) * 16) {
            for (int k = 0; k < 32; k += 8) {
                float af0 = sm.p1.sq[wr * 16 + g][k + c], af1 = sm.p1.sq[wr * 16 + g + 8][k + c];
                float af2 = sm.p1.sq[wr * 16 + g][k + c + 4], af3 = sm.p1.sq[wr * 16 + g + 8][k + c + 4];
                unsigned a0 = toTf32(af0), a1 = toTf32(af1), a2 = toTf32(af2), a3 = toTf32(af3);
                unsigned al0 = EXACT ? toTf32Lo(af0, a0) : 0, al1 = EXACT ? toTf32Lo(af1, a1) : 0;
                unsigned al2 = EXACT ? toTf32Lo(af2, a2) : 0, al3 = EXACT ? toTf32Lo(af3, a3) : 0;
#pragma unroll
                for (int tn = 0; tn < 4; tn++) {
                    unsigned c0 = wc * 32 + tn * 8;
                    if (c0 < (wr + 1) * 16) {
                        mma1688A<EXACT>(gacc[tn], a0, a1, a2, a3, al0, al1, al2, al3,
                                        sm.p1.sk[c0 + g][k + c], sm.p1.sk[c0 + g][k + c + 4]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int tn = 0; tn < 4; tn++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            unsigned i = wr * 16 + g + 8 * (e >> 1);
            unsigned j = wc * 32 + tn * 8 + 2 * c + (e & 1);
            sm.p1.sP[i][j] = j <= i ? expf(sL[i] - sL[j]) * gacc[tn][e] : 0.f;
        }
    }
    // Phase 2: P Delta ([64, 64] @ [64, 128]) in two 64-column halves
    float oacc[2][4][4] = {};
    unsigned kend = (wr + 1) * 16;
    for (unsigned hf = 0; hf < 2; hf++) {
        __syncthreads();
        for (unsigned e = tid; e < GC80 * 16; e += 256) {
            unsigned j = e >> 4, d = (e & 15) * 4;
            *(float4 *)&sm.p2.sD[j][d] = *(const float4 *)(U + (size_t)(t0 + j) * 128 + hf * 64 + d);
        }
        __syncthreads();
        for (unsigned k = 0; k < kend; k += 8) {
            float af0 = sm.p2.sP[wr * 16 + g][k + c], af1 = sm.p2.sP[wr * 16 + g + 8][k + c];
            float af2 = sm.p2.sP[wr * 16 + g][k + c + 4], af3 = sm.p2.sP[wr * 16 + g + 8][k + c + 4];
            unsigned a0 = toTf32(af0), a1 = toTf32(af1), a2 = toTf32(af2), a3 = toTf32(af3);
            unsigned al0 = EXACT ? toTf32Lo(af0, a0) : 0, al1 = EXACT ? toTf32Lo(af1, a1) : 0;
            unsigned al2 = EXACT ? toTf32Lo(af2, a2) : 0, al3 = EXACT ? toTf32Lo(af3, a3) : 0;
#pragma unroll
            for (int tn = 0; tn < 4; tn++) {
                unsigned c0 = wc * 32 + tn * 8;
                mma1688A<EXACT>(oacc[hf][tn], a0, a1, a2, a3, al0, al1, al2, al3,
                                sm.p2.sD[k + c][c0 + g], sm.p2.sD[k + c + 4][c0 + g]);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int hf = 0; hf < 2; hf++)
#pragma unroll
        for (int tn = 0; tn < 4; tn++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                unsigned row = wr * 16 + g + 8 * (e >> 1);
                unsigned col = hf * 64 + wc * 32 + tn * 8 + 2 * c + (e & 1);
                sm.sO[row][col] = oacc[hf][tn][e];
            }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 8; r++) {
        unsigned t = t0 + w * 8 + r;
        if (t >= n) break;
        float *orow = o_all + (size_t)t * nv * 128 + h * 128;
        const float *zr = z + (size_t)t * nv * 128 + h * 128;
        float ov[4], ss = 0.f;
#pragma unroll
        for (int m = 0; m < 4; m++) {
            unsigned col = lane + 32 * m;
            ov[m] = sm.sO[w * 8 + r][col] + orow[col];
            ss += ov[m] * ov[m];
        }
        for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
        float inv = rsqrtf(ss / 128.f + eps);
#pragma unroll
        for (int m = 0; m < 4; m++) {
            unsigned col = lane + 32 * m;
            float gate = gate_silu ? gdnSilu(zr[col]) : gdnSigm(zr[col]);
            orow[col] = normw[col] * (ov[m] * inv) * gate;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) k_gdn_prep_tc80(const float *qkv, unsigned cd, unsigned key_dim, const float *a,
                                                                     const float *b, const float *a_exp, const float *dt_bias,
                                                                     float *scr, unsigned rep, unsigned nv, unsigned n) {
    gdnPrepTc<true>(qkv, cd, key_dim, a, b, a_exp, dt_bias, scr, rep, nv, n);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_gdn_state_tc80(float *S_all, const float *qkv, unsigned cd, unsigned key_dim,
                                                                      float *scr, float *o_all, unsigned rep, unsigned nv, unsigned n) {
    gdnStateTc<true>(S_all, qkv, cd, key_dim, scr, o_all, rep, nv, n);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_gdn_out_tc80(const float *qkv, unsigned cd, unsigned key_dim, const float *z,
                                                                    const float *normw, float *scr, float *o_all, unsigned rep,
                                                                    unsigned nv, float eps, unsigned gate_silu, unsigned n) {
    gdnOutTc<true>(qkv, cd, key_dim, z, normw, scr, o_all, rep, nv, eps, gate_silu, n);
}

