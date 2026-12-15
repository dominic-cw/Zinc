// y = W x for one token, or Y[t] = W X[t] for a batch. W row-major [rows, cols] in bf16, f16 or f32; x, y f32.
// Rebuild matvec.ptx with `zig build ptx`.
#ifdef ZINC_HIP // hipRTC (hip.zig): AMD, or the portable fallbacks under nvrtc
#include "zinc_hip_compat.h"
#else
#include <cuda_fp16.h>
#define zvsub4 __vsub4
#endif

#if defined(__clang__) && !defined(ZINC_HIP) // the sm_61 build: clang's libdevice lacks __dp4a's body (all uses are signed)
__device__ __forceinline__ int zdp4a(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
#define __dp4a zdp4a
#endif
// clang (the sm_61 build) aligns *(int4 *)(sW + i) as sW's char, not as int4: a byte at a
// time unless AL says 16. A uint4 copied memory to memory goes as two 8-byte halves, a zu4
// as one 16-byte load. ZI inlines what clang would call and nvcc inlines (a call keeps the
// caller's arrays on the stack). nvcc vectorizes all of these (mv_spec_test checks sm_61's).
#if defined(__clang__) && !defined(ZINC_HIP)
#define AL(p, n) __builtin_assume_aligned((p), (n))
typedef unsigned zu4 __attribute__((ext_vector_type(4)));
typedef unsigned zu2 __attribute__((ext_vector_type(2)));
#define ZI __attribute__((always_inline))
#else
#define AL(p, n) (p)
typedef uint4 zu4;
typedef uint2 zu2;
#define ZI
#endif

enum { BF16, F16, F32 };

template <int E> __device__ __forceinline__ float elem(const void *w, size_t i) {
    if (E == F32) return ((const float *)w)[i];
    unsigned short b = ((const unsigned short *)w)[i];
    if (E == BF16) return __uint_as_float((unsigned)b << 16);
    return __half2float(__ushort_as_half(b));
}

template <int E> __device__ __forceinline__ float half2dot(unsigned v, float a, float b) {
    if (E == BF16) return __uint_as_float(v << 16) * a + __uint_as_float(v & 0xffff0000u) * b;
    return __half2float(__ushort_as_half((unsigned short)v)) * a +
           __half2float(__ushort_as_half((unsigned short)(v >> 16))) * b;
}

// Partial dot of one row, threads t, t+n, t+2n, ... of a group of n.
template <int E> __device__ float rowPart(const void *w, const float *x, size_t row, unsigned cols, unsigned t, unsigned n) {
    float acc = 0.f;
    size_t base = row * cols;
    if (E != F32 && (cols & 7) == 0) {
        const uint4 *r = (const uint4 *)((const unsigned short *)w + base);
        for (unsigned j = t; j < cols / 8; j += n) {
            uint4 v = r[j];
            float4 a = ((const float4 *)x)[2 * j], b = ((const float4 *)x)[2 * j + 1];
            acc += half2dot<E>(v.x, a.x, a.y) + half2dot<E>(v.y, a.z, a.w) +
                   half2dot<E>(v.z, b.x, b.y) + half2dot<E>(v.w, b.z, b.w);
        }
    } else if (E == F32 && (cols & 3) == 0) {
        const float4 *r = (const float4 *)((const float *)w + base);
        for (unsigned j = t; j < cols / 4; j += n) {
            float4 v = r[j], a = ((const float4 *)x)[j];
            acc += v.x * a.x + v.y * a.y + v.z * a.z + v.w * a.w;
        }
    } else {
        for (unsigned j = t; j < cols; j += n) acc += elem<E>(w, base + j) * x[j];
    }
    return acc;
}

__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// One warp per row: for matrices with many rows.
template <int E> __device__ void warpRows(const void *w, const float *x, float *y, unsigned rows, unsigned cols) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float s = warpSum(rowPart<E>(w, x, row, cols, lane, 32));
    if (lane == 0) y[row] = s;
}

// One block (256 threads) per row: for matrices with few rows.
template <int E> __device__ void blockRows(const void *w, const float *x, float *y, unsigned cols) {
    __shared__ float part[8];
    float s = warpSum(rowPart<E>(w, x, blockIdx.x, cols, threadIdx.x, blockDim.x));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        s = warpSum(s);
        if (threadIdx.x == 0) y[blockIdx.x] = s;
    }
}

#define MV(E, name)                                                                                    \
    extern "C" __global__ void mv_warp_##name(const void *w, const float *x, float *y, unsigned r, unsigned c) { \
        warpRows<E>(w, x, y, r, c);                                                                    \
    }                                                                                                  \
    extern "C" __global__ void mv_block_##name(const void *w, const float *x, float *y, unsigned r, unsigned c) { \
        (void)r;                                                                                       \
        blockRows<E>(w, x, y, c);                                                                      \
    }
MV(BF16, bf16)
MV(F16, f16)
MV(F32, f32)

// Batch: one warp per row and NT tokens (grid.y covers the batch). X is [n][cols], Y [n][rows].
// Each weight is read once per NT tokens.
#define NT 8
template <int E> __device__ void warpRowsN(const void *w, const float *x, float *y, unsigned rows, unsigned cols, unsigned n) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    unsigned t0 = blockIdx.y * NT;
    if (row >= rows || t0 >= n) return;
    unsigned nt = min((unsigned)NT, n - t0);
    const float *xt = x + (size_t)t0 * cols;
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; k++) acc[k] = 0.f;
    size_t base = (size_t)row * cols;
    if (E != F32 && (cols & 7) == 0) {
        const uint4 *r = (const uint4 *)((const unsigned short *)w + base);
        for (unsigned j = lane; j < cols / 8; j += 32) {
            uint4 v = r[j];
            float f[8];
            unsigned u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                if (E == BF16) {
                    f[2 * i] = __uint_as_float(u[i] << 16);
                    f[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
                } else {
                    f[2 * i] = __half2float(__ushort_as_half((unsigned short)u[i]));
                    f[2 * i + 1] = __half2float(__ushort_as_half((unsigned short)(u[i] >> 16)));
                }
            }
#pragma unroll
            for (int k = 0; k < NT; k++) {
                if (k < nt) {
                    const float4 *xr = (const float4 *)(xt + (size_t)k * cols);
                    float4 a = xr[2 * j], b = xr[2 * j + 1];
                    acc[k] += f[0] * a.x + f[1] * a.y + f[2] * a.z + f[3] * a.w +
                              f[4] * b.x + f[5] * b.y + f[6] * b.z + f[7] * b.w;
                }
            }
        }
    } else {
        for (unsigned j = lane; j < cols; j += 32) {
            float wv = elem<E>(w, base + j);
#pragma unroll
            for (int k = 0; k < NT; k++)
                if (k < nt) acc[k] += wv * xt[(size_t)k * cols + j];
        }
    }
#pragma unroll
    for (int k = 0; k < NT; k++) {
        float s = warpSum(acc[k]);
        if (lane == 0 && k < nt) y[(size_t)(t0 + k) * rows + row] = s;
    }
}

#define MM(E, name)                                                                                    \
    extern "C" __global__ void mm_##name(const void *w, const float *x, float *y, unsigned r, unsigned c, unsigned n) { \
        warpRowsN<E>(w, x, y, r, c, n);                                                                \
    }
MM(BF16, bf16)
MM(F16, f16)
MM(F32, f32)

// int8 weights, one f16 scale per 64: a row is cols int8 values, then cols/64 f16 scales,
// padded to 16 bytes. cols is a multiple of 64. Half the bytes of bf16.
__device__ __forceinline__ size_t q8RowBytes(unsigned cols) { return ((size_t)cols + cols / 32 + 15) & ~(size_t)15; }

// int8 -> float without the quarter-rate convert: put the byte (offset by 128) into the
// mantissa of 2^23 with one byte permute, then subtract 2^23 + 128.
__device__ __forceinline__ float b2f(unsigned u, unsigned k) {
    return __int_as_float(__byte_perm(u, 0x4B000000u, 0x7540u + k)) - 8388736.f;
}

__device__ __forceinline__ float4 i8f4(int w) {
    unsigned u = (unsigned)w ^ 0x80808080u;
    return make_float4(b2f(u, 0), b2f(u, 1), b2f(u, 2), b2f(u, 3));
}

__device__ __forceinline__ float dot4f(float4 f, float4 a) { return f.x * a.x + f.y * a.y + f.z * a.z + f.w * a.w; }
__device__ __forceinline__ float dot4i8(int w, float4 a) { return dot4f(i8f4(w), a); }

// Partial dot of one int8 row, 16 weights per step, threads t, t+n, ...
__device__ float rowPartQ8(const unsigned char *w, const float *x, size_t row, unsigned cols, unsigned t, unsigned n) {
    const unsigned char *r = w + row * q8RowBytes(cols);
    const __half *sc = (const __half *)(r + cols);
    float acc = 0.f;
    for (unsigned j = t; j < cols / 16; j += n) {
        int4 v = ((const int4 *)r)[j];
        const float4 *xx = (const float4 *)x + 4 * j;
        float part = dot4i8(v.x, xx[0]) + dot4i8(v.y, xx[1]) + dot4i8(v.z, xx[2]) + dot4i8(v.w, xx[3]);
        acc += __half2float(sc[j / 4]) * part;
    }
    return acc;
}

extern "C" __global__ void mv_warp_q8(const unsigned char *w, const float *x, float *y, unsigned rows, unsigned cols) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float s = warpSum(rowPartQ8(w, x, row, cols, lane, 32));
    if (lane == 0) y[row] = s;
}

extern "C" __global__ void mv_block_q8(const unsigned char *w, const float *x, float *y, unsigned rows, unsigned cols) {
    (void)rows;
    __shared__ float part[8];
    float s = warpSum(rowPartQ8(w, x, blockIdx.x, cols, threadIdx.x, blockDim.x));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        s = warpSum(s);
        if (threadIdx.x == 0) y[blockIdx.x] = s;
    }
}

extern "C" __global__ void mm_q8(const unsigned char *w, const float *x, float *y, unsigned rows, unsigned cols, unsigned n) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    unsigned t0 = blockIdx.y * NT;
    if (row >= rows || t0 >= n) return;
    unsigned nt = min((unsigned)NT, n - t0);
    const unsigned char *r = w + row * q8RowBytes(cols);
    const __half *sc = (const __half *)(r + cols);
    const float *xt = x + (size_t)t0 * cols;
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; k++) acc[k] = 0.f;
    for (unsigned j = lane; j < cols / 16; j += 32) {
        int4 v = ((const int4 *)r)[j];
        float s = __half2float(sc[j / 4]);
#pragma unroll
        for (int k = 0; k < NT; k++) {
            if (k < nt) {
                const float4 *xx = (const float4 *)(xt + (size_t)k * cols) + 4 * j;
                acc[k] += s * (dot4i8(v.x, xx[0]) + dot4i8(v.y, xx[1]) + dot4i8(v.z, xx[2]) + dot4i8(v.w, xx[3]));
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; k++) {
        float s = warpSum(acc[k]);
        if (lane == 0 && k < nt) y[(size_t)(t0 + k) * rows + row] = s;
    }
}

// int8 with an f16 scale per 2^gl weights (gl 4..6), float activations: for the matrices
// whose error the model amplifies (hyper-connections). Rows as above, cols>>gl scales.
__device__ __forceinline__ size_t q8gRowBytes(unsigned cols, unsigned gl) { return ((size_t)cols + (cols >> gl) * 2 + 15) & ~(size_t)15; }

__device__ float rowPartQ8G(const unsigned char *w, const float *x, size_t row, unsigned cols, unsigned gl, unsigned t, unsigned n) {
    const unsigned char *r = w + row * q8gRowBytes(cols, gl);
    const __half *sc = (const __half *)(r + cols);
    float acc = 0.f;
    for (unsigned j = t; j < cols / 16; j += n) {
        int4 v = ((const int4 *)r)[j];
        const float4 *xx = (const float4 *)x + 4 * j;
        float part = dot4i8(v.x, xx[0]) + dot4i8(v.y, xx[1]) + dot4i8(v.z, xx[2]) + dot4i8(v.w, xx[3]);
        acc += __half2float(sc[(j << 4) >> gl]) * part;
    }
    return acc;
}

extern "C" __global__ void mv_warp_q8g(const unsigned char *w, const float *x, float *y, unsigned rows, unsigned cols, unsigned gl) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float s = warpSum(rowPartQ8G(w, x, row, cols, gl, lane, 32));
    if (lane == 0) y[row] = s;
}

extern "C" __global__ void mv_block_q8g(const unsigned char *w, const float *x, float *y, unsigned rows, unsigned cols, unsigned gl) {
    (void)rows;
    __shared__ float part[8];
    float s = warpSum(rowPartQ8G(w, x, blockIdx.x, cols, gl, threadIdx.x, blockDim.x));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        s = warpSum(s);
        if (threadIdx.x == 0) y[blockIdx.x] = s;
    }
}

extern "C" __global__ void mm_q8g(const unsigned char *w, const float *x, float *y, unsigned rows, unsigned cols, unsigned n, unsigned gl) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    unsigned t0 = blockIdx.y * NT;
    if (row >= rows || t0 >= n) return;
    unsigned nt = min((unsigned)NT, n - t0);
    const unsigned char *r = w + row * q8gRowBytes(cols, gl);
    const __half *sc = (const __half *)(r + cols);
    const float *xt = x + (size_t)t0 * cols;
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; k++) acc[k] = 0.f;
    for (unsigned j = lane; j < cols / 16; j += 32) {
        int4 v = ((const int4 *)r)[j];
        float s = __half2float(sc[(j << 4) >> gl]);
#pragma unroll
        for (int k = 0; k < NT; k++) {
            if (k < nt) {
                const float4 *xx = (const float4 *)(xt + (size_t)k * cols) + 4 * j;
                acc[k] += s * (dot4i8(v.x, xx[0]) + dot4i8(v.y, xx[1]) + dot4i8(v.z, xx[2]) + dot4i8(v.w, xx[3]));
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; k++) {
        float s = warpSum(acc[k]);
        if (lane == 0 && k < nt) y[(size_t)(t0 + k) * rows + row] = s;
    }
}

// ---- the trunk on the GPU (decode): hyper-connections, GDN, shared-expert glue ----

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigm(x); }

// Sum over the block (blockDim a multiple of 32, at most 1024).
__device__ float blockSum(float v) {
    __shared__ float part[32];
    v = warpSum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = v;
    __syncthreads();
    float s = threadIdx.x < (blockDim.x + 31) / 32 ? part[threadIdx.x] : 0.f;
    if (threadIdx.x < 32) s = warpSum(s);
    if (threadIdx.x == 0) part[0] = s;
    __syncthreads();
    float r = part[0];
    __syncthreads();
    return r;
}

// out = x * w / rms(x) per group of `group` (one block per group); w repeats every wmod groups.
extern "C" __global__ void k_group_rms(const float *x, const float *w, float *out, unsigned group, float eps, unsigned wmod) {
    const float *g = x + (size_t)blockIdx.x * group;
    const float *ww = w + (size_t)(blockIdx.x % wmod) * group;
    float ss = 0.f;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) ss += g[i] * g[i];
    float inv = rsqrtf(blockSum(ss) / group + eps);
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) out[(size_t)blockIdx.x * group + i] = g[i] * inv * ww[i];
}

// out = x * w / rms(x) for the whole of x: the MTP head's chained draft norm. The sum of
// squares is one thread's in index order, and every operation is rounded, as Zig's
// math.rmsNorm (Zig does not fuse; the intrinsics keep nvcc from contracting).
extern "C" __global__ void k_rms_w(const float *x, const float *w, float *out, unsigned n, float eps) {
    __shared__ float inv;
    if (threadIdx.x == 0) {
        float ss = 0.f;
        for (unsigned i = 0; i < n; i++) ss = __fadd_rn(ss, __fmul_rn(x[i], x[i]));
        inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps))); // _rn: clang (sm_61) may approximate sqrtf
    }
    __syncthreads();
    const float iv = inv;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) out[i] = __fmul_rn(__fmul_rn(x[i], iv), w[i]);
}

extern "C" __global__ void k_rank_act(float *r, unsigned n, float inv_hc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = siluf(r[i] * inv_hc);
}

// out[t][j] = mean over streams of sigmoid(gate) * normed, for n tokens
extern "C" __global__ void k_mix(const float *normed, const float *gate, float *out, unsigned H, unsigned hc, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * n) return;
    unsigned t = i / H, j = i % H;
    const float *nr = normed + (size_t)t * hc * H, *gt = gate + (size_t)t * hc * H;
    float s = 0.f;
    for (unsigned k = 0; k < hc; k++) s += sigm(gt[k * H + j]) * nr[k * H + j];
    out[i] = s / hc;
}

// n tokens' inject weights (hc each)
extern "C" __global__ void k_inject_act(float *w, unsigned hc, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hc * n) w[i] = 2.f * sigm(w[i] / hc);
}

// streams[t][s][j] += inj[t][s] * y[t][j]
extern "C" __global__ void k_inject(float *streams, const float *y, const float *inj, unsigned H, unsigned hc, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * hc * n) return;
    unsigned t = i / (H * hc);
    streams[i] += inj[i / H] * y[(size_t)t * H + i % H];
}

// Causal conv over the last K inputs, then SiLU; shifts the history (one thread a channel).
extern "C" __global__ void k_gdn_conv(const float *raw, const float *conv, float *hist, float *qkv, unsigned cd, unsigned K) {
    unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    float acc = conv[ch * K + K - 1] * raw[ch];
    for (unsigned k = 0; k + 1 < K; k++) acc += conv[ch * K + k] * hist[k * cd + ch];
    qkv[ch] = siluf(acc);
    for (unsigned k = 0; k + 2 < K; k++) hist[k * cd + ch] = hist[(k + 1) * cd + ch];
    if (K > 1) hist[(K - 2) * cd + ch] = raw[ch];
}

// x[h] *= scale / |x[h]| per head of `dim` (one block per head).
extern "C" __global__ void k_l2norm(float *x, unsigned dim, float scale) {
    float *h = x + (size_t)blockIdx.x * dim;
    float ss = 0.f;
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) ss += h[i] * h[i];
    float inv = scale * rsqrtf(blockSum(ss) + 1e-6f);
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) h[i] *= inv;
}

// One value head (block) of the gated delta rule; thread j owns column j of the dk x dv state.
extern "C" __global__ void k_gdn_head(float *S_all, const float *q, const float *k, const float *v, const float *z,
                                      const float *a, const float *b, const float *a_exp, const float *dt_bias,
                                      const float *normw, float *o_all, unsigned dk, unsigned dv, unsigned rep,
                                      float eps, unsigned gate_silu) {
    extern __shared__ float sh[]; // q then k of this head's key head
    unsigned h = blockIdx.x, j = threadIdx.x;
    const float *qq = q + (h / rep) * dk, *kk = k + (h / rep) * dk;
    for (unsigned i = j; i < dk; i += blockDim.x) {
        sh[i] = qq[i];
        sh[dk + i] = kk[i];
    }
    __syncthreads();
    float ax = a[h] + dt_bias[h];
    float sp = ax > 20.f ? ax : log1pf(__expf(ax));
    float decay = __expf(-a_exp[h] * sp), beta = sigm(b[h]);
    float o = 0.f;
    if (j < dv) {
        float *S = S_all + (size_t)h * dk * dv;
        float delta = 0.f;
        for (unsigned i = 0; i < dk; i++) {
            float c = S[i * dv + j] * decay;
            S[i * dv + j] = c;
            delta += c * sh[dk + i];
        }
        delta = (v[h * dv + j] - delta) * beta;
        for (unsigned i = 0; i < dk; i++) {
            float c = S[i * dv + j] + sh[dk + i] * delta;
            S[i * dv + j] = c;
            o += c * sh[i];
        }
    }
    float inv = rsqrtf(blockSum(j < dv ? o * o : 0.f) / dv + eps);
    if (j < dv) {
        float zz = z[h * dv + j];
        float gate = gate_silu ? siluf(zz) : sigm(zz);
        o_all[h * dv + j] = normw[j] * (o * inv) * gate;
    }
}

extern "C" __global__ void k_silu_mul(float *g, const float *u, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = siluf(g[i]) * u[i];
}

// y[t] += sigmoid(scale[t]) * sh[t] for n tokens of H
extern "C" __global__ void k_add_scaled_sig(float *y, const float *sh, const float *scale, unsigned H, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H * n) y[i] += sigm(scale[i / H]) * sh[i];
}

// ---- int8 weights x int8 activations (dp4a): activation traffic equals weight traffic ----

// sampler.argmax of each row of x ([rows][V], a block a row): the first of equal maxima;
// NaN and -inf never win; a row of only those gives 0.
__device__ __forceinline__ bool amBetter(float a, unsigned ai, float b, unsigned bi) {
    bool va = !isnan(a) && a != -INFINITY, vb = !isnan(b) && b != -INFINITY;
    return va && (!vb || a > b || (a == b && ai < bi));
}

__device__ __forceinline__ void amWarp(float &v, unsigned &i) {
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, o);
        unsigned oi = __shfl_down_sync(0xffffffffu, i, o);
        if (amBetter(ov, oi, v, i)) v = ov, i = oi;
    }
}

// Stage one: block (s, r) takes every gridDim.x-th 1024 of row r; its best into part[r][s]
// (value, index). The rule picks the same winner in any order.
extern "C" __global__ void __launch_bounds__(1024) k_argmax(const float *x, unsigned V, float *part) {
    __shared__ float bv[32];
    __shared__ unsigned bi[32];
    const float *r = x + (size_t)blockIdx.y * V;
    float v = -INFINITY;
    unsigned i = 0;
    for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < V; j += gridDim.x * blockDim.x)
        if (amBetter(r[j], j, v, i)) v = r[j], i = j;
    amWarp(v, i);
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x / 32] = v, bi[threadIdx.x / 32] = i;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < blockDim.x / 32 ? bv[threadIdx.x] : -INFINITY;
        i = threadIdx.x < blockDim.x / 32 ? bi[threadIdx.x] : 0;
        amWarp(v, i);
        float *p = part + 2 * ((size_t)blockIdx.y * gridDim.x + blockIdx.x);
        if (threadIdx.x == 0) p[0] = v, p[1] = __uint_as_float(i);
    }
}

// Stage two: row blockIdx.x's s (at most 32) parts into out (a warp a row).
extern "C" __global__ void k_argmax_fin(const float *part, unsigned s, unsigned *out) {
    const float *p = part + 2 * (size_t)blockIdx.x * s;
    float v = threadIdx.x < s ? p[2 * threadIdx.x] : -INFINITY;
    unsigned i = threadIdx.x < s ? __float_as_uint(p[2 * threadIdx.x + 1]) : 0;
    amWarp(v, i);
    if (threadIdx.x == 0) out[blockIdx.x] = (isnan(v) || v == -INFINITY) ? 0 : i;
}

// Busy for ns nanoseconds (the profiler queues launches behind it).
#if defined(ZINC_HIP) && !defined(__CUDACC_RTC__)
extern "C" __global__ void k_spin(unsigned long long ns) { // wall_clock64 ticks 100 MHz
    unsigned long long t0 = wall_clock64();
    while ((wall_clock64() - t0) * 10 < ns) {}
}
#else
extern "C" __global__ void k_spin(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); while (t - t0 < ns);
}
#endif

// x as int8 with one f32 scale per 64 (one warp per group of 64; 2 values a lane).
extern "C" __global__ void k_quant_x(const float *x, signed char *xq, float *xs, unsigned cols) {
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= cols) return;
    float a = x[g * 64 + lane], b = x[g * 64 + 32 + lane];
    float m = fmaxf(fabsf(a), fabsf(b));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float s = m / 127.f, inv = m > 0.f ? 127.f / m : 0.f;
    xq[g * 64 + lane] = (signed char)__float2int_rn(a * inv);
    xq[g * 64 + 32 + lane] = (signed char)__float2int_rn(b * inv);
    if (lane == 0) xs[g] = s;
}

__device__ __forceinline__ float rowPartQ8Q8(const unsigned char *w, const signed char *xq, const float *xs, size_t row, unsigned cols, unsigned t, unsigned n) {
    const unsigned char *r = w + row * q8RowBytes(cols);
    const __half *sc = (const __half *)(r + cols);
    float acc = 0.f;
    for (unsigned j = t; j < cols / 16; j += n) {
        int4 v = ((const int4 *)r)[j];
        int4 a = ((const int4 *)xq)[j];
        int d = __dp4a(v.x, a.x, 0);
        d = __dp4a(v.y, a.y, d);
        d = __dp4a(v.z, a.z, d);
        d = __dp4a(v.w, a.w, d);
        acc += __half2float(sc[j / 4]) * xs[j / 4] * (float)d;
    }
    return acc;
}

extern "C" __global__ void mv_warp_q8q8(const unsigned char *w, const signed char *xq, const float *xs, float *y, unsigned rows, unsigned cols) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float s = warpSum(rowPartQ8Q8(w, xq, xs, row, cols, lane, 32));
    if (lane == 0) y[row] = s;
}

extern "C" __global__ void mv_block_q8q8(const unsigned char *w, const signed char *xq, const float *xs, float *y, unsigned rows, unsigned cols) {
    (void)rows;
    __shared__ float part[8];
    float s = warpSum(rowPartQ8Q8(w, xq, xs, blockIdx.x, cols, threadIdx.x, blockDim.x));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        s = warpSum(s);
        if (threadIdx.x == 0) y[blockIdx.x] = s;
    }
}

#include "mv_spec.cuh"
#include "mm_skinny.cuh"
#include "gdn_tree.cuh"

// ---- GDN over a prefill chunk: one launch per stage instead of per token ----

// Causal conv + SiLU for n tokens (one thread a channel walks them in order); updates hist.
extern "C" __global__ void k_gdn_conv_n(const float *raw, const float *conv, float *hist, float *qkv, unsigned cd, unsigned K, unsigned n) {
    unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    const float *w = conv + (size_t)ch * K;
    for (unsigned t = 0; t < n; t++) {
        float acc = w[K - 1] * raw[(size_t)t * cd + ch];
        for (unsigned k = 0; k + 1 < K; k++) {
            int j = (int)t - (int)(K - 1) + (int)k; // input index of tap k
            float xv = j >= 0 ? raw[(size_t)j * cd + ch] : hist[(size_t)(K - 1 + j) * cd + ch];
            acc += w[k] * xv;
        }
        qkv[(size_t)t * cd + ch] = siluf(acc);
    }
    // new history: the last K-1 inputs (from raw, or the old history when n < K-1)
    for (unsigned k = 0; k + 1 < K; k++) {
        int j = (int)n - (int)(K - 1) + (int)k;
        hist[(size_t)k * cd + ch] = j >= 0 ? raw[(size_t)j * cd + ch] : hist[(size_t)(K - 1 + j) * cd + ch];
    }
}

// 2D-parallel GDN causal depthwise conv (read-only hist, writes qkv): grid ((cd+255)/256, (n+63)/64).
extern "C" __global__ void __launch_bounds__(256) k_gdn_conv_n2d(const float *raw, const float *conv, const float *hist,
                                                                 float *qkv, unsigned cd, unsigned K, unsigned n) {
    unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    unsigned t0 = blockIdx.y * 64;
    unsigned t1 = t0 + 64 < n ? t0 + 64 : n;
    const float *w = conv + (size_t)ch * K;
    if (K == 4) {
        float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        auto tap = [&](int j) -> float {
            return j >= 0 ? raw[(size_t)j * cd + ch] : hist[(size_t)(3 + j) * cd + ch];
        };
        float r0 = tap((int)t0 - 3), r1 = tap((int)t0 - 2), r2 = tap((int)t0 - 1);
        for (unsigned t = t0; t < t1; t++) {
            float r3 = raw[(size_t)t * cd + ch];
            float acc = __fmaf_rn(w2, r2, __fmaf_rn(w1, r1, __fmaf_rn(w0, r0, w3 * r3)));
            qkv[(size_t)t * cd + ch] = siluf(acc);
            r0 = r1;
            r1 = r2;
            r2 = r3;
        }
        return;
    }
    for (unsigned t = t0; t < t1; t++) {
        float acc = w[K - 1] * raw[(size_t)t * cd + ch];
        for (unsigned k = 0; k + 1 < K; k++) {
            int j = (int)t - (int)(K - 1) + (int)k;
            float xv = j >= 0 ? raw[(size_t)j * cd + ch] : hist[(size_t)(K - 1 + j) * cd + ch];
            acc += w[k] * xv;
        }
        qkv[(size_t)t * cd + ch] = siluf(acc);
    }
}

// Update GDN conv history from the last K-1 rows of raw (after k_gdn_conv_n2d).
extern "C" __global__ void __launch_bounds__(256) k_gdn_hist_n(const float *raw, float *hist, unsigned cd, unsigned K, unsigned n) {
    unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    for (unsigned k = 0; k + 1 < K; k++) {
        int j = (int)n - (int)(K - 1) + (int)k;
        hist[(size_t)k * cd + ch] = j >= 0 ? raw[(size_t)j * cd + ch] : hist[(size_t)(K - 1 + j) * cd + ch];
    }
}

// L2-normalize heads of `dim` laid out as n tokens x `heads` at token stride `stride`.
extern "C" __global__ void k_l2norm_n(float *x, unsigned dim, float scale, unsigned heads, unsigned stride) {
    float *h = x + (size_t)(blockIdx.x / heads) * stride + (size_t)(blockIdx.x % heads) * dim;
    float ss = 0.f;
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) ss += h[i] * h[i];
    float inv = scale * rsqrtf(blockSum(ss) + 1e-6f);
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) h[i] *= inv;
}

// The gated delta rule over n tokens: one block per value head walks the tokens in order.
extern "C" __global__ void k_gdn_head_n(float *S_all, const float *qkv, unsigned cd, unsigned key_dim, const float *z,
                                        const float *a, const float *b, const float *a_exp, const float *dt_bias,
                                        const float *normw, float *o_all, unsigned dk, unsigned dv, unsigned rep,
                                        float eps, unsigned gate_silu, unsigned nv, unsigned n) {
    extern __shared__ float sh[];
    unsigned h = blockIdx.x, j = threadIdx.x;
    float *S = S_all + (size_t)h * dk * dv;
    for (unsigned t = 0; t < n; t++) {
        const float *row = qkv + (size_t)t * cd;
        const float *qq = row + (h / rep) * dk, *kk = row + key_dim + (h / rep) * dk;
        __syncthreads(); // previous token done with sh
        for (unsigned i = j; i < dk; i += blockDim.x) {
            sh[i] = qq[i];
            sh[dk + i] = kk[i];
        }
        __syncthreads();
        float ax = a[(size_t)t * nv + h] + dt_bias[h];
        float sp = ax > 20.f ? ax : log1pf(__expf(ax));
        float decay = __expf(-a_exp[h] * sp), beta = sigm(b[(size_t)t * nv + h]);
        float o = 0.f;
        if (j < dv) {
            float delta = 0.f;
            for (unsigned i = 0; i < dk; i++) {
                float c = S[i * dv + j] * decay;
                S[i * dv + j] = c;
                delta += c * sh[dk + i];
            }
            delta = (row[2 * key_dim + h * dv + j] - delta) * beta;
            for (unsigned i = 0; i < dk; i++) {
                float c = S[i * dv + j] + sh[dk + i] * delta;
                S[i * dv + j] = c;
                o += c * sh[i];
            }
        }
        float inv = rsqrtf(blockSum(j < dv ? o * o : 0.f) / dv + eps);
        if (j < dv) {
            float zz = z[(size_t)t * nv * dv + h * dv + j];
            float gate = gate_silu ? siluf(zz) : sigm(zz);
            o_all[(size_t)t * nv * dv + h * dv + j] = normw[j] * (o * inv) * gate;
        }
    }
}

// k_gdn_head_n with dk = 128: each thread keeps its state column in registers for the whole
// chunk, so the recurrence never touches global memory between tokens.
extern "C" __global__ void __launch_bounds__(128) k_gdn_head_n128(float *S_all, const float *qkv, unsigned cd, unsigned key_dim, const float *z,
                                           const float *a, const float *b, const float *a_exp, const float *dt_bias,
                                           const float *normw, float *o_all, unsigned dk, unsigned dv, unsigned rep,
                                           float eps, unsigned gate_silu, unsigned nv, unsigned n) {
    __shared__ float sq[128], sk[128];
    unsigned h = blockIdx.x, j = threadIdx.x;
    float *S = S_all + (size_t)h * 128 * dv;
    float c[128];
#pragma unroll
    for (int i = 0; i < 128; i++) c[i] = j < dv ? S[i * dv + j] : 0.f;
    for (unsigned t = 0; t < n; t++) {
        const float *row = qkv + (size_t)t * cd;
        __syncthreads();
        sq[j] = row[(h / rep) * 128 + j];
        sk[j] = row[key_dim + (h / rep) * 128 + j];
        __syncthreads();
        float ax = a[(size_t)t * nv + h] + dt_bias[h];
        float sp = ax > 20.f ? ax : log1pf(__expf(ax));
        float decay = __expf(-a_exp[h] * sp), beta = sigm(b[(size_t)t * nv + h]);
        float delta = 0.f;
#pragma unroll
        for (int i = 0; i < 128; i++) {
            c[i] *= decay;
            delta += c[i] * sk[i];
        }
        delta = ((j < dv ? row[2 * key_dim + h * dv + j] : 0.f) - delta) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 128; i++) {
            c[i] += sk[i] * delta;
            o += c[i] * sq[i];
        }
        float inv = rsqrtf(blockSum(j < dv ? o * o : 0.f) / dv + eps);
        if (j < dv) {
            float zz = z[(size_t)t * nv * dv + h * dv + j];
            float gate = gate_silu ? siluf(zz) : sigm(zz);
            o_all[(size_t)t * nv * dv + h * dv + j] = normw[j] * (o * inv) * gate;
        }
    }
    if (j < dv) {
#pragma unroll
        for (int i = 0; i < 128; i++) S[i * dv + j] = c[i];
    }
}

// State-only GDN commit for dk = 128, dv <= 128 (verify_dev.keep): 2 blocks of 64 threads per
// head, inline K L2-norm matching k_l2norm_n bit for bit, skips q/o/z/normw/o_all.
extern "C" __global__ void __launch_bounds__(64) k_gdn_keep_n128(float *S_all, const float *qkv, unsigned cd, unsigned key_dim,
                                                                 const float *a, const float *b, const float *a_exp,
                                                                 const float *dt_bias, unsigned dv, unsigned rep,
                                                                 unsigned nv, unsigned n) {
    __shared__ float sk[128], sw[4];
    unsigned h = blockIdx.x >> 1, half = blockIdx.x & 1u, tid = threadIdx.x;
    unsigned j = half * 64u + tid;
    float *S = S_all + (size_t)h * 128 * dv;
    float c[128];
#pragma unroll
    for (int i = 0; i < 128; i++) c[i] = j < dv ? S[i * dv + j] : 0.f;
    unsigned ko = key_dim + (h / rep) * 128u;
    for (unsigned t = 0; t < n; t++) {
        const float *row = qkv + (size_t)t * cd;
        float k0 = row[ko + tid], k1 = row[ko + 64u + tid];
        float s0 = warpSum(k0 * k0), s1 = warpSum(k1 * k1);
        if ((tid & 31u) == 0u) {
            sw[tid >> 5] = s0;
            sw[2u + (tid >> 5)] = s1;
        }
        __syncthreads();
        float s = tid < 4u ? sw[tid] : 0.f;
        if (tid < 32u) s = warpSum(s);
        if (tid == 0u) sw[0] = s;
        __syncthreads();
        float inv_k = rsqrtf(sw[0] + 1e-6f);
        sk[tid] = k0 * inv_k;
        sk[64u + tid] = k1 * inv_k;
        __syncthreads();
        float ax = a[(size_t)t * nv + h] + dt_bias[h];
        float sp = ax > 20.f ? ax : log1pf(__expf(ax));
        float decay = __expf(-a_exp[h] * sp), beta = sigm(b[(size_t)t * nv + h]);
        float delta = 0.f;
#pragma unroll
        for (int i = 0; i < 128; i++) {
            c[i] *= decay;
            delta += c[i] * sk[i];
        }
        delta = ((j < dv ? row[2 * key_dim + h * dv + j] : 0.f) - delta) * beta;
#pragma unroll
        for (int i = 0; i < 128; i++) c[i] += sk[i] * delta;
        __syncthreads();
    }
    if (j < dv) {
#pragma unroll
        for (int i = 0; i < 128; i++) S[i * dv + j] = c[i];
    }
}

// ---- the same recurrence chunkwise (dk = dv = 128), WY form as in Gated DeltaNet ----
// In a chunk of GC tokens with in-chunk log decay sums L_t and S0 the state at its start,
// delta_t = beta_t (v_t - e^L_t S0^T k_t) - sum_{j<t} A_tj delta_j, A_tj = beta_t e^(L_t-L_j) k_t.k_j.
// So Delta = U - W S0 with (I+A) [U | W] = [diag(beta) V | diag(beta e^L) K] (prep, every
// chunk at once); then o_t = e^L_t q_t S0 + sum_{j<=t} e^(L_t-L_j) q_t.k_j delta_j and
// S = e^L_end S0 + sum_j e^(L_end-L_j) k_j delta_j^T (state: the serial part, chunk by chunk).
// Scratch: W [nv][np][128], U [nv][np][128] (W', then Delta), L [nv][np]; np = chunks * GC.
#define GC 64

// grid (nv, chunks): A by a Gram matrix, then forward substitution, a thread a column.
extern "C" __global__ void __launch_bounds__(256, 2) k_gdn_prep(const float *qkv, unsigned cd, unsigned key_dim, const float *a,
                                                             const float *b, const float *a_exp, const float *dt_bias,
                                                             float *scr, unsigned rep, unsigned nv, unsigned n) {
    __shared__ float sk[GC][65], sL[GC], sB[GC];
    __shared__ __align__(16) float sA[GC][GC];
    unsigned h = blockIdx.x, t0 = blockIdx.y * GC, tid = threadIdx.x, np = gridDim.y * GC;
    const float *kg = qkv + key_dim + (h / rep) * 128;
    float *W = scr + (size_t)h * np * 128, *U = scr + ((size_t)nv + h) * np * 128;
    if (tid < GC) {
        unsigned t = t0 + tid;
        float lg = 0.f, bt = 0.f; // padding: no decay, no write
        if (t < n) {
            float ax = a[(size_t)t * nv + h] + dt_bias[h];
            lg = -a_exp[h] * (ax > 20.f ? ax : log1pf(__expf(ax)));
            bt = sigm(b[(size_t)t * nv + h]);
        }
        sL[tid] = lg;
        sB[tid] = bt;
    }
    __syncthreads();
    if (tid == 0)
        for (int i = 1; i < GC; i++) sL[i] += sL[i - 1];
    // Gram K K^T: a 4x4 tile a thread (rows ti+16r, cols tj+16c), dk in two halves
    unsigned ti = tid / 16, tj = tid % 16;
    float g[4][4] = {};
    for (unsigned hf = 0; hf < 2; hf++) {
        __syncthreads();
        for (unsigned e = tid; e < GC * 16; e += 256) {
            unsigned t = e / 16, d = (e % 16) * 4;
            float4 v = t0 + t < n ? *(const float4 *)(kg + (size_t)(t0 + t) * cd + hf * 64 + d) : make_float4(0.f, 0.f, 0.f, 0.f);
            sk[t][d] = v.x, sk[t][d + 1] = v.y, sk[t][d + 2] = v.z, sk[t][d + 3] = v.w;
        }
        __syncthreads();
        for (int d = 0; d < 64; d++) {
            float x[4], y[4];
#pragma unroll
            for (int r = 0; r < 4; r++) x[r] = sk[ti + 16 * r][d], y[r] = sk[tj + 16 * r][d];
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int c = 0; c < 4; c++) g[r][c] += x[r] * y[c];
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 4; c++) {
            unsigned i = ti + 16 * r, j = tj + 16 * c;
            sA[i][j] = j < i ? sB[i] * expf(sL[i] - sL[j]) * g[r][c] : 0.f;
        }
    __syncthreads();
    // (I+A) X = R, column tid of R = [diag(beta e^L) K | diag(beta) V]; A is 0 on and above
    // the diagonal, so whole float4s of a row go in (times unsolved x: 0)
    float x[GC];
    const float *src = tid < 128 ? kg + tid : qkv + 2 * key_dim + h * 128 + (tid - 128);
#pragma unroll
    for (int i = 0; i < GC; i++) x[i] = t0 + i < n ? src[(size_t)(t0 + i) * cd] * sB[i] : 0.f;
    if (tid < 128)
#pragma unroll
        for (int i = 0; i < GC; i++) x[i] *= expf(sL[i]);
#pragma unroll
    for (int i = 1; i < GC; i++) {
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
    for (int i = 0; i < GC; i++) dst[(size_t)(t0 + i) * 128] = x[i];
    if (tid < GC) scr[(size_t)2 * nv * np * 128 + (size_t)h * np + t0 + tid] = sL[tid];
}

// 32 rows of 128 floats (row stride `stride`; rows from `valid` on are 0): this thread's
// four float4s, loaded ahead into registers, then put in smem
__device__ __forceinline__ void gdnLoad(float4 *r, const float *src, size_t stride, int valid) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
        unsigned e = threadIdx.x + 256 * k, t = e / 32, d = (e % 32) * 4;
        r[k] = (int)t < valid ? *(const float4 *)(src + t * stride + d) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

__device__ __forceinline__ void gdnPut(float (*dst)[128], const float4 *r) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
        unsigned e = threadIdx.x + 256 * k;
        *(float4 *)&dst[e / 32][(e % 32) * 4] = r[k];
    }
}

// grid (nv, 4): columns 32*blockIdx.y.. of one head's state, through the chunks in order.
// Per chunk six stages of 32 tokens (Q, Q, W, K, W, K): keeps Delta * sE in sD across W->K
// so U is never reloaded from global memory.
extern "C" __global__ void __launch_bounds__(256) k_gdn_state(float *S_all, const float *qkv, unsigned cd, unsigned key_dim,
                                                              float *scr, float *o_all, unsigned rep, unsigned nv, unsigned n) {
    __shared__ __align__(16) float sS[128][32], sX[32][128], sD[32][33];
    __shared__ float sL[GC], sE[GC];
    unsigned h = blockIdx.x, col = blockIdx.y * 32, tid = threadIdx.x, ln = tid & 31, w = tid >> 5;
    unsigned nch = (n + GC - 1) / GC, np = nch * GC;
    const float *W = scr + (size_t)h * np * 128, *Lg = scr + (size_t)2 * nv * np * 128 + (size_t)h * np;
    float *U = scr + ((size_t)nv + h) * np * 128, *S = S_all + (size_t)h * 128 * 128 + col;
    const float *qg = qkv + (h / rep) * 128, *kg = qg + key_dim;
    auto load = [&](float4 *r, unsigned st, unsigned t0) {
        unsigned tb = t0 + (st == 1 || st == 4 || st == 5 ? 32 : 0);
        if (st == 2 || st == 4) gdnLoad(r, W + (size_t)tb * 128, 128, 32);
        else gdnLoad(r, (st < 2 ? qg : kg) + (size_t)tb * cd, cd, (int)n - (int)tb);
    };
    for (unsigned e = tid; e < 128 * 32; e += 256) sS[e / 32][e % 32] = S[(e / 32) * 128 + e % 32];
    float4 pf[4];
    load(pf, 0, 0);
    float s[16];
    for (unsigned ch = 0; ch < nch; ch++) {
        unsigned t0 = ch * GC;
        __syncthreads();
        if (tid < GC) sL[tid] = Lg[t0 + tid];
        __syncthreads();
        if (tid < GC) sE[tid] = expf(sL[GC - 1] - sL[tid]);
        for (unsigned st = 0; st < 6; st++) {
            __syncthreads();
            gdnPut(sX, pf);
            __syncthreads();
            if (st < 5) load(pf, st + 1, t0);
            else if (ch + 1 < nch) load(pf, 0, t0 + GC);
            if (st != 3 && st != 5) { // Q or W times S: a thread 4 tokens of column ln
                unsigned tb_s = (st == 1 || st == 4) ? 32u : 0u;
                unsigned tc0 = tb_s + w * 4;
                float u[4];
                if (st >= 2)
#pragma unroll
                    for (int r = 0; r < 4; r++) u[r] = U[(size_t)(t0 + tc0 + r) * 128 + col + ln];
                float acc[4] = {};
                for (int d = 0; d < 128; d += 4) {
                    float s0 = sS[d][ln], s1 = sS[d + 1][ln], s2 = sS[d + 2][ln], s3 = sS[d + 3][ln];
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        float4 x = *(const float4 *)&sX[w * 4 + r][d];
                        acc[r] += x.x * s0;
                        acc[r] += x.y * s1;
                        acc[r] += x.z * s2;
                        acc[r] += x.w * s3;
                    }
                }
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    unsigned tc = tc0 + r, t = t0 + tc;
                    if (st < 2) {
                        if (t < n) o_all[(size_t)t * nv * 128 + h * 128 + col + ln] = expf(sL[tc]) * acc[r];
                    } else {
                        float delta = u[r] - acc[r];
                        U[(size_t)t * 128 + col + ln] = delta;
                        sD[w * 4 + r][ln] = delta * sE[tc];
                    }
                }
            } else { // the state update: reads Delta * sE directly from sD
                if (st == 3) {
                    float ge = expf(sL[GC - 1]);
#pragma unroll
                    for (int r = 0; r < 16; r++) s[r] = ge * sS[w * 16 + r][ln];
                }
#pragma unroll 8
                for (int t = 0; t < 32; t++) {
                    float dl = sD[t][ln];
                    const float4 *kx = (const float4 *)&sX[t][w * 16];
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        float4 k4 = kx[q];
                        s[4 * q] += k4.x * dl;
                        s[4 * q + 1] += k4.y * dl;
                        s[4 * q + 2] += k4.z * dl;
                        s[4 * q + 3] += k4.w * dl;
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 16; r++) sS[w * 16 + r][ln] = s[r];
    }
    __syncthreads();
    for (unsigned e = tid; e < 128 * 32; e += 256) S[(e / 32) * 128 + e % 32] = sS[e / 32][e % 32];
}

// grid (nv, chunks): o = (e^L Q S0, from o) + masked decayed (Q K^T) Delta, then the gated norm.
extern "C" __global__ void __launch_bounds__(256) k_gdn_out(const float *qkv, unsigned cd, unsigned key_dim, const float *z,
                                                            const float *normw, float *scr, float *o_all, unsigned rep,
                                                            unsigned nv, float eps, unsigned gate_silu, unsigned n) {
    __shared__ __align__(16) float sb[GC * 66], sPT[GC][GC];
    __shared__ float sL[GC];
    float(*sq)[33] = (float(*)[33])sb, (*sk)[33] = (float(*)[33])(sb + GC * 33), (*sd)[64] = (float(*)[64])sb;
    unsigned h = blockIdx.x, t0 = blockIdx.y * GC, tid = threadIdx.x, np = gridDim.y * GC;
    const float *U = scr + ((size_t)nv + h) * np * 128, *qg = qkv + (h / rep) * 128, *kg = qg + key_dim;
    if (tid < GC) sL[tid] = scr[(size_t)2 * nv * np * 128 + (size_t)h * np + t0 + tid];
    unsigned ti = tid / 16, tj = tid % 16;
    float g[4][4] = {};
    for (unsigned qd = 0; qd < 4; qd++) { // Q K^T, dk in quarters
        __syncthreads();
        for (unsigned e = tid; e < GC * 8; e += 256) {
            unsigned t = e / 8, d = (e % 8) * 4;
            bool in = t0 + t < n;
            float4 u = in ? *(const float4 *)(qg + (size_t)(t0 + t) * cd + qd * 32 + d) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 v = in ? *(const float4 *)(kg + (size_t)(t0 + t) * cd + qd * 32 + d) : make_float4(0.f, 0.f, 0.f, 0.f);
            sq[t][d] = u.x, sq[t][d + 1] = u.y, sq[t][d + 2] = u.z, sq[t][d + 3] = u.w;
            sk[t][d] = v.x, sk[t][d + 1] = v.y, sk[t][d + 2] = v.z, sk[t][d + 3] = v.w;
        }
        __syncthreads();
        for (int d = 0; d < 32; d++) {
            float x[4], y[4];
#pragma unroll
            for (int r = 0; r < 4; r++) x[r] = sq[ti + 16 * r][d], y[r] = sk[tj + 16 * r][d];
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int c = 0; c < 4; c++) g[r][c] += x[r] * y[c];
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 4; c++) {
            unsigned i = ti + 16 * r, j = tj + 16 * c;
            sPT[j][i] = j <= i ? expf(sL[i] - sL[j]) * g[r][c] : 0.f;
        }
    // P Delta: a warp 8 tokens, a lane columns ln + 32m
    unsigned ln = tid & 31, w = tid >> 5;
    float o[8][4] = {};
    for (unsigned hf = 0; hf < 2; hf++) {
        __syncthreads();
        for (unsigned e = tid; e < GC * 16; e += 256) {
            unsigned j = e / 16, c = (e % 16) * 4;
            *(float4 *)&sd[j][c] = *(const float4 *)(U + (size_t)(t0 + j) * 128 + hf * 64 + c);
        }
        __syncthreads();
        for (unsigned j = 0; j < w * 8 + 8; j++) {
            float d0 = sd[j][ln], d1 = sd[j][ln + 32];
            float4 pa = *(const float4 *)&sPT[j][w * 8], pb = *(const float4 *)&sPT[j][w * 8 + 4];
            float p[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
#pragma unroll
            for (int r = 0; r < 8; r++) {
                o[r][hf * 2] += p[r] * d0;
                o[r][hf * 2 + 1] += p[r] * d1;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; r++) {
        unsigned t = t0 + w * 8 + r;
        if (t >= n) break;
        float *orow = o_all + (size_t)t * nv * 128 + h * 128;
        const float *zr = z + (size_t)t * nv * 128 + h * 128;
        float ss = 0.f;
#pragma unroll
        for (int m = 0; m < 4; m++) {
            o[r][m] += orow[ln + 32 * m];
            ss += o[r][m] * o[r][m];
        }
        for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k); // in every lane
        float inv = rsqrtf(ss / 128.f + eps);
#pragma unroll
        for (int m = 0; m < 4; m++) {
            unsigned c = ln + 32 * m;
            float gate = gate_silu ? siluf(zr[c]) : sigm(zr[c]);
            orow[c] = normw[c] * (o[r][m] * inv) * gate;
        }
    }
}

// ---- the VRAM expert cache: its kernels are xexact.cuh's (the file's tiles, the CPU's bits) ----

// act = silu(gate) * up per hit, quantized to int8 per 64 (one warp per group of 64): prefill's
// streamed experts (xpf.zig); the cache's is k_xe_act (xexact.cuh).
extern "C" __global__ void k_xc_act(const float *gu, const unsigned *count, signed char *aq, float *as, unsigned I) {
    unsigned i = blockIdx.y;
    if (i >= count[0]) return;
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= I) return;
    const float *row = gu + (size_t)i * 2 * I;
    float v0 = siluf(row[g * 64 + lane]) * row[I + g * 64 + lane];
    float v1 = siluf(row[g * 64 + 32 + lane]) * row[I + g * 64 + 32 + lane];
    float m = fmaxf(fabsf(v0), fabsf(v1));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float inv = m > 0.f ? 127.f / m : 0.f;
    aq[(size_t)i * I + g * 64 + lane] = (signed char)__float2int_rn(v0 * inv);
    aq[(size_t)i * I + g * 64 + 32 + lane] = (signed char)__float2int_rn(v1 * inv);
    if (lane == 0) as[(size_t)i * (I / 64) + g] = m / 127.f;
}

// moe.route on the GPU, one warp: the k largest logits (lower index on ties), ascending
// by expert, into table [k, ids..]; weights exp(l - max) over their sum (norm) or over every
// logit's, summed in the CPU's order. Lane x holds logits x + 32j (E <= 256); each pass takes
// lane 0's pick of the warp's best untaken logit, the same as the serial scan in ad_route_old.
// ZINC_ROUTE_BIAS (moe.zig biasSwap, bit for bit): sel ascending, rmap[e] != ~0u is
// resident. While the strongest resident outside sel trails the weakest non-resident
// inside by at most log(1-eps) on the logits (p_res >= (1-eps) p_weak), swap them in;
// resident ties keep the lower expert, weakness ties drop the higher. Lane 0 only.
// eps <= 0 or no map: nothing. Returns the swaps (at most k).
__device__ ZI unsigned ad_bias(const float *l, unsigned E, unsigned k, unsigned *sel, const unsigned *rmap, float eps) {
    if (eps <= 0.f || !rmap) return 0;
    float thr = log1pf(-eps);
    unsigned n = 0;
    while (n < k) {
        unsigned w = ~0u, b = ~0u;
        for (unsigned i = 0; i < k; i++)
            if (rmap[sel[i]] == ~0u && (w == ~0u || l[sel[i]] <= l[w])) w = sel[i];
        if (w == ~0u) break;
        for (unsigned e = 0; e < E; e++) {
            if (rmap[e] == ~0u) continue;
            bool in = false;
            for (unsigned i = 0; i < k; i++) in |= sel[i] == e;
            if (!in && (b == ~0u || l[e] > l[b])) b = e;
        }
        if (b == ~0u || l[b] - l[w] < thr) break;
        for (unsigned i = 0; i < k; i++)
            if (sel[i] == w) sel[i] = b;
        for (unsigned i = 1; i < k; i++)
            for (unsigned j = i; j > 0 && sel[j - 1] > sel[j]; j--) {
                unsigned t = sel[j];
                sel[j] = sel[j - 1];
                sel[j - 1] = t;
            }
        n++;
    }
    return n;
}

__device__ void ad_route_old(const float *l, unsigned E, unsigned k, unsigned norm, unsigned *ids, float *w, const unsigned *rmap, float eps, unsigned *swaps);
__device__ ZI void ad_route(const float *l, unsigned E, unsigned k, unsigned norm, unsigned *ids, float *w, const unsigned *rmap, float eps, unsigned *swaps) {
    if (E > 256) return ad_route_old(l, E, k, norm, ids, w, rmap, eps, swaps);
    __shared__ unsigned sel[32];
    const unsigned full = 0xffffffffu, none = 0xffffffffu;
    unsigned lane = threadIdx.x;
    float mx = -INFINITY;
    for (unsigned e = lane; e < E; e += 32) mx = fmaxf(mx, l[e]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(full, mx, o));
    mx = __shfl_sync(full, mx, 0);
    unsigned taken = 0;
    float lv[8];
#pragma unroll
    for (unsigned j = 0; j < 8; j++) {
        unsigned e = lane + 32 * j;
        lv[j] = e < E ? l[e] : 0.f;
        if (e >= E) taken |= 1u << j;
    }
    for (unsigned i = 0; i < k; i++) {
        float bv = -INFINITY;
        unsigned bi = none;
#pragma unroll
        for (unsigned j = 0; j < 8; j++)
            if (!(taken >> j & 1) && (bi == none || lv[j] > bv)) bv = lv[j], bi = lane + 32 * j;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(full, bv, o);
            unsigned oi = __shfl_xor_sync(full, bi, o);
            if (oi != none && (bi == none || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
        }
        bi = __shfl_sync(full, bi, 0);
        if (lane == 0) sel[i] = bi;
        if (bi != none && (bi & 31) == lane) taken |= 1u << (bi >> 5);
    }
    __syncwarp();
    if (lane == 0)
        for (unsigned i = 1; i < k; i++)
            for (unsigned j = i; j > 0 && sel[j - 1] > sel[j]; j--) {
                unsigned t = sel[j];
                sel[j] = sel[j - 1];
                sel[j - 1] = t;
            }
    __syncwarp();
    if (lane == 0 && swaps) *swaps = ad_bias(l, E, k, sel, rmap, eps);
    __syncwarp();
    float v = 0.f, d = 0.f;
    if (lane < k) v = (float)exp((double)(l[sel[lane]] - mx));
    if (norm) {
        for (unsigned i = 0; i < k; i++) d += __shfl_sync(full, v, i);
    } else {
        for (unsigned base = 0; base < E; base += 32) {
            unsigned e = base + lane;
            float ex = e < E ? (float)exp((double)(l[e] - mx)) : 0.f;
            unsigned cnt = E - base < 32 ? E - base : 32;
            for (unsigned s = 0; s < cnt; s++) d += __shfl_sync(full, ex, s);
        }
    }
    if (lane < k) ids[lane] = sel[lane], w[lane] = v / d;
}

__device__ ZI void ad_route_old(const float *l, unsigned E, unsigned k, unsigned norm, unsigned *ids, float *w, const unsigned *rmap, float eps, unsigned *swaps) {
    __shared__ unsigned sel[32];
    unsigned lane = threadIdx.x;
    float mx = -INFINITY;
    for (unsigned e = lane; e < E; e += 32) mx = fmaxf(mx, l[e]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    for (unsigned i = 0; i < k; i++) {
        float bv = -INFINITY;
        unsigned bi = 0xffffffffu;
        for (unsigned e = lane; e < E; e += 32) {
            bool taken = false;
            for (unsigned j = 0; j < i; j++) taken |= sel[j] == e;
            if (!taken && (bi == 0xffffffffu || l[e] > bv)) bv = l[e], bi = e;
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (oi != 0xffffffffu && (bi == 0xffffffffu || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
        }
        if (lane == 0) sel[i] = bi;
        __syncwarp();
    }
    if (lane != 0) return;
    if (swaps) *swaps = ad_bias(l, E, k, sel, rmap, eps);
    for (unsigned i = 1; i < k; i++)
        for (unsigned j = i; j > 0 && sel[j - 1] > sel[j]; j--) {
            unsigned t = sel[j];
            sel[j] = sel[j - 1];
            sel[j - 1] = t;
        }
    float d = 0.f, v[32];
    for (unsigned i = 0; i < k; i++) v[i] = (float)exp((double)(l[sel[i]] - mx));
    if (norm)
        for (unsigned i = 0; i < k; i++) d += v[i];
    else
        for (unsigned e = 0; e < E; e++) d += (float)exp((double)(l[e] - mx));
    for (unsigned i = 0; i < k; i++) ids[i] = sel[i], w[i] = v[i] / d;
}

extern "C" __global__ void k_route(const float *l, unsigned E, unsigned k, unsigned norm, unsigned *table, float *w) {
    if (threadIdx.x == 0) table[0] = k;
    ad_route(l, E, k, norm, table + 1, w, nullptr, 0.f, nullptr);
}

// k_route for n tokens (block t: logits row t into sel, w [n][k]): prefill's routing
extern "C" __global__ void k_route_n(const float *l, unsigned E, unsigned k, unsigned norm, unsigned *sel, float *w) {
    size_t t = blockIdx.x;
    ad_route(l + t * E, E, k, norm, sel + t * k, w + t * k, nullptr, 0.f, nullptr);
}

// test-only (route_test.zig): the serial ad_route_old behind k_route and k_route_n
extern "C" __global__ void k_route_ref(const float *l, unsigned E, unsigned k, unsigned norm, unsigned *table, float *w) {
    if (threadIdx.x == 0) table[0] = k;
    ad_route_old(l, E, k, norm, table + 1, w, nullptr, 0.f, nullptr);
}

extern "C" __global__ void k_route_ref_n(const float *l, unsigned E, unsigned k, unsigned norm, unsigned *sel, float *w) {
    size_t t = blockIdx.x;
    ad_route_old(l + t * E, E, k, norm, sel + t * k, w + t * k, nullptr, 0.f, nullptr);
}

// k_route for n tokens into runOn's tables (block t: table + t ts, w + t ws): a round's rows
extern "C" __global__ void k_route_t(const float *l, unsigned E, unsigned k, unsigned norm, unsigned *table, float *w, unsigned ts, unsigned ws) {
    size_t t = blockIdx.x;
    if (threadIdx.x == 0) table[t * ts] = k;
    ad_route(l + t * E, E, k, norm, table + t * ts + 1, w + t * ws, nullptr, 0.f, nullptr);
}

// k_route for a verify round's n rows in one launch (block r: logits row r into table
// [r (1 + k)], its weights at w + r k): the bytes n k_route launches write, each at its row.
extern "C" __global__ void k_route_rows(const float *l, unsigned E, unsigned k, unsigned norm, unsigned *table, float *w) {
    size_t r = blockIdx.x;
    unsigned *t = table + r * (1 + k);
    if (threadIdx.x == 0) t[0] = k;
    ad_route(l + r * E, E, k, norm, t + 1, w + r * k, nullptr, 0.f, nullptr);
}

// Decode routing for a cached layer (k <= 8), one block: ad_route on warp 0, then the
// choice against the layer's cache map (expert -> slot, ~0u: none). The hits go to table/w
// in route order (runOn's input, zero-padded to 8); st[0] = misses. To mapped host memory:
// log [ids 8 | wts 8 | hit mask | k], x into hx if anything missed, then *flag = 1 (all
// hit) or 2.
extern "C" __global__ void k_xroute(const float *l, unsigned E, unsigned k, unsigned norm, const unsigned *map,
                                    unsigned *table, float *w, unsigned *st, unsigned *log, const float *x, float *hx,
                                    unsigned n, volatile unsigned *flag, float bias_eps, unsigned *swaps) {
    __shared__ unsigned sel[8], miss, sw;
    __shared__ float wv[8];
    unsigned t = threadIdx.x;
    if (t < 32) ad_route(l, E, k, norm, sel, wv, map, bias_eps, &sw);
    __syncthreads();
    if (t < 32) {
        unsigned e = t < k ? sel[t] : 0, s = t < k ? map[e] : ~0u;
        float wt = t < k ? wv[t] : 0.f;
        unsigned mask = __ballot_sync(0xffffffffu, s != ~0u), nh = __popc(mask);
        if (s != ~0u) {
            unsigned p = __popc(mask & ((1u << t) - 1));
            table[1 + p] = s, w[p] = wt;
        }
        if (t >= nh && t < 8) table[1 + t] = 0, w[t] = 0.f;
        if (t < k) log[t] = e, log[8 + t] = __float_as_uint(wt);
        if (t == 0) table[0] = nh, log[16] = mask, log[17] = k, log[18] = sw, st[0] = miss = k - nh, swaps[0] = sw;
    }
    __syncthreads();
    if (miss)
        for (unsigned i = t; i < n; i += blockDim.x) hx[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (t == 0) *flag = miss ? 2 : 1;
}

// y = the layer's k experts in routing order (log: ids 8 | wts 8 | hit mask | k), as the
// CPU sums them: a hit is the cache's output (yk, hit order), a miss the CPU's row (mapped
// rows, miss order). With misses it first waits for the host's *go.
extern "C" __global__ void k_xland(const unsigned *st, const volatile unsigned *go, const volatile unsigned *log,
                                   const volatile float *rows, const float *yk, float *y, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned miss = st[0];
    if (miss) {
        if (threadIdx.x == 0)
            while (*go == 0) {
#if __CUDA_ARCH__ >= 700
                __nanosleep(256);
#endif
            }
        __syncthreads();
        __threadfence_system();
    }
    if (i >= n) return;
    unsigned k = log[17], mask = log[16], h = 0, c = 0;
    float s = 0.f;
    for (unsigned o = 0; o < k; o++) {
        float v = (mask >> o) & 1 ? yk[(size_t)(h++) * n + i] : rows[(size_t)(c++) * n + i];
        s = __fadd_rn(s, __fmul_rn(__uint_as_float(log[8 + o]), v));
    }
    y[i] = s;
}

// Decode routing for a cached layer run wholly on the GPU (ZINC_GPU_LOOP), one warp:
// ad_route, then each of the k experts' matrices in route order: a hit's in its slot (pool +
// slot * stride + the slot's offsets o0..o3), a miss's in scratch slot t (sbytes apart),
// where k_xloop_copy brings it from the mapped experts file (src [8][4] its regions there,
// from htab [E][4]: gate_up tiles, scales, down tiles, scales; 0 for a hit). ent [8][4],
// cnt[0] = k, w [8] the weights; to mapped host memory the log [ids 8 | wts 8 | hit mask |
// k] for the host's counts, then *flag = 1 (all hit) or 2. Nothing waits for the host.
extern "C" __global__ void k_xloop_route(const float *l, unsigned E, unsigned k, unsigned norm, const unsigned *map,
                                         const unsigned long long *htab, unsigned long long pool, unsigned long long stride,
                                         unsigned long long o0, unsigned long long o1, unsigned long long o2,
                                         unsigned long long o3, unsigned long long *ent, unsigned *cnt, float *w,
                                         unsigned *log, volatile unsigned *flag, unsigned long long scratch,
                                         unsigned long long sbytes, unsigned long long *src, float bias_eps, unsigned *swaps) {
    __shared__ unsigned sel[8], sw;
    __shared__ float wv[8];
    unsigned t = threadIdx.x;
    ad_route(l, E, k, norm, sel, wv, map, bias_eps, &sw);
    __syncwarp();
    unsigned e = t < k ? sel[t] : 0, s = t < k ? map[e] : ~0u;
    unsigned mask = __ballot_sync(0xffffffffu, s != ~0u);
    if (t < k) {
        unsigned long long *q = ent + 4 * t;
        if (s != ~0u) {
            unsigned long long b = pool + (unsigned long long)s * stride;
            q[0] = b + o0, q[1] = b + o1, q[2] = b + o2, q[3] = b + o3;
            src[4 * t] = 0;
        } else {
            const unsigned long long *h = htab + 4 * (size_t)e;
            unsigned long long b = scratch + t * sbytes;
            q[0] = b + o0, q[1] = b + o1, q[2] = b + o2, q[3] = b + o3;
            src[4 * t] = h[0], src[4 * t + 1] = h[1], src[4 * t + 2] = h[2], src[4 * t + 3] = h[3];
        }
        w[t] = wv[t];
        log[t] = e, log[8 + t] = __float_as_uint(wv[t]);
    }
    if (t == 0) cnt[0] = k, log[16] = mask, log[17] = k, log[18] = sw, swaps[0] = sw;
    if (t >= k && t < 8) src[4 * t] = 0;
    __threadfence_system();
    __syncwarp();
    if (t == 0) *flag = mask == (1u << k) - 1 ? 1 : 2;
}

// k_xloop_route's misses into their scratch slots (src [8][4]: an entry's four regions in
// mapped host memory, 0 for a hit): n0..n3 bytes each to slot t + o0..o3, read once over
// the bus in whole lines (grid.y: the entry).
extern "C" __global__ void k_xloop_copy(const unsigned long long *src, unsigned char *scratch, unsigned long long sbytes,
                                        unsigned long long o0, unsigned long long o1, unsigned long long o2,
                                        unsigned long long o3, unsigned n0, unsigned n1, unsigned n2, unsigned n3) {
    unsigned t = blockIdx.y;
    if (src[4 * t] == 0) return;
    unsigned long long off[4] = {o0, o1, o2, o3};
    unsigned n[4] = {n0, n1, n2, n3};
    size_t i0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x, step = (size_t)gridDim.x * blockDim.x;
    for (int j = 0; j < 4; j++) {
        const unsigned char *a = (const unsigned char *)src[4 * t + j];
        unsigned char *b = scratch + t * sbytes + off[j];
        if ((((size_t)a | n[j]) & 15) == 0) { // (b: slot and offsets are multiples of 16, xcache.offsets)
            const zu4 *a4 = (const zu4 *)a;
            zu4 *b4 = (zu4 *)b;
            for (size_t i = i0; i < n[j] / 16; i += step) b4[i] = a4[i];
        } else {
            const unsigned short *a2 = (const unsigned short *)a; // (scales: 2-byte aligned)
            unsigned short *b2 = (unsigned short *)b;
            for (size_t i = i0; i < n[j] / 2; i += step) b2[i] = a2[i];
        }
    }
}

extern "C" __global__ void k_add(float *y, const float *x, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

// k_gdn_head for dk = dv = 128 in one pass: 512 threads a head, thread (row group rg,
// column j) keeps rows rg*32.. of column j in registers; partial sums meet in shared memory.
extern "C" __global__ void __launch_bounds__(512) k_gdn_head1(float *S_all, const float *q, const float *k, const float *v, const float *z,
                                                              const float *a, const float *b, const float *a_exp, const float *dt_bias,
                                                              const float *normw, float *o_all, unsigned dk, unsigned dv, unsigned rep,
                                                              float eps, unsigned gate_silu) {
    __shared__ float sq[128], sk[128], red[4][128], nrm[4];
    unsigned t = threadIdx.x, lane = t & 31, w = t >> 5, cg = w & 3, rg = w >> 2;
    unsigned h = blockIdx.x, j = cg * 32 + lane;
    if (t < 128) {
        sq[t] = q[(h / rep) * 128 + t];
        sk[t] = k[(h / rep) * 128 + t];
    }
    __syncthreads();
    float ax = a[h] + dt_bias[h];
    float sp = ax > 20.f ? ax : log1pf(__expf(ax));
    float decay = __expf(-a_exp[h] * sp), beta = sigm(b[h]);
    float *S = S_all + (size_t)h * 128 * 128 + (size_t)rg * 32 * 128 + j;
    float c[32], p = 0.f;
#pragma unroll
    for (int r = 0; r < 32; r++) {
        c[r] = S[r * 128] * decay;
        p += c[r] * sk[rg * 32 + r];
    }
    red[rg][j] = p;
    __syncthreads();
    float delta = (v[h * 128 + j] - (red[0][j] + red[1][j] + red[2][j] + red[3][j])) * beta;
    __syncthreads();
    float o = 0.f;
#pragma unroll
    for (int r = 0; r < 32; r++) {
        c[r] += sk[rg * 32 + r] * delta;
        S[r * 128] = c[r];
        o += c[r] * sq[rg * 32 + r];
    }
    red[rg][j] = o;
    __syncthreads();
    if (rg == 0) {
        o = red[0][j] + red[1][j] + red[2][j] + red[3][j];
        float s = warpSum(o * o);
        if (lane == 0) nrm[cg] = s;
    }
    __syncthreads();
    if (rg == 0) {
        float inv = rsqrtf((nrm[0] + nrm[1] + nrm[2] + nrm[3]) / 128.f + eps);
        float zz = z[h * 128 + j];
        float gate = gate_silu ? siluf(zz) : sigm(zz);
        o_all[h * 128 + j] = normw[j] * (o * inv) * gate;
    }
}

// out[o + i] = g[i] * inv * ww[i] over one group and its int8 copy: each warp normalizes 64
// values at a time and writes them, their int8 copy and its scale.
__device__ __forceinline__ void normQ(const float *g, const float *ww, float *out, signed char *xq, float *xs, size_t o, unsigned group, float inv) {
    unsigned lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (unsigned c = wp; c * 64 < group; c += nw) {
        unsigned i0 = c * 64 + lane, i1 = i0 + 32;
        float a = g[i0] * inv * ww[i0], b = g[i1] * inv * ww[i1];
        out[o + i0] = a;
        out[o + i1] = b;
        float m = fmaxf(fabsf(a), fabsf(b));
        for (int s = 16; s > 0; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
        float iv = m > 0.f ? 127.f / m : 0.f;
        xq[o + i0] = (signed char)__float2int_rn(a * iv);
        xq[o + i1] = (signed char)__float2int_rn(b * iv);
        if (lane == 0) xs[o / 64 + c] = m / 127.f;
    }
}

// k_group_rms then k_quant_x in one launch: 1024 threads a group.
extern "C" __global__ void __launch_bounds__(1024) k_group_rms_q(const float *x, const float *w, float *out, signed char *xq, float *xs,
                                                                 unsigned group, float eps, unsigned wmod) {
    size_t o = (size_t)blockIdx.x * group;
    const float *g = x + o;
    const float *ww = w + (size_t)(blockIdx.x % wmod) * group;
    if (group == 2048) {
        unsigned wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        unsigned i0 = wp * 64 + lane, i1 = i0 + 32;
        float v0 = g[i0], v1 = g[i1];
        float inv = rsqrtf(blockSum(v0 * v0 + v1 * v1) / 2048.f + eps);
        float a = v0 * inv * ww[i0], b = v1 * inv * ww[i1];
        out[o + i0] = a;
        out[o + i1] = b;
        float m = fmaxf(fabsf(a), fabsf(b));
        for (int s = 16; s > 0; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
        float iv = m > 0.f ? 127.f / m : 0.f;
        xq[o + i0] = (signed char)__float2int_rn(a * iv);
        xq[o + i1] = (signed char)__float2int_rn(b * iv);
        if (lane == 0) xs[o / 64 + wp] = m / 127.f;
        return;
    }
    float ss = 0.f;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) ss += g[i] * g[i];
    normQ(g, ww, out, xq, xs, o, group, rsqrtf(blockSum(ss) / group + eps));
}

// k_moe_out (shy not null) or k_inject_raw, then k_group_rms_q of the new streams (a group
// each, w per stream): the end of one block and the next one's norm in one launch.
extern "C" __global__ void __launch_bounds__(1024) k_add_rms_q(float *streams, const float *y, const float *shy, const float *scale,
                                                               const float *raw, const float *w, float *out, signed char *xq,
                                                               float *xs, unsigned group, float eps, unsigned hc) {
    size_t o = (size_t)blockIdx.x * group;
    float *g = streams + o;
    float f = 2.f * sigm(raw[blockIdx.x] / hc), sg = shy ? sigm(scale[0]) : 0.f;
    if (group == 2048) {
        unsigned wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        unsigned i0 = wp * 64 + lane, i1 = i0 + 32;
        float v0 = g[i0] + f * (shy ? y[i0] + sg * shy[i0] : y[i0]);
        float v1 = g[i1] + f * (shy ? y[i1] + sg * shy[i1] : y[i1]);
        g[i0] = v0;
        g[i1] = v1;
        float inv = rsqrtf(blockSum(v0 * v0 + v1 * v1) / 2048.f + eps);
        const float *ww = w + o;
        float a = v0 * inv * ww[i0], b = v1 * inv * ww[i1];
        out[o + i0] = a;
        out[o + i1] = b;
        float m = fmaxf(fabsf(a), fabsf(b));
        for (int s = 16; s > 0; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
        float iv = m > 0.f ? 127.f / m : 0.f;
        xq[o + i0] = (signed char)__float2int_rn(a * iv);
        xq[o + i1] = (signed char)__float2int_rn(b * iv);
        if (lane == 0) xs[o / 64 + wp] = m / 127.f;
        return;
    }
    float ss = 0.f;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) {
        float v = g[i] + f * (shy ? y[i] + sg * shy[i] : y[i]);
        g[i] = v;
        ss += v * v;
    }
    float inv = rsqrtf(blockSum(ss) / group + eps); // its barrier: g's new values block-wide
    normQ(g, w + o, out, xq, xs, o, group, inv);
}

// Multi-token prefill fused inject (+ optional MoE scaled shared add) + group RMSNorm + int8 quant.
// grid = (hc * n, 1, 1), block = (1024, 1, 1); inj holds activated 2*sigmoid(raw/hc).
extern "C" __global__ void __launch_bounds__(1024) k_inject_rms_q(float *streams, const float *y, const float *shy, const float *scale,
                                                                  const float *inj, const float *w, float *out, signed char *xq,
                                                                  float *xs, unsigned group, float eps, unsigned hc) {
    unsigned b = blockIdx.x, t = b / hc, s = b % hc;
    size_t o = (size_t)b * group;
    float *g = streams + o;
    const float *yt = y + (size_t)t * group;
    const float *shyt = shy ? shy + (size_t)t * group : nullptr;
    float f = inj[b], sg = shyt ? sigm(scale[t]) : 0.f;
    if (group == 2048) {
        unsigned wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        unsigned i0 = wp * 64 + lane, i1 = i0 + 32;
        float v0 = g[i0] + f * (shyt ? yt[i0] + sg * shyt[i0] : yt[i0]);
        float v1 = g[i1] + f * (shyt ? yt[i1] + sg * shyt[i1] : yt[i1]);
        g[i0] = v0;
        g[i1] = v1;
        float inv = rsqrtf(blockSum(v0 * v0 + v1 * v1) / 2048.f + eps);
        const float *ww = w + (size_t)s * 2048;
        float a = v0 * inv * ww[i0], b2 = v1 * inv * ww[i1];
        out[o + i0] = a;
        out[o + i1] = b2;
        float m = fmaxf(fabsf(a), fabsf(b2));
        for (int sh = 16; sh > 0; sh >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, sh));
        float iv = m > 0.f ? 127.f / m : 0.f;
        xq[o + i0] = (signed char)__float2int_rn(a * iv);
        xq[o + i1] = (signed char)__float2int_rn(b2 * iv);
        if (lane == 0) xs[o / 64 + wp] = m / 127.f;
        return;
    }
    float ss = 0.f;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) {
        float v = g[i] + f * (shyt ? yt[i] + sg * shyt[i] : yt[i]);
        g[i] = v;
        ss += v * v;
    }
    float inv = rsqrtf(blockSum(ss) / group + eps);
    normQ(g, w + (size_t)s * group, out, xq, xs, o, group, inv);
}

// One-CTA-per-token fused inject + RMSNorm + int8 quant for hc = 4, group = 2048: reads y/shy once across all 4 streams.
// grid = (n, 1, 1), block = (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) k_inject_rms_q4(float *streams, const float *y, const float *shy, const float *scale,
                                                                  const float *inj, const float *w, float *out, signed char *xq,
                                                                  float *xs, float eps) {
    __shared__ float part[4][8];
    unsigned t = blockIdx.x;
    unsigned wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned b0 = (wp * 2) * 128 + lane * 4;
    unsigned b1 = b0 + 128;
    const float *yt = y + (size_t)t * 2048;
    float4 d0 = *(const float4 *)(yt + b0);
    float4 d1 = *(const float4 *)(yt + b1);
    if (shy) {
        const float *shyt = shy + (size_t)t * 2048;
        float sg = sigm(scale[t]);
        float4 s0 = *(const float4 *)(shyt + b0);
        float4 s1 = *(const float4 *)(shyt + b1);
        d0.x += sg * s0.x; d0.y += sg * s0.y; d0.z += sg * s0.z; d0.w += sg * s0.w;
        d1.x += sg * s1.x; d1.y += sg * s1.y; d1.z += sg * s1.z; d1.w += sg * s1.w;
    }
    const float *in = inj + (size_t)t * 4;
    float4 sv0[4], sv1[4];
#pragma unroll
    for (unsigned s = 0; s < 4; s++) {
        size_t o = ((size_t)t * 4 + s) * 2048;
        float *g = streams + o;
        float f = in[s];
        float4 v0 = *(const float4 *)(g + b0);
        float4 v1 = *(const float4 *)(g + b1);
        v0.x += f * d0.x; v0.y += f * d0.y; v0.z += f * d0.z; v0.w += f * d0.w;
        v1.x += f * d1.x; v1.y += f * d1.y; v1.z += f * d1.z; v1.w += f * d1.w;
        *(float4 *)(g + b0) = v0;
        *(float4 *)(g + b1) = v1;
        sv0[s] = v0;
        sv1[s] = v1;
        float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
                   v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
        ss = warpSum(ss);
        if (lane == 0) part[s][wp] = ss;
    }
    __syncthreads();
#pragma unroll
    for (unsigned s = 0; s < 4; s++) {
        size_t o = ((size_t)t * 4 + s) * 2048;
        float tot = part[s][0] + part[s][1] + part[s][2] + part[s][3] +
                    part[s][4] + part[s][5] + part[s][6] + part[s][7];
        float inv = rsqrtf(tot / 2048.f + eps);
        const float *ww = w + (size_t)s * 2048;
        float4 w0 = *(const float4 *)(ww + b0);
        float4 w1 = *(const float4 *)(ww + b1);
        float4 v0 = sv0[s], v1 = sv1[s];
        float4 a0 = make_float4(v0.x * inv * w0.x, v0.y * inv * w0.y, v0.z * inv * w0.z, v0.w * inv * w0.w);
        float4 a1 = make_float4(v1.x * inv * w1.x, v1.y * inv * w1.y, v1.z * inv * w1.z, v1.w * inv * w1.w);
        *(float4 *)(out + o + b0) = a0;
        *(float4 *)(out + o + b1) = a1;
        float m0 = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w)));
        float m1 = fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w)));
#pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, sh));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, sh));
        }
        float iv0 = m0 > 0.f ? 127.f / m0 : 0.f;
        float iv1 = m1 > 0.f ? 127.f / m1 : 0.f;
        unsigned q0 = ((unsigned)(signed char)__float2int_rn(a0.x * iv0) & 0xffu) |
                      (((unsigned)(signed char)__float2int_rn(a0.y * iv0) & 0xffu) << 8) |
                      (((unsigned)(signed char)__float2int_rn(a0.z * iv0) & 0xffu) << 16) |
                      (((unsigned)(signed char)__float2int_rn(a0.w * iv0) & 0xffu) << 24);
        unsigned q1 = ((unsigned)(signed char)__float2int_rn(a1.x * iv1) & 0xffu) |
                      (((unsigned)(signed char)__float2int_rn(a1.y * iv1) & 0xffu) << 8) |
                      (((unsigned)(signed char)__float2int_rn(a1.z * iv1) & 0xffu) << 16) |
                      (((unsigned)(signed char)__float2int_rn(a1.w * iv1) & 0xffu) << 24);
        *(unsigned *)(xq + o + b0) = q0;
        *(unsigned *)(xq + o + b1) = q1;
        if ((lane & 15) == 0) {
            xs[(o + b0) / 64] = m0 / 127.f;
            xs[(o + b1) / 64] = m1 / 127.f;
        }
    }
}

// Multi-token fused MoE scaled shared add + stream inject (reads y and shy once across all hc streams).
// grid = ((H * n + 255) / 256, 1, 1), block = (256, 1, 1).
extern "C" __global__ void k_moe_inject_n(float *streams, const float *y, const float *shy, const float *scale,
                                          const float *inj, unsigned H, unsigned hc, unsigned n) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * n) return;
    unsigned t = idx / H, j = idx - t * H;
    float val = y[idx] + sigm(scale[t]) * shy[idx];
    float *st = streams + (size_t)t * hc * H + j;
    const float *in = inj + (size_t)t * hc;
    for (unsigned s = 0; s < hc; s++) st[(size_t)s * H] += in[s] * val;
}

// Write a, b (values base+lane, base+32+lane of x) and their int8 copy with a scale per 64.
__device__ __forceinline__ void put64q(float *out, signed char *xq, float *xs, unsigned base, unsigned lane, float a, float b) {
    out[base + lane] = a;
    out[base + 32 + lane] = b;
    float m = fmaxf(fabsf(a), fabsf(b));
    for (int s = 16; s > 0; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
    float iv = m > 0.f ? 127.f / m : 0.f;
    xq[base + lane] = (signed char)__float2int_rn(a * iv);
    xq[base + 32 + lane] = (signed char)__float2int_rn(b * iv);
    if (lane == 0) xs[base / 64] = m / 127.f;
}

// fused versions of k_rank_act, k_mix (one token) and k_silu_mul, each followed by k_quant_x;
// one warp per 64 values, n a multiple of 64
extern "C" __global__ void k_rank_act_q(float *r, signed char *xq, float *xs, unsigned n, float inv_hc) {
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= n) return;
    unsigned b0 = g * 64;
    put64q(r, xq, xs, b0, lane, siluf(r[b0 + lane] * inv_hc), siluf(r[b0 + 32 + lane] * inv_hc));
}

extern "C" __global__ void k_mix_q(const float *normed, const float *gate, float *out, signed char *xq, float *xs, unsigned H, unsigned hc) {
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= H) return;
    unsigned j0 = g * 64 + lane, j1 = j0 + 32;
    float s0 = 0.f, s1 = 0.f;
    for (unsigned k = 0; k < hc; k++) {
        s0 += sigm(gate[k * H + j0]) * normed[k * H + j0];
        s1 += sigm(gate[k * H + j1]) * normed[k * H + j1];
    }
    put64q(out, xq, xs, g * 64, lane, s0 / hc, s1 / hc);
}

// k_mix then k_quant_x for n tokens (k_mix_q's sums), H a multiple of 64
extern "C" __global__ void k_mix_qn(const float *normed, const float *gate, float *out, signed char *xq, float *xs, unsigned H, unsigned hc, unsigned n) {
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= H * n) return;
    unsigned t = g * 64 / H, j0 = g * 64 % H + lane, j1 = j0 + 32;
    const float *nr = normed + (size_t)t * hc * H, *gt = gate + (size_t)t * hc * H;
    float s0 = 0.f, s1 = 0.f;
    for (unsigned k = 0; k < hc; k++) {
        s0 += sigm(gt[k * H + j0]) * nr[k * H + j0];
        s1 += sigm(gt[k * H + j1]) * nr[k * H + j1];
    }
    put64q(out, xq, xs, g * 64, lane, s0 / hc, s1 / hc);
}

// k_rank_act_q, mvs_q8q8_256_16 (the up projection, rank 256 -> 4 streams of H) and k_mix_q in one
// launch (hc = 4). Block g owns outputs 64g..64g+63 of every stream: rows k * H + 64g + 0..63,
// 16 threads a row, so the sums are mvs_q8q8_256_16's and the outputs k_mix_q's, bit for bit.
// k_hc_up_mix_ref is the original three-phase form, kept test-only as the bit-exact oracle.
extern "C" __global__ void __launch_bounds__(1024) k_hc_up_mix_ref(const unsigned char *w, const float *r, const float *normed, float *out,
                                                                  signed char *xq, float *xs, unsigned H, float inv_hc) {
    __shared__ __align__(16) signed char sq[256];
    __shared__ float ss[4], sg[4][64], sn[4][64];
    constexpr size_t RB = (256 + 256 / 32 + 15) & ~15u;
    const unsigned t = threadIdx.x & 15, rr = threadIdx.x >> 4, base = blockIdx.x * 64;
    int4 v[4];
    float s[4];
#pragma unroll
    for (unsigned k = 0; k < 4; k++) {
        const unsigned char *row = w + (size_t)(k * H + base + rr) * RB;
        v[k] = ((const int4 *)row)[t];
        s[k] = __half2float(((const __half *)(row + 256))[t / 4]);
    }
    float nv[4]; // the mixed values, loaded while the weights come
    if (t == 0) {
#pragma unroll
        for (unsigned k = 0; k < 4; k++) nv[k] = normed[k * H + base + rr];
    }
    if (threadIdx.x < 128) { // the rank's int8 copy: a warp per 64, as put64q
        unsigned lane = threadIdx.x & 31, b0 = (threadIdx.x >> 5) * 64;
        float a = siluf(r[b0 + lane] * inv_hc), b = siluf(r[b0 + 32 + lane] * inv_hc);
        float m = fmaxf(fabsf(a), fabsf(b));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float iv = m > 0.f ? 127.f / m : 0.f;
        sq[b0 + lane] = (signed char)__float2int_rn(a * iv);
        sq[b0 + 32 + lane] = (signed char)__float2int_rn(b * iv);
        if (lane == 0) ss[b0 / 64] = m / 127.f;
    }
    __syncthreads();
    const int4 a = ((const int4 *)sq)[t];
    const float sx = ss[t / 4];
#pragma unroll
    for (unsigned k = 0; k < 4; k++) {
        int d = __dp4a(v[k].x, a.x, 0);
        d = __dp4a(v[k].y, a.y, d);
        d = __dp4a(v[k].z, a.z, d);
        d = __dp4a(v[k].w, a.w, d);
        float acc = 0.f;
        acc += s[k] * sx * (float)d;
        for (int o = 8; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (t == 0) {
            sg[k][rr] = sigm(acc);
            sn[k][rr] = nv[k];
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        unsigned lane = threadIdx.x;
        float s0 = 0.f, s1 = 0.f;
        for (unsigned k = 0; k < 4; k++) {
            s0 += sg[k][lane] * sn[k][lane];
            s1 += sg[k][lane + 32] * sn[k][lane + 32];
        }
        put64q(out, xq, xs, base, lane, s0 / 4, s1 / 4);
    }
}

// k_hc_up_mix_ref, restructured without changing any summation order: every load (weights,
// scales, the rank values the quantizers need, normed) is issued before any shuffle or expf, the
// weights stream through __ldcs (read once), all 16 dp4a land before the four shuffle reductions
// (interleaved step by step, the same tree per k), and each row's t == 0 thread accumulates the
// k-ordered mix sum in a register -- warp 0 then only stores sm[] through put64q.
// 512 threads, one pass: each thread also does the row 32 above its own (rr and rr + 32),
// on the same warps; the quantizer warps and put64q are the originals, and every per-row
// shuffle is over the same 16 lanes, so bit for bit the same. 512 threads fit two blocks
// an SM on 20-SM Pascal, so 32 blocks run in one wave (was 1.6).
extern "C" __global__ void __launch_bounds__(512, 2) k_hc_up_mix(const unsigned char *w, const float *r, const float *normed, float *out,
                                                                   signed char *xq, float *xs, unsigned H, float inv_hc) {
    __shared__ __align__(16) signed char sq[256];
    __shared__ float ss[4], sm[64];
    constexpr size_t RB = (256 + 256 / 32 + 15) & ~15u;
    const unsigned t = threadIdx.x & 15, rr = threadIdx.x >> 4, base = blockIdx.x * 64;
    float nv[2][4];
    if (t == 0) {
#pragma unroll
        for (unsigned k = 0; k < 4; k++) { nv[0][k] = normed[k * H + base + rr]; nv[1][k] = normed[k * H + base + rr + 32]; }
    }
    float q0 = 0.f, q1 = 0.f;
    if (threadIdx.x < 128) {
        unsigned lane = threadIdx.x & 31, b0 = (threadIdx.x >> 5) * 64;
        q0 = r[b0 + lane];
        q1 = r[b0 + 32 + lane];
    }
    int4 v[2][4];
    float s[2][4];
#pragma unroll
    for (unsigned p = 0; p < 2; p++)
#pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            const unsigned char *row = w + (size_t)(k * H + base + rr + p * 32) * RB;
#if defined(__clang__) || defined(ZINC_HIP)
            v[p][k] = ((const int4 *)row)[t];
#else
            v[p][k] = __ldcs(((const int4 *)row) + t);
#endif
            s[p][k] = __half2float(((const __half *)(row + 256))[t / 4]);
        }
    if (threadIdx.x < 128) {
        unsigned lane = threadIdx.x & 31, b0 = (threadIdx.x >> 5) * 64;
        float a = siluf(q0 * inv_hc), b = siluf(q1 * inv_hc);
        float m = fmaxf(fabsf(a), fabsf(b));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float iv = m > 0.f ? 127.f / m : 0.f;
        sq[b0 + lane] = (signed char)__float2int_rn(a * iv);
        sq[b0 + 32 + lane] = (signed char)__float2int_rn(b * iv);
        if (lane == 0) ss[b0 / 64] = m / 127.f;
    }
    __syncthreads();
    const int4 a = ((const int4 *)sq)[t];
    const float sx = ss[t / 4];
    float acc[2][4];
#pragma unroll
    for (unsigned p = 0; p < 2; p++) {
        int d[4];
#pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            d[k] = __dp4a(v[p][k].x, a.x, 0);
            d[k] = __dp4a(v[p][k].y, a.y, d[k]);
            d[k] = __dp4a(v[p][k].z, a.z, d[k]);
            d[k] = __dp4a(v[p][k].w, a.w, d[k]);
        }
#pragma unroll
        for (unsigned k = 0; k < 4; k++) acc[p][k] = __fmul_rn(__fmul_rn(s[p][k], sx), (float)d[k]);
    }
    for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
        for (unsigned p = 0; p < 2; p++)
#pragma unroll
            for (unsigned k = 0; k < 4; k++) acc[p][k] = __fadd_rn(acc[p][k], __shfl_down_sync(0xffffffffu, acc[p][k], o));
    }
    if (t == 0) {
#pragma unroll
        for (unsigned p = 0; p < 2; p++) {
            float m = 0.f;
#pragma unroll
            for (unsigned k = 0; k < 4; k++) m = __fmaf_rn(sigm(acc[p][k]), nv[p][k], m);
            sm[rr + p * 32] = m;
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        unsigned lane = threadIdx.x;
        put64q(out, xq, xs, base, lane, sm[lane] / 4, sm[lane + 32] / 4);
    }
}

__device__ __forceinline__ float ldcg_f32(const float *p) {
#if defined(ZINC_HIP)
    return *p;
#else
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#endif
}

// 4 blocks per 64-element group (128 blocks x 256 threads at H=2048) to saturate 48-128+ SMs,
// bit-identical to k_hc_up_mix; cnt[H/64] is zeroed once and self-resets to 0 on the 4th block
extern "C" __global__ void __launch_bounds__(256) k_hc_up_mix4(const unsigned char *w, const float *r, const float *normed, float *out,
                                                               signed char *xq, float *xs, unsigned *cnt, unsigned H, float inv_hc) {
    __shared__ __align__(16) signed char sq[256];
    __shared__ float ss[4];
    __shared__ unsigned is_last;
    constexpr size_t RB = (256 + 256 / 32 + 15) & ~15u;
    const unsigned t = threadIdx.x & 15, rr = threadIdx.x >> 4;
    const unsigned grp = blockIdx.x >> 2, base = blockIdx.x * 16;
    float nv[4];
    if (t == 0) {
#pragma unroll
        for (unsigned k = 0; k < 4; k++) nv[k] = normed[k * H + base + rr];
    }
    float q0 = 0.f, q1 = 0.f;
    if (threadIdx.x < 128) {
        unsigned lane = threadIdx.x & 31, b0 = (threadIdx.x >> 5) * 64;
        q0 = r[b0 + lane];
        q1 = r[b0 + 32 + lane];
    }
    int4 v[4];
    float s[4];
#pragma unroll
    for (unsigned k = 0; k < 4; k++) {
        const unsigned char *row = w + (size_t)(k * H + base + rr) * RB;
#if defined(__clang__) || defined(ZINC_HIP)
        v[k] = ((const int4 *)row)[t];
#else
        v[k] = __ldcs(((const int4 *)row) + t);
#endif
        s[k] = __half2float(((const __half *)(row + 256))[t / 4]);
    }
    if (threadIdx.x < 128) {
        unsigned lane = threadIdx.x & 31, b0 = (threadIdx.x >> 5) * 64;
        float a = siluf(q0 * inv_hc), b = siluf(q1 * inv_hc);
        float m = fmaxf(fabsf(a), fabsf(b));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float iv = m > 0.f ? 127.f / m : 0.f;
        sq[b0 + lane] = (signed char)__float2int_rn(a * iv);
        sq[b0 + 32 + lane] = (signed char)__float2int_rn(b * iv);
        if (lane == 0) ss[b0 / 64] = m / 127.f;
    }
    __syncthreads();
    const int4 a = ((const int4 *)sq)[t];
    const float sx = ss[t / 4];
    int d[4];
#pragma unroll
    for (unsigned k = 0; k < 4; k++) {
        d[k] = __dp4a(v[k].x, a.x, 0);
        d[k] = __dp4a(v[k].y, a.y, d[k]);
        d[k] = __dp4a(v[k].z, a.z, d[k]);
        d[k] = __dp4a(v[k].w, a.w, d[k]);
    }
    float acc[4];
#pragma unroll
    for (unsigned k = 0; k < 4; k++) acc[k] = __fmul_rn(__fmul_rn(s[k], sx), (float)d[k]);
    for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
        for (unsigned k = 0; k < 4; k++) acc[k] = __fadd_rn(acc[k], __shfl_down_sync(0xffffffffu, acc[k], o));
    }
    if (t == 0) {
        float m = 0.f;
#pragma unroll
        for (unsigned k = 0; k < 4; k++) m = __fmaf_rn(sigm(acc[k]), nv[k], m);
        out[base + rr] = m / 4.f;
    }
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) is_last = (atomicAdd(cnt + grp, 1u) == 3u) ? 1u : 0u;
    __syncthreads();
    if (is_last && threadIdx.x < 32) {
        unsigned lane = threadIdx.x, gb = grp * 64;
        if (lane == 0) cnt[grp] = 0u;
        float a0 = ldcg_f32(out + gb + lane), b0 = ldcg_f32(out + gb + 32 + lane);
        float m = fmaxf(fabsf(a0), fabsf(b0));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float iv = m > 0.f ? 127.f / m : 0.f;
        xq[gb + lane] = (signed char)__float2int_rn(a0 * iv);
        xq[gb + 32 + lane] = (signed char)__float2int_rn(b0 * iv);
        if (lane == 0) xs[grp] = m / 127.f;
    }
}

// k_hc_up_mix4 over q6g weights (256 cols -> 192 packed bytes + 8 scale bytes -> RB = 208)
extern "C" __global__ void __launch_bounds__(256) k_hc_up_mix4_q6(const unsigned char *w, const float *r, const float *normed, float *out,
                                                                  signed char *xq, float *xs, unsigned *cnt, unsigned H, float inv_hc) {
    __shared__ __align__(16) signed char sq[256];
    __shared__ float ss[4];
    __shared__ unsigned is_last;
    constexpr size_t RB = (256 / 4 * 3 + 256 / 32 + 15) & ~15u;
    const unsigned t = threadIdx.x & 15, rr = threadIdx.x >> 4;
    const unsigned grp = blockIdx.x >> 2, base = blockIdx.x * 16;
    float nv[4];
    if (t == 0) {
#pragma unroll
        for (unsigned k = 0; k < 4; k++) nv[k] = normed[k * H + base + rr];
    }
    float q0 = 0.f, q1 = 0.f;
    if (threadIdx.x < 128) {
        unsigned lane = threadIdx.x & 31, b0 = (threadIdx.x >> 5) * 64;
        q0 = r[b0 + lane];
        q1 = r[b0 + 32 + lane];
    }
    int4 v[4];
    float s[4];
#pragma unroll
    for (unsigned k = 0; k < 4; k++) {
        const unsigned char *row = w + (size_t)(k * H + base + rr) * RB;
        v[k] = q6Unpack16((const unsigned *)(row + 12 * t));
        s[k] = __half2float(((const __half *)(row + 192))[t / 4]);
    }
    if (threadIdx.x < 128) {
        unsigned lane = threadIdx.x & 31, b0 = (threadIdx.x >> 5) * 64;
        float a = siluf(q0 * inv_hc), b = siluf(q1 * inv_hc);
        float m = fmaxf(fabsf(a), fabsf(b));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float iv = m > 0.f ? 127.f / m : 0.f;
        sq[b0 + lane] = (signed char)__float2int_rn(a * iv);
        sq[b0 + 32 + lane] = (signed char)__float2int_rn(b * iv);
        if (lane == 0) ss[b0 / 64] = m / 127.f;
    }
    __syncthreads();
    const int4 a = ((const int4 *)sq)[t];
    const float sx = ss[t / 4];
    int d[4];
#pragma unroll
    for (unsigned k = 0; k < 4; k++) {
        d[k] = __dp4a(v[k].x, a.x, 0);
        d[k] = __dp4a(v[k].y, a.y, d[k]);
        d[k] = __dp4a(v[k].z, a.z, d[k]);
        d[k] = __dp4a(v[k].w, a.w, d[k]);
    }
    float acc[4];
#pragma unroll
    for (unsigned k = 0; k < 4; k++) acc[k] = __fmul_rn(__fmul_rn(s[k], sx), (float)d[k]);
    for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
        for (unsigned k = 0; k < 4; k++) acc[k] = __fadd_rn(acc[k], __shfl_down_sync(0xffffffffu, acc[k], o));
    }
    if (t == 0) {
        float m = 0.f;
#pragma unroll
        for (unsigned k = 0; k < 4; k++) m = __fmaf_rn(sigm(acc[k]), nv[k], m);
        out[base + rr] = m / 4.f;
    }
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) is_last = (atomicAdd(cnt + grp, 1u) == 3u) ? 1u : 0u;
    __syncthreads();
    if (is_last && threadIdx.x < 32) {
        unsigned lane = threadIdx.x, gb = grp * 64;
        if (lane == 0) cnt[grp] = 0u;
        float a0 = ldcg_f32(out + gb + lane), b0 = ldcg_f32(out + gb + 32 + lane);
        float m = fmaxf(fabsf(a0), fabsf(b0));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float iv = m > 0.f ? 127.f / m : 0.f;
        xq[gb + lane] = (signed char)__float2int_rn(a0 * iv);
        xq[gb + 32 + lane] = (signed char)__float2int_rn(b0 * iv);
        if (lane == 0) xs[grp] = m / 127.f;
    }
}

// k_silu_mul_q then mvs_q8q8_512_32 (the shared expert's down projection) in one launch: each
// block quantizes silu(g) * u itself (8 warps, a group of 64 each), then its 8 rows' sums are
// mvs_q8q8_512_32's, bit for bit.
extern "C" __global__ void __launch_bounds__(256) k_mv_silu_q8_512(const unsigned char *w, const float *g, const float *u, float *y,
                                                                   unsigned rows) {
    __shared__ __align__(16) signed char sq[512];
    __shared__ float ss[8];
    constexpr size_t RB = (512 + 512 / 32 + 15) & ~15u;
    const unsigned t = threadIdx.x & 31, rr = threadIdx.x >> 5, row = blockIdx.x * 8 + rr;
    const unsigned char *r = w + (size_t)(row < rows ? row : rows - 1) * RB;
    const int4 v = ((const int4 *)r)[t];
    const float s = __half2float(((const __half *)(r + 512))[t / 4]);
    const unsigned b0 = rr * 64;
    const float a0 = siluf(g[b0 + t]) * u[b0 + t], a1 = siluf(g[b0 + 32 + t]) * u[b0 + 32 + t];
    float m = fmaxf(fabsf(a0), fabsf(a1));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float iv = m > 0.f ? 127.f / m : 0.f;
    sq[b0 + t] = (signed char)__float2int_rn(a0 * iv);
    sq[b0 + 32 + t] = (signed char)__float2int_rn(a1 * iv);
    if (t == 0) ss[rr] = m / 127.f;
    __syncthreads();
    const int4 a = ((const int4 *)sq)[t];
    const float sx = ss[t / 4];
    int d = __dp4a(v.x, a.x, 0);
    d = __dp4a(v.y, a.y, d);
    d = __dp4a(v.z, a.z, d);
    d = __dp4a(v.w, a.w, d);
    float acc = 0.f;
    acc += s * sx * (float)d;
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (t == 0 && row < rows) y[row] = acc;
}

// RW = 2 twin of k_mv_silu_q8_512: 16 rows/block (halves redundant silu+quant, streams weights)
extern "C" __global__ void __launch_bounds__(256) k_mv_silu_q8_512_r2(const unsigned char *w, const float *g, const float *u, float *y,
                                                                      unsigned rows) {
    __shared__ __align__(16) signed char sq[512];
    __shared__ float ss[8];
    constexpr size_t RB = (512 + 512 / 32 + 15) & ~15u;
    const unsigned t = threadIdx.x & 31, rr = threadIdx.x >> 5, row0 = blockIdx.x * 16 + rr * 2;
    const unsigned char *r0 = w + (size_t)(row0 < rows ? row0 : rows - 1) * RB;
    const unsigned char *r1 = w + (size_t)(row0 + 1 < rows ? row0 + 1 : rows - 1) * RB;
#if defined(__clang__) || defined(ZINC_HIP)
    const int4 v0 = ((const int4 *)r0)[t], v1 = ((const int4 *)r1)[t];
#else
    const int4 v0 = __ldcs(((const int4 *)r0) + t), v1 = __ldcs(((const int4 *)r1) + t);
#endif
    const float s0 = __half2float(((const __half *)(r0 + 512))[t / 4]);
    const float s1 = __half2float(((const __half *)(r1 + 512))[t / 4]);
    const unsigned b0 = rr * 64;
    const float a0 = siluf(g[b0 + t]) * u[b0 + t], a1 = siluf(g[b0 + 32 + t]) * u[b0 + 32 + t];
    float m = fmaxf(fabsf(a0), fabsf(a1));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float iv = m > 0.f ? 127.f / m : 0.f;
    sq[b0 + t] = (signed char)__float2int_rn(a0 * iv);
    sq[b0 + 32 + t] = (signed char)__float2int_rn(a1 * iv);
    if (t == 0) ss[rr] = m / 127.f;
    __syncthreads();
    const int4 a = ((const int4 *)sq)[t];
    const float sx = ss[t / 4];
    int d0 = __dp4a(v0.x, a.x, 0);
    d0 = __dp4a(v0.y, a.y, d0);
    d0 = __dp4a(v0.z, a.z, d0);
    d0 = __dp4a(v0.w, a.w, d0);
    int d1 = __dp4a(v1.x, a.x, 0);
    d1 = __dp4a(v1.y, a.y, d1);
    d1 = __dp4a(v1.z, a.z, d1);
    d1 = __dp4a(v1.w, a.w, d1);
    // _rn muls (not a plain product): clang (sm_61) otherwise contracts the first shuffle-add below into an FMA, skipping this rounding -- 1 ulp off mvs_q8q8_512_32
    float acc0 = __fmul_rn(__fmul_rn(s0, sx), (float)d0), acc1 = __fmul_rn(__fmul_rn(s1, sx), (float)d1);
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
    }
    if (t == 0) {
        if (row0 < rows) y[row0] = acc0;
        if (row0 + 1 < rows) y[row0 + 1] = acc1;
    }
}

extern "C" __global__ void __launch_bounds__(256) k_mv_silu_q4_512_r2(const unsigned char *w, const float *g, const float *u, float *y,
                                                                      unsigned rows) {
    __shared__ __align__(16) signed char sq[512];
    __shared__ float ss[8];
    constexpr size_t RB = (512 / 2 + 512 / 32 + 15) & ~15u;
    const unsigned t = threadIdx.x & 31, rr = threadIdx.x >> 5, row0 = blockIdx.x * 16 + rr * 2;
    const unsigned char *r0 = w + (size_t)(row0 < rows ? row0 : rows - 1) * RB;
    const unsigned char *r1 = w + (size_t)(row0 + 1 < rows ? row0 + 1 : rows - 1) * RB;
    const int4 v0 = q4Unpack16((const uint2 *)(r0 + 8 * t)), v1 = q4Unpack16((const uint2 *)(r1 + 8 * t));
    const float s0 = __half2float(((const __half *)(r0 + 256))[t / 4]);
    const float s1 = __half2float(((const __half *)(r1 + 256))[t / 4]);
    const unsigned b0 = rr * 64;
    const float a0 = siluf(g[b0 + t]) * u[b0 + t], a1 = siluf(g[b0 + 32 + t]) * u[b0 + 32 + t];
    float m = fmaxf(fabsf(a0), fabsf(a1));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float iv = m > 0.f ? 127.f / m : 0.f;
    sq[b0 + t] = (signed char)__float2int_rn(a0 * iv);
    sq[b0 + 32 + t] = (signed char)__float2int_rn(a1 * iv);
    if (t == 0) ss[rr] = m / 127.f;
    __syncthreads();
    const int4 a = ((const int4 *)sq)[t];
    const float sx = ss[t / 4];
    int d0 = __dp4a(v0.x, a.x, 0);
    d0 = __dp4a(v0.y, a.y, d0);
    d0 = __dp4a(v0.z, a.z, d0);
    d0 = __dp4a(v0.w, a.w, d0);
    int d1 = __dp4a(v1.x, a.x, 0);
    d1 = __dp4a(v1.y, a.y, d1);
    d1 = __dp4a(v1.z, a.z, d1);
    d1 = __dp4a(v1.w, a.w, d1);
    float acc0 = __fmul_rn(__fmul_rn(s0, sx), (float)d0), acc1 = __fmul_rn(__fmul_rn(s1, sx), (float)d1); // _rn: see k_mv_silu_q8_512_r2
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
    }
    if (t == 0) {
        if (row0 < rows) y[row0] = acc0;
        if (row0 + 1 < rows) y[row0 + 1] = acc1;
    }
}

extern "C" __global__ void __launch_bounds__(256) k_mv_silu_q6_512_r2(const unsigned char *w, const float *g, const float *u, float *y,
                                                                      unsigned rows) {
    __shared__ __align__(16) signed char sq[512];
    __shared__ float ss[8];
    constexpr size_t RB = (512 / 4 * 3 + 512 / 32 + 15) & ~15u;
    const unsigned t = threadIdx.x & 31, rr = threadIdx.x >> 5, row0 = blockIdx.x * 16 + rr * 2;
    const unsigned char *r0 = w + (size_t)(row0 < rows ? row0 : rows - 1) * RB;
    const unsigned char *r1 = w + (size_t)(row0 + 1 < rows ? row0 + 1 : rows - 1) * RB;
    const int4 v0 = q6Unpack16((const unsigned *)(r0 + 12 * t)), v1 = q6Unpack16((const unsigned *)(r1 + 12 * t));
    const float s0 = __half2float(((const __half *)(r0 + 384))[t / 4]);
    const float s1 = __half2float(((const __half *)(r1 + 384))[t / 4]);
    const unsigned b0 = rr * 64;
    const float a0 = siluf(g[b0 + t]) * u[b0 + t], a1 = siluf(g[b0 + 32 + t]) * u[b0 + 32 + t];
    float m = fmaxf(fabsf(a0), fabsf(a1));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float iv = m > 0.f ? 127.f / m : 0.f;
    sq[b0 + t] = (signed char)__float2int_rn(a0 * iv);
    sq[b0 + 32 + t] = (signed char)__float2int_rn(a1 * iv);
    if (t == 0) ss[rr] = m / 127.f;
    __syncthreads();
    const int4 a = ((const int4 *)sq)[t];
    const float sx = ss[t / 4];
    int d0 = __dp4a(v0.x, a.x, 0);
    d0 = __dp4a(v0.y, a.y, d0);
    d0 = __dp4a(v0.z, a.z, d0);
    d0 = __dp4a(v0.w, a.w, d0);
    int d1 = __dp4a(v1.x, a.x, 0);
    d1 = __dp4a(v1.y, a.y, d1);
    d1 = __dp4a(v1.z, a.z, d1);
    d1 = __dp4a(v1.w, a.w, d1);
    float acc0 = __fmul_rn(__fmul_rn(s0, sx), (float)d0), acc1 = __fmul_rn(__fmul_rn(s1, sx), (float)d1); // _rn: see k_mv_silu_q8_512_r2
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
    }
    if (t == 0) {
        if (row0 < rows) y[row0] = acc0;
        if (row0 + 1 < rows) y[row0 + 1] = acc1;
    }
}

extern "C" __global__ void k_silu_mul_q(float *gt, const float *u, signed char *xq, float *xs, unsigned n) {
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= n) return;
    unsigned b0 = g * 64;
    put64q(gt, xq, xs, b0, lane, siluf(gt[b0 + lane]) * u[b0 + lane], siluf(gt[b0 + 32 + lane]) * u[b0 + 32 + lane]);
}

// k_inject_act then k_inject for one token: streams[s][j] += 2 sigmoid(raw[s] / hc) * y[j]
extern "C" __global__ void k_inject_raw(float *streams, const float *y, const float *raw, unsigned H, unsigned hc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * hc) return;
    streams[i] += 2.f * sigm(raw[i / H] / hc) * y[i % H];
}

// k_gdn_head1 with the q/k l2 norms (k_l2norm) folded in.
extern "C" __global__ void __launch_bounds__(512) k_gdn_head1n(float *S_all, const float *q, const float *k, const float *v, const float *z,
                                                              const float *a, const float *b, const float *a_exp, const float *dt_bias,
                                                              const float *normw, float *o_all, unsigned dk, unsigned dv, unsigned rep,
                                                              float eps, unsigned gate_silu, float qscale) {
    __shared__ float sq[128], sk[128], red[4][128], nrm[4];
    unsigned t = threadIdx.x, lane = t & 31, w = t >> 5, cg = w & 3, rg = w >> 2;
    unsigned h = blockIdx.x, j = cg * 32 + lane;
    __shared__ float nq[4], nk[4];
    if (t < 128) { // the l2 norms of q (times qscale) and k, here instead of two launches
        float qv = q[(h / rep) * 128 + t], kv = k[(h / rep) * 128 + t];
        float a2 = warpSum(qv * qv), b2 = warpSum(kv * kv);
        if (lane == 0) {
            nq[w] = a2;
            nk[w] = b2;
        }
        sq[t] = qv;
        sk[t] = kv;
    }
    __syncthreads();
    if (t < 128) {
        sq[t] *= qscale * rsqrtf(nq[0] + nq[1] + nq[2] + nq[3] + 1e-6f);
        sk[t] *= rsqrtf(nk[0] + nk[1] + nk[2] + nk[3] + 1e-6f);
    }
    __syncthreads();
    float ax = a[h] + dt_bias[h];
    float sp = ax > 20.f ? ax : log1pf(__expf(ax));
    float decay = __expf(-a_exp[h] * sp), beta = sigm(b[h]);
    float *S = S_all + (size_t)h * 128 * 128 + (size_t)rg * 32 * 128 + j;
    float c[32], p = 0.f;
#pragma unroll
    for (int r = 0; r < 32; r++) {
        c[r] = S[r * 128] * decay;
        p += c[r] * sk[rg * 32 + r];
    }
    red[rg][j] = p;
    __syncthreads();
    float delta = (v[h * 128 + j] - (red[0][j] + red[1][j] + red[2][j] + red[3][j])) * beta;
    __syncthreads();
    float o = 0.f;
#pragma unroll
    for (int r = 0; r < 32; r++) {
        c[r] += sk[rg * 32 + r] * delta;
        S[r * 128] = c[r];
        o += c[r] * sq[rg * 32 + r];
    }
    red[rg][j] = o;
    __syncthreads();
    if (rg == 0) {
        o = red[0][j] + red[1][j] + red[2][j] + red[3][j];
        float s = warpSum(o * o);
        if (lane == 0) nrm[cg] = s;
    }
    __syncthreads();
    if (rg == 0) {
        float inv = rsqrtf((nrm[0] + nrm[1] + nrm[2] + nrm[3]) / 128.f + eps);
        float zz = z[h * 128 + j];
        float gate = gate_silu ? siluf(zz) : sigm(zz);
        o_all[h * 128 + j] = normw[j] * (o * inv) * gate;
    }
}

// One channel of k_gdn_conv (same order) for K <= 8: its output; its history (hv) and
// input (in) stay in registers for convPut, the shift.
__device__ __forceinline__ float convAt(const float *raw, const float *conv, const float *hist, unsigned cd, unsigned K, unsigned ch,
                                        float *hv, float &in) {
    in = raw[ch];
#pragma unroll
    for (unsigned k = 0; k < 7; k++)
        if (k + 1 < K) hv[k] = hist[k * cd + ch];
    float acc = conv[ch * K + K - 1] * in;
#pragma unroll
    for (unsigned k = 0; k < 7; k++)
        if (k + 1 < K) acc += conv[ch * K + k] * hv[k];
    return siluf(acc);
}
__device__ __forceinline__ void convPut(float *hist, unsigned cd, unsigned K, unsigned ch, const float *hv, float in) {
#pragma unroll
    for (unsigned k = 0; k < 6; k++)
        if (k + 2 < K) hist[k * cd + ch] = hv[k + 1];
    if (K > 1) hist[(K - 2) * cd + ch] = in;
}

// k_gdn_conv, k_gdn_head1n and k_quant_x of the output in one launch (one token, dk = dv =
// 128, a block per v head). z, a, b follow the cd conv inputs in raw. Each of a key head's
// rep blocks convolves its q/k channels; the last to have read their history (cnt[kh], reset
// after) shifts it, so no block reads history another has moved. xq null: no int8 copy.
// 256 threads (was 512): each thread holds two state row groups (rg = w/4 and rg+2), the
// conv/norm/output phases run on threads 0..127 once, as before. Every
// reduction keeps its order (warpSum lanes, red[0]+..+red[3], nrm sums), so bit for bit the
// same; 256 threads fit two blocks an SM on Pascal, one wave on 20 SMs (was 1.6 waves).
extern "C" __global__ void __launch_bounds__(256, 2) k_gdn_conv_head1n(float *S_all, const float *raw, const float *conv, float *hist,
                                                                       unsigned *cnt, const float *a_exp, const float *dt_bias,
                                                                       const float *normw, float *o_all, signed char *xq, float *xs,
                                                                       unsigned cd, unsigned key_dim, unsigned K, unsigned rep,
                                                                       float eps, unsigned gate_silu, float qscale) {
    __shared__ float sq[128], sk[128], sv[128], red[4][128], dlt[128], nrm[4], nq[4], nk[4], mx[4];
    __shared__ unsigned last;
    const unsigned t = threadIdx.x, lane = t & 31, w = t >> 5, cg = w & 3, j = cg * 32 + lane;
    const unsigned h = blockIdx.x, kh = h / rep, nv = gridDim.x;
    const float *z = raw + cd, *a = z + nv * 128, *b = a + nv;
    float hq[7], hk[7], hv[7], iq = 0.f, ik = 0.f, iv;
    if (t < 128) { // the conv, as before (threads 128..255 idle here)
        const unsigned cq = kh * 128 + t, ck = key_dim + cq, cv = 2 * key_dim + h * 128 + t;
        float qv = convAt(raw, conv, hist, cd, K, cq, hq, iq), kv = convAt(raw, conv, hist, cd, K, ck, hk, ik);
        sv[t] = convAt(raw, conv, hist, cd, K, cv, hv, iv);
        convPut(hist, cd, K, cv, hv, iv); // the v channels are this block's alone
        float a2 = warpSum(qv * qv), b2 = warpSum(kv * kv);
        if (lane == 0) {
            nq[w] = a2;
            nk[w] = b2;
        }
        sq[t] = qv;
        sk[t] = kv;
    }
    __syncthreads();
    // this block's history reads have all returned (their values are used above): count it
    // done; the result is needed only at the end, so the atomic's latency hides
    unsigned done = t == 0 ? atomicAdd(cnt + kh, 1u) : 0;
    if (t == 0) last = done == rep - 1;
    if (t < 128) {
        sq[t] *= qscale * rsqrtf(nq[0] + nq[1] + nq[2] + nq[3] + 1e-6f);
        sk[t] *= rsqrtf(nk[0] + nk[1] + nk[2] + nk[3] + 1e-6f);
    }
    __syncthreads();
    float ax = a[h] + dt_bias[h];
    float sp = ax > 20.f ? ax : log1pf(__expf(ax));
    float decay = __expf(-a_exp[h] * sp), beta = sigm(b[h]);
    // p over each row group (rg = pass*2 + w/4): red[rg][j]. (S*decay)*sk, the old order;
    // the decayed state stays in registers for the update below.
    float c0[32], c1[32];
    float p0 = 0.f, p1 = 0.f;
    {
        const unsigned rg = w >> 2;
        float *S = S_all + (size_t)h * 128 * 128 + (size_t)rg * 32 * 128 + j;
#pragma unroll
        for (int r = 0; r < 32; r++) { c0[r] = S[r * 128] * decay; p0 += c0[r] * sk[rg * 32 + r]; }
        red[rg][j] = p0;
        float *S2 = S_all + (size_t)h * 128 * 128 + (size_t)(rg + 2) * 32 * 128 + j;
#pragma unroll
        for (int r = 0; r < 32; r++) { c1[r] = S2[r * 128] * decay; p1 += c1[r] * sk[(rg + 2) * 32 + r]; }
        red[rg + 2][j] = p1;
    }
    __syncthreads();
    if (t < 128) dlt[j] = (sv[j] - (red[0][j] + red[1][j] + red[2][j] + red[3][j])) * beta;
    __syncthreads();
    if (last && t < 128) { // every block of this key head has read its q/k history
        const unsigned cq = kh * 128 + t, ck = key_dim + cq;
        convPut(hist, cd, K, cq, hq, iq);
        convPut(hist, cd, K, ck, hk, ik);
        if (t == 0) cnt[kh] = 0;
    }
    // the delta update: c = decayed + sk*dlt[j], written back; o over sq, per row group
    {
        const unsigned rg = w >> 2;
        float *S = S_all + (size_t)h * 128 * 128 + (size_t)rg * 32 * 128 + j;
        float o = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r++) { c0[r] += sk[rg * 32 + r] * dlt[j]; S[r * 128] = c0[r]; o += c0[r] * sq[rg * 32 + r]; }
        red[rg][j] = o;
        float *S2 = S_all + (size_t)h * 128 * 128 + (size_t)(rg + 2) * 32 * 128 + j;
        float o2 = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r++) { c1[r] += sk[(rg + 2) * 32 + r] * dlt[j]; S2[r * 128] = c1[r]; o2 += c1[r] * sq[(rg + 2) * 32 + r]; }
        red[rg + 2][j] = o2;
    }
    __syncthreads();
    float y = 0.f;
    if (t < 128) { // threads 0..127 are the old rg == 0 warps (cg = w)
        float o = red[0][j] + red[1][j] + red[2][j] + red[3][j];
        float s = warpSum(o * o);
        if (lane == 0) nrm[cg] = s;
    }
    __syncthreads();
    if (t < 128) {
        float o = red[0][j] + red[1][j] + red[2][j] + red[3][j];
        float inv = rsqrtf((nrm[0] + nrm[1] + nrm[2] + nrm[3]) / 128.f + eps);
        float zz = z[h * 128 + j];
        float gate = gate_silu ? siluf(zz) : sigm(zz);
        y = normw[j] * (o * inv) * gate;
        o_all[h * 128 + j] = y;
        float m = fabsf(y);
        for (int s = 16; s > 0; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
        if (lane == 0) mx[cg] = m;
    }
    if (xq == nullptr) return;
    __syncthreads();
    if (t < 128) {
        float m = fmaxf(mx[cg & 2], mx[cg | 1]), ivq = m > 0.f ? 127.f / m : 0.f;
        xq[h * 128 + j] = (signed char)__float2int_rn(y * ivq);
        if ((j & 63) == 0) xs[h * 2 + j / 64] = m / 127.f;
    }
}

// ---- prefill GEMM: Y[t][r] = W[r] . X[t], int8 weights and int8 activations (scale per 64) ----
// A block takes 64 rows x 32 tokens. Per 64-column group it stages the weight tile and the
// activation tile in shared memory (rows padded to 80 bytes: no bank conflicts on 16-byte
// reads) and each thread accumulates 2 rows x 4 tokens with dp4a; the weights are read
// once per 32 tokens instead of once per 8.
#define MM_TR 64
#define MM_TN 32
#define MM_S 80

__device__ __forceinline__ int dp4a4(int4 a, int4 b, int acc) {
    acc = __dp4a(a.x, b.x, acc);
    acc = __dp4a(a.y, b.y, acc);
    acc = __dp4a(a.z, b.z, acc);
    return __dp4a(a.w, b.w, acc);
}

extern "C" __global__ void __launch_bounds__(256) mm_q8q8(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                          unsigned rows, unsigned cols, unsigned n) {
    __shared__ __align__(16) signed char sW[MM_TR * MM_S];
    __shared__ __align__(16) signed char sX[MM_TN * MM_S];
    __shared__ float sws[MM_TR], sxs[MM_TN];
    unsigned tid = threadIdx.x;
    unsigned r0 = blockIdx.x * MM_TR, t0 = blockIdx.y * MM_TN;
    size_t rb = q8RowBytes(cols);
    unsigned ng = cols / 64;
    unsigned tr = tid & 31, tt = tid >> 5; // rows tr, tr+32; tokens tt, tt+8, tt+16, tt+24
    float acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
        for (int k = 0; k < 4; k++) acc[r][k] = 0.f;
    for (unsigned g = 0; g < ng; g++) {
        {
            unsigned r = tid >> 2, c = tid & 3;
            int4 v = make_int4(0, 0, 0, 0);
            if (r0 + r < rows) v = *(const int4 *)AL(w + (size_t)(r0 + r) * rb + g * 64 + c * 16, 16);
            *(int4 *)AL(sW + r * MM_S + c * 16, 16) = v;
        }
        if (tid < 128) {
            unsigned t = tid >> 2, c = tid & 3;
            int4 v = make_int4(0, 0, 0, 0);
            if (t0 + t < n) v = *(const int4 *)AL(xq + (size_t)(t0 + t) * cols + g * 64 + c * 16, 16);
            *(int4 *)AL(sX + t * MM_S + c * 16, 16) = v;
        } else if (tid < 192) {
            unsigned r = tid - 128;
            sws[r] = r0 + r < rows ? __half2float(((const __half *)(w + (size_t)(r0 + r) * rb + cols))[g]) : 0.f;
        } else if (tid < 224) {
            unsigned t = tid - 192;
            sxs[t] = t0 + t < n ? xs[(size_t)(t0 + t) * ng + g] : 0.f;
        }
        __syncthreads();
        int ai[2][4];
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
            for (int k = 0; k < 4; k++) ai[r][k] = 0;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int4 w0 = *(const int4 *)AL(sW + tr * MM_S + c * 16, 16);
            int4 w1 = *(const int4 *)AL(sW + (tr + 32) * MM_S + c * 16, 16);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int4 xv = *(const int4 *)AL(sX + (tt + 8 * k) * MM_S + c * 16, 16);
                ai[0][k] = dp4a4(w0, xv, ai[0][k]);
                ai[1][k] = dp4a4(w1, xv, ai[1][k]);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
            for (int k = 0; k < 4; k++) acc[r][k] += (float)ai[r][k] * sws[tr + 32 * r] * sxs[tt + 8 * k];
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned row = r0 + tr + 32 * r, t = t0 + tt + 8 * k;
            if (row < rows && t < n) y[(size_t)t * rows + row] = acc[r][k];
        }
}

// Fused prefill hyper-connection up GEMM + sigmoid mix + optional int8 quant (dp4a, HIP and non-sm80):
// 64 rows x 32 tokens across all 4 streams (hc = 4, cols = 256).
extern "C" __global__ void __launch_bounds__(256) mm_hc_up_mix(const unsigned char *w, const float *rank, const float *normed,
                                                               float *out, signed char *xq, float *xs, unsigned H, unsigned n, float inv_hc) {
    __shared__ __align__(16) union {
        struct {
            signed char sX[4][MM_TN * MM_S];
            signed char sW[MM_TR * MM_S];
            float sws[MM_TR];
            float sxs[4][MM_TN];
        } p1;
        float sOut[MM_TN][65];
    } sm;
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned nj = H / 64, pid = blockIdx.x;
    unsigned j0 = (pid % nj) * 64, t0 = (pid / nj) * MM_TN;
    for (unsigned idx = wp; idx < 4 * MM_TN; idx += 8) {
        unsigned lt = idx >> 2, g = idx & 3, t = t0 + lt;
        if (t < n) {
            const float *rp = rank + (size_t)t * 256 + g * 64;
            float a = siluf(rp[lane] * inv_hc), b = siluf(rp[32 + lane] * inv_hc);
            float m = fmaxf(fabsf(a), fabsf(b));
            for (int sh = 16; sh > 0; sh >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, sh));
            float iv = m > 0.f ? 127.f / m : 0.f;
            sm.p1.sX[g][lt * MM_S + lane] = (signed char)__float2int_rn(a * iv);
            sm.p1.sX[g][lt * MM_S + 32 + lane] = (signed char)__float2int_rn(b * iv);
            if (lane == 0) sm.p1.sxs[g][lt] = m / 127.f;
        } else {
            sm.p1.sX[g][lt * MM_S + lane] = 0;
            sm.p1.sX[g][lt * MM_S + 32 + lane] = 0;
            if (lane == 0) sm.p1.sxs[g][lt] = 0.f;
        }
    }
    __syncthreads();
    size_t rb = q8RowBytes(256);
    unsigned tr = tid & 31, tt = tid >> 5;
    float mix[2][4];
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
        for (int k = 0; k < 4; k++) mix[r][k] = 0.f;
    for (unsigned st = 0; st < 4; st++) {
        unsigned rbase = st * H + j0;
        float gacc[2][4];
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
            for (int k = 0; k < 4; k++) gacc[r][k] = 0.f;
        for (unsigned g = 0; g < 4; g++) {
            unsigned r = tid >> 2, c = tid & 3;
            *(int4 *)AL(sm.p1.sW + r * MM_S + c * 16, 16) = *(const int4 *)AL(w + (size_t)(rbase + r) * rb + g * 64 + c * 16, 16);
            if (tid < 64) sm.p1.sws[tid] = __half2float(((const __half *)(w + (size_t)(rbase + tid) * rb + 256))[g]);
            __syncthreads();
            int ai[2][4] = {};
#pragma unroll
            for (int c4 = 0; c4 < 4; c4++) {
                int4 w0 = *(const int4 *)AL(sm.p1.sW + tr * MM_S + c4 * 16, 16);
                int4 w1 = *(const int4 *)AL(sm.p1.sW + (tr + 32) * MM_S + c4 * 16, 16);
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    int4 xv = *(const int4 *)AL(sm.p1.sX[g] + (tt + 8 * k) * MM_S + c4 * 16, 16);
                    ai[0][k] = dp4a4(w0, xv, ai[0][k]);
                    ai[1][k] = dp4a4(w1, xv, ai[1][k]);
                }
            }
#pragma unroll
            for (int r2 = 0; r2 < 2; r2++)
#pragma unroll
                for (int k = 0; k < 4; k++) gacc[r2][k] += (float)ai[r2][k] * sm.p1.sws[tr + 32 * r2] * sm.p1.sxs[g][tt + 8 * k];
            __syncthreads();
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned t = t0 + tt + 8 * k;
            if (t < n) {
                const float *np = normed + ((size_t)t * 4 + st) * H + j0;
                mix[0][k] += sigm(gacc[0][k]) * np[tr];
                mix[1][k] += sigm(gacc[1][k]) * np[tr + 32];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; k++) {
        unsigned lt = tt + 8 * k;
        sm.sOut[lt][tr] = mix[0][k] * 0.25f;
        sm.sOut[lt][tr + 32] = mix[1][k] * 0.25f;
    }
    __syncthreads();
    unsigned sub = lane & 15, hlt = lane >> 4, c4 = sub * 4;
#pragma unroll
    for (unsigned dt = 0; dt < MM_TN; dt += 16) {
        unsigned lt = dt + wp * 2 + hlt, t = t0 + lt;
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

// mm_q8q8 on the tensor cores (int8 mma m8n8k16, sm_75+): a block takes 64 rows x 64
// tokens, 4 warps of 32 x 32. Per 64-column group the tiles go to shared memory (the next
// group's are loaded into registers meanwhile), ldmatrix hands each warp its fragments and
// the int32 sums take the scales as mm_q8q8 does (same products, same order: same floats).
// Not in the sm_61 build (matvec_sm61.ptx).
#if !defined(ZINC_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750)
__device__ __forceinline__ void ldsm4(unsigned &a, unsigned &b, unsigned &c, unsigned &d, const void *p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(s));
}

__device__ __forceinline__ void mma8816(int *d, unsigned a, unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a), "r"(b));
}

extern "C" __global__ void __launch_bounds__(128) mm_q8q8_tc(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                             unsigned rows, unsigned cols, unsigned n) {
    __shared__ __align__(16) signed char sW[2][64 * MM_S];
    __shared__ __align__(16) signed char sX[2][64 * MM_S];
    __shared__ float sws[2][64], sxs[2][64];
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned r0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    unsigned wr = (wp & 1) * 32, wt = (wp >> 1) * 32; // this warp's rows and tokens in the tile
    size_t rb = q8RowBytes(cols);
    unsigned ng = cols / 64;
    // loads: rows/tokens tid/4 and 32 + tid/4, 16 bytes at (tid & 3) * 16; scale tid & 63
    unsigned lr = tid >> 2, lc = (tid & 3) * 16;
    int4 vw[2], vx[2];
    float vs;
    auto fetch = [&](unsigned g) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            unsigned r = r0 + lr + 32 * i, t = t0 + lr + 32 * i;
            vw[i] = r < rows ? *(const int4 *)(w + (size_t)r * rb + g * 64 + lc) : make_int4(0, 0, 0, 0);
            vx[i] = t < n ? *(const int4 *)(xq + (size_t)t * cols + g * 64 + lc) : make_int4(0, 0, 0, 0);
        }
        unsigned k = tid & 63;
        if (tid < 64) vs = r0 + k < rows ? __half2float(((const __half *)(w + (size_t)(r0 + k) * rb + cols))[g]) : 0.f;
        else vs = t0 + k < n ? xs[(size_t)(t0 + k) * ng + g] : 0.f;
    };
    auto stash = [&](int b) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            *(int4 *)(sW[b] + (lr + 32 * i) * MM_S + lc) = vw[i];
            *(int4 *)(sX[b] + (lr + 32 * i) * MM_S + lc) = vx[i];
        }
        if (tid < 64) sws[b][tid] = vs;
        else sxs[b][tid - 64] = vs;
    };
    float acc[4][4][2];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j][0] = acc[i][j][1] = 0.f;
    fetch(0);
    stash(0);
    __syncthreads();
    // ldmatrix: lane l gives row l % 8 of matrix l / 8 (16 bytes at k = 16 * (l / 8))
    unsigned lo = (lane & 7) * MM_S + (lane >> 3) * 16;
    for (unsigned g = 0; g < ng; g++) {
        int b = g & 1;
        if (g + 1 < ng) fetch(g + 1);
        unsigned fa[4][4], fb[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            ldsm4(fa[i][0], fa[i][1], fa[i][2], fa[i][3], sW[b] + (wr + 8 * i) * MM_S + lo);
            ldsm4(fb[i][0], fb[i][1], fb[i][2], fb[i][3], sX[b] + (wt + 8 * i) * MM_S + lo);
        }
        int ci[4][4][2];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                ci[i][j][0] = ci[i][j][1] = 0;
#pragma unroll
                for (int k = 0; k < 4; k++) mma8816(ci[i][j], fa[i][k], fb[j][k]);
            }
        // C fragment: row lane / 4, tokens 2 (lane % 4) and +1
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float s = sws[b][wr + 8 * i + (lane >> 2)];
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int e = 0; e < 2; e++) acc[i][j][e] += (float)ci[i][j][e] * s * sxs[b][wt + 8 * j + 2 * (lane & 3) + e];
        }
        if (g + 1 < ng) stash(b ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                unsigned row = r0 + wr + 8 * i + (lane >> 2), t = t0 + wt + 8 * j + 2 * (lane & 3) + e;
                if (row < rows && t < n) y[(size_t)t * rows + row] = acc[i][j][e];
            }
}

#elif defined(ZHIP_WMMA)
// mm_q8q8 on AMD RDNA3/4 matrix cores (v_wmma_i32_16x16x16_iu8, wave32): 64 rows x 64
// tokens, 4 waves of 32 x 32. A = X (tokens), B^T = W (weight rows) so col = lane & 15
// is weight row (coalesced stores, one sws per lane) and row is token.
extern "C" __global__ void __launch_bounds__(128) mm_q8q8_tc(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                             unsigned rows, unsigned cols, unsigned n) {
    __shared__ __align__(16) signed char sW[2][64 * MM_S];
    __shared__ __align__(16) signed char sX[2][64 * MM_S];
    __shared__ float sws[2][64], sxs[2][64];
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned r0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    unsigned wr = (wp & 1) * 32, wt = (wp >> 1) * 32;
    size_t rb = q8RowBytes(cols);
    unsigned ng = cols / 64;
    unsigned lr = tid >> 2, lc = (tid & 3) * 16;
    int4 vw[2], vx[2];
    float vs;
    auto fetch = [&](unsigned g) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            unsigned r = r0 + lr + 32 * i, t = t0 + lr + 32 * i;
            vw[i] = r < rows ? *(const int4 *)(w + (size_t)r * rb + g * 64 + lc) : make_int4(0, 0, 0, 0);
            vx[i] = t < n ? *(const int4 *)(xq + (size_t)t * cols + g * 64 + lc) : make_int4(0, 0, 0, 0);
        }
        unsigned k = tid & 63;
        if (tid < 64) vs = r0 + k < rows ? __half2float(((const __half *)(w + (size_t)(r0 + k) * rb + cols))[g]) : 0.f;
        else vs = t0 + k < n ? xs[(size_t)(t0 + k) * ng + g] : 0.f;
    };
    auto stash = [&](int b) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            *(int4 *)(sW[b] + (lr + 32 * i) * MM_S + lc) = vw[i];
            *(int4 *)(sX[b] + (lr + 32 * i) * MM_S + lc) = vx[i];
        }
        if (tid < 64) sws[b][tid] = vs;
        else sxs[b][tid - 64] = vs;
    };
    float acc[2][2][8];
#pragma unroll
    for (int it = 0; it < 2; it++)
#pragma unroll
        for (int ir = 0; ir < 2; ir++)
#pragma unroll
            for (int e = 0; e < 8; e++) acc[it][ir][e] = 0.f;
    fetch(0);
    stash(0);
    __syncthreads();
    for (unsigned g = 0; g < ng; g++) {
        int b = g & 1;
        if (g + 1 < ng) fetch(g + 1);
        zhip_i32x8 ci[2][2];
#pragma unroll
        for (int it = 0; it < 2; it++)
#pragma unroll
            for (int ir = 0; ir < 2; ir++) ci[it][ir] = (zhip_i32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            zhip_wmma_frag fa[2], fb[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                fa[i] = zhip_wmma_load(sX[b] + (wt + 16 * i) * MM_S, MM_S, lane, k * 16);
                fb[i] = zhip_wmma_load(sW[b] + (wr + 16 * i) * MM_S, MM_S, lane, k * 16);
            }
#pragma unroll
            for (int it = 0; it < 2; it++)
#pragma unroll
                for (int ir = 0; ir < 2; ir++) ci[it][ir] = zhip_wmma_s8(fa[it], fb[ir], ci[it][ir]);
        }
#pragma unroll
        for (int ir = 0; ir < 2; ir++) {
            float sw = sws[b][wr + 16 * ir + (lane & 15)];
#pragma unroll
            for (int it = 0; it < 2; it++)
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    acc[it][ir][e] += (float)ci[it][ir][e] * sw * sxs[b][wt + 16 * it + ZHIP_WMMA_ROW(e, lane)];
                }
        }
        if (g + 1 < ng) stash(b ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int it = 0; it < 2; it++)
#pragma unroll
        for (int ir = 0; ir < 2; ir++) {
            unsigned row = r0 + wr + 16 * ir + (lane & 15);
            if (row >= rows) continue;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                unsigned t = t0 + wt + 16 * it + ZHIP_WMMA_ROW(e, lane);
                if (t < n) y[(size_t)t * rows + row] = acc[it][ir][e];
            }
        }
}
#endif

// End of a decode MoE block in one launch (k_add_scaled_sig then k_inject_raw):
// streams[s][j] += 2 sigmoid(raw[s] / hc) * (y[j] + sigmoid(scale) * shy[j])
extern "C" __global__ void k_moe_out(float *streams, const float *y, const float *shy, const float *scale, const float *raw, unsigned H, unsigned hc) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * hc) return;
    unsigned j = i % H;
    streams[i] += 2.f * sigm(raw[i / H] / hc) * (y[j] + sigm(scale[0]) * shy[j]);
}

// ===== Decode attention core on the GPU (src/engine/attn_dev.zig) =====
// Norms, rope and the indexer use _rn ops in the CPU's order, so the index keys, scores
// and selected groups match attn.zig bit for bit. meta: [0] n_tok (u32), [4..] cos, sin
// (this token), cos2, sin2 (the open group's first token), rot/2 floats each.

__device__ __forceinline__ unsigned short ad_bf16(float f) {
    unsigned b = __float_as_uint(f);
    return (unsigned short)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float ad_f32(unsigned short b) { return __uint_as_float((unsigned)b << 16); }

// y = rmsNorm(x, w), then y[0..rot) rotated (math.rmsNorm, math.rotate); y in shared memory.
__device__ void ad_norm_rope(const float *x, const float *w, float *y, unsigned n, unsigned rot, float eps,
                             const float *cs, const float *sn) {
    __shared__ float inv;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        float ss = 0.f;
        for (unsigned i = 0; i < n; i++) ss = __fadd_rn(ss, __fmul_rn(y[i], y[i]));
        inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) y[i] = __fmul_rn(__fmul_rn(y[i], inv), w[i]);
    __syncthreads();
    unsigned half = rot / 2;
    for (unsigned i = threadIdx.x; i < half; i += blockDim.x) {
        float a = y[i], b = y[i + half];
        y[i] = __fsub_rn(__fmul_rn(a, cs[i]), __fmul_rn(b, sn[i]));
        y[i + half] = __fadd_rn(__fmul_rn(b, cs[i]), __fmul_rn(a, sn[i]));
    }
    __syncthreads();
}

// NVFP4 K/V and FP8 index keys (src/kv/nvfp4.zig, fp8.zig), encoded to the bit: rintf and
// the _rn ops round as the CPU does. An NVFP4 head row: hd/2 code bytes, hd/16 E4M3 block
// scales, the f32 row scale g. An FP8 key: D E4M3 bytes, the f32 scale.
__device__ unsigned ad_e4m3(float x) {
    if (isnan(x)) return 0x7F;
    unsigned s = signbit(x) ? 0x80 : 0;
    float a = fabsf(x);
    if (a >= 448.f) return s | 0x7E;
    if (a < 0x1p-6f) return s | (unsigned)rintf(a * 512.f);
    int e = (int)(__float_as_uint(a) >> 23) - 127;
    return s | (unsigned)((e + 6) * 8 + (int)rintf(a * __uint_as_float((unsigned)(130 - e) << 23)));
}

__device__ __forceinline__ float ad_e4m3f(unsigned b) {
    unsigned e = (b >> 3) & 15u, m = b & 7u;
    unsigned u = e == 0u ? __float_as_uint((float)m * 0x1p-9f)
               : (e == 15u && m == 7u) ? 0x7fc00000u
               : (((e + 120u) << 23) | (m << 20));
    return __uint_as_float(u | ((b & 0x80u) << 24));
}

__device__ __forceinline__ unsigned ad_e2m1(float x) {
    if (isnan(x)) return 0;
    float a = fabsf(x);
    unsigned m = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.f ? 6 : 7;
    return (signbit(x) ? 8 : 0) | m;
}

// E2M1 to f32 by its bits: exponent e (bias 1), mantissa bit, sign.
__device__ __forceinline__ float ad_e2m1f(unsigned c) {
    unsigned e = (c >> 1) & 3, mb = c & 1;
    unsigned b = e ? (e + 126) << 23 | mb << 22 : mb * (126u << 23);
    return __uint_as_float(b | (c & 8) << 28);
}

__device__ __forceinline__ void ad_put32(unsigned char *p, float f) {
    unsigned u = __float_as_uint(f);
    for (int k = 0; k < 4; k++) p[k] = (unsigned char)(u >> 8 * k);
}

// nvfp4.encodeRow of x[0..n) into out, a thread a 16-value block. The whole block calls it.
__device__ __noinline__ void ad_nv4_row(const float *x, unsigned n, unsigned char *out) {
    __shared__ float sg;
    if (threadIdx.x == 0) {
        float m = 0.f;
        for (unsigned i = 0; i < n; i++)
            if (isfinite(x[i])) m = fmaxf(m, fabsf(x[i]));
        sg = __fdiv_rn(m, 2688.f);
        ad_put32(out + n / 2 + n / 16, sg);
    }
    __syncthreads();
    float g = sg;
    for (unsigned b = threadIdx.x; b < n / 16; b += blockDim.x) {
        const float *xs = x + b * 16;
        float bm = 0.f;
        for (unsigned i = 0; i < 16; i++)
            if (!isnan(xs[i])) bm = fmaxf(bm, fabsf(xs[i]));
        unsigned sb = g > 0.f ? ad_e4m3(__fdiv_rn(bm, __fmul_rn(6.f, g))) : 0;
        float ds = __fmul_rn(ad_e4m3f(sb), g);
        for (unsigned j = 0; j < 8; j++) {
            unsigned lo = ds > 0.f ? ad_e2m1(__fdiv_rn(xs[2 * j], ds)) : 0;
            unsigned hi = ds > 0.f ? ad_e2m1(__fdiv_rn(xs[2 * j + 1], ds)) : 0;
            out[b * 8 + j] = (unsigned char)(lo | hi << 4);
        }
        out[n / 2 + b] = (unsigned char)sb;
    }
    __syncthreads();
}

// int8kv.encodeRow of x[0..n) into out (src/kv/int8kv.zig): codes, then one f32 scale
// per 32 values. The whole block calls it.
__device__ __noinline__ void ad_i8_row(const float *x, unsigned n, unsigned char *out) {
    __shared__ float ss[8]; // n/32 groups, n <= 256
    if (threadIdx.x == 0) {
        for (unsigned g = 0; g < n / 32; g++) {
            float m = 0.f;
            for (unsigned i = 0; i < 32; i++)
                if (isfinite(x[g * 32 + i])) m = fmaxf(m, fabsf(x[g * 32 + i]));
            ss[g] = __fdiv_rn(m, 127.f);
            unsigned u = __float_as_uint(ss[g]);
            for (int k = 0; k < 4; k++) out[n + g * 4 + k] = (unsigned char)(u >> 8 * k);
        }
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        float s = ss[i / 32];
        int c = 0;
        if (!isnan(x[i]) && s > 0.f) {
            float q = rintf(__fdiv_rn(x[i], s));
            c = (int)fminf(fmaxf(q, -127.f), 127.f);
        }
        out[i] = (unsigned char)(c & 0xff);
    }
    __syncthreads();
}

// fp8.encodeRow of x[0..n) into out (n codes, the scale amax/448). The whole block calls it.
__device__ __noinline__ void ad_fp8_row(const float *x, unsigned n, unsigned char *out) {
    __shared__ float ss;
    if (threadIdx.x == 0) {
        float m = 0.f;
        for (unsigned i = 0; i < n; i++)
            if (isfinite(x[i])) m = fmaxf(m, fabsf(x[i]));
        ss = __fdiv_rn(m, 448.f);
        ad_put32(out + n, ss);
    }
    __syncthreads();
    float s = ss;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) out[i] = (unsigned char)(s > 0.f ? ad_e4m3(__fdiv_rn(x[i], s)) : 0);
    __syncthreads();
}

// One block a head: q heads, k heads (K and V rows into the cache), index queries, then the
// open group (closed into a key when full). proj is [qg 2q_dim | k | v | iq ih*D | ik D];
// norms [q hd | k hd | iq D | ik D]; stage gets [K row | V row | group | tail] for the host.
// NV4: K and V rows in NVFP4 (rb bytes a head); I8: int8 rows (rb bytes a head);
// F8: the mirror's group keys in FP8.
template <bool NV4, bool F8, bool I8 = false>
__device__ void ad_prep(float *proj, float *q, void *K, void *V, void *groups, float *tail, unsigned *stage,
    const unsigned *meta, const float *norms, unsigned nh, unsigned nkv, unsigned hd, unsigned rot, unsigned ih,
    unsigned D, unsigned gsz, float eps, unsigned rb) {
    __shared__ float y[1024];
    unsigned b = blockIdx.x, n_tok = meta[0], pos = n_tok - 1, r2 = rot / 2;
    const float *cs = (const float *)meta + 4, *sn = cs + r2;
    unsigned qd = nh * hd, kvd = nkv * hd;
    float *kp = proj + 2 * qd, *vp = kp + kvd, *iq = vp + kvd;
    if (b < nh) {
        ad_norm_rope(proj + b * 2 * hd, norms, y, hd, rot, eps, cs, sn);
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) q[b * hd + i] = y[i];
    } else if (b < nh + nkv) {
        unsigned h = b - nh;
        ad_norm_rope(kp + h * hd, norms + hd, y, hd, rot, eps, cs, sn);
        if (NV4 || I8) {
            size_t ro = ((size_t)pos * nkv + h) * rb;
            unsigned char *kd = (unsigned char *)K + ro, *vd = (unsigned char *)V + ro;
            if (NV4) {
                ad_nv4_row(y, hd, kd);
                ad_nv4_row(vp + h * hd, hd, vd);
            } else {
                ad_i8_row(y, hd, kd);
                ad_i8_row(vp + h * hd, hd, vd);
            }
            unsigned char *ks = (unsigned char *)stage + h * rb, *vs = ks + nkv * rb;
            for (unsigned i = threadIdx.x; i < rb; i += blockDim.x) {
                ks[i] = kd[i];
                vs[i] = vd[i];
            }
        } else {
            unsigned short *ks = (unsigned short *)stage, *vs = ks + kvd, *Kb = (unsigned short *)K, *Vb = (unsigned short *)V;
            for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
                unsigned short kb = ad_bf16(y[i]), vb = ad_bf16(vp[h * hd + i]);
                Kb[(size_t)pos * kvd + h * hd + i] = kb;
                Vb[(size_t)pos * kvd + h * hd + i] = vb;
                ks[h * hd + i] = kb;
                vs[h * hd + i] = vb;
            }
        }
    } else if (b < nh + nkv + ih) {
        float *x = iq + (b - nh - nkv) * D;
        ad_norm_rope(x, norms + 2 * hd, y, D, rot, eps, cs, sn);
        for (unsigned i = threadIdx.x; i < D; i += blockDim.x) x[i] = y[i];
    } else {
        const float *ik = iq + ih * D;
        float *sg = (float *)stage + kvd, *st = sg + D;
        for (unsigned i = threadIdx.x; i < D; i += blockDim.x) tail[i] = __fadd_rn(tail[i], ik[i]);
        __syncthreads();
        if (n_tok % gsz == 0) {
            float inv_g = __fdiv_rn(1.f, (float)gsz);
            for (unsigned i = threadIdx.x; i < D; i += blockDim.x) tail[i] = __fmul_rn(tail[i], inv_g);
            __syncthreads();
            ad_norm_rope(tail, norms + 2 * hd + D, y, D, rot, eps, cs + 2 * r2, sn + 2 * r2);
            if (F8) ad_fp8_row(y, D, (unsigned char *)groups + (size_t)(n_tok / gsz - 1) * (D + 4));
            for (unsigned i = threadIdx.x; i < D; i += blockDim.x) {
                if (!F8) ((float *)groups)[(size_t)(n_tok / gsz - 1) * D + i] = y[i];
                sg[i] = y[i];
                tail[i] = 0.f;
            }
            __syncthreads();
        }
        for (unsigned i = threadIdx.x; i < D; i += blockDim.x) st[i] = tail[i];
    }
}

extern "C" __global__ void __launch_bounds__(256) k_attn_prep(float *proj, float *q, unsigned short *K, unsigned short *V,
    float *groups, float *tail, unsigned *stage, const unsigned *meta, const float *norms, unsigned nh, unsigned nkv,
    unsigned hd, unsigned rot, unsigned ih, unsigned D, unsigned gsz, float eps) {
    ad_prep<false, false>(proj, q, K, V, groups, tail, stage, meta, norms, nh, nkv, hd, rot, ih, D, gsz, eps, 0);
}

// Indexer score of each closed group (indexer.scoreGroups' sums); nothing under budget.
// A block takes 64 groups, a thread one (group, head); the keys staged in shared memory
// (rows padded to D+1 floats against bank conflicts). Dynamic shared: 64(D+1) + ih(D+64).
// F8: FP8 keys of D+4 bytes, dequantized as fp8.decodeRow does.
template <bool F8>
__device__ void ad_score(const void *groups, const float *iq, const unsigned *meta, float *scores, unsigned ih,
    unsigned D, unsigned gsz, unsigned kb, float inv_sqrt_d) {
    extern __shared__ float ad_sh[];
    float *sk = ad_sh, *sq = sk + 64 * (D + 1), *sd = sq + ih * D;
    unsigned ng = meta[0] / gsz, g0 = blockIdx.x * 64;
    if (ng <= kb || g0 >= ng) return;
    unsigned rows = min(64u, ng - g0);
    for (unsigned j = threadIdx.x; j < ih * D; j += blockDim.x) sq[j] = iq[j];
    if (F8) {
        if ((D & 3u) == 0u) {
            unsigned d4 = D >> 2;
            for (unsigned j = threadIdx.x; j < rows * d4; j += blockDim.x) {
                unsigned g = j / d4, c = (j % d4) << 2;
                const unsigned char *r = (const unsigned char *)groups + (size_t)(g0 + g) * (D + 4);
                unsigned w = *(const unsigned *)(r + c);
                float sc = *(const float *)(r + D);
                float *dst = sk + g * (D + 1) + c;
                dst[0] = __fmul_rn(ad_e4m3f(w & 255u), sc);
                dst[1] = __fmul_rn(ad_e4m3f((w >> 8) & 255u), sc);
                dst[2] = __fmul_rn(ad_e4m3f((w >> 16) & 255u), sc);
                dst[3] = __fmul_rn(ad_e4m3f((w >> 24) & 255u), sc);
            }
        } else {
            for (unsigned j = threadIdx.x; j < rows * D; j += blockDim.x) {
                const unsigned char *r = (const unsigned char *)groups + (size_t)(g0 + j / D) * (D + 4);
                sk[j / D * (D + 1) + j % D] = __fmul_rn(ad_e4m3f(r[j % D]), *(const float *)(r + D));
            }
        }
    } else {
        for (unsigned j = threadIdx.x; j < rows * D; j += blockDim.x)
            sk[j / D * (D + 1) + j % D] = ((const float *)groups)[(size_t)g0 * D + j];
    }
    __syncthreads();
    unsigned gl = threadIdx.x & 63, h = threadIdx.x >> 6;
    if (gl < rows) {
        const float *q = sq + h * D, *k = sk + gl * (D + 1);
        float d = 0.f;
        for (unsigned i = 0; i < D; i++) d = __fadd_rn(d, __fmul_rn(q[i], k[i]));
        sd[h * 64 + gl] = fmaxf(d, 0.f);
    }
    __syncthreads();
    if (threadIdx.x < rows) {
        float sum = 0.f;
        for (unsigned k = 0; k < ih; k++) sum = __fadd_rn(sum, sd[k * 64 + threadIdx.x]);
        scores[g0 + threadIdx.x] = __fmul_rn(sum, inv_sqrt_d);
    }
}

extern "C" __global__ void k_attn_score(const float *groups, const float *iq, const unsigned *meta,
    float *scores, unsigned ih, unsigned D, unsigned gsz, unsigned kb, float inv_sqrt_d) {
    ad_score<false>(groups, iq, meta, scores, ih, D, gsz, kb, inv_sqrt_d);
}

// Bits that order as the floats do (+0 and -0 as one).
__device__ __forceinline__ unsigned ad_ord(float f) {
    unsigned u = __float_as_uint(f == 0.f ? 0.f : f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive count of flag over the block's threads before this one; *total the whole count.
__device__ unsigned ad_scan(bool flag, unsigned *ws, unsigned *total) {
    unsigned lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned m = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) ws[w] = __popc(m);
    __syncthreads();
    if (w == 0) {
        unsigned v = lane < (blockDim.x >> 5) ? ws[lane] : 0, x = v;
        for (unsigned o = 1; o < 32; o <<= 1) {
            unsigned t = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += t;
        }
        ws[lane] = x - v;
        if (lane == 31) ws[32] = x;
    }
    __syncthreads();
    unsigned r = ws[w] + __popc(m & ((1u << lane) - 1));
    *total = ws[32];
    __syncthreads();
    return r;
}

// The top kb of n scores, ties to the lower position, ascending (math.selectTopK); every
// position when n <= kb. The whole block: radix select of the kb-th score, an ordered pass.
__device__ void ad_topk(const float *scores, unsigned n, unsigned *sel, unsigned kb) {
    __shared__ unsigned hist[256], ws[33], s_need, s_pre;
    unsigned tid = threadIdx.x;
    if (n <= kb) {
        for (unsigned i = tid; i < n; i += blockDim.x) sel[i] = i;
        return;
    }
    unsigned pre = 0, mask = 0, need = kb;
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (unsigned i = tid; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (unsigned i = tid; i < n; i += blockDim.x) {
            unsigned k = ad_ord(scores[i]);
            if ((k & mask) == pre) atomicAdd(&hist[(k >> sh) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned cum = 0, d = 255;
            for (; d > 0; d--) {
                if (cum + hist[d] >= need) break;
                cum += hist[d];
            }
            s_need = need - cum;
            s_pre = pre | (d << sh);
        }
        __syncthreads();
        need = s_need;
        pre = s_pre;
        mask |= 255u << sh;
        __syncthreads();
    }
    unsigned out = 0, eq_seen = 0;
    for (unsigned base = 0; base < n; base += blockDim.x) {
        unsigned i = base + tid, k = i < n ? ad_ord(scores[i]) : 0, eq_tot, tk_tot;
        bool gt = i < n && k > pre, eq = i < n && k == pre;
        unsigned er = ad_scan(eq, ws, &eq_tot);
        bool take = gt || (eq && eq_seen + er < need);
        unsigned tr = ad_scan(take, ws, &tk_tot);
        if (take) sel[out + tr] = i;
        out += tk_tot;
        eq_seen += eq_tot;
    }
}

extern "C" __global__ void __launch_bounds__(1024) k_attn_topk(const float *scores, const unsigned *meta, unsigned *sel,
    unsigned gsz, unsigned kb) {
    ad_topk(scores, meta[0] / gsz, sel, kb);
}

// Two levels for long contexts: block b keeps the top kb of scores [b TK_CH, +TK_CH) as
// (score, index) in index order (the last block padded with -inf), then one block picks
// the top kb of those. The order (score down, index up) is total, so the same set.
#define TK_CH 8192u
__device__ void ad_topl(const float *scores, unsigned n, float *cs, unsigned *ci, unsigned kb) {
    unsigned b = blockIdx.x, lo = b * TK_CH;
    if (n <= kb || lo >= n) return;
    unsigned m = min(TK_CH, n - lo);
    float *os = cs + (size_t)b * kb;
    unsigned *oi = ci + (size_t)b * kb;
    if (m > kb) ad_topk(scores + lo, m, oi, kb);
    __syncthreads();
    for (unsigned i = threadIdx.x; i < kb; i += blockDim.x) {
        unsigned p = m > kb ? oi[i] : i;
        bool ok = p < m;
        os[i] = ok ? scores[lo + p] : -INFINITY;
        oi[i] = ok ? lo + p : 0xffffffffu;
    }
}

__device__ void ad_topf(const float *cs, const unsigned *ci, unsigned n, unsigned *sel, unsigned kb) {
    if (n <= kb) {
        for (unsigned i = threadIdx.x; i < n; i += blockDim.x) sel[i] = i;
        return;
    }
    ad_topk(cs, (n + TK_CH - 1) / TK_CH * kb, sel, kb);
    __syncthreads();
    for (unsigned i = threadIdx.x; i < kb; i += blockDim.x) sel[i] = ci[sel[i]];
}

extern "C" __global__ void __launch_bounds__(1024) k_attn_topl(const float *scores, const unsigned *meta, float *cs,
    unsigned *ci, unsigned gsz, unsigned kb) {
    ad_topl(scores, meta[0] / gsz, cs, ci, kb);
}

extern "C" __global__ void __launch_bounds__(1024) k_attn_topf(const float *cs, const unsigned *ci, const unsigned *meta,
    unsigned *sel, unsigned gsz, unsigned kb) {
    ad_topf(cs, ci, meta[0] / gsz, sel, kb);
}

// ad_score's sums, 256 groups a block of 128 threads: a thread takes 2 groups x up to 4
// heads (8 independent chains), the keys through shared memory 16 dims at a time (small
// enough for 4 blocks an SM). D % 4 == 0, D <= 512.
#define S2_C 16
template <bool F8>
__device__ void ad_score2(const void *groups, const float *iq, unsigned ng, float *scores, unsigned ih, unsigned D, float inv) {
    __shared__ float sk[256][S2_C + 1], sq[4 * 512];
    unsigned g0 = blockIdx.x * 256, tid = threadIdx.x;
    if (g0 >= ng) return;
    for (unsigned j = tid; j < ih * D; j += blockDim.x) sq[j] = iq[j];
    float acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int h = 0; h < 4; h++) acc[i][h] = 0.f;
    for (unsigned d0 = 0; d0 < D; d0 += S2_C) {
        __syncthreads();
        for (unsigned j = tid; j < 256 * (S2_C / 4); j += blockDim.x) { // 4 dims a load
            unsigned r = j / (S2_C / 4), c = j % (S2_C / 4) * 4, g = g0 + r, d = d0 + c;
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (g < ng && d < D) {
                if (F8) {
                    const unsigned char *row = (const unsigned char *)groups + (size_t)g * (D + 4);
                    unsigned w = *(const unsigned *)(row + d);
                    float sc = *(const float *)(row + D);
#pragma unroll
                    for (int e = 0; e < 4; e++) v[e] = __fmul_rn(ad_e4m3f((w >> 8 * e) & 255u), sc);
                } else {
                    float4 x = *(const float4 *)((const float *)groups + (size_t)g * D + d);
                    v[0] = x.x, v[1] = x.y, v[2] = x.z, v[3] = x.w;
                }
            }
#pragma unroll
            for (int e = 0; e < 4; e++) sk[r][c + e] = v[e];
        }
        __syncthreads();
        unsigned dn = min((unsigned)S2_C, D - d0);
        for (unsigned c = 0; c < dn; c++) {
            float k0 = sk[tid][c], k1 = sk[tid + 128][c];
#pragma unroll
            for (unsigned h = 0; h < 4; h++)
                if (h < ih) {
                    float q = sq[h * D + d0 + c];
                    acc[0][h] = __fadd_rn(acc[0][h], __fmul_rn(q, k0));
                    acc[1][h] = __fadd_rn(acc[1][h], __fmul_rn(q, k1));
                }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 2; i++) {
        unsigned g = g0 + tid + 128 * i;
        float sum = 0.f;
#pragma unroll
        for (unsigned h = 0; h < 4; h++)
            if (h < ih) sum = __fadd_rn(sum, fmaxf(acc[i][h], 0.f));
        if (g < ng) scores[g] = __fmul_rn(sum, inv);
    }
}

extern "C" __global__ void __launch_bounds__(128) k_attn_score2(const float *groups, const float *iq, const unsigned *meta,
    float *scores, unsigned ih, unsigned D, unsigned gsz, unsigned kb, float inv) {
    unsigned ng = meta[0] / gsz;
    if (ng > kb) ad_score2<false>(groups, iq, ng, scores, ih, D, inv);
}

extern "C" __global__ void __launch_bounds__(128) k_attn_score2_8(const unsigned char *groups, const float *iq,
    const unsigned *meta, float *scores, unsigned ih, unsigned D, unsigned gsz, unsigned kb, float inv) {
    unsigned ng = meta[0] / gsz;
    if (ng > kb) ad_score2<true>(groups, iq, ng, scores, ih, D, inv);
}

// Online-softmax attention of query head blockIdx.x over visible tokens [y*chunk, +chunk):
// the selected groups' tokens, then the open tail. Writes (max, sum, acc[hd]) to part.
// NV4: rows of NVFP4 (rb bytes a head), dequantized in registers.
// A lane's E values of NVFP4 head row r (code x block scale); returns the row scale g.
__device__ __forceinline__ float ad_nv4_lane(const unsigned char *r, unsigned hd, unsigned lane, unsigned E, bool al, float *f) {
    const unsigned char *sc = r + hd / 2, *gp = sc + hd / 16;
    if (E == 8 && al) { // a lane's 8 values: one u32 of codes, half a block
        unsigned c = *(const unsigned *)(r + lane * 4);
        float s = ad_e4m3f(sc[lane / 2]);
#pragma unroll
        for (unsigned e = 0; e < 8; e++) f[e] = ad_e2m1f(c >> 4 * e) * s;
        return *(const float *)gp;
    }
#pragma unroll
    for (unsigned e = 0; e < 8; e++) {
        unsigned i = lane * E + e;
        f[e] = e < E ? ad_e2m1f(r[i / 2] >> 4 * (i & 1)) * ad_e4m3f(sc[i / 16]) : 0.f;
    }
    return __uint_as_float(gp[0] | gp[1] << 8 | gp[2] << 16 | (unsigned)gp[3] << 24);
}

// A lane's E values of an int8 head row r (hd from the row layout; a group is 32 values,
// so a lane with E = 8 sits in one group): codes, the group's f32 scale folded into g.
__device__ __forceinline__ float ad_i8_lane(const unsigned char *r, unsigned hd, unsigned lane, unsigned E, float *f) {
    unsigned g = (lane * E) / 32;
    const unsigned char *sp = r + hd + g * 4;
    float s = __uint_as_float(sp[0] | sp[1] << 8 | sp[2] << 16 | (unsigned)sp[3] << 24);
#pragma unroll
    for (unsigned e = 0; e < 8; e++) {
        unsigned i = lane * E + e;
        f[e] = e < E ? (float)(signed char)r[i] * s : 0.f;
    }
    return 1.f;
}

template <bool NV4, bool I8 = false>
__device__ ZI void ad_attend(const float *q, const void *K, const void *V, const unsigned *sel, const unsigned *meta,
    float *part, unsigned nh, unsigned nkv, unsigned hd, unsigned gsz, unsigned kb, unsigned chunk, float scale,
    unsigned rb) {
    __shared__ float sm[4], sl[4], sacc[4][256];
    unsigned h = blockIdx.x, s = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned n_tok = meta[0], ng = n_tok / gsz, ns = min(ng, kb), ts = ng * gsz, nsg = ns * gsz;
    unsigned nvis = nsg + n_tok - ts, kvd = nkv * hd, E = hd / 32, kvh = h / (nh / nkv);
    size_t col = (size_t)kvh * hd + lane * E;
    float qr[8], acc[8], m = -INFINITY, l = 0.f;
#pragma unroll
    for (unsigned e = 0; e < 8; e++) {
        qr[e] = e < E ? q[h * hd + lane * E + e] : 0.f;
        acc[e] = 0.f;
    }
    unsigned j1 = min(nvis, (s + 1) * chunk);
    for (unsigned j = s * chunk + w; j < j1; j += 4) {
        unsigned t = j < nsg ? sel[j / gsz] * gsz + j % gsz : ts + j - nsg;
        float kf[8], vf[8], gk = 1.f, gv = 1.f;
        if (NV4) {
            size_t ro = ((size_t)t * nkv + kvh) * rb;
            gk = ad_nv4_lane((const unsigned char *)K + ro, hd, lane, E, rb % 4 == 0, kf);
            gv = ad_nv4_lane((const unsigned char *)V + ro, hd, lane, E, rb % 4 == 0, vf);
        } else if (I8) {
            size_t ro = ((size_t)t * nkv + kvh) * rb;
            gk = ad_i8_lane((const unsigned char *)K + ro, hd, lane, E, kf);
            gv = ad_i8_lane((const unsigned char *)V + ro, hd, lane, E, vf);
        } else if (E == 8) {
            const unsigned short *kr = (const unsigned short *)K + (size_t)t * kvd + col;
            const unsigned short *vr = (const unsigned short *)V + (size_t)t * kvd + col;
            uint4 a = *(const uint4 *)kr, b = *(const uint4 *)vr;
            unsigned ka[4] = {a.x, a.y, a.z, a.w}, va[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int e = 0; e < 4; e++) {
                kf[2 * e] = __uint_as_float(ka[e] << 16);
                kf[2 * e + 1] = __uint_as_float(ka[e] & 0xffff0000u);
                vf[2 * e] = __uint_as_float(va[e] << 16);
                vf[2 * e + 1] = __uint_as_float(va[e] & 0xffff0000u);
            }
        } else {
            const unsigned short *kr = (const unsigned short *)K + (size_t)t * kvd + col;
            const unsigned short *vr = (const unsigned short *)V + (size_t)t * kvd + col;
#pragma unroll
            for (unsigned e = 0; e < 8; e++) {
                kf[e] = e < E ? ad_f32(kr[e]) : 0.f;
                vf[e] = e < E ? ad_f32(vr[e]) : 0.f;
            }
        }
        float d = 0.f;
#pragma unroll
        for (unsigned e = 0; e < 8; e++) d += qr[e] * kf[e];
        for (unsigned o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (NV4 || I8) d *= gk;
        d *= scale;
        float mn = fmaxf(m, d), c = m == -INFINITY ? 0.f : expf(m - mn), p = expf(d - mn);
        l = l * c + p;
        float pv = (NV4 || I8) ? p * gv : p;
#pragma unroll
        for (unsigned e = 0; e < 8; e++) acc[e] = acc[e] * c + pv * vf[e];
        m = mn;
    }
    if (lane == 0) {
        sm[w] = m;
        sl[w] = l;
    }
#pragma unroll
    for (unsigned e = 0; e < 8; e++)
        if (e < E) sacc[w][lane * E + e] = acc[e];
    __syncthreads();
    float M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float *o = part + ((size_t)h * gridDim.y + s) * (hd + 2);
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        float a = 0.f;
        for (unsigned k = 0; k < 4; k++)
            if (sl[k] > 0.f) a += sacc[k][i] * expf(sm[k] - M);
        o[2 + i] = a;
    }
    if (threadIdx.x == 0) {
        float L = 0.f;
        for (unsigned k = 0; k < 4; k++)
            if (sl[k] > 0.f) L += sl[k] * expf(sm[k] - M);
        o[0] = M;
        o[1] = L;
    }
}

extern "C" __global__ void __launch_bounds__(128) k_attn_attend(const float *q, const unsigned short *K, const unsigned short *V,
    const unsigned *sel, const unsigned *meta, float *part, unsigned nh, unsigned nkv, unsigned hd, unsigned gsz,
    unsigned kb, unsigned chunk, float scale) {
    ad_attend<false>(q, K, V, sel, meta, part, nh, nkv, hd, gsz, kb, chunk, scale, 0);
}

// Register-only GQA FlashDecoding: block of 4 warps (128 threads) computes QH query heads
// sharing one KV head (grid.x = nh / QH, grid.y = splits). Zero SMEM/barriers in the token
// loop; K and V are loaded and dequantized once per QH heads (QH=2 for BF16, QH=4 for NVFP4/I8).
template <bool NV4, bool I8, unsigned QH>
__device__ ZI void ad_attend_gqa(const float *q, const void *K, const void *V, const unsigned *sel, const unsigned *meta,
    float *part, unsigned nh, unsigned nkv, unsigned hd, unsigned gsz, unsigned kb, unsigned chunk, float scale,
    unsigned rb) {
    __shared__ float sm[QH][4], sl[QH][4], sacc[4][256];
    unsigned h0 = blockIdx.x * QH, s = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned kvh = h0 / (nh / nkv);
    unsigned n_tok = meta[0], ng = n_tok / gsz, ns = min(ng, kb), ts = ng * gsz, nsg = ns * gsz;
    unsigned nvis = nsg + n_tok - ts, kvd = nkv * hd, E = hd / 32;
    unsigned j0 = s * chunk, j1 = min(nvis, (s + 1) * chunk);
    if (j0 >= j1) {
        if (lane == 0 && w < QH) {
            float *o = part + ((size_t)(h0 + w) * gridDim.y + s) * (hd + 2);
            o[0] = -INFINITY;
            o[1] = 0.f;
        }
        return;
    }
    size_t col = (size_t)kvh * hd + lane * E;
    float qr[QH][8], acc[QH][8], m[QH], l[QH];
#pragma unroll
    for (unsigned qh = 0; qh < QH; qh++) {
        m[qh] = -INFINITY;
        l[qh] = 0.f;
        if (E == 8u) {
            const float *qp = q + (h0 + qh) * 256u + lane * 8u;
            float4 a0 = *(const float4 *)qp, a1 = *(const float4 *)(qp + 4);
            qr[qh][0] = a0.x, qr[qh][1] = a0.y, qr[qh][2] = a0.z, qr[qh][3] = a0.w;
            qr[qh][4] = a1.x, qr[qh][5] = a1.y, qr[qh][6] = a1.z, qr[qh][7] = a1.w;
        } else {
#pragma unroll
            for (unsigned e = 0; e < 8; e++) qr[qh][e] = e < E ? q[(h0 + qh) * hd + lane * E + e] : 0.f;
        }
#pragma unroll
        for (unsigned e = 0; e < 8; e++) acc[qh][e] = 0.f;
    }
    for (unsigned j = j0 + w; j < j1; j += 4u) {
        unsigned t = j < nsg ? sel[j / gsz] * gsz + j % gsz : ts + j - nsg;
        float kv[8], gk = 1.f, gv = 1.f;
        if (NV4) {
            size_t ro = ((size_t)t * nkv + kvh) * rb;
            gk = ad_nv4_lane((const unsigned char *)K + ro, hd, lane, E, rb % 4 == 0, kv);
        } else if (I8) {
            size_t ro = ((size_t)t * nkv + kvh) * rb;
            gk = ad_i8_lane((const unsigned char *)K + ro, hd, lane, E, kv);
        } else if (E == 8u) {
            uint4 a = *(const uint4 *)((const unsigned short *)K + (size_t)t * kvd + col);
            unsigned ka[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
            for (int e = 0; e < 4; e++) {
                kv[2 * e] = __uint_as_float(ka[e] << 16);
                kv[2 * e + 1] = __uint_as_float(ka[e] & 0xffff0000u);
            }
        } else {
            const unsigned short *kr = (const unsigned short *)K + (size_t)t * kvd + col;
#pragma unroll
            for (unsigned e = 0; e < 8; e++) kv[e] = e < E ? ad_f32(kr[e]) : 0.f;
        }
        float c[QH], p[QH];
#pragma unroll
        for (unsigned qh = 0; qh < QH; qh++) {
            float d = 0.f;
#pragma unroll
            for (unsigned e = 0; e < 8; e++) d += qr[qh][e] * kv[e];
            for (unsigned off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
            if (NV4 || I8) d *= gk;
            d *= scale;
            float mn = fmaxf(m[qh], d);
            c[qh] = m[qh] == -INFINITY ? 0.f : expf(m[qh] - mn);
            p[qh] = expf(d - mn);
            l[qh] = l[qh] * c[qh] + p[qh];
            m[qh] = mn;
        }
        if (NV4) {
            size_t ro = ((size_t)t * nkv + kvh) * rb;
            gv = ad_nv4_lane((const unsigned char *)V + ro, hd, lane, E, rb % 4 == 0, kv);
        } else if (I8) {
            size_t ro = ((size_t)t * nkv + kvh) * rb;
            gv = ad_i8_lane((const unsigned char *)V + ro, hd, lane, E, kv);
        } else if (E == 8u) {
            uint4 b = *(const uint4 *)((const unsigned short *)V + (size_t)t * kvd + col);
            unsigned va[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int e = 0; e < 4; e++) {
                kv[2 * e] = __uint_as_float(va[e] << 16);
                kv[2 * e + 1] = __uint_as_float(va[e] & 0xffff0000u);
            }
        } else {
            const unsigned short *vr = (const unsigned short *)V + (size_t)t * kvd + col;
#pragma unroll
            for (unsigned e = 0; e < 8; e++) kv[e] = e < E ? ad_f32(vr[e]) : 0.f;
        }
#pragma unroll
        for (unsigned qh = 0; qh < QH; qh++) {
            float pv = (NV4 || I8) ? p[qh] * gv : p[qh];
            float cq = c[qh];
#pragma unroll
            for (unsigned e = 0; e < 8; e++) acc[qh][e] = acc[qh][e] * cq + pv * kv[e];
        }
    }
    if (lane == 0) {
#pragma unroll
        for (unsigned qh = 0; qh < QH; qh++) {
            sm[qh][w] = m[qh];
            sl[qh][w] = l[qh];
        }
    }
#pragma unroll
    for (unsigned qh = 0; qh < QH; qh++) {
        __syncthreads();
        if (E == 8u) {
            *(float4 *)(sacc[w] + lane * 8u) = make_float4(acc[qh][0], acc[qh][1], acc[qh][2], acc[qh][3]);
            *(float4 *)(sacc[w] + lane * 8u + 4) = make_float4(acc[qh][4], acc[qh][5], acc[qh][6], acc[qh][7]);
        } else {
#pragma unroll
            for (unsigned e = 0; e < 8; e++)
                if (e < E) sacc[w][lane * E + e] = acc[qh][e];
        }
        __syncthreads();
        float M = fmaxf(fmaxf(sm[qh][0], sm[qh][1]), fmaxf(sm[qh][2], sm[qh][3]));
        float *o = part + ((size_t)(h0 + qh) * gridDim.y + s) * (hd + 2);
        for (unsigned i = threadIdx.x; i < hd; i += 128u) {
            float a = 0.f;
#pragma unroll
            for (unsigned k = 0; k < 4; k++)
                if (sl[qh][k] > 0.f) a += sacc[k][i] * expf(sm[qh][k] - M);
            o[2 + i] = a;
        }
        if (threadIdx.x == 0) {
            float L = 0.f;
#pragma unroll
            for (unsigned k = 0; k < 4; k++)
                if (sl[qh][k] > 0.f) L += sl[qh][k] * expf(sm[qh][k] - M);
            o[0] = M;
            o[1] = L;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) k_attn_attend_gqa(const float *q, const unsigned short *K,
    const unsigned short *V, const unsigned *sel, const unsigned *meta, float *part, unsigned nh, unsigned nkv,
    unsigned hd, unsigned gsz, unsigned kb, unsigned chunk, float scale) {
    ad_attend_gqa<false, false, 2>(q, K, V, sel, meta, part, nh, nkv, hd, gsz, kb, chunk, scale, 0);
}

extern "C" __global__ void __launch_bounds__(128) k_attn_attend4_gqa(const float *q, const unsigned char *K,
    const unsigned char *V, const unsigned *sel, const unsigned *meta, float *part, unsigned nh, unsigned nkv,
    unsigned hd, unsigned gsz, unsigned kb, unsigned chunk, float scale, unsigned rb) {
    ad_attend_gqa<true, false, 4>(q, K, V, sel, meta, part, nh, nkv, hd, gsz, kb, chunk, scale, rb);
}

extern "C" __global__ void __launch_bounds__(128) k_attn_attend8_gqa(const float *q, const unsigned char *K,
    const unsigned char *V, const unsigned *sel, const unsigned *meta, float *part, unsigned nh, unsigned nkv,
    unsigned hd, unsigned gsz, unsigned kb, unsigned chunk, float scale, unsigned rb) {
    ad_attend_gqa<false, true, 4>(q, K, V, sel, meta, part, nh, nkv, hd, gsz, kb, chunk, scale, rb);
}

// ---- batched speculative-round attention (n chain tokens in 5 launches instead of 5n) ----

template <bool NV4, bool F8, bool I8>
__device__ void ad_prep_n_impl(float *proj, float *q, void *K, void *V, void *groups, float *tail, unsigned *stage,
    const unsigned *metas, const float *norms, unsigned nh, unsigned nkv, unsigned hd, unsigned rot, unsigned ih,
    unsigned D, unsigned gsz, float eps, unsigned rb, unsigned n, unsigned pw, unsigned mw, unsigned sw) {
    unsigned b = blockIdx.x, t = blockIdx.y;
    if (b < nh + nkv + ih) {
        ad_prep<NV4, F8, I8>(proj + (size_t)t * pw, q + (size_t)t * nh * hd, K, V, groups, tail, stage + (size_t)t * sw,
            metas + (size_t)t * mw, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb);
        return;
    }
    if (t != 0) return; // sequential tail accumulation across the segment's n tokens
    for (unsigned tt = 0; tt < n; tt++) {
        ad_prep<NV4, F8, I8>(proj + (size_t)tt * pw, q + (size_t)tt * nh * hd, K, V, groups, tail,
            stage + (size_t)tt * sw, metas + (size_t)tt * mw, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb);
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256) k_attn_prep_n(float *proj, float *q, void *K, void *V, void *groups,
    float *tail, unsigned *stage, const unsigned *metas, const float *norms, unsigned nh, unsigned nkv, unsigned hd,
    unsigned rot, unsigned ih, unsigned D, unsigned gsz, float eps, unsigned rb, unsigned flags, unsigned n,
    unsigned pw, unsigned mw, unsigned sw) {
    if (flags & 4) {
        if (flags & 2) ad_prep_n_impl<false, true, true>(proj, q, K, V, groups, tail, stage, metas, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb, n, pw, mw, sw);
        else ad_prep_n_impl<false, false, true>(proj, q, K, V, groups, tail, stage, metas, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb, n, pw, mw, sw);
    } else if (flags == 1) ad_prep_n_impl<true, false, false>(proj, q, K, V, groups, tail, stage, metas, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb, n, pw, mw, sw);
    else if (flags == 2) ad_prep_n_impl<false, true, false>(proj, q, K, V, groups, tail, stage, metas, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb, n, pw, mw, sw);
    else if (flags == 3) ad_prep_n_impl<true, true, false>(proj, q, K, V, groups, tail, stage, metas, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb, n, pw, mw, sw);
    else ad_prep_n_impl<false, false, false>(proj, q, K, V, groups, tail, stage, metas, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb, n, pw, mw, sw);
}

extern "C" __global__ void k_attn_score_n(const void *groups, const float *proj, const unsigned *metas, float *scores,
    unsigned ih, unsigned D, unsigned gsz, unsigned kb, float inv_sqrt_d, unsigned pw, unsigned iq_off, unsigned mw,
    unsigned sc_stride, unsigned f8) {
    unsigned t = blockIdx.y;
    const float *iq = proj + (size_t)t * pw + iq_off;
    const unsigned *meta = metas + (size_t)t * mw;
    float *sc = scores + (size_t)t * sc_stride;
    if (f8) ad_score<true>(groups, iq, meta, sc, ih, D, gsz, kb, inv_sqrt_d);
    else ad_score<false>(groups, iq, meta, sc, ih, D, gsz, kb, inv_sqrt_d);
}

extern "C" __global__ void __launch_bounds__(1024) k_attn_topk_n(const float *scores, const unsigned *metas,
    unsigned *sel, unsigned gsz, unsigned kb, unsigned mw, unsigned sc_stride) {
    unsigned t = blockIdx.x;
    const unsigned *meta = metas + (size_t)t * mw;
    ad_topk(scores + (size_t)t * sc_stride, meta[0] / gsz, sel + (size_t)t * kb, kb);
}

extern "C" __global__ void __launch_bounds__(128) k_attn_attend_gqa_n(const float *q, const unsigned short *K,
    const unsigned short *V, const unsigned *sel, const unsigned *metas, float *part, unsigned nh, unsigned nkv,
    unsigned hd, unsigned gsz, unsigned kb, unsigned chunk, float scale, unsigned mw) {
    unsigned t = blockIdx.z;
    ad_attend_gqa<false, false, 2>(q + (size_t)t * nh * hd, K, V, sel + (size_t)t * kb, metas + (size_t)t * mw,
        part + (size_t)t * nh * gridDim.y * (hd + 2), nh, nkv, hd, gsz, kb, chunk, scale, 0);
}

extern "C" __global__ void __launch_bounds__(128) k_attn_attend4_gqa_n(const float *q, const unsigned char *K,
    const unsigned char *V, const unsigned *sel, const unsigned *metas, float *part, unsigned nh, unsigned nkv,
    unsigned hd, unsigned gsz, unsigned kb, unsigned chunk, float scale, unsigned rb, unsigned mw) {
    unsigned t = blockIdx.z;
    ad_attend_gqa<true, false, 4>(q + (size_t)t * nh * hd, K, V, sel + (size_t)t * kb, metas + (size_t)t * mw,
        part + (size_t)t * nh * gridDim.y * (hd + 2), nh, nkv, hd, gsz, kb, chunk, scale, rb);
}

extern "C" __global__ void __launch_bounds__(128) k_attn_attend8_gqa_n(const float *q, const unsigned char *K,
    const unsigned char *V, const unsigned *sel, const unsigned *metas, float *part, unsigned nh, unsigned nkv,
    unsigned hd, unsigned gsz, unsigned kb, unsigned chunk, float scale, unsigned rb, unsigned mw) {
    unsigned t = blockIdx.z;
    ad_attend_gqa<false, true, 4>(q + (size_t)t * nh * hd, K, V, sel + (size_t)t * kb, metas + (size_t)t * mw,
        part + (size_t)t * nh * gridDim.y * (hd + 2), nh, nkv, hd, gsz, kb, chunk, scale, rb);
}

// Merge each head's splits and gate: out = (sum of weighted V / sum of weights) * sigmoid(gate).
__device__ __forceinline__ float ad_combine_max(const float *p, unsigned splits, unsigned hd) {
    float M = -INFINITY;
    for (unsigned s = 0; s < splits; s++)
        if (p[s * (hd + 2) + 1] > 0.f) M = fmaxf(M, p[s * (hd + 2)]);
    return M;
}

__device__ __forceinline__ float ad_combine_value(const float *p, float g, unsigned splits, unsigned hd, unsigned i, float M) {
    float L = 0.f, a = 0.f;
    for (unsigned s = 0; s < splits; s++) {
        const float *ps = p + s * (hd + 2);
        if (ps[1] > 0.f) {
            float c = expf(ps[0] - M);
            L += ps[1] * c;
            a += ps[2 + i] * c;
        }
    }
    return a / L * (1.f / (1.f + expf(-g)));
}

extern "C" __global__ void k_attn_combine(const float *part, const float *proj, float *out, unsigned splits, unsigned hd) {
    unsigned h = blockIdx.x;
    const float *p = part + (size_t)h * splits * (hd + 2);
    const float *g = proj + h * 2 * hd + hd;
    float M = ad_combine_max(p, splits, hd);
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        out[h * hd + i] = ad_combine_value(p, g[i], splits, hd, i, M);
}

extern "C" __global__ void k_attn_combine_n(const float *part, const float *proj, float *out, unsigned splits,
    unsigned nh, unsigned hd, unsigned pw) {
    unsigned h = blockIdx.x, t = blockIdx.y;
    const float *p = part + ((size_t)t * nh + h) * splits * (hd + 2);
    const float *g = proj + (size_t)t * pw + h * 2 * hd + hd;
    float M = ad_combine_max(p, splits, hd);
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x)
        out[((size_t)t * nh + h) * hd + i] = ad_combine_value(p, g[i], splits, hd, i, M);
}

// Keep one thread per output for the split merge, then quantize 64 values per warp.
extern "C" __global__ void k_attn_combine_q(const float *part, const float *proj, float *out, unsigned splits,
                                          unsigned hd, signed char *xq, float *xs) {
    __shared__ float merged[256];
    unsigned h = blockIdx.x, i = threadIdx.x;
    const float *p = part + (size_t)h * splits * (hd + 2);
    const float *g = proj + h * 2 * hd + hd;
    merged[i] = ad_combine_value(p, g[i], splits, hd, i, ad_combine_max(p, splits, hd));
    __syncthreads();
    if (i < hd / 2) {
        unsigned lane = i & 31, base = i / 32 * 64;
        put64q(out, xq, xs, h * hd + base, lane, merged[base + lane], merged[base + 32 + lane]);
    }
}

// ---- decode attention over NVFP4/int8 K/V and FP8 index keys (attn_dev.zig) ----

// flags: 1 NVFP4 K/V (rb bytes a head row), 2 FP8 group keys, 4 int8 K/V (4|2 with FP8 keys).
extern "C" __global__ void __launch_bounds__(256) k_attn_prepq(float *proj, float *q, void *K, void *V, void *groups,
    float *tail, unsigned *stage, const unsigned *meta, const float *norms, unsigned nh, unsigned nkv, unsigned hd,
    unsigned rot, unsigned ih, unsigned D, unsigned gsz, float eps, unsigned rb, unsigned flags) {
    if (flags & 4) {
        if (flags & 2) ad_prep<false, true, true>(proj, q, K, V, groups, tail, stage, meta, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb);
        else ad_prep<false, false, true>(proj, q, K, V, groups, tail, stage, meta, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb);
    } else if (flags == 1) ad_prep<true, false>(proj, q, K, V, groups, tail, stage, meta, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb);
    else if (flags == 2) ad_prep<false, true>(proj, q, K, V, groups, tail, stage, meta, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb);
    else ad_prep<true, true>(proj, q, K, V, groups, tail, stage, meta, norms, nh, nkv, hd, rot, ih, D, gsz, eps, rb);
}

extern "C" __global__ void k_attn_score8(const unsigned char *groups, const float *iq, const unsigned *meta,
    float *scores, unsigned ih, unsigned D, unsigned gsz, unsigned kb, float inv_sqrt_d) {
    ad_score<true>(groups, iq, meta, scores, ih, D, gsz, kb, inv_sqrt_d);
}

extern "C" __global__ void __launch_bounds__(128) k_attn_attend4(const float *q, const unsigned char *K, const unsigned char *V,
    const unsigned *sel, const unsigned *meta, float *part, unsigned nh, unsigned nkv, unsigned hd, unsigned gsz,
    unsigned kb, unsigned chunk, float scale, unsigned rb) {
    ad_attend<true>(q, K, V, sel, meta, part, nh, nkv, hd, gsz, kb, chunk, scale, rb);
}

extern "C" __global__ void __launch_bounds__(128) k_attn_attend8(const float *q, const unsigned char *K, const unsigned char *V,
    const unsigned *sel, const unsigned *meta, float *part, unsigned nh, unsigned nkv, unsigned hd, unsigned gsz,
    unsigned kb, unsigned chunk, float scale, unsigned rb) {
    ad_attend<false, true>(q, K, V, sel, meta, part, nh, nkv, hd, gsz, kb, chunk, scale, rb);
}

// f32 keys of D (a block each) into FP8 rows of D+4 bytes, as the prep writes them.
extern "C" __global__ void __launch_bounds__(128) k_attn_key8(const float *src, unsigned char *dst, unsigned D) {
    ad_fp8_row(src + (size_t)blockIdx.x * D, D, dst + (size_t)blockIdx.x * (D + 4));
}

// The NVFP4 encoder alone (tests): n_rows rows of n values.
extern "C" __global__ void __launch_bounds__(128) k_nv4_rows(const float *src, unsigned char *dst, unsigned n) {
    ad_nv4_row(src + (size_t)blockIdx.x * n, n, dst + (size_t)blockIdx.x * (n / 2 + n / 16 + 4));
}

// Decode n_rows NVFP4 head rows (hd values each, rowBytes = hd/2 + hd/16 + 4) directly to FP16 or BF16.
extern "C" __global__ void __launch_bounds__(256) k_nv4_to_16(const unsigned char *src, unsigned short *dst,
                                                              unsigned long long n_rows, unsigned hd, unsigned to_f16) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned half_hd = hd >> 1;
    if (idx >= n_rows * half_hd) return;
    unsigned long long r = idx / half_hd;
    unsigned j = (unsigned)(idx - r * half_hd);
    unsigned rb = half_hd + (hd >> 4) + 4;
    const unsigned char *row = src + r * rb;
    const unsigned char *gp = row + half_hd + (hd >> 4);
    unsigned gu = (unsigned)gp[0] | ((unsigned)gp[1] << 8) | ((unsigned)gp[2] << 16) | ((unsigned)gp[3] << 24);
    float sc = ad_e4m3f(row[half_hd + (j >> 3)]) * __uint_as_float(gu);
    unsigned b = row[j];
    float v0 = ad_e2m1f(b & 0xFu) * sc;
    float v1 = ad_e2m1f(b >> 4) * sc;
    unsigned short *o = dst + r * hd + j * 2;
    if (to_f16) {
        unsigned short h0 = __half_as_ushort(__float2half_rn(fminf(fmaxf(v0, -65504.f), 65504.f)));
        unsigned short h1 = __half_as_ushort(__float2half_rn(fminf(fmaxf(v1, -65504.f), 65504.f)));
        *(unsigned *)o = (unsigned)h0 | ((unsigned)h1 << 16);
    } else {
        *(unsigned *)o = (unsigned)ad_bf16(v0) | ((unsigned)ad_bf16(v1) << 16);
    }
}

// The int8 encoder alone (tests): n_rows rows of n values.
extern "C" __global__ void __launch_bounds__(128) k_i8_rows(const float *src, unsigned char *dst, unsigned n) {
    ad_i8_row(src + (size_t)blockIdx.x * n, n, dst + (size_t)blockIdx.x * (n + n / 32 * 4));
}

// ---- rotated expert inputs (src/qwen4/rot.zig): signs, Walsh-Hadamard, int8 per 64 ----

__device__ __forceinline__ unsigned rotMix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
__device__ __forceinline__ float rotSign(unsigned seed, unsigned i) { return (rotMix(seed + i * 0x9E3779B9u) & 1u) ? -1.f : 1.f; }

#define ROT_MAX 2048

// s <- H s in shared memory (n a power of two), then int8 per 64 with the scales times k.
__device__ void rotQuant(float *s, unsigned n, signed char *q, float *qs, float k) {
    for (unsigned h = 1; h < n; h <<= 1) {
        __syncthreads();
        for (unsigned j = threadIdx.x; j < n / 2; j += blockDim.x) {
            unsigned i = (j / h) * 2 * h + (j % h);
            float a = s[i], b = s[i + h];
            s[i] = a + b;
            s[i + h] = a - b;
        }
    }
    __syncthreads();
    unsigned lane = threadIdx.x & 31;
    for (unsigned g = threadIdx.x / 32; g < n / 64; g += blockDim.x / 32) {
        float a = s[g * 64 + lane], b = s[g * 64 + 32 + lane];
        float m = fmaxf(fabsf(a), fabsf(b));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float inv = m > 0.f ? 127.f / m : 0.f;
        q[g * 64 + lane] = (signed char)__float2int_rn(a * inv);
        q[g * 64 + 32 + lane] = (signed char)__float2int_rn(b * inv);
        if (lane == 0) qs[g] = m / 127.f * k;
    }
}

// k_xc_act with h rotated: one block per hit (grid.x = max hits), I <= ROT_MAX.
extern "C" __global__ void __launch_bounds__(1024) k_xc_act_rot(const float *gu, const unsigned *count, signed char *aq, float *as, unsigned I, unsigned seed) {
    __shared__ float s[ROT_MAX];
    unsigned i = blockIdx.x;
    if (i >= count[0]) return;
    const float *row = gu + (size_t)i * 2 * I;
    for (unsigned j = threadIdx.x; j < I; j += blockDim.x) s[j] = siluf(row[j]) * row[I + j] * rotSign(seed, j);
    rotQuant(s, I, aq + (size_t)i * I, as + (size_t)i * (I / 64), rsqrtf((float)I));
}

// R x as int8 per 64 for n vectors of `cols` (one block each).
extern "C" __global__ void __launch_bounds__(1024) k_rot_quant_xn(const float *x, signed char *xq, float *xs, unsigned cols, unsigned seed) {
    __shared__ float s[ROT_MAX];
    size_t b = blockIdx.x;
    for (unsigned i = threadIdx.x; i < cols; i += blockDim.x) s[i] = x[b * cols + i] * rotSign(seed, i);
    rotQuant(s, cols, xq + b * cols, xs + b * (cols / 64), rsqrtf((float)cols));
}

#include "xexact.cuh"

// ---- prefill's routed experts streamed through VRAM (src/engine/xpf.zig) ----
// A piece holds some experts of a layer in the file's own layout: BP3 gate_up tiles, their
// f16 scales, Q4 down tiles, their scales. A work item (expert in the piece, first slot,
// slot count) is up to 32 of one expert's slots, sorted by expert; a block does 64 rows of
// one item. Codes go in as 2c - (L-1) (int8, odd -7..7 or -15..15) with half the scale.

#define XP_TN 32
#define XP_S 144

// bits 4h..4h+3 of b to bit S of bytes 0..3 (the four products land in disjoint bits)
template <int S> __device__ __forceinline__ unsigned nib4(unsigned b, int h) {
    return (((b >> (4 * h)) & 0xFu) * (0x00204081u << S)) & (0x01010101u << S);
}

#if !defined(ZINC_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750)
#define XP_MMA 1
#define XP_WMMA 0
#elif defined(ZHIP_WMMA)
#define XP_MMA 0
#define XP_WMMA 1
#else
#define XP_MMA 0
#define XP_WMMA 0
#endif

// TC: the tensor cores (mma m8n8k16, sm_75+), warp w on rows 16 (w % 4), slots 16 (w / 4);
// the same int32 sums and scale order as dp4a: the same floats
template <bool BP3, bool TC, bool STRIDED = false>
__device__ __forceinline__ void xpTile(const unsigned char *w, const unsigned short *sc, const uint4 *work, const signed char *xq,
                                       const float *xs, const unsigned *order, unsigned k, float *out, unsigned rows, unsigned cols,
                                       size_t slot_stride = 0) {
    const unsigned TB = BP3 ? 384 : 512;
    __shared__ __align__(16) unsigned char raw[8 * 512];
    __shared__ __align__(16) signed char sW[64 * XP_S];
    __shared__ __align__(16) signed char sX[XP_TN * XP_S];
    __shared__ float sws[64], sxs[2 * XP_TN];
    __shared__ unsigned srow[XP_TN];
    uint4 it = work[blockIdx.y];
    unsigned tid = threadIdx.x, ng = cols / 128, rt0 = blockIdx.x * 8;
    const unsigned char *m = w + (size_t)it.x * (STRIDED ? slot_stride : (size_t)(rows / 8) * ng * TB);
    const unsigned short *ms = STRIDED
        ? (const unsigned short *)((const unsigned char *)sc + (size_t)it.x * slot_stride)
        : sc + (size_t)it.x * rows * ng;
    if (tid < XP_TN) srow[tid] = tid < it.z ? (order ? order[it.y + tid] / k : it.y + tid) : 0xffffffffu;
    __syncthreads();
    unsigned tr = tid & 31, tt = tid >> 5;
    float acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
        for (int q = 0; q < 4; q++) acc[r][q] = 0.f;
    // a thread's share of group g's tiles, x and scales: the next group's loads fly under this one
    int4 pr = make_int4(0, 0, 0, 0), px;
    float pf = 0.f;
    auto fetch = [&](unsigned g) {
        if (tid < 8 * TB / 16) pr = ((const int4 *)(m + ((size_t)(rt0 + tid / (TB / 16)) * ng + g) * TB))[tid % (TB / 16)];
        unsigned t = tid >> 3;
        px = srow[t] != 0xffffffffu ? *(const int4 *)AL(xq + (size_t)srow[t] * cols + g * 128 + (tid & 7) * 16, 16) : make_int4(0, 0, 0, 0);
        if (tid < 64) {
            pf = 0.5f * __half2float(__ushort_as_half(ms[((size_t)(rt0 + (tid >> 3)) * ng + g) * 8 + (tid & 7)]));
        } else if (tid < 64 + 2 * XP_TN) {
            unsigned j = tid - 64;
            pf = srow[j >> 1] != 0xffffffffu ? xs[(size_t)srow[j >> 1] * (cols / 64) + g * 2 + (j & 1)] : 0.f;
        }
    };
    fetch(0);
    for (unsigned g = 0; g < ng; g++) {
        if (tid < 8 * TB / 16) ((int4 *)raw)[tid] = pr;
        *(int4 *)AL(sX + (tid >> 3) * XP_S + (tid & 7) * 16, 16) = px;
        if (tid < 64) sws[tid] = pf;
        else if (tid < 64 + 2 * XP_TN) sxs[tid - 64] = pf;
        __syncthreads();
        if (g + 1 < ng) fetch(g + 1);
        for (unsigned i = tid; i < 64 * 16; i += 256) {
            unsigned r = i >> 4, s = i & 15, rt = r >> 3, rr = r & 7, lo, hi;
            if (BP3) {
                // 2c from the three planes, then 2c - 7 a byte: + 0x79 never carries, ^ 0x80 signs it
                const unsigned char *p = raw + rt * 384 + s * 24 + (rr >> 2) * 12 + (rr & 3);
                unsigned b0 = p[0], b1 = p[4], b2 = p[8];
                lo = ((nib4<1>(b0, 0) | nib4<2>(b1, 0) | nib4<3>(b2, 0)) + 0x79797979u) ^ 0x80808080u;
                hi = ((nib4<1>(b0, 1) | nib4<2>(b1, 1) | nib4<3>(b2, 1)) + 0x79797979u) ^ 0x80808080u;
            } else { // 2c - 15 the same way
                unsigned v = *(const unsigned *)AL(raw + rt * 512 + s * 32 + rr * 4, 4);
                unsigned a = v & 0x0F0F0F0Fu, b = (v >> 4) & 0x0F0F0F0Fu;
                lo = ((__byte_perm(a, b, 0x5140) << 1) + 0x71717171u) ^ 0x80808080u;
                hi = ((__byte_perm(a, b, 0x7362) << 1) + 0x71717171u) ^ 0x80808080u;
            }
            *(uint2 *)AL(sW + r * XP_S + s * 8, 8) = make_uint2(lo, hi);
        }
        __syncthreads();
#if XP_MMA
        if (TC) {
            unsigned lane = tid & 31, wr = (tt & 3) * 16, wt = (tt >> 2) * 16;
            unsigned lo = (lane & 7) * XP_S + (lane >> 3) * 16;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                unsigned fa[2][4], fb[2][4];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    ldsm4(fa[i][0], fa[i][1], fa[i][2], fa[i][3], sW + (wr + 8 * i) * XP_S + h * 64 + lo);
                    ldsm4(fb[i][0], fb[i][1], fb[i][2], fb[i][3], sX + (wt + 8 * i) * XP_S + h * 64 + lo);
                }
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        int ci[2] = {0, 0};
#pragma unroll
                        for (int q = 0; q < 4; q++) mma8816(ci, fa[i][q], fb[j][q]);
                        float s = sws[wr + 8 * i + (lane >> 2)];
#pragma unroll
                        for (int e = 0; e < 2; e++) acc[i][2 * j + e] += (float)ci[e] * s * sxs[(wt + 8 * j + 2 * (lane & 3) + e) * 2 + h];
                    }
            }
            __syncthreads();
            continue;
        }
#elif XP_WMMA
        if (TC) {
            unsigned lane = tid & 31, wr = (tt & 3) * 16, wt = (tt >> 2) * 16;
            float sw = sws[wr + (lane & 15)];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                zhip_i32x8 ci = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (unsigned q = 0; q < 4; q++) {
                    zhip_wmma_frag fa = zhip_wmma_load(sX + wt * XP_S + h * 64, XP_S, lane, q * 16);
                    zhip_wmma_frag fb = zhip_wmma_load(sW + wr * XP_S + h * 64, XP_S, lane, q * 16);
                    ci = zhip_wmma_s8(fa, fb, ci);
                }
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    acc[e >> 2][e & 3] += (float)ci[e] * sw * sxs[(wt + ZHIP_WMMA_ROW(e, lane)) * 2 + h];
                }
            }
            __syncthreads();
            continue;
        }
#endif
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int ai[2][4];
#pragma unroll
            for (int r = 0; r < 2; r++)
#pragma unroll
                for (int q = 0; q < 4; q++) ai[r][q] = 0;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                int4 w0 = *(const int4 *)AL(sW + tr * XP_S + h * 64 + c * 16, 16);
                int4 w1 = *(const int4 *)AL(sW + (tr + 32) * XP_S + h * 64 + c * 16, 16);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    int4 xv = *(const int4 *)AL(sX + (tt + 8 * q) * XP_S + h * 64 + c * 16, 16);
                    ai[0][q] = dp4a4(w0, xv, ai[0][q]);
                    ai[1][q] = dp4a4(w1, xv, ai[1][q]);
                }
            }
#pragma unroll
            for (int r = 0; r < 2; r++)
#pragma unroll
                for (int q = 0; q < 4; q++) acc[r][q] += (float)ai[r][q] * sws[tr + 32 * r] * sxs[(tt + 8 * q) * 2 + h];
        }
        __syncthreads();
    }
#if XP_MMA
    if (TC) { // acc[i][2 j + e]: row 16 (w % 4) + 8 i + lane / 4, slot 16 (w / 4) + 8 j + 2 (lane % 4) + e
        unsigned lane = tid & 31;
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                unsigned t = (tt >> 2) * 16 + 8 * (q >> 1) + 2 * (lane & 3) + (q & 1);
                if (t < it.z) out[(size_t)(it.y + t) * rows + blockIdx.x * 64 + (tt & 3) * 16 + 8 * i + (lane >> 2)] = acc[i][q];
            }
        return;
    }
#elif XP_WMMA
    if (TC) {
        unsigned lane = tid & 31, row = blockIdx.x * 64 + (tt & 3) * 16 + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; e++) {
            unsigned t = (tt >> 2) * 16 + ZHIP_WMMA_ROW(e, lane);
            if (t < it.z) out[(size_t)(it.y + t) * rows + row] = acc[e >> 2][e & 3];
        }
        return;
    }
#endif
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
            unsigned t = tt + 8 * q;
            if (t < it.z) out[(size_t)(it.y + t) * rows + blockIdx.x * 64 + tr + 32 * r] = acc[r][q];
        }
}

// gate_up (BP3) of each slot's token: x rows from order[slot] / k
extern "C" __global__ void __launch_bounds__(256) k_xpf_gu(const unsigned char *w, const unsigned short *sc, const uint4 *work, const signed char *xq,
                                                           const float *xs, const unsigned *order, unsigned k, float *out, unsigned rows, unsigned cols) {
    xpTile<true, false>(w, sc, work, xq, xs, order, k, out, rows, cols);
}

// down (Q4) of each slot's activation (row = slot)
extern "C" __global__ void __launch_bounds__(256) k_xpf_dn(const unsigned char *w, const unsigned short *sc, const uint4 *work, const signed char *xq,
                                                           const float *xs, float *out, unsigned rows, unsigned cols) {
    xpTile<false, false>(w, sc, work, xq, xs, nullptr, 1, out, rows, cols);
}

// resident slot layout (XCache.res[li]): experts strided by slot_stride bytes
extern "C" __global__ void __launch_bounds__(256) k_xpf_gu_res(const unsigned char *w, const unsigned short *sc, const uint4 *work, const signed char *xq,
                                                               const float *xs, const unsigned *order, unsigned k, float *out, unsigned rows, unsigned cols,
                                                               unsigned long long slot_stride) {
    xpTile<true, false, true>(w, sc, work, xq, xs, order, k, out, rows, cols, (size_t)slot_stride);
}

extern "C" __global__ void __launch_bounds__(256) k_xpf_dn_res(const unsigned char *w, const unsigned short *sc, const uint4 *work, const signed char *xq,
                                                               const float *xs, float *out, unsigned rows, unsigned cols,
                                                               unsigned long long slot_stride) {
    xpTile<false, false, true>(w, sc, work, xq, xs, nullptr, 1, out, rows, cols, (size_t)slot_stride);
}

#if XP_MMA || XP_WMMA
extern "C" __global__ void __launch_bounds__(256) k_xpf_gu_tc(const unsigned char *w, const unsigned short *sc, const uint4 *work, const signed char *xq,
                                                              const float *xs, const unsigned *order, unsigned k, float *out, unsigned rows, unsigned cols) {
    xpTile<true, true>(w, sc, work, xq, xs, order, k, out, rows, cols);
}

extern "C" __global__ void __launch_bounds__(256) k_xpf_dn_tc(const unsigned char *w, const unsigned short *sc, const uint4 *work, const signed char *xq,
                                                              const float *xs, float *out, unsigned rows, unsigned cols) {
    xpTile<false, true>(w, sc, work, xq, xs, nullptr, 1, out, rows, cols);
}

extern "C" __global__ void __launch_bounds__(256) k_xpf_gu_res_tc(const unsigned char *w, const unsigned short *sc, const uint4 *work, const signed char *xq,
                                                                  const float *xs, const unsigned *order, unsigned k, float *out, unsigned rows, unsigned cols,
                                                                  unsigned long long slot_stride) {
    xpTile<true, true, true>(w, sc, work, xq, xs, order, k, out, rows, cols, (size_t)slot_stride);
}

extern "C" __global__ void __launch_bounds__(256) k_xpf_dn_res_tc(const unsigned char *w, const unsigned short *sc, const uint4 *work, const signed char *xq,
                                                                  const float *xs, float *out, unsigned rows, unsigned cols,
                                                                  unsigned long long slot_stride) {
    xpTile<false, true, true>(w, sc, work, xq, xs, nullptr, 1, out, rows, cols, (size_t)slot_stride);
}
#endif

// y[t] = (acc ? y[t] : 0) + sum over t's slots on the GPU (inv != ~0) of w * yk[inv]
extern "C" __global__ void k_xpf_sum(const float *yk, const float *w, const unsigned *inv, float *y, unsigned H, unsigned k, unsigned n, unsigned acc) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * H) return;
    unsigned t = i / H, j = i % H;
    float s = acc ? y[i] : 0.f;
    for (unsigned q = 0; q < k; q++) {
        unsigned p = inv[t * k + q];
        if (p != 0xffffffffu) s += w[t * k + q] * yk[(size_t)p * H + j];
    }
    y[i] = s;
}

#ifndef ZINC_HIP // tensor-core vision tower: NVIDIA only
#include "vision.cu"
#endif

// ---- prefill attention (pf_attn.zig): a chunk's tokens over their selected groups ----

#define PF_T 32 // keys a tile

// Block (token t, KV head g), warp w = query head g * rep + w; lane holds hd / 32 dims.
// Token p0 + t sees its sel row's first min((p0+t+1)/gsz, kb) groups, then the open tail.
// Tiles of 32 visible K and V rows go through shared memory once for the block's heads;
// a warp's 32 partial dots are reduce-scattered so lane j ends with key j's score.
// out = softmax-weighted V times sigmoid(gate). K, V: [cap][nkv*hd] BF16; hd <= 256.
// lane i ends with the sum over lanes of p[i]; a step a template (77 registers, not 90)
template <unsigned O> __device__ __forceinline__ void rsStep(float (&p)[PF_T], unsigned lane) {
    bool hi = lane & O;
#pragma unroll
    for (unsigned i = 0; i < O; i++) {
        float send = hi ? p[i] : p[i + O], keep = hi ? p[i + O] : p[i];
        p[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
    }
}

__device__ __forceinline__ void rscatter(float (&p)[PF_T], unsigned lane) {
    rsStep<16>(p, lane);
    rsStep<8>(p, lane);
    rsStep<4>(p, lane);
    rsStep<2>(p, lane);
    rsStep<1>(p, lane);
}

// Block (token t, head h): q's norm and rope (attn.prep's, to the bit) and its gate, from
// the projection qg [n][nh][q hd | gate hd]; tab [n][cos rot/2 | sin rot/2].
extern "C" __global__ void __launch_bounds__(256) k_pf_qprep(const float *qg, const float *tab, const float *norm,
    float *q, float *gate, unsigned nh, unsigned hd, unsigned rot, float eps) {
    __shared__ float y[256];
    unsigned t = blockIdx.x, h = blockIdx.y;
    const float *x = qg + ((size_t)t * nh + h) * 2 * hd, *cs = tab + (size_t)t * rot;
    ad_norm_rope(x, norm, y, hd, rot, eps, cs, cs + rot / 2);
    size_t o = ((size_t)t * nh + h) * hd;
    for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
        q[o + i] = y[i];
        gate[o + i] = x[hd + i];
    }
}

// Block (token t, kv head h): K's norm+rope, write K/V directly to device cache (F16/BF16)
// and compact host staging (BF16 or NVFP4), matching attn.chunkPrep + kvUp bit-for-bit.
extern "C" __global__ void __launch_bounds__(256) k_pf_kvprep(const float *kk, const float *vv, const float *tab,
    const float *knorm, unsigned short *Kdev, unsigned short *Vdev, unsigned char *Khost, unsigned char *Vhost,
    unsigned nkv, unsigned hd, unsigned rot, float eps, unsigned flags) {
    __shared__ float y[256];
    __shared__ unsigned char sr[160];
    unsigned t = blockIdx.x, h = blockIdx.y;
    size_t row = (size_t)t * nkv + h;
    const float *kp = kk + row * hd, *vp = vv + row * hd, *cs = tab + (size_t)t * rot;
    ad_norm_rope(kp, knorm, y, hd, rot, eps, cs, cs + rot / 2);
    bool to_f16 = (flags & 1u) != 0;
    bool nv4 = (flags & 2u) != 0;
    unsigned short *kd = Kdev + row * hd, *vd = Vdev + row * hd;
    if (!nv4) {
        unsigned short *kh = (unsigned short *)Khost + row * hd, *vh = (unsigned short *)Vhost + row * hd;
        for (unsigned i = threadIdx.x; i < hd; i += blockDim.x) {
            unsigned short kb = ad_bf16(y[i]), vb = ad_bf16(vp[i]);
            kh[i] = kb;
            vh[i] = vb;
            if (to_f16) {
                kd[i] = __half_as_ushort(__float2half_rn(fminf(fmaxf(ad_f32(kb), -65504.f), 65504.f)));
                vd[i] = __half_as_ushort(__float2half_rn(fminf(fmaxf(ad_f32(vb), -65504.f), 65504.f)));
            } else {
                kd[i] = kb;
                vd[i] = vb;
            }
        }
        return;
    }
    unsigned half_hd = hd >> 1, nblk = hd >> 4, rb = half_hd + nblk + 4;
    unsigned char *kh = Khost + row * rb, *vh = Vhost + row * rb;
    auto do_nv4 = [&](const float *src, unsigned short *dst16, unsigned char *dsth) {
        ad_nv4_row(src, hd, sr);
        for (unsigned i = threadIdx.x; i < rb; i += blockDim.x) dsth[i] = sr[i];
        unsigned gu = (unsigned)sr[half_hd + nblk] | ((unsigned)sr[half_hd + nblk + 1] << 8) |
                      ((unsigned)sr[half_hd + nblk + 2] << 16) | ((unsigned)sr[half_hd + nblk + 3] << 24);
        float g = __uint_as_float(gu);
        for (unsigned j = threadIdx.x; j < half_hd; j += blockDim.x) {
            float sc = ad_e4m3f(sr[half_hd + (j >> 3)]) * g;
            unsigned b = sr[j];
            float v0 = ad_e2m1f(b & 0xFu) * sc;
            float v1 = ad_e2m1f(b >> 4) * sc;
            if (to_f16) {
                unsigned short h0 = __half_as_ushort(__float2half_rn(fminf(fmaxf(v0, -65504.f), 65504.f)));
                unsigned short h1 = __half_as_ushort(__float2half_rn(fminf(fmaxf(v1, -65504.f), 65504.f)));
                *(unsigned *)(dst16 + 2 * j) = (unsigned)h0 | ((unsigned)h1 << 16);
            } else {
                *(unsigned *)(dst16 + 2 * j) = (unsigned)ad_bf16(v0) | ((unsigned)ad_bf16(v1) << 16);
            }
        }
        __syncthreads();
    };
    do_nv4(y, kd, kh);
    do_nv4(vp, vd, vh);
}

// Block (token t, idx head h): indexer query norm+rope from b.pi straight into pfs.iq.
extern "C" __global__ void __launch_bounds__(256) k_pf_idxprep(const float *pi, const float *tab, const float *iqnorm,
    float *iq_out, unsigned ih, unsigned D, unsigned rot, float eps) {
    __shared__ float y[256];
    unsigned t = blockIdx.x, h = blockIdx.y;
    size_t o = (size_t)t * (ih + 1) * D + (size_t)h * D;
    const float *cs = tab + (size_t)t * rot;
    ad_norm_rope(pi + o, iqnorm, y, D, rot, eps, cs, cs + rot / 2);
    for (unsigned i = threadIdx.x; i < D; i += blockDim.x) iq_out[o + i] = y[i];
}

// Block g: average gsz tokens of indexer keys starting at t_cur + g*gsz, norm+rope, write into keys_out[g].
extern "C" __global__ void __launch_bounds__(256) k_pf_grp(const float *pi, const float *tab, const float *iknorm,
    float *keys_out, unsigned t_cur, unsigned ih, unsigned D, unsigned rot, unsigned gsz, float eps) {
    __shared__ float sacc[256], y[256];
    unsigned tok0 = t_cur + blockIdx.x * gsz;
    unsigned stride = (ih + 1) * D;
    float inv_g = __fdiv_rn(1.f, (float)gsz);
    for (unsigned i = threadIdx.x; i < D; i += blockDim.x) {
        float acc = 0.f;
        for (unsigned dt = 0; dt < gsz; dt++) acc = __fadd_rn(acc, pi[(size_t)(tok0 + dt) * stride + (size_t)ih * D + i]);
        sacc[i] = __fmul_rn(acc, inv_g);
    }
    __syncthreads();
    const float *cs = tab + (size_t)tok0 * rot;
    ad_norm_rope(sacc, iknorm, y, D, rot, eps, cs, cs + rot / 2);
    float *dst = keys_out + (size_t)blockIdx.x * D;
    for (unsigned i = threadIdx.x; i < D; i += blockDim.x) dst[i] = y[i];
}

// toff: the open tail's rows sit toff past their positions (pf_attn's gathered K/V: the
// chunk's recent rows after the union of its groups; 0 otherwise, wrapping).
extern "C" __global__ void __launch_bounds__(256) k_pf_attend(const float *q, const float *gate,
    const unsigned short *K, const unsigned short *V, const unsigned *sel, float *out, unsigned p0,
    unsigned nh, unsigned nkv, unsigned hd, unsigned gsz, unsigned kb, float scale, unsigned toff) {
    __shared__ uint4 sk[PF_T][33], sv[PF_T][33];
    __shared__ unsigned rows[PF_T];
    unsigned t = blockIdx.x, g = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned h = g * (nh / nkv) + w, E = hd / 32, kvd = nkv * hd, u = hd / 8;
    unsigned n_tok = p0 + t + 1, ng = n_tok / gsz, ns = min(ng, kb), ts = ng * gsz, nsg = ns * gsz;
    unsigned nvis = nsg + n_tok - ts;
    const unsigned *st = sel + (size_t)t * kb;
    size_t qo = (size_t)t * nh * hd + h * hd + lane * E;
    float qr[8], acc[8], m = -INFINITY, l = 0.f;
#pragma unroll
    for (unsigned e = 0; e < 8; e++) {
        qr[e] = e < E ? q[qo + e] : 0.f;
        acc[e] = 0.f;
    }
    for (unsigned base = 0; base < nvis; base += PF_T) {
        unsigned cnt = min((unsigned)PF_T, nvis - base);
        for (unsigned i = threadIdx.x; i < cnt; i += blockDim.x) {
            unsigned j = base + i;
            rows[i] = j < nsg ? st[j / gsz] * gsz + j % gsz : ts + j - nsg + toff;
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < cnt * u; i += blockDim.x) {
            unsigned r = i / u, c = i % u;
            size_t o = (size_t)rows[r] * kvd + g * hd;
            sk[r][c] = ((const uint4 *)(K + o))[c];
            sv[r][c] = ((const uint4 *)(V + o))[c];
        }
        __syncthreads();
        float p[PF_T];
#pragma unroll
        for (unsigned k = 0; k < PF_T; k++) {
            float d = 0.f;
            if (k < cnt) {
                if (E == 8) {
                    uint4 a = sk[k][lane];
                    unsigned ka[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        d += qr[2 * e] * __uint_as_float(ka[e] << 16);
                        d += qr[2 * e + 1] * __uint_as_float(ka[e] & 0xffff0000u);
                    }
                } else {
                    const unsigned short *kr = (const unsigned short *)sk[k] + lane * E;
#pragma unroll
                    for (unsigned e = 0; e < 8; e++)
                        if (e < E) d += qr[e] * __uint_as_float((unsigned)kr[e] << 16);
                }
            }
            p[k] = d;
        }
        rscatter(p, lane);
        float s = lane < cnt ? p[0] * scale : -INFINITY, mt = s;
        for (unsigned o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
        float mn = fmaxf(m, mt), c = m == -INFINITY ? 0.f : expf(m - mn);
        float pr = lane < cnt ? expf(s - mn) : 0.f, ls = pr;
        for (unsigned o = 16; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
        l = l * c + ls;
#pragma unroll
        for (unsigned e = 0; e < 8; e++) acc[e] *= c;
        for (unsigned k = 0; k < cnt; k++) {
            float pk = __shfl_sync(0xffffffffu, pr, k);
            if (E == 8) {
                uint4 b = sv[k][lane];
                unsigned va[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    acc[2 * e] += pk * __uint_as_float(va[e] << 16);
                    acc[2 * e + 1] += pk * __uint_as_float(va[e] & 0xffff0000u);
                }
            } else {
                const unsigned short *vr = (const unsigned short *)sv[k] + lane * E;
#pragma unroll
                for (unsigned e = 0; e < 8; e++)
                    if (e < E) acc[e] += pk * __uint_as_float((unsigned)vr[e] << 16);
            }
        }
        m = mn;
        __syncthreads();
    }
#pragma unroll
    for (unsigned e = 0; e < 8; e++)
        if (e < E) out[qo + e] = acc[e] / l * (1.f / (1.f + expf(-gate[qo + e])));
}

// Indexer scores of a chunk's tokens over their closed groups, indexer.scoreBlock's sums
// (d in order, no fused multiply-add): s[t][g] = sum_h relu(q_th . key_g) * inv for g under
// the tile's last token's count. Tiles over budget only. A block 64 tokens x 64 groups, a
// thread 4 x 4; iq rows of `stride` floats (ih heads of D first), keys [ng][D].
extern "C" __global__ void __launch_bounds__(256) k_pf_score(const float *iq, unsigned stride, const float *keys, float *s, unsigned ld,
    unsigned p0, unsigned n, unsigned gsz, unsigned kb, unsigned ih, unsigned D, float inv) {
    __shared__ float sq[32][65], sk[32][65]; // [d][token], [d][group]
    unsigned t0 = blockIdx.y * 64, g0 = blockIdx.x * 64, tid = threadIdx.x;
    unsigned ng = (p0 + min(n, t0 + 64)) / gsz;
    if (ng <= kb || g0 >= ng) return;
    unsigned tx = tid & 15, ty = tid >> 4; // groups g0 + tx + 16j, tokens t0 + ty + 16i
    float sum[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) sum[i][j] = 0.f;
    for (unsigned h = 0; h < ih; h++) {
        float acc[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
        for (unsigned d0 = 0; d0 < D; d0 += 32) {
            for (unsigned i = tid; i < 64 * 32; i += 256) {
                unsigned r = i >> 5, d = i & 31;
                sq[d][r] = t0 + r < n && d0 + d < D ? iq[(size_t)(t0 + r) * stride + h * D + d0 + d] : 0.f;
                sk[d][r] = g0 + r < ng && d0 + d < D ? keys[(size_t)(g0 + r) * D + d0 + d] : 0.f;
            }
            __syncthreads();
            unsigned dn = min(32u, D - d0);
            for (unsigned d = 0; d < dn; d++) {
                float a[4], b[4];
#pragma unroll
                for (int i = 0; i < 4; i++) a[i] = sq[d][ty + 16 * i], b[i] = sk[d][tx + 16 * i];
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int j = 0; j < 4; j++) acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn(a[i], b[j]));
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) sum[i][j] = __fadd_rn(sum[i][j], fmaxf(acc[i][j], 0.f));
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned t = t0 + ty + 16 * i, g = g0 + tx + 16 * j;
            if (t < n && g < ng) s[(size_t)t * ld + g] = __fmul_rn(sum[i][j], inv);
        }
}

// Each chunk token's groups from k_pf_score's row (block t): k_attn_topk's selection over
// its (p0 + t + 1) / gsz groups, into sel [n][kb].
extern "C" __global__ void __launch_bounds__(1024) k_pf_topk(const float *s, unsigned ld, unsigned *sel, unsigned p0, unsigned gsz, unsigned kb) {
    ad_topk(s + (size_t)blockIdx.x * ld, (p0 + blockIdx.x + 1) / gsz, sel + (size_t)blockIdx.x * kb, kb);
}

// n floats from VRAM to mapped host memory, then *flag = 1 (the host spins on it). One block.
extern "C" __global__ void k_handoff(const float *src, float *dst, unsigned n, volatile unsigned *flag) {
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *flag = 1;
}

// n floats from mapped host memory to VRAM (an upload with no copy call).
extern "C" __global__ void k_fetch(const float *src, float *dst, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// ---- split-link decode (docs/36): BP3 gate_up of k experts read in place from page-locked
// host RAM over PCIe, y bit for bit as quarry_gemv_bp3_oracle (no zero points). Persistent
// blocks: each takes the go flag, the activations and the ids once (small host reads queue
// behind bulk ones), then walks items of 2 row tiles, the next item's loads in flight. Terms
// per (row, half, group) in parallel, then summed over groups in the oracle's order.
#define TL_NG 16 // groups a row, at most (cols <= 2048)
__device__ unsigned tl_count;
__device__ __forceinline__ unsigned tlSpread(unsigned n) { return (n * 0x204081u) & 0x01010101u; }

extern "C" __global__ void __launch_bounds__(256) k_tl_gu(const unsigned char *planes, const unsigned short *scales,
                                                          unsigned long long pstride, unsigned long long sstride,
                                                          const unsigned *ids, unsigned nexp, unsigned rows, unsigned ng,
                                                          const signed char *aq, const int *asum, const float *asc,
                                                          volatile unsigned *go, unsigned want, float *out, volatile unsigned *done) {
    // saq is 16-byte aligned (wired in devstep) so clang/nvcc emit ld.shared.v4 on it.
    __shared__ __align__(16) signed char saq[TL_NG * 128];
    __shared__ int ssum[2 * TL_NG];
    __shared__ float ssc[2 * TL_NG];
    __shared__ unsigned sid[32];
    __shared__ uint4 tile[2 * TL_NG * 24];
    __shared__ unsigned short sws[2 * TL_NG * 8];
    __shared__ float term[2][8][2][TL_NG + 1];
    unsigned tid = threadIdx.x, nrt = rows / 8, per = (nrt + 1) / 2, items = nexp * per;
    unsigned tbytes = ng * 384 / 16; // uint4 a row tile
    if (go && tid == 0)
        while (*go != want) {}
    __syncthreads();
    if (tid < ng * 8) ((uint4 *)saq)[tid] = __ldcv((const uint4 *)aq + tid);
    if (tid < 2 * ng) ssum[tid] = __ldcv(asum + tid), ssc[tid] = __ldcv(asc + tid);
    if (tid < nexp) sid[tid] = ids[tid];
    __syncthreads();
    uint4 v[3], wv = make_uint4(0, 0, 0, 0);
    unsigned it = blockIdx.x;
#define TL_FETCH(i)                                                                                         \
    do {                                                                                                    \
        unsigned e_ = sid[(i) / per], rt_ = ((i) % per) * 2, nt_ = min(2u, nrt - rt_);                     \
        const uint4 *tp_ = (const uint4 *)(planes + e_ * pstride + (size_t)rt_ * ng * 384);                 \
        for (int j = 0; j < 3; j++) v[j] = tid + 256 * j < nt_ * tbytes ? tp_[tid + 256 * j] : make_uint4(0, 0, 0, 0); \
        if (tid < nt_ * ng) wv = ((const uint4 *)(scales + e_ * sstride + (size_t)rt_ * ng * 8))[tid];       \
    } while (0)
    if (it < items) TL_FETCH(it);
    for (; it < items; it += gridDim.x) {
        for (int j = 0; j < 3; j++) tile[tid + 256 * j] = v[j];
        if (tid < 2 * ng) ((uint4 *)sws)[tid] = wv;
        __syncthreads();
        if (it + gridDim.x < items) TL_FETCH(it + gridDim.x);
        unsigned rt0 = (it % per) * 2, nt = min(2u, nrt - rt0);
        for (unsigned q = tid; q < nt * ng * 16; q += 256) { // (t, g, rr, h)
            unsigned h = q & 1, rr = (q >> 1) & 7, g = (q >> 4) % ng, t = (q >> 4) / ng, half = rr >> 2, lr = rr & 3;
            const unsigned char *tb = (const unsigned char *)tile + (t * ng + g) * 384;
            int d0 = 0, d1 = 0, d2 = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                unsigned st = h * 8 + k;
                const unsigned char *sub = tb + st * 24 + half * 12;
                const int *a = (const int *)(saq + g * 128 + st * 8);
                unsigned p0 = sub[lr], p1 = sub[4 + lr], p2 = sub[8 + lr];
                d0 = __dp4a((int)tlSpread(p0 & 15), a[0], __dp4a((int)tlSpread(p0 >> 4), a[1], d0));
                d1 = __dp4a((int)tlSpread(p1 & 15), a[0], __dp4a((int)tlSpread(p1 >> 4), a[1], d1));
                d2 = __dp4a((int)tlSpread(p2 & 15), a[0], __dp4a((int)tlSpread(p2 >> 4), a[1], d2));
            }
            float ws = __half2float(__ushort_as_half(sws[(t * ng + g) * 8 + rr]));
            float tt = __fsub_rn(__int2float_rn(d0 + 2 * d1 + 4 * d2), __fmul_rn(3.5f, __int2float_rn(ssum[2 * g + h])));
            term[t][rr][h][g] = __fmul_rn(__fmul_rn(ssc[2 * g + h], ws), tt);
        }
        __syncthreads();
        if (tid < 32) {
            unsigned h = tid & 1, rr = (tid >> 1) & 7, t = tid >> 4;
            float acc = 0.f;
            if (t < nt)
                for (unsigned g = 0; g < ng; g++) acc = __fadd_rn(acc, term[t][rr][h][g]);
            float o = __shfl_down_sync(0xffffffffu, acc, 1);
            if (h == 0 && t < nt) out[(size_t)(it / per) * rows + (rt0 + t) * 8 + rr] = __fadd_rn(acc, o);
        }
        __syncthreads();
    }
#undef TL_FETCH
    if (tid < 32) __threadfence_system();
    __syncthreads();
    if (tid == 0 && atomicAdd(&tl_count, 1u) == gridDim.x - 1) { // the last block
        tl_count = 0;
        __threadfence_system();
        if (done) *done = want;
    }
}

// ---- DFlash2 block drafter (src/engine/dflash.zig) ----
// The forward follows llama.cpp's src/models/dflash.cpp and dflash2.cpp
// (MIT License, Copyright (c) 2023-2026 The ggml authors).

// DFlash2's grouped conv over a block's rows (llama.cpp build_dflash2_conv), side `side` of a
// layer's pair: out[r][c] (+)= sum over taps t <= r % B of (base[side][t][c] +
// dyn[r][side][t][c / group]) * x[r - t][c]. dyn rows are [2][K][H / group] (ds floats apart).
extern "C" __global__ void k_df_conv(const float *x, const float *dyn, const float *base, float *out, unsigned H, unsigned group,
                                     unsigned K, unsigned B, unsigned n, unsigned side, unsigned ds, unsigned accum) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * n) return;
    unsigned r = i / H, c = i % H, G = H / group, g = c / group, pb = r % B;
    const float *dr = dyn + (size_t)r * ds + side * K * G;
    float acc = 0.f;
    for (unsigned t = 0; t < K && t <= pb; t++)
        acc += (base[(side * K + t) * H + c] + dr[t * G + g]) * x[(size_t)(r - t) * H + c];
    if (accum) out[i] += acc;
    else out[i] = acc;
}

// NeoX rope in place, a block per (row, head) and a thread per pair: row r at position pos0 + r,
// heads hd apart, rows `stride` floats apart; angle (pos0 + r) * theta^(-2i / hd).
extern "C" __global__ void k_df_rope(float *x, unsigned stride, unsigned hd, unsigned pos0, float log_theta) {
    unsigned r = blockIdx.x, h = blockIdx.y, i = threadIdx.x, half = hd / 2;
    if (i >= half) return;
    float *v = x + (size_t)r * stride + h * hd;
    float ang = (float)(pos0 + r) * expf(-(float)(2 * i) / (float)hd * log_theta), s, c;
    sincosf(ang, &s, &c);
    float a = v[i], b = v[i + half];
    v[i] = a * c - b * s;
    v[i + half] = a * s + b * c;
}

// n rows of d floats (rows `stride` apart) into a ring of `slots` rows at (pos0 + r) % slots.
extern "C" __global__ void k_df_ring(const float *src, unsigned stride, float *ring, unsigned d, unsigned slots, unsigned pos0, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d * n) return;
    unsigned r = i / d, j = i % d;
    ring[(size_t)((pos0 + r) % slots) * d + j] = src[(size_t)r * stride + j];
}

// Block attention, a block of hd threads (<= 128) per (block row r, query head h): the context
// at positions lo..p-1 from the ring (slot pos % slots; with the window, past p + r - win),
// then the block's keys 0..r (all B rows if not causal). Scores in dynamic shared memory.
extern "C" __global__ void __launch_bounds__(128) k_df_attn(const float *q, const float *kb, const float *vb, const float *kr, const float *vr,
                                                           float *out, unsigned heads, unsigned kvh, unsigned hd, unsigned p, unsigned lo,
                                                           unsigned slots, unsigned win, unsigned B, unsigned causal, float scale) {
    extern __shared__ float sc[];
    __shared__ float qs[128];
    unsigned r = blockIdx.x, h = blockIdx.y, t = threadIdx.x, g = h / (heads / kvh), kvd = kvh * hd;
    qs[t] = q[(size_t)r * heads * hd + h * hd + t];
    unsigned c0 = lo;
    if (win > 0 && p + r + 1 > win && p + r + 1 - win > c0) c0 = p + r + 1 - win;
    unsigned nc = p > c0 ? p - c0 : 0, nb = causal ? r + 1 : B, nk = nc + nb;
    __syncthreads();
    float mx = -INFINITY;
    for (unsigned j = t; j < nk; j += blockDim.x) {
        const float *k = j < nc ? kr + (size_t)((c0 + j) % slots) * kvd + g * hd : kb + (size_t)(j - nc) * kvd + g * hd;
        float s = 0.f;
        for (unsigned d = 0; d < hd; d++) s += qs[d] * k[d];
        s *= scale;
        sc[j] = s;
        mx = fmaxf(mx, s);
    }
    // block max, then block sum (blockSum syncs)
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, o));
    if ((t & 31) == 0) red[t / 32] = mx;
    __syncthreads();
    if (t == 0) {
        float m = red[0];
        for (unsigned w = 1; w < (blockDim.x + 31) / 32; w++) m = fmaxf(m, red[w]);
        red[0] = m;
    }
    __syncthreads();
    mx = red[0];
    float sum = 0.f;
    for (unsigned j = t; j < nk; j += blockDim.x) {
        float e = expf(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    sum = blockSum(sum);
    float acc = 0.f;
    for (unsigned j = 0; j < nk; j++) {
        const float *v = j < nc ? vr + (size_t)((c0 + j) % slots) * kvd + g * hd : vb + (size_t)(j - nc) * kvd + g * hd;
        acc += sc[j] * v[t];
    }
    out[(size_t)r * heads * hd + h * hd + t] = acc / sum;
}

// Top-K of each row of x [n][V] in nb chunks (grid nb x n, 256 threads): each thread keeps the
// best K (K <= 32) of its strided share, then the block picks the chunk's K in K rounds. Ties go
// to the lower id. vals/ids [n][nb][K].
extern "C" __global__ void __launch_bounds__(256) k_df_topk(const float *x, unsigned V, unsigned K, float *vals, unsigned *ids) {
    __shared__ float bv[256];
    __shared__ unsigned bi[256], bt[256];
    float tv[32];
    unsigned ti[32];
    for (unsigned k = 0; k < K; k++) tv[k] = -INFINITY, ti[k] = 0xffffffffu;
    unsigned nb = gridDim.x, chunk = (V + nb - 1) / nb, a = blockIdx.x * chunk, b = min(V, a + chunk);
    const float *row = x + (size_t)blockIdx.y * V;
    for (unsigned j = a + threadIdx.x; j < b; j += blockDim.x) {
        float v = row[j];
        if (!(v > tv[K - 1] || (v == tv[K - 1] && j < ti[K - 1]))) continue;
        unsigned k = K - 1;
        while (k > 0 && (v > tv[k - 1] || (v == tv[k - 1] && j < ti[k - 1]))) {
            tv[k] = tv[k - 1], ti[k] = ti[k - 1];
            k--;
        }
        tv[k] = v, ti[k] = j;
    }
    unsigned head = 0; // the next of this thread's list not taken yet
    for (unsigned k = 0; k < K; k++) {
        bv[threadIdx.x] = head < K ? tv[head] : -INFINITY;
        bi[threadIdx.x] = head < K ? ti[head] : 0xffffffffu;
        bt[threadIdx.x] = threadIdx.x;
        __syncthreads();
        for (unsigned s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                unsigned o = threadIdx.x + s;
                if (bv[o] > bv[threadIdx.x] || (bv[o] == bv[threadIdx.x] && bi[o] < bi[threadIdx.x]))
                    bv[threadIdx.x] = bv[o], bi[threadIdx.x] = bi[o], bt[threadIdx.x] = bt[o];
            }
            __syncthreads();
        }
        size_t at = ((size_t)blockIdx.y * nb + blockIdx.x) * K + k;
        if (threadIdx.x == 0) vals[at] = bv[0], ids[at] = bi[0];
        if (bt[0] == threadIdx.x) head++;
        __syncthreads();
    }
}

// PLE core for one token (ple.zig core()), one block per stream s (grid = hc), blockDim 1024.
// streams [hc*H]: residual streams, updated in place. key [hc*H]: the token's key, overwritten.
// value [H]: the token's value. key1p, query1p, conv1p [hc*H]: effective norm weights (1+w).
// convw [hc*H*K]: depthwise taps, channel ch's tap k at ch*K+k (tap K-1 is the current frame).
// scratch [hc*H]: working buffer. ring [frames*hc*H]: conv history, frame pos is written.
// pos: the ring frame this token writes (the caller's position before the token). frames: ring
// length in frames. H: hidden size. hc: streams. K: conv taps. dil: conv dilation. eps: rms eps.
// The ring position is not advanced here; the caller does that.
__device__ __forceinline__ void ple_core_impl(float *streams, float *key, const float *value, const float *key1p, const float *query1p, const float *conv1p, const float *convw, float *scratch, float *ring, unsigned pos, unsigned frames, unsigned H, unsigned hc, unsigned K, unsigned dil, float eps) {
    const unsigned s = blockIdx.x;
    const unsigned base = s * H;
    const unsigned H4 = H * hc;
    if (H <= 2048 && blockDim.x == 1024) {
        const unsigned i0 = threadIdx.x, i1 = threadIdx.x + 1024;
        const float k0 = i0 < H ? key[base + i0] : 0.f;
        const float k1 = i1 < H ? key[base + i1] : 0.f;
        const float q0 = i0 < H ? streams[base + i0] : 0.f;
        const float q1 = i1 < H ? streams[base + i1] : 0.f;
        const float inv_k = 1.0f / sqrtf(blockSum(k0 * k0 + k1 * k1) / (float)H + eps);
        const float inv_q = 1.0f / sqrtf(blockSum(q0 * q0 + q1 * q1) / (float)H + eps);
        const float kn0 = i0 < H ? k0 * inv_k * key1p[base + i0] : 0.f;
        const float kn1 = i1 < H ? k1 * inv_k * key1p[base + i1] : 0.f;
        const float qn0 = i0 < H ? q0 * inv_q * query1p[base + i0] : 0.f;
        const float qn1 = i1 < H ? q1 * inv_q * query1p[base + i1] : 0.f;
        float gate = blockSum(kn0 * qn0 + kn1 * qn1) * (1.0f / sqrtf((float)H));
        const float mag = sqrtf(fmaxf(fabsf(gate), 1e-6f));
        gate = gate > 0.f ? mag : (gate < 0.f ? -mag : 0.f);
        const float sg = 1.0f / (1.0f + expf(-gate));
        const float gv0 = i0 < H ? sg * value[i0] : 0.f;
        const float gv1 = i1 < H ? sg * value[i1] : 0.f;
        const float inv_c = 1.0f / sqrtf(blockSum(gv0 * gv0 + gv1 * gv1) / (float)H + eps);
        if (i0 < H) {
            const unsigned ch = base + i0;
            const float c0 = gv0 * inv_c * conv1p[ch];
            float acc = convw[ch * K + K - 1] * c0;
            for (unsigned k = 0; k + 1 < K; k++) {
                const unsigned age = (K - 1 - k) * dil;
                const unsigned slot = (pos + frames - age) % frames;
                acc += convw[ch * K + k] * ring[(size_t)slot * H4 + ch];
            }
            const float sil = acc * (1.0f / (1.0f + expf(-acc)));
            streams[ch] = q0 + gv0 + sil;
            ring[(size_t)pos * H4 + ch] = c0;
        }
        if (i1 < H) {
            const unsigned ch = base + i1;
            const float c1 = gv1 * inv_c * conv1p[ch];
            float acc = convw[ch * K + K - 1] * c1;
            for (unsigned k = 0; k + 1 < K; k++) {
                const unsigned age = (K - 1 - k) * dil;
                const unsigned slot = (pos + frames - age) % frames;
                acc += convw[ch * K + k] * ring[(size_t)slot * H4 + ch];
            }
            const float sil = acc * (1.0f / (1.0f + expf(-acc)));
            streams[ch] = q1 + gv1 + sil;
            ring[(size_t)pos * H4 + ch] = c1;
        }
        return;
    }
    float ss = 0.f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) ss += key[base + i] * key[base + i];
    float inv = 1.0f / sqrtf(blockSum(ss) / (float)H + eps);
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) key[base + i] = key[base + i] * inv * key1p[base + i];

    ss = 0.f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) ss += streams[base + i] * streams[base + i];
    inv = 1.0f / sqrtf(blockSum(ss) / (float)H + eps);
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) scratch[base + i] = streams[base + i] * inv * query1p[base + i];

    float d = 0.f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) d += key[base + i] * scratch[base + i];
    float gate = blockSum(d) * (1.0f / sqrtf((float)H));
    float mag = sqrtf(fmaxf(fabsf(gate), 1e-6f));
    gate = gate > 0.f ? mag : (gate < 0.f ? -mag : 0.f);
    float sg = 1.0f / (1.0f + expf(-gate));
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) key[base + i] = sg * value[i];

    ss = 0.f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) ss += key[base + i] * key[base + i];
    inv = 1.0f / sqrtf(blockSum(ss) / (float)H + eps);
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) scratch[base + i] = key[base + i] * inv * conv1p[base + i];

    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) {
        const unsigned ch = base + i;
        float acc = convw[ch * K + K - 1] * scratch[ch];
        for (unsigned k = 0; k + 1 < K; k++) {
            const unsigned age = (K - 1 - k) * dil;
            const unsigned slot = (pos + frames - age) % frames;
            acc += convw[ch * K + k] * ring[(size_t)slot * H4 + ch];
        }
        const float sil = acc * (1.0f / (1.0f + expf(-acc)));
        streams[ch] += key[ch] + sil;
        ring[(size_t)pos * H4 + ch] = scratch[ch];
    }
}

extern "C" __global__ void __launch_bounds__(1024) k_ple_core(float *streams, float *key, const float *value, const float *key1p, const float *query1p, const float *conv1p, const float *convw, float *scratch, float *ring, unsigned pos, unsigned frames, unsigned H, unsigned hc, unsigned K, unsigned dil, float eps) {
    ple_core_impl(streams, key, value, key1p, query1p, conv1p, convw, scratch, ring, pos, frames, H, hc, K, dil, eps);
}

// Same as k_ple_core, reading ring position from device memory so CUDA graphs stay unbroken.
extern "C" __global__ void __launch_bounds__(1024) k_ple_core_p(float *streams, float *key, const float *value, const float *key1p, const float *query1p, const float *conv1p, const float *convw, float *scratch, float *ring, const unsigned *pos_ptr, unsigned frames, unsigned H, unsigned hc, unsigned K, unsigned dil, float eps) {
    ple_core_impl(streams, key, value, key1p, query1p, conv1p, convw, scratch, ring, pos_ptr[0], frames, H, hc, K, dil, eps);
}

// Batched PLE norms + gated value + conv-in norm for n tokens (prefill_dev.zig).
// Grid (n, hc), block 256: keeps H <= 2048 values in registers (8 floats/thread).
extern "C" __global__ void __launch_bounds__(256) k_ple_norms_n(const float *streams, float *key, const float *value,
                                                                const float *key1p, const float *query1p, const float *conv1p,
                                                                float *cin, unsigned H, unsigned hc, float eps) {
    const unsigned t = blockIdx.x, s = blockIdx.y;
    const size_t H4 = (size_t)H * hc;
    const size_t base = (size_t)t * H4 + (size_t)s * H;
    const size_t woff = (size_t)s * H;
    const size_t voff = (size_t)t * H;
    if (H <= 2048) {
        float kv[8], qv[8];
        float ssk = 0.f, ssq = 0.f;
#pragma unroll
        for (unsigned e = 0; e < 8; e++) {
            unsigned i = threadIdx.x + 256 * e;
            float k = i < H ? key[base + i] : 0.f;
            float q = i < H ? streams[base + i] : 0.f;
            kv[e] = k;
            qv[e] = q;
            ssk += k * k;
            ssq += q * q;
        }
        float inv_k = 1.f / sqrtf(blockSum(ssk) / (float)H + eps);
        float inv_q = 1.f / sqrtf(blockSum(ssq) / (float)H + eps);
        float d = 0.f;
#pragma unroll
        for (unsigned e = 0; e < 8; e++) {
            unsigned i = threadIdx.x + 256 * e;
            if (i < H) d += (kv[e] * inv_k * key1p[woff + i]) * (qv[e] * inv_q * query1p[woff + i]);
        }
        float gate = blockSum(d) * (1.f / sqrtf((float)H));
        float mag = sqrtf(fmaxf(fabsf(gate), 1e-6f));
        gate = gate > 0.f ? mag : (gate < 0.f ? -mag : 0.f);
        float sg = 1.f / (1.f + expf(-gate));
        float ssv = 0.f;
#pragma unroll
        for (unsigned e = 0; e < 8; e++) {
            unsigned i = threadIdx.x + 256 * e;
            float v = i < H ? sg * value[voff + i] : 0.f;
            kv[e] = v;
            if (i < H) key[base + i] = v;
            ssv += v * v;
        }
        float inv_c = 1.f / sqrtf(blockSum(ssv) / (float)H + eps);
#pragma unroll
        for (unsigned e = 0; e < 8; e++) {
            unsigned i = threadIdx.x + 256 * e;
            if (i < H) cin[base + i] = kv[e] * inv_c * conv1p[woff + i];
        }
        return;
    }
    float ssk = 0.f, ssq = 0.f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) {
        float k = key[base + i], q = streams[base + i];
        ssk += k * k;
        ssq += q * q;
    }
    float inv_k = 1.f / sqrtf(blockSum(ssk) / (float)H + eps);
    float inv_q = 1.f / sqrtf(blockSum(ssq) / (float)H + eps);
    float d = 0.f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x)
        d += (key[base + i] * inv_k * key1p[woff + i]) * (streams[base + i] * inv_q * query1p[woff + i]);
    float gate = blockSum(d) * (1.f / sqrtf((float)H));
    float mag = sqrtf(fmaxf(fabsf(gate), 1e-6f));
    gate = gate > 0.f ? mag : (gate < 0.f ? -mag : 0.f);
    float sg = 1.f / (1.f + expf(-gate));
    float ssv = 0.f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) {
        float v = sg * value[voff + i];
        key[base + i] = v;
        ssv += v * v;
    }
    float inv_c = 1.f / sqrtf(blockSum(ssv) / (float)H + eps);
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) cin[base + i] = key[base + i] * inv_c * conv1p[woff + i];
}

// Batched PLE causal depthwise conv + residual add into streams for n tokens (8 tokens/CTA caches convw in registers).
extern "C" __global__ void __launch_bounds__(256) k_ple_conv_n(float *streams, const float *key, const float *cin,
                                                               const float *convw, const float *ring, unsigned next0,
                                                               unsigned frames, unsigned H4, unsigned K, unsigned dil, unsigned n) {
    const unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= H4) return;
    const unsigned t0 = blockIdx.y * 8;
    const unsigned t1 = t0 + 8 < n ? t0 + 8 : n;
    float w[16];
    const float *cw = convw + (size_t)ch * K;
    for (unsigned k = 0; k < K; k++) w[k] = cw[k];
    for (unsigned t = t0; t < t1; t++) {
        const size_t idx = (size_t)t * H4 + ch;
        float acc = w[K - 1] * cin[idx];
        for (unsigned k = 0; k + 1 < K; k++) {
            const unsigned age = (K - 1 - k) * dil;
            const float v = age <= t
                ? cin[(size_t)(t - age) * H4 + ch]
                : ring[(size_t)(((next0 + t) % frames + frames - age) % frames) * H4 + ch];
            acc += w[k] * v;
        }
        streams[idx] += key[idx] + acc * (1.f / (1.f + expf(-acc)));
    }
}

// Advance resident VRAM PLE ring with the last min(n, frames) rows of cin.
// grid = ((H4 + 255) / 256, min(n, frames), 1), block = (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) k_ple_ring_n(const float *cin, float *ring, unsigned next0,
                                                               unsigned frames, unsigned H4, unsigned n) {
    const unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= H4) return;
    const unsigned keep = n < frames ? n : frames;
    const unsigned t = (n - keep) + blockIdx.y;
    const unsigned slot = (next0 + t) % frames;
    ring[(size_t)slot * H4 + ch] = cin[(size_t)t * H4 + ch];
}

// Expand compact BF16 embeddings [n][H] to F32 hc streams [n][hc][H] in VRAM.
extern "C" __global__ void __launch_bounds__(256) k_embed_bf16_expand(const unsigned short *src, float *streams,
                                                                      unsigned H, unsigned hc, unsigned n) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t = blockIdx.y;
    if (j >= H || t >= n) return;
    unsigned u = (unsigned)src[(size_t)t * H + j] << 16;
    float v = __uint_as_float(u);
    float *dst = streams + (size_t)t * hc * H + j;
    for (unsigned s = 0; s < hc; s++) dst[(size_t)s * H] = v;
}

// Expand compact F32 embeddings [n][H] to hc streams [n][hc][H] in VRAM.
extern "C" __global__ void __launch_bounds__(256) k_embed_f32_expand(const float *src, float *streams,
                                                                     unsigned H, unsigned hc, unsigned n) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t = blockIdx.y;
    if (j >= H || t >= n) return;
    float v = src[(size_t)t * H + j];
    float *dst = streams + (size_t)t * hc * H + j;
    for (unsigned s = 0; s < hc; s++) dst[(size_t)s * H] = v;
}
