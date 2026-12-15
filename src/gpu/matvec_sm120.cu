// Kernels for compute 12.0+ (Blackwell): zero-atomic decode hyper-mix, 256-bit streaming
// prefill inject/norm/quant and expert sum, XOR-swizzled dynamic-smem Tensor Core GEMMs
// (q8/q4/q6), 3-stage 64-token expert tiles, and double-buffered 64-token fused GDN state.
// Every kernel fits 100 KB/SM Blackwell occupancy (<= 48 KB for 2 CTAs/SM) with zero spills.
// Loaded beside matvec_sm80.ptx on cc >= 12.0 (gpu.zig); rebuild with `zig build ptx`.
#include <cuda_fp16.h>

__device__ __forceinline__ size_t q8RowBytes120(unsigned cols) { return ((size_t)cols + cols / 32 + 15) & ~(size_t)15; }
__device__ __forceinline__ size_t q4RowBytes120(unsigned cols) { return ((size_t)cols / 2 + cols / 32 + 15) & ~(size_t)15; }
__device__ __forceinline__ size_t q6RowBytes120(unsigned cols) { return ((size_t)cols / 4 * 3 + cols / 32 + 15) & ~(size_t)15; }

// 256-bit / 128-bit streaming global load/store primitives (PTX ISA 8.8+, compute_120)
__device__ __forceinline__ void ld256_ev(const void *p, unsigned r[8]) {
    asm volatile("ld.global.nc.L1::evict_first.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                 : "l"(p));
}
__device__ __forceinline__ void ld256_ca(const void *p, unsigned r[8]) {
    asm volatile("ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                 : "l"(p));
}
__device__ __forceinline__ void st256_na(void *p, const unsigned r[8]) {
    asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(p), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]));
}
__device__ __forceinline__ void st256_wb(void *p, const unsigned r[8]) {
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(p), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]));
}
__device__ __forceinline__ int4 ld128_ev(const void *p) {
    unsigned r0, r1, r2, r3;
    asm volatile("ld.global.nc.L1::evict_first.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(p));
    return make_int4((int)r0, (int)r1, (int)r2, (int)r3);
}

extern __shared__ __align__(16) unsigned char g_smem[];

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
__device__ __forceinline__ float i2f(int i) { return __int_as_float(i + 0x4B400000) - 12582912.f; }
__device__ __forceinline__ float sigm120(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf120(float x) { return x * sigm120(x); }
__device__ __forceinline__ float warpSum120(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ unsigned swz64(unsigned r, unsigned c16) {
    return (r << 6) + ((c16 ^ ((r >> 1) & 3u)) << 4);
}
__device__ __forceinline__ unsigned q4NibDecode120(unsigned w, unsigned sh) {
    return (((w >> sh) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
}
__device__ __forceinline__ unsigned q6Decode4(unsigned u) {
    unsigned c0 = ((unsigned)(((int)(u << 26)) >> 26) & 0xffu);
    unsigned c1 = ((unsigned)(((int)(u << 20)) >> 26) & 0xffu) << 8;
    unsigned c2 = ((unsigned)(((int)(u << 14)) >> 26) & 0xffu) << 16;
    unsigned c3 = ((unsigned)(((int)(u << 8)) >> 26) & 0xffu) << 24;
    return c0 | c1 | c2 | c3;
}

// Zero-atomic fused hyper-up+mix+quant (1 block per 64-element group, 512 threads = 32 x 16):
// eliminates __threadfence, atomicAdd, and L2 reload completely; quantizes directly from smem.
extern "C" __global__ void __launch_bounds__(512, 2) k_hc_up_mix1_120(const unsigned char *w, const float *r, const float *normed, float *out,
                                                                      signed char *xq, float *xs, unsigned *cnt, unsigned H, float inv_hc) {
    (void)cnt;
    __shared__ __align__(16) signed char sq[256];
    __shared__ float ss[4];
    __shared__ float sh_out[64];
    constexpr size_t RB = (256 + 256 / 32 + 15) & ~15u;
    const unsigned t = threadIdx.x & 15u, rr = threadIdx.x >> 4; // rr in 0..31 (2 passes -> 64 rows)
    const unsigned grp = blockIdx.x, base = grp * 64u;
    if (threadIdx.x < 128u) {
        unsigned lane = threadIdx.x & 31u, b0 = (threadIdx.x >> 5) * 64u;
        float a = siluf120(r[b0 + lane] * inv_hc), b = siluf120(r[b0 + 32u + lane] * inv_hc);
        float m = fmaxf(fabsf(a), fabsf(b));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float iv = m > 0.f ? 127.f / m : 0.f;
        sq[b0 + lane] = (signed char)__float2int_rn(a * iv);
        sq[b0 + 32u + lane] = (signed char)__float2int_rn(b * iv);
        if (lane == 0) ss[b0 >> 6] = m / 127.f;
    }
    int4 v0[4], v1[4];
    float s0[4], s1[4], nv0[4], nv1[4];
#pragma unroll
    for (unsigned k = 0; k < 4; k++) {
        const unsigned char *row0 = w + (size_t)(k * H + base + rr) * RB;
        const unsigned char *row1 = w + (size_t)(k * H + base + 32u + rr) * RB;
        v0[k] = ld128_ev(((const int4 *)row0) + t);
        v1[k] = ld128_ev(((const int4 *)row1) + t);
        s0[k] = __half2float(((const __half *)(row0 + 256u))[t >> 2]);
        s1[k] = __half2float(((const __half *)(row1 + 256u))[t >> 2]);
        if (t == 0) {
            nv0[k] = normed[k * H + base + rr];
            nv1[k] = normed[k * H + base + 32u + rr];
        }
    }
    __syncthreads();
    const int4 a = ((const int4 *)sq)[t];
    const float sx = ss[t >> 2];
    float acc0[4], acc1[4];
#pragma unroll
    for (unsigned k = 0; k < 4; k++) {
        int d0 = __dp4a(v0[k].x, a.x, 0);
        d0 = __dp4a(v0[k].y, a.y, d0);
        d0 = __dp4a(v0[k].z, a.z, d0);
        d0 = __dp4a(v0[k].w, a.w, d0);
        acc0[k] = __fmul_rn(__fmul_rn(s0[k], sx), (float)d0);
        int d1 = __dp4a(v1[k].x, a.x, 0);
        d1 = __dp4a(v1[k].y, a.y, d1);
        d1 = __dp4a(v1[k].z, a.z, d1);
        d1 = __dp4a(v1[k].w, a.w, d1);
        acc1[k] = __fmul_rn(__fmul_rn(s1[k], sx), (float)d1);
    }
    for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            acc0[k] = __fadd_rn(acc0[k], __shfl_down_sync(0xffffffffu, acc0[k], o));
            acc1[k] = __fadd_rn(acc1[k], __shfl_down_sync(0xffffffffu, acc1[k], o));
        }
    }
    if (t == 0) {
        float m0 = 0.f, m1 = 0.f;
#pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            m0 = __fmaf_rn(sigm120(acc0[k]), nv0[k], m0);
            m1 = __fmaf_rn(sigm120(acc1[k]), nv1[k], m1);
        }
        float y0 = m0 * 0.25f, y1 = m1 * 0.25f;
        out[base + rr] = y0;
        out[base + 32u + rr] = y1;
        sh_out[rr] = y0;
        sh_out[32u + rr] = y1;
    }
    __syncthreads();
    if (threadIdx.x < 32u) {
        unsigned lane = threadIdx.x;
        float a0 = sh_out[lane], b0 = sh_out[32u + lane];
        float m = fmaxf(fabsf(a0), fabsf(b0));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float iv = m > 0.f ? 127.f / m : 0.f;
        xq[base + lane] = (signed char)__float2int_rn(a0 * iv);
        xq[base + 32u + lane] = (signed char)__float2int_rn(b0 * iv);
        if (lane == 0) xs[grp] = m / 127.f;
    }
}

// ---- 256-bit streaming prefill inject + RMSNorm + int8 quant (hc=4, H=2048) ----
// Keeps v[4][8] in registers (128 B smem vs 32.9 KB sv_sm) -> higher occupancy & zero smem traffic.

extern "C" __global__ void __launch_bounds__(256, 3) k_inject_rms_q4_120(float *streams, const float *y, const float *shy, const float *scale,
                                                                         const float *inj, const float *w, float *out, signed char *xq,
                                                                         float *xs, float eps) {
    __shared__ float part[4][8];
    unsigned t = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31u;
    unsigned col = tid * 8u;
    unsigned dy_u[8];
    ld256_ev(y + (size_t)t * 2048u + col, dy_u);
    float d[8];
#pragma unroll
    for (int i = 0; i < 8; i++) d[i] = __uint_as_float(dy_u[i]);
    if (shy) {
        unsigned sy_u[8];
        ld256_ev(shy + (size_t)t * 2048u + col, sy_u);
        float sg = sigm120(scale[t]);
#pragma unroll
        for (int i = 0; i < 8; i++) d[i] += sg * __uint_as_float(sy_u[i]);
    }
    const float *in = inj + (size_t)t * 4u;
    float v[4][8];
#pragma unroll
    for (unsigned s = 0; s < 4; s++) {
        size_t o = ((size_t)t * 4u + s) * 2048u;
        float *g = streams + o + col;
        float f = in[s];
        unsigned vu[8];
        ld256_ev(g, vu);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float val = __uint_as_float(vu[i]) + f * d[i];
            v[s][i] = val;
            vu[i] = __float_as_uint(val);
            ss += val * val;
        }
        st256_na(g, vu);
        ss = warpSum120(ss);
        if (lane == 0) part[s][wp] = ss;
    }
    __syncthreads();
#pragma unroll
    for (unsigned s = 0; s < 4; s++) {
        size_t o = ((size_t)t * 4u + s) * 2048u;
        float tot = part[s][0] + part[s][1] + part[s][2] + part[s][3] +
                    part[s][4] + part[s][5] + part[s][6] + part[s][7];
        float inv = rsqrtf(tot * (1.f / 2048.f) + eps);
        unsigned wu[8];
        ld256_ca(w + (size_t)s * 2048u + col, wu);
        float a[8];
        unsigned au[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            a[i] = v[s][i] * inv * __uint_as_float(wu[i]);
            au[i] = __float_as_uint(a[i]);
        }
        st256_wb(out + o + col, au);
        float m = fmaxf(fmaxf(fmaxf(fabsf(a[0]), fabsf(a[1])), fmaxf(fabsf(a[2]), fabsf(a[3]))),
                        fmaxf(fmaxf(fabsf(a[4]), fabsf(a[5])), fmaxf(fabsf(a[6]), fabsf(a[7]))));
#pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, sh));
        float iv = m > 0.f ? 127.f / m : 0.f;
        unsigned q0 = ((unsigned)(signed char)__float2int_rn(a[0] * iv) & 0xffu) |
                      (((unsigned)(signed char)__float2int_rn(a[1] * iv) & 0xffu) << 8) |
                      (((unsigned)(signed char)__float2int_rn(a[2] * iv) & 0xffu) << 16) |
                      (((unsigned)(signed char)__float2int_rn(a[3] * iv) & 0xffu) << 24);
        unsigned q1 = ((unsigned)(signed char)__float2int_rn(a[4] * iv) & 0xffu) |
                      (((unsigned)(signed char)__float2int_rn(a[5] * iv) & 0xffu) << 8) |
                      (((unsigned)(signed char)__float2int_rn(a[6] * iv) & 0xffu) << 16) |
                      (((unsigned)(signed char)__float2int_rn(a[7] * iv) & 0xffu) << 24);
        *(uint2 *)(xq + o + col) = make_uint2(q0, q1);
        if ((lane & 7u) == 0) xs[(o + col) >> 6] = m / 127.f;
    }
}

// ---- 256-bit streaming expert weighted sum (bit-identical to k_xpf_sum) ----

extern "C" __global__ void __launch_bounds__(256, 4) k_xpf_sum_120(const float *yk, const float *w, const unsigned *inv,
                                                                   float *y, unsigned H, unsigned k, unsigned n, unsigned acc) {
    __shared__ unsigned sinv[64];
    __shared__ float sw[64];
    unsigned t = blockIdx.x, tid = threadIdx.x;
    if (t >= n) return;
    if (tid < k) {
        sinv[tid] = inv[(size_t)t * k + tid];
        sw[tid] = w[(size_t)t * k + tid];
    }
    __syncthreads();
    unsigned j = (blockIdx.y * 256u + tid) * 8u;
    if (j >= H) return;
    float s[8];
    if (acc) {
        unsigned yu[8];
        ld256_ev(y + (size_t)t * H + j, yu);
#pragma unroll
        for (int e = 0; e < 8; e++) s[e] = __uint_as_float(yu[e]);
    } else {
#pragma unroll
        for (int e = 0; e < 8; e++) s[e] = 0.f;
    }
    for (unsigned q = 0; q < k; q++) {
        unsigned p = sinv[q];
        if (p != 0xffffffffu) {
            unsigned r[8];
            ld256_ev(yk + (size_t)p * H + j, r);
            float wq = sw[q];
#pragma unroll
            for (int e = 0; e < 8; e++) s[e] += wq * __uint_as_float(r[e]);
        }
    }
    unsigned outu[8];
#pragma unroll
    for (int e = 0; e < 8; e++) outu[e] = __float_as_uint(s[e]);
    st256_wb(y + (size_t)t * H + j, outu);
}

// ---- Deeper-pipeline XOR-swizzled int8 / q4 / q6 Tensor Core GEMMs (dynamic smem) ----

template <int BM, int BN, int ST, int WMN>
__device__ __forceinline__ void gemm120_q8(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                           unsigned rows, unsigned cols, unsigned n) {
    constexpr int WM = BM / WMN, WN = BN / (8 / WMN), MI = WM / 16, NJ = WN / 8;
    constexpr unsigned GR = 8;
    signed char *sW = (signed char *)g_smem; // [ST][BM * 64]
    signed char *sX = sW + ST * BM * 64;     // [ST][BN * 64]
    unsigned *sws = (unsigned *)(sX + ST * BN * 64); // [ST][BM]
    float *sxs = (float *)(sws + ST * BM);           // [ST][BN]
    unsigned tid = threadIdx.x, lane = tid & 31u, wp = tid >> 5;
    unsigned nr = (rows + BM - 1) / BM, nt = (n + BN - 1) / BN, pid = blockIdx.x;
    unsigned grp = pid / (GR * nt), fr = grp * GR, gs = min(GR, nr - fr), in = pid - grp * GR * nt;
    unsigned r0 = (fr + in % gs) * BM, t0 = in / gs * BN;
    unsigned wr = (wp % WMN) * WM, wt = (wp / WMN) * WN;
    size_t rb = q8RowBytes120(cols);
    unsigned ng = cols / 64u;
    auto load = [&](unsigned g, int s) {
        signed char *wbase = sW + s * BM * 64;
        signed char *xbase = sX + s * BN * 64;
#pragma unroll
        for (int i = tid; i < BM * 4; i += 256) {
            unsigned r = i >> 2, c16 = i & 3u;
            bool ok = r0 + r < rows;
            cpa16(wbase + swz64(r, c16), w + (size_t)(ok ? r0 + r : 0) * rb + g * 64u + c16 * 16u, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += 256) {
            unsigned t = i >> 2, c16 = i & 3u;
            bool ok = t0 + t < n;
            cpa16(xbase + swz64(t, c16), xq + (size_t)(ok ? t0 + t : 0) * cols + g * 64u + c16 * 16u, ok);
        }
        if (tid < BM) {
            if ((g & 1u) == 0) {
                bool ok = r0 + tid < rows;
                cpa4(&sws[s * BM + tid], w + (size_t)(ok ? r0 + tid : 0) * rb + cols + g * 2u, ok);
            }
        } else if (tid - BM < BN) {
            unsigned t = tid - BM;
            bool ok = t0 + t < n;
            cpa4(&sxs[s * BN + t], xs + (size_t)(ok ? t0 + t : 0) * ng + g, ok);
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
    unsigned ar0 = wr + (lane & 7u) + 8u * ((lane >> 3) & 1u), ac0 = lane >> 4;
    unsigned br0 = wt + (lane & 7u) + 8u * (lane >> 4), bc0 = (lane >> 3) & 1u;
    float s0_odd[MI], s1_odd[MI];
    for (unsigned g = 0; g < ng; g++) {
        int s = g % ST;
        cpaWait<ST - 2>();
        __syncthreads();
        if (g + ST - 1 < ng) load(g + ST - 1, (g + ST - 1) % ST);
        cpaCommit();
        const signed char *wbase = sW + s * BM * 64;
        const signed char *xbase = sX + s * BN * 64;
        int ci[MI][NJ][4];
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) ci[i][j][e] = 0;
        unsigned fa[2][MI][4], fb[2][NJ / 2][4];
#pragma unroll
        for (int i = 0; i < MI; i++) ldsm4(fa[0][i], wbase + swz64(ar0 + 16 * i, ac0));
#pragma unroll
        for (int j = 0; j < NJ / 2; j++) ldsm4(fb[0][j], xbase + swz64(br0 + 16 * j, bc0));
#pragma unroll
        for (int i = 0; i < MI; i++) ldsm4(fa[1][i], wbase + swz64(ar0 + 16 * i, ac0 + 2));
#pragma unroll
        for (int j = 0; j < NJ / 2; j++) ldsm4(fb[1][j], xbase + swz64(br0 + 16 * j, bc0 + 2));
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++) mma16832(ci[i][j], fa[0][i], fb[0][j / 2][2 * (j & 1)], fb[0][j / 2][2 * (j & 1) + 1]);
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++) mma16832(ci[i][j], fa[1][i], fb[1][j / 2][2 * (j & 1)], fb[1][j / 2][2 * (j & 1) + 1]);
        const unsigned *ws_row = sws + s * BM;
        const float *xs_row = sxs + s * BN;
#pragma unroll
        for (int i = 0; i < MI; i++) {
            float s0, s1;
            if ((g & 1u) == 0) {
                unsigned p0 = ws_row[wr + 16 * i + (lane >> 2)];
                unsigned p1 = ws_row[wr + 16 * i + 8 + (lane >> 2)];
                s0 = __half2float(__ushort_as_half((unsigned short)p0));
                s1 = __half2float(__ushort_as_half((unsigned short)p1));
                s0_odd[i] = __half2float(__ushort_as_half((unsigned short)(p0 >> 16)));
                s1_odd[i] = __half2float(__ushort_as_half((unsigned short)(p1 >> 16)));
            } else {
                s0 = s0_odd[i];
                s1 = s1_odd[i];
            }
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                float x0 = xs_row[wt + 8 * j + 2 * (lane & 3u)], x1 = xs_row[wt + 8 * j + 2 * (lane & 3u) + 1];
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
                unsigned row = r0 + wr + 16 * i + (lane >> 2) + 8 * (e >> 1), t = t0 + wt + 8 * j + 2 * (lane & 3u) + (e & 1);
                if (row < rows && t < n) y[(size_t)t * rows + row] = acc[i][j][e];
            }
}

// dynamic smem: ST=5 -> 87040 B (5-stage XOR-swizzled pipeline, 4 in flight, zero spills)
extern "C" __global__ void __launch_bounds__(256) mm_q8q8_tc120(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                                unsigned rows, unsigned cols, unsigned n) {
    gemm120_q8<128, 128, 5, 4>(w, xq, xs, y, rows, cols, n);
}
// dynamic smem: ST=3 -> 39168 B (2 CTAs/SM on 100 KB Blackwell SMEM)
extern "C" __global__ void __launch_bounds__(256, 2) mm_q8q8_tc120s(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                                    unsigned rows, unsigned cols, unsigned n) {
    gemm120_q8<64, 128, 3, 2>(w, xq, xs, y, rows, cols, n);
}

#define T4_S120 48

template <int BM, int BN, int ST, int WMN>
__device__ __forceinline__ void gemm120_q4(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                           unsigned rows, unsigned cols, unsigned n) {
    constexpr int WM = BM / WMN, WN = BN / (8 / WMN), MI = WM / 16, NJ = WN / 8;
    constexpr unsigned GR = 8;
    unsigned char *sW4 = g_smem;
    signed char *sX = (signed char *)(sW4 + ST * BM * T4_S120);
    unsigned *sws = (unsigned *)(sX + ST * BN * 64);
    float *sxs = (float *)(sws + ST * BM);
    unsigned tid = threadIdx.x, lane = tid & 31u, wp = tid >> 5;
    unsigned nr = (rows + BM - 1) / BM, nt = (n + BN - 1) / BN, pid = blockIdx.x;
    unsigned grp = pid / (GR * nt), fr = grp * GR, gs = min(GR, nr - fr), in = pid - grp * GR * nt;
    unsigned r0 = (fr + in % gs) * BM, t0 = in / gs * BN;
    unsigned wr = (wp % WMN) * WM, wt = (wp / WMN) * WN;
    size_t rb4 = q4RowBytes120(cols);
    unsigned ng = cols / 64u;
    auto load = [&](unsigned g, int s) {
        unsigned char *wbase = sW4 + s * BM * T4_S120;
        signed char *xbase = sX + s * BN * 64;
#pragma unroll
        for (int i = tid; i < BM * 2; i += 256) {
            unsigned r = i >> 1, c = (i & 1) * 16;
            bool ok = r0 + r < rows;
            cpa16(wbase + r * T4_S120 + c, w + (size_t)(ok ? r0 + r : 0) * rb4 + g * 32u + c, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += 256) {
            unsigned t = i >> 2, c16 = i & 3u;
            bool ok = t0 + t < n;
            cpa16(xbase + swz64(t, c16), xq + (size_t)(ok ? t0 + t : 0) * cols + g * 64u + c16 * 16u, ok);
        }
        if (tid < BM) {
            if ((g & 1u) == 0) {
                bool ok = r0 + tid < rows;
                cpa4(&sws[s * BM + tid], w + (size_t)(ok ? r0 + tid : 0) * rb4 + cols / 2 + g * 2u, ok);
            }
        } else if (tid - BM < BN) {
            unsigned t = tid - BM;
            bool ok = t0 + t < n;
            cpa4(&sxs[s * BN + t], xs + (size_t)(ok ? t0 + t : 0) * ng + g, ok);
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
    unsigned br0 = wt + (lane & 7u) + 8u * (lane >> 4), bc0 = (lane >> 3) & 1u;
    unsigned ar = lane >> 2, ac = lane & 3u, aw = ac >> 1, ash = (ac & 1u) * 4u;
    float s0_odd[MI], s1_odd[MI];
    for (unsigned g = 0; g < ng; g++) {
        int s = g % ST;
        cpaWait<ST - 2>();
        __syncthreads();
        if (g + ST - 1 < ng) load(g + ST - 1, (g + ST - 1) % ST);
        cpaCommit();
        const unsigned char *wbase = sW4 + s * BM * T4_S120;
        const signed char *xbase = sX + s * BN * 64;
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
                const unsigned *p0 = (const unsigned *)(wbase + (wr + 16 * i + ar) * T4_S120);
                const unsigned *p1 = (const unsigned *)(wbase + (wr + 16 * i + 8 + ar) * T4_S120);
                fa[i][0] = q4NibDecode120(p0[4 * k + aw], ash);
                fa[i][1] = q4NibDecode120(p1[4 * k + aw], ash);
                fa[i][2] = q4NibDecode120(p0[4 * k + 2 + aw], ash);
                fa[i][3] = q4NibDecode120(p1[4 * k + 2 + aw], ash);
            }
#pragma unroll
            for (int j = 0; j < NJ / 2; j++) ldsm4(fb[j], xbase + swz64(br0 + 16 * j, bc0 + 2 * k));
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) mma16832(ci[i][j], fa[i], fb[j / 2][2 * (j & 1)], fb[j / 2][2 * (j & 1) + 1]);
        }
        const unsigned *ws_row = sws + s * BM;
        const float *xs_row = sxs + s * BN;
#pragma unroll
        for (int i = 0; i < MI; i++) {
            float s0, s1;
            if ((g & 1u) == 0) {
                unsigned p0 = ws_row[wr + 16 * i + ar];
                unsigned p1 = ws_row[wr + 16 * i + 8 + ar];
                s0 = __half2float(__ushort_as_half((unsigned short)p0));
                s1 = __half2float(__ushort_as_half((unsigned short)p1));
                s0_odd[i] = __half2float(__ushort_as_half((unsigned short)(p0 >> 16)));
                s1_odd[i] = __half2float(__ushort_as_half((unsigned short)(p1 >> 16)));
            } else {
                s0 = s0_odd[i];
                s1 = s1_odd[i];
            }
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                float x0 = xs_row[wt + 8 * j + 2 * ac], x1 = xs_row[wt + 8 * j + 2 * ac + 1];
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

extern "C" __global__ void __launch_bounds__(256) mm_q4q8_tc120(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                                unsigned rows, unsigned cols, unsigned n) {
    gemm120_q4<128, 128, 4, 4>(w, xq, xs, y, rows, cols, n);
}
extern "C" __global__ void __launch_bounds__(256, 2) mm_q4q8_tc120s(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                                    unsigned rows, unsigned cols, unsigned n) {
    gemm120_q4<64, 128, 4, 2>(w, xq, xs, y, rows, cols, n);
}

#define T6_S120 64

__device__ __forceinline__ unsigned q6Extract4(const unsigned *p3, unsigned ac) {
    unsigned u;
    if (ac == 0) u = p3[0];
    else if (ac == 1) u = __funnelshift_r(p3[0], p3[1], 24);
    else if (ac == 2) u = __funnelshift_r(p3[1], p3[2], 16);
    else u = p3[2] >> 8;
    return q6Decode4(u);
}

template <int BM, int BN, int ST, int WMN>
__device__ __forceinline__ void gemm120_q6(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                           unsigned rows, unsigned cols, unsigned n) {
    constexpr int WM = BM / WMN, WN = BN / (8 / WMN), MI = WM / 16, NJ = WN / 8;
    constexpr unsigned GR = 8;
    unsigned char *sW6 = g_smem;
    signed char *sX = (signed char *)(sW6 + ST * BM * T6_S120);
    unsigned *sws = (unsigned *)(sX + ST * BN * 64);
    float *sxs = (float *)(sws + ST * BM);
    unsigned tid = threadIdx.x, lane = tid & 31u, wp = tid >> 5;
    unsigned nr = (rows + BM - 1) / BM, nt = (n + BN - 1) / BN, pid = blockIdx.x;
    unsigned grp = pid / (GR * nt), fr = grp * GR, gs = min(GR, nr - fr), in = pid - grp * GR * nt;
    unsigned r0 = (fr + in % gs) * BM, t0 = in / gs * BN;
    unsigned wr = (wp % WMN) * WM, wt = (wp / WMN) * WN;
    size_t rb6 = q6RowBytes120(cols);
    unsigned ng = cols / 64u;
    auto load = [&](unsigned g, int s) {
        unsigned char *wbase = sW6 + s * BM * T6_S120;
        signed char *xbase = sX + s * BN * 64;
#pragma unroll
        for (int i = tid; i < BM * 3; i += 256) {
            unsigned r = i / 3u, c = (i % 3u) * 16u;
            bool ok = r0 + r < rows;
            cpa16(wbase + r * T6_S120 + c, w + (size_t)(ok ? r0 + r : 0) * rb6 + g * 48u + c, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += 256) {
            unsigned t = i >> 2, c16 = i & 3u;
            bool ok = t0 + t < n;
            cpa16(xbase + swz64(t, c16), xq + (size_t)(ok ? t0 + t : 0) * cols + g * 64u + c16 * 16u, ok);
        }
        if (tid < BM) {
            if ((g & 1u) == 0) {
                bool ok = r0 + tid < rows;
                cpa4(&sws[s * BM + tid], w + (size_t)(ok ? r0 + tid : 0) * rb6 + (size_t)cols / 4 * 3 + g * 2u, ok);
            }
        } else if (tid - BM < BN) {
            unsigned t = tid - BM;
            bool ok = t0 + t < n;
            cpa4(&sxs[s * BN + t], xs + (size_t)(ok ? t0 + t : 0) * ng + g, ok);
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
    unsigned br0 = wt + (lane & 7u) + 8u * (lane >> 4), bc0 = (lane >> 3) & 1u;
    unsigned ar = lane >> 2, ac = lane & 3u;
    float s0_odd[MI], s1_odd[MI];
    for (unsigned g = 0; g < ng; g++) {
        int s = g % ST;
        cpaWait<ST - 2>();
        __syncthreads();
        if (g + ST - 1 < ng) load(g + ST - 1, (g + ST - 1) % ST);
        cpaCommit();
        const unsigned char *wbase = sW6 + s * BM * T6_S120;
        const signed char *xbase = sX + s * BN * 64;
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
                const unsigned *p0 = (const unsigned *)(wbase + (wr + 16 * i + ar) * T6_S120);
                const unsigned *p1 = (const unsigned *)(wbase + (wr + 16 * i + 8 + ar) * T6_S120);
                fa[i][0] = q6Extract4(p0 + 6 * k, ac);
                fa[i][1] = q6Extract4(p1 + 6 * k, ac);
                fa[i][2] = q6Extract4(p0 + 6 * k + 3, ac);
                fa[i][3] = q6Extract4(p1 + 6 * k + 3, ac);
            }
#pragma unroll
            for (int j = 0; j < NJ / 2; j++) ldsm4(fb[j], xbase + swz64(br0 + 16 * j, bc0 + 2 * k));
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) mma16832(ci[i][j], fa[i], fb[j / 2][2 * (j & 1)], fb[j / 2][2 * (j & 1) + 1]);
        }
        const unsigned *ws_row = sws + s * BM;
        const float *xs_row = sxs + s * BN;
#pragma unroll
        for (int i = 0; i < MI; i++) {
            float s0, s1;
            if ((g & 1u) == 0) {
                unsigned p0 = ws_row[wr + 16 * i + ar];
                unsigned p1 = ws_row[wr + 16 * i + 8 + ar];
                s0 = __half2float(__ushort_as_half((unsigned short)p0));
                s1 = __half2float(__ushort_as_half((unsigned short)p1));
                s0_odd[i] = __half2float(__ushort_as_half((unsigned short)(p0 >> 16)));
                s1_odd[i] = __half2float(__ushort_as_half((unsigned short)(p1 >> 16)));
            } else {
                s0 = s0_odd[i];
                s1 = s1_odd[i];
            }
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                float x0 = xs_row[wt + 8 * j + 2 * ac], x1 = xs_row[wt + 8 * j + 2 * ac + 1];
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

extern "C" __global__ void __launch_bounds__(256) mm_q6q8_tc120(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                                unsigned rows, unsigned cols, unsigned n) {
    gemm120_q6<128, 128, 4, 4>(w, xq, xs, y, rows, cols, n);
}
extern "C" __global__ void __launch_bounds__(256, 2) mm_q6q8_tc120s(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                                    unsigned rows, unsigned cols, unsigned n) {
    gemm120_q6<64, 128, 3, 2>(w, xq, xs, y, rows, cols, n);
}

// ---- Prefill routed experts: 3-stage cp.async + 64-token tiles + single-buffered XOR-swizzled sW ----
// dynamic smem: 47616 B (2 CTAs/SM on 100 KB Blackwell SMEM, 2 stages in flight via cpaWait<1>)

#define XP120_TN 64
#define XP120_ST 3

template <int S> __device__ __forceinline__ unsigned nib4_120(unsigned b, int h) {
    return (((b >> (4 * h)) & 0xFu) * (0x00204081u << S)) & (0x01010101u << S);
}

template <bool BP3, bool STRIDED>
__device__ __forceinline__ void xpTile120(const unsigned char *w, const unsigned short *sc, const uint4 *work,
                                          const signed char *xq, const float *xs, const unsigned *order, unsigned k,
                                          float *out, unsigned rows, unsigned cols, size_t slot_stride) {
    const unsigned TB = BP3 ? 384 : 512;
    unsigned char *raw = g_smem;                             // [3][4096] = 12288 B
    signed char *sW = (signed char *)(raw + XP120_ST * 4096); // [2][4096] = 8192 B
    signed char *sX = sW + 2 * 4096;                         // [3][2][4096] = 24576 B
    unsigned *sws = (unsigned *)(sX + XP120_ST * 2 * 4096);  // [3][64] = 768 B
    float *sxs = (float *)(sws + XP120_ST * 64);             // [3][128] = 1536 B
    unsigned *srow = (unsigned *)(sxs + XP120_ST * 128);     // [64] = 256 B (total 47616 B)
    uint4 it = work[blockIdx.y];
    unsigned tid = threadIdx.x, lane = tid & 31u, wp = tid >> 5;
    unsigned ng = cols / 128u, rt0 = blockIdx.x * 8u;
    const unsigned char *m = w + (size_t)it.x * (STRIDED ? slot_stride : (size_t)(rows / 8u) * ng * TB);
    const unsigned short *ms = STRIDED
        ? (const unsigned short *)((const unsigned char *)sc + (size_t)it.x * slot_stride)
        : sc + (size_t)it.x * rows * ng;
    if (tid < XP120_TN) srow[tid] = tid < it.z ? (order ? order[it.y + tid] / k : it.y + tid) : 0xffffffffu;
    __syncthreads();
    auto load = [&](unsigned g, int s) {
        if (tid < 8u * TB / 16u) {
            const unsigned char *src = m + ((size_t)(rt0 + tid / (TB / 16u)) * ng + g) * TB + (tid % (TB / 16u)) * 16u;
            cpa16(raw + s * 4096u + tid * 16u, src, true);
        }
#pragma unroll
        for (int q = 0; q < 2; q++) {
            unsigned idx = tid + q * 256u;
            unsigned t = idx >> 3, h = (idx >> 2) & 1u, c16 = idx & 3u;
            bool ok = srow[t] != 0xffffffffu;
            const signed char *xsrc = ok ? (xq + (size_t)srow[t] * cols + g * 128u + h * 64u + c16 * 16u) : xq;
            cpa16(sX + (s * 2u + h) * 4096u + swz64(t, c16), xsrc, ok);
        }
        if (tid < 64u) {
            sws[s * 64u + tid] = ms[((size_t)(rt0 + (tid >> 3)) * ng + g) * 8u + (tid & 7u)];
        } else if (tid < 64u + 2u * XP120_TN) {
            unsigned j = tid - 64u;
            bool okx = srow[j >> 1] != 0xffffffffu;
            cpa4(&sxs[s * 128u + j], okx ? (xs + (size_t)srow[j >> 1] * (cols / 64u) + g * 2u + (j & 1u)) : xs, okx);
        }
    };
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int s = 0; s < XP120_ST - 1; s++) {
        if (s < ng) load(s, s);
        cpaCommit();
    }
    unsigned wr = (wp & 3u) * 16u, wt = (wp >> 2) * 32u;
    unsigned ar = wr + (lane & 7u) + 8u * ((lane >> 3) & 1u), ac0 = lane >> 4;
    unsigned br0 = wt + (lane & 7u) + 8u * (lane >> 4), bc0 = (lane >> 3) & 1u;
    unsigned br1 = br0 + 16u;
    for (unsigned g = 0; g < ng; g++) {
        int s = g % XP120_ST;
        cpaWait<XP120_ST - 2>();
        __syncthreads();
        if (g + XP120_ST - 1 < ng) load(g + XP120_ST - 1, (g + XP120_ST - 1) % XP120_ST);
        cpaCommit();
        const unsigned char *raws = raw + s * 4096u;
#pragma unroll
        for (unsigned i = tid; i < 64u * 16u; i += 256u) {
            unsigned r = i >> 4, sc_i = i & 15u, rt = r >> 3, rr = r & 7u, lo, hi;
            if (BP3) {
                const unsigned char *p = raws + rt * 384u + sc_i * 24u + (rr >> 2) * 12u + (rr & 3u);
                unsigned b0 = p[0], b1 = p[4], b2 = p[8];
                lo = ((nib4_120<1>(b0, 0) | nib4_120<2>(b1, 0) | nib4_120<3>(b2, 0)) + 0x79797979u) ^ 0x80808080u;
                hi = ((nib4_120<1>(b0, 1) | nib4_120<2>(b1, 1) | nib4_120<3>(b2, 1)) + 0x79797979u) ^ 0x80808080u;
            } else {
                unsigned v = *(const unsigned *)(raws + rt * 512u + sc_i * 32u + rr * 4u);
                unsigned a = v & 0x0F0F0F0Fu, b = (v >> 4) & 0x0F0F0F0Fu;
                lo = ((__byte_perm(a, b, 0x5140) << 1) + 0x71717171u) ^ 0x80808080u;
                hi = ((__byte_perm(a, b, 0x7362) << 1) + 0x71717171u) ^ 0x80808080u;
            }
            unsigned h = sc_i >> 3, c16 = (sc_i >> 1) & 3u, sub8 = sc_i & 1u;
            *(uint2 *)(sW + h * 4096u + swz64(r, c16) + sub8 * 8u) = make_uint2(lo, hi);
        }
        __syncthreads();
        float ws0 = 0.5f * __half2float(__ushort_as_half((unsigned short)sws[s * 64u + wr + (lane >> 2)]));
        float ws1 = 0.5f * __half2float(__ushort_as_half((unsigned short)sws[s * 64u + wr + 8u + (lane >> 2)]));
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const signed char *wb = sW + h * 4096u;
            const signed char *xb = sX + (s * 2u + h) * 4096u;
            int ci[4][4] = {};
            unsigned fa[2][4], fb[2][2][4];
            ldsm4(fa[0], wb + swz64(ar, ac0));
            ldsm4(fb[0][0], xb + swz64(br0, bc0));
            ldsm4(fb[0][1], xb + swz64(br1, bc0));
            ldsm4(fa[1], wb + swz64(ar, ac0 + 2));
            ldsm4(fb[1][0], xb + swz64(br0, bc0 + 2));
            ldsm4(fb[1][1], xb + swz64(br1, bc0 + 2));
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                mma16832(ci[0], fa[kk], fb[kk][0][0], fb[kk][0][1]);
                mma16832(ci[1], fa[kk], fb[kk][0][2], fb[kk][0][3]);
                mma16832(ci[2], fa[kk], fb[kk][1][0], fb[kk][1][1]);
                mma16832(ci[3], fa[kk], fb[kk][1][2], fb[kk][1][3]);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float x0 = sxs[s * 128u + (wt + 8 * j + 2 * (lane & 3u)) * 2 + h];
                float x1 = sxs[s * 128u + (wt + 8 * j + 2 * (lane & 3u) + 1) * 2 + h];
                acc[j][0] += i2f(ci[j][0]) * ws0 * x0;
                acc[j][1] += i2f(ci[j][1]) * ws0 * x1;
                acc[j][2] += i2f(ci[j][2]) * ws1 * x0;
                acc[j][3] += i2f(ci[j][3]) * ws1 * x1;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            unsigned t = wt + 8 * j + 2 * (lane & 3u) + (e & 1);
            unsigned row = blockIdx.x * 64u + wr + (lane >> 2) + 8u * (e >> 1);
            if (t < it.z) out[(size_t)(it.y + t) * rows + row] = acc[j][e];
        }
}

extern "C" __global__ void __launch_bounds__(256, 2) k_xpf_gu_tc120(const unsigned char *w, const unsigned short *sc, const uint4 *work,
                                                                    const signed char *xq, const float *xs, const unsigned *order,
                                                                    unsigned k, float *out, unsigned rows, unsigned cols) {
    xpTile120<true, false>(w, sc, work, xq, xs, order, k, out, rows, cols, 0);
}
extern "C" __global__ void __launch_bounds__(256, 2) k_xpf_dn_tc120(const unsigned char *w, const unsigned short *sc, const uint4 *work,
                                                                    const signed char *xq, const float *xs, float *out,
                                                                    unsigned rows, unsigned cols) {
    xpTile120<false, false>(w, sc, work, xq, xs, nullptr, 1, out, rows, cols, 0);
}
extern "C" __global__ void __launch_bounds__(256, 2) k_xpf_gu_res_tc120(const unsigned char *w, const unsigned short *sc, const uint4 *work,
                                                                        const signed char *xq, const float *xs, const unsigned *order,
                                                                        unsigned k, float *out, unsigned rows, unsigned cols,
                                                                        unsigned long long slot_stride) {
    xpTile120<true, true>(w, sc, work, xq, xs, order, k, out, rows, cols, (size_t)slot_stride);
}
extern "C" __global__ void __launch_bounds__(256, 2) k_xpf_dn_res_tc120(const unsigned char *w, const unsigned short *sc, const uint4 *work,
                                                                        const signed char *xq, const float *xs, float *out,
                                                                        unsigned rows, unsigned cols, unsigned long long slot_stride) {
    xpTile120<false, true>(w, sc, work, xq, xs, nullptr, 1, out, rows, cols, (size_t)slot_stride);
}

// ---- 64-token fused exact TF32 GDN state recurrence (grid = (nv, 4, 1), 2 CTAs/SM, 41.5 KB smem) ----
// Double-buffered 64x32 XOR-swizzled cp.async sX[2] overlaps every Q/W/K tile with MMA,
// fits 2 CTAs/SM on 100 KB Blackwell SMEM (128 blocks across 84 SMs), and shares S TF32 hi+lo.

__device__ __forceinline__ unsigned toTf32_120(float x) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ unsigned toTf32Lo_120(float x, unsigned hi) {
    float rem = x - __uint_as_float(hi);
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(rem));
    return r;
}
__device__ __forceinline__ void mma1688Tf32_120(float *d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned gdnSs32Off(unsigned r, unsigned j) {
    return (r << 5) + (j ^ ((r & 3u) << 3));
}
__device__ __forceinline__ unsigned gdnX32Off(unsigned t, unsigned d) {
    return (t << 5) + (d ^ ((t & 7u) << 2));
}
__device__ __forceinline__ unsigned gdnD32Off(unsigned t, unsigned j) {
    return (t << 5) + (j ^ ((t & 3u) << 3));
}

// dynamic smem: 41472 B (2 CTAs/SM on 100 KB Blackwell SMEM)
extern "C" __global__ void __launch_bounds__(256, 2) k_gdn_state_tc120(float *S_all, const float *qkv, unsigned cd, unsigned key_dim,
                                                                       float *scr, float *o_all, unsigned rep, unsigned nv, unsigned n) {
    constexpr unsigned GC = 64;
    float *sS = (float *)g_smem;                // 128 * 32 floats = 16384 B
    float *sX = sS + 128u * 32u;                // [2][64 * 32]    = 16384 B
    float *sD = sX + 2u * 64u * 32u;            // 64 * 32 floats  = 8192 B
    float *sL = sD + 64u * 32u;                 // 64 floats       = 256 B
    float *sE = sL + GC;                        // 64 floats       = 256 B (total 41472 B)
    unsigned h = blockIdx.x, col = blockIdx.y * 32u, tid = threadIdx.x;
    unsigned w = tid >> 5, lane = tid & 31u, g = lane >> 2, c = lane & 3u;
    unsigned wr = w >> 2, wc = w & 3u; // 2x4 warps: each warp covers 16 rows x 8 cols (x2 halves = 64 rows x 32 cols)
    unsigned nch = (n + GC - 1) / GC, np = nch * GC;
    const float *W = scr + (size_t)h * np * 128u, *Lg = scr + (size_t)2 * nv * np * 128u + (size_t)h * np;
    float *U = scr + ((size_t)nv + h) * np * 128u, *S = S_all + (size_t)h * 128u * 128u + col;
    const float *qg = qkv + (h / rep) * 128u, *kg = qg + key_dim;
    unsigned dt = tid >> 3, dj4 = (tid & 7u) * 4u;
    auto cpaTile = [&](int buf, const float *base, size_t stride, unsigned d0, int valid) {
        float *xb = sX + buf * 2048u;
#pragma unroll
        for (unsigned r0 = 0; r0 < 64u; r0 += 32u) {
            unsigned lt = r0 + dt;
            bool ok = (int)lt < valid;
            cpa16(&xb[gdnX32Off(lt, dj4)], base + (size_t)(ok ? lt : 0) * stride + d0 + dj4, ok);
        }
    };
    auto cpaU = [&](unsigned t0) {
#pragma unroll
        for (unsigned r0 = 0; r0 < 64u; r0 += 32u) {
            unsigned lt = r0 + dt;
            cpa16(&sD[gdnD32Off(lt, dj4)], U + (size_t)(t0 + lt) * 128u + col + dj4, true);
        }
    };
#pragma unroll
    for (unsigned r0 = 0; r0 < 128u; r0 += 32u) {
        unsigned r = r0 + dt;
        *(float4 *)&sS[gdnSs32Off(r, dj4)] = *(const float4 *)(S + (size_t)r * 128u + dj4);
    }
    if (nch > 0) {
        cpaTile(0, qg, cd, 0, (int)n);
        cpaCommit();
    }
    for (unsigned ch = 0; ch < nch; ch++) {
        unsigned t0 = ch * GC;
        int valid = (int)n - (int)t0;
        const float *qc = qg + (size_t)t0 * cd;
        const float *wc_p = W + (size_t)t0 * 128u;
        const float *kc = kg + (size_t)t0 * cd;
        if (tid < GC) sL[tid] = Lg[t0 + tid];
        // Stage 0: Q[0..63] @ S -> o_all (4 double-buffered 32-dim tiles, sharing S TF32 hi+lo)
        {
            float acc0[4] = {}, acc1[4] = {};
#pragma unroll
            for (unsigned kt = 0; kt < 4u; kt++) {
                int buf = kt & 1;
                cpaWait<0>();
                __syncthreads();
                if (kt == 0 && tid < GC) sE[tid] = expf(sL[GC - 1] - sL[tid]);
                if (kt + 1 < 4u) {
                    cpaTile(buf ^ 1, qc, cd, (kt + 1) * 32u, valid);
                    cpaCommit();
                } else {
                    cpaTile(0, wc_p, 128u, 0, 64);
                    cpaCommit();
                }
                const float *xb = sX + buf * 2048u;
                unsigned kbase = kt * 32u;
#pragma unroll
                for (unsigned k = 0; k < 32u; k += 8u) {
                    float bf0 = sS[gdnSs32Off(kbase + k + c, wc * 8u + g)], bf1 = sS[gdnSs32Off(kbase + k + c + 4u, wc * 8u + g)];
                    unsigned b0 = toTf32_120(bf0), b1 = toTf32_120(bf1);
                    unsigned bl0 = toTf32Lo_120(bf0, b0), bl1 = toTf32Lo_120(bf1, b1);
                    unsigned r0a = wr * 16u + g, r0b = r0a + 8u;
                    float af0 = xb[gdnX32Off(r0a, k + c)], af1 = xb[gdnX32Off(r0b, k + c)];
                    float af2 = xb[gdnX32Off(r0a, k + c + 4u)], af3 = xb[gdnX32Off(r0b, k + c + 4u)];
                    unsigned a0 = toTf32_120(af0), a1 = toTf32_120(af1), a2 = toTf32_120(af2), a3 = toTf32_120(af3);
                    mma1688Tf32_120(acc0, a0, a1, a2, a3, b0, b1);
                    mma1688Tf32_120(acc0, a0, a1, a2, a3, bl0, bl1);
                    mma1688Tf32_120(acc0, toTf32Lo_120(af0, a0), toTf32Lo_120(af1, a1), toTf32Lo_120(af2, a2), toTf32Lo_120(af3, a3), b0, b1);
                    unsigned r1a = 32u + r0a, r1b = r1a + 8u;
                    float cf0 = xb[gdnX32Off(r1a, k + c)], cf1 = xb[gdnX32Off(r1b, k + c)];
                    float cf2 = xb[gdnX32Off(r1a, k + c + 4u)], cf3 = xb[gdnX32Off(r1b, k + c + 4u)];
                    unsigned c0 = toTf32_120(cf0), c1 = toTf32_120(cf1), c2 = toTf32_120(cf2), c3 = toTf32_120(cf3);
                    mma1688Tf32_120(acc1, c0, c1, c2, c3, b0, b1);
                    mma1688Tf32_120(acc1, c0, c1, c2, c3, bl0, bl1);
                    mma1688Tf32_120(acc1, toTf32Lo_120(cf0, c0), toTf32Lo_120(cf1, c1), toTf32Lo_120(cf2, c2), toTf32Lo_120(cf3, c3), b0, b1);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                unsigned lt0 = wr * 16u + g + 8u * (e >> 1), lt1 = 32u + lt0;
                unsigned j = wc * 8u + 2u * c + (e & 1);
                sD[gdnD32Off(lt0, j)] = expf(sL[lt0]) * acc0[e];
                sD[gdnD32Off(lt1, j)] = expf(sL[lt1]) * acc1[e];
            }
            __syncthreads();
#pragma unroll
            for (unsigned r0 = 0; r0 < 64u; r0 += 32u) {
                unsigned lt = r0 + dt, t = t0 + lt;
                if (t < n) *(float4 *)(o_all + (size_t)t * nv * 128u + h * 128u + col + dj4) = *(const float4 *)&sD[gdnD32Off(lt, dj4)];
            }
        }
        // Stage 1: W[0..63] @ S -> U_new (U streams in via cp.async at kt=0 while W[0..31] computes)
        {
            float acc0[4] = {}, acc1[4] = {};
#pragma unroll
            for (unsigned kt = 0; kt < 4u; kt++) {
                int buf = kt & 1;
                cpaWait<0>();
                __syncthreads();
                if (kt == 0) {
                    cpaTile(1, wc_p, 128u, 32u, 64);
                    cpaU(t0);
                    cpaCommit();
                } else if (kt + 1 < 4u) {
                    cpaTile(buf ^ 1, wc_p, 128u, (kt + 1) * 32u, 64);
                    cpaCommit();
                } else {
                    cpaTile(0, kc, cd, 0, valid);
                    cpaCommit();
                }
                const float *xb = sX + buf * 2048u;
                unsigned kbase = kt * 32u;
#pragma unroll
                for (unsigned k = 0; k < 32u; k += 8u) {
                    float bf0 = sS[gdnSs32Off(kbase + k + c, wc * 8u + g)], bf1 = sS[gdnSs32Off(kbase + k + c + 4u, wc * 8u + g)];
                    unsigned b0 = toTf32_120(bf0), b1 = toTf32_120(bf1);
                    unsigned bl0 = toTf32Lo_120(bf0, b0), bl1 = toTf32Lo_120(bf1, b1);
                    unsigned r0a = wr * 16u + g, r0b = r0a + 8u;
                    float af0 = xb[gdnX32Off(r0a, k + c)], af1 = xb[gdnX32Off(r0b, k + c)];
                    float af2 = xb[gdnX32Off(r0a, k + c + 4u)], af3 = xb[gdnX32Off(r0b, k + c + 4u)];
                    unsigned a0 = toTf32_120(af0), a1 = toTf32_120(af1), a2 = toTf32_120(af2), a3 = toTf32_120(af3);
                    mma1688Tf32_120(acc0, a0, a1, a2, a3, b0, b1);
                    mma1688Tf32_120(acc0, a0, a1, a2, a3, bl0, bl1);
                    mma1688Tf32_120(acc0, toTf32Lo_120(af0, a0), toTf32Lo_120(af1, a1), toTf32Lo_120(af2, a2), toTf32Lo_120(af3, a3), b0, b1);
                    unsigned r1a = 32u + r0a, r1b = r1a + 8u;
                    float cf0 = xb[gdnX32Off(r1a, k + c)], cf1 = xb[gdnX32Off(r1b, k + c)];
                    float cf2 = xb[gdnX32Off(r1a, k + c + 4u)], cf3 = xb[gdnX32Off(r1b, k + c + 4u)];
                    unsigned c0 = toTf32_120(cf0), c1 = toTf32_120(cf1), c2 = toTf32_120(cf2), c3 = toTf32_120(cf3);
                    mma1688Tf32_120(acc1, c0, c1, c2, c3, b0, b1);
                    mma1688Tf32_120(acc1, c0, c1, c2, c3, bl0, bl1);
                    mma1688Tf32_120(acc1, toTf32Lo_120(cf0, c0), toTf32Lo_120(cf1, c1), toTf32Lo_120(cf2, c2), toTf32Lo_120(cf3, c3), b0, b1);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                unsigned lt0 = wr * 16u + g + 8u * (e >> 1), lt1 = 32u + lt0;
                unsigned j = wc * 8u + 2u * c + (e & 1);
                sD[gdnD32Off(lt0, j)] -= acc0[e];
                sD[gdnD32Off(lt1, j)] -= acc1[e];
            }
            __syncthreads();
#pragma unroll
            for (unsigned r0 = 0; r0 < 64u; r0 += 32u) {
                unsigned lt = r0 + dt;
                float4 u4 = *(const float4 *)&sD[gdnD32Off(lt, dj4)];
                *(float4 *)(U + (size_t)(t0 + lt) * 128u + col + dj4) = u4;
                float se = sE[lt];
                *(float4 *)&sD[gdnD32Off(lt, dj4)] = make_float4(u4.x * se, u4.y * se, u4.z * se, u4.w * se);
            }
        }
        // Stage 2: S = ge * S + K[0..63]^T @ (U_new * sE) in 4 double-buffered 32-row tiles
        float ge = expf(sL[GC - 1]);
#pragma unroll
        for (unsigned dtile = 0; dtile < 4u; dtile++) {
            int buf = dtile & 1;
            cpaWait<0>();
            __syncthreads();
            if (dtile + 1 < 4u) {
                cpaTile(buf ^ 1, kc, cd, (dtile + 1) * 32u, valid);
                cpaCommit();
            } else if (ch + 1 < nch) {
                cpaTile(0, qg + (size_t)(t0 + GC) * cd, cd, 0, (int)n - (int)(t0 + GC));
                cpaCommit();
            }
            const float *xb = sX + buf * 2048u;
            unsigned rbase = dtile * 32u + wr * 16u;
            float s[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                s[e] = ge * sS[gdnSs32Off(rbase + g + 8u * (e >> 1), wc * 8u + 2u * c + (e & 1))];
            }
            for (unsigned k = 0; k < 64u; k += 8u) {
                float af0 = xb[gdnX32Off(k + c, wr * 16u + g)], af1 = xb[gdnX32Off(k + c, wr * 16u + g + 8u)];
                float af2 = xb[gdnX32Off(k + c + 4u, wr * 16u + g)], af3 = xb[gdnX32Off(k + c + 4u, wr * 16u + g + 8u)];
                unsigned a0 = toTf32_120(af0), a1 = toTf32_120(af1), a2 = toTf32_120(af2), a3 = toTf32_120(af3);
                float bf0 = sD[gdnD32Off(k + c, wc * 8u + g)], bf1 = sD[gdnD32Off(k + c + 4u, wc * 8u + g)];
                unsigned b0 = toTf32_120(bf0), b1 = toTf32_120(bf1);
                mma1688Tf32_120(s, a0, a1, a2, a3, b0, b1);
                mma1688Tf32_120(s, a0, a1, a2, a3, toTf32Lo_120(bf0, b0), toTf32Lo_120(bf1, b1));
                mma1688Tf32_120(s, toTf32Lo_120(af0, a0), toTf32Lo_120(af1, a1), toTf32Lo_120(af2, a2), toTf32Lo_120(af3, a3), b0, b1);
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                sS[gdnSs32Off(rbase + g + 8u * (e >> 1), wc * 8u + 2u * c + (e & 1))] = s[e];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned r0 = 0; r0 < 128u; r0 += 32u) {
        unsigned r = r0 + dt;
        *(float4 *)(S + (size_t)r * 128u + dj4) = *(const float4 *)&sS[gdnSs32Off(r, dj4)];
    }
}
