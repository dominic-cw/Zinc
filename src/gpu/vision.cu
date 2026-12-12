// The vision tower (vision_gpu.zig): f32 residual, f16 activations; weights bf16, f16 or f32
// turned f16 as they load. Tensor-core GEMM and flash attention (mma m16n8k8, sm_75+), and
// scalar f32-math kernels (vg_ref_*, vg_attn_ref) for checks, odd shapes and Pascal. In matvec.cu.

// The tensor-core kernels need sm_75; the sm_61 build (matvec_sm61.ptx) leaves them out.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
#define VG_MMA 1
#else
#define VG_MMA 0
#endif

__device__ __forceinline__ unsigned packH2(float a, float b) {
    __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65504.f), 65504.f), fminf(fmaxf(b, -65504.f), 65504.f));
    return *(unsigned *)&h;
}

__device__ __forceinline__ float h2f(const __half *p, size_t i) { return __half2float(p[i]); }

__device__ __forceinline__ unsigned bf2h(unsigned v) { return packH2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)); }

// 8 weights from element i (i % 8 == 0) as f16.
template <int E> __device__ __forceinline__ uint4 load8h(const void *w, size_t i) {
    if (E == F32) {
        const float4 *p = (const float4 *)((const float *)w + i);
        float4 a = p[0], b = p[1];
        return make_uint4(packH2(a.x, a.y), packH2(a.z, a.w), packH2(b.x, b.y), packH2(b.z, b.w));
    }
    uint4 v = *(const uint4 *)((const unsigned short *)w + i);
    if (E == BF16) return make_uint4(bf2h(v.x), bf2h(v.y), bf2h(v.z), bf2h(v.w));
    return v;
}

#if VG_MMA
__device__ __forceinline__ void mma8(float *c, unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

#define LDM(n, tr, outs, ...)                                                                        \
    asm volatile("ldmatrix.sync.aligned.m8n8.x" #n tr ".shared.b16 " outs ", [%" #n "];\n" : __VA_ARGS__)
__device__ __forceinline__ void ldm4(unsigned *r, const void *p) {
    LDM(4, "", "{%0,%1,%2,%3}", "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldm2(unsigned *r, const void *p) {
    LDM(2, "", "{%0,%1}", "=r"(r[0]), "=r"(r[1]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldm1(unsigned *r, const void *p) {
    LDM(1, "", "{%0}", "=r"(r[0]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldm4t(unsigned *r, const void *p) {
    LDM(4, ".trans", "{%0,%1,%2,%3}", "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldm2t(unsigned *r, const void *p) {
    LDM(2, ".trans", "{%0,%1}", "=r"(r[0]), "=r"(r[1]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldm1t(unsigned *r, const void *p) {
    LDM(1, ".trans", "{%0}", "=r"(r[0]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
#endif

__device__ __forceinline__ float fexp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Epilogue: mode 0 f32 out, 1 gelu-tanh f16 out, 2 gelu-erf f16 out, 3 f32 y +=; r even.
__device__ __forceinline__ void vgPut(void *y, const float *b, size_t o, unsigned r, float v0, float v1, unsigned mode) {
    if (b) v0 += b[r], v1 += b[r + 1];
    if (mode == 1) {
        v0 = 0.5f * v0 * (1.f + tanhf(0.7978845608028654f * (v0 + 0.044715f * v0 * v0 * v0)));
        v1 = 0.5f * v1 * (1.f + tanhf(0.7978845608028654f * (v1 + 0.044715f * v1 * v1 * v1)));
    } else if (mode == 2) {
        v0 = 0.5f * v0 * (1.f + erff(v0 * 0.7071067811865476f));
        v1 = 0.5f * v1 * (1.f + erff(v1 * 0.7071067811865476f));
    }
    if (mode == 1 || mode == 2) {
        *(unsigned *)((__half *)y + o) = packH2(v0, v1);
        return;
    }
    float2 *p = (float2 *)((float *)y + o);
    if (mode == 3) {
        float2 old = *p;
        v0 += old.x, v1 += old.y;
    }
    *p = make_float2(v0, v1);
}

// Y[t][r] = act(sum_k X[t][k] W[r][k] + b[r]): X f16 [n][K], W [rows][K]; K % 8 == 0, rows even.
// 128 tokens x 128 rows a block, 8 warps of 64 x 32, k 32 a step, double-buffered.
#if VG_MMA
#define GS 40 // shared row stride in halves: ldmatrix rows land on distinct banks
template <int E> __device__ void vgMma(const void *w, const __half *x, void *y, const float *b, unsigned rows, unsigned K, unsigned n, unsigned mode) {
    __shared__ __align__(16) unsigned short as[2][128 * GS], bs[2][128 * GS];
    unsigned tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    unsigned t0 = blockIdx.y * 128, r0 = blockIdx.x * 128;
    float acc[4][4][4] = {};
    uint4 ra[2], rb[2];
    const uint4 z = make_uint4(0, 0, 0, 0);
    auto load = [&](unsigned k0) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            unsigned c = tid + i * 256, row = c >> 2, k = k0 + (c & 3) * 8;
            ra[i] = (t0 + row < n && k < K) ? *(const uint4 *)(x + (size_t)(t0 + row) * K + k) : z;
            rb[i] = (r0 + row < rows && k < K) ? load8h<E>(w, (size_t)(r0 + row) * K + k) : z;
        }
    };
    auto store = [&](int s) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            unsigned c = tid + i * 256, o = (c >> 2) * GS + (c & 3) * 8;
            *(uint4 *)&as[s][o] = ra[i];
            *(uint4 *)&bs[s][o] = rb[i];
        }
    };
    unsigned nk = (K + 31) / 32;
    load(0);
    store(0);
    __syncthreads();
    for (unsigned kt = 0; kt < nk; kt++) {
        int s = kt & 1;
        if (kt + 1 < nk) load((kt + 1) * 32);
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            unsigned af[4][4], bf[2][4];
#pragma unroll
            for (int i = 0; i < 4; i++) ldm4(af[i], &as[s][(wm * 64 + i * 16 + (lane & 15)) * GS + kk + (lane >> 4) * 8]);
#pragma unroll
            for (int j = 0; j < 2; j++)
                ldm4(bf[j], &bs[s][(wn * 32 + j * 16 + (lane & 7) + ((lane >> 4) << 3)) * GS + kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    mma8(acc[i][j], af[i][0], af[i][1], bf[j >> 1][(j & 1) * 2]);
                    mma8(acc[i][j], af[i][2], af[i][3], bf[j >> 1][(j & 1) * 2 + 1]);
                }
        }
        if (kt + 1 < nk) store(s ^ 1);
        __syncthreads();
    }
    unsigned g = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                unsigned t = t0 + wm * 64 + i * 16 + g + h * 8, r = r0 + wn * 32 + j * 8 + tq * 2;
                if (t < n && r < rows) vgPut(y, b, (size_t)t * rows + r, r, acc[i][j][2 * h], acc[i][j][2 * h + 1], mode);
            }
}
#endif

// The same product with f32 FMAs: 64 tokens x 64 rows a block, 256 threads of 4x4.
template <int E> __device__ ZI void vgRef(const void *w, const __half *x, void *y, const float *b, unsigned rows, unsigned K, unsigned n, unsigned mode) {
    __shared__ __align__(16) float xs[16][68], ws[16][68];
    unsigned tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    unsigned t0 = blockIdx.y * 64, r0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (unsigned k0 = 0; k0 < K; k0 += 16) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned idx = tid + i * 256, row = idx / 16, kk = idx % 16, k = k0 + kk;
            unsigned t = t0 + row, r = r0 + row;
            xs[kk][row] = (t < n && k < K) ? h2f(x, (size_t)t * K + k) : 0.f;
            ws[kk][row] = (r < rows && k < K) ? __half2float(__float2half_rn(elem<E>(w, (size_t)r * K + k))) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            // (rows of 68 floats: 272 bytes, 17 x 16)
            float4 a = *(const float4 *)AL(&xs[kk][ty * 4], 16), c = *(const float4 *)AL(&ws[kk][tx * 4], 16);
            float av[4] = {a.x, a.y, a.z, a.w}, cv[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += av[i] * cv[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        unsigned t = t0 + ty * 4 + i;
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            unsigned r = r0 + tx * 4 + j;
            if (t < n && r < rows) vgPut(y, b, (size_t)t * rows + r, r, acc[i][j], acc[i][j + 1], mode);
        }
    }
}

#if VG_MMA
#define VG_MMA_K(E, name)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256, 2) vg_mma_##name(const void *w, const __half *x, void *y,       \
        const float *b, unsigned rows, unsigned K, unsigned n, unsigned mode) {                                  \
        vgMma<E>(w, x, y, b, rows, K, n, mode);                                                                  \
    }
#else
#define VG_MMA_K(E, name)
#endif
#define VG(E, name)                                                                                              \
    VG_MMA_K(E, name)                                                                                            \
    extern "C" __global__ void __launch_bounds__(256) vg_ref_##name(const void *w, const __half *x, void *y,       \
        const float *b, unsigned rows, unsigned K, unsigned n, unsigned mode) {                                  \
        vgRef<E>(w, x, y, b, rows, K, n, mode);                                                                  \
    }
VG(BF16, bf16)
VG(F16, f16)
VG(F32, f32)

// LayerNorm (eps 1e-6) of each H-wide f32 row to f16: a warp a row, 8 rows a block.
extern "C" __global__ void __launch_bounds__(256) vg_layernorm(const float *x, __half *y, const float *w, const float *b, unsigned H, unsigned n) {
    unsigned row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= n) return;
    const float *r = x + (size_t)row * H;
    float s = 0.f;
    for (unsigned i = lane; i < H; i += 32) s += r[i];
    s = warpSum(s);
    float mean = __shfl_sync(0xffffffffu, s, 0) / H, v = 0.f;
    for (unsigned i = lane; i < H; i += 32) v += (r[i] - mean) * (r[i] - mean);
    v = warpSum(v);
    float inv = rsqrtf(__shfl_sync(0xffffffffu, v, 0) / H + 1e-6f);
    __half *o = y + (size_t)row * H;
    for (unsigned i = lane; i < H; i += 32) o[i] = __float2half_rn((r[i] - mean) * inv * w[i] + b[i]);
}

// x[t] = bias + the position grid sampled bilinearly (corners aligned) at the token's place.
// tok[t] = (row, col, gh, gw); pos [side * side][H].
extern "C" __global__ void vg_pos(float *x, const ushort4 *tok, const float *pos, const float *bias, unsigned H, unsigned side) {
    ushort4 tk = tok[blockIdx.x];
    float S = (float)(side - 1);
    float sr = (float)tk.x * S / (float)max((int)tk.z - 1, 1), sc = (float)tk.y * S / (float)max((int)tk.w - 1, 1);
    unsigned r0 = (unsigned)floorf(sr), c0 = (unsigned)floorf(sc), r1 = min(r0 + 1, side - 1), c1 = min(c0 + 1, side - 1);
    float fr = sr - floorf(sr), fc = sc - floorf(sc);
    const float *p00 = pos + (size_t)(r0 * side + c0) * H, *p01 = pos + (size_t)(r0 * side + c1) * H;
    const float *p10 = pos + (size_t)(r1 * side + c0) * H, *p11 = pos + (size_t)(r1 * side + c1) * H;
    float w00 = (1 - fr) * (1 - fc), w01 = (1 - fr) * fc, w10 = fr * (1 - fc), w11 = fr * fc;
    float *o = x + (size_t)blockIdx.x * H;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) o[i] = bias[i] + w00 * p00[i] + w01 * p01[i] + w10 * p10[i] + w11 * p11[i];
}

// Rotate-half 2D rope on q and k of qkv f32 [n][3][heads][D] (tokens t0..), to f16 planes
// [3][heads][ld][D]; q scaled by `qs`. inv: the D/4 frequencies; pair k turns by the row (k <
// D/4) or the column.
extern "C" __global__ void vg_rope(const float *qkv, __half *out, const ushort4 *tok, const float *inv, unsigned t0, unsigned n, unsigned ld, unsigned heads, unsigned D, float qs) {
    unsigned half = D / 2, nf = D / 4;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * 3 * heads * half) return;
    unsigned k = i % half, hh = (i / half) % heads, s = (i / half / heads) % 3, t = i / half / heads / 3;
    const float *v = qkv + (size_t)t * 3 * heads * D + (s * heads + hh) * D;
    __half *o = out + ((size_t)(s * heads + hh) * ld + t0 + t) * D;
    float a = v[k], bb = v[half + k];
    if (s < 2) {
        ushort4 tk = tok[t0 + t];
        float sn, cs;
        sincosf((float)(k < nf ? tk.x : tk.y) * inv[k % nf], &sn, &cs);
        float m = s == 0 ? qs : 1.f, a2 = (a * cs - bb * sn) * m;
        bb = (bb * cs + a * sn) * m;
        a = a2;
    }
    o[k] = __float2half_rn(a);
    o[half + k] = __float2half_rn(bb);
}

#if VG_MMA
// Flash attention over one image's tokens off..off+n: q, k, v f16 planes [heads][ld][D] at
// `plane` apart, q pre-scaled by log2(e)/sqrt(D); out f16 [token][H]. 8 warps of 16 queries
// a block, KT keys a tile through shared memory, double-buffered; nothing N x N is stored.
template <int D8> __device__ void vgFlash(const __half *qkv, size_t plane, unsigned ld, unsigned off, unsigned n, __half *out, unsigned H) {
    constexpr int D = D8 * 8, KT = D8 > 12 ? 32 : 64, NL = KT * D8, PER = (NL + 255) / 256;
    __shared__ __align__(16) __half ks[2][KT * D], vs[2][KT * D];
    unsigned tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tq = lane & 3;
    unsigned hh = blockIdx.y, q0 = blockIdx.x * 128 + warp * 16;
    const __half *Q = qkv + ((size_t)hh * ld + off) * D, *K = Q + plane, *V = Q + 2 * plane;
    unsigned qa[D8][2];
#pragma unroll
    for (int c = 0; c < D8; c++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned r = q0 + g + h * 8;
            qa[c][h] = r < n ? *(const unsigned *)(Q + (size_t)r * D + c * 8 + tq * 2) : 0u;
        }
    float o[D8][4] = {}, m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    uint4 rk[PER], rv[PER];
    const uint4 z = make_uint4(0, 0, 0, 0);
    auto load = [&](unsigned k0) {
#pragma unroll
        for (int p = 0; p < PER; p++) {
            unsigned e = tid + p * 256, j = e / D8, c = e % D8;
            bool ok = e < NL && k0 + j < n;
            rk[p] = ok ? *(const uint4 *)(K + (size_t)(k0 + j) * D + c * 8) : z;
            rv[p] = ok ? *(const uint4 *)(V + (size_t)(k0 + j) * D + c * 8) : z;
        }
    };
    auto store = [&](int s) {
#pragma unroll
        for (int p = 0; p < PER; p++) {
            unsigned e = tid + p * 256;
            if (e < NL) {
                *(uint4 *)&ks[s][e * 8] = rk[p];
                *(uint4 *)&vs[s][e * 8] = rv[p];
            }
        }
    };
    unsigned nt = (n + KT - 1) / KT;
    load(0);
    store(0);
    __syncthreads();
    for (unsigned kt = 0; kt < nt; kt++) {
        int s = kt & 1;
        if (kt + 1 < nt) load((kt + 1) * KT);
        const __half *kb = ks[s], *vb = vs[s];
        float sc[KT / 8][4];
#pragma unroll
        for (int j = 0; j < KT / 8; j++) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            const __half *row = kb + (j * 8 + (lane & 7)) * D;
            unsigned bq[4];
#pragma unroll
            for (int c = 0; c + 4 <= D8; c += 4) {
                ldm4(bq, row + (c + (lane >> 3)) * 8);
#pragma unroll
                for (int x = 0; x < 4; x++) mma8(sc[j], qa[c + x][0], qa[c + x][1], bq[x]);
            }
            constexpr int c2 = D8 / 4 * 4;
            if (D8 % 4 >= 2) {
                ldm2(bq, row + (c2 + ((lane >> 3) & 1)) * 8);
                mma8(sc[j], qa[c2][0], qa[c2][1], bq[0]);
                mma8(sc[j], qa[c2 + 1][0], qa[c2 + 1][1], bq[1]);
            }
            if (D8 % 2) {
                ldm1(bq, row + (D8 - 1) * 8);
                mma8(sc[j], qa[D8 - 1][0], qa[D8 - 1][1], bq[0]);
            }
        }
        if ((kt + 1) * KT > n) {
#pragma unroll
            for (int j = 0; j < KT / 8; j++)
#pragma unroll
                for (int e = 0; e < 4; e++)
                    if (kt * KT + j * 8 + tq * 2 + (e & 1) >= n) sc[j][e] = -INFINITY;
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float mx = m[h];
#pragma unroll
            for (int j = 0; j < KT / 8; j++) mx = fmaxf(mx, fmaxf(sc[j][2 * h], sc[j][2 * h + 1]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            float corr = fexp2(m[h] - mx);
            m[h] = mx;
            l[h] *= corr;
#pragma unroll
            for (int c = 0; c < D8; c++) o[c][2 * h] *= corr, o[c][2 * h + 1] *= corr;
#pragma unroll
            for (int j = 0; j < KT / 8; j++) {
                float p0 = fexp2(sc[j][2 * h] - mx), p1 = fexp2(sc[j][2 * h + 1] - mx);
                l[h] += p0 + p1;
                sc[j][2 * h] = p0, sc[j][2 * h + 1] = p1;
            }
        }
#pragma unroll
        for (int j = 0; j < KT / 8; j++) {
            unsigned a0 = packH2(sc[j][0], sc[j][1]), a1 = packH2(sc[j][2], sc[j][3]), bv[4];
            const __half *row = vb + (j * 8 + (lane & 7)) * D;
#pragma unroll
            for (int c = 0; c + 4 <= D8; c += 4) {
                ldm4t(bv, row + (c + (lane >> 3)) * 8);
#pragma unroll
                for (int x = 0; x < 4; x++) mma8(o[c + x], a0, a1, bv[x]);
            }
            constexpr int c2 = D8 / 4 * 4;
            if (D8 % 4 >= 2) {
                ldm2t(bv, row + (c2 + ((lane >> 3) & 1)) * 8);
                mma8(o[c2], a0, a1, bv[0]);
                mma8(o[c2 + 1], a0, a1, bv[1]);
            }
            if (D8 % 2) {
                ldm1t(bv, row + (D8 - 1) * 8);
                mma8(o[D8 - 1], a0, a1, bv[0]);
            }
        }
        if (kt + 1 < nt) store(s ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        float lt = l[h];
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        unsigned r = q0 + g + h * 8;
        if (r >= n) continue;
        float inv = 1.f / lt;
        __half *dst = out + (size_t)(off + r) * H + hh * D + tq * 2;
#pragma unroll
        for (int c = 0; c < D8; c++) *(unsigned *)(dst + c * 8) = packH2(o[c][2 * h] * inv, o[c][2 * h + 1] * inv);
    }
}

#define VF(D8)                                                                                                         \
    extern "C" __global__ void __launch_bounds__(256, 2) vg_flash_##D8(const __half *qkv, size_t plane, unsigned ld,       \
        unsigned off, unsigned n, __half *out, unsigned H) {                                                           \
        vgFlash<D8>(qkv, plane, ld, off, n, out, H);                                                                   \
    }
VF(8)
VF(9)
VF(16)
#endif

// The same attention with f32 math, one query a thread, 64 queries a block; D <= VA_D, D % 4 == 0.
#define VA_D 72
#define VA_KT 32
extern "C" __global__ void __launch_bounds__(64) vg_attn_ref(const __half *qkv, size_t plane, unsigned ld, unsigned off, unsigned n, __half *out, unsigned H, unsigned D) {
    __shared__ float4 ks[VA_KT][VA_D / 4], vs[VA_KT][VA_D / 4];
    unsigned hd4 = D / 4, hh = blockIdx.y, i = blockIdx.x * 64 + threadIdx.x;
    const __half *Q = qkv + ((size_t)hh * ld + off) * D, *K = Q + plane, *V = Q + 2 * plane;
    bool live = i < n;
    float4 q[VA_D / 4], o[VA_D / 4];
#pragma unroll
    for (int d = 0; d < VA_D / 4; d++) {
        q[d] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (live && d < hd4) {
            const __half *p = Q + (size_t)i * D + 4 * d;
            q[d] = make_float4(h2f(p, 0), h2f(p, 1), h2f(p, 2), h2f(p, 3));
        }
        o[d] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float m = -INFINITY, l = 0.f;
    for (unsigned k0 = 0; k0 < n; k0 += VA_KT) {
        unsigned nk = min((unsigned)VA_KT, n - k0);
        __syncthreads();
        for (unsigned e = threadIdx.x; e < VA_KT * hd4; e += 64) {
            unsigned j = e / hd4, d = e % hd4;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (j < nk) {
                const __half *pk = K + (size_t)(k0 + j) * D + 4 * d, *pv = V + (size_t)(k0 + j) * D + 4 * d;
                kv = make_float4(h2f(pk, 0), h2f(pk, 1), h2f(pk, 2), h2f(pk, 3));
                vv = make_float4(h2f(pv, 0), h2f(pv, 1), h2f(pv, 2), h2f(pv, 3));
            }
            ks[j][d] = kv;
            vs[j][d] = vv;
        }
        __syncthreads();
        float s[VA_KT], mx = m;
#pragma unroll
        for (int j = 0; j < VA_KT; j++) {
            float d = 0.f;
#pragma unroll
            for (int c = 0; c < VA_D / 4; c++)
                if (c < hd4) {
                    float4 k = ks[j][c];
                    d += q[c].x * k.x + q[c].y * k.y + q[c].z * k.z + q[c].w * k.w;
                }
            s[j] = j < nk ? d : -INFINITY;
            mx = fmaxf(mx, s[j]);
        }
        float corr = exp2f(m - mx);
        l *= corr;
#pragma unroll
        for (int c = 0; c < VA_D / 4; c++) o[c] = make_float4(o[c].x * corr, o[c].y * corr, o[c].z * corr, o[c].w * corr);
#pragma unroll
        for (int j = 0; j < VA_KT; j++) {
            float p = exp2f(s[j] - mx);
            l += p;
#pragma unroll
            for (int c = 0; c < VA_D / 4; c++)
                if (c < hd4) {
                    float4 v = vs[j][c];
                    o[c].x += p * v.x;
                    o[c].y += p * v.y;
                    o[c].z += p * v.z;
                    o[c].w += p * v.w;
                }
        }
        m = mx;
    }
    if (!live) return;
    float inv = 1.f / l;
    __half *dst = out + (size_t)(off + i) * H + hh * D;
#pragma unroll
    for (int d = 0; d < VA_D / 4; d++)
        if (d < hd4) {
            *(unsigned *)(dst + 4 * d) = packH2(o[d].x * inv, o[d].y * inv);
            *(unsigned *)(dst + 4 * d + 2) = packH2(o[d].z * inv, o[d].w * inv);
        }
}
