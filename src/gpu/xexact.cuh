// The VRAM expert cache, bit for bit the CPU's experts (moe.expertBp, gemv_q4_oracle.c):
// int8 per 64 rounded half away (quant_bp3.c), one int32 dot per 64-column half, then
// (as ws)(dot - zp sum) folded in group order into two sums, silu by xeExp (math.zig expX),
// the k outputs summed in routing order. Float ops are _rn intrinsics: nothing contracts.
// Included by matvec.cu after rotSign.

// math.zig expX: Cody-Waite, Cephes polynomial, 2^k by bits; x clamped to [-87, 88]
__device__ __forceinline__ float xeExp(float x) {
    if (x != x) return x;
    x = x > 88.f ? 88.f : x;
    x = x < -87.f ? -87.f : x;
    float kf = __fsub_rn(__fadd_rn(__fmul_rn(x, 0x1.715476p+0f), 12582912.f), 12582912.f);
    float r = __fsub_rn(__fsub_rn(x, __fmul_rn(kf, 0x1.63p-1f)), __fmul_rn(kf, -0x1.bd0106p-13f));
    float p = 0x1.a0d2cep-13f;
    p = __fadd_rn(__fmul_rn(p, r), 0x1.6e879cp-10f);
    p = __fadd_rn(__fmul_rn(p, r), 0x1.111210p-7f);
    p = __fadd_rn(__fmul_rn(p, r), 0x1.555382p-5f);
    p = __fadd_rn(__fmul_rn(p, r), 0x1.555554p-3f);
    p = __fadd_rn(__fmul_rn(p, r), 0x1p-1f);
    float y = __fadd_rn(__fadd_rn(__fmul_rn(p, __fmul_rn(r, r)), r), 1.f);
    return __fmul_rn(y, __int_as_float((__float2int_rn(kf) + 127) << 23));
}

__device__ __forceinline__ float xeSilu(float x) { return __fmul_rn(x, __fdiv_rn(1.f, __fadd_rn(1.f, xeExp(-x)))); }

// roundf(v * inv) clamped to +-127, as quant_bp3.c
__device__ __forceinline__ signed char xeQ(float v, float inv) {
    float x = __fmul_rn(v, inv), t = truncf(x);
    if (fabsf(__fsub_rn(x, t)) >= 0.5f) t = __fadd_rn(t, copysignf(1.f, x));
    t = t < -127.f ? -127.f : t > 127.f ? 127.f : t;
    return (signed char)(int)t;
}

// a warp's 64 values (a, b: lane, 32 + lane) into q and their scale (times k if k != 1)
__device__ __forceinline__ void xeQuant64(float a, float b, signed char *q, float *qs, float k) {
    unsigned lane = threadIdx.x & 31;
    float m = fmaxf(fabsf(a), fabsf(b));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float inv = m == 0.f ? 0.f : __fdiv_rn(127.f, m);
    q[lane] = xeQ(a, inv);
    q[32 + lane] = xeQ(b, inv);
    float s = __fdiv_rn(m, 127.f);
    if (lane == 0) *qs = k == 1.f ? s : __fmul_rn(s, k);
}

// x [cols] as zinc_quantize_act_g64 does it (one warp per 64)
extern "C" __global__ void k_xe_quant(const float *x, signed char *xq, float *xs, unsigned cols) {
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= cols) return;
    xeQuant64(x[g * 64 + lane], x[g * 64 + 32 + lane], xq + g * 64, xs + g, 1.f);
}

// One cached matrix's rows for the hits i < count[0] (grid.y), in the file's own layout:
// 8x128 tiles (F = 2 BP2, 3 BP3, 4 Q4) at moff, their f16 scales at soff. A warp takes half
// a row tile (XE_RW = 4 rows); terms (one int32 dot per 64 columns) go L = 32 / P at a time
// (L = min(32, cols / 64)): lane s takes term t0 + s for rows p, p + P, ... and loads only
// their words (Q4: a word a row and step; BP2/BP3: the half's plane words); the terms go to
// shared memory and lane r folds row r's in order into acc[t & 1], as the CPU's acc[h].
#define XE_RW 4

// code bytes of 4 columns from a nibble of one bit plane (shifted variants save shifts)
__device__ __forceinline__ unsigned xeSpread(unsigned p) { return (p * 0x00204081u) & 0x01010101u; }
__device__ __forceinline__ unsigned xeSpread1(unsigned p) { return (p * 0x00408102u) & 0x02020202u; }
__device__ __forceinline__ unsigned xeSpread2(unsigned p) { return (p * 0x00810204u) & 0x04040404u; }

template <int F, int P>
__device__ __forceinline__ void xeRows(const unsigned char *tiles, const unsigned short *scales, const signed char *a8,
                                       const float *as, float *out, unsigned rows, unsigned cols, float zp, unsigned row0,
                                       float *T) {
    constexpr unsigned L = 32 / P, R = P >= XE_RW ? 1 : XE_RW / P, TB = F * 128;
    unsigned lane = threadIdx.x & 31, s = lane % L, p = lane / L;
    bool act = p < XE_RW; // (P > 4: lanes past the half's rows idle, reading row 0)
    unsigned pr = act ? p : 0;
    unsigned ng = cols / 128, nt = cols / 64, rt = row0 / 8, hr = (row0 / 4) & 1;
    float acc = 0.f;
    for (unsigned t0 = 0; t0 < nt; t0 += L) {
        unsigned t = t0 + s, g = t / 2, h = t % 2;
        bool tv = act && t < nt; // (cols / 64 not a power of two)
        if (!tv) t = g = h = 0;
        // x: 64 bytes, 16 words (A[2j], A[2j + 1]: columns of step j); Q4 takes them even/odd
        unsigned A[16];
        int sx = 0;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            int4 v = ((const int4 *)(a8 + 64 * t))[q];
            A[4 * q] = v.x, A[4 * q + 1] = v.y, A[4 * q + 2] = v.z, A[4 * q + 3] = v.w;
        }
#pragma unroll
        for (int j = 0; j < 16; j++) sx = __dp4a(0x01010101, (int)A[j], sx);
        if constexpr (F == 4)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned e = __byte_perm(A[2 * j], A[2 * j + 1], 0x6420), o = __byte_perm(A[2 * j], A[2 * j + 1], 0x7531);
                A[2 * j] = e, A[2 * j + 1] = o;
            }
        float xsc = as[t], off = __fmul_rn(zp, __int2float_rn(sx));
        // the half tile's words this lane's rows read, and their scales
        const unsigned char *tp = tiles + ((size_t)rt * ng + g) * TB + h * (TB / 2);
        const unsigned short *sp = scales + ((size_t)rt * ng + g) * 8 + hr * 4;
        unsigned W[8][F == 4 ? R : F]; // step j: Q4 a word a row; BP2/BP3 the half's planes
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if constexpr (F == 4) {
                const unsigned *w = (const unsigned *)(tp + 32 * j + 16 * hr);
                if constexpr (P == 1) {
                    uint4 v = __ldcs((const uint4 *)w);
                    W[j][0] = v.x, W[j][1] = v.y, W[j][2] = v.z, W[j][3] = v.w;
                } else
#pragma unroll
                    for (unsigned k = 0; k < R; k++) W[j][k] = __ldcs(w + pr + k * P);
            } else if constexpr (F == 2) {
                uint2 v = __ldcs((const uint2 *)(tp + 16 * j + 8 * hr));
                W[j][0] = v.x, W[j][1] = v.y;
            } else { // BP3: 12 bytes at 24 j + 12 hr (8-byte aligned either side)
                const unsigned char *b = tp + 24 * j + 12 * hr;
#if defined(__clang__) && !defined(ZINC_HIP) // zu2 merges the pair into a v2 load (uint2 does not here);
                // AL(b,8) would lie when hr=1 (b is only 4-aligned then). c = tp+24j is 8-aligned; the three
                // BP3 words are c, c+4, c+8 (hr=0) or c+12, c+16, c+20 (hr=1), all inside the tile's steps.
                const unsigned char *c = b - 12 * hr;
                zu2 v0 = *(const zu2 *)c, v1 = *(const zu2 *)(c + 8), v2 = *(const zu2 *)(c + 16);
                if (hr == 0) W[j][0] = v0.x, W[j][1] = v0.y, W[j][2] = v1.x;
                else W[j][0] = v1.y, W[j][1] = v2.x, W[j][2] = v2.y;
#else
                if (hr == 0) {
                    uint2 v = __ldcs((const uint2 *)b);
                    W[j][0] = v.x, W[j][1] = v.y, W[j][2] = __ldcs((const unsigned *)(b + 8));
                } else {
                    uint2 v = __ldcs((const uint2 *)(b + 4));
                    W[j][0] = __ldcs((const unsigned *)b), W[j][1] = v.x, W[j][2] = v.y;
                }
#endif
            }
        }
#pragma unroll
        for (unsigned k = 0; k < R; k++) {
            unsigned r = pr + k * P; // the row in the half
            float term = 0.f;
            if (tv && row0 + r < rows) {
                int d = 0;
                unsigned sh = 8 * r;
#pragma unroll
                for (int j = 0; j < 8; j++) { // step j: columns 8j..8j+7 of the half
                    unsigned lo, hi;
                    if constexpr (F == 4) {
                        unsigned v = W[j][k];
                        lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu; // even, odd columns
                    } else {
                        unsigned b0 = W[j][0] >> sh, b1 = W[j][1] >> sh;
                        lo = xeSpread(b0 & 15) | xeSpread1(b1 & 15);
                        hi = xeSpread((b0 >> 4) & 15) | xeSpread1((b1 >> 4) & 15);
                        if constexpr (F == 3) {
                            unsigned b2 = W[j][2] >> sh;
                            lo |= xeSpread2(b2 & 15);
                            hi |= xeSpread2((b2 >> 4) & 15);
                        }
                    }
                    d = __dp4a((int)lo, (int)A[2 * j], d);
                    d = __dp4a((int)hi, (int)A[2 * j + 1], d);
                }
                float gs = __fmul_rn(xsc, __half2float(__ushort_as_half(sp[r])));
                term = __fmul_rn(gs, __fsub_rn(__int2float_rn(d), off));
            }
            if (act) T[r * 33 + s] = term;
        }
        __syncwarp();
        // lanes 0..3 sum even terms (acc0), lanes 4..7 sum odd terms (acc1) in exact order
        if (lane < 2 * XE_RW) {
            unsigned r = lane & (XE_RW - 1), j0 = lane >> 2, lim = min(L, nt - t0);
            for (unsigned j = j0; j < lim; j += 2) acc = __fadd_rn(acc, T[r * 33 + j]);
        }
        __syncwarp();
    }
    float acc1 = __shfl_down_sync(0xffffffffu, acc, XE_RW);
    if (lane < XE_RW && row0 + lane < rows) out[row0 + lane] = __fadd_rn(acc, acc1);
}

template <int F>
__device__ __forceinline__ void xeRowsL(const unsigned char *tiles, const unsigned short *sc, const signed char *a8, const float *as,
                                        float *o, unsigned rows, unsigned cols, float zp, unsigned L, unsigned row0, float *T) {
    switch (L) {
    case 32: xeRows<F, 1>(tiles, sc, a8, as, o, rows, cols, zp, row0, T); break;
    case 16: xeRows<F, 2>(tiles, sc, a8, as, o, rows, cols, zp, row0, T); break;
    case 8: xeRows<F, 4>(tiles, sc, a8, as, o, rows, cols, zp, row0, T); break;
    case 4: xeRows<F, 8>(tiles, sc, a8, as, o, rows, cols, zp, row0, T); break;
    default: xeRows<F, 16>(tiles, sc, a8, as, o, rows, cols, zp, row0, T); break;
    }
}

extern "C" __global__ void __launch_bounds__(256) k_xe_mv(const unsigned char *pool, const unsigned *slots, const unsigned *count,
                                                          unsigned long long slot_bytes, unsigned long long moff, unsigned long long soff,
                                                          const signed char *xq, const float *xs, unsigned long long xstride, float *out,
                                                          unsigned rows, unsigned cols, float zp, unsigned L, unsigned fmt) {
    __shared__ float tm[8][XE_RW * 33];
    unsigned i = blockIdx.y;
    if (i >= count[0]) return;
    unsigned row0 = (blockIdx.x * 8 + threadIdx.x / 32) * XE_RW;
    if (row0 >= rows) return; // the whole warp
    const unsigned char *m = pool + (size_t)slots[i] * slot_bytes;
    const unsigned short *sc = (const unsigned short *)(m + soff);
    const signed char *a8 = xq + i * xstride;
    const float *as = xs + i * (xstride / 64);
    float *o = out + (size_t)i * rows, *T = tm[threadIdx.x / 32];
    if (fmt == 2) xeRowsL<2>(m + moff, sc, a8, as, o, rows, cols, zp, L, row0, T);
    else if (fmt == 3) xeRowsL<3>(m + moff, sc, a8, as, o, rows, cols, zp, L, row0, T);
    else xeRowsL<4>(m + moff, sc, a8, as, o, rows, cols, zp, L, row0, T);
}

// k_xe_mv over k_xloop_route's entries (ent [count][4] addresses: gate_up tiles, scales,
// down tiles, scales; which 0 or 2): a hit's slot or a miss's scratch slot. The same rows
// as k_xe_mv, so the same bits.
extern "C" __global__ void __launch_bounds__(256) k_xloop_mv(const unsigned long long *ent, unsigned which, const unsigned *count,
                                                             const signed char *xq, const float *xs, unsigned long long xstride,
                                                             float *out, unsigned rows, unsigned cols, float zp, unsigned L,
                                                             unsigned fmt) {
    __shared__ float tm[8][XE_RW * 33];
    unsigned i = blockIdx.y;
    if (i >= count[0]) return;
    unsigned row0 = (blockIdx.x * 8 + threadIdx.x / 32) * XE_RW;
    if (row0 >= rows) return; // the whole warp
    const unsigned char *m = (const unsigned char *)ent[4 * i + which];
    const unsigned short *sc = (const unsigned short *)ent[4 * i + which + 1];
    const signed char *a8 = xq + i * xstride;
    const float *as = xs + i * (xstride / 64);
    float *o = out + (size_t)i * rows, *T = tm[threadIdx.x / 32];
    if (fmt == 2) xeRowsL<2>(m, sc, a8, as, o, rows, cols, zp, L, row0, T);
    else if (fmt == 3) xeRowsL<3>(m, sc, a8, as, o, rows, cols, zp, L, row0, T);
    else xeRowsL<4>(m, sc, a8, as, o, rows, cols, zp, L, row0, T);
}

// act = silu(gate) * up per hit, int8 per 64 (one warp per group of 64)
extern "C" __global__ void k_xe_act(const float *gu, const unsigned *count, signed char *aq, float *as, unsigned I) {
    unsigned i = blockIdx.y;
    if (i >= count[0]) return;
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= I) return;
    const float *p = gu + (size_t)i * 2 * I + g * 64;
    float v0 = __fmul_rn(xeSilu(p[lane]), p[I + lane]);
    float v1 = __fmul_rn(xeSilu(p[32 + lane]), p[I + 32 + lane]);
    xeQuant64(v0, v1, aq + (size_t)i * I + g * 64, as + (size_t)i * (I / 64) + g, 1.f);
}

// s <- H s (rot.fwht), then int8 per 64 with the scales times 1/sqrt(n) (bpx.quantRot)
__device__ void xeRotQuant(float *s, unsigned n, signed char *q, float *qs) {
    unsigned h0 = 1;
    if (n >= 64 && (blockDim.x & 31) == 0) {
        __syncthreads();
        unsigned lane = threadIdx.x & 31;
        // stages h = 1..32 stay inside one warp (64 values = 2 per lane), exact IEEE order
        for (unsigned g = threadIdx.x >> 5; g < n / 64; g += blockDim.x >> 5) {
            unsigned base = g * 64 + 2 * lane;
            float a = s[base], b = s[base + 1];
            float v0 = __fadd_rn(a, b), v1 = __fsub_rn(a, b);
#pragma unroll
            for (unsigned mask = 1; mask < 32; mask <<= 1) {
                float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
                float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
                bool hi = (lane & mask) != 0;
                v0 = hi ? __fsub_rn(o0, v0) : __fadd_rn(v0, o0);
                v1 = hi ? __fsub_rn(o1, v1) : __fadd_rn(v1, o1);
            }
            s[base] = v0;
            s[base + 1] = v1;
        }
        h0 = 64;
    }
    for (unsigned h = h0; h < n; h <<= 1) {
        __syncthreads();
        for (unsigned j = threadIdx.x; j < n / 2; j += blockDim.x) {
            unsigned i = (j / h) * 2 * h + (j % h);
            float a = s[i], b = s[i + h];
            s[i] = __fadd_rn(a, b);
            s[i + h] = __fsub_rn(a, b);
        }
    }
    __syncthreads();
    float k = __fdiv_rn(1.f, __fsqrt_rn((float)n));
    for (unsigned g = threadIdx.x / 32; g < n / 64; g += blockDim.x / 32)
        xeQuant64(s[g * 64 + (threadIdx.x & 31)], s[g * 64 + 32 + (threadIdx.x & 31)], q + g * 64, qs + g, k);
}

// R x as int8 per 64 (one block, n <= ROT_MAX)
extern "C" __global__ void __launch_bounds__(1024) k_xe_rot_x(const float *x, signed char *xq, float *xs, unsigned n, unsigned seed) {
    __shared__ float s[ROT_MAX];
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) s[i] = __fmul_rn(x[i], rotSign(seed, i));
    xeRotQuant(s, n, xq, xs);
}

// k_xe_act with h rotated: one block per hit, I <= ROT_MAX
extern "C" __global__ void __launch_bounds__(1024) k_xe_act_rot(const float *gu, const unsigned *count, signed char *aq, float *as, unsigned I, unsigned seed) {
    __shared__ float s[ROT_MAX];
    unsigned i = blockIdx.x;
    if (i >= count[0]) return;
    const float *p = gu + (size_t)i * 2 * I;
    for (unsigned j = threadIdx.x; j < I; j += blockDim.x) s[j] = __fmul_rn(__fmul_rn(xeSilu(p[j]), p[I + j]), rotSign(seed, j));
    xeRotQuant(s, I, aq + (size_t)i * I, as + (size_t)i * (I / 64));
}

// y[j] = sum in routing order of w[o] * (expert o's row j): ord null, the hits in order
// (count[0] of them); else ord [n | codes], a code hit i or 0x80000000 | CPU row i (yc)
extern "C" __global__ void k_xe_sum(const float *yk, const float *yc, const unsigned *ord, const float *w, const unsigned *count,
                                    float *y, unsigned H) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    unsigned n = ord ? ord[0] : count[0];
    float s = 0.f;
    for (unsigned o = 0; o < n; o++) {
        unsigned e = ord ? ord[1 + o] : o;
        float v = e >> 31 ? yc[(size_t)(e & 0x7fffffffu) * H + j] : yk[(size_t)e * H + j];
        s = __fadd_rn(s, __fmul_rn(w[o], v));
    }
    y[j] = s;
}

// k_xe_sum for n rows (grid.y): row r's [n | codes] at ord + r (1 + mh), weights at
// w + r mh, hits' outputs at yk + r mh H; a CPU code indexes yc over every row
extern "C" __global__ void k_xe_sum_rows(const float *yk, const float *yc, const unsigned *ord, const float *w, float *y,
                                         unsigned H, unsigned mh) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (j >= H) return;
    const unsigned *o = ord + (size_t)r * (1 + mh);
    const float *wr = w + (size_t)r * mh, *yr = yk + (size_t)r * mh * H;
    float s = 0.f;
    for (unsigned i = 0; i < o[0]; i++) {
        unsigned e = o[1 + i];
        float v = e >> 31 ? yc[(size_t)(e & 0x7fffffffu) * H + j] : yr[(size_t)e * H + j];
        s = __fadd_rn(s, __fmul_rn(wr[i], v));
    }
    y[(size_t)r * H + j] = s;
}

// ---- Multi-row batched verify / serving experts (Issue #3): 1 weight load per distinct expert ----

// Group (row r, hit i) pairs across n <= 16 rows by physical slot/expert id.
// grp[0] = ng; grp[1 + g*18] = slot, [1] = cnt (1..16), [2+p] = (r << 4) | i.
extern "C" __global__ void __launch_bounds__(32) k_xe_group_rows(const unsigned *table, unsigned n, unsigned tstride, unsigned *grp) {
    __shared__ unsigned s_sl[128];
    __shared__ unsigned s_cnt[128];
    __shared__ unsigned s_pair[128][16];
    unsigned lane = threadIdx.x;
    unsigned ng = 0;
    for (unsigned r = 0; r < n; r++) {
        const unsigned *row = table + (size_t)r * tstride;
        unsigned c = row[0];
        for (unsigned i = 0; i < c; i++) {
            unsigned sl = row[1 + i];
            unsigned found = ng;
            for (unsigned base = 0; base < ng; base += 32) {
                unsigned g = base + lane;
                unsigned m = __ballot_sync(0xffffffffu, g < ng && s_sl[g] == sl && s_cnt[g] < 16);
                if (m) {
                    found = base + __ffs(m) - 1;
                    break;
                }
            }
            if (found == ng) {
                if (lane == 0) {
                    s_sl[ng] = sl;
                    s_cnt[ng] = 1;
                    s_pair[ng][0] = (r << 4) | i;
                }
                ng++;
            } else if (lane == 0) {
                unsigned p = s_cnt[found];
                s_pair[found][p] = (r << 4) | i;
                s_cnt[found] = p + 1;
            }
            __syncwarp();
        }
    }
    if (lane == 0) grp[0] = ng;
    for (unsigned g = 0; g < ng; g++) {
        unsigned cnt = s_cnt[g];
        unsigned *dst = grp + 1 + g * 18;
        if (lane == 0) dst[0] = s_sl[g];
        if (lane == 1) dst[1] = cnt;
        if (lane < cnt) dst[2 + lane] = s_pair[g][lane];
    }
}

template <int F>
__device__ __forceinline__ void xePrepAGrp(const signed char *a8, const float *as, unsigned cols, float zp,
                                           unsigned *sA, float *sSc, float *sOff) {
    unsigned nt = cols / 64;
    unsigned lim = (nt * 8 + 31u) & ~31u;
    for (unsigned idx = threadIdx.x; idx < lim; idx += blockDim.x) {
        bool ok = idx < nt * 8;
        unsigned t = ok ? (idx >> 3) : 0, j = idx & 7;
        uint2 v = ok ? ((const uint2 *)(a8 + (size_t)t * 64))[j] : make_uint2(0u, 0u);
        int sx = __dp4a(0x01010101, (int)v.x, 0);
        sx = __dp4a(0x01010101, (int)v.y, sx);
        sx += __shfl_xor_sync(0xffffffffu, sx, 4);
        sx += __shfl_xor_sync(0xffffffffu, sx, 2);
        sx += __shfl_xor_sync(0xffffffffu, sx, 1);
        if constexpr (F == 4) {
            unsigned e = __byte_perm(v.x, v.y, 0x6420), o = __byte_perm(v.x, v.y, 0x7531);
            v.x = e;
            v.y = o;
        }
        if (ok) {
            sA[16 * t + 2 * j] = v.x;
            sA[16 * t + 2 * j + 1] = v.y;
            if (j == 0) {
                sSc[t] = as[t];
                sOff[t] = __fmul_rn(zp, __int2float_rn(sx));
            }
        }
    }
}

template <int F, int P>
__device__ __forceinline__ void xeRowsGrp(const unsigned char *tiles, const unsigned short *scales,
                                          const unsigned (*sA)[512], const float (*sSc)[32], const float (*sOff)[32],
                                          unsigned pc, unsigned rows, unsigned cols, unsigned row0, float *T,
                                          float *out_vals) {
    constexpr unsigned L = 32 / P, R = P >= XE_RW ? 1 : XE_RW / P, TB = F * 128;
    unsigned lane = threadIdx.x & 31, s = lane % L, p = lane / L;
    bool act = p < XE_RW;
    unsigned pr = act ? p : 0;
    unsigned ng = cols / 128, nt = cols / 64, rt = row0 / 8, hr = (row0 / 4) & 1;
    float acc0[4] = { 0.f, 0.f, 0.f, 0.f };
    float acc1[4] = { 0.f, 0.f, 0.f, 0.f };
    for (unsigned t0 = 0; t0 < nt; t0 += L) {
        unsigned t = t0 + s, g = t / 2, h = t % 2;
        bool tv = act && t < nt;
        if (!tv) t = g = h = 0;
        const unsigned char *tp = tiles + ((size_t)rt * ng + g) * TB + h * (TB / 2);
        const unsigned short *sp = scales + ((size_t)rt * ng + g) * 8 + hr * 4;
        unsigned W[8][F == 4 ? R : F];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if constexpr (F == 4) {
                const unsigned *w = (const unsigned *)(tp + 32 * j + 16 * hr);
                if constexpr (P == 1) {
                    uint4 v = *(const uint4 *)w;
                    W[j][0] = v.x, W[j][1] = v.y, W[j][2] = v.z, W[j][3] = v.w;
                } else
#pragma unroll
                    for (unsigned k = 0; k < R; k++) W[j][k] = w[pr + k * P];
            } else if constexpr (F == 2) {
                uint2 v = *(const uint2 *)(tp + 16 * j + 8 * hr);
                W[j][0] = v.x, W[j][1] = v.y;
            } else {
                const unsigned char *b = tp + 24 * j + 12 * hr;
#if defined(__clang__) && !defined(ZINC_HIP)
                const unsigned char *c = b - 12 * hr;
                zu2 v0 = *(const zu2 *)c, v1 = *(const zu2 *)(c + 8), v2 = *(const zu2 *)(c + 16);
                if (hr == 0) W[j][0] = v0.x, W[j][1] = v0.y, W[j][2] = v1.x;
                else W[j][0] = v1.y, W[j][1] = v2.x, W[j][2] = v2.y;
#else
                if (hr == 0) {
                    uint2 v = *(const uint2 *)b;
                    W[j][0] = v.x, W[j][1] = v.y, W[j][2] = *(const unsigned *)(b + 8);
                } else {
                    uint2 v = *(const uint2 *)(b + 4);
                    W[j][0] = *(const unsigned *)b, W[j][1] = v.x, W[j][2] = v.y;
                }
#endif
            }
        }
        float wsf[R];
#pragma unroll
        for (unsigned k = 0; k < R; k++) wsf[k] = __half2float(__ushort_as_half(sp[pr + k * P]));
        for (unsigned u = 0; u < pc; u++) {
            unsigned A[16];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint4 v = ((const uint4 *)(sA[u] + 16 * t))[q];
                A[4 * q] = v.x, A[4 * q + 1] = v.y, A[4 * q + 2] = v.z, A[4 * q + 3] = v.w;
            }
            float xsc = sSc[u][t], off = sOff[u][t];
#pragma unroll
            for (unsigned k = 0; k < R; k++) {
                unsigned r = pr + k * P;
                float term = 0.f;
                if (tv && row0 + r < rows) {
                    int d = 0;
                    unsigned sh = 8 * r;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        unsigned lo, hi;
                        if constexpr (F == 4) {
                            unsigned v = W[j][k];
                            lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
                        } else {
                            unsigned b0 = W[j][0] >> sh, b1 = W[j][1] >> sh;
                            lo = xeSpread(b0 & 15) | xeSpread(b1 & 15) << 1;
                            hi = xeSpread((b0 >> 4) & 15) | xeSpread((b1 >> 4) & 15) << 1;
                            if constexpr (F == 3) {
                                unsigned b2 = W[j][2] >> sh;
                                lo |= xeSpread(b2 & 15) << 2;
                                hi |= xeSpread((b2 >> 4) & 15) << 2;
                            }
                        }
                        d = __dp4a((int)lo, (int)A[2 * j], d);
                        d = __dp4a((int)hi, (int)A[2 * j + 1], d);
                    }
                    float gs = __fmul_rn(xsc, wsf[k]);
                    term = __fmul_rn(gs, __fsub_rn(__int2float_rn(d), off));
                }
                if (act) T[r * 33 + s] = term;
            }
            __syncwarp();
            if (lane < XE_RW)
                for (unsigned j = 0; j < min(L, nt - t0); j += 2) {
                    acc0[u] = __fadd_rn(acc0[u], T[lane * 33 + j]);
                    acc1[u] = __fadd_rn(acc1[u], T[lane * 33 + j + 1]);
                }
            __syncwarp();
        }
    }
    if (lane < XE_RW)
        for (unsigned u = 0; u < pc; u++) out_vals[u] = __fadd_rn(acc0[u], acc1[u]);
}

template <int F>
__device__ __forceinline__ void xeRowsGrpL(const unsigned char *tiles, const unsigned short *sc,
                                           const unsigned (*sA)[512], const float (*sSc)[32], const float (*sOff)[32],
                                           unsigned pc, unsigned rows, unsigned cols, unsigned L, unsigned row0, float *T,
                                           float *out_vals) {
    switch (L) {
    case 32: xeRowsGrp<F, 1>(tiles, sc, sA, sSc, sOff, pc, rows, cols, row0, T, out_vals); break;
    case 16: xeRowsGrp<F, 2>(tiles, sc, sA, sSc, sOff, pc, rows, cols, row0, T, out_vals); break;
    case 8: xeRowsGrp<F, 4>(tiles, sc, sA, sSc, sOff, pc, rows, cols, row0, T, out_vals); break;
    case 4: xeRowsGrp<F, 8>(tiles, sc, sA, sSc, sOff, pc, rows, cols, row0, T, out_vals); break;
    default: xeRowsGrp<F, 16>(tiles, sc, sA, sSc, sOff, pc, rows, cols, row0, T, out_vals); break;
    }
}

template <int F>
__device__ __forceinline__ void xeMvGrpRun(const unsigned char *tiles, const unsigned short *sc, const unsigned *gd, unsigned cnt,
                                           const signed char *xq, const float *xs, unsigned long long xrow_stride,
                                           unsigned long long xhit_stride, float *out, unsigned out_row_stride,
                                           unsigned rows, unsigned cols, float zp, unsigned L, unsigned row0, float *T,
                                           unsigned (*sA)[512], float (*sSc)[32], float (*sOff)[32]) {
    unsigned lane = threadIdx.x & 31;
    for (unsigned p0 = 0; p0 < cnt; p0 += 4) {
        unsigned pc = min(4u, cnt - p0);
        for (unsigned u = 0; u < pc; u++) {
            unsigned pair = gd[2 + p0 + u], r = pair >> 4, hi = pair & 15u;
            size_t xoff = (size_t)r * xrow_stride + (size_t)hi * xhit_stride;
            xePrepAGrp<F>(xq + xoff, xs + xoff / 64, cols, zp, sA[u], sSc[u], sOff[u]);
        }
        __syncthreads();
        if (row0 < rows) {
            float vals[4];
            xeRowsGrpL<F>(tiles, sc, sA, sSc, sOff, pc, rows, cols, L, row0, T, vals);
            if (lane < XE_RW && row0 + lane < rows) {
                for (unsigned u = 0; u < pc; u++) {
                    unsigned pair = gd[2 + p0 + u], r = pair >> 4, hi = pair & 15u;
                    out[(size_t)r * out_row_stride + (size_t)hi * rows + row0 + lane] = vals[u];
                }
            }
        }
        __syncthreads();
    }
}

// Grouped multi-row expert matvec: loads each distinct expert's weights once across up to 4 rows at a time.
// Bit-exact to per-row k_xe_mv; cols <= 2048.
extern "C" __global__ void __launch_bounds__(256) k_xe_mv_grp(const unsigned char *pool, const unsigned *grp,
                                                              unsigned long long slot_bytes, unsigned long long moff,
                                                              unsigned long long soff, const signed char *xq, const float *xs,
                                                              unsigned long long xrow_stride, unsigned long long xhit_stride,
                                                              float *out, unsigned out_row_stride, unsigned rows, unsigned cols,
                                                              float zp, unsigned L, unsigned fmt) {
    __shared__ float tm[8][XE_RW * 33];
    __shared__ __align__(16) unsigned sA[4][512];
    __shared__ float sSc[4][32], sOff[4][32];
    unsigned g = blockIdx.y;
    if (g >= grp[0]) return;
    const unsigned *gd = grp + 1 + g * 18;
    unsigned sl = gd[0], cnt = gd[1];
    unsigned row0 = (blockIdx.x * 8 + threadIdx.x / 32) * XE_RW;
    const unsigned char *m = pool + (size_t)sl * slot_bytes;
    const unsigned short *sc = (const unsigned short *)(m + soff);
    float *T = tm[threadIdx.x / 32];
    if (fmt == 2) xeMvGrpRun<2>(m + moff, sc, gd, cnt, xq, xs, xrow_stride, xhit_stride, out, out_row_stride, rows, cols, zp, L, row0, T, sA, sSc, sOff);
    else if (fmt == 3) xeMvGrpRun<3>(m + moff, sc, gd, cnt, xq, xs, xrow_stride, xhit_stride, out, out_row_stride, rows, cols, zp, L, row0, T, sA, sSc, sOff);
    else xeMvGrpRun<4>(m + moff, sc, gd, cnt, xq, xs, xrow_stride, xhit_stride, out, out_row_stride, rows, cols, zp, L, row0, T, sA, sSc, sOff);
}

// Multi-row FWHT rotation + int8 quant of x (grid.x = rows, n <= ROT_MAX).
extern "C" __global__ void __launch_bounds__(1024) k_xe_rot_x_rows(const float *x, signed char *xq, float *xs, unsigned n, unsigned seed) {
    __shared__ float s[ROT_MAX];
    size_t r = blockIdx.x;
    const float *xr = x + r * n;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) s[i] = __fmul_rn(xr[i], rotSign(seed, i));
    xeRotQuant(s, n, xq + r * n, xs + r * (n / 64));
}

// Multi-row SiLU*up + FWHT rotation + int8 quant for n rows (grid.x = mh, grid.y = n, I <= ROT_MAX).
extern "C" __global__ void __launch_bounds__(1024) k_xe_act_rot_rows(const float *gu, const unsigned *table, unsigned tstride, unsigned mh,
                                                                     signed char *aq, float *as, unsigned I, unsigned seed) {
    __shared__ float s[ROT_MAX];
    unsigned r = blockIdx.y, i = blockIdx.x;
    if (i >= table[(size_t)r * tstride]) return;
    size_t idx = (size_t)r * mh + i;
    const float *p = gu + idx * 2 * I;
    for (unsigned j = threadIdx.x; j < I; j += blockDim.x) s[j] = __fmul_rn(__fmul_rn(xeSilu(p[j]), p[I + j]), rotSign(seed, j));
    xeRotQuant(s, I, aq + idx * I, as + idx * (I / 64));
}

// Multi-row SiLU*up + int8 quant for n rows (grid.z = n, grid.y = mh).
extern "C" __global__ void k_xe_act_rows(const float *gu, const unsigned *table, unsigned tstride, unsigned mh,
                                         signed char *aq, float *as, unsigned I) {
    unsigned r = blockIdx.z, i = blockIdx.y;
    if (i >= table[(size_t)r * tstride]) return;
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= I) return;
    size_t idx = (size_t)r * mh + i;
    const float *p = gu + idx * 2 * I + g * 64;
    float v0 = __fmul_rn(xeSilu(p[lane]), p[I + lane]);
    float v1 = __fmul_rn(xeSilu(p[32 + lane]), p[I + 32 + lane]);
    xeQuant64(v0, v1, aq + idx * I + g * 64, as + idx * (I / 64) + g, 1.f);
}

// Multi-row weighted sum for GPU-routed resident layers (grid.y = n).
extern "C" __global__ void k_xe_sum_routed_rows(const float *yk, const unsigned *table, unsigned tstride, const float *wts,
                                                unsigned wstride, float *y, unsigned H, unsigned mh) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (j >= H) return;
    unsigned cnt = table[(size_t)r * tstride];
    const float *wr = wts + (size_t)r * wstride;
    const float *yr = yk + (size_t)r * mh * H;
    float s = 0.f;
    for (unsigned i = 0; i < cnt; i++) s = __fadd_rn(s, __fmul_rn(wr[i], yr[(size_t)i * H + j]));
    y[(size_t)r * H + j] = s;
}
