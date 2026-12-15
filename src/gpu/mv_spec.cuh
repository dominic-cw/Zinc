// Matvecs for the model's widths only: C (columns) is a compile-time constant, T threads
// share a row, each thread's C/16/T (int8) or C/8/T (bf16) 16-byte loads go out at once.
// Each thread sums j = t, t+T, ... in order and the tree is mv_warp's / mv_block's, so
// T = 32 (and T <= 32 when C/16 <= 32) matches mv_warp and T = 256 matches mv_block bit
// for bit. Named mvs_<fmt>_<C>_<T>; mv_spec.zig picks T (zn tune).


template <unsigned T> __device__ __forceinline__ unsigned specRow() { return T > 32 ? blockIdx.x : (blockIdx.x * blockDim.x + threadIdx.x) / T; }

// The first m of R rows' partial sums of a T-thread group into its first thread (T > 32:
// one row a block); b alternates the shared buffer, so one barrier a call.
template <unsigned T, unsigned R> __device__ __forceinline__ void rowSums(float (&v)[R], unsigned m, unsigned b) {
    __shared__ float part[2][R][T > 32 ? T / 32 : 1];
#pragma unroll
    for (unsigned r = 0; r < R; r++)
        if (r < m) {
            if (T <= 32) {
#pragma unroll
                for (int o = T == 32 ? 16 : T / 2; o > 0; o >>= 1) v[r] += __shfl_down_sync(0xffffffffu, v[r], o);
            } else {
                v[r] = warpSum(v[r]);
                if ((threadIdx.x & 31) == 0) part[b][r][threadIdx.x / 32] = v[r];
            }
        }
    if (T > 32) {
        __syncthreads();
        if (threadIdx.x < 32)
#pragma unroll
            for (unsigned r = 0; r < R; r++)
                if (r < m) v[r] = warpSum(threadIdx.x < T / 32 ? part[b][r][threadIdx.x] : 0.f);
    }
}

// Each kernel takes n rows of x ([n][C]) into y ([n][rows]). A T-thread group loads RW
// weight rows once, then takes R rows of x at a time (their loads in flight together, each
// shared by the RW rows): part(i, a) sums x row i into a[RW], each as the one-row kernel
// sums it. mvs: RW = 1, n = 1; mms (skinny rounds): RW and R by the registers they take.
// L: 16-byte x loads a weight load.
__host__ __device__ constexpr unsigned clampU(unsigned v, unsigned hi) { return v < 1 ? 1 : v > hi ? hi : v; }
// Weight rows a group takes in mms_ (they share each x load): float x only (L = 4: q8g,
// L = 2: bf16), as many as fit in registers.
template <unsigned N, unsigned T, unsigned L> __host__ __device__ constexpr unsigned skinnyRW() {
    return L == 4 ? (T > 32 ? clampU(4 / N, 4) : clampU(8 / N, 8)) : L == 2 && T <= 32 ? (N >= 8 ? 2 : clampU(16 / N, 4)) : L == 1 && T <= 32 && N >= 8 ? 2 : 1;
}

// Where x row i's sum for weight row `row` goes. One: one matrix's y ([n][rows]).
struct One {
    float *y;
    unsigned rows;
    __device__ __forceinline__ float *at(unsigned i, unsigned row) const { return y + (size_t)i * rows + row; }
};
// Group (mms_): an upload group's members (rows [0, e0), [e0, e1), [e1, e2), [e2, rows)),
// each to its own y ([n][its rows]); a matrix alone: e0 = e1 = e2 = rows.
struct Group {
    float *y0, *y1, *y2, *y3;
    unsigned e0, e1, e2, rows;
    __device__ __forceinline__ float *at(unsigned i, unsigned row) const {
        if (row < e0) return y0 + (size_t)i * e0 + row;
        if (row < e1) return y1 + (size_t)i * (e1 - e0) + row - e0;
        if (row < e2) return y2 + (size_t)i * (e2 - e1) + row - e1;
        return y3 + (size_t)i * (rows - e2) + row - e2;
    }
};

template <unsigned T, unsigned N, unsigned L, unsigned RW, class O, class F> __device__ __forceinline__ void rowsOut(O y, unsigned rows, unsigned row0, unsigned n, F part) {
    constexpr unsigned R = clampU(32 / (N * L), RW > 2 ? 8 / RW : 4);
    for (unsigned i0 = 0; i0 < n; i0 += R) {
        float acc[R * RW];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            float a[RW];
#pragma unroll
            for (unsigned q = 0; q < RW; q++) a[q] = 0.f;
            if (i0 + r < n) part(i0 + r, a);
#pragma unroll
            for (unsigned q = 0; q < RW; q++) acc[r * RW + q] = a[q];
        }
        rowSums<T, R * RW>(acc, (n - i0) * RW, (i0 / R) & 1);
        if (threadIdx.x % T == 0)
#pragma unroll
            for (unsigned r = 0; r < R; r++)
#pragma unroll
                for (unsigned q = 0; q < RW; q++)
                    if (i0 + r < n && row0 + q < rows) *y.at(i0 + r, row0 + q) = acc[r * RW + q];
    }
}

// The group's first row (T > 32: a block's), and row q's index clamped to a real one.
template <unsigned T, unsigned RW> __device__ __forceinline__ unsigned specRow0() { return specRow<T>() * RW; }
__device__ __forceinline__ unsigned clampRow(unsigned r, unsigned rows) { return r < rows ? r : rows - 1; }

// streaming 16-byte load for single-token decode weights (avoids polluting L1/L2)
#if defined(__clang__) || defined(ZINC_HIP)
__device__ __forceinline__ int4 ldcs4(const int4 *p) { return *p; }
__device__ __forceinline__ uint4 ldcsu4(const uint4 *p) { return *p; }
__device__ __forceinline__ uint2 ldcs2(const uint2 *p) { return *p; }
__device__ __forceinline__ unsigned ldcsu1(const unsigned *p) { return *p; }
#else
__device__ __forceinline__ int4 ldcs4(const int4 *p) { return __ldcs(p); }
__device__ __forceinline__ uint4 ldcsu4(const uint4 *p) { return __ldcs(p); }
__device__ __forceinline__ uint2 ldcs2(const uint2 *p) { return __ldcs(p); }
__device__ __forceinline__ unsigned ldcsu1(const unsigned *p) { return __ldcs(p); }
#endif

// int8 weights (scale per 64) x int8 activations (dp4a)
template <unsigned C, unsigned T, unsigned RW, class O, bool ONE = false> __device__ __forceinline__ void mvsQ8Q8(const unsigned char *w, const signed char *xq, const float *xs, O y, unsigned rows, unsigned n) {
    constexpr unsigned N = C / 16 / T;
    constexpr size_t RB = (C + C / 32 + 15) & ~15u;
    unsigned t = threadIdx.x % T, row0 = specRow0<T, RW>();
    if (T > 32 && row0 >= rows) return; // (T <= 32: rows clamped, no lane leaves a shuffle)
    if constexpr (ONE) {
        const int4 *xi = (const int4 *)xq;
        float acc[RW];
#pragma unroll
        for (unsigned q = 0; q < RW; q++) acc[q] = 0.f;
        if constexpr (T == 32 && C == 2048) {
            float xsl = xs[t];
            float ws[RW];
#pragma unroll
            for (unsigned q = 0; q < RW; q++) {
                const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
                ws[q] = __half2float(((const __half *)(r + C))[t]);
            }
#pragma unroll
            for (unsigned k = 0; k < N; k++) {
                unsigned j = t + k * T, si = (t >> 2) + 8 * k;
                int4 a = xi[j];
                float sx = __shfl_sync(0xffffffffu, xsl, si);
#pragma unroll
                for (unsigned q = 0; q < RW; q++) {
                    const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
                    int4 v = ldcs4(((const int4 *)r) + j);
                    float s = __shfl_sync(0xffffffffu, ws[q], si);
                    int d = __dp4a(v.x, a.x, 0);
                    d = __dp4a(v.y, a.y, d);
                    d = __dp4a(v.z, a.z, d);
                    d = __dp4a(v.w, a.w, d);
                    acc[q] += s * sx * (float)d;
                }
            }
        } else if constexpr (T == 32 && C == 4096) {
            float2 xsp = ((const float2 *)xs)[t];
            float ws0[RW], ws1[RW];
#pragma unroll
            for (unsigned q = 0; q < RW; q++) {
                const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
                unsigned pr = ((const unsigned *)(r + C))[t];
                ws0[q] = __half2float(__ushort_as_half((unsigned short)pr));
                ws1[q] = __half2float(__ushort_as_half((unsigned short)(pr >> 16)));
            }
            bool odd = (t >> 2) & 1;
#pragma unroll
            for (unsigned k = 0; k < N; k++) {
                unsigned j = t + k * T, ls = (t >> 3) + 4 * k;
                int4 a = xi[j];
                float x0 = __shfl_sync(0xffffffffu, xsp.x, ls), x1 = __shfl_sync(0xffffffffu, xsp.y, ls);
                float sx = odd ? x1 : x0;
#pragma unroll
                for (unsigned q = 0; q < RW; q++) {
                    const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
                    int4 v = ldcs4(((const int4 *)r) + j);
                    float s0 = __shfl_sync(0xffffffffu, ws0[q], ls), s1 = __shfl_sync(0xffffffffu, ws1[q], ls);
                    float s = odd ? s1 : s0;
                    int d = __dp4a(v.x, a.x, 0);
                    d = __dp4a(v.y, a.y, d);
                    d = __dp4a(v.z, a.z, d);
                    d = __dp4a(v.w, a.w, d);
                    acc[q] += s * sx * (float)d;
                }
            }
        } else {
            const float *si = xs;
#pragma unroll
            for (unsigned k = 0; k < N; k++) {
                unsigned j = t + k * T;
                int4 a = xi[j];
                float sx = si[j / 4];
#pragma unroll
                for (unsigned q = 0; q < RW; q++) {
                    const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
                    int4 v = ldcs4(((const int4 *)r) + j);
                    float s = __half2float(((const __half *)(r + C))[j / 4]);
                    int d = __dp4a(v.x, a.x, 0);
                    d = __dp4a(v.y, a.y, d);
                    d = __dp4a(v.z, a.z, d);
                    d = __dp4a(v.w, a.w, d);
                    acc[q] += s * sx * (float)d;
                }
            }
        }
        rowSums<T, RW>(acc, RW, 0);
        if (t == 0)
#pragma unroll
            for (unsigned q = 0; q < RW; q++)
                if (row0 + q < rows) *y.at(0, row0 + q) = acc[q];
        return;
    }
    int4 v[RW][N];
    float s[RW][N];
#pragma unroll
    for (unsigned q = 0; q < RW; q++) {
        const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
        const __half *sc = (const __half *)(r + C);
#pragma unroll
        for (unsigned k = 0; k < N; k++) v[q][k] = ldcs4(((const int4 *)r) + t + k * T);
#pragma unroll
        for (unsigned k = 0; k < N; k++) s[q][k] = __half2float(sc[(t + k * T) / 4]);
    }
    rowsOut<T, N, 1, RW, O>(y, rows, row0, n, [&](unsigned i, float(&acc)[RW]) {
        const int4 *xi = (const int4 *)(xq + (size_t)i * C);
        const float *si = xs + (size_t)i * (C / 64);
#pragma unroll
        for (unsigned k = 0; k < N; k++) {
            unsigned j = t + k * T;
            int4 a = xi[j];
            float sx = si[j / 4];
#pragma unroll
            for (unsigned q = 0; q < RW; q++) {
                int d = __dp4a(v[q][k].x, a.x, 0);
                d = __dp4a(v[q][k].y, a.y, d);
                d = __dp4a(v[q][k].z, a.z, d);
                d = __dp4a(v[q][k].w, a.w, d);
                acc[q] += s[q][k] * sx * (float)d;
            }
        }
    });
}

// 16 biased-4-bit codes (u = c + 8, c in -7..+7, packed 8 per u32: low nibbles = c0..c3,
// high nibbles = c4..c7) from 8 bytes into four signed int8x4 words for __dp4a.
// SWAR sign-extend ((u & 0x0f0f0f0f) + 0x78787878) ^ 0x80808080 has zero inter-byte carry.
__device__ __forceinline__ int4 q4Unpack16(const uint2 *p) {
    uint2 v = ldcs2(p);
    unsigned x0 = ((v.x & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
    unsigned x1 = (((v.x >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
    unsigned x2 = ((v.y & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
    unsigned x3 = (((v.y >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
    return make_int4((int)x0, (int)x1, (int)x2, (int)x3);
}

// int4 weights (q4g layout: C/2 packed bytes, then f16 scale per 64, padded to 16) x int8 act
template <unsigned C, unsigned T, unsigned RW, class O, bool ONE = false> __device__ __forceinline__ void mvsQ4Q8(const unsigned char *w, const signed char *xq, const float *xs, O y, unsigned rows, unsigned n) {
    constexpr unsigned N = C / 16 / T;
    constexpr size_t RB = (C / 2 + C / 32 + 15) & ~15u;
    unsigned t = threadIdx.x % T, row0 = specRow0<T, RW>();
    if (T > 32 && row0 >= rows) return;
    if constexpr (ONE) {
        const int4 *xi = (const int4 *)xq;
        float acc[RW];
#pragma unroll
        for (unsigned q = 0; q < RW; q++) acc[q] = 0.f;
        if constexpr (T == 32 && C == 2048) {
            float xsl = xs[t];
            float ws[RW];
#pragma unroll
            for (unsigned q = 0; q < RW; q++) {
                const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
                ws[q] = __half2float(((const __half *)(r + C / 2))[t]);
            }
#pragma unroll
            for (unsigned k = 0; k < N; k++) {
                unsigned j = t + k * T, si = (t >> 2) + 8 * k;
                int4 a = xi[j];
                float sx = __shfl_sync(0xffffffffu, xsl, si);
#pragma unroll
                for (unsigned q = 0; q < RW; q++) {
                    const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
                    int4 v = q4Unpack16((const uint2 *)(r + 8 * j));
                    float s = __shfl_sync(0xffffffffu, ws[q], si);
                    int d = __dp4a(v.x, a.x, 0);
                    d = __dp4a(v.y, a.y, d);
                    d = __dp4a(v.z, a.z, d);
                    d = __dp4a(v.w, a.w, d);
                    acc[q] += s * sx * (float)d;
                }
            }
        } else if constexpr (T == 32 && C == 4096) {
            float2 xsp = ((const float2 *)xs)[t];
            float ws0[RW], ws1[RW];
#pragma unroll
            for (unsigned q = 0; q < RW; q++) {
                const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
                unsigned pr = ((const unsigned *)(r + C / 2))[t];
                ws0[q] = __half2float(__ushort_as_half((unsigned short)pr));
                ws1[q] = __half2float(__ushort_as_half((unsigned short)(pr >> 16)));
            }
            bool odd = (t >> 2) & 1;
#pragma unroll
            for (unsigned k = 0; k < N; k++) {
                unsigned j = t + k * T, ls = (t >> 3) + 4 * k;
                int4 a = xi[j];
                float x0 = __shfl_sync(0xffffffffu, xsp.x, ls), x1 = __shfl_sync(0xffffffffu, xsp.y, ls);
                float sx = odd ? x1 : x0;
#pragma unroll
                for (unsigned q = 0; q < RW; q++) {
                    const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
                    int4 v = q4Unpack16((const uint2 *)(r + 8 * j));
                    float s0 = __shfl_sync(0xffffffffu, ws0[q], ls), s1 = __shfl_sync(0xffffffffu, ws1[q], ls);
                    float s = odd ? s1 : s0;
                    int d = __dp4a(v.x, a.x, 0);
                    d = __dp4a(v.y, a.y, d);
                    d = __dp4a(v.z, a.z, d);
                    d = __dp4a(v.w, a.w, d);
                    acc[q] += s * sx * (float)d;
                }
            }
        } else {
            const float *si = xs;
#pragma unroll
            for (unsigned k = 0; k < N; k++) {
                unsigned j = t + k * T;
                int4 a = xi[j];
                float sx = si[j / 4];
#pragma unroll
                for (unsigned q = 0; q < RW; q++) {
                    const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
                    int4 v = q4Unpack16((const uint2 *)(r + 8 * j));
                    float s = __half2float(((const __half *)(r + C / 2))[j / 4]);
                    int d = __dp4a(v.x, a.x, 0);
                    d = __dp4a(v.y, a.y, d);
                    d = __dp4a(v.z, a.z, d);
                    d = __dp4a(v.w, a.w, d);
                    acc[q] += s * sx * (float)d;
                }
            }
        }
        rowSums<T, RW>(acc, RW, 0);
        if (t == 0)
#pragma unroll
            for (unsigned q = 0; q < RW; q++)
                if (row0 + q < rows) *y.at(0, row0 + q) = acc[q];
        return;
    }
    int4 v[RW][N];
    float s[RW][N];
#pragma unroll
    for (unsigned q = 0; q < RW; q++) {
        const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
        const __half *sc = (const __half *)(r + C / 2);
#pragma unroll
        for (unsigned k = 0; k < N; k++) v[q][k] = q4Unpack16((const uint2 *)(r + 8 * (t + k * T)));
#pragma unroll
        for (unsigned k = 0; k < N; k++) s[q][k] = __half2float(sc[(t + k * T) / 4]);
    }
    rowsOut<T, N, 1, RW, O>(y, rows, row0, n, [&](unsigned i, float(&acc)[RW]) {
        const int4 *xi = (const int4 *)(xq + (size_t)i * C);
        const float *si = xs + (size_t)i * (C / 64);
#pragma unroll
        for (unsigned k = 0; k < N; k++) {
            unsigned j = t + k * T;
            int4 a = xi[j];
            float sx = si[j / 4];
#pragma unroll
            for (unsigned q = 0; q < RW; q++) {
                int d = __dp4a(v[q][k].x, a.x, 0);
                d = __dp4a(v[q][k].y, a.y, d);
                d = __dp4a(v[q][k].z, a.z, d);
                d = __dp4a(v[q][k].w, a.w, d);
                acc[q] += s[q][k] * sx * (float)d;
            }
        }
    });
}

// The 16 six-bit codes of a q6g chunk (code i at bit 6i of its 12 bytes, little-endian) as four
// int8 words, each holding 4 sign-extended codes in byte order (the int4 mvsQ8Q8 loads)
__device__ __forceinline__ int4 q6Unpack16(const unsigned *p) {
    const unsigned w[3] = {ldcsu1(p), ldcsu1(p + 1), ldcsu1(p + 2)};
    unsigned o[4] = {0, 0, 0, 0};
#pragma unroll
    for (unsigned i = 0; i < 16; i++) {
        const unsigned b = 6 * i, lo = b >> 5, off = b & 31;
        unsigned f = w[lo] >> off;
        if (off > 26) f |= w[lo + 1] << (32 - off);
        o[i / 4] |= ((unsigned)(((int)(f << 26)) >> 26) & 0xffu) << (8 * (i & 3));
    }
    return make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
}

// int6 weights (q6g layout: a row is C * 3/4 packed bytes, then a f16 scale per 64, padded to
// 16) x int8 activations (dp4a): mvsQ8Q8's loads, sums and scale math, 16 codes a 12-byte load
template <unsigned C, unsigned T, unsigned RW, class O, bool ONE = false> __device__ __forceinline__ void mvsQ6Q8(const unsigned char *w, const signed char *xq, const float *xs, O y, unsigned rows, unsigned n) {
    constexpr unsigned N = C / 16 / T;
    constexpr size_t RB = (C / 4 * 3 + C / 32 + 15) & ~15u;
    unsigned t = threadIdx.x % T, row0 = specRow0<T, RW>();
    if (T > 32 && row0 >= rows) return; // (T <= 32: rows clamped, no lane leaves a shuffle)
    if constexpr (ONE) {
        const int4 *xi = (const int4 *)xq;
        float acc[RW];
#pragma unroll
        for (unsigned q = 0; q < RW; q++) acc[q] = 0.f;
#pragma unroll
        for (unsigned k = 0; k < N; k++) {
            unsigned j = t + k * T;
            int4 a = xi[j];
            float sx = xs[j / 4];
#pragma unroll
            for (unsigned q = 0; q < RW; q++) {
                const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
                int4 v = q6Unpack16((const unsigned *)(r + 12 * j));
                float s = __half2float(((const __half *)(r + C / 4 * 3))[j / 4]);
                int d = __dp4a(v.x, a.x, 0);
                d = __dp4a(v.y, a.y, d);
                d = __dp4a(v.z, a.z, d);
                d = __dp4a(v.w, a.w, d);
                acc[q] += s * sx * (float)d;
            }
        }
        rowSums<T, RW>(acc, RW, 0);
        if (t == 0)
#pragma unroll
            for (unsigned q = 0; q < RW; q++)
                if (row0 + q < rows) *y.at(0, row0 + q) = acc[q];
        return;
    }
    int4 v[RW][N];
    float s[RW][N];
#pragma unroll
    for (unsigned q = 0; q < RW; q++) {
        const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
        const __half *sc = (const __half *)(r + C / 4 * 3);
#pragma unroll
        for (unsigned k = 0; k < N; k++) v[q][k] = q6Unpack16((const unsigned *)(r + 12 * (t + k * T)));
#pragma unroll
        for (unsigned k = 0; k < N; k++) s[q][k] = __half2float(sc[(t + k * T) / 4]);
    }
    rowsOut<T, N, 1, RW, O>(y, rows, row0, n, [&](unsigned i, float(&acc)[RW]) {
        const int4 *xi = (const int4 *)(xq + (size_t)i * C);
        const float *si = xs + (size_t)i * (C / 64);
#pragma unroll
        for (unsigned k = 0; k < N; k++) {
            unsigned j = t + k * T;
            int4 a = xi[j];
            float sx = si[j / 4];
#pragma unroll
            for (unsigned q = 0; q < RW; q++) {
                int d = __dp4a(v[q][k].x, a.x, 0);
                d = __dp4a(v[q][k].y, a.y, d);
                d = __dp4a(v[q][k].z, a.z, d);
                d = __dp4a(v[q][k].w, a.w, d);
                acc[q] += s[q][k] * sx * (float)d;
            }
        }
    });
}

// int8 weights, a scale per 32 (gl 5), float activations (the fine class); the weights as
// floats once when they fit in registers
template <unsigned C, unsigned T, unsigned RW, class O> __device__ __forceinline__ void mvsQ8G(const unsigned char *w, const float *x, O y, unsigned rows, unsigned n) {
    constexpr unsigned N = C / 16 / T;
    constexpr bool F = RW * N <= 4;
    constexpr size_t RB = (C + C / 16 + 15) & ~15u;
    unsigned t = threadIdx.x % T, row0 = specRow0<T, RW>();
    if (T > 32 && row0 >= rows) return;
    int4 v[RW][N];
    float s[RW][N];
    float4 f[RW][F ? 4 * N : 1];
#pragma unroll
    for (unsigned q = 0; q < RW; q++) {
        const unsigned char *r = w + clampRow(row0 + q, rows) * RB;
        const __half *sc = (const __half *)(r + C);
#pragma unroll
        for (unsigned k = 0; k < N; k++) v[q][k] = ldcs4(((const int4 *)r) + t + k * T);
#pragma unroll
        for (unsigned k = 0; k < N; k++) {
            s[q][k] = __half2float(sc[((t + k * T) << 4) >> 5]);
            if (F) {
                f[q][4 * k] = i8f4(v[q][k].x), f[q][4 * k + 1] = i8f4(v[q][k].y);
                f[q][4 * k + 2] = i8f4(v[q][k].z), f[q][4 * k + 3] = i8f4(v[q][k].w);
            }
        }
    }
    rowsOut<T, N, 4, RW, O>(y, rows, row0, n, [&](unsigned i, float(&acc)[RW]) ZI {
        const float4 *xi = (const float4 *)(x + (size_t)i * C);
#pragma unroll
        for (unsigned k = 0; k < N; k++) {
            const float4 *xx = xi + 4 * (t + k * T);
            float4 x0 = xx[0], x1 = xx[1], x2 = xx[2], x3 = xx[3];
#pragma unroll
            for (unsigned q = 0; q < RW; q++) {
                int4 c = v[q][k];
#ifndef ZINC_HIP
                if (!F) asm volatile("" : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w)); // converted here, not hoisted
#endif
                float part = F ? dot4f(f[q][4 * k], x0) + dot4f(f[q][4 * k + 1], x1) + dot4f(f[q][4 * k + 2], x2) + dot4f(f[q][4 * k + 3], x3)
                               : dot4i8(c.x, x0) + dot4i8(c.y, x1) + dot4i8(c.z, x2) + dot4i8(c.w, x3);
                acc[q] += s[q][k] * part;
            }
        }
    });
}

// bf16 weights, float activations
template <unsigned C, unsigned T, unsigned RW, class O, bool ONE = false> __device__ __forceinline__ void mvsBf16(const void *w, const float *x, O y, unsigned rows, unsigned n) {
    constexpr unsigned N = C / 8 / T;
    unsigned t = threadIdx.x % T, row0 = specRow0<T, RW>();
    if (T > 32 && row0 >= rows) return;
    if constexpr (ONE) {
        const float4 *xi = (const float4 *)x;
        float acc[RW];
#pragma unroll
        for (unsigned q = 0; q < RW; q++) acc[q] = 0.f;
#pragma unroll
        for (unsigned k = 0; k < N; k++) {
            unsigned j = t + k * T;
            float4 a = xi[2 * j], b = xi[2 * j + 1];
#pragma unroll
            for (unsigned q = 0; q < RW; q++) {
                const uint4 *r = (const uint4 *)((const unsigned short *)w + (size_t)clampRow(row0 + q, rows) * C);
                uint4 v = ldcsu4(r + j);
                acc[q] += half2dot<BF16>(v.x, a.x, a.y) + half2dot<BF16>(v.y, a.z, a.w) +
                          half2dot<BF16>(v.z, b.x, b.y) + half2dot<BF16>(v.w, b.z, b.w);
            }
        }
        rowSums<T, RW>(acc, RW, 0);
        if (t == 0)
#pragma unroll
            for (unsigned q = 0; q < RW; q++)
                if (row0 + q < rows) *y.at(0, row0 + q) = acc[q];
        return;
    }
    uint4 v[RW][N];
#pragma unroll
    for (unsigned q = 0; q < RW; q++) {
        const uint4 *r = (const uint4 *)((const unsigned short *)w + (size_t)clampRow(row0 + q, rows) * C);
#pragma unroll
        for (unsigned k = 0; k < N; k++) v[q][k] = r[t + k * T];
    }
    rowsOut<T, N, 2, RW, O>(y, rows, row0, n, [&](unsigned i, float(&acc)[RW]) {
        const float4 *xi = (const float4 *)(x + (size_t)i * C);
#pragma unroll
        for (unsigned k = 0; k < N; k++) {
            unsigned j = t + k * T;
            float4 a = xi[2 * j], b = xi[2 * j + 1];
#pragma unroll
            for (unsigned q = 0; q < RW; q++)
                acc[q] += half2dot<BF16>(v[q][k].x, a.x, a.y) + half2dot<BF16>(v[q][k].y, a.z, a.w) +
                          half2dot<BF16>(v[q][k].z, b.x, b.y) + half2dot<BF16>(v[q][k].w, b.z, b.w);
        }
    });
}

// mvs_<fmt>_<C>_<T>: one row of x; mms_<fmt>_<C>_<T>: n rows, RW weight rows a group, the
// rows of up to 4 members of an upload group each to its own y (Group).
#define MMS_OUT float *y0, float *y1, float *y2, float *y3, unsigned e0, unsigned e1, unsigned e2, unsigned rows, unsigned n
#define MMS_GROUP Group{y0, y1, y2, y3, e0, e1, e2, rows}
#define MVS_Q(C, T)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(256) mvs_q8q8_##C##_##T(const unsigned char *w, const signed char *xq,   \
                                                                         const float *xs, float *y, unsigned rows) {      \
        mvsQ8Q8<C, T, 1, One, true>(w, xq, xs, One{y, rows}, rows, 1);                                                    \
    }                                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) mvs_q8g_##C##_##T(const unsigned char *w, const float *x, float *y, \
                                                                        unsigned rows) {                                  \
        mvsQ8G<C, T, 1>(w, x, One{y, rows}, rows, 1);                                                                     \
    }                                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) mms_q8q8_##C##_##T(const unsigned char *w, const signed char *xq,   \
                                                                         const float *xs, MMS_OUT) {                      \
        mvsQ8Q8<C, T, skinnyRW<C / 16 / T, T, 1>()>(w, xq, xs, MMS_GROUP, rows, n);                                       \
    }                                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) mms_q8g_##C##_##T(const unsigned char *w, const float *x, MMS_OUT) { \
        mvsQ8G<C, T, skinnyRW<C / 16 / T, T, 4>()>(w, x, MMS_GROUP, rows, n);                                             \
    }
#define MVS_B(C, T)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(256) mvs_bf16_##C##_##T(const void *w, const float *x, float *y,         \
                                                                         unsigned rows) {                                 \
        mvsBf16<C, T, 1, One, true>(w, x, One{y, rows}, rows, 1);                                                         \
    }                                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) mms_bf16_##C##_##T(const void *w, const float *x, MMS_OUT) {        \
        mvsBf16<C, T, skinnyRW<C / 8 / T, T, 2>()>(w, x, MMS_GROUP, rows, n);                                             \
    }

// mvs_<fmt>_<C>_<T>_r<RW>: the one-row kernel with RW weight rows a group: x is read once
// for them and each thread has RW times the weight loads in flight. rowsOut keeps every
// row's sums the RW = 1 kernel's (same order, same tree), so the outputs are bit for bit.
// The RW = 1 names above do not move: gpu.zig looks some up by name.
#define MVS_RW_Q(C, T, RW)                                                                                                \
    extern "C" __global__ void __launch_bounds__(256) mvs_q8q8_##C##_##T##_r##RW(const unsigned char *w,                  \
                                                                                const signed char *xq, const float *xs,   \
                                                                                float *y, unsigned rows) {                \
        mvsQ8Q8<C, T, RW, One, true>(w, xq, xs, One{y, rows}, rows, 1);                                                   \
    }
#define MVS_RW_G(C, T, RW)                                                                                                \
    extern "C" __global__ void __launch_bounds__(256) mvs_q8g_##C##_##T##_r##RW(const unsigned char *w, const float *x,    \
                                                                               float *y, unsigned rows) {                 \
        mvsQ8G<C, T, RW>(w, x, One{y, rows}, rows, 1);                                                                    \
    }
#define MVS_RW_B(C, T, RW)                                                                                                \
    extern "C" __global__ void __launch_bounds__(256) mvs_bf16_##C##_##T##_r##RW(const void *w, const float *x, float *y, \
                                                                                 unsigned rows) {                         \
        mvsBf16<C, T, RW, One, true>(w, x, One{y, rows}, rows, 1);                                                        \
    }

// mvs_q6q8_<C>_<T> and mms_q6q8_<C>_<T>: MVS_Q's shapes over the q6g row (mvsQ6Q8)
#define MVS_Q6(C, T)                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvs_q6q8_##C##_##T(const unsigned char *w, const signed char *xq,   \
                                                                         const float *xs, float *y, unsigned rows) {      \
        mvsQ6Q8<C, T, 1, One, true>(w, xq, xs, One{y, rows}, rows, 1);                                                    \
    }                                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) mms_q6q8_##C##_##T(const unsigned char *w, const signed char *xq,   \
                                                                         const float *xs, MMS_OUT) {                      \
        mvsQ6Q8<C, T, skinnyRW<C / 16 / T, T, 1>(), Group, false>(w, xq, xs, MMS_GROUP, rows, n);                         \
    }

// mvs_q4q8_<C>_<T>[_r2] and mms_q4q8_<C>_<T>: MVS_Q's shapes over the q4g row (mvsQ4Q8)
#define MVS_Q4(C, T)                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvs_q4q8_##C##_##T(const unsigned char *w, const signed char *xq,   \
                                                                         const float *xs, float *y, unsigned rows) {      \
        mvsQ4Q8<C, T, 1, One, true>(w, xq, xs, One{y, rows}, rows, 1);                                                    \
    }                                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) mvs_q4q8_##C##_##T##_r2(const unsigned char *w, const signed char *xq, \
                                                                              const float *xs, float *y, unsigned rows) { \
        mvsQ4Q8<C, T, 2, One, true>(w, xq, xs, One{y, rows}, rows, 1);                                                    \
    }                                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) mms_q4q8_##C##_##T(const unsigned char *w, const signed char *xq,   \
                                                                         const float *xs, MMS_OUT) {                      \
        mvsQ4Q8<C, T, skinnyRW<C / 16 / T, T, 1>(), Group, false>(w, xq, xs, MMS_GROUP, rows, n);                         \
    }

// MVS_Q2 adds the RW = 2 form, MVS_Q24 also q8q8's RW = 4 where N = C/16/T <= 2 (its
// registers: v[RW][N] int4 + s[RW][N] + acc[R*RW]), MVS_B2 bf16's RW = 2. rwChoices
// mirrors these; mv_gen.zig picks the macro per shape.
#define MVS_Q2(C, T) MVS_Q(C, T) MVS_RW_Q(C, T, 2) MVS_RW_G(C, T, 2)
#define MVS_Q24(C, T) MVS_Q2(C, T) MVS_RW_Q(C, T, 4)
#define MVS_B2(C, T) MVS_B(C, T) MVS_RW_B(C, T, 2)
// Instances: descr.zig's widths x mv_spec.choices, generated by `zig build gen-mvspec`
// (src/gpu/mv_spec_instances.inc); a test checks the PTX has each.
#include "mv_spec_instances.inc"

// k_q6_unpack: q6g rows to the int8 rows uploadQ8 makes (the codes, the f16 scales, zero padding),
// one block a row; the int8 GEMMs then read a q6 weight through a scratch copy
extern "C" __global__ void __launch_bounds__(256) k_q6_unpack(const unsigned char *src, unsigned char *dst, unsigned rows, unsigned cols) {
    const size_t rb6 = ((size_t)cols / 4 * 3 + cols / 32 + 15) & ~(size_t)15;
    const size_t rb8 = ((size_t)cols + cols / 32 + 15) & ~(size_t)15;
    if (blockIdx.x >= rows) return;
    const unsigned char *s = src + blockIdx.x * rb6;
    unsigned char *d = dst + blockIdx.x * rb8;
    for (unsigned j = threadIdx.x; j < cols / 16; j += blockDim.x) ((int4 *)d)[j] = q6Unpack16((const unsigned *)(s + 12 * (size_t)j));
    const unsigned ns = cols / 64;
    for (unsigned j = threadIdx.x; j < ns; j += blockDim.x) ((unsigned short *)(d + cols))[j] = ((const unsigned short *)(s + cols / 4 * 3))[j];
    for (size_t j = cols + 2 * (size_t)ns + threadIdx.x; j < rb8; j += blockDim.x) d[j] = 0;
}

// k_q4_unpack: q4g rows to the int8 rows uploadQ8 makes, one block a row (for prefill GEMMs)
extern "C" __global__ void __launch_bounds__(256) k_q4_unpack(const unsigned char *src, unsigned char *dst, unsigned rows, unsigned cols) {
    const size_t rb4 = ((size_t)cols / 2 + cols / 32 + 15) & ~(size_t)15;
    const size_t rb8 = ((size_t)cols + cols / 32 + 15) & ~(size_t)15;
    if (blockIdx.x >= rows) return;
    const unsigned char *s = src + blockIdx.x * rb4;
    unsigned char *d = dst + blockIdx.x * rb8;
    for (unsigned j = threadIdx.x; j < cols / 16; j += blockDim.x) ((int4 *)d)[j] = q4Unpack16((const uint2 *)(s + 8 * (size_t)j));
    const unsigned ns = cols / 64;
    for (unsigned j = threadIdx.x; j < ns; j += blockDim.x) ((unsigned short *)(d + cols))[j] = ((const unsigned short *)(s + cols / 2))[j];
    for (size_t j = cols + 2 * (size_t)ns + threadIdx.x; j < rb8; j += blockDim.x) d[j] = 0;
}

// k_rows_scatter: a [n][crows] block of outputs into columns r0.. of a [n][rows] matrix
extern "C" __global__ void __launch_bounds__(256) k_rows_scatter(const float *src, float *dst, unsigned crows, unsigned rows, unsigned r0, unsigned n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * crows) return;
    dst[(i / crows) * rows + r0 + i % crows] = src[i];
}
