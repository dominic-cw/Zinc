/* AVX2 expert kernels (x86-64-v3 class: AVX2 + F16C): the scalar oracles' math in the same
 * order, so results are bit-identical. One 8-row tile at a time: dots in vector lanes (one
 * lane a row), scaled per group as the oracle scales them; per-64 activation halves keep
 * separate float accumulators and are summed at the end, exactly as the oracles do.
 * BP2/BP3 look the activations up in nibble tables (lut_build). Q4 codes <= 15 go through
 * maddubs; Q8 codes reach 255, where maddubs would saturate, so they widen first and use
 * madd_epi16. */
#include "../quant/quant_bp3.h"
#include "../quant/quant_q4.h"
#include "../quant/quant_q8.h"
#include <math.h>
#include <string.h>
#if defined(__AVX2__) && defined(__F16C__)
#include <immintrin.h>
#endif

#if defined(__AVX2__) && defined(__F16C__)

static inline __m256 apply_half(__m256 y, __m256i dots, const uint16_t *sc, const uint16_t *ze,
                                float as, float zp, int32_t sum) {
    const __m256 ws = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)sc));
    const __m256 gs = _mm256_mul_ps(_mm256_set1_ps(as), ws);
    __m256 off;
    if (ze)
        off = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)ze)), _mm256_set1_ps((float)sum));
    else
        off = _mm256_mul_ps(_mm256_set1_ps(zp), _mm256_set1_ps((float)sum));
    return _mm256_add_ps(y, _mm256_mul_ps(gs, _mm256_sub_ps(_mm256_cvtepi32_ps(dots), off)));
}

static inline void store8(__m256 y, float *out, size_t r0, size_t rows) {
    if (r0 + 8 <= rows) {
        _mm256_storeu_ps(out + r0, y);
    } else {
        float tmp[8];
        _mm256_storeu_ps(tmp, y);
        for (size_t k = 0; r0 + k < rows; k++) out[r0 + k] = tmp[k];
    }
}

/* BP2/BP3 by activation-side nibble tables (CPU audit 12-11, F1): a = lo + 16 hi (lo 0..15,
 * hi -8..7), and per 4 columns a 16-entry byte table of subset sums of lo, one of hi. Every
 * plane byte of a step indexes the same 8 columns: pshufb puts each row's plane bytes side
 * by side ([p0,p1,p2,0]), their nibbles look the tables up, maddubs by [1,2,4,0] weighs the
 * planes. Integer dots are exact and scaled as the oracles scale them: the same bits. */
#define LUT_MAX_NG 64 /* 8192 columns (bpStep's cap): 64 KB of tables on the stack */
#define X_ 0x80

/* 64 B a step: [lo cols 0-3 | lo cols 4-7 | hi cols 0-3 | hi cols 4-7]. Entry i sums the
 * columns whose bit is set in i: pshufb by an index that is 0x80 (zero) where it is clear. */
static void lut_build(const int8_t *aq, size_t steps, uint8_t *tab) {
    static const uint8_t ix[4][32] = {
        { X_, 0, X_, 0, X_, 0, X_, 0, X_, 0, X_, 0, X_, 0, X_, 0, X_, 4, X_, 4, X_, 4, X_, 4, X_, 4, X_, 4, X_, 4, X_, 4 },
        { X_, X_, 1, 1, X_, X_, 1, 1, X_, X_, 1, 1, X_, X_, 1, 1, X_, X_, 5, 5, X_, X_, 5, 5, X_, X_, 5, 5, X_, X_, 5, 5 },
        { X_, X_, X_, X_, 2, 2, 2, 2, X_, X_, X_, X_, 2, 2, 2, 2, X_, X_, X_, X_, 6, 6, 6, 6, X_, X_, X_, X_, 6, 6, 6, 6 },
        { X_, X_, X_, X_, X_, X_, X_, X_, 3, 3, 3, 3, 3, 3, 3, 3, X_, X_, X_, X_, X_, X_, X_, X_, 7, 7, 7, 7, 7, 7, 7, 7 },
    };
    __m256i I[4];
    for (int j = 0; j < 4; j++) I[j] = _mm256_loadu_si256((const __m256i *)ix[j]);
    const __m256i nib = _mm256_set1_epi8(0x0F), x80 = _mm256_set1_epi8((char)0x80), eight = _mm256_set1_epi8(8);
    for (size_t s = 0; s < steps; s++) {
        const __m256i a = _mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)(aq + 8 * s)));
        const __m256i lo = _mm256_and_si256(a, nib);
        const __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(_mm256_xor_si256(a, x80), 4), nib), eight);
        __m256i tl = _mm256_shuffle_epi8(lo, I[0]), th = _mm256_shuffle_epi8(hi, I[0]);
        for (int j = 1; j < 4; j++) {
            tl = _mm256_add_epi8(tl, _mm256_shuffle_epi8(lo, I[j]));
            th = _mm256_add_epi8(th, _mm256_shuffle_epi8(hi, I[j]));
        }
        _mm256_store_si256((__m256i *)(tab + 64 * s), tl);
        _mm256_store_si256((__m256i *)(tab + 64 * s + 32), th);
    }
}

/* rows 0-3 in the low lane, 4-7 in the high. BP3: bytes 4p+r and 12+4p+r of a step, from the
 * loads at sub and sub + 8 (nothing past the step is read). BP2: 4p+r and 8+4p+r, one load. */
static const uint8_t lut_sh[2][32] = {
    { 0, 4, X_, X_, 1, 5, X_, X_, 2, 6, X_, X_, 3, 7, X_, X_, 8, 12, X_, X_, 9, 13, X_, X_, 10, 14, X_, X_, 11, 15, X_, X_ },
    { 0, 4, 8, X_, 1, 5, 9, X_, 2, 6, 10, X_, 3, 7, 11, X_, 4, 8, 12, X_, 5, 9, 13, X_, 6, 10, 14, X_, 7, 11, 15, X_ },
};
#undef X_

/* Tables built per call (0.25 us at 2048 columns), one row tile a pass: tables given once a
 * layer, or 2-4 tiles a pass, measured within noise out of cache, either sign. */
static inline __attribute__((always_inline)) void lut_gemv(const uint8_t *planes, const uint16_t *scales, const uint16_t *zeros,
                                                          size_t rows, size_t ng, size_t nrt, const int nb, const uint8_t *tab,
                                                          const int32_t *sum_a, const float *act_scale, float zp, float *out_y) {
    const size_t sb = nb == 3 ? 24 : 16;
    const __m256i M = _mm256_loadu_si256((const __m256i *)lut_sh[nb - 2]);
    const __m256i nib = _mm256_set1_epi8(0x0F), W = _mm256_set1_epi32(0x00040201), ones = _mm256_set1_epi16(1);
    for (size_t rt = 0; rt < nrt; rt++) {
        __m256 y[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = planes + (rt * ng + g) * 16 * sb;
            const size_t si = (rt * ng + g) * 8;
            for (int h = 0; h < 2; h++) {
                const __m128i *T = (const __m128i *)(tab + g * 1024 + (size_t)h * 512);
                __m256i accL = _mm256_setzero_si256(), accH = _mm256_setzero_si256();
                for (int s = 0; s < 8; s++) {
                    const uint8_t *sub = tile + (size_t)(8 * h + s) * sb;
                    const __m128i l0 = _mm_loadu_si128((const __m128i *)sub);
                    __m256i X = nb == 3 ? _mm256_inserti128_si256(_mm256_castsi128_si256(l0), _mm_loadu_si128((const __m128i *)(sub + 8)), 1)
                                        : _mm256_broadcastsi128_si256(l0);
                    X = _mm256_shuffle_epi8(X, M);
                    const __m256i lo = _mm256_and_si256(X, nib), hi = _mm256_and_si256(_mm256_srli_epi16(X, 4), nib);
                    const __m256i l = _mm256_add_epi8(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(T + 4 * s)), lo),
                                                      _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(T + 4 * s + 1)), hi));
                    const __m256i u = _mm256_add_epi8(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(T + 4 * s + 2)), lo),
                                                      _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(T + 4 * s + 3)), hi));
                    /* epi16 headroom: 8 steps x (120 x (1+2) or 64 x 4) */
                    accL = _mm256_add_epi16(accL, _mm256_maddubs_epi16(l, W));
                    accH = _mm256_add_epi16(accH, _mm256_maddubs_epi16(W, u));
                }
                const __m256i dots = _mm256_add_epi32(_mm256_madd_epi16(accL, ones), _mm256_slli_epi32(_mm256_madd_epi16(accH, ones), 4));
                y[h] = apply_half(y[h], dots, scales + si, zeros ? zeros + si : 0, act_scale[2 * g + h], zp, sum_a[2 * g + h]);
            }
        }
        store8(_mm256_add_ps(y[0], y[1]), out_y, rt * 8, rows);
    }
}

void quarry_gemv_bp3_avx2(const QuarryBp3Matrix *mat, const int8_t *aq, const int32_t *sum_a,
                          const float *act_scale, float *out_y) {
    if (mat->n_groups > LUT_MAX_NG) { /* past every caller's size: the oracle, same bits */
        quarry_gemv_bp3_oracle(mat, aq, sum_a, act_scale, out_y);
        return;
    }
    _Alignas(64) uint8_t tab[LUT_MAX_NG * 1024];
    lut_build(aq, mat->n_groups * 16, tab);
    lut_gemv(mat->planes, mat->scales_f16, mat->zeros_f16, mat->rows, mat->n_groups, mat->n_row_tiles, 3, tab,
             sum_a, act_scale, 3.5f, out_y);
}

void zinc_gemv_bp2g_avx2(const QuarryBp2Matrix *mat, const int8_t *aq, const int32_t *sum_a,
                         const float *scale, float *out_y) {
    if (mat->n_groups > LUT_MAX_NG) {
        zinc_gemv_bp2g_oracle(mat, aq, sum_a, scale, out_y);
        return;
    }
    _Alignas(64) uint8_t tab[LUT_MAX_NG * 1024];
    lut_build(aq, mat->n_groups * 16, tab);
    lut_gemv(mat->planes, mat->scales_f16, 0, mat->rows, mat->n_groups, mat->n_row_tiles, 2, tab, sum_a, scale, 1.5f, out_y);
}

/* Q4: codes <= 15 plain maddubs. chunk acc lanes: [r c0-3, r c4-7] pairs. */
static inline __m256i q4_combine(__m256i lo, __m256i hi) {
    const __m256i ev256 = _mm256_permutevar8x32_epi32(lo, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
    const __m256i od256 = _mm256_permutevar8x32_epi32(lo, _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7));
    const __m256i evh256 = _mm256_permutevar8x32_epi32(hi, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
    const __m256i odh256 = _mm256_permutevar8x32_epi32(hi, _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7));
    const __m128i ev = _mm256_castsi256_si128(_mm256_add_epi32(ev256, od256));
    const __m128i evh = _mm256_castsi256_si128(_mm256_add_epi32(evh256, odh256));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(ev), evh, 1);
}

void zinc_gemv_q4_avx2(const ZincQ4Matrix *mat, const int8_t *aq, const int32_t *sum_a,
                       const float *act_scale, float *out_y) {
    const size_t rows = mat->rows, ng = mat->n_groups, nrt = mat->n_row_tiles;
    const __m256i lo16 = _mm256_set1_epi16(0x000F), ones = _mm256_set1_epi16(1);
    for (size_t rt = 0; rt < nrt; rt++) {
        __m256 ylo = _mm256_setzero_ps(), yhi = _mm256_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = mat->nibbles + (rt * ng + g) * ZINC_Q4_TILE_BYTES;
            const int8_t *ag = aq + g * 128;
            const size_t si = (rt * ng + g) * 8;
            __m256i acc[2][2] = {};
            for (size_t s = 0; s < 16; s++) {
                const int ah = (int)(s >> 3);
                const __m256i act = _mm256_set1_epi64x((long long)(*(const int64_t *)(ag + s * 8)));
                for (int half = 0; half < 2; half++) {
                    const __m128i raw = _mm_loadu_si128((const __m128i *)(tile + s * 32 + half * 16));
                    const __m256i w = _mm256_cvtepu8_epi16(raw);
                    const __m256i c = _mm256_or_si256(_mm256_and_si256(w, lo16),
                                                      _mm256_slli_epi16(_mm256_srli_epi16(w, 4), 8));
                    acc[ah][half] = _mm256_add_epi32(acc[ah][half],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(c, act), ones));
                }
            }
            const uint16_t *ze = mat->zeros_f16 ? mat->zeros_f16 + si : 0;
            ylo = apply_half(ylo, q4_combine(acc[0][0], acc[0][1]), mat->scales_f16 + si, ze,
                             act_scale[2 * g], 7.5f, sum_a[2 * g]);
            yhi = apply_half(yhi, q4_combine(acc[1][0], acc[1][1]), mat->scales_f16 + si, ze,
                             act_scale[2 * g + 1], 7.5f, sum_a[2 * g + 1]);
        }
        store8(_mm256_add_ps(ylo, yhi), out_y, rt * 8, rows);
    }
}

/* Q8: codes to epi16 first (maddubs would saturate at code 255). acc[half][row pair]:
 * epi32 lanes [r0: 4 col pairs, r1: 4 col pairs]. */
void zinc_gemv_q8_avx2(const ZincQ8Matrix *mat, const int8_t *aq, const int32_t *sum_a,
                       const float *act_scale, float *out_y) {
    const size_t rows = mat->rows, ng = mat->n_groups, nrt = mat->n_row_tiles;
    for (size_t rt = 0; rt < nrt; rt++) {
        __m256 ylo = _mm256_setzero_ps(), yhi = _mm256_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = mat->codes + (rt * ng + g) * ZINC_Q8_TILE_BYTES;
            const int8_t *ag = aq + g * 128;
            const size_t si = (rt * ng + g) * 8;
            __m256i acc[2][4] = {};
            for (size_t s = 0; s < 16; s++) {
                const int ah = (int)(s >> 3);
                const __m256i acts = _mm256_cvtepi8_epi16(_mm_set1_epi64x((long long)(*(const int64_t *)(ag + s * 8))));
                for (int rp = 0; rp < 4; rp++) {
                    const __m256i codes = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(tile + s * 64 + rp * 16)));
                    acc[ah][rp] = _mm256_add_epi32(acc[ah][rp], _mm256_madd_epi16(codes, acts));
                }
            }
            __m256i dots[2];
            for (int ah = 0; ah < 2; ah++) {
                int32_t all[8] = {};
                for (int rp = 0; rp < 4; rp++) {
                    int32_t tmp[8];
                    _mm256_storeu_si256((__m256i *)tmp, acc[ah][rp]);
                    all[2 * rp] = tmp[0] + tmp[1] + tmp[2] + tmp[3];
                    all[2 * rp + 1] = tmp[4] + tmp[5] + tmp[6] + tmp[7];
                }
                dots[ah] = _mm256_loadu_si256((const __m256i *)all);
            }
            ylo = apply_half(ylo, dots[0], mat->scales_f16 + si, 0, act_scale[2 * g], 127.0f, sum_a[2 * g]);
            yhi = apply_half(yhi, dots[1], mat->scales_f16 + si, 0, act_scale[2 * g + 1], 127.0f, sum_a[2 * g + 1]);
        }
        store8(_mm256_add_ps(ylo, yhi), out_y, rt * 8, rows);
    }
}

/* Activation quantization (per 64), as zinc_quantize_act_g64: exact round half away from
 * zero by floor(|x|+0.5) with the sign put back (round_ps would be nearest-even). */
void zinc_quantize_act_g64_avx2(const float *x, size_t cols, int8_t *aq, int32_t *sum, float *scale) {
    const size_t na = 2 * ((cols + 127) / 128);
    memset(aq, 0, na * 64);
    const __m256i sign = _mm256_set1_epi32((int32_t)0x80000000u);
    for (size_t g = 0; g < na; g++) {
        const size_t s = g * 64;
        size_t n = s < cols ? cols - s : 0;
        if (n > 64) n = 64;
        if (n < 64) {
            float m = 0.0f;
            for (size_t i = 0; i < n; i++) {
                const float ax = fabsf(x[s + i]);
                m = ax > m ? ax : m;
            }
            const float inv = m == 0.0f ? 0.0f : 127.0f / m;
            int32_t t = 0;
            for (size_t i = 0; i < n; i++) {
                float q = roundf(x[s + i] * inv);
                q = q < -127.0f ? -127.0f : q > 127.0f ? 127.0f : q;
                aq[s + i] = (int8_t)q;
                t += (int32_t)q;
            }
            sum[g] = t;
            scale[g] = m / 127.0f;
            continue;
        }
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 64; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + s + i);
            mx = _mm256_max_ps(mx, _mm256_andnot_ps(_mm256_castsi256_ps(sign), v));
        }
        __m128 lo = _mm256_castps256_ps128(mx), hi = _mm256_extractf128_ps(mx, 1);
        __m128 m2 = _mm_max_ps(lo, hi);
        m2 = _mm_max_ps(m2, _mm_shuffle_ps(m2, m2, 0x4E));
        m2 = _mm_max_ps(m2, _mm_shuffle_ps(m2, m2, 0xB1));
        const float m = _mm_cvtss_f32(m2);
        const float inv = m == 0.0f ? 0.0f : 127.0f / m;
        const __m256 invv = _mm256_set1_ps(inv);
        const __m256 halfv = _mm256_set1_ps(0.5f);
        const __m256 lov = _mm256_set1_ps(-127.0f), hiv = _mm256_set1_ps(127.0f);
        __m256i tot = _mm256_setzero_si256();
        __m256i qv[8];
        for (int j = 0; j < 8; j++) {
            const __m256 v = _mm256_loadu_ps(x + s + j * 8);
            const __m256 prod = _mm256_mul_ps(v, invv);
            const __m256 ax = _mm256_andnot_ps(_mm256_castsi256_ps(sign), prod);
            __m256 rmag = _mm256_floor_ps(_mm256_add_ps(ax, halfv));
            rmag = _mm256_min_ps(rmag, _mm256_set1_ps(127.0f));
            const __m256 sgn = _mm256_and_ps(prod, _mm256_castsi256_ps(sign));
            __m256 q = _mm256_or_ps(rmag, sgn);
            q = _mm256_max_ps(q, lov);
            q = _mm256_min_ps(q, hiv);
            qv[j] = _mm256_cvtps_epi32(q);
            tot = _mm256_add_epi32(tot, qv[j]);
        }
        /* packs_epi32 leaves [lo128, hi128] interleave; store the four 128-bit pieces of
         * each 16-wide pack in order: 0-15 from qv0-3's low halves, 16-31 their high halves
         * is wrong -- p0 = [qv0.lo, qv1.lo, qv0.hi, qv1.hi] as epi16; storing p0,p1,p2,p3
         * epi16 packs in group order then fixing lanes is fragile, so store per 8 instead. */
        for (int j = 0; j < 8; j++) {
            int32_t qi[8];
            _mm256_storeu_si256((__m256i *)qi, qv[j]);
            for (int k = 0; k < 8; k++) aq[s + j * 8 + k] = (int8_t)qi[k];
        }
        const __m128i tlo = _mm256_castsi256_si128(tot), thi = _mm256_extracti128_si256(tot, 1);
        const __m128i ts = _mm_add_epi32(tlo, thi);
        const __m128i th = _mm_add_epi32(ts, _mm_shuffle_epi32(ts, 0x4E));
        sum[g] = _mm_cvtsi128_si32(_mm_add_epi32(th, _mm_shuffle_epi32(th, 0xB1)));
        scale[g] = m / 127.0f;
    }
}

typedef const int8_t *const *Aq;
typedef const int32_t *const *Sums;
typedef const float *const *Scales;
typedef float *const *Ys;

/* Batched BP3/Q4: 4 tokens at a time, each weight tile read and unpacked once for the
 * four (the AVX2 analogue of gemm_bpx_avx512.c). Integer dots and per-group float
 * scaling keep lut_gemv's / zinc_gemv_q4_avx2's order, so y is bit-identical to gemv;
 * tails (<4) and BP3 past the LUT size run the gemv loop. BP2/Q8 stay one gemv a token. */
#define GEMM_NB 4

static void bp3_gemm4(const QuarryBp3Matrix *m, Aq aq, Sums sum, Scales scale, Ys y) {
    static _Thread_local _Alignas(64) uint8_t tab[GEMM_NB][LUT_MAX_NG * 1024];
    const size_t ng = m->n_groups;
    for (int t = 0; t < GEMM_NB; t++) lut_build(aq[t], ng * 16, tab[t]);
    const __m256i M = _mm256_loadu_si256((const __m256i *)lut_sh[1]);
    const __m256i nib = _mm256_set1_epi8(0x0F), W = _mm256_set1_epi32(0x00040201), ones = _mm256_set1_epi16(1);
    const uint16_t *ze = m->zeros_f16;
    for (size_t rt = 0; rt < m->n_row_tiles; rt++) {
        __m256 yv[GEMM_NB][2];
        for (int t = 0; t < GEMM_NB; t++) yv[t][0] = yv[t][1] = _mm256_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = m->planes + (rt * ng + g) * 16 * 24;
            const size_t si = (rt * ng + g) * 8;
            for (int h = 0; h < 2; h++) {
                __m256i accL[GEMM_NB], accH[GEMM_NB];
                for (int t = 0; t < GEMM_NB; t++) accL[t] = accH[t] = _mm256_setzero_si256();
                for (int s = 0; s < 8; s++) {
                    const uint8_t *sub = tile + (size_t)(8 * h + s) * 24;
                    __m256i X = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)sub)),
                                                        _mm_loadu_si128((const __m128i *)(sub + 8)), 1);
                    X = _mm256_shuffle_epi8(X, M);
                    const __m256i lo = _mm256_and_si256(X, nib), hi = _mm256_and_si256(_mm256_srli_epi16(X, 4), nib);
                    for (int t = 0; t < GEMM_NB; t++) {
                        const __m128i *T = (const __m128i *)(tab[t] + g * 1024 + (size_t)h * 512);
                        const __m256i l = _mm256_add_epi8(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(T + 4 * s)), lo),
                                                          _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(T + 4 * s + 1)), hi));
                        const __m256i u = _mm256_add_epi8(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(T + 4 * s + 2)), lo),
                                                          _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(T + 4 * s + 3)), hi));
                        accL[t] = _mm256_add_epi16(accL[t], _mm256_maddubs_epi16(l, W));
                        accH[t] = _mm256_add_epi16(accH[t], _mm256_maddubs_epi16(W, u));
                    }
                }
                for (int t = 0; t < GEMM_NB; t++) {
                    const __m256i dots = _mm256_add_epi32(_mm256_madd_epi16(accL[t], ones), _mm256_slli_epi32(_mm256_madd_epi16(accH[t], ones), 4));
                    yv[t][h] = apply_half(yv[t][h], dots, m->scales_f16 + si, ze ? ze + si : 0, scale[t][2 * g + h], 3.5f, sum[t][2 * g + h]);
                }
            }
        }
        for (int t = 0; t < GEMM_NB; t++) store8(_mm256_add_ps(yv[t][0], yv[t][1]), y[t], rt * 8, m->rows);
    }
}

void zinc_gemm_bp3_avx2(const QuarryBp3Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    size_t t = 0;
    if (m->n_groups <= LUT_MAX_NG)
        for (; t + GEMM_NB <= nt; t += GEMM_NB) bp3_gemm4(m, aq + t, sum + t, scale + t, y + t);
    for (; t < nt; t++) quarry_gemv_bp3_avx2(m, aq[t], sum[t], scale[t], y[t]);
}

static void q4_gemm4(const ZincQ4Matrix *m, Aq aq, Sums sum, Scales scale, Ys y) {
    const size_t ng = m->n_groups;
    const __m256i lo16 = _mm256_set1_epi16(0x000F), ones = _mm256_set1_epi16(1);
    const uint16_t *ze = m->zeros_f16;
    for (size_t rt = 0; rt < m->n_row_tiles; rt++) {
        __m256 ylo[GEMM_NB], yhi[GEMM_NB];
        for (int t = 0; t < GEMM_NB; t++) ylo[t] = yhi[t] = _mm256_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = m->nibbles + (rt * ng + g) * ZINC_Q4_TILE_BYTES;
            const size_t si = (rt * ng + g) * 8;
            __m256i acc[GEMM_NB][2][2];
            for (int t = 0; t < GEMM_NB; t++) for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) acc[t][a][b] = _mm256_setzero_si256();
            for (size_t s = 0; s < 16; s++) {
                const int ah = (int)(s >> 3);
                for (int half = 0; half < 2; half++) {
                    const __m128i raw = _mm_loadu_si128((const __m128i *)(tile + s * 32 + half * 16));
                    const __m256i w = _mm256_cvtepu8_epi16(raw);
                    const __m256i c = _mm256_or_si256(_mm256_and_si256(w, lo16), _mm256_slli_epi16(_mm256_srli_epi16(w, 4), 8));
                    for (int t = 0; t < GEMM_NB; t++) {
                        const __m256i act = _mm256_set1_epi64x((long long)(*(const int64_t *)(aq[t] + g * 128 + s * 8)));
                        acc[t][ah][half] = _mm256_add_epi32(acc[t][ah][half], _mm256_madd_epi16(_mm256_maddubs_epi16(c, act), ones));
                    }
                }
            }
            for (int t = 0; t < GEMM_NB; t++) {
                ylo[t] = apply_half(ylo[t], q4_combine(acc[t][0][0], acc[t][0][1]), m->scales_f16 + si, ze ? ze + si : 0, scale[t][2 * g], 7.5f, sum[t][2 * g]);
                yhi[t] = apply_half(yhi[t], q4_combine(acc[t][1][0], acc[t][1][1]), m->scales_f16 + si, ze ? ze + si : 0, scale[t][2 * g + 1], 7.5f, sum[t][2 * g + 1]);
            }
        }
        for (int t = 0; t < GEMM_NB; t++) store8(_mm256_add_ps(ylo[t], yhi[t]), y[t], rt * 8, m->rows);
    }
}

void zinc_gemm_q4_avx2(const ZincQ4Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    size_t t = 0;
    for (; t + GEMM_NB <= nt; t += GEMM_NB) q4_gemm4(m, aq + t, sum + t, scale + t, y + t);
    for (; t < nt; t++) zinc_gemv_q4_avx2(m, aq[t], sum[t], scale[t], y[t]);
}
void zinc_gemm_bp2g_avx2(const QuarryBp2Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) zinc_gemv_bp2g_avx2(m, aq[t], sum[t], scale[t], y[t]);
}
void zinc_gemm_q8_avx2(const ZincQ8Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) zinc_gemv_q8_avx2(m, aq[t], sum[t], scale[t], y[t]);
}

#else
/* non-AVX2 targets (aarch64): the avx2 table is never built there, but the
 * symbols must exist for the x86 builds' link and stay absent here harmlessly:
 * provide oracle fallbacks so any stray reference resolves to scalar math. */
#include "../oracle/gemv_oracle_avx2_fallback.h"
#endif
