/* AVX2-table symbols on non-AVX2 targets (aarch64): oracle fallbacks, unused there
 * (kern.zig only builds the avx2 table on x86-64 v3), present so the TU links. */
#include "../quant/quant_bp3.h"
#include "../quant/quant_q4.h"
#include "../quant/quant_q8.h"
#include <string.h>

void quarry_gemv_bp3_avx2(const QuarryBp3Matrix *m, const int8_t *a, const int32_t *s, const float *c, float *y) { quarry_gemv_bp3_oracle(m, a, s, c, y); }
void zinc_gemv_bp2g_avx2(const QuarryBp2Matrix *m, const int8_t *a, const int32_t *s, const float *c, float *y) { zinc_gemv_bp2g_oracle(m, a, s, c, y); }
void zinc_gemv_q4_avx2(const ZincQ4Matrix *m, const int8_t *a, const int32_t *s, const float *c, float *y) { zinc_gemv_q4_oracle(m, a, s, c, y); }
void zinc_gemv_q8_avx2(const ZincQ8Matrix *m, const int8_t *a, const int32_t *s, const float *c, float *y) { zinc_gemv_q8_oracle(m, a, s, c, y); }
void zinc_quantize_act_g64_avx2(const float *x, size_t cols, int8_t *a, int32_t *s, float *c) { zinc_quantize_act_g64(x, cols, a, s, c); }
typedef const int8_t *const *Aq2;
typedef const int32_t *const *Sums2;
typedef const float *const *Scales2;
typedef float *const *Ys2;
void zinc_gemm_bp3_avx2(const QuarryBp3Matrix *m, size_t nt, Aq2 a, Sums2 s, Scales2 c, Ys2 y) { for (size_t t = 0; t < nt; t++) quarry_gemv_bp3_avx2(m, a[t], s[t], c[t], y[t]); }
void zinc_gemm_q4_avx2(const ZincQ4Matrix *m, size_t nt, Aq2 a, Sums2 s, Scales2 c, Ys2 y) { for (size_t t = 0; t < nt; t++) zinc_gemv_q4_avx2(m, a[t], s[t], c[t], y[t]); }
void zinc_gemm_bp2g_avx2(const QuarryBp2Matrix *m, size_t nt, Aq2 a, Sums2 s, Scales2 c, Ys2 y) { for (size_t t = 0; t < nt; t++) zinc_gemv_bp2g_avx2(m, a[t], s[t], c[t], y[t]); }
void zinc_gemm_q8_avx2(const ZincQ8Matrix *m, size_t nt, Aq2 a, Sums2 s, Scales2 c, Ys2 y) { for (size_t t = 0; t < nt; t++) zinc_gemv_q8_avx2(m, a[t], s[t], c[t], y[t]); }
