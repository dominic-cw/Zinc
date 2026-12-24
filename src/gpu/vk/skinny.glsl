// Skinny multiplies (rounds, a few rows of X), included by matvec.comp: mmw_* (T 32, a warp
// a row) and mmb_* (T 256, a workgroup a row), SK rows of X a workgroup; each row's sum is
// mv_warp's / mv_block's, same ops in the same order.
#define SK 8
#if defined(QQ) || defined(Q4Q8) || defined(Q6Q8)
PC { ptr w, xq, xs, y; uint rows, cols, n; } p;
#else
PC { ptr w, x, y; uint rows, cols, n, gl; } p;
#endif
shared float sk_part[SK][T / 32];
void main() {
    uint row = T == 32 ? GIDX / 32 : BID.x, t = TID.x % T, t0 = BID.y * SK, cols = p.cols;
    if (T == 32 && row >= p.rows) return;
    uint nt = min(SK, p.n - t0);
    precise float acc[SK];
    for (uint i = 0; i < SK; i++) acc[i] = 0.f;
#if defined(QQ) || defined(Q4Q8) || defined(Q6Q8)
#if defined(Q4Q8)
    uint64_t r = p.w + uint64_t(row) * q4gRowBytes(cols);
    F16 sc = F16(r + uint64_t(cols >> 1));
#elif defined(Q6Q8)
    uint64_t r = p.w + uint64_t(row) * q6gRowBytes(cols);
    F16 sc = F16(r + uint64_t((cols >> 2) * 3u));
#else
    uint64_t r = p.w + uint64_t(row) * q8gRowBytes(cols, 6);
    I32x4 rv = I32x4(r);
    F16 sc = F16(r + cols);
#endif
    // each row count gets a loop of its own (no test a row, the row's addresses made once):
    // same ops in the same order whatever the count
#if defined(Q4Q8)
#define SK_V q4Unpack16(r + uint64_t(j) * 8ul)
#elif defined(Q6Q8)
#define SK_V q6Unpack16(r + uint64_t(j) * 12ul)
#else
#define SK_V rv.v[j]
#endif
#define SK_LOOP(N) \
    for (uint j = t; j < cols / 16; j += T) { \
        ivec4 v = SK_V; \
        float s = float(sc.v[j / 4]); \
        [[unroll]] for (uint i = 0; i < N; i++) { \
            ivec4 a = I32x4(xq[i]).v[j]; \
            int d = dp4a(v.x, a.x, 0); \
            d = dp4a(v.y, a.y, d); \
            d = dp4a(v.z, a.z, d); \
            d = dp4a(v.w, a.w, d); \
            acc[i] += s * F32(xs[i]).v[j / 4] * float(d); \
        } \
    }
    uint64_t xq[SK], xs[SK];
    [[unroll]] for (uint i = 0; i < SK; i++) {
        xq[i] = p.xq + uint64_t(t0 + i) * cols;
        xs[i] = p.xs + uint64_t(t0 + i) * (cols / 64) * 4;
    }
    if (nt == 1) SK_LOOP(1)
    else if (nt == 2) SK_LOOP(2)
    else if (nt == 3) SK_LOOP(3)
    else if (nt == 4) SK_LOOP(4)
    else if (nt == 5) SK_LOOP(5)
    else if (nt == 6) SK_LOOP(6)
    else if (nt == 7) SK_LOOP(7)
    else SK_LOOP(8)
#elif defined(Q8)
    uint gl = p.gl;
    uint64_t r = p.w + uint64_t(row) * q8gRowBytes(cols, gl);
    I32x4 rv = I32x4(r);
    F16 sc = F16(r + cols);
    for (uint j = t; j < cols / 16; j += T) {
        ivec4 v = rv.v[j];
        float s = float(sc.v[(j << 4) >> gl]);
        for (uint i = 0; i < SK; i++)
            if (i < nt) {
                F32x4 xx = F32x4(p.x + uint64_t(t0 + i) * cols * 4);
                acc[i] += s * (dot4i8(v.x, xx.v[4 * j]) + dot4i8(v.y, xx.v[4 * j + 1]) + dot4i8(v.z, xx.v[4 * j + 2]) + dot4i8(v.w, xx.v[4 * j + 3]));
            }
    }
#else
    uint64_t base = uint64_t(row) * cols;
#if E != 2
    if ((cols & 7) == 0) {
        U32x4 rr = U32x4(p.w + base * 2);
        for (uint j = t; j < cols / 8; j += T) {
            uvec4 v = rr.v[j];
            for (uint i = 0; i < SK; i++)
                if (i < nt) {
                    F32x4 xr = F32x4(p.x + uint64_t(t0 + i) * cols * 4);
                    vec4 a = xr.v[2 * j], b = xr.v[2 * j + 1];
                    acc[i] += half2dot(v.x, a.x, a.y) + half2dot(v.y, a.z, a.w) + half2dot(v.z, b.x, b.y) + half2dot(v.w, b.z, b.w);
                }
        }
    } else
#else
    if ((cols & 3) == 0) {
        F32x4 rr = F32x4(p.w + base * 4);
        for (uint j = t; j < cols / 4; j += T) {
            vec4 v = rr.v[j];
            for (uint i = 0; i < SK; i++)
                if (i < nt) acc[i] += dot(v, F32x4(p.x + uint64_t(t0 + i) * cols * 4).v[j]);
        }
    } else
#endif
    {
        for (uint j = t; j < cols; j += T) {
            float wv = elem(p.w, base + j);
            for (uint i = 0; i < SK; i++)
                if (i < nt) acc[i] += wv * F32(p.x + uint64_t(t0 + i) * cols * 4).v[j];
        }
    }
#endif
    for (uint i = 0; i < SK; i++)
        if (i < nt) {
            float s = warpSum(acc[i]);
            if (T == 32 && (TID.x & 31) == 0) F32(p.y + (uint64_t(t0 + i) * p.rows + row) * 4).v[0] = s;
            if (T > 32 && (TID.x & 31) == 0) sk_part[i][TID.x / 32] = s;
        }
    if (T == 32) return;
    barrier();
    if (TID.x < 32)
        for (uint i = 0; i < SK; i++)
            if (i < nt) {
                float s = warpSum(TID.x < T / 32 ? sk_part[i][TID.x] : 0.f);
                if (TID.x == 0) F32(p.y + (uint64_t(t0 + i) * p.rows + row) * 4).v[0] = s;
            }
}
