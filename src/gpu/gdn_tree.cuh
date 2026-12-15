// ---- speculative rounds through GDN: every node from the round's base state, read only ----
// A round's rows are branches back to back, each from the base (a chain is one): byte i of
// `tree` is branch i+1's first row (0: none). Nothing writes the state or the conv history;
// keep commits the kept rows in place (gdnRun), so a rejection costs nothing. Each node's
// arithmetic is k_gdn_conv_n's and k_gdn_head_n's (or _n128's) along its own branch.

// The first row of t's branch.
__device__ __forceinline__ unsigned treeStart(unsigned t, unsigned long long tree) {
    unsigned s = 0;
    for (int i = 0; i < 8; i++) {
        unsigned b = (unsigned)(tree >> (8 * i)) & 255u;
        if (b && b <= t && b > s) s = b;
    }
    return s;
}

// k_gdn_conv_n over a round: taps along the node's branch, then the base history.
extern "C" __global__ void k_gdn_conv_t(const float *raw, const float *conv, const float *hist, float *qkv, unsigned cd,
                                        unsigned K, unsigned n, unsigned long long tree) {
    unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    const float *w = conv + (size_t)ch * K;
    for (unsigned t = 0; t < n; t++) {
        int s0 = (int)treeStart(t, tree);
        float acc = w[K - 1] * raw[(size_t)t * cd + ch];
        for (unsigned k = 0; k + 1 < K; k++) {
            int j = (int)t - (int)(K - 1) + (int)k;
            float xv = j >= s0 ? raw[(size_t)j * cd + ch] : hist[(size_t)((int)K - 1 + j - s0) * cd + ch];
            acc += w[k] * xv;
        }
        qkv[(size_t)t * cd + ch] = siluf(acc);
    }
}

// The gated output of one head's column j (o from the state times q), as k_gdn_head_n's tail.
__device__ __forceinline__ void gdnTreeOut(float o, unsigned j, unsigned t, unsigned h, const float *z, const float *normw,
                                           float *o_all, unsigned dv, float eps, unsigned gate_silu, unsigned nv) {
    float inv = rsqrtf(blockSum(j < dv ? o * o : 0.f) / dv + eps);
    if (j < dv) {
        float zz = z[(size_t)t * nv * dv + h * dv + j];
        float gate = gate_silu ? siluf(zz) : sigm(zz);
        o_all[(size_t)t * nv * dv + h * dv + j] = normw[j] * (o * inv) * gate;
    }
}

// k_gdn_head_n over a round, any dk and dv: a branch starts from the base S on the scratch
// W (a thread its own column, so no sync).
extern "C" __global__ void k_gdn_head_t(const float *S_all, float *W_all, const float *qkv, unsigned cd, unsigned key_dim,
                                        const float *z, const float *a, const float *b, const float *a_exp,
                                        const float *dt_bias, const float *normw, float *o_all, unsigned dk, unsigned dv,
                                        unsigned rep, float eps, unsigned gate_silu, unsigned nv, unsigned n,
                                        unsigned long long tree) {
    extern __shared__ float sh[];
    unsigned h = blockIdx.x, j = threadIdx.x;
    const float *S0 = S_all + (size_t)h * dk * dv;
    float *S = W_all + (size_t)h * dk * dv;
    for (unsigned t = 0; t < n; t++) {
        const float *row = qkv + (size_t)t * cd;
        const float *qq = row + (h / rep) * dk, *kk = row + key_dim + (h / rep) * dk;
        if (j < dv && treeStart(t, tree) == t)
            for (unsigned i = 0; i < dk; i++) S[i * dv + j] = S0[i * dv + j];
        __syncthreads();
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
        gdnTreeOut(o, j, t, h, z, normw, o_all, dv, eps, gate_silu, nv);
    }
}

// k_gdn_head_n128 over a round: the column in registers, reloaded from S at each branch's
// start, never stored.
extern "C" __global__ void __launch_bounds__(128) k_gdn_head_t128(const float *S_all, const float *qkv, unsigned cd, unsigned key_dim,
                                                                  const float *z, const float *a, const float *b,
                                                                  const float *a_exp, const float *dt_bias, const float *normw,
                                                                  float *o_all, unsigned dv, unsigned rep, float eps,
                                                                  unsigned gate_silu, unsigned nv, unsigned n,
                                                                  unsigned long long tree) {
    __shared__ float sq[128], sk[128];
    unsigned h = blockIdx.x, j = threadIdx.x;
    const float *S = S_all + (size_t)h * 128 * dv;
    float c[128];
    for (unsigned t = 0; t < n; t++) {
        const float *row = qkv + (size_t)t * cd;
        if (treeStart(t, tree) == t)
#pragma unroll
            for (int i = 0; i < 128; i++) c[i] = j < dv ? S[i * dv + j] : 0.f;
        float qv = row[(h / rep) * 128 + j];
        float kv = row[key_dim + (h / rep) * 128 + j];
        // inline q/k l2norm matching k_l2norm_n (128 threads, blockSum) bit for bit
        float inv_q = 0.08838834764831845f * rsqrtf(blockSum(qv * qv) + 1e-6f);
        float inv_k = rsqrtf(blockSum(kv * kv) + 1e-6f);
        sq[j] = qv * inv_q;
        sk[j] = kv * inv_k;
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
        gdnTreeOut(o, j, t, h, z, normw, o_all, dv, eps, gate_silu, nv);
    }
}
