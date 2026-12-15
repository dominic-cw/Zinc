// The top kb of n scores, ties to the lower index, ascending (math.selectTopK); every index
// when n <= kb. One workgroup: radix select of the kb-th score, then an ordered pass.
shared uint hist[256], ws[33], s_need, s_pre;

// bits that order as the floats do (+0 and -0 as one)
uint ad_ord(float f) {
    uint u = floatBitsToUint(f == 0.f ? 0.f : f);
    return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

// this warp's 32 ballot bits
uint warpBallot(bool f) {
    uvec4 b = subgroupBallot(f);
    return (gl_SubgroupInvocationID & 32) != 0 ? b.y : b.x;
}

// exclusive sum of per-thread count c over the workgroup; total: the whole sum
uint scanc(uint c, out uint total) {
    uint ln = TID.x & 31, w = TID.x >> 5;
    uint x = c;
    for (uint o = 1; o < 32; o <<= 1) {
        uint t = subgroupShuffleUp(x, o);
        if (ln >= o) x += t;
    }
    if (ln == 31) ws[w] = x;
    barrier();
    if (w == 0) {
        uint v = ln < (BDIM.x >> 5) ? ws[ln] : 0, s = v;
        for (uint o = 1; o < 32; o <<= 1) {
            uint t = subgroupShuffleUp(s, o);
            if (ln >= o) s += t;
        }
        ws[ln] = s - v;
        if (ln == 31) ws[32] = s;
    }
    barrier();
    uint r = ws[w] + (x - c);
    total = ws[32];
    barrier();
    return r;
}

void topk(uint64_t scores, uint n, uint64_t sel, uint kb) {
    uint tid = TID.x;
    F32 sc = F32(scores);
    U32 so = U32(sel);
    if (n <= kb) {
        for (uint i = tid; i < n; i += BDIM.x) so.v[i] = i;
        return;
    }
    uint pre = 0, mask = 0, need = kb;
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (uint i = tid; i < 256; i += BDIM.x) hist[i] = 0;
        barrier();
        for (uint i = tid; i < n; i += BDIM.x) {
            uint k = ad_ord(sc.v[i]);
            if ((k & mask) == pre) atomicAdd(hist[(k >> sh) & 255], 1u);
        }
        barrier();
        // warp 0 sums 8 buckets per lane from 255 down, scans across 32 lanes, then walks 8
        if (tid < 32u) {
            uint d0 = 255u - tid * 8u;
            uint ls = 0u;
            for (uint j = 0u; j < 8u; j++) ls += hist[d0 - j];
            uint cum = ls;
            for (uint o = 1u; o < 32u; o <<= 1) {
                uint t = subgroupShuffleUp(cum, o);
                if (tid >= o) cum += t;
            }
            uint prev = cum - ls;
            if ((prev < need && cum >= need) || (tid == 31u && cum < need)) {
                uint acc = prev, d = d0;
                for (uint j = 0u; j < 8u; j++) {
                    d = d0 - j;
                    if (acc + hist[d] >= need) break;
                    acc += hist[d];
                }
                s_need = need - acc;
                s_pre = pre | (d << sh);
            }
        }
        barrier();
        need = s_need;
        pre = s_pre;
        mask |= 255u << sh;
        barrier();
    }
    uint outn = 0, eq_seen = 0;
    for (uint base = 0; base < n; base += BDIM.x * 4u) {
        uint i0 = base + tid * 4u;
        uint gt_m = 0u, eq_m = 0u, eq_c = 0u;
        for (uint j = 0u; j < 4u; j++) {
            uint i = i0 + j;
            if (i < n) {
                uint k = ad_ord(sc.v[i]);
                if (k > pre) gt_m |= 1u << j;
                else if (k == pre) {
                    eq_m |= 1u << j;
                    eq_c++;
                }
            }
        }
        uint eq_tot, tk_tot;
        uint er = scanc(eq_c, eq_tot);
        uint tk_m = gt_m;
        uint e_at = eq_seen + er;
        for (uint j = 0u; j < 4u; j++) {
            if (((eq_m >> j) & 1u) != 0u) {
                if (e_at < need) tk_m |= 1u << j;
                e_at++;
            }
        }
        uint tk_c = bitCount(tk_m);
        uint tr = scanc(tk_c, tk_tot);
        uint w_at = outn + tr;
        for (uint j = 0u; j < 4u; j++) {
            if (((tk_m >> j) & 1u) != 0u) {
                so.v[w_at] = i0 + j;
                w_at++;
            }
        }
        outn += tk_tot;
        eq_seen += eq_tot;
    }
}
