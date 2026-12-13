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

// exclusive count of flag over the workgroup before this thread; total: the whole count
uint scan(bool flag, out uint total) {
    uint ln = TID.x & 31, w = TID.x >> 5;
    uint m = warpBallot(flag);
    if (ln == 0) ws[w] = bitCount(m);
    barrier();
    if (w == 0) {
        uint v = ln < (BDIM.x >> 5) ? ws[ln] : 0, x = v;
        for (uint o = 1; o < 32; o <<= 1) {
            uint t = subgroupShuffleUp(x, o);
            if (ln >= o) x += t;
        }
        ws[ln] = x - v;
        if (ln == 31) ws[32] = x;
    }
    barrier();
    uint r = ws[w] + bitCount(m & ((1u << ln) - 1));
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
        // the bucket where the count from the top reaches need: lane l sums buckets
        // 255 - 8l .. 248 - 8l, a scan finds the lane, which walks its eight (the bucket and
        // count of the serial walk down from 255)
        if (tid < 32) {
            uint top = 255 - 8 * tid, loc = 0;
            for (uint j = 0; j < 8; j++) loc += hist[top - j];
            uint x = loc;
            for (uint o = 1; o < 32; o <<= 1) {
                uint t = subgroupShuffleUp(x, o);
                if (tid >= o) x += t;
            }
            uint before = x - loc;
            if (before < need && need <= before + loc) {
                uint cum = before, d = top - 7;
                for (uint j = 0; j < 8; j++) {
                    if (cum + hist[top - j] >= need) {
                        d = top - j;
                        break;
                    }
                    cum += hist[top - j];
                }
                s_need = need - cum;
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
    for (uint base = 0; base < n; base += BDIM.x) {
        uint i = base + tid, k = i < n ? ad_ord(sc.v[i]) : 0, eq_tot, tk_tot;
        bool gt = i < n && k > pre, eq = i < n && k == pre;
        uint er = scan(eq, eq_tot);
        bool take = gt || (eq && eq_seen + er < need);
        uint tr = scan(take, tk_tot);
        if (take) so.v[outn + tr] = i;
        outn += tk_tot;
        eq_seen += eq_tot;
    }
}
