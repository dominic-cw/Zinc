// Packed 4-bit (q4g64) and 6-bit (q6g64) trunk weight row strides and 16-code unpackers,
// matching src/gpu/mv_spec.cuh bit for bit.
uint64_t q4gRowBytes(uint cols) { return (uint64_t(cols >> 1) + uint64_t(cols >> 5) + 15ul) & ~15ul; }
uint64_t q6gRowBytes(uint cols) { return (uint64_t((cols >> 2) * 3u) + uint64_t(cols >> 5) + 15ul) & ~15ul; }

// 16 biased-4-bit codes (u = c + 8, c in -7..+7, low nibbles = c0..c3, high nibbles = c4..c7)
// from 8 bytes into four signed int8x4 words.
ivec4 q4Unpack16(ptr p) {
    uvec2 v = U32x2(p).v[0];
    uint x0 = ((v.x & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
    uint x1 = (((v.x >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
    uint x2 = ((v.y & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
    uint x3 = (((v.y >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
    return ivec4(int(x0), int(x1), int(x2), int(x3));
}

// 16 signed 6-bit codes (code i at bit 6i of 12 little-endian bytes) into four signed int8x4 words.
ivec4 q6Unpack16(ptr p) {
    U32 wp = U32(p);
    uint w0 = wp.v[0], w1 = wp.v[1], w2 = wp.v[2];
    uint o0 = (uint(bitfieldExtract(int(w0), 0, 6)) & 0xffu) |
              ((uint(bitfieldExtract(int(w0), 6, 6)) & 0xffu) << 8) |
              ((uint(bitfieldExtract(int(w0), 12, 6)) & 0xffu) << 16) |
              ((uint(bitfieldExtract(int(w0), 18, 6)) & 0xffu) << 24);
    uint c5 = (w0 >> 30) | (w1 << 2);
    uint o1 = (uint(bitfieldExtract(int(w0), 24, 6)) & 0xffu) |
              ((uint(bitfieldExtract(int(c5), 0, 6)) & 0xffu) << 8) |
              ((uint(bitfieldExtract(int(w1), 4, 6)) & 0xffu) << 16) |
              ((uint(bitfieldExtract(int(w1), 10, 6)) & 0xffu) << 24);
    uint c10 = (w1 >> 28) | (w2 << 4);
    uint o2 = (uint(bitfieldExtract(int(w1), 16, 6)) & 0xffu) |
              ((uint(bitfieldExtract(int(w1), 22, 6)) & 0xffu) << 8) |
              ((uint(bitfieldExtract(int(c10), 0, 6)) & 0xffu) << 16) |
              ((uint(bitfieldExtract(int(w2), 2, 6)) & 0xffu) << 24);
    uint o3 = (uint(bitfieldExtract(int(w2), 8, 6)) & 0xffu) |
              ((uint(bitfieldExtract(int(w2), 14, 6)) & 0xffu) << 8) |
              ((uint(bitfieldExtract(int(w2), 20, 6)) & 0xffu) << 16) |
              ((uint(bitfieldExtract(int(w2), 26, 6)) & 0xffu) << 24);
    return ivec4(int(o0), int(o1), int(o2), int(o3));
}
