// Packed codes to f16 pairs, scaled. A code c (biased to be non-negative) OR'd into 0x6400 is
// the f16 1024 + c exactly, so one subtract takes the bias off exactly and one multiply rounds.

// 4 int8 codes: pairs (0, 2), (1, 3)
uvec2 i8ToF16(uint v, f16vec2 s) {
    const uint M = 0x64006400u;
    const f16vec2 b = f16vec2(1152.0hf);
    uint q0 = ((v & 0x00FF00FFu) ^ 0x00800080u) | M, q1 = (((v >> 8) & 0x00FF00FFu) ^ 0x00800080u) | M;
    return uvec2(packFloat2x16((unpackFloat2x16(q0) - b) * s), packFloat2x16((unpackFloat2x16(q1) - b) * s));
}
// 8 4-bit codes c to c - 8: pairs of the codes in bits (0, 16), (8, 24), (4, 20), (12, 28)
uvec4 q4ToF16(uint v, f16vec2 s) {
    const uint M = 0x64006400u, L = 0x000F000Fu;
    const f16vec2 b = f16vec2(1032.0hf);
    uint p0 = (v & L) | M, p1 = ((v >> 8) & L) | M, p2 = ((v >> 4) & L) | M, p3 = ((v >> 12) & L) | M;
    return uvec4(packFloat2x16((unpackFloat2x16(p0) - b) * s), packFloat2x16((unpackFloat2x16(p1) - b) * s),
                 packFloat2x16((unpackFloat2x16(p2) - b) * s), packFloat2x16((unpackFloat2x16(p3) - b) * s));
}
// the same to c - 7.5, as 2c - 15 at half the scale: a 0.5 added after the bias is folded into
// it (AMD's Windows compiler), and 1031.5 is no f16
uvec4 q4hToF16(uint v, f16vec2 s) {
    const uint M = 0x64006400u, L = 0x001E001Eu;
    const f16vec2 b = f16vec2(1039.0hf);
    s *= 0.5hf;
    uint p0 = ((v << 1) & L) | M, p1 = ((v >> 7) & L) | M, p2 = ((v >> 3) & L) | M, p3 = ((v >> 11) & L) | M;
    return uvec4(packFloat2x16((unpackFloat2x16(p0) - b) * s), packFloat2x16((unpackFloat2x16(p1) - b) * s),
                 packFloat2x16((unpackFloat2x16(p2) - b) * s), packFloat2x16((unpackFloat2x16(p3) - b) * s));
}
