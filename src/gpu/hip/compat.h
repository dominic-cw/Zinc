// matvec.cu under hipRTC (RDNA, wave32) with no ROCm headers; under nvrtc (the NVIDIA-platform
// test run) the same portable fallbacks. Included as "zinc_hip_compat.h" when ZINC_HIP is set.
#pragma once
#ifndef INFINITY
#ifdef __CUDACC_RTC__
#define INFINITY __int_as_float(0x7f800000)
#else
#define INFINITY __builtin_inff()
#endif
#endif
#ifdef __CUDACC_RTC__
#include <cuda_fp16.h>
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610
__device__ __forceinline__ int zdp4a_nv(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
#define zdp4a_port(a, b, c) zdp4a_nv(a, b, c)
#else
#define zdp4a_port(a, b, c) zdp4a_generic(a, b, c)
#endif
#else // AMD: hipRTC brings __half and the HIP runtime without any ROCm headers on disk
#define __shfl_down_sync(m, ...) __shfl_down(__VA_ARGS__)
#define __shfl_up_sync(m, ...) __shfl_up(__VA_ARGS__)
#define __shfl_xor_sync(m, ...) __shfl_xor(__VA_ARGS__)
#define __shfl_sync(m, ...) __shfl(__VA_ARGS__)
#define __ballot_sync(m, p) ((unsigned)__ballot(p))
#define __syncwarp() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront"); __builtin_amdgcn_wave_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront"); } while (0)
template <class T> __device__ __forceinline__ T __ldcs(const T *p) { return *p; }
template <class T> __device__ __forceinline__ T __ldcv(const T *p) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    return *p;
}
#if defined(__GFX11__) || defined(__GFX12__)
#define zdp4a_port(a, b, c) __builtin_amdgcn_sudot4(true, (a), true, (b), (c), false)
#define ZHIP_WMMA 1
typedef int zhip_i32x8 __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
typedef int zhip_i32x2 __attribute__((ext_vector_type(2)));
typedef zhip_i32x2 zhip_wmma_frag;
#define ZHIP_WMMA_ROW(e, lane) (8u * ((lane) >> 4) + (unsigned)(e))
__device__ __forceinline__ zhip_wmma_frag zhip_wmma_load(const signed char *base, unsigned stride, unsigned lane, unsigned k16) {
    return *(const zhip_i32x2 *)__builtin_assume_aligned(base + (lane & 15) * stride + k16 + (lane >> 4) * 8, 8);
}
__device__ __forceinline__ zhip_i32x8 zhip_wmma_s8(zhip_wmma_frag a, zhip_wmma_frag b, zhip_i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#else
typedef int zhip_i32x4 __attribute__((ext_vector_type(4)));
typedef zhip_i32x4 zhip_wmma_frag;
#define ZHIP_WMMA_ROW(e, lane) (2u * (unsigned)(e) + ((lane) >> 4))
__device__ __forceinline__ zhip_wmma_frag zhip_wmma_load(const signed char *base, unsigned stride, unsigned lane, unsigned k16) {
    return *(const zhip_i32x4 *)__builtin_assume_aligned(base + (lane & 15) * stride + k16, 16);
}
__device__ __forceinline__ zhip_i32x8 zhip_wmma_s8(zhip_wmma_frag a, zhip_wmma_frag b, zhip_i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
#endif
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
#define zdp4a_port(a, b, c) __builtin_amdgcn_sdot4((a), (b), (c), false)
#else
#define zdp4a_port(a, b, c) zdp4a_generic(a, b, c)
#endif
#endif

// int8 x4 dot, exact in 32 bits (fallback where hardware dot4 builtins are unavailable).
__device__ __forceinline__ int zdp4a_generic(int a, int b, int c) {
    for (int i = 0; i < 4; i++) c += (int)(signed char)(a >> 8 * i) * (int)(signed char)(b >> 8 * i);
    return c;
}
#define __dp4a zdp4a_port

// Per-byte a - b, wrapping (CUDA's __vsub4).
__device__ __forceinline__ unsigned zvsub4(unsigned a, unsigned b) {
    return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);
}
