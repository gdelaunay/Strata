// Register helpers of the prompt kernels written for RDNA2 (dense_i8_rdna2.cu, i8_expert_rdna2.cuh).
// Sharing: a register whose lanes 0..15 (and 16..31) hold 16 values, value K for every lane inside the instruction: the DPP
// row_share of RDNA2.  Other AMD targets move the value first; CUDA shuffles it (parity tests only).
#pragma once

#include "strata/kernels/dp4a.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels::rdna2 {

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
#define STRATA_SHARE_ASM(op, d, a, b, K) asm(op " %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : d : "v"(a), "v"(b), "n"(K))
template <int K> __device__ __forceinline__ void dot_share(int& a, int x, int w) { STRATA_SHARE_ASM("v_dot4c_i32_i8_dpp", "+v"(a), x, w, K); }
template <int K> __device__ __forceinline__ void fma_share(float& a, float x, float w) { STRATA_SHARE_ASM("v_fmac_f32_dpp", "+v"(a), x, w, K); }
template <int K> __device__ __forceinline__ uint32_t add_share(uint32_t x, uint32_t v) {
    uint32_t r;
    STRATA_SHARE_ASM("v_add_nc_u32_dpp", "=v"(r), x, v, K);
    return r;
}
template <int K> __device__ __forceinline__ float mul_share(float x, float w) {
    float r;
    STRATA_SHARE_ASM("v_mul_f32_dpp", "=v"(r), x, w, K);
    return r;
}
#undef STRATA_SHARE_ASM
// step P of four chains: the 16 weights qa against xa, qb against xb, each half of them its own sum.  A result is usable five
// cycles later: interleaved in one statement, four waves (or fewer) still fill a SIMD.
template <int P> __device__ __forceinline__ void dot_share4(int (&a)[4], int xa, int xb, const int* qa, const int* qb) {
    asm("v_dot4c_i32_i8_dpp %0, %4, %6 row_share:%10 row_mask:0xf bank_mask:0xf\n\t"
        "v_dot4c_i32_i8_dpp %1, %4, %7 row_share:%11 row_mask:0xf bank_mask:0xf\n\t"
        "v_dot4c_i32_i8_dpp %2, %5, %8 row_share:%10 row_mask:0xf bank_mask:0xf\n\t"
        "v_dot4c_i32_i8_dpp %3, %5, %9 row_share:%11 row_mask:0xf bank_mask:0xf"
        : "+&v"(a[0]), "+&v"(a[1]), "+&v"(a[2]), "+&v"(a[3])
        : "v"(xa), "v"(xb), "v"(qa[P]), "v"(qa[8 + P]), "v"(qb[P]), "v"(qb[8 + P]), "n"(P), "n"(8 + P));
}
#else
template <int K> __device__ __forceinline__ int share(int x) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return __builtin_amdgcn_update_dpp(0, x, 0x150 + K, 0xf, 0xf, true);
#else
    return __shfl_sync(0xffffffffu, x, (int) (threadIdx.x & 16) + K);
#endif
}
template <int K> __device__ __forceinline__ void dot_share(int& a, int x, int w) { a = STRATA_DP4A(share<K>(x), w, a); }
template <int K> __device__ __forceinline__ void fma_share(float& a, float x, float w) { a = fmaf(__int_as_float(share<K>(__float_as_int(x))), w, a); }
template <int K> __device__ __forceinline__ uint32_t add_share(uint32_t x, uint32_t v) { return (uint32_t) share<K>((int) x) + v; }
template <int K> __device__ __forceinline__ float mul_share(float x, float w) { return __int_as_float(share<K>(__float_as_int(x))) * w; }
template <int P> __device__ __forceinline__ void dot_share4(int (&a)[4], int xa, int xb, const int* qa, const int* qb) {
    dot_share<P>(a[0], xa, qa[P]);
    dot_share<8 + P>(a[1], xa, qa[8 + P]);
    dot_share<P>(a[2], xb, qb[P]);
    dot_share<8 + P>(a[3], xb, qb[8 + P]);
}
#endif
__device__ __forceinline__ int i24(int v) { return (int) ((uint32_t) v << 8) >> 8; }   // a 24-bit multiply takes one cycle, a 32-bit one four

__device__ __forceinline__ void iq4_grid(uint32_t q, int& low, int& high) {   // the values of a word's low and high nibbles
    constexpr uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;
    int r[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#if defined(__HIPCC__)
        const uint32_t s = (i ? q >> 4 : q) & 0x07070707u;
        r[i] = (int) __builtin_amdgcn_perm(__builtin_amdgcn_perm(T3, T2, s), __builtin_amdgcn_perm(T1, T0, s),
                                           ((q >> (4 * i + 1)) & 0x04040404u) | 0x03020100u);
#else
        uint32_t v = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t n = (q >> (8 * b + 4 * i)) & 15u, t = n < 8 ? (n < 4 ? T0 : T1) : (n < 12 ? T2 : T3);
            v |= ((t >> (8 * (n & 3))) & 0xffu) << (8 * b);
        }
        r[i] = (int) v;
#endif
    }
    low = r[0];
    high = r[1];
}

}  // namespace strata::kernels::rdna2
