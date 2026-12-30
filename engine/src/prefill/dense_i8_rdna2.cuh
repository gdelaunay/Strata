// src/prefill/dense_i8_rdna2.cuh - the activation image of the prompt's INT8 products on RDNA2, and a wave's product with 64 values
// of a row (dense_i8_rdna2.cu, hc_rdna2.cuh).
#pragma once

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <utility>

#include "../kernels/cuda/rdna2_mem.cuh"
#include "../kernels/cuda/rdna2_share.cuh"

#if (defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)) || (!defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60))
#define STRATA_DENSE_I8_R2_BUILT 1   // the CUDA side only serves the parity tests
#else
#define STRATA_DENSE_I8_R2_BUILT 0
#endif

#if STRATA_DENSE_I8_R2_BUILT
namespace strata::prefill::i8r2 {

using namespace strata::kernels::rdna2;

constexpr int Q8_0 = 8, Q4K = 12, Q5K = 13, Q6K = 14, IQ4XS = 23;
constexpr int STEP = 64;                                    // values of a row walked at once: two q8_1 blocks
constexpr int TOKENS = 64, GROUP = 4, GROUPS = TOKENS / GROUP;
// The activation image: [64 tokens][step][group of 4 tokens]{ 4 x 64 int8, 4 x { d0, d1, d0 * sum0, d1 * sum1 } }
constexpr uint32_t XGROUP = GROUP * (STEP + 16), XSTEP = GROUPS * XGROUP;

__host__ __device__ constexpr int block_bytes(int fmt) { return fmt == Q8_0 ? 8 * 34 : fmt == Q4K ? 144 : fmt == Q5K ? 176 : fmt == Q6K ? 210 : 136; }   // 256 weights
__host__ __device__ constexpr bool has_min(int fmt) { return fmt == Q4K || fmt == Q5K; }

__device__ __forceinline__ uint32_t bfi(uint32_t mask, uint32_t a, uint32_t b) { return (a & mask) | (b & ~mask); }
__device__ __forceinline__ uint32_t ror(uint32_t v, uint32_t s) {
#if defined(__HIPCC__)
    return __builtin_amdgcn_alignbit(v, v, s);
#else
    return (v >> (s & 31)) | (v << ((32 - s) & 31));
#endif
}
__device__ __forceinline__ float half_at(uint32_t v, int hi) { return __half2float(__ushort_as_half((unsigned short) (hi ? v >> 16 : v & 0xffffu))); }

// 64 weights of the lane's row: signed bytes, and what multiplies each q8_1 block's d * dot and d * sum
struct Weights {
    int v[16];
    float scale[2], min[2];
    int half_scale[4];   // Q6_K: an integer scale per 16 values, under scale[]
};
template <int FMT>
__device__ __forceinline__ void load_weights(Weights& W, Bytes row0, uint32_t off, int s) {
    if constexpr (FMT == Q8_0) {
        const Bytes b = uniform(row0 + (size_t) s * 68);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int p = 0; p < 8; ++p) W.v[8 * i + p] = (int) ld32a2(b, off, 34 * i + 2 + 4 * p);
            W.scale[i] = ldhalf(b, off, 34 * i);
        }
        return;
    }
    const int j = s & 3;
    const Bytes b = uniform(row0 + (size_t) (s >> 2) * block_bytes(FMT));
    if constexpr (FMT == Q4K || FMT == Q5K) {
        const Bytes q = uniform(b + (FMT == Q5K ? 48 : 16) + 32 * j);
        uint32_t lo[8], hi[8];
        const uint32_t dm = ld32(b, off), s0 = ld32(b, off, 4), s1 = ld32(b, off, 8), s2 = ld32(b, off, 12);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            lo[p] = ld32(q, off, 4 * p);
            if constexpr (FMT == Q5K) hi[p] = ld32(b, off, 16 + 4 * p);
        }
        const uint32_t sh = 16 * (j & 1), up = sh + 2 * (j >> 1), mask = j >> 1 ? 0x0f0fu : 0u;
        const uint32_t sc = bfi(mask, s2 >> sh, s0 >> up), mn = bfi(mask, (s2 >> sh) >> 4, s1 >> up);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            W.scale[i] = half_at(dm, 0) * (float) ((sc >> (8 * i)) & 0x3fu);
            W.min[i] = -(half_at(dm, 1) * (float) ((mn >> (8 * i)) & 0x3fu));
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                if constexpr (FMT == Q5K) W.v[8 * i + p] = (int) (bfi(0x0f0f0f0fu, lo[p] >> (4 * i), ror(hi[p], 2 * j + 28 + i)) & 0x1f1f1f1fu);
                else W.v[8 * i + p] = (int) ((lo[p] >> (4 * i)) & 0x0f0f0f0fu);
            }
        }
    } else if constexpr (FMT == Q6K) {
        const int h = j >> 1, i = j & 1;
        const Bytes q = uniform(b + 64 * h), t = uniform(b + 128 + 32 * h);
        uint32_t lo[16], hi[8];
#pragma unroll
        for (int p = 0; p < 16; ++p) lo[p] = ld32a2(q, off, 4 * p);
#pragma unroll
        for (int p = 0; p < 8; ++p) hi[p] = ld32a2(t, off, 4 * p);
        const uint32_t c = ld32a2(uniform(b + 192 + 4 * j), off);
        const float d = ldhalf(b, off, 208);
#pragma unroll
        for (int p = 0; p < 16; ++p)
            W.v[p] = (int) (((bfi(0x0f0f0f0fu, lo[p] >> (4 * i), ror(hi[p & 7], 2 * (p >> 3) + 28 + 4 * i)) & 0x3f3f3f3fu) + 0x60606060u) ^ 0x80808080u);   // - 32 a byte
#pragma unroll
        for (int k = 0; k < 4; ++k) W.half_scale[k] = (int) (int8_t) (c >> (8 * k));
        W.scale[0] = W.scale[1] = d;
    } else {
        const Bytes q = uniform(b + 8 + 32 * j);
        uint32_t w[8];
        const uint32_t h = ld32(b, off), sl = ld32(b, off, 4);
#pragma unroll
        for (int p = 0; p < 8; ++p) w[p] = ld32(q, off, 4 * p);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int t = 2 * j + i;
            W.scale[i] = half_at(h, 0) * (float) ((int) (((sl >> (4 * t)) & 15u) | (((h >> (16 + 2 * t)) & 3u) << 4)) - 32);
#pragma unroll
            for (int p = 0; p < 4; ++p) iq4_grid(w[4 * i + p], W.v[8 * i + p], W.v[8 * i + 4 + p]);
        }
    }
}

// token U of a group: its 64 activations against the row's, added to y
template <int FMT, int U, int I, int... P>
__device__ __forceinline__ void add_block(float& y, const Weights& W, int x, float ds, std::integer_sequence<int, P...>) {
    float f;
    if constexpr (FMT == Q6K) {
        int a[2] = {0, 0};
        (dot_share<8 * I + P>(a[P >> 2], x, W.v[8 * I + P]), ...);
        f = (float) (i24(a[0]) * W.half_scale[2 * I] + i24(a[1]) * W.half_scale[2 * I + 1]);
    } else {
        int a = 0;
        (dot_share<8 * I + P>(a, x, W.v[8 * I + P]), ...);
        f = (float) a;
    }
    fma_share<4 * U + I>(y, ds, f * W.scale[I]);
    if constexpr (has_min(FMT)) fma_share<4 * U + 2 + I>(y, ds, W.min[I]);
}
template <int FMT, int U>
__device__ __forceinline__ void add_token(float& y, const Weights& W, int x, float ds) {
    add_block<FMT, U, 0>(y, W, x, ds, std::make_integer_sequence<int, 8>{});
    add_block<FMT, U, 1>(y, W, x, ds, std::make_integer_sequence<int, 8>{});
}
// Order for the compiler, which else hoists every load of a step and interleaves all of its sums, and holds their registers:
// the four sums at y are done before what follows is loaded, or before x's four are used.
__device__ __forceinline__ void settle(float* y) {
#if defined(__HIPCC__)
    asm volatile("" : "+v"(y[0]), "+v"(y[1]), "+v"(y[2]), "+v"(y[3]) : : "memory");
#endif
}
template <class X> __device__ __forceinline__ void settle(float* y, X* x) {
#if defined(__HIPCC__)
    asm volatile("" : "+v"(y[0]), "+v"(y[1]), "+v"(y[2]), "+v"(y[3]), "+v"(x[0]), "+v"(x[1]), "+v"(x[2]), "+v"(x[3]));
#endif
}
// 64 values of the lane's row against 64 tokens; x: the step of the image, xo: 4 * (lane & 15).  TIGHT: two quarters in registers
template <int FMT, bool TIGHT = false>
__device__ __forceinline__ void add_step(float (&y)[TOKENS], const Weights& W, Bytes x, uint32_t xo) {
    // the activations a quarter at a time, the next quarter's loads ahead of this one's products
    int q[2][16];
    float ds[2][4];
#pragma unroll
    for (int h = 0; h <= 4; ++h) {
        if (h < 4) {
            const Bytes b = uniform(x + h * 4 * XGROUP);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
#pragma unroll
                for (int u = 0; u < GROUP; ++u) q[h & 1][4 * g + u] = (int) ld32(b, xo, g * XGROUP + STEP * u);
                ds[h & 1][g] = ld<float>(b, xo, g * XGROUP + GROUP * STEP);
            }
            issue_order();
        }
        if (h > 0) {
            const int o = (h - 1) & 1, t0 = 16 * (h - 1);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                if constexpr (TIGHT) if (g > 0) settle(y + t0 + 4 * (g - 1), q[o] + 4 * g);
                add_token<FMT, 0>(y[t0 + 4 * g], W, q[o][4 * g], ds[o][g]);
                add_token<FMT, 1>(y[t0 + 4 * g + 1], W, q[o][4 * g + 1], ds[o][g]);
                add_token<FMT, 2>(y[t0 + 4 * g + 2], W, q[o][4 * g + 2], ds[o][g]);
                add_token<FMT, 3>(y[t0 + 4 * g + 3], W, q[o][4 * g + 3], ds[o][g]);
            }
            if constexpr (TIGHT) settle(y + t0 + 12);
        }
    }
}

}  // namespace strata::prefill::i8r2
#endif
