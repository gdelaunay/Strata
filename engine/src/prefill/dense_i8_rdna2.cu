// src/prefill/dense_i8_rdna2.cu - STRATA_PF_DENSE_I8=1: the prompt's dense projections in INT8 on wave32 RDNA2 cards.
//
// The default path widens the weights to FP16 and multiplies in FP16: two products a lane and cycle.  Here the GGUF blocks
// are read as they are and the activations are the decode path's q8_1 blocks, so a dot4 does four, and an output is
// native_mmvq's to FP32 rounding.
//
// A wave holds 32 rows of the weight, one a lane, and 64 tokens.  It walks the row 64 values at a time: the weights are
// unpacked once into 16 registers and serve the 64 tokens; a token's 64 activations are one register, whose 16 lanes hold
// four values each, shared with the other rows inside the dot (DPP row_share).  No shared memory, no barrier.
#include "strata/prefill/dense_i8_rdna2.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <utility>

#include "../kernels/cuda/rdna2_mem.cuh"
#include "../kernels/cuda/s26_tsum.cuh"

#if (defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)) || (!defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60))
#define STRATA_DENSE_I8_R2_BUILT 1   // the CUDA side only serves the parity test
#else
#define STRATA_DENSE_I8_R2_BUILT 0
#endif

namespace strata::prefill {

#if STRATA_DENSE_I8_R2_BUILT
namespace {

using namespace strata::kernels::rdna2;

constexpr int Q8_0 = 8, Q4K = 12, Q5K = 13, Q6K = 14, IQ4XS = 23;
constexpr int STEP = 64;                                    // values of a row walked at once: two q8_1 blocks
constexpr int TOKENS = 64, GROUP = 4, GROUPS = TOKENS / GROUP;
// The activation image: [64 tokens][step][group of 4 tokens]{ 4 x 64 int8, 4 x { d0, d1, d0 * sum0, d1 * sum1 } }
constexpr uint32_t XGROUP = GROUP * (STEP + 16), XSTEP = GROUPS * XGROUP;

__host__ __device__ constexpr int block_bytes(int fmt) { return fmt == Q8_0 ? 8 * 34 : fmt == Q4K ? 144 : fmt == Q5K ? 176 : fmt == Q6K ? 210 : 136; }   // 256 weights
__host__ __device__ constexpr bool has_min(int fmt) { return fmt == Q4K || fmt == Q5K; }

// --- a register whose lanes 0..15 (and 16..31) hold 16 values: value K for every lane, inside the instruction ---
template <int K> __device__ __forceinline__ void dot_share(int& a, int x, int w) {
#if defined(__HIPCC__)
    asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : "+v"(a) : "v"(x), "v"(w), "n"(K));
#else
    a = STRATA_DP4A(__shfl_sync(0xffffffffu, x, (threadIdx.x & 16) + K), w, a);
#endif
}
template <int K> __device__ __forceinline__ void fma_share(float& a, float x, float w) {
#if defined(__HIPCC__)
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : "+v"(a) : "v"(x), "v"(w), "n"(K));
#else
    a = fmaf(__shfl_sync(0xffffffffu, x, (threadIdx.x & 16) + K), w, a);
#endif
}

__device__ __forceinline__ uint32_t bfi(uint32_t mask, uint32_t a, uint32_t b) { return (a & mask) | (b & ~mask); }
__device__ __forceinline__ uint32_t ror(uint32_t v, uint32_t s) {
#if defined(__HIPCC__)
    return __builtin_amdgcn_alignbit(v, v, s);
#else
    return (v >> (s & 31)) | (v << ((32 - s) & 31));
#endif
}
__device__ __forceinline__ int i24(int v) { return (int) ((uint32_t) v << 8) >> 8; }   // a 24-bit multiply takes one cycle, a 32-bit one four
__device__ __forceinline__ float half_at(uint32_t v, int hi) { return __half2float(__ushort_as_half((unsigned short) (hi ? v >> 16 : v & 0xffffu))); }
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

template <int FMT, bool HALF>
__global__ void __launch_bounds__(32) dense_i8_kernel(const uint8_t* __restrict__ w_, const uint8_t* __restrict__ x_, float* __restrict__ y_,
                                                      int T, int steps, int ldy) {
    const int lane = threadIdx.x, row0 = (int) blockIdx.x * 32, tok0 = (int) blockIdx.y * TOKENS;
    const uint32_t row = (uint32_t) (steps / 4) * block_bytes(FMT), off = lane * row, xo = 4 * (lane & 15);
    const Bytes w = (Bytes) (uintptr_t) w_ + (size_t) row0 * row, x = (Bytes) (uintptr_t) x_ + (size_t) blockIdx.y * steps * XSTEP;
    float y[TOKENS];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) y[t] = 0.0f;
    for (int s = 0; s < steps; ++s) {
        Weights W;
        load_weights<FMT>(W, w, off, s);
        // the activations a quarter at a time, the next quarter's loads ahead of this one's products
        int q[2][16];
        float ds[2][4];
#pragma unroll
        for (int h = 0; h <= 4; ++h) {
            if (h < 4) {
                const Bytes b = uniform(x + (size_t) s * XSTEP + h * 4 * XGROUP);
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
                    add_token<FMT, 0>(y[t0 + 4 * g], W, q[o][4 * g], ds[o][g]);
                    add_token<FMT, 1>(y[t0 + 4 * g + 1], W, q[o][4 * g + 1], ds[o][g]);
                    add_token<FMT, 2>(y[t0 + 4 * g + 2], W, q[o][4 * g + 2], ds[o][g]);
                    add_token<FMT, 3>(y[t0 + 4 * g + 3], W, q[o][4 * g + 3], ds[o][g]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        if (tok0 + t >= T) break;
        float* out = y_ + (size_t) (tok0 + t) * ldy;
        if (HALF) reinterpret_cast<__half*>(out)[row0 + lane] = __float2half(y[t]);
        else out[row0 + lane] = y[t];
    }
}

// a wave takes two steps of one token: 8 lanes a q8_1 block, 4 values a lane
__global__ void __launch_bounds__(256) dense_i8_quantize_kernel(const uint16_t* __restrict__ X, uint8_t* __restrict__ image, int64_t ldx, int steps) {
    using strata::kernels::s26ts::xmov;
    const int64_t wave = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int half = steps / 2;
    const int lane = threadIdx.x & 31, p = lane & 7, b = lane >> 3;
    const int t = blockIdx.y, s0 = (int) wave * 2;
    if (wave >= half) return;
    const uint16_t* src = X + (size_t) t * ldx + s0 * STEP + 4 * lane;
    float v[4], amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) { v[k] = __half2float(__ushort_as_half(src[k])); amax = fmaxf(amax, fabsf(v[k])); }
    amax = fmaxf(amax, xmov<4>(amax));
    amax = fmaxf(amax, xmov<2>(amax));
    amax = fmaxf(amax, xmov<1>(amax));
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    uint32_t q = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) q |= (uint32_t) (uint8_t) strata::kernels::q8_1_quant(v[k], d, amax) << (8 * k);
    int sum = STRATA_DP4A(0x01010101, (int) q, 0);
    sum += __float_as_int(xmov<4>(__int_as_float(sum)));
    sum += __float_as_int(xmov<2>(__int_as_float(sum)));
    sum += __float_as_int(xmov<1>(__int_as_float(sum)));
    const int s = s0 + (b >> 1), i = b & 1, u = t % GROUP;
    uint8_t* group = image + ((size_t) (t / TOKENS) * steps + s) * XSTEP + (t % TOKENS / GROUP) * XGROUP;
    reinterpret_cast<uint32_t*>(group + STEP * u + 32 * i)[p] = q;
    if (p == 0) {
        const float dh = __half2float(__float2half(d));   // the block keeps d as FP16
        float* ds = reinterpret_cast<float*>(group + GROUP * STEP) + 4 * u + i;
        ds[0] = dh;
        ds[2] = dh * (float) sum;
    }
}

template <int FMT>
void launch(const void* image, const void* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, bool half_out, cudaStream_t s) {
    const dim3 grid((unsigned) (N / 32), (unsigned) ((T + TOKENS - 1) / TOKENS));   // rows first: a tile's activations stay in the L2
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const uint8_t*>(image);
    if (half_out) dense_i8_kernel<FMT, true><<<grid, 32, 0, s>>>(w, x, Y, (int) T, (int) (K / STEP), (int) ldy);
    else dense_i8_kernel<FMT, false><<<grid, 32, 0, s>>>(w, x, Y, (int) T, (int) (K / STEP), (int) ldy);
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "prefill: STRATA_PF_DENSE_I8: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

}  // namespace

bool dense_i8_rdna2_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_DENSE_I8"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
bool dense_i8_rdna2_takes(int type, int64_t T, int64_t N, int64_t K) {
    return (type == Q8_0 || type == Q4K || type == Q5K || type == Q6K || type == IQ4XS) && T >= TOKENS && N > 0 && N % 32 == 0 && K > 0 && K % 256 == 0;
}
int64_t dense_i8_rdna2_tokens(size_t bytes, int64_t K) { return (int64_t) (bytes / ((size_t) (K / STEP) * XSTEP)) * TOKENS; }
void dense_i8_rdna2_quantize(const uint16_t* X, int64_t ldx, void* image, int64_t T, int64_t K, void* stream) {
    const int steps = (int) (K / STEP);
    dense_i8_quantize_kernel<<<dim3((unsigned) ((steps / 2 + 7) / 8), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(X, static_cast<uint8_t*>(image), ldx, steps);
    check("quantize");
}
void dense_i8_rdna2_product(const void* image, int type, const void* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, bool half_out,
                            void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (type) {
        case Q8_0: launch<Q8_0>(image, W, Y, T, N, K, ldy, half_out, s); break;
        case Q4K: launch<Q4K>(image, W, Y, T, N, K, ldy, half_out, s); break;
        case Q5K: launch<Q5K>(image, W, Y, T, N, K, ldy, half_out, s); break;
        case Q6K: launch<Q6K>(image, W, Y, T, N, K, ldy, half_out, s); break;
        case IQ4XS: launch<IQ4XS>(image, W, Y, T, N, K, ldy, half_out, s); break;
        default: std::fprintf(stderr, "prefill: STRATA_PF_DENSE_I8: type %d\n", type); std::exit(1);
    }
    check("product");
}
#else
bool dense_i8_rdna2_on() { return false; }
bool dense_i8_rdna2_takes(int, int64_t, int64_t, int64_t) { return false; }
int64_t dense_i8_rdna2_tokens(size_t, int64_t) { return 0; }
void dense_i8_rdna2_quantize(const uint16_t*, int64_t, void*, int64_t, int64_t, void*) {}
void dense_i8_rdna2_product(const void*, int, const void*, float*, int64_t, int64_t, int64_t, int64_t, bool, void*) {}
#endif

}  // namespace strata::prefill
