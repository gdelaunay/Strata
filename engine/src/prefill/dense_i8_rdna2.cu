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

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#include "dense_i8_rdna2.cuh"
#include "../kernels/cuda/s26_tsum.cuh"

namespace strata::prefill {

#if STRATA_DENSE_I8_R2_BUILT
namespace {

using namespace i8r2;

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
        add_step<FMT>(y, W, x + (size_t) s * XSTEP, xo);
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
template <bool BF16>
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
    for (int k = 0; k < 4; ++k) { v[k] = BF16 ? __uint_as_float((uint32_t) src[k] << 16) : __half2float(__ushort_as_half(src[k])); amax = fmaxf(amax, fabsf(v[k])); }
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

int dense_i8_rdna2_level() {
    static const int level = [] { const char* v = std::getenv("STRATA_PF_DENSE_I8"); return v != nullptr ? std::atoi(v) : 0; }();
    return level;
}
bool dense_i8_rdna2_takes(int type, int64_t T, int64_t N, int64_t K) {
    return (type == Q8_0 || type == Q4K || type == Q5K || type == Q6K || type == IQ4XS) && T >= TOKENS && N > 0 && N % 32 == 0 && K > 0 && K % 256 == 0;
}
int64_t dense_i8_rdna2_tokens(size_t bytes, int64_t K) { return (int64_t) (bytes / ((size_t) (K / STEP) * XSTEP)) * TOKENS; }
void dense_i8_rdna2_quantize(const uint16_t* X, int64_t ldx, void* image, int64_t T, int64_t K, void* stream, bool bf16) {
    const int steps = (int) (K / STEP);
    const dim3 grid((unsigned) ((steps / 2 + 7) / 8), (unsigned) T);
    auto* out = static_cast<uint8_t*>(image);
    if (bf16) dense_i8_quantize_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(X, out, ldx, steps);
    else dense_i8_quantize_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(X, out, ldx, steps);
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
int dense_i8_rdna2_level() { return 0; }
bool dense_i8_rdna2_takes(int, int64_t, int64_t, int64_t) { return false; }
int64_t dense_i8_rdna2_tokens(size_t, int64_t) { return 0; }
void dense_i8_rdna2_quantize(const uint16_t*, int64_t, void*, int64_t, int64_t, void*, bool) {}
void dense_i8_rdna2_product(const void*, int, const void*, float*, int64_t, int64_t, int64_t, int64_t, bool, void*) {}
#endif

}  // namespace strata::prefill
