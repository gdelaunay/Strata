// src/prefill/hc_rdna2.cuh - STRATA_PF_DENSE_I8=3: the hyper-connection steps around the INT8 projections, two kernels on wave32
// RDNA2 cards (part of kernels.cu).
//
//   gr_write_image  the write, the next half's norm, the INT8 image its down projection reads, and its inject
//   gr_upmix_i8     the up projection and the mix
//
// The residual is read once by each; the FP16 image of the norm and the up projection's output are never in memory.  R, rs, the
// image and the mix are the bits of gr_write_norm_rs + dense_i8_rdna2_quantize and of dense_i8_rdna2_product + gr_mix_r.
#include "dense_i8_rdna2.cuh"
#include "../kernels/cuda/s26_tsum.cuh"

namespace strata::prefill {
#if STRATA_DENSE_I8_R2_BUILT
namespace {
namespace hcr2 {
using namespace i8r2;
using strata::kernels::s26ts::xmov;

constexpr int WT = 2, KN = N / 256;   // tokens a block, values a thread and channel
constexpr int HC_STEPS = D / STEP;
static_assert(N % 256 == 0 && D % 256 == 0);

__device__ __forceinline__ int wave_index() {
#if defined(__HIPCC__)
    return __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
#else
    return threadIdx.x >> 5;
#endif
}
template <class V> __device__ __forceinline__ void st(Bytes base, uint32_t off, V v) { *(STRATA_GLOBAL V*) (const_cast<STRATA_GLOBAL uint8_t*>(base) + (size_t) off) = v; }
// the 16-bit activation image (act16), and the value it keeps
template <bool F16> __device__ __forceinline__ uint16_t act_bits(float f) {
    if constexpr (F16) return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
    else return bf(f);
}
template <bool F16> __device__ __forceinline__ float act_value(float f) {
    const uint16_t h = act_bits<F16>(f);
    if constexpr (F16) return __half2float(__ushort_as_half(h));
    else return __uint_as_float((uint32_t) h << 16);
}
__device__ __forceinline__ float wave_sum(float v) {   // warp_sum
    v += xmov<16>(v); v += xmov<8>(v); v += xmov<4>(v); v += xmov<2>(v); v += xmov<1>(v);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, xmov<16>(v)); v = fmaxf(v, xmov<8>(v)); v = fmaxf(v, xmov<4>(v)); v = fmaxf(v, xmov<2>(v)); v = fmaxf(v, xmov<1>(v));
    return v;
}
// block_sum's last step: the eight waves' sums, one a lane so that no two lanes read the same address, in its order
__device__ __forceinline__ float waves_sum(const float (&part)[8]) {
    float t = part[threadIdx.x & 7];
    t += xmov<4>(t); t += xmov<2>(t); t += xmov<1>(t);
    return t;
}

// Thread t of a block holds the values d = t + 256 k of a channel, as in gr_write_norm_rs_kernel: the same sums in the same order.
// A wave's 32 lanes are then one q8_1 block for each k.  A channel at a time, the next one's R loaded ahead of this one's
// quantization.  WRITE false (bo == nullptr): R stays as it is.
template <bool WRITE, bool F16>
__global__ void __launch_bounds__(256) gr_write_image_kernel(float* __restrict__ R_, const float* __restrict__ bo_, float* __restrict__ inj, const float* __restrict__ w_,
                                                             const uint16_t* __restrict__ wi_, float eps, float* __restrict__ rs_out, uint8_t* __restrict__ image_, int T) {
    __shared__ float part[HC + HC][WT][8];
    const int lane = threadIdx.x & 31, W = wave_index();
    const uint32_t off = 4 * lane;
    int tok[WT];
    float b[WT][KN], ahead[WT][KN], acc[WT][HC];
    const auto load = [&](int c) {
#pragma unroll
        for (int u = 0; u < WT; ++u) {
            const Bytes r = uniform(R_ + (size_t) tok[u] * D + c * N + 32 * W);
#pragma unroll
            for (int k = 0; k < KN; ++k) ahead[u][k] = ld<float>(r, off, 1024 * k);
        }
        issue_order();
    };
#pragma unroll
    for (int u = 0; u < WT; ++u) {
        tok[u] = min((int) blockIdx.x * WT + u, T - 1);   // past the end: the last token twice, the same values written twice
#pragma unroll
        for (int j = 0; j < HC; ++j) acc[u][j] = 0.0f;
        if constexpr (WRITE) {
            const Bytes bo = uniform(bo_ + (size_t) tok[u] * N + 32 * W);
#pragma unroll
            for (int k = 0; k < KN; ++k) b[u][k] = ld<float>(bo, off, 1024 * k);
        }
    }
    load(0);
    for (int c = 0; c < HC; ++c) {
        float v[WT][KN], rs[WT];
#pragma unroll
        for (int u = 0; u < WT; ++u) {
            const Bytes r = uniform(R_ + (size_t) tok[u] * D + c * N + 32 * W);
            const float sc = WRITE ? 2.0f * sigm(inj[(size_t) tok[u] * HC + c] / (float) HC) : 0.0f;
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < KN; ++k) {
                v[u][k] = WRITE ? fmaf(b[u][k], sc, ahead[u][k]) : ahead[u][k];
                ss += v[u][k] * v[u][k];
            }
            if constexpr (WRITE) {
#pragma unroll
                for (int k = 0; k < KN; ++k) st(r + 1024 * k, off, v[u][k]);
            }
            rs[u] = wave_sum(ss);
        }
        if (c + 1 < HC) load(c + 1);
        float w[KN], wi[HC][KN];
#pragma unroll
        for (int k = 0; k < KN; ++k) {
            w[k] = ld<float>(uniform(w_ + c * N + 32 * W), off, 1024 * k);
#pragma unroll
            for (int j = 0; j < HC; ++j) wi[j][k] = __uint_as_float((uint32_t) ld<uint16_t>(uniform(wi_ + (size_t) j * D + c * N + 32 * W), 2 * lane, 512 * k) << 16);
        }
        if (lane == 0) {
#pragma unroll
            for (int u = 0; u < WT; ++u) part[c][u][W] = rs[u];
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < WT; ++u) {
            rs[u] = rsqrtf(waves_sum(part[c][u]) / (float) N + eps);
            if (threadIdx.x == 0) rs_out[(size_t) tok[u] * HC + c] = rs[u];
            // the token's column of the image: [64 tokens][step][group of 4]
            const Bytes col = (Bytes) (uintptr_t) image_ + (size_t) (tok[u] / TOKENS) * HC_STEPS * XSTEP + (tok[u] % TOKENS / GROUP) * XGROUP +
                              (size_t) (c * (N / STEP) + (W >> 1)) * XSTEP;
            const int place = tok[u] % GROUP, i = W & 1;
            float scale[KN];
#pragma unroll
            for (int k = 0; k < KN; ++k) {
                const float x = act_value<F16>(v[u][k] * rs[u] * w[k]);
#pragma unroll
                for (int j = 0; j < HC; ++j) acc[u][j] = fmaf(x, wi[j][k], acc[u][j]);
                const float amax = wave_max(fmaxf(0.0f, fabsf(x))), d = strata::kernels::q8_1_finite(amax / 127.0f);
                const int8_t q = strata::kernels::q8_1_quant(x, d, amax);
                st(uniform(col + (size_t) k * (256 / STEP) * XSTEP + STEP * place + 32 * i), lane, q);
                scale[k] = __half2float(__float2half(d));
            }
            if (lane == 0) {
#pragma unroll
                for (int k = 0; k < KN; ++k) st(uniform(col + (size_t) k * (256 / STEP) * XSTEP + GROUP * STEP + 4 * (4 * place + i)), off, scale[k]);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < WT; ++u)
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float s = wave_sum(acc[u][j]);
            if (lane == 0) part[HC + j][u][W] = s;
        }
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int u = 0; u < WT; ++u)
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                const float s = waves_sum(part[HC + j][u]);
                if (lane == 0) inj[(size_t) tok[u] * HC + j] = s;
            }
    }
}

template <int U0, int... U>
__device__ __forceinline__ void mix_four(float* s, const float* y, const float* R, float rs, float w, std::integer_sequence<int, U...>) {
    ((s[U] = fmaf(mul_share<U0 + U>(rs, R[U]) * w, sigm(y[U]), s[U])), ...);   // gr_mix_r_kernel's order
}
template <int... G>
__device__ __forceinline__ void mix_quarter(float* s, float* y, const float* R, float rs, float w, std::integer_sequence<int, G...>) {
    ((mix_four<4 * G>(s + 4 * G, y + 4 * G, R + 4 * G, rs, w, std::make_integer_sequence<int, 4>{}), settle(s + 4 * G)), ...);
}
// A wave holds 32 dims of the mix, one a lane, and 64 tokens: four rows of the up projection a lane, one a channel, then R.
// FULL: a whole tile of tokens.  The last one may be shorter (rows > 0): the places past its end are its last row's.
template <bool F16, bool FULL>
__global__ void __launch_bounds__(32) gr_upmix_i8_kernel(const uint8_t* __restrict__ up_, const uint8_t* __restrict__ x_, const float* __restrict__ R_, const float* __restrict__ rs_,
                                                         const float* __restrict__ w_, float* __restrict__ mixed, uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h, int tile, int rows) {
    constexpr int STEPS = LR / STEP;
    constexpr uint32_t ROW = LR / 32 * 34;
    static_assert(LR % 256 == 0);
    const int lane = threadIdx.x, d0 = (int) blockIdx.x * 32, tok0 = ((int) blockIdx.y + tile) * TOKENS;
    const uint32_t off = 4 * lane, xo = 4 * (lane & 15);
    const Bytes x = (Bytes) (uintptr_t) x_ + (size_t) (tok0 / TOKENS) * STEPS * XSTEP;
    const auto row = [rows](int t) { return FULL ? t : min(t, rows - 1); };
    float s[TOKENS];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) s[t] = 0.0f;
    for (int c = 0; c < HC; ++c) {
        float y[TOKENS];
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) y[t] = 0.0f;
        const Bytes up = (Bytes) (uintptr_t) up_ + (size_t) (c * N + d0) * ROW;
        for (int i = 0; i < STEPS; ++i) {
            Weights W;
            load_weights<Q8_0>(W, up, lane * ROW, i);
            add_step<Q8_0, true>(y, W, x + (size_t) i * XSTEP, xo);
        }
        const float w = ld<float>(uniform(w_ + c * N + d0), off);
        const Bytes r = (Bytes) (uintptr_t) (R_ + (size_t) tok0 * D + c * N + d0), rsc = uniform(rs_ + (size_t) tok0 * HC + c);
        float R[2][16], rs[2];
#pragma unroll
        for (int h = 0; h <= 4; ++h) {   // sixteen tokens at a time, the next ones' loads ahead of these ones' mix
            if (h < 4) {
                rs[h & 1] = ld<float>(rsc, 4 * HC * row(16 * h + (lane & 15)));
#pragma unroll
                for (int u = 0; u < 16; ++u) R[h & 1][u] = ld<float>(uniform(r + (size_t) row(16 * h + u) * (4 * D)), off);
                issue_order();
            }
            if (h > 0) {
                const int o = (h - 1) & 1, t0 = 16 * (h - 1);
                mix_quarter(s + t0, y + t0, R[o], rs[o], w, std::make_integer_sequence<int, 4>{});
            }
        }
    }
    const size_t at = (size_t) tok0 * N + d0;
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) s[t] /= (float) HC;
    if (mixed) {
#pragma unroll
        for (int t = TOKENS - 1; t >= 0; --t)   // the last row itself after the places past the end
            st(uniform(mixed + at + (size_t) row(t) * N), off, s[t]);
    }
    if (mixed16) {
#pragma unroll
        for (int t = TOKENS - 1; t >= 0; --t) st(uniform(mixed16 + at + (size_t) row(t) * N), 2 * lane, act_bits<F16>(s[t]));
    }
    if (mixed_h) {
#pragma unroll
        for (int t = TOKENS - 1; t >= 0; --t) st(uniform(mixed_h + at + (size_t) row(t) * N), 2 * lane, hf(s[t]));
    }
}
}  // namespace hcr2
}  // namespace

bool gr_i8_takes(int64_t T) { return T >= i8r2::TOKENS && (T + i8r2::TOKENS - 1) / i8r2::TOKENS * hcr2::HC_STEPS * i8r2::XSTEP <= T * D * 2; }
void gr_write_image(float* R, const float* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs, void* image, bool f16, int64_t T, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    const unsigned blocks = (unsigned) ((T + hcr2::WT - 1) / hcr2::WT);
    auto* out = static_cast<uint8_t*>(image);
    if (bo && f16) hcr2::gr_write_image_kernel<true, true><<<blocks, 256, 0, s>>>(R, bo, inj, w_norm, w_inj, eps, rs, out, (int) T);
    else if (bo) hcr2::gr_write_image_kernel<true, false><<<blocks, 256, 0, s>>>(R, bo, inj, w_norm, w_inj, eps, rs, out, (int) T);
    else if (f16) hcr2::gr_write_image_kernel<false, true><<<blocks, 256, 0, s>>>(R, bo, inj, w_norm, w_inj, eps, rs, out, (int) T);
    else hcr2::gr_write_image_kernel<false, false><<<blocks, 256, 0, s>>>(R, bo, inj, w_norm, w_inj, eps, rs, out, (int) T);
    check("gr_write_image");
}
void gr_upmix_i8(const void* image, const void* w_up, const float* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, bool f16, int64_t T, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    const auto *up = static_cast<const uint8_t*>(w_up), *x = static_cast<const uint8_t*>(image);
    const int full = (int) (T / i8r2::TOKENS), rest = (int) (T % i8r2::TOKENS);
    const dim3 grid(N / 32, (unsigned) full), one(N / 32);   // dims first: a tile's rows of R are read in order
    if (full > 0 && f16) hcr2::gr_upmix_i8_kernel<true, true><<<grid, 32, 0, s>>>(up, x, R, rs, w_norm, mixed, mixed16, mixed_h, 0, i8r2::TOKENS);
    else if (full > 0) hcr2::gr_upmix_i8_kernel<false, true><<<grid, 32, 0, s>>>(up, x, R, rs, w_norm, mixed, mixed16, mixed_h, 0, i8r2::TOKENS);
    if (rest > 0 && f16) hcr2::gr_upmix_i8_kernel<true, false><<<one, 32, 0, s>>>(up, x, R, rs, w_norm, mixed, mixed16, mixed_h, full, rest);
    else if (rest > 0) hcr2::gr_upmix_i8_kernel<false, false><<<one, 32, 0, s>>>(up, x, R, rs, w_norm, mixed, mixed16, mixed_h, full, rest);
    check("gr_upmix_i8");
}
#else
bool gr_i8_takes(int64_t) { return false; }
void gr_write_image(float*, const float*, float*, const float*, const uint16_t*, float, float*, void*, bool, int64_t, void*) {}
void gr_upmix_i8(const void*, const void*, const float*, const float*, const float*, float*, uint16_t*, uint16_t*, bool, int64_t, void*) {}
#endif
}  // namespace strata::prefill
