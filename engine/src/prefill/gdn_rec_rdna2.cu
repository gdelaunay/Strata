// src/prefill/gdn_rec_rdna2.cu - STRATA_GDN_RDNA2=1: the prompt's GDN recurrence for wave32 RDNA2 cards, the bits of
// gdn_rec_cols_pipe_kernel.
//
// That kernel splits a column's 128 state rows over four waves that meet in shared memory six times a token: 512 waves
// that live for the whole chunk, more than 28 compute units can hold at once, so the last ones run after the others.
// Here a wave owns 32 whole columns: 128 waves, no barrier and no shared memory.  The state stays in 128 registers a
// lane.  A token's k and q rows sit in registers too, 16 lanes holding four rows each, and every product reads its row
// through a DPP share inside the multiply-add.  The four row groups stay four chains, added in the old order.
#include "strata/prefill/kernels.hpp"

#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#if (defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)) || (!defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60))
#define STRATA_GDN_R2_BUILT 1   // the CUDA side only serves the parity test
#else
#define STRATA_GDN_R2_BUILT 0
#endif

namespace strata::prefill {

#if STRATA_GDN_R2_BUILT
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size;
constexpr int HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads;
constexpr int C = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int COLS = 32, GROUPS = 4, ROWS = S / GROUPS;   // rows of one of the old kernel's four partial sums
constexpr int AHEAD = 2;                                  // tokens a fetch brings

struct Rows { float4 at[S / 64]; };   // lane l: rows 4 (l & 15) + {0..3} of each 64
template <int R> __device__ __forceinline__ const float& holder(const Rows& v) {   // the register that holds row R, in lane (R % 64) / 4 of each half
    const float4& f = v.at[R / 64];
    if constexpr (R % 4 == 0) return f.x;
    else if constexpr (R % 4 == 1) return f.y;
    else if constexpr (R % 4 == 2) return f.z;
    else return f.w;
}
// row R of v times x, added to sum / alone.  Written as instructions: the compiler folds a share into a multiply-add only
// when the two are a few instructions apart, and otherwise keeps the 256 shared rows of a token in registers.
template <int R> __device__ __forceinline__ void add_row_times(const Rows& v, float x, float& sum) {
    constexpr int kLane = (R % 64) / 4;
#if defined(__HIPCC__)
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : "+v"(sum) : "v"(holder<R>(v)), "v"(x), "n"(kLane));
#else
    sum = fmaf(x, __shfl_sync(0xffffffffu, holder<R>(v), (threadIdx.x & 16) + kLane), sum);
#endif
}
template <int R> __device__ __forceinline__ float row_times(const Rows& v, float x) {
    constexpr int kLane = (R % 64) / 4;
#if defined(__HIPCC__)
    float r;
    asm("v_mul_f32_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(holder<R>(v)), "v"(x), "n"(kLane));
    return r;
#else
    return __shfl_sync(0xffffffffu, holder<R>(v), (threadIdx.x & 16) + kLane) * x;
#endif
}
__device__ __forceinline__ void decay_add(float& s, float g, float kd) {   // s = g s + kd, in place
#if defined(__HIPCC__)
    asm("v_fma_f32 %0, %1, %0, %2" : "+v"(s) : "v"(g), "v"(kd));
#else
    s = fmaf(g, s, kd);
#endif
}
struct Token { Rows k, q; float v, gate, beta; };

template <int I> struct Turn { static constexpr int row = (I % GROUPS) * ROWS + I / GROUPS; };   // the four chains take turns
template <int... I>
__device__ __forceinline__ void project(std::integer_sequence<int, I...>, const float (&s)[S], const Rows& k, float (&sum)[GROUPS]) {
    (add_row_times<Turn<I>::row>(k, s[Turn<I>::row], sum[I % GROUPS]), ...);
}
template <int R>
__device__ __forceinline__ void update_row(float (&s)[S], const Token& x, float g, float delta, float& out) {
    decay_add(s[R], g, row_times<R>(x.k, delta));
    add_row_times<R>(x.q, s[R], out);
}
template <int... I>
__device__ __forceinline__ void update(std::integer_sequence<int, I...>, float (&s)[S], const Token& x, float g, float delta,
                                       float (&out)[GROUPS]) {
    (update_row<Turn<I>::row>(s, x, g, delta, out[I % GROUPS]), ...);
}

__global__ void __launch_bounds__(COLS) r2_gdn_recurrence_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                 const float* __restrict__ gate, const float* __restrict__ beta,
                                                                 float* __restrict__ y, int64_t T) {
    static_assert(S == 128 && COLS == 32, "128 state rows, a column a lane");
    const int head = blockIdx.x / (S / COLS), lane = threadIdx.x, col = (blockIdx.x % (S / COLS)) * COLS + lane;
    const int kq = (head % HK) * S;
    float s[S];
#pragma unroll
    for (int r = 0; r < S; ++r) s[r] = (state + ((size_t) r * HV + head) * S)[col];
    const auto fetch = [&](Token (&x)[AHEAD], int64_t t0) {
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            const int64_t t = min(t0 + i, T - 1);   // past the end: loaded, not used
            const float* const at = h + t * C;
            const float4* const q4 = reinterpret_cast<const float4*>(at + kq) + (lane & 15);
            const float4* const k4 = reinterpret_cast<const float4*>(at + HK * S + kq) + (lane & 15);
#pragma unroll
            for (int j = 0; j < S / 64; ++j) { x[i].q.at[j] = q4[16 * j]; x[i].k.at[j] = k4[16 * j]; }
            x[i].v = at[2 * HK * S + head * S + col];
            x[i].gate = gate[t * HV + head];
            x[i].beta = beta[t * HV + head];
        }
    };
    const auto run = [&](const Token (&x)[AHEAD], int64_t t0) {
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            if (t0 + i >= T) return;
            constexpr std::make_integer_sequence<int, S> all{};
            const float g = __expf(x[i].gate);
            float kv[GROUPS] = {0.0f, 0.0f, 0.0f, 0.0f}, o[GROUPS] = {0.0f, 0.0f, 0.0f, 0.0f};
            project(all, s, x[i].k, kv);
            const float kv_col = kv[0] + kv[1] + kv[2] + kv[3];
            const float delta = (x[i].v - g * kv_col) * x[i].beta;
            update(all, s, x[i], g, delta, o);
            y[((t0 + i) * HV + head) * S + col] = (o[0] + o[1] + o[2] + o[3]) * rsqrtf((float) S);
        }
    };
    Token a[AHEAD], b[AHEAD];   // one is computed while the other loads
    fetch(a, 0);
    for (int64_t t = 0; t < T; t += 2 * AHEAD) {
        fetch(b, t + AHEAD);
        run(a, t);
        fetch(a, t + 2 * AHEAD);
        run(b, t + AHEAD);
    }
    int out_col = col;
#if defined(__HIPCC__)
    asm("" : "+v"(out_col));   // or the 128 addresses of the loads stay in registers for the whole chunk
#endif
#pragma unroll
    for (int r = 0; r < S; ++r) (state + ((size_t) r * HV + head) * S)[out_col] = s[r];
}

bool this_card_is_rdna2() {
#if defined(__HIPCC__)
    static int known[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (known[dev] == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        known[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 1 : 2;
    }
    return known[dev] == 1;
#else
    return true;   // the experimental CUDA build: only where the switch asks for it, to test the prompt pass
#endif
}

}  // namespace

bool gdn_recurrence_rdna2(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T, void* stream) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_RDNA2");
        const bool x = v != nullptr && std::atoi(v) != 0;
        if (x) std::fprintf(stderr, "strata prefill: STRATA_GDN_RDNA2=1: the GDN recurrence with a wave per 32 state columns\n");
        return x;
    }();
    return on && this_card_is_rdna2() && gdn_recurrence_rdna2_any_arch(state, h, gate, beta, y, T, stream);
}

bool gdn_recurrence_rdna2_any_arch(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                                   void* stream) {
    if (T <= 0) return false;
    r2_gdn_recurrence_kernel<<<HV * (S / COLS), COLS, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
    return true;
}
#else
bool gdn_recurrence_rdna2(float*, const float*, const float*, const float*, float*, int64_t, void*) { return false; }
bool gdn_recurrence_rdna2_any_arch(float*, const float*, const float*, const float*, float*, int64_t, void*) { return false; }
#endif

}  // namespace strata::prefill
