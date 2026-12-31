// src/prefill/simt_gemm.cu - see include/strata/prefill/simt_gemm.hpp.
//
// A block owns 128 tokens x 128 rows: 256 threads as 16 x 16, each with an 8 x 8 tile of FP32 sums in registers.  K is walked in stages
// of KC values.  A stage's inputs go global -> registers -> shared memory one stage ahead of the sums, in two alternating buffers: one
// barrier a stage, and the global latency hides behind the previous stage's products.  In shared memory the 128 tokens (rows) of one k are
// adjacent, so a thread reads its eight operands at once.
//
// The variants differ only in where a 16-bit operand becomes an FP32 one.  Every product is the same real number and every sum adds them
// in the same order with one rounding each, so all variants give the same bits; the card decides which is fastest (simt_gemm_bench).
//   0  both 16-bit in shared memory, widened by the conversion unit at each use
//   1  X 16-bit in shared memory, widened by integer ops: an FP16's exponent and mantissa bits moved into an FP32 are x * 2^-112
//      (subnormals included); W is FP32 in shared memory, carrying the 2^112 (its FP16 exponents still fit)
//   2  both FP32 in shared memory, with half the stage
#include "strata/prefill/simt_gemm.hpp"

#include "strata/kernels/dequant_values8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::prefill::simt {
namespace {

constexpr int R = 8, B = 16 * R;     // a thread's tile side, a block's
constexpr int THREADS = 256;

template <int KIND> __device__ __forceinline__ float widen(uint16_t s) {
    if constexpr (KIND == kBf16) return __uint_as_float((uint32_t) s << 16);
    else return __half2float(__ushort_as_half(s));
}
template <int KIND, int VAR> __device__ __forceinline__ void widen2(uint32_t w, float& a, float& b) {
    if constexpr (KIND == kBf16) { a = __uint_as_float(w << 16); b = __uint_as_float(w & 0xffff0000u); }
    else if constexpr (VAR == 1) {
        a = __uint_as_float((uint32_t) ((int32_t) (w << 16) >> 3) & 0x8fffe000u);
        b = __uint_as_float((uint32_t) ((int32_t) w >> 3) & 0x8fffe000u);
    } else { const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w)); a = f.x; b = f.y; }
}

// eight consecutive values of row r from k0 (a multiple of 8), as 16-bit patterns
template <int KIND> __device__ __forceinline__ uint4 fetch8(const void* base, int64_t stride, int64_t r, int k0) {
    const uint8_t* row = reinterpret_cast<const uint8_t*>(base) + r * stride;
    if constexpr (KIND < 0) return *reinterpret_cast<const uint4*>(row + (int64_t) k0 * 2);
    else {
        uint32_t h[8];
        strata::kernels::dq::values8<KIND>(row, k0, [&h](int i, float v) { h[i] = __half_as_ushort(__float2half_rn(v)); });
        return make_uint4(h[0] | (h[1] << 16), h[2] | (h[3] << 16), h[4] | (h[5] << 16), h[6] | (h[7] << 16));
    }
}
__device__ __forceinline__ uint16_t half_of(const uint4& v, int k) {
    const uint32_t w = k < 2 ? v.x : k < 4 ? v.y : k < 6 ? v.z : v.w;
    return (uint16_t) ((k & 1) ? w >> 16 : w & 0xffffu);
}

template <int XK, int WK, int VAR>
__global__ void __launch_bounds__(THREADS, 2) gemm_kernel(const uint16_t* __restrict__ X, const void* __restrict__ W, int64_t w_stride,
                                                          float* __restrict__ Y, int64_t ldy, int T, int N, int K) {
    constexpr int KC = VAR == 2 ? 8 : 16, P = KC / 8;             // P: pieces of eight values a row and stage
    constexpr int WE = WK == kBf16 ? kBf16 : kF16;                // W's 16-bit form
    using SX = std::conditional_t<VAR == 2, float, uint16_t>;
    using SW = std::conditional_t<VAR == 0, uint16_t, float>;
    __shared__ __align__(16) SX sx[2][KC][B];
    __shared__ __align__(16) SW sw[2][KC][B];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int t0 = blockIdx.y * B, n0 = blockIdx.x * B;
    // the loader's part of this thread: with KC 16 a piece of X and one of W, with KC 8 one of the two
    const int row = tid & (B - 1), piece = P == 2 ? tid >> 7 : 0;
    const bool do_x = (P == 2 || tid < B) && t0 + row < T, do_w = (P == 2 || tid >= B) && n0 + row < N;
    const bool put_x = P == 2 || tid < B, put_w = P == 2 || tid >= B;
    uint4 px = make_uint4(0u, 0u, 0u, 0u), pw = px;
    const auto load = [&](int k0) {
        if (do_x) px = fetch8<XK>(X, (int64_t) K * 2, t0 + row, k0 + piece * 8);
        if (do_w) pw = fetch8<WK>(W, w_stride, n0 + row, k0 + piece * 8);
    };
    const auto store = [&](int b) {
        if (put_x) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if constexpr (VAR == 2) sx[b][piece * 8 + k][row] = widen<XK>(half_of(px, k));
                else sx[b][piece * 8 + k][row] = half_of(px, k);
            }
        }
        if (put_w) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if constexpr (VAR == 0) sw[b][piece * 8 + k][row] = half_of(pw, k);
                else sw[b][piece * 8 + k][row] = widen<WE>(half_of(pw, k)) * (VAR == 1 && XK == kF16 ? 0x1p112f : 1.0f);
            }
        }
    };
    float acc[R][R];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < R; ++j) acc[i][j] = 0.0f;
    load(0);
    store(0);
    for (int k0 = 0, b = 0; k0 < K; k0 += KC, b ^= 1) {
        const bool more = k0 + KC < K;
        if (more) load(k0 + KC);
        __syncthreads();            // buffer b is written, buffer b ^ 1 has no reader left
        if (more) store(b ^ 1);
#pragma unroll 1
        for (int k = 0; k < KC; ++k) {
            float x[R], w[R];
            if constexpr (VAR == 2) {
                const float4* p = reinterpret_cast<const float4*>(&sx[b][k][ty * R]);
                const float4 u = p[0], v = p[1];
                x[0] = u.x; x[1] = u.y; x[2] = u.z; x[3] = u.w; x[4] = v.x; x[5] = v.y; x[6] = v.z; x[7] = v.w;
            } else {
                const uint4 u = *reinterpret_cast<const uint4*>(&sx[b][k][ty * R]);
                widen2<XK, VAR>(u.x, x[0], x[1]); widen2<XK, VAR>(u.y, x[2], x[3]);
                widen2<XK, VAR>(u.z, x[4], x[5]); widen2<XK, VAR>(u.w, x[6], x[7]);
            }
            if constexpr (VAR != 0) {
                const float4* p = reinterpret_cast<const float4*>(&sw[b][k][tx * R]);
                const float4 u = p[0], v = p[1];
                w[0] = u.x; w[1] = u.y; w[2] = u.z; w[3] = u.w; w[4] = v.x; w[5] = v.y; w[6] = v.z; w[7] = v.w;
            } else {
                const uint4 u = *reinterpret_cast<const uint4*>(&sw[b][k][tx * R]);
                widen2<WE, 0>(u.x, w[0], w[1]); widen2<WE, 0>(u.y, w[2], w[3]);
                widen2<WE, 0>(u.z, w[4], w[5]); widen2<WE, 0>(u.w, w[6], w[7]);
            }
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int j = 0; j < R; ++j) acc[i][j] = fmaf(x[i], w[j], acc[i][j]);
        }
    }
    const int n = n0 + tx * R;
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int t = t0 + ty * R + i;
        if (t >= T) break;
        float* y = Y + (int64_t) t * ldy + n;
#pragma unroll
        for (int j = 0; j < R; ++j)
            if (n + j < N) y[j] = acc[i][j];
    }
}

// One to four outputs a token (the hyper-connections' inject, the shared expert's gate): the kernel above pays for 128 of them.  A thread is a token and reads its
// activations itself, NC values a stage and one stage ahead; the weights go through shared memory.  The same chain of sums, so the same bits.
constexpr int NW = 4, NC = 64;
template <int XK, int WK>
__global__ void __launch_bounds__(128, 4) narrow_kernel(const uint16_t* __restrict__ X, const void* __restrict__ W, int64_t w_stride,
                                                        float* __restrict__ Y, int64_t ldy, int T, int N, int K) {
    constexpr int WE = WK == kBf16 ? kBf16 : kF16;
    __shared__ __align__(16) float sw[2][NC][NW];
    const int tid = threadIdx.x, t = blockIdx.x * 128 + tid, wr = tid >> 3, wp = tid & 7;   // weight row and piece of eight this thread stages
    const bool has = t < T, put = wr < NW;
    uint4 x[2][NC / 8], w = make_uint4(0u, 0u, 0u, 0u);
    const auto load = [&](int b, int k0) {
        if (has)
#pragma unroll
            for (int i = 0; i < NC / 8; ++i) x[b][i] = fetch8<XK>(X, (int64_t) K * 2, t, k0 + 8 * i);
        if (wr < N && put) w = fetch8<WK>(W, w_stride, wr, k0 + 8 * wp);
    };
    const auto store = [&](int b) {
        if (put)
#pragma unroll
            for (int k = 0; k < 8; ++k) sw[b][8 * wp + k][wr] = widen<WE>(half_of(w, k));
    };
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const auto stage = [&](int b, int k0) {   // the sums of stage k0 (buffer b), the inputs of the next one on their way
        if (k0 + NC < K) load(b ^ 1, k0 + NC);
        __syncthreads();
        if (k0 + NC < K) store(b ^ 1);
#pragma unroll
        for (int i = 0; i < NC / 8; ++i)
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float v = widen<XK>(half_of(x[b][i], k));
                const float4 q = *reinterpret_cast<const float4*>(sw[b][8 * i + k]);
                a0 = fmaf(v, q.x, a0); a1 = fmaf(v, q.y, a1); a2 = fmaf(v, q.z, a2); a3 = fmaf(v, q.w, a3);
            }
    };
    load(0, 0);
    store(0);
    for (int k0 = 0; k0 < K; k0 += 2 * NC) { stage(0, k0); stage(1, k0 + NC); }
    if (!has) return;
    float* y = Y + (int64_t) t * ldy;
    y[0] = a0;
    if (N > 1) y[1] = a1;
    if (N > 2) y[2] = a2;
    if (N > 3) y[3] = a3;
}

__global__ void add_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}
__global__ void widen_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = widen<kF16>(in[i]);
}

std::atomic<uint64_t> g_launches{0};
int g_variant = -1;
bool g_narrow = true;

template <int XK, int WK>
void launch(const uint16_t* X, const void* W, int64_t w_stride, float* Y, int64_t ldy, int64_t T, int64_t N, int64_t K, cudaStream_t st) {
    const dim3 grid((unsigned) ((N + B - 1) / B), (unsigned) ((T + B - 1) / B));
    const bool narrow = N <= NW && K % (2 * NC) == 0 && g_narrow;
    if (narrow) narrow_kernel<XK, WK><<<(unsigned) ((T + 127) / 128), 128, 0, st>>>(X, W, w_stride, Y, ldy, (int) T, (int) N, (int) K);
    else switch (variant()) {
        case 1: gemm_kernel<XK, WK, 1><<<grid, THREADS, 0, st>>>(X, W, w_stride, Y, ldy, (int) T, (int) N, (int) K); break;
        case 2: gemm_kernel<XK, WK, 2><<<grid, THREADS, 0, st>>>(X, W, w_stride, Y, ldy, (int) T, (int) N, (int) K); break;
        default: gemm_kernel<XK, WK, 0><<<grid, THREADS, 0, st>>>(X, W, w_stride, Y, ldy, (int) T, (int) N, (int) K); break;
    }
    if (g_launches.fetch_add(1, std::memory_order_relaxed) == 0)
        std::fprintf(stderr, "prefill gemm: dense products by the FP32 kernel for cards without tensor cores (STRATA_SIMT_DENSE=%d, variant %d)\n",
                     dense_mode(), variant());
}

int env_int(const char* name, int unset) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atoi(v) : unset;
}

}  // namespace

int dense_mode() {
    static const int mode = env_int("STRATA_SIMT_DENSE", 0);
    return mode;
}
int parts() {
    static const int mask = env_int("STRATA_SIMT_PARTS", kDense | kBf16Products | kF16Products);
    return mask;
}
int variant() {
    static const int env = env_int("STRATA_SIMT_VARIANT", 0);
    return g_variant >= 0 ? g_variant : env;
}
void set_variant(int v) { g_variant = v; }
void set_narrow(bool on) { g_narrow = on; }
uint64_t launches() { return g_launches.load(std::memory_order_relaxed); }

bool check_on() {
    static const bool on = env_int("STRATA_SIMT_CHECK", 0) != 0;
    return on;
}
void check(const char* route, const float* ours, const float* original, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream) {
    if (ldy <= 0) ldy = N;
    const size_t n = (size_t) ((T - 1) * ldy + N);
    std::vector<float> a(n), b(n);
    cudaStreamSynchronize((cudaStream_t) stream);
    if (cudaMemcpy(a.data(), ours, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess || cudaMemcpy(b.data(), original, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    double num = 0, den = 0;
    size_t bits = 0;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < N; ++i) {
            const float x = a[(size_t) (t * ldy + i)], y = b[(size_t) (t * ldy + i)];
            bits += std::memcmp(&x, &y, 4) != 0;
            num += ((double) x - y) * ((double) x - y);
            den += (double) y * y;
        }
    const double rel = den > 0 ? std::sqrt(num / den) : num > 0 ? 1.0 : 0.0;
    static std::map<std::string, double> worst;
    const std::string key = std::string(route) + " N " + std::to_string(N) + " K " + std::to_string(K) + " T " + std::to_string(T);
    const auto it = worst.find(key);
    if (it != worst.end() && !(rel > it->second)) return;
    worst[key] = rel;
    std::fprintf(stderr, "simt check: %s ldy %lld: relative distance %.2e, %zu of %lld values differ\n", key.c_str(), (long long) ldy, rel, bits, (long long) (T * N));
}

void widen_f16(const uint16_t* in, float* out, int64_t n, void* stream) {
    if (n > 0) widen_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(in, out, n);
}

void add_to(const float* x, float* y, int64_t n, void* stream) {
    if (n > 0) add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, y, n);
}

bool gemm(int x_kind, const uint16_t* X, int w_kind, const void* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream) {
    if (T <= 0 || N <= 0) return true;
    const bool blocks = w_kind >= 0;
    if (K <= 0 || K % 16 != 0 || (blocks && (K % 256 != 0 || !strata::kernels::dq::values8_supported(w_kind))) ||
        ((uintptr_t) X & 15u) != 0 || (!blocks && ((uintptr_t) W & 15u) != 0) || T > (1 << 22) || N > (1 << 22) || K > (1 << 22)) return false;
    if (ldy <= 0) ldy = N;
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t stride = blocks ? strata::kernels::dq::row_bytes(w_kind, K) : K * 2;
    if (x_kind == kBf16) {
        if (w_kind != kBf16) return false;
        launch<kBf16, kBf16>(X, W, stride, Y, ldy, T, N, K, st);
        return true;
    }
    if (x_kind != kF16) return false;
    switch (w_kind) {
        case kF16: launch<kF16, kF16>(X, W, stride, Y, ldy, T, N, K, st); return true;
        case kBf16: launch<kF16, kBf16>(X, W, stride, Y, ldy, T, N, K, st); return true;
        case 8: launch<kF16, 8>(X, W, stride, Y, ldy, T, N, K, st); return true;
        case 12: launch<kF16, 12>(X, W, stride, Y, ldy, T, N, K, st); return true;
        case 13: launch<kF16, 13>(X, W, stride, Y, ldy, T, N, K, st); return true;
        case 14: launch<kF16, 14>(X, W, stride, Y, ldy, T, N, K, st); return true;
        case 23: launch<kF16, 23>(X, W, stride, Y, ldy, T, N, K, st); return true;
        default: return false;
    }
}

}  // namespace strata::prefill::simt
