// src/kernels/cuda/hc_tu117.cu - see include/strata/kernels/hc_tu117.hpp.
//
// gr_down_q8_kernel and gr_up_q8_kernel load a block's weights 2 bytes at a time, meet at a barrier, then compute without asking for anything: loading and
// computing do not overlap, and the last blocks run on a half-empty card.  Here the matrices are in fused_gr.cu's coalesced layout (kinds 1 and 3: a
// lane's codes 16 bytes at a time), and four blocks an SM stay to the end.  Each stages its inputs once, its first rows already asked for, then every
// warp walks its rows alone, no barrier: down, rows of a 1 024-value slice; up, the 8 rows of two output columns, whose sums over the streams stay in
// registers.
// A weight is d * q, exact in FP32.  Its byte is dropped into the mantissa of 2^15 (32768 + q + 128) and one fused multiply-add with d and -32896 d
// (also exact: 11 + 9 bits) gives the product, without the conversion unit.
#include "strata/kernels/hc_tu117.hpp"

#include "strata/core/geometry.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && !defined(STRATA_GPU_METAL)
namespace {

constexpr int N = 2048, HC = 4, LR = 256, D = N * HC, PR = LR + HC, KC = 1024, NKC = D / KC, CPS = N / KC, SPB = KC / 128, UPS = LR / 128;
constexpr int THREADS = 256, WARPS = 8, B8 = 34, PER_SM = 4;
struct Args { FusedGrArgs a[kFusedGrMaxT]; };

__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { uint32_t v; asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ uint4 ld128(const uint8_t* p) {
    uint4 v; asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ float scale(const uint8_t* p) { return __half2float(__ushort_as_half((unsigned short) ld16(p))); }
__device__ __forceinline__ float4 weights(uint32_t codes, float d) {
    const float c = d * -32896.0f;
    const uint32_t q = codes ^ 0x80808080u;
    return make_float4(__fmaf_rn(d, __uint_as_float(__byte_perm(q, 0x47u, 0x4505)), c), __fmaf_rn(d, __uint_as_float(__byte_perm(q, 0x47u, 0x4515)), c),
                       __fmaf_rn(d, __uint_as_float(__byte_perm(q, 0x47u, 0x4525)), c), __fmaf_rn(d, __uint_as_float(__byte_perm(q, 0x47u, 0x4535)), c));
}
__device__ __forceinline__ float dot4(const float4& w, const float4& x, float acc) {
    return __fmaf_rn(w.w, x.w, __fmaf_rn(w.z, x.z, __fmaf_rn(w.y, x.y, __fmaf_rn(w.x, x.x, acc))));
}

__host__ __device__ constexpr int pow2(int t) { return t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : 8; }
// The sums of P tokens over the warp, each by the tree "lanes 16, 8, 4, 2, 1 apart": while several are left, the two halves of the warp trade tokens and
// each goes on with one of the pair.  A lane ends with token `token_of(lane)`'s sum.
template <int P> __device__ __forceinline__ float warp_sums(float* v, int lane) {
    int o = 16;
#pragma unroll
    for (int n = P; n > 1; n >>= 1, o >>= 1)
#pragma unroll
        for (int i = 0; i < n / 2; ++i) {
            const bool up = (lane & o) != 0;
            v[i] = __fadd_rn(up ? v[i + n / 2] : v[i], __shfl_xor_sync(0xffffffffu, up ? v[i] : v[i + n / 2], o));
        }
    float s = v[0];
#pragma unroll
    for (; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    return s;
}
template <int P> __device__ __forceinline__ int token_of(int lane) { return lane * P / 32; }   // the lane's top bits

// down's inputs: a slice of the normalized, updated streams in shared memory, and its sum of squares (block 0)
template <int T> __device__ __forceinline__ void stage(const Args& m, float4 (*xs)[KC / 4], float (*red)[T], float* ssg) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, kc = blockIdx.y, c = kc / CPS;
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoid(a.inj_prev[c] / (float) HC) : 0.0f;
        const int col = kc * KC + 4 * t;
        float4 v = *reinterpret_cast<const float4*>(a.R + col);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
            v.x = __fmaf_rn(b.x, gw, v.x); v.y = __fmaf_rn(b.y, gw, v.y); v.z = __fmaf_rn(b.z, gw, v.z); v.w = __fmaf_rn(b.w, gw, v.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
        xs[k][t] = make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w);
        float s = __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y))));   // fused_gr.cu gr_ssp4_locked
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
        if (lane == 0) red[warp][k] = s;
    }
    __syncthreads();
    if (blockIdx.x == 0 && t < T) {
        float s = 0.0f;
        for (int i = 0; i < WARPS; ++i) s += red[i][t];
        ssg[t * NKC + kc] = s;
    }
}
// up's: the streams' norms, then silu(down's output) in shared memory; block 0 also writes the norms and the injections
template <int T> __device__ __forceinline__ void middle(const Args& m, float4 (*lo)[LR / 4], float (*rs)[HC], const float* part, const float* ssg) {
    const int t = threadIdx.x;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < CPS; ++j) ss += ssg[k * NKC + c * CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rs[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < CPS; ++j) p += part[((size_t) k * NKC + c * CPS + j) * PR + r];
            sum = __fmaf_rn(rs[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            reinterpret_cast<float*>(lo[k])[r] = x / (1.0f + __expf(-x));
        } else m.a[k].inject_out[r - LR] = sum;
    }
    __syncthreads();
}

// RW rows a warp at once from two tokens on: the inputs, 16 bytes a lane out of shared memory, then serve both
template <int T, int RW>
__global__ void __launch_bounds__(THREADS, T <= 4 ? PER_SM : 3) hc_down(Args m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = RW * pow2(T);
    __shared__ __align__(16) float4 xs[T][KC / 4];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, sub = lane & 7, bl = lane >> 3, kc = blockIdx.y, stride = (int) gridDim.x * WARPS * RW;
    int r = ((int) blockIdx.x * WARPS + warp) * RW;
    struct Row { uint4 a, b; float d; } w[RW];
    const auto fetch = [&](int row) {   // 1 024 codes, a lane's 32 side by side; the 32 scales, one a lane
        if (row >= LR) return;
#pragma unroll
        for (int j = 0; j < RW; ++j) {
            const uint8_t *q = m.a[0].q8_down + (size_t) (row + j) * D + (size_t) kc * KC + 16 * lane;
            w[j].a = ld128(q); w[j].b = ld128(q + 512);
            w[j].d = scale(m.a[0].q8_down + (size_t) LR * D + ((size_t) (row + j) * (D / 32) + (size_t) kc * (KC / 32) + lane) * 2);
        }
    };
    fetch(r);
    stage<T>(m, xs, red, ssg);
    const int v = token_of<P>(lane), k_ = v / RW;
    const bool own = lane % (32 / P) == 0 && k_ < T;
    for (; r < LR; r += stride) {
        float acc[P];
#pragma unroll
        for (int i = 0; i < P; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            float4 f[RW];
#pragma unroll
            for (int j = 0; j < RW; ++j) {
                const uint4& q = s < 4 ? w[j].a : w[j].b;
                f[j] = weights((s & 3) == 0 ? q.x : (s & 3) == 1 ? q.y : (s & 3) == 2 ? q.z : q.w, __shfl_sync(0xffffffffu, w[j].d, 4 * s + bl));
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = xs[k][8 * (4 * s + bl) + sub];
#pragma unroll
                for (int j = 0; j < RW; ++j) acc[k * RW + j] = dot4(f[j], x, acc[k * RW + j]);
            }
        }
        fetch(r + stride);
        const float s = warp_sums<P>(acc, lane);
        if (own) part[((size_t) k_ * NKC + kc) * PR + r + v % RW] = s;
    }
    const int i = (int) blockIdx.x * WARPS + warp;   // the four inject rows keep their own format
    if (i < HC && (m.a[0].q8_inject || m.a[0].w_inject)) {
        constexpr int PI = pow2(T);
        float acc[PI];
#pragma unroll
        for (int k = 0; k < PI; ++k) acc[k] = 0.0f;
        for (int s = 0; s < SPB; ++s) {
            const int at = 32 * (4 * s + bl) + 4 * sub;
            float4 q;
            if (m.a[0].q8_inject) {
                const uint8_t* block = m.a[0].q8_inject + ((size_t) i * (D / 32) + (size_t) kc * (KC / 32) + 4 * s + bl) * B8;
                q = weights(ld16(block + 2 + 4 * sub) | ld16(block + 4 + 4 * sub) << 16, scale(block));
            } else {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) i * D + (size_t) kc * KC + at);
                q = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            }
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = dot4(q, xs[k][at / 4], acc[k]);
        }
        const float s = warp_sums<PI>(acc, lane);
        if (lane % (32 / PI) == 0 && token_of<PI>(lane) < T) part[((size_t) token_of<PI>(lane) * NKC + kc) * PR + LR + i] = s;
    }
}

// A warp's 2 176 bytes are the 8 rows of two output columns (4 streams each): 8 T sums over the lanes.  They are formed ROWS rows at a time (at most 16 sums in
// registers) and the lanes trade them down to one each, so a lane then owns one token's row in every batch, its scalars, and one sigmoid.
template <int T>
__global__ void __launch_bounds__(THREADS, T <= 4 ? PER_SM : 3) hc_up(Args m, const float* __restrict__ part, const float* __restrict__ ssg) {
    constexpr int ROWS = T <= 2 ? 8 : T <= 4 ? 4 : 2, BATCHES = 8 / ROWS, P = ROWS * pow2(T), UNITS = N / 2;
    __shared__ __align__(16) float4 lo[T][LR / 4];
    __shared__ float rs[T][HC];
    const int t = threadIdx.x, lane = t & 31, bl = lane >> 3, stride = (int) gridDim.x * WARPS;
    const int v = token_of<P>(lane), rr = v % ROWS, k_ = v / ROWS, c0 = rr >> 1;   // this lane's: row rr of a batch (stream c0 + ROWS / 2 a batch, column rr & 1), token k_
    const bool own = lane % (32 / P) == 0 && k_ < T;
    int u = (int) blockIdx.x * WARPS + (t >> 5);
    struct { uint4 q[4]; float d[2]; float R[BATCHES], wn[BATCHES], bo; } w;
    float ip[BATCHES];
    const FusedGrArgs& a = m.a[own ? k_ : 0];
    const auto column = [&](int unit) { return (unit / 16) * 32 + unit % 16 + 16 * (rr & 1); };
    const auto stream = [&](int b) { return c0 + b * (ROWS / 2); };
    const auto fetch = [&](int unit) {
        if (unit >= UNITS) return;
        const uint8_t *q = m.a[0].q8_up + (size_t) unit * 2048 + 16 * lane, *d = m.a[0].q8_up + (size_t) HC * N * LR + (size_t) unit * 128 + 2 * lane;
#pragma unroll
        for (int i = 0; i < 4; ++i) w.q[i] = ld128(q + 512 * i);
        w.d[0] = scale(d); w.d[1] = scale(d + 64);
        if (!own) return;
        const int col = column(unit);
#pragma unroll
        for (int b = 0; b < BATCHES; ++b) { w.R[b] = a.R[stream(b) * N + col]; w.wn[b] = a.w_norm[stream(b) * N + col]; }
        if (a.apply) w.bo = a.bo_prev[col];
    };
    fetch(u);
    if (own && a.apply)
#pragma unroll
        for (int b = 0; b < BATCHES; ++b) ip[b] = 2.0f * sigmoid(a.inj_prev[stream(b)] / (float) HC);
    middle<T>(m, lo, rs, part, ssg);
    for (; u < UNITS; u += stride) {
        const int col = column(u);
        float g[BATCHES];
#pragma unroll
        for (int b = 0; b < BATCHES; ++b) {
            float acc[P];
#pragma unroll
            for (int i = 0; i < P; ++i) acc[i] = 0.0f;
#pragma unroll
            for (int s = 0; s < UPS; ++s) {
                float4 x[T];
#pragma unroll
                for (int k = 0; k < T; ++k) x[k] = lo[k][lane + 32 * s];
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    const int row = b * ROWS + i;
                    const uint4& q = w.q[row >> 1];
                    const float4 f = weights(row & 1 ? (s ? q.w : q.z) : (s ? q.y : q.x), __shfl_sync(0xffffffffu, w.d[row >> 2], 8 * (row & 3) + 4 * s + bl));
#pragma unroll
                    for (int k = 0; k < T; ++k) acc[k * ROWS + i] = dot4(f, x[k], acc[k * ROWS + i]);
                }
            }
            g[b] = warp_sums<P>(acc, lane);
        }
        const float bo = w.bo;
        float rv[BATCHES], wn[BATCHES];
#pragma unroll
        for (int b = 0; b < BATCHES; ++b) { rv[b] = w.R[b]; wn[b] = w.wn[b]; }
        fetch(u + stride);
#pragma unroll
        for (int b = 0; b < BATCHES; ++b) {
            if (own && a.apply) { rv[b] = __fmaf_rn(bo, ip[b], rv[b]); a.R_out[stream(b) * N + col] = rv[b]; }
            g[b] = own ? __fmul_rn(__fmul_rn(__fmul_rn(rv[b], wn[b]), rs[k_][stream(b)]), sigmoid(g[b])) : 0.0f;
        }
        float s = 0.0f;   // over the streams in order, on the lanes of stream 0
#pragma unroll
        for (int b = 0; b < BATCHES; ++b)
#pragma unroll
            for (int i = 0; i < ROWS / 2; ++i) s = __fadd_rn(s, i == 0 ? g[b] : __shfl_sync(0xffffffffu, g[b], lane + i * 2 * (32 / P)));
        if (own && c0 == 0) a.mixed[col] = s / (float) HC;
    }
}

int sms() {
    static int n[16];
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 16) { (void) cudaGetLastError(); return 0; }
    if (!n[d]) (void) cudaDeviceGetAttribute(&n[d], cudaDevAttrMultiProcessorCount, d);
    return n[d];
}
Args pack(const FusedGrArgs* a, int T) { Args m; for (int k = 0; k < T; ++k) m.a[k] = a[k]; return m; }
template <int T> void go_down(const Args& m, float* scratch, cudaStream_t s) {
    constexpr int fit = (64 << 10) / (T * (KC + WARPS) * 4), most = T <= 4 ? PER_SM : 3, per_sm = fit < most ? fit : most;   // blocks whose shared memory an SM holds at once
    const int near = (sms() * per_sm + NKC / 2) / NKC, per = near > 0 ? near : 1;
    const dim3 grid((unsigned) per, NKC); float* ssg = scratch + (size_t) T * NKC * PR;
    hc_down<T, T == 1 ? 1 : 2><<<grid, THREADS, 0, s>>>(m, scratch, ssg);
}
template <int T> void go_up(const Args& m, const float* scratch, cudaStream_t s) {
    const unsigned grid = (unsigned) (sms() * (T <= 4 ? PER_SM : 3)); const float* ssg = scratch + (size_t) T * NKC * PR;
    hc_up<T><<<grid, THREADS, 0, s>>>(m, scratch, ssg);
}

}  // namespace

bool hc_tu117_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_TU117"); return v != nullptr && v[0] == '1' && v[1] == '\0'; }();
    return on;
}
bool hc_tu117_supported(const FusedGrArgs* a, int T) {
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != N || g.hc != HC || g.hc_lr != LR || T < 1 || T > kFusedGrMaxT || !a[0].q8_down || !a[0].q8_up || sms() == 0) return false;
    for (int k = 0; k < T; ++k) if (a[k].q8_mixed != nullptr) return false;   // STRATA_QFUSE: the old kernels
    return true;
}
#define STRATA_T(F, ...) switch (n_tok) { case 1: F<1>(__VA_ARGS__); break; case 2: F<2>(__VA_ARGS__); break; case 3: F<3>(__VA_ARGS__); break; case 4: F<4>(__VA_ARGS__); break; \
    case 5: F<5>(__VA_ARGS__); break; case 6: F<6>(__VA_ARGS__); break; case 7: F<7>(__VA_ARGS__); break; default: F<8>(__VA_ARGS__); }
void hc_tu117_down(const FusedGrArgs* a, int n_tok, float* scratch, void* stream) { STRATA_T(go_down, pack(a, n_tok), scratch, static_cast<cudaStream_t>(stream)) }
void hc_tu117_up(const FusedGrArgs* a, int n_tok, float* scratch, void* stream) { STRATA_T(go_up, pack(a, n_tok), scratch, static_cast<cudaStream_t>(stream)) }
#undef STRATA_T
#else
bool hc_tu117_on() { return false; }
bool hc_tu117_supported(const FusedGrArgs*, int) { return false; }
void hc_tu117_down(const FusedGrArgs*, int, float*, void*) {}
void hc_tu117_up(const FusedGrArgs*, int, float*, void*) {}
#endif

}  // namespace strata::kernels
