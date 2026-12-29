// src/kernels/cuda/qsa_prompt_select_rdna2.cu - see include/strata/kernels/qsa_prompt_select_rdna2.hpp.
#include "strata/kernels/qsa_prompt_select_rdna2.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if (defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)) || (!defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60))
#define STRATA_PSELECT_R2_BUILT 1   // the CUDA side only serves the parity test
#else
#define STRATA_PSELECT_R2_BUILT 0
#endif

namespace strata::kernels {

int64_t pselect_rdna2_min_blocks() {
    static const int64_t blocks = [] () -> int64_t {
        const char* v = std::getenv("STRATA_PSELECT_RDNA2");
        const long long n = v != nullptr ? std::atoll(v) : 0;
        if (n <= 0) return -1;
#if STRATA_PSELECT_R2_BUILT
        const long long tokens = n == 1 ? 28672 : std::max(n, 4096ll);
        std::fprintf(stderr, "strata pselect: STRATA_PSELECT_RDNA2: the prompt's block selection on the INT8 scan from %lld tokens\n", tokens);
        return tokens / 4;
#else
        std::fprintf(stderr, "strata pselect: STRATA_PSELECT_RDNA2 is set, but this build has no RDNA2 kernels\n");
        return -1;
#endif
    }();
    return blocks;
}

#if STRATA_PSELECT_R2_BUILT
namespace {

constexpr int D = 128, H = 4, R = 4;
static_assert(D == strata::core::kCompiledGeometry.idx_key_dim && H == strata::core::kCompiledGeometry.idx_q_heads &&
              R == strata::core::kCompiledGeometry.idx_block, "compiled for core/geometry.hpp");
constexpr int NW = D / 4;            // code words a row
constexpr int TR = 128;              // rows a tile; a tile's codes are [word][row], as the GEMM's shared memory holds them
constexpr int TQ = TR / H;           // queries a tile
constexpr int CAND = 3584;           // candidates a query can have
constexpr int SAMPLES = 4096;

__device__ __forceinline__ uint32_t order_key(float s) {   // qsa_select.cu's
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float key_value(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ int scan256(int v, int* wave, int& total) {   // exclusive sum over a 256-thread block
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wave[w] = x;
    __syncthreads();
    int before = 0, all = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = wave[i];
        if (i < w) before += n;
        all += n;
    }
    __syncthreads();
    total = all;
    return before + x - v;
}

// (scale, |codes|, |residual| / scale) of a row x = scale * codes + residual, the norms rounded up.  A row with a value
// that is not finite gets a residual no score can beat: its pairs are always candidates.
__global__ void __launch_bounds__(32) r2_quantize_kernel(const float* __restrict__ x, int32_t* __restrict__ codes,
                                                         float4* __restrict__ meta, int stride,
                                                         int32_t* __restrict__ s_codes, float4* __restrict__ s_meta) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const float4 v = reinterpret_cast<const float4*>(x)[(size_t) row * NW + lane];
    const float a = wave_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float sum = v.x * 0.0f + v.y * 0.0f + v.z * 0.0f + v.w * 0.0f;   // not 0 with an inf or a NaN
    const bool bad = wave_max(sum == 0.0f ? 0.0f : 1.0f) != 0.0f || (a > 0.0f && a < 1e-20f) || a > 1e20f;
    const float s = bad || a == 0.0f ? 1.0f : a / 127.0f, inv = bad || a == 0.0f ? 0.0f : 127.0f / a;
    const auto code = [&](float f) { return fminf(fmaxf(rintf(f * inv), -127.0f), 127.0f); };
    const float4 c = bad ? make_float4(0.f, 0.f, 0.f, 0.f) : make_float4(code(v.x), code(v.y), code(v.z), code(v.w));
    const float4 e = make_float4(fmaf(-s, c.x, v.x), fmaf(-s, c.y, v.y), fmaf(-s, c.z, v.z), fmaf(-s, c.w, v.w));
    const uint32_t w = ((uint32_t) (int) c.x & 255u) | ((uint32_t) (int) c.y & 255u) << 8 | ((uint32_t) (int) c.z & 255u) << 16 |
                       ((uint32_t) (int) c.w & 255u) << 24;
    const float n2 = wave_sum(c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w);
    const float e2 = wave_sum(e.x * e.x + e.y * e.y + e.z * e.z + e.w * e.w);
    const float4 m = bad ? make_float4(1.0f, 0.0f, 1e15f, 0.0f)
                         : make_float4(s, sqrtf(n2) * 1.00001f, sqrtf(e2) / s * 1.00001f, 0.0f);
    codes[(size_t) (row / TR) * TR * NW + lane * TR + row % TR] = (int32_t) w;
    if (lane == 0) meta[row] = m;
    if (stride > 0 && row % stride == 0) {
        const int i = row / stride;
        s_codes[(size_t) (i / TR) * TR * NW + lane * TR + i % TR] = (int32_t) w;
        if (lane == 0) s_meta[i] = m;
    }
}

// 32 queries x 128 blocks: 256 threads of 2 queries x 4 heads x 8 blocks.  SAMPLE: the scores of the sampled blocks.
// Otherwise a bit a block: is the score's upper bound at or above theta?  With x = s (c + r) for the query's head (q) and the
// block (k): x_q . x_k / (s_q s_k) = c_q . c_k + r_q . (c_k + r_k) + c_q . r_k, so it is at most c_q . c_k + |r_q| (|c_k| +
// |r_k|) + |c_q| |r_k|; 2e-5 of the norms' product covers the FP32 sums' own rounding (128 steps: 7.7e-6) and this one's.
template <bool SAMPLE>
__global__ void __launch_bounds__(256) r2_scan_kernel(const int32_t* __restrict__ qc, const float4* __restrict__ qm,
                                                      const int32_t* __restrict__ kc, const float4* __restrict__ km,
                                                      const int32_t* __restrict__ steps, int nq, int stride,
                                                      const float* __restrict__ theta, uint8_t* __restrict__ mask,
                                                      float* __restrict__ scores, int64_t ld) {
    __shared__ __align__(16) int32_t Q[NW][TR];
    __shared__ __align__(16) int32_t K[NW][TR];
    const int b0 = blockIdx.x * TR, q0 = blockIdx.y * TQ;
    const int last = min(q0 + TQ, nq) - 1;
    if ((int64_t) b0 * (SAMPLE ? stride : 1) >= steps[(size_t) last * kStepCount + kStepNBid]) return;   // n_bid rises with the query
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
#pragma unroll
    for (int i = 0; i < NW * TR / 4 / 256; ++i) {
        const int j = t + 256 * i;
        const int4 a = reinterpret_cast<const int4*>(qc + (size_t) blockIdx.y * TR * NW)[j];
        const int4 b = reinterpret_cast<const int4*>(kc + (size_t) blockIdx.x * TR * NW)[j];
        reinterpret_cast<int4*>(Q)[j] = a;
        reinterpret_cast<int4*>(K)[j] = b;
    }
    __syncthreads();
    int acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;
#pragma unroll 4
    for (int w = 0; w < NW; ++w) {
        const int4 qa = *reinterpret_cast<const int4*>(&Q[w][ty * 8]), qb = *reinterpret_cast<const int4*>(&Q[w][ty * 8 + 4]);
        const int4 ka = *reinterpret_cast<const int4*>(&K[w][tx * 8]), kb = *reinterpret_cast<const int4*>(&K[w][tx * 8 + 4]);
        const int qr[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        const int kr[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = STRATA_DP4A(qr[i], kr[j], acc[i][j]);
    }
    float ks[8], n = 0.0f, e = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float4 m = km[b0 + tx * 8 + j];
        ks[j] = m.x;
        n = fmaxf(n, m.y);
        e = fmaxf(e, m.z);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = q0 + ty * 2 + i;
        if (q >= nq) continue;
        float qs[H], up[H];
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float4 m = qm[q * H + h];
            qs[h] = m.x;
            up[h] = SAMPLE ? 0.0f : m.x * (m.z * (n + e) + m.y * e + 2e-5f * (m.y + m.z) * (n + e));
        }
        const float th = SAMPLE ? 0.0f : theta[q];
        uint32_t bits = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float sum = 0.0f;
#pragma unroll
            for (int h = 0; h < H; ++h) sum += fmaxf(fmaf((float) acc[i * H + h][j], qs[h], up[h]), 0.0f);
            const float v = sum * ks[j];
            if constexpr (SAMPLE) scores[(size_t) q * ld + b0 + tx * 8 + j] = v;
            else bits |= (v < th ? 0u : 1u) << j;
        }
        if constexpr (!SAMPLE) mask[(size_t) q * ld + b0 / 8 + tx] = (uint8_t) bits;
    }
}

struct Radix { int hist[256]; int wave[8]; int digit, above; };

// block_topk_kernel's threshold for blocks of one weight: the largest key with `need` keys at or above it, and how many are above
template <class Key>
__device__ __forceinline__ void kth_key(const Key& each_key, int need, Radix& s, uint32_t& thr, int& above) {
    const int t = threadIdx.x;
    uint32_t prefix = 0;
    int cum = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s.hist[t] = 0;
        __syncthreads();
        const uint32_t high = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        each_key([&](uint32_t k) { if (((k ^ prefix) & high) == 0u) atomicAdd(&s.hist[(k >> shift) & 255u], 1); });
        __syncthreads();
        const int v = s.hist[255 - t];   // thread t: digit 255 - t
        int total;
        const int before = cum + scan256(v, s.wave, total);
        if (before < need && (before + v >= need || t == 255)) { s.digit = 255 - t; s.above = before; }
        __syncthreads();
        prefix |= (uint32_t) s.digit << shift;
        cum = s.above;
        __syncthreads();
    }
    thr = prefix;
    above = cum;
}

struct Need { int n_kv, n_bid, width, tail, cells, blocks; };   // the tail block's cells are always in (its score has +1e9)
__device__ __forceinline__ Need need_of(const int32_t* steps, int q) {
    const int32_t* st = steps + (size_t) q * kStepCount;
    Need n;
    n.n_kv = st[kStepNKv]; n.n_bid = st[kStepNBid]; n.width = st[kStepWidth];
    n.tail = n.n_kv - n.n_bid * R;
    n.cells = n.width - n.tail;
    n.blocks = (n.cells + R - 1) / R;
    return n;
}

__global__ void __launch_bounds__(256) r2_theta_kernel(const float* __restrict__ scores, int64_t ld,
                                                       const int32_t* __restrict__ steps, int stride, float* __restrict__ theta) {
    __shared__ uint32_t key[SAMPLES];
    __shared__ Radix s;
    const int q = blockIdx.x, t = threadIdx.x;
    const Need nd = need_of(steps, q);
    const int n = (nd.n_bid + stride - 1) / stride;
    const float share = (float) nd.blocks / (float) stride;
    const int rank = (int) (share + 3.0f * sqrtf(share)) + 2;
    if (nd.n_kv <= nd.width || rank >= n) {
        if (t == 0) theta[q] = -FLT_MAX;
        return;
    }
    for (int i = t; i < n; i += 256) key[i] = order_key(scores[(size_t) q * ld + i]);
    __syncthreads();
    uint32_t thr;
    int above;
    kth_key([&](const auto& f) { for (int i = t; i < n; i += 256) f(key[i]); }, rank, s, thr, above);
    if (t == 0) theta[q] = key_value(thr);
}

__device__ __forceinline__ float exact_score(const float* __restrict__ k, const float* __restrict__ q) {   // block_scores_simt2_kernel's sums
    float acc[H];
#pragma unroll
    for (int h = 0; h < H; ++h) acc[h] = 0.0f;
#pragma unroll 1
    for (int d = 0; d < D; d += 16) {
        float4 v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = reinterpret_cast<const float4*>(k + d)[i];
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float* const p = q + h * D + d;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[h] = fmaf(p[4 * i], v[i].x, acc[h]);
                acc[h] = fmaf(p[4 * i + 1], v[i].y, acc[h]);
                acc[h] = fmaf(p[4 * i + 2], v[i].z, acc[h]);
                acc[h] = fmaf(p[4 * i + 3], v[i].w, acc[h]);
            }
        }
    }
    float sc = 0.0f;
#pragma unroll
    for (int h = 0; h < H; ++h) sc += acc[h] > 0.0f ? acc[h] : 0.0f;
    return sc;
}

// The selected cells of blocks [i0, i1) of this thread, consecutive over the threads and ascending: every block above thr,
// then those at thr by index until the cells run out.
template <class KeyOf, class BlockOf>
__device__ __forceinline__ void emit_cells(int i0, int i1, uint32_t thr, int above, const Need& nd, int32_t* out, Radix& s,
                                           const KeyOf& key_of, const BlockOf& block_of) {
    int eq = 0, gt = 0, total;
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = key_of(i);
        gt += k > thr;
        eq += k == thr;
    }
    const int left0 = nd.cells - above * R - scan256(eq, s.wave, total) * R;   // cells left for this thread's first block at thr
    const int mine = gt * R + min(max(left0, 0), eq * R);
    int pos = scan256(mine, s.wave, total), left = left0;
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = key_of(i);
        const int n = k > thr ? R : k == thr ? min(max(left, 0), R) : 0;
        if (k == thr) left -= R;
        const int b = block_of(i);
        for (int c = 0; c < n; ++c) out[pos++] = b * R + c;
    }
    if ((int) threadIdx.x < nd.tail) out[nd.cells + threadIdx.x] = nd.n_bid * R + threadIdx.x;
}

__global__ void __launch_bounds__(256) r2_select_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, const uint8_t* __restrict__ mask,
                                                        int64_t ld, const float* __restrict__ theta, int64_t cap,
                                                        int32_t* __restrict__ ids, int32_t* __restrict__ redo) {
    __shared__ uint32_t key[CAND];
    __shared__ int block[CAND];
    __shared__ Radix s;
    const int q = blockIdx.x, t = threadIdx.x;
    const Need nd = need_of(steps, q);
    int32_t* const out = ids + (size_t) q * cap;
    if (t == 0) redo[q] = 0;
    if (nd.n_kv <= nd.width) {   // everything is selected
        for (int j = t; j < nd.n_kv; j += 256) out[j] = j;
        return;
    }
    const uint32_t* const words = reinterpret_cast<const uint32_t*>(mask + (size_t) q * ld);
    const int nw = (nd.n_bid + 31) / 32, per_w = (nw + 255) / 256, w0 = t * per_w, w1 = min(w0 + per_w, nw);
    const auto word = [&](int i) {
        const uint32_t w = words[i];
        return i == nw - 1 && nd.n_bid % 32 != 0 ? w & ((1u << (nd.n_bid % 32)) - 1u) : w;
    };
    int c = 0, n;
    for (int i = w0; i < w1; ++i) c += __popc(word(i));
    int pos = scan256(c, s.wave, n);
    if (n > CAND || n < nd.blocks) {
        if (t == 0) redo[q] = 1;
        return;
    }
    for (int i = w0; i < w1; ++i)
        for (uint32_t w = word(i); w != 0u; w &= w - 1u) block[pos++] = i * 32 + __ffs((int) w) - 1;
    __syncthreads();
    const float* const qh = q_idx + (size_t) q * H * D;
    for (int i = t; i < n; i += 256) key[i] = order_key(exact_score(pooled + (size_t) block[i] * D, qh));
    __syncthreads();
    uint32_t thr;
    int above;
    kth_key([&](const auto& f) { for (int i = t; i < n; i += 256) f(key[i]); }, nd.blocks, s, thr, above);
    if (thr < order_key(theta[q])) {   // a block left out could reach the cut-off
        if (t == 0) redo[q] = 1;
        return;
    }
    const int per = (n + 255) / 256;
    emit_cells(min(t * per, n), min(t * per + per, n), thr, above, nd, out, s, [&](int i) { return key[i]; },
               [&](int i) { return block[i]; });
}

// The flagged queries over all their blocks, the scores computed again at every pass
__global__ void __launch_bounds__(256) r2_redo_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                                      const int32_t* __restrict__ steps, int64_t cap, int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ redo, int32_t* __restrict__ redone) {
    __shared__ Radix s;
    const int q = blockIdx.x, t = threadIdx.x;
    if (redo[q] == 0) return;
    if (t == 0 && redone != nullptr) atomicAdd(redone, 1);
    const Need nd = need_of(steps, q);
    const float* const qh = q_idx + (size_t) q * H * D;
    const int per = (nd.n_bid + 255) / 256, b0 = min(t * per, nd.n_bid), b1 = min(b0 + per, nd.n_bid);
    const auto key_of = [&](int b) { return order_key(exact_score(pooled + (size_t) b * D, qh)); };
    uint32_t thr;
    int above;
    kth_key([&](const auto& f) { for (int b = b0; b < b1; ++b) f(key_of(b)); }, nd.blocks, s, thr, above);
    emit_cells(b0, b1, thr, above, nd, ids + (size_t) q * cap, s, key_of, [](int b) { return b; });
}

bool this_card_is_rdna2(int& dev) {
    static int known[64] = {};
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (known[dev] == 0) {
#if defined(__HIPCC__)
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        known[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 1 : 2;
#else
        known[dev] = 1;   // the experimental CUDA build: only where the switch asks for it, to test the prompt pass
#endif
    }
    return known[dev] == 1;
}

}  // namespace

bool qsa_prompt_select_rdna2_any_arch(const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq, int64_t active,
                                      int64_t cap, const QsaShapes& s, int32_t* ids, void* scratch, uint64_t scratch_bytes,
                                      void* stream, int32_t* redone) {
    const int64_t blocks = active - 1;   // complete ones
    if (nq <= 0 || blocks <= 0 || !pooled || !q_idx || !steps || !ids || !scratch || s.idx_dim != D || s.idx_n_head != H ||
        s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s))
        return false;
    int stride = 16;
    while (stride > 4 && blocks / stride < 1024) stride /= 2;
    while (blocks > (int64_t) stride * SAMPLES) stride *= 2;
    const int64_t kt = (blocks + TR - 1) / TR, st = ((blocks + stride - 1) / stride + TR - 1) / TR;
    constexpr int64_t kTile = TR * NW * 4 + TR * (int64_t) sizeof(float4);   // codes and row records
    int64_t batch = std::min<int64_t>((nq + TQ - 1) / TQ * TQ, 1024);
    const auto bytes = [&](int64_t b) { return (kt + st + b / TQ) * kTile + b * (kt * TR / 8 + st * TR * 4 + 8) + 4096; };
    while (batch > TQ && (uint64_t) bytes(batch) > scratch_bytes) batch = batch / 2 / TQ * TQ;
    if (batch < TQ || (uint64_t) bytes(batch) > scratch_bytes) return false;
    uint8_t* at = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(scratch) + 255) & ~uintptr_t(255));
    const auto take = [&](int64_t n) { uint8_t* p = at; at += (n + 255) & ~int64_t(255); return p; };
    auto* const kc = (int32_t*) take(kt * TR * NW * 4);
    auto* const km = (float4*) take(kt * TR * (int64_t) sizeof(float4));
    auto* const sc = (int32_t*) take(st * TR * NW * 4);
    auto* const sm = (float4*) take(st * TR * (int64_t) sizeof(float4));
    auto* const qc = (int32_t*) take(batch / TQ * TR * NW * 4);
    auto* const qm = (float4*) take(batch * H * (int64_t) sizeof(float4));
    auto* const theta = (float*) take(batch * 4);
    auto* const redo = (int32_t*) take(batch * 4);
    auto* const mask = take(batch * kt * TR / 8);
    auto* const samples = (float*) take(batch * st * TR * 4);
    const cudaStream_t cs = (cudaStream_t) stream;
    r2_quantize_kernel<<<(unsigned) blocks, 32, 0, cs>>>(pooled, kc, km, stride, sc, sm);
    for (int64_t t0 = 0; t0 < nq; t0 += batch) {
        const int nb = (int) std::min(batch, nq - t0);
        const float* q = q_idx + t0 * H * D;
        const int32_t* sb = steps + t0 * kStepCount;
        const unsigned qt = (unsigned) ((nb + TQ - 1) / TQ);
        r2_quantize_kernel<<<(unsigned) (nb * H), 32, 0, cs>>>(q, qc, qm, 0, nullptr, nullptr);
        r2_scan_kernel<true><<<dim3((unsigned) st, qt), 256, 0, cs>>>(qc, qm, sc, sm, sb, nb, stride, nullptr, nullptr, samples, st * TR);
        r2_theta_kernel<<<(unsigned) nb, 256, 0, cs>>>(samples, st * TR, sb, stride, theta);
        r2_scan_kernel<false><<<dim3((unsigned) kt, qt), 256, 0, cs>>>(qc, qm, kc, km, sb, nb, stride, theta, mask, nullptr, kt * TR / 8);
        r2_select_kernel<<<(unsigned) nb, 256, 0, cs>>>(pooled, q, sb, mask, kt * TR / 8, theta, cap, ids + t0 * cap, redo);
        r2_redo_kernel<<<(unsigned) nb, 256, 0, cs>>>(pooled, q, sb, cap, ids + t0 * cap, redo, redone);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_prompt_select_rdna2: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_prompt_select_rdna2(const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq, int64_t active,
                             int64_t cap, const QsaShapes& s, int32_t* ids, void* scratch, uint64_t scratch_bytes, void* stream) {
    // How many queries earlier calls had to redo, copied back without waiting: past 1 in 32 the usual path is faster.
    struct Watch { int32_t* on_card = nullptr; volatile int32_t* seen = nullptr; int64_t asked = 0; bool off = false; };
    static Watch watch[64];
    int dev = 0;
    if (!this_card_is_rdna2(dev)) return false;
    Watch& w = watch[dev];
    if (w.off) return false;
    const cudaStream_t cs = (cudaStream_t) stream;
    if (w.on_card == nullptr) {
        void* host = nullptr;
        if (cudaMalloc((void**) &w.on_card, 256) != cudaSuccess || cudaHostAlloc(&host, 64, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            w.off = true;
            return false;
        }
        w.seen = static_cast<int32_t*>(host);
        *w.seen = 0;
        cudaMemsetAsync(w.on_card, 0, 256, cs);
    }
    if (*w.seen > 256 && (int64_t) *w.seen * 32 > w.asked) {
        std::fprintf(stderr, "strata pselect: %d of %lld queries redone on device %d: the usual selection from here on\n",
                     (int) *w.seen, (long long) w.asked, dev);
        w.off = true;
        return false;
    }
    if (!qsa_prompt_select_rdna2_any_arch(pooled, q_idx, steps, nq, active, cap, s, ids, scratch, scratch_bytes, stream, w.on_card))
        return false;
    w.asked += nq;
    cudaMemcpyAsync((void*) w.seen, w.on_card, 4, cudaMemcpyDeviceToHost, cs);
    static const bool told = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    if (told && w.asked / (1 << 18) != (w.asked - nq) / (1 << 18))
        std::fprintf(stderr, "strata pselect: device %d: about %d of %lld queries redone over all blocks\n", dev, (int) *w.seen, (long long) w.asked);
    return true;
}

#else
bool qsa_prompt_select_rdna2(const float*, const float*, const int32_t*, int64_t, int64_t, int64_t, const QsaShapes&, int32_t*,
                             void*, uint64_t, void*) { return false; }
bool qsa_prompt_select_rdna2_any_arch(const float*, const float*, const int32_t*, int64_t, int64_t, int64_t, const QsaShapes&,
                                      int32_t*, void*, uint64_t, void*, int32_t*) { return false; }
#endif

}  // namespace strata::kernels
