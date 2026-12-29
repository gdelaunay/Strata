// src/kernels/cuda/qsa_pattn_rdna2.cu - STRATA_PATTN_RDNA2=1: the prompt path's QSA attention for wave32 RDNA2 cards,
// bit for bit what qsa_decode_attn_batch gives (attn_chunk_kernel_pre75 + the merge) with int8 K/V.
//
// gfx103x has no matrix cores, so the prompt reads every QSA layer through the decode kernels, 32 queries a call: a
// 256-thread block per (64 cells, KV head, query) writes 8 KB of partial sums and a second kernel merges them.  There
// the shared-memory pipe bounds both loops (the query rows, then every cell's weights broadcast to 256 threads), and
// each query moves 2 x n_chunks x 16 KB through the last-level cache.  Here:
//   - r2_score_kernel: one wave (32 threads) per (chunk, KV head, query).  The query heads stay in registers, a pair
//     of cells goes through one reduce-scatter without selects (qsa_pattn.cu's slot permutation, G = 8), and the
//     chunk's block holds the 64 x G weights cell-major, the 64 pool rows, m and l: 2.3 KB;
//   - r2_value_kernel: two waves per (KV head, query), four dimensions a thread, all chunks in order.  Rows and weights
//     are uniform over the block, so they are scalar loads and the fold is fma(scalar, vector): no shared memory in the loop.
// Every sum keeps the operands and the order of the kernels it replaces (warp_sum's tree over the lanes, the ascending
// cell fold, the merge's ascending chunk fold); qsa_pattn_rdna2_parity compares the bits.
#include "strata/kernels/qsa_pattn.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if (defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)) || (!defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60))
#define STRATA_PATTN_R2_BUILT 1   // the CUDA side only serves the parity test
#else
#define STRATA_PATTN_R2_BUILT 0
#endif

namespace strata::kernels {

int& qsa_dattn_variant() { static int v = -1; return v; }

int pattn_rdna2_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_PATTN_RDNA2");
        if (v == nullptr || std::atoi(v) == 0) return 0;
#if STRATA_PATTN_R2_BUILT
        std::fprintf(stderr, "strata pattn: STRATA_PATTN_RDNA2=1: the prompt's QSA attention on the RDNA2 score / value kernels\n");
        return 1;
#else
        std::fprintf(stderr, "strata pattn: STRATA_PATTN_RDNA2 is set, but this build has no RDNA2 kernels\n");
        return 0;
#endif
    }();
    return m;
}

#if STRATA_PATTN_R2_BUILT
namespace {

constexpr int HD = strata::core::kCompiledGeometry.head_dim;
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;
constexpr int CHUNK = 64;
constexpr int NSC = HD / KV_Q8_GROUP;   // scales a row
constexpr int kRows = G * CHUNK, kM = kRows + CHUNK, kL = kM + G, BLK = kL + G;   // a chunk's block, in floats
constexpr int NCM = 33;                 // chunks the value kernel takes (cap <= 2112)

template <int M> __device__ __forceinline__ float xshfl(float v) {   // the value of lane ^ M
#if defined(__HIPCC__)
    const int x = __float_as_int(v);
    if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
    else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, true));   // row_xmask:M; bound_ctrl lets it fold into the add
#else
    return __shfl_xor_sync(0xffffffffu, v, M);
#endif
}
__device__ __forceinline__ int lane_value(int v, int lane) {   // lane `lane`'s value, uniform
#if defined(__HIPCC__)
    return (int) __builtin_amdgcn_readlane(v, lane);
#else
    return __shfl_sync(0xffffffffu, v, lane);
#endif
}
__device__ __forceinline__ float wave_sum(float v) {
    v += xshfl<16>(v); v += xshfl<8>(v); v += xshfl<4>(v); v += xshfl<2>(v); v += xshfl<1>(v);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, xshfl<16>(v)); v = fmaxf(v, xshfl<8>(v)); v = fmaxf(v, xshfl<4>(v)); v = fmaxf(v, xshfl<2>(v));
    v = fmaxf(v, xshfl<1>(v));
    return v;
}
__device__ __forceinline__ float half_at(const uint16_t* p) { return __half2float(__ushort_as_half(*p)); }

struct Codes8 { uint2 c; float s; };
__device__ __forceinline__ Codes8 load_codes8(const int8_t* codes, const uint16_t* scales, int row, int lane) {
    const size_t r = (size_t) (row >= 0 ? row : 0);   // an absent cell reads row 0; its score is not used
    return {*reinterpret_cast<const uint2*>(codes + r * HD + lane * 8), half_at(scales + r * NSC + (lane >> 3))};
}
__device__ __forceinline__ void dequant8(const Codes8& k, float (&o)[8]) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        o[e] = (float) (int8_t) (k.c.x >> (8 * e)) * k.s;
        o[e + 4] = (float) (int8_t) (k.c.y >> (8 * e)) * k.s;
    }
}
// attn_chunk_kernel_pre75's expression
__device__ __forceinline__ float dot8(const float (&k)[8], const float4& a, const float4& b) {
    return k[0] * a.x + k[1] * a.y + k[2] * a.z + k[3] * a.w + k[4] * b.x + k[5] * b.y + k[6] * b.z + k[7] * b.w;
}

// The scores of one chunk, by one wave: weights go to sh [cell][head], pool rows (-1: absent) to row (this lane's cells lane and
// lane + 32); lane h < G returns head h's m and l.
// Lane L keeps query head i ^ ((L >> 1) & 7) in slot i, and adds cell c (lanes 0-15) or c + 32 (lanes 16-31) to what the
// lane across sends for it: at every offset 16, 8, 4, 2, 1 a slot adds its partner's partial of the same head and cell,
// warp_sum's operands level by level.
__device__ __forceinline__ void r2_scores(const float* q, const QsaAttnPools& p, const int32_t* ids, int n_here, int kvh, int n_kv_heads,
                                          int page_size, float scale, float* sh, int (&row)[2], float& m_out, float& l_out) {
    const int lane = threadIdx.x;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int t = lane + 32 * j;
        row[j] = -1;
        if (t < n_here) {
            const int cell = ids[t];
            const int page = p.page_table[cell / page_size];
            if (page >= 0) row[j] = (page * n_kv_heads + kvh) * page_size + cell % page_size;
        }
    }
    const int head0 = (lane >> 1) & 7;
    const bool hi = (lane & 16) != 0;
    float4 qa[G], qb[G];
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const float4* q4 = reinterpret_cast<const float4*>(q + (size_t) (i ^ head0) * HD + lane * 8);
        qa[i] = q4[0];
        qb[i] = q4[1];
    }
    constexpr int NP = 4;   // pairs of cells with their K in flight
    for (int c = 0; c < 32 && c < n_here; c += NP) {
        Codes8 ka[NP], kb[NP];
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            ka[j] = load_codes8(p.k_q, p.k_scale, lane_value(row[0], c + j), lane);
            kb[j] = load_codes8(p.k_q, p.k_scale, lane_value(row[1], c + j), lane);
        }
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            const Codes8 mine{make_uint2(hi ? kb[j].c.x : ka[j].c.x, hi ? kb[j].c.y : ka[j].c.y), hi ? kb[j].s : ka[j].s};
            const Codes8 other{make_uint2(hi ? ka[j].c.x : kb[j].c.x, hi ? ka[j].c.y : kb[j].c.y), hi ? ka[j].s : kb[j].s};
            float k8[8], r[8], o[8];
            dequant8(other, k8);
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = dot8(k8, qa[i], qb[i]);
            dequant8(mine, k8);
#pragma unroll
            for (int i = 0; i < 8; ++i) r[i] = dot8(k8, qa[i], qb[i]) + xshfl<16>(o[i]);
#pragma unroll
            for (int i = 0; i < 4; ++i) r[i] = r[i] + xshfl<8>(r[i + 4]);
#pragma unroll
            for (int i = 0; i < 2; ++i) r[i] = r[i] + xshfl<4>(r[i + 2]);
            const float x = r[0] + xshfl<2>(r[1]);
            const float s = x + xshfl<1>(x);
            if ((lane & 1) == 0) sh[head0 * CHUNK + c + j + (hi ? 32 : 0)] = s * scale;
        }
    }
    __syncthreads();
    float a[G], b[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        a[h] = row[0] >= 0 ? sh[h * CHUNK + lane] : -FLT_MAX;
        b[h] = row[1] >= 0 ? sh[h * CHUNK + lane + 32] : -FLT_MAX;
    }
    __syncthreads();
    m_out = l_out = 0.0f;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float m = wave_max(fmaxf(a[h], b[h]));
        const float ea = row[0] >= 0 ? __expf(a[h] - m) : 0.0f;
        const float eb = row[1] >= 0 ? __expf(b[h] - m) : 0.0f;
        sh[lane * G + h] = ea;
        sh[(lane + 32) * G + h] = eb;
        const float l = wave_sum(ea + eb);
        if (lane == h) { m_out = m; l_out = l; }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(32) r2_score_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                      const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
                                                      int n_kv_heads, int page_size, float scale,
                                                      float* __restrict__ blocks, int n_chunks, int cap) {
    const int chunk = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z, lane = threadIdx.x;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, step[(size_t) z * kStepCount + kStepWidth] - c0);
    if (n_here <= 0) return;   // the value kernel stops at the width
    __shared__ __align__(16) float sh[CHUNK * G];   // scores [head][cell], then weights [cell][head]
    float* const blk = blocks + (((size_t) z * n_kv_heads + kvh) * n_chunks + chunk) * BLK;
    int row[2];
    float m_out, l_out;
    r2_scores(q + ((size_t) z * n_kv_heads + kvh) * G * HD, p, ids + (size_t) z * cap + c0, n_here, kvh, n_kv_heads, page_size, scale, sh, row,
              m_out, l_out);
#pragma unroll
    for (int j = 0; j < 2; ++j) reinterpret_cast<int32_t*>(blk + kRows)[lane + 32 * j] = row[j];
    if (lane < G) { blk[kM + lane] = m_out; blk[kL + lane] = l_out; }
#pragma unroll
    for (int j = 0; j < G * CHUNK / 128; ++j)
        reinterpret_cast<float4*>(blk)[lane + 32 * j] = reinterpret_cast<const float4*>(sh)[lane + 32 * j];
}

// STRATA_DATTN_RDNA2: a whole chunk of the decode's attention in one wave, eight dimensions a thread: the scores above, then the
// cells' values folded in ascending order into the chunk's partial sums.  The same partials as attn_chunk_kernel_pre75, where 256
// threads read the values a byte at a time, four cells in flight.
__global__ void __launch_bounds__(32) r2_chunk_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
                                                      float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                                                      int n_chunks, int cap, long long stride) {
    const int chunk = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z, lane = threadIdx.x;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, step[(size_t) z * kStepCount + kStepWidth] - c0);
    if (n_here <= 0) return;   // attn_merge_v2_kernel stops at the width
    __shared__ __align__(16) float sh[CHUNK * G];
    const size_t slot = (size_t) kvh * n_chunks + chunk, at = (size_t) z * (size_t) stride;
    int row[2];
    float m_out, l_out;
    r2_scores(q + ((size_t) z * n_kv_heads + kvh) * G * HD, p, ids + (size_t) z * cap + c0, n_here, kvh, n_kv_heads, page_size, scale, sh, row,
              m_out, l_out);
    if (lane < G) { part_m[at + slot * G + lane] = m_out; part_l[at + slot * G + lane] = l_out; }
    float acc[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[h][d] = 0.0f;
    constexpr int NV = 8;   // cells with their V in flight
    for (int c = 0; c < n_here; c += NV) {
        Codes8 k[NV];
        int r[NV];
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            r[j] = lane_value(c < 32 ? row[0] : row[1], (c + j) & 31);
            k[j] = load_codes8(p.v_q, p.v_scale, r[j], lane);
        }
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            if (r[j] < 0) continue;   // past the width, or absent
            float v[8];
            dequant8(k[j], v);
            const float4* const w4 = reinterpret_cast<const float4*>(sh) + (c + j) * (G / 4);
            const float4 wa = w4[0], wb = w4[1];
            const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
            for (int h = 0; h < G; ++h)
#pragma unroll
                for (int d = 0; d < 8; ++d) acc[h][d] = fmaf(w[h], v[d], acc[h][d]);
        }
    }
    float4* const out = reinterpret_cast<float4*>(part_acc + at + slot * G * HD);
#pragma unroll
    for (int h = 0; h < G; ++h) {
        out[h * (HD / 4) + 2 * lane] = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
        out[h * (HD / 4) + 2 * lane + 1] = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
    }
}

__global__ void __launch_bounds__(HD / 4) r2_value_kernel(QsaAttnPools p, const int32_t* __restrict__ steps,
                                                          const float* __restrict__ blocks, int n_kv_heads, int n_chunks,
                                                          float* __restrict__ attn) {
    constexpr int NT = HD / 4;
    const int kvh = blockIdx.x, z = blockIdx.y, t = threadIdx.x, d0 = 4 * t;
    const float* const blk0 = blocks + ((size_t) z * n_kv_heads + kvh) * n_chunks * BLK;
    __shared__ float sm[NCM][G], sw[NCM][G], sl[NCM][G], sL[G];
    const int width = steps[(size_t) z * kStepCount + kStepWidth];
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    for (int i = t; i < n_act * G; i += NT) {
        const float* const b = blk0 + (size_t) (i / G) * BLK;
        sm[i / G][i % G] = b[kM + i % G];
        sl[i / G][i % G] = b[kL + i % G];
    }
    __syncthreads();
    if (t < G) {   // the merge kernel's M, w and L of head t
        float M = -FLT_MAX, L = 0.0f;
        for (int c = 0; c < n_act; ++c) M = fmaxf(M, sm[c][t]);
        for (int c = 0; c < n_act; ++c) {
            const float m = sm[c][t];
            if (m == -FLT_MAX) continue;
            const float w = __expf(m - M);
            sw[c][t] = w;
            L = fmaf(sl[c][t], w, L);
        }
        sL[t] = L;
    }
    __syncthreads();
    float acc[4][G];
#pragma unroll
    for (int d = 0; d < 4; ++d)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[d][h] = 0.0f;
    for (int c = 0; c < n_act; ++c) {
        const float* const blk = blk0 + (size_t) c * BLK;
        if (blk[kM] == -FLT_MAX) continue;   // no cell present: the same for every head
        const int32_t* const rows = reinterpret_cast<const int32_t*>(blk + kRows);
        const int n_here = min(CHUNK, width - c * CHUNK);
        float a[4][G];
#pragma unroll
        for (int d = 0; d < 4; ++d)
#pragma unroll
            for (int h = 0; h < G; ++h) a[d][h] = 0.0f;
        const auto load = [&](int row, uint32_t& codes, float& sc) {
            codes = *reinterpret_cast<const uint32_t*>(p.v_q + (size_t) row * HD + d0);
            sc = half_at(p.v_scale + (size_t) row * NSC + d0 / KV_Q8_GROUP);
        };
        const auto fold = [&](const float* w, uint32_t codes, float sc) {
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const float v = (float) (int8_t) (codes >> (8 * d)) * sc;
#pragma unroll
                for (int h = 0; h < G; ++h) a[d][h] = fmaf(w[h], v, a[d][h]);
            }
        };
        int cl = 0;
        for (; cl < n_here; cl += 4) {   // rows past the width are stored as -1
            const int r0 = rows[cl], r1 = rows[cl + 1], r2 = rows[cl + 2], r3 = rows[cl + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float* const w = blk + cl * G;
            uint32_t k0, k1, k2, k3;
            float s0, s1, s2, s3;
            load(r0, k0, s0); load(r1, k1, s1); load(r2, k2, s2); load(r3, k3, s3);
            fold(w, k0, s0); fold(w + G, k1, s1); fold(w + 2 * G, k2, s2); fold(w + 3 * G, k3, s3);
        }
        for (; cl < n_here; ++cl) {   // the last cells, or the rest of a chunk with an absent one
            const int r = rows[cl];
            if (r < 0) continue;
            uint32_t k0;
            float s0;
            load(r, k0, s0);
            fold(blk + cl * G, k0, s0);
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float w = sw[c][h];
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[d][h] = fmaf(a[d][h], w, acc[d][h]);
        }
    }
    float* const out = attn + ((size_t) z * n_kv_heads + kvh) * G * HD;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float L = sL[h];
        *reinterpret_cast<float4*>(out + (size_t) h * HD + d0) =
            make_float4(L > 0.0f ? acc[0][h] / L : 0.0f, L > 0.0f ? acc[1][h] / L : 0.0f,
                        L > 0.0f ? acc[2][h] / L : 0.0f, L > 0.0f ? acc[3][h] / L : 0.0f);
    }
}

struct Card { bool rdna2 = false; int cus = 0; };
const Card* current_card() {
    static Card cards[64];
    static bool known[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return nullptr; }
    if (!known[dev]) {
        Card c;
#if defined(__HIPCC__)
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return nullptr; }
        c.rdna2 = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0;
#else
        c.rdna2 = true;   // the experimental CUDA build: only where the switch asks for it, to test the prompt pass
#endif
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) (void) cudaGetLastError();
        c.cus = std::max(n, 1);
        cards[dev] = c;
        known[dev] = true;
    }
    return &cards[dev];
}

}  // namespace

bool qsa_pattn_rdna2_batch_any_arch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                    int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn,
                                    int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if constexpr (G != 8 || HD != 256) return false;
    const int64_t n_chunks = (cap + CHUNK - 1) / CHUNK;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || n_chunks > NCM || !scratch || !ids ||
        !steps || !pools.page_table || qsa_pools_fp8(pools) || !pools.k_q || !pools.v_q || pools.k_q4 || pools.v_q4 ||
        !pools.k_scale || !pools.v_scale)
        return false;
    const Card* card = current_card();
    if (card == nullptr) return false;
    // A batch of queries whose blocks fit the caller's scratch.  The value kernel runs 2 waves per KV head and query: a
    // whole number of waves a SIMD (2 SIMDs a compute unit) leaves none idle at the end of a batch.
    const int64_t fit = (int64_t) (scratch_floats / ((uint64_t) (s.n_head_kv * n_chunks) * BLK));
    if (fit < 1) return false;
    const int64_t unit = std::max<int64_t>(1, card->cus / s.n_head_kv);
    const int64_t batch = fit >= unit ? fit - fit % unit : fit;
    const cudaStream_t st = (cudaStream_t) stream;
    const float scale = 1.0f / sqrtf((float) HD);
    for (int64_t t0 = 0; t0 < n_q; t0 += batch) {
        const int64_t nb = std::min(batch, n_q - t0);
        const int32_t* sb = steps + t0 * kStepCount;
        r2_score_kernel<<<dim3((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) nb), 32, 0, st>>>(
            q + t0 * s.n_head * HD, pools, ids + t0 * cap, sb, (int) s.n_head_kv, (int) s.page_size, scale, scratch,
            (int) n_chunks, (int) cap);
        r2_value_kernel<<<dim3((unsigned) s.n_head_kv, (unsigned) nb), HD / 4, 0, st>>>(
            pools, sb, scratch, (int) s.n_head_kv, (int) n_chunks, attn + t0 * s.n_head * HD);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "strata pattn: RDNA2 launch failed (%s); the usual attention runs instead\n", cudaGetErrorString(e));
        }
        return false;
    }
    return true;
}

bool qsa_dattn_rdna2_chunks(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                            const QsaShapes& s, float* part_acc, float* part_m, float* part_l, int64_t stride, int64_t n_q, void* stream) {
    static const bool on = [] { const char* v = std::getenv("STRATA_DATTN_RDNA2"); return v != nullptr && std::atoi(v) != 0; }();
    const int variant = qsa_dattn_variant();
    if (!(variant < 0 ? on : variant == 2) || G != 8 || HD != 256 || qsa_pools_fp8(pools) || !pools.k_q || !pools.v_q || pools.k_q4 || pools.v_q4 || !pools.k_scale ||
        !pools.v_scale || n_q > 65535)
        return false;
    const Card* card = current_card();
    if (card == nullptr || !(card->rdna2 || variant == 2)) return false;
    const int64_t n_chunks = (cap + CHUNK - 1) / CHUNK;
    r2_chunk_kernel<<<dim3((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q), 32, 0, (cudaStream_t) stream>>>(
        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, 1.0f / sqrtf((float) HD), part_acc, part_m, part_l, (int) n_chunks,
        (int) cap, (long long) stride);
    static bool said = false;
    if (!said && variant < 0) { said = true; std::fprintf(stderr, "strata attn: STRATA_DATTN_RDNA2=1: decode and draft attention, one wave a chunk\n"); }
    return true;
}

bool qsa_pattn_rdna2_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                           const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                           void* stream) {
    const Card* card = current_card();
    return card != nullptr && card->rdna2 &&
           qsa_pattn_rdna2_batch_any_arch(q, pools, ids, steps, cap, s, scratch, scratch_floats, attn, n_q, stream);
}

#else
bool qsa_pattn_rdna2_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                           float*, uint64_t, float*, int64_t, void*) { return false; }
bool qsa_pattn_rdna2_batch_any_arch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t,
                                    const QsaShapes&, float*, uint64_t, float*, int64_t, void*) { return false; }
bool qsa_dattn_rdna2_chunks(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, float*,
                            float*, int64_t, int64_t, void*) { return false; }
#endif

}  // namespace strata::kernels
