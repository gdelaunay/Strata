// src/kernels/cuda/qsa_prompt_attn_simt.cu - see include/strata/kernels/qsa_prompt_attn_simt.hpp.
//
// Every value is computed by the operation qsa_decode_attn_batch uses, on the same operands, in the same order (qsa_pattn.cu lists them:
// each lane's 8-dimension products, warp_sum's tree over the 32 lanes, the 64-cell softmax, the ascending fold of the values, the merge
// of the chunks in order).  What changes is where operands live:
//   - a block is one warp: 32 lanes x 8 dimensions x 8 query heads, no barrier, 64 products a lane and cell;
//   - scores_kernel, a block per (query, KV head, SPAN chunks): the query heads stay in registers; a cell's codes go from VRAM to
//     registers (a warp reads the 256-byte row in one access), LOOK cells ahead;
//   - values_kernel, a block per (query, KV head): the chunk's sums and the merged ones in registers, the weights eight heads a load.
// Between the two, per (query, KV head, chunk): the weights [64 cells][8 heads], then m[8] and l[8].
#include "strata/kernels/qsa_prompt_attn_simt.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>

#if !defined(__HIPCC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::kernels {

bool simt_attn_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SIMT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
namespace { std::atomic<uint64_t> g_launches{0}; }
uint64_t simt_attn_launches() { return g_launches.load(std::memory_order_relaxed); }

namespace {

constexpr int HD = 256, CHUNK = 64;
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;
constexpr bool kBuilt = G == 8 && strata::core::kCompiledGeometry.head_dim == HD && KV_Q8_GROUP == 64;
constexpr int NSC = HD / KV_Q8_GROUP;            // scales a row (4)
constexpr int BLK = CHUNK * 8 + 2 * 8;           // floats per (query, KV head, chunk): weights, m, l
constexpr int MAX_CHUNKS = 33;                   // 2,051 selected cells
constexpr int SPAN = 5;                          // chunks a scores block walks

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// pool rows of the chunk's 64 cells, two a lane; -1: masked or past the selection
__device__ __forceinline__ void rows_of(const QsaAttnPools& p, const int32_t* __restrict__ ids, int c0, int n, int n_kv_heads, int kvh,
                                        int page_size, int lane, int32_t* row) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int t = lane + 32 * j;
        int32_t r = -1;
        if (c0 + t < n) {
            const int cell = __ldg(ids + c0 + t), page = __ldg(p.page_table + cell / page_size);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + cell % page_size;
        }
        row[t] = r;
    }
}

// LOOK cells' eight codes of this lane and their scale (an absent cell reads row 0; its weight is 0)
template <int LOOK> struct Group { uint2 code[LOOK]; uint16_t scale[LOOK]; };
template <int LOOK>
__device__ __forceinline__ void load_group(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales, const int32_t* row,
                                           int c, int lane, Group<LOOK>& g) {
#pragma unroll
    for (int i = 0; i < LOOK; ++i) {
        const size_t r = (size_t) max(row[c + i], 0);
        g.code[i] = __ldg(reinterpret_cast<const uint2*>(codes + r * HD) + lane);
        g.scale[i] = __ldg(scales + r * NSC + (lane >> 3));
    }
}
// code * scale: 8 bits by 11, exact in FP32.  A code's byte (biased by 128) put in the mantissa of 32768 is 32768 + code + 128; one FFMA
// by the scale takes the 32896 back out (32896 * scale is exact too), so no conversion unit is used.  I2F: the plain conversion, the same value.
template <bool I2F>
__device__ __forceinline__ void values_of(uint2 code, uint16_t scale, float (&v)[8]) {
    const float sc = __half2float(__ushort_as_half(scale));
    if constexpr (!I2F) {
        const float off = -32896.0f * sc;
        const uint32_t x = code.x ^ 0x80808080u, y = code.y ^ 0x80808080u;
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = fmaf(__uint_as_float(__byte_perm(e < 4 ? x : y, 0x47000000u, 0x7404u | ((uint32_t) (e & 3) << 4))), sc, off);
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = (float) (int8_t) ((e < 4 ? code.x : code.y) >> (8 * (e & 3))) * sc;
    }
}
__device__ __forceinline__ float dot8(const float (&k)[8], const float4& a, const float4& b) {
    return k[0] * a.x + k[1] * a.y + k[2] * a.z + k[3] * a.w + k[4] * b.x + k[5] * b.y + k[6] * b.z + k[7] * b.w;
}

// Two cells at a time through one reduce-scatter (qsa_pattn.cu, score_chunk_x): slot i of lane L holds head i ^ ((L >> 1) & 7) and the
// lanes with bit 4 set take the pair swapped, so at offsets 16, 8, 4, 2, 1 every lane keeps and sends the same slots, and each sum is
// warp_sum's tree.  Lane L (even) ends with head (L >> 1) & 7 of its own first cell.
template <int LOOK, bool I2F>
__global__ void __launch_bounds__(32) scores_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                                                    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale,
                                                    float* __restrict__ out, int n_chunks, int cap) {
    const int kvh = blockIdx.y, qi = blockIdx.z, lane = threadIdx.x;
    const int first = blockIdx.x * SPAN, last = min(first + SPAN, n_chunks);
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    ids += (size_t) qi * cap;
    q += ((size_t) qi * n_kv_heads + kvh) * G * HD;
    float* blk = out + (((size_t) qi * n_kv_heads + kvh) * n_chunks + first) * BLK;
    __shared__ int32_t row[2][CHUNK];
    __shared__ float sp[G][CHUNK];
    float4 qa[G], qb[G];
    if (first * CHUNK < n) {
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const float4* h = reinterpret_cast<const float4*>(q + (size_t) (i ^ ((lane >> 1) & 7)) * HD + lane * 8);
            qa[i] = __ldg(h);
            qb[i] = __ldg(h + 1);
        }
        rows_of(p, ids, first * CHUNK, n, n_kv_heads, kvh, page_size, lane, row[0]);
    }
    const bool swap = (lane & 16) != 0;
    const int head = (lane >> 1) & 7;
    Group<LOOK> next;
    __syncwarp();
    if (first * CHUNK < n) load_group(p.k_q, p.k_scale, row[0], 0, lane, next);
    for (int c = first, b = 0; c < last; ++c, b ^= 1, blk += BLK) {
        if (c * CHUNK >= n) {   // past the selection: the merge skips it
            if (lane < G) { blk[CHUNK * G + lane] = -FLT_MAX; blk[CHUNK * G + G + lane] = 0.0f; }
            continue;
        }
        const bool more = c + 1 < last && (c + 1) * CHUNK < n;
        if (more) rows_of(p, ids, (c + 1) * CHUNK, n, n_kv_heads, kvh, page_size, lane, row[b ^ 1]);
        __syncwarp();
#pragma unroll 1
        for (int g = 0; g < CHUNK; g += LOOK) {
            const Group<LOOK> cur = next;
            if (g + LOOK < CHUNK) load_group(p.k_q, p.k_scale, row[b], g + LOOK, lane, next);
            else if (more) load_group(p.k_q, p.k_scale, row[b ^ 1], 0, lane, next);
#pragma unroll
            for (int i = 0; i < LOOK; i += 2) {
                float k8[8], p2[G], r[G];
                const uint2 x0 = cur.code[i], x1 = cur.code[i + 1];
                const uint16_t s0 = cur.scale[i], s1 = cur.scale[i + 1];
                values_of<I2F>(swap ? x0 : x1, swap ? s0 : s1, k8);
#pragma unroll
                for (int h = 0; h < G; ++h) p2[h] = dot8(k8, qa[h], qb[h]);
                values_of<I2F>(swap ? x1 : x0, swap ? s1 : s0, k8);
#pragma unroll
                for (int h = 0; h < G; ++h) r[h] = dot8(k8, qa[h], qb[h]) + __shfl_xor_sync(0xffffffffu, p2[h], 16);
                float r4[4], r2[2];
#pragma unroll
                for (int h = 0; h < 4; ++h) r4[h] = r[h] + __shfl_xor_sync(0xffffffffu, r[h + 4], 8);
#pragma unroll
                for (int h = 0; h < 2; ++h) r2[h] = r4[h] + __shfl_xor_sync(0xffffffffu, r4[h + 2], 4);
                const float x = r2[0] + __shfl_xor_sync(0xffffffffu, r2[1], 2);
                const float score = x + __shfl_xor_sync(0xffffffffu, x, 1);
                if ((lane & 1) == 0) sp[head][g + i + (swap ? 1 : 0)] = score * scale;
            }
        }
        __syncwarp();
        // the chunk's softmax: lane l holds cells l and l + 32 of every head
        const bool in0 = row[b][lane] >= 0, in1 = row[b][lane + 32] >= 0;
        float e0[G], e1[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float x0 = in0 ? sp[h][lane] : -FLT_MAX, x1 = in1 ? sp[h][lane + 32] : -FLT_MAX;
            const float m = warp_max(fmaxf(x0, x1));
            e0[h] = in0 ? __expf(x0 - m) : 0.0f;
            e1[h] = in1 ? __expf(x1 - m) : 0.0f;
            const float l = warp_sum(e0[h] + e1[h]);
            if (lane == h) { blk[CHUNK * G + h] = m; blk[CHUNK * G + G + h] = l; }
        }
        float4* w = reinterpret_cast<float4*>(blk) + 2 * lane;
        w[0] = make_float4(e0[0], e0[1], e0[2], e0[3]);
        w[1] = make_float4(e0[4], e0[5], e0[6], e0[7]);
        w[64] = make_float4(e1[0], e1[1], e1[2], e1[3]);
        w[65] = make_float4(e1[4], e1[5], e1[6], e1[7]);
        __syncwarp();
    }
}

template <int LOOK, bool I2F>
__global__ void __launch_bounds__(32) values_kernel(QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                    int n_kv_heads, int page_size, const float* __restrict__ in, int n_chunks, int cap,
                                                    float* __restrict__ attn) {
    const int kvh = blockIdx.x, qi = blockIdx.y, lane = threadIdx.x;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int n_act = min(n_chunks, (n + CHUNK - 1) / CHUNK);
    ids += (size_t) qi * cap;
    const float* blk = in + ((size_t) qi * n_kv_heads + kvh) * n_chunks * BLK;
    __shared__ __align__(16) float sw[CHUNK][G];
    __shared__ int32_t row[2][CHUNK];
    __shared__ float sm[MAX_CHUNKS][G], sl[MAX_CHUNKS][G], L[G];
    // the merge's factors: M = max of the chunks' m, w = exp(m - M), L = the sum of l * w.  sm becomes w, or -1 for a
    // chunk without a live cell (m == -FLT_MAX), which the merge skips
    for (int i = lane; i < n_act * G; i += 32) {
        const int c = i / G, h = i % G;
        sm[c][h] = __ldg(blk + (size_t) c * BLK + CHUNK * G + h);
        sl[c][h] = __ldg(blk + (size_t) c * BLK + CHUNK * G + G + h);
    }
    __syncwarp();
    if (lane < G) {
        float M = -FLT_MAX, sum = 0.0f;
        for (int c = 0; c < n_act; ++c) M = fmaxf(M, sm[c][lane]);
        for (int c = 0; c < n_act; ++c) {
            const float m = sm[c][lane], w = __expf(m - M);
            if (m != -FLT_MAX) sum = fmaf(sl[c][lane], w, sum);
            sm[c][lane] = m != -FLT_MAX ? w : -1.0f;
        }
        L[lane] = sum;
    }
    float acc[8][G];
#pragma unroll
    for (int d = 0; d < 8; ++d)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[d][h] = 0.0f;
    float4 wn[4];
    Group<LOOK> next;
    const auto load_weights = [&](int c) {
        const float4* w = reinterpret_cast<const float4*>(blk + (size_t) c * BLK) + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) wn[j] = __ldg(w + 32 * j);
    };
    if (n_act > 0) {
        rows_of(p, ids, 0, n, n_kv_heads, kvh, page_size, lane, row[0]);
        load_weights(0);
        __syncwarp();
        load_group(p.v_q, p.v_scale, row[0], 0, lane, next);
    }
    for (int c = 0, b = 0; c < n_act; ++c, b ^= 1) {
        const bool more = c + 1 < n_act;
        __syncwarp();   // the previous chunk's weights are read
#pragma unroll
        for (int j = 0; j < 4; ++j) reinterpret_cast<float4*>(sw)[lane + 32 * j] = wn[j];
        if (more) {
            rows_of(p, ids, (c + 1) * CHUNK, n, n_kv_heads, kvh, page_size, lane, row[b ^ 1]);
            load_weights(c + 1);
        }
        __syncwarp();
        float a[8][G];
#pragma unroll
        for (int d = 0; d < 8; ++d)
#pragma unroll
            for (int h = 0; h < G; ++h) a[d][h] = 0.0f;
#pragma unroll 1
        for (int g = 0; g < CHUNK; g += LOOK) {
            const Group<LOOK> cur = next;
            if (g + LOOK < CHUNK) load_group(p.v_q, p.v_scale, row[b], g + LOOK, lane, next);
            else if (more) load_group(p.v_q, p.v_scale, row[b ^ 1], 0, lane, next);
#pragma unroll
            for (int i = 0; i < LOOK; ++i) {   // an absent cell's weights are 0: its products leave the sums as they are
                float v[8];
                values_of<I2F>(cur.code[i], cur.scale[i], v);
                const float4 w0 = reinterpret_cast<const float4*>(sw[g + i])[0], w1 = reinterpret_cast<const float4*>(sw[g + i])[1];
                const float w[G] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int d = 0; d < 8; ++d)
#pragma unroll
                    for (int h = 0; h < G; ++h) a[d][h] = fmaf(w[h], v[d], a[d][h]);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float w = sm[c][h];
            if (w >= 0.0f)
#pragma unroll
                for (int d = 0; d < 8; ++d) acc[d][h] = fmaf(a[d][h], w, acc[d][h]);
        }
    }
    __syncwarp();
    float4* o = reinterpret_cast<float4*>(attn + ((size_t) qi * n_kv_heads + kvh) * G * HD) + 2 * lane;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = L[h];
        const bool on = l > 0.0f;
        o[h * (HD / 4)] = make_float4(on ? acc[0][h] / l : 0.0f, on ? acc[1][h] / l : 0.0f, on ? acc[2][h] / l : 0.0f, on ? acc[3][h] / l : 0.0f);
        o[h * (HD / 4) + 1] = make_float4(on ? acc[4][h] / l : 0.0f, on ? acc[5][h] / l : 0.0f, on ? acc[6][h] / l : 0.0f, on ? acc[7][h] / l : 0.0f);
    }
}

template <int LOOK, bool I2F>
void launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, int n_chunks,
            float* scratch, float* attn, unsigned n_q, cudaStream_t st, SimtAttnPhase phase) {
    if (phase != SimtAttnPhase::kValues)
        scores_kernel<LOOK, I2F><<<dim3((unsigned) ((n_chunks + SPAN - 1) / SPAN), (unsigned) s.n_head_kv, n_q), 32, 0, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, 1.0f / sqrtf((float) HD), scratch, n_chunks, (int) cap);
    if (phase != SimtAttnPhase::kScores)
        values_kernel<LOOK, I2F><<<dim3((unsigned) s.n_head_kv, n_q), 32, 0, st>>>(pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                                                  scratch, n_chunks, (int) cap, attn);
}
int g_variant = -1;

}  // namespace

void simt_attn_set_variant(int v) { g_variant = v; }

bool qsa_prompt_attn_simt(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                          const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q, void* stream,
                          SimtAttnPhase phase) {
    if (n_q <= 0) return true;
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    if (!kBuilt || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || n_chunks > MAX_CHUNKS || !scratch || !ids || !steps ||
        !pools.page_table || qsa_pools_fp8(pools) || !pools.k_q || !pools.v_q || pools.k_q4 || pools.v_q4 || !pools.k_scale || !pools.v_scale)
        return false;
    // the scratch holds one batch of queries' blocks
    const int64_t room = (int64_t) (scratch_floats / ((uint64_t) s.n_head_kv * n_chunks * BLK));
    if (room < 1) return false;
    const int64_t batches = (n_q + room - 1) / room, batch = (n_q + batches - 1) / batches;
    const cudaStream_t st = (cudaStream_t) stream;
    static const int env = [] { const char* v = std::getenv("STRATA_SIMT_ATTN_VARIANT"); return v != nullptr ? std::atoi(v) : 0; }();
    const int variant = g_variant >= 0 ? g_variant : env;
    const auto run = variant == 1 ? launch<4, true> : variant == 2 ? launch<8, false> : launch<4, false>;
    if (g_launches.fetch_add(1, std::memory_order_relaxed) == 0)
        std::fprintf(stderr, "strata prefill: QSA attention on the FP32 kernels without tensor cores (STRATA_SIMT_ATTN=1, variant %d)\n", variant);
    for (int64_t t0 = 0; t0 < n_q; t0 += batch)
        run(q + t0 * s.n_head * HD, pools, ids + t0 * cap, steps + t0 * kStepCount, cap, s, n_chunks, scratch, attn + t0 * s.n_head * HD,
            (unsigned) (n_q - t0 < batch ? n_q - t0 : batch), st, phase);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_simt: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace strata::kernels

#else   // AMD: the usual attention runs
namespace strata::kernels {
bool simt_attn_on() { return false; }
uint64_t simt_attn_launches() { return 0; }
void simt_attn_set_variant(int) {}
bool qsa_prompt_attn_simt(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, uint64_t, float*,
                          int64_t, void*, SimtAttnPhase) { return false; }
}  // namespace strata::kernels
#endif
