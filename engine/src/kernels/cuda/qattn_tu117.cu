// src/kernels/cuda/qattn_tu117.cu - see include/strata/kernels/qattn_tu117.hpp.
//
// attn_chunk_q8_v3_kernel gives (query, KV head, 64 cells) a block of 256 threads that holds 2 blocks an SM: a card of 14 SMs takes a window's 66 blocks in
// three waves.  Its values are read a byte a thread, and the merge waits for memory at every chunk.  Here a block is four warps and five fit an SM, so one
// query's chunks are all in flight; the next cells are asked for before the current ones are summed.
//   scores: a warp takes two cells at a time, a lane 8 dimensions of the 8 query heads (in registers); one reduce-scatter gives 16 scores.
//   values: a warp takes a quarter of the 2048 sums (heads x dimensions), 16 a lane, and folds the 64 cells in order.
//   merge:  a warp takes half a head, four dimensions a lane, the chunks' factors once in shared memory.
#include "strata/kernels/qattn_tu117.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cfloat>
#include <cstdio>
#include <cstdlib>

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && !defined(STRATA_GPU_METAL)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

constexpr int HD = 256, G = 8, CHUNK = 64, WARPS = 4, THREADS = 32 * WARPS, MAX_CHUNKS = 512;
constexpr bool kBuilt = strata::core::kCompiledGeometry.n_head == G * strata::core::kCompiledGeometry.n_head_kv && strata::core::kCompiledGeometry.head_dim == HD &&
                        KV_Q8_GROUP == 64;

__device__ __forceinline__ uint32_t ld16(const void* p) { uint32_t v; asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint32_t ld32(const void* p) { uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint2 ld64(const void* p) { uint2 v; asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
__device__ __forceinline__ float4 ld128(const void* p) {
    float4 v; asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ float swap(float v, int o) { return __shfl_xor_sync(0xffffffffu, v, o); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, swap(v, o));
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, swap(v, o));
    return v;
}
// code * scale, 8 bits by 11: exact in FP32.  The code's byte plus 128 in the mantissa of 32768 is 32896 + code; one FFMA takes 32896 * scale back out.
struct Scale { float s, off; };
__device__ __forceinline__ Scale scale_of(uint32_t half) { const float s = __half2float(__ushort_as_half((unsigned short) half)); return {s, __fmul_rn(-32896.0f, s)}; }
__device__ __forceinline__ float value(uint32_t flipped, int byte, Scale s) { return __fmaf_rn(__uint_as_float(__byte_perm(flipped, 0x47000000u, 0x7404u | (uint32_t) byte << 4)), s.s, s.off); }
__device__ __forceinline__ float dot8(const float (&k)[8], const float4& a, const float4& b) {
    float s = __fmaf_rn(k[0], a.x, __fmul_rn(k[1], a.y));   // k0 * a.x + k1 * a.y + ... as nvcc contracts it
    s = __fmaf_rn(k[2], a.z, s); s = __fmaf_rn(k[3], a.w, s);
    s = __fmaf_rn(k[4], b.x, s); s = __fmaf_rn(k[5], b.y, s); s = __fmaf_rn(k[6], b.z, s); return __fmaf_rn(k[7], b.w, s);
}

struct Args {
    const float* q; const int8_t *k, *v; const uint16_t *ks, *vs; const int32_t *table, *ids, *steps; float *acc, *m, *l, *attn;
    int n_kv, page, n_chunks, cap; long long stride; float scale;
};

__global__ void __launch_bounds__(THREADS, 5) chunk_kernel(Args a) {
    const int chunk = blockIdx.x, kvh = blockIdx.y, qi = blockIdx.z, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    __shared__ __align__(16) float e[CHUNK][G];   // the weights, a cell's 8 heads side by side
    __shared__ float sp[G][CHUNK];
    __shared__ int row[CHUNK];                    // the cells' pool rows; -1: a page that is not there
    const int here = min(CHUNK, (int) ld32(a.steps + (size_t) qi * kStepCount + kStepWidth) - chunk * CHUNK);
    if (here <= 0) return;                        // the merge stops at the selection's width
    if (t < CHUNK) {
        int r = -1;
        if (t < here) {
            const int cell = (int) ld32(a.ids + (size_t) qi * a.cap + chunk * CHUNK + t), page = (int) ld32(a.table + cell / a.page);
            if (page >= 0) r = (page * a.n_kv + kvh) * a.page + cell % a.page;
        }
        row[t] = r;
    }
    const size_t slot = (size_t) (kvh * a.n_chunks + chunk) * G;
    {
        // Slot i of lane L holds head i ^ ((L >> 1) & 7), and the lanes with bit 4 set take the cell pair swapped: at 16, 8, 4, 2, 1 every lane keeps and
        // sends the same slots, and lane L (even) ends with that head of its own first cell.  Each sum is warp_sum's tree.
        float4 qa[G], qb[G];
        const float4* q = reinterpret_cast<const float4*>(a.q + ((size_t) qi * a.n_kv + kvh) * G * HD + lane * 8);
        const int head = (lane >> 1) & 7; const bool hi = (lane & 16) != 0;
#pragma unroll
        for (int i = 0; i < G; ++i) { const float4* h = q + (i ^ head) * (HD / 4); qa[i] = ld128(h); qb[i] = ld128(h + 1); }
        __syncthreads();
        uint2 code[2]; uint32_t sc[2];
        const auto fetch = [&](int c) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = c + j < here ? max(row[c + j], 0) : 0;   // a cell that is not there: any row, its score is not read
                code[j] = ld64(a.k + (long long) r * HD + lane * 8); sc[j] = ld16(a.ks + (long long) r * (HD / KV_Q8_GROUP) + (lane >> 3));
            }
        };
        int c = 2 * warp;
        if (c < here) fetch(c);
#pragma unroll 1
        for (; c < here; c += 2 * WARPS) {
            const uint2 mine = code[hi], other = code[!hi]; const uint32_t s_mine = sc[hi], s_other = sc[!hi];
            if (c + 2 * WARPS < here) fetch(c + 2 * WARPS);
            float k[8], p[G], r[G];
            const auto values = [&](uint2 x, uint32_t half) {
                const Scale s = scale_of(half); const uint32_t lo = x.x ^ 0x80808080u, up = x.y ^ 0x80808080u;
#pragma unroll
                for (int i = 0; i < 4; ++i) { k[i] = value(lo, i, s); k[4 + i] = value(up, i, s); }
            };
            values(other, s_other);
#pragma unroll
            for (int h = 0; h < G; ++h) p[h] = dot8(k, qa[h], qb[h]);
            values(mine, s_mine);
#pragma unroll
            for (int h = 0; h < G; ++h) r[h] = __fadd_rn(dot8(k, qa[h], qb[h]), swap(p[h], 16));
#pragma unroll
            for (int o = 8; o >= 2; o >>= 1)
#pragma unroll
                for (int h = 0; h < o / 2; ++h) r[h] = __fadd_rn(r[h], swap(r[h + o / 2], o));
            const float score = __fadd_rn(r[0], swap(r[0], 1));
            if ((lane & 1) == 0) sp[head][c + hi] = __fmul_rn(score, a.scale);
        }
    }
    // the values' first cells are asked for before the softmax
    constexpr int LOOK = 4;
    const int d0 = 64 * warp + 2 * lane;
    uint32_t code[LOOK], sc[LOOK];
    const auto fetch = [&](int c) {
#pragma unroll
        for (int j = 0; j < LOOK; ++j) {
            const long long r = c + j < here ? max(row[c + j], 0) : 0;   // a cell that is not there weighs 0
            code[j] = ld16(a.v + r * HD + d0); sc[j] = ld16(a.vs + r * (HD / KV_Q8_GROUP) + warp);
        }
    };
    fetch(0);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < G / WARPS; ++j) {
        const int h = warp + WARPS * j;
        const bool in0 = lane < here && row[lane] >= 0, in1 = lane + 32 < here && row[lane + 32] >= 0;
        const float x0 = in0 ? sp[h][lane] : -FLT_MAX, x1 = in1 ? sp[h][lane + 32] : -FLT_MAX, m = warp_max(fmaxf(x0, x1));
        const float e0 = in0 ? __expf(x0 - m) : 0.0f, e1 = in1 ? __expf(x1 - m) : 0.0f, l = warp_sum(__fadd_rn(e0, e1));
        e[lane][h] = e0; e[lane + 32][h] = e1;
        if (lane == 0) { const size_t at = (size_t) qi * a.stride + slot + h; a.m[at] = m; a.l[at] = l; }
    }
    __syncthreads();
    float2 acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = make_float2(0.0f, 0.0f);
#pragma unroll 1
    for (int c = 0; c < here; c += LOOK) {
        uint32_t x[LOOK], s[LOOK];
#pragma unroll
        for (int j = 0; j < LOOK; ++j) { x[j] = code[j] ^ 0x80808080u; s[j] = sc[j]; }
        if (c + LOOK < here) fetch(c + LOOK);
#pragma unroll
        for (int j = 0; j < LOOK; ++j) {
            const Scale k = scale_of(s[j]); const float v0 = value(x[j], 0, k), v1 = value(x[j], 1, k);
#pragma unroll
            for (int h = 0; h < G; h += 4) {
                const float4 f = *reinterpret_cast<const float4*>(&e[c + j][h]); const float w[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[h + i] = make_float2(__fmaf_rn(w[i], v0, acc[h + i].x), __fmaf_rn(w[i], v1, acc[h + i].y));
            }
        }
    }
    float* out = a.acc + (size_t) qi * a.stride + slot * HD + d0;
#pragma unroll
    for (int h = 0; h < G; ++h) *reinterpret_cast<float2*>(out + h * HD) = acc[h];
}

// attn_merge_kernel over the chunks the selection reaches: M = max m, w = exp(m - M), L += l * w, sum += partial * w, in the chunks' order
__global__ void __launch_bounds__(32) merge_kernel(Args a) {
    constexpr int LOOK = 8;
    const int h = blockIdx.x >> 1, kvh = h / G, qi = blockIdx.y, lane = threadIdx.x, d0 = 128 * (blockIdx.x & 1) + 4 * lane;
    __shared__ float2 wl[MAX_CHUNKS];   // w (-1: a chunk without a cell, skipped) and l
    const int n = ((int) ld32(a.steps + (size_t) qi * kStepCount + kStepWidth) + CHUNK - 1) / CHUNK, n_act = min(n, a.n_chunks);
    const size_t base = (size_t) qi * a.stride + (size_t) kvh * a.n_chunks * G + h % G, part = (size_t) qi * a.stride + ((size_t) kvh * a.n_chunks * G + h % G) * HD + d0;
    float4 next[LOOK], acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const auto fetch = [&](int c) {
#pragma unroll
        for (int j = 0; j < LOOK; ++j) if (c + j < n_act) next[j] = ld128(a.acc + part + (size_t) (c + j) * G * HD);
    };
    fetch(0);
    float M = -FLT_MAX, L = 0.0f;
    for (int c = lane; c < n_act; c += 32) {
        const float m = __uint_as_float(ld32(a.m + base + (size_t) c * G));
        wl[c] = make_float2(m, __uint_as_float(ld32(a.l + base + (size_t) c * G))); M = fmaxf(M, m);
    }
    M = warp_max(M);
    for (int c = lane; c < n_act; c += 32) { const float m = wl[c].x; wl[c].x = m == -FLT_MAX ? -1.0f : __expf(m - M); }
    __syncwarp();
#pragma unroll 1
    for (int c = 0; c < n_act; c += LOOK) {
        float4 cur[LOOK];
#pragma unroll
        for (int j = 0; j < LOOK; ++j) cur[j] = next[j];
        fetch(c + LOOK);
#pragma unroll
        for (int j = 0; j < LOOK; ++j)
            if (c + j < n_act) {
                const float2 f = wl[c + j];
                if (f.x >= 0.0f) {
                    L = __fmaf_rn(f.y, f.x, L);
                    acc.x = __fmaf_rn(cur[j].x, f.x, acc.x); acc.y = __fmaf_rn(cur[j].y, f.x, acc.y); acc.z = __fmaf_rn(cur[j].z, f.x, acc.z); acc.w = __fmaf_rn(cur[j].w, f.x, acc.w);
                }
            }
    }
    const bool on = L > 0.0f;
    *reinterpret_cast<float4*>(a.attn + ((size_t) qi * a.n_kv * G + h) * HD + d0) = make_float4(on ? acc.x / L : 0.0f, on ? acc.y / L : 0.0f, on ? acc.z / L : 0.0f, on ? acc.w / L : 0.0f);
}

}  // namespace

bool qattn_tu117_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_QATTN_TU117"); return v != nullptr && v[0] == '1' && v[1] == '\0'; }();
    return on;
}
bool qattn_tu117(const float* q, const QsaAttnPools& p, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn,
                 int64_t n_q, void* stream) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    if (!kBuilt || s.head_dim != HD || s.n_head != G * s.n_head_kv || cap <= 0 || chunks > MAX_CHUNKS || n_q <= 0 || n_q > 65535 || !scratch || !ids || !steps ||
        !p.page_table || qsa_pools_fp8(p) || !p.k_q || !p.v_q || !p.k_scale || !p.v_scale || p.k_q4 || p.v_q4) return false;
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float *m = scratch + (size_t) chunks * s.n_head * HD, *l = m + (size_t) chunks * s.n_head;   // the scratch as qsa_decode_attn_batch lays it out
    const Args a{q, p.k_q, p.v_q, p.k_scale, p.v_scale, p.page_table, ids, steps, scratch, m, l, attn, (int) s.n_head_kv, (int) s.page_size, (int) chunks, (int) cap, stride,
                 1.0f / sqrtf((float) HD)};
    const auto st = static_cast<cudaStream_t>(stream);
    chunk_kernel<<<dim3((unsigned) chunks, (unsigned) s.n_head_kv, (unsigned) n_q), THREADS, 0, st>>>(a);
    merge_kernel<<<dim3(2u * (unsigned) s.n_head, (unsigned) n_q), 32, 0, st>>>(a);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) { std::fprintf(stderr, "qattn_tu117: %s\n", cudaGetErrorString(e)); std::exit(1); }
    static const bool said = std::fprintf(stderr, "strata: STRATA_QATTN_TU117=1: the decode's QSA attention runs on the kernels for small Turing cards (same bits)\n") > 0;
    (void) said;
    return true;
}

}  // namespace strata::kernels
#else
namespace strata::kernels {
bool qattn_tu117_on() { return false; }
bool qattn_tu117(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, float*, int64_t, void*) { return false; }
}  // namespace strata::kernels
#endif
