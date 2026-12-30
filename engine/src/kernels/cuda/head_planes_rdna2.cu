// src/kernels/cuda/head_planes_rdna2.cu - see head_planes.hpp.
//
// 32 rows make a group, whose dwords are interleaved: dword w of row r at 128 w + 4 r, one cache line a load for a wave that
// holds one row a lane.  First the 8 block scales d (FP16, 4 dwords), then for each half block of 128 weights 14 dwords: the
// two top bits (8, the qh words of the GGUF block), bit 3 (4) and the eight int8 scales (2); last, for each half block, 12
// dwords: bits 2-1 (8) and bit 0 (4).  The same 1680 bytes a row, 912 of them for the first pass.
//
// A half block's 32 groups of 4 weights: h2[p] holds group (i, q, p) at bits 2 (q + 2 i) of each byte, b3[p >> 1] at bit
// q + 2 i + 4 (p & 1); the low planes are laid out the same way.
#include "strata/kernels/head_planes.hpp"

#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>

#include "rdna2_mmvq.cuh"
#include "rdna2_share.cuh"

namespace strata::kernels {

#if (defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)) || (!defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60))
namespace {

constexpr int GROUP = 32, BLOCKS = 8, HALVES = 2 * BLOCKS, LINE = 4 * GROUP;
constexpr int HIGH = 14 * LINE, LOW = 12 * LINE, HIGH0 = 4 * LINE, LOW0 = HIGH0 + HALVES * HIGH, GROUP_BYTES = LOW0 + HALVES * LOW;
static_assert(GROUP_BYTES == GROUP * BLOCKS * 210, "the group keeps its size");
constexpr int XCOL = 64 * XB;             // a column's q8_1 blocks
constexpr float SIGMAS = 7.0f;            // of the low bits' sum.  Only one of the K best rows can be missed: 1e-12 each
constexpr float LOW_VAR = 63.0f / 12.0f + 0.25f;   // their mean square around the first pass's codes, 8 top + 4 - 32: (0 .. 7) - 4
constexpr int BINS = 1024;                // 1/16 of a logit each

__device__ __forceinline__ Bytes at(const uint8_t* p) { return (Bytes) (uint64_t) p; }
__device__ __forceinline__ float ld_d(Bytes group, uint32_t lane4, int m) { return ldhalf(group + (size_t) (m >> 1) * LINE + 2 * (m & 1), lane4); }

// ---- the rearrangement, from a copy of the groups
__global__ void __launch_bounds__(GROUP) pack_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    const int r = threadIdx.x;
    const Bytes row = at(src) + (size_t) blockIdx.x * GROUP_BYTES;
    const uint32_t off = r * BLOCKS * 210;
    uint32_t* const out = reinterpret_cast<uint32_t*>(dst + (size_t) blockIdx.x * GROUP_BYTES) + r;
    const auto put = [&](int byte, uint32_t v) { out[byte / 4] = v; };
    for (int m = 0; m < BLOCKS; ++m) {
        const Bytes b = row + (size_t) m * 210;
        reinterpret_cast<uint16_t*>(out + (m >> 1) * GROUP)[m & 1] = ld<uint16_t>(b, off, 208);
        for (int h = 0; h < 2; ++h) {
            const int hi = HIGH0 + (2 * m + h) * HIGH, lo = LOW0 + (2 * m + h) * LOW;
            uint32_t b3[4] = {0, 0, 0, 0}, b0[4] = {0, 0, 0, 0};
            for (int p = 0; p < 8; ++p) {
                uint32_t b21 = 0;
                for (int q = 0; q < 2; ++q) {
                    const uint32_t w = ld32a2(b + 64 * h + 32 * q + 4 * p, off);   // low nibbles: i = 0, high: i = 1
                    const int s = q + 4 * (p & 1);
                    b3[p >> 1] |= (((w >> 3) & 0x01010101u) << s) | (((w >> 7) & 0x01010101u) << (s + 2));
                    b0[p >> 1] |= ((w & 0x01010101u) << s) | (((w >> 4) & 0x01010101u) << (s + 2));
                    b21 |= (((w >> 1) & 0x03030303u) << (2 * q)) | (((w >> 5) & 0x03030303u) << (2 * q + 4));
                }
                put(hi + p * LINE, ld32a2(b + 128 + 32 * h + 4 * p, off));
                put(lo + p * LINE, b21);
            }
            for (int e = 0; e < 4; ++e) { put(hi + (8 + e) * LINE, b3[e]); put(lo + (8 + e) * LINE, b0[e]); }
            for (int e = 0; e < 2; ++e) put(hi + (12 + e) * LINE, ld32a2(b + 192 + 8 * h + 4 * e, off));
        }
    }
}

// two bits of plane2 over one of plane1, for the four weights of group (i, q, p): c = q + 2 i
__device__ __forceinline__ uint32_t three_bits(uint32_t plane2, uint32_t plane1, int c, int p) {
    const uint32_t two = (c == 0 ? plane2 << 1 : plane2 >> (2 * c - 1)) & 0x06060606u;
    return ((plane1 >> (c + 4 * (p & 1))) & 0x01010101u) | two;
}
// 8 top + 4 - 32, a signed byte each
__device__ __forceinline__ int high_code(uint32_t top) {
#if defined(__HIPCC__)
    return (int) __builtin_amdgcn_perm(0x1C140C04u, 0xFCF4ECE4u, top);
#else
    return (int) (((top << 3) + 0x64646464u) ^ 0x80808080u);
#endif
}

// ---- the first pass: a wave is a group of rows, T columns
struct Best { float score; int row; };

template <int K, int T, int... P>
__device__ __forceinline__ void dot_columns(int (&a)[T], const int (&x)[T], int w, std::integer_sequence<int, P...>) { (dot_share<K>(a[P], x[P], w), ...); }

// 32 weights (i, q) against every column
template <int T, int I, int Q, int... P>
__device__ __forceinline__ void high_block(float (&sum)[T], float (&var)[T], const uint32_t* h2, const uint32_t* b3, const uint32_t* sc, const int (&x)[2][T],
                                           const float (&d)[2][T], const float (&e)[2][T], std::integer_sequence<int, P...>) {
    constexpr int C = Q + 2 * I;
    constexpr auto cols = std::make_integer_sequence<int, T>{};
    int a[T], f[T];
#pragma unroll
    for (int t = 0; t < T; ++t) a[t] = 0;
    const int s0 = (int) (int8_t) (sc[I] >> (16 * Q)), s1 = (int) (int8_t) (sc[I] >> (16 * Q + 8));
    (dot_columns<8 * Q + P>(a, x[I], high_code(three_bits(h2[P], b3[P >> 1], C, P)), cols), ...);
#pragma unroll
    for (int t = 0; t < T; ++t) f[t] = i24(a[t]) * i24(s0 - s1);
    (dot_columns<8 * Q + 4 + P>(a, x[I], high_code(three_bits(h2[4 + P], b3[(4 + P) >> 1], C, 4 + P)), cols), ...);
    const float v0 = (float) (i24(s0) * i24(s0)), v1 = (float) (i24(s1) * i24(s1));
#pragma unroll
    for (int t = 0; t < T; ++t) {
        fma_share<8 * Q>(sum[t], d[I][t], (float) (f[t] + i24(a[t]) * i24(s1)));
        fma_share<8 * Q>(var[t], e[I][t], v0);
        fma_share<8 * Q + 4>(var[t], e[I][t], v1);
    }
}

template <int T>
__global__ void __launch_bounds__(GROUP) high_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x_, float* __restrict__ y, Best* __restrict__ best,
                                                     int n_out, int groups) {
    using s26ts::xmov;
    const int lane = threadIdx.x, col = lane & 15, g = blockIdx.x;
    const uint32_t l4 = 4 * lane, xo = 4 + 4 * col + 4 * (col >> 3), xd = XB * (col >> 3);
    const Bytes group = uniform(at(w) + (size_t) g * GROUP_BYTES), x = at(x_);
    float dw[BLOCKS], y0[T], v0[T];
#pragma unroll
    for (int m = 0; m < BLOCKS; ++m) dw[m] = ld_d(group, l4, m);
#pragma unroll
    for (int t = 0; t < T; ++t) y0[t] = v0[t] = 0.0f;
    constexpr auto quad = std::make_integer_sequence<int, 4>{};
#pragma unroll 1
    for (int m = 0; m < BLOCKS; ++m) {
        float sum[T], var[T];
#pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = var[t] = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const Bytes b = uniform(group + HIGH0 + (size_t) (2 * m + h) * HIGH);
            int xv[2][T];
            float d[2][T], e[2][T];   // the scales of blocks 2 i and 2 i + 1, in the lanes of their values
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const Bytes xb = uniform(x + (size_t) t * XCOL + (size_t) (2 * m + h) * 4 * XB);
                xv[0][t] = (int) ld32(xb, xo);
                xv[1][t] = (int) ld32(xb, xo, 2 * XB);
                d[0][t] = ldhalf(xb, xd);
                d[1][t] = ldhalf(xb, xd, 2 * XB);
            }
            issue_order();
            uint32_t p[14];
#pragma unroll
            for (int k = 0; k < 14; ++k) p[k] = ld32(b, l4, k * LINE);
            issue_order();
            // the energy of each 16 activations, in the four lanes that hold them (q8_1 codes, then by the square of their scale)
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float s = (float) STRATA_DP4A(xv[i][t], xv[i][t], 0);
                    s += xmov<1>(s);
                    s += xmov<2>(s);
                    e[i][t] = s * (d[i][t] * d[i][t]);
                }
            high_block<T, 0, 0>(sum, var, p, p + 8, p + 12, xv, d, e, quad);
            high_block<T, 0, 1>(sum, var, p, p + 8, p + 12, xv, d, e, quad);
            high_block<T, 1, 0>(sum, var, p, p + 8, p + 12, xv, d, e, quad);
            high_block<T, 1, 1>(sum, var, p, p + 8, p + 12, xv, d, e, quad);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            y0[t] = fmaf(dw[m], sum[t], y0[t]);
            v0[t] = fmaf(dw[m] * dw[m], var[t], v0[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        y[(size_t) t * n_out + g * GROUP + lane] = y0[t] + SIGMAS * sqrtf(LOW_VAR * v0[t]);
        float s = y0[t], r = __int_as_float(lane);
        const auto better = [&](float s2, float r2) { const bool take = s2 > s; s = take ? s2 : s; r = take ? r2 : r; };
        better(xmov<16>(s), xmov<16>(r));
        better(xmov<8>(s), xmov<8>(r));
        better(xmov<4>(s), xmov<4>(r));
        better(xmov<2>(s), xmov<2>(r));
        better(xmov<1>(s), xmov<1>(r));
        if (lane == 0) best[(size_t) t * groups + g] = {s, g * GROUP + __float_as_int(r)};
    }
}

// ---- one row of the head against one column, a lane each: native_mmvq's floats.  That kernel gives a row 32 lanes (l = 16 h + 8 q + p),
// each summing its blocks m and m + 4, those sums over m = 0 .. 3, then the lanes pairwise from 16 apart down to 1.
__device__ __forceinline__ int six_bits(uint32_t top, uint32_t low) { return (int) (((top << 3 | low) + 0x60606060u) ^ 0x80808080u); }
__device__ __forceinline__ float exact_score(Bytes w, uint32_t row, Bytes x, uint32_t column) {
    const uint32_t r = (row >> 5) * (uint32_t) GROUP_BYTES + 4 * (row & 31), xc = column * (uint32_t) XCOL;
    float sum[32], acc[32];
#pragma unroll 1
    for (int v = 0; v < 4; ++v) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int m = v + 4 * k;
            const float dw = ld_d(uniform(w), r, m);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const Bytes hi = uniform(w + HIGH0 + (size_t) (2 * m + h) * HIGH), lo = uniform(w + LOW0 + (size_t) (2 * m + h) * LOW),
                            xb = uniform(x + (size_t) (2 * m + h) * 4 * XB);
                uint32_t a[14], b[12];
                int u[4][8];
                float d8[4];
#pragma unroll
                for (int i = 0; i < 14; ++i) a[i] = ld32(hi, r, i * LINE);
#pragma unroll
                for (int i = 0; i < 12; ++i) b[i] = ld32(lo, r, i * LINE);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    d8[c] = ldhalf(xb, xc, XB * c);
#pragma unroll
                    for (int p = 0; p < 8; ++p) u[c][p] = (int) ld32(xb, xc, XB * c + 4 + 4 * p);
                }
#pragma unroll
                for (int q = 0; q < 2; ++q)
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int l = 16 * h + 8 * q + p;
                        float sumf = 0.0f;
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const int c = q + 2 * i;
                            const int code = six_bits(three_bits(a[p], a[8 + (p >> 1)], c, p), three_bits(b[p], b[8 + (p >> 1)], c, p));
                            const float fs = (float) (int) (int8_t) (a[12 + i] >> (8 * (2 * q + (p >> 2))));
                            sumf += d8[c] * ((float) dot0((uint32_t) code, u[c][p]) * fs);
                        }
                        acc[l] = fmaf(dw, sumf, k == 0 ? 0.0f : acc[l]);
                    }
            }
        }
#pragma unroll
        for (int l = 0; l < 32; ++l) sum[l] = v == 0 ? acc[l] : sum[l] + acc[l];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int l = 0; l < o; ++l) sum[l] = sum[l] + sum[l + o];
    return sum[0] + 0.0f;
}

// ---- the threshold of a column: the K-th best exact score among the best rows of the groups that look best
__global__ void __launch_bounds__(256) seed_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, const Best* __restrict__ best, const int32_t* k,
                                                   float* __restrict__ threshold, int groups) {
    using s26ts::xmov;
    __shared__ int coarse[BINS / 32], fine[BINS], list[256], n, edge;
    __shared__ float top[8], score[256], found;
    const int tid = threadIdx.x, lane = tid & 31, t = blockIdx.x;
    const Best* const mine = best + (size_t) t * groups;
    for (int b = tid; b < BINS; b += 256) fine[b] = 0;
    if (tid < BINS / 32) coarse[tid] = 0;
    if (tid == 0) { n = 0; found = -INFINITY; }
    float mx = -INFINITY;
    for (int g = tid; g < groups; g += 256) mx = fmaxf(mx, mine[g].score);
    mx = fmaxf(mx, xmov<16>(mx));
    mx = fmaxf(mx, xmov<8>(mx));
    mx = fmaxf(mx, xmov<4>(mx));
    mx = fmaxf(mx, xmov<2>(mx));
    mx = fmaxf(mx, xmov<1>(mx));
    if (lane == 0) top[tid >> 5] = mx;
    const int want = max(1, min((int) *k, min(kHeadPlanesMaxK, groups)));
    __syncthreads();
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, top[(i + lane) & 7]);
    const auto bin = [&](float s) { return max(0, min(BINS - 1, (int) ((mx - s) * 16.0f))); };
    for (int g = tid; g < groups; g += 256) {
        const int b = bin(mine[g].score);
        atomicAdd(&fine[b], 1);
        atomicAdd(&coarse[b >> 5], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int c = 0, seen = 0;
        while (c < BINS / 32 - 1 && seen + coarse[c] < want) seen += coarse[c++];
        int b = 32 * c;
        while (b < 32 * c + 31 && seen + fine[b] < want) seen += fine[b++];
        edge = b;
    }
    __syncthreads();
    for (int g = tid; g < groups; g += 256) {
        const Best e = mine[g];
        if (bin(e.score) > edge) continue;
        const int at_ = atomicAdd(&n, 1);
        if (at_ < 256) list[at_] = e.row;
    }
    __syncthreads();
    const int rows = min(n, 256);
    float s = 0.0f;
    if (tid < rows) s = exact_score(at(w), (uint32_t) list[tid], at(x), (uint32_t) t);
    score[tid] = s;
    __syncthreads();
    if (tid < rows) {
        int above = 0;
        for (int i = 1; i < 256; ++i) {   // each lane its own address: a shared one costs a cycle a lane
            const int j = (tid + i) & 255;
            const float o = score[j];
            above += j < rows && (o > s || (o == s && j < tid));
        }
        if (above == want - 1) found = s;
    }
    __syncthreads();
    if (tid == 0) threshold[t] = found;   // -inf when a score is not a number: every row is then computed
}

// ---- the rows whose upper bound reaches the threshold, computed where their bound was
constexpr int SCAN_BLOCKS = 128, LIST = 2048;
__global__ void __launch_bounds__(256) refine_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, float* __restrict__ y,
                                                     const float* __restrict__ threshold, int n_out, int T) {
    __shared__ int list[LIST], n;
    const int per = (n_out + SCAN_BLOCKS - 1) / SCAN_BLOCKS, row0 = (int) blockIdx.x * per, rows = min(per, n_out - row0), tid = threadIdx.x;
    if (tid == 0) n = 0;
    __syncthreads();
    if (rows <= 0) return;
    float th[kHeadPlanesMaxT];
    for (int t = 0; t < T; ++t) th[t] = threshold[t];
    const int all = rows * T;
    for (int e = tid; e < all; e += 256) {
        const int t = e / rows, r = e - t * rows;
        if (y[(size_t) t * n_out + row0 + r] >= th[t]) {
            const int p = atomicAdd(&n, 1);
            if (p < LIST) list[p] = e;
        }
    }
    __syncthreads();
    const int m = n;
    const bool dense = m > LIST;   // a flat distribution: all of them
    for (int i = tid; i < (dense ? all : m); i += 256) {
        const int e = dense ? i : list[i], t = e / rows, row = row0 + e - t * rows;
        y[(size_t) t * n_out + row] = exact_score(at(w), (uint32_t) row, at(x), (uint32_t) t);
    }
}

// ---- every row, from all six bits: rdna2_mmvq_block<Q6K> on these planes
template <int NC>
__global__ void __launch_bounds__(WAVES * 32) full_kernel(const uint8_t* __restrict__ w_, const uint8_t* __restrict__ x_, float* __restrict__ y, int n_out) {
    constexpr int R = 2, N = NC * R, P = s26ts::pow2_ceil(N);
    const int lane = threadIdx.x & 31, h = lane >> 4, q = (lane >> 3) & 1, p = lane & 7;
    const int row0 = ((int) blockIdx.x * WAVES + (int) (threadIdx.x >> 5)) * R;
    if (row0 >= n_out) return;
    const Lane L = lane_of<Q6K>(lane);
    static_assert(GROUP % (WAVES * R) == 0, "a block's rows are in one group");
    const Bytes w = at(w_) + (size_t) ((int) blockIdx.x * WAVES * R / GROUP) * GROUP_BYTES, x = at(x_);
    const int s1 = q + 4 * (p & 1);
    float sum[R][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        float acc[R][NC];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int m = v + 4 * k;
            Act<Q6K, NC> A;
            load_act<Q6K, NC>(A, x + (size_t) m * 8 * XB, XCOL, L);
            const Bytes hi = uniform(w + HIGH0 + (size_t) (2 * m) * HIGH), lo = uniform(w + LOW0 + (size_t) (2 * m) * LOW), dm = uniform(w + (size_t) (m >> 1) * LINE + 2 * (m & 1));
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const uint32_t r = 4 * ((row0 & 31) + i), hr = r + h * HIGH, lr = r + h * LOW;
                const uint32_t h2 = ld32(hi, hr + p * LINE), b3 = ld32(hi, hr + (8 + (p >> 1)) * LINE), l2 = ld32(lo, lr + p * LINE), b0 = ld32(lo, lr + (8 + (p >> 1)) * LINE);
                const int sh = 2 * q + (p >> 2);
                const float fs[2] = {(float) (int) ld<int8_t>(hi, hr + 12 * LINE + sh), (float) (int) ld<int8_t>(hi, hr + 13 * LINE + sh)}, d = ldhalf(dm, r);
                uint32_t code[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int c = 2 * q + 4 * j, o = s1 + 2 * j;
                    const uint32_t c6 = ((h2 >> c) & 0x03030303u) << 4 | ((b3 >> o) & 0x01010101u) << 3 | ((l2 >> c) & 0x03030303u) << 1 | ((b0 >> o) & 0x01010101u);
                    code[j] = (c6 + 0x60606060u) ^ 0x80808080u;
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float sumf = 0.0f;
#pragma unroll
                    for (int j = 0; j < 2; ++j) sumf += A.d8[j][c] * ((float) dot0(code[j], A.u[j][c]) * fs[j]);
                    acc[i][c] = fmaf(d, sumf, k == 0 ? 0.0f : acc[i][c]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) sum[i][c] = v == 0 ? acc[i][c] : sum[i][c] + acc[i][c];
    }
    float t[P];
#pragma unroll
    for (int k = 0; k < P; ++k) t[k] = k < N ? sum[k % R][k / R] : 0.0f;
    const float s = s26ts::tsum<P>(t, lane);
    const int k = s26ts::tsum_token<P>(lane);
    if (lane == s26ts::tsum_lane<P>(k) && k < N) y[(size_t) (k / R) * n_out + row0 + k % R] = s + 0.0f;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "strata: STRATA_HEAD_PLANES: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class F, int... T>
void with_columns(int n, F&& f, std::integer_sequence<int, T...>) { ((n == T + 1 ? f(std::integral_constant<int, T + 1>{}) : void()), ...); }
template <class F>
void with_columns(int n, F&& f) { with_columns(n, f, std::make_integer_sequence<int, kHeadPlanesMaxT>{}); }
size_t best_bytes(int n_out) { return ((size_t) kHeadPlanesMaxT * (n_out / GROUP) * sizeof(Best) + 255) & ~(size_t) 255; }

}  // namespace

bool head_planes_supported(int ggml_type, int n_in, int n_out) { return ggml_type == Q6K && n_in == BLOCKS * 256 && n_out >= 256 * GROUP && n_out % GROUP == 0; }
size_t head_planes_scratch_bytes(int n_out) { return best_bytes(n_out) + kHeadPlanesMaxT * sizeof(float); }

bool head_planes_pack(void* weights, int n_in, int n_out, void* stream) {
    if (!head_planes_supported(Q6K, n_in, n_out)) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const int groups = n_out / GROUP, at_once = std::min(groups, 64);
    void* copy = nullptr;
    if (cudaMalloc(&copy, (size_t) at_once * GROUP_BYTES) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    auto* const w = static_cast<uint8_t*>(weights);
    for (int g = 0; g < groups; g += at_once) {
        const int n = std::min(at_once, groups - g);
        uint8_t* const dst = w + (size_t) g * GROUP_BYTES;
        (void) cudaMemcpyAsync(copy, dst, (size_t) n * GROUP_BYTES, cudaMemcpyDeviceToDevice, s);
        pack_kernel<<<(unsigned) n, GROUP, 0, s>>>(static_cast<const uint8_t*>(copy), dst);
    }
    (void) cudaStreamSynchronize(s);
    check("rearranging the head");
    cudaFree(copy);
    return true;
}

void head_planes_top(const void* packed, const void* x_q8_1, float* logits, int n_in, int n_out, int ncols, const int32_t* k, void* scratch, void* stream) {
    (void) n_in;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* w = static_cast<const uint8_t*>(packed);
    auto* const best = static_cast<Best*>(scratch);
    auto* const threshold = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + best_bytes(n_out));
    const int groups = n_out / GROUP;
    for (int t0 = 0; t0 < ncols; t0 += kHeadPlanesMaxT) {
        const int T = std::min(ncols - t0, kHeadPlanesMaxT);
        const uint8_t* const x = static_cast<const uint8_t*>(x_q8_1) + (size_t) t0 * XCOL;
        float* const y = logits + (size_t) t0 * n_out;
        with_columns(T, [&](auto c) { high_kernel<decltype(c)::value><<<(unsigned) groups, GROUP, 0, s>>>(w, x, y, best, n_out, groups); });
        seed_kernel<<<(unsigned) T, 256, 0, s>>>(w, x, best, k, threshold, groups);
        refine_kernel<<<SCAN_BLOCKS, 256, 0, s>>>(w, x, y, threshold, n_out, T);
    }
    check("the two passes");
}

void head_planes_full(const void* packed, const void* x_q8_1, float* logits, int n_in, int n_out, int ncols, void* stream) {
    (void) n_in;
    const auto s = static_cast<cudaStream_t>(stream);
    for (int t0 = 0; t0 < ncols; t0 += kHeadPlanesMaxT)
        with_columns(std::min(ncols - t0, kHeadPlanesMaxT), [&](auto c) {
            full_kernel<decltype(c)::value><<<(unsigned) ((n_out / 2 + WAVES - 1) / WAVES), WAVES * 32, 0, s>>>(
                static_cast<const uint8_t*>(packed), static_cast<const uint8_t*>(x_q8_1) + (size_t) t0 * XCOL, logits + (size_t) t0 * n_out, n_out);
        });
    check("the full product");
}

#else
bool head_planes_supported(int, int, int) { return false; }
size_t head_planes_scratch_bytes(int) { return 0; }
bool head_planes_pack(void*, int, int, void*) { return false; }
void head_planes_top(const void*, const void*, float*, int, int, int, const int32_t*, void*, void*) {}
void head_planes_full(const void*, const void*, float*, int, int, int, void*) {}
#endif

}  // namespace strata::kernels
