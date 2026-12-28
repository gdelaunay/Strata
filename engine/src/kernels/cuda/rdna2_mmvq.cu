// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna2_mmvq.cu - decode GEMVs of the dense projections for RDNA2 (wave32, sdot4, no matrix cores),
// 2..8 columns, Q4_K / Q5_K / Q6_K / IQ4_XS, n_in 2048 or 4096.  STRATA_RDNA2_MMVQ=1, off by default.
//
// native_mmvq_multi_kernel spreads a row over 4 waves, reduces them through LDS and multiplies in 32 bits (4 cycles on
// RDNA2): from 3 columns on it is bound by the VALU, not by the memory.  Here a wave owns R whole rows and walks the 4
// virtual warps of that kernel one after the other, so each float is the one it computes, added in the same order: the
// output is bitwise native_mmvq's.  The integer products are formed as float products (both factors exact, product
// under 2^24: the same value as the int one's conversion).  Every column is read from the plain q8_1 blocks through
// its own uniform base: no interleaved copy.
//
// STRATA_RDNA2_MMVQ_ROWS=1|2: rows a wave (default 2).
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/rdna2_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "rdna2_mem.cuh"
#include "s26_tsum.cuh"

namespace strata::kernels {

#if !defined(STRATA_HIP_GFX906)
namespace {

using namespace rdna2;

constexpr int Q4K = 12, Q5K = 13, Q6K = 14, IQ4XS = 23;
constexpr int XB = 36;   // a q8_1 block: half d, half d * sum, int8 q[32]
constexpr int WAVES = 8;

template <int FMT> struct Fmt;
template <> struct Fmt<Q4K>   { static constexpr int B = 144, SUB = 2, QS = 16; };   // SUB: the 256-weight blocks a wave covers a step
template <> struct Fmt<Q5K>   { static constexpr int B = 176, SUB = 2, QS = 48; };
template <> struct Fmt<Q6K>   { static constexpr int B = 210, SUB = 1, QS = 0; };
template <> struct Fmt<IQ4XS> { static constexpr int B = 136, SUB = 4, QS = 8; };

__device__ __forceinline__ uint32_t bfi(uint32_t mask, uint32_t a, uint32_t b) { return (a & mask) | (b & ~mask); }
__device__ __forceinline__ uint32_t ror(uint32_t v, uint32_t s) {
#if defined(__HIPCC__)
    return __builtin_amdgcn_alignbit(v, v, s);
#else
    return (v >> (s & 31)) | (v << ((32 - s) & 31));
#endif
}
__device__ __forceinline__ float half_of(uint32_t v, int hi) {
    return __half2float(__ushort_as_half((unsigned short) (hi ? v >> 16 : v & 0xffffu)));
}
// a dot from zero: VOP3P takes the 0 inline, where the compiler's v_dot4c needs a v_mov before every one
__device__ __forceinline__ int dot0(uint32_t w, int u) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
    int r;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(r) : "v"(w), "v"(u));
    return r;
#else
    return STRATA_DP4A((int) w, u, 0);
#endif
}
__device__ __forceinline__ int dot2(uint32_t w0, int u0, uint32_t w1, int u1) { return STRATA_DP4A((int) w1, u1, dot0(w0, u0)); }
__device__ __forceinline__ void iq4_lut(uint32_t q, uint32_t (&v)[2]) {   // even, odd nibbles
    constexpr uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;
#if defined(__HIPCC__)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t s = (i ? q >> 4 : q) & 0x07070707u;
        v[i] = __builtin_amdgcn_perm(__builtin_amdgcn_perm(T3, T2, s), __builtin_amdgcn_perm(T1, T0, s),
                                     ((q >> (4 * i + 1)) & 0x04040404u) | 0x03020100u);
    }
#else
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t r = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t n = (q >> (8 * b + 4 * i)) & 15u;
            const uint32_t t = n < 8 ? (n < 4 ? T0 : T1) : (n < 12 ? T2 : T3);
            r |= ((t >> (8 * (n & 3))) & 0xffu) << (8 * b);
        }
        v[i] = r;
    }
#endif
}

// One step of a wave: SUB blocks of every column's activations (x-side values, shared by the R rows) ...
template <int FMT, int NC> struct Act;
template <int NC> struct ActK {        // K-quants, 16 weights a lane
    int u[4][NC];
    float d8[2][NC], bs[2][NC];        // the scale, (float) the byte sum of each half
};
template <int NC> struct Act<Q4K, NC> : ActK<NC> {};
template <int NC> struct Act<Q5K, NC> : ActK<NC> {};
template <int NC> struct Act<Q6K, NC> { int u[2][NC]; float d8[2][NC]; };
template <int NC> struct Act<IQ4XS, NC> { int u[8][NC]; float d8[NC]; };

// ... the lane's fixed offsets and shifts ...
struct Lane { uint32_t w, w2, s, x, xd; uint32_t a, b, c, m; };
template <int FMT>
__device__ __forceinline__ Lane lane_of(int lane) {
    Lane L{};
    if constexpr (FMT == Q4K || FMT == Q5K) {
        const uint32_t sub = lane >> 4, j = (lane >> 2) & 3, p = lane & 3, jm = j & 1, hi = j >> 1;
        L.s = sub * Fmt<FMT>::B;                       // dm + scales
        L.w = L.s + Fmt<FMT>::QS + 32 * j + 4 * p;
        L.w2 = L.s + 16 + 4 * p;                       // Q5_K: the high bits
        L.xd = XB * (8 * sub + 2 * j);
        L.x = L.xd + 4 + 4 * p;
        L.a = 16 * jm + 2 * hi;                        // scale words: base shift, low-nibble mask of sub-blocks 8..15
        L.b = 16 * jm;
        L.m = hi ? 0x0f0fu : 0u;
        L.c = 2 * j + 28;                              // the high bit of half i to bit 4: ror by c + i
    } else if constexpr (FMT == Q6K) {
        const uint32_t h = lane >> 4, q = (lane >> 3) & 1, p = lane & 7;
        L.w = 4 * lane;
        L.w2 = 128 + 4 * (8 * h + p);
        L.s = 192 + 8 * h + ((lane & 15) >> 2);
        L.xd = XB * (4 * h + q);
        L.x = L.xd + 4 + 4 * p;
        L.c = 2 * q + 28;                              // the two high bits of half i to bits 4..5: ror by c + 4 i
    } else {
        const uint32_t sub = lane >> 3, t = lane & 7;
        L.s = sub * Fmt<FMT>::B;
        L.w = L.s + Fmt<FMT>::QS + 16 * t;
        L.w2 = L.s + 4;
        L.xd = XB * (8 * sub + t);
        L.x = L.xd + 4;
        L.a = 4 * t;                                   // the low 4 scale bits, then the high 2
        L.b = 16 + 2 * t;
    }
    return L;
}

template <int FMT, int NC>
__device__ __forceinline__ void load_act(Act<FMT, NC>& A, Bytes x, size_t col, const Lane& L) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        Bytes xc = uniform(x + (size_t) c * col);
        if constexpr (FMT == Q4K || FMT == Q5K) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                A.u[2 * i][c] = (int) ld32(xc, L.x, XB * i);
                A.u[2 * i + 1][c] = (int) ld32(xc, L.x, XB * i + 16);
                A.d8[i][c] = ldhalf(xc, L.xd, XB * i);
            }
        } else if constexpr (FMT == Q6K) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                A.u[i][c] = (int) ld32(xc, L.x, 2 * XB * i);
                A.d8[i][c] = ldhalf(xc, L.xd, 2 * XB * i);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) A.u[k][c] = (int) ld32(xc, L.x, 4 * k);
            A.d8[c] = ldhalf(xc, L.xd);
        }
    }
}
template <int FMT, int NC>
__device__ __forceinline__ void sum_act(Act<FMT, NC>& A) {
    if constexpr (FMT == Q4K || FMT == Q5K) {
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int i = 0; i < 2; ++i) A.bs[i][c] = (float) dot2(0x01010101u, A.u[2 * i][c], 0x01010101u, A.u[2 * i + 1][c]);
    }
}

// ... one row's blocks as loaded ...
struct Wt { uint32_t s[4], q[4]; int c0, c1; float d; };
template <int FMT>
__device__ __forceinline__ Wt load_row(Bytes w, uint32_t row, const Lane& L) {
    Wt r{};
    if constexpr (FMT == Q4K || FMT == Q5K) {
#pragma unroll
        for (int k = 0; k < 4; ++k) r.s[k] = ld32(w, row + L.s, 4 * k);   // dm, then the 12 scale bytes
        r.q[0] = ld32(w, row + L.w);
        r.q[1] = ld32(w, row + L.w, 16);
        if constexpr (FMT == Q5K) { r.q[2] = ld32(w, row + L.w2); r.q[3] = ld32(w, row + L.w2, 16); }
    } else if constexpr (FMT == Q6K) {
        r.q[0] = ld32a2(w, row + L.w);
        r.q[1] = ld32a2(w, row + L.w2);
        r.c0 = ld<int8_t>(w, row + L.s);
        r.c1 = ld<int8_t>(w, row + L.s, 4);
        r.d = ldhalf(w, row, 208);
    } else {
        r.s[0] = ld32(w, row + L.s);
        r.s[1] = ld32(w, row + L.w2);
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = ld32(w, row + L.w, 4 * k);
    }
    return r;
}

// ... and every column's term of it, added to acc (the expressions of q4 / q5 / q6_q8_dot_impl and IQ4XSTraits; first: acc
// starts here.  The fmas are explicit: a bare product would be contracted into the sum over the virtual warps)
template <int FMT, int NC>
__device__ __forceinline__ void row_step(const Wt& r, const Lane& L, const Act<FMT, NC>& A, bool first, float (&acc)[NC]) {
    if constexpr (FMT == Q4K || FMT == Q5K) {
        const uint32_t dm = r.s[0], s0 = r.s[1], s1 = r.s[2], s2 = r.s[3], q0 = r.q[0], q1 = r.q[1], h0 = r.q[2], h1 = r.q[3];
        const uint32_t sc = bfi(L.m, s2 >> L.b, s0 >> L.a), mn = bfi(L.m, (s2 >> L.b) >> 4, s1 >> L.a);
        const float dmx = half_of(dm, 0), dmy = half_of(dm, 1);
        uint32_t v[2][2];
        float fs[2], fm[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            fs[i] = (float) ((sc >> (8 * i)) & 0x3fu);
            fm[i] = (float) ((mn >> (8 * i)) & 0x3fu);
            if constexpr (FMT == Q5K) {
                v[i][0] = bfi(0x0f0f0f0fu, q0 >> (4 * i), ror(h0, L.c + i)) & 0x1f1f1f1fu;
                v[i][1] = bfi(0x0f0f0f0fu, q1 >> (4 * i), ror(h1, L.c + i)) & 0x1f1f1f1fu;
            } else {
                v[i][0] = (q0 >> (4 * i)) & 0x0f0f0f0fu;
                v[i][1] = (q1 >> (4 * i)) & 0x0f0f0f0fu;
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                sumf_d += A.d8[i][c] * ((float) dot2(v[i][0], A.u[2 * i][c], v[i][1], A.u[2 * i + 1][c]) * fs[i]);
                sumf_m += A.d8[i][c] * (A.bs[i][c] * fm[i]);
            }
            const float t = dmx * sumf_d - dmy * sumf_m;
            acc[c] = first ? t : acc[c] + t;
        }
    } else if constexpr (FMT == Q6K) {
        const uint32_t vl = r.q[0], vh = r.q[1];
        const float fs[2] = {(float) r.c0, (float) r.c1};
        uint32_t v[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            v[i] = ((bfi(0x0f0f0f0fu, vl >> (4 * i), ror(vh, L.c + 4 * i)) & 0x3f3f3f3fu) + 0x60606060u) ^ 0x80808080u;   // - 32 a byte
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float sumf = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) sumf += A.d8[i][c] * ((float) dot0(v[i], A.u[i][c]) * fs[i]);
            acc[c] = fmaf(r.d, sumf, first ? 0.0f : acc[c]);
        }
    } else {
        const uint32_t h = r.s[0], sl = r.s[1];
        uint32_t v[4][2];
#pragma unroll
        for (int j = 0; j < 4; ++j) iq4_lut(r.q[j], v[j]);
        const int ls = (int) (((sl >> L.a) & 0x0fu) | (((h >> L.b) & 3u) << 4)) - 32;
        const float rd = half_of(h, 0) * (float) ls;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = dot2(v[0][0], A.u[0][c], v[0][1], A.u[4][c]);
#pragma unroll
            for (int j = 1; j < 4; ++j) {
                sumi = STRATA_DP4A((int) v[j][0], A.u[j][c], sumi);
                sumi = STRATA_DP4A((int) v[j][1], A.u[j + 4][c], sumi);
            }
            const float d = rd * A.d8[c];
            acc[c] = fmaf(d, (float) sumi, first ? 0.0f : acc[c]);
        }
    }
}

template <int FMT, int NC, int R, int NB>
__launch_bounds__(WAVES * 32)
__global__ void rdna2_mmvq_kernel(const uint8_t* __restrict__ w_, const uint8_t* __restrict__ x_, float* __restrict__ y, int n_out) {
    const Bytes w = (Bytes) (uint64_t) w_, x = (Bytes) (uint64_t) x_;
    constexpr int STEPS = NB / Fmt<FMT>::SUB, V = STEPS < 4 ? STEPS : 4, IN = STEPS / V;
    constexpr uint32_t WSTEP = Fmt<FMT>::SUB * Fmt<FMT>::B, XSTEP = Fmt<FMT>::SUB * 8 * XB;
    constexpr size_t COL = (size_t) NB * 8 * XB;
    const int lane = threadIdx.x & 31;
    const int row0 = ((int) blockIdx.x * WAVES + (int) (threadIdx.x >> 5)) * R;
    if (row0 >= n_out) return;
    const Lane L = lane_of<FMT>(lane);
    uint32_t row[R];
#pragma unroll
    for (int i = 0; i < R; ++i) row[i] = (uint32_t) (row0 + i < n_out ? row0 + i : n_out - 1) * (uint32_t) (NB * Fmt<FMT>::B);
    float sum[R][NC];
#pragma unroll
    for (int v = 0; v < V; ++v) {
        float acc[R][NC];
#pragma unroll
        for (int k = 0; k < IN; ++k) {
            const int m = v + 4 * k;
            Act<FMT, NC> A;
            load_act<FMT, NC>(A, x + (size_t) m * XSTEP, COL, L);
            Bytes wm = uniform(w + (size_t) m * WSTEP);
            Wt wt[R];
#pragma unroll
            for (int i = 0; i < R; ++i) wt[i] = load_row<FMT>(wm, row[i], L);
            sum_act<FMT, NC>(A);
#pragma unroll
            for (int i = 0; i < R; ++i) row_step<FMT, NC>(wt[i], L, A, k == 0, acc[i]);
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) sum[i][c] = v == 0 ? acc[i][c] : sum[i][c] + acc[i][c];
    }
    constexpr int N = NC * R, P = s26ts::pow2_ceil(N);
    float t[P];
#pragma unroll
    for (int k = 0; k < P; ++k) t[k] = k < N ? sum[k % R][k / R] : 0.0f;
    const float s = s26ts::tsum<P>(t, lane);
    const int k = s26ts::tsum_token<P>(lane), i = k % R;
    if (lane == s26ts::tsum_lane<P>(k) && k < N && row0 + i < n_out) y[(size_t) (k / R) * n_out + row0 + i] = s + 0.0f;   // + 0: the original's sums start at +0, never -0
}

template <int FMT, int NC, int R>
void launch(const uint8_t* w, const uint8_t* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const unsigned blocks = (unsigned) ((n_out + WAVES * R - 1) / (WAVES * R));
    if (n_in == 2048) rdna2_mmvq_kernel<FMT, NC, R, 8><<<blocks, WAVES * 32, 0, s>>>(w, x, y, n_out);
    else rdna2_mmvq_kernel<FMT, NC, R, 16><<<blocks, WAVES * 32, 0, s>>>(w, x, y, n_out);
}
template <int FMT, int NC>
void launch_rows(int r, const uint8_t* w, const uint8_t* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (r == 1) launch<FMT, NC, 1>(w, x, y, n_in, n_out, s);
    else launch<FMT, NC, 2>(w, x, y, n_in, n_out, s);
}
template <int FMT>
void launch_cols(int nc, int r, const uint8_t* w, const uint8_t* x, float* y, int n_in, int n_out, cudaStream_t s) {
    switch (nc) {
    case 2: launch_rows<FMT, 2>(r, w, x, y, n_in, n_out, s); break;
    case 3: launch_rows<FMT, 3>(r, w, x, y, n_in, n_out, s); break;
    case 4: launch_rows<FMT, 4>(r, w, x, y, n_in, n_out, s); break;
    case 5: launch_rows<FMT, 5>(r, w, x, y, n_in, n_out, s); break;
    case 6: launch_rows<FMT, 6>(r, w, x, y, n_in, n_out, s); break;
    case 7: launch_rows<FMT, 7>(r, w, x, y, n_in, n_out, s); break;
    default: launch_rows<FMT, 8>(r, w, x, y, n_in, n_out, s); break;
    }
}

int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    return v != nullptr ? std::atoi(v) : def;
}
int g_rows = -1;   // rdna2_mmvq_tune

}  // namespace

void rdna2_mmvq_tune(int rows) { g_rows = rows; }

bool rdna2_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    static const int on = env_int("STRATA_RDNA2_MMVQ", 0), rows = env_int("STRATA_RDNA2_MMVQ_ROWS", 2);
    const int r = g_rows >= 0 ? g_rows : on ? rows : 0;
    if (r == 0 || ncols < 2 || ncols > 8 || (n_in != 2048 && n_in != 4096)) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* xb = static_cast<const uint8_t*>(xq);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (type) {
    case Q4K: launch_cols<Q4K>(ncols, r, wb, xb, y, n_in, n_out, s); return true;
    case Q5K: launch_cols<Q5K>(ncols, r, wb, xb, y, n_in, n_out, s); return true;
    case Q6K: launch_cols<Q6K>(ncols, r, wb, xb, y, n_in, n_out, s); return true;
    case IQ4XS: launch_cols<IQ4XS>(ncols, r, wb, xb, y, n_in, n_out, s); return true;
    default: return false;
    }
}

#else
void rdna2_mmvq_tune(int) {}
bool rdna2_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
#endif

}  // namespace strata::kernels
