// src/kernels/cuda/vexp_tu117.cu - see include/strata/kernels/vexp_tu117.hpp.
//
// native_expert_grouped launches a block per tile of every expert a window could route, present or not; a block reads its lists, then its weights, then the
// codebook in global memory, and leaves.  Here a fixed set of blocks fills the card, shares the rows of the experts that are there, and keeps the
// codebook and the inputs in shared memory; every warp walks its rows alone, the next weights asked for before the current sums are reduced.
//   gate / up: a warp takes a feature's gate row and up row, 16 lanes each, 4 calls of 32 values a lane.  A window over 4 tokens: a launch per 4.
//   down:      a block first forms the hidden values it needs (SwiGLU, then the q8_1 codes), then a warp takes 4 rows, 8 lanes each.
// The sums are the originals': a lane's chain of calls 32 apart, its partner 16 (8) lanes away in the same lane here, then lanes 8, 4, 2, 1 apart.
#include "strata/kernels/vexp_tu117.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && !defined(STRATA_GPU_METAL)
namespace {

constexpr int N = 2048, FF = 512, THREADS = 256, WARPS = 8, ROUTES = 8, MAX_T = 12;   // 8 experts a token
struct Q8Block { half2 ds; int32_t q[8]; };   // q8_1
static_assert(sizeof(Q8Block) == 36);

__device__ __forceinline__ uint32_t ld8(const uint8_t* p) { uint32_t v; asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { uint32_t v; asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ float half_of(uint32_t v) { return __half2float(__ushort_as_half((unsigned short) v)); }
// an integer below 2^22 in magnitude as FP32, by one addition instead of the conversion unit
constexpr int kMagic = 0x4B400000;
__device__ __forceinline__ float f_of(int n) { return __int_as_float(n + kMagic) - 12582912.0f; }
__device__ __forceinline__ int dot16(const int* g, const int4& u, int s) { return STRATA_DP4A(g[3], u.w, STRATA_DP4A(g[2], u.z, STRATA_DP4A(g[1], u.y, STRATA_DP4A(g[0], u.x, s)))); }
// 4 code bytes, each at least 1, negated where the mask's byte is 255 (no borrow crosses a byte)
__device__ __forceinline__ int neg4(uint32_t g, uint32_t m) { return (int) ((g & ~m) | ((0x01010100u - g) & m)); }
// A byte mask from 4 sign bits, by the byte permutation that repeats a byte's top bit: bits 0 to 3 of t (bits 4 to 6 may be anything, the others 0), and
// bits 4 to 7 (8 to 10 may be anything).  The products bring them to bits 7, 15, 23, 31 without a carry.
__device__ __forceinline__ uint32_t tops(uint32_t v) { uint32_t m; asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(m) : "r"(v)); return m; }
__device__ __forceinline__ uint32_t low4(uint32_t t) { return tops(t * 0x10204080u); }
__device__ __forceinline__ uint32_t high4(uint32_t t) { return tops(t * 0x01020408u); }
// 7 sign bits and, eighth, their parity
__device__ __forceinline__ uint2 seven(uint32_t v, int from) { const uint32_t t = (v >> from) & 127u; return make_uint2(low4(t), high4((__popc(t) * 128 + t) & 0x7f0u)); }
__device__ __forceinline__ uint2 eight(uint32_t v, int from) { return make_uint2(low4((v >> from) & 0x7fu), high4((v >> from) & 0xf0u)); }
template <typename V> __device__ __forceinline__ const V& at_byte(const void* base, uint32_t off) { return *(const V*) ((const uint8_t*) base + off); }
// the field of `bits` bits at bit `from` of v, times 8 (4): a table's byte offset
template <int BITS, int LOG> __device__ __forceinline__ uint32_t field(uint32_t v, int from) { return (from >= LOG ? v >> (from - LOG) : v << (LOG - from)) & (((1u << BITS) - 1u) << LOG); }

struct Bytes8 {   // 8 bytes at a 2-byte aligned address: the aligned words that hold them
    uint32_t a, b, c;
    __device__ __forceinline__ void load(const uint8_t* q) { a = ld32(q); b = ld32(q + 4); c = ld32(q + 8); }
    __device__ __forceinline__ uint32_t lo(uint32_t sh) const { return __funnelshift_r(a, b, sh); }
    __device__ __forceinline__ uint32_t hi(uint32_t sh) const { return __funnelshift_r(b, c, sh); }
};
__device__ __forceinline__ const uint8_t* aligned(const uint8_t* p, uint32_t& sh) { sh = ((uint32_t) (uintptr_t) p & 2u) * 8u; return (const uint8_t*) ((uintptr_t) p & ~(uintptr_t) 3); }

// A format: its codebook in shared memory; where a lane reads in its first block
// (P: the same place `off` bytes further in its others, `off` a multiple of 4); what it loads for a call of 32 values (R); the call decoded (W): 32 signed codes, scales, d.
template <int TY> struct C;
struct One { int g[8]; int ls; float dw; };   // one scale a call
struct Two { int g[8]; int l0, l1; float dw; };   // one a half
__device__ __forceinline__ float two_term(const Two& w, const int4& u0, const int4& u1, float dx, float s) {
    const int a = dot16(w.g, u0, 0), b = dot16(w.g + 4, u1, 0);
    return __fmaf_rn(w.dw * dx, f_of((a * w.l0 + b * w.l1 + (a + b) / 2) / 4), s);
}
template <> struct C<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int BB = 110, WORDS = 512;
    using W = One;
    struct P { const uint8_t *q, *s, *h, *sc, *d; uint32_t sh; int nib; };
    struct R { Bytes8 q; uint32_t s0, s1, qh, sc, d; };
    __device__ __forceinline__ static uint32_t table(int i) { return iq3s_grid[i]; }
    __device__ __forceinline__ static void at(P& p, const uint8_t* b, int c) { p.q = aligned(b + 2 + 8 * c, p.sh); p.s = b + 74 + 4 * c; p.h = b + 66 + c; p.sc = b + 106 + (c >> 1); p.d = b; p.nib = 4 * (c & 1); }
    __device__ __forceinline__ static void load(R& r, const P& p, int off) { r.q.load(p.q + off); r.s0 = ld16(p.s + off); r.s1 = ld16(p.s + off + 2); r.qh = ld8(p.h + off); r.sc = ld8(p.sc + off); r.d = ld16(p.d + off); }
    __device__ __forceinline__ static void decode(W& w, const R& r, const P& p, const uint32_t* t) {
        const uint32_t q0 = r.q.lo(p.sh), q1 = r.q.hi(p.sh);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 m = eight(j < 2 ? r.s0 : r.s1, 8 * (j & 1));
            const uint32_t q = j < 2 ? q0 : q1; const int o = 16 * (j & 1);
            // every code is odd: -g = g ^ 0xFE
            w.g[2 * j] = (int) (at_byte<uint32_t>(t, field<8, 2>(q, o) | ((r.qh << (10 - 2 * j)) & 0x400u)) ^ (m.x & 0xFEFEFEFEu));
            w.g[2 * j + 1] = (int) (at_byte<uint32_t>(t, field<8, 2>(q, o + 8) | ((r.qh << (9 - 2 * j)) & 0x400u)) ^ (m.y & 0xFEFEFEFEu));
        }
        w.ls = 1 + 2 * (int) ((r.sc >> p.nib) & 15u); w.dw = half_of(r.d);
    }
    __device__ __forceinline__ static float term(const W& w, const int4& u0, const int4& u1, float dx, float s) {
        return __fmaf_rn(w.dw * dx, f_of(dot16(w.g + 4, u1, dot16(w.g, u0, 0)) * w.ls), s);
    }
};
template <> struct C<18> {   // IQ3_XXS: d, qs[64], 8 words of four 7-bit sign indices and a scale
    static constexpr int BB = 98, WORDS = 256;
    using W = One;
    struct P { const uint8_t *q, *s, *d; uint32_t sh; };
    struct R { Bytes8 q; uint32_t s0, s1, d; };
    __device__ __forceinline__ static uint32_t table(int i) { return iq3xxs_grid[i]; }
    __device__ __forceinline__ static void at(P& p, const uint8_t* b, int c) { p.q = aligned(b + 2 + 8 * c, p.sh); p.s = b + 66 + 4 * c; p.d = b; }
    __device__ __forceinline__ static void load(R& r, const P& p, int off) { r.q.load(p.q + off); r.s0 = ld16(p.s + off); r.s1 = ld16(p.s + off + 2); r.d = ld16(p.d + off); }
    __device__ __forceinline__ static void decode(W& w, const R& r, const P& p, const uint32_t* t) {
        const uint32_t q0 = r.q.lo(p.sh), q1 = r.q.hi(p.sh), a = r.s0 | r.s1 << 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 m = seven(a, 7 * j);
            const uint32_t q = j < 2 ? q0 : q1; const int o = 16 * (j & 1);
            w.g[2 * j] = neg4(at_byte<uint32_t>(t, field<8, 2>(q, o)), m.x); w.g[2 * j + 1] = neg4(at_byte<uint32_t>(t, field<8, 2>(q, o + 8)), m.y);
        }
        w.ls = (int) (a >> 28); w.dw = half_of(r.d);
    }
    __device__ __forceinline__ static float term(const W& w, const int4& u0, const int4& u1, float dx, float s) {
        const int n = dot16(w.g + 4, u1, dot16(w.g, u0, 0));
        return __fmaf_rn(w.dw * dx, f_of((w.ls * n + n / 2) / 2), s);
    }
};
template <> struct C<16> {   // IQ2_XXS: d, 8 x {four codes, a word of four 7-bit sign indices and a scale}
    static constexpr int BB = 66, WORDS = 512;
    using W = One;
    struct P { const uint8_t *q, *d; uint32_t sh; };
    struct R { Bytes8 q; uint32_t d; };
    __device__ __forceinline__ static uint32_t table(int i) { return ((const uint32_t*) iq2xxs_grid)[i]; }
    __device__ __forceinline__ static void at(P& p, const uint8_t* b, int c) { p.q = aligned(b + 2 + 8 * c, p.sh); p.d = b; }
    __device__ __forceinline__ static void load(R& r, const P& p, int off) { r.q.load(p.q + off); r.d = ld16(p.d + off); }
    __device__ __forceinline__ static void decode(W& w, const R& r, const P& p, const uint32_t* t) {
        const uint32_t q = r.q.lo(p.sh), a = r.q.hi(p.sh);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 g = at_byte<uint2>(t, field<8, 3>(q, 8 * j)); const uint2 m = seven(a, 7 * j);
            w.g[2 * j] = neg4(g.x, m.x); w.g[2 * j + 1] = neg4(g.y, m.y);
        }
        w.ls = (int) (a >> 27 | 1u); w.dw = half_of(r.d);
    }
    __device__ __forceinline__ static float term(const W& w, const int4& u0, const int4& u1, float dx, float s) {
        return __fmaf_rn(w.dw * dx, f_of(dot16(w.g + 4, u1, dot16(w.g, u0, 0)) * w.ls / 8), s);
    }
};
template <> struct C<17> {   // IQ2_XS: d, 32 x {a 9-bit code, a 7-bit sign index}, scales[8]
    static constexpr int BB = 74, WORDS = 1024;
    using W = Two;
    struct P { const uint8_t *q, *sc, *d; uint32_t sh; };
    struct R { Bytes8 q; uint32_t sc, d; };
    __device__ __forceinline__ static uint32_t table(int i) { return ((const uint32_t*) iq2xs_grid)[i]; }
    __device__ __forceinline__ static void at(P& p, const uint8_t* b, int c) { p.q = aligned(b + 2 + 8 * c, p.sh); p.sc = b + 66 + c; p.d = b; }
    __device__ __forceinline__ static void load(R& r, const P& p, int off) { r.q.load(p.q + off); r.sc = ld8(p.sc + off); r.d = ld16(p.d + off); }
    __device__ __forceinline__ static void decode(W& w, const R& r, const P& p, const uint32_t* t) {
        const uint32_t q0 = r.q.lo(p.sh), q1 = r.q.hi(p.sh);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = j < 2 ? q0 : q1; const int o = 16 * (j & 1);
            const uint2 g = at_byte<uint2>(t, field<9, 3>(q, o)); const uint2 m = seven(q, o + 9);
            w.g[2 * j] = neg4(g.x, m.x); w.g[2 * j + 1] = neg4(g.y, m.y);
        }
        w.l0 = (int) (r.sc & 15u); w.l1 = (int) (r.sc >> 4); w.dw = half_of(r.d);
    }
    __device__ __forceinline__ static float term(const W& w, const int4& u0, const int4& u1, float dx, float s) { return two_term(w, u0, u1, dx, s); }
};
template <> struct C<22> {   // IQ2_S: d, 32 codes, 32 sign bytes, qh[8], scales[8]
    static constexpr int BB = 82, WORDS = 2048;
    using W = Two;
    struct P { const uint8_t *q, *h, *d; };
    struct R { uint32_t q0, q1, s0, s1, qh, sc, d; };
    __device__ __forceinline__ static uint32_t table(int i) { return ((const uint32_t*) iq2s_grid)[i]; }
    __device__ __forceinline__ static void at(P& p, const uint8_t* b, int c) { p.q = b + 2 + 4 * c; p.h = b + 66 + c; p.d = b; }
    __device__ __forceinline__ static void load(R& r, const P& p, int off) {
        r.q0 = ld16(p.q + off); r.q1 = ld16(p.q + off + 2); r.s0 = ld16(p.q + off + 32); r.s1 = ld16(p.q + off + 34); r.qh = ld8(p.h + off); r.sc = ld8(p.h + off + 8); r.d = ld16(p.d + off);
    }
    __device__ __forceinline__ static void decode(W& w, const R& r, const P&, const uint32_t* t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 m = eight(j < 2 ? r.s0 : r.s1, 8 * (j & 1));
            const uint2 g = at_byte<uint2>(t, field<8, 3>(j < 2 ? r.q0 : r.q1, 8 * (j & 1)) | ((r.qh << (11 - 2 * j)) & 0x1800u));
            w.g[2 * j] = neg4(g.x, m.x); w.g[2 * j + 1] = neg4(g.y, m.y);
        }
        w.l0 = (int) (r.sc & 15u); w.l1 = (int) (r.sc >> 4); w.dw = half_of(r.d);
    }
    __device__ __forceinline__ static float term(const W& w, const int4& u0, const int4& u1, float dx, float s) { return two_term(w, u0, u1, dx, s); }
};
template <> struct C<29> {   // IQ1_M: 32 codes, 8 x four nibbles {3 code bits, the shift}, four 16-bit words of 3-bit scales with d in their top nibbles
    static constexpr int BB = 56, WORDS = 2048;
    struct W { int g[8]; float delta[4]; int l0, l1; float dw; };
    struct P { const uint8_t *q, *h, *d; int c; };
    struct R { uint32_t q, qh, a, b; };
    __device__ __forceinline__ static uint32_t table(int i) { return iq1s_grid_gpu[i]; }
    __device__ __forceinline__ static void at(P& p, const uint8_t* b, int c) { p.q = b + 4 * c; p.h = b + 32 + 2 * c; p.d = b + 48; p.c = c; }
    __device__ __forceinline__ static void load(R& r, const P& p, int off) { r.q = ld32(p.q + off); r.qh = ld16(p.h + off); r.a = ld32(p.d + off); r.b = ld32(p.d + off + 4); }
    __device__ __forceinline__ static void decode(W& w, const R& r, const P& p, const uint32_t* t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int h = (int) (r.qh >> (4 * j));
            const uint32_t g = t[((r.q >> (8 * j)) & 255u) | (uint32_t) (h & 7) << 8];
            w.g[2 * j] = (int) (g & 0x0F0F0F0Fu); w.g[2 * j + 1] = (int) ((g >> 4) & 0x0F0F0F0Fu);
            w.delta[j] = -1.0f + IQ1M_DELTA - (h & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        }
        const uint32_t sc = (p.c >> 2 ? r.b : r.a) >> (16 * ((p.c >> 1) & 1) + 6 * (p.c & 1));
        w.dw = half_of(((r.a >> 12) & 0xFu) | ((r.a >> 24) & 0xF0u) | ((r.b >> 4) & 0xF00u) | ((r.b >> 16) & 0xF000u));
        w.l0 = 2 * (int) (sc & 7u) + 1; w.l1 = 2 * (int) ((sc >> 3) & 7u) + 1;
    }
    __device__ __forceinline__ static float term(const W& w, const int4& u0, const int4& u1, float dx, float s) {   // iq_kernels.cu Split<29>::apply, as nvcc contracts it
        const int a = dot16(w.g, u0, 0), b = dot16(w.g + 4, u1, 0);
        const auto ones = [](int x, int y) { return (float) STRATA_DP4A(y, 0x01010101, STRATA_DP4A(x, 0x01010101, 0)); };
        const float fa = __fmaf_rn(w.delta[1], ones(u0.z, u0.w), __fmaf_rn(w.delta[0], ones(u0.x, u0.y), 0.0f));
        const float fb = __fmaf_rn(w.delta[3], ones(u1.z, u1.w), __fmaf_rn(w.delta[2], ones(u1.x, u1.y), 0.0f));
        const float v = __fmaf_rn((float) a + fa, (float) w.l0, __fmul_rn((float) b + fb, (float) w.l1));
        return __fmaf_rn(w.dw * dx, v, s);
    }
};

struct Args {
    const unsigned long long* ptr; const int32_t *start, *n_groups, *dst, *tok; const Q8Block* xq; float *gate, *up, *out;
    unsigned* hits; unsigned** mapped; int up_off, down_off, gu_row, d_row, cap;
};
__device__ __forceinline__ void null_expert(const Args& a) {   // iq_record_null_expert
    if (a.hits) atomicAdd(a.hits, 1u);
    if (a.mapped && *a.mapped) atomicAdd(*a.mapped, 1u);
}
template <int TY> __device__ __forceinline__ void stage_table(uint32_t* t, int tid) { for (int i = tid; i < C<TY>::WORDS; i += THREADS) t[i] = C<TY>::table(i); }

// a lane's four calls of a 64-call row, in the order its chains add them: its first, the one 32 further, then 16, 48
__device__ __forceinline__ constexpr int call64(int i) { return (i & 1) * 32 + (i >> 1) * 16; }
struct Input { int4 x[2 * (N / 32)]; float d[N / 32]; };      // a token's q8_1 values and scales
struct Hidden { int4 x[2 * (FF / 32)]; float d[FF / 32]; };   // an entry's
template <int W> __device__ __forceinline__ float lanes_sum(float v) {
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// T tokens at a time, all the window's; or, SLICE, those from tok0 of a longer window: then the rows of the experts these tokens route, and sel[g] lists their entries
template <int TY, int T, bool SLICE> struct GuShared {
    static constexpr int CAP = (SLICE ? MAX_T : T) * ROUTES;
    __align__(16) uint32_t table[C<TY>::WORDS]; __align__(16) Input in[T]; unsigned long long ptr[CAP]; int start[CAP + 1], tok[CAP]; uint8_t sel[SLICE ? CAP : 1][T], count[SLICE ? CAP : 1];
};
template <int TY, int T, bool SLICE, int BATCH, int PER_SM>
__global__ void __launch_bounds__(THREADS, PER_SM) gu_kernel(Args a, int tok0) {
    using F = C<TY>;
    __shared__ __align__(16) GuShared<TY, T, SLICE> m;
    const int tid = threadIdx.x, l = tid & 15, up = (tid >> 4) & 1, stride = (int) gridDim.x * WARPS;
    const int rows = *a.n_groups * FF;
    int p = (int) blockIdx.x * WARPS + (tid >> 5);
    if ((int) blockIdx.x * WARPS >= rows) return;
    if (tid < a.cap) { m.ptr[tid] = a.ptr[tid]; m.tok[tid] = a.tok[tid]; }
    if (tid <= a.cap) m.start[tid] = a.start[tid];
    if constexpr (SLICE) {
        __syncthreads();
        if (tid * FF < rows) {
            int c = 0;
            for (int e = m.start[tid]; e < m.start[tid + 1]; ++e) if (m.tok[e] >= tok0 && m.tok[e] < tok0 + T && c < T) m.sel[tid][c++] = (uint8_t) e;
            m.count[tid] = (uint8_t) c;
        }
    }
    const auto seek = [&](int q) { if constexpr (SLICE) while (q < rows && m.count[q / FF] == 0) q += stride; return q; };   // the warp's next row pair with work
    __syncthreads();
    const int64_t first = (up ? a.up_off : 0) + (l >> 3) * F::BB;
    float* const to = up ? a.up : a.gate;
    typename F::R cur[BATCH]; typename F::P at;
    const uint8_t* blob = nullptr;
    const auto fetch = [&](int q, int b) {   // batch b of row pair q
        if (q >= rows) return;
        if (b == 0) blob = (const uint8_t*) m.ptr[q / FF];
        if (blob == nullptr) return;
        if (b == 0) F::at(at, blob + (first + (int64_t) (q % FF) * a.gu_row), l & 7);
#pragma unroll
        for (int i = 0; i < BATCH; ++i) F::load(cur[i], at, call64(b * BATCH + i) / 8 * F::BB);
    };
    p = seek(p);
    fetch(p, 0);
    stage_table<TY>(m.table, tid);
    for (int i = tid; i < min(T, a.cap / ROUTES - tok0) * (N / 32) * 2; i += THREADS) {
        const int t = i / (2 * (N / 32)), h = i % (2 * (N / 32));
        const Q8Block* b = a.xq + (tok0 + t) * (N / 32) + (h >> 1);
        m.in[t].x[h] = make_int4(b->q[4 * (h & 1)], b->q[4 * (h & 1) + 1], b->q[4 * (h & 1) + 2], b->q[4 * (h & 1) + 3]);
        if ((h & 1) == 0) m.in[t].d[h >> 1] = __low2float(b->ds);
    }
    __syncthreads();
    while (p < rows) {
        const int g = p / FF, r = p % FF, next = seek(p + stride), e0 = m.start[g], n = SLICE ? m.count[g] : m.start[g + 1] - e0;
        const auto entry = [&](int c) { if constexpr (SLICE) return (int) m.sel[g][c]; else return e0 + c; };
        const bool there = blob != nullptr;
        float s[T], half0[T];
        const int4* x[T]; const float* d[T];   // the lane's first call in each token's input
#pragma unroll
        for (int c = 0; c < T; ++c) { s[c] = 0.0f; half0[c] = 0.0f; const Input& in = m.in[c < n ? m.tok[entry(c)] - tok0 : 0]; x[c] = in.x + 2 * l; d[c] = in.d + l; }
#pragma unroll
        for (int b = 0; b < 4 / BATCH; ++b) {
            if (there)
#pragma unroll
                for (int i = 0; i < BATCH; ++i) {
                    const int o = b * BATCH + i, k = call64(o);
                    typename F::W w;
                    F::decode(w, cur[i], at, m.table);
#pragma unroll
                    for (int c = 0; c < T; ++c)
                        if (c < n) {
                            s[c] = F::term(w, x[c][2 * k], x[c][2 * k + 1], d[c][k], (o & 1) ? s[c] : 0.0f);
                            if (o == 1) half0[c] = s[c];
                        }
                }
            if (b == 4 / BATCH - 1) fetch(next, 0); else fetch(p, b + 1);
        }
        if (!there && tid == 0) null_expert(a);
#pragma unroll
        for (int c = 0; c < T; ++c)
            if (c < n) {
                const float v = lanes_sum<16>(__fadd_rn(half0[c], s[c]));
                if (l == 0) to[(size_t) entry(c) * FF + r] = there ? v : 0.0f;
            }
        p = next;
    }
}

// an expert's entries, at most HOLD, T at a time
template <int TY, int HOLD> struct DownShared { __align__(16) uint32_t table[C<TY>::WORDS]; __align__(16) Hidden h[HOLD]; };
template <int TY, int T, int HOLD, int PER_SM>
__global__ void __launch_bounds__(THREADS, PER_SM) down_kernel(Args a) {
    using F = C<TY>;
    __shared__ __align__(16) DownShared<TY, HOLD> m;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, l = tid & 7, sub = lane >> 3;
    const int ng = *a.n_groups;
    constexpr int STEP = WARPS * 4, PER_G = N / STEP;   // rows a block does at once
    const int64_t steps = (int64_t) ng * PER_G;
    int s0 = (int) (steps * blockIdx.x / gridDim.x);
    const int s1 = (int) (steps * (blockIdx.x + 1) / gridDim.x);
    if (s0 >= s1) return;
    bool table = false;
    while (s0 < s1) {   // the block's rows of one expert
        const int g = s0 / PER_G, end = min(s1, (g + 1) * PER_G), e0 = a.start[g], n = a.start[g + 1] - e0;
        const uint8_t* blob = (const uint8_t*) a.ptr[g];
        typename F::R cur[2]; typename F::P at[2];   // two places: a block further, a row's 2-byte alignment differs
        const auto fetch = [&](int st) {
            if (st >= end || blob == nullptr) return;
            const uint8_t* row = blob + a.down_off + (int64_t) ((st - g * PER_G) * STEP + warp * 4 + sub) * a.d_row;
#pragma unroll
            for (int i = 0; i < 2; ++i) { F::at(at[i], row + i * F::BB, l); F::load(cur[i], at[i], 0); }
        };
        fetch(s0);
        if (!table) { stage_table<TY>(m.table, tid); table = true; }
        // the hidden values: iq_kernels.cu swiglu_q8_1_entries_kernel's h, amax, d and codes; a warp a q8_1 block
        for (int i = warp; i < n * (FF / 32); i += WARPS) {
            const int c = i / (FF / 32), b = i % (FF / 32); const size_t from = (size_t) (e0 + c) * FF + b * 32 + lane;
            const float gv = a.gate[from], h = __fmul_rn(gv / (1.0f + __expf(-gv)), a.up[from]);
            float amax = fabsf(h);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d = q8_1_finite(amax / 127.0f);
            reinterpret_cast<int8_t*>(m.h[c].x)[b * 32 + lane] = q8_1_quant(h, d, amax);
            if (lane == 0) m.h[c].d[b] = __half2float(__float2half(d));
        }
        __syncthreads();
        for (; s0 < end; ++s0) {
            const int r = (s0 - g * PER_G) * STEP + warp * 4 + sub;
            for (int c0 = 0; c0 < n; c0 += T) {
                const int k = HOLD > T ? n - c0 : n; const Hidden* h = m.h + (HOLD > T ? c0 : 0);
                float v[T];
                if (blob != nullptr)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        typename F::W w;
                        F::decode(w, cur[i], at[i], m.table);
#pragma unroll
                        for (int c = 0; c < T; ++c)
                            if (c < k) {
                                const float t = F::term(w, h[c].x[2 * (l + 8 * i)], h[c].x[2 * (l + 8 * i) + 1], h[c].d[l + 8 * i], 0.0f);
                                v[c] = i ? __fadd_rn(v[c], t) : t;
                            }
                    }
                if (HOLD == T || c0 + T >= n) fetch(s0 + 1);
#pragma unroll
                for (int c = 0; c < T; ++c)
                    if (c < k) {
                        const float y = blob != nullptr ? lanes_sum<8>(v[c]) : 0.0f;
                        if (l == 0) a.out[(size_t) a.dst[e0 + c0 + c] * N + r] = y;
                    }
                if (HOLD == T) break;
            }
        }
        __syncthreads();   // the next expert's hidden values replace these
    }
}

int sms() {
    static int n[16];
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 16) { (void) cudaGetLastError(); return 0; }
    if (!n[d]) (void) cudaDeviceGetAttribute(&n[d], cudaDevAttrMultiProcessorCount, d);
    return n[d];
}
constexpr int fit(size_t bytes) { const int n = (int) ((64 << 10) / ((bytes + 255) / 256 * 256)); return n > 4 ? 4 : n; }
template <int TY, int T, bool SLICE = false> void gu_go(const Args& a, cudaStream_t s) {
    constexpr int per = fit(sizeof(GuShared<TY, T, SLICE>));
    for (int tok0 = 0; tok0 < a.cap / ROUTES; tok0 += T) gu_kernel<TY, T, SLICE, 2, per><<<(unsigned) (sms() * per), THREADS, 0, s>>>(a, tok0);
}
template <int TY, int T, int HOLD = T> void down_go(const Args& a, cudaStream_t s) {
    constexpr int per = fit(sizeof(DownShared<TY, HOLD>));
    down_kernel<TY, T, HOLD, per><<<(unsigned) (sms() * per), THREADS, 0, s>>>(a);
}
template <int TY> void gu(int tokens, const Args& a, cudaStream_t s) {
    switch (tokens) { case 1: gu_go<TY, 1>(a, s); break; case 2: gu_go<TY, 2>(a, s); break; case 3: gu_go<TY, 3>(a, s); break; case 4: gu_go<TY, 4>(a, s); break; default: gu_go<TY, 4, true>(a, s); }
}
template <int TY> void down(int tokens, const Args& a, cudaStream_t s) {
    switch (tokens) { case 1: down_go<TY, 1>(a, s); break; case 2: down_go<TY, 2>(a, s); break; case 3: down_go<TY, 3>(a, s); break; case 4: down_go<TY, 4>(a, s); break; default: down_go<TY, 4, MAX_T>(a, s); }
}
bool iq(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22; }

}  // namespace

bool vexp_tu117_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_VEXP_TU117"); return v != nullptr && v[0] == '1' && v[1] == '\0'; }();
    return on;
}
bool vexp_tu117_supported(const NativeExpertLayout& L, int64_t cap_groups, int64_t cap_entries) {
    return L.n_embd == N && L.n_ff == FF && (iq(L.gu_type) || L.gu_type == 29) && iq(L.d_type) && !L.gu_nib && L.had_block == 0 && L.tail_off == 0 && cap_entries % ROUTES == 0 &&
           cap_entries <= MAX_T * ROUTES && cap_groups == cap_entries && sms() > 0;
}
bool vexp_tu117(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                int64_t cap_groups, int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream, unsigned* null_hits, unsigned** null_mapped) {
    if (!vexp_tu117_supported(L, cap_groups, cap_entries)) return false;
    const size_t f = ((size_t) cap_entries * FF * sizeof(float) + 255) & ~(size_t) 255;
    const Args a{grp_ptr, grp_start, n_groups, ent_dst, ent_tok, static_cast<const Q8Block*>(x_q8_1), static_cast<float*>(scratch),
                 reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + f), out, null_hits, null_mapped, (int) L.up_off, (int) L.down_off, (int) L.gu_row, (int) L.d_row, (int) cap_entries};
    const auto s = static_cast<cudaStream_t>(stream);
    const int tokens = a.cap / ROUTES;
    switch (L.gu_type) { case 16: gu<16>(tokens, a, s); break; case 17: gu<17>(tokens, a, s); break; case 18: gu<18>(tokens, a, s); break; case 21: gu<21>(tokens, a, s); break; case 22: gu<22>(tokens, a, s); break; default: gu<29>(tokens, a, s); }
    switch (L.d_type) { case 16: down<16>(tokens, a, s); break; case 17: down<17>(tokens, a, s); break; case 18: down<18>(tokens, a, s); break; case 21: down<21>(tokens, a, s); break; default: down<22>(tokens, a, s); }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) { std::fprintf(stderr, "vexp_tu117: %s\n", cudaGetErrorString(e)); std::exit(1); }
    static const bool said = std::fprintf(stderr, "strata: STRATA_VEXP_TU117=1: the experts on the card run on the kernels for small Turing cards (same bits as native_expert_grouped)\n") > 0;
    (void) said;
    return true;
}
#else
bool vexp_tu117_on() { return false; }
bool vexp_tu117_supported(const NativeExpertLayout&, int64_t, int64_t) { return false; }
bool vexp_tu117(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t, const void*, void*, float*, void*,
                unsigned*, unsigned**) { return false; }
#endif

}  // namespace strata::kernels
