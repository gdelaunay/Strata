// src/kernels/cuda/dense_tu117.cu - see include/strata/kernels/dense_tu117.hpp.
//
// native_mmvq gives a 2048-input row a block of 128 threads that loads it, meets at a barrier, sums and leaves: a card has at most 8 such rows in flight
// an SM, 9 KB, and waits for memory.  Here a warp holds two rows (four for IQ4_XS), a block eight warps, and the blocks stay: each warp walks its rows,
// asking for the next blocks before it computes the current ones.  The inputs are staged once a block in shared memory, already in the order a lane
// reads them.  A lane plays the threads of the original that its place in the addition tree covers, so the tree is the same: warps 0 to 3 of a lane
// first, then lanes 16, 8, 4, 2, 1 apart.
#include "strata/kernels/dense_tu117.hpp"

#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::kernels {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && !defined(STRATA_GPU_METAL)
namespace {

constexpr int kQ4K = 12, kQ5K = 13, kIq4 = 23, THREADS = 256, WARPS = 8, kSmem = 48 << 10;
struct Q8Block { half2 ds; int32_t q[8]; };   // q8_1: the scale and sum, 32 int8
static_assert(sizeof(Q8Block) == 36);

template <typename T> __device__ __forceinline__ T ld(const void* p);
template <> __device__ __forceinline__ uint32_t ld<uint32_t>(const void* p) { uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
template <> __device__ __forceinline__ uint2 ld<uint2>(const void* p) { uint2 v; asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
template <> __device__ __forceinline__ uint4 ld<uint4>(const void* p) {
    uint4 v; asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
// An integer below 2^22 in magnitude as FP32: accumulated from kMagic it is the mantissa of 1.5 * 2^23 + n.  One FP32 addition, where the conversion unit
// takes a quarter of the lanes a cycle.
constexpr int kMagic = 0x4B400000;
__device__ __forceinline__ float f_of(int n_plus_magic) { return __int_as_float(n_plus_magic) - 12582912.0f; }
__device__ __forceinline__ half2 as_half2(uint32_t v) { half2 h; std::memcpy(&h, &v, 4); return h; }

// ---- Q4_K / Q5_K: 16 lanes a row, lane l16 reads 8 bytes of codes in every block of the row
template <int TYPE, int BPR> struct K {
    static constexpr int LANES = 16, BATCH = 4, BS = TYPE == kQ4K ? 144 : 176, QS = BS - 128;
    struct W { uint32_t l0, l1; uint4 h; uint32_t h0, h1; };
    struct X { int4 u[BPR * 16]; float2 d[BPR * 4], q[BPR * 16]; };   // a lane's four ints of input side by side, the two scales they need, their sums
    // the s-th block a lane adds: within a half (lane, lane + 16) the original's warps 0 to 3, each over the row's runs of 8 blocks
    __device__ static constexpr int order(int s) { constexpr int NIT = BPR / 8; return 8 * (s % NIT) + 2 * ((s / NIT) % 4) + s / (4 * NIT); }
    __device__ __forceinline__ static void load(W& w, const uint8_t* row, int s, int l) {
        const uint8_t* p = row + order(s) * BS;
        const int j = l >> 2, qp = l & 3;
        w.l0 = ld<uint32_t>(p + QS + 32 * j + 4 * qp);
        w.l1 = ld<uint32_t>(p + QS + 32 * j + 4 * qp + 16);
        if constexpr (TYPE == kQ5K) { w.h0 = ld<uint32_t>(p + 16 + 4 * qp); w.h1 = ld<uint32_t>(p + 32 + 4 * qp); }
        w.h = ld<uint4>(p);
    }
    __device__ __forceinline__ static void stage(X* x, int c, int kby, int i, const Q8Block* b) {
        const int blk = kby >> 3, j = (kby >> 1) & 3, half_ = kby & 1;
        reinterpret_cast<int*>(&x[c].u[blk * 16 + j * 4 + (i & 3)])[2 * half_ + (i >> 2)] = b->q[i];
        if (i == 0) reinterpret_cast<float*>(&x[c].d[blk * 4 + j])[half_] = __low2float(b->ds);
        if (i < 4) reinterpret_cast<float*>(&x[c].q[blk * 16 + j * 4 + i])[half_] = f_of(kMagic + strata_bytesum2(b->q[i], b->q[i + 4]));
    }
    struct Sum { float it, v, half0; };   // over the runs of 8 blocks, over the original's warps, and lane l's sum while lane l + 16's is built
    template <int NC> __device__ __forceinline__ static void add(const W& w, const X* x, int s, int l, Sum* a) {
        constexpr int NIT = BPR / 8;
        const int blk = order(s), j = l >> 2;
        const uint32_t s0 = (j & 1) ? w.h.y >> 16 : w.h.y & 0xffffu, s2 = (j & 1) ? w.h.z >> 16 : w.h.z & 0xffffu, s4 = (j & 1) ? w.h.w >> 16 : w.h.w & 0xffffu;
        const uint32_t sc = j < 2 ? s0 & 0x3f3fu : (s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2), m = j < 2 ? s2 & 0x3f3fu : ((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2);
        const float2 dm = __half22float2(as_half2(w.h.x));
        uint32_t v[4] = {w.l0 & 0x0f0f0f0fu, w.l1 & 0x0f0f0f0fu, (w.l0 >> 4) & 0x0f0f0f0fu, (w.l1 >> 4) & 0x0f0f0f0fu};
        if constexpr (TYPE == kQ5K) {
            const uint32_t h0 = w.h0 >> (2 * j), h1 = w.h1 >> (2 * j);
            v[0] |= (h0 << 4) & 0x10101010u; v[1] |= (h1 << 4) & 0x10101010u; v[2] |= (h0 << 3) & 0x10101010u; v[3] |= (h1 << 3) & 0x10101010u;
        }
        // a block's sums and their products by a 6-bit scale stay under 2^24: exact in FP32, as in the original's integers
        const float s_0 = f_of(kMagic + (int) (sc & 0xffu)), s_1 = f_of(kMagic + (int) (sc >> 8)), m_0 = f_of(kMagic + (int) (m & 0xffu)), m_1 = f_of(kMagic + (int) (m >> 8));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int4 u = x[c].u[blk * 16 + l]; const float2 d = x[c].d[blk * 4 + j], q = x[c].q[blk * 16 + l];
            const float p0 = f_of(STRATA_DP4A((int) v[1], u.y, STRATA_DP4A((int) v[0], u.x, kMagic))), p1 = f_of(STRATA_DP4A((int) v[3], u.w, STRATA_DP4A((int) v[2], u.z, kMagic)));
            const float sd = __fmaf_rn(d.y, p1 * s_1, __fmul_rn(d.x, p0 * s_0));
            const float sm = __fmaf_rn(d.y, q.y * m_1, __fmul_rn(d.x, q.x * m_0));
            const float t = __fmaf_rn(dm.x, sd, -__fmul_rn(dm.y, sm));
            // chains start at +0, as the original's: a lone -0 term does not survive
            a[c].it = __fadd_rn(s % NIT == 0 ? 0.0f : a[c].it, t);
            if (s % NIT == NIT - 1) a[c].v = (s / NIT) % 4 == 0 ? a[c].it : __fadd_rn(a[c].v, a[c].it);
            if (s == BPR / 2 - 1) a[c].half0 = a[c].v;
        }
    }
    __device__ __forceinline__ static float lane_sum(const Sum& a) { return __fadd_rn(a.half0, a.v); }
};

// ---- IQ4_XS, 2048 inputs: 8 lanes a row, lane sb reads the 16 bytes of its 32 values in every block
template <int BPR> struct I {
    static_assert(BPR == 8);
    static constexpr int LANES = 8, BATCH = 4, BS = 136;
    struct W { uint2 a, b, m; };
    struct X { int4 u[BPR * 16]; float d[BPR * 8]; };
    __device__ static constexpr int order(int s) { constexpr int o[8] = {0, 4, 2, 6, 1, 5, 3, 7}; return o[s]; }
    __device__ __forceinline__ static void load(W& w, const uint8_t* row, int s, int l) {
        const uint8_t* p = row + order(s) * BS;
        w.a = ld<uint2>(p + 8 + 16 * l); w.b = ld<uint2>(p + 16 + 16 * l); w.m = ld<uint2>(p);
    }
    __device__ __forceinline__ static void stage(X* x, int c, int kby, int i, const Q8Block* b) {
        reinterpret_cast<int*>(&x[c].u[kby * 2])[2 * (i & 3) + (i >> 2)] = b->q[i];   // the ints of codes 4j and 4j + 16 side by side
        if (i == 0) x[c].d[kby] = __low2float(b->ds);
    }
    struct Sum { float g, p, all; };   // a block pair, two pairs, the lane
    __device__ __forceinline__ static int2 codes(uint32_t q) {   // native_mmvq.cu iq4_table_lookup with the table as immediates
        constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
        const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
        const uint32_t a = __byte_perm(__byte_perm(t0, t1, q), __byte_perm(t2, t3, q), sel);
        const uint32_t b = __byte_perm(__byte_perm(t0, t1, q >> 16), __byte_perm(t2, t3, q >> 16), sel >> 16);
        return make_int2((int) __byte_perm(a, b, 0x6420), (int) __byte_perm(a, b, 0x7531));
    }
    template <int NC> __device__ __forceinline__ static void add(const W& w, const X* x, int s, int l, Sum* a) {
        const int kby = order(s) * 8 + l;
        const int2 v0 = codes(w.a.x), v1 = codes(w.a.y), v2 = codes(w.b.x), v3 = codes(w.b.y);
        const float dw = __low2float(as_half2(w.m.x));
        const float ls = f_of(kMagic - 32 + (int) (((w.m.y >> (4 * l)) & 0xfu) | (((w.m.x >> (16 + 2 * l)) & 3u) << 4)));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int4 u = x[c].u[kby * 2], z = x[c].u[kby * 2 + 1];
            int n = STRATA_DP4A(v0.y, u.y, STRATA_DP4A(v0.x, u.x, kMagic));   // below 2^19; times the scale below 2^24
            n = STRATA_DP4A(v1.y, u.w, STRATA_DP4A(v1.x, u.z, n));
            n = STRATA_DP4A(v2.y, z.y, STRATA_DP4A(v2.x, z.x, n));
            n = STRATA_DP4A(v3.y, z.w, STRATA_DP4A(v3.x, z.z, n));
            const float t = __fadd_rn(0.0f, __fmul_rn(__fmul_rn(dw, x[c].d[kby]), f_of(n) * ls));
            if ((s & 1) == 0) a[c].g = t;
            else {
                const float g = __fadd_rn(a[c].g, t);
                if ((s & 2) == 0) a[c].p = g;
                else { const float p = __fadd_rn(a[c].p, g); a[c].all = s < 4 ? p : __fadd_rn(a[c].all, p); }
            }
        }
    }
    __device__ __forceinline__ static float lane_sum(const Sum& a) { return a.all; }
};

template <class F, int BPR, int NC, int PER_SM>
__global__ void __launch_bounds__(THREADS, PER_SM) dense_kernel(const uint8_t* __restrict__ w, const Q8Block* __restrict__ xq, float* __restrict__ y, int n_out) {
    constexpr int LANES = F::LANES, RPW = 32 / LANES, NB = BPR / F::BATCH, B = F::BATCH;
    __shared__ __align__(16) typename F::X x[NC];
    const int tid = threadIdx.x, l = tid & (LANES - 1), sub = (tid & 31) / LANES, stride = (int) gridDim.x * WARPS * RPW;
    int row = ((int) blockIdx.x * WARPS + (tid >> 5)) * RPW + sub;
    const int64_t bytes = (int64_t) BPR * F::BS;
    typename F::W cur[B];
    if (row < n_out)
#pragma unroll
        for (int i = 0; i < B; ++i) F::load(cur[i], w + row * bytes, i, l);   // asked for before the inputs are staged
    for (int i = tid; i < NC * BPR * 64; i += THREADS) {
        const int c = i / (BPR * 64), r = i % (BPR * 64);
        F::stage(x, c, r >> 3, r & 7, xq + c * BPR * 8 + (r >> 3));
    }
    __syncthreads();
    while (row < n_out) {
        typename F::Sum a[NC];
        const int next = row + stride;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const bool last = b == NB - 1;
#pragma unroll
            for (int i = 0; i < B; ++i) F::template add<NC>(cur[i], x, b * B + i, l, a);
            if (!last || next < n_out)
#pragma unroll
                for (int i = 0; i < B; ++i) F::load(cur[i], w + (last ? next : row) * bytes, last ? i : (b + 1) * B + i, l);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float s = F::lane_sum(a[c]);
#pragma unroll
            for (int o = LANES / 2; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
            if (l == 0) y[(int64_t) c * n_out + row] = s;
        }
        row = next;
    }
}

struct Card { int sm = 0, major = 0; };
const Card& card() {
    static Card c[16];
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 16) { (void) cudaGetLastError(); static const Card none; return none; }
    if (!c[d].sm) { (void) cudaDeviceGetAttribute(&c[d].major, cudaDevAttrComputeCapabilityMajor, d); (void) cudaDeviceGetAttribute(&c[d].sm, cudaDevAttrMultiProcessorCount, d); }
    return c[d];
}
template <class F, int BPR, int NC, int PER_SM> void go(const void* w, const void* x, float* y, int n_out, cudaStream_t s) {
    constexpr int fit = int((64 << 10) / (sizeof(typename F::X) * NC)), per_sm = fit < PER_SM ? fit : PER_SM;
    const int groups = n_out / (WARPS * 32 / F::LANES), n = card().sm * per_sm;
    dense_kernel<F, BPR, NC, PER_SM><<<(unsigned) (groups < n ? groups : n), THREADS, 0, s>>>((const uint8_t*) w, (const Q8Block*) x, y, n_out);
}
// nc columns in as few launches as shared memory allows, up to 8 each.  v: 0 four blocks an SM, 1 two, -1 four where 64 registers and shared memory suffice
template <class F, int BPR> bool cols(const uint8_t* w, const uint8_t* x, float* y, int n_out, int nc, cudaStream_t s, int v) {
    constexpr int fit = int(kSmem / sizeof(typename F::X)), most = fit < 8 ? fit : 8;
    for (int c = 0; c < nc;) {
        const int n = nc - c < most ? nc - c : most;
        const uint8_t* xc = x + (size_t) c * BPR * 8 * sizeof(Q8Block); float* yc = y + (size_t) c * n_out;
#define STRATA_C(N) case N: if constexpr (N <= most) { if (v >= 0 ? v == 0 : BPR == 8 && N < 5) go<F, BPR, N, 4>(w, xc, yc, n_out, s); else go<F, BPR, N, 2>(w, xc, yc, n_out, s); } break;
        switch (n) { STRATA_C(1) STRATA_C(2) STRATA_C(3) STRATA_C(4) STRATA_C(5) STRATA_C(6) STRATA_C(7) STRATA_C(8) }
#undef STRATA_C
        c += n;
    }
    return true;
}

}  // namespace

bool dense_tu117_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMVQ_TU117");
        const bool yes = v != nullptr && v[0] == '1' && v[1] == '\0';
        if (yes) std::fprintf(stderr, "strata: STRATA_MMVQ_TU117=1: dense products by the kernels for small Turing cards (same bits as native_mmvq)\n");
        return yes;
    }();
    return on;
}
int dense_tu117_variants() { return 2; }
bool dense_tu117_supported(int type, const void* w, int n_in, int n_out, int ncols) {
    if (reinterpret_cast<uintptr_t>(w) % 16 != 0 || ncols < 1 || n_out <= 0 || n_out % 32 != 0 || card().sm == 0) return false;
    // IQ4_XS past 8 columns: native_mmvq multiplies its scales in another order there
    return (type == kQ4K && n_in == 2048) || (type == kQ5K && n_in == 4096) || (type == kIq4 && n_in == 2048 && ncols <= 8);
}
bool dense_tu117_mmvq(int type, const void* w_, const void* x_, float* y, int n_in, int n_out, int ncols, void* stream, int variant) {
    if (!dense_tu117_supported(type, w_, n_in, n_out, ncols)) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto *w = static_cast<const uint8_t*>(w_), *x = static_cast<const uint8_t*>(x_);
    if (type == kQ4K) cols<K<kQ4K, 8>, 8>(w, x, y, n_out, ncols, s, variant);
    else if (type == kQ5K) cols<K<kQ5K, 16>, 16>(w, x, y, n_out, ncols, s, variant);
    else cols<I<8>, 8>(w, x, y, n_out, ncols, s, variant);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("dense_tu117: ") + cudaGetErrorString(e));
    return true;
}
#else
bool dense_tu117_on() { return false; }
int dense_tu117_variants() { return 0; }
bool dense_tu117_supported(int, const void*, int, int, int) { return false; }
bool dense_tu117_mmvq(int, const void*, const void*, float*, int, int, int, void*, int) { return false; }
#endif

}  // namespace strata::kernels
