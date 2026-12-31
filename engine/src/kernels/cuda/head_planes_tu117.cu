// The two-pass output head (head_planes.hpp) for cards whose head read is bounded by VRAM bandwidth and that have no tensor cores (TU117).
//
// Layout: chunks of 128 rows (215,040 bytes), each
//   N  128 x 1024 B  high nibbles (q >> 2): row, half j (blocks 4j..4j+3), lane, block: one 16-byte load a lane
//   S  128 x  128 B  scales: row, lane group (lane / 4), block, i
//   D  128 x   16 B  d (fp16) of the 8 blocks
//   L1 128 x  256 B  bit 1: row, lane, block (a byte: the lane's 8 weights)
//   L0 128 x  256 B  bit 0, the same
// A lane holds in each block the 8 weights lane `iqs` of native_q6_k_mmvq_kernel reads (i = 0: ql's low nibbles, i = 1: its high ones).
#include "strata/kernels/head_planes.hpp"

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && !defined(STRATA_GPU_METAL)

#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int kIn = 2048, kBlocks = 8, kRowBytes = 1680;
constexpr int kChunkRows = 128, kChunkBytes = kChunkRows * kRowBytes;
constexpr int kOffS = kChunkRows * 1024, kOffD = kOffS + kChunkRows * 128, kOffL1 = kOffD + kChunkRows * 16, kOffL0 = kOffL1 + kChunkRows * 256;
constexpr int kPackChunks = 16;         // chunks rearranged at a time
constexpr int kSeeds = 256;             // rows computed whole to set the threshold
constexpr int kFallbackWindows = 16;    // how many windows take the full product after one that kept too many rows

struct Q6Block { uint8_t ql[128], qh[64]; int8_t scales[16]; uint16_t d; };
static_assert(sizeof(Q6Block) == 210, "Q6_K block");
struct XBlock { uint16_t d, s; int8_t qs[32]; };
static_assert(sizeof(XBlock) == 36, "q8_1 block");

struct State {
    int k, skip, cols, pad;
    unsigned w1, w0;                    // this window's rows of the second pass and of the third
    long long two_pass, full, fallback, rows_bit1, rows_exact;
    float thr[kHeadPlanesMaxT];
};
// one activation column, in the order the lanes read it
struct Col {
    int2 u[kBlocks][32];                // the 4 + 4 activations of a lane
    float2 d[kBlocks][4];               // their two block scales, by lane / 8
    float2 a[kBlocks][32];              // scale * sum |activation|
    float norm[kBlocks];                // the block's Euclidean norm
};
struct Cand { float v; int row; };

struct Scratch {
    State* st;
    Col* x;
    Cand* cand;                         // the best row of each 32, by column
    __half* rho;                        // norm of the bits the first pass leaves out: row, block (rounded up)
};
std::size_t al(std::size_t n) { return (n + 255) / 256 * 256; }
std::size_t lay(void* base, int n_out, Scratch* s) {
    auto* p = static_cast<uint8_t*>(base);
    std::size_t at = 0;
    const auto take = [&](std::size_t n) { uint8_t* r = p + at; at += al(n); return r; };
    Scratch v;
    v.st = reinterpret_cast<State*>(take(sizeof(State)));
    v.x = reinterpret_cast<Col*>(take(sizeof(Col) * kHeadPlanesMaxT));
    v.cand = reinterpret_cast<Cand*>(take(sizeof(Cand) * kHeadPlanesMaxT * std::size_t(n_out / 32)));
    v.rho = reinterpret_cast<__half*>(take(sizeof(__half) * std::size_t(n_out) * kBlocks));
    if (s) *s = v;
    return at;
}

__device__ __forceinline__ float sum32(float x) {   // native_mmvq's warp_sum
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__device__ __forceinline__ float h2f(unsigned h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ unsigned comp(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// the exact float of an int in [-2^22, 2^22], without the quarter-rate conversion
__device__ __forceinline__ float i2f(int p) { return __int_as_float(p + 0x4B400000) - 12582912.0f; }
__device__ __forceinline__ int bits4(unsigned n) { return int(((n & 15u) * 0x00204081u) & 0x01010101u); }   // 4 bits -> 4 bytes

// the share of the rows reaching the second pass above which the full product is faster (measured on a P620)
__device__ __forceinline__ float max_kept(int cols) { return cols == 1 ? 0.18f : cols == 2 ? 0.10f : cols == 3 ? 0.06f : 0.03f; }

struct RowScale {                       // a row's scales and d, for this lane
    uint4 s, d;
    __device__ __forceinline__ RowScale(const uint8_t* __restrict__ ch, int r, int lane) {
        s = *reinterpret_cast<const uint4*>(ch + kOffS + r * 128 + (lane >> 2) * 16);
        d = *reinterpret_cast<const uint4*>(ch + kOffD + r * 16);
    }
    __device__ __forceinline__ int sc(int k, int i) const { return int(comp(s, k >> 1) << (24 - 8 * (2 * (k & 1) + i))) >> 24; }
    __device__ __forceinline__ float dw(int k) const { return h2f((comp(d, k >> 1) >> (16 * (k & 1))) & 0xffffu); }
};
struct RowHigh {
    uint4 n[2];
    __device__ __forceinline__ RowHigh(const uint8_t* __restrict__ ch, int r, int lane) {
        const auto* p = reinterpret_cast<const uint4*>(ch + r * 1024 + lane * 16);
        n[0] = p[0];
        n[1] = p[32];
    }
    __device__ __forceinline__ unsigned at(int k) const { return comp(n[k >> 2], k & 3); }
};
__device__ __forceinline__ uint2 row_bit(const uint8_t* __restrict__ ch, int off, int r, int lane) {
    return *reinterpret_cast<const uint2*>(ch + off + r * 256 + lane * 8);
}
__device__ __forceinline__ unsigned lane_bits(const uint2& v, int k) { return ((k < 4 ? v.x : v.y) >> (8 * (k & 3))) & 255u; }

template <int NC>
struct XRegs {                          // the lane's activations, held in registers for all the rows of a warp
    int2 u[NC][kBlocks];
    float2 d[NC][kBlocks];
    __device__ __forceinline__ XRegs(const Col* __restrict__ x, int lane) {
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int k = 0; k < kBlocks; ++k) { u[c][k] = x[c].u[k][lane]; d[c][k] = x[c].d[k][lane >> 3]; }
    }
};

// A row's scores, bit for bit native_q6_k_mmvq_kernel's: its four warps hold blocks (v, v + 4), their lanes are summed in warp order, then across lanes.
template <int NC>
__device__ __forceinline__ void exact_row(const uint8_t* __restrict__ ch, int r, int lane, const XRegs<NC>& x, float (&out)[NC]) {
    const RowScale rs(ch, r, lane);
    const RowHigh hi(ch, r, lane);
    const uint2 b1 = row_bit(ch, kOffL1, r, lane), b0 = row_bit(ch, kOffL0, r, lane);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        float t[NC];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k = v + 4 * h;
            const unsigned n = hi.at(k), l1 = lane_bits(b1, k), l0 = lane_bits(b0, k);
            const float dw = rs.dw(k);
            int q[2], sc[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {   // q - 32 = 4 (n - 8) + 2 b1 + b0
                const unsigned four = i == 0 ? (n << 2) & 0x3c3c3c3cu : (n >> 2) & 0x3c3c3c3cu;
                q[i] = int(((four | unsigned(bits4(l1 >> (4 * i)) << 1) | unsigned(bits4(l0 >> (4 * i)))) + 0x60606060u) ^ 0x80808080u);
                sc[i] = rs.sc(k, i);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int2 u = x.u[c][k];
                const float2 d = x.d[c][k];
                float s = fmaf(d.x, i2f(STRATA_DP4A(q[0], u.x, 0) * sc[0]), 0.0f);
                s = fmaf(d.y, i2f(STRATA_DP4A(q[1], u.y, 0) * sc[1]), s);
                t[c] = fmaf(dw, s, h == 0 ? 0.0f : t[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) out[c] = v == 0 ? t[c] : out[c] + t[c];
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) out[c] = sum32(out[c]);
}

// Sum over blocks of |left out| * |x|, in every lane.
__device__ __forceinline__ float margin(const __half* __restrict__ rho, int row, int lane, float xn) {
    float m = __half2float(rho[row * kBlocks + (lane & 7)]) * xn;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m += __shfl_xor_sync(0xffffffffu, m, o);
    return m;
}
// Above 1 by far more than the FP32 rounding of the scores the bounds compare: at most 16 roundings a chain on terms whose absolute sum is at most 64 times
// the margin (|q - 32| <= 32, |bits left out - their centre| >= 1/2), 6.1e-5 of it a chain.
constexpr float kSlack = 1.001f;

__global__ void pack_kernel(const Q6Block* __restrict__ src, uint8_t* __restrict__ dst, __half* __restrict__ rho, int row0) {
    const int lane = threadIdx.x, base = blockIdx.x * kChunkRows;
    uint8_t* const ch = dst + std::size_t(blockIdx.x) * kChunkBytes;
    for (int r = threadIdx.y * 32; r < int(threadIdx.y) * 32 + 32; ++r) {
        for (int k = 0; k < kBlocks; ++k) {
            const Q6Block& b = src[std::size_t(base + r) * kBlocks + k];
            const auto* ql = b.ql + 4 * lane;
            const auto* qh = b.qh + 4 * (8 * (lane / 16) + lane % 8);
            unsigned vl = 0, vh = 0;
            for (int j = 0; j < 4; ++j) { vl |= unsigned(ql[j]) << (8 * j); vh |= unsigned(qh[j]) << (8 * j); }
            vh >>= 2 * ((lane % 16) / 8);
            unsigned nib = 0, l1 = 0, l0 = 0;
            int v = 0;
            for (int i = 0; i < 2; ++i) {
                const int sc = b.scales[8 * (lane / 16) + (lane % 16) / 4 + 4 * i];
                int e = 0;
                for (int j = 0; j < 4; ++j) {
                    const unsigned q = ((vl >> (8 * j + 4 * i)) & 15u) | (((vh >> (8 * j + 4 * i)) & 3u) << 4);
                    nib |= (q >> 2) << (8 * j + 4 * i);
                    l1 |= ((q >> 1) & 1u) << (4 * i + j);
                    l0 |= (q & 1u) << (4 * i + j);
                    const int o = 2 * int(q & 3u) - 3;
                    e += o * o;
                }
                v += sc * sc * e;
                if ((lane & 3) == 0) ch[kOffS + r * 128 + (lane >> 2) * 16 + 2 * k + i] = uint8_t(sc);
            }
            reinterpret_cast<unsigned*>(ch + r * 1024 + (k >> 2) * 512 + lane * 16)[k & 3] = nib;
            ch[kOffL1 + r * 256 + lane * 8 + k] = uint8_t(l1);
            ch[kOffL0 + r * 256 + lane * 8 + k] = uint8_t(l0);
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) {
                reinterpret_cast<uint16_t*>(ch + kOffD + r * 16)[k] = b.d;
                rho[std::size_t(row0 + base + r) * kBlocks + k] = __float2half_ru(0.5f * fabsf(h2f(b.d)) * sqrtf(float(v)));
            }
        }
    }
}

// The activations in the lanes' order; with `two`, the window's mode and the previous one's counters.
__global__ void begin_kernel(const XBlock* __restrict__ x, Col* __restrict__ out, State* st, const int32_t* host_k, int n_out, int ncols, bool two) {
    const int lane = threadIdx.x, c = blockIdx.x;
    Col& col = out[c];
    x += c * (kIn / 32);
#pragma unroll
    for (int k = 0; k < kBlocks; ++k) {
        const XBlock* b = x + 8 * k + 4 * (lane / 16) + (lane % 16) / 8;
        int2 u;
        float2 d, a;
        u.x = reinterpret_cast<const int*>(b[0].qs)[lane % 8];
        u.y = reinterpret_cast<const int*>(b[2].qs)[lane % 8];
        d.x = h2f(b[0].d);
        d.y = h2f(b[2].d);
        const auto mag = [](int v) { const unsigned s = (unsigned(v) >> 7) & 0x01010101u; return STRATA_DP4A(int((unsigned(v) ^ (s * 255u)) + s), 0x01010101, 0); };
        a.x = fabsf(d.x) * float(mag(u.x));   // the activations are in [-127, 127]
        a.y = fabsf(d.y) * float(mag(u.y));
        col.u[k][lane] = u;
        if ((lane & 7) == 0) col.d[k][lane >> 3] = d;
        col.a[k][lane] = a;
        const float e = sum32(d.x * d.x * float(STRATA_DP4A(u.x, u.x, 0)) + d.y * d.y * float(STRATA_DP4A(u.y, u.y, 0)));
        if (lane == 0) col.norm[k] = sqrtf(e);
    }
    if (c != 0 || lane != 0) return;
    if (!two) { st->full += 1; return; }
    if (st->k != 0) {
        st->rows_bit1 += st->w1;
        st->rows_exact += st->w0;
        if (float(st->w1 + st->w0) > max_kept(st->cols) * float(st->cols) * float(n_out)) st->skip = kFallbackWindows;
    }
    st->w1 = st->w0 = 0;
    int k = *host_k;
    if (k <= 0) { k = 0; st->full += 1; }
    else if (st->skip > 0) { k = 0; st->skip -= 1; st->fallback += 1; }
    else st->two_pass += 1;
    st->k = k;
    st->cols = ncols;
}

// Pass 1: every row's score with the two low bits at their centre, and the bound it cannot exceed.
template <int NC>
__global__ void __launch_bounds__(128) bound_kernel(const uint8_t* __restrict__ w, const Col* __restrict__ x, const __half* __restrict__ rho,
                                                    const State* st, float* __restrict__ y, Cand* __restrict__ cand, int n_out) {
    if (st->k == 0) return;
    const int lane = threadIdx.x, group = blockIdx.x * 4 + threadIdx.y;
    const uint8_t* const ch = w + std::size_t(blockIdx.x) * kChunkBytes;
    const XRegs<NC> xr(x, lane);
    float xn[NC], up[NC], mid[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) xn[c] = x[c].norm[lane & 7];
    for (int i = 0; i < 32; ++i) {
        const int r = threadIdx.y * 32 + i;
        const RowScale rs(ch, r, lane);
        const RowHigh hi(ch, r, lane);
        float t[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) t[c] = 0.0f;
#pragma unroll
        for (int k = 0; k < kBlocks; ++k) {   // 2 (4 (n - 8) + 1.5) = 8 n - 61
            const unsigned n = hi.at(k);
            const int q0 = int((((n << 3) & 0x78787878u) + 0x43434343u) ^ 0x80808080u);
            const int q1 = int((((n >> 1) & 0x78787878u) + 0x43434343u) ^ 0x80808080u);
            const int s0 = rs.sc(k, 0), s1 = rs.sc(k, 1);
            const float dw = rs.dw(k);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int2 u = xr.u[c][k];
                const float2 d = xr.d[c][k];
                t[c] = fmaf(dw, fmaf(d.y, i2f(STRATA_DP4A(q1, u.y, 0) * s1), d.x * i2f(STRATA_DP4A(q0, u.x, 0) * s0)), t[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = 0.5f * sum32(t[c]);
            const float m = margin(rho, int(blockIdx.x) * kChunkRows + r, lane, xn[c]);
            if (lane == i) { mid[c] = s; up[c] = s + kSlack * m; }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        y[std::size_t(c) * n_out + group * 32 + lane] = up[c];
        float v = mid[c];
        int row = group * 32 + lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int row2 = __shfl_xor_sync(0xffffffffu, row, o);
            if (v2 > v) { v = v2; row = row2; }
        }
        if (lane == 0) cand[std::size_t(c) * (n_out / 32) + group] = {v, row};
    }
}

// The threshold: the k-th best of 256 distinct rows computed whole, so at most the k-th best of all.
__global__ void __launch_bounds__(kSeeds) seed_kernel(const uint8_t* __restrict__ w, const Col* __restrict__ x, State* st, const Cand* __restrict__ cand, int n_out) {
    const int k = st->k;
    if (k == 0) return;
    __shared__ float e[kSeeds];
    __shared__ float thr;
    const int lane = threadIdx.x, tid = threadIdx.y * 32 + lane, c = blockIdx.x, groups = n_out / 32;
    cand += std::size_t(c) * groups;
    float best = -INFINITY;
    int row = -1;
    for (int g = tid; g < groups; g += kSeeds) {
        const Cand q = cand[g];
        if (row < 0 || q.v > best) { best = q.v; row = q.row; }
    }
    const XRegs<1> xr(x + c, lane);
    float mine = -INFINITY;
    for (int i = 0; i < 32; ++i) {
        const int r = __shfl_sync(0xffffffffu, row, i);
        if (r < 0) continue;
        float v[1];
        exact_row<1>(w + std::size_t(r / kChunkRows) * kChunkBytes, r % kChunkRows, lane, xr, v);
        if (lane == i) mine = v[0];
    }
    e[tid] = mine;
    if (tid == 0) thr = -INFINITY;
    __syncthreads();
    int gt = 0, ge = 0;
    bool nan = false;
    for (int i = 0; i < kSeeds; ++i) {
        gt += e[i] > mine;
        ge += e[i] >= mine;
        nan = nan || e[i] != e[i];
    }
    if (!nan && gt < k && k <= ge) thr = mine;   // every thread that passes holds the same value
    __syncthreads();
    if (tid == 0) st->thr[c] = thr;
}

// Pass 2 on the rows whose bound reaches the threshold (bit 1, a third of the margin or less), pass 3 on those still in reach.
__global__ void __launch_bounds__(128) refine_kernel(const uint8_t* __restrict__ w, const Col* __restrict__ x, const __half* __restrict__ rho, State* st,
                                                     float* __restrict__ y, int n_out) {
    if (st->k == 0) return;
    const int lane = threadIdx.x, c = blockIdx.y;
    const float thr = st->thr[c];
    float* const at = y + std::size_t(c) * n_out + std::size_t(blockIdx.x) * kChunkRows + threadIdx.y * 32 + lane;
    const float up = *at;
    unsigned todo = __ballot_sync(0xffffffffu, !(up < thr));
    if (todo == 0) return;
    const bool mine = (todo >> lane) & 1u;
    const unsigned n1 = __popc(todo);
    unsigned n0 = 0;
    const uint8_t* const ch = w + std::size_t(blockIdx.x) * kChunkBytes;
    x += c;
    const XRegs<1> xr(x, lane);
    const float xn = x->norm[lane & 7];
    float val = up;
    while (todo != 0) {
        const int i = __ffs(todo) - 1, r = threadIdx.y * 32 + i;
        todo &= todo - 1;
        const RowScale rs(ch, r, lane);
        const uint2 b1 = row_bit(ch, kOffL1, r, lane);
        float delta = 0.0f, left = 0.0f;
#pragma unroll
        for (int k = 0; k < kBlocks; ++k) {   // the centre moves from 1.5 to 2 b1 + 0.5
            const unsigned l1 = lane_bits(b1, k);
            const int q0 = ((bits4(l1) << 1) + 0x7f7f7f7f) ^ int(0x80808080u), q1 = ((bits4(l1 >> 4) << 1) + 0x7f7f7f7f) ^ int(0x80808080u);
            const int s0 = rs.sc(k, 0), s1 = rs.sc(k, 1);
            const float dw = rs.dw(k);
            const float2 a = x->a[k][lane];
            delta = fmaf(dw, fmaf(xr.d[0][k].y, i2f(STRATA_DP4A(q1, xr.u[0][k].y, 0) * s1), xr.d[0][k].x * i2f(STRATA_DP4A(q0, xr.u[0][k].x, 0) * s0)), delta);
            left = fmaf(fabsf(dw), float(abs(s0)) * a.x + float(abs(s1)) * a.y, left);
        }
        const float m = margin(rho, int(blockIdx.x) * kChunkRows + r, lane, xn);
        const float b = (__shfl_sync(0xffffffffu, up, i) - kSlack * m) + sum32(delta) + 0.5f * kSlack * sum32(left) + 1e-6f * m;   // (m: the rounding of `up`, which `left` may not cover)
        float v = b;
        if (__ballot_sync(0xffffffffu, !(b < thr)) != 0) {
            float e[1];
            exact_row<1>(ch, r, lane, xr, e);
            v = e[0];
            ++n0;
        }
        if (lane == i) val = v;
    }
    if (mine) *at = val;
    if (lane == 0) {
        atomicAdd(&st->w1, n1);
        if (n0 != 0) atomicAdd(&st->w0, n0);
    }
}

// Every row whole.  With `cond`, only in the windows whose mode asks for it.
template <int NC>
__global__ void __launch_bounds__(128) full_kernel(const uint8_t* __restrict__ w, const Col* __restrict__ x, const State* st, float* __restrict__ y, int n_out, bool cond) {
    if (cond && st->k != 0) return;
    const int lane = threadIdx.x;
    const uint8_t* const ch = w + std::size_t(blockIdx.x) * kChunkBytes;
    const XRegs<NC> xr(x, lane);
    float val[NC];
    for (int i = 0; i < 32; ++i) {
        float v[NC];
        exact_row<NC>(ch, threadIdx.y * 32 + i, lane, xr, v);
        if (lane == i) {
#pragma unroll
            for (int c = 0; c < NC; ++c) val[c] = v[c];
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) y[std::size_t(c) * n_out + std::size_t(blockIdx.x) * kChunkRows + threadIdx.y * 32 + lane] = val[c];
}

void ck() {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("head planes: ") + cudaGetErrorString(e));
}
template <class F>
void with_cols(int nc, F&& f) {
    switch (nc) {
    case 1: f(std::integral_constant<int, 1>{}); break;
    case 2: f(std::integral_constant<int, 2>{}); break;
    case 3: f(std::integral_constant<int, 3>{}); break;
    default: f(std::integral_constant<int, 4>{}); break;
    }
}
void launch_bound(const uint8_t* w, const Scratch& s, float* y, int n_out, int nc, cudaStream_t st) {
    with_cols(nc, [&](auto n) { bound_kernel<decltype(n)::value><<<n_out / kChunkRows, dim3(32, 4), 0, st>>>(w, s.x, s.rho, s.st, y, s.cand, n_out); });
}
void launch_full(const uint8_t* w, const Scratch& s, float* y, int n_out, int nc, bool cond, cudaStream_t st) {
    with_cols(nc, [&](auto n) { full_kernel<decltype(n)::value><<<n_out / kChunkRows, dim3(32, 4), 0, st>>>(w, s.x, s.st, y, n_out, cond); });
}

}  // namespace

bool head_planes_supported(int ggml_type, int n_in, int n_out) { return ggml_type == 14 && n_in == kIn && n_out > 0 && n_out % kChunkRows == 0; }

std::size_t head_planes_scratch_bytes(int n_out) { return lay(nullptr, n_out, nullptr); }

bool head_planes_pack(void* weights, int n_in, int n_out, void* scratch, void* stream) {
    if (!head_planes_supported(14, n_in, n_out)) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    Scratch s;
    lay(scratch, n_out, &s);
    void* tmp = nullptr;
    if (cudaMalloc(&tmp, std::size_t(kPackChunks) * kChunkBytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaMemsetAsync(s.st, 0, sizeof(State), st);
    const int chunks = n_out / kChunkRows;
    for (int c = 0; c < chunks; c += kPackChunks) {
        const int n = chunks - c < kPackChunks ? chunks - c : kPackChunks;
        auto* const at = static_cast<uint8_t*>(weights) + std::size_t(c) * kChunkBytes;
        cudaMemcpyAsync(tmp, at, std::size_t(n) * kChunkBytes, cudaMemcpyDeviceToDevice, st);
        pack_kernel<<<n, dim3(32, 4), 0, st>>>(static_cast<const Q6Block*>(tmp), at, s.rho, c * kChunkRows);
    }
    const cudaError_t e = cudaStreamSynchronize(st);
    cudaFree(tmp);
    if (e != cudaSuccess) throw std::runtime_error(std::string("head planes: ") + cudaGetErrorString(e));
    ck();
    return true;
}

void head_planes_top(const void* packed, const void* x_q8_1, float* logits, int n_out, int ncols, const int32_t* k, void* scratch, void* stream) {
    if (ncols < 1 || ncols > kHeadPlanesMaxT) throw std::invalid_argument("head planes: a two-pass read takes 1 to 4 columns");
    const auto* w = static_cast<const uint8_t*>(packed);
    const auto st = static_cast<cudaStream_t>(stream);
    Scratch s;
    lay(scratch, n_out, &s);
    begin_kernel<<<ncols, 32, 0, st>>>(static_cast<const XBlock*>(x_q8_1), s.x, s.st, k, n_out, ncols, true);
    launch_bound(w, s, logits, n_out, ncols, st);
    seed_kernel<<<ncols, dim3(32, kSeeds / 32), 0, st>>>(w, s.x, s.st, s.cand, n_out);
    refine_kernel<<<dim3(n_out / kChunkRows, ncols), dim3(32, 4), 0, st>>>(w, s.x, s.rho, s.st, logits, n_out);
    launch_full(w, s, logits, n_out, ncols, true, st);
    ck();
}

void head_planes_full(const void* packed, const void* x_q8_1, float* logits, int n_out, int ncols, void* scratch, void* stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    Scratch s;
    lay(scratch, n_out, &s);
    for (int c = 0; c < ncols; c += kHeadPlanesMaxT) {   // 4 columns already keep the arithmetic busy: a wider read is slower than several
        const int n = ncols - c < kHeadPlanesMaxT ? ncols - c : kHeadPlanesMaxT;
        begin_kernel<<<n, 32, 0, st>>>(static_cast<const XBlock*>(x_q8_1) + std::size_t(c) * (kIn / 32), s.x, s.st, nullptr, n_out, n, false);
        launch_full(static_cast<const uint8_t*>(packed), s, logits + std::size_t(c) * n_out, n_out, n, false, st);
    }
    ck();
}

HeadPlanesStats head_planes_stats(const void* scratch) {
    State s;
    if (cudaMemcpy(&s, scratch, sizeof s, cudaMemcpyDeviceToHost) != cudaSuccess) { (void) cudaGetLastError(); return {}; }
    HeadPlanesStats r;
    r.two_pass = s.two_pass;
    r.full = s.full;
    r.fallback = s.fallback;
    r.rows_bit1 = s.rows_bit1 + (s.k != 0 ? s.w1 : 0);
    r.rows_exact = s.rows_exact + (s.k != 0 ? s.w0 : 0);
    return r;
}

}  // namespace strata::kernels

#else   // not CUDA

namespace strata::kernels {
bool head_planes_supported(int, int, int) { return false; }
std::size_t head_planes_scratch_bytes(int) { return 0; }
bool head_planes_pack(void*, int, int, void*, void*) { return false; }
void head_planes_top(const void*, const void*, float*, int, int, const int32_t*, void*, void*) {}
void head_planes_full(const void*, const void*, float*, int, int, void*, void*) {}
HeadPlanesStats head_planes_stats(const void*) { return {}; }
}  // namespace strata::kernels

#endif
