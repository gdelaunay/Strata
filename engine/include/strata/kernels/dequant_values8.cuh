// include/strata/kernels/dequant_values8.cuh - eight consecutive weights of a GGUF row, for kernels that read the blocks themselves.
//
// Each value is dequant_bf16.cu's `wide8` expression on the same operands (so its FP16 rounding is dequant_f16's, bit for bit);
// tests/p350/simt_gemm_parity checks it.  Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23), Q8_0 (8, plain 34-byte blocks only).
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace strata::kernels::dq {

__constant__ int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

constexpr bool values8_supported(int type) { return type == 8 || type == 12 || type == 13 || type == 14 || type == 23; }
/// Bytes of a row of `cols` values (a multiple of 256).
constexpr int64_t row_bytes(int type, int64_t cols) {
    return type == 8 ? cols / 32 * 34 : cols / 256 * (type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 136);
}

__device__ __forceinline__ float h2f(const uint8_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }   // 2-byte aligned
__device__ __forceinline__ uint2 load8(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return make_uint2((uint32_t) q[0] | ((uint32_t) q[1] << 16), (uint32_t) q[2] | ((uint32_t) q[3] << 16));
}
__device__ __forceinline__ int byte_of(uint2 v, int k) { return (int) (((k < 4 ? v.x : v.y) >> (8 * (k & 3))) & 0xFFu); }
__device__ __forceinline__ void scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

/// Values [k0, k0 + 8) of the row at `row`; k0 is a multiple of 8.  `put(i, float)` receives them.
template <int TYPE, typename Put>
__device__ __forceinline__ void values8(const uint8_t* row, int k0, Put put) {
    const int group = k0 >> 5, l0 = k0 & 31;
    if constexpr (TYPE == 8) {
        const uint8_t* b = row + (size_t) group * 34;
        const float d = h2f(b);
        const uint2 q = load8(b + 2 + l0);
#pragma unroll
        for (int k = 0; k < 8; ++k) put(k, (float) (int8_t) byte_of(q, k) * d);
    } else if constexpr (TYPE == 12 || TYPE == 13) {
        const uint8_t* b = row + (size_t) (group >> 3) * (TYPE == 12 ? 144 : 176);
        const int gi = group & 7, j64 = gi >> 1, hi = gi & 1;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint2 q = load8(b + (TYPE == 12 ? 16 : 48) + 32 * j64 + l0);
        const uint2 h = TYPE == 13 ? load8(b + 16 + l0) : make_uint2(0u, 0u);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lb = byte_of(q, k);
            int v = hi ? (lb >> 4) : (lb & 0xF);
            if constexpr (TYPE == 13) v += ((byte_of(h, k) >> gi) & 1) ? 16 : 0;
            put(k, d1 * (float) v - m1);
        }
    } else if constexpr (TYPE == 14) {
        const uint8_t* b = row + (size_t) (group >> 3) * 210;
        const int gi = group & 7, n = gi >> 2, qu = gi & 3;
        const uint2 ql = load8(b + 64 * n + ((qu & 1) ? 32 : 0) + l0), qh = load8(b + 128 + 32 * n + l0);
        const float ds = h2f(b + 208) * (float) reinterpret_cast<const int8_t*>(b + 192)[8 * n + (l0 >> 4) + 2 * qu];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lb = byte_of(ql, k), hb = byte_of(qh, k);
            put(k, ds * (float) ((((qu >= 2) ? (lb >> 4) : (lb & 0xF)) | (((hb >> (2 * qu)) & 3) << 4)) - 32));
        }
    } else {
        static_assert(TYPE == 23, "values8: no such format");
        const uint8_t* b = row + (size_t) (group >> 3) * 136;
        const int ib = group & 7;
        const uint32_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = h2f(b) * (float) (ls - 32);
        const uint2 q = load8(b + 8 + 16 * ib + (l0 & 8));   // values 0-15: the low nibbles; 16-31: the high ones
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lb = byte_of(q, k);
            put(k, dl * (float) kIq4nl[l0 >= 16 ? (lb >> 4) : (lb & 0xf)]);
        }
    }
}

}  // namespace strata::kernels::dq
