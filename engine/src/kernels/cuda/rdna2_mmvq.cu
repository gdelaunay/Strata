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
#include "strata/kernels/rdna2_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "rdna2_mmvq.cuh"

namespace strata::kernels {

#if !defined(STRATA_HIP_GFX906)
namespace {

template <int FMT, int NC, int R, int NB>
__launch_bounds__(WAVES * 32)
__global__ void rdna2_mmvq_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, float* __restrict__ y, int n_out) {
    rdna2_mmvq_block<FMT, NC, R, NB>((int) blockIdx.x, w, x, y, n_out);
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
