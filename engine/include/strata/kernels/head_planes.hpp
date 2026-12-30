// include/strata/kernels/head_planes.hpp - the output head read in two passes on wave32 RDNA2 cards (STRATA_HEAD_PLANES=1,
// src/kernels/cuda/head_planes_rdna2.cu).
//
// The verify window reads the whole Q6_K head (six bits a weight) to use its best rows only: the sampler's chain starts with
// top_k, 64 rows at most.  The blocks are rearranged in place so that the three high bits come first; the first pass reads
// those, and a row whose score plus 7 standard deviations of the missing bits stays under the K-th best is done.  The others
// are computed exactly, from all six bits, with the floats of native_mmvq.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kHeadPlanesMaxT = 8;    // columns a launch; more run eight at a time
constexpr int kHeadPlanesMaxK = 192;  // exact rows guaranteed a column

/// A Q6_K head of 2048 columns and a multiple of 32 rows, on a build that has the kernels.
bool head_planes_supported(int ggml_type, int n_in, int n_out);

/// Rearranges the GGUF blocks of `weights` in place, 32 rows at a time (a few MiB of temporary memory; waits).  False: nothing done.
bool head_planes_pack(void* weights, int n_in, int n_out, void* stream);

/// Device scratch of head_planes_top.
size_t head_planes_scratch_bytes(int n_out);

/// logits[t, 0..n_out): the exact scores, bit for bit native_mmvq's, of at least the `*k` best rows of each of the `ncols`
/// columns; every other row holds a value below them.  `k` (1 .. kHeadPlanesMaxK) is read by the device when the kernels run.
void head_planes_top(const void* packed, const void* x_q8_1, float* logits, int n_in, int n_out, int ncols, const int32_t* k, void* scratch,
                     void* stream);

/// Every row exact.
void head_planes_full(const void* packed, const void* x_q8_1, float* logits, int n_in, int n_out, int ncols, void* stream);

}  // namespace strata::kernels
