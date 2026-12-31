// include/strata/kernels/dense_tu117.hpp - the decode's dense products for small Turing cards without tensor cores (TU117), off by default.
//
// STRATA_MMVQ_TU117=1: Q4_K and IQ4_XS matrices of 2048 inputs, Q5_K ones of 4096.  Same GGUF blocks, same arithmetic and same addition tree as
// native_mmvq's exact layout: every output has its bits, at every width.
#pragma once

namespace strata::kernels {

bool dense_tu117_on();   // the flag, on a CUDA card
bool dense_tu117_supported(int ggml_type, const void* weights, int n_in, int n_out, int ncols);
/// `x_q8_1`: ncols columns of native_quantize_q8_1.  `variant` -1: the default for the type and width.  False: nothing launched.
bool dense_tu117_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream, int variant = -1);
int dense_tu117_variants();

}  // namespace strata::kernels
