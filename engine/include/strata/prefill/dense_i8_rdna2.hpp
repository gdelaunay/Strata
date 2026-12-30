// include/strata/prefill/dense_i8_rdna2.hpp - STRATA_PF_DENSE_I8=1: a prompt chunk's product with a quantized dense weight in
// INT8 on wave32 RDNA2 cards (src/prefill/dense_i8_rdna2.cu).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill {

/// The flag, 0 on a build without the kernels.  Off by default: the prompt's activations are then rounded to INT8, as the
/// decode path rounds them, instead of FP16.  2: the hyper-connections' down and up too, where STRATA_HC_Q8 keeps them as Q8_0 only.
/// 3: with the write, the norm and the inject before them in one kernel, the up and the mix in another (gr_write_image, gr_upmix_i8).
int dense_i8_rdna2_level();
/// The formats (Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0) and shapes covered.
bool dense_i8_rdna2_takes(int ggml_type, int64_t T, int64_t N, int64_t K);
/// Tokens whose quantized activations fit in `bytes`: a multiple of 64, 0 when none.
int64_t dense_i8_rdna2_tokens(size_t bytes, int64_t K);

/// The q8_1 blocks of X[T, K] (FP16, or BF16; row stride ldx), the values native_quantize_q8_1 gives, laid out for the product.
void dense_i8_rdna2_quantize(const uint16_t* X, int64_t ldx, void* image, int64_t T, int64_t K, void* stream, bool bf16 = false);
/// Y[T, N] = X . W^T.  FP32, row stride ldy; `half_out`: FP16 from the start of each FP32 row.
void dense_i8_rdna2_product(const void* image, int ggml_type, const void* W, float* Y, int64_t T, int64_t N, int64_t K,
                            int64_t ldy, bool half_out, void* stream);

}  // namespace strata::prefill
