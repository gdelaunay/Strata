// Dense decode GEMVs written for RDNA2 (rdna2_mmvq.cu): Q4_K 12, Q5_K 13, Q6_K 14, IQ4_XS 23, n_in 2048 / 4096, 2..8 columns.
#pragma once

namespace strata::kernels {

/// STRATA_RDNA2_MMVQ=1: native_mmvq's output, bit for bit, from one wave per 1 or 2 rows (STRATA_RDNA2_MMVQ_ROWS).
/// Returns false (nothing launched) when off or for another type, shape or column count.
bool rdna2_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
/// Benchmarks and tests: the rows a wave for every later call, 0 = off, -1 = the environment.
void rdna2_mmvq_tune(int rows);

}  // namespace strata::kernels
