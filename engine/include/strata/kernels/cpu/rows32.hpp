// include/strata/kernels/cpu/rows32.hpp - i-quant expert rows on the card's activations (STRATA_PF_LM_CPU).
//
// The decode's CPU rows take ggml's Q8_K activations, one scale for 256 values.  The card's int8 prompt kernels (i8_expert.cuh) have one for 32: finer.  An expert
// that moves from the card to the CPU keeps the card's activations here: the same codes, the same FP32 scales, exact integer sums inside a scale's 32 values.  Only the
// order of the FP32 additions differs.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// 256 activations: the codes, and their eight scales twice each in the order the VBMI rows add them (rows32.cpp, kPlace).
struct alignas(64) Act32 {
    int8_t q[256];
    float d[16];
};

/// n (a multiple of 256) floats: q = roundf(x 127 / amax), d = 1 / (127 / amax) per 32 values, as i8_quantize_kernel.
void act32_quant(const float* x, int n, Act32* a);
/// Whether this CPU has rows for this weight type here: the VBMI kernel where the CPU runs it (checked once a type), the plain AVX2 ones on a CPU without AVX-512.
bool rows32_ok(int ggml_type);
/// out[t][r] = w_r . a[t] for the `rows` rows from w, nt <= 8 tokens.
void rows32(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const Act32* const* a, int nt, float* const* out, int rows);

}  // namespace strata::kernels::cpu
