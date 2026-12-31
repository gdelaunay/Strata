// include/strata/kernels/cpu/iq_vbmi.hpp - the i-quant expert rows of iq_avx512.hpp with the grid lookups done by byte permutes (AVX-512 VBMI),
// for Intel client cores (Ice Lake, Tiger Lake, Rocket Lake), where a gather is slow.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// The CPU runs iq_vbmi.cpp: AVX-512 F/BW/DQ/VL, VNNI, VBMI and GFNI.
bool iqv_cpu_ok() noexcept;
/// IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), n a multiple of 256.
bool iqv_supported(int ggml_type) noexcept;
/// out[t][r] = w_r . a[t], rows [r0, r1), 1..8 tokens.  `wide` false: ggml-cpu's AVX2 dot bit for bit (iq512x_rows); true: iq512_rows' sums bit for bit.
void iqv_rows(int ggml_type, bool wide, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1);

/// The same rows on activations with a scale per 32 values (rows32.hpp): exact integer sums inside a scale, FP32 additions between them.  1..8 tokens.
struct Act32;
void iqv_rows32(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const Act32* const* act, int nt, float* const* out, int rows);

}  // namespace strata::kernels::cpu
