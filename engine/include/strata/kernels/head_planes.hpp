#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// STRATA_HEAD_PLANES=1 (CUDA, Q6_K, 2048 columns): the output head read in two passes.
///
/// The rows are rearranged in place (same bytes): the 4 high bits of every weight, the scales and d first (1168 of a row's 1680 bytes), then bit 1, then
/// bit 0.  A window reads the first part of every row, which gives its score to within a PROVEN margin (Cauchy-Schwarz per block of 256 weights, on the
/// norm of the bits left out, plus the FP32 rounding of both sums); the rows that can still reach the k best read bit 1, and those left are computed whole,
/// with native_mmvq's arithmetic.  After it a column's k best rows, ties included, hold native_mmvq's bits, and every other row a value strictly below them.
constexpr int kHeadPlanesMaxT = 4;     ///< columns of one read; past it the arithmetic, not the bytes, sets the time: wider windows take the full product, 4 columns at a time
constexpr int kHeadPlanesMaxK = 192;

struct HeadPlanesStats {
    int64_t two_pass = 0;     ///< windows read in two passes
    int64_t full = 0;         ///< windows whose request needs every logit
    int64_t fallback = 0;     ///< windows computed whole because the previous ones kept too many rows
    int64_t rows_bit1 = 0;    ///< (row, column) pairs that read bit 1
    int64_t rows_exact = 0;   ///< of these, computed whole
};

bool head_planes_supported(int ggml_type, int n_in, int n_out);
/// Device bytes `head_planes_pack` and the reads need beside the weights.
std::size_t head_planes_scratch_bytes(int n_out);
/// Rearranges the rows in place and fills `scratch`; synchronous.  False: no memory for the temporary (3.3 MiB), nothing changed.
bool head_planes_pack(void* weights, int n_in, int n_out, void* scratch, void* stream);
/// ncols <= kHeadPlanesMaxT.  `k` is a device-visible int read when the kernels run (the launches can be captured in a graph): the rows to leave exact in each
/// column, or 0 for the full product, every row native_mmvq's, in one read.
void head_planes_top(const void* packed, const void* x_q8_1, float* logits, int n_out, int ncols, const int32_t* k, void* scratch, void* stream);
/// Every row native_mmvq's, any ncols.
void head_planes_full(const void* packed, const void* x_q8_1, float* logits, int n_out, int ncols, void* scratch, void* stream);
/// Synchronous read of the counters.
HeadPlanesStats head_planes_stats(const void* scratch);

}  // namespace strata::kernels
