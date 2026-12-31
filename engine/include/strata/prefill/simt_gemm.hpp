// include/strata/prefill/simt_gemm.hpp - the prompt path's dense products on cards without tensor cores (TU117: T1000, T600, GTX 16).
//
// cuBLAS's 16-bit products and the engine's mma kernels are written for tensor cores.  A TU117 answers "compute capability 7.5" and has
// none: its prompt projections run at ~10 % of the card's FP32 rate.  This kernel uses plain FP32 multiply-adds: same weights, same
// activations, FP32 sums, every output adding its products in ascending k with one rounding each.
//
//   STRATA_SIMT_DENSE=0 (default)  off, the original path
//                    =1            cublasSgemm on FP32 copies
//                    =2            this kernel on the dequantized FP16 weight
//                    =3            this kernel reading the quantized blocks where it can (no FP16 copy of the weight)
//   STRATA_SIMT_VARIANT=0|1|2      where operands are widened to FP32 (simt_gemm.cu); same bits, different speed
#pragma once

#include <cstdint>

namespace strata::prefill::simt {

/// How a matrix is stored: a ggml type id (>= 0: quantized blocks) or one of these.
inline constexpr int kF16 = -1, kBf16 = -2;

/// STRATA_SIMT_PARTS: which products take the kernel in modes 2 and 3 (a mask; all by default) - one route at a time in tests.
inline constexpr int kDense = 1, kBf16Products = 2, kF16Products = 4;   // GGUF weights | BF16 weights | FP16 weights (experts)
int parts();
int dense_mode();
int variant();
void set_variant(int v);   ///< tests and bench; -1: STRATA_SIMT_VARIANT
void set_narrow(bool on);  ///< tests and bench: false sends products of one to four outputs through the general kernel too (same bits)
uint64_t launches();       ///< products run by this kernel: the proof of which path ran

/// Y[T, N] (row stride ldy, 0 = N) = X[T, K] . W[N, K]^T.  False: nothing launched (no kernel for these formats or this shape).
bool gemm(int x_kind, const uint16_t* X, int w_kind, const void* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream);

/// STRATA_SIMT_CHECK=1 (diagnostic, slow): the caller runs each product by the original path too and hands both here; one line on stderr the
/// first time a shape is seen and whenever its largest relative distance grows.
bool check_on();
void check(const char* route, const float* ours, const float* original, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream);

/// n FP16 values to FP32.
void widen_f16(const uint16_t* in, float* out, int64_t n, void* stream);
/// y[i] += x[i], n values.
void add_to(const float* x, float* y, int64_t n, void* stream);

}  // namespace strata::prefill::simt
