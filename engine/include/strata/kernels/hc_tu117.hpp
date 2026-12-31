// include/strata/kernels/hc_tu117.hpp - the Q8_0 hyper-connection read for small Turing cards without tensor cores (TU117), off by default.
//
// STRATA_HC_TU117=1: replaces the two kernels of fused_gr_read_multi's Q8_0 read on Qwen4's shape (2048 values, 4 streams, rank 256), 1 to 8 tokens (a
// wider window is read in slices).  The matrices are rearranged in place at load into STRATA_HC_SOA128_SM75's layout, +0 MiB; the prompt's dequantization
// knows it.  Same arithmetic, same addition order: every output has gr_down_q8_kernel's and gr_up_q8_kernel's bits.
#pragma once

#include "strata/kernels/fused_gr.hpp"

namespace strata::kernels {

bool hc_tu117_on();   // the flag, on a CUDA card
bool hc_tu117_supported(const FusedGrArgs* a, int n_tok);
/// q8_down and q8_up are rearranged (fused_gr_hc_soa128_repack_inplace).  `scratch`: fused_gr_read_multi's; the down pass writes it, the up pass reads it.
void hc_tu117_down(const FusedGrArgs* a, int n_tok, float* scratch, void* stream);
void hc_tu117_up(const FusedGrArgs* a, int n_tok, float* scratch, void* stream);

}  // namespace strata::kernels
