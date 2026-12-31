// include/strata/kernels/vexp_tu117.hpp - the decode's experts held on the card, for small Turing cards without tensor cores (TU117), off by default.
//
// STRATA_VEXP_TU117=1: native_expert_grouped's call for Qwen4's experts (2048 x 512, the i-quant pairs), windows of 1 to 12 tokens, in two launches (one more for each 4 tokens past 4).
// Same blobs, same arithmetic, same addition trees: every output has native_expert_grouped's bits.
#pragma once

#include "strata/kernels/iq_kernels.hpp"

#include <cstdint>

namespace strata::kernels {

bool vexp_tu117_on();   // the flag, on a CUDA card
bool vexp_tu117_supported(const NativeExpertLayout& L, int64_t cap_groups, int64_t cap_entries);
/// native_expert_grouped's arguments.  `null_hits`, `null_mapped`: device addresses of its null-expert counter and of the pointer to the host's copy
/// (may be nullptr).  False: nothing launched.
bool vexp_tu117(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                unsigned* null_hits = nullptr, unsigned** null_mapped = nullptr);

}  // namespace strata::kernels
