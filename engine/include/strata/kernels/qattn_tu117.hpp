// include/strata/kernels/qattn_tu117.hpp - the decode's QSA attention over INT8 pools, for small Turing cards without tensor cores (TU117), off by default.
//
// STRATA_QATTN_TU117=1: qsa_decode_attn_batch's two launches (the chunks' partials, their merge) for 8 query heads a KV head of 256 dimensions.
// Same operations on the same operands in the same order as attn_chunk_q8_v3_kernel and attn_merge_kernel: the output has their bits.
#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"

namespace strata::kernels {

bool qattn_tu117_on();   // the flag, on a CUDA card
/// qsa_decode_attn_batch's arguments.  False, nothing launched: another geometry, another KV format, a selection over 32,768 cells.
bool qattn_tu117(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                 float* attn, int64_t n_q, void* stream);

}  // namespace strata::kernels
