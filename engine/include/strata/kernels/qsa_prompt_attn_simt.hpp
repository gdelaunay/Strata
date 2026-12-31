// include/strata/kernels/qsa_prompt_attn_simt.hpp - the prompt path's QSA attention on cards without tensor cores (TU117: T1000, T600,
// GTX 16), int8 K/V.
//
// qsa_prompt_attn_batch runs m16n8k8 MMAs on any "compute capability 7.5" card; a TU117 has no tensor cores and runs them at ~4 % of its
// FP32 rate (5.7 s of a 46 s prompt on a T1000).  The kernels here are plain FP32 and give, bit for bit, what the engine's own FP32 path
// gives (qsa_decode_attn_batch: what STRATA_PROMPT_ATTN_OLD=1 runs) - see qsa_prompt_attn_simt.cu; bench/p350/qsa_attn_bench checks it.
//
//   STRATA_SIMT_ATTN=0 (default) off; =1 on
//   STRATA_SIMT_ATTN_VARIANT=0|1|2  same bits, different speed: 0 codes scaled without the conversion unit, 1 with it, 2 more cells ahead
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels {

bool simt_attn_on();             ///< STRATA_SIMT_ATTN, read once
uint64_t simt_attn_launches();   ///< prompt chunks served by these kernels: the proof of which path ran
void simt_attn_set_variant(int v);   ///< tests and bench; -1: STRATA_SIMT_ATTN_VARIANT

enum class SimtAttnPhase { kBoth, kScores, kValues };   ///< the bench times the two kernels apart

/// qsa_decode_attn_batch's output for all `n_q` queries in one call.  `scratch` / `scratch_floats`: the caller's attention scratch.
/// False: not applicable (geometry, KV format, scratch too small); nothing was launched.
bool qsa_prompt_attn_simt(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                          const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q, void* stream,
                          SimtAttnPhase phase = SimtAttnPhase::kBoth);

}  // namespace strata::kernels
