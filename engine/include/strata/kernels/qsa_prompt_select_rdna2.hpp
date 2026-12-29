// include/strata/kernels/qsa_prompt_select_rdna2.hpp - STRATA_PSELECT_RDNA2: the prompt's QSA block selection on gfx103x.
//
// The usual path scores every (query, block) pair in FP32, writes the scores and reads them back in a radix top-k.  Here:
//   1. the layer's pooled keys and the queries are quantized to INT8 with their norms and residual norms;
//   2. every 4th to 32nd block gives each query a cut-off guess theta, a little below its last selected block;
//   3. an INT8 GEMM (v_dot4) keeps, one bit a block, those whose score's upper bound reaches theta;
//   4. those are scored in FP32 as block_scores_simt2_kernel does (the fma chain over the 128 dimensions, then the
//      relu sum over the heads) and the top-k rule of block_topk_kernel is applied to them.
// A block left out in 3 scores below theta, so when the exact cut-off is at or above theta the selection is the one
// over all blocks.  A query where it is not, or with too many candidates, is flagged and redone over all blocks on the card.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

/// STRATA_PSELECT_RDNA2: 0 (default) off; 1 on from 28,672 tokens, where the usual path runs the same FP32 sums; N > 1 on
/// from N tokens (below 28,672 the usual path adds in another order, so near-ties can differ).
int64_t pselect_rdna2_min_blocks();   ///< -1: off

/// The selected cells of all `nq` queries into `ids` [nq, cap].  `active`: the last query's n_bid + 1.  `scratch`: any
/// device memory of the caller.  False: nothing launched (another card, the scratch is too small, or too many queries
/// were redone on an earlier call); the caller runs the usual path.
bool qsa_prompt_select_rdna2(const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq, int64_t active,
                             int64_t cap, const QsaShapes& s, int32_t* ids, void* scratch, uint64_t scratch_bytes,
                             void* stream);
/// The same on any card, for qsa_prompt_select_rdna2_bench; `redone`: a device int, the number of flagged queries.
bool qsa_prompt_select_rdna2_any_arch(const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq, int64_t active,
                                      int64_t cap, const QsaShapes& s, int32_t* ids, void* scratch, uint64_t scratch_bytes,
                                      void* stream, int32_t* redone);

}  // namespace strata::kernels
