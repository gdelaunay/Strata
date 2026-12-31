// include/strata/kernels/mtp_stage.hpp - STRATA_MTP_EXPERTS_HOST=1: the draft layer's experts stay in pinned RAM, and a draft step copies the
// routed ones into a small VRAM stage, inside its graph.  The stage is a cache kept by the card (CLOCK replacement): an expert still there is not
// copied again.
#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct MtpStage {
    const uint8_t* host = nullptr;   ///< device address of the pinned experts, n_expert blobs of `bytes`
    uint8_t* stage = nullptr;        ///< `slots` blobs in VRAM
    int32_t* state = nullptr;        ///< mtp_stage_state_bytes, zero before the first step
    int64_t bytes = 0;               ///< one blob, a multiple of 16
    int slots = 0, n_expert = 0, k = 0;
};
size_t mtp_stage_state_bytes(int n_expert, int slots, int k);
/// grp_ptr[0 .. counts[0]) are addresses inside `host`; afterwards they point into the stage, which holds those blobs.  Three launches at most.
void mtp_stage_fetch(const MtpStage& s, unsigned long long* grp_ptr, const int32_t* counts, void* stream);
/// Steps, blobs asked for and blobs copied so far.
struct MtpStageStats { int64_t steps = 0, asked = 0, copied = 0; };
MtpStageStats mtp_stage_stats(const MtpStage& s);

}  // namespace strata::kernels
