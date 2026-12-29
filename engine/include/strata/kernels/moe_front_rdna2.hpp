// STRATA_FUSE_LAUNCHES=2: what a decode window's expert half computes ahead of its resident experts, in three launches
// (moe_front_rdna2.cu).
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Rows of the window: n (2..8).  Q8_0 shared expert, 2048 wide, 512 hidden; 256 experts, top k.
struct MoeFront {
    int n, k;
    const float* x;                      ///< (n, 2048)
    const void* xq;                      ///< x's q8_1 blocks
    const uint16_t *w_router, *w_gate;   ///< BF16 (256, 2048) and (1, 2048)
    float *logits, *gate_logit;          ///< (n, 256), (n)
    const void *sh_gate, *sh_up, *sh_down;
    float *gate, *up;                    ///< (n, 512)
    void* sh_xq;                         ///< the shared expert's hidden rows as q8_1 blocks
    float* shared;                       ///< (n, 2048), before its gate
    int* ids;                            ///< (n, k)
    float* weights;
    /// doorbell_hits_plan's
    float* x_out;
    int32_t* ids_out;
    uint32_t* seq;
    const int32_t* res;
    const uint8_t* cache_base;
    const unsigned long long* slot_off;
    long long blob;
    int32_t* plan;
    long long capx;
    bool mark;
};
/// The router's product with the shared gate, the top k, the doorbell with the hits plan and the shared expert: seven launches
/// in three, every output bitwise its own launch's.  Returns false (nothing launched) for a window it does not cover.
bool moe_front_rdna2(const MoeFront& f, void* stream);

}  // namespace strata::kernels
