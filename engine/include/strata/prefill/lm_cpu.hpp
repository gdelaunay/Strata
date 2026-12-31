// include/strata/prefill/lm_cpu.hpp - the CPU's part of the layer-major prompt read (STRATA_PF_LM_CPU).
//
// Layer-major runs a layer as "every sub-chunk's attention half, then every expert", all on the card: the CPU pool sleeps from end to end.  Here it computes the
// routed experts of the super-chunk's first X tokens.  Their inputs are ready as soon as their sub-chunk's attention half is done, and their sums are needed only at
// the next layer's hyper-connection write, so the pool works through nearly the whole layer while the card does the other tokens' experts.
//
// The arithmetic is the card's int8 prompt kernels' (rows32.hpp): same weights, same int8 activations with a scale per 32 values, FP32 sums in route order.  Only the
// order of the additions differs.
//
//   STRATA_PF_LM_CPU=0 (default)  off
//                   =1            X follows the measured speeds, layer after layer (the sums' placement then changes from run to run, as with STRATA_PREFILL_CPU_SHARE)
//                   =N (>= 2)     the first N tokens of every super-chunk, in every layer (reproducible)
//   STRATA_PF_LM_CPU_CHECK=1      (diagnostic, slow) the card computes those tokens too and its sums are the ones used; one line a layer on how far the CPU's are
#pragma once

#include "strata/kernels/cpu/native_expert.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace strata::core { class ExpertSource; }
namespace strata::kernels::cpu { class ExpertPool; }

namespace strata::prefill {

class LmCpu {
public:
    static int64_t asked();                          ///< STRATA_PF_LM_CPU
    static bool checking();                          ///< STRATA_PF_LM_CPU_CHECK
    LmCpu(kernels::cpu::ExpertPool* pool, int device);
    ~LmCpu();
    /// The buffers for super-chunks of `tokens` tokens in at most `subs` sub-chunks; false (nothing kept) when the RAM cannot be pinned.
    bool reserve(int64_t tokens, int subs);
    /// Layer l starts: how many of the super-chunk's first tokens the CPU takes in it (0: none; an expert format or a blob it cannot read).
    int64_t begin_layer(int64_t l, int64_t tokens, int n_expert, const kernels::cpu::NativeFmt& f, core::ExpertSource* src);
    /// Sub-chunk c's attention half is on `cs`: its first n rows (from row t0 of the super-chunk) go to the CPU.  `x` [n, n_embd] is read back, then holds the sums
    /// on their way up: nothing else may write it before collect().  `acc`: the rows collect() will add to (read when checking).
    bool submit(int c, int64_t t0, int64_t n, float* x, const int32_t* ids, const float* w, const float* acc, void* cs, std::string& err);
    /// Before `acc` is read for sub-chunk c: waits for what submit(c) started and adds it.  Nothing when nothing was submitted.
    bool collect(int c, float* acc, void* cs, std::string& err);
    void drain();                                    ///< waits for everything submitted and forgets it (an early return)
    std::string report();                            ///< one line on what the CPU did since the last report
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::prefill
