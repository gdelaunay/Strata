// include/strata/core/split_helper.hpp - STRATA_SPLIT_HELP: on a two-card layer split, the card whose turn it is not computes part of
// the running stage's experts.
//
// A verify window visits the stages in turn, so one card always waits.  Each card's expert cache keeps, in the slots the prompt path
// borrows anyway, experts of the OTHER stage's layers.  The running card (the owner) publishes each layer's routed ids and MoE input
// in mapped host memory (its doorbell, unchanged); the helping card runs its own captured graph beside it: it waits on that doorbell,
// computes the routed experts it holds with the kernels of the owner's hit path, writes their rows where the CPU pool would have
// written them, and raises a flag of its own.  The owner reads those rows with the CPU's, after both flags.  Every expert is computed
// by the same kernel from the same input on the same architecture, so the window's values are the ones of a run where the owner
// holds the expert itself.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <string>

namespace strata::core {

class SplitHelper {
public:
    SplitHelper() = default;
    ~SplitHelper() { close(); }
    SplitHelper(const SplitHelper&) = delete;
    SplitHelper& operator=(const SplitHelper&) = delete;

    /// Scratch on `device` (the card that helps) for windows of up to `max_t` rows over the layers [lb, le) of the other card.
    /// `d_help_res` [n_layers * n_expert] on `device`: the slot of (layer, expert) in this card's cache, or -1.
    bool open(int device, int64_t lb, int64_t le, int64_t n_expert, int k, int max_t, const int32_t* d_help_res,
              const uint8_t* cache_base, const uint64_t* slot_off, int64_t n_slots, std::string& err);
    /// The owner's mapped words and rows (its verifier's; allocated portable).
    bool bind(const uint32_t* h_seq, const float* h_x, const int32_t* h_ids, float* h_ymiss, uint32_t* h_flag, std::string& err);
    /// Queues the window's work: the graph for (T, G) is captured at its first use.  Before the owner's launch, after its doorbell
    /// and this helper's flag were reset.
    bool launch(int T, int G, std::string& err);
    void close();

    bool valid() const { return device_ >= 0; }
    int device() const { return device_; }
    cudaStream_t stream() const { return stream_; }

private:
    bool record(int T, int G, std::string& err);

    int device_ = -1;
    int64_t lb_ = 0, le_ = 0, n_expert_ = 0;
    int k_ = 0, max_t_ = 0;
    int64_t cap_ = 0;                       ///< entries of a layer's window: max_t * k
    const int32_t* d_help_res_ = nullptr;
    const uint8_t* cache_base_ = nullptr;
    unsigned long long* d_slot_off_ = nullptr;
    void* d_plan_ = nullptr;
    void* d_q8_ = nullptr;
    void* d_scratch_ = nullptr;
    float* d_out_ = nullptr;
    int* d_done_ = nullptr;                 ///< scatter_rows_and_signal_fixed_f32's block counters, one per step
    const uint32_t* m_seq_ = nullptr;       // the owner's mapped memory, as this card addresses it
    const float* m_x_ = nullptr;
    const int32_t* m_ids_ = nullptr;
    float* m_ymiss_ = nullptr;
    uint32_t* m_flag_ = nullptr;
    cudaStream_t stream_ = nullptr;
    std::map<int, cudaGraphExec_t> exec_;   ///< by T * 4 + G
};

}  // namespace strata::core
