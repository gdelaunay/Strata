// src/core/split_helper.cpp - see include/strata/core/split_helper.hpp.
#include "strata/core/split_helper.hpp"

#include "strata/core/on_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <exception>

namespace strata::core {
namespace {

constexpr int kMaxEntries = 256;   // peer_plan's bound
struct Plan {
    unsigned long long ptr[kMaxEntries];
    int32_t start[kMaxEntries + 1];
    int32_t count[4];
    int32_t dst[kMaxEntries];
    int32_t tok[kMaxEntries];
    int32_t out_row[kMaxEntries];
};

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("split helper: ") + what + ": " + cudaGetErrorString(e);
    (void) cudaGetLastError();
    return false;
}

}  // namespace

bool SplitHelper::open(int device, int64_t lb, int64_t le, int64_t n_expert, int k, int max_t, const int32_t* d_help_res,
                       const uint8_t* cache_base, const uint64_t* slot_off, int64_t n_slots, std::string& err) {
    close();
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native) { err = "split helper: only native packs"; return false; }
    if ((int64_t) max_t * k > kMaxEntries) { err = "split helper: the window is too wide"; return false; }
    if (d_help_res == nullptr || cache_base == nullptr || slot_off == nullptr || n_slots <= 0) { err = "split helper: no expert cache"; return false; }
    int64_t ff = 0;
    for (int64_t l = lb; l < le; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        if (f.had_gu || f.had_d) { err = "split helper: Hadamard packs are not supported"; return false; }
        ff = std::max<int64_t>(ff, f.n_ff);
    }
    const int64_t H = lay.fmt[(size_t) lb].n_embd;
    const OnDevice on(device);
    device_ = device;
    lb_ = lb; le_ = le; n_expert_ = n_expert; k_ = k; max_t_ = max_t;
    cap_ = (int64_t) max_t * k;
    d_help_res_ = d_help_res;
    cache_base_ = cache_base;
    const size_t steps = (size_t) (le - lb) * 2;
    static_assert(sizeof(uint64_t) == sizeof(unsigned long long));
    const bool ok =
        ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err) &&
        ck(cudaMalloc((void**) &d_slot_off_, (size_t) n_slots * 8), "slot offsets", err) &&
        ck(cudaMemcpy(d_slot_off_, slot_off, (size_t) n_slots * 8, cudaMemcpyHostToDevice), "slot offsets", err) &&
        ck(cudaMalloc(&d_plan_, sizeof(Plan)), "plan", err) &&
        ck(cudaMalloc(&d_q8_, (size_t) max_t * (size_t) (H / 32) * 36), "activations", err) &&
        ck(cudaMalloc(&d_scratch_, strata::kernels::native_expert_scratch_bytes(cap_, ff)), "scratch", err) &&
        ck(cudaMalloc((void**) &d_out_, (size_t) cap_ * (size_t) H * sizeof(float)), "rows", err) &&
        ck(cudaMalloc((void**) &d_done_, steps * sizeof(int)), "counters", err) &&
        ck(cudaMemset(d_done_, 0, steps * sizeof(int)), "counters", err);
    if (!ok) close();
    return ok;
}

bool SplitHelper::bind(const uint32_t* h_seq, const float* h_x, const int32_t* h_ids, float* h_ymiss, uint32_t* h_flag, std::string& err) {
    if (!valid() || h_seq == nullptr || h_x == nullptr || h_ids == nullptr || h_ymiss == nullptr || h_flag == nullptr) {
        err = "split helper: bind";
        return false;
    }
    const OnDevice on(device_);
    return ck(cudaHostGetDevicePointer((void**) &m_seq_, (void*) h_seq, 0), "doorbell", err) &&
           ck(cudaHostGetDevicePointer((void**) &m_x_, (void*) h_x, 0), "input rows", err) &&
           ck(cudaHostGetDevicePointer((void**) &m_ids_, (void*) h_ids, 0), "ids", err) &&
           ck(cudaHostGetDevicePointer((void**) &m_ymiss_, (void*) h_ymiss, 0), "result rows", err) &&
           ck(cudaHostGetDevicePointer((void**) &m_flag_, (void*) h_flag, 0), "flag", err);
}

bool SplitHelper::record(int T, int G, std::string& err) {
    namespace k = strata::kernels;
    const auto& lay = k::cpu::expert_layout();
    const cudaStream_t s = stream_;
    Plan* const pl = (Plan*) d_plan_;
    const int split = (T + 1) / 2;
    for (int64_t step = 0; step < (le_ - lb_) * G; ++step) {
        const int64_t l = lb_ + step / G;
        const int grp = (int) (step % G);
        const uint32_t ring = (uint32_t) step + 1;   // the owner's: one per layer and group
        const int tb = grp == 0 ? 0 : split, n = G == 1 ? T : grp == 0 ? split : T - split;
        const auto& f = lay.fmt[(size_t) l];
        const int64_t H = f.n_embd;
        k::wait_flag_ge(m_seq_, ring, s);
        k::peer_plan(m_ids_ + (size_t) tb * k_, n * k_, k_, d_help_res_ + (size_t) l * (size_t) n_expert_, (int) n_expert_,
                     cache_base_, d_slot_off_, (long long) lay.blob_bytes(l), pl->ptr, pl->start, pl->count, pl->dst, pl->tok, pl->out_row, s);
        k::quantize_q8_1_rows(m_x_ + (size_t) tb * H, n, H, d_q8_, s);
        const auto L = k::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        k::native_expert_grouped(L, pl->ptr, pl->start, pl->count, pl->dst, pl->tok, cap_, cap_, d_q8_, d_scratch_, d_out_, s);
        k::scatter_rows_and_signal_fixed_f32(d_out_, m_ymiss_ + (size_t) tb * k_ * H, pl->out_row, pl->count + 1, (int64_t) n * k_, H,
                                             d_done_ + step, s, m_flag_, ring);
    }
    const cudaError_t e = cudaGetLastError();
    return ck(e, "record", err);
}

bool SplitHelper::launch(int T, int G, std::string& err) {
    if (!valid() || m_flag_ == nullptr || T < 1 || T > max_t_ || G < 1 || G > 2) { err = "split helper: launch arguments"; return false; }
    const OnDevice on(device_);
    cudaGraphExec_t& x = exec_[T * 4 + G];
    if (x == nullptr) {
        if (!ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "begin capture", err)) return false;
        std::string rerr;
        bool ok = true;
        try { ok = record(T, G, rerr); } catch (const std::exception& e) { ok = false; rerr = std::string("split helper: ") + e.what(); }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(stream_, &graph);
        if (!ok || ce != cudaSuccess) {
            if (graph != nullptr) cudaGraphDestroy(graph);
            (void) cudaGetLastError();
            err = ok ? std::string("split helper: end capture: ") + cudaGetErrorString(ce) : rerr;
            return false;
        }
        const cudaError_t ie = cudaGraphInstantiate(&x, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (!ck(ie, "instantiate", err)) { x = nullptr; return false; }
    }
    if (!ck(cudaGraphLaunch(x, stream_), "launch", err)) return false;
    (void) cudaStreamQuery(stream_);   // hand the window to the GPU now (WDDM batches a stream's work until a driver call)
    return true;
}

void SplitHelper::close() {
    if (device_ < 0) return;
    const OnDevice on(device_);
    if (stream_ != nullptr) (void) cudaStreamSynchronize(stream_);
    for (auto& [key, x] : exec_)
        if (x != nullptr) cudaGraphExecDestroy(x);
    exec_.clear();
    for (void* p : {(void*) d_slot_off_, d_plan_, d_q8_, d_scratch_, (void*) d_out_, (void*) d_done_})
        if (p != nullptr) cudaFree(p);
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
    (void) cudaGetLastError();
    d_slot_off_ = nullptr; d_plan_ = d_q8_ = d_scratch_ = nullptr; d_out_ = nullptr; d_done_ = nullptr; stream_ = nullptr;
    m_seq_ = nullptr; m_x_ = nullptr; m_ids_ = nullptr; m_ymiss_ = nullptr; m_flag_ = nullptr;
    device_ = -1;
}

}  // namespace strata::core
