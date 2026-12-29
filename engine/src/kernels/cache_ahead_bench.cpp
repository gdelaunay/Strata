// src/kernels/cache_ahead_bench.cpp - what STRATA_CACHE_AHEAD can give on this card (GPU, no model, about ten seconds).
//
//   cache_ahead_bench [--device N] [--windows W] [--layers L] [--blocks B] [--split F]
//   1. do kernels of two streams run at the same time?  (no: the option can only do nothing)
//   2. how fast is a read of memory just read, against memory read long ago?
//   3. a window of layers shaped like the decode's (the reads and the idle gaps of a 24 + 16 split at 3 tokens), without and with
//      the read-ahead kernel, alternated
//   exit 0: done; 77: no GPU
#include "strata/kernels/cache_ahead.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace sk = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "cache_ahead_bench: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
void ck(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "cache_ahead_bench: %s failed\n", what);
    std::exit(2);
}
double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
    int device = 0, windows = 60, layers = 16, blocks = 8;
    float split = 0.5f;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--device")) device = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--windows")) windows = std::max(4, std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--layers")) layers = std::max(2, std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--blocks")) blocks = std::max(1, std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--split")) split = (float) std::atof(argv[i + 1]);
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || device >= devices) { std::puts("SKIP: no such GPU"); return 77; }
    ck(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "properties");
    std::printf("%s: %d layers, %d windows, %d blocks, split %.2f\n", prop.name, layers, windows, blocks, split);

    cudaStream_t main_s = nullptr, side_s = nullptr;
    ck(cudaStreamCreateWithFlags(&main_s, cudaStreamNonBlocking), "stream");
    ck(cudaStreamCreateWithFlags(&side_s, cudaStreamNonBlocking), "stream");
    uint32_t *h = nullptr, *d = nullptr, *sink = nullptr;   // h[0]: the doorbell; h[16], h[32]: the meeting; h[48], h[64]: its results
    ck(cudaHostAlloc((void**) &h, 512, cudaHostAllocMapped), "host words");
    ck(cudaHostGetDevicePointer((void**) &d, h, 0), "host words");
    ck(cudaMalloc((void**) &sink, 64), "sink");
    std::memset(h, 0, 512);

    // 1. the two kernels answer each other 200 times: about a microsecond a turn side by side, far more when the driver alternates them
    ck(sk::cache_ahead_bench_meet(d + 16, d + 32, 300000.0f, d + 48, main_s), "meet");
    (void) cudaStreamQuery(main_s);
    ck(sk::cache_ahead_bench_meet(d + 32, d + 16, 300000.0f, d + 64, side_s), "meet");
    (void) cudaStreamQuery(side_s);
    ck(cudaStreamSynchronize(main_s), "meet");
    ck(cudaStreamSynchronize(side_s), "meet");
    const double turn_us = h[48] != 0 && h[64] != 0 ? (double) std::max(h[48], h[64]) / 1e3 : 0.0;
    const bool both = turn_us > 0.0 && turn_us < 20.0;
    if (turn_us > 0.0) std::printf("two streams at the same time: %s (%.1f us an exchange)\n", both ? "yes" : "NO, by turns", turn_us);
    else std::printf("two streams at the same time: NO\n");

    // the reads of a layer, MiB, in order, and the idle time after each, us (T = 3, the split's profile: about half the time)
    struct Part { double mib, idle_us; bool ahead, second; };
    const std::vector<Part> shape = {
        {4.25, 12.0, true, false},    // attention-side hyper-connection
        {11.0, 12.0, true, false},    // qkv
        {5.5, 25.0, true, false},     // gate, then the recurrence
        {5.5, 5.0, true, true},       // output
        {4.25, 12.0, true, true},     // FFN-side hyper-connection
        {1.0, 25.0, true, true},      // router, plan
        {4.0, 15.0, true, true},      // shared expert
        {22.0, 20.0, false, false},   // routed experts: not known ahead
    };
    const size_t ring_after = 5;
    std::vector<std::vector<char*>> mem((size_t) layers);
    for (auto& l : mem)
        for (const Part& p : shape) {
            char* q = nullptr;
            ck(cudaMalloc((void**) &q, (size_t) (p.mib * 1048576.0)), "cudaMalloc");
            ck(cudaMemset(q, 1, (size_t) (p.mib * 1048576.0)), "cudaMemset");
            l.push_back(q);
        }
    const auto read_us = [&](const std::vector<std::pair<char*, uint64_t>>& v, int reps) {   // us a buffer, streamed
        ck(cudaStreamSynchronize(main_s), "read");
        const double t0 = now_us();
        for (int r = 0; r < reps; ++r)
            for (const auto& [p, b] : v) ck(sk::cache_ahead_bench_read(p, b, sink, main_s), "read");
        ck(cudaStreamSynchronize(main_s), "read");
        return (now_us() - t0) / ((double) reps * (double) v.size());
    };

    // 2. the 11 MiB buffers of every layer in turn (never in the cache), then one of them again and again
    {
        const uint64_t b = (uint64_t) (shape[1].mib * 1048576.0);
        std::vector<std::pair<char*, uint64_t>> all, one{{mem[0][1], b}};
        for (auto& l : mem) all.push_back({l[1], b});
        (void) read_us(all, 4);
        const double cold = read_us(all, 40), warm = read_us(one, 40 * layers);
        std::printf("read of %.1f MiB: %.1f us cold (%.0f GB/s), %.1f us just read (%.0f GB/s)\n", shape[1].mib, cold,
                    (double) b / cold / 1e3, warm, (double) b / warm / 1e3);
    }

    // 3. the window
    std::vector<sk::CacheAheadStep> steps((size_t) layers);
    for (int l = 0; l < layers; ++l)
        for (size_t k = 0; k < shape.size(); ++k)
            if (shape[k].ahead) (shape[k].second ? steps[(size_t) l].second : steps[(size_t) l].first).push_back({mem[(size_t) l][k], (uint64_t) (shape[k].mib * 1048576.0)});
    sk::CacheAheadPlan plan;
    ck(sk::cache_ahead_build(steps, plan), "plan");
    plan.blocks = blocks;
    plan.split = split;
    std::vector<double> t[2];
    for (int w = 0; w < 2 * windows; ++w) {
        const int on = w & 1;
        *(volatile uint32_t*) h = 0;
        const double t0 = now_us();
        if (on) {
            ck(sk::cache_ahead_launch(plan, d, 1, side_s), "read-ahead");
            (void) cudaStreamQuery(side_s);
        }
        for (int l = 0; l < layers; ++l)
            for (size_t k = 0; k < shape.size(); ++k) {
                ck(sk::cache_ahead_bench_read(mem[(size_t) l][k], (uint64_t) (shape[k].mib * 1048576.0), sink, main_s), "window");
                ck(sk::cache_ahead_bench_ring(d, k == ring_after ? (uint32_t) (l + 1) : 0u, (float) shape[k].idle_us, main_s), "window");
            }
        ck(cudaStreamSynchronize(main_s), "window");
        if (w >= 4) t[on].push_back(now_us() - t0);
        ck(cudaStreamSynchronize(side_s), "read-ahead");
    }
    const double a = median(t[0]), b = median(t[1]);
    std::printf("layers read ahead: %u, passed too soon: %u, windows given up: %u\n", plan.counts[1], plan.counts[2], plan.counts[3]);
    std::printf("window of %d layers: %.0f us without, %.0f us with the read-ahead: %+.1f %% (%+.1f us a layer)\n", layers, a, b,
                100.0 * (b - a) / a, (b - a) / layers);
    std::printf("%s\n", !both ? "VERDICT: no overlap on this runtime, do not use STRATA_CACHE_AHEAD"
                      : b < 0.985 * a ? "VERDICT: worth a run with STRATA_CACHE_AHEAD=1" : "VERDICT: no gain here, do not use STRATA_CACHE_AHEAD");
    return 0;
}
