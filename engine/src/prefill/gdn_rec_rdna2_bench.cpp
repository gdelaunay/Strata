// src/prefill/gdn_rec_rdna2_bench.cpp - STRATA_GDN_RDNA2's recurrence against the prompt's usual one, bitwise and timed, on
// random inputs (GPU, no model).
//
//   gdn_rec_rdna2_bench [--device N] [--t TOKENS] [--reps R]
//   exit 0: every state and output is bit-identical; 1: a difference; 77: no GPU or a build without the kernel
#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace sp = strata::prefill;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "gdn_rec_rdna2_bench: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
float* dalloc(size_t n) {
    float* p = nullptr;
    ck(cudaMalloc((void**) &p, n * 4 + 256), "cudaMalloc");
    return p;
}
void put(float* d, const std::vector<float>& h) { ck(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "upload"); }
std::vector<float> get(const float* d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost), "read");
    return h;
}
size_t differ(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], 4) != 0;
    return n;
}
}  // namespace

int main(int argc, char** argv) {
    int device = 0, reps = 5;
    int64_t t = 4096;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--device")) device = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--t")) t = std::max(64, std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--reps")) reps = std::max(1, std::atoi(argv[i + 1]));
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || device >= devices) { std::puts("SKIP: no such GPU"); return 77; }
    ck(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "properties");
    const auto& g = strata::core::kCompiledGeometry;
    const size_t S = (size_t) g.ssm_state_size, HK = (size_t) g.ssm_k_heads, HV = (size_t) g.ssm_v_heads, C = (size_t) g.ssm_conv_channels;
    std::printf("device %d: %s, %zu value heads x %zu\n", device, prop.name, HV, S);

    // the inputs' scales are the layer's: l2-normalized q and k rows, decays just below 1, small update rates
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h((size_t) t * C), gate((size_t) t * HV), beta(gate.size()), s0(S * HV * S);
    for (size_t i = 0; i < h.size(); ++i) h[i] = nd(rng) * (i % C < 2 * HK * S ? 0.0884f : 1.0f);
    for (auto& x : gate) x = -std::fabs(nd(rng)) * 0.05f;
    for (auto& x : beta) x = 0.5f + 0.2f * std::tanh(nd(rng));
    for (auto& x : s0) x = 0.1f * nd(rng);
    float *dh = dalloc(h.size()), *dg = dalloc(gate.size()), *db = dalloc(beta.size()), *ds = dalloc(s0.size()), *dy = dalloc((size_t) t * HV * S);
    put(dh, h); put(dg, gate); put(db, beta);
    const auto run = [&](bool fast, int64_t n) {
        if (!fast) { sp::gdn_recurrence_state_only(ds, dh, dg, db, dy, n, nullptr); return true; }
        return sp::gdn_recurrence_rdna2_any_arch(ds, dh, dg, db, dy, n, nullptr);
    };
    int failed = 0;
    for (int64_t n : {(int64_t) 1, (int64_t) 2, (int64_t) 3, (int64_t) 5, (int64_t) 64, (int64_t) 127, t}) {
        std::vector<float> st[2], y[2];
        for (int f = 0; f < 2; ++f) {
            put(ds, s0);
            ck(cudaMemset(dy, 0x7F, (size_t) t * HV * S * 4), "fill");
            if (!run(f == 1, n)) { std::puts("SKIP: this build has no such kernel"); return 77; }
            ck(cudaDeviceSynchronize(), "run");
            st[f] = get(ds, s0.size());
            y[f] = get(dy, (size_t) t * HV * S);
        }
        const size_t a = differ(st[0], st[1]), b = differ(y[0], y[1]);
        std::printf("  %5lld tokens: state %zu, output %zu values differ%s\n", (long long) n, a, b, a + b ? "  <-- DIFFERENT" : "");
        failed += a + b != 0;
    }
    double ms[2] = {1e30, 1e30};
    for (int r = 0; r < reps; ++r)
        for (int f = 0; f < 2; ++f) {
            ck(cudaDeviceSynchronize(), "sync");
            const auto a = std::chrono::steady_clock::now();
            run(f == 1, t);
            ck(cudaDeviceSynchronize(), "sync");
            ms[f] = std::min(ms[f], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
    std::printf("%lld tokens, one layer: usual %.2f ms, STRATA_GDN_RDNA2 %.2f ms (x%.2f)\n", (long long) t, ms[0], ms[1], ms[0] / ms[1]);
    std::puts(failed == 0 ? "PASS" : "FAIL");
    return failed == 0 ? 0 : 1;
}
