// src/prefill/prefill_keep_f16_bench.cpp - STRATA_PF_KEEP_F16's readers of FP16 products against the usual ones on the widened
// rows, bitwise and timed, on random inputs (GPU, no model).
//
//   prefill_keep_f16_bench [--device N] [--t TOKENS] [--reps R]
//   exit 0: every output is bit-identical; 1: a difference; 77: no GPU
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
#include <functional>
#include <random>
#include <vector>

namespace sp = strata::prefill;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "prefill_keep_f16_bench: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T) + 256), "cudaMalloc");
    return p;
}
template <typename T> void put(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
template <typename T> std::vector<T> get(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
    return h;
}
template <typename T> size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}
// a random FP16 value of about unit size, and its exact FP32 image
uint16_t random_half(std::mt19937& rng) {
    const uint32_t r = rng();
    const uint32_t e = 8 + (r >> 16) % 9;   // 2^-7 .. 2^1
    return (uint16_t) ((r & 0x8000u) | e << 10 | (r & 0x3ffu));
}
float widen(uint16_t h) {
    const float m = 1.0f + (float) (h & 0x3ff) / 1024.0f, v = std::ldexp(m, (int) ((h >> 10) & 31) - 15);
    return h & 0x8000 ? -v : v;
}
}  // namespace

int main(int argc, char** argv) {
    int device = 0, reps = 5;
    int64_t t = 4096;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--device")) device = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--t")) t = std::max(128, std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--reps")) reps = std::max(1, std::atoi(argv[i + 1]));
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || device >= devices) { std::puts("SKIP: no such GPU"); return 77; }
    ck(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "properties");
    const auto& g = strata::core::kCompiledGeometry;
    const size_t N = (size_t) g.n_embd, HC = (size_t) g.hc, D = N * HC, S = (size_t) g.ssm_state_size, HV = (size_t) g.ssm_v_heads,
                 C = (size_t) g.ssm_conv_channels, ZV = HV * S, n = (size_t) t;
    std::printf("device %d: %s, %lld tokens\n", device, prop.name, (long long) t);

    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const auto normal = [&](size_t c, float s) { std::vector<float> v(c); for (auto& x : v) x = s * nd(rng); return v; };
    // a projection's result both ways: FP32 rows, and FP16 at the start of each FP32 row
    const auto rows = [&](size_t cols, float* wide, uint16_t* kept) {
        std::vector<float> w(n * cols);
        std::vector<uint16_t> k(n * cols * 2, 0x7e00);   // NaN where nothing should read
        for (size_t r = 0; r < n; ++r)
            for (size_t c = 0; c < cols; ++c) { const uint16_t h = random_half(rng); k[r * cols * 2 + c] = h; w[r * cols + c] = widen(h); }
        put(wide, w);
        put(kept, k);
    };
    int failed = 0;
    const auto report = [&](const char* what, size_t bad) {
        std::printf("  %-34s %zu values differ%s\n", what, bad, bad ? "  <-- DIFFERENT" : "");
        failed += bad != 0;
    };
    const auto time2 = [&](const char* what, const std::function<void()>& usual, const std::function<void()>& kept) {
        double ms[2] = {1e30, 1e30};
        for (int r = 0; r < reps; ++r)
            for (int f = 0; f < 2; ++f) {
                ck(cudaDeviceSynchronize(), "sync");
                const auto a = std::chrono::steady_clock::now();
                (f ? kept : usual)();
                ck(cudaDeviceSynchronize(), "sync");
                ms[f] = std::min(ms[f], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
            }
        std::printf("  %-34s usual %.2f ms, FP16 %.2f ms (x%.2f), the widening it no longer needs not counted\n", what, ms[0], ms[1], ms[0] / ms[1]);
    };
    {
        auto *wide = dalloc<float>(n * D), *R = dalloc<float>(n * D), *rs = dalloc<float>(n * HC), *w = dalloc<float>(D);
        auto* kept = dalloc<uint16_t>(n * D * 2);
        float* mixed[2] = {dalloc<float>(n * N), dalloc<float>(n * N)};
        uint16_t *m16[2] = {dalloc<uint16_t>(n * N), dalloc<uint16_t>(n * N)}, *mh[2] = {dalloc<uint16_t>(n * N), dalloc<uint16_t>(n * N)};
        rows(D, wide, kept);
        put(R, normal(n * D, 3.0f)); put(rs, normal(n * HC, 0.3f)); put(w, normal(D, 1.0f));
        const auto usual = [&] { sp::gr_mix_r(R, rs, w, wide, mixed[0], m16[0], t, nullptr, mh[0]); };
        const auto fast = [&] { sp::gr_mix_r_f16(R, rs, w, kept, (int64_t) (2 * D), mixed[1], m16[1], t, nullptr, mh[1]); };
        usual(); fast();
        report("hyper-connection mix", differ(get(mixed[0], n * N), get(mixed[1], n * N)) + differ(get(m16[0], n * N), get(m16[1], n * N)) +
                                           differ(get(mh[0], n * N), get(mh[1], n * N)));
        time2("hyper-connection mix", usual, fast);
        for (void* p : {(void*) wide, (void*) R, (void*) rs, (void*) w, (void*) kept, (void*) mixed[0], (void*) mixed[1], (void*) m16[0], (void*) m16[1], (void*) mh[0], (void*) mh[1]}) cudaFree(p);
    }
    {
        auto *wide = dalloc<float>(n * C), *cw = dalloc<float>(C * 4);
        auto* kept = dalloc<uint16_t>(n * C * 2);
        float *h[2] = {dalloc<float>(n * C), dalloc<float>(n * C)}, *hist[2] = {dalloc<float>(C * 3), dalloc<float>(C * 3)};
        rows(C, wide, kept);
        put(cw, normal(C * 4, 0.5f));
        const auto h0 = normal(C * 3, 1.0f);
        for (int64_t len : {(int64_t) 65, (int64_t) 100, t}) {
            put(hist[0], h0); put(hist[1], h0);
            for (int f = 0; f < 2; ++f) ck(cudaMemset(h[f], 0x7F, n * C * 4), "fill");
            sp::gdn_conv(hist[0], wide, cw, h[0], len, 1e-6f, nullptr);
            sp::gdn_conv_f16(hist[1], kept, (int64_t) (2 * C), cw, h[1], len, 1e-6f, nullptr);
            char what[48];
            std::snprintf(what, sizeof what, "GDN conv and norm, %lld tokens", (long long) len);
            const auto a = get(h[0], n * C), b = get(h[1], n * C);
            const size_t bad = differ(a, b) + differ(get(hist[0], C * 3), get(hist[1], C * 3));
            report(what, bad);
            if (bad) {
                size_t qk = 0;
                double gap = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    if (std::memcmp(&a[i], &b[i], 4) == 0) continue;
                    qk += i % C < 2 * (size_t) g.ssm_k_heads * S;
                    gap = std::max(gap, (double) std::fabs(a[i] - b[i]) / std::max(1e-30f, std::fabs(a[i])));
                }
                std::printf("    %zu of them in the q / k channels (normalized), largest relative gap %.2g\n", qk, gap);
            }
        }
        time2("GDN conv and norm", [&] { sp::gdn_conv(hist[0], wide, cw, h[0], t, 1e-6f, nullptr); },
              [&] { sp::gdn_conv_f16(hist[1], kept, (int64_t) (2 * C), cw, h[1], t, 1e-6f, nullptr); });
        for (void* p : {(void*) wide, (void*) cw, (void*) kept, (void*) h[0], (void*) h[1], (void*) hist[0], (void*) hist[1]}) cudaFree(p);
    }
    {
        auto *wide = dalloc<float>(n * ZV), *h = dalloc<float>(n * C), *gate = dalloc<float>(n * HV), *beta = dalloc<float>(n * HV),
             *gamma = dalloc<float>(S), *y = dalloc<float>(n * ZV);
        auto* kept = dalloc<uint16_t>(n * ZV * 2);
        float* st[2] = {dalloc<float>(S * HV * S), dalloc<float>(S * HV * S)};
        uint16_t* out[2] = {dalloc<uint16_t>(n * ZV), dalloc<uint16_t>(n * ZV)};
        rows(ZV, wide, kept);
        auto gv = normal(n * HV, 0.05f);
        for (auto& x : gv) x = -std::fabs(x);
        put(h, normal(n * C, 0.0884f)); put(gate, gv); put(beta, normal(n * HV, 0.3f)); put(gamma, normal(S, 1.0f));
        const auto s0 = normal(S * HV * S, 0.1f);
        put(st[0], s0); put(st[1], s0);
        sp::gdn_recurrence(st[0], h, gate, beta, wide, gamma, 1e-6f, y, out[0], t, nullptr, 0);
        sp::gdn_recurrence_z16(st[1], h, gate, beta, kept, (int64_t) (2 * ZV), gamma, 1e-6f, y, out[1], t, nullptr, 0);
        report("GDN recurrence and output norm", differ(get(out[0], n * ZV), get(out[1], n * ZV)) + differ(get(st[0], s0.size()), get(st[1], s0.size())));
    }
    std::puts(failed == 0 ? "PASS" : "FAIL");
    return failed == 0 ? 0 : 1;
}
