// src/kernels/b6_mmvq_bench.cpp - Qwen4 dense projections at their engine shapes, per kernel and card.
//
//     build/b6_mmvq_bench [reps] [device, -1 = all] [mode: 0 = duplicate the default path]
//
// ncols = 1..5 and 8, GPU wall-clock stamps around batches of 10 launches, median of the batch means over `reps`
// (default 500) after warm-up, with host steady_clock as an independent control. Weights rotate over a 64 MiB working
// set, twice the 32 MiB Infinity Cache of the target RX 6600/6600 XT, so reuse reads them cold as decode does.
// Synthetic bytes with sane block scales: timing does not depend on values. Types are engine forms, which can differ
// from the GGUF file (attn_k/v are Q8_0).
//
// Mode 0 measures the default path twice (A/B independent controls) and compares both against single-column calls.
// Modes 1/2/4/8 retain the optional STRATA_B6_MMVQ_ROWS comparison; the Qwen4 curve campaign uses mode 0 only.
// Exit code 1 on any difference, non-finite output or invalid timing. GPU time only: immune to host and generated text.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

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

namespace K = strata::kernels;

namespace {

struct Case {
    const char* name;
    int type;          // GGML type id; 30 = BF16 (bf16_gemv_fp32_mmvf_multi)
    int n_in, n_out;
    int block_elems, block_bytes;
    int scale_at[2];   // byte offsets of the fp16 scales in a block; -1 = none
};

const Case CASES[] = {
    {"q/qkv Q4_K", 12, 2048, 8192, 256, 144, {0, 2}},
    {"q/qkv Q5_K", 13, 2048, 8192, 256, 176, {0, 2}},
    {"q/qkv IQ4_XS", 23, 2048, 8192, 256, 136, {0, -1}},
    {"gate Q4_K", 12, 2048, 4096, 256, 144, {0, 2}},
    {"gate Q5_K", 13, 2048, 4096, 256, 176, {0, 2}},
    {"gate IQ4_XS", 23, 2048, 4096, 256, 136, {0, -1}},
    {"ssm/out Q4_K", 12, 4096, 2048, 256, 144, {0, 2}},
    {"ssm/out Q5_K", 13, 4096, 2048, 256, 176, {0, 2}},
    {"ssm/out Q6_K", 14, 4096, 2048, 256, 210, {208, -1}},
    {"ssm_out IQ4_XS", 23, 4096, 2048, 256, 136, {0, -1}},
    {"k/v+sh gu Q8_0", 8, 2048, 512, 32, 34, {0, -1}},
    {"sh down Q8_0", 8, 512, 2048, 32, 34, {0, -1}},
    {"idx_q BF16", 30, 2048, 512, 1, 2, {-1, -1}},
    {"idx_k BF16", 30, 2048, 128, 1, 2, {-1, -1}},
    {"ssm_a/b BF16", 30, 2048, 32, 1, 2, {-1, -1}},
    {"router BF16", 30, 2048, 256, 1, 2, {-1, -1}},
    {"ple_key BF16", 30, 2048, 8192, 1, 2, {-1, -1}},
    {"ple_value BF16", 30, 2048, 2048, 1, 2, {-1, -1}},
    {"output Q6_K", 14, 2048, 248320, 256, 210, {208, -1}},
};
const int WIDTHS[] = {1, 2, 3, 4, 5, 8};

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

struct Diff {
    long long bits = 0;
    long long finite = 0;
    float max_abs = 0.f;
    size_t first = (size_t) -1;
    uint32_t first_a = 0, first_b = 0;
};

Diff diff_bits(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    Diff d;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) continue;
        ++d.bits;
        float fa, fb;
        std::memcpy(&fa, &a[i], 4);
        std::memcpy(&fb, &b[i], 4);
        if (std::isfinite(fa) && std::isfinite(fb)) {
            ++d.finite;
            const float delta = std::fabs(fa - fb);
            if (delta > d.max_abs) d.max_abs = delta;
        }
        if (d.first == (size_t) -1) {
            d.first = i;
            d.first_a = a[i];
            d.first_b = b[i];
        }
    }
    return d;
}

long long nonfinite_count(const std::vector<uint32_t>& h) {
    long long n = 0;
    for (uint32_t u : h) {
        float f;
        std::memcpy(&f, &u, 4);
        if (!std::isfinite(f)) ++n;
    }
    return n;
}

void print_diff(const char* label, const Diff& d) {
    if (!d.bits) return;
    std::printf("    %s: bits=%lld finite=%lld max_abs=%.9g first=%zu %08x/%08x\n",
                label, d.bits, d.finite, d.max_abs, d.first, d.first_a, d.first_b);
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

struct Buf {
    std::vector<void*> w;   // weight copies
    std::size_t wbytes = 0;
    void* xq = nullptr;     // Q8_1 of 8 columns
    float* xf = nullptr;    // the float activations (BF16 path)
    float* y = nullptr;     // 8 columns of output
};

// one call of the case at `ncols` on weight copy `k` into y
void call(const Case& c, const Buf& b, int k, int ncols, float* y, cudaStream_t s) {
    if (c.type == 30)
        K::bf16_gemv_fp32_mmvf_multi(b.xf, c.n_in, (const uint16_t*) b.w[(size_t) k], y, c.n_out, c.n_in, c.n_out, ncols, s);
    else
        K::native_mmvq(c.type, b.w[(size_t) k], b.xq, y, c.n_in, c.n_out, ncols, s);
}
// column j alone (ncols = 1), into y + j * n_out
void call_col(const Case& c, const Buf& b, int j, float* y, cudaStream_t s) {
    if (c.type == 30)
        K::bf16_gemv_fp32_mmvf_multi(b.xf + (size_t) j * c.n_in, c.n_in, (const uint16_t*) b.w[0],
                                     y + (size_t) j * c.n_out, c.n_out, c.n_in, c.n_out, 1, s);
    else
        K::native_mmvq(c.type, b.w[0], (const uint8_t*) b.xq + K::native_q8_1_bytes(c.n_in, 1) * (size_t) j,
                       y + (size_t) j * c.n_out, c.n_in, c.n_out, 1, s);
}

double median_ms(const Case& c, const Buf& b, int ncols, int reps, cudaStream_t s) {
    constexpr int batch = 10;   // GPU wall-clock stamps remain ordered even on a deep HIP launch queue.
    if (reps <= 0 || reps % batch != 0) {
        std::fprintf(stderr, "reps must be a positive multiple of %d\n", batch);
        return -1;
    }
    const int batches = reps / batch;
    const int nk = (int) b.w.size();
    for (int r = 0; r < 30; ++r) call(c, b, r % nk, ncols, b.y, s);   // warm-up
    if (!ck(cudaStreamSynchronize(s), "timing warm-up")) return -1;
    unsigned long long* stamps = nullptr;
    if (!ck(cudaMalloc((void**) &stamps, (size_t) 2 * batches * sizeof(*stamps)), "malloc stamps")) return -1;
    const auto host_start = std::chrono::steady_clock::now();
    for (int r = 0; r < batches; ++r) {
        K::gpu_stamp(stamps, 2 * r, s);
        for (int j = 0; j < batch; ++j) call(c, b, (r * batch + j) % nk, ncols, b.y, s);
        K::gpu_stamp(stamps, 2 * r + 1, s);
    }
    bool ok = ck(cudaStreamSynchronize(s), "timing sync");
    const auto host_end = std::chrono::steady_clock::now();
    std::vector<unsigned long long> host_stamps((size_t) 2 * batches);
    if (ok) ok = ck(cudaMemcpy(host_stamps.data(), stamps, host_stamps.size() * sizeof(*stamps),
                               cudaMemcpyDeviceToHost), "copy stamps");
    if (!ck(cudaFree(stamps), "free stamps")) ok = false;
    if (!ok) return -1;
    const double host_ms = std::chrono::duration<double, std::milli>(host_end - host_start).count() / reps;
    std::vector<double> t;
    t.reserve((size_t) batches);
    for (int r = 0; r < batches; ++r) {
        const unsigned long long begin = host_stamps[(size_t) 2 * r];
        const unsigned long long end = host_stamps[(size_t) 2 * r + 1];
        if (end <= begin) {
            std::fprintf(stderr, "TIMING %-18s cols %d batch %d: invalid stamp delta %llu -> %llu ns\n",
                         c.name, ncols, r, begin, end);
            return -1;
        }
        const double elapsed = (double) (end - begin) / 1e6 / batch;
        if (!std::isfinite(elapsed) || !(elapsed > 0)) {
            std::fprintf(stderr, "TIMING %-18s cols %d batch %d: invalid elapsed %.9g ms\n",
                         c.name, ncols, r, elapsed);
            return -1;
        }
        t.push_back(elapsed);
    }
    std::nth_element(t.begin(), t.begin() + batches / 2, t.end());
    const double median = t[(size_t) batches / 2];
    std::fprintf(stderr, "TIMING_STAMP %-18s cols %d gpu %.6f host %.6f ms/call over %d calls (%d batches)\n",
                 c.name, ncols, median, host_ms, reps, batches);
    if (median < 0.001)
        std::fprintf(stderr, "TIMING %-18s cols %d: min %.6f median %.6f max %.6f ms over %d batches\n",
                     c.name, ncols, *std::min_element(t.begin(), t.end()), median,
                     *std::max_element(t.begin(), t.end()), batches);
    return median;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int reps = argc > 1 ? std::max(50, std::atoi(argv[1])) : 500;
    int n_dev = 0;
    if (!ck(cudaGetDeviceCount(&n_dev), "device count")) return 1;
    const int only = argc > 2 ? std::atoi(argv[2]) : -1;
    const int bmode = argc > 3 ? std::atoi(argv[3]) : 0;
    long long bad = 0;
    for (int dev = 0; dev < n_dev; ++dev) {
        if (only >= 0 && dev != only) continue;
        cudaSetDevice(dev);
        cudaDeviceProp pr{};
        cudaGetDeviceProperties(&pr, dev);
        std::printf("\n=== device %d: %s (sm_%d%d, L2 %d KB), %d reps, median ms per call, B = rows mode %d ===\n", dev, pr.name,
                    pr.major, pr.minor, pr.l2CacheSize / 1024, reps, bmode);
        std::printf("%-18s %4s %9s %9s %8s %8s  %s\n", "case", "cols", "A ms", "B ms", "A +col", "B +col",
                    "bitwise B=A, A=1col, B=1col");
        cudaStream_t s;
        if (!ck(cudaStreamCreate(&s), "stream")) return 1;
        for (const Case& c : CASES) {
            if (c.type != 30 && !K::native_mmvq_supported(c.type)) {
                std::printf("%-18s unsupported type %d\n", c.name, c.type);
                continue;
            }
            std::mt19937 rng(77u + (unsigned) c.type * 131u + (unsigned) c.n_out);
            Buf b;
            b.wbytes = c.type == 30 ? (size_t) c.n_in * c.n_out * 2 : K::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
            std::vector<uint8_t> w(b.wbytes);
            if (c.type == 30) {
                std::normal_distribution<float> nd(0.f, 0.05f);
                auto* p = (uint16_t*) w.data();
                for (size_t i = 0; i < b.wbytes / 2; ++i) p[i] = bf16(nd(rng));
            } else {
                for (auto& x : w) x = (uint8_t) (rng() & 0xff);
                const size_t nb = (size_t) c.n_out * (size_t) (c.n_in / c.block_elems);
                for (size_t k = 0; k < nb; ++k)
                    for (int at : c.scale_at)
                        if (at >= 0) {
                            const uint16_t h = sane_half(rng);
                            std::memcpy(&w[k * (size_t) c.block_bytes + (size_t) at], &h, 2);
                        }
            }
            const size_t copies_by_cold = (size_t) (64ull << 20) / b.wbytes + 1;
            const size_t copies_by_budget = std::max<size_t>(1, (512u << 20) / b.wbytes);
            const size_t copies = std::max<size_t>(1, std::min<size_t>(1024, std::min(copies_by_cold, copies_by_budget)));
            std::printf("COLDFP %-18s weight %zu bytes, copies %zu, footprint %.3f MiB\n",
                        c.name, b.wbytes, copies, (double) (copies * b.wbytes) / (1024.0 * 1024.0));
            bool ok = true;
            for (size_t k = 0; k < copies && ok; ++k) {
                void* d = nullptr;
                ok = ck(cudaMalloc(&d, b.wbytes), "malloc w") && ck(cudaMemcpy(d, w.data(), b.wbytes, cudaMemcpyHostToDevice), "copy w");
                b.w.push_back(d);
            }
            std::vector<float> x((size_t) 8 * c.n_in);
            std::normal_distribution<float> nx(0.f, 1.f);
            for (auto& v : x) v = nx(rng);
            const size_t ybytes = (size_t) 8 * c.n_out * 4;
            ok = ok && ck(cudaMalloc(&b.xf, x.size() * 4), "malloc x") &&
                 ck(cudaMemcpy(b.xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x") &&
                 ck(cudaMalloc(&b.y, ybytes), "malloc y");
            if (ok && c.type != 30) {
                ok = ck(cudaMalloc(&b.xq, K::native_q8_1_bytes(c.n_in, 8)), "malloc xq");
                if (ok) K::quantize_q8_1_rows(b.xf, 8, c.n_in, b.xq, s);
            }
            float *ya = nullptr, *yb = nullptr, *y1 = nullptr;
            ok = ok && ck(cudaMalloc(&ya, ybytes), "ya") && ck(cudaMalloc(&yb, ybytes), "yb") && ck(cudaMalloc(&y1, ybytes), "y1");
            if (!ok) return 1;
            double a1 = 0, b1 = 0;
            for (int T : WIDTHS) {
                std::vector<uint32_t> ha((size_t) T * c.n_out), hb(ha.size()), h1(ha.size());
                if (!ck(cudaMemsetAsync(ya, 0xff, ybytes, s), "memset ya") ||
                    !ck(cudaMemsetAsync(yb, 0xff, ybytes, s), "memset yb") ||
                    !ck(cudaMemsetAsync(y1, 0xff, ybytes, s), "memset y1")) return 1;
                K::native_mmvq_set_b6_rows(0);
                const double ta = median_ms(c, b, T, reps, s);
                if (ta < 0) return 1;
                call(c, b, 0, T, ya, s);
                for (int j = 0; j < T; ++j) call_col(c, b, j, y1, s);
                K::native_mmvq_set_b6_rows(bmode);
                const double tb = median_ms(c, b, T, reps, s);
                if (tb < 0) return 1;
                call(c, b, 0, T, yb, s);
                K::native_mmvq_set_b6_rows(0);
                if (!ck(cudaStreamSynchronize(s), "run")) return 1;
                if (!ck(cudaMemcpy(ha.data(), ya, ha.size() * 4, cudaMemcpyDeviceToHost), "copy ha") ||
                    !ck(cudaMemcpy(hb.data(), yb, hb.size() * 4, cudaMemcpyDeviceToHost), "copy hb") ||
                    !ck(cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost), "copy h1")) return 1;
                const Diff d_ab = diff_bits(ha, hb);
                const Diff d_a1 = diff_bits(ha, h1);
                const Diff d_b1 = diff_bits(hb, h1);
                const long long nfa = nonfinite_count(ha), nfb = nonfinite_count(hb), nf1 = nonfinite_count(h1);
                const long long nonfinite = nfa + nfb + nf1;
                const bool ba = d_ab.bits == 0, a_1 = d_a1.bits == 0, b_1 = d_b1.bits == 0;
                if (d_ab.bits || d_a1.bits || d_b1.bits || nonfinite) {
                    ++bad;
                    std::printf("    nonfinite A/B/1col=%lld/%lld/%lld\n", nfa, nfb, nf1);
                    print_diff("B vs A", d_ab);
                    print_diff("A vs 1col", d_a1);
                    print_diff("B vs 1col", d_b1);
                }
                if (T == 1) { a1 = ta; b1 = tb; }
                std::printf("%-18s %4d %9.4f %9.4f %8.4f %8.4f  %s %s %s%s\n", c.name, T, ta, tb,
                            T > 1 ? (ta - a1) / (T - 1) : 0.0, T > 1 ? (tb - b1) / (T - 1) : 0.0, ba ? "ok" : "DIFF",
                            a_1 ? "ok" : "diff", b_1 ? "ok" : "DIFF", nonfinite ? " NONFINITE" : "");
            }
            for (void* d : b.w) cudaFree(d);
            cudaFree(b.xq); cudaFree(b.xf); cudaFree(b.y); cudaFree(ya); cudaFree(yb); cudaFree(y1);
        }
        cudaStreamDestroy(s);
    }
    std::printf("\nb6_mmvq_bench: %s (%lld case/width comparisons failed)\n", bad ? "FAILED" : "ok", bad);
    return bad ? 1 : 0;
}
