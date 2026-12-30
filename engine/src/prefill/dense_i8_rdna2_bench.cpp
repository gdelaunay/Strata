// src/prefill/dense_i8_rdna2_bench.cpp - STRATA_PF_DENSE_I8's kernels: every format and shape against native_mmvq (the decode
// path's product on the same q8_1 blocks), then their time against Gemm::native's FP16 product.
//
// The hyper-connections' two (level 2 of the flag) are counted apart.
//
//     dense_i8_rdna2_bench [tokens of the timing, default 4096; 0 = parity only] [device, default 0]
//
// Exit code 1 when an output is further than 2e-5 of its row's rms from native_mmvq's, or a FP16 output is not the FP32 one rounded.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/dense_i8_rdna2.hpp"
#include "strata/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace P = strata::prefill;
namespace K = strata::kernels;

namespace {

// calls[c]: products of this shape and format a chunk takes on card c of the 24 / 16 split; reuse: the activations are the previous product's
struct Case { const char* name; int type, k, n, bytes, scale_at[2], calls[2]; bool reuse; };
const Case CASES[] = {
    {"qkv/q Q4_K", 12, 2048, 8192, 144, {0, 2}, {5, 2}, false},   {"qkv/q Q5_K", 13, 2048, 8192, 176, {0, 2}, {14, 3}, false},
    {"qkv/q IQ4_XS", 23, 2048, 8192, 136, {0, -1}, {5, 11}, false}, {"gate Q4_K", 12, 2048, 4096, 144, {0, 2}, {4, 2}, true},
    {"gate Q5_K", 13, 2048, 4096, 176, {0, 2}, {11, 3}, true},    {"gate IQ4_XS", 23, 2048, 4096, 136, {0, -1}, {3, 7}, true},
    {"out Q4_K", 12, 4096, 2048, 144, {0, 2}, {2, 5}, false},     {"out Q5_K", 13, 4096, 2048, 176, {0, 2}, {15, 5}, false},
    {"out Q6_K", 14, 4096, 2048, 210, {208, -1}, {6, 3}, false},  {"out IQ4_XS", 23, 4096, 2048, 136, {0, -1}, {1, 3}, false},
    {"k/v Q8_0", 8, 2048, 512, 0, {-1, -1}, {12, 8}, true},
    {"hc down Q8_0", 8, 8192, 256, 0, {-1, -1}, {48, 32}, false}, {"hc up Q8_0", 8, 256, 8192, 0, {-1, -1}, {48, 32}, false},
};

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("GPU error: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class T> T* dev(size_t n) { T* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T)), "malloc"); return p; }
float half_to_float(uint16_t h) {
    const uint32_t e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp((float) (m | 1024), (int) e - 25);
    return h >> 15 ? -v : v;
}
uint16_t random_half(std::mt19937& rng, int e0, int span) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | (((uint32_t) e0 + (r >> 10) % (uint32_t) span) << 10) | (r & 0x3ffu));
}
std::vector<uint8_t> weights(const Case& c, int n, std::mt19937& rng) {   // random blocks whose scales are normal halves
    const int b = c.type == 8 ? 34 : c.bytes;
    const size_t blocks = (size_t) n * (c.k / (c.type == 8 ? 32 : 256));
    std::vector<uint8_t> w(blocks * b);
    for (size_t i = 0; i + 4 <= w.size(); i += 4) { const uint32_t r = rng(); std::memcpy(w.data() + i, &r, 4); }
    for (size_t i = 0; i < blocks; ++i)
        for (int at : {c.type == 8 ? 0 : c.scale_at[0], c.scale_at[1]})
            if (at >= 0) { const uint16_t h = random_half(rng, 5, 4); std::memcpy(w.data() + i * b + at, &h, 2); }
    return w;
}
std::vector<uint16_t> activations(int T, int k, int ldx, std::mt19937& rng) {   // blocks of very different scales, some all zero
    std::vector<uint16_t> x((size_t) T * ldx, 0x7e00);   // the padding holds NaNs: nothing may read it
    for (int t = 0; t < T; ++t)
        for (int b = 0; b < k / 32; ++b) {
            const int e = 6 + (int) (rng() % 12);
            const bool zero = rng() % 37 == 0;
            for (int i = 0; i < 32; ++i) x[(size_t) t * ldx + 32 * b + i] = zero ? 0 : random_half(rng, e, 3);
        }
    return x;
}

int parity(cudaStream_t s) {
    int bad = 0;
    std::mt19937 rng(2026);
    for (const Case& c : CASES) {
        const int n = std::min(c.n, 1024);
        const auto w = weights(c, n, rng);
        uint8_t* dw = dev<uint8_t>(w.size() + 64);
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "weights");
        for (int T : {64, 67, 193}) {
            const int ldx = T == 67 ? c.k + 64 : c.k, ldy = T == 193 ? n + 32 : n;
            const auto x = activations(T, c.k, ldx, rng);
            std::vector<float> xf((size_t) T * c.k);
            for (int t = 0; t < T; ++t) for (int i = 0; i < c.k; ++i) xf[(size_t) t * c.k + i] = half_to_float(x[(size_t) t * ldx + i]);
            uint16_t* dx = dev<uint16_t>(x.size());
            float *dxf = dev<float>(xf.size()), *ref = dev<float>((size_t) T * n), *y = dev<float>((size_t) T * ldy), *yh = dev<float>((size_t) T * ldy);
            uint8_t* xq = dev<uint8_t>((size_t) T * (c.k / 32) * 36);
            const size_t image_bytes = (size_t) (T + 63) / 64 * 64 * c.k * 5 / 4;
            uint8_t* image = dev<uint8_t>(image_bytes);
            ck(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "x");
            ck(cudaMemcpy(dxf, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice), "x");
            ck(cudaMemset(y, 0x7f, (size_t) T * ldy * 4), "y");
            ck(cudaMemset(yh, 0x7f, (size_t) T * ldy * 4), "y");
            if (!P::dense_i8_rdna2_takes(c.type, T, n, c.k) || P::dense_i8_rdna2_tokens(image_bytes, c.k) < T) { std::printf("%s: not taken\n", c.name); return 1; }
            for (int b = 0; b < T; b += 8) {   // eight columns at a time: a Pascal card rounds Q4_K differently below five
                const int m = 8, t = std::min(b, T - m);
                K::native_quantize_q8_1(dxf + (size_t) t * c.k, xq + (size_t) t * (c.k / 32) * 36, c.k, m, s);
                K::native_mmvq(c.type, dw, xq + (size_t) t * (c.k / 32) * 36, ref + (size_t) t * n, c.k, n, m, s);
            }
            P::dense_i8_rdna2_quantize(dx, ldx, image, T, c.k, s);
            P::dense_i8_rdna2_product(image, c.type, dw, y, T, n, c.k, ldy, false, s);
            P::dense_i8_rdna2_product(image, c.type, dw, yh, T, n, c.k, ldy, true, s);
            // the same values from BF16: those of 8 significant bits
            std::vector<uint16_t> xb(x.size()), xs(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                xs[i] = (uint16_t) (x[i] & ~7u);
                const float v = half_to_float(xs[i]);
                uint32_t u;
                std::memcpy(&u, &v, 4);
                xb[i] = (uint16_t) (u >> 16);
            }
            std::vector<uint8_t> images[2] = {std::vector<uint8_t>(image_bytes), std::vector<uint8_t>(image_bytes)};
            for (int bf = 0; bf < 2; ++bf) {
                ck(cudaMemset(image, 0, image_bytes), "image");
                ck(cudaMemcpy(dx, (bf ? xb : xs).data(), x.size() * 2, cudaMemcpyHostToDevice), "x");
                P::dense_i8_rdna2_quantize(dx, ldx, image, T, c.k, s, bf != 0);
                ck(cudaStreamSynchronize(s), "sync");
                ck(cudaMemcpy(images[bf].data(), image, image_bytes, cudaMemcpyDeviceToHost), "image");
            }
            const bool same_image = images[0] == images[1];
            std::vector<float> r((size_t) T * n), a((size_t) T * ldy), h((size_t) T * ldy);
            ck(cudaStreamSynchronize(s), "sync");
            ck(cudaMemcpy(r.data(), ref, r.size() * 4, cudaMemcpyDeviceToHost), "ref");
            ck(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost), "y");
            ck(cudaMemcpy(h.data(), yh, h.size() * 4, cudaMemcpyDeviceToHost), "yh");
            double worst = 0;
            long long half_bad = 0, outside = 0;
            for (int t = 0; t < T; ++t) {
                double ss = 0;
                for (int i = 0; i < n; ++i) ss += (double) r[(size_t) t * n + i] * r[(size_t) t * n + i];
                const double rms = std::sqrt(ss / n) + 1e-30;
                const auto* hr = reinterpret_cast<const uint16_t*>(&h[(size_t) t * ldy]);
                for (int i = 0; i < n; ++i) {
                    const float v = a[(size_t) t * ldy + i];
                    const double e = std::fabs((double) v - r[(size_t) t * n + i]) / rms;
                    worst = e <= worst ? worst : e == e ? e : 1e9;
                    const float g = half_to_float(hr[i]);
                    if (std::fabs(v) < 65504.0f && !(std::fabs(g - v) <= std::max(std::fabs(v) * 0.000489f, 3.0e-8f))) ++half_bad;
                }
                for (int i = n; i < ldy; ++i) { uint32_t u; std::memcpy(&u, &a[(size_t) t * ldy + i], 4); outside += u != 0x7f7f7f7fu; }
            }
            const bool ok = worst < 2e-5 && half_bad == 0 && outside == 0 && same_image;
            bad += !ok;
            std::printf("%-13s T %3d | worst difference %.1e of the row's rms | FP16 outputs off %lld, written outside %lld%s | %s\n", c.name, T, worst, half_bad, outside, same_image ? "" : ", BF16 input differs", ok ? "ok" : "BAD");
            for (void* p : {(void*) dx, (void*) dxf, (void*) ref, (void*) y, (void*) yh, (void*) xq, (void*) image}) cudaFree(p);
        }
        cudaFree(dw);
    }
    return bad;
}

void timing(int T, cudaStream_t s) {
    std::mt19937 rng(7);
    P::Gemm gemm;
    std::string err;
    if (!gemm.init(s, (int64_t) 8192 * 2048, err)) { std::printf("gemm: %s\n", err.c_str()); std::exit(1); }
#if defined(STRATA_USE_HIP)
    gemm.set_f16_io(true);
#endif
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    const auto ms = [&](auto&& f) {
        f();   // the first call loads code
        std::vector<float> v;
        for (int i = 0; i < 5; ++i) {
            float m = 0;
            ck(cudaEventRecord(e0, s), "event");
            f();
            ck(cudaEventRecord(e1, s), "event");
            ck(cudaEventSynchronize(e1), "sync");
            ck(cudaEventElapsedTime(&m, e0, e1), "elapsed");
            v.push_back(m);
        }
        std::sort(v.begin(), v.end());
        return (double) v[2];
    };
    std::printf("\n%d tokens, ms a product\n%-13s %9s %9s %9s %6s\n", T, "case", "FP16", "quantize", "INT8", "ratio");
    float* y = dev<float>((size_t) T * 8192);
    uint8_t* image = dev<uint8_t>((size_t) (T + 63) / 64 * 64 * 8192 * 5 / 4);
    double chunk[2][2][2] = {};   // [the hyper-connections (level 2 of the flag)][card][FP16, INT8]
    for (const Case& c : CASES) {
        const auto w = weights(c, c.n, rng);
        uint8_t* dw = dev<uint8_t>(w.size() + 64);
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "weights");
        const auto x = activations(T, c.k, c.k, rng);
        uint16_t* dx = dev<uint16_t>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "x");
        const double f = ms([&] { gemm.native(dx, c.type, dw, y, T, c.n, c.k); });
        const double q = ms([&] { P::dense_i8_rdna2_quantize(dx, c.k, image, T, c.k, s); });
        const double i = ms([&] { P::dense_i8_rdna2_product(image, c.type, dw, y, T, c.n, c.k, c.n, false, s); });
        const double whole = i + (c.reuse ? 0.0 : q);
        std::printf("%-13s %9.3f %9.3f %9.3f %5.2fx\n", c.name, f, q, i, f / whole);
        for (int k = 0; k < 2; ++k) { double* t = chunk[c.name[0] == 'h'][k]; t[0] += c.calls[k] * f; t[1] += c.calls[k] * whole; }
        cudaFree(dw);
        cudaFree(dx);
    }
    for (int hc = 0; hc < 2; ++hc)
        for (int k = 0; k < 2; ++k) {
            const double* t = chunk[hc][k];
            std::printf("a chunk's %s on card %d's layers, timed on this card: FP16 %.1f ms, INT8 %.1f ms (%+.1f)\n", hc ? "hyper-connections" : "products", k, t[0], t[1], t[1] - t[0]);
        }
}

}  // namespace

int main(int argc, char** argv) try {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int T = argc > 1 ? std::atoi(argv[1]) : 4096;
    ck(cudaSetDevice(argc > 2 ? std::atoi(argv[2]) : 0), "device");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    const int bad = parity(s);
    std::printf(bad ? "%d cases BAD\n" : "PASS\n", bad);
    if (T > 0) timing(T, s);
    return bad ? 1 : 0;
} catch (const std::exception& e) {
    std::printf("%s\n", e.what());
    return 1;
}
