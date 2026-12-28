// src/kernels/rdna2_mmvq_bench.cpp - the dense projections of Qwen4-35B-A3B GSQ-RCO IQ3_XXS at 1..8 columns:
// native_mmvq (what runs by default), the interleaved kernels at 1 / 2 / 4 rows a wave and rdna2_mmvq at 1 / 2 rows.
//
//     rdna2_mmvq_bench [reps, default 200; 0 = parity only] [device, default 0]
//
// Every variant's output is compared bit for bit with native_mmvq's.  Times are GPU events around back-to-back calls
// over copies of the weights that exceed the 32 MB cache (cold, as a layer finds them); the interleaved kernels'
// time includes the launch that interleaves their input.  The last table sums the calls of one decode window (its
// layers' formats, head included) on this card.  Exit code 1 if an output of rdna2_mmvq differs (the interleaved kernels
// add IQ4_XS in the one-column kernel's order, not native_mmvq's: they differ there by design).
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/rdna2_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

namespace {

struct Case { const char* name; int type, n_in, n_out, bytes, scale_at[2], calls; };   // calls: of this shape and format a window
const Case CASES[] = {
    {"qkv/q Q4_K", 12, 2048, 8192, 144, {0, 2}, 7},     {"qkv/q Q5_K", 13, 2048, 8192, 176, {0, 2}, 17},
    {"qkv/q IQ4_XS", 23, 2048, 8192, 136, {0, -1}, 16}, {"gate Q4_K", 12, 2048, 4096, 144, {0, 2}, 6},
    {"gate Q5_K", 13, 2048, 4096, 176, {0, 2}, 14},     {"gate IQ4_XS", 23, 2048, 4096, 136, {0, -1}, 10},
    {"out Q4_K", 12, 4096, 2048, 144, {0, 2}, 7},       {"out Q5_K", 13, 4096, 2048, 176, {0, 2}, 20},
    {"out Q6_K", 14, 4096, 2048, 210, {208, -1}, 9},    {"out IQ4_XS", 23, 4096, 2048, 136, {0, -1}, 4},
    {"head Q6_K", 14, 2048, 248320, 210, {208, -1}, 1}, {"odd rows Q5_K", 13, 2048, 2051, 176, {0, 2}, 0},
    {"odd rows Q6_K", 14, 4096, 1027, 210, {208, -1}, 0},
};
enum Var { REF, IL1, IL2, IL4, R1, R2, NVAR };
const char* const NAMES[NVAR] = {"native", "il r1", "il r2", "il r4", "rdna2 r1", "rdna2 r2"};

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("GPU error: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
void* dev_alloc(size_t n) { void* p = nullptr; ck(cudaMalloc(&p, n), "malloc"); return p; }

struct Io { void *xq, *xil; float* y; };

bool has(Var v, int T) {
    if (v == REF) return true;
    if (v <= IL4) return T >= 2 && (v != IL4 || T <= 4);
    return T >= 2;
}
void call(Var v, const Case& c, const void* w, const Io& io, int T, cudaStream_t s) {
    K::rdna2_mmvq_tune(v == R1 ? 1 : v == R2 ? 2 : 0);
    if (v >= IL1 && v <= IL4) {
        K::native_mmvq_il_tune(v == IL1 ? 1 : v == IL2 ? 2 : 4);
        K::native_q8_1_interleave(io.xq, io.xil, c.n_in, T, s);
        K::native_mmvq_il(c.type, w, io.xq, io.xil, io.y, c.n_in, c.n_out, T, s);
        K::native_mmvq_il_tune(0);
    } else {
        K::native_mmvq(c.type, w, io.xq, io.y, c.n_in, c.n_out, T, s);
    }
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(_WIN32)
    _putenv_s("STRATA_HIP_MMVQ_IL", "1");   // HIP: the interleaved kernels are opt-in (native_mmvq does not use them)
#else
    setenv("STRATA_HIP_MMVQ_IL", "1", 1);
#endif
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    ck(cudaSetDevice(argc > 2 ? std::atoi(argv[2]) : 0), "device");
    cudaDeviceProp pr{};
    int dev = 0;
    cudaGetDevice(&dev);
    ck(cudaGetDeviceProperties(&pr, dev), "properties");
    std::printf("%s, %d reps, us a call\n%-14s %2s", pr.name, reps, "case", "T");
    for (const char* n : NAMES) std::printf(" %9s", n);
    std::printf("\n");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    double window[9][NVAR] = {};
    long long bad = 0;
    for (const Case& c : CASES) {
        const size_t wbytes = (size_t) c.n_out * (c.n_in / 256) * c.bytes;
        std::mt19937 rng(77u + (unsigned) c.type * 131u + (unsigned) c.n_out);
        std::vector<uint32_t> raw(wbytes / 4 + 1);
        for (auto& v : raw) v = rng();
        auto* b = reinterpret_cast<uint8_t*>(raw.data());
        for (size_t k = 0; k < wbytes / c.bytes; ++k)
            for (int at : c.scale_at)
                if (at >= 0) {   // block scales: normal fp16 values, so that every output is finite
                    const uint32_t r = rng();
                    const uint16_t h = (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
                    std::memcpy(b + k * c.bytes + at, &h, 2);
                }
        const size_t copies = reps == 0 || c.calls == 0 ? 1 : (size_t(64) << 20) / wbytes + 1;
        std::vector<void*> w(copies);
        for (void*& p : w) { p = dev_alloc(wbytes); ck(cudaMemcpy(p, b, wbytes, cudaMemcpyHostToDevice), "weights"); }
        std::vector<float> x((size_t) 8 * c.n_in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (float& v : x) v = nd(rng);
        auto* xf = (float*) dev_alloc(x.size() * 4);
        ck(cudaMemcpy(xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        const Io io{dev_alloc(K::native_q8_1_bytes(c.n_in, 8)), dev_alloc(K::native_q8_1_il_bytes(c.n_in, 8)),
                    (float*) dev_alloc((size_t) 8 * c.n_out * 4)};
        K::quantize_q8_1_rows(xf, 8, c.n_in, io.xq, s);
        for (int T = 1; T <= 8; ++T) {
            std::vector<uint32_t> ref((size_t) T * c.n_out), out(ref.size());
            double us[NVAR] = {};
            bool diff[NVAR] = {};
            for (int v = 0; v < NVAR; ++v) {
                if (!has((Var) v, T)) continue;
                std::vector<uint32_t>& o = v == REF ? ref : out;
                ck(cudaMemset(io.y, 0xff, o.size() * 4), "memset");
                call((Var) v, c, w[0], io, T, s);
                ck(cudaStreamSynchronize(s), "run");
                ck(cudaMemcpy(o.data(), io.y, o.size() * 4, cudaMemcpyDeviceToHost), "read");
                if (v == REF) {
                    for (uint32_t u : ref) {
                        float f;
                        std::memcpy(&f, &u, 4);
                        if (!std::isfinite(f)) { std::printf("%s: the reference is not finite\n", c.name); return 1; }
                    }
                } else if (std::memcmp(ref.data(), out.data(), ref.size() * 4) != 0) {
                    diff[v] = true;
                    bad += v >= R1;
                    size_t n = 0;
                    double rms = 0, dmax = 0;   // against the reference's rms: 1e-7 is a rounding order, more is a wrong value
                    for (size_t i = 0; i < ref.size(); ++i) {
                        float a, d;
                        std::memcpy(&a, &ref[i], 4);
                        std::memcpy(&d, &out[i], 4);
                        n += ref[i] != out[i];
                        rms += (double) a * a;
                        dmax = std::isfinite(d) ? std::max(dmax, std::fabs((double) a - d)) : INFINITY;
                    }
                    std::printf("  %s T%d %s: %zu of %zu differ, worst %.1e of the rms\n", c.name, T, NAMES[v], n, ref.size(),
                                dmax / std::sqrt(rms / (double) ref.size()));
                }
            }
            if (reps > 0 && c.calls > 0) {
                const int n = c.n_out > 100000 ? std::max(10, reps / 10) : reps;
                std::vector<double> t[NVAR];
                for (int round = 0; round < 3; ++round)   // the variants interleaved, the median round of each
                    for (int v = 0; v < NVAR; ++v) {
                        if (!has((Var) v, T)) continue;
                        for (int i = 0; i < 8; ++i) call((Var) v, c, w[i % copies], io, T, s);
                        ck(cudaEventRecord(e0, s), "record");
                        for (int i = 0; i < n; ++i) call((Var) v, c, w[i % copies], io, T, s);
                        ck(cudaEventRecord(e1, s), "record");
                        ck(cudaEventSynchronize(e1), "wait");
                        float ms = 0;
                        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                        t[v].push_back(1000.0 * ms / n);
                    }
                for (int v = 0; v < NVAR; ++v) {
                    const Var src = has((Var) v, T) ? (Var) v : REF;
                    if (v == src) { std::sort(t[v].begin(), t[v].end()); us[v] = t[v][1]; }
                    window[T][v] += c.calls * us[src] / 1000.0;
                }
            }
            std::printf("%-14s %2d", c.name, T);
            for (int v = 0; v < NVAR; ++v) {
                if (!has((Var) v, T)) std::printf(" %9s", "-");
                else std::printf(" %8.1f%c", us[v], diff[v] ? '!' : ' ');
            }
            std::printf("\n");
        }
        for (void* p : w) cudaFree(p);
        cudaFree(xf); cudaFree(io.xq); cudaFree(io.xil); cudaFree(io.y);
    }
    if (reps > 0) {
        std::printf("\nms a window (all dense projections and the head on this card)\n%2s", "T");
        for (const char* n : NAMES) std::printf(" %9s", n);
        std::printf("\n");
        for (int T = 1; T <= 8; ++T) {
            std::printf("%2d", T);
            for (int v = 0; v < NVAR; ++v) std::printf(" %9.2f", window[T][v]);
            std::printf("\n");
        }
    }
    std::printf("\nrdna2_mmvq_bench: rdna2 %s (%lld outputs differ, marked !)\n", bad ? "DIFFERENT" : "bitwise ok", bad);
    return bad ? 1 : 0;
}
