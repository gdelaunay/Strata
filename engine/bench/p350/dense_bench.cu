// bench/p350/dense_bench.cu - the decode's dense projections: today's kernels against dense_tu117, cold weights.
//
//   dense_bench parity          every kernel against native_mmvq, bit for bit
//   dense_bench speed [shape]   us a product, GB/s of weights, GB/s an SM; each launch reads another copy of the matrix (nothing stays in L2)
#include "strata/kernels/dense_tu117.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)

struct Shape { const char* name; int type, n_in, n_out, layers; };   // the model's matrices and how many a window reads
const Shape kShapes[] = {{"qkv", 12, 2048, 8192, 30}, {"gate", 12, 2048, 4096, 30}, {"out", 13, 4096, 2048, 40}, {"q", 23, 2048, 8192, 10}, {"qkv_q5", 13, 2048, 8192, 0},   // qkv_q5: today's one-column Q4_K kernel of sm_75 has this one's shape (Pascal cards take another)
                        
                         {"sh_gate", 8, 2048, 512, 80}, {"sh_down", 8, 512, 2048, 40}};

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
uint16_t f2h(float f) { __half h = __float2half(f); uint16_t b; std::memcpy(&b, &h, 2); return b; }

// random codes with finite scales: every byte pattern of the codes and block scales occurs
std::vector<uint8_t> blocks(const Shape& s, uint32_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> w(k::native_mmvq_weight_bytes(s.type, s.n_in, s.n_out));
    for (size_t i = 0; i + 8 <= w.size(); i += 8) { const uint64_t r = rng(); std::memcpy(&w[i], &r, 8); }
    const size_t bs = s.type == 12 ? 144 : s.type == 13 ? 176 : s.type == 23 ? 136 : 34;
    std::uniform_real_distribution<float> u(1e-4f, 3e-3f);
    for (size_t b = 0; b < w.size(); b += bs) {
        const uint16_t d = f2h(u(rng)), m = f2h(u(rng));
        std::memcpy(&w[b], &d, 2);
        if (s.type == 12 || s.type == 13) std::memcpy(&w[b + 2], &m, 2);
    }
    return w;
}

template <typename T> T* dev(size_t n) { T* p = nullptr; CK(cudaMalloc((void**) &p, n * sizeof(T) + 256)); return p; }

cudaStream_t g_st = nullptr;
struct Set {   // one shape: C copies as GGUF blocks and in STRATA_Q45_PACKED's planes, the inputs, the outputs
    Shape s; int C; size_t bytes, pbytes; uint8_t *gguf, *planes; float *x, *y; void *xq, *xil;
    static constexpr int MT = 12;
    Set(const Shape& sh, int c) : s(sh), C(c) {
        bytes = k::native_mmvq_weight_bytes(s.type, s.n_in, s.n_out);
        pbytes = s.type == 8 ? 256 : k::native_q45_k_packed_bytes(s.type, s.n_in, s.n_out);
        gguf = dev<uint8_t>(bytes * C); planes = dev<uint8_t>((pbytes + 255) / 256 * 256 * C);
        for (int i = 0; i < C; ++i) {
            const auto w = blocks(s, 100 + i);
            CK(cudaMemcpy(gguf + bytes * i, w.data(), bytes, cudaMemcpyHostToDevice));
            std::vector<uint8_t> p(pbytes);
            if (s.type != 8) k::native_q45_k_pack_host(s.type, w.data(), p.data(), s.n_in, s.n_out);
            CK(cudaMemcpy(plane(i), p.data(), pbytes, cudaMemcpyHostToDevice));
        }
        std::vector<float> h((size_t) s.n_in * MT);
        std::mt19937 rng(7); std::normal_distribution<float> nd;
        for (size_t i = 0; i < h.size(); ++i) h[i] = nd(rng) * (i % 97 == 0 ? 20.0f : 1.0f);
        x = dev<float>(h.size()); CK(cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        y = dev<float>((size_t) s.n_out * MT);
        xq = dev<uint8_t>(k::native_q8_1_bytes(s.n_in, MT)); xil = dev<uint8_t>(k::native_q8_1_il_bytes(s.n_in, 8) * 2);
    }
    uint8_t* plane(int i) const { return planes + (pbytes + 255) / 256 * 256 * i; }
    ~Set() { cudaFree(gguf); cudaFree(planes); cudaFree(x); cudaFree(y); cudaFree(xq); cudaFree(xil); }
    void inputs(int T) {
        k::native_quantize_q8_1(x, xq, s.n_in, T, g_st);
        if (T >= 2 && T <= 8) k::native_q8_1_interleave(xq, xil, s.n_in, T, g_st);
        CK(cudaDeviceSynchronize());
    }
};
using Run = std::function<void(int copy, void* stream)>;

double time_us(const Set& q, const Run& f, cudaStream_t st) {   // in a captured graph, as the engine runs them
    const int reps = std::max(1, 96 / q.C);
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    for (int r = 0; r < reps; ++r) for (int i = 0; i < q.C; ++i) f(i, st);
    CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    double best = 1e9;
    for (int r = 0; r < 6; ++r) {
        CK(cudaStreamSynchronize(st)); const double t0 = now();
        CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));
        if (r) best = std::min(best, now() - t0);
    }
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
    return best * 1e6 / (reps * q.C);
}
std::vector<std::pair<std::string, Run>> variants(const Set& q, int T, bool all) {
    std::vector<std::pair<std::string, Run>> v;
    const Shape s = q.s;
    const auto il = [&q, s, T](int rows, int pf) { return [&q, s, T, rows, pf](int i, void* st) {
        k::native_mmvq_il_tune(rows); k::native_mmvq_il_pf(pf);
        k::native_mmvq_il(s.type, q.gguf + q.bytes * i, q.xq, q.xil, q.y, s.n_in, s.n_out, T, st);
        k::native_mmvq_il_tune(0); k::native_mmvq_il_pf(-1); }; };
    v.push_back({"native_mmvq", [&q, s, T](int i, void* st) { k::native_mmvq(s.type, q.gguf + q.bytes * i, q.xq, q.y, s.n_in, s.n_out, T, st); }});
    if (s.type != 8 && T <= 8) {
        const int r75 = k::native_mmvq_il_rows_for(75, s.type, T, s.n_out);
        if (r75) v.push_back({"il, table sm_75 (" + std::to_string(r75) + ")", il(r75, 0)});
        if (all) for (int r : {1, 2, 4}) for (int pf : {0, 3, 4, 6})
            v.push_back({"il rows " + std::to_string(r) + " pf " + std::to_string(pf), il(r, pf)});
        v.push_back({"packed (sm_121)", [&q, s, T](int i, void* st) {
            k::native_q45_k_packed_register(s.type, q.gguf + q.bytes * i, q.plane(i), s.n_in, s.n_out);
            k::native_mmvq_il(s.type, q.gguf + q.bytes * i, q.xq, T >= 2 ? q.xil : nullptr, q.y, s.n_in, s.n_out, T, st);
            k::native_q45_k_packed_unregister(q.gguf + q.bytes * i); }});
    }
    for (int var = 0; var < k::dense_tu117_variants(); ++var)
        if (k::dense_tu117_supported(s.type, q.gguf, s.n_in, s.n_out, T))
            v.push_back({"tu117 v" + std::to_string(var), [&q, s, T, var](int i, void* st) {
                k::dense_tu117_mmvq(s.type, q.gguf + q.bytes * i, q.xq, q.y, s.n_in, s.n_out, T, st, var); }});
    return v;
}
int parity() {
    int bad = 0, n = 0;
    for (const Shape& s : kShapes) {
        Set q(s, 1);
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 12}) {
            q.inputs(T);
            const size_t nb = (size_t) s.n_out * T * 4;
            std::vector<uint32_t> ref((size_t) s.n_out * T), got(ref.size());
            // the bits sm_75 gives: native_mmvq's exact layout.  A Pascal card has its own Q4_K kernel up to 4 columns, and IQ4_XS from 2 columns on scales in
            // another order than one column and the interleaved kernels (which sm_75 takes): 8 columns at once for the first, one by one for the second
            if (s.type == 23) for (int c = 0; c < T; ++c) k::native_mmvq(s.type, q.gguf, (uint8_t*) q.xq + k::native_q8_1_bytes(s.n_in, 1) * c, q.y + (size_t) c * s.n_out, s.n_in, s.n_out, 1, g_st);
            else { q.inputs(std::max(T, 8)); k::native_mmvq(s.type, q.gguf, q.xq, q.y, s.n_in, s.n_out, std::max(T, 8), g_st); }
            CK(cudaDeviceSynchronize()); CK(cudaMemcpy(ref.data(), q.y, nb, cudaMemcpyDeviceToHost)); q.inputs(T);
            for (auto& [name, f] : variants(q, T, true)) {
                CK(cudaMemset(q.y, 0xFF, nb)); f(0, g_st); CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(got.data(), q.y, nb, cudaMemcpyDeviceToHost));
                if (name == "native_mmvq" && (s.type == 12 || s.type == 23)) continue;
                size_t d = 0; for (size_t i = 0; i < ref.size(); ++i) d += ref[i] != got[i];
                ++n; if (d) { ++bad; std::printf("DIFFERENT %-8s T=%-2d %-24s %zu / %zu\n", s.name, T, name.c_str(), d, ref.size()); }
            }
        }
    }
    std::printf("%d checks, %d different\n", n, bad);
    return bad != 0;
}
int main(int argc, char** argv) {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    std::printf("%s, sm_%d%d, %d SM\n", p.name, p.major, p.minor, p.multiProcessorCount);
    CK(cudaStreamCreate(&g_st));
    const std::string mode = argc > 1 ? argv[1] : "parity";
    if (mode == "parity") return parity();
    const std::string only = argc > 2 ? argv[2] : "all"; const bool all = argc > 3;
        for (const Shape& s : kShapes) {
        if (only != "all" && only != s.name) continue;
        const size_t bytes = k::native_mmvq_weight_bytes(s.type, s.n_in, s.n_out);
        Set q(s, (int) std::clamp<size_t>((96u << 20) / bytes, 8, 48));
        for (int T : {1, 2, 3, 4}) {
            q.inputs(T);
            std::printf("%s %dx%d type %d, T=%d\n", s.name, s.n_in, s.n_out, s.type, T);
            for (auto& [name, f] : variants(q, T, all)) {
                const double us = time_us(q, f, g_st), gb = bytes / us / 1e3;
                std::printf("   %-24s %8.1f us %7.1f GB/s %6.2f GB/s/SM\n", name.c_str(), us, gb, gb / p.multiProcessorCount);
            }
        }
        std::fflush(stdout);
    }
    return 0;
}
