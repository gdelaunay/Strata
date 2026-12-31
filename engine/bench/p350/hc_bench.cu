// bench/p350/hc_bench.cu - the Q8_0 hyper-connection read: fused_gr_read_multi's kernels against hc_tu117.
//
//   hc_bench parity FILE   every output to the bit: 1 to 8 tokens and a window of 12 (read in slices), with and without the pending write, no / BF16 / Q8_0
//                          inject rows.  Run it without STRATA_HC_TU117 first (writes today's outputs to FILE), then with STRATA_HC_TU117=1: compares the
//                          engine's own path (its repack, its dispatch) with FILE, and the prompt's dequantization of the rearranged matrices with the plain one
//   hc_bench speed         us a read, cold weights (another layer's at each launch).  STRATA_TSUM=1 STRATA_GR_Q8_DOWN_MODE=2 ... time fused_gr's variants
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/hc_tu117.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace k = strata::kernels;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)
constexpr int N = 2048, HC = 4, LR = 256, D = N * HC, MT = 12;
constexpr size_t BYTES = (size_t) D * LR / 32 * 34;
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
using Bufs = std::vector<std::pair<float*, size_t>>;
template <typename T> T* dev(size_t n) { T* p = nullptr; CK(cudaMalloc((void**) &p, n * sizeof(T) + 256)); return p; }
std::vector<uint8_t> q8(size_t values, uint32_t seed) {
    std::mt19937_64 rng(seed); std::uniform_real_distribution<float> u(1e-5f, 2e-3f);
    std::vector<uint8_t> w(values / 32 * 34 + 8);
    for (size_t i = 0; i + 8 <= w.size(); i += 8) { const uint64_t r = rng(); std::memcpy(&w[i], &r, 8); }
    for (size_t b = 0; b < values / 32; ++b) { const __half h = __float2half(b % 977 == 5 ? 3e-7f : u(rng)); std::memcpy(&w[b * 34], &h, 2); }   // a few subnormal scales
    w.resize(values / 32 * 34); return w;
}
float* floats(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed); std::normal_distribution<float> nd; std::vector<float> h(n); for (auto& x : h) x = scale * nd(rng);
    float* p = dev<float>(n); CK(cudaMemcpy(p, h.data(), n * 4, cudaMemcpyHostToDevice)); return p;
}
int main(int argc, char** argv) {
    const bool speed = argc > 1 && !std::strcmp(argv[1], "speed");
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    std::printf("%s, sm_%d%d, %d SM\n", p.name, p.major, p.minor, p.multiProcessorCount);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    const int L = speed ? 40 : 1;
    const bool soa = k::hc_tu117_on();
    std::vector<uint8_t*> down, up, inj;
    for (int l = 0; l < L; ++l) for (auto* v : {&down, &up, &inj}) {
        const auto h = q8(v == &inj ? (size_t) D * HC : (size_t) D * LR, 10 * l + (v == &down ? 0 : v == &up ? 1 : 2));
        v->push_back(dev<uint8_t>(h.size())); CK(cudaMemcpy(v->back(), h.data(), h.size(), cudaMemcpyHostToDevice));
    }
    std::vector<uint8_t*> sdown, sup;   // the same matrices, rearranged by the engine
    if (soa) for (int l = 0; l < L; ++l) for (const bool is_up : {false, true}) {
        auto* to = is_up ? &sup : &sdown;
        to->push_back(dev<uint8_t>(BYTES)); CK(cudaMemcpy(to->back(), (is_up ? up : down)[l], BYTES, cudaMemcpyDeviceToDevice));
        if (!k::fused_gr_hc_soa128_repack_inplace(to->back(), is_up ? LR : D, is_up ? D : LR, is_up, st)) { std::printf("repack refused\n"); return 1; }
    }
    std::vector<uint16_t> bf((size_t) D * HC); { std::mt19937 rng(3); std::normal_distribution<float> nd; for (auto& x : bf) { const float f = 0.02f * nd(rng); uint32_t b; std::memcpy(&b, &f, 4); x = b >> 16; } }
    uint16_t* w_inject = dev<uint16_t>(bf.size()); CK(cudaMemcpy(w_inject, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
    float *R0 = floats((size_t) MT * D, 1, 1.0f), *bo = floats((size_t) MT * N, 2, 0.5f), *ip = floats(MT * HC, 4, 2.0f), *wn = floats(D, 5, 1.0f);
    float *R = dev<float>((size_t) MT * D), *lo = dev<float>(MT * LR), *rs = dev<float>(MT * HC), *io = dev<float>(MT * HC), *mixed = dev<float>((size_t) MT * N), *scratch = dev<float>((size_t) MT * D);
    const auto args = [&](int l, int T, bool apply, int inject, bool re) {
        std::vector<k::FusedGrArgs> a(T);
        for (int t = 0; t < T; ++t) {
            a[t].R = a[t].R_out = R + (size_t) t * D; a[t].apply = apply && t != 5; a[t].bo_prev = bo + (size_t) t * N; a[t].inj_prev = ip + t * HC; a[t].w_norm = wn;
            a[t].lo = lo + t * LR; a[t].rs = rs + t * HC; a[t].mixed = mixed + (size_t) t * N; a[t].q8_down = (re ? sdown : down)[l]; a[t].q8_up = (re ? sup : up)[l];
            if (inject) { a[t].inject_out = io + t * HC; a[t].w_inject = w_inject; if (inject == 2) a[t].q8_inject = inj[l]; }
        }
        return a;
    };
    const auto old_read = [&](const std::vector<k::FusedGrArgs>& a) { (void) k::fused_gr_read_multi(a.data(), (int) a.size(), scratch, st); };
    const auto new_down = [&](const std::vector<k::FusedGrArgs>& a) { k::hc_tu117_down(a.data(), (int) a.size(), scratch, st); };
    const auto new_up = [&](const std::vector<k::FusedGrArgs>& a) { k::hc_tu117_up(a.data(), (int) a.size(), scratch, st); };
    if (!speed) {
        const bool mode = soa;
        std::vector<uint32_t> ref, out;
        const auto read = [&](float* q, size_t c) { const size_t at = out.size(); out.resize(at + c); CK(cudaMemcpy(&out[at], q, c * 4, cudaMemcpyDeviceToHost)); };
        int bad = 0, n = 0;
        for (int v = 0; v < 2; ++v) {
            if (v == 0 && mode) {
                std::FILE* f = std::fopen(argv[2], "rb"); std::fseek(f, 0, SEEK_END); ref.resize(std::ftell(f) / 4); std::rewind(f);
                if (std::fread(ref.data(), 4, ref.size(), f) != ref.size()) return 1;
                std::fclose(f); continue;
            }
            if (v && !mode) break;
            out.clear();
            for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 12}) for (int apply = 0; apply < 2; ++apply) for (int inject = 0; inject < 3; ++inject) {
                CK(cudaMemcpy(R, R0, (size_t) MT * D * 4, cudaMemcpyDeviceToDevice));
                for (auto [q, c] : Bufs{{mixed, (size_t) MT * N}, {io, (size_t) MT * HC}, {rs, (size_t) MT * HC}}) CK(cudaMemset(q, 0, c * 4));
                const auto a = args(0, T, apply, inject, v == 1 && soa);
                old_read(a);
                CK(cudaStreamSynchronize(st));
                const size_t at = out.size();
                read(mixed, (size_t) T * N); read(io, (size_t) T * HC); read(rs, (size_t) T * HC); read(R, (size_t) T * D);
                if (v == 0) continue;
                size_t d = 0, first = 0; for (size_t i = at; i < out.size(); ++i) if (out[i] != ref[i]) { if (!d) first = i - at; ++d; }
                ++n; if (d) { ++bad; std::printf("DIFFERENT T=%d apply=%d inject=%d: %zu / %zu, first %zu\n", T, apply, inject, d, out.size() - at, first); }
            }
            if (v == 0) { ref = out; std::FILE* f = std::fopen(argv[2], "wb"); std::fwrite(ref.data(), 4, ref.size(), f); std::fclose(f); }
        }
        if (soa) for (int w = 0; w < 2; ++w) {
            const size_t c = (size_t) D * LR; uint16_t* b = dev<uint16_t>(c); std::vector<uint16_t> x(c), y(c);
            k::fused_gr_dequant_q8_0(w ? up[0] : down[0], b, (int64_t) c / 32, st); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(x.data(), b, c * 2, cudaMemcpyDeviceToHost));
            k::fused_gr_dequant_q8_0(w ? sup[0] : sdown[0], b, (int64_t) c / 32, st); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(y.data(), b, c * 2, cudaMemcpyDeviceToHost));
            ++n; if (x != y) { ++bad; std::printf("DIFFERENT dequantization, %s\n", w ? "up" : "down"); }
        }
        std::printf(mode ? "%d checks, %d different\n" : "reference written\n", n, bad); return bad != 0;
    }
    const auto time = [&](const std::function<void(const std::vector<k::FusedGrArgs>&)>& f, int T) {
        cudaGraph_t g; cudaGraphExec_t ge; CK(cudaMemcpy(R, R0, (size_t) MT * D * 4, cudaMemcpyDeviceToDevice));
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed)); for (int l = 0; l < L; ++l) f(args(l, T, true, 2, soa)); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        double best = 1e9; for (int r = 0; r < 8; ++r) { CK(cudaStreamSynchronize(st)); const double t0 = now(); CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); if (r) best = std::min(best, now() - t0); }
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); return best * 1e6 / L;
    };
    for (int T : {1, 2, 3, 4, 8}) {
        const double a = time(old_read, T);
        std::printf("T=%d  %7.1f us, %5.1f GB/s", T, a, 2 * BYTES / a / 1e3);
        if (soa) { const double dn = time(new_down, T), u = time(new_up, T); std::printf(" (down %.1f us, up %.1f us)", dn, u); }
        std::printf("\n");
    }
    return 0;
}
