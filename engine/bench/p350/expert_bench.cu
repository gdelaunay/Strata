// bench/p350/expert_bench.cu - the prompt path's expert kernels at this model's shapes (n_embd 2048, n_ff 512): time and products per second
// against the rows an expert gets (a 512-token chunk routes ~16 rows to an expert, a 3,000-token super-chunk ~94).
//   expert_bench [entries]      default 4096 entries a call (512 tokens x 8 experts)
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)

struct Fmt { int id, bytes; const char* name; };   // bytes of a 256-value block
const Fmt kFmt[] = {{16, 66, "IQ2_XXS"}, {17, 74, "IQ2_XS"}, {18, 98, "IQ3_XXS"}, {21, 110, "IQ3_S"}, {22, 82, "IQ2_S"}, {29, 56, "IQ1_M"}};
const Fmt& fmt(int id) { for (const Fmt& f : kFmt) if (f.id == id) return f; std::exit(2); }

void random_rows(int type, int64_t values, std::mt19937& rng, uint8_t* out) {
    const Fmt& f = fmt(type);
    for (int64_t i = 0; i < values / 256 * f.bytes; ++i) out[i] = (uint8_t) rng();
    for (int64_t b = 0; b < values / 256; ++b) {   // a small finite scale
        const uint16_t d = (uint16_t) (0x1000 + (rng() & 0x7ff));
        uint8_t* p = out + b * f.bytes;
        if (type != 29) { std::memcpy(p, &d, 2); continue; }
        for (int i = 0; i < 4; ++i) p[48 + 2 * i + 1] = (uint8_t) ((p[48 + 2 * i + 1] & 0x0f) | (((d >> (4 * i)) & 15) << 4));   // IQ1_M: spread over the top nibbles
    }
}

int main(int argc, char** argv) {
    const int entries = argc > 1 ? std::atoi(argv[1]) : 4096, NB = 16, T = 512;
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("%s, %d SM ; %d lignes par appel ; ms, puis 1e12 mult/s\n%-18s", p.name, p.multiProcessorCount, entries, "gate-up / down");
    const int sizes[] = {8, 16, 32, 48, 64, 96, 128, 256};
    for (int n : sizes) std::printf("%16d", n);
    std::printf("   lignes par expert\n");
    const int pairs[][2] = {{21, 21}, {16, 21}, {22, 21}, {17, 21}, {29, 16}, {18, 18}};
    std::mt19937 rng(3);
    for (const auto& pr : pairs) {
        const k::NativeExpertLayout L = k::native_expert_layout(pr[0], pr[1], 2048, 512);
        const size_t slot = (L.bytes + 255) & ~(size_t) 255;
        std::vector<uint8_t> h(slot * NB);
        for (int b = 0; b < NB; ++b) {
            random_rows(pr[0], (int64_t) 2 * 512 * 2048, rng, h.data() + slot * b);
            random_rows(pr[1], (int64_t) 2048 * 512, rng, h.data() + slot * b + L.down_off);
        }
        uint8_t *blobs, *xq, *scr;
        float *x, *out;
        unsigned long long* ptr;
        int32_t *start, *n, *dst, *tok;
        CK(cudaMalloc(&blobs, h.size())); CK(cudaMemcpy(blobs, h.data(), h.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&x, (size_t) T * 2048 * 4)); CK(cudaMalloc(&xq, (size_t) T * 64 * 36)); CK(cudaMalloc(&out, (size_t) entries * 2048 * 4));
        CK(cudaMalloc(&scr, k::native_expert_scratch_bytes(entries, 512))); CK(cudaMalloc(&ptr, (size_t) entries * 8)); CK(cudaMalloc(&start, (size_t) (entries + 1) * 4));
        CK(cudaMalloc(&n, 4)); CK(cudaMalloc(&dst, (size_t) entries * 4)); CK(cudaMalloc(&tok, (size_t) entries * 4));
        std::normal_distribution<float> nd;
        std::vector<float> hx((size_t) T * 2048);
        for (auto& v : hx) v = nd(rng);
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        k::native_expert_i8_quantize(x, T, 2048, xq, nullptr);
        std::printf("%-8s/ %-8s", fmt(pr[0]).name, fmt(pr[1]).name);
        for (int per : sizes) {
            const int ng = entries / per;
            std::vector<unsigned long long> hp;
            std::vector<int32_t> hs(1, 0), hd((size_t) entries), ht((size_t) entries);
            for (int g = 0; g < ng; ++g) { hp.push_back((unsigned long long) (blobs + slot * (size_t) (g % NB))); hs.push_back(hs.back() + per); }
            std::iota(hd.begin(), hd.end(), 0);
            for (auto& t : ht) t = (int32_t) (rng() % T);
            CK(cudaMemcpy(ptr, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(start, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(n, &ng, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dst, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(tok, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
            double best = 1e9;
            for (int i = 0; i < 4; ++i) {
                CK(cudaDeviceSynchronize());
                const auto a = std::chrono::steady_clock::now();
                k::native_expert_i8(L, ptr, start, n, dst, tok, ng, entries, xq, scr, out, nullptr);
                CK(cudaDeviceSynchronize());
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
                if (i > 0 && ms < best) best = ms;
            }
            std::printf("  %6.2f (%5.3f)", best, (double) ng * per * 3 * 2048 * 512 / best * 1e-9);
        }
        std::printf("\n");
        for (void* q : {(void*) blobs, (void*) x, (void*) xq, (void*) out, (void*) scr, (void*) ptr, (void*) start, (void*) n, (void*) dst, (void*) tok}) cudaFree(q);
    }
    return 0;
}
