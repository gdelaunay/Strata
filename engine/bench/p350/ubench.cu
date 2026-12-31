// bench/p350/ubench.cu - what a TU117 (T1000, no tensor cores) can really do, in about a minute.  No model needed.
// One "name value unit" line per figure.   nvcc -O3 -std=c++17 -arch=sm_75 ubench.cu -o ubench && ./ubench
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double now() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }
#define CK(e) do { const cudaError_t e_ = (e); if (e_ != cudaSuccess) { std::fprintf(stderr, "ubench line %d: %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

constexpr int UNR = 32, LOOPS = 4096, THREADS = 256;
enum Op { kFfma, kHfma2, kDp4a, kImad, kTile, kMmaF16, kMmaS8, kOps };
const char* const kNames[kOps] = {"ffma", "hfma2", "dp4a", "imad", "ffma_tile_half_inputs", "mma_f16_m16n8k8", "mma_s8_m8n8k16"};
const double kMacs[kOps] = {1, 2, 4, 1, 1, 32, 32};   // multiplications per lane and instruction

template <class T> __device__ __forceinline__ void keep(T& v) { asm volatile("" : "+r"(v)); }

template <int OP>
__global__ void __launch_bounds__(THREADS) op_kernel(uint32_t* out, uint32_t seed) {
    const uint32_t t = threadIdx.x + seed;
    uint32_t sink = 0;
    if constexpr (OP == kFfma || OP == kTile) {
        float a[8];
        for (int i = 0; i < 8; ++i) a[i] = (float) (t + i) * 1e-9f;
        float b = 1.0f - (float) seed * 1e-9f, b2 = b * 0.5f, c = (float) t * 1e-9f;
        const __half2 h2 = __floats2half2_rn(b, b2); uint32_t h = *reinterpret_cast<const uint32_t*>(&h2);
        for (int l = 0; l < LOOPS; ++l) {
#pragma unroll
            for (int u = 0; u < UNR; ++u) {
                if constexpr (OP == kTile) {   // two halves widened for eight products: an 8 x 8 register tile's ratio
                    if ((u & 7) == 0) { keep(h); const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h)); b = f.x; b2 = f.y; }
                    a[u & 7] = fmaf(a[u & 7], (u & 1) ? b : b2, c);
                } else a[u & 7] = fmaf(a[u & 7], b, c);
            }
        }
        float s = 0; for (int i = 0; i < 8; ++i) s += a[i];
        sink = __float_as_uint(s);
    } else if constexpr (OP == kHfma2) {
        __half2 a[8];
        for (int i = 0; i < 8; ++i) a[i] = __floats2half2_rn((float) i * 1e-3f, (float) (t & 7) * 1e-3f);
        const __half2 b = __floats2half2_rn(0.99f - (float) (seed & 1) * 0.01f, 0.98f), c = __floats2half2_rn((float) (t & 3) * 1e-3f, 1e-3f);
        for (int l = 0; l < LOOPS; ++l) {
#pragma unroll
            for (int u = 0; u < UNR; ++u) a[u & 7] = __hfma2(a[u & 7], b, c);
        }
        for (int i = 0; i < 8; ++i) sink += *reinterpret_cast<const uint32_t*>(&a[i]);
    } else if constexpr (OP == kDp4a || OP == kImad) {
        int a[8];
        for (int i = 0; i < 8; ++i) a[i] = (int) (t * (i + 3));
        const int c = (int) (t * 0x01020305u);
        for (int l = 0; l < LOOPS; ++l) {
#pragma unroll
            for (int u = 0; u < UNR; ++u) {
                if constexpr (OP == kDp4a) a[u & 7] = __dp4a(a[u & 7], c, a[(u + 1) & 7]);
                else a[u & 7] = a[u & 7] * c + a[(u + 1) & 7];
            }
        }
        for (int i = 0; i < 8; ++i) sink += (uint32_t) a[i];
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    else if constexpr (OP == kMmaF16) {
        float c[4][4];
        for (int k = 0; k < 4; ++k) for (int i = 0; i < 4; ++i) c[k][i] = (float) (t & (7 + i)) * 1e-6f;
        uint32_t a0 = 0x2C002C00u + (t & 3), a1 = 0x2C012C01u, b = 0x2C022C02u + (seed & 1);
        for (int l = 0; l < LOOPS / 8; ++l) {
#pragma unroll
            for (int u = 0; u < UNR; ++u) {
                float* q = c[u & 3];
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                             : "+f"(q[0]), "+f"(q[1]), "+f"(q[2]), "+f"(q[3]) : "r"(a0), "r"(a1), "r"(b));
            }
        }
        for (int k = 0; k < 4; ++k) for (int i = 0; i < 4; ++i) sink += __float_as_uint(c[k][i]);
    } else if constexpr (OP == kMmaS8) {
        int c[4][2];
        for (int k = 0; k < 4; ++k) for (int i = 0; i < 2; ++i) c[k][i] = (int) (t + i + k);
        uint32_t a = t * 0x01010101u, b = t * 0x01030201u + seed;
        for (int l = 0; l < LOOPS / 8; ++l) {
#pragma unroll
            for (int u = 0; u < UNR; ++u) {
                int* q = c[u & 3];
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(q[0]), "+r"(q[1]) : "r"(a), "r"(b));
            }
        }
        for (int k = 0; k < 4; ++k) for (int i = 0; i < 2; ++i) sink += (uint32_t) c[k][i];
    }
#endif
    if (sink == 0x9E3779B9u) out[t & 255] = sink;
}

template <int OP> void run_op(uint32_t* d, int sms, int cc) {
    if (OP >= kMmaF16 && cc < 75) return;
    const int blocks = sms * 4 * 8;   // 1024 threads an SM, eight waves of blocks
    CK(cudaDeviceSynchronize());
    op_kernel<OP><<<blocks, THREADS>>>(d, 1); CK(cudaDeviceSynchronize());
    double best = 1e9;
    for (int r = 0; r < 5; ++r) {
        const double t0 = now();
        for (int k = 0; k < 4; ++k) op_kernel<OP><<<blocks, THREADS>>>(d, 2 + r);
        CK(cudaDeviceSynchronize());
        best = std::min(best, now() - t0);
    }
    const double loops = OP >= kMmaF16 ? LOOPS / 8 : LOOPS;
    const double lanes = 4.0 * blocks * THREADS * loops * UNR;
    std::printf("%-28s %8.3f Tmult/s\n", kNames[OP], lanes * kMacs[OP] / best / 1e12);
}

// shared memory read 16 bytes a lane, FP16 -> FP32 conversions, 32-bit shuffles: what feeds the registers of a tile kernel
enum Feed { kShared128, kShared128Same, kCvt, kShfl };
template <int F>
__global__ void __launch_bounds__(THREADS) feed_kernel(uint32_t* out, uint32_t seed) {
    __shared__ __align__(16) uint4 s[1024];
    const uint32_t t = threadIdx.x;
    for (uint32_t i = t; i < 1024; i += THREADS) s[i] = make_uint4(i, i + seed, i ^ 5u, i * 3u);
    __syncthreads();
    uint32_t a[4] = {t, t + 1, t + 2, seed}; float f[8] = {};
    for (int l = 0; l < LOOPS / 4; ++l) {
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            if constexpr (F == kShared128 || F == kShared128Same) {   // Same: every lane of a warp reads the same 16 bytes
                const uint4 v = s[((F == kShared128 ? t : t >> 5) * 4 + (a[3] & 1u) + u * 17) & 1023];
                a[0] ^= v.x; a[1] ^= v.y; a[2] ^= v.z; a[3] += v.w;
            } else if constexpr (F == kCvt) {
                keep(a[u & 3]); const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&a[u & 3])); f[u & 7] += g.x; f[(u + 1) & 7] += g.y;
            } else a[u & 3] = __shfl_xor_sync(0xffffffffu, a[u & 3], 1 + (u & 15));
        }
    }
    uint32_t x = a[0] ^ a[1] ^ a[2] ^ a[3];
    for (int i = 0; i < 8; ++i) x ^= __float_as_uint(f[i]);
    if (x == 0x9E3779B9u) out[t] = x;
}
template <int F> void run_feed(const char* name, double per, const char* unit, uint32_t* d, int sms) {
    const int blocks = sms * 4 * 4;
    double best = 1e9;
    for (int r = 0; r < 5; ++r) {
        CK(cudaDeviceSynchronize()); const double t0 = now();
        for (int k = 0; k < 4; ++k) feed_kernel<F><<<blocks, THREADS>>>(d, 2 + r);
        CK(cudaDeviceSynchronize()); if (r) best = std::min(best, now() - t0);
    }
    std::printf("%-28s %8.1f %s\n", name, 4.0 * blocks * THREADS * (LOOPS / 4) * UNR * per / best / 1e9, unit);
}

__global__ void read_kernel(const uint4* __restrict__ p, size_t n, uint32_t* out) {
    uint32_t s = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i); s ^= v.x + v.y + v.z + v.w;
    }
    if (s == 0x9E3779B9u) out[threadIdx.x & 255] = s;
}
__global__ void nop_kernel(uint32_t* p, int i) { if (i < 0 && threadIdx.x == 0) *p = 1; }
__global__ void bell_kernel(volatile uint32_t* ring, volatile uint32_t* ack, int n) {   // rings the host n times and waits for its answer
    if (threadIdx.x) return;
    for (int i = 1; i <= n; ++i) { *ring = (uint32_t) i; __threadfence_system(); while (*ack < (uint32_t) i) {} }
}
}  // namespace

int main() {
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    const int cc = p.major * 10 + p.minor;
    std::printf("card %s sm_%d, %d SM\n", p.name, cc, p.multiProcessorCount);
    uint32_t* d = nullptr;
    CK(cudaMalloc((void**) &d, 4096));
    run_op<kFfma>(d, p.multiProcessorCount, cc); run_op<kTile>(d, p.multiProcessorCount, cc);
    run_op<kHfma2>(d, p.multiProcessorCount, cc); run_op<kDp4a>(d, p.multiProcessorCount, cc);
    run_op<kImad>(d, p.multiProcessorCount, cc); run_op<kMmaF16>(d, p.multiProcessorCount, cc);
    run_op<kMmaS8>(d, p.multiProcessorCount, cc);

    run_feed<kShared128>("shared_read_128", 16, "GB/s", d, p.multiProcessorCount);
    run_feed<kShared128Same>("shared_read_128_uniform", 16, "GB/s", d, p.multiProcessorCount);
    run_feed<kCvt>("half_to_float", 2, "Gvalues/s", d, p.multiProcessorCount);
    run_feed<kShfl>("shuffle_32", 1, "Gvalues/s", d, p.multiProcessorCount);

    size_t fr = 0, tot = 0; CK(cudaMemGetInfo(&fr, &tot));
    const size_t bytes = std::min<size_t>((fr / 2) & ~(size_t) 0xFFFFF, 1024ull << 20);
    uint4* m = nullptr; CK(cudaMalloc((void**) &m, bytes)); CK(cudaMemset(m, 1, bytes));
    for (int th : {128, 256, 512}) {
        double best = 1e9;
        for (int r = 0; r < 5; ++r) {
            CK(cudaDeviceSynchronize()); const double t0 = now();
            read_kernel<<<p.multiProcessorCount * (1024 / th), th>>>(m, bytes / 16, d);
            CK(cudaDeviceSynchronize()); best = std::min(best, now() - t0);
        }
        std::printf("vram_read_%-18d %8.1f GB/s\n", th, bytes / best / 1e9);
    }
    {   // one small launch after another: in a stream, then as a captured graph
        const int n = 400; double best = 1e9, bg = 1e9;
        for (int r = 0; r < 5; ++r) { CK(cudaDeviceSynchronize()); const double t0 = now(); for (int i = 0; i < n; ++i) nop_kernel<<<1, 32>>>(d, i); CK(cudaDeviceSynchronize()); best = std::min(best, now() - t0); }
        cudaStream_t s; CK(cudaStreamCreate(&s)); cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < n; ++i) nop_kernel<<<1, 32, 0, s>>>(d, i);
        CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        for (int r = 0; r < 6; ++r) { CK(cudaStreamSynchronize(s)); const double t0 = now(); CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s)); if (r) bg = std::min(bg, now() - t0); }
        std::printf("launch_stream                %8.2f us\nlaunch_graph                 %8.2f us\n", best / n * 1e6, bg / n * 1e6);
    }
    {
        void* h = nullptr; const size_t n = 256ull << 20; CK(cudaMallocHost(&h, n)); std::memset(h, 1, n);
        const size_t nn = std::min(n, bytes);
        for (int dir = 0; dir < 2; ++dir) {
            double best = 1e9;
            for (int r = 0; r < 4; ++r) { const double t0 = now(); if (dir == 0) CK(cudaMemcpy(m, h, nn, cudaMemcpyHostToDevice)); else CK(cudaMemcpy(h, m, nn, cudaMemcpyDeviceToHost)); best = std::min(best, now() - t0); }
            std::printf("%-28s %8.2f GB/s\n", dir ? "pcie_device_to_host" : "pcie_host_to_device", nn / best / 1e9);
        }
        uint32_t* hd = nullptr; CK(cudaHostGetDevicePointer((void**) &hd, h, 0));   // the card reads the page-locked RAM itself
        double best = 1e9;
        for (int r = 0; r < 3; ++r) { CK(cudaDeviceSynchronize()); const double t0 = now(); read_kernel<<<p.multiProcessorCount * 4, 256>>>((const uint4*) hd, nn / 16, d); CK(cudaDeviceSynchronize()); best = std::min(best, now() - t0); }
        std::printf("pcie_read_by_kernel          %8.2f GB/s\n", nn / best / 1e9);
        volatile uint32_t* q = (volatile uint32_t*) h; q[0] = 0; q[64] = 0; const int n2 = 2000;
        CK(cudaDeviceSynchronize());
        bell_kernel<<<1, 32>>>(hd, hd + 64, 1); while (q[0] < 1) {} q[64] = 1; CK(cudaDeviceSynchronize());
        q[0] = 0; q[64] = 0; bell_kernel<<<1, 32>>>(hd, hd + 64, n2);
        while (q[0] < 1) {}
        const double t0 = now();
        for (uint32_t i = 1; i <= (uint32_t) n2; ++i) { while (q[0] < i) {} q[64] = i; }
        CK(cudaDeviceSynchronize());
        std::printf("doorbell_round_trip          %8.2f us\n", (now() - t0) / n2 * 1e6);
        CK(cudaFreeHost(h));
    }
    return 0;
}
