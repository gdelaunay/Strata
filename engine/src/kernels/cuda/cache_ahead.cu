// See strata/kernels/cache_ahead.hpp.
#include "strata/kernels/cache_ahead.hpp"

#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL)
namespace strata::kernels {
bool cache_ahead_build(const std::vector<CacheAheadStep>&, CacheAheadPlan&) { return false; }
void cache_ahead_free(CacheAheadPlan&) {}
bool cache_ahead_launch(const CacheAheadPlan&, const uint32_t*, int, void*) { return false; }
bool cache_ahead_bench_read(const void*, uint64_t, uint32_t*, void*) { return false; }
bool cache_ahead_bench_ring(uint32_t*, uint32_t, float, void*) { return false; }
bool cache_ahead_bench_meet(uint32_t*, const uint32_t*, float, uint32_t*, void*) { return false; }
}  // namespace strata::kernels
#else
#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

constexpr int NT = 256;
constexpr unsigned LINE = 128;   // bytes: a gfx10.3 L2 line (two of the memory-side cache's)

struct Range { const uint32_t* p; unsigned long long lines; };

__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t;
#if defined(STRATA_HIP_GFX906)
    t = wall_clock64() * 40ull;
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    return t;
}
__device__ __forceinline__ void rest() {
#if defined(__HIPCC__)
    __builtin_amdgcn_s_sleep(8);
#endif
}

#if defined(__HIPCC__)
using Words = const __attribute__((address_space(1))) uint32_t*;   // global memory: no flat access
#else
using Words = const uint32_t*;
#endif

// The threads of all blocks read one word a line, 32 consecutive lines a wave, four reads in flight each.
__device__ __forceinline__ uint32_t touch(const Range* r, int from, int to) {
    const unsigned long long all = (unsigned long long) gridDim.x * NT, me = (unsigned long long) blockIdx.x * NT + threadIdx.x;
    constexpr int W = LINE / 4;
    uint32_t acc = 0;
    for (int q = from; q < to; ++q) {
        const Words p = (Words) r[q].p;
        const unsigned long long n = r[q].lines, whole = n / (4 * all) * (4 * all);
        unsigned long long i = me;
        for (; i < whole; i += 4 * all) {
            const uint32_t a = p[i * W], b = p[(i + all) * W], c = p[(i + 2 * all) * W], d = p[(i + 3 * all) * W];
            acc ^= a ^ b ^ c ^ d;
        }
        for (; i < n; i += all) acc ^= p[i * W];
    }
    return acc;
}

__global__ void __launch_bounds__(NT) cache_ahead_kernel(const Range* __restrict__ r, const int* __restrict__ first, int steps,
                                                         const volatile uint32_t* seq, unsigned rings, float split,
                                                         unsigned long long layer_ns, unsigned long long give_up_ns, uint32_t* sink) {
    __shared__ int s_go;   // 1: read, 0: the window is past this step, -1: end
    const int tid = threadIdx.x;
    uint32_t acc = 0, done = 0, late = 0, gave_up = 0;
    unsigned long long ring = 0;   // thread 0: when the layer before this step rang
    for (int j = 0; j < steps; ++j) {
        if (tid == 0) {
            const unsigned long long t0 = now_ns();
            uint32_t v = *seq;
            while (v < (unsigned) j * rings && now_ns() - t0 < give_up_ns) { rest(); v = *seq; }
            const unsigned long long t = now_ns();
            if (j > 1 && v < ((unsigned) j + 1) * rings) layer_ns = t - ring;
            ring = t;
            s_go = v < (unsigned) j * rings ? -1 : v < ((unsigned) j + 1) * rings ? 1 : 0;
        }
        __syncthreads();
        const int go = s_go;
        if (go < 0) { gave_up = 1; break; }
        ++(go > 0 ? done : late);
        if (go > 0) acc ^= touch(r, first[2 * j], first[2 * j + 1]);
        __syncthreads();
        if (first[2 * j + 1] == first[2 * j + 2]) continue;
        if (tid == 0) {
            const unsigned long long due = ring + (unsigned long long) ((double) layer_ns * split);
            uint32_t v = *seq;
            while (go > 0 && v < ((unsigned) j + 1) * rings && now_ns() < due) { rest(); v = *seq; }
            s_go = go > 0 && v < ((unsigned) j + 1) * rings;
        }
        __syncthreads();
        if (s_go > 0) acc ^= touch(r, first[2 * j + 1], first[2 * j + 2]);
        __syncthreads();
    }
    if (acc == 0x9e3779b9u) *(volatile uint32_t*) sink = acc;   // the reads have a use
    if (tid == 0 && blockIdx.x == 0) {
        *(volatile uint32_t*) (sink + 1) = sink[1] + done;
        *(volatile uint32_t*) (sink + 2) = sink[2] + late;
        *(volatile uint32_t*) (sink + 3) = sink[3] + gave_up;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(NT) bench_read_kernel(const uint32_t* __restrict__ p, unsigned long long words, uint32_t* sink) {
    const unsigned long long all = (unsigned long long) gridDim.x * NT;
    uint32_t acc = 0;
    for (unsigned long long i = (unsigned long long) blockIdx.x * NT + threadIdx.x; i < words / 4; i += all) {
        const uint4 v = reinterpret_cast<const uint4*>(p)[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) *(volatile uint32_t*) sink = acc;
}
__global__ void bench_ring_kernel(uint32_t* seq, uint32_t value, unsigned long long spin_ns) {
    const unsigned long long t0 = now_ns();
    while (now_ns() - t0 < spin_ns) {}
    if (value != 0) *(volatile uint32_t*) seq = value;
    __threadfence_system();
}
// Two of these answer each other: *met = the time of one exchange in ns (0: no answer in time).
__global__ void bench_meet_kernel(uint32_t* mine, const volatile uint32_t* other, unsigned long long limit_ns, uint32_t* met) {
    constexpr uint32_t kTurns = 200;
    unsigned long long t0 = now_ns();
    uint32_t r = 1;
    for (; r <= kTurns; ++r) {
        *(volatile uint32_t*) mine = r;
        __threadfence_system();
        while (*other < r && now_ns() - t0 < limit_ns) {}
        if (*other < r) break;
        if (r == 1) t0 = now_ns();   // both are running
    }
    *(volatile uint32_t*) met = r > kTurns ? (uint32_t) ((now_ns() - t0) / kTurns) + 1u : 0u;
    __threadfence_system();
}

bool launched() {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess;
}

}  // namespace

bool cache_ahead_build(const std::vector<CacheAheadStep>& steps, CacheAheadPlan& plan) {
    std::vector<Range> r;
    std::vector<int> first{0};
    const auto put = [&](const std::vector<CacheAheadRange>& v) {
        for (const CacheAheadRange& x : v) {
            if (x.ptr == nullptr || x.bytes == 0) continue;
            const uintptr_t lo = (uintptr_t) x.ptr & ~(uintptr_t) (LINE - 1);   // whole lines: one word of each, inside the allocation
            const uintptr_t at = lo < (uintptr_t) x.ptr ? ((uintptr_t) x.ptr + 3) & ~(uintptr_t) 3 : lo;
            r.push_back({(const uint32_t*) at, ((uintptr_t) x.ptr + x.bytes - at + LINE - 4) / LINE});
        }
        first.push_back((int) r.size());
    };
    for (const CacheAheadStep& s : steps) { put(s.first); put(s.second); }
    if (r.empty()) return false;
    const size_t rb = r.size() * sizeof(Range), fb = first.size() * sizeof(int);
    void* t = nullptr;
    uint32_t *h = nullptr, *k = nullptr;
    if (cudaMalloc(&t, rb + fb) != cudaSuccess || cudaHostAlloc((void**) &h, 64, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &k, h, 0) != cudaSuccess ||
        cudaMemcpy(t, r.data(), rb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy((char*) t + rb, first.data(), fb, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        if (t != nullptr) cudaFree(t);
        if (h != nullptr) cudaFreeHost(h);
        return false;
    }
    for (int i = 0; i < 16; ++i) h[i] = 0;
    plan.table = t;
    plan.sink = k;
    plan.counts = h;
    plan.steps = (int) steps.size();
    plan.ranges = (int) r.size();
    return true;
}
void cache_ahead_free(CacheAheadPlan& plan) {
    if (plan.table != nullptr) cudaFree(plan.table);
    if (plan.counts != nullptr) cudaFreeHost(plan.counts);
    plan.table = nullptr;
    plan.sink = plan.counts = nullptr;
    plan.steps = 0;
}
bool cache_ahead_launch(const CacheAheadPlan& plan, const uint32_t* seq, int rings, void* stream) {
    if (plan.table == nullptr || plan.steps <= 0 || seq == nullptr || rings < 1) return false;
    const Range* const r = (const Range*) plan.table;
    cache_ahead_kernel<<<(unsigned) plan.blocks, NT, 0, (cudaStream_t) stream>>>(
        r, (const int*) (r + plan.ranges), plan.steps, seq, (unsigned) rings, plan.split, (unsigned long long) (plan.layer_us * 1e3f),
        (unsigned long long) (plan.give_up_ms * 1e6f), plan.sink);
    return launched();
}

bool cache_ahead_bench_read(const void* p, uint64_t bytes, uint32_t* sink, void* stream) {
    bench_read_kernel<<<(unsigned) (bytes / (16 * NT * 4) < 448 ? (bytes / (16 * NT * 4) + 1) : 448), NT, 0, (cudaStream_t) stream>>>(
        (const uint32_t*) p, bytes / 4, sink);
    return launched();
}
bool cache_ahead_bench_ring(uint32_t* seq, uint32_t value, float spin_us, void* stream) {
    bench_ring_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(seq, value, (unsigned long long) (spin_us * 1e3f));
    return launched();
}
bool cache_ahead_bench_meet(uint32_t* mine, const uint32_t* other, float limit_us, uint32_t* met, void* stream) {
    bench_meet_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(mine, other, (unsigned long long) (limit_us * 1e3f), met);
    return launched();
}

}  // namespace strata::kernels
#endif
