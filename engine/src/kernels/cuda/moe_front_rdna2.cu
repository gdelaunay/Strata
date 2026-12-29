// src/kernels/cuda/moe_front_rdna2.cu - STRATA_FUSE_LAUNCHES=2: the head of a decode window's expert half in three launches.
//
// The router's product, its top k and the doorbell with the hits plan depend on each other; so do the shared expert's gate / up
// projections, its SwiGLU and its down projection.  The two chains only share their input, yet they ran one after the
// other: seven dependent launches, the first three short and waiting for memory.  Here step i of one chain shares a
// launch with step i of the other: a block runs one body, unchanged, so every output keeps its bits.
#include "strata/kernels/moe_front_rdna2.hpp"

#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "bf16_rows.cuh"
#include "hits_plan.cuh"
#include "rdna2_mmvq.cuh"
#include "router_top10.cuh"

namespace strata::kernels {

#if !defined(STRATA_HIP_GFX906)
namespace {

constexpr int THREADS = WAVES * 32, N_IN = 2048, N_FF = 512, EXPERTS = 256;
constexpr int ROWS = 2, ROWS_A_BLOCK = WAVES * ROWS;   // the Q8_0 products
constexpr int ROUTER_ROWS = 4, ROUTER_BLOCKS = EXPERTS / ROUTER_ROWS;

// the router's rows, the shared gate, then the shared expert's gate and up rows
template <int NC>
__global__ void __launch_bounds__(THREADS) moe_front_products_kernel(MoeFront f) {
    constexpr int NT = NC <= 4 ? 4 : 8;
    const int b = blockIdx.x;
    if (b <= ROUTER_BLOCKS) {
        const bool gate = b == ROUTER_BLOCKS;
        bf16_f32_mmvf_rows_block<THREADS, NT, ROUTER_ROWS, true>(gate ? 0 : b, f.x, N_IN, gate ? f.w_gate : f.w_router, gate ? f.gate_logit : f.logits,
                                                                 gate ? 1 : EXPERTS, N_IN, gate ? 1 : EXPERTS, NC);
        return;
    }
    const int r = b - ROUTER_BLOCKS - 1;
    const bool up = r >= N_FF / ROWS_A_BLOCK;
    rdna2_mmvq_block<Q8_0, NC, ROWS, N_IN / 256>(up ? r - N_FF / ROWS_A_BLOCK : r, static_cast<const uint8_t*>(up ? f.sh_up : f.sh_gate),
                                                 static_cast<const uint8_t*>(f.xq), up ? f.up : f.gate, N_FF);
}

// the top k of each token, then native_swiglu_quantize_q8_1 of the shared expert's rows
__global__ void __launch_bounds__(THREADS) moe_front_topk_kernel(MoeFront f) {
    __shared__ double s_ex[EXPERTS];
    if ((int) blockIdx.x < f.n) {
        router_top10_fast_block<false>((int) blockIdx.x, s_ex, f.logits, f.n, EXPERTS, f.k, f.ids, f.weights);
        return;
    }
    const int i = ((int) blockIdx.x - f.n) * THREADS + (int) threadIdx.x;
    const float g = f.gate[i];
    const float x = __fmul_rn(__fdividef(g, __fadd_rn(1.0f, __expf(-g))), f.up[i]);
    float amax = fabsf(x), sum = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    uint8_t* q = static_cast<uint8_t*>(f.sh_xq) + (size_t) (i / 32) * XB;
    reinterpret_cast<int8_t*>(q + 4)[i % 32] = q8_1_quant(x, d, amax);
    if (i % 32 == 0) *reinterpret_cast<half2*>(q) = q8_1_ds(d, sum);
}

// the doorbell and the hits plan, then the shared expert's down rows
template <int NC>
__global__ void __launch_bounds__(THREADS) moe_front_bell_kernel(MoeFront f) {
    if (blockIdx.x == 0) {   // first in the grid: the CPU starts with the launch
        doorbell_hits_plan_body<THREADS>(f.x, f.ids, f.n * N_IN, f.n * f.k, f.k, f.x_out, f.ids_out, f.seq, f.res, EXPERTS, f.cache_base, f.slot_off, f.blob,
                                         f.plan, f.capx, f.mark);
        return;
    }
    rdna2_mmvq_block<Q8_0, NC, ROWS, N_FF / 256>((int) blockIdx.x - 1, static_cast<const uint8_t*>(f.sh_down), static_cast<const uint8_t*>(f.sh_xq), f.shared,
                                                 N_IN);
}

template <int NC>
void launch(const MoeFront& f, cudaStream_t s) {
    moe_front_products_kernel<NC><<<(unsigned) (ROUTER_BLOCKS + 1 + 2 * N_FF / ROWS_A_BLOCK), THREADS, 0, s>>>(f);
    moe_front_topk_kernel<<<(unsigned) (f.n + f.n * N_FF / THREADS), THREADS, 0, s>>>(f);
    moe_front_bell_kernel<NC><<<(unsigned) (1 + N_IN / ROWS_A_BLOCK), THREADS, 0, s>>>(f);
}

}  // namespace

bool moe_front_rdna2(const MoeFront& f, void* stream) {
    if (f.n < 2 || f.n > 8 || f.k < 1 || f.k > 32 || f.n * f.k > THREADS || (((uintptr_t) f.x | (uintptr_t) f.x_out) & 15u) != 0) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    switch (f.n) {
    case 2: launch<2>(f, s); break;
    case 3: launch<3>(f, s); break;
    case 4: launch<4>(f, s); break;
    case 5: launch<5>(f, s); break;
    case 6: launch<6>(f, s); break;
    case 7: launch<7>(f, s); break;
    default: launch<8>(f, s); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "moe_front_rdna2: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

#else
bool moe_front_rdna2(const MoeFront&, void*) { return false; }
#endif

}  // namespace strata::kernels
