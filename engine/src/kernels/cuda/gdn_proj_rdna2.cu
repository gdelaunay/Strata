// src/kernels/cuda/gdn_proj_rdna2.cu - STRATA_FUSE_LAUNCHES=2: what a decode window's GDN layer computes from its input
// alone, in one launch: the q/k/v and the gate projections (rdna2_mmvq.cuh) and the alpha / beta gates (gdn_ab.cuh).
//
// They were three dependent launches.  The gates are 64 short rows that wait for memory more than they read it: beside
// the projections, which read 17 MB, they cost nothing, and the projections share one ramp and one tail.  A block runs
// one of the three bodies, unchanged: the same bits.
#include "strata/kernels/rdna2_mmvq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "gdn_ab.cuh"
#include "rdna2_mmvq.cuh"

namespace strata::kernels {

#if !defined(STRATA_HIP_GFX906)
namespace {

constexpr int ROWS = 2, ROWS_A_BLOCK = WAVES * ROWS, N_IN = 2048, HEADS = 32;
constexpr int AB_BLOCKS = 2 * HEADS / WAVES;   // a row a wave

template <int FMT, int NC>
__launch_bounds__(WAVES * 32)
__global__ void gdn_proj_kernel(GdnProj p) {
    const int b = (int) blockIdx.x - AB_BLOCKS, qkv_blocks = p.n_qkv / ROWS_A_BLOCK;
    if (b < 0) {   // first in the grid: they start with the launch
        gdn_ab_body<NC, true>((int) blockIdx.x * (WAVES / 2), p.x, p.w_alpha, p.w_beta, p.dt, p.ssm_a, p.gate, p.beta, p.n, HEADS, NC, 0);
        return;
    }
    const bool z = b >= qkv_blocks;
    rdna2_mmvq_block<FMT, NC, ROWS, N_IN / 256>(z ? b - qkv_blocks : b, static_cast<const uint8_t*>(z ? p.w_z : p.w_qkv),
                                                static_cast<const uint8_t*>(p.xq), z ? p.z : p.qkv, z ? p.n_z : p.n_qkv);
}

template <int FMT>
void launch(const GdnProj& p, int nc, cudaStream_t s) {
    const unsigned blocks = (unsigned) (AB_BLOCKS + (p.n_qkv + p.n_z) / ROWS_A_BLOCK);
    switch (nc) {
    case 2: gdn_proj_kernel<FMT, 2><<<blocks, WAVES * 32, 0, s>>>(p); break;
    case 3: gdn_proj_kernel<FMT, 3><<<blocks, WAVES * 32, 0, s>>>(p); break;
    case 4: gdn_proj_kernel<FMT, 4><<<blocks, WAVES * 32, 0, s>>>(p); break;
    case 5: gdn_proj_kernel<FMT, 5><<<blocks, WAVES * 32, 0, s>>>(p); break;
    case 6: gdn_proj_kernel<FMT, 6><<<blocks, WAVES * 32, 0, s>>>(p); break;
    case 7: gdn_proj_kernel<FMT, 7><<<blocks, WAVES * 32, 0, s>>>(p); break;
    default: gdn_proj_kernel<FMT, 8><<<blocks, WAVES * 32, 0, s>>>(p); break;
    }
}

}  // namespace

bool rdna2_gdn_proj(const GdnProj& p, int type_qkv, int type_z, int n_in, int h_v, int ncols, void* stream) {
    if (type_qkv != type_z || ncols < 2 || ncols > 8 || n_in != N_IN || h_v != HEADS || p.n_qkv % ROWS_A_BLOCK != 0 || p.n_z % ROWS_A_BLOCK != 0) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    switch (type_qkv) {
    case Q4K: launch<Q4K>(p, ncols, s); break;
    case Q5K: launch<Q5K>(p, ncols, s); break;
    case Q6K: launch<Q6K>(p, ncols, s); break;
    case IQ4XS: launch<IQ4XS>(p, ncols, s); break;
    default: return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "rdna2_gdn_proj: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

#else
bool rdna2_gdn_proj(const GdnProj&, int, int, int, int, int, void*) { return false; }
#endif

}  // namespace strata::kernels
