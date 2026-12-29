// Dense decode GEMVs written for RDNA2 (rdna2_mmvq.cu): Q4_K 12, Q5_K 13, Q6_K 14, IQ4_XS 23, n_in 2048 / 4096, 2..8 columns.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// STRATA_RDNA2_MMVQ=1: native_mmvq's output, bit for bit, from one wave per 1 or 2 rows (STRATA_RDNA2_MMVQ_ROWS).
/// Returns false (nothing launched) when off or for another type, shape or column count.
bool rdna2_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
/// Benchmarks and tests: the rows a wave for every later call, 0 = off, -1 = the environment.
void rdna2_mmvq_tune(int rows);

/// A GDN layer's work that reads only its input: q/k/v and the gate projection from the q8_1 blocks `xq`, the alpha / beta
/// gates (gdn_ab_multi) from the floats `x`, ncols rows of each.
struct GdnProj {
    const void *w_qkv, *w_z, *xq;
    float *qkv, *z;
    int n, n_qkv, n_z;   // the input's width, the rows of each projection
    const float* x;
    const uint16_t *w_alpha, *w_beta;   // BF16
    const float *dt, *ssm_a;
    float *gate, *beta;
};
/// STRATA_FUSE_LAUNCHES=2: the three in one launch (gdn_proj_rdna2.cu), each output bitwise its own launch's.  Returns false
/// (nothing launched) for formats, shapes or column counts it does not cover.
bool rdna2_gdn_proj(const GdnProj& p, int type_qkv, int type_z, int n_in, int h_v, int ncols, void* stream);

}  // namespace strata::kernels
