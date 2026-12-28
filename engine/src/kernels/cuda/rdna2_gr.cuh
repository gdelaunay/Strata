// The Q8_0 hyper-connection read written for RDNA2: gr_down_q8_fast_kernel and gr_up_q8_fast_kernel (fused_gr.cu, which
// includes this file) with every read of a wave in flight at once.  STRATA_GR_Q8_RDNA2=1, off by default.
//
// A wave's loads complete in the order it issued them.  Those kernels ask for the weights first and then prepare the
// activations token after token, or walk their rows one read at a time: on RDNA2 a dozen to twenty round trips to memory
// follow each other, and at 3 tokens `down` holds 200 registers, so half of its waves wait for the other half.  Here a
// wave asks for the small inputs, then for all its weights, prepares the activations while the weights travel, and
// computes.  Every float is the one those kernels compute, summed in the same order: the outputs are bitwise theirs.
//
// Tokens must be contiguous in every buffer (rdna2_gr_ok), so that a wave derives all its addresses from token 0's.
#pragma once

constexpr bool kRdna2Gr = N == 2048 && HC == 4 && LR == 256;   // Qwen4-35B-A3B; the kernels below never run in another geometry

// ROWS: the rows a block computes - `down`'s, or the HC inject rows from their Q8_0 or their BF16 copy
enum { DOWN_ROWS, INJ_Q8, INJ_BF16 };

template <int T, int ROWS>
__device__ __forceinline__ void gr_down_q8_rdna2_block(const FusedGrArgs& a, float (&xs)[T][Q8_KC], float (&red)[WARPS][T],
                                                       float* __restrict__ part, float* __restrict__ ssg) {
    using namespace rdna2;
    constexpr bool INJ = ROWS != DOWN_ROWS;
    constexpr int R = INJ ? 1 : Q8_RPW, V = R * T, P = pow2_ceil(V), PT = pow2_ceil(T);
    constexpr uint32_t ROW = (D / 32) * Q8B, STEP = 4 * Q8B;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS, col0 = kc * Q8_KC;
    // the activations: they are in L2 or the last-level cache
    const uint32_t xo = 16 * t;
    float4 rr[T], bb[T];
    float ip[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float* r = a.R + (size_t) k * D + col0;
        rr[k] = ldf4(uniform(r), xo);
        bb[k] = ldf4(uniform(a.apply ? a.bo_prev + (size_t) k * N + (col0 - c * N) : r), xo);
        ip[k] = ld<float>(uniform(a.apply ? a.inj_prev + (size_t) k * HC + c : r), 0);
    }
    const float4 gn = ldf4(uniform(a.w_norm + col0), xo);
    issue_order();
    // the weights of the wave's R rows (inject: row `warp`, the waves past HC repeat the last one and store nothing)
    const int sub = lane & 7, bl = lane >> 3, row0 = INJ ? (warp < HC ? warp : HC - 1) : warp * R;
    uint32_t q[R][Q8_SPB], dq[R][Q8_SPB];
    if constexpr (ROWS == INJ_BF16) {
        const Bytes b = uniform(a.w_inject + col0);
        const uint32_t o = 2 * (row0 * D + 32 * bl + 4 * sub);
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) { q[0][s] = ld32(b, o, 256 * s); dq[0][s] = ld32(b, o, 256 * s + 4); }
    } else {
        const uint8_t* w0 = (INJ ? a.q8_inject : a.q8_down + (size_t) (rg * WARPS * R) * ROW) + (size_t) kc * (Q8_KC / 32) * Q8B;
        const uint32_t od = row0 * ROW + bl * Q8B;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const Bytes b = uniform(w0 + r * ROW);
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) { q[r][s] = ld32a2(b, od + 2 + 4 * sub, s * STEP); dq[r][s] = ld<uint16_t>(b, od, s * STEP); }
        }
    }
    // R' and its norm, while the weights travel
    float ssp[PT];
#pragma unroll
    for (int k = 0; k < PT; ++k) ssp[k] = 0.0f;
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float4 r = rr[k];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(ip[k] / (float) HC);
            r.x = fmaf(bb[k].x, gw, r.x); r.y = fmaf(bb[k].y, gw, r.y);
            r.z = fmaf(bb[k].z, gw, r.z); r.w = fmaf(bb[k].w, gw, r.w);
        }
        ssp[k] += gr_ssp4_locked(r);   // the order the HIP compiler gives gr_down_q8_fast_kernel, spelled out
        *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
    }
    if (!INJ && rg == 0) {
        const float v = tsum<PT>(ssp, lane);
        const int k = tsum_token<PT>(lane);
        if (lane == tsum_lane<PT>(k) && k < T) red[warp][k] = v;
    }
    __syncthreads();
    if (!INJ && rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    // the dots: a step's activations are read once for the wave's rows
    float acc[P];
#pragma unroll
    for (int j = 0; j < P; ++j) acc[j] = 0.0f;
#pragma unroll
    for (int s = 0; s < Q8_SPB; ++s) {
        float4 x[T];
#pragma unroll
        for (int k = 0; k < T; ++k) x[k] = *reinterpret_cast<const float4*>(&xs[k][32 * (4 * s + bl) + 4 * sub]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t w0 = q[r][s], w1 = dq[r][s];
            const float4 w = ROWS == INJ_BF16 ? make_float4(__uint_as_float(w0 << 16), __uint_as_float(w0 & 0xffff0000u),
                                                            __uint_as_float(w1 << 16), __uint_as_float(w1 & 0xffff0000u))
                                              : q8_four(w0, q8_half(w1 & 0xffffu));
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float& y = acc[k * R + r];
                y = fmaf(w.x, x[k].x, y); y = fmaf(w.y, x[k].y, y);
                y = fmaf(w.z, x[k].z, y); y = fmaf(w.w, x[k].w, y);
            }
        }
    }
    const float v = tsum<P>(acc, lane);
    const int j = tsum_token<P>(lane), k = j / R, r = j % R;
    if (lane == tsum_lane<P>(j) && j < V && (!INJ || warp < HC))
        part[((size_t) k * Q8_NKC + kc) * PR + (INJ ? LR + warp : rg * WARPS * R + row0 + r)] = v;
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_q8_rdna2_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    if (blockIdx.x != Q8_RG) gr_down_q8_rdna2_block<T, DOWN_ROWS>(m.a[0], xs, red, part, ssg);
    else if (m.a[0].q8_inject != nullptr) gr_down_q8_rdna2_block<T, INJ_Q8>(m.a[0], xs, red, part, ssg);
    else if (m.a[0].w_inject != nullptr) gr_down_q8_rdna2_block<T, INJ_BF16>(m.a[0], xs, red, part, ssg);
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_q8_rdna2_kernel(GrMulti m, const float* __restrict__ part,
                                                                 const float* __restrict__ ssg) {
    using namespace rdna2;
    // RW rows a wave (c, dd) in H halves of RH: a half's RH * T sums fit one transposed butterfly, a lane owns one of them
    constexpr int RW = HC * UPM_COLS / WARPS, H = T <= 4 ? 1 : 2, RH = RW / H, V = RH * T, P = pow2_ceil(V);
    constexpr uint32_t ROW = (LR / 32) * Q8B;
    static_assert(!kRdna2Gr || (LR == THREADS && Q8_UPS == 2 && RW == 8));
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float g[T][HC][UPM_COLS];
    const FusedGrArgs& a = m.a[0];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int j0 = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(j0) && j0 < V;
    const int tk = owner ? j0 / RH : 0, qr = owner ? j0 % RH : 0;
    // down's partial sums of this thread's lo value, the stream norms, the owned rows' residual
    float p[T][HC][Q8_CPS], ss[T][HC][Q8_CPS];
#pragma unroll
    for (int k = 0; k < T; ++k)
#pragma unroll
        for (int i = 0; i < HC * Q8_CPS; ++i) {
            p[k][i / Q8_CPS][i % Q8_CPS] = ld<float>(uniform(part + (size_t) (k * Q8_NKC + i) * PR), 4 * t);
            ss[k][i / Q8_CPS][i % Q8_CPS] = ld<float>(uniform(ssg), 0, 4 * (k * Q8_NKC + i));
        }
    float rv[H], wn[H], bo[H], ip[H], so[H][Q8_CPS];
    int oc[H], od[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int r = warp + (h * RH + qr) * WARPS;
        oc[h] = r / UPM_COLS;
        od[h] = r - oc[h] * UPM_COLS;
        const uint32_t i = oc[h] * N + d0 + od[h];
        rv[h] = ld<float>(uniform(a.R), 4 * (tk * D + i));
        wn[h] = ld<float>(uniform(a.w_norm), 4 * i);
        bo[h] = ld<float>(uniform(a.apply ? a.bo_prev : a.R), 4 * (tk * N + d0 + od[h]));
        ip[h] = ld<float>(uniform(a.apply ? a.inj_prev : a.R), 4 * (tk * HC + oc[h]));
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) so[h][j] = ld<float>(uniform(ssg), 4 * (tk * Q8_NKC + oc[h] * Q8_CPS), 4 * j);
    }
    issue_order();
    // the weights of all its rows
    uint32_t q[RW][Q8_UPS], dq[RW][Q8_UPS];
    const uint32_t wo = warp * ROW + (lane >> 3) * Q8B;
#pragma unroll
    for (int qq = 0; qq < RW; ++qq) {
        const int r = qq * WARPS, c = r / UPM_COLS;
        const Bytes b = uniform(a.q8_up + (size_t) (c * N + d0 + r - c * UPM_COLS) * ROW);
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            q[qq][s] = ld32a2(b, wo + 2 + 4 * (lane & 7), s * 4 * Q8B);
            dq[qq][s] = ld<uint16_t>(b, wo, s * 4 * Q8B);
        }
    }
    // lo = silu(mean over the streams), while the weights travel
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float sum = 0.0f, rs[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float s = 0.0f, pp = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) { s += ss[k][c][j]; pp += p[k][c][j]; }
            rs[c] = rsqrtf(s / (float) N + a.eps);
            sum = fmaf(rs[c], pp, sum);
        }
        const float x = sum / (float) HC;
        lo[k][t] = x / (1.0f + __expf(-x));
        if (blockIdx.x == 0 && t < HC) {
            a.rs[k * HC + t] = t == 0 ? rs[0] : t == 1 ? rs[1] : t == 2 ? rs[2] : rs[3];
            if (a.w_inject != nullptr || a.q8_inject != nullptr) {
                float si = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    float pp = 0.0f;
#pragma unroll
                    for (int j = 0; j < Q8_CPS; ++j) pp += part[(size_t) (k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
                    si = fmaf(rs[c], pp, si);
                }
                a.inject_out[k * HC + t] = si;
            }
        }
    }
    __syncthreads();
    float4 x[T][Q8_UPS];
#pragma unroll
    for (int k = 0; k < T; ++k)
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) x[k][s] = *reinterpret_cast<const float4*>(&lo[k][(4 * lane + 128 * s) % LR]);
#pragma unroll
    for (int h = 0; h < H; ++h) {
        float acc[P];
#pragma unroll
        for (int j = 0; j < P; ++j) acc[j] = 0.0f;
#pragma unroll
        for (int r = 0; r < RH; ++r)
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const float4 w = q8_four(q[h * RH + r][s], q8_half(dq[h * RH + r][s]));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    float& y = acc[k * RH + r];
                    y = fmaf(w.x, x[k][s].x, y); y = fmaf(w.y, x[k][s].y, y);
                    y = fmaf(w.z, x[k][s].z, y); y = fmaf(w.w, x[k][s].w, y);
                }
            }
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            float r = rv[h], s = 0.0f;
            if (a.apply) {
                r = fmaf(bo[h], 2.0f * sigmoidf_(ip[h] / (float) HC), r);
                a.R_out[(size_t) tk * D + oc[h] * N + d0 + od[h]] = r;
            }
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) s += so[h][j];
            const float xn = r * wn[h] * rsqrtf(s / (float) N + a.eps);
            g[tk][oc[h]][od[h]] = xn * sigmoidf_(mine);
        }
    }
    __syncthreads();
    if (t < T * UPM_COLS) {
        const int k = t / UPM_COLS, col = t - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        a.mixed[(size_t) k * N + d0 + col] = sum / (float) HC;
    }
    if (a.q8_mixed != nullptr) gr_q8_tail(m, d0);
}

// token k's buffers at k times the row from token 0's, one fold for the window
bool rdna2_gr_ok(const GrMulti& m) {
    if (!kRdna2Gr || (m.a[0].q8_mixed != nullptr && m.a[0].q8_cnt == nullptr)) return false;
    const FusedGrArgs& a = m.a[0];
    const bool inject = a.w_inject != nullptr || a.q8_inject != nullptr;
    for (int k = 1; k < m.T; ++k) {
        const FusedGrArgs& b = m.a[k];
        if (b.apply != a.apply || b.eps != a.eps || b.R != a.R + (size_t) k * D || b.mixed != a.mixed + (size_t) k * N ||
            b.rs != a.rs + (size_t) k * HC || (inject && b.inject_out != a.inject_out + (size_t) k * HC) ||
            (a.apply && (b.R_out != a.R_out + (size_t) k * D || b.bo_prev != a.bo_prev + (size_t) k * N ||
                         b.inj_prev != a.inj_prev + (size_t) k * HC)))
            return false;
    }
    return true;
}
