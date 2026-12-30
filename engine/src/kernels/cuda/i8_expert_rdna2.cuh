// src/kernels/cuda/i8_expert_rdna2.cuh - STRATA_PF_EXPERT_RDNA2=1: native_expert_i8's two products on wave32 RDNA2 cards.
// Included by iq_kernels.cu after i8_expert.cuh, whose formats, operands and arithmetic these keep (the order of the float
// products differs).
//
// There, a tile goes through shared memory: every product reads its operands from it, with a barrier per 64 values.  Here a
// wave is the tile: 32 rows of the weight, one a lane (gate and up: 32 features, both rows in the lane), and 64 entries.  A
// step of 64 values unpacks the weights once into registers; an entry's 64 activations are one register, whose 16 lanes hold
// four values each, shared with the other rows inside the dot (DPP row_share).  The entries read their token's row in place.

__host__ __device__ constexpr bool i8r_type(int t) { return t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29; }
constexpr int I8R_KS = 64, I8R_GROUP = 8;   // values of a step; entries whose activations are loaded together

struct I8RArgs {
    unsigned long long blob[kI8Rdna2Groups];
    int32_t start[kI8Rdna2Groups + 1];
    const int32_t *ent_tok, *ent_dst;
    const block_q8_1* x;
    block_q8_1* hq;
    float* out;
    bool half_out;   // the down kernel to launch
    NativeExpertLayout L;
};

// the sign patterns, computed instead of read from i8_kernel's table: a bit per value to negate
struct I8SignBits { uint32_t b; };
template <bool PARITY>   // the formats that store 7 signs of 8: the last one makes their number even
struct I8Signs {
    __device__ __forceinline__ I8SignBits operator[](uint32_t b) const {
        if constexpr (PARITY) b |= ((uint32_t) __popc(b) & 1u) << 7;
        return {b};
    }
};
__device__ __forceinline__ uint32_t i8r_negate(uint32_t g, uint32_t bits) {
#if STRATA_IQ_W32
    return (uint32_t) iq_sign_negate4(g, bits);
#else
    const uint32_t one = ((bits & 15u) * 0x00204081u) & 0x01010101u;
    return (g ^ (one * 255u)) + one;
#endif
}
__device__ __forceinline__ void i8_signed8t(uint32_t gx, uint32_t gy, const I8SignBits s, uint32_t& qx, uint32_t& qy) {
    qx = i8r_negate(gx, s.b);
    qy = i8r_negate(gy, s.b >> 4);
}

// 64 weights of the lane's row: int8, the float scale of each half and, for the formats with a scale per 16 values (m0, m1), m0 - m1 and m1
template <int T>
struct I8RWeights {
    int q[16], m[4];
    float scale[2];
};
template <int T>
__device__ __forceinline__ void i8r_weights(I8RWeights<T>& W, rdna2::Bytes row0, uint32_t off, int s, const uint32_t* grid) {
    using namespace rdna2;
    const int ib = T == 20 ? 0 : 2 * (s & 3);
    const Bytes b = uniform(row0 + (size_t) (T == 20 ? 2 * s : s >> 2) * i8_block_bytes(T));
    uint32_t r[2][I8NR<T>];
    // word k of the piece that starts at `start` and has `stride` bytes a sub-block
    const auto piece = [&](int start, int stride) { return uniform(b + start + stride * ib); };
    const uint32_t d = T == 20 || T == 29 ? 0u : ld<uint16_t>(b, off);
    if constexpr (T == 16 || T == 17 || T == 18 || T == 21) {
        const Bytes p = piece(2, 8), t = piece(T == 21 ? 74 : 66, T == 17 ? 1 : 4), c = piece(66, 1);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r[i][0] = ld32a2(p, off, 8 * i);
            r[i][1] = ld32a2(p, off, 8 * i + 4);
            if constexpr (T == 16 || T == 17) r[i][2] = d;
            else { r[i][2] = ld32a2(t, off, 4 * i); r[i][3] = d; }
            if constexpr (T == 17) r[i][3] = ld<uint8_t>(t, off, i);
            if constexpr (T == 21) r[i][4] = ld<uint8_t>(c, off, i);
        }
        if constexpr (T == 21) r[0][5] = r[1][5] = ld<uint8_t>(uniform(b + 106 + (ib >> 1)), off);
    } else if constexpr (T == 22) {
        const Bytes p = piece(2, 4), t = piece(34, 4), c = piece(66, 1);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r[i][0] = ld32a2(p, off, 4 * i);
            r[i][1] = ld32a2(t, off, 4 * i);
            r[i][2] = d;
            r[i][3] = ld<uint8_t>(c, off, i);
            r[i][4] = ld<uint8_t>(c, off, 8 + i);
        }
    } else if constexpr (T == 23) {
        const Bytes p = piece(8, 16);
        const uint32_t h = ld32a2(b, off), l = ld32a2(b, off, 4);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int k = 0; k < 4; ++k) r[i][k] = ld32a2(p, off, 16 * i + 4 * k);
            r[i][4] = h;
            r[i][5] = l;
        }
    } else if constexpr (T == 29) {
        const Bytes p = piece(0, 4), t = piece(32, 2);
        const uint32_t h = ld32a2(b, off, 48), l = ld32a2(b, off, 52);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r[i][0] = ld32a2(p, off, 4 * i);
            r[i][1] = ld<uint16_t>(t, off, 2 * i);
            r[i][2] = h;
            r[i][3] = l;
        }
    } else {   // IQ4_NL
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int k = 0; k < 4; ++k) r[i][k] = ld32a2(b, off, 18 * i + 2 + 4 * k);
            r[i][4] = ld<uint16_t>(b, off, 18 * i);
        }
    }
    issue_order();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t w[I8NW<T>], q[8];
        int m0, m1;
        float base;
        i8_pack<T>(r[i], ib + i, w);
        if constexpr (T == 20 || T == 23) {
#pragma unroll
            for (int k = 0; k < 4; ++k) iq4_grid(w[k], W.q[8 * i + k], W.q[8 * i + 4 + k]);
            m0 = m1 = T == 20 ? 1 : (int) (w[4] >> 16) - 32;
            base = i8_half(w[4]);
        } else {
            constexpr uint32_t kv[4] = {0, 0, 0, 0};
            i8_convert<T>(w, grid, I8Signs<T == 16 || T == 17 || T == 18>{}, kv, q, m0, m1, base, ib + i);
#pragma unroll
            for (int k = 0; k < 8; ++k) W.q[8 * i + k] = (int) q[k];
        }
        W.m[2 * i] = m0 - m1;
        W.m[2 * i + 1] = m1;
        W.scale[i] = i8_two_scales(T) ? base : base * (float) m0;   // exact: 11 bits by 6
    }
}

// two products of 64 values, xa against wa and xb against wb, added to ya and yb; lanes KA, KA + 1 (KB, KB + 1) of d hold the scales of x's halves
template <int T, int KA, int KB, int... P>
__device__ __forceinline__ void i8r_pair(float& ya, float& yb, const I8RWeights<T>& wa, const I8RWeights<T>& wb, int xa, int xb, float d,
                                         std::integer_sequence<int, P...>) {
    using namespace rdna2;
    int a[4] = {0, 0, 0, 0}, t[4] = {0, 0, 0, 0};
    (dot_share4<P>(a, xa, xb, wa.q, wb.q), ...);
    if constexpr (i8_two_scales(T)) {   // m0 s0 + m1 s1 = (m0 - m1) s0 + m1 (s0 + s1): the sum goes on
#pragma unroll
        for (int i = 0; i < 4; ++i) t[i] = i24(a[i]) * i24((i < 2 ? wa : wb).m[2 * (i & 1)]);
    }
    (dot_share4<4 + P>(a, xa, xb, wa.q, wb.q), ...);
    if constexpr (i8_two_scales(T)) {
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = t[i] + i24(a[i]) * i24((i < 2 ? wa : wb).m[2 * (i & 1) + 1]);
    }
    fma_share<KA>(ya, d, (float) a[0] * wa.scale[0]);
    fma_share<KB>(yb, d, (float) a[2] * wb.scale[0]);
    fma_share<KA + 1>(ya, d, (float) a[1] * wa.scale[1]);
    fma_share<KB + 1>(yb, d, (float) a[3] * wb.scale[1]);
}

struct I8RActs {
    int x[2][I8R_GROUP];
    float d[2];
};
template <int G, int... U>
__device__ __forceinline__ void i8r_load(I8RActs& a, rdna2::Bytes base, const uint32_t* row, uint32_t lane_off, uint32_t scale_off, std::integer_sequence<int, U...>) {
    ((a.x[G & 1][U] = (int) rdna2::ld32(base, rdna2::add_share<(G & 1) * I8R_GROUP + U>(row[G >> 1], lane_off))), ...);
    a.d[G & 1] = rdna2::ld<float>(base, scale_off);
    rdna2::issue_order();
}
template <int T, int G, int NP, int... U>
__device__ __forceinline__ void i8r_group(float (*y)[NP], const I8RWeights<T>* W, const I8RActs& a, std::integer_sequence<int, U...>) {
    constexpr auto P = std::make_integer_sequence<int, 4>{};
    constexpr int E = G * I8R_GROUP;
    if constexpr (NP == 2) (i8r_pair<T, 2 * U, 2 * U>(y[E + U][0], y[E + U][1], W[0], W[1], a.x[G & 1][U], a.x[G & 1][U], a.d[G & 1], P), ...);
    else (i8r_pair<T, 4 * U, 4 * U + 2>(y[E + 2 * U][0], y[E + 2 * U + 1][0], W[0], W[0], a.x[G & 1][2 * U], a.x[G & 1][2 * U + 1], a.d[G & 1], P), ...);
}
// one step over the tile's groups G of entries: a group's loads go ahead of the products of the one before it
template <int T, int NP, int... G>
__device__ __forceinline__ void i8r_step(float (*y)[NP], const I8RWeights<T>* W, rdna2::Bytes base, const uint32_t* row, uint32_t lane_off, const uint32_t* scale_off,
                                         int groups, std::integer_sequence<int, G...>) {
    constexpr int N = sizeof...(G);
    constexpr auto entries = std::make_integer_sequence<int, I8R_GROUP>{};
    I8RActs a;
    i8r_load<0>(a, base, row, lane_off, scale_off[0], entries);
    ([&] {
        if (G >= groups) return;
        if constexpr (G + 1 < N) {
            if (G + 1 < groups) i8r_load<G + 1>(a, base, row, lane_off, scale_off[G + 1], entries);
        }
        i8r_group<T, G, NP>(y, W, a, std::make_integer_sequence<int, I8R_GROUP / (3 - NP)>{});
    }(), ...);
}

// SwiGLU, and H as i8_quantize_kernel writes it: the wave is one of its blocks
__device__ __forceinline__ void i8r_hidden(float gate, float up, block_q8_1* b, int lane) {
    using strata::kernels::s26ts::xmov;
    const float h = (gate / (1.0f + __expf(-gate))) * up;
    float amax = fabsf(h);
    amax = fmaxf(amax, xmov<16>(amax));
    amax = fmaxf(amax, xmov<8>(amax));
    amax = fmaxf(amax, xmov<4>(amax));
    amax = fmaxf(amax, xmov<2>(amax));
    amax = fmaxf(amax, xmov<1>(amax));
    const float d_inv = 127.0f / amax;
    b->qs[lane] = i8_code(h, d_inv, amax);
    if (lane == 0) i8_put_scale(b, amax, d_inv);
}
template <bool GU, bool HALF, int NP, int... J>   // (constant indices: y stays in registers)
__device__ __forceinline__ void i8r_finish(float (*y)[NP], int n, int e0, int first_row, int lane, const I8RArgs& a, std::integer_sequence<int, J...>) {
    ([&] {
        if (J >= n) return;
        if constexpr (GU) i8r_hidden(y[J][0], y[J][1], a.hq + (size_t) (e0 + J) * (size_t) (a.L.n_ff / 32) + first_row / 32, lane);
        else {
            const size_t at = (size_t) a.ent_dst[e0 + J] * (size_t) a.L.n_embd + first_row + lane;
            if constexpr (HALF) reinterpret_cast<__half*>(a.out)[at] = __float2half(fminf(fmaxf(y[J][0], -65504.0f), 65504.0f));
            else a.out[at] = y[J][0];
        }
    }(), ...);
}

template <int T, bool GU, int TILE, bool HALF = false>   // HALF: out holds FP16 values, a row's n_embd of them packed
__global__ void __launch_bounds__(32) i8r_kernel(const I8RArgs a) {
    using namespace rdna2;
    constexpr int NP = GU ? 2 : 1;
    const NativeExpertLayout& L = a.L;
    int g = 0, tile = blockIdx.y;
    for (int k; tile >= (k = (a.start[g + 1] - a.start[g] + TILE - 1) / TILE); ++g) tile -= k;
    const int e0 = a.start[g] + tile * TILE, n = min(a.start[g + 1] - e0, TILE), groups = (n + I8R_GROUP - 1) / I8R_GROUP;
    const int lane = threadIdx.x, col = lane & 15, first_row = (int) blockIdx.x * 32;
    const int K = GU ? (int) L.n_embd : (int) L.n_ff;

    const uint32_t w_row = (uint32_t) (GU ? L.gu_row : L.d_row), w_off = (uint32_t) lane * w_row;
    const Bytes blob = (Bytes) (uintptr_t) a.blob[g] + (size_t) first_row * w_row;
    const Bytes rows[2] = {blob + (GU ? 0 : L.down_off), blob + L.up_off};
    const uint32_t* const grid = i8_grid_src<T>();

    // the row of an entry's activations: register j holds those of entries 16 j .. 16 j + 15, one a lane; its scales, two a lane pair
    const uint32_t a_row = (uint32_t) K / 32 * 36;
    const auto entry_row = [&](int e) -> uint32_t {
        const int i = e0 + (e < n ? e : 0);
        return (uint32_t) (GU ? a.ent_tok[i] : i) * a_row;
    };
    uint32_t row[TILE / 16], scale_off[TILE / I8R_GROUP];
#pragma unroll
    for (int j = 0; j < TILE / 16; ++j) row[j] = entry_row(16 * j + col);
#pragma unroll
    for (int j = 0; j < TILE / I8R_GROUP; ++j) {
        scale_off[j] = entry_row(I8R_GROUP * j + (col >> 1)) + 36 * (col & 1);
#if defined(__HIPCC__)
        asm("" : "+v"(scale_off[j]));   // stays a 32-bit offset (the compiler adds the base ahead, in 64-bit pairs, and spills them)
#endif
    }
    const uint32_t lane_off = 4 + 4 * col + 4 * (col >> 3);   // past the scale of each 36-byte block

    float y[TILE][NP];
#pragma unroll
    for (int j = 0; j < TILE * NP; ++j) y[j / NP][j % NP] = 0.0f;
    const Bytes acts = (Bytes) (uintptr_t) (GU ? a.x : a.hq);
    for (int s = 0; s < K / I8R_KS; ++s) {
        I8RWeights<T> W[NP];
#pragma unroll
        for (int p = 0; p < NP; ++p) i8r_weights<T>(W[p], rows[p], w_off, s, grid);
        i8r_step<T, NP>(y, W, uniform(acts + (size_t) s * 72), row, lane_off, scale_off, groups, std::make_integer_sequence<int, TILE / I8R_GROUP>{});
    }

    i8r_finish<GU, HALF>(y, n, e0, first_row, lane, a, std::make_integer_sequence<int, TILE>{});
}

template <int T, bool GU, int TILE>
void i8r_launch(const I8RArgs& a, int tiles, cudaStream_t s) {
    const dim3 grid((unsigned) ((GU ? a.L.n_ff : a.L.n_embd) / 32), (unsigned) tiles);   // rows first: a tile's activations stay in the L2
    if constexpr (!GU) {
        if (a.half_out) i8r_kernel<T, GU, TILE, true><<<grid, 32, 0, s>>>(a);
        else i8r_kernel<T, GU, TILE><<<grid, 32, 0, s>>>(a);
    } else i8r_kernel<T, GU, TILE><<<grid, 32, 0, s>>>(a);
    i8_note_launch(GU, TILE, 0);
}
template <bool GU, int TILE>
void i8r_launch(int type, const I8RArgs& a, int tiles, cudaStream_t s) {
    switch (type) {
        case 16: i8r_launch<16, GU, TILE>(a, tiles, s); break;
        case 17: i8r_launch<17, GU, TILE>(a, tiles, s); break;
        case 18: i8r_launch<18, GU, TILE>(a, tiles, s); break;
        case 20: i8r_launch<20, GU, TILE>(a, tiles, s); break;
        case 21: i8r_launch<21, GU, TILE>(a, tiles, s); break;
        case 22: i8r_launch<22, GU, TILE>(a, tiles, s); break;
        case 23: i8r_launch<23, GU, TILE>(a, tiles, s); break;
        default: i8r_launch<29, GU, TILE>(a, tiles, s); break;
    }
}
