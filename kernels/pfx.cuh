#pragma once
// ============================================================================================================
// pf-exp (round 5, FERRITE_PFX, default 0 = off): SF4D64 prefill experts (M > warp_moe_maxm), exact track.
// Drop-in for tc_pmq_sf4d6_g1_sw (gate/up + routed SwiGLU + H_32 -> rotated eact) and tc_pmq_dn_r4 (down -> bf16
// slots): same entries, same per-warp operands, same mma sequence (k order and fragment positions) and the same
// epilogue arithmetic, so outputs are bit-identical (checked element by element in ~/ferrite-work/pf-exp/mb).
// Why (probes on the PMQ kernels at M = 4096, real routing, 40 layers): the copies, not the decode or the mma, set
// the speed. Removing the weight staging took gate/up 108 -> 70 ms, removing the decode only 108 -> 99, L2-resident
// weights or an L2 prefetch changed nothing, and a clock64 breakdown put ~22 % of every warp's time into *issuing*
// the next stage's cp.async (the SM's outstanding-request budget is full), so the lever is fewer L2 bytes and fewer
// requests per mma:
//  - weights staged per half-stripe (4 k-steps): 64 B of w_lo per row by 4 consecutive lanes + 16 B of w_hi per row
//    (PMQ: 16 B + 4 B per row per step, every warp-wide copy touching 32 lines), double-buffered, XOR-swizzled 16-B
//    columns so the per-step word reads stay conflict-free;
//  - NW = 16: one 512-thread CTA per SM computes 256 rows (gate/up: 128 gate + 128 up rows; down: 2 blocks of 256)
//    for the same 64-token tile, so every staged X byte feeds twice the rows (NW = 8: 128 rows, 2 CTAs/SM, X in a
//    2-stage ring to fit the W buffers);
//  - each thread's X sources (token row, 16-B column) are hoisted out of the K loop.
// Grids: gate/up (512 / (BR/2), entries), down (2048 / 512, entries); dynamic SMEM pfx_smem(NW).
// Measured (mb, M = 4096, 40 layers): gate/up 105-110 -> 91.7 ms, down 58-60 -> 53.0-53.6 ms with NW = 8; NW = 16 is
// slower (98.4 / 58.7: one CTA per SM, its barrier no longer overlaps another CTA's mma). Also tried, all exact, all
// slower: L2 prefetch of the next stripe (+2 ms), cp.async.bulk per weight row (+70-115 ms), issuing the next stage
// between the mma halves (+6 ms), a dedicated producer warp with mbarrier hand-over (96 ms: one warp cannot issue
// 600+ copies per step fast enough), the down tile's whole eact slice resident in SMEM (62 ms vs 54: 1 CTA/SM).
// ============================================================================================================
__host__ __device__ constexpr int pfx_xns(int nw) { return nw == 16 ? 3 : 2; }
__host__ __device__ constexpr int pfx_smem(int nw) {
    // lut 8192 | srow 256 | sX xns*64*72*2 | sWlo 2*BR*64 | sWhi 2*BR*16 | sSc 2*BR*8
    return 8192 + 256 + pfx_xns(nw) * 64 * 72 * 2 + 2 * (nw * 16) * (64 + 16 + 8);
}
template <int GU, int NW>
__device__ __forceinline__ void pfx_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, bf16* __restrict__ Y) {
    if ((int)blockIdx.y >= *nexp) return;
    constexpr int TOK = 64, CT = 8, NT = NW * 32, BR = NW * 16, XNS = pfx_xns(NW);
    constexpr int K = GU ? Q4_D : Q4_MOE_I;
    constexpr int NSTR = K / 512, ROW_B = NSTR * 160;
    constexpr int NRB = GU ? 1 : 512 / BR;                 // down: row blocks per CTA (CTA covers 512 rows, as tc_pmq_dn_r4)
    constexpr int NSTEPS = GU ? NSTR * 8 : NRB * 8, NCH = NSTEPS / 4;
    extern __shared__ __align__(16) uint8_t pfx_sm[];
    uint32_t* s_lut = reinterpret_cast<uint32_t*>(pfx_sm);
    int* srow = reinterpret_cast<int*>(pfx_sm + 8192);
    bf16 (*sX)[TOK][72] = reinterpret_cast<bf16 (*)[TOK][72]>(pfx_sm + 8192 + 256);
    uint8_t* wbase = pfx_sm + 8192 + 256 + XNS * TOK * 72 * 2;
    uint32_t (*sWlo)[BR][16] = reinterpret_cast<uint32_t (*)[BR][16]>(wbase);
    uint32_t (*sWhi)[BR][4] = reinterpret_cast<uint32_t (*)[BR][4]>(wbase + 2 * BR * 64);
    uint8_t (*sSc)[BR][8] = reinterpret_cast<uint8_t (*)[BR][8]>(wbase + 2 * BR * 80);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const ExpPtr* E = ep + e;
    // staged row i (0..BR-1): gu i < BR/2 gate row r0 + i, else up row r0 + i - BR/2 (first NW/2 warps gate, rest up);
    // dn row (blockIdx.x * NRB + rb) * BR + i
    auto wrow = [&](int i) -> const uint8_t* {
        if (GU) return ((i < BR / 2) ? E->gc : E->uc) + (size_t)(blockIdx.x * (BR / 2) + (i & (BR / 2 - 1))) * ROW_B;
        return E->dc + (size_t)(blockIdx.x * NRB * BR + i) * 160;
    };
    auto srow_sc = [&](int i) -> const uint8_t* {
        if (GU) return ((i < BR / 2) ? E->gs : E->us) + (size_t)(blockIdx.x * (BR / 2) + (i & (BR / 2 - 1))) * (K >> 6);
        return E->ds + (size_t)(blockIdx.x * NRB * BR + i) * 8;
    };
    const float ws2 = GU ? (warp < NW / 2 ? E->wg : E->wu) : E->wd;
    const int ra0 = tid >> 2, part = tid & 3; // w_lo staging: rows ra0 and ra0 + NT/4 (BR*4 16-B parts = 2 per thread)
    const uint8_t* wlo0 = wrow(ra0);
    const uint8_t* wlo1 = wrow(ra0 + NT / 4);
    const uint8_t* whr = wrow(tid % BR);     // threads < BR: w_hi of row tid
    const uint8_t* scr = srow_sc(tid % BR);  // threads >= BR: scales of row tid - BR
    // chunk ch (4 steps) -> byte offset within the staged rows: gu stripe ch >> 1, dn row block ch >> 1 (rows BR * 160 B apart)
    auto choff = [&](int ch) -> size_t { return GU ? (size_t)(ch >> 1) * 160 + (ch & 1) * 64 : (size_t)(ch >> 1) * BR * 160 + (ch & 1) * 64; };
    sfk_load_lut(s_lut, tid, NT);
    const uint8_t* lutb = reinterpret_cast<const uint8_t*>(s_lut) + 8 * (lane & 15);
    const int rA = warp * 16 + g, rB = rA + 8;
    const int swA = (rA >> 1) & 3, swB = (rB >> 1) & 3;
    for (int c0 = 0; c0 < cnt; c0 += TOK) {
        __syncthreads();
        if (tid < TOK) {
            const int j = c0 + tid;
            if (j < cnt) { const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK; srow[tid] = GU ? row * Q4_D : row * Q4_ACT_TOT + k * Q4_MOE_I; }
            else srow[tid] = -1;
        }
        __syncthreads();
        const int ntile = min(CT, (cnt - c0 + 7) / 8);
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
        // X tile per step: 64 tokens x 8 16-B columns = 512 copies (NT = 512: one per thread, NT = 256: two)
        constexpr int XR = 512 / NT;
        int xo[XR]; bool xv[XR];
#pragma unroll
        for (int r = 0; r < XR; r++) { const int tk = (tid + r * NT) >> 3, o = srow[tk]; xv[r] = tk < ntile * 8 && o >= 0; xo[r] = xv[r] ? o : 0; }
        auto stage_x = [&](int step, int buf) {
            const int kb = GU ? step * 64 : (step & 7) * 64;
#pragma unroll
            for (int r = 0; r < XR; r++) {
                const int idx = tid + r * NT;
                cp16(&sX[buf][idx >> 3][(idx & 7) * 8], X + (size_t)xo[r] + kb + (idx & 7) * 8, xv[r]);
            }
        };
        auto stage_w = [&](int ch, int wb) {
            const size_t off = choff(ch);
            cp16(&sWlo[wb][ra0][4 * (part ^ ((ra0 >> 1) & 3))], wlo0 + off + 16 * part, true);
            cp16(&sWlo[wb][ra0 + NT / 4][4 * (part ^ (((ra0 + NT / 4) >> 1) & 3))], wlo1 + off + 16 * part, true);
            if (tid < BR) cp16(&sWhi[wb][tid][0], whr + off + 128 - (ch & 1) * 48, true);
            else if ((ch & 1) == 0) cp8(&sSc[(ch >> 1) & 1][tid - BR][0], GU ? scr + 8 * (ch >> 1) : scr + (size_t)(ch >> 1) * BR * 8);
        };
        // prologue: W chunk 0 + X steps 0 .. XNS-2, one commit group per X step (W chunk c + 1 rides with X step 4c + 1)
        stage_w(0, 0);
#pragma unroll
        for (int s0 = 0; s0 < XNS - 1; s0++) { stage_x(s0, s0); cp_commit(); }
        auto kloop = [&](auto ntc) {
            constexpr int NTL = decltype(ntc)::value;
#pragma unroll 1
            for (int step = 0; step < NSTEPS; step++) {
                cp_wait<XNS - 2>();
                __syncthreads();
                { const int ns = step + XNS - 1; if (ns < NSTEPS) stage_x(ns, ns % XNS); }
                if ((step & 3) == 0 && (step >> 2) + 1 < NCH) stage_w((step >> 2) + 1, ((step >> 2) + 1) & 1);
                cp_commit();
                const int buf = step % XNS, wb = (step >> 2) & 1, s4 = step & 3, s64 = step & 7, sp = (step >> 3) & 1;
                const uint32_t LA = sWlo[wb][rA][4 * (s4 ^ swA) + t], LB = sWlo[wb][rB][4 * (s4 ^ swB) + t];
                const uint32_t hA = ((sWhi[wb][rA][s4] >> (8 * t)) & 0xffu) << 11, hB = ((sWhi[wb][rB][s4] >> (8 * t)) & 0xffu) << 11;
                const uint32_t bsA = e4m3_pos_bf(sSc[sp][rA][s64] & 0x7fu), bsB = e4m3_pos_bf(sSc[sp][rB][s64] & 0x7fu);
                const uint32_t scA2 = bsA | (bsA << 16), scB2 = bsB | (bsB << 16);
                uint32_t ua[4][4];
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    pmp_dec(LA, hA, q, lutb, scA2, ua[q][0], ua[q][2]);
                    pmp_dec(LB, hB, q, lutb, scB2, ua[q][1], ua[q][3]);
                }
#pragma unroll
                for (int qp = 0; qp < 2; qp++) {
                    uint4 xq[NTL];
#pragma unroll
                    for (int c = 0; c < NTL; c++) xq[c] = *reinterpret_cast<const uint4*>(&sX[buf][c * 8 + g][t * 16 + qp * 8]);
#pragma unroll
                    for (int qq = 0; qq < 2; qq++) {
                        const int q = qp * 2 + qq;
#pragma unroll
                        for (int c = 0; c < NTL; c++)
                            mma16816(acc[c], ua[q][0], ua[q][1], ua[q][2], ua[q][3], qq ? xq[c].z : xq[c].x, qq ? xq[c].w : xq[c].y);
                    }
                }
                if (!GU && s64 == 7) { // row block done: bf16 slots, restart the accumulators (as tc_pmq_dn_r4 with bfo = 1)
                    const int n0 = (blockIdx.x * NRB + (step >> 3)) * BR + warp * 16;
#pragma unroll
                    for (int c = 0; c < CT; c++) {
#pragma unroll
                        for (int j2 = 0; j2 < 2; j2++) {
                            const int j = c0 + c * 8 + 2 * t + j2;
                            if (j < cnt) {
                                const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                                const size_t yb = ((size_t)row * Q4_TOPK + k) * Q4_D + n0;
                                Y[yb + g] = __float2bfloat16_rn(acc[c][j2] * ws2); Y[yb + g + 8] = __float2bfloat16_rn(acc[c][2 + j2] * ws2);
                            }
                        }
                        acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
                    }
                }
            }
        };
        switch (ntile) {
            case 1: kloop(std::integral_constant<int, 1>{}); break;
            case 2: kloop(std::integral_constant<int, 2>{}); break;
            case 3: kloop(std::integral_constant<int, 3>{}); break;
            case 4: kloop(std::integral_constant<int, 4>{}); break;
            case 5: kloop(std::integral_constant<int, 5>{}); break;
            case 6: kloop(std::integral_constant<int, 6>{}); break;
            case 7: kloop(std::integral_constant<int, 7>{}); break;
            default: kloop(std::integral_constant<int, CT>{}); break;
        }
        cp_wait<0>();
        if constexpr (GU) {
            // gate/up as bf16 of acc * ws2 -> SMEM [64 tok][BR rows] (over the W buffers), then SwiGLU + H_32 (as tc_pmq_sf4d6_g1_sw)
            constexpr int EP = BR + 8;
            static_assert(TOK * EP * 2 <= 2 * BR * 88, "eact staging must fit the W buffers");
            bf16 (*sE)[EP] = reinterpret_cast<bf16 (*)[EP]>(wbase);
            __syncthreads();
#pragma unroll
            for (int c = 0; c < CT; c++)
#pragma unroll
                for (int j2 = 0; j2 < 2; j2++) {
                    const int jt = c * 8 + 2 * t + j2;
                    sE[jt][warp * 16 + g] = __float2bfloat16_rn(acc[c][j2] * ws2);
                    sE[jt][warp * 16 + g + 8] = __float2bfloat16_rn(acc[c][2 + j2] * ws2);
                }
            __syncthreads();
            const int nv = min(TOK, cnt - c0);
            constexpr int NG = BR / 64; // 32-column groups per token
            for (int pi = warp; pi < nv * NG; pi += NW) {
                const int jt = pi / NG, cb = pi % NG, c = cb * 32 + lane;
                const float gg = __bfloat162float(sE[jt][c]), uu = __bfloat162float(sE[jt][BR / 2 + c]);
                float v = __bfloat162float(__float2bfloat16_rn(warp_bfr(gg / (1.0f + expf(-gg))) * uu));
#pragma unroll
                for (int mask = 1; mask < 32; mask <<= 1) {
                    const float o = __shfl_xor_sync(0xffffffffu, v, mask);
                    v = (lane & mask) ? (o - v) : (v + o);
                }
                const int p = prs[start + c0 + jt];
                Y[(size_t)(p / Q4_TOPK) * Q4_ACT_TOT + (p % Q4_TOPK) * Q4_MOE_I + blockIdx.x * (BR / 2) + c] = __float2bfloat16_rn(v * 0.1767766952966369f);
            }
        }
    }
}
#define PFX_K(NW, MINB) \
extern "C" __global__ void __launch_bounds__(NW * 32, MINB) pfx_gu_sw_w##NW(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact) { \
    PDL_ENTRY pfx_impl<1, NW>(ep, ent, nexp, prs, X, eact); } \
extern "C" __global__ void __launch_bounds__(NW * 32, MINB) pfx_dn_w##NW(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* eact, bf16* Y) { \
    PDL_ENTRY pfx_impl<0, NW>(ep, ent, nexp, prs, eact, Y); }
PFX_K(8, 2) PFX_K(16, 1)

