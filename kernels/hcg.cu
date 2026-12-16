// pf-hc (2026-12-15): hyper-connection prefill kernels, round 5 (FERRITE_HCG). Original work.
// Every kernel here reproduces the arithmetic of the kernel it replaces operation for operation (same mma chains in the
// same K order, same bf16 rounding points, same reduction orders), so outputs are bit-identical.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;

#define HG_D 2048
#define HG_SD 8192
#define HG_R 256
#define HG_US 272   // activation row stride in smem (bytes)

__device__ int hcg_abl = 0;   // bench-only ablations (always 0 in the engine)

template <int SEL>
__device__ __forceinline__ void hg_mma(float* c, const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11, 0}, %12, {%11, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "n"(SEL), "r"(sfb));
}
__device__ __forceinline__ void hg_mma_j(int j, float* c, const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    if ((j & 3) == 0) hg_mma<0>(c, a, b0, b1, sfa, sfb);
    else if ((j & 3) == 1) hg_mma<1>(c, a, b0, b1, sfa, sfb);
    else if ((j & 3) == 2) hg_mma<2>(c, a, b0, b1, sfa, sfb);
    else hg_mma<3>(c, a, b0, b1, sfa, sfb);
}
__device__ __forceinline__ uint4 hg_ldg16(const void* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t hg_ldg4(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t hg_lds(const void* p) {
    uint32_t r; const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
    return r;
}
__device__ __forceinline__ void hg_cp16(void* sdst, const void* gsrc, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(gsrc), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void hg_cp8(void* sdst, const void* gsrc, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(d), "l"(gsrc), "r"(valid ? 8 : 0) : "memory");
}
__device__ __forceinline__ void hg_cp4(void* sdst, const void* gsrc, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(d), "l"(gsrc), "r"(valid ? 4 : 0) : "memory");
}
__device__ __forceinline__ void hg_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N_> __device__ __forceinline__ void hg_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N_) : "memory"); }
__device__ __forceinline__ float hg_bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float hg_bf(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
// two RN bf16 roundings in one packed ALU cvt (F2FP) instead of two F2F: same values as __float2bfloat16_rn
__device__ __forceinline__ uint32_t hg_pk2(float lo, float hi) {
    uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ void hg_bfr2(float& a, float& b) {
    const uint32_t r = hg_pk2(a, b); a = __uint_as_float(r << 16); b = __uint_as_float(r & 0xffff0000u);
}

// ---------------------------------------------------------------------------------------------------------------
// Load-time permute for the stream-grouped HC up: W [8192][256] e4m3 (row n = 4 d + s) + Ws [8192][8] ue8m0 ->
// Wf [512][8][32 lanes] uint4, Sf [512][2][32] u32 in the mma fragment order of hcf_perm, but with the rows regrouped:
// fragment T' = 2 p + f, fragment row r = g + 8 h holds old row n = 4 (8 p + g) + (2 f + h). A lane (g, t) of the warp
// that owns pair p then holds all four streams of d = 8 p + g (f = 0: s 0/1, f = 1: s 2/3) for its tokens 2t, 2t+1,
// so the stream sum needs neither shuffles nor shared memory. grid (512, 8) x 32
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ int hg_uprow(int np) {
    const int T = np >> 4, r = np & 15, p = T >> 1, f = T & 1, g = r & 7, h = r >> 3;
    return 4 * (8 * p + g) + 2 * f + h;
}
extern "C" __global__ void hcg_perm_up(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws,
                                       uint4* __restrict__ Wf, uint32_t* __restrict__ Sf) {
    constexpr int K = HG_R;
    const int T = blockIdx.x, j = blockIdx.y, lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    const int o0 = hg_uprow(16 * T + g), o1 = hg_uprow(16 * T + g + 8);
    const uint8_t* r0 = W + (size_t)o0 * K + 32 * j;
    const uint8_t* r1 = W + (size_t)o1 * K + 32 * j;
    uint4 v;
    v.x = *reinterpret_cast<const uint32_t*>(r0 + 4 * t);
    v.y = *reinterpret_cast<const uint32_t*>(r1 + 4 * t);
    v.z = *reinterpret_cast<const uint32_t*>(r0 + 16 + 4 * t);
    v.w = *reinterpret_cast<const uint32_t*>(r1 + 16 + 4 * t);
    Wf[((size_t)T * (K / 32) + j) * 32 + lane] = v;
    if ((j & 3) == 0) {
        uint32_t s = 0u;
        if (t < 2) {
            const uint8_t* sp = Ws + (size_t)(t == 0 ? o0 : o1) * (K / 32) + j;
            s = (uint32_t)sp[0] | ((uint32_t)sp[1] << 8) | ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24);
        }
        Sf[((size_t)T * (K / 128) + j / 4) * 32 + lane] = s;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// HC up + gate + mix (= tc_mxf8_upmix_x3, bit-identical): u[m][4d+s] = sum_k aq[m][k] Wup[4d+s][k],
// mixed[m][d] = bf16((((0 + t0) + t1) + t2) + t3) / 4), t_s = bfr(bfr(sigmoid(bfr(u))) * bfr(h[m][s][d] rinv[m][s] (1 + nw[s][d]))).
// Persistent CTAs walk items (d block of 64, 32-token tile); a warp owns 8 d (= 2 fragments of the stream-grouped
// weights, kept in registers while the d block does not change). Per item the X tile, its scales, the h slab
// [32 tok][4 s][64 d] and rinv are cp.async double-buffered. grid (n) x 256
// ---------------------------------------------------------------------------------------------------------------
constexpr int HG_HROW = 4 * 64 * 2 + 16;                 // h slab token row (bytes), padded: tokens 2t land 4 words apart
// per-item buffer for TOK = 8 CT tokens: X tile, X scales, h slab [TOK][4 s][64 d], rinv [TOK][4]
template <int CT> struct HgUpGeo {
    static constexpr int TOK = 8 * CT, XB = TOK * HG_US, SB = TOK * 8, HB = TOK * HG_HROW, RB = TOK * 16;
    static constexpr int BUF = XB + SB + HB + RB, SMEM = 2 * BUF;
};
// Correctly rounded 1/x without the compiler's per-call slow-path branch (whose BSSY/BSYNC regions serialise the sigmoids):
// the same MUFU.RCP + one FMA Newton step the compiler emits for its fast range. Exact (= 1.0f / x, the IEEE quotient)
// whenever x's exponent field is in [1, 252]; hg_rcp_ok tells, callers redo the rare others with a real division.
// Verified exhaustively over every float in [1, 2^126) by hcg_test_rcp.
__device__ __forceinline__ float hg_rcp_fast(float x) {
    float r, e;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    asm("fma.rn.f32 %0, %1, %2, -1.0;" : "=f"(e) : "f"(x), "f"(r));
    asm("fma.rn.f32 %0, %1, %2, %1;" : "=f"(r) : "f"(r), "f"(-e));
    return r;
}
// 1 + __expf(-u) without __expf's subnormal-result fix-up: the same MUFU.EX2 of the same product -u * log2(e); where the two
// differ (product < -126) the result is below 2^-126 and 1 + it rounds to 1.0f either way, so 1 + hg_exp_neg(u) == 1 + __expf(-u).
__device__ __forceinline__ float hg_exp_neg(float u) {
    float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(u * -1.4426950216293334961f)); return r;
}
__device__ __forceinline__ bool hg_rcp_ok(float x) { const uint32_t e = (__float_as_uint(x) >> 23) & 255u; return e >= 1u && e <= 252u; }
extern "C" __global__ void hcg_test_rcp(uint32_t lo, uint32_t n, unsigned long long* bad) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = __uint_as_float(lo + i);
    const float a = hg_rcp_fast(x), b = 1.0f / x;
    if (hg_rcp_ok(x) && __float_as_uint(a) != __float_as_uint(b)) atomicAdd(bad, 1ull);
}
// every bf16 u: the up epilogue's sigmoid (hg_exp_neg + hg_rcp_fast, x < 2^126 else division) vs the reference expression
extern "C" __global__ void hcg_test_sig(unsigned long long* bad) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 65536u) return;
    const float u = __uint_as_float(i << 16);
    const float ref = hg_bfr(1.0f / (1.0f + __expf(-u)));
    const float x = 1.0f + hg_exp_neg(u);
    const float g = hg_bfr(x < 0x1p126f ? hg_rcp_fast(x) : 1.0f / x);
    if (__float_as_uint(ref) != __float_as_uint(g) && !(ref != ref && g != g)) atomicAdd(bad, 1ull);
}
// sg(u) = bfr(1 / (1 + exp(-u))): the expression of tc_mxf8_upmix_x3
__device__ __forceinline__ float hg_sig(float u) { return hg_bfr(1.0f / (1.0f + __expf(-u))); }
template <int CT>
__device__ __forceinline__ void hcg_up_impl(const uint4* __restrict__ Wf, const uint32_t* __restrict__ Sf,
        const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M, const bf16* __restrict__ H,
        const float* __restrict__ rinv, const bf16* __restrict__ nw, bf16* __restrict__ mixed) {
    using G = HgUpGeo<CT>;
    constexpr int TOK = G::TOK, HG_BUF = G::BUF, HG_XB = G::XB, HG_SB = G::SB, HG_HB = G::HB;
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int ntt = (M + TOK - 1) / TOK, items = 32 * ntt;
    const int abl = hcg_abl;
    const int i0 = (int)(((long long)blockIdx.x * items) / gridDim.x), i1 = (int)(((long long)(blockIdx.x + 1) * items) / gridDim.x);
    if (i0 >= i1) { PDL_LAUNCH; PDL_WAIT; return; }
    uint4 A[2][8]; uint32_t SA[2][2];
    float onw[4];
    int cur_blk = -1;
    auto load_w = [&](int blk) {
        const int p = blk * 8 + warp;
#pragma unroll
        for (int f = 0; f < 2; f++) {
            const uint4* wp = Wf + (size_t)(2 * p + f) * 8 * 32 + lane;
#pragma unroll
            for (int j = 0; j < 8; j++) A[f][j] = hg_ldg16(wp + j * 32);
            const uint32_t* spp = Sf + (size_t)(2 * p + f) * 2 * 32 + lane;
            SA[f][0] = hg_ldg4(spp); SA[f][1] = hg_ldg4(spp + 32);
        }
        const int d = 8 * p + g;
#pragma unroll
        for (int s = 0; s < 4; s++) onw[s] = 1.0f + __bfloat162float(nw[s * HG_D + d]);
    };
    auto load_item = [&](int it, int b) {
        const int blk = it / ntt, tt = it % ntt, m0 = tt * TOK, d0 = blk * 64;
        uint8_t* base = sm + b * HG_BUF;
        if (abl & 16) { hg_commit(); return; }
        uint8_t* X = base; uint8_t* XS = base + HG_XB; uint8_t* hs = base + HG_XB + HG_SB;
        float* rs = reinterpret_cast<float*>(base + HG_XB + HG_SB + HG_HB);
#pragma unroll
        for (int i = 0; i < TOK / 16; i++) {
            const int id = tid + i * 256, tk = id >> 4, ch = id & 15, m = m0 + tk;
            hg_cp16(X + tk * HG_US + ch * 16, xq + (size_t)(m < M ? m : 0) * HG_R + ch * 16, m < M);
        }
        if (tid < TOK) { const int m = m0 + tid; hg_cp8(XS + tid * 8, xs + (size_t)(m < M ? m : 0) * 8, m < M); }
        // h slab: 32 tok x 4 s x 128 B = 1024 pieces of 16 B, 4 per thread
#pragma unroll
        for (int i = 0; i < TOK / 8; i++) {
            const int id = tid + i * 256, tk = id >> 5, s = (id >> 3) & 3, pc = id & 7, m = m0 + tk;
            hg_cp16(hs + tk * HG_HROW + s * 128 + pc * 16, H + (size_t)(m < M ? m : 0) * HG_SD + s * HG_D + d0 + pc * 8, m < M);
        }
        if (tid >= 64 && tid < 64 + TOK) { const int m = m0 + tid - 64; hg_cp16(rs + (tid - 64) * 4, rinv + (size_t)(m < M ? m : 0) * 4, m < M); }
        hg_commit();
    };
    load_w(i0 / ntt); cur_blk = i0 / ntt;
    PDL_LAUNCH;
    PDL_WAIT;
    load_item(i0, 0);
#pragma unroll 1
    for (int it = i0, k = 0; it < i1; it++, k++) {
        const int blk = it / ntt, tt = it % ntt, m0 = tt * TOK;
        hg_wait<0>();
        __syncthreads();
        if (it + 1 < i1) load_item(it + 1, (k + 1) & 1);
        if (blk != cur_blk) { load_w(blk); cur_blk = blk; }
        const uint8_t* base = sm + (k & 1) * HG_BUF;
        const uint8_t* X = base; const uint8_t* XS = base + HG_XB;
        const uint8_t* hs = base + HG_XB + HG_SB;
        const float* rs = reinterpret_cast<const float*>(base + HG_XB + HG_SB + HG_HB);
        float acc[2][CT][4];
#pragma unroll
        for (int f = 0; f < 2; f++)
#pragma unroll
            for (int c = 0; c < CT; c++) { acc[f][c][0] = acc[f][c][1] = acc[f][c][2] = acc[f][c][3] = 0.f; }
        uint32_t sfb[2][CT];
#pragma unroll
        for (int c = 0; c < CT; c++) {
            const int lm = c * 8 + g;
            sfb[0][c] = (t == 0) ? ((m0 + lm < M) ? *reinterpret_cast<const uint32_t*>(XS + lm * 8) : 0x7f7f7f7fu) : 0u;
            sfb[1][c] = (t == 0) ? ((m0 + lm < M) ? *reinterpret_cast<const uint32_t*>(XS + lm * 8 + 4) : 0x7f7f7f7fu) : 0u;
        }
        const uint8_t* xr = X + g * HG_US + 4 * t;
        if (!(abl & 1))
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int c = 0; c < CT; c++) {
                const uint32_t b0 = hg_lds(xr + c * 8 * HG_US + j * 32), b1 = hg_lds(xr + c * 8 * HG_US + j * 32 + 16);
#pragma unroll
                for (int f = 0; f < 2; f++) hg_mma_j(j, acc[f][c], A[f][j], b0, b1, SA[f][j >> 2], sfb[j >> 2][c]);
            }
        }
        if (abl & 2) continue;
        const int dl = warp * 8 + g;
        const int d = blk * 64 + dl;
#pragma unroll
        for (int c = 0; c < CT; c++) {
            // tokens 2t and 2t+1 together: every bf16 rounding is one packed cvt (ALU) instead of two F2F (XU)
            const int lm0 = c * 8 + 2 * t, m = m0 + lm0;
            const float4 rv0 = *reinterpret_cast<const float4*>(rs + lm0 * 4), rv1 = *reinterpret_cast<const float4*>(rs + lm0 * 4 + 4);
            const uint16_t* hr0 = reinterpret_cast<const uint16_t*>(hs + lm0 * HG_HROW) + dl;
            const uint16_t* hr1 = reinterpret_cast<const uint16_t*>(hs + (lm0 + 1) * HG_HROW) + dl;
            float a0 = 0.f, a1 = 0.f;
#pragma unroll
            for (int s = 0; s < 4; s++) {
                float u0 = acc[s >> 1][c][2 * (s & 1)], u1 = acc[s >> 1][c][2 * (s & 1) + 1];
                hg_bfr2(u0, u1);
                float g0, g1;
                if (abl & 8) { g0 = u0; g1 = u1; }
                else {
                    const float x0 = 1.0f + hg_exp_neg(u0), x1 = 1.0f + hg_exp_neg(u1);
                    g0 = hg_rcp_fast(x0); g1 = hg_rcp_fast(x1);
                    // x >= 1 here, so the fast reciprocal is exact unless x >= 2^126 (u < -87) or NaN
                    if (!(abl & 32) && __builtin_expect(!(x0 < 0x1p126f && x1 < 0x1p126f), 0)) { g0 = 1.0f / x0; g1 = 1.0f / x1; }
                    if (abl & 32) { g0 = 1.0f / x0; g1 = 1.0f / x1; }
                    hg_bfr2(g0, g1);
                }
                const float r0 = s == 0 ? rv0.x : (s == 1 ? rv0.y : (s == 2 ? rv0.z : rv0.w));
                const float r1 = s == 0 ? rv1.x : (s == 1 ? rv1.y : (s == 2 ? rv1.z : rv1.w));
                float n0 = hg_bf(hr0[s * 64]) * r0 * onw[s], n1 = hg_bf(hr1[s * 64]) * r1 * onw[s];
                hg_bfr2(n0, n1);
                float q0 = g0 * n0, q1 = g1 * n1;
                hg_bfr2(q0, q1);
                a0 += q0; a1 += q1;
            }
            if (abl & 64) { if (m < M) mixed[(size_t)m * HG_D + d] = __float2bfloat16_rn(acc[0][c][0]); continue; }
            const uint32_t o = hg_pk2(a0 / 4.0f, a1 / 4.0f);
            if (m < M) *reinterpret_cast<uint16_t*>(mixed + (size_t)m * HG_D + d) = (uint16_t)(o & 0xffffu);
            if (m + 1 < M) *reinterpret_cast<uint16_t*>(mixed + (size_t)(m + 1) * HG_D + d) = (uint16_t)(o >> 16);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256, 2) hcg_up16(const uint4* Wf, const uint32_t* Sf, const uint8_t* xq, const uint8_t* xs, int M,
        const bf16* H, const float* rinv, const bf16* nw, bf16* mixed) { hcg_up_impl<2>(Wf, Sf, xq, xs, M, H, rinv, nw, mixed); }


__device__ __forceinline__ uint32_t hg_pkb(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
// ---------------------------------------------------------------------------------------------------------------
// FERRITE_HCG bit 2: mixer HC write-back epilogue + fin in one kernel, one row per CTA (16 warps = the 16 column tiles).
// = hcf_mixwb_epi (same per-(row, 128-column tile) warp arithmetic and partial sums) followed by gx_hc_fin_rinv (the 16
// tile partials added in tile order from 0, same rinv / next-inj expressions): no ss_ia round trip, one launch per strip.
// grid (M) x 512
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(512) hcg_mixwb_fin(const bf16* __restrict__ branch, int M, bf16* __restrict__ H,
        const float* __restrict__ prev_inj, const bf16* __restrict__ nw, const bf16* __restrict__ inj_w,
        float* __restrict__ rinv_out, float* __restrict__ inj_out) {
    PDL_ENTRY
    __shared__ float part[16][20];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m = blockIdx.x, byn = warp, nb0 = byn * 128, d4 = nb0 + lane * 4;
    float yb[4];
    {
        const uint2 v = *reinterpret_cast<const uint2*>(branch + (size_t)m * HG_D + d4);
        yb[0] = __uint_as_float(v.x << 16); yb[1] = __uint_as_float(v.x & 0xffff0000u);
        yb[2] = __uint_as_float(v.y << 16); yb[3] = __uint_as_float(v.y & 0xffff0000u);
    }
#pragma unroll
    for (int s = 0; s < 4; s++) {
        const size_t so = (size_t)s * HG_D + d4;
        float nwf[4], nw_iw[4][4];
        { const uint2 v = *reinterpret_cast<const uint2*>(nw + so);
          nwf[0] = __uint_as_float(v.x << 16); nwf[1] = __uint_as_float(v.x & 0xffff0000u); nwf[2] = __uint_as_float(v.y << 16); nwf[3] = __uint_as_float(v.y & 0xffff0000u); }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint2 v = *reinterpret_cast<const uint2*>(inj_w + (size_t)k * 8192 + so);
            const float iwf[4] = {__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u)};
#pragma unroll
            for (int j = 0; j < 4; j++) nw_iw[k][j] = (1.0f + nwf[j]) * iwf[j];
        }
        const float inj_s = prev_inj[(size_t)m * 4 + s];
        const size_t h_off = (size_t)m * 8192 + so;
        float hv[4];
        { const uint2 v = *reinterpret_cast<const uint2*>(H + h_off);
          hv[0] = __uint_as_float(v.x << 16); hv[1] = __uint_as_float(v.x & 0xffff0000u); hv[2] = __uint_as_float(v.y << 16); hv[3] = __uint_as_float(v.y & 0xffff0000u); }
        hv[0] = hg_bfr(hv[0] + hg_bfr(yb[0] * inj_s));
        hv[1] = hg_bfr(hv[1] + hg_bfr(yb[1] * inj_s));
        hv[2] = hg_bfr(hv[2] + hg_bfr(yb[2] * inj_s));
        hv[3] = hg_bfr(hv[3] + hg_bfr(yb[3] * inj_s));
        *reinterpret_cast<uint2*>(H + h_off) = make_uint2(hg_pkb(hv[0], hv[1]), hg_pkb(hv[2], hv[3]));
        float ssq = fmaf(hv[0], hv[0], fmaf(hv[1], hv[1], fmaf(hv[2], hv[2], hv[3] * hv[3])));
        float ia0 = fmaf(hv[0], nw_iw[0][0], fmaf(hv[1], nw_iw[0][1], fmaf(hv[2], nw_iw[0][2], hv[3] * nw_iw[0][3])));
        float ia1 = fmaf(hv[0], nw_iw[1][0], fmaf(hv[1], nw_iw[1][1], fmaf(hv[2], nw_iw[1][2], hv[3] * nw_iw[1][3])));
        float ia2 = fmaf(hv[0], nw_iw[2][0], fmaf(hv[1], nw_iw[2][1], fmaf(hv[2], nw_iw[2][2], hv[3] * nw_iw[2][3])));
        float ia3 = fmaf(hv[0], nw_iw[3][0], fmaf(hv[1], nw_iw[3][1], fmaf(hv[2], nw_iw[3][2], hv[3] * nw_iw[3][3])));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ssq += __shfl_xor_sync(0xffffffffu, ssq, off);
            ia0 += __shfl_xor_sync(0xffffffffu, ia0, off);
            ia1 += __shfl_xor_sync(0xffffffffu, ia1, off);
            ia2 += __shfl_xor_sync(0xffffffffu, ia2, off);
            ia3 += __shfl_xor_sync(0xffffffffu, ia3, off);
        }
        if (lane == 0) {
            float* dst = part[byn];
            dst[s] = ssq; dst[4 + s * 4 + 0] = ia0; dst[4 + s * 4 + 1] = ia1; dst[4 + s * 4 + 2] = ia2; dst[4 + s * 4 + 3] = ia3;
        }
    }
    __syncthreads();
    if (tid < 4) {
        const int k = tid;
        float pd[20];
#pragma unroll
        for (int i = 0; i < 20; i++) pd[i] = 0.f;
        for (int t = 0; t < 16; t++) {
#pragma unroll
            for (int i = 0; i < 20; i++) pd[i] += part[t][i];
        }
        const float r0 = 1.0f / sqrtf(pd[0] / 2048.0f + 1e-6f);
        const float r1 = 1.0f / sqrtf(pd[1] / 2048.0f + 1e-6f);
        const float r2 = 1.0f / sqrtf(pd[2] / 2048.0f + 1e-6f);
        const float r3 = 1.0f / sqrtf(pd[3] / 2048.0f + 1e-6f);
        const float rk = (k == 0) ? r0 : (k == 1 ? r1 : (k == 2 ? r2 : r3));
        rinv_out[(size_t)m * 4 + k] = rk;
        const float sv = pd[4 + 0 * 4 + k] * r0 + pd[4 + 1 * 4 + k] * r1 + pd[4 + 2 * 4 + k] * r2 + pd[4 + 3 * 4 + k] * r3;
        const float v = hg_bfr(hg_bfr(sv) / 4.0f);
        inj_out[(size_t)m * 4 + k] = hg_bfr(2.0f * hg_bfr(1.0f / (1.0f + __expf(-v))));
    }
}
