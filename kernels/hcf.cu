// opt-pre3 (2026-12-15): row-tile hyper-connection down / up kernels (FERRITE_HCF). Original work.
// The tiled HC GEMMs (gx_dense_xqh2: N = 256, K = 8192; tc_mxf8_upmix_x3: N = 8192, K = 256) launch few, long CTAs
// (32 CTAs per 1024-row strip for the down) and run at 35 TFLOPS: neither DRAM- nor mma-bound but latency-bound.
// Here a CTA owns 32 tokens and a wide slice of output rows; every warp streams its weight fragments straight from L2 into
// registers (weights pre-permuted once at load into the per-lane mma fragment order: one coalesced 16-byte load per lane per
// 16x32 fragment), activations come from shared memory. Each output sees exactly the same mma sequence as before (k32 steps in
// ascending order from a zero accumulator, same operand bytes, same scale bytes), and the quantiser / activation / mix
// arithmetic is copied from the old kernels, so the outputs are bit-identical.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;

#define HF_D 2048
#define HF_SD 8192
#define HF_R 256
#define HF_RS 144   // activation row stride in smem (bytes) for the down: (g, t) -> word 36 g + t, 32 distinct banks
#define HF_US 272   // activation row stride for the up (K = 256 bytes + 16)
// bench-only ablations (mb/hcfb.cu sets it; always 0 in the engine): 1 = skip the down's h quantiser, 2 = skip its mma, 4 = skip weight loads
__device__ int hcf_abl = 0;

template <int SEL>
__device__ __forceinline__ void hf_mma(float* c, const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11, 0}, %12, {%11, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "n"(SEL), "r"(sfb));
}
__device__ __forceinline__ void hf_mma_sel(int sel, float* c, const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    if (sel == 0) hf_mma<0>(c, a, b0, b1, sfa, sfb);
    else if (sel == 1) hf_mma<1>(c, a, b0, b1, sfa, sfb);
    else if (sel == 2) hf_mma<2>(c, a, b0, b1, sfa, sfb);
    else hf_mma<3>(c, a, b0, b1, sfa, sfb);
}
__device__ __forceinline__ uint4 hf_ldg16(const void* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t hf_ldg4(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t hf_lds(const void* p) {
    uint32_t r; const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
    return r;
}
// ---- copied from gemmx.cu (same arithmetic) ----
__device__ __forceinline__ uint32_t hf_cvt_f32x4_e4m3x4(float f0, float f1, float f2, float f3) {
    unsigned short lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(f1), "f"(f0));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(f3), "f"(f2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void hf_bf2f(uint32_t packed, float& f0, float& f1) {
    f0 = __uint_as_float(packed << 16);
    f1 = __uint_as_float(packed & 0xffff0000u);
}
__device__ __forceinline__ uint32_t hf_ue8m0_from_amax(float am, float& inv) {
    if (am <= 0.f) { inv = 0.f; return 127u; }
    uint32_t u = (__float_as_uint(am * (1.0f / 448.0f)) + 0x007fffffu) >> 23;
    if (u < 1u) u = 1u;
    if (u > 254u) u = 254u;
    inv = __uint_as_float((254u - u) << 23);
    return u;
}
__device__ __forceinline__ float hf_bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
struct HfPre { uint4 x[2]; uint4 w[2]; };
__device__ __forceinline__ void hf_pre_load(HfPre& p, const bf16* __restrict__ src, const bf16* __restrict__ nwp, bool valid) {
    if (valid) {
#pragma unroll
        for (int i = 0; i < 2; i++)
            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(p.x[i].x), "=r"(p.x[i].y), "=r"(p.x[i].z), "=r"(p.x[i].w) : "l"(src + 8 * i));
    } else {
        p.x[0] = p.x[1] = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(p.w[i].x), "=r"(p.w[i].y), "=r"(p.w[i].z), "=r"(p.w[i].w) : "l"(nwp + 8 * i));
}
// = gx_hpre_quant
__device__ __forceinline__ void hf_pre_quant(const HfPre& p, bool valid, float rv, uint8_t* dst_q, uint8_t* dst_s, int half) {
    float v[16];
    float am = 0.f;
    if (valid) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint4 x = p.x[i], w = p.w[i];
            float wf[8];
            hf_bf2f(x.x, v[8 * i + 0], v[8 * i + 1]);
            hf_bf2f(x.y, v[8 * i + 2], v[8 * i + 3]);
            hf_bf2f(x.z, v[8 * i + 4], v[8 * i + 5]);
            hf_bf2f(x.w, v[8 * i + 6], v[8 * i + 7]);
            hf_bf2f(w.x, wf[0], wf[1]);
            hf_bf2f(w.y, wf[2], wf[3]);
            hf_bf2f(w.z, wf[4], wf[5]);
            hf_bf2f(w.w, wf[6], wf[7]);
#pragma unroll
            for (int j = 0; j < 8; j++) v[8 * i + j] = __bfloat162float(__float2bfloat16_rn(v[8 * i + j] * rv * (1.0f + wf[j])));
        }
#pragma unroll
        for (int i = 0; i < 16; i++) am = fmaxf(am, fabsf(v[i]));
    }
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if (!valid) {
        *reinterpret_cast<uint4*>(dst_q) = make_uint4(0, 0, 0, 0);
        if (half == 0) *dst_s = 127u;
        return;
    }
    float inv;
    const uint32_t sc = hf_ue8m0_from_amax(am, inv);
    uint4 q0;
    q0.x = hf_cvt_f32x4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    q0.y = hf_cvt_f32x4_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    q0.z = hf_cvt_f32x4_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    q0.w = hf_cvt_f32x4_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    *reinterpret_cast<uint4*>(dst_q) = q0;
    if (half == 0) *dst_s = (uint8_t)sc;
}

// ---------------------------------------------------------------------------------------------------------------
// Load-time permute: W [N][K] e4m3 + Ws [N][K/32] ue8m0 -> Wf [N/16][K/32][32 lanes] uint4 (a0..a3 of lane (g, t)),
// Sf [N/16][K/128][32 lanes] u32 (lane t = 0: scale word of row g, t = 1: row g + 8, else 0; byte i = k32 step 4 j4 + i).
// grid (N/16, K/32) x 32
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ void hcf_perm(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, int N, int K,
                                    uint4* __restrict__ Wf, uint32_t* __restrict__ Sf) {
    const int T = blockIdx.x, j = blockIdx.y, lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    const uint8_t* r0 = W + (size_t)(16 * T + g) * K + 32 * j;
    const uint8_t* r1 = r0 + (size_t)8 * K;
    uint4 v;
    v.x = *reinterpret_cast<const uint32_t*>(r0 + 4 * t);
    v.y = *reinterpret_cast<const uint32_t*>(r1 + 4 * t);
    v.z = *reinterpret_cast<const uint32_t*>(r0 + 16 + 4 * t);
    v.w = *reinterpret_cast<const uint32_t*>(r1 + 16 + 4 * t);
    Wf[((size_t)T * (K / 32) + j) * 32 + lane] = v;
    if ((j & 3) == 0) {
        uint32_t s = 0u;
        if (t < 2) {
            const uint8_t* sp = Ws + (size_t)(16 * T + g + 8 * t) * (K / 32) + j;
            s = (uint32_t)sp[0] | ((uint32_t)sp[1] << 8) | ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24);
        }
        Sf[((size_t)T * (K / 128) + j / 4) * 32 + lane] = s;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// HC down + act: dn[m][n] = sum_k normed(h)[m][k] W[n][k] (n < 256, K = 8192), normed = bf16(h * rinv[m][k/2048] * (1 + nw[k]))
// quantised per 32 like gx_dense_xqh2; then the hc_act_mx8 epilogue -> aq [M][256] e4m3, as [M][8].
// CTA: 32 tokens x TN = 16 WT NW rows, NW warps x WT 16-row fragments. grid (ceil(M/32), 256 / TN) x 32 NW.
// Each thread quantises E = 4096 / (32 NW) consecutive elements of one token per 128-element K stage.
// dn (optional, may be 0): the f32 down output [M][ldd].
// ---------------------------------------------------------------------------------------------------------------
template <int E> struct HfPreE { uint4 x[E / 8]; uint4 w[E / 8]; };
template <int E>
__device__ __forceinline__ void hf_pre_load_e(HfPreE<E>& p, const bf16* __restrict__ src, const bf16* __restrict__ nwp, bool valid) {
#pragma unroll
    for (int i = 0; i < E / 8; i++) {
        if (valid) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(p.x[i].x), "=r"(p.x[i].y), "=r"(p.x[i].z), "=r"(p.x[i].w) : "l"(src + 8 * i));
        else p.x[i] = make_uint4(0, 0, 0, 0);
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(p.w[i].x), "=r"(p.w[i].y), "=r"(p.w[i].z), "=r"(p.w[i].w) : "l"(nwp + 8 * i));
    }
}
// same per-element arithmetic as gx_hpre_quant; the 32-group amax is reduced over the 32 / E lanes that share it
template <int E>
__device__ __forceinline__ void hf_pre_quant_e(const HfPreE<E>& p, bool valid, float rv, uint8_t* dst_q, uint8_t* dst_s, int part) {
    float v[E];
    float am = 0.f;
    if (valid) {
#pragma unroll
        for (int i = 0; i < E / 8; i++) {
            const uint4 x = p.x[i], w = p.w[i];
            float wf[8];
            hf_bf2f(x.x, v[8 * i + 0], v[8 * i + 1]);
            hf_bf2f(x.y, v[8 * i + 2], v[8 * i + 3]);
            hf_bf2f(x.z, v[8 * i + 4], v[8 * i + 5]);
            hf_bf2f(x.w, v[8 * i + 6], v[8 * i + 7]);
            hf_bf2f(w.x, wf[0], wf[1]);
            hf_bf2f(w.y, wf[2], wf[3]);
            hf_bf2f(w.z, wf[4], wf[5]);
            hf_bf2f(w.w, wf[6], wf[7]);
#pragma unroll
            for (int j = 0; j < 8; j++) v[8 * i + j] = __bfloat162float(__float2bfloat16_rn(v[8 * i + j] * rv * (1.0f + wf[j])));
        }
#pragma unroll
        for (int i = 0; i < E; i++) am = fmaxf(am, fabsf(v[i]));
    }
#pragma unroll
    for (int o = 1; o < 32 / E; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (!valid) {
        if (E == 16) *reinterpret_cast<uint4*>(dst_q) = make_uint4(0, 0, 0, 0);
        else *reinterpret_cast<uint2*>(dst_q) = make_uint2(0, 0);
        if (part == 0) *dst_s = 127u;
        return;
    }
    float inv;
    const uint32_t sc = hf_ue8m0_from_amax(am, inv);
    uint32_t q[E / 4];
#pragma unroll
    for (int i = 0; i < E / 4; i++) q[i] = hf_cvt_f32x4_e4m3x4(v[4 * i] * inv, v[4 * i + 1] * inv, v[4 * i + 2] * inv, v[4 * i + 3] * inv);
    if (E == 16) *reinterpret_cast<uint4*>(dst_q) = make_uint4(q[0], q[1], q[2 % (E / 4)], q[3 % (E / 4)]);
    else *reinterpret_cast<uint2*>(dst_q) = make_uint2(q[0], q[1]);
    if (part == 0) *dst_s = (uint8_t)sc;
}
template <int NW, int WT>
__device__ __forceinline__ void hcf_down_impl(const uint4* __restrict__ Wf, const uint32_t* __restrict__ Sf, const bf16* __restrict__ H,
        const float* __restrict__ rinv, const bf16* __restrict__ nw, int M, float* __restrict__ dn, int ldd,
        uint8_t* __restrict__ aq, uint8_t* __restrict__ as, uint8_t* sm) {
    constexpr int K = HF_SD, NIT = K / 128, KS = K / 32, TN = 16 * WT * NW, CT = 4, NT = 32 * NW, E = 4096 / NT, PPT = 128 / E;
    constexpr int XB = 32 * HF_RS, STB = XB + 32 * 4;
    const int abl = hcf_abl;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.x * 32, nb0 = blockIdx.y * TN;
    const int T0 = (nb0 >> 4) + warp * WT;
    float* rsm = reinterpret_cast<float*>(sm + 2 * STB);           // [32][4]
    const uint4* wp[WT]; const uint32_t* sp[WT];
#pragma unroll
    for (int w = 0; w < WT; w++) { wp[w] = Wf + (size_t)(T0 + w) * KS * 32 + lane; sp[w] = Sf + (size_t)(T0 + w) * NIT * 32 + lane; }
    // weights do not depend on the previous kernel: first stage before the PDL wait
    uint4 A0[WT][4], A1[WT][4]; uint32_t S0[WT], S1[WT];
#pragma unroll
    for (int w = 0; w < WT; w++) {
#pragma unroll
        for (int q = 0; q < 4; q++) A0[w][q] = hf_ldg16(wp[w] + q * 32);
        S0[w] = hf_ldg4(sp[w]);
    }
    PDL_LAUNCH;
    PDL_WAIT;
    const int tok = tid / PPT, off = (tid % PPT) * E, grp = off >> 5, part = (off & 31) / E, mq = m0 + tok;
    const bool qv = mq < M;
    const bf16* hrow = H + (size_t)(qv ? mq : 0) * K + off;
    const bf16* nwq = nw + off;
    HfPreE<E> P0, P1;
    hf_pre_load_e<E>(P0, hrow, nwq, qv);
    hf_pre_load_e<E>(P1, hrow + 128, nwq + 128, qv);
    if (tid < 32) {
        const int m = m0 + tid;
        float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m < M) r = *reinterpret_cast<const float4*>(rinv + (size_t)m * 4);
        *reinterpret_cast<float4*>(rsm + tid * 4) = r;
    }
    __syncthreads();
    auto quant = [&](const HfPreE<E>& p, int it) {
        uint8_t* base = sm + (it & 1) * STB;
        hf_pre_quant_e<E>(p, qv, rsm[tok * 4 + (it * 128) / HF_D], base + tok * HF_RS + off, base + XB + tok * 4 + grp, part);
    };
    quant(P0, 0);
    hf_pre_load_e<E>(P0, hrow + 2 * 128, nwq + 2 * 128, qv);
    __syncthreads();
    float acc[WT][CT][4];
#pragma unroll
    for (int w = 0; w < WT; w++)
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[w][c][0] = acc[w][c][1] = acc[w][c][2] = acc[w][c][3] = 0.f; }
    auto body = [&](int it, uint4 (&Ac)[WT][4], uint32_t (&Sc)[WT], uint4 (&An)[WT][4], uint32_t (&Sn)[WT], HfPreE<E>& pn) {
        if (it + 1 < NIT && !(abl & 4)) {
#pragma unroll
            for (int w = 0; w < WT; w++) {
#pragma unroll
                for (int q = 0; q < 4; q++) An[w][q] = hf_ldg16(wp[w] + ((it + 1) * 4 + q) * 32);
                Sn[w] = hf_ldg4(sp[w] + (it + 1) * 32);
            }
        }
        const uint8_t* base = sm + (it & 1) * STB;
        const uint8_t* xr = base + g * HF_RS + 4 * t;
        uint32_t sfb[CT];
#pragma unroll
        for (int c = 0; c < CT; c++) sfb[c] = (t == 0) ? hf_lds(base + XB + (c * 8 + g) * 4) : 0u;
        if (!(abl & 2))
#pragma unroll
        for (int q = 0; q < 4; q++) {
#pragma unroll
            for (int c = 0; c < CT; c++) {
                const uint32_t b0 = hf_lds(xr + c * 8 * HF_RS + q * 32), b1 = hf_lds(xr + c * 8 * HF_RS + q * 32 + 16);
#pragma unroll
                for (int w = 0; w < WT; w++) {
                    if (q == 0) hf_mma<0>(acc[w][c], Ac[w][q], b0, b1, Sc[w], sfb[c]);
                    else if (q == 1) hf_mma<1>(acc[w][c], Ac[w][q], b0, b1, Sc[w], sfb[c]);
                    else if (q == 2) hf_mma<2>(acc[w][c], Ac[w][q], b0, b1, Sc[w], sfb[c]);
                    else hf_mma<3>(acc[w][c], Ac[w][q], b0, b1, Sc[w], sfb[c]);
                }
            }
        }
        if (it + 1 < NIT && !(abl & 1)) {
            quant(pn, it + 1);
            if (it + 3 < NIT) hf_pre_load_e<E>(pn, hrow + (size_t)(it + 3) * 128, nwq + (size_t)(it + 3) * 128, qv);
        }
        __syncthreads();
    };
#pragma unroll 1
    for (int it = 0; it < NIT; it += 2) {
        body(it, A0, S0, A1, S1, P1);
        body(it + 1, A1, S1, A0, S0, P0);
    }
    // epilogue: acc -> sY [32 tok][TN] f32 (x ws2 = 1.0 in the old kernel: exact)
    float* sY = reinterpret_cast<float*>(sm);
#pragma unroll
    for (int w = 0; w < WT; w++)
#pragma unroll
        for (int c = 0; c < CT; c++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int j = 0; j < 2; j++) sY[(c * 8 + 2 * t + j) * TN + (warp * WT + w) * 16 + g + 8 * h] = acc[w][c][2 * h + j];
    __syncthreads();
    if (dn) {
        for (int i = tid; i < 32 * TN; i += NT) {
            const int tk = i / TN, n = i % TN, m = m0 + tk;
            if (m < M) dn[(size_t)m * ldd + nb0 + n] = sY[i];
        }
    }
    // = hc_act_mx8_b: one 32-row group per warp pass (warp-wide amax), tokens split over the warps
    constexpr int TPW = 32 / NW;
#pragma unroll 1
    for (int tk = warp * TPW; tk < warp * TPW + TPW; tk++) {
        const int m = m0 + tk;
        if (m >= M) break;
#pragma unroll
        for (int gi = 0; gi < TN / 32; gi++) {
            const int i = gi * 32 + lane;
            const float v = hf_bfr(hf_bfr(sY[tk * TN + i]) / 4.0f);
            const float a = hf_bfr(v / (1.0f + __expf(-v)));
            float am = fabsf(a);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            uint32_t sc = 127u;
            float inv = 0.f;
            if (am > 0.f) {
                uint32_t u = (__float_as_uint(am * (1.0f / 448.0f)) + 0x007fffffu) >> 23;
                u = u < 1u ? 1u : (u > 254u ? 254u : u);
                inv = __uint_as_float((254u - u) << 23);
                sc = u;
            }
            __nv_fp8_e4m3 qq(a * inv);
            aq[(size_t)m * HF_R + nb0 + i] = qq.__x;
            if (lane == 0) as[(size_t)m * 8 + ((nb0 + i) >> 5)] = (uint8_t)sc;
        }
    }
}
// ---- warp-specialised variant (FERRITE_HCF_DW=3): warps 0-7 mma (2 fragments each, weights prefetched 2 stages ahead in
// registers), warps 8-11 quantise h into a 4-deep smem ring (one 32-element group per thread per stage, no shuffles).
// full[b] / empty[b] are named barriers 1+b / 5+b with 384 participants. Same operands and mma order -> bit-identical.
__device__ __forceinline__ void hf_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void hf_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void hf_quant32(const uint4 (&x)[4], const uint4 (&w)[4], bool valid, float rv, uint8_t* dst_q, uint8_t* dst_s) {
    if (!valid) {
        *reinterpret_cast<uint4*>(dst_q) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dst_q + 16) = make_uint4(0, 0, 0, 0);
        *dst_s = 127u;
        return;
    }
    float v[32];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float wf[8];
        hf_bf2f(x[i].x, v[8 * i + 0], v[8 * i + 1]);
        hf_bf2f(x[i].y, v[8 * i + 2], v[8 * i + 3]);
        hf_bf2f(x[i].z, v[8 * i + 4], v[8 * i + 5]);
        hf_bf2f(x[i].w, v[8 * i + 6], v[8 * i + 7]);
        hf_bf2f(w[i].x, wf[0], wf[1]);
        hf_bf2f(w[i].y, wf[2], wf[3]);
        hf_bf2f(w[i].z, wf[4], wf[5]);
        hf_bf2f(w[i].w, wf[6], wf[7]);
#pragma unroll
        for (int j = 0; j < 8; j++) v[8 * i + j] = __bfloat162float(__float2bfloat16_rn(v[8 * i + j] * rv * (1.0f + wf[j])));
    }
#pragma unroll
    for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(v[i]));
    float inv;
    const uint32_t sc = hf_ue8m0_from_amax(am, inv);
    uint32_t q[8];
#pragma unroll
    for (int i = 0; i < 8; i++) q[i] = hf_cvt_f32x4_e4m3x4(v[4 * i] * inv, v[4 * i + 1] * inv, v[4 * i + 2] * inv, v[4 * i + 3] * inv);
    *reinterpret_cast<uint4*>(dst_q) = make_uint4(q[0], q[1], q[2], q[3]);
    *reinterpret_cast<uint4*>(dst_q + 16) = make_uint4(q[4], q[5], q[6], q[7]);
    *dst_s = (uint8_t)sc;
}
__device__ __forceinline__ void hf_ld32(uint4 (&x)[4], uint4 (&w)[4], const bf16* src, const bf16* nwp, bool valid) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        if (valid) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x[i].x), "=r"(x[i].y), "=r"(x[i].z), "=r"(x[i].w) : "l"(src + 8 * i));
        else x[i] = make_uint4(0, 0, 0, 0);
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[i].x), "=r"(w[i].y), "=r"(w[i].z), "=r"(w[i].w) : "l"(nwp + 8 * i));
    }
}
extern "C" __global__ void __launch_bounds__(384) hcf_down_ws(const uint4* __restrict__ Wf, const uint32_t* __restrict__ Sf, const bf16* __restrict__ H,
        const float* __restrict__ rinv, const bf16* __restrict__ nw, int M, float* __restrict__ dn, int ldd,
        uint8_t* __restrict__ aq, uint8_t* __restrict__ as) {
    extern __shared__ __align__(16) uint8_t sm[];
    constexpr int K = HF_SD, NIT = K / 128, KS = K / 32, TN = 256, CT = 4, NB = 4;
    constexpr int XB = 32 * HF_RS, STB = XB + 32 * 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.x * 32;
    float* rsm = reinterpret_cast<float*>(sm + NB * STB);           // [32][4]
    if (warp >= 8) {
        // ---------------- producers ----------------
        PDL_LAUNCH;
        PDL_WAIT;
        const int q = tid - 256, tok = q >> 2, grp = q & 3, mq = m0 + tok;
        const bool qv = mq < M;
        const float4 r = qv ? *reinterpret_cast<const float4*>(rinv + (size_t)mq * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
        const bf16* hrow = H + (size_t)(qv ? mq : 0) * K + grp * 32;
        const bf16* nwq = nw + grp * 32;
        uint4 X0[4], W0[4], X1[4], W1[4];
        hf_ld32(X0, W0, hrow, nwq, qv);
        hf_ld32(X1, W1, hrow + 128, nwq + 128, qv);
        const int abl = hcf_abl;
        auto prod = [&](int it, uint4 (&x)[4], uint4 (&w)[4]) {
            const int b = it % NB;
            if (it >= NB) hf_bar_sync(5 + b, 384);
            uint8_t* base = sm + b * STB;
            if (!(abl & 1)) {
            const int st = (it * 128) / HF_D;
            const float rv = st == 0 ? r.x : (st == 1 ? r.y : (st == 2 ? r.z : r.w));
            hf_quant32(x, w, qv, rv, base + tok * HF_RS + grp * 32, base + XB + tok * 4 + grp);
            }
            __threadfence_block();
            hf_bar_arrive(1 + b, 384);
            if (it + 2 < NIT && !(abl & 1)) hf_ld32(x, w, hrow + (size_t)(it + 2) * 128, nwq + (size_t)(it + 2) * 128, qv);
        };
#pragma unroll 1
        for (int it = 0; it < NIT; it += 2) { prod(it, X0, W0); prod(it + 1, X1, W1); }
    } else {
        // ---------------- consumers ----------------
        const int T0 = warp * 2;
        const uint4* wp0 = Wf + (size_t)T0 * KS * 32 + lane; const uint4* wp1 = wp0 + (size_t)KS * 32;
        const uint32_t* sp0 = Sf + (size_t)T0 * NIT * 32 + lane; const uint32_t* sp1 = sp0 + (size_t)NIT * 32;
        uint4 A[3][2][4]; uint32_t S[3][2];
        const int abl = hcf_abl;
        auto ldw = [&](int it, int set) {
            if (abl & 4) return;
#pragma unroll
            for (int qq = 0; qq < 4; qq++) { A[set][0][qq] = hf_ldg16(wp0 + (it * 4 + qq) * 32); A[set][1][qq] = hf_ldg16(wp1 + (it * 4 + qq) * 32); }
            S[set][0] = hf_ldg4(sp0 + it * 32); S[set][1] = hf_ldg4(sp1 + it * 32);
        };
        ldw(0, 0); ldw(1, 1);
        PDL_LAUNCH;
        float acc[2][CT][4];
#pragma unroll
        for (int w = 0; w < 2; w++)
#pragma unroll
            for (int c = 0; c < CT; c++) { acc[w][c][0] = acc[w][c][1] = acc[w][c][2] = acc[w][c][3] = 0.f; }
        auto cons = [&](int it, int set) {
            if (it + 2 < NIT) ldw(it + 2, (set + 2) % 3);
            const int b = it % NB;
            hf_bar_sync(1 + b, 384);
            const uint8_t* base = sm + b * STB;
            const uint8_t* xr = base + g * HF_RS + 4 * t;
            uint32_t sfb[CT];
#pragma unroll
            for (int c = 0; c < CT; c++) sfb[c] = (t == 0) ? hf_lds(base + XB + (c * 8 + g) * 4) : 0u;
            if (!(abl & 2))
#pragma unroll
            for (int qq = 0; qq < 4; qq++) {
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    const uint32_t b0 = hf_lds(xr + c * 8 * HF_RS + qq * 32), b1 = hf_lds(xr + c * 8 * HF_RS + qq * 32 + 16);
#pragma unroll
                    for (int w = 0; w < 2; w++) {
                        if (qq == 0) hf_mma<0>(acc[w][c], A[set][w][qq], b0, b1, S[set][w], sfb[c]);
                        else if (qq == 1) hf_mma<1>(acc[w][c], A[set][w][qq], b0, b1, S[set][w], sfb[c]);
                        else if (qq == 2) hf_mma<2>(acc[w][c], A[set][w][qq], b0, b1, S[set][w], sfb[c]);
                        else hf_mma<3>(acc[w][c], A[set][w][qq], b0, b1, S[set][w], sfb[c]);
                    }
                }
            }
            if (it + NB < NIT) hf_bar_arrive(5 + b, 384);
        };
#pragma unroll 1
        for (int it = 0; it < NIT - 1; it += 3) { cons(it, 0); cons(it + 1, 1); cons(it + 2, 2); }
        cons(NIT - 1, 0);   // NIT = 64 = 3 * 21 + 1
        // stash accumulators in registers until every warp is done with the ring
        __syncthreads();
        float* sY = reinterpret_cast<float*>(sm);
#pragma unroll
        for (int w = 0; w < 2; w++)
#pragma unroll
            for (int c = 0; c < CT; c++)
#pragma unroll
                for (int h = 0; h < 2; h++)
#pragma unroll
                    for (int j = 0; j < 2; j++) sY[(c * 8 + 2 * t + j) * TN + (warp * 2 + w) * 16 + g + 8 * h] = acc[w][c][2 * h + j];
    }
    if (warp >= 8) __syncthreads();
    __syncthreads();
    float* sY = reinterpret_cast<float*>(sm);
    if (dn) {
        for (int i = tid; i < 32 * TN; i += 384) {
            const int tk = i / TN, n = i % TN, m = m0 + tk;
            if (m < M) dn[(size_t)m * ldd + n] = sY[i];
        }
    }
    if (warp >= 8) return;
#pragma unroll 1
    for (int tk = warp * 4; tk < warp * 4 + 4; tk++) {
        const int m = m0 + tk;
        if (m >= M) break;
#pragma unroll
        for (int gi = 0; gi < TN / 32; gi++) {
            const int i = gi * 32 + lane;
            const float v = hf_bfr(hf_bfr(sY[tk * TN + i]) / 4.0f);
            const float a = hf_bfr(v / (1.0f + __expf(-v)));
            float am = fabsf(a);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            uint32_t sc = 127u;
            float inv = 0.f;
            if (am > 0.f) {
                uint32_t u = (__float_as_uint(am * (1.0f / 448.0f)) + 0x007fffffu) >> 23;
                u = u < 1u ? 1u : (u > 254u ? 254u : u);
                inv = __uint_as_float((254u - u) << 23);
                sc = u;
            }
            __nv_fp8_e4m3 qq(a * inv);
            aq[(size_t)m * HF_R + i] = qq.__x;
            if (lane == 0) as[(size_t)m * 8 + (i >> 5)] = (uint8_t)sc;
        }
    }
}
#define HCFDN(NAME, NW, WT) extern "C" __global__ void __launch_bounds__(32 * NW) NAME(const uint4* Wf, const uint32_t* Sf, const bf16* H, \
        const float* rinv, const bf16* nw, int M, float* dn, int ldd, uint8_t* aq, uint8_t* as) { \
    extern __shared__ __align__(16) uint8_t hsm[]; hcf_down_impl<NW, WT>(Wf, Sf, H, rinv, nw, M, dn, ldd, aq, as, hsm); }
HCFDN(hcf_down_w2, 8, 2)
HCFDN(hcf_down_w1, 8, 1)
HCFDN(hcf_down_t16, 16, 1)

// ---------------------------------------------------------------------------------------------------------------
// HC up + gate + mix (= tc_mxf8_upmix_x3): u[m][n] = sum_k aq[m][k] Wup[n][k] (K = 256, rows n = 4 d + s),
// mixed[m][d] = bf16((sum_s bfr(bfr(sigmoid(bfr(u))) * bfr(h[m][s][d] * rinv[m][s] * (1 + nw[s][d])))) / 4)
// CTA: 32 tokens x 8192/NSPL rows; warp: (1024/NSPL)/16 fragments of 16 rows, one at a time, next one prefetched.
// grid (ceil(M/32), NSPL) x 256
// ---------------------------------------------------------------------------------------------------------------
struct HfUpPre { uint4 a[8]; uint32_t s[2]; uint2 h[4][2]; uint2 nwv; };
template <int NSPL>
__device__ __forceinline__ void hcf_up_impl(const uint4* __restrict__ Wf, const uint32_t* __restrict__ Sf,
        const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M, const bf16* __restrict__ H,
        const float* __restrict__ rinv, const bf16* __restrict__ nw, bf16* __restrict__ mixed, uint8_t* sm) {
    constexpr int K = HF_R, KS = K / 32, NT_W = (1024 / NSPL) / 16, CT = 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int s_ = g & 3, qd = g >> 2;
    const int m0 = blockIdx.x * 32;
    const int T0 = blockIdx.y * (8 * NT_W) + warp * NT_W;
    uint8_t* X = sm;                                                     // [32][HF_US]
    uint32_t* XSw = reinterpret_cast<uint32_t*>(sm + 32 * HF_US);        // [32][2] scale words
    float* rsm = reinterpret_cast<float*>(sm + 32 * HF_US + 256);        // [32][4]
    const int tokA[4] = {2 * t, 8 + 2 * t, 16 + 2 * t, 24 + 2 * t};      // token of (c, j=0); j=1 is +1
    auto loadw = [&](HfUpPre& p, int T) {
        const uint4* wp = Wf + (size_t)T * KS * 32 + lane;
#pragma unroll
        for (int j = 0; j < 8; j++) p.a[j] = hf_ldg16(wp + j * 32);
        const uint32_t* spp = Sf + (size_t)T * 2 * 32 + lane;
        p.s[0] = hf_ldg4(spp); p.s[1] = hf_ldg4(spp + 32);
    };
    auto loadh = [&](HfUpPre& p, int T) {
        const int d0 = 4 * T;
#pragma unroll
        for (int c = 0; c < 4; c++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int m = m0 + tokA[c] + j;
                p.h[c][j] = (m < M) ? *reinterpret_cast<const uint2*>(H + (size_t)m * HF_SD + s_ * HF_D + d0) : make_uint2(0u, 0u);
            }
        p.nwv = *reinterpret_cast<const uint2*>(nw + s_ * HF_D + d0);
    };
    HfUpPre P[2];
    loadw(P[0], T0);
    PDL_LAUNCH;
    PDL_WAIT;
    // activations: 32 tok x 256 B -> 512 x 16 B
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int id = tid + i * 256, tk = id >> 4, ch = id & 15, m = m0 + tk;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (m < M) v = *reinterpret_cast<const uint4*>(xq + (size_t)m * K + ch * 16);
        *reinterpret_cast<uint4*>(X + tk * HF_US + ch * 16) = v;
    }
    if (tid < 64) {
        const int tk = tid >> 1, wd = tid & 1, m = m0 + tk;
        XSw[tid] = (m < M) ? *reinterpret_cast<const uint32_t*>(xs + (size_t)m * 8 + wd * 4) : 0x7f7f7f7fu;
    } else if (tid < 96) {
        const int tk = tid - 64, m = m0 + tk;
        float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m < M) r = *reinterpret_cast<const float4*>(rinv + (size_t)m * 4);
        *reinterpret_cast<float4*>(rsm + tk * 4) = r;
    }
    loadh(P[0], T0);
    __syncthreads();
    const uint8_t* xr = X + g * HF_US + 4 * t;
    uint32_t sfb[2][CT];
#pragma unroll
    for (int c = 0; c < CT; c++) {
        sfb[0][c] = (t == 0) ? XSw[(c * 8 + g) * 2 + 0] : 0u;
        sfb[1][c] = (t == 0) ? XSw[(c * 8 + g) * 2 + 1] : 0u;
    }
    float rv[4][2];
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
        for (int j = 0; j < 2; j++) rv[c][j] = rsm[(tokA[c] + j) * 4 + s_];
    auto tile = [&](int i, HfUpPre& cur, HfUpPre& nxt) {
        const int T = T0 + i;
        if (i + 1 < NT_W) { loadw(nxt, T + 1); loadh(nxt, T + 1); }
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
#pragma unroll
        for (int j = 0; j < KS; j++) {
#pragma unroll
            for (int c = 0; c < CT; c++) {
                const uint32_t b0 = hf_lds(xr + c * 8 * HF_US + j * 32), b1 = hf_lds(xr + c * 8 * HF_US + j * 32 + 16);
                const uint32_t sa = cur.s[j >> 2], sb = sfb[j >> 2][c];
                if ((j & 3) == 0) hf_mma<0>(acc[c], cur.a[j], b0, b1, sa, sb);
                else if ((j & 3) == 1) hf_mma<1>(acc[c], cur.a[j], b0, b1, sa, sb);
                else if ((j & 3) == 2) hf_mma<2>(acc[c], cur.a[j], b0, b1, sa, sb);
                else hf_mma<3>(acc[c], cur.a[j], b0, b1, sa, sb);
            }
        }
        // epilogue (= tc_mxf8_upmix_x3): row n = 16 T + g + 8 h -> s = g & 3, d = 4 T + (g >> 2) + 2 h
        float nwf[4];
        hf_bf2f(cur.nwv.x, nwf[0], nwf[1]); hf_bf2f(cur.nwv.y, nwf[2], nwf[3]);
#pragma unroll
        for (int c = 0; c < CT; c++) {
            float hv[4][2];   // [d within 4][j]
#pragma unroll
            for (int j = 0; j < 2; j++) {
                hf_bf2f(cur.h[c][j].x, hv[0][j], hv[1][j]); hf_bf2f(cur.h[c][j].y, hv[2][j], hv[3][j]);
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int dl = qd + 2 * h;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int lm = tokA[c] + j, m = m0 + lm;
                    float term = 0.f;
                    if (m < M) {
                        const float u = __bfloat162float(__float2bfloat16_rn(acc[c][2 * h + j]));
                        const float sg = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + __expf(-u))));
                        const float hf = hv[dl][j];
                        const float nf = __bfloat162float(__float2bfloat16_rn(hf * rv[c][j] * (1.0f + nwf[dl])));
                        term = __bfloat162float(__float2bfloat16_rn(sg * nf));
                    }
                    const int base = (lane & ~12);
                    const float t0 = __shfl_sync(0xffffffffu, term, base), t1 = __shfl_sync(0xffffffffu, term, base + 4);
                    const float t2 = __shfl_sync(0xffffffffu, term, base + 8), t3 = __shfl_sync(0xffffffffu, term, base + 12);
                    if (s_ == 0 && m < M) {
                        float a = 0.f; a += t0; a += t1; a += t2; a += t3;
                        mixed[(size_t)m * HF_D + 4 * T + dl] = __float2bfloat16_rn(a / 4.0f);
                    }
                }
            }
        }
    };
#pragma unroll 1
    for (int i = 0; i < NT_W; i += 2) {
        tile(i, P[0], P[1]);
        if (i + 1 < NT_W) tile(i + 1, P[1], P[0]);
    }
}
extern "C" __global__ void __launch_bounds__(256) hcf_up_s4(const uint4* Wf, const uint32_t* Sf, const uint8_t* xq, const uint8_t* xs, int M,
        const bf16* H, const float* rinv, const bf16* nw, bf16* mixed) {
    extern __shared__ __align__(16) uint8_t hsm[];
    hcf_up_impl<4>(Wf, Sf, xq, xs, M, H, rinv, nw, mixed, hsm);
}
extern "C" __global__ void __launch_bounds__(256) hcf_up_s2(const uint4* Wf, const uint32_t* Sf, const uint8_t* xq, const uint8_t* xs, int M,
        const bf16* H, const float* rinv, const bf16* nw, bf16* mixed) {
    extern __shared__ __align__(16) uint8_t hsm[];
    hcf_up_impl<2>(Wf, Sf, xq, xs, M, H, rinv, nw, mixed, hsm);
}
extern "C" __global__ void __launch_bounds__(256) hcf_up_s8(const uint4* Wf, const uint32_t* Sf, const uint8_t* xq, const uint8_t* xs, int M,
        const bf16* H, const float* rinv, const bf16* nw, bf16* mixed) {
    extern __shared__ __align__(16) uint8_t hsm[];
    hcf_up_impl<8>(Wf, Sf, xq, xs, M, H, rinv, nw, mixed, hsm);
}

// ---------------------------------------------------------------------------------------------------------------
// FERRITE_HCF bit 4: the fused-epilogue half of gx_dense_mix_wb_f3 as its own kernel, run per HC strip after a plain
// dense GEMM wrote branch = bf16(acc * ws2) (the same value gx_bfr(y4) the fused epilogue rounds to). Identical per
// (row, 128-column tile) warp arithmetic and the same deterministic partial-sum slots ss_ia[m][tile][20] (gx_hc_fin_rinv
// adds them in tile order), so h, rinv and next_inj are bit-identical; h of the strip is then L2-resident for down/up.
// grid ((M + 7) / 8, 16) x 256: warp = one row, blockIdx.y = column tile.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void hf_unp4(uint2 v, float* f) {
    f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
    f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
}
__device__ __forceinline__ uint2 hf_pck4(const float* f) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}
extern "C" __global__ void __launch_bounds__(256) hcf_mixwb_epi(const bf16* __restrict__ branch, int M, bf16* __restrict__ H,
        const float* __restrict__ prev_inj, const bf16* __restrict__ nw, const bf16* __restrict__ inj_w, float* __restrict__ ss_ia) {
    PDL_ENTRY
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m = blockIdx.x * 8 + warp, byn = blockIdx.y, nb0 = byn * 128, d4 = nb0 + lane * 4;
    if (m >= M) return;
    float yb[4];
    hf_unp4(*reinterpret_cast<const uint2*>(branch + (size_t)m * HF_D + d4), yb);   // = gx_bfr(y4.*)
#pragma unroll
    for (int s = 0; s < 4; s++) {
        const size_t so = (size_t)s * HF_D + d4;
        float nwf[4], nw_iw[4][4];
        hf_unp4(*reinterpret_cast<const uint2*>(nw + so), nwf);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float iwf[4];
            hf_unp4(*reinterpret_cast<const uint2*>(inj_w + (size_t)k * 8192 + so), iwf);
#pragma unroll
            for (int j = 0; j < 4; j++) nw_iw[k][j] = (1.0f + nwf[j]) * iwf[j];
        }
        const float inj_s = prev_inj[(size_t)m * 4 + s];
        const size_t h_off = (size_t)m * 8192 + so;
        float hv[4];
        hf_unp4(*reinterpret_cast<const uint2*>(H + h_off), hv);
        hv[0] = hf_bfr(hv[0] + hf_bfr(yb[0] * inj_s));
        hv[1] = hf_bfr(hv[1] + hf_bfr(yb[1] * inj_s));
        hv[2] = hf_bfr(hv[2] + hf_bfr(yb[2] * inj_s));
        hv[3] = hf_bfr(hv[3] + hf_bfr(yb[3] * inj_s));
        *reinterpret_cast<uint2*>(H + h_off) = hf_pck4(hv);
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
            float* dst = ss_ia + ((size_t)m * 16 + byn) * 20;
            dst[s] = ssq; dst[4 + s * 4 + 0] = ia0; dst[4 + s * 4 + 1] = ia1; dst[4 + s * 4 + 2] = ia2; dst[4 + s * 4 + 3] = ia3;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// FERRITE_HCF bit 16: gdn_post_b + gx_pack_mx8 in one kernel. The gated-norm output (same arithmetic as gdn_post_b) is
// quantised straight to the MXFP8 operand the mix_out GEMM reads (a 32-element group = 8 lanes of one warp; amax, scale
// and conversions as gx_pack_mx8), so the bf16 gout [M][4096] is neither written nor re-read. gout (optional) still gets
// the bf16 values when non-null. grid (8, M) x 128.
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) hcf_gpost_pack(const bf16* __restrict__ ybuf, const bf16* __restrict__ z, const bf16* __restrict__ normw,
        bf16* __restrict__ gout, uint8_t* __restrict__ xq, uint8_t* __restrict__ xs) { PDL_ENTRY
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hv = blockIdx.x * 4 + warp, r = blockIdx.y;
    const size_t off = (size_t)r * 4096 + hv * 128 + lane * 4;
    const uint2 yr = *reinterpret_cast<const uint2*>(ybuf + off);
    const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x));
    const float2 y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
    const uint2 zr = *reinterpret_cast<const uint2*>(z + off);
    const float2 z0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zr.x));
    const float2 z1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zr.y));
    float yss = y0.x * y0.x + y0.y * y0.y + y1.x * y1.x + y1.y * y1.y;
    for (int o = 16; o > 0; o >>= 1) yss += __shfl_xor_sync(0xffffffffu, yss, o);
    const float rinv = rsqrtf(yss / 128.0f + 1e-6f);
    const uint2 nwr = *reinterpret_cast<const uint2*>(normw + lane * 4);
    const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwr.x));
    const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwr.y));
    const __nv_bfloat162 o01 = __floats2bfloat162_rn(
        hf_bfr(hf_bfr(y0.x * rinv) * nw0.x) / (1.0f + __expf(-z0.x)),
        hf_bfr(hf_bfr(y0.y * rinv) * nw0.y) / (1.0f + __expf(-z0.y)));
    const __nv_bfloat162 o23 = __floats2bfloat162_rn(
        hf_bfr(hf_bfr(y1.x * rinv) * nw1.x) / (1.0f + __expf(-z1.x)),
        hf_bfr(hf_bfr(y1.y * rinv) * nw1.y) / (1.0f + __expf(-z1.y)));
    uint2 ov; ov.x = *reinterpret_cast<const uint32_t*>(&o01); ov.y = *reinterpret_cast<const uint32_t*>(&o23);
    if (gout) *reinterpret_cast<uint2*>(gout + off) = ov;
    float v[4];
    hf_bf2f(ov.x, v[0], v[1]); hf_bf2f(ov.y, v[2], v[3]);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    float inv;
    const uint32_t sc = hf_ue8m0_from_amax(am, inv);
    *reinterpret_cast<uint32_t*>(xq + off) = hf_cvt_f32x4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    if ((lane & 7) == 0) xs[off >> 5] = (uint8_t)sc;
}

// ---------------------------------------------------------------------------------------------------------------
// FERRITE_HCF_UW (with HCF bit 2): weight-stationary HC up + gate + mix. Each warp keeps the 16 rows x K = 256 of one
// fragment of a 128-row weight block in registers (32 regs, fragment-permuted layout); the CTA walks a contiguous run of
// (weight block, 32-token tile) items, the next item's Xq/Xs + h slab + rinv cp.async-prefetched into a second buffer.
// smem ~37 KiB -> 2 CTAs/SM, so one CTA's epilogue overlaps the other's mma. Same mma chain and epilogue arithmetic as
// tc_mxf8_upmix_x3 -> bit-identical. grid (n_cta) x 256.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void hf_cp16(void* sdst, const void* gsrc, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(gsrc), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void hf_cp8(void* sdst, const void* gsrc, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(d), "l"(gsrc), "r"(valid ? 8 : 0) : "memory");
}
__device__ __forceinline__ void hf_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N_> __device__ __forceinline__ void hf_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N_) : "memory"); }
constexpr int HU_XB = 32 * HF_US, HU_SB = 32 * 8, HU_HB = 32 * 4 * 32 * 2, HU_RB = 32 * 16;
constexpr int HU_BUF = HU_XB + HU_SB + HU_HB + HU_RB;                    // 17664
constexpr int HU_SMEM = 2 * HU_BUF + 32 * 32 * 2 + 4 * 32 * 2;          // + osm [32][32] + nw [4][32]; terms reuse the X tile
extern "C" __global__ void __launch_bounds__(256, 2) hcf_up_wst(const uint4* __restrict__ Wf, const uint32_t* __restrict__ Sf,
        const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M, const bf16* __restrict__ H,
        const float* __restrict__ rinv, const bf16* __restrict__ nw, bf16* __restrict__ mixed) {
    extern __shared__ __align__(16) uint8_t sm[];
    constexpr int CT = 4, NBLK = HF_SD / 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int s_ = g & 3, qd = g >> 2;
    bf16* osm = reinterpret_cast<bf16*>(sm + 2 * HU_BUF);
    bf16* wsm = osm + 32 * 32;
    const int ntt = (M + 31) / 32, items = NBLK * ntt;
    const int abl = hcf_abl;
    const int i0 = (int)(((long long)blockIdx.x * items) / gridDim.x), i1 = (int)(((long long)(blockIdx.x + 1) * items) / gridDim.x);
    if (i0 >= i1) { PDL_LAUNCH; PDL_WAIT; return; }
    uint4 A[8]; uint32_t SA[2];
    int cur_blk = -1;
    auto load_w = [&](int blk) {
        const int T = blk * 8 + warp;
        const uint4* wp = Wf + (size_t)T * 8 * 32 + lane;
#pragma unroll
        for (int j = 0; j < 8; j++) A[j] = hf_ldg16(wp + j * 32);
        const uint32_t* spp = Sf + (size_t)T * 2 * 32 + lane;
        SA[0] = hf_ldg4(spp); SA[1] = hf_ldg4(spp + 32);
    };
    auto load_item = [&](int it, int b) {
        const int blk = it / ntt, tt = it % ntt, m0 = tt * 32, d0 = blk * 32;
        uint8_t* base = sm + b * HU_BUF;
        if (abl & 4) { hf_commit(); return; }
        uint8_t* X = base; uint8_t* XS = base + HU_XB; bf16* hs = reinterpret_cast<bf16*>(base + HU_XB + HU_SB);
        float* rs = reinterpret_cast<float*>(base + HU_XB + HU_SB + HU_HB);
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int id = tid + i * 256, tk = id >> 4, ch = id & 15, m = m0 + tk;
            hf_cp16(X + tk * HF_US + ch * 16, xq + (size_t)(m < M ? m : 0) * HF_R + ch * 16, m < M);
        }
        if (tid < 32) { const int m = m0 + tid; hf_cp8(XS + tid * 8, xs + (size_t)(m < M ? m : 0) * 8, m < M); }
        // h slab [32 tok][4 s][32 d]: 32 * 4 * 4 pieces of 16 B = 512, 2 per thread
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int id = tid + i * 256, tk = id >> 4, s = (id >> 2) & 3, pc = id & 3, m = m0 + tk;
            hf_cp16(hs + (tk * 4 + s) * 32 + pc * 8, H + (size_t)(m < M ? m : 0) * HF_SD + s * HF_D + d0 + pc * 8, m < M);
        }
        if (tid < 32) { const int m = m0 + tid; hf_cp16(rs + tid * 4, rinv + (size_t)(m < M ? m : 0) * 4, m < M); }
        hf_commit();
    };
    {
        const int blk = i0 / ntt;
        load_w(blk); cur_blk = blk;
    }
    PDL_LAUNCH;
    PDL_WAIT;
    load_item(i0, 0);
#pragma unroll 1
    for (int it = i0, k = 0; it < i1; it++, k++) {
        const int blk = it / ntt, tt = it % ntt, m0 = tt * 32;
        if (blk != cur_blk) { load_w(blk); cur_blk = blk; }
        if (it + 1 < i1) load_item(it + 1, (k + 1) & 1); else hf_commit();
        hf_wait<1>();
        if (tid < 16) { const int s = tid >> 2, pc = tid & 3; *reinterpret_cast<uint4*>(wsm + s * 32 + pc * 8) = *reinterpret_cast<const uint4*>(nw + s * HF_D + blk * 32 + pc * 8); }
        __syncthreads();
        const uint8_t* base = sm + (k & 1) * HU_BUF;
        const uint8_t* X = base; const uint8_t* XS = base + HU_XB;
        const bf16* hs = reinterpret_cast<const bf16*>(base + HU_XB + HU_SB);
        const float* rs = reinterpret_cast<const float*>(base + HU_XB + HU_SB + HU_HB);
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
        uint32_t sfb[2][CT];
#pragma unroll
        for (int c = 0; c < CT; c++) {
            const int lm = c * 8 + g;
            sfb[0][c] = (t == 0) ? ((m0 + lm < M) ? *reinterpret_cast<const uint32_t*>(XS + lm * 8) : 0x7f7f7f7fu) : 0u;
            sfb[1][c] = (t == 0) ? ((m0 + lm < M) ? *reinterpret_cast<const uint32_t*>(XS + lm * 8 + 4) : 0x7f7f7f7fu) : 0u;
        }
        const uint8_t* xr = X + g * HF_US + 4 * t;
        if (!(abl & 1))
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int c = 0; c < CT; c++) {
                const uint32_t b0 = hf_lds(xr + c * 8 * HF_US + j * 32), b1 = hf_lds(xr + c * 8 * HF_US + j * 32 + 16);
                const uint32_t sa = SA[j >> 2], sb = sfb[j >> 2][c];
                if ((j & 3) == 0) hf_mma<0>(acc[c], A[j], b0, b1, sa, sb);
                else if ((j & 3) == 1) hf_mma<1>(acc[c], A[j], b0, b1, sa, sb);
                else if ((j & 3) == 2) hf_mma<2>(acc[c], A[j], b0, b1, sa, sb);
                else hf_mma<3>(acc[c], A[j], b0, b1, sa, sb);
            }
        }
        // epilogue (= tc_mxf8_upmix_x3), row n = 128 blk + 16 warp + g + 8 h -> s = g & 3, d = 32 blk + 4 warp + (g >> 2) + 2 h.
        // The bf16-exact terms go to smem tsm[tok][dl][s]; the stream sum a = ((0 + t0) + t1 + t2) + t3 is then done per
        // (tok, d) by one lane in the same order as the shuffle version (no 4 shuffles per element).
        bf16* tsm = reinterpret_cast<bf16*>(sm + (k & 1) * HU_BUF);   // the X tile of this item, free once every warp's mma is done
        __syncthreads();
        if (!(abl & 2)) {
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int dl = warp * 4 + qd + 2 * h;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int lm = c * 8 + 2 * t + j, m = m0 + lm;
                    float term = 0.f;
                    if (m < M) {
                        const float u = __bfloat162float(__float2bfloat16_rn(acc[c][2 * h + j]));
                        const float sg = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + __expf(-u))));
                        const float hf = __bfloat162float(hs[(lm * 4 + s_) * 32 + dl]);
                        const float nf = __bfloat162float(__float2bfloat16_rn(hf * rs[lm * 4 + s_] * (1.0f + __bfloat162float(wsm[s_ * 32 + dl]))));
                        term = __bfloat162float(__float2bfloat16_rn(sg * nf));
                    }
                    tsm[(lm * 32 + dl) * 4 + s_] = __float2bfloat16_rn(term);
                }
            }
        }
        __syncwarp();
        // this warp's 32 tok x 4 d outputs: 4 per lane
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int o = lane + 32 * i, lm = o >> 2, dl = warp * 4 + (o & 3);
            const uint2 tv = *reinterpret_cast<const uint2*>(tsm + (lm * 32 + dl) * 4);
            float tt4[4]; hf_bf2f(tv.x, tt4[0], tt4[1]); hf_bf2f(tv.y, tt4[2], tt4[3]);
            float a = 0.f; a += tt4[0]; a += tt4[1]; a += tt4[2]; a += tt4[3];
            osm[lm * 32 + dl] = __float2bfloat16_rn(a / 4.0f);
        }
        }
        __syncthreads();
        if (tid < 128) {
            const int tk = tid >> 2, pc = tid & 3, m = m0 + tk;
            if (m < M) *reinterpret_cast<uint4*>(mixed + (size_t)m * HF_D + blk * 32 + pc * 8) = *reinterpret_cast<const uint4*>(osm + tk * 32 + pc * 8);
        }
    }
}

