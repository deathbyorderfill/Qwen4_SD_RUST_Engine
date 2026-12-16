// ferrite-qwen4: "gx" prefill GEMMs (2026-12-12). Original work.
//   * every activation matrix is quantised/packed ONCE per consumer group into the exact mma operand byte layout
//     (gx_pack_mx8 / gx_pack_nv4, same arithmetic as the in-CTA quantisers in tcg.cu -> bit-identical operands);
//   * the GEMM CTAs only stream bytes (cp.async) and issue mma: no conversion work, conflict-free padded smem rows,
//     128-token tiles (each weight tile passes through shared memory 2-4x less often), vector epilogues;
//   * roof probes (gx_roof_*) for the three mma flavours.
// Every operand row is consumed in 32-byte "steps": bf16 m16n8k16 (16 elems), e4m3 m16n8k32 (32), e2m1 m16n8k64 (64).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;

#define GX_D 2048
#define GX_MOE_I 512
#define GX_TOPK 8
#define GX_NSLOTS 9
#define GX_GU_TOT 8192
#define GX_ACT_TOT 4096

// FL 0: bf16 x bf16 m16n8k16; FL 3: MXFP8 x MXFP8 m16n8k32 (block scale 1X, byte SEL); FL 1: NVFP4 x NVFP4 m16n8k64 (4X, thread SEL)
template <int FL, int SEL>
__device__ __forceinline__ void gx_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    if (FL == 0) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else if (FL == 3) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11, 0}, %12, {%11, 0};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "n"(SEL), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, %11}, %12, {0, %11};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "n"(SEL), "r"(sfb));
    }
}
__device__ __forceinline__ uint32_t gx_lds(const void* p) {
    uint32_t r; const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
    return r;
}
__device__ __forceinline__ void gx_cp16(void* sdst, const void* gsrc, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(gsrc), "r"(n) : "memory");
}
__device__ __forceinline__ void gx_cp4(void* sdst, const void* gsrc) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d), "l"(gsrc) : "memory");
}
__device__ __forceinline__ void gx_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N_> __device__ __forceinline__ void gx_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N_) : "memory"); }

// ---------------------------------------------------------------------------------------------------------------
// Roof probes. mode 0: operands in registers. mode 1: one 16-row weight fragment + CT 8-token activation fragments
// re-read from shared memory for every 32-byte step (what an ideal GEMM inner loop does), row stride `stride` bytes.
// grid blocks x (32 * warps); each warp does it * 4 steps * CT mma.
// ---------------------------------------------------------------------------------------------------------------
template <int FL, int CT>
__device__ __forceinline__ void gx_roof_impl(int it, int mode, int stride, float* out, uint8_t* sm) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nwarp = blockDim.x >> 5;
    const uint32_t code = FL == 0 ? 0x3c003c00u : (FL == 3 ? 0x38383838u : 0x22222222u);
    const uint32_t sc1 = FL == 3 ? 0x7f7f7f7fu : 0x38383838u;
    uint8_t* Wsm = sm; uint8_t* Xsm = sm + nwarp * 16 * stride;
    const int words = (nwarp * 16 + 8 * CT) * stride / 4;
    for (int i = tid; i < words; i += blockDim.x) reinterpret_cast<uint32_t*>(sm)[i] = (i & 1) ? code : 0u;
    __syncthreads();
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    const uint32_t sfa = sc1, sfb = sc1;
    if (mode == 0) {
        const uint32_t a0 = code, a1 = code, a2 = 0u, a3 = code, b0 = code, b1 = 0u;
#pragma unroll 1
        for (int i = 0; i < it; i++) {
#pragma unroll
            for (int c = 0; c < CT; c++) gx_mma<FL, 0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb);
#pragma unroll
            for (int c = 0; c < CT; c++) gx_mma<FL, 1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb);
#pragma unroll
            for (int c = 0; c < CT; c++) gx_mma<FL, FL == 3 ? 2 : 0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb);
#pragma unroll
            for (int c = 0; c < CT; c++) gx_mma<FL, FL == 3 ? 3 : 1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
    } else {
        const uint8_t* wa = Wsm + (warp * 16 + g) * stride + 4 * t;
        const uint8_t* wb = wa + 8 * stride;
        const uint8_t* xr = Xsm + g * stride + 4 * t;
#pragma unroll 1
        for (int i = 0; i < it; i++) {
            if (mode == 2) __syncthreads();          // mode 2: one barrier per 4 steps, as a staged GEMM has
#pragma unroll
            for (int st = 0; st < 4; st++) {
                const uint32_t a0 = gx_lds(wa + st * 32), a1 = gx_lds(wb + st * 32), a2 = gx_lds(wa + st * 32 + 16), a3 = gx_lds(wb + st * 32 + 16);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    const uint32_t b0 = gx_lds(xr + c * 8 * stride + st * 32), b1 = gx_lds(xr + c * 8 * stride + st * 32 + 16);
                    if (st == 0) gx_mma<FL, 0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    else if (st == 1) gx_mma<FL, 1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    else if (st == 2) gx_mma<FL, FL == 3 ? 2 : 0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    else gx_mma<FL, FL == 3 ? 3 : 1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }
    }
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < CT; c++) s += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    if (s == 1.2345f) out[0] = s;
}
#define GXROOF(FL, CT) extern "C" __global__ void gx_roof_f##FL##_c##CT(int it, int mode, int stride, float* out) { \
    extern __shared__ __align__(16) uint8_t rsm[]; gx_roof_impl<FL, CT>(it, mode, stride, out, rsm); }
GXROOF(0, 8) GXROOF(0, 16) GXROOF(3, 8) GXROOF(3, 16) GXROOF(1, 8) GXROOF(1, 16)

// ---------------------------------------------------------------------------------------------------------------
// Activation packers (bit-identical to quant32_bf16_to_mxf8 / quant16_bf16_to_nvf4 in tcg.cu)
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t gx_cvt_f32x4_e4m3x4(float f0, float f1, float f2, float f3) {
    unsigned short lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(f1), "f"(f0));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(f3), "f"(f2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t gx_cvt_f32x8_e2m1x8(float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7) {
    uint32_t r;
    asm volatile(
        "{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "  mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(r) : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
    return r;
}
__device__ __forceinline__ void gx_bf2f(uint32_t packed, float& f0, float& f1) {
    f0 = __uint_as_float(packed << 16);
    f1 = __uint_as_float(packed & 0xffff0000u);
}
__device__ __forceinline__ uint32_t gx_ue8m0_from_amax(float am, float& inv) {
    if (am <= 0.f) { inv = 0.f; return 127u; }
    uint32_t u = (__float_as_uint(am * (1.0f / 448.0f)) + 0x007fffffu) >> 23;
    if (u < 1u) u = 1u;
    if (u > 254u) u = 254u;
    inv = __uint_as_float((254u - u) << 23);
    return u;
}
// bf16 [M][K] (row stride ldx elems) -> e4m3 codes [M][K] + ue8m0 scales [M][K/32]. One thread per 32-element group.
extern "C" __global__ void __launch_bounds__(256) gx_pack_mx8(const bf16* __restrict__ X, int ldx, int K, int M, uint8_t* __restrict__ Xq, uint8_t* __restrict__ Xs) { PDL_ENTRY
    const int gpr = K >> 5;
    const size_t gi = (size_t)blockIdx.x * 256 + threadIdx.x;
    const int m = (int)(gi / gpr), grp = (int)(gi % gpr);
    if (m >= M) return;
    const bf16* src = X + (size_t)m * ldx + grp * 32;
    float v[32];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint4 x;
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(src + 8 * i));
        gx_bf2f(x.x, v[8 * i + 0], v[8 * i + 1]);
        gx_bf2f(x.y, v[8 * i + 2], v[8 * i + 3]);
        gx_bf2f(x.z, v[8 * i + 4], v[8 * i + 5]);
        gx_bf2f(x.w, v[8 * i + 6], v[8 * i + 7]);
    }
#pragma unroll
    for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(v[i]));
    float inv;
    const uint32_t sc = gx_ue8m0_from_amax(am, inv);
    uint4 q0, q1;
    q0.x = gx_cvt_f32x4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    q0.y = gx_cvt_f32x4_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    q0.z = gx_cvt_f32x4_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    q0.w = gx_cvt_f32x4_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    q1.x = gx_cvt_f32x4_e4m3x4(v[16] * inv, v[17] * inv, v[18] * inv, v[19] * inv);
    q1.y = gx_cvt_f32x4_e4m3x4(v[20] * inv, v[21] * inv, v[22] * inv, v[23] * inv);
    q1.z = gx_cvt_f32x4_e4m3x4(v[24] * inv, v[25] * inv, v[26] * inv, v[27] * inv);
    q1.w = gx_cvt_f32x4_e4m3x4(v[28] * inv, v[29] * inv, v[30] * inv, v[31] * inv);
    uint8_t* dq = Xq + (size_t)m * K + grp * 32;
    *reinterpret_cast<uint4*>(dq) = q0;
    *reinterpret_cast<uint4*>(dq + 16) = q1;
    Xs[(size_t)m * gpr + grp] = (uint8_t)sc;
}
// bf16 [M][K] -> e2m1 codes [M][K/2] + ue4m3 scales [M][K/16]. One thread per 16-element group.
extern "C" __global__ void __launch_bounds__(256) gx_pack_nv4(const bf16* __restrict__ X, int ldx, int K, int M, uint8_t* __restrict__ Xq, uint8_t* __restrict__ Xs) { PDL_ENTRY
    const int gpr = K >> 4;
    const size_t gi = (size_t)blockIdx.x * 256 + threadIdx.x;
    const int m = (int)(gi / gpr), grp = (int)(gi % gpr);
    if (m >= M) return;
    const bf16* src = X + (size_t)m * ldx + grp * 16;
    float v[16];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        uint4 x;
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(src + 8 * i));
        gx_bf2f(x.x, v[8 * i + 0], v[8 * i + 1]);
        gx_bf2f(x.y, v[8 * i + 2], v[8 * i + 3]);
        gx_bf2f(x.z, v[8 * i + 4], v[8 * i + 5]);
        gx_bf2f(x.w, v[8 * i + 6], v[8 * i + 7]);
    }
#pragma unroll
    for (int i = 0; i < 16; i++) am = fmaxf(am, fabsf(v[i]));
    __nv_fp8_e4m3 sb(fminf(am * (1.0f / 6.0f), 448.0f));
    const float sf = float(sb);
    const float inv = sf > 0.f ? (1.0f / sf) : 0.f;
    uint2 q;
    q.x = gx_cvt_f32x8_e2m1x8(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv, v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    q.y = gx_cvt_f32x8_e2m1x8(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv, v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    *reinterpret_cast<uint2*>(Xq + (size_t)m * (K >> 1) + grp * 8) = q;
    Xs[(size_t)m * gpr + grp] = sb.__x;
}

// ---------------------------------------------------------------------------------------------------------------
// Shared tile engine. A stage holds GX_KB = 128 code bytes of every operand row (4 steps):
//   [TN weight rows x RS][TM activation rows x RS][TN x SRB weight scales][TM x SRB activation scales]
// RS = 144: lanes (g, t) of a warp read row g at byte 4t -> word (36 g + t) -> 32 distinct banks.
// Warp w owns weight rows 16w..16w+15 of the tile and all TM = 8*CT tokens.
// ---------------------------------------------------------------------------------------------------------------
constexpr int GX_KB = 128, GX_RS = 144;
// NWR warp row groups (16*WT rows each) x NWC warp token groups (8*CT tokens each): warp w = (w % NWR, w / NWR).
template <int FL, int NWR, int NWC, int CT, int WT = 1> struct GxGeo {
    static constexpr int TN = 16 * NWR * WT, TM = 8 * CT * NWC, NT = 32 * NWR * NWC;
    static constexpr int SRB = FL == 3 ? 4 : (FL == 1 ? 16 : 0);
    static constexpr int XOFF = TN * GX_RS, WSOFF = XOFF + TM * GX_RS, XSOFF = WSOFF + TN * SRB, STB = XSOFF + TM * SRB;
};
// one stage of mma for this warp: acc[c] += W[16 rows] x X[8 tokens of tile c]; ntile = live 8-token tiles of the whole CTA
struct GxNoHook { __device__ __forceinline__ void operator()(int) const {} };
// hook(st) runs before step st (0..3) (used only by the "interleaved copy issue" experiment, FERRITE_GX_ABL=32)
// Warp tile = WT 16-row fragments x CT 8-token fragments: (4 WT + 2 CT) operand words are read from shared memory per
// WT*CT mma. The probe shows the mma rate is bound by exactly this traffic (1x8: 2.5 words/mma -> 78 % of the register
// peak, 1x16: 2.25 -> 86 %), so 2x8 (1.5 words/mma) is the default for the wide tiles.
template <int FL, int NWR, int NWC, int CT, int WT, bool FULL, class H>
__device__ __forceinline__ void gx_stage_mma_core(const uint8_t* Wr, const uint8_t* Xr, const uint8_t* Ssm, const uint8_t* Xsb, float (*acc)[4], int ntile, H hook) {
    using G = GxGeo<FL, NWR, NWC, CT, WT>;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = warp % NWR, wc = warp / NWR;
    const int r0 = wr * 16 * WT + g;
    const uint8_t* wa = Wr + r0 * GX_RS + 4 * t;
    const uint8_t* xr = Xr + (wc * 8 * CT + g) * GX_RS + 4 * t;
    const uint8_t* Xs = Xsb + wc * 8 * CT * G::SRB;
    constexpr int NP = FL == 1 ? 2 : 1;      // scale groups per stage
#pragma unroll
    for (int p = 0; p < NP; p++) {
        uint32_t sfa[WT], sfb[CT];
#pragma unroll
        for (int w = 0; w < WT; w++) {
            sfa[w] = 0u;
            if (FL == 3) { if (t < 2) sfa[w] = gx_lds(Ssm + (r0 + 16 * w + 8 * t) * 4); }
            else if (FL == 1) sfa[w] = gx_lds(Ssm + (r0 + 16 * w + 8 * (t & 1)) * 16 + 8 * p + 4 * (t >> 1));
        }
#pragma unroll
        for (int c = 0; c < CT; c++) {
            sfb[c] = 0u;
            if (FL == 3) { if (t == 0 && (FULL || c < ntile)) sfb[c] = gx_lds(Xs + (c * 8 + g) * 4); }
            else if (FL == 1) { if (FULL || c < ntile) sfb[c] = gx_lds(Xs + (c * 8 + g) * 16 + 8 * p + 4 * (t >= 1 ? 1 : 0)); }
        }
#pragma unroll
        for (int q = 0; q < 4 / NP; q++) {
            const int st = p * (4 / NP) + q;
            hook(st);
            uint32_t af[WT][4];
#pragma unroll
            for (int w = 0; w < WT; w++) {
                const uint8_t* pa = wa + 16 * w * GX_RS + st * 32;
                af[w][0] = gx_lds(pa); af[w][1] = gx_lds(pa + 8 * GX_RS); af[w][2] = gx_lds(pa + 16); af[w][3] = gx_lds(pa + 8 * GX_RS + 16);
            }
#pragma unroll
            for (int c = 0; c < CT; c++) {
                if (!FULL && c >= ntile) break;
                const uint32_t b0 = gx_lds(xr + c * 8 * GX_RS + st * 32), b1 = gx_lds(xr + c * 8 * GX_RS + st * 32 + 16);
#pragma unroll
                for (int w = 0; w < WT; w++) {
                    float* ac = acc[w * CT + c];
                    if (q == 0) gx_mma<FL, 0>(ac, af[w][0], af[w][1], af[w][2], af[w][3], b0, b1, sfa[w], sfb[c]);
                    else if (q == 1) gx_mma<FL, 1>(ac, af[w][0], af[w][1], af[w][2], af[w][3], b0, b1, sfa[w], sfb[c]);
                    else if (q == 2) gx_mma<FL, 2>(ac, af[w][0], af[w][1], af[w][2], af[w][3], b0, b1, sfa[w], sfb[c]);
                    else gx_mma<FL, 3>(ac, af[w][0], af[w][1], af[w][2], af[w][3], b0, b1, sfa[w], sfb[c]);
                }
            }
        }
    }
}
template <int FL, int NWR, int NWC, int CT, int WT, class H>
__device__ __forceinline__ void gx_stage_mma_h(const uint8_t* Wr, const uint8_t* Xr, const uint8_t* Ssm, const uint8_t* Xsb, float (*acc)[4], int ntile_cta, H hook) {
    const int ntile = ntile_cta - ((int)(threadIdx.x >> 5) / NWR) * CT;
    if (ntile >= CT) gx_stage_mma_core<FL, NWR, NWC, CT, WT, true, H>(Wr, Xr, Ssm, Xsb, acc, ntile, hook);
    else gx_stage_mma_core<FL, NWR, NWC, CT, WT, false, H>(Wr, Xr, Ssm, Xsb, acc, ntile, hook);
}
template <int FL, int NWR, int NWC, int CT, int WT = 1>
__device__ __forceinline__ void gx_stage_mma_p(const uint8_t* Wr, const uint8_t* Xr, const uint8_t* Ssm, const uint8_t* Xsb, float (*acc)[4], int ntile_cta) {
    gx_stage_mma_h<FL, NWR, NWC, CT, WT, GxNoHook>(Wr, Xr, Ssm, Xsb, acc, ntile_cta, GxNoHook());
}
template <int FL, int NWR, int NWC, int CT, int WT = 1>
__device__ __forceinline__ void gx_stage_mma(const uint8_t* base, float (*acc)[4], int ntile_cta) {
    using G = GxGeo<FL, NWR, NWC, CT, WT>;
    gx_stage_mma_p<FL, NWR, NWC, CT, WT>(base, base + G::XOFF, base + G::WSOFF, base + G::XSOFF, acc, ntile_cta);
}
// acc -> sY[token][row] (f32, scaled) in shared memory
template <int NWR, int NWC, int CT, int WT = 1>
__device__ __forceinline__ void gx_acc_to_smem(float* sY, const float (*acc)[4], float sc) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = warp % NWR, wc = warp / NWR;
    constexpr int TN = 16 * NWR * WT;
#pragma unroll
    for (int w = 0; w < WT; w++)
#pragma unroll
        for (int c = 0; c < CT; c++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int j = 0; j < 2; j++) sY[((wc * CT + c) * 8 + 2 * t + j) * TN + (wr * WT + w) * 16 + g + 8 * h] = acc[w * CT + c][2 * h + j] * sc;
}

// abl bit 64: weight prologue issued before griddepcontrol.wait (FERRITE_GX_PDL_LATE)
#define GX_ABL_PDL_LATE 64
// L2 block order: CUDA hands out blocks in linear (x fastest) order. Walk GM = 8 token tiles (1024 tokens) across ALL
// weight tiles before moving on, so the activation slab stays L2-resident even when the whole X does not fit (K = 4096/8192).
// gm_rt (FERRITE_GX_GM, abl bits 8..15) overrides the group height at run time; 0 = the old 8.
__device__ __forceinline__ void gx_swizzle(int& mb, int& nb, int gm_rt = 0) {
    const int MB = gridDim.x, NB = gridDim.y;
    const int bid = (int)blockIdx.x + (int)blockIdx.y * MB;
    const int GM = gm_rt > 0 ? gm_rt : 8;
    const int stride = GM * NB;
    const int grp = bid / stride;
    const int first_m = grp * GM;
    const int gm = min(GM, MB - first_m);
    const int rem = bid - grp * stride;
    mb = first_m + rem % gm;
    nb = rem / gm;
}
// Dense, prepacked operands. W: FL 3 e4m3 [N][K] + ue8m0 [N][K/32]; FL 1 e2m1 [N][K/2] + ue4m3 [N][K/16]; FL 0 bf16 [N][K].
// X the same layout with M rows. Y: f32 [M][ldy] or bf16 [M][-ldy]. grid (ceil(M/TM), sum of N tiles) x 32*NWARP.
struct GxMat { const uint8_t* w; const uint8_t* s; float* y; float ws2; int n, ldy, b0; };
struct GxArgs { GxMat m[4]; int nmat, pad; };
// pf-gdn FERRITE_GDN_ZP: epilogue of the GDN z GEMM = hcf_gpost_pack (gated RMS norm of y with silu(z), MXFP8 pack) on the tile
struct GxZp { const bf16* y; const bf16* nw; uint8_t* xq; uint8_t* xs; };
__device__ __forceinline__ float gx_zbfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
template <int FL, int NWR, int NWC, int CT, int WT, int S, int EP = 0>
__device__ __forceinline__ void gx_dense_impl(const GxArgs& a, const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xs, int K, int M, int abl, uint8_t* sm, GxZp zp = GxZp{}) {
    using G = GxGeo<FL, NWR, NWC, CT, WT>;
    constexpr int TN = G::TN, TM = G::TM, NT = G::NT;
    constexpr int KE = FL == 3 ? 128 : (FL == 1 ? 256 : 64);          // K elements per stage
    int mi = 0, bxm, byn;
    gx_swizzle(bxm, byn, (abl >> 8) & 0xff);
    while (mi + 1 < a.nmat && byn >= a.m[mi + 1].b0) mi++;
    const GxMat& mm = a.m[mi];
    const uint8_t* __restrict__ W = mm.w; const uint8_t* __restrict__ Ws = mm.s;
    const int N = mm.n;
    const int tid = threadIdx.x;
    const int nb0 = (byn - mm.b0) * TN, m0 = bxm * TM;
    const size_t rowb = FL == 3 ? (size_t)K : (FL == 1 ? (size_t)(K >> 1) : (size_t)K * 2);   // code bytes per operand row
    const size_t srow = FL == 3 ? (size_t)(K >> 5) : (size_t)(K >> 4);
    const int nit = K / KE;
    const int ntile = min(CT * NWC, (M - m0 + 7) / 8);
    if constexpr (EP == 1) {
        // the epilogue's y tile (TM rows x 256 B) is independent of the GEMM: pull it into L2 now
        for (int i = tid; i < TM * 2; i += NT) {
            const int r = m0 + (i >> 1);
            if (r < M && (abl & GX_ABL_PDL_LATE) == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(zp.y + (size_t)r * 4096 + (nb0 >> 7) * 128 + (i & 1) * 64));
        }
    }
    float acc[WT * CT][4];
#pragma unroll
    for (int c = 0; c < WT * CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    // part 0/1: weight rows (first / second half of this thread's chunks), 2: activation rows, 3: activations + scales + commit; -1: all
    auto stage = [&](int it, int b, int part) {
        uint8_t* base = sm + b * G::STB;
        const size_t kb = (size_t)it * GX_KB;
        constexpr int WJ = (TN * 8 + NT - 1) / NT, XJ = (TM * 8 + NT - 1) / NT;
#pragma unroll
        for (int j = 0; j < WJ; j++) {
            if (part >= 0 && part != (j < (WJ + 1) / 2 ? 0 : 1)) continue;
            const int i = tid + j * NT;
            if (i < TN * 8) {
                const int r = i >> 3, ch = i & 7, gr = min(nb0 + r, N - 1);
                gx_cp16(base + r * GX_RS + ch * 16, W + (size_t)gr * rowb + kb + ch * 16, true);
            }
        }
#pragma unroll
        for (int j = 0; j < XJ; j++) {
            if (part >= 0 && part != (j < (XJ + 1) / 2 ? 2 : 3)) continue;
            const int i = tid + j * NT;
            if (i < TM * 8) {
                const int tok = i >> 3, ch = i & 7, m = m0 + tok;
                gx_cp16(base + G::XOFF + tok * GX_RS + ch * 16, Xq + (size_t)(m < M ? m : 0) * rowb + kb + ch * 16, m < M);
            }
        }
        if (part >= 0 && part != 3) return;
        if (FL != 0) {
            constexpr int SRB = G::SRB > 0 ? G::SRB : 4;
            for (int i = tid; i < TN; i += NT) {
                const int gr = min(nb0 + i, N - 1);
                const uint8_t* src = Ws + (size_t)gr * srow + (size_t)it * SRB;
                if (SRB == 16) gx_cp16(base + G::WSOFF + i * 16, src, true); else gx_cp4(base + G::WSOFF + i * 4, src);
            }
            for (int i = tid; i < TM; i += NT) {
                const int m = m0 + i;
                const uint8_t* src = Xs + (size_t)(m < M ? m : 0) * srow + (size_t)it * SRB;
                if (SRB == 16) gx_cp16(base + G::XSOFF + i * 16, src, true); else gx_cp4(base + G::XSOFF + i * 4, src);
            }
        }
        gx_commit();
    };
    if (abl & GX_ABL_PDL_LATE) {
        // FERRITE_GX_PDL_LATE: the weight rows of the prologue stages are static, so they are requested before the
        // programmatic-dependent-launch wait; activations and scales (and the group commit) only after it.
#pragma unroll
        for (int i = 0; i < S - 1; i++) if (i < nit) { stage(i, i, 0); stage(i, i, 1); }
        PDL_WAIT;
#pragma unroll
        for (int i = 0; i < S - 1; i++) { if (i < nit) { stage(i, i, 2); stage(i, i, 3); } else gx_commit(); }
    } else {
#pragma unroll
        for (int i = 0; i < S - 1; i++) { if (i < nit) stage(i, i, -1); else gx_commit(); }
    }
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        gx_wait<S - 2>();
        __syncthreads();
        const bool more = it + S - 1 < nit;
        const uint8_t* base = sm + (it % S) * G::STB;
        if (abl & 16) {
            gx_commit();
            gx_stage_mma<FL, NWR, NWC, CT, WT>(sm, acc, ntile);
        } else if (!(abl & 32)) {
            if (more) stage(it + S - 1, (it + S - 1) % S, -1); else gx_commit();
            if (!(abl & 1)) gx_stage_mma<FL, NWR, NWC, CT, WT>(base, acc, ntile);
        } else {         // abl 32: next stage's copies issued in quarters between the mma steps (measured slower than one burst)
            gx_stage_mma_h<FL, NWR, NWC, CT, WT>(base, base + G::XOFF, base + G::WSOFF, base + G::XSOFF, acc, ntile,
                [&](int st) { if (more) stage(it + S - 1, (it + S - 1) % S, st); else if (st == 3) gx_commit(); });
        }
    }
    gx_wait<0>();
    __syncthreads();
    if (abl & 2) return;
    float* sY = reinterpret_cast<float*>(sm);
    gx_acc_to_smem<NWR, NWC, CT, WT>(sY, acc, mm.ws2);
    __syncthreads();
    if constexpr (EP == 1) {
        // TN == 128 == one value head (hv = nb0 / 128); one warp per token row, lane l = columns 4l..4l+3: the lane layout,
        // reduction tree and arithmetic of hcf_gpost_pack; z = the bf16 value the plain epilogue would have stored
        static_assert(TN == 128, "zpost needs 128-column tiles");
        const int warp = tid >> 5, lane = tid & 31, hv = nb0 >> 7;
        for (int lm = warp; lm < TM; lm += NT / 32) {
            const int r = m0 + lm;
            if (r >= M) break;
            const size_t off = (size_t)r * 4096 + hv * 128 + lane * 4;
            const uint2 yr = *reinterpret_cast<const uint2*>(zp.y + off);
            const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x));
            const float2 y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
            const float4 zf = *reinterpret_cast<const float4*>(sY + lm * TN + lane * 4);
            const float2 z0 = make_float2(gx_zbfr(zf.x), gx_zbfr(zf.y));
            const float2 z1 = make_float2(gx_zbfr(zf.z), gx_zbfr(zf.w));
            float yss = y0.x * y0.x + y0.y * y0.y + y1.x * y1.x + y1.y * y1.y;
            for (int o = 16; o > 0; o >>= 1) yss += __shfl_xor_sync(0xffffffffu, yss, o);
            const float rinv = rsqrtf(yss / 128.0f + 1e-6f);
            const uint2 nwr = *reinterpret_cast<const uint2*>(zp.nw + lane * 4);
            const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwr.x));
            const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwr.y));
            const __nv_bfloat162 o01 = __floats2bfloat162_rn(
                gx_zbfr(gx_zbfr(y0.x * rinv) * nw0.x) / (1.0f + __expf(-z0.x)),
                gx_zbfr(gx_zbfr(y0.y * rinv) * nw0.y) / (1.0f + __expf(-z0.y)));
            const __nv_bfloat162 o23 = __floats2bfloat162_rn(
                gx_zbfr(gx_zbfr(y1.x * rinv) * nw1.x) / (1.0f + __expf(-z1.x)),
                gx_zbfr(gx_zbfr(y1.y * rinv) * nw1.y) / (1.0f + __expf(-z1.y)));
            uint2 ov; ov.x = *reinterpret_cast<const uint32_t*>(&o01); ov.y = *reinterpret_cast<const uint32_t*>(&o23);
            float v[4];
            gx_bf2f(ov.x, v[0], v[1]); gx_bf2f(ov.y, v[2], v[3]);
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            float inv;
            const uint32_t sc = gx_ue8m0_from_amax(am, inv);
            *reinterpret_cast<uint32_t*>(zp.xq + off) = gx_cvt_f32x4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
            if ((lane & 7) == 0) zp.xs[off >> 5] = (uint8_t)sc;
        }
        return;
    }
    const int ldy = mm.ldy;
    const bool full = nb0 + TN <= N;
    if (ldy < 0) {
        bf16* Y = reinterpret_cast<bf16*>(mm.y);
        const int ld = -ldy;
        if (full && (ld & 3) == 0) {
            for (int i = tid; i < TM * (TN / 4); i += NT) {
                const int lm = i / (TN / 4), c4 = i % (TN / 4), m = m0 + lm;
                if (m < M) {
                    const float4 fv = *reinterpret_cast<const float4*>(sY + lm * TN + c4 * 4);
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(fv.x, fv.y);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(fv.z, fv.w);
                    *reinterpret_cast<uint2*>(Y + (size_t)m * ld + nb0 + c4 * 4) = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
                }
            }
        } else {
            for (int i = tid; i < TM * TN; i += NT) {
                const int lm = i / TN, ln = i % TN, m = m0 + lm, n = nb0 + ln;
                if (m < M && n < N) Y[(size_t)m * ld + n] = __float2bfloat16_rn(sY[lm * TN + ln]);
            }
        }
    } else {
        float* Y = mm.y;
        if (full && (ldy & 3) == 0) {
            for (int i = tid; i < TM * (TN / 4); i += NT) {
                const int lm = i / (TN / 4), c4 = i % (TN / 4), m = m0 + lm;
                if (m < M) *reinterpret_cast<float4*>(Y + (size_t)m * ldy + nb0 + c4 * 4) = *reinterpret_cast<const float4*>(sY + lm * TN + c4 * 4);
            }
        } else {
            for (int i = tid; i < TM * TN; i += NT) {
                const int lm = i / TN, ln = i % TN, m = m0 + lm, n = nb0 + ln;
                if (m < M && n < N) Y[(size_t)m * ldy + n] = sY[lm * TN + ln];
            }
        }
    }
}
#define GXD(FL, NWR, NWC, CT, WT, S) extern "C" __global__ void __launch_bounds__(32 * NWR * NWC) gx_dense_f##FL##_r##NWR##_t##NWC##_c##CT##_w##WT##_s##S( \
        const GxArgs a, const uint8_t* Xq, const uint8_t* Xs, int K, int M, int abl) { PDL_LAUNCH; if (!(abl & GX_ABL_PDL_LATE)) PDL_WAIT; \
        extern __shared__ __align__(16) uint8_t gsm[]; gx_dense_impl<FL, NWR, NWC, CT, WT, S>(a, Xq, Xs, K, M, abl, gsm); }
// (warp row groups, warp token groups, token fragments/warp, row fragments/warp):
// 8x2x8x1 = 128 rows x 128 tokens / 512 threads; 4x2x8x2 = 128x128 / 256 (default); 8x1x8x1 = 128x64 / 256; 8x1x8x2 = 256x64 / 256
GXD(3, 8, 2, 8, 1, 2) GXD(3, 4, 2, 8, 2, 2) GXD(3, 8, 1, 8, 1, 2) GXD(3, 8, 1, 8, 2, 2)
// pf-gdn FERRITE_GDN_ZP: the default MXFP8 tile config with the gated-norm + MXFP8-pack epilogue (one matrix: GDN z)
extern "C" __global__ void __launch_bounds__(256) gx_dense_zpost_f3_r4_t2_c8_w2_s2(const GxArgs a, const uint8_t* Xq, const uint8_t* Xs, int K, int M, int abl,
        const bf16* ybuf, const bf16* normw, uint8_t* xq, uint8_t* xs) {
    PDL_LAUNCH; if (!(abl & GX_ABL_PDL_LATE)) PDL_WAIT;
    extern __shared__ __align__(16) uint8_t gsm[];
    gx_dense_impl<3, 4, 2, 8, 2, 2, 1>(a, Xq, Xs, K, M, abl, gsm, GxZp{ybuf, normw, xq, xs});
}
GXD(1, 8, 2, 8, 1, 2) GXD(1, 4, 2, 8, 2, 2)

// ---- MXFP8 dense with the activation quantised inside the CTA (for N <= one tile: X is read exactly once, so packing
// it first would only add traffic). X bf16 [M][ldx]; the bf16 lines of stage it+PD are prefetched into L2 so the
// synchronous quantiser loads of a DRAM-resident X do not stall the CTA. Same arithmetic as gx_pack_mx8.
__device__ __forceinline__ void gx_quant32(const bf16* __restrict__ src, bool valid, uint8_t* dst_q, uint8_t* dst_s) {
    if (!valid) {
        const uint4 z = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dst_q) = z;
        *reinterpret_cast<uint4*>(dst_q + 16) = z;
        *dst_s = 127u;
        return;
    }
    float v[32];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint4 x;
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(src + 8 * i));
        gx_bf2f(x.x, v[8 * i + 0], v[8 * i + 1]);
        gx_bf2f(x.y, v[8 * i + 2], v[8 * i + 3]);
        gx_bf2f(x.z, v[8 * i + 4], v[8 * i + 5]);
        gx_bf2f(x.w, v[8 * i + 6], v[8 * i + 7]);
    }
#pragma unroll
    for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(v[i]));
    float inv;
    const uint32_t sc = gx_ue8m0_from_amax(am, inv);
    uint4 q0, q1;
    q0.x = gx_cvt_f32x4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    q0.y = gx_cvt_f32x4_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    q0.z = gx_cvt_f32x4_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    q0.w = gx_cvt_f32x4_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    q1.x = gx_cvt_f32x4_e4m3x4(v[16] * inv, v[17] * inv, v[18] * inv, v[19] * inv);
    q1.y = gx_cvt_f32x4_e4m3x4(v[20] * inv, v[21] * inv, v[22] * inv, v[23] * inv);
    q1.z = gx_cvt_f32x4_e4m3x4(v[24] * inv, v[25] * inv, v[26] * inv, v[27] * inv);
    q1.w = gx_cvt_f32x4_e4m3x4(v[28] * inv, v[29] * inv, v[30] * inv, v[31] * inv);
    *reinterpret_cast<uint4*>(dst_q) = q0;
    *reinterpret_cast<uint4*>(dst_q + 16) = q1;
    *dst_s = (uint8_t)sc;
}
// shared epilogue: sY [TM][TN] f32 -> Y (f32 [M][ldy] or bf16 [M][-ldy])
template <int TN, int TM, int NT>
__device__ __forceinline__ void gx_store_y(const float* sY, float* Yp, int ldy, int nb0, int m0, int N, int M) {
    const int tid = threadIdx.x;
    const bool full = nb0 + TN <= N;
    if (ldy < 0) {
        bf16* Y = reinterpret_cast<bf16*>(Yp);
        const int ld = -ldy;
        if (full && (ld & 3) == 0) {
            for (int i = tid; i < TM * (TN / 4); i += NT) {
                const int lm = i / (TN / 4), c4 = i % (TN / 4), m = m0 + lm;
                if (m < M) {
                    const float4 fv = *reinterpret_cast<const float4*>(sY + lm * TN + c4 * 4);
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(fv.x, fv.y);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(fv.z, fv.w);
                    *reinterpret_cast<uint2*>(Y + (size_t)m * ld + nb0 + c4 * 4) = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
                }
            }
        } else {
            for (int i = tid; i < TM * TN; i += NT) {
                const int lm = i / TN, ln = i % TN, m = m0 + lm, n = nb0 + ln;
                if (m < M && n < N) Y[(size_t)m * ld + n] = __float2bfloat16_rn(sY[lm * TN + ln]);
            }
        }
    } else {
        float* Y = Yp;
        if (full && (ldy & 3) == 0) {
            for (int i = tid; i < TM * (TN / 4); i += NT) {
                const int lm = i / (TN / 4), c4 = i % (TN / 4), m = m0 + lm;
                if (m < M) *reinterpret_cast<float4*>(Y + (size_t)m * ldy + nb0 + c4 * 4) = *reinterpret_cast<const float4*>(sY + lm * TN + c4 * 4);
            }
        } else {
            for (int i = tid; i < TM * TN; i += NT) {
                const int lm = i / TN, ln = i % TN, m = m0 + lm, n = nb0 + ln;
                if (m < M && n < N) Y[(size_t)m * ldy + n] = sY[lm * TN + ln];
            }
        }
    }
}
template <int NWR, int NWC, int CT, int S, int PD>
__device__ __forceinline__ void gx_dense_xq_impl(const GxArgs& a, const bf16* __restrict__ X, int ldx, int K, int M, int abl, uint8_t* sm) {
    using G = GxGeo<3, NWR, NWC, CT>;
    constexpr int TN = G::TN, TM = G::TM, NT = G::NT;
    int mi = 0, bxm, byn;
    gx_swizzle(bxm, byn);
    while (mi + 1 < a.nmat && byn >= a.m[mi + 1].b0) mi++;
    const GxMat& mm = a.m[mi];
    const uint8_t* __restrict__ W = mm.w; const uint8_t* __restrict__ Ws = mm.s;
    const int N = mm.n;
    const int tid = threadIdx.x;
    const int nb0 = (byn - mm.b0) * TN, m0 = bxm * TM;
    const int nit = K / 128;
    const int ntile = min(CT * NWC, (M - m0 + 7) / 8);
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    // warm-up: the first PD stages of X
    for (int i = tid; i < TM * 4 * PD; i += NT) {
        const int tok = (i >> 2) % TM, grp = i & 3, itp = i / (TM * 4), m = m0 + tok;
        if (m < M && itp < nit) asm volatile("prefetch.global.L2 [%0];" :: "l"(X + (size_t)m * ldx + itp * 128 + grp * 32));
    }
    auto stage = [&](int it, int b) {
        uint8_t* base = sm + b * G::STB;
        const size_t kb = (size_t)it * GX_KB;
        for (int i = tid; i < TN * 8; i += NT) {
            const int r = i >> 3, ch = i & 7, gr = min(nb0 + r, N - 1);
            gx_cp16(base + r * GX_RS + ch * 16, W + (size_t)gr * K + kb + ch * 16, true);
        }
        for (int i = tid; i < TN; i += NT) gx_cp4(base + G::WSOFF + i * 4, Ws + (size_t)min(nb0 + i, N - 1) * (K >> 5) + it * 4);
        for (int i = tid; i < TM * 4; i += NT) {
            const int tok = i >> 2, grp = i & 3, m = m0 + tok;
            const bf16* src = X + (size_t)(m < M ? m : 0) * ldx + kb + grp * 32;
            if (m < M && it + PD < nit) asm volatile("prefetch.global.L2 [%0];" :: "l"(src + PD * 128));
            gx_quant32(src, m < M, base + G::XOFF + tok * GX_RS + grp * 32, base + G::XSOFF + tok * 4 + grp);
        }
        gx_commit();
    };
#pragma unroll
    for (int i = 0; i < S - 1; i++) { if (i < nit) stage(i, i); else gx_commit(); }
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        gx_wait<S - 2>();
        __syncthreads();
        if (it + S - 1 < nit) stage(it + S - 1, (it + S - 1) % S); else gx_commit();
        if (!(abl & 1)) gx_stage_mma<3, NWR, NWC, CT>(sm + (it % S) * G::STB, acc, ntile);
    }
    gx_wait<0>();
    __syncthreads();
    if (abl & 2) return;
    float* sY = reinterpret_cast<float*>(sm);
    gx_acc_to_smem<NWR, NWC, CT>(sY, acc, mm.ws2);
    __syncthreads();
    gx_store_y<TN, TM, NT>(sY, mm.y, mm.ldy, nb0, m0, N, M);
}
#define GXQ(NWR, NWC, CT, S, PD) extern "C" __global__ void __launch_bounds__(32 * NWR * NWC) gx_dense_xq_r##NWR##_t##NWC##_c##CT##_p##PD( \
        const GxArgs a, const bf16* X, int ldx, int K, int M, int abl) { PDL_ENTRY extern __shared__ __align__(16) uint8_t gsm[]; \
        gx_dense_xq_impl<NWR, NWC, CT, S, PD>(a, X, ldx, K, M, abl, gsm); }
GXQ(16, 1, 8, 2, 0) GXQ(16, 1, 8, 2, 2) GXQ(16, 1, 8, 2, 4) GXQ(16, 1, 8, 2, 8)

// ---------------------------------------------------------------------------------------------------------------
// gx_dense2 (pf-dense, 2026-12-15): MXFP8 dense on prepacked operands with a configurable pipeline.
//   KB code bytes per stage (64 or 128) in rows of KB + 16 bytes (conflict-free for both lds and ldmatrix),
//   S-stage cp.async ring, ue8m0 scales in their own S-slot ring (4 bytes = 128 K elements per row and slot),
//   LDM: fragments loaded with ldmatrix.x4 (same register contents as the 32-bit loads), MINB CTAs per SM,
//   epilogue staged one warp token group at a time (the f32 tile need not fit next to the ring).
// Every output element sees the same mma instruction sequence in the same k order with the same operand and scale
// registers as gx_dense_f3: results are bit-identical.
// ---------------------------------------------------------------------------------------------------------------
template <int NWR, int NWC, int CT, int WT, int KB> struct Gx2Geo {
    static constexpr int TN = 16 * NWR * WT, TM = 8 * CT * NWC, NT = 32 * NWR * NWC;
    static constexpr int RS = KB + 16, XOFF = TN * RS, STB = (TN + TM) * RS;
    static constexpr int SCB = (TN + TM) * 4, PS = 128 / KB;
};
__device__ __forceinline__ void gx_ldm4(uint32_t* r, const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// one stage: KB/32 steps; `half` = which half of the 4-byte scale word this stage uses (KB = 64)
template <int NWR, int NWC, int CT, int WT, int KB, bool FULL, bool LDM, int HALF>
__device__ __forceinline__ void gx2_stage(const uint8_t* Wr, const uint8_t* Xr, const uint8_t* Ssm, const uint8_t* Xsb, float (*acc)[4], int ntile) {
    using G = Gx2Geo<NWR, NWC, CT, WT, KB>;
    constexpr int RS = G::RS, NSTEP = KB / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = warp % NWR, wc = warp / NWR;
    const int r0 = wr * 16 * WT + g;
    const uint8_t* wa = Wr + r0 * RS + 4 * t;
    const uint8_t* xr = Xr + (wc * 8 * CT + g) * RS + 4 * t;
    const uint8_t* Xs = Xsb + wc * 8 * CT * 4;
    // ldmatrix lane addresses: A rows (lane & 7) + 8 * ((lane >> 3) & 1), byte 16 * (lane >> 4);
    // B tokens (lane & 7) of tile c + (lane >> 4), byte 16 * ((lane >> 3) & 1)
    const uint8_t* wl = Wr + (wr * 16 * WT + (lane & 7) + 8 * ((lane >> 3) & 1)) * RS + 16 * (lane >> 4);
    const uint8_t* xl = Xr + (wc * 8 * CT + 8 * (lane >> 4) + (lane & 7)) * RS + 16 * ((lane >> 3) & 1);
    uint32_t sfa[WT], sfb[CT];
#pragma unroll
    for (int w = 0; w < WT; w++) { sfa[w] = 0u; if (t < 2) sfa[w] = gx_lds(Ssm + (r0 + 16 * w + 8 * t) * 4); }
#pragma unroll
    for (int c = 0; c < CT; c++) { sfb[c] = 0u; if (t == 0 && (FULL || c < ntile)) sfb[c] = gx_lds(Xs + (c * 8 + g) * 4); }
#pragma unroll
    for (int q = 0; q < NSTEP; q++) {
        uint32_t af[WT][4];
#pragma unroll
        for (int w = 0; w < WT; w++) {
            if (LDM) gx_ldm4(af[w], wl + 16 * w * RS + q * 32);
            else {
                const uint8_t* pa = wa + 16 * w * RS + q * 32;
                af[w][0] = gx_lds(pa); af[w][1] = gx_lds(pa + 8 * RS); af[w][2] = gx_lds(pa + 16); af[w][3] = gx_lds(pa + 8 * RS + 16);
            }
        }
        const int sel = HALF * NSTEP + q;     // byte of the scale word = k step within the 128-element group
#pragma unroll
        for (int c = 0; c < CT; c += 2) {
            if (!FULL && c >= ntile) break;
            uint32_t bb[4];
            if (LDM) gx_ldm4(bb, xl + c * 8 * RS + q * 32);
            else {
                bb[0] = gx_lds(xr + c * 8 * RS + q * 32); bb[1] = gx_lds(xr + c * 8 * RS + q * 32 + 16);
                bb[2] = gx_lds(xr + (c + 1) * 8 * RS + q * 32); bb[3] = gx_lds(xr + (c + 1) * 8 * RS + q * 32 + 16);
            }
#pragma unroll
            for (int cc = 0; cc < 2; cc++) {
                if (!FULL && c + cc >= ntile) break;
                const uint32_t b0 = bb[2 * cc], b1 = bb[2 * cc + 1];
#pragma unroll
                for (int w = 0; w < WT; w++) {
                    float* ac = acc[w * CT + c + cc];
                    if (sel == 0) gx_mma<3, 0>(ac, af[w][0], af[w][1], af[w][2], af[w][3], b0, b1, sfa[w], sfb[c + cc]);
                    else if (sel == 1) gx_mma<3, 1>(ac, af[w][0], af[w][1], af[w][2], af[w][3], b0, b1, sfa[w], sfb[c + cc]);
                    else if (sel == 2) gx_mma<3, 2>(ac, af[w][0], af[w][1], af[w][2], af[w][3], b0, b1, sfa[w], sfb[c + cc]);
                    else gx_mma<3, 3>(ac, af[w][0], af[w][1], af[w][2], af[w][3], b0, b1, sfa[w], sfb[c + cc]);
                }
            }
        }
    }
}
template <int NWR, int NWC, int CT, int WT, int KB, int S, bool LDM>
__device__ __forceinline__ void gx_dense2_impl(const GxArgs& a, const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xs, int K, int M, int abl, uint8_t* sm) {
    using G = Gx2Geo<NWR, NWC, CT, WT, KB>;
    constexpr int TN = G::TN, TM = G::TM, NT = G::NT, RS = G::RS, PS = G::PS;
    int mi = 0, bxm, byn;
    gx_swizzle(bxm, byn, (abl >> 8) & 0xff);
    while (mi + 1 < a.nmat && byn >= a.m[mi + 1].b0) mi++;
    const GxMat& mm = a.m[mi];
    const uint8_t* __restrict__ W = mm.w; const uint8_t* __restrict__ Ws = mm.s;
    const int N = mm.n;
    const int tid = threadIdx.x;
    const int nb0 = (byn - mm.b0) * TN, m0 = bxm * TM;
    const size_t rowb = (size_t)K, srow = (size_t)(K >> 5);
    const int nit = K / KB;
    const int ntile = min(CT * NWC, (M - m0 + 7) / 8);
    uint8_t* scb = sm + S * G::STB;
    float acc[WT * CT][4];
#pragma unroll
    for (int c = 0; c < WT * CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    auto stage = [&](int it) {
        uint8_t* base = sm + (it % S) * G::STB;
        const size_t kb = (size_t)it * KB;
        constexpr int CH = KB / 16;
        constexpr int WJ = (TN * CH + NT - 1) / NT, XJ = (TM * CH + NT - 1) / NT;
#pragma unroll
        for (int j = 0; j < WJ; j++) {
            const int i = tid + j * NT;
            if (i < TN * CH) {
                const int r = i / CH, ch = i % CH, gr = min(nb0 + r, N - 1);
                gx_cp16(base + r * RS + ch * 16, W + (size_t)gr * rowb + kb + ch * 16, true);
            }
        }
#pragma unroll
        for (int j = 0; j < XJ; j++) {
            const int i = tid + j * NT;
            if (i < TM * CH) {
                const int tok = i / CH, ch = i % CH, m = m0 + tok;
                gx_cp16(base + G::XOFF + tok * RS + ch * 16, Xq + (size_t)(m < M ? m : 0) * rowb + kb + ch * 16, m < M);
            }
        }
        if (it % PS == 0) {
            uint8_t* sb = scb + ((it / PS) % S) * G::SCB;
            const size_t sk = (size_t)(it / PS) * 4;
            for (int i = tid; i < TN; i += NT) gx_cp4(sb + i * 4, Ws + (size_t)min(nb0 + i, N - 1) * srow + sk);
            for (int i = tid; i < TM; i += NT) { const int m = m0 + i; gx_cp4(sb + TN * 4 + i * 4, Xs + (size_t)(m < M ? m : 0) * srow + sk); }
        }
        gx_commit();
    };
#pragma unroll
    for (int i = 0; i < S - 1; i++) { if (i < nit) stage(i); else gx_commit(); }
    const int ntw = ntile - ((int)(threadIdx.x >> 5) / NWR) * CT;
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        gx_wait<S - 2>();
        __syncthreads();
        if (it + S - 1 < nit && !(abl & 16)) stage(it + S - 1); else gx_commit();
        if (abl & 1) continue;
        const uint8_t* base = sm + (it % S) * G::STB;
        const uint8_t* sb = scb + ((it / PS) % S) * G::SCB;
        if (PS == 2 && (it & 1)) {
            if (ntw >= CT) gx2_stage<NWR, NWC, CT, WT, KB, true, LDM, 1>(base, base + G::XOFF, sb, sb + TN * 4, acc, ntw);
            else gx2_stage<NWR, NWC, CT, WT, KB, false, LDM, 1>(base, base + G::XOFF, sb, sb + TN * 4, acc, ntw);
        } else {
            if (ntw >= CT) gx2_stage<NWR, NWC, CT, WT, KB, true, LDM, 0>(base, base + G::XOFF, sb, sb + TN * 4, acc, ntw);
            else gx2_stage<NWR, NWC, CT, WT, KB, false, LDM, 0>(base, base + G::XOFF, sb, sb + TN * 4, acc, ntw);
        }
    }
    gx_wait<0>();
    __syncthreads();
    if (abl & 2) return;
    // epilogue: one warp token group (8 * CT tokens) at a time through shared memory
    float* sY = reinterpret_cast<float*>(sm);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wr = warp % NWR, wc = warp / NWR;
    constexpr int TMH = 8 * CT;
#pragma unroll 1
    for (int h = 0; h < NWC; h++) {
        if (m0 + h * TMH >= M) break;
        if (wc == h) {
#pragma unroll
            for (int w = 0; w < WT; w++)
#pragma unroll
                for (int c = 0; c < CT; c++)
#pragma unroll
                    for (int hh = 0; hh < 2; hh++)
#pragma unroll
                        for (int j = 0; j < 2; j++) sY[(c * 8 + 2 * t + j) * TN + (wr * WT + w) * 16 + g + 8 * hh] = acc[w * CT + c][2 * hh + j] * mm.ws2;
        }
        __syncthreads();
        gx_store_y<TN, TMH, NT>(sY, mm.y, mm.ldy, nb0, m0 + h * TMH, N, M);
        __syncthreads();
    }
}
#define GXD2(NWR, NWC, CT, WT, KB, S, MINB, LDM) extern "C" __global__ void __launch_bounds__(32 * NWR * NWC, MINB) \
    gx_dense2_r##NWR##_t##NWC##_c##CT##_w##WT##_k##KB##_s##S##_b##MINB##_l##LDM( \
        const GxArgs a, const uint8_t* Xq, const uint8_t* Xs, int K, int M, int abl) { PDL_ENTRY \
        extern __shared__ __align__(16) uint8_t gsm[]; gx_dense2_impl<NWR, NWC, CT, WT, KB, S, LDM>(a, Xq, Xs, K, M, abl, gsm); }
// see GX2_CFG in src/tc.rs (index = FERRITE_GX2 - 1)
GXD2(4, 2, 8, 2, 128, 2, 1, 0) GXD2(4, 2, 8, 2, 128, 2, 1, 1)
GXD2(4, 2, 8, 2, 64, 2, 2, 0) GXD2(4, 2, 8, 2, 64, 2, 2, 1)
GXD2(4, 2, 8, 2, 64, 3, 1, 1) GXD2(4, 2, 8, 2, 64, 4, 1, 1)
GXD2(8, 2, 8, 2, 64, 3, 1, 0) GXD2(8, 2, 8, 2, 64, 3, 1, 1)
GXD2(4, 4, 8, 2, 64, 3, 1, 1) GXD2(8, 1, 8, 2, 64, 3, 1, 1)

// Routed experts, native NVFP4 x NVFP4, prepacked activations. grid (N/128, entries) x 256.
// GU = 1: gate+up as N = 1024 (rows < 512 gate, >= 512 up), K = 2048; Xq [M][1024], Xs [M][128].
// GU = 0: down N = 2048, K = 512; Xq [M][8][256], Xs [M][8][32].
struct GxExpPtr { const uint8_t *gc, *gs, *uc, *us, *dc, *ds; float wg, wu, wd, pad; };
template <int GU, int NWC, int CT, int S>
__device__ __forceinline__ void gx_moe_impl(const GxExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs,
                                            const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xs, float* __restrict__ Y, int bfo, int pf, uint8_t* sm) {
    if ((int)blockIdx.y >= *nexp) return;
    using G = GxGeo<1, 8, NWC, CT>;
    constexpr int TN = 128, TM = G::TM, NT = G::NT;
    constexpr int K = GU ? GX_D : GX_MOE_I, NIT = K / 256;
    __shared__ int srow[TM], spr[TM];
    const int tid = threadIdx.x;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int nb0 = blockIdx.x * TN;
    const GxExpPtr* E = ep + e;
    const uint8_t *W, *Ws; float ws2;
    if (GU) { if (nb0 < GX_MOE_I) { W = E->gc; Ws = E->gs; ws2 = E->wg; } else { W = E->uc; Ws = E->us; ws2 = E->wu; } }
    else { W = E->dc; Ws = E->ds; ws2 = E->wd; }
    const int row_base = GU ? (nb0 % GX_MOE_I) : nb0;
    // Expert weights live in DRAM (every expert is touched once per 4096-token pass) while everything else here runs
    // from L2: pull the weight tile of the entry `pf` entries ahead into L2 now, so its DRAM fetch overlaps this CTA's work.
    if (pf > 0 && (int)blockIdx.y + pf < *nexp) {
        const int e2 = ent[3 * (blockIdx.y + pf)];
        if (e2 != e) {
            const GxExpPtr* E2 = ep + e2;
            const uint8_t* W2 = GU ? (nb0 < GX_MOE_I ? E2->gc : E2->uc) : E2->dc;
            const uint8_t* S2 = GU ? (nb0 < GX_MOE_I ? E2->gs : E2->us) : E2->ds;
            const uint8_t* wp = W2 + (size_t)row_base * (K / 2);
            const uint8_t* sp = S2 + (size_t)row_base * (K / 16);
            for (int i = tid; i < TN * (K / 2) / 64; i += NT) asm volatile("prefetch.global.L2 [%0];" :: "l"(wp + (size_t)i * 64));
            for (int i = tid; i < TN * (K / 16) / 64; i += NT) asm volatile("prefetch.global.L2 [%0];" :: "l"(sp + (size_t)i * 64));
        }
    }
    for (int c0 = 0; c0 < cnt; c0 += TM) {
        __syncthreads();
        if (tid < TM) {
            const int j = c0 + tid;
            if (j < cnt) {
                const int p = prs[start + j], row = p / GX_TOPK, k = p % GX_TOPK;
                spr[tid] = p;
                srow[tid] = GU ? row * (GX_D / 2) : row * (GX_ACT_TOT / 2) + k * (GX_MOE_I / 2);
            } else { srow[tid] = -1; spr[tid] = -1; }
        }
        __syncthreads();
        const int ntile = min(CT * NWC, (cnt - c0 + 7) / 8);
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
        auto stage = [&](int it, int b) {
            uint8_t* base = sm + b * G::STB;
            const int kb = it * GX_KB;
            for (int i = tid; i < TN * 8; i += NT) {
                const int r = i >> 3, ch = i & 7;
                gx_cp16(base + r * GX_RS + ch * 16, W + (size_t)(row_base + r) * (K / 2) + kb + ch * 16, true);
            }
            for (int i = tid; i < ntile * 64; i += NT) {
                const int tok = i >> 3, ch = i & 7, o = srow[tok];
                gx_cp16(base + G::XOFF + tok * GX_RS + ch * 16, Xq + (size_t)(o >= 0 ? o : 0) + kb + ch * 16, o >= 0);
            }
            if (tid < TN) gx_cp16(base + G::WSOFF + tid * 16, Ws + (size_t)(row_base + tid) * (K / 16) + it * 16, true);
            if (tid < ntile * 8) { const int o = srow[tid]; gx_cp16(base + G::XSOFF + tid * 16, Xs + (size_t)((o >= 0 ? o : 0) >> 3) + it * 16, o >= 0); }
            gx_commit();
        };
#pragma unroll
        for (int i = 0; i < S - 1; i++) { if (i < NIT) stage(i, i); else gx_commit(); }
#pragma unroll 1
        for (int it = 0; it < NIT; it++) {
            gx_wait<S - 2>();
            __syncthreads();
            if (it + S - 1 < NIT) stage(it + S - 1, (it + S - 1) % S); else gx_commit();
            gx_stage_mma<1, 8, NWC, CT>(sm + (it % S) * G::STB, acc, ntile);
        }
        gx_wait<0>();
        __syncthreads();
        float* sY = reinterpret_cast<float*>(sm);
        gx_acc_to_smem<8, NWC, CT>(sY, acc, ws2);
        __syncthreads();
        for (int i = tid; i < ntile * 8 * (TN / 4); i += NT) {
            const int lm = i / (TN / 4), c4 = i % (TN / 4), p = spr[lm];
            if (p >= 0) {
                const int row = p / GX_TOPK, k = p % GX_TOPK;
                const size_t yb = (GU ? (size_t)row * GX_GU_TOT + 2 * k * GX_MOE_I + nb0 : ((size_t)row * (bfo ? GX_TOPK : GX_NSLOTS) + k) * GX_D + nb0) + c4 * 4;
                const float4 fv = *reinterpret_cast<const float4*>(sY + lm * TN + c4 * 4);
                if (bfo) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(fv.x, fv.y);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(fv.z, fv.w);
                    *reinterpret_cast<uint2*>(reinterpret_cast<bf16*>(Y) + yb) = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
                } else *reinterpret_cast<float4*>(Y + yb) = fv;
            }
        }
    }
}
#define GXMOE(GU, NWC, CT, S) extern "C" __global__ void __launch_bounds__(256 * NWC) gx_moe_g##GU##_t##NWC##_c##CT##_s##S(const GxExpPtr* ep, const int* ent, const int* nexp, const int* prs, \
        const uint8_t* Xq, const uint8_t* Xs, float* Y, int bfo, int pf) { PDL_ENTRY extern __shared__ __align__(16) uint8_t gsm[]; gx_moe_impl<GU, NWC, CT, S>(ep, ent, nexp, prs, Xq, Xs, Y, bfo, pf, gsm); }
GXMOE(1, 1, 4, 2) GXMOE(1, 1, 8, 2) GXMOE(1, 2, 8, 2)
GXMOE(0, 1, 4, 2) GXMOE(0, 1, 8, 2) GXMOE(0, 2, 8, 2)

// ---------------- FERRITE_MEMX bit 1 (2026-12-12): HC down straight from h ----------------
// gx_dense_xq whose activation is not a stored normed matrix: the quantiser reads h [M][K] bf16 and forms
// normed = bf16(h * rinv[m][k / 2048] * (1 + nw[k])) in registers (the expression the write-back used to store), then
// quantises exactly as gx_quant32. rinv of the tile's tokens and the 128 norm weights of each K stage are staged in
// shared memory by cp.async (nw of stage it+1 rides in the copy group of stage it), so the only blocking loads are h.
// smem: S stages + [2][128] bf16 nw ring + [TM][4] f32 rinv.
// One thread per 16-element half of a 32-element group (lanes 2j, 2j+1 of a warp share a group): two blocking 16 B loads
// per thread instead of four and all 512 threads at work. amax of the group = max of the two halves (exchanged by shuffle).
__device__ __forceinline__ void gx_quant16h(const bf16* __restrict__ src, bool valid, float rv, const uint8_t* nws, uint8_t* dst_q, uint8_t* dst_s, int half) {
    float v[16];
    float am = 0.f;
    if (valid) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            uint4 x;
            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(src + 8 * i));
            const uint4 w = *reinterpret_cast<const uint4*>(nws + 16 * i);
            float wf[8];
            gx_bf2f(x.x, v[8 * i + 0], v[8 * i + 1]);
            gx_bf2f(x.y, v[8 * i + 2], v[8 * i + 3]);
            gx_bf2f(x.z, v[8 * i + 4], v[8 * i + 5]);
            gx_bf2f(x.w, v[8 * i + 6], v[8 * i + 7]);
            gx_bf2f(w.x, wf[0], wf[1]);
            gx_bf2f(w.y, wf[2], wf[3]);
            gx_bf2f(w.z, wf[4], wf[5]);
            gx_bf2f(w.w, wf[6], wf[7]);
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
    const uint32_t sc = gx_ue8m0_from_amax(am, inv);
    uint4 q0;
    q0.x = gx_cvt_f32x4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    q0.y = gx_cvt_f32x4_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    q0.z = gx_cvt_f32x4_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    q0.w = gx_cvt_f32x4_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    *reinterpret_cast<uint4*>(dst_q) = q0;
    if (half == 0) *dst_s = (uint8_t)sc;
}
template <int NWR, int NWC, int CT, int S>
__device__ __forceinline__ void gx_dense_xqh_impl(const GxArgs& a, const bf16* __restrict__ H, const float* __restrict__ rinv, const bf16* __restrict__ nw,
                                                  int K, int M, uint8_t* sm) {
    using G = GxGeo<3, NWR, NWC, CT>;
    constexpr int TN = G::TN, TM = G::TM, NT = G::NT;
    int mi = 0, bxm, byn;
    gx_swizzle(bxm, byn);
    while (mi + 1 < a.nmat && byn >= a.m[mi + 1].b0) mi++;
    const GxMat& mm = a.m[mi];
    const uint8_t* __restrict__ W = mm.w; const uint8_t* __restrict__ Ws = mm.s;
    const int N = mm.n;
    const int tid = threadIdx.x;
    const int nb0 = (byn - mm.b0) * TN, m0 = bxm * TM;
    const int nit = K / 128;
    const int ntile = min(CT * NWC, (M - m0 + 7) / 8);
    uint8_t* nwr = sm + S * G::STB;                                  // [2][256 B]
    float* rsm = reinterpret_cast<float*>(nwr + 512);                // [TM][4]
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    for (int i = tid; i < TM; i += NT) { const int m = m0 + i; gx_cp16(rsm + i * 4, rinv + (size_t)(m < M ? m : 0) * 4, m < M); }
    if (tid < 16) gx_cp16(nwr + tid * 16, nw + tid * 8, true);
    gx_commit();
    gx_wait<0>();
    __syncthreads();
    auto stage = [&](int it, int b) {
        uint8_t* base = sm + b * G::STB;
        const size_t kb = (size_t)it * GX_KB;
        for (int i = tid; i < TN * 8; i += NT) {
            const int r = i >> 3, ch = i & 7, gr = min(nb0 + r, N - 1);
            gx_cp16(base + r * GX_RS + ch * 16, W + (size_t)gr * K + kb + ch * 16, true);
        }
        for (int i = tid; i < TN; i += NT) gx_cp4(base + G::WSOFF + i * 4, Ws + (size_t)min(nb0 + i, N - 1) * (K >> 5) + it * 4);
        if (it + 1 < nit && tid < 16) gx_cp16(nwr + ((it + 1) & 1) * 256 + tid * 16, nw + (size_t)(it + 1) * GX_KB + tid * 8, true);
        const int st = (int)(kb / GX_D);
        const uint8_t* nws = nwr + (it & 1) * 256;
        {
            static_assert(TM * 8 == NT, "one thread per 16-element half group");
            const int tok = tid >> 3, grp = (tid >> 1) & 3, half = tid & 1, m = m0 + tok;
            const bf16* src = H + (size_t)(m < M ? m : 0) * K + kb + grp * 32 + half * 16;
            gx_quant16h(src, m < M, rsm[tok * 4 + st], nws + grp * 64 + half * 32, base + G::XOFF + tok * GX_RS + grp * 32 + half * 16, base + G::XSOFF + tok * 4 + grp, half);
        }
        gx_commit();
    };
#pragma unroll
    for (int i = 0; i < S - 1; i++) { if (i < nit) stage(i, i); else gx_commit(); }
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        gx_wait<S - 2>();
        __syncthreads();
        if (it + S - 1 < nit) stage(it + S - 1, (it + S - 1) % S); else gx_commit();
        gx_stage_mma<3, NWR, NWC, CT>(sm + (it % S) * G::STB, acc, ntile);
    }
    gx_wait<0>();
    __syncthreads();
    float* sY = reinterpret_cast<float*>(sm);
    gx_acc_to_smem<NWR, NWC, CT>(sY, acc, mm.ws2);
    __syncthreads();
    gx_store_y<TN, TM, NT>(sY, mm.y, mm.ldy, nb0, m0, N, M);
}
extern "C" __global__ void __launch_bounds__(512) gx_dense_xqh_r16_t1_c8(const GxArgs a, const bf16* H, const float* rinv, const bf16* nw, int K, int M) {
    PDL_ENTRY extern __shared__ __align__(16) uint8_t gsm[];
    gx_dense_xqh_impl<16, 1, 8, 2>(a, H, rinv, nw, K, M, gsm);
}
extern "C" __global__ void __launch_bounds__(256) gx_dense_xqh_r8_t1_c4(const GxArgs a, const bf16* H, const float* rinv, const bf16* nw, int K, int M) {
    PDL_ENTRY extern __shared__ __align__(16) uint8_t gsm[];
    gx_dense_xqh_impl<8, 1, 4, 2>(a, H, rinv, nw, K, M, gsm);
}
extern "C" __global__ void __launch_bounds__(128) gx_dense_xqh_r4_t1_c2(const GxArgs a, const bf16* H, const float* rinv, const bf16* nw, int K, int M) {
    PDL_ENTRY extern __shared__ __align__(16) uint8_t gsm[];
    gx_dense_xqh_impl<4, 1, 2, 2>(a, H, rinv, nw, K, M, gsm);
}

// ---------------- FERRITE_HCDN2 (opt-pre 2026-12-14): HC down from h with register-prefetched activations ----------------
// Same operands and arithmetic as gx_dense_xqh_impl (bit-identical output), but the h / nw loads of K stage it+1 are
// issued two iterations ahead into registers (two alternating sets) and quantised into smem only after the mma of stage it,
// so the CTA no longer stalls on a blocking L2/DRAM load before every stage. nw comes straight from global (16 KiB, L1/L2-hot).
struct GxHPre { uint4 x[2]; uint4 w[2]; };
__device__ __forceinline__ void gx_hpre_load(GxHPre& p, const bf16* __restrict__ src, const bf16* __restrict__ nwp, bool valid) {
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
__device__ __forceinline__ void gx_hpre_quant(const GxHPre& p, bool valid, float rv, uint8_t* dst_q, uint8_t* dst_s, int half) {
    float v[16];
    float am = 0.f;
    if (valid) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint4 x = p.x[i], w = p.w[i];
            float wf[8];
            gx_bf2f(x.x, v[8 * i + 0], v[8 * i + 1]);
            gx_bf2f(x.y, v[8 * i + 2], v[8 * i + 3]);
            gx_bf2f(x.z, v[8 * i + 4], v[8 * i + 5]);
            gx_bf2f(x.w, v[8 * i + 6], v[8 * i + 7]);
            gx_bf2f(w.x, wf[0], wf[1]);
            gx_bf2f(w.y, wf[2], wf[3]);
            gx_bf2f(w.z, wf[4], wf[5]);
            gx_bf2f(w.w, wf[6], wf[7]);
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
    const uint32_t sc = gx_ue8m0_from_amax(am, inv);
    uint4 q0;
    q0.x = gx_cvt_f32x4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    q0.y = gx_cvt_f32x4_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    q0.z = gx_cvt_f32x4_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    q0.w = gx_cvt_f32x4_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    *reinterpret_cast<uint4*>(dst_q) = q0;
    if (half == 0) *dst_s = (uint8_t)sc;
}
template <int NWR, int CT, int WT, int S>
__device__ __forceinline__ void gx_dense_xqh2_impl(const GxArgs& a, const bf16* __restrict__ H, const float* __restrict__ rinv, const bf16* __restrict__ nw,
                                                   int K, int M, uint8_t* sm) {
    using G = GxGeo<3, NWR, 1, CT, WT>;
    constexpr int TN = G::TN, TM = G::TM, NT = G::NT;
    constexpr int HQ = TM * 8;                                   // 16-element half groups per K stage
    constexpr int Q = HQ >= NT ? HQ / NT : 1;                    // per thread
    static_assert(HQ % NT == 0 || NT % HQ == 0, "quant mapping");
    int mi = 0, bxm, byn;
    gx_swizzle(bxm, byn);
    while (mi + 1 < a.nmat && byn >= a.m[mi + 1].b0) mi++;
    const GxMat& mm = a.m[mi];
    const uint8_t* __restrict__ W = mm.w; const uint8_t* __restrict__ Ws = mm.s;
    const int N = mm.n;
    const int tid = threadIdx.x;
    const int nb0 = (byn - mm.b0) * TN, m0 = bxm * TM;
    const int nit = K / 128;
    const int ntile = min(CT, (M - m0 + 7) / 8);
    float* rsm = reinterpret_cast<float*>(sm + S * G::STB);          // [TM][4]
    float acc[WT * CT][4];
#pragma unroll
    for (int c = 0; c < WT * CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    const bool qa = tid < HQ;                                     // this thread quantises (always when HQ >= NT)
    int tokq[Q], grpq[Q], halfq[Q]; bool qv[Q];
    const bf16* hrow[Q]; const bf16* nwq[Q];
#pragma unroll
    for (int q = 0; q < Q; q++) {
        const int id = qa ? tid + q * NT : 0;
        tokq[q] = id >> 3; grpq[q] = (id >> 1) & 3; halfq[q] = id & 1;
        const int mq = m0 + tokq[q];
        qv[q] = mq < M;
        hrow[q] = H + (size_t)(qv[q] ? mq : 0) * K + grpq[q] * 32 + halfq[q] * 16;
        nwq[q] = nw + grpq[q] * 32 + halfq[q] * 16;
    }
    GxHPre P0[Q], P1[Q];
    if (qa) {
#pragma unroll
        for (int q = 0; q < Q; q++) {
            gx_hpre_load(P0[q], hrow[q], nwq[q], qv[q]);
            if (nit > 1) gx_hpre_load(P1[q], hrow[q] + GX_KB, nwq[q] + GX_KB, qv[q]);
        }
    }
    for (int i = tid; i < TM; i += NT) { const int m = m0 + i; gx_cp16(rsm + i * 4, rinv + (size_t)(m < M ? m : 0) * 4, m < M); }
    gx_commit();
    gx_wait<0>();
    __syncthreads();
    auto stage_w = [&](int it, int b) {
        uint8_t* base = sm + b * G::STB;
        const size_t kb = (size_t)it * GX_KB;
        for (int i = tid; i < TN * 8; i += NT) {
            const int r = i >> 3, ch = i & 7, gr = min(nb0 + r, N - 1);
            gx_cp16(base + r * GX_RS + ch * 16, W + (size_t)gr * K + kb + ch * 16, true);
        }
        for (int i = tid; i < TN; i += NT) gx_cp4(base + G::WSOFF + i * 4, Ws + (size_t)min(nb0 + i, N - 1) * (K >> 5) + it * 4);
    };
    auto quant = [&](GxHPre* p, int it, int b) {
        if (!qa) return;
        uint8_t* base = sm + b * G::STB;
        const int st = (it * GX_KB) / GX_D;
#pragma unroll
        for (int q = 0; q < Q; q++)
            gx_hpre_quant(p[q], qv[q], rsm[tokq[q] * 4 + st], base + G::XOFF + tokq[q] * GX_RS + grpq[q] * 32 + halfq[q] * 16, base + G::XSOFF + tokq[q] * 4 + grpq[q], halfq[q]);
    };
    auto reload = [&](GxHPre* p, int it) {
        if (!qa) return;
#pragma unroll
        for (int q = 0; q < Q; q++) gx_hpre_load(p[q], hrow[q] + (size_t)it * GX_KB, nwq[q] + (size_t)it * GX_KB, qv[q]);
    };
#pragma unroll
    for (int i = 0; i < S - 1; i++) { if (i < nit) stage_w(i, i); gx_commit(); }
    quant(P0, 0, 0);
    if (nit > 2) reload(P0, 2);
    auto body = [&](int it, GxHPre* pn) {
        gx_wait<S - 2>();
        __syncthreads();
        if (it + S - 1 < nit) stage_w(it + S - 1, (it + S - 1) % S);
        gx_commit();
        gx_stage_mma<3, NWR, 1, CT, WT>(sm + (it % S) * G::STB, acc, ntile);
        if (it + 1 < nit) {
            quant(pn, it + 1, (it + 1) % S);
            if (it + 3 < nit) reload(pn, it + 3);
        }
    };
#pragma unroll 1
    for (int it = 0; it < nit; it += 2) {
        body(it, P1);
        if (it + 1 < nit) body(it + 1, P0);
    }
    gx_wait<0>();
    __syncthreads();
    float* sY = reinterpret_cast<float*>(sm);
    gx_acc_to_smem<NWR, 1, CT, WT>(sY, acc, mm.ws2);
    __syncthreads();
    gx_store_y<TN, TM, NT>(sY, mm.y, mm.ldy, nb0, m0, N, M);
}
#define GXQH2(NWR, CT, WT, S) extern "C" __global__ void __launch_bounds__(32 * NWR) gx_dense_xqh2_r##NWR##_c##CT##_w##WT##_s##S( \
    const GxArgs a, const bf16* H, const float* rinv, const bf16* nw, int K, int M) { \
    PDL_ENTRY extern __shared__ __align__(16) uint8_t gsm[]; gx_dense_xqh2_impl<NWR, CT, WT, S>(a, H, rinv, nw, K, M, gsm); }
GXQH2(8, 4, 1, 2)
GXQH2(8, 4, 1, 3)
GXQH2(4, 2, 1, 2)
GXQH2(4, 2, 1, 3)
GXQH2(8, 8, 1, 2)
GXQH2(4, 8, 2, 2)
GXQH2(16, 4, 1, 2)
GXQH2(8, 8, 2, 2)
GXQH2(4, 4, 2, 2)

// ============================================================================================================
// Fused mix_out (MXFP8 128x128 GEMM) + HC branch writeback + RMSNorm sum_sq / next_inj accumulation (2026-12-12)
// Eliminates branch [M, 2048] DRAM write+read (1.34 GB/pass) AND all 40 wb_branch kernel launches!
// When run per 1024-row strip, h (16 MiB) stays 100% L2-resident straight into hc_down_h + upmix_h!
// ============================================================================================================
__device__ __forceinline__ void gx_unp4(uint2 v, float* f) {
    f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
    f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
}
__device__ __forceinline__ uint2 gx_pck4(const float* f) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}
__device__ __forceinline__ float gx_bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template <int FL, int PF = 0>
__device__ __forceinline__ void gx_dense_mix_wb_impl(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2,
        const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xs, int K, int M,
        bf16* __restrict__ H, const float* __restrict__ prev_inj,
        const bf16* __restrict__ nw, const bf16* __restrict__ inj_w, float* __restrict__ ss_ia, uint8_t* sm) {
    using G = GxGeo<FL, 4, 2, 8, 2>;
    constexpr int TN = G::TN, TM = G::TM, NT = G::NT, N = GX_D;
    constexpr int KE = (FL == 3) ? 128 : 256;
    constexpr int SRB = G::SRB;
    // M bit 30 = FERRITE_MIXWB_DET: each column tile stores its partial sums in its own slot ss_ia[m][tile][20] and
    // gx_hc_fin_rinv adds the 16 tiles in a fixed order. The atomicAdd form adds them in CTA completion order: the row norm
    // (hence everything after it) changed in its last bits from run to run.
    const int det = M >> 30; M &= 0x3fffffff;
    int bxm, byn;
    gx_swizzle(bxm, byn);
    const int tid = threadIdx.x;
    const int nb0 = byn * TN, m0 = bxm * TM;
    const size_t rowb = (FL == 3) ? (size_t)K : (size_t)(K >> 1);
    const size_t srow = (FL == 3) ? (size_t)(K >> 5) : (size_t)(K >> 4);
    const int nit = K / KE;
    const int ntile = min(16, (M - m0 + 7) / 8);
    float acc[16][4];
#pragma unroll
    for (int c = 0; c < 16; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    auto stage = [&](int it, int b) {
        uint8_t* base = sm + b * G::STB;
        const size_t kb = (size_t)it * GX_KB;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + j * NT;
            const int r = i >> 3, ch = i & 7, gr = min(nb0 + r, N - 1);
            gx_cp16(base + r * GX_RS + ch * 16, W + (size_t)gr * rowb + kb + ch * 16, true);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + j * NT;
            const int tok = i >> 3, ch = i & 7, m = m0 + tok;
            gx_cp16(base + G::XOFF + tok * GX_RS + ch * 16, Xq + (size_t)(m < M ? m : 0) * rowb + kb + ch * 16, m < M);
        }
        if (tid < TN) {
            const uint8_t* src = Ws + (size_t)min(nb0 + tid, N - 1) * srow + (size_t)it * SRB;
            if (SRB == 16) gx_cp16(base + G::WSOFF + tid * 16, src, true);
            else           gx_cp4(base + G::WSOFF + tid * 4, src);
        }
        if (tid < TM) {
            const int m = m0 + tid;
            const uint8_t* src = Xs + (size_t)(m < M ? m : 0) * srow + (size_t)it * SRB;
            if (SRB == 16) gx_cp16(base + G::XSOFF + tid * 16, src, m < M);
            else           gx_cp4(base + G::XSOFF + tid * 4, src);
        }
        gx_commit();
    };
    if (0 < nit) stage(0, 0); else gx_commit();
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        gx_wait<0>();
        __syncthreads();
        if (it + 1 < nit) stage(it + 1, (it + 1) & 1); else gx_commit();
        if (PF && it == 0) {
            // FERRITE_MIXWB_PF: pull this CTA's h tile (TM rows x 4 streams x 128 cols = 128 KiB) into L2 while the
            // mainloop runs, so the read-modify-write epilogue below does not pay a DRAM round trip per row
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int i = tid + j * NT;                  // 1024 lines of 128 B: (row, stream, half)
                const int lm = i >> 3, s = (i >> 1) & 3, hf = i & 1, m = m0 + lm;
                if (m < M) asm volatile("prefetch.global.L2 [%0];" :: "l"(H + (size_t)m * 8192 + (size_t)s * GX_D + nb0 + hf * 64));
            }
        }
        gx_stage_mma<FL, 4, 2, 8, 2>(sm + (it & 1) * G::STB, acc, ntile);
    }
    gx_wait<0>();
    __syncthreads();
    float* sY = reinterpret_cast<float*>(sm);
    gx_acc_to_smem<4, 2, 8, 2>(sY, acc, ws2);
    __syncthreads();

    // Fused epilogue: 1 exact warp (32 lanes x 4 cols = 128 cols) per row lm!
    const int warp = tid >> 5, lane = tid & 31, d4 = nb0 + lane * 4;
#pragma unroll
    for (int s = 0; s < 4; s++) {
        const size_t so = (size_t)s * GX_D + d4;
        float nwf[4], nw_iw[4][4];
        gx_unp4(*reinterpret_cast<const uint2*>(nw + so), nwf);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float iwf[4];
            gx_unp4(*reinterpret_cast<const uint2*>(inj_w + (size_t)k * 8192 + so), iwf);
#pragma unroll
            for (int j = 0; j < 4; j++) nw_iw[k][j] = (1.0f + nwf[j]) * iwf[j];
        }
        for (int lm = warp; lm < TM; lm += 8) {
            const int m = m0 + lm;
            if (m >= M) break;
            const float4 y4 = *reinterpret_cast<const float4*>(sY + lm * TN + lane * 4);
            const float inj_s = prev_inj[(size_t)m * 4 + s];
            const size_t h_off = (size_t)m * 8192 + so;
            float hv[4];
            gx_unp4(*reinterpret_cast<const uint2*>(H + h_off), hv);
            hv[0] = gx_bfr(hv[0] + gx_bfr(gx_bfr(y4.x) * inj_s));
            hv[1] = gx_bfr(hv[1] + gx_bfr(gx_bfr(y4.y) * inj_s));
            hv[2] = gx_bfr(hv[2] + gx_bfr(gx_bfr(y4.z) * inj_s));
            hv[3] = gx_bfr(hv[3] + gx_bfr(gx_bfr(y4.w) * inj_s));
            *reinterpret_cast<uint2*>(H + h_off) = gx_pck4(hv);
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
            if (lane == 0 && det) {
                float* dst = ss_ia + ((size_t)m * 16 + byn) * 20;
                dst[s] = ssq; dst[4 + s * 4 + 0] = ia0; dst[4 + s * 4 + 1] = ia1; dst[4 + s * 4 + 2] = ia2; dst[4 + s * 4 + 3] = ia3;
            } else if (lane == 0) {
                float* dst = ss_ia + (size_t)m * 20;
                atomicAdd(dst + s, ssq);
                atomicAdd(dst + 4 + s * 4 + 0, ia0);
                atomicAdd(dst + 4 + s * 4 + 1, ia1);
                atomicAdd(dst + 4 + s * 4 + 2, ia2);
                atomicAdd(dst + 4 + s * 4 + 3, ia3);
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) gx_dense_mix_wb_f3(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2,
        const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xs, int K, int M,
        bf16* __restrict__ H, const float* __restrict__ prev_inj,
        const bf16* __restrict__ nw, const bf16* __restrict__ inj_w, float* __restrict__ ss_ia) {
    PDL_ENTRY extern __shared__ __align__(16) uint8_t sm[];
    gx_dense_mix_wb_impl<3>(W, Ws, ws2, Xq, Xs, K, M, H, prev_inj, nw, inj_w, ss_ia, sm);
}
extern "C" __global__ void __launch_bounds__(256) gx_dense_mix_wb_f3_pf(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2,
        const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xs, int K, int M,
        bf16* __restrict__ H, const float* __restrict__ prev_inj,
        const bf16* __restrict__ nw, const bf16* __restrict__ inj_w, float* __restrict__ ss_ia) {
    PDL_ENTRY extern __shared__ __align__(16) uint8_t sm[];
    gx_dense_mix_wb_impl<3, 1>(W, Ws, ws2, Xq, Xs, K, M, H, prev_inj, nw, inj_w, ss_ia, sm);
}
extern "C" __global__ void __launch_bounds__(256) gx_dense_mix_wb_f1(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2,
        const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xs, int K, int M,
        bf16* __restrict__ H, const float* __restrict__ prev_inj,
        const bf16* __restrict__ nw, const bf16* __restrict__ inj_w, float* __restrict__ ss_ia) {
    PDL_ENTRY extern __shared__ __align__(16) uint8_t sm[];
    gx_dense_mix_wb_impl<1>(W, Ws, ws2, Xq, Xs, K, M, H, prev_inj, nw, inj_w, ss_ia, sm);
}

// Finalize rinv[M, 4] and next_inj[M, 4] from ss_ia[M, 20]. grid ((M+31)/32) x 128 (4 threads/row)
extern "C" __global__ void __launch_bounds__(128) gx_hc_fin_rinv(
        const float* __restrict__ ss_ia, int M, float* __restrict__ rinv_out, float* __restrict__ inj_out) {
    PDL_ENTRY
    const int det = M >> 30; M &= 0x3fffffff;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = idx >> 2, k = idx & 3;
    if (m >= M) return;
    float pd[20];
    if (det) {
#pragma unroll
        for (int i = 0; i < 20; i++) pd[i] = 0.f;
        for (int t = 0; t < 16; t++) {
            const float* q = ss_ia + ((size_t)m * 16 + t) * 20;
#pragma unroll
            for (int i = 0; i < 20; i++) pd[i] += q[i];
        }
    }
    const float* p = det ? pd : ss_ia + (size_t)m * 20;
    const float r0 = 1.0f / sqrtf(p[0] / 2048.0f + 1e-6f);
    const float r1 = 1.0f / sqrtf(p[1] / 2048.0f + 1e-6f);
    const float r2 = 1.0f / sqrtf(p[2] / 2048.0f + 1e-6f);
    const float r3 = 1.0f / sqrtf(p[3] / 2048.0f + 1e-6f);
    rinv_out[(size_t)m * 4 + k] = (k == 0) ? r0 : (k == 1 ? r1 : (k == 2 ? r2 : r3));
    const float sv = p[4 + 0 * 4 + k] * r0 + p[4 + 1 * 4 + k] * r1 + p[4 + 2 * 4 + k] * r2 + p[4 + 3 * 4 + k] * r3;
    const float v = gx_bfr(gx_bfr(sv) / 4.0f);
    inj_out[(size_t)m * 4 + k] = gx_bfr(2.0f * gx_bfr(1.0f / (1.0f + __expf(-v))));
}

// ============================================================================================================
// Fused Gate + Up + SiLU + NVFP4 Quantization MoE (eliminates gu_out [67 MB], swiglu, eact [34 MB], pack_nv4!)
// Grid: (8, ny) x (256 * NWC). Each CTA computes 64 gate cols (warps 0..3) + 64 up cols (warps 4..7) sharing X.
// Writes NVFP4 Xq_out [M][8][256] + Xs_out [M][8][32] directly for gx_moe down-projection (100% bit-identical!).
// ============================================================================================================
template <int NWC, int CT, int S>
__device__ __forceinline__ void gx_moe_gu_sw_nv4_impl(
        const GxExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs,
        const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xs,
        uint8_t* __restrict__ Xq_out, uint8_t* __restrict__ Xs_out, int pf, uint8_t* sm) {
    if ((int)blockIdx.y >= *nexp) return;
    using G = GxGeo<1, 8, NWC, CT>;
    constexpr int TN = 128, TM = G::TM, NT = G::NT;
    constexpr int K = GX_D, NIT = K / 256;
    __shared__ int srow[TM], spr[TM];
    const int tid = threadIdx.x, warp = tid >> 5;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int nb0 = (int)blockIdx.x * 64; // 0..448 in steps of 64 (8 blocks cover MOE_I = 512)
    const GxExpPtr* E = ep + e;
    const uint8_t* Wg = E->gc, *Sg = E->gs, *Wu = E->uc, *Su = E->us;
    const float my_sc = ((warp % 8) < 4) ? E->wg : E->wu;
    if (pf > 0 && (int)blockIdx.y + pf < *nexp) {
        const int e2 = ent[3 * (blockIdx.y + pf)];
        if (e2 != e) {
            const GxExpPtr* E2 = ep + e2;
            const uint8_t* wg2 = E2->gc + (size_t)nb0 * (K / 2);
            const uint8_t* wu2 = E2->uc + (size_t)nb0 * (K / 2);
            const uint8_t* sg2 = E2->gs + (size_t)nb0 * (K / 16);
            const uint8_t* su2 = E2->us + (size_t)nb0 * (K / 16);
            for (int i = tid; i < 64 * (K / 2) / 64; i += NT) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(wg2 + (size_t)i * 64));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(wu2 + (size_t)i * 64));
            }
            for (int i = tid; i < 64 * (K / 16) / 64; i += NT) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(sg2 + (size_t)i * 64));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(su2 + (size_t)i * 64));
            }
        }
    }
    for (int c0 = 0; c0 < cnt; c0 += TM) {
        __syncthreads();
        if (tid < TM) {
            const int j = c0 + tid;
            if (j < cnt) {
                const int p = prs[start + j], row = p / GX_TOPK;
                spr[tid] = p;
                srow[tid] = row * (GX_D / 2);
            } else { srow[tid] = -1; spr[tid] = -1; }
        }
        __syncthreads();
        const int ntile = min(CT * NWC, (cnt - c0 + 7) / 8);
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
        auto stage = [&](int it, int b) {
            uint8_t* base = sm + b * G::STB;
            const int kb = it * GX_KB;
            for (int i = tid; i < TN * 8; i += NT) {
                const int r = i >> 3, ch = i & 7;
                const uint8_t* Wsrc = (r < 64) ? Wg : Wu;
                const int rr = nb0 + (r & 63);
                gx_cp16(base + r * GX_RS + ch * 16, Wsrc + (size_t)rr * (K / 2) + kb + ch * 16, true);
            }
            for (int i = tid; i < ntile * 64; i += NT) {
                const int tok = i >> 3, ch = i & 7, o = srow[tok];
                gx_cp16(base + G::XOFF + tok * GX_RS + ch * 16, Xq + (size_t)(o >= 0 ? o : 0) + kb + ch * 16, o >= 0);
            }
            if (tid < TN) {
                const uint8_t* Ssrc = (tid < 64) ? Sg : Su;
                const int rr = nb0 + (tid & 63);
                gx_cp16(base + G::WSOFF + tid * 16, Ssrc + (size_t)rr * (K / 16) + it * 16, true);
            }
            if (tid < ntile * 8) {
                const int o = srow[tid];
                gx_cp16(base + G::XSOFF + tid * 16, Xs + (size_t)((o >= 0 ? o : 0) >> 3) + it * 16, o >= 0);
            }
            gx_commit();
        };
#pragma unroll
        for (int i = 0; i < S - 1; i++) { if (i < NIT) stage(i, i); else gx_commit(); }
#pragma unroll 1
        for (int it = 0; it < NIT; it++) {
            gx_wait<S - 2>();
            __syncthreads();
            if (it + S - 1 < NIT) stage(it + S - 1, (it + S - 1) % S); else gx_commit();
            gx_stage_mma<1, 8, NWC, CT>(sm + (it % S) * G::STB, acc, ntile);
        }
        gx_wait<0>();
        __syncthreads();
        float* sY = reinterpret_cast<float*>(sm);
        gx_acc_to_smem<8, NWC, CT>(sY, acc, my_sc);
        __syncthreads();
        // Fused SiLU(gate) * up + NVFP4 quantization: 4 groups of 16 channels per token!
        const int ng = ntile * 8 * 4;
        for (int i = tid; i < ng; i += NT) {
            const int lm = i >> 2, grp = i & 3, p = spr[lm];
            if (p >= 0) {
                const int row = p / GX_TOPK, k = p % GX_TOPK;
                const float* gr = sY + lm * 128 + grp * 16;
                const float* ur = gr + 64;
                float v[16];
                float am = 0.f;
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    const float gv = gx_bfr(gr[j]);
                    const float uv = gx_bfr(ur[j]);
                    const float yv = gx_bfr(gx_bfr(gv / (1.0f + expf(-gv))) * uv);
                    v[j] = yv;
                    am = fmaxf(am, fabsf(yv));
                }
                __nv_fp8_e4m3 sb(fminf(am * (1.0f / 6.0f), 448.0f));
                const float sf = float(sb);
                const float inv = sf > 0.f ? (1.0f / sf) : 0.f;
                uint2 q;
                q.x = gx_cvt_f32x8_e2m1x8(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv, v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
                q.y = gx_cvt_f32x8_e2m1x8(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv, v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
                const size_t qo = (size_t)row * (GX_ACT_TOT / 2) + (size_t)k * (GX_MOE_I / 2) + (size_t)(nb0 >> 1) + grp * 8;
                const size_t so = (size_t)row * (GX_ACT_TOT / 16) + (size_t)k * (GX_MOE_I / 16) + (size_t)(nb0 >> 4) + grp;
                *reinterpret_cast<uint2*>(Xq_out + qo) = q;
                Xs_out[so] = sb.__x;
            }
        }
    }
}
#define GXMOE_GUSW(NWC, CT, S) extern "C" __global__ void __launch_bounds__(256 * NWC) gx_moe_gu_sw_nv4_t##NWC##_c##CT##_s##S( \
        const GxExpPtr* ep, const int* ent, const int* nexp, const int* prs, \
        const uint8_t* Xq, const uint8_t* Xs, uint8_t* Xq_out, uint8_t* Xs_out, int pf) { \
    PDL_ENTRY extern __shared__ __align__(16) uint8_t gsm[]; \
    gx_moe_gu_sw_nv4_impl<NWC, CT, S>(ep, ent, nexp, prs, Xq, Xs, Xq_out, Xs_out, pf, gsm); }
GXMOE_GUSW(1, 4, 2) GXMOE_GUSW(1, 8, 2) GXMOE_GUSW(2, 8, 2)



// ---------------------------------------------------------------------------------------------------------------
// pf-dense probe: L2/DRAM -> SM streaming with 1D bulk copies (cp.async.bulk + mbarrier transaction counts), issued by
// one thread into an S-slot ring of `chunk` bytes. Each CTA reads nit chunks starting at (blockIdx.x * nit) chunks, mod span.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void gx_mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void gx_mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void gx_bulk(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src), "r"(bytes), "r"((uint32_t)__cvta_generic_to_shared(b)) : "memory");
}
__device__ __forceinline__ void gx_mbar_wait(uint64_t* b, uint32_t parity) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(b);
    asm volatile("{\n .reg .pred p;\n W1: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W1;\n}" :: "r"(a), "r"(parity) : "memory");
}
extern "C" __global__ void gx_bulk_probe(const uint8_t* __restrict__ src, unsigned long long span, int chunk, int nit, int S, float* out) {
    extern __shared__ __align__(128) uint8_t bsm[];
    __shared__ __align__(8) uint64_t bar[8];
    if (threadIdx.x == 0) {
        for (int i = 0; i < S; i++) gx_mbar_init(&bar[i], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    const unsigned long long base = (unsigned long long)blockIdx.x * nit * chunk;
    for (int i = 0; i < S && i < nit; i++) {
        gx_mbar_expect(&bar[i], chunk);
        gx_bulk(bsm + i * chunk, src + (base + (unsigned long long)i * chunk) % span, chunk, &bar[i]);
    }
    float acc = 0.f;
    for (int it = 0; it < nit; it++) {
        const int sl = it % S;
        gx_mbar_wait(&bar[sl], (it / S) & 1);
        acc += (float)bsm[sl * chunk + (it & 127)];
        const int nx = it + S;
        if (nx < nit) {
            gx_mbar_expect(&bar[sl], chunk);
            gx_bulk(bsm + sl * chunk, src + (base + (unsigned long long)nx * chunk) % span, chunk, &bar[sl]);
        }
    }
    if (acc == 1.2345f) out[0] = acc;
}

// ---------------------------------------------------------------------------------------------------------------
// gx_dense3 (pf-dense, 2026-12-15, FERRITE_GX3): MXFP8 dense whose operands are stored "stage-blocked" so that one
// pipeline stage of a 128-row operand tile is ONE contiguous 8448-byte block, fetched with a single 1D bulk copy
// (cp.async.bulk + mbarrier transaction count) instead of 16-byte cp.async by every thread. Probe on GB10: bulk copies
// stream L2 -> SM at ~1.9-2.0 TB/s vs ~1.1 TB/s for the cp.async ring.
// Block (tile t of 128 rows, stage s of 64 K-bytes) = [128 rows x 64 code bytes, 16-byte chunk c of row r stored at
// chunk c ^ ((r >> 1) & 3) (conflict-free ldmatrix / 32-bit loads)][128 rows x 2 ue8m0 bytes (k groups 2s, 2s+1)].
// Weights are re-laid once (gx_blk_w, cached per weight), activations packed straight into it (gx_pack_mx8_blk, same
// arithmetic as gx_pack_mx8). The mma sequence per output (instruction, k order, operand bytes, selected scale byte) is
// that of gx_dense_f3 -> bit-identical.
// ---------------------------------------------------------------------------------------------------------------
#define GX3_BLK 8448
__device__ __forceinline__ int gx3_off(int r, int kk) {      // byte of (row r, k byte kk < 64) inside a block
    return r * 64 + ((((kk >> 4) ^ ((r >> 1) & 3))) << 4) + (kk & 15);
}
// W [N][K] e4m3 + Ws [N][K/32] -> blocked; one thread per (row, stage)
extern "C" __global__ void __launch_bounds__(256) gx_blk_w(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, int N, int K, uint8_t* __restrict__ out) {
    const int ns = K >> 6;
    const size_t gi = (size_t)blockIdx.x * 256 + threadIdx.x;
    const int row = (int)(gi / ns), s = (int)(gi % ns);
    if (row >= N) return;
    const int r = row & 127;
    uint8_t* blk = out + ((size_t)(row >> 7) * ns + s) * GX3_BLK;
    const uint8_t* src = W + (size_t)row * K + s * 64;
#pragma unroll
    for (int c = 0; c < 4; c++) *reinterpret_cast<uint4*>(blk + gx3_off(r, c * 16)) = *reinterpret_cast<const uint4*>(src + c * 16);
    const uint8_t* ss = Ws + (size_t)row * (K >> 5) + 2 * s;
    blk[8192 + 2 * r] = ss[0]; blk[8192 + 2 * r + 1] = ss[1];
}
// bf16 [M][ldx] -> blocked MXFP8 (ceil(M/128) tiles; rows >= M written as zero codes / scale 127). One thread per 32-group.
extern "C" __global__ void __launch_bounds__(256) gx_pack_mx8_blk(const bf16* __restrict__ X, int ldx, int K, int M, uint8_t* __restrict__ Xb) { PDL_ENTRY
    const int gpr = K >> 5, ns = K >> 6;
    const size_t gi = (size_t)blockIdx.x * 256 + threadIdx.x;
    const int m = (int)(gi / gpr), grp = (int)(gi % gpr);
    const int mpad = (M + 127) & ~127;
    if (m >= mpad) return;
    const int s = grp >> 1, r = m & 127, kk = (grp & 1) * 32;
    uint8_t* blk = Xb + ((size_t)(m >> 7) * ns + s) * GX3_BLK;
    uint4 q0 = make_uint4(0, 0, 0, 0), q1 = q0;
    uint32_t sc = 127u;
    if (m < M) {
        const bf16* src = X + (size_t)m * ldx + grp * 32;
        float v[32];
        float am = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            uint4 x;
            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(src + 8 * i));
            gx_bf2f(x.x, v[8 * i + 0], v[8 * i + 1]);
            gx_bf2f(x.y, v[8 * i + 2], v[8 * i + 3]);
            gx_bf2f(x.z, v[8 * i + 4], v[8 * i + 5]);
            gx_bf2f(x.w, v[8 * i + 6], v[8 * i + 7]);
        }
#pragma unroll
        for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(v[i]));
        float inv;
        sc = gx_ue8m0_from_amax(am, inv);
        q0.x = gx_cvt_f32x4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
        q0.y = gx_cvt_f32x4_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
        q0.z = gx_cvt_f32x4_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
        q0.w = gx_cvt_f32x4_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
        q1.x = gx_cvt_f32x4_e4m3x4(v[16] * inv, v[17] * inv, v[18] * inv, v[19] * inv);
        q1.y = gx_cvt_f32x4_e4m3x4(v[20] * inv, v[21] * inv, v[22] * inv, v[23] * inv);
        q1.z = gx_cvt_f32x4_e4m3x4(v[24] * inv, v[25] * inv, v[26] * inv, v[27] * inv);
        q1.w = gx_cvt_f32x4_e4m3x4(v[28] * inv, v[29] * inv, v[30] * inv, v[31] * inv);
    }
    *reinterpret_cast<uint4*>(blk + gx3_off(r, kk)) = q0;
    *reinterpret_cast<uint4*>(blk + gx3_off(r, kk + 16)) = q1;
    blk[8192 + 2 * r + (grp & 1)] = (uint8_t)sc;
}
// GDN post (RMSNorm * silu(z)) packed straight into the blocked MXFP8 operand of the mix_out GEMM: hcf_gpost_pack
// (kernels/hcf.cu) with the blocked addressing (same arithmetic). K = 4096. grid (8, M) x 128.
extern "C" __global__ void __launch_bounds__(128) gx_gpost_pack_blk(const bf16* __restrict__ ybuf, const bf16* __restrict__ z, const bf16* __restrict__ normw,
        bf16* __restrict__ gout, uint8_t* __restrict__ xb) { PDL_ENTRY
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
        gx_bfr(gx_bfr(y0.x * rinv) * nw0.x) / (1.0f + __expf(-z0.x)),
        gx_bfr(gx_bfr(y0.y * rinv) * nw0.y) / (1.0f + __expf(-z0.y)));
    const __nv_bfloat162 o23 = __floats2bfloat162_rn(
        gx_bfr(gx_bfr(y1.x * rinv) * nw1.x) / (1.0f + __expf(-z1.x)),
        gx_bfr(gx_bfr(y1.y * rinv) * nw1.y) / (1.0f + __expf(-z1.y)));
    uint2 ov; ov.x = *reinterpret_cast<const uint32_t*>(&o01); ov.y = *reinterpret_cast<const uint32_t*>(&o23);
    if (gout) *reinterpret_cast<uint2*>(gout + off) = ov;
    float v[4];
    gx_bf2f(ov.x, v[0], v[1]); gx_bf2f(ov.y, v[2], v[3]);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    float inv;
    const uint32_t sc = gx_ue8m0_from_amax(am, inv);
    const int col = hv * 128 + lane * 4, s = col >> 6, rr = r & 127;
    uint8_t* blk = xb + ((size_t)(r >> 7) * 64 + s) * GX3_BLK;
    *reinterpret_cast<uint32_t*>(blk + gx3_off(rr, col & 63)) = gx_cvt_f32x4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    if ((lane & 7) == 0) blk[8192 + 2 * rr + ((col >> 5) & 1)] = (uint8_t)sc;
}
__device__ __forceinline__ uint32_t gx_lds16(const void* p) {
    unsigned short r; const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(r) : "r"(a));
    return (uint32_t)r;
}
// one 64-K-byte stage of mma for this warp (2 k steps); Wb/Xb = W / X blocks of this stage in shared memory
template <int NWR, int NWC, int CT, int WT, bool FULL>
__device__ __forceinline__ void gx3_stage(const uint8_t* Wb, const uint8_t* Xb, float (*acc)[4], int ntile) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = warp % NWR, wc = warp / NWR;
    const int wrow0 = wr * 16 * WT;                // first weight row of this warp in the (TN-row) tile
    uint32_t sfa[WT], sfb[CT];
#pragma unroll
    for (int w = 0; w < WT; w++) {
        const int rw = wrow0 + 16 * w + g + 8 * (t & 1);
        sfa[w] = 0u;
        if (t < 2) sfa[w] = gx_lds16(Wb + (rw >> 7) * GX3_BLK + 8192 + 2 * (rw & 127));
    }
#pragma unroll
    for (int c = 0; c < CT; c++) {
        sfb[c] = 0u;
        if (t == 0 && (FULL || c < ntile)) sfb[c] = gx_lds16(Xb + 8192 + 2 * (wc * 8 * CT + c * 8 + g));
    }
#pragma unroll
    for (int q = 0; q < 2; q++) {
        uint32_t af[WT][4];
#pragma unroll
        for (int w = 0; w < WT; w++) {
            const int rw = wrow0 + 16 * w + (lane & 7) + 8 * ((lane >> 3) & 1);
            gx_ldm4(af[w], Wb + (rw >> 7) * GX3_BLK + gx3_off(rw & 127, q * 32 + 16 * (lane >> 4)));
        }
#pragma unroll
        for (int c = 0; c < CT; c += 2) {
            if (!FULL && c >= ntile) break;
            uint32_t bb[4];
            const int tok = wc * 8 * CT + (c + (lane >> 4)) * 8 + (lane & 7);
            gx_ldm4(bb, Xb + gx3_off(tok, q * 32 + 16 * ((lane >> 3) & 1)));
#pragma unroll
            for (int cc = 0; cc < 2; cc++) {
                if (!FULL && c + cc >= ntile) break;
#pragma unroll
                for (int w = 0; w < WT; w++) {
                    float* ac = acc[w * CT + c + cc];
                    if (q == 0) gx_mma<3, 0>(ac, af[w][0], af[w][1], af[w][2], af[w][3], bb[2 * cc], bb[2 * cc + 1], sfa[w], sfb[c + cc]);
                    else gx_mma<3, 1>(ac, af[w][0], af[w][1], af[w][2], af[w][3], bb[2 * cc], bb[2 * cc + 1], sfa[w], sfb[c + cc]);
                }
            }
        }
    }
}
// grid (ceil(M/128), sum of N tiles) x 32*NWR*NWC; TM must be 128 (one X block per stage), TN = 128 * NWB
__device__ __forceinline__ void gx_mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"((uint32_t)__cvta_generic_to_shared(b)) : "memory");
}
// EB: slot release through an "empty" mbarrier (one arrive per warp) instead of a CTA barrier per stage
template <int NWR, int NWC, int CT, int WT, int S, bool EB = false>
__device__ __forceinline__ void gx_dense3_impl(const GxArgs& a, const uint8_t* __restrict__ Xb, int K, int M, int abl, uint8_t* sm) {
    constexpr int TN = 16 * NWR * WT, TM = 8 * CT * NWC, NT = 32 * NWR * NWC, NWB = TN / 128;
    static_assert(TM == 128 && TN % 128 == 0, "gx_dense3 tile");
    constexpr int STB = (NWB + 1) * GX3_BLK;
    __shared__ __align__(8) uint64_t full[S];
    __shared__ __align__(8) uint64_t empty[S];
    int mi = 0, bxm, byn;
    gx_swizzle(bxm, byn, (abl >> 8) & 0xff);
    while (mi + 1 < a.nmat && byn >= a.m[mi + 1].b0) mi++;
    const GxMat& mm = a.m[mi];
    const int N = mm.n, tid = threadIdx.x;
    const int nb0 = (byn - mm.b0) * TN, m0 = bxm * TM;
    const int nit = K >> 6;
    const int ntile = min(CT * NWC, (M - m0 + 7) / 8);
    const uint8_t* wsrc = mm.w + (size_t)(nb0 >> 7) * nit * GX3_BLK;
    const uint8_t* xsrc = Xb + (size_t)bxm * nit * GX3_BLK;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { gx_mbar_init(&full[i], 1); gx_mbar_init(&empty[i], NT / 32); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    auto issue = [&](int st) {
        const int sl = st % S;
        uint8_t* dst = sm + sl * STB;
        gx_mbar_expect(&full[sl], STB);
#pragma unroll
        for (int j = 0; j < NWB; j++) gx_bulk(dst + j * GX3_BLK, wsrc + ((size_t)j * nit + st) * GX3_BLK, GX3_BLK, &full[sl]);
        gx_bulk(dst + NWB * GX3_BLK, xsrc + (size_t)st * GX3_BLK, GX3_BLK, &full[sl]);
    };
    if (tid == 0) for (int i = 0; i < S && i < nit; i++) issue(i);
    float acc[WT * CT][4];
#pragma unroll
    for (int c = 0; c < WT * CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    const int ntw = ntile - ((int)(threadIdx.x >> 5) / NWR) * CT;
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        const int sl = it % S;
        gx_mbar_wait(&full[sl], (it / S) & 1);
        const uint8_t* base = sm + sl * STB;
        if (!(abl & 1)) {
            if (ntw >= CT) gx3_stage<NWR, NWC, CT, WT, true>(base, base + NWB * GX3_BLK, acc, ntw);
            else gx3_stage<NWR, NWC, CT, WT, false>(base, base + NWB * GX3_BLK, acc, ntw);
        }
        if (EB) {
            __syncwarp();
            if ((tid & 31) == 0) gx_mbar_arrive(&empty[sl]);
            if (tid == 0 && it + S < nit) { gx_mbar_wait(&empty[sl], (it / S) & 1); issue(it + S); }
        } else {
            __syncthreads();
            if (tid == 0 && it + S < nit) issue(abl & 16 ? (it % S) : it + S);
        }
    }
    if (EB) __syncthreads();
    // dependents are released only now: launched at entry, their waiting CTAs would take the second CTA slot of the SMs
    PDL_LAUNCH;
    if (abl & 2) return;
    float* sY = reinterpret_cast<float*>(sm);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wr = warp % NWR, wc = warp / NWR;
    constexpr int TMH = 8 * CT;
    if (mm.ldy < 0 && nb0 + TN <= N && ((-mm.ldy) & 7) == 0 && !(abl & 4)) {
        // bf16 output: round in registers (same __float2bfloat16_rn of acc * ws2 as the f32 staging path), stage bf16 rows
        // of TN + 8 elements, 16-byte stores
        constexpr int TNP = TN + 8;
        bf16* sB = reinterpret_cast<bf16*>(sm);
        bf16* Y = reinterpret_cast<bf16*>(mm.y);
        const int ld = -mm.ldy;
#pragma unroll 1
        for (int h = 0; h < NWC; h++) {
            if (m0 + h * TMH >= M) break;
            if (wc == h) {
#pragma unroll
                for (int w = 0; w < WT; w++)
#pragma unroll
                    for (int c = 0; c < CT; c++)
#pragma unroll
                        for (int hh = 0; hh < 2; hh++)
#pragma unroll
                            for (int j = 0; j < 2; j++) sB[(c * 8 + 2 * t + j) * TNP + (wr * WT + w) * 16 + g + 8 * hh] = __float2bfloat16_rn(acc[w * CT + c][2 * hh + j] * mm.ws2);
            }
            __syncthreads();
            for (int i = tid; i < TMH * (TN / 8); i += NT) {
                const int lm = i / (TN / 8), c8 = i % (TN / 8), m = m0 + h * TMH + lm;
                if (m < M) *reinterpret_cast<uint4*>(Y + (size_t)m * ld + nb0 + c8 * 8) = *reinterpret_cast<const uint4*>(sB + lm * TNP + c8 * 8);
            }
            __syncthreads();
        }
        return;
    }
#pragma unroll 1
    for (int h = 0; h < NWC; h++) {
        if (m0 + h * TMH >= M) break;
        if (wc == h) {
#pragma unroll
            for (int w = 0; w < WT; w++)
#pragma unroll
                for (int c = 0; c < CT; c++)
#pragma unroll
                    for (int hh = 0; hh < 2; hh++)
#pragma unroll
                        for (int j = 0; j < 2; j++) sY[(c * 8 + 2 * t + j) * TN + (wr * WT + w) * 16 + g + 8 * hh] = acc[w * CT + c][2 * hh + j] * mm.ws2;
        }
        __syncthreads();
        gx_store_y<TN, TMH, NT>(sY, mm.y, mm.ldy, nb0, m0 + h * TMH, N, M);
        __syncthreads();
    }
}
#define GXD3(NWR, NWC, CT, WT, S, MINB) extern "C" __global__ void __launch_bounds__(32 * NWR * NWC, MINB) \
    gx_dense3_r##NWR##_t##NWC##_c##CT##_w##WT##_s##S##_b##MINB( \
        const GxArgs a, const uint8_t* Xb, int K, int M, int abl) { PDL_WAIT; \
        extern __shared__ __align__(128) uint8_t gsm[]; gx_dense3_impl<NWR, NWC, CT, WT, S>(a, Xb, K, M, abl, gsm); }
#define GXD3E(NWR, NWC, CT, WT, S, MINB) extern "C" __global__ void __launch_bounds__(32 * NWR * NWC, MINB) \
    gx_dense3_r##NWR##_t##NWC##_c##CT##_w##WT##_s##S##_b##MINB##_e( \
        const GxArgs a, const uint8_t* Xb, int K, int M, int abl) { PDL_WAIT; \
        extern __shared__ __align__(128) uint8_t gsm[]; gx_dense3_impl<NWR, NWC, CT, WT, S, true>(a, Xb, K, M, abl, gsm); }
// see GX3_CFG in src/tc.rs
GXD3(4, 2, 8, 2, 4, 1) GXD3(4, 2, 8, 2, 5, 1) GXD3(4, 2, 8, 2, 2, 2) GXD3(8, 2, 8, 2, 3, 1) GXD3(4, 2, 8, 2, 3, 1) GXD3(8, 2, 8, 2, 2, 1)
GXD3(2, 2, 8, 4, 2, 2) GXD3(4, 2, 8, 4, 3, 1) GXD3(4, 2, 8, 4, 2, 1) GXD3(2, 2, 8, 4, 3, 2)
GXD3E(4, 2, 8, 2, 2, 2) GXD3E(4, 2, 8, 2, 4, 1) GXD3E(2, 2, 8, 4, 2, 2)
